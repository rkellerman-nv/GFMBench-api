# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Caduceus-Ph (E-044 tokenizer arms) adapter: CLS or mean pooling over a tokenised bidirectional Mamba.

``model_path`` is an E-044 run directory (``final.pt`` + ``run_config.json``); the arm (PAIR, H2F, H2Z, HKF, HKZ,
BPE, NUC) and the tokenizer directory are read from ``run_config.json``. The tokenization contract is
DNABERT2SmallModel's (DNA content ids + bases per token, then [CLS]=1 ... [SEP]=2, right-padded with [PAD]=3), so
spans, forced segmentation, masked log-probabilities and mean pooling behave as for the DNABERT2 models.

Two Caduceus-specific points:
  * Padding. Mamba has no attention mask, and Caduceus reverses the *whole padded* sequence for its reverse branch, so
    pad tokens would leak into shorter sequences. The reverse branch is therefore patched to reverse each sequence
    inside its own length; trailing pads then only influence themselves (the scans and the causal conv look backwards),
    and a sequence's output does not depend on what it is batched with.
  * [CLS]. Caduceus was pretrained with MLM only and never saw [CLS] (nor [SEP] at sequence start), so the CLS state is
    a readout the linear probe has to learn; the Mamba reverse branch is what lets position 0 see the whole sequence.
"""
import importlib.util
import json
import os
import sys
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

import torch
import torch.nn as nn

from usage_examples.sanity_models.dnabert2_small_model import DNABERT2SmallModel

_REPO = Path(__file__).resolve().parents[3]
_HAM_REPO = Path(os.environ.get("HAM_TOKENIZER_REPO", _REPO / "hamiltonian-tokenizer"))
_CADUCEUS_REPO = Path(os.environ.get("CADUCEUS_REPO", _REPO / "caduceus"))
_NUC_IDS = {"A": 5, "C": 6, "G": 7, "T": 8}
_UNK_ID = 0
ARMS = ("PAIR", "H2F", "H2Z", "HKF", "HKZ", "BPE", "NUC")


def _reverse_within(x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Reverse x [B, L, D] along L inside each row's length; positions >= length stay in place (involution)."""
    steps = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
    idx = torch.where(steps < lengths.unsqueeze(1), lengths.unsqueeze(1) - 1 - steps, steps)
    return x.gather(1, idx.unsqueeze(-1).expand(-1, -1, x.shape[-1]))


def _patch_bimamba() -> None:
    from caduceus.modeling_caduceus import BiMambaWrapper

    if getattr(BiMambaWrapper, "_length_aware", False):
        return
    original = BiMambaWrapper.forward

    def forward(self, hidden_states, inference_params=None):
        lengths = getattr(self, "_lengths", None)
        if lengths is None or not self.bidirectional or self.bidirectional_strategy != "add":
            return original(self, hidden_states, inference_params=inference_params)
        out = self.mamba_fwd(hidden_states, inference_params=inference_params)
        rev = self.mamba_rev(_reverse_within(hidden_states, lengths), inference_params=inference_params)
        return out + _reverse_within(rev, lengths)

    BiMambaWrapper.forward = forward
    BiMambaWrapper._length_aware = True


class _Out:
    """Hidden states, and MLM logits computed only when asked (they are [batch, length, vocab])."""

    def __init__(self, last_hidden_state, head):
        self.last_hidden_state = last_hidden_state
        self._head = head

    @property
    def logits(self):
        return self._head(self.last_hidden_state).float()


class _CaduceusMLM(nn.Module):
    """``model(input_ids, attention_mask).last_hidden_state / .logits`` over CaduceusForMaskedLM (padding-safe)."""

    def __init__(self, mlm):
        super().__init__()
        self.mlm = mlm
        self._wrappers = [m for m in mlm.modules() if m.__class__.__name__ == "BiMambaWrapper"]
        assert self._wrappers, "no BiMambaWrapper found: Caduceus layout changed"

    def forward(self, input_ids, attention_mask=None, **_):
        lengths = None if attention_mask is None else attention_mask.sum(1).long()
        for w in self._wrappers:
            w._lengths = lengths
        try:
            # fp32: under bf16 autocast the features of one sequence change by up to ~1 with its batch partners
            hidden = self.mlm.caduceus(input_ids=input_ids, return_dict=True).last_hidden_state
        finally:
            for w in self._wrappers:
                w._lengths = None
        return _Out(hidden, self.mlm.lm_head)


def _load_train_module():
    for path in (str(_CADUCEUS_REPO), str(_HAM_REPO / "scripts" / "caduceus")):
        if path not in sys.path:
            sys.path.insert(0, path)
    spec = importlib.util.spec_from_file_location("ham_caduceus_train", _HAM_REPO / "scripts" / "caduceus" / "train.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CaduceusLocalModel(DNABERT2SmallModel):
    """E-044 Caduceus-Ph checkpoint (one tokenizer arm) with CLS or mean pooling."""

    def __init__(
        self,
        model_path: str,
        device="cpu",
        max_length: int = 512,
        pooling: Literal["basemean", "mean", "cls"] = "basemean",
        checkpoint: str = "final.pt",
    ):
        """
        Args:
            model_path: E-044 run directory (``final.pt``, ``run_config.json``)
            device: torch device (CUDA: the fused Mamba kernels need it)
            max_length: bp cap the tasks apply (the model accepts max_length bp of content plus CLS/SEP)
            pooling: 'basemean' (default): mean of the DNA-content token states weighted by the bases each token
                covers (a per-base average, comparable across tokenizers); 'mean': plain mean over content tokens;
                'cls': the [CLS] state (never trained in Caduceus pretraining; kept for completeness)
            checkpoint: file inside model_path (default the step-50,000 weights)
        """
        nn.Module.__init__(self)
        if not model_path:
            raise ValueError("CaduceusLocalModel requires model_path (use --model_path RUN_DIR)")
        if pooling not in ("basemean", "mean", "cls"):
            raise ValueError(f"pooling must be 'basemean', 'mean' or 'cls', got {pooling!r}")
        run = Path(model_path).resolve()
        cfg = json.loads((run / "run_config.json").read_text())
        if cfg.get("variant", "ph") != "ph":
            raise ValueError(f"{run}: only Caduceus-Ph runs are supported, got variant={cfg.get('variant')!r}")
        self.arm = cfg["arm"]
        if self.arm not in ARMS:
            raise ValueError(f"unknown arm {self.arm!r}")
        # max_length is the bp cap the tasks apply; every token covers >= 1 base, so +2 (CLS/SEP) never truncates content
        self.device, self.pooling, self.max_length = device, pooling, max_length + 2
        self.tokenizer_kind = "local"
        self._encode_cache = OrderedDict()
        self._encode_cache_chars = 0
        self._embedding_store = None
        self._nucleotide_token_ids = None
        self.mlm_head_loaded = True
        self.encode = self._build_encoder(Path(cfg["tok_dir"]))

        train = _load_train_module()
        # token id -> bases covered (specials 0); [UNK] (an ambiguous run) counts as one base
        base_table = torch.as_tensor(train.D.length_table(self.arm, cfg["tok_dir"]), dtype=torch.float32)
        base_table[_UNK_ID] = 1.0
        self._bases_per_id = base_table.to(device)
        mlm = train.build_model(SimpleNamespace(d_model=int(cfg["d_model"]), n_layer=int(cfg["n_layer"]), variant="ph"), 4096)
        state = torch.load(run / checkpoint, map_location="cpu", weights_only=True)
        mlm.load_state_dict(state["model"])
        _patch_bimamba()
        self.model = _CaduceusMLM(mlm.to(device).eval())
        self.add_module("model", self.model)
        self.hidden_dim = int(cfg["d_model"])
        self.description = f"Caduceus-Ph arm={self.arm} step={state.get('step')}"
        print(f"Loaded {run.name} ({self.description}), params={sum(p.numel() for p in mlm.parameters()):,}, "
              f"hidden={self.hidden_dim}, pooling={pooling}, max_length={max_length}")

    def _build_encoder(self, tok_dir: Path):
        if self.arm == "NUC":
            def encode(seq):
                ids = [_NUC_IDS.get(base, _UNK_ID) for base in seq.upper()]
                return ids, [1] * len(ids)

            return encode
        for path in (str(_HAM_REPO / "src"),):
            if path not in sys.path:
                sys.path.insert(0, path)
        from ham_dna_tokenizer.opengenome2_tokenizers import ArmEncoder

        encoder = ArmEncoder(self.arm, tok_dir / self.arm / "tokenizer.json")
        return lambda seq: encoder.encode(seq.upper())

    def _pool(self, hidden_states: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        if self.pooling == "basemean":
            weights = self._bases_per_id[input_ids].unsqueeze(-1).to(hidden_states.dtype)
            return (hidden_states * weights).sum(1) / weights.sum(1).clamp_min(1.0)
        return super()._pool(hidden_states, input_ids)

    def load_checkpoint(self, checkpoint_path):
        raise NotImplementedError("Weights are loaded from --model_path; do not pass --checkpoint_path")

    def save_checkpoint(self, checkpoint_path, extra_state=None):
        raise NotImplementedError("CaduceusLocalModel is evaluation-only")
