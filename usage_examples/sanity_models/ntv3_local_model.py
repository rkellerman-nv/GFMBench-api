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
"""NTv3-8M (U-Net) pretrained with a tokenizer arm (E-065: PAIR, H2F, H2Z, HKF, HKZ, BPE) for GFMBench.

``model_path`` is an E-065 run directory (``final.pt`` + ``run_config.json``; the arm is read from ``run_config.json``).
The tokenization contract is DNABERT2SmallModel's (DNA content ids + bases per token, ``[CLS]`` ... ``[SEP]``,
right-padded with ``[PAD]``), so spans, forced segmentation, masked log-probabilities and pooling behave as for the
DNABERT2 models. The NTv3 network was pretrained on unpadded rows of DNA tokens only, so ``_NTv3Net`` converts
between the two layouts:

  * ``[CLS]`` and ``[SEP]`` are removed before the U-Net (the model never saw them) and their output slots are left at
    zero, so positions and pooling keep the DNABERT2 layout.
  * NTv3's forward ignores the attention mask and its stride-2 tower needs a length that is a multiple of 128, so every
    sequence is right-padded with ``[PAD]`` to *its own* next multiple of 128 (never to the batch maximum) and rows are
    grouped by padded length. A sequence's output therefore does not depend on what it is batched with.

Padding is still out of distribution (training rows had no pad tokens): the pad tokens after a sequence can influence
its states through the convolutions and attention. This is the same treatment as the public single-nucleotide model in
``ntv3_model.py`` (pad to a multiple of 128, mask ignored).

The public single-nucleotide checkpoint is not handled here: use ``--model NTv3_8M_LOCAL``.
"""
import json
import os
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from usage_examples.sanity_models.dnabert2_small_model import DNABERT2SmallModel

_REPO = Path(__file__).resolve().parents[3]
_HAM_REPO = Path(os.environ.get("HAM_TOKENIZER_REPO", _REPO / "hamiltonian-tokenizer"))
_NTV3_CODE = Path(os.environ.get("NTV3_CODE", _REPO / "ntv3_code" / "ntv3_base_model-27682ed2f537"))
_NTV3_CKPT = Path(os.environ.get("NTV3_CKPT", "/lustre/fsw/portfolios/appliedaiscience/users/rkellerman/ntv38m"))
_VOCAB_DIR = Path(os.environ.get("E065_VOCAB_DIR", _REPO / "runs" / "E-064" / "vocab"))
_UNK_ID, _PAD_ID = 0, 3
_MULTIPLE = 128                      # 2**7 downsampling stages
_TOKEN_BUDGET = 1 << 16              # tokens per forward (the LM head is computed over every position)
ARMS = ("PAIR", "H2F", "H2Z", "HKF", "HKZ", "BPE")
NUC_ARM = "NUC"                      # E-068 retrained single-nucleotide run (ids A=5 C=6 G=7 T=8; not the public checkpoint)
_NUC_IDS = {"A": 5, "C": 6, "G": 7, "T": 8}


class _Out:
    """Hidden states in the DNABERT2 layout; MLM logits are computed only when asked ([batch, length, vocab])."""

    def __init__(self, last_hidden_state, head):
        self.last_hidden_state = last_hidden_state
        self._head = head

    @property
    def logits(self):
        return self._head(self.last_hidden_state).float()


class _NTv3Net(nn.Module):
    """``net(input_ids, attention_mask).last_hidden_state / .logits`` over NTv3PreTrained (see module docstring)."""

    def __init__(self, mlm):
        super().__init__()
        self.mlm = mlm
        self.dim = int(mlm.config.conv_init_embed_dim)

    def _head(self, hidden):
        core = self.mlm.core
        y = F.gelu(hidden, approximate="tanh")
        for layer in core.lm_head["hidden_layers"]:
            y = F.gelu(layer(y), approximate="tanh")
        return core.lm_head["head"](y.to(core.lm_head["head"].weight.dtype))

    def forward(self, input_ids, attention_mask=None, **_):
        batch, width = input_ids.shape
        n = torch.full((batch,), width, device=input_ids.device) if attention_mask is None else attention_mask.sum(1).long()
        content = (n - 2).clamp_min(0)                                  # DNA tokens per row (CLS and SEP excluded)
        cols = torch.arange(width - 1, device=input_ids.device)
        ids = torch.where(cols[None, :] < content[:, None], input_ids[:, 1:], torch.full_like(input_ids[:, 1:], _PAD_ID))
        padded = ((content + _MULTIPLE - 1) // _MULTIPLE).clamp_min(1) * _MULTIPLE
        out = input_ids.new_zeros((batch, width, self.dim), dtype=torch.float32)
        for length in padded.unique().tolist():
            rows = torch.nonzero(padded == length).squeeze(1)
            x = ids[rows][:, :length]                                    # columns past a row's content are all PAD
            if x.shape[1] < length:
                x = F.pad(x, (0, length - x.shape[1]), value=_PAD_ID)
            chunk = max(1, _TOKEN_BUDGET // length)
            for lo in range(0, len(rows), chunk):
                sel = rows[lo:lo + chunk]
                hidden = self.mlm.core(input_ids=x[lo:lo + chunk], output_hidden_states=True)["hidden_states"][-1]
                keep = min(hidden.shape[1], width - 1)
                out[sel, 1:1 + keep] = hidden[:, :keep].float()
        return _Out(out, self._head)


def _load_train_module():
    path = _HAM_REPO / "scripts" / "ntv3"
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    if str(_NTV3_CODE) not in sys.path:
        sys.path.insert(0, str(_NTV3_CODE))
    import importlib.util

    spec = importlib.util.spec_from_file_location("ham_ntv3_train", path / "train.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class NTv3LocalModel(DNABERT2SmallModel):
    """E-065 NTv3-8M checkpoint (one tokenizer arm) with mean pooling over the DNA content tokens."""

    def __init__(
        self,
        model_path: str,
        device="cpu",
        max_length: int = 512,
        pooling: Literal["basemean", "mean", "cls"] = "mean",
        checkpoint: str = "final.pt",
    ):
        """
        Args:
            model_path: E-065 run directory (``final.pt``, ``run_config.json``)
            device: torch device
            max_length: bp cap the tasks apply; every token covers >= 1 base, so the content never truncates
            pooling: 'mean' (default, plain mean over content-token states, as the DNABERT2 models and the earlier
                frozen-probe runs), 'basemean' (states weighted by the bases each token covers) or 'cls'
                (CLS output slot is zero: not meaningful, kept for interface symmetry)
            checkpoint: file inside model_path (default the step-50,000 weights)
        """
        nn.Module.__init__(self)
        if not model_path:
            raise ValueError("NTv3LocalModel requires model_path (use --model_path RUN_DIR)")
        if pooling not in ("basemean", "mean", "cls"):
            raise ValueError(f"pooling must be 'basemean', 'mean' or 'cls', got {pooling!r}")
        run = Path(model_path).resolve()
        cfg = json.loads((run / "run_config.json").read_text())
        self.arm = cfg["arm"]
        if self.arm not in ARMS + (NUC_ARM,):
            raise ValueError(f"unknown arm {self.arm!r}; the public single-nucleotide model is --model NTv3_8M_LOCAL")
        self.device, self.pooling, self.max_length = device, pooling, max_length + 2
        self.tokenizer_kind = "local"
        self._encode_cache = OrderedDict()
        self._encode_cache_chars = 0
        self._embedding_store = None
        self._nucleotide_token_ids = None
        self.mlm_head_loaded = True
        vocab_dir = _VOCAB_DIR
        if str(_HAM_REPO / "src") not in sys.path:
            sys.path.insert(0, str(_HAM_REPO / "src"))
        from ham_dna_tokenizer.opengenome2_tokenizers import ArmEncoder

        train = _load_train_module()
        table = np.zeros(4096, np.float32)                               # token id -> bases covered (specials 0)
        if self.arm == NUC_ARM:
            self.encode = lambda seq: ([_NUC_IDS.get(c, _UNK_ID) for c in seq.upper()], [1] * len(seq))   # (ids, bases per token)
            table[5:9] = 1.0
        else:
            encoder = ArmEncoder(self.arm, vocab_dir / self.arm / "tokenizer.json")
            self.encode = lambda seq: encoder.encode(seq.upper())
            vocab = json.loads((vocab_dir / self.arm / "tokenizer.json").read_text())
            for tok, i in (vocab["token_ids"] if "token_ids" in vocab else vocab["model"]["vocab"]).items():
                if i >= 5:
                    table[i] = len(tok)
        table[_UNK_ID] = 1.0                                             # an ambiguous run counts as one base
        self._bases_per_id = torch.as_tensor(table, device=device)
        mlm = train.build_model(4096, mask_id=4, pad_id=_PAD_ID, ckpt_dir=_NTV3_CKPT)
        state = torch.load(run / checkpoint, map_location="cpu", weights_only=True)
        train.load_state(mlm, state["model"])
        self.model = _NTv3Net(mlm.to(device).eval())
        self.add_module("model", self.model)
        self.hidden_dim = self.model.dim
        self.description = f"NTv3-8M arm={self.arm} step={state.get('step')}"
        print(f"Loaded {run.name} ({self.description}), params={sum(p.numel() for p in mlm.parameters()):,}, "
              f"hidden={self.hidden_dim}, pooling={pooling}, max_length={max_length}")

    def _pool(self, hidden_states: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        if self.pooling == "basemean":
            weights = self._bases_per_id[input_ids].unsqueeze(-1).to(hidden_states.dtype)
            return (hidden_states * weights).sum(1) / weights.sum(1).clamp_min(1.0)
        return super()._pool(hidden_states, input_ids)

    def load_checkpoint(self, checkpoint_path):
        raise NotImplementedError("Weights are loaded from --model_path; do not pass --checkpoint_path")

    def save_checkpoint(self, checkpoint_path, extra_state=None):
        raise NotImplementedError("NTv3LocalModel is evaluation-only")
