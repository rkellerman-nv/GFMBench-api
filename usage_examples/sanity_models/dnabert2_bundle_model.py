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
"""DNABERT2-117M adapter (mean or CLS pooling) for local HF directories and tokenizer-arm bundles.

Covers every 117M checkpoint with one code path, so pooling, tokenization and the zero-shot hooks are identical
across them:
  * a Hugging Face directory (``config.json``, ``pytorch_model.bin``, ``tokenizer.json``, remote model code):
    the original zhihan1996/DNABERT-2-117M and the in-house BPE models;
  * a tokenizer-arm *bundle* (``bundle.py`` + ``bundle_manifest.json``; Hamiltonian / comparison / single-nucleotide
    arms), whose tokenizer is the bundle's pinned ``tokenizer_contract``, not a Hugging Face tokenizer
    (``bundle.load_bundle`` verifies file hashes and tokenizer identity).

It reuses DNABERT2SmallModel's tokenization contract (DNA content ids + bases per token, CLS/SEP/PAD added here),
so mean pooling (mean of the content-token states, excluding CLS/SEP/padding), affected-token spans, token offsets,
forced segmentation and masked log-probabilities behave as for the small models.
"""
import importlib
import sys
from pathlib import Path
from collections import OrderedDict
from typing import Literal

import torch
import torch.nn as nn

from usage_examples.sanity_models.dnabert2_small_model import DNABERT2SmallModel


class _Out:
    """Model output: hidden states, and MLM logits computed only when asked (they are [batch, length, vocab])."""

    def __init__(self, last_hidden_state, head):
        self.last_hidden_state = last_hidden_state
        self._head = head

    @property
    def logits(self):
        return self._head(self.last_hidden_state)


class _BertMLM(nn.Module):
    """Gives a HF BertForMaskedLM the ``model(input_ids, attention_mask).last_hidden_state / .logits`` interface."""

    def __init__(self, mlm):
        super().__init__()
        self.mlm = mlm

    def forward(self, input_ids, attention_mask=None, **_):
        return _Out(self.mlm.bert(input_ids=input_ids, attention_mask=attention_mask)[0], self.mlm.cls)


def _disable_flash(mlm) -> None:
    """Eager attention for deterministic evaluation (as DNABERT2Model does)."""
    module = sys.modules.get(mlm.bert.encoder.layer[0].attention.self.__class__.__module__)
    if module is not None:
        module.FLASH_ATTN_AVAILABLE = False
        if hasattr(module, "flash_attn_qkvpacked_func"):
            module.flash_attn_qkvpacked_func = None


class DNABERT2LocalModel(DNABERT2SmallModel):
    """117M encoder from a local HF directory or a tokenizer-arm bundle (see module docstring)."""

    def __init__(
        self,
        model_path: str,
        device="cpu",
        max_length: int = 512,
        pooling: Literal["mean", "cls"] = "mean",
        verify_files: bool = True,
    ):
        """
        Args:
            model_path: HF model directory or bundle directory (auto-detected by bundle_manifest.json)
            device: torch device
            max_length: maximum sequence length including CLS/SEP, also the bp cap the tasks apply
                (512 = the models' training context)
            pooling: 'mean' of the DNA-content token states (default) or the 'cls' token state
        """
        nn.Module.__init__(self)  # deliberately not DNABERT2SmallModel.__init__: no small architecture here
        if not model_path:
            raise ValueError("DNABERT2LocalModel requires model_path (use --model_path)")
        if pooling not in ("mean", "cls"):
            raise ValueError(f"pooling must be 'mean' or 'cls', got {pooling!r}")
        path = Path(model_path).resolve()
        self.device, self.pooling, self.max_length = device, pooling, max_length
        self.tokenizer_kind = "local"
        self._encode_cache = OrderedDict()
        self._encode_cache_chars = 0
        self._embedding_store = None
        self._nucleotide_token_ids = None
        self.mlm_head_loaded = True

        if (path / "bundle_manifest.json").exists():
            sys.path.insert(0, str(path))
            for stale in ("bundle", "tokenizer_contract"):  # never reuse another bundle's modules
                sys.modules.pop(stale, None)
            mlm, contract = importlib.import_module("bundle").load_bundle(path, device="cpu", verify_files=verify_files)
            self.contract = contract
            self.encode = lambda seq: contract.encode_records([seq.upper()])[0]  # (ids, bases per token)
            self.description = f"bundle arm={contract.arm}"
        else:
            from tokenizers import Tokenizer
            from transformers import AutoModelForMaskedLM

            tok = Tokenizer.from_file(str(path / "tokenizer.json"))
            self.contract = None

            def encode(seq):
                enc = tok.encode(seq.upper(), add_special_tokens=False)
                return list(enc.ids), [end - start for start, end in enc.offsets]

            self.encode = encode
            mlm = AutoModelForMaskedLM.from_pretrained(str(path), trust_remote_code=True)
            self.description = "HF directory"
        _disable_flash(mlm)
        self.model = _BertMLM(mlm)
        self.add_module("model", self.model)
        self.model.to(device)
        self.hidden_dim = mlm.bert.config.hidden_size
        print(f"Loaded {path.parent.name}/{path.name} ({self.description}), hidden={self.hidden_dim}, "
              f"pooling={pooling}, max_length={max_length}")

    def load_checkpoint(self, checkpoint_path):
        raise NotImplementedError("Weights are loaded from --model_path; do not pass --checkpoint_path")

    def save_checkpoint(self, checkpoint_path, extra_state=None):
        raise NotImplementedError("DNABERT2LocalModel is evaluation-only")
