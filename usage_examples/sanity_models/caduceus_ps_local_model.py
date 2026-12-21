# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Caduceus-Ps (E-058 / E-078 tokenizer arms) adapter: mean pooling over a tokenised RC-equivariant bidirectional Mamba.

Same contract as ``caduceus_local_model.CaduceusLocalModel`` (run directory with ``final.pt`` + ``run_config.json``,
DNABERT2Small tokenization contract, padding-safe), with the Ps differences:
  * the backbone is built with ``rcps=True`` and the run's complement map (``run_config.json['complement_map']``);
  * the hidden state has 2 * d_model channels (forward half and reverse-complement half), used unchanged as the
    feature vector (hidden_dim = 2 * d_model; not averaged);
  * every sequence-axis flip of the RCPS modules (embedding RC, block and final-norm RC branches, input-id RC) is made
    length-aware while the model runs: each row is reversed inside its own length so pads never enter the sequence
    (the Ph adapter does the same for the Mamba reverse branch). Without this, trailing pads become leading pads in
    the RC branch and a row's features would depend on its batch partners.
"""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

from usage_examples.sanity_models import caduceus_local_model as base
from usage_examples.sanity_models.caduceus_local_model import (
    ARMS, _Out, _UNK_ID, _load_train_module, _patch_bimamba, _reverse_within)

_STATE = {"lengths": None}
_ORIG_TORCH_FLIP = torch.flip
_ORIG_TENSOR_FLIP = torch.Tensor.flip


def _length_aware_flip(orig):
    def flip(x, *args, **kwargs):
        dims = kwargs.get("dims", args[0] if args else None)
        if isinstance(dims, int):
            dims = (dims,)
        lengths = _STATE["lengths"]
        if lengths is None or dims is None or x.ndim not in (2, 3) or x.shape[0] != lengths.shape[0]:
            return orig(x, dims) if dims is not None else orig(x)
        nd = x.ndim
        seq = {d % nd for d in dims} & {1}          # sequence axis is dim 1 for ids [B, L] and states [B, L, D]
        chan = {d % nd for d in dims} & ({2} if nd == 3 else set())
        out = x
        if seq:
            out = _reverse_within(out.unsqueeze(-1), lengths).squeeze(-1) if nd == 2 else _reverse_within(out, lengths)
        if chan:
            out = orig(out, (2,))
        return out
    return flip


class _CaduceusPsMLM(nn.Module):
    def __init__(self, mlm):
        super().__init__()
        self.mlm = mlm
        self._wrappers = [m for m in mlm.modules() if m.__class__.__name__ == "BiMambaWrapper"]
        assert self._wrappers, "no BiMambaWrapper found: Caduceus layout changed"

    def forward(self, input_ids, attention_mask=None, **_):
        lengths = None if attention_mask is None else attention_mask.sum(1).long()
        for w in self._wrappers:
            w._lengths = lengths
        _STATE["lengths"] = lengths
        torch.flip = _length_aware_flip(_ORIG_TORCH_FLIP)
        torch.Tensor.flip = _length_aware_flip(_ORIG_TENSOR_FLIP)
        try:
            hidden = self.mlm.caduceus(input_ids=input_ids, return_dict=True).last_hidden_state
        finally:
            torch.flip, torch.Tensor.flip = _ORIG_TORCH_FLIP, _ORIG_TENSOR_FLIP
            _STATE["lengths"] = None
            for w in self._wrappers:
                w._lengths = None
        if os.environ.get("GFM_PS_READOUT", "full") == "avg":
            # RC-invariant d_model readout (E-083): forward half + channel-flipped reverse-complement half, averaged.
            # With mean pooling this equals the mean of the two pooled halves (the sequence alignment of the RC half
            # does not change a mean over the same set of positions).
            d = hidden.shape[-1] // 2
            hidden = (hidden[..., :d] + _ORIG_TENSOR_FLIP(hidden[..., d:], (-1,))) / 2
        return _Out(hidden, self.mlm.lm_head)


class CaduceusPsLocalModel(base.CaduceusLocalModel):
    """E-078 Caduceus-Ps checkpoint (one tokenizer arm) with mean / basemean / CLS pooling over the 2 * d_model state."""

    def __init__(self, model_path, device="cpu", max_length=512, pooling="mean", checkpoint="final.pt"):
        nn.Module.__init__(self)
        if not model_path:
            raise ValueError("CaduceusPsLocalModel requires model_path (use --model_path RUN_DIR)")
        if pooling not in ("basemean", "mean", "cls"):
            raise ValueError(f"pooling must be 'basemean', 'mean' or 'cls', got {pooling!r}")
        run = Path(model_path).resolve()
        cfg = json.loads((run / "run_config.json").read_text())
        if cfg.get("variant") != "ps":
            raise ValueError(f"{run}: only Caduceus-Ps runs are supported, got variant={cfg.get('variant')!r}")
        self.arm = cfg["arm"]
        if self.arm not in ARMS:
            raise ValueError(f"unknown arm {self.arm!r}")
        self.device, self.pooling, self.max_length = device, pooling, max_length + 2
        self.tokenizer_kind = "local"
        from collections import OrderedDict
        self._encode_cache = OrderedDict()
        self._encode_cache_chars = 0
        self._embedding_store = None
        self._nucleotide_token_ids = None
        self.mlm_head_loaded = True
        self.encode = self._build_encoder(Path(cfg["tok_dir"]))
        train = _load_train_module()
        base_table = torch.as_tensor(train.D.length_table(self.arm, cfg["tok_dir"]), dtype=torch.float32)
        base_table[_UNK_ID] = 1.0
        self._bases_per_id = base_table.to(device)
        args = SimpleNamespace(d_model=int(cfg["d_model"]), n_layer=int(cfg["n_layer"]), variant="ps",
                               complement_map=cfg["complement_map"], tie_head=0)
        mlm = train.build_model(args, 4096)
        state = torch.load(run / checkpoint, map_location="cpu", weights_only=True)
        mlm.load_state_dict(state["model"])
        _patch_bimamba()
        self.model = _CaduceusPsMLM(mlm.to(device).eval())
        self.add_module("model", self.model)
        self.hidden_dim = (1 if os.environ.get("GFM_PS_READOUT", "full") == "avg" else 2) * int(cfg["d_model"])
        self.description = f"Caduceus-Ps arm={self.arm} step={state.get('step')}"
        print(f"Loaded {run.name} ({self.description}), params={sum(p.numel() for p in mlm.parameters()):,}, "
              f"hidden={self.hidden_dim}, pooling={pooling}, max_length={max_length}")
