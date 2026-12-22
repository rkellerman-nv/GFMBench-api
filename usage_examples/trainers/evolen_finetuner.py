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

"""Fine-tuner that follows the EvoLen (HF ``Trainer``) classification protocol.

Differences from :class:`GFMFinetuner`, all taken from the authors' training scripts:

* AdamW (torch defaults) with per-task lr / weight decay; no weight decay on biases and norm weights;
* linear lr schedule with a warmup *ratio* (``ceil(ratio * total_steps)`` warmup steps);
* optional fp16 autocast with loss scaling, gradient clipping at 1.0;
* an evaluation on the validation set after every epoch, and the epoch with the best validation
  macro-F1 is restored at the end (``load_best_model_at_end``; ties keep the earliest epoch). Tasks
  without a validation set fall back to the last epoch, with a warning.

Only single-label classification on a single sequence is supported; the backbone is always trained.
"""
import logging
import math
from typing import Dict, List, Optional

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from usage_examples.trainers.finetuner import GFMFinetuner
from usage_examples.trainers.model_wrapper import GFMWithProjection

_NO_DECAY_MARKERS = ("bias", "layernorm", "layer_norm", "norm.weight")


def linear_warmup_factor(step: int, total_steps: int, warmup_steps: int) -> float:
    """HF ``get_linear_schedule_with_warmup`` multiplier."""
    if warmup_steps > 0 and step < warmup_steps:
        return step / warmup_steps
    return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))


def split_decay_params(named_params):
    """(decay, no_decay) parameter lists following the HF Trainer rule."""
    decay, no_decay = [], []
    for name, p in named_params:
        if not p.requires_grad:
            continue
        (no_decay if any(m in name.lower() for m in _NO_DECAY_MARKERS) else decay).append(p)
    return decay, no_decay


class EvoLenFinetuner(GFMFinetuner):
    def __init__(self, *args, warmup_ratio: float = 0.0, fp16: bool = False, max_grad_norm: float = 1.0,
                 val_loader: Optional[DataLoader] = None, **kwargs):
        kwargs["only_proj_layer"] = False
        super().__init__(*args, **kwargs)
        if self.task_type != "classification" or self.num_labels != 1 or self.is_variant_effect_prediction:
            raise ValueError("EvoLenFinetuner supports single-label single-sequence classification only")
        self.warmup_ratio = warmup_ratio
        self.fp16 = fp16 and str(self.device).startswith("cuda")
        if fp16 and not self.fp16:
            logging.warning("fp16 requested but the device is not CUDA; training in fp32")
        self.max_grad_norm = max_grad_norm
        self.val_loader = val_loader
        self.history: List[Dict[str, float]] = []
        self.best_epoch: Optional[int] = None

    # -- optimisation ---------------------------------------------------------------------------------
    def _param_groups(self):
        named = list(self.model.named_parameters()) + [
            (f"projection.{n}", p) for n, p in self.projection.named_parameters()
        ]
        decay, no_decay = split_decay_params(named)
        return [
            {"params": decay, "weight_decay": self.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]

    def _logits(self, sequences):
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self.fp16):
            return self.projection(self.model._sequence_to_representative(sequences))

    @torch.no_grad()
    def evaluate_macro_f1(self) -> float:
        """Macro-F1 of the current weights on the validation set."""
        self.model.eval()
        self.projection.eval()
        preds, gts = [], []
        for sequences, labels, _ in self.val_loader:
            preds.append(self._logits(sequences).argmax(-1).cpu().numpy())
            gts.append(labels.numpy())
        self.model.train()
        self.projection.train()
        return float(f1_score(np.concatenate(gts), np.concatenate(preds), average="macro", zero_division=0))

    def _snapshot(self):
        def cpu(sd):
            return {k: v.detach().cpu().clone() for k, v in sd.items()}
        return cpu(self.model.state_dict()), cpu(self.projection.state_dict())

    def _restore(self, snap):
        self.model.load_state_dict(snap[0])
        self.projection.load_state_dict(snap[1])

    # -- training -------------------------------------------------------------------------------------
    def fine_tune(self):
        optimizer = torch.optim.AdamW(self._param_groups(), lr=self.lr)
        steps_per_epoch = len(self.train_loader)
        total_steps = steps_per_epoch * self.num_epochs
        warmup_steps = math.ceil(self.warmup_ratio * total_steps)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda s: linear_warmup_factor(s, total_steps, warmup_steps)
        )
        scaler = torch.amp.GradScaler("cuda", enabled=self.fp16)
        criterion = torch.nn.CrossEntropyLoss()  # unweighted, as in the authors' scripts
        if self.val_loader is None:
            logging.warning("No validation set: evaluating the last epoch instead of the best-dev-F1 epoch")

        self.model.train()
        self.projection.train()
        best_f1, best_snap = -1.0, None
        for epoch in range(1, self.num_epochs + 1):
            total_loss = 0.0
            bar = tqdm(self.train_loader, desc=f"EvoLen-like fine-tuning {epoch}/{self.num_epochs}")
            for i, (sequences, labels, _) in enumerate(bar, 1):
                loss = criterion(self._logits(sequences).float(), labels.to(self.device))
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for g in optimizer.param_groups for p in g["params"]], self.max_grad_norm
                )
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                total_loss += loss.item()
                bar.set_postfix({"avg_loss": f"{total_loss / i:.4f}"})
            row = {"epoch": epoch, "train_loss": total_loss / max(1, steps_per_epoch)}
            if self.val_loader is not None:
                row["dev_macro_f1"] = self.evaluate_macro_f1()
                if row["dev_macro_f1"] > best_f1:  # strict: ties keep the earliest epoch
                    best_f1, best_snap, self.best_epoch = row["dev_macro_f1"], self._snapshot(), epoch
            self.history.append(row)
            logging.info("epoch %d: %s", epoch, row)

        if best_snap is not None and self.best_epoch != self.num_epochs:
            self._restore(best_snap)
        logging.info("Selected epoch: %s", self.best_epoch if best_snap is not None else self.num_epochs)
        wrapped_model = GFMWithProjection(
            self.model,
            self.projection,
            num_labels=self.num_labels,
            num_classes=self.num_classes,
            cache_size=self.cache_size,
            task_type=self.task_type,
            num_bins=self.num_bins,
        )
        wrapped_model.eval()
        return wrapped_model
