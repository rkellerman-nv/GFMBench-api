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

# This module does not embed third-party data download URLs.
"""Unsupervised (zero-shot) flavor of any supervised variant-effect task.

A supervised variant-effect task (``BaseGFMSupervisedVariantEffectTask``) already holds
(variant_sequence, reference_sequence, label, conditional_input) test tuples, which is exactly
what the zero-shot machinery scores. ``UnsupervisedVariantTask`` reuses the supervised task's
own test split and labels, but never fits anything: the model is scored with the label-free
LLR / embedding-distance / masked-LLR metrics of ``BaseGFMZeroShotTask``.

Metrics orientation: scores are "larger change => label 1", so AUROC < 0.5 is meaningful for
tasks whose positive class is not "more disruptive" (e.g. common-vs-rare).

Usage::

    from gfmbench_api.tasks.concrete.unsupervised_variant_task import UnsupervisedVariantTask
    from gfmbench_api.tasks.concrete.variant_benchmarks_coding_task import VariantBenchmarksCodingTask

    task = UnsupervisedVariantTask(VariantBenchmarksCodingTask, root_data_dir_path, task_config)
    scores = task.eval_test_set(model)
"""
import logging
import os
from typing import Any, Dict, List, Optional, Type

import numpy as np
from torch.utils.data import Dataset

from gfmbench_api.tasks.base.base_gfm_supervised_variant_effect_task import (
    BaseGFMSupervisedVariantEffectTask,
)
from gfmbench_api.tasks.base.base_gfm_zero_shot_task import BaseGFMZeroShotTask
from gfmbench_api.tasks.base.base_gfm_zeroshot_snv_task import BaseGFMZeroShotSNVTask

TASK_NAME_SUFFIX = "_unsup"
# Optional per-variant dump: when GFMBENCH_DUMP_DIR is set, the sequence-representative cosine / L2 change of
# every variant, its k=0 affected-token span and its label are saved to <dir>/<task>__<GFMBENCH_DUMP_TAG>.npz
# Control: GFMBENCH_ALT_CONTROL=random replaces every variant's alt allele by a random different base at the same
# position (labels and references kept), so a score that still predicts the label reflects the window, not the variant
ALT_CONTROL_ENV = "GFMBENCH_ALT_CONTROL"
ALT_CONTROL_SEED = 0
ALT_CONTROL_SUFFIX = "_altctl"
DUMP_DIR_ENV = "GFMBENCH_DUMP_DIR"
DUMP_TAG_ENV = "GFMBENCH_DUMP_TAG"
# Samples inspected when locating the SNV position
_POSITION_PROBE_SAMPLES = 256


def find_snv_position(dataset: Dataset, probe: int = _POSITION_PROBE_SAMPLES) -> Optional[int]:
    """Return the single position where variant and reference differ in the probed pairs.

    Pairs whose variant equals the reference (no difference, e.g. a recorded alt equal to ref) are
    skipped: they carry no position and must not disable the SNV metrics. Returns None if the other
    pairs are not equal-length single-base substitutions at one common position (indels, or SNVs at
    varying offsets), or if there is none, in which case SNV-position metrics do not apply.
    """
    position = None
    for i in range(min(len(dataset), probe)):
        variant_seq, ref_seq = dataset[i][0], dataset[i][1]
        if variant_seq is None or ref_seq is None or len(variant_seq) != len(ref_seq):
            return None
        diff = [j for j, (a, b) in enumerate(zip(variant_seq, ref_seq)) if a != b]
        if not diff:
            continue
        if len(diff) != 1:
            return None
        if position is None:
            position = diff[0]
        elif position != diff[0]:
            return None
    return position


def randomize_alt(dataset: Any, position: int, seed: int = ALT_CONTROL_SEED) -> list:
    """Copy of a (variant, reference, label, conditional) dataset with a random alt base at `position`."""
    rng = np.random.default_rng(seed)
    out = []
    for variant_seq, ref_seq, label, conditional in (dataset[i] for i in range(len(dataset))):
        choices = [b for b in "ACGT" if b != ref_seq[position].upper()]
        out.append((ref_seq[:position] + choices[int(rng.integers(len(choices)))] + ref_seq[position + 1:],
                    ref_seq, label, conditional))
    return out


class _RecordingModel:
    """Delegates to a model and records the representatives and k=0 spans the zero-shot loop requests."""

    def __init__(self, model: Any) -> None:
        self._model = model
        self.reps: List[Optional[np.ndarray]] = []
        self.spans: List[np.ndarray] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)

    def infer_sequence_to_sequence(self, sequences, conditional_input=None):
        out = self._model.infer_sequence_to_sequence(sequences, conditional_input)
        self.reps.append(None if out[2] is None else np.asarray(out[2], dtype=np.float32))
        return out

    def get_affected_token_spans(self, variant_sequences, reference_sequences, context_tokens):
        out = self._model.get_affected_token_spans(variant_sequences, reference_sequences, context_tokens)
        if context_tokens == 0 and out is not None:
            self.spans.append(np.asarray(out))
        return out


class UnsupervisedVariantTask(BaseGFMZeroShotSNVTask):
    """Zero-shot scoring of a supervised variant-effect task's test split.

    Falls back to the general (non-SNV) zero-shot metrics when the pairs are not same-position
    SNVs, so it is safe to wrap any supervised variant-effect task.
    """

    def __init__(
        self,
        supervised_task_cls: Type[BaseGFMSupervisedVariantEffectTask],
        root_data_dir_path: str,
        task_config: Optional[Dict[str, Any]] = None,
    ) -> None:
        if not issubclass(supervised_task_cls, BaseGFMSupervisedVariantEffectTask):
            raise TypeError(
                f"{supervised_task_cls.__name__} is not a BaseGFMSupervisedVariantEffectTask"
            )
        # The supervised task builds (and caches) its datasets; we only keep the test split
        self._inner = supervised_task_cls(root_data_dir_path, task_config)
        self._snv_position = find_snv_position(self._inner.test_dataset)
        self._alt_control = os.environ.get(ALT_CONTROL_ENV) == "random"
        if self._alt_control and self._snv_position is None:
            raise ValueError("alt-allele control needs same-position SNV pairs")
        super().__init__(root_data_dir_path, task_config)

    # ---- BaseGFMTask ----
    def get_task_name(self) -> str:
        return self._inner.get_task_name() + TASK_NAME_SUFFIX + (ALT_CONTROL_SUFFIX if self._alt_control else "")

    def _get_task_data_dir_name(self) -> str:
        return self._inner._get_task_data_dir_name()

    def _get_default_max_seq_len(self) -> int:
        return self._inner._get_default_max_seq_len()

    def get_conditional_input_meta_data_frame(self):
        return self._inner.get_conditional_input_meta_data_frame()

    def _create_test_dataset(self) -> Dataset:
        if self._alt_control:
            return randomize_alt(self._inner.test_dataset, self._snv_position)
        return self._inner.test_dataset

    # ---- zero-shot hooks ----
    def use_reference_cache(self) -> bool:
        return False

    def _is_snv_only(self) -> bool:
        return self._snv_position is not None

    def _get_variant_position_in_sequence(self) -> int:
        if self._snv_position is None:
            raise ValueError(f"{self.get_task_name()}: pairs are not same-position SNVs")
        return self._snv_position

    def _get_additional_metrics(self) -> List[tuple]:
        if self._snv_position is None:
            return []
        return super()._get_additional_metrics()

    def _update_additional_metrics(self, additional_metrics, model, variant_sequences,
                                   reference_sequences, labels_np, outputs) -> None:
        if self._snv_position is None:
            return
        super()._update_additional_metrics(
            additional_metrics, model, variant_sequences, reference_sequences, labels_np, outputs
        )

    def _get_prefetch_variant_pos(self) -> Optional[int]:
        return self._snv_position

    def _eval_dataset(self, model: Any, dataset: Any, shard=None):
        dump_dir = os.environ.get(DUMP_DIR_ENV)
        if not dump_dir or shard is not None:
            return super()._eval_dataset(model, dataset, shard=shard)
        recorder = _RecordingModel(model)
        results = super()._eval_dataset(recorder, dataset, shard=shard)
        try:
            self._write_dump(dump_dir, recorder, dataset)
        except Exception as error:  # a dump problem must never lose the metrics
            logging.warning("per-variant dump failed: %s", error)
        return results

    def _write_dump(self, dump_dir: str, recorder: _RecordingModel, dataset: Any) -> None:
        reps = recorder.reps
        if not reps or any(r is None for r in reps) or len(reps) % 2:
            raise ValueError("model gave no sequence representatives")
        variant, reference = np.concatenate(reps[0::2]), np.concatenate(reps[1::2])
        labels = np.array([int(dataset[i][2]) for i in range(len(dataset))])
        if len(variant) != len(labels):
            raise ValueError(f"{len(variant)} representatives for {len(labels)} variants")
        norms = np.maximum(np.linalg.norm(variant, axis=1) * np.linalg.norm(reference, axis=1), 1e-12)
        arrays = {
            "label": labels,
            "cos_sim": (variant * reference).sum(1) / norms,
            "l2": np.linalg.norm(variant - reference, axis=1),
        }
        if recorder.spans:
            arrays["span_k0"] = np.concatenate(recorder.spans)
        os.makedirs(dump_dir, exist_ok=True)
        tag = os.environ.get(DUMP_TAG_ENV, "model")
        np.savez_compressed(os.path.join(dump_dir, f"{self.get_task_name()}__{tag}.npz"), **arrays)

    def get_task_attributes(self) -> Dict[str, Any]:
        attrs = BaseGFMZeroShotTask.get_task_attributes(self)
        attrs["supervised_counterpart"] = self._inner.get_task_name()
        return attrs
