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
"""Unsupervised flavors of the strand tasks (C5, C6) and the pair task (C1).

``UnsupervisedStrandTask`` (single-sequence binary tasks whose label flips under reverse
complement). Each window ``s`` is embedded together with its reverse complement ``rc(s)``. If the
label is a strand, ``rc`` swaps it, so the shift ``d = e(rc(s)) - e(s)`` of a label-1 window is
roughly the negative of a label-0 window's: strand is an antisymmetric direction in ``d``-space.
Scores (no label used in fitting):

  unsup_rc_*                label_free_scores (k-means NMI/ARI, silhouette, best-PC AUROC, ...) on ``d``
  unsup_rc_loglik_diff_auroc  AUROC of mean log-lik(s) - mean log-lik(rc(s)) as a class-1 score
                            (oriented: label 1 should read more naturally forward)
  unsup_rc_shift_norm       mean |d| / mean |e|; 0 for RC-invariant models (then the rc scores are None)
  baseline_4mer_rc_*        the same label_free_scores on the 4-mer spectrum shift, the model-free baseline

``UnsupervisedPairTask`` (two-sequence tasks such as C1, loop vs. non-loop) scores a pair by the
similarity of its two window embeddings, plus label_free_scores on the pair feature
``[e_a * e_b, |e_a - e_b|]`` (after L2-normalization):

  unsup_pair_cos_auroc / unsup_pair_l2_auroc   oriented: more similar (higher cosine / lower L2) => class 1
  unsup_pair_*              label_free_scores on the pair feature
  baseline_4mer_pair_*      the same on 4-mer spectra, plus baseline_gc_absdiff_auroc (|GC_a - GC_b|, oriented
                            as a distance, so a value below 0.5 means class 1 pairs have closer GC)

Oriented AUROCs below 0.5 are informative: the model may separate classes with the opposite sign.
"""
from typing import Any, Dict, List, Optional, Type

import numpy as np
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from gfmbench_api.tasks.base.base_gfm_supervised_single_seq_task import BaseGFMSupervisedSingleSeqTask
from gfmbench_api.tasks.base.base_gfm_supervised_variant_effect_task import BaseGFMSupervisedVariantEffectTask
from gfmbench_api.tasks.base.base_gfm_task import BaseGFMTask
from gfmbench_api.tasks.concrete.unsupervised_sequence_task import (
    gc_fraction,
    kmer_spectrum,
    label_free_scores,
)

TASK_NAME_SUFFIX = "_unsup"
_RC_TABLE = str.maketrans("ACGTacgtN", "TGCAtgcaN")
_EPS = 1e-8


def rc_sequence(seq: str) -> str:
    """Reverse complement; symbols other than ACGTN (e.g. padding) are kept as they are."""
    return seq.translate(_RC_TABLE)[::-1]


def _auroc(labels: np.ndarray, scores: np.ndarray) -> Optional[float]:
    labels = np.asarray(labels).reshape(-1)
    if len(np.unique(labels)) != 2 or not np.isfinite(scores).all():
        return None
    return float(roc_auc_score(labels, scores))


def _mean_loglik(probs: np.ndarray) -> np.ndarray:
    return np.log(np.clip(np.asarray(probs, dtype=np.float64), 1e-10, 1.0)).mean(axis=1)


class _UnsupervisedWrapperTask(BaseGFMTask):
    """Shared plumbing: build the supervised task, keep only its test split, no fine-tuning."""

    _SUPERVISED_BASE: Type = object
    _EMBED_DESC = "Embedding (unsupervised)"

    def __init__(self, supervised_task_cls: Type, root_data_dir_path: str,
                 task_config: Optional[Dict[str, Any]] = None) -> None:
        if not issubclass(supervised_task_cls, self._SUPERVISED_BASE):
            raise TypeError(f"{supervised_task_cls.__name__} is not a {self._SUPERVISED_BASE.__name__}")
        self._inner = supervised_task_cls(root_data_dir_path, task_config)
        super().__init__(root_data_dir_path, task_config)

    def get_task_name(self) -> str:
        return self._inner.get_task_name() + TASK_NAME_SUFFIX

    def _get_task_data_dir_name(self) -> str:
        return self._inner._get_task_data_dir_name()

    def _get_default_max_seq_len(self) -> int:
        return self._inner._get_default_max_seq_len()

    def get_conditional_input_meta_data_frame(self):
        return self._inner.get_conditional_input_meta_data_frame()

    def _create_datasets(self):
        return None, None, self._inner.test_dataset

    def get_finetune_dataset(self) -> Optional[Dataset]:
        return None

    def get_task_attributes(self) -> Dict[str, Any]:
        return {
            "has_finetuning_data": False,
            "has_validation_data": False,
            "task_type": "unsupervised_classification_structure",
            "is_variant_effect_prediction": False,
            "num_labels": self._inner._get_num_labels(),
            "num_classes": self._inner._get_num_classes(),
            "conditional_input_metadata": self.get_conditional_input_meta_data_frame(),
            "supervised_counterpart": self._inner.get_task_name(),
        }

    def eval_validation_set(self, model: Any):
        raise ValueError(f"Unsupervised task '{self.get_task_name()}' has no validation set.")

    def eval_cross_validation_fold(self, model: Any, train_indices: List[int]):
        raise ValueError(f"Unsupervised task '{self.get_task_name()}' has no training set.")

    def _embed(self, model: Any, sequences: List[str], conditional_input: Any):
        probs, _, rep = self._safe_model_call(
            model, "infer_sequence_to_sequence", sequences, conditional_input, num_outputs=3
        )
        if rep is None:
            raise RuntimeError("Model provides no sequence representative; nothing to score.")
        return probs, np.asarray(rep, dtype=np.float64)


class UnsupervisedStrandTask(_UnsupervisedWrapperTask):
    """Reverse-complement shift analysis of a binary single-label strand task (C5, C6)."""

    _SUPERVISED_BASE = BaseGFMSupervisedSingleSeqTask

    def __init__(self, supervised_task_cls, root_data_dir_path, task_config=None) -> None:
        super().__init__(supervised_task_cls, root_data_dir_path, task_config)
        if self._inner._get_num_labels() != 1 or self._inner._get_num_classes() != 2:
            raise ValueError("UnsupervisedStrandTask needs a binary, single-label task.")

    def _eval_dataset(self, model: Any, dataset: Any) -> Dict[str, Optional[float]]:
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers)
        seqs: List[str] = []
        labels, fwd, rev, ll_diff = [], [], [], []
        have_ll = True
        for sequences, y, conditional_input in tqdm(loader, desc="Embedding fwd/rc (unsupervised)"):
            sequences = list(sequences)
            rc = [rc_sequence(s) for s in sequences]
            p_f, e_f = self._embed(model, sequences, conditional_input)
            p_r, e_r = self._embed(model, rc, conditional_input)
            fwd.append(e_f)
            rev.append(e_r)
            if p_f is None or p_r is None:
                have_ll = False
            else:
                ll_diff.append(_mean_loglik(p_f) - _mean_loglik(p_r))
            labels.append(y.detach().cpu().numpy() if hasattr(y, "detach") else np.asarray(y))
            seqs.extend(sequences)
        y_all = np.concatenate(labels).reshape(-1)
        e_f, e_r = np.concatenate(fwd), np.concatenate(rev)
        shift = e_r - e_f

        results: Dict[str, Optional[float]] = {}
        norm_e = np.linalg.norm(e_f, axis=1).mean()
        norm_d = np.linalg.norm(shift, axis=1).mean()
        results["unsup_rc_shift_norm"] = float(norm_d / max(norm_e, _EPS))
        if norm_d > _EPS * max(norm_e, 1.0):
            results.update(label_free_scores(shift, y_all, prefix="unsup_rc_"))
        else:  # an RC-invariant model carries no strand information in the shift
            results.update(label_free_scores(np.zeros((len(y_all), 1)), np.zeros(len(y_all)), prefix="unsup_rc_"))
        results["unsup_rc_loglik_diff_auroc"] = _auroc(y_all, np.concatenate(ll_diff)) if have_ll else None
        kmer_shift = kmer_spectrum([rc_sequence(s) for s in seqs], 4) - kmer_spectrum(seqs, 4)
        results.update(label_free_scores(kmer_shift, y_all, prefix="baseline_4mer_rc_"))
        return results


class UnsupervisedPairTask(_UnsupervisedWrapperTask):
    """Embedding-similarity analysis of a two-sequence task (C1 CTCF loops)."""

    _SUPERVISED_BASE = BaseGFMSupervisedVariantEffectTask

    def __init__(self, supervised_task_cls, root_data_dir_path, task_config=None) -> None:
        super().__init__(supervised_task_cls, root_data_dir_path, task_config)
        if self._inner._get_num_labels() != 1 or self._inner._get_num_classes() != 2:
            raise ValueError("UnsupervisedPairTask needs a binary, single-label task.")

    @staticmethod
    def _pair_feature(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), _EPS)
        b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), _EPS)
        return np.concatenate([a * b, np.abs(a - b)], axis=1)

    def _eval_dataset(self, model: Any, dataset: Any) -> Dict[str, Optional[float]]:
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers)
        seqs_a: List[str] = []
        seqs_b: List[str] = []
        labels, emb_a, emb_b = [], [], []
        for seq_a, seq_b, y, conditional_input in tqdm(loader, desc="Embedding pairs (unsupervised)"):
            seq_a, seq_b = list(seq_a), list(seq_b)
            emb_a.append(self._embed(model, seq_a, conditional_input)[1])
            emb_b.append(self._embed(model, seq_b, conditional_input)[1])
            labels.append(y.detach().cpu().numpy() if hasattr(y, "detach") else np.asarray(y))
            seqs_a.extend(seq_a)
            seqs_b.extend(seq_b)
        y_all = np.concatenate(labels).reshape(-1)
        a, b = np.concatenate(emb_a), np.concatenate(emb_b)

        results: Dict[str, Optional[float]] = {}
        na, nb = np.maximum(np.linalg.norm(a, axis=1), _EPS), np.maximum(np.linalg.norm(b, axis=1), _EPS)
        results["unsup_pair_cos_auroc"] = _auroc(y_all, (a * b).sum(1) / (na * nb))
        results["unsup_pair_l2_auroc"] = _auroc(y_all, -np.linalg.norm(a - b, axis=1))
        results.update(label_free_scores(self._pair_feature(a, b), y_all, prefix="unsup_pair_"))
        ka, kb = kmer_spectrum(seqs_a, 4), kmer_spectrum(seqs_b, 4)
        results.update(label_free_scores(self._pair_feature(ka, kb), y_all, prefix="baseline_4mer_pair_"))
        gc_diff = np.abs(gc_fraction(seqs_a) - gc_fraction(seqs_b)).reshape(-1)
        results["baseline_gc_absdiff_auroc"] = _auroc(y_all, -gc_diff)
        return results
