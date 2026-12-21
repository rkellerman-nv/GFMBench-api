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
"""Unsupervised flavor of a supervised single-sequence classification task.

Nothing is fitted against labels. The model embeds the task's test sequences; labels are used
only afterwards, to score label-free structure:

  kmeans_nmi / kmeans_ari       k-means with k = num_classes, mean over seeds
  kmeans_purity_over            purity of an over-clustering (k = OVERCLUSTER_FACTOR * classes)
  silhouette / davies_bouldin   cluster quality of the TRUE classes in embedding space
  bestpc_auroc                  AUROC of the best of the top-N principal components, with
                                the component and its sign chosen on one half of the test set and
                                scored on the other (swapped, averaged). Unsupervised linear probe.
  loglik_auroc                  AUROC of mean per-base model likelihood (needs a model likelihood
                                head; binary only). Oriented: higher likelihood scores as class 1.

The same metrics are computed for model-free baselines on the same sequences, under the
prefixes ``baseline_gc_`` (GC fraction) and ``baseline_4mer_`` (4-mer spectrum). A model only
beats the pipeline if it beats these. Multi-label tasks are scored per label and macro-averaged
(over the labels with both classes present).

Usage::

    task = UnsupervisedSequenceTask(GuePromoterAllTask, root_data_dir_path, task_config)
    scores = task.eval_test_set(model)
"""
import itertools
from typing import Any, Dict, List, Optional, Type

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    roc_auc_score,
    silhouette_score,
)
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from gfmbench_api.tasks.base.base_gfm_supervised_single_seq_task import (
    BaseGFMSupervisedSingleSeqTask,
)
from gfmbench_api.tasks.base.base_gfm_task import BaseGFMTask

TASK_NAME_SUFFIX = "_unsup"
KMEANS_SEEDS = (0, 1, 2, 3, 4)
OVERCLUSTER_FACTOR = 10
NUM_PCS = 10
MAX_SILHOUETTE_SAMPLES = 10000


# ---------------------------------------------------------------- pure scoring (numpy / sklearn)
def kmer_spectrum(sequences: List[str], k: int = 4) -> np.ndarray:
    """Normalized k-mer counts, [N, 4**k]; k-mers containing non-ACGT symbols are skipped."""
    index = {"".join(p): i for i, p in enumerate(itertools.product("ACGT", repeat=k))}
    out = np.zeros((len(sequences), len(index)), dtype=np.float64)
    for n, seq in enumerate(sequences):
        seq = seq.upper()
        for i in range(len(seq) - k + 1):
            j = index.get(seq[i:i + k])
            if j is not None:
                out[n, j] += 1
    return out / np.maximum(out.sum(1, keepdims=True), 1)


def gc_fraction(sequences: List[str]) -> np.ndarray:
    """GC fraction of the unambiguous bases, [N, 1]."""
    out = []
    for seq in sequences:
        seq = seq.upper()
        acgt = sum(seq.count(c) for c in "ACGT")
        out.append((seq.count("G") + seq.count("C")) / max(acgt, 1))
    return np.asarray(out, dtype=np.float64)[:, None]


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    if x.shape[1] == 1:  # a scalar feature (e.g. GC) would collapse to +-1
        return x
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def _purity(labels: np.ndarray, clusters: np.ndarray) -> float:
    return float(sum(np.bincount(labels[clusters == c]).max() for c in np.unique(clusters)) / len(labels))


def _best_pc_auroc(features: np.ndarray, labels: np.ndarray, num_pcs: int, seed: int) -> Optional[float]:
    """Split-half best-PC AUROC for a binary label (component and sign picked on the other half)."""
    if len(np.unique(labels)) != 2 or len(labels) < 8:
        return None
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(labels))
    halves = (order[: len(order) // 2], order[len(order) // 2:])
    scores = []
    for pick, held in (halves, halves[::-1]):
        if len(np.unique(labels[pick])) < 2 or len(np.unique(labels[held])) < 2:
            return None
        pca = PCA(n_components=min(num_pcs, features.shape[1], len(pick) - 1), random_state=seed)
        pca.fit(features[pick])
        z_pick, z_held = pca.transform(features[pick]), pca.transform(features[held])
        aucs = np.array([roc_auc_score(labels[pick], z_pick[:, j]) for j in range(z_pick.shape[1])])
        j = int(np.argmax(np.abs(aucs - 0.5)))
        auc = roc_auc_score(labels[held], z_held[:, j])
        scores.append(auc if aucs[j] >= 0.5 else 1.0 - auc)
    return float(np.mean(scores))


def label_free_scores(features: np.ndarray, labels: np.ndarray, prefix: str = "") -> Dict[str, Optional[float]]:
    """All unsupervised scores of ``features`` [N, D] against one label column ``labels`` [N] (ints)."""
    labels = np.asarray(labels).astype(int)
    classes = np.unique(labels)
    res: Dict[str, Optional[float]] = {}
    if len(classes) < 2:
        return {prefix + k: None for k in ("kmeans_nmi", "kmeans_ari", "kmeans_purity_over",
                                           "silhouette", "davies_bouldin", "bestpc_auroc")}
    _, y = np.unique(labels, return_inverse=True)
    k = len(classes)
    x = _l2_normalize(features.astype(np.float64))
    nmi, ari = [], []
    for seed in KMEANS_SEEDS:
        pred = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(x)
        nmi.append(normalized_mutual_info_score(y, pred))
        ari.append(adjusted_rand_score(y, pred))
    res["kmeans_nmi"], res["kmeans_ari"] = float(np.mean(nmi)), float(np.mean(ari))
    over = min(k * OVERCLUSTER_FACTOR, len(y) - 1)
    pred = KMeans(n_clusters=over, n_init=3, random_state=0).fit_predict(x)
    res["kmeans_purity_over"] = _purity(y, pred)
    sample = MAX_SILHOUETTE_SAMPLES if len(y) > MAX_SILHOUETTE_SAMPLES else None
    res["silhouette"] = float(silhouette_score(x, y, sample_size=sample, random_state=0))
    res["davies_bouldin"] = float(davies_bouldin_score(x, y))
    aucs = [a for a in (_best_pc_auroc(x, y, NUM_PCS, s) for s in KMEANS_SEEDS) if a is not None]
    res["bestpc_auroc"] = float(np.mean(aucs)) if aucs else None
    return {prefix + key: value for key, value in res.items()}


def macro_over_labels(features: np.ndarray, labels: np.ndarray, prefix: str = "") -> Dict[str, Optional[float]]:
    """``label_free_scores`` per label column, macro-averaged over labels where it is defined."""
    labels = labels.reshape(len(labels), -1)
    per_label = [label_free_scores(features, labels[:, j], prefix) for j in range(labels.shape[1])]
    out = {}
    for key in per_label[0]:
        vals = [r[key] for r in per_label if r[key] is not None]
        out[key] = float(np.mean(vals)) if vals else None
    return out


def loglik_auroc(mean_loglik: np.ndarray, labels: np.ndarray) -> Optional[float]:
    """AUROC of mean per-base log-likelihood as a score for class 1 (binary single label only)."""
    labels = np.asarray(labels).reshape(len(labels), -1)
    if labels.shape[1] != 1 or len(np.unique(labels)) != 2 or not np.isfinite(mean_loglik).all():
        return None
    return float(roc_auc_score(labels[:, 0], mean_loglik))


# ---------------------------------------------------------------- task
class UnsupervisedSequenceTask(BaseGFMTask):
    """Label-free evaluation of a supervised single-sequence classification task's test split."""

    def __init__(
        self,
        supervised_task_cls: Type[BaseGFMSupervisedSingleSeqTask],
        root_data_dir_path: str,
        task_config: Optional[Dict[str, Any]] = None,
    ) -> None:
        if not issubclass(supervised_task_cls, BaseGFMSupervisedSingleSeqTask):
            raise TypeError(f"{supervised_task_cls.__name__} is not a BaseGFMSupervisedSingleSeqTask")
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

    def _eval_dataset(self, model: Any, dataset: Any) -> Dict[str, Optional[float]]:
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers)
        seqs: List[str] = []
        labels, reprs, logliks = [], [], []
        have_ll = True
        for sequences, y, conditional_input in tqdm(loader, desc="Embedding (unsupervised)"):
            probs, _, rep = self._safe_model_call(
                model, "infer_sequence_to_sequence", list(sequences), conditional_input, num_outputs=3
            )
            if rep is None:
                raise RuntimeError("Model provides no sequence representative; nothing to cluster.")
            reprs.append(np.asarray(rep))
            if probs is None:
                have_ll = False
            else:
                logliks.append(np.log(np.clip(np.asarray(probs, dtype=np.float64), 1e-10, 1.0)).mean(axis=1))
            labels.append(y.detach().cpu().numpy() if hasattr(y, "detach") else np.asarray(y))
            seqs.extend(sequences)
        y_all = np.concatenate(labels)
        results: Dict[str, Optional[float]] = {}
        results.update(macro_over_labels(np.concatenate(reprs), y_all, prefix="unsup_"))
        results["unsup_loglik_auroc"] = loglik_auroc(np.concatenate(logliks), y_all) if have_ll else None
        results.update(macro_over_labels(gc_fraction(seqs), y_all, prefix="baseline_gc_"))
        results.update(macro_over_labels(kmer_spectrum(seqs, 4), y_all, prefix="baseline_4mer_"))
        return results
