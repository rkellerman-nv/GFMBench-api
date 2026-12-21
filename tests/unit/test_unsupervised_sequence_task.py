import numpy as np
import torch

from gfmbench_api.tasks.base.base_gfm_supervised_single_seq_task import BaseGFMSupervisedSingleSeqTask
from gfmbench_api.tasks.concrete.unsupervised_sequence_task import (
    UnsupervisedSequenceTask, label_free_scores, macro_over_labels, kmer_spectrum, gc_fraction)

RNG = np.random.default_rng(0)


def _seqs(n, gc):
    return ["".join(RNG.choice(list("ACGT"), 60, p=[(1-gc)/2, gc/2, gc/2, (1-gc)/2])) for _ in range(n)]


def _data(n=60, multilabel=False):
    seqs = _seqs(n, 0.7) + _seqs(n, 0.3)
    y = np.array([1] * n + [0] * n)
    if multilabel:
        y = np.stack([y, RNG.integers(0, 2, len(y))], 1)
    order = RNG.permutation(len(seqs))
    return [(seqs[i], torch.tensor(y[i]), np.array([])) for i in order]


def _toy_cls(multilabel=False):
    class Toy(BaseGFMSupervisedSingleSeqTask):
        def _get_num_labels(self): return 2 if multilabel else 1
        def _get_num_classes(self): return 2
        def _get_default_max_seq_len(self): return 60
        def get_task_name(self): return "toy_seq"
        def get_conditional_input_meta_data_frame(self): return None
        def _create_datasets(self): return None, None, _data(multilabel=multilabel)
    return Toy


class GCModel:  # embedding = k-mer spectrum, so classes separate; probs = uniform noise
    def infer_sequence_to_sequence(self, seqs, cond):
        rep = kmer_spectrum(list(seqs), 2)
        return RNG.uniform(.1, .9, (len(seqs), len(seqs[0]))), rep[:, None, :], rep


def test_label_free_scores_planted_and_null():
    shift = np.r_[3, np.zeros(7)]  # clusters on opposite sides, since features are L2-normalized
    x = np.concatenate([RNG.normal(0, 1, (100, 8)) + shift, RNG.normal(0, 1, (100, 8)) - shift])
    y = np.array([1] * 100 + [0] * 100)
    good = label_free_scores(x, y)
    assert good["kmeans_nmi"] > 0.8 and good["bestpc_auroc"] > 0.9 and good["silhouette"] > 0.1
    bad = label_free_scores(RNG.normal(0, 1, (200, 8)), y)
    assert bad["kmeans_nmi"] < 0.1 and abs(bad["bestpc_auroc"] - 0.5) < 0.12


def test_single_class_gives_none():
    assert label_free_scores(RNG.normal(0, 1, (20, 4)), np.zeros(20))["kmeans_nmi"] is None


def test_gc_baseline_separates():
    seqs = _seqs(50, .8) + _seqs(50, .2)
    r = label_free_scores(gc_fraction(seqs), np.array([1] * 50 + [0] * 50))
    assert r["kmeans_nmi"] > 0.8


def test_end_to_end_single_and_multilabel():
    for ml in (False, True):
        task = UnsupervisedSequenceTask(_toy_cls(ml), "/unused", {"batch_size": 16})
        assert task.get_task_name() == "toy_seq_unsup" and task.get_finetune_dataset() is None
        res = task.eval_test_set(GCModel())
        assert res["unsup_kmeans_nmi"] is not None and res["baseline_gc_kmeans_nmi"] is not None
        assert (res["unsup_loglik_auroc"] is None) == ml
        if not ml:
            assert res["unsup_kmeans_nmi"] > 0.5, res
