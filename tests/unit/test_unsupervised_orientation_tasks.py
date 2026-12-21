import numpy as np
import torch

from gfmbench_api.tasks.base.base_gfm_supervised_single_seq_task import BaseGFMSupervisedSingleSeqTask
from gfmbench_api.tasks.base.base_gfm_supervised_variant_effect_task import BaseGFMSupervisedVariantEffectTask
from gfmbench_api.tasks.concrete.unsupervised_orientation_tasks import (
    UnsupervisedPairTask, UnsupervisedStrandTask, rc_sequence)
from gfmbench_api.tasks.concrete.unsupervised_sequence_task import kmer_spectrum
from gfmbench_api.tasks.concrete.unsupervised_registry import adapter_for, make_unsupervised
from gfmbench_api.tasks.concrete.unsupervised_sequence_task import UnsupervisedSequenceTask
from gfmbench_api.tasks.concrete.unsupervised_variant_task import UnsupervisedVariantTask

RNG = np.random.default_rng(0)


def _rand(n, p=None):
    return "".join(RNG.choice(list("ACGT"), n, p=p))


def test_rc_sequence():
    assert rc_sequence("AACGTN") == "NACGTT" and rc_sequence(rc_sequence("ACGGT")) == "ACGGT"


def _strand_data(n=80):
    # plus-strand windows are A/G rich, minus-strand windows are their reverse complements
    plus = [_rand(60, [.4, .1, .4, .1]) for _ in range(n)]
    data = [(s, torch.tensor(1), np.array([])) for s in plus] + \
           [(rc_sequence(s), torch.tensor(0), np.array([])) for s in plus]
    return [data[i] for i in RNG.permutation(len(data))]


class Strand(BaseGFMSupervisedSingleSeqTask):
    def _get_num_labels(self): return 1
    def _get_num_classes(self): return 2
    def _get_default_max_seq_len(self): return 60
    def get_task_name(self): return "toy_strand"
    def get_conditional_input_meta_data_frame(self): return None
    def _create_datasets(self): return None, None, _strand_data()


class KmerModel:  # strand-aware: 2-mer spectrum differs between a sequence and its reverse complement
    def infer_sequence_to_sequence(self, seqs, cond):
        rep = kmer_spectrum(list(seqs), 2)
        probs = np.full((len(seqs), len(seqs[0])), .5)
        return probs, rep[:, None, :], rep


class InvariantModel(KmerModel):  # canonical-k-mer: identical for s and rc(s)
    def infer_sequence_to_sequence(self, seqs, cond):
        probs, emb, rep = super().infer_sequence_to_sequence(seqs, cond)
        rc_rep = kmer_spectrum([rc_sequence(s) for s in seqs], 2)
        rep = rep + rc_rep
        return probs, rep[:, None, :], rep


def test_strand_task_recovers_strand_and_flags_invariance():
    task = UnsupervisedStrandTask(Strand, "/unused", {"batch_size": 16})
    res = task.eval_test_set(KmerModel())
    assert res["unsup_rc_kmeans_nmi"] > 0.8 and res["unsup_rc_bestpc_auroc"] > 0.9, res
    assert res["baseline_4mer_rc_kmeans_nmi"] is not None
    inv = task.eval_test_set(InvariantModel())
    assert inv["unsup_rc_shift_norm"] < 1e-6 and inv["unsup_rc_kmeans_nmi"] is None


class Pair(BaseGFMSupervisedVariantEffectTask):
    def _get_num_labels(self): return 1
    def _get_num_classes(self): return 2
    def _get_default_max_seq_len(self): return 60
    def get_task_name(self): return "toy_pair"
    def get_conditional_input_meta_data_frame(self): return None
    def _create_datasets(self):
        data = []
        for i in range(120):
            if i % 2:  # "loop": both windows share composition
                p = [.4, .1, .1, .4]
                a, b = _rand(60, p), _rand(60, p)
            else:
                a, b = _rand(60, [.4, .1, .1, .4]), _rand(60, [.1, .4, .4, .1])
            data.append((a, b, torch.tensor(i % 2), np.array([])))
        return None, None, data


def test_pair_task_similarity_orientation():
    res = UnsupervisedPairTask(Pair, "/unused", {"batch_size": 16}).eval_test_set(KmerModel())
    assert res["unsup_pair_cos_auroc"] > 0.8 and res["unsup_pair_l2_auroc"] > 0.8, res
    assert res["baseline_gc_absdiff_auroc"] is not None


def test_registry_dispatch_and_factory():
    assert adapter_for(Strand) is UnsupervisedSequenceTask
    assert adapter_for(Pair) is UnsupervisedVariantTask
    cls = make_unsupervised(Strand)
    task = cls(root_data_dir_path="/unused", task_config={"batch_size": 16})
    assert isinstance(task, UnsupervisedSequenceTask) and task.get_task_name() == "toy_strand_unsup"
