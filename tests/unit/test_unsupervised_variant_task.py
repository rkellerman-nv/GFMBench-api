import numpy as np
import pandas as pd
import pytest

from gfmbench_api.tasks.base.base_gfm_supervised_variant_effect_task import BaseGFMSupervisedVariantEffectTask
from gfmbench_api.tasks.concrete.unsupervised_variant_task import UnsupervisedVariantTask, find_snv_position

RNG = np.random.default_rng(0)


def _pairs(n, length=21, same_pos=True):
    out = []
    for i in range(n):
        ref = "".join(RNG.choice(list("ACGT"), length))
        pos = length // 2 if same_pos else int(RNG.integers(0, length))
        alt = "A" if ref[pos] != "A" else "C"
        out.append((ref[:pos] + alt + ref[pos + 1:], ref, i % 2, np.array([])))
    return out


def _make_task_cls(same_pos=True):
    class Toy(BaseGFMSupervisedVariantEffectTask):
        def _get_num_labels(self): return 1
        def _get_num_classes(self): return 2
        def _get_default_max_seq_len(self): return 21
        def get_task_name(self): return "toy"
        def get_conditional_input_meta_data_frame(self): return None
        def _create_datasets(self): return _pairs(8, same_pos=same_pos), None, _pairs(40, same_pos=same_pos)
    return Toy


class MockModel:
    def infer_sequence_to_sequence(self, seqs, cond):
        b, n = len(seqs), len(seqs[0])
        emb = np.stack([[ord(c) for c in s] for s in seqs]).astype(np.float32)[..., None]
        probs = RNG.uniform(0.1, 0.9, (b, n))
        return probs, emb, emb.mean(1)
    def sequence_pos_to_prob_pos(self, seqs, pos): return np.full(len(seqs), pos)
    def infer_masked_sequence_to_token_probs(self, seqs, pos, vl, rl): return np.full(len(seqs), .3), np.full(len(seqs), .4)


def test_snv_position_found():
    assert find_snv_position(_pairs(10)) == 10
    assert find_snv_position(_pairs(10, same_pos=False)) is None


def test_identical_pairs_do_not_disable_snv_position():
    pairs = _pairs(10)
    pairs.insert(0, (pairs[0][1], pairs[0][1], 0, np.array([])))  # variant == reference
    assert find_snv_position(pairs) == 10
    assert find_snv_position([(p[1], p[1], 0, np.array([])) for p in pairs[:3]]) is None


@pytest.mark.parametrize("same_pos", [True, False])
def test_end_to_end(same_pos):
    task = UnsupervisedVariantTask(_make_task_cls(same_pos), "/unused", {"batch_size": 8})
    assert task.get_task_name() == "toy_unsup"
    attrs = task.get_task_attributes()
    assert attrs["has_finetuning_data"] is False and task.get_finetune_dataset() is None
    res = task.eval_test_set(MockModel())
    assert "sequence_embeddings_cosinesim_auroc" in res
    snv_keys = [k for k in res if k.startswith("snv_")]
    assert bool(snv_keys) == same_pos, list(res)


def test_per_variant_dump(tmp_path, monkeypatch):
    monkeypatch.setenv("GFMBENCH_DUMP_DIR", str(tmp_path)); monkeypatch.setenv("GFMBENCH_DUMP_TAG", "mock")
    task = UnsupervisedVariantTask(_make_task_cls(True), "/unused", {"batch_size": 8})
    res = task.eval_test_set(MockModel())
    d = np.load(tmp_path / "toy_unsup__mock.npz")
    assert len(d["label"]) == len(d["cos_sim"]) == len(d["l2"]) == 40 and "span_k0" not in d.files
    assert res["sequence_embeddings_cosinesim_auroc"] is not None


def test_alt_control_randomizes_alt_only(monkeypatch):
    import os
    os.environ["GFMBENCH_ALT_CONTROL"] = "random"
    try:
        task = UnsupervisedVariantTask(_make_task_cls(True), "/unused", {"batch_size": 8})
    finally:
        del os.environ["GFMBENCH_ALT_CONTROL"]
    assert task.get_task_name() == "toy_unsup_altctl"
    plain = task._inner.test_dataset
    for (v, r, y, _), (_, r0, y0, _) in zip(task.test_dataset, plain):
        assert r == r0 and y == y0 and sum(a != b for a, b in zip(v, r)) == 1 and v[10] != r[10]
    assert task.eval_test_set(MockModel()) is not None
