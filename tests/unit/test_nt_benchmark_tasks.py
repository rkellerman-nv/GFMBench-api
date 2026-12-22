"""Unit tests for the Nucleotide Transformer benchmark tasks on tiny synthetic parquet files (no network)."""
import numpy as np
import pandas as pd
import pytest

from gfmbench_api.tasks.concrete import nt_benchmark_tasks as nt


def _write(root, task, n_classes, length, n_train=60, n_test=12):
    d = root / task.TASK_NAME
    d.mkdir()
    rng = np.random.RandomState(0)
    for split, n in (("train", n_train), ("test", n_test)):
        seqs = ["".join(rng.choice(list("ACGT"), length)) for _ in range(n)]
        pd.DataFrame({"sequence": seqs, "name": range(n), "label": np.arange(n) % n_classes,
                      "task": task.HF_SUBDIR}).to_parquet(d / f"{split}.parquet")


def test_registry_complete_and_unique():
    assert len(nt.NT_BENCHMARK_TASKS) == 18
    names = [c.TASK_NAME for c in nt.NT_BENCHMARK_TASKS]
    assert len(set(names)) == 18 and all(n.startswith("nt_") and n == n.lower() for n in names)
    assert {c.NUM_CLASSES for c in nt.NT_BENCHMARK_TASKS} == {2, 3}


@pytest.mark.parametrize("cls", nt.NT_BENCHMARK_TASKS, ids=lambda c: c.TASK_NAME)
def test_each_task_loads(tmp_path, cls):
    _write(tmp_path, cls, cls.NUM_CLASSES, cls.SEQ_LEN)
    t = cls(str(tmp_path))
    assert t.get_task_name() == cls.TASK_NAME
    assert (len(t.train_dataset), len(t.test_dataset)) == (60, 12)
    assert t.validation_dataset is None
    seq, label, cond = t.train_dataset[0]
    assert len(seq) == cls.SEQ_LEN and 0 <= label < cls.NUM_CLASSES
    assert t.get_conditional_input_meta_data_frame() is None
    t.get_task_attributes()


def test_truncation_and_cap(tmp_path):
    _write(tmp_path, nt.NtSpliceSitesAllTask, 3, 600)
    t = nt.NtSpliceSitesAllTask(str(tmp_path), {"max_sequence_length": 100, "max_num_samples": 9})
    assert len(t.train_dataset) == 9 and len(t.test_dataset) == 9
    assert all(len(s) == 100 for s, _, _ in t.train_dataset)
    assert {l for _, l, _ in t.train_dataset} == {0, 1, 2}
