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
"""Unit tests for the S-015 tasks on tiny synthetic npz files (no data download)."""
import numpy as np
import torch
import pytest

from gfmbench_api.metrics import RegressionPearsonR, RegressionR2
from gfmbench_api.tasks.concrete.c1_ctcf_loops_task import C1CtcfLoopsTask
from gfmbench_api.tasks.concrete.c5_splice_orientation_task import C5SpliceOrientationTask
from gfmbench_api.tasks.concrete.c6_rloop_strand_task import C6RLoopStrandTask
from gfmbench_api.tasks.concrete.deephf_task import DeepHFTask
from gfmbench_api.tasks.concrete.lindel_task import LindelTask
from gfmbench_api.utils.s015_local import decode_seqs, group_split


def _save(root, name, **arrays):
    d = root / name
    d.mkdir()
    np.savez(d / f"{name}.npz", **arrays)


def _window_arrays(n, length, rng):
    return dict(
        seq=rng.randint(0, 4, (n, length)).astype(np.uint8),
        y=(np.arange(n) % 2).astype(np.float32),
        split=np.array(["train"] * (n - 8) + ["test"] * 8),
    )


def test_decode_seqs_and_truncation():
    codes = np.array([[0, 1, 2, 3, 0, 1]], dtype=np.uint8)
    assert decode_seqs(codes, 10) == ["ACGTAC"]
    assert decode_seqs(codes, 4) == ["CGTA"]
    with pytest.raises(ValueError):
        decode_seqs(np.array([[4]], dtype=np.uint8), 1)


def test_group_split_is_disjoint_and_deterministic():
    groups = np.repeat(np.arange(50), 3)
    tr, va, te = group_split(groups)
    assert not (set(groups[tr]) & set(groups[te])) and not (set(groups[va]) & set(groups[te]))
    assert len(tr) + len(va) + len(te) == len(groups)
    assert all((a == b).all() for a, b in zip((tr, va, te), group_split(groups)))


def test_c5_and_c6(tmp_path):
    rng = np.random.RandomState(0)
    _save(tmp_path, "c5_splice_orientation", **_window_arrays(40, 510, rng))
    c6 = _window_arrays(40, 510, rng)
    c6["y"][::4] = np.nan  # non-peak rows must be dropped
    _save(tmp_path, "c6_rloop_strand", **c6)
    t5 = C5SpliceOrientationTask(str(tmp_path))
    assert (len(t5.train_dataset), len(t5.test_dataset)) == (32, 8)
    assert len(t5.train_dataset[0][0]) == 510
    t6 = C6RLoopStrandTask(str(tmp_path), {"max_sequence_length": 100})
    assert (len(t6.train_dataset), len(t6.test_dataset)) == (24, 6)
    assert len(t6.train_dataset[0][0]) == 100


def test_c1_pairs(tmp_path):
    rng = np.random.RandomState(0)
    a = _window_arrays(20, 510, rng)
    _save(tmp_path, "c1_ctcf_loops", seq_a=a.pop("seq"), seq_b=rng.randint(0, 4, (20, 510)).astype(np.uint8), **a)
    t = C1CtcfLoopsTask(str(tmp_path))
    seq_a, seq_b, label, _ = t.test_dataset[0]
    assert len(seq_a) == len(seq_b) == 510 and label in (0, 1)


def test_regression_tasks_and_nan_metrics(tmp_path):
    rng = np.random.RandomState(0)
    y = rng.rand(100, 3)
    y[::5, 0] = np.nan
    _save(tmp_path, "deephf", seq=rng.randint(0, 4, (100, 23)).astype(np.uint8), y=y, group=np.arange(100) // 2)
    _save(tmp_path, "lindel", seq=rng.randint(0, 4, (100, 60)).astype(np.uint8), y=rng.rand(100, 4), group=np.arange(100))
    d = DeepHFTask(str(tmp_path))
    assert d.get_task_attributes()["num_labels"] == 3
    assert len(d.train_dataset) + len(d.validation_dataset) + len(d.test_dataset) == 100
    assert LindelTask(str(tmp_path)).get_task_attributes()["num_labels"] == 4
    # NaN targets are ignored, so a perfect prediction on the measured values scores 1.
    for metric in (RegressionPearsonR(), RegressionR2()):
        metric.calc(np.nan_to_num(y), y)
        assert metric.get_final_results() == pytest.approx(1.0)


def test_metrics_reject_nan_predictions():
    for metric in (RegressionPearsonR(), RegressionR2()):
        with pytest.raises(ValueError):
            metric.calc(np.array([[np.nan], [1.0]]), np.array([[0.0], [1.0]]))


def test_small_cap_and_negative_codes(tmp_path):
    rng = np.random.RandomState(0)
    _save(tmp_path, "c5_splice_orientation", **_window_arrays(40, 510, rng))
    t = C5SpliceOrientationTask(str(tmp_path), {"max_num_samples": 1})
    assert len(t.train_dataset) == 1
    with pytest.raises(ValueError):
        decode_seqs(np.array([[-1, 0]], dtype=np.int8), 2)


def test_missing_data_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="s015_data_prep"):
        DeepHFTask(str(tmp_path))


def test_regression_loss_ignores_nan_targets():
    from usage_examples.trainers.finetuner import GFMFinetuner

    class _Stub:
        device = "cpu"
        num_bins = 1
        projection = torch.nn.Identity()

        class model:
            @staticmethod
            def infer_sequence_to_sequence(seqs, cond):
                return None, None, np.array([[1.0, 2.0], [3.0, 4.0]])

    labels = torch.tensor([[1.0, float("nan")], [3.0, 4.0]])
    loss = GFMFinetuner._regression_loss(_Stub, (["A", "C"], labels, None), torch.nn.MSELoss())
    assert torch.isfinite(loss) and loss.item() == 0.0
