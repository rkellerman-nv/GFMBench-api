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
"""Unit tests for the Genomic Benchmarks tasks on tiny synthetic parquet files (no data download)."""
import numpy as np
import pandas as pd
import pytest

from gfmbench_api.tasks.concrete import _genomic_benchmarks as gb
from gfmbench_api.tasks.concrete import genomic_benchmarks_tasks as gbt

TASKS = [
    gbt.GbDrosophilaEnhancersStarkTask,
    gbt.GbDummyMouseEnhancersEnsemblTask,
    gbt.GbHumanEnhancersCohnTask,
    gbt.GbHumanEnhancersEnsemblTask,
    gbt.GbHumanEnsemblRegulatoryTask,
    gbt.GbHumanNontataPromotersTask,
    gbt.GbHumanOcrEnsemblTask,
    gbt.GbDemoCodingVsIntergenomicSeqsTask,
    gbt.GbDemoHumanOrWormTask,
]


def _write(root, task_cls, n_train=60, n_test=21):
    rng = np.random.RandomState(0)
    d = root / task_cls.TASK_NAME
    d.mkdir()
    for split, n in (("train", n_train), ("test", n_test)):
        seqs = ["".join(rng.choice(list("ACGT"), 80)) for _ in range(n)]
        pd.DataFrame({"seq": seqs, "label": np.arange(n) % task_cls.NUM_CLASSES}).to_parquet(d / f"{split}.parquet")


def test_registry_and_names_are_consistent():
    names = [t.TASK_NAME for t in TASKS]
    assert len(set(names)) == 9 and all(n == "gb_" + t.GB_DATASET for n, t in zip(names, TASKS))
    assert set(t.GB_DATASET for t in TASKS) == set(gb.GB_SOURCES)
    for revision, splits in gb.GB_SOURCES.values():
        assert len(revision) == 40 and set(splits) == {"train", "test"}
        assert all(len(sha) == 64 for _, sha in splits.values())
    assert gbt.GbHumanEnsemblRegulatoryTask.NUM_CLASSES == 3


@pytest.mark.parametrize("task_cls", TASKS)
def test_task_loads_official_splits(tmp_path, task_cls):
    _write(tmp_path, task_cls)
    t = task_cls(str(tmp_path))
    assert t.get_task_name() == task_cls.TASK_NAME
    assert (len(t.train_dataset), len(t.test_dataset)) == (60, 21)
    assert t.validation_dataset is None
    seq, label, cond = t.train_dataset[0]
    assert isinstance(seq, str) and label in range(task_cls.NUM_CLASSES) and cond.size == 0
    attrs = t.get_task_attributes()
    assert attrs["num_classes"] == task_cls.NUM_CLASSES and attrs["has_validation_data"] is False
    assert t.get_conditional_input_meta_data_frame() is None


def test_truncation_and_subsampling(tmp_path):
    _write(tmp_path, gbt.GbHumanEnsemblRegulatoryTask)
    t = gbt.GbHumanEnsemblRegulatoryTask(str(tmp_path), {"max_sequence_length": 30, "max_num_samples": 12})
    assert len(t.train_dataset) == 12 and len(t.test_dataset) == 12
    assert all(len(s) == 30 for s, _, _ in t.train_dataset)
    assert {l for _, l, _ in t.train_dataset} == {0, 1, 2}
