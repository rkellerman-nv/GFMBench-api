# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for extra GUE tasks on a tiny synthetic GUE.zip (no network)."""
import zipfile

import pandas as pd
import pytest

from gfmbench_api.tasks.concrete.gue_histone_task import GUE_HISTONE_TASKS, GueHistoneH3K14acTask
from gfmbench_api.tasks.concrete.gue_mouse_task import GueMouseTask
from gfmbench_api.tasks.concrete.gue_promoter_variants_task import (
    GuePromoter300NotataTask, GuePromoter300TataTask, GuePromoterCoreAllTask,
    GuePromoterCoreNotataTask, GuePromoterCoreTataTask,
)

HIST = "H3 H3K14ac H3K36me3 H3K4me1 H3K4me2 H3K4me3 H3K79me3 H3K9ac H4 H4ac".split()


def _csv(n, length):
    seqs = ["ACGT" * (length // 4 + 1)] * n
    return pd.DataFrame({"sequence": [s[:length] for s in seqs], "label": [i % 2 for i in range(n)]}).to_csv(index=False)


def _make_root(tmp_path):
    dirs = ([(f"GUE/EMP/{h}", 60) for h in HIST] + [(f"GUE/mouse/{i}", 101) for i in range(5)]
            + [(f"GUE/prom/prom_{a}_{b}", 300 if a == "300" else 70)
               for a in ("300", "core") for b in ("notata", "tata")]
            + [("GUE/prom/prom_core_all", 70)])
    (tmp_path / ".downloads").mkdir()
    with zipfile.ZipFile(tmp_path / ".downloads" / "GUE.zip", "w") as z:
        for d, length in dirs:
            for split, n in (("train", 20), ("dev", 6), ("test", 8)):
                z.writestr(f"{d}/{split}.csv", _csv(n, length))
    return str(tmp_path)


@pytest.fixture
def root(tmp_path, monkeypatch):
    # synthetic archive has a different checksum: skip verification of the pre-placed file
    monkeypatch.setattr("gfmbench_api.tasks.concrete._gue_csv.ensure_verified_download", lambda **kw: None)
    return _make_root(tmp_path)


def test_histone_is_one_task_per_mark(root):
    assert [c.TASK_NAME for c in GUE_HISTONE_TASKS] == [f"gue_histone_{h.lower()}" for h in HIST]
    for cls in GUE_HISTONE_TASKS:
        t = cls(root)
        assert t._get_num_classes() == 2
        assert (len(t.train_dataset), len(t.validation_dataset), len(t.test_dataset)) == (20, 6, 8)


def test_mouse_concatenated(root):
    m = GueMouseTask(root)
    assert len(m.train_dataset) == 100 and len(m.train_dataset[0][0]) == 101


@pytest.mark.parametrize("cls,name,length", [
    (GuePromoter300NotataTask, "gue_promoter_300_notata", 300),
    (GuePromoter300TataTask, "gue_promoter_300_tata", 300),
    (GuePromoterCoreAllTask, "gue_promoter_core_all", 70),
    (GuePromoterCoreNotataTask, "gue_promoter_core_notata", 70),
    (GuePromoterCoreTataTask, "gue_promoter_core_tata", 70),
])
def test_promoter_variants(root, cls, name, length):
    t = cls(root)
    assert t.get_task_name() == name
    assert (len(t.train_dataset), len(t.test_dataset)) == (20, 8)
    assert len(t.train_dataset[0][0]) == length


def test_max_samples_and_truncation(root):
    t = GueHistoneH3K14acTask(root, {"max_num_samples": 10, "max_sequence_length": 40})
    assert len(t.train_dataset) <= 10 and len(t.train_dataset[0][0]) == 40
    assert t.get_conditional_input_meta_data_frame() is None
