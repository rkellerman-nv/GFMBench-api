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
"""Unit tests for the EvoLen cCRE / snATAC tasks on tiny synthetic archives (no network)."""
import os
import shutil
import zipfile

import numpy as np
import pytest

from gfmbench_api.tasks.concrete import _evolen_csv_multiclass as mod
from gfmbench_api.tasks.concrete.ccre_screen_task import CcreScreenTask
from gfmbench_api.tasks.concrete.snatac_brain_cross_species_task import SnatacBrainCrossSpeciesTask


def _csv_text(labels, length, rng, lower=False):
    lines = ["text,label"]
    for i, lab in enumerate(labels):
        seq = "".join(rng.choice(list("ACGT"), length))
        lines.append(f"{seq.lower() if lower and i % 2 else seq},{lab}")
    return "\n".join(lines) + "\n"


def _write_csvs(directory, labels, length, rng, test_lower=False):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "train.csv").write_text(_csv_text(labels * 10, length, rng))
    (directory / "dev.csv").write_text(_csv_text(labels * 3, length, rng))
    (directory / "test.csv").write_text(_csv_text(labels * 4, length, rng, lower=test_lower))


def test_screen_from_extracted_csvs(tmp_path):
    rng = np.random.RandomState(0)
    labels = list(CcreScreenTask.LABELS)
    _write_csvs(tmp_path / "ccre_screen_classification", labels, 120, rng)
    t = CcreScreenTask(str(tmp_path))
    assert t.get_task_name() == "ccre_screen_classification"
    assert t.get_task_attributes()["num_classes"] == 8
    assert (len(t.train_dataset), len(t.validation_dataset), len(t.test_dataset)) == (80, 24, 32)
    seq, label, cond = t.train_dataset[0]
    assert len(seq) == 120 and label == 0 and cond.size == 0
    assert {l for _, l, _ in t.test_dataset} == set(range(8))
    assert t.get_conditional_input_meta_data_frame() is None
    assert CcreScreenTask(str(tmp_path), {"max_sequence_length": 50}).train_dataset[0][0].__len__() == 50


def test_max_num_samples_keeps_all_classes(tmp_path):
    rng = np.random.RandomState(0)
    _write_csvs(tmp_path / "snatac_brain_cross_species", list(SnatacBrainCrossSpeciesTask.LABELS), 60, rng)
    t = SnatacBrainCrossSpeciesTask(str(tmp_path), {"max_num_samples": 12})
    for ds in (t.train_dataset, t.validation_dataset, t.test_dataset):
        assert len(ds) == 12 and {l for _, l, _ in ds} == {0, 1, 2, 3}
    assert SnatacBrainCrossSpeciesTask(str(tmp_path), {"max_num_samples": 2}).train_dataset.__len__() == 2


def test_download_path_extracts_from_verified_archive_and_uppercases(tmp_path, monkeypatch):
    rng = np.random.RandomState(1)
    src = tmp_path / "src"
    _write_csvs(src, list(SnatacBrainCrossSpeciesTask.LABELS), 60, rng, test_lower=True)
    archive = tmp_path / "fake.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for f in ("train.csv", "dev.csv", "test.csv"):
            z.write(src / f, f)
    calls = []

    def fake_download(url, destination_path, expected_sha256, **kw):
        calls.append((url, expected_sha256))
        os.makedirs(os.path.dirname(destination_path), exist_ok=True)
        shutil.copy(archive, destination_path)
        return destination_path

    monkeypatch.setattr(mod, "ensure_verified_download", fake_download)
    root = tmp_path / "root"
    t = SnatacBrainCrossSpeciesTask(str(root))
    assert calls == [(SnatacBrainCrossSpeciesTask.ARCHIVE_URL, SnatacBrainCrossSpeciesTask.ARCHIVE_SHA256)]
    assert all(s == s.upper() for s, _, _ in t.test_dataset)
    assert len(t.train_dataset) == 40


def test_unknown_label_is_rejected(tmp_path):
    d = tmp_path / "ccre_screen_classification"
    d.mkdir()
    for f in ("train.csv", "dev.csv", "test.csv"):
        (d / f).write_text("text,label\nACGT,BOGUS\n")
    with pytest.raises(ValueError, match="unexpected labels"):
        CcreScreenTask(str(tmp_path))


def test_class_constants_are_consistent():
    assert list(CcreScreenTask.LABELS) == sorted(CcreScreenTask.LABELS)
    assert list(SnatacBrainCrossSpeciesTask.LABELS) == sorted(SnatacBrainCrossSpeciesTask.LABELS)
    for cls in (CcreScreenTask, SnatacBrainCrossSpeciesTask):
        assert len(cls.ARCHIVE_SHA256) == 64 and cls.ARCHIVE_URL.startswith("https://")
