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

# Third-party notices for this file:
# - https://github.com/HN020719/EvoLen and https://huggingface.co/EvoLenTokenizer — EvoLen (arXiv:2604.08698);
#   code/models MIT, the benchmark dataset cards state no explicit license. The derived benchmark archives are
#   downloaded at run time (SHA-256 verified) and are not redistributed here.
"""Shared implementation of the two EvoLen (arXiv:2604.08698) regulatory-DNA benchmarks.

Both tasks ship as one pinned zip on the Hugging Face Hub containing ``train.csv`` / ``dev.csv`` / ``test.csv``
(columns ``text``, ``label``). The archive is downloaded once with a verified checksum and the three CSVs are
extracted to ``<root_data_dir_path>/<task_name>/``.
"""
import logging
import os
import zipfile
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from torch.utils.data import Dataset

from gfmbench_api.tasks.base.base_gfm_supervised_single_seq_task import BaseGFMSupervisedSingleSeqTask
from gfmbench_api.utils.fileutils import ensure_verified_download
from gfmbench_api.utils.preprocutils import truncate_sequence_from_ends
from gfmbench_api.utils.sampling_utils import diverse_sample_indices

_SPLIT_FILES = {"train": "train.csv", "val": "dev.csv", "test": "test.csv"}


class EvolenCsvMulticlassTask(BaseGFMSupervisedSingleSeqTask):
    """Single-label multi-class classification of a DNA string, from an EvoLen benchmark archive.

    Subclasses set ``TASK_NAME``, ``ARCHIVE_URL``, ``ARCHIVE_SHA256``, ``ARCHIVE_FILENAME``, ``LABELS`` (the sorted
    label strings; index = class id, matching the original ``sorted(set(labels))`` mapping) and ``DEFAULT_MAX_LEN``.
    """

    TASK_NAME: str = ""
    ARCHIVE_URL: str = ""
    ARCHIVE_SHA256: str = ""
    ARCHIVE_FILENAME: str = ""
    LABELS: Tuple[str, ...] = ()
    DEFAULT_MAX_LEN: int = 0

    def _get_default_max_seq_len(self) -> int:
        return self.DEFAULT_MAX_LEN

    def _get_num_labels(self) -> int:
        return 1

    def _get_num_classes(self) -> int:
        return len(self.LABELS)

    def get_task_name(self) -> str:
        """Return task name (identical to data directory name)."""
        return self.TASK_NAME

    def _ensure_csvs(self, data_dir: str) -> None:
        """Extract train/dev/test CSVs from the verified archive into ``data_dir`` unless already present."""
        if all(os.path.isfile(os.path.join(data_dir, f)) for f in _SPLIT_FILES.values()):
            return
        archive_path = os.path.join(self.root_data_dir_path, ".downloads", self.ARCHIVE_FILENAME)
        logging.info("Downloading %s from the EvoLen Hugging Face dataset...", self.get_task_name())
        try:
            ensure_verified_download(
                url=self.ARCHIVE_URL,
                destination_path=archive_path,
                expected_sha256=self.ARCHIVE_SHA256,
                description=f"EvoLen archive {self.ARCHIVE_FILENAME}",
            )
        except (OSError, ValueError) as error:
            raise RuntimeError(
                f"Failed to download the EvoLen archive for '{self.get_task_name()}'.\n"
                f"Manual download: {self.ARCHIVE_URL}\nSave it as: {archive_path}\n"
                f"Expected SHA-256: {self.ARCHIVE_SHA256}\nOriginal error: {error}"
            ) from error
        os.makedirs(data_dir, exist_ok=True)
        with zipfile.ZipFile(archive_path) as archive:
            for member in _SPLIT_FILES.values():
                out = os.path.join(data_dir, member)
                with archive.open(member) as src, open(out + ".part", "wb") as dst:
                    while chunk := src.read(1 << 20):
                        dst.write(chunk)
                os.replace(out + ".part", out)

    def _load_split(self, path: str) -> list:
        df = pd.read_csv(path, dtype={"text": str, "label": str}, keep_default_na=False)
        label_to_id = {name: i for i, name in enumerate(self.LABELS)}
        unknown = set(df["label"]) - set(label_to_id)
        if unknown:
            raise ValueError(f"{path}: unexpected labels {sorted(unknown)}; expected {list(self.LABELS)}")
        labels = df["label"].map(label_to_id).to_numpy(dtype=np.int64)
        keep = np.arange(len(df))
        if self.max_num_samples is not None and len(df) > self.max_num_samples:
            try:
                keep = np.sort(diverse_sample_indices(labels, self.max_num_samples))
            except ValueError:  # cap too small to keep every class: seeded random subset
                keep = np.sort(np.random.RandomState(0).choice(len(df), self.max_num_samples, replace=False))
        seqs = df["text"].to_numpy()[keep]
        return [
            (truncate_sequence_from_ends(s.upper(), self.max_sequence_length), int(l), np.array([]))
            for s, l in zip(seqs, labels[keep])
        ]

    def _create_datasets(self) -> Tuple[Optional[Dataset], Optional[Dataset], Dataset]:
        data_dir = os.path.join(self.root_data_dir_path, self._get_task_data_dir_name())
        self._ensure_csvs(data_dir)
        train, val, test = (
            self._load_split(os.path.join(data_dir, _SPLIT_FILES[k])) for k in ("train", "val", "test")
        )
        return train, val, test

    def get_conditional_input_meta_data_frame(self) -> Optional[pd.DataFrame]:
        """Return None as this task has no conditional metadata inputs."""
        return None
