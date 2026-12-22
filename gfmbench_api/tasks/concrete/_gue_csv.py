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

# Third-party URL notices for this file (Python packages: THIRD_PARTY_NOTICES.md):
# - https://github.com/MAGICS-LAB/DNABERT_2 — Apache-2.0
"""Shared base for GUE CSV tasks (binary classification, train/dev/test CSVs).

Thin subclasses only set the task name, archive directories, default max
length and whether several archive directories are concatenated (as done by
``gue_transcription_factor``).
"""
import logging
import os
from typing import ClassVar, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from gfmbench_api.tasks.base.base_gfm_supervised_single_seq_task import BaseGFMSupervisedSingleSeqTask
from gfmbench_api.tasks.concrete.gue_promoter_all_task import (
    GUE_ARCHIVE_SHA256,
    GUE_ARCHIVE_URL,
    GUE_MANUAL_DOWNLOAD_URL,
)
from gfmbench_api.utils.fileutils import (
    ensure_verified_download,
    materialize_csv_splits_from_zip,
)
from gfmbench_api.utils.preprocutils import truncate_sequence_from_ends
from gfmbench_api.utils.sampling_utils import diverse_sample_dataframe


class GueCsvTask(BaseGFMSupervisedSingleSeqTask):
    """Generic GUE task backed by ``<dir>/{train,dev,test}.csv`` in the GUE archive."""

    TASK_NAME: ClassVar[str]
    ARCHIVE_DIRS: ClassVar[List[str]]
    DEFAULT_MAX_SEQ_LEN: ClassVar[int]
    CONCATENATE: ClassVar[bool] = False
    NUM_CLASSES: ClassVar[int] = 2

    def _get_default_max_seq_len(self) -> int:
        return self.DEFAULT_MAX_SEQ_LEN

    def _get_num_labels(self) -> int:
        return 1

    def _get_num_classes(self):
        return self.NUM_CLASSES

    def get_task_name(self):
        """Return task name (identical to data directory name)."""
        return self.TASK_NAME

    def _create_datasets(self) -> Tuple[Optional[Dataset], Optional[Dataset], Dataset]:
        data_dir = os.path.join(self.root_data_dir_path, self._get_task_data_dir_name())
        paths = {s: os.path.join(data_dir, f"{s}.csv") for s in ("train", "dev", "test")}

        if not all(os.path.exists(p) for p in paths.values()):
            logging.info("Downloading %s from the canonical GUE archive...", self.get_task_name())
            archive_path = os.path.join(self.root_data_dir_path, ".downloads", "GUE.zip")
            try:
                ensure_verified_download(
                    url=GUE_ARCHIVE_URL,
                    destination_path=archive_path,
                    expected_sha256=GUE_ARCHIVE_SHA256,
                    description="canonical GUE archive from the DNABERT-2 source",
                )
            except (OSError, ValueError) as error:
                raise RuntimeError(
                    "Failed to automatically download the canonical GUE archive, "
                    "possibly because the Google Drive download quota was exceeded.\n\n"
                    "To download it manually:\n"
                    f"1. Visit: {GUE_MANUAL_DOWNLOAD_URL}\n"
                    "2. Download the ZIP archive.\n"
                    f"3. Save it as: {archive_path}\n"
                    f"4. Verify its SHA-256 is: {GUE_ARCHIVE_SHA256}\n\n"
                    f"Original error: {error}"
                ) from error
            materialize_csv_splits_from_zip(
                archive_path=archive_path,
                member_directories=list(self.ARCHIVE_DIRS),
                splits=["train", "test", "dev"],
                local_dir=data_dir,
                concatenate=self.CONCATENATE,
            )
            logging.info("Data saved to: %s", data_dir)

        datasets = []
        for split in ("train", "dev", "test"):
            df = pd.read_csv(paths[split])
            if self.max_num_samples is not None:
                df = diverse_sample_dataframe(df, df["label"], self.max_num_samples)
            seqs = [truncate_sequence_from_ends(s, self.max_sequence_length) for s in df["sequence"]]
            labels = torch.tensor(df["label"].values, dtype=torch.long)
            datasets.append([(s, l, np.array([])) for s, l in zip(seqs, labels)])
        train_dataset, validation_dataset, test_dataset = datasets
        return train_dataset, validation_dataset, test_dataset

    def get_conditional_input_meta_data_frame(self) -> Optional[pd.DataFrame]:
        """Return None as this task has no conditional metadata inputs."""
        return None
