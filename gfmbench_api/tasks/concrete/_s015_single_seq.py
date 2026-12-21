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

"""Shared implementation of the single-window binary S-015 tasks (C5, C6)."""
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from torch.utils.data import Dataset

from gfmbench_api.tasks.base.base_gfm_supervised_single_seq_task import BaseGFMSupervisedSingleSeqTask
from gfmbench_api.utils.s015_local import decode_seqs, load_npz, subsample


class S015BinaryWindowTask(BaseGFMSupervisedSingleSeqTask):
    """Binary classification of a 510 bp window; train/test split by chromosome as stored in the npz."""

    SEQ_KEY = "seq"

    def _get_default_max_seq_len(self) -> int:
        return 510

    def _get_num_labels(self) -> int:
        return 1

    def _get_num_classes(self) -> int:
        return 2

    def _row_mask(self, data) -> np.ndarray:
        """Rows that take part in the task (default: all)."""
        return np.ones(len(data["y"]), dtype=bool)

    def _make_split(self, data, rows: np.ndarray) -> list:
        y = data["y"][rows].astype(np.int64)
        keep = subsample(len(rows), self.max_num_samples, labels=y)
        rows, y = rows[keep], y[keep]
        seqs = decode_seqs(data[self.SEQ_KEY][rows], self.max_sequence_length)
        return [(s, int(l), np.array([])) for s, l in zip(seqs, y)]

    def _create_datasets(self) -> Tuple[Optional[Dataset], Optional[Dataset], Dataset]:
        data = load_npz(self.root_data_dir_path, self.get_task_name())
        ok = self._row_mask(data)
        split = data["split"]
        train = self._make_split(data, np.flatnonzero(ok & (split == "train")))
        test = self._make_split(data, np.flatnonzero(ok & (split == "test")))
        return train, None, test

    def get_conditional_input_meta_data_frame(self) -> Optional[pd.DataFrame]:
        """Return None as this task has no conditional metadata inputs."""
        return None
