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

"""Shared implementation of the sequence-level multi-target regression S-015 tasks (DeepHF, Lindel)."""
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from gfmbench_api.tasks.base.base_gfm_supervised_regression_task import BaseGFMSupervisedRegressionTask
from gfmbench_api.utils.s015_local import decode_seqs, group_split, load_npz, subsample


class S015GroupRegressionTask(BaseGFMSupervisedRegressionTask):
    """Regression over ``y`` [N, num_labels]; train/val/test is a deterministic group-wise split (seed 0).

    Labels may be NaN (variant not measured for that target). They are kept in the dataset as NaN and are
    ignored per target by the regression metrics. Models must therefore mask NaNs in their own training loss.
    """

    SEQ_LEN = 0
    NUM_LABELS = 0

    def _get_default_max_seq_len(self) -> int:
        return self.SEQ_LEN

    def get_bin_size_bp(self) -> Optional[int]:
        return None  # sequence-level outputs

    def _get_num_labels(self) -> int:
        return self.NUM_LABELS

    def _make_split(self, data, rows: np.ndarray) -> list:
        keep = subsample(len(rows), self.max_num_samples)
        rows = rows[keep]
        seqs = decode_seqs(data["seq"][rows], self.max_sequence_length)
        y = torch.tensor(data["y"][rows], dtype=torch.float32)
        return [(s, y[i], np.array([])) for i, s in enumerate(seqs)]

    def _create_datasets(self) -> Tuple[Optional[Dataset], Optional[Dataset], Dataset]:
        data = load_npz(self.root_data_dir_path, self.get_task_name(), ("seq", "y", "group"))
        if data["y"].shape[1] != self.NUM_LABELS:
            raise ValueError(f"Expected {self.NUM_LABELS} targets, got {data['y'].shape[1]}")
        tr, va, te = group_split(data["group"])
        return self._make_split(data, tr), self._make_split(data, va), self._make_split(data, te)

    def get_conditional_input_meta_data_frame(self) -> Optional[pd.DataFrame]:
        """Return None as this task has no conditional metadata inputs."""
        return None
