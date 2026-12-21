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

from typing import Optional, Tuple

import numpy as np
import pandas as pd
from torch.utils.data import Dataset

from gfmbench_api.tasks.base.base_gfm_supervised_variant_effect_task import (
    BaseGFMSupervisedVariantEffectTask,
)
from gfmbench_api.utils.s015_local import decode_seqs, load_npz, subsample


class C1CtcfLoopsTask(BaseGFMSupervisedVariantEffectTask):
    """C1: does a pair of CTCF motif windows (hg19, 510 bp each) form a GM12878 HiCCUPS loop?

    Uses the two-sequence format of the variant-effect base class: ``seq_a`` (left motif) is passed as the
    first sequence and ``seq_b`` (right motif) as the second, i.e. the model is called through
    ``infer_variant_ref_sequences_to_labels_probs(seq_a, seq_b, ...)``. Negatives are distance-matched
    motif pairs that are not loops. Test = chr8, chr9; train = other autosomes.
    """

    def _get_default_max_seq_len(self) -> int:
        return 510

    def _get_num_labels(self) -> int:
        return 1

    def _get_num_classes(self) -> int:
        return 2

    def get_task_name(self) -> str:
        return "c1_ctcf_loops"

    def _make_split(self, data, rows: np.ndarray) -> list:
        y = data["y"][rows].astype(np.int64)
        keep = subsample(len(rows), self.max_num_samples, labels=y)
        rows, y = rows[keep], y[keep]
        a = decode_seqs(data["seq_a"][rows], self.max_sequence_length)
        b = decode_seqs(data["seq_b"][rows], self.max_sequence_length)
        return [(sa, sb, int(l), np.array([])) for sa, sb, l in zip(a, b, y)]

    def _create_datasets(self) -> Tuple[Optional[Dataset], Optional[Dataset], Dataset]:
        data = load_npz(self.root_data_dir_path, self.get_task_name(), ("seq_a", "seq_b", "y", "split"))
        train = self._make_split(data, np.flatnonzero(data["split"] == "train"))
        test = self._make_split(data, np.flatnonzero(data["split"] == "test"))
        return train, None, test

    def get_conditional_input_meta_data_frame(self) -> Optional[pd.DataFrame]:
        """Return None as this task has no conditional metadata inputs."""
        return None
