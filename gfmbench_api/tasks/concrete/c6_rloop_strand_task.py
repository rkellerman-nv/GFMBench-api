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

import numpy as np

from gfmbench_api.tasks.concrete._s015_single_seq import S015BinaryWindowTask


class C6RLoopStrandTask(S015BinaryWindowTask):
    """C6: strand (1=plus, 0=minus) of the DRIPc R-loop signal for 510 bp windows centred on NT2 peaks (hg38).

    The npz also holds matched non-peak windows whose label is NaN; they are dropped, so only the
    72,077 peak windows are scored. Test = chr8, chr9; train = other autosomes.
    """

    def get_task_name(self) -> str:
        return "c6_rloop_strand"

    def _row_mask(self, data) -> np.ndarray:
        return np.isfinite(data["y"])
