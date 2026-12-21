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

from gfmbench_api.tasks.concrete._s015_regression import S015GroupRegressionTask


class LindelTask(S015GroupRegressionTask):
    """Lindel (Chen et al. 2019): Cas9 NHEJ repair-outcome summaries for 2,632 targets (60 bp window with the
    protospacer at idx 13..32, PAM 33..35, cut between 29 and 30). Targets: frameshift fraction, 1-bp insertion
    fraction, microhomology-deletion fraction, top-outcome fraction. Random 70/10/20 split by target (seed 0)."""

    NUM_LABELS = 4
    SEQ_LEN = 60

    def get_task_name(self) -> str:
        return "lindel"
