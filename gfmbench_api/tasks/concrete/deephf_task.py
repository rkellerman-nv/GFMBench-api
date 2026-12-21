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


class DeepHFTask(S015GroupRegressionTask):
    """DeepHF (Wang et al. 2019): indel rate of 59,851 SpCas9 guides (23-mer = 20 nt protospacer + NGG PAM)
    for WT SpCas9, eSpCas9(1.1) and SpCas9-HF1 (3 targets, NaN where unmeasured). Groups = gene symbol, so
    guides of one gene never straddle splits (70/10/20 train/val/test, seed 0)."""

    NUM_LABELS = 3
    SEQ_LEN = 23

    def get_task_name(self) -> str:
        return "deephf"
