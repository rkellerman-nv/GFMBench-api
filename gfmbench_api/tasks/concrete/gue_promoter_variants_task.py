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
from gfmbench_api.tasks.concrete._gue_csv import GueCsvTask


class GuePromoter300NotataTask(GueCsvTask):
    """GUE promoter detection, 300bp, non-TATA promoters (binary)."""

    TASK_NAME = "gue_promoter_300_notata"
    ARCHIVE_DIRS = ["GUE/prom/prom_300_notata"]
    DEFAULT_MAX_SEQ_LEN = 300


class GuePromoter300TataTask(GueCsvTask):
    """GUE promoter detection, 300bp, TATA promoters (binary)."""

    TASK_NAME = "gue_promoter_300_tata"
    ARCHIVE_DIRS = ["GUE/prom/prom_300_tata"]
    DEFAULT_MAX_SEQ_LEN = 300


class GuePromoterCoreAllTask(GueCsvTask):
    """GUE core promoter detection, 70bp, all promoters (binary)."""

    TASK_NAME = "gue_promoter_core_all"
    ARCHIVE_DIRS = ["GUE/prom/prom_core_all"]
    DEFAULT_MAX_SEQ_LEN = 70


class GuePromoterCoreNotataTask(GueCsvTask):
    """GUE core promoter detection, 70bp, non-TATA promoters (binary)."""

    TASK_NAME = "gue_promoter_core_notata"
    ARCHIVE_DIRS = ["GUE/prom/prom_core_notata"]
    DEFAULT_MAX_SEQ_LEN = 70


class GuePromoterCoreTataTask(GueCsvTask):
    """GUE core promoter detection, 70bp, TATA promoters (binary)."""

    TASK_NAME = "gue_promoter_core_tata"
    ARCHIVE_DIRS = ["GUE/prom/prom_core_tata"]
    DEFAULT_MAX_SEQ_LEN = 70
