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


class _GueHistoneBase(GueCsvTask):
    """One GUE epigenetic-mark dataset (yeast, ``GUE/EMP/<mark>``), binary; sequences are 290-500 bp."""

    DEFAULT_MAX_SEQ_LEN = 500


class GueHistoneH3Task(_GueHistoneBase):
    TASK_NAME = "gue_histone_h3"
    ARCHIVE_DIRS = ["GUE/EMP/H3"]


class GueHistoneH3K14acTask(_GueHistoneBase):
    TASK_NAME = "gue_histone_h3k14ac"
    ARCHIVE_DIRS = ["GUE/EMP/H3K14ac"]


class GueHistoneH3K36me3Task(_GueHistoneBase):
    TASK_NAME = "gue_histone_h3k36me3"
    ARCHIVE_DIRS = ["GUE/EMP/H3K36me3"]


class GueHistoneH3K4me1Task(_GueHistoneBase):
    TASK_NAME = "gue_histone_h3k4me1"
    ARCHIVE_DIRS = ["GUE/EMP/H3K4me1"]


class GueHistoneH3K4me2Task(_GueHistoneBase):
    TASK_NAME = "gue_histone_h3k4me2"
    ARCHIVE_DIRS = ["GUE/EMP/H3K4me2"]


class GueHistoneH3K4me3Task(_GueHistoneBase):
    TASK_NAME = "gue_histone_h3k4me3"
    ARCHIVE_DIRS = ["GUE/EMP/H3K4me3"]


class GueHistoneH3K79me3Task(_GueHistoneBase):
    TASK_NAME = "gue_histone_h3k79me3"
    ARCHIVE_DIRS = ["GUE/EMP/H3K79me3"]


class GueHistoneH3K9acTask(_GueHistoneBase):
    TASK_NAME = "gue_histone_h3k9ac"
    ARCHIVE_DIRS = ["GUE/EMP/H3K9ac"]


class GueHistoneH4Task(_GueHistoneBase):
    TASK_NAME = "gue_histone_h4"
    ARCHIVE_DIRS = ["GUE/EMP/H4"]


class GueHistoneH4acTask(_GueHistoneBase):
    TASK_NAME = "gue_histone_h4ac"
    ARCHIVE_DIRS = ["GUE/EMP/H4ac"]


GUE_HISTONE_TASKS = (
    GueHistoneH3Task,
    GueHistoneH3K14acTask,
    GueHistoneH3K36me3Task,
    GueHistoneH3K4me1Task,
    GueHistoneH3K4me2Task,
    GueHistoneH3K4me3Task,
    GueHistoneH3K79me3Task,
    GueHistoneH3K9acTask,
    GueHistoneH4Task,
    GueHistoneH4acTask,
)
