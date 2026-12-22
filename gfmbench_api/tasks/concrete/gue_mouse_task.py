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


class GueMouseTask(GueCsvTask):
    """GUE mouse transcription factor binding task, datasets 0-4 concatenated (binary)."""

    TASK_NAME = "gue_mouse"
    ARCHIVE_DIRS = [f"GUE/mouse/{index}" for index in range(5)]
    DEFAULT_MAX_SEQ_LEN = 101
    CONCATENATE = True
