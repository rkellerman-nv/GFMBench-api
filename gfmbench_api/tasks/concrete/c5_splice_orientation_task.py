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

from gfmbench_api.tasks.concrete._s015_single_seq import S015BinaryWindowTask


class C5SpliceOrientationTask(S015BinaryWindowTask):
    """C5: gene strand (1=plus, 0=minus) from a 510 bp window centred on a 2-nt intronic splice motif.

    Windows are GRCh38 sites from GENCODE v50 canonical protein-coding internal exons (donors, acceptors
    and matched decoys). Test = chr8, chr9; train = other autosomes. Labels flip under reverse complement.
    """

    def get_task_name(self) -> str:
        return "c5_splice_orientation"
