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

# Third-party notices for this file:
# - https://github.com/HN020719/EvoLen — MIT (EvoLen, arXiv:2604.08698); benchmark data hosted at
#   https://huggingface.co/datasets/EvoLenTokenizer/ATAC-benchmarks (no explicit license on the dataset card)
# - Zemke et al., Nature 624, 390-402 (2023): human and mouse snATAC-seq cell-type peak tables (supplementary)
from gfmbench_api.tasks.concrete._evolen_csv_multiclass import EvolenCsvMulticlassTask

# Pinned dataset commit so the checksum stays valid even if the Hub repo is updated.
_ATAC_COMMIT = "0c913dbaabc479a4bd6767b040b890d4a7870cdc"


class SnatacBrainCrossSpeciesTask(EvolenCsvMulticlassTask):
    """snATAC-seq cross-species brain cell-type cCRE classification: train on human, test on mouse (EvoLen).

    4 classes (cell-type superclass of the 500 bp snATAC-seq peak; index order = sorted): EXC (excitatory
    neurons), GLIA, INH (inhibitory neurons), VASC (vascular). Data: ``ATAC.zip`` of the authors'
    ``EvoLenTokenizer/ATAC-benchmarks`` dataset (SHA-256 verified), built from the Zemke et al. (Nature 2023)
    supplementary human/mouse peak tables with sequences from hg38 (train/dev) and mm10 (test).

    Splits (train 499,426 / dev 62,428 / test 62,428): train and dev are a random 80/10 split of the human peaks;
    test is the mouse peaks (labels shared by both species only; per the authors' script, optionally subsampled to
    the dev size, which matches the identical row counts). Caveats, verified on the archive: peaks active in several
    cell types were exploded into one row per label, so identical sequences occur with different labels (113k such
    sequences in train) and ~32k dev sequences also occur in train; the test CSV has no coordinates, so "mouse" is
    inferred from the authors' README and from soft-masked lowercase bases (UCSC-style FASTA) in half of its rows
    (upper-cased here); 32 test sequences contain N. Class priors differ between human and mouse. Headline metric:
    MCC.

    Assumption: the paper does not restate the construction; the 4-superclass granularity comes from the authors'
    README and checkpoint name (``human_mouse_superclass_allchr``).
    """

    TASK_NAME = "snatac_brain_cross_species"
    ARCHIVE_URL = f"https://huggingface.co/datasets/EvoLenTokenizer/ATAC-benchmarks/resolve/{_ATAC_COMMIT}/ATAC.zip"
    ARCHIVE_SHA256 = "9b94de83012e2823a712f863cf9966d29f8629cf00697a895d2fba09bbcd0829"
    ARCHIVE_FILENAME = "evolen_atac.zip"
    LABELS = ("EXC", "GLIA", "INH", "VASC")
    DEFAULT_MAX_LEN = 500
