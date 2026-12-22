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
#   https://huggingface.co/datasets/EvoLenTokenizer/Screen-benchmarks (no explicit license on the dataset card)
# - https://screen.encodeproject.org — ENCODE SCREEN cCRE registry (ENCODE Project Consortium et al., Nature 2020)
from gfmbench_api.tasks.concrete._evolen_csv_multiclass import EvolenCsvMulticlassTask

# Pinned dataset commit so the checksum stays valid even if the Hub repo is updated.
_SCREEN_COMMIT = "238a5b0beb2e31753acc0233888b703945a74d25"


class CcreScreenTask(EvolenCsvMulticlassTask):
    """Multi-SCREEN: 8-way classification of human ENCODE SCREEN cCRE sequences (EvoLen, arXiv:2604.08698).

    Classes (index order = sorted label strings): CA, CA-CTCF, CA-H3K4me3, CA-TF, PLS, TF, dELS, pELS.
    Sequences are hg38 cCRE elements of their native length (150-350 bp, median ~275), so the default max
    length is 350 and nothing is truncated by default.

    Data: the ``screen.zip`` archive of the authors' ``EvoLenTokenizer/Screen-benchmarks`` Hugging Face dataset
    (SHA-256 verified). Per the EvoLen repository, it was built from per-class SCREEN cCRE FASTAs, downsampled
    so each class has the smallest class's count (26,102), then split 80/10/10 at random with seed 42
    (train 167,052 / dev 20,881 / test 20,883). The split is RANDOM, not chromosome-held-out (all chromosomes appear
    in every split; no sequence is shared across splits). Classes are balanced. Headline metric: MCC.

    Assumptions/caveats: this is the EvoLen authors' derived dataset; the paper itself does not restate the
    construction, and the definition was not traced to an earlier benchmark.
    """

    TASK_NAME = "ccre_screen_classification"
    ARCHIVE_URL = (
        f"https://huggingface.co/datasets/EvoLenTokenizer/Screen-benchmarks/resolve/{_SCREEN_COMMIT}/screen.zip"
    )
    ARCHIVE_SHA256 = "443fdf69c6c5f9e76b6663896e37001755972317c50144286fcdf080b4318a5f"
    ARCHIVE_FILENAME = "evolen_screen.zip"
    LABELS = ("CA", "CA-CTCF", "CA-H3K4me3", "CA-TF", "PLS", "TF", "dELS", "pELS")
    DEFAULT_MAX_LEN = 350
