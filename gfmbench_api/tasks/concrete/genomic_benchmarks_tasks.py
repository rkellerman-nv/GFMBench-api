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

# Third-party URL notices for this file (Python packages: THIRD_PARTY_NOTICES.md):
# - https://github.com/ML-Bioinfo-CEITEC/genomic_benchmarks — Apache-2.0 (data source; see _genomic_benchmarks.py)
"""Genomic Benchmarks (Grešova et al. 2023): thin per-task subclasses of GenomicBenchmarksTask."""
from gfmbench_api.tasks.concrete._genomic_benchmarks import GenomicBenchmarksTask


class GbDrosophilaEnhancersStarkTask(GenomicBenchmarksTask):
    """Drosophila STARK enhancers vs. negatives (negative=0, positive=1)."""

    GB_DATASET = "drosophila_enhancers_stark"
    TASK_NAME = "gb_drosophila_enhancers_stark"
    DEFAULT_MAX_SEQ_LEN = 3237
    NUM_CLASSES = 2


class GbDummyMouseEnhancersEnsemblTask(GenomicBenchmarksTask):
    """Mouse Ensembl enhancers vs. negatives (negative=0, positive=1)."""

    GB_DATASET = "dummy_mouse_enhancers_ensembl"
    TASK_NAME = "gb_dummy_mouse_enhancers_ensembl"
    DEFAULT_MAX_SEQ_LEN = 4776
    NUM_CLASSES = 2


class GbHumanEnhancersCohnTask(GenomicBenchmarksTask):
    """Human enhancers (Cohn et al.) vs. negatives (negative=0, positive=1)."""

    GB_DATASET = "human_enhancers_cohn"
    TASK_NAME = "gb_human_enhancers_cohn"
    DEFAULT_MAX_SEQ_LEN = 500
    NUM_CLASSES = 2


class GbHumanEnhancersEnsemblTask(GenomicBenchmarksTask):
    """Human Ensembl enhancers vs. negatives (negative=0, positive=1)."""

    GB_DATASET = "human_enhancers_ensembl"
    TASK_NAME = "gb_human_enhancers_ensembl"
    DEFAULT_MAX_SEQ_LEN = 573
    NUM_CLASSES = 2


class GbHumanEnsemblRegulatoryTask(GenomicBenchmarksTask):
    """Human Ensembl regulatory elements: promoter=0, enhancer=1, open chromatin region=2."""

    GB_DATASET = "human_ensembl_regulatory"
    TASK_NAME = "gb_human_ensembl_regulatory"
    DEFAULT_MAX_SEQ_LEN = 802
    NUM_CLASSES = 3


class GbHumanNontataPromotersTask(GenomicBenchmarksTask):
    """Human non-TATA promoters vs. negatives (negative=0, positive=1)."""

    GB_DATASET = "human_nontata_promoters"
    TASK_NAME = "gb_human_nontata_promoters"
    DEFAULT_MAX_SEQ_LEN = 251
    NUM_CLASSES = 2


class GbHumanOcrEnsemblTask(GenomicBenchmarksTask):
    """Human Ensembl open chromatin regions vs. negatives (negative=0, positive=1)."""

    GB_DATASET = "human_ocr_ensembl"
    TASK_NAME = "gb_human_ocr_ensembl"
    DEFAULT_MAX_SEQ_LEN = 593
    NUM_CLASSES = 2


class GbDemoCodingVsIntergenomicSeqsTask(GenomicBenchmarksTask):
    """Human coding (0) vs. intergenomic (1) 200 bp sequences."""

    GB_DATASET = "demo_coding_vs_intergenomic_seqs"
    TASK_NAME = "gb_demo_coding_vs_intergenomic_seqs"
    DEFAULT_MAX_SEQ_LEN = 200
    NUM_CLASSES = 2


class GbDemoHumanOrWormTask(GenomicBenchmarksTask):
    """Worm (0) vs. human (1) 200 bp sequences."""

    GB_DATASET = "demo_human_or_worm"
    TASK_NAME = "gb_demo_human_or_worm"
    DEFAULT_MAX_SEQ_LEN = 200
    NUM_CLASSES = 2
