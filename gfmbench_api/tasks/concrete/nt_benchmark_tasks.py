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
# - https://huggingface.co/datasets/InstaDeepAI/nucleotide_transformer_downstream_tasks_revised
#   (no license declared on the dataset card)
"""Nucleotide Transformer downstream benchmark (revised suite): 18 thin task classes.

Spec: (class name, task name == data dir name, HF subfolder, num classes, native sequence length).
"""
from gfmbench_api.tasks.concrete._nt_benchmark import NtBenchmarkTask


class NtHistoneH2AFZTask(NtBenchmarkTask):
    """Histone mark H2AFZ (K562 ChIP-seq): peak vs non-peak 1 kb window."""

    TASK_NAME = "nt_histone_h2afz"
    HF_SUBDIR = "H2AFZ"
    NUM_CLASSES = 2
    SEQ_LEN = 1000


class NtHistoneH3K27acTask(NtBenchmarkTask):
    """Histone mark H3K27ac (K562 ChIP-seq): peak vs non-peak 1 kb window."""

    TASK_NAME = "nt_histone_h3k27ac"
    HF_SUBDIR = "H3K27ac"
    NUM_CLASSES = 2
    SEQ_LEN = 1000


class NtHistoneH3K27me3Task(NtBenchmarkTask):
    """Histone mark H3K27me3 (K562 ChIP-seq): peak vs non-peak 1 kb window."""

    TASK_NAME = "nt_histone_h3k27me3"
    HF_SUBDIR = "H3K27me3"
    NUM_CLASSES = 2
    SEQ_LEN = 1000


class NtHistoneH3K36me3Task(NtBenchmarkTask):
    """Histone mark H3K36me3 (K562 ChIP-seq): peak vs non-peak 1 kb window."""

    TASK_NAME = "nt_histone_h3k36me3"
    HF_SUBDIR = "H3K36me3"
    NUM_CLASSES = 2
    SEQ_LEN = 1000


class NtHistoneH3K4me1Task(NtBenchmarkTask):
    """Histone mark H3K4me1 (K562 ChIP-seq): peak vs non-peak 1 kb window."""

    TASK_NAME = "nt_histone_h3k4me1"
    HF_SUBDIR = "H3K4me1"
    NUM_CLASSES = 2
    SEQ_LEN = 1000


class NtHistoneH3K4me2Task(NtBenchmarkTask):
    """Histone mark H3K4me2 (K562 ChIP-seq): peak vs non-peak 1 kb window."""

    TASK_NAME = "nt_histone_h3k4me2"
    HF_SUBDIR = "H3K4me2"
    NUM_CLASSES = 2
    SEQ_LEN = 1000


class NtHistoneH3K4me3Task(NtBenchmarkTask):
    """Histone mark H3K4me3 (K562 ChIP-seq): peak vs non-peak 1 kb window."""

    TASK_NAME = "nt_histone_h3k4me3"
    HF_SUBDIR = "H3K4me3"
    NUM_CLASSES = 2
    SEQ_LEN = 1000


class NtHistoneH3K9acTask(NtBenchmarkTask):
    """Histone mark H3K9ac (K562 ChIP-seq): peak vs non-peak 1 kb window."""

    TASK_NAME = "nt_histone_h3k9ac"
    HF_SUBDIR = "H3K9ac"
    NUM_CLASSES = 2
    SEQ_LEN = 1000


class NtHistoneH3K9me3Task(NtBenchmarkTask):
    """Histone mark H3K9me3 (K562 ChIP-seq): peak vs non-peak 1 kb window."""

    TASK_NAME = "nt_histone_h3k9me3"
    HF_SUBDIR = "H3K9me3"
    NUM_CLASSES = 2
    SEQ_LEN = 1000


class NtHistoneH4K20me1Task(NtBenchmarkTask):
    """Histone mark H4K20me1 (K562 ChIP-seq): peak vs non-peak 1 kb window."""

    TASK_NAME = "nt_histone_h4k20me1"
    HF_SUBDIR = "H4K20me1"
    NUM_CLASSES = 2
    SEQ_LEN = 1000


class NtEnhancersTask(NtBenchmarkTask):
    """Enhancer vs non-enhancer (SCREEN)."""

    TASK_NAME = "nt_enhancers"
    HF_SUBDIR = "enhancers"
    NUM_CLASSES = 2
    SEQ_LEN = 400


class NtEnhancersTypesTask(NtBenchmarkTask):
    """3-class enhancer types (tissue-specific, tissue-invariant, none; label order as in the source data)."""

    TASK_NAME = "nt_enhancers_types"
    HF_SUBDIR = "enhancers_types"
    NUM_CLASSES = 3
    SEQ_LEN = 400


class NtPromoterAllTask(NtBenchmarkTask):
    """Promoter vs non-promoter (all promoters)."""

    TASK_NAME = "nt_promoter_all"
    HF_SUBDIR = "promoter_all"
    NUM_CLASSES = 2
    SEQ_LEN = 300


class NtPromoterNoTataTask(NtBenchmarkTask):
    """Promoter vs non-promoter (TATA-less promoters)."""

    TASK_NAME = "nt_promoter_no_tata"
    HF_SUBDIR = "promoter_no_tata"
    NUM_CLASSES = 2
    SEQ_LEN = 300


class NtPromoterTataTask(NtBenchmarkTask):
    """Promoter vs non-promoter (TATA-box promoters)."""

    TASK_NAME = "nt_promoter_tata"
    HF_SUBDIR = "promoter_tata"
    NUM_CLASSES = 2
    SEQ_LEN = 300


class NtSpliceSitesAcceptorsTask(NtBenchmarkTask):
    """Splice acceptor site vs non-site."""

    TASK_NAME = "nt_splice_sites_acceptors"
    HF_SUBDIR = "splice_sites_acceptors"
    NUM_CLASSES = 2
    SEQ_LEN = 600


class NtSpliceSitesDonorsTask(NtBenchmarkTask):
    """Splice donor site vs non-site."""

    TASK_NAME = "nt_splice_sites_donors"
    HF_SUBDIR = "splice_sites_donors"
    NUM_CLASSES = 2
    SEQ_LEN = 600


class NtSpliceSitesAllTask(NtBenchmarkTask):
    """3-class splice site prediction (acceptor, donor, none; label order as in the source data)."""

    TASK_NAME = "nt_splice_sites_all"
    HF_SUBDIR = "splice_sites_all"
    NUM_CLASSES = 3
    SEQ_LEN = 600


NT_BENCHMARK_TASKS = (
    NtHistoneH2AFZTask,
    NtHistoneH3K27acTask,
    NtHistoneH3K27me3Task,
    NtHistoneH3K36me3Task,
    NtHistoneH3K4me1Task,
    NtHistoneH3K4me2Task,
    NtHistoneH3K4me3Task,
    NtHistoneH3K9acTask,
    NtHistoneH3K9me3Task,
    NtHistoneH4K20me1Task,
    NtEnhancersTask,
    NtEnhancersTypesTask,
    NtPromoterAllTask,
    NtPromoterNoTataTask,
    NtPromoterTataTask,
    NtSpliceSitesAcceptorsTask,
    NtSpliceSitesDonorsTask,
    NtSpliceSitesAllTask,
)
