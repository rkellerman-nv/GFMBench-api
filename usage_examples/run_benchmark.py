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

# This module does not embed third-party data download URLs.
import argparse
import gc
import importlib
import logging
import os
import random
import sys
import time
from pathlib import Path

# Set before torch import for deterministic cuBLAS matmuls
if "CUBLAS_WORKSPACE_CONFIG" not in os.environ:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
# Safe with DataLoader num_workers > 0 after HuggingFace tokenizers are used in the main process
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Ensure we import from the gfmbench_api_rep directory
# Add the gfmbench_api_rep root to the path if not already there
# run_benchmark.py is at: usage_examples/run_benchmark.py
# So we need to go up 2 levels: usage_examples -> gfmbench_api_rep
_standalone_root = Path(__file__).parent.parent
if str(_standalone_root) not in sys.path:
    sys.path.insert(0, str(_standalone_root))

import numpy as np
import torch
from torch.utils.data import DataLoader

from gfmbench_api.utils import logutils

from gfmbench_api.benchmark_report import BenchmarkReport
from gfmbench_api.tasks.base.base_gfm_zero_shot_task import BaseGFMZeroShotTask
from gfmbench_api.tasks.base.base_gfm_supervised_regression_task import BaseGFMSupervisedRegressionTask
from gfmbench_api.tasks.concrete.bend_vep_disease_task import BendVEPDisease
from gfmbench_api.tasks.concrete.bend_vep_expression_task import BendVEPExpression
from gfmbench_api.tasks.concrete.gue_promoter_all_task import GuePromoterAllTask
from gfmbench_api.tasks.concrete.gue_splice_site_task import GueSpliceSiteTask
from gfmbench_api.tasks.concrete.gue_tf_all_task import GueTranscriptionFactorTask
from gfmbench_api.tasks.concrete.lrb_cage_task import LRBCagePredictionTask
from gfmbench_api.tasks.concrete.lrb_causal_eqtl_task import LRBCausalEqtlTask
from gfmbench_api.tasks.concrete.lrb_enhancer_task import LRBEnhancerTask
from gfmbench_api.tasks.concrete.lrb_histone_marks_task import LRBHistoneMarksTask
from gfmbench_api.tasks.concrete.lrb_pathogenic_omim_task import LrbVariantEffectPathogenicOmimTask
from gfmbench_api.tasks.concrete.songlab_clinvar_task import SonglabClinvarTask
from gfmbench_api.tasks.concrete.traitgym_complex_task import TraitGymComplexTask
from gfmbench_api.tasks.concrete.traitgym_mendelian_task import TraitGymMendelianTask
from gfmbench_api.tasks.concrete.variant_benchmarks_coding_task import VariantBenchmarksCodingTask
from gfmbench_api.tasks.concrete.variant_benchmarks_common_vs_rare_task import VariantBenchmarksCommonVsRareTask
from gfmbench_api.tasks.concrete.variant_benchmarks_expression_task import VariantBenchmarksExpressionTask
from gfmbench_api.tasks.concrete.variant_benchmarks_meqtl_task import VariantBenchmarksMEQTLTask
from gfmbench_api.tasks.concrete.variant_benchmarks_non_coding_task import VariantBenchmarksNonCodingTask
from gfmbench_api.tasks.concrete.variant_benchmarks_sqtl_task import VariantBenchmarksSQTLTask
from gfmbench_api.tasks.concrete.c1_ctcf_loops_task import C1CtcfLoopsTask
from gfmbench_api.tasks.concrete.c5_splice_orientation_task import C5SpliceOrientationTask
from gfmbench_api.tasks.concrete.c6_rloop_strand_task import C6RLoopStrandTask
from gfmbench_api.tasks.concrete.deephf_task import DeepHFTask
from gfmbench_api.tasks.concrete.lindel_task import LindelTask
from gfmbench_api.tasks.concrete.gue_histone_task import GueHistoneH3Task, GueHistoneH3K14acTask, GueHistoneH3K36me3Task, GueHistoneH3K4me1Task, GueHistoneH3K4me2Task, GueHistoneH3K4me3Task, GueHistoneH3K79me3Task, GueHistoneH3K9acTask, GueHistoneH4Task, GueHistoneH4acTask
from gfmbench_api.tasks.concrete.gue_mouse_task import GueMouseTask
from gfmbench_api.tasks.concrete.gue_promoter_variants_task import GuePromoter300NotataTask, GuePromoter300TataTask, GuePromoterCoreAllTask, GuePromoterCoreNotataTask, GuePromoterCoreTataTask
from gfmbench_api.tasks.concrete.genomic_benchmarks_tasks import GbDrosophilaEnhancersStarkTask, GbDummyMouseEnhancersEnsemblTask, GbHumanEnhancersCohnTask, GbHumanEnhancersEnsemblTask, GbHumanEnsemblRegulatoryTask, GbHumanNontataPromotersTask, GbHumanOcrEnsemblTask, GbDemoCodingVsIntergenomicSeqsTask, GbDemoHumanOrWormTask
from gfmbench_api.tasks.concrete.nt_benchmark_tasks import NtHistoneH2AFZTask, NtHistoneH3K27acTask, NtHistoneH3K27me3Task, NtHistoneH3K36me3Task, NtHistoneH3K4me1Task, NtHistoneH3K4me2Task, NtHistoneH3K4me3Task, NtHistoneH3K9acTask, NtHistoneH3K9me3Task, NtHistoneH4K20me1Task, NtEnhancersTask, NtEnhancersTypesTask, NtPromoterAllTask, NtPromoterNoTataTask, NtPromoterTataTask, NtSpliceSitesAcceptorsTask, NtSpliceSitesDonorsTask, NtSpliceSitesAllTask
from gfmbench_api.tasks.concrete.ccre_screen_task import CcreScreenTask
from gfmbench_api.tasks.concrete.snatac_brain_cross_species_task import SnatacBrainCrossSpeciesTask
from usage_examples.trainers import GFMFinetuner
from gfmbench_api.tasks.concrete.brca1_task import BRCA1Task
from gfmbench_api.tasks.concrete.opensplice_transversion_task import OpenSpliceTransversionTask
from gfmbench_api.tasks.concrete.clinvar_vepeval_task import VepevalClinvarTask
from gfmbench_api.tasks.concrete.clinvar_indel_task import IndelClinvarTask
from gfmbench_api.tasks.concrete.loleve_causal_eqtl_task import LoleveCausalEqtlTask
from gfmbench_api.tasks.concrete.unsupervised_registry import make_unsupervised

TASK_REGISTRY: dict[str, type] = {
    "vepeval_clinvar":                    VepevalClinvarTask,
    "brca1":                              BRCA1Task,
    "opensplice_transversion":            OpenSpliceTransversionTask,
    "clinvar_indel":                      IndelClinvarTask,
    "loleve_causal_eqtl":                LoleveCausalEqtlTask,
    "lrb_variant_effect_causal_eqtl":    LRBCausalEqtlTask,
    "lrb_variant_effect_pathogenic_omim": LrbVariantEffectPathogenicOmimTask,
    "lrb_regulatory_element_enhancer":   LRBEnhancerTask,
    "lrb_chromatin_features_histone_marks": LRBHistoneMarksTask,
    "lrb_cage_prediction":               LRBCagePredictionTask,
    "bend_variant_effects_disease":       BendVEPDisease,
    "bend_variant_effects_expression":    BendVEPExpression,
    "gue_promoter_all":                   GuePromoterAllTask,
    "gue_splice_site":                    GueSpliceSiteTask,
    "gue_transcription_factor":           GueTranscriptionFactorTask,
    "songlab_clinvar":                    SonglabClinvarTask,
    "traitgym_complex":                   TraitGymComplexTask,
    "traitgym_mendelian":                 TraitGymMendelianTask,
    "var_bench_coding_pathogenicity":     VariantBenchmarksCodingTask,
    "var_bench_non_coding_pathogenicity": VariantBenchmarksNonCodingTask,
    "var_bench_expression":               VariantBenchmarksExpressionTask,
    "var_bench_common_vs_rare":           VariantBenchmarksCommonVsRareTask,
    "var_bench_meqtl":                    VariantBenchmarksMEQTLTask,
    "var_bench_sqtl":                     VariantBenchmarksSQTLTask,
    "c5_splice_orientation":              C5SpliceOrientationTask,
    "c6_rloop_strand":                    C6RLoopStrandTask,
    "c1_ctcf_loops":                      C1CtcfLoopsTask,
    "deephf":                             DeepHFTask,
    "lindel":                             LindelTask,
    "gue_histone_h3": GueHistoneH3Task,
    "gue_histone_h3k14ac": GueHistoneH3K14acTask,
    "gue_histone_h3k36me3": GueHistoneH3K36me3Task,
    "gue_histone_h3k4me1": GueHistoneH3K4me1Task,
    "gue_histone_h3k4me2": GueHistoneH3K4me2Task,
    "gue_histone_h3k4me3": GueHistoneH3K4me3Task,
    "gue_histone_h3k79me3": GueHistoneH3K79me3Task,
    "gue_histone_h3k9ac": GueHistoneH3K9acTask,
    "gue_histone_h4": GueHistoneH4Task,
    "gue_histone_h4ac": GueHistoneH4acTask,
    "gue_mouse": GueMouseTask,
    "gue_promoter_300_notata": GuePromoter300NotataTask,
    "gue_promoter_300_tata": GuePromoter300TataTask,
    "gue_promoter_core_all": GuePromoterCoreAllTask,
    "gue_promoter_core_notata": GuePromoterCoreNotataTask,
    "gue_promoter_core_tata": GuePromoterCoreTataTask,
    "gb_drosophila_enhancers_stark": GbDrosophilaEnhancersStarkTask,
    "gb_dummy_mouse_enhancers_ensembl": GbDummyMouseEnhancersEnsemblTask,
    "gb_human_enhancers_cohn": GbHumanEnhancersCohnTask,
    "gb_human_enhancers_ensembl": GbHumanEnhancersEnsemblTask,
    "gb_human_ensembl_regulatory": GbHumanEnsemblRegulatoryTask,
    "gb_human_nontata_promoters": GbHumanNontataPromotersTask,
    "gb_human_ocr_ensembl": GbHumanOcrEnsemblTask,
    "gb_demo_coding_vs_intergenomic_seqs": GbDemoCodingVsIntergenomicSeqsTask,
    "gb_demo_human_or_worm": GbDemoHumanOrWormTask,
    "nt_histone_h2afz": NtHistoneH2AFZTask,
    "nt_histone_h3k27ac": NtHistoneH3K27acTask,
    "nt_histone_h3k27me3": NtHistoneH3K27me3Task,
    "nt_histone_h3k36me3": NtHistoneH3K36me3Task,
    "nt_histone_h3k4me1": NtHistoneH3K4me1Task,
    "nt_histone_h3k4me2": NtHistoneH3K4me2Task,
    "nt_histone_h3k4me3": NtHistoneH3K4me3Task,
    "nt_histone_h3k9ac": NtHistoneH3K9acTask,
    "nt_histone_h3k9me3": NtHistoneH3K9me3Task,
    "nt_histone_h4k20me1": NtHistoneH4K20me1Task,
    "nt_enhancers": NtEnhancersTask,
    "nt_enhancers_types": NtEnhancersTypesTask,
    "nt_promoter_all": NtPromoterAllTask,
    "nt_promoter_no_tata": NtPromoterNoTataTask,
    "nt_promoter_tata": NtPromoterTataTask,
    "nt_splice_sites_acceptors": NtSpliceSitesAcceptorsTask,
    "nt_splice_sites_donors": NtSpliceSitesDonorsTask,
    "nt_splice_sites_all": NtSpliceSitesAllTask,
    "ccre_screen_classification": CcreScreenTask,
    "snatac_brain_cross_species": SnatacBrainCrossSpeciesTask,
}

# Label-free flavors of the supervised tasks (variant pairs: zero-shot scores; windows: clustering and
# related structure scores; C5/C6: reverse-complement shift; C1: window-pair similarity). They are not
# run by default: pass --unsupervised, or name them (e.g. --tasks gue_promoter_all_unsup).
UNSUPERVISED_SOURCE_TASKS = (
    "lrb_variant_effect_causal_eqtl", "lrb_regulatory_element_enhancer", "lrb_chromatin_features_histone_marks",
    "gue_promoter_all", "gue_splice_site", "gue_transcription_factor",
    "var_bench_coding_pathogenicity", "var_bench_non_coding_pathogenicity", "var_bench_expression",
    "var_bench_common_vs_rare", "var_bench_meqtl", "var_bench_sqtl",
    "c5_splice_orientation", "c6_rloop_strand", "c1_ctcf_loops",
)
UNSUPERVISED_TASK_REGISTRY: dict[str, type] = {
    f"{name}_unsup": make_unsupervised(TASK_REGISTRY[name]) for name in UNSUPERVISED_SOURCE_TASKS
}
# Every task that can be named on the command line
RUNNABLE_TASKS: dict[str, type] = {**TASK_REGISTRY, **UNSUPERVISED_TASK_REGISTRY}

# Model metadata only — adapter modules are imported lazily via get_model_class().
MODEL_REGISTRY = {
    "DNABERT2": {
        "module": "usage_examples.sanity_models.dna_bert2_model",
        "class": "DNABERT2Model",
        "max_length": 2500,
    },
    "DNABERT2_117M": {
        # Any 117M checkpoint from a local directory (--model_path): a HF directory (original DNABERT-2-117M,
        # BPE models) or a tokenizer-arm bundle (Hamiltonian / comparison / single-nucleotide). Mean pooling by
        # default (--pooling cls for the CLS token). max_length is the 512-token training context.
        "module": "usage_examples.sanity_models.dnabert2_bundle_model",
        "class": "DNABERT2LocalModel",
        "max_length": 512,
    },
    "CADUCEUS_PH": {
        # E-044 Caduceus-Ph run directory (--model_path RUN_DIR; arm and tokenizer read from its run_config.json).
        # CLS pooling by default (--pooling mean for the mean of the content tokens); bp cap as DNABERT2_117M.
        "module": "usage_examples.sanity_models.caduceus_local_model",
        "class": "CaduceusLocalModel",
        "max_length": 512,
    },
    "CADUCEUS_PH_8K": {
        # Same as CADUCEUS_PH with the 8,192 bp window used for Caduceus in the VANDAM evaluation
        # (tasks keep their own shorter native windows: min(task default, 8192)).
        "module": "usage_examples.sanity_models.caduceus_local_model",
        "class": "CaduceusLocalModel",
        "max_length": 8192,
    },
    "CADUCEUS_PS_8K": {
        # E-078 / E-082 Caduceus-Ps run directory (rcps=True, complement map from run_config.json), 8,192 bp window.
        "module": "usage_examples.sanity_models.caduceus_ps_local_model",
        "class": "CaduceusPsLocalModel",
        "max_length": 8192,
    },
    "NTV3_ARM": {
        # E-065 NTv3-8M run directory with one tokenizer arm (--model_path RUN_DIR; arm from its run_config.json).
        # Mean pooling over the DNA content tokens by default (--pooling basemean also available). 8,192 bp cap like
        # NTv3_8M (tasks keep their own shorter native windows).
        "module": "usage_examples.sanity_models.ntv3_local_model",
        "class": "NTv3LocalModel",
        "max_length": 8192,
    },
    "NTv3_8M_LOCAL": {
        # The public NTv3_8M_pre checkpoint from a local directory (--model_path DIR with config.json and
        # model.safetensors), pinned modeling code from $NTV3_CODE; identical to NTv3_8M otherwise (the E-065 NUC arm).
        "module": "usage_examples.sanity_models.ntv3_model",
        "class": "NucleotideTransformerV3Model",
        "max_length": 8192,
        "model_kwargs": {"use_autocast": False},
    },
    "DNABERT": {
        "module": "usage_examples.sanity_models.dna_bert_model",
        "class": "DNABERTModel",
        "max_length": 500,
    },
    "Evo2": {
        "module": "usage_examples.sanity_models.evo2_model",
        "class": "Evo2BioNeMoModel",
        "max_length": 8192,
    },
    "NTv3_8M": {
        "module": "usage_examples.sanity_models.ntv3_model",
        "class": "NucleotideTransformerV3Model",
        "max_length": 8192,
        "model_kwargs": {"model_name": "NTv3_8M_pre", "use_autocast": False},
    },
    "NTv3_100M": {
        "module": "usage_examples.sanity_models.ntv3_model",
        "class": "NucleotideTransformerV3Model",
        "max_length": 8192,
        "model_kwargs": {"model_name": "NTv3_100M_pre", "use_autocast": True},
    },
    "HyenaDNA": {
        # LongSafari HyenaDNA tiny 16k (d_model=128); local GFMBench adapter.
        # Cap context at 8192 to match other long-sequence baselines.
        "module": "usage_examples.sanity_models.hyena_dna_model",
        "class": "HyenaDNAModel",
        "max_length": 8192,
        "model_kwargs": {
            "model_name": "LongSafari/hyenadna-tiny-16k-seqlen-d128-hf",
        },
    },
    "IsolatedMock": {
        "module": "usage_examples.sanity_models.isolated_mock_model",
        "class": "IsolatedMockModel",
        "max_length": 128,
    },
    "DNABERT2Small_Hamiltonian": {
        # ham-dna-tokenizer's ~8M-param DNABERT2-style encoder, Hamiltonian tokenizer flavor.
        # Requires --checkpoint_path pointing at a runs/ham/checkpoint-*.pt produced by
        # `ham-dna-tokenizer train-opengenome2-mlm --tokenizer-kind hamiltonian ...`; the
        # matching tokenizer artifact is inferred from that checkpoint path's repo layout
        # (<repo_root>/artifacts/ham-4091.json), so no machine-specific path is hard-coded here.
        "module": "usage_examples.sanity_models.dnabert2_small_model",
        "class": "DNABERT2SmallModel",
        "max_length": 128,
        "model_kwargs": {"tokenizer_kind": "hamiltonian"},
    },
    "DNABERT2Small_BPE": {
        # Same architecture, DNABERT2-style BPE tokenizer flavor.
        # Requires --checkpoint_path pointing at a runs/bpe/checkpoint-*.pt produced by
        # `ham-dna-tokenizer train-opengenome2-mlm --tokenizer-kind bpe ...`; the matching
        # tokenizer artifact is inferred the same way (<repo_root>/artifacts/bpe-4096/tokenizer.json).
        "module": "usage_examples.sanity_models.dnabert2_small_model",
        "class": "DNABERT2SmallModel",
        "max_length": 128,
        "model_kwargs": {"tokenizer_kind": "bpe"},
    },
    "DNABERT2Small_Nucleotide": {
        # Same architecture, single-nucleotide tokens (one base per token, no tokenizer file).
        # Requires --checkpoint_path pointing at a runs/nucleotide/checkpoint-*.pt produced by
        # `ham-dna-tokenizer train-opengenome2-mlm --tokenizer-kind nucleotide --context-length 512 ...`.
        "module": "usage_examples.sanity_models.dnabert2_small_model",
        "class": "DNABERT2SmallModel",
        "max_length": 512,
        "model_kwargs": {"tokenizer_kind": "nucleotide"},
    },
    "DNABERT2Small_Comparison": {
        # Same architecture, tokenizers from `train-opengenome2-mlm --tokenizer-kind comparison`
        # (ham-og2-comparison-tokenizer-v1 artifacts: H2-F, H2-Z, HK-F, HK-Z, PAIR).
        "module": "usage_examples.sanity_models.dnabert2_small_model",
        "class": "DNABERT2SmallModel",
        "max_length": 128,
        "model_kwargs": {"tokenizer_kind": "comparison"},
    },
}


def get_model_class(model_name: str):
    """Import and return the model adapter class for the given registry key."""
    spec = MODEL_REGISTRY[model_name]
    try:
        module = importlib.import_module(spec["module"])
        return getattr(module, spec["class"])
    except ImportError as exc:
        raise ImportError(f"Failed to import {model_name} from {spec['module']}") from exc


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run benchmark tasks on a model")
    parser.add_argument(
        "--csv_path",
        type=str,
        required=True,
        help="CSV path for the benchmark report (loads existing if present, saves here)"
    )
    parser.add_argument(
        "--report_algo_name",
        type=str,
        default="my_algo",
        help="Name for this model in the report"
    )
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default=None,
        help="Checkpoint to load (set to None to use default HuggingFace weights)"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="Local model directory: a Hugging Face directory for DNABERT2 (instead of the hub model), "
             "or a HF/bundle directory for DNABERT2_117M.",
    )
    parser.add_argument(
        "--tokenizer_path",
        type=str,
        default=None,
        help="Tokenizer artifact for DNABERT2Small_* models. By default it is located from the "
             "checkpoint's run.json and verified against the checksum the checkpoint recorded."
    )
    parser.add_argument(
        "--pooling",
        type=str,
        default=None,
        choices=["mean", "cls", "basemean"],
        help="Sequence embedding for DNABERT2Small_* and DNABERT2_117M models: mean of the content tokens "
             "(default) or the CLS token. DNABERT2 (original wrapper) defaults to cls. CADUCEUS_PH also has "
             "basemean: token mean weighted by bases per token (its default)."
    )
    parser.add_argument(
        "--linear_prob",
        action="store_true",
        help="If set, train only the projection layer for supervised tasks (linear probing). "
             "Otherwise, run full fine-tuning."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="DNABERT2",
        choices=list(MODEL_REGISTRY.keys()),
        help="Model to use for benchmarking",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Number of epochs to fine-tune for supervised tasks (default: 3)"
    )
    parser.add_argument(
        "--task_epochs",
        nargs="*",
        default=[],
        metavar="TASK=N",
        help="Per-task fine-tuning epochs overriding --epochs, e.g. --task_epochs lindel=100.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for deterministic benchmark evaluation (default: 0)"
    )
    parser.add_argument(
        "--disable_safe_model_call",
        action="store_true",
        help="If set, model methods are called directly without try-except wrapper, "
             "allowing exceptions to propagate for debugging."
    )
    
    parser.add_argument(
        "--cache_size",
        type=float,
        default=None,
        help="Cache RAM limit in GB. 0 disables caching. None for unlimited.",
    )
    parser.add_argument(
        '--root_data_dir_path',
        type=str,
        required=True,
        help="Root data directory path. Datasets will be downloaded to this directory"
    )

    parser.add_argument(
        "--sanity_check_mode",
        action="store_true",
        help="If set, limit each dataset to 100 samples for quick testing.",
    )
    parser.add_argument(
        "--max_num_samples",
        type=int,
        default=None,
        help="Limit each dataset to this many samples (default: use full datasets). "
             "Overrides the 100-sample limit of --sanity_check_mode.",
    )
    parser.add_argument(
        "--tasks",
        nargs="*",
        default=None,
        metavar="TASK",
        help="Run only these tasks (default: all registered tasks). "
             "Applied before --exclude_tasks.",
    )
    parser.add_argument(
        "--exclude_tasks",
        nargs="*",
        default=[],
        metavar="TASK",
        help="Task names to skip (e.g. --exclude_tasks vepeval_clinvar).",
    )
    parser.add_argument(
        "--shard_rank",
        type=int,
        default=0,
        help="Index of this process among --shard_world processes that split each "
             "zero-shot task's batches (see run_benchmark_parallel.py; default: 0).",
    )
    parser.add_argument(
        "--shard_world",
        type=int,
        default=1,
        help="Number of processes sharing each zero-shot task (default: 1 = no sharding). "
             "Requires --shard_dir and only zero-shot tasks.",
    )
    parser.add_argument(
        "--shard_run_id",
        type=str,
        default=None,
        help="Token shared by all shards of one launch; shard files from other runs are ignored.",
    )
    parser.add_argument(
        "--shard_dir",
        type=str,
        default=None,
        help="Directory where shards exchange per-batch metric state.",
    )
    parser.add_argument(
        "--disable_prefetch",
        action="store_true",
        help="Do not overlap next-batch tokenization with GPU inference (for A/B timing).",
    )
    parser.add_argument(
        "--unsupervised",
        action="store_true",
        help="Also run the unsupervised (label-free) flavors of the supervised tasks, named "
             "<task>_unsup. They are also selected when named in --tasks / --include_tasks.",
    )
    parser.add_argument(
        "--include_tasks",
        nargs="*",
        default=None,
        metavar="TASK",
        help="Run only these task names (default: all registered tasks).",
    )
    parser.add_argument(
        "--shard",
        type=str,
        default=None,
        metavar="I/N",
        help="Run only shard I (0-based) of N: after include/exclude filtering, tasks are "
             "dealt round-robin to shards. Use one process (and GPU) per shard, each with "
             "its own --csv_path; see usage_examples/run_benchmark_sharded.sh.",
    )
    return parser.parse_args(argv)


def select_task_names(include_tasks, exclude_tasks, shard, with_unsupervised=False):
    """Registry task names to run, after include/exclude filtering and sharding.

    Unsupervised flavors are part of the pool only with ``with_unsupervised`` or when named in
    ``include_tasks``; the default pool is TASK_REGISTRY.
    """
    named = set(include_tasks or ())
    names = list(RUNNABLE_TASKS if with_unsupervised else TASK_REGISTRY)
    names += [n for n in UNSUPERVISED_TASK_REGISTRY if n in named and n not in names]
    if include_tasks is not None:
        unknown = [n for n in include_tasks if n not in RUNNABLE_TASKS]
        if unknown:
            raise ValueError(f"Unknown task(s) in --include_tasks: {unknown}")
        names = [n for n in names if n in include_tasks]
    names = [n for n in names if n not in exclude_tasks]
    if shard is not None:
        try:
            index, count = (int(x) for x in shard.split("/"))
        except ValueError:
            raise ValueError(f"--shard must look like I/N, got {shard!r}") from None
        if count < 1 or not 0 <= index < count:
            raise ValueError(f"--shard {shard}: need 0 <= I < N")
        # Round-robin by registry order; task cost is unknown here, so shards may be unbalanced.
        names = names[index::count]
    return names


def set_seed(seed: int):
    """Set random seed for reproducibility across all random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    try:
        torch.use_deterministic_algorithms(True, warn_only=False)
    except AttributeError:
        try:
            torch.set_deterministic(True)
        except AttributeError:
            pass

    # Only affects subprocesses: the hash seed of this interpreter is fixed at startup.
    os.environ["PYTHONHASHSEED"] = str(seed)


def _format_elapsed(seconds: float) -> str:
    """Human-readable duration for console logs."""
    if seconds >= 3600:
        hours, rem = divmod(int(seconds), 3600)
        minutes, secs = divmod(rem, 60)
        return f"{hours}h {minutes}m {secs}s"
    if seconds >= 60:
        minutes, secs = divmod(int(seconds), 60)
        return f"{minutes}m {secs}s"
    return f"{seconds:.1f}s"


def main(argv=None):
    # Initialize logging
    logutils.init_logger()
    
    args = parse_args(argv)
    
    # Set device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logging.info(f"Using device: {device}")

    seed = args.seed
    set_seed(seed)
    logging.info(f"Random seed set to: {seed} (deterministic evaluation)")
    
    # Path to the root data directory
    root_data_dir_path = args.root_data_dir_path
    
    # CSV path for the benchmark report (loads existing if present, saves here)
    csv_path = args.csv_path

    # Initialize the benchmark report
    report = BenchmarkReport(csv_path=csv_path)

    # Model configuration
    report_algo_name = args.report_algo_name
    
    checkpoint_path = args.checkpoint_path


    if args.shard_world > 1 and not (args.shard_dir and args.shard_run_id):
        raise ValueError("--shard_world > 1 requires --shard_dir and --shard_run_id.")
    unknown_tasks = set(args.tasks or []) - set(RUNNABLE_TASKS)
    if unknown_tasks:
        raise ValueError(f"Unknown task name(s): {sorted(unknown_tasks)}")

    if args.model == "Evo2" and not args.linear_prob:
        raise ValueError("Evo2 does not support full fine-tuning. Use --linear_prob for Evo2 benchmarks.")
    if not args.linear_prob:
        for name, cls in TASK_REGISTRY.items():
            if name not in args.exclude_tasks and issubclass(cls, BaseGFMSupervisedRegressionTask):
                raise ValueError(
                    f"{name} is a regression task, which supports only a frozen backbone. "
                    "Use --linear_prob or --exclude_tasks."
                )
    ModelClass = get_model_class(args.model)
    max_length = MODEL_REGISTRY[args.model]["max_length"]
    model_init_kwargs = dict(MODEL_REGISTRY[args.model].get("model_kwargs", {}))
    if args.tokenizer_path:
        if MODEL_REGISTRY[args.model]["class"] != "DNABERT2SmallModel":
            raise ValueError("--tokenizer_path is only supported for DNABERT2Small_* models")
        model_init_kwargs["tokenizer_path"] = args.tokenizer_path
    if args.model_path:
        if MODEL_REGISTRY[args.model]["class"] == "DNABERT2Model":
            model_init_kwargs["model_name"] = args.model_path
        elif MODEL_REGISTRY[args.model]["class"] in ("DNABERT2LocalModel", "CaduceusLocalModel", "CaduceusPsLocalModel", "NTv3LocalModel"):
            model_init_kwargs["model_path"] = args.model_path
        elif args.model == "NTv3_8M_LOCAL":
            model_init_kwargs["model_name"] = args.model_path
        else:
            raise ValueError("--model_path is only supported for DNABERT2, DNABERT2_117M, CADUCEUS_PH, NTV3_ARM and NTv3_8M_LOCAL")
    if args.pooling:
        if MODEL_REGISTRY[args.model]["class"] not in ("DNABERT2SmallModel", "DNABERT2LocalModel", "CaduceusLocalModel", "CaduceusPsLocalModel", "NTv3LocalModel", "DNABERT2Model"):
            raise ValueError("--pooling is only supported for DNABERT2, DNABERT2_117M and DNABERT2Small_* models")
        if args.pooling == "basemean" and MODEL_REGISTRY[args.model]["class"] not in ("CaduceusLocalModel", "NTv3LocalModel"):
            raise ValueError("--pooling basemean is only supported for CADUCEUS_PH and NTV3_ARM")
        model_init_kwargs["pooling"] = args.pooling
    if args.checkpoint_path and MODEL_REGISTRY[args.model]["class"] in ("DNABERT2LocalModel", "CaduceusLocalModel", "NTv3LocalModel"):
        raise ValueError("--checkpoint_path is not supported for DNABERT2_117M / CADUCEUS_PH; use --model_path")

    task_epochs = {}
    for item in args.task_epochs:
        name, sep, count = item.partition("=")
        if not sep or name not in RUNNABLE_TASKS or not count.isdigit() or int(count) < 1:
            raise ValueError(f"--task_epochs expects TASK=N with a registered task and N >= 1, got {item!r}")
        task_epochs[name] = int(count)

    logging.info(f"Model: {args.model}, Max sequence length: {max_length}")
    
    def build_model():
        """Create a fresh model (and load the checkpoint, if any)."""
        new_model = ModelClass(device=device, max_length=max_length, **model_init_kwargs)
        if checkpoint_path:
            logging.info(f"Loading checkpoint: {checkpoint_path}")
            new_model.load_checkpoint(checkpoint_path)
        return new_model

    def release_model() -> None:
        """Free GPU memory held by models that were just dropped."""
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


    # Task configuration for DNABERT-2 (max 512 tokens by default, can extrapolate longer)
    # Supported keys: max_sequence_length, batch_size, num_workers, max_num_samples, disable_safe_model_call, cache_size
    # Set to None for models with no sequence length limit (e.g., HyenaDNA)
    task_config = {
        "max_sequence_length": max_length,
        "batch_size": 32,
        "num_workers": 0,
        "max_num_samples": None,
        "disable_safe_model_call": args.disable_safe_model_call,
        "cache_size": args.cache_size,
        "prefetch": not args.disable_prefetch,
    }
    if args.shard_world > 1:
        task_config["shard"] = {
            "rank": args.shard_rank,
            "world": args.shard_world,
            "dir": args.shard_dir,
            "run_id": args.shard_run_id,
        }

    if args.cache_size is None:
        logging.warning(
            "cache_size not set; caches are unlimited (RAM). "
            "Pass --cache_size N (GB) to cap cache RAM."
        )
    else:
        logging.info(f"cache_size={args.cache_size} GB")

    if args.max_num_samples is not None:
        task_config["max_num_samples"] = args.max_num_samples
        logging.info(f"Limiting to {args.max_num_samples} samples per dataset")
    elif args.sanity_check_mode:
        task_config["max_num_samples"] = 100
        logging.info("SANITY CHECK MODE: Limiting to 100 samples per dataset")
    else:
        logging.info("Using full datasets (max_num_samples=None)")

    # Tasks are instantiated lazily (one at a time, in the loop below) so only one dataset is
    # held in RAM at a time, and a shard only builds the datasets of its own tasks.
    with_unsupervised = args.unsupervised or any(n in UNSUPERVISED_TASK_REGISTRY for n in (args.tasks or ()))
    task_names = select_task_names(args.include_tasks, args.exclude_tasks, args.shard, with_unsupervised)
    if args.tasks is not None:
        task_names = [n for n in task_names if n in args.tasks]
    if args.shard_world > 1:
        not_shardable = [n for n in task_names if not issubclass(RUNNABLE_TASKS[n], BaseGFMZeroShotTask)]
        if not_shardable:
            raise ValueError(
                f"Task(s) {not_shardable} are not zero-shot tasks and cannot be sharded; "
                "run them with --shard_world 1."
            )
    # Zero-shot tasks first (stable sort keeps registry order within each group) so the
    # shared model is built once instead of being rebuilt after every fine-tuning task.
    task_names.sort(key=lambda n: not issubclass(RUNNABLE_TASKS[n], BaseGFMZeroShotTask))

    # Training parameters for fine-tuning tasks
    training_params = {
        "num_epochs": args.epochs,
        "lr": 3e-5,
        "optimizer": "AdamW",
        "weight_decay": 0.01,
        "only_proj_layer": args.linear_prob,
        "batch_size": 32,
        "num_workers": 0,
    }

    logging.info(f"********* Number of tasks: {len(task_names)} *********")
    logging.info(f"Tasks: {task_names}")
    logging.info(f"Model: {args.model}")
    logging.info(
        f"Training mode: {'Linear Probing' if training_params['only_proj_layer'] else 'Full Fine-tuning'}"
    )
    logging.info(f"Fine-tuning epochs: {args.epochs}")

    benchmark_start = time.perf_counter()

    # Zero-shot tasks never mutate the model, so they share one instance (built lazily).
    # Fine-tuning tasks train in place, and the projection layer's init depends on the RNG
    # state left by model construction, so each of those gets a fresh model.
    shared_model = None

    # Run each task
    for registry_name in task_names:
        task_start = time.perf_counter()
        # Seed before dataset construction so a task's data does not depend on which
        # tasks ran before it (needed for sharded runs to match a serial run).
        set_seed(seed)
        task = RUNNABLE_TASKS[registry_name](
            root_data_dir_path=root_data_dir_path, task_config=task_config
        )
        task_name = task.get_task_name()
        logging.info(f"{'='*50}")
        logging.info(f"Running task: {task_name}")
        logging.info(f"{'='*50}")

        # Get task attributes
        task_attrs = task.get_task_attributes()
        has_finetuning_data = task_attrs.get("has_finetuning_data", False)
        if args.shard_world > 1 and has_finetuning_data:
            raise ValueError(
                f"Task '{task_name}' has fine-tuning data and cannot be sharded; "
                "run it with --shard_world 1."
            )

        # Re-seed before each task for deterministic model/projection initialization
        set_seed(seed)

        finetuner = train_loader = train_dataset = None
        if has_finetuning_data:
            # Drop the shared model first so two large models never sit on the GPU together.
            shared_model = None
            release_model()
            model = build_model()
            hidden_dim = model.get_hidden_dim()
            task_type = task_attrs["task_type"]
            if task_type not in ("classification", "regression"):
                raise NotImplementedError(
                    f"The usage-example fine-tuner does not support task_type={task_type!r}."
                )
            num_labels = task_attrs["num_labels"]
            classification_mode = task_attrs["classification_mode"]
            is_variant_effect = task_attrs["is_variant_effect_prediction"]
            if task_type == "regression":
                num_classes = 1
                num_outputs = num_labels
                num_bins = task_attrs["num_bins"]
            else:
                num_classes = task_attrs["num_classes"]
                num_outputs = (
                    num_classes
                    if num_labels == 1
                    else num_labels if num_classes == 2 else num_labels * num_classes
                )
                num_bins = 1
            
            train_dataset = task.get_finetune_dataset()

            generator = torch.Generator()
            generator.manual_seed(seed)

            train_loader = DataLoader(
                train_dataset,
                batch_size=training_params["batch_size"],
                shuffle=True,
                num_workers=training_params["num_workers"],
                generator=generator,
            )
            
            finetuner = GFMFinetuner(
                model=model,
                train_loader=train_loader,
                hidden_dim=hidden_dim,
                num_outputs=num_outputs,
                num_epochs=task_epochs.get(registry_name, training_params["num_epochs"]),
                lr=training_params["lr"],
                optimizer_name=training_params["optimizer"],
                weight_decay=training_params["weight_decay"],
                only_proj_layer=training_params["only_proj_layer"],
                classification_mode=classification_mode,
                num_labels=num_labels,
                num_classes=num_classes,
                is_variant_effect_prediction=is_variant_effect,
                cache_size=args.cache_size,
                task_type=task_type,
                num_bins=num_bins,
                device=device
            )
            
            logging.info("Fine-tuning...")
            test_model = finetuner.fine_tune()
        else:
            # For zero-shot tasks, use model directly
            logging.info("Zero-shot task detected. Skipping fine-tuning.")
            if shared_model is None:
                shared_model = build_model()
            model = test_model = shared_model

        # Evaluate on test set
        logging.info("Evaluating...")
        test_model.eval()
        scores = task.eval_test_set(test_model)

        if hasattr(test_model, "clear_ref_cache"):
            test_model.clear_ref_cache()

        if scores is None:
            # Sharded run: another shard finishes last and reports the merged scores.
            logging.info(
                f"Shard {args.shard_rank}/{args.shard_world} of '{task_name}' done; "
                "scores are reported by the last shard to finish."
            )
        else:
            logging.info(f"Test scores for {task_name}: {scores}")
            # Add scores to report and save immediately
            report.add_scores(task_name, report_algo_name, scores)
            report.save_csv()
            logging.info(f"Saved progress to: {csv_path}")

        # Release this task's data (and its fine-tuned model) before the next task is built.
        test_model = model = finetuner = train_loader = train_dataset = task = None
        if has_finetuning_data:
            release_model()

        task_elapsed = time.perf_counter() - task_start
        logging.info(
            f"Task '{task_name}' elapsed: {_format_elapsed(task_elapsed)} "
            f"({task_elapsed:.1f}s)"
        )

    total_elapsed = time.perf_counter() - benchmark_start
    logging.info(
        f"Total benchmark elapsed: {_format_elapsed(total_elapsed)} "
        f"({total_elapsed:.1f}s)"
    )

    # Print final report
    logging.info(f"{'='*50}")
    logging.info(f"Benchmark complete! Report saved to: {csv_path}")
    logging.info(f"{'='*50}")
    logging.info(report)


if __name__ == "__main__":
    main()
    logging.info("Benchmark completed!")

