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

# Third-party notices for this file (THIRD_PARTY_NOTICES.md):
# - evolen_hparams.json is derived from https://github.com/HN020719/EvoLen (MIT)
"""EvoLen downstream protocol: task mapping, per-task fine-tuning settings and Table-1 groups.

Settings come from the authors' public manifest (see ``evolen_hparams.json``). They are keyed by
``<benchmark>/<task>`` (e.g. ``GUE/EMP/H3``, ``NT/H2AFZ``); this module maps GFMBench-api task names onto
those keys. Tasks that GFMBench-api merges (``gue_mouse`` = mouse/0..4, ``gue_transcription_factor`` =
tf/0..4) get the median epochs / weight decay / warmup of their members (``approximate=True``).
"""
import json
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

HPARAMS_PATH = Path(__file__).resolve().parent / "evolen_hparams.json"

_HISTONE_GUE = {m.lower(): m for m in "H3 H3K14ac H3K36me3 H3K4me1 H3K4me2 H3K4me3 H3K79me3 H3K9ac H4 H4ac".split()}
_HISTONE_NT = {m.lower(): m for m in "H2AFZ H3K27ac H3K27me3 H3K36me3 H3K4me1 H3K4me2 H3K4me3 H3K9ac H3K9me3 H4K20me1".split()}
_GB = ("demo_coding_vs_intergenomic_seqs demo_human_or_worm drosophila_enhancers_stark dummy_mouse_enhancers_ensembl "
       "human_enhancers_cohn human_enhancers_ensembl human_ensembl_regulatory human_nontata_promoters "
       "human_ocr_ensembl").split()
_NT_OTHER = ("enhancers enhancers_types promoter_all promoter_no_tata promoter_tata splice_sites_acceptors "
             "splice_sites_all splice_sites_donors").split()

# GFMBench-api task name -> manifest key(s)
TASK_TO_MANIFEST: Dict[str, List[str]] = {}
for _t in _GB:
    TASK_TO_MANIFEST[f"gb_{_t}"] = [f"GBM/{_t}"]
for _low, _m in _HISTONE_GUE.items():
    TASK_TO_MANIFEST[f"gue_histone_{_low}"] = [f"GUE/EMP/{_m}"]
TASK_TO_MANIFEST.update({
    "gue_mouse": [f"GUE/mouse/{i}" for i in range(5)],
    "gue_promoter_all": ["GUE/prom/prom_300_all"],
    "gue_promoter_300_notata": ["GUE/prom/prom_300_notata"],
    "gue_promoter_300_tata": ["GUE/prom/prom_300_tata"],
    "gue_promoter_core_all": ["GUE/prom/prom_core_all"],
    "gue_promoter_core_notata": ["GUE/prom/prom_core_notata"],
    "gue_promoter_core_tata": ["GUE/prom/prom_core_tata"],
    "gue_splice_site": ["GUE/splice/reconstructed"],
    "gue_transcription_factor": [f"GUE/tf/{i}" for i in range(5)],
    "ccre_screen_classification": ["multi-SCREEN/allchr_csv"],
    "snatac_brain_cross_species": ["multi-ATAC/human_mouse_superclass_allchr"],
})
for _low, _m in _HISTONE_NT.items():
    TASK_TO_MANIFEST[f"nt_histone_{_low}"] = [f"NT/{_m}"]
for _t in _NT_OTHER:
    TASK_TO_MANIFEST[f"nt_{_t}"] = [f"NT/{_t}"]

# Table 1 groups (membership verified by the paper's own arithmetic, e.g. Inv = 3 tasks).
GROUPS: Dict[str, List[str]] = {
    "EMP": [f"gue_histone_{m}" for m in _HISTONE_GUE],
    "Mouse": ["gue_mouse"],
    "P3": ["gue_promoter_all", "gue_promoter_300_notata", "gue_promoter_300_tata"],
    "PC": ["gue_promoter_core_all", "gue_promoter_core_notata", "gue_promoter_core_tata"],
    "GUE-Splice": ["gue_splice_site"],
    "TF": ["gue_transcription_factor"],
    "HR": ["gb_human_enhancers_cohn", "gb_human_enhancers_ensembl", "gb_human_ensembl_regulatory",
           "gb_human_nontata_promoters", "gb_human_ocr_ensembl"],
    "ME": ["gb_dummy_mouse_enhancers_ensembl"],
    "Inv": ["gb_demo_coding_vs_intergenomic_seqs", "gb_demo_human_or_worm", "gb_drosophila_enhancers_stark"],
    "His": [f"nt_histone_{m}" for m in _HISTONE_NT],
    "Enh": ["nt_enhancers", "nt_enhancers_types"],
    "Pro": ["nt_promoter_all", "nt_promoter_no_tata", "nt_promoter_tata"],
    "NT-Splice": ["nt_splice_sites_acceptors", "nt_splice_sites_donors", "nt_splice_sites_all"],
    "cCRE": ["ccre_screen_classification"],
    "ATAC": ["snatac_brain_cross_species"],
}
EVOLEN_TASKS: List[str] = [t for members in GROUPS.values() for t in members]
# Groups where GFMBench-api merges several EvoLen tasks into one, so the group score is approximate.
MERGED_GROUPS = ("Mouse", "TF")


@dataclass(frozen=True)
class TaskHParams:
    lr: float
    weight_decay: float
    warmup_ratio: float
    epochs: int
    batch_size: int
    fp16: bool
    max_length_tokens: int
    seed: int
    approximate: bool = False


def available_sets(path: Path = HPARAMS_PATH) -> List[str]:
    with open(path) as f:
        return sorted(json.load(f)["sets"])


def load_hparams(hparam_set: str, path: Path = HPARAMS_PATH) -> Dict[str, TaskHParams]:
    """Per-GFMBench-task settings of one manifest set (e.g. ``evolen-100k``)."""
    with open(path) as f:
        sets = json.load(f)["sets"]
    if hparam_set not in sets:
        raise ValueError(f"Unknown hparam set {hparam_set!r}; choose from {sorted(sets)}")
    rows = sets[hparam_set]
    out: Dict[str, TaskHParams] = {}
    for task, keys in TASK_TO_MANIFEST.items():
        members = [rows[k] for k in keys]

        def med(name):
            return statistics.median(m[name] for m in members)

        out[task] = TaskHParams(
            lr=float(med("lr")),
            weight_decay=float(med("weight_decay")),
            warmup_ratio=float(med("warmup_ratio")),
            epochs=int(round(med("epochs"))),
            batch_size=int(members[0]["batch_size"]),
            fp16=sum(m["fp16"] for m in members) * 2 > len(members),
            max_length_tokens=max(m["max_length_tokens"] for m in members),
            seed=int(members[0]["seed"]),
            approximate=len(members) > 1,
        )
    return out


def group_scores(task_scores: Dict[str, Optional[float]]) -> Dict[str, Dict[str, object]]:
    """Mean MCC (x100, as in Table 1) per group over the tasks that have a score.

    Returns ``{group: {"mean_mcc": float|None, "n": scored, "of": total, "approximate": bool}}``.
    """
    out = {}
    for group, members in GROUPS.items():
        vals = [task_scores[t] for t in members if task_scores.get(t) is not None]
        out[group] = {
            "mean_mcc": 100.0 * sum(vals) / len(vals) if vals else None,
            "n": len(vals),
            "of": len(members),
            "approximate": group in MERGED_GROUPS,
        }
    return out
