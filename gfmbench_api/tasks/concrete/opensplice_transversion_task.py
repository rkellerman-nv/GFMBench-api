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

"""Zero-shot within-position ranking of splicing-disruptive substitutions (OpenSplice-style saturation data).

For each position with three measured alternative alleles the model scores every alt as
``s_i = 1 - cos(E_ref, E_alt_i)`` (E = the model's sequence representative, ``infer_sequence_to_sequence``
output 2) and is compared with the measured ``y_i = |dPSI_i|`` *within the position*. No training, no labels
are used by the model; the task suits any checkpoint (e.g. each tokenizer arm of a comparison).

Reported (see ``gfmbench_api/utils/splice_ranking.py``): top-1 accuracy (chance 1/3), pairwise concordance
(1/2), transversion-pair accuracy (1/2), within-exon Spearman (0), each with a gene-bootstrap 95% interval;
the same on positions away from the canonical splice sites; a model-free, gene-held-out substitution-identity
baseline; and the transversion-pair accuracy split into "reversal" pairs (the identity prior picks the wrong alt)
and "consistent" pairs. Experimentally indistinguishable comparisons are excluded using a predefined threshold.

Data: downloaded automatically on first use (``gfmbench_api/utils/opensplice_data.py``): Supplementary Table 4 of the
OpenSplice preprint, reduced to its substitutions and checked against hg38 (``<root>/reference_genome/hg38.fa``,
fetched if missing); the sequence windows are cut from hg38. The prepared table is
``<root>/opensplice_transversion/opensplice.parquet`` (or ``.csv``, used as is) with one row per variant:

  gene, exon_id        grouping keys (exon_id unique across genes)
  pos                  position (integer, unique within an exon)
  ref, alt             single bases, in the orientation of the sequence supplied (hg38 forward strand for the automatic build)
  delta_psi            measured change in exon inclusion (signed; |.| is used)
  delta_psi_se         optional standard error of delta_psi (else only ``min_delta`` is applied)
  dist_to_splice_site  optional distance in nt from the position to the nearest splice-site window (0 inside)
  ref_seq, var_offset  reference sequence around the variant and the 0-based index of the variant in it
                       (alternatively ``chrom`` + 1-based hg38 ``pos``, forward strand: what the automatic build produces)

Positions that do not have exactly the three alts are dropped. ``task_config`` keys (besides the base ones):
``min_delta`` (0.05), ``z`` (2.0), ``min_exon_variants`` (30), ``canonical_margin`` (3), ``n_boot`` (200),
``seed`` (0), ``baseline_folds`` (5). Set GFMBENCH_DUMP_DIR to save per-variant scores, which, with
``splice_ranking.paired_bootstrap_difference``, give paired gene-bootstrap differences between two models.
"""
import os
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from gfmbench_api.tasks.base.base_gfm_zero_shot_task import BaseGFMZeroShotTask
from gfmbench_api.utils import splice_ranking as sr
from gfmbench_api.utils.opensplice_data import ensure_opensplice_table

DUMP_DIR_ENV = "GFMBENCH_DUMP_DIR"
DUMP_TAG_ENV = "GFMBENCH_DUMP_TAG"
_REQUIRED = ("gene", "exon_id", "pos", "ref", "alt", "delta_psi")


def _crop(seq: str, offset: int, length: int) -> tuple:
    """Window of at most ``length`` bases around ``offset``; returns (window, variant index in window)."""
    start = max(0, offset - length // 2)
    end = min(len(seq), start + length)
    start = max(0, end - length)
    return seq[start:end], offset - start


class OpenSpliceTransversionTask(BaseGFMZeroShotTask):
    """Within-position ranking of the three alts of every position by |dPSI| (zero-shot, embedding distance)."""

    def get_task_name(self) -> str:
        return "opensplice_transversion"

    def _get_default_max_seq_len(self) -> int:
        return 1024

    def get_conditional_input_meta_data_frame(self):
        return None

    def use_reference_cache(self) -> bool:
        return False

    def _is_snv_only(self) -> bool:
        return True

    def _get_additional_metrics(self) -> List[tuple]:
        return []

    def _update_additional_metrics(self, *args, **kwargs) -> None:
        return None

    # ---- data ----
    def _load_rows(self) -> pd.DataFrame:
        data_dir = os.path.join(self.root_data_dir_path, self._get_task_data_dir_name())
        readers = (("opensplice.parquet", pd.read_parquet), ("opensplice.csv", pd.read_csv))
        if not any(os.path.exists(os.path.join(data_dir, name)) for name, _ in readers):
            ensure_opensplice_table(data_dir, self._genome_path())
        for name, reader in readers:
            path = os.path.join(data_dir, name)
            if os.path.exists(path):
                df = reader(path)
                break
        missing = [c for c in _REQUIRED if c not in df.columns]
        if missing:
            raise ValueError(f"opensplice table lacks columns {missing}")
        if "ref_seq" not in df.columns and not {"chrom"} <= set(df.columns):
            raise ValueError("opensplice table needs either ref_seq + var_offset or chrom (hg38 windows)")
        df = df.copy()
        df["ref"], df["alt"] = df["ref"].str.upper(), df["alt"].str.upper()
        df = df[df["ref"].isin(list("ACGT")) & df["alt"].isin(list("ACGT")) & (df["ref"] != df["alt"])]
        return df[np.isfinite(df["delta_psi"].astype(float))]

    def _genome_path(self) -> str:
        return os.path.join(self.root_data_dir_path, "reference_genome", "hg38.fa")

    def _windows(self, df: pd.DataFrame):
        """Yield per row (ref_window, alt_window); raises when the stated ref base disagrees with the sequence."""
        length = self.max_sequence_length
        genome = None
        if "ref_seq" not in df.columns:
            from pyfaidx import Fasta
            genome = Fasta(self._genome_path())
        for row in df.itertuples(index=False):
            if genome is None:
                window, idx = _crop(str(row.ref_seq).upper(), int(row.var_offset), length)
            else:
                chrom, p0 = str(row.chrom), int(row.pos) - 1
                lo = max(0, p0 - length // 2)
                hi = min(len(genome[chrom]), lo + length)
                lo = max(0, hi - length)
                window, idx = genome[chrom][lo:hi].seq.upper(), p0 - lo
            if window[idx] != row.ref:
                raise ValueError(f"reference base mismatch for {row.exon_id}:{row.pos}: table {row.ref}, sequence {window[idx]}")
            yield window, window[:idx] + row.alt + window[idx + 1:]

    def _create_test_dataset(self):
        df = self._load_rows()
        rows = []
        for r, (ref_w, alt_w) in zip(df.to_dict("records"), self._windows(df)):
            rows.append({"gene": str(r["gene"]), "exon": str(r["exon_id"]), "pos": int(r["pos"]), "ref": r["ref"],
                         "alt": r["alt"], "y": abs(float(r["delta_psi"])),
                         "y_se": float(r["delta_psi_se"]) if r.get("delta_psi_se") is not None and np.isfinite(r.get("delta_psi_se", np.nan)) else None,
                         "dist": float(r["dist_to_splice_site"]) if r.get("dist_to_splice_site") is not None and np.isfinite(r.get("dist_to_splice_site", np.nan)) else None,
                         "ref_w": ref_w, "alt_w": alt_w})
        groups, _ = sr.group_rows(rows)
        if self.max_num_samples is not None:  # limit by positions, keeping whole positions
            keep = np.random.default_rng(self.task_config.get("seed", 0)).permutation(len(groups))
            groups = [groups[i] for i in sorted(keep[: max(1, self.max_num_samples // 3)])]
        if not groups:
            raise ValueError("no position with three alternative alleles")
        self._groups = groups
        self._table = sr.build_position_table(r for g in groups for r in g)
        # dataset item: (reference window, three alternative windows)
        return [(g[0]["ref_w"], [m["alt_w"] for m in g]) for g in groups]

    # ---- evaluation ----
    def eval_test_set(self, model: Any) -> Optional[Dict[str, Optional[float]]]:
        if self.shard is not None:
            raise NotImplementedError("opensplice_transversion does not support sharded evaluation")
        return self._eval_dataset(model, self.test_dataset)

    def _eval_dataset(self, model: Any, dataset: Any, shard=None) -> Dict[str, Optional[float]]:
        scores = np.zeros((len(dataset), 3))
        for start in range(0, len(dataset), self.batch_size):
            chunk = dataset[start:start + self.batch_size]
            refs = [c[0] for c in chunk]
            alts = [a for c in chunk for a in c[1]]
            ref_rep = self._representative(model, refs)
            alt_rep = self._representative(model, alts).reshape(len(chunk), 3, -1)
            scores[start:start + len(chunk)] = 1.0 - self._cosine(ref_rep[:, None, :], alt_rep)
        scores = np.round(scores, 10)  # float noise must not break exact ties between identical embeddings
        self._maybe_dump(scores)
        cfg = self.task_config
        results = sr.evaluate(
            self._table, scores, min_delta=cfg.get("min_delta", 0.05), z=cfg.get("z", 2.0),
            min_exon_variants=cfg.get("min_exon_variants", 30), canonical_margin=cfg.get("canonical_margin", 3),
            n_boot=cfg.get("n_boot", 200), seed=cfg.get("seed", 0), baseline_folds=cfg.get("baseline_folds", 5),
        )
        results.pop("_gene_matrix", None)
        return results

    def _representative(self, model: Any, seqs: List[str]) -> np.ndarray:
        out = self._safe_model_call(model, "infer_sequence_to_sequence", seqs, None, num_outputs=3)[2]
        if out is None:
            raise RuntimeError("model gave no sequence representative (infer_sequence_to_sequence output 2)")
        return np.asarray(out, dtype=np.float64).reshape(len(seqs), -1)

    @staticmethod
    def _cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        norm = np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-12)
        return (a * b).sum(-1) / norm

    def _maybe_dump(self, scores: np.ndarray) -> None:
        dump_dir = os.environ.get(DUMP_DIR_ENV)
        if not dump_dir:
            return
        os.makedirs(dump_dir, exist_ok=True)
        t = self._table
        tag = os.environ.get(DUMP_TAG_ENV, "model")
        np.savez_compressed(os.path.join(dump_dir, f"{self.get_task_name()}__{tag}.npz"), score=scores, y=t.y, y_se=t.y_se,
                            gene=t.gene.astype(str), exon=t.exon.astype(str), ref=t.ref.astype(str), alts=t.alts.astype(str))

    def get_task_attributes(self) -> Dict[str, Any]:
        attrs = super().get_task_attributes()
        attrs["is_snv_only_variants"] = True
        attrs["ranking_within_position"] = True
        return attrs
