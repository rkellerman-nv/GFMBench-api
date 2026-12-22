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
"""Within-position ranking metrics for saturation-mutagenesis splicing data (pure numpy / scipy).

Input is a table with one row per position of three alternative alleles. For position p and alternative i the
model gives a score s[p, i] (larger = predicted more disruptive) and the experiment gives y[p, i] = |dPSI|.

Metrics (all computed on experimentally distinguishable comparisons only, see ``distinguishable``):
  top1_acc                  the highest-scoring alt is the experimentally most disruptive alt (chance 1/3)
  pairwise_concordance      fraction of distinguishable alt pairs ordered like the experiment (chance 1/2)
  transversion_pair_acc     the same, for the pair formed by the two transversions of a position (chance 1/2)
  within_exon_spearman      Spearman(s, y) inside each exon, averaged over exons (chance 0)

Uncertainty is a bootstrap over genes. Every metric is a ratio of per-gene sums, so resampling genes is a
vector operation on a [genes x statistics] matrix and needs no recomputation of the per-position statistics.

A model-free baseline, ``identity_baseline_scores``, scores an alt by how disruptive its (ref->alt) substitution
is on average in *other* genes (gene-wise K-fold). Transversion pairs on which this baseline's preferred alt is
wrong are "reversal" positions: the experimentally preferred alternative reverses relative to the
substitution-identity prior, so only sequence context can get them right.
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import spearmanr

BASES = "ACGT"
PURINES = frozenset("AG")
_PAIRS = ((0, 1), (0, 2), (1, 2))

# columns of the per-gene statistic matrix
_COLS = ("top1_n", "top1_hit", "pw_n", "pw_hit", "tv_n", "tv_hit", "rho_sum", "rho_n")
_C = {name: i for i, name in enumerate(_COLS)}


def is_transversion(ref: str, alt: str) -> bool:
    return (ref in PURINES) != (alt in PURINES)


@dataclass
class PositionTable:
    """Arrays over P positions; the 3 alts of a position are ordered alphabetically."""
    gene: np.ndarray            # [P] str
    exon: np.ndarray            # [P] str (unique across genes)
    ref: np.ndarray             # [P] str, one base
    alts: np.ndarray            # [P, 3] str
    y: np.ndarray               # [P, 3] |dPSI|
    y_se: np.ndarray            # [P, 3] standard error of y (zeros if unknown)
    dist: Optional[np.ndarray]  # [P] distance (nt) to the nearest exon boundary, or None

    def __len__(self) -> int:
        return len(self.gene)

    def tv_mask(self) -> np.ndarray:
        """[P, 3] bool: alt is a transversion of ref."""
        return np.array([[is_transversion(r, a) for a in row] for r, row in zip(self.ref, self.alts)], dtype=bool)


def build_position_table(rows) -> PositionTable:
    """Group variant rows into positions that have all three alternatives (see ``group_rows``).

    rows: iterable of dicts with keys gene, exon, pos, ref, alt, y and optional y_se, dist.
    """
    positions, _ = group_rows(rows)
    return _table_from_groups(positions)


def group_rows(rows) -> Tuple[List[List[dict]], List[Tuple[str, int]]]:
    """Group rows by (exon, pos); keep groups with three distinct alts, each sorted by alt. Returns (groups, keys)."""
    groups: Dict[Tuple[str, int], List[dict]] = {}
    for row in rows:
        groups.setdefault((str(row["exon"]), int(row["pos"])), []).append(row)
    kept, keys = [], []
    for key in sorted(groups):
        members = sorted(groups[key], key=lambda r: r["alt"])
        if len(members) == 3 and len({m["alt"] for m in members}) == 3 and {m["ref"] for m in members} == {members[0]["ref"]}:
            kept.append(members)
            keys.append(key)
    return kept, keys


def _table_from_groups(groups: List[List[dict]]) -> PositionTable:
    has_dist = bool(groups) and all(m.get("dist") is not None for g in groups for m in g)
    return PositionTable(
        gene=np.array([g[0]["gene"] for g in groups], dtype=object),
        exon=np.array([g[0]["exon"] for g in groups], dtype=object),
        ref=np.array([g[0]["ref"] for g in groups], dtype=object),
        alts=np.array([[m["alt"] for m in g] for g in groups], dtype=object),
        y=np.array([[m["y"] for m in g] for g in groups], dtype=np.float64),
        y_se=np.array([[m.get("y_se") or 0.0 for m in g] for g in groups], dtype=np.float64),
        dist=np.array([g[0]["dist"] for g in groups], dtype=np.float64) if has_dist else None,
    )


def distinguishable(table: PositionTable, min_delta: float, z: float) -> np.ndarray:
    """[P, 3] bool over the pairs (0,1), (0,2), (1,2): |y_i - y_j| > max(min_delta, z * sqrt(se_i^2 + se_j^2))."""
    out = np.zeros((len(table), 3), dtype=bool)
    for k, (i, j) in enumerate(_PAIRS):
        gap = np.abs(table.y[:, i] - table.y[:, j])
        threshold = np.maximum(min_delta, z * np.sqrt(table.y_se[:, i] ** 2 + table.y_se[:, j] ** 2))
        out[:, k] = gap > threshold
    return out


def _pair_hits(s: np.ndarray, y: np.ndarray) -> np.ndarray:
    """[P, 3] float: 1 if the pair (i, j) is ordered like y, 0.5 if the score ties, else 0 (y_i != y_j assumed)."""
    out = np.zeros((len(s), 3))
    for k, (i, j) in enumerate(_PAIRS):
        sign_s, sign_y = np.sign(s[:, i] - s[:, j]), np.sign(y[:, i] - y[:, j])
        out[:, k] = np.where(sign_s == 0, 0.5, (sign_s == sign_y).astype(float))
    return out


def tv_pair_index(table: PositionTable) -> np.ndarray:
    """[P] index (0..2, into _PAIRS) of the pair of the two transversions, or -1 when it is not exactly one pair."""
    tv = table.tv_mask()
    out = np.full(len(table), -1)
    for p in range(len(table)):
        idx = tuple(np.flatnonzero(tv[p]))
        if len(idx) == 2:
            out[p] = _PAIRS.index(idx)
    return out


def per_position_stats(table: PositionTable, s: np.ndarray, dist_ok: np.ndarray, tv_idx: np.ndarray) -> Dict[str, np.ndarray]:
    """Per-position contributions to the metrics, given distinguishability ``dist_ok`` [P, 3] (already masked)."""
    hits = _pair_hits(s, table.y)
    pw_n = dist_ok.sum(1).astype(float)
    pw_hit = (hits * dist_ok).sum(1)
    # top-1: the best alt beats both others distinguishably
    best = np.argmax(table.y, axis=1)
    top1_valid = np.zeros(len(table), dtype=bool)
    for p in range(len(table)):
        pairs_with_best = [k for k, (i, j) in enumerate(_PAIRS) if best[p] in (i, j)]
        top1_valid[p] = all(dist_ok[p, k] for k in pairs_with_best)
    # an exact score tie for the max counts as a fractional hit
    top = s == s.max(1, keepdims=True)
    top1_hit = np.where(top1_valid, top[np.arange(len(table)), best] / top.sum(1), 0.0)
    tv_valid = (tv_idx >= 0) & dist_ok[np.arange(len(table)), np.maximum(tv_idx, 0)]
    tv_hit = np.where(tv_valid, hits[np.arange(len(table)), np.maximum(tv_idx, 0)], 0.0)
    return {"pw_n": pw_n, "pw_hit": pw_hit, "top1_n": top1_valid.astype(float), "top1_hit": top1_hit,
            "tv_n": tv_valid.astype(float), "tv_hit": tv_hit, "tv_valid": tv_valid}


def per_exon_rho(table: PositionTable, s: np.ndarray, keep: np.ndarray, min_variants: int) -> Dict[str, Tuple[str, float]]:
    """exon -> (gene, Spearman(s, y) over the kept positions' variants); exons with too few variants are omitted."""
    out = {}
    for exon in np.unique(table.exon):
        idx = np.flatnonzero((table.exon == exon) & keep)
        if idx.size * 3 < min_variants:
            continue
        a, b = s[idx].ravel(), table.y[idx].ravel()
        if np.ptp(a) == 0 or np.ptp(b) == 0:
            continue
        out[exon] = (table.gene[idx[0]], float(spearmanr(a, b)[0]))
    return out


def gene_matrix(table: PositionTable, stats: Dict[str, np.ndarray], rho: Dict[str, Tuple[str, float]],
                select: np.ndarray, genes: np.ndarray) -> np.ndarray:
    """[G, 8] per-gene sums of the statistics over the positions in ``select`` (bool [P]); rho rows are exons."""
    mat = np.zeros((len(genes), len(_COLS)))
    gene_index = {g: i for i, g in enumerate(genes)}
    rows = np.array([gene_index[g] for g in table.gene])
    for name in ("top1_n", "top1_hit", "pw_n", "pw_hit", "tv_n", "tv_hit"):
        np.add.at(mat[:, _C[name]], rows[select], stats[name][select])
    selected_exons = set(table.exon[select])
    for exon, (gene, value) in rho.items():
        if exon in selected_exons:
            mat[gene_index[gene], _C["rho_sum"]] += value
            mat[gene_index[gene], _C["rho_n"]] += 1
    return mat


def summarize(totals: np.ndarray) -> Dict[str, float]:
    """The four headline metrics from summed statistics (NaN when there is nothing to score)."""
    def ratio(num, den):
        return float(totals[_C[num]] / totals[_C[den]]) if totals[_C[den]] > 0 else float("nan")
    return {"top1_acc": ratio("top1_hit", "top1_n"), "pairwise_concordance": ratio("pw_hit", "pw_n"),
            "transversion_pair_acc": ratio("tv_hit", "tv_n"), "within_exon_spearman": ratio("rho_sum", "rho_n")}


def bootstrap_by_gene(mat: np.ndarray, n_boot: int, seed: int) -> Dict[str, Tuple[float, float]]:
    """95% percentile intervals of each headline metric over gene resamples of ``mat`` [G, 8]."""
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        draws.append(summarize(mat[rng.integers(0, len(mat), len(mat))].sum(0)))
    out = {}
    for key in draws[0] if draws else ():
        values = np.array([d[key] for d in draws])
        values = values[~np.isnan(values)]
        out[key] = (float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))) if values.size else (float("nan"),) * 2
    return out


def paired_bootstrap_difference(mat_a: np.ndarray, mat_b: np.ndarray, n_boot: int = 1000, seed: int = 0) -> Dict[str, Tuple[float, float, float]]:
    """metric -> (A - B, ci_lo, ci_hi) with the same gene resamples applied to both arms.

    ``mat_a`` / ``mat_b`` are the [G, 8] matrices of two models over the same genes in the same order (see the
    per-variant dump of the task, which stores them).
    """
    if mat_a.shape != mat_b.shape:
        raise ValueError("arms must cover the same genes")
    rng = np.random.default_rng(seed)
    point = {k: summarize(mat_a.sum(0))[k] - summarize(mat_b.sum(0))[k] for k in summarize(mat_a.sum(0))}
    draws = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(mat_a), len(mat_a))
        a, b = summarize(mat_a[idx].sum(0)), summarize(mat_b[idx].sum(0))
        draws.append({k: a[k] - b[k] for k in a})
    out = {}
    for key, value in point.items():
        v = np.array([d[key] for d in draws])
        v = v[~np.isnan(v)]
        out[key] = (value, float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if v.size else (value, float("nan"), float("nan"))
    return out


def identity_baseline_scores(table: PositionTable, n_folds: int = 5, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Gene-held-out substitution-identity baseline.

    For each fold of genes, mean y per (ref, alt) substitution is estimated on the other genes. Returns
    (s_base [P, 3], fold [P]); s_base is the mean |dPSI| of the substitution of that alt in the training genes.
    """
    genes = np.array(sorted(set(table.gene)))
    rng = np.random.default_rng(seed)
    fold_of_gene = dict(zip(genes, rng.permutation(len(genes)) % max(1, min(n_folds, len(genes)))))
    fold = np.array([fold_of_gene[g] for g in table.gene])
    s = np.zeros_like(table.y)
    for f in np.unique(fold):
        train = fold != f
        sums: Dict[Tuple[str, str], List[float]] = {}
        for p in np.flatnonzero(train):
            for a, y in zip(table.alts[p], table.y[p]):
                sums.setdefault((table.ref[p], a), []).append(y)
        mean = {k: float(np.mean(v)) for k, v in sums.items()}
        grand = float(np.mean(table.y[train])) if train.any() else 0.0
        for p in np.flatnonzero(~train):
            s[p] = [mean.get((table.ref[p], a), grand) for a in table.alts[p]]
    return s, fold


def evaluate(table: PositionTable, s: np.ndarray, *, min_delta: float = 0.05, z: float = 2.0, min_exon_variants: int = 30,
             canonical_margin: int = 3, n_boot: int = 200, seed: int = 0, baseline_folds: int = 5) -> Dict[str, float]:
    """All reported numbers for scores ``s`` [P, 3] on ``table`` (see module docstring)."""
    if len(table) == 0:
        return {"n_positions": 0}
    ok = distinguishable(table, min_delta, z)
    tv_idx = tv_pair_index(table)
    genes = np.array(sorted(set(table.gene)))
    all_pos = np.ones(len(table), dtype=bool)
    keep = ok.any(1)  # Spearman keeps positions with at least one resolvable pair

    results: Dict[str, float] = {"n_positions": float(len(table)), "n_genes": float(len(genes)),
                                 "n_positions_resolvable": float(keep.sum())}

    def report(prefix: str, suffix: str, scores: np.ndarray, select: np.ndarray, with_ci: bool, ok_mask: np.ndarray = ok):
        stats = per_position_stats(table, scores, ok_mask, tv_idx)
        rho = per_exon_rho(table, scores, keep & select, min_exon_variants)
        mat = gene_matrix(table, stats, rho, select, genes)
        for key, value in summarize(mat.sum(0)).items():
            results[f"{prefix}{key}{suffix}"] = value
        if with_ci:
            for key, (lo, hi) in bootstrap_by_gene(mat, n_boot, seed).items():
                results[f"{prefix}{key}{suffix}_ci95_lo"], results[f"{prefix}{key}{suffix}_ci95_hi"] = lo, hi
        return stats, mat

    model_stats, model_mat = report("", "", s, all_pos, True)
    results["n_transversion_pairs"] = float(model_stats["tv_n"].sum())
    results["_gene_matrix"] = model_mat  # stripped by the task; kept for paired comparisons

    if table.dist is not None:
        far = table.dist >= canonical_margin
        results["n_positions_noncanonical"] = float(far.sum())
        report("", "_noncanonical", s, far, True)

    base, _ = identity_baseline_scores(table, baseline_folds, seed)
    base_stats, _ = report("identity_baseline_", "", base, all_pos, True)

    # reversal analysis: transversion pairs on which the identity baseline's preferred alt is wrong
    rows = np.arange(len(table))
    k = np.maximum(tv_idx, 0)
    i_idx, j_idx = np.array(_PAIRS)[k, 0], np.array(_PAIRS)[k, 1]
    base_pref_i = base[rows, i_idx] > base[rows, j_idx]
    true_pref_i = table.y[rows, i_idx] > table.y[rows, j_idx]
    valid = model_stats["tv_valid"]
    reversal = valid & (base_pref_i != true_pref_i) & (base[rows, i_idx] != base[rows, j_idx])
    consistent = valid & (base_pref_i == true_pref_i) & (base[rows, i_idx] != base[rows, j_idx])
    model_hit = np.where(valid, model_stats["tv_hit"], 0.0)
    for name, mask in (("reversal", reversal), ("consistent", consistent)):
        results[f"n_transversion_pairs_{name}"] = float(mask.sum())
        results[f"transversion_pair_acc_{name}"] = float(model_hit[mask].mean()) if mask.any() else float("nan")
        if mask.any():
            gene_idx = {g: i for i, g in enumerate(genes)}
            gi = np.array([gene_idx[g] for g in table.gene])
            num, den = np.zeros(len(genes)), np.zeros(len(genes))
            np.add.at(num, gi[mask], model_hit[mask])
            np.add.at(den, gi[mask], 1.0)
            rng = np.random.default_rng(seed)
            vals = []
            for _ in range(n_boot):
                d = rng.integers(0, len(genes), len(genes))
                if den[d].sum() > 0:
                    vals.append(num[d].sum() / den[d].sum())
            if vals:
                results[f"transversion_pair_acc_{name}_ci95_lo"] = float(np.percentile(vals, 2.5))
                results[f"transversion_pair_acc_{name}_ci95_hi"] = float(np.percentile(vals, 97.5))
    return results
