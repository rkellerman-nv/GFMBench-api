import numpy as np
import pandas as pd
import pytest

from gfmbench_api.tasks.concrete.opensplice_transversion_task import OpenSpliceTransversionTask
from gfmbench_api.utils import splice_ranking as sr

PUR = set("AG")


def _write(tmp_path, seed=0, n_genes=10, exons=2, positions=20, flank=40):
    rng = np.random.default_rng(seed)
    task_dir = tmp_path / "opensplice_transversion"
    task_dir.mkdir()
    rows = []
    for g in range(n_genes):
        for e in range(exons):
            seq = "".join(rng.choice(list("ACGT"), 2 * flank + positions))
            for p in range(positions):
                off = flank + p
                ref = seq[off]
                for alt in "ACGT":
                    if alt == ref:
                        continue
                    # context-dependent effect plus a substitution-identity effect
                    base = 0.3 * ((alt in PUR) != (ref in PUR)) + 0.05 * "ACGT".index(alt)
                    y = base * rng.uniform(0.2, 1.0) * (1 if rng.random() < .5 else -1) + rng.normal(0, .01)
                    rows.append(dict(gene=f"g{g}", exon_id=f"g{g}e{e}", pos=p, ref=ref, alt=alt, delta_psi=y,
                                     delta_psi_se=0.01, dist_to_splice_site=p, ref_seq=seq, var_offset=off))
    pd.DataFrame(rows).to_csv(task_dir / "opensplice.csv", index=False)
    return pd.DataFrame(rows)


class OracleModel:
    """Representative is built so that 1 - cos equals the true |dPSI| rank (looked up from the table)."""
    def __init__(self, df):
        self.lookup = {}
        for r in df.itertuples():
            alt_seq = r.ref_seq[:r.var_offset] + r.alt + r.ref_seq[r.var_offset + 1:]
            self.lookup[alt_seq] = abs(r.delta_psi)
        self.refs = set(df.ref_seq)

    def infer_sequence_to_sequence(self, seqs, cond):
        reps = []
        for s in seqs:
            # crop-agnostic: match on full-window identity (window == whole seq here since max len >= len)
            y = self.lookup.get(s, 0.0)
            reps.append([np.cos(y * 3), np.sin(y * 3)] if s not in self.refs else [1.0, 0.0])
        reps = np.array(reps, dtype=np.float32)
        return None, reps[:, None, :], reps


class RandomModel:
    def __init__(self): self.rng = np.random.default_rng(1)
    def infer_sequence_to_sequence(self, seqs, cond):
        reps = self.rng.normal(size=(len(seqs), 8)).astype(np.float32)
        return None, reps[:, None, :], reps


def _task(tmp_path, **cfg):
    return OpenSpliceTransversionTask(str(tmp_path), {"batch_size": 16, "max_sequence_length": 4096, "n_boot": 50, "min_exon_variants": 10, **cfg})


def test_oracle_and_random(tmp_path):
    df = _write(tmp_path)
    task = _task(tmp_path)
    assert task.get_task_attributes()["has_finetuning_data"] is False
    res = task.eval_test_set(OracleModel(df))
    assert res["top1_acc"] > 0.95 and res["pairwise_concordance"] > 0.95
    assert res["transversion_pair_acc"] > 0.95 and res["within_exon_spearman"] > 0.9
    assert res["top1_acc_ci95_lo"] <= res["top1_acc"] <= res["top1_acc_ci95_hi"] + 1e-9
    rnd = task.eval_test_set(RandomModel())
    assert abs(rnd["top1_acc"] - 1 / 3) < 0.12 and abs(rnd["pairwise_concordance"] - .5) < 0.1
    assert abs(rnd["within_exon_spearman"]) < 0.15
    assert "top1_acc_noncanonical" in rnd and "identity_baseline_top1_acc" in rnd


def test_reversal_split_and_baseline_has_no_context(tmp_path):
    df = _write(tmp_path)
    res = _task(tmp_path).eval_test_set(OracleModel(df))
    # reversal pairs exist because the substitution-identity prior is only partly right, and the oracle gets them
    assert res["n_transversion_pairs_reversal"] > 0
    assert res["transversion_pair_acc_reversal"] > 0.95
    assert res["identity_baseline_transversion_pair_acc"] < 0.9


def test_uncertainty_threshold_excludes_pairs(tmp_path):
    _write(tmp_path)
    loose = _task(tmp_path, min_delta=0.0, z=0.0).eval_test_set(RandomModel())
    strict = _task(tmp_path, min_delta=0.3, z=0.0).eval_test_set(RandomModel())
    assert strict["n_transversion_pairs"] < loose["n_transversion_pairs"]


def test_reference_mismatch_raises(tmp_path):
    df = _write(tmp_path)
    df.loc[0, "ref"] = next(b for b in "ACGT" if b not in (df.loc[0, "ref"], df.loc[0, "alt"]))
    df.to_csv(tmp_path / "opensplice_transversion" / "opensplice.csv", index=False)
    with pytest.raises(ValueError, match="mismatch"):
        _task(tmp_path)


def test_incomplete_positions_dropped(tmp_path):
    df = _write(tmp_path)
    df = df.drop(index=[0])  # first position now has two alts
    df.to_csv(tmp_path / "opensplice_transversion" / "opensplice.csv", index=False)
    assert len(_task(tmp_path)._table) == 10 * 2 * 20 - 1


def test_paired_bootstrap_difference():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 5, (12, 8)).astype(float)
    a[:, 1] = a[:, 0] + 3; a[:, 3] = a[:, 2] + 3; a[:, 5] = a[:, 4] + 3
    diff = sr.paired_bootstrap_difference(a, a, 50)
    assert all(v[0] == 0 for v in diff.values() if not np.isnan(v[0]))


def test_transversion_pair_identification():
    assert sr.is_transversion("A", "C") and sr.is_transversion("C", "G") and not sr.is_transversion("A", "G")
