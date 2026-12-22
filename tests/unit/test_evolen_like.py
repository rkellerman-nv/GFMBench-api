# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the EvoLen-like protocol (settings, schedule, best-dev-F1 selection, end-to-end run)."""
import zipfile

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from usage_examples.evolen_like import protocol
from usage_examples.run_benchmark import TASK_REGISTRY
from usage_examples.trainers.evolen_finetuner import (
    EvoLenFinetuner,
    linear_warmup_factor,
    split_decay_params,
)


class MockModel(nn.Module):
    """Tiny trainable backbone exposing the adapter methods the fine-tuner and tasks use."""

    def __init__(self, device="cpu", max_length=None, **kwargs):
        super().__init__()
        self.device = device
        self.max_length = max_length
        self.emb = nn.Linear(4, 8)
        self.LayerNorm = nn.LayerNorm(8)

    def get_hidden_dim(self):
        return 8

    def _sequence_to_representative(self, sequences):
        x = torch.tensor([[s.count(c) / max(1, len(s)) for c in "ACGT"] for s in sequences], dtype=torch.float32)
        return self.LayerNorm(self.emb(x.to(self.device)))

    def infer_sequence_to_sequence(self, sequences, conditional_input=None):
        with torch.no_grad():
            return None, None, self._sequence_to_representative(sequences).cpu().numpy()

    def load_checkpoint(self, path):  # pragma: no cover - interface only
        pass


# --- protocol / settings -----------------------------------------------------------------------------------
def test_every_evolen_task_is_registered_and_has_settings():
    hp = protocol.load_hparams("evolen-100k")
    assert len(protocol.EVOLEN_TASKS) == 48 and len(set(protocol.EVOLEN_TASKS)) == 48
    for t in protocol.EVOLEN_TASKS:
        assert t in TASK_REGISTRY and t in hp


def test_manifest_values_and_merged_tasks():
    hp = protocol.load_hparams("evolen-100k")
    h3 = hp["gue_histone_h3"]
    assert (h3.lr, h3.weight_decay, h3.warmup_ratio, h3.epochs, h3.batch_size, h3.fp16, h3.max_length_tokens, h3.seed) == (
        3e-5, 0.05, 0.06, 10, 128, False, 128, 42)
    assert not h3.approximate
    mouse = hp["gue_mouse"]  # members: epochs 8,4,10,12,8 -> median 8; max length 30
    assert mouse.approximate and mouse.epochs == 8 and mouse.max_length_tokens == 30
    assert hp["ccre_screen_classification"].max_length_tokens == 200
    assert protocol.load_hparams("evolen-200k")["ccre_screen_classification"].max_length_tokens == 512
    with pytest.raises(ValueError):
        protocol.load_hparams("nope")


def test_group_scores():
    scores = {"gb_dummy_mouse_enhancers_ensembl": 0.5, "gb_demo_human_or_worm": 0.9, "gb_demo_coding_vs_intergenomic_seqs": 0.7}
    g = protocol.group_scores(scores)
    assert g["ME"]["mean_mcc"] == pytest.approx(50.0)
    assert g["Inv"]["mean_mcc"] == pytest.approx(80.0) and (g["Inv"]["n"], g["Inv"]["of"]) == (2, 3)
    assert g["His"]["mean_mcc"] is None and g["Mouse"]["approximate"]


# --- schedule / optimiser ----------------------------------------------------------------------------------
def test_linear_schedule_matches_hf():
    total, warm = 10, 2
    f = [linear_warmup_factor(s, total, warm) for s in range(total + 1)]
    assert f[0] == 0 and f[1] == 0.5 and f[2] == 1.0 and f[10] == 0.0
    assert f[6] == pytest.approx(0.5)
    assert linear_warmup_factor(0, 10, 0) == 1.0


def test_no_decay_for_bias_and_norm():
    m = MockModel()
    decay, no_decay = split_decay_params(m.named_parameters())
    assert len(decay) == 1 and decay[0] is m.emb.weight
    assert len(no_decay) == 3  # emb.bias, LayerNorm.weight, LayerNorm.bias


# --- fine-tuner --------------------------------------------------------------------------------------------
def _loader(n, seed=0, shuffle=False):
    rng = np.random.RandomState(seed)
    data = []
    for i in range(n):
        label = i % 2
        probs = [0.7, 0.1, 0.1, 0.1] if label else [0.1, 0.1, 0.1, 0.7]
        seq = "".join(rng.choice(list("ACGT"), p=probs) for _ in range(40))
        data.append((seq, torch.tensor(label), np.array([])))
    return DataLoader(data, batch_size=16, shuffle=shuffle)


def _finetuner(val, epochs=4, **kw):
    torch.manual_seed(0)
    return EvoLenFinetuner(
        model=MockModel(), train_loader=_loader(64, shuffle=True), hidden_dim=8, num_outputs=2, num_epochs=epochs,
        lr=1e-2, weight_decay=0.01, warmup_ratio=0.1, val_loader=val, **kw)


def test_finetuner_trains_and_restores_best_dev_epoch():
    ft = _finetuner(_loader(32, seed=1))
    wrapped = ft.fine_tune()
    f1s = [r["dev_macro_f1"] for r in ft.history]
    assert len(f1s) == 4 and ft.best_epoch == 1 + int(np.argmax(f1s))  # earliest of the best epochs
    assert f1s[ft.best_epoch - 1] == max(f1s) and max(f1s) > 0.8
    assert ft.evaluate_macro_f1() == pytest.approx(max(f1s))  # restored weights score the best dev F1
    probs = wrapped.infer_sequence_to_labels_probs(["ACGT" * 10] * 3)
    assert probs.shape == (3, 2) and np.allclose(probs.sum(-1), 1)


def test_finetuner_without_validation_uses_last_epoch():
    ft = _finetuner(None, epochs=2)
    ft.fine_tune()
    assert ft.best_epoch is None and len(ft.history) == 2


def test_finetuner_rejects_unsupported_modes():
    with pytest.raises(ValueError):
        EvoLenFinetuner(model=MockModel(), train_loader=_loader(8), hidden_dim=8, num_outputs=2, num_epochs=1,
                        lr=1e-3, num_labels=3)


# --- end to end ---------------------------------------------------------------------------------------------
def _write_gue_zip(root):
    def csv(n):
        rng = np.random.RandomState(n)
        labels = [i % 2 for i in range(n)]
        seqs = ["".join(rng.choice(list("ACGT"), p=([0.7, 0.1, 0.1, 0.1] if l else [0.1, 0.1, 0.1, 0.7])) for _ in range(60))
                for l in labels]
        return pd.DataFrame({"sequence": seqs, "label": labels}).to_csv(index=False)
    (root / ".downloads").mkdir()
    with zipfile.ZipFile(root / ".downloads" / "GUE.zip", "w") as z:
        for split, n in (("train", 64), ("dev", 24), ("test", 24)):
            z.writestr(f"GUE/EMP/H3/{split}.csv", csv(n))


def test_main_runs_end_to_end(tmp_path, monkeypatch):
    from usage_examples import run_benchmark_evolen_like as runner
    monkeypatch.setattr("gfmbench_api.tasks.concrete._gue_csv.ensure_verified_download", lambda **kw: None)
    _write_gue_zip(tmp_path)
    csv_path = str(tmp_path / "out.csv")
    runner.main([
        "--csv_path", csv_path, "--root_data_dir_path", str(tmp_path), "--tasks", "gue_histone_h3",
        "--model_class", "tests.unit.test_evolen_like:MockModel", "--epochs", "2", "--report_algo_name", "mock",
    ])
    report = pd.read_csv(csv_path)
    assert "mock" in report.columns
    groups = pd.read_csv(csv_path + ".groups.csv")
    emp = groups[groups.group == "EMP"].iloc[0]
    assert emp.tasks_scored == 1 and emp.tasks_in_group == 10 and not pd.isna(emp.mean_mcc_x100)


def test_select_tasks_validation():
    from usage_examples import run_benchmark_evolen_like as runner
    assert runner.select_tasks(None, ["gue_mouse"])[0] == protocol.EVOLEN_TASKS[0]
    with pytest.raises(ValueError):
        runner.select_tasks(["lindel"], [])
