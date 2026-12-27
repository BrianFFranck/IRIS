"""Tests for the locked test set scripts (22, 23, 24). No test slide or test grade is opened.

Run: pytest tests/test_locked_test_set.py
"""
import importlib.util
import json

import numpy as np
import pandas as pd
import pytest
import torch

from iris import locked
from iris.config import ROOT


def script(name):
    spec = importlib.util.spec_from_file_location(name[3:-3], ROOT / "scripts" / name)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ev = script("24_test_evaluate.py")
lock_script = script("22_test_lock.py")
drift = script("26_feature_drift.py")


@pytest.fixture
def no_reading(monkeypatch):
    """Any attempt to read a table fails the test, so the real grades cannot be opened by accident."""
    monkeypatch.setattr(locked.pd, "read_csv", lambda *a, **k: pytest.fail("a file was read"))


def test_labels_stay_closed_without_a_lock(tmp_path, monkeypatch, no_reading):
    monkeypatch.setattr(locked, "LOCK", tmp_path / "none.json")
    with pytest.raises(SystemExit, match="no committed lock"):
        locked.read_test_labels()


def test_labels_stay_closed_until_predictions_are_committed(tmp_path, monkeypatch, no_reading):
    monkeypatch.setattr(locked, "check_lock", lambda: {})
    monkeypatch.setattr(locked, "PREDICTIONS", tmp_path)
    monkeypatch.setattr(locked, "committed", lambda p: False)
    with pytest.raises(SystemExit, match="no predictions"):
        locked.read_test_labels()
    (tmp_path / "hashes.json").write_text(json.dumps({"committed_files": {"grades.csv": "x"}}))
    with pytest.raises(SystemExit, match="not committed"):
        locked.read_test_labels()
    (tmp_path / "grades.csv").write_text("changed")
    monkeypatch.setattr(locked, "committed", lambda p: True)
    with pytest.raises(SystemExit, match="changed after"):
        locked.read_test_labels()


def test_the_lock_notices_every_kind_of_change(tmp_path, monkeypatch, no_reading):
    """Protocol, weights, embeddings and code: changing any one of them after the lock stops everything."""
    files = {n: tmp_path / n for n in ("protocol", "best.pt", "emb.npz")}
    for f in files.values():
        f.write_text("as locked")
    h = locked.sha256(files["protocol"])
    lock = tmp_path / "lock.json"
    lock.write_text(json.dumps({"protocol_sha256": h, "embeddings_sha256": h, "weights_sha256": {"best.pt": h}, "code_commit": "abc"}))
    calls = []

    class Same:
        returncode = 0
    for name, value in {"ROOT": tmp_path, "LOCK": lock, "PROTOCOL": files["protocol"], "EMBEDDINGS": files["emb.npz"],
                        "weight_files": lambda: [files["best.pt"]], "committed": lambda p: True,
                        "git": lambda *a: calls.append(a) or Same}.items():
        monkeypatch.setattr(locked, name, value)
    locked.check_lock()
    assert {"iris", "scripts", "kaggle/test_features", "kaggle/splits"} <= set(calls[0])
    for name, message in (("protocol", "after it was frozen"), ("best.pt", "weights"), ("emb.npz", "embeddings")):
        files[name].write_text("changed")
        with pytest.raises(SystemExit, match=message):
            locked.check_lock()
        files[name].write_text("as locked")
    monkeypatch.setattr(Same, "returncode", 1)
    with pytest.raises(SystemExit, match="changed after the lock"):
        locked.check_lock()


def test_open_choices_block_the_freeze():
    frozen = "# Locked test set: evaluation protocol\n\nStatus: frozen on 2027-01-01.\n"
    assert lock_script.protocol_problems(frozen) == []
    assert "1 open choice" in lock_script.protocol_problems(frozen + "Margin: **[DECIDE]** 0.03 or 0.05")[0]
    assert len(lock_script.protocol_problems(frozen.replace("protocol\n", "protocol (DRAFT)\n"))) == 1


def test_test_slides_carry_no_grade():
    assert list(locked.test_slides().columns) == ["image_id", "centre"]


def test_the_planned_models():
    s = locked.model_sets()
    assert len(s["original"][1]) == len(set(s["original"][1])) == 15
    assert s["augmentation"][0] == "original" and s["both"][0] == "macenko"
    for m in ("original", "macenko"):
        for c in locked.CENTRES:
            files = s[f"{m}_trained_on_{c}"][1]
            assert len(set(files)) == 15 and all(f"train_{c}" in str(f) for f in files)
    assert len(s) == 4 * 4 + 4 * 4
    assert len(locked.weight_files()) == 120


def fake(n=400, lose=0.0):
    """Slides graded perfectly by 'original'; Macenko calls a share of the Radboud GG2 slides GG1 or GG3."""
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"centre": np.repeat(["radboud", "karolinska"], n), "y": np.tile(np.arange(n) % 6, 2), "similarity": 0.5})
    p = d.y.copy()
    gg2 = np.flatnonzero((d.centre == "radboud") & (d.y == 2))
    hit = gg2[:int(lose * len(gg2))]
    p.iloc[hit] = rng.choice([1, 3], len(hit))
    d["original|fragments"], d["macenko|fragments"] = d.y, p
    return d


def test_q2_finds_a_loss_and_only_a_loss():
    r = ev.q2(fake(lose=0.4))
    assert r["confirmed"] and r["macenko_caught"] < r["original_caught"] and r["change"] == pytest.approx(-0.4, abs=0.02)
    assert not ev.q2(fake(lose=0.0))["confirmed"]


def predictions(n=12):
    d = pd.DataFrame({"centre": ["radboud", "karolinska"] * (n // 2),
                      **{f"{m}|{r}": [i % 6 for i in range(n)] for m in locked.model_sets() for r in ("fragments", "all_tiles")}},
                     index=[f"s{i}" for i in range(n)])
    return d, pd.DataFrame({"similarity": 0.5}, index=d.index)


def test_incomplete_predictions_are_caught_before_the_grades_are_read():
    d, t = predictions()
    ev.check_predictions(d, t, d.index)
    with pytest.raises(SystemExit, match="columns missing"):
        ev.check_predictions(d.drop(columns="macenko_trained_on_radboud_seed2|fragments"), t)
    with pytest.raises(SystemExit, match="centre"):
        ev.check_predictions(d.drop(columns="centre"), t)
    with pytest.raises(SystemExit, match="centre"):
        ev.check_predictions(d.assign(centre="unknown"), t)
    with pytest.raises(SystemExit, match="not the test slides"):
        ev.check_predictions(d, t, [*d.index, "another"])
    with pytest.raises(SystemExit, match="twin list"):
        ev.check_predictions(d, t.iloc[1:])
    d.iloc[3, 5] = np.nan
    with pytest.raises(SystemExit, match="not a grade"):
        ev.check_predictions(d, t)


def test_feature_drift_is_noticed():
    old = {"features": torch.randn(20, 768).half(), "coords": torch.arange(40).reshape(20, 2)}
    noise = {**old, "features": old["features"] + 1e-3 * torch.randn(20, 768).half()}
    assert drift.compare(old, old)["ok"] and drift.compare(noise, old)["ok"]
    one_tile = {**old, "features": old["features"].clone()}
    one_tile["features"][7] = torch.randn(768).half()
    assert not drift.compare(one_tile, old)["ok"]
    assert not drift.compare({**old, "coords": old["coords"] + 1}, old)["ok"]
    assert not drift.compare({**old, "features": old["features"] * float("nan")}, old)["ok"]


def test_primary_criterion_needs_every_centre():
    d = fake()
    assert ev.primary(d)["success"]
    bad = d.centre == "karolinska"
    d.loc[bad, "original|fragments"] = np.random.default_rng(1).integers(0, 6, bad.sum())
    r = ev.primary(d)
    assert r["radboud"]["met"] and not r["karolinska"]["met"] and not r["success"]


def test_twin_check_sees_better_grading_of_look_alikes():
    d = fake()
    rng = np.random.default_rng(2)
    d["similarity"] = np.where(rng.random(len(d)) < 0.3, 0.99, 0.5)
    wrong = (d.similarity < 0.9) & (rng.random(len(d)) < 0.5)
    d.loc[wrong, "original|fragments"] = (d.y[wrong] + 1) % 6
    r = ev.twin_check(d)
    assert r["radboud"]["leakage_sign"] and r["radboud"]["within_grade_gap"] == pytest.approx(0.5, abs=0.12)


@pytest.mark.skipif(not (ROOT / "runs_kaggle" / "trainhibou").exists(), reason="needs the development runs")
def test_known_development_results():
    """The evaluation code gives the numbers already in experiments.md when fed development predictions."""
    splits, rk = ROOT / "kaggle" / "splits" / "splits.csv", ROOT / "runs_kaggle"
    a = ev.compare.load_run(rk / "trainhibou/runs/20261122-1942_abmil", splits)
    b = ev.compare.load_run(rk / "trainhiboustain/runs/20261125-1648_abmil", splits)
    d = a.rename(columns={"pred": "original|fragments"}).assign(**{"macenko|fragments": b.pred})
    r = ev.q2(d)
    assert (r["original_caught"], r["macenko_caught"], r["gg2_slides"]) == (374, 345, 574)
    p = ev.primary(d)
    assert [round(p[w]["qwk"], 3) for w in ("radboud", "karolinska", "all")] == [0.849, 0.898, 0.884]
    parts = []
    for c, other in (("radboud", "karolinska"), ("karolinska", "radboud")):
        t = {"centre": c}
        for m, (_, runs) in locked.CROSS.items():
            for seed, run in zip(locked.SEEDS, runs):
                x = json.loads((rk / run / f"preds_test_{c}.json").read_text())
                for name in [f"_seed{seed}"] + [""] * (seed == 42):       # seed 42 also stands in for the ensemble
                    t.update({"y": x["yt"], f"{m}_trained_on_{c}{name}|fragments": x["within"], f"{m}_trained_on_{other}{name}|fragments": x["cross"]})
        parts.append(pd.DataFrame(t))
    q = ev.q3(pd.concat(parts, ignore_index=True))
    assert [round(q[c][k], 3) for c in ("radboud", "karolinska") for k in ("original_drop", "macenko_drop")] == [-0.235, -0.099, -0.821, -0.275]
    assert q["confirmed"]
    for c, a, b in (("radboud", [-0.235, -0.188, -0.203], [-0.099, -0.100, -0.097]), ("karolinska", [-0.821, -0.845, -0.794], [-0.275, -0.311, -0.238])):
        assert [round(q[c]["per_seed"][s]["original_drop"], 3) for s in ("42", "1", "2")] == a
        assert [round(q[c]["per_seed"][s]["macenko_drop"], 3) for s in ("42", "1", "2")] == b
