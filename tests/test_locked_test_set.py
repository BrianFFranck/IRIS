"""Tests for the locked test set scripts (22, 23, 24). No test slide or test grade is opened.

Run: pytest tests/test_locked_test_set.py
"""
import importlib.util
import json

import numpy as np
import pandas as pd
import pytest

from iris import locked
from iris.config import ROOT


def script(name):
    spec = importlib.util.spec_from_file_location(name[3:-3], ROOT / "scripts" / name)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ev = script("24_test_evaluate.py")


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
        for m, run in (("original", "crosscentre_hibou/runs/20261122-2220_crosscentre"), ("macenko", "crosscentre_stain/runs/20261125-0006_crosscentre")):
            x = json.load(open(rk / run / f"preds_test_{c}.json"))
            t.update({"y": x["yt"], f"{m}_trained_on_{c}|fragments": x["within"], f"{m}_trained_on_{other}|fragments": x["cross"]})
        parts.append(pd.DataFrame(t))
    q = ev.q3(pd.concat(parts, ignore_index=True))
    assert [round(q[c][k], 3) for c in ("radboud", "karolinska") for k in ("original_drop", "macenko_drop")] == [-0.235, -0.099, -0.821, -0.275]
    assert q["confirmed"]
