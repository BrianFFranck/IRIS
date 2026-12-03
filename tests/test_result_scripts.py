"""Tests for the scripts that turn predictions into the reported numbers (12 and 15).

Small made-up runs and label files only. Run: pytest tests/test_result_scripts.py
"""
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd


def load(script):
    spec = importlib.util.spec_from_file_location(script.replace(".py", ""), Path(__file__).parents[1] / "scripts" / script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


compare = load("12_compare_runs.py")
external = load("15_external_vs_pathologists.py")


def test_compare_runs_matches_predictions_by_slide_id(tmp_path):
    """17_interior_panda.py may grade only some slides of a fold (features not on this computer):
    each prediction must still land on its own slide."""
    splits = pd.DataFrame({"image_id": list("abcdef"), "data_provider": ["radboud", "karolinska"] * 3,
                           "isup_grade": [0, 1, 2, 3, 4, 5], "fold": [0, 0, 0, 1, 1, 1]})
    splits.to_csv(tmp_path / "splits.csv", index=False)
    run = tmp_path / "run"
    for k, ids in ((0, ["c", "a"]), (1, ["f", "d", "e"])):     # slide b missing, order shuffled
        (run / f"fold{k}").mkdir(parents=True)
        g = splits.set_index("image_id").isup_grade
        json.dump({"y_true": [int(g[i]) for i in ids], "y_pred": [int(g[i]) for i in ids], "image_ids": ids},
                  open(run / f"fold{k}" / "val_preds.json", "w"))
    r = compare.load_run(run, tmp_path / "splits.csv")
    assert sorted(r.index) == list("acdef")
    assert (r.pred == r.y).all(), "every prediction is on its own slide"


def test_external_judge_does_not_crash_on_a_few_slides(tmp_path, monkeypatch, capsys):
    """5 slides (e.g. a rerun of failed downloads): too few for a QWK, but the script must report, not crash."""
    pd.DataFrame({"slide_id": ["C1", "C2", "C3", "C4", "C5"], "isup_1": [0, 0, 2, None, 0],
                  "isup_r2": [0, 0, 0, 0, 0], "isup_r3": [None] * 5}).to_csv(tmp_path / "labels.tsv", sep="\t", index=False)
    pd.DataFrame({"slide": [f"c{i}_grundium" for i in range(1, 6)], "grade": [0, 3, 5, 0, 0]}).to_csv(tmp_path / "g.csv", index=False)
    monkeypatch.setattr(sys, "argv", ["15", str(tmp_path / "g.csv"), "--labels", str(tmp_path / "labels.tsv"),
                                      "--out", str(tmp_path / "out.json")])
    external.main()
    out = json.load(open(tmp_path / "out.json"))["models"]["g"]
    assert out["rule"]["pass"] is None                          # not judged, not a fake PASS or FAIL
    assert sum(map(sum, out["confusion_vs_pathologist_1"])) == 4 and out["confusion_slides_left_out"] == 1
    assert "not judged" in capsys.readouterr().out


train_script = load("04_train.py")
REPO = Path(__file__).parents[1]


def test_excluded_slides_leave_training_only():
    """The label-mask conflict list (scripts/19): out of every fold's training set, but each fold
    is still judged on all its slides, so the run is compared with the main model slide for slide."""
    df = pd.read_csv(REPO / "kaggle" / "splits" / "splits.csv")
    exclude = set(pd.read_csv(REPO / "kaggle" / "splits" / "label_mask_conflicts.csv").image_id)
    assert len(exclude) == 219
    assert exclude <= set(df[df.data_provider == "radboud"].image_id), "only Radboud development slides"
    for fold in range(5):
        train = train_script.training_slides(df, fold, exclude)
        everyone_else = df[df.fold != fold]
        assert not set(train.image_id) & exclude
        assert len(train) == len(everyone_else) - len(exclude - set(df[df.fold == fold].image_id))
        assert (train.fold != fold).all()
    assert len(train_script.training_slides(df, 0)) == (df.fold != 0).sum(), "no list: nothing left out"
