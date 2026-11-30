"""Smoke tests on FAKE data: no slides, no internet needed. Run: pytest tests/

They check shapes and that the pieces fit together, not that Iris is any good.
`test_abmil_*` fail until you finish iris/models/abmil.py, which is how you
know when you're done.
"""
import numpy as np
import pandas as pd
import pytest
import torch

from iris.config import TrainConfig
from iris.data.dataset import BagDataset
from iris.data.splits import EXCLUDE, make_folds, make_test_split
from iris.data.tissue import tissue_mask
from iris.metrics import gg1_vs_gg2, qwk
from iris.runlog import is_clear_gain, previous_best
from iris.models import GatedAttentionMIL, MeanMaxPoolMIL
from iris.train import boundary_penalty, emd_loss, train_fold

D = 1024


def test_tissue_mask_finds_pink_blob():
    img = np.full((200, 200, 3), 240, dtype=np.uint8)       # light grey glass
    img[50:150, 50:150] = (200, 100, 170)                    # pink "tissue"
    m = tissue_mask(img)
    assert m[100, 100] and not m[10, 10]


def test_tissue_mask_ignores_pen_ink_and_keeps_pale_tissue():
    img = np.full((200, 200, 3), 245, dtype=np.uint8)      # glass
    img[40:160, 40:160] = (235, 205, 220)                   # PALE pink tissue
    img[20:180, 10:30] = (40, 140, 90)                      # green pen stroke
    m = tissue_mask(img)
    assert m[100, 100], "pale tissue should count as tissue"
    assert not m[100, 20], "green ink should not count as tissue"


def test_qwk_perfect_and_bad():
    assert qwk([0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5]) == pytest.approx(1.0)
    assert qwk([0, 1, 2, 3, 4, 5], [5, 4, 3, 2, 1, 0]) < 0


def test_gg1_vs_gg2_counts():
    # true:  GG2 GG2 GG2 GG1 GG1 GG3
    # pred:  GG2 GG1 GG3 GG2 GG1 GG2
    r = gg1_vs_gg2([2, 2, 2, 1, 1, 3], [2, 1, 3, 2, 1, 2])
    assert r == {"n_gg2": 3, "gg2_called_gg2": 1, "gg2_called_gg1": 1, "n_gg1": 2, "gg1_called_gg2": 1}


def test_folds_cover_everything():
    df = pd.DataFrame({"image_id": [f"s{i}" for i in range(60)],
                       "data_provider": ["karolinska", "radboud"] * 30,
                       "isup_grade": [i % 6 for i in range(60)]})
    f = make_folds(df, n_folds=5)
    assert set(f.fold) == set(range(5)) and (f.fold >= 0).all()


def test_test_split_is_stratified_and_repeatable():
    df = pd.DataFrame({"image_id": [f"s{i}" for i in range(600)],
                       "data_provider": ["karolinska", "radboud"] * 300,
                       "isup_grade": [(i // 2) % 6 for i in range(600)]})
    df.loc[0, "image_id"] = next(iter(EXCLUDE))
    s = make_test_split(df, test_frac=0.15, seed=42)
    assert len(s) == 599 and not s.image_id.isin(EXCLUDE).any()      # the bad slide is gone
    assert s.is_test.sum() == 90                                     # 15% of the slides
    per_group = s[s.is_test].groupby(["data_provider", "isup_grade"]).size()
    assert len(per_group) == 12 and per_group.between(7, 8).all()    # every lab and grade, evenly
    again = make_test_split(df, test_frac=0.15, seed=42)
    assert (s.is_test == again.is_test).all()                        # same seed, same split


def test_baseline_shapes():
    out = MeanMaxPoolMIL()(torch.randn(37, D))
    assert out["logits"].shape == (1, 6)


def test_abmil_shapes():
    model = GatedAttentionMIL().eval()
    out = model(torch.randn(37, D))
    assert out["logits"].shape == (1, 6)
    assert out["attention"].shape == (37,)
    assert out["attention"].sum().item() == pytest.approx(1.0, abs=1e-5)
    assert (out["attention"] >= 0).all()


def test_abmil_handles_one_tile():
    out = GatedAttentionMIL().eval()(torch.randn(1, D))
    assert out["attention"].item() == pytest.approx(1.0)


def test_training_end_to_end(tmp_path):
    """Fake bags where the label is hidden in the features: loss must go down."""
    rng = np.random.default_rng(0)
    rows = []
    for i in range(24):
        grade = i % 6
        feats = torch.randn(rng.integers(5, 40), D)
        feats[:, :6] *= 0.1
        feats[:, grade] += 3.0                               # a signal the model can find
        torch.save({"features": feats.half(), "coords": torch.zeros(len(feats), 2)}, tmp_path / f"s{i}.pt")
        rows.append({"image_id": f"s{i}", "isup_grade": grade})
    df = pd.DataFrame(rows)
    ds = BagDataset(df, tmp_path)
    cfg = TrainConfig(epochs=8, lr=1e-3)
    best = train_fold(MeanMaxPoolMIL(), ds, ds, cfg, tmp_path / "run")
    assert best > 0.8


def test_new_best_needs_same_slides_and_more_than_noise():
    log = ("| 2026-11-11 | abmil | 998 | 1 | x | **0.69 ± 0.03** (folds) | 19 / 125 | `a` | n |\n"
           "| 2026-11-10 | meanmax | 299 | 1 | x | **0.47 ± 0.11** (folds) | 0 / 38 | `b` | n |\n")
    best = previous_best(log, 998)
    assert best == (0.69, 0.03)
    assert previous_best(log, 1500) is None                       # other slide count: nothing to compare
    assert not is_clear_gain({"mean": 0.71, "std": 0.03}, best)     # +0.02: noise
    assert is_clear_gain({"mean": 0.74, "std": 0.03}, best)         # +0.05: real


def test_boundary_penalty_only_at_the_gg1_gg2_boundary():
    logits = torch.log(torch.tensor([[0.05, 0.50, 0.30, 0.05, 0.05, 0.05]]))
    assert boundary_penalty(logits, torch.tensor([2])).item() == pytest.approx(0.50)   # true GG2: mass on GG1
    assert boundary_penalty(logits, torch.tensor([1])).item() == pytest.approx(0.30)   # true GG1: mass on GG2
    assert boundary_penalty(logits, torch.tensor([4])).item() == 0                     # elsewhere: no penalty



def sure_of(grade):
    """Logits of a model that is (almost) certain of one grade."""
    logits = torch.full((1, 6), -50.0)
    logits[0, grade] = 50.0
    return logits


def test_emd_loss_costs_more_the_further_off():
    true0 = torch.tensor([0])
    assert emd_loss(sure_of(0), true0).item() == pytest.approx(0.0, abs=1e-6)     # perfect: no loss
    assert emd_loss(sure_of(1), true0).item() == pytest.approx(1.0)               # one grade off
    assert emd_loss(sure_of(5), true0).item() == pytest.approx(5.0)               # benign called ISUP 5
    true2 = torch.tensor([2])
    assert emd_loss(sure_of(1), true2).item() == pytest.approx(emd_loss(sure_of(3), true2).item())   # too low = too high


def test_emd_loss_can_train():
    logits = torch.zeros(1, 6, requires_grad=True)          # unsure: all grades equally likely
    emd_loss(logits, torch.tensor([4])).backward()
    assert logits.grad[0, 4] < 0 and logits.grad[0, 0] > 0   # pushes towards grade 4, away from benign
