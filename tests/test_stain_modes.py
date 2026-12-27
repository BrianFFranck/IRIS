"""Tests for the colour options of the feature script (scripts/03_extract_features.py, recolouring).

A made-up H&E-like tile only: no slides, no encoder. Run: pytest tests/test_stain_modes.py

The four conditions compared for the paper: original colours, Macenko normalisation, stain
augmentation (random colouring per slide) and both (normalise, then the random colouring).
"""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from iris.data import stain

_spec = importlib.util.spec_from_file_location(
    "extract_features", Path(__file__).parents[1] / "scripts" / "03_extract_features.py")
ext = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ext)

SLIDE = "0005f7aaab2800f6170c399693a96917"      # a PANDA-style id: the random colouring is seeded by it


def he_tile(seed=0, size=64):
    """A tile mixing haematoxylin (purple) and eosin (pink) pixels on white, like a real H&E tile."""
    rng = np.random.default_rng(seed)
    amounts = rng.uniform(0, 1.2, (size * size, 2))
    amounts[rng.random(size * size) < 0.2] = 0                      # some empty glass
    od = amounts @ stain.HE_REF.T
    return np.clip(255 * np.exp(-od), 0, 255).reshape(size, size, 3).astype(np.uint8)


@pytest.fixture
def fixed_fit(monkeypatch):
    """fit_slide reads tiles from a slide; here it returns the fit of the made-up tile."""
    he, max_c = stain.fit(he_tile(1))
    monkeypatch.setattr(ext.stain, "fit_slide", lambda slide, coords, cfg: (he, max_c, False))
    return he, max_c


def modes(fixed_fit):
    return {m: ext.recolouring(m, None, None, None, SLIDE) for m in ext.STAIN_MODES}


def test_original_colours_are_untouched(fixed_fit):
    recolour, bag = modes(fixed_fit)["none"]
    t = he_tile()
    assert (recolour(t) == t).all() and bag == {}


def test_macenko_and_jitter_alone(fixed_fit):
    he, max_c = fixed_fit
    m = modes(fixed_fit)
    t = he_tile()
    assert (m["macenko"][0](t) == stain.normalize(t, he, max_c)).all()
    factors = m["jitter"][1]["stain_factors"].numpy()
    assert (m["jitter"][0](t) == stain.jitter(t, factors)).all()
    # the same colouring as the stain-augmentation features already on Kaggle (seeded by the slide id)
    want = stain.random_factors(np.random.default_rng([0, int(SLIDE[:12], 16)]))
    assert np.allclose(factors, want)


def test_both_normalises_first_then_recolours(fixed_fit):
    he, max_c = fixed_fit
    m = modes(fixed_fit)
    recolour, bag = m["macenko+jitter"]
    t = he_tile()
    factors = bag["stain_factors"].numpy()
    assert np.allclose(factors, m["jitter"][1]["stain_factors"].numpy()), "same colouring per slide as jitter alone"
    assert "stain_reference_colours" in bag
    assert bag["stain_colours"].shape == (3, 2) and bag["stain_strengths"].shape == (2,)
    right = stain.jitter(stain.normalize(t, he, max_c), factors)
    wrong = stain.normalize(stain.jitter(t, factors), he, max_c)   # recolouring first would be undone by the normalisation
    assert (recolour(t) == right).all()
    assert not (right == wrong).all(), "the order must matter for this test to mean anything"


def test_macenko_bag_metadata_reloads_with_weights_only(fixed_fit, tmp_path):
    """Saved stain tensors must stay compatible with torch.load(..., weights_only=True)."""
    import torch
    _, bag = modes(fixed_fit)["macenko"]
    path = tmp_path / "bag.pt"
    torch.save(bag, path)
    loaded = torch.load(path, weights_only=True)
    assert loaded["stain_colours"].shape == (3, 2) and loaded["stain_strengths"].shape == (2,)
    assert loaded["stain_reference_colours"] is False


def test_unknown_mode_is_refused():
    with pytest.raises(AssertionError):
        ext.recolouring("reinhard", None, None, None, SLIDE)
