"""Why does Iris over-grade PAR? Grade the external slides again from fewer tiles (rule in experiments.md, 2026-11-29).

PAR slides have about 4 times as many tiles as PANDA slides (median 1,914 against about 500),
with many core edges and small fragments. Two ways of showing the model fewer tiles:
  A  how many tiles: 500 random tiles per slide (all tiles if 500 or fewer), 10 random draws,
     probabilities averaged over the draws and the 5 fold models
  B  what kind of tiles: interior tiles only, i.e. tiles whose 8 neighbouring positions all hold
     tissue tiles too (drops core edges and small fragments); a slide with fewer than 20 interior
     tiles keeps all its tiles
Also grades from all tiles again, as a check: it must match scripts/14_grade_external.py.
No retraining; the same PANDA-trained fold models as the main PAR test.

Usage:
  python scripts/16_par_tile_test.py data/external/par/grundium/original \
      runs_kaggle/trainhibou/runs/20261122-1942_abmil --out runs/par/tiles
Writes all.csv, random500.csv, interior.csv (same columns as 14_grade_external.py), then judge with
  python scripts/15_external_vs_pathologists.py runs/par/original.csv runs/par/tiles/random500.csv \
      runs/par/tiles/interior.csv --names all random500 interior
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from iris.config import TrainConfig
from iris.data.tiling import TARGET_MPP

N_RANDOM, DRAWS, MIN_INTERIOR = 500, 10, 20
TILE_UM = 256 * TARGET_MPP          # 128 um of tissue per tile, as in PANDA at 20x

_spec = importlib.util.spec_from_file_location("grade_external", Path(__file__).parent / "14_grade_external.py")
grade_external = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(grade_external)


def interior(coords: np.ndarray, mpp: float) -> np.ndarray:
    """True for tiles whose 8 neighbouring grid positions all hold tiles."""
    step = TILE_UM / mpp                                      # tile size in level-0 pixels
    g = np.rint((coords - coords.min(0)) / step).astype(int)  # grid position of each tile
    assert len({tuple(p) for p in g}) == len(g), "two tiles on the same grid position"
    grid = np.zeros(g.max(0) + 3, bool)
    grid[g[:, 0] + 1, g[:, 1] + 1] = True
    full = np.ones(len(g), bool)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            full &= grid[g[:, 0] + 1 + dx, g[:, 1] + 1 + dy]
    return full


def ensemble(models, x):
    with torch.no_grad():
        return torch.stack([m(x)["logits"].softmax(-1).squeeze(0) for m in models]).mean(0)


def row(name, n, probs):
    return {"slide": name, "tiles": n, "grade": int(probs.argmax()),
            **{f"p{g}": round(float(probs[g]), 4) for g in range(len(probs))}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("features", type=Path)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    cfg = TrainConfig()
    files = sorted(args.features.glob("*.pt"))
    models = grade_external.load_models(args.run_dir, 768, cfg)
    rng = np.random.default_rng(0)
    out = {"all": [], "random500": [], "interior": []}
    few_interior = 0
    for i, f in enumerate(files):
        bag = torch.load(f, weights_only=True)
        x, coords = bag["features"].float(), bag["coords"].numpy()
        n = len(x)
        out["all"].append(row(f.stem, n, ensemble(models, x)))
        if n <= N_RANDOM:
            pa = ensemble(models, x)
        else:
            pa = torch.stack([ensemble(models, x[torch.from_numpy(rng.choice(n, N_RANDOM, replace=False))])
                              for _ in range(DRAWS)]).mean(0)
        out["random500"].append(row(f.stem, min(n, N_RANDOM), pa))
        keep = interior(coords, float(bag["mpp"]))
        if keep.sum() < MIN_INTERIOR:
            few_interior += 1
            keep[:] = True
        out["interior"].append(row(f.stem, int(keep.sum()), ensemble(models, x[torch.from_numpy(keep)])))
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(files)} slides", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    for k, rows in out.items():
        pd.DataFrame(rows).to_csv(args.out / f"{k}.csv", index=False)
    inter = pd.DataFrame(out["interior"]).tiles / pd.DataFrame(out["all"]).tiles
    print(f"interior tiles kept: median {inter.median():.0%} of a slide's tiles; "
          f"{few_interior} slides had fewer than {MIN_INTERIOR} interior tiles and kept all")


if __name__ == "__main__":
    main()
