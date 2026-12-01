"""Does grading from interior tiles only hurt Iris on PANDA? (rule in experiments.md, 2026-11-29)

On PAR, leaving out core edges and small fragments (interior tiles only) cut the over-grading.
That choice was made after seeing PAR, so first check it does no harm where Iris works: every
PANDA development slide is graded by the fold model that never trained on it (out-of-fold, as in
training), once from all its tiles and once from its interior tiles only (a slide with fewer than
20 interior tiles keeps all its tiles, as on PAR). Same models, no retraining.

Writes, for each version, fold<k>/val_preds.json like a training run, so the two can be compared
with scripts/12_compare_runs.py; the all-tiles version must reproduce the training run's own
val_preds.json (counted and printed here: compare the two numbers).

Usage:
  python scripts/17_interior_panda.py FEATURES_DIR RUN_DIR --splits data/splits.csv --out runs/interior_panda
  then: python scripts/12_compare_runs.py runs/interior_panda/all runs/interior_panda/interior --names all interior
  (with --keep cores the second folder is runs/interior_panda/cores)
  --keep cores: leave out only small fragments (groups of fewer than 20 touching tiles) instead
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from iris.config import TrainConfig
from iris.data.tiling import core_tiles, interior_tiles
from iris.models import MODELS

STEP = 256            # PANDA 20x tiles: 256 px at level 0, so the grid spacing is 256 level-0 pixels
MIN_INTERIOR = 20
NO_FEATURES = {"3790f55cad63053e956fb73027179707"}   # the one development slide without tissue tiles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("features", type=Path)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--keep", choices=["interior", "cores"], default="interior",
                    help="interior: tiles with all 8 neighbours; cores: all tiles except groups of fewer than 20 (fragments)")
    args = ap.parse_args()
    pick = {"interior": lambda c: interior_tiles(c, STEP), "cores": lambda c: core_tiles(c, STEP, MIN_INTERIOR)}[args.keep]

    cfg = TrainConfig()
    df = pd.read_csv(args.splits)
    kept, fallback, total = [], 0, 0
    for k in sorted(df.fold.unique()):
        m = MODELS["abmil"](feat_dim=768, hidden_dim=cfg.hidden_dim, n_classes=cfg.n_classes, dropout=cfg.dropout)
        m.load_state_dict(torch.load(args.run_dir / f"fold{k}" / "best.pt", map_location="cpu"))
        m.eval()
        done = []
        res = {"all": {"y_true": [], "y_pred": [], "image_ids": []}, args.keep: {"y_true": [], "y_pred": [], "image_ids": []}}
        for r in df[df.fold == k].itertuples():
            f = args.features / f"{r.image_id}.pt"
            if not f.exists():                 # no features (the empty slide, or not on this computer)
                continue
            bag = torch.load(f, weights_only=True)
            x, coords = bag["features"].float(), bag["coords"].numpy()
            keep = pick(coords)
            total += 1
            done.append(r.image_id)
            kept.append(keep.mean())
            if keep.sum() < MIN_INTERIOR:
                fallback += 1
                keep[:] = True
            with torch.no_grad():
                for name, xx in (("all", x), (args.keep, x[torch.from_numpy(keep)])):
                    res[name]["y_true"].append(int(r.isup_grade))
                    res[name]["image_ids"].append(r.image_id)
                    res[name]["y_pred"].append(int(m(xx)["logits"].argmax(-1)))
        for name, p in res.items():
            (args.out / name / f"fold{k}").mkdir(parents=True, exist_ok=True)
            json.dump(p, open(args.out / name / f"fold{k}" / "val_preds.json", "w"))
        # check: all tiles must give the training run's own prediction on every slide
        ref = json.load(open(args.run_dir / f"fold{k}" / "val_preds.json"))
        ids = [i for i in df[df.fold == k].image_id if i not in NO_FEATURES]
        assert len(ids) == len(ref["y_pred"]), f"fold {k}: slide list differs from the training run"
        ref_pred = dict(zip(ids, ref["y_pred"]))
        same = sum(ref_pred[i] == p for i, p in zip(done, res["all"]["y_pred"]))
        print(f"fold {k}: {len(done)} slides graded; all tiles reproduce the training run on {same}"
              f"{'' if len(done) == len(ids) else f' (only {len(done)} of {len(ids)} slides have features here)'}", flush=True)
    print(f"{args.keep} tiles kept: median {np.median(kept):.0%} of a slide's tiles; "
          f"{fallback} of {total} slides had fewer than {MIN_INTERIOR} such tiles and kept all")


if __name__ == "__main__":
    main()
