"""Locked test set, step 5: grade the test slides with every model, and find each slide's twin.

Uses the slide features only; no grade is read. Refuses to run on the test set without the lock.
Writes docs/test_predictions/ (to commit BEFORE scripts/24_test_evaluate.py):
  grades.csv   one row per slide, one column per model set and tile rule
  twins.csv    similarity to the most similar development slide of the same centre
  hashes.json  SHA-256 of these files and of the full probabilities (kept in runs/test_set/)

Usage:
  python scripts/23_test_predict.py --original FEATURES_DIR --macenko FEATURES_DIR
  python scripts/23_test_predict.py --rehearsal 300 --original data/hibou20x_dl/features --macenko data/hibou20x_dl/features
     # try-out on development slides: checks that the script works, NOT how good Iris is (the models
     # trained on these slides, and the laptop has no Macenko features, so the originals stand in)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from iris.config import ROOT, TrainConfig
from iris.data.tiling import tiles_to_grade
from iris.locked import CENTRES, PREDICTIONS, check_lock, model_sets, sha256, test_slides
from iris.models import MODELS

EMBEDDINGS = ROOT / "runs_kaggle" / "slide_embeddings" / "slide_embeddings.npz"
DEV_SPLITS = ROOT / "kaggle" / "splits" / "splits.csv"
STEP = 256                       # PANDA 20x: tiles are 256 level-0 pixels apart


def load(path, cfg):
    m = MODELS["abmil"](feat_dim=768, hidden_dim=cfg.hidden_dim, n_classes=cfg.n_classes, dropout=cfg.dropout)
    m.load_state_dict(torch.load(path, map_location="cpu"))
    return m.eval()


def twins(ids, centres, means):
    """Protocol section 5: cosine similarity to the closest development slide of the same centre."""
    emb = np.load(EMBEDDINGS)
    dev_centre = pd.read_csv(DEV_SPLITS, usecols=["image_id", "data_provider"]).set_index("image_id").data_provider
    dev_ids = emb["image_id"].astype(str)
    dev_c = dev_centre.loc[dev_ids].values
    unit = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
    out = pd.DataFrame({"image_id": ids, "centre": centres, "twin": "", "similarity": np.nan})
    for c in CENTRES:
        dev = emb["mean"][dev_c == c].astype(np.float64)
        rows = np.flatnonzero(np.asarray(centres) == c)
        if not len(rows):
            continue
        mu, sd = dev.mean(0), dev.std(0) + 1e-8               # the development slides' own scale
        sim = unit((means[rows] - mu) / sd) @ unit((dev - mu) / sd).T
        sim[np.asarray(ids)[rows][:, None] == dev_ids[dev_c == c][None, :]] = -np.inf    # never its own twin (rehearsal)
        out.loc[rows, "twin"] = dev_ids[dev_c == c][sim.argmax(1)]
        out.loc[rows, "similarity"] = sim.max(1).round(6)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--original", type=Path, required=True)
    ap.add_argument("--macenko", type=Path, required=True)
    ap.add_argument("--rehearsal", type=int, metavar="N", help="N development slides instead of the test set")
    args = ap.parse_args()
    dirs = {"original": args.original, "macenko": args.macenko}

    if args.rehearsal:
        dev = pd.read_csv(DEV_SPLITS, usecols=["image_id", "data_provider"]).rename(columns={"data_provider": "centre"})
        slides = dev[[(args.original / f"{i}.pt").exists() for i in dev.image_id]].sample(args.rehearsal, random_state=42)
        out = full = ROOT / "runs" / "test_rehearsal"
    else:
        check_lock()
        slides, out, full = test_slides(), PREDICTIONS, ROOT / "runs" / "test_set"
        if (out / "hashes.json").exists():
            raise SystemExit("STOP: the test slides were already graded. Predictions are made once.")
    slides = slides.reset_index(drop=True)
    have = np.array([all((d / f"{i}.pt").exists() for d in dirs.values()) for i in slides.image_id])
    no_tiles = slides[~have].image_id.tolist()
    if len(no_tiles) > 5:                  # one of 9,022 development slides had no tissue tiles
        raise SystemExit(f"STOP: {len(no_tiles)} slides have no features; were all the features downloaded?")
    print(f"{len(slides)} slides, {len(no_tiles)} without tissue tiles")
    slides = slides[have].reset_index(drop=True)

    cfg, sets = TrainConfig(), model_sets()
    models = {f: load(f, cfg) for f in {f for _, fs in sets.values() for f in fs}}
    grades, probs, means = [], [], []
    with torch.inference_mode():
        for n, image_id in enumerate(slides.image_id):
            row, p_of = {"image_id": image_id, "centre": slides.centre[n]}, {}
            for feats, folder in dirs.items():
                bag = torch.load(folder / f"{image_id}.pt", weights_only=True)
                x, keep = bag["features"].float(), tiles_to_grade(bag["coords"].numpy(), STEP)
                if feats == "original":
                    means.append(x.mean(0).numpy())
                rules = {"fragments": x[torch.from_numpy(keep)], "all_tiles": x}
                for f in {f for ft, fs in sets.values() if ft == feats for f in fs}:
                    for rule, bag_x in rules.items():
                        p_of[f, rule] = p_of[f, "fragments"] if rule == "all_tiles" and keep.all() else \
                            models[f](bag_x)["logits"].softmax(-1)[0].numpy()
            for name, (_, files) in sets.items():
                for rule in ("fragments", "all_tiles"):
                    p = np.mean([p_of[f, rule] for f in files], axis=0)
                    row[f"{name}|{rule}"] = int(p.argmax())
                    probs.append([image_id, name, rule, *p.round(5)])
            grades.append(row)
            if n % 200 == 0:
                print(n, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    full.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(grades).to_csv(out / "grades.csv", index=False)
    twins(slides.image_id.values, slides.centre.values, np.stack(means)).to_csv(out / "twins.csv", index=False)
    pd.DataFrame(probs, columns=["image_id", "models", "tiles", *[f"p{g}" for g in range(6)]]).to_csv(full / "probabilities.csv", index=False)
    (out / "hashes.json").write_text(json.dumps({
        "committed_files": {f: sha256(out / f) for f in ("grades.csv", "twins.csv")},
        "probabilities_sha256": sha256(full / "probabilities.csv"), "slides_without_tiles": no_tiles}, indent=1))
    print(f"wrote {out}" + ("" if args.rehearsal else ": commit it now, BEFORE any grade is read"))


if __name__ == "__main__":
    main()
