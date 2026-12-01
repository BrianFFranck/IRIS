"""Which PANDA slides does Iris grade far off, and why? (exploratory, 2026-12-01)

The ordinal loss did not reduce the slides graded 3+ grade groups from their reference grade
(experiments.md, 2026-11-30). Before another training change, look at those slides:

  A  all development slides (out-of-fold predictions of the run): where the far-off slides come
     from and go to, by centre; over-graded (Iris higher) or under-graded
  B  slides with features on this computer: how sure the out-of-fold model was (probability of
     the grade it gave), far-off slides against the others. Graded from all tiles, as in
     training; checked against the run's own predictions
  C  Radboud slides with a label mask: a grade read from the mask, compared with the reference
     grade. Mask grade, fixed before looking: a pattern (3, 4, 5) counts if it covers at least
     5% of the slide's cancer pixels; primary = the largest, secondary = the next largest (the
     primary again if no other counts); no cancer if pattern pixels are under 1% of the tissue.
     Gleason score -> ISUP as usual. The masks were drawn semi-automatically, so they are a
     second opinion, not the truth.

Only development slides; the test set stays locked. Nothing here changes a model.

Usage:
  python scripts/18_far_off_slides.py runs_kaggle/trainhibou/runs/20261122-1942_abmil \
      --features data/hibou20x_dl/features --out runs/far_off/main.json
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import openslide
import pandas as pd
import torch

from iris.config import PATHS, TrainConfig
from iris.models import MODELS

FAR = 3
PATTERN_SHARE = 0.05        # of the cancer pixels
CANCER_SHARE = 0.01         # of the tissue pixels

_spec = importlib.util.spec_from_file_location("compare_runs", Path(__file__).parent / "12_compare_runs.py")
compare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compare)


def isup(primary, secondary):
    s = {(3, 3): 1, (3, 4): 2, (4, 3): 3, (4, 4): 4, (3, 5): 4, (5, 3): 4}
    return s.get((primary, secondary), 5)            # 4+5, 5+4, 5+5


def mask_grade(path):
    """ISUP grade read from a Radboud label mask (lowest pyramid level, first colour channel)."""
    m = openslide.OpenSlide(str(path))
    lv = m.level_count - 1
    a = np.array(m.read_region((0, 0), lv, m.level_dimensions[lv]))[..., 0]
    m.close()
    tissue = (a > 0).sum()
    counts = {p: int((a == p).sum()) for p in (3, 4, 5)}
    cancer = sum(counts.values())
    if tissue == 0 or cancer < CANCER_SHARE * tissue:
        return 0
    present = sorted((p for p in counts if counts[p] >= PATTERN_SHARE * cancer), key=lambda p: -counts[p])
    return isup(present[0], present[1] if len(present) > 1 else present[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--features", type=Path, required=True, help="feature bags of the run's encoder (part B)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = {"run": str(args.run_dir)}
    args.out.parent.mkdir(parents=True, exist_ok=True)

    d = compare.load_run(args.run_dir, PATHS.splits)
    folds = pd.read_csv(PATHS.splits).set_index("image_id").fold
    d["fold"] = folds.loc[d.index].values
    d["far"] = (d.pred - d.y).abs() >= FAR
    d["over"] = d.pred > d.y

    # ---- A
    print(f"=== A: all {len(d)} development slides ===")
    out["A"] = {}
    for c, g in d.groupby("centre"):
        f = g[g.far]
        cells = f.groupby(["y", "pred"]).size().sort_values(ascending=False)
        out["A"][c] = {"slides": len(g), "far_off": len(f), "over_graded": int(f.over.sum()),
                       "under_graded": int((~f.over).sum()),
                       "by_reference_grade": {int(k): int(v) for k, v in f.y.value_counts().sort_index().items()},
                       "top_cells": [[int(y), int(p), int(n)] for (y, p), n in cells.head(6).items()]}
        a = out["A"][c]
        print(f"{c}: {a['far_off']} of {a['slides']} far off; Iris higher on {a['over_graded']}, lower on {a['under_graded']}")
        print(f"  reference grade of the far-off slides: {a['by_reference_grade']}")
        print(f"  most common (reference -> Iris): " + ", ".join(f"{y}->{p}: {n}" for y, p, n in a["top_cells"]))

    # ---- B
    have = [i for i in d.index if (args.features / f"{i}.pt").exists()]
    print(f"\n=== B: confidence, {len(have)} slides with features here ===")
    cfg = TrainConfig()
    rows = []
    for k in sorted(d.fold.unique()):
        m = MODELS["abmil"](feat_dim=768, hidden_dim=cfg.hidden_dim, n_classes=cfg.n_classes, dropout=cfg.dropout)
        m.load_state_dict(torch.load(args.run_dir / f"fold{k}" / "best.pt", map_location="cpu"))
        m.eval()
        for i in [i for i in have if d.at[i, "fold"] == k]:
            x = torch.load(args.features / f"{i}.pt", weights_only=True)["features"].float()
            with torch.no_grad():
                pr = m(x)["logits"].softmax(-1)[0].numpy()
            rows.append({"image_id": i, "p_given": float(pr.max()), "p_reference": float(pr[d.at[i, "y"]]),
                         "pred_here": int(pr.argmax())})
    b = pd.DataFrame(rows).set_index("image_id").join(d)
    same = int((b.pred_here == b.pred).sum())
    print(f"check: same grade as the run's own predictions on {same} of {len(b)} slides")
    out["B"] = {"slides": len(b), "reproduced": same, "groups": {}}
    for c, g in b.groupby("centre"):
        for far, h in g.groupby("far"):
            key = f"{c} {'far off' if far else 'others'}"
            r = {"n": len(h), "median_p_given": float(h.p_given.median()),
                 "share_p_given_over_0.8": float((h.p_given > 0.8).mean()),
                 "median_p_reference": float(h.p_reference.median())}
            out["B"]["groups"][key] = r
            print(f"  {key:22s} ({r['n']:4d}): probability of the grade given, median {r['median_p_given']:.2f}, "
                  f"over 0.8 on {r['share_p_given_over_0.8']:.0%}; probability of the reference grade, median {r['median_p_reference']:.2f}")
    b[["centre", "y", "pred", "far", "p_given", "p_reference"]].to_csv(args.out.with_suffix(".slides.csv"))

    # ---- C
    rad = [i for i in d.index[d.centre == "radboud"] if (PATHS.masks / f"{i}_mask.tiff").exists()]
    print(f"\n=== C: Radboud mask grade, {len(rad)} slides with a mask here ===")
    c = d.loc[rad].copy()
    c["mask"] = [mask_grade(PATHS.masks / f"{i}_mask.tiff") for i in rad]
    c["mask_vs_ref"] = (c["mask"] - c.y).abs()
    out["C"] = {"slides": len(c), "groups": {}}
    for far, h in c.groupby("far"):
        key = "far off" if far else "others"
        r = {"n": len(h), "mask_equals_reference": float((h.mask_vs_ref == 0).mean()),
             "mask_2plus_from_reference": int((h.mask_vs_ref >= 2).sum()),
             "share_mask_2plus_from_reference": float((h.mask_vs_ref >= 2).mean())}
        if far:
            r["iris_closer_to_mask_than_to_reference"] = int(((h.pred - h["mask"]).abs() < (h.pred - h.y).abs()).sum())
            r["iris_equals_mask"] = int((h.pred == h["mask"]).sum())
        out["C"]["groups"][key] = r
        print(f"  {key:8s} ({r['n']:4d}): mask grade = reference on {r['mask_equals_reference']:.0%}; "
              f"mask 2+ grades from reference on {r['mask_2plus_from_reference']} ({r['share_mask_2plus_from_reference']:.0%})")
        if far:
            print(f"           Iris's grade closer to the mask than to the reference on {r['iris_closer_to_mask_than_to_reference']} "
                  f"of {r['n']}; equal to the mask on {r['iris_equals_mask']}")
    c[["y", "pred", "mask", "far"]].to_csv(args.out.with_suffix(".masks.csv"))

    json.dump(out, open(args.out, "w"), indent=1)
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
