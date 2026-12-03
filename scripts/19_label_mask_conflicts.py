"""List the Radboud slides whose reference grade and annotation-mask grade are 2+ grade groups apart.

Reads the per-slide mask grades written by scripts/18_far_off_slides.py (part C, all Radboud
development slides with a mask) and writes the list used by `04_train.py --exclude`.
The filter uses only the reference label and the mask, never Iris's predictions, so it does
not pick slides by how well Iris grades them.

Usage:
  python scripts/19_label_mask_conflicts.py runs_kaggle/far_off/far_off/main.masks.csv \
      --out kaggle/splits/label_mask_conflicts.csv
"""
import argparse
from pathlib import Path

import pandas as pd

GAP = 2          # grade groups between the reference and the mask grade


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("masks_csv", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    m = pd.read_csv(args.masks_csv, index_col="image_id")
    flag = m[(m["mask"] - m.y).abs() >= GAP]
    flag = flag.rename(columns={"y": "reference"})[["reference", "mask"]].sort_index()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    flag.to_csv(args.out)
    print(f"{len(flag)} of {len(m)} Radboud slides: mask {GAP}+ grade groups from the reference "
          f"(mask lower on {(flag['mask'] < flag.reference).sum()}); saved {args.out}")


if __name__ == "__main__":
    main()
