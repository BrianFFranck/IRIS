"""Are features extracted today the same as the saved ones? (docs/test_protocol.md, section 3, step 4)

The models were trained on features made in November. If Kaggle's software or the encoder had changed
since, the test features would differ from what the models know, and nobody would notice. So before any
test slide is opened, kaggle/test_features tiles and encodes a few DEVELOPMENT slides again and compares
them here with the saved bags: same tiles, and for every tile a cosine similarity of at least 0.999
(laptop against Kaggle gave 1.0000 on 2026-11-29). Exits with an error if one slide differs.

Usage:  python scripts/26_feature_drift.py --new DIR --saved DIR [DIR ...] [--out drift.json]
"""
import argparse
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch

from iris.features import HIBOU_REVISION

MIN_COSINE = 0.999


def compare(new, saved):
    """Two bags of the same slide -> same tiles or not, and the lowest tile-by-tile cosine similarity."""
    if not torch.equal(new["coords"], saved["coords"]) or new["features"].shape != saved["features"].shape:
        return {"same_tiles": False, "min_cosine": None, "ok": False}
    c = torch.nn.functional.cosine_similarity(new["features"].double(), saved["features"].double(), dim=1).min().item()
    return {"same_tiles": True, "min_cosine": c, "ok": c >= MIN_COSINE}        # NaN is not >= : fails


def versions():
    out = {"hibou_b_revision": HIBOU_REVISION}
    for p in ("torch", "torchvision", "transformers", "huggingface_hub", "openslide-python", "numpy", "scikit-image"):
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            out[p] = None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", type=Path, required=True, help="bags extracted now")
    ap.add_argument("--saved", type=Path, nargs="+", required=True, help="folders with the bags the models were trained on")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    res = {"versions": versions(), "slides": {}}
    for f in sorted(args.new.glob("*.pt")):
        old = next((d / f.name for d in args.saved if (d / f.name).exists()), None)
        if old is None:
            raise SystemExit(f"STOP: no saved features for {f.stem}")
        res["slides"][f.stem] = compare(torch.load(f, weights_only=True), torch.load(old, weights_only=True))
    if args.out:
        args.out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    if not res["slides"]:
        raise SystemExit("STOP: no slides to compare")
    bad = [s for s, r in res["slides"].items() if not r["ok"]]
    if bad:
        raise SystemExit(f"STOP: {len(bad)} of {len(res['slides'])} slides differ from the saved features: {bad[:3]}")
    print(f"{len(res['slides'])} slides: same tiles and same features as the saved ones")


if __name__ == "__main__":
    main()
