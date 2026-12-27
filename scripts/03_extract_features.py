"""Run every tile through a frozen encoder and save one feature bag per slide.

  data/features/<image_id>.pt = {"features": (N, D) float16, "coords": (N, 2)}
  D = 1024 for resnet50, 768 for hibou-b, 3072 for midnight (see iris/features.py)

Usage:
  python scripts/03_extract_features.py              # CPU (slow, fine for ~300 slides)
  python scripts/03_extract_features.py --device cuda  # on Kaggle / Colab
  python scripts/03_extract_features.py --encoder midnight --out data/features_midnight
  python scripts/03_extract_features.py --stain macenko    # repaint every tile to the same H&E colours first
  python scripts/03_extract_features.py --stain jitter --out data/features_aug
        # stain augmentation: give each slide a random new colouring (same for all its tiles);
        # training then mixes these bags with the original ones (see --aug-features in 04_train.py)
  python scripts/03_extract_features.py --stain macenko+jitter --out data/features_both_aug
        # both: normalise first, then the same random colouring as --stain jitter gives that slide;
        # training mixes these bags with the --stain macenko ones
"""
import argparse
import os
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor

from iris.config import PATHS, TileConfig
from iris.data import stain
from iris.data.tiling import open_slide, read_batch, read_tile
from iris.features import FEAT_DIMS, build_extractor


STAIN_MODES = ["none", "macenko", "jitter", "macenko+jitter"]


def recolouring(mode, slide, coords, cfg, slide_id, aug_seed=0):
    """What to do to each tile's colours before the encoder, and what to record in the bag.

    Returns (recolour, bag): recolour(tile) -> tile, and the bag's stain entries.
    The random colouring depends only on the slide id and aug_seed, so a rerun gives the same
    one, and "macenko+jitter" gives each slide the same colouring as "jitter" does.
    """
    assert mode in STAIN_MODES, mode
    bag, steps = {}, []
    if "macenko" in mode:
        he, max_c, bag["stain_reference_colours"] = stain.fit_slide(slide, coords, cfg)
        bag["stain_colours"] = torch.from_numpy(he.astype(np.float32))
        bag["stain_strengths"] = torch.from_numpy(max_c.astype(np.float32))
        steps.append(lambda t: stain.normalize(t, he, max_c))
    if "jitter" in mode:
        factors = stain.random_factors(np.random.default_rng([aug_seed, int(slide_id[:12], 16)]))
        bag["stain_factors"] = torch.from_numpy(factors)
        steps.append(lambda t: stain.jitter(t, factors))

    def recolour(tile):
        for step in steps:                   # normalise first, then recolour
            tile = step(tile)
        return tile
    return recolour, bag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4, help="tiles read at the same time")
    ap.add_argument("--encoder", default="resnet50", choices=list(FEAT_DIMS))
    ap.add_argument("--out", type=Path, default=PATHS.features, help="folder for the feature bags")
    ap.add_argument("--stain", choices=STAIN_MODES, default="none",
                    help="macenko: stain-normalise every tile first; jitter: random colouring per slide; "
                         "macenko+jitter: normalise, then the random colouring (see iris/data/stain.py)")
    ap.add_argument("--aug-seed", type=int, default=0, help="with jitter: which random colourings")
    args = ap.parse_args()

    cfg = TileConfig()
    model, tf = build_extractor(args.device, args.encoder)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    with ThreadPoolExecutor(args.workers) as pool:
        for cpath in tqdm(sorted(PATHS.coords.glob("*.npy"))[: args.limit]):
            out = args.out / f"{cpath.stem}.pt"
            if out.exists():
                continue
            coords = np.load(cpath)
            if len(coords) == 0:
                continue
            slide = open_slide(PATHS.images / f"{cpath.stem}.tiff")
            try:
                recolour, bag = recolouring(args.stain, slide, coords, cfg, cpath.stem, args.aug_seed)
                load = lambda xy: tf(recolour(read_tile(slide, xy, cfg)))
                feats = []
                for i in range(0, len(coords), args.batch):
                    batch = torch.stack(read_batch(pool, load, coords[i : i + args.batch]))
                    feats.append(model(batch.to(args.device)).cpu().half())   # fp16 halves disk use
            finally:
                slide.close()
            bag.update(features=torch.cat(feats), coords=torch.from_numpy(coords))
            tmp = out.with_name(out.name + ".tmp")    # whole file or none: a stop mid-save must not look done
            torch.save(bag, tmp)
            os.replace(tmp, out)

    # TODO (speed): tiles are read by --workers threads. If reading is still the bottleneck
    # (check with htop: one core busy, others idle), wrap the tile reading in a
    # torch Dataset + DataLoader(num_workers=4..8).


if __name__ == "__main__":
    main()
