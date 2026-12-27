"""Feature bags for slides from OTHER datasets (external validation), e.g. PAR (Erbil, Iraq).

Same output as 03_extract_features.py, so the PANDA-trained models can grade them unchanged:
  <out>/<slide name>.pt = {"features": (N, D) float16, "coords": (N, 2) level-0 corners, + info}

Differences from 03:
  - tiles are cut by MICRONS, not by pyramid level (iris/data/tiling.py, MicronTiler): every
    tile covers the same ~128 x 128 um of tissue as a PANDA 20x tile and is shrunk to 256 px,
    whatever the scanner's resolution;
  - slides can be URLs: each one is downloaded, turned into features and deleted again, so
    hundreds of GB of slides never need to be stored at once ("streaming").

Nothing here trains anything: external slides are only ever graded.

Usage:
  python scripts/13_external_features.py --slides a.svs b.svs --out data/external/par_grundium
  python scripts/13_external_features.py --list urls.txt --out ... --encoder hibou-b --device cuda
  python scripts/13_external_features.py ... --stain macenko        # stain-normalised version
  python scripts/13_external_features.py ... --stain none macenko   # both from ONE download:
        # writes <out>/original/ and <out>/macenko/
  --prefetch 3       download the next 3 slides while the current one is processed
  --hours 11         start no new slide after 11 h (Kaggle stops sessions at 12 h)
"""
import argparse
import http.client
import os
import shutil
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from iris.data import stain
from iris.data.tiling import MicronTiler, open_slide, read_batch
from iris.features import FEAT_DIMS, build_extractor

DOWNLOAD_TRIES = 5


def file_name(src: str) -> str:
    """Last part of a path or URL, without a query (Zenodo links end in ?download=1)."""
    return src.split("?", 1)[0].rstrip("/").split("/")[-1]


def slide_name(fname: str) -> str:
    """c001a_grundium.svs -> c001a_grundium; 1_057.ome.tiff -> 1_057."""
    for ext in (".ome.tiff", ".ome.tif"):
        if fname.lower().endswith(ext):
            return fname[: -len(ext)]
    return fname.rsplit(".", 1)[0]


def fetch(src: str, tmp: Path) -> tuple[Path, bool]:
    """Local path of a slide; URLs are downloaded to tmp first. Returns (path, downloaded)."""
    if "://" not in src:
        return Path(src), False
    dest = tmp / file_name(src)
    for attempt in range(DOWNLOAD_TRIES):
        try:
            with urllib.request.urlopen(src, timeout=120) as r, open(dest, "wb") as f:
                expected = int(r.headers.get("Content-Length") or 0)
                shutil.copyfileobj(r, f, length=1 << 22)
            # a connection closed early is NOT an error for urllib: the file just ends short
            # (5 PAR slides were lost this way on 2026-11-28), so check the size the server announced
            got = dest.stat().st_size
            if expected and got != expected:
                raise OSError(f"download cut short: {got:,} of {expected:,} bytes")
            return dest, True
        except (OSError, http.client.HTTPException) as e:
            dest.unlink(missing_ok=True)           # a partial slide can be GBs: never keep it
            print(f"  download failed ({e}), retry {attempt + 1}/{DOWNLOAD_TRIES}", flush=True)
            time.sleep(10)
    raise RuntimeError(f"could not download {src}")


def save_bag(bag, path: Path):
    """Write to a temporary name, then rename: a run stopped mid-save (Kaggle's time limit) leaves no
    half-written <name>.pt that a rerun would take as done."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(bag, tmp)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slides", nargs="*", default=[], help="slide files or URLs")
    ap.add_argument("--list", type=Path, help="text file with one slide path or URL per line")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--encoder", default="hibou-b", choices=list(FEAT_DIMS))
    ap.add_argument("--stain", choices=["none", "macenko"], nargs="+", default=["none"])
    ap.add_argument("--prefetch", type=int, default=0, help="slides downloaded ahead, in parallel")
    ap.add_argument("--hours", type=float, default=None, help="start no new slide after this many hours")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    sources = list(args.slides)
    if args.list:
        with open(args.list) as f:
            sources += [l.strip() for l in f if l.strip() and not l.startswith("#")]
    outs = {st: (args.out if len(args.stain) == 1 else args.out / ("original" if st == "none" else st)) for st in args.stain}
    for o in outs.values():
        o.mkdir(parents=True, exist_ok=True)
    name_of = lambda src: slide_name(file_name(src))
    todo = [s for s in sources if not all((o / f"{name_of(s)}.pt").exists() for o in outs.values())]
    print(f"{len(sources)} slides listed, {len(sources) - len(todo)} already done, {len(todo)} to do", flush=True)
    model, tf = build_extractor(args.device, args.encoder)
    pool = ThreadPoolExecutor(args.workers)
    tmp = Path(tempfile.mkdtemp(prefix="iris_slides_"))
    downloads = ThreadPoolExecutor(max(1, args.prefetch))
    futures = {}
    start = time.time()

    def ahead(i):
        """Start downloading slides i .. i + prefetch in the background."""
        for j in range(i, min(i + max(1, args.prefetch), len(todo))):
            if j not in futures:
                futures[j] = downloads.submit(fetch, todo[j], tmp)

    for n, src in enumerate(todo):
        if args.hours and time.time() - start > args.hours * 3600:
            print(f"time limit of {args.hours} h reached: stopping, {len(todo) - n} slides left", flush=True)
            break
        name = name_of(src)
        ahead(n)
        t0 = time.time()
        try:
            path, downloaded = futures.pop(n).result()
        except Exception as e:                 # one bad download must not stop the whole run
            print(f"[{n + 1}/{len(todo)}] {name}: FAILED to download ({e})", flush=True)
            continue
        t_dl = time.time() - t0
        slide = None
        try:
            slide = open_slide(path)
            tiler = MicronTiler(slide)
            coords = tiler.coords()
            if len(coords) == 0:
                print(f"[{n + 1}/{len(todo)}] {name}: no tissue tiles, skipped", flush=True)
                continue
            for st, o in outs.items():
                bag = {"mpp": tiler.mpp0, "level": tiler.level, "read_px": tiler.read_px}
                if st == "macenko":
                    he, max_c, bag["stain_reference_colours"] = stain.fit_slide(slide, coords, None, reader=tiler.read)
                    bag["stain_colours"] = torch.from_numpy(he.astype(np.float32))
                    bag["stain_strengths"] = torch.from_numpy(max_c.astype(np.float32))
                    load = lambda xy: tf(stain.normalize(tiler.read(xy), he, max_c))
                else:
                    load = lambda xy: tf(tiler.read(xy))
                feats = []
                for i in range(0, len(coords), args.batch):
                    batch = torch.stack(read_batch(pool, load, coords[i: i + args.batch]))
                    with torch.no_grad():
                        feats.append(model(batch.to(args.device)).cpu().half())
                bag.update(features=torch.cat(feats), coords=torch.from_numpy(coords))
                save_bag(bag, o / f"{name}.pt")
            print(f"[{n + 1}/{len(todo)}] {name}: {len(coords)} tiles, {tiler.mpp0:.3f} um/px, read {tiler.read_px} px | "
                  f"waited {t_dl:.0f} s for the download, {time.time() - t0 - t_dl:.0f} s to process", flush=True)
        except Exception as e:                 # a damaged slide must not stop the whole run
            print(f"[{n + 1}/{len(todo)}] {name}: FAILED ({type(e).__name__}: {e})", flush=True)
        finally:
            if slide is not None:
                slide.close()
            if downloaded:
                path.unlink(missing_ok=True)
    pool.shutdown()
    downloads.shutdown(cancel_futures=True)
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
