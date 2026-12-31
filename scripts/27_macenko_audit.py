"""Read-only Macenko stain audit: check for arctan2 +-pi wraparound and record fallback rates.

iris/data/stain.py:fit() takes linear percentiles on arctan2 angles in [-pi, pi]. If a slide's
angles straddle +-pi, the two stain vectors collapse toward the middle of the H&E wedge (angle
near 0 deg, strengths blow up) while still passing MIN_COS = 0.95. This script checks real slides
without changing stain.py:
  - --par-bags DIR: count stain_reference_colours across saved PAR Macenko .pt bags
  - --panda-bags DIR [DIR ...]: audit PANDA development slides (20x coords from saved bags)
  - --par-urls URL [URL ...]: stream and audit specific PAR slides (e.g. the 4 non-fallback ones)

Usage:
  python scripts/27_macenko_audit.py --par-bags data/external/par --out runs/par339/macenko_fallback.json
  python scripts/27_macenko_audit.py --panda-bags data/hibou20x_dl/features --workers 8 --out runs/macenko_audit/panda.csv
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import torch

from iris.config import PATHS, TileConfig
from iris.data import stain
from iris.data.tiling import MicronTiler, open_slide, read_tile
from iris.data.tissue import ink_mask

# Use this script's own repo root (not iris.config.ROOT, which points to site-packages after non-editable pip install).
REPO = Path(__file__).resolve().parents[1]


def inspect_pixels(px: np.ndarray) -> dict:
    """Measure Macenko angle span, margin to +-pi, H-E separation, cosines, fallback and strengths."""
    od = stain.optical_density(px)
    od = od[(od > stain.BETA).all(axis=1)]
    if len(od) < 100:
        return {"status": "too_little_tissue"}
    _, vecs = np.linalg.eigh(np.cov(od.T))
    plane = vecs[:, 1:3]
    proj = od @ plane
    angle = np.arctan2(proj[:, 1], proj[:, 0])
    lo_a, hi_a = float(angle.min()), float(angle.max())
    span = hi_a - lo_a
    center = 0.5 * (lo_a + hi_a)
    margin_to_pi = float(np.pi - max(abs(lo_a), abs(hi_a)))

    he, fit_max_c = stain.fit(px[:, None, :])
    cos_h = stain._cos(he[:, 0], stain.HE_REF[:, 0])
    cos_e = stain._cos(he[:, 1], stain.HE_REF[:, 1])
    cos_he = stain._cos(he[:, 0], he[:, 1])
    deg_he = float(np.degrees(np.arccos(np.clip(cos_he, -1.0, 1.0))))
    fallback = bool(min(cos_h, cos_e) < stain.MIN_COS)
    if fallback:
        conc = np.linalg.lstsq(stain.HE_REF, od.T, rcond=None)[0]
        app_max_c = np.percentile(conc, 99, axis=1)
    else:
        app_max_c = fit_max_c
    return {
        "status": "ok",
        "angle_span": span,
        "angle_center": center,
        "margin_to_pi": margin_to_pi,
        "deg_he": deg_he,
        "cos_h": cos_h,
        "cos_e": cos_e,
        "fallback": fallback,
        "fit_max_h": float(fit_max_c[0]),
        "fit_max_e": float(fit_max_c[1]),
        "applied_max_h": float(app_max_c[0]),
        "applied_max_e": float(app_max_c[1]),
    }


def _audit_panda_one(args):
    image_id, centre, grade, bag_path, img_path = args
    coords = torch.load(bag_path, weights_only=True)["coords"].numpy()
    if len(coords) == 0:
        return {"image_id": image_id, "centre": centre, "grade": grade, "status": "no_tiles"}
    cfg = TileConfig(level=0)
    slide = open_slide(Path(img_path))
    try:
        pick = coords[np.linspace(0, len(coords) - 1, min(16, len(coords))).astype(int)]
        px = np.concatenate([t[~ink_mask(t)] for t in (read_tile(slide, xy, cfg) for xy in pick)])
        info = inspect_pixels(px)
        return {"image_id": image_id, "centre": centre, "grade": grade, **info}
    except Exception as e:
        return {"image_id": image_id, "centre": centre, "grade": grade, "status": f"err:{type(e).__name__}:{e}"}
    finally:
        slide.close()


def audit_par_bags(par_dir: Path, out_path: Path | None):
    by_id = {}
    for b in sorted(par_dir.rglob("macenko/*.pt")):
        by_id.setdefault(b.stem, []).append(b)
    fallback_ids, fitted_ids = [], []
    for sid, paths in sorted(by_id.items()):
        vals = [bool(torch.load(p, weights_only=True).get("stain_reference_colours")) for p in paths]
        assert len(set(vals)) == 1, f"inconsistent fallback flag for {sid}: {vals}"
        (fallback_ids if vals[0] else fitted_ids).append(sid)
    res = {
        "slides": len(by_id),
        "fallback": len(fallback_ids),
        "fallback_share": len(fallback_ids) / len(by_id) if by_id else 0.0,
        "fitted": len(fitted_ids),
        "fitted_slides": fitted_ids,
    }
    print(f"PAR unique slides: {res['slides']} | fallback: {res['fallback']} ({res['fallback_share']:.1%}) | "
          f"fitted: {res['fitted']} ({res['fitted_slides']})", flush=True)
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=1) + "\n")
    return res


def audit_panda_bags(bag_dirs: list[Path], splits_path: Path, workers: int, out_path: Path | None, min_slides: int = 0):
    bag_map = {}
    for d in bag_dirs:
        for p in d.glob("*.pt"):
            bag_map.setdefault(p.stem, p)
    df = pd.read_csv(splits_path)
    items = [
        (r.image_id, r.data_provider, int(r.isup_grade), str(bag_map[r.image_id]), str(PATHS.images / f"{r.image_id}.tiff"))
        for r in df.itertuples()
        if r.image_id in bag_map and (PATHS.images / f"{r.image_id}.tiff").exists()
    ]
    if len(items) < min_slides:
        raise SystemExit(f"STOP: found {len(items)} PANDA slides, expected at least {min_slides}")
    print(f"Auditing {len(items)} PANDA 20x development slides ({workers} workers)...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_audit_panda_one, items, chunksize=16))
    res = pd.DataFrame(rows)
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        res.to_csv(out_path, index=False)
        print(f"Saved {out_path}", flush=True)
    ok = res[res.status == "ok"].copy()
    if len(ok):
        fb_mask = ok.fallback.astype(bool)
        wrap = ok[(ok.angle_span > np.pi) | (ok.deg_he < 5.0) | (ok.applied_max_h > 10.0) | (ok.applied_max_e > 10.0)]
        wrap_fb = wrap.fallback.astype(bool)
        fb = ok[fb_mask]
        e_only = int(((fb.cos_e < stain.MIN_COS) & (fb.cos_h >= stain.MIN_COS)).sum())
        h_only = int(((fb.cos_h < stain.MIN_COS) & (fb.cos_e >= stain.MIN_COS)).sum())
        both_bad = int(((fb.cos_h < stain.MIN_COS) & (fb.cos_e < stain.MIN_COS)).sum())
        non_fb = ok[~fb_mask]
        print(f"Checked: {len(res)} (ok={len(ok)}, non-ok={len(res) - len(ok)})")
        print(f"Fallback: {len(fb)} ({len(fb) / len(ok):.1%}) — eosin only: {e_only}, haematoxylin only: {h_only}, both: {both_bad}")
        if len(non_fb):
            print(f"Non-fallback deg_he min={non_fb.deg_he.min():.2f}, median={non_fb.deg_he.median():.2f} | "
                  f"applied_max_h max={ok.applied_max_h.max():.2f}, applied_max_e max={ok.applied_max_e.max():.2f} | "
                  f"min margin_to_pi={ok.margin_to_pi.min():.3f} rad")
        print(f"Wraparound/degenerate hits: {len(wrap)} (silent non-fallback: {int((~wrap_fb).sum())})")
    else:
        print(f"Checked: {len(res)} (ok=0, non-ok={len(res)})")
    return res


def audit_par_urls(urls: list[str], out_path: Path | None):
    spec = importlib.util.spec_from_file_location("external_features", REPO / "scripts" / "13_external_features.py")
    ext = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ext)
    rows = []
    with tempfile.TemporaryDirectory(prefix="iris_par_audit_") as td:
        tmp = Path(td)
        for url in urls:
            name = ext.slide_name(ext.file_name(url))
            path, downloaded = ext.fetch(url, tmp)
            slide = None
            try:
                slide = open_slide(path)
                tiler = MicronTiler(slide)
                coords = tiler.coords()
                pick = coords[np.linspace(0, len(coords) - 1, min(16, len(coords))).astype(int)]
                px = np.concatenate([t[~ink_mask(t)] for t in (tiler.read(xy) for xy in pick)])
                info = inspect_pixels(px)
                rows.append({"slide": name, "tiles": len(coords), **info})
            finally:
                if slide is not None:
                    slide.close()
                if downloaded:
                    path.unlink(missing_ok=True)
    res = pd.DataFrame(rows)
    print(res.to_string(index=False))
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        res.to_csv(out_path, index=False)
        print(f"Saved {out_path}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--par-bags", type=Path, help="folder containing PAR macenko/*.pt bags")
    ap.add_argument("--panda-bags", type=Path, nargs="+", help="folders with PANDA 20x .pt bags (coords)")
    ap.add_argument("--splits", type=Path, default=REPO / "kaggle" / "splits" / "splits.csv")
    ap.add_argument("--par-urls", nargs="+", help="PAR slide URLs to download, audit and delete")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--min-slides", type=int, default=0, help="abort if fewer than this many PANDA slides are found")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.par_bags:
        audit_par_bags(args.par_bags, args.out)
    elif args.panda_bags:
        audit_panda_bags(args.panda_bags, args.splits, args.workers, args.out, args.min_slides)
    elif args.par_urls:
        audit_par_urls(args.par_urls, args.out)
    else:
        raise SystemExit("Pass one of --par-bags, --panda-bags, or --par-urls")


if __name__ == "__main__":
    main()
