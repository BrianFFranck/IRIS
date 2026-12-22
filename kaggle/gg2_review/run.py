"""Kaggle CPU run: images and numbers for the Radboud GG2 slides that stain normalisation loses.

The seed repeats (experiments.md, 2026-12-06) showed that Macenko normalisation catches about 63
fewer of the 574 Radboud GG2 slides. This run collects what is needed to look at WHY:

  numbers  all 574 slides: the out-of-fold answer of the 3 original and the 3 Macenko models, how
           strongly the slide is stained, how much its colours were changed, tiles, and the share
           of pattern 3 / 4 / 5 in the label mask
  images   48 slides, in random order under neutral names (S01, S02, ...), so they can be read blind:
             lost    caught by all 3 original models, missed by all 3 Macenko models (all 24)
             gained  the reverse (all 6)
             kept    caught by all 6 models (18 drawn at random, seed 42)

Development slides only (splits.csv): no test slide or mask is opened. No GPU, nothing is trained.
Send from the laptop with:  .venv/bin/kaggle kernels push -p kaggle/gg2_review
Output: gg2_review/blind/ (tissue images), gg2_review/key/ (attention, tiles, key.csv), all_gg2.csv
"""
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

LOCAL = "GG2_LOCAL" in os.environ                 # dry run on the laptop, on the slides it has
INPUT = Path(os.environ.get("GG2_LOCAL", "/kaggle/input"))
CODE = Path(os.environ.get("GG2_CODE", "/tmp/IRIS"))
OUT = Path(os.environ.get("GG2_OUT", "/kaggle/working")) / "gg2_review"
if not LOCAL:
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/BrianFFranck/IRIS.git", str(CODE)], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", str(CODE)], check=True)
os.environ["IRIS_TILE_LEVEL"] = "0"

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import numpy as np  # noqa: E402
import openslide  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from scipy.stats import rankdata, spearmanr  # noqa: E402

from iris.config import TileConfig, TrainConfig  # noqa: E402
from iris.data import stain  # noqa: E402
from iris.models import MODELS  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
RUNS = {"original": ["20261122-1942_abmil", "20261129-0105_abmil", "20261205-2220_abmil"],
        "macenko": ["20261125-1648_abmil", "20261206-0033_abmil", "20261206-0548_abmil"]}
N_KEPT, SEED, TOP = 18, 42, 4

spec = importlib.util.spec_from_file_location("compare_runs", CODE / "scripts" / "12_compare_runs.py")
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)

# ---- find the inputs
feats, run_dirs, panda = {"original": {}, "macenko": {}}, {}, None
for root, dirs, files in os.walk(INPUT, followlinks=LOCAL):
    if "train.csv" in files and "train_images" in dirs:
        panda = Path(root)
    dirs[:] = [d for d in dirs if d not in ("train_images", "train_label_masks", "test_images", "coords")]
    if os.path.basename(root) == "features":
        which = "macenko" if "hiboustain" in root else "original"
        feats[which].update({f[:-3]: Path(root) / f for f in files if f.endswith(".pt")})
    if os.path.basename(root) in RUNS["original"] + RUNS["macenko"]:
        run_dirs[os.path.basename(root)] = Path(root)
print({k: len(v) for k, v in feats.items()}, "runs", len(run_dirs), "PANDA", panda, flush=True)
if len(run_dirs) != 6 or panda is None or (not LOCAL and min(map(len, feats.values())) < 9000):
    raise SystemExit("an input is missing: 2 x 9,021 feature files, 6 runs and PANDA are needed")

# ---- the 574 slides and the three groups
splits = CODE / "kaggle" / "splits" / "splits.csv"
folds = pd.read_csv(splits).set_index("image_id").fold
d = compare.load_run(run_dirs[RUNS["original"][0]], splits)[["centre", "y"]]
for cond, names in RUNS.items():
    for i, r in enumerate(names):
        d[f"{cond}_{i}"] = compare.load_run(run_dirs[r], splits).pred.loc[d.index]
d = d[(d.centre == "radboud") & (d.y == 2)].drop(columns="centre")
d["fold"] = folds.loc[d.index]
hits = {c: (d[[f"{c}_{i}" for i in range(3)]] == 2).sum(axis=1) for c in RUNS}
d["group"] = "mixed"
d.loc[(hits["original"] == 3) & (hits["macenko"] == 0), "group"] = "lost"
d.loc[(hits["original"] == 0) & (hits["macenko"] == 3), "group"] = "gained"
d.loc[(hits["original"] == 3) & (hits["macenko"] == 3), "group"] = "kept"
d.loc[(hits["original"] == 0) & (hits["macenko"] == 0), "group"] = "never"
print(d.group.value_counts().to_dict(), flush=True)
assert len(d) == 574 and (d.group == "lost").sum() == 24 and (d.group == "gained").sum() == 6

rng = np.random.default_rng(SEED)
chosen = list(d.index[d.group == "lost"]) + list(d.index[d.group == "gained"]) + \
    list(rng.choice(np.array(sorted(d.index[d.group == "kept"])), N_KEPT, replace=False))
chosen = [chosen[i] for i in rng.permutation(len(chosen))]
sid = {image_id: f"S{n:02d}" for n, image_id in enumerate(chosen, 1)}
if LOCAL:
    have = [i for i in d.index if i in feats["original"] and i in feats["macenko"]]
    chosen = [i for i in chosen if i in have][:3]
    d = d.loc[chosen + [i for i in have if i not in chosen][:9]]

# ---- numbers for every slide
cfg, tcfg = TrainConfig(), TileConfig()
models = {}
for cond, names in RUNS.items():
    for s, r in enumerate(names):
        for k in range(5):
            m = MODELS["abmil"](feat_dim=768, hidden_dim=cfg.hidden_dim, n_classes=6, dropout=cfg.dropout)
            m.load_state_dict(torch.load(run_dirs[r] / f"fold{k}" / "best.pt", map_location="cpu"))
            models[cond, s, k] = m.eval()

attention, colours, rows, differ = {}, {}, [], dict.fromkeys(RUNS, 0)
for n, (image_id, r) in enumerate(d.iterrows()):
    row = {"image_id": image_id}
    for cond in RUNS:
        bag = torch.load(feats[cond][image_id], weights_only=True)
        x, coords = bag["features"].float(), bag["coords"].numpy()
        probs, att = [], []
        with torch.no_grad():
            for s in range(3):
                o = models[cond, s, r.fold](x)
                probs.append(o["logits"].softmax(-1)[0].numpy())
                att.append(o["attention"].numpy())
                differ[cond] += int(probs[-1].argmax() != r[f"{cond}_{s}"])
        attention[image_id, cond] = np.mean(att, axis=0)
        p = np.mean(probs, axis=0)
        row.update({f"{cond}_p{g}": round(float(p[g]), 4) for g in range(6)})
    a, b = attention[image_id, "original"], attention[image_id, "macenko"]
    row.update(tiles=len(a), attention_spearman=float(spearmanr(a, b)[0]))
    slide = openslide.OpenSlide(str(panda / "train_images" / f"{image_id}.tiff"))
    he, max_c, fallback = stain.fit_slide(slide, coords, tcfg)
    colours[image_id] = (he, max_c)
    row.update(haematoxylin=float(max_c[0]), eosin=float(max_c[1]), reference_colours=bool(fallback))
    slide.close()
    mask = panda / "train_label_masks" / f"{image_id}_mask.tiff"
    if mask.exists():
        m = openslide.OpenSlide(str(mask))
        lv = m.level_count - 1
        px = np.array(m.read_region((0, 0), lv, m.level_dimensions[lv]))[..., 0]
        m.close()
        cancer = np.isin(px, (3, 4, 5)).sum()
        row.update(cancer_of_tissue=float(cancer / max((px > 0).sum(), 1)),
                   **{f"pattern{p}_of_cancer": float((px == p).sum() / max(cancer, 1)) for p in (3, 4, 5)})
    rows.append(row)
    if n % 100 == 0:
        print(n, flush=True)
print(f"answers that differ from the saved ones: {differ} of {3 * len(d)} each", flush=True)
OUT.mkdir(parents=True, exist_ok=True)
d.join(pd.DataFrame(rows).set_index("image_id")).assign(review_id=lambda t: t.index.map(sid)).to_csv(OUT / "all_gg2.csv")

# ---- images of the chosen slides
blind, key = OUT / "blind", OUT / "key"
blind.mkdir(exist_ok=True)
key.mkdir(exist_ok=True)


def region(slide, x0, y0, x1, y1, shrink):
    """Level-0 rectangle as RGB, `shrink` times smaller, read in strips to save memory."""
    level = slide.get_best_level_for_downsample(shrink + 0.01)
    f = slide.level_downsamples[level]
    w = int((x1 - x0) / f)
    parts = []
    for y in range(y0, y1, 4096):
        h = int((min(y + 4096, y1) - y) / f)
        im = slide.read_region((x0, y), level, (w, max(h, 1))).convert("RGB")
        parts.append(np.asarray(im.resize((round(w * f / shrink), max(round(h * f / shrink), 1)), Image.Resampling.BOX)))
    return np.concatenate(parts)


def heat(grey, coords, att, x0, y0, shrink):
    """Attention rank per tile (0 lowest, 1 highest), painted on the grey tissue."""
    rank = rankdata(att) / len(att)
    cmap = matplotlib.colormaps["YlOrRd"]
    img = np.repeat(grey[..., None], 3, axis=2).astype(float)
    side = int(np.ceil(256 / shrink))
    for (x, y), v in zip(coords, rank):
        i, j = int((y - y0) / shrink), int((x - x0) / shrink)
        img[i:i + side, j:j + side] = 0.45 * img[i:i + side, j:j + side] + 0.55 * 255 * np.array(cmap(v)[:3])
    return Image.fromarray(img.astype(np.uint8))


for image_id in chosen:
    s = sid[image_id]
    slide = openslide.OpenSlide(str(panda / "train_images" / f"{image_id}.tiff"))
    coords = torch.load(feats["original"][image_id], weights_only=True)["coords"].numpy()
    he, max_c = colours[image_id]
    W, H = slide.dimensions
    x0, y0 = np.maximum(coords.min(0) - 256, 0).astype(int).tolist()
    x1, y1 = np.minimum(coords.max(0) + 512, [W, H]).astype(int).tolist()
    full = max(2, max(x1 - x0, y1 - y0) / 12000)         # about 10x, never above 12,000 px a side
    Image.fromarray(region(slide, x0, y0, x1, y1, full)).save(blind / f"{s}.jpg", quality=85)
    small = max(x1 - x0, y1 - y0) / 1400
    view = region(slide, x0, y0, x1, y1, small)
    Image.fromarray(view).save(blind / f"{s}_small.jpg", quality=88)
    Image.fromarray(stain.normalize(view, he, max_c)).save(key / f"{s}_macenko.jpg", quality=88)
    grey = np.asarray(Image.fromarray(view).convert("L"))
    for cond in RUNS:
        att = attention[image_id, cond]
        heat(grey, coords, att, x0, y0, small).save(key / f"{s}_attention_{cond}.jpg", quality=88)
        strip = Image.new("RGB", (TOP * 522 - 10, 512), "white")
        for t, i in enumerate(np.argsort(-att)[:TOP]):    # the 4 tiles looked at most, with their surroundings
            x, y = (coords[i] - 128).tolist()
            tile = np.asarray(slide.read_region((x, y), 0, (512, 512)).convert("RGB"))
            if cond == "macenko":
                tile = stain.normalize(tile, he, max_c)
            tile = Image.fromarray(tile)
            ImageDraw.Draw(tile).rectangle((128, 128, 384, 384), outline=(20, 20, 20), width=2)
            strip.paste(tile, (t * 522, 0))
        strip.save(key / f"{s}_tiles_{cond}.jpg", quality=88)
    slide.close()
    print(s, d.at[image_id, "group"], flush=True)
print("images", len(chosen), "total MB", round(sum(f.stat().st_size for f in OUT.rglob("*.*")) / 1e6), flush=True)
