# Iris

**An AI that grades prostate biopsies and shows where it looked.**

Iris predicts the ISUP Grade Group of a prostate biopsy from its whole-slide image (WSI) and produces an attention heatmap of the tissue regions that drove the prediction. The research looks at two linked problems. The first is the boundary between **Grade Group 1 (Gleason 3+3)** and **Grade Group 2 (Gleason 3+4)**, where pathologists often disagree and the grade can decide between active surveillance and treatment. The second is **working across hospitals**, including what colour normalisation gains and costs for each grade group.

> **Status: early R&D.** All results so far are on development slides, plus one external dataset (PAR), where Iris **fails** its pre-specified criterion. They are logged in [experiments.md](experiments.md) and [docs/results/colour_conditions.md](docs/results/colour_conditions.md). The PANDA test set (15% of the slides) stays locked until [docs/test_protocol.md](docs/test_protocol.md) is frozen.
> Iris is a research prototype. It is **not a medical device** and must not be used for clinical decisions.

---

## How it works

A WSI can be ~100,000 × 100,000 pixels with a single slide-level label, so Iris works in four stages:

```
slide.tiff / .svs / .ome.tiff
   │ 1. tissue mask (pen-ink filter + capped Otsu on saturation) → 256×256 tiles at ~20× (~0.5 µm/px)
   ▼
tiles (fragments of fewer than 20 touching tiles are left out when grading)
   │ 2. frozen pathology encoder (Hibou-B, ViT-B/14, Apache 2.0) → 768-d vector per tile
   ▼
feature bag (N tiles × 768, float16)
   │ 3. gated attention MIL (Ilse et al. 2018; single-branch CLAM) → ISUP 0–5
   ▼
ISUP grade + attention weights
   │ 4. attention rank map painted back onto the slide
   ▼
heatmap a pathologist can inspect
```

## Development results so far

The PANDA results are 5-fold out-of-fold: every slide is graded by a model that did not train on it. The number of slides differs between experiments and is given each time. The 1,593 test slides are not used anywhere here.

| Model | Slides | QWK (5 folds) | GG2 caught |
| --- | --- | --- | --- |
| Mean/max pooling, ResNet-50, 5× | 998 | 0.61 ± 0.05 | 1 / 125 |
| Gated attention MIL, ResNet-50, 5× | 998 | 0.69 ± 0.03 | 19 / 125 |
| Gated attention MIL, ResNet-50, 5× | 9,021 | 0.76 ± 0.01 | 386 / 1,141 |
| Gated attention MIL, ResNet-50, 20× | 9,021 | 0.80 ± 0.01 | 435 / 1,141 |
| **Gated attention MIL, Hibou-B, 20× (current model)** | 9,021 | **0.88 ± 0.01** | **637 / 1,141** |

Compare rows with the same number of slides: attention against pooling on 998, zoom and encoder on 9,021. Each row is one training seed; two more seeds of the current model caught 621 and 645 GG2 slides.

**Colour normalisation helps on a new centre, but costs grades that QWK hides** (3 training seeds per condition, means):

| Colours | QWK drop on the other centre: Radboud | Karolinska | Radboud GG2 caught (of 574) | Radboud QWK |
| --- | --- | --- | --- | --- |
| Original | −0.209 | −0.820 | 370 | 0.851 |
| Macenko normalisation | −0.099 | −0.275 | **306** | 0.843 |
| Stain augmentation | −0.174 | −0.703 | 358 | 0.850 |
| Normalisation + augmentation | −0.097 | −0.253 | 335 | 0.843 |

- The first two columns use models trained on one centre and tested on the other. By the rules written before the seed repeats, the smaller drop is a real gain for Macenko and for normalisation + augmentation in both centres, and for augmentation alone only on Karolinska.
- The last two columns use models trained on both centres. Macenko loses about 11 percentage points of Radboud GG2, some graded too low and some too high, and also Radboud GG5 (644 → 613 of 827). Both losses met the rule. Over both centres together, QWK only moves from 0.885 to 0.880.
- Normalisation + augmentation did not meet its rule for repairing the GG2 loss.

**Attention against Gleason masks.** On 526 Radboud GG2 slides at 20×, almost all attention is on cancer, with a moderate preference for pattern 4 tiles (median enrichment 1.84 for Hibou-B, 1.63 for ResNet-50). It is about the same on slides called GG2 rightly and wrongly. This supports the idea that the limit is how tiles are judged more than where the model looks, but does not prove it.

**External slides (PAR, 339 biopsies from another country): fails.** The pre-specified criterion was QWK of at least 0.81 against both pathologists (their agreement with each other) and fewer than 10% of benign slides called ISUP 3 or higher.
- All tiles: QWK 0.42 against each pathologist, and 113 of 162 benign slides (70%) called ISUP 3 or higher.
- Without small tissue fragments: 0.67 and 0.65, and 32 of 162 (20%). **This still fails both parts.** On PANDA this rule passed its no-harm check (QWK change at most 0.002). It was chosen after seeing PAR, so it still has to be confirmed on other data.

## Project layout

```
iris/
  config.py            paths and settings (IRIS_PANDA_DIR, IRIS_DATA_DIR, IRIS_TILE_LEVEL)
  data/
    tissue.py          HSV pen-ink filter + capped Otsu tissue mask
    tiling.py          PANDA grid tiling, MicronTiler (external WSIs), OmeTiffSlide, frozen fragment rule
    stain.py           Macenko stain normalisation + Ruifrok–Johnston HED jitter
    splits.py          centre- and grade-stratified test split & 5-fold CV
    dataset.py         PyTorch feature-bag Dataset (optional feature rescaling / stain-augmented bags)
    patterns.py        tile-level Gleason pattern labels from Radboud masks
  features.py          frozen encoders (resnet50, hibou-b, midnight)
  models/
    pooling.py         mean/max pooling baseline
    abmil.py           gated attention MIL
  train.py             fold training loop (CE, optional class weights, boundary penalty, EMD)
  metrics.py           QWK, confusion matrix, GG1 vs GG2 counts
  heatmap.py           attention rank heatmap overlay
  locked.py            SHA-256 lock and guard checks for the held-out test set
  runlog.py            append finished runs to experiments.md
scripts/               01–26: download, tiling, features, training, cross-centre, leakage,
                       attention, external slides (PAR), colour study, locked test set & drift check
docs/
  methods.md           working Methods draft
  test_protocol.md     locked test set evaluation protocol (draft)
  literature.md        literature notes
  external_datasets.md survey of external datasets, PAR and PBGG setup (PBGG not run yet)
  results/             3-seed colour study tables and figures
kaggle/                Kaggle GPU/CPU runner scripts and frozen split CSVs
tests/                 tests on synthetic data (one needs local training runs and is skipped without them)
experiments.md         experiment log, with the decision rules written before each run
```

## Setup

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/). OpenSlide is installed via `openslide-bin`, so no system package is needed.

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate          # fish: source .venv/bin/activate.fish

# CPU-only PyTorch (drop the index flags on an NVIDIA GPU machine)
uv pip install --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple \
    --index-strategy unsafe-best-match -e ".[dev,pathology]"

pytest tests/
```

## Running locally

You need:
- a Kaggle account that has accepted the [PANDA competition rules](https://www.kaggle.com/c/prostate-cancer-grade-assessment/rules), and an API token in `~/.kaggle/kaggle.json`;
- for Hibou-B, a Hugging Face account that has accepted [its terms](https://huggingface.co/histai/hibou-b), and a token in the `HF_TOKEN` environment variable. `--encoder resnet50` needs neither.

```bash
export IRIS_TILE_LEVEL=0           # 20× tiles, for every step (the default is 5×). fish: set -x IRIS_TILE_LEVEL 0
python scripts/01_download_subset.py --n 300
python scripts/02_tile_slides.py
python scripts/03_extract_features.py --encoder hibou-b
python scripts/04_train.py --model abmil
```

- Step 3 uses an NVIDIA GPU if PyTorch finds one. On a CPU, 300 slides at 20× take many hours; leave out `IRIS_TILE_LEVEL` for a quick try at 5×.
- Steps 2 and 3 **skip slides that already have a file** in `data/coords` and `data/features`. When you change the zoom or the encoder, start with these two folders empty, or old and new files get mixed.
- Step 4 adds a row to `experiments.md` on your computer. Nothing is committed or pushed.

The full runs on all development slides use the scripts under `kaggle/`.

## Data

Developed on the public [PANDA challenge](https://www.kaggle.com/c/prostate-cancer-grade-assessment) dataset (10,616 prostate biopsy WSIs from Radboud UMC and Karolinska Institutet; [Bulten et al. 2022, *Nature Medicine*](https://www.nature.com/articles/s41591-021-01620-2)) and tested on external slides from [PAR](https://www.nature.com/articles/s41597-026-07798-9) (BioImage Archive S-BIAD2323, CC BY 4.0). No slides are included in this repository. PANDA must be downloaded under the competition's terms, which restrict it to non-commercial use.

## License

Copyright © 2026 Brian Franck. All rights reserved. The source is visible for reference and review. See [LICENSE](LICENSE).

## Author

**Brian Franck**, BSc Computational Biomedicine & AI, Universidade Lusófona, Lisbon. GitHub: [@BrianFFranck](https://github.com/BrianFFranck)
