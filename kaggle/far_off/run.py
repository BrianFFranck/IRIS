"""Kaggle CPU run: which PANDA slides does Iris grade far off, and why? (experiments.md, 2026-12-01)

scripts/18_far_off_slides.py on ALL development slides: the laptop had features for only 2,997
slides and masks for only 54 of the 167 far-off Radboud slides. Here: confidence of the
out-of-fold model on all 9,021 slides, and the mask grade of every Radboud development slide
with a mask (also the list a training filter would use). Main Hibou-B model (20261122-1942_abmil).
Development slides only (splits.csv): the masks of test slides are never opened. No GPU.

Send from the laptop with:  .venv/bin/kaggle kernels push -p kaggle/far_off
Output: /kaggle/working/far_off/main.json, main.slides.csv, main.masks.csv
"""
import os
import shutil
import subprocess
import sys

REPO = "https://github.com/BrianFFranck/IRIS.git"
CODE = "/tmp/IRIS"
DATA = "/tmp/data"
FEATURES = "/tmp/features"
RUN = "20261122-1942_abmil"
SKIP = ("train_images", "train_label_masks")


def run(*cmd, env=None):
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)


run("git", "clone", "--depth", "1", REPO, CODE)
run(sys.executable, "-m", "pip", "install", "-q", CODE)

os.makedirs(FEATURES, exist_ok=True)
os.makedirs(DATA, exist_ok=True)
run_dir = panda = None
for root, dirs, files in os.walk("/kaggle/input"):
    if "train.csv" in files and "train_label_masks" in dirs:
        panda = root
    dirs[:] = [d for d in dirs if d not in SKIP]           # 10,000s of slide files: not needed in the walk
    if os.path.basename(root) == "features":
        for f in files:
            if f.endswith(".pt") and not os.path.exists(f"{FEATURES}/{f}"):
                os.symlink(os.path.join(root, f), f"{FEATURES}/{f}")
    if os.path.basename(root) == RUN:
        run_dir = root
n = len(os.listdir(FEATURES))
print(f"feature files: {n}; model run: {run_dir}; PANDA: {panda}", flush=True)
if n < 9000 or run_dir is None or panda is None:
    raise SystemExit("expected about 9,021 feature files, the model run folder and the PANDA competition data")
for f in ("splits.csv", "test_split.csv"):
    shutil.copy(f"{CODE}/kaggle/splits/{f}", f"{DATA}/{f}")

env = dict(os.environ, IRIS_PANDA_DIR=panda, IRIS_DATA_DIR=DATA, IRIS_TILE_LEVEL="0")
run(sys.executable, f"{CODE}/scripts/18_far_off_slides.py", run_dir, "--features", FEATURES,
    "--out", "/kaggle/working/far_off/main.json", env=env)
