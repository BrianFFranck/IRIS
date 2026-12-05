"""Kaggle training run: gated attention MIL on the development slides at ~20x, Hibou-B features (original colours),
training seed 2. One of the seed repeats for the colour conditions (rule in experiments.md, 2026-12-05):
same features, folds, model and settings as kaggle/trainhiboureseed; only the training seed (start weights,
slide order, dropout) changes, to see whether a difference between conditions is bigger than the
difference between two trainings of the same condition.

Download with
  kaggle kernels output imatlas/iris-train-hibou-seed2 -p runs_kaggle/trainhibou_s2
"""
import os
import shutil
import subprocess
import sys
import time

MODEL = "abmil"
EXTRA = ["--seed", "2"]   # everything else exactly as kaggle/trainhiboureseed

REPO = "https://github.com/BrianFFranck/IRIS.git"
CODE = "/tmp/IRIS"
DATA = "/tmp/data"            # not /kaggle/working, so 9 GB of links are not saved as output
OUT = "/kaggle/working"


def run(*cmd, env=None):
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)


t0 = time.time()
run("git", "clone", "--depth", "1", REPO, CODE)
run(sys.executable, "-m", "pip", "install", "-q", CODE)

# gather every feature file from the attached notebooks into one folder (as links)
os.makedirs(f"{DATA}/features", exist_ok=True)
n = 0
for root, dirs, files in os.walk("/kaggle/input"):
    if os.path.basename(root) == "features":
        for f in files:
            if f.endswith(".pt") and not os.path.exists(f"{DATA}/features/{f}"):
                os.symlink(os.path.join(root, f), f"{DATA}/features/{f}")
                n += 1
print(f"feature files found: {n}", flush=True)
if n < 9000:
    raise SystemExit(f"expected about 9,022 feature files, found {n}: is every featurise notebook attached and finished?")
for f in ("splits.csv", "test_split.csv"):
    shutil.copy(f"{CODE}/kaggle/splits/{f}", f"{DATA}/{f}")

env = dict(os.environ, IRIS_DATA_DIR=DATA, IRIS_TILE_LEVEL="0")
run(sys.executable, f"{CODE}/scripts/04_train.py", "--model", MODEL, "--device", "cuda", "--no-log", *EXTRA, env=env)

shutil.copytree(f"{DATA}/runs", f"{OUT}/runs", dirs_exist_ok=True)
print(f"done in {round((time.time() - t0) / 60)} min", flush=True)
