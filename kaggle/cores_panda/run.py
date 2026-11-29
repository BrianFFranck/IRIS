"""Kaggle CPU run: does leaving out small fragments hurt Iris on PANDA? (experiments.md, 2026-11-29)

All 9,021 development slides, each graded out-of-fold by the main Hibou-B model
(20261122-1942_abmil), from all its tiles and without its small fragments (groups of fewer than 20 touching tiles)
(scripts/17_interior_panda.py --keep cores). No GPU, no training.

Send from the laptop with:  .venv/bin/kaggle kernels push -p kaggle/cores_panda
Output: /kaggle/working/cores_panda/{all,cores}/fold<k>/val_preds.json
"""
import os
import subprocess
import sys

REPO = "https://github.com/BrianFFranck/IRIS.git"
CODE = "/tmp/IRIS"
FEATURES = "/tmp/features"
RUN = "20261122-1942_abmil"


def run(*cmd):
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


run("git", "clone", "--depth", "1", REPO, CODE)
run(sys.executable, "-m", "pip", "install", "-q", CODE)

# the feature files of both parts, gathered in one folder (links, no copy); the model run folder
os.makedirs(FEATURES, exist_ok=True)
run_dir = None
for root, dirs, files in os.walk("/kaggle/input"):
    if os.path.basename(root) == "features":
        for f in files:
            if f.endswith(".pt") and not os.path.exists(f"{FEATURES}/{f}"):
                os.symlink(os.path.join(root, f), f"{FEATURES}/{f}")
    if os.path.basename(root) == RUN:
        run_dir = root
n = len(os.listdir(FEATURES))
print(f"feature files: {n}; model run: {run_dir}", flush=True)
if n < 9000 or run_dir is None:
    raise SystemExit("expected about 9,021 feature files and the model run folder")

run(sys.executable, f"{CODE}/scripts/17_interior_panda.py", FEATURES, run_dir,
    "--splits", f"{CODE}/kaggle/splits/splits.csv", "--out", "/kaggle/working/cores_panda", "--keep", "cores")
