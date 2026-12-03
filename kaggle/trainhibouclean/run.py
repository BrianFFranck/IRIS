"""Kaggle GPU run: the main 5-fold Hibou-B model at 20x, trained WITHOUT the label-mask conflicts.

The 219 Radboud slides whose reference grade and annotation-mask grade are 2+ grade groups apart
(kaggle/splits/label_mask_conflicts.csv, made by scripts/19_label_mask_conflicts.py) are left out
of training only. Validation keeps every slide with its original label. Everything else as
kaggle/trainhibou (same features, folds, seed, 30 epochs, plain cross-entropy); compared with it
slide for slide using scripts/12_compare_runs.py. The rule is in experiments.md.

Send from the laptop with:  .venv/bin/kaggle kernels push -p kaggle/trainhibouclean
Output: timing.json and runs/<date>_abmil/ (history, validation predictions, weights).
"""
import json
import os
import shutil
import subprocess
import sys
import time

REPO = "https://github.com/BrianFFranck/IRIS.git"
CODE = "/tmp/IRIS"
DATA = "/tmp/data"            # links to the features, not saved as output
OUT = "/kaggle/working"


def run(*cmd, env=None):
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)


def gather(name):
    """Link every .pt file from the attached notebooks' folders called `name` into DATA/name."""
    os.makedirs(f"{DATA}/{name}", exist_ok=True)
    n = 0
    for root, dirs, files in os.walk("/kaggle/input"):
        if os.path.basename(root) == name:
            for f in files:
                if f.endswith(".pt") and not os.path.exists(f"{DATA}/{name}/{f}"):
                    os.symlink(os.path.join(root, f), f"{DATA}/{name}/{f}")
                    n += 1
    print(f"{name}: {n} files", flush=True)
    if n < 9000:
        raise SystemExit(f"expected about 9,021 files in {name}, found {n}: are both feature notebooks attached?")
    return n


t0 = time.time()
run("git", "clone", "--depth", "1", REPO, CODE)
run(sys.executable, "-m", "pip", "install", "-q", CODE)
n = gather("features")
for f in ("splits.csv", "test_split.csv"):
    shutil.copy(f"{CODE}/kaggle/splits/{f}", f"{DATA}/{f}")

import torch  # noqa: E402
timing = {"encoder": "hibou", "loss": "ce", "excluded": "label_mask_conflicts.csv", "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
          "feature_files": n, "setup_s": round(time.time() - t0)}
env = dict(os.environ, IRIS_DATA_DIR=DATA, IRIS_TILE_LEVEL="0")
t = time.time()
run(sys.executable, f"{CODE}/scripts/04_train.py", "--model", "abmil", "--device", "cuda", "--no-log",
    "--exclude", f"{CODE}/kaggle/splits/label_mask_conflicts.csv", env=env)
timing["run_s"] = round(time.time() - t)
timing["total_s"] = round(time.time() - t0)
shutil.copytree(f"{DATA}/runs", f"{OUT}/runs", dirs_exist_ok=True)
json.dump(timing, open(f"{OUT}/timing.json", "w"), indent=1)
print(timing)
