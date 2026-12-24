"""Kaggle GPU run: experiment C at 20x with Hibou-B features and BOTH stain normalisation and augmentation.

Seed repeat: training seed 1 (--seed 1); everything else as kaggle/crosscentre_both.

Every slide is stain-normalised (Macenko, features from kaggle/hiboustain1/2). Training slides
are read either normalised or normalised and then randomly recoloured (50/50, from
kaggle/hibouboth1/2, see iris/data/stain.py); validation and test slides are always only
normalised. Fourth of the four colour conditions (kaggle/crosscentre_hibou, crosscentre_stain,
crosscentre_aug). The rule is in experiments.md.

Send from the laptop with:  .venv/bin/kaggle kernels push -p kaggle/crosscentre_both_s1
Output: timing.json and runs/<date>_crosscentre_aug/ (results.json, predictions, models; the
folder name comes from 08_cross_centre.py --aug-features).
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
        raise SystemExit(f"expected about 9,021 files in {name}, found {n}: are all four notebooks attached and finished?")
    return n


t0 = time.time()
run("git", "clone", "--depth", "1", REPO, CODE)
run(sys.executable, "-m", "pip", "install", "-q", CODE)
n = gather("features")
n_aug = gather("features_aug")
for f in ("splits.csv", "test_split.csv"):
    shutil.copy(f"{CODE}/kaggle/splits/{f}", f"{DATA}/{f}")

import torch  # noqa: E402
timing = {"encoder": "hibou", "seed": 1, "stain": "macenko + augmentation", "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
          "feature_files": n, "augmented_files": n_aug, "setup_s": round(time.time() - t0)}
env = dict(os.environ, IRIS_DATA_DIR=DATA, IRIS_TILE_LEVEL="0")
t = time.time()
run(sys.executable, f"{CODE}/scripts/08_cross_centre.py", "--device", "cuda", "--seed", "1", "--aug-features", f"{DATA}/features_aug", env=env)
timing["run_s"] = round(time.time() - t)
timing["total_s"] = round(time.time() - t0)
shutil.copytree(f"{DATA}/runs", f"{OUT}/runs", dirs_exist_ok=True)
json.dump(timing, open(f"{OUT}/timing.json", "w"), indent=1)
print(timing)
