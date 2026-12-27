"""Kaggle GPU run: tiles and Hibou-B features of the LOCKED TEST SLIDES (docs/test_protocol.md, step 4).

DO NOT SEND before the protocol is frozen and docs/test_lock.json is on GitHub: the run checks for
it and stops. Same tiling and feature scripts as the development slides (20x, 256 px tiles), once in
the original colours and once Macenko-normalised. Only slide ids are read, never the grades.
Before any test slide is opened, 6 development slides are tiled and encoded again and compared with the
features the models were trained on (attached as kernel_sources); the run stops if they differ.

Hibou-B is gated, so this needs the Kaggle secret HF_TOKEN, and secrets are only given to runs started
on the website: push once with  .venv/bin/kaggle kernels push -p kaggle/test_features  (stops at once),
then on the website: Edit -> HF_TOKEN ticked -> Save Version -> Save & Run All (Commit).
Output: features_original/, features_macenko/, drift_original.json, drift_macenko.json, timing.json
"""
import csv
import json
import os
import subprocess
import sys
import time

import numpy as np

REPO = "https://github.com/BrianFFranck/IRIS.git"
CODE = "/tmp/IRIS"
DATA = "/tmp/data"
OUT = "/kaggle/working"


def run(*cmd, env=None):
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)


def find_panda(top="/kaggle/input"):
    for root, dirs, files in os.walk(top):
        if "train.csv" in files and "train_images" in dirs:
            return root
        dirs[:] = [d for d in dirs if d not in ("train_images", "train_label_masks", "features")]
    raise SystemExit(f"PANDA not found under {top}: {os.listdir(top)}")


def saved_features(top="/kaggle/input"):
    """The attached development features: {"original": [folders], "macenko": [folders]}."""
    found = {"original": [], "macenko": []}
    for root, dirs, files in os.walk(top):
        if os.path.basename(root) == "features":
            found["macenko" if "hiboustain" in root else "original"].append(root)
        dirs[:] = [d for d in dirs if d not in ("train_images", "train_label_masks")]
    if not all(found.values()):
        raise SystemExit(f"development features not attached: {found}")
    return found


t0 = time.time()
run("git", "clone", REPO, CODE)                      # full history: the locked commit is checked out below
if not os.path.exists(f"{CODE}/docs/test_lock.json"):
    raise SystemExit("STOP: no docs/test_lock.json on GitHub. The protocol is not frozen: the test set stays closed.")
lock = json.load(open(f"{CODE}/docs/test_lock.json"))
run("git", "-C", CODE, "checkout", "-q", lock["code_commit"])      # exactly the locked code
try:
    from kaggle_secrets import UserSecretsClient
    token = UserSecretsClient().get_secret("HF_TOKEN")
except Exception as e:
    raise SystemExit(f"no HF_TOKEN secret ({type(e).__name__}): start this run from the website "
                     "(Edit -> HF_TOKEN ticked -> Save Version). Stopping before any work.")
run(sys.executable, "-m", "pip", "install", "-q", CODE)

os.makedirs(DATA, exist_ok=True)
with open(f"{CODE}/kaggle/splits/test_split.csv") as f:
    ids = [row["image_id"] for row in csv.DictReader(f)]           # the ids only
with open(f"{DATA}/ids.txt", "w") as f:
    f.write("\n".join(ids))
env = dict(os.environ, IRIS_PANDA_DIR=find_panda(), IRIS_DATA_DIR=DATA, IRIS_TILE_LEVEL="0", HF_TOKEN=token)
timing = {"slides": len(ids), "code_commit": lock["code_commit"]}
STAINS = (("original", "none"), ("macenko", "macenko"))


def extract(stain, out, env):
    run(sys.executable, f"{CODE}/scripts/03_extract_features.py", "--device", "cuda", "--workers", "4",
        "--encoder", "hibou-b", "--stain", stain, "--out", out, env=env)


# 1) development slides first: do today's tiles and features match the saved ones?
t = time.time()
saved = saved_features()
have = {c: set().union(*(os.listdir(d) for d in dirs)) for c, dirs in saved.items()}
check = {"radboud": [], "karolinska": []}
with open(f"{CODE}/kaggle/splits/splits.csv") as f:
    for row in csv.DictReader(f):
        ids_c = check[row["data_provider"]]
        if len(ids_c) < 3 and all(f"{row['image_id']}.pt" in h for h in have.values()):
            ids_c.append(row["image_id"])
check = check["radboud"] + check["karolinska"]
if len(check) != 6 or set(check) & set(ids):
    raise SystemExit(f"could not pick 6 development slides for the check: {check}")
DEV = "/tmp/drift"
os.makedirs(DEV, exist_ok=True)
with open(f"{DEV}/ids.txt", "w") as f:
    f.write("\n".join(check))
dev_env = dict(env, IRIS_DATA_DIR=DEV)
run(sys.executable, f"{CODE}/scripts/02_tile_slides.py", "--ids", f"{DEV}/ids.txt", env=dev_env)
for name, stain in STAINS:
    extract(stain, f"{DEV}/{name}", dev_env)
    if len(os.listdir(f"{DEV}/{name}")) != len(check):
        raise SystemExit(f"{name}: not all development check slides were encoded")
    run(sys.executable, f"{CODE}/scripts/26_feature_drift.py", "--new", f"{DEV}/{name}", "--saved", *saved[name],
        "--out", f"{OUT}/drift_{name}.json", env=dev_env)               # an error here ends the run
timing["drift_check_s"] = round(time.time() - t)

# 2) the test slides
t = time.time()
run(sys.executable, f"{CODE}/scripts/02_tile_slides.py", "--ids", f"{DATA}/ids.txt", env=env)
timing["tiling_s"] = round(time.time() - t)
if len(os.listdir(f"{DATA}/coords")) != len(ids):
    raise SystemExit("some test slides were not tiled")
timing["slides_without_tiles"] = [i for i in ids if len(np.load(f"{DATA}/coords/{i}.npy")) == 0]
if len(timing["slides_without_tiles"]) > 5:
    raise SystemExit(f"STOP: {len(timing['slides_without_tiles'])} test slides have no tissue tiles (limit 5); check tiling")
for name, stain in STAINS:
    t = time.time()
    extract(stain, f"{OUT}/features_{name}", env)
    timing[f"{name}_s"], timing[f"{name}_bags"] = round(time.time() - t), len(os.listdir(f"{OUT}/features_{name}"))
    if timing[f"{name}_bags"] != len(ids) - len(timing["slides_without_tiles"]):
        raise SystemExit(f"{name}: {timing[f'{name}_bags']} feature files, but {len(timing['slides_without_tiles'])} "
                         f"of {len(ids)} slides have no tissue tiles: some slides failed")
timing["total_s"] = round(time.time() - t0)
with open(f"{OUT}/timing.json", "w") as f:
    json.dump(timing, f, indent=1)
print(timing)
