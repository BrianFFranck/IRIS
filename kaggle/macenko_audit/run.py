"""Kaggle CPU run (0 GPU hours): read-only Macenko wraparound audit on all 9,021 PANDA dev slides
plus the 4 non-fallback PAR slides.

Send from the laptop with:  .venv/bin/kaggle kernels push -p kaggle/macenko_audit
Output: panda_macenko_audit.csv, par4_macenko_audit.csv, timing.json
"""
import json
import os
import subprocess
import sys
import time

REPO = "https://github.com/BrianFFranck/IRIS.git"
CODE = "/tmp/IRIS"
OUT = "/kaggle/working"
PAR4_URLS = [
    "https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/323/S-BIAD2323/Files/bia_prostate_wsi/component_A_grundium_svs/c018b_grundium.svs",
    "https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/323/S-BIAD2323/Files/bia_prostate_wsi/component_A_grundium_svs/c028a_grundium.svs",
    "https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/323/S-BIAD2323/Files/bia_prostate_wsi/component_A_grundium_svs/c128a_grundium.svs",
    "https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/323/S-BIAD2323/Files/bia_prostate_wsi/component_A_grundium_svs/c129a_grundium.svs",
]


def run(*cmd, env=None):
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)


def find_panda(top="/kaggle/input"):
    for root, dirs, files in os.walk(top):
        if "train.csv" in files and "train_images" in dirs:
            return root
        dirs[:] = [d for d in dirs if d not in ("train_images", "train_label_masks", "features")]
    raise SystemExit(f"PANDA not found under {top}: {os.listdir(top)}")


def find_feature_dirs(top="/kaggle/input"):
    found = []
    for root, dirs, files in os.walk(top):
        if os.path.basename(root) == "features":
            found.append(root)
        dirs[:] = [d for d in dirs if d not in ("train_images", "train_label_masks")]
    if not found:
        raise SystemExit("no attached feature folders found")
    return found


t0 = time.time()
run("git", "clone", "--depth", "1", REPO, CODE)
run(sys.executable, "-m", "pip", "install", "-q", CODE)

env = dict(os.environ, IRIS_PANDA_DIR=find_panda(), IRIS_TILE_LEVEL="0")
feat_dirs = find_feature_dirs()
workers = str(min(4, os.cpu_count() or 2))

t1 = time.time()
run(sys.executable, f"{CODE}/scripts/27_macenko_audit.py", "--panda-bags", *feat_dirs,
    "--splits", f"{CODE}/kaggle/splits/splits.csv", "--workers", workers, "--min-slides", "9021",
    "--out", f"{OUT}/panda_macenko_audit.csv", env=env)
panda_s = round(time.time() - t1)

t2 = time.time()
run(sys.executable, f"{CODE}/scripts/27_macenko_audit.py", "--par-urls", *PAR4_URLS,
    "--out", f"{OUT}/par4_macenko_audit.csv", env=env)
par_s = round(time.time() - t2)

timing = {"panda_s": panda_s, "par4_s": par_s, "total_s": round(time.time() - t0)}
with open(f"{OUT}/timing.json", "w") as f:
    json.dump(timing, f, indent=1)
print(timing)
