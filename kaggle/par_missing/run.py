"""Kaggle GPU run: Hibou-B features of the 5 PAR slides whose downloads were cut short on 2026-11-28.

C050A, C052A, C071A, C072B, C181A (kaggle/par/missing_urls.txt); the download step now checks
each file's size and retries. Everything else as in the main PAR runs (kaggle/par1, par2).

External validation: PAR is never used for training. Slides are streamed from the EBI server
(BioImage Archive S-BIAD2323, CC BY 4.0): downloaded a few at a time, cut into tiles by microns
so the zoom matches PANDA 20x, turned into features in two colour versions (original and
Macenko), and deleted (scripts/13_external_features.py). See docs/external_datasets.md.

Hibou-B is gated, so this run needs the Kaggle secret HF_TOKEN: push once with
  kaggle kernels push -p kaggle/par_missing
(that run stops at once, without the token), then on the website: Edit -> HF_TOKEN ticked ->
Save Version -> Save & Run All (Commit).
Output: /kaggle/working/par/original/*.pt, /kaggle/working/par/macenko/*.pt, timing.json.
"""
import json
import os
import subprocess
import sys
import time


REPO = "https://github.com/BrianFFranck/IRIS.git"
CODE = "/tmp/IRIS"
OUT = "/kaggle/working"


def run(*cmd, env=None):
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)


t0 = time.time()
try:
    from kaggle_secrets import UserSecretsClient
    token = UserSecretsClient().get_secret("HF_TOKEN")
except Exception as e:
    raise SystemExit(f"no HF_TOKEN secret ({type(e).__name__}): start this run from the website "
                     "(Edit -> HF_TOKEN ticked -> Save Version). Stopping before any work.")

run("git", "clone", "--depth", "1", REPO, CODE)
run(sys.executable, "-m", "pip", "install", "-q", CODE)

mine = [l.strip() for l in open(f"{CODE}/kaggle/par/missing_urls.txt") if l.strip()]
open("/tmp/my_slides.txt", "w").write("\n".join(mine) + "\n")
print(f"missing PAR slides: {len(mine)}", flush=True)

env = dict(os.environ, HF_TOKEN=token)
t = time.time()
run(sys.executable, f"{CODE}/scripts/13_external_features.py", "--list", "/tmp/my_slides.txt",
    "--out", f"{OUT}/par", "--stain", "none", "macenko", "--encoder", "hibou-b", "--device", "cuda",
    "--workers", "4", "--prefetch", "8", "--hours", "1", env=env)
timing = {"slides": len(mine), "features_s": round(time.time() - t),
          "done_original": len(os.listdir(f"{OUT}/par/original")), "done_macenko": len(os.listdir(f"{OUT}/par/macenko")),
          "total_s": round(time.time() - t0)}
json.dump(timing, open(f"{OUT}/timing.json", "w"), indent=1)
print(timing)
