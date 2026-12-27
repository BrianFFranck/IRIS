"""The locked test set: which models are tested, and the checks that keep the order of the protocol.

docs/test_protocol.md, section 3: freeze -> lock file -> features -> predictions committed -> labels
read once. The functions here stop a script that is run too early, or after something changed.
"""
import hashlib
import json
import subprocess
from pathlib import Path

import pandas as pd

from iris.config import ROOT

PROTOCOL = ROOT / "docs" / "test_protocol.md"
LOCK = ROOT / "docs" / "test_lock.json"
TEST_SPLIT = ROOT / "kaggle" / "splits" / "test_split.csv"
PREDICTIONS = ROOT / "docs" / "test_predictions"        # grades.csv, twins.csv, hashes.json (committed)
RK = ROOT / "runs_kaggle"
EMBEDDINGS = RK / "slide_embeddings" / "slide_embeddings.npz"    # mean features of the development slides (twins)
LOCKED_CODE = ["iris", "scripts", "kaggle/test_features", "kaggle/splits"]     # must not change after the lock

# condition -> (which features it is graded on, its runs with training seeds 42, 1 and 2)
CONDITIONS = {
    "original": ("original", ["trainhibou/runs/20261122-1942_abmil", "trainhiboureseed/runs/20261129-0105_abmil",
                              "trainhibou_s2/runs/20261205-2220_abmil"]),
    "macenko": ("macenko", ["trainhiboustain/runs/20261125-1648_abmil", "trainhiboustain_s1/runs/20261206-0033_abmil",
                            "trainhiboustain_s2/runs/20261206-0548_abmil"]),
    "augmentation": ("original", ["trainhibouaug/runs/20261129-0024_abmil", "trainhibouaug_s1/runs/20261212-2148_abmil",
                                  "trainhibouaug_s2/runs/20261213-0043_abmil"]),
    "both": ("macenko", ["trainhibouboth/runs/20261206-1715_abmil", "trainhibouboth_s1/runs/20261207-1638_abmil",
                         "trainhibouboth_s2/runs/20261212-2148_abmil"]),
}
SEEDS = [42, 1, 2]
# experiment C, seeds 42, 1 and 2: each run holds models trained on one centre only
CROSS = {
    "original": ("original", ["crosscentre_hibou/runs/20261122-2220_crosscentre", "crosscentre_hibou_s1/runs/20261222-1816_crosscentre",
                              "crosscentre_hibou_s2/runs/20261222-2028_crosscentre"]),
    "macenko": ("macenko", ["crosscentre_stain/runs/20261125-0006_crosscentre", "crosscentre_stain_s1/runs/20261222-1816_crosscentre",
                            "crosscentre_stain_s2/runs/20261222-2029_crosscentre"]),
}
CENTRES = ["radboud", "karolinska"]


def model_sets():
    """name -> (features, [weight files]). 'original' = all 15 models; 'original_seed42' = its 5."""
    sets = {}
    for name, (feats, runs) in CONDITIONS.items():
        per_seed = [[RK / r / f"fold{k}" / "best.pt" for k in range(5)] for r in runs]
        sets[name] = (feats, sum(per_seed, []))
        for seed, files in zip(SEEDS, per_seed):
            sets[f"{name}_seed{seed}"] = (feats, files)
    for name, (feats, runs) in CROSS.items():
        for c in CENTRES:
            per_seed = [[RK / r / f"train_{c}" / f"fold{k}" / "best.pt" for k in range(5)] for r in runs]
            sets[f"{name}_trained_on_{c}"] = (feats, sum(per_seed, []))
            for seed, files in zip(SEEDS, per_seed):
                sets[f"{name}_trained_on_{c}_seed{seed}"] = (feats, files)
    return sets


def weight_files():
    return sorted({f for _, files in model_sets().values() for f in files})


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)


def committed(path):
    """True if the file is in git and identical to its last commit."""
    rel = str(Path(path).resolve().relative_to(ROOT))
    return git("ls-files", "--error-unmatch", rel).returncode == 0 and git("diff", "--quiet", "HEAD", "--", rel).returncode == 0


def check_lock():
    """Stop unless the lock file is committed and protocol, weights, embeddings and code are still the locked ones."""
    if not LOCK.exists() or not committed(LOCK):
        raise SystemExit("STOP: no committed lock file (docs/test_lock.json). The protocol is not frozen yet: the test set stays closed.")
    lock = json.loads(LOCK.read_text())
    if sha256(PROTOCOL) != lock["protocol_sha256"]:
        raise SystemExit("STOP: docs/test_protocol.md changed after it was frozen.")
    changed = [f for f, h in lock["weights_sha256"].items() if not (ROOT / f).exists() or sha256(ROOT / f) != h]
    if changed or set(lock["weights_sha256"]) != {str(f.relative_to(ROOT)) for f in weight_files()}:
        raise SystemExit(f"STOP: the model weights are not the locked ones: {changed[:3]}")
    if not EMBEDDINGS.exists() or sha256(EMBEDDINGS) != lock["embeddings_sha256"]:
        raise SystemExit("STOP: slide_embeddings.npz (used to find the twins) is not the locked one.")
    if git("diff", "--quiet", lock["code_commit"], "--", *LOCKED_CODE).returncode != 0:
        raise SystemExit(f"STOP: something in {', '.join(LOCKED_CODE)} changed after the lock.")
    return lock


def test_slides():
    """Ids and centres of the test slides. The grade columns are NOT read here."""
    return pd.read_csv(TEST_SPLIT, usecols=["image_id", "data_provider"]).rename(columns={"data_provider": "centre"})


def read_test_labels():
    """The only place that reads the test grades: after the lock, and with the predictions committed."""
    check_lock()
    hashes = PREDICTIONS / "hashes.json"
    if not hashes.exists():
        raise SystemExit("STOP: no predictions yet (scripts/23_test_predict.py).")
    for f in ["hashes.json", *json.loads(hashes.read_text())["committed_files"]]:
        if not committed(PREDICTIONS / f):
            raise SystemExit(f"STOP: {f} is not committed. Predictions are committed BEFORE the grades are read.")
    for f, h in json.loads(hashes.read_text())["committed_files"].items():
        if sha256(PREDICTIONS / f) != h:
            raise SystemExit(f"STOP: {f} changed after it was written.")
    return pd.read_csv(TEST_SPLIT, usecols=["image_id", "isup_grade"]).set_index("image_id").isup_grade
