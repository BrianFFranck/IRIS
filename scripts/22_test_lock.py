"""Locked test set, step 3: write the lock file (docs/test_protocol.md, section 3).

Records the code commit and the SHA-256 (a fingerprint) of the frozen protocol and of every model
weight file. Without --write it only reports what is ready and what is missing.
Opens no test slide and no label.

Usage:  python scripts/22_test_lock.py            # check
        python scripts/22_test_lock.py --write    # only after the protocol is frozen and committed
"""
import argparse
import json
from datetime import date

from iris.config import ROOT
from iris.locked import LOCK, PROTOCOL, committed, git, sha256, weight_files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    files = weight_files()
    text = PROTOCOL.read_text()
    problems = []
    if "DRAFT" in text.split("\n")[0] or "not yet frozen" in text or "seeds pending" in text:
        problems.append("the protocol still says it is a draft (title, status line, 'seeds pending')")
    if not committed(PROTOCOL):
        problems.append("the protocol has uncommitted changes")
    if git("status", "--porcelain", "--", "iris", "scripts").stdout.strip():
        problems.append("iris/ or scripts/ has uncommitted changes")
    missing = [str(f.relative_to(ROOT)) for f in files if not f.exists()]
    if missing:
        problems.append(f"{len(missing)} weight files missing, e.g. {missing[0]}")
    if LOCK.exists():
        problems.append("a lock file already exists")
    print(f"weight files found: {len(files) - len(missing)} of {len(files)}")
    for p in problems:
        print("not ready:", p)
    if not args.write:
        print("check only, nothing written")
        return
    if problems:
        raise SystemExit("STOP: nothing written.")
    LOCK.write_text(json.dumps({
        "locked_on": str(date.today()), "code_commit": git("rev-parse", "HEAD").stdout.strip(), "protocol_sha256": sha256(PROTOCOL),
        "weights_sha256": {str(f.relative_to(ROOT)): sha256(f) for f in files}}, indent=1))
    print(f"wrote {LOCK}: commit it now, before any test slide is opened")


if __name__ == "__main__":
    main()
