"""Locked test set, step 3: write the lock file (docs/test_protocol.md, section 3).

Records the code commit and the SHA-256 (a fingerprint) of the frozen protocol, of every model
weight file and of the development slide embeddings (used to find look-alike slides).
Without --write it only reports what is ready and what is missing.
Opens no test slide and no label.

Usage:  python scripts/22_test_lock.py            # check
        python scripts/22_test_lock.py --write    # only after the protocol is frozen and committed
"""
import argparse
import json
from datetime import date

from iris.config import ROOT
from iris.locked import EMBEDDINGS, LOCK, LOCKED_CODE, PROTOCOL, committed, git, sha256, weight_files


def protocol_problems(text):
    """What in the protocol's own text says it is not ready to be frozen."""
    problems = []
    if "DRAFT" in text.split("\n")[0] or "not yet frozen" in text:
        problems.append("the protocol still says it is a draft (title or status line)")
    if "[DECIDE" in text:
        problems.append(f"{text.count('[DECIDE')} open choice(s) marked [DECIDE] in the protocol")
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    files = weight_files()
    problems = protocol_problems(PROTOCOL.read_text())
    if not committed(PROTOCOL):
        problems.append("the protocol has uncommitted changes")
    if git("status", "--porcelain", "--", *LOCKED_CODE).stdout.strip():
        problems.append(f"uncommitted changes in {', '.join(LOCKED_CODE)}")
    if not EMBEDDINGS.exists():
        problems.append(f"{EMBEDDINGS.relative_to(ROOT)} is missing")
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
        "embeddings_sha256": sha256(EMBEDDINGS),
        "weights_sha256": {str(f.relative_to(ROOT)): sha256(f) for f in files}}, indent=1))
    print(f"wrote {LOCK}: commit it now, before any test slide is opened")


if __name__ == "__main__":
    main()
