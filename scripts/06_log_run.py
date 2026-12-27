"""Add a finished run to experiments.md; with --publish also push it and refresh the GitHub profile card.

04_train.py calls this by itself after a full cross-validation run, so you only need
it by hand to log an older run, to preview a row, or to write your own note.

Usage:
  python scripts/06_log_run.py                       # newest run folder
  python scripts/06_log_run.py runs/20261110-1707_meanmax --dry-run
  python scripts/06_log_run.py --note "Attention finally separates GG1 from GG2."
  python scripts/06_log_run.py --publish             # also commit and push the log, and redraw the card

Without --publish the row is only written locally: nothing is committed or pushed.
"""
import argparse
import re
from pathlib import Path

from iris.config import PATHS
from iris.runlog import log_run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", type=Path, help="run folder (default: the newest one)")
    ap.add_argument("--note", default="", help="your finding, in a sentence or two (default: written from the numbers)")
    ap.add_argument("--settings", default="", help="anything worth recording, e.g. 'boundary-weighted loss'")
    ap.add_argument("--publish", action="store_true", help="also commit and push experiments.md and refresh the profile card")
    ap.add_argument("--dry-run", action="store_true", help="print the row and change nothing")
    args = ap.parse_args()
    # newest training run: runs/ also holds result folders (par, par339, compare, ...) that are not runs
    runs = [p for p in PATHS.runs.iterdir() if p.is_dir() and re.match(r"^\d{8}-\d{4}_", p.name)
            and any(p.glob("fold*/val_preds.json"))]           # a cross-validation run, not e.g. a cross-centre one
    if not args.run and not runs:
        raise SystemExit(f"no training run folders (YYYYMMDD-HHMM_model) in {PATHS.runs}")
    run = args.run or max(runs, key=lambda p: p.name)
    row = log_run(run, args.note, args.settings, publish=args.publish, dry_run=args.dry_run)
    if args.dry_run:
        print(row)


if __name__ == "__main__":
    main()
