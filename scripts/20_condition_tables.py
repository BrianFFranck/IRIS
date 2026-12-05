"""Full results per grade group and per centre for the colour conditions (original, Macenko, augmentation, both).

QWK can stay the same while one grade group gets worse (stain normalisation, 2026-11-25: Radboud
GG2 caught 374 -> 345 with QWK almost unchanged). So for every condition, by centre:
  - confusion matrix (rows: reference grade, columns: Iris)
  - per grade group: slides, sensitivity (share of that grade's slides called that grade, Wilson
    95% CI) and precision (share of Iris's calls of that grade that are right)
  - QWK, exact grade, far off (3+ grade groups from the reference)
  A  within PANDA: the 5-fold out-of-fold predictions on all 9,021 development slides
  Each condition against the FIRST one (the reference), slide for slide: per grade group, the
  change in slides caught with an exact McNemar test (A and B). 24 grade-group tests per
  condition, so a single p near 0.05 is weak evidence; report it as such.
  B  cross-centre (experiment C): each test centre graded by its own model (within) and by the
     other centre's model (cross), same slides
Only development slides; the test set stays locked. Nothing is trained here.

Usage:
  python scripts/20_condition_tables.py \
    --condition original runs_kaggle/trainhibou/runs/20261122-1942_abmil runs_kaggle/crosscentre_hibou/runs/20261122-2220_crosscentre \
    --condition macenko ... --out runs/conditions/tables
  writes tables.json and tables.md
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from iris.config import PATHS
from iris.metrics import qwk

_spec = importlib.util.spec_from_file_location("compare_runs", Path(__file__).parent / "12_compare_runs.py")
compare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compare)

GRADES = range(6)
FAR = 3


def wilson(k, n, z=1.96):
    """95% Wilson interval for a proportion k/n (good with small n, never outside 0-1)."""
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [float(centre - half), float(centre + half)]


def table(y, p):
    """All numbers for one set of slides: y = reference grades, p = Iris's grades."""
    y, p = np.asarray(y), np.asarray(p)
    cm = np.zeros((6, 6), int)
    np.add.at(cm, (y, p), 1)
    per = {}
    for g in GRADES:
        n, hit, called = int(cm[g].sum()), int(cm[g, g]), int(cm[:, g].sum())
        per[g] = {"slides": n, "caught": hit, "sensitivity": hit / n if n else float("nan"),
                  "sensitivity_ci95": wilson(hit, n), "called": called,
                  "precision": hit / called if called else float("nan")}
    return {"slides": len(y), "qwk": qwk(y.tolist(), p.tolist()), "exact": float((y == p).mean()),
            "far_off": int((np.abs(y - p) >= FAR).sum()), "confusion": cm.tolist(), "per_grade": per}


def markdown(name, where, t):
    out = [f"#### {name}, {where}: {t['slides']} slides, QWK {t['qwk']:.3f}, exact {t['exact']:.1%}, far off {t['far_off']}", "",
           "| reference \\ Iris | " + " | ".join(f"GG{g}" if g else "benign" for g in GRADES) +
           " | sensitivity (95% CI) | precision |", "|---" * 9 + "|"]
    for g in GRADES:
        r = t["per_grade"][g]
        lo, hi = r["sensitivity_ci95"]
        out.append(f"| **{'GG' + str(g) if g else 'benign'}** ({r['slides']}) | " +
                   " | ".join(str(v) for v in t["confusion"][g]) +
                   f" | {r['sensitivity']:.1%} ({lo:.1%}–{hi:.1%}) | {r['precision']:.1%} |")
    return "\n".join(out + [""])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", nargs=3, action="append", required=True, metavar=("NAME", "MAIN_RUN", "CROSS_RUN"),
                    help="a condition's 5-fold run and its experiment C run ('-' if none, e.g. the seed check)")
    ap.add_argument("--out", type=Path, required=True, help="writes OUT.json and OUT.md")
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    res, md, ref_y = {}, ["# Colour conditions: results per grade group and centre", ""], {}
    for name, main_run, cross_run in args.condition:
        res[name] = {"main_run": main_run, "cross_run": cross_run, "within_panda": {}, "cross_centre": {}}
        d = compare.load_run(Path(main_run), PATHS.splits)
        for where, g in [("radboud", d[d.centre == "radboud"]), ("karolinska", d[d.centre == "karolinska"]), ("all", d)]:
            t = table(g.y.values, g.pred.values)
            res[name]["within_panda"][where] = t
            md.append(markdown(name, f"within PANDA, {where}", t))
        for test_c in ("radboud", "karolinska") if cross_run != "-" else ():
            pooled = json.load(open(Path(cross_run) / f"preds_test_{test_c}.json"))
            # every condition must grade the same slides in the same order
            assert ref_y.setdefault(test_c, pooled["yt"]) == pooled["yt"], f"{name}: other {test_c} slides"
            for model in ("within", "cross"):
                t = table(pooled["yt"], pooled[model])
                res[name]["cross_centre"][f"test_{test_c}_{model}"] = t
                trained = test_c if model == "within" else ("karolinska" if test_c == "radboud" else "radboud")
                md.append(markdown(name, f"tested on {test_c}, trained on {trained}", t))

    # each condition against the first, slide for slide, per grade group
    first = list(res)
    md += ["## Change in slides caught per grade group, against " + first[0] + " (exact McNemar)", ""]
    md += ["| set | grade | " + " | ".join(first[1:]) + " |", "|---|---|" + "---|" * (len(first) - 1)]
    preds = {}
    for name, main_run, cross_run in args.condition:
        d = compare.load_run(Path(main_run), PATHS.splits)
        preds[name] = {"within PANDA, radboud": d[d.centre == "radboud"], "within PANDA, karolinska": d[d.centre == "karolinska"]}
        for test_c, label in (("radboud", "Karolinska model on Radboud"), ("karolinska", "Radboud model on Karolinska")):
            if cross_run == "-":
                continue
            pooled = json.load(open(Path(cross_run) / f"preds_test_{test_c}.json"))
            preds[name][label] = pd.DataFrame({"y": pooled["yt"], "pred": pooled["cross"]})
    for label in preds[first[0]]:
        a = preds[first[0]][label]
        for g in GRADES:
            cells = []
            for n in first[1:]:
                if label not in preds[n]:
                    cells.append("–")
                    continue
                b = preds[n][label]
                assert (a.y.values == b.y.values).all()
                m = a.y.values == g
                only_a, only_b, pv = compare.mcnemar(a.pred.values[m] == g, b.pred.values[m] == g)
                res[n].setdefault("vs_first", {}).setdefault(label, {})[g] = {"only_first": only_a, "only_this": only_b, "p": pv}
                cells.append(f"{only_b - only_a:+d} (p = {pv:.3f})" + (" *" if pv < 0.05 else ""))
            md.append(f"| {label} | {'GG' + str(g) if g else 'benign'} | " + " | ".join(cells) + " |")
    md.append("")

    # one summary table: sensitivity per grade group, every condition side by side
    md += ["## Summary: sensitivity per grade group", ""]
    names = list(res)
    md += ["| set | grade | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
    sets = [("within PANDA, radboud", "within_panda", "radboud"), ("within PANDA, karolinska", "within_panda", "karolinska"),
            ("Karolinska model on Radboud", "cross_centre", "test_radboud_cross"),
            ("Radboud model on Karolinska", "cross_centre", "test_karolinska_cross")]
    for label, part, key in sets:
        for g in GRADES:
            cells = []
            for n in names:
                if key not in res[n][part]:
                    cells.append("–")
                    continue
                r = res[n][part][key]["per_grade"][g]
                cells.append(f"{r['caught']}/{r['slides']} = {r['sensitivity']:.1%}")
            md.append(f"| {label} | {'GG' + str(g) if g else 'benign'} | " + " | ".join(cells) + " |")
        md.append(f"| {label} | **QWK** | " + " | ".join(f"{res[n][part][key]['qwk']:.3f}" if key in res[n][part] else "–" for n in names) + " |")

    json.dump(res, open(args.out.with_suffix(".json"), "w"), indent=1)
    open(args.out.with_suffix(".md"), "w").write("\n".join(md) + "\n")
    print(open(args.out.with_suffix(".md")).read().split("## Change in slides caught")[1].split("## Summary")[0])
    print(f"\nsaved {args.out.with_suffix('.json')} and {args.out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
