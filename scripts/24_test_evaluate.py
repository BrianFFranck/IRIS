"""Locked test set, step 6: read the test grades ONCE and compute everything in the protocol.

docs/test_protocol.md, sections 4 and 5. Refuses to run unless the lock holds, the predictions are
committed, and no result exists yet. Writes docs/test_results.json and .md, to commit as they come out.

Usage:
  python scripts/24_test_evaluate.py --open-the-test-set
  python scripts/24_test_evaluate.py --rehearsal     # on the development slides of 23's --rehearsal
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from iris.config import ROOT
from iris.locked import CENTRES, PREDICTIONS, SEEDS, model_sets, read_test_labels, test_slides


def _script(name):
    spec = importlib.util.spec_from_file_location(name[3:-3], Path(__file__).parent / name)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


compare, tables, leakage = _script("12_compare_runs.py"), _script("20_condition_tables.py"), _script("09_leakage_check.py")
N_BOOT, SEED = 2000, 42
NEEDED = {"all": 0.855, "radboud": 0.821, "karolinska": 0.868}        # success criterion, fixed 2026-12-10
CLOSE = {"radboud": 0.960, "karolinska": 0.914}                       # close-twin cuts, fixed 2026-11-23


def boot(n, stat):
    """Bootstrap 95% CI of stat(rows), resampling n slides N_BOOT times."""
    rng = np.random.default_rng(SEED)
    v = [stat(rng.integers(0, n, n)) for _ in range(N_BOOT)]
    return [float(x) for x in np.nanpercentile(v, [2.5, 97.5])]


def primary(d, col="original|fragments"):
    """Section 4: every number of the primary model, overall and per centre, and the success criterion."""
    out = {}
    for where in ("all", *CENTRES):
        g = d if where == "all" else d[d.centre == where]
        y, p = g.y.values, g[col].values
        out[where] = {**tables.table(y, p), "qwk_ci95": boot(len(y), lambda i: compare.fast_qwk(y[i], p[i])),
                      "boundary": compare.boundary(y, p), "qwk_needed": NEEDED[where]}
        out[where]["met"] = bool(out[where]["qwk"] >= NEEDED[where])
    out["success"] = all(out[w]["met"] for w in NEEDED)
    return out


def q2(d, a="original|fragments", b="macenko|fragments"):
    """Section 5, Q2: change in Radboud GG2 sensitivity (Macenko minus original), and QWK changes reported next to it."""
    r = d[d.centre == "radboud"]
    g = r[r.y == 2]
    ha, hb = (g[a] == 2).values, (g[b] == 2).values
    diff = hb.astype(float) - ha
    ci = boot(len(g), lambda i: diff[i].mean())
    only_a, only_b, p = compare.mcnemar(ha, hb)
    out = {"gg2_slides": len(g), "original_caught": int(ha.sum()), "macenko_caught": int(hb.sum()),
           "change": float(diff.mean()), "change_ci95": ci, "mcnemar_only_original": only_a, "mcnemar_only_macenko": only_b,
           "mcnemar_p": p, "confirmed": bool(ci[1] < 0), "qwk_change": {}}
    for where, h in (("radboud", r), ("all", d)):
        y, pa, pb = h.y.values, h[a].values, h[b].values
        qci = boot(len(y), lambda i: compare.fast_qwk(y[i], pb[i]) - compare.fast_qwk(y[i], pa[i]))
        out["qwk_change"][where] = {"change": float(compare.fast_qwk(y, pb) - compare.fast_qwk(y, pa)), "ci95": qci}
    return out


def q3(d):
    """Section 5, Q3: drop = other centre's models minus own centre's models, original against Macenko.

    Judged on the 15-model ensembles; each seed's own 5 models are reported as point estimates."""
    out = {}
    for c in CENTRES:
        other = [o for o in CENTRES if o != c][0]
        g = d[d.centre == c]
        y = g.y.values
        p = {(m, t): g[f"{m}_trained_on_{t}|fragments"].values for m in ("original", "macenko") for t in CENTRES}

        def drop(m, i):
            return compare.fast_qwk(y[i], p[m, other][i]) - compare.fast_qwk(y[i], p[m, c][i])
        every = np.arange(len(y))
        ci = boot(len(y), lambda i: drop("macenko", i) - drop("original", i))
        out[c] = {"original_drop": float(drop("original", every)), "macenko_drop": float(drop("macenko", every)),
                  "gain": float(drop("macenko", every) - drop("original", every)), "gain_ci95": ci, "met": bool(ci[0] > 0), "per_seed": {}}
        for s in SEEDS:
            q = {(m, t): compare.fast_qwk(y, g[f"{m}_trained_on_{t}_seed{s}|fragments"].values) for m, t in p}
            a, b = (float(q[m, other] - q[m, c]) for m in ("original", "macenko"))
            out[c]["per_seed"][str(s)] = {"original_drop": a, "macenko_drop": b, "gain": b - a}
    out["confirmed"] = all(out[c]["met"] for c in CENTRES)
    return out


def twin_check(d, col="original|fragments"):
    """Section 5, descriptive: are test slides with a look-alike development slide graded better?"""
    out = {}
    for c in CENTRES:
        g = d[d.centre == c].copy()
        g["close"], g["correct"], g["isup_grade"] = g.similarity >= CLOSE[c], g[col] == g.y, g.y
        r = {"close": int(g.close.sum()), "rest": int((~g.close).sum())}
        for name, h in (("close", g[g.close]), ("rest", g[~g.close])):
            r[f"qwk_{name}"] = float(compare.fast_qwk(h.y.values, h[col].values)) if h.y.nunique() > 1 else None
        if r["close"] and r["rest"]:
            small = g[["isup_grade", "close", "correct"]].reset_index(drop=True)

            def gap(i):
                s = small.iloc[i]
                both = set(s.isup_grade[s.close]) & set(s.isup_grade[~s.close])
                return leakage.grade_adjusted_gap(s) if both else np.nan
            r["within_grade_gap"], r["within_grade_gap_ci95"] = float(gap(np.arange(len(small)))), boot(len(small), gap)
            r["leakage_sign"] = bool(r["within_grade_gap_ci95"][0] > 0)
        out[c] = r
    return out


def evaluate(d):
    """d: one row per slide with centre, y, similarity and the grade columns of 23_test_predict.py."""
    res = {"slides": len(d), "primary": primary(d), "q2": q2(d), "q3": q3(d), "twins": twin_check(d), "descriptive": {}}
    for col in [c for c in d.columns if "|" in c and c != "original|fragments"]:
        res["descriptive"][col] = {w: tables.table(g.y.values, g[col].values)
                                   for w, g in (("all", d), *((c, d[d.centre == c]) for c in CENTRES))}
    return res


def check_predictions(d, twins, expected=None):
    """Stop if a prediction is missing or not a grade. Runs BEFORE the grades are read: they are read once,
    so a hole in the files must not come to light afterwards."""
    columns = [f"{name}|{rule}" for name in model_sets() for rule in ("fragments", "all_tiles")]
    missing = [c for c in columns if c not in d]
    if missing:
        raise SystemExit(f"STOP: {len(missing)} prediction columns missing, e.g. {missing[0]}")
    if "centre" not in d or d["centre"].isna().any() or not set(d["centre"]) <= set(CENTRES):
        raise SystemExit("STOP: missing or unknown centre in grades.csv")
    if not d.index.is_unique or not d[columns].isin(range(6)).all(axis=None):
        raise SystemExit("STOP: a slide is listed twice, or a prediction is not a grade from 0 to 5")
    if not twins.index.is_unique or set(twins.index) != set(d.index) or twins.similarity.isna().any():
        raise SystemExit("STOP: the twin list does not match the graded slides")
    if expected is not None and set(d.index) != set(expected):
        raise SystemExit("STOP: the graded slides are not the test slides (minus those without tissue tiles)")


def report(res, title):
    yes = lambda b: "**yes**" if b else "**no**"
    ci = lambda c: f"{c[0]:+.3f} to {c[1]:+.3f}"
    P, md = res["primary"], [f"# {title}", "", f"{res['slides']} slides graded, {len(res.get('slides_without_tiles', []))} without tissue tiles (not graded).", "",
                             "## Primary: original colours, 15 models", "", "| Slides | QWK (95% CI) | needed | met |", "|---|---|---|---|"]
    for w in NEEDED:
        a = P[w]
        md.append(f"| {w} ({a['slides']}) | {a['qwk']:.3f} ({a['qwk_ci95'][0]:.3f} to {a['qwk_ci95'][1]:.3f}) | {a['qwk_needed']} | {yes(a['met'])} |")
    md += ["", f"Success criterion met (all three): {yes(P['success'])}", ""]
    for w in NEEDED:
        b = P[w]["boundary"]
        md += [tables.markdown("Primary", w, P[w]),
               f"GG2 called GG2 {b['gg2_caught']}/{b['n_gg2']}, GG2 called GG1 {b['gg2_called_gg1']}, GG1 called GG2 {b['gg1_called_gg2']}/{b['n_gg1']}.", ""]
    a = res["q2"]
    md += ["## Q2: does Macenko lose Radboud GG2 while QWK stays similar?", "",
           f"GG2 caught: original {a['original_caught']}, Macenko {a['macenko_caught']} of {a['gg2_slides']}. Change {100 * a['change']:+.1f} pp "
           f"(95% CI {100 * a['change_ci95'][0]:+.1f} to {100 * a['change_ci95'][1]:+.1f}); McNemar p = {a['mcnemar_p']:.3f}. Confirmed: {yes(a['confirmed'])}.", ""]
    md += [f"QWK change, {w}: {v['change']:+.3f} (95% CI {ci(v['ci95'])}, reported only)." for w, v in a["qwk_change"].items()]
    md += ["", "## Q3: does Macenko keep the gain between centres?", "", "| Tested on | original drop | Macenko drop | gain (95% CI) | met |", "|---|---|---|---|---|"]
    md += [f"| {c} | {v['original_drop']:+.3f} | {v['macenko_drop']:+.3f} | {v['gain']:+.3f} ({ci(v['gain_ci95'])}) | {yes(v['met'])} |"
           for c, v in ((c, res["q3"][c]) for c in CENTRES)]
    md += ["", f"Confirmed (both centres): {yes(res['q3']['confirmed'])}", "", "Each training seed on its own (5 models each, not part of the criterion):", "",
           "| Tested on | seed | original drop | Macenko drop | gain |", "|---|---|---|---|---|"]
    md += [f"| {c} | {s} | {v['original_drop']:+.3f} | {v['macenko_drop']:+.3f} | {v['gain']:+.3f} |"
           for c in CENTRES for s, v in res["q3"][c]["per_seed"].items()]
    md += ["", "## Descriptive: look-alike slides in development", "",
           "| Centre | close twin / rest | QWK close | QWK rest | within-grade accuracy gap (95% CI) |", "|---|---|---|---|---|"]
    f3 = lambda v: "–" if v is None else f"{v:.3f}"
    for c in CENTRES:
        t = res["twins"][c]
        g = f"{t['within_grade_gap']:+.3f} ({ci(t['within_grade_gap_ci95'])})" if "within_grade_gap" in t else "–"
        md.append(f"| {c} | {t['close']} / {t['rest']} | {f3(t['qwk_close'])} | {f3(t['qwk_rest'])} | {g} |")
    md += ["", "## Descriptive: every other model set", "", "| Models, tiles | QWK all | QWK Radboud | QWK Karolinska | GG2 Radboud | GG2 Karolinska |", "|---|---|---|---|---|---|"]
    for col, t in res["descriptive"].items():
        g = [t[c]["per_grade"][2] for c in CENTRES]
        md.append(f"| {col.replace('|', ', ')} | " + " | ".join(f"{t[w]['qwk']:.3f}" for w in NEEDED) + " | " + " | ".join(f"{x['caught']}/{x['slides']}" for x in g) + " |")
    return "\n".join(md) + "\n"


def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--open-the-test-set", action="store_true")
    mode.add_argument("--rehearsal", action="store_true")
    args = ap.parse_args()
    if args.rehearsal:
        folder = out = ROOT / "runs" / "test_rehearsal"
    else:
        folder, out = PREDICTIONS, ROOT / "docs"
        if (out / "test_results.json").exists():
            raise SystemExit("STOP: the test set was already evaluated. It is read once.")
        if not (folder / "hashes.json").exists():
            raise SystemExit("STOP: no predictions yet (scripts/23_test_predict.py).")
    d = pd.read_csv(folder / "grades.csv").set_index("image_id")
    twins = pd.read_csv(folder / "twins.csv").set_index("image_id")
    no_tiles = json.loads((folder / "hashes.json").read_text())["slides_without_tiles"]
    check_predictions(d, twins, None if args.rehearsal else set(test_slides().image_id) - set(no_tiles))
    d["similarity"] = twins.similarity
    if args.rehearsal:
        y = pd.read_csv(ROOT / "kaggle" / "splits" / "splits.csv").set_index("image_id").isup_grade
        title = "REHEARSAL on development slides the models trained on: the numbers mean nothing"
    else:
        title = "Locked test set: results"
        y = read_test_labels()
    d["y"] = y.loc[d.index]
    assert d.y.isin(range(6)).all()
    res = evaluate(d)
    res["slides_without_tiles"] = no_tiles
    (out / "test_results.json").write_text(json.dumps(res, indent=1))
    (out / "test_results.md").write_text(report(res, title))
    print((out / "test_results.md").read_text())


if __name__ == "__main__":
    main()
