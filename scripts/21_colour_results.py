"""Final tables and figures of the colour study: four conditions, three training seeds each.

scripts/20_condition_tables.py compares single runs. Single runs misled us three times, so the
paper reports every condition over its three seeds, with this script:
  - slides caught per grade group and centre: each seed, the mean, and the change from original
  - "separated": all 3 runs below (or above) all 3 original runs. Only the comparisons that had a
    decision rule written before the repeats (experiments.md) are tests; they are marked with †.
    The others are descriptive: with 36 comparisons a few separate by chance (10% each if
    nothing is going on: 5% below, 5% above).
  - where the Radboud GG2 slides go: which grade the missed ones get
  - cross-centre QWK and GG2 (experiment C): three seeds, judged with the rules of 2026-12-22 and 2026-12-24
  - PAR (external): three seeds, judged with the rule of 2026-12-27
Development slides and PAR only; the test set stays locked. Nothing is trained here.

Usage:  python scripts/21_colour_results.py            # writes docs/results/
"""
import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from iris.config import PATHS, ROOT
from iris.metrics import qwk

_spec = importlib.util.spec_from_file_location("compare_runs", Path(__file__).parent / "12_compare_runs.py")
compare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compare)

RUNS = {                                                        # seeds 42, 1, 2
    "Original": ["trainhibou/runs/20261122-1942_abmil", "trainhiboureseed/runs/20261129-0105_abmil", "trainhibou_s2/runs/20261205-2220_abmil"],
    "Macenko": ["trainhiboustain/runs/20261125-1648_abmil", "trainhiboustain_s1/runs/20261206-0033_abmil", "trainhiboustain_s2/runs/20261206-0548_abmil"],
    "Augmentation": ["trainhibouaug/runs/20261129-0024_abmil", "trainhibouaug_s1/runs/20261212-2148_abmil", "trainhibouaug_s2/runs/20261213-0043_abmil"],
    "Both": ["trainhibouboth/runs/20261206-1715_abmil", "trainhibouboth_s1/runs/20261207-1638_abmil", "trainhibouboth_s2/runs/20261212-2148_abmil"],
}
CROSS = {                                                       # experiment C, seeds 42, 1, 2
    "Original": ["crosscentre_hibou/runs/20261122-2220_crosscentre", "crosscentre_hibou_s1/runs/20261222-1816_crosscentre", "crosscentre_hibou_s2/runs/20261222-2028_crosscentre"],
    "Macenko": ["crosscentre_stain/runs/20261125-0006_crosscentre", "crosscentre_stain_s1/runs/20261222-1816_crosscentre", "crosscentre_stain_s2/runs/20261222-2029_crosscentre"],
    "Augmentation": ["crosscentre_aug/runs/20261128-1809_crosscentre_aug", "crosscentre_aug_s1/runs/20261224-1148_crosscentre_aug", "crosscentre_aug_s2/runs/20261224-1740_crosscentre_aug"],
    "Both": ["crosscentre_both/runs/20261206-0809_crosscentre_aug", "crosscentre_both_s1/runs/20261224-1149_crosscentre_aug", "crosscentre_both_s2/runs/20261224-1740_crosscentre_aug"],
}
GAIN = 0.05                                                     # both rules: means differ by at least this much QWK
CENTRES = ["radboud", "karolinska"]
NAMES = ["Benign", "GG1", "GG2", "GG3", "GG4", "GG5"]
# comparisons with original that had a rule before the repeats, and whether the rule was met
TESTED = {("Macenko", "radboud", 2): True, ("Macenko", "radboud", 5): True,
          ("Augmentation", "radboud", 0): False, ("Augmentation", "radboud", 3): False, ("Augmentation", "karolinska", 3): False,
          ("Both", "karolinska", 2): False}
COLOUR = {"Original": "#257de0", "Macenko": "#f47230", "Augmentation": "#00b894", "Both": "#f2a600"}
MARKER = {"Original": "o", "Macenko": "s", "Augmentation": "^", "Both": "D"}
INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"


def load():
    """preds[condition] = 3 tables (centre, y, pred), all on the same slides in the same order."""
    preds, first = {}, None
    for c, runs in RUNS.items():
        preds[c] = []
        for r in runs:
            d = compare.load_run(ROOT / "runs_kaggle" / r, PATHS.splits)
            first = d if first is None else first
            assert (d.index == first.index).all() and (d.y == first.y).all()
            preds[c].append(d)
    return preds


def tick(ax, y=True):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0, colors=SOFT)
    ax.grid(axis="y" if y else "x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def seeds(ax, x, values, c, size=46):
    """The three runs as points, spread a little sideways, and their mean as a line."""
    ax.plot([x - 0.3, x + 0.3], [np.mean(values)] * 2, color=INK, lw=1.6, zorder=3, solid_capstyle="round")
    ax.scatter(x + np.array([-0.17, 0, 0.17]), values, s=size, color=COLOUR[c], marker=MARKER[c], edgecolor="white", lw=1, zorder=4)


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    out = ROOT / "docs" / "results"
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "font.family": "sans-serif", "text.color": INK, "axes.labelcolor": SOFT, "pdf.fonttype": 42})
    preds, conds = load(), list(RUNS)

    n, caught, q = {}, {}, {}
    for ct in CENTRES:
        for c in conds:
            ds = [d[d.centre == ct] for d in preds[c]]
            q[c, ct] = [qwk(d.y.tolist(), d.pred.tolist()) for d in ds]
            for g in range(6):
                n[ct, g] = int((ds[0].y == g).sum())
                caught[c, ct, g] = [int(((d.y == g) & (d.pred == g)).sum()) for d in ds]
    q_all = {c: [qwk(d.y.tolist(), d.pred.tolist()) for d in preds[c]] for c in conds}

    md = ["# Colour study: final results", "",
          "Written by `scripts/21_colour_results.py`; do not edit by hand. Development slides, 5-fold out-of-fold",
          "predictions, three training seeds (42 / 1 / 2) per condition. The locked test set is not used.", "",
          "## Slides caught per grade group", "",
          "Each cell: the three seeds, then the mean and its change from original in percentage points (pp).",
          "**↓ / ↑** = all three runs below / above all three original runs. **†** = this comparison with original had a",
          "decision rule written before the repeats (rule met: Macenko GG2 and GG5 on Radboud; not met: the others).",
          "Without † the arrow is descriptive only: 10% of such comparisons separate by chance.", ""]
    for ct in CENTRES:
        md += [f"**{ct.capitalize()}**", "", "| Grade (slides) | " + " | ".join(conds) + " |", "|---|" + "---|" * len(conds)]
        for g in range(6):
            o, cells = caught["Original", ct, g], []
            for c in conds:
                v = caught[c, ct, g]
                cell = f"{v[0]} / {v[1]} / {v[2]}<br>{np.mean(v):.0f}"
                if c != "Original":
                    cell += f" ({100 * (np.mean(v) - np.mean(o)) / n[ct, g]:+.1f} pp)"
                    cell += " ↓" if max(v) < min(o) else " ↑" if min(v) > max(o) else ""
                    cell += "†" if (c, ct, g) in TESTED else ""
                    if (c, ct, g) in TESTED and TESTED[c, ct, g]:       # the rule: all below and 20+ slides
                        assert max(v) < min(o) and np.mean(o) - np.mean(v) >= 20
                cells.append(cell)
            md.append(f"| {NAMES[g]} ({n[ct, g]}) | " + " | ".join(cells) + " |")
        md += [f"| **QWK** | " + " | ".join(" / ".join(f"{v:.3f}" for v in q[c, ct]) for c in conds) + " |", ""]
    md += ["**Both centres, QWK:** " + "; ".join(f"{c} {np.mean(q_all[c]):.3f}" for c in conds) + " (mean of the seeds).", ""]

    # where the Radboud GG2 slides go
    goes = {c: np.mean([np.bincount(d.pred[(d.centre == "radboud") & (d.y == 2)], minlength=6) for d in preds[c]], axis=0) for c in conds}
    md += ["## Where the Radboud GG2 slides go", "", "Mean number of the 574 slides given each grade (three seeds).", "",
           "| Condition | " + " | ".join(NAMES) + " | below GG2 | above GG2 |", "|---|" + "---|" * 8]
    for c in conds:
        v = goes[c]
        md.append(f"| {c} | " + " | ".join(f"{x:.1f}" for x in v) + f" | {v[:2].sum():.1f} | {v[3:].sum():.1f} |")
    lo, hi = goes["Macenko"][:2].sum() - goes["Original"][:2].sum(), goes["Macenko"][3:].sum() - goes["Original"][3:].sum()
    md += ["", f"Macenko loses GG2 slides in both directions: {lo:+.0f} below GG2 and {hi:+.0f} above it. The model",
           "becomes less exact around GG2; it does not simply grade lower.", ""]

    # the other centre's model against the own centre's model, on the same slides
    cross, cross_gg2 = {}, {}                                   # (condition, test centre) -> seeds x (within, cross)
    for ct in CENTRES:
        yt = None
        for c in conds:
            ps = [json.load(open(ROOT / "runs_kaggle" / r / f"preds_test_{ct}.json")) for r in CROSS[c]]
            yt = yt or ps[0]["yt"]
            assert all(p["yt"] == yt for p in ps)
            cross[c, ct] = [[qwk(yt, p[k]) for k in ("within", "cross")] for p in ps]
            cross_gg2[c, ct] = [[sum(a == b == 2 for a, b in zip(yt, p[k])) for k in ("within", "cross")] for p in ps]
    drop = {k: [x - w for w, x in v] for k, v in cross.items()}
    gain = {(c, ct): bool(min(drop[c, ct]) > max(drop["Original", ct]) and np.mean(drop[c, ct]) - np.mean(drop["Original", ct]) >= GAIN)
            for c in conds[1:] for ct in CENTRES}
    md += ["## Slides from the other centre (experiment C)", "",
           "Models trained on one centre only. Drop = QWK of the other centre's model minus QWK of the own centre's",
           "model, on the same slides; three seeds, then the mean. **Real gain** = all three drops smaller than all three",
           f"original drops and the means at least {GAIN} apart (rules written before the repeats, 2026-12-22 and 2026-12-24).", ""]
    for ct in CENTRES:
        md += [f"**Tested on {ct.capitalize()}**", "", "| Condition | QWK, own centre's model | QWK, other centre's model | drop | real gain | "
               f"GG2 caught of {n[ct, 2]}: own → other |", "|---|---|---|---|---|---|"]
        for c in conds:
            (w, x), (gw, gx) = zip(*cross[c, ct]), np.mean(cross_gg2[c, ct], axis=0)
            verdict = "–" if c == "Original" else "**yes**" if gain[c, ct] else "no"
            md.append(f"| {c} | {np.mean(w):.3f} | {' / '.join(f'{v:.3f}' for v in x)}<br>{np.mean(x):.3f} | "
                      f"{' / '.join(f'{v:+.3f}' for v in drop[c, ct])}<br>**{np.mean(drop[c, ct]):+.3f}** | {verdict} | {gw:.0f} → {gx:.0f} |")
        md.append("")
    par_runs = json.load(open(ROOT / "runs" / "par339" / "seeds_result.json"))["models"]
    par = {(c, p): [par_runs[f"{c.lower()}_{s}"]["qwk"][f"pathologist {p}"]["qwk"] for s in (42, 1, 2)] for c in conds for p in (1, 2)}
    worse = {c: all(max(par[c, p]) < min(par["Original", p]) and np.mean(par["Original", p]) - np.mean(par[c, p]) >= GAIN for p in (1, 2))
             for c in conds[1:]}
    md += ["## External slides (PAR, 339 slides)", "",
           "QWK against each pathologist; three seeds, then the mean. The two pathologists agree with each other at 0.81.",
           "**Really worse** = against both pathologists, all three runs below all three original runs and the mean at",
           f"least {GAIN} lower (rule written before the grading, 2026-12-27). \"Unclear\" does not mean as good.", "",
           "| Condition | pathologist 1 | pathologist 2 | benign (162) called ISUP 3+ | really worse than original |", "|---|---|---|---|---|"]
    for c in conds:
        q1, q2 = ("%s<br>%.3f" % (" / ".join(f"{v:.3f}" for v in par[c, p]), np.mean(par[c, p])) for p in (1, 2))
        ben = " / ".join(str(par_runs[f"{c.lower()}_{s}"]["benign"]["called_isup_3_plus"]) for s in (42, 1, 2))
        md.append(f"| {c} | {q1} | {q2} | {ben} | " + ("–" if c == "Original" else "**yes**" if worse[c] else "unclear") + " |")
    md += ["", "## Figures", ""]

    # ---- figure 1: QWK stays, GG2 falls
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.5), gridspec_kw={"wspace": 0.18})
    for i, c in enumerate(conds):
        seeds(axes[0], i, q[c, "radboud"], c)
        s = 100 * np.array(caught[c, "radboud", 2]) / n["radboud", 2]
        seeds(axes[1], i, s, c)
        axes[0].text(i, np.max(q[c, "radboud"]) + 0.035, f"{np.mean(q[c, 'radboud']):.3f}", ha="center")
        axes[1].text(i, s.max() + 3.5, f"{s.mean():.1f}%", ha="center")
    axes[0].set(ylim=(0, 1), title="QWK, all Radboud slides")
    axes[1].set(ylim=(0, 100), title="GG2 slides graded GG2 (%)")
    for ax in axes:
        ax.set_xticks(range(4), conds)
        ax.title.set(size=10.5, ha="left", position=(0, 1))
        tick(ax)
    save(fig, out, "fig1_qwk_vs_gg2")

    # ---- figure 2: change per grade group
    fig, axes = plt.subplots(2, 6, figsize=(11, 5), sharey=True, gridspec_kw={"wspace": 0.12, "hspace": 0.3})
    for r, ct in enumerate(CENTRES):
        for g in range(6):
            ax, base = axes[r, g], np.mean(caught["Original", ct, g])
            ax.axhline(0, color=SOFT, lw=1, zorder=2)
            for i, c in enumerate(conds):
                seeds(ax, i, 100 * (np.array(caught[c, ct, g]) - base) / n[ct, g], c, size=30)
            ax.set_title(f"{NAMES[g]} (n = {n[ct, g]})", size=9.5)
            ax.set_xticks([])
            tick(ax)
        axes[r, 0].set_ylabel(f"{ct.capitalize()}\nchange in sensitivity (pp)")
    handles = [plt.Line2D([], [], ls="", marker=MARKER[c], color=COLOUR[c], ms=7, label=c) for c in conds]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0))
    save(fig, out, "fig2_change_per_grade")

    # ---- figure 3: where the GG2 slides go
    fig, ax = plt.subplots(figsize=(8.6, 2.6))
    parts = [("below GG2", slice(0, 2), "#9cc3f0"), ("GG2 (right)", slice(2, 3), "#257de0"), ("above GG2", slice(3, 6), "#c9c9c9")]
    for i, c in enumerate(conds):
        left = 0
        for name, sl, col in parts:
            v = goes[c][sl].sum()
            ax.barh(i, v, left=left, height=0.58, color=col, edgecolor="white", lw=2, label=name if i == 0 else None)
            ax.text(left + v / 2, i, f"{v:.0f}", ha="center", va="center", color="white" if col == "#257de0" else INK)
            left += v
    ax.set_yticks(range(4), conds)
    ax.invert_yaxis()
    ax.set(xlim=(0, 574), xlabel="Radboud GG2 slides (574), mean of three seeds")
    tick(ax, y=False)
    ax.grid(False)
    ax.legend(ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(0, 1), title=None)
    save(fig, out, "fig3_where_gg2_goes")

    # ---- figure 4: other centre
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.2), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, ct in zip(axes, CENTRES):
        for i, c in enumerate(conds):
            for j, (w, x) in enumerate(cross[c, ct]):               # one line per seed
                yy = i + 0.2 * (j - 1)
                ax.plot([x, w], [yy, yy], color="#d0d0d0", lw=1.4, zorder=2)
                ax.scatter(w, yy, s=30, facecolor="white", edgecolor=INK, lw=1.3, zorder=3)
                ax.scatter(x, yy, s=30, color=INK, zorder=3)
            xs = [x for _, x in cross[c, ct]]
            left = min(xs) > 0.13
            ax.text(min(xs) - 0.035 if left else max(xs) + 0.035, i, f"{np.mean(xs):.2f}", ha="right" if left else "left", va="center",
                    size=9, bbox=dict(facecolor="white", edgecolor="none", pad=1), zorder=4)
        ax.set(xlim=(0, 1), title=f"Tested on {ct.capitalize()}", xlabel="QWK")
        ax.title.set(size=10.5)
        ax.set_yticks(range(4), conds)
        tick(ax, y=False)
    axes[0].set_ylim(3.5, -0.6)
    fig.legend(handles=[plt.Line2D([], [], ls="", marker="o", color=INK, ms=7, label="model from the other centre"),
                        plt.Line2D([], [], ls="", marker="o", mfc="white", mec=INK, mew=1.6, ms=7, label="model from the same centre")],
               loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.13))
    save(fig, out, "fig4_other_centre")

    for name, cap in [
        ("fig1_qwk_vs_gg2", "**Figure 1.** On Radboud, normalisation leaves QWK almost unchanged but catches fewer GG2 slides. Points: training seeds; line and number: mean."),
        ("fig2_change_per_grade", "**Figure 2.** Change in sensitivity from the mean of the original runs, per grade group and centre. Points: seeds; line: mean."),
        ("fig3_where_gg2_goes", "**Figure 3.** The grade given to the 574 Radboud GG2 slides. With normalisation the extra errors go both below and above GG2."),
        ("fig4_other_centre", "**Figure 4.** QWK on each centre's slides with a model from the same centre and from the other one. One line per training seed; number: mean QWK of the other centre's models.")]:
        md += [f"![{name}]({name}.png)", "", cap, ""]
    (out / "colour_conditions.md").write_text("\n".join(md))
    json.dump({"slides": {f"{a} {NAMES[g]}": v for (a, g), v in n.items()},
               "caught": {f"{c}, {a}, {NAMES[g]}": v for (c, a, g), v in caught.items()},
               "qwk": {f"{c}, {a}": v for (c, a), v in q.items()}, "qwk_both_centres": q_all,
               "radboud_gg2_goes_to": {c: v.tolist() for c, v in goes.items()},
               "cross_centre_within_cross": {f"{c}, {a}": v for (c, a), v in cross.items()},
               "cross_centre_gg2_within_cross": {f"{c}, {a}": v for (c, a), v in cross_gg2.items()},
               "par_qwk": {f"{c}, pathologist {p}": v for (c, p), v in par.items()}, "par_really_worse": worse,
               "cross_centre_real_gain": {f"{c}, {a}": v for (c, a), v in gain.items()}},
              open(out / "colour_conditions.json", "w"), indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
