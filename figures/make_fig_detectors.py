# -*- coding: utf-8 -*-
"""Fig. 2: missed decision-stale readings of the staleness detectors on the held readings of D1.

Three blocks (burst and chronic loss over 100 loss sequences each; the recorded trace, one link).  In each block the
staleness belief and the age gate are drawn as range, quartiles and median over the loss sequences (a point for the
recorded trace), and the logistic baseline and the volatility horizon by their medians.  Every detector flags the 20%
of held readings with the highest scores; flagging at random misses 80%.

Inputs (read unchanged):
  REALISATIONS   per-sequence AUC and miss of the belief, the age gate, the volatility horizon (E2) and the logistic
                 baseline (E7): runner/realisations.py (stored copy: results/cpu_reference/realisations.json)
  TRACE_SCORE    scoring output with the detector table of D1 under the recorded trace:
                 runner/score.py --detector --with-trace (score/score.json)

Usage
    python make_fig_detectors.py REALISATIONS TRACE_SCORE [--out fig_detectors]
"""

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

import viz_style as vs  # noqa: E402

DEFAULT_OUT = os.path.join(HERE, "fig_detectors")
# (label, key in the realization file, key in the trace entry, colour); E7 = logistic baseline, E2 = volatility horizon
DETECTORS = [
    ("Belief", "belief", "belief", vs.GUARDED),
    ("Age gate", "age gate", "age_gate", vs.COMPARATOR),
    ("E7", "E7", "e7", vs.UNGUARDED),
    ("E2", "E2", "e2", vs.UNGUARDED),
]
PRINT_W = vs.COL_W
REF1_K = "#8A8A8A"


def fail(msg):
    sys.exit(f"error: {msg}")


def collect(real_path, trace_path):
    with open(real_path, encoding="utf-8") as f:
        real = json.load(f)
    with open(trace_path, encoding="utf-8") as f:
        sc = json.load(f)
    data = {}
    for rg in ("burst", "chronic"):
        g = real.get(f"greenhouse/{rg}") or fail(f"no greenhouse/{rg} in {real_path}")
        reps = g["realisations"]
        if len(reps) != 100:
            fail(f"{rg}: expected 100 realizations, found {len(reps)}")
        for label, key, _, _ in DETECTORS:
            src_main, src = g["published"], reps
            for metric, scale in (("AUC", 1.0), ("miss at 20%", 100.0)):
                k = f"{metric} {key}"
                vals = np.array([float(r[k]) for r in src]) * scale
                data[(rg, label, metric)] = (vals, float(src_main[k]) * scale)
    tr = [e for e in sc.get("P3", []) if e.get("dataset") == "greenhouse" and e.get("regime") == "trace"]
    if len(tr) != 1:
        fail(f"no unique greenhouse/trace detector entry in {trace_path}")
    tr = tr[0]
    import ast
    dets = ast.literal_eval(tr["detectors"]) if isinstance(tr["detectors"], str) else tr["detectors"]
    for label, _, tkey, _ in DETECTORS:
        if tkey is None:
            continue
        miss = 100.0 * float(tr[f"miss_{tkey}"])
        prefix = {"belief": "belief", "age_gate": "age gate", "e2": "E2", "e7": "E7"}[tkey]
        cand = [d for d in dets if d["name"].startswith(prefix)]
        if not cand:
            fail(f"trace: no detector named '{prefix}...'")
        auc = float(cand[0]["auc"])
        if abs(100.0 * float(cand[0]["miss"]["0.2"]) - miss) > 1e-9:
            fail(f"trace: miss of {prefix} differs between the test entry and the detector list")
        data[("trace", label, "AUC")] = auc
        data[("trace", label, "miss at 20%")] = miss
    return data


# Regimes stacked on one shared axis: belief and age gate per regime with the gap between their medians drawn as an
# arrow, the two learned baselines as grey medians on a third row, and the result of the paired comparison written
# beside each regime (counts and difference as reported in the text).
STACK_NOTE = {"burst": "belief lower in\n70 of 100 sequences;\ndetectors overlap",
            "chronic": "belief lower in\n100 of 100\nsequences",
            "trace": "belief 52.6 points\nlower on the\nrecorded link"}
STACK_HEAD = {"burst": "Burst regime (100 loss sequences)", "chronic": "Chronic regime (100 loss sequences)",
            "trace": "Recorded trace (one link)"}


def _figure_stacked(data, width):
    metric = "miss at 20%"
    fs = 7.0
    ink = vs.MAIN_INK
    lab_w, note_w, gapr = 0.66, 0.86, 0.06
    px0 = lab_w + 0.04
    pw = width - px0 - note_w - gapr
    top_h, rowh, headh, blockgap, axis_h = 0.42, 0.156, 0.16, 0.08, 0.32
    nb = 3
    block_h = headh + 3 * rowh
    H = top_h + nb * block_h + (nb - 1) * blockgap + axis_h
    fig = plt.figure(figsize=(width, H))
    xin = lambda v: px0 + pw * v / 100.0         # data (0-100 %) -> inches
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(H, 0)
    ax.axis("off")
    # title and key
    ax.text(0.0, 0.01, "Missed decision-stale readings with 20% of held readings flagged",
            ha="left", va="top", fontsize=7.5, fontweight="bold", color=ink)
    yk = 0.235
    kx = 0.0
    ax.plot([kx, kx + 0.24], [yk, yk], color=REF1_K, lw=0.8, solid_capstyle="butt")
    ax.plot([kx + 0.06, kx + 0.18], [yk, yk], color=REF1_K, lw=4.6, solid_capstyle="butt")
    ax.plot([kx + 0.12, kx + 0.12], [yk - 0.035, yk + 0.035], color="white", lw=1.0)
    ax.text(kx + 0.28, yk, "range, quartiles, median", ha="left", va="center", fontsize=fs, color=ink)
    kx = 1.47
    ax.plot([kx + 0.03], [yk], "D", ms=3.4, color=vs.REF1, mec="white", mew=0.4)
    ax.text(kx + 0.09, yk, "logistic baseline", ha="left", va="center", fontsize=fs, color=ink)
    kx = 2.45
    ax.plot([kx + 0.03], [yk], "^", ms=3.8, color=vs.REF2, mec="white", mew=0.4)
    ax.text(kx + 0.09, yk, "volatility horizon", ha="left", va="center", fontsize=fs, color=ink)
    y = top_h
    y_first = None
    for rg in ("burst", "chronic", "trace"):
        ax.text(px0, y + headh - 0.02, STACK_HEAD[rg], ha="left", va="bottom", fontsize=fs, fontstyle="italic",
                color=ink)
        rows = [("Belief", "staleness belief", vs.PROTECT), ("Age gate", "age gate", vs.RISK)]
        yb = y + headh
        if y_first is None:
            y_first = yb
        med = {}
        for i, (label, name, col) in enumerate(rows):
            yy = yb + (i + 0.5) * rowh
            ax.text(lab_w, yy, name, ha="right", va="center", fontsize=fs, color=col, fontweight="bold")
            if rg == "trace":
                x = data[(rg, label, metric)]
                ax.plot(xin(x), yy, "o", ms=4.6, color=col, mec="white", mew=0.5, zorder=4)
                q4 = q2 = x
            else:
                vals, _m = data[(rg, label, metric)]
                q0, q1, q2, q3, q4 = np.percentile(vals, [0, 25, 50, 75, 100])
                ax.plot([xin(q0), xin(q4)], [yy, yy], color=col, lw=0.8, solid_capstyle="butt", zorder=2)
                ax.plot([xin(q1), xin(q3)], [yy, yy], color=col, lw=5.0, solid_capstyle="butt", zorder=3)
                ax.plot([xin(q2), xin(q2)], [yy - 0.035, yy + 0.035], color="white", lw=1.1,
                        solid_capstyle="butt", zorder=4)
            med[label] = (q2, yy)
            ax.text(xin(q4) + 0.05, yy, f"{q2:.1f}", ha="left", va="center", fontsize=fs, color=col,
                    fontweight="bold")
        # gap between the medians
        (xb_, yb_), (xa_, ya_) = med["Belief"], med["Age gate"]
        ym = (yb_ + ya_) / 2
        if abs(xa_ - xb_) > 4:
            ax.annotate("", xy=(xin(xb_), ym), xytext=(xin(xa_), ym),
                        arrowprops=dict(arrowstyle="-|>", color=ink, lw=0.7, mutation_scale=6,
                                        shrinkA=0, shrinkB=0), zorder=5)
        # learned comparators: medians on a third row
        yy = yb + 2.5 * rowh
        ax.text(lab_w, yy, "baselines", ha="right", va="center", fontsize=fs, color=vs.REF1)
        for label, mk, col, ms in (("E7", "D", vs.REF1, 3.4), ("E2", "^", vs.REF2, 3.8)):
            if rg == "trace":
                x = data[(rg, label, metric)]
            else:
                x = float(np.median(data[(rg, label, metric)][0]))
            ax.plot(xin(x), yy, mk, ms=ms, color=col, mec="white", mew=0.4, zorder=4)
        # result of the comparison
        ax.text(px0 + pw + gapr + 0.02, yb + 0.02, STACK_NOTE[rg], ha="left", va="top", fontsize=fs,
                color=ink, linespacing=1.05)
        y = yb + 3 * rowh + blockgap
    y_last = y - blockgap
    # grid, random-flagging line and axis
    for t in (0, 20, 40, 60, 80, 100):
        ax.plot([xin(t), xin(t)], [y_first - 0.02, y_last], color=vs.MAIN_GRID, lw=0.4, zorder=0)
    ax.plot([xin(80), xin(80)], [y_first - 0.15, y_last], color=vs.REF3, lw=0.8, ls=(0, (3, 2)), zorder=1)
    ax.plot([xin(0), xin(100)], [y_last, y_last], color=ink, lw=0.6)
    for t in (0, 20, 40, 60, 80, 100):
        ax.plot([xin(t), xin(t)], [y_last, y_last + 0.035], color=ink, lw=0.6)
        ax.text(xin(t), y_last + 0.05, f"{t}", ha="center", va="top", fontsize=fs, color=ink)
    ax.text(xin(50), y_last + 0.17, "missed decision-stale readings (%, lower is better)", ha="center", va="top", fontsize=fs,
            color=ink)
    ax.text(xin(80) + 0.03, y_first - 0.12, "random flagging", ha="left", va="bottom", fontsize=fs,
            color=vs.REF1)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("realisations")
    ap.add_argument("trace_score")
    ap.add_argument("--out", default=DEFAULT_OUT)
    a = ap.parse_args()
    data = collect(a.realisations, a.trace_score)
    names = {"Belief": "staleness belief", "Age gate": "age gate", "E7": "logistic baseline", "E2": "volatility horizon"}
    for rg in ("burst", "chronic"):
        for label, _, _, _ in DETECTORS:
            for metric in ("AUC", "miss at 20%"):
                vals, main_seq = data[(rg, label, metric)]
                print(f"{rg:8s} {names[label]:19s} {metric:12s} main sequence {main_seq:7.4f}  median {np.median(vals):7.4f} "
                      f"({vals.min():.4f} to {vals.max():.4f})")
    for label, _, tkey, _ in DETECTORS:
        print(f"trace    {names[label]:19s} AUC {data[('trace', label, 'AUC')]:.4f}  "
              f"miss {data[('trace', label, 'miss at 20%')]:.2f}")
    vs.setup_print()
    plt.rcParams["savefig.bbox"] = None
    plt.rcParams["savefig.pad_inches"] = 0
    vs.save(_figure_stacked(data, PRINT_W), a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
