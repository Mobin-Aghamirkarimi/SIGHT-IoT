# -*- coding: utf-8 -*-
"""Fig. 4: transmitter-side remedy and receiver-side gate on four channels, for the reference tree policy.

Two panels on logarithmic axes, one row per channel:
  (a) state error of the reference tree policy under the hold-state accounting, with no remedy (square) and with the
      remedy of the lowest median state error (square), joined by an arrow.  The gate does not change this quantity;
      the script checks that the gated and ungated values agree to within 0.05 points.
  (b) wrong commands issued by the reference tree policy without the gate (open circle) and behind it (filled circle), for no
      remedy (upper mark) and the remedy (lower mark); the availability behind the gate is printed at the right.

Input: the remedy table of the channel study (one row per channel and remedy; medians over 30 loss sequences),
channel_study/out/figures/table_baselines_main.csv.

Usage
    python make_fig_remedies.py [TABLE_CSV] [--out fig_remedies]
"""

import argparse
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import LogLocator, NullFormatter  # noqa: E402

import viz_style as vs  # noqa: E402

DEFAULT_OUT = os.path.join(HERE, "fig_remedies")
DEFAULT_TABLE = os.path.join(os.path.dirname(HERE), "channel_study", "out", "figures", "table_baselines_main.csv")
CHANNELS = ["A-burst", "A-chronic", "M(0.60)", "O(0.20, 50)"]
# printed names of the channels and remedies (the keys above are the identifiers of the input table)
CHANNEL_LABEL = {"A-burst": "Burst regime", "A-chronic": "Chronic regime",
                 "M(0.60)": "Memoryless, 60% loss", "O(0.20, 50)": "Outage, 20% loss, 50-slot outages"}
REMEDY_LABEL = {"B-conf7": "confirmed uplinks"}
NONE = "no remedy"
PRINT_W = vs.COL_W
PRINT_H = 2.38
FS = 7.0
COL = {NONE: vs.VERMILLION, "remedy": vs.BLUE}
DY = 0.19
REMEDY_COL = "#283E6B"       # neutral dark blue for the transmitter remedy; teal is kept for the gate only
GUIDE = "#E6E2DA"            # faint row guides from the row labels to the availability column
TOP = 0.52                   # inches above the panels for the titles, the panel-(a) note and the keys


def fail(msg):
    sys.exit(f"error: {msg}")


def collect(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for ch in CHANNELS:
        rr = [r for r in rows if r["cell"] == ch]
        base = [r for r in rr if r["system"] == NONE]
        if len(base) != 1:
            fail(f"{ch}: no unique '{NONE}' row")
        rem = [r for r in rr if r["system"] != NONE]
        if not rem:
            fail(f"{ch}: no remedy rows")
        # remedy with the lowest median state error of the ungated tree (ties: first in file order)
        best = min(rem, key=lambda r: float(r["harh_tree_ungated"]))
        for tag, r in ((NONE, base[0]), ("remedy", best)):
            if abs(float(r["har_tree_ungated"]) - float(r["harh_tree_ungated"])) > 1e-12:
                fail(f"{ch} {r['system']}: ungated wrong-command rate of the tree differs from its state error")
            out[(ch, tag)] = dict(name=r["system"], ung=100 * float(r["har_tree_ungated"]),
                                  gated=100 * float(r["har_tree_gated"]),
                                  hold=100 * float(r["harh_tree_ungated"]),
                                  hold_gated=100 * float(r["harh_tree_gated"]),
                                  av=100 * float(r["av_tree_gated"]),
                                  air=float(r["airtime_sf7"]))
            if abs(out[(ch, tag)]["hold"] - out[(ch, tag)]["hold_gated"]) > 0.05:
                fail(f"{ch} {r['system']}: the gate changes the state error by more than 0.05 points")
    return out


def _figure(v, width, height):
    """Layout: one row per channel and remedy setting (channel as a bold group header, setting as the row
    label).  (a) state error: grey square = no remedy, dark blue square = the remedy (teal is reserved for the
    gate); (b) wrong commands issued: grey open circle = no gate, blue filled circle = gate,
    availability behind the gate at the right.  Log axes, marked in the axis labels."""
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(width, height), sharey=True,
                                     gridspec_kw=dict(width_ratios=[1.0, 1.3]))
    names = sorted({v[(ch, 'remedy')]['name'] for ch in CHANNELS})
    rows, heads, y = [], [], 0.0
    for ch in CHANNELS:
        heads.append((y, ch))
        y -= 0.85
        for tag in (NONE, "remedy"):
            rows.append((y, ch, tag))
            y -= 0.85
        y -= 0.15
    for yy, ch, tag in rows:
        ax_a.axhline(yy, color=GUIDE, lw=0.5, zorder=0)
        ax_b.axhline(yy, xmin=0.0, xmax=1.035, color=GUIDE, lw=0.5, zorder=0, clip_on=False)
    for yy, ch, tag in rows:
        d = v[(ch, tag)]
        col = vs.REF2 if tag == NONE else REMEDY_COL
        ax_a.plot(d["hold"], yy, "s", ms=4.6, mfc=col, mec=col, zorder=4)
        ax_b.annotate("", xy=(d["gated"], yy), xytext=(d["ung"], yy),
                      arrowprops=dict(arrowstyle="-|>", color=vs.REF3, lw=0.8, shrinkA=3.2, shrinkB=3.6,
                                      mutation_scale=6.5), zorder=3)
        ax_b.plot(d["ung"], yy, "o", ms=5.0, mfc="white", mec=vs.RISK, mew=1.1, zorder=4)
        ax_b.plot(d["gated"], yy, "o", ms=4.4, mfc=vs.PROTECT, mec=vs.PROTECT, mew=0.5, zorder=5)
        ax_b.text(1.04, yy, f"{d['av']:.1f}", transform=ax_b.get_yaxis_transform(), ha="left", va="center",
                  fontsize=FS, color=vs.REF1)
    for ax in (ax_a, ax_b):
        for yh, _ in heads[1:]:
            ax.axhline(yh + 0.5, color=vs.MAIN_RULE, lw=0.6, zorder=0)
        ax.set_xscale("log")
        ax.set_axisbelow(True)
        ax.grid(axis="x", which="major", color=vs.MAIN_GRID, lw=0.4)
        ax.set_xlim(0.004, 13)
        ax.set_xticks([0.01, 0.1, 1, 3, 10])
        ax.set_xticklabels(["0.01", "0.1", "1", "3", "10"])
        ax.xaxis.set_minor_locator(LogLocator(base=10, subs=(2, 4, 5, 6, 7, 8, 9), numticks=12))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(axis="x", which="minor", length=1.3, width=0.4)
        vs.despine(ax, keep=("bottom",))
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", labelsize=FS)
    ax_a.set_yticks([r[0] for r in rows])
    ax_a.set_yticklabels(["no remedy" if r[2] == NONE else " / ".join(REMEDY_LABEL.get(n, n) for n in names)
                         for r in rows], fontsize=FS,
                         color=vs.INK)
    for yh, ch in heads:
        ax_a.text(-0.62, yh, CHANNEL_LABEL[ch], transform=ax_a.get_yaxis_transform(), ha="left", va="center", fontsize=FS,
                  fontweight="bold", color=vs.INK)
    ax_a.set_ylim(rows[-1][0] - 0.5, heads[0][0] + 0.45)
    ax_a.set_xlabel("state error (%, log)", fontsize=FS, labelpad=1.5)
    ax_b.set_xlabel("wrong commands issued (%, log)", fontsize=FS, labelpad=1.5)
    ax_b.text(1.04, heads[0][0], "avail. (%)", transform=ax_b.get_yaxis_transform(), ha="left", va="center",
              fontsize=FS, color=vs.MAIN_INK)
    fig.tight_layout(w_pad=0.6, rect=(0, 0, 1, 1 - TOP / height))
    fig.canvas.draw()
    ink = vs.MAIN_INK
    fig.text(0.0, 1.0, "Channel-level isolation (reference tree policy), four channels", ha="left", va="top", fontsize=7.5,
             fontweight="bold", color=ink)
    for ax, ttl in ((ax_a, "(a) Remedy at the transmitter"), (ax_b, "(b) Gate at the receiver")):
        x0 = ax.get_position().x0
        fig.text(x0 if ax is ax_b else 0.0, 1.0 - 0.15 / height, ttl, ha="left", va="top", fontsize=7.5,
                 fontweight="bold", color=ink)
    # panel (a) note directly under its title: it holds for every row of the panel
    fig.text(0.0, 1.0 - 0.285 / height, "state error is the same behind the gate", ha="left", va="top", fontsize=FS,
             color=vs.REF1, fontstyle="italic")
    # keys under the panel titles, placed where they are needed
    yk = 1.0 - 0.455 / height
    xa = 0.0
    fig.add_artist(Line2D([xa + 0.012], [yk], transform=fig.transFigure, ls="", marker="s", ms=4.2,
                          mfc=vs.REF2, mec=vs.REF2))
    fig.text(xa + 0.028, yk, "no remedy", ha="left", va="center", fontsize=FS, color=ink)
    fig.add_artist(Line2D([xa + 0.165], [yk], transform=fig.transFigure, ls="", marker="s", ms=4.2,
                          mfc=REMEDY_COL, mec=REMEDY_COL))
    fig.text(xa + 0.181, yk, "confirmed uplinks", ha="left", va="center", fontsize=FS, color=ink)
    xb = ax_b.get_position().x0
    fig.add_artist(Line2D([xb + 0.012], [yk], transform=fig.transFigure, ls="", marker="o", ms=4.6,
                          mfc="white", mec=vs.RISK, mew=1.1))
    fig.text(xb + 0.028, yk, "no gate", ha="left", va="center", fontsize=FS, color=ink)
    fig.add_artist(Line2D([xb + 0.135], [yk], transform=fig.transFigure, ls="", marker="o", ms=4.2,
                          mfc=vs.PROTECT, mec=vs.PROTECT))
    fig.text(xb + 0.151, yk, "behind the gate", ha="left", va="center", fontsize=FS, color=ink)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("table", nargs="?", default=DEFAULT_TABLE)
    ap.add_argument("--out", default=DEFAULT_OUT)
    a = ap.parse_args()
    v = collect(a.table)
    for ch in CHANNELS:
        for tag in (NONE, "remedy"):
            d = v[(ch, tag)]
            print(f"{ch:12s} {d['name']:10s} WCR no gate {d['ung']:.2f}  WCR gate {d['gated']:.2f}  "
                  f"E_st no gate {d['hold']:.2f}  E_st gate {d['hold_gated']:.2f}  AV gate {d['av']:.2f}  "
                  f"airtime SF7 {d['air']:.1f}")
    vs.setup_print()
    vs.save(vs.fit_size(lambda w, h: _figure(v, w, h), PRINT_W, PRINT_H), a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
