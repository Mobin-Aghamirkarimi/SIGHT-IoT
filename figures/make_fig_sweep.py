# -*- coding: utf-8 -*-
"""Fig. 3: the channel sweep over 72 Gilbert-Elliott channels, two cell-annotated maps.

(a) belief minus age gate: missed decision-stale readings with 20% of held readings flagged (median over 30 loss
    sequences, percentage points); a dot marks a channel where neither detector has the lower miss in 24 of 30
    sequences;
(b) availability gained by the gate (c = 0.05) over withholding every held reading (percentage points); outlined
    cells: the gate is useful; corner triangle: useful but not selective (it flags over half of the held readings).

Columns: outage channels (near-total loss in the bad state) by mean bad-state sojourn, partial-loss channels (60%
loss in the bad state), memoryless channels and the two study regimes (burst, chronic) on the nearest loss row.
Infeasible combinations are hatched.

Every plotted value is read from the map tables of the channel study (one CSV per map, columns cell, family, ell,
lb, value, hatched[, mark]: b_belief_minus_age.csv and c_availability_gain.csv, with the flagged share from
f_flagged_share.csv); nothing is computed here except positions and colours.

Usage
    python make_fig_sweep.py [--maps ../channel_study/out/figures] [--out fig_sweep]
"""

import argparse
import csv
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap as _LSC, Normalize  # noqa: E402

import viz_style as vs  # noqa: E402

ELLS = [0.05, 0.10, 0.20, 0.30, 0.45, 0.60, 0.80, 0.90, 0.95]
LB_O = [1, 2, 3, 5, 10, 20, 50, 100]
LB_P = [5, 20, 100]
SELECTIVE_MAX = 50.0             # selective: the gate flags at most this share of held readings (%)


def read(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["value"] = float(r["value"]) if r["value"] not in ("", "nan") else math.nan
        r["ell"] = float(r["ell"])
        r["lb"] = float(r["lb"]) if r["lb"] else None
        r["hatched"] = int(r["hatched"])
    return rows


# ----------------------------------------------------------------------------- maps
# Cell-annotated maps in the shared palette: plain group names (outage, partial loss, memoryless), the rounded
# median printed in every cell, infeasible outage channels hatched grey, and the two regimes of the main study in a
# column of their own, each at its own stationary loss.
MAIN_GROUPS = [("outage", [("O", lb) for lb in LB_O]), ("partial loss", [("P", lb) for lb in LB_P]),
             ("memoryless", [("M", None)]), ("study regimes", [("A", None)])]
MAIN_GAPS = {"outage": 0.45, "partial loss": 1.35, "memoryless": 1.55}   # gap after each group (cell widths)
MAIN_CW, MAIN_RH = 0.181, 0.181       # printed cell width and row height (inches, true squares)
MAIN_FS = 7.0
MAIN_NUM = 7.6                      # cell values (serif, as printed)
MAIN_GUIDE = "#D3CEC4"              # faint row guides behind the cells
RANK_CMAP = _LSC.from_list("rank", ["#0A4E5C", "#2E8494", "#9CC9C2", "#FAF5EC"])


def _cell_columns():
    cols, x, spans = {}, 0.0, []
    for name, keys in MAIN_GROUPS:
        x0 = x
        for k in keys:
            cols[k] = x
            x += 1.0
        spans.append((name, x0, x))
        x += MAIN_GAPS.get(name, 1.0)
    return cols, spans, x - 1.0


def _nearest_row(ell):
    """Row index of the grid loss closest to ell (the study regimes are drawn on that row)."""
    return int(np.argmin([abs(ell - e) for e in ELLS]))


def _corner_mark(ax, x, y, size=0.34, zorder=5):
    """Small white triangle with an ink edge in the top-right corner of the cell at (x, y): useful, not selective."""
    from matplotlib.patches import Polygon
    x1, y1 = x + 0.945, y + 0.445
    ax.add_patch(Polygon([(x1 - size, y1), (x1, y1), (x1, y1 - size)], closed=True, facecolor="white",
                         edgecolor=vs.MAIN_INK, lw=0.6, joinstyle="miter", zorder=zorder, clip_on=False))


def _fmt_int(v):
    n = int(round(v))
    return ("−%d" % -n) if n < 0 else "%d" % n


def _cell_panel(ax, rows, kind, flagged, ylabels):
    from matplotlib.patches import Rectangle
    cols, spans, xmax = _cell_columns()
    # faint row guides from the loss axis across every group (visible in the gaps between groups)
    for i in range(len(ELLS)):
        ax.plot([-0.35, xmax], [i, i], color=MAIN_GUIDE, lw=0.5, zorder=0, solid_capstyle="butt", clip_on=False)
    if kind == "rank":
        # one-sided: every consistent channel favours the belief (no channel where the age gate is better)
        norm, cmap = Normalize(-80, 0), RANK_CMAP
    else:
        norm, cmap = Normalize(0, 55), vs.CMAP_CELLS
    ink = vs.MAIN_INK
    present = set()
    for r in rows:
        if r["family"] == "A":
            x, y = cols[("A", None)], _nearest_row(r["ell"])
        elif r["family"] == "M":
            x, y = cols[("M", None)], ELLS.index(round(r["ell"], 2))
        else:
            x, y = cols[(r["family"], int(r["lb"]))], ELLS.index(round(r["ell"], 2))
            present.add((r["family"], int(r["lb"]), y))
        v = r["value"]
        consistent = not (kind == "rank" and r.get("mark") in ("none", ""))
        c = cmap(norm(v)) if consistent else "#FAF5EC"
        ax.add_patch(Rectangle((x, y - 0.5), 1, 1, facecolor=c, edgecolor="white", lw=0.95, zorder=1))
        useful = kind == "U" and str(r.get("mark")) == "1"
        if useful:
            ax.add_patch(Rectangle((x + 0.055, y - 0.445), 0.89, 0.89, fill=False, edgecolor=ink, lw=0.95, zorder=3))
            if flagged[r["cell"]] > SELECTIVE_MAX:
                _corner_mark(ax, x, y)
        if consistent:
            col = vs.text_on(c)
            ax.text(x + 0.5, y - 0.02, _fmt_int(v), ha="center", va="center", fontsize=MAIN_NUM,
                    fontfamily="serif", color=col, zorder=4)
        else:
            ax.text(x + 0.5, y + 0.01, "·", ha="center", va="center", fontsize=10.5, fontfamily="sans-serif",
                    color=ink, zorder=4, fontweight="bold")
        if r["family"] == "A":
            ax.text(x + 1.12, y, "burst" if r["cell"] == "A-burst" else "chronic", ha="left", va="center",
                    fontsize=MAIN_FS, color=ink, fontstyle="italic")
    # infeasible outage channels
    for lb in LB_O:
        for i in range(len(ELLS)):
            if ("O", lb, i) not in present:
                ax.add_patch(Rectangle((cols[("O", lb)], i - 0.5), 1, 1, facecolor=vs.NA_FILL, edgecolor=vs.REF2,
                                       lw=0, hatch="\\\\\\\\", zorder=1))
                ax.add_patch(Rectangle((cols[("O", lb)], i - 0.5), 1, 1, fill=False, edgecolor="white",
                                       lw=0.95, zorder=2))
    for name, x0, x1 in spans:
        xc = x0 + 1.18 if name.startswith("study") else (x0 + x1) / 2
        ax.text(xc, len(ELLS) - 0.35, name, ha="center", va="bottom", fontsize=MAIN_FS,
                fontweight="bold", color=ink, linespacing=1.0)
        if x1 - x0 > 1:
            ax.plot([x0 + 0.08, x1 - 0.08], [len(ELLS) - 0.42, len(ELLS) - 0.42], color=ink, lw=0.5)
    ticks = [cols[("O", lb)] + 0.5 for lb in LB_O] + [cols[("P", lb)] + 0.5 for lb in LB_P]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(lb) for lb in LB_O] + [str(lb) for lb in LB_P], fontsize=MAIN_FS)
    ax.tick_params(axis="x", length=0, pad=1.5)
    ax.set_yticks(range(len(ELLS)))
    ax.set_yticklabels([f"{100 * e:.0f}" for e in ELLS] if ylabels else [], fontsize=MAIN_FS)
    ax.tick_params(axis="y", length=0, pad=1.5)
    ax.set_xlim(0, xmax)
    ax.set_ylim(-0.5, len(ELLS) - 0.5)
    for side in ax.spines:
        ax.spines[side].set_visible(False)
    xo = (spans[0][1] + spans[1][2]) / 2
    ax.text(xo, -1.55, "mean bad-state sojourn (slots)", ha="center", va="top", fontsize=MAIN_FS, color=ink)
    # the study regimes sit on the grid row nearest to their own stationary loss
    loss = {r["cell"]: 100 * r["ell"] for r in rows if r["family"] == "A"}
    ax.text((spans[2][1] + spans[3][2]) / 2 + 0.25, -0.85,
            "regimes on the nearest row;\nloss: burst %.1f%%, chronic %.1f%%" % (loss["A-burst"], loss["A-chronic"]),
            ha="center", va="top", fontsize=6.3, color=vs.INK_SOFT, fontstyle="italic", linespacing=1.05)
    return norm, cmap


def figure_main_cells(src, out):
    from matplotlib.patches import Rectangle, Patch
    from matplotlib.colorbar import ColorbarBase
    vs.setup_print()
    plt.rcParams["font.sans-serif"] = vs.FONTS["sans"]["names"]
    plt.rcParams["hatch.linewidth"] = 0.40
    plt.rcParams["savefig.bbox"] = None
    plt.rcParams["savefig.pad_inches"] = 0
    _, _, xmax = _cell_columns()
    pw, ph = xmax * MAIN_CW, len(ELLS) * MAIN_RH
    W, H = vs.DBL_W, 2.74
    left0, gap = 0.28, 0.42
    bottom = 0.68
    fig = plt.figure(figsize=(W, H))
    titles = ["(a) Belief minus age gate: missed decision-stale readings (percentage points)",
              "(b) Gate availability gain over withholding every held reading (percentage points)"]
    specs = [("b_belief_minus_age", "rank"), ("c_availability_gain", "U")]
    flagged = {r["cell"]: r["value"] for r in read(os.path.join(src, "f_flagged_share.csv"))}
    for k, (name, kind) in enumerate(specs):
        rows = read(os.path.join(src, f"{name}.csv"))
        miss = [r["cell"] for r in rows if r["cell"] not in flagged]
        if miss:
            sys.exit(f"error: no flagged share for {miss[:3]}")
        x0 = left0 + k * (pw + gap + 0.16)
        ax = fig.add_axes([x0 / W, bottom / H, pw / W, ph / H])
        norm, cmap = _cell_panel(ax, rows, kind, flagged, ylabels=True)
        fig.text((x0 - 0.27) / W, (H - 0.04) / H, titles[k], ha="left", va="top", fontsize=7.5, fontweight="bold",
                 color=vs.MAIN_INK)
        if k == 0:
            ax.set_ylabel("stationary loss (%)", fontsize=MAIN_FS, labelpad=2)
        # colour bar and key under the panel
        cax = fig.add_axes([(x0 + 0.02) / W, 0.16 / H, 1.15 / W, 0.08 / H])
        cb = ColorbarBase(cax, cmap=cmap, norm=norm, orientation="horizontal")
        cb.outline.set_linewidth(0.4)
        cax.tick_params(labelsize=MAIN_FS, length=1.5, pad=1.0, width=0.5)
        if kind == "rank":
            cb.set_ticks([-80, -60, -40, -20, 0])
            cb.set_ticklabels(["−80", "−60", "−40", "−20", "0"])
            cax.text(0.0, 1.35, "belief better", transform=cax.transAxes, ha="left", va="bottom",
                     fontsize=MAIN_FS, color=vs.PROTECT, fontweight="bold")
            cax.text(1.0, 1.35, "equal", transform=cax.transAxes, ha="right", va="bottom", fontsize=MAIN_FS,
                     color=vs.MAIN_INK)
            hs = [Patch(facecolor="#FAF5EC", edgecolor=vs.MAIN_RULE, label="·  no consistent ranking"),
                  Patch(facecolor=vs.NA_FILL, edgecolor=vs.REF2, lw=0.3, hatch="\\\\\\\\", label="channel not feasible"),
                  Patch(facecolor="none", edgecolor="none", label="no channel where the age gate is better")]
        else:
            cb.set_ticks([0, 10, 20, 30, 40, 50])
            cax.text(0.0, 1.35, "small gain", transform=cax.transAxes, ha="left", va="bottom", fontsize=MAIN_FS,
                     color=vs.MAIN_INK)
            cax.text(1.0, 1.35, "large gain", transform=cax.transAxes, ha="right", va="bottom", fontsize=MAIN_FS,
                     color=vs.MAIN_INK)
            hs = None
        lax = fig.add_axes([(x0 + 1.30) / W, 0.04 / H, 1.55 / W, 0.32 / H])
        lax.axis("off")
        if hs is not None:
            lax.legend(handles=hs, loc="center left", frameon=False, fontsize=MAIN_FS, handlelength=1.3,
                       handleheight=1.0, handletextpad=0.5, labelspacing=0.25, borderaxespad=0)
        else:   # key drawn as cells: outline = useful, corner triangle = useful but not selective
            lax.set_xlim(0, 1.55 / MAIN_CW)
            lax.set_ylim(-0.32 / MAIN_RH / 2, 0.32 / MAIN_RH / 2)
            for yk, text, corner in ((0.48, "gate useful", False),
                                     (-0.48, "useful, not selective (flags > 50% of held)", True)):
                lax.add_patch(Rectangle((0.055, yk - 0.4), 0.8, 0.8, facecolor="#9CC9C2", edgecolor=vs.MAIN_INK,
                                        lw=0.95, clip_on=False))
                if corner:
                    _corner_mark(lax, -0.09, yk - 0.045, size=0.32)
                lax.text(1.2, yk, text, ha="left", va="center", fontsize=MAIN_FS, color=vs.MAIN_INK)
    d = os.path.dirname(out)
    if d:
        os.makedirs(d, exist_ok=True)
    fig.savefig(out + ".pdf", metadata={"CreationDate": None}, dpi=600)
    fig.savefig(out + ".png", dpi=400)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--maps", default=os.path.join(HERE, "..", "channel_study", "out", "figures"))
    p.add_argument("--out", default=None)
    a = p.parse_args()
    figure_main_cells(a.maps, a.out or os.path.join(HERE, "fig_sweep"))


if __name__ == "__main__":
    main()
