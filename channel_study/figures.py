"""figures.py - maps of the channel sweep and the source table of the baseline table (Section VII).

Each map shows family O as a 9 x 8 grid (stationary loss x mean bad-state sojourn on a log axis; infeasible cells
blank), family P as a 2 x 3 grid and family M as a strip; cells with fewer than 24 detector-evaluable realizations are
hatched; the burst anchor is marked at its parameters, the chronic anchor at its loss rate and observed mean loss run.
Main text: (a) median decision-stale share, (b) median paired miss at 20 %, belief minus age, with the ranking class,
(c) median availability gain over flag-all-held with the cells meeting U at c = 0.05 outlined.  Additional maps: (d) share
of held readings that are decision-stale, (e) HAR of the gated vote and of the gated tree, (f) flagged share of held
readings at c = 0.05, (g) paired miss at 20 %, belief minus E2 and minus E7, (h) delivered knowledge-base readings.
Every plotted value is also written to out/figures/<map>.csv.
"""
import math
import os

import numpy as np

import paths
import summarize

MAPS = [  # name, column of sweep_cells.csv, title, scale (100 = percent / points), marks
    ("a_decision_stale", "median_pi_S", "decision-stale share of slots (%)", 100, None),
    ("b_belief_minus_age", "miss20_belief_minus_age_median", "miss at 20 %: belief minus age (points)", 100, "rank_age"),
    ("c_availability_gain", "av_gain_median", "availability gain over flag-all-held (points)", 100, "U_c050"),
    ("d_stale_share_of_held", "median_s_held", "decision-stale share of held readings (%)", 100, None),
    ("e1_har_gated_vote", "median_har_vote_gated", "HAR, gated 5-NN vote (%)", 100, None),
    ("e2_har_gated_tree", "median_har_tree_gated", "HAR, gated tree (%)", 100, None),
    ("f_flagged_share", "median_q_c050", "flagged share of held readings at c = 0.05 (%)", 100, None),
    ("g1_belief_minus_e2", "miss20_belief_minus_e2_median", "miss at 20 %: belief minus E2 (points)", 100, "rank_e2"),
    ("g2_belief_minus_e7", "miss20_belief_minus_e7_median", "miss at 20 %: belief minus E7 (points)", 100, "rank_e7"),
    ("h_kb_readings", "median_kb_delivered", "delivered knowledge-base readings", 1, None),
]
MARK = {"belief": "+", "age": "-", "e2": "-", "e7": "-", "none": ""}


def _v(c, col, scale):
    v = summarize.num(c.get(col))
    return v * scale if not math.isnan(v) else math.nan


def map_rows(cells, col, scale, mark):
    rows = []
    for c in cells:
        r = dict(cell=c["cell"], family=c["family"], ell=c["ell"], lb=c["lb"], value=_v(c, col, scale),
                 hatched=int(c["hatched"]))
        if mark:
            r["mark"] = c.get(mark)
        rows.append(r)
    return rows


def draw(rows, title, mark, chronic_run, fp):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    by = {r["cell"]: r for r in rows}
    vals = np.array([r["value"] for r in rows if r["family"] != "A"], float)
    vmin, vmax = (np.nanmin(vals), np.nanmax(vals)) if np.isfinite(vals).any() else (0.0, 1.0)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), gridspec_kw=dict(width_ratios=[8, 3, 1.3]))
    panels = [("O", paths.ELLS, paths.LB_O), ("P", paths.ELLS_P, paths.LB_P), ("M", paths.ELLS, [None])]
    im = None
    for ax, (fam, ells, lbs) in zip(axes, panels):
        Z = np.full((len(ells), len(lbs)), np.nan)
        for i, ell in enumerate(ells):
            for j, lb in enumerate(lbs):
                r = by.get(paths.cell_id(fam, ell, lb))
                if r is not None:
                    Z[i, j] = r["value"]
                    if r["hatched"]:
                        ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, hatch="///", lw=0))
                    if mark == "U_c050" and r.get("mark"):
                        ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, ec="k", lw=1.5))
                    elif mark and MARK.get(str(r.get("mark")), ""):
                        ax.text(j, i, MARK[str(r["mark"])], ha="center", va="center", fontsize=9)
        im = ax.imshow(Z, origin="lower", aspect="auto", vmin=vmin, vmax=vmax, cmap="viridis")
        ax.set_yticks(range(len(ells)), [f"{100 * e:.0f}" for e in ells])
        ax.set_xticks(range(len(lbs)), ["" if lb is None else str(lb) for lb in lbs])
        ax.set_title({"O": "family O (outage)", "P": "family P (60 % bad-state loss)", "M": "family M"}[fam], fontsize=9)
        if fam != "M":
            ax.set_xlabel("mean bad-state sojourn (slots)")
        if fam == "O":
            ax.set_ylabel("stationary loss (%)")

    def pos(ell, lb):                            # position on the family O axes (log sojourn, loss interpolated)
        y = np.interp(ell, paths.ELLS, range(len(paths.ELLS)))
        x = np.interp(math.log10(lb), np.log10(paths.LB_O), range(len(paths.LB_O)))
        return x, y
    b = paths.CELLS["A-burst"]
    axes[0].plot(*pos(b["ell"], b["lb"]), marker="*", color="w", mec="k", ms=11)
    if chronic_run and not math.isnan(chronic_run):
        axes[0].plot(*pos(paths.CELLS["A-chronic"]["ell"], chronic_run), marker="D", color="w", mec="k", ms=7)
    fig.colorbar(im, ax=axes, shrink=0.8)
    fig.suptitle(title, fontsize=10)
    fig.savefig(fp, metadata={"CreationDate": None})
    plt.close(fig)


def run():
    out = os.path.join(paths.OUT, "figures")
    os.makedirs(out, exist_ok=True)
    cells = summarize.read_rows(os.path.join(paths.OUT, "sweep_cells.csv"))
    chronic = [c for c in cells if c["cell"] == "A-chronic"]
    chronic_run = summarize.num(chronic[0]["median_run_mean"]) if chronic else math.nan
    for name, col, title, scale, mark in MAPS:
        rows = map_rows(cells, col, scale, mark)
        paths.write_csv(os.path.join(out, f"{name}.csv"), rows)
        draw(rows, title, mark, chronic_run, os.path.join(out, f"{name}.pdf"))
    bs = summarize.read_rows(os.path.join(paths.OUT, "baselines_summary.csv"))
    keep = ["cell", "system", "delivery_pool", "pi_S", "har_tree_ungated", "har_tree_gated", "harh_tree_ungated",
            "harh_tree_gated", "av_tree_gated", "airtime_sf7", "airtime_sf12", "max_feasible_sf", "complementary_tree"]
    tab = [{k: r.get(k) for k in keep} for r in bs if r["cell"] in paths.MAIN_TABLE_IDS
           and r["variant"] in ["base"] + paths.REBUILT_BASELINES]
    paths.write_csv(os.path.join(out, "table_baselines_main.csv"), tab)
