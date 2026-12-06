"""summarize.py - per-cell summaries, the pre-declared criteria and the fixed readings (Sections VI-VIII).

Medians, quartiles and ranges are taken over the realizations of a cell (detector outcomes over the
detector-evaluable ones); a "belief minus X" quantity is the median of the per-realization differences, never a
difference of medians.  Criteria (applied mechanically):
  material      median pi_S >= 1 % of slots (also reported at >= 5 %);
  U_c           material, and in at least 24 of 30 realizations the belief at threshold c has a strictly lower cost at
                w_c = (1 - c) / c than each of flag-all-held, never-flag and the age gate at the belief's flagged share;
  ranking       "belief" if the belief has the strictly lower miss at 20 % in at least 24 of 30 realizations, "X" if X
                has it in at least 24, otherwise "none"; equal misses count for neither;
  selective     median flagged share of held readings at c = 0.05 <= 50 %;
  hatched       fewer than 24 detector-evaluable realizations: printed and hatched, in no region sentence;
  complementary the gate complements remedy B on a channel iff in at least 24 of 30 realizations
                HAR(gated tree under B) <= 0.5 HAR(ungated tree under B), and the median of
                AV(ungated tree under B) - AV(gated tree under B) is at most 10 points;
  Pareto        among {no remedy, each B} x {ungated tree, gated tree}, the systems not dominated on (median HAR, median
                HAR-hold, median AV, median uplink airtime per day at SF7 and at SF12); the SF12 coordinate is compared
                only between systems that are feasible at SF12.
A realization that cannot be evaluated for a quantity counts as not meeting it.
The fixed sentences are printed as worded.  After each sentence whose wording presumes a sign or a size of a measured
quantity, a line "Consistency: ..." states what the wording presumes, the measured value and whether it holds.
"""
import math
import os

import numpy as np

import paths
import airtime

COUNT_MIN = paths.MIN_EVALUABLE
CTAGS = {0.05: "050", 0.10: "100", 0.03: "030"}
COMPARATORS = (("age", "the age"), ("e2", "E2"), ("e7", "E7"))
SMALL = 0.005                                    # 0.5 points: the size below which the gate "does not lower" (S3.0)


# ----------------------------------------------------------------------------- small helpers
def num(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return math.nan
    return v


def ok(r):
    e = r.get("error")
    return e is None or e == "" or (isinstance(e, float) and math.isnan(e))


def stats(values):
    v = np.array([num(x) for x in values], float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return dict(n=0, median=math.nan, q25=math.nan, q75=math.nan, min=math.nan, max=math.nan)
    return dict(n=int(len(v)), median=float(np.median(v)), q25=float(np.percentile(v, 25)),
                q75=float(np.percentile(v, 75)), min=float(v.min()), max=float(v.max()))


def med(values):
    return stats(values)["median"]


def pct(v, d=2):
    return "n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{100 * v:.{d}f}"


def pts(v, d=2):
    return "n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{100 * v:+.{d}f}"


def consistency(presumes, measured, holds):
    """One machine-generated line after a fixed sentence: what its wording presumes, the measured value, and whether
    it holds (None: nothing to check)."""
    verdict = "cannot be checked (no values)" if holds is None else ("holds" if holds else "DOES NOT HOLD")
    return f"Consistency: the wording presumes {presumes}; measured: {measured}; {verdict}."


def read_rows(fp):
    import pandas as pd
    df = pd.read_csv(fp, keep_default_na=True)
    df = df.astype(object).where(df.notna(), None)
    return df.to_dict("records")


# ----------------------------------------------------------------------------- sweep cells
def evaluable(r):
    return ok(r) and num(r.get("evaluable")) == 1


def meets_u(r, c):
    t = CTAGS[c]
    if not evaluable(r) or num(r.get("N_S")) < 1:
        return False
    b = num(r[f"cost_belief_c{t}"])
    return b < num(r[f"cost_all_c{t}"]) and b < num(r[f"cost_never_c{t}"]) and b < num(r[f"cost_age_c{t}"])


def ranking(rows, x):
    nb = sum(1 for r in rows if evaluable(r) and num(r["miss20_belief"]) < num(r[f"miss20_{x}"]))
    nx = sum(1 for r in rows if evaluable(r) and num(r[f"miss20_{x}"]) < num(r["miss20_belief"]))
    cls = "belief" if nb >= COUNT_MIN else (x if nx >= COUNT_MIN else "none")
    return nb, nx, cls


def cell_summary(rows):
    """Criteria and key medians of one cell from its per-realization rows (any number of rows; errors allowed)."""
    built = [r for r in rows if ok(r)]
    ev = [r for r in built if evaluable(r)]
    out = dict(n_realizations=len(rows), n_built=len(built), n_failed=len(rows) - len(built), n_evaluable=len(ev),
               n_refits=int(sum(num(r.get("refit")) == 1 for r in built)))
    out["hatched"] = int(len(ev) < COUNT_MIN)
    out["median_pi_S"] = med([r["pi_S"] for r in built])
    out["material_1pct"] = int(out["median_pi_S"] >= 0.01)
    out["material_5pct"] = int(out["median_pi_S"] >= 0.05)
    for c, t in CTAGS.items():
        n = sum(meets_u(r, c) for r in rows)
        out[f"n_meet_c{t}"] = int(n)
        out[f"U_c{t}"] = int(bool(out["material_1pct"]) and n >= COUNT_MIN)
    for x, _ in COMPARATORS:
        nb, nx, cls = ranking(rows, x)
        out[f"n_belief_lower_miss_{x}"], out[f"n_{x}_lower_miss"], out[f"rank_{x}"] = nb, nx, cls
        out[f"n_belief_higher_auc_{x}"] = sum(1 for r in ev if num(r["auc_belief"]) > num(r[f"auc_{x}"]))
        out[f"n_{x}_higher_auc"] = sum(1 for r in ev if num(r[f"auc_{x}"]) > num(r["auc_belief"]))
        for q in ("miss20", "auc"):
            s = stats([num(r[f"{q}_belief"]) - num(r[f"{q}_{x}"]) for r in ev])
            for k in ("median", "q25", "q75", "min", "max"):
                out[f"{q}_belief_minus_{x}_{k}"] = s[k]
    out["median_q_c050"] = med([r["q_c050"] for r in ev])
    out["selective"] = int(out["median_q_c050"] <= 0.5) if not math.isnan(out["median_q_c050"]) else 0
    out["av_gain_median"] = med([num(r["av_belief"]) - num(r["av_all"]) for r in ev])
    out["vote_gated_minus_allheld_har_median"] = med([num(r["har_vote_gated"]) - num(r["har_vote_allheld"])
                                                      for r in built])
    out["tree_gated_harh_minus_pi_S_abs_median"] = med([abs(num(r["harh_tree_gated"]) - num(r["pi_S"]))
                                                        for r in built])
    out["gate_state_error_lowering_median"] = med([num(r.get("harh_tree_ungated")) - num(r.get("harh_tree_gated"))
                                                   for r in built])
    for k in ("s_held", "kb_delivered", "loss_pool", "run_mean", "har_vote_gated", "har_tree_gated", "harh_tree_gated"):
        out[f"median_{k}"] = med([r.get(k) for r in built])
    return out


def sweep_tables(rows):
    """(one summary row per cell in the cell order, long table of every outcome's statistics)."""
    by = {}
    for r in rows:
        by.setdefault(r["cell"], []).append(r)
    cells, long = [], []
    skip = {"cell", "family", "seed", "order", "error", "ell", "lb"}
    for cid in sorted(by, key=lambda c: paths.CELLS[c]["order"]):
        rr = by[cid]
        c = paths.CELLS[cid]
        cells.append(dict(cell=cid, family=c["family"], ell=c["ell"], lb=c["lb"], order=c["order"], **cell_summary(rr)))
        keys = sorted({k for r in rr for k in r} - skip)
        for k in keys:
            vals = [r.get(k) for r in rr if ok(r) and (not k.startswith(("auc_", "miss20_", "q_", "m_", "cost_", "av_belief"))
                                                    or evaluable(r))]
            s = stats(vals)
            if s["n"]:
                long.append(dict(cell=cid, order=c["order"], quantity=k, **s))
    return cells, long


# ----------------------------------------------------------------------------- transmitter-side baselines
def channel_realizations(rows, cid):
    """Rows of a channel used by the criteria: anchors over the 30 fresh seeds, subset cells over the sweep seeds."""
    seeds = set(paths.FRESH_SEEDS) if cid in paths.ANCHOR_IDS else set(paths.SWEEP_SEEDS)
    return [r for r in rows if r["cell"] == cid and int(r["seed"]) in seeds]


def complements(rows_b, controller="tree"):
    """Complementarity of the gate and remedy B (rows of B on one channel)."""
    n = 0
    for r in rows_b:
        if ok(r) and num(r[f"har_{controller}_gated"]) <= 0.5 * num(r[f"har_{controller}_ungated"]):
            n += 1
    av = med([num(r[f"av_{controller}_ungated"]) - num(r[f"av_{controller}_gated"]) for r in rows_b if ok(r)])
    return dict(n_halved=n, median_av_cost=av, complementary=int(n >= COUNT_MIN and av <= 0.10))


def dominates(a, b):
    """a dominates b: at least as good on every shared coordinate and strictly better on one (lower is better;
    AV is stored negated)."""
    keys = [k for k in a if k in b and a[k] is not None and b[k] is not None]
    ge = all(a[k] <= b[k] for k in keys)
    gt = any(a[k] < b[k] for k in keys)
    return ge and gt


def pareto(systems):
    """systems: {name: coordinates}; coordinate value None = not compared (infeasible at SF12)."""
    return [s for s in systems if not any(dominates(systems[t], systems[s]) for t in systems if t != s)]


def best_remedy(summary_rows):
    """Remedy with the lowest median state error of the ungated tree (ties: smaller k_max, then list order)."""
    cand = [r for r in summary_rows if r["variant"] in paths.REBUILT_BASELINES]
    order = {b: i for i, b in enumerate(paths.REBUILT_BASELINES)}
    return min(cand, key=lambda r: (r["harh_tree_ungated"], paths.K_MAX[r["variant"]], order[r["variant"]]))["variant"]


def baseline_tables(rows):
    """One summary row per channel x system, with the comparison criteria."""
    out = []
    channels = [c for c in paths.ANCHOR_IDS + paths.SUBSET_IDS if any(r["cell"] == c for r in rows)]
    for cid in channels:
        rr = channel_realizations(rows, cid)
        variants = [v for v in ["base"] + paths.REBUILT_BASELINES + ["rep3c", "chg3c", "tok", "sod1", "sod3"]
                    if any(r["variant"] == v for r in rr)]
        base = {int(r["seed"]): r for r in rr if r["variant"] == "base"}
        summ = {}
        for v in variants:
            rb = [r for r in rr if r["variant"] == v]
            built = [r for r in rb if ok(r)]
            s = dict(cell=cid, variant=v, system=paths.LABEL[v], order=paths.CELLS[cid]["order"],
                     n_realizations=len(rb), n_built=len(built), k_max=paths.K_MAX.get(v.rstrip("c")),
                     max_feasible_sf=airtime.max_feasible_sf(v.rstrip("c")))
            for k in ("delivery_pool", "delivery_whole", "pi_S", "har_tree_ungated", "har_tree_gated",
                      "harh_tree_ungated", "harh_tree_gated", "av_tree_ungated", "av_tree_gated", "har_vote_ungated",
                      "har_vote_gated", "harh_vote_ungated", "harh_vote_gated", "av_vote_gated", "harh_refhold",
                      "loss_pool", "uplinks_mean", "acks_mean", "frames_mean", "har_token") + tuple(
                    f"airtime_sf{sf}" for sf in airtime.SFS):
                s[k] = med([r.get(k) for r in built])
            if v not in ("tok", "sod1", "sod3"):
                s["gate_state_error_lowering_median"] = med(
                    [num(r["harh_tree_ungated"]) - num(r["harh_tree_gated"]) for r in built])
                s["gate_har_removed_median"] = med([num(r["har_tree_ungated"]) - num(r["har_tree_gated"]) for r in built])
                s["gate_av_cost_median"] = med([num(r["av_tree_ungated"]) - num(r["av_tree_gated"]) for r in built])
                s["recovered_share_median"] = med(
                    [1 - num(r["loss_pool"]) / num(base[int(r["seed"])]["loss_pool"]) for r in built
                     if int(r["seed"]) in base and num(base[int(r["seed"])]["loss_pool"]) > 0])
            if v in paths.REBUILT_BASELINES:
                ct, cv = complements(rb, "tree"), complements(rb, "vote")
                s.update(n_halved_tree=ct["n_halved"], av_cost_tree=ct["median_av_cost"],
                         complementary_tree=ct["complementary"], n_halved_vote=cv["n_halved"],
                         av_cost_vote=cv["median_av_cost"], complementary_vote=cv["complementary"])
            summ[v] = s
        b0 = summ.get("base")
        for v in paths.REBUILT_BASELINES:
            if v in summ and b0:
                s = summ[v]
                s["alone_le_gate_tree"] = int(s["har_tree_ungated"] <= b0["har_tree_gated"])
                s["alone_le_gate_vote"] = int(s["har_vote_ungated"] <= b0["har_vote_gated"])
        systems = {}
        for v in ["base"] + [b for b in paths.REBUILT_BASELINES if b in summ]:
            s = summ[v]
            sf12 = s["airtime_sf12"] if 12 in airtime.feasible_sfs(v) else None
            for ctl in ("ungated", "gated"):
                systems[f"{paths.LABEL[v]} / {ctl} tree"] = dict(
                    har=s[f"har_tree_{ctl}"], harh=s[f"harh_tree_{ctl}"], neg_av=-s[f"av_tree_{ctl}"],
                    air7=s["airtime_sf7"], air12=sf12)
        front = pareto(systems)
        if summ:
            best = best_remedy(list(summ.values()))
            for s in summ.values():
                s["pareto_systems"] = " | ".join(front)
                s["best_remedy"] = best
        out += list(summ.values())
    return out


def published_rows(rows):
    """Marked rows: the published realization (seed 42) of the two anchors."""
    return [r for r in rows if r["cell"] in paths.ANCHOR_IDS and int(r["seed"]) == paths.PUBLISHED_SEED]


# ----------------------------------------------------------------------------- fixed readings
def _list(ids):
    return ", ".join(ids) if ids else "none"


def readings_s1(class_rows):
    def m(cell, cfg, key):
        return med([r[key] for r in class_rows if r["cell"] == cell and r["config"] == cfg
                    and int(r["seed"]) in paths.FRESH_SEEDS])
    b, c = "A-burst", "A-chronic"
    va, ta = "Class A at the node, 5-NN vote", "Class A at the node, tree"
    vg, tg, node = "local bus, 5-NN vote, gated", "local bus, tree, gated", "tree on the node"
    return ("With the actuators behind a Class A device at the sensor node, a command could reach them after "
            f"{pct(m(b, ta, 'command_share'))}% of slots in burst and {pct(m(c, ta, 'command_share'))}% in chronic; the "
            f"state error was {pct(m(b, va, 'state_error'))}% (5-NN vote) and {pct(m(b, ta, 'state_error'))}% (tree) in "
            f"burst and {pct(m(c, va, 'state_error'))}% and {pct(m(c, ta, 'state_error'))}% in chronic, against "
            f"{pct(m(b, node, 'state_error'))}% and {pct(m(c, node, 'state_error'))}% for a tree on the node, and against "
            f"{pct(m(b, vg, 'state_error'))}% / {pct(m(b, tg, 'state_error'))}% (burst) and "
            f"{pct(m(c, vg, 'state_error'))}% / {pct(m(c, tg, 'state_error'))}% (chronic) for the vote and the tree "
            "behind the gate with actuators at the controller site. The downlink was erased with the uplink's "
            "probability, which is conservative for a gateway transmitter.")


def readings_s2(cells, cut_cells=()):
    """cells: summary rows of the sweep channels and the two anchors (cell order); cut_cells: sweep cells removed by
    the compute cut (no realizations; listed in S2.7)."""
    ch = [c for c in cells if c["family"] != "A"]
    usable = [c for c in ch if not c["hatched"]]
    anc = {c["cell"]: c for c in cells if c["family"] == "A"}
    n_ch = len(ch)
    L = []
    pis = [c["median_pi_S"] for c in usable]
    x1 = sum(c["material_1pct"] for c in usable)
    x5 = sum(c["material_5pct"] for c in usable)
    nO = sum(c["family"] == "O" for c in ch)
    nP = sum(c["family"] == "P" for c in ch)
    nM = sum(c["family"] == "M" for c in ch)
    s = (f"S2.1 Over {nO} Gilbert-Elliott channels with near-total loss in the bad state (stationary loss 5 to 95%, mean "
         f"bad-state sojourn 1 to 100 slots), {nP} with 60% loss in the bad state (stationary loss 30 and 45%, sojourn 5 "
         f"to 100 slots) and {nM} memoryless channels (5 to 95%), 30 realizations each, decision-stale readings were a "
         f"median of {pct(min(pis) if pis else math.nan)}% to {pct(max(pis) if pis else math.nan)}% of slots across "
         f"channels; they exceeded 1% of slots in {x1} of {n_ch} channels and 5% in {x5}.")
    if x5 == 0:
        s += " No channel of the grid made more than 5% of slots decision-stale."
    L.append(s)

    met = [c for c in usable if c["U_c050"]]
    fam = lambda f: [c["cell"] for c in met if c["family"] == f]
    m_loss = [f"{100 * c['ell']:.0f}%" for c in met if c["family"] == "M"]
    x10 = sum(c["U_c100"] for c in usable)
    x03 = sum(c["U_c030"] for c in usable)
    if not met:
        s = ("S2.2 In no channel of the grid did the belief gate meet the pre-declared usefulness criterion; its "
             "selective advantage is not claimed beyond the published chronic regime.")
    else:
        s = (f"S2.2 The belief gate met the pre-declared usefulness criterion in {len(met)} of {n_ch} channels: family O: "
             f"{_list(fam('O'))}; family P: {_list(fam('P'))}; family M: {_list(m_loss)}.")
    s += f" At c = 0.10 / 0.03, each with its own cost ratio, it was met in {x10} / {x03} channels."
    ab, ac = anc.get("A-burst"), anc.get("A-chronic")
    either = ac is not None and not ac["U_c050"]
    if either:
        s += (" The criterion was not met on the chronic anchor either; the selective advantage of Section VII-B is a "
              "property of the published realization.")
    if ab is not None and ac is not None:
        s += (f" The burst anchor {'met' if ab['U_c050'] else 'did not meet'} it, the chronic anchor "
              f"{'met' if ac['U_c050'] else 'did not meet'} it.")
    L.append(s)
    if either:
        L.append(consistency('"not met on the chronic anchor either" presumes that no channel of the grid met it',
                             f"met in {len(met)} of {n_ch} channels", len(met) == 0))

    y = [c for c in usable if c["rank_age"] == "belief"]
    z = [c for c in usable if c["rank_age"] == "age"]
    s = (f"S2.3 The belief ranked decision-stale readings better than the age in {len(y)} channels and the age better "
         f"than the belief in {len(z)} channels (lower miss with 20% of held readings flagged in at least 24 of 30 "
         "realizations).")
    if z:
        long_sojourn = sum(1 for c in z if c["lb"] is not None and not _isnan(c["lb"]) and c["lb"] >= 20)
        s += (f" Where the age ranked better ({_list([c['cell'] for c in z])}), the belief is not recommended; these are "
              f"{'mostly' if long_sojourn > len(z) / 2 else 'not mostly'} channels with bad-state sojourns of at least 20 "
              "slots.")
    y2 = sum(c["rank_e2"] == "belief" for c in usable)
    z2 = [c for c in usable if c["rank_e2"] == "e2"]
    y7 = sum(c["rank_e7"] == "belief" for c in usable)
    z7 = [c for c in usable if c["rank_e7"] == "e7"]
    s += (f" Against E2 the belief ranked better in {y2} channels and E2 better in {len(z2)}; against the logistic "
          f"regression E7, {y7} and {len(z7)}.")
    if z2 or z7:
        cells_x = [c["cell"] for c in usable if c in z2 or c in z7]
        s += (f" Where E2 or E7 ranked better ({_list(cells_x)}), a simpler learned or horizon-based detector is "
              "preferable to the belief.")
    L.append(s)

    mat = [c for c in usable if c["material_1pct"]]
    av = [c["av_gain_median"] for c in mat]
    hv = [c["vote_gated_minus_allheld_har_median"] for c in mat]
    nsel = sum(1 for c in mat if not c["selective"])
    L.append("S2.4 Where decision-stale readings exceeded 1% of slots, the belief gate kept a median "
             f"{_rng_pts(av)} points more readings actionable than withholding every held reading, and the gated vote "
             f"issued {_rng_pts(hv)} points more wrong commands than under that rule. Selectivity: The gate flagged more "
             f"than half of the held readings in {nsel} of these channels, where it is close to withholding every held "
             "reading.")
    L.append(_sign_check('"more readings actionable" presumes that every per-cell median availability gain is >= 0',
                         av, "smallest median gain"))
    L.append(_sign_check('"more wrong commands" presumes that every per-cell median of HAR(gated vote) - '
                         'HAR(vote behind flag-all-held) is >= 0', hv, "smallest median difference"))
    e = max((c["tree_gated_harh_minus_pi_S_abs_median"] for c in usable), default=math.nan)
    L.append(f"S2.5 In every channel the hold-state error of the gated tree differed from the decision-stale share by at "
             f"most {pts(e).lstrip('+')} points: the gate changes issued commands, not the plant state.")
    lw = [c["gate_state_error_lowering_median"] for c in usable
          if not _isnan(c.get("gate_state_error_lowering_median"))]
    big = [c["cell"] for c in usable if not _isnan(c.get("gate_state_error_lowering_median"))
           and abs(c["gate_state_error_lowering_median"]) > SMALL]
    lmax = max((abs(v) for v in lw), default=math.nan)
    holds = None if _isnan(e) and not lw else ((_isnan(e) or e <= SMALL) and not big)
    L.append(consistency('"not the plant state" presumes e <= 0.50 points and a median change of the tree\'s state '
                         'error by the gate of at most 0.50 points in every channel',
                         f"e = {pts(e).lstrip('+')} points, largest |median change by the gate| = "
                         f"{pts(lmax).lstrip('+')} points (channels above 0.50: {_list(big)})", holds))
    by = {c["cell"]: c for c in cells}
    near = ["O(0.60, 2)", "O(0.60, 3)", "M(0.60)", "P(0.45, 100)"]
    g = lambda cid, k: by[cid][k] if cid in by else math.nan
    L.append("S2.6 (supplement) The channels nearest to chronic, O(0.60, 2), O(0.60, 3) and M(0.60) in loss rate and mean "
             "loss run and P(0.45, 100) in bad-state loss and sojourn, gave decision-stale shares of "
             + ", ".join(f"{pct(g(c, 'median_pi_S'))}%" for c in near[:3]) + f" and {pct(g(near[3], 'median_pi_S'))}% "
             "and paired belief-minus-age differences in miss of "
             + ", ".join(pts(g(c, "miss20_belief_minus_age_median")) for c in near)
             + f" points, against {pct(g('A-chronic', 'median_pi_S'))}% and "
             f"{pts(g('A-chronic', 'miss20_belief_minus_age_median'))} points on the chronic anchor with the same seeds.")
    allc = ch + [c for c in cells if c["family"] == "A"]
    r = sum(c["n_refits"] for c in allc)
    nreal = sum(c["n_realizations"] for c in allc)
    rc = [f"{c['cell']}: {c['n_refits']}" for c in allc if c["n_refits"]]
    fc = [f"{c['cell']}: {c['n_failed']}" for c in allc if c["n_failed"]]
    hc = [c["cell"] for c in allc if c["hatched"]] + [f"{c} (cut)" for c in cut_cells]
    L.append(f"S2.7 The calibration check triggered its single refit in {r} of {nreal:,} realizations ({_list(rc)}); "
             f"{sum(c['n_failed'] for c in allc)} builds failed ({_list(fc)}), and {len(hc)} cells had fewer than 24 "
             f"detector-evaluable realizations ({_list(hc)}).")
    kb = [c["median_kb_delivered"] for c in allc if not _isnan(c["median_kb_delivered"])]
    L.append("S2.8 The sweep replays one greenhouse open loop at five-minute sampling; it characterizes the channel "
             "dependence of the findings, not other plants. Each realization refits the estimator on its own delivered "
             "history, so high-loss cells also have a thinner knowledge base (median "
             f"{min(kb):,.0f} to {max(kb):,.0f} delivered knowledge-base readings)." if kb else
             "S2.8 The sweep replays one greenhouse open loop at five-minute sampling; it characterizes the channel "
             "dependence of the findings, not other plants.")
    return L


def _isnan(v):
    return v is None or (isinstance(v, float) and math.isnan(v))


def _sign_check(presumes, values, what):
    v = [x for x in values if not _isnan(x)]
    if not v:
        return consistency(presumes, "no values", None)
    return consistency(presumes, f"{what} {100 * min(v):+.2f} points", min(v) >= 0)


def _rng_pts(v):
    v = [x for x in v if not _isnan(x)]
    return "n/a" if not v else f"{100 * min(v):.2f} to {100 * max(v):.2f}"


def _sf_text(v):
    x = airtime.max_feasible_sf(v.rstrip("c"))
    return f"feasible at SF <= {x}" if x else "feasible at no SF"


def readings_s3(summary, published):
    """summary: rows of baseline_tables; published: seed-42 rows of the anchors (marked rows)."""
    by = {}
    for s in summary:
        by.setdefault(s["cell"], {})[s["variant"]] = s
    L = []
    for cid in [c for c in paths.ANCHOR_IDS + paths.SUBSET_IDS if c in by]:
        S = by[cid]
        b0 = S["base"]
        best = b0["best_remedy"]
        sb = S[best]
        low = [v for v in ["base"] + paths.REBUILT_BASELINES if v in S
               and S[v].get("gate_state_error_lowering_median", math.nan) > 0.005]
        e = max((abs(S[v]["gate_state_error_lowering_median"]) for v in ["base"] + paths.REBUILT_BASELINES if v in S),
                default=math.nan)
        L.append(f"### {cid}")
        s = (f"S3.0 Transmitter-side remedies lowered the state error from {pct(b0['harh_tree_ungated'])}% (no remedy) to "
             f"{pct(sb['harh_tree_ungated'])}% ({paths.LABEL[best]}, {_sf_text(best)}); ")
        c0 = consistency('"lowered" presumes that the best remedy\'s state error is below the no-remedy state error',
                         f"{pct(sb['harh_tree_ungated'])}% against {pct(b0['harh_tree_ungated'])}%",
                         _lt(sb["harh_tree_ungated"], b0["harh_tree_ungated"]))
        if low:
            s += ("the receiver-side gate lowered it by "
                  + ", ".join(f"{100 * S[v]['gate_state_error_lowering_median']:.2f}" for v in low)
                  + f" points on {cid} ({', '.join(paths.LABEL[v] for v in low)}).")
        else:
            s += f"no receiver-side gate lowers it (the gated tree's state error differed from the ungated tree's by {100 * e:.2f} points)."
        L.append(s)
        L.append(c0)
        for v in paths.REBUILT_BASELINES:
            if v not in S:
                continue
            x = S[v]
            sf12 = (f"{x['airtime_sf12']:.1f} s at SF12" if 12 in airtime.feasible_sfs(v) else "not feasible at SF12")
            top = airtime.max_feasible_sf(v)
            share = 100 * x[f"airtime_sf{top}"] / airtime.DAILY_BUDGET_S
            name = f"{paths.LABEL[v]} ({_sf_text(v)})"
            L.append(f"S3.1 On {cid}, {name} raised the delivery ratio from "
                     f"{pct(b0['delivery_pool'])}% to {pct(x['delivery_pool'])}% and lowered decision-stale readings from "
                     f"{pct(b0['pi_S'])}% to {pct(x['pi_S'])}% of slots, at {x['uplinks_mean'] / b0['uplinks_mean']:.2f} "
                     f"times the uplink airtime ({x['airtime_sf7']:.1f} s per day at SF7, {sf12}, {share:.1f}% of a 1% "
                     f"duty cycle at SF{top}).")
            up, dn = _lt(b0["delivery_pool"], x["delivery_pool"]), _lt(x["pi_S"], b0["pi_S"])
            L.append(consistency('"raised the delivery ratio" and "lowered decision-stale readings" presume a higher '
                                 'delivery ratio and a lower decision-stale share than without a remedy',
                                 f"delivery {pct(b0['delivery_pool'])}% -> {pct(x['delivery_pool'])}%, decision-stale "
                                 f"{pct(b0['pi_S'])}% -> {pct(x['pi_S'])}%",
                                 None if up is None or dn is None else (up and dn)))
            removed = x["gate_har_removed_median"]
            if x["complementary_tree"]:
                L.append(f"S3.2 Once {name} is used, the gate still removes {100 * removed:.2f} "
                         f"points of wrong commands (tree {pct(x['har_tree_ungated'])}% -> {pct(x['har_tree_gated'])}%) at "
                         f"{100 * x['gate_av_cost_median']:.2f} points of availability, so the two remedies are "
                         "complementary on this channel.")
                L.append(consistency('"still removes" presumes a positive median of removed wrong commands',
                                     f"{100 * removed:+.2f} points", None if _isnan(removed) else removed > 0))
            else:
                L.append(f"S3.2 Once {name} is used, the gate removes {100 * removed:.2f} "
                         f"points of wrong commands at {100 * x['gate_av_cost_median']:.2f} points of availability; its "
                         f"value is confined to links where {paths.LABEL[v]} is not feasible (SF > {top}) or not available.")
                L.append(consistency('"removes" presumes a median of removed wrong commands >= 0',
                                     f"{100 * removed:+.2f} points", None if _isnan(removed) else removed >= 0))
            L.append(f"S3.2 (reported row) {name} alone issued {pct(x['har_tree_ungated'])}% wrong commands at "
                     f"100% availability, against {pct(b0['har_tree_gated'])}% at {pct(b0['av_tree_gated'])}% availability "
                     "for the belief gate without a remedy.")
            L.append(f"S3.3 With {name} and the belief gate together, the tree issued {pct(x['har_tree_gated'])}% "
                     f"wrong commands at {pct(x['av_tree_gated'])}% availability with a state error of "
                     f"{pct(x['harh_tree_gated'])}%; the vote {pct(x['har_vote_gated'])}% at {pct(x['av_vote_gated'])}% "
                     f"availability with a state error of {pct(x['harh_vote_gated'])}%.")
        L.append(f"S3.3 On {cid} the systems not dominated on wrong commands, state error, availability and airtime were "
                 f"{_pareto_text(b0['pareto_systems'])}.")
        if "sod3" in S and "tok" in S:
            L.append("S3.6 (supplement) Sending the decision only when it changes (three copies, hourly heartbeat; "
                     f"feasible at SF <= 11) used {100 * S['sod3']['frames_mean'] / S['tok']['frames_mean']:.1f}% of the "
                     f"airtime of one token frame per slot and left the copied decision wrong on "
                     f"{pct(S['sod3']['har_token'])}% of slots, against {pct(S['tok']['har_token'])}% with one token frame "
                     "per slot.")
    g = lambda cid, v, k: by.get(cid, {}).get(v, {}).get(k, math.nan)
    L.append("### Across channels")
    L.append("S3.4 Repetition within a slot recovered "
             f"{pct(g('M(0.60)', 'rep3', 'recovered_share_median'))}% of the lost slots under memoryless loss at 60% and "
             f"{pct(g('O(0.30, 10)', 'rep3', 'recovered_share_median'))}% and "
             f"{pct(g('O(0.20, 50)', 'rep3', 'recovered_share_median'))}% on the outage channels O(0.30, 10) and "
             "O(0.20, 50), assuming that copies, at least 5 s apart at SF7 and 132 s at SF12, are lost independently "
             "given the channel state; with fully correlated copies it recovers none. A slot-level loss record cannot "
             "tell which applies. With the drawn per-slot erasure probability shared by the copies, three copies on the "
             f"chronic anchor lowered decision-stale readings to {pct(g('A-chronic', 'rep3c', 'pi_S'))}% instead of "
             f"{pct(g('A-chronic', 'rep3', 'pi_S'))}%.")
    main = [c for c in paths.MAIN_TABLE_IDS if c in by]
    comp = {c: bool(by[c][by[c]["base"]["best_remedy"]]["complementary_tree"]) for c in main}
    if main and all(comp.values()):
        s = ("S3.5 On every channel tested the gate still removed wrong commands on top of the best feasible "
             "transmitter-side remedy; the two are complementary.")
    elif main and not any(comp.values()):
        q = [1 - by[c]["base"]["av_tree_gated"] for c in main]
        lowered = [v for v in paths.REBUILT_BASELINES
                   if all(v in by[c] and by[c][v]["harh_tree_ungated"] < by[c]["base"]["harh_tree_ungated"] for c in main)]
        rem = ("every remedy" if len(lowered) == len(paths.REBUILT_BASELINES)
               else "remedies " + _list([paths.LABEL[v] for v in lowered]))
        x = min(airtime.max_feasible_sf(by[c]["base"]["best_remedy"]) for c in main)
        s = (f"S3.5 No transmitter-side remedy alone reached the wrong-issued-command rate of the gate, which withholds "
             f"{_rng_pct(q)}% of commands to get there; {rem} lowered the state error, which the gate does not. Once a "
             "feasible remedy is used, the gate adds little: it is presented as a complement for links where repetition "
             f"or acknowledgements are not feasible (SF > {x}), not as an alternative to link-layer reliability.")
    else:
        s = (f"S3.5 The gate complemented the best feasible remedy on {_list([c for c in main if comp[c]])} and not on "
             f"{_list([c for c in main if not comp[c]])}.")
    L.append(s + " The paper does not claim the gate as an alternative to link-layer reliability.")
    if main and not any(comp.values()):
        L += s35_none_checks(by, main, lowered)
    L.append("S3.7 Under the hold-state accounting the transmitter-side remedies are the ones that change the state error; "
             "the gate changes which commands are issued.")
    L.append(s37_check(by, [c for c in paths.ANCHOR_IDS + paths.SUBSET_IDS if c in by]))
    for r in published:
        L.append(f"(marked row) {r['cell']}, published realization, {paths.LABEL[r['variant']]}: pi_S {pct(r['pi_S'])}%, "
                 f"tree HAR {pct(r['har_tree_ungated'])}% / gated {pct(r['har_tree_gated'])}%, state error "
                 f"{pct(r['harh_tree_ungated'])}%.")
    return L


def _lt(a, b):
    """a < b, None if either is missing."""
    return None if _isnan(a) or _isnan(b) else bool(a < b)


def _gate_lowering(S):
    """{system: median lowering of the tree's state error by the gate} on one channel (no remedy and each remedy)."""
    return {v: S[v]["gate_state_error_lowering_median"] for v in ["base"] + paths.REBUILT_BASELINES
            if v in S and not _isnan(S[v].get("gate_state_error_lowering_median"))}


def _pareto_text(systems):
    """The Pareto list with the feasible SF range after each system's remedy."""
    inv = {paths.LABEL[v]: v for v in ["base"] + paths.REBUILT_BASELINES}
    out = []
    for item in str(systems).split(" | "):
        lab, sep, ctl = item.partition(" / ")
        out.append(f"{lab} ({_sf_text(inv[lab])}){sep}{ctl}" if lab in inv else item)
    return ", ".join(out)


def s35_none_checks(by, main, lowered):
    """Consistency lines for the clauses of the S3.5 "complements on none" sentence."""
    reached = [f"{c}: {paths.LABEL[v]}" for c in main for v in paths.REBUILT_BASELINES
               if v in by[c] and num(by[c][v].get("alone_le_gate_tree")) == 1]
    L = [consistency('"No transmitter-side remedy alone reached the wrong-issued-command rate of the gate" presumes '
                     'that no remedy\'s ungated tree has a median HAR at or below the gated tree without a remedy on the '
                     'four channels', f"remedies that reached it: {_list(reached)}", not reached)]
    big = [f"{c}: {paths.LABEL[v]} {100 * w:+.2f}" for c in main for v, w in _gate_lowering(by[c]).items()
           if w > SMALL]
    L.append(consistency('"... lowered the state error, which the gate does not" presumes at least one remedy '
                         'that lowers it on all four channels and a median lowering by the gate of at most 0.50 points '
                         'on each', f"remedies lowering it on all four: "
                         f"{_list([paths.LABEL[v] for v in lowered])}; gate lowering above 0.50 points: {_list(big)}",
                         bool(lowered) and not big))
    halved = []
    for c in main:
        b = by[c][by[c]["base"]["best_remedy"]]
        if num(b.get("n_halved_tree")) >= COUNT_MIN:
            halved.append(f"{c} ({paths.LABEL[by[c]['base']['best_remedy']]}: halved in {int(num(b['n_halved_tree']))}, "
                          f"availability cost {pts(num(b.get('av_cost_tree'))).lstrip('+')} points)")
    L.append(consistency('"the gate adds little" presumes that, with the best remedy, the gate did not halve the tree\'s '
                         'wrong commands in at least 24 realizations on any of the four channels (complementarity failed '
                         'on the halving condition, not only on the availability condition)',
                         f"channels where it halved them: {_list(halved)}", not halved))
    return L


def s37_check(by, channels):
    """Consistency line for S3.7: on every channel some remedy lowers the tree's state error by more than 0.50
    points and the gate lowers it by at most 0.50 points."""
    no_remedy, gate = [], []
    for c in channels:
        S = by[c]
        b0 = S["base"]
        best = S.get(b0.get("best_remedy"), {})
        if not (num(best.get("harh_tree_ungated")) < num(b0["harh_tree_ungated"]) - SMALL):
            no_remedy.append(c)
        gate += [f"{c}: {paths.LABEL[v]} {100 * w:+.2f}" for v, w in _gate_lowering(S).items() if abs(w) > SMALL]
    return consistency("the clause presumes that on every channel the best remedy lowers the tree's state error by "
                       "more than 0.50 points and the gate changes it by at most 0.50 points",
                       f"channels where no remedy lowers it by more than 0.50 points: {_list(no_remedy)}; "
                       f"gate changes above 0.50 points: {_list(gate)}", (not no_remedy and not gate) if channels else None)


def _rng_pct(v):
    v = [x for x in v if not _isnan(x)]
    if not v:
        return "n/a"
    lo, hi = pct(min(v)), pct(max(v))
    return lo if lo == hi else f"{lo} to {hi}"


def readings_s4(channel_rows, fit_rows, union_rows, cells):
    links = [r for r in fit_rows if not str(r["key"]).startswith("simulated-")]
    u_cells = {c["cell"] for c in cells if c["U_c050"] and not c["hatched"] and c["family"] != "A"}
    m = sum(int(r["rssi_at_edge"]) for r in channel_rows)
    n = len(links)
    L = ["S4.1 A LoED link is the reception record of one gateway for one device. A LoRaWAN network server combines the "
         "receptions of every gateway in range, so for a network that receives this gateway's frames a link's loss is an "
         f"upper bound on the device's network-level loss. All {n} links were received by one gateway; {m} of them have a "
         "median RSSI between -109 and -106 dBm, at the edge of its range; the links share that gateway and are not "
         "independent channels."]
    sl = [num(r["ge_stationary_loss"]) for r in links]
    sj = [num(r["ge_mean_bad_sojourn"]) for r in links]
    x = sum(int(r["memoryless"]) for r in links)
    o = sum(bool(r["outside_grid"]) for r in links)
    y = sum(1 for r in links if r["nearest_cell"] in u_cells)
    s = (f"S4.2 A Gilbert-Elliott model fitted to each of the {n} links gives a stationary loss of {pct(min(sl), 1)} to "
         f"{pct(max(sl), 1)}% and a mean bad-state sojourn of {min(sj):.1f} to {max(sj):.1f} slots; on {x} of {n} links "
         "P(loss | loss) exceeds P(loss | delivery) by fewer than 15 points, i.e. they lie near the memoryless family of "
         f"the sweep; {o} lie outside the grid (loss above 95%); and {y} lie nearest to a channel where the belief gate "
         "met the usefulness criterion.")
    burst = [r for r in links if num(r["ge_mean_bad_sojourn"]) >= 20 and num(r["ge_e_b"]) >= 0.90]
    if not burst:
        s += (" No link resembles the burst regime (fitted mean bad-state sojourn >= 20 slots with bad-state loss >= "
              "90%).")
    else:
        s += f" {len(burst)} of {n} links resemble the burst regime ({_list([str(r['key']) for r in burst])})."
    L.append(s)
    none = sum(1 for r in union_rows if int(r["frames_other_gateways"]) == 0)
    dmax = max((abs(num(r["union_minus_single_points"])) for r in union_rows if int(r["frames_other_gateways"]) > 0),
               default=0.0)
    L.append(f"S4.4 LoED cannot give a network-level loss pattern for these devices: {none} of the {len(union_rows)} were "
             f"heard by no other LoED gateway during their link span, and for the other {len(union_rows) - none} a union "
             f"over gateways changes the loss by at most {dmax:.3f} points. For a network that receives this gateway's "
             "frames, the single-gateway loss is an upper bound on the network loss of these devices.")
    return L


def readings_links(summ, n_align, across=None):
    """S4.3 (at the combined analysis): the 21 links, then T3 in the same form; across = links_shift.across_links
    (the median over the 21 links of the per-link median d, reported after the fixed sentences)."""
    need = math.ceil(0.8 * n_align)
    L = ["# Readings: detectors and controllers under shifted real-link patterns", ""]
    for label, rows in (("21 further links", [s for s in summ if not s["t3"]]), ("T3", [s for s in summ if s["t3"]])):
        if not rows:
            continue
        L += [f"## {label}", ""]
        for x, name in COMPARATORS:
            w = [s[f"wins_{x}"] for s in rows]
            yv = sum(1 for v in w if v >= need)
            p = med([s[f"percentile_j0_{x}"] for s in rows])
            gate = "age gate" if x == "age" else name
            L.append(f"S4.3 Over {n_align} cyclic alignments of each link's loss pattern on the sensor series, the belief "
                     f"missed fewer decision-stale readings than the {gate} with 20% of held readings flagged in a median of "
                     f"{med(w):g} of {n_align} alignments per link (range {min(w)} to {max(w)}); on {yv} of {len(rows)} "
                     f"links it did so in at least {need} of {n_align}. The original alignment lay at a median percentile "
                     f"of {p:.0f} among the {n_align}.")
            if yv <= 10 and label != "T3":
                L.append(f"On real links the belief's ranking advantage over {name} depends on how the loss pattern falls "
                         "on the plant's trajectory.")
        for ctl, name in (("vote_gated", "gated vote"), ("tree_gated", "gated tree")):
            parts = []
            for m, mn in (("har", "HAR"), ("harh", "HAR-hold"), ("av", "AV")):
                parts.append(f"{mn} {pct(med([s[f'median_{m}_{ctl}'] for s in rows]))}% (range "
                             f"{pct(min(s[f'min_{m}_{ctl}'] for s in rows))} to {pct(max(s[f'max_{m}_{ctl}'] for s in rows))}%)")
            L.append(f"The {name} over the alignments: " + "; ".join(parts) + ".")
        diffs = [f"{s['key']}: {s['j0_differences']}" for s in rows if s["j0_differences"]]
        notcmp = [s["key"] for s in rows if not s["j0_compared"]]
        if label != "T3" and across:
            for a in across:
                name = {"age": "age gate", "e2": "E2", "e7": "E7"}[a["comparator"]]
                L.append(f"(reported row) Across the {a['n_links']} further links, the median over links of the per-link "
                         f"median d = miss20(belief) - miss20({name}) was {pts(a['median_over_links_of_median_d'])} points "
                         f"({a['n_links_with_median_d']} links with a median; {a['n_links_wins_ge_need']} links with d < 0 "
                         f"in at least {a['need']} of {a['alignments']} alignments).")
        L.append(f"Alignment j = 0 against the opened tables: {len(rows) - len(notcmp)} compared, differences: "
                 f"{_list(diffs)}; not compared: {_list(notcmp)}.")
        L.append("")
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------- driver
def cut_cells():
    """Sweep cells removed by the compute cut recorded in out/pilot.json (none if no cut applies)."""
    import pilot
    import sweep
    doc = pilot.load()
    if doc is None:
        return []
    kept = set(sweep.cells_after_cut(pilot.cut_of(doc)))
    return [c for c in paths.CHANNEL_IDS if c not in kept]


def run():
    out = paths.OUT
    sweep_rows = read_rows(os.path.join(out, "sweep_realizations.csv")) + read_rows(os.path.join(out, "anchors.csv"))
    cells, long = sweep_tables(sweep_rows)
    paths.write_csv(os.path.join(out, "sweep_cells.csv"), cells, sort_keys=["order"])
    paths.write_csv(os.path.join(out, "sweep_stats.csv"), long, sort_keys=["order", "quantity"])
    brows = read_rows(os.path.join(out, "baselines_realizations.csv"))
    bsum = baseline_tables(brows)
    paths.write_csv(os.path.join(out, "baselines_summary.csv"), bsum, sort_keys=["order", "variant"])
    crow = read_rows(os.path.join(out, "classA.csv"))
    L = ["# Fixed readings (Sections VI-VIII), filled from the outputs", "",
         "Medians over realizations: anchors over the 30 fresh realizations (seeds 20261118-20261147; the published "
         "realization is a marked row), sweep cells over the 30 sweep seeds.", "", "## S1", "", readings_s1(crow), "",
         "## S2", ""]
    L += [x + "\n" for x in readings_s2(cells, cut_cells())]
    L += ["## S3", ""] + [x + "\n" for x in readings_s3(bsum, published_rows(brows))]
    L += ["## S4", ""] + [x + "\n" for x in readings_s4(read_rows(os.path.join(out, "links_channel.csv")),
                                                       read_rows(os.path.join(out, "links_gefit.csv")),
                                                       read_rows(os.path.join(out, "links_union_counts.csv")), cells)]
    L += ["S4.3 is computed by the links-shift step (out_links/readings_links.md)."]
    paths.write_text(os.path.join(out, "readings.md"), "\n".join(L) + "\n")
    return cells, bsum
