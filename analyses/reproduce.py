"""Reproduces the detector figures of Section VII-B and of the additional tables that rest on fresh loss realisations,
on the margin alone, on the age scaled by the local variance and on E7 with untransformed features, and compares
each one with the value reported in the paper or in results/additional_results.md.

    python reproduce.py [--out DIR] [--processes N]

Definitions
  fresh realisations   first set: seeds 20261118 .. 20261217 (100); second set: seeds 7110001 .. 7110100 (100);
                       "200 fresh realizations" = both sets; "100" = the first set; "30" (E7) = seeds 7110001 .. 7110030
  held readings        pool slots (from slot 22,752 on) with age k > 0; decision-stale = stratum S
  AUC                  Mann-Whitney AUC of a score on held readings, target decision-stale, ties counted one half
  miss at 20 %         share of decision-stale readings not flagged when the top 20 % of held readings by the score
                       are flagged (ties split by linear interpolation)
  "belief beats X"     higher AUC (strictly) or lower miss at 20 % (strictly) in the same realisation
  gap                  miss at 20 % of the age gate minus that of the belief
  percentile           share of fresh realisations with a strictly smaller value than the published one
  margin alone         belief with the age fixed to one slot (runner/estimator.margin_only)
  age x local variance k * sum_j s2_j / sigma_g,j^2 (common.age_times_local_variance)
  E7                   runner/estimator.e7_scores (log(1+x) features); untransformed: common.e7_untransformed
Rounding: once, half up, from full precision.
"""
import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402

import numpy as np

import common as K
from realisation_table import load_or_compute, select

CHECKS = []


def check(where, what, printed, value):
    CHECKS.append(dict(where=where, what=what, printed=printed, reproduced=value, match=(str(printed) == str(value))))


def fmt_pct(v):
    """Percentile as printed: no trailing '.0'."""
    s = K.rnd(v, 1)
    return s[:-2] if s.endswith(".0") else s


def med_range(vals, nd):
    a = np.asarray(vals, float)
    return f"{K.rnd(np.median(a), nd)} ({K.rnd(a.min(), nd)}--{K.rnd(a.max(), nd)})"


def wins(rows, q, other, lower_is_better):
    d = np.array([r[f"{q} belief"] - r[f"{q} {other}"] for r in rows])
    return int((d < 0).sum()) if lower_is_better else int((d > 0).sum())


def section_200(rows):
    """Chronic AUC against 200 fresh realisations; burst miss at 20 %; percentiles of the published realisation."""
    seeds = K.FIRST_SET + K.SECOND_SET
    W = "VII-B"
    ch, chp = select(rows, "chronic", seeds), select(rows, "chronic", None)
    a = np.array([r["AUC belief"] for r in ch])
    check(W, "chronic: published belief AUC", "0.936", K.rnd(chp["AUC belief"], 3))
    check(W, "chronic: fresh realisations with a lower belief AUC than the published one", "200 of 200",
          f"{int((a < chp['AUC belief']).sum())} of {len(a)}")
    check(W, "chronic: median belief AUC over the 200", "0.915", K.rnd(np.median(a), 3))
    bu = select(rows, "burst", seeds)
    gap = np.array([r["miss20 age gate"] - r["miss20 belief"] for r in bu])
    check(W, "burst: belief lower miss at 20% than the age gate", "137 of 200", f"{int((gap > 0).sum())} of {len(gap)}")
    check(W, "burst: median gap (age gate minus belief, miss at 20%, points)", "5.6", K.rnd(np.median(gap), 1))

    W = "Loss realizations"
    printed = {"burst": ["32.5", "20", "75", "13", "15.5", "82", "29.5", "84.5", "10"],
               "chronic": ["96.5", "83", "100", "81.5", "4", "22.5", "46.5", "0.5", "45"]}
    stats = [("decision-stale share", lambda r: r["pi_S"]), ("episodes with decision-stale readings", lambda r: r["S_episodes"]),
             ("AUC belief", lambda r: r["AUC belief"]), ("AUC age gate", lambda r: r["AUC age gate"]),
             ("miss at 20% belief", lambda r: r["miss20 belief"]), ("miss at 20% age gate", lambda r: r["miss20 age gate"]),
             ("flag rate of the belief at c = 0.05", lambda r: r["flag005_held"]), ("miss of the belief at c = 0.05", lambda r: r["miss005"]),
             ("belief minus age gate, miss at 20%", lambda r: r["miss20 belief"] - r["miss20 age gate"])]
    for rg in K.REGIMES:
        fr, pub = select(rows, rg, seeds), select(rows, rg, None)
        for (name, f), p in zip(stats, printed[rg]):
            check(W, f"{rg}: percentile among 200, {name}", p, fmt_pct(K.pct_below([f(r) for r in fr], f(pub))))


def section_ablations(rows):
    """Margin alone and age x local variance: published realisation and the 100 fresh realisations."""
    W = "Table (detectors)"
    printed = {("burst", "margin alone"): ("0.800", "0.676 (0.454--0.849)", "52.6", "58.4 (37.4--88.3)"),
               ("burst", "age x local variance"): ("0.834", "0.789 (0.612--0.901)", "31.8", "52.1 (30.7--80.2)"),
               ("chronic", "margin alone"): ("0.924", "0.900 (0.863--0.928)", "12.9", "14.3 (8.3--21.3)"),
               ("chronic", "age x local variance"): ("0.832", "0.822 (0.776--0.857)", "33.1", "33.4 (26.0--40.9)")}
    for (rg, det), (pa, ma, pm, mm) in printed.items():
        fr, pub = select(rows, rg, K.FIRST_SET), select(rows, rg, None)
        check(W, f"{rg}, {det}: AUC, published", pa, K.rnd(pub[f"AUC {det}"], 3))
        check(W, f"{rg}, {det}: AUC, median (range) over 100", ma, med_range([r[f"AUC {det}"] for r in fr], 3))
        check(W, f"{rg}, {det}: miss at 20%, published", pm, K.rnd(pub[f"miss20 {det}"], 1))
        check(W, f"{rg}, {det}: miss at 20%, median (range) over 100", mm, med_range([r[f"miss20 {det}"] for r in fr], 1))

    W = "VII-B"
    ch, chp = select(rows, "chronic", K.FIRST_SET), select(rows, "chronic", None)
    bu = select(rows, "burst", K.FIRST_SET)
    check(W, "chronic: margin alone AUC, published", "0.924", K.rnd(chp["AUC margin alone"], 3))
    check(W, "chronic: margin alone AUC, median over 100", "0.900", K.rnd(np.median([r["AUC margin alone"] for r in ch]), 3))
    check(W, "chronic: age x local variance AUC, published", "0.832", K.rnd(chp["AUC age x local variance"], 3))
    check(W, "burst: margin alone AUC, median over 100", "0.676", K.rnd(np.median([r["AUC margin alone"] for r in bu]), 3))
    check(W, "burst: belief higher AUC than age x local variance", "60 of 100",
          f"{wins(bu, 'AUC', 'age x local variance', False)} of {len(bu)}")

    W = "Loss realizations"
    printed = {("burst", "margin alone"): ("100", "82"), ("chronic", "margin alone"): ("100", "97"),
               ("burst", "age x local variance"): ("60", "51"), ("chronic", "age x local variance"): ("100", "100")}
    for (rg, det), (pa, pm) in printed.items():
        fr = select(rows, rg, K.FIRST_SET)
        check(W, f"{rg}: belief higher AUC than {det}, of 100", pa, str(wins(fr, "AUC", det, False)))
        check(W, f"{rg}: belief lower miss at 20% than {det}, of 100", pm, str(wins(fr, "miss20", det, True)))


def section_e7(rows):
    """E7 over 30 fresh realisations; E7 with untransformed features on the published realisation."""
    W = "VII-B"
    for rg, p in (("burst", "14"), ("chronic", "0")):
        fr = select(rows, rg, K.E7_SET)
        n = int(sum(r["AUC E7"] > r["AUC belief"] for r in fr))
        check(W, f"{rg}: E7 higher AUC than the belief, of 30 (printed '{'none' if p == '0' else p}')", p, str(n))
    for rg, p, p4 in (("burst", "0.793", "0.8605"), ("chronic", "0.873", "0.9237")):
        pub = select(rows, rg, None)
        check(W, f"{rg}: E7 AUC, published (log(1+x) features)", p4, K.rnd(pub["AUC E7"], 4))
        check(W, f"{rg}: E7 AUC with untransformed features, published", p, K.rnd(pub["AUC E7 untransformed"], 3))
        check(W, f"{rg}: belief AUC, published", {"burst": "0.832", "chronic": "0.936"}[rg], K.rnd(pub["AUC belief"], 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(K.HERE, "results"))
    ap.add_argument("--processes", type=int, default=None)
    a = ap.parse_args()
    rows = load_or_compute(a.out, a.processes)
    for rg in K.REGIMES:
        sel = {(r["h"], r["f"]) for r in rows if r["regime"] == rg}
        print(f"{rg}: selected (h, f) in all realisations: {sorted(sel)}")
    section_200(rows)
    section_ablations(rows)
    section_e7(rows)
    L = ["| where | figure | printed | reproduced | match |", "|---|---|---|---|---|"]
    L += [f"| {c['where']} | {c['what']} | {c['printed']} | {c['reproduced']} | {'yes' if c['match'] else 'NO'} |" for c in CHECKS]
    n_ok = sum(c["match"] for c in CHECKS)
    L += ["", f"{n_ok} of {len(CHECKS)} figures equal to the printed value."]
    md = "\n".join(L) + "\n"
    with open(os.path.join(a.out, "reproduced.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(md)
    with open(os.path.join(a.out, "reproduced.json"), "w", encoding="utf-8") as f:
        json.dump(CHECKS, f, indent=1)
    print(md)
    return 0 if n_ok == len(CHECKS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
