"""family.py - the test family over the qualifying links and the fixed sentences.

Family R-L (Holm within the family, alpha 0.05, three members), tested only with >= 6 qualifying links:
  d_L = miss20(belief) - miss20(comparator), comparator in {age gate, E2, E7}, one value per qualifying link;
  exact two-sided sign test (binomial, p = 1/2), links with d_L = 0 dropped.
Printed with each member: links with d < 0 / d > 0 / ties, median and range of d, Wilcoxon signed-rank p (zeros
dropped; descriptive, no decision).  Sensitivity: one link per device (the link with the lowest key), same tests.
The links share gateways and a reporting period; they are treated as units.
With fewer than 6 qualifying links only the per-link values are given.
"""
import numpy as np
from scipy import stats

import common
from score import holm      # Holm step-down adjustment of the study package


def sign_test(d):
    """Exact two-sided sign test of median d = 0; ties (d == 0) dropped.  Returns counts and p."""
    d = np.asarray(d, float)
    neg, pos = int((d < 0).sum()), int((d > 0).sum())
    ties = int(len(d) - neg - pos)
    n = neg + pos
    p = float(stats.binomtest(neg, n, 0.5, alternative="two-sided").pvalue) if n else 1.0
    return dict(n_negative=neg, n_positive=pos, n_ties=ties, n_used=n, p=p)


def wilcoxon_p(d):
    d = np.asarray(d, float)
    if (d != 0).sum() == 0:
        return None
    return float(stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)


def member(name, d):
    d = np.asarray(d, float)
    out = dict(comparator=name, n_links=int(len(d)), **sign_test(d), wilcoxon_p=wilcoxon_p(d),
               median_d=float(np.median(d)) if len(d) else None, min_d=float(d.min()) if len(d) else None,
               max_d=float(d.max()) if len(d) else None)
    return out


def one_per_device(rows):
    """For each device, the link with the lowest key."""
    best = {}
    for r in sorted(rows, key=lambda r: r["key"]):
        best.setdefault(r["device"], r)
    return sorted(best.values(), key=lambda r: r["key"])


def test_family(rows):
    """rows: dicts with key, device, qualifies, built, d (dict comparator -> d_L as a share).  Returns the family."""
    q = [r for r in rows if r["built"] and r["qualifies"]]
    names = [c for c, _ in common.COMPARATORS]

    def run(sub):
        if len(sub) < common.FAMILY_MIN_LINKS:
            return dict(tested=False, n_links=len(sub), keys=[r["key"] for r in sub],
                        note=f"fewer than {common.FAMILY_MIN_LINKS} qualifying links: per-link values only")
        mem = [member(c, [r["d"][c] for r in sub]) for c in names]
        for m, a in zip(mem, holm([m["p"] for m in mem])):
            m["p_holm"] = a
            m["reject_at_alpha"] = bool(a < common.ALPHA)
        return dict(tested=True, n_links=len(sub), keys=[r["key"] for r in sub], members=mem)
    return dict(main=run(q), sensitivity_one_link_per_device=run(one_per_device(q)),
                n_rows=len(rows), n_built=sum(r["built"] for r in rows), n_qualifying=len(q),
                note="links share gateways and a reporting period and are treated as units")


def pts(v):
    return f"{100 * v:.1f}"


def sentences(fam):
    """The fixed sentences, filled with the results (reported whatever the outcome)."""
    out = []
    main = fam["main"]
    N = main["n_links"]
    if main["tested"]:
        by = {m["comparator"]: m for m in main["members"]}
        for c, _ in common.COMPARATORS:
            m = by[c]
            out.append(f"Over the {N} qualifying LoED links that meet the stated rule (all such links, not a selection), "
                       f"the belief missed fewer decision-stale readings than {'the age gate' if c == 'age gate' else c} "
                       f"at a matched 20% flag rate on {m['n_negative']} of {N} links (median difference "
                       f"{pts(m['median_d'])} points, range {pts(m['min_d'])} to {pts(m['max_d'])}); sign test, "
                       f"Holm-adjusted p = {m['p_holm']:.3g}.")
        a = by["age gate"]
        if a["p_holm"] >= common.ALPHA or a["n_negative"] <= N / 2:
            out.append("On further real links the belief's ranking advantage over the age gate did not hold "
                       "consistently.")
        e7 = by["E7"]
        e7_for_belief = e7["p_holm"] < common.ALPHA and e7["n_negative"] > e7["n_positive"]
        if not e7_for_belief:
            out.append("On real links the belief is on a par with the logistic baseline trained on "
                       "the same pairs (closed form, two selected constants, one monotone calibration).")
    else:
        out.append(f"Only {N} LoED links qualify (fewer than {common.FAMILY_MIN_LINKS}); the family is not tested and "
                   "per-link values are given.")
    out.append("The links come from one public dataset of nine urban gateways (London, 2019-2020); they are replayed "
               "slot for slot on the greenhouse sensor series and are not greenhouse links.")
    out.append("The further real links are all links that meet the stated rule; the rule was fixed before any "
               "detector output on them was computed.")
    return out
