"""Estimator of the second dataset D2-P (AGC 2019 sensors, actuator states from a declared rule), and the
calibration check with its one weighted refit, which applies to every cell.

D2-P keeps steps 1, 3, 4, 7, 8 and 9 of the specified estimator (knowledge base = delivered slots of the first
22,752; global and local variance; self-labelled pairs; (h, f) grid with its tie rule; isotonic map).  What differs:
  belief   r = 1 - P(rule(x_hat + e, hour) = rule(x_hat, hour)), e ~ N(0, diag(s2 k)), computed exactly as a sum over
           the cells formed by the declared thresholds (no margin is needed);
  pairs    outcome of (i, i + m) = rule(x_i, hour of i + m) differs from rule(x_{i+m}, hour of i + m); the belief of
           the pair uses the hour of i + m; a held reading uses the current hour;
  check    on the pairs with m <= 3: unweighted mean of g minus the outcome rate; above 0.03 in absolute value, (h, f) is
           selected again by the weighted self-AUC and the isotonic map is refitted with pair weights
           w(m) = p_KB(m) / p_pairs(m) (p_KB = ages of the held slots of the knowledge-base period, from the first
           delivery on, ages above 30 counted as 30; an age without held slot gives weight 0); no second check.
Nothing here reads an evaluation slot: every fit uses knowledge-base pairs only.
"""
import itertools

import numpy as np
from scipy.special import ndtr
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

import estimator as est
from config import H_GRID, F_GRID, M_MAX

# ----------------------------------------------------------------------------- the declared rule
# signal order of the D2-P series: Tair, Rhair, CO2air, Iglob, Tout, Windsp
J_T, J_RH, J_CO2, J_I, J_TOUT, J_W = range(6)
ACT_NAMES = ["Vent", "Heat", "Lamp"]


def setpoint(hour):
    """Air-temperature set point Th: 21 C before 08:00, 24 C from 08:00 to 17:59, 17 C from 18:00."""
    hour = np.asarray(hour)
    return np.where(hour >= 18, 17.0, np.where(hour < 8, 21.0, 24.0))


def rule(X, hour):
    """The declared rule.  Vent ON iff (Tair > Th + 1.5 or (RH > 88 and Tout > 5)) and wind < 10;
    Heat ON iff Tair < Th or (RH > 90 and Tair < Th + 2); Lamp ON iff hour < 18 and radiation < 250.
    Returns an (n, 3) int array (1 = ON)."""
    X = np.asarray(X, float)
    hour = np.asarray(hour)
    T, RH, I, To, W = X[:, J_T], X[:, J_RH], X[:, J_I], X[:, J_TOUT], X[:, J_W]
    Th = setpoint(hour)
    return np.column_stack([((T > Th + 1.5) | ((RH > 88) & (To > 5))) & (W < 10),
                            (T < Th) | ((RH > 90) & (T < Th + 2)),
                            (hour < 18) & (I < 250)]).astype(int)


def cuts(hour):
    """Declared thresholds per signal (hour-dependent for the air temperature), ascending: {signal: (n, c) array}."""
    hour = np.asarray(hour)
    n = len(hour)
    Th = setpoint(hour)
    c = lambda v: np.full(n, float(v))
    return {J_T: np.column_stack([Th, Th + 1.5, Th + 2.0]), J_RH: np.column_stack([c(88), c(90)]),
            J_I: np.column_stack([c(250)]), J_TOUT: np.column_stack([c(5)]), J_W: np.column_stack([c(10)])}


def _hour_group(hour):
    """The rule depends on the hour only through these three groups (set point and lamp window)."""
    hour = np.asarray(hour)
    return np.where(hour >= 18, 2, np.where(hour < 8, 0, 1))


_GROUP_HOUR = {0: 0, 1: 12, 2: 20}


def _cell_table():
    """Decision vector of every threshold cell in every hour group (one interior point per cell)."""
    js = [J_T, J_RH, J_I, J_TOUT, J_W]
    out = {}
    for g, hr in _GROUP_HOUR.items():
        cc = {j: v[0] for j, v in cuts(np.array([hr])).items()}
        reps = {j: np.r_[cc[j][0] - 1, (cc[j][:-1] + cc[j][1:]) / 2, cc[j][-1] + 1] for j in js}
        combos = list(itertools.product(*[range(len(reps[j])) for j in js]))
        X = np.zeros((len(combos), 6))
        for i, cmb in enumerate(combos):
            for j, ci in zip(js, cmb):
                X[i, j] = reps[j][ci]
        out[g] = (combos, rule(X, np.full(len(combos), hr)))
    return js, out


_JS, _TABLE = _cell_table()


def exact_belief(xh, hour, s2k):
    """r = 1 - P(rule(xh + e, hour) = rule(xh, hour)), e ~ N(0, diag(s2k)): exact sum over the 4 x 3 x 2 x 2 x 2 threshold
    cells.  xh (n, 6), hour (n,), s2k (n, 6) = variance per signal times the age."""
    xh = np.asarray(xh, float)
    hour = np.asarray(hour)
    n = len(xh)
    sd = np.sqrt(np.asarray(s2k, float))
    base = rule(xh, hour)
    cc = cuts(hour)
    prob = {}
    for j in _JS:
        cdf = ndtr((cc[j] - xh[:, [j]]) / sd[:, [j]])
        prob[j] = np.diff(np.column_stack([np.zeros(n), cdf, np.ones(n)]), axis=1)
    grp = _hour_group(hour)
    same = np.zeros(n)
    for g, (combos, dec) in _TABLE.items():
        m = grp == g
        if not m.any():
            continue
        b = base[m]
        for cmb, dv in zip(combos, dec):
            eq = np.all(b == dv, axis=1)
            if not eq.any():
                continue
            p = np.ones(int(m.sum()))
            for j, ci in zip(_JS, cmb):
                p = p * prob[j][m, ci]
            same[m] += p * eq
    return np.clip(1.0 - same, 0.0, 1.0)


# rule lines as (actuator, signal, threshold function of the hour, +1: the condition is "x > th", -1: "x < th")
_RULE_LINES = [(0, J_T, lambda h: setpoint(h) + 1.5, +1), (0, J_RH, lambda h: np.full(len(h), 88.0), +1),
               (0, J_TOUT, lambda h: np.full(len(h), 5.0), +1), (0, J_W, lambda h: np.full(len(h), 10.0), -1),
               (1, J_T, lambda h: setpoint(h), -1), (1, J_T, lambda h: setpoint(h) + 2.0, -1),
               (1, J_RH, lambda h: np.full(len(h), 90.0), +1), (2, J_I, lambda h: np.full(len(h), 250.0), -1)]


def threshold_margins(xh, hour, relevant=True):
    """eps (n, 3, 6): distance of xh_j to the nearest declared threshold of signal j in the rule of actuator a at the given
    hour (inf where there is none; the lamp threshold counts only before 18:00).  relevant=True: a threshold counts only if
    moving x_j alone just across it changes the decision of actuator a (decision-relevant thresholds)."""
    xh = np.asarray(xh, float)
    hour = np.asarray(hour)
    n = len(xh)
    eps = np.full((n, 3, 6), np.inf)
    base = rule(xh, hour)
    for a, j, thf, cmp in _RULE_LINES:
        th = thf(hour)
        dist = np.abs(xh[:, j] - th)
        ok = np.ones(n, bool) if a != 2 else (hour < 18)
        if relevant:
            on = (xh[:, j] > th) if cmp > 0 else (xh[:, j] < th)
            x2 = xh.copy()
            x2[:, j] = np.where(on, th, th + cmp * 1e-6)
            ok &= rule(x2, hour)[:, a] != base[:, a]
        eps[:, a, j] = np.minimum(eps[:, a, j], np.where(ok, dist, np.inf))
    return eps


# ----------------------------------------------------------------------------- pairs, weights, fit
def pair_outcome(s, hour, I, M):
    J = I + M
    return np.any(rule(s["x"][I], hour[J]) != rule(s["x"][J], hour[J]), axis=1).astype(int)


def kb_age_weights(s, M):
    """w(m) = p_KB(m) / p_pairs(m); p_KB = age distribution of the held slots of the knowledge-base period (from the first
    delivery on; ages above 30 counted as 30).  An age with no held slot gets weight 0."""
    kb_n = s["kb_n"]
    idx = np.arange(kb_n)
    hk = idx[(s["U"][:kb_n] >= 0) & (s["k"][:kb_n] >= 1)]
    ages = np.minimum(s["k"][hk], M_MAX)
    p_kb = np.bincount(ages, minlength=M_MAX + 1)[1:].astype(float)
    p_kb /= p_kb.sum()
    p_pairs = np.bincount(M, minlength=M_MAX + 1)[1:].astype(float)
    p_pairs /= p_pairs.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        w_m = np.where(p_pairs > 0, p_kb / p_pairs, 0.0)
    return w_m[M - 1], dict(n_kb_held=int(len(hk)), mean_age_kb_held=float(s["k"][hk].mean()),
                            min_weight=float(w_m.min()), max_weight=float(w_m.max()),
                            ages_without_held_slot=[int(m) for m in np.flatnonzero(p_kb == 0) + 1])


def select_and_calibrate(cand_r, outcome, weights=None):
    """cand_r: {(h, f): r of the pairs}.  (h, f) = argmax of the (weighted) self-AUC, ties to larger h then larger f;
    isotonic map fitted with the same weights.  Returns (h, f, auc table, iso)."""
    table = []
    for (h, f), rp in cand_r.items():
        table.append(dict(h=h, f=f, self_auc=float(roc_auc_score(outcome, rp, sample_weight=weights))))
    best = sorted(table, key=lambda c: (c["self_auc"], c["h"], c["f"]))[-1]
    iso = IsotonicRegression(increasing=True, y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(cand_r[(best["h"], best["f"])], outcome, sample_weight=weights)
    return best["h"], best["f"], table, iso


def check_on_pairs(iso, r_pairs, outcome, M, m_max=3, limit=0.03):
    sel = M <= m_max
    mg, rate = float(iso.predict(r_pairs[sel]).mean()), float(outcome[sel].mean())
    return dict(m_max=m_max, n_pairs=int(sel.sum()), mean_g=mg, outcome_rate=rate, difference=mg - rate, limit=limit,
                passes=bool(abs(mg - rate) <= limit))


def calibrate_with_check(cand_r, outcome, M, s, limit=0.03):
    """The calibration rule of every cell: unweighted fit, check, at most one weighted refit.  Returns a dict with the
    selected (h, f), the isotonic map in force, both fits and both differences."""
    h0, f0, tab0, iso0 = select_and_calibrate(cand_r, outcome, None)
    chk0 = check_on_pairs(iso0, cand_r[(h0, f0)], outcome, M, limit=limit)
    out = dict(unweighted=dict(h=h0, f=f0, candidates=tab0, check=chk0), refit=None)
    if chk0["passes"]:
        out.update(h=h0, f=f0, iso=iso0, weighted=False)
        return out
    w, winfo = kb_age_weights(s, M)
    h1, f1, tab1, iso1 = select_and_calibrate(cand_r, outcome, w)
    chk1 = check_on_pairs(iso1, cand_r[(h1, f1)], outcome, M, limit=limit)
    out["refit"] = dict(h=h1, f=f1, candidates=tab1, check_after=chk1, weights=winfo,
                        weighted_self_auc=[c["self_auc"] for c in tab1 if (c["h"], c["f"]) == (h1, f1)][0])
    out.update(h=h1, f=f1, iso=iso1, weighted=True)
    return out


def build_estimator_d2(s, hour):
    """D2-P estimator on a derived series s (estimator.derive) with the hour of every slot."""
    n, kb_n = s["n"], s["kb_n"]
    sg2, n_pairs_g = est.global_var(s)
    I, M = est.kb_pairs(s)
    outcome = pair_outcome(s, hour, I, M)
    hJ = hour[I + M]
    cand, sloc = {}, {}
    for h in H_GRID:
        sloc[h] = est.local_var(s, sg2, h)
        for f in F_GRID:
            s2 = np.maximum(sloc[h], f * sg2 + 1e-12)
            cand[(h, f)] = exact_belief(s["x"][I], hJ, s2[I] * M[:, None])
    cal = calibrate_with_check(cand, outcome, M, s)
    h, f = cal["h"], cal["f"]
    s2 = np.maximum(sloc[h], f * sg2 + 1e-12)
    k = s["k"]
    kk = np.where(k >= 1, k, 1).astype(float)
    r = np.where(k >= 1, exact_belief(s["xh"], hour, s2 * kk[:, None]), 0.0)
    g = np.where(k >= 1, cal["iso"].predict(r), 0.0)
    # the unweighted fit, kept for the robustness row (D1 rule applied to D2-P)
    u = cal["unweighted"]
    s2u = np.maximum(sloc[u["h"]], u["f"] * sg2 + 1e-12)
    ru = np.where(k >= 1, exact_belief(s["xh"], hour, s2u * kk[:, None]), 0.0)
    iso_u = IsotonicRegression(increasing=True, y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(cand[(u["h"], u["f"])], outcome)
    gu = np.where(k >= 1, iso_u.predict(ru), 0.0)
    return dict(sg2=sg2, n_pairs_g=n_pairs_g, I=I, M=M, outcome=outcome, cand=cand, cal=cal, h=h, f=f, s2=s2,
                r=r, g=g, r_unweighted=ru, g_unweighted=gu, r_pairs=cand[(h, f)], n_pairs=len(I),
                pair_rate=float(outcome.mean()))


def label_free_flag_rate(s, hour, E, c=0.05):
    """Share of the held slots of the knowledge-base period that would be flagged at c (uses no evaluation slot)."""
    kb_n = s["kb_n"]
    idx = np.arange(kb_n)
    hk = idx[(s["U"][:kb_n] >= 0) & (s["k"][:kb_n] >= 1)]
    return float((E["g"][hk] >= c).mean())


def e7_scores_d2(s, hour, E):
    """Baseline E7 on D2-P: logistic regression (log1p features, standardised, C = 1) trained on the self-labelled
    pairs with 13 features: age; per signal the decision-relevant threshold margin (minimum over actuators, capped at
    1000; hour of i + m); per signal the local variance in force.  Applied to every slot with the current hour."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def feats(xr, hr, s2, age):
        m = np.minimum(threshold_margins(xr, hr, True).min(axis=1), est.E7_CAP)
        return np.log1p(np.maximum(np.column_stack([np.asarray(age, float), m, s2]), 0))
    I, M = E["I"], E["M"]
    mdl = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    mdl.fit(feats(s["x"][I], hour[I + M], E["s2"][I], M), E["outcome"])
    return mdl.predict_proba(feats(s["xh"], hour, E["s2"], s["k"]))[:, 1]


def margin_belief(s, hour, E, relevant):
    """Robustness rows: the D1 form of the belief (erf product) with nearest-threshold margins."""
    eps = threshold_margins(s["xh"], hour, relevant)
    return est.raw_belief(eps, E["s2"], s["k"])[0]


def margin_only_d2(s, hour, E):
    """Ablation: the exact belief with the age fixed to one slot."""
    return exact_belief(s["xh"], hour, E["s2"])
