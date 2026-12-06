"""cell.py - the D1 cell under the delivery pattern of one real link, and the calibration rule of the estimator.

link_cell(delivery)
    Installs, for the duration of a block, the plug-ins through which the study package sees D1 under a real link
    (dataset "greenhouse", regime "trace"): the true D1 series cut to the length n_L of the link (at most 37,920
    slots, no circular extension) with a knowledge base of the fixed slots [0, 22,752) and the link's delivery
    indicator.  The work order builder and the CPU tables of the package then run on it through their ordinary code
    path, exactly as for the D1 cell under the real trace.  The plug-ins are restored afterwards.

calibration_rule(record)
    The calibration check of the estimator with its single weighted refit.  The unweighted fit of the package is made
    first; on the self-labelled knowledge-base pairs with gap m <= 3 the unweighted mean of the calibrated belief is
    compared with the outcome rate.  If they differ by more than 0.03, (h, f) is selected once more by the weighted
    self-AUC and the isotonic map is refitted with pair weights w(m) = p_KB(m) / p_pairs(m) (the refit of the package,
    estimator_d2.calibrate_with_check); there is no second check and no further refit.  Where the check passes, the
    estimator of the package is used unchanged.  `record` receives the check before and after, the refit and the
    unweighted fit (kept for a robustness row).
"""
import contextlib

import numpy as np

import common  # noqa: F401  (puts the study package on the import path)
import cells_extra as CX
import datasets
import estimator as est
from config import F_GRID, H_GRID

DATASET, REGIME = "greenhouse", "trace"      # names of the D1 cell under a real link in the study package


def d1_series(loader, n):
    """The true D1 series (identical in the burst and chronic files), slots [0, n), knowledge base [0, 22,752)."""
    s = loader("chronic")
    if not common.KB_SLOTS < n <= len(s.df):
        raise ValueError(f"link length {n} outside ({common.KB_SLOTS}, {len(s.df)}]")
    df = s.df.iloc[:n].reset_index(drop=True)
    return CX.FixedKBSeries(name=s.name, df=df, signals=s.signals, actuators=s.actuators, signal_text=s.signal_text,
                            actuator_keys=s.actuator_keys, role_text=s.role_text, actuator_gloss=s.actuator_gloss,
                            slot_minutes=s.slot_minutes, tree_depth=s.tree_depth, n_v=s.n_v,
                            kb_slots=common.KB_SLOTS)


@contextlib.contextmanager
def link_cell(delivery):
    d = np.asarray(delivery)
    if d.ndim != 1 or not np.isin(d, [0, 1]).all():
        raise ValueError("the delivery indicator must be a 1-D sequence of 0/1")
    d = d.astype(bool)
    n = len(d)
    if n > common.MAX_SLOTS:
        raise ValueError(f"{n} slots; links longer than {common.MAX_SLOTS} slots are cut before they reach the cell")
    old_ds, old_rg = dict(datasets.DATASETS), dict(datasets.REGIMES)
    gh = old_ds[DATASET]

    def load(regime="chronic"):
        return d1_series(gh, n) if regime == REGIME else gh(regime)

    def regime(series):
        if series.n != n:
            raise ValueError(f"delivery indicator has {n} slots, series has {series.n}")
        return d.copy()
    datasets.DATASETS[DATASET] = load
    datasets.REGIMES[(DATASET, REGIME)] = regime
    try:
        yield
    finally:
        datasets.DATASETS.clear()
        datasets.DATASETS.update(old_ds)
        datasets.REGIMES.clear()
        datasets.REGIMES.update(old_rg)


def derived(delivery):
    """(series, s) of the cell: held values, ages and last deliveries as derived by the package."""
    with link_cell(delivery):
        series, d = datasets.load(DATASET, REGIME)
    return series, est.derive(series, d)


def pool_strata(delivery):
    """Strata counts of the pool [22,752, n_L) by the package's definitions (no estimator, no detector)."""
    series, s = derived(delivery)
    P = slice(s["kb_n"], None)
    st = est.strata(s)[P]
    k = s["k"][P]
    eid = est.episodes(k)
    first = np.flatnonzero(s["d"])
    return dict(n_pool=int(len(st)), F=int((st == "F").sum()), V=int((st == "V").sum()), S=int((st == "S").sum()),
                n_held=int((k > 0).sum()), n_outage_episodes=int(eid.max() + 1) if (k > 0).any() else 0,
                n_episodes_with_S=int(len(np.unique(eid[st == "S"]))),
                first_delivery_slot=int(first[0]) if len(first) else None,
                every_pool_slot_has_earlier_delivery=bool(len(first) and first[0] < s["kb_n"]))


def weighted_refit(s, E):
    """The single weighted refit: returns (estimator dict in force, calibration record)."""
    import estimator_d2 as ED
    I, M, outcome, eps, sg2 = E["I"], E["M"], E["outcome"], E["eps"], E["sg2"]
    cand_r, sloc = {}, {}
    for h in H_GRID:
        sloc[h] = est.local_var(s, sg2, h)
        for f in F_GRID:
            s2 = np.maximum(sloc[h], f * sg2 + 1e-12)
            cand_r[(h, f)] = est.raw_belief(eps[I], s2[I], M)[0]
    cal = ED.calibrate_with_check(cand_r, outcome, M, s)
    u = cal["unweighted"]
    # the unweighted part of the rule is the fit of the package: same (h, f), same check
    assert (u["h"], u["f"]) == (E["h"], E["f"]), "unweighted selection differs from the package fit"
    assert abs(u["check"]["difference"] - est.calibration_check(E)["difference"]) < 1e-12
    if cal["refit"] is None:                     # cannot happen when called after a failed check
        return E, None
    h1, f1 = cal["h"], cal["f"]
    s2 = np.maximum(sloc[h1], f1 * sg2 + 1e-12)
    r, ra = est.raw_belief(eps, s2, s["k"])
    g = np.where(s["k"] >= 1, cal["iso"].predict(r), 0.0)
    E1 = dict(E, h=h1, f=f1, iso=cal["iso"], r=r, ra=ra, g=g, r_pairs=cand_r[(h1, f1)])
    rf = cal["refit"]
    return E1, dict(h=h1, f=f1, weighted_self_auc=rf["weighted_self_auc"], weights=rf["weights"],
                    check_after=rf["check_after"], unweighted_h=u["h"], unweighted_f=u["f"])


@contextlib.contextmanager
def calibration_rule(record, force_refit=False):
    """force_refit (tests only) applies the refit even where the check passes, to exercise its code path."""
    orig = est.build_estimator

    def build(s, depth=2):
        E = orig(s, depth=depth)
        chk = est.calibration_check(E)
        record.clear()
        record.update(before=chk, refit=None, after=chk, unweighted=None)
        if chk["passes"] and not force_refit:
            return E
        E1, rf = _forced_refit(s, E) if chk["passes"] else weighted_refit(s, E)
        record.update(refit=rf, after=rf["check_after"], unweighted=dict(r=E["r"], g=E["g"], h=E["h"], f=E["f"]))
        return E1
    est.build_estimator = build
    try:
        yield record
    finally:
        est.build_estimator = orig


def _forced_refit(s, E):
    """Tests only: the weighted refit applied although the specified check passes (exercises the refit path)."""
    import estimator_d2 as ED
    keep = ED.check_on_pairs

    def failing(iso, r_pairs, outcome, M, m_max=3, limit=0.03):
        return dict(keep(iso, r_pairs, outcome, M, m_max, limit), passes=False)
    ED.check_on_pairs = failing
    try:
        return weighted_refit(s, E)
    finally:
        ED.check_on_pairs = keep
