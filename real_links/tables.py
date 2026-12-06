"""tables.py - the detector table of one link.

link_table(delivery) computes, on the D1 cell under the link's delivery indicator, everything the CPU detector table of
the D1 cell under the real trace has: it calls the CPU tables of the study package (score.cpu_tables) through the
plug-ins of cell.link_cell, with the calibration rule of cell.calibration_rule.  Added per link: loss and outage
statistics, F / V / S counts of the pool, the calibration check before and after (and, where a refit was made, the
unweighted fit as a robustness row), and whether the link qualifies (>= 20 S rows in >= 10 outage episodes of the pool
and a completed build).  Removed: the comparison with the shipped work order of the real-trace cell and the balance of
the LLM samples, which do not apply to these links.
"""
import numpy as np

import common
import cell
import config as C


def _robustness_unweighted(delivery, rec):
    """Rows of the unweighted fit (raw belief and calibrated g >= 0.05) on the held readings of the pool."""
    import score as S
    _, s = cell.derived(delivery)
    import estimator as est
    P = slice(s["kb_n"], None)
    k = s["k"][P]
    held = k > 0
    isS = (est.strata(s)[P] == "S")[held]
    r = np.asarray(rec["unweighted"]["r"])[P][held]
    g = np.asarray(rec["unweighted"]["g"])[P][held]
    flag = g >= C.C_PRIMARY
    return dict(name=f"robustness: belief with the unweighted fit (h, f) = ({rec['unweighted']['h']}, "
                     f"{rec['unweighted']['f']}), no refit",
                auc=S.auc_ties(r, isS), miss={str(m): float(S.curve_miss_at(r, isS, m)) for m in C.MATCH},
                native={"c = 0.05": dict(flag_rate_held=float(flag.mean()), flag_rate_pool=float(flag.sum() / len(k)),
                                         miss=float(1 - flag[isS].mean()))})


def link_table(delivery, n_boot=C.N_BOOT, seed=C.SEED, force_refit=False):
    import score as S
    d = np.asarray(delivery, bool)
    rec = {}
    with cell.link_cell(d), cell.calibration_rule(rec, force_refit=force_refit):
        t = S.cpu_tables(cell.DATASET, cell.REGIME, q=common.MATCHED_RATE, n_boot=n_boot, seed=seed)
    t.pop("rebuild_matches_shipped_work_order", None)
    t.pop("balance", None)
    t["calibration"] = dict(rec["before"], refit=rec["refit"], after=rec["after"],
                            note="passes: no refit" if rec["refit"] is None else
                            "the check triggered: one weighted refit, no second check")
    if rec["refit"] is not None:
        t["detectors"].append(_robustness_unweighted(d, rec))
    st = cell.pool_strata(d)
    t["channel"] = dict(n_slots=int(len(d)), loss_pct=float(100 * (1 - d.mean())), outages=common.outage_stats(d),
                        outages_pool=common.outage_stats(d[common.KB_SLOTS:]))
    t["strata"] = st
    t["qualifies"] = bool(st["S"] >= common.QUAL_MIN_S and st["n_episodes_with_S"] >= common.QUAL_MIN_EPISODES)
    return t


def miss20(t):
    """Miss of S at the matched 20 % of held readings: belief and the three comparators of the family."""
    return dict(belief=t["miss_belief"], **{"age gate": t["miss_age_gate"], "E2": t["miss_e2"], "E7": t["miss_e7"]})
