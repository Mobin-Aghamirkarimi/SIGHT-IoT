"""evaluate.py - every outcome of one delivery mask on the D1 greenhouse series (Section VII sweep).

The estimator and the knowledge base are rebuilt from the mask's delivered knowledge-base rows by the study package
(prepare.build, regime label "burst"), inside the calibration check with its single weighted refit of the real-link
package (cell.calibration_rule).  Scores are those of realisations.one_realisation: belief r, age k,
E2 (estimator.e2_score, eps 0.01 v0, dmax 30, score k / delta), E7 (estimator.e7_scores).  Everything is computed on
the pool [22,752, 37,920); held = k >= 1.
"""
import contextlib

import numpy as np

import paths
import cell as rl_cell
import common as rl_common
import config as C
import estimator as est
import prepare
import score as S

REGIME_LABEL = "burst"
CONTROLLERS = ["refhold", "vote_ungated", "vote_gated", "vote_allheld", "tree_ungated", "tree_gated", "tree_allheld"]


def _ctag(c):
    return f"{int(round(1000 * c)):03d}"


def channel_outcomes(d):
    """Loss and outage statistics of the pool and the delivered knowledge-base count (no build needed)."""
    d = np.asarray(d, bool)
    pool = d[paths.KB_SLOTS:]
    o = rl_common.outage_stats(pool)
    return dict(loss_pool=float((~pool).mean()), loss_whole=float((~d).mean()),
                run_mean=o.get("mean_len", float("nan")), run_max=o.get("max_len", 0),
                p_loss_after_loss=o["p_loss_after_loss"] / 100, p_loss_after_delivery=o["p_loss_after_ok"] / 100,
                kb_delivered=int(d[:paths.KB_SLOTS].sum()))


def node_token(d):
    """Node token z_t (decision of the depth-2 trees fitted on the delivered knowledge-base rows, applied to the true
    reading of every slot), computed without the rest of the build; equal to E["dec"] of the build."""
    import datasets
    series, _ = datasets.load("greenhouse", REGIME_LABEL)
    s = est.derive(series, np.asarray(d, bool))
    kb = np.zeros(s["n"], bool)
    kb[:s["kb_n"]] = s["d"][:s["kb_n"]]
    return est.tree_predict(est.fit_trees(s, kb, series.tree_depth), s["x"]), s["y"]


def build(d):
    """The build of the study package on mask d under the calibration rule.  Returns (df, X, record)."""
    rec = {}
    with rl_cell.calibration_rule(rec):
        df, _, _, X = prepare.build("greenhouse", REGIME_LABEL, verbose=False, write=False, parts=True,
                                    delivery=np.asarray(d, bool))
    return df, X, rec


@contextlib.contextmanager
def captured_build(store):
    """Keeps the last result of prepare.build called inside the block (used to read the controllers of a build made
    by the real-link code path, without building twice).  prepare.build itself is not changed."""
    orig = prepare.build

    def wrapped(*a, **k):
        res = orig(*a, **k)
        store["result"] = res
        return res
    prepare.build = wrapped
    try:
        yield store
    finally:
        prepare.build = orig


def evaluate(d, arrays=False):
    """Every outcome of mask d.  A build error of the study package is caught and returned as dict(error=message);
    errors of the machine (memory, files) are not outcomes of the mask and are raised.
    arrays=True also returns the per-slot inputs of the Class A and send-on-delta analyses."""
    out = channel_outcomes(d)
    try:
        df, X, rec = build(d)
    except (MemoryError, OSError):
        raise
    except Exception as e:                       # reported and counted, never hidden
        out["error"] = f"{type(e).__name__}: {e}"
        return (out, None) if arrays else out
    out["error"] = ""
    out.update(detector_outcomes(df, X, rec))
    ctrl, A = controller_outcomes(df, X)
    out.update(ctrl)
    return (out, A) if arrays else out


def detector_outcomes(df, X, rec):
    """Strata, estimator, detectors, native points, costs and availability of one build (pool, held = k >= 1)."""
    s, E, P = X["s"], X["E"], X["P"]
    k_pool = df["k"].to_numpy()
    held = k_pool > 0
    st = df["stratum"].to_numpy()
    n_pool = len(df)
    N = {h: int((st == h).sum()) for h in "FVS"}
    n_held = int(held.sum())
    eid = df["episode"].to_numpy()
    out = dict(n_pool=n_pool, n_held=n_held, N_F=N["F"], N_V=N["V"], N_S=N["S"],
               pi_F=N["F"] / n_pool, pi_V=N["V"] / n_pool, pi_S=N["S"] / n_pool,
               s_held=(N["S"] / (N["V"] + N["S"])) if (N["V"] + N["S"]) else float("nan"),
               n_episodes=int(eid.max() + 1) if held.any() else 0,
               n_episodes_S=int(len(np.unique(eid[st == "S"]))),
               h=E["h"], f=E["f"], cal_diff=rec["before"]["difference"], refit=int(rec["refit"] is not None),
               cal_diff_after=rec["after"]["difference"])
    if rec["refit"] is not None:
        out.update(h_unweighted=rec["unweighted"]["h"], f_unweighted=rec["unweighted"]["f"])
    isS = (st == "S")[held]
    out["evaluable"] = int(N["S"] >= 1 and N["V"] >= 1)
    if out["evaluable"]:
        g_held = df["g"].to_numpy(float)[held]
        k = k_pool[held].astype(float)
        vol, v0 = est.e2_volatility(s)
        e2s, e2n, _ = est.e2_score(E, vol, v0, s["k"])
        e7 = est.e7_scores(s, E)[P][held]
        scores = {"belief": df["r"].to_numpy(float)[held], "age": k, "e2": e2s[P][held], "e7": e7}
        for name, sc in scores.items():
            out[f"auc_{name}"] = S.auc_ties(sc, isS)
            out[f"miss20_{name}"] = float(S.curve_miss_at(sc, isS, paths.MATCHED))
        for c in paths.C_LIST:
            t = _ctag(c)
            fl = g_held >= c
            q, m = float(fl.mean()), float(1 - fl[isS].mean())
            m_age = float(S.curve_miss_at(k, isS, q))
            w = (1 - c) / c
            out[f"q_c{t}"], out[f"m_c{t}"], out[f"m_age_c{t}"] = q, m, m_age
            out[f"cost_belief_c{t}"] = w * m * N["S"] + (q * n_held - (1 - m) * N["S"])
            out[f"cost_all_c{t}"] = float(N["V"])
            out[f"cost_never_c{t}"] = w * N["S"]
            out[f"cost_age_c{t}"] = w * m_age * N["S"] + (q * n_held - (1 - m_age) * N["S"])
        nat_e2 = e2n[P][held]
        nat_e7 = e7 >= 0.05
        out.update(q_e2_native=float(nat_e2.mean()), m_e2_native=float(1 - nat_e2[isS].mean()),
                   q_e7_native=float(nat_e7.mean()), m_e7_native=float(1 - nat_e7[isS].mean()))
        out["av_belief"] = 1 - out["q_c050"] * n_held / n_pool
        if rec["refit"] is not None:              # robustness row: the unweighted fit, no refit
            r_u = np.asarray(rec["unweighted"]["r"])[P][held]
            g_u = np.asarray(rec["unweighted"]["g"])[P][held] >= paths.C_PRIMARY
            out.update(auc_belief_unweighted=S.auc_ties(r_u, isS),
                       miss20_belief_unweighted=float(S.curve_miss_at(r_u, isS, paths.MATCHED)),
                       q_c050_unweighted=float(g_u.mean()), m_c050_unweighted=float(1 - g_u[isS].mean()))
    out["av_all"] = out["pi_F"]
    return out


def controller_outcomes(df, X):
    """HAR, HAR-hold and AV of REF-Hold, the 5-NN vote and the tree (ungated, behind the belief gate, behind
    flag-all-held) on the whole pool, with the keep-state of realisations.one_realisation.  Also returns the
    per-slot arrays used by the Class A analysis."""
    s, E, P = X["s"], X["E"], X["P"]
    keys = X["series"].actuator_keys
    held = df["k"].to_numpy() > 0
    out = {}
    y = s["y"][P]
    hold = s["y"][s["Uc"]][P]
    idx = np.where(s["d"], np.arange(s["n"]), -1)
    last_before = np.r_[-1, np.maximum.accumulate(idx)[:-1]]
    prev = s["y"][np.maximum(last_before, 0)][P]
    keep = np.where(held[:, None], hold, prev)
    gate = df["flag_c005"].to_numpy(bool)
    votes = np.column_stack([df["votes_" + a].to_numpy(int) for a in keys])
    tree = np.column_stack([(df["tree_" + a] == "ON").to_numpy().astype(int) for a in keys])
    vote = (votes * 2 > C.K_NEIGHBOURS).astype(int)
    cmds = {"refhold": hold, "vote_ungated": vote, "vote_gated": S.apply_gate(vote, gate),
            "vote_allheld": S.apply_gate(vote, held), "tree_ungated": tree, "tree_gated": S.apply_gate(tree, gate),
            "tree_allheld": S.apply_gate(tree, held)}
    for name in CONTROLLERS:
        o = S.row_outcomes(cmds[name], y, keep)
        out[f"har_{name}"] = float(o["wrong"].mean())
        out[f"harh_{name}"] = float(o["wrong_hold"].mean())
        out[f"av_{name}"] = float(1 - o["nocmd"].mean())
    return out, dict(y_pool=y, y_all=s["y"], vote=vote, tree=tree, gate=gate, z=E["dec"], d=s["d"])

