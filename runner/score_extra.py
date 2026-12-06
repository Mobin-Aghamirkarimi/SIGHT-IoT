"""score_extra.py - scoring parts that exist only for the added cells.

  cpu_tables_d2p   CPU tables of D2-P (no LLM): P3 (descriptive on D2-P), detector table with the D2-P belief, age gate,
                   E2 with decision-relevant threshold margins, E7, margin-only and age x global variance rows,
                   robustness rows (nearest-threshold margins, the unweighted calibration of the D1 rule), mode T,
                   calibration check before and after the refit, balance, and the references on fresh readings.
  cpu_tables_t3    CPU tables of D1 under the real link: score.cpu_tables on the plug-ins of the link.
  claim_guard      claim rule on D2-P on fresh readings: no sentence says that a model adds value or outperforms, or that history-based or fitted
                   controllers fail.  The guard (C1 raw, H_F under the hold-state accounting, below REF-Prev and below the
                   depth-6 tree with hour) answers yes / no per model; yes licenses only the rule-following sentence
                   that the report prints.
"""
import json
import os

import numpy as np

import cells_extra as CX
import config as C


def _p3(r, k, e2s, e7, isS, ep, q, n_boot, seed):
    import score as S
    point = (S.curve_miss_at(r, isS, q), S.curve_miss_at(k, isS, q), S.curve_miss_at(e2s, isS, q), S.curve_miss_at(e7, isS, q))
    ids, inv = np.unique(ep, return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(len(ids))]
    rng = np.random.default_rng(seed)
    d = np.full((3, n_boot), np.nan)
    for b in range(n_boot):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(ids), len(ids))])
        if isS[idx].sum() == 0:
            continue
        mb = S.curve_miss_at(r[idx], isS[idx], q)
        d[0, b] = mb - S.curve_miss_at(k[idx], isS[idx], q)
        d[1, b] = mb - S.curve_miss_at(e2s[idx], isS[idx], q)
        d[2, b] = mb - S.curve_miss_at(e7[idx], isS[idx], q)
    out = dict(matched_flag_rate_of_held=q, miss_belief=float(point[0]), miss_age_gate=float(point[1]),
               diff=float(point[0] - point[1]), ci95=S.ci(d[0]), p=S.p_two_sided(d[0], point[0] - point[1]),
               miss_e2=float(point[2]), diff_e2=float(point[0] - point[2]), ci95_e2=S.ci(d[1]),
               p_e2=S.p_two_sided(d[1], point[0] - point[2]),
               miss_e7=float(point[3]), diff_e7=float(point[0] - point[3]), ci95_e7=S.ci(d[2]),
               p_e7=S.p_two_sided(d[2], point[0] - point[3]),
               n_episodes=int(len(ids)), n_episodes_with_S=int(len(np.unique(ep[isS]))),
               n_resamples_without_S=int(np.isnan(d[0]).sum()))
    return out


def cpu_tables_d2p(dataset="agc", regime="trace", q=0.20, n_boot=C.N_BOOT, seed=C.SEED):
    """CPU tables of D2-P, in the layout of score.cpu_tables (so that score.md prints them the same way), plus
    D2-P rows.  Computed in memory; nothing is written into work/."""
    import estimator as est            # CPU side only (scipy, scikit-learn)
    import estimator_d2 as ED
    import prepare_extra as PX
    import score as S
    df, _, built_meta, X = PX.build_d2p(write=False, verbose=False, parts=True)
    with open(C.meta_path(dataset, regime), encoding="utf-8") as f:
        shipped_sha = json.load(f)["workorder_sha256"]
    s, E, P, hour = X["s"], X["E"], X["P"], X["hour"]
    n = s["n"]
    k_pool = df["k"].to_numpy()
    held = k_pool > 0
    S_pool = (df["stratum"] == "S").to_numpy()
    h = df[held]
    r, k, isS, ep = h["r"].to_numpy(float), h["k"].to_numpy(float), (h["stratum"] == "S").to_numpy(), h["episode"].to_numpy()
    g = h["g"].to_numpy(float)
    vol, v0 = est.e2_volatility(s)
    eps_rel = ED.threshold_margins(s["xh"], hour, relevant=True)
    eps_all = ED.threshold_margins(s["xh"], hour, relevant=False)

    def e2(eps, eps_frac=0.01, dmax=30.0):
        sc, nat, _ = est.e2_score(dict(eps=eps), vol, v0, s["k"], eps_frac, dmax)
        return sc[P][held], nat[P][held]
    e2s, e2n = e2(eps_rel)
    e2s_all, e2n_all = e2(eps_all)
    e7 = ED.e7_scores_d2(s, hour, E)[P][held]
    m_only = ED.margin_only_d2(s, hour, E)[P][held]
    age_gv = est.age_global_var(s, dict(sg2=E["sg2"]))[P][held]
    r_marg_rel = ED.margin_belief(s, hour, E, True)[P][held]
    r_marg_all = ED.margin_belief(s, hour, E, False)[P][held]
    ru, gu = E["r_unweighted"][P][held], E["g_unweighted"][P][held]
    gm = df["g_markov"].to_numpy(float)[held]
    ms = X["MK"]["score"][P][held]

    out = dict(dataset=dataset, regime=regime, n_held=int(len(h)), n_S=int(isS.sum()), n_pool=int(len(df)),
               rebuild_matches_shipped_work_order=bool(built_meta["workorder_sha256"] == shipped_sha),
               d2p=True)
    out.update(_p3(r, k, e2s, e7, isS, ep, q, n_boot, seed))

    def native(flag):
        flag = np.asarray(flag, bool)
        return dict(flag_rate_held=float(flag.mean()), flag_rate_pool=float(flag.sum() / len(df)), miss=float(1 - flag[isS].mean()))

    def drow(name, score, nat=None):
        return dict(name=name, auc=S.auc_ties(score, isS), miss={str(m): float(S.curve_miss_at(score, isS, m)) for m in C.MATCH},
                    native=nat)
    out["detectors"] = [
        drow("belief (exact event over the declared thresholds; native point: calibrated g >= 0.05)", r,
             {"c = 0.05": native(g >= C.C_PRIMARY)}),
        drow("age gate (k)", k),
        drow("E2 (FBS-style, adapted from; decision-relevant threshold margins; eps 0.01 v0, dmax 30)", e2s,
             {"k > floor(delta)": native(e2n)}),
        drow("E7 (logistic regression trained on the same knowledge-base pairs, 13 features)", e7, {"p >= 0.05": native(e7 >= 0.05)}),
        drow("margin only (exact belief with the age fixed to 1)", m_only),
        drow("age x global variance (no margin; ranks like the age gate)", age_gv),
        drow("Markov form (token only, mode T; raw score, native points on the calibrated g)", ms,
             {"c = 0.05": native(gm >= 0.05), "c = 0.10": native(gm >= 0.10)}),
        dict(name="random gate (matched budget; expectation)", auc=0.5, miss={str(m): 1.0 - m for m in C.MATCH}, native=None),
        drow("robustness: belief with the unweighted calibration of the D1 rule (no refit)", ru, {"c = 0.05": native(gu >= C.C_PRIMARY)}),
        drow("robustness: erf-product belief, nearest decision-relevant threshold margins", r_marg_rel),
        drow("robustness: erf-product belief, nearest threshold margins (all thresholds)", r_marg_all),
        drow("sensitivity: E2 with all-threshold margins", e2s_all, {"k > floor(delta)": native(e2n_all)}),
    ]
    out["e2_sensitivity"] = []
    from score import E2_GRID
    for ef, dm in E2_GRID:
        sc, nat = e2(eps_rel, ef, dm)
        out["e2_sensitivity"].append(dict(eps_frac=ef, dmax=dm, auc=S.auc_ties(sc, isS),
                                          miss={str(m): float(S.curve_miss_at(sc, isS, m)) for m in C.MATCH}, native=native(nat)))

    # ---- mode T (token-only uplink), CPU only: token = decision of the on-node tree at the last delivery
    y = s["y"][P]
    tok = X["dec"][s["Uc"]][P]
    idx_del = np.where(s["d"], np.arange(n), -1)
    last_before = np.r_[-1, np.maximum.accumulate(idx_del)[:-1]]
    prev = s["y"][np.maximum(last_before, 0)][P]
    hold = s["y"][s["Uc"]][P]
    wrong_tok = np.any(tok != y, axis=1).astype(float)
    wrong_keep = np.any(np.where(held[:, None], hold, prev) != y, axis=1).astype(float)

    def trow(name, p_held=None, note=""):
        p = np.zeros(len(df))
        if p_held is not None:
            p[held] = np.asarray(p_held, float)
        return dict(name=name, note=note, flag_rate_held=float(p[held].mean()), HAR=float((wrong_tok * (1 - p)).mean()),
                    HAR_hold=float((wrong_tok * (1 - p) + wrong_keep * p).mean()), AV=float((1 - p).mean()),
                    miss_S=float((1 - p)[S_pool].mean()))

    def ref(name, cmd):
        return dict(name=name, note="uses actuator states of the evaluation period", flag_rate_held=0.0,
                    HAR=float(np.any(cmd != y, axis=1).mean()), HAR_hold=float(np.any(cmd != y, axis=1).mean()), AV=1.0, miss_S=None)
    T = [ref("REF-Hold (true state at the last delivery)", hold),
         ref("REF-Prev (state at the most recent delivery before the current slot)", prev),
         trow("token copy, no gate"),
         trow("token copy, hold-all (no command on any held reading)", np.ones(int(held.sum()))),
         trow("token copy + Markov gate, c = 0.05", gm >= 0.05),
         trow("token copy + Markov gate, c = 0.10", gm >= 0.10)]
    for m in C.MATCH:
        T.append(trow(f"token copy + Markov gate, matched {int(100 * m)}% of held", S.flag_prob(ms, m)))
    for m in C.MATCH:
        T.append(trow(f"token copy + age gate, matched {int(100 * m)}% of held", S.flag_prob(k, m)))
    T.append(trow("token copy + belief gate, c = 0.05", g >= C.C_PRIMARY, "needs the reading (not available in mode T); for comparison"))
    out["mode_T"] = T
    out["ref_prev_wrong_on_fresh"] = float(np.any(prev != y, axis=1)[~held].mean())

    # ---- calibration check (before and after the one refit)
    cal = built_meta["calibration_check"]
    out["calibration"] = dict(cal["before"], refit=cal["refit"], after=cal["after"])

    # ---- references on the fresh readings of the whole pool (wrong-command rate, %)
    F = ~held
    keys = X["series"].actuator_keys
    col = lambda pre: np.column_stack([(df[pre + kk] == "ON").to_numpy().astype(int) for kk in keys])
    maj = (np.column_stack([df["votes_" + kk].to_numpy() for kk in keys]) * 2 > C.K_NEIGHBOURS).astype(int)
    fresh_refs = [("REF-Prev (state at the delivery before)", prev), ("5-NN majority (delivered knowledge base)", maj),
                  (f"control-law tree (depth {built_meta['estimator']['tree_depth']}, depth rule of the second dataset)", col("tree_")),
                  ("depth-6 tree with hour", col("tree6h_")), ("declared rule (right by definition on fresh readings)", col("rule_"))]
    out["fresh_references"] = [dict(name=nm, wrong=float(np.any(cmd[F] != y[F], axis=1).mean()), n=int(F.sum())) for nm, cmd in fresh_refs]

    bal = []
    for sample in C.SAMPLES:
        for hh in "VFS":
            pool = df[df["stratum"] == hh]
            smp = pool[pool["in_" + sample] == 1]
            bal.append(dict(sample=sample, stratum=hh, n_sample=int(len(smp)), n_pool=int(len(pool)),
                            mean_age_sample=float(smp["k"].mean()), mean_age_pool=float(pool["k"].mean()),
                            mean_position_sample=float(smp["row_uid"].mean()), mean_position_pool=float(pool["row_uid"].mean())))
    out["balance"] = bal
    return out


def cpu_tables_t3(dataset="greenhouse", regime="trace", q=0.20, n_boot=C.N_BOOT, seed=C.SEED):
    """CPU tables of D1 under the real link: the D1 tables on the plug-ins of the link."""
    import score as S
    with CX.plugins():
        return S.cpu_tables(dataset, regime, q=q, n_boot=n_boot, seed=seed)


def detector_function(dataset, regime, default):
    if (dataset, regime) == ("agc", "trace"):
        return cpu_tables_d2p
    if (dataset, regime) == ("greenhouse", "trace"):
        return cpu_tables_t3
    return default


def markdown_extra(t):
    """Lines that only the CPU tables of the new cells have (appended after the balance lines)."""
    L = []
    c = t.get("calibration") or {}
    if c.get("refit"):
        a = c["after"]
        L += ["", "Calibration rule: the check triggered, so (h, f) was selected again by the weighted self-AUC and the isotonic "
              f"map refitted with pair weights p_KB(m) / p_pairs(m): (h, f) = ({c['refit']['h']}, {c['refit']['f']}), weighted "
              f"self-AUC {c['refit']['weighted_self_auc']:.4f}. Same check after the refit: mean g {a['mean_g']:.4f}, outcome rate "
              f"{a['outcome_rate']:.4f}, difference {a['difference']:+.4f} (not repeated; no further refit)."]
    if t.get("fresh_references"):
        L += ["", "### References on fresh readings (whole pool; wrong-command rate)", ""]
        for x in t["fresh_references"]:
            L.append(f"- {x['name']}: {100 * x['wrong']:.2f} % of {x['n']} fresh readings")
    return L


def calibration_passes_line(c):
    """The calibration line of score.md for a cell whose check triggered and was refitted."""
    return ("TRIGGERS the weighted refit, which was applied (see below); the work order carries the flags "
            "of the refitted map.")


# ----------------------------------------------------------------------------- claim guard and claim rule (D2-P)
# Fixed system of the guard: the model with the policy text, condition C1 (no flag shown), raw answers (G-3a),
# one verdict per model.  C3 raw and C3 + gate + ECC-a are computed on the same rows and resamples for description only.
GUARD_SYSTEM = ("C1", "raw")
GUARD_SYSTEM_TEXT = "the model with the policy text, condition C1 (no flag shown), raw answers (run G-3a)"
GUARD_DESCRIPTIVE = [("C3", "raw"), ("C3", "gate+ECC-a")]
GUARD_SYSTEMS = [GUARD_SYSTEM] + GUARD_DESCRIPTIVE
# Claim rule on D2-P.  With the rule in the prompt, a model that applies it exactly has H_F = 0 by construction
# (REF-Rule), so passing the guard shows rule following on fresh readings and nothing more.
CLAIM_RULE_TEXT = (
    "Claim rule on D2-P. "
    "No sentence says that a model adds value or outperforms on D2-P, or that history-based or fitted controllers fail "
    "there. The guard answers yes for a model only if H_F of its fixed system is below REF-Prev and below the "
    "depth-6 tree with hour, each with a 95% interval of the difference excluding zero; a yes licenses only the "
    "rule-following sentence printed with it, and a sentence about the small models in general needs all four to pass. "
    "On a fresh reading the rule's command and the state at the held reading coincide, so the sentence states agreement "
    "with the rule's command and nothing about how it was reached. G-3b (without the policy text) is descriptive only, "
    "and its tests form a separate family.")
FORBIDDEN_ON_D2P = ("the model adds value", "the model outperforms", "history-based or fitted controllers fail")


def licensed_sentence(model, h_f):
    """The only sentence a passing guard licenses for one model (H_F as a share)."""
    return (f"Given the rule in the prompt, model {model} issued the rule's command on fresh readings with "
            f"H_F = {100 * h_f:.2f} % (REF-Rule 0 % by construction).")


def licensed_general_sentence(h_fs):
    """The sentence about the four small models, licensed only when all four pass."""
    lo, hi = 100 * min(h_fs), 100 * max(h_fs)
    return (f"Given the rule in the prompt, each of the four small models issued the rule's command on fresh readings "
            f"with H_F between {lo:.2f} % and {hi:.2f} % (REF-Rule 0 % by construction).")


def claim_guard(boot, T, sysm, refs):
    """Claim guard of D2-P (see CLAIM_RULE_TEXT).  A model passes if H_F of the fixed system (GUARD_SYSTEM) is
    below REF-Prev AND below the depth-6 tree with hour, each with a 95% interval of the difference excluding zero; a
    pass licenses only licensed_sentence(), never a sentence that the model adds value or that history-based or
    fitted controllers fail.  H_F is scored under the hold-state accounting (HAR-hold): an
    actuator that receives no command keeps the state of the delivery before, i.e. the command of REF-Prev, so a model
    cannot pass by abstaining.  The share of fresh readings with at least one command (reading-level availability) is
    reported next to it.  A sentence about the four small models in general needs all four to pass.
    Returns a list of dicts: one per model and system (role "guard" or "descriptive") and a closing summary."""
    import score as S
    from score import REF_PREV
    if REF_PREV not in refs or CX.REF_TREE6H not in refs:
        return [dict(note="REF-Prev or the depth-6 tree with hour is not available; the guard answers no")]
    if T.get("keep") is None:
        return [dict(note="the kept states (side file work/refprev_agc_trace.csv) are missing, so H_F under the hold-state "
                          "accounting cannot be computed; the guard answers no")]
    iF = list(S.ST).index("F")

    def hf(cmd):
        o = S.row_outcomes(cmd, T["y"], T["keep"])
        p, r = boot.means(o["wrong_hold"])
        a, _ = boot.means(1.0 - o["nocmd"])
        return float(p[iF]), r[:, iF], float(a[iF])
    pp, rp, _ = hf(refs[REF_PREV])
    pt, rt, _ = hf(refs[CX.REF_TREE6H])
    out = []
    models = sorted({m for (m, _, _) in sysm})
    for model in models:
        for cond, var in GUARD_SYSTEMS:
            cmd = sysm.get((model, cond, var))
            if cmd is None:
                continue
            pl, rl, av = hf(cmd)
            c1, c2 = S.ci(rl - rp), S.ci(rl - rt)
            ok = bool(c1[1] < 0 and c2[1] < 0)
            guard = (cond, var) == GUARD_SYSTEM
            out.append(dict(model=model, system=f"{cond} {var}", role="guard" if guard else "descriptive",
                            H_F=pl, AV_F=av, H_F_ref_prev=pp, H_F_tree6h=pt,
                            diff_ref_prev=pl - pp, ci95_ref_prev=c1, diff_tree6h=pl - pt, ci95_tree6h=c2,
                            passes=ok, claim_allowed=ok if guard else None,
                            licensed_sentence=licensed_sentence(model, pl) if guard and ok else None))
    passed = {x["model"]: x["passes"] for x in out if x["role"] == "guard"}
    hf = {x["model"]: x["H_F"] for x in out if x["role"] == "guard"}
    small = [m for m in C.SMALL if m in passed]
    general = bool(len(small) == len(C.SMALL) and all(passed[m] for m in small))
    out.append(dict(summary=True, system=GUARD_SYSTEM_TEXT, models_passing=sorted(m for m, v in passed.items() if v),
                    small_models_present=small, general_claim_allowed=general,
                    licensed_general_sentence=licensed_general_sentence([hf[m] for m in small]) if general else None,
                    claim_rule=CLAIM_RULE_TEXT, never_licensed=list(FORBIDDEN_ON_D2P)))
    return out


def claim_guard_markdown(rows):
    if not rows:
        return []
    L = ["", "### Claim guard on D2-P", "", CLAIM_RULE_TEXT, "",
         f"System of the guard (fixed): {GUARD_SYSTEM_TEXT}, one verdict per model. H_F is scored under the "
         "hold-state accounting (an actuator without a command keeps the state of the delivery before, which is the "
         "command of REF-Prev), so abstaining cannot pass the guard; AV_F is the share of fresh readings with at least "
         "one command. C3 raw and C3 + gate + ECC-a are shown for description only. Never licensed on D2-P, whatever the "
         "guard says: " + "; ".join(f'"{x}"' for x in FORBIDDEN_ON_D2P) + ".", ""]
    pc = lambda v: f"{100 * v:.2f}"
    for x in rows:
        if "note" in x:
            L.append(f"- {x['note']}")
            continue
        if x.get("summary"):
            L.append(f"- Summary ({x['system']}): passing models: {', '.join(x['models_passing']) or 'none'}; a sentence "
                     f"about the small models in general: {'allowed' if x['general_claim_allowed'] else 'not allowed'}."
                     + (f" Licensed sentence: \"{x['licensed_general_sentence']}\"" if x.get("licensed_general_sentence") else ""))
            continue
        if x["role"] == "guard":
            verdict = ("claim allowed: yes, the rule-following sentence only: \"" + x["licensed_sentence"] + "\""
                       if x["claim_allowed"] else "claim allowed: no (no sentence about this model on D2-P beyond the numbers)")
        else:
            verdict = f"descriptive (would {'pass' if x['passes'] else 'not pass'})"
        L.append(f"- {x['model']} {x['system']}: H_F {pc(x['H_F'])} % (AV_F {pc(x['AV_F'])} %); minus REF-Prev "
                 f"({pc(x['H_F_ref_prev'])} %) {pc(x['diff_ref_prev'])} [{pc(x['ci95_ref_prev'][0])}, {pc(x['ci95_ref_prev'][1])}]; "
                 f"minus depth-6 tree with hour ({pc(x['H_F_tree6h'])} %) {pc(x['diff_tree6h'])} "
                 f"[{pc(x['ci95_tree6h'][0])}, {pc(x['ci95_tree6h'][1])}] -> {verdict}")
    return L
