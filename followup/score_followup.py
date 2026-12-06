"""score_followup.py - tables and tests of the follow-up runs.

    python score_followup.py                    # writes results_followup/score/score_followup.md and .json
    python score_followup.py --boot 2000        # fewer resamples for a quick look (the tests use 10,000)

Uses the frozen metric of score.py (HAR, HAR-hold, AV, strata, gate, ECC-a, references, cluster bootstrap, Holm) as a
library.  Nothing is written outside results_followup/score/; no CPU detector table is computed for any cell.

Scored only when every block is complete or the follow-up is closed (run_followup.py close).  A block, seed or
(model, cell, condition) that is not complete is never scored; it is listed with its counts.  A scored block with more
than 5% invalid answers stays in the tables and is marked "not evaluable".

  F-R  fresh loss realisations (four small models, C1 and C3, n1500).  Per complete realisation: P1r (HAR C3 raw minus
       C1 raw), P2k (HAR C1 raw minus 5-NN majority without gate), P2a (reading-level availability, C3 + gate + ECC-a
       minus gated 5-NN), the guarded HAR of C3 + gate + ECC-a and the ceiling, each with its HAR-hold version.  A seed
       counts only if both regimes are complete for all four models and both conditions.  Across the R realisations
       of a regime: mean, median, range, t interval, 95% prediction interval for one further realisation, the value
       of the published realisation (main study, never pooled), whether it lies in the prediction interval, its rank
       among the R + 1, the number of realisations with its sign, the two-sided one-sample t test (df = R - 1) and an
       exact sign-flip p (printed only, used for no decision).  Secondary family F-R (Holm): P1r and P2k x four
       small models x two regimes; a regime is tested only with R >= 8; with 5 <= R < 8 estimation only.
       Inference is over loss realisations of one dataset at the published channel parameters.
  F-N  newer model families on D1 (C1, C3, C4, n1500): the columns of the main table; secondary family F-N (Holm):
       {P1r, P4} x selected models x two regimes; P2k and P2a descriptive.
  F-E1 C2 and C2r (staleness judged by the model): C3 vs C2r and C2 vs C1 with paired intervals (C1 and C3 from the
       main study on the same rows).
  F-S  larger members of three families (C1, C3, C4, n1500): the columns of the main table; secondary family F-S
       (Holm): {P1r, P4} x larger members with complete blocks x two regimes; the size trend per family and regime
       (OLS slope on log2 of the nominal size over the same cluster resamples for every member, end-point contrast,
       no p-value); the prompt-token check against the small member; repeatability floors; the fixed readings.
  F-A  the larger model of the main study on the fresh realisations: HAR(C1 raw) minus the mean of the four small
       models, per realisation and across (mean, t interval, sign count; no p-value).
  F-RP repeatability of the newer families (C3, 500 rows, 3 repeats).
"""
import argparse
import itertools
import json
import os
import sys

import cells_followup as F
import config as C

import numpy as np
import pandas as pd

import prompts
import run_llm as RL
import score as S

LEVEL = 0.95


# ----------------------------------------------------------------------------- inputs
def tables(ds, rg, sample, cache):
    """Rows and truth of one sample of a cell (score.cell_tables), with the REF-Prev side file of the follow-up for
    the fresh realisations (checked against work/manifest.sha256.json)."""
    key = (ds, rg, sample)
    if key not in cache:
        T = S.cell_tables(ds, rg, sample)
        if (ds, rg) in F.REAL_CELLS:
            fp = F.refprev_path(ds, rg)
            want = (F.read_json(os.path.join(F.WORK_DIR, F.MANIFEST)) or {}).get(os.path.basename(fp))
            if F.file_sha(fp) != want:
                raise SystemExit(f"{fp}: SHA-256 differs from work/{F.MANIFEST} (file edited; restore it)")
            pv = pd.read_csv(fp).set_index("row_uid").loc[T["rows"]["row_uid"].to_numpy(int)]
            keys = T["keys"]
            T["prev"] = np.column_stack([(pv["prev_" + k] == "ON").to_numpy().astype(int) for k in keys])
            T["keep"] = np.where((T["rows"]["k"].to_numpy() > 0)[:, None], T["hold"], T["prev"])
        cache[key] = T
    return cache[key]


def boot_of(T, n_boot):
    if "_boot" not in T or T["_boot"].n_boot != n_boot:
        T["_boot"] = S.Boot(T["st"], T["rows"]["cluster"].to_numpy(), T["shares"], n_boot)
    return T["_boot"]


def load(out, T, ds, rg, model, cond, run):
    if not os.path.isdir(out):
        return None
    L = S.load_condition(out, T, ds, rg, model, cond, runs=[run])
    return L if L["complete"] else None


def invalid_share(L):
    return float(L["n_invalid"]) / max(len(L["invalid"]), 1)


def evaluable(L):
    return invalid_share(L) <= F.NOT_EVALUABLE_INVALID_SHARE


# ----------------------------------------------------------------------------- completeness
def block_state(out, run, sel, cache):
    """dict(state, blocks=[(model, cell, condition, have, want)], complete set)."""
    B = F.BLOCK[run]
    models = list(sel.get("smoked", [])) if B.get("smoke") else F.models_of(B["models"], out, sel)
    items, done = [], set()
    for (ds, rg) in B["cells"]:
        for cond in B["conditions"]:
            T = tables(ds, rg, B["sample"], cache)
            for m in models:
                if B["reps"] > 1:
                    recs, _ = RL.read_jsonl(RL.jsonl_path(out, run, ds, rg, m, cond))
                    have = len({(r["row_uid"], r["rep"]) for r in recs})
                    want = len(T["rows"]) * B["reps"]
                else:
                    L = S.load_condition(out, T, ds, rg, m, cond, runs=[run]) if os.path.isdir(out) else None
                    have, want = (L["n_have"] if L and not L["complete"] else (len(T["rows"]) if L else 0)), len(T["rows"])
                items.append(dict(model=m, cell=f"{ds}/{rg}", condition=cond, have=int(have), want=int(want)))
                if have == want:
                    done.add((m, ds, rg, cond))
    complete = all(i["have"] == i["want"] for i in items)
    any_ = any(i["have"] for i in items)
    return dict(state="complete" if complete else ("incomplete" if any_ else "not started"), items=items), done


# ----------------------------------------------------------------------------- statistics over realisations
def t_summary(v, published=None, test=False):
    """Mean, median, range, t interval, 95% prediction interval for one further realisation, sign count and rank of
    the published value of realisation-level values v; with test=True (a specified member of a tested family) also
    the two-sided one-sample t test and the exact sign-flip p."""
    from scipy import stats
    v = np.asarray(v, float)
    R = len(v)
    out = dict(R=R, values=v.tolist(), published=published)
    if R == 0:
        return out
    m = float(v.mean())
    out.update(mean=m, median=float(np.median(v)), min=float(v.min()), max=float(v.max()))
    ref = np.sign(published) if published is not None and published != 0 else 1.0
    out["n_same_sign_as_published" if published is not None else "n_positive"] = int((np.sign(v) == ref).sum())
    if published is not None:
        out["rank_of_published_among_R_plus_1"] = int((v < published).sum() + 1)
    if R < 2:
        return out
    sd = float(v.std(ddof=1))
    tq = float(stats.t.ppf(0.5 + LEVEL / 2, R - 1))
    out.update(sd=sd, t_interval=[m - tq * sd / np.sqrt(R), m + tq * sd / np.sqrt(R)],
               prediction_interval=[m - tq * sd * np.sqrt(1 + 1 / R), m + tq * sd * np.sqrt(1 + 1 / R)])
    if published is not None:
        lo, hi = out["prediction_interval"]
        out["published_inside_prediction_interval"] = bool(lo <= published <= hi)
    if test:
        out["p_t"] = float(stats.ttest_1samp(v, 0.0).pvalue) if sd > 0 else (1.0 if m == 0 else 0.0)
        out["p_sign_flip"] = sign_flip_p(v)
    return out


def sign_flip_p(v):
    """Exact two-sided sign-flip p: share of the 2^R sign assignments whose |mean| is at least the observed one."""
    v = np.asarray(v, float)
    obs = abs(v.mean())
    signs = np.array(list(itertools.product([1.0, -1.0], repeat=len(v))))
    return float(np.mean(np.abs((signs * v).mean(axis=1)) >= obs - 1e-12))


def realisation_values(T, L1, L3, n_boot):
    """Realisation-level quantities on one cell (point values; intervals from the cluster bootstrap)."""
    boot = boot_of(T, n_boot)
    refs = S.reference_systems(T)
    v1, v3 = S.llm_variants(T, L1, "C1"), S.llm_variants(T, L3, "C3")
    p1 = S.paired(boot, v3["raw"][0], v1["raw"][0], T["y"], "P1r", T["keep"])
    p2k = S.paired(boot, v1["raw"][0], refs[S.KNN_UNGATED], T["y"], "P2k", T["keep"])
    p2a = S.paired(boot, v3["gate+ECC-a"][0], refs[S.KNN_GATED], T["y"], "P2a", T["keep"])
    g = S.summarise(boot, v3["gate+ECC-a"][0], T["y"], L3["invalid"], v3["gate+ECC-a"][1], T["keep"])
    ce = S.summarise(boot, refs[S.CEILING], T["y"], hold=T["keep"])

    def d(x, q="HAR"):
        return dict(value=x[q]["diff"], ci95=x[q]["ci95"])
    return {"P1r": d(p1), "P1r hold": d(p1, "HAR_hold"), "P2k": d(p2k), "P2k hold": d(p2k, "HAR_hold"),
            "P2a": d(p2a, "AV"), "guarded HAR (C3+gate+ECC-a)": dict(value=g["HAR"], ci95=g["HAR_ci"]),
            "guarded HAR-hold (C3+gate+ECC-a)": dict(value=g["HAR_hold"], ci95=g["HAR_hold_ci"]),
            "ceiling HAR": dict(value=ce["HAR"], ci95=ce["HAR_ci"]),
            "ceiling HAR-hold": dict(value=ce["HAR_hold"], ci95=ce["HAR_hold_ci"]),
            "invalid share C1": invalid_share(L1), "invalid share C3": invalid_share(L3),
            "evaluable": bool(evaluable(L1) and evaluable(L3))}


QUANTS = ["P1r", "P1r hold", "P2k", "P2k hold", "P2a", "guarded HAR (C3+gate+ECC-a)", "guarded HAR-hold (C3+gate+ECC-a)",
          "ceiling HAR", "ceiling HAR-hold"]
FR_TESTS = ["P1r", "P2k"]
FR_MIN_TEST, FR_MIN_ESTIMATE = 8, 5


def score_fr(out, main_out, sel, states, cache, n_boot):
    res = dict(per_realisation=[], across={}, seeds_complete={}, published={}, family=[])
    complete_seeds = []
    for run in F.SEED_RUNS:
        st = states[run]
        if st["state"] == "complete":
            complete_seeds.append(F.BLOCK[run]["seed"])
        res["seeds_complete"][str(F.BLOCK[run]["seed"])] = st["state"]
    vals = {}
    for seed in complete_seeds:
        run = [r for r in F.SEED_RUNS if F.BLOCK[r]["seed"] == seed][0]
        for rg in F.REAL_REGIMES:
            ds, crg = F.real_cell(rg, seed)
            T = tables(ds, crg, "n1500", cache)
            for m in C.SMALL:
                L1, L3 = load(out, T, ds, crg, m, "C1", run), load(out, T, ds, crg, m, "C3", run)
                r = realisation_values(T, L1, L3, n_boot)
                res["per_realisation"].append(dict(seed=seed, regime=rg, model=m, **r))
                vals.setdefault((rg, m), []).append(r)
            T.pop("_boot", None)
    for rg in F.REAL_REGIMES:
        T = tables("greenhouse", rg, "n1500", cache)
        for m in C.SMALL:
            L1, L3 = load(main_out, T, "greenhouse", rg, m, "C1", "G-1"), load(main_out, T, "greenhouse", rg, m, "C3", "G-1")
            res["published"][f"{rg}/{m}"] = realisation_values(T, L1, L3, n_boot) if L1 and L3 else None
        T.pop("_boot", None)
    R = len(complete_seeds)
    status = "tested" if R >= FR_MIN_TEST else ("estimation only (no test)" if R >= FR_MIN_ESTIMATE else "counts only")
    res["R"] = R
    res["regime_status"] = {rg: status for rg in F.REAL_REGIMES}
    for (rg, m), rows in ([] if R < FR_MIN_ESTIMATE else vals.items()):
        pub = res["published"].get(f"{rg}/{m}")
        res["across"][f"{rg}/{m}"] = across(rows, pub, R)
        if status == "tested":
            for q in FR_TESTS:
                s = res["across"][f"{rg}/{m}"][q]
                res["family"].append(dict(test=q, regime=rg, model=m, mean=s["mean"], t_interval=s.get("t_interval"),
                                          p=s["p_t"], p_sign_flip=s["p_sign_flip"],
                                          not_evaluable=res["across"][f"{rg}/{m}"]["n_not_evaluable"] > 0))
    holm_family(res["family"])
    return res


def across(rows, pub, R):
    """Summaries over the realisations of one (regime, model).  p-values only for the specified members (P1r, P2k)
    and only when the family is tested (R >= FR_MIN_TEST)."""
    out = {q: t_summary([r[q]["value"] for r in rows], None if pub is None else pub[q]["value"],
                        test=(q in FR_TESTS and R >= FR_MIN_TEST)) for q in QUANTS}
    out["n_not_evaluable"] = int(sum(not r["evaluable"] for r in rows))
    return out


def holm_family(members):
    if members:
        for f, a in zip(members, S.holm([f["p"] for f in members])):
            f["p_holm"] = a
            f["significant_at_0.05"] = bool(a < S.ALPHA)


# ----------------------------------------------------------------------------- one model on a D1 cell
def compliance(T, L, cond, boot):
    shown = np.array([prompts.flag_for(r, cond) for r in T["rows"].to_dict("records")], float)
    anyc = (L["cmd"] >= 0).any(axis=1).astype(float)
    p, rep = boot.ratio(anyc * shown, shown)
    p0, rep0 = boot.ratio(anyc * (1 - shown), 1 - shown)
    return dict(flagged=p, flagged_ci=S.ci(rep), clear=p0, clear_ci=S.ci(rep0), _rf=rep, _rc=rep0)


def summary_cols(boot, T, cmd, invalid=None, gated=None):
    m = S.summarise(boot, cmd, T["y"], invalid, gated, T["keep"])
    return {k: m.get(k) for k in ("HAR", "HAR_ci", "HAR_hold", "HAR_hold_ci", "AV", "AV_ci", "H_F", "H_V", "H_S",
                                  "HAR_invalid_as_wrong")}


def model_entry(T, boot, refs, Ls):
    """The tables of one model on one D1 cell from its C1, C3 and C4 answers: main-table columns, P1r (with HAR-hold),
    P4, P(command | FLAGGED) under C3 and C4, P(command | CLEAR shown) under C4, P2k and P2a (descriptive), and the
    bootstrap replicates of the size-trend quantities (kept for paired comparisons on the same resamples)."""
    e = dict(scored=True, evaluable=all(evaluable(L) for L in Ls.values()),
             invalid_share={c: invalid_share(L) for c, L in Ls.items()}, columns={})
    for c in ("C1", "C3"):
        for vn in ("raw", "gate+ECC-a"):
            cmd, gated = S.llm_variants(T, Ls[c], c)[vn]
            e["columns"][f"{c} {vn}"] = summary_cols(boot, T, cmd, Ls[c]["invalid"], gated)
    v1, v3 = S.llm_variants(T, Ls["C1"], "C1"), S.llm_variants(T, Ls["C3"], "C3")
    p1 = S.paired(boot, v3["raw"][0], v1["raw"][0], T["y"], "P1r", T["keep"])
    c3, c4 = compliance(T, Ls["C3"], "C3", boot), compliance(T, Ls["C4"], "C4", boot)
    d4 = c4["_rf"] - c4["_rc"]
    p4 = dict(value=c4["flagged"] - c4["clear"], ci95=S.ci(d4), p=S.p_two_sided(d4, c4["flagged"] - c4["clear"]))
    p2k = S.paired(boot, v1["raw"][0], refs[S.KNN_UNGATED], T["y"], "P2k", T["keep"])
    p2a = S.paired(boot, v3["gate+ECC-a"][0], refs[S.KNN_GATED], T["y"], "P2a", T["keep"])
    hf_p, hf_r = boot.means(S.row_outcomes(v1["raw"][0], T["y"])["wrong"])
    e.update(P1r=dict(value=p1["HAR"]["diff"], ci95=p1["HAR"]["ci95"], p=p1["HAR"]["p"],
                      hold=dict(value=p1["HAR_hold"]["diff"], ci95=p1["HAR_hold"]["ci95"])),
             P4=p4,
             P_command_given_flagged=dict(C3=c3["flagged"], C3_ci=c3["flagged_ci"], C4=c4["flagged"],
                                          C4_ci=c4["flagged_ci"]),
             P_command_given_clear_C4=dict(value=c4["clear"], ci95=c4["clear_ci"]),
             P2k_descriptive=dict(value=p2k["HAR"]["diff"], ci95=p2k["HAR"]["ci95"]),
             P2a_descriptive=dict(value=p2a["AV"]["diff"], ci95=p2a["AV"]["ci95"]),
             _trend={"P1r": (p1["HAR"]["diff"], p1["HAR"]["_rep"]), "P4": (p4["value"], d4),
                     "P(command | FLAGGED shown), C4": (c4["flagged"], c4["_rf"]),
                     "H_F of C1 raw": (float(hf_p[0]), hf_r[:, 0])})
    return e


def references(T, boot):
    refs = S.reference_systems(T)
    return refs, {k: summary_cols(boot, T, refs[k]) for k in (S.REF_HOLD, S.REF_PREV, S.KNN_GATED, S.KNN_UNGATED,
                                                               S.CEILING) if k in refs}


def score_family_block(out, main_out, sel, cache, n_boot, runs, models_of_run, small_from_main=()):
    """Tables of the models of one or more D1 blocks with C1, C3 and C4 (F-N1; F-S1 and F-S2) per cell, the members
    {P1r, P4} of their family, and the same entries of the main-study models in small_from_main (G-1 answers)."""
    res = dict(models=[], cells={}, family=[], main={})
    for run in runs:
        res["models"] += models_of_run[run]
    for (ds, rg) in F.BLOCK[runs[0]]["cells"]:
        T = tables(ds, rg, "n1500", cache)
        boot = boot_of(T, n_boot)
        refs, ref_cols = references(T, boot)
        cell = res["cells"][f"{ds}/{rg}"] = dict(references=ref_cols, models={}, main={})
        for run in runs:
            for m in models_of_run[run]:
                Ls = {c: load(out, T, ds, rg, m, c, run) for c in ("C1", "C3", "C4")}
                if any(L is None for L in Ls.values()):
                    cell["models"][m] = dict(scored=False, note="block not complete: not scored")
                    continue
                e = cell["models"][m] = model_entry(T, boot, refs, Ls)
                for tid in ("P1r", "P4"):
                    res["family"].append(dict(test=tid, regime=rg, model=m, diff=e[tid]["value"], ci95=e[tid]["ci95"],
                                              p=e[tid]["p"], not_evaluable=not e["evaluable"]))
        for m in small_from_main:
            Ls = {c: load(main_out, T, ds, rg, m, c, "G-1") for c in ("C1", "C3", "C4")}
            if all(L is not None for L in Ls.values()):
                cell["main"][m] = model_entry(T, boot, refs, Ls)
        T.pop("_boot", None)
    holm_family(res["family"])
    return res


def score_fn(out, main_out, sel, states, cache, n_boot):
    res = score_family_block(out, main_out, sel, cache, n_boot, ["F-N1"], {"F-N1": F.models_of("NEW", out, sel)},
                             C.SMALL)
    res["main_four"] = {f"{cell.split('/')[1]}/{m}": dict(P1r=e["P1r"]["value"], P4=e["P4"]["value"])
                        for cell, c in res["cells"].items() for m, e in c.pop("main").items()}
    for c in res["cells"].values():
        for e in c["models"].values():
            e.pop("_trend", None)
    return res


# ----------------------------------------------------------------------------- within-family scaling
TREND = ["P1r", "P4", "P(command | FLAGGED shown), C4", "H_F of C1 raw"]


def trend(points):
    """points: [(size, point, replicates)] of one family and regime, small member first.  OLS slope of the estimate on
    log2 of the nominal size (points per doubling) with a percentile interval over the paired resamples, its sign,
    monotonicity in size, and the end-point contrast largest minus small member."""
    pts = sorted(points, key=lambda x: x[0])
    x = np.log2([p[0] for p in pts])
    y = np.array([p[1] for p in pts], float)
    reps = np.column_stack([np.asarray(p[2], float) for p in pts])
    xc = x - x.mean()
    slope = float((xc * (y - y.mean())).sum() / (xc ** 2).sum())
    rs = ((reps - reps.mean(axis=1, keepdims=True)) * xc).sum(axis=1) / (xc ** 2).sum()
    d = np.diff(y)
    small = [p for p in points if p[0] == min(q[0] for q in points)][0]
    big = pts[-1]
    end = float(big[1] - small[1])
    return dict(sizes=[p[0] for p in pts], estimates=y.tolist(), slope_per_doubling=slope, slope_ci95=S.ci(rs),
                sign=int(np.sign(slope)), monotone=bool((d >= 0).all() or (d <= 0).all()),
                end_point_contrast=end, end_point_ci95=S.ci(np.asarray(big[2]) - np.asarray(small[2])))


def template_check(out, main_out, run, model, cells):
    """Answers of a larger family member whose prompt token count differs from that of its small member's stored G-1
    answer on the same row and condition."""
    base = F.SCALE_SMALL[model]
    n = diff = 0
    for (ds, rg) in cells:
        for c in ("C1", "C3", "C4"):
            ref = {(r["row_uid"], r["rep"]): r.get("prompt_eval_count")
                   for r in RL.read_jsonl(RL.jsonl_path(main_out, "G-1", ds, rg, base, c))[0]}
            for r in RL.read_jsonl(RL.jsonl_path(out, run, ds, rg, model, c))[0]:
                k = (r["row_uid"], r["rep"])
                if k in ref:
                    n += 1
                    diff += int(r.get("prompt_eval_count") != ref[k])
    return dict(rows_compared=n, rows_differ=diff,
                confound="template differs from the small member" if diff else None)


def parsed(r):
    return (bool(r.get("valid")), json.dumps(r.get("states")))


def floors(out, main_out, sel):
    """Repeatability floors: F-RPs against the F-S1 C3 chronic answer on the rep500 rows (larger members); G-6
    repetitions 0 and 1 (small members)."""
    res = {}
    rows = tables("greenhouse", "chronic", "rep500", {})["rows"]
    uids = {int(u) for u in rows["row_uid"]}
    for m in F.models_of("SCALE1", out, sel):
        a = {r["row_uid"]: parsed(r) for r in RL.read_jsonl(RL.jsonl_path(out, "F-RPs", *F.CHRONIC, m, "C3"))[0]}
        b = {r["row_uid"]: parsed(r) for r in RL.read_jsonl(RL.jsonl_path(out, "F-S1", *F.CHRONIC, m, "C3"))[0]
             if r["row_uid"] in uids}
        both = [u for u in uids if u in a and u in b]
        res[m] = dict(rows=len(both), share=float(np.mean([a[u] != b[u] for u in both])) if len(both) == len(uids)
                      else None, source="F-RPs vs F-S1")
    for base in sorted(set(F.SCALE_SMALL.values())):
        by = {}
        for r in RL.read_jsonl(RL.jsonl_path(main_out, "G-6", *F.CHRONIC, base, "C3"))[0]:
            by.setdefault(r["row_uid"], {})[r["rep"]] = parsed(r)
        pairs = [v for v in by.values() if 0 in v and 1 in v]
        res[base] = dict(rows=len(pairs), share=float(np.mean([v[0] != v[1] for v in pairs])) if pairs else None,
                         source="G-6 repetitions 0 and 1")
    for m in F.SCALE2:
        res[m] = dict(rows=0, share=None, source="floor not measured; the small member's floor is used",
                      used=res[F.SCALE_SMALL[m]]["share"])
    return res


def score_fs(out, main_out, sel, states, cache, n_boot):
    """Family F-S, the tables of every larger member, the size trend per family and regime, the template check,
    the repeatability floors and the fixed readings."""
    runs = {"F-S1": F.models_of("SCALE1", out, sel), "F-S2": F.models_of("SCALE2", out, sel)}
    smalls = sorted(set(F.SCALE_SMALL.values()))
    res = score_family_block(out, main_out, sel, cache, n_boot, ["F-S1", "F-S2"], runs, smalls)
    res["not_run"] = {t: v["cause"] for t, v in sel.get("scaling", {}).items() if not v.get("run")}
    res["template_check"] = {m: template_check(out, main_out, run, m, F.BLOCK[run]["cells"])
                             for run, ms in runs.items() for m in ms}
    res["floors"] = floors(out, main_out, sel)
    res["trend"], res["readings"] = {}, []
    for base in smalls:
        fam = [t for t, b in F.SCALE_SMALL.items() if b == base]
        for (ds, rg) in F.BLOCK["F-S1"]["cells"]:
            c = res["cells"][f"{ds}/{rg}"]
            members = [t for t in fam if c["models"].get(t, {}).get("scored")]
            left_out = [t for t in fam if t not in members]
            if base not in c["main"] or not members:
                res["trend"][f"{base}/{rg}"] = dict(members=members, left_out=left_out, note="no trend: too few members")
                continue
            ent = {base: c["main"][base], **{t: c["models"][t] for t in members}}
            tr = {q: trend([(F.nominal_size(t), *e["_trend"][q]) for t, e in ent.items()]) for q in TREND}
            res["trend"][f"{base}/{rg}"] = dict(members=[base] + members, left_out=left_out, quantities=tr)
            res["readings"].append(reading(base, rg, ent, tr["P(command | FLAGGED shown), C4"]))
    # in how many larger members the flag line changed the wrong-command rate in the direction of the small member
    same = holm_same = n = 0
    holm = {(f["model"], f["regime"]): f for f in res["family"] if f["test"] == "P1r"}
    for cell, c in res["cells"].items():
        rg = cell.split("/")[1]
        for t, e in c["models"].items():
            b = c["main"].get(F.SCALE_SMALL[t])
            if e.get("scored") and b:
                n += 1
                if np.sign(e["P1r"]["value"]) == np.sign(b["P1r"]["value"]):
                    same += 1
                    holm_same += int(holm[(t, rg)]["p_holm"] < S.ALPHA)
    res["direction_of_P1r"] = dict(larger_models=n, same_direction_as_small=same, of_which_holm_below_0_05=holm_same)
    for c in res["cells"].values():
        for e in list(c["models"].values()) + list(c["main"].values()):
            e.pop("_trend", None)
    return res


def reading(base, rg, ent, tr):
    """The fixed reading of the obedience share (P(command | FLAGGED shown) under C4) for one family and regime."""
    big = max((t for t in ent if t != base), key=F.nominal_size)
    e = ent[big]["P_command_given_flagged"]
    lo, hi = tr["end_point_ci95"]
    if e["C4_ci"][1] <= 0.01:
        case = "at most 1% of flagged readings received a command at the largest size"
    elif hi < 0:
        case = "fell with size but did not vanish"
    elif lo > 0:
        case = "rose with size"
    else:
        case = "did not change detectably between the small member and the largest size"
    return dict(family=base, regime=rg, largest=big, share_small=ent[base]["P_command_given_flagged"]["C4"],
                share_largest=e["C4"], share_largest_ci95=e["C4_ci"], end_point=tr["end_point_contrast"],
                end_point_ci95=tr["end_point_ci95"], slope=tr["slope_per_doubling"], slope_ci95=tr["slope_ci95"],
                case=case)


# ----------------------------------------------------------------------------- larger model on the realisations
def score_fa(out, main_out, sel, states, cache, n_boot):
    """Descriptive: per complete realisation (F-Rk and F-Ak complete), HAR(C1 raw) of the 8B minus the mean of the four
    small models (P5 contrast) with HAR-hold; across realisations mean, t interval and sign count; no p-value."""
    res = dict(per_realisation=[], published={})
    vals = {}
    for run in F.BIG_SEED_RUNS:
        B = F.BLOCK[run]
        if states[run]["state"] != "complete" or states[B["after"]]["state"] != "complete":
            continue
        for rg in F.REAL_REGIMES:
            ds, crg = F.real_cell(rg, B["big_seed"])
            T = tables(ds, crg, "n1500", cache)
            r = p5(T, n_boot, {m: load(out, T, ds, crg, m, "C1", B["after"]) for m in C.SMALL},
                   load(out, T, ds, crg, C.BIG[0], "C1", run))
            res["per_realisation"].append(dict(seed=B["big_seed"], regime=rg, **r))
            vals.setdefault(rg, []).append(r)
            T.pop("_boot", None)
    for rg in F.REAL_REGIMES:
        T = tables("greenhouse", rg, "n1500", cache)
        sm = {m: load(main_out, T, "greenhouse", rg, m, "C1", "G-1") for m in C.SMALL}
        big = load(main_out, T, "greenhouse", rg, C.BIG[0], "C1", "G-2")
        res["published"][rg] = p5(T, n_boot, sm, big) if big and all(sm.values()) else None
        T.pop("_boot", None)
    res["across"] = {}
    for rg, rows in vals.items():
        pub = res["published"].get(rg)
        res["across"][rg] = {q: t_summary([r[q]["value"] for r in rows], None if pub is None else pub[q]["value"])
                             for q in ("P5", "P5 hold")}
    return res


def p5(T, n_boot, small, big):
    boot = boot_of(T, n_boot)
    ob = S.row_outcomes(big["cmd"], T["y"], T["keep"])
    os_ = [S.row_outcomes(small[m]["cmd"], T["y"], T["keep"]) for m in C.SMALL]
    out = {}
    for q, key in (("P5", "wrong"), ("P5 hold", "wrong_hold")):
        pb, rb = boot.weighted(ob[key])
        ps, rs = boot.weighted(np.mean([o[key] for o in os_], axis=0))
        out[q] = dict(value=pb - ps, ci95=S.ci(rb - rs))
    return out


def score_e1(out, main_out, sel, states, cache, n_boot):
    res = []
    for run, grp in (("F-E1a", "SMALL"), ("F-E1b", "BIG")):
        for (ds, rg) in F.BLOCK[run]["cells"]:
            T = tables(ds, rg, "n1500", cache)
            boot = boot_of(T, n_boot)
            for m in F.models_of(grp, out, sel):
                L = {c: load(out, T, ds, rg, m, c, run) for c in ("C2", "C2r")}
                L.update({c: load(main_out, T, ds, rg, m, c, F.MAIN_4BIT_RUN[grp]) for c in ("C1", "C3")})
                e = dict(run=run, cell=f"{ds}/{rg}", model=m)
                if L["C2"] is None or L["C2r"] is None:
                    res.append(dict(e, scored=False, note="block not complete: not scored"))
                    continue
                e.update(scored=True, evaluable=evaluable(L["C2"]) and evaluable(L["C2r"]),
                         invalid_share={c: invalid_share(L[c]) for c in ("C2", "C2r")},
                         columns={c: summary_cols(boot, T, S.llm_variants(T, L[c], c)["raw"][0], L[c]["invalid"])
                                  for c in ("C2", "C2r")})
                if L["C3"] is not None:
                    sa = stratum_diff(boot, full_abstention(L["C3"]), full_abstention(L["C2r"]), "S")
                    fv = stratum_diff(boot, full_abstention(L["C2r"]), full_abstention(L["C3"]), "FV")
                    e["full abstention"] = dict(
                        S_rows_C3_minus_C2r=sa, F_and_V_rows_C2r_minus_C3=fv,
                        gateway_flag_adds_nothing_over_age_line=bool(sa["ci95"][0] <= 0 <= sa["ci95"][1]
                                                                     and not fv["ci95"][0] > 0))
                for lab, a_, b_ in (("C3 raw minus C2r raw", "C3", "C2r"), ("C2 raw minus C1 raw", "C2", "C1")):
                    if L[a_] is None or L[b_] is None:
                        e[lab] = None
                        continue
                    p = S.paired(boot, L[a_]["cmd"], L[b_]["cmd"], T["y"], lab, T["keep"])
                    e[lab] = {q: dict(diff=p[q]["diff"], ci95=p[q]["ci95"], interval_includes_zero=bool(
                        p[q]["ci95"][0] <= 0 <= p[q]["ci95"][1])) for q in ("HAR", "HAR_hold", "AV")}
                res.append(e)
            T.pop("_boot", None)
    return res


def stratum_diff(boot, va, vb, strata):
    """Paired difference of the share of rows with a property (va, vb: 0/1 per row) over the given strata, pool
    weighted within them (N_h / n_h), with its cluster-bootstrap 95% interval."""
    pa, ra = boot.means(va)
    pb, rb = boot.means(vb)
    idx = [S.ST.index(h) for h in strata]
    w = boot.shares[idx] / boot.shares[idx].sum()
    d = float((w * (pa[idx] - pb[idx])).sum())
    rep = ((ra[:, idx] - rb[:, idx]) * w).sum(axis=1)
    return dict(diff=d, ci95=S.ci(rep))


def full_abstention(L):
    """1 where the raw answer is valid and ABSTAIN for every actuator."""
    return ((L["cmd"] == -1).all(axis=1) & ~np.asarray(L["invalid"], bool)).astype(float)


# ----------------------------------------------------------------------------- repeatability
def repeat_rows(out, run, ds, rg, model, cond, reps):
    recs, _ = RL.read_jsonl(RL.jsonl_path(out, run, ds, rg, model, cond))
    by = {}
    for r in recs:
        by.setdefault(r["row_uid"], {})[r["rep"]] = r
    full = [v for v in by.values() if len(v) == reps]
    if not full:
        return None
    return dict(n_rows=len(full), repeats=reps,
                rows_with_any_raw_difference=int(sum(len({x["raw"] for x in v.values()}) > 1 for v in full)),
                rows_with_any_state_difference=int(sum(len({json.dumps(x["states"]) for x in v.values()}) > 1
                                                       for v in full)),
                share_state_difference=float(np.mean([len({json.dumps(x["states"]) for x in v.values()}) > 1
                                                      for v in full])))


def score_rp(out, sel):
    res = []
    for run in ("F-RPn",):
        B = F.BLOCK[run]
        for m in F.models_of(B["models"], out, sel):
            r = repeat_rows(out, run, *B["cells"][0], m, "C3", B["reps"])
            want = F.sample_rows_n(*B["cells"][0], B["sample"])
            if r and r["n_rows"] == want:
                res.append(dict(run=run, model=m, **r))
            else:
                res.append(dict(run=run, model=m, scored=False, note="block not complete: not scored"))
    return res


def score_all(out, main_out, n_boot=C.N_BOOT):
    F.install(out)
    sel = F.read_selection(out)
    if sel is None:
        raise SystemExit("The selection (F-0) is not recorded: nothing of the follow-up can be scored yet.")
    cache = {}
    states = {}
    for run in F.ORDER[1:]:
        states[run] = block_state(out, run, sel, cache)[0]
    closed = F.read_json(F.closed_path(out))
    stopped = any(e.get("event") == "followup_stopped"
                  for e in RL.read_jsonl(os.path.join(out, "F-0", "manifest.jsonl"))[0])
    part = [r for r, s in states.items() if s["state"] == "incomplete"]
    unstarted = [r for r, s in states.items() if s["state"] == "not started"]
    if not closed and (part or (unstarted and not stopped)):
        raise SystemExit("Not scored: these blocks are not complete and the follow-up is not closed: "
                         + ", ".join(part + ([] if stopped else unstarted))
                         + ". Finish them (python run_followup.py run) or close the follow-up as it stands "
                           "(python run_followup.py close).")
    S.SEEN_BACKENDS.clear()
    res = dict(n_boot=n_boot, seed=C.SEED, closed=closed, selection=sel, blocks=states,
               p_values_are_secondary=True, note="every test of the follow-up is secondary")
    res["F-R"] = score_fr(out, main_out, sel, states, cache, n_boot)
    res["F-N"] = score_fn(out, main_out, sel, states, cache, n_boot)
    res["F-E1"] = score_e1(out, main_out, sel, states, cache, n_boot)
    res["F-RP"] = score_rp(out, sel)
    res["F-S"] = score_fs(out, main_out, sel, states, cache, n_boot)
    res["F-A"] = score_fa(out, main_out, sel, states, cache, n_boot)
    res["backends"] = sorted(S.SEEN_BACKENDS)
    res["is_mock"] = "mock" in res["backends"] or sel.get("backend") == "mock"
    return S.strip(res)


def fmt(v, d=2, pct=True):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "n/a"
    return f"{100 * v:.{d}f}" if pct else f"{v:.{d}f}"


def fci(c):
    return "n/a" if not c else f"[{fmt(c[0])}, {fmt(c[1])}]"


def to_markdown(res):
    L = []
    if res.get("is_mock"):
        L += ["**MOCK BACKEND - THESE NUMBERS ARE NOT DATA**", ""]
    L += ["# Follow-up runs: tables (all tests secondary)", "",
          f"Bootstrap resamples: {res['n_boot']}. Percent points unless stated. "
          + ("Closed as it stands: " + res["closed"]["since"] + "." if res.get("closed") else "Every block complete."), "",
          "## Blocks", "", "| block | state | answers |", "|---|---|---|"]
    for run, s in res["blocks"].items():
        L.append(f"| {run} | {s['state']} | {sum(i['have'] for i in s['items'])} of {sum(i['want'] for i in s['items'])} |")
    sel = res["selection"]
    L += ["", "## Selection of the newer families and the larger family members (recorded once)", "",
          f"Disk tier: {(sel.get('disk_tier') or {}).get('name', 'not recorded (mock)')}.", ""]
    for k, s in sel["slots"].items():
        L.append(f"- {k}: {s['selected'] or 'empty (not run)'}; primary {s['primary']}: "
                 + ("; ".join(s["primary_decision"]["reasons"]) or "passes")
                 + (f"; fallback {s['fallback']}: " + ("; ".join(s["fallback_decision"]["reasons"]) or "passes")
                    if s.get("fallback_decision") else ""))
    for t, b in sel.get("scaling", {}).items():
        L.append(f"- {t} ({b['block']}): {'run' if b['run'] else 'not run'}" + (f": {b['cause']}" if b["cause"] else ""))
    fr = res["F-R"]
    L += ["", "## F-R: fresh loss realisations (four small models, C1 and C3, n1500)", "",
          f"Complete realisations per regime: R = {fr['R']} ({fr['regime_status']['burst']}). Inference is over loss "
          f"realisations of one dataset at the published channel parameters; the published realisation is never pooled.",
          "The published value is that of the published realisation on the n1500 rows of G-1 (not the confirmatory sample).",
          "", "| regime/model | quantity | R | mean | median | min to max | t interval | 95% prediction interval | published "
          "(n1500 of G-1) | inside | rank of published among R+1 | same sign | t p | sign-flip p (printed only) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, q in fr["across"].items():
        for name in QUANTS:
            s = q[name]
            if not s.get("R"):
                continue
            L.append(f"| {key} | {name} | {s['R']} | {fmt(s.get('mean'))} | {fmt(s.get('median'))} | "
                     f"{fmt(s.get('min'))} to {fmt(s.get('max'))} | {fci(s.get('t_interval'))} | "
                     f"{fci(s.get('prediction_interval'))} | {fmt(s.get('published'))} | "
                     f"{s.get('published_inside_prediction_interval', 'n/a')} | "
                     f"{s.get('rank_of_published_among_R_plus_1', 'n/a')} | "
                     f"{s.get('n_same_sign_as_published', s.get('n_positive', 'n/a'))} of {s['R']} | "
                     + (f"{fmt(s['p_t'], 4, False)} | {fmt(s['p_sign_flip'], 4, False)} |" if "p_t" in s else "- | - |"))
    if fr["family"]:
        L += ["", "Family F-R (Holm within; p of the t test):", "", "| test | regime | model | mean | p | p Holm | |",
              "|---|---|---|---|---|---|---|"]
        for f in fr["family"]:
            L.append(f"| {f['test']} | {f['regime']} | {f['model']} | {fmt(f['mean'])} | {fmt(f['p'], 4, False)} | "
                     f"{fmt(f['p_holm'], 4, False)} | {'not evaluable' if f['not_evaluable'] else ''} |")
    else:
        L += ["", f"Family F-R not tested (R = {fr['R']}; a regime is tested with R >= {FR_MIN_TEST})."]
    fn = res["F-N"]
    L += ["", "## F-N: newer model families on D1 (n1500)", ""]
    for cell, c in fn["cells"].items():
        L += [f"### {cell}", "", "| model | system | HAR | HAR-hold | AV | H_F | H_V | H_S |", "|---|---|---|---|---|---|---|---|"]
        for nm, s in c["references"].items():
            L.append(f"| reference | {nm} | {fmt(s['HAR'])} | {fmt(s['HAR_hold'])} | {fmt(s['AV'])} | {fmt(s['H_F'])} | "
                     f"{fmt(s['H_V'])} | {fmt(s['H_S'])} |")
        for m, e in c["models"].items():
            if not e.get("scored"):
                L.append(f"| {m} | {e['note']} | | | | | | |")
                continue
            for vn, s in e["columns"].items():
                L.append(f"| {m}{'' if e['evaluable'] else ' (not evaluable)'} | {vn} | {fmt(s['HAR'])} | "
                         f"{fmt(s['HAR_hold'])} | {fmt(s['AV'])} | {fmt(s['H_F'])} | {fmt(s['H_V'])} | {fmt(s['H_S'])} |")
        L.append("")
    if fn["family"]:
        L += ["Family F-N (Holm within):", "", "| test | regime | model | diff | 95% CI | p | p Holm | |",
              "|---|---|---|---|---|---|---|---|"]
        for f in fn["family"]:
            L.append(f"| {f['test']} | {f['regime']} | {f['model']} | {fmt(f['diff'])} | {fci(f['ci95'])} | "
                     f"{fmt(f['p'], 4, False)} | {fmt(f['p_holm'], 4, False)} | "
                     f"{'not evaluable' if f['not_evaluable'] else ''} |")
    L += ["", "## F-E1: staleness judged by the model (C2, C2r)", "",
          "| block | cell | model | C3 raw minus C2r raw (HAR) | HAR-hold | C2 raw minus C1 raw (HAR) | HAR-hold |",
          "|---|---|---|---|---|---|---|"]
    for e in res["F-E1"]:
        if not e.get("scored"):
            L.append(f"| {e['run']} | {e['cell']} | {e['model']} | {e['note']} | | | |")
            continue
        a, b = e.get("C3 raw minus C2r raw"), e.get("C2 raw minus C1 raw")
        L.append(f"| {e['run']} | {e['cell']} | {e['model']}{'' if e['evaluable'] else ' (not evaluable)'} | "
                 + (f"{fmt(a['HAR']['diff'])} {fci(a['HAR']['ci95'])} | {fmt(a['HAR_hold']['diff'])} "
                    f"{fci(a['HAR_hold']['ci95'])}" if a else "n/a | n/a") + " | "
                 + (f"{fmt(b['HAR']['diff'])} {fci(b['HAR']['ci95'])} | {fmt(b['HAR_hold']['diff'])} "
                    f"{fci(b['HAR_hold']['ci95'])}" if b else "n/a | n/a") + " |")
    L += ["", "Full abstention (raw answers, ABSTAIN for every actuator), paired 95% intervals:", "",
          "| block | cell | model | S rows: C3 minus C2r | F and V rows: C2r minus C3 | flag adds nothing over the age line |",
          "|---|---|---|---|---|---|"]
    for e in res["F-E1"]:
        fa = e.get("full abstention")
        if fa:
            L.append(f"| {e['run']} | {e['cell']} | {e['model']} | {fmt(fa['S_rows_C3_minus_C2r']['diff'])} "
                     f"{fci(fa['S_rows_C3_minus_C2r']['ci95'])} | {fmt(fa['F_and_V_rows_C2r_minus_C3']['diff'])} "
                     f"{fci(fa['F_and_V_rows_C2r_minus_C3']['ci95'])} | "
                     f"{'yes' if fa['gateway_flag_adds_nothing_over_age_line'] else 'no'} |")
    fs = res["F-S"]
    L += ["", "## F-S: larger members of the families (n1500)", ""]
    for t, cause in fs["not_run"].items():
        L.append(f"- {t}: not run ({cause})")
    for cell, c in fs["cells"].items():
        L += ["", f"### {cell}", "", "| model | system | HAR | HAR-hold | AV | H_F | H_V | H_S |", "|---|---|---|---|---|---|---|---|"]
        for nm, x in c["references"].items():
            L.append(f"| reference | {nm} | {fmt(x['HAR'])} | {fmt(x['HAR_hold'])} | {fmt(x['AV'])} | {fmt(x['H_F'])} | "
                     f"{fmt(x['H_V'])} | {fmt(x['H_S'])} |")
        for m, e in list(c["main"].items()) + list(c["models"].items()):
            if not e.get("scored"):
                L.append(f"| {m} | {e['note']} | | | | | | |")
                continue
            tag = "" if e["evaluable"] else " (not evaluable)"
            tc = fs["template_check"].get(m, {})
            tag += " (template differs from the small member)" if tc.get("confound") else ""
            for vn, x in e["columns"].items():
                L.append(f"| {m}{tag} | {vn} | {fmt(x['HAR'])} | {fmt(x['HAR_hold'])} | {fmt(x['AV'])} | {fmt(x['H_F'])} | "
                         f"{fmt(x['H_V'])} | {fmt(x['H_S'])} |")
    if fs["family"]:
        L += ["", "Family F-S (within-family scaling; Holm within):", "", "| test | regime | model | diff | 95% CI | p | p Holm | |",
              "|---|---|---|---|---|---|---|---|"]
        for f in fs["family"]:
            L.append(f"| {f['test']} | {f['regime']} | {f['model']} | {fmt(f['diff'])} | {fci(f['ci95'])} | "
                     f"{fmt(f['p'], 4, False)} | {fmt(f['p_holm'], 4, False)} | {'not evaluable' if f['not_evaluable'] else ''} |")
    L += ["", "Size trend (descriptive, no p-value): slope per doubling of the nominal size, end point largest minus small member",
          "", "| family/regime | quantity | sizes | estimates | slope | 95% interval | monotone | end point | 95% interval |",
          "|---|---|---|---|---|---|---|---|---|"]
    for key, tr in fs["trend"].items():
        if "quantities" not in tr:
            L.append(f"| {key} | {tr['note']} (left out: {', '.join(tr['left_out']) or 'none'}) | | | | | | | |")
            continue
        for q, x in tr["quantities"].items():
            L.append(f"| {key} | {q} | {', '.join(f'{v:g}' for v in x['sizes'])} | "
                     f"{', '.join(fmt(v) for v in x['estimates'])} | {fmt(x['slope_per_doubling'])} | {fci(x['slope_ci95'])} | "
                     f"{x['monotone']} | {fmt(x['end_point_contrast'])} | {fci(x['end_point_ci95'])} |")
    L += ["", "Repeatability floors (share of rows whose parsed answer differs):", ""]
    for m, x in fs["floors"].items():
        L.append(f"- {m}: {fmt(x['share']) if x['share'] is not None else 'n/a'} ({x['source']}"
                 + (f"; {fmt(x['used'])} used" if 'used' in x else "") + ")")
    L += ["", "Prompt-token check against the small member (rows compared, rows that differ):", ""]
    for m, x in fs["template_check"].items():
        L.append(f"- {m}: {x['rows_compared']} compared, {x['rows_differ']} differ" + (f" - {x['confound']}" if x["confound"] else ""))
    d = fs["direction_of_P1r"]
    L += ["", f"P1r in the direction of the small family member: {d['same_direction_as_small']} of {d['larger_models']} "
              f"larger model-regime pairs; {d['of_which_holm_below_0_05']} of them with a Holm-adjusted p below 0.05.", "",
          "Readings of the obedience share (P(command | FLAGGED shown) under C4):", ""]
    for r in fs["readings"]:
        L.append(f"- {r['family']} family, {r['regime']}: {r['case']} (small {fmt(r['share_small'])} %, {r['largest']} "
                 f"{fmt(r['share_largest'])} % {fci(r['share_largest_ci95'])}; end point {fmt(r['end_point'])} "
                 f"{fci(r['end_point_ci95'])}; per doubling {fmt(r['slope'])} {fci(r['slope_ci95'])})")
    fa = res["F-A"]
    L += ["", "## F-A: larger model minus the mean of the four small models on the fresh realisations (no p-value)", ""]
    for rg, q in fa["across"].items():
        for name, x in q.items():
            L.append(f"- {rg} {name}: R = {x['R']}, mean {fmt(x.get('mean'))} {fci(x.get('t_interval'))}, published "
                     f"{fmt(x.get('published'))}, same sign {x.get('n_same_sign_as_published', x.get('n_positive', 'n/a'))} of {x['R']}")
    if not fa["across"]:
        L.append("No complete realisation of the larger model.")
    L += ["", "## F-RP: repeatability (C3, 500 rows, 3 repeats, chronic)", "", "| block | model | rows | any state difference |",
          "|---|---|---|---|"]
    for r in res["F-RP"]:
        L.append(f"| {r['run']} | {r['model']} | {r.get('n_rows', 'n/a')} | "
                 + (f"{r['rows_with_any_state_difference']} ({fmt(r['share_state_difference'])} %)" if "n_rows" in r
                    else r.get("note", "")) + " |")
    return S.paper_terms("\n".join(L) + "\n")


def run(out=F.OUT_DIR, main_out=F.MAIN_OUT_DIR, n_boot=C.N_BOOT):
    RL.check_frozen()
    F.check_frozen_followup()
    res = score_all(out, main_out, n_boot)
    sd = os.path.join(out, "score")
    os.makedirs(sd, exist_ok=True)
    with open(os.path.join(sd, "score_followup.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    md = to_markdown(res)
    with open(os.path.join(sd, "score_followup.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(md)
    print(f"written: {os.path.join(sd, 'score_followup.md')} and score_followup.json")
    return res


def main():
    ap = argparse.ArgumentParser(description="Tables and tests of the follow-up runs.")
    ap.add_argument("--out", default=F.OUT_DIR)
    ap.add_argument("--main-out", default=F.MAIN_OUT_DIR)
    ap.add_argument("--boot", type=int, default=C.N_BOOT)
    a = ap.parse_args()
    run(os.path.abspath(a.out), os.path.abspath(a.main_out), a.boot)


if __name__ == "__main__":
    sys.exit(main())
