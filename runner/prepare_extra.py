"""prepare_extra.py - CPU step.  Builds the work orders of the two added cells.

    python prepare_extra.py                     # both cells (refuses to overwrite an existing work order)
    python prepare_extra.py --cell agc trace    # one cell
    python prepare_extra.py --side-files-only   # only the REF-Prev side files, their hashes and call_counts_extra.json
    python prepare_extra.py --snapshots         # (re)write the D2-P prompt snapshots in tests/snapshots_d2/
    python prepare_extra.py --freeze-d2p        # mark the pinned D2-P prompt files as frozen

D1-T3 (greenhouse / trace) is built by prepare.build, the code path of the D1 work orders, with the real link as the
delivery plug-in.  D2-P (agc / trace) is built by build_d2p below: the same steps and the same sample draw, with the
D2-P estimator (estimator_d2.py), strata defined by the declared rule, extra columns for the references and the clock
line, and the time of day of every retrieved case (a past fact of the delivered knowledge base).
Both cells: knowledge base = delivered slots of [0, 22,752), pool = [22,752, 37,580).
Output: work/workorder_<cell>.csv + .meta.json, work/refprev_<cell>.csv, work/sidefiles_extra.sha256.json,
work/call_counts_extra.json.  The files of the main study are never written.
"""
import config as C            # first import: stops with a plain message on a Python that is too old

import argparse
import hashlib
import json
import os
import platform

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.tree import DecisionTreeClassifier

import cells_extra as CX
import datasets
import estimator as est
import estimator_d2 as ED
import prepare


def _meta_extra(meta, series_n):
    meta["pool"] = dict(first_slot=CX.KB_SLOTS, end_slot_exclusive=series_n, n_pool=series_n - CX.KB_SLOTS)
    meta["delivery"] = dict(file=os.path.relpath(CX.T3_FILE, C.HERE).replace(os.sep, "/"), sha256=CX.file_sha(CX.T3_FILE),
                            n_slots=CX.T3_SLOTS, rule=CX.T3_RULE)
    return meta


def build_d1_t3(write=True, verbose=True):
    """D1 under the real link, by the code path of the D1 work orders; calibration check recorded in the meta file."""
    with CX.plugins():
        df, wo, meta, X = prepare.build("greenhouse", "trace", verbose=verbose, write=False, parts=True)
    chk = est.calibration_check(X["E"])
    meta["calibration_check"] = dict(before=chk, refit=None, after=chk,
                                     note="passes: no refit; the unweighted fit of the frozen estimator stands")
    if not chk["passes"]:
        # The weighted refit of the calibration rule is implemented for D2-P (estimator_d2.calibrate_with_check).  At
        # the freeze the check passes on D1 under the real link; if it did not, the flags of this work order would be
        # wrong, so the build stops here.
        raise SystemExit(f"greenhouse/trace: the calibration check triggers (difference {chk['difference']:+.4f}); "
                         f"the work order is not written.")
    _meta_extra(meta, X["s"]["n"])
    if write:                                        # the bytes prepare.build hashed (write=False hashes the same text)
        txt = wo.to_csv(None, index=False, float_format="%.12g", lineterminator="\n")
        assert hashlib.sha256(txt.encode("utf-8")).hexdigest() == meta["workorder_sha256"]
        os.makedirs(C.WORK_DIR, exist_ok=True)
        with open(C.work_path("greenhouse", "trace"), "w", encoding="utf-8", newline="\n") as f:
            f.write(txt)
        with open(C.meta_path("greenhouse", "trace"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=1)
    return df, wo, meta, X


def d2p_cases_json(KB, slots_json, clock):
    """The retrieved cases of one D2-P row: those of the D1 work orders plus the time of day of each case (the clock of
    its knowledge-base slot, i.e. of an earlier, delivered reading)."""
    cases = json.loads(prepare.cases_json(KB, slots_json))
    for c in cases:
        c["clock"] = str(clock[c["slot"]])
    return json.dumps(cases, separators=(",", ":"))


def build_d2p(write=True, verbose=True, parts=False, scramble=None):
    """D2-P under the real link.  scramble(series) (tests only): changes the true series before anything is derived."""
    dataset, regime = "agc", "trace"
    with CX.plugins():
        series, d = datasets.load(dataset, regime)
    if scramble is not None:
        series = scramble(series)
    s = est.derive(series, d)
    kb_n, n = s["kb_n"], s["n"]
    assert kb_n == CX.KB_SLOTS and n == CX.T3_SLOTS
    P = slice(kb_n, None)
    assert np.all(s["U"][P] >= 0), "a pool slot has no earlier delivery"
    hour = series.df["hour"].to_numpy()
    rule_held = ED.rule(s["xh"], hour)                       # the rule applied to the held reading at the current hour
    held_all = s["k"] > 0
    st_all = np.where(s["d"], "F", np.where(np.any(rule_held != s["y"], axis=1), "S", "V"))
    st = st_all[P]
    k = s["k"][P]
    eid = est.episodes(k)
    row_uid = np.arange(n - kb_n)
    E = ED.build_estimator_d2(s, hour)
    r, g = E["r"][P], E["g"][P]
    held = k > 0
    flags = {c: ((g >= c) & held).astype(int) for c in C.C_LIST}
    # control-law tree (depth rule of the second dataset: {2, 3, 4} on the last 20% of delivered knowledge-base rows)
    kb_mask = np.zeros(n, bool)
    kb_mask[:kb_n] = s["d"][:kb_n]
    depth, depth_info = est.select_depth(s, kb_mask)
    trees = est.fit_trees(s, kb_mask, depth)
    dec = est.tree_predict(trees, s["x"])
    # depth-6 tree with hour (reference of the claim guard)
    Z = np.column_stack([s["x"], hour])
    t6 = [DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, random_state=0).fit(Z[kb_mask], s["y"][kb_mask, a])
          for a in range(s["y"].shape[1])]
    Zh = np.column_stack([s["xh"], hour])
    tree6h = np.column_stack([t.predict(Zh) for t in t6]).astype(int)
    # Markov form of the gate (token states = decisions of the on-node tree; pairs and outcome of D2-P)
    MK = est.markov_gate(s, dict(dec=dec, I=E["I"], M=E["M"], outcome=E["outcome"]))
    KB = est.build_kb(s)
    keys, sig = series.actuator_keys, series.signals

    df = pd.DataFrame(dict(dataset=dataset, regime=regime, row_uid=row_uid, slot=np.arange(kb_n, n),
                           delivered=s["d"][P].astype(int), k=k, stratum=st, episode=eid))
    df["cluster"] = np.where(held, "E" + pd.Series(eid).astype(str), "B" + pd.Series(row_uid // C.BLOCK_F).astype(str))
    df["age_minutes"] = k * series.slot_minutes
    df["hour"] = hour[P]
    df["clock"] = series.df["clock"].to_numpy()[P]
    df["r"], df["g"] = r, g
    df["flag_c003"], df["flag_c005"], df["flag_c010"] = flags[0.03], flags[0.05], flags[0.10]
    df["g_markov"] = MK["g"][P]
    df["flag_markov"] = ((MK["g"][P] >= C.C_PRIMARY) & held).astype(int)
    for j, c in enumerate(sig):
        df["held_" + c] = s["xh"][P][:, j]
    held_dec = dec[s["Uc"]][P]                       # token computed on the node at the last delivery
    df["token"] = est.token_code(held_dec)
    tree_cmd = est.tree_predict(trees, s["xh"][P])
    assert np.array_equal(tree_cmd, held_dec)
    hold = s["y"][s["Uc"]][P]
    onoff = np.array(["OFF", "ON"])
    for a, key in enumerate(keys):
        df["tok_" + key] = onoff[held_dec[:, a]]
        df["votes_" + key] = KB["votes"][:, a]
        df["tree_" + key] = onoff[tree_cmd[:, a]]
        df["hold_" + key] = onoff[hold[:, a]]
        df["true_" + key] = onoff[s["y"][P][:, a]]
        df["rule_" + key] = onoff[rule_held[P][:, a]]
        df["tree6h_" + key] = onoff[tree6h[P][:, a]]
    df["nb_tie5"] = KB["tie5"].astype(int)
    df["nb_slots"] = [json.dumps([int(v) for v in KB["kb_slot"][row]]) for row in KB["ind"]]

    smp, N, sinfo = prepare.draw_samples(dataset, regime, row_uid, st, eid, flags[C.C_PRIMARY], series.n_v)
    for name, o in smp.items():
        df["in_" + name] = o["member"].astype(int)
        if o["w"] is not None:
            df["w_" + name] = o["w"]
            df["permflag_" + name] = o["perm"]
    keep = np.zeros(len(df), bool)
    for o in smp.values():
        keep |= o["member"]
    wo = df[keep].reset_index(drop=True)
    clock = series.df["clock"].to_numpy()
    wo["neighbours"] = wo["nb_slots"].map(lambda sj: d2p_cases_json(KB, sj, clock))
    txt = wo.to_csv(None, index=False, float_format="%.12g", lineterminator="\n")
    sha = hashlib.sha256(txt.encode("utf-8")).hexdigest()

    cal = E["cal"]
    n_pool = len(st)
    meta = dict(
        dataset=dataset, regime=regime, seed=C.SEED, n_slots=n, kb_n=kb_n, n_pool=n_pool,
        N_h=N, shares={h: N[h] / n_pool for h in "FVS"}, n_held=int(held.sum()),
        samples={name: dict(n=int(o["member"].sum()), n_h={h: int(v) for h, v in o["n_h"].items()})
                 for name, o in smp.items()},
        sample_info=sinfo,
        strata_rule="S = held and the declared rule on the held reading at the current hour differs from the rule on the "
                    "true reading at the current hour (any actuator); V = held otherwise; F = delivered",
        estimator=dict(form="exact-event belief over the declared threshold cells", h=E["h"], f=E["f"],
                       weighted_refit=cal["weighted"], tree_depth=depth, depth_info=depth_info,
                       unweighted_fit=dict(h=cal["unweighted"]["h"], f=cal["unweighted"]["f"],
                                           candidates=cal["unweighted"]["candidates"]),
                       refit_candidates=None if cal["refit"] is None else cal["refit"]["candidates"],
                       n_self_pairs=int(E["n_pairs"]), self_pair_event_rate=E["pair_rate"],
                       label_free_flag_rate_kb_held_c005=ED.label_free_flag_rate(s, hour, E)),
        calibration_check=dict(before=cal["unweighted"]["check"],
                               refit=None if cal["refit"] is None else dict(
                                   h=cal["refit"]["h"], f=cal["refit"]["f"],
                                   weighted_self_auc=cal["refit"]["weighted_self_auc"], weights=cal["refit"]["weights"]),
                               after=cal["unweighted"]["check"] if cal["refit"] is None else cal["refit"]["check_after"]),
        markov_gate=dict(n_gap1_pairs=MK["n_gap1_pairs"], states_seen=MK["states_seen"], self_auc=MK["self_auc"],
                         flag_rate_held=float(((MK["g"][P] >= C.C_PRIMARY) & held)[held].mean())),
        flag_rate_held={str(c): float(flags[c][held].mean()) for c in C.C_LIST},
        flag_rate_pool={str(c): float(flags[c].mean()) for c in C.C_LIST},
        kb=dict(delivered_rows=int(KB["n_raw"]), unique_rows=int(KB["n_dedup"]),
                share_pool_tie_at_5th=float(KB["tie5"].mean())),
        clusters=dict(n_episodes_pool=int(eid.max() + 1),
                      n_episodes_with_S=int(len(np.unique(eid[st == "S"]))),
                      n_F_blocks=int(len(np.unique((row_uid // C.BLOCK_F)[st == "F"])))),
        signals=sig, actuator_keys=keys, slot_minutes=series.slot_minutes,
        prompt_cfg=dict(role_text=series.role_text, actuator_gloss=series.actuator_gloss,
                        signal_text=series.signal_text, actuator_keys=keys, prompt_module="prompts_d2"),
        data=dict(file=os.path.relpath(CX.AGC_FILE, C.HERE).replace(os.sep, "/"), sha256=CX.file_sha(CX.AGC_FILE)),
        versions=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                      scipy=scipy.__version__, sklearn=sklearn.__version__),
        workorder_sha256=sha, workorder_rows=int(len(wo)),
    )
    _meta_extra(meta, n)
    if write:
        os.makedirs(C.WORK_DIR, exist_ok=True)
        with open(C.work_path(dataset, regime), "w", encoding="utf-8", newline="\n") as f:
            f.write(txt)
        with open(C.meta_path(dataset, regime), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=1)
    if verbose:
        print(f"[{dataset}/{regime}] pool {n_pool}  N_h {N}  (h, f) = ({E['h']}, {E['f']})"
              f"{' after the weighted refit' if cal['weighted'] else ''}  tree depth {depth}  "
              f"work order rows {len(wo)}  sha256 {sha[:16]}")
        for name, o in smp.items():
            print(f"    sample {name:8s} n={int(o['member'].sum()):5d}  n_h={ {h: int(v) for h, v in o['n_h'].items()} }")
    if parts:
        return df, wo, meta, dict(s=s, E=E, MK=MK, P=P, st=st, held=held, series=series, KB=KB, N=N, hour=hour,
                                  trees=trees, dec=dec, perms=prepare._PERMS[(dataset, regime)])
    return df, wo, meta


def call_counts_extra():
    """Calls of the new runs from their work orders (rows x conditions x models x repeats)."""
    rows = []
    for run in CX.EXTRA_RUNS:
        R = C.RUNS[run]
        total, missing = 0, []
        for (ds, rg) in R["cells"]:
            if C.run_rows(run, ds, rg, R["conditions"][0]) is None:
                missing.append(f"{ds}/{rg}")
                continue
            total += sum(C.run_rows(run, ds, rg, c) for c in R["conditions"]) * len(R["models"]) * R["reps"]
        rows.append(dict(run=run, cells=[f"{a}/{b}" for a, b in R["cells"]], conditions=R["conditions"],
                         models=R["models"], calls=total, plan=R["expected_calls"], missing=missing))
    return rows


def write_side_files():
    shas = {}
    for ds, rg in CX.EXTRA_CELLS:
        if os.path.exists(C.work_path(ds, rg)):
            with CX.plugins():
                shas[f"refprev_{ds}_{rg}.csv"] = prepare.build_refprev(ds, rg)[1]
    with open(os.path.join(C.WORK_DIR, CX.EXTRA_SIDEFILES), "w", encoding="utf-8", newline="\n") as f:
        json.dump(shas, f, indent=1)
    with open(os.path.join(C.WORK_DIR, CX.EXTRA_CALLS), "w", encoding="utf-8", newline="\n") as f:
        json.dump(call_counts_extra(), f, indent=1)
    return shas


def write_snapshots():
    import prompts_d2
    import run_llm
    wo, _, cfg = run_llm.load_cell("agc", "trace")
    os.makedirs(prompts_d2.SNAP_DIR, exist_ok=True)
    out = {}
    for name, txt in prompts_d2.snapshot_texts(wo, cfg).items():
        fp = os.path.join(prompts_d2.SNAP_DIR, name)
        with open(fp, "w", encoding="utf-8", newline="\n") as f:
            f.write(txt)
        out[name] = hashlib.sha256(txt.encode("utf-8")).hexdigest()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", nargs=2, action="append", metavar=("DATASET", "REGIME"))
    ap.add_argument("--side-files-only", action="store_true")
    ap.add_argument("--snapshots", action="store_true")
    ap.add_argument("--freeze-d2p", action="store_true",
                    help="record that the pinned D2-P prompt files are frozen")
    ap.add_argument("--force", action="store_true", help="allow overwriting an existing work order of a new cell")
    a = ap.parse_args()
    cells = [tuple(c) for c in (a.cell or CX.EXTRA_CELLS)]
    for c in cells:
        if c not in CX.EXTRA_CELLS:
            raise SystemExit(f"{c[0]}/{c[1]} is not one of the new cells ({CX.EXTRA_CELLS}); use prepare.py for D1")
    if a.freeze_d2p:
        d, new = CX.freeze_d2p()
        print(("The D2-P prompts are now marked frozen" if new else "The D2-P prompts were already marked frozen")
              + f" ({os.path.join(C.WORK_DIR, CX.D2P_FREEZE)}, version {d['prompt_version']}).")
        return
    if a.snapshots:
        for name, sha in write_snapshots().items():
            print(f"{sha}  tests/snapshots_d2/{name}")
        return
    if not a.side_files_only:
        exist = [C.work_path(ds, rg) for ds, rg in cells if os.path.exists(C.work_path(ds, rg))]
        if exist and not a.force:
            raise SystemExit("These work orders exist and are not rebuilt:\n  " + "\n  ".join(exist)
                             + "\n(--side-files-only rewrites only the side files; --force overwrites a work order.)")
        for ds, rg in cells:
            (build_d1_t3 if ds == "greenhouse" else build_d2p)()
    write_side_files()
    print("\nCall counts of the new runs (rows x conditions x models x repeats):")
    for r in call_counts_extra():
        miss = f"   [cell not prepared: {', '.join(r['missing'])}]" if r["missing"] else ""
        print(f"  {r['run']:5s} {r['calls']:7d}   (plan {r['plan']}){miss}")


if __name__ == "__main__":
    main()
