"""prepare.py - CPU step.  Builds one work order per (dataset, regime) with every prompt input.

    python prepare.py                      # greenhouse burst + chronic
    python prepare.py --cell greenhouse trace   (once the plug-in data is available)

Output: work/workorder_<dataset>_<regime>.csv  +  .meta.json (shares, counts, versions, SHA-256).
The GPU step (run_llm.py) only reads these files and prompts.py; it contains no estimator logic.
"""
import config as C            # first import: stops with a plain message on a Python that is too old

import argparse
import hashlib
import json
import os
import platform
import zlib

import numpy as np
import pandas as pd
import scipy
import sklearn

import datasets
import estimator as est


def file_sha(fp):
    """SHA-256 of a text file with line endings normalised to LF (a Windows checkout may convert them)."""
    return hashlib.sha256(open(fp, "rb").read().replace(b"\r\n", b"\n")).hexdigest()


def rng_for(dataset, regime, purpose):
    return np.random.default_rng([C.SEED, zlib.crc32(f"{dataset}/{regime}/{purpose}".encode())])


_PERMS = {}        # (dataset, regime) -> the seeded orders of V and F of the last draw (used by the extension)


def draw_samples(dataset, regime, row_uid, st, eid, flag, n_v_override=None):
    """All S rows (above the cap: a simple random sample of them), simple random samples of V and F, one draw.
    Nested design: one random order of V and one of F; a sample takes prefixes, so every sample is a simple
    random sample within each stratum and n1500 is a subset of n2400."""
    out = {}
    uS, uV, uF = row_uid[st == "S"], row_uid[st == "V"], row_uid[st == "F"]
    info = {}
    if len(uS) > C.S_CAP:
        # specified cap: a simple random sample of S_CAP decision-stale rows, weight N_S / S_CAP
        # (the clusters of the bootstrap stay the outage episodes)
        uS_s = np.sort(rng_for(dataset, regime, "S-cap").choice(uS, size=C.S_CAP, replace=False))
        info["S_cap_applied"] = True
        info["S_cap_note"] = f"simple random sample of {C.S_CAP} of {len(uS)} decision-stale rows"
    else:
        uS_s = uS
        info["S_cap_applied"] = False
    permV = rng_for(dataset, regime, "V").permutation(uV)
    permF = rng_for(dataset, regime, "F").permutation(uF)
    N = {"F": len(uF), "V": len(uV), "S": len(uS)}
    _PERMS[(dataset, regime)] = {"V": permV, "F": permF, "S": uS_s}
    for name, (n, n_v) in C.SAMPLES.items():
        if n_v_override and name in n_v_override:
            n_v = n_v_override[name]
        sV = permV[:min(n_v, len(permV))]
        n_f = max(n - len(uS_s) - len(sV), 0)
        sF = permF[:min(n_f, len(permF))]
        member = np.zeros(len(row_uid), bool)
        member[np.isin(row_uid, np.r_[uS_s, sV, sF])] = True
        nh = {"F": len(sF), "V": len(sV), "S": len(uS_s)}
        w = np.zeros(len(row_uid))
        for h in "FVS":
            if nh[h]:
                w[member & (st == h)] = N[h] / nh[h]
        perm = np.zeros(len(row_uid), int)
        idx = np.flatnonzero(member)                      # ascending row_uid
        perm[idx] = rng_for(dataset, regime, "C4-" + name).permutation(flag[idx])
        out[name] = dict(member=member, w=w, perm=perm, n_h=nh)
    base = np.flatnonzero(out["n1500"]["member"])
    for name, size in C.SUBSAMPLES.items():
        pick = rng_for(dataset, regime, "sub-" + name).choice(base, size=min(size, len(base)), replace=False)
        member = np.zeros(len(row_uid), bool)
        member[pick] = True
        out[name] = dict(member=member, w=None, perm=None,
                         n_h={h: int((member & (st == h)).sum()) for h in "FVS"})
    return out, N, info


def cases_json(KB, slots_json):
    """The retrieved cases of one row as stored in the work order."""
    out = []
    for sl in json.loads(slots_json):
        i = int(np.flatnonzero(KB["kb_slot"] == sl)[0])
        out.append(dict(slot=sl, x=[float(v) for v in KB["kb_x"][i]], y=[int(v) for v in KB["kb_y"][i]]))
    return json.dumps(out, separators=(",", ":"))


def build(dataset, regime, verbose=True, write=True, parts=False, delivery=None):
    """Computes the work order of one cell.  write=True (prepare.py only) stores it in config.WORK_DIR;
    write=False computes everything in memory and touches NO file (used by score.py --detector, so that
    scoring can never replace the frozen work orders).  delivery: another delivery indicator for the same
    series (other loss realisations; only with write=False).  Returns (df, wo, meta)."""
    series, d = datasets.load(dataset, regime)
    if delivery is not None:
        assert not write, "a work order is never written for another loss realisation"
        d = np.asarray(delivery, bool)
    s = est.derive(series, d)
    kb_n, n = s["kb_n"], s["n"]
    P = slice(kb_n, None)
    assert np.all(s["U"][P] >= 0), "a pool slot has no earlier delivery"
    st = est.strata(s)[P]
    k = s["k"][P]
    eid = est.episodes(k)
    row_uid = np.arange(n - kb_n)
    E = est.build_estimator(s, depth=series.tree_depth)
    r, g = E["r"][P], E["g"][P]
    held = k > 0
    flags = {c: ((g >= c) & held).astype(int) for c in C.C_LIST}
    MK = est.markov_gate(s, E)
    KB = est.build_kb(s)
    keys, sig = series.actuator_keys, series.signals

    df = pd.DataFrame(dict(dataset=dataset, regime=regime, row_uid=row_uid, slot=np.arange(kb_n, n),
                           delivered=s["d"][P].astype(int), k=k, stratum=st, episode=eid))
    df["cluster"] = np.where(held, "E" + pd.Series(eid).astype(str), "B" + pd.Series(row_uid // C.BLOCK_F).astype(str))
    df["age_minutes"] = k * series.slot_minutes
    df["r"], df["g"] = r, g
    df["flag_c003"], df["flag_c005"], df["flag_c010"] = flags[0.03], flags[0.05], flags[0.10]
    df["g_markov"] = MK["g"][P]
    df["flag_markov"] = ((MK["g"][P] >= C.C_PRIMARY) & held).astype(int)
    for j, c in enumerate(sig):
        df["held_" + c] = s["xh"][P][:, j]
    held_dec = E["dec"][s["Uc"]][P]                  # token computed on the node at the last delivery
    df["token"] = est.token_code(held_dec)
    tree_cmd = est.tree_predict(E["trees"], s["xh"][P])
    assert np.array_equal(tree_cmd, held_dec)
    hold = s["y"][s["Uc"]][P]
    onoff = np.array(["OFF", "ON"])
    for a, key in enumerate(keys):
        df["tok_" + key] = onoff[held_dec[:, a]]
        df["votes_" + key] = KB["votes"][:, a]
        df["tree_" + key] = onoff[tree_cmd[:, a]]
        df["hold_" + key] = onoff[hold[:, a]]
        df["true_" + key] = onoff[s["y"][P][:, a]]
    df["nb_tie5"] = KB["tie5"].astype(int)
    df["nb_slots"] = [json.dumps([int(v) for v in KB["kb_slot"][row]]) for row in KB["ind"]]

    smp, N, sinfo = draw_samples(dataset, regime, row_uid, st, eid, flags[C.C_PRIMARY], series.n_v)
    for name, o in smp.items():
        df["in_" + name] = o["member"].astype(int)
        if o["w"] is not None:
            df["w_" + name] = o["w"]
            df["permflag_" + name] = o["perm"]
    keep = np.zeros(len(df), bool)
    for o in smp.values():
        keep |= o["member"]
    wo = df[keep].reset_index(drop=True)
    # retrieved cases, only for the rows that are used
    wo["neighbours"] = wo["nb_slots"].map(lambda sj: cases_json(KB, sj))

    if write:
        os.makedirs(C.WORK_DIR, exist_ok=True)
        fp = C.work_path(dataset, regime)
        wo.to_csv(fp, index=False, float_format="%.12g", lineterminator="\n")
        sha = file_sha(fp)
    else:                                            # the same bytes, hashed in memory
        txt = wo.to_csv(None, index=False, float_format="%.12g", lineterminator="\n")
        sha = hashlib.sha256(txt.encode("utf-8")).hexdigest()

    n_pool = len(st)
    meta = dict(
        dataset=dataset, regime=regime, seed=C.SEED, n_slots=n, kb_n=kb_n, n_pool=n_pool,
        N_h=N, shares={h: N[h] / n_pool for h in "FVS"}, n_held=int(held.sum()),
        samples={name: dict(n=int(o["member"].sum()), n_h={h: int(v) for h, v in o["n_h"].items()})
                 for name, o in smp.items()},
        sample_info=sinfo,
        estimator=dict(h=E["h"], f=E["f"], tree_depth=E["depth"], depth_info=E["depth_info"], candidates=E["cand"],
                       n_self_pairs=int(E["n_pairs"]), self_pair_event_rate=E["pair_rate"]),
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
                        signal_text=series.signal_text, actuator_keys=keys),
        versions=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                      scipy=scipy.__version__, sklearn=sklearn.__version__),
        workorder_sha256=sha, workorder_rows=int(len(wo)),
    )
    if write:
        with open(C.meta_path(dataset, regime), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=1)
    if verbose:
        print(f"[{dataset}/{regime}] pool {n_pool}  N_h {N}  selected h={E['h']} f={E['f']}  "
              f"work order rows {len(wo)}  sha256 {sha[:16]}")
        for name, o in smp.items():
            print(f"    sample {name:8s} n={int(o['member'].sum()):5d}  n_h={ {h: int(v) for h, v in o['n_h'].items()} }")
    if parts:                                        # internals for the CPU tables of score.py --detector
        return df, wo, meta, dict(s=s, E=E, MK=MK, P=P, st=st, held=held, series=series, KB=KB, N=N,
                                  perms=_PERMS[(dataset, regime)])
    return df, wo, meta


def call_counts(cells_available):
    """Exact call counts per run from the work orders that exist."""
    rows = []
    for run in C.PRIORITY:
        R = C.RUNS[run]
        total, missing = 0, []
        for (ds, rg) in R["cells"]:
            # only the cells of this call (the new cells have their own counts: prepare_extra.py, call_counts_extra.json)
            if (cells_available is not None and (ds, rg) not in cells_available) or C.run_rows(run, ds, rg, R["conditions"][0]) is None:
                missing.append(f"{ds}/{rg}")
                continue
            total += sum(C.run_rows(run, ds, rg, c) for c in R["conditions"]) * len(R["models"]) * R["reps"]
        rows.append(dict(run=run, calls=total, plan=R["expected_calls"], missing=missing))
    return rows


def build_ext(dataset, regime, write=True):
    """Extension rows of a cell (run G-X): the NEXT rows of the same seeded orders of F and V that gave the base
    samples, up to the sizes in config.EXT_TARGET.  The rows come out of the same computation as the base work
    order (same held values, tokens, retrieved cases, flags), so they carry exactly the same kind of prompt
    inputs.  They are written to their own file; the frozen work order is only read (its SHA-256 must match).
    Returns (table, meta)."""
    df, _, meta, X = build(dataset, regime, verbose=False, write=False, parts=True)
    with open(C.meta_path(dataset, regime), encoding="utf-8") as f:
        shipped = json.load(f)
    if meta["workorder_sha256"] != shipped["workorder_sha256"]:
        raise RuntimeError(f"{dataset}/{regime}: the base work order rebuilt here differs from the shipped one "
                           f"(other library versions?); the extension must be built on the same base.")
    s, KB, N, perms = X["s"], X["KB"], X["N"], X["perms"]
    base = (df["in_" + C.EXT_BASE] == 1).to_numpy()
    st = df["stratum"].to_numpy()
    uid = df["row_uid"].to_numpy()
    take, n_ext = [], {}
    for h, target in C.EXT_TARGET[(dataset, regime)].items():
        order = perms[h]
        n_base = int((base & (st == h)).sum())
        assert set(order[:n_base]) == set(uid[base & (st == h)]), "base sample is not a prefix of the seeded order"
        add = order[n_base:min(target, len(order))]
        take.append(add)
        n_ext[h] = n_base + len(add)
    take = np.concatenate(take)
    n_h = {h: n_ext.get(h, int((base & (st == h)).sum())) for h in "FVS"}        # sizes of the extended sample
    ext = df[np.isin(uid, take)].reset_index(drop=True)
    ext["in_ext"] = 1
    ext["w_" + C.EXT_SAMPLE] = [N[h] / n_h[h] for h in ext["stratum"]]
    kb_n, n = s["kb_n"], s["n"]
    idx = np.where(s["d"], np.arange(n), -1)
    last_before = np.r_[-1, np.maximum.accumulate(idx)[:-1]]
    prev = s["y"][np.maximum(last_before, 0)]
    onoff = np.array(["OFF", "ON"])
    for a, key in enumerate(X["series"].actuator_keys):
        ext["prev_" + key] = onoff[prev[kb_n + ext["row_uid"].to_numpy(), a]]
    ext["neighbours"] = ext["nb_slots"].map(lambda sj: cases_json(KB, sj))
    txt = ext.to_csv(None, index=False, float_format="%.12g", lineterminator="\n")
    sha = hashlib.sha256(txt.encode("utf-8")).hexdigest()
    emeta = dict(dataset=dataset, regime=regime, seed=C.SEED, extension_of=C.EXT_BASE, extended_sample=C.EXT_SAMPLE,
                 target=C.EXT_TARGET[(dataset, regime)], base_workorder_sha256=shipped["workorder_sha256"],
                 n=int(len(ext)), n_h_added={h: int((ext["stratum"] == h).sum()) for h in "FVS"},
                 n_h_extended_sample={h: int(v) for h, v in n_h.items()}, N_h=N, shares=meta["shares"],
                 samples={"ext": dict(n=int(len(ext)))},
                 signals=meta["signals"], actuator_keys=meta["actuator_keys"], slot_minutes=meta["slot_minutes"],
                 prompt_cfg=meta["prompt_cfg"], versions=meta["versions"],
                 workorder_sha256=sha, workorder_rows=int(len(ext)))
    if write:
        with open(C.work_ext_path(dataset, regime), "w", encoding="utf-8", newline="\n") as f:
            f.write(txt)
        with open(C.meta_ext_path(dataset, regime), "w", encoding="utf-8") as f:
            json.dump(emeta, f, indent=1)
    return ext, emeta


def refprev_path(dataset, regime):
    return os.path.join(C.WORK_DIR, f"refprev_{dataset}_{regime}.csv")


def build_refprev(dataset, regime, write=True):
    """Side file for the reference REF-Prev: for every row of the work order the true
    actuator state at the most recent delivery BEFORE the current slot (on a fresh row: the delivery before
    this one; on a held row: the last delivery, i.e. the same as REF-Hold).  A separate small file, so that
    the frozen work-order CSV keeps its bytes.  It is used by score.py only and never reaches a prompt.
    Returns (table, SHA-256 of the CSV text)."""
    series, d = datasets.load(dataset, regime)
    s = est.derive(series, d)
    n, kb_n = s["n"], s["kb_n"]
    idx = np.where(s["d"], np.arange(n), -1)
    last_before = np.r_[-1, np.maximum.accumulate(idx)[:-1]]          # last delivery strictly before t
    assert np.all(last_before[kb_n:] >= 0)
    prev = s["y"][np.maximum(last_before, 0)]
    with open(C.work_path(dataset, regime), encoding="utf-8") as f:
        uid = pd.read_csv(f, usecols=["row_uid"])["row_uid"].to_numpy(int)
    onoff = np.array(["OFF", "ON"])
    t = pd.DataFrame({"row_uid": uid})
    for a, key in enumerate(series.actuator_keys):
        t["prev_" + key] = onoff[prev[kb_n + uid, a]]
    txt = t.to_csv(None, index=False, lineterminator="\n")
    if write:
        with open(refprev_path(dataset, regime), "w", encoding="utf-8", newline="\n") as f:
            f.write(txt)
    return t, hashlib.sha256(txt.encode("utf-8")).hexdigest()


def write_side_files(cells):
    """Writes call_counts.json and the REF-Prev side files; never touches a work-order CSV or its meta file."""
    shas = {}
    for ds, rg in cells:
        if os.path.exists(C.work_path(ds, rg)):
            try:
                shas[f"refprev_{ds}_{rg}.csv"] = build_refprev(ds, rg)[1]
            except (FileNotFoundError, NotImplementedError) as e:
                print(f"  REF-Prev side file for {ds}/{rg} not written: {e}")
    with open(os.path.join(C.WORK_DIR, "sidefiles.sha256.json"), "w", encoding="utf-8") as f:
        json.dump(shas, f, indent=1)
    with open(os.path.join(C.WORK_DIR, "call_counts.json"), "w", encoding="utf-8") as f:
        json.dump(call_counts(cells), f, indent=1)
    return shas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", nargs=2, action="append", metavar=("DATASET", "REGIME"))
    ap.add_argument("--side-files-only", action="store_true",
                    help="rewrite only call_counts.json and the REF-Prev side files; the work orders are not touched")
    ap.add_argument("--ext", action="store_true",
                    help="build only the extension files work/workorder_ext_<cell>.csv (run G-X); the work orders are only read")
    ap.add_argument("--force", action="store_true", help="allow overwriting an existing work order")
    a = ap.parse_args()
    cells = [tuple(c) for c in (a.cell or [("greenhouse", "burst"), ("greenhouse", "chronic")])]
    if a.ext:
        for ds, rg in cells:
            if (ds, rg) in C.EXT_TARGET:
                ext, em = build_ext(ds, rg)
                print(f"[{ds}/{rg}] extension rows {len(ext)}  added {em['n_h_added']}  sha256 {em['workorder_sha256'][:16]}")
    elif not a.side_files_only:
        exist = [C.work_path(ds, rg) for ds, rg in cells if os.path.exists(C.work_path(ds, rg))]
        if exist and not a.force:
            raise SystemExit("These work orders exist and are frozen; they are not rebuilt:\n  " + "\n  ".join(exist)
                             + "\n(--side-files-only rewrites only the side files; --force overwrites a work order.)")
        for ds, rg in cells:
            build(ds, rg)
    write_side_files(cells)
    print("\nCall counts (rows x conditions x models x repeats):")
    for r in call_counts(cells):
        miss = f"   [cell not prepared: {', '.join(r['missing'])}]" if r["missing"] else ""
        print(f"  {r['run']:5s} {r['calls']:7d}   (plan {r['plan']}){miss}")


if __name__ == "__main__":
    main()
