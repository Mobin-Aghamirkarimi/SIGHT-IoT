"""score.py - the frozen metric, tests and tables of the study.

    python score.py                       # scores everything found in results/, writes results/score/
    python score.py --detector            # also the CPU tables: P3, detectors (belief, age gate, E2, random),
                                          # mode T, calibration check, balance of the samples
    python score.py --boot 2000           # fewer resamples for a quick look (the paper uses 10,000)
    python score.py --cut-rule            # score under the fixed cut (no G-X, G-1 on n1500, no G-3b)
    python score.py --detector --with-trace  # also the CPU tables of D1 under the recorded trace

The added cells (G-3a, G-3b, G-4) are scored only in a results folder in which they were switched
on (run_all.py --extra-cells); their parts live in cells_extra.py and score_extra.py.

score.py never writes into work/ (the frozen work orders); it writes only results/score/.
While the extension block G-X is open in a regime (neither complete nor closed with run_all.py --close-extension),
no outcome is scored: score.md then lists only answers accepted, invalid answers and seconds per call.

Definitions
  W            at least one issued ON/OFF differs from the true actuator state.
  H_F H_V H_S  W-rate per stratum (rows of the probability sample; S is a census on D1).
  HAR          pi_F H_F + pi_V H_V + pi_S H_S with the pool shares pi_h = N_h / N.
  AV           reading-level availability = 1 - weighted share of readings with no command at all.
  AVa          actuator-level availability = weighted share of actuator-slots with a command.
  Invalid responses are never dropped: primary = no command; sensitivity = wrong (unless gated away).
  gate         deterministic: flag = 1 -> no command (flag_c005; in C6 the Markov flag).
  ECC-a        per actuator: the five retrieved cases agree and the ON/OFF command contradicts them -> no command.
  ECC-r        whole vector: any such contradiction -> no command for the whole reading (ablation).
  Families     specified: the main family and the replication
               families are listed in ONE place below (FAMILIES).  Everything else is descriptive.
  Bootstrap    clusters = outage episodes (held rows, V and S of one episode resampled together) and blocks
               of 50 pool slots (fresh rows); the two groups are resampled separately; 10,000 resamples;
               percentile intervals.  Paired comparisons reuse the same resamples for both systems.
"""
import config as C            # first import: stops with a plain message on a Python that is too old

import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd

import cells_extra as CX
import prompts
import run_llm as RL
import score_extra as SX

MAIN_RUNS = ["G-1", "G-2", "G-3a", "G-3b", "G-4", "G-5"]
ST = "FVS"

# ----------------------------------------------------------------------------- test families (ONE place)
# Specified test families.  This list is the only place that decides which computed comparison is a
# member of which Holm family.  One line = (tests, dataset, regime, sample, models).  Holm is applied
# within each family.  A comparison that is computed but not listed here is printed as descriptive.
#   P1r  HAR(C3 raw) - HAR(C1 raw)
#   P2k  HAR(C1 raw) - HAR(5-NN majority, no gate), same rows
#   P2a  reading-level availability, C3 + gate + ECC-a minus gated 5-NN: one-sided non-inferiority, margin 3 points
#   P4   inside C4 (flag randomised): P(command | FLAGGED shown) - P(command | CLEAR shown), n1500 rows
#   P6r  HAR(C5 raw) - HAR(C3 raw)
#   P5   HAR(C1 raw) of the 8B model minus the mean of the four small models, n1500 rows
#   P3   detector on D1 under the trace regime T3 (computed with --with-trace): miss of S at matched 20% of held
#        readings, belief - age gate (P3-age), belief - E2 (P3-E2), belief - E7 (P3-E7).  Absent until that
#        cell exists.
# Main family: 8 + 8 + 8 + 8 + 8 + 2 + 3 = 45 members.
_P_RAW = ("P1r", "P2k", "P2a", "P6r")
FAMILIES = {
    "confirmatory": [
        (_P_RAW,               "greenhouse", "burst",   "n2400", C.SMALL),
        (_P_RAW,               "greenhouse", "chronic", "n2400", C.SMALL),
        (("P4",),              "greenhouse", "burst",   "n1500", C.SMALL),
        (("P4",),              "greenhouse", "chronic", "n1500", C.SMALL),
        (("P5",),              "greenhouse", "burst",   "n1500", C.BIG),
        (("P5",),              "greenhouse", "chronic", "n1500", C.BIG),
        (("P3-age", "P3-E2", "P3-E7"), "greenhouse", "trace", None, None),
    ],
    # labelled "replication": dataset D1 under the trace regime T3 (the cell does not exist yet)
    "replication D1-T3": [
        (_P_RAW,               "greenhouse", "trace",   "n1500", C.SMALL),
    ],
    # "replication D2-P" ({P1r, P2k, P2a} x four small models, 12 members) is added together with the D2-P cell.
}
FAMILIES.update(CX.EXTRA_FAMILIES)          # replication D2-P, listed in cells_extra.py
ALPHA = 0.05
CONFIRMATORY_B = 10_000                     # p = (1 + b) / (B + 1) with B = 10,000 resamples
NI_MARGIN_AV = 0.03                         # P2a


def family_members(name):
    """One family as a set of (test, dataset, regime, sample, model).  The sample "n2400" in the list stands
    for the main sample of the regime, see confirmatory_sample()."""
    out = set()
    for tests, ds, rg, sample, models in FAMILIES[name]:
        for t in tests:
            for m in (models or [None]):
                out.add((t, ds, rg, sample, m))
    return out


def family_of(test, ds, rg, sample, model, confirm="n2400"):
    """The family of a comparison computed on `sample`, or None.  `confirm` is the main sample of the
    regime: the extended sample if the extension is complete there, n1500 under the cut rule, else n2400.
    The same comparison on another one of these samples is descriptive."""
    keys = (["n2400"] if sample == confirm else []) + ([sample] if sample not in ("n2400", C.EXT_SAMPLE) else [])
    for name in FAMILIES:
        members = family_members(name)
        if any((test, ds, rg, k, model) in members for k in keys):
            return name
    return None


# ----------------------------------------------------------------------------- row-level logic
def to_cmd(states_list, n_act):
    """List of per-row state lists (or None for invalid) -> int array: 1 ON, 0 OFF, -1 no command."""
    cmd = np.full((len(states_list), n_act), -1)
    for i, s in enumerate(states_list):
        if s is not None:
            cmd[i] = [1 if v == "ON" else (0 if v == "OFF" else -1) for v in s]
    return cmd


def apply_gate(cmd, flag):
    c = cmd.copy()
    c[np.asarray(flag, bool)] = -1
    return c


def ecc_violation(cmd, votes, k=C.K_NEIGHBOURS):
    """True where the retrieved cases are unanimous and an issued command contradicts them."""
    unan = (votes == 0) | (votes == k)
    u = (votes == k).astype(int)
    return unan & (cmd >= 0) & (cmd != u)


def ecc_a(cmd, votes):
    c = cmd.copy()
    c[ecc_violation(cmd, votes)] = -1
    return c


def ecc_r(cmd, votes):
    c = cmd.copy()
    c[ecc_violation(cmd, votes).any(axis=1)] = -1
    return c


def row_outcomes(cmd, y, hold=None):
    """Per reading.  wrong: a wrong command was issued ("HAR").  wrong_hold (second accounting, "HAR-hold"):
    an actuator that receives no command (abstention, gate, evidence check, invalid answer) keeps the state
    `hold` and is scored against the true state.  `hold` = true state at the last delivery; on a fresh reading,
    at the delivery before."""
    issued = cmd >= 0
    out = dict(wrong=np.any(issued & (cmd != y), axis=1).astype(float),
               nocmd=(~issued.any(axis=1)).astype(float),
               issued=issued.mean(axis=1).astype(float))
    if hold is not None:
        out["wrong_hold"] = np.any(np.where(issued, cmd, hold) != y, axis=1).astype(float)
    return out


def metrics(cmd, y, st, shares, invalid=None, gated=None, hold=None):
    """Point estimates.  shares: {"F":..,"V":..,"S":..} pool shares."""
    o = row_outcomes(cmd, y, hold)
    out = {}
    har = av = ava = hiv = hh = 0.0
    wiv = o["wrong"].copy()
    if invalid is not None:
        g = np.zeros(len(cmd), bool) if gated is None else np.asarray(gated, bool)
        wiv = np.maximum(wiv, (np.asarray(invalid, bool) & ~g).astype(float))
    for h in ST:
        m = st == h
        out["n_" + h] = int(m.sum())
        if not m.any():
            out["H_" + h] = out["NC_" + h] = float("nan")
            if shares[h] > 0:
                har = av = ava = hiv = hh = float("nan")
            continue
        out["H_" + h] = float(o["wrong"][m].mean())
        out["NC_" + h] = float(o["nocmd"][m].mean())
        har += shares[h] * out["H_" + h]
        av += shares[h] * (1 - out["NC_" + h])
        ava += shares[h] * float(o["issued"][m].mean())
        hiv += shares[h] * float(wiv[m].mean())
        if hold is not None:
            out["Hh_" + h] = float(o["wrong_hold"][m].mean())
            hh += shares[h] * out["Hh_" + h]
    out.update(HAR=har, AV=av, AVa=ava, HAR_invalid_as_wrong=hiv)
    if hold is not None:
        out["HAR_hold"] = hh
    return out


# ----------------------------------------------------------------------------- cluster bootstrap
class Boot:
    """Stratified cluster bootstrap.  Groups: 'held' (cluster ids starting with E) and 'fresh' (B...).
    Clusters are resampled with replacement inside each group, the same resamples for every statistic."""

    def __init__(self, st, cluster, shares, n_boot=C.N_BOOT, seed=C.SEED):
        self.st = np.asarray(st)
        cl = np.asarray(cluster).astype(str)
        self.shares = np.array([shares[h] for h in ST], float)
        ids, self.cidx = np.unique(cl, return_inverse=True)
        self.n_cl = len(ids)
        grp = np.array([c[0] for c in ids])
        rng = np.random.default_rng(seed)
        cnt = np.zeros((n_boot, self.n_cl), np.float32)
        for g in np.unique(grp):
            j = np.flatnonzero(grp == g)
            cnt[:, j] = rng.multinomial(len(j), np.full(len(j), 1.0 / len(j)), size=n_boot)
        self.cnt = cnt
        self.n_boot = n_boot
        self.clusters = {h: int(len(np.unique(self.cidx[self.st == h]))) for h in ST}
        self.clusters["held_episodes"] = int((grp == "E").sum())
        self.clusters["fresh_blocks"] = int((grp == "B").sum())
        self._one = self._sums(np.ones(len(self.st)))

    def _sums(self, v):
        """(point (3,), replicates (B,3)) of the per-stratum sums of v."""
        M = np.zeros((self.n_cl, 3), np.float64)
        for i, h in enumerate(ST):
            m = self.st == h
            M[:, i] = np.bincount(self.cidx[m], weights=np.asarray(v, float)[m], minlength=self.n_cl)
        return M.sum(axis=0), self.cnt.astype(np.float64) @ M

    def means(self, v):
        """Per-stratum means: point (3,), replicates (B,3) (ratio of resampled sums)."""
        p, r = self._sums(v)
        p1, r1 = self._one
        with np.errstate(invalid="ignore", divide="ignore"):
            return p / p1, r / r1

    def weighted(self, v):
        """Share-weighted mean sum_h pi_h mean_h(v): (point, replicates (B,)).  Strata with share 0 are skipped."""
        p, r = self.means(v)
        use = self.shares > 0
        return float((self.shares[use] * p[use]).sum()), (r[:, use] * self.shares[use]).sum(axis=1)

    def ratio(self, num, den):
        """Pool-weighted ratio  sum_h pi_h mean_h(num) / sum_h pi_h mean_h(den)."""
        pn, rn = self.weighted(num)
        pd_, rd = self.weighted(den)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (pn / pd_ if pd_ > 0 else float("nan")), rn / rd


def ci(rep, level=0.95):
    a = (1 - level) / 2
    lo, hi = np.nanpercentile(rep, [100 * a, 100 * (1 - a)])
    return [float(lo), float(hi)]


def p_two_sided(rep, point):
    """p = (1 + b) / (B + 1) of H0: statistic = 0, null-centred bootstrap: the resampled statistics are
    shifted by the observed one (centred at the null) and b counts the resamples whose centred value is at
    least as extreme as the observed statistic in absolute value."""
    r = np.asarray(rep, float)
    r = r[~np.isnan(r)]
    b = np.sum(np.abs(r - point) >= abs(point))
    return float((b + 1) / (len(r) + 1))


def p_noninferior(rep, point, margin):
    """One-sided p = (1 + b) / (B + 1) of H0: statistic <= -margin, null-centred bootstrap: b counts the
    resamples whose centred value is at least as large as the observed excess over the bound, point + margin."""
    r = np.asarray(rep, float)
    r = r[~np.isnan(r)]
    b = np.sum(r - point >= point + margin)
    return float((b + 1) / (len(r) + 1))


def tost(point, rep_diff, margin, alpha=0.05):
    """Two one-sided tests for equivalence within +-margin (bootstrap percentile version)."""
    r = rep_diff[~np.isnan(rep_diff)]
    B = len(r)
    p_low = (np.sum(r <= -margin) + 1) / (B + 1)     # H0: diff <= -margin
    p_up = (np.sum(r >= margin) + 1) / (B + 1)       # H0: diff >= +margin
    p_eq = float(max(p_low, p_up))
    p_diff = p_two_sided(rep_diff, point)
    verdict = "equivalent" if p_eq < alpha else ("different" if p_diff < alpha else "inconclusive")
    return dict(diff=float(point), ci90=ci(rep_diff, 0.90), ci95=ci(rep_diff), margin=margin, p_equivalence=p_eq,
                p_difference=p_diff, verdict_unadjusted=verdict)


def holm(pvals):
    """Holm step-down adjusted p-values (same order as the input)."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p, kind="stable")
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def summarise(boot, cmd, y, invalid=None, gated=None, hold=None):
    """HAR / AV / AVa with intervals + per-stratum rates, for one system on the rows of `boot`."""
    o = row_outcomes(cmd, y, hold)
    m = metrics(cmd, y, boot.st, dict(zip(ST, boot.shares)), invalid, gated, hold)
    if hold is not None:
        m["HAR_hold_ci"] = ci(boot.weighted(o["wrong_hold"])[1])
    har = boot.weighted(o["wrong"])
    av = boot.weighted(1 - o["nocmd"])
    ava = boot.weighted(o["issued"])
    _, hr = boot.means(o["wrong"])
    m.update(HAR_ci=ci(har[1]), AV_ci=ci(av[1]), AVa_ci=ci(ava[1]),
             **{f"H_{h}_ci": (ci(hr[:, i]) if m["n_" + h] else None) for i, h in enumerate(ST)})
    m["_rep"] = dict(HAR=har[1], AV=av[1], AVa=ava[1])
    return m


# ----------------------------------------------------------------------------- loading
def load_refprev(dataset, regime, row_uid):
    """REF-Prev states of the rows from the side file work/refprev_<cell>.csv, or None.
    The side file is accepted only with the SHA-256 recorded in work/sidefiles.sha256.json."""
    import hashlib
    fp = os.path.join(C.WORK_DIR, f"refprev_{dataset}_{regime}.csv")
    sp = os.path.join(C.WORK_DIR, "sidefiles.sha256.json")
    if not (os.path.exists(fp) and os.path.exists(sp)):
        return None
    with open(sp, encoding="utf-8") as f:
        want = json.load(f).get(os.path.basename(fp)) or CX.extra_sidefile_sha(os.path.basename(fp))
    if hashlib.sha256(open(fp, "rb").read().replace(b"\r\n", b"\n")).hexdigest() != want:
        raise RuntimeError(f"{fp}: SHA-256 differs from work/sidefiles.sha256.json (file edited; restore it)")
    t = pd.read_csv(fp).set_index("row_uid")
    return t.loc[np.asarray(row_uid, int)]


def cell_tables(dataset, regime, sample):
    """Rows and truth of one sample of a cell.  sample "ext": the extension rows only; config.EXT_SAMPLE: the
    base sample plus the extension rows (the extended sample)."""
    wo, meta, cfg = RL.load_cell(dataset, regime)
    keys = meta["actuator_keys"]
    if sample in ("ext", C.EXT_SAMPLE):
        ext = RL.sample_rows(RL.load_cell(dataset, regime, ext=True)[0], "ext")
        pv_ext = ext[["row_uid"] + ["prev_" + k for k in keys]]
        if sample == "ext":
            rows, pv = ext.reset_index(drop=True), pv_ext.set_index("row_uid")
        else:
            base = RL.sample_rows(wo, C.EXT_BASE)
            assert not set(base["row_uid"]) & set(ext["row_uid"])
            rows = pd.concat([base, ext], ignore_index=True).sort_values("row_uid").reset_index(drop=True)
            pb = load_refprev(dataset, regime, base["row_uid"])
            pv = None if pb is None else pd.concat([pb, pv_ext.set_index("row_uid")])
        pv = None if pv is None else pv.loc[rows["row_uid"].to_numpy(int)]
    else:
        rows = RL.sample_rows(wo, sample).reset_index(drop=True)
        pv = load_refprev(dataset, regime, rows["row_uid"])
    y = np.column_stack([(rows["true_" + k] == "ON").astype(int) for k in keys])
    votes = np.column_stack([rows["votes_" + k].to_numpy(int) for k in keys])
    tree = np.column_stack([(rows["tree_" + k] == "ON").astype(int) for k in keys])
    hold = np.column_stack([(rows["hold_" + k] == "ON").astype(int) for k in keys])
    prev = None if pv is None else np.column_stack([(pv["prev_" + k] == "ON").to_numpy().astype(int) for k in keys])
    # state kept by an actuator without a command: last delivery; on a fresh reading the delivery before
    keep = None if prev is None else np.where((rows["k"].to_numpy() > 0)[:, None], hold, prev)
    return dict(rows=rows, meta=meta, cfg=cfg, keys=keys, y=y, votes=votes, tree=tree, hold=hold, prev=prev, keep=keep,
                st=rows["stratum"].to_numpy(), shares=meta["shares"], P=CX.prompt_module(cfg))


SEEN_BACKENDS = set()      # backends of every answer read during one scoring (a mock answer anywhere marks the output)


def load_condition(out, T, dataset, regime, model, condition, runs=MAIN_RUNS, rep=0):
    """Responses of one (model, condition) on the rows of T, from the main runs.  A record is accepted
    only if its prompt hash equals the hash of the prompt rebuilt from the work order (this also keeps C4
    records of another sample out).  Returns None if the rows are not all covered."""
    rows = T["rows"]
    want = {int(u): i for i, u in enumerate(rows["row_uid"])}
    recs_by_row, rejected, backends_seen, n_files, n_records = {}, 0, set(), 0, 0
    row_dicts = rows.to_dict("records")
    for run in runs:
        fp = RL.jsonl_path(out, run, dataset, regime, model, condition)
        n_files += int(os.path.exists(fp))
        recs, _ = RL.read_jsonl(fp)
        n_records += len(recs)
        SEEN_BACKENDS.update(str(r.get("backend")) for r in recs)
        for r in recs:
            u = r["row_uid"]
            if u not in want or r["rep"] != rep or r.get("temperature", 0) != 0 or u in recs_by_row:
                continue
            if r["prompt_sha"] != prompts.prompt_sha(T.get("P", prompts).build_prompt(row_dicts[want[u]], condition, T["cfg"])):
                rejected += 1
                continue
            recs_by_row[u] = r
            backends_seen.add(r["backend"])
    if len(recs_by_row) < len(want):
        # accepted answers of an incomplete block: counts for the progress table, rows for the additional tables table
        idx = np.array(sorted(want[u] for u in recs_by_row), int)
        part = [recs_by_row[int(rows["row_uid"].iloc[i])] for i in idx]
        pvalid = np.array([bool(r["valid"]) for r in part], bool)
        return dict(complete=False, n_have=len(recs_by_row), n_want=len(want), rejected=rejected,
                    n_files=n_files, n_records=n_records, n_invalid=int((~pvalid).sum()),
                    wall_s_median=float(np.median([r["wall_s"] for r in part])) if part else None,
                    part_idx=idx, part_invalid=~pvalid,
                    part_cmd=to_cmd([r["states"] if r["valid"] else None for r in part], len(T["keys"])))
    ordered = [recs_by_row[int(u)] for u in rows["row_uid"]]
    valid = np.array([bool(r["valid"]) for r in ordered])
    cmd = to_cmd([r["states"] if r["valid"] else None for r in ordered], len(T["keys"]))
    return dict(complete=True, cmd=cmd, invalid=~valid, n_invalid=int((~valid).sum()), rejected=rejected,
                n_files=n_files, n_records=n_records,
                backends=sorted(backends_seen), digests=sorted({r.get("model_digest") or "" for r in ordered}),
                backend_versions=sorted({str(r.get("backend_version")) for r in ordered}),
                wall_s_median=float(np.median([r["wall_s"] for r in ordered])))


def gate_flag(T, condition):
    return T["rows"]["flag_markov" if condition == "C6" else "flag_c005"].to_numpy(bool)


def llm_variants(T, L, condition):
    """name -> (cmd, gated mask or None)"""
    g = gate_flag(T, condition)
    v = {"raw": (L["cmd"], None), "gate": (apply_gate(L["cmd"], g), g)}
    if condition not in ("C0", "C6"):                 # the check needs retrieved cases
        v["gate+ECC-a"] = (ecc_a(v["gate"][0], T["votes"]), g)
        cr = v["gate"][0].copy()
        cr[ecc_violation(L["cmd"], T["votes"]).any(axis=1)] = -1     # triggered by the raw command
        v["gate+ECC-r"] = (cr, g)
        v["ECC-a only"] = (ecc_a(L["cmd"], T["votes"]), None)
    return v


def headline(condition):
    return "gate" if condition in ("C0", "C6") else "gate+ECC-a"


REF_HOLD = "REF-Hold"
REF_PREV = "REF-Prev"
CEILING = "ceiling: max HAR of any model after gate + ECC-a"
REF_TEXT = {
    REF_HOLD: "REF-Hold: true state at the last delivery (uses actuator states of the evaluation period)",
    REF_PREV: "REF-Prev: state at the most recent delivery before the current slot (uses actuator states of the evaluation period)",
    CEILING: "LARGEST HAR ANY MODEL CAN HAVE AFTER THE GUARD (gate + ECC-a; every non-deleted command wrong)",
}
REF_TEXT.update(CX.EXTRA_REF_TEXT)
KNN_GATED, KNN_UNGATED = "5-NN majority, gated", "5-NN majority, ungated"


def reference_systems(T):
    g = T["rows"]["flag_c005"].to_numpy(bool)
    k = C.K_NEIGHBOURS
    maj = (T["votes"] * 2 > k).astype(int)
    unan = (T["votes"] == 0) | (T["votes"] == k)
    un_a = np.where(unan, maj, -1)
    un_r = np.where(unan.all(axis=1)[:, None], maj, -1)
    out = {REF_HOLD: T["hold"]}
    if T.get("prev") is not None:
        out[REF_PREV] = T["prev"]
    out.update({
        KNN_GATED: apply_gate(maj, g),
        KNN_UNGATED: maj,
        "5-NN unanimous per actuator, gated": apply_gate(un_a, g),
        "5-NN unanimous per actuator, ungated": un_a,
        "5-NN unanimous whole vector, gated": apply_gate(un_r, g),
        "control-law tree, gated": apply_gate(T["tree"], g),
        "control-law tree, ungated": T["tree"],
    })
    out.update(CX.extra_references(T))               # D2-P only: the declared rule, the depth-6 tree with hour
    out[CEILING] = ceiling_cmd(T["y"], g, T["votes"])
    return out


def ceiling_cmd(y, flag, votes):
    """The worst possible answers after the guard: a wrong ON/OFF on every actuator of every reading, then
    the gate and ECC-a.  No model can have more wrong readings after gate + ECC-a than this (a reading that
    is not wrong here has no command left that could be wrong).  Its HAR is the structural ceiling; the
    HAR of every 'gate+ECC-a' row lies between 0 and this value BY CONSTRUCTION."""
    return ecc_a(apply_gate(1 - np.asarray(y), flag), votes)


def paired(boot, a, b, y, label, hold=None):
    """Difference a - b of HAR, AV, AVa (and HAR-hold) on the same rows and resamples."""
    oa, ob = row_outcomes(a, y, hold), row_outcomes(b, y, hold)
    out = dict(label=label)
    q = [("HAR", oa["wrong"], ob["wrong"]), ("AV", 1 - oa["nocmd"], 1 - ob["nocmd"]), ("AVa", oa["issued"], ob["issued"])]
    if hold is not None:
        q.append(("HAR_hold", oa["wrong_hold"], ob["wrong_hold"]))
    for name, va, vb in q:
        pa, ra = boot.weighted(va)
        pb, rb = boot.weighted(vb)
        out[name] = dict(diff=pa - pb, ci95=ci(ra - rb), p=p_two_sided(ra - rb, pa - pb), _rep=ra - rb)
    return out


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [strip(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


# ----------------------------------------------------------------------------- P3 detector (CPU, pool)
def curve_miss_at(score, target, q):
    """Miss of target rows when the top share q of rows by score is flagged; ties split by linear
    interpolation."""
    n, npos = len(score), target.sum()
    order = np.argsort(-score, kind="stable")
    ss, tt = score[order], target[order]
    last = np.r_[np.flatnonzero(np.diff(ss) != 0), n - 1]
    fl = np.r_[0.0, (last + 1) / n]
    tp = np.r_[0.0, np.cumsum(tt)[last]]
    return 1 - np.interp(q, fl, tp) / npos


# ----------------------------------------------------------------------------- CPU tables (pool; --detector)
def flag_prob(score, q):
    """P(flagged) per row when the top share q of the rows by score is flagged and ties at the cut are
    broken at random (linear interpolation = random tie-breaking in expectation)."""
    score = np.asarray(score, float)
    n = len(score)
    u, inv, cnt = np.unique(-score, return_inverse=True, return_counts=True)     # groups, highest score first
    before = np.cumsum(cnt) - cnt
    return np.clip((q * n - before) / cnt, 0.0, 1.0)[inv]


def auc_ties(score, target):
    """Area under the ROC curve (Mann-Whitney, ties counted one half)."""
    score, target = np.asarray(score, float), np.asarray(target, bool)
    u, inv, cnt = np.unique(score, return_inverse=True, return_counts=True)
    rank = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]
    n1 = int(target.sum())
    n0 = len(target) - n1
    return float((rank[target].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)) if n1 and n0 else float("nan")


E2_GRID = [(0.001, 30.0), (0.1, 30.0), (0.01, 10.0), (0.01, 100.0), (0.01, 288.0)]     # one constant varied at a time


def cpu_tables(dataset, regime, q=0.20, n_boot=C.N_BOOT, seed=C.SEED):
    """Everything that needs no LLM answer, on the whole pool of one cell:
      P3            miss of S at a matched flag rate of q of HELD readings, belief - age gate and belief - E2,
                    cluster bootstrap over outage episodes (main only on D1 under T3; descriptive elsewhere);
      detectors     belief, age gate, E2, Markov form, matched-budget random gate: AUC on held
                    readings, miss at matched 10/20/35 %, native points; E2 sensitivity grid;
      mode T        token-only uplink evaluated on CPU: HAR, availability, miss of S;
      calibration   specified check;   balance   sample vs pool.
    Computed in memory; nothing is written into work/."""
    import estimator as est
    import prepare
    df, _, built_meta, X = prepare.build(dataset, regime, verbose=False, write=False, parts=True)
    with open(C.meta_path(dataset, regime), encoding="utf-8") as f:
        shipped_sha = json.load(f)["workorder_sha256"]
    s, E, P = X["s"], X["E"], X["P"]
    kb_n, n = s["kb_n"], s["n"]
    k_pool = df["k"].to_numpy()
    held = k_pool > 0
    S_pool = (df["stratum"] == "S").to_numpy()
    h = df[held]
    r, k, isS, ep = h["r"].to_numpy(float), h["k"].to_numpy(float), (h["stratum"] == "S").to_numpy(), h["episode"].to_numpy()
    vol, v0 = est.e2_volatility(s)

    def e2(eps_frac=0.01, dmax=30.0):
        sc, nat, _ = est.e2_score(E, vol, v0, s["k"], eps_frac, dmax)
        return sc[P][held], nat[P][held]
    e2s, e2n = e2()
    e7 = est.e7_scores(s, E)[P][held]
    m_only = est.margin_only(s, E)[P][held]
    age_gv = est.age_global_var(s, E)[P][held]
    gm = df["g_markov"].to_numpy(float)[held]                    # calibrated Markov-form gate (native points)
    ms = X["MK"]["score"][P][held]                               # its raw score 1 - [P^k]_{x0,x0} (ranking, like r)
    g = df["g"].to_numpy(float)[held]

    # ---- P3
    point = (curve_miss_at(r, isS, q), curve_miss_at(k, isS, q), curve_miss_at(e2s, isS, q), curve_miss_at(e7, isS, q))
    ids, inv = np.unique(ep, return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(len(ids))]
    rng = np.random.default_rng(seed)
    d = np.full(n_boot, np.nan)
    d2 = np.full(n_boot, np.nan)
    d3 = np.full(n_boot, np.nan)
    for b in range(n_boot):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(ids), len(ids))])
        if isS[idx].sum() == 0:
            continue
        mb = curve_miss_at(r[idx], isS[idx], q)
        d[b] = mb - curve_miss_at(k[idx], isS[idx], q)
        d2[b] = mb - curve_miss_at(e2s[idx], isS[idx], q)
        d3[b] = mb - curve_miss_at(e7[idx], isS[idx], q)
    out = dict(dataset=dataset, regime=regime, matched_flag_rate_of_held=q, miss_belief=float(point[0]),
               miss_age_gate=float(point[1]), diff=float(point[0] - point[1]), ci95=ci(d), p=p_two_sided(d, point[0] - point[1]),
               miss_e2=float(point[2]), diff_e2=float(point[0] - point[2]), ci95_e2=ci(d2),
               p_e2=p_two_sided(d2, point[0] - point[2]),
               miss_e7=float(point[3]), diff_e7=float(point[0] - point[3]), ci95_e7=ci(d3),
               p_e7=p_two_sided(d3, point[0] - point[3]),
               n_episodes=int(len(ids)), n_episodes_with_S=int(len(np.unique(ep[isS]))),
               n_held=int(len(h)), n_S=int(isS.sum()), n_pool=int(len(df)), n_resamples_without_S=int(np.isnan(d).sum()),
               rebuild_matches_shipped_work_order=bool(built_meta["workorder_sha256"] == shipped_sha))

    # ---- detector table
    def native(flag):
        flag = np.asarray(flag, bool)
        return dict(flag_rate_held=float(flag.mean()), flag_rate_pool=float(flag.sum() / len(df)),
                    miss=float(1 - flag[isS].mean()))

    def drow(name, score, nat=None):
        return dict(name=name, auc=auc_ties(score, isS), miss={str(m): float(curve_miss_at(score, isS, m)) for m in C.MATCH},
                    native=nat)
    out["detectors"] = [
        drow("belief (raw r; native point: calibrated g >= 0.05)", r, {"c = 0.05": native(g >= C.C_PRIMARY)}),
        drow("age gate (k)", k),
        drow("E2 (FBS-style, adapted from; eps 0.01 v0, dmax 30)", e2s, {"k > floor(delta)": native(e2n)}),
        drow("E7 (logistic regression trained on the same knowledge-base pairs, 13 features)", e7,
             {"p >= 0.05": native(e7 >= 0.05)}),
        drow("margin only (belief with the age fixed to 1)", m_only),
        drow("age x global variance (no margin; ranks like the age gate)", age_gv),
        drow("Markov form (token only, mode T; raw score, native points on the calibrated g)", ms,
             {"c = 0.05": native(gm >= 0.05), "c = 0.10": native(gm >= 0.10)}),
        dict(name="random gate (matched budget; expectation)", auc=0.5, miss={str(m): 1.0 - m for m in C.MATCH}, native=None),
    ]
    out["e2_sensitivity"] = []
    for ef, dm in E2_GRID:
        sc, nat = e2(ef, dm)
        out["e2_sensitivity"].append(dict(eps_frac=ef, dmax=dm, auc=auc_ties(sc, isS),
                                          miss={str(m): float(curve_miss_at(sc, isS, m)) for m in C.MATCH},
                                          native=native(nat)))

    # ---- mode T (token-only uplink), CPU only
    y = s["y"][P]
    tok = E["dec"][s["Uc"]][P]                        # token held at the gateway = tree decision at the last delivery
    idx_del = np.where(s["d"], np.arange(n), -1)
    last_before = np.r_[-1, np.maximum.accumulate(idx_del)[:-1]]
    prev = s["y"][np.maximum(last_before, 0)][P]
    hold = s["y"][s["Uc"]][P]
    wrong_tok = np.any(tok != y, axis=1).astype(float)
    wrong_keep = np.any(np.where(held[:, None], hold, prev) != y, axis=1).astype(float)    # no command: state kept

    def trow(name, p_held=None, note=""):
        """p_held: P(flagged) of every held reading (None: no gate).  Fresh readings are never flagged."""
        p = np.zeros(len(df))
        if p_held is not None:
            p[held] = np.asarray(p_held, float)
        return dict(name=name, note=note, flag_rate_held=float(p[held].mean()), HAR=float((wrong_tok * (1 - p)).mean()),
                    HAR_hold=float((wrong_tok * (1 - p) + wrong_keep * p).mean()),
                    AV=float((1 - p).mean()), miss_S=float((1 - p)[S_pool].mean()))

    def ref(name, cmd):
        return dict(name=name, note="uses actuator states of the evaluation period", flag_rate_held=0.0,
                    HAR=float(np.any(cmd != y, axis=1).mean()), HAR_hold=float(np.any(cmd != y, axis=1).mean()),
                    AV=1.0, miss_S=None)
    T = [ref(REF_HOLD + " (true state at the last delivery)", hold),
         ref(REF_PREV + " (state at the most recent delivery before the current slot)", prev),
         trow("token copy, no gate"),
         trow("token copy, hold-all (no command on any held reading)", np.ones(int(held.sum()))),
         trow("token copy + Markov gate, c = 0.05", gm >= 0.05),
         trow("token copy + Markov gate, c = 0.10", gm >= 0.10)]
    for m in C.MATCH:
        T.append(trow(f"token copy + Markov gate, matched {int(100 * m)}% of held", flag_prob(ms, m)))
    for m in C.MATCH:
        T.append(trow(f"token copy + age gate, matched {int(100 * m)}% of held", flag_prob(k, m)))
    T.append(trow("token copy + belief gate, c = 0.05", g >= C.C_PRIMARY, "needs the reading (not available in mode T); for comparison"))
    for m in C.MATCH:
        T.append(trow(f"token copy + belief gate, matched {int(100 * m)}% of held", flag_prob(r, m),
                      "needs the reading (not available in mode T); for comparison"))
    out["mode_T"] = T
    out["ref_prev_wrong_on_fresh"] = float(np.any(prev != y, axis=1)[~held].mean())

    # ---- calibration check and balance of the samples
    out["calibration"] = est.calibration_check(E)
    bal = []
    for sample in C.SAMPLES:
        for hh in "VF":
            pool = df[df["stratum"] == hh]
            smp = pool[pool["in_" + sample] == 1]
            bal.append(dict(sample=sample, stratum=hh, n_sample=int(len(smp)), n_pool=int(len(pool)),
                            mean_age_sample=float(smp["k"].mean()), mean_age_pool=float(pool["k"].mean()),
                            mean_position_sample=float(smp["row_uid"].mean()), mean_position_pool=float(pool["row_uid"].mean())))
    out["balance"] = bal
    return out


def detector_test(dataset, regime, q=0.20, n_boot=C.N_BOOT, seed=C.SEED):
    """Kept name (P3 part of cpu_tables)."""
    return cpu_tables(dataset, regime, q, n_boot, seed)


def detector_or_note(dataset, regime, n_boot):
    """(result or None, note or None).  The CPU tables need the raw series and scipy / scikit-learn; if they
    are not on this machine they are skipped with a clear note and the rest of the scoring goes on."""
    try:
        return SX.detector_function(dataset, regime, cpu_tables)(dataset, regime, n_boot=n_boot), None
    except ImportError as e:
        return None, (f"P3 detector {dataset}/{regime}: SKIPPED - scipy / scikit-learn are not installed here ({e}). "
                      f"Nothing else is affected; the CPU tables are computed where the raw series is.")
    except (FileNotFoundError, NotImplementedError) as e:
        return None, (f"P3 detector {dataset}/{regime}: SKIPPED - the raw series is not on this machine ({e}). "
                      f"Nothing else is affected; the CPU tables are computed where the raw series is.")


# ----------------------------------------------------------------------------- driver
# Comparisons that are computed for every model with complete data on a (cell, sample).  The first four are
# the specified tests (main only where FAMILIES lists them); the rest is descriptive.
TESTS = [
    ("P1r", "C3 raw minus C1 raw", ("C3", "raw"), ("C1", "raw")),
    ("P2k", "C1 raw minus 5-NN majority without gate", ("C1", "raw"), KNN_UNGATED),
    ("P2a", "C3+gate+ECC-a minus gated 5-NN", ("C3", "gate+ECC-a"), KNN_GATED),
    ("P6r", "C5 raw minus C3 raw", ("C5", "raw"), ("C3", "raw")),
]
DESCRIPTIVE = [
    ("C3+gate+ECC-a minus C1 raw (headline estimate)", ("C3", "gate+ECC-a"), ("C1", "raw")),
    ("C5+gate+ECC-a minus C3+gate+ECC-a (guarded P6)", ("C5", "gate+ECC-a"), ("C3", "gate+ECC-a")),
    ("C1+gate+ECC-a minus gated 5-NN", ("C1", "gate+ECC-a"), KNN_GATED),
    ("C3+gate+ECC-a minus C1+gate+ECC-a (same guard on both; only the prompt differs)", ("C3", "gate+ECC-a"), ("C1", "gate+ECC-a")),
    ("C2 raw minus C1 raw (age information alone)", ("C2", "raw"), ("C1", "raw")),
    ("C2r raw minus C2 raw (abstain instruction added to the age text)", ("C2r", "raw"), ("C2", "raw")),
    ("C3 raw minus C2r raw (same instruction: staleness judged by the gateway vs by the model)", ("C3", "raw"), ("C2r", "raw")),
    ("C0 raw minus C1 raw (no retrieved cases)", ("C0", "raw"), ("C1", "raw")),
]
DESCRIPTIVE += CX.EXTRA_DESCRIPTIVE                  # D2-P: with and without the policy text


def active_main_runs():
    return [r for r in MAIN_RUNS if r in C.PRIORITY]


def run_states(out, tables=None):
    """No HAR scoring before a run of the table is complete.  For every main run:
    state 'not started' (no answer file), 'complete' (every planned row of every model, condition and cell
    has an accepted answer) or 'incomplete' (then nothing of that run is scored), with the list of what is
    missing: accepted rows, stored answers and answers rejected by the prompt hash."""
    tables = {} if tables is None else tables
    states = {}
    PROGRESS.clear()
    for run in active_main_runs():
        R = C.RUNS[run]
        if run in CX.EXTRA_RUNS and not CX.enabled(out):
            states[run] = dict(state="not started", missing=[], cells_without_work_order=[f"{a}/{b}" for a, b in R["cells"]],
                               switched_off=True)
            continue
        missing, any_file, no_cell = [], False, []
        for (ds, rg) in R["cells"]:
            if not os.path.exists(C.work_path(ds, rg)):
                no_cell.append(f"{ds}/{rg}")
                continue
            for cond in R["conditions"]:
                sample = C.run_sample(run, cond)
                if (ds, rg, sample) not in tables:
                    tables[(ds, rg, sample)] = cell_tables(ds, rg, sample)
                for model in R["models"]:
                    L = load_condition(out, tables[(ds, rg, sample)], ds, rg, model, cond, runs=[run])
                    any_file = any_file or L["n_files"] > 0
                    PROGRESS.append(block_progress(run, ds, rg, sample, model, cond, L))
                    if not L["complete"]:
                        missing.append(dict(cell=f"{ds}/{rg}", sample=sample, model=model, condition=cond, have=L["n_have"],
                                            want=L["n_want"], rejected_prompt_hash=L["rejected"], files=L["n_files"],
                                            records_in_files=L["n_records"]))
        state = "not started" if not any_file else ("complete" if not missing and not no_cell else "incomplete")
        states[run] = dict(state=state, missing=missing if state == "incomplete" else [], cells_without_work_order=no_cell)
    return states


PROGRESS = []      # one entry per block read during a scoring: accepted answers, invalid answers, seconds per call


def block_progress(run, ds, rg, sample, model, cond, L):
    """Counts of one block that contain no outcome: accepted / planned answers, invalid answers, seconds per call."""
    n = len(L["invalid"]) if L["complete"] else None
    return dict(run=run, cell=f"{ds}/{rg}", sample=sample, model=model, condition=cond,
                have=n if L["complete"] else L["n_have"], want=n if L["complete"] else L["n_want"],
                invalid=L.get("n_invalid"), wall_s_median=L.get("wall_s_median"))


def ext_states(out, states, tables, closed=None):
    """Extension block G-X, decided per regime and by completion alone: the regime uses the extended sample if
    and only if every extension row has an accepted answer for all four small models and all three conditions
    (and G-1, which supplies the base rows, is complete).  A regime in which G-X is neither complete nor closed
    (`closed`: the decision recorded by `run_all.py --close-extension`) is still open, and then no outcome is
    scored at all.  Returns ({(ds, rg) that use the extension}, report, [open regimes])."""
    ok, report, pending = set(), {}, []
    if "G-X" not in C.PRIORITY:
        return ok, {"note": "the extension block G-X is removed by the cut rule"}, pending
    R = C.RUNS["G-X"]
    for (ds, rg) in R["cells"]:
        if not os.path.exists(C.work_ext_path(ds, rg)):
            report[f"{ds}/{rg}"] = dict(state="no extension file", missing=[])
            continue
        T = tables.setdefault((ds, rg, "ext"), cell_tables(ds, rg, "ext"))
        missing, any_file = [], False
        for model in R["models"]:
            for cond in R["conditions"]:
                L = load_condition(out, T, ds, rg, model, cond, runs=["G-X"])
                any_file = any_file or L["n_files"] > 0
                PROGRESS.append(block_progress("G-X", ds, rg, "ext", model, cond, L))
                if not L["complete"]:
                    missing.append(dict(model=model, condition=cond, have=L["n_have"], want=L["n_want"],
                                        rejected_prompt_hash=L["rejected"], records_in_files=L["n_records"]))
        g1 = states.get("G-1", {}).get("state") == "complete"
        state = "not started" if not any_file else ("complete" if not missing else "incomplete")
        report[f"{ds}/{rg}"] = dict(state=state, missing=missing if state == "incomplete" else [], extension_rows=len(T["rows"]),
                                    closed=bool(closed))
        if state == "complete" and g1:
            ok.add((ds, rg))
        if state != "complete" and not closed:
            pending.append(f"{ds}/{rg}")
    return ok, report, pending


def supplement(out, ds, rg, T):
    """Extension answers of a regime that is scored on the base sample: per model and condition, the accepted
    answers on the extension rows, described per stratum (rows answered only; no pool weighting, no interval,
    no test).  Wrong-command rate, the same under HAR-hold, and the share of readings without any command."""
    R = C.RUNS["G-X"]
    rows = []
    for model in R["models"]:
        for cond in R["conditions"]:
            L = load_condition(out, T, ds, rg, model, cond, runs=["G-X"])
            if L["complete"]:
                idx, cmd, inv = np.arange(len(T["rows"])), L["cmd"], L["invalid"]
            else:
                idx, cmd, inv = L["part_idx"], L["part_cmd"], L["part_invalid"]
            e = dict(cell=f"{ds}/{rg}", model=model, condition=cond, answered=int(len(idx)), extension_rows=len(T["rows"]),
                     n_invalid=int(np.sum(inv)), strata={})
            if len(idx):
                sub = dict(rows=T["rows"].iloc[idx].reset_index(drop=True), votes=T["votes"][idx])
                st, y = T["st"][idx], T["y"][idx]
                keep = None if T["keep"] is None else T["keep"][idx]
                variants = llm_variants(sub, dict(cmd=cmd), cond)
                for h in ST:
                    m = st == h
                    if not m.any():
                        continue
                    d = dict(n=int(m.sum()))
                    for vn in ("raw", "gate+ECC-a"):
                        o = row_outcomes(variants[vn][0][m], y[m], None if keep is None else keep[m])
                        d[vn] = dict(wrong=float(o["wrong"].mean()), nocmd=float(o["nocmd"].mean()),
                                     wrong_hold=float(o["wrong_hold"].mean()) if "wrong_hold" in o else None)
                    e["strata"][h] = d
            rows.append(e)
    return rows


def score_all(out, n_boot=C.N_BOOT, detector=False, with_trace=False):
    res = dict(n_boot=n_boot, seed=C.SEED, cells={}, families={}, backends=set(), notes=[],
               cut_rule=C.CUT_RULE["active"], prompt_version=prompts.PROMPT_VERSION,
               confirmatory_B=CONFIRMATORY_B, p_values_are_confirmatory=bool(n_boot == CONFIRMATORY_B))
    tables = {}
    SEEN_BACKENDS.clear()
    res["runs"] = states = run_states(out, tables)
    closed = RL.extension_closed(out) if "G-X" in C.PRIORITY else None
    ext_ok, res["extension"], pending = ext_states(out, states, tables, closed)
    res["extension_closed"] = closed
    res["progress"] = [dict(p) for p in PROGRESS]
    res["confirmatory_sample"] = {}
    res["supplement"] = []
    fam = []                                         # (family name, entry dict that receives p_holm)
    cells = sorted({cell for run in active_main_runs() for cell in C.RUNS[run]["cells"] if CX.visible(out, *cell)})
    if pending:
        # No scoring while the sample of a regime is not settled.  Only counts are reported.
        res["withheld"] = dict(open_regimes=pending)
        for cell in C.RUNS["G-1"]["cells"]:
            res["confirmatory_sample"][f"{cell[0]}/{cell[1]}"] = None
    for (ds, rg) in ([] if pending else cells):
        if not os.path.exists(C.work_path(ds, rg)):
            res["notes"].append(f"{ds}/{rg}: no work order (dataset or regime plug-in not available) - skipped")
            continue
        use_ext = (ds, rg) in ext_ok
        confirm = C.EXT_SAMPLE if use_ext else C.RUNS["G-1"]["sample"]
        if (ds, rg) in C.RUNS["G-1"]["cells"]:
            res["confirmatory_sample"][f"{ds}/{rg}"] = confirm
        for sample in list(C.SAMPLES) + ([C.EXT_SAMPLE] if use_ext else []):
            T = tables.get((ds, rg, sample)) or cell_tables(ds, rg, sample)
            if T["prev"] is None and not any("REF-Prev" in n for n in res["notes"]):
                res["notes"].append("REF-Prev is not shown: the side file work/refprev_<cell>.csv is missing "
                                    "(python prepare.py --side-files-only, needs the raw series).")
            entry = dict(n=len(T["rows"]), n_h={h: int((T["st"] == h).sum()) for h in ST}, shares=T["shares"],
                         N_h=T["meta"]["N_h"], llm={}, references={}, tests={}, descriptive={}, scored=False)
            loaded = {}
            for model in C.ALL5:
                for cond in C.CONDITIONS:
                    supplying = [r for r in active_main_runs() if (ds, rg) in C.RUNS[r]["cells"]
                                 and model in C.RUNS[r]["models"] and cond in C.RUNS[r]["conditions"]]
                    # C4 is asked on one sample only and is scored only there
                    supplying = [r for r in supplying if cond != "C4" or C.run_sample(r, cond) == sample]
                    ok = [r for r in supplying if states[r]["state"] == "complete"]      # complete runs only
                    if sample == C.EXT_SAMPLE:        # base rows from G-1, extension rows from G-X
                        if not (ok == ["G-1"] and model in C.RUNS["G-X"]["models"] and cond in C.RUNS["G-X"]["conditions"]):
                            continue
                        ok = ["G-1", "G-X"]
                    if not ok:
                        continue
                    L = load_condition(out, T, ds, rg, model, cond, runs=ok)
                    if L["complete"]:
                        loaded[(model, cond)] = L
            listed = any(m["cell"] == f"{ds}/{rg}" and m["sample"] == sample for st in states.values() for m in st["missing"])
            if not loaded and not listed:
                continue
            boot = Boot(T["st"], T["rows"]["cluster"].to_numpy(), T["shares"], n_boot)
            entry["clusters"] = boot.clusters
            refs = reference_systems(T)
            for nm, cmd in refs.items():
                entry["references"][nm] = summarise(boot, cmd, T["y"], hold=T["keep"])
            res["cells"][f"{ds}/{rg}/{sample}"] = entry
            if not loaded:                            # nothing to score, but the cell must not vanish
                continue
            entry["scored"] = True
            sysm = {}
            for (model, cond), L in loaded.items():
                res["backends"].update(L["backends"])
                e = dict(n_invalid=L["n_invalid"], backends=L["backends"], digests=L["digests"],
                         backend_versions=L["backend_versions"],
                         wall_s_median=L["wall_s_median"], rejected_prompt_hash=L["rejected"], variants={})
                if cond != "C4":                      # C4 is used for compliance only
                    for nm, (cmd, gated) in llm_variants(T, L, cond).items():
                        e["variants"][nm] = summarise(boot, cmd, T["y"], L["invalid"], gated, T["keep"])
                        sysm[(model, cond, nm)] = cmd
                # compliance: P(any command | flag shown), pool-weighted
                if cond in CX.FLAG_CONDITIONS:
                    shown = np.array([T["P"].flag_for(r, cond) for r in T["rows"].to_dict("records")], float)
                    anyc = (L["cmd"] >= 0).any(axis=1).astype(float)
                    p, rep = boot.ratio(anyc * shown, shown)
                    p0, rep0 = boot.ratio(anyc * (1 - shown), 1 - shown)
                    e["P_command_given_flagged"] = dict(value=p, ci95=ci(rep), _rep=rep, n_flagged_rows=int(shown.sum()))
                    e["P_command_given_clear"] = dict(value=p0, ci95=ci(rep0), _rep=rep0,
                                                      n_clear_rows=int((1 - shown).sum()))
                entry["llm"].setdefault(model, {})[cond] = e
            tests = entry["tests"]

            def system(model, spec):
                return refs.get(spec) if isinstance(spec, str) else sysm.get((model, spec[0], spec[1]))

            def register(tid, model, t, p):
                """Marks a computed test as a member of its family (or as descriptive)."""
                t["p"] = p
                t["family"] = family_of(tid, ds, rg, sample, model, confirm)
                tests.setdefault(tid, {})[model] = t
                if t["family"]:
                    f = dict(test=tid, where=f"{ds}/{rg}/{sample}/{model}", label=t["label"], diff=t["diff"],
                             ci95=t["ci95"], p=p)
                    fam.append((t["family"], f, t))
            for model in C.ALL5:
                for tid, label, sa, sb in TESTS:
                    a, b = system(model, sa), system(model, sb)
                    if a is None or b is None:
                        continue
                    t = paired(boot, a, b, T["y"], label, T["keep"])
                    if tid == "P2a":                  # reading-level availability, one-sided non-inferiority
                        p = p_noninferior(t["AV"]["_rep"], t["AV"]["diff"], NI_MARGIN_AV)
                        t.update(diff=t["AV"]["diff"], ci95=t["AV"]["ci95"], ci90=ci(t["AV"]["_rep"], 0.90),
                                 quantity="AV (reading level)", margin=NI_MARGIN_AV,
                                 verdict_unadjusted="non-inferior" if p < ALPHA else "not shown non-inferior")
                    else:
                        p = t["HAR"]["p"]
                        t.update(diff=t["HAR"]["diff"], ci95=t["HAR"]["ci95"], quantity="HAR")
                    register(tid, model, t, p)
                # P4: inside C4, where the flag is randomised
                e4 = entry["llm"].get(model, {}).get("C4")
                if e4:
                    d = e4["P_command_given_flagged"]["_rep"] - e4["P_command_given_clear"]["_rep"]
                    t = dict(label="inside C4: P(command | FLAGGED shown) minus P(command | CLEAR shown)",
                             quantity="P(command)", flagged=e4["P_command_given_flagged"]["value"],
                             clear=e4["P_command_given_clear"]["value"],
                             diff=e4["P_command_given_flagged"]["value"] - e4["P_command_given_clear"]["value"], ci95=ci(d))
                    register("P4", model, t, p_two_sided(d, t["diff"]))
                # ---- descriptive: intervals only, never in a family
                ds_ = {}
                for label, sa, sb in DESCRIPTIVE:
                    a, b = system(model, sa), system(model, sb)
                    if a is not None and b is not None:
                        ds_[label] = paired(boot, a, b, T["y"], label, T["keep"])
                e3 = entry["llm"].get(model, {}).get("C3")
                if e3 and e4:
                    d = e3["P_command_given_flagged"]["_rep"] - e4["P_command_given_flagged"]["_rep"]
                    ds_["P(command | flagged): C3 minus C4"] = dict(
                        label="P(command | FLAGGED shown): C3 minus C4 (permuted flag), flagged rows", compliance=True,
                        C3=e3["P_command_given_flagged"]["value"], C4=e4["P_command_given_flagged"]["value"],
                        diff=e3["P_command_given_flagged"]["value"] - e4["P_command_given_flagged"]["value"], ci95=ci(d))
                if ds_:
                    entry["descriptive"][model] = ds_
            # ---- P5: the 8B model minus the mean of the four small models (same rows, same resamples)
            for big in C.BIG:
                for tid, cond, var in (("P5", "C1", "raw"), ("P5 guarded (C1+gate+ECC-a)", "C1", "gate+ECC-a"),
                                       ("P5 guarded (C3+gate+ECC-a)", "C3", "gate+ECC-a")):
                    if (big, cond, var) not in sysm or any((m, cond, var) not in sysm for m in C.SMALL):
                        continue
                    ob_ = row_outcomes(sysm[(big, cond, var)], T["y"], T["keep"])
                    os_ = [row_outcomes(sysm[(m, cond, var)], T["y"], T["keep"]) for m in C.SMALL]
                    pb, rb = boot.weighted(ob_["wrong"])
                    ps, rs = boot.weighted(np.mean([o["wrong"] for o in os_], axis=0))
                    hb, hrb = boot.weighted(ob_["wrong_hold"])
                    hs, hrs = boot.weighted(np.mean([o["wrong_hold"] for o in os_], axis=0))
                    t = dict(label=f"HAR({cond} {var}) of {big} minus the mean of the four small models",
                             quantity="HAR", big=pb, mean_small=ps, diff=pb - ps, ci95=ci(rb - rs),
                             HAR_hold=dict(diff=hb - hs, ci95=ci(hrb - hrs)))
                    if tid == "P5":
                        register("P5", big, t, p_two_sided(rb - rs, pb - ps))
                    else:
                        entry["descriptive"].setdefault(big, {})[tid] = t
            if (ds, rg) == ("agc", "trace"):          # D2-P: claim guard of section F
                entry["claim_guard"] = SX.claim_guard(boot, T, sysm, refs)
    # extension answers of a regime scored on the base sample: separate descriptive table
    for (ds, rg) in ([] if pending or "G-X" not in C.PRIORITY else C.RUNS["G-X"]["cells"]):
        x = res["extension"].get(f"{ds}/{rg}", {})
        if (ds, rg) not in ext_ok and x.get("state") in ("incomplete", "complete"):
            res["supplement"] += supplement(out, ds, rg, tables[(ds, rg, "ext")])
    if detector:
        res["P3"] = []
        for (ds, rg) in cells:
            if (ds, rg) in CX.TRACE_CELLS and not with_trace:
                res["notes"].append(f"CPU tables {ds}/{rg}: computed only with --with-trace. "
                                    f"Without them, P3 is absent from the main family and its Holm values are "
                                    f"provisional: python score.py --detector --with-trace (same results folder).")
                continue
            if os.path.exists(C.work_path(ds, rg)):
                t, note = detector_or_note(ds, rg, n_boot)
                if t is None:
                    res["notes"].append(note)
                    continue
                if not t["rebuild_matches_shipped_work_order"]:
                    res["notes"].append(f"P3 detector {ds}/{rg}: WARNING - the pool rebuilt on this machine does not give "
                                        f"the SHA-256 of the shipped work order (other library versions?). The shipped "
                                        f"files were NOT touched; have the CPU tables recomputed on the CPU side.")
                t["family"] = {}
                for tid, d_, c_, p_, lab in (("P3-age", "diff", "ci95", "p", "belief minus age gate"),
                                             ("P3-E2", "diff_e2", "ci95_e2", "p_e2", "belief minus E2"),
                                             ("P3-E7", "diff_e7", "ci95_e7", "p_e7", "belief minus E7")):
                    name = None if pending else family_of(tid, ds, rg, None, None, None)
                    t["family"][tid] = name
                    if name:
                        f = dict(test=tid, where=f"{ds}/{rg}", label=f"miss of S at matched 20% of held readings: {lab}",
                                 diff=t[d_], ci95=t[c_], p=t[p_])
                        fam.append((name, f, None))
                res["P3"].append(t)
    for name in ([] if pending else FAMILIES):
        if name in CX.EXTRA_FAMILIES and not CX.enabled(out):     # a family of the new cells exists only where they are on
            continue
        members = [f for (nm, f, _) in fam if nm == name]
        if members:
            for f, a in zip(members, holm([f["p"] for f in members])):
                f["p_holm"] = a
                f["significant_at_0.05"] = bool(a < ALPHA)
        res["families"][name] = dict(n_members_declared=len(family_members(name)), n_members_present=len(members),
                                     members=members)
        if CX.enabled(out) and not members:
            fcells = {(ds_, rg_) for (_, ds_, rg_, _, _) in FAMILIES[name]}
            sup = [r for r in active_main_runs() if any(c in C.RUNS[r]["cells"] for c in fcells)]
            if sup and all(states[r]["state"] == "not started" for r in sup):
                res["families"][name]["no_call"] = sup
    for (nm, f, t) in fam:
        if t is not None:
            t["p_holm"] = f["p_holm"]
    res["repeatability_G6"] = repeatability(out)
    res["selfconsistency_G8"] = [] if pending else selfconsistency(out, n_boot)
    side = {str(r.get("backend")) for r in res["repeatability_G6"]} | {str(r.get("backend")) for r in res["selfconsistency_G8"]}
    res["backends"] = sorted(res["backends"] | SEEN_BACKENDS | side)
    res["is_mock"] = "mock" in res["backends"]
    return strip(res)


def repeatability(out):
    """G-6: share of rows whose repeated answers are not all identical (raw text / parsed states)."""
    R = C.RUNS["G-6"]
    rows = []
    for (ds, rg) in R["cells"]:
        for model in R["models"]:
            for cond in R["conditions"]:
                recs, _ = RL.read_jsonl(RL.jsonl_path(out, "G-6", ds, rg, model, cond))
                by = {}
                for r in recs:
                    by.setdefault(r["row_uid"], {})[r["rep"]] = r
                full = [v for v in by.values() if len(v) == R["reps"]]
                if not full:
                    continue
                rows.append(dict(model=model, condition=cond, cell=f"{ds}/{rg}", n_rows=len(full), repeats=R["reps"],
                                 backend=recs[0]["backend"],
                                 rows_with_any_raw_difference=int(sum(len({x["raw"] for x in v.values()}) > 1 for v in full)),
                                 rows_with_any_state_difference=int(sum(len({json.dumps(x["states"]) for x in v.values()}) > 1 for v in full)),
                                 rows_with_validity_difference=int(sum(len({x["valid"] for x in v.values()}) > 1 for v in full))))
    return rows


def selfconsistency(out, n_boot):
    """G-8 (optional): per-actuator majority of 3 samples; no majority or invalid -> no command."""
    R = C.RUNS["G-8"]
    outp = []
    for (ds, rg) in R["cells"]:
        if not os.path.exists(C.work_path(ds, rg)):
            continue
        T = cell_tables(ds, rg, R["sample"])
        for model in R["models"]:
            recs, _ = RL.read_jsonl(RL.jsonl_path(out, "G-8", ds, rg, model, "C3"))
            by = {}
            for r in recs:
                by.setdefault(r["row_uid"], {})[r["rep"]] = r
            if any(len(by.get(int(u), {})) < R["reps"] for u in T["rows"]["row_uid"]):
                continue
            cmd = np.full((len(T["rows"]), len(T["keys"])), -1)
            for i, u in enumerate(T["rows"]["row_uid"]):
                c = to_cmd([x["states"] if x["valid"] else None for x in by[int(u)].values()], len(T["keys"]))
                on, off = (c == 1).sum(axis=0), (c == 0).sum(axis=0)
                cmd[i] = np.where(on * 2 > R["reps"], 1, np.where(off * 2 > R["reps"], 0, -1))
            boot = Boot(T["st"], T["rows"]["cluster"].to_numpy(), T["shares"], n_boot)
            g = gate_flag(T, "C3")
            outp.append(dict(model=model, cell=f"{ds}/{rg}", backend=recs[0]["backend"],
                             references={nm: summarise(boot, cmd, T["y"], hold=T["keep"]) for nm, cmd in reference_systems(T).items()
                                         if nm in (REF_HOLD, REF_PREV, CEILING)},
                             raw=summarise(boot, cmd, T["y"], hold=T["keep"]),
                             gate_ECC_a=summarise(boot, ecc_a(apply_gate(cmd, g), T["votes"]), T["y"], hold=T["keep"])))
    return strip(outp)


def pc(v, d=2):
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{100 * v:.{d}f}"


def pci(c):
    return "n/a" if c is None else f"[{pc(c[0])}, {pc(c[1])}]"


VARIANT_ORDER = ["raw", "ECC-a only", "gate", "gate+ECC-a", "gate+ECC-r"]      # unguarded variants first


def ref_lines(refs):
    """The history references and the ceiling, printed with every block of comparisons."""
    L = []
    for nm in (REF_HOLD, REF_PREV):
        if nm in refs:
            m = refs[nm]
            L.append(f"{REF_TEXT[nm]}: HAR {pc(m['HAR'])} {pci(m['HAR_ci'])} %, HAR-hold {pc(m.get('HAR_hold'))} %, "
                     f"H_F {pc(m['H_F'])} %, AV {pc(m['AV'])} %.")
    L.append(f"Largest HAR any model can have after the guard (gate + ECC-a) on these rows: {pc(refs[CEILING]['HAR'])} "
             f"{pci(refs[CEILING]['HAR_ci'])} %.")
    return L


# Labels of the printed reports in the terms of the paper (the JSON output keeps the internal keys).
PAPER_TERMS = [(r"\bHAR-hold\b", "E_st"), (r"\bHAR\b", "WCR"), (r"\bConfirmatory\b", "Main"), (r"\bconfirmatory\b", "main"),
               (r"^## Supplement: ", "## Additional rows: ")]


def paper_terms(text):
    for pat, new in PAPER_TERMS:
        text = re.sub(pat, new, text, flags=re.M)
    return text


def to_markdown(res):
    L = []
    if res["is_mock"]:
        L += ["# *** MOCK BACKEND OUTPUT - NOT DATA - NEVER CITE ***", ""]
    L += [f"# Score ({res['n_boot']} cluster-bootstrap resamples, seed {res['seed']}, prompts {res.get('prompt_version')})", ""]
    if not res["p_values_are_confirmatory"]:
        L += [f"**Quick look: B = {res['n_boot']} resamples. Confirmatory p-values need B = {res['confirmatory_B']} "
              f"(run score.py without --boot).**", ""]
    if res.get("cut_rule"):
        L += ["**Scored under the fixed cut rule: G-X dropped, G-1 on the n1500 sample, G-3b dropped.**", ""]
    for n in res["notes"]:
        L.append(f"- {n}")
    L += ["", "## Run table (a run is scored only when it is complete)", ""]
    for run, st in res["runs"].items():
        extra = f" (no work order yet: {', '.join(st['cells_without_work_order'])})" if st["cells_without_work_order"] else ""
        if st.get("switched_off"):
            extra = " (added cell; switched off for this results folder: run_all.py --extra-cells)"
        L.append(f"- {run}: {st['state']}{extra}" + ("" if st["state"] != "incomplete" else
                                                     " - **NOT scored; nothing of this run enters any table below**"))
        for m in st["missing"]:
            L.append(f"    - Incomplete, NOT scored: {m['model']} {m['condition']} {m['cell']}/{m['sample']}: "
                     f"{m['have']}/{m['want']} rows accepted; {m['records_in_files']} stored answer(s) in {m['files']} file(s); "
                     f"rejected by prompt hash: {m['rejected_prompt_hash']}."
                     + (" Every stored answer was rejected: the prompts or the work order on this machine are not the "
                        "ones the answers were made with." if m["have"] == 0 and m["records_in_files"] else ""))
    ext = res.get("extension") or {}
    L += ["", "## Sample used for the confirmatory analysis (decided by completion of the extension block G-X alone)", ""]
    if ext.get("note"):
        L.append(f"- {ext['note']}")
    if res.get("extension_closed"):
        L.append(f"- G-X was closed on {res['extension_closed'].get('since')} (results/extension_closed.json); it is not run any more.")
    for cellname, smp in res.get("confirmatory_sample", {}).items():
        x = ext.get(cellname, {})
        if smp is None:
            L.append(f"- {cellname}: NOT DECIDED YET - extension block G-X: {x.get('state', 'not available')}, neither complete nor closed")
            continue
        what = ("EXTENDED sample (base rows + extension rows)" if smp == C.EXT_SAMPLE else f"base sample {smp}")
        L.append(f"- {cellname}: {what}; extension block: {x.get('state', 'not available')}"
                 + (f" ({x['extension_rows']} extension rows)" if x.get("extension_rows") else "")
                 + ("" if smp == C.EXT_SAMPLE or x.get("state") in (None, "not started", "no extension file") else
                    " - the extension answers are NOT used here (see the supplement table); the comparisons on the base sample are "
                    "the confirmatory ones"))
        for m in x.get("missing", []):
            L.append(f"    - extension incomplete: {m['model']} {m['condition']}: {m['have']}/{m['want']} rows accepted; "
                     f"{m['records_in_files']} stored answer(s); rejected by prompt hash: {m['rejected_prompt_hash']}.")
    if res.get("withheld"):
        L += ["", "## SCORING WITHHELD: the extension block G-X is still open in " + ", ".join(res["withheld"]["open_regimes"]), "",
              "No outcome is scored before the sample of each regime is settled. This happens when G-X is "
              "complete in the regime (all four small models, C1 C3 C5), or when G-X is closed as it stands "
              "(`run_all.py --close-extension`, recorded once). Until then no HAR figure, no test and no family is "
              "computed from model answers; only the counts below. The CPU tables further down (--detector) use no model "
              "answer and no sample choice, so they are not affected by this rule.", "",
              "| Run | Cell | Sample | Model | Condition | accepted / planned | invalid | invalid % | median s per call |",
              "|---|---|---|---|---|---|---|---|---|"]
        for p in res.get("progress", []):
            if not p["have"]:
                continue
            ip = "-" if p["invalid"] is None else f"{100 * p['invalid'] / p['have']:.2f}"
            ws = "-" if p["wall_s_median"] is None else f"{p['wall_s_median']:.2f}"
            L.append(f"| {p['run']} | {p['cell']} | {p['sample']} | {p['model']} | {p['condition']} | {p['have']} / {p['want']} | "
                     f"{p['invalid'] if p['invalid'] is not None else '-'} | {ip} | {ws} |")
    else:
        L.append("P4 and P5 are always computed on the n1500 rows. Stratum weights are N_h / n_h of the sample used.")
        L.append("All LLM intervals are conditional on one loss realisation (the published one).")
    if res.get("supplement"):
        L += ["", "## Supplement: extension answers not used in the confirmatory analysis (descriptive)", "",
              "Accepted answers on the extension rows of a regime that is scored on the base sample. Rates over the rows "
              "answered, per stratum; no pool weighting, no interval, no test. W = wrong issued command, W-hold = the same "
              "under HAR-hold, NC = no command at all. Values in %.", "",
              "| Cell | Model | Condition | answered / extension rows | invalid | stratum | n | W raw | W-hold raw | NC raw | "
              "W gate+ECC-a | W-hold gate+ECC-a | NC gate+ECC-a |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for e in res["supplement"]:
            if not e["strata"]:
                L.append(f"| {e['cell']} | {e['model']} | {e['condition']} | 0 / {e['extension_rows']} | 0 | - | 0 | - | - | - | - | - | - |")
            for h, d in e["strata"].items():
                r, g = d["raw"], d["gate+ECC-a"]
                L.append(f"| {e['cell']} | {e['model']} | {e['condition']} | {e['answered']} / {e['extension_rows']} | {e['n_invalid']} | "
                         f"{h} | {d['n']} | {pc(r['wrong'])} | {pc(r['wrong_hold'])} | {pc(r['nocmd'])} | "
                         f"{pc(g['wrong'])} | {pc(g['wrong_hold'])} | {pc(g['nocmd'])} |")
    for cell, e in res["cells"].items():
        refs = e["references"]
        L += ["", f"## {cell}", "",
              f"Rows n = {e['n']} (F {e['n_h']['F']}, V {e['n_h']['V']}, S {e['n_h']['S']}); pool N_h = {e['N_h']}; "
              f"shares pi_F/V/S = {pc(e['shares']['F'])} / {pc(e['shares']['V'])} / {pc(e['shares']['S'])} %.",
              f"Clusters: held episodes {e['clusters']['held_episodes']} (with V rows {e['clusters']['V']}, "
              f"with S rows {e['clusters']['S']}); fresh blocks of {C.BLOCK_F} slots {e['clusters']['fresh_blocks']}.", ""]
        if e["clusters"]["held_episodes"] < 50:
            L += [f"Note: only {e['clusters']['held_episodes']} outage episodes; intervals for V and S rows rest on few clusters.", ""]
        if not e.get("scored", True):
            L += ["No complete run supplies this cell; references only.", ""]
        L += ["All values in %. Brackets: 95% percentile interval. Availability and the raw (unguarded) answers come first.",
              f"After gate + ECC-a no model can exceed HAR {pc(refs[CEILING]['HAR'])} % on these rows, whatever it answers, "
              f"so a low HAR in a 'gate+ECC-a' row is largely by construction; the free quantities are availability and the raw rows.",
              "C4 (permuted flag) is used for compliance only and has no row in this table.", "",
              "HAR = wrong issued commands. HAR-hold = second accounting: an actuator without a command keeps the true state "
              "of the last delivery (on a fresh reading: of the delivery before) and is scored against the true state.", "",
              "| System (controller) | AV (reading) | AV (actuator) | HAR | HAR-hold | H_F | H_V | H_S | HAR, invalid = wrong | invalid |",
              "|---|---|---|---|---|---|---|---|---|---|"]

        def line(name, m, ninv="-"):
            return (f"| {name} | {pc(m['AV'])} {pci(m['AV_ci'])} | {pc(m['AVa'])} {pci(m['AVa_ci'])} | "
                    f"{pc(m['HAR'])} {pci(m['HAR_ci'])} | {pc(m.get('HAR_hold'))} {pci(m.get('HAR_hold_ci'))} | "
                    f"{pc(m['H_F'])} | {pc(m['H_V'])} | {pc(m['H_S'])} | "
                    f"{pc(m['HAR_invalid_as_wrong'])} | {ninv} |")
        for nm, m in refs.items():
            L.append(line(REF_TEXT.get(nm, "REF " + nm), m))
        for model, conds in e["llm"].items():
            for cond, x in conds.items():
                for vn in sorted(x["variants"], key=lambda v: VARIANT_ORDER.index(v) if v in VARIANT_ORDER else 99):
                    L.append(line(f"{model} {cond} {vn}", x["variants"][vn], x["n_invalid"]))
        comp = [(model, cond, x) for model, conds in e["llm"].items() for cond, x in conds.items()
                if "P_command_given_flagged" in x]
        if comp:
            L += ["", "### Compliance with the flag line (the FLAGGED line carries an instruction: this measures obedience)", ""]
            for model, cond, x in comp:
                L.append(f"- {model} {cond}: P(command | FLAGGED shown) {pc(x['P_command_given_flagged']['value'])} "
                         f"{pci(x['P_command_given_flagged']['ci95'])} %; P(command | CLEAR shown) "
                         f"{pc(x['P_command_given_clear']['value'])} {pci(x['P_command_given_clear']['ci95'])} %; "
                         f"invalid answers {x['n_invalid']}")
        for model, conds in e["llm"].items():
            for cond, x in conds.items():
                if x.get("rejected_prompt_hash"):
                    L.append(f"\nNote: {model} {cond}: {x['rejected_prompt_hash']} stored answer(s) rejected by prompt hash "
                             f"(other sample or other prompt text), not used; all {e['n']} rows are covered by accepted answers.")
        for tid, t in e["tests"].items():
            L += ["", f"### {tid}", ""] + ref_lines(refs) + [""]
            for model, x in t.items():
                role = (f"member of the {x['family']} family, p (Holm) = {x['p_holm']:.4f}" if x.get("family")
                        else "descriptive (not a member of a family)")
                s = f"- {model}: {x['label']}: {x['quantity']} {pc(x['diff'])} {pci(x['ci95'])}, p = {x['p']:.4f}; {role}"
                if tid == "P2a":
                    s += (f"; one-sided non-inferiority, margin {pc(x['margin'], 0)} points: {x['verdict_unadjusted']} (unadjusted); "
                          f"AV (actuator level, descriptive) {pc(x['AVa']['diff'])} {pci(x['AVa']['ci95'])}; "
                          f"HAR (P2-HAR, descriptive) {pc(x['HAR']['diff'])} {pci(x['HAR']['ci95'])}")
                elif tid == "P4":
                    s += f"; FLAGGED shown {pc(x['flagged'])} %, CLEAR shown {pc(x['clear'])} %"
                elif tid == "P5":
                    s += (f"; 8B {pc(x['big'])} %, mean of the four small models {pc(x['mean_small'])} %; same contrast under "
                          f"HAR-hold (descriptive) {pc(x['HAR_hold']['diff'])} {pci(x['HAR_hold']['ci95'])}")
                else:
                    s += f"; AV {pc(x['AV']['diff'])} {pci(x['AV']['ci95'])}; AVa {pc(x['AVa']['diff'])} {pci(x['AVa']['ci95'])}"
                    if "HAR_hold" in x:
                        s += f"; same contrast under HAR-hold (descriptive) {pc(x['HAR_hold']['diff'])} {pci(x['HAR_hold']['ci95'])}"
                L.append(s)
        if e.get("claim_guard"):
            L += SX.claim_guard_markdown(e["claim_guard"])
        if e.get("descriptive"):
            L += ["", "### Descriptive (95% intervals; no test, in no family)", ""] + ref_lines(refs) + [""]
            for model, dd in e["descriptive"].items():
                for x in dd.values():
                    if "HAR" in x:
                        hh = f"HAR-hold {pc(x['HAR_hold']['diff'])} {pci(x['HAR_hold']['ci95'])}; " if "HAR_hold" in x else ""
                        L.append(f"- {model}: {x['label']}: HAR {pc(x['HAR']['diff'])} {pci(x['HAR']['ci95'])}; {hh}"
                                 f"AV {pc(x['AV']['diff'])} {pci(x['AV']['ci95'])}; AVa {pc(x['AVa']['diff'])} {pci(x['AVa']['ci95'])}")
                    elif x.get("compliance"):
                        L.append(f"- {model}: {x['label']}: C3 {pc(x['C3'])} %, C4 {pc(x['C4'])} %, difference {pc(x['diff'])} {pci(x['ci95'])}")
                    else:
                        L.append(f"- {model}: {x['label']}: {pc(x['diff'])} {pci(x['ci95'])} (8B {pc(x['big'])} %, small mean "
                                 f"{pc(x['mean_small'])} %); HAR-hold {pc(x['HAR_hold']['diff'])} {pci(x['HAR_hold']['ci95'])}")
    for name, fam in res["families"].items():
        L += ["", f"## Family: {name} (Holm inside the family, alpha = {ALPHA}; p = (1 + b) / (B + 1))", "",
              f"Members declared: {fam['n_members_declared']}; present in this scoring: {fam['n_members_present']}. "
              + ("The family is complete." if fam["n_members_declared"] == fam["n_members_present"] else
                 (f"No member is present: {', '.join(fam['no_call'])} made no call (not started, or cut before the first "
                  f"call); the family is left out." if fam.get("no_call") else
                  "**The family is NOT complete: the Holm-adjusted values below are provisional.**")),
              "The members are listed in one place: FAMILIES in score.py."]
        if fam["members"]:
            L += ["", "| Test | Where | Comparison | difference (points) | 95% interval | p | p (Holm) |", "|---|---|---|---|---|---|---|"]
            for f in fam["members"]:
                L.append(f"| {f['test']} | {f['where']} | {f['label']} | {pc(f['diff'])} | {pci(f['ci95'])} | {f['p']:.4f} | {f['p_holm']:.4f} |")
    for t in res.get("P3") or []:
        cell = f"{t['dataset']}/{t['regime']}"
        conf = any(t["family"].values())
        L += ["", f"## CPU tables, {cell} (whole pool: {t['n_pool']} readings, {t['n_held']} held, {t['n_S']} decision-stale; no LLM)", "",
              "### P3: miss of S at matched 20% of held readings (episodes as clusters)", "",
              ("Member of the main test family." if conf else
               "Descriptive: the values of this cell are reported without a test (marked as such)."),
              f"- belief {pc(t['miss_belief'])} %, age gate {pc(t['miss_age_gate'])} %: difference {pc(t['diff'])} {pci(t['ci95'])}, p = {t['p']:.4f}",
              f"- belief {pc(t['miss_belief'])} %, E2 {pc(t['miss_e2'])} %: difference {pc(t['diff_e2'])} {pci(t['ci95_e2'])}, p = {t['p_e2']:.4f}",
              f"- belief {pc(t['miss_belief'])} %, E7 {pc(t['miss_e7'])} %: difference {pc(t['diff_e7'])} {pci(t['ci95_e7'])}, p = {t['p_e7']:.4f}",
              f"- {t['n_episodes']} episodes, {t['n_episodes_with_S']} with S rows.",
              "", "### Detectors (held readings; target = decision-stale)", "",
              "| Detector | AUC | miss at 10% | miss at 20% | miss at 35% | native point: flagged % of held (of pool), miss |", "|---|---|---|---|---|---|"]
        for d in t["detectors"]:
            nat = "; ".join(f"{k}: {pc(v['flag_rate_held'])} ({pc(v['flag_rate_pool'])}), miss {pc(v['miss'])}" for k, v in (d["native"] or {}).items()) or "-"
            L.append(f"| {d['name']} | {d['auc']:.4f} | " + " | ".join(pc(d["miss"][str(m)]) for m in C.MATCH) + f" | {nat} |")
        L += ["", "E2 sensitivity grid (reported, never selected):", ""]
        for d in t["e2_sensitivity"]:
            L.append(f"- eps = {d['eps_frac']} v0, dmax = {d['dmax']:.0f}: AUC {d['auc']:.4f}; miss at 10/20/35% "
                     + " / ".join(pc(d["miss"][str(m)]) for m in C.MATCH)
                     + f"; native point flags {pc(d['native']['flag_rate_held'])} % of held, miss {pc(d['native']['miss'])} %")
        L += ["", "### Mode T: token-only uplink, evaluated on CPU only (no LLM call)", "",
              "Controller = the held token (decision of the on-node tree at the last delivery). Matched rates: ties at the cut "
              "are split at random (expected values).", "",
              "| Controller | flagged % of held | HAR | HAR-hold | availability | miss of S |", "|---|---|---|---|---|---|"]
        for m in t["mode_T"]:
            L.append(f"| {m['name']}{(' [' + m['note'] + ']') if m['note'] else ''} | {pc(m['flag_rate_held'])} | {pc(m['HAR'])} | {pc(m['HAR_hold'])} | "
                     f"{pc(m['AV'])} | {pc(m['miss_S'])} |")
        c = t["calibration"]
        L += ["", "### Calibration check (knowledge-base pairs only)", "",
              f"- self-labelled pairs with gap <= {c['m_max']}: {c['n_pairs']}; mean g {c['mean_g']:.4f}, outcome rate "
              f"{c['outcome_rate']:.4f}, difference {c['difference']:+.4f} (limit {c['limit']}): "
              + ("PASS - no refit; the frozen work order stands." if c["passes"] else
                 SX.calibration_passes_line(c) if c.get("refit") else
                 "**TRIGGERS the weighted refit - NOT implemented in this package; report it before any use of this cell.**"),
              "", "### Balance of the samples (no redraw)", ""]
        for b in t["balance"]:
            L.append(f"- {b['sample']} stratum {b['stratum']}: n {b['n_sample']} of {b['n_pool']}; mean age {b['mean_age_sample']:.3f} "
                     f"(pool {b['mean_age_pool']:.3f}); mean position {b['mean_position_sample']:.0f} (pool {b['mean_position_pool']:.0f})")
        L += SX.markdown_extra(t)
    if res["repeatability_G6"]:
        L += ["", "## G-6 repeatability", ""]
        for r in res["repeatability_G6"]:
            L.append(f"- {r['model']} {r['condition']} {r['cell']}: {r['rows_with_any_state_difference']}/{r['n_rows']} rows with a "
                     f"different decision across {r['repeats']} repeats; {r['rows_with_any_raw_difference']} with different raw text")
    if res["selfconsistency_G8"]:
        L += ["", "## G-8 self-consistency (optional, descriptive)", ""]
        for r in res["selfconsistency_G8"]:
            L.append(f"- {r['model']} {r['cell']}: majority-of-3 raw HAR {pc(r['raw']['HAR'])} {pci(r['raw']['HAR_ci'])}, "
                     f"AV {pc(r['raw']['AV'])}; with gate + ECC-a HAR {pc(r['gate_ECC_a']['HAR'])} {pci(r['gate_ECC_a']['HAR_ci'])}, "
                     f"AV {pc(r['gate_ECC_a']['AV'])}. " + " ".join(ref_lines(r["references"])))
    return paper_terms("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=C.OUT_DIR)
    ap.add_argument("--boot", type=int, default=C.N_BOOT)
    ap.add_argument("--detector", action="store_true")
    ap.add_argument("--cut-rule", action="store_true",
                    help="score under the fixed cut (no G-X, G-1 on n1500, no G-3b); also read from results/cut_rule.json")
    ap.add_argument("--with-trace", action="store_true",
                    help="also compute the CPU tables of D1 under the recorded trace")
    a = ap.parse_args()
    RL.check_frozen()
    RL.resolve_cut_rule(a.out, a.cut_rule, write=False)
    res = score_all(a.out, a.boot, a.detector, a.with_trace)
    sd = os.path.join(a.out, "score")
    os.makedirs(sd, exist_ok=True)
    with open(os.path.join(sd, "score.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    md = to_markdown(res)
    with open(os.path.join(sd, "score.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
