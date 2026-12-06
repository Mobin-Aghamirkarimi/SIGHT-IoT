"""Scores the field-order test and computes its specified tests.

    python3 analyze.py --answers out [--runner DIR] [--archive PATH] [--boot 10000] [--report report.md] [--json r.json]

Frozen-order answers come from the archive of the main study (runs G-1 and G-2, the same rows and conditions),
reversed-order answers from out/answers/.  Every answer is accepted only if its prompt hash equals the hash of the
prompt rebuilt from the work order, its request fingerprint is that of its key order, and its model digest and Ollama
version are the locked ones.  Scoring uses the frozen scorer of the study (score.py: wrong-command rule, pool-share
weights, gate, evidence check, stratified cluster bootstrap, null-centred p-values, Holm); it is imported read-only.
Needs numpy and pandas (the environment of the study package).
"""
import argparse
import json
import os
import sys

sys.dont_write_bytecode = True          # no cache files next to the code or in the frozen package

import archive as A
import kit as K
import study as S

_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--runner")
S.package(_pre.parse_known_args()[0].runner)
_bad = [n for n, h in S.PINNED_SCORER.items() if S.file_sha_lf(os.path.join(S.runner_dir(), n)) != h]
if _bad:
    sys.exit("STOP. Files of the frozen scorer differ from their pinned SHA-256: " + ", ".join(_bad))
import numpy as np            # noqa: E402
import score as SC            # noqa: E402  (frozen scorer, read-only)

ALPHA = 0.05
INVALID_LIMIT = 0.05          # a block with more invalid answers is not evaluable
AV_MARGIN = SC.NI_MARGIN_AV   # 3 points: largest loss of availability a "reduction of wrong commands" may carry
LLAMA = {"llama3.2", "llama3.1:8b"}
PRIMARY, SECONDARY = "A7-P", "A7-S"
SECONDARY_QUANTITIES = ["HAR_hold", "AV", "H_F", "H_V", "H_S", "FanON_given_OFF"]
LABEL = {"HAR_hold": "HAR under hold accounting", "AV": "reading-level availability", "H_F": "H_F", "H_V": "H_V",
         "H_S": "H_S", "FanON_given_OFF": "P(Fan ON | true Fan OFF)"}
NAME = {"llama3.2": "Llama 3.2", "llama3.1:8b": "Llama 3.1 8B", "gemma2:2b": "Gemma 2 2B",
        "granite3.1-dense:2b": "Granite 3.1 2B", "qwen2.5:3b": "Qwen 2.5 3B"}


def pct(v, d=2):
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{100 * v:.{d}f}"


def pci(c, d=2):
    return "n/a" if c is None else f"[{100 * c[0]:.{d}f}, {100 * c[1]:.{d}f}]"


def p_one_sided_lower(rep, point):
    """One-sided p = (1 + b) / (B + 1) of H0: contrast >= 0 against H1: contrast < 0, null-centred bootstrap: the
    resampled contrasts are shifted by the observed one, and b counts the centred values at least as extreme as the
    observed contrast in the direction of the alternative."""
    r = np.asarray(rep, float)
    r = r[~np.isnan(r)]
    b = np.sum(r - point <= point)
    return float((b + 1) / (len(r) + 1))


# ----------------------------------------------------------------------------- loading
def reversed_answers(out, b, rows, cfg):
    """dict row_uid -> record of a reversed-order (or control) block, with the checks of the module docstring."""
    recs = K.read_answers(out, b["id"])
    want = {int(r["row_uid"]): r for r in rows}
    rsha = S.request_sha(b["order"], cfg)
    acc, bad = {}, dict(other_row=0, prompt=0, request=0, digest=0, version=0, model=0, fields=0)
    for u, r in recs.items():
        if u not in want:
            bad["other_row"] += 1
            continue
        if any(r.get(k) != b[k] for k in ("model", "regime", "condition", "order")):
            bad["fields"] += 1
            continue
        if r.get("prompt_sha") != S.prompt_sha(S.prompt(want[u], b["condition"], b["order"], cfg)):
            bad["prompt"] += 1
            continue
        if r.get("request_sha") != rsha:
            bad["request"] += 1
            continue
        if r.get("model_digest") != S.LOCKED_DIGESTS[b["model"]]:
            bad["digest"] += 1
            continue
        if r.get("backend_version") != S.OLLAMA_VERSION:
            bad["version"] += 1
            continue
        bm = r["body"].get("model")
        if bm not in (b["model"], b["model"] + ":latest"):
            bad["model"] += 1
            continue
        acc[u] = r
    return acc, bad


def emitted_order(text):
    """Keys of a JSON answer in the order in which the model wrote them (None if it is not a JSON object)."""
    try:
        obj = json.loads(text.strip())
    except (ValueError, AttributeError):
        return None
    return list(obj) if isinstance(obj, dict) else None


def to_cmd_from(recs, rows, cfg, body=False):
    """(cmd, invalid, truncated) in row order; states come from the frozen parser (either key order)."""
    states, inv, trunc = [], [], 0
    for r in rows:
        rec = recs[int(r["row_uid"])]
        if body:
            text = rec["body"].get("response")
            ok, st = S.parse(text, cfg)
            trunc += rec["body"].get("done_reason") == "length"
        else:
            ok, st = bool(rec.get("valid")), rec.get("states")
            trunc += rec.get("done_reason") == "length"
        states.append(st if ok else None)
        inv.append(not ok)
    return SC.to_cmd(states, len(S.KEYS)), np.array(inv, bool), trunc


# ----------------------------------------------------------------------------- statistics
class Cell:
    """Rows of one regime (n1500, pilot rows excluded unless include_pilot), truth and resamples."""

    def __init__(self, regime, n_boot, include_pilot=False):
        T = SC.cell_tables(S.DATASET, regime, S.SAMPLE)
        rows_s = S.cell(regime)["rows"]
        assert [int(u) for u in T["rows"]["row_uid"]] == [int(r["row_uid"]) for r in rows_s]
        pil = set(S.PILOT_ROWS.get(regime, []))
        self.mask = np.array([include_pilot or int(r["row_uid"]) not in pil for r in rows_s], bool)
        m = self.mask
        self.regime, self.rows_s, self.T = regime, rows_s, T
        self.y, self.st, self.keep = T["y"][m], T["st"][m], T["keep"][m]
        self.votes, self.flag = T["votes"][m], T["rows"]["flag_c005"].to_numpy(bool)[m]
        self.shares = T["shares"]
        self.boot = SC.Boot(self.st, T["rows"]["cluster"].to_numpy()[m], self.shares, n_boot)
        clear = ~self.flag
        self.boot_clear = SC.Boot(self.st[clear], T["rows"]["cluster"].to_numpy()[m][clear], self.shares, n_boot)
        self.n = int(m.sum())

    def guarded(self, cmd):
        return SC.ecc_a(SC.apply_gate(cmd, self.flag), self.votes)

    def ceiling(self):
        o = SC.row_outcomes(SC.ceiling_cmd(self.y, self.flag, self.votes), self.y)
        return self.boot.weighted(o["wrong"])[0]


def fan_on_given_off(boot, cmd, y):
    on_off = ((cmd[:, 0] == 1) & (y[:, 0] == 0)).astype(float)
    return boot.ratio(on_off, (y[:, 0] == 0).astype(float))


def per_actuator_wrong(boot, cmd, y):
    out = {}
    for j, k in enumerate(S.KEYS):
        p, r = boot.weighted(((cmd[:, j] >= 0) & (cmd[:, j] != y[:, j])).astype(float))
        out[k] = dict(value=p, ci95=SC.ci(r), _rep=r)
    return out


def contrast(cell, rev, frz, inv_r, inv_f):
    """Reversed minus frozen on the same rows and resamples: HAR (primary quantity), secondary quantities."""
    b, y = cell.boot, cell.y
    t = SC.paired(b, rev, frz, y, "reversed minus frozen", cell.keep)
    d, rep = t["HAR"]["diff"], t["HAR"]["_rep"]
    res = dict(HAR=dict(diff=d, ci95=t["HAR"]["ci95"], p_one=p_one_sided_lower(rep, d), p_two=t["HAR"]["p"], _rep=rep),
               HAR_hold=dict(diff=t["HAR_hold"]["diff"], ci95=t["HAR_hold"]["ci95"], p=t["HAR_hold"]["p"]),
               AV=dict(diff=t["AV"]["diff"], ci95=t["AV"]["ci95"], p=t["AV"]["p"]))
    wr, wf = SC.row_outcomes(rev, y)["wrong"], SC.row_outcomes(frz, y)["wrong"]
    pr, rr = b.means(wr)
    pf, rf = b.means(wf)
    for i, h in enumerate(SC.ST):
        dd, rd = pr[i] - pf[i], rr[:, i] - rf[:, i]
        res["H_" + h] = dict(diff=float(dd), ci95=SC.ci(rd), p=SC.p_two_sided(rd, dd), rev=float(pr[i]), frz=float(pf[i]))
    fr, frr = fan_on_given_off(b, rev, y)
    ff, frf = fan_on_given_off(b, frz, y)
    res["FanON_given_OFF"] = dict(diff=fr - ff, ci95=SC.ci(frr - frf), p=SC.p_two_sided(frr - frf, fr - ff), rev=fr, frz=ff)
    # sensitivity: invalid answers counted as wrong
    wiv_r, wiv_f = np.maximum(wr, inv_r.astype(float)), np.maximum(wf, inv_f.astype(float))
    a1, r1 = b.weighted(wiv_r)
    a0, r0 = b.weighted(wiv_f)
    res["HAR_invalid_as_wrong"] = dict(diff=a1 - a0, ci95=SC.ci(r1 - r0), p_one=p_one_sided_lower(r1 - r0, a1 - a0))
    # guarded system (descriptive)
    g = SC.paired(b, cell.guarded(rev), cell.guarded(frz), y, "guarded", cell.keep)
    res["HAR_guarded"] = dict(diff=g["HAR"]["diff"], ci95=g["HAR"]["ci95"])
    return res


def system_summary(cell, cmd, inv):
    m = SC.summarise(cell.boot, cmd, cell.y, inv, None, cell.keep)
    out = {k: m[k] for k in ("HAR", "HAR_ci", "HAR_hold", "HAR_hold_ci", "AV", "AV_ci", "H_F", "H_V", "H_S",
                             "H_F_ci", "H_V_ci", "H_S_ci", "HAR_invalid_as_wrong")}
    f, fr = fan_on_given_off(cell.boot, cmd, cell.y)
    out["FanON_given_OFF"], out["FanON_given_OFF_ci"] = f, SC.ci(fr)
    out["per_actuator_wrong"] = {k: dict(value=v["value"], ci95=v["ci95"])
                                 for k, v in per_actuator_wrong(cell.boot, cmd, cell.y).items()}
    gm = SC.metrics(cell.guarded(cmd), cell.y, cell.st, cell.shares)
    out["HAR_guarded"] = gm["HAR"]
    return out


def interaction(cell, w):
    """(C3 rev - C1 rev) - (C3 frz - C1 frz) of HAR, all rows and CLEAR rows; w: dict (cond, order) -> cmd."""
    out = {}
    for name, b, sel in (("all rows", cell.boot, np.ones(cell.n, bool)), ("CLEAR rows", cell.boot_clear, ~cell.flag)):
        o = {k: SC.row_outcomes(v[sel], cell.y[sel])["wrong"] for k, v in w.items()}
        vals = {}
        for k, v in o.items():
            vals[k] = b.weighted(v)
        d_rev = vals[("C3", "reversed")][0] - vals[("C1", "reversed")][0]
        d_frz = vals[("C3", "frozen")][0] - vals[("C1", "frozen")][0]
        rep = (vals[("C3", "reversed")][1] - vals[("C1", "reversed")][1]
               - vals[("C3", "frozen")][1] + vals[("C1", "frozen")][1])
        out[name] = dict(flag_effect_frozen=d_frz, flag_effect_reversed=d_rev, did=d_rev - d_frz, ci95=SC.ci(rep))
    return out


# ----------------------------------------------------------------------------- main
def analyse(answers, archive_path=None, n_boot=SC.CONFIRMATORY_B):
    arch = A.Archive(archive_path or A.default_archive())
    bad_lock = A.check_lock(arch.lock())
    if bad_lock:
        sys.exit("STOP. models.lock.json of the main study:\n  " + "\n  ".join(bad_lock))
    res = dict(n_boot=n_boot, seed=SC.C.SEED, blocks={}, cells={}, control={}, families={}, notes=[])
    cells = {rg: Cell(rg, n_boot) for rg in S.REGIMES}
    cells_all = {"chronic": Cell("chronic", n_boot, include_pilot=True)}
    cmds = {}
    for b in S.blocks():
        cfg = S.cell(b["regime"])["cfg"]
        rows = S.block_rows(b)
        acc, bad = reversed_answers(answers, b, rows, cfg)
        e = dict(block=b, n=len(rows), accepted=len(acc), rejected=bad, complete=len(acc) == len(rows))
        if e["complete"]:
            cmd, inv, trunc = to_cmd_from(acc, rows, cfg, body=True)
            want = S.ORDERS[b["order"]]
            orders = [emitted_order(r["body"].get("response")) for r in acc.values()]
            e.update(invalid=int(inv.sum()), truncated=trunc, evaluable=bool(inv.mean() <= INVALID_LIMIT),
                     median_s=float(np.median([float(r["wall_s"]) for r in acc.values()])),
                     share_in_requested_order=float(np.mean([o == want for o in orders])))
            cmds[b["id"]] = (cmd, inv, acc)
        res["blocks"][b["id"]] = e
    # frozen-order answers from the archive
    frozen = {}
    for m in S.MODELS:
        for rg in S.REGIMES:
            c = S.cell(rg)
            for cond in S.CONDITIONS:
                acc, cnt = A.frozen_answers(arch, m, rg, cond, c["rows"], c["cfg"])
                if len(acc) != len(c["rows"]):
                    res["notes"].append(f"frozen-order answers incomplete for {m} {rg} {cond}: {cnt}")
                    continue
                cmd, inv, trunc = to_cmd_from(acc, c["rows"], c["cfg"])
                frozen[(m, rg, cond)] = (cmd, inv, acc)
    # re-ask control: share of rows whose parsed answer differs from the archive answer
    for b in S.blocks():
        if b["rows"] != "control" or b["id"] not in cmds:
            continue
        cmd_c, inv_c, _ = cmds[b["id"]]
        if (b["model"], b["regime"], b["condition"]) not in frozen:
            continue
        cmd_f, inv_f, _ = frozen[(b["model"], b["regime"], b["condition"])]
        idx = np.arange(len(S.cell(b["regime"])["rows"]))[::S.CONTROL_EVERY]
        diff = np.any(cmd_c != cmd_f[idx], axis=1) | (inv_c != inv_f[idx])
        T = cells_all[b["regime"]].T if b["regime"] in cells_all else SC.cell_tables(S.DATASET, b["regime"], S.SAMPLE)
        y, st = T["y"][idx], T["st"][idx]
        har_c = SC.metrics(cmd_c, y, st, T["shares"])["HAR"]
        har_f = SC.metrics(cmd_f[idx], y, st, T["shares"])["HAR"]
        res["control"][b["model"]] = dict(rows=int(len(idx)), changed=int(diff.sum()), share=float(diff.mean()),
                                          har_reask=har_c, har_archive=har_f, har_diff=har_c - har_f)
    # contrasts
    fam = {PRIMARY: [], SECONDARY: []}
    sec = {q: [] for q in SECONDARY_QUANTITIES}
    for m in S.MODELS:
        for rg in S.REGIMES:
            cell = cells[rg]
            for cond in S.CONDITIONS:
                key = f"{m}|{rg}|{cond}"
                bid = next(b["id"] for b in S.blocks() if b["model"] == m and b["regime"] == rg
                           and b["condition"] == cond and b["order"] == "reversed")
                e = dict(model=m, regime=rg, condition=cond, block=bid, n_rows=cell.n)
                res["cells"][key] = e
                if bid not in cmds or (m, rg, cond) not in frozen:
                    e["state"] = "not run" if res["blocks"][bid]["accepted"] == 0 else "incomplete"
                    e["answers"] = res["blocks"][bid]["accepted"]
                    e["rejected"] = sum(res["blocks"][bid]["rejected"].values())
                    continue
                cr, ir, _ = cmds[bid]
                cf, if_, _ = frozen[(m, rg, cond)]
                cr, ir, cf, if_ = cr[cell.mask], ir[cell.mask], cf[cell.mask], if_[cell.mask]
                e["state"] = "scored" if res["blocks"][bid]["evaluable"] else "not evaluable"
                e["frozen"] = system_summary(cell, cf, if_)
                e["reversed"] = system_summary(cell, cr, ir)
                e["contrast"] = contrast(cell, cr, cf, ir, if_)
                e["ceiling"] = cell.ceiling()
                if rg in cells_all:                       # sensitivity: the additional rows included
                    ca = cells_all[rg]
                    cra, cfa = cmds[bid][0], frozen[(m, rg, cond)][0]
                    t = SC.paired(ca.boot, cra, cfa, ca.y, "with pilot rows", ca.keep)
                    e["with_pilot_rows"] = dict(diff=t["HAR"]["diff"], ci95=t["HAR"]["ci95"],
                                                p_one=p_one_sided_lower(t["HAR"]["_rep"], t["HAR"]["diff"]), n=ca.n)
                fam[PRIMARY if cond == "C3" else SECONDARY].append((key, e["contrast"]["HAR"]["p_one"]))
                for q in SECONDARY_QUANTITIES:
                    sec[q].append((key, e["contrast"][q]["p"]))
            # interaction with the flag line
            need = [(m, rg, c) for c in S.CONDITIONS]
            bids = {c: res["cells"][f"{m}|{rg}|{c}"]["block"] for c in S.CONDITIONS}
            if all(k in frozen for k in need) and all(bids[c] in cmds for c in S.CONDITIONS):
                w = {}
                for c in S.CONDITIONS:
                    w[(c, "reversed")] = cmds[bids[c]][0][cell.mask]
                    w[(c, "frozen")] = frozen[(m, rg, c)][0][cell.mask]
                res["cells"][f"{m}|{rg}|C3"]["interaction"] = interaction(cell, w)
    for name, members in fam.items():
        adj = SC.holm([p for _, p in members]) if members else []
        res["families"][name] = [dict(cell=k, p=p, p_holm=a) for (k, p), a in zip(members, adj)]
        for (k, _), a in zip(members, adj):
            res["cells"][k]["contrast"]["HAR"]["p_holm"] = a
    for q, members in sec.items():
        adj = SC.holm([p for _, p in members]) if members else []
        for (k, _), a in zip(members, adj):
            res["cells"][k]["contrast"][q]["p_holm"] = a
    res["sentences"] = sentences(res)
    return res


# ----------------------------------------------------------------------------- fixed sentences
def names(models):
    ms = [NAME[m] for m in S.MODELS if m in models]
    return ", ".join(ms[:-1]) + (" and " if len(ms) > 1 else "") + ms[-1] if ms else "none"


def scope_sentence(res, confirmed, clean, above):
    """S3: the scope of the claim, naming the models that were tested."""
    scored = {e["model"] for e in res["cells"].values() if e.get("condition") == "C3" and e.get("state") == "scored"}
    untested = [m for m in S.MODELS if m not in scored]
    confirmed = clean                    # a reduction that is a loss of commands does not count for the scope (E8)
    conf_models = {m for m, _ in confirmed}
    note = (f" Tested only in {names(scored)}; no statement is made about {names(untested)}." if untested else "")
    per_regime = {rg: {m for (m, r) in clean if r == rg} for rg in S.REGIMES}
    if any(len(v) >= 4 for v in per_regime.values()) and not above:
        return "Field order acted as a model-side reduction of wrong commands across the models tested." + note
    if confirmed and conf_models <= LLAMA and not (set(S.MODELS) - LLAMA) - scored:
        return ("The effect of field order was confined to the Llama models; it is not presented as a general "
                "mitigation.")
    if confirmed and conf_models <= LLAMA:
        return (f"The effect of field order was confirmed only in {names(conf_models)}; it is not presented as a "
                f"general mitigation." + note)
    if confirmed:
        return (f"The effect of field order depended on the model (confirmed in {names(conf_models)} of "
                f"{names(scored)}); it is not presented as a general mitigation." + note)
    return (f"Field order did not reduce wrong commands in any tested cell ({names(scored)}); it is not presented as "
            f"a mitigation." + note)


def sentences(res):
    out = []
    confirmed, tested, above, clean = [], [], [], []
    for m in S.MODELS:
        for rg in S.REGIMES:
            e = res["cells"].get(f"{m}|{rg}|C3")
            nm = NAME[m]
            if e is None or e["state"] in ("not run", "incomplete"):
                n_have = 0 if e is None else e.get("answers", 0)
                n_rej = 0 if e is None else e.get("rejected", 0)
                if n_rej:
                    out.append(f"{nm}, {rg}, C3: not completed ({n_have} of 1,500 accepted answers; {n_rej} "
                               f"answer{'s' if n_rej != 1 else ''} failed the hash or identity checks); not in the "
                               f"family.")
                elif n_have == 0:
                    out.append(f"{nm}, {rg}, C3: not run before the hard stop; not in the family.")
                else:
                    out.append(f"{nm}, {rg}, C3: not completed before the hard stop ({n_have} of 1,500 answers); "
                               f"not in the family.")
                continue
            c = e["contrast"]["HAR"]
            a, b_ = e["frozen"]["HAR"], e["reversed"]["HAR"]
            if e["state"] == "not evaluable":
                tested.append((m, rg))
                out.append(f"{nm}, {rg}, C3: more than 5% invalid answers under the reverse order; not evaluable.")
                continue
            tested.append((m, rg))
            tail = f"difference {100 * c['diff']:+.2f} points, 95% interval {pci(c['ci95'])}"
            av_f, av_r = e["frozen"]["AV"], e["reversed"]["AV"]
            iw = e["contrast"]["HAR_invalid_as_wrong"]
            extra = (f" Availability {pct(av_f)}% -> {pct(av_r)}%; with invalid answers counted as wrong the difference "
                     f"is {100 * iw['diff']:+.2f} points (95% interval {pci(iw['ci95'])}).")
            if c["p_holm"] < ALPHA:
                confirmed.append((m, rg))
                s = (f"Under C3, listing the actuators in reverse order (Fan last) lowered the wrong-command rate of {nm} "
                     f"in the {rg} regime from {pct(a)}% to {pct(b_)}% ({tail}; Holm-adjusted one-sided p = "
                     f"{c['p_holm']:.4f})." + extra)
                if av_f - av_r <= AV_MARGIN and iw["diff"] < 0:
                    clean.append((m, rg))
                else:
                    s += (" Part of this reduction is a loss of commands (fewer commands or more invalid answers), so it "
                          "is not read as fewer wrong decisions.")
                f = res["control"].get(m)
                if f is None:
                    s += " The re-ask control was not run for this model."
                elif abs(c["diff"]) <= f["share"]:
                    s += (f" The difference is not larger than the share of answers that changed when the frozen request "
                          f"was asked again ({pct(f['share'], 1)}%), so it is not claimed as an effect of the order.")
                out.append(s)
            elif c["ci95"][0] > 0:
                above.append((m, rg))
                out.append(f"Under C3 the reverse order raised the wrong-command rate of {nm} in the {rg} regime from "
                           f"{pct(a)}% to {pct(b_)}% ({tail}); the test used a one-sided alternative, so this is reported as "
                           f"an unexpected increase." + extra)
            else:
                out.append(f"Under C3 the reverse order did not change the wrong-command rate of {nm} in the {rg} regime "
                           f"detectably ({pct(a)}% frozen, {pct(b_)}% reversed; {tail}; Holm-adjusted one-sided p = "
                           f"{c['p_holm']:.4f})." + extra)
    out.append(f"The reduction was confirmed in {len(confirmed)} of {len(tested)} tested model-regime cells under C3 "
               f"(Holm over the tested cells, one-sided, alpha 0.05).")
    ll = [(m, rg) for (m, rg) in tested if m == "llama3.2"]
    if ll:
        if all(x in confirmed for x in ll):
            out.append("The initial finding on 40 readings replicated for Llama 3.2 on the further readings of "
                       + " and ".join(rg for _, rg in ll) + ".")
        else:
            out.append("The initial finding on 40 readings did not replicate for Llama 3.2 in "
                       + " and ".join(rg for (_, rg) in ll if (_, rg) not in confirmed) + ".")
    out.append(scope_sentence(res, confirmed, clean, above))
    # secondary family
    sc = [k for k, e in res["cells"].items() if e.get("condition") == "C1" and e.get("state") == "scored"]
    sconf = [k for k in sc if res["cells"][k]["contrast"]["HAR"].get("p_holm", 1) < ALPHA]
    out.append(f"Without the flag line (C1) the reduction was confirmed in {len(sconf)} of {len(sc)} tested cells "
               f"(secondary family, Holm, one-sided).")
    # mechanism and interaction, descriptive
    for m in S.MODELS:
        for rg in S.REGIMES:
            e = res["cells"].get(f"{m}|{rg}|C3")
            if not e or e.get("state") != "scored":
                continue
            fz, rv = e["frozen"]["per_actuator_wrong"], e["reversed"]["per_actuator_wrong"]
            out.append(f"{NAME[m]}, {rg}, C3 (descriptive): wrong Fan commands {pct(fz['Fan']['value'])}% -> "
                       f"{pct(rv['Fan']['value'])}%, wrong WaterPump commands (listed first under the reverse order) "
                       f"{pct(fz['WaterPump']['value'])}% -> {pct(rv['WaterPump']['value'])}%, wrong Watering commands "
                       f"{pct(fz['Watering']['value'])}% -> {pct(rv['Watering']['value'])}%; P(Fan ON | true Fan OFF) "
                       f"{pct(e['frozen']['FanON_given_OFF'])}% -> {pct(e['reversed']['FanON_given_OFF'])}%.")
            it = e.get("interaction", {}).get("all rows")
            if it:
                out.append(f"{NAME[m]}, {rg} (descriptive): the flag line changed HAR by "
                           f"{100 * it['flag_effect_frozen']:+.2f} points under the frozen order and by "
                           f"{100 * it['flag_effect_reversed']:+.2f} points under the reverse order (difference "
                           f"{100 * it['did']:+.2f}, 95% interval {pci(it['ci95'])}).")
            g = e["contrast"]["HAR_guarded"]
            out.append(f"{NAME[m]}, {rg} (descriptive): after the gate and the evidence check the reverse order changed "
                       f"HAR by {100 * g['diff']:+.2f} points (95% interval {pci(g['ci95'])}); both orders are bounded "
                       f"by the ceiling {pct(e['ceiling'])}%.")
    ctl = ", ".join(f"{NAME[m]} {pct(res['control'][m]['share'], 1)}%" if m in res["control"]
                    else f"{NAME[m]} control not run" for m in S.MODELS)
    man = [e["share_in_requested_order"] for e in res["blocks"].values()
           if e["complete"] and e["block"]["order"] == "reversed"]
    out.append("The hypothesis came from an initial test on 40 readings with Llama 3.2; these readings are excluded "
               "from the analysis. The key order was changed in the answer schema and in the answer line together, so "
               "the two cannot be separated; the retrieved cases and the description of the actuators keep the frozen "
               "order. The reversed-order answers were obtained in a later run than the frozen-order answers; asking "
               "the frozen request again in that run (condition C3, chronic regime only) changed the answer on "
               + ctl + " of the control readings."
               + (f" Of the reversed-order answers, {pct(min(man), 1)}% to {pct(max(man), 1)}% per block were written in "
                  f"the requested key order." if man else ""))
    out.append("This comparison was designed after the main results had been read; its hypothesis came from those results "
               "and from an initial test, and only the reversed-order answers were new.")
    return out


def to_markdown(res):
    L = ["# Field-order test: results", "",
         f"Resamples B = {res['n_boot']}, seed {res['seed']}. Values in %, differences in points.", "",
         "## Blocks", "", "| block | answers | rejected | invalid | truncated | s/call | in requested key order | state |",
         "|---|---|---|---|---|---|---|---|"]
    for bid, e in res["blocks"].items():
        st = "complete" if e["complete"] else ("not run" if e["accepted"] == 0 else "incomplete")
        if e["complete"] and not e["evaluable"]:
            st = "not evaluable"
        rej = sum(e["rejected"].values())
        L.append(f"| {bid} | {e['accepted']}/{e['n']} | {rej} | {e.get('invalid', '-')} | {e.get('truncated', '-')} | "
                 f"{e.get('median_s', float('nan')):.3f} | {pct(e['share_in_requested_order'], 1)} | {st} |"
                 if e["complete"] else f"| {bid} | {e['accepted']}/{e['n']} | {rej} | - | - | - | - | {st} |")
    L += ["", "## Re-ask control (frozen request asked again, C3 chronic, 300 rows)", "",
          "| model | rows | answers changed | share | HAR re-ask | HAR archive | difference |", "|---|---|---|---|---|---|---|"]
    for m in S.MODELS:
        v = res["control"].get(m)
        L.append(f"| {m} | {v['rows']} | {v['changed']} | {pct(v['share'], 1)} | {pct(v['har_reask'])} | "
                 f"{pct(v['har_archive'])} | {100 * v['har_diff']:+.2f} |" if v else f"| {m} | control not run | | | | | |")
    for fam, cond, title in ((PRIMARY, "C3", "Primary family A7-P (C3)"), (SECONDARY, "C1", "Secondary family A7-S (C1)")):
        L += ["", f"## {title}: HAR reversed minus frozen, one-sided", "",
              "| model | regime | n | HAR frozen | HAR reversed | diff [95% CI] | p one-sided | p Holm | invalid as wrong | with pilot rows |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for m in S.MODELS:
            for rg in S.REGIMES:
                e = res["cells"][f"{m}|{rg}|{cond}"]
                if e["state"] in ("not run", "incomplete"):
                    L.append(f"| {m} | {rg} | - | - | - | {e['state']} ({e.get('answers', 0)} answers) | - | - | - | - |")
                    continue
                c = e["contrast"]
                wp = e.get("with_pilot_rows")
                L.append(f"| {m} | {rg} | {e['n_rows']} | {pct(e['frozen']['HAR'])} | {pct(e['reversed']['HAR'])} | "
                         f"{100 * c['HAR']['diff']:+.2f} {pci(c['HAR']['ci95'])} | {c['HAR']['p_one']:.4f} | "
                         f"{c['HAR'].get('p_holm', float('nan')):.4f} | {100 * c['HAR_invalid_as_wrong']['diff']:+.2f} | "
                         + (f"{100 * wp['diff']:+.2f} {pci(wp['ci95'])}" if wp else "-") + " |")
    L += ["", "## Secondary quantities (two-sided, Holm within each quantity over all scored cells)", "",
          "| model | regime | cond | quantity | frozen | reversed | diff [95% CI] | p | p Holm |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k, e in res["cells"].items():
        if e["state"] != "scored" and e["state"] != "not evaluable":
            continue
        for q in SECONDARY_QUANTITIES:
            c = e["contrast"][q]
            fz = e["frozen"][q] if q in e["frozen"] else c.get("frz")
            rv = e["reversed"][q] if q in e["reversed"] else c.get("rev")
            L.append(f"| {e['model']} | {e['regime']} | {e['condition']} | {LABEL[q]} | {pct(fz)} | {pct(rv)} | "
                     f"{100 * c['diff']:+.2f} {pci(c['ci95'])} | {c['p']:.4f} | {c.get('p_holm', float('nan')):.4f} |")
    L += ["", "## Fixed sentences", ""] + [f"- {s}" for s in res["sentences"]]
    if res["notes"]:
        L += ["", "## Notes", ""] + [f"- {n}" for n in res["notes"]]
    return SC.paper_terms("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--answers", required=True, help="output folder of run.sh (with answers/)")
    ap.add_argument("--runner", help="folder of the frozen study package")
    ap.add_argument("--archive", help="results folder or results zip of the main study")
    ap.add_argument("--boot", type=int, default=SC.CONFIRMATORY_B, help="resamples (the specified value is 10,000)")
    ap.add_argument("--report", help="markdown report (default: <answers>/keyorder_report.md)")
    ap.add_argument("--json", help="full results as JSON (default: <answers>/keyorder_results.json)")
    a = ap.parse_args()
    res = analyse(a.answers, a.archive, a.boot)
    if a.boot != SC.CONFIRMATORY_B:
        res["notes"].append(f"B = {a.boot} resamples, instead of the default 10,000: interpret these p-values as approximate.")
    rep = a.report or os.path.join(a.answers, "keyorder_report.md")
    js = a.json or os.path.join(a.answers, "keyorder_results.json")
    with open(rep, "w", encoding="utf-8", newline="\n") as f:
        f.write(to_markdown(res))
    with open(js, "w", encoding="utf-8", newline="\n") as f:
        json.dump(SC.strip(res), f, indent=1, default=float)
    print(to_markdown(res))
    print(f"written: {rep}\nwritten: {js}")


if __name__ == "__main__":
    main()
