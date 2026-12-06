"""links_shift.py - the detectors and controllers of the study under cyclically shifted real-link patterns.

For every link (the 21 links of ../real_links/links.json and T3, reported separately, never pooled) and alignment
j = 0..J-1 (J = 25, or 21 if the compute cut reduced them), the D1 cell is evaluated under
d^(j) = numpy.roll(d, j * floor(n_L / J)), i.e. d^(j)[t] = d[(t - s_j) mod n_L], through the real-link code path
tables.link_table(mask, n_boot=200, seed=20261117) (cell.link_cell, cell.calibration_rule, score.cpu_tables).  Only
point estimates are used; they do not depend on the bootstrap.  The 5-NN vote, the tree and REF-Hold (HAR, HAR-hold,
AV) are read from the same build.  j = 0 is compared with the per-link tables and with the D1 table under the real
trace; differences are reported.  Across the 21 further links: the number of links with d < 0 in at least
ceil(0.8 J) alignments and the median over links of the per-link median d (links_shift_across.csv).

This step needs the per-link detector tables and the D1 table under the real trace:
    python run_netstudy.py links-shift --links-tables <reallinks_detector.json> --trace-score <score.json>
If either file is missing, it refuses to run.
"""
import json
import math
import os

import numpy as np

import paths

N_BOOT = 200
COMPARATORS = ("age", "e2", "e7")
CONTROLLERS = ("vote_ungated", "vote_gated", "tree_ungated", "tree_gated", "refhold")
DETECTOR_TAGS = {"belief": "belief", "age": "age", "E2": "e2", "E7": "e7", "random": "random"}


def shifts(n, n_align):
    step = n // n_align
    return [j * step for j in range(n_align)]


def shifted(d, s):
    return np.roll(np.asarray(d, bool), s)


def point_values(t):
    """Point estimates of one link table (bootstrap intervals and p-values left out)."""
    cal = t["calibration"]
    row = dict(n_S=t["n_S"], n_held=t["n_held"], evaluable=int(t["n_S"] >= 1 and t["n_held"] - t["n_S"] >= 1),
               miss20_belief=t["miss_belief"], miss20_age=t["miss_age_gate"], miss20_e2=t["miss_e2"],
               miss20_e7=t["miss_e7"], refit=int(cal.get("refit") is not None), cal_diff=cal["difference"],
               cal_diff_after=cal.get("after", cal)["difference"])
    for x in t["detectors"]:
        tag = DETECTOR_TAGS.get(x["name"].split(" ")[0])
        if tag is None:
            continue
        row[f"auc_{tag}"] = x["auc"]
        for m, v in x["miss"].items():
            row[f"miss{int(round(100 * float(m)))}_{tag}"] = v
        for k, v in (x["native"] or {}).items():
            if not x["name"].startswith("robustness"):
                row[f"native_flag_{tag}"] = v["flag_rate_held"]
                row[f"native_miss_{tag}"] = v["miss"]
    for k in ("F", "V", "S", "n_held", "n_outage_episodes", "n_episodes_with_S"):
        if "strata" in t:
            row[f"strata_{k}"] = t["strata"][k]
    return row


def one(key, d, s):
    import evaluate
    import tables
    m = shifted(d, s)
    store = {}
    try:
        with evaluate.captured_build(store):
            t = tables.link_table(m, n_boot=N_BOOT, seed=paths.BOOT_SEED)
        row = point_values(t)
        df, _, _, X = store["result"]
        ctrl, _ = evaluate.controller_outcomes(df, X)
        row.update({k: v for k, v in ctrl.items() if k.split("_", 1)[1] in CONTROLLERS})
        row["error"] = ""
    except (MemoryError, OSError):               # errors of the machine, not outcomes of the mask
        raise
    except Exception as e:                       # reported, never hidden
        row = dict(error=f"{type(e).__name__}: {e}")
    row.update(key=key, shift=int(s))
    return row


def d_value(row, x):
    """d = miss20(belief) - miss20(X); nan where the alignment has no detector row (counts as d >= 0)."""
    if row.get("error") or not row.get("evaluable"):
        return math.nan
    return row["miss20_belief"] - row[f"miss20_{x}"]


def summarize_link(rows, n_align):
    """Per link: median and range of d over the alignments, number with d < 0, percentile of j = 0
    (100 x #{j : d_j <= d_0} / J, an alignment without a detector row counted as d = +inf), and the gated vote and
    tree (median and range over the alignments)."""
    rows = sorted(rows, key=lambda r: r["shift"])
    out = dict(n_alignments=len(rows), n_evaluable=int(sum(1 for r in rows if not math.isnan(d_value(r, "age")))))
    for x in COMPARATORS:
        d = np.array([d_value(r, x) for r in rows], float)
        di = np.where(np.isnan(d), np.inf, d)
        ok = d[~np.isnan(d)]
        out[f"wins_{x}"] = int((di < 0).sum())
        out[f"median_d_{x}"] = float(np.median(ok)) if len(ok) else math.nan
        out[f"min_d_{x}"] = float(ok.min()) if len(ok) else math.nan
        out[f"max_d_{x}"] = float(ok.max()) if len(ok) else math.nan
        out[f"percentile_j0_{x}"] = float(100 * (di <= di[0]).sum() / n_align)
    for c in ("vote_gated", "tree_gated"):
        for m in ("har", "harh", "av"):
            v = np.array([r.get(f"{m}_{c}", math.nan) for r in rows if not r.get("error")], float)
            out[f"median_{m}_{c}"] = float(np.median(v)) if len(v) else math.nan
            out[f"min_{m}_{c}"] = float(v.min()) if len(v) else math.nan
            out[f"max_{m}_{c}"] = float(v.max()) if len(v) else math.nan
    return out


def across_links(summ, n_align):
    """Across the 21 further links (T3 left out, never pooled): per comparator X, the number of links whose belief has
    d < 0 in at least ceil(0.8 J) alignments, and the median over links of the per-link median d (a link without any
    alignment with a detector row has no median d and is left out; their number is reported)."""
    need = math.ceil(0.8 * n_align)
    rows = [s for s in summ if not s["t3"]]
    out = []
    for x in COMPARATORS:
        md = np.array([s[f"median_d_{x}"] for s in rows], float)
        ok = md[~np.isnan(md)]
        out.append(dict(comparator=x, n_links=len(rows), n_links_with_median_d=int(len(ok)),
                        n_links_without_detector_rows=int(len(rows) - len(ok)), alignments=n_align, need=need,
                        n_links_wins_ge_need=int(sum(1 for s in rows if s[f"wins_{x}"] >= need)),
                        median_over_links_of_median_d=float(np.median(ok)) if len(ok) else math.nan))
    return out


def compare_j0(row, published):
    """Point values of j = 0 against a published table (strip()-ed score.cpu_tables output); returns the list of
    differing keys."""
    pub = point_values(published)
    return [k for k, v in pub.items() if k in row and not (row[k] == v or (row[k] != row[k] and v != v))]


def check_tables(links_tables, trace_score):
    missing = [p for p in (links_tables, trace_score) if not p or not os.path.exists(p)]
    if missing:
        raise SystemExit(f"links-shift needs --links-tables and --trace-score; missing: {missing}.")


def run(items, cut, links_tables, trace_score, workers=4):
    """items: [(info, delivery)] of links_channel.regenerate (21 links, then T3)."""
    import pilot
    import summarize
    check_tables(links_tables, trace_score)
    n_align = pilot.alignments(cut)
    tasks = []
    for info, d in items:
        for j, s in enumerate(shifts(len(d), n_align)):
            tasks.append((f"{info['key']}|{j}", (info["key"], d, s)))
    res = paths.run_tasks("links_shift", one, tasks, workers)
    rows = []
    for k, (info, d) in enumerate(items):
        for j in range(n_align):
            rows.append(dict(res[f"{info['key']}|{j}"], j=j, t3=int(info["t3"]), order=k))
    with open(links_tables, encoding="utf-8") as f:
        pub_links = {e["key"]: e for e in json.load(f)["per_link"]}
    with open(trace_score, encoding="utf-8") as f:
        pub_t3 = [x for x in json.load(f)["P3"] if x.get("regime") == "trace"]
    summ = []
    for k, (info, _) in enumerate(items):
        lr = [r for r in rows if r["key"] == info["key"]]
        s = dict(summarize_link(lr, n_align), key=info["key"], device=info["device"], t3=int(info["t3"]), order=k)
        r0 = [r for r in lr if r["j"] == 0][0]
        if info["t3"]:
            ref = pub_t3[0] if pub_t3 else None
        else:
            e = pub_links.get(info["key"])
            ref = e["table"] if e and e.get("built") else None
        diffs = None if ref is None or r0.get("error") else compare_j0(r0, ref)
        s["j0_compared"] = int(diffs is not None)
        s["j0_differences"] = "" if not diffs else ";".join(diffs)
        summ.append(s)
    os.makedirs(paths.OUT_LINKS, exist_ok=True)
    paths.write_csv(os.path.join(paths.OUT_LINKS, "links_shift.csv"), rows, sort_keys=["order", "j"])
    paths.write_csv(os.path.join(paths.OUT_LINKS, "links_shift_summary.csv"), summ, sort_keys=["order"])
    across = across_links(summ, n_align)
    paths.write_csv(os.path.join(paths.OUT_LINKS, "links_shift_across.csv"), across)
    paths.write_text(os.path.join(paths.OUT_LINKS, "readings_links.md"),
                     summarize.readings_links(summ, n_align, across))
    return rows, summ
