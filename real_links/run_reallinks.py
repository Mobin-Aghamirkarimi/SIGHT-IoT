"""run_reallinks.py - detector study on further real links (CPU only; no language model is called).

    python run_reallinks.py links --archive <LoED zip> --work <folder>    # link list and delivery files (links.py)
    python run_reallinks.py verify --work <folder>                        # every input against inputs_manifest.json
    python run_reallinks.py validate [--boot 10000]                       # code path check on the two simulated D1 cells
    python run_reallinks.py tables --work <folder> --out <folder>         # computes the tables of all links

tables computes, for every link of links.json, the detector table of the D1 cell under the link's delivery
pattern (tables.link_table, 10,000 cluster-bootstrap resamples, seed 20261117), the family over the qualifying links
and the fixed sentences (family.py), and writes them to <out>/reallinks_detector.json and <out>/reallinks_detector.txt.
It prints the SHA-256 of the two files, the number of links built and the qualification flags.  It refuses to run if an input differs from inputs_manifest.json or if an output file exists.

validate runs the same per-link code on the delivery patterns of the two simulated D1 regimes (burst, chronic), whose
detector tables are published (results/cpu_reference/detector_score.json), and compares every value.
"""
import argparse
import json
import os
import platform
import sys
import warnings

import common
import config as C

OUT_JSON, OUT_TXT = "reallinks_detector.json", "reallinks_detector.txt"
CODE_FILES = ["common.py", "cell.py", "links.py", "tables.py", "family.py", "run_reallinks.py", "run.sh"]


def code_hashes():
    return {n: common.sha256_file(os.path.join(common.HERE, n)) for n in CODE_FILES}


# ----------------------------------------------------------------------------- one link (worker)
def _one(args):
    key, fp, n_boot, seed = args
    warnings.simplefilter("ignore")
    import numpy as np
    import links
    import tables
    np.seterr(all="ignore")
    try:
        d = links.read_delivery(fp)
        t = tables.link_table(d, n_boot=n_boot, seed=seed)
        return key, t, None
    except Exception as e:                      # a link whose build does not complete is reported as such
        return key, None, f"{type(e).__name__}: {e}"


def compute_all(doc, work, n_boot=C.N_BOOT, seed=C.SEED, jobs=1):
    """Per-link tables, family and sentences.  Returns the result document (nothing is printed)."""
    import family
    import score as S
    import tables
    tasks = [(i["key"], os.path.join(work, "inputs", i["delivery_file"]), n_boot, seed) for i in doc["links"]]
    if jobs > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            res = list(ex.map(_one, tasks))
    else:
        res = [_one(t) for t in tasks]
    info = {i["key"]: i for i in doc["links"]}
    per_link, rows = [], []
    for key, t, err in res:
        i = info[key]
        built = t is not None
        qual = bool(built and t["qualifies"])
        entry = dict(key=key, gateway=i["gateway"], device=i["device"], n_slots_native=i["n_slots_native"],
                     n_slots_used=i["n_slots_used"], built=built, build_error=err, qualifies=qual,
                     marked=None if qual else ("build did not complete" if not built else
                                               f"fewer than {common.QUAL_MIN_S} S rows or {common.QUAL_MIN_EPISODES} "
                                               "outage episodes with an S row in the pool"),
                     table=S.strip(t) if built else None)
        if built:
            m = tables.miss20(t)
            entry["miss20"] = m
            entry["d20"] = {c: m["belief"] - m[c] for c, _ in common.COMPARATORS}
        per_link.append(entry)
        rows.append(dict(key=key, device=i["device"], built=built, qualifies=qual, d=entry.get("d20")))
    fam = family.test_family(rows)
    return dict(
        title="Detector tables on further real links (LoED), D1 cell under each link's delivery pattern",
        n_boot=n_boot, seed=seed, matched_flag_rate_of_held=common.MATCHED_RATE,
        links_json_sha256=common.sha256_file(os.path.join(common.HERE, "links.json")),
        inputs_manifest_sha256=common.sha256_file(os.path.join(common.HERE, "inputs_manifest.json")),
        code_sha256=code_hashes(),
        versions=dict(python=platform.python_version(), **_versions()),
        qualification=doc["qualification"], family_rule=family.__doc__.strip(),
        per_link=per_link, family=fam, sentences=family.sentences(fam),
        excluded=doc["excluded"])


def _versions():
    import numpy, pandas, scipy, sklearn
    return dict(numpy=numpy.__version__, pandas=pandas.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__)


# ----------------------------------------------------------------------------- text report
def pc(v, d=2):
    return "n/a" if v is None else f"{100 * v:.{d}f}"


def to_text(r):
    L = [f"# {r['title']}", "",
         f"{r['n_boot']} cluster-bootstrap resamples over outage episodes, seed {r['seed']}; miss of S at matched "
         f"10 / 20 / 35 % of held readings; differences at {int(100 * r['matched_flag_rate_of_held'])} %.",
         f"links.json {r['links_json_sha256']}; inputs_manifest.json {r['inputs_manifest_sha256']}.",
         f"Qualification: {r['qualification']}.", ""]
    for e in r["per_link"]:
        L.append(f"## {e['key']} (device {e['device']}; {e['n_slots_used']} of {e['n_slots_native']} slots)"
                 + ("" if e["qualifies"] else f"  [MARKED: {e['marked']}]"))
        if not e["built"]:
            L += [f"- build error: {e['build_error']}", ""]
            continue
        t = e["table"]
        ch, st, cal = t["channel"], t["strata"], t["calibration"]
        o = ch["outages"]
        L.append(f"- loss {ch['loss_pct']:.2f} %; outages {o['n_outages']} (mean length {o.get('mean_len', float('nan')):.2f}, "
                 f"median {o.get('median_len', float('nan')):.1f}, max {o.get('max_len', 'n/a')}); "
                 f"P(loss | loss) {o['p_loss_after_loss']:.1f} %, P(loss | delivered) {o['p_loss_after_ok']:.1f} %")
        L.append(f"- pool {st['n_pool']}: F / V / S = {st['F']} / {st['V']} / {st['S']}; held {st['n_held']}; outage episodes "
                 f"{st['n_outage_episodes']}, with an S row {st['n_episodes_with_S']}")
        rf = cal["refit"]
        L.append(f"- calibration check: mean g {cal['mean_g']:.4f}, outcome rate {cal['outcome_rate']:.4f}, difference "
                 f"{cal['difference']:+.4f} ({'passes, no refit' if rf is None else 'triggers'})"
                 + ("" if rf is None else f"; weighted refit (h, f) = ({rf['h']}, {rf['f']}), weighted self-AUC "
                    f"{rf['weighted_self_auc']:.4f}; difference after {cal['after']['difference']:+.4f}"))
        L.append("- detectors (AUC on held readings; miss of S at matched 10 / 20 / 35 %; native points):")
        for x in t["detectors"]:
            nat = "; ".join(f"{k}: flags {pc(v['flag_rate_held'], 1)} % of held, miss {pc(v['miss'], 1)} %"
                            for k, v in (x["native"] or {}).items())
            L.append(f"  - {x['name']}: AUC {x['auc']:.3f}; miss {' / '.join(pc(x['miss'][str(m)], 1) for m in C.MATCH)}"
                     + (f"; {nat}" if nat else ""))
        L.append(f"- at 20 %: belief {pc(t['miss_belief'])} %; minus age gate {pc(t['diff'])} [{pc(t['ci95'][0])}, "
                 f"{pc(t['ci95'][1])}]; minus E2 {pc(t['diff_e2'])} [{pc(t['ci95_e2'][0])}, {pc(t['ci95_e2'][1])}]; "
                 f"minus E7 {pc(t['diff_e7'])} [{pc(t['ci95_e7'][0])}, {pc(t['ci95_e7'][1])}] (points, 95 % cluster "
                 f"bootstrap; {t['n_episodes']} episodes, {t['n_resamples_without_S']} resamples without S)")
        L.append("")
    fam = r["family"]
    L += ["## Family R-L (Holm within, alpha 0.05)", "", r["family_rule"], ""]
    for label, f in (("main", fam["main"]), ("sensitivity: one link per device", fam["sensitivity_one_link_per_device"])):
        if not f["tested"]:
            L.append(f"- {label}: {f['note']} (N = {f['n_links']})")
            continue
        for m in f["members"]:
            L.append(f"- {label}, belief minus {m['comparator']} (N = {f['n_links']}): d < 0 on {m['n_negative']}, d > 0 on "
                     f"{m['n_positive']}, ties {m['n_ties']}; median {pc(m['median_d'], 1)}, range {pc(m['min_d'], 1)} to "
                     f"{pc(m['max_d'], 1)} points; sign test p = {m['p']:.4g}, Holm {m['p_holm']:.4g}; Wilcoxon p = "
                     + ("n/a" if m["wilcoxon_p"] is None else f"{m['wilcoxon_p']:.4g}") + " (no decision)")
    L += ["", f"- {fam['note']}", "", "## Fixed sentences", ""] + [f"- {s}" for s in r["sentences"]]
    L += ["", "The link of the D1 cell under the real trace is excluded here; its table is opened on its own and shown as "
          "a marked row, never pooled."]
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------- commands
def cmd_verify(a):
    import links
    doc, bad = links.verify_inputs(a.work)
    if bad:
        print("inputs differ from inputs_manifest.json:\n  " + "\n  ".join(bad))
        return 1
    print(f"inputs verified: {doc['n_links']} links, links.json {common.sha256_file(os.path.join(common.HERE, 'links.json'))}")
    return 0


def cmd_tables(a):
    import links
    doc, bad = links.verify_inputs(a.work)
    if bad:
        print("STOP. Inputs differ from inputs_manifest.json; nothing was computed:\n  " + "\n  ".join(bad))
        return 1
    out_json, out_txt = os.path.join(a.out, OUT_JSON), os.path.join(a.out, OUT_TXT)
    exist = [p for p in (out_json, out_txt) if os.path.exists(p)]
    if exist:
        print("STOP. The output exists and is never rewritten: " + ", ".join(exist))
        return 1
    warnings.simplefilter("ignore")
    r = compute_all(doc, a.work, n_boot=C.N_BOOT, seed=C.SEED, jobs=a.jobs)
    sj = common.write_text(out_json, common.dumps(r), exclusive=True)
    st = common.write_text(out_txt, to_text(r), exclusive=True)
    print("written:")
    print(f"{sj}  {out_json}")
    print(f"{st}  {out_txt}")
    print(f"links built: {sum(e['built'] for e in r['per_link'])} of {len(r['per_link'])}")
    print(f"qualifying links: {sum(e['qualifies'] for e in r['per_link'])}")
    for e in r["per_link"]:
        print(f"  {e['key']}: {'qualifies' if e['qualifies'] else ('build failed' if not e['built'] else 'does not qualify')}")
    return 0


VALIDATION_SKIP = {"dataset", "regime", "family", "balance", "rebuild_matches_shipped_work_order", "calibration"}


def compare(a, b, path="", out=None):
    """Recursive comparison; returns a list of (path, published, here) that differ (floats: exact)."""
    out = [] if out is None else out
    if isinstance(a, dict):
        for k in a:
            if path == "" and k in VALIDATION_SKIP:
                continue
            if k not in b:
                out.append((path + "/" + str(k), a[k], "missing"))
            else:
                compare(a[k], b[k], path + "/" + str(k), out)
    elif isinstance(a, list):
        if len(a) != len(b):
            out.append((path, f"{len(a)} items", f"{len(b)} items"))
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, f"{path}[{i}]", out)
    elif isinstance(a, float) and isinstance(b, float):
        if not (a == b or (a != a and b != b)):
            out.append((path, a, b))
    elif a != b:
        out.append((path, a, b))
    return out


def count_leaves(a):
    if isinstance(a, dict):
        return sum(count_leaves(v) for v in a.values())
    if isinstance(a, list):
        return sum(count_leaves(v) for v in a)
    return 1


def validate(n_boot=C.N_BOOT, regimes=("burst", "chronic")):
    """Per-link code on the delivery patterns of the simulated D1 regimes vs the published tables."""
    import datasets
    import score as S
    import tables
    fp = os.path.join(os.path.dirname(common.HERE), "results", "cpu_reference", "detector_score.json")
    with open(fp, encoding="utf-8") as f:
        pub = {x["regime"]: x for x in json.load(f)["P3"]}
    rep = {}
    for rg in regimes:
        series, d = datasets.load("greenhouse", rg)
        t = S.strip(tables.link_table(d, n_boot=n_boot))
        p = pub[rg]
        if n_boot != C.N_BOOT:          # bootstrap quantities depend on B; compare the point values only
            p = {k: v for k, v in p.items() if not (k.startswith("ci95") or k in ("p", "p_e2", "p_e7"))}
        diffs = compare(p, t)
        cal = {k: (p["calibration"][k], t["calibration"][k]) for k in p["calibration"]}
        cal_diff = [k for k, (x, y) in cal.items() if x != y]
        top = {k: v for k, v in p.items() if k not in VALIDATION_SKIP}
        rep[rg] = dict(n_values_compared=count_leaves(top) + len(cal), n_differ=len(diffs) + len(cal_diff),
                       differences=diffs[:20] + [("calibration/" + k, *cal[k]) for k in cal_diff],
                       refit=t["calibration"]["refit"] is not None)
    return rep


def cmd_validate(a):
    rep = validate(a.boot)
    ok = True
    for rg, x in rep.items():
        print(f"D1 {rg}: {x['n_values_compared']} published values compared, {x['n_differ']} differ"
              + ("" if not x["differences"] else f": {x['differences']}"))
        ok &= x["n_differ"] == 0
    print("validation:", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("links")
    p.add_argument("--archive", required=True)
    p.add_argument("--work", required=True)
    p = sub.add_parser("verify")
    p.add_argument("--work", required=True)
    p = sub.add_parser("validate")
    p.add_argument("--boot", type=int, default=C.N_BOOT)
    p = sub.add_parser("tables")
    p.add_argument("--work", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args(argv)
    if a.cmd == "links":
        import links
        links.build(a.archive, a.work)
        return 0
    return {"verify": cmd_verify, "validate": cmd_validate, "tables": cmd_tables}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
