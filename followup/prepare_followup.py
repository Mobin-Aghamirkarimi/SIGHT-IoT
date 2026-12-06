"""prepare_followup.py - CPU step.  Builds the work orders of the fresh loss realisations (runs F-R01 ... F-R20).

    python prepare_followup.py                 # every cell of SEEDS (an existing work order is kept as it is)
    python prepare_followup.py --check         # rebuild in memory and compare with the files in work/ (nothing written)
    python prepare_followup.py --print-pins    # print the SHA-256 of work/manifest.sha256.json for FOLLOWUP_PINNED
    python prepare_followup.py --release-manifest   # write MANIFEST.sha256 (every file of this folder, for the server)

Each cell (greenhouse, <regime>-r<seed>) is built by prepare.build, the code path of the frozen D1 work orders, with
the delivery indicator of realisations.simulate_delivery (parameters of data/d1_series/<regime>/
network_sim_params.json, the seed of the cell) as the regime plug-in: its own delivered-only knowledge base, trees,
variances, (h, f) selection, calibration and check, flags at c = 0.05, 5-NN votes, token, and samples drawn with
generators seeded by the cell name.  If the calibration check fails in a cell, its work order is not written.
Output (followup/work/ only): workorder_<cell>.csv and .meta.json, refprev_<cell>.csv, call_counts_followup.json,
manifest.sha256.json (SHA-256 of every file written).  No file of the frozen package is written.
Needs the raw series of the repository (data/d1_series/), numpy, pandas, scipy and scikit-learn.
"""
import argparse
import hashlib
import json
import os
import sys

import cells_followup as F
import config as C

import numpy as np


def csv_text(wo):
    return wo.to_csv(None, index=False, float_format="%.12g", lineterminator="\n")


def check_generator():
    """With the published seed the generator must reproduce the delivery pattern of each data file."""
    import datasets
    import realisations
    for rg in F.REAL_REGIMES:
        series, d_file = datasets.load("greenhouse", rg)
        d = realisations.simulate_delivery(series.n, *realisations.channel_params(rg), seed=realisations.PUBLISHED_SEED)
        if not np.array_equal(d, d_file):
            sys.exit(f"greenhouse/{rg}: the generator with seed {realisations.PUBLISHED_SEED} does not reproduce the "
                     f"published delivery pattern. Nothing was built.")


def build_cell(regime, seed, verbose=True):
    """(work-order CSV text, meta dict, REF-Prev CSV text) of one cell, computed in memory."""
    import estimator as est
    import prepare
    import realisations
    ds, rg = F.real_cell(regime, seed)
    with F.plugins():
        df, wo, meta, X = prepare.build(ds, rg, verbose=verbose, write=False, parts=True)
    chk = est.calibration_check(X["E"])
    if not chk["passes"]:
        raise SystemExit(f"{ds}/{rg}: the calibration check triggers (difference {chk['difference']:+.4f}); the work "
                         f"order is not written and the seed is reported as not run.")
    txt = csv_text(wo)
    assert hashlib.sha256(txt.encode("utf-8")).hexdigest() == meta["workorder_sha256"]
    pfile = os.path.join(C.REPO, "data", "d1_series", regime, "network_sim_params.json")
    meta["calibration_check"] = dict(before=chk, refit=None, after=chk, note="passes: no refit")
    meta["realisation"] = dict(seed=seed, regime=regime, generator="realisations.simulate_delivery",
                               channel=dict(zip(("p_enter", "p_exit", "loss_low", "loss_high"),
                                                realisations.channel_params(regime))),
                               # label of the parameter file as recorded in the shipped work orders
                               params_file=f"analysis/runs_repaired/{regime}/network_sim_params.json",
                               params_sha256=F.file_sha(pfile),
                               delivered_share=float(X["s"]["d"].mean()))
    # REF-Prev from the same derivation as prepare.build_refprev: true state at the last delivery before each slot
    s, kb_n = X["s"], X["s"]["kb_n"]
    idx = np.where(s["d"], np.arange(s["n"]), -1)
    last_before = np.r_[-1, np.maximum.accumulate(idx)[:-1]]
    assert np.all(last_before[kb_n:] >= 0)
    prev = s["y"][np.maximum(last_before, 0)]
    uid = wo["row_uid"].to_numpy(int)
    onoff = np.array(["OFF", "ON"])
    import pandas as pd
    t = pd.DataFrame({"row_uid": uid})
    for a, key in enumerate(X["series"].actuator_keys):
        t["prev_" + key] = onoff[prev[kb_n + uid, a]]
    return txt, meta, t.to_csv(None, index=False, lineterminator="\n")


def file_names(regime, seed):
    ds, rg = F.real_cell(regime, seed)
    return (os.path.basename(F.work_path(ds, rg)), os.path.basename(F.meta_path(ds, rg)),
            os.path.basename(F.refprev_path(ds, rg)))


def meta_text(meta):
    return json.dumps(meta, indent=1)


def write_text(fp, txt):
    with open(fp, "w", encoding="utf-8", newline="\n") as f:
        f.write(txt)


def call_counts():
    """Planned calls of every block (the groups NEW, SCALE1 and SCALE2 at their full size, before the selection)."""
    return [dict(run=r["run"], calls=int(r["calls"]), models=r["models"]) for r in F.plan_table()]


def build_all(force=False, verbose=True):
    os.makedirs(F.WORK_DIR, exist_ok=True)
    check_generator()
    shas, checks = {}, {}
    for seed in F.SEEDS:
        for rg in F.REAL_REGIMES:
            wn, mn, pn = file_names(rg, seed)
            if all(os.path.exists(os.path.join(F.WORK_DIR, n)) for n in (wn, mn, pn)) and not force:
                for n in (wn, mn, pn):                    # frozen: kept as they are, hashed for the manifest
                    shas[n] = F.file_sha(os.path.join(F.WORK_DIR, n))
                checks[f"{rg}-r{seed}"] = F.read_json(os.path.join(F.WORK_DIR, mn))["calibration_check"]["before"][
                    "difference"]
                continue
            txt, meta, ptxt = build_cell(rg, seed, verbose)
            for name, body in ((wn, txt), (mn, meta_text(meta)), (pn, ptxt)):
                write_text(os.path.join(F.WORK_DIR, name), body)
                shas[name] = hashlib.sha256(body.encode("utf-8")).hexdigest()
            checks[f"{rg}-r{seed}"] = meta["calibration_check"]["before"]["difference"]
    write_text(os.path.join(F.WORK_DIR, F.CALLS), json.dumps(call_counts(), indent=1))
    shas[F.CALLS] = F.file_sha(os.path.join(F.WORK_DIR, F.CALLS))
    write_text(os.path.join(F.WORK_DIR, F.MANIFEST), json.dumps(dict(sorted(shas.items())), indent=1))
    if verbose:
        print("calibration check (mean of g minus outcome rate, limit 0.03):")
        for k, v in checks.items():
            print(f"  {k:24s} {v:+.4f}")
        print_pins()
    return shas


def check_all(cells=None, verbose=False):
    """Rebuilds the work orders in memory and compares them with work/.  Returns the list of differences."""
    man = F.read_json(os.path.join(F.WORK_DIR, F.MANIFEST)) or {}
    bad = []
    for seed in F.SEEDS:
        for rg in F.REAL_REGIMES:
            if cells is not None and (rg, seed) not in cells:
                continue
            txt, meta, ptxt = build_cell(rg, seed, verbose)
            for name, body in zip(file_names(rg, seed), (txt, meta_text(meta), ptxt)):
                sha = hashlib.sha256(body.encode("utf-8")).hexdigest()
                if man.get(name) != sha:
                    bad.append(name)
    return bad


def print_pins():
    mp = os.path.join(F.WORK_DIR, F.MANIFEST)
    print(f'FOLLOWUP_PINNED = {{\n    "{F.MANIFEST}": "{F.file_sha(mp)}",\n}}')


def published_file(rel):
    """The files of this folder that travel with the package: the programs, the scripts, README.md, the tests and
    the work files."""
    top = "/" not in rel
    return ((top and (rel.endswith((".py", ".sh")) or rel == "README.md"))
            or (rel.startswith("tests/") and rel.endswith(".py"))
            or rel.startswith("work/"))


def release_manifest():
    """MANIFEST.sha256 in sha256sum format: every file of this folder that is copied to the server."""
    lines = []
    for root, dirs, files in os.walk(F.HERE):
        dirs[:] = sorted(d for d in dirs if d not in ("__pycache__", ".pytest_cache"))
        for f in sorted(files):
            rel = os.path.relpath(os.path.join(root, f), F.HERE).replace(os.sep, "/")
            if not published_file(rel):
                continue
            with open(os.path.join(root, f), "rb") as fh:
                lines.append(f"{hashlib.sha256(fh.read()).hexdigest()}  {rel}")
    write_text(os.path.join(F.HERE, "MANIFEST.sha256"), "\n".join(sorted(lines, key=lambda x: x[66:])) + "\n")
    print(f"{len(lines)} files listed in {os.path.join(F.HERE, 'MANIFEST.sha256')}")


def main():
    ap = argparse.ArgumentParser(description="Builds the work orders of the fresh loss realisations (CPU only).")
    ap.add_argument("--check", action="store_true", help="rebuild in memory and compare with work/; nothing is written")
    ap.add_argument("--print-pins", action="store_true")
    ap.add_argument("--release-manifest", action="store_true")
    ap.add_argument("--force", action="store_true", help="overwrite existing work orders")
    a = ap.parse_args()
    if a.print_pins:
        print_pins()
    elif a.release_manifest:
        release_manifest()
    elif a.check:
        bad = check_all(verbose=True)
        print("all work orders rebuild byte-identically" if not bad else "DIFFERENT: " + ", ".join(bad))
        sys.exit(1 if bad else 0)
    else:
        build_all(force=a.force)


if __name__ == "__main__":
    main()
