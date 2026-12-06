"""pilot.py - timing of fixed builds and the cut rule of the compute budget.

Eleven builds, all with seed 999000121 (outside every seed range of the study), are timed in one single-threaded
process; their outcomes are discarded and never written.  The total is projected as
  (sweep-type builds x mean sweep-type time) + (baseline-type builds x mean baseline-type time)
  + (number of shifted link tables x link-table time) + 0.65 h
and, if it exceeds 16 core-hours, cut in this order, re-projecting after each step, until it fits:
  (i) B-rep2 and B-chg2 dropped from the subset cells (kept on the anchors); (ii) subset cell O(0.30, 10), then
  O(0.60, 3) dropped; (iii) shifted link alignments 25 -> 21; (iv) family O column L_B = 3, then family O row
  loss 0.45 dropped.  The decision is written once to out/pilot.json, with the fingerprint of the code, inputs and
library versions (paths.fingerprint), and used by every later block; a pilot.json with another fingerprint is not
used: the builds are timed again and the previous projection is kept in the new file under "superseded".
"""
import json
import os
import platform
import time

import paths

CAP_CORE_HOURS = 16.0
FIXED_HOURS = 0.65
N_LINKS = 22
SWEEP_TYPE = ["O(0.05, 100)", "O(0.80, 5)", "O(0.30, 10)", "O(0.95, 100)", "P(0.45, 20)", "M(0.30)", "M(0.90)",
              "A-chronic"]
BASELINE_TYPE = [("rep3", "M(0.60)"), ("rep3", "O(0.20, 50)")]
CUT_STEPS = ["i", "ii-a", "ii-b", "iii", "iv-a", "iv-b"]


def alignments(cut):
    return 21 if "iii" in cut.get("steps", []) else 25


def counts(cut):
    """Builds per block type under a cut."""
    import baselines
    import sweep
    n_sweep = len(sweep.tasks(cut))
    n_base = len(baselines.base_tasks()) + len(baselines.remedy_tasks(cut))
    return dict(sweep_type=n_sweep, baseline_type=n_base, link_tables=N_LINKS * alignments(cut))


def projection(times, cut):
    c = counts(cut)
    sec = (c["sweep_type"] * times["sweep_type_mean_s"] + c["baseline_type"] * times["baseline_type_mean_s"]
           + c["link_tables"] * times["link_table_s"])
    return sec / 3600.0 + FIXED_HOURS, c


def decide(times):
    """Cut steps applied, in order, until the projection fits under the cap."""
    cut = dict(steps=[])
    hist = []
    proj, c = projection(times, cut)
    hist.append(dict(steps=[], core_hours=proj, builds=c))
    for step in CUT_STEPS:
        if proj <= CAP_CORE_HOURS:
            break
        cut["steps"].append(step)
        proj, c = projection(times, cut)
        hist.append(dict(steps=list(cut["steps"]), core_hours=proj, builds=c))
    return dict(cut, projection_core_hours=proj, fits_cap=bool(proj <= CAP_CORE_HOURS), history=hist)


def time_builds():
    """Wall time of every fixed build (outcomes discarded)."""
    import numpy as np
    import channel
    import evaluate
    import tables
    import datasets
    sw, bl = [], []
    for cid in SWEEP_TYPE:
        t = time.perf_counter()
        evaluate.evaluate(channel.simulate(paths.CELLS[cid], paths.PILOT_SEED))
        sw.append(dict(cell=cid, seconds=time.perf_counter() - t))
    for name, cid in BASELINE_TYPE:
        c = paths.CELLS[cid]
        t = time.perf_counter()
        m = channel.baseline_mask(name, c, paths.PILOT_SEED)
        evaluate.evaluate(m["delivered"])
        bl.append(dict(cell=cid, baseline=name, seconds=time.perf_counter() - t))
    _, d = datasets.load("greenhouse", "burst")
    t = time.perf_counter()
    tables.link_table(np.asarray(d, bool), n_boot=200, seed=paths.BOOT_SEED)
    lt = time.perf_counter() - t
    return dict(sweep_type=sw, baseline_type=bl, link_table_s=lt,
                sweep_type_mean_s=sum(x["seconds"] for x in sw) / len(sw),
                baseline_type_mean_s=sum(x["seconds"] for x in bl) / len(bl))


def load_any():
    fp = os.path.join(paths.OUT, "pilot.json")
    if not os.path.exists(fp):
        return None
    with open(fp, encoding="utf-8") as f:
        return json.load(f)


def load():
    """out/pilot.json if it was written with the current fingerprint, else None."""
    doc = load_any()
    if doc is None or doc.get("fingerprint") != paths.fingerprint():
        return None
    return doc


def run():
    """Times the builds and writes out/pilot.json, unless it exists with the current fingerprint (then it is kept,
    never re-timed)."""
    cur = load()
    if cur is not None:
        return cur
    old = load_any()
    times = time_builds()
    dec = decide(times)
    doc = dict(seed=paths.PILOT_SEED, cap_core_hours=CAP_CORE_HOURS, fixed_hours=FIXED_HOURS, timings=times,
               cut=dec["steps"], projection_core_hours=dec["projection_core_hours"], fits_cap=dec["fits_cap"],
               history=dec["history"], python=platform.python_version(), fingerprint=paths.fingerprint(),
               runner=paths.runner_note(), utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               note="build outcomes discarded, not written")
    if old is not None:
        doc["superseded"] = dict(fingerprint=old.get("fingerprint", "none"), utc=old.get("utc"), cut=old.get("cut"),
                                 projection_core_hours=old.get("projection_core_hours"))
    paths.write_text(os.path.join(paths.OUT, "pilot.json"), paths.dumps(doc))
    return doc


def cut_of(doc):
    return dict(steps=list(doc["cut"]))
