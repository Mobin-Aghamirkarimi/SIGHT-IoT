"""Per-realisation figures of dataset D1 (burst and chronic), cached in <out>/realisation_table.json.

Rows: the published realisation (seed 42, the data file) and the fresh realisations of both seed sets
(see common.py).  Each row holds, for the held readings of the evaluation pool, the AUC and the miss on
decision-stale readings with 20 % of held readings flagged for the belief, the age gate, the margin alone,
the age scaled by the local variance and E7, plus the share of decision-stale slots, the number of outage
episodes with decision-stale readings and the flag rate and miss of the belief at c = 0.05.  E7 with
untransformed features is computed on the published realisation only.

    python realisation_table.py [--out DIR] [--processes N]
"""
import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402

import common as K

EXTRAS = ("ablations", "e7")


def jobs():
    js = []
    for rg in K.REGIMES:
        js.append((rg, None, set(EXTRAS) | {"e7_raw"}))
        js += [(rg, sd, set(EXTRAS)) for sd in K.FIRST_SET + K.SECOND_SET]
    return js


def load_or_compute(out, processes=None):
    fp = os.path.join(out, "realisation_table.json")
    want = [(rg, sd) for rg, sd, _ in jobs()]
    if os.path.exists(fp):
        with open(fp, encoding="utf-8") as f:
            rows = json.load(f)
        if sorted((r["regime"], r["seed"] or 0) for r in rows) == sorted((rg, sd or 0) for rg, sd in want):
            return rows
    K.check_published_seed()
    print(f"computing {len(want)} realisations (about 10 s each per process) ...", flush=True)
    rows = K.run_jobs(jobs(), processes)
    os.makedirs(out, exist_ok=True)
    with open(fp, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)
    return rows


def select(rows, regime, seeds):
    """Rows of one regime: seeds=None -> the published row; otherwise the rows of these seeds, in that order."""
    by = {r["seed"]: r for r in rows if r["regime"] == regime}
    if seeds is None:
        return by[None]
    return [by[s] for s in seeds]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(K.HERE, "results"))
    ap.add_argument("--processes", type=int, default=None)
    a = ap.parse_args()
    rows = load_or_compute(a.out, a.processes)
    print(f"{len(rows)} rows in {os.path.join(a.out, 'realisation_table.json')}")
