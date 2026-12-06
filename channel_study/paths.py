"""paths.py - locations, seeds, the channel grid, file checks and the task runner shared by every program here.

The detector, estimator and link code is not in this folder.  It is imported, unchanged, from the study package
(../runner) and from the real-link package (../real_links); before anything is computed every file of those packages
(and of ../followup) is checked against the SHA-256 recorded in frozen.sha256, and the input data files against
inputs.sha256.  Cached task results carry a fingerprint of this package's code, of both hash lists and of the library
versions; a cached result with another fingerprint is never used.
"""
import hashlib
import json
import os
import sys
import tempfile

sys.dont_write_bytecode = True                     # no cache files are written into the imported packages
HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE)                      # folder that holds runner/, real_links/, followup/, channel_study/
REPO = PAPER                                       # folder that holds data/ (the D1 data files)
RUNNER_PINNED = os.path.join(PAPER, "runner")
RUNNER = os.path.abspath(os.environ.get("SIGHT_RUNNER") or RUNNER_PINNED)
RUNNER_OVERRIDE = os.path.realpath(RUNNER) != os.path.realpath(RUNNER_PINNED)
ALLOW_UNPINNED_ENV = "NETSTUDY_ALLOW_UNPINNED_RUNNER"   # "1": run with a study package that differs from frozen.sha256
REALLINKS = os.path.join(PAPER, "real_links")
for _d in (REALLINKS, RUNNER):                     # real_links/common.py also honours $SIGHT_RUNNER
    if _d not in sys.path:
        sys.path.insert(0, _d)

WORK = os.path.abspath(os.environ.get("NETSTUDY_WORK") or os.path.join(HERE, "work"))
OUT = os.path.join(HERE, "out")
OUT_LINKS = os.path.join(HERE, "out_links")
FROZEN_LIST = os.path.join(HERE, "frozen.sha256")
INPUTS_LIST = os.path.join(HERE, "inputs.sha256")
FROZEN_DIRS = ("runner", "followup", "real_links")

# ----------------------------------------------------------------------------- series and seeds
N_SLOTS = 37_920
KB_SLOTS = 22_752
SLOTS_PER_DAY = 288
PUBLISHED_SEED = 42
FRESH_SEEDS = list(range(20261118, 20261148))      # 30 fresh realizations of the two simulated regimes
SWEEP_SEEDS = [20261119000 + r for r in range(30)]  # the same 30 seeds in every sweep cell
PILOT_SEED = 999000121
BOOT_SEED = 20261117
STREAM_COPIES, STREAM_ACKS, STREAM_DOWNLINKS = 101, 102, 103
C_LIST = (0.03, 0.05, 0.10)
C_PRIMARY = 0.05
MATCHED = 0.20
MIN_EVALUABLE = 24                                 # "in at least 24 of 30 realizations"

# ----------------------------------------------------------------------------- channel grid (Section VII sweep)
E_G = 0.015
E_B_OUTAGE, E_B_PARTIAL = 0.98495, 0.60
RANGE_OUTAGE, RANGE_PARTIAL = (0.97, 0.9999), (0.35, 0.85)
ELLS = (0.05, 0.10, 0.20, 0.30, 0.45, 0.60, 0.80, 0.90, 0.95)
LB_O = (1, 2, 3, 5, 10, 20, 50, 100)
ELLS_P = (0.30, 0.45)
LB_P = (5, 20, 100)


def cell_id(family, ell=None, lb=None):
    if family == "M":
        return f"M({ell:.2f})"
    if family in ("O", "P"):
        return f"{family}({ell:.2f}, {lb})"
    return family


def gilbert_elliott(ell, lb, e_b):
    """(p_GB, p_BG) of a cell from its stationary loss, mean bad-state sojourn and bad-state erasure probability."""
    e_g = 0.015
    pi_b = (ell - e_g) / (e_b - e_g)
    p_bg = 1.0 / lb
    p_gb = p_bg * pi_b / (1.0 - pi_b)
    return p_gb, p_bg


def anchor_params(regime):
    """(p_enter, p_exit, loss_low, loss_high) of a published simulated regime."""
    fp = os.path.join(REPO, "data", "d1_series", regime, "network_sim_params.json")
    with open(fp, encoding="utf-8") as f:
        p = json.load(f)
    return p["p_enter_degraded"], p["p_exit_degraded"], p["loss_low"], p["loss_high"]


def all_cells(include_infeasible=False):
    """Every cell of the grid in the cell order (family O by loss then sojourn, P, M, A-burst, A-chronic).
    A cell: dict(id, family, ell, lb, args = simulator arguments, e_g, e_b = erasure probabilities per state,
    feasible)."""
    cells = []
    for fam, ells, lbs, e_b, rng_b in (("O", ELLS, LB_O, E_B_OUTAGE, RANGE_OUTAGE),
                                       ("P", ELLS_P, LB_P, E_B_PARTIAL, RANGE_PARTIAL)):
        for ell in ells:
            for lb in lbs:
                p_gb, p_bg = gilbert_elliott(ell, lb, e_b)
                feasible = p_gb <= 1
                if feasible or include_infeasible:
                    cells.append(dict(id=cell_id(fam, ell, lb), family=fam, ell=ell, lb=lb, e_g=E_G, e_b=e_b,
                                      args=(p_gb, p_bg) + rng_b, feasible=feasible))
    for ell in ELLS:
        cells.append(dict(id=cell_id("M", ell), family="M", ell=ell, lb=None, e_g=ell, e_b=ell,
                          args=(1.0, 0.0, ell, ell), feasible=True))
    for name, regime, e_b in (("A-burst", "burst", E_B_OUTAGE), ("A-chronic", "chronic", E_B_PARTIAL)):
        args = anchor_params(regime)
        p_gb, p_bg = args[0], args[1]
        pi_b = p_gb / (p_gb + p_bg)
        cells.append(dict(id=name, family="A", ell=E_G + pi_b * (e_b - E_G), lb=1.0 / p_bg, e_g=E_G, e_b=e_b,
                          args=args, feasible=True, regime=regime))
    for i, c in enumerate(cells):
        c["order"] = i
    return cells


CELLS = {c["id"]: c for c in all_cells()}
CHANNEL_IDS = [c["id"] for c in all_cells() if c["family"] != "A"]
ANCHOR_IDS = ["A-burst", "A-chronic"]
SUBSET_IDS = ["M(0.30)", "M(0.60)", "M(0.80)", "M(0.90)", "O(0.60, 3)", "O(0.30, 10)", "O(0.20, 50)"]
MAIN_TABLE_IDS = ["A-burst", "A-chronic", "M(0.60)", "O(0.20, 50)"]

# ----------------------------------------------------------------------------- transmitter-side baselines
# name: largest number of uplink transmissions in one slot (fixed before any outcome)
K_MAX = {"base": 1, "rep2": 2, "rep3": 3, "chg2": 2, "chg3": 3, "conf2": 3, "conf7": 8, "sod1": 1, "sod3": 3, "tok": 1}
REBUILT_BASELINES = ["rep2", "rep3", "chg2", "chg3", "conf2", "conf7"]
LABEL = {"base": "no remedy", "rep2": "B-rep2", "rep3": "B-rep3", "chg2": "B-chg2", "chg3": "B-chg3",
         "conf2": "B-conf2", "conf7": "B-conf7", "sod1": "B-sod1", "sod3": "B-sod3", "tok": "mode Tok",
         "rep3c": "B-rep3 (copies share the slot's erasure probability)",
         "chg3c": "B-chg3 (copies share the slot's erasure probability)"}


# ----------------------------------------------------------------------------- hashes and file checks
def sha256_text_file(fp):
    """SHA-256 of a file with line endings normalised to LF (as the study package hashes its files)."""
    with open(fp, "rb") as f:
        return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()


def sha256_raw(fp, chunk=1 << 22):
    h = hashlib.sha256()
    with open(fp, "rb") as f:
        for blk in iter(lambda: f.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def read_hash_list(fp):
    rec = {}
    with open(fp, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                sha, rel = line.rstrip("\n").split("  ", 1)
                rec[rel] = sha
    return rec


def write_hash_list(fp, rec):
    write_text(fp, "".join(f"{rec[k]}  {k}\n" for k in sorted(rec)))


RUNNER_STATUS = {"source": "pinned", "verified": None}


def _frozen_location(rel):
    """Location of a frozen.sha256 entry; entries under runner/ are checked where the study package is imported from
    (../runner, or $SIGHT_RUNNER)."""
    if rel.startswith("runner/"):
        return os.path.join(RUNNER, rel[len("runner/"):])
    return os.path.join(PAPER, rel)


def check_frozen():
    """Raises SystemExit unless every recorded frozen file and input file exists with its recorded SHA-256.
    With $SIGHT_RUNNER the study package is imported from that folder and its files are checked there.  A study
    package that differs from frozen.sha256 is refused, unless $NETSTUDY_ALLOW_UNPINNED_RUNNER=1; it is then recorded
    as not pinned in the cache fingerprint, in out/pilot.json and in out/manifest.json."""
    bad, runner_bad = [], []
    for lst, loc in ((FROZEN_LIST, _frozen_location), (INPUTS_LIST, lambda rel: os.path.join(REPO, rel))):
        if not os.path.exists(lst):
            bad.append(f"{os.path.basename(lst)} is missing")
            continue
        for rel, sha in read_hash_list(lst).items():
            fp = loc(rel)
            msg = None
            if not os.path.exists(fp):
                msg = f"missing: {rel}"
            elif sha256_text_file(fp) != sha:
                msg = f"changed: {rel}"
            if msg:
                (runner_bad if RUNNER_OVERRIDE and rel.startswith("runner/") else bad).append(msg)
    RUNNER_STATUS.update(source="override" if RUNNER_OVERRIDE else "pinned", verified=not runner_bad)
    if runner_bad and os.environ.get(ALLOW_UNPINNED_ENV) != "1":
        bad += [f"{m} (study package from $SIGHT_RUNNER)" for m in runner_bad]
    if bad:
        raise SystemExit("STOP. Imported or input files differ from their recorded SHA-256; nothing was computed:\n  "
                         + "\n  ".join(bad[:30]))
    if runner_bad:
        print("WARNING: the study package imported from $SIGHT_RUNNER differs from frozen.sha256 "
              f"({len(runner_bad)} files); results are marked as computed with a NOT PINNED study package.", flush=True)
    return True


def runner_note():
    """How the imported study package was checked (for the fingerprint and the output manifest; no path)."""
    if not RUNNER_STATUS["source"] == "override":
        return "pinned"
    return "override, SHA-256 verified" if RUNNER_STATUS["verified"] else "override, NOT PINNED"


# ----------------------------------------------------------------------------- fingerprint of code, inputs, versions
FINGERPRINT_PARAMETERS = ("N_SLOTS", "KB_SLOTS", "SLOTS_PER_DAY", "BOOT_SEED", "STREAM_COPIES", "STREAM_ACKS",
                          "STREAM_DOWNLINKS", "C_LIST", "C_PRIMARY", "MATCHED", "MIN_EVALUABLE", "E_G", "E_B_OUTAGE",
                          "E_B_PARTIAL", "RANGE_OUTAGE", "RANGE_PARTIAL", "ELLS", "LB_O", "ELLS_P", "LB_P", "K_MAX")
_FP = {}


def code_files():
    """The program files of this package (tests excluded: they do not enter any result)."""
    return sorted(n for n in os.listdir(HERE) if n.endswith(".py"))


def fingerprint_parts():
    import numpy
    import pandas
    import scipy
    import sklearn
    g = globals()
    return dict(code={n: sha256_text_file(os.path.join(HERE, n)) for n in code_files()},
                frozen_list=sha256_text_file(FROZEN_LIST), inputs_list=sha256_text_file(INPUTS_LIST),
                runner=runner_note(),
                parameters={k: repr(g[k]) for k in FINGERPRINT_PARAMETERS},
                versions=dict(python=".".join(sys.version.split(".")[:2]), numpy=numpy.__version__,
                              pandas=pandas.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__))


def fingerprint():
    """SHA-256 of the package code, frozen.sha256, inputs.sha256, the study-package check, the fixed parameters and
    the library versions.  Every cache record and out/pilot.json carry it."""
    key = (RUNNER_STATUS["source"], RUNNER_STATUS["verified"])
    if key not in _FP:
        _FP[key] = hashlib.sha256(json.dumps(fingerprint_parts(), sort_keys=True).encode()).hexdigest()
    return _FP[key]


def args_digest(args):
    """SHA-256 of the arguments of a task (arrays by dtype, shape and bytes), so a cached result is used only for the
    same arguments."""
    import numpy as np
    h = hashlib.sha256()

    def feed(x):
        if isinstance(x, np.ndarray):
            a = np.ascontiguousarray(x)
            h.update(f"nd|{a.dtype.str}|{a.shape}|".encode())
            h.update(a.tobytes())
        elif isinstance(x, (list, tuple)):
            h.update(f"seq{len(x)}|".encode())
            for v in x:
                feed(v)
        elif isinstance(x, dict):
            h.update(f"map{len(x)}|".encode())
            for k in sorted(x, key=repr):
                feed(k)
                feed(x[k])
        elif isinstance(x, (np.generic,)):
            feed(x.item())
        else:
            h.update(f"{type(x).__name__}|{x!r}|".encode())
    feed(args)
    return h.hexdigest()


# ----------------------------------------------------------------------------- file writing
def write_text(fp, txt):
    """Atomic write (temporary file in the same folder, then rename)."""
    d = os.path.dirname(os.path.abspath(fp))
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".tmp_")
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
        f.write(txt)
    os.replace(tmp, fp)
    return hashlib.sha256(txt.encode("utf-8")).hexdigest()


def dumps(obj):
    return json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=True, allow_nan=True) + "\n"


def write_csv(fp, rows, columns=None, sort_keys=None):
    """CSV text of a list of dicts: rows sorted by `sort_keys`, floats in round-trip notation, missing = empty."""
    import pandas as pd
    df = pd.DataFrame(rows)
    if columns is not None:
        df = df.reindex(columns=columns)
    if sort_keys:
        df = df.sort_values(sort_keys, kind="stable").reset_index(drop=True)
    return write_text(fp, df.to_csv(None, index=False, lineterminator="\n"))


# ----------------------------------------------------------------------------- tasks (one task = one mask)
class TaskFailed(Exception):
    pass


def cache_dir():
    return os.path.join(WORK, "cache", fingerprint()[:16])


def task_file(block, key):
    safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in key)
    return os.path.join(cache_dir(), block, safe + ".json")


def result_errors(res):
    """Non-empty "error" fields anywhere in a result (a build that the study package could not complete)."""
    if isinstance(res, dict):
        out = [res["error"]] if isinstance(res.get("error"), str) and res["error"] else []
        for v in res.values():
            if isinstance(v, (dict, list)):
                out += result_errors(v)
        return out
    if isinstance(res, list):
        return [e for v in res for e in result_errors(v)]
    return []


def read_record(block, key, digest):
    """The cached record of a task if it was written with the current fingerprint for the same arguments, else None."""
    fp = task_file(block, key)
    if not os.path.exists(fp):
        return None
    try:
        with open(fp, encoding="utf-8") as f:
            rec = json.loads(f.read())
    except (OSError, ValueError):
        return None
    if not isinstance(rec, dict) or rec.get("fingerprint") != fingerprint() or rec.get("block") != block \
            or rec.get("key") != key or rec.get("args_sha256") != digest or "result" not in rec:
        return None
    return rec


def is_final(rec):
    return rec is not None and rec.get("status") == "final"


def _compute(fn, args):
    """fn(*args), retried once if it raises.  A result that records a build error is computed a second time and
    accepted only if both computations agree; it is stored as "recorded_error" and computed again on every resume."""
    try:
        res = fn(*args)
    except Exception:                            # retried once; a second failure stops the run
        try:
            res = fn(*args)
        except Exception as e:
            raise TaskFailed(f"raised twice: {type(e).__name__}: {e}") from None
    if not result_errors(res):
        return res, "final", 1
    again = fn(*args)
    if dumps(again) != dumps(res):
        raise TaskFailed("a recorded build error was not reproduced by a second computation: "
                         + "; ".join(result_errors(res))[:500])
    return res, "recorded_error", 2


def _run_one(job):
    fn, block, key, args, digest, fprint, path = job       # fingerprint and file fixed by the parent process
    try:
        res, status, attempts = _compute(fn, args)
    except TaskFailed as e:
        return key, f"{e}"
    rec = dict(fingerprint=fprint, block=block, key=key, args_sha256=digest, status=status, attempts=attempts,
               errors=result_errors(res), result=res)
    write_text(path, dumps(rec))
    return key, None


def _report_other_versions():
    root = os.path.join(WORK, "cache")
    if not os.path.isdir(root):
        return
    other = [d for d in sorted(os.listdir(root)) if d != fingerprint()[:16] and os.path.isdir(os.path.join(root, d))]
    if other:
        print(f"note: work/cache holds results of {len(other)} other code, input or library version(s) "
              f"({', '.join(other)}); they are not used.", flush=True)


def run_tasks(block, fn, tasks, workers=4, progress=True):
    """Runs fn(*args) for every (key, args) of `tasks` without a valid cached result.  Each result is cached atomically
    in work/cache/<fingerprint>/<block>/<key>.json with the fingerprint and the SHA-256 of its arguments, so an
    interrupted run resumes where it stopped and a result of other code, inputs, versions or arguments is never used.
    A task that raises twice stops the run (completed tasks stay cached).  Results do not depend on the number of
    worker processes (one task = one mask, every worker single-threaded).  Returns {key: result}."""
    _report_other_versions()
    digests = {k: args_digest(a) for k, a in tasks}
    fprint = fingerprint()
    todo = [(fn, block, k, a, digests[k], fprint, task_file(block, k)) for k, a in tasks
            if not is_final(read_record(block, k, digests[k]))]
    if progress and todo:
        print(f"[{block}] {len(tasks) - len(todo)} of {len(tasks)} tasks cached; computing {len(todo)} "
              f"with {workers} worker(s)", flush=True)
    failed = []
    if workers <= 1 or len(todo) <= 1:
        for i, j in enumerate(todo):
            k, err = _run_one(j)
            if err:
                failed.append((k, err))
                break
            if progress and (i + 1) % 25 == 0:
                print(f"[{block}] {i + 1}/{len(todo)}", flush=True)
    else:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        ctx = mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")
        ex = ProcessPoolExecutor(max_workers=workers, mp_context=ctx)
        try:
            for i, (k, err) in enumerate(ex.map(_run_one, todo, chunksize=1)):
                if err:
                    failed.append((k, err))
                    break
                if progress and (i + 1) % 25 == 0:
                    print(f"[{block}] {i + 1}/{len(todo)}", flush=True)
        finally:
            ex.shutdown(wait=True, cancel_futures=True)
    if failed:
        k, err = failed[0]
        raise SystemExit(f"STOP. Task {block} / {k} failed: {err}\nCompleted tasks are cached; remove the cause "
                         "and run the same command again to resume.")
    out = {}
    for k, _ in tasks:
        rec = read_record(block, k, digests[k])
        if rec is None:
            raise SystemExit(f"STOP. The result of task {block} / {k} is missing from the cache.")
        out[k] = rec["result"]
    return out


def single_thread_env():
    """Thread variables of the numerical libraries: every worker runs single-threaded."""
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
