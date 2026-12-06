"""run_all.py - the whole study, unattended and resumable, in the specified order.

    python run_all.py --until G-0      # checks, lock, first measurement (speed, repeatability, invalid rate), then stop
    python run_all.py                  # everything: ... G-0, gate, G-1 ... G-7, G-X, scoring, packing of the results
    python run_all.py --status         # what is done, what is left, estimated hours
    python run_all.py --close-extension   # close the extension block G-X as it stands (recorded once, one way)
    python run_all.py --extra-cells     # also run and score the added cells (G-4, G-3a, G-3b)

Order: environment check -> lock of model digests and Ollama version -> G-0 -> cut decision (fixed limit of
projected hours) -> the runs of config.PRIORITY that have a work order -> energy summary after G-7 -> scoring ->
one zip with the results.  Every step is resumable: after any stop (Ctrl-C, power cut, reboot, a stop message of a
check) run the same command again; finished calls are never repeated.  Each step is a separate process of the
ordinary scripts (bench.py, run_llm.py, energy.py, score.py, pack_results.py), so their checks all apply.

Where the added cells are switched on, G-4 comes right after G-2 and the runs of the second
dataset (G-3a, G-3b) follow it; with a real model server they start only once G-4 is complete (cells_extra.EXTRA_ORDER).

The optional run G-8 is included only with --with-g8.  A run whose work order is not in work/ is skipped and named.
While G-X is open (neither complete nor closed) the scoring step reports counts only, no outcome.
"""
import config as C            # first import: stops with a plain message on a Python that is too old

import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys
import time

import cells_extra as CX
import run_llm as RL

MIN_OLLAMA = (0, 5, 0)


def say(msg=""):
    print(msg, flush=True)


def stamp():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def step(title):
    say()
    say("=" * 100)
    say(f"[{stamp()}] {title}")
    say("=" * 100)


def call(script, *args, allow_fail=False):
    """Runs one script of the package as its own process; stops the whole sequence if it fails."""
    cmd = [sys.executable, os.path.join(C.HERE, script)] + [str(x) for x in args]
    rc = subprocess.run(cmd, cwd=C.HERE).returncode
    if rc != 0 and not allow_fail:
        say()
        say(f"[{stamp()}] STOPPED at: python {script} {' '.join(str(x) for x in args)}   (exit code {rc})")
        say("Read the message above. Nothing is lost. When the cause is removed, run the same run_all.py command again.")
        sys.exit(rc)
    return rc


def last_event(out, run):
    fp = os.path.join(out, run, "manifest.jsonl")
    try:
        with open(fp, encoding="utf-8") as f:
            return json.loads(f.read().strip().splitlines()[-1]).get("event")
    except (OSError, ValueError, IndexError):
        return None


def call_run(a, run, script, *args):
    """A step that talks to the model server.  If it stops because the server gave no usable answer (after the
    retries of the script itself, about 45 s), wait and try again, so that a short outage or a restart of the
    server does not end an unattended night.  Every other stop ends the sequence at once."""
    for attempt in range(a.outage_retries + 1):
        rc = call(script, *args, allow_fail=True)
        if rc == 0:
            return
        if last_event(a.out, run) != "stop_backend" or attempt == a.outage_retries:
            say()
            say(f"[{stamp()}] STOPPED at {run} (exit code {rc}). Read the message above. Nothing is lost. "
                f"When the cause is removed, run the same run_all.py command again.")
            sys.exit(rc)
        say(f"[{stamp()}] {run}: the model server gave no answer. Waiting {a.outage_wait:.0f} s, then trying again "
            f"({attempt + 1} of {a.outage_retries}).")
        time.sleep(a.outage_wait)


def common(a):
    out = ["--backend", a.backend, "--out", a.out]
    return out + (["--url", a.url] if a.url else [])


def version_tuple(v):
    try:
        return tuple(int(x) for x in str(v).split("-")[0].split(".")[:3])
    except ValueError:
        return None


def check_environment(a):
    """Everything that can be checked before the first request.  Returns the list of problems (empty: go)."""
    import backends
    problems, notes = [], []
    say(f"Python {sys.version.split()[0]}: ok")
    try:
        import numpy
        import pandas
        say(f"numpy {numpy.__version__}, pandas {pandas.__version__}: ok")
        want = {l.split("==")[0]: l.split("==")[1].strip() for l in open(os.path.join(C.HERE, "requirements.txt"), encoding="utf-8")
                if "==" in l}
        for name, mod in (("numpy", numpy), ("pandas", pandas)):
            if mod.__version__ != want[name]:
                notes.append(f"{name} {mod.__version__} is installed, the package was tested with {want[name]}")
    except ImportError as e:
        problems.append(f"a Python package is missing ({e}). Run the setup script (setup_env.sh or setup_env.ps1).")
    RL.check_frozen()
    say("frozen files (work orders, prompt texts): ok")
    free = shutil.disk_usage(C.HERE).free / 1e9
    say(f"free disk space: {free:.0f} GB")
    if free < 3:
        problems.append("less than 3 GB of free disk space")
    if a.backend == "mock":
        say("backend: MOCK (software test only; the output is not data)")
        return problems, notes
    be = backends.make("ollama", base_url=a.url)
    ver = be.version()
    if str(ver).startswith("unknown"):
        problems.append(f"Ollama does not answer at {be.base}. Start Ollama.")
        return problems, notes
    say(f"Ollama {ver}: reachable")
    vt = version_tuple(ver)
    if vt is not None and vt < MIN_OLLAMA:
        problems.append(f"Ollama {ver} is too old; version {'.'.join(map(str, MIN_OLLAMA))} or later is needed")
    missing = []
    for m in C.ALL5:
        try:
            be.digest(m)
        except backends.BackendError:
            missing.append(m)
    if missing and a.pull:
        for m in missing:
            say(f"pulling {m} ...")
            if subprocess.run(["ollama", "pull", m]).returncode != 0:
                problems.append(f"ollama pull {m} failed")
    elif missing:
        problems.append("models not pulled: " + ", ".join(missing) + ". Run: " + " ; ".join(f"ollama pull {m}" for m in missing)
                        + "   (or add --pull)")
    else:
        say("five models pulled: ok")
    for var in ("OLLAMA_NUM_PARALLEL", "OLLAMA_MAX_LOADED_MODELS"):
        if os.environ.get(var) not in (None, "1"):
            notes.append(f"{var} is {os.environ[var]} in this shell; it must be 1 for the Ollama server")
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,power.draw", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=20)
        say("GPU: " + (r.stdout.strip().splitlines()[0] if r.returncode == 0 and r.stdout.strip() else "nvidia-smi gave no answer"))
        if r.returncode != 0:
            notes.append("nvidia-smi failed: GPU power cannot be measured in G-7")
    except (OSError, subprocess.TimeoutExpired):
        notes.append("nvidia-smi not found: GPU power cannot be measured in G-7")
    return problems, notes


def bench_report(out):
    fp = os.path.join(out, "G-0", "bench.json")
    if not os.path.exists(fp):
        return None
    with open(fp, encoding="utf-8") as f:
        return json.load(f)


def run_progress(out, run, by_cell=None):
    """(answers stored and valid for the current package, planned answers, has a work order) of one run.
    by_cell (a dict) receives the same two counts per cell."""
    R = C.RUNS[run]
    if run in CX.EXTRA_RUNS and not CX.enabled(out):  # new cells: only where they are switched on
        return 0, 0, False
    done = exp = 0
    for (ds, rg) in R["cells"]:
        try:
            cell = RL.Cell(ds, rg, ext=bool(R.get("ext")))
        except FileNotFoundError:
            return 0, 0, False
        d0, e0 = done, exp
        for model in R["models"]:
            for cond in R["conditions"]:
                sample = C.run_sample(run, cond)
                uids = {int(u) for u in cell.wo.loc[cell.wo["in_" + sample] == 1, "row_uid"]}
                exp += len(uids) * R["reps"]
                fp = RL.jsonl_path(out, run, ds, rg, model, cond)
                recs, _ = RL.read_jsonl(fp)
                if recs:
                    digest, version = RL.expected_identity(out, recs[0].get("backend"), model)
                    st = RL.check_block(fp, cell, sample, cond, model, digest, version, R.get("temperature", 0.0), run)
                    done += sum(1 for (u, rp) in st["have"] if u in uids and rp < R["reps"])
        if by_cell is not None:
            by_cell[f"{ds}/{rg}"] = dict(answers=done - d0, planned=exp - e0)
    return done, exp, True


def close_extension(a):
    """Records once that G-X is closed as it stands (results/extension_closed.json and the G-X manifest)."""
    RL.resolve_cut_rule(a.out, False, write=False)
    if "G-X" not in C.PRIORITY:
        say("G-X is removed by the cut rule for this results folder; there is nothing to close.")
        return
    by_cell = {}
    run_progress(a.out, "G-X", by_cell)
    d, new = RL.close_extension(a.out, by_cell)
    say(("G-X is now closed: " if new else "G-X was already closed: ") + f"{d['since']} ({RL.extension_closed_path(a.out)}).")
    for cell, st in d.get("extension_state", {}).items():
        say(f"  {cell}: {st['answers']} of {st['planned']} extension answers stored"
            + (" - complete: this regime uses the extended sample" if st["answers"] == st["planned"] and st["planned"]
               else " - this regime uses the base sample; its extension answers go to the supplement table"))
    say("G-X will not be run any more. Scoring: python run_all.py (or python score.py --detector).")


def plan(a):
    """The runs after G-0, in order, for this invocation."""
    runs = CX.run_order([r for r in C.PRIORITY if r != "G-0" and (r != "G-8" or a.with_g8)], a.out)
    if a.until and a.until != "G-0":
        runs = runs[:runs.index(a.until) + 1] if a.until in runs else runs
    return runs


def overview(a, runs, header="Plan"):
    """Progress table with the hours left, from the seconds per call measured in G-0."""
    b = bench_report(a.out) or {}
    proj = b.get("projection", {})
    say(f"{header}:  (hours from the speed measured in G-0" + ("" if proj else "; not measured yet") + ")")
    say(f"  {'run':6s} {'done':>8s} {'planned':>8s} {'hours left':>11s}")
    total = 0.0
    known = True
    for run in runs:
        if run == "G-X" and RL.extension_closed(a.out):
            say(f"  {run:6s} {'-':>8s} {'-':>8s} {'-':>11s}   closed: not run")
            continue
        done, exp, ok = run_progress(a.out, run)
        if not ok and run in CX.EXTRA_RUNS and not CX.enabled(a.out):
            say(f"  {run:6s} {'-':>8s} {'-':>8s} {'-':>11s}   switched off for this results folder (added cell; "
                f"--extra-cells)")
            continue
        if not ok:
            say(f"  {run:6s} {'-':>8s} {'-':>8s} {'-':>11s}   skipped: its work order is not in work/ yet")
            continue
        h = (proj.get(run) or {}).get("hours_measured")
        left = None if h is None or exp == 0 else h * (1 - done / exp)
        known = known and left is not None
        total += left or 0.0
        say(f"  {run:6s} {done:8d} {exp:8d} {('%.1f' % left) if left is not None else 'n/a':>11s}" + ("   complete" if done == exp else ""))
    if known and runs:
        end = datetime.datetime.now() + datetime.timedelta(hours=total)
        say(f"  total left: {total:.1f} h; if nothing interrupts, the last run ends about {end.strftime('%Y-%m-%d %H:%M')}")
    return total if known else None


def main():
    ap = argparse.ArgumentParser(description="Runs the whole study in the specified order; resumable.")
    ap.add_argument("--until", choices=[r for r in C.RUNS], help="stop after this run (G-0: only the first measurement)")
    ap.add_argument("--status", action="store_true", help="only show what is done and what is left")
    ap.add_argument("--backend", default="ollama", choices=["ollama", "mock"])
    ap.add_argument("--url", default=os.environ.get("OLLAMA_HOST_URL"))
    ap.add_argument("--out", default=C.OUT_DIR)
    ap.add_argument("--pull", action="store_true", help="pull missing models with `ollama pull` (only before the lock exists)")
    ap.add_argument("--with-g8", action="store_true", help="also run the optional G-8")
    ap.add_argument("--allow-cpu", action="store_true", help="do not stop when a model is not fully on the GPU")
    ap.add_argument("--boot", type=int, default=C.N_BOOT, help="bootstrap resamples of the scoring (default: the specified 10,000)")
    ap.add_argument("--limit", type=int, default=0, help="software test: first N rows of every block only")
    ap.add_argument("--no-score", action="store_true", help="do not score and pack at the end")
    ap.add_argument("--close-extension", action="store_true",
                    help="close the extension block G-X as it stands; recorded once with a time stamp, cannot be undone")
    ap.add_argument("--extra-cells", action="store_true",
                    help="also run and score the added cells (G-3a, G-3b, G-4) in this results "
                         "folder; recorded once in <results>/extra_cells.json")
    ap.add_argument("--outage-retries", type=int, default=12, help="how often a run is started again after the server gave no answer")
    ap.add_argument("--outage-wait", type=float, default=300.0, help="seconds to wait before such a new start")
    a = ap.parse_args()
    t_start = time.time()
    cut = RL.resolve_cut_rule(a.out, False, write=False)

    if a.close_extension:
        close_extension(a)
        return
    if a.extra_cells:
        d, new = CX.enable(a.out)
        say(("The added cells are now switched on for " if new else
             "The added cells are switched on for ") + f"{a.out} ({CX.switch_path(a.out)}).")

    if a.status:
        overview(a, [r for r in plan(a) if r in C.PRIORITY], "Status")
        b = bench_report(a.out)
        say("G-0: " + ("not done" if b is None else ("complete" if b.get("g0_complete") else "NOT complete")))
        return

    step("1/6  Environment check")
    problems, notes = check_environment(a)
    for n in notes:
        say("note: " + n)
    if problems:
        say()
        say("The study cannot start:")
        for p in problems:
            say("  - " + p)
        sys.exit(2)

    step("2/6  Lock of the model digests and of the Ollama version")
    if a.backend == "mock":
        say("mock backend: no lock needed")
    elif os.path.exists(RL.lock_path(a.out)):
        say(f"lock exists: {RL.lock_path(a.out)} (it is compared with the server at every start of a run)")
    else:
        call("run_llm.py", "lock", *common(a))
        say("From now on: no `ollama pull`, no update of Ollama, until the last run has ended.")

    step("3/6  G-0: speed, repeatability and invalid rate (2,000 calls)")
    b = bench_report(a.out)
    if b and b.get("g0_complete") and (b.get("is_mock") == (a.backend == "mock")):
        say("G-0 is complete; its report is recomputed.")
        call("bench.py", "--report", *common(a))
    else:
        call_run(a, "G-0", "bench.py", *common(a), *(["--allow-cpu"] if a.allow_cpu else []))
    b = bench_report(a.out)
    if not b or not b.get("g0_complete"):
        say("G-0 is not complete. Run the same command again.")
        sys.exit(3)
    if a.until == "G-0":
        say()
        say(f"[{stamp()}] Stopped after G-0 as asked (--until G-0). Read the report above: seconds per call, answers that changed "
            f"between the two passes, invalid answers, projected hours. To continue: python run_all.py")
        return

    step("4/6  Cut decision (taken once, from the G-0 figures)")
    hours = b.get("core_hours_measured_full_table")
    say(f"Projected hours of the full table: {hours:.1f}; fixed limit: {C.CUT_RULE_HOURS:.0f}.")
    cut_args = []
    if b.get("cut_rule_triggered") or cut:
        say("The fixed cut applies: no extension block G-X, G-1 on 1,500 rows per regime, the last-priority cell dropped."
            if b.get("cut_rule_triggered") else "The cut rule was switched on earlier for this results folder; it stays on.")
        cut_args = ["--cut-rule"]
        RL.resolve_cut_rule(a.out, True, write=True)
    else:
        say("Below the limit: the full table is run.")

    step("5/6  Runs")
    runs = [r for r in plan(a) if r in C.PRIORITY]
    overview(a, runs)
    for run in runs:
        if run == "G-X" and RL.extension_closed(a.out):
            say(f"\n[{stamp()}] G-X: closed ({RL.extension_closed_path(a.out)}); not run.")
            continue
        done, exp, ok = run_progress(a.out, run)
        if not ok:
            say(f"\n[{stamp()}] {run}: skipped, its work order is not in work/ yet.")
            if run in CX.EXTRA_RUNS and not CX.enabled(a.out):
                say(f"    {run} is a added cell. Its work order is shipped but switched off for this "
                    f"results folder; it is run only after: python run_all.py --extra-cells")
            continue
        why = CX.refusal(run, a.out, a.backend)
        if not why and run in CX.D2_RUNS and "G-4" in C.RUNS:
            g4_done, g4_exp, _ = run_progress(a.out, "G-4")
            why = CX.waits_for_g4(run, a.backend, g4_done, g4_exp)
        if why:
            say(f"\n[{stamp()}] {run}: skipped. {why}")
            continue
        if done == exp and not a.limit:
            say(f"\n[{stamp()}] {run}: complete ({done} answers).")
        else:
            say(f"\n[{stamp()}] {run}: {done} of {exp} answers stored; starting.")
            extra = (["--limit", a.limit] if a.limit else []) + (["--allow-cpu"] if a.allow_cpu else [])
            if run == "G-7" and a.backend == "mock":
                extra += ["--idle-seconds", "1"]
            call_run(a, run, "run_llm.py", "run", run, *common(a), *cut_args, *extra)
        if run == "G-7":
            call("energy.py", os.path.join(a.out, "G-7"), allow_fail=True)
        left = [r for r in runs[runs.index(run) + 1:]]
        if left:
            overview(a, left, "Still to do")

    if a.no_score:
        return
    step("6/6  Scoring and packing")
    call("score.py", "--detector", "--out", a.out, "--boot", a.boot, *cut_args)
    call("pack_results.py", a.out)
    say()
    say(f"[{stamp()}] Finished in {(time.time() - t_start) / 3600:.1f} h of this invocation. "
        f"Score: {os.path.join(a.out, 'score', 'score.md')}. The zip named above holds all results.")
    try:
        with open(os.path.join(a.out, "score", "score.json"), encoding="utf-8") as f:
            held = json.load(f).get("withheld")
    except (OSError, ValueError):
        held = None
    if held:
        say(f"SCORING WITHHELD: the extension block G-X is still open in {', '.join(held['open_regimes'])}; score.md lists "
            f"counts only. To finish G-X: python run_all.py. To close it as it stands: python run_all.py --close-extension")


if __name__ == "__main__":
    main()
