"""run_llm.py - GPU step.  Executes a run of the table (config.RUNS) against Ollama.

    python run_llm.py lock                      # record the digests of the pulled models (once)
    python run_llm.py run G-1                   # run (or resume) G-1
    python run_llm.py run G-1 --models llama3.2 # one model only
    python run_llm.py status                    # done / expected per run
    python run_llm.py run G-1 --cut-rule        # fixed cut (G-1 on n1500, no G-3b); remembered in results/
    python run_llm.py run G-1 --backend mock --out /tmp/x     # tests only

One request at a time, temperature 0, top_k 1, fixed seed, JSON-schema output, num_predict cap.
Append-only JSONL: results/<run>/<dataset>_<regime>/<model>/<condition>.jsonl ; rows already present are
skipped, so the same command resumes after any interruption.  Every response is stored (raw text and a
validity flag); nothing is dropped or repaired.

Safeguards: a server fault is never stored as an answer; before any request every stored
answer is checked against the current prompts, work order, model digest and Ollama version, and the run
stops on a mismatch; the Ollama version is compared with models.lock.json at every start; one process
per results folder (lock file results/run.lock).
"""
import config as C            # first import: stops with a plain message on a Python that is too old

import argparse
import collections
import datetime
import hashlib
import json
import os
import platform
import sys
import time

import pandas as pd

import backends
import cells_extra as CX
import energy
import prompts


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def load_cell(dataset, regime, ext=False):
    """Work order of a cell (ext=True: its extension rows, work/workorder_ext_<cell>.csv)."""
    wp, mp = (C.work_ext_path, C.meta_ext_path) if ext else (C.work_path, C.meta_path)
    wp, mp = wp(dataset, regime), mp(dataset, regime)
    if not (os.path.exists(wp) and os.path.exists(mp)):
        raise FileNotFoundError(f"work order for {dataset}/{regime} not found ({wp}). "
                                f"It is built on the CPU side with prepare.py (the data of the cell are needed).")
    meta = json.load(open(mp, encoding="utf-8"))
    sha = hashlib.sha256(open(wp, "rb").read().replace(b"\r\n", b"\n")).hexdigest()
    if sha != meta["workorder_sha256"]:
        raise RuntimeError(f"{wp}: SHA-256 differs from the meta file. The file was edited. Restore it "
                           f"(copy work/ of the package again from its published version); do not rebuild it.")
    wo = pd.read_csv(wp)
    cfg = dict(meta["prompt_cfg"], signals=meta["signals"], slot_minutes=meta["slot_minutes"])
    return wo, meta, cfg


def perm_source(wo, sample):
    """The permuted flag belongs to a main sample; subsamples of n1500 inherit the n1500 permutation."""
    if sample == "ext":
        return "ext"
    return sample if ("permflag_" + sample) in wo.columns else "n1500"


def sample_rows(wo, sample):
    rows = wo[wo["in_" + sample] == 1].sort_values("row_uid").copy()
    # extension rows are never asked under the permuted-flag condition; the column only has to exist
    rows["permflag"] = 0 if sample == "ext" else rows["permflag_" + perm_source(wo, sample)]
    return rows


def jsonl_path(out, run, dataset, regime, model, condition):
    return os.path.join(out, run, f"{dataset}_{regime}", C.safe(model), f"{condition}.jsonl")


def read_jsonl(fp):
    """Returns (records, n_broken).  A broken line (crash in the middle of a write) is ignored."""
    recs, bad = [], 0
    if not os.path.exists(fp):
        return recs, bad
    with open(fp, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                recs.append(json.loads(line))
            except Exception:                        # noqa
                bad += 1
    return recs, bad


def open_append(fp):
    os.makedirs(os.path.dirname(fp), exist_ok=True)
    if os.path.exists(fp) and os.path.getsize(fp) > 0:
        with open(fp, "rb") as f:
            f.seek(-1, os.SEEK_END)
            tail = f.read(1)
        if tail != b"\n":                            # repair a torn last line by closing it
            with open(fp, "ab") as f:
                f.write(b"\n")
    return open(fp, "a", encoding="utf-8", newline="\n")


def lock_path(out):
    return os.path.join(out, "models.lock.json")


def read_lock(out):
    """(lock dict or None, path).  A side folder (smoke test) uses the lock of the main results."""
    lp = lock_path(out)
    if not os.path.exists(lp):
        lp = lock_path(C.OUT_DIR)
    if not os.path.exists(lp):
        return None, lp
    with open(lp, encoding="utf-8") as f:
        return json.load(f), lp


def cmd_lock(a):
    be = backends.make(a.backend, base_url=a.url)
    os.makedirs(a.out, exist_ok=True)
    lp = lock_path(a.out)
    lock = json.load(open(lp, encoding="utf-8")) if os.path.exists(lp) else {}
    ver = be.version()
    if be.name != "mock" and str(ver).startswith("unknown"):
        sys.exit(f"Ollama does not answer at {a.url} ({ver}). Start Ollama first.")
    other = sorted({str(v.get("ollama")) for v in lock.values() if v.get("ollama") != ver})
    if other and not a.force:
        sys.exit(f"Ollama is now version {ver}, but models.lock.json was written with version {', '.join(other)}. "
                 f"Do not mix Ollama versions inside the study (use --force only before any run).")
    for m in (a.models or C.ALL5):
        try:
            dg = be.digest(m)
        except backends.BackendError as e:
            sys.exit(str(e))
        if m in lock and lock[m]["digest"] != dg and not a.force:
            sys.exit(f"{m}: digest {dg} differs from the locked {lock[m]['digest']}. "
                     f"Do not mix digests inside the study (use --force only before any run).")
        lock[m] = dict(digest=dg, details=be.details(m), locked_at=now(), ollama=ver)
        print(f"{m:24s} {dg}")
        sysm = (lock[m]["details"] or {}).get("system")
        print(f"    default system text of the package: {sysm!r}" if sysm else
              "    default system text of the package: none")
    with open(lp, "w", encoding="utf-8") as f:
        json.dump(lock, f, indent=1)
    print(f"Ollama version {ver}")
    print("written:", lp)


def check_digest(be, out, model):
    dg = be.digest(model)
    if be.name == "mock":
        return dg
    lock, _ = read_lock(out)
    if lock is None:
        sys.exit("models.lock.json not found. Run first: python run_llm.py lock")
    if model not in lock:
        sys.exit(f"{model} is not in models.lock.json. Run: python run_llm.py lock --models {model}")
    if lock[model]["digest"] != dg:
        sys.exit(f"{model}: local digest {dg} differs from the locked {lock[model]['digest']}. Stop. "
                 f"The model was updated; restore the locked version.")
    return dg


def check_version(be, out, model):
    """The Ollama version must be the one recorded by `lock`.  Returns the version."""
    ver = be.version()
    if be.name == "mock":
        return ver
    lock, lp = read_lock(out)
    if lock is None:
        sys.exit("models.lock.json not found. Run first: python run_llm.py lock")
    if model not in lock:
        sys.exit(f"{model} is not in models.lock.json. Run: python run_llm.py lock --models {model}")
    locked = lock[model].get("ollama")
    if str(ver).startswith("unknown"):
        sys.exit(f"Ollama does not answer the version request ({ver}). Stop. Start Ollama and run the same command again.")
    if not locked:
        sys.exit(f"{lp} has no Ollama version for {model}. Run: python run_llm.py lock --models {model}")
    if locked != ver:
        sys.exit(f"Ollama version changed: it is now {ver}, the study was locked with {locked}. Stop. "
                 f"Ollama was updated (turn off automatic updates). Install version {locked} again. "
                 f"Nothing was sent.")
    return ver


def expected_identity(out, backend_name, model):
    """(digest, Ollama version) that stored answers must carry, without asking the server (status)."""
    if backend_name == "mock":
        mb = backends.MockBackend()
        return mb.digest(model), mb.version()
    lock, _ = read_lock(out)
    if lock is None or model not in lock:
        return None, None
    return lock[model].get("digest"), lock[model].get("ollama")


class RunLock:
    """One writing process per results folder.  An operating-system lock on results/run.lock;
    it disappears by itself when the process ends (also after a crash or a power cut), so there is never
    a stale lock to remove by hand.  The file itself stays and can be ignored."""

    def __init__(self, out):
        self.fp = os.path.join(out, "run.lock")
        self.f = None

    def __enter__(self):
        os.makedirs(os.path.dirname(self.fp) or ".", exist_ok=True)
        self.f = open(self.fp, "a+b")
        try:
            if os.name == "nt":
                import msvcrt
                self.f.seek(0)
                msvcrt.locking(self.f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.f.close()
            self.f = None
            sys.exit(f"Another run_llm.py or bench.py is already running on this results folder ({self.fp}). "
                     f"Only one run at a time. Wait until it ends, or close it, then run the same command again.")
        return self

    def __exit__(self, *exc):
        if self.f is not None:
            try:
                if os.name == "nt":
                    import msvcrt
                    self.f.seek(0)
                    msvcrt.locking(self.f.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(self.f.fileno(), fcntl.LOCK_UN)
            finally:
                self.f.close()
                self.f = None
        return False


# ----------------------------------------------------------------------------- cut rule (remembered)
def cut_rule_path(out):
    return os.path.join(out, "cut_rule.json")


def resolve_cut_rule(out, flag=False, write=True):
    """The fixed cut is switched on with --cut-rule and then remembered in <out>/cut_rule.json, so
    that later commands on the same results folder use it without the switch."""
    fp = cut_rule_path(out)
    active = False
    if os.path.exists(fp):
        with open(fp, encoding="utf-8") as f:
            active = bool(json.load(f).get("active"))
    if flag and not active:
        active = True
        if write:
            os.makedirs(out, exist_ok=True)
            with open(fp, "w", encoding="utf-8") as f:
                json.dump(dict(active=True, since=now(), rule="G-X dropped; G-1 on the n1500 sample; G-3b dropped"), f, indent=1)
    C.apply_cut_rule(active)
    if active:
        print(f"CUT RULE ACTIVE ({fp}): G-X is dropped, G-1 uses the n1500 sample, G-3b is dropped.", flush=True)
    return active


# ----------------------------------------------------------------------------- closing the extension block (one way)
def extension_closed_path(out):
    return os.path.join(out, "extension_closed.json")


def extension_closed(out):
    """The recorded decision to close the extension block G-X as it stands, or None."""
    fp = extension_closed_path(out)
    if not os.path.exists(fp):
        return None
    with open(fp, encoding="utf-8") as f:
        return json.load(f)


def close_extension(out, state=None):
    """Records once, with a time stamp, that G-X is closed as it stands.  Afterwards G-X is not run any more; a
    regime in which G-X is complete keeps the extended sample, every other regime is scored on the base sample and
    its extension answers are reported in a separate descriptive table.  The file is never rewritten.
    Returns (decision, newly_written)."""
    old = extension_closed(out)
    if old is not None:
        return old, False
    d = dict(closed=True, since=now(),
             rule="G-X closed as it stands: regimes with a complete G-X use the extended sample; the others use the "
                  "base sample, and their extension answers are reported separately (descriptive)",
             extension_state=state or {})
    os.makedirs(out, exist_ok=True)
    with open(extension_closed_path(out), "x", encoding="utf-8", newline="\n") as f:
        json.dump(d, f, indent=1)
    manifest(out, "G-X", event="extension_closed", **d)
    return d, True


# ----------------------------------------------------------------------------- stored answers vs package
class Cell:
    """One work order with what is needed to rebuild the prompt of any of its rows."""

    def __init__(self, dataset, regime, ext=False):
        self.dataset, self.regime, self.ext = dataset, regime, ext
        self.wo, self.meta, self.cfg = load_cell(dataset, regime, ext)
        self.P = CX.prompt_module(self.cfg)             # prompt builder of this work order (prompts.py or prompts_d2.py)
        self.sha = self.meta["workorder_sha256"]
        self.by_uid = {int(r["row_uid"]): r for r in self.wo.to_dict("records")}
        self._cache = {}

    def prompt_shas(self, uid, condition):
        """main-sample name -> SHA-256 of the prompt of this row when it is asked as a member of that
        sample (the samples differ only in the permuted flag, i.e. only under C4)."""
        key = (uid, condition)
        if key not in self._cache:
            row, out = self.by_uid[uid], {}
            for sname in C.SAMPLES:
                if row.get("in_" + sname) == 1:
                    r = dict(row, permflag=row["permflag_" + sname])
                    out[sname] = prompts.prompt_sha(self.P.build_prompt(r, condition, self.cfg))
            if row.get("in_ext") == 1:
                out["ext"] = prompts.prompt_sha(self.P.build_prompt(dict(row, permflag=0), condition, self.cfg))
            self._cache[key] = out
        return self._cache[key]


PROBLEMS = {
    "row": "row is not in the work order",
    "file": "answer is in the wrong file (other run, model or condition)",
    "workorder": "work order changed (SHA-256 differs)",
    "digest": "model digest differs",
    "version": "Ollama version differs",
    "decode": "seed or temperature differs",
    "request": "decode settings differ (sampler options, token cap, context size or answer schema)",
    "prompt": "prompt text changed (prompt hash differs)",
    "nolock": "no models.lock.json to check the model against",
}


def classify(r, cell, src, sample, condition, model, digest, version, temperature, run=None):
    """One stored answer against the current package.  Returns
      "ok"     the answer belongs to the current prompt of its row (it counts as done);
      "other"  the answer belongs to the same frozen work order but to another sample (a row outside the
               sample in use, or a C4 prompt with the permuted flag of the other sample): kept, not used;
      or a key of PROBLEMS (the run must stop)."""
    try:
        uid, rp = int(r["row_uid"]), int(r["rep"])
    except Exception:                                # noqa
        return "row"
    if uid not in cell.by_uid:
        return "row"
    if r.get("condition") != condition or r.get("model") != model or (run and r.get("run") != run):
        return "file"
    if r.get("workorder_sha256") != cell.sha:
        return "workorder"
    if r.get("backend") != "mock" and digest is None:
        return "nolock"
    if r.get("model_digest") != digest:
        return "digest"
    if r.get("backend_version") != version:
        return "version"
    if r.get("temperature") != temperature or r.get("seed") != C.SEED + (rp if temperature > 0 else 0):
        return "decode"
    if r.get("request_sha") != request_sha(cell.cfg, condition, temperature):
        return "request"
    shas = cell.prompt_shas(uid, condition)
    in_sample = cell.by_uid[uid].get("in_" + sample) == 1
    if in_sample and r.get("prompt_sha") == shas.get(src):
        return "ok"
    if r.get("prompt_sha") in shas.values():
        return "other"
    return "prompt"


def request_sha(cfg, condition, temperature):
    reason = condition == "C3R"
    return C.request_fingerprint(prompts.answer_schema(cfg, reason=reason),
                                 C.NUM_PREDICT_REASON if reason else C.NUM_PREDICT, temperature)


def check_block(fp, cell, sample, condition, model, digest, version, temperature, run=None):
    """Reads one answer file and checks every stored answer.  Returns
    dict(have={(row_uid, rep)} of usable answers, other=n, torn=n, invalid=n, problems=Counter)."""
    recs, torn = read_jsonl(fp)
    src = perm_source(cell.wo, sample)
    have, other, invalid, problems = set(), 0, 0, collections.Counter()
    for r in recs:
        c = classify(r, cell, src, sample, condition, model, digest, version, temperature, run)
        if c == "ok":
            if (int(r["row_uid"]), int(r["rep"])) not in have and not r.get("valid"):
                invalid += 1
            have.add((int(r["row_uid"]), int(r["rep"])))
        elif c == "other":
            other += 1
        else:
            problems[c] += 1
    return dict(have=have, other=other, torn=torn, invalid=invalid, problems=problems, n=len(recs))


def problem_text(fp, problems):
    lines = [f"  {fp}"] + [f"      {n} answer(s): {PROBLEMS[k]}" for k, n in sorted(problems.items())]
    return "\n".join(lines)


def stop_on_mismatch(out, run, bad):
    """bad: list of (file, problems Counter)."""
    if not bad:
        return
    manifest(out, run, event="stop_mismatch", files={fp: dict(p) for fp, p in bad})
    sys.exit("STOP. Stored answers do not match the current package:\n"
             + "\n".join(problem_text(fp, p) for fp, p in bad)
             + "\nNothing was sent to the model. Do not delete or edit any file. Put back the package files "
               "(prompts.py, work/) and the model / Ollama version of the first run.")


def verify_backend(be, out, model, run, **context):
    """Model digest and Ollama version against the lock.  Stops on a change (and notes it in the manifest)."""
    try:
        return check_digest(be, out, model), check_version(be, out, model)
    except SystemExit as e:
        manifest(out, run, event="stop_identity", model=model, error=str(e), **context)
        raise


def check_placement(be, out, run, model, allow_cpu=False):
    """After the model is loaded: is all of it in GPU memory?  A model that sits partly in main memory runs
    several times slower and would falsify the timing that decides the plan, so the run stops (unless --allow-cpu)."""
    pl = be.gpu_placement(model)
    manifest(out, run, event="model_loaded", model=model, placement=pl)
    if not pl or not pl.get("size"):
        if be.name != "mock":
            print(f"    {model}: memory placement unknown (check with: ollama ps)", flush=True)
        return
    size, vram = pl["size"], pl.get("size_vram") or 0
    print(f"    {model}: {size / 1e9:.2f} GB loaded, {100 * vram / size:.0f}% on the GPU", flush=True)
    if vram < size and not allow_cpu:
        sys.exit(f"STOP: {model} IS NOT FULLY ON THE GPU ({100 * vram / size:.0f}% of {size / 1e9:.2f} GB). "
                 f"Close other programs that use the GPU, restart Ollama and run the same command again. "
                 f"(To run anyway: add --allow-cpu.)")


def snapshot_rows(wo):
    """Three fixed rows of the chronic work order: fresh, held and flagged, held and clear."""
    s = wo[wo["in_n1500"] == 1].sort_values("row_uid")
    rows = {"fresh": s[s["k"] == 0].iloc[0], "flagged": s[(s["k"] > 0) & (s["flag_c005"] == 1)].iloc[0],
            "clear": s[(s["k"] > 0) & (s["flag_c005"] == 0) & (s["permflag_n1500"] == 1)].iloc[0]}
    return {k: dict(r.to_dict(), permflag=r["permflag_n1500"]) for k, r in rows.items()}


def check_frozen():
    """Start-up check: the frozen files carry the pinned SHA-256, and the prompts built by prompts.py for the
    snapshot rows equal the pinned snapshot files character for character."""
    C.check_pinned()
    wo, _, cfg = load_cell("greenhouse", "chronic")
    rows = snapshot_rows(wo)
    snap = os.path.join(C.HERE, "tests", "snapshots")
    bad = []
    for name in C.PINNED_SHA256["snapshots"]:
        _, which, cond = name[:-4].split("_")
        with open(os.path.join(snap, name), encoding="utf-8", newline="") as f:
            if prompts.build_prompt(rows[which], cond, cfg) != f.read().replace("\r\n", "\n"):
                bad.append(name)
    if bad:
        sys.exit("STOP. prompts.py does not produce the frozen prompt texts any more (" + ", ".join(bad[:5])
                 + ("..." if len(bad) > 5 else "") + "). Nothing was sent. Restore prompts.py (copy it again from the published package).")
    CX.check_frozen_extra()                          # the added cells (their own pinned files)


def manifest(out, run, **kw):
    fp = os.path.join(out, run, "manifest.jsonl")
    os.makedirs(os.path.dirname(fp), exist_ok=True)
    with open(fp, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(dict(time=now(), **kw), ensure_ascii=False) + "\n")


def one_call(be, model, prompt, cfg, condition, seed, temperature):
    reason = condition == "C3R"
    schema = prompts.answer_schema(cfg, reason=reason)
    t0w, t0 = time.time(), time.perf_counter()
    text, info = be.generate(model, prompt, schema, seed=seed, temperature=temperature,
                             num_predict=C.NUM_PREDICT_REASON if reason else C.NUM_PREDICT)
    wall = time.perf_counter() - t0
    valid, states = prompts.parse_answer(text, cfg, reason=reason)
    if not isinstance(text, str) or text == "":      # only genuine model text is stored
        raise backends.BackendError(f"backend returned no text ({text!r}); nothing is stored for this row")
    return dict(raw=text, valid=bool(valid), states=states, wall_s=wall, t_start=t0w, t_end=t0w + wall, **info)


def cmd_run(a):
    resolve_cut_rule(a.out, a.cut_rule)
    if a.run not in C.PRIORITY:
        sys.exit(f"{a.run} is dropped by the cut rule (see {cut_rule_path(a.out)}).")
    closed = extension_closed(a.out) if a.run == "G-X" else None
    if closed:
        sys.exit(f"G-X was closed on {closed.get('since')} ({extension_closed_path(a.out)}); it is not run any more. "
                 f"Nothing was sent.")
    foreign = [c for c in (a.conditions or []) if c not in C.RUNS[a.run]["conditions"]]
    if foreign:                                      # e.g. C6: mode T is CPU only, no LLM call
        sys.exit(f"{', '.join(foreign)} is not a condition of {a.run} ({', '.join(C.RUNS[a.run]['conditions'])}). "
                 f"Nothing was sent.")
    why = CX.refusal(a.run, a.out, a.backend)        # new cells: switched on for this results folder, D2-P prompts frozen
    if why:
        sys.exit(why + " Nothing was sent.")
    g0 = g0_gate(a)
    with RunLock(a.out):
        try:
            _run(a, g0)
        except backends.BackendError as e:
            manifest(a.out, a.run, event="stop_backend", error=str(e))
            sys.exit(f"STOP: {e}\nNothing was written for the unanswered row. Check that Ollama is running, "
                     f"then run the same command again.")


def g0_gate(a):
    """The cut decision is taken once from the G-0 figures and written into the manifest before
    the first G-1 call.  With a real backend G-1 does not start without a complete G-0 report, and not on
    the full table if the fixed threshold is exceeded.  Returns the G-0 figures for the manifest."""
    fp = os.path.join(a.out, "G-0", "bench.json")
    g0 = None
    if os.path.exists(fp):
        with open(fp, encoding="utf-8") as f:
            b = json.load(f)
        g0 = {k: b.get(k) for k in ("core_hours_measured", "cut_rule_threshold_hours", "cut_rule_triggered", "is_mock",
                                    "g0_complete")}
    if a.run != "G-1" or a.backend == "mock":
        return g0
    if g0 is None or g0["core_hours_measured"] is None or not g0.get("g0_complete"):
        sys.exit("G-1 cannot start: the G-0 report is missing or not complete (all five models, both passes, "
                 "every planned row). Run first: python bench.py , read the report, then start G-1.")
    if g0["cut_rule_triggered"] and not C.CUT_RULE["active"]:
        sys.exit(f"G-1 cannot start on the full table: G-0 projects {g0['core_hours_measured']:.0f} h, more than the "
                 f"fixed limit of {C.CUT_RULE_HOURS:.0f} h. The fixed cut applies. Run: "
                 f"python run_llm.py run G-1 --cut-rule")
    if C.CUT_RULE["active"] and not g0["cut_rule_triggered"]:
        print(f"WARNING: the cut rule is active although G-0 projects {g0['core_hours_measured']:.0f} h "
              f"(limit {C.CUT_RULE_HOURS:.0f} h). This is written into the manifest.", flush=True)
    return g0


def _run(a, g0=None):
    R = C.RUNS[a.run]
    be = backends.make(a.backend, base_url=a.url, timeout=a.timeout)
    models = a.models or R["models"]
    conditions = a.conditions or R["conditions"]
    temperature = R.get("temperature", 0.0)
    use_power = (R.get("power") or a.power) and not a.no_power
    cells = {(ds, rg): Cell(ds, rg, ext=bool(R.get("ext"))) for (ds, rg) in R["cells"]}
    manifest(a.out, a.run, event="start", backend=be.name, backend_version=be.version(), models=models,
             conditions=conditions, temperature=temperature, seed=C.SEED, num_predict=C.NUM_PREDICT, num_ctx=C.NUM_CTX,
             decode_options=C.DECODE_OPTIONS, samples={c: C.run_sample(a.run, c) for c in conditions},
             cut_rule=C.CUT_RULE["active"], g0=g0,
             prompt_version=prompts.PROMPT_VERSION, python=platform.python_version(), platform=platform.platform(),
             workorders={f"{k[0]}/{k[1]}": v.sha for k, v in cells.items()}, limit=a.limit,
             prompt_versions={f"{k[0]}/{k[1]}": v.P.PROMPT_VERSION for k, v in cells.items()})
    # ---- pre-flight (no request is sent before all of this has passed): model digest and Ollama version
    # against the lock, and every stored answer of this invocation against the current package
    ident = {m: verify_backend(be, a.out, m, a.run) for m in models}
    bad = []
    for model in models:
        for (ds, rg), cell in cells.items():
            for cond in conditions:
                fp = jsonl_path(a.out, a.run, ds, rg, model, cond)
                st = check_block(fp, cell, C.run_sample(a.run, cond), cond, model, *ident[model], temperature, a.run)
                if st["problems"]:
                    bad.append((fp, st["problems"]))
    stop_on_mismatch(a.out, a.run, bad)
    total_new = 0
    for model in models:
        digest, version = verify_backend(be, a.out, model, a.run)
        sampler = None
        if use_power:
            pcsv = os.path.join(a.out, a.run, f"power_{C.safe(model)}.csv")
            os.makedirs(os.path.dirname(pcsv), exist_ok=True)
            sampler = energy.PowerSampler(pcsv, source="mock" if be.name == "mock" else "nvidia-smi").start()
            # warm-up call loads the model (not a data row), then an idle window for the baseline power
            be.warmup(model)
            t_a = time.time()
            time.sleep(a.idle_seconds)
            manifest(a.out, a.run, event="idle_window", model=model, t_start=t_a, t_end=time.time(), power_csv=pcsv)
        placement_logged = False
        since_check = 0
        try:
            for (ds, rg), cell in cells.items():
                cfg = cell.cfg
                for rep in range(R["reps"]):
                    seed = C.SEED + (rep if temperature > 0 else 0)
                    for cond in conditions:
                        sample = C.run_sample(a.run, cond)
                        rows = sample_rows(cell.wo, sample)
                        if a.limit:
                            rows = rows.head(a.limit)
                        fp = jsonl_path(a.out, a.run, ds, rg, model, cond)
                        # start of the block: digest, Ollama version and every stored answer are checked again
                        digest, version = verify_backend(be, a.out, model, a.run)
                        st = check_block(fp, cell, sample, cond, model, digest, version, temperature, a.run)
                        stop_on_mismatch(a.out, a.run, [(fp, st["problems"])] if st["problems"] else [])
                        have, bad_lines = st["have"], st["torn"]
                        pending = [r for r in rows.to_dict("records") if (int(r["row_uid"]), rep) not in have]
                        print(f"[{a.run}] {model} {ds}/{rg} {cond} rep {rep}: {len(rows) - len(pending)} done, "
                              f"{len(pending)} to ask" + (f", {bad_lines} torn line(s) ignored" if bad_lines else "")
                              + (f", {st['other']} answer(s) of another sample kept and not used" if st["other"] else ""),
                              flush=True)
                        if not pending:
                            continue
                        t_blk = time.time()
                        req_sha = request_sha(cfg, cond, temperature)
                        with open_append(fp) as f:
                            for i, row in enumerate(pending, 1):
                                prompt = cell.P.build_prompt(row, cond, cfg)
                                res = one_call(be, model, prompt, cfg, cond, seed, temperature)
                                # The server may have been replaced by another version while this block runs (the
                                # retries bridge a restart).  So the version and the digest are read again after every
                                # call (CHECK_EVERY = 1), BEFORE the answer is stored, and the record carries the values
                                # read for this call; on a change the run stops and this answer is not stored.
                                since_check += 1
                                if res.get("attempts", 1) > 1 or since_check >= C.CHECK_EVERY:
                                    digest, version = verify_backend(be, a.out, model, a.run, file=fp,
                                                                     answers_stored_since_last_check=since_check - 1)
                                    since_check = 0
                                rec = dict(run=a.run, dataset=ds, regime=rg, model=model, model_digest=digest,
                                           backend=be.name, backend_version=version, workorder_sha256=cell.sha,
                                           request_sha=req_sha,
                                           condition=cond, row_uid=int(row["row_uid"]), rep=rep,
                                           seed=seed, temperature=temperature, shown_flag=cell.P.flag_for(row, cond),
                                           prompt_sha=prompts.prompt_sha(prompt), prompt_chars=len(prompt),
                                           prompt_version=cell.P.PROMPT_VERSION, **res)
                                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                f.flush()
                                total_new += 1
                                if not placement_logged:
                                    placement_logged = True
                                    check_placement(be, a.out, a.run, model, a.allow_cpu)
                                if i % 100 == 0 or i == len(pending):
                                    el = time.time() - t_blk
                                    print(f"    {i}/{len(pending)}  {el / i:.2f} s/call  "
                                          f"remaining in block {el / i * (len(pending) - i) / 60:.1f} min", flush=True)
        finally:
            if sampler:
                sampler.stop()
                if sampler.error:
                    manifest(a.out, a.run, event="power_sampler_error", model=model, error=sampler.error)
        be.unload(model)
    manifest(a.out, a.run, event="end", new_calls=total_new)
    print(f"[{a.run}] finished this invocation: {total_new} new calls.")
    cmd_status(a, only=a.run, resolved=True)


def cmd_status(a, only=None, resolved=False):
    if not resolved:
        resolve_cut_rule(a.out, getattr(a, "cut_rule", False), write=False)
    for run in ([only] if only else C.PRIORITY):
        R = C.RUNS[run]
        if run in CX.EXTRA_RUNS and not CX.enabled(a.out):
            print(f"{run:5s}  switched off for this results folder (added cell; "
                  f"switch on: python run_all.py --extra-cells)")
            continue
        if run == "G-0":
            fp = os.path.join(a.out, "G-0", "bench.json")
            print(f"G-0    {'bench.json present' if os.path.exists(fp) else 'not done (python bench.py)'}")
            continue
        done = exp = invalid = other = 0
        missing = False
        bad = []
        temperature = R.get("temperature", 0.0)
        for (ds, rg) in R["cells"]:
            try:
                cell = Cell(ds, rg, ext=bool(R.get("ext")))
            except FileNotFoundError:
                missing = True
                continue
            for model in R["models"]:
                for cond in R["conditions"]:
                    sample = C.run_sample(run, cond)
                    uids = {int(u) for u in cell.wo.loc[cell.wo["in_" + sample] == 1, "row_uid"]}
                    exp += len(uids) * R["reps"]
                    fp = jsonl_path(a.out, run, ds, rg, model, cond)
                    recs, _ = read_jsonl(fp)
                    if not recs:
                        continue
                    digest, version = expected_identity(a.out, recs[0].get("backend"), model)
                    st = check_block(fp, cell, sample, cond, model, digest, version, temperature, run)
                    done += sum(1 for (u, rp) in st["have"] if u in uids and rp < R["reps"])
                    invalid += st["invalid"]
                    other += st["other"]
                    if st["problems"]:
                        bad.append((fp, st["problems"]))
        n_bad = sum(sum(p.values()) for _, p in bad)
        if bad:
            tag = f"MISMATCH: {n_bad} stored answer(s) do not match the current package - NOT complete"
        else:
            tag = "COMPLETE" if (done == exp and exp > 0 and not missing) else ""
        note = "  [work order missing for some cells]" if missing else ""
        note += "  [closed, not run any more]" if run == "G-X" and extension_closed(a.out) else ""
        note += f"  [{other} answer(s) of another sample kept, not counted]" if other else ""
        print(f"{run:5s}  {done:7d} / {exp:7d} calls  invalid {invalid:5d}  {tag}{note}")
        for fp, p in bad:
            print(problem_text(fp, p))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("lock", "run", "status"):
        p = sub.add_parser(name)
        p.add_argument("--backend", default="ollama", choices=["ollama", "mock"])
        p.add_argument("--url", default=os.environ.get("OLLAMA_HOST_URL", "http://localhost:11434"))
        p.add_argument("--out", default=C.OUT_DIR)
        p.add_argument("--models", nargs="+")
        if name == "lock":
            p.add_argument("--force", action="store_true")
        else:
            p.add_argument("--cut-rule", action="store_true",
                           help="fixed cut: G-1 on the n1500 sample, G-3b dropped (remembered in the results folder)")
        if name == "run":
            p.add_argument("run", choices=[r for r in C.RUNS if r != "G-0"])
            p.add_argument("--conditions", nargs="+")
            p.add_argument("--limit", type=int, default=0, help="first N rows only (smoke test)")
            p.add_argument("--timeout", type=float, default=300)
            p.add_argument("--power", action="store_true")
            p.add_argument("--no-power", action="store_true")
            p.add_argument("--idle-seconds", type=float, default=30.0)
            p.add_argument("--allow-cpu", action="store_true", help="do not stop when a model is not fully on the GPU")
    a = ap.parse_args()
    check_frozen()
    {"lock": cmd_lock, "run": cmd_run, "status": cmd_status}[a.cmd](a)


if __name__ == "__main__":
    main()
