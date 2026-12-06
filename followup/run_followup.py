"""run_followup.py - the follow-up runs, unattended and resumable, in the fixed order of cells_followup.BLOCKS.

    python run_followup.py check       # frozen package, follow-up work files, model locks
    python run_followup.py hours       # planned calls and hours of every block
    python run_followup.py pull        # disk tier (once), then pull the follow-up tags (never one of the five locked tags)
    python run_followup.py lock        # write results_followup/models.lock.json (five locked tags + follow-up tags)
    python run_followup.py run         # smoke test and selection (F-0), then every block in order, then score and pack
    python run_followup.py status      # what is done, hours left, end time, hard stop
    python run_followup.py close       # close the follow-up as it stands (recorded once, one way)
    python run_followup.py score       # scoring (only when every block is complete or the follow-up is closed)
    python run_followup.py pack        # one zip with the follow-up results
    python run_followup.py main-state  # has the main study ended, and is it complete and packed? (lists what is missing)

Every request goes through run_llm.py of the frozen package (one request at a time, temperature 0, fixed seed, the
pinned request options and answer schema, every stored answer checked against work order, prompt, request settings,
model digest and Ollama version; append-only answer files, resume after any stop).  Answers go to results_followup/
(next to results/ of the main study, which is only read).  A process that sends requests holds the write lock of
results/ and of results_followup/.  The five locked tags of the main study are never pulled; their digest and Ollama
version must be equal in both lock files and on the server before every block and after every pull.
"""
import argparse
import collections
import hashlib
import contextlib
import datetime
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import zipfile

import cells_followup as F
import config as C

import numpy as np

import backends
import run_llm as RL

EXIT_NO_FIT = 4          # a block with the fit rule does not fit before the hard stop
EXIT_HARD_STOP = 5       # the hard stop has passed
PULL_ATTEMPTS = 3        # attempts per tag; waits of PULL_WAIT_S x 1, x 2 between them
PULL_WAIT_S = 60.0
SMOKE_RUN = "F-0"
NO_ANSWER_TEXT = "NO_USABLE_ANSWER"     # raw text of a row whose request gave no usable answer (stored invalid)
OUTAGE_ROWS = 20                        # this many rows in a row without a usable answer count as an outage
WRITING_COMMANDS = ("run", "close", "pull", "lock")


class Outage(Exception):
    """The model server does not answer (as opposed to answering with other digests or another version)."""


def say(msg=""):
    print(msg, flush=True)


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


# ----------------------------------------------------------------------------- locks and identity
@contextlib.contextmanager
def hold_locks(a, followup=True):
    """Write locks of the main results folder and of the follow-up results folder (one writing process each).
    followup=False: the lock of results_followup/ is taken by run_llm.py itself in the same process."""
    if not os.path.isdir(a.main_out):
        if a.backend != "mock":
            sys.exit(f"The results folder of the main study was not found ({a.main_out}). Nothing was sent.")
        os.makedirs(a.main_out, exist_ok=True)
    with RL.RunLock(a.main_out), (RL.RunLock(a.out) if followup else contextlib.nullcontext()):
        yield


def server_down(be):
    return str(be.version()).startswith("unknown")


def server_digests(be, tags):
    out = {}
    for t in tags:
        try:
            out[t] = be.digest(t)
        except backends.BackendError as e:
            if server_down(be):
                raise Outage(str(e))
            out[t] = f"missing ({e})"
    return out


def mock_refusal(out, main_out):
    """None if the mock backend may write into these folders, else the reason: never the default folders and never
    inside the package, the follow-up folder or a repository clone (mock answers are not data)."""
    out, main_out = os.path.abspath(out), os.path.abspath(main_out)
    if out == os.path.abspath(F.OUT_DIR) or main_out == os.path.abspath(F.MAIN_OUT_DIR):
        return "the mock backend never writes into the default results folders; give --out and --main-out elsewhere"
    roots = [F.RUNNER, F.HERE, os.path.abspath(F.OUT_DIR)]
    d = F.HERE
    while d and d != os.path.dirname(d):
        if os.path.isdir(os.path.join(d, ".git")):
            roots.append(d)
            break
        d = os.path.dirname(d)
    for r in roots:
        for p in (out, main_out):
            if os.path.commonpath([p, r]) == r:
                return f"the mock backend never writes inside {r} ({p})"
    if os.path.exists(F.lock_path(out)):
        return f"{out} holds a model lock of a real server; the mock backend does not write there"
    return None


def wait_for_server(a, be, where):
    """Waits out an outage of the model server (outage retries), then returns; stops if it stays down."""
    for attempt in range(a.outage_retries + 1):
        if not server_down(be):
            return
        if attempt == a.outage_retries:
            break
        say(f"[{stamp()}] {where}: the model server gives no answer. Waiting {a.outage_wait:.0f} s, then trying again "
            f"({attempt + 1} of {a.outage_retries}).")
        time.sleep(a.outage_wait)
    raise Outage("the model server gives no answer")


def identity_ok(a, be, where):
    """check_identity that waits out an outage; only a reachable server with other digests or another version stops."""
    if a.backend == "mock":
        return
    for attempt in range(a.outage_retries + 1):
        try:
            wait_for_server(a, be, where)
            check_identity(a, be, where)
            return
        except Outage:
            if attempt == a.outage_retries:
                sys.exit(f"[{stamp()}] STOPPED ({where}): the model server gave no answer after {a.outage_retries} "
                         f"waits. Nothing is lost; run the same command again when the server is up.")
            time.sleep(a.outage_wait)


def check_identity(a, be=None, where="before the block"):
    """The five locked tags: equal digest and Ollama version in results/models.lock.json and in
    results_followup/models.lock.json, and (with a server object) the server still has these digests."""
    if a.backend == "mock":
        return
    main = F.read_json(RL.lock_path(a.main_out))
    fu = F.read_json(F.lock_path(a.out))
    if main is None:
        sys.exit(f"STOP ({where}): {RL.lock_path(a.main_out)} not found. Nothing was sent.")
    bad = []
    for t in F.LOCKED_TAGS:
        if t not in main:
            bad.append(f"{t}: not in the lock of the main study")
            continue
        if fu is not None:
            e = fu.get(t)
            if e is None or e.get("digest") != main[t].get("digest") or e.get("ollama") != main[t].get("ollama"):
                bad.append(f"{t}: digest or Ollama version differs between the two lock files")
    if be is not None:
        if server_down(be):
            raise Outage("the model server gives no answer")
        for t, dg in server_digests(be, [t for t in F.LOCKED_TAGS if t in main]).items():
            if dg != main[t]["digest"]:
                bad.append(f"{t}: the server has {dg}, the main study was locked with {main[t]['digest']}")
        ver = be.version()
        if any(main[t].get("ollama") != ver for t in F.LOCKED_TAGS if t in main):
            bad.append(f"the Ollama version is now {ver}, the main study was locked with "
                       f"{sorted({main[t].get('ollama') for t in main})}")
    if bad:
        sys.exit(f"STOP ({where}). The locked models of the main study are not as they were locked:\n  "
                 + "\n  ".join(bad) + "\nNothing was sent. Do not pull or update anything; restore the locked versions.")


def free_gib(paths):
    """Free space in whole GiB (rounded down), the smallest over the given folders (or their nearest existing parent)."""
    vals = []
    for p in paths:
        p = os.path.expanduser(p)
        while p and not os.path.exists(p):
            p = os.path.dirname(p)
        if p:
            vals.append(shutil.disk_usage(p).free // 2 ** 30)
    return int(min(vals)) if vals else 0


def disk_tier(out):
    """The disk tier recorded for this results folder, or None."""
    return F.read_json(F.tier_path(out))


def active_tags(out):
    """The follow-up tags of the recorded disk tier (all tags before a tier is recorded)."""
    t = disk_tier(out)
    return F.pull_tags(t["cut"] if t else ())


def decide_tier(a):
    """Decides the disk tier once (the first tier whose new tags + the margin fit in the free space) and records it,
    with a manifest event, before the first pull.  Below the last tier the follow-up does not start."""
    old = disk_tier(a.out)
    if old:
        say(f"disk tier (recorded {old['time']}): {old['name']}; free {old['free_gib']} GiB, needed {old['required_gb']} GB")
        return old
    gib = free_gib([F.RUNNER] + ollama_model_dirs())
    t = F.choose_tier(gib)
    if t is None:
        sys.exit(f"STOP: {gib} GiB free; the smallest disk tier needs {F.tier_requirement(F.DISK_TIERS[-1][1]):.1f} GB. "
                 f"The follow-up does not start. Nothing was pulled.")
    t.update(time=F.now(), tiers=[dict(name=n, cut=c, required_gb=round(F.tier_requirement(c), 1)) for n, c in F.DISK_TIERS])
    os.makedirs(a.out, exist_ok=True)
    write_once(F.tier_path(a.out), t)
    RL.manifest(a.out, SMOKE_RUN, event="disk_tier", **{k: v for k, v in t.items() if k != "time"})
    say(f"disk tier: {t['name']} ({gib} GiB free, needed {t['required_gb']} GB)"
        + ("; not run, disk: " + ", ".join(t["cut"]) if t["cut"] else ""))
    return t


def ollama_model_dirs():
    return [d for d in (os.environ.get("OLLAMA_MODELS"), "/usr/share/ollama/.ollama/models", "~/.ollama/models") if d]


# ----------------------------------------------------------------------------- pull and lock
def refuse_pull(tag, cut=()):
    """None if the tag may be pulled, else the reason.  Only the full tags of the follow-up list; never a locked tag;
    never a tag left out by the disk tier."""
    if F.is_locked_tag(tag):
        return f"{tag} is one of the five locked tags of the main study; it is never pulled again"
    if tag not in F.pull_tags():
        return f"{tag} is not a tag of the follow-up list"
    if tag in cut:
        return f"{tag} is left out by the disk tier"
    return None


def missing_tags(a, be, tags=None):
    """The follow-up tags that are not on the server with their library id (in the order of the list)."""
    out = []
    for t in (tags or active_tags(a.out)):
        try:
            dg = be.digest(t)
        except backends.BackendError:
            dg = None
        if dg is None or F.library_id(dg) != F.TAGS[t][0]:
            out.append(t)
    return out


def accepted_path(out):
    return os.path.join(out, "pull_accepted.json")


def accepted(out):
    """Tags that could not be pulled (or have another library id), recorded once by the pull step: tag -> cause."""
    return (F.read_json(accepted_path(out)) or {}).get("tags", {})


def cmd_pull(a, runner=subprocess.run):
    """Pulls the follow-up tags that are missing (PULL_ATTEMPTS attempts each), only after the main study has ended and
    is complete and packed.  A tag still missing or with another library id afterwards is recorded once, with its
    cause, in results_followup/pull_accepted.json (one way); in the selection it is a cause of that model only
    (fallback where the slot has one, otherwise not run).  A change of a locked tag of the main study stops."""
    be = backends.make(a.backend, base_url=a.url)
    cut = (disk_tier(a.out) or {}).get("cut", [])
    tags = a.tags or active_tags(a.out)
    for t in tags:
        why = refuse_pull(t, cut)
        if why:
            sys.exit(f"STOP: {why}. Nothing was pulled.")
    fu_lock = F.read_json(F.lock_path(a.out)) or {}
    have = [t for t in tags if t in fu_lock]
    if a.backend != "mock" and server_down(be):
        sys.exit("Ollama does not answer. Start Ollama first. Nothing was pulled.")
    if a.backend != "mock" and not getattr(a, "missing", False):
        why = main_ready(a)
        if why:
            sys.exit("No pull while the main study has not ended, or is not complete and packed:\n  "
                     + "\n  ".join(why) + "\nNothing was pulled.")
    todo = missing_tags(a, be, [t for t in tags if t not in fu_lock and t not in accepted(a.out)])
    if getattr(a, "missing", False):
        if todo:
            print("\n".join(todo))
        return
    if have:
        say("already locked for the follow-up (never pulled again): " + ", ".join(have))
    tier = decide_tier(a)
    if not a.tags:
        tags = [t for t in F.pull_tags(tier["cut"])]
        todo = missing_tags(a, be, [t for t in tags if t not in fu_lock and t not in accepted(a.out)])
    else:
        todo = [t for t in todo if t not in tier["cut"]]
    if not todo:
        say("every follow-up tag of the tier is on the server; nothing to pull")
    rep_fp = os.path.join(a.out, "pull_report.json")
    os.makedirs(a.out, exist_ok=True)
    report = F.read_json(rep_fp, {})
    with hold_locks(a):
        identity_ok(a, be, "before the pulls")
        for t in todo:
            rc, dg = 1, None
            for attempt in range(1, PULL_ATTEMPTS + 1):
                say(f"[{stamp()}] pulling {t} (attempt {attempt} of {PULL_ATTEMPTS}) ...")
                rc = runner(["ollama", "pull", t]).returncode
                identity_ok(a, be, f"after pulling {t}")
                dg = None if missing_tags(a, be, [t]) else be.digest(t)
                if rc == 0 and dg is not None:
                    break
                if attempt < PULL_ATTEMPTS:
                    time.sleep(PULL_WAIT_S * attempt)
            report[t] = dict(time=F.now(), returncode=rc, digest=dg, library_id_expected=F.TAGS[t][0],
                             id_ok=dg is not None, attempts=attempt)
            say(f"    {t}: " + ("ok" if dg is not None else "PULL FAILED or 12-hex id differs"))
            with open(rep_fp, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=1)
    say(f"pull report: {rep_fp}")
    left = missing_tags(a, be, [t for t in tags if t not in fu_lock and t not in accepted(a.out)])
    if left:
        causes = {}
        for t in left:
            try:
                dg = be.digest(t)
            except backends.BackendError:
                dg = None
            causes[t] = "pull failed" if dg is None else f"12-hex id {F.library_id(dg)} differs from {F.TAGS[t][0]}"
        old = F.read_json(accepted_path(a.out))
        if old is not None:
            sys.exit("STOP: these follow-up tags are missing or have another library id, and the acceptance record "
                     f"{accepted_path(a.out)} (written once, earlier) does not list them:\n  "
                     + "\n  ".join(f"{t}: {c}" for t, c in causes.items()) + "\nNothing more was changed.")
        write_once(accepted_path(a.out), dict(time=F.now(), tags=causes,
                                               rule="each listed tag is a cause of its model in the selection "
                                                    "(fallback where the slot has one, otherwise not run)"))
        RL.manifest(a.out, SMOKE_RUN, event="pull_accepted", tags=causes)
        say("These follow-up tags are missing or have another library id after every attempt; this is recorded once "
            f"({accepted_path(a.out)}) and each is a cause of its model in the selection:\n  "
            + "\n  ".join(f"{t}: {c}" for t, c in causes.items()))


def cmd_lock(a):
    """results_followup/models.lock.json: the five locked tags copied from the main lock (after checking the server
    still has them), and every follow-up tag that is on the server (digest, details, Ollama version)."""
    be = backends.make(a.backend, base_url=a.url)
    main = F.read_json(RL.lock_path(a.main_out))
    if main is None:
        sys.exit(f"{RL.lock_path(a.main_out)} not found. The follow-up needs the lock of the main study.")
    ver = be.version()
    if str(ver).startswith("unknown"):
        sys.exit(f"Ollama does not answer ({ver}). Start Ollama first.")
    with hold_locks(a):
        check_identity(a, be, "lock")
        lp = F.lock_path(a.out)
        lock = F.read_json(lp, {})
        for t in F.LOCKED_TAGS:
            if t in lock and lock[t] != main[t]:
                sys.exit(f"{t}: the follow-up lock differs from the main lock. Stop.")
            lock[t] = main[t]
        for t in active_tags(a.out):
            try:
                dg = be.digest(t)
            except backends.BackendError:
                say(f"{t:38s} not on the server (not locked)")
                continue
            if t in lock and lock[t]["digest"] != dg:
                sys.exit(f"{t}: digest {dg} differs from the locked {lock[t]['digest']}. Stop.")
            if t not in lock:
                lock[t] = dict(digest=dg, details=be.details(t), locked_at=F.now(), ollama=ver)
            say(f"{t:38s} {dg}" + ("" if F.library_id(dg) == F.TAGS[t][0] else
                                   f"   12-hex id differs from {F.TAGS[t][0]}"))
        with open(lp, "w", encoding="utf-8") as f:
            json.dump(lock, f, indent=1)
        say(f"written: {lp}")
        say("default system text and template of every follow-up tag (no system text is sent):")
        for t in active_tags(a.out):
            d = (lock.get(t) or {}).get("details") or {}
            if t in lock:
                tpl = d.get("template") or ""
                say(f"  {t:38s} quantization {d.get('quantization_level')}; system text {d.get('system')!r}; template "
                    f"{len(tpl)} characters, SHA-256 {hashlib.sha256(tpl.encode()).hexdigest()[:16]}")
        builds = build_details(main, lock)
        with open(os.path.join(a.out, "family_builds.json"), "w", encoding="utf-8") as f:
            json.dump(builds, f, indent=1)
        say("larger family members next to their small member (quantization; template and default system text equal?):")
        for b in builds:
            if b["locked"]:
                say(f"  {b['model']:38s} {str(b['quantization']):8s} vs {b['small_member']:20s} "
                    f"{str(b['quantization_small']):8s} template {'equal' if b['template_equal'] else 'DIFFERS'}, "
                    f"system text {'equal' if b['system_equal'] else 'DIFFERS'}")
        check_identity(a, be, "after the lock")


def build_details(main, lock):
    """Quantization, template and default system text of every larger family member next to its small member."""
    rows = []
    for t, base in F.SCALE_SMALL.items():
        d4 = (main.get(base) or {}).get("details") or {}
        d = (lock.get(t) or {}).get("details") or {}
        rows.append(dict(model=t, small_member=base, locked=t in lock,
                         quantization=d.get("quantization_level"), quantization_small=d4.get("quantization_level"),
                         template_equal=d.get("template") == d4.get("template"),
                         system_equal=d.get("system") == d4.get("system"),
                         template=d.get("template"), template_small=d4.get("template"),
                         system=d.get("system"), system_small=d4.get("system")))
    return rows


# ----------------------------------------------------------------------------- progress
_CELLS = {}


def cell(ds, rg):
    if (ds, rg) not in _CELLS:
        _CELLS[(ds, rg)] = RL.Cell(ds, rg)
    return _CELLS[(ds, rg)]


_FILE_CACHE = {}


def file_key(fp):
    try:
        st = os.stat(fp)
    except OSError:
        return None
    return (st.st_size, st.st_mtime_ns)


def stored_answers(out, fp, c, run, sample, cond, model, uids, reps):
    """Answers of one file that count for the block, each checked against the current package
    (run_llm.check_block).  Cached per file state, so that the status table re-reads only files that changed."""
    key = file_key(fp)
    if key is None:
        return 0
    if fp in _FILE_CACHE and _FILE_CACHE[fp][0] == key:
        return _FILE_CACHE[fp][1]
    recs, _ = RL.read_jsonl(fp)
    d = 0
    if recs:
        digest, version = RL.expected_identity(out, recs[0].get("backend"), model)
        st = RL.check_block(fp, c, sample, cond, model, digest, version, 0.0, run)
        d = sum(1 for (u, rp) in st["have"] if u in uids and rp < reps)
    _FILE_CACHE[fp] = (key, d)
    return d


def block_progress(out, run, selection=None):
    """(answers stored and valid for the current package, planned answers, per-model remaining calls)."""
    B = F.BLOCK[run]
    models = smoked_models(out) if B.get("smoke") else F.block_models(run, out, selection)
    done = exp = 0
    left = collections.Counter()
    for (ds, rg) in B["cells"]:
        c = cell(ds, rg)
        for model in models:
            for cond in B["conditions"]:
                sample = C.run_sample(run, cond)
                uids = {int(u) for u in c.wo.loc[c.wo["in_" + sample] == 1, "row_uid"]}
                e = len(uids) * B["reps"]
                fp = RL.jsonl_path(out, run, ds, rg, model, cond)
                d = stored_answers(out, fp, c, run, sample, cond, model, uids, B["reps"])
                exp += e
                done += d
                left[model] += e - d
    return done, exp, left


def block_complete(out, run, selection=None):
    if F.BLOCK[run].get("smoke"):
        return F.read_selection(out) is not None
    done, exp, _ = block_progress(out, run, selection)
    return done == exp


def measured_medians(out):
    """Median seconds per call of every model, from all answers stored in the follow-up results folder."""
    walls = collections.defaultdict(list)
    for run in F.ORDER:
        rd = os.path.join(out, run)
        if not os.path.isdir(rd):
            continue
        for root, _, files in os.walk(rd):
            for f in files:
                if f.endswith(".jsonl") and f != "manifest.jsonl":
                    fp = os.path.join(root, f)
                    key = file_key(fp)
                    if ("wall", fp) not in _FILE_CACHE or _FILE_CACHE[("wall", fp)][0] != key:
                        _FILE_CACHE[("wall", fp)] = (key, [(r.get("model"), float(r["wall_s"]))
                                                            for r in RL.read_jsonl(fp)[0] if r.get("wall_s") is not None])
                    for m, w in _FILE_CACHE[("wall", fp)][1]:
                        walls[m].append(w)
    return {m: float(np.median(v)) for m, v in walls.items() if v}


def seconds_per_call(model, medians):
    """SAFETY x the median measured so far (the planning speed if the model has no answer yet)."""
    return F.SAFETY * medians.get(model, F.plan_seconds(model))


def hard_stop():
    if not F.HARD_STOP_UTC:
        return None
    t = datetime.datetime.fromisoformat(str(F.HARD_STOP_UTC).replace("Z", "+00:00"))
    return t if t.tzinfo else t.replace(tzinfo=datetime.timezone.utc)


def fit(out, run, medians=None, now=None, selection=None):
    """(fits, seconds needed, seconds left) of the rest of a block at SAFETY x the median measured so far."""
    medians = measured_medians(out) if medians is None else medians
    _, _, left = block_progress(out, run, selection)
    need = sum(n * seconds_per_call(m, medians) for m, n in left.items())
    hs = hard_stop()
    if hs is None:
        return True, need, None
    rest = (hs - (now or datetime.datetime.now(datetime.timezone.utc))).total_seconds()
    return need <= rest, need, rest


# ----------------------------------------------------------------------------- smoke test and selection
def smoked_models(out):
    """The tags of F-0 that have answers or a recorded stop (the planned ones before any answer)."""
    sel = F.read_selection(out)
    if sel:
        return list(sel.get("smoked", []))
    cut = (disk_tier(out) or {}).get("cut", [])
    base = [p for p, _ in F.SLOTS.values()] + [t for t in F.SCALE1 + F.SCALE2 if t not in cut]
    fb = [f for _, f in F.SLOTS.values() if f and (os.path.isdir(os.path.join(out, SMOKE_RUN, "greenhouse_chronic",
                                                                               C.safe(f))) or stop_reason(out, f))]
    return base + fb


def manifest_events(out, run):
    recs, _ = RL.read_jsonl(os.path.join(out, run, "manifest.jsonl"))
    return recs


def stop_reason(out, model):
    for e in manifest_events(out, SMOKE_RUN):
        if e.get("event") == "smoke_stop" and e.get("model") == model:
            return e.get("reason")
    return None


def smoke_decision(a, model):
    """dict(decided, ok, reasons, stats) of one tag under the replacement rule (cells_followup.SMOKE)."""
    reasons = []
    acc = accepted(a.out)
    if model in acc:
        return dict(decided=True, ok=False, reasons=[acc[model]], stats=None)
    if a.backend != "mock":
        lock = F.read_json(F.lock_path(a.out), {})
        pull = (F.read_json(os.path.join(a.out, "pull_report.json"), {}) or {}).get(model)
        if model not in lock:
            reasons.append("pull failed or the tag is not on the server" + (f" (pull: {pull})" if pull else ""))
        elif F.library_id(lock[model]["digest"]) != F.TAGS[model][0]:
            reasons.append(f"12-hex id {F.library_id(lock[model]['digest'])} differs from {F.TAGS[model][0]}")
    if reasons:
        return dict(decided=True, ok=False, reasons=reasons, stats=None)
    stop = stop_reason(a.out, model)
    if stop:
        reasons.append(f"the smoke run stopped: {stop}")
    for e in manifest_events(a.out, SMOKE_RUN):
        pl = e.get("placement") or {}
        if e.get("event") == "model_loaded" and e.get("model") == model and pl.get("size") and \
                (pl.get("size_vram") or 0) < pl["size"]:
            reasons.append(f"not fully on the GPU ({100 * (pl.get('size_vram') or 0) / pl['size']:.0f}%)")
            break
    B = F.BLOCK[SMOKE_RUN]
    recs = []
    for cond in B["conditions"]:
        recs += RL.read_jsonl(RL.jsonl_path(a.out, SMOKE_RUN, *B["cells"][0], model, cond))[0]
    n_rows = F.sample_rows_n(*B["cells"][0], B["sample"])
    want = n_rows * len(B["conditions"]) * B["reps"]
    keys = {(r["row_uid"], r["condition"], r["rep"]) for r in recs}
    stats = None
    if recs:
        by = collections.defaultdict(dict)
        for r in recs:
            by[(r["row_uid"], r["condition"])][r["rep"]] = r
        pairs = [v for v in by.values() if 0 in v and 1 in v]
        inv = sum(not r["valid"] for r in recs)
        stats = dict(n=len(recs), n_planned=want, invalid=inv, invalid_share=inv / len(recs),
                     at_token_cap=sum(r.get("done_reason") == "length" or (r.get("eval_count") or 0) >= F.SMOKE["token_cap"]
                                      for r in recs),
                     median_s=float(np.median([r["wall_s"] for r in recs])),
                     flips_raw=sum(v[0]["raw"] != v[1]["raw"] for v in pairs),
                     flips_states=sum(v[0]["states"] != v[1]["states"] for v in pairs), n_pairs=len(pairs))
        if stats["invalid_share"] > F.SMOKE["max_invalid_share"]:
            reasons.append(f"invalid answers {100 * stats['invalid_share']:.1f}% (more than "
                           f"{100 * F.SMOKE['max_invalid_share']:.0f}%)")
        if stats["at_token_cap"]:
            reasons.append(f"{stats['at_token_cap']} answer(s) stopped at the token cap of {F.SMOKE['token_cap']}")
        cap = F.SMOKE_MEDIAN_CAP[F.smoke_kind(model)]
        if stats["median_s"] > cap:
            reasons.append(f"median {stats['median_s']:.3f} s per call (more than {cap} s)")
        if model in F.SCALE_SMALL:
            stats["template_check"] = smoke_token_check(a, model, recs)
        n_fail = sum(bool(r.get("transport_failure")) for r in recs)
        if n_fail:
            reasons.insert(0, f"no usable answer (empty or unfinished) on {n_fail} call(s)")
    if reasons:
        return dict(decided=True, ok=False, reasons=reasons, stats=stats)
    if len(keys) < want:
        return dict(decided=False, ok=None, reasons=[f"smoke test not complete ({len(keys)} of {want})"], stats=stats)
    return dict(decided=True, ok=True, reasons=[], stats=stats)


def smoke_token_check(a, model, recs):
    """Prompt token counts of the smoke answers of a larger family member against those of its small member on the
    same rows and conditions (main study, G-0): rows compared and rows that differ (information; the specified
    check uses every scored answer)."""
    base = F.SCALE_SMALL[model]
    ref = {}
    for r in RL.read_jsonl(os.path.join(a.main_out, "G-0", f"{C.safe(base)}.jsonl"))[0]:
        ref.setdefault((r["row_uid"], r["condition"]), r.get("prompt_eval_count"))
    pairs = [(r.get("prompt_eval_count"), ref[(r["row_uid"], r["condition"])]) for r in recs
             if r.get("rep") == 0 and (r["row_uid"], r["condition"]) in ref]
    return dict(small_member=base, rows_compared=len(pairs), rows_differ=sum(x != y for x, y in pairs))


class HardStop(BaseException):
    """Raised by the timer at HARD_STOP_UTC (not an Exception, so that no handler of the package swallows it)."""


@contextlib.contextmanager
def hard_stop_timer(a):
    """With a real model server, interrupts whatever runs when HARD_STOP_UTC is reached."""
    hs = hard_stop()
    if a.backend == "mock" or hs is None or not hasattr(signal, "setitimer"):
        yield
        return
    left = (hs - datetime.datetime.now(datetime.timezone.utc)).total_seconds()
    if left <= 0:
        raise HardStop()

    def ring(signum, frame):
        raise HardStop()
    old = signal.signal(signal.SIGALRM, ring)
    signal.setitimer(signal.ITIMER_REAL, left)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def last_event(out, run):
    ev = manifest_events(out, run)
    return ev[-1] if ev else {}


class NoAnswer(Exception):
    """A request of the smoke test gave no usable answer while the server is up: the smoke test of the model ends."""


class RowGuard:
    """Wraps the server object that run_llm.py uses.  A request that gives no usable answer after the retries of the
    backend (an empty or unfinished answer, an error body) while the server is up:
      - is written as a manifest event of its block (no_usable_answer), always;
      - in the smoke test (stop_on_failure) ends the smoke test of the model (NoAnswer; nothing is stored);
      - in a scored block becomes an invalid answer (raw text NO_ANSWER_TEXT, transport_failure = true, nothing
        repaired) that is held back (HeldRows) until the next usable answer, which shows that the server works; the
        OUTAGE_ROWS-th such row in a row is treated as an outage of the server: the held rows are dropped (never
        stored, so they are asked again) and RowOutage is raised, which the driver waits out like any outage.
    While the server is down the error is raised as before (an outage)."""

    def __init__(self, inner, out, run, stop_on_failure=False, initial=0):
        self.inner, self.out, self.run, self.stop = inner, out, run, stop_on_failure
        self.consecutive = initial
        self.held = []               # (answer file, line) of rows without a usable answer, not written yet
        self.last_failed = False     # the answer that run_llm.py writes next is such a row

    def __getattr__(self, k):
        return getattr(self.inner, k)

    def generate(self, model, prompt, schema, seed, temperature=0.0, num_predict=C.NUM_PREDICT):
        self.last_failed = False
        try:
            text, info = self.inner.generate(model, prompt, schema, seed, temperature=temperature,
                                             num_predict=num_predict)
            if isinstance(text, str) and text != "":
                self.consecutive = 0
                return text, info
            err = f"empty answer (done_reason = {(info or {}).get('done_reason')!r})"
        except backends.BackendError as e:
            err = str(e)
        if server_down(self.inner):
            raise backends.BackendError(err)
        self.consecutive += 1
        RL.manifest(self.out, self.run, event="no_usable_answer", model=model, error=err[:300],
                    prompt_sha=hashlib.sha256(prompt.encode("utf-8")).hexdigest(), consecutive=self.consecutive)
        if self.stop:
            raise NoAnswer(err)
        if self.consecutive >= OUTAGE_ROWS:
            dropped, self.held = len(self.held), []
            RL.manifest(self.out, self.run, event="outage_rows", model=model, consecutive=self.consecutive,
                        rows_not_stored=dropped + 1)
            raise RowOutage(f"{self.consecutive} requests in a row gave no usable answer ({err[:200]}); "
                            f"these rows are not stored and are asked again")
        self.last_failed = True
        return NO_ANSWER_TEXT, dict(transport_failure=True, error=err[:300], done_reason=None, eval_count=None,
                                    attempts=getattr(self.inner, "retries", 0) + 1)

    def write_held(self, open_file=None):
        """Writes the held rows, in their order, each into its own answer file."""
        for fp, line in self.held:
            if open_file is not None and open_file.fp == fp:
                open_file.f.write(line)
                open_file.f.flush()
            else:
                with RL_OPEN_APPEND(fp) as f:
                    f.write(line)
        self.held = []


class HeldRows:
    """An answer file opened by run_llm.py: a row without a usable answer is held by the RowGuard instead of being
    written; it is written just before the next usable answer (or at the end of the block)."""

    def __init__(self, f, fp, guard):
        self.f, self.fp, self.guard = f, fp, guard

    def write(self, s):
        if self.guard.last_failed:
            self.guard.last_failed = False
            self.guard.held.append((self.fp, s))
            return len(s)
        self.guard.write_held(self)
        return self.f.write(s)

    def flush(self):
        self.f.flush()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.f.close()
        return False


RL_OPEN_APPEND = RL.open_append


class RowOutage(backends.BackendError):
    """OUTAGE_ROWS requests in a row without a usable answer in a scored block: handled as an outage."""


def ask(a, run, models, stop_on_failure=False, initial=0):
    """One block through run_llm.py of the frozen package, in this process (which holds both write locks): the
    same pre-flight check of every stored answer, the same requests, checks after every call and append-only files.
    The server object is wrapped by RowGuard and the answer files by HeldRows; nothing else of the package changes.
    Rows still held when the block ends normally are written; after any other ending they are not stored."""
    ns = argparse.Namespace(run=run, backend=a.backend, url=a.url, timeout=300.0, out=a.out, models=list(models),
                            conditions=None, limit=0, power=False, no_power=True, idle_seconds=0.0, allow_cpu=False,
                            cut_rule=False)
    make = backends.make
    guards = []

    def wrapped(name, **kw):
        guards.append(RowGuard(make(name, **kw), a.out, run, stop_on_failure, initial))
        return guards[-1]
    backends.make = wrapped
    RL.open_append = lambda fp: HeldRows(RL_OPEN_APPEND(fp), fp, guards[-1])
    try:
        RL._run(ns, None)
        for g in guards:
            g.write_held()
    finally:
        backends.make = make
        RL.open_append = RL_OPEN_APPEND


def smoke_one(a, model):
    """Smoke test of one tag.  It ends at the first row without a usable answer and at a model not fully on the GPU;
    both are recorded as the replacement cause (smoke_stop).  An outage of the server is waited out."""
    for attempt in range(a.outage_retries + 1):
        try:
            ask(a, SMOKE_RUN, [model], stop_on_failure=True)
            return
        except NoAnswer as e:
            RL.manifest(a.out, SMOKE_RUN, event="smoke_stop", model=model, reason=f"no usable answer: {e}"[:400])
            say(f"    {model}: a row without a usable answer ({e}); recorded as a replacement cause.")
            return
        except SystemExit:
            ev = last_event(a.out, SMOKE_RUN)
            pl = ev.get("placement") or {}
            if ev.get("event") == "model_loaded" and ev.get("model") == model and pl.get("size") and \
                    (pl.get("size_vram") or 0) < pl["size"]:
                RL.manifest(a.out, SMOKE_RUN, event="smoke_stop", model=model, reason="not fully on the GPU", placement=pl)
                say(f"    {model}: not fully on the GPU; recorded as a replacement cause.")
                return
            raise
        except backends.BackendError as e:          # raised only while the server is down (RowGuard): an outage
            RL.manifest(a.out, SMOKE_RUN, event="stop_backend", error=str(e), model=model)
            if attempt < a.outage_retries:
                say(f"[{stamp()}] the model server gave no answer. Waiting {a.outage_wait:.0f} s, then trying again.")
                time.sleep(a.outage_wait)
                continue
            sys.exit(f"[{stamp()}] STOPPED in the smoke test of {model}: the model server gave no answer. Nothing is "
                     f"lost; run the same command again when the server is up.")


def select(a):
    """Smoke test of every candidate that needs it, then the selection, recorded once in selection.json."""
    old = F.read_selection(a.out)
    if old:
        if old.get("backend") != a.backend:
            sys.exit(f"{F.selection_path(a.out)} was written with the {old.get('backend')} backend; this run uses the "
                     f"{a.backend} backend. A selection made with the mock model is never used for real runs. Nothing "
                     f"was sent.")
        return old
    tier = disk_tier(a.out)
    if a.backend != "mock":
        if tier is None:
            sys.exit("STOP: no disk tier is recorded for this results folder (it is decided by the pull step of the "
                     "installation). Nothing was sent.")
        be = backends.make(a.backend, base_url=a.url)
        identity_ok(a, be, "smoke test")
        lock = F.read_json(F.lock_path(a.out), {})
        acc = accepted(a.out)
        miss = [t for t in active_tags(a.out) if t not in acc and
                (t not in lock or F.library_id(lock[t]["digest"]) != F.TAGS[t][0])]
        miss += [t for t in missing_tags(a, be) if t not in miss and t not in acc]
        if miss:
            sys.exit("STOP: F-0 does not start while a follow-up tag is missing, has another library id or is not in "
                     "results_followup/models.lock.json:\n  " + "\n  ".join(miss)
                     + "\nRun the installation again (pull and lock). Nothing was sent.")
    F.install(a.out)
    cut = (tier or {}).get("cut", [])
    prim = {k: p for k, (p, _) in F.SLOTS.items()}
    scaling = [t for t in F.SCALE1 + F.SCALE2 if t not in cut]
    first = list(prim.values()) + scaling
    for m in first:
        if not smoke_decision(a, m)["decided"]:
            say(f"\n[{stamp()}] F-0 smoke test: {m}")
            identity_ok(a, None if a.backend == "mock" else backends.make(a.backend, base_url=a.url), "smoke test")
            smoke_one(a, m)
    dec = {m: smoke_decision(a, m) for m in first}
    for k, (p, fb) in F.SLOTS.items():
        if not dec[p]["ok"] and fb:
            if not smoke_decision(a, fb)["decided"]:
                say(f"\n[{stamp()}] F-0 smoke test of the fallback of {k}: {fb}")
                smoke_one(a, fb)
            dec[fb] = smoke_decision(a, fb)
    if any(not d["decided"] for d in dec.values()):
        sys.exit("STOP: the smoke test is not complete for: "
                 + ", ".join(m for m, d in dec.items() if not d["decided"]) + ". Run the same command again.")
    slots = {}
    for k, (p, fb) in F.SLOTS.items():
        sel = p if dec[p]["ok"] else (fb if fb and dec[fb]["ok"] else None)
        slots[k] = dict(primary=p, fallback=fb, primary_decision=dec[p],
                        fallback_decision=dec.get(fb) if fb and not dec[p]["ok"] else None, selected=sel)
    scal = {}
    for t in F.SCALE1 + F.SCALE2:
        block = "F-S1" if t in F.SCALE1 else "F-S2"
        if t in cut:
            scal[t] = dict(small_member=F.SCALE_SMALL[t], block=block, run=False, cause="not run, disk", decision=None)
        else:
            d = dec[t]
            scal[t] = dict(small_member=F.SCALE_SMALL[t], block=block, run=bool(d["ok"]),
                           cause=None if d["ok"] else "; ".join(d["reasons"]), decision=d)
    run_list = {m: True for m in [s["selected"] for s in slots.values() if s["selected"]]}
    run_list.update({t: v["run"] for t, v in scal.items()})
    for m in dec:
        run_list.setdefault(m, False)
    sel = dict(recorded=F.now(), backend=a.backend, disk_tier=tier,
               rule=dict(F.SMOKE, median_cap=F.SMOKE_MEDIAN_CAP, causes=[
                   "pull failed", "12-hex id differs from the library id", "not fully on the GPU",
                   "a row without a usable answer (empty or unfinished)",
                   "done_reason length or eval_count at the token cap", "invalid share above the limit",
                   "median seconds per call above the cap of the block"]),
               slots=slots, scaling=scal, models_run=run_list, smoked=list(dec))
    fp = F.selection_path(a.out)
    write_once(fp, sel)
    lsha = F.file_sha(F.lock_path(a.out)) if os.path.exists(F.lock_path(a.out)) else None
    # the record of the selection before the first scored call: SHA-256 of selection.json and of the model lock
    RL.manifest(a.out, SMOKE_RUN, event="selection_recorded", sha256=F.file_sha(fp), models_lock_sha256=lsha)
    print_selection(sel)
    say(f"selection.json SHA-256: {F.file_sha(fp)}   models.lock.json SHA-256: {lsha or '(mock: no lock)'}")
    return sel


def write_once(fp, obj):
    """Writes a one-way record: complete in a temporary file first, then linked to its name (FileExistsError if the
    record exists), so that a crash never leaves a torn record."""
    tmp = f"{fp}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.link(tmp, fp)
    finally:
        os.remove(tmp)


def print_selection(sel):
    say("\nSelection (recorded once):")
    for k, s in sel["slots"].items():
        why = "; ".join(s["primary_decision"]["reasons"]) or "passes"
        say(f"  {k:8s} {s['selected'] or 'EMPTY (not run)':38s} primary {s['primary']}: {why}")
        if s.get("fallback_decision"):
            say(f"  {'':8s} {'':38s} fallback {s['fallback']}: "
                + ("; ".join(s["fallback_decision"]["reasons"]) or "passes"))
    for t, b in sel["scaling"].items():
        say(f"  {b['block']:5s} {t:38s} {'run' if b['run'] else 'NOT RUN'}" + (f": {b['cause']}" if b["cause"] else ""))
    for t, d in [(s["primary"], s["primary_decision"]) for s in sel["slots"].values()] + \
                [(t, b["decision"]) for t, b in sel["scaling"].items() if b["decision"]]:
        st = d.get("stats")
        if st:
            say(f"  flips between the two passes ({t}): raw {st['flips_raw']}/{st['n_pairs']}, "
                f"states {st['flips_states']}/{st['n_pairs']} (information only)")


def refusal(a, run, now=None):
    """None if the block may start now, else (exit code, reason)."""
    if os.path.exists(F.closed_path(a.out)):
        return 2, "the follow-up is closed; no block is run any more"
    sel = F.read_selection(a.out)
    if sel is None:
        return 2, "the selection (F-0) is not recorded yet"
    for r in F.ORDER[1:F.ORDER.index(run)]:
        if not block_complete(a.out, r, sel):
            return 2, f"{r} comes before {run} and is not complete (the order is fixed)"
    if a.backend != "mock":
        hs = hard_stop()
        if hs is None:
            return 2, "HARD_STOP_UTC is not set in cells_followup.py"
        if (now or datetime.datetime.now(datetime.timezone.utc)) >= hs:
            return EXIT_HARD_STOP, f"the hard stop ({hs.isoformat()}) has passed"
        lock = F.read_json(F.lock_path(a.out), {})
        miss = [m for m in F.block_models(run, a.out, sel) if m not in lock]
        if miss:
            return 2, "not in results_followup/models.lock.json: " + ", ".join(miss)
    if F.BLOCK[run].get("fit_rule") and a.backend != "mock":
        ok, need, rest = fit(a.out, run, now=now, selection=sel)
        if not ok:
            return EXIT_NO_FIT, (f"{run} needs about {need / 3600:.1f} h at {F.SAFETY} x the median measured so far, "
                                 f"{rest / 3600:.1f} h are left before the hard stop")
    return None


def run_block(a, run):
    """One block.  Before every attempt: the frozen files and the model identity (an outage of the server is waited
    out; only a reachable server with other digests or another version stops).  A server that stops answering inside
    the block is waited for with the outage retries of run_all.py; every other stop ends the follow-up (nothing is
    lost; the same command resumes)."""
    models = F.block_models(run, a.out)
    if not models:
        say(f"{run}: no model of this block was selected; nothing to ask.")
        return
    initial = 0
    for attempt in range(a.outage_retries + 1):
        RL.check_frozen()
        F.check_frozen_followup()
        identity_ok(a, None if a.backend == "mock" else backends.make(a.backend, base_url=a.url), f"before {run}")
        try:
            ask(a, run, models, initial=initial)
            return
        except backends.BackendError as e:
            # after rows without usable answers the next attempt treats one more such row as the outage again,
            # so that a fault that goes on stores no further rows
            initial = OUTAGE_ROWS - 1 if isinstance(e, RowOutage) else 0
            RL.manifest(a.out, run, event="stop_backend", error=str(e))
            if attempt == a.outage_retries:
                sys.exit(f"[{stamp()}] STOPPED at {run}: the model server gave no answer ({e}). Nothing is lost; run "
                         f"the same command again.")
            say(f"[{stamp()}] {run}: the model server gave no answer ({e}). Waiting {a.outage_wait:.0f} s, then trying "
                f"again ({attempt + 1} of {a.outage_retries}).")
            time.sleep(a.outage_wait)


# ----------------------------------------------------------------------------- the whole follow-up
def cmd_run(a):
    RL.check_frozen()
    F.check_frozen_followup()
    if os.path.exists(F.closed_path(a.out)):
        sys.exit(f"The follow-up was closed ({F.closed_path(a.out)}); nothing is run any more. "
                 f"Scoring: python run_followup.py score")
    if a.backend != "mock":
        if hard_stop() is None:
            sys.exit("HARD_STOP_UTC is not set in cells_followup.py. Nothing was sent.")
        if not os.path.exists(F.lock_path(a.out)):
            sys.exit("results_followup/models.lock.json not found. Run first: python run_followup.py lock")
        why = main_ready(a)
        if why:
            sys.exit("The follow-up starts only after the main study has ended and is complete and packed:\n  "
                     + "\n  ".join(why) + "\nNothing was sent.")
    os.makedirs(a.out, exist_ok=True)
    stopped = None
    with hold_locks(a):
        identity_ok(a, None if a.backend == "mock" else backends.make(a.backend, base_url=a.url), "start")
        say(f"[{stamp()}] follow-up runs; results folder {a.out}")
        try:
            with hard_stop_timer(a):
                sel = select(a)
                F.install(a.out, sel)
                overview(a)
                for run in F.ORDER[1:]:
                    if block_complete(a.out, run, sel):
                        continue
                    why = refusal(a, run)
                    if why:
                        say(f"\n[{stamp()}] {run}: not started. {why[1]}.")
                        stopped = why[1]
                        break
                    say(f"\n[{stamp()}] {run} ({F.BLOCK[run]['note']}): starting.")
                    run_block(a, run)
                    overview(a)
        except HardStop:
            stopped = f"hard stop {hard_stop().isoformat()} reached; the running block was interrupted"
            RL.manifest(a.out, "F-0", event="hard_stop", hard_stop_utc=hard_stop().isoformat())
        except SystemExit as e:
            # any other stop (a model not fully on the GPU, an outage longer than the retries, an identity or
            # mismatch stop): recorded, and what is there is packed; the same command resumes later
            RL.manifest(a.out, SMOKE_RUN, event="followup_stopped", reason=str(e.code)[:600])
            pack(a)
            raise
    if stopped:
        RL.manifest(a.out, SMOKE_RUN, event="followup_stopped", reason=str(stopped))
        say(f"\n[{stamp()}] The follow-up stops here ({stopped}). Blocks not started are reported as not run; an "
            f"incomplete block or seed is never scored. To score what is complete: python run_followup.py close, then "
            f"python run_followup.py score")
        pack(a)
        return
    say(f"\n[{stamp()}] every block is complete.")
    pack(a)                                          # the answers are packed before the scoring, and again after it
    if not a.no_score:
        import score_followup
        score_followup.run(a.out, a.main_out, a.boot)
        pack(a)


def overview(a, header="Follow-up"):
    """Table: answers stored, planned, hours left at SAFETY x the measured median, and the end time."""
    F.install(a.out)
    sel = F.read_selection(a.out)
    med = measured_medians(a.out)
    hs = hard_stop()
    say(f"\n{header}: (hours left at {F.SAFETY} x the median measured so far; planning speed where nothing is measured)")
    say(f"  {'block':6s} {'done':>8s} {'planned':>8s} {'hours left':>11s}  note")
    total = 0.0
    for run in F.ORDER:
        B = F.BLOCK[run]
        done, exp, left = block_progress(a.out, run, sel)
        h = sum(n * seconds_per_call(m, med) for m, n in left.items()) / 3600
        if B.get("smoke"):
            note = "selection recorded" if sel else "smoke test and selection pending"
            if sel:
                h = 0.0
        elif sel is None and B["models"] in ("NEW", "SCALE1", "SCALE2"):
            note = "models known after the selection"
        else:
            note = "complete" if done == exp else ("fit rule" if B.get("fit_rule") else "")
        total += h
        say(f"  {run:6s} {done:8d} {exp:8d} {h:11.2f}  {note}")
    end = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=total)
    say(f"  total left: {total:.1f} h; if nothing interrupts, the last block ends about {end.strftime('%Y-%m-%d %H:%M')} UTC")
    if hs:
        say(f"  hard stop: {hs.strftime('%Y-%m-%d %H:%M')} UTC" + ("" if end <= hs else
                                                                  " - NOT everything fits; blocks are cut in order"))
    if os.path.exists(F.closed_path(a.out)):
        say("  closed: no block is run any more")
    return total


def cmd_status(a):
    RL.check_frozen()
    F.check_frozen_followup()
    overview(a, "Status")


def cmd_hours(a):
    say(f"Planned calls and hours (planning speeds x {F.SAFETY}, plus {F.BLOCK_OVERHEAD_H} h per model and cell, "
        f"{F.BLOCK_OVERHEAD_BIG_H} h for a model file of {F.BIG_GB:g} GB or more outside the smoke test):")
    tot_c = tot_h = 0
    for r in F.plan_table(a.out if os.path.isdir(a.out) else None):
        tot_c += r["calls"]
        tot_h += r["hours"]
        say(f"  {r['run']:6s} {r['calls']:8d} calls {r['hours']:6.2f} h  cumulative {tot_h:6.2f} h  "
            f"models {len(r['models'])}  {r['note']}")
    say(f"  total  {tot_c:8d} calls {tot_h:6.2f} h")


def cmd_close(a):
    fp = F.closed_path(a.out)
    if os.path.exists(fp):
        say(f"already closed: {F.read_json(fp).get('since')} ({fp})")
        return
    F.install(a.out)
    state = {}
    for run in F.ORDER:
        done, exp, _ = block_progress(a.out, run)
        state[run] = dict(answers=done, planned=exp)
    os.makedirs(a.out, exist_ok=True)
    with RL.RunLock(a.out):                          # refused while a run writes into this folder
        write_once(fp, dict(closed=True, since=F.now(), state=state,
                            rule="closed as it stands: incomplete blocks and seeds are never scored (counts only)"))
    say(f"The follow-up is now closed ({fp}). No block is run any more.")


# ----------------------------------------------------------------------------- state of the main study
STUDY_SCRIPTS = {"run_all.py", "run_llm.py", "bench.py", "score.py", "pack_results.py", "energy.py", "run_followup.py",
                 "score_followup.py", "prepare.py", "prepare_extra.py", "prepare_followup.py"}


def is_study_process(argv):
    """True for a Python interpreter that runs a program of the study as its script, not for a shell or terminal
    multiplexer whose command line only mentions one (e.g. the finished tmux instance of the main study)."""
    if not argv or not os.path.basename(argv[0]).startswith("python"):
        return False
    i = 1
    while i < len(argv) and argv[i].startswith("-") and argv[i] != "-":
        if argv[i] in ("-c", "-m"):                  # code or module, not a script file
            return False
        i += 2 if argv[i] in ("-X", "-W", "-Q") else 1
    return i < len(argv) and os.path.basename(argv[i]) in STUDY_SCRIPTS


def study_processes(exclude=()):
    """(pid, command line) of every running program of the study (Linux /proc)."""
    out = []
    for pid in os.listdir("/proc") if os.path.isdir("/proc") else []:
        if not pid.isdigit() or int(pid) in exclude:
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                argv = [x.decode("utf-8", "replace") for x in f.read().split(b"\0") if x]
        except OSError:
            continue
        if is_study_process(argv):
            out.append((int(pid), " ".join(argv)))
    return out


def main_missing(main_out):
    """What the main study still lacks to count as complete and packed: G-0 complete; every run of its table
    complete (G-X complete or closed; the optional G-8 only if it was started; runs without a work order or switched
    off are not planned); results/score/score.json; a results zip newer than score.json.  Empty: complete."""
    import glob
    import run_all as RA
    import cells_extra as CX
    miss = []
    if not os.path.isdir(main_out):
        return [f"the results folder of the main study {main_out} does not exist"]
    was = C.CUT_RULE["active"]
    try:
        with open(os.devnull, "w") as dn, contextlib.redirect_stdout(dn):
            RL.resolve_cut_rule(main_out, False, write=False)
        b = F.read_json(os.path.join(main_out, "G-0", "bench.json")) or {}
        if not b.get("g0_complete"):
            miss.append("G-0 is not complete (results/G-0/bench.json)")
        for run in [r for r in C.PRIORITY if r != "G-0" and not r.startswith("F-")]:
            if run == "G-X" and RL.extension_closed(main_out):
                continue
            if CX.refusal(run, main_out, "ollama"):          # switched off or not allowed: not part of the plan
                continue
            done, exp, ok = RA.run_progress(main_out, run)
            if not ok or (run == "G-8" and done == 0):
                continue
            if done != exp:
                miss.append(f"{run}: {done} of {exp} answers stored")
    finally:
        C.apply_cut_rule(was)
    sc = os.path.join(main_out, "score", "score.json")
    if not os.path.exists(sc):
        miss.append("results/score/score.json is missing (the scoring step has not run)")
    base = os.path.join(os.path.dirname(os.path.abspath(main_out)), os.path.basename(os.path.abspath(main_out)))
    zips = [z for z in glob.glob(base + "_*.zip") if not os.path.exists(sc) or os.path.getmtime(z) >= os.path.getmtime(sc)]
    if not zips:
        miss.append(f"no results zip ({base}_<date>.zip) newer than score.json (the packing step has not run)")
    return miss


def running_reasons():
    procs = study_processes(exclude={os.getpid(), os.getppid()})
    return [f"a program of the study is running: pid {p}: {c[:160]}" for p, c in procs]


def main_ready(a):
    """None if the main study has ended (no program of the study runs), is complete and packed; else the reasons."""
    return (running_reasons() + main_missing(a.main_out)) or None


def cmd_main_state(a):
    """Exit 0 if the main study has ended and is complete and packed (with --processes: only that no program of the
    study runs); else exit 3 with every reason."""
    why = running_reasons() if a.processes else main_ready(a)
    if why:
        say(("A program of the study is running:\n  " if a.processes else
             "The main study has not ended, or is not complete and packed:\n  ") + "\n  ".join(why))
        sys.exit(3)
    say("no program of the study is running" if a.processes else
        "main study: no program of the study running; every planned run complete or closed; scored and packed")


def cmd_check(a):
    RL.check_frozen()
    say("frozen package: pinned files and prompt texts ok")
    F.check_frozen_followup()
    say("follow-up work files: ok")
    for (ds, rg) in F.REAL_CELLS:
        RL.load_cell(ds, rg)
    say(f"{len(F.REAL_CELLS)} work orders of the fresh realisations: SHA-256 equal to their meta files")
    if a.backend != "mock":
        check_identity(a, backends.make(a.backend, base_url=a.url), "check")
        say("locked models: equal in both lock files and on the server")
    say("hard stop: " + (hard_stop().isoformat() if hard_stop() else "NOT SET (HARD_STOP_UTC in cells_followup.py)"))


def pack(a):
    """results_followup_<date>.zip next to the results folder: every file of results_followup, the work manifests
    of the follow-up and the machine description."""
    out = a.out
    info = dict(time=datetime.datetime.now().isoformat(timespec="seconds"))
    for name, cmd in (("ollama_version", ["ollama", "--version"]), ("ollama_list", ["ollama", "list"]),
                      ("nvidia_smi", ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"])):
        try:
            info[name] = subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
        except Exception as e:                       # noqa
            info[name] = f"not available: {e}"
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "machine.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)
    base = os.path.basename(os.path.abspath(out))
    zp = os.path.join(os.path.dirname(os.path.abspath(out)), f"{base}_{datetime.date.today().isoformat()}.zip")
    n = 0
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for root, dirs, files in os.walk(out):
            dirs.sort()
            for f in sorted(files):
                if f == "run.lock":
                    continue
                fp = os.path.join(root, f)
                z.write(fp, os.path.join(base, os.path.relpath(fp, out)))
                n += 1
        for f in sorted(os.listdir(F.WORK_DIR)):
            if f.endswith(".json"):
                z.write(os.path.join(F.WORK_DIR, f), os.path.join("followup_work", f))
        mf = os.path.join(F.HERE, "MANIFEST.sha256")
        if os.path.exists(mf):
            z.write(mf, "followup_work/MANIFEST.sha256")
    say(f"{n} result files -> {zp} ({os.path.getsize(zp) / 1e6:.1f} MB)")
    return zp


def cmd_pack(a):
    pack(a)


def cmd_score(a):
    import score_followup
    score_followup.run(a.out, a.main_out, a.boot)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Follow-up runs of the study (fixed order); resumable.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    cmds = {"check": cmd_check, "hours": cmd_hours, "pull": cmd_pull, "lock": cmd_lock, "run": cmd_run,
            "status": cmd_status, "close": cmd_close, "score": cmd_score, "pack": cmd_pack, "main-state": cmd_main_state}
    for name in cmds:
        p = sub.add_parser(name)
        p.add_argument("--backend", default="ollama", choices=["ollama", "mock"])
        p.add_argument("--url", default=os.environ.get("OLLAMA_HOST_URL", "http://localhost:11434"))
        p.add_argument("--out", default=F.OUT_DIR)
        p.add_argument("--main-out", default=F.MAIN_OUT_DIR)
        p.add_argument("--outage-retries", type=int, default=12)
        p.add_argument("--outage-wait", type=float, default=300.0)
        p.add_argument("--boot", type=int, default=C.N_BOOT)
        if name == "run":
            p.add_argument("--no-score", action="store_true")
        if name == "main-state":
            p.add_argument("--processes", action="store_true", help="only check that no program of the study runs")
        if name == "pull":
            p.add_argument("--tags", nargs="+", help=argparse.SUPPRESS)
            p.add_argument("--missing", action="store_true", help="only print the tags that would be pulled")
    a = ap.parse_args(argv)
    a.out, a.main_out = os.path.abspath(a.out), os.path.abspath(a.main_out)
    if a.backend == "mock" and a.cmd in WRITING_COMMANDS:
        why = mock_refusal(a.out, a.main_out)
        if why:
            sys.exit(f"STOP: {why}. Nothing was written.")
    cmds[a.cmd](a)


if __name__ == "__main__":
    main()
