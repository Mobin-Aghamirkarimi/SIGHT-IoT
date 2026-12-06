"""Helpers of run.sh (standard library only).

    python3 kit.py blocks                          block ids in run order
    python3 kit.py busy                            exit 1 if another run of the study is active on this machine
    python3 kit.py followup-ready                  exit 7 unless the follow-up status shows its gate unit complete
    python3 kit.py identity --url U [--model M]    exit 2 unless the server has the locked Ollama version and digest
    python3 kit.py placement --url U --model M     exit 6 if the loaded model is not fully in GPU memory
    python3 kit.py fit --block B --out O           exit 5 after the hard stop, exit 4 if the block does not fit before it
    python3 kit.py pending --block B --out O       index lines of the rows of a block that have no stored answer
    python3 kit.py clean FILE                      check one server answer and print it on one line (jq stand-in)
    python3 kit.py status --out O                  answers, invalid answers and seconds per call of every block
    python3 kit.py pack --out O                    pack answers and logs into one archive and print its SHA-256
"""
import argparse
import datetime
import json
import os
import statistics
import sys
import tarfile
import time
import urllib.request

sys.dont_write_bytecode = True          # no cache files next to the code or in the frozen package

import study as S

EXIT_BUSY, EXIT_IDENTITY, EXIT_NO_FIT, EXIT_HARD_STOP, EXIT_PLACEMENT, EXIT_FOLLOWUP = 1, 2, 4, 5, 6, 7


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def hard_stop_epoch():
    return datetime.datetime.strptime(S.HARD_STOP_UTC, "%Y-%m-%dT%H:%MZ").replace(
        tzinfo=datetime.timezone.utc).timestamp()


def event(out, **kw):
    if not out:
        return
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "run_events.jsonl"), "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(dict(time=now(), **kw)) + "\n")


def get(url, path, timeout=30):
    with urllib.request.urlopen(url.rstrip("/") + path, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def answers_path(out, bid):
    return os.path.join(out, "answers", bid + ".jsonl")


def read_answers(out, bid):
    """Stored answers of a block (row_uid -> record); a torn line (stop in the middle of a write) is ignored."""
    fp = answers_path(out, bid)
    recs = {}
    if not os.path.exists(fp):
        return recs
    with open(fp, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if isinstance(r, dict) and r.get("block") == bid and isinstance(r.get("body"), dict):
                recs.setdefault(int(r["row_uid"]), r)
    return recs


# ----------------------------------------------------------------------------- checks
def busy_processes():
    """(pid, command line) of running Python programs of the study (Linux /proc)."""
    out = []
    if not os.path.isdir("/proc"):
        return out
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == os.getpid():
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                argv = [x.decode("utf-8", "replace") for x in f.read().split(b"\0") if x]
        except OSError:
            continue
        if not argv or not os.path.basename(argv[0]).startswith("python"):
            continue
        i = 1
        while i < len(argv) and argv[i].startswith("-") and argv[i] != "-":
            if argv[i] in ("-c", "-m"):
                break
            i += 2 if argv[i] in ("-X", "-W") else 1
        if i < len(argv) and os.path.basename(argv[i]) in S.BUSY_SCRIPTS:
            out.append((int(pid), " ".join(argv)))
    return out


def cmd_busy(a):
    p = busy_processes()
    if p:
        print("Another run of the study is active on this machine; nothing is sent:")
        for pid, cl in p:
            print(f"  pid {pid}: {cl}")
        event(a.out, event="refused_busy", processes=[cl for _, cl in p])
        return EXIT_BUSY
    return 0


def followup_table(status_text):
    """[(unit, done, planned)] of the status table of the follow-up runs, in run order."""
    out = []
    for line in status_text.splitlines():
        p = line.split()
        if len(p) >= 3 and p[0].startswith("F-") and p[1].isdigit() and p[2].isdigit():
            out.append((p[0], int(p[1]), int(p[2])))
    return out


def followup_gate(status_text, run):
    """(done, planned) of a unit in the status table of the follow-up runs, or None if the line is missing."""
    for u, d, n in followup_table(status_text):
        if u == run:
            return d, n
    return None


def cmd_followup_ready(a):
    """The follow-up runs are paused only after their gate unit is complete: read their status table (read only)."""
    import subprocess
    script = os.path.join(a.followup, "run_followup.py")
    if not os.path.isfile(script):
        print(f"STOP. The follow-up runs were not found at {a.followup} (give --followup DIR).")
        return EXIT_FOLLOWUP
    py = a.followup_python if os.path.exists(a.followup_python) else sys.executable
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    try:
        r = subprocess.run([py, script, "status"], cwd=a.followup, env=env, capture_output=True, text=True,
                           timeout=1800)
    except (OSError, subprocess.TimeoutExpired) as e:
        print(f"STOP. The status of the follow-up runs could not be read ({e}).")
        return EXIT_FOLLOWUP
    g = followup_gate(r.stdout, S.FOLLOWUP_GATE_RUN)
    event(a.out, event="followup_status", gate=S.FOLLOWUP_GATE_RUN, progress=g, exit_code=r.returncode)
    if r.returncode != 0 or g is None:
        print(f"STOP. The status table of the follow-up runs has no line for {S.FOLLOWUP_GATE_RUN} "
              f"(exit code {r.returncode}).\n{r.stdout[-2000:]}{r.stderr[-2000:]}")
        return EXIT_FOLLOWUP
    done, planned = g
    table = followup_table(r.stdout)
    names = [u for u, _, _ in table]
    before = table[names.index(S.FOLLOWUP_GATE_RUN) - 1] if names.index(S.FOLLOWUP_GATE_RUN) > 0 else None
    # a gate unit with nothing planned counts as complete only if the unit before it is complete
    empty_ok = planned == 0 and before is not None and before[2] > 0 and before[1] == before[2]
    if done != planned or (planned == 0 and not empty_ok):
        print(f"STOP. {S.FOLLOWUP_GATE_RUN} of the follow-up runs is not complete ({done} of {planned} answers). "
              f"This test starts only after it; restart the follow-up and wait.")
        return EXIT_FOLLOWUP
    print(f"{S.FOLLOWUP_GATE_RUN} of the follow-up runs is complete ({done} of {planned} answers).")
    later = [(u, d, n) for u, d, n in table[names.index(S.FOLLOWUP_GATE_RUN) + 1:] if d > 0]
    if later:
        print("Later units already started (their answers are kept; a partial unit is resumed later under its own "
              "rules): " + ", ".join(f"{u} {d} of {n}" for u, d, n in later))
        event(a.out, event="followup_later_units", units=[list(x) for x in later])
    return 0


def server_digest(url, model):
    want = {model, model + ":latest"} if ":" not in model else {model}
    for m in get(url, "/api/tags").get("models", []):
        if m.get("name") in want or m.get("model") in want:
            return m.get("digest")
    return None


def cmd_identity(a):
    bad = []
    try:
        ver = get(a.url, "/api/version").get("version")
    except Exception as e:                                   # noqa: BLE001
        print(f"The server does not answer at {a.url} ({e}).")
        return EXIT_IDENTITY
    if ver != S.OLLAMA_VERSION:
        bad.append(f"Ollama version {ver}, the study was locked with {S.OLLAMA_VERSION}")
    models = [a.model] if a.model else S.MODELS
    digests = {}
    for m in models:
        dg = server_digest(a.url, m)
        digests[m] = dg
        if dg != S.LOCKED_DIGESTS[m]:
            bad.append(f"{m}: server digest {dg}, locked {S.LOCKED_DIGESTS[m]}")
    event(a.out, event="identity", version=ver, digests=digests, ok=not bad)
    if bad:
        print("STOP. The server is not as locked; nothing more is sent:\n  " + "\n  ".join(bad))
        return EXIT_IDENTITY
    if a.model:
        print(digests[a.model])
    else:
        print(f"Ollama {ver}; {len(models)} locked digests present")
    return 0


def cmd_placement(a):
    want = {a.model, a.model + ":latest"} if ":" not in a.model else {a.model}
    try:
        for m in get(a.url, "/api/ps").get("models", []):
            if m.get("name") in want or m.get("model") in want:
                size, vram = m.get("size"), m.get("size_vram")
                event(a.out, event="placement", model=a.model, size=size, size_vram=vram)
                if size and vram is not None and vram < size:
                    print(f"STOP. {a.model} is not fully in GPU memory ({vram} of {size} bytes).")
                    return EXIT_PLACEMENT
                return 0
    except Exception as e:                                   # noqa: BLE001
        event(a.out, event="placement_unknown", model=a.model, error=str(e))
    return 0


def planning_s(out, model):
    """Seconds per call of a model: median of its answers in this test (from MIN_MEASURED on), else the plan."""
    walls = []
    for b in S.blocks():
        if b["model"] == model:
            walls += [float(r["wall_s"]) for r in read_answers(out, b["id"]).values() if "wall_s" in r]
    if len(walls) >= S.MIN_MEASURED:
        return statistics.median(walls) + S.DRIVER_OVERHEAD_S, "measured"
    return S.G0_MEDIAN_S[model] + S.DRIVER_OVERHEAD_S, "plan"


def cmd_fit(a):
    b = S.block_by_id(a.block)
    left = hard_stop_epoch() - time.time()
    if left <= 0:
        print(f"The hard stop {S.HARD_STOP_UTC} has passed; no block starts.")
        event(a.out, event="hard_stop", block=a.block)
        return EXIT_HARD_STOP
    n_rows = len(S.block_rows(b))
    todo = n_rows - len(read_answers(a.out, a.block))
    if todo <= 0:
        return 0
    s, src = planning_s(a.out, b["model"])
    need = S.SAFETY * (todo * s + S.BLOCK_OVERHEAD_S)
    event(a.out, event="fit", block=a.block, calls=todo, s_per_call=s, source=src, need_s=need, left_s=left,
          fits=need <= left)
    if need > left:
        print(f"Block {a.block} does not fit before the hard stop ({need / 60:.1f} min needed at {S.SAFETY} x "
              f"{s:.3f} s per call, {left / 60:.1f} min left); no later block starts.")
        return EXIT_NO_FIT
    return 0


def cmd_pending(a):
    S.block_by_id(a.block)
    fp = answers_path(a.out, a.block)
    if os.path.exists(fp) and os.path.getsize(fp) > 0:      # a torn last line must not swallow the next answer
        with open(fp, "rb") as f:
            f.seek(-1, os.SEEK_END)
            last = f.read(1)
        if last != b"\n":
            with open(fp, "ab") as f:
                f.write(b"\n")
    have = read_answers(a.out, a.block)
    idx = os.path.join(a.out, "requests", a.block, "index.tsv")
    with open(idx, encoding="utf-8") as f:
        for line in f:
            if line.strip() and int(line.split("\t", 1)[0]) not in have:
                sys.stdout.write(line)
    return 0


def body_fault(b):
    """None if a server answer is a finished answer with text (the frozen package's rule), else the reason."""
    if not isinstance(b, dict):
        return "not a JSON object"
    if "error" in b:
        return "error from the server"
    if b.get("done") is not True:
        return "answer not finished"
    if not isinstance(b.get("response"), str) or b["response"] == "":
        return "no answer text"
    return None


def cmd_clean(a):
    try:
        with open(a.file, encoding="utf-8") as f:
            b = json.load(f)
    except (OSError, ValueError):
        return 1
    if body_fault(b):
        return 1
    b.pop("context", None)
    sys.stdout.write(json.dumps(b, ensure_ascii=False, separators=(",", ":")) + "\n")
    return 0


def cmd_blocks(a):
    for b in S.blocks():
        print(f"{b['id']}\t{b['model']}\t{b['regime']}\t{b['condition']}\t{b['order']}")
    return 0


def status_rows(out):
    rows = []
    for b in S.blocks():
        recs = read_answers(out, b["id"])
        n = len(S.block_rows(b))
        cfg = S.cell(b["regime"])["cfg"]
        inv = sum(1 for r in recs.values() if not S.parse(r["body"].get("response"), cfg)[0])
        walls = [float(r["wall_s"]) for r in recs.values() if "wall_s" in r]
        rows.append(dict(block=b["id"], done=len(recs), n=n, invalid=inv,
                         median_s=statistics.median(walls) if walls else None))
    return rows


def cmd_status(a):
    tot = done = 0
    print(f"{'block':48s} {'done':>11s} {'invalid':>8s} {'s/call':>7s}")
    for r in status_rows(a.out):
        tot += r["n"]
        done += r["done"]
        ms = f"{r['median_s']:.3f}" if r["median_s"] is not None else "-"
        print(f"{r['block']:48s} {r['done']:5d}/{r['n']:5d} {r['invalid']:8d} {ms:>7s}")
    print(f"{'total':48s} {done:5d}/{tot:5d}")
    return 0


def cmd_pack(a):
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%MZ")
    fp = os.path.join(a.out, f"keyorder_results_{stamp}.tar.gz")
    with open(os.path.join(a.out, "status.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(dict(time=now(), blocks=status_rows(a.out)), f, indent=1)
    with tarfile.open(fp, "w:gz") as t:
        for name in ("answers", "run_events.jsonl", "run.log", "verify_archive.txt", "status.json",
                     os.path.join("requests", "manifest.json")):
            p = os.path.join(a.out, name)
            if os.path.exists(p):
                t.add(p, arcname=os.path.join("keyorder_results", name))
    import hashlib
    with open(fp, "rb") as f:
        h = hashlib.sha256(f.read()).hexdigest()
    with open(fp + ".sha256", "w", encoding="utf-8", newline="\n") as f:
        f.write(f"{h}  {os.path.basename(fp)}\n")
    event(a.out, event="pack", file=os.path.basename(fp), sha256=h)
    print(f"{fp}\nSHA-256 {h}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["blocks", "busy", "followup-ready", "identity", "placement", "fit", "pending",
                                        "clean", "status", "pack", "hardstop"])
    ap.add_argument("file", nargs="?")
    ap.add_argument("--url", default="http://localhost:11434")
    ap.add_argument("--model")
    ap.add_argument("--block")
    ap.add_argument("--out")
    ap.add_argument("--runner")
    ap.add_argument("--followup", default=S.FOLLOWUP_DIR, help="folder of the follow-up runs")
    ap.add_argument("--followup-python", default=S.FOLLOWUP_PYTHON, help="Python of the study environment")
    a = ap.parse_args()
    if a.command == "hardstop":
        print(int(hard_stop_epoch()))
        return 0
    if a.command not in ("busy", "clean", "followup-ready"):
        S.package(a.runner)
    return {"blocks": cmd_blocks, "busy": cmd_busy, "followup-ready": cmd_followup_ready, "identity": cmd_identity,
            "placement": cmd_placement,
            "fit": cmd_fit, "pending": cmd_pending, "clean": cmd_clean, "status": cmd_status,
            "pack": cmd_pack}[a.command](a)


if __name__ == "__main__":
    sys.exit(main())
