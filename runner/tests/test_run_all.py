"""The one-command entry point, with the mock backend (software test; its output is not data)."""
import json
import os
import subprocess
import sys

import config as C


def run_all(*args):
    p = subprocess.run([sys.executable, os.path.join(C.HERE, "run_all.py"), "--backend", "mock", *args],
                       cwd=C.HERE, capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def test_first_measurement_then_everything_in_order(tmp_path, shipped):
    out = str(tmp_path / "r")
    rc, o = run_all("--out", out, "--until", "G-0")
    assert rc == 0 and "Stopped after G-0 as asked" in o and "1/6  Environment check" in o
    assert json.load(open(os.path.join(out, "G-0", "bench.json")))["g0_complete"] is True
    assert not os.path.exists(os.path.join(out, "G-1"))                # nothing after G-0 was started
    # the rest, with three rows per block (software test), scoring with few resamples
    rc, o = run_all("--out", out, "--limit", "3", "--boot", "20")
    assert rc == 0, o[-2000:]
    assert "G-0 is complete; its report is recomputed." in o and "Below the limit: the full table is run." in o
    order = [l.split("] ")[1].split(":")[0] for l in o.splitlines() if l.startswith("[20") and "answers stored; starting" in l]
    assert order == ["G-1", "G-2", "G-5", "G-6", "G-6r", "G-7", "G-X"]  # the extension block is last; G-8 only on request
    for skipped in ("G-3a", "G-3b", "G-4"):
        assert f"{skipped}: skipped, its work order is not in work/ yet." in o
    assert "hours left" in o and "6/6  Scoring and packing" in o and "Finished in" in o
    md = open(os.path.join(out, "score", "score.md"), encoding="utf-8").read()
    assert md.startswith("# *** MOCK BACKEND OUTPUT") and "- G-1: incomplete - **NOT scored" in md   # 3 rows are not a run
    assert "## SCORING WITHHELD" in md and "SCORING WITHHELD: the extension block G-X is still open" in o   # G-X open
    zips = [f for f in os.listdir(str(tmp_path)) if f.startswith("r_") and f.endswith(".zip")]
    assert len(zips) == 1                                              # next to the results folder, named after it
    # resumable: the same command again asks nothing twice
    n = sum(len(open(os.path.join(dp, f), encoding="utf-8").read().splitlines())
            for dp, _, fs in os.walk(out) for f in fs if f.endswith(".jsonl") and f != "manifest.jsonl")
    rc, o = run_all("--out", out, "--limit", "3", "--boot", "20", "--no-score")
    assert rc == 0
    n2 = sum(len(open(os.path.join(dp, f), encoding="utf-8").read().splitlines())
             for dp, _, fs in os.walk(out) for f in fs if f.endswith(".jsonl") and f != "manifest.jsonl")
    assert n2 == n
    rc, o = run_all("--out", out, "--status")
    assert rc == 0 and "G-0: complete" in o and "G-X" in o
    # closing the extension block: recorded once; afterwards G-X is not run and the scoring is no longer withheld
    rc, o = run_all("--out", out, "--close-extension")
    assert rc == 0 and "G-X is now closed" in o
    since = json.load(open(os.path.join(out, "extension_closed.json")))["since"]
    rc, o = run_all("--out", out, "--close-extension")
    assert rc == 0 and "G-X was already closed" in o and json.load(open(os.path.join(out, "extension_closed.json")))["since"] == since
    rc, o = run_all("--out", out, "--limit", "3", "--boot", "20")
    assert rc == 0 and "G-X: closed" in o and "SCORING WITHHELD" not in o
    md = open(os.path.join(out, "score", "score.md"), encoding="utf-8").read()
    assert "SCORING WITHHELD" not in md and "- G-X was closed on" in md


def test_package_documents_exist_and_agree(shipped):
    for f in ("README.md", "RUNBOOK.md", "PROMPTS.md", "setup_env.sh", "setup_env.ps1", "run_all.py"):
        assert os.path.exists(os.path.join(C.HERE, f)), f
    en = open(os.path.join(C.HERE, "RUNBOOK.md"), encoding="utf-8").read()
    for cmd in (".venv/bin/python run_all.py --until G-0", ".venv\\Scripts\\python.exe run_all.py --until G-0", "bash setup_env.sh",
                "setup_env.ps1", ".venv/bin/python run_all.py --status", ".venv/bin/python run_all.py --close-extension",
                'ollama run llama3.1:8b "hi"', "ollama ps", "sudo systemctl edit ollama", "git checkout <branch>",
                "python3 -m venv .venv", "py -3.12 -m venv .venv", ".venv/bin/python score.py --detector",
                ".venv/bin/python pack_results.py"):
        assert cmd in en, cmd
    for doc in (en, open(os.path.join(C.HERE, "README.md"), encoding="utf-8").read()):
        assert "activate" not in doc.replace("(activate)", "").replace("never activated", "").replace("not activated", "")
    ps1 = open(os.path.join(C.HERE, "setup_env.ps1"), encoding="utf-8").read()
    assert "Activate.ps1" not in ps1.replace("(Activate.ps1 is blocked", "") and ".venv\\Scripts\\python.exe run_all.py --until G-0" in ps1
    assert ps1.count("Assert-Ok") >= 8
    for num in ("69,600", "38,592", "113,600", "4,500", "18,000"):
        assert num in en
    cc = {r["run"]: r["calls"] for r in json.load(open(os.path.join(C.WORK_DIR, "call_counts.json")))}
    assert cc["G-1"] == 69600 and cc["G-X"] == 38592 and sum(cc[r] for r in ("G-0", "G-1", "G-2", "G-5", "G-6", "G-7")) == 113600
