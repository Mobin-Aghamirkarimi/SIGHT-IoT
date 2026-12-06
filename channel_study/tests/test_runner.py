"""Task runner: determinism across worker counts, resume after an interruption, the cache fingerprint, error handling,
file checks, the cut rule."""
import json
import os
import shutil
import signal
import subprocess
import sys
import textwrap
import time

import pytest

import paths
import pilot
import sweep

TEST_SEEDS = (999000131, 999000132)


def test_same_csv_with_one_and_two_workers(tmp_path, monkeypatch):
    tasks = [(f"{c}|{s}", (c, s)) for c, s in (("M(0.30)", TEST_SEEDS[0]), ("O(0.20, 50)", TEST_SEEDS[1]))]
    texts = []
    for w in (1, 2):
        monkeypatch.setattr(paths, "WORK", str(tmp_path / f"w{w}"))
        res = paths.run_tasks("t", sweep.one, tasks, workers=w, progress=False)
        fp = tmp_path / f"out{w}.csv"
        paths.write_csv(str(fp), list(res.values()), sort_keys=["order", "seed"])
        texts.append(fp.read_bytes())
    assert texts[0] == texts[1]


MODULE = """
import time
def slow(i):
    time.sleep(0.4)
    return dict(i=i, square=i * i, third=i / 3)
"""


def _script(tmp_path, workers):
    return textwrap.dedent(f"""
        import sys
        sys.path[:0] = [{str(tmp_path)!r}, {paths.HERE!r}]
        import paths, slowmod
        paths.WORK = sys.argv[1]
        res = paths.run_tasks("r", slowmod.slow, [(f"k{{i}}", (i,)) for i in range(12)], workers={workers}, progress=False)
        paths.write_csv(sys.argv[2], list(res.values()), sort_keys=["i"])
    """)


def test_resume_after_kill(tmp_path):
    (tmp_path / "slowmod.py").write_text(MODULE)
    (tmp_path / "run.py").write_text(_script(tmp_path, 2))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    work = tmp_path / "work"
    p = subprocess.Popen([sys.executable, str(tmp_path / "run.py"), str(work), str(tmp_path / "a.csv")], env=env,
                         start_new_session=True)
    cache = work / "cache"
    t0 = time.time()
    while time.time() - t0 < 60 and len(list(cache.glob("*/r/k*.json"))) < 3:
        time.sleep(0.05)
    os.killpg(p.pid, signal.SIGKILL)                # the run and its worker processes
    p.wait()
    done = len(list(cache.glob("*/r/k*.json")))
    assert 3 <= done < 12
    subprocess.run([sys.executable, str(tmp_path / "run.py"), str(work), str(tmp_path / "a.csv")], env=env, check=True)
    subprocess.run([sys.executable, str(tmp_path / "run.py"), str(tmp_path / "fresh"), str(tmp_path / "b.csv")],
                   env=env, check=True)
    assert (tmp_path / "a.csv").read_bytes() == (tmp_path / "b.csv").read_bytes()
    assert not list(cache.glob("*/r/.tmp_*"))


def test_frozen_files_checked(tmp_path, monkeypatch):
    assert paths.check_frozen()
    rec = paths.read_hash_list(paths.FROZEN_LIST)
    for f in ("runner/estimator.py", "runner/prepare.py", "runner/score.py", "runner/realisations.py",
              "real_links/cell.py", "real_links/tables.py", "real_links/links.py", "real_links/common.py",
              "followup/run_followup.py", "runner/plugins_data/loed_link_T3_delivery.csv"):
        assert f in rec
    k = sorted(rec)[0]
    bad = dict(rec, **{k: "0" * 64})
    fp = tmp_path / "frozen.sha256"
    paths.write_hash_list(str(fp), bad)
    monkeypatch.setattr(paths, "FROZEN_LIST", str(fp))
    with pytest.raises(SystemExit):
        paths.check_frozen()


def test_cut_rule_order_and_counts():
    full = pilot.counts(dict(steps=[]))
    assert full == dict(sweep_type=2220, baseline_type=1756, link_tables=550)
    times = dict(sweep_type_mean_s=8.0, baseline_type_mean_s=11.0, link_table_s=12.0)
    proj, _ = pilot.projection(times, dict(steps=[]))
    assert proj == pytest.approx(12.78, abs=0.01)
    assert pilot.decide(times)["steps"] == []
    slow = dict(sweep_type_mean_s=11.0, baseline_type_mean_s=16.0, link_table_s=20.0)
    d = pilot.decide(slow)
    assert d["steps"] == pilot.CUT_STEPS[:len(d["steps"])] and len(d["steps"]) >= 1
    assert [h["core_hours"] for h in d["history"]] == sorted([h["core_hours"] for h in d["history"]], reverse=True)
    c = pilot.counts(dict(steps=["i"]))
    assert c["baseline_type"] == 1756 - 7 * 30 * 2
    c = pilot.counts(dict(steps=["i", "ii-a", "ii-b", "iii"]))
    assert c["baseline_type"] == 1756 - 420 - 2 * 30 * 4 and c["link_tables"] == 22 * 21
    c = pilot.counts(dict(steps=["i", "ii-a", "ii-b", "iii", "iv-a", "iv-b"]))
    assert c["sweep_type"] == 2220 - 30 * (6 + 7)
    kept = sweep.cells_after_cut(dict(steps=["iv-a", "iv-b"]))
    assert "O(0.90, 20)" in kept and "M(0.45)" in kept and "P(0.45, 20)" in kept and "O(0.45, 50)" not in kept


# ----------------------------------------------------------------------------- cache fingerprint and errors
CALLS = []


def counted(i, scale=1):
    CALLS.append(i)
    return dict(i=i, value=i * scale)


def recorded_error(i):
    CALLS.append(i)
    return dict(i=i, error="ValueError: no delivery in the knowledge base")


def flaky_error(i):
    CALLS.append(i)
    return dict(i=i, error=f"RuntimeError: attempt {len(CALLS)}")


def raises_once(i):
    CALLS.append(i)
    if len(CALLS) == 1:
        raise RuntimeError("transient")
    return dict(i=i)


def always_raises(i):
    CALLS.append(i)
    raise RuntimeError("persistent failure")


def test_cache_record_carries_fingerprint_and_arguments(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "WORK", str(tmp_path))
    CALLS.clear()
    tasks = [(f"k{i}", (i,)) for i in range(3)]
    paths.run_tasks("c", counted, tasks, workers=1, progress=False)
    assert len(CALLS) == 3
    rec = json.loads(open(paths.task_file("c", "k0"), encoding="utf-8").read())
    assert rec["fingerprint"] == paths.fingerprint() and rec["status"] == "final" and rec["result"]["i"] == 0
    assert rec["args_sha256"] == paths.args_digest((0,))
    assert paths.task_file("c", "k0").startswith(os.path.join(str(tmp_path), "cache", paths.fingerprint()[:16]))
    paths.run_tasks("c", counted, tasks, workers=1, progress=False)
    assert len(CALLS) == 3                                       # resumed from the cache
    res = paths.run_tasks("c", counted, [("k0", (0, 5)), ("k1", (1,))], workers=1, progress=False)
    assert CALLS[3:] == [0] and res["k0"]["value"] == 0           # same key, other arguments: computed again
    res = paths.run_tasks("c", counted, [("k0", (7,))], workers=1, progress=False)
    assert res["k0"]["i"] == 7


def test_cache_of_other_fingerprint_is_never_used(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "WORK", str(tmp_path))
    CALLS.clear()
    tasks = [("k0", (0,))]
    paths.run_tasks("c", counted, tasks, workers=1, progress=False)
    fp = paths.task_file("c", "k0")
    rec = json.loads(open(fp, encoding="utf-8").read())
    rec["result"]["value"] = 999                                 # a record written by another version, same folder
    rec["fingerprint"] = "0" * 64
    paths.write_text(fp, paths.dumps(rec))
    legacy = tmp_path / "cache" / "c" / "k0.json"                # bare result of the earlier layout
    legacy.parent.mkdir(parents=True)
    legacy.write_text(json.dumps(dict(i=0, value=999)))
    res = paths.run_tasks("c", counted, tasks, workers=1, progress=False)
    assert res["k0"]["value"] == 0 and len(CALLS) == 2
    monkeypatch.setitem(paths._FP, (paths.RUNNER_STATUS["source"], paths.RUNNER_STATUS["verified"]), "f" * 64)
    res = paths.run_tasks("c", counted, tasks, workers=1, progress=False)     # another code version
    assert len(CALLS) == 3 and os.path.exists(fp)                # computed again; the other version's file kept aside
    assert paths.task_file("c", "k0") != fp


def test_fingerprint_follows_code_lists_and_versions(tmp_path, monkeypatch):
    for n in paths.code_files():
        shutil.copy(os.path.join(paths.HERE, n), tmp_path / n)
    monkeypatch.setattr(paths, "HERE", str(tmp_path))
    monkeypatch.setattr(paths, "_FP", {})
    a = paths.fingerprint()
    monkeypatch.setattr(paths, "_FP", {})
    assert paths.fingerprint() == a
    with open(tmp_path / "channel.py", "a", encoding="utf-8") as f:
        f.write("\n# changed\n")
    monkeypatch.setattr(paths, "_FP", {})
    b = paths.fingerprint()
    assert b != a
    lst = tmp_path / "inputs.sha256"
    shutil.copy(paths.INPUTS_LIST, lst)
    with open(lst, "a", encoding="utf-8") as f:
        f.write("0" * 64 + "  extra\n")
    monkeypatch.setattr(paths, "INPUTS_LIST", str(lst))
    monkeypatch.setattr(paths, "_FP", {})
    assert paths.fingerprint() not in (a, b)
    parts = paths.fingerprint_parts()
    assert set(parts["versions"]) >= {"numpy", "pandas", "scipy", "sklearn", "python"}
    assert "MATCHED" in parts["parameters"] and not any(n.startswith("test_") for n in parts["code"])


def test_recorded_error_is_confirmed_and_recomputed_on_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "WORK", str(tmp_path))
    CALLS.clear()
    res = paths.run_tasks("e", recorded_error, [("k0", (0,))], workers=1, progress=False)
    assert res["k0"]["error"].startswith("ValueError") and len(CALLS) == 2   # computed twice, same record
    rec = json.loads(open(paths.task_file("e", "k0"), encoding="utf-8").read())
    assert rec["status"] == "recorded_error" and rec["attempts"] == 2
    paths.run_tasks("e", recorded_error, [("k0", (0,))], workers=1, progress=False)
    assert len(CALLS) == 4                                       # not taken from the cache: computed again


def test_irreproducible_or_persistent_errors_stop_the_run(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "WORK", str(tmp_path))
    CALLS.clear()
    with pytest.raises(SystemExit, match="not reproduced"):
        paths.run_tasks("f", flaky_error, [("k0", (0,))], workers=1, progress=False)
    assert not os.path.exists(paths.task_file("f", "k0"))
    CALLS.clear()
    res = paths.run_tasks("g", raises_once, [("k0", (0,))], workers=1, progress=False)
    assert res["k0"] == dict(i=0) and len(CALLS) == 2           # a transient exception is retried once
    CALLS.clear()
    with pytest.raises(SystemExit, match="raised twice: RuntimeError: persistent failure"):
        paths.run_tasks("h", always_raises, [("k0", (0,)), ("k1", (1,))], workers=1, progress=False)
    assert CALLS == [0, 0] and not os.path.exists(paths.task_file("h", "k0"))


def test_persistent_error_stops_parallel_run(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "WORK", str(tmp_path))
    with pytest.raises(SystemExit, match="raised twice"):
        paths.run_tasks("p", always_raises, [(f"k{i}", (i,)) for i in range(4)], workers=2, progress=False)


def test_pilot_with_other_fingerprint_is_not_used(tmp_path, monkeypatch):
    import run_netstudy
    monkeypatch.setattr(paths, "OUT", str(tmp_path))
    doc = dict(cut=[], projection_core_hours=1.0, fingerprint="0" * 64)
    paths.write_text(str(tmp_path / "pilot.json"), paths.dumps(doc))
    assert pilot.load() is None and pilot.load_any()["fingerprint"] == "0" * 64
    with pytest.raises(SystemExit, match="another code, input or library version"):
        run_netstudy.cut()
    paths.write_text(str(tmp_path / "pilot.json"), paths.dumps(dict(doc, fingerprint=paths.fingerprint())))
    assert run_netstudy.cut() == dict(steps=[])


def _runner_copy(tmp_path, change=None):
    """A copy of the study package (links to the pinned files), optionally with one file changed."""
    root = tmp_path / "runner_copy"
    for rel in paths.read_hash_list(paths.FROZEN_LIST):
        if rel.startswith("runner/"):
            dst = root / rel[len("runner/"):]
            dst.parent.mkdir(parents=True, exist_ok=True)
            src = os.path.join(paths.PAPER, rel)
            if rel == change:
                shutil.copy(src, dst)
                with open(dst, "a", encoding="utf-8") as f:
                    f.write("\n# changed\n")
            else:
                os.symlink(src, dst)
    return root


def test_runner_override_is_verified(tmp_path, monkeypatch):
    status = dict(paths.RUNNER_STATUS)
    monkeypatch.setattr(paths, "RUNNER_STATUS", status)
    monkeypatch.setattr(paths, "RUNNER_OVERRIDE", True)
    monkeypatch.delenv(paths.ALLOW_UNPINNED_ENV, raising=False)
    monkeypatch.setattr(paths, "RUNNER", str(_runner_copy(tmp_path)))
    assert paths.check_frozen() and paths.runner_note() == "override, SHA-256 verified"
    monkeypatch.setattr(paths, "RUNNER", str(_runner_copy(tmp_path / "b", change="runner/estimator.py")))
    with pytest.raises(SystemExit, match="changed: runner/estimator.py"):
        paths.check_frozen()
    monkeypatch.setenv(paths.ALLOW_UNPINNED_ENV, "1")
    assert paths.check_frozen() and paths.runner_note() == "override, NOT PINNED"
    monkeypatch.setattr(paths, "_FP", {})
    marked = paths.fingerprint()
    status.update(source="pinned", verified=True)
    assert paths.fingerprint() != marked


def test_archive_location_and_check(tmp_path, monkeypatch):
    import links_channel
    monkeypatch.setenv("NETSTUDY_ARCHIVE", str(tmp_path / "env.zip"))
    assert links_channel.archive_path(str(tmp_path / "opt.zip")) == str(tmp_path / "opt.zip")
    assert links_channel.archive_path() == str(tmp_path / "env.zip")
    monkeypatch.delenv("NETSTUDY_ARCHIVE")
    monkeypatch.setattr(paths, "WORK", str(tmp_path / "w"))
    assert links_channel.archive_path() == str(tmp_path / "w" / "archive" / "LoED_LoRaWAN_at_edge_dataset.zip")
    bad = tmp_path / "bad.zip"
    bad.write_bytes(b"not the archive")
    with pytest.raises(SystemExit):
        links_channel.ensure_archive(str(bad))


def test_no_machine_specific_path_in_package():
    names = [n for n in os.listdir(paths.HERE) if os.path.isfile(os.path.join(paths.HERE, n))]
    names += [os.path.join("tests", n) for n in os.listdir(os.path.join(paths.HERE, "tests")) if n.endswith(".py")]
    for n in names:
        with open(os.path.join(paths.HERE, n), "rb") as f:
            txt = f.read()
        for bad in [("/" + d + "/").encode() for d in ("tmp", "home", "root")] + [("C:" + chr(92) + "Users").encode()]:
            assert bad not in txt, (n, bad)
    with open(os.path.join(paths.HERE, ".gitignore"), encoding="utf-8") as f:
        assert "work/" in f.read().split()
