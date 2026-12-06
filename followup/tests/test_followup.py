"""Tests of the follow-up runs (mock model and fake servers; no GPU).

  frozen package untouched; import side effects       pulls never touch a locked tag; locks and identity
  work orders deterministic and pinned; no leakage     smoke-test rule and selection (recorded once)
  whole order with the mock model, interrupted          fit rule and order
  and resumed; status table; close; pack               scoring on synthetic answers; isolation; text scan
"""
import collections
import contextlib
import hashlib
import json
import os
import re
import subprocess
import sys
import zipfile

import numpy as np
import pytest

import cells_followup as F
import config as C
import backends
import run_llm as RL


def _frozen_inputs_tracked():
    """The installer copies the frozen study package from the git revision.  The inputs derived from D1 are not
    redistributed, so in a public copy they are absent from that revision and the two installer tests cannot run."""
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    try:
        out = subprocess.run(["git", "-C", root, "ls-files", "followup/work"], capture_output=True,
                             text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return False
    return "refprev_greenhouse_" in out


needs_tracked_inputs = pytest.mark.skipif(not _frozen_inputs_tracked(),
                                          reason="frozen inputs derived from D1 are not tracked in this public copy")
import run_followup as R
from conftest import RAW, RUNNER, runner_state

needs_raw = pytest.mark.skipif(not os.path.exists(RAW), reason="raw series not extracted")


def ns(out, main_out, backend="mock", **kw):
    import argparse
    d = dict(backend=backend, url="http://localhost:1", out=out, main_out=main_out, outage_retries=0, outage_wait=0.0,
             boot=200, no_score=True, tags=None)
    d.update(kw)
    return argparse.Namespace(**d)


# ----------------------------------------------------------------------------- run table
def R_(a, b):
    return [f"F-R{i:02d}" for i in range(a, b + 1)]


def test_run_table_matches_the_registered_order_counts_and_hours():
    assert F.ORDER == (["F-0"] + R_(1, 5) + ["F-E1a", "F-E1b", "F-S1", "F-RPs"] + R_(6, 8) + ["F-N1", "F-RPn"]
                       + R_(9, 10) + ["F-S2"] + R_(11, 20) + [f"F-A{k:02d}" for k in range(1, 11)])
    assert F.SEEDS == list(range(20261118, 20261138))
    plan = F.plan_table()
    calls = {r["run"]: r["calls"] for r in plan}
    assert calls["F-0"] == 4000
    assert all(calls[r] == 24000 for r in F.SEED_RUNS) and all(calls[r] == 6000 for r in F.BIG_SEED_RUNS)
    assert (calls["F-E1a"], calls["F-E1b"], calls["F-N1"], calls["F-RPn"]) == (12000, 6000, 36000, 6000)
    assert (calls["F-S1"], calls["F-RPs"], calls["F-S2"]) == (45000, 2500, 9000)
    assert [b["run"] for b in F.BLOCKS if b.get("fit_rule")] == R_(6, 8) + R_(9, 10) + ["F-S2"] + R_(11, 20) + \
        [f"F-A{k:02d}" for k in range(1, 11)]
    assert F.SLOTS["Qwen"] == ("qwen3:4b-instruct-2507-q4_K_M", None)
    assert all(t in F.TAGS for t in F.smoke_candidates())
    assert F.HARD_STOP_UTC == "2026-11-21T08:00Z"
    assert not any("fp16" in t for t in list(F.TAGS) + F.pull_tags() + F.smoke_candidates())
    # cumulative planned hours of the study design (O1)
    want = {"F-0": 1.09, "F-R05": 8.32, "F-E1b": 9.63, "F-S1": 25.89, "F-RPs": 26.90, "F-R08": 31.23, "F-N1": 36.06,
            "F-RPn": 36.89, "F-R10": 39.78, "F-S2": 41.34, "F-R20": 55.79, "F-A10": 61.72}
    cum, got = 0.0, {}
    for r in plan:
        cum += r["hours"]
        got[r["run"]] = cum
    for k, v in want.items():
        assert abs(got[k] - v) < 0.006, (k, got[k], v)
    # the larger members: planning speed from the small member and the file sizes; F-S1 largest first
    assert abs(F.plan_seconds("qwen2.5:32b-instruct-q4_K_M") - 0.116 * 20 / 1.9) < 1e-12
    assert F.SCALE1 == sorted(F.SCALE1, key=lambda t: -F.TAGS[t][1])
    assert F.BLOCK["F-S1"]["cells"] == [F.BURST, F.CHRONIC] and F.BLOCK["F-S1"]["conditions"] == ["C1", "C3", "C4"]


def test_disk_tiers():
    need = [round(F.tier_requirement(c), 1) for _, c in F.DISK_TIERS]
    assert need == [95.3, 90.3, 74.3, 54.3]
    assert F.choose_tier(96)["index"] == 0 and F.choose_tier(95)["index"] == 1 and F.choose_tier(90)["index"] == 2
    assert F.choose_tier(74)["index"] == 3 and F.choose_tier(55)["index"] == 3 and F.choose_tier(54) is None
    assert abs(sum(F.TAGS[t][1] for t in F.pull_tags()) - 80.3) < 1e-9


def test_no_run_or_order_argument_on_the_command_line():
    for cmd in ("run", "status", "pull"):
        with pytest.raises(SystemExit):
            R.main([cmd, "F-R01"])


# ----------------------------------------------------------------------------- frozen package
def test_import_changes_nothing_of_the_package_for_other_processes():
    code = ("import json, config as C, run_llm, run_all; "
            "print(json.dumps(dict(runs=sorted(C.RUNS), prio=C.PRIORITY, wp=C.work_path.__module__, "
            "g1=C.RUNS['G-1']['models'])))")
    out = subprocess.run([sys.executable, "-c", code], cwd=RUNNER, capture_output=True, text=True,
                         env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    d = json.loads(out.stdout)
    assert not any(r.startswith("F-") for r in d["runs"] + d["prio"]) and d["wp"] == "config"
    # in this process: the existing runs are unchanged, the new ones come after them
    assert C.PRIORITY[:len(d["prio"])] == d["prio"]
    assert sorted(r for r in C.RUNS if not r.startswith("F-")) == d["runs"]
    assert C.RUNS["G-1"]["models"] == d["g1"] and C.ALL5 == F.LOCKED_TAGS
    assert C.work_path("greenhouse", "burst") == os.path.join(C.WORK_DIR, "workorder_greenhouse_burst.csv")
    assert C.work_path(*F.REAL_CELLS[0]).startswith(F.WORK_DIR)


def test_no_file_of_the_frozen_package_is_touched(e2e, runner_before):
    assert runner_state() == runner_before


def test_frozen_checks_pass():
    RL.check_frozen()
    F.check_frozen_followup()


# ----------------------------------------------------------------------------- work orders
def test_manifest_is_pinned_and_covers_every_work_file():
    man = json.load(open(os.path.join(F.WORK_DIR, F.MANIFEST)))
    assert F.file_sha(os.path.join(F.WORK_DIR, F.MANIFEST)) == F.FOLLOWUP_PINNED[F.MANIFEST]
    assert len(man) == 3 * len(F.REAL_CELLS) + 1
    for (ds, rg) in F.REAL_CELLS:
        wo, meta, _ = RL.load_cell(ds, rg)                    # SHA-256 equal to the meta file
        assert meta["calibration_check"]["before"]["passes"]
        assert meta["realisation"]["seed"] == int(rg.split("-r")[1])
        assert meta["samples"]["n1500"]["n"] == 1500


@needs_raw
def test_work_orders_are_deterministic_and_equal_to_the_pinned_files():
    import prepare_followup as P
    a = P.build_cell("burst", F.SEEDS[0], verbose=False)
    b = P.build_cell("burst", F.SEEDS[0], verbose=False)
    assert a == b
    assert P.check_all(cells={("burst", F.SEEDS[0]), ("chronic", F.SEEDS[17])}) == []


@needs_raw
def test_seed_42_plug_in_reproduces_the_published_cell_except_the_sample_draw():
    import datasets
    import prepare
    import realisations
    import prepare_followup as P
    P.check_generator()
    old = dict(datasets.REGIMES)
    datasets.REGIMES[("greenhouse", "burst-r42")] = lambda s: realisations.simulate_delivery(
        s.n, *realisations.channel_params("burst"), 42)
    try:
        df, _, _ = prepare.build("greenhouse", "burst-r42", verbose=False, write=False)
    finally:
        datasets.REGIMES.clear()
        datasets.REGIMES.update(old)
    pub = RL.load_cell("greenhouse", "burst")[0].set_index("row_uid")
    mine = df.set_index("row_uid").loc[pub.index]
    cols = ["stratum", "token", "nb_slots"] + [c for c in pub.columns if c.startswith(("tree_", "tok_"))]
    for c in cols:
        assert (mine[c].astype(str).to_numpy() == pub[c].astype(str).to_numpy()).all(), c
    num = ["k", "flag_c005", "g"] + [c for c in pub.columns if c.startswith(("votes_", "held_"))]
    for c in num:
        assert np.allclose(mine[c].to_numpy(float), pub[c].to_numpy(float), rtol=0, atol=1e-10), c


@needs_raw
def test_no_leakage_and_the_s_cap():
    import datasets
    import realisations
    seed = 20261122                                          # burst: 683 decision-stale rows, above the cap of 600
    ds, rg = F.real_cell("burst", seed)
    wo, meta, _ = RL.load_cell(ds, rg)
    assert meta["sample_info"]["S_cap_applied"] and meta["samples"]["n1500"]["n_h"]["S"] == 600
    assert meta["N_h"]["S"] == 683
    s = wo[wo["in_n1500"] == 1]
    assert np.allclose(s.loc[s["stratum"] == "S", "w_n1500"], 683 / 600)
    series, _ = datasets.load("greenhouse", "burst")
    d = realisations.simulate_delivery(series.n, *realisations.channel_params("burst"), seed)
    kb = meta["kb_n"]
    for row in s.head(300).to_dict("records"):
        slots = json.loads(row["nb_slots"])
        assert all(sl < kb and d[sl] for sl in slots)
        t = kb + int(row["row_uid"])
        last = t - int(row["k"])
        assert d[last] and (row["k"] == 0) == bool(d[t])
        assert np.isclose(row["held_temperature"], series.df["temperature"].iloc[last])


# ----------------------------------------------------------------------------- pulls, locks, identity
class FakeServer(backends.MockBackend):
    name = "ollama"

    def __init__(self, digests, version="0.40.16", details=None):
        super().__init__()
        self.digests, self.ver, self.det = digests, version, details or {}

    def version(self):
        return self.ver

    def digest(self, model):
        if model not in self.digests:
            raise backends.BackendError(f"model {model!r} is not pulled")
        return self.digests[model]

    def details(self, model):
        return self.det.get(model, {"quantization_level": "Q4_K_M", "template": "T", "system": None})


def locked_digests():
    return {t: "sha256:" + F.TAGS[t][0] + "0" * 52 for t in F.LOCKED_TAGS}


def write_main_lock(main_out, digests, version="0.40.16"):
    os.makedirs(main_out, exist_ok=True)
    lock = {t: dict(digest=dg, details={"quantization_level": "Q4_0" if t == "gemma2:2b" else "Q4_K_M", "template": "T",
                                        "system": None}, locked_at="x", ollama=version) for t, dg in digests.items()}
    json.dump(lock, open(os.path.join(main_out, "models.lock.json"), "w"))
    return lock


@pytest.mark.parametrize("tag", F.LOCKED_TAGS + ["llama3.2:latest", " gemma2:2b", "qwen2.5:3b"])
def test_pull_refuses_every_locked_tag(tag):
    assert R.refuse_pull(tag) and "locked" in R.refuse_pull(tag)


def test_pull_refuses_tags_outside_the_list_and_never_runs_ollama_for_them(tmp_path, monkeypatch):
    called = []
    for tag in ("llama3.2", "llama3.1:8b", "qwen3.5:4b-q4_K_M", "granite4.2:3b"):
        with pytest.raises(SystemExit):
            R.cmd_pull(ns(str(tmp_path / "o"), str(tmp_path / "m"), tags=[tag]), runner=lambda c: called.append(c))
    assert called == []


def test_pull_pulls_only_follow_up_tags_and_checks_the_locked_digests(tmp_path, monkeypatch):
    main, out = str(tmp_path / "main"), str(tmp_path / "fu")
    dg = locked_digests()
    write_main_lock(main, dg)
    srv = FakeServer(dict(dg))
    monkeypatch.setattr(backends, "make", lambda name, **kw: srv)
    monkeypatch.setattr(R, "free_gib", lambda paths: 100)
    monkeypatch.setattr(R, "main_ready", lambda a: None)
    pulled = []

    def fake_pull(cmd):
        pulled.append(cmd[2])
        if cmd[2] != "granite4:3b":                            # one pull fails: a cause of that model only
            srv.digests[cmd[2]] = "sha256:" + F.TAGS[cmd[2]][0] + "1" * 52
        return subprocess.CompletedProcess(cmd, 0 if cmd[2] != "granite4:3b" else 1)
    monkeypatch.setattr(R.time, "sleep", lambda s: None)
    R.cmd_pull(ns(out, main, backend="ollama"), runner=fake_pull)
    assert R.accepted(out) == {"granite4:3b": "pull failed"}
    assert set(pulled) == set(F.pull_tags()) and pulled.count("granite4:3b") == R.PULL_ATTEMPTS
    assert not any(F.is_locked_tag(t) for t in pulled)
    rep = json.load(open(os.path.join(out, "pull_report.json")))
    assert rep["granite4:3b"]["returncode"] == 1 and rep["gemma4:e2b-it-q4_K_M"]["id_ok"]

    def evil(cmd):                                           # a pull that moves a locked tag stops everything
        srv.digests["llama3.2"] = "sha256:ffff"
        return subprocess.CompletedProcess(cmd, 0)
    srv.digests.pop("gemma3:4b-it-q4_K_M")
    with pytest.raises(SystemExit, match="not as they were locked"):
        R.cmd_pull(ns(out, main, backend="ollama", tags=["gemma3:4b-it-q4_K_M"]), runner=evil)


def test_pull_refuses_with_too_little_disk(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "free_gib", lambda paths: 54)
    with pytest.raises(SystemExit, match="smallest disk tier"):
        R.cmd_pull(ns(str(tmp_path / "o"), str(tmp_path / "m")), runner=lambda c: pytest.fail("pulled"))


def test_lock_copies_the_locked_entries_and_records_the_family_builds(tmp_path, monkeypatch):
    main, out = str(tmp_path / "main"), str(tmp_path / "fu")
    dg = locked_digests()
    mlock = write_main_lock(main, dg)
    allg = dict(dg, **{t: "sha256:" + F.TAGS[t][0] + "2" * 52 for t in F.pull_tags()})
    allg["phi4-mini:3.8b-q4_K_M"] = "sha256:0123456789ab" + "0" * 52     # id differs from the library id
    det = {t: {"quantization_level": "Q4_0" if "gemma" in t else "Q4_K_M", "template": "T" if "gemma" not in t else "OTHER",
               "system": None} for t in F.SCALE_SMALL}
    monkeypatch.setattr(backends, "make", lambda name, **kw: FakeServer(allg, details=det))
    R.cmd_lock(ns(out, main, backend="ollama"))
    lock = json.load(open(os.path.join(out, "models.lock.json")))
    assert all(lock[t] == mlock[t] for t in F.LOCKED_TAGS)
    assert set(lock) == set(F.LOCKED_TAGS) | set(F.pull_tags())
    b = {x["model"]: x for x in json.load(open(os.path.join(out, "family_builds.json")))}
    g = b["gemma2:27b-instruct-q4_0"]
    assert g["quantization_small"] == "Q4_0" == g["quantization"] and not g["template_equal"]
    assert b["qwen2.5:32b-instruct-q4_K_M"]["template_equal"] and len(b) == 6
    d = R.smoke_decision(ns(out, main, backend="ollama"), "phi4-mini:3.8b-q4_K_M")
    assert d["decided"] and not d["ok"] and "12-hex id" in d["reasons"][0]
    R.check_identity(ns(out, main, backend="ollama"), FakeServer(allg))
    # a locked entry that differs between the two lock files, or on the server, stops
    lock["qwen2.5:3b"]["digest"] = "sha256:other"
    json.dump(lock, open(os.path.join(out, "models.lock.json"), "w"))
    with pytest.raises(SystemExit, match="differs between the two lock files"):
        R.check_identity(ns(out, main, backend="ollama"))
    lock["qwen2.5:3b"] = mlock["qwen2.5:3b"]
    json.dump(lock, open(os.path.join(out, "models.lock.json"), "w"))
    with pytest.raises(SystemExit, match="Ollama version"):
        R.check_identity(ns(out, main, backend="ollama"), FakeServer(allg, version="0.41.0"))


# ----------------------------------------------------------------------------- smoke-test rule and selection
def write_smoke(out, model, n_invalid=0, length=0, eval48=0, wall=0.2, n=None, flip=0):
    B = F.BLOCK["F-0"]
    rows = RL.load_cell(*B["cells"][0])[0]
    uids = sorted(int(u) for u in rows.loc[rows["in_bench40"] == 1, "row_uid"])
    recs = [dict(run="F-0", model=model, row_uid=u, condition=c, rep=rep, raw="{}", states=["ON", "OFF", "OFF"],
                 valid=True, done_reason="stop", eval_count=20, wall_s=wall)
            for rep in range(2) for c in B["conditions"] for u in uids]
    for i in range(n_invalid):
        recs[i]["valid"] = False
    for i in range(length):
        recs[-1 - i]["done_reason"] = "length"
    for i in range(eval48):
        recs[-50 - i]["eval_count"] = 48
    for i in range(flip):
        recs[200 + i]["raw"] = "{ }"
    recs = recs[:n] if n else recs
    by = collections.defaultdict(list)
    for r in recs:
        by[r["condition"]].append(r)
    for c, rs in by.items():
        fp = RL.jsonl_path(out, "F-0", *B["cells"][0], model, c)
        os.makedirs(os.path.dirname(fp), exist_ok=True)
        with open(fp, "w") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rs))


@pytest.mark.parametrize("kw,ok", [(dict(n_invalid=20), True), (dict(n_invalid=21), False), (dict(length=1), False),
                                   (dict(eval48=1), False), (dict(wall=1.0), True), (dict(wall=1.01), False),
                                   (dict(flip=30), True)])
def test_smoke_rule_thresholds(tmp_path, kw, ok):
    out = str(tmp_path)
    write_smoke(out, "granite4.1:3b-q4_K_M", **kw)
    d = R.smoke_decision(ns(out, out), "granite4.1:3b-q4_K_M")
    assert d["decided"] and d["ok"] is ok


def test_smoke_rule_incomplete_gpu_placement_and_stop(tmp_path):
    out = str(tmp_path)
    a = ns(out, out)
    write_smoke(out, "granite4.1:3b-q4_K_M", n=399)
    assert not R.smoke_decision(a, "granite4.1:3b-q4_K_M")["decided"]
    RL.manifest(out, "F-0", event="model_loaded", model="granite4.1:3b-q4_K_M", placement={"size": 100, "size_vram": 90})
    d = R.smoke_decision(a, "granite4.1:3b-q4_K_M")
    assert d["decided"] and not d["ok"] and "GPU" in d["reasons"][0]
    RL.manifest(out, "F-0", event="smoke_stop", model="gemma4:e2b-it-q4_K_M", reason="empty answer")
    d = R.smoke_decision(a, "gemma4:e2b-it-q4_K_M")
    assert d["decided"] and not d["ok"] and "stopped" in d["reasons"][0]


def test_selection_fallbacks_empty_slots_and_written_once(tmp_path):
    out = str(tmp_path)
    for t in F.smoke_candidates():
        write_smoke(out, t)
    write_smoke(out, "qwen3:4b-instruct-2507-q4_K_M", wall=2.0)           # Qwen fails: no fallback, slot empty
    write_smoke(out, "gemma4:e2b-it-q4_K_M", length=1)                   # fallback passes
    write_smoke(out, "granite4.1:3b-q4_K_M", n_invalid=40)
    write_smoke(out, "granite4:3b", n_invalid=40)                        # both fail: slot empty
    write_smoke(out, "gemma2:27b-instruct-q4_0", wall=3.01)              # larger member above 3.0 s: not run
    write_smoke(out, "qwen2.5:32b-instruct-q4_K_M", wall=2.9)            # 2.9 s passes the cap of the scaling block
    sel = R.select(ns(out, out))
    assert sel["slots"]["Qwen"]["selected"] is None
    assert sel["slots"]["Gemma"]["selected"] == "gemma3:4b-it-q4_K_M"
    assert sel["slots"]["Granite"]["selected"] is None
    assert sel["slots"]["Mistral"]["selected"] == "ministral-3:3b-instruct-2512-q4_K_M"
    assert F.models_of("NEW", out) == ["gemma3:4b-it-q4_K_M", "ministral-3:3b-instruct-2512-q4_K_M"]
    assert F.models_of("SCALE1", out) == [t for t in F.SCALE1 if t != "gemma2:27b-instruct-q4_0"]
    assert F.models_of("SCALE2", out) == F.SCALE2
    assert "median" in sel["scaling"]["gemma2:27b-instruct-q4_0"]["cause"]
    assert set(sel["models_run"]) >= set(F.SCALE_SMALL) and sel["models_run"]["gemma2:27b-instruct-q4_0"] is False
    assert "phi4-mini:3.8b-q4_K_M" not in sel["smoked"]                  # its primary passed: never tested
    first = open(F.selection_path(out)).read()
    write_smoke(out, "ministral-3:3b-instruct-2512-q4_K_M", wall=5.0)
    assert R.select(ns(out, out)) == sel and open(F.selection_path(out)).read() == first
    ev = [e for e in R.manifest_events(out, "F-0") if e["event"] == "selection_recorded"]
    assert len(ev) == 1 and ev[0]["sha256"] == F.file_sha(F.selection_path(out))


def test_a_model_without_usable_answers_is_replaced_not_a_stop(tmp_path, monkeypatch):
    class Empty(backends.MockBackend):
        def generate(self, model, prompt, schema, seed, temperature=0.0, num_predict=48):
            if model == "gemma4:e2b-it-q4_K_M":
                return "", {"done_reason": "length", "eval_count": 48}
            return super().generate(model, prompt, schema, seed, temperature, num_predict)
    monkeypatch.setattr(backends, "make", lambda name, **kw: Empty())
    out = str(tmp_path / "fu")
    os.makedirs(out)
    sel = R.select(ns(out, str(tmp_path / "m")))
    s = sel["slots"]["Gemma"]
    assert s["selected"] == "gemma3:4b-it-q4_K_M" and "no usable answer" in s["primary_decision"]["reasons"][0]


# ----------------------------------------------------------------------------- order and fit rule
def test_order_and_fit_rule(tmp_path, monkeypatch):
    import datetime
    out = str(tmp_path)
    for t in F.smoke_candidates():
        write_smoke(out, t, wall=0.5)
    R.select(ns(out, out))
    why = R.refusal(ns(out, out), "F-N1")
    assert why and "F-R01 comes before F-N1" in why[1]
    monkeypatch.setattr(F, "HARD_STOP_UTC", "2026-11-21T08:00Z")
    hs = datetime.datetime(2026, 11, 21, 8, tzinfo=datetime.timezone.utc)
    # F-S2: 9,000 calls of granite3.1-dense:8b at 1.5 x 0.5 s (its smoke median) = 1.875 h
    ok, need, rest = R.fit(out, "F-S2", now=hs - datetime.timedelta(hours=1.9))
    assert ok and abs(need - 9000 * 1.5 * 0.5) < 1e-6
    ok, _, _ = R.fit(out, "F-S2", now=hs - datetime.timedelta(hours=1.8))
    assert not ok
    # F-A01: the larger model, no answer yet: its planning speed
    _, need, _ = R.fit(out, "F-A01", now=hs)
    assert abs(need - 6000 * 1.5 * F.MEASURED_S["llama3.1:8b"]) < 1e-6
    # a seed of tier 2 without measured answers of the small models uses the planning speed
    _, need, _ = R.fit(out, "F-R06", now=hs)
    assert abs(need - sum(6000 * 1.5 * F.MEASURED_S[m] for m in C.SMALL)) < 1e-6


def test_hard_stop_refuses_with_a_real_server(tmp_path, monkeypatch):
    import datetime
    out = str(tmp_path)
    for t in F.smoke_candidates():
        write_smoke(out, t)
    R.select(ns(out, out))
    hs = datetime.datetime(2026, 11, 21, 8, tzinfo=datetime.timezone.utc)
    assert R.refusal(ns(out, out, backend="ollama"), "F-R01", now=hs)[0] == R.EXIT_HARD_STOP
    monkeypatch.setattr(F, "HARD_STOP_UTC", None)
    assert "not set" in R.refusal(ns(out, out, backend="ollama"), "F-R01")[1]


# ----------------------------------------------------------------------------- the whole order with the mock model
def test_whole_order_interrupted_and_resumed(e2e):
    out = e2e["out"]
    assert e2e["calls_before_stop"] == 30_000
    sel = F.read_selection(out)
    plan = {r["run"]: r["calls"] for r in F.plan_table(out)}
    for run in F.ORDER[1:]:
        done, exp, _ = R.block_progress(out, run, sel)
        assert done == exp == plan[run], run
    n = 0
    for root, _, files in os.walk(out):
        for f in files:
            if f.endswith(".jsonl") and f != "manifest.jsonl":
                recs, torn = RL.read_jsonl(os.path.join(root, f))
                keys = [(r["row_uid"], r["rep"]) for r in recs]
                assert len(keys) == len(set(keys)), f              # nothing was asked twice
                assert all(r["seed"] == C.SEED and r["temperature"] == 0.0 for r in recs)
                n += len(recs)
    assert n == sum(plan.values())
    # the interruption fell inside F-R02: the copy kept then has F-R01 complete and F-R02 incomplete
    p = e2e["partial"]
    assert R.block_complete(p, "F-R01") and not R.block_complete(p, "F-R02")


def test_status_table(e2e, tmp_path, capsys):
    R.cmd_status(ns(e2e["out"], e2e["main"]))
    txt = capsys.readouterr().out
    for run in F.ORDER[1:]:
        assert re.search(rf"{run}\s+\d+\s+\d+\s+0\.00\s+complete", txt), run
    assert "selection recorded" in txt and "total left: 0.0 h" in txt
    R.cmd_status(ns(str(tmp_path / "empty"), e2e["main"]))
    txt = capsys.readouterr().out
    assert "smoke test and selection pending" in txt and "models known after the selection" in txt
    assert re.search(r"F-R01\s+0\s+24000\s+1\.\d\d", txt)


def test_scoring_waits_for_close_and_close_is_one_way(e2e, tmp_path):
    import shutil
    import score_followup as SF
    p = str(tmp_path / "partial")
    shutil.copytree(e2e["partial"], p)
    with pytest.raises(SystemExit, match="not complete"):
        SF.score_all(p, e2e["main"], 50)
    R.cmd_close(ns(p, e2e["main"]))
    first = open(F.closed_path(p)).read()
    R.cmd_close(ns(p, e2e["main"]))
    assert open(F.closed_path(p)).read() == first
    with pytest.raises(SystemExit, match="closed"):
        R.cmd_run(ns(p, e2e["main"]))
    res = SF.score_all(p, e2e["main"], 50)
    assert res["F-R"]["R"] == 1 and res["F-R"]["regime_status"]["burst"] == "counts only"
    assert res["F-R"]["family"] == [] and res["F-R"]["across"] == {}
    assert {x["seed"] for x in res["F-R"]["per_realisation"]} == {F.SEEDS[0]}
    assert all(not e.get("scored") for e in res["F-E1"])


def test_pack_contents(e2e):
    zp = R.pack(ns(e2e["out"], e2e["main"]))
    names = zipfile.ZipFile(zp).namelist()
    assert "results_followup/selection.json" in names and "results_followup/machine.json" in names
    assert "followup_work/manifest.sha256.json" in names and "followup_work/call_counts_followup.json" in names
    assert any(n.startswith("results_followup/F-R10/greenhouse_chronic-r20261127/") for n in names)
    assert not any(n.endswith("run.lock") for n in names)
    assert not any("G-1" in n for n in names)                 # nothing of the main results


# ----------------------------------------------------------------------------- scoring
@pytest.fixture(scope="module")
def scored(e2e):
    import score_followup as SF
    return SF.score_all(e2e["out"], e2e["main"], 200)


def test_t_test_sign_flip_and_prediction_interval_by_hand():
    from scipy import stats
    import score_followup as SF
    v = np.array([0.02, -0.01, 0.03, 0.015, 0.005, 0.04, -0.002, 0.01])
    s = SF.t_summary(v, published=0.05, test=True)
    m, sd, R_ = v.mean(), v.std(ddof=1), len(v)
    t = m / (sd / np.sqrt(R_))
    assert abs(s["p_t"] - 2 * stats.t.sf(abs(t), R_ - 1)) < 1e-12
    q = stats.t.ppf(0.975, R_ - 1)
    assert np.allclose(s["prediction_interval"], [m - q * sd * np.sqrt(1 + 1 / R_), m + q * sd * np.sqrt(1 + 1 / R_)])
    assert np.allclose(s["t_interval"], [m - q * sd / np.sqrt(R_), m + q * sd / np.sqrt(R_)])
    assert s["n_same_sign_as_published"] == 6 and s["rank_of_published_among_R_plus_1"] == 9
    assert s["published_inside_prediction_interval"] == bool(s["prediction_interval"][0] <= 0.05 <= s["prediction_interval"][1])
    assert SF.sign_flip_p([1, 2, 3]) == 0.25                   # only all-plus and all-minus reach |mean| = 2
    assert SF.sign_flip_p([1, -1]) == 1.0


def test_one_cell_scored_as_score_py_scores_it(mock_main):
    import score as S
    import score_followup as SF
    ref = S.score_all(mock_main, n_boot=200)
    cell = ref["cells"]["greenhouse/burst/n1500"]
    T = SF.tables("greenhouse", "burst", "n1500", {})
    for m in C.SMALL:
        L1 = SF.load(mock_main, T, "greenhouse", "burst", m, "C1", "G-1")
        L3 = SF.load(mock_main, T, "greenhouse", "burst", m, "C3", "G-1")
        v = SF.realisation_values(T, L1, L3, 200)
        for tid in ("P1r", "P2k"):
            assert abs(v[tid]["value"] - cell["tests"][tid][m]["diff"]) < 1e-12
            assert np.allclose(v[tid]["ci95"], cell["tests"][tid][m]["ci95"])
        assert abs(v["P2a"]["value"] - cell["tests"]["P2a"][m]["diff"]) < 1e-12
        g = cell["llm"][m]["C3"]["variants"]["gate+ECC-a"]
        assert abs(v["guarded HAR (C3+gate+ECC-a)"]["value"] - g["HAR"]) < 1e-12
        assert abs(v["guarded HAR-hold (C3+gate+ECC-a)"]["value"] - g["HAR_hold"]) < 1e-12


def test_scores_of_the_whole_order(scored):
    fr = scored["F-R"]
    assert fr["R"] == 20 and fr["regime_status"] == {"burst": "tested", "chronic": "tested"}
    assert len(fr["family"]) == 16 and all(f["p_holm"] >= f["p"] - 1e-15 for f in fr["family"])
    assert all(fr["published"][k] is not None for k in fr["published"])
    s = fr["across"]["burst/llama3.2"]["P1r"]
    assert s["R"] == 20 and s["published"] == fr["published"]["burst/llama3.2"]["P1r"]["value"]
    assert all("p_t" not in fr["across"]["burst/llama3.2"][q] for q in ("P2a", "P1r hold", "ceiling HAR"))
    fn = scored["F-N"]
    assert len(fn["family"]) == 16 and {f["test"] for f in fn["family"]} == {"P1r", "P4"}
    assert len(fn["main_four"]) == 8
    e1 = [e for e in scored["F-E1"] if e.get("scored")]
    assert len(e1) == 6 and all("full abstention" in e for e in e1)
    assert "F-Q" not in scored and len([r for r in scored["F-RP"] if "n_rows" in r]) == 4
    fs = scored["F-S"]
    assert len(fs["family"]) == 24 and {f["test"] for f in fs["family"]} == {"P1r", "P4"}
    assert set(fs["trend"]) == {f"{b}/{rg}" for b in ("gemma2:2b", "granite3.1-dense:2b", "qwen2.5:3b")
                                for rg in ("burst", "chronic")}
    tq = fs["trend"]["qwen2.5:3b/burst"]
    assert tq["members"][0] == "qwen2.5:3b" and tq["quantities"]["P1r"]["sizes"] == [3, 7, 14, 32]
    assert all(x["rows_compared"] == 9000 and x["rows_differ"] == 0 for x in fs["template_check"].values())
    assert fs["floors"]["granite3.1-dense:8b-instruct-q4_K_M"]["source"].startswith("floor not measured")
    assert all(fs["floors"][m]["share"] is not None for m in F.SCALE1 + ["qwen2.5:3b", "gemma2:2b"])
    assert len(fs["readings"]) == 6 and fs["direction_of_P1r"]["larger_models"] == 12
    fa = scored["F-A"]
    assert len(fa["per_realisation"]) == 20 and fa["across"]["burst"]["P5"]["R"] == 10
    assert "p_t" not in fa["across"]["burst"]["P5"]
    assert scored["is_mock"]


def test_markdown_carries_the_mock_banner(scored):
    import score_followup as SF
    md = SF.to_markdown(scored)
    assert md.startswith("**MOCK BACKEND") and "Family F-R" in md and "Family F-N" in md


def test_no_cell_of_the_real_link_and_no_detector_table_is_touched(e2e, monkeypatch):
    import score as S
    import score_extra as SX
    import score_followup as SF
    orig = RL.load_cell

    def guard(ds, rg, ext=False):
        assert rg != "trace", "a cell of the real link was opened"
        return orig(ds, rg, ext)
    monkeypatch.setattr(RL, "load_cell", guard)
    for mod, name in ((S, "cpu_tables"), (S, "detector_or_note"), (SX, "cpu_tables_t3")):
        monkeypatch.setattr(mod, name, lambda *a, **k: pytest.fail("detector table computed"))
    SF.score_all(e2e["out"], e2e["main"], 20)


# ----------------------------------------------------------------------------- real backend over HTTP (fake server)
class MultiFake:
    """A fake Ollama server with several tags: /api/version, /api/tags, /api/show, /api/ps, /api/generate.
    `empty`: tags that answer with an empty response; `vram`: share of a tag loaded on the GPU."""

    def __init__(self, digests, empty=(), vram=None):
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        st = self.state = dict(digests=dict(digests), last=None, n_gen=collections.Counter())
        good = '{"Fan": "ON", "Watering": "OFF", "WaterPump": "ABSTAIN"}'

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, obj):
                b = json.dumps(obj).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self):
                if self.path == "/api/version":
                    return self._send({"version": "0.40.16"})
                if self.path == "/api/tags":
                    return self._send({"models": [{"name": t, "model": t, "digest": d} for t, d in st["digests"].items()]})
                if self.path == "/api/ps":
                    m = st["last"]
                    return self._send({"models": [] if m is None else
                                       [{"name": m, "size": 100, "size_vram": int(100 * (vram or {}).get(m, 1.0))}]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/api/show":
                    return self._send({"details": {"quantization_level": "F16" if "fp16" in body["model"] else "Q4_K_M"},
                                       "system": None, "template": "{{ .Prompt }}"})
                if "prompt" not in body or "format" not in body:
                    return self._send({"response": "OK", "done": True, "done_reason": "stop"})
                st["last"] = body["model"]
                st["n_gen"][body["model"]] += 1
                resp = "" if body["model"] in empty else good
                self._send({"response": resp, "done": True, "done_reason": "stop", "eval_count": 20,
                            "prompt_eval_count": 300})

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


def test_lock_smoke_and_selection_against_an_http_server(tmp_path, monkeypatch):
    monkeypatch.setattr(backends.time, "sleep", lambda s: None)
    main, out = str(tmp_path / "results"), str(tmp_path / "results_followup")
    dg = locked_digests()
    write_main_lock(main, dg)
    allg = dict(dg, **{t: "sha256:" + F.TAGS[t][0] + "3" * 52 for t in F.pull_tags()})
    srv = MultiFake(allg, empty={"gemma4:e2b-it-q4_K_M"}, vram={"qwen2.5:32b-instruct-q4_K_M": 0.6})
    monkeypatch.setattr(R, "free_gib", lambda paths: 91)          # tier "without granite3.1-dense:8b"
    try:
        a = ns(out, main, backend="ollama", url=srv.url)
        with pytest.raises(SystemExit, match="disk tier"):
            R.select(a)                                            # no tier recorded: F-0 does not start
        R.decide_tier(a)
        R.cmd_lock(a)
        sel = R.select(a)
        assert sel["slots"]["Gemma"]["selected"] == "gemma3:4b-it-q4_K_M"
        assert "no usable answer" in sel["slots"]["Gemma"]["primary_decision"]["reasons"][0]
        q = sel["scaling"]["qwen2.5:32b-instruct-q4_K_M"]
        assert not q["run"] and "GPU" in q["cause"]
        g = sel["scaling"]["granite3.1-dense:8b-instruct-q4_K_M"]
        assert not g["run"] and g["cause"] == "not run, disk" and srv.state["n_gen"][g and
                                                                                    "granite3.1-dense:8b-instruct-q4_K_M"] == 0
        assert sel["disk_tier"]["name"] == "without granite3.1-dense:8b"
        assert all(sel["scaling"][t]["run"] for t in F.SCALE1 if t != "qwen2.5:32b-instruct-q4_K_M")
        assert all(sel["slots"][k]["selected"] == F.SLOTS[k][0] for k in ("Qwen", "Granite", "Mistral"))
        assert srv.state["n_gen"]["qwen3:4b-instruct-2507-q4_K_M"] == 400
        assert not any(srv.state["n_gen"][t] for t in F.LOCKED_TAGS)          # the smoke never asks a locked tag
        recs, _ = RL.read_jsonl(RL.jsonl_path(out, "F-0", "greenhouse", "chronic", "granite4.1:3b-q4_K_M", "C3"))
        assert all(r["model_digest"] == allg["granite4.1:3b-q4_K_M"] and r["backend_version"] == "0.40.16" for r in recs)
        # a change of a locked digest on the server stops the next block before any request
        srv.state["digests"]["qwen2.5:3b"] = "sha256:changed"
        with pytest.raises(SystemExit, match="not as they were locked"):
            R.run_block(a, "F-R01")
    finally:
        srv.close()


def test_the_driver_holds_both_write_locks(tmp_path):
    main, out = str(tmp_path / "results"), str(tmp_path / "results_followup")
    os.makedirs(main)
    probe = ("import sys; sys.path.insert(0, %r); import run_llm as RL\nwith RL.RunLock(sys.argv[1]): pass" % RUNNER)
    with R.hold_locks(ns(out, main)):
        for d in (main, out):
            r = subprocess.run([sys.executable, "-c", probe, d], capture_output=True, text=True,
                               env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
            assert r.returncode != 0 and "already running" in r.stderr
    r = subprocess.run([sys.executable, "-c", probe, main], env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    assert r.returncode == 0



# ----------------------------------------------------------------------------- unattended operation
def http_like(digests):
    """A server object with the real-backend name over the mock model (answers) and the given digests."""
    return FakeServer(dict(digests))


def real_setup(tmp_path, extra=()):
    main, out = str(tmp_path / "results"), str(tmp_path / "results_followup")
    dg = locked_digests()
    write_main_lock(main, dg)
    allg = dict(dg, **{t: "sha256:" + F.TAGS[t][0] + "4" * 52 for t in F.pull_tags()})
    os.makedirs(out)
    lock = {t: dict(digest=d, details={}, locked_at="x", ollama="0.40.16") for t, d in allg.items()}
    json.dump(lock, open(os.path.join(out, "models.lock.json"), "w"))
    return main, out, allg


def test_hard_stop_timer_rings(monkeypatch):
    import datetime
    import time as _t
    now = datetime.datetime.now(datetime.timezone.utc)
    monkeypatch.setattr(F, "HARD_STOP_UTC", (now + datetime.timedelta(seconds=1)).isoformat())
    with pytest.raises(R.HardStop):
        with R.hard_stop_timer(ns("x", "y", backend="ollama")):
            _t.sleep(5)
    monkeypatch.setattr(F, "HARD_STOP_UTC", (now - datetime.timedelta(seconds=1)).isoformat())
    with pytest.raises(R.HardStop):
        with R.hard_stop_timer(ns("x", "y", backend="ollama")):
            pass


def test_hard_stop_handler_records_and_packs(tmp_path, monkeypatch):
    out, main = str(tmp_path / "f"), str(tmp_path / "m")

    def ring(a):
        raise R.HardStop()
    monkeypatch.setattr(R, "select", ring)
    R.cmd_run(ns(out, main))
    ev = [e for e in R.manifest_events(out, "F-0") if e.get("event") == "hard_stop"]
    assert len(ev) == 1
    assert any(f.startswith("f_") and f.endswith(".zip") for f in os.listdir(tmp_path))


def test_an_outage_is_waited_out_for_all_retries(tmp_path, monkeypatch):
    main, out, allg = real_setup(tmp_path)
    srv = FakeServer(allg)
    srv.down = 3                                             # the next three identity checks find the server down
    real_version, real_digest = srv.version, srv.digest

    def version():
        if srv.down > 0:
            srv.down -= 1
            return "unknown (connection refused)"
        return real_version()

    def digest(m):
        if srv.down > 0:
            raise backends.BackendError("Ollama does not answer")
        return real_digest(m)
    srv.version, srv.digest = version, digest
    monkeypatch.setattr(backends, "make", lambda name, **kw: srv)
    for t in F.smoke_candidates():
        write_smoke(out, t)
    R.select(ns(out, main, backend="mock"))
    sel = json.load(open(F.selection_path(out)))
    sel["backend"] = "ollama"
    os.remove(F.selection_path(out))
    json.dump(sel, open(F.selection_path(out), "w"))
    R.run_block(ns(out, main, backend="ollama", outage_retries=5), "F-E1b")
    done, exp, _ = R.block_progress(out, "F-E1b")
    assert done == exp == 6000
    srv.down = 99                                            # down for longer than the retries: a stop, not a pass
    with pytest.raises(SystemExit, match="no answer"):
        R.run_block(ns(out, main, backend="ollama", outage_retries=2), "F-E1a")


def test_a_row_without_usable_answer_is_stored_invalid_and_the_block_goes_on(tmp_path, monkeypatch):
    class OneBad(backends.MockBackend):
        def generate(self, model, prompt, schema, seed, temperature=0.0, num_predict=48):
            # scattered rows (about one in fifty; twenty in a row would be an outage, tested below)
            if model == "llama3.1:8b" and int(hashlib.sha256(prompt.encode()).hexdigest(), 16) % 50 == 0:
                return "", {"done_reason": "length"}
            return super().generate(model, prompt, schema, seed, temperature, num_predict)
    monkeypatch.setattr(backends, "make", lambda name, **kw: OneBad())
    out, main = str(tmp_path / "f"), str(tmp_path / "m")
    for t in F.smoke_candidates():
        write_smoke(out, t)
    R.select(ns(out, main))
    R.run_block(ns(out, main), "F-E1b")
    done, exp, _ = R.block_progress(out, "F-E1b")
    assert done == exp == 6000
    recs = []
    for c in ("C2", "C2r"):
        for rg in ("burst", "chronic"):
            recs += RL.read_jsonl(RL.jsonl_path(out, "F-E1b", "greenhouse", rg, "llama3.1:8b", c))[0]
    bad = [r for r in recs if r.get("transport_failure")]
    assert bad and all(r["valid"] is False and r["states"] is None for r in bad)
    assert not os.path.exists(main) or set(os.listdir(main)) <= {"run.lock"}     # nothing written for the main study


def test_pull_retries_and_fails_loudly(tmp_path, monkeypatch):
    main, out = str(tmp_path / "main"), str(tmp_path / "fu")
    dg = locked_digests()
    write_main_lock(main, dg)
    srv = FakeServer(dict(dg))
    monkeypatch.setattr(backends, "make", lambda name, **kw: srv)
    monkeypatch.setattr(R, "free_gib", lambda paths: 100)
    monkeypatch.setattr(R, "main_ready", lambda a: None)
    sleeps, tries = [], collections.Counter()
    monkeypatch.setattr(R.time, "sleep", lambda s: sleeps.append(s))

    def flaky(cmd):
        t = cmd[2]
        tries[t] += 1
        ok = t != "granite4:3b" and not (t == "gemma3:4b-it-q4_K_M" and tries[t] < 3)
        if ok:
            srv.digests[t] = "sha256:" + F.TAGS[t][0] + "1" * 52
        return subprocess.CompletedProcess(cmd, 0 if ok else 1)
    R.cmd_pull(ns(out, main, backend="ollama"), runner=flaky)
    assert tries["granite4:3b"] == R.PULL_ATTEMPTS and tries["gemma3:4b-it-q4_K_M"] == 3 and sleeps
    # the failure is recorded once, with its cause; it is not pulled again
    acc = json.load(open(R.accepted_path(out)))
    assert acc["tags"] == {"granite4:3b": "pull failed"} and acc["time"]
    R.cmd_pull(ns(out, main, backend="ollama"), runner=flaky)
    assert tries["granite4:3b"] == R.PULL_ATTEMPTS
    # F-0 still refuses while a tag is missing that the record does not list (nothing is frozen into selection.json)
    R.cmd_lock(ns(out, main, backend="ollama"))
    srv.digests.pop("gemma3:4b-it-q4_K_M")
    with pytest.raises(SystemExit, match="gemma3:4b-it-q4_K_M"):
        R.select(ns(out, main, backend="ollama"))
    assert not os.path.exists(F.selection_path(out))


def test_mock_refuses_the_real_results_folder_and_real_refuses_a_mock_selection(tmp_path, monkeypatch):
    # the defaults point into a temporary folder here, so that a broken guard could not write into the repository
    monkeypatch.setattr(F, "OUT_DIR", str(tmp_path / "default_followup"))
    monkeypatch.setattr(F, "MAIN_OUT_DIR", str(tmp_path / "default_main"))
    with pytest.raises(SystemExit, match="mock"):
        R.main(["run", "--backend", "mock"])
    assert not os.path.exists(F.OUT_DIR) and not os.path.exists(F.MAIN_OUT_DIR)
    for inside in (os.path.join(F.HERE, "x"), os.path.join(RUNNER, "results_x")):
        assert R.mock_refusal(inside, str(tmp_path / "m")) and R.mock_refusal(str(tmp_path / "o"), inside)
    assert R.mock_refusal(str(tmp_path / "o"), str(tmp_path / "m")) is None
    main, out, allg = real_setup(tmp_path)
    with pytest.raises(SystemExit, match="mock"):
        R.main(["run", "--backend", "mock", "--out", out, "--main-out", main])
    out2 = str(tmp_path / "o2")
    for t in F.smoke_candidates():
        write_smoke(out2, t)
    R.select(ns(out2, main))
    with pytest.raises(SystemExit, match="mock"):
        R.select(ns(out2, main, backend="ollama"))


def test_no_p_value_without_a_registered_test():
    import score_followup as SF
    rng = np.random.default_rng(1)

    def rows(R_):
        return [{q: dict(value=float(rng.normal(0.01, 0.01))) for q in SF.QUANTS} | dict(evaluable=True) for _ in range(R_)]
    for R_, tested in ((6, False), (8, True)):
        res = SF.across(rows(R_), {q: dict(value=0.02) for q in SF.QUANTS}, R_)
        for q in SF.QUANTS:
            s = res[q]
            assert {"mean", "median", "min", "max", "t_interval", "rank_of_published_among_R_plus_1",
                    "n_same_sign_as_published", "prediction_interval"} <= set(s)
            has_p = "p_t" in s or "p_sign_flip" in s
            assert has_p == (tested and q in SF.FR_TESTS), (R_, q)


def test_writes_of_one_way_records_are_atomic(tmp_path, monkeypatch):
    fp = str(tmp_path / "x.json")
    R.write_once(fp, {"a": 1})
    with pytest.raises(FileExistsError):
        R.write_once(fp, {"a": 2})
    assert json.load(open(fp)) == {"a": 1} and os.listdir(tmp_path) == ["x.json"]


@needs_tracked_inputs
def test_installer_stops_clearly_without_a_server_and_finishes_in_a_dry_run(tmp_path, complete_main):
    run_dir, env = install_env(tmp_path, complete_main)
    script = os.path.join(F.HERE, "install_followup.sh")
    r = subprocess.run(["bash", script], env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "Ollama does not answer" in r.stderr + r.stdout
    assert "Installation finished" not in r.stdout
    r = subprocess.run(["bash", script], env=dict(env, SKIP_PULL="1"), capture_output=True, text=True)
    assert r.returncode == 0 and "Installation finished" in r.stdout, r.stdout + r.stderr
    assert sorted(os.listdir(run_dir / "followup"))[:3] == ["MANIFEST.sha256", "README.md", "cells_followup.py"]



# ----------------------------------------------------------------------------- the study design
def test_disk_tier_is_decided_once_and_cut_tags_are_never_pulled(tmp_path, monkeypatch):
    out = str(tmp_path / "fu")
    a = ns(out, str(tmp_path / "m"))
    monkeypatch.setattr(R, "free_gib", lambda paths: 80)
    t = R.decide_tier(a)
    assert t["name"] == "also without gemma2:27b" and set(t["cut"]) == {"granite3.1-dense:8b-instruct-q4_K_M",
                                                                       "gemma2:27b-instruct-q4_0"}
    monkeypatch.setattr(R, "free_gib", lambda paths: 500)
    assert R.decide_tier(a)["name"] == t["name"]                       # recorded once
    ev = [e for e in R.manifest_events(out, "F-0") if e["event"] == "disk_tier"]
    assert len(ev) == 1 and ev[0]["free_gib"] == 80
    assert "disk tier" in R.refuse_pull("gemma2:27b-instruct-q4_0", t["cut"])
    assert "gemma2:27b-instruct-q4_0" not in R.active_tags(out) and "qwen2.5:32b-instruct-q4_K_M" in R.active_tags(out)
    assert set(R.smoked_models(out)) == set(R.smoked_models(out)) - set(t["cut"])
    for m in F.smoke_candidates():
        if m not in t["cut"]:
            write_smoke(out, m)
    sel = R.select(a)
    assert sel["scaling"]["gemma2:27b-instruct-q4_0"] == dict(small_member="gemma2:2b", block="F-S1", run=False,
                                                             cause="not run, disk", decision=None)
    assert "gemma2:27b-instruct-q4_0" not in sel["smoked"] and sel["disk_tier"]["name"] == t["name"]


@pytest.mark.parametrize("model,wall,ok", [("qwen2.5:7b-instruct-q4_K_M", 2.99, True), ("qwen2.5:7b-instruct-q4_K_M", 3.01, False),
                                          ("granite4.1:3b-q4_K_M", 1.0, True), ("granite4.1:3b-q4_K_M", 1.01, False)])
def test_smoke_cap_per_block(tmp_path, model, wall, ok):
    out = str(tmp_path)
    write_smoke(out, model, wall=wall)
    assert R.smoke_decision(ns(out, out), model)["ok"] is ok


def test_size_trend_by_hand():
    import score_followup as SF
    rng = np.random.default_rng(3)
    pts = [(3, 0.10, 0.10 + rng.normal(0, 0.01, 50)), (7, 0.08, 0.08 + rng.normal(0, 0.01, 50)),
           (14, 0.05, 0.05 + rng.normal(0, 0.01, 50)), (32, 0.02, 0.02 + rng.normal(0, 0.01, 50))]
    t = SF.trend(pts)
    x, y = np.log2([3, 7, 14, 32]), np.array([0.10, 0.08, 0.05, 0.02])
    assert abs(t["slope_per_doubling"] - np.polyfit(x, y, 1)[0]) < 1e-12
    assert t["sign"] == -1 and t["monotone"] and abs(t["end_point_contrast"] + 0.08) < 1e-12
    reps = np.column_stack([p[2] for p in pts])
    assert np.allclose(t["slope_ci95"], S_ci([np.polyfit(x, r, 1)[0] for r in reps]))
    assert not SF.trend([(2, 0.1, np.zeros(5)), (9, 0.2, np.zeros(5)), (27, 0.15, np.zeros(5))])["monotone"]


def S_ci(v):
    import score as S
    return S.ci(np.asarray(v))


def test_template_check_counts_rows_with_another_prompt_token_count(tmp_path):
    import score_followup as SF
    out, main = str(tmp_path / "fu"), str(tmp_path / "main")
    m = "gemma2:9b-instruct-q4_0"
    for c in ("C1", "C3", "C4"):
        for d, run, model in ((main, "G-1", "gemma2:2b"), (out, "F-S1", m)):
            fp = RL.jsonl_path(d, run, "greenhouse", "burst", model, c)
            os.makedirs(os.path.dirname(fp), exist_ok=True)
            with open(fp, "w") as f:
                for u in range(10):
                    bump = int(d == out and c == "C3" and u < 2)
                    f.write(json.dumps(dict(row_uid=u, rep=0, prompt_eval_count=300 + u + bump)) + "\n")
    r = SF.template_check(out, main, "F-S1", m, [F.BURST])
    assert r == dict(rows_compared=30, rows_differ=2, confound="template differs from the small member")


def test_followup_work_orders_cover_twenty_seeds():
    man = json.load(open(os.path.join(F.WORK_DIR, F.MANIFEST)))
    for s_ in F.SEEDS:
        for rg in F.REAL_REGIMES:
            ds, crg = F.real_cell(rg, s_)
            meta = json.load(open(F.meta_path(ds, crg)))
            assert meta["realisation"]["seed"] == s_ and meta["calibration_check"]["before"]["passes"]
            assert os.path.basename(F.work_path(ds, crg)) in man


# ----------------------------------------------------------------------------- unattended operation (2)
@contextlib.contextmanager
def own_tmux(tmp_path):
    """A tmux server of its own (socket in a temporary folder), so that no other tmux instance is touched."""
    import shutil as sh
    if not sh.which("tmux"):
        pytest.skip("tmux is not installed")
    import tempfile
    d = tempfile.mkdtemp(prefix="tmux")                    # short path: the socket name has a length limit
    env = {k: v for k, v in os.environ.items() if k != "TMUX"}
    env["TMUX_TMPDIR"] = d
    try:
        yield env
    finally:
        subprocess.run(["tmux", "kill-server"], env=env, capture_output=True)
        sh.rmtree(d, ignore_errors=True)


def tmux(env, *args):
    return subprocess.run(["tmux", *args], env=env, capture_output=True, text=True)


def finished_study_session(env, run_dir):
    """The tmux instance of the main study as server/study.sh leaves it after run_all.py has ended: the pane shell
    waits for Enter, and its command line (and that of the tmux server) still names run_all.py."""
    import time as _t
    py = os.path.join(run_dir, ".venv", "bin", "python")
    cmd = f"{py} run_all.py --help 2>&1 | tee -a study.log; echo; echo '[finished: press Enter to close]'; read -r _"
    assert tmux(env, "new-session", "-d", "-s", "sight", "-c", str(run_dir), cmd).returncode == 0
    for _ in range(300):
        if "[finished" in tmux(env, "capture-pane", "-p", "-t", "=sight:").stdout:
            return
        _t.sleep(0.1)
    pytest.fail("the study session did not finish")


def test_only_interpreters_running_a_program_of_the_study_count_as_running(tmp_path):
    for argv, yes in (
            (["tmux", "new-session", "-d", "-s", "sight", ".venv/bin/python run_all.py 2>&1 | tee -a study.log"], False),
            (["sh", "-c", ".venv/bin/python run_all.py 2>&1 | tee -a study.log; read -r _"], False),
            (["bash", "study.sh", "all"], False),
            (["tee", "-a", "run_all.py.log"], False),
            ([".venv/bin/python", "run_all.py", "--extra-cells"], True),
            (["/usr/bin/python3.13", "-u", "/home/x/sight_run/run_llm.py", "run", "G-1"], True),
            (["python3", "-X", "utf8", "bench.py"], True),
            (["python", "run_followup.py", "run"], True),
            (["python", "score.py", "--detector"], True),
            (["python", "-c", "import run_all"], False),
            (["python", "-m", "pytest", "run_all.py"], False),
            (["python", "other.py", "run_all.py"], False)):
        assert R.is_study_process(argv) is yes, argv
    # live: a running interpreter is found; the finished tmux instance of the main study is not
    prog = tmp_path / "run_all.py"
    prog.write_text("import time\ntime.sleep(60)\n")
    p = subprocess.Popen([sys.executable, str(prog)], env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    try:
        assert p.pid in [q for q, _ in R.study_processes()]
    finally:
        p.kill()
        p.wait()
    run_dir = tmp_path / "run"
    (run_dir / ".venv" / "bin").mkdir(parents=True)
    os.symlink(sys.executable, run_dir / ".venv" / "bin" / "python")
    (run_dir / "run_all.py").write_text("")
    with own_tmux(tmp_path) as env:
        finished_study_session(env, run_dir)
        names = subprocess.run(["pgrep", "-af", "run_all"], capture_output=True, text=True).stdout
        assert "read -r _" in names                       # the pane shell names run_all.py ...
        assert R.study_processes() == []                  # ... but is not a running program of the study


def install_env(tmp_path, complete_main=None, zip_too=True):
    """A copy of the frozen runner package with the main study's results."""
    import shutil as sh
    repo = os.path.abspath(os.path.join(F.HERE, ".."))
    runner_src = os.path.join(repo, "runner")
    if not os.path.isdir(runner_src):
        pytest.skip("runner package not found in working tree")
    run_dir = tmp_path / "sight_run"
    sh.copytree(runner_src, run_dir, ignore=sh.ignore_patterns("__pycache__", ".venv", "results*"))
    os.symlink(os.path.dirname(os.path.dirname(sys.executable)), run_dir / ".venv")
    if complete_main:
        sh.copytree(os.path.join(complete_main, "results"), run_dir / "results")
        if zip_too:
            for z in os.listdir(complete_main):
                if z.endswith(".zip"):
                    sh.copy2(os.path.join(complete_main, z), run_dir / z)
    import tempfile
    env = dict(os.environ, RUN_DIR=str(run_dir), SOURCE_TREE=repo, OLLAMA_HOST_URL="http://127.0.0.1:9",
               PYTHONDONTWRITEBYTECODE="1", TMUX_TMPDIR=tempfile.mkdtemp(prefix="tmux"))  # never the real tmux server
    env.pop("TMUX", None)
    return run_dir, env


def test_main_study_state_lists_exactly_what_is_missing(mock_main, complete_main, tmp_path):
    miss = R.main_missing(mock_main)
    assert miss[0].startswith("G-0 is not complete")
    assert [m.split(":")[0] for m in miss[1:3]] == ["G-6r", "G-7"]
    assert "score.json is missing" in miss[3] and "no results zip" in miss[4] and len(miss) == 5
    assert R.main_missing(os.path.join(complete_main, "results")) == []
    assert R.main_missing(str(tmp_path / "nothing"))[0].endswith("does not exist")
    assert C.CUT_RULE["active"] is False and "G-X" in C.PRIORITY      # nothing of the package state is changed
    # a zip older than score.json is not a pack of the scored study
    import shutil as sh
    m2 = tmp_path / "m2"
    sh.copytree(os.path.join(complete_main, "results"), m2 / "results")
    z = [f for f in os.listdir(complete_main) if f.endswith(".zip")][0]
    sh.copy2(os.path.join(complete_main, z), m2 / z)
    os.utime(m2 / z, (1, 1))
    assert R.main_missing(str(m2 / "results")) == [R.main_missing(str(m2 / "results"))[0]]
    assert "newer than score.json" in R.main_missing(str(m2 / "results"))[0]


def test_pull_and_run_refuse_before_the_main_study_is_complete_and_packed(mock_main, tmp_path, monkeypatch):
    main_out, out = str(tmp_path / "results"), str(tmp_path / "results_followup")
    import shutil as sh
    sh.copytree(mock_main, main_out)
    dg = locked_digests()
    write_main_lock(main_out, dg)
    srv = FakeServer(dict(dg))
    monkeypatch.setattr(backends, "make", lambda name, **kw: srv)
    monkeypatch.setattr(R, "free_gib", lambda paths: 100)
    with pytest.raises(SystemExit) as e:
        R.cmd_pull(ns(out, main_out, backend="ollama"), runner=lambda c: pytest.fail("pulled"))
    assert "G-7" in str(e.value.code) and "score.json" in str(e.value.code) and "Nothing was pulled" in str(e.value.code)
    assert not os.path.exists(F.tier_path(out))
    monkeypatch.setattr(F, "HARD_STOP_UTC", "2099-01-01T00:00Z")
    os.makedirs(out)
    json.dump({}, open(F.lock_path(out), "w"))
    with pytest.raises(SystemExit) as e:
        R.cmd_run(ns(out, main_out, backend="ollama"))
    assert "G-0 is not complete" in str(e.value.code) and "Nothing was sent" in str(e.value.code)
    assert sorted(os.listdir(out)) == ["models.lock.json"]


@needs_tracked_inputs
def test_installer_needs_the_finished_and_packed_main_study_and_closes_its_session(tmp_path, complete_main):
    script = os.path.join(F.HERE, "install_followup.sh")
    run_dir, env = install_env(tmp_path, complete_main, zip_too=False)
    with own_tmux(tmp_path) as tenv:
        env.update(TMUX_TMPDIR=tenv["TMUX_TMPDIR"])
        env.pop("TMUX", None)
        finished_study_session(tenv, run_dir)
        r = subprocess.run(["bash", script], env=dict(env, SKIP_PULL="1"), capture_output=True, text=True)
        assert r.returncode != 0 and "no results zip" in r.stdout and "complete and packed" in r.stderr
        assert "a program of the study is running" not in r.stdout
        assert tmux(tenv, "has-session", "-t", "=sight").returncode == 0          # not closed
        assert not (run_dir / "followup").exists()                                # nothing copied
        z = [f for f in os.listdir(complete_main) if f.endswith(".zip")][0]
        import shutil as sh
        sh.copy2(os.path.join(complete_main, z), run_dir / z)
        r = subprocess.run(["bash", script], env=dict(env, SKIP_PULL="1"), capture_output=True, text=True)
        assert r.returncode == 0 and "Installation finished" in r.stdout, r.stdout + r.stderr
        assert "session sight has finished" in r.stdout
        assert tmux(tenv, "has-session", "-t", "=sight").returncode != 0          # closed


def test_launcher_needs_the_finished_and_packed_main_study_and_closes_its_session(tmp_path, complete_main):
    import shutil as sh
    run_dir, env = install_env(tmp_path, complete_main, zip_too=False)
    r = subprocess.run(["bash", os.path.join(F.HERE, "install_followup.sh")], env=dict(env, SKIP_PULL="1"),
                       capture_output=True, text=True)
    assert r.returncode != 0                                                     # no zip yet: not installed
    sh.copytree(F.HERE, run_dir / "followup", ignore=sh.ignore_patterns("__pycache__"))
    launcher = str(run_dir / "followup" / "followup.sh")
    with own_tmux(tmp_path) as tenv:
        env.update(TMUX_TMPDIR=tenv["TMUX_TMPDIR"])
        env.pop("TMUX", None)
        finished_study_session(tenv, run_dir)
        r = subprocess.run(["bash", launcher, "run"], env=env, capture_output=True, text=True)
        assert r.returncode != 0 and "no results zip" in r.stdout and "running" not in r.stdout, r.stdout
        assert tmux(tenv, "has-session", "-t", "=sight").returncode == 0
        assert tmux(tenv, "has-session", "-t", "=sight_followup").returncode != 0
        z = [f for f in os.listdir(complete_main) if f.endswith(".zip")][0]
        sh.copy2(os.path.join(complete_main, z), run_dir / z)
        r = subprocess.run(["bash", launcher, "run"], env=env, capture_output=True, text=True)
        assert r.returncode == 0 and "Started in the background" in r.stdout, r.stdout + r.stderr
        assert tmux(tenv, "has-session", "-t", "=sight").returncode != 0
        assert tmux(tenv, "has-session", "-t", "=sight_followup").returncode == 0


def test_smoke_test_of_a_model_ends_at_its_first_row_without_a_usable_answer(tmp_path, monkeypatch):
    calls = collections.Counter()

    class Broken(backends.MockBackend):
        def generate(self, model, prompt, schema, seed, temperature=0.0, num_predict=48):
            calls[model] += 1
            if model == "qwen2.5:14b-instruct-q4_K_M":                 # the server cannot load it (HTTP 500)
                raise backends.BackendError("HTTP 500: model runner has unexpectedly stopped")
            return super().generate(model, prompt, schema, seed, temperature, num_predict)
    monkeypatch.setattr(backends, "make", lambda name, **kw: Broken())
    out = str(tmp_path / "fu")
    os.makedirs(out)
    sel = R.select(ns(out, str(tmp_path / "m")))
    assert calls["qwen2.5:14b-instruct-q4_K_M"] == 1
    q = sel["scaling"]["qwen2.5:14b-instruct-q4_K_M"]
    assert not q["run"] and "no usable answer" in q["cause"]
    ev = [e for e in R.manifest_events(out, "F-0") if e.get("model") == "qwen2.5:14b-instruct-q4_K_M"]
    assert [e["event"] for e in ev if e["event"] != "start"][:2] == ["no_usable_answer", "smoke_stop"]
    B = F.BLOCK["F-0"]
    assert not any(RL.read_jsonl(RL.jsonl_path(out, "F-0", *B["cells"][0], "qwen2.5:14b-instruct-q4_K_M", c))[0]
                   for c in B["conditions"])                         # nothing stored for it


class Fault(backends.MockBackend):
    """Mock model whose requests from call `start` on give no usable answer (for `length` calls; None: for ever)."""

    def __init__(self, start, length=None, model=None):
        super().__init__()
        self.start, self.length, self.model, self.n = start, length, model, 0

    def generate(self, model, prompt, schema, seed, temperature=0.0, num_predict=48):
        if self.model in (None, model):
            self.n += 1
            if self.n >= self.start and (self.length is None or self.n < self.start + self.length):
                return "", {"done_reason": "stop"}
        return super().generate(model, prompt, schema, seed, temperature, num_predict)


def scored_rows(out, run):
    recs = []
    for root, _, files in os.walk(os.path.join(out, run)):
        for f in files:
            if f.endswith(".jsonl") and f != "manifest.jsonl":
                recs += RL.read_jsonl(os.path.join(root, f))[0]
    return recs


def test_a_fault_of_twenty_rows_in_a_row_is_an_outage_and_its_rows_are_asked_again(tmp_path, monkeypatch):
    out, main = str(tmp_path / "f"), str(tmp_path / "m")
    for t in F.smoke_candidates():
        write_smoke(out, t)
    R.select(ns(out, main))
    srv = Fault(1000, 25, model="llama3.1:8b")                      # 25 requests in a row fail, then it recovers
    monkeypatch.setattr(backends, "make", lambda name, **kw: srv)
    R.run_block(ns(out, main, outage_retries=8), "F-E1b")
    done, exp, _ = R.block_progress(out, "F-E1b")
    recs = scored_rows(out, "F-E1b")
    assert done == exp == 6000 == len(recs)                         # every row once, none stored without an answer
    assert not any(r.get("transport_failure") for r in recs)
    ev = R.manifest_events(out, "F-E1b")
    assert sum(e["event"] == "no_usable_answer" for e in ev) == 25
    assert [e["rows_not_stored"] for e in ev if e["event"] == "outage_rows"][0] == 20
    assert sum(e["event"] == "stop_backend" for e in ev) == 6       # the first outage, then one per failed row again


def test_fewer_than_twenty_rows_in_a_row_are_stored_invalid_and_logged(tmp_path, monkeypatch):
    out, main = str(tmp_path / "f"), str(tmp_path / "m")
    for t in F.smoke_candidates():
        write_smoke(out, t)
    R.select(ns(out, main))
    srv = Fault(1000, 19, model="llama3.1:8b")
    monkeypatch.setattr(backends, "make", lambda name, **kw: srv)
    R.run_block(ns(out, main, outage_retries=0), "F-E1b")
    recs = scored_rows(out, "F-E1b")
    bad = [r for r in recs if r.get("transport_failure")]
    assert len(recs) == 6000 and len(bad) == 19 and all(r["raw"] == R.NO_ANSWER_TEXT and not r["valid"] for r in bad)
    assert len({(r["row_uid"], r["condition"], r["regime"]) for r in recs}) == 6000
    assert sum(e["event"] == "no_usable_answer" for e in R.manifest_events(out, "F-E1b")) == 19


def test_an_outage_longer_than_the_retries_stops_with_a_record_and_a_zip(tmp_path, monkeypatch):
    out, main = str(tmp_path / "f"), str(tmp_path / "m")
    for t in F.smoke_candidates():
        write_smoke(out, t)
    R.select(ns(out, main))
    srv = Fault(1000)                                               # from call 1000 on, nothing usable
    monkeypatch.setattr(backends, "make", lambda name, **kw: srv)
    with pytest.raises(SystemExit, match="STOPPED at F-R01"):
        R.cmd_run(ns(out, main, outage_retries=2))
    ev = [e for e in R.manifest_events(out, "F-0") if e["event"] == "followup_stopped"]
    assert len(ev) == 1 and "F-R01" in ev[0]["reason"]
    assert any(f.startswith("f_") and f.endswith(".zip") for f in os.listdir(tmp_path))
    recs = scored_rows(out, "F-R01")
    assert len(recs) == 999 and not any(r.get("transport_failure") for r in recs)


def test_a_model_not_fully_on_the_gpu_in_a_scored_block_stops_with_a_record_and_a_zip(tmp_path, monkeypatch):
    out, main = str(tmp_path / "f"), str(tmp_path / "m")
    for t in F.smoke_candidates():
        write_smoke(out, t)
    R.select(ns(out, main))

    class Partial(backends.MockBackend):
        def gpu_placement(self, model):
            return {"size": 100, "size_vram": 90}
    monkeypatch.setattr(backends, "make", lambda name, **kw: Partial())
    with pytest.raises(SystemExit, match="NOT FULLY ON THE GPU"):
        R.cmd_run(ns(out, main))
    ev = [e for e in R.manifest_events(out, "F-0") if e["event"] == "followup_stopped"]
    assert len(ev) == 1 and "GPU" in ev[0]["reason"]
    assert any(f.startswith("f_") and f.endswith(".zip") for f in os.listdir(tmp_path))
    assert len(scored_rows(out, "F-R01")) == 1                      # one answer, then the stop; no CPU run


def test_a_failed_pull_or_another_id_is_a_cause_of_that_model_only(tmp_path, monkeypatch):
    main, out = str(tmp_path / "results"), str(tmp_path / "results_followup")
    dg = locked_digests()
    write_main_lock(main, dg)
    srv = FakeServer(dict(dg))
    monkeypatch.setattr(backends, "make", lambda name, **kw: srv)
    monkeypatch.setattr(R, "free_gib", lambda paths: 100)
    monkeypatch.setattr(R, "main_ready", lambda a: None)
    monkeypatch.setattr(R.time, "sleep", lambda s: None)
    failed = {"gemma4:e2b-it-q4_K_M", "qwen2.5:14b-instruct-q4_K_M"}
    other = {"qwen3:4b-instruct-2507-q4_K_M"}

    def pull(cmd):
        t = cmd[2]
        if t in failed:
            return subprocess.CompletedProcess(cmd, 1)
        srv.digests[t] = "sha256:" + ("abcdefabcdef" if t in other else F.TAGS[t][0]) + "5" * 52
        return subprocess.CompletedProcess(cmd, 0)
    a = ns(out, main, backend="ollama")
    R.cmd_pull(a, runner=pull)                                       # the installation goes on
    acc = R.accepted(out)
    assert acc == {"gemma4:e2b-it-q4_K_M": "pull failed", "qwen2.5:14b-instruct-q4_K_M": "pull failed",
                   "qwen3:4b-instruct-2507-q4_K_M": "12-hex id abcdefabcdef differs from "
                                                    + F.TAGS["qwen3:4b-instruct-2507-q4_K_M"][0]}
    assert [e for e in R.manifest_events(out, "F-0") if e["event"] == "pull_accepted"][0]["tags"] == acc
    with pytest.raises(FileExistsError):
        R.write_once(R.accepted_path(out), {})                       # one way
    R.cmd_lock(a)
    calls = collections.Counter()
    orig = srv.generate

    def gen(model, *x, **kw):
        calls[model] += 1
        return orig(model, *x, **kw)
    srv.generate = gen
    sel = R.select(a)
    assert sel["slots"]["Gemma"]["selected"] == "gemma3:4b-it-q4_K_M"
    assert sel["slots"]["Gemma"]["primary_decision"]["reasons"] == ["pull failed"]
    assert sel["slots"]["Qwen"]["selected"] is None and "differs" in sel["slots"]["Qwen"]["primary_decision"]["reasons"][0]
    assert sel["scaling"]["qwen2.5:14b-instruct-q4_K_M"]["run"] is False
    assert sel["scaling"]["qwen2.5:14b-instruct-q4_K_M"]["cause"] == "pull failed"
    assert not any(calls[t] for t in failed | other)
    # a change of a locked tag of the main study is still a stop of everything
    srv.digests["gemma2:2b"] = "sha256:moved"
    with pytest.raises(SystemExit, match="not as they were locked"):
        R.cmd_pull(ns(out, main, backend="ollama", tags=["gemma3:4b-it-q4_K_M"]), runner=pull)
