"""Identity checks during a run, pinned files, completeness of the first measurement, the second accounting
(HAR-hold), the extension block G-X, the same-pairs baseline and the loss-realisation command.

The HTTP tests talk to a fake Ollama server inside the test process.  Mock output is not data.
"""
import json
import os
import shutil

import numpy as np
import pytest

import backends
import bench
import config as C
import prompts
import run_llm as RL
import score as S
from conftest import RAW
from test_safeguards import FakeOllama, fake, fake_args, locked, recs_of, run   # noqa: F401  (fake is a fixture)

A = pytest.approx
BURST = "fcc24e9b2f716ed53a2195e0754cd2261263416c0c05af2bbf3943c8e7d2e8c4"
CHRONIC = "a7b9102df7db63a4714c237e547abef38999ee74127146a99ad940af1061c680"


@pytest.fixture(autouse=True)
def _cut_rule_off():
    yield
    C.apply_cut_rule(False)


# ----------------------------------------------------------------------------- version / digest during a block
def _switch_version_after(monkeypatch, fake_, n, also_fail=False):
    orig = backends.OllamaBackend.generate

    def gen(self, *a, **k):
        if fake_.state["n_gen"] == n and fake_.state["version"] == "0.9.9":
            fake_.state["version"] = "0.9.10"                           # the server is restarted with another version
            if also_fail:
                fake_.state["fail_next"] = 1                           # ... and the request in flight fails once
        return orig(self, *a, **k)
    monkeypatch.setattr(backends.OllamaBackend, "generate", gen)


def test_version_change_with_a_retried_call_stops_before_the_answer_is_stored(tmp_path, fake, monkeypatch):
    out = str(tmp_path)
    locked(fake, out, monkeypatch)
    _switch_version_after(monkeypatch, fake, 4, also_fail=True)
    with pytest.raises(SystemExit) as e:
        run(fake_args(fake, out, 30), monkeypatch)
    assert "Ollama version changed" in str(e.value)
    r = recs_of(out, "C1")
    assert len(r) == 4 and all(x["backend_version"] == "0.9.9" for x in r)       # no answer of the new version is stored
    ev = [json.loads(l) for l in open(os.path.join(out, "G-7", "manifest.jsonl"), encoding="utf-8")]
    assert ev[-1]["event"] == "stop_identity" and ev[-1]["answers_stored_since_last_check"] == 0      # checked after every call


def test_version_and_digest_are_read_again_every_check_every_calls(tmp_path, fake, monkeypatch):
    out = str(tmp_path)
    locked(fake, out, monkeypatch)
    monkeypatch.setattr(C, "CHECK_EVERY", 5)
    _switch_version_after(monkeypatch, fake, 7)                        # silent change, no failed request
    with pytest.raises(SystemExit) as e:
        run(fake_args(fake, out, 30), monkeypatch)
    assert "Ollama version changed" in str(e.value)
    assert len(recs_of(out, "C1")) == 9                                # stopped at the check of call 10, which is not stored
    # digest: same mechanism
    out2 = str(tmp_path / "d")
    fake.state["version"] = "0.9.9"
    locked(fake, out2, monkeypatch)
    orig = backends.OllamaBackend.generate

    def gen(self, *a, **k):
        if len(recs_of(out2, "C1")) == 6:
            fake.state["digest"] = "sha256:bbb"
        return orig(self, *a, **k)
    monkeypatch.setattr(backends.OllamaBackend, "generate", gen)
    with pytest.raises(SystemExit) as e:
        run(fake_args(fake, out2, 30), monkeypatch)
    assert "digest" in str(e.value) and len(recs_of(out2, "C1")) == 9
    assert all(x["model_digest"] == "sha256:aaa" for x in recs_of(out2, "C1"))
    assert C.CHECK_EVERY == 5 and RL.C.RUNS["G-7"]["reps"] == 1


def test_default_check_interval_is_every_call():
    assert C.CHECK_EVERY == 1


def test_server_swap_mid_block_lets_no_foreign_answer_through(tmp_path, fake, monkeypatch):
    """Silent swap (no failed request) after 4 answers, default interval: the run stops after the first call of the
    new server, that answer is not stored, and every stored record carries the version read for its own call."""
    out = str(tmp_path)
    locked(fake, out, monkeypatch)
    seen = []                                                          # server version at each generate request
    orig = backends.OllamaBackend.generate

    def gen(self, *a, **k):
        if fake.state["n_gen"] == 4 and fake.state["version"] == "0.9.9":
            fake.state["version"] = "0.9.10"
        seen.append(fake.state["version"])
        return orig(self, *a, **k)
    monkeypatch.setattr(backends.OllamaBackend, "generate", gen)
    with pytest.raises(SystemExit) as e:
        run(fake_args(fake, out, 30), monkeypatch)
    assert "Ollama version changed" in str(e.value)
    r = recs_of(out, "C1")
    assert seen.count("0.9.10") == 1 and len(r) == seen.count("0.9.9") == 4             # zero foreign answers stored
    assert all(x["backend_version"] == "0.9.9" for x in r)
    ev = [json.loads(l) for l in open(os.path.join(out, "G-7", "manifest.jsonl"), encoding="utf-8")]
    assert ev[-1]["event"] == "stop_identity" and ev[-1]["answers_stored_since_last_check"] == 0
    # the first measurement uses the same check
    out2 = str(tmp_path / "g0")
    fake.state["version"] = "0.9.9"
    seen.clear()
    locked(fake, out2, monkeypatch)
    n0 = fake.state["n_gen"]

    def gen2(self, *a, **k):
        if fake.state["n_gen"] == n0 + 6 and fake.state["version"] == "0.9.9":
            fake.state["version"] = "0.9.10"
        seen.append(fake.state["version"])
        return orig(self, *a, **k)
    monkeypatch.setattr(backends.OllamaBackend, "generate", gen2)
    monkeypatch.setattr("sys.argv", ["bench.py", "--url", fake.url, "--out", out2, "--models", "llama3.2"])
    with pytest.raises(SystemExit) as e:
        bench.main()
    assert "Ollama version changed" in str(e.value)
    r2 = RL.read_jsonl(os.path.join(out2, "G-0", "llama3_2.jsonl"))[0]
    assert len(r2) == seen.count("0.9.9") and seen.count("0.9.10") == 1 and all(x["backend_version"] == "0.9.9" for x in r2)


# ----------------------------------------------------------------------------- decode settings stored and compared
def test_request_fingerprint_is_stored_and_equals_the_body_sent(tmp_path, fake, monkeypatch):
    out = str(tmp_path)
    locked(fake, out, monkeypatch)
    run(fake_args(fake, out, 3), monkeypatch)
    b = fake.state["bodies"][-1]
    opts = {k: v for k, v in b["options"].items() if k != "seed"}
    blob = json.dumps({"options": opts, "format": b["format"], "stream": b["stream"]}, sort_keys=True, separators=(",", ":"))
    import hashlib
    want = hashlib.sha256(blob.encode()).hexdigest()
    assert all(r["request_sha"] == want for r in recs_of(out, "C1"))
    assert want == RL.request_sha({"actuator_keys": ["Fan", "Watering", "WaterPump"]}, "C1", 0.0)


@pytest.mark.parametrize("change", ["num_predict", "repeat_penalty", "num_ctx", "schema"])
def test_changed_decode_settings_stop_the_resume(tmp_path, shipped, monkeypatch, change, capsys):
    out = str(tmp_path)
    args = ["run", "G-7", "--backend", "mock", "--out", out, "--models", "llama3.2", "--no-power", "--limit", "6",
            "--conditions", "C1"]
    run(args, monkeypatch)
    if change == "num_predict":
        monkeypatch.setattr(C, "NUM_PREDICT", 64)
    elif change == "repeat_penalty":
        monkeypatch.setitem(C.DECODE_OPTIONS, "repeat_penalty", 1.1)
    elif change == "num_ctx":
        monkeypatch.setattr(C, "NUM_CTX", 2048)
    else:
        monkeypatch.setattr(prompts, "STATES", ["ON", "OFF", "ABSTAIN", "MAYBE"])
    args[args.index("6")] = "9"
    with pytest.raises(SystemExit) as e:
        run(args, monkeypatch)
    assert "6 answer(s): decode settings differ" in str(e.value) and len(recs_of(out, "C1")) == 6
    capsys.readouterr()
    monkeypatch.setattr("sys.argv", ["run_llm.py", "status", "--backend", "mock", "--out", out])
    RL.main()
    assert "MISMATCH: 6" in [l for l in capsys.readouterr().out.splitlines() if l.startswith("G-7")][0]


# ----------------------------------------------------------------------------- pinned files
def test_pinned_hashes_cover_the_frozen_files_and_match():
    P = C.PINNED_SHA256
    assert P["work"]["workorder_greenhouse_burst.csv"] == BURST and P["work"]["workorder_greenhouse_chronic.csv"] == CHRONIC
    assert {"workorder_greenhouse_burst.meta.json", "workorder_greenhouse_chronic.meta.json",
            "workorder_ext_greenhouse_burst.csv", "workorder_ext_greenhouse_chronic.csv",
            "workorder_ext_greenhouse_burst.meta.json", "workorder_ext_greenhouse_chronic.meta.json",
            "refprev_greenhouse_burst.csv", "refprev_greenhouse_chronic.csv", "sidefiles.sha256.json"} <= set(P["work"])
    assert len(P["snapshots"]) == 27 and set(P["code"]) == {"prompts.py", "requirements.txt"}
    C.check_pinned()
    RL.check_frozen()
    for name, sha in P["work"].items():
        assert C.file_sha_lf(os.path.join(C.WORK_DIR, name)) == sha
    # CR LF line ends (a Windows checkout) give the same hash
    assert C.file_sha_lf(os.path.join(C.HERE, "requirements.txt")) == P["code"]["requirements.txt"]


def test_start_stops_on_a_changed_or_missing_frozen_file(tmp_path, shipped, monkeypatch):
    w = str(tmp_path / "work")
    shutil.copytree(shipped, w)
    monkeypatch.setattr(C, "WORK_DIR", w)
    C.check_pinned()
    args = ["run", "G-7", "--backend", "mock", "--out", str(tmp_path / "o"), "--no-power", "--limit", "2"]
    fp = os.path.join(w, "workorder_greenhouse_chronic.meta.json")
    txt = open(fp, encoding="utf-8").read()
    open(fp, "w", encoding="utf-8", newline="\n").write(txt.replace("smart greenhouse", "smart  greenhouse"))
    with pytest.raises(SystemExit) as e:                               # no stored answer exists yet: still refused
        run(args, monkeypatch)
    assert "Frozen files of the package are not the pinned ones" in str(e.value) and "changed:" in str(e.value)
    assert not os.path.exists(str(tmp_path / "o" / "G-7"))
    open(fp, "w", encoding="utf-8", newline="\r\n").write(txt)        # restored, with Windows line ends: accepted
    C.check_pinned()
    os.rename(os.path.join(w, "workorder_ext_greenhouse_burst.csv"), os.path.join(w, "moved.csv"))
    for main, argv in ((RL.main, ["run_llm.py"] + args), (bench.main, ["bench.py", "--backend", "mock", "--out", str(tmp_path / "o")]),
                       (S.main, ["score.py", "--out", str(tmp_path / "o")])):
        monkeypatch.setattr("sys.argv", argv)
        with pytest.raises(SystemExit) as e:
            main()
        assert "missing:" in str(e.value)


def test_start_stops_when_prompts_py_no_longer_gives_the_frozen_texts(tmp_path, shipped, monkeypatch):
    monkeypatch.setattr(prompts, "T_CASES", prompts.T_CASES.replace("most similar first", "nearest first"))
    with pytest.raises(SystemExit) as e:
        run(["run", "G-7", "--backend", "mock", "--out", str(tmp_path), "--no-power", "--limit", "2"], monkeypatch)
    assert "prompts.py does not produce the frozen prompt texts any more" in str(e.value)
    assert not os.path.exists(str(tmp_path / "G-7"))


def test_prepare_does_not_overwrite_a_frozen_work_order(tmp_path, built, shipped, monkeypatch):
    import prepare
    w = str(tmp_path / "work")
    shutil.copytree(shipped, w)
    monkeypatch.setattr(C, "WORK_DIR", w)
    before = {f: open(os.path.join(w, f), "rb").read() for f in os.listdir(w)}
    monkeypatch.setattr("sys.argv", ["prepare.py"])
    with pytest.raises(SystemExit) as e:
        prepare.main()
    assert "frozen" in str(e.value)
    assert {f: open(os.path.join(w, f), "rb").read() for f in os.listdir(w)} == before
    fp = C.work_path("greenhouse", "burst")
    open(fp, "a", encoding="utf-8").write("x\n")
    with pytest.raises(RuntimeError) as e:
        RL.load_cell("greenhouse", "burst")
    assert "Restore it" in str(e.value) and "do not rebuild" in str(e.value)


# ----------------------------------------------------------------------------- first measurement must be complete
def test_partial_first_measurement_is_not_complete(tmp_path, shipped, monkeypatch, capsys):
    out = str(tmp_path)
    monkeypatch.setattr("sys.argv", ["bench.py", "--backend", "mock", "--out", out])
    bench.main()
    res = json.load(open(os.path.join(out, "G-0", "bench.json")))
    assert res["g0_complete"] is True and res["core_hours_measured"] is not None
    assert all(v["complete"] and v["n_planned"] == 400 for v in res["models"].values())
    # the 8B model stopped during the second pass: 250 of 400 calls
    fp = os.path.join(out, "G-0", "llama3_1-8b.jsonl")
    lines = open(fp, encoding="utf-8").read().splitlines(keepends=True)
    open(fp, "w", encoding="utf-8", newline="\n").write("".join(lines[:250]))
    res = bench.report(out, quiet=True)
    assert res["g0_complete"] is False and res["models"]["llama3.1:8b"]["complete"] is False
    assert res["core_hours_measured"] is None and res["cut_rule_triggered"] is None
    monkeypatch.setattr("sys.argv", ["run_llm.py", "run", "G-1", "--url", "http://127.0.0.1:9", "--out", out])
    with pytest.raises(SystemExit) as e:
        RL.main()
    assert "G-0 report is missing or not complete" in str(e.value)
    # one model only
    out2 = str(tmp_path / "one")
    monkeypatch.setattr("sys.argv", ["bench.py", "--backend", "mock", "--out", out2, "--models", "llama3.2"])
    bench.main()
    assert json.load(open(os.path.join(out2, "G-0", "bench.json")))["g0_complete"] is False
    assert "G-0 is NOT complete" in capsys.readouterr().out


def test_cut_decision_leaves_the_extension_block_out_and_removes_it_first(tmp_path, shipped, monkeypatch):
    out = str(tmp_path)
    monkeypatch.setattr("sys.argv", ["bench.py", "--backend", "mock", "--out", out])
    bench.main()
    res = json.load(open(os.path.join(out, "G-0", "bench.json")))
    assert res["projection"]["G-X"]["calls"] == 38592
    assert res["core_hours_plan_assumption"] == A(113.3, abs=0.1)     # the extension is outside the hours of the decision
    assert C.NOT_IN_CUT_HOURS == ("G-X", "G-8") and C.PRIORITY.index("G-X") == C.PRIORITY.index("G-7") + 1
    C.apply_cut_rule(True)
    assert "G-X" not in C.PRIORITY and "G-3b" not in C.PRIORITY and C.RUNS["G-1"]["sample"] == "n1500"
    with pytest.raises(SystemExit) as e:
        run(["run", "G-X", "--backend", "mock", "--out", out, "--cut-rule"], monkeypatch)
    assert "dropped by the cut rule" in str(e.value)


# ----------------------------------------------------------------------------- GPU placement
def test_model_not_fully_on_the_gpu_stops_the_run(tmp_path, fake, monkeypatch, capsys):
    out = str(tmp_path)
    locked(fake, out, monkeypatch)
    fake.state["vram"] = 48
    with pytest.raises(SystemExit) as e:
        run(fake_args(fake, out, 5), monkeypatch)
    assert "IS NOT FULLY ON THE GPU (48%" in str(e.value)
    assert len(recs_of(out, "C1")) == 1                                # known only once the model is loaded
    run(fake_args(fake, out, 5) + ["--allow-cpu"], monkeypatch)
    assert len(recs_of(out, "C1")) == 5
    fake.state["vram"] = 100
    capsys.readouterr()
    run(fake_args(fake, out, 6), monkeypatch)
    assert "100% on the GPU" in capsys.readouterr().out


# ----------------------------------------------------------------------------- second accounting on real rows
def test_hold_state_accounting_of_the_references_matches_the_separate_analysis(shipped):
    """Sample n2400, burst: gated 5-NN HAR 0.46 %, HAR-hold 2.84 %; ungated 2.86 / 2.86; 5-NN unanimous per actuator
    2.98 (gated) and 3.00 (ungated) under HAR-hold; gated tree 0.19 / 2.57 (figures of an independent script)."""
    T = S.cell_tables("greenhouse", "burst", "n2400")
    R = S.reference_systems(T)
    got = {k: S.metrics(v, T["y"], T["st"], T["shares"], hold=T["keep"]) for k, v in R.items()}
    pct = lambda k, f: round(100 * got[k][f], 2)                       # noqa: E731
    assert (pct(S.KNN_GATED, "HAR"), pct(S.KNN_GATED, "HAR_hold")) == (0.46, 2.84)
    assert (pct(S.KNN_UNGATED, "HAR"), pct(S.KNN_UNGATED, "HAR_hold")) == (2.86, 2.86)
    assert pct("5-NN unanimous per actuator, gated", "HAR_hold") == 2.98
    assert pct("5-NN unanimous per actuator, ungated", "HAR_hold") == 3.00
    assert (pct("control-law tree, gated", "HAR"), pct("control-law tree, gated", "HAR_hold")) == (0.19, 2.57)
    assert got[S.REF_HOLD]["HAR_hold"] == A(T["shares"]["S"]) == got[S.REF_HOLD]["HAR"]
    # the kept state: last delivery on held rows, the delivery before on fresh rows
    held = T["rows"]["k"].to_numpy() > 0
    assert np.array_equal(T["keep"][held], T["hold"][held]) and np.array_equal(T["keep"][~held], T["prev"][~held])
    # the guard does not reduce state error on decision-stale readings: Hh_S stays 100 %
    assert got[S.KNN_GATED]["Hh_S"] == 1.0 and got[S.KNN_GATED]["H_S"] < 0.1


# ----------------------------------------------------------------------------- extension block G-X: the files
@pytest.fixture(scope="module")
def ext_built():
    if not os.path.exists(RAW):
        pytest.skip("raw series not extracted")
    import prepare
    out = {}
    for rg in ("burst", "chronic"):
        ext, meta = prepare.build_ext("greenhouse", rg, write=False)
        out[rg] = (ext, meta, dict(prepare._PERMS[("greenhouse", rg)]))
    return out


@pytest.mark.parametrize("regime", ["burst", "chronic"])
def test_extension_rows_are_the_next_rows_of_the_same_seeded_orders(ext_built, shipped, regime):
    ext, meta, perms = ext_built[regime]
    assert meta["workorder_sha256"] == C.PINNED_SHA256["work"][f"workorder_ext_greenhouse_{regime}.csv"]   # rebuild = shipped file
    assert meta["base_workorder_sha256"] == {"burst": BURST, "chronic": CHRONIC}[regime]
    wo = RL.load_cell("greenhouse", regime)[0]
    base = wo[wo["in_n2400"] == 1]
    small = wo[wo["in_n1500"] == 1]
    xu = ext["row_uid"].to_numpy()
    assert len(set(xu)) == len(xu) and not set(xu) & set(wo["row_uid"])               # no duplicates, none in the base file
    nF, nV = int((base["stratum"] == "F").sum()), int((base["stratum"] == "V").sum())
    target = C.EXT_TARGET[("greenhouse", regime)]
    # nesting: n1500 rows, n2400 rows and the extended sample are prefixes of ONE order per stratum
    assert set(perms["F"][:nF]) == set(base.loc[base["stratum"] == "F", "row_uid"])
    assert set(perms["F"][:int((small["stratum"] == "F").sum())]) == set(small.loc[small["stratum"] == "F", "row_uid"])
    assert set(perms["F"][nF:target["F"]]) == set(ext.loc[ext["stratum"] == "F", "row_uid"])
    if "V" in target:
        assert set(perms["V"][:nV]) == set(base.loc[base["stratum"] == "V", "row_uid"])
        assert set(perms["V"][nV:target["V"]]) == set(ext.loc[ext["stratum"] == "V", "row_uid"])
    else:
        assert (ext["stratum"] == "V").sum() == 0
    assert (ext["stratum"] == "S").sum() == 0                                         # all S rows are in the base sample already
    assert len(ext) == {"burst": 1190, "chronic": 2026}[regime] == meta["n"]
    # weights N_h / n_h sum to the pool size for each sample definition
    N = meta["N_h"]
    assert sum(N.values()) == 15168
    for name in ("n1500", "n2400"):
        assert wo.loc[wo["in_" + name] == 1, "w_" + name].sum() == A(15168)
    T = S.cell_tables("greenhouse", regime, C.EXT_SAMPLE)
    n_h = {h: int((T["st"] == h).sum()) for h in "FVS"}
    assert n_h == meta["n_h_extended_sample"] == {"F": 2400, "V": target.get("V", 800), "S": N["S"]}
    assert sum(N[h] / n_h[h] * n_h[h] for h in "FVS") == 15168
    w = np.array([N[h] / n_h[h] for h in T["st"]])
    assert w.sum() == A(15168)
    x = T["rows"].set_index("row_uid")
    assert np.allclose(x.loc[xu, "w_" + C.EXT_SAMPLE], [N[h] / n_h[h] for h in x.loc[xu, "stratum"]])
    assert len(T["rows"]) == 2400 + len(ext) and T["rows"]["row_uid"].is_unique
    assert T["prev"] is not None and T["keep"].shape == T["y"].shape


@pytest.mark.parametrize("regime", ["burst", "chronic"])
def test_extension_rows_carry_only_information_available_at_the_gateway(ext_built, built, regime):
    """Same checks as for the base work order, on the extension rows: held value = value at the last delivery;
    retrieved cases are delivered knowledge-base slots; and scrambling the truth at every undelivered slot
    changes no prompt-input column of any extension row."""
    import datasets
    import prepare
    ext, meta, _ = ext_built[regime]
    series, d = datasets.load("greenhouse", regime)
    x = series.df[series.signals].to_numpy(float)
    kb_n = meta["N_h"] and series.kb_n
    last = np.maximum.accumulate(np.where(d, np.arange(series.n), -1))
    slot = ext["slot"].to_numpy()
    assert np.array_equal(ext[["held_" + c for c in series.signals]].to_numpy(float), x[last[slot]])
    assert np.array_equal(ext["k"].to_numpy(), slot - last[slot])
    for cell in ext["nb_slots"]:
        sl = json.loads(cell)
        assert len(sl) == 5 and max(sl) < kb_n and all(d[s] for s in sl)
    # scrambled truth at the undelivered slots
    rng = np.random.default_rng(5)
    df2 = series.df.copy()
    und = np.flatnonzero(~d)
    cols = series.signals + series.actuators
    df2.loc[und, cols] = df2.loc[rng.permutation(und), cols].to_numpy()
    orig_loader = datasets.DATASETS["greenhouse"]

    def scrambled(rg=None):
        s_ = orig_loader(rg)
        s_.df = df2
        return s_
    datasets.DATASETS["greenhouse"] = scrambled
    try:
        dfs = prepare.build("greenhouse", regime, verbose=False, write=False)[0].set_index("row_uid")
    finally:
        datasets.DATASETS["greenhouse"] = orig_loader
    keys = meta["actuator_keys"]
    prompt_cols = (["k", "age_minutes", "flag_c005", "flag_markov", "token", "nb_slots"] + ["held_" + c for c in series.signals]
                   + ["tok_" + a for a in keys] + ["votes_" + a for a in keys] + ["tree_" + a for a in keys])
    a_ = ext.set_index("row_uid")[prompt_cols]
    b_ = dfs.loc[ext["row_uid"], prompt_cols]
    assert a_.equals(b_)
    truth = ["true_" + a for a in keys]
    df0 = built[regime][0].set_index("row_uid")                         # control: the truth of the pool did change
    assert (df0[truth].to_numpy() != dfs.loc[df0.index, truth].to_numpy()).any(axis=1).sum() > 100


def test_extension_prompts_are_built_like_the_base_prompts(shipped):
    cell = RL.Cell("greenhouse", "chronic", ext=True)
    rows = RL.sample_rows(cell.wo, "ext")
    assert len(rows) == 2026 and (rows["in_ext"] == 1).all() and cell.sha == C.PINNED_SHA256["work"]["workorder_ext_greenhouse_chronic.csv"]
    row = rows[rows["k"] > 0].iloc[0].to_dict()
    p1, p3, p5 = (prompts.build_prompt(row, c, cell.cfg).split("\n") for c in ("C1", "C3", "C5"))
    flag = prompts.T_FLAG_ON if row["flag_c005"] else prompts.T_FLAG_OFF
    assert p3 == p1[:-2] + [flag] + p1[-2:] and len(p5) == len(p3) + 1
    assert cell.prompt_shas(int(row["row_uid"]), "C3") == {"ext": prompts.prompt_sha("\n".join(p3))}


# ----------------------------------------------------------------------------- extension block: run and scoring rule
def test_extension_run_and_resume(tmp_path, shipped, monkeypatch, capsys):
    out = str(tmp_path)
    args = ["run", "G-X", "--backend", "mock", "--out", out, "--models", "gemma2:2b", "--conditions", "C3", "--limit", "7"]
    run(args, monkeypatch)
    run(args, monkeypatch)
    for rg in ("burst", "chronic"):
        r = RL.read_jsonl(RL.jsonl_path(out, "G-X", "greenhouse", rg, "gemma2:2b", "C3"))[0]
        assert len(r) == 7 and all(x["workorder_sha256"] == C.PINNED_SHA256["work"][f"workorder_ext_greenhouse_{rg}.csv"] for x in r)
    with pytest.raises(SystemExit):
        run(["run", "G-X", "--backend", "mock", "--out", out, "--conditions", "C4"], monkeypatch)       # not a condition of G-X
    capsys.readouterr()
    monkeypatch.setattr("sys.argv", ["run_llm.py", "status", "--backend", "mock", "--out", out])
    RL.main()
    line = [l for l in capsys.readouterr().out.splitlines() if l.startswith("G-X")][0]
    assert line.split("/")[0].split()[-1] == "14" and line.split("/")[1].split()[0] == "38592"


def test_extended_sample_is_used_iff_the_extension_is_complete_in_the_regime(full_mock_ext, tmp_path):
    res = S.score_all(full_mock_ext, n_boot=60)
    assert res["confirmatory_sample"] == {"greenhouse/burst": C.EXT_SAMPLE, "greenhouse/chronic": C.EXT_SAMPLE}
    assert {k: v["state"] for k, v in res["extension"].items()} == {"greenhouse/burst": "complete", "greenhouse/chronic": "complete"}
    fam = res["families"]["confirmatory"]
    assert fam["n_members_declared"] == 45 and fam["n_members_present"] == 42
    where = {f["test"]: set() for f in fam["members"]}
    for f in fam["members"]:
        where[f["test"]].add(f["where"].split("/")[2])
    assert where == {"P1r": {C.EXT_SAMPLE}, "P2k": {C.EXT_SAMPLE}, "P2a": {C.EXT_SAMPLE}, "P6r": {C.EXT_SAMPLE},
                     "P4": {"n1500"}, "P5": {"n1500"}}                 # P4 and P5 stay on n1500
    e = res["cells"]["greenhouse/chronic/" + C.EXT_SAMPLE]
    assert e["n"] == 4426 and e["n_h"] == {"F": 2400, "V": 1600, "S": 426}
    assert set(e["llm"]) == set(C.SMALL) and all(set(v) == {"C1", "C3", "C5"} for v in e["llm"].values())
    assert res["cells"]["greenhouse/burst/" + C.EXT_SAMPLE]["n"] == 3590
    base = res["cells"]["greenhouse/chronic/n2400"]
    assert base["tests"]["P1r"]["llama3.2"]["family"] is None          # the base-sample comparison is now a supplement
    assert e["tests"]["P1r"]["llama3.2"]["family"] == "confirmatory"
    assert e["references"][S.REF_HOLD]["HAR"] == A(e["shares"]["S"])
    md = S.to_markdown(res)
    assert "- greenhouse/chronic: EXTENDED sample (base rows + extension rows); extension block: complete (2026 extension rows)" in md
    # one extension answer missing in chronic: chronic falls back to the base sample, burst keeps the extension
    out = str(tmp_path / "o")
    shutil.copytree(full_mock_ext, out)
    fp = RL.jsonl_path(out, "G-X", "greenhouse", "chronic", "qwen2.5:3b", "C5")
    lines = open(fp, encoding="utf-8").read().splitlines(keepends=True)
    open(fp, "w", encoding="utf-8", newline="\n").write("".join(lines[:-1]))
    held = S.score_all(out, n_boot=20)                                 # chronic is still open: nothing is scored
    assert held["withheld"] == {"open_regimes": ["greenhouse/chronic"]} and held["cells"] == {} and held["families"] == {}
    RL.close_extension(out)                                            # closed as it stands
    res = S.score_all(out, n_boot=20)
    assert "withheld" not in res
    assert res["confirmatory_sample"] == {"greenhouse/burst": C.EXT_SAMPLE, "greenhouse/chronic": "n2400"}
    assert res["extension"]["greenhouse/chronic"]["missing"] == [dict(model="qwen2.5:3b", condition="C5", have=2025, want=2026,
                                                                    rejected_prompt_hash=0, records_in_files=2025)]
    assert "greenhouse/chronic/" + C.EXT_SAMPLE not in res["cells"]    # no partial extension is scored
    fam = res["families"]["confirmatory"]["members"]
    assert {f["where"].split("/")[2] for f in fam if f["test"] == "P1r" and "/chronic/" in f["where"]} == {"n2400"}
    assert {f["where"].split("/")[2] for f in fam if f["test"] == "P1r" and "/burst/" in f["where"]} == {C.EXT_SAMPLE}
    assert len(fam) == 42
    md = S.to_markdown(res)
    assert "- greenhouse/chronic: base sample n2400; extension block: incomplete (2026 extension rows) - the extension answers are NOT used" in md
    assert "extension incomplete: qwen2.5:3b C5: 2025/2026 rows accepted" in md
    # the chronic extension answers go to the additional tables table (descriptive); burst uses them in the main analysis
    sup = res["supplement"]
    assert {e["cell"] for e in sup} == {"greenhouse/chronic"} and len(sup) == 12
    q = [e for e in sup if e["model"] == "qwen2.5:3b" and e["condition"] == "C5"][0]
    assert q["answered"] == 2025 and q["extension_rows"] == 2026 and set(q["strata"]) == {"F", "V"}
    assert q["strata"]["F"]["n"] + q["strata"]["V"]["n"] == 2025
    assert "## Additional rows: extension answers not used in the main analysis (descriptive)" in md
    assert "| greenhouse/chronic | qwen2.5:3b | C5 | 2025 / 2026 |" in md
    # under the cut rule the extension is not considered at all
    C.apply_cut_rule(True)
    res = S.score_all(full_mock_ext, n_boot=20)
    assert res["extension"] == {"note": "the extension block G-X is removed by the cut rule"}
    assert not any(C.EXT_SAMPLE in k for k in res["cells"])


# ----------------------------------------------------------------------------- loss realisations
def test_generator_with_seed_42_reproduces_the_published_delivery_pattern():
    if not os.path.exists(RAW):
        pytest.skip("raw series not extracted")
    import datasets
    import realisations as R
    for rg in ("burst", "chronic"):
        series, d = datasets.load("greenhouse", rg)
        sim = R.simulate_delivery(series.n, *R.channel_params(rg), seed=R.PUBLISHED_SEED)
        assert sim.dtype == bool and np.array_equal(sim, d)
        other = R.simulate_delivery(series.n, *R.channel_params(rg), seed=R.FIRST_SEED)
        assert not np.array_equal(other, d) and abs(other.mean() - d.mean()) < 0.05
    assert R.FIRST_SEED == 20261118 and R.FIRST_SEED + 99 == 20261217


def test_realisations_command_on_two_fresh_draws(cpu):
    import realisations as R
    res = R.run(2, cells=[("greenhouse", "chronic")], progress=False)["greenhouse/chronic"]
    assert res["seed_42_reproduces_the_data_file"] is True and res["n_evaluated"] == 2 and res["seeds"] == [20261118, 20261119]
    pub = res["published"]
    det = cpu["chronic"]["detectors"]
    assert pub["AUC belief"] == A(det[0]["auc"]) and pub["AUC E2"] == A(det[2]["auc"]) and pub["AUC E7"] == A(det[3]["auc"])
    assert round(pub["AUC belief"], 4) == 0.9363 and pub["miss at 20% age gate"] == A(det[1]["miss"]["0.2"])
    assert pub["HAR REF-Hold"] == A(pub["pi_S"]) == A(pub["HAR-hold REF-Hold"])
    assert pub["HAR-hold 5-NN majority, gated"] > pub["HAR 5-NN majority, gated"]
    q = res["summary"]["AUC belief"]
    assert q["min"] <= q["median"] <= q["max"] and 0.85 < q["median"] < 0.95 and q["published"] == pub["AUC belief"]
    assert set(res["wins"]) == {f"{a}: belief better than {b}" for a in ("AUC", "miss at 20%") for b in ("age gate", "E2", "E7")}
    assert res["wins"]["AUC: belief better than age gate"] == dict(res["wins"]["AUC: belief better than age gate"], count=2, of=2)
    md = R.to_markdown({"greenhouse/chronic": res})
    for part in ("| AUC belief |", "| HAR-hold 5-NN majority, gated |", "published realisation (percentile)",
                 "AUC: belief better than E7:"):
        assert part in md


# ----------------------------------------------------------------------------- no scoring while G-X is open
def test_no_outcome_is_scored_while_the_extension_is_open(full_mock, full_mock_ext, tmp_path, capsys, monkeypatch):
    """G-1, G-2 and G-5 complete, G-X not started: counts only.  The same with G-X half done.  Then closed."""
    out = str(tmp_path / "o")
    shutil.copytree(full_mock, out)
    res = S.score_all(out, n_boot=20, detector=False)
    assert res["withheld"] == {"open_regimes": ["greenhouse/burst", "greenhouse/chronic"]}
    assert res["cells"] == {} and res["families"] == {} and res["supplement"] == []
    assert res["confirmatory_sample"] == {"greenhouse/burst": None, "greenhouse/chronic": None}
    assert res["runs"]["G-1"]["state"] == "complete"
    p = [x for x in res["progress"] if x["run"] == "G-1"]
    assert len(p) == 32 and all(x["have"] == x["want"] and x["invalid"] is not None and x["wall_s_median"] is not None for x in p)
    md = S.to_markdown(res)
    assert "## SCORING WITHHELD: the extension block G-X is still open in greenhouse/burst, greenhouse/chronic" in md
    assert "- greenhouse/burst: NOT DECIDED YET" in md and "| G-1 | greenhouse/chronic | n2400 | llama3.2 | C3 | 2400 / 2400 |" in md
    for word in ("HAR", "Family:", "p (Holm)", "### P1r", "AV (reading)", "## greenhouse/"):
        assert word not in md.split("| Run | Cell | Sample |")[1], word
    # score.py itself: same refusal, exit code 0, counts printed
    monkeypatch.setattr("sys.argv", ["score.py", "--out", out, "--boot", "20"])
    S.main()
    assert "SCORING WITHHELD" in capsys.readouterr().out
    assert json.load(open(os.path.join(out, "score", "score.json")))["withheld"]["open_regimes"] == ["greenhouse/burst", "greenhouse/chronic"]
    # G-X half done in burst only: both regimes still open (chronic not started)
    part = str(tmp_path / "p")
    shutil.copytree(full_mock, part)
    monkeypatch.setattr("sys.argv", ["run_llm.py", "run", "G-X", "--backend", "mock", "--out", part, "--limit", "5"])
    RL.main()
    res = S.score_all(part, n_boot=20)
    assert res["withheld"]["open_regimes"] == ["greenhouse/burst", "greenhouse/chronic"] and res["cells"] == {}
    # closed: written once, base samples, the 5 answers per block appear in the additional tables, G-X refused afterwards
    d, new = RL.close_extension(part, {"note": "test"})
    assert new and d["closed"] is True and d["since"]
    d2, new2 = RL.close_extension(part, {"note": "other"})
    assert not new2 and d2 == d and json.load(open(RL.extension_closed_path(part)))["extension_state"] == {"note": "test"}
    ev = [json.loads(l) for l in open(os.path.join(part, "G-X", "manifest.jsonl"), encoding="utf-8")]
    assert sum(e["event"] == "extension_closed" for e in ev) == 1
    with pytest.raises(SystemExit) as e:
        RL.main()
    assert "G-X was closed" in str(e.value)
    res = S.score_all(part, n_boot=20)
    assert "withheld" not in res and res["confirmatory_sample"] == {"greenhouse/burst": "n2400", "greenhouse/chronic": "n2400"}
    assert res["families"]["confirmatory"]["n_members_present"] == 42
    assert len(res["supplement"]) == 24 and all(e["answered"] == 5 for e in res["supplement"])
    # a complete G-X needs no closing
    res = S.score_all(full_mock_ext, n_boot=20)
    assert "withheld" not in res and res["supplement"] == []
