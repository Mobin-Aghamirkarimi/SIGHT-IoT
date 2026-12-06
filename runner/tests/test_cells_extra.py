"""The two added cells: D1 under the real link (G-4) and D2-P (G-3a, G-3b).

Rebuild = shipped work order; reference values of the calibration rule; sample design; leakage (scrambling the truth at
undelivered slots and the labels of the pool changes no prompt input); prompts of D2-P; the switch per results folder;
the claim guard; scoring of complete mock runs."""
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd
import pytest

import cells_extra as CX
import config as C
import datasets
import prompts
import prompts_d2
import run_llm as RL

RAW = os.path.join(C.REPO, "data", "d1_series", "chronic", "IoT_Cleaned_ForLLM.csv")
need_raw = pytest.mark.skipif(not os.path.exists(RAW), reason="raw series of D1 not extracted")
CELLS = [("greenhouse", "trace"), ("agc", "trace")]


@pytest.fixture(scope="module")
def rebuilt():
    """Both new cells rebuilt in memory (nothing is written)."""
    import prepare_extra as PX
    out = {}
    if os.path.exists(RAW):
        out["greenhouse"] = PX.build_d1_t3(write=False, verbose=False)
    out["agc"] = PX.build_d2p(write=False, verbose=False, parts=True)
    return out


def meta_of(ds):
    return json.load(open(C.meta_path(ds, "trace"), encoding="utf-8"))


# ----------------------------------------------------------------------------- plug-ins and inputs
def test_plugins_exist_only_inside_the_context():
    with pytest.raises(NotImplementedError):
        datasets.load("agc", "trace")
    with CX.plugins():
        s, d = datasets.load("agc", "trace")
        assert s.n == len(d) == CX.T3_SLOTS and s.kb_n == CX.KB_SLOTS
    with pytest.raises(NotImplementedError):
        datasets.load("agc", "trace")
    with pytest.raises(NotImplementedError):
        datasets.REGIMES[("greenhouse", "trace")](None)


def test_real_link_is_used_as_it_is():
    d = CX.t3_delivery()
    assert len(d) == 37_580 and abs(100 * (1 - d.mean()) - 59.01) < 0.01      # no circular extension
    for ds in ("greenhouse", "agc"):
        m = meta_of(ds)
        assert m["delivery"]["sha256"] == CX.file_sha(CX.T3_FILE) == CX.EXTRA_PINNED["plugins_data"]["loed_link_T3_delivery.csv"]
        assert m["n_slots"] == 37_580 and m["kb_n"] == 22_752 and m["n_pool"] == 14_828
        assert m["pool"] == dict(first_slot=22_752, end_slot_exclusive=37_580, n_pool=14_828)
        assert "not representative" in m["delivery"]["rule"]


def test_d2p_labels_are_the_declared_rule():
    import estimator_d2 as ED
    s = CX.load_agc_policy("trace")
    X, h = s.df[s.signals].to_numpy(float), s.df["hour"].to_numpy()
    y = (s.df[s.actuators].to_numpy() == "ON").astype(int)
    assert np.array_equal(y, ED.rule(X, h))
    # hand cases: set point 24 at noon, 17 after 18:00, 21 before 08:00
    x = np.array([[26.0, 50, 600, 300, 3, 2], [16.0, 95, 600, 0, 3, 12], [21.5, 91, 600, 100, 6, 2]])
    assert ED.rule(x, np.array([12, 20, 7])).tolist() == [[1, 0, 0], [0, 1, 0], [1, 1, 1]]


# ----------------------------------------------------------------------------- rebuild and reference values
@need_raw
def test_d1_t3_rebuild_equals_the_shipped_work_order_and_check_passes(rebuilt):
    df, wo, meta, X = rebuilt["greenhouse"]
    ship = meta_of("greenhouse")
    assert meta["workorder_sha256"] == ship["workorder_sha256"] == CX.file_sha(C.work_path("greenhouse", "trace"))
    assert ship["N_h"] == {"F": 5835, "V": 8609, "S": 384}
    chk = ship["calibration_check"]["before"]
    assert chk["passes"] and abs(chk["difference"] - 0.0141) < 0.0005 and chk["n_pairs"] == 13_211
    assert ship["estimator"]["h"] == 6 and ship["estimator"]["f"] == 0.0


def test_d2p_rebuild_and_calibration_reference_values(rebuilt):
    df, wo, meta, X = rebuilt["agc"]
    ship = meta_of("agc")
    assert meta["workorder_sha256"] == ship["workorder_sha256"] == CX.file_sha(C.work_path("agc", "trace"))
    assert ship["N_h"] == {"F": 5835, "V": 7691, "S": 1302}
    cal = ship["calibration_check"]
    assert cal["before"]["difference"] == pytest.approx(0.1800, abs=5e-5) and not cal["before"]["passes"]
    assert (cal["refit"]["h"], cal["refit"]["f"]) == (6, 0.01)
    assert cal["refit"]["weighted_self_auc"] == pytest.approx(0.7929, abs=5e-5)
    assert cal["after"]["difference"] == pytest.approx(0.0122, abs=5e-5) and cal["after"]["passes"]
    assert ship["estimator"]["label_free_flag_rate_kb_held_c005"] == pytest.approx(0.584, abs=0.001)
    assert (ship["estimator"]["unweighted_fit"]["h"], ship["estimator"]["unweighted_fit"]["f"]) == (24, 0.01)
    assert ship["estimator"]["tree_depth"] in (2, 3, 4)


def test_exact_belief_against_a_monte_carlo_estimate():
    import estimator_d2 as ED
    rng = np.random.default_rng(3)
    xh = np.array([[24.8, 89.0, 600, 240, 5.3, 9.5], [17.2, 70.0, 600, 0, 2.0, 3.0]])
    hour = np.array([17, 19])
    s2k = np.array([[0.4, 2.0, 10, 400, 0.3, 1.0], [0.2, 1.0, 10, 1, 0.1, 0.5]])
    r = ED.exact_belief(xh, hour, s2k)
    for i in range(2):
        e = rng.normal(0, np.sqrt(s2k[i]), size=(200_000, 6))
        mc = np.mean(np.any(ED.rule(xh[i] + e, np.full(200_000, hour[i])) != ED.rule(xh[i:i + 1], hour[i:i + 1]), axis=1))
        assert abs(r[i] - mc) < 0.005


# ----------------------------------------------------------------------------- sample design
@pytest.mark.parametrize("ds", ["greenhouse", "agc"])
def test_sample_design_of_the_new_cells(ds):
    wo = pd.read_csv(C.work_path(ds, "trace"))
    m = meta_of(ds)
    N = m["N_h"]
    for name, (n, n_v) in C.SAMPLES.items():
        s = wo[wo["in_" + name] == 1]
        nS = min(N["S"], C.S_CAP)
        assert len(s) == n and (s["stratum"] == "S").sum() == nS and (s["stratum"] == "V").sum() == n_v
        for h in "FVS":                                              # weights N_h / n_h sum to the pool size of the stratum
            assert s.loc[s["stratum"] == h, "w_" + name].sum() == pytest.approx(N[h])
        assert s["w_" + name].sum() == pytest.approx(m["n_pool"])
        assert sorted(s["permflag_" + name]) == sorted(s["flag_c005"])
    assert ((wo["in_n1500"] == 1) <= (wo["in_n2400"] == 1)).all()     # nested
    for name, size in C.SUBSAMPLES.items():
        assert (wo["in_" + name] == 1).sum() == size and ((wo["in_" + name] == 1) <= (wo["in_n1500"] == 1)).all()
    S_ = wo[wo["stratum"] == "S"]
    if N["S"] > C.S_CAP:                                             # S cap: simple random 600 rows, weight N_S / 600
        assert m["sample_info"]["S_cap_applied"] and len(S_) == C.S_CAP
        assert np.allclose(S_["w_n1500"], N["S"] / C.S_CAP) and np.allclose(S_["w_n2400"], N["S"] / C.S_CAP)
        assert S_["episode"].nunique() > 200                          # rows, not whole episodes
    else:
        assert not m["sample_info"]["S_cap_applied"] and len(S_) == N["S"]


def test_s_cap_draw_is_seeded(rebuilt):
    import prepare
    df = rebuilt["agc"][0]
    args = ("agc", "trace", df["row_uid"].to_numpy(), df["stratum"].to_numpy(), df["episode"].to_numpy(), df["flag_c005"].to_numpy())
    a, _, _ = prepare.draw_samples(*args)
    assert np.array_equal(a["n1500"]["member"], df["in_n1500"].to_numpy() == 1)
    old = C.SEED
    C.SEED = old + 1
    try:
        b, _, _ = prepare.draw_samples(*args)
    finally:
        C.SEED = old
    assert not np.array_equal(a["n1500"]["member"], b["n1500"]["member"])


# ----------------------------------------------------------------------------- leakage
PROMPT_COLS_BASE = ["k", "age_minutes", "flag_c005", "flag_markov", "token", "nb_slots"]


def prompt_cols(meta, signals):
    keys = meta["actuator_keys"]
    return (PROMPT_COLS_BASE + ["held_" + c for c in signals] + ["tok_" + a for a in keys] + ["votes_" + a for a in keys]
            + ["tree_" + a for a in keys])


@need_raw
def test_d1_t3_prompt_inputs_use_only_information_at_the_gateway(rebuilt):
    import prepare
    df0, wo, meta, X = rebuilt["greenhouse"]
    with CX.plugins():
        series, d = datasets.load("greenhouse", "trace")
        rng = np.random.default_rng(11)
        df2 = series.df.copy()
        und = np.flatnonzero(~d)
        cols = series.signals + series.actuators
        df2.loc[und, cols] = df2.loc[rng.permutation(und), cols].to_numpy()
        pool = np.arange(series.kb_n, series.n)
        df2.loc[pool, series.actuators] = df2.loc[rng.permutation(pool), series.actuators].to_numpy()   # pool labels too
        orig = datasets.DATASETS["greenhouse"]

        def scrambled(rg="chronic"):
            s_ = orig(rg)
            s_.df = df2.copy()
            return s_
        datasets.DATASETS["greenhouse"] = scrambled
        dfs = prepare.build("greenhouse", "trace", verbose=False, write=False)[0]
    pc = prompt_cols(meta, series.signals)
    assert df0[pc].equals(dfs[pc])
    truth = ["true_" + a for a in meta["actuator_keys"]]
    assert (df0[truth].to_numpy() != dfs[truth].to_numpy()).any(axis=1).sum() > 100       # control: the truth did change


def test_d2p_prompt_inputs_use_only_information_at_the_gateway(rebuilt):
    import prepare_extra as PX
    df0, wo, meta, X = rebuilt["agc"]
    d = CX.t3_delivery()

    def scramble(series):
        rng = np.random.default_rng(12)
        df2 = series.df.copy()
        und = np.flatnonzero(~d)
        cols = series.signals + series.actuators
        df2.loc[und, cols] = df2.loc[rng.permutation(und), cols].to_numpy()
        pool = np.arange(series.kb_n, series.n)
        df2.loc[pool, series.actuators] = df2.loc[rng.permutation(pool), series.actuators].to_numpy()
        series.df = df2
        return series
    dfs, wos, _ = PX.build_d2p(write=False, verbose=False, parts=False, scramble=scramble)
    pc = prompt_cols(meta, meta["signals"]) + ["clock"]
    assert df0[pc].equals(dfs[pc])
    truth = ["true_" + a for a in meta["actuator_keys"]]
    assert (df0[truth].to_numpy() != dfs[truth].to_numpy()).any(axis=1).sum() > 100
    # the retrieved cases, with their times, of every row in both work orders are unchanged
    a_, b_ = wo.set_index("row_uid")["neighbours"], wos.set_index("row_uid")["neighbours"]
    common = a_.index.intersection(b_.index)
    assert len(common) > 1000 and a_[common].equals(b_[common])


@pytest.mark.parametrize("ds", ["greenhouse", "agc"])
def test_held_values_and_cases_come_from_delivered_slots(ds):
    wo = pd.read_csv(C.work_path(ds, "trace"))
    m = meta_of(ds)
    d = CX.t3_delivery()
    last = np.maximum.accumulate(np.where(d, np.arange(len(d)), -1))
    slot = wo["slot"].to_numpy()
    assert np.array_equal(wo["k"].to_numpy(), slot - last[slot])
    for cell in wo["nb_slots"]:
        sl = json.loads(cell)
        assert len(sl) == 5 and max(sl) < m["kb_n"] and all(d[s] for s in sl)
    if ds == "agc":                                   # case times: the clock of that earlier, delivered slot
        clock = CX.load_agc_policy("trace").df["clock"].to_numpy()
        for cur, nb, sl in zip(slot, wo["neighbours"], wo["nb_slots"]):
            cases = json.loads(nb)
            assert [c["slot"] for c in cases] == json.loads(sl)
            assert all(c["slot"] < m["kb_n"] <= cur and d[c["slot"]] and c["clock"] == clock[c["slot"]] for c in cases)


# ----------------------------------------------------------------------------- prompts of D2-P
def test_d2p_prompts_snapshots_and_single_line_differences():
    assert prompts_d2.PROMPT_VERSION == "d2-v1" and not hasattr(prompts_d2, "FROZEN")      # the mark is work/d2p_frozen.json
    assert prompts_d2.T_POLICY[0] == "Operating rule of this greenhouse (times are the current time at the gateway):"
    assert prompts_d2.T_POLICY[-1].startswith("- Lamp ON if the current time is before 18:00")
    assert prompts_d2.check_snapshots() == []
    assert len(os.listdir(prompts_d2.SNAP_DIR)) == 18
    for name in ("T_TASK", "T_READING", "T_CASES", "T_CASE", "T_FLAG_ON", "T_FLAG_OFF", "T_TOKEN", "T_ANSWER"):
        assert getattr(prompts_d2, name) is getattr(prompts, name)          # imported, not copied
    cell = RL.Cell("agc", "trace")
    assert cell.P is prompts_d2
    rows = prompts_d2.snapshot_rows(cell.wo)
    for which, row in rows.items():
        p = {c: prompts_d2.build_prompt(row, c, cell.cfg).split("\n") for c in prompts_d2.CONDITIONS}
        flag = prompts.T_FLAG_ON if row["flag_c005"] else prompts.T_FLAG_OFF
        assert p["C3"] == p["C1"][:-2] + [flag] + p["C1"][-2:]
        assert len(p["C5"]) == len(p["C3"]) + 1 and [l for l in p["C5"] if l not in p["C3"]][0].startswith("Decision code")
        assert p["C1np"] == [l for l in p["C1"] if l not in prompts_d2.T_POLICY]
        assert p["C3np"] == [l for l in p["C3"] if l not in prompts_d2.T_POLICY]
        assert sum(l.startswith("Current time at the gateway: ") for l in p["C1np"]) == 1
        nb = json.loads(row["neighbours"])
        for c, lines in p.items():                    # every case shows its time, in every condition
            cases = [l for l in lines if l[:3] in ("1. ", "2. ", "3. ", "4. ", "5. ")]
            assert [l[3:18] for l in cases] == [f"Time {x['clock']}, Air" for x in nb], c
        if row["k"] > 0:                              # the snapshot rows have a permuted flag that differs from the flag
            assert row["permflag"] != row["flag_c005"] and p["C4"] != p["C3"]
    assert prompts_d2.answer_schema(cell.cfg)["required"] == ["Vent", "Heat", "Lamp"]
    with pytest.raises(ValueError):
        prompts_d2.build_prompt(rows["fresh"], "C2", cell.cfg)


# ----------------------------------------------------------------------------- pins, switch, run table
def test_pinned_files_of_the_new_cells_match_and_the_frozen_files_are_untouched():
    C.check_pinned()
    CX.check_frozen_extra()
    roots = {"work": C.WORK_DIR, "plugins_data": CX.PLUGIN_DIR, "snapshots_d2": prompts_d2.SNAP_DIR, "code": C.HERE}
    assert set(CX.EXTRA_PINNED) == set(roots)
    for group, files in CX.EXTRA_PINNED.items():
        assert files, group
        for name, sha in files.items():
            assert CX.file_sha(os.path.join(roots[group], name)) == sha, name
    cc = {r["run"]: r["calls"] for r in json.load(open(os.path.join(C.WORK_DIR, CX.EXTRA_CALLS)))}
    assert cc == {"G-3a": 12_000, "G-3b": 6_000, "G-4": 22_500}


def test_a_changed_file_of_a_new_cell_stops_the_start(tmp_path, monkeypatch):
    w = str(tmp_path / "work")
    shutil.copytree(C.WORK_DIR, w)
    monkeypatch.setattr(C, "WORK_DIR", w)
    CX.check_frozen_extra()
    fp = os.path.join(w, "workorder_greenhouse_trace.meta.json")
    open(fp, "a", encoding="utf-8").write(" ")
    with pytest.raises(SystemExit) as e:
        RL.check_frozen()
    assert "Files of the added cells" in str(e.value)


def test_run_table_hook():
    assert C.RUNS["G-3b"]["cells"] == [("agc", "trace")] and C.RUNS["G-3b"]["conditions"] == ["C1np"]
    assert C.RUNS["G-3b"]["models"] == C.SMALL and C.RUNS["G-3a"]["models"] == C.SMALL
    assert C.RUNS["G-3a"]["conditions"] == ["C1", "C3"] and C.RUNS["G-4"]["conditions"] == ["C1", "C3", "C5"]
    assert (C.RUNS["G-3a"]["expected_calls"], C.RUNS["G-3b"]["expected_calls"], C.RUNS["G-4"]["expected_calls"]) == (12000, 6000, 22500)
    # config.py itself is unchanged: its priority list and, for the projection where the cells are switched off, its plan
    assert C.PRIORITY.index("G-2") < C.PRIORITY.index("G-3a") < C.PRIORITY.index("G-3b") < C.PRIORITY.index("G-4") < C.PRIORITY.index("G-5")
    assert CX.CONFIG_RUNS["G-3a"]["models"] == C.ALL5 and CX.CONFIG_RUNS["G-3a"]["conditions"] == ["C1", "C3", "C4", "C5"]
    assert CX.CONFIG_RUNS["G-3b"]["cells"] == [("agc", "chroniclike")] and CX.CONFIG_RUNS["G-3a"]["expected_calls"] == 30000
    # where the cells are switched on, G-4 comes before the runs of D2-P
    eo = CX.EXTRA_ORDER
    assert eo.index("G-2") < eo.index("G-4") < eo.index("G-3a") < eo.index("G-3b") < eo.index("G-5") and set(eo) == set(C.RUNS)
    import score as S
    assert len(S.family_members("replication D2-P")) == 12 and len(S.family_members("replication D1-T3")) == 16


def test_switch_and_refusals(tmp_path, monkeypatch):
    out = str(tmp_path / "o")
    with pytest.raises(SystemExit) as e:
        monkeypatch.setattr("sys.argv", ["run_llm.py", "run", "G-4", "--backend", "mock", "--out", out, "--limit", "2"])
        RL.main()
    assert "switched off" in str(e.value) and not os.path.exists(os.path.join(out, "G-4"))
    CX.enable(out)
    assert CX.refusal("G-4", out, "ollama") is None
    w = str(tmp_path / "work")                       # a copy of work/ without the freeze mark
    shutil.copytree(C.WORK_DIR, w)
    monkeypatch.setattr(C, "WORK_DIR", w)
    if os.path.exists(os.path.join(w, CX.D2P_FREEZE)):
        os.remove(os.path.join(w, CX.D2P_FREEZE))
    assert "not marked frozen" in CX.refusal("G-3a", out, "ollama") and CX.refusal("G-3a", out, "mock") is None
    assert "not marked frozen" in CX.refusal("G-3b", out, "ollama")
    monkeypatch.setattr("sys.argv", ["run_llm.py", "run", "G-3b", "--backend", "mock", "--out", out, "--limit", "2"])
    RL.main()
    recs, _ = RL.read_jsonl(RL.jsonl_path(out, "G-3b", "agc", "trace", "llama3.2", "C1np"))
    assert len(recs) == 2 and all(r["prompt_version"] == prompts_d2.PROMPT_VERSION for r in recs)
    assert not os.path.exists(RL.jsonl_path(out, "G-3b", "agc", "trace", "llama3.2", "C3np"))     # not in the run table
    cell = RL.Cell("agc", "trace")
    assert all(r["prompt_sha"] == cell.prompt_shas(r["row_uid"], "C1np")["n1500"] for r in recs)


def test_freezing_the_d2p_prompts_lifts_the_refusal_and_is_checked(tmp_path, monkeypatch):
    out = str(tmp_path / "o")
    CX.enable(out)
    w = str(tmp_path / "work")
    shutil.copytree(C.WORK_DIR, w)
    monkeypatch.setattr(C, "WORK_DIR", w)
    if os.path.exists(os.path.join(w, CX.D2P_FREEZE)):
        os.remove(os.path.join(w, CX.D2P_FREEZE))
    assert not CX.d2p_frozen() and CX.refusal("G-3a", out, "ollama")
    d, new = CX.freeze_d2p()
    assert new and d["prompt_version"] == "d2-v1" and d["files"]["code/prompts_d2.py"] == CX.EXTRA_PINNED["code"]["prompts_d2.py"]
    assert len(d["files"]) == 21 and CX.freeze_d2p()[1] is False                 # written once
    assert CX.d2p_frozen() and CX.refusal("G-3a", out, "ollama") is None and CX.refusal("G-3b", out, "ollama") is None
    fp = os.path.join(w, CX.D2P_FREEZE)
    rec = json.load(open(fp, encoding="utf-8"))
    rec["files"]["code/prompts_d2.py"] = "0" * 64                              # a mark that names other files
    json.dump(rec, open(fp, "w", encoding="utf-8"))
    assert not CX.d2p_frozen() and CX.refusal("G-3a", out, "ollama")
    with pytest.raises(SystemExit) as e:
        CX.check_frozen_extra()
    assert "marks other D2-P prompt files" in str(e.value)


# ----------------------------------------------------------------------------- claim guard
def test_claim_guard_answers_yes_only_with_both_intervals_below_zero():
    import score as S
    import score_extra as SX
    rng = np.random.default_rng(0)
    n = 600
    st = np.array(["F"] * 400 + ["V"] * 150 + ["S"] * 50)
    cl = np.r_[[f"B{i // 50}" for i in range(400)], [f"E{i // 5}" for i in range(200)]]
    y = rng.integers(0, 2, (n, 3))
    bad = y.copy()
    bad[:120, 0] = 1 - bad[:120, 0]                  # 30% wrong on fresh rows
    boot = S.Boot(st, cl, {"F": 0.4, "V": 0.5, "S": 0.1}, n_boot=300)
    T = dict(y=y, keep=bad)                          # kept state on a fresh reading = state at the delivery before
    refs = {S.REF_PREV: bad, CX.REF_TREE6H: bad}
    rows = SX.claim_guard(boot, T, {("m", "C1", "raw"): y.copy(), ("w", "C1", "raw"): bad.copy(),
                                    ("m", "C3", "raw"): y.copy()}, refs)
    ans = {r["model"]: r["claim_allowed"] for r in rows if r.get("role") == "guard"}
    assert ans == {"m": True, "w": False}
    assert [r["role"] for r in rows if r.get("model") == "m"] == ["guard", "descriptive"]
    assert rows[-1]["summary"] and rows[-1]["models_passing"] == ["m"] and not rows[-1]["general_claim_allowed"]
    md = "\n".join(SX.claim_guard_markdown(rows))
    assert "claim allowed: yes" in md and SX.GUARD_SYSTEM_TEXT in md and "hold-state accounting" in md
    assert "descriptive (would pass)" in md


def test_claim_guard_cannot_be_passed_by_abstaining():
    """A model that abstains on every actuator: no wrong command is issued (HAR-style H_F = 0), but under the
    hold-state accounting every actuator keeps the state of the delivery before, i.e. the command of REF-Prev."""
    import score as S
    import score_extra as SX
    rng = np.random.default_rng(1)
    n = 600
    st = np.array(["F"] * 400 + ["V"] * 150 + ["S"] * 50)
    cl = np.r_[[f"B{i // 50}" for i in range(400)], [f"E{i // 5}" for i in range(200)]]
    y = rng.integers(0, 2, (n, 3))
    prev = y.copy()
    prev[:60, 1] = 1 - prev[:60, 1]                  # REF-Prev: 15% wrong on fresh rows
    tree = y.copy()
    tree[:100, 2] = 1 - tree[:100, 2]                # depth-6 tree with hour: 25% wrong on fresh rows
    boot = S.Boot(st, cl, {"F": 0.4, "V": 0.5, "S": 0.1}, n_boot=300)
    T = dict(y=y, keep=prev)
    abstain = np.full((n, 3), -1)
    assert S.row_outcomes(abstain, y)["wrong"].sum() == 0                     # the old accounting would see no error
    small = {(m, "C1", "raw"): abstain.copy() for m in C.SMALL}
    rows = SX.claim_guard(boot, T, small, {S.REF_PREV: prev, CX.REF_TREE6H: tree})
    g = [r for r in rows if r.get("role") == "guard"]
    assert len(g) == 4 and all(r["claim_allowed"] is False for r in g)
    assert all(r["H_F"] == pytest.approx(0.15) and r["AV_F"] == 0.0 for r in g)                # = REF-Prev
    assert rows[-1]["general_claim_allowed"] is False
    md = "\n".join(SX.claim_guard_markdown(rows))
    assert "claim allowed: yes" not in md and "claim allowed: no" in md
    assert "a sentence about the small models in general: not allowed" in md
    rows = SX.claim_guard(boot, dict(y=y, keep=None), small, {S.REF_PREV: prev, CX.REF_TREE6H: tree})
    assert "answers no" in rows[0]["note"]


# ----------------------------------------------------------------------------- complete mock runs and scoring
@pytest.fixture(scope="module")
def extra_mock(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("extra") / "o")
    CX.enable(out)
    old = sys.argv
    try:
        for run_ in ("G-3a", "G-3b", "G-4"):
            sys.argv = ["run_llm.py", "run", run_, "--backend", "mock", "--out", out]
            RL.main()
    finally:
        sys.argv = old
    RL.close_extension(out)                          # the D1 extension block is not part of this test: closed as it stands
    return out


def test_complete_mock_runs_are_scored_with_the_replication_families(extra_mock):
    import score as S
    res = S.score_all(extra_mock, n_boot=50)
    assert {r: res["runs"][r]["state"] for r in ("G-3a", "G-3b", "G-4")} == dict.fromkeys(("G-3a", "G-3b", "G-4"), "complete")
    assert res["families"]["replication D2-P"]["n_members_present"] == 12
    assert res["families"]["replication D1-T3"]["n_members_present"] == 16
    e = res["cells"]["agc/trace/n1500"]
    assert {"C1", "C3", "C1np"} <= set(e["llm"]["llama3.2"]) and "llama3.1:8b" not in e["llm"]
    assert not {"C4", "C5", "C3np"} & set(e["llm"]["llama3.2"])                              # not in the run table
    assert CX.REF_RULE in e["references"] and CX.REF_TREE6H in e["references"] and S.REF_PREV in e["references"]
    assert e["references"][CX.REF_RULE]["HAR"] == pytest.approx(e["shares"]["S"])          # HAR = pi_S by construction
    assert all("HAR_hold" in x for x in e["references"].values())
    cg = e["claim_guard"]
    assert len(cg) == 13 and cg[-1]["summary"] and isinstance(cg[-1]["general_claim_allowed"], bool)
    assert sum(x["role"] == "guard" for x in cg[:-1]) == 4 and all(x["system"] == "C1 raw" for x in cg if x.get("role") == "guard")
    assert all(isinstance(x["claim_allowed"], bool) == (x["role"] == "guard") for x in cg[:-1])
    assert any("policy text" in k for k in e["descriptive"]["llama3.2"])
    md = S.to_markdown(res)
    assert "Claim guard on D2-P" in md and "claim allowed: " in md and "## agc/trace/n1500" in md
    # G-3b answers are not accepted as G-3a answers and the other way round
    T = S.cell_tables("agc", "trace", "n1500")
    L = S.load_condition(extra_mock, T, "agc", "trace", "llama3.2", "C1", runs=["G-3b"])
    assert not L["complete"] and L["n_have"] == 0


def test_without_the_switch_nothing_of_the_new_cells_is_scored(extra_mock, tmp_path):
    import score as S
    out = str(tmp_path / "copy")
    shutil.copytree(extra_mock, out)
    os.remove(CX.switch_path(out))
    res = S.score_all(out, n_boot=20)
    assert not any(k.startswith(("agc/", "greenhouse/trace")) for k in res["cells"])
    assert res["runs"]["G-4"].get("switched_off") and "replication D2-P" not in res["families"]
    assert "replication D2-P" not in S.to_markdown(res)


def test_a_family_whose_runs_made_no_call_is_named_as_left_out(tmp_path):
    import score as S
    out = str(tmp_path / "o")
    CX.enable(out)
    RL.close_extension(out)                          # G-X closed as it stands, so that the families are scored
    res = S.score_all(out, n_boot=20)
    f = res["families"]["replication D2-P"]
    assert f["n_members_present"] == 0 and f["no_call"] == ["G-3a", "G-3b"]
    md = S.to_markdown(res)
    assert "G-3a, G-3b made no call (not started, or cut before the first call); the family is left out." in md


def test_cpu_tables_of_d2p_and_the_trace_cell(tmp_path, extra_mock):
    import score as S
    import score_extra as SX
    t = SX.cpu_tables_d2p(n_boot=20)
    assert t["rebuild_matches_shipped_work_order"] and t["n_S"] == 1302 and t["n_held"] == 8993
    names = [d["name"] for d in t["detectors"]]
    assert any(n.startswith("E2") and "decision-relevant" in n for n in names) and any(n.startswith("E7") for n in names)
    assert any(n.startswith("margin only") for n in names) and any("unweighted calibration" in n for n in names)
    assert t["calibration"]["refit"]["h"] == 6 and not t["calibration"]["passes"] and t["calibration"]["after"]["passes"]
    res = S.score_all(extra_mock, n_boot=20, detector=True)
    regimes = [(x["dataset"], x["regime"]) for x in res["P3"]]
    assert ("agc", "trace") in regimes and ("greenhouse", "trace") not in regimes        # D1-T3 only with --with-trace
    assert any("computed only with --with-trace" in n for n in res["notes"])
    assert not any(m["test"].startswith("P3") for m in res["families"]["confirmatory"]["members"])
    assert all(x["family"]["P3-age"] is None for x in res["P3"] if x["dataset"] == "agc")    # descriptive on D2-P
    md = S.to_markdown(res)
    assert "the isotonic map refitted with pair weights" in md and "References on fresh readings" in md


def test_run_all_with_the_switch_runs_the_new_cells_in_table_order(tmp_path):
    import subprocess

    def run_all(*args):
        p = subprocess.run([sys.executable, os.path.join(C.HERE, "run_all.py"), "--backend", "mock", *args],
                           cwd=C.HERE, capture_output=True, text=True)
        return p.returncode, p.stdout + p.stderr
    out = str(tmp_path / "r")
    rc, o = run_all("--out", out, "--extra-cells", "--until", "G-0")
    assert rc == 0 and "now switched on" in o and os.path.exists(CX.switch_path(out))
    rc, o = run_all("--out", out, "--limit", "3", "--no-score")
    assert rc == 0, o[-2000:]
    order = [l.split("] ")[1].split(":")[0] for l in o.splitlines() if l.startswith("[20") and "answers stored; starting" in l]
    assert order == ["G-1", "G-2", "G-4", "G-3a", "G-3b", "G-5", "G-6", "G-6r", "G-7", "G-X"]      # G-4 before D2-P
    assert "skipped" not in o
    rc, o = run_all("--out", out, "--status")
    assert rc == 0 and "G-3a" in o and "switched off" not in o


# ----------------------------------------------------------------------------- claim rule, order, freeze of D2-P
def test_claim_rule_for_a_rule_follower_an_abstainer_and_a_holder():
    """What the report says for three answer sets on the same rows: a model that applies the given rule exactly (on
    a fresh reading the rule's command is the true state), a model that always abstains, and a model that always
    repeats the state at the held reading.  Only the licensed rule-following sentence may follow a yes; the sentences
    that the model adds value or that history-based controllers fail are never licensed."""
    import score as S
    import score_extra as SX
    rng = np.random.default_rng(2)
    n = 600
    st = np.array(["F"] * 400 + ["V"] * 150 + ["S"] * 50)
    cl = np.r_[[f"B{i // 50}" for i in range(400)], [f"E{i // 5}" for i in range(200)]]
    y = rng.integers(0, 2, (n, 3))
    prev = y.copy()
    iP = np.r_[np.arange(0, 400, 20), np.arange(1, 400, 20), np.arange(2, 400, 20)]
    prev[iP, 1] = 1 - prev[iP, 1]                    # REF-Prev: 15% wrong on fresh rows, in every cluster
    tree = y.copy()
    iT = np.arange(0, 400, 25)
    tree[iT, 2] = 1 - tree[iT, 2]                    # depth-6 tree with hour: 4% wrong on fresh rows
    hold = y.copy()
    hold[400:, 0] = 1 - hold[400:, 0]                # state at the held reading: right on fresh rows only
    rule = y.copy()
    rule[550:, 2] = 1 - rule[550:, 2]                # the rule on the held reading: wrong on the S rows only
    boot = S.Boot(st, cl, {"F": 0.4, "V": 0.5, "S": 0.1}, n_boot=300)
    sysm = {("follower", "C1", "raw"): rule, ("abstainer", "C1", "raw"): np.full((n, 3), -1),
            ("holder", "C1", "raw"): hold}
    rows = SX.claim_guard(boot, dict(y=y, keep=prev), sysm, {S.REF_PREV: prev, CX.REF_TREE6H: tree})
    g = {r["model"]: r for r in rows if r.get("role") == "guard"}
    assert g["follower"]["claim_allowed"] is True and g["follower"]["H_F"] == 0.0
    assert g["follower"]["licensed_sentence"] == ("Given the rule in the prompt, model follower issued the rule's command "
                                                   "on fresh readings with H_F = 0.00 % (REF-Rule 0 % by construction).")
    assert g["abstainer"]["claim_allowed"] is False and g["abstainer"]["licensed_sentence"] is None
    assert g["abstainer"]["H_F"] == pytest.approx(0.15)                        # = REF-Prev under the hold-state accounting
    # a holder cannot be told apart from a rule follower on fresh readings: the sentence states command agreement only
    assert g["holder"]["claim_allowed"] is True and g["holder"]["H_F"] == 0.0
    summ = rows[-1]
    assert summ["general_claim_allowed"] is False and summ["licensed_general_sentence"] is None   # not the four small models
    assert summ["never_licensed"] == list(SX.FORBIDDEN_ON_D2P) and summ["claim_rule"] == SX.CLAIM_RULE_TEXT
    md = "\n".join(SX.claim_guard_markdown(rows))
    assert SX.CLAIM_RULE_TEXT in md
    assert ('- follower C1 raw: H_F 0.00 %' in md and 'claim allowed: yes, the rule-following sentence only: "Given the '
            'rule in the prompt, model follower issued' in md)
    assert "- abstainer C1 raw: H_F 15.00 %" in md and "claim allowed: no (no sentence about this model" in md
    assert 'claim allowed: yes, the rule-following sentence only: "Given the rule in the prompt, model holder' in md
    for x in SX.FORBIDDEN_ON_D2P:
        assert f'"{x}"' in md                                               # named as never licensed
    # all four small models following the rule: the general sentence, with the range of H_F
    rows = SX.claim_guard(boot, dict(y=y, keep=prev), {(m, "C1", "raw"): rule.copy() for m in C.SMALL},
                          {S.REF_PREV: prev, CX.REF_TREE6H: tree})
    assert rows[-1]["general_claim_allowed"] is True
    assert rows[-1]["licensed_general_sentence"].startswith("Given the rule in the prompt, each of the four small models "
                                                            "issued the rule's command on fresh readings with H_F between 0.00 %")


def test_run_order_and_projection_are_unchanged_where_the_cells_are_switched_off(tmp_path):
    import bench
    out = str(tmp_path / "o")
    runs = [r for r in C.PRIORITY if r != "G-0"]
    assert CX.run_order(runs, out) == runs                                  # switched off: config.PRIORITY
    for r in CX.EXTRA_RUNS:                                                  # the projection counts config.py's plan
        assert CX.planned_run(r, out) is CX.CONFIG_RUNS[r]
    calls = {r: sum(bench.planned_calls(r, out)[0].values()) for r in CX.EXTRA_RUNS}
    assert calls == {"G-3a": 30000, "G-3b": 12000, "G-4": 22500}
    CX.enable(out)
    assert CX.run_order(runs, out)[:5] == ["G-1", "G-2", "G-4", "G-3a", "G-3b"]
    assert CX.run_order(["G-1", "G-2", "G-3a", "G-4", "G-5"], out) == ["G-1", "G-2", "G-4", "G-3a", "G-5"]   # after a cut
    calls = {r: sum(bench.planned_calls(r, out)[0].values()) for r in CX.EXTRA_RUNS}
    assert calls == {"G-3a": 12000, "G-3b": 6000, "G-4": 22500}


def test_d2p_runs_wait_for_g4_with_a_real_server():
    assert CX.waits_for_g4("G-4", "ollama", 0, 22500) is None
    assert CX.waits_for_g4("G-1", "ollama", 0, 22500) is None
    for r in ("G-3a", "G-3b"):
        assert "starts only after G-4 is complete (22499 of 22500" in CX.waits_for_g4(r, "ollama", 22499, 22500)
        assert "starts only after G-4" in CX.waits_for_g4(r, "ollama", 0, 0)            # no G-4 work order: waits
        assert CX.waits_for_g4(r, "ollama", 22500, 22500) is None
        assert CX.waits_for_g4(r, "mock", 0, 22500) is None                             # software test only


def test_shipped_freeze_mark_names_the_pinned_d2p_files(tmp_path, monkeypatch):
    rec = json.load(open(os.path.join(C.WORK_DIR, CX.D2P_FREEZE), encoding="utf-8"))
    assert rec["frozen"] is True and rec["prompt_version"] == prompts_d2.PROMPT_VERSION == "d2-v1"
    assert rec["files"] == CX.d2p_freeze_record()["files"] and len(rec["files"]) == 21
    assert rec["files"]["code/prompts_d2.py"] == "f29fae58a413c9454ef08047e79bd3e425990bd271a4593426ce7fb99863e4a8"
    assert rec["files"]["work/workorder_agc_trace.csv"] == "3d35e4c20385d2c600c4ba09bbda1ff7a2fbbad58378d6efbe951ab44499b513"
    snaps = sorted((k.split("/")[1], v) for k, v in rec["files"].items() if k.startswith("snapshots_d2/"))
    import hashlib
    listing = "".join(f"{v}  {k}\n" for k, v in snaps).encode()
    assert hashlib.sha256(listing).hexdigest() == "38e201e451d30007bdaf8fa6bcadd38147174906b2d12f41d4160778ef02604b"
    out = str(tmp_path / "o")
    CX.enable(out)
    assert CX.d2p_frozen() and CX.refusal("G-3a", out, "ollama") is None and CX.refusal("G-3b", out, "ollama") is None
    # a pinned D2-P file that is not the pinned one: the start stops and the runs are refused again
    w = str(tmp_path / "work")
    shutil.copytree(C.WORK_DIR, w)
    monkeypatch.setattr(C, "WORK_DIR", w)
    fp = os.path.join(w, "workorder_agc_trace.meta.json")
    open(fp, "a", encoding="utf-8").write(" ")
    with pytest.raises(SystemExit) as e:
        RL.check_frozen()
    assert "workorder_agc_trace.meta.json" in str(e.value)
    monkeypatch.setitem(CX.EXTRA_PINNED["code"], "prompts_d2.py", "0" * 64)          # as if prompts_d2.py had changed
    assert not CX.d2p_frozen() and "not marked frozen" in CX.refusal("G-3a", out, "ollama")
