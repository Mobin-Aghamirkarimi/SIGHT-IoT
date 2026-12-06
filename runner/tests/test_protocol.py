"""Tests of the specified protocol on dataset D1: run table, conditions, test families, references,
CPU tables (detectors, token-only mode, calibration check, balance) and the rule that only complete runs are scored.

Mock output is not data.  The expected values of the CPU tables were obtained with separate scripts, written
independently of this package, and are quoted here to the printed digit.
"""
import json
import os
import shutil

import numpy as np
import pytest

import config as C
import prompts
import run_llm as RL
import score as S
from conftest import RAW

A = pytest.approx


@pytest.fixture(autouse=True)
def _cut_rule_off():
    yield
    C.apply_cut_rule(False)


# ----------------------------------------------------------------------------- run table
def test_run_table(shipped):
    R = C.RUNS
    assert R["G-1"]["conditions"] == ["C1", "C3", "C4", "C5"] and R["G-1"]["models"] == C.SMALL
    assert [C.run_sample("G-1", c) for c in R["G-1"]["conditions"]] == ["n2400", "n2400", "n1500", "n2400"]
    assert C.run_sample("G-2", "C4") == "n1500" and R["G-2"]["models"] == C.BIG                      # all five models on n1500
    assert R["G-5"]["conditions"] == ["C0", "C2", "C2r"] and R["G-7"]["conditions"] == ["C1", "C3", "C5"]
    assert {r: R[r]["expected_calls"] for r in ("G-0", "G-1", "G-2", "G-5", "G-6", "G-6r", "G-7")} == \
        {"G-0": 2000, "G-1": 69600, "G-2": 12000, "G-5": 18000, "G-6": 7500, "G-6r": 500, "G-7": 4500}
    assert 4 * 2 * (3 * 2400 + 1500) == 69600
    assert C.CUT_RULE_HOURS == 236.0


def test_c4_uses_only_the_n1500_permutation(full_mock):
    for model in C.SMALL:
        for rg in ("burst", "chronic"):
            cell = RL.Cell("greenhouse", rg)
            recs, _ = RL.read_jsonl(RL.jsonl_path(full_mock, "G-1", "greenhouse", rg, model, "C4"))
            assert len(recs) == 1500
            want = cell.wo[cell.wo["in_n1500"] == 1].set_index("row_uid")["permflag_n1500"]
            assert all(r["shown_flag"] == int(want[r["row_uid"]]) for r in recs)
            assert all(r["prompt_sha"] == cell.prompt_shas(r["row_uid"], "C4")["n1500"] for r in recs)
    assert len(RL.read_jsonl(RL.jsonl_path(full_mock, "G-1", "greenhouse", "burst", "llama3.2", "C1"))[0]) == 2400


# ----------------------------------------------------------------------------- test families
def test_confirmatory_family_is_the_declared_45():
    m = S.family_members("confirmatory")
    assert len(m) == 45
    count = {}
    for (t, ds, rg, sample, model) in m:
        count[t] = count.get(t, 0) + 1
    assert count == {"P1r": 8, "P2k": 8, "P2a": 8, "P4": 8, "P6r": 8, "P5": 2, "P3-age": 1, "P3-E2": 1, "P3-E7": 1}
    assert {(t, sample) for (t, ds, rg, sample, model) in m if t in ("P1r", "P2k", "P2a", "P6r")} == \
        {(t, "n2400") for t in ("P1r", "P2k", "P2a", "P6r")}
    assert all(sample == "n1500" and model in C.SMALL for (t, ds, rg, sample, model) in m if t == "P4")
    assert all(sample == "n1500" and model in C.BIG for (t, ds, rg, sample, model) in m if t == "P5")
    assert all((ds, rg) == ("greenhouse", "trace") for (t, ds, rg, sample, model) in m if t.startswith("P3"))
    assert all(rg in ("burst", "chronic") for (t, ds, rg, sample, model) in m if not t.startswith("P3"))
    assert len(S.family_members("replication D1-T3")) == 16
    assert S.CONFIRMATORY_B == C.N_BOOT == 10_000 and S.NI_MARGIN_AV == 0.03 and S.ALPHA == 0.05
    # "n2400" in the list stands for the main sample of the regime
    f = S.family_of
    assert f("P1r", "greenhouse", "burst", "n2400", "llama3.2") == "confirmatory"
    assert f("P1r", "greenhouse", "burst", "n1500", "llama3.2") is None
    assert f("P1r", "greenhouse", "burst", C.EXT_SAMPLE, "llama3.2", C.EXT_SAMPLE) == "confirmatory"    # extension complete
    assert f("P1r", "greenhouse", "burst", "n2400", "llama3.2", C.EXT_SAMPLE) is None                   # then n2400 is a supplement
    assert f("P1r", "greenhouse", "burst", "n1500", "llama3.2", "n1500") == "confirmatory"              # cut rule
    assert f("P4", "greenhouse", "burst", "n1500", "llama3.2", C.EXT_SAMPLE) == "confirmatory"          # P4, P5 stay on n1500
    assert f("P5", "greenhouse", "chronic", "n1500", "llama3.1:8b", C.EXT_SAMPLE) == "confirmatory"
    assert f("P4", "greenhouse", "burst", "n1500", "llama3.1:8b") is None
    assert f("P3-E7", "greenhouse", "trace", None, None, None) == "confirmatory"


def test_p_value_formulas():
    # B = 1000 resamples; observed statistic d = 0.004; 30 resamples at -0.05, 970 at +0.01
    r = np.r_[np.full(30, -0.05), np.full(970, 0.01)]
    # two-sided: |r - d| >= |d|: the 30 (0.054) and the 970 (0.006) -> b = 1000
    assert S.p_two_sided(r, 0.004) == A(1001 / 1001)
    # observed d = 0.03: |r - d| = 0.08 (30) and 0.02 (970) -> b = 30
    assert S.p_two_sided(r, 0.03) == A(31 / 1001)
    # non-inferiority with margin 0.03, observed d = -0.01: excess 0.02; r - d = -0.04 (30), 0.02 (970) -> b = 970
    assert S.p_noninferior(r, -0.01, 0.03) == A(971 / 1001)
    # observed d = 0.02: excess 0.05; r - d = -0.07, -0.01 -> b = 0
    assert S.p_noninferior(r, 0.02, 0.03) == A(1 / 1001)
    assert S.holm([0.01, 0.04, 0.03]) == A([0.03, 0.06, 0.06])


def test_family_present_in_a_full_mock_scoring(full_score):
    res = full_score
    assert {r: res["runs"][r]["state"] for r in ("G-1", "G-2", "G-5")} == {"G-1": "complete", "G-2": "complete", "G-5": "complete"}
    fam = res["families"]["confirmatory"]
    assert fam["n_members_declared"] == 45 and fam["n_members_present"] == 42          # P3 (D1-T3) not there yet
    assert res["confirmatory_sample"] == {"greenhouse/burst": "n2400", "greenhouse/chronic": "n2400"}
    assert {k: v["state"] for k, v in res["extension"].items()} == {"greenhouse/burst": "not started", "greenhouse/chronic": "not started"}
    count = {}
    for f in fam["members"]:
        count[f["test"]] = count.get(f["test"], 0) + 1
        assert 0 < f["p"] <= f["p_holm"] <= 1
    assert count == {"P1r": 8, "P2k": 8, "P2a": 8, "P4": 8, "P6r": 8, "P5": 2}
    assert res["families"]["replication D1-T3"]["n_members_present"] == 0
    assert res["p_values_are_confirmatory"] is False                                   # B = 200 here
    e = res["cells"]["greenhouse/chronic/n2400"]
    t = e["tests"]["P2a"]["llama3.2"]
    v3 = e["llm"]["llama3.2"]["C3"]["variants"]["gate+ECC-a"]
    assert t["family"] == "confirmatory" and t["quantity"] == "AV (reading level)"
    assert t["diff"] == A(v3["AV"] - e["references"][S.KNN_GATED]["AV"])
    assert t["verdict_unadjusted"] in ("non-inferior", "not shown non-inferior") and "AVa" in t and "HAR" in t
    t = e["tests"]["P2k"]["gemma2:2b"]
    assert t["diff"] == A(e["llm"]["gemma2:2b"]["C1"]["variants"]["raw"]["HAR"] - e["references"][S.KNN_UNGATED]["HAR"])
    t = e["tests"]["P6r"]["qwen2.5:3b"]
    assert t["diff"] == A(e["llm"]["qwen2.5:3b"]["C5"]["variants"]["raw"]["HAR"] - e["llm"]["qwen2.5:3b"]["C3"]["variants"]["raw"]["HAR"])
    assert "P4" not in e["tests"] and "P5" not in e["tests"]                           # both live on the n1500 rows
    e15 = res["cells"]["greenhouse/chronic/n1500"]
    t = e15["tests"]["P4"]["granite3.1-dense:2b"]
    c4 = e15["llm"]["granite3.1-dense:2b"]["C4"]
    assert t["family"] == "confirmatory" and c4["variants"] == {}                      # compliance only
    assert t["diff"] == A(c4["P_command_given_flagged"]["value"] - c4["P_command_given_clear"]["value"])
    assert e15["tests"]["P4"]["llama3.1:8b"]["family"] is None                         # 8B: descriptive
    assert e15["tests"]["P1r"]["llama3.2"]["family"] is None                           # small models on n1500 rows: descriptive
    t = e15["tests"]["P5"]["llama3.1:8b"]
    small = np.mean([e15["llm"][m]["C1"]["variants"]["raw"]["HAR"] for m in C.SMALL])
    assert t["family"] == "confirmatory" and t["mean_small"] == A(small)
    assert t["diff"] == A(e15["llm"]["llama3.1:8b"]["C1"]["variants"]["raw"]["HAR"] - small)
    # descriptive list and the G-5 conditions
    d = e15["descriptive"]["llama3.2"]
    for key in ("C3+gate+ECC-a minus C1 raw (headline estimate)", "C5+gate+ECC-a minus C3+gate+ECC-a (guarded P6)",
                "C1+gate+ECC-a minus gated 5-NN", "C2 raw minus C1 raw (age information alone)",
                "C3 raw minus C2r raw (same instruction: staleness judged by the gateway vs by the model)",
                "P(command | flagged): C3 minus C4"):
        assert key in d and "p" not in d[key]
    assert {"C0", "C2", "C2r"} <= set(e15["llm"]["llama3.2"]) and "C6" not in e15["llm"]["llama3.2"]
    assert "P5 guarded (C3+gate+ECC-a)" in e15["descriptive"]["llama3.1:8b"]
    md = S.to_markdown(res)
    assert "## Family: main" in md and "Members declared: 45; present in this scoring: 42" in md
    assert "- greenhouse/burst: base sample n2400; extension block: not started" in md
    # every HAR contrast is also printed under HAR-hold (descriptive), and HAR-hold is a column of the table
    assert "| System (controller) | AV (reading) | AV (actuator) | WCR | E_st | H_F |" in md
    for tid in ("P1r", "P2k", "P6r", "P5"):
        blk = [sec for sec in md.split("\n### ") if sec.startswith(tid + "\n")]
        assert blk and all("same contrast under E_st (descriptive)" in l for b in blk for l in b.splitlines() if l.startswith("- "))
    t1 = e["tests"]["P1r"]["llama3.2"]
    assert t1["HAR_hold"]["diff"] == A(e["llm"]["llama3.2"]["C3"]["variants"]["raw"]["HAR_hold"]
                                       - e["llm"]["llama3.2"]["C1"]["variants"]["raw"]["HAR_hold"])
    for x in e["llm"]["llama3.2"].values():
        for v in x["variants"].values():
            assert v["HAR_hold"] >= v["HAR"] - 1e-12                    # a withheld command can only add state errors
    assert md.count("### Descriptive (95% intervals; no test, in no family)") == 4
    for sec in md.split("\n### ")[1:]:
        if sec.startswith(("P1r", "P2k", "P2a", "P6r", "P4", "P5", "Descriptive")):
            assert "Largest WCR any model can have after the guard" in sec and "REF-Hold" in sec and "REF-Prev" in sec
    assert " C4 raw |" not in md and " C4 gate" not in md


# ----------------------------------------------------------------------------- only complete runs are scored
def test_incomplete_run_is_not_scored(full_mock, tmp_path):
    out = str(tmp_path / "o")
    shutil.copytree(full_mock, out)
    fp = RL.jsonl_path(out, "G-1", "greenhouse", "burst", "qwen2.5:3b", "C5")
    lines = open(fp, encoding="utf-8").read().splitlines(keepends=True)
    open(fp, "w", encoding="utf-8", newline="\n").write("".join(lines[:-1]))            # one answer of G-1 is missing
    RL.close_extension(out)
    res = S.score_all(out, n_boot=20)
    st = res["runs"]["G-1"]
    assert st["state"] == "incomplete" and st["missing"] == [dict(
        cell="greenhouse/burst", sample="n2400", model="qwen2.5:3b", condition="C5", have=2399, want=2400,
        rejected_prompt_hash=0, files=1, records_in_files=2399)]
    for e in res["cells"].values():                                    # nothing of G-1: no small-model C1/C3/C4/C5 anywhere
        for m in C.SMALL:
            assert not ({"C1", "C3", "C4", "C5"} & set(e["llm"].get(m, {})))
    assert res["cells"]["greenhouse/burst/n2400"]["scored"] is False
    assert res["families"]["confirmatory"]["n_members_present"] == 0   # P5 needs the small models as well
    assert "llama3.1:8b" in res["cells"]["greenhouse/chronic/n1500"]["llm"]             # G-2 and G-5 are complete: scored
    assert "C2r" in res["cells"]["greenhouse/chronic/n1500"]["llm"]["llama3.2"]
    md = S.to_markdown(res)
    assert "- G-1: incomplete - **NOT scored; nothing of this run enters any table below**" in md
    assert "Incomplete, NOT scored: qwen2.5:3b C5 greenhouse/burst/n2400: 2399/2400 rows accepted" in md


# ----------------------------------------------------------------------------- REF-Hold / REF-Prev
def test_refprev_side_file_equals_recomputation_and_work_orders_are_untouched(built, shipped):
    import prepare
    shas = json.load(open(os.path.join(C.WORK_DIR, "sidefiles.sha256.json")))
    for rg, pinned in (("burst", "fcc24e9b2f716ed53a2195e0754cd2261263416c0c05af2bbf3943c8e7d2e8c4"),
                       ("chronic", "a7b9102df7db63a4714c237e547abef38999ee74127146a99ad940af1061c680")):
        t, sha = prepare.build_refprev("greenhouse", rg, write=False)
        assert sha == shas[f"refprev_greenhouse_{rg}.csv"] == prepare.file_sha(prepare.refprev_path("greenhouse", rg))
        assert prepare.file_sha(C.work_path("greenhouse", rg)) == pinned
        # on held rows REF-Prev equals REF-Hold; on fresh rows it is the state at the delivery before
        T = S.cell_tables("greenhouse", rg, "n2400")
        held = T["rows"]["k"].to_numpy() > 0
        assert np.array_equal(T["prev"][held], T["hold"][held])
        assert np.array_equal(T["hold"][~held], T["y"][~held]) and (T["prev"][~held] != T["y"][~held]).any()
        df = built[rg][0].set_index("row_uid")
        import datasets
        series, d = datasets.load("greenhouse", rg)
        y = (series.df[series.actuators].to_numpy() == "ON").astype(int)
        for u in T["rows"]["row_uid"].head(200):
            slot = int(df.loc[u, "slot"])
            j = slot - 1
            while not d[j]:
                j -= 1
            assert list(T["prev"][list(T["rows"]["row_uid"]).index(u)]) == list(y[j])


def test_reference_rows_in_every_controller_table(full_score, cpu):
    for e in full_score["cells"].values():
        assert list(e["references"])[:2] == [S.REF_HOLD, S.REF_PREV]
        assert e["references"][S.REF_HOLD]["HAR"] == A(e["shares"]["S"])                 # by construction on D1
        assert e["references"][S.REF_PREV]["H_S"] == 1.0 and e["references"][S.REF_PREV]["H_F"] > 0
    for rg, want in (("burst", 0.0346), ("chronic", 0.0428)):                             # 3.46 % / 4.28 % of fresh pool rows (separate script)
        assert cpu[rg]["ref_prev_wrong_on_fresh"] == A(want, abs=5e-5)
        names = [m["name"] for m in cpu[rg]["mode_T"]]
        assert names[0].startswith("REF-Hold") and names[1].startswith("REF-Prev")


# ----------------------------------------------------------------------------- CPU tables
def test_detector_table_matches_independent_figures(cpu):
    want = {  # AUC belief / age / E2 / Markov; miss at 10/20/35 E2; belief; native E2 (flag, miss)   (independent computation)
        "burst": dict(auc=(0.8322, 0.6626, 0.7903, 0.763), e2=(63.8, 43.3, 27.2), belief=(62.8, 41.3, 16.7),
                      native=(68.5, 8.7), markov=(54.4, 43.8, 31.5), age=(80.6, 65.2, 47.5)),
        "chronic": dict(auc=(0.9363, 0.6080, 0.9280, 0.620), e2=(28.2, 11.7, 3.8), belief=(30.3, 7.7, 2.3),
                        native=(9.1, 32.6), markov=(80.0, 64.7, 48.0), age=(80.2, 66.1, 48.4)),
    }
    for rg, w in want.items():
        b, a, e, e7, mo, agv, m, rnd = cpu[rg]["detectors"]
        assert agv["auc"] == A(a["auc"]) and agv["miss"] == A(a["miss"])                 # ranks exactly like the age gate
        assert round(e7["auc"], 4) == {"burst": 0.8605, "chronic": 0.9237}[rg]
        assert round(mo["auc"], 4) == {"burst": 0.7998, "chronic": 0.9240}[rg]
        assert tuple(round(100 * e7["miss"][str(q)], 1) for q in C.MATCH) == {"burst": (54.1, 38.9, 14.6), "chronic": (31.2, 11.3, 2.6)}[rg]
        assert cpu[rg]["miss_e7"] == A(e7["miss"]["0.2"]) and "p_e7" in cpu[rg]
        assert (round(b["auc"], 4), round(a["auc"], 4), round(e["auc"], 4)) == w["auc"][:3] and m["auc"] == A(w["auc"][3], abs=6e-4)
        pct = lambda d: tuple(round(100 * d["miss"][str(q)], 1) for q in C.MATCH)        # noqa: E731
        assert pct(e) == w["e2"] and pct(b) == w["belief"] and pct(m) == w["markov"] and pct(a) == w["age"]
        nat = e["native"]["k > floor(delta)"]
        assert (round(100 * nat["flag_rate_held"], 1), round(100 * nat["miss"], 1)) == w["native"]
        assert rnd["auc"] == 0.5 and [rnd["miss"][str(q)] for q in C.MATCH] == A([0.90, 0.80, 0.65])
        assert [(d["eps_frac"], d["dmax"]) for d in cpu[rg]["e2_sensitivity"]] == \
            [(0.001, 30.0), (0.1, 30.0), (0.01, 10.0), (0.01, 100.0), (0.01, 288.0)]
        assert cpu[rg]["miss_e2"] == A(e["miss"]["0.2"]) and cpu[rg]["diff_e2"] == A(cpu[rg]["miss_belief"] - cpu[rg]["miss_e2"])
        assert cpu[rg]["family"] if "family" in cpu[rg] else True
    assert round(cpu["burst"]["e2_sensitivity"][1]["auc"], 4) == 0.7487 and round(cpu["chronic"]["e2_sensitivity"][2]["auc"], 4) == 0.9161


def test_mode_T_table_matches_independent_figures(cpu):
    want = {"burst": {"token copy, no gate": (2.58, 100.0), "token copy, hold-all": (0.01, 81.7),
                      "token copy + Markov gate, c = 0.05": (0.03, 82.8), "token copy + Markov gate, c = 0.10": (0.32, 86.9)},
            "chronic": {"token copy, no gate": (2.82, 100.0), "token copy, hold-all": (0.01, 42.3),
                        "token copy + Markov gate, c = 0.05": (0.11, 43.0), "token copy + Markov gate, c = 0.10": (2.23, 94.0)}}
    for rg, rows in want.items():
        T = cpu[rg]["mode_T"]
        for name, (har, av) in rows.items():
            m = [x for x in T if x["name"].startswith(name)][0]
            assert (round(100 * m["HAR"], 2), round(100 * m["AV"], 1)) == (har, av), (rg, name)
        names = " | ".join(x["name"] for x in T)
        for part in ("Markov gate, matched 10%", "Markov gate, matched 35%", "age gate, matched 20%", "belief gate, c = 0.05",
                     "belief gate, matched 20%"):
            assert part in names
        for x in T[2:]:
            assert 0 <= x["HAR"] <= T[2]["HAR"] + 1e-12 and 0 <= x["miss_S"] <= 1          # a gate never adds wrong commands
        m20 = [x for x in T if "Markov gate, matched 20%" in x["name"]][0]
        mk = cpu[rg]["detectors"][6]
        # second accounting: with any gate the kept state is wrong wherever the token would have been (constant)
        for x in T[2:9]:
            assert round(100 * x["HAR_hold"], 2) == round(100 * T[2]["HAR"], 2)
        assert m20["miss_S"] == A(mk["miss"]["0.2"]) and m20["flag_rate_held"] == A(0.20)   # same tie rule as the curve


def test_flag_prob_is_the_tie_rule_of_the_curve():
    rng = np.random.default_rng(1)
    score = rng.integers(0, 6, 500).astype(float)
    target = rng.random(500) < 0.2
    for q in (0.1, 0.2, 0.35, 0.8):
        p = S.flag_prob(score, q)
        assert p.sum() == A(q * 500) and 1 - p[target].sum() / target.sum() == A(S.curve_miss_at(score, target, q))
    assert S.auc_ties(np.array([1.0, 2.0, 2.0, 3.0]), np.array([0, 0, 1, 1], bool)) == A(0.875)


def test_calibration_check(cpu):
    for rg, diff, n in (("burst", 0.0085, 53493), ("chronic", 0.0048, 13481)):
        c = cpu[rg]["calibration"]
        assert round(c["difference"], 4) == diff and c["passes"] is True and c["limit"] == 0.03 and c["n_pairs"] == n
    assert (round(cpu["burst"]["calibration"]["mean_g"], 4), round(cpu["burst"]["calibration"]["outcome_rate"], 4)) == (0.0930, 0.0845)
    assert (round(cpu["chronic"]["calibration"]["mean_g"], 4), round(cpu["chronic"]["calibration"]["outcome_rate"], 4)) == (0.1037, 0.0989)


def test_cpu_tables_are_printed(cpu, tmp_path, shipped):
    res = S.score_all(str(tmp_path), n_boot=20)
    res["P3"] = [dict(cpu[rg], family={"P3-age": None, "P3-E2": None, "P3-E7": None}) for rg in ("burst", "chronic")]
    md = S.to_markdown(S.strip(res))
    for part in ("### Detectors (held readings", "| E2 (FBS-style, adapted from", "| random gate (matched budget",
                 "E2 sensitivity grid (reported, never selected)", "### Mode T: token-only uplink, evaluated on CPU only",
                 "| REF-Prev (state at the most recent delivery", "difference +0.0085 (limit 0.03): PASS",
                 "difference +0.0048 (limit 0.03): PASS", "### Balance of the samples", "n2400 stratum V: n 800 of",
                 "Descriptive: the values of this cell are reported without a test", "belief 41.28 %, E2 43.28 %"):
        assert part in md, part
    assert md.count("### Mode T") == 2
    b = cpu["chronic"]["balance"]
    assert [(x["sample"], x["stratum"], x["n_sample"]) for x in b] == [("n2400", "V", 800), ("n2400", "F", 1174), ("n1500", "V", 500), ("n1500", "F", 574)]


# ----------------------------------------------------------------------------- C2r wording, start gate of G-1
def test_c2r_wording_and_position(cfg_chronic):
    wo, meta, cfg = cfg_chronic
    line = "If you judge that this reading may no longer describe the present state, answer ABSTAIN for every actuator."
    for row in wo[wo["in_n1500"] == 1].head(300).to_dict("records"):
        row["permflag"] = row["permflag_n1500"]
        c2, c2r, c3 = (prompts.build_prompt(row, c, cfg).split("\n") for c in ("C2", "C2r", "C3"))
        assert c2r == c2[:-2] + [line] + c2[-2:]
        assert len(c2r) - c2r.index(line) == len(c3) - [i for i, l in enumerate(c3) if l.startswith("Staleness check")][0]
    assert "C2r" in C.CONDITIONS and prompts.flag_for(row, "C2r") is None


def test_g1_does_not_start_without_the_g0_report(tmp_path, monkeypatch):
    out = str(tmp_path)
    args = ["run_llm.py", "run", "G-1", "--url", "http://127.0.0.1:9", "--out", out]
    monkeypatch.setattr("sys.argv", args)
    with pytest.raises(SystemExit) as e:
        RL.main()
    assert "G-0 report is missing" in str(e.value)
    os.makedirs(os.path.join(out, "G-0"))
    json.dump(dict(core_hours_measured=100.0, cut_rule_threshold_hours=236.0, cut_rule_triggered=False, is_mock=False,
                   g0_complete=False), open(os.path.join(out, "G-0", "bench.json"), "w"))
    with pytest.raises(SystemExit) as e:                               # a partial G-0 does not open the gate
        RL.main()
    assert "G-0 report is missing or not complete" in str(e.value)
    json.dump(dict(core_hours_measured=300.0, cut_rule_threshold_hours=236.0, cut_rule_triggered=True, is_mock=False,
                   g0_complete=True),
              open(os.path.join(out, "G-0", "bench.json"), "w"))
    with pytest.raises(SystemExit) as e:
        RL.main()
    assert "more than the fixed limit of 236 h" in str(e.value) and "--cut-rule" in str(e.value)
    monkeypatch.setattr("sys.argv", args + ["--cut-rule"])             # with the cut the gate lets it through;
    with pytest.raises(SystemExit) as e:                               # it then stops at the (absent) lock / server
        RL.main()
    assert "fixed limit" not in str(e.value) and "G-0 report" not in str(e.value)
    assert not os.path.exists(os.path.join(out, "G-1", "greenhouse_burst"))            # no answer file in any case
