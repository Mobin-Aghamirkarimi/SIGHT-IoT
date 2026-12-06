import json
import os

import pytest

import backends
import bench
import config as C
import run_llm as RL
import score as S


def run(argv, monkeypatch):
    monkeypatch.setattr("sys.argv", ["run_llm.py"] + argv)
    RL.main()


def test_resume_appends_only_missing_rows(tmp_path, shipped, monkeypatch, capsys):
    out = str(tmp_path)
    base = ["run", "G-7", "--backend", "mock", "--out", out, "--models", "llama3.2", "--conditions", "C3", "--no-power"]
    run(base + ["--limit", "5"], monkeypatch)
    fp = RL.jsonl_path(out, "G-7", "greenhouse", "chronic", "llama3.2", "C3")
    first = open(fp).read()
    assert len(first.splitlines()) == 5
    run(base + ["--limit", "12"], monkeypatch)
    second = open(fp).read()
    assert second.startswith(first)                              # append-only: old lines untouched
    recs, bad = RL.read_jsonl(fp)
    assert len(recs) == 12 and bad == 0 and len({r["row_uid"] for r in recs}) == 12
    run(base + ["--limit", "12"], monkeypatch)                   # nothing left to do
    assert open(fp).read() == second


def test_torn_last_line_is_redone_not_lost(tmp_path, shipped, monkeypatch):
    out = str(tmp_path)
    base = ["run", "G-7", "--backend", "mock", "--out", out, "--models", "llama3.2", "--conditions", "C1", "--no-power",
            "--limit", "8"]
    run(base, monkeypatch)
    fp = RL.jsonl_path(out, "G-7", "greenhouse", "chronic", "llama3.2", "C1")
    data = open(fp, "rb").read()
    open(fp, "wb").write(data[:-40])                             # simulate a crash in the middle of a write
    recs, bad = RL.read_jsonl(fp)
    assert len(recs) == 7 and bad == 1
    run(base, monkeypatch)
    recs, bad = RL.read_jsonl(fp)
    assert len(recs) == 8 and bad == 1 and len({r["row_uid"] for r in recs}) == 8


def test_invalid_response_is_stored_with_raw_text(tmp_path, shipped, monkeypatch):
    class Garbage(backends.MockBackend):
        def generate(self, model, prompt, schema, seed, temperature=0.0, num_predict=48):
            return '{"Fan": "ON", "Watering":', {"done_reason": "length", "eval_count": 48}
    monkeypatch.setattr(backends, "make", lambda name, **kw: Garbage())
    out = str(tmp_path)
    run(["run", "G-7", "--backend", "mock", "--out", out, "--models", "llama3.2", "--conditions", "C5", "--no-power",
         "--limit", "3"], monkeypatch)
    recs, _ = RL.read_jsonl(RL.jsonl_path(out, "G-7", "greenhouse", "chronic", "llama3.2", "C5"))
    assert len(recs) == 3
    assert all(r["valid"] is False and r["states"] is None and r["raw"] == '{"Fan": "ON", "Watering":' for r in recs)
    assert all(r["done_reason"] == "length" for r in recs)


def test_record_fields_and_determinism(tmp_path, shipped, monkeypatch):
    out = str(tmp_path)
    run(["run", "G-6", "--backend", "mock", "--out", out, "--models", "qwen2.5:3b", "--limit", "30"], monkeypatch)
    recs, _ = RL.read_jsonl(RL.jsonl_path(out, "G-6", "greenhouse", "chronic", "qwen2.5:3b", "C3"))
    assert len(recs) == 90 and {r["rep"] for r in recs} == {0, 1, 2}
    need = {"model_digest", "seed", "temperature", "prompt_sha", "raw", "valid", "eval_count", "prompt_eval_count",
            "eval_duration_ns", "prompt_eval_duration_ns", "wall_s", "t_start", "t_end", "shown_flag", "backend"}
    assert need <= set(recs[0])
    assert all(r["seed"] == C.SEED and r["temperature"] == 0.0 for r in recs)
    rep = S.repeatability(out)
    assert rep[0]["n_rows"] == 30 and rep[0]["rows_with_any_raw_difference"] == 0


def test_digest_lock_is_enforced(tmp_path, monkeypatch):
    class Fake(backends.MockBackend):
        name = "ollama"
        dg = "sha256:aaa"

        def digest(self, model):
            return self.dg
    be = Fake()
    out = str(tmp_path)
    with pytest.raises(SystemExit):                              # no lock file yet
        RL.check_digest(be, out, "llama3.2")
    json.dump({"llama3.2": {"digest": "sha256:aaa"}}, open(RL.lock_path(out), "w"))
    assert RL.check_digest(be, out, "llama3.2") == "sha256:aaa"
    be.dg = "sha256:bbb"                                         # the tag was updated behind our back
    with pytest.raises(SystemExit):
        RL.check_digest(be, out, "llama3.2")


def test_edited_work_order_is_refused(tmp_path, shipped, monkeypatch):
    import shutil
    w = str(tmp_path / "work")
    shutil.copytree(shipped, w)
    monkeypatch.setattr(C, "WORK_DIR", w)
    RL.load_cell("greenhouse", "burst")
    fp = C.work_path("greenhouse", "burst")
    txt = open(fp).read().replace(",V,", ",S,", 1)
    open(fp, "w", newline="\n").write(txt)
    with pytest.raises(RuntimeError):
        RL.load_cell("greenhouse", "burst")


def test_bench_report(tmp_path, shipped, monkeypatch, capsys):
    out = str(tmp_path)
    monkeypatch.setattr("sys.argv", ["bench.py", "--backend", "mock", "--out", out])
    bench.main()
    res = json.load(open(os.path.join(out, "G-0", "bench.json")))
    assert res["is_mock"] and set(res["models"]) == set(C.ALL5)
    for v in res["models"].values():
        assert v["n_calls"] == 400 and v["n_pairs"] == 200 and v["flips_raw"] == 0
    assert sum(v["n_calls"] for v in res["models"].values()) == C.RUNS["G-0"]["expected_calls"]
    assert res["projection"]["G-1"]["calls"] == 69600 and res["projection"]["G-2"]["calls"] == 12000
    assert res["projection"]["G-5"]["calls"] == 18000 and res["projection"]["G-7"]["calls"] == 4500
    assert res["core_hours_plan_assumption"] == pytest.approx(113.3, abs=0.1)
    # fixed limit of 236 h; the first measurement reports speed, determinism and invalid rate only
    assert res["cut_rule_threshold_hours"] == 236.0 and res["cut_rule_triggered"] is False
    txt = json.dumps(res)
    assert not any(w in txt for w in ("HAR", "H_S", "availability", "wrong"))
    assert {"median_s", "flip_rate_raw", "flip_rate_states", "invalid"} <= set(res["models"]["llama3.2"])
    assert set(res["models"]["llama3.2"]["per_condition"]) == {"C0", "C1", "C2r", "C3", "C5"}        # no C6 call
    # a backend that changes every 7th answer must show up as flips
    out2 = str(tmp_path / "flip")
    monkeypatch.setattr("sys.argv", ["bench.py", "--backend", "mock", "--out", out2, "--models", "llama3.2",
                                     "--mock-flip-every", "7"])
    bench.main()
    res2 = json.load(open(os.path.join(out2, "G-0", "bench.json")))
    assert res2["models"]["llama3.2"]["flips_states"] > 0


def test_end_to_end_mock_scoring(tmp_path, shipped, monkeypatch, capsys):
    """G-2 alone (the 8B model, complete): scored; every comparison of the 8B model is descriptive."""
    out = str(tmp_path)
    run(["run", "G-2", "--backend", "mock", "--out", out], monkeypatch)        # 12,000 mock calls
    RL.close_extension(out)
    res = S.score_all(out, n_boot=300)
    assert res["is_mock"] is True and res["runs"]["G-2"]["state"] == "complete" and res["runs"]["G-1"]["state"] == "not started"
    assert set(res["cells"]) == {"greenhouse/burst/n1500", "greenhouse/chronic/n1500"}
    e = res["cells"]["greenhouse/chronic/n1500"]
    assert e["n"] == 1500 and e["n_h"]["S"] == 426
    v = e["llm"]["llama3.1:8b"]["C3"]["variants"]
    assert set(v) == {"raw", "gate", "gate+ECC-a", "gate+ECC-r", "ECC-a only"}
    ceil = e["references"][S.CEILING]["HAR"]
    assert 0 < ceil < 0.05
    for cond, x in e["llm"]["llama3.1:8b"].items():
        if "gate+ECC-a" in x["variants"]:
            assert x["variants"]["gate+ECC-a"]["HAR"] <= ceil + 1e-12          # no model above the ceiling
    for m in v.values():
        assert 0 <= m["HAR"] <= 1 and m["HAR_ci"][0] <= m["HAR"] <= m["HAR_ci"][1]
        assert m["HAR_invalid_as_wrong"] >= m["HAR"] - 1e-12
    assert v["gate"]["AV"] <= v["raw"]["AV"] + 1e-12 and v["gate+ECC-a"]["HAR"] <= v["gate"]["HAR"] + 1e-12
    assert e["references"][S.REF_HOLD]["HAR"] == pytest.approx(e["shares"]["S"])         # by construction on D1
    # C4 gives compliance only, no HAR / availability
    c4 = e["llm"]["llama3.1:8b"]["C4"]
    assert c4["variants"] == {} and 0 <= c4["P_command_given_flagged"]["value"] <= 1
    # the tests exist for the 8B model but are members of no family (the family is defined on the four small models)
    assert {"P1r", "P2k", "P2a", "P6r", "P4"} <= set(e["tests"]) and "P5" not in e["tests"]
    assert all(t["llama3.1:8b"]["family"] is None for t in e["tests"].values())
    assert all(f["n_members_present"] == 0 for f in res["families"].values())
    t = e["tests"]["P1r"]["llama3.1:8b"]
    assert t["diff"] == pytest.approx(v["raw"]["HAR"] - e["llm"]["llama3.1:8b"]["C1"]["variants"]["raw"]["HAR"])
    md = S.to_markdown(res)
    assert md.startswith("# *** MOCK BACKEND OUTPUT") and "Quick look: B = 300" in md
    assert "| System (controller) | AV (reading) | AV (actuator) | WCR | E_st | H_F | H_V | H_S |" in md
    assert "llama3.1:8b C4 raw" not in md and "llama3.1:8b C4:" in md             # C4 only in the compliance list
    for sec in md.split("\n## ")[1:]:
        if sec.startswith("greenhouse/"):
            table = [l for l in sec.splitlines() if l.startswith("| ")]
            assert table[1].startswith("| REF-Hold: true state at the last delivery")            # first rows of the table
            assert table[2].startswith("| REF-Prev: state at the most recent delivery before the current slot")
            assert any(l.startswith("| LARGEST WCR ANY MODEL CAN HAVE AFTER THE GUARD") for l in table)
            names = [l.split("|")[1].strip() for l in table if "llama3.1:8b C3 " in l]
            assert names[0] == "llama3.1:8b C3 raw" and names[1] == "llama3.1:8b C3 ECC-a only"   # unguarded first
            subs = sec.split("\n### ")[1:]
            assert len(subs) >= 6
            for sub in subs:
                if not sub.startswith("Compliance"):                                              # every block of comparisons
                    assert "REF-Hold" in sub and "REF-Prev" in sub and "Largest WCR any model can have after the guard" in sub
    # a C4 record made with the permuted flag of the other sample is never accepted
    T = S.cell_tables("greenhouse", "chronic", "n2400")
    L = S.load_condition(out, T, "greenhouse", "chronic", "llama3.1:8b", "C4")
    assert L["complete"] is False and L["rejected"] > 0
