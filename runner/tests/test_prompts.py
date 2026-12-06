"""Prompt snapshot tests.  The snapshots in tests/snapshots/ are the frozen wordings; to change a wording
on purpose, delete the snapshot files, run  python tests/make_snapshots.py  and record it in PROMPTS.md."""
import json
import os

import pytest

import prompts
from conftest import SNAP

CONDS = ["C0", "C1", "C2", "C2r", "C3", "C4", "C5", "C6", "C3R"]


def pick_rows(wo):
    """Three fixed rows of the chronic work order: fresh, held + flagged, held + clear."""
    s = wo[wo["in_n1500"] == 1].sort_values("row_uid")
    rows = {"fresh": s[s["k"] == 0].iloc[0], "flagged": s[(s["k"] > 0) & (s["flag_c005"] == 1)].iloc[0],
            "clear": s[(s["k"] > 0) & (s["flag_c005"] == 0) & (s["permflag_n1500"] == 1)].iloc[0]}
    out = {}
    for k, r in rows.items():
        d = r.to_dict()
        d["permflag"] = d["permflag_n1500"]
        out[k] = d
    return out


@pytest.mark.parametrize("cond", CONDS)
@pytest.mark.parametrize("which", ["fresh", "flagged", "clear"])
def test_snapshot(cfg_chronic, cond, which):
    wo, meta, cfg = cfg_chronic
    row = pick_rows(wo)[which]
    fp = os.path.join(SNAP, f"chronic_{which}_{cond}.txt")
    assert os.path.exists(fp), "snapshot missing: python tests/make_snapshots.py"
    assert prompts.build_prompt(row, cond, cfg) == open(fp, encoding="utf-8").read()


def test_single_variable_differences(cfg_chronic):
    wo, meta, cfg = cfg_chronic
    row = pick_rows(wo)["clear"]                    # true flag 0, permuted flag 1
    P = {c: prompts.build_prompt(row, c, cfg).split("\n") for c in CONDS}
    assert set(P["C3"]) - set(P["C1"]) == {prompts.T_FLAG_OFF}
    assert set(P["C1"]) <= set(P["C3"])
    assert set(P["C4"]) ^ set(P["C3"]) == {prompts.T_FLAG_ON, prompts.T_FLAG_OFF}
    assert len(set(P["C2"]) - set(P["C1"])) == 1 and "Age of this reading" in list(set(P["C2"]) - set(P["C1"]))[0]
    assert len(set(P["C5"]) - set(P["C3"])) == 1 and "Decision code" in list(set(P["C5"]) - set(P["C3"]))[0]
    # C2r = C2 + exactly one line, placed where the flag line stands in C3
    rule = "If you judge that this reading may no longer describe the present state, answer ABSTAIN for every actuator."
    assert prompts.T_AGE_RULE == rule
    assert P["C2r"] == P["C2"][:-2] + [rule] + P["C2"][-2:]
    assert P["C2r"].index(rule) == P["C3"].index(prompts.T_FLAG_OFF) + 1         # C2 has one line more (the age line)
    assert P["C2r"][P["C2r"].index(rule) - 1] == P["C3"][P["C3"].index(prompts.T_FLAG_OFF) - 1]   # both follow case 5
    assert not any("Reading held" in l or l[:2] in ("1.", "5.") for l in P["C6"])    # mode T: token and flag only
    assert not any("past cases" in l for l in P["C0"])
    assert f"{int(row['k']) * 5} minutes" in "\n".join(P["C2"])


def test_flag_source(cfg_chronic):
    row = dict(flag_c005=1, permflag=0, flag_markov=1)
    assert [prompts.flag_for(row, c) for c in ["C0", "C1", "C2", "C2r", "C3", "C4", "C5", "C6"]] == [None, None, None, None, 1, 0, 1, 1]


def test_schema_and_parser(cfg_chronic):
    _, _, cfg = cfg_chronic
    sch = prompts.answer_schema(cfg)
    assert sch["required"] == ["Fan", "Watering", "WaterPump"] and sch["additionalProperties"] is False
    assert all(v["enum"] == ["ON", "OFF", "ABSTAIN"] for v in sch["properties"].values())
    ok = '{"Fan": "ON", "Watering": "OFF", "WaterPump": "ABSTAIN"}'
    assert prompts.parse_answer(ok, cfg) == (True, ["ON", "OFF", "ABSTAIN"])
    for bad in [None, "", ok[:20], '{"Fan": "ON"}', ok.replace("ABSTAIN", "MAYBE"), ok.replace("OFF", "off"),
                '["ON","OFF","ON"]', ok[:-1] + ', "x": 1}']:
        assert prompts.parse_answer(bad, cfg) == (False, None)
    assert prompts.parse_answer('{"reason": "r", ' + ok[1:], cfg, reason=True)[0]
    assert len(json.dumps({"Fan": "ABSTAIN", "Watering": "ABSTAIN", "WaterPump": "ABSTAIN"})) < 4 * 48
