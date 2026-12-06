"""prompts_d2.py - prompt builder of the second dataset D2-P (runs G-3a and G-3b).

Version d2-v1.  The SHA-256 of this file and of the prompt snapshots in tests/snapshots_d2/ are pinned in
cells_extra.EXTRA_PINNED.  G-3a and G-3b are asked with a real model server only after these hashes are marked frozen
(work/d2p_frozen.json, written by `python prepare_extra.py --freeze-d2p` once the addendum that freezes them is signed);
until then run_llm.py refuses them (the mock backend can run them as a software test).

Same block structure and the same shared lines as dataset D1 (imported from prompts.py, not copied), plus:
  policy block  the operating rule of the greenhouse, in words (G-3a: every condition; G-3b: none);
  clock line    the current time at the gateway (both runs), since the rule depends on the hour;
  case time     every retrieved case starts with its time of day (`Time HH:MM, ...`), a past fact of the delivered
                knowledge base, so that a case recorded at another hour is not read as a contradiction of the rule.
Conditions: C1, C3, C4, C5 (G-3a, with the policy text) and C1np, C3np (G-3b: C1 and C3 without the policy text).
Between two conditions only the lines named in their description differ; C4 is C3 with the permuted flag.
"""
import os

from prompts import (STATES, T_ANSWER, T_CASE, T_CASES, T_FLAG_OFF, T_FLAG_ON, T_READING, T_TASK, T_TOKEN,  # noqa: F401
                     _reading, _states, answer_schema, parse_answer, prompt_sha)

PROMPT_VERSION = "d2-v1"

T_POLICY = (
    "Operating rule of this greenhouse (times are the current time at the gateway):",
    "- Temperature set point Th: 21 C from 00:00 to 07:59, 24 C from 08:00 to 17:59, 17 C from 18:00 to 23:59.",
    "- Vent ON if the air temperature is above Th + 1.5 C, or if the relative humidity is above 88 % and the outside "
    "temperature is above 5 C; but Vent OFF whenever the wind speed is 10 m/s or more. Otherwise Vent OFF.",
    "- Heat ON if the air temperature is below Th, or if the relative humidity is above 90 % and the air temperature is "
    "below Th + 2 C. Otherwise Heat OFF.",
    "- Lamp ON if the current time is before 18:00 and the global radiation is below 250 W/m2. Otherwise Lamp OFF.",
)
T_CLOCK = "Current time at the gateway: {clock}."
T_CASE_TIME = "Time {clock}, {reading}"         # the reading part of a retrieved case (shared line T_CASE)

CONDITIONS = {
    #        policy text, token line, flag source
    "C1": (True, False, None),
    "C3": (True, False, "flag_c005"),
    "C4": (True, False, "permflag"),
    "C5": (True, True, "flag_c005"),
    "C1np": (False, False, None),
    "C3np": (False, False, "flag_c005"),
}


def flag_for(row, condition):
    """The flag value that the prompt shows (None: the condition shows no flag)."""
    src = CONDITIONS[condition][2]
    return None if src is None else int(row[src])


def build_prompt(row, condition, cfg):
    """row: mapping with the work-order columns (permflag = the permuted flag of the sample in use)."""
    if condition not in CONDITIONS:
        raise ValueError(f"condition {condition} is not defined for D2-P (defined: {', '.join(CONDITIONS)})")
    policy, token, _ = CONDITIONS[condition]
    keys, sig = cfg["actuator_keys"], cfg["signals"]
    L = [cfg["role_text"], cfg["actuator_gloss"], T_TASK]
    if policy:
        L += list(T_POLICY)
    L.append("")
    L.append(T_CLOCK.format(clock=row["clock"]))
    L.append(T_READING.format(reading=_reading([row["held_" + c] for c in sig], cfg)))
    if token:
        L.append(T_TOKEN.format(states=_states([row["tok_" + k] for k in keys], cfg)))
    L.append(T_CASES)
    nb = row["neighbours"]
    if isinstance(nb, str):
        import json
        nb = json.loads(nb)
    for i, c in enumerate(nb, 1):
        L.append(T_CASE.format(rank=i, reading=T_CASE_TIME.format(clock=c["clock"], reading=_reading(c["x"], cfg)),
                               states=_states(["ON" if v else "OFF" for v in c["y"]], cfg)))
    fl = flag_for(row, condition)
    if fl is not None:
        L.append(T_FLAG_ON if fl else T_FLAG_OFF)
    L.append("")
    ex = "{" + ", ".join(f'"{k}": "ON|OFF|ABSTAIN"' for k in keys) + "}"
    L.append(T_ANSWER.format(example=ex))
    return "\n".join(L)


# ----------------------------------------------------------------------------- snapshots
SNAP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tests", "snapshots_d2")


def snapshot_rows(wo):
    """Three fixed rows of the D2-P work order (n1500 sample): fresh, held and flagged, held and clear; on both held
    rows the permuted flag differs from the flag, so that the C4 snapshots differ from the C3 snapshots."""
    s = wo[wo["in_n1500"] == 1].sort_values("row_uid")
    rows = {"fresh": s[s["k"] == 0].iloc[0],
            "flagged": s[(s["k"] > 0) & (s["flag_c005"] == 1) & (s["permflag_n1500"] == 0)].iloc[0],
            "clear": s[(s["k"] > 0) & (s["flag_c005"] == 0) & (s["permflag_n1500"] == 1)].iloc[0]}
    return {k: dict(r.to_dict(), permflag=r["permflag_n1500"]) for k, r in rows.items()}


def snapshot_texts(wo, cfg):
    rows = snapshot_rows(wo)
    return {f"agc_{which}_{cond}.txt": build_prompt(rows[which], cond, cfg) for which in rows for cond in CONDITIONS}


def check_snapshots():
    """Names of the stored D2-P snapshot files whose text prompts_d2.py no longer produces (empty: all equal)."""
    if not os.path.isdir(SNAP_DIR):
        return []
    import run_llm
    wo, _, cfg = run_llm.load_cell("agc", "trace")
    bad = []
    for name, txt in snapshot_texts(wo, cfg).items():
        fp = os.path.join(SNAP_DIR, name)
        if not os.path.exists(fp):
            bad.append(name)
            continue
        with open(fp, encoding="utf-8", newline="") as f:
            if f.read().replace("\r\n", "\n") != txt:
                bad.append(name)
    return bad
