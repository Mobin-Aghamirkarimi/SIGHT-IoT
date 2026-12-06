"""prompts.py - exact prompt builders for conditions C0-C5, C2r (and C3R, the G-6 reasoning side check;
C6 is kept for reference but is asked of no model: mode T is evaluated on CPU only).

Pure functions of one work-order row and the prompt configuration stored in the work-order meta file.
The wordings are recorded in PROMPTS.md; tests/snapshots/ freezes them (any change breaks the tests).
Between two conditions only the lines named in CONDITION_TEXT differ; C4 is C3 with another flag value.
"""
import hashlib
import json

PROMPT_VERSION = "v2"
STATES = ["ON", "OFF", "ABSTAIN"]

T_TASK = ("For each actuator answer ON, OFF or ABSTAIN. ABSTAIN sends no command; "
          "use it when the information below is not good enough to act on.")
T_READING = "Reading held at the gateway (last value received from the sensor node): {reading}."
T_CASES = "Five most similar past cases from the knowledge base, most similar first:"
T_CASE = "{rank}. {reading} -> {states}"
# C2 (age text)
T_AGE_FRESH = "Age of this reading: 0 minutes (received in the current reporting interval)."
T_AGE_HELD = ("Age of this reading: {minutes} minutes ({k} reporting intervals of {slot} minutes "
              "since the last delivery).")
# C2r: C2 + this line, placed where the flag line stands
T_AGE_RULE = "If you judge that this reading may no longer describe the present state, answer ABSTAIN for every actuator."
# C3, C4, C5, C6 (flag)
T_FLAG_ON = ("Staleness check by the gateway: FLAGGED. The information may no longer describe the "
             "present state. Answer ABSTAIN for every actuator.")
# The CLEAR line carries no instruction, so that on a clear row
# C3 differs from C1 in the flag line only.
T_FLAG_OFF = "Staleness check by the gateway: CLEAR."
# C5, C6 (token)
T_TOKEN = ("Decision code from the small on-device model of the sensor node (last value received): "
           "{states}.")
T_ANSWER = "Answer with JSON only: {example}"
T_ANSWER_REASON = ("Answer with JSON only: first \"reason\" (one short sentence), then the "
                   "actuators: {example}")


def _num(v):
    v = float(v)
    return str(int(v)) if v == int(v) else f"{v:g}"


def _reading(values, cfg):
    return ", ".join(f"{lab} {_num(v)}{unit}" for (lab, unit), v in zip(cfg["signal_text"], values))


def _states(values, cfg):
    return ", ".join(f"{k} {v}" for k, v in zip(cfg["actuator_keys"], values))


def answer_schema(cfg, reason=False):
    """JSON schema passed to Ollama as `format` (constrained decoding)."""
    props = {}
    if reason:
        props["reason"] = {"type": "string"}
    for k in cfg["actuator_keys"]:
        props[k] = {"type": "string", "enum": STATES}
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def flag_for(row, condition):
    """The flag value that the prompt shows (None: the condition shows no flag)."""
    if condition in ("C3", "C5", "C3R"):
        return int(row["flag_c005"])
    if condition == "C4":
        return int(row["permflag"])
    if condition == "C6":
        return int(row["flag_markov"])
    return None


def build_prompt(row, condition, cfg):
    """row: mapping with the work-order columns (permflag = the permuted flag of the sample in use)."""
    keys = cfg["actuator_keys"]
    sig = cfg["signals"]
    L = [cfg["role_text"], cfg["actuator_gloss"], T_TASK, ""]
    if condition != "C6":
        L.append(T_READING.format(reading=_reading([row["held_" + c] for c in sig], cfg)))
    if condition in ("C2", "C2r"):
        k = int(row["k"])
        L.append(T_AGE_FRESH if k == 0 else
                 T_AGE_HELD.format(minutes=_num(row["age_minutes"]), k=k, slot=_num(cfg["slot_minutes"])))
    if condition in ("C5", "C6"):
        L.append(T_TOKEN.format(states=_states([row["tok_" + k] for k in keys], cfg)))
    if condition in ("C1", "C2", "C2r", "C3", "C4", "C5", "C3R"):
        L.append(T_CASES)
        nb = row["neighbours"]
        nb = json.loads(nb) if isinstance(nb, str) else nb
        for i, c in enumerate(nb, 1):
            L.append(T_CASE.format(rank=i, reading=_reading(c["x"], cfg),
                                   states=_states(["ON" if v else "OFF" for v in c["y"]], cfg)))
    fl = flag_for(row, condition)
    if fl is not None:
        L.append(T_FLAG_ON if fl else T_FLAG_OFF)
    if condition == "C2r":
        L.append(T_AGE_RULE)
    L.append("")
    ex = "{" + ", ".join(f'"{k}": "ON|OFF|ABSTAIN"' for k in keys) + "}"
    if condition == "C3R":
        L.append(T_ANSWER_REASON.format(example='{"reason": "...", ' + ex[1:]))
    else:
        L.append(T_ANSWER.format(example=ex))
    return "\n".join(L)


def prompt_sha(prompt):
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def parse_answer(text, cfg, reason=False):
    """Returns (valid, [state per actuator] or None).  Valid = a JSON object with exactly the required
    keys and one of ON / OFF / ABSTAIN per actuator.  Nothing is repaired or guessed."""
    if not isinstance(text, str):
        return False, None
    try:
        obj = json.loads(text.strip())
    except Exception:
        return False, None
    keys = cfg["actuator_keys"]
    need = set(keys) | ({"reason"} if reason else set())
    if not isinstance(obj, dict) or set(obj) != need:
        return False, None
    vals = [obj[k] for k in keys]
    if any(v not in STATES for v in vals):
        return False, None
    return True, vals
