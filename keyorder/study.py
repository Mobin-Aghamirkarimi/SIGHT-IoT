"""Fixed design of the field-order test.

The test asks the same requests as the main study, on the same rows, with one change: the three actuator keys are
listed in reverse order (WaterPump, Watering, Fan) in the JSON schema sent as `format` and in the answer line that
ends the prompt.  Everything else (prompt text, options, seed, token cap, model tags) is the frozen request.

This module holds the run table (models, blocks, order), the hard stop, the pinned inputs and the request builders.
It imports the frozen study package (../runner) read-only and changes none of its files.
Standard library only.
"""
import csv
import hashlib
import json
import os
import sys

sys.dont_write_bytecode = True          # never write a cache file into the frozen package

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_GUESS = os.path.abspath(os.path.join(HERE, ".."))

# ----------------------------------------------------------------------------- design constants
DATASET = "greenhouse"
KEYS = ["Fan", "Watering", "WaterPump"]            # frozen order of the study
REVERSED_KEYS = list(reversed(KEYS))               # the one change of this test
ORDERS = {"frozen": KEYS, "reversed": REVERSED_KEYS}
SAMPLE = "n1500"
CONDITIONS = ["C3", "C1"]                          # C3 primary, C1 secondary

# Run order of the models: descending mean (over the two regimes) of the frozen-order C3 raw HAR on these rows
# (llama3.2 63.1 %, llama3.1:8b 8.1 %, gemma2:2b 3.2 %, granite3.1-dense:2b 2.0 %, qwen2.5:3b 1.8 %).
MODELS = ["llama3.2", "llama3.1:8b", "gemma2:2b", "granite3.1-dense:2b", "qwen2.5:3b"]
REGIMES = ["chronic", "burst"]                     # chronic first in every model
# run of the main study that holds the frozen-order answers of each model on these rows
ARCHIVE_RUN = {"llama3.2": "G-1", "gemma2:2b": "G-1", "granite3.1-dense:2b": "G-1", "qwen2.5:3b": "G-1",
               "llama3.1:8b": "G-2"}

# Locked models of the main study (results/models.lock.json); the server must still hold exactly these.
LOCKED_DIGESTS = {
    "llama3.2": "a80c4f17acd55265feec403c7aef86be0c25983ab279d83f3bcd3abbcb5b8b72",
    "gemma2:2b": "8ccf136fdd5298f3ffe2d69862750ea7fb56555fa4d5b18c04e3fa4d82ee09d7",
    "granite3.1-dense:2b": "fba1ad01113e0dea1bd9817fa41852e98ddada7a07a3c1cddffef8d588e1fa1e",
    "qwen2.5:3b": "357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b",
    "llama3.1:8b": "46e0c10c039e019119339687c3c1757cc81b9da49709a3b3924863ba87ca666e",
}
OLLAMA_VERSION = "0.40.16"

# Frozen inputs (SHA-256 of the file with LF line endings), as pinned in the study design.
PINNED = {
    "prompts.py": "a934f744c4276a272d2c81a2f9c0ac16e18bff4d07152e504cdf92f8211ad27e",
    "config.py": "e9663ed63e3a688af3f2dff28084769d5067e8030b163696dadd1cf7d5207b1e",
    "work/workorder_greenhouse_burst.csv": "fcc24e9b2f716ed53a2195e0754cd2261263416c0c05af2bbf3943c8e7d2e8c4",
    "work/workorder_greenhouse_burst.meta.json": "0e10863ab52a29d0b27d38bd71031e311dd13b7ca7bde619c8d4d8f6a774b6dd",
    "work/workorder_greenhouse_chronic.csv": "a7b9102df7db63a4714c237e547abef38999ee74127146a99ad940af1061c680",
    "work/workorder_greenhouse_chronic.meta.json": "871e443aa42a7848009d5c13f1cec8de99544d57c9f701673ac9521cf29679ae",
}

# Rows of the chronic regime that were used in an earlier additional test of the same question (40 readings,
# llama3.2, sample n2400; 22 of them lie in n1500).  They are asked like every other row and are excluded from the
# main analysis.
PILOT_ROWS = {
    "chronic": [797, 1059, 1379, 1442, 2041, 2072, 2676, 2946, 3527, 3860, 4411, 4527, 4592, 4614, 4917, 5249, 5359,
                5500, 5514, 6088, 6366, 6517, 7949, 8219, 8291, 9072, 9962, 10304, 10640, 10706, 11357, 11431, 12658,
                12693, 12943, 13259, 13873, 14594, 14748, 14897],
    "burst": [],
}

# Re-ask control: the frozen request, condition C3, chronic regime, every fifth row of n1500 in row order (300 rows
# per model).  It measures how often the same frozen request gives a different answer in this later run.
CONTROL_EVERY = 5

# Stopping: no call after the hard stop; a block starts only if all of it fits before it.
HARD_STOP_UTC = "2026-11-21T08:00Z"
SAFETY = 1.5
# planning seconds per call before a model has answers in this test: G-0 median of the main study plus the
# per-call cost of the shell driver (process start of curl and of the answer check)
G0_MEDIAN_S = {"llama3.2": 0.132, "gemma2:2b": 0.166, "granite3.1-dense:2b": 0.132, "qwen2.5:3b": 0.116,
               "llama3.1:8b": 0.229}
DRIVER_OVERHEAD_S = 0.08
BLOCK_OVERHEAD_S = 30.0                             # model load and checks at the start of a block
MIN_MEASURED = 20                                   # answers of a model before its measured median is used

# Programs whose running process means that another run is using the server (checked before every call).
BUSY_SCRIPTS = ("run_followup.py", "score_followup.py", "prepare_followup.py", "run_llm.py", "run_all.py", "bench.py",
                "score.py")

# The follow-up runs are paused only after this unit is complete (its status table is read before the start).
FOLLOWUP_GATE_RUN = "F-RPs"
FOLLOWUP_DIR = os.path.expanduser("~/sight_run/followup")
FOLLOWUP_PYTHON = os.path.expanduser("~/sight_run/.venv/bin/python")

# SHA-256 of requests/manifest.json as registered; a build that differs is refused.
REQUEST_MANIFEST_SHA256 = "19a40f191edeb2d94add2b5483ee80d1120b6f5f46160b20d4408d7e4e3f238c"

# Files of the frozen package imported by the scoring (checked by analyze.py before it imports them).
PINNED_SCORER = {
    "score.py": "e1fd1d3ddc108d7e74f55b84ea9f95910d7be9c9fd5bde10f3b7ff7a53502a7c",
    "run_llm.py": "93cda6bbce4a0c810c25b22b637a7daeee4dcd72aa9ad64a1a4add014e9b4dc7",
    "cells_extra.py": "4f6dedb7fedebc3fd2b68c64e7824acc565b2dc02f2b01087b3d39cc2357dc4e",
    "score_extra.py": "d6c68863cb35cbe103c44459a226ebb6e111e24bd2df5b840dda1afda03b7718",
    "backends.py": "2c44fdc3d5e8275426f5597f73f070f55029b6ed7a322581fd23c68ceccd2a3b",
}


def safe(name):
    return name.replace(":", "-").replace("/", "-").replace(".", "_")


def blocks():
    """The run table, in run order.  Block = (model, regime, condition, key order, rows)."""
    out = []

    def add(model, regime, cond, order, rows):
        bid = f"{len(out) + 1:02d}_{safe(model)}_{regime}_{cond}_{order}" + ("_control" if rows == "control" else "")
        out.append(dict(id=bid, model=model, regime=regime, condition=cond, order=order, rows=rows))

    for m in MODELS:                                # 1. primary: C3, reversed order
        for rg in REGIMES:
            add(m, rg, "C3", "reversed", SAMPLE)
    for m in MODELS:                                # 2. re-ask control: C3, frozen order, chronic, 300 rows
        add(m, "chronic", "C3", "frozen", "control")
    for m in MODELS:                                # 3. secondary: C1, reversed order
        for rg in REGIMES:
            add(m, rg, "C1", "reversed", SAMPLE)
    return out


def block_by_id(bid):
    for b in blocks():
        if b["id"] == bid:
            return b
    raise KeyError(bid)


# ----------------------------------------------------------------------------- frozen package
def file_sha_lf(fp):
    with open(fp, "rb") as f:
        return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()


def find_runner(given=None):
    """Folder of the frozen study package: the argument, $KEYORDER_RUNNER, ~/sight_run (server copy) or the
    repository's runner/, in this order."""
    cands = [given, os.environ.get("KEYORDER_RUNNER"), os.path.expanduser("~/sight_run"),
             os.path.join(REPO_GUESS, "runner")]
    for c in cands:
        if c and os.path.isfile(os.path.join(c, "prompts.py")) and os.path.isfile(os.path.join(c, "config.py")):
            return os.path.abspath(c)
    sys.exit("The frozen study package was not found (give --runner DIR).")


def check_pinned(runner):
    bad = []
    for rel, want in PINNED.items():
        fp = os.path.join(runner, rel)
        if not os.path.exists(fp):
            bad.append(f"missing: {fp}")
        elif file_sha_lf(fp) != want:
            bad.append(f"SHA-256 differs from the pinned value: {fp}")
    if bad:
        sys.exit("STOP. The frozen inputs are not as pinned:\n  " + "\n  ".join(bad))


_PKG = {}


def package(runner=None):
    """(prompts, config) of the frozen package, after the pinned-hash check."""
    if not _PKG:
        r = find_runner(runner)
        check_pinned(r)
        if r not in sys.path:
            sys.path.insert(0, r)
        import config as C          # noqa: E402
        import prompts as P         # noqa: E402
        if os.path.dirname(os.path.abspath(P.__file__)) != r or os.path.dirname(os.path.abspath(C.__file__)) != r:
            sys.exit(f"STOP. prompts.py or config.py was imported from another folder than {r}.")
        _PKG.update(runner=r, P=P, C=C)
    return _PKG["P"], _PKG["C"]


def runner_dir():
    package()
    return _PKG["runner"]


# ----------------------------------------------------------------------------- work orders
_CELLS = {}


def cell(regime):
    """Rows of n1500 (row order) and prompt configuration of one regime, read with the csv module."""
    if regime not in REGIMES:
        raise ValueError(regime)
    if regime not in _CELLS:
        P, C = package()
        wp = os.path.join(runner_dir(), "work", f"workorder_{DATASET}_{regime}.csv")
        mp = os.path.join(runner_dir(), "work", f"workorder_{DATASET}_{regime}.meta.json")
        with open(mp, encoding="utf-8") as f:
            meta = json.load(f)
        if file_sha_lf(wp) != meta["workorder_sha256"]:
            sys.exit(f"STOP. {wp} differs from its meta file.")
        cfg = dict(meta["prompt_cfg"], signals=meta["signals"], slot_minutes=meta["slot_minutes"])
        if list(cfg["actuator_keys"]) != KEYS:
            sys.exit("STOP. The actuator keys of the work order are not the expected ones.")
        with open(wp, encoding="utf-8", newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["in_" + SAMPLE] == "1"]
        rows.sort(key=lambda r: int(r["row_uid"]))
        if len(rows) != meta["samples"][SAMPLE]["n"]:
            sys.exit(f"STOP. {regime}: {len(rows)} rows in {SAMPLE}, expected {meta['samples'][SAMPLE]['n']}.")
        for r in rows:
            r["permflag"] = r["permflag_" + SAMPLE]
        _CELLS[regime] = dict(rows=rows, cfg=cfg, meta=meta)
    return _CELLS[regime]


def block_rows(b):
    rows = cell(b["regime"])["rows"]
    return rows[::CONTROL_EVERY] if b["rows"] == "control" else rows


# ----------------------------------------------------------------------------- requests
def answer_line(keys):
    P, _ = package()
    return P.T_ANSWER.format(example="{" + ", ".join(f'"{k}": "ON|OFF|ABSTAIN"' for k in keys) + "}")


def prompt(row, condition, order, cfg):
    """Frozen prompt, or the frozen prompt with its last line (the answer line) listing the keys in reverse."""
    P, _ = package()
    p = P.build_prompt(row, condition, cfg)
    if order == "frozen":
        return p
    if order != "reversed":
        raise ValueError(order)
    old = answer_line(KEYS)
    lines = p.split("\n")
    if lines[-1] != old or p.count(old) != 1:
        raise RuntimeError("the answer line of the frozen prompt is not its last line")
    lines[-1] = answer_line(REVERSED_KEYS)
    return "\n".join(lines)


def schema(order, cfg):
    P, _ = package()
    return P.answer_schema(dict(cfg, actuator_keys=ORDERS[order]))


def request_sha(order, cfg):
    """Fingerprint of everything that shapes the decode besides prompt and seed (the frozen package's formula)."""
    _, C = package()
    return C.request_fingerprint(schema(order, cfg), C.NUM_PREDICT, 0.0)


def body(model, prompt_text, order, cfg):
    """The /api/generate payload, composed exactly as the frozen package composes it."""
    _, C = package()
    opts = dict(C.request_options(0.0, C.NUM_PREDICT), seed=int(C.SEED))
    return {"model": model, "prompt": prompt_text, "stream": False, "format": schema(order, cfg), "options": opts,
            "keep_alive": "30m"}


def prompt_sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse(text, cfg):
    """(valid, states in the frozen key order) with the frozen parser; the parser checks the set of keys, so
    an answer in either order is read the same way."""
    P, _ = package()
    return P.parse_answer(text, cfg)
