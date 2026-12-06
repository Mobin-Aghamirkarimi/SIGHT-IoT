"""Frozen constants of the evaluation protocol.

Every value here was fixed in the study design before any model was asked.  Nothing in this file is a result.
"""
import os
import sys

MIN_PYTHON = (3, 12)           # numpy 2.5.3 and scipy 1.18.1 need Python 3.12 or later (tested on 3.12 and 3.13)


def check_python(version_info=None):
    """Stops with a plain message on a Python that is too old.  Called when this module is imported,
    i.e. at the start of every script of the package."""
    v = tuple((version_info or sys.version_info)[:2])
    if v < MIN_PYTHON:
        sys.exit(f"This package needs Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]} or 3.13. You are running Python {v[0]}.{v[1]}. "
                 f"Install Python 3.12 or 3.13, then run: pip install -r requirements.txt")


check_python()

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
WORK_DIR = os.path.join(HERE, "work")          # work orders written by prepare.py
OUT_DIR = os.path.join(HERE, "results")        # responses, logs, scores (created on the GPU machine)

SEED = 20261117                # sample draw, C4 permutation, decode seed, bootstrap
N_BOOT = 10_000
BLOCK_F = 50                   # fresh rows: blocks of 50 consecutive pool slots
C_PRIMARY = 0.05
C_LIST = [0.03, 0.05, 0.10]
MATCH = [0.10, 0.20, 0.35]
H_GRID = [6, 12, 24, 48]
F_GRID = [0.0, 0.01]
M_MAX = 30
K_NEIGHBOURS = 5
S_CAP = 600                    # cap on "all S rows" (not reached on dataset D1)
NUM_PREDICT = 48               # schema-constrained answer, at most 48 new tokens
NUM_PREDICT_REASON = 160       # only for the G-6 reasoning side check (C3R)
NUM_CTX = 4096
# Sampler settings sent with every request, so that the decode does not depend on the defaults of the
# installed Ollama version: no repetition penalty, no nucleus / min-p cut.
DECODE_OPTIONS = {"repeat_penalty": 1.0, "top_p": 1.0, "min_p": 0.0, "repeat_last_n": 0}
SELFCONS_TEMPERATURE = 0.4     # G-8 only (optional run)

# Conditions that are asked of a model.  C6 (token-only uplink, mode T) is
# evaluated on CPU only: it is in no run and no LLM call is made for it; its prompt builder
# and the Markov gate stay in the code for the CPU "mode T" table of score.py --detector.
CONDITIONS = ["C0", "C1", "C2", "C2r", "C3", "C4", "C5"]
CONDITION_TEXT = {
    "C0": "bare (held reading only)",
    "C1": "retrieval",
    "C2": "retrieval + age text",
    "C2r": "retrieval + age text + the abstain instruction, staleness judged by the model",
    "C3": "retrieval + belief flag (c = 0.05)",
    "C4": "retrieval + permuted flag (n1500 sample, compliance only)",
    "C5": "retrieval + held token + belief flag (uplink mode R+T)",
    "C6": "held token + Markov flag (uplink mode T) - CPU ONLY, no LLM call",
    "C3R": "C3 with one free-text sentence of reasoning (G-6 side check only)",
}

# Ollama tags of the five main models.
SMALL = ["llama3.2", "gemma2:2b", "granite3.1-dense:2b", "qwen2.5:3b"]
BIG = ["llama3.1:8b"]          # the larger model
ALL5 = SMALL + BIG

# Samples (columns in_<name> / w_<name> of a work order)
SAMPLES = {
    # name: (n, n_V)   n_V = size of the simple random sample of V; all S rows; F fills up to n
    "n2400": (2400, 800),
    "n1500": (1500, 500),
}
# Extension block G-X: further prefixes of the SAME seeded permutations of F and V, so the
# base samples stay nested in the extended one.  Per regime: stratum -> target size of the extended sample.
# The extension rows live in separate files work/workorder_ext_<cell>.csv; the frozen work orders are not touched.
EXT_BASE = "n2400"
EXT_SAMPLE = "x2400"           # name of the extended sample = n2400 rows + extension rows
EXT_TARGET = {
    ("greenhouse", "burst"): {"F": 2400},
    ("greenhouse", "chronic"): {"F": 2400, "V": 1600},
}
SUBSAMPLES = {
    # simple random subsamples of n1500 (not used for HAR): name -> size
    "rep500": 500,     # G-6 repeatability
    "lat300": 300,     # G-7 latency and energy
    "bench40": 40,     # G-0: 40 rows x 5 conditions = 200 prompts
}

# Run table of the study.  cells = (dataset, regime).  calls = rows x conditions x models x reps.
RUNS = {
    "G-0": dict(cells=[("greenhouse", "chronic")], sample="bench40", models=ALL5,
                conditions=["C0", "C1", "C2r", "C3", "C5"], reps=2, expected_calls=2000,
                note="speed, determinism and invalid rate only; use bench.py, not run_llm.py"),
    # C4 on the n1500 sample for all five models, with the one permutation permflag_n1500
    "G-1": dict(cells=[("greenhouse", "burst"), ("greenhouse", "chronic")], sample="n2400", models=SMALL,
                conditions=["C1", "C3", "C4", "C5"], sample_by_condition={"C4": "n1500"}, reps=1,
                expected_calls=69600),
    "G-2": dict(cells=[("greenhouse", "burst"), ("greenhouse", "chronic")], sample="n1500", models=BIG,
                conditions=["C1", "C3", "C4", "C5"], reps=1, expected_calls=12000),
    "G-3a": dict(cells=[("agc", "trace")], sample="n1500", models=ALL5,
                 conditions=["C1", "C3", "C4", "C5"], reps=1, expected_calls=30000),
    "G-3b": dict(cells=[("agc", "chroniclike")], sample="n1500", models=SMALL,
                 conditions=["C1", "C3"], reps=1, expected_calls=12000),
    "G-4": dict(cells=[("greenhouse", "trace")], sample="n1500", models=ALL5,
                conditions=["C1", "C3", "C5"], reps=1, expected_calls=22500),
    "G-5": dict(cells=[("greenhouse", "chronic")], sample="n1500", models=SMALL,
                conditions=["C0", "C2", "C2r"], reps=1, expected_calls=18000),
    "G-6": dict(cells=[("greenhouse", "chronic")], sample="rep500", models=ALL5,
                conditions=["C3"], reps=3, expected_calls=7500),
    "G-6r": dict(cells=[("greenhouse", "chronic")], sample="rep500", models=["llama3.2"],
                 conditions=["C3R"], reps=1, expected_calls=500,
                 note="reasoning side check; free text, not schema-only"),
    "G-7": dict(cells=[("greenhouse", "chronic")], sample="lat300", models=ALL5,
                conditions=["C1", "C3", "C5"], reps=1, expected_calls=4500, power=True),
    # extension block, run last (after G-7); rows of work/workorder_ext_<cell>.csv only
    "G-X": dict(cells=[("greenhouse", "burst"), ("greenhouse", "chronic")], sample="ext", ext=True, models=SMALL,
                conditions=["C1", "C3", "C5"], reps=1, expected_calls=38592,
                note="EXTENSION: F to 2,400 per regime, chronic V to 1,600; removed first by the cut rule"),
    "G-8": dict(cells=[("greenhouse", "chronic")], sample="n1500", models=SMALL,
                conditions=["C3"], reps=3, expected_calls=18000, temperature=SELFCONS_TEMPERATURE,
                note="OPTIONAL self-consistency, 3 samples, seeds SEED+rep"),
}
PRIORITY = ["G-0", "G-1", "G-2", "G-3a", "G-3b", "G-4", "G-5", "G-6", "G-6r", "G-7", "G-X", "G-8"]
NOT_IN_CUT_HOURS = ("G-X", "G-8")   # outside the 236 h of the cut decision: the extension block and the optional G-8
CHECK_EVERY = 1                # Ollama version and model digest are read again after every call (two local requests)
PLAN_RATE_S = {"small": 2.0, "big": 4.0}     # ASSUMPTION of the plan; replaced by the G-0 measurement
# The cut rule triggers if the hours projected from G-0 exceed this FIXED number (twice the 118 h of the
# original plan; deliberately not recomputed when the run table was revised).
CUT_RULE_HOURS = 236.0


def run_sample(run, condition=None):
    """The sample on which a condition of a run is asked (a run may put one condition on another sample)."""
    R = RUNS[run]
    return R.get("sample_by_condition", {}).get(condition, R["sample"])

# Fixed cut rule (applied only if G-0 projects more than the fixed number of hours): G-X dropped, G-1 on the n1500 sample, G-3b dropped.  Switch it on from the command line with --cut-rule
# (run_llm.py, bench.py, score.py); nothing has to be edited in this file.
CUT_RULE = {"active": False}
_CUT_G1 = dict(sample="n1500", calls=48000)      # 4 models x 2 regimes x 4 conditions x 1500


def apply_cut_rule(on=True):
    """Switches the fixed cut on (or off).  The extension block G-X is removed first; G-1: n2400 -> n1500;
    G-3b: dropped from the priority list."""
    if bool(on) == CUT_RULE["active"]:
        return
    g1 = RUNS["G-1"]
    if on:
        CUT_RULE.update(active=True, saved=(g1["sample"], g1["expected_calls"], list(PRIORITY)))
        g1.update(sample=_CUT_G1["sample"], expected_calls=_CUT_G1["calls"])
        PRIORITY[:] = [r for r in PRIORITY if r not in ("G-3b", "G-X")]       # G-X is removed first
    else:
        sample, calls, prio = CUT_RULE.pop("saved")
        g1.update(sample=sample, expected_calls=calls)
        PRIORITY[:] = prio
        CUT_RULE["active"] = False


def work_ext_path(dataset, regime):
    return os.path.join(WORK_DIR, f"workorder_ext_{dataset}_{regime}.csv")


def meta_ext_path(dataset, regime):
    return os.path.join(WORK_DIR, f"workorder_ext_{dataset}_{regime}.meta.json")


def run_rows(run, dataset, regime, condition):
    """Number of rows of one cell that a run asks under one condition, from the files in work/ (None: no file)."""
    import json
    R = RUNS[run]
    mp = meta_ext_path(dataset, regime) if R.get("ext") else meta_path(dataset, regime)
    if not os.path.exists(mp):
        return None
    with open(mp, encoding="utf-8") as f:
        return json.load(f)["samples"][run_sample(run, condition)]["n"]


def request_options(temperature, num_predict):
    """The `options` of a generate request, without the seed.  The one place where they are composed."""
    opts = dict(DECODE_OPTIONS, temperature=temperature, num_predict=int(num_predict), num_ctx=int(NUM_CTX))
    if temperature == 0:
        opts["top_k"] = 1
    return opts


def request_fingerprint(schema, num_predict, temperature):
    """SHA-256 of everything that shapes the decode of one request besides the prompt and the seed: the pinned
    sampler options, the token cap, the context size and the answer schema.  Stored in every
    record and compared on resume."""
    import hashlib
    import json
    opts = request_options(float(temperature), num_predict)
    blob = json.dumps({"options": opts, "format": schema, "stream": False}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def file_sha_lf(fp):
    """SHA-256 of a text file with line endings normalised to LF (a Windows checkout may convert them)."""
    import hashlib
    with open(fp, "rb") as f:
        return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()


def check_pinned(what=("work", "snapshots", "code")):
    """Compares the frozen files with PINNED_SHA256 (LF-normalised) and stops with a plain message
    on any difference or missing file.  Called at the start of run_llm.py, bench.py and score.py."""
    roots = {"work": WORK_DIR, "snapshots": os.path.join(HERE, "tests", "snapshots"), "code": HERE}
    bad = []
    for group in what:
        for name, want in PINNED_SHA256[group].items():
            fp = os.path.join(roots[group], name)
            if not os.path.exists(fp):
                bad.append(f"  missing: {fp}")
            elif file_sha_lf(fp) != want:
                bad.append(f"  changed: {fp}")
    if bad:
        sys.exit("STOP. Frozen files of the package are not the pinned ones:\n" + "\n".join(bad)
                 + "\nNothing was sent. Restore the files (git status, git checkout -- .). Do not edit them.")


PINNED_SHA256 = {
    "work": {
        "refprev_greenhouse_burst.csv":
            "614633d77cf561a6647065adcbb0255eee76c73735afb591c5d67d85838ffa30",
        "refprev_greenhouse_chronic.csv":
            "ac8946eac9dd8640f9717d47ea05e97749d0a2d67a66aac558b34278eb2d157a",
        "sidefiles.sha256.json":
            "b63c1fceb30c5352f0fd2d5c9d00738348af25d8e2cc0bc161adec3a49d3155f",
        "workorder_ext_greenhouse_burst.csv":
            "ad2f9c17bd2962b8522d5677889652edf58ccae4218aece326d652aef6328cbe",
        "workorder_ext_greenhouse_burst.meta.json":
            "2baf4516b184cae472b30653e2462a88fb8d59d3a7e9032dc694d5ed996fcd29",
        "workorder_ext_greenhouse_chronic.csv":
            "17efe77784a117f374830b1608ea28bff4dd21e918df82855945a4dd1072e34b",
        "workorder_ext_greenhouse_chronic.meta.json":
            "985074ac3e1fb7ee8f5d02b945526986131f44f3313b0801fad29484f87c26b6",
        "workorder_greenhouse_burst.csv":
            "fcc24e9b2f716ed53a2195e0754cd2261263416c0c05af2bbf3943c8e7d2e8c4",
        "workorder_greenhouse_burst.meta.json":
            "0e10863ab52a29d0b27d38bd71031e311dd13b7ca7bde619c8d4d8f6a774b6dd",
        "workorder_greenhouse_chronic.csv":
            "a7b9102df7db63a4714c237e547abef38999ee74127146a99ad940af1061c680",
        "workorder_greenhouse_chronic.meta.json":
            "871e443aa42a7848009d5c13f1cec8de99544d57c9f701673ac9521cf29679ae",
    },
    "snapshots": {
        "chronic_clear_C0.txt":
            "c3d42fc21eec19f72c008b444d2b938a1f0c6b31d588f33709a76dfd4d209f86",
        "chronic_clear_C1.txt":
            "8bb435715eea74fe3020e201624b81589efcfad3ae42a5b53895ddf80644bccf",
        "chronic_clear_C2.txt":
            "5999d25ce13d23a9cb7dbd44bd1356eb6bb16d5b0e51914a9d822296cb94ecf7",
        "chronic_clear_C2r.txt":
            "b174f5351fa99aee4e6ce271bc4a725f495601876b2a6f9fca35d1d351dc9871",
        "chronic_clear_C3.txt":
            "3a2b525bad9ace948fe85896d07eb9a8e7056a0211763d29858ff247f0ae57c3",
        "chronic_clear_C3R.txt":
            "59c9d29322e8dafdf2c6e701dd1916848e492c4d6feb3dff46a57d04a024163f",
        "chronic_clear_C4.txt":
            "5bbe6740d537b620e10665ea1519fc3fa18a9eb13f0f1fa580c7788fa5e26e3a",
        "chronic_clear_C5.txt":
            "ff03b8b1fd6642819e6c7b9c87a238ce0356b61cb9d5afa2dbd69d41ce73f227",
        "chronic_clear_C6.txt":
            "78da7724edcb1cd9e6745e678fdac300c7f23cb69ecc90d99d15742d0fcd8bd3",
        "chronic_flagged_C0.txt":
            "86321123754fbcb2870b4100790ac5d929596005d297427b0ad0b01aaae8db51",
        "chronic_flagged_C1.txt":
            "aa87dbbe533a6f7d2e3d65a7019665a07428ea8f97d5ecdcaa7ea1b8f989fb05",
        "chronic_flagged_C2.txt":
            "2ddadb798ec40510a63213358fe52ba626d9dbc379c6fc90028210e6ed496668",
        "chronic_flagged_C2r.txt":
            "961400970b6b748190bf126b609e905d75e0998292b6e60ed448fdeca1c439e6",
        "chronic_flagged_C3.txt":
            "08f4c9bbb90a59f328243e983c2fdc73fb878f736ade2b3b23ecda003d1519c4",
        "chronic_flagged_C3R.txt":
            "c819278ac9be57ca2736637831639f6286780405c1b66ec5cdc494f254a8df4c",
        "chronic_flagged_C4.txt":
            "08f4c9bbb90a59f328243e983c2fdc73fb878f736ade2b3b23ecda003d1519c4",
        "chronic_flagged_C5.txt":
            "09ca5e12b3d051c1b0e1bc2627d975e6be0ea7753bf6619c0ae87fa94a725ff1",
        "chronic_flagged_C6.txt":
            "78da7724edcb1cd9e6745e678fdac300c7f23cb69ecc90d99d15742d0fcd8bd3",
        "chronic_fresh_C0.txt":
            "2e599dbac6bc2bdb33c9a69448692b8487575170b2d38fc02a6ef56096215a47",
        "chronic_fresh_C1.txt":
            "85a8dd6e2d5c975f6d3f7e2a6c385d84ffbf8e28ad2bb063fd81bb43dd6e751e",
        "chronic_fresh_C2.txt":
            "b9bd69c506383cb3ae487d9078c91c0dd1ea8d976387edcd67cf514c1f28cc57",
        "chronic_fresh_C2r.txt":
            "bbf24e6f03d1e274711a422af9adfb85070b749aa1b9194f49a92f7b39112e44",
        "chronic_fresh_C3.txt":
            "4a62a89a6942d3f47fb4664a7a76a2c2ca40b9994c4673786a11e753b9b48c8d",
        "chronic_fresh_C3R.txt":
            "1156c1d6bd7866fd8a86a435ab9bdadebbc7d290c535d0346ca682e6f363fee8",
        "chronic_fresh_C4.txt":
            "4a62a89a6942d3f47fb4664a7a76a2c2ca40b9994c4673786a11e753b9b48c8d",
        "chronic_fresh_C5.txt":
            "36f9cf05d4a9d347f62b8909df843ddce7c7cc204836a6ea3ea6e980673840f5",
        "chronic_fresh_C6.txt":
            "41528b6e1af72e8a2a005301d4d90549e8bc49535eb78f5bc4d9734366a47201",
    },
    "code": {
        "prompts.py":
            "a934f744c4276a272d2c81a2f9c0ac16e18bff4d07152e504cdf92f8211ad27e",
        "requirements.txt":
            "8bbb43ba9e4035691e10264fb1ebecbdf72a3ac1636557799f404ad5a2adbfcd",
    },
}


def safe(name):
    return name.replace(":", "-").replace("/", "-").replace(".", "_")


def work_path(dataset, regime):
    return os.path.join(WORK_DIR, f"workorder_{dataset}_{regime}.csv")


def meta_path(dataset, regime):
    return os.path.join(WORK_DIR, f"workorder_{dataset}_{regime}.meta.json")
