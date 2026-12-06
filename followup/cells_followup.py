"""cells_followup.py - the follow-up runs of the study: one data table and the hooks through which the frozen package
runs them.

The follow-up runs use the frozen package of the main study (prompts, request options, answer schema, validation of
stored answers, resume) without changing any of its files.  This module is imported only by the programs of this
folder.  When it is imported it
  - adds the follow-up runs (names starting with "F-") to config.RUNS and appends them to config.PRIORITY;
  - makes config.work_path / config.meta_path find the work orders of the fresh loss realisations in followup/work/.
A process that does not import this module sees the package exactly as it was frozen.

Everything that defines the follow-up runs is in the table below (section "RUN TABLE"): seeds, model tags, model
groups, blocks with their cells, sample, conditions and repeats, the run order, the smoke-test thresholds and the
planning speeds.  Changing a run means changing this table and nothing else.
"""
import contextlib
import datetime
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def _runner_dir():
    """The folder of the frozen package: $SIGHT_RUNNER, else the parent folder (server copy: ~/sight_run/followup),
    else ../runner (repository layout: followup/ next to runner/)."""
    cands = [os.environ.get("SIGHT_RUNNER"), os.path.dirname(HERE), os.path.join(os.path.dirname(HERE), "runner")]
    for d in cands:
        if d and os.path.isfile(os.path.join(d, "run_llm.py")) and os.path.isfile(os.path.join(d, "config.py")):
            return os.path.abspath(d)
    sys.exit("The frozen study package was not found next to this folder (run_llm.py, config.py). "
             "Set SIGHT_RUNNER to its folder.")


RUNNER = _runner_dir()
if RUNNER not in sys.path:
    sys.path.insert(0, RUNNER)

import config as C            # noqa: E402  (frozen package; first import checks the Python version)

WORK_DIR = os.path.join(HERE, "work")                                  # work orders of the fresh realisations
OUT_DIR = os.path.join(os.path.dirname(HERE), "results_followup")      # server: ~/sight_run/results_followup
MAIN_OUT_DIR = C.OUT_DIR                                               # results of the main study (read only)

# =====================================================================================================================
# RUN TABLE (the one place that defines the follow-up runs)
# =====================================================================================================================
# The five model tags of the main study.  They are never pulled again; their digests must stay those of the main lock.
LOCKED_TAGS = list(C.ALL5)

# Fresh loss realisations: the first 20 seeds of the 100 fresh seeds of realisations.py (FIRST_SEED = 20261118), in
# this order, without selection.  Seeds 1-5 run unconditionally, seeds 6-20 under the fit rule.
SEEDS = [20261118 + i for i in range(20)]
TIER1 = SEEDS[:5]
REAL_REGIMES = ("burst", "chronic")

# Model tags with the 12-hex library id and the file size (GB) shown by the Ollama library on 2026-11-18.
TAGS = {
    # locked 4-bit builds of the main study
    "llama3.2": ("a80c4f17acd5", 2.0),
    "gemma2:2b": ("8ccf136fdd52", 1.6),
    "granite3.1-dense:2b": ("fba1ad01113e", 1.6),
    "qwen2.5:3b": ("357c53fb659c", 1.9),
    "llama3.1:8b": ("46e0c10c039e", 4.9),
    # newer model families (4-bit)
    "qwen3:4b-instruct-2507-q4_K_M": ("0edcdef34593", 2.5),
    "gemma4:e2b-it-q4_K_M": ("b37049369adf", 4.6),
    "gemma3:4b-it-q4_K_M": ("68ceab7e468a", 3.4),
    "granite4.1:3b-q4_K_M": ("6fd349357287", 2.1),
    "granite4:3b": ("89962fcc7523", 2.1),
    "ministral-3:3b-instruct-2512-q4_K_M": ("f04aa1c738f6", 3.0),
    "phi4-mini:3.8b-q4_K_M": ("78fad5d182a7", 2.5),
    # larger members of three families of the main study (quantization equal to the small member)
    "qwen2.5:32b-instruct-q4_K_M": ("9f13ba1299af", 20.0),
    "gemma2:27b-instruct-q4_0": ("53261bc9c192", 16.0),
    "qwen2.5:14b-instruct-q4_K_M": ("7cdf5a0187d5", 9.0),
    "gemma2:9b-instruct-q4_0": ("ff02c3702f32", 5.4),
    "qwen2.5:7b-instruct-q4_K_M": ("845dbda0ea48", 4.7),
    "granite3.1-dense:8b-instruct-q4_K_M": ("34d3be74ec54", 5.0),
}

# Newer families: slot -> (primary, fallback or None).  Rule: the newest library release of the family on 2026-11-18,
# 4-bit, file <= 5 GB, that does not reason before answering unless asked.  Llama has no small successor.
SLOTS = {
    "Qwen": ("qwen3:4b-instruct-2507-q4_K_M", None),
    "Gemma": ("gemma4:e2b-it-q4_K_M", "gemma3:4b-it-q4_K_M"),
    "Granite": ("granite4.1:3b-q4_K_M", "granite4:3b"),
    "Mistral": ("ministral-3:3b-instruct-2512-q4_K_M", "phi4-mini:3.8b-q4_K_M"),
}

# Within-family scaling: larger member -> small member of the main study.  No replacement: a member that fails the
# smoke test, or is cut by the disk tier, is not run.
SCALE_SMALL = {
    "qwen2.5:32b-instruct-q4_K_M": "qwen2.5:3b",
    "gemma2:27b-instruct-q4_0": "gemma2:2b",
    "qwen2.5:14b-instruct-q4_K_M": "qwen2.5:3b",
    "gemma2:9b-instruct-q4_0": "gemma2:2b",
    "qwen2.5:7b-instruct-q4_K_M": "qwen2.5:3b",
    "granite3.1-dense:8b-instruct-q4_K_M": "granite3.1-dense:2b",
}
SCALE1 = ["qwen2.5:32b-instruct-q4_K_M", "gemma2:27b-instruct-q4_0", "qwen2.5:14b-instruct-q4_K_M",
          "gemma2:9b-instruct-q4_0", "qwen2.5:7b-instruct-q4_K_M"]            # F-S1, largest first
SCALE2 = ["granite3.1-dense:8b-instruct-q4_K_M"]                              # F-S2

# Model groups with a fixed list of tags (a block names a group).  NEW, SCALE1, SCALE2 and SMOKE are decided by the
# smoke test, the disk tier and the selection (models_of).  A block with a new fixed list adds a group here and its tags
# to TAGS; every tag of a group that is not one of LOCKED_TAGS is pulled.
GROUPS = {"SMALL": list(C.SMALL), "BIG": list(C.BIG)}

# Smoke test (run F-0) and the rule that replaces a primary by its fallback (newer families) or leaves a larger family
# member out (scaling), applied once before the first scored call
SMOKE = dict(max_invalid_share=0.05,          # more than 5% invalid answers
             token_cap=C.NUM_PREDICT)         # done_reason "length" or eval_count >= 48 on any call
SMOKE_MEDIAN_CAP = {"newer": 1.0, "scaling": 3.0}     # median seconds per call above the cap of the tag's block
# (also causes: pull failed, 12-hex id differs from TAGS, not fully on the GPU, a row without a usable answer)
NOT_EVALUABLE_INVALID_SHARE = 0.05            # a scored block above this invalid share is marked "not evaluable"

# Disk tiers, in this order: the first whose new tags + DISK_MARGIN_GB fit in the free space (whole GiB, rounded down,
# smallest of the Ollama model directory and the package folder) is taken, once, before the first pull.
DISK_MARGIN_GB = 15.0
DISK_TIERS = [
    ("all tags", []),
    ("without granite3.1-dense:8b", ["granite3.1-dense:8b-instruct-q4_K_M"]),
    ("also without gemma2:27b", ["granite3.1-dense:8b-instruct-q4_K_M", "gemma2:27b-instruct-q4_0"]),
    ("also without qwen2.5:32b", ["granite3.1-dense:8b-instruct-q4_K_M", "gemma2:27b-instruct-q4_0",
                                  "qwen2.5:32b-instruct-q4_K_M"]),
]

# Planning speeds (seconds per call, median of the first measurement of the main study, 4-bit, chronic prompts)
MEASURED_S = {"llama3.2": 0.132, "gemma2:2b": 0.166, "granite3.1-dense:2b": 0.132, "qwen2.5:3b": 0.116,
              "llama3.1:8b": 0.229}
SAFETY = 1.5                                  # factor on every per-call time (planning and the fit rule)
BLOCK_OVERHEAD_H = 0.01                       # planning only: load, warm-up and checks per (model, cell)
BLOCK_OVERHEAD_BIG_H = 0.03                   # the same for a model file of BIG_GB or more (not in the smoke test)
BIG_GB = 9.0
RATE_PER_GB = 0.166 / 1.6                     # slowest measured small model, seconds per GB of weights

# Hard stop of the follow-up runs (UTC, ISO 8601).  None = not set (the runs are then refused with a real model server).
HARD_STOP_UTC = "2026-11-21T08:00Z"

# Cells
BURST, CHRONIC = ("greenhouse", "burst"), ("greenhouse", "chronic")


def real_cell(regime, seed):
    return ("greenhouse", f"{regime}-r{seed}")


REAL_CELLS = [real_cell(rg, s) for s in SEEDS for rg in REAL_REGIMES]


def _seed_block(seed):
    i = SEEDS.index(seed)
    return dict(run=f"F-R{i + 1:02d}", cells=[real_cell("burst", seed), real_cell("chronic", seed)], sample="n1500",
                models="SMALL", conditions=["C1", "C3"], reps=1, seed=seed,
                fit_rule=seed not in TIER1, note=f"fresh loss realisation, seed {seed}, burst and chronic")


def _big_block(k):
    seed = SEEDS[k - 1]
    return dict(run=f"F-A{k:02d}", cells=[real_cell("burst", seed), real_cell("chronic", seed)], sample="n1500",
                models="BIG", conditions=["C1", "C3"], reps=1, big_seed=seed, after=f"F-R{k:02d}", fit_rule=True,
                note=f"larger model on the fresh realisation of seed {seed}")


def _seeds(a, b):
    return [_seed_block(s) for s in SEEDS[a - 1:b]]


D1_C4 = dict(cells=[BURST, CHRONIC], sample="n1500", conditions=["C1", "C3", "C4"], reps=1)
# Blocks in the run order (a constant: the runs are asked in exactly this order, none is skipped).
# models: a group name resolved by models_of() (SMALL, BIG, NEW, SCALE1, SCALE2, SMOKE).
# fit_rule: the block starts only if all of it fits before HARD_STOP_UTC at SAFETY x the median measured so far.
BLOCKS = (
    [dict(run="F-0", cells=[CHRONIC], sample="bench40", models="SMOKE", conditions=["C0", "C1", "C2r", "C3", "C5"],
          reps=2, smoke=True, note="smoke test of the newer families and the larger family members; selection")]
    + _seeds(1, 5)
    + [dict(run="F-E1a", cells=[BURST], sample="n1500", models="SMALL", conditions=["C2", "C2r"], reps=1,
            note="staleness judged by the model, burst"),
       dict(run="F-E1b", cells=[BURST, CHRONIC], sample="n1500", models="BIG", conditions=["C2", "C2r"], reps=1,
            note="staleness judged by the model, larger model, both regimes"),
       dict(run="F-S1", models="SCALE1", note="larger members of the Qwen 2.5 and Gemma 2 families", **D1_C4),
       dict(run="F-RPs", cells=[CHRONIC], sample="rep500", models="SCALE1", conditions=["C3"], reps=1,
            note="second answer of the larger family members on the repeatability rows")]
    + _seeds(6, 8)
    + [dict(run="F-N1", models="NEW", note="newer model families", **D1_C4),
       dict(run="F-RPn", cells=[CHRONIC], sample="rep500", models="NEW", conditions=["C3"], reps=3,
            note="repeatability of the newer families")]
    + _seeds(9, 10)
    + [dict(run="F-S2", models="SCALE2", fit_rule=True, note="larger member of the Granite 3.1 dense family", **D1_C4)]
    + _seeds(11, 20)
    + [_big_block(k) for k in range(1, 11)]
)
ORDER = [b["run"] for b in BLOCKS]
BLOCK = {b["run"]: b for b in BLOCKS}
SEED_RUNS = [b["run"] for b in BLOCKS if "seed" in b]
BIG_SEED_RUNS = [b["run"] for b in BLOCKS if "big_seed" in b]
# Where the answers of the locked models on the same rows are stored (main study): run per group
MAIN_4BIT_RUN = {"SMALL": "G-1", "BIG": "G-2"}
# =====================================================================================================================


def smoke_candidates():
    """Every tag that may be smoke-tested, in the order of the smoke run: slot primaries, the larger family members,
    then the fallbacks (a fallback is tested only if its primary is replaced)."""
    prim = [p for p, _ in SLOTS.values()]
    fb = [f for _, f in SLOTS.values() if f]
    return prim + SCALE1 + SCALE2 + fb


def smoke_kind(tag):
    return "scaling" if tag in SCALE_SMALL else "newer"


def pull_tags(cut=()):
    """The tags that the follow-up pulls (never one of LOCKED_TAGS); `cut`: tags left out by the disk tier."""
    tags = [t for t in smoke_candidates() if t not in LOCKED_TAGS and t not in cut]
    return tags + [t for g in GROUPS.values() for t in g if t not in LOCKED_TAGS and t not in tags and t not in cut]


def tier_requirement(cut):
    """Free space (GB) a disk tier needs: its new tags + DISK_MARGIN_GB."""
    return sum(TAGS[t][1] for t in pull_tags(cut)) + DISK_MARGIN_GB


def choose_tier(free_gib):
    """(index, name, cut tags, requirement) of the first tier that fits, or None below the last one."""
    for i, (name, cut) in enumerate(DISK_TIERS):
        need = tier_requirement(cut)
        if free_gib >= need - 1e-9:
            return dict(index=i, name=name, cut=list(cut), required_gb=round(need, 1), free_gib=int(free_gib))
    return None


def nominal_size(tag):
    """Nominal size in billions of parameters from the tag (qwen2.5:32b-... -> 32)."""
    import re
    m = re.search(r":(\d+(?:\.\d+)?)b", tag)
    return float(m.group(1)) if m else None


def norm_tag(tag):
    tag = str(tag).strip()
    return tag if ":" in tag else tag + ":latest"


def is_locked_tag(tag):
    """True for one of the five locked tags in any spelling (with or without ':latest')."""
    return norm_tag(tag) in {norm_tag(t) for t in LOCKED_TAGS}


def library_id(digest):
    """The 12-hex id that the Ollama library shows for a local digest."""
    d = str(digest or "")
    return (d.split(":", 1)[1] if d.startswith("sha256:") else d)[:12]


# ----------------------------------------------------------------------------- files of the follow-up
def selection_path(out):
    return os.path.join(out, "selection.json")


def closed_path(out):
    return os.path.join(out, "closed.json")


def lock_path(out):
    return os.path.join(out, "models.lock.json")


def tier_path(out):
    return os.path.join(out, "disk_tier.json")


def read_json(fp, default=None):
    try:
        with open(fp, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def read_selection(out):
    return read_json(selection_path(out))


def models_of(group, out, selection=None):
    """The model tags of a group in this results folder.  NEW, SCALE1, SCALE2 need the recorded selection (empty
    without it)."""
    if group in GROUPS:
        return list(GROUPS[group])
    if group == "SMOKE":
        return smoke_candidates()
    sel = selection if selection is not None else (read_selection(out) or {})
    if group == "NEW":
        return [s["selected"] for s in sel.get("slots", {}).values() if s.get("selected")]
    scaling = sel.get("scaling", {})
    if group in ("SCALE1", "SCALE2"):
        return [t for t in (SCALE1 if group == "SCALE1" else SCALE2) if (scaling.get(t) or {}).get("run")]
    raise KeyError(group)


def block_models(run, out, selection=None):
    return models_of(BLOCK[run]["models"], out, selection)


# ----------------------------------------------------------------------------- hooks into the frozen package
_ORIG = {}


def work_path(dataset, regime):
    if (dataset, regime) in REAL_CELLS:
        return os.path.join(WORK_DIR, f"workorder_{dataset}_{regime}.csv")
    return _ORIG["work_path"](dataset, regime)


def meta_path(dataset, regime):
    if (dataset, regime) in REAL_CELLS:
        return os.path.join(WORK_DIR, f"workorder_{dataset}_{regime}.meta.json")
    return _ORIG["meta_path"](dataset, regime)


def refprev_path(dataset, regime):
    return os.path.join(WORK_DIR, f"refprev_{dataset}_{regime}.csv")


def expected_calls(run, out=None, selection=None, rows=None):
    """rows x conditions x models x repeats of one block (rows from the work orders when they exist)."""
    B = BLOCK[run]
    models = models_of(B["models"], out, selection) if B["models"] != "SMOKE" else smoke_candidates()
    n = 0
    for (ds, rg) in B["cells"]:
        for _ in B["conditions"]:
            n += (rows or {}).get((ds, rg, B["sample"])) or sample_rows_n(ds, rg, B["sample"])
    return n * len(models) * B["reps"]


def sample_rows_n(dataset, regime, sample):
    meta = read_json(C.meta_path(dataset, regime))
    if meta is None:
        return C.SAMPLES[sample][0] if sample in C.SAMPLES else C.SUBSAMPLES[sample]
    return meta["samples"][sample]["n"]


def install(out=None, selection=None):
    """Registers the follow-up runs in the frozen package (in memory only).  Idempotent.  `out`: the results folder
    whose selection decides the models of the groups NEW, SCALE1 and SCALE2."""
    if not _ORIG:
        _ORIG.update(work_path=C.work_path, meta_path=C.meta_path)
        C.work_path, C.meta_path = work_path, meta_path
    for b in BLOCKS:
        models = smoke_candidates() if b.get("smoke") else models_of(b["models"], out or OUT_DIR, selection)
        C.RUNS[b["run"]] = dict(cells=list(b["cells"]), sample=b["sample"], models=models,
                                conditions=list(b["conditions"]), reps=b["reps"], expected_calls=None,
                                note="follow-up: " + b["note"])
        if b["run"] not in C.PRIORITY:
            C.PRIORITY.append(b["run"])


@contextlib.contextmanager
def plugins():
    """Regime plug-ins of the fresh realisations (installed only while their work orders are built): the delivery
    indicator of the two-state channel of realisations.py with the parameters of the regime and the seed of the
    cell.  The true series is that of the published files (datasets.load_greenhouse)."""
    import datasets
    import realisations
    old = dict(datasets.REGIMES)

    def make(regime, seed):
        return lambda series: realisations.simulate_delivery(series.n, *realisations.channel_params(regime), seed)
    for s in SEEDS:
        for rg in REAL_REGIMES:
            datasets.REGIMES[real_cell(rg, s)] = make(rg, s)
    try:
        yield
    finally:
        datasets.REGIMES.clear()
        datasets.REGIMES.update(old)


# ----------------------------------------------------------------------------- pinned files of the follow-up
MANIFEST = "manifest.sha256.json"            # in work/: SHA-256 of every file written by prepare_followup.py
CALLS = "call_counts_followup.json"
# SHA-256 (LF-normalised) of the work files, written when the work orders were built (prepare_followup.py
# --print-pins).  A change needs a new set of checksums before any call of the affected run.
FOLLOWUP_PINNED = {
    "manifest.sha256.json": "edbbfb48571baf14d45ec0c8fc2a03e8eec69f61c4cca76dbf32ec17bb057cad",
}


def file_sha(fp):
    with open(fp, "rb") as f:
        return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()


def check_frozen_followup(require=True):
    """The work files of the follow-up carry the SHA-256 listed in work/manifest.sha256.json, the manifest carries the
    pinned SHA-256, and (where MANIFEST.sha256 exists) every file of this folder carries the SHA-256 listed there.
    Stops with a plain message on a difference or a missing file."""
    bad = []
    mp = os.path.join(WORK_DIR, MANIFEST)
    want = FOLLOWUP_PINNED.get(MANIFEST)
    if not os.path.exists(mp):
        if require:
            bad.append(f"  missing: {mp}")
    else:
        if want and file_sha(mp) != want:
            bad.append(f"  changed: {mp}")
        for name, sha in (read_json(mp) or {}).items():
            fp = os.path.join(WORK_DIR, name)
            if not os.path.exists(fp):
                bad.append(f"  missing: {fp}")
            elif file_sha(fp) != sha:
                bad.append(f"  changed: {fp}")
    rel = os.path.join(HERE, "MANIFEST.sha256")
    if os.path.exists(rel):                      # release copy: every listed file of this folder as listed
        with open(rel, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    sha, name = line.rstrip("\n").split("  ", 1)
                    fp = os.path.join(HERE, name)
                    if not os.path.exists(fp):
                        bad.append(f"  missing: {fp}")
                    else:
                        with open(fp, "rb") as fh:
                            if hashlib.sha256(fh.read()).hexdigest() != sha:
                                bad.append(f"  changed: {fp}")
    if bad:
        sys.exit("STOP. Files of the follow-up runs are not the pinned ones:\n" + "\n".join(bad)
                 + "\nNothing was sent. Copy the folder followup/ again from its published version. Do not edit it.")


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


# ----------------------------------------------------------------------------- planning speeds and hours
def plan_seconds(tag):
    """Planning seconds per call of a tag, before the safety factor: the measured medians of the locked builds; a larger
    member of a family: the median of its small member x the ratio of the file sizes; newer families
    max(slowest small model, RATE_PER_GB x size)."""
    if tag in MEASURED_S:
        return MEASURED_S[tag]
    if tag in SCALE_SMALL:
        base = SCALE_SMALL[tag]
        return MEASURED_S[base] * TAGS[tag][1] / TAGS[base][1]
    return max(max(MEASURED_S[m] for m in C.SMALL), RATE_PER_GB * TAGS[tag][1])


def overhead_h(tag, smoke=False):
    """Planning overhead per (model, cell) block."""
    return BLOCK_OVERHEAD_BIG_H if (not smoke and TAGS.get(tag, (None, 0))[1] >= BIG_GB) else BLOCK_OVERHEAD_H


def default_selection():
    """The selection assumed for planning before the smoke test: every primary and every larger member run."""
    return dict(slots={k: dict(selected=p) for k, (p, _) in SLOTS.items()},
                scaling={t: dict(run=True) for t in SCALE_SMALL},
                smoked=[p for p, _ in SLOTS.values()] + SCALE1 + SCALE2)


def plan_table(out=None, selection=None):
    """Planned calls and hours of every block (planning speeds x SAFETY, plus the overhead per (model, cell)).
    Without a recorded selection every primary and every larger member counts."""
    sel = selection
    if sel is None and out is not None:
        sel = read_selection(out)
    if sel is None:
        sel = default_selection()
    rows = []
    for b in BLOCKS:
        models = list(sel.get("smoked") or smoke_candidates()) if b.get("smoke") else models_of(b["models"], out, sel)
        per_model = 0
        for (ds, rg) in b["cells"]:
            per_model += sample_rows_n(ds, rg, b["sample"]) * len(b["conditions"]) * b["reps"]
        sec = sum(per_model * plan_seconds(m) * SAFETY for m in models)
        h = sec / 3600 + sum(overhead_h(m, b.get("smoke")) for m in models) * len(b["cells"])
        rows.append(dict(run=b["run"], models=models, calls=per_model * len(models), hours=h, note=b["note"]))
    return rows


install()
