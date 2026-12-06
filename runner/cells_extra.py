"""cells_extra.py - the two added cells, and the small hooks through which the run, status and
scoring programs see them.

  D1-T3  dataset D1 (greenhouse) under the delivery sequence of one real LoRaWAN link (run G-4);
  D2-P   AGC 2019 sensor series with actuator states given by a declared rule, under the same link (runs G-3a, G-3b).

Both cells use the knowledge base of slots [0, 22,752) and the evaluation pool [22,752, 37,580): the link covers
37,580 slots and is used as it is (no circular extension), so the series of both cells end at slot 37,579.

The frozen files of the main study (config.py, prompts.py, the D1 work orders, the prompt snapshots) are not touched.
The new cells have their own work orders in work/, their own pinned hashes (EXTRA_PINNED below), their own side files
(work/sidefiles_extra.sha256.json, work/call_counts_extra.json) and, for D2-P, their own prompt builder (prompts_d2.py).

Switch.  The new runs are run and scored only in a results folder in which they were switched on
(`run_all.py --extra-cells`, remembered in <results>/extra_cells.json, like the cut rule).  Without the switch every
program behaves exactly as before the cells were added.  With a real model server, G-3a and G-3b are refused as long
as the pinned prompt files of D2-P are not marked frozen (work/d2p_frozen.json, see freeze_d2p); the mock backend can
always run them (software test).  Where the cells are switched on, run_all.py asks G-4 before G-3a and G-3b
(EXTRA_ORDER) and, with a real model server, starts G-3a and G-3b only once G-4 is complete.
"""
import contextlib
import datetime
import hashlib
import json
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

import config as C
import datasets

KB_SLOTS = 22_752              # knowledge base = slots [0, 22,752) in every cell
T3_SLOTS = 37_580              # length of the real link; pool = [22,752, 37,580)
PLUGIN_DIR = os.path.join(C.HERE, "plugins_data")
T3_FILE = os.path.join(PLUGIN_DIR, "loed_link_T3_delivery.csv")
AGC_FILE = os.path.join(PLUGIN_DIR, "agc2019_reference_sensors.csv")
T3_RULE = ("one real LoRaWAN link (LoED, gateway 0000024b0b031c97, device 14000006, SF12): among the uplinks with a "
           "300 s reporting period whose frame-counter segment covers 37,500 to 37,919 slots, the one whose loss rate is "
           "closest to that of the simulated chronic regime; 37,580 slots, loss 59.01%; used as it is, no circular "
           "extension; selected by this rule, not representative of LoRaWAN links in general")

EXTRA_CELLS = [("greenhouse", "trace"), ("agc", "trace")]
EXTRA_RUNS = ["G-3a", "G-3b", "G-4"]
D2_RUNS = ["G-3a", "G-3b"]
TRACE_CELLS = [("greenhouse", "trace")]      # CPU tables computed only with score.py --with-trace

# ----------------------------------------------------------------------------- run table (additive)
# The definitions of these runs in config.py, kept before the table below changes them: where the new cells are
# switched off, the projection of G-0 still counts them as config.py plans them (planned_run), as before.
CONFIG_RUNS = {r: dict(C.RUNS[r], cells=list(C.RUNS[r]["cells"]), models=list(C.RUNS[r]["models"]),
                       conditions=list(C.RUNS[r]["conditions"])) for r in EXTRA_RUNS}
# G-3b: D2-P under the real link, four small models, C1 WITHOUT the policy text.  Its condition carries its own name,
# because its prompt differs from C1 of G-3a (same rows, same cell).  C3np, C4 and C5 of D2-P have pinned prompt texts
# that no run asks (reduced run table, fixed before any D2-P call).
NO_POLICY = {"C1np": "C1", "C3np": "C3"}
C.RUNS["G-3b"].update(cells=[("agc", "trace")], conditions=["C1np"], expected_calls=6000)
C.RUNS["G-3a"].update(models=list(C.SMALL), conditions=["C1", "C3"], expected_calls=12000,
                      note="D2-P under the real link; prompts with the policy text; four small models, C1 and C3")
C.RUNS["G-4"].update(note="D1 under the real link (T3)")
for _c, _base in NO_POLICY.items():
    if _c not in C.CONDITIONS:
        C.CONDITIONS.append(_c)
    C.CONDITION_TEXT[_c] = C.CONDITION_TEXT[_base] + " - D2-P without the policy text (G-3b)"
FLAG_CONDITIONS = ("C3", "C4", "C5", "C3np")          # conditions whose prompt shows a flag line
BENCH_PROXY = {"C1np": "C1", "C3np": "C3"}            # timing proxies for the projection of G-0

# Order of the runs where the new cells are switched on: G-4 (frozen D1 prompts under the real link) comes before the
# runs of D2-P, which are asked only once G-4 has all its answers (real model server).
EXTRA_ORDER = ["G-0", "G-1", "G-2", "G-4", "G-3a", "G-3b", "G-5", "G-6", "G-6r", "G-7", "G-X", "G-8"]


def run_order(runs, out):
    """The runs of `runs` in the order in which they are asked: the order of config.PRIORITY where the new cells are
    switched off (unchanged), EXTRA_ORDER where they are switched on."""
    if not enabled(out):
        return list(runs)
    return [r for r in EXTRA_ORDER if r in runs] + [r for r in runs if r not in EXTRA_ORDER]


def planned_run(run, out):
    """The definition of a run used for the projection of G-0: config.py's where the new cells are switched off."""
    if run in CONFIG_RUNS and not enabled(out):
        return CONFIG_RUNS[run]
    return C.RUNS[run]


def waits_for_g4(run, backend, g4_answers, g4_planned):
    """None if a run of D2-P may start now, else the reason: with a real model server, G-3a and G-3b start only after
    G-4 has all its planned answers."""
    if run not in D2_RUNS or backend == "mock":
        return None
    if g4_planned and g4_answers >= g4_planned:
        return None
    return (f"{run} starts only after G-4 is complete ({g4_answers} of {g4_planned or 'its'} answers stored). "
            f"Run the study again after G-4 has finished.")


# ----------------------------------------------------------------------------- data plug-ins (installed only inside plugins())
@dataclass
class FixedKBSeries(datasets.Series):
    """A Series whose knowledge base is a fixed number of slots (not a share of the length)."""
    kb_slots: int = KB_SLOTS

    @property
    def kb_n(self):
        return self.kb_slots


def file_sha(fp):
    with open(fp, "rb") as f:
        return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()


def t3_delivery(series=None):
    """Delivery indicator of the real link (37,580 slots)."""
    if not os.path.exists(T3_FILE):
        raise FileNotFoundError(f"{T3_FILE} not found (python make_plugin_data.py loed <LoED folder>)")
    v = pd.read_csv(T3_FILE)["delivered"].to_numpy()
    d = v.astype(bool)
    if len(d) != T3_SLOTS or not np.isin(v, [0, 1]).all():
        raise ValueError(f"{T3_FILE}: expected {T3_SLOTS} rows of 0/1")
    if series is not None and len(d) != series.n:
        raise ValueError(f"{T3_FILE}: {len(d)} slots, series has {series.n}")
    return d


def load_greenhouse_t3(original):
    """D1 cut to the length of the link: the same true series as the burst and chronic files, slots [0, 37,580)."""
    s = original("chronic")
    df = s.df.iloc[:T3_SLOTS].reset_index(drop=True)
    return FixedKBSeries(name=s.name, df=df, signals=s.signals, actuators=s.actuators, signal_text=s.signal_text,
                         actuator_keys=s.actuator_keys, role_text=s.role_text, actuator_gloss=s.actuator_gloss,
                         slot_minutes=s.slot_minutes, tree_depth=s.tree_depth, n_v=s.n_v)


D2_SIGNALS = ["Tair", "Rhair", "CO2air", "Iglob", "Tout", "Windsp"]
D2_ACT = ["Vent_lee", "Heat_rail", "Lamp_hps"]


def load_agc_policy(regime="trace"):
    """D2-P: AGC 2019, compartment Reference, six sensors; actuator states from the declared rule (estimator_d2.rule)
    applied to the true reading at the hour of the slot.  Under the real link the series ends at slot 37,579."""
    import estimator_d2 as ED
    if not os.path.exists(AGC_FILE):
        raise FileNotFoundError(f"{AGC_FILE} not found (python make_plugin_data.py agc <AGC folder>)")
    df = pd.read_csv(AGC_FILE)
    if regime == "trace":
        df = df.iloc[:T3_SLOTS].reset_index(drop=True)
    y = ED.rule(df[D2_SIGNALS].to_numpy(float), df["hour"].to_numpy())
    for a, col in enumerate(D2_ACT):
        df[col] = np.where(y[:, a] == 1, "ON", "OFF")
    df["clock"] = df["hour"].map("{:02d}".format) + ":" + df["minute"].map("{:02d}".format)
    return FixedKBSeries(
        name="agc", df=df, signals=D2_SIGNALS, actuators=D2_ACT,
        signal_text=[("Air temperature", " C"), ("Relative humidity", " %"), ("CO2", " ppm"),
                     ("Global radiation", " W/m2"), ("Outside temperature", " C"), ("Wind speed", " m/s")],
        actuator_keys=["Vent", "Heat", "Lamp"],
        role_text="You control the actuators of a greenhouse compartment.",
        actuator_gloss="Actuators: Vent (ventilation windows), Heat (heating pipe circuit), Lamp (supplementary lighting).",
        slot_minutes=5.0, tree_depth="select")


@contextlib.contextmanager
def plugins():
    """Installs the plug-ins of the new cells in datasets.DATASETS / datasets.REGIMES for the duration of the block, so
    that prepare.build and estimator code run on them through their ordinary code path; restored afterwards."""
    old_ds, old_rg = dict(datasets.DATASETS), dict(datasets.REGIMES)
    gh = old_ds["greenhouse"]
    datasets.DATASETS["greenhouse"] = lambda regime="chronic": load_greenhouse_t3(gh) if regime == "trace" else gh(regime)
    datasets.DATASETS["agc"] = load_agc_policy
    datasets.REGIMES[("greenhouse", "trace")] = t3_delivery
    datasets.REGIMES[("agc", "trace")] = t3_delivery
    try:
        yield
    finally:
        datasets.DATASETS.clear()
        datasets.DATASETS.update(old_ds)
        datasets.REGIMES.clear()
        datasets.REGIMES.update(old_rg)


# ----------------------------------------------------------------------------- switch per results folder
def switch_path(out):
    return os.path.join(out, "extra_cells.json")


def enabled(out):
    return bool(out) and os.path.exists(switch_path(out))


def enable(out):
    """Records once that the new runs are run and scored in this results folder.  Returns (record, newly written)."""
    fp = switch_path(out)
    if os.path.exists(fp):
        with open(fp, encoding="utf-8") as f:
            return json.load(f), False
    os.makedirs(out, exist_ok=True)
    d = dict(enabled=True, since=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
             runs=EXTRA_RUNS, cells=[f"{a}/{b}" for a, b in EXTRA_CELLS])
    with open(fp, "x", encoding="utf-8", newline="\n") as f:
        json.dump(d, f, indent=1)
    return d, True


def is_extra_cell(dataset, regime):
    return (dataset, regime) in EXTRA_CELLS


def visible(out, dataset, regime):
    """A work order of a new cell counts as present only in a results folder where the new runs are switched on."""
    return not is_extra_cell(dataset, regime) or enabled(out)


def refusal(run, out, backend):
    """None if the run may be asked now, else the reason (a plain sentence)."""
    if run not in EXTRA_RUNS:
        return None
    if not enabled(out):
        return (f"{run} belongs to the added cells. They are switched off for this results folder; "
                f"switch them on with: python run_all.py --extra-cells")
    if run in D2_RUNS and backend != "mock" and not d2p_frozen():
        return (f"{run} uses the prompts of D2-P, whose pinned hashes are not marked frozen yet (work/{D2P_FREEZE} is "
                f"missing or names other files). Verify the prompt files before making a D2-P call: "
                f"python prepare_extra.py --freeze-d2p")
    return None


# ----------------------------------------------------------------------------- prompts
def prompt_module(cfg):
    """The prompt builder of a work order (prompts.py for D1 cells, prompts_d2.py for D2-P)."""
    if (cfg or {}).get("prompt_module") == "prompts_d2":
        import prompts_d2
        return prompts_d2
    import prompts
    return prompts


# ----------------------------------------------------------------------------- pinned files of the new cells
EXTRA_SIDEFILES = "sidefiles_extra.sha256.json"
EXTRA_CALLS = "call_counts_extra.json"
# SHA-256 (LF-normalised) of the inputs of the new cells.  Written when the work orders were built; a later change
# requires new checksums before any call of the affected run.
EXTRA_PINNED = {
    "work": {
        "workorder_greenhouse_trace.csv":
            "0b4cfcf2d76483c371f24de1a382f0c11ffaa096489cb9c5cf415d290cb41e43",
        "workorder_greenhouse_trace.meta.json":
            "767aa7013e5dfb87f4cf4932b82da9c0d2e8336fae1241b3905757e3fc245bf5",
        "workorder_agc_trace.csv":
            "3d35e4c20385d2c600c4ba09bbda1ff7a2fbbad58378d6efbe951ab44499b513",
        "workorder_agc_trace.meta.json":
            "0158c02f82b8c1ad5f4573930c57856048906967ed7be0d3bf40f32b06b20ad1",
        "refprev_greenhouse_trace.csv":
            "78ac76b503258e5cbaa25844d3f618f2bda90baef2fd386be2d8bc94309b4ee4",
        "refprev_agc_trace.csv":
            "3a3d2d8e3e7452995c6bcea0ac583a58a3a02974ae6c986313148f3b49fe2e31",
        "sidefiles_extra.sha256.json":
            "a93c793eee2767c95cbc579736046e0d3afcae1549dac446b1814d947978211d",
        "call_counts_extra.json":
            "81d5c966be0745b4f719050e3c7cefb697e878642ae80bdee09cdeb6e82d02a3",
    },
    "plugins_data": {
        "agc2019_reference_sensors.csv":
            "69d74a01fca10c043093e8ff4afcf4b6d2dcbf920fb131ca37d38551d9423910",
        "loed_link_T3_delivery.csv":
            "3848c7ce820c0ebfcd4b0996a7f5d53d51190752a6ad7dd908787dcf7747b728",
    },
    "snapshots_d2": {
        "agc_clear_C1.txt":
            "4d1dcbe9f9831864409eb29065da2b442915deff09c3ee8cb9f873e98dbbd873",
        "agc_clear_C1np.txt":
            "bc0eaf298783fa37072bbbf048e0dcaa0548547b1f9871c4211174ca42e71b5e",
        "agc_clear_C3.txt":
            "45f1897465e61904f3d78366b19fca793e9733745f3ccc64ab45a239f32827b6",
        "agc_clear_C3np.txt":
            "5164743212d881219b9f63a32a9ee12fb972f5821384b9c4f8587218ee6abb1c",
        "agc_clear_C4.txt":
            "e08b5b916b3ebe9bb1b9c43ee075e2d18793de6aa221b0febf500df752e436d1",
        "agc_clear_C5.txt":
            "745dd356f51e97b146a2a5574facf89cab7aa2e3456c10e9035e97da2e1a8638",
        "agc_flagged_C1.txt":
            "7067a2b8d9521d41d603be83b58308258bfbc2ec323815602909415012df2710",
        "agc_flagged_C1np.txt":
            "14cd4e79624741e90641c8c5d17ff445febf99a1997e4405ea1f3d70a7add60d",
        "agc_flagged_C3.txt":
            "f69f3f16ee2b87c9af1e08dd9ebc2dc4ebfe39f88afa592dca76f4313f692dab",
        "agc_flagged_C3np.txt":
            "edbd9084a4a55ccd770419e06a78baba4c539469c22f3dc3b72b9ad7b08e8631",
        "agc_flagged_C4.txt":
            "093fb760101b49fa989d3d970cdf4ea8bc85d55ff276b1199edd359c9c4ff2bf",
        "agc_flagged_C5.txt":
            "e7c52f99a36c65f31cf7cddef5a526088369d200ea39fa8243b01eee788d7790",
        "agc_fresh_C1.txt":
            "1a5fee43a1852758b049892e50629df8480cfa2a0b2857c509b827d82df53b2a",
        "agc_fresh_C1np.txt":
            "b169d583dfdd6bafeecb72482a75133938eea5fb4a65e3244a6745177ac25d11",
        "agc_fresh_C3.txt":
            "c490d192d7e58833c51dbc3b851f09dd63ff37d29f4df30db47a00b9af16db14",
        "agc_fresh_C3np.txt":
            "b2ba310eb3c1c4f129bcfa7f409c388b0afe12eda8ed19042eca277c6107dd3c",
        "agc_fresh_C4.txt":
            "e192ebfcb080b79db96dfe888e216662cb7b691bc87dbc04c339167c9e307f84",
        "agc_fresh_C5.txt":
            "a78c679759f04dc1b3d77b9f8e656bd5d788d8dd9bb201664eeb6eaa4e7cd07b",
    },
    "code": {
        "prompts_d2.py":
            "f29fae58a413c9454ef08047e79bd3e425990bd271a4593426ce7fb99863e4a8",
    },
}


def check_frozen_extra():
    """The files of the new cells that are present must carry their pinned SHA-256 (a missing file only makes its cell
    unavailable).  Stops with a plain message on a difference.  Also checks that prompts_d2.py gives the stored
    D2-P prompt texts."""
    import sys
    roots = {"work": C.WORK_DIR, "plugins_data": PLUGIN_DIR, "snapshots_d2": os.path.join(C.HERE, "tests", "snapshots_d2"),
             "code": C.HERE}
    bad = []
    for group, files in EXTRA_PINNED.items():
        for name, want in files.items():
            fp = os.path.join(roots[group], name)
            if os.path.exists(fp) and file_sha(fp) != want:
                bad.append(f"  changed: {fp}")
    if not bad and os.path.exists(C.meta_path("agc", "trace")):
        import prompts_d2
        bad += [f"  prompt text differs from tests/snapshots_d2/{n}" for n in prompts_d2.check_snapshots()]
    fz = os.path.join(C.WORK_DIR, D2P_FREEZE)
    if not bad and os.path.exists(fz) and _read_json(fz).get("files") != d2p_freeze_record()["files"]:
        bad.append(f"  {fz} marks other D2-P prompt files as frozen than the pinned ones")
    if bad:
        sys.exit("STOP. Files of the added cells are not the pinned ones:\n" + "\n".join(bad)
                 + "\nNothing was sent. Copy the files of the package again from its published version. Do not edit them.")


# ----------------------------------------------------------------------------- freezing of the D2-P prompts
# The prompt files of D2-P are pinned above.  They are used with a real model server only after the marker that
# records their hashes; that step is recorded by work/d2p_frozen.json (python prepare_extra.py --freeze-d2p), which holds the
# pinned hashes it refers to.  Keeping the mark out of the pinned files means that freezing changes no pinned hash.
D2P_FREEZE = "d2p_frozen.json"
D2P_PROMPT_FILES = [("code", "prompts_d2.py")] + [("snapshots_d2", n) for n in sorted(EXTRA_PINNED["snapshots_d2"])] + [
    ("work", "workorder_agc_trace.csv"), ("work", "workorder_agc_trace.meta.json")]


def _read_json(fp):
    try:
        with open(fp, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def d2p_freeze_record():
    """What the freeze of the D2-P prompts refers to: the version label and the pinned SHA-256 of the prompt builder, the
    snapshots and the work order of D2-P."""
    import prompts_d2
    return dict(prompt_version=prompts_d2.PROMPT_VERSION,
                files={f"{g}/{n}": EXTRA_PINNED[g][n] for g, n in D2P_PROMPT_FILES})


def d2p_frozen():
    """True once work/d2p_frozen.json exists and refers to the pinned files (check_frozen_extra checks the files)."""
    d = _read_json(os.path.join(C.WORK_DIR, D2P_FREEZE))
    return bool(d.get("frozen")) and d.get("files") == d2p_freeze_record()["files"]


def freeze_d2p():
    """Writes work/d2p_frozen.json once, after checking that every pinned file of the new cells is the pinned one.
    Returns (record, newly written)."""
    check_frozen_extra()
    fp = os.path.join(C.WORK_DIR, D2P_FREEZE)
    if os.path.exists(fp):
        return _read_json(fp), False
    d = dict(frozen=True, since=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
             **d2p_freeze_record())
    with open(fp, "x", encoding="utf-8", newline="\n") as f:
        json.dump(d, f, indent=1)
    return d, True


def extra_sidefile_sha(name):
    fp = os.path.join(C.WORK_DIR, EXTRA_SIDEFILES)
    if not os.path.exists(fp):
        return None
    with open(fp, encoding="utf-8") as f:
        return json.load(f).get(name)


# ----------------------------------------------------------------------------- scoring hooks
# Replication family of D2-P: {P1r, P2k, P2a} x four small models, Holm inside the family.
# (The family of D1-T3, {P1r, P2k, P2a, P6r} x four small models, and P3 on D1-T3 are already listed in score.py.)
EXTRA_FAMILIES = {
    "replication D2-P": [(("P1r", "P2k", "P2a"), "agc", "trace", "n1500", C.SMALL)],
}
# Descriptive contrasts that need the runs of D2-P (a contrast whose condition is not in the run table, such as C3np,
# is not printed)
EXTRA_DESCRIPTIVE = [
    ("C1 raw minus C1 without the policy text (what the policy text changes; D2-P)", ("C1", "raw"), ("C1np", "raw")),
    ("C3 raw minus C3 without the policy text (D2-P)", ("C3", "raw"), ("C3np", "raw")),
    ("C3+gate+ECC-a minus C3 without the policy text +gate+ECC-a (D2-P)", ("C3", "gate+ECC-a"), ("C3np", "gate+ECC-a")),
]
REF_RULE = "declared rule on the held reading"
REF_TREE6H = "depth-6 tree with hour"
EXTRA_REF_TEXT = {
    REF_RULE: "REF-Rule: the declared rule applied to the held reading at the current hour (upper reference, not a "
              "baseline: right by definition on fresh and decision-valid readings, wrong by definition on decision-stale ones; "
              "HAR = pi_S by construction)",
    REF_TREE6H: "depth-6 tree with hour, fitted on the delivered knowledge-base rows (held reading, current hour)",
}


def extra_references(T):
    """References that exist only on D2-P (columns rule_<key>, tree6h_<key> of its work order)."""
    rows, keys = T.get("rows"), T.get("keys")
    out = {}
    if rows is None or keys is None:
        return out
    if all(("rule_" + k) in rows for k in keys):
        out[REF_RULE] = np.column_stack([(rows["rule_" + k] == "ON").astype(int) for k in keys])
    if all(("tree6h_" + k) in rows for k in keys):
        out[REF_TREE6H] = np.column_stack([(rows["tree6h_" + k] == "ON").astype(int) for k in keys])
    return out
