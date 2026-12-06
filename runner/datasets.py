"""Dataset and regime plug-ins.

A dataset plug-in returns a Series: the time-ordered table of true signals and true actuator states.
A regime plug-in returns the delivery indicator d (bool, one per slot; True = the uplink of that slot
reached the gateway).  Everything else (held value, age k, strata, knowledge base, belief, sample,
prompts) is derived from these two objects by prepare.py.

To add a dataset: write a loader returning a Series and register it in DATASETS.
To add a regime : write a function (series) -> bool array and register it in REGIMES[(dataset, regime)].
"""
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from config import REPO


@dataclass
class Series:
    name: str
    df: pd.DataFrame                 # one row per slot, time-ordered
    signals: list                    # columns of the core signals (inputs of trees and retrieval)
    actuators: list                  # columns of the true actuator states (values "ON" / "OFF")
    signal_text: list                # prompt text per signal, e.g. ("Temperature", " C")
    actuator_keys: list              # short JSON keys used in prompts and answers
    role_text: str                   # first sentence of every prompt
    actuator_gloss: str              # one line that names the actuators
    slot_minutes: float              # reporting interval
    kb_frac: float = 0.6             # knowledge base = first 60% of the slots
    tree_depth: object = 2           # int, or "select" (depth chosen in {2,3,4}; rule for the second dataset)
    n_v: dict = field(default_factory=dict)   # optional override of the V sample size per sample name

    @property
    def n(self):
        return len(self.df)

    @property
    def kb_n(self):
        return int(self.n * self.kb_frac)


# ----------------------------------------------------------------------------- greenhouse (D1)
GH_SIGNALS = ["temperature", "humidity", "water_level", "N", "P", "K"]
GH_ACT = ["Fan_actuator", "Watering_plant_pump", "Water_pump_actuator"]


def _gh_file(regime):
    return os.path.join(REPO, "data", "d1_series", regime, "IoT_Cleaned_ForLLM.csv")


def load_greenhouse(regime="chronic"):
    """D1.  The true series is identical in the burst and chronic files (checked in the tests)."""
    src = regime if regime in ("burst", "chronic") else "chronic"
    fp = _gh_file(src)
    if not os.path.exists(fp):
        raise FileNotFoundError(f"{fp} not found. The raw series is needed only for the CPU steps (prepare.py, the CPU tables of score.py)")
    df = pd.read_csv(fp)
    return Series(
        name="greenhouse", df=df, signals=GH_SIGNALS, actuators=GH_ACT,
        signal_text=[("Temperature", " C"), ("Humidity", " %"), ("Water level", " %"), ("N", ""), ("P", ""), ("K", "")],
        actuator_keys=["Fan", "Watering", "WaterPump"],
        role_text="You control the actuators of a smart greenhouse.",
        actuator_gloss="Actuators: Fan (ventilation fan), Watering (watering-plant pump), WaterPump (water-pump actuator).",
        slot_minutes=5.0, tree_depth=2)


def _gh_delivery_from_file(regime):
    def f(series):
        df = pd.read_csv(_gh_file(regime), usecols=["transmission_success", "consecutive_failures"])
        d = df["transmission_success"].astype(str).str.strip().str.lower().map({"true": True, "false": False}).to_numpy(bool)
        assert len(d) == series.n
        assert np.all((df["consecutive_failures"].to_numpy() == 0) == d)
        return d
    return f


# ----------------------------------------------------------------------------- STUBS (cells not available yet)
def load_agc(regime=None):
    """STUB - D2 (AGC).  To be filled when the AGC data set is available.
    Must return Series(name="agc", df=..., signals=[...], actuators=[...], signal_text=[...],
    actuator_keys=[...], role_text=..., actuator_gloss=..., slot_minutes=..., tree_depth="select")."""
    raise NotImplementedError("STUB: AGC dataset plug-in not available yet (see datasets.py: load_agc)")


def delivery_from_csv(path, column="delivered"):
    """Generic regime plug-in: a CSV with one row per slot and a 0/1 (or True/False) column."""
    def f(series):
        if not os.path.exists(path):
            raise NotImplementedError(f"STUB: delivery indicator file not found: {path}")
        v = pd.read_csv(path)[column]
        d = v.astype(str).str.strip().str.lower().isin(["1", "true", "1.0"]).to_numpy(bool)
        if len(d) != series.n:
            raise ValueError(f"{path}: {len(d)} rows, series has {series.n} slots")
        return d
    return f


TRACE_DIR = os.path.join(REPO, "runner", "plugins_data")   # where the delivery files of new cells go

DATASETS = {"greenhouse": load_greenhouse, "agc": load_agc}
REGIMES = {
    ("greenhouse", "burst"): _gh_delivery_from_file("burst"),
    ("greenhouse", "chronic"): _gh_delivery_from_file("chronic"),
    # STUBS: real LoRaWAN (LoED) trace mapped on the D1 slots, and the two AGC regimes
    ("greenhouse", "trace"): delivery_from_csv(os.path.join(TRACE_DIR, "greenhouse_trace_delivery.csv")),
    ("agc", "trace"): delivery_from_csv(os.path.join(TRACE_DIR, "agc_trace_delivery.csv")),
    ("agc", "chroniclike"): delivery_from_csv(os.path.join(TRACE_DIR, "agc_chroniclike_delivery.csv")),
}


def load(dataset, regime):
    """Returns (Series, d)."""
    if dataset not in DATASETS:
        raise KeyError(f"unknown dataset {dataset!r}; known: {sorted(DATASETS)}")
    if (dataset, regime) not in REGIMES:
        raise KeyError(f"unknown regime {regime!r} for {dataset}")
    s = DATASETS[dataset](regime)
    d = np.asarray(REGIMES[(dataset, regime)](s), bool)
    return s, d
