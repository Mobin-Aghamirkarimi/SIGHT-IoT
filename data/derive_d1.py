#!/usr/bin/env python3
"""Build the D1 greenhouse series used by every program of this artifact.

    python data/derive_d1.py [--src data/raw/IoTProcessed_Data.csv]

Input: `IoTProcessed_Data.csv` of the public dataset "IoT Agriculture 2024" (Kaggle, CC BY-ND 4.0; see data/README.md).
Output, one per simulated loss regime (burst, chronic):

    data/d1_series/<regime>/IoT_Cleaned_ForLLM.csv

Steps: rows without a timestamp are dropped, rows are sorted by time, exact duplicates are dropped, the hour is
extracted, the one-hot ON/OFF actuator columns are merged into ON/OFF labels, and the two-state (normal / degraded)
loss channel is simulated with the locked parameters in data/d1_series/<regime>/network_sim_params.json
(seed 42). The SHA-256 of the input and of both outputs is checked against data/SHA256SUMS; the program exits with
status 1 on any difference.
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CORE_COLS = ["temperature", "humidity", "water_level", "N", "P", "K"]
TOLERANCE = np.array([2.0, 5.0, 5.0, 15.0, 15.0, 15.0])   # change of a reading that makes the held value wrong
NORMAL_INTERVAL_SEC = 300                                  # reporting period (one slot)
SEED = 42
REGIMES = ("burst", "chronic")


def sha256(fp):
    return hashlib.sha256(open(fp, "rb").read()).hexdigest()


def expected_sums():
    sums = {}
    for line in open(os.path.join(HERE, "SHA256SUMS"), encoding="utf-8"):
        if line.strip() and not line.startswith("#"):
            h, rel = line.split(None, 1)
            sums[rel.strip()] = h
    return sums


def clean(src):
    df = pd.read_csv(src, parse_dates=["date"])
    df = df.rename(columns={"tempreature": "temperature"})    # column name as spelled in the published file
    df = df.dropna(subset=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    assert df["date"].is_monotonic_increasing
    df = df.drop_duplicates()
    df["hour"] = df["date"].dt.hour
    df = df.drop(columns=["date"])
    for base in ("Fan_actuator", "Watering_plant_pump", "Water_pump_actuator"):
        on, off = f"{base}_ON", f"{base}_OFF"
        df[base] = np.where(df[on] == 1, "ON", "OFF")
        df = df.drop(columns=[on, off])
    return df


def simulate(core_values, p_enter, p_exit, loss_low, loss_high, seed=SEED):
    """Two-state loss channel and the value held at the receiver (deterministic for a fixed seed)."""
    rng = np.random.default_rng(seed)
    n = len(core_values)
    state = np.zeros(n, dtype=int)
    current = 0
    for i in range(n):
        if current == 0 and rng.random() < p_enter:
            current = 1
        elif current == 1 and rng.random() < p_exit:
            current = 0
        state[i] = current
    is_degraded = state == 1
    loss = np.where(is_degraded, rng.uniform(loss_low, loss_high, size=n), rng.uniform(0.0, 0.03, size=n))
    transmission_success = rng.random(n) > loss

    aoii = np.zeros(n, dtype=int)
    is_stale = np.zeros(n, dtype=bool)
    received = np.zeros_like(core_values, dtype=float)
    aoi = np.zeros(n, dtype=int)
    consec_fail = np.zeros(n, dtype=int)
    known = core_values[0].copy()
    run_aoii = run_aoi = run_fail = 0
    for i in range(n):
        true_state = core_values[i]
        if transmission_success[i]:
            known = true_state.copy()
            run_aoii = run_aoi = run_fail = 0
        else:
            wrong = np.any(np.abs(known - true_state) > TOLERANCE)
            run_aoii = run_aoii + NORMAL_INTERVAL_SEC if wrong else 0
            run_aoi += NORMAL_INTERVAL_SEC
            run_fail += 1
        aoii[i] = run_aoii
        is_stale[i] = run_aoii > 0
        received[i] = known
        aoi[i] = run_aoi
        consec_fail[i] = run_fail
    rssi = np.where(is_degraded, rng.uniform(-115, -85, size=n), rng.uniform(-70, -45, size=n))
    return {
        "packet_loss_rate": loss.round(3), "aoii_seconds": aoii, "is_stale": is_stale,
        "received_values": received.round(3), "signal_strength_dbm": rssi.round(1),
        "transmission_success": transmission_success, "aoi_seconds": aoi, "consecutive_failures": consec_fail,
    }


def build(base, regime):
    params = json.load(open(os.path.join(ROOT, "data", "d1_series", regime, "network_sim_params.json")))
    df = base.copy()
    core = df[CORE_COLS].to_numpy(dtype=float)
    sim = simulate(core, params["p_enter_degraded"], params["p_exit_degraded"], params["loss_low"], params["loss_high"])
    for col in ("packet_loss_rate", "aoii_seconds", "is_stale", "signal_strength_dbm",
                "transmission_success", "aoi_seconds", "consecutive_failures"):
        df[col] = sim[col]
    for j, col in enumerate(CORE_COLS):
        df[f"received_{col}"] = sim["received_values"][:, j]
    cols = (["hour"] + CORE_COLS + [f"received_{c}" for c in CORE_COLS]
            + ["aoii_seconds", "is_stale", "packet_loss_rate", "signal_strength_dbm",
               "transmission_success", "aoi_seconds", "consecutive_failures",
               "Fan_actuator", "Watering_plant_pump", "Water_pump_actuator"])
    return df[cols]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", default=os.path.join(HERE, "raw", "IoTProcessed_Data.csv"))
    a = ap.parse_args()
    if not os.path.isfile(a.src):
        sys.exit(f"{a.src} not found. Download the dataset first (bash data/fetch_d1.sh; see data/README.md).")
    sums = expected_sums()
    if sha256(a.src) != sums["raw/IoTProcessed_Data.csv"]:
        sys.exit(f"{a.src}: SHA-256 differs from data/SHA256SUMS (another version of the published file?)")
    base = clean(a.src)
    ok = True
    for regime in REGIMES:
        rel = f"data/d1_series/{regime}/IoT_Cleaned_ForLLM.csv"
        out = os.path.join(ROOT, rel)
        build(base, regime).to_csv(out, index=False)
        good = sha256(out) == sums[rel]
        ok &= good
        print(f"{rel}: {len(base)} rows, SHA-256 {'OK' if good else 'DIFFERS'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
