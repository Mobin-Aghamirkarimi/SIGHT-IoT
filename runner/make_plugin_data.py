"""make_plugin_data.py - CPU step, run once.  Writes the two input files of the second dataset and of the real loss
trace into plugins_data/ from the public downloads, and checks them.

    python make_plugin_data.py agc  <extracted AGC 2019 folder>      # plugins_data/agc2019_reference_sensors.csv
    python make_plugin_data.py loed <extracted LoED folder>          # plugins_data/loed_link_T3_delivery.csv
    python make_plugin_data.py check                                 # SHA-256 of both files against the values below

Sources (licences: AGC 2019 CC0, LoED CC BY 4.0; see plugins_data/README.md):
  AGC 2019  Hemming et al., Autonomous Greenhouse Challenge, Second Edition (2019), 4TU.ResearchData,
            doi:10.4121/uuid:88d22c60-21b3-4ea8-90db-20249a5be2a7, file AutonomousGreenhouseChallenge_edition2.7z
            (SHA-256 b889e9ab1663fe3b8a90a3dab71d4340a6ecd49492532c43784cc82d799708ca).
  LoED      Bhatia et al., LoED: The LoRaWAN at the Edge Dataset, Zenodo, doi:10.5281/zenodo.4121430, file
            LoED_LoRaWAN_at_edge_dataset.zip (SHA-256 8960cc3ad25b8bd3c99a5d9f371b191bae25e2bd5ca8b9f0cedd5fa4452cf3f3).

AGC rows: compartment Reference, sensors Tair, Rhair, CO2air (compartment box) and Iglob, Tout, Windsp (weather
station); the first 37,920 rows in which these six columns and the three actuator columns VentLee, PipeLow and
AssimLight are all present (the actuator columns only decide which rows are complete; the labels of the second
dataset come from the declared rule, see cells_extra.py).

LoED link (selection rule, applied once to all links of the dataset): among the uplinks with a 300 s reporting period
(+-1 s) whose continuous frame-counter segment covers 37,500 to 37,919 counter slots (20 such links, all spanning the
whole gateway record), the one whose loss rate is closest to the loss rate of the simulated chronic regime (57.32%).
Frames: CRC-valid uplink data frames (mtype 010 or 100); repeated counters are dropped; a counter step of s means
s - 1 frames were not received by this gateway; one slot = one transmitted frame.  The link has 37,580 slots; it is
used as it is, without any circular extension.
"""
import argparse
import glob
import hashlib
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "plugins_data")
AGC_FILE = os.path.join(OUT, "agc2019_reference_sensors.csv")
T3_FILE = os.path.join(OUT, "loed_link_T3_delivery.csv")

N_ROWS = 37_920
SENSORS = ["Tair", "Rhair", "CO2air", "Iglob", "Tout", "Windsp"]
ACT_RAW = ["VentLee", "PipeLow", "AssimLight"]

# the selected link (see the module text)
T3_LINK = dict(gateway="0000024b0b031c97", device="14000006", first_frame_unix=1587776527, n_slots=37_580,
               n_delivered=15_404)

EXPECTED_SHA256 = {
    "agc2019_reference_sensors.csv": "69d74a01fca10c043093e8ff4afcf4b6d2dcbf920fb131ca37d38551d9423910",
    "loed_link_T3_delivery.csv": "3848c7ce820c0ebfcd4b0996a7f5d53d51190752a6ad7dd908787dcf7747b728",
}


def sha_lf(fp):
    with open(fp, "rb") as f:
        return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()


def _read_agc(fp):
    g = pd.read_csv(fp, skipinitialspace=True, na_values=["NaN"])
    g.columns = [c.strip().lstrip("%") for c in g.columns]
    return g.apply(pd.to_numeric, errors="coerce")


def build_agc(src):
    w = _read_agc(os.path.join(src, "Weather", "Weather.csv"))
    g = _read_agc(os.path.join(src, "Reference", "GreenhouseClimate.csv"))
    if len(w) != len(g) or not np.allclose(w["time"], g["time"], atol=1e-4):
        sys.exit("Weather.csv and Reference/GreenhouseClimate.csv do not have the same time stamps.")
    df = pd.concat([g[["time", "Tair", "Rhair", "CO2air"] + ACT_RAW], w[["Iglob", "Tout", "Windsp"]]], axis=1)
    df = df.dropna().reset_index(drop=True).iloc[:N_ROWS]
    ts = pd.to_datetime(df["time"], unit="D", origin="1899-12-30").dt.round("s")
    out = pd.DataFrame({"slot": np.arange(len(df)), "timestamp": ts.dt.strftime("%Y-%m-%d %H:%M:%S"),
                        "hour": ts.dt.hour, "minute": ts.dt.minute})
    for c in SENSORS:
        out[c] = df[c].to_numpy(float)
    os.makedirs(OUT, exist_ok=True)
    out.to_csv(AGC_FILE, index=False, float_format="%.10g", lineterminator="\n")
    print(f"written {AGC_FILE}: {len(out)} rows, {out['timestamp'].iloc[0]} .. {out['timestamp'].iloc[-1]}, sha256 {sha_lf(AGC_FILE)}")


def build_loed(src):
    """Re-derives the delivery sequence of the selected link from the daily files of LoED."""
    L = T3_LINK
    parts = []
    for fp in sorted(glob.glob(os.path.join(src, "*.csv"))):
        if os.path.basename(fp).startswith("._"):
            continue
        df = pd.read_csv(fp, usecols=["time", "device_address", "gateway", "crc_status", "mtype", "fcnt"],
                         dtype={"device_address": str, "gateway": str, "mtype": str}, low_memory=False)
        m = ((df["gateway"] == L["gateway"]) & (df["device_address"] == L["device"]) & df["mtype"].isin(["010", "100"])
             & (df["crc_status"] == 1) & (df["fcnt"] >= 0))
        if m.any():
            parts.append(df[m])
    if not parts:
        sys.exit(f"no frame of link {L['gateway']} / {L['device']} found under {src}")
    a = pd.concat(parts, ignore_index=True)
    a["time"] = pd.to_datetime(a["time"], utc=True, errors="coerce", format="ISO8601")
    a = a.dropna(subset=["time"]).sort_values("time", kind="stable").reset_index(drop=True)
    t = (a["time"] - pd.Timestamp(0, tz="UTC")).dt.total_seconds().to_numpy()
    f = a["fcnt"].astype(np.int64).to_numpy()
    keep = np.r_[True, f[1:] != f[:-1]]
    t, f = t[keep], f[keep]
    i0 = int(np.flatnonzero(t.astype(np.int64) == L["first_frame_unix"])[0])
    f = f[i0:i0 + L["n_delivered"]]
    step = (f[1:] - f[:-1]) % 65536
    if step.max() > 1000:
        sys.exit("the counter jumps by more than 1,000 inside the link: the segment rule would cut it here")
    pos = np.r_[0, np.cumsum(step)]
    d = np.zeros(int(pos[-1]) + 1, int)
    d[pos] = 1
    if len(d) != L["n_slots"]:
        sys.exit(f"re-derived link has {len(d)} slots, expected {L['n_slots']}")
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame({"slot": np.arange(len(d)), "delivered": d}).to_csv(T3_FILE, index=False, lineterminator="\n")
    print(f"written {T3_FILE}: {len(d)} slots, loss {100 * (1 - d.mean()):.2f}%, sha256 {sha_lf(T3_FILE)}")


def check():
    bad = 0
    for name, want in EXPECTED_SHA256.items():
        fp = os.path.join(OUT, name)
        got = sha_lf(fp) if os.path.exists(fp) else "missing"
        print(f"{name}: {'ok' if got == want else 'DIFFERS (' + got + ')'}")
        bad += got != want
    sys.exit(1 if bad else 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=["agc", "loed", "check"])
    ap.add_argument("src", nargs="?")
    a = ap.parse_args()
    if a.what == "check":
        check()
    if not a.src:
        sys.exit("give the extracted download folder")
    {"agc": build_agc, "loed": build_loed}[a.what](a.src)


if __name__ == "__main__":
    main()
