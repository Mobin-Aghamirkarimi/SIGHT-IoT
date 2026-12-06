"""links_union_counts.py - receptions of the 22 link devices at the other LoED gateways (Section VII, real links).

Counts only; no union mask leaves this module.  Frames: CRC-valid uplink data frames of all nine LoED gateways, with the
filter of ../real_links/links.py, kept for the 22 device addresses with their physical payload.  For every link (same
first slot, same length and same segment as the single-gateway link) a frame of the same device address at another
gateway is placed in the link if its time lies inside the link span and its 16-bit frame counter, unwrapped against the
nearest-in-time frame of the link, agrees with the elapsed time / 300 s (the nominal report period, as the rule is
worded; not the link's measured median period) within +-3 counters or +-5 %; a slot of the
union is delivered if any gateway received it.  Reported per device: frames at other gateways in the span, how many
are byte-identical to a reception at the link's gateway within +-5 s, how many are counter-consistent, and the
single-gateway and union loss and outage counts.
"""
import os

import numpy as np
import pandas as pd

import paths
import common as rl_common
import links as rl_links

COLS = ["time", "device_address", "physical_payload", "gateway", "crc_status", "mtype", "fcnt"]
MATCH_S = 5.0
NOMINAL_PERIOD_S = 300.0
REF_MARGIN_S = 600.0


def read_device_frames(archive, devices):
    """Valid uplink data frames (filter of links.read_frames) of the given device addresses, at every gateway."""
    parts = []
    devices = set(devices)
    for _, opener in rl_links.daily_sources(archive):
        with opener() as fh:
            df = pd.read_csv(fh, usecols=COLS, dtype={"device_address": str, "gateway": str, "mtype": str,
                                                       "physical_payload": str}, low_memory=False)
        m = (df["mtype"].isin(["010", "100"]) & (df["crc_status"] == 1) & (df["device_address"] != "-1")
             & (df["fcnt"] >= 0) & df["device_address"].isin(devices))
        df = df[m].copy()
        df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce", format="ISO8601")
        df = df.dropna(subset=["time"])
        df["fcnt"] = df["fcnt"].astype(np.int64)
        parts.append(df.drop(columns=["mtype", "crc_status"]))
    a = pd.concat(parts, ignore_index=True)
    a = a.sort_values(["gateway", "device_address", "time"], kind="stable").reset_index(drop=True)
    a["ts"] = a["time"].astype("datetime64[ns, UTC]").astype("int64") / 1e9
    return a


def reference_timeline(ref, info):
    """Times and unwrapped counters of the frames of the link (repeated counters dropped), from its native mask."""
    t0 = pd.Timestamp(info["t0"]).timestamp()
    t1 = pd.Timestamp(info["t1"]).timestamp()
    x = ref[(ref.ts >= t0 - 0.5) & (ref.ts <= t1 + 0.5)]
    t, f = x.ts.to_numpy(), x.fcnt.to_numpy()
    keep = np.concatenate([[True], f[1:] != f[:-1]])
    t, f = t[keep], f[keep]
    pos = np.flatnonzero(info["native"])
    if len(pos) != len(f) or not np.array_equal(np.concatenate([[0], np.cumsum((f[1:] - f[:-1]) % 65536)]), pos):
        raise SystemExit(f"STOP. The frames of link {info['key']} do not reproduce its delivery indicator.")
    return t, f, f[0] + pos


def device_counts(a, info, d):
    gw, dev = info["gateway"], info["device"]
    ref_all = a[(a.device_address == dev) & (a.gateway == gw)]
    tA, fA, U = reference_timeline(ref_all, info)
    t0, t1 = tA[0], tA[-1]
    near = ref_all[(ref_all.ts >= t0 - REF_MARGIN_S) & (ref_all.ts <= t1 + REF_MARGIN_S)].sort_values("ts", kind="stable")
    Rt, Rp = near.ts.to_numpy(), near.physical_payload.to_numpy()
    other = a[(a.device_address == dev) & (a.gateway != gw) & (a.ts >= t0) & (a.ts <= t1)]
    n_used = len(d)
    union = np.asarray(d, bool).copy()
    n_pay = n_cons = added = 0
    for tb, fb, pb in zip(other.ts.to_numpy(), other.fcnt.to_numpy(), other.physical_payload.to_numpy()):
        lo, hi = np.searchsorted(Rt, tb - MATCH_S), np.searchsorted(Rt, tb + MATCH_S)
        n_pay += int((Rp[lo:hi] == pb).any())
        k = int(np.clip(np.searchsorted(tA, tb), 1, len(tA) - 1))
        k = k if abs(tA[k] - tb) < abs(tA[k - 1] - tb) else k - 1
        dfc = ((fb - fA[k] + 32768) % 65536) - 32768
        expected = (tb - tA[k]) / NOMINAL_PERIOD_S
        if abs(dfc - expected) <= max(3.0, 0.05 * abs(expected)):
            n_cons += 1
            slot = int(U[k] + dfc - U[0])
            if 0 <= slot < n_used and not union[slot]:
                union[slot] = True
                added += 1
    s, u = rl_common.outage_stats(d), rl_common.outage_stats(union)
    return dict(key=info["key"], device=dev, t3=int(info["t3"]), n_slots_used=int(n_used),
                other_gateways=";".join(sorted(other.gateway.unique())), frames_other_gateways=int(len(other)),
                byte_identical_within_5s=n_pay, counter_consistent=n_cons, slots_added=added,
                single_loss_pct=s["loss_pct"], union_loss_pct=u["loss_pct"],
                union_minus_single_points=u["loss_pct"] - s["loss_pct"],
                single_outages=s["n_outages"], union_outages=u["n_outages"],
                single_max_outage=s.get("max_len", 0), union_max_outage=u.get("max_len", 0))


def counts(archive, items):
    a = read_device_frames(archive, [i["device"] for i, _ in items])
    return [dict(device_counts(a, i, d), order=k) for k, (i, d) in enumerate(items)]


def run(archive, items):
    rows = counts(archive, items)
    paths.write_csv(os.path.join(paths.OUT, "links_union_counts.csv"), rows, sort_keys=["order"])
    return rows
