"""links.py - the real links: from the LoED archive to the list of links and their delivery indicators.

    python links.py --archive <LoED zip or extracted folder> --work <folder>

Steps (rules fixed before any detector output on these links existed):
  frames    CRC-valid uplink data frames (mtype 010 unconfirmed or 100 confirmed data up, crc_status 1, a device
            address, frame counter >= 0) of the 188 daily files; link = (gateway, device address).
  segments  per link, repeated counters are dropped; step = (fcnt_i - fcnt_{i-1}) mod 65536 (16-bit counter) and a
            step of s counts s - 1 lost frames; a segment is cut (no loss counted) where the step exceeds 1,000, where
            the gateway received nothing from any device for more than 15 minutes between the two frames, or where
            the time per frame of the step differs from the link's median period by more than a factor 3 either
            way; one slot = one transmitted frame (frame-counter index); segments shorter than 5,000 slots and links
            with fewer than 1,500 frames are not considered.
  links     every segment with a median period of 300 s +- 1 s and >= 37,500 frame-counter slots, except the link of
            the D1 cell under the real trace (gateway 0000024b0b031c97, device 14000006), which is scored on its own.
            Links longer than 37,920 slots are cut to their first 37,920 slots; shorter ones are used as they are.
Output in <work>/inputs/: one file link_<key>.csv per link (columns slot, delivered; the format of the delivery file of
the D1 cell under the real trace); links.json (keys, slot counts, loss and outage statistics, strata counts of the
pool, SHA-256 of each delivery file; no detector output) and inputs_manifest.json (SHA-256 of every input), written
next to this file.  The delivery file of the excluded link is re-derived as a check against the file of the package.
"""
import argparse
import glob
import io
import os
import sys
import zipfile

import numpy as np
import pandas as pd

import common

# ----------------------------------------------------------------------------- segment rule constants
MAXGAP, GWDOWN_MIN, MINLEN, MIN_FRAMES_SHARE, RATIO = 1000, 15.0, 5000, 0.3, 3.0
USECOLS = ["time", "device_address", "gateway", "crc_status", "spreading_factor", "rssi", "snr", "mtype", "fcnt"]
DTYPES = {"device_address": str, "gateway": str, "mtype": str}


def verify_archive(path):
    got = common.sha256_file_raw(path)
    if got != common.ARCHIVE_SHA256:
        sys.exit(f"{path}: SHA-256 {got} differs from the published {common.ARCHIVE_SHA256}")
    return got


def daily_sources(src):
    """(name, opener) of every daily file dd_mm_yyyy.csv, in file-name order; resource-fork entries are skipped."""
    if os.path.isdir(src):
        files = sorted(f for f in glob.glob(os.path.join(src, "*.csv")) if not os.path.basename(f).startswith("._"))
        return [(os.path.basename(f), (lambda f=f: open(f, "rb"))) for f in files]
    z = zipfile.ZipFile(src)
    names = [i.filename for i in z.infolist() if i.filename.endswith(".csv") and not i.filename.startswith("__MACOSX")
             and not os.path.basename(i.filename).startswith("._") and i.filename.count("/") == 1]
    names.sort(key=os.path.basename)
    return [(os.path.basename(n), (lambda n=n: io.BytesIO(z.read(n)))) for n in names]


def read_frames(src, verbose=True):
    """All CRC-valid uplink data frames, sorted by (gateway, device address, time), stable."""
    parts = []
    srcs = daily_sources(src)
    if not srcs:
        sys.exit(f"no daily file found in {src}")
    for name, opener in srcs:
        with opener() as fh:
            df = pd.read_csv(fh, usecols=USECOLS, dtype=DTYPES, low_memory=False)
        m = df["mtype"].isin(["010", "100"]) & (df["crc_status"] == 1) & (df["device_address"] != "-1") & (df["fcnt"] >= 0)
        df = df[m].copy()
        df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce", format="ISO8601")
        df = df.dropna(subset=["time"])
        df["fcnt"] = df["fcnt"].astype(np.int64)
        parts.append(df.drop(columns=["mtype", "crc_status"]))
    a = pd.concat(parts, ignore_index=True)
    for c in ("device_address", "gateway"):
        a[c] = a[c].astype("category")
    a = a.sort_values(["gateway", "device_address", "time"], kind="stable").reset_index(drop=True)
    a["ts"] = a["time"].astype("datetime64[ns, UTC]").astype("int64") / 1e9
    if verbose:
        print(f"daily files {len(srcs)}; frames kept {len(a)}")
    return a


def segments(a, minlen=MINLEN, keep_min_slots=common.MIN_SLOTS):
    """Segments of every link.  Returns (table, {key: delivery indicator}) with indicators of the segments that
    have >= keep_min_slots slots."""
    rows, seqs = [], {}
    for gw, g in a.groupby("gateway", observed=True):
        tg = np.sort(g["ts"].to_numpy())
        gi = np.flatnonzero(np.diff(tg) > GWDOWN_MIN * 60)
        down_start = tg[gi]
        for dev, l in g.groupby("device_address", observed=True):
            if len(l) < minlen * MIN_FRAMES_SHARE:
                continue
            t, f = l["ts"].to_numpy(), l["fcnt"].to_numpy()
            keep = np.concatenate([[True], f[1:] != f[:-1]])
            t, f = t[keep], f[keep]
            sf, rssi, snr = (l[c].to_numpy()[keep] for c in ("spreading_factor", "rssi", "snr"))
            step = (f[1:] - f[:-1]) % 65536
            dt = t[1:] - t[:-1]
            per = np.median(dt[step == 1]) if (step == 1).any() else np.nan
            if not np.isfinite(per) or per <= 0:
                continue
            ratio = dt / (step * per)
            if len(down_start):
                j = np.searchsorted(down_start, t[:-1], side="left")
                gwcut = (j < len(down_start)) & (down_start[np.minimum(j, len(down_start) - 1)] < t[1:])
            else:
                gwcut = np.zeros(len(step), bool)
            cut = (step > MAXGAP) | gwcut | (ratio > RATIO) | (ratio < 1 / RATIO)
            b = np.concatenate([[0], np.flatnonzero(cut) + 1, [len(f)]])
            for s0, s1 in zip(b[:-1], b[1:]):
                if s1 - s0 < 2:
                    continue
                pos = np.concatenate([[0], np.cumsum(step[s0:s1 - 1])])
                nsl = int(pos[-1]) + 1
                if nsl < minlen:
                    continue
                d = np.zeros(nsl, bool)
                d[pos] = True
                key = f"{gw}_{dev}_{int(t[s0])}"
                inner = step[s0:s1 - 1] == 1
                rows.append(dict(key=key, gateway=str(gw), device=str(dev),
                                 t0=str(pd.Timestamp(t[s0], unit="s", tz="UTC")),
                                 t1=str(pd.Timestamp(t[s1 - 1], unit="s", tz="UTC")),
                                 days=float((t[s1 - 1] - t[s0]) / 86400), period_s=float(per), n_slots=nsl,
                                 n_delivered=int(d.sum()), sf_mode=int(pd.Series(sf[s0:s1]).mode().iloc[0]),
                                 rssi_med=float(np.median(rssi[s0:s1])), snr_med=float(np.median(snr[s0:s1])),
                                 period_iqr_s=float(np.subtract(*np.percentile(dt[s0:s1 - 1][inner], [75, 25])))
                                 if inner.any() else float("nan")))
                if nsl >= keep_min_slots:
                    seqs[key] = d
    seg = pd.DataFrame(rows)
    if len(seg):
        seg = seg.sort_values(["n_slots", "key"], ascending=[False, True]).reset_index(drop=True)
    return seg, seqs


def is_excluded(gateway, device):
    return any(gateway == x["gateway"] and device == x["device"] for x in common.EXCLUDED)


def select(seg):
    """Segments that meet the link rule: (all candidates incl. excluded ones, the links)."""
    cand = seg[((seg.period_s - common.PERIOD_S).abs() <= common.PERIOD_TOL_S) & (seg.n_slots >= common.MIN_SLOTS)]
    cand = cand.sort_values("key").reset_index(drop=True)
    links = cand[[not is_excluded(g, d) for g, d in zip(cand.gateway, cand.device)]].reset_index(drop=True)
    return cand, links


def delivery_csv(d):
    d = np.asarray(d, int)
    return pd.DataFrame({"slot": np.arange(len(d)), "delivered": d}).to_csv(None, index=False, lineterminator="\n")


def read_delivery(fp):
    v = pd.read_csv(fp)["delivered"].to_numpy()
    if not np.isin(v, [0, 1]).all():
        raise ValueError(f"{fp}: delivered must be 0/1")
    return v.astype(bool)


def build(src, work, out_dir=common.HERE, verbose=True):
    if not os.path.isdir(src):
        verify_archive(src)
    a = read_frames(src, verbose)
    seg, seqs = segments(a)
    cand, links = select(seg)
    n_period = int(((seg.period_s - common.PERIOD_S).abs() <= common.PERIOD_TOL_S).sum())
    inp = os.path.join(work, "inputs")
    os.makedirs(inp, exist_ok=True)

    # check: the excluded link, re-derived here, equals the delivery file of the package
    t3_check = []
    for x in common.EXCLUDED:
        r = cand[(cand.gateway == x["gateway"]) & (cand.device == x["device"])]
        ref = os.path.join(common.RUNNER, "plugins_data", "loed_link_T3_delivery.csv")
        same = bool(len(r) == 1 and os.path.exists(ref) and delivery_csv(seqs[r.key.iloc[0]]).encode()
                    == open(ref, "rb").read().replace(b"\r\n", b"\n"))
        t3_check.append(dict(gateway=x["gateway"], device=x["device"], found=int(len(r)),
                             identical_to_package_file=same))
    if not all(c["identical_to_package_file"] for c in t3_check):
        sys.exit(f"the excluded link does not re-derive to the delivery file of the package: {t3_check}")

    import cell
    items = []
    for _, r in links.iterrows():
        d = seqs[r.key][:common.MAX_SLOTS]
        txt = delivery_csv(d)
        name = f"link_{r.key}.csv"
        sha = common.write_text(os.path.join(inp, name), txt)
        st = cell.pool_strata(d)
        items.append(dict(
            key=r.key, gateway=r.gateway, device=r.device, t0=r.t0, t1=r.t1, days=r.days, period_s=r.period_s,
            sf_mode=int(r.sf_mode), rssi_med=r.rssi_med, snr_med=r.snr_med,
            n_slots_native=int(r.n_slots), n_slots_used=int(len(d)), cut_to_first_slots=bool(r.n_slots > len(d)),
            n_delivered_used=int(d.sum()), loss_pct=float(100 * (1 - d.mean())),
            outages=common.outage_stats(d), outages_kb=common.outage_stats(d[:common.KB_SLOTS]),
            outages_pool=common.outage_stats(d[common.KB_SLOTS:]), pool_strata=st,
            qualifies_by_counts=bool(st["S"] >= common.QUAL_MIN_S and st["n_episodes_with_S"] >= common.QUAL_MIN_EPISODES),
            delivery_file=name, delivery_sha256=sha))
    doc = dict(
        title="Real links of the detector study (LoED), selected by rule",
        source=dict(archive=common.ARCHIVE_NAME, sha256=common.ARCHIVE_SHA256, url=common.ARCHIVE_URL,
                    citation=common.ARCHIVE_CITATION),
        rule=__doc__.split("Steps")[1].split("Output in")[0].strip(),
        segment_constants=dict(maxgap=MAXGAP, gateway_silent_min=GWDOWN_MIN, min_segment_slots=MINLEN,
                               min_frames=int(MINLEN * MIN_FRAMES_SHARE), period_ratio=RATIO),
        link_constants=dict(period_s=common.PERIOD_S, period_tol_s=common.PERIOD_TOL_S, min_slots=common.MIN_SLOTS,
                            max_slots=common.MAX_SLOTS, kb_slots=common.KB_SLOTS),
        excluded=common.EXCLUDED, excluded_check=t3_check,
        n_segments=int(len(seg)), n_segments_period_rule=n_period, n_candidates=int(len(cand)),
        n_links=len(items), n_qualifying_by_counts=int(sum(i["qualifies_by_counts"] for i in items)),
        qualification=f">= {common.QUAL_MIN_S} S rows in >= {common.QUAL_MIN_EPISODES} outage episodes of the pool, "
                      "and the build of the link completes",
        links=items)
    links_sha = common.write_text(os.path.join(out_dir, "links.json"), common.dumps(doc))
    man = manifest(work, doc, links_sha)
    common.write_text(os.path.join(out_dir, "inputs_manifest.json"), common.dumps(man))
    if verbose:
        print(f"segments {len(seg)}; period rule {n_period}; candidates (>= {common.MIN_SLOTS} slots) {len(cand)}; "
              f"links {len(items)} (excluded: {len(cand) - len(items)})")
        print(f"excluded link re-derived identical to the package file: "
              f"{all(c['identical_to_package_file'] for c in t3_check)}")
        print(f"links.json sha256 {links_sha}")
    return doc, links_sha


def frozen_runner_files():
    """SHA-256 of the files of the study package on whose code path the tables are computed."""
    names = ["config.py", "datasets.py", "estimator.py", "estimator_d2.py", "prepare.py", "score.py", "cells_extra.py",
             "score_extra.py", "prepare_extra.py"]
    return {n: common.sha256_file(os.path.join(common.RUNNER, n)) for n in names} | {
        "work/workorder_greenhouse_trace.meta.json":
            common.sha256_file(os.path.join(common.RUNNER, "work", "workorder_greenhouse_trace.meta.json"))}


def d1_series_file():
    import datasets
    return datasets._gh_file("chronic")


def manifest(work, doc, links_sha):
    return dict(links_json_sha256=links_sha, n_links=doc["n_links"], archive_sha256=common.ARCHIVE_SHA256,
                d1_series=dict(file="data/d1_series/chronic/IoT_Cleaned_ForLLM.csv",
                               sha256=common.sha256_file(d1_series_file())),
                runner_files=frozen_runner_files(),
                delivery_files={i["key"]: dict(file=i["delivery_file"], sha256=i["delivery_sha256"],
                                               n_slots=i["n_slots_used"]) for i in doc["links"]})


def verify_inputs(work, out_dir=common.HERE):
    """Checks every input against inputs_manifest.json.  Returns (links document, list of problems)."""
    import json
    bad = []
    man_fp, links_fp = os.path.join(out_dir, "inputs_manifest.json"), os.path.join(out_dir, "links.json")
    if not (os.path.exists(man_fp) and os.path.exists(links_fp)):
        return None, ["links.json or inputs_manifest.json is missing (python links.py first)"]
    with open(man_fp, encoding="utf-8") as f:
        man = json.load(f)
    if common.sha256_file(links_fp) != man["links_json_sha256"]:
        bad.append("links.json differs from its recorded SHA-256")
    with open(links_fp, encoding="utf-8") as f:
        doc = json.load(f)
    if common.sha256_file(d1_series_file()) != man["d1_series"]["sha256"]:
        bad.append("the D1 series file differs")
    for n, want in man["runner_files"].items():
        if frozen_runner_files().get(n) != want:
            bad.append(f"study package file {n} differs")
    for i in doc["links"]:
        fp = os.path.join(work, "inputs", i["delivery_file"])
        rec = man["delivery_files"].get(i["key"], {})
        if not os.path.exists(fp):
            bad.append(f"missing {fp}")
        elif common.sha256_file(fp) != rec.get("sha256") or rec.get("sha256") != i["delivery_sha256"]:
            bad.append(f"{fp} differs from its recorded SHA-256")
    if len(doc["links"]) != man["n_links"]:
        bad.append("number of links differs")
    return doc, bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--archive", required=True, help="LoED zip (SHA-256 checked) or its extracted folder")
    ap.add_argument("--work", required=True, help="folder for the delivery files (inputs/)")
    a = ap.parse_args()
    build(a.archive, a.work)


if __name__ == "__main__":
    main()
