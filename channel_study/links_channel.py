"""links_channel.py - channel statistics and channel fits of the 22 real LoED links (Section VII, real links).

The 21 links of ../real_links/links.json and the link of the D1 cell under the real trace (T3: gateway 0000024b0b031c97,
device 14000006; never pooled with the 21) are regenerated from the LoED archive by the frame reader and segment rule
of ../real_links/links.py; every regenerated delivery file must have the SHA-256 recorded in
../real_links/inputs_manifest.json, and T3 must equal ../runner/plugins_data/loed_link_T3_delivery.csv.  No detector,
estimator or controller runs here.
"""
import json
import os
from fractions import Fraction

import numpy as np

import paths
import gefit
import common as rl_common
import links as rl_links

T3 = dict(gateway="0000024b0b031c97", device="14000006")
RSSI_EDGE = (-109.0, -106.0)


def archive_path(explicit=None):
    """Location of the LoED archive: the --archive option, else $NETSTUDY_ARCHIVE, else the download cache
    work/archive/ (not part of the package; ignored by version control)."""
    return os.path.abspath(explicit or os.environ.get("NETSTUDY_ARCHIVE")
                           or os.path.join(paths.WORK, "archive", rl_common.ARCHIVE_NAME))


def ensure_archive(path):
    """Downloads the archive from Zenodo to `path` if it is not there, and checks its SHA-256 in every case
    (stops on a difference).  Returns the path."""
    import hashlib
    import urllib.request
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        part = path + ".part"
        print(f"downloading the LoED archive (398 MB) from {rl_common.ARCHIVE_URL}", flush=True)
        h = hashlib.sha256()
        with urllib.request.urlopen(rl_common.ARCHIVE_URL, timeout=600) as r, open(part, "wb") as f:
            for blk in iter(lambda: r.read(1 << 22), b""):
                h.update(blk)
                f.write(blk)
        if h.hexdigest() != rl_common.ARCHIVE_SHA256:
            raise SystemExit(f"STOP. The downloaded archive has SHA-256 {h.hexdigest()}, not the published "
                             f"{rl_common.ARCHIVE_SHA256}; it was left as {os.path.basename(part)}.")
        os.replace(part, path)
    rl_links.verify_archive(path)
    return path


def regenerate(archive):
    """[(info, delivery)] for the 21 links (links.json order) and T3 (last), every mask checked.  info["native"] is
    the delivery indicator of the whole segment (before the cut to 37,920 slots)."""
    rl_links.verify_archive(archive)
    with open(os.path.join(paths.REALLINKS, "links.json"), encoding="utf-8") as f:
        doc = json.load(f)
    with open(os.path.join(paths.REALLINKS, "inputs_manifest.json"), encoding="utf-8") as f:
        man = json.load(f)
    frames = rl_links.read_frames(archive, verbose=False)
    seg, seqs = rl_links.segments(frames)
    del frames
    cand, _ = rl_links.select(seg)
    out = []
    for i in doc["links"]:
        d = seqs[i["key"]][:rl_common.MAX_SLOTS]
        sha = rl_common.sha256_bytes(rl_links.delivery_csv(d).encode())
        if sha != man["delivery_files"][i["key"]]["sha256"] or sha != i["delivery_sha256"]:
            raise SystemExit(f"STOP. Regenerated link {i['key']} differs from inputs_manifest.json.")
        row = cand[cand.key == i["key"]].iloc[0]
        out.append((dict(key=i["key"], gateway=i["gateway"], device=i["device"], t3=False, n_slots_native=int(row.n_slots),
                         days=float(row.days), period_s=float(row.period_s), sf_mode=int(row.sf_mode),
                         rssi_med=float(row.rssi_med), snr_med=float(row.snr_med), t0=row.t0, t1=row.t1,
                         native=seqs[i["key"]]), d))
    r = cand[(cand.gateway == T3["gateway"]) & (cand.device == T3["device"])]
    d = seqs[r.key.iloc[0]][:rl_common.MAX_SLOTS]
    ref = os.path.join(paths.RUNNER, "plugins_data", "loed_link_T3_delivery.csv")
    with open(ref, "rb") as f:
        if rl_links.delivery_csv(d).encode() != f.read().replace(b"\r\n", b"\n"):
            raise SystemExit("STOP. The regenerated T3 link differs from the delivery file of the study package.")
    row = r.iloc[0]
    out.append((dict(key=row.key, gateway=row.gateway, device=row.device, t3=True, n_slots_native=int(row.n_slots),
                     days=float(row.days), period_s=float(row.period_s), sf_mode=int(row.sf_mode),
                     rssi_med=float(row.rssi_med), snr_med=float(row.snr_med), t0=row.t0, t1=row.t1,
                     native=seqs[row.key]), d))
    return out


def channel_row(info, d):
    o = rl_common.outage_stats(d)
    op = rl_common.outage_stats(d[paths.KB_SLOTS:])
    return dict(key=info["key"], device=info["device"], t3=int(info["t3"]), n_slots=int(len(d)),
                n_slots_native=info["n_slots_native"], days=info["days"], period_s=info["period_s"],
                sf_mode=info["sf_mode"], rssi_med=info["rssi_med"], snr_med=info["snr_med"],
                rssi_at_edge=int(RSSI_EDGE[0] <= info["rssi_med"] <= RSSI_EDGE[1]),
                loss_whole=o["loss_pct"] / 100, loss_pool=op["loss_pct"] / 100,
                p_loss_after_loss=o["p_loss_after_loss"] / 100, p_loss_after_delivery=o["p_loss_after_ok"] / 100,
                run_mean=o.get("mean_len"), run_median=o.get("median_len"), run_p90=o.get("p90_len"),
                run_max=o.get("max_len"), share_runs_len1=o.get("share_len1_pct", float("nan")) / 100,
                share_lost_in_runs_ge6=o.get("lost_in_ge6_pct", float("nan")) / 100)


def fit_row(name, d, true=None, cells=None):
    """Bernoulli, Gilbert and Gilbert-Elliott fits of one mask, the memoryless flag and the nearest sweep cell."""
    b, g, ge = gefit.bernoulli_fit(d), gefit.gilbert_fit(d), gefit.ge_fit_em(d)
    loss = 1 - float(np.mean(d))
    mem = gefit.memoryless(g["p_loss_after_loss"], g["p_loss_after_delivery"])
    lost = Fraction(int(len(d) - np.count_nonzero(d)), int(len(d)))      # exact, for the tie rule of nearest_cell
    near = gefit.nearest_cell(lost, mem, ge["stationary_loss"], ge["mean_bad_sojourn"], ge["e_b"], cells)
    row = dict(key=name, n_slots=int(len(d)), loss_whole=loss, bernoulli_p=b["p"], bernoulli_loglik=b["loglik"],
               bernoulli_bic=b["bic"], gilbert_p_loss_after_delivery=g["p_loss_after_delivery"],
               gilbert_p_loss_after_loss=g["p_loss_after_loss"], gilbert_stationary_loss=g["stationary_loss"],
               gilbert_mean_loss_run=g["mean_loss_run"], gilbert_loglik=g["loglik"], gilbert_bic=g["bic"],
               ge_p_gb=ge["p_gb"], ge_p_bg=ge["p_bg"], ge_e_g=ge["e_g"], ge_e_b=ge["e_b"],
               ge_stationary_loss=ge["stationary_loss"], ge_mean_bad_sojourn=ge["mean_bad_sojourn"],
               ge_loglik=ge["loglik"], ge_bic=ge["bic"], ge_best_start=ge["start"], ge_iterations=ge["iterations"],
               ge_all_starts_converged=int(all(s["converged"] for s in ge["starts"])),
               memoryless=int(mem), nearest_cell=near, **gefit.outside_grid(loss, mem, ge["mean_bad_sojourn"]))
    if true is not None:
        row.update({f"true_{k}": v for k, v in true.items()})
    return row


def run(cells, workers=4, archive=None):
    """Writes links_channel.csv and links_gefit.csv; returns the regenerated links (for the other-gateway counts)."""
    import channel
    items = regenerate(archive or archive_path())
    rows = [dict(channel_row(i, d), order=k) for k, (i, d) in enumerate(items)]
    paths.write_csv(os.path.join(paths.OUT, "links_channel.csv"), rows, sort_keys=["order"])
    tasks = [(i["key"], (i["key"], d, None, cells)) for i, d in items]
    for regime in ("burst", "chronic"):                      # validation of the fit code on the published masks
        c = paths.CELLS[f"A-{regime}"]
        true = dict(p_gb=c["args"][0], p_bg=c["args"][1], e_g=c["e_g"], e_b=c["e_b"])
        name = f"simulated-{regime}-seed42"
        tasks.append((name, (name, channel.simulate(c, paths.PUBLISHED_SEED), true, cells)))
    res = paths.run_tasks("gefit", fit_row, tasks, workers)
    fit = [dict(res[k], order=j) for j, (k, _) in enumerate(tasks)]
    paths.write_csv(os.path.join(paths.OUT, "links_gefit.csv"), fit, sort_keys=["order"])
    return items
