"""G-7: GPU power sampling (nvidia-smi, 1 Hz) and energy / latency summary.

Sampler: a background thread appends "epoch_s,power_w,util_pct,mem_mib" to a CSV once per second.
Report : python energy.py results/G-7          (per model and condition: latency and energy per call)

Energy of a call = integral of the sampled power over [t_start, t_end] (linear interpolation between
samples).  With 1 Hz sampling a single short call is resolved coarsely; the per-call figures are meant to
be read as means over the 300 calls of a block.  The idle power (window recorded before the first call of
each model) is reported so that net energy = (mean power - idle power) x time can be derived.
Only the GPU is measured (nvidia-smi); CPU and wall-socket power are NOT measured.
"""
import config  # noqa: F401  (first import: stops with a plain message on a Python that is too old)

import csv
import glob
import json
import os
import subprocess
import sys
import threading
import time

import numpy as np


class PowerSampler:
    def __init__(self, path, source="nvidia-smi", period=1.0, gpu_index=0):
        self.path, self.source, self.period, self.gpu = path, source, period, gpu_index
        self._stop = threading.Event()
        self._thr = None
        self.n = 0
        self.error = None

    def _read(self):
        if self.source == "mock":
            return 100.0, 50.0, 1000.0
        out = subprocess.run(["nvidia-smi", f"--id={self.gpu}",
                              "--query-gpu=power.draw,utilization.gpu,memory.used",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        if out.returncode != 0:
            raise RuntimeError(out.stderr.strip() or "nvidia-smi failed")
        p, u, m = [float(v) for v in out.stdout.strip().splitlines()[0].split(",")]
        return p, u, m

    def _loop(self):
        new = not os.path.exists(self.path)
        with open(self.path, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["epoch_s", "power_w", "util_pct", "mem_mib"])
            nxt = time.time()
            while not self._stop.is_set():
                try:
                    p, u, m = self._read()
                    w.writerow([f"{time.time():.3f}", p, u, m])
                    f.flush()
                    self.n += 1
                except Exception as e:               # noqa - logged, sampling goes on
                    self.error = str(e)
                nxt += self.period
                self._stop.wait(max(nxt - time.time(), 0.0))

    def start(self):
        self._read()                                 # fail early if nvidia-smi is not available
        self._thr = threading.Thread(target=self._loop, daemon=True)
        self._thr.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thr:
            self._thr.join(timeout=15)


def energy_joules(ts, pw, t0, t1):
    """Integral of power over [t0, t1] with linear interpolation of the samples (constant outside)."""
    ts, pw = np.asarray(ts, float), np.asarray(pw, float)
    if len(ts) == 0 or t1 <= t0:
        return float("nan")
    inner = ts[(ts > t0) & (ts < t1)]
    grid = np.r_[t0, inner, t1]
    p = np.interp(grid, ts, pw)
    return float(np.sum((p[1:] + p[:-1]) / 2 * np.diff(grid)))


def report(run_dir):
    rows = []
    idle = {}
    mf = os.path.join(run_dir, "manifest.jsonl")
    if os.path.exists(mf):
        for line in open(mf, encoding="utf-8"):
            try:
                m = json.loads(line)
            except Exception:                        # noqa
                continue
            if m.get("event") == "idle_window":
                idle[m["model"]] = (m["t_start"], m["t_end"], m["power_csv"])
    for fp in sorted(glob.glob(os.path.join(run_dir, "*", "*", "*.jsonl"))):
        recs = [json.loads(l) for l in open(fp, encoding="utf-8") if l.strip().endswith("}")]
        if not recs:
            continue
        model, cond = recs[0]["model"], recs[0]["condition"]
        pcsv = os.path.join(run_dir, f"power_{os.path.basename(os.path.dirname(fp))}.csv")
        wall = np.array([r["wall_s"] for r in recs])
        out = dict(model=model, condition=cond, backend=recs[0]["backend"], n_calls=len(recs),
                   wall_s_median=float(np.median(wall)), wall_s_p95=float(np.percentile(wall, 95)),
                   wall_s_mean=float(wall.mean()),
                   eval_tokens_mean=float(np.mean([r.get("eval_count") or 0 for r in recs])),
                   prompt_tokens_mean=float(np.mean([r.get("prompt_eval_count") or 0 for r in recs])))
        if os.path.exists(pcsv):
            p = np.genfromtxt(pcsv, delimiter=",", names=True)
            ts, pw = np.atleast_1d(p["epoch_s"]), np.atleast_1d(p["power_w"])
            e = np.array([energy_joules(ts, pw, r["t_start"], r["t_end"]) for r in recs])
            out.update(energy_j_per_call_mean=float(np.nanmean(e)), energy_j_per_call_median=float(np.nanmedian(e)),
                       mean_power_w_during_calls=float(np.nansum(e) / wall.sum()), n_power_samples=int(len(ts)))
            if model in idle:
                a, b, _ = idle[model]
                sel = (ts >= a) & (ts <= b)
                if sel.any():
                    out["idle_power_w"] = float(pw[sel].mean())
                    out["net_energy_j_per_call_mean"] = float(np.nanmean(e) - out["idle_power_w"] * wall.mean())
        rows.append(out)
    return rows


if __name__ == "__main__":
    rd = sys.argv[1]
    rows = report(rd)
    json.dump(rows, open(os.path.join(rd, "energy_latency.json"), "w", encoding="utf-8"), indent=1)
    for r in rows:
        mock = "  [MOCK - NOT DATA]" if r["backend"] == "mock" else ""
        print(f"{r['model']:22s} {r['condition']:4s} n={r['n_calls']:4d}  wall median {r['wall_s_median']:.3f} s  "
              f"p95 {r['wall_s_p95']:.3f} s  energy/call {r.get('energy_j_per_call_mean', float('nan')):.1f} J  "
              f"idle {r.get('idle_power_w', float('nan')):.1f} W{mock}")
