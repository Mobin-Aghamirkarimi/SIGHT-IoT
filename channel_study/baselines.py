"""baselines.py - transmitter-side baselines (Section VII) and the Class A sensitivity of the deployment (Section III).

Where: (i) the two published simulated regimes on the published realization (seed 42) and the fresh seeds
20261118-20261147; (ii) the sweep cells M(0.30), M(0.60), M(0.80), M(0.90), O(0.60, 3), O(0.30, 10), O(0.20, 50) on the
sweep seeds.  Each repetition / change-triggered / confirmed baseline mask is rebuilt like any other mask (estimator and
knowledge base from its delivered rows: the baseline combined with the belief gate).  Send-on-delta and the token-only
reference need no rebuild.  The no-remedy rows of (ii) are those of the sweep.
"""
import numpy as np

import paths
import airtime
import channel
import evaluate

BLOCK_BASE, BLOCK_REMEDY, BLOCK_SOD = "anchor_base", "remedy", "sod"


# ----------------------------------------------------------------------------- per-realization workers
def transmission_fields(uplinks_mean, uplinks_max, acks_mean, acks_max, delivery_whole, delivery_pool):
    out = dict(uplinks_mean=uplinks_mean, uplinks_max=uplinks_max, acks_mean=acks_mean, acks_max=acks_max,
               delivery_whole=delivery_whole, delivery_pool=delivery_pool)
    for sf in airtime.SFS:
        a = airtime.per_day_s(uplinks_mean, airtime.UPLINK_BYTES, sf)
        out[f"airtime_sf{sf}"] = a
        out[f"daily_ok_sf{sf}"] = int(a <= airtime.DAILY_BUDGET_S)
        out[f"ack_airtime_sf{sf}"] = airtime.per_day_s(acks_mean, airtime.ACK_BYTES, sf, crc=False)
    return out


def _transmissions(m):
    up, ack, d = m["uplinks"], m["acks_sent"], m["delivered"]
    return transmission_fields(float(up.mean()), int(up.max()), float(ack.mean()), int(ack.max()),
                               float(d.mean()), float(d[paths.KB_SLOTS:].mean()))


def remedy_one(cell_id, seed, name):
    """One baseline mask (name in rep2 ... conf7, rep3c, chg3c), rebuilt and evaluated."""
    c = paths.CELLS[cell_id]
    z = None
    if name.startswith("chg"):
        z, _ = evaluate.node_token(channel.simulate(c, seed))
    m = channel.baseline_mask(name, c, seed, z=z)
    out = evaluate.evaluate(m["delivered"])
    out.update(_transmissions(m))
    out.update(cell=cell_id, family=c["family"], seed=seed, variant=name, order=c["order"])
    return out


def hold_last_command(cmd, a0, y):
    """Wrong state per slot when every actuator keeps its last issued command (-1 = no command; initial state a0)."""
    t = np.arange(len(cmd))[:, None]
    last = np.maximum.accumulate(np.where(cmd >= 0, t, -1), axis=0)
    a = np.where(last >= 0, np.take_along_axis(cmd, np.maximum(last, 0), axis=0), a0[None, :])
    return np.any(a != y, axis=1)


def class_a(cell, seed, A):
    """Deployment sensitivity: actuators at the controller site (sequential accounting) and behind a Class A device at the
    node; A = per-slot arrays of the base build."""
    return local_bus_rows(A) + node_rows(cell, seed, A)


def local_bus_rows(A):
    """Actuators at the controller site: each actuator keeps the last command issued to it."""
    y = A["y_pool"]
    a0 = A["y_all"][paths.KB_SLOTS - 1]
    rows = []
    gate = A["gate"]
    for name, cmd in (("local bus, 5-NN vote, ungated", A["vote"]),
                      ("local bus, 5-NN vote, gated", np.where(gate[:, None], -1, A["vote"])),
                      ("local bus, tree, ungated", A["tree"]),
                      ("local bus, tree, gated", np.where(gate[:, None], -1, A["tree"]))):
        rows.append(dict(config=name, state_error=float(hold_last_command(cmd, a0, y).mean()),
                         command_share=float(np.any(cmd >= 0, axis=1).mean()), downlinks_per_day=0.0))
    return rows


def node_rows(cell, seed, A):
    """Actuators behind a Class A device at the node (a command arrives only in a downlink after a delivered uplink,
    erased with the uplink's probability in that slot) and the tree on the node."""
    n_pool = paths.N_SLOTS - paths.KB_SLOTS
    y, d_all = A["y_pool"], A["d"]
    a0 = A["y_all"][paths.KB_SLOTS - 1]
    rows = []
    state, _, base = channel.slot_states(paths.N_SLOTS, cell["args"], seed)
    assert np.array_equal(base, d_all), "slot states do not reproduce the mask"
    e = channel.erasure(cell, state)
    w = channel.downlink_uniforms(seed)
    dl = (d_all & (w > e))[paths.KB_SLOTS:]
    z_pool = A["z"][paths.KB_SLOTS:]
    for name, cmd in (("Class A at the node, 5-NN vote", A["vote"]), ("Class A at the node, tree", z_pool)):
        cmd_dl = np.where(dl[:, None], cmd, -1)
        rows.append(dict(config=name, state_error=float(hold_last_command(cmd_dl, a0, y).mean()),
                         command_share=float(dl.mean()), downlinks_per_day=float(d_all[paths.KB_SLOTS:].sum() / (n_pool / paths.SLOTS_PER_DAY))))
    rows.append(dict(config="tree on the node", state_error=float(np.any(z_pool != y, axis=1).mean()),
                     command_share=1.0, downlinks_per_day=0.0))
    return rows


def anchor_base_one(cell_id, seed):
    """No-remedy build of an anchor realization, with the Class A sensitivity on the same build."""
    c = paths.CELLS[cell_id]
    m = channel.baseline_mask("base", c, seed)
    out, A = evaluate.evaluate(m["delivered"], arrays=True)
    out.update(_transmissions(m))
    out.update(cell=cell_id, family=c["family"], seed=seed, variant="base", order=c["order"])
    ca = [] if A is None else [dict(r, cell=cell_id, seed=seed, order=c["order"]) for r in class_a(c, seed, A)]
    return dict(row=out, class_a=ca)


def sod_one(cell_id, seed):
    """Send-on-delta (B-sod1, B-sod3) and one token frame per slot (mode Tok); no rebuild."""
    c = paths.CELLS[cell_id]
    state, _, base = channel.slot_states(paths.N_SLOTS, c["args"], seed)
    e = channel.erasure(c, state)
    V = channel.copy_uniforms(seed)
    z, y = evaluate.node_token(base)
    rows = []
    for name in ("tok", "sod1", "sod3"):
        if name == "tok":
            frames, dlv = np.ones(paths.N_SLOTS, int), base
        else:
            frames, dlv = channel.send_on_delta(z, base, e, V, 1 if name == "sod1" else 3)
        tok, any_yet = channel.held_token(z, dlv)
        P = slice(paths.KB_SLOTS, None)
        wrong = np.any(tok[P] != y[P], axis=1) | ~any_yet[P]
        r = dict(cell=cell_id, family=c["family"], seed=seed, variant=name, order=c["order"],
                 har_token=float(wrong.mean()), frames_mean=float(frames.mean()), frames_max=int(frames.max()),
                 delivery_whole=float(dlv.mean()), delivery_pool=float(dlv[P].mean()))
        for sf in airtime.SFS:
            r[f"airtime_sf{sf}"] = airtime.per_day_s(r["frames_mean"], airtime.TOKEN_BYTES, sf)
            r[f"daily_ok_sf{sf}"] = int(r[f"airtime_sf{sf}"] <= airtime.DAILY_BUDGET_S)
        rows.append(r)
    return rows


# ----------------------------------------------------------------------------- task lists
def anchor_seeds():
    return [paths.PUBLISHED_SEED] + paths.FRESH_SEEDS


def subset_after_cut(cut):
    steps = cut.get("steps", [])
    drop = {"O(0.30, 10)"} if "ii-a" in steps else set()
    if "ii-b" in steps:
        drop.add("O(0.60, 3)")
    return [c for c in paths.SUBSET_IDS if c not in drop]


def remedy_tasks(cut):
    t = []
    for c in paths.ANCHOR_IDS:
        for s in anchor_seeds():
            t += [(f"{c}|{s}|{b}", (c, s, b)) for b in paths.REBUILT_BASELINES]
    t += [(f"A-chronic|{s}|{b}", ("A-chronic", s, b)) for s in anchor_seeds() for b in ("rep3c", "chg3c")]
    sub_b = [b for b in paths.REBUILT_BASELINES if not ("i" in cut.get("steps", []) and b in ("rep2", "chg2"))]
    for c in subset_after_cut(cut):
        t += [(f"{c}|{s}|{b}", (c, s, b)) for s in paths.SWEEP_SEEDS for b in sub_b]
    return t


def base_tasks():
    return [(f"{c}|{s}", (c, s)) for c in paths.ANCHOR_IDS for s in anchor_seeds()]


def sod_tasks(cut):
    t = [(f"{c}|{s}", (c, s)) for c in paths.ANCHOR_IDS for s in anchor_seeds()]
    return t + [(f"{c}|{s}", (c, s)) for c in subset_after_cut(cut) for s in paths.SWEEP_SEEDS]


def measured_airtime_rows(rows):
    out = []
    for r in rows:
        name = r["variant"]
        L = airtime.TOKEN_BYTES if name in ("sod1", "sod3", "tok") else airtime.UPLINK_BYTES
        tx = r.get("frames_mean", r.get("uplinks_mean"))
        for sf in airtime.SFS:
            out.append(dict(kind="measured", name=paths.LABEL[name], cell=r["cell"], seed=r["seed"], sf=sf, bytes=L,
                            crc=1, toa_ms=airtime.toa_ms(L, sf), k_max=paths.K_MAX.get(name.rstrip("c"), None),
                            per_slot_feasible=int(airtime.slot_feasible(paths.K_MAX[name.rstrip("c")], L, sf)),
                            mean_tx_per_slot=tx, airtime_s_per_day=r[f"airtime_sf{sf}"],
                            daily_feasible=r[f"daily_ok_sf{sf}"],
                            share_of_daily_budget_pct=100 * r[f"airtime_sf{sf}"] / airtime.DAILY_BUDGET_S,
                            order=r["order"]))
    return out


def run(cut, sweep_rows, workers=4):
    base = paths.run_tasks(BLOCK_BASE, anchor_base_one, base_tasks(), workers)
    rem = paths.run_tasks(BLOCK_REMEDY, remedy_one, remedy_tasks(cut), workers)
    sod = paths.run_tasks(BLOCK_SOD, sod_one, sod_tasks(cut), workers)
    rows = [v["row"] for v in base.values()] + list(rem.values())
    subset = set(subset_after_cut(cut))
    for r in sweep_rows:                         # no-remedy rows of the subset cells: the sweep builds
        if r["cell"] in subset:
            r = dict(r, variant="base")
            for k in ("ell", "lb"):
                r.pop(k, None)
            r.update(transmission_fields(1.0, 1, 0.0, 0, 1 - r["loss_whole"], 1 - r["loss_pool"]))
            rows.append(r)
    sod_rows = [x for v in sod.values() for x in v]
    class_rows = [x for v in base.values() for x in v["class_a"]]
    paths.write_csv(f"{paths.OUT}/baselines_realizations.csv", rows + sod_rows, sort_keys=["order", "seed", "variant"])
    paths.write_csv(f"{paths.OUT}/classA.csv", class_rows, sort_keys=["order", "seed", "config"])
    air = airtime.frame_rows() + airtime.feasibility_rows() + airtime.context_rows()
    meas = measured_airtime_rows(rows + sod_rows)
    meas.sort(key=lambda r: (r["order"], r["seed"], r["name"], r["sf"]))
    for r in meas:
        r.pop("order")
    paths.write_csv(f"{paths.OUT}/airtime.csv", air + meas)
    return rows, sod_rows, class_rows
