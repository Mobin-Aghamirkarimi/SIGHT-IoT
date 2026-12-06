"""realisations.py - detector and CPU-controller results over many loss realisations (CPU only, no LLM).

    python realisations.py                 # 100 fresh realisations per simulated regime (seeds 20261118 ...)
    python realisations.py --n 10          # fewer, for a quick look
    python realisations.py --out results   # writes <out>/realisations/realisations.json and .md

The LLM runs use one realisation of the simulated channel (the published one, seed 42).  A detector result on
a simulated regime is therefore reported as its distribution over fresh realisations of the same channel:
median and range of the AUC, of the miss at a matched 20 % of held readings, of the flag rate and miss at
c = 0.05, and the number of realisations in which the belief beats each comparator.  The published realisation
is shown as one marked row with its percentile.  The CPU controllers (5-NN, control-law tree, references) are
reported the same way under both accountings (HAR and HAR-hold).

Channel: two states, normal and degraded.  Each slot the chain enters the degraded state with probability
p_enter and leaves it with probability p_exit; the loss probability of a slot is uniform in
[loss_low, loss_high] when degraded and uniform in [0, 0.03] when normal; the slot is delivered if a uniform
draw exceeds it.  Parameters per regime: data/d1_series/<regime>/network_sim_params.json.  With seed 42
the generator reproduces the delivery pattern of the data file exactly (checked at every start and in the tests).

For every realisation the whole estimator is rebuilt from the delivered rows of the knowledge-base period
(trees, variances, selection of the two constants, calibration); nothing is carried over from another one.
"""
import config as C            # first import: stops with a plain message on a Python that is too old

import argparse
import json
import os
import time

import numpy as np

FIRST_SEED = 20261118
PUBLISHED_SEED = 42
SIMULATED = [("greenhouse", "burst"), ("greenhouse", "chronic")]


def channel_params(regime):
    fp = os.path.join(C.REPO, "data", "d1_series", regime, "network_sim_params.json")
    with open(fp, encoding="utf-8") as f:
        p = json.load(f)
    return p["p_enter_degraded"], p["p_exit_degraded"], p["loss_low"], p["loss_high"]


def simulate_delivery(n, p_enter, p_exit, loss_low, loss_high, seed):
    """Delivery indicator of n slots.  The order of the random draws is that of the original simulation."""
    rng = np.random.default_rng(seed)
    state = np.zeros(n, dtype=int)
    current = 0
    for i in range(n):
        if current == 0 and rng.random() < p_enter:
            current = 1
        elif current == 1 and rng.random() < p_exit:
            current = 0
        state[i] = current
    degraded = state == 1
    loss = np.where(degraded, rng.uniform(loss_low, loss_high, size=n), rng.uniform(0.0, 0.03, size=n))
    return rng.random(n) > loss


def one_realisation(dataset, regime, delivery=None):
    """All figures of one realisation (delivery=None: the published one, from the data file)."""
    import estimator as est
    import prepare
    import score as S
    df, _, _, X = prepare.build(dataset, regime, verbose=False, write=False, parts=True, delivery=delivery)
    s, E, P = X["s"], X["E"], X["P"]
    keys = X["series"].actuator_keys
    held = df["k"].to_numpy() > 0
    st = df["stratum"].to_numpy()
    isS = (st == "S")[held]
    out = dict(loss_rate_pool=float(held.mean()), n_held=int(held.sum()), n_S=int(isS.sum()), pi_S=float((st == "S").mean()),
               h=E["h"], f=E["f"], calibration_difference=est.calibration_check(E)["difference"])
    if isS.sum() == 0 or (~isS).sum() == 0:
        return out
    k = df["k"].to_numpy(float)[held]
    vol, v0 = est.e2_volatility(s)
    scores = {"belief": df["r"].to_numpy(float)[held], "age gate": k,
              "E2": est.e2_score(E, vol, v0, s["k"])[0][P][held], "E7": est.e7_scores(s, E)[P][held]}
    for name, sc in scores.items():
        out[f"AUC {name}"] = S.auc_ties(sc, isS)
        out[f"miss at 20% {name}"] = float(S.curve_miss_at(sc, isS, 0.20))
    fl = df["g"].to_numpy(float)[held] >= C.C_PRIMARY
    out["flag at c=0.05, % of held"] = float(fl.mean())
    out["miss at c=0.05"] = float(1 - fl[isS].mean())
    # ---- CPU controllers on the whole pool, both accountings
    y = s["y"][P]
    hold = s["y"][s["Uc"]][P]
    idx = np.where(s["d"], np.arange(s["n"]), -1)
    last_before = np.r_[-1, np.maximum.accumulate(idx)[:-1]]
    prev = s["y"][np.maximum(last_before, 0)][P]
    keep = np.where(held[:, None], hold, prev)
    g = df["flag_c005"].to_numpy(bool)
    votes = np.column_stack([df["votes_" + a].to_numpy(int) for a in keys])
    tree = np.column_stack([(df["tree_" + a] == "ON").to_numpy().astype(int) for a in keys])
    maj = (votes * 2 > C.K_NEIGHBOURS).astype(int)
    ctrl = {"REF-Hold": hold, "REF-Prev": prev, "5-NN majority, gated": S.apply_gate(maj, g), "5-NN majority, ungated": maj,
            "control-law tree, gated": S.apply_gate(tree, g), "control-law tree, ungated": tree}
    for name, cmd in ctrl.items():
        o = S.row_outcomes(cmd, y, keep)
        out[f"HAR {name}"] = float(o["wrong"].mean())
        out[f"HAR-hold {name}"] = float(o["wrong_hold"].mean())
        out[f"AV {name}"] = float(1 - o["nocmd"].mean())
    return out


WINS = [("AUC", "age gate", +1), ("AUC", "E2", +1), ("AUC", "E7", +1),
        ("miss at 20%", "age gate", -1), ("miss at 20%", "E2", -1), ("miss at 20%", "E7", -1)]


def summarise(published, reals):
    """Median, range and quartiles of every figure over the realisations; position of the published one;
    number of realisations in which the belief beats each comparator (higher AUC, lower miss)."""
    ok = [o for o in reals if "AUC belief" in o]
    summ = {}
    for key in [k for k in published if k not in ("h", "f")]:
        v = np.array([o[key] for o in ok if key in o], float)
        if len(v) == 0:
            continue
        pv = published.get(key)
        summ[key] = dict(published=pv, median=float(np.median(v)), min=float(v.min()), max=float(v.max()),
                         q25=float(np.percentile(v, 25)), q75=float(np.percentile(v, 75)),
                         published_percentile=(None if pv is None else float(100 * (v <= pv).mean())))
    wins = {}
    for q, other, sign in WINS:
        d = np.array([o[f"{q} belief"] - o[f"{q} {other}"] for o in ok])
        wins[f"{q}: belief better than {other}"] = dict(count=int((sign * d > 0).sum()), of=len(ok), median_difference=float(np.median(d)),
                                                        min_difference=float(d.min()), max_difference=float(d.max()))
    sel = {}
    for o in ok:
        sel[f"({o['h']}, {o['f']})"] = sel.get(f"({o['h']}, {o['f']})", 0) + 1
    return dict(n_realisations=len(reals), n_evaluated=len(ok), summary=summ, wins=wins, selected_constants=sel,
                calibration_check_fails=int(sum(abs(o["calibration_difference"]) > 0.03 for o in ok)))


def run(n_real, cells=SIMULATED, progress=True):
    import datasets
    res = {}
    for (ds, rg) in cells:
        series, d_file = datasets.load(ds, rg)
        args = channel_params(rg)
        same = bool(np.array_equal(simulate_delivery(series.n, *args, seed=PUBLISHED_SEED), d_file))
        if not same:
            raise SystemExit(f"{ds}/{rg}: the generator with seed {PUBLISHED_SEED} does not reproduce the delivery pattern "
                             f"of the data file. Nothing was computed.")
        published = one_realisation(ds, rg)
        reals, t0 = [], time.time()
        for i in range(n_real):
            seed = FIRST_SEED + i
            try:
                o = one_realisation(ds, rg, simulate_delivery(series.n, *args, seed=seed))
            except AssertionError as e:              # e.g. a pool slot before any delivery: reported, not hidden
                o = dict(error=repr(e))
            o["seed"] = seed
            reals.append(o)
            if progress and (i + 1) % 10 == 0:
                el = time.time() - t0
                print(f"  {ds}/{rg}: {i + 1}/{n_real} realisations, {el / (i + 1):.1f} s each, "
                      f"about {el / (i + 1) * (n_real - i - 1) / 60:.1f} min left", flush=True)
        res[f"{ds}/{rg}"] = dict(channel=dict(zip(("p_enter", "p_exit", "loss_low", "loss_high"), args)),
                                 seed_42_reproduces_the_data_file=same, published=published,
                                 seeds=[FIRST_SEED, FIRST_SEED + n_real - 1], **summarise(published, reals), realisations=reals)
    return res


def to_markdown(res):
    L = ["# Detector and CPU controllers over loss realisations (CPU only; no LLM answer is involved)", ""]
    for cell, r in res.items():
        L += [f"## {cell}", "",
              f"{r['n_evaluated']} of {r['n_realisations']} fresh realisations (seeds {r['seeds'][0]} to {r['seeds'][1]}); "
              f"channel {r['channel']}. Seed {PUBLISHED_SEED} reproduces the published delivery pattern: "
              f"{r['seed_42_reproduces_the_data_file']}. Selected constants (h, f): {r['selected_constants']}. "
              f"Calibration check above 0.03 in {r['calibration_check_fails']} realisation(s).", "",
              "| Quantity | median | range | quartiles | published realisation (percentile) |", "|---|---|---|---|---|"]
        for key, q in r["summary"].items():
            pct = key.startswith(("miss", "HAR", "AV", "flag", "loss", "pi_"))
            f = (lambda v: f"{100 * v:.2f} %") if pct else (lambda v: f"{v:.4f}")
            pub = "n/a" if q["published"] is None else f"{f(q['published'])} ({q['published_percentile']:.0f})"
            L.append(f"| {key} | {f(q['median'])} | {f(q['min'])} to {f(q['max'])} | {f(q['q25'])} to {f(q['q75'])} | {pub} |")
        L += ["", "Belief against each comparator:", ""]
        for key, w in r["wins"].items():
            L.append(f"- {key}: {w['count']} of {w['of']} realisations (difference: median {w['median_difference']:+.4f}, "
                     f"range {w['min_difference']:+.4f} to {w['max_difference']:+.4f})")
        L.append("")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100, help="number of fresh realisations per regime")
    ap.add_argument("--out", default=C.OUT_DIR)
    a = ap.parse_args()
    res = run(a.n)
    sd = os.path.join(a.out, "realisations")
    os.makedirs(sd, exist_ok=True)
    with open(os.path.join(sd, "realisations.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    md = to_markdown(res)
    with open(os.path.join(sd, "realisations.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
