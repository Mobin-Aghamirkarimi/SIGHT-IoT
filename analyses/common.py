"""Shared code of the additional analyses.

Everything here is computed on the CPU from the D1 series in data/d1_series/ and the seeds below.
The data loading, the loss-channel generator, the estimator and the evaluation measures are imported unchanged
from the release package in ../runner (read only; nothing is written there).

One realisation of the loss process = one delivery pattern of the simulated channel.  For every realisation the
whole estimator is rebuilt from the delivered rows of the knowledge-base period (trees, variances, selection of the
two constants, calibration), exactly as in runner/realisations.py.
"""
import os
import sys
import warnings

sys.dont_write_bytecode = True           # keep the package directory untouched

# Three of the 13 E7 features (the margins of N, P and K) are constant on the pairs; their variance can come out
# as a tiny negative number in the scaler, which prints a harmless warning.  The scaler leaves such columns as they are.
warnings.filterwarnings("ignore", message="invalid value encountered in sqrt", category=RuntimeWarning)

HERE = os.path.dirname(os.path.abspath(__file__))
RUNNER = os.path.abspath(os.path.join(HERE, "..", "runner"))
if RUNNER not in sys.path:
    sys.path.insert(0, RUNNER)

from decimal import ROUND_HALF_UP, Decimal  # noqa: E402

import numpy as np  # noqa: E402

import config as C  # noqa: E402,F401  (first import: checks the Python version)
import realisations as R  # noqa: E402

DATASET = "greenhouse"                   # dataset D1
REGIMES = ("burst", "chronic")

# Seeds of the fresh realisations.
#   FIRST_SET:  the 100 realisations of runner/realisations.py and of the 100-realisation table (20261118 ...)
#   SECOND_SET: 100 more, used together with the first set wherever the text says "200 fresh realizations"
FIRST_SET = [R.FIRST_SEED + i for i in range(100)]            # 20261118 .. 20261217
SECOND_SET = [7110001 + i for i in range(100)]                # 7110001 .. 7110100
E7_SET = SECOND_SET[:30]                                      # 7110001 .. 7110030 (the 30 realisations of E7)


def delivery_for(regime, seed):
    """Delivery indicator of one realisation; seed None = the published realisation (the data file, seed 42)."""
    if seed is None:
        return None
    import datasets
    series, _ = datasets.load(DATASET, regime)
    return R.simulate_delivery(series.n, *R.channel_params(regime), seed=seed)


def check_published_seed():
    """The generator with seed 42 must reproduce the delivery pattern of the data file."""
    import datasets
    for rg in REGIMES:
        series, d_file = datasets.load(DATASET, rg)
        d = R.simulate_delivery(series.n, *R.channel_params(rg), seed=R.PUBLISHED_SEED)
        if not np.array_equal(d, d_file):
            raise SystemExit(f"{rg}: seed {R.PUBLISHED_SEED} does not reproduce the delivery pattern of the data file.")


def age_times_local_variance(s, E):
    """Age scaled by the local variance (no margin, no tree): k * sum_j s2_j / sigma_g,j^2, summed over the
    signals whose global variance is not zero.  s2_j is the local variance in force (selected half-life and floor)."""
    import estimator as est
    sg2 = E["sg2"]
    vary = sg2 > 1e-9
    k = np.maximum(s["k"], 1).astype(float)[:, None]
    return (k * est.local_s2(s, E)[:, vary] / sg2[vary]).sum(axis=1)


def e7_untransformed(s, E):
    """E7 without the log(1+x) transform: the same 13 features, standardised on the pairs, logistic regression
    (C = 1) trained on the same self-labelled pairs; probability per slot."""
    import estimator as est
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    mdl = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    mdl.fit(est.e7_features(s, E, E["I"], E["M"]), E["outcome"])
    return mdl.predict_proba(est.e7_features(s, E, np.arange(s["n"]), s["k"]))[:, 1]


def evaluate(job):
    """All per-realisation figures used by the analyses.  job = (regime, seed, extras); extras is a set of
    optional detectors to add: 'ablations' (margin alone, age x local variance), 'e7' (E7 with log(1+x)
    features), 'e7_raw' (E7 with untransformed features)."""
    import estimator as est
    import prepare
    import score as S
    regime, seed, extras = job
    df, _, _, X = prepare.build(DATASET, regime, verbose=False, write=False, parts=True,
                                delivery=delivery_for(regime, seed))
    s, E, P = X["s"], X["E"], X["P"]
    held = df["k"].to_numpy() > 0
    st = df["stratum"].to_numpy()
    isS = (st == "S")[held]
    fl = df["g"].to_numpy(float)[held] >= C.C_PRIMARY
    out = dict(regime=regime, seed=seed, h=E["h"], f=E["f"],
               pi_S=100 * float((st == "S").mean()),
               S_episodes=int(len(np.unique(df["episode"].to_numpy()[st == "S"]))),
               flag005_held=100 * float(fl.mean()), miss005=100 * float(1 - fl[isS].mean()))
    scores = {"belief": df["r"].to_numpy(float)[held], "age gate": df["k"].to_numpy(float)[held]}
    if "ablations" in extras:
        scores["margin alone"] = est.margin_only(s, E)[P][held]
        scores["age x local variance"] = age_times_local_variance(s, E)[P][held]
    if "e7" in extras:
        scores["E7"] = est.e7_scores(s, E)[P][held]
    if "e7_raw" in extras:
        scores["E7 untransformed"] = e7_untransformed(s, E)[P][held]
    for name, sc in scores.items():
        out[f"AUC {name}"] = S.auc_ties(sc, isS)
        out[f"miss20 {name}"] = 100 * float(S.curve_miss_at(sc, isS, 0.20))
    return out


def run_jobs(jobs, processes=None):
    from multiprocessing import Pool
    processes = processes or min(4, os.cpu_count() or 1)
    if processes == 1:
        return [evaluate(j) for j in jobs]
    with Pool(processes) as p:
        return p.map(evaluate, jobs, chunksize=1)


def rnd(v, nd):
    """Rounded once from full precision, half up."""
    return str(Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def pct_below(values, ref):
    """Share (%) of the fresh realisations with a strictly smaller value than ref."""
    v = np.asarray(values, float)
    return 100.0 * float((v < ref).mean())
