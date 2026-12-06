import hashlib
import json
import os

import numpy as np
import pandas as pd
import pytest

import config as C
import prepare


@pytest.mark.parametrize("regime", ["burst", "chronic"])
def test_rebuild_is_byte_identical_to_shipped_work_order(built, shipped, regime):
    fresh = prepare.file_sha(os.path.join(built["_dir"], f"workorder_greenhouse_{regime}.csv"))
    meta = json.load(open(C.meta_path("greenhouse", regime)))
    ship = prepare.file_sha(C.work_path("greenhouse", regime))
    assert fresh == ship == meta["workorder_sha256"]


@pytest.mark.parametrize("regime", ["burst", "chronic"])
def test_sample_design(built, regime):
    df, wo, meta = built[regime]
    N = meta["N_h"]
    for name, (n, n_v) in C.SAMPLES.items():
        s = df[df["in_" + name] == 1]
        assert len(s) == n
        assert (s["stratum"] == "S").sum() == N["S"]                 # all S rows
        assert (s["stratum"] == "V").sum() == n_v
        assert (s["stratum"] == "F").sum() == n - N["S"] - n_v
        for h in "FVS":                                              # weights N_h / n_h
            assert s.loc[s["stratum"] == h, "w_" + name].sum() == pytest.approx(N[h])
        # C4: the permuted flag is a permutation of the flag over the sampled rows
        assert sorted(s["permflag_" + name]) == sorted(s["flag_c005"])
        assert (s["permflag_" + name].to_numpy() != s["flag_c005"].to_numpy()).any()
    assert ((df["in_n1500"] == 1) <= (df["in_n2400"] == 1)).all()    # nested
    for name, size in C.SUBSAMPLES.items():
        assert (df["in_" + name] == 1).sum() == size
        assert ((df["in_" + name] == 1) <= (df["in_n1500"] == 1)).all()
    assert len(wo) == 2400 and wo["row_uid"].is_unique


def test_draw_is_reproducible_and_seeded(built):
    df = built["chronic"][0]
    args = ("greenhouse", "chronic", df["row_uid"].to_numpy(), df["stratum"].to_numpy(), df["episode"].to_numpy(),
            df["flag_c005"].to_numpy())
    a, _, _ = prepare.draw_samples(*args)
    b, _, _ = prepare.draw_samples(*args)
    for name in a:
        assert np.array_equal(a[name]["member"], b[name]["member"])
    assert np.array_equal(a["n2400"]["member"], df["in_n2400"].to_numpy() == 1)
    old = C.SEED
    C.SEED = old + 1
    try:
        c, _, _ = prepare.draw_samples(*args)
    finally:
        C.SEED = old
    assert not np.array_equal(a["n2400"]["member"], c["n2400"]["member"])


def test_s_cap_is_a_simple_random_sample_with_weight_N_over_cap(built, monkeypatch):
    df = built["chronic"][0]
    monkeypatch.setattr(C, "S_CAP", 100)
    args = ("greenhouse", "chronic", df["row_uid"].to_numpy(), df["stratum"].to_numpy(),
            df["episode"].to_numpy(), df["flag_c005"].to_numpy())
    smp, N, info = prepare.draw_samples(*args)
    isS = (df["stratum"] == "S").to_numpy()
    for name in ("n1500", "n2400"):
        m = smp[name]["member"]
        assert info["S_cap_applied"] and (m & isS).sum() == 100 and m.sum() == {"n1500": 1500, "n2400": 2400}[name]
        assert np.allclose(smp[name]["w"][m & isS], N["S"] / 100) and smp[name]["w"][m].sum() == pytest.approx(len(df))
    assert np.array_equal(smp["n1500"]["member"] & isS, smp["n2400"]["member"] & isS)        # the same S rows in both
    again, _, _ = prepare.draw_samples(*args)
    assert np.array_equal(again["n1500"]["member"], smp["n1500"]["member"])                  # seeded
    # the chosen rows are not whole episodes (it is a sample of rows, not of clusters)
    eps = set(df["episode"][smp["n1500"]["member"] & isS])
    assert (df["episode"].isin(eps).to_numpy() & isS).sum() > 100


def test_call_counts_match_run_table(shipped):
    got = {r["run"]: r for r in prepare.call_counts(None)}
    for run in ["G-0", "G-1", "G-2", "G-5", "G-6", "G-6r", "G-7", "G-8"]:
        assert got[run]["calls"] == C.RUNS[run]["expected_calls"], run
    assert got["G-X"]["calls"] == C.RUNS["G-X"]["expected_calls"] == 38592 == (1190 + 1226 + 800) * 3 * 4
    import cells_extra as CX                 # config.py's plan of the runs that the later run table changes
    core = sum(CX.CONFIG_RUNS.get(r, C.RUNS[r])["expected_calls"] for r in C.PRIORITY if r not in ("G-8", "G-6r", "G-X"))
    assert core == 178100                    # G-1 69,600 and G-7 4,500


def test_token_and_neighbours_columns(built):
    df, wo, meta = built["burst"]
    # the held token equals the tree decision on the held value (same trees, same input)
    for k in meta["actuator_keys"]:
        assert (wo["tok_" + k] == wo["tree_" + k]).all()
    nb = json.loads(wo["neighbours"].iloc[5])
    assert len(nb) == 5 and all(c["slot"] < meta["kb_n"] for c in nb)
    # every retrieved case is a delivered knowledge-base slot
    import datasets
    _, d = datasets.load("greenhouse", "burst")
    for cell in wo["nb_slots"].head(300):
        assert all(d[s] for s in json.loads(cell))
    # ... and none of them is a pool slot (no evaluation row enters the knowledge base)
    assert max(max(json.loads(c)) for c in wo["nb_slots"]) < meta["kb_n"]
