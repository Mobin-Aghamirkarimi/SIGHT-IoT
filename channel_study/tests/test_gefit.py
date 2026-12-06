"""Channel fits: closed forms, the forward-backward recursion, EM recovery on simulated masks, classification."""
import math

import numpy as np
import pytest

import paths
import channel
import gefit
import common as rl_common
import realisations

FIT_SEEDS = [999000141 + i for i in range(10)]   # outside every seed range of the study


def ge_mask(n, p_gb, p_bg, e_g, e_b, seed):
    rng = np.random.default_rng(seed)
    s, x = 0, np.zeros(n, bool)
    u, v = rng.random(n), rng.random(n)
    for t in range(n):
        if t:
            s = int(u[t] < p_gb) if s == 0 else int(not (u[t] < p_bg))
        x[t] = v[t] < (e_b if s else e_g)
    return ~x


def naive(x, pi, A, e):
    """Slot-by-slot scaled forward-backward (reference)."""
    n = len(x)
    b = np.where(x[:, None] == 1, e[None, :], 1 - e[None, :])
    al = np.zeros((n, 2))
    c = np.zeros(n)
    a = pi * b[0]
    c[0] = a.sum()
    al[0] = a / c[0]
    for t in range(1, n):
        a = (al[t - 1] @ A) * b[t]
        c[t] = a.sum()
        al[t] = a / c[t]
    be = np.ones((n, 2))
    for t in range(n - 2, -1, -1):
        be[t] = A @ (b[t + 1] * be[t + 1]) / c[t + 1]
    g = al * be
    return np.log(c).sum(), g / g.sum(axis=1, keepdims=True)


def test_bernoulli_and_gilbert_closed_forms():
    d = channel.simulate(paths.CELLS["A-chronic"], FIT_SEEDS[0])
    o = rl_common.outage_stats(d)
    g = gefit.gilbert_fit(d)
    assert g["p_loss_after_loss"] == pytest.approx(o["p_loss_after_loss"] / 100, abs=1e-14)
    assert g["p_loss_after_delivery"] == pytest.approx(o["p_loss_after_ok"] / 100, abs=1e-14)
    b = gefit.bernoulli_fit(d)
    x = ~d
    assert b["p"] == x.mean() and b["loglik"] == pytest.approx(x.sum() * math.log(b["p"])
                                                              + (~x).sum() * math.log(1 - b["p"]))
    assert g["loglik"] >= b["loglik"] - 1e-6
    assert b["bic"] == pytest.approx(math.log(len(d)) - 2 * b["loglik"])


def test_forward_backward_equals_slot_by_slot():
    rng = np.random.default_rng(FIT_SEEDS[1])
    x = (rng.random(997) < 0.4).astype(int)
    pi = np.array([0.3, 0.7])
    A = np.array([[0.9, 0.1], [0.2, 0.8]])
    e = np.array([0.1, 0.7])
    ll, gamma, _ = gefit.e_step(x, pi[None], A[None], e[None], block=31)
    ll0, g0 = naive(x, pi, A, e)
    assert ll[0] == pytest.approx(ll0, rel=1e-12)
    assert np.allclose(gamma[0], g0, atol=1e-12)


def test_em_recovers_known_parameters():
    true = dict(p_gb=0.02, p_bg=0.1, e_g=0.05, e_b=0.8)
    d = ge_mask(200_000, **true, seed=FIT_SEEDS[2])
    f = gefit.ge_fit_em(d)
    assert f["p_gb"] == pytest.approx(true["p_gb"], rel=0.15)
    assert f["p_bg"] == pytest.approx(true["p_bg"], rel=0.15)
    assert f["e_g"] == pytest.approx(true["e_g"], abs=0.01) and f["e_b"] == pytest.approx(true["e_b"], abs=0.03)
    assert f["e_b"] > f["e_g"] and f["k"] == 4


@pytest.mark.parametrize("regime", ["burst", "chronic"])
def test_em_on_simulated_regime_masks(regime):
    c = paths.CELLS[f"A-{regime}"]
    for seed in FIT_SEEDS:
        d = realisations.simulate_delivery(paths.N_SLOTS, *c["args"], seed=seed)
        f = gefit.ge_fit_em(d)
        assert abs(f["stationary_loss"] - (1 - d.mean())) < 0.01
        assert f["loglik"] >= gefit.loglik(d, c["args"][0], c["args"][1], c["e_g"], c["e_b"]) - 1e-6
        assert f["start"] == int(np.argmax([s["loglik"] for s in f["starts"]]))


def test_em_start_order_and_labels():
    s = gefit.STARTS
    assert [(x["p_gb"], x["p_bg"], x["e_g"], x["e_b"]) for x in s[:3]] == [(0.01, 0.05, 0.05, 0.9),
                                                                           (0.01, 0.05, 0.3, 0.95),
                                                                           (0.01, 0.5, 0.05, 0.9)]
    assert len(s) == 8 and s[4]["p_gb"] == 0.1
    swapped = [dict(p_gb=0.1, p_bg=0.02, e_g=0.8, e_b=0.05)]
    d = ge_mask(50_000, 0.02, 0.1, 0.05, 0.8, FIT_SEEDS[3])
    f = gefit.ge_fit_em(d, starts=swapped)
    assert f["e_b"] > f["e_g"] and f["p_bg"] > f["p_gb"]


def test_memoryless_and_nearest_cell():
    assert gefit.memoryless(0.70, 0.56) and not gefit.memoryless(0.70, 0.54) and not gefit.memoryless(0.30, 0.10)
    assert gefit.nearest_cell(0.62, True) == "M(0.60)"
    assert gefit.nearest_cell(0.99, True) == "M(0.95)"
    assert gefit.nearest_cell(None, False, 0.177, 50.0, 0.98) in ("O(0.20, 50)", "O(0.10, 50)")
    assert gefit.nearest_cell(None, False, 0.20, 50.0, 0.98495) == "O(0.20, 50)"
    assert gefit.nearest_cell(None, False, 0.45, 100.0, 0.60) == "P(0.45, 100)"
    assert gefit.nearest_cell(None, False, 0.45, 100.0, 0.98495, cells=["P(0.45, 100)", "M(0.45)"]) == "P(0.45, 100)"
    # ties: the first smallest distance wins (cells are taken in the cell order, family M by loss)
    assert gefit.first_min([3.0, 1.0, 1.0, 2.0]) == 1 and gefit.first_min([1.0, 1.0]) == 0
    g = gefit.outside_grid(0.97, False, 150.0)
    assert g == dict(outside_grid=True, sojourn_outside_grid=True)
    assert gefit.outside_grid(0.90, True, 150.0) == dict(outside_grid=False, sojourn_outside_grid=False)


def test_nearest_cell_exact_tie_goes_to_the_lower_loss():
    from fractions import Fraction
    tie = Fraction(19_908, 37_920)                          # 0.525, midway between M(0.45) and M(0.60)
    assert tie == Fraction(21, 40)
    assert gefit.nearest_cell(tie, True) == "M(0.45)"
    assert gefit.nearest_cell(19_908 / 37_920, True) == "M(0.45)"       # float input read as its decimal
    assert gefit.nearest_cell(Fraction(19_909, 37_920), True) == "M(0.60)"
    assert gefit.nearest_cell(Fraction(19_907, 37_920), True) == "M(0.45)"
    assert gefit.nearest_cell(Fraction(3, 40), True) == "M(0.05)"      # 0.075: between 0.05 and 0.10
    assert gefit.nearest_cell(0.075, True, cells=["M(0.10)", "M(0.05)"]) == "M(0.05)"
