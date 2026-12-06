"""Generator, sweep grid, seeds and transmitter-side baselines on synthetic and hand-made masks."""
import math

import numpy as np
import pytest

import paths
import channel
import realisations

TEST_SEED = 999000131          # outside every seed range of the study

# p_GB of the feasible family O cells as printed in the design (rows: loss; columns: L_B = 1, 2, 3, 5, 10, 20, 50, 100)
P_GB_O = {
    0.05: [0.03744, 0.01872, 0.01248, 0.00749, 0.00374, 0.00187, 0.00075, 0.00037],
    0.10: [0.09605, 0.04803, 0.03202, 0.01921, 0.00961, 0.00480, 0.00192, 0.00096],
    0.20: [0.23568, 0.11784, 0.07856, 0.04714, 0.02357, 0.01178, 0.00471, 0.00236],
    0.30: [0.41609, 0.20804, 0.13870, 0.08322, 0.04161, 0.02080, 0.00832, 0.00416],
    0.45: [0.81316, 0.40658, 0.27105, 0.16263, 0.08132, 0.04066, 0.01626, 0.00813],
    0.60: [None, 0.75984, 0.50656, 0.30394, 0.15197, 0.07598, 0.03039, 0.01520],
    0.80: [None, None, None, 0.84888, 0.42444, 0.21222, 0.08489, 0.04244],
    0.90: [None, None, None, None, None, 0.52089, 0.20836, 0.10418],
    0.95: [None, None, None, None, None, None, 0.53505, 0.26753],
}
P_GB_P = {0.30: [0.19000, 0.04750, 0.00950], 0.45: [0.58000, 0.14500, 0.02900]}


# ----------------------------------------------------------------------------- T1 generator
@pytest.mark.parametrize("regime", ["burst", "chronic"])
def test_published_seed_reproduces_data_file(regime):
    import datasets
    series, d_file = datasets.load("greenhouse", regime)
    d = channel.simulate(paths.CELLS[f"A-{regime}"], paths.PUBLISHED_SEED)
    assert np.array_equal(d, d_file)


@pytest.mark.parametrize("cell,seed", [("A-burst", 42), ("A-chronic", 42), ("A-burst", 20261118),
                                       ("A-chronic", 20261118), ("O(0.30, 10)", TEST_SEED),
                                       ("P(0.45, 20)", TEST_SEED), ("M(0.60)", TEST_SEED),
                                       ("O(0.95, 100)", TEST_SEED)])
def test_slot_states_bit_for_bit(cell, seed):
    c = paths.CELLS[cell]
    state, L, base = channel.slot_states(paths.N_SLOTS, c["args"], seed)
    assert np.array_equal(base, realisations.simulate_delivery(paths.N_SLOTS, *c["args"], seed=seed))
    lo, hi = c["args"][2], c["args"][3]
    assert np.all((L[state] >= lo) & (L[state] <= hi))
    assert np.all((L[~state] >= 0) & (L[~state] <= 0.03))


def test_bad_sojourn_includes_entry_slot():
    state, _, _ = channel.slot_states(10, (1.0, 1.0, 0.5, 0.5), TEST_SEED)
    assert state[0] and not state[1] and state[2]          # enter at slot 0, leave at slot 1, enter again


# ----------------------------------------------------------------------------- T3 sweep mapping
def test_family_o_table_and_infeasible_set():
    infeasible = []
    for ell, row in P_GB_O.items():
        for lb, want in zip(paths.LB_O, row):
            p_gb, p_bg = paths.gilbert_elliott(ell, lb, paths.E_B_OUTAGE)
            assert p_bg == 1.0 / lb
            if want is None:
                assert p_gb > 1
                infeasible.append((ell, lb))
            else:
                assert round(p_gb, 5) == pytest.approx(want, abs=1e-12)
    assert len(infeasible) == 15
    assert infeasible == [(0.60, 1), (0.80, 1), (0.80, 2), (0.80, 3), (0.90, 1), (0.90, 2), (0.90, 3), (0.90, 5),
                          (0.90, 10), (0.95, 1), (0.95, 2), (0.95, 3), (0.95, 5), (0.95, 10), (0.95, 20)]


def test_family_p_table():
    for ell, row in P_GB_P.items():
        for lb, want in zip(paths.LB_P, row):
            p_gb, _ = paths.gilbert_elliott(ell, lb, paths.E_B_PARTIAL)
            assert round(p_gb, 5) == pytest.approx(want, abs=1e-12)


def test_burst_anchor_lies_in_family_o():
    p_gb, p_bg = paths.gilbert_elliott(0.015 + 0.96995 / 6, 50, paths.E_B_OUTAGE)
    assert abs(p_gb - 0.004) < 1e-12 and p_bg == 0.02
    b = paths.CELLS["A-burst"]
    assert b["args"] == (0.004, 0.02, 0.97, 0.9999)
    assert paths.CELLS["A-chronic"]["args"] == (0.1, 0.005, 0.35, 0.85)


def test_cell_list_and_order():
    ids = paths.CHANNEL_IDS
    assert len(ids) == 72
    assert sum(i.startswith("O(") for i in ids) == 57
    assert sum(i.startswith("P(") for i in ids) == 6 and sum(i.startswith("M(") for i in ids) == 9
    assert ids[0] == "O(0.05, 1)" and ids[1] == "O(0.05, 2)" and ids[56] == "O(0.95, 100)"
    assert ids[57:63] == ["P(0.30, 5)", "P(0.30, 20)", "P(0.30, 100)", "P(0.45, 5)", "P(0.45, 20)", "P(0.45, 100)"]
    assert ids[63] == "M(0.05)" and ids[71] == "M(0.95)"
    order = [paths.CELLS[c]["order"] for c in ids + paths.ANCHOR_IDS]
    assert order == sorted(order) and paths.CELLS["A-chronic"]["order"] == 73
    m = paths.CELLS["M(0.30)"]
    assert m["args"] == (1.0, 0.0, 0.30, 0.30) and m["e_g"] == m["e_b"] == 0.30


def test_family_m_is_bernoulli():
    n, ell = 10 ** 6, 0.30
    d = realisations.simulate_delivery(n, 1.0, 0.0, ell, ell, seed=TEST_SEED)
    x = ~d
    half = 3.29 * math.sqrt(ell * (1 - ell) / n)                  # two-sided 99.9 %
    assert abs(x.mean() - ell) < half
    p_ll, p_ld = x[1:][x[:-1]].mean(), x[1:][~x[:-1]].mean()
    assert abs(p_ll - p_ld) < 2 * 3.29 * math.sqrt(ell * (1 - ell) / (n * min(ell, 1 - ell)))


def test_seeds_and_streams():
    assert paths.SWEEP_SEEDS == [20261119000 + r for r in range(30)]
    assert paths.FRESH_SEEDS[0] == 20261118 and paths.FRESH_SEEDS[-1] == 20261147 and len(paths.FRESH_SEEDS) == 30
    used = {42, 20261117, 20261119, 999000111, 999000112} | set(range(20261118, 20261218)) | set(range(7110001, 7110101))
    assert not used & set(paths.SWEEP_SEEDS) and paths.PILOT_SEED not in used | set(paths.SWEEP_SEEDS)
    n = 50
    assert np.array_equal(channel.copy_uniforms(TEST_SEED, n), np.random.default_rng([TEST_SEED, 101]).random((n, 7)))
    assert np.array_equal(channel.ack_uniforms(TEST_SEED, n), np.random.default_rng([TEST_SEED, 102]).random((n, 8)))
    assert np.array_equal(channel.downlink_uniforms(TEST_SEED, n), np.random.default_rng([TEST_SEED, 103]).random(n))


# ----------------------------------------------------------------------------- T4 baselines
@pytest.mark.parametrize("cell", ["A-chronic", "A-burst", "M(0.60)", "O(0.20, 50)"])
def test_nesting(cell):
    c = paths.CELLS[cell]
    rng = np.random.default_rng(TEST_SEED)
    z = rng.integers(0, 2, (paths.N_SLOTS, 3))
    m = {b: channel.baseline_mask(b, c, TEST_SEED, z=z)["delivered"]
         for b in ("base", "rep2", "rep3", "chg2", "chg3", "conf2", "conf7", "rep3c", "chg3c")}
    le = lambda a, b: bool(np.all(~a | b))
    assert le(m["base"], m["rep2"]) and le(m["rep2"], m["rep3"])
    assert le(m["base"], m["chg2"]) and le(m["chg2"], m["chg3"])
    assert le(m["base"], m["conf2"]) and le(m["conf2"], m["conf7"])
    assert le(m["base"], m["rep3c"]) and le(m["base"], m["chg3c"])
    assert le(m["chg3"], m["rep3"])


def test_erasure_zero_and_one():
    n = 1000
    rng = np.random.default_rng(TEST_SEED)
    base = rng.random(n) > 0.5
    V = rng.random((n, 7))
    d, up = channel.repeated(base, np.zeros(n), V, 3)
    assert d.all() and (up == 3).all()
    d, _ = channel.repeated(base, np.ones(n), V, 3)
    assert np.array_equal(d, base)
    A = rng.random((n, 8))
    d, att, ack_s, _ = channel.confirmed(base, np.ones(n), V, A, 7)
    assert np.array_equal(d, base) and (att == 8).all()


@pytest.mark.parametrize("k", [2, 3])
def test_copy_loss_w1_matches_e_power_k(k):
    n, e = 10 ** 6, 0.6
    rng = np.random.default_rng(TEST_SEED)
    base = rng.random(n) > e
    d, _ = channel.repeated(base, np.full(n, e), rng.random((n, 7)), k)
    p = e ** k
    assert abs((~d).mean() - p) < 3.29 * math.sqrt(p * (1 - p) / n)


def test_copy_loss_correlated_matches_moment():
    n, a, b = 10 ** 6, 0.35, 0.85
    rng = np.random.default_rng(TEST_SEED)
    L = rng.uniform(a, b, n)
    base = rng.random(n) > L
    d, _ = channel.repeated(base, np.full(n, 0.6), rng.random((n, 7)), 3, L=L)
    p = (b ** 4 - a ** 4) / (4 * (b - a))
    assert round(p, 4) == 0.2535
    assert abs((~d).mean() - p) < 3.29 * math.sqrt(p * (1 - p) / n)


def test_confirmed_uplink_hand_cases():
    e = np.full(4, 0.5)
    base = np.array([True, True, False, False])
    V = np.full((4, 7), 0.0)
    V[1, 0] = 0.9                                  # slot 1: attempt 1 delivered
    V[3, 1] = 0.9                                  # slot 3: attempt 2 delivered
    A = np.full((4, 8), 0.0)
    A[0, 0] = 0.9                                  # slot 0: ACK of attempt 0 received -> one attempt
    A[1, 1] = 0.9                                  # slot 1: ACK of attempt 0 lost, ACK of attempt 1 received
    A[3, 2] = 0.9
    d, att, ack_s, ack_r = channel.confirmed(base, e, V, A, 2)
    assert d.tolist() == [True, True, False, True]
    assert att.tolist() == [1, 2, 3, 3]            # slot 2: nothing arrives, N = 2 retransmissions -> 3 attempts
    assert ack_s.tolist() == [1, 2, 0, 1]
    assert ack_r.tolist() == [1, 1, 0, 1]
    d, att, _, _ = channel.confirmed(base, e, V, A, 7)
    assert att.tolist() == [1, 2, 8, 3]


def test_change_triggered_copies_only_on_change():
    z = np.array([[0, 0, 0], [0, 0, 0], [1, 0, 0], [1, 0, 0]])
    ch = channel.token_change(z)
    assert ch.tolist() == [False, False, True, False]               # z_{-1} := z_0: no change at t = 0
    base = np.zeros(4, bool)
    V = np.ones((4, 7))
    d, up = channel.repeated(base, np.full(4, 0.5), V, 3, send_more=ch)
    assert d.tolist() == [False, False, True, False] and up.tolist() == [1, 1, 3, 1]


def test_send_on_delta_rule_and_heartbeat():
    n = 40
    z = np.zeros((n, 3), int)
    z[5:, 0] = 1                                   # change at t = 5
    z[30:, 1] = 1                                  # change at t = 30
    base = np.zeros(n, bool)
    base[[0, 17]] = True
    V = np.zeros((n, 7))
    V[5, 1] = 0.9                                  # copy 2 of the change frame at t = 5 delivered
    frames, dlv = channel.send_on_delta(z, base, np.full(n, 0.5), V, 3)
    assert np.flatnonzero(frames).tolist() == [0, 5, 17, 29, 30]    # heartbeats at 17 (5 + 12) and 29 (17 + 12)
    assert frames[[0, 5, 17, 29, 30]].tolist() == [1, 3, 1, 1, 3]
    assert np.flatnonzero(dlv).tolist() == [0, 5, 17]
    frames1, dlv1 = channel.send_on_delta(z, base, np.full(n, 0.5), V, 1)
    assert frames1[5] == 1 and not dlv1[5]
    tok, any_yet = channel.held_token(z, dlv)
    assert np.array_equal(tok[29], z[17]) and np.array_equal(tok[4], z[0])
    tok, any_yet = channel.held_token(z, np.r_[np.zeros(3, bool), np.ones(n - 3, bool)])
    assert any_yet.tolist()[:4] == [False, False, False, True]
