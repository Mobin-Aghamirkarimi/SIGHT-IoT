"""Scoring on a tiny synthetic example; every expected value below was computed by hand.

Eight readings, three actuators, shares pi_F = 0.5, pi_V = 0.3, pi_S = 0.2.
 row st  true     command          votes(ON of 5)  flag  note
  1  F   1 0 0    1 0 0            5 0 0           0     correct
  2  F   1 0 0    0 0 0            5 0 0           0     wrong on actuator 1; contradicts unanimous cases
  3  F   0 1 0    (invalid)        0 5 0           0     no command; "invalid = wrong" sensitivity
  4  F   0 0 1    0 0 0            0 3 2           0     wrong on actuator 3; cases not unanimous there
  5  V   1 1 0    1 1 0            5 5 0           1     correct, but gated
  6  V   0 0 0    0 ABSTAIN 0      0 0 0           0     correct, 2 of 3 actuators commanded
  7  S   1 0 0    0 0 0            0 0 0           1     wrong, gated away
  8  S   0 1 1    1 1 1            5 5 5           0     wrong; agrees with the unanimous cases
"""
import numpy as np
import pandas as pd
import pytest

import energy
import score as S

st = np.array(list("FFFFVVSS"))
y = np.array([[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 0, 0], [1, 0, 0], [0, 1, 1]])
states = [["ON", "OFF", "OFF"], ["OFF", "OFF", "OFF"], None, ["OFF", "OFF", "OFF"], ["ON", "ON", "OFF"],
          ["OFF", "ABSTAIN", "OFF"], ["OFF", "OFF", "OFF"], ["ON", "ON", "ON"]]
votes = np.array([[5, 0, 0], [5, 0, 0], [0, 5, 0], [0, 3, 2], [5, 5, 0], [0, 0, 0], [0, 0, 0], [5, 5, 5]])
flag = np.array([0, 0, 0, 0, 1, 0, 1, 0], bool)
invalid = np.array([0, 0, 1, 0, 0, 0, 0, 0], bool)
shares = {"F": 0.5, "V": 0.3, "S": 0.2}
cmd = S.to_cmd(states, 3)
A = pytest.approx


def test_raw():
    m = S.metrics(cmd, y, st, shares, invalid)
    assert (m["H_F"], m["H_V"], m["H_S"]) == (0.5, 0.0, 1.0)
    assert m["HAR"] == A(0.45)
    assert m["AV"] == A(0.875)
    assert m["AVa"] == A(0.825)
    assert m["HAR_invalid_as_wrong"] == A(0.575)


def test_gate():
    g = S.apply_gate(cmd, flag)
    m = S.metrics(g, y, st, shares, invalid, flag)
    assert (m["H_F"], m["H_V"], m["H_S"]) == (0.5, 0.0, 0.5)
    assert m["HAR"] == A(0.35) and m["AV"] == A(0.625) and m["AVa"] == A(0.575)
    assert m["HAR_invalid_as_wrong"] == A(0.475)


def test_ecc_a_and_ecc_r():
    g = S.apply_gate(cmd, flag)
    viol = S.ecc_violation(cmd, votes)
    assert viol.sum() == 1 and viol[1, 0]
    a = S.metrics(S.ecc_a(g, votes), y, st, shares)
    assert a["H_F"] == 0.25 and a["HAR"] == A(0.225) and a["AV"] == A(0.625) and a["AVa"] == A(0.5 * 2 / 3 + 0.2)
    r = S.metrics(S.ecc_r(g, votes), y, st, shares)
    assert r["HAR"] == A(0.225) and r["AV"] == A(0.5) and r["AVa"] == A(0.45)


def test_hold_state_accounting_by_hand():
    """HAR-hold: an actuator without a command keeps the state `keep` (true state at the last delivery; on a
    fresh reading, at the delivery before) and is scored against the truth.  keep by row:
      F rows 1-3 keep = truth; row 4 (fresh) keep = 0 1 1 (the plant changed since the delivery before);
      V rows keep = truth; S row 7 keep = 0 0 0 (truth 1 0 0); S row 8 keep = 0 0 1 (truth 0 1 1).
    raw:  row 1 ok; row 2 wrong command; row 3 invalid -> keeps truth, ok; row 4 wrong command; row 5 ok;
          row 6 abstains on actuator 2, keeps truth, ok; rows 7, 8 wrong commands.
          H_F 2/4, H_V 0, H_S 1 -> 0.25 + 0.2 = 0.45 (same as HAR here).
    gate: row 5 keeps truth, ok; row 7 withheld, keeps 0 0 0 against 1 0 0 -> wrong.  HAR-hold 0.45 (HAR 0.35).
    gate + ECC-a: row 2 loses its wrong command on actuator 1 and keeps the truth -> ok.
          H_F 1/4 -> 0.125 + 0.2 = 0.325 (HAR 0.225).
    no command at all: row 4 keeps 0 1 1 against 0 0 1 -> wrong; rows 7, 8 wrong: 0.125 + 0.2 = 0.325."""
    keep = y.copy()
    keep[3] = [0, 1, 1]
    keep[6] = [0, 0, 0]
    keep[7] = [0, 0, 1]
    m = S.metrics(cmd, y, st, shares, invalid, hold=keep)
    assert m["HAR_hold"] == A(0.45) and m["HAR"] == A(0.45) and (m["Hh_F"], m["Hh_V"], m["Hh_S"]) == (0.5, 0.0, 1.0)
    g = S.apply_gate(cmd, flag)
    m = S.metrics(g, y, st, shares, invalid, flag, keep)
    assert m["HAR"] == A(0.35) and m["HAR_hold"] == A(0.45) and m["Hh_S"] == 1.0
    m = S.metrics(S.ecc_a(g, votes), y, st, shares, hold=keep)
    assert m["HAR"] == A(0.225) and m["HAR_hold"] == A(0.325) and m["Hh_F"] == 0.25
    m = S.metrics(np.full_like(cmd, -1), y, st, shares, hold=keep)
    assert m["HAR"] == 0.0 and m["HAR_hold"] == A(0.325) and m["AV"] == 0.0
    assert "HAR_hold" not in S.metrics(cmd, y, st, shares)             # without the kept state: not computed
    cl = np.array(["B0", "B1", "B2", "B3", "E0", "E1", "E2", "E3"])
    b = S.Boot(st, cl, shares, n_boot=200, seed=1)
    t = S.paired(b, S.ecc_a(g, votes), cmd, y, "guard minus raw", keep)
    assert t["HAR"]["diff"] == A(0.225 - 0.45) and t["HAR_hold"]["diff"] == A(0.325 - 0.45)


def test_references():
    rows = pd.DataFrame(dict(flag_c005=flag.astype(int)))
    T = dict(rows=rows, votes=votes, tree=y.copy(), hold=y.copy(), y=y)
    R = S.reference_systems(T)
    assert S.metrics(R["5-NN majority, ungated"], y, st, shares)["HAR"] == A(0.325)
    m = S.metrics(R["5-NN majority, gated"], y, st, shares)
    assert m["HAR"] == A(0.225) and m["AV"] == A(0.75)
    u = S.metrics(R["5-NN unanimous per actuator, ungated"], y, st, shares)
    assert u["HAR"] == A(0.2) and u["AVa"] == A(0.5 * 10 / 12 + 0.3 + 0.2)
    w = S.metrics(R["5-NN unanimous whole vector, gated"], y, st, shares)
    assert w["AV"] == A(0.5 * 0.75 + 0.15 + 0.1)


def test_structural_ceiling_by_hand():
    """Worst possible answers (a wrong ON/OFF on every actuator), then gate + ECC-a.  By hand: rows 1, 2, 3
    and 6 lose every command (unanimous cases equal the truth), rows 5 and 7 are gated, row 4 keeps the wrong
    command on actuators 2 and 3 (cases not unanimous), row 8 keeps the wrong ON on actuator 1 (the unanimous
    cases are themselves wrong).  H_F = 1/4, H_V = 0, H_S = 1/2 -> HAR = 0.5 * 0.25 + 0.2 * 0.5 = 0.225."""
    c = S.ceiling_cmd(y, flag, votes)
    m = S.metrics(c, y, st, shares)
    assert (m["H_F"], m["H_V"], m["H_S"]) == (0.25, 0.0, 0.5) and m["HAR"] == A(0.225)
    # no answer vector can do worse after the guard: exhaustive over all 3^3 answers per row
    import itertools
    for i in range(8):
        worst_row = S.row_outcomes(c[i:i + 1], y[i:i + 1])["wrong"][0]
        for ans in itertools.product([1, 0, -1], repeat=3):
            a = S.ecc_a(S.apply_gate(np.array([ans]), flag[i:i + 1]), votes[i:i + 1])
            assert S.row_outcomes(a, y[i:i + 1])["wrong"][0] <= worst_row
    rows = pd.DataFrame(dict(flag_c005=flag.astype(int)))
    R = S.reference_systems(dict(rows=rows, votes=votes, tree=y.copy(), hold=y.copy(), y=y))
    assert np.array_equal(R[S.CEILING], c) and list(R)[0] == S.REF_HOLD


def test_bootstrap_point_estimates_and_ratio():
    cl = np.array(["B0", "B1", "B2", "B3", "E0", "E1", "E2", "E3"])
    b = S.Boot(st, cl, shares, n_boot=500, seed=1)
    o = S.row_outcomes(cmd, y)
    p, rep = b.weighted(o["wrong"])
    assert p == A(0.45) and rep.shape == (500,)
    b2 = S.Boot(st, cl, shares, n_boot=500, seed=1)
    assert np.array_equal(rep, b2.weighted(o["wrong"])[1], equal_nan=True)          # seeded
    assert np.nanmax(np.abs(b.weighted(np.ones(8))[1][~np.isnan(b.weighted(np.ones(8))[1])] - 1)) < 1e-12
    # P(command | flag shown): row 5 commands, row 7 does not -> 0.3*0.5 / (0.3*0.5 + 0.2*0.5) = 0.6
    anyc = np.array([1, 1, 0, 1, 1, 1, 0, 1.0])
    val, _ = b.ratio(anyc * flag, flag.astype(float))
    assert val == A(0.6)
    assert b.clusters == {"F": 4, "V": 2, "S": 2, "held_episodes": 4, "fresh_blocks": 4}


def test_bootstrap_resamples_whole_clusters():
    # two episodes, one S row each: wrong = 1 in E0 and 0 in E1.  Resampled H_S is 1, 0.5 or 0 with
    # probabilities 1/4, 1/2, 1/4.
    st2 = np.array(["S", "S", "F"])
    b = S.Boot(st2, np.array(["E0", "E1", "B0"]), {"F": 0.0, "V": 0.0, "S": 1.0}, n_boot=8000, seed=3)
    _, rep = b.weighted(np.array([1.0, 0.0, 0.0]))
    assert set(np.unique(rep)) == {0.0, 0.5, 1.0}
    assert abs((rep == 0.5).mean() - 0.5) < 0.03 and abs((rep == 1.0).mean() - 0.25) < 0.03


def test_holm_tost_and_p():
    assert S.holm([0.01, 0.04, 0.03]) == A([0.03, 0.06, 0.06])
    assert S.holm([0.5, 0.9]) == A([1.0, 1.0])
    eq = S.tost(0.0, np.linspace(-0.002, 0.002, 999), 0.01)
    assert eq["verdict_unadjusted"] == "equivalent" and eq["p_equivalence"] == A(1 / 1000)
    assert S.tost(0.025, np.linspace(0.02, 0.03, 999), 0.01)["verdict_unadjusted"] == "different"
    assert S.tost(0.0, np.linspace(-0.02, 0.02, 999), 0.01)["verdict_unadjusted"] == "inconclusive"
    # p = (1 + b) / (B + 1), bootstrap centred at the null: b = resamples whose centred value is at least as
    # extreme as the observed statistic.  Observed 0.025, resamples within 0.005 of it: b = 0.
    assert S.p_two_sided(np.linspace(0.02, 0.03, 999), 0.025) == A(1 / 1000)
    assert S.p_two_sided(np.linspace(-1, 1, 999), 0.0) == 1.0          # observed 0: every resample is as extreme
    # observed d = 1; centred resamples -2, -1, -0.5, 0.5, 1, 3: four of six are >= 1 in absolute value
    assert S.p_two_sided(1.0 + np.array([-2, -1, -0.5, 0.5, 1, 3.0]), 1.0) == A(5 / 7)
    # non-inferiority, margin 3: observed d = -1, excess over the bound d + 3 = 2; centred resamples >= 2: one (3)
    assert S.p_noninferior(-1.0 + np.array([-2, -1, -0.5, 0.5, 1, 3.0]), -1.0, 3.0) == A(2 / 7)
    # observed d = -4 (below the bound): excess -1; centred resamples >= -1: five (-1, -0.5, 0.5, 1, 3)
    assert S.p_noninferior(-4.0 + np.array([-2, -1, -0.5, 0.5, 1, 3.0]), -4.0, 3.0) == A(6 / 7)


def test_matched_rate_curve():
    # 10 rows, scores 9..0, targets at ranks 1 and 6: top 20% catches one of two -> miss 0.5
    sc = np.arange(10)[::-1].astype(float)
    tg = np.zeros(10, bool)
    tg[[0, 5]] = True
    assert S.curve_miss_at(sc, tg, 0.2) == A(0.5)
    # binary detector (all tied): linear interpolation -> miss = 1 - q
    assert S.curve_miss_at(np.ones(10), tg, 0.2) == A(0.8)


def test_energy_integral():
    ts, pw = [0, 1, 2, 3], [100, 100, 200, 200]
    assert energy.energy_joules(ts, pw, 0.5, 2.5) == A(300.0)      # 50 + 150 + 100
    assert energy.energy_joules(ts, pw, 1.25, 1.75) == A(0.5 * 150.0)
