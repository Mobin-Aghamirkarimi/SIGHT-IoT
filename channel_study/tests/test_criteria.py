"""Pre-declared criteria and fixed readings on constructed per-realization tables."""
import pytest

import paths
import summarize as SM


def row(pi_s=0.02, n_s=10, n_v=100, belief_wins=True, miss=(0.1, 0.2, 0.3, 0.4), auc=(0.9, 0.7, 0.8, 0.85), q=0.3,
        av=(0.9, 0.8), error="", refit=0):
    r = dict(error=error, refit=refit, pi_S=pi_s, N_S=n_s, N_V=n_v, evaluable=int(n_s >= 1 and n_v >= 1), q_c050=q,
             av_belief=av[0], av_all=av[1], har_vote_gated=0.01, har_vote_allheld=0.005, harh_tree_gated=pi_s + 0.001,
             kb_delivered=1000, s_held=0.1)
    for c in ("050", "100", "030"):
        r[f"cost_belief_c{c}"] = 10.0 if belief_wins else 99.0
        r[f"cost_all_c{c}"], r[f"cost_never_c{c}"], r[f"cost_age_c{c}"] = 50.0, 60.0, 40.0
    for name, m, a in zip(("belief", "age", "e2", "e7"), miss, auc):
        r[f"miss20_{name}"], r[f"auc_{name}"] = m, a
    return r


def test_usefulness_needs_24_of_30_and_material():
    rows = [row() for _ in range(24)] + [row(belief_wins=False) for _ in range(6)]
    s = SM.cell_summary(rows)
    assert s["U_c050"] == 1 and s["n_meet_c050"] == 24 and s["U_c100"] == 1 and s["U_c030"] == 1
    rows = [row() for _ in range(23)] + [row(belief_wins=False) for _ in range(7)]
    assert SM.cell_summary(rows)["U_c050"] == 0
    rows = [row(pi_s=0.009) for _ in range(30)]                     # not material
    s = SM.cell_summary(rows)
    assert s["material_1pct"] == 0 and s["U_c050"] == 0 and s["n_meet_c050"] == 30


def test_usefulness_strict_and_per_threshold():
    r = row()
    r["cost_belief_c050"] = r["cost_age_c050"] = 40.0              # equal cost is not lower
    assert not SM.meets_u(r, 0.05) and SM.meets_u(r, 0.10)
    assert not SM.meets_u(row(n_s=0), 0.05)                         # N_S = 0 cannot meet the condition
    assert not SM.meets_u(row(error="ValueError: x"), 0.05)


def test_ranking_classes_and_ties():
    rows = [row(miss=(0.1, 0.2, 0.1, 0.05)) for _ in range(24)] + [row(miss=(0.3, 0.2, 0.3, 0.05)) for _ in range(6)]
    s = SM.cell_summary(rows)
    assert s["rank_age"] == "belief" and s["n_belief_lower_miss_age"] == 24 and s["n_age_lower_miss"] == 6
    assert s["rank_e2"] == "none" and s["n_belief_lower_miss_e2"] == 0 and s["n_e2_lower_miss"] == 0  # ties: neither
    assert s["rank_e7"] == "e7"
    assert s["miss20_belief_minus_age_median"] == pytest.approx(-0.1)


def test_hatched_cell_and_failures():
    rows = [row() for _ in range(23)] + [row(n_s=0) for _ in range(5)] + [dict(error="ValueError: x", pi_S=None)] * 2
    s = SM.cell_summary(rows)
    assert s["n_evaluable"] == 23 and s["hatched"] == 1 and s["n_failed"] == 2 and s["U_c050"] == 0


def test_paired_differences_are_per_realization():
    rows = [row(miss=(0.1, 0.5, 0.2, 0.2)), row(miss=(0.5, 0.6, 0.2, 0.2)), row(miss=(0.9, 0.7, 0.2, 0.2))]
    s = SM.cell_summary(rows)
    assert s["miss20_belief_minus_age_median"] == pytest.approx(-0.1)    # differences -0.4, -0.1, +0.2
    assert s["miss20_belief_minus_age_min"] == pytest.approx(-0.4)


def brow(seed, har_u, har_g, av_g=0.9, variant="rep3", cell="M(0.60)", harh=0.02, error=""):
    return dict(cell=cell, seed=seed, variant=variant, error=error, har_tree_ungated=har_u, har_tree_gated=har_g,
                av_tree_ungated=1.0, av_tree_gated=av_g, har_vote_ungated=har_u, har_vote_gated=har_g,
                av_vote_gated=av_g, harh_tree_ungated=harh, harh_tree_gated=harh, loss_pool=0.3, pi_S=0.01,
                delivery_pool=0.7, uplinks_mean=3.0, airtime_sf7=50.0, airtime_sf12=1000.0)


def test_complementarity_rule():
    rows = [brow(s, 0.02, 0.01) for s in range(24)] + [brow(s, 0.02, 0.015) for s in range(24, 30)]
    c = SM.complements(rows)
    assert c["n_halved"] == 24 and c["complementary"] == 1
    rows = [brow(s, 0.02, 0.01, av_g=0.85) for s in range(30)]          # availability cost 15 points
    assert SM.complements(rows)["complementary"] == 0
    rows = [brow(s, 0.0, 0.0) for s in range(24)] + [brow(s, 0.0, 0.001) for s in range(6)]
    assert SM.complements(rows)["n_halved"] == 24                        # HAR = 0 meets it only with gated HAR = 0
    rows = [brow(s, 0.02, 0.01) for s in range(23)] + [brow(s, 0.02, 0.01, error="E") for s in range(7)]
    assert SM.complements(rows)["complementary"] == 0


def test_pareto_set():
    sys = {"a": dict(har=1, harh=1, neg_av=-0.9, air7=1, air12=1), "b": dict(har=2, harh=2, neg_av=-0.8, air7=2, air12=2),
           "c": dict(har=0.5, harh=1, neg_av=-0.9, air7=3, air12=None), "d": dict(har=1, harh=1, neg_av=-0.9, air7=1,
                                                                                  air12=1)}
    front = SM.pareto(sys)
    assert "b" not in front and "c" in front and "a" in front and "d" in front    # equal systems do not dominate
    sys2 = {"x": dict(har=1, air12=None), "y": dict(har=2, air12=0.1)}
    assert SM.pareto(sys2) == ["x"]                                        # SF12 compared only where both are feasible


def test_best_remedy_tie_rule():
    rows = [dict(variant="base", harh_tree_ungated=0.03), dict(variant="rep3", harh_tree_ungated=0.01),
            dict(variant="conf2", harh_tree_ungated=0.01), dict(variant="rep2", harh_tree_ungated=0.01)]
    assert SM.best_remedy(rows) == "rep2"                                  # equal state error: smaller k_max


# ----------------------------------------------------------------------------- readings
def cell(cid, **kw):
    c = paths.CELLS[cid]
    base = dict(cell=cid, family=c["family"], ell=c["ell"], lb=c["lb"], hatched=0, median_pi_S=0.02, material_1pct=1,
                material_5pct=0, U_c050=0, U_c100=0, U_c030=0, rank_age="none", rank_e2="none", rank_e7="none",
                av_gain_median=0.1, vote_gated_minus_allheld_har_median=0.001, selective=1,
                tree_gated_harh_minus_pi_S_abs_median=0.0002, miss20_belief_minus_age_median=-0.05, n_refits=0,
                n_failed=0, n_realizations=30, median_kb_delivered=9000.0)
    base.update(kw)
    return base


def test_s2_branches():
    cells = [cell(c) for c in paths.CHANNEL_IDS] + [cell("A-burst"), cell("A-chronic", U_c050=1)]
    text = " ".join(SM.readings_s2(cells))
    assert "In no channel of the grid did the belief gate meet" in text
    assert "No channel of the grid made more than 5% of slots decision-stale." in text
    assert "The burst anchor did not meet it, the chronic anchor met it." in text
    assert "not met on the chronic anchor either" not in text
    cells[-1]["U_c050"] = 0
    cells[0].update(U_c050=1, material_5pct=1)
    cells[5].update(rank_age="age")
    cells[7].update(rank_age="age")
    cells[65].update(rank_e2="e2")
    text = " ".join(SM.readings_s2(cells))
    assert "met the pre-declared usefulness criterion in 1 of 72 channels: family O: O(0.05, 1)" in text
    assert "not met on the chronic anchor either" in text and "5% in 1." in text
    assert "Where the age ranked better (O(0.05, 20), O(0.05, 100))" in text and "these are mostly channels" in text
    assert "Where E2 or E7 ranked better (M(0.20))" in text
    cells[5].update(rank_age="none")
    cells[3].update(rank_age="age")
    text = " ".join(SM.readings_s2(cells))
    assert "these are not mostly channels" in text
    cells[9].update(hatched=1, U_c050=1)                          # hatched cells enter no region sentence
    text = " ".join(SM.readings_s2(cells))
    assert "in 1 of 72 channels" in text and "1 cells had fewer than 24" in text


def bsum(cid, comp, variants=("base", "rep2", "rep3", "chg2", "chg3", "conf2", "conf7")):
    out = []
    for v in variants:
        out.append(dict(cell=cid, variant=v, best_remedy="rep2", pareto_systems="no remedy / gated tree",
                        harh_tree_ungated=0.03 if v == "base" else 0.01, harh_tree_gated=0.03 if v == "base" else 0.01,
                        gate_state_error_lowering_median=0.0, delivery_pool=0.7, pi_S=0.02, uplinks_mean=1.0,
                        airtime_sf7=15.0, airtime_sf12=380.0, airtime_sf8=1, airtime_sf9=1, airtime_sf10=1,
                        airtime_sf11=1, complementary_tree=int(comp), gate_har_removed_median=0.02,
                        gate_av_cost_median=0.05, har_tree_ungated=0.025, har_tree_gated=0.003, av_tree_gated=0.9,
                        har_vote_gated=0.004, av_vote_gated=0.9, harh_vote_gated=0.03, recovered_share_median=0.5))
    return out


def test_s3_branches():
    for flags, phrase in (((1, 1, 1, 1), "On every channel tested the gate still removed wrong commands"),
                          ((0, 0, 0, 0), "No transmitter-side remedy alone reached"),
                          ((1, 0, 1, 0), "The gate complemented the best feasible remedy on A-burst, M(0.60) and not on "
                                         "A-chronic, O(0.20, 50).")):
        s = []
        for cid, f in zip(paths.MAIN_TABLE_IDS, flags):
            s += bsum(cid, f)
        text = " ".join(SM.readings_s3(s, []))
        assert phrase in text
        assert "The paper does not claim the gate as an alternative to link-layer reliability." in text
        assert "no receiver-side gate lowers it" in text
        assert "(feasible at SF <= 12)" in text and "not feasible at SF12" in text
    s = bsum("A-burst", 1)
    s[0]["gate_state_error_lowering_median"] = 0.006
    text = " ".join(SM.readings_s3(s, []))
    assert "the receiver-side gate lowered it by 0.60 points on A-burst" in text


def test_s4_branches():
    ch = [dict(rssi_at_edge=1), dict(rssi_at_edge=0)]
    fit = [dict(key="k1", ge_stationary_loss=0.6, ge_mean_bad_sojourn=3.0, ge_e_b=0.7, memoryless=1, outside_grid=False,
                nearest_cell="M(0.60)"),
           dict(key="k2", ge_stationary_loss=0.97, ge_mean_bad_sojourn=30.0, ge_e_b=0.99, memoryless=0,
                outside_grid=True, nearest_cell="O(0.95, 50)"),
           dict(key="simulated-burst-seed42", ge_stationary_loss=0.2, ge_mean_bad_sojourn=50.0, ge_e_b=0.98,
                memoryless=0, outside_grid=False, nearest_cell="O(0.20, 50)")]
    union = [dict(frames_other_gateways=0, union_minus_single_points=0.0),
             dict(frames_other_gateways=4, union_minus_single_points=-0.109)]
    cells = [cell("M(0.60)", U_c050=1)]
    text = " ".join(SM.readings_s4(ch, fit, union, cells))
    assert "All 2 links were received by one gateway; 1 of them" in text
    assert "on 1 of 2 links" in text and "1 lie outside the grid" in text and "1 lie nearest to a channel" in text
    assert "1 of 2 links resemble the burst regime (k2)" in text
    assert "1 of the 2 were heard by no other LoED gateway" in text and "at most 0.109 points" in text
    fit[1]["ge_e_b"] = 0.85
    assert "No link resembles the burst regime" in " ".join(SM.readings_s4(ch, fit, union, cells))


def test_s1_sentence():
    rows = []
    for cid in paths.ANCHOR_IDS:
        for cfg in ("Class A at the node, 5-NN vote", "Class A at the node, tree", "local bus, 5-NN vote, gated",
                    "local bus, tree, gated", "tree on the node"):
            rows.append(dict(cell=cid, config=cfg, seed=20261118, state_error=0.0301, command_share=0.8))
            rows.append(dict(cell=cid, config=cfg, seed=42, state_error=0.5, command_share=0.1))
    s = SM.readings_s1(rows)
    assert s.startswith("With the actuators behind a Class A device at the sensor node, a command could reach them "
                        "after 80.00% of slots in burst")
    assert "0.5" not in s.replace("0.05", "")                              # the published realization is not used


def test_readings_links_branches():
    def summ(key, wins, t3=0):
        d = dict(key=key, t3=t3, j0_differences="", j0_compared=1)
        for x in ("age", "e2", "e7"):
            d[f"wins_{x}"], d[f"percentile_j0_{x}"] = wins, 40.0
        for c in ("vote_gated", "tree_gated"):
            for m in ("har", "harh", "av"):
                d[f"median_{m}_{c}"] = d[f"min_{m}_{c}"] = d[f"max_{m}_{c}"] = 0.01
        return d
    s = [summ(f"k{i}", 22 if i < 11 else 5) for i in range(21)] + [summ("T3", 3, t3=1)]
    text = SM.readings_links(s, 25)
    assert "on 11 of 21 links it did so in at least 20 of 25" in text
    assert "depends on how the loss pattern falls" not in text
    s = [summ(f"k{i}", 22 if i < 10 else 5) for i in range(21)]
    assert "depends on how the loss pattern falls" in SM.readings_links(s, 25)
    assert "at least 17 of 21" in SM.readings_links(s, 21)


# ----------------------------------------------------------------------------- consistency lines
def _line_after(lines, start):
    """The Consistency line that follows the first sentence starting with `start`."""
    i = [k for k, x in enumerate(lines) if x.startswith(start)][0]
    nxt = [x for x in lines[i + 1:] if x.startswith("Consistency:")][0]
    return nxt


def test_s2_consistency_lines():
    cells = [cell(c) for c in paths.CHANNEL_IDS] + [cell("A-burst"), cell("A-chronic")]
    L = SM.readings_s2(cells)
    assert _line_after(L, "S2.2").endswith("; holds.")                       # "either": no channel met it
    assert _line_after(L, "S2.4").endswith("; holds.") and "+10.00 points" in _line_after(L, "S2.4")
    assert sum(x.startswith("Consistency:") for x in L[L.index(_line_after(L, "S2.4")):][:2]) == 2
    assert _line_after(L, "S2.5").endswith("; holds.")
    cells[0].update(U_c050=1)
    cells[1].update(av_gain_median=-0.01)
    cells[2].update(gate_state_error_lowering_median=0.012)
    L = SM.readings_s2(cells)
    assert "met in 1 of 72 channels; DOES NOT HOLD." in _line_after(L, "S2.2")
    assert _line_after(L, "S2.4").endswith("smallest median gain -1.00 points; DOES NOT HOLD.")
    s25 = _line_after(L, "S2.5")
    assert "channels above 0.50: O(0.05, 3)" in s25 and s25.endswith("DOES NOT HOLD.")
    cells[1].update(av_gain_median=0.1, vote_gated_minus_allheld_har_median=-0.002)
    L = SM.readings_s2(cells)
    i = L.index(_line_after(L, "S2.4"))
    assert L[i].endswith("; holds.") and L[i + 1].endswith("-0.20 points; DOES NOT HOLD.")
    cells[2].update(gate_state_error_lowering_median=0.0, tree_gated_harh_minus_pi_S_abs_median=0.02)
    assert "e = 2.00 points" in _line_after(SM.readings_s2(cells), "S2.5")
    assert _line_after(SM.readings_s2(cells), "S2.5").endswith("DOES NOT HOLD.")


def test_s27_lists_cut_cells():
    cells = [cell(c) for c in paths.CHANNEL_IDS if c != "O(0.45, 3)"] + [cell("A-burst"), cell("A-chronic")]
    text = " ".join(SM.readings_s2(cells, cut_cells=["O(0.45, 3)"]))
    assert "1 cells had fewer than 24 detector-evaluable realizations (O(0.45, 3) (cut))" in text


def _main(flags=(0, 0, 0, 0), **kw):
    s = []
    for cid, f in zip(paths.MAIN_TABLE_IDS, flags):
        s += bsum(cid, f)
    for r in s:
        for k, v in kw.items():
            if r["variant"] != "base":
                r[k] = v
    return s


def test_s3_consistency_lines():
    L = SM.readings_s3(_main(), [])
    assert _line_after(L, "S3.0").endswith("1.00% against 3.00%; holds.")
    assert _line_after(L, "S3.1").endswith("DOES NOT HOLD.")              # fixture: delivery and pi_S unchanged
    for start in ("S3.5", "S3.7"):
        assert _line_after(L, start).endswith("; holds."), start
    i = [k for k, x in enumerate(L) if x.startswith("S3.5")][0]
    assert all(x.endswith("; holds.") for x in L[i + 1:i + 4]) and all(x.startswith("Consistency:") for x in L[i + 1:i + 4])
    L = SM.readings_s3(_main(delivery_pool=0.9, pi_S=0.01), [])
    assert _line_after(L, "S3.1").endswith("; holds.")
    s = _main()
    for r in s:
        if r["cell"] == "A-chronic" and r["variant"] == "rep2":
            r.update(harh_tree_ungated=0.04, alone_le_gate_tree=1, n_halved_tree=30, av_cost_tree=0.15)
        if r["cell"] == "M(0.60)" and r["variant"] == "base":
            r.update(gate_state_error_lowering_median=0.006)
    L = SM.readings_s3(s, [])
    chronic = L[L.index("### A-chronic"):]
    assert _line_after(chronic, "S3.0").endswith("4.00% against 3.00%; DOES NOT HOLD.")
    i = [k for k, x in enumerate(L) if x.startswith("S3.5")][0]
    c1, c2, c3 = L[i + 1:i + 4]
    assert "A-chronic: B-rep2" in c1 and c1.endswith("DOES NOT HOLD.")
    assert "M(0.60): no remedy +0.60" in c2 and c2.endswith("DOES NOT HOLD.")
    assert "A-chronic (B-rep2: halved in 30, availability cost 15.00 points)" in c3 and c3.endswith("DOES NOT HOLD.")
    s7 = _line_after(L, "S3.7")
    assert "no remedy lowers it by more than 0.50 points: A-chronic" in s7 and "M(0.60): no remedy +0.60" in s7
    assert s7.endswith("DOES NOT HOLD.")


def test_s35_remedies_none_is_flagged():
    s = _main(harh_tree_ungated=0.03)                                     # no remedy lowers the state error
    L = SM.readings_s3(s, [])
    text = " ".join(L)
    assert "; remedies none lowered the state error, which the gate does not." in text   # fixed wording kept
    i = [k for k, x in enumerate(L) if x.startswith("S3.5")][0]
    assert "remedies lowering it on all four: none" in L[i + 2] and L[i + 2].endswith("DOES NOT HOLD.")


def test_s32_consistency_and_sf_ranges():
    L = SM.readings_s3(_main(flags=(1, 1, 1, 1)), [])
    assert _line_after(L, "S3.2 Once B-rep2 (feasible at SF <= 12) is used, the gate still removes").endswith(
        "+2.00 points; holds.")
    L = SM.readings_s3(_main(flags=(1, 1, 1, 1), gate_har_removed_median=-0.01), [])
    assert _line_after(L, "S3.2 Once B-rep2").endswith("-1.00 points; DOES NOT HOLD.")
    L = SM.readings_s3(_main(flags=(0, 0, 0, 0), gate_har_removed_median=-0.01), [])
    assert _line_after(L, "S3.2 Once B-rep3 (feasible at SF <= 11) is used, the gate removes").endswith(
        "DOES NOT HOLD.")
    text = " ".join(L)
    assert "S3.2 (reported row) B-rep3 (feasible at SF <= 11) alone issued" in text
    assert "S3.3 With B-conf7 (feasible at SF <= 10) and the belief gate together" in text
    assert "S3.3 On A-burst the systems not dominated on wrong commands, state error, availability and airtime were " \
           "no remedy (feasible at SF <= 12) / gated tree." in text


def test_readings_links_across_row():
    def summ(key, wins, t3=0):
        d = dict(key=key, t3=t3, j0_differences="", j0_compared=1)
        for x in ("age", "e2", "e7"):
            d[f"wins_{x}"], d[f"percentile_j0_{x}"] = wins, 40.0
        for c in ("vote_gated", "tree_gated"):
            for m in ("har", "harh", "av"):
                d[f"median_{m}_{c}"] = d[f"min_{m}_{c}"] = d[f"max_{m}_{c}"] = 0.01
        return d
    s = [summ(f"k{i}", 22) for i in range(21)] + [summ("T3", 3, t3=1)]
    across = [dict(comparator=x, n_links=21, n_links_with_median_d=20, n_links_without_detector_rows=1, alignments=25,
                   need=20, n_links_wins_ge_need=21, median_over_links_of_median_d=-0.0312) for x in ("age", "e2", "e7")]
    text = SM.readings_links(s, 25, across)
    assert ("(reported row) Across the 21 further links, the median over links of the per-link median d = "
            "miss20(belief) - miss20(age gate) was -3.12 points (20 links with a median; 21 links with d < 0 in at "
            "least 20 of 25 alignments).") in text
    assert text.count("(reported row) Across") == 3
