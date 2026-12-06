"""Real links: regeneration and other-gateway counts on the LoED archive, the shifted-pattern code path on the published
simulated masks and on synthetic masks, and its refusal without the required input tables."""
import json
import math
import os

import numpy as np
import pytest

import paths
import links_channel
import links_shift
import links_union_counts

ARCHIVE = links_channel.archive_path()
needs_archive = pytest.mark.skipif(not os.path.exists(ARCHIVE), reason="LoED archive not available")
# counts of the other-gateway record (device: frames, byte-identical, counter-consistent, slots added,
# loss change in points rounded to 3 decimals, outages single / union, longest outage single / union)
RECORD = {"0067bbcd": (4, 4, 4, 0, 0.000, 6031, 6031, 104, 104),
          "00715eb0": (51, 18, 51, 33, -0.088, 2144, 2170, 394, 394),
          "2000008c": (49, 8, 49, 41, -0.109, 1574, 1611, 802, 802)}


def synthetic(n, seed, p_bad=0.03, p_good=0.25, loss_bad=0.9, loss_good=0.3):
    rng = np.random.default_rng(seed)
    s, d = 0, np.zeros(n, bool)
    u, v = rng.random(n), rng.random(n)
    for t in range(n):
        s = (1 if u[t] < p_bad else 0) if s == 0 else (0 if u[t] < p_good else 1)
        d[t] = v[t] > (loss_bad if s else loss_good)
    d[:10] = True
    return d


@needs_archive
def test_regenerated_links_and_other_gateway_counts():
    items = links_channel.regenerate(ARCHIVE)        # stops unless every mask has its recorded SHA-256
    assert len(items) == 22 and items[-1][0]["t3"] and items[-1][0]["device"] == "14000006"
    assert len(items[-1][1]) == 37580
    rows = {r["device"]: r for r in links_union_counts.counts(ARCHIVE, items)}
    assert sum(1 for r in rows.values() if r["frames_other_gateways"] == 0) == 19
    for dev, rec in RECORD.items():                 # compared without printing the counts
        r = rows[dev]
        got = (r["frames_other_gateways"], r["byte_identical_within_5s"], r["counter_consistent"], r["slots_added"],
               round(r["union_minus_single_points"], 3), r["single_outages"], r["union_outages"],
               r["single_max_outage"], r["union_max_outage"])
        same = got == rec
        assert same, f"device {dev}: counts differ from the other-gateway record"
    with open(os.path.join(paths.REALLINKS, "links.json"), encoding="utf-8") as f:
        doc = {i["key"]: i for i in json.load(f)["links"]}
    for info, d in items[:-1]:
        assert info["rssi_med"] == doc[info["key"]]["rssi_med"]
        assert links_channel.channel_row(info, d)["loss_whole"] == pytest.approx(doc[info["key"]]["loss_pct"] / 100,
                                                                                 abs=1e-12)


def test_link_table_on_published_mask_matches_published_and_bootstrap_free():
    import datasets
    import score as S
    import tables
    import run_reallinks as RR
    _, d = datasets.load("greenhouse", "burst")
    t200 = tables.link_table(d, n_boot=200, seed=paths.BOOT_SEED)
    t10k = tables.link_table(d, n_boot=10_000, seed=paths.BOOT_SEED)
    assert links_shift.point_values(t200) == links_shift.point_values(t10k)
    with open(os.path.join(paths.PAPER, "results", "cpu_reference", "detector_score.json"), encoding="utf-8") as f:
        pub = [x for x in json.load(f)["P3"] if x["regime"] == "burst"][0]
    pub = {k: v for k, v in pub.items() if not (k.startswith("ci95") or k in ("p", "p_e2", "p_e7"))}
    assert RR.compare(pub, S.strip(t200)) == []
    row = links_shift.one("burst", d, 0)
    import evaluate
    ref = evaluate.evaluate(d)
    for c in links_shift.CONTROLLERS:
        for m in ("har", "harh", "av"):
            assert row[f"{m}_{c}"] == ref[f"{m}_{c}"]
    assert row["miss20_belief"] == ref["miss20_belief"] and row["auc_e7"] == ref["auc_e7"]


def test_shift_direction_and_offsets():
    d = np.zeros(100, bool)
    d[3] = True
    s = 7
    m = links_shift.shifted(d, s)
    assert all(m[t] == d[(t - s) % 100] for t in range(100))
    assert links_shift.shifts(37580, 25)[:3] == [0, 1503, 3006] and len(links_shift.shifts(37580, 25)) == 25
    assert links_shift.shifts(37920, 21)[-1] == 20 * (37920 // 21)


def test_refuses_without_both_tables(tmp_path):
    with pytest.raises(SystemExit):
        links_shift.check_tables(None, None)
    a = tmp_path / "a.json"
    a.write_text("{}")
    with pytest.raises(SystemExit):
        links_shift.check_tables(str(a), str(tmp_path / "missing.json"))
    links_shift.check_tables(str(a), str(a))
    import run_netstudy
    with pytest.raises(SystemExit):
        run_netstudy.main(["links-shift"])


def test_shifted_pattern_on_synthetic_mask():
    import score as S
    import tables
    d = synthetic(30_000, 999000151)
    r0 = links_shift.one("syn", d, 0)
    r1 = links_shift.one("syn", d, 1200)
    assert r0["error"] == "" and r1["error"] == ""
    assert r0["strata_S"] >= 1 and "har_tree_gated" in r1 and "auc_random" in r0
    assert links_shift.compare_j0(r0, S.strip(tables.link_table(d, n_boot=50, seed=paths.BOOT_SEED))) == []
    bad = dict(r0, miss20_belief=r0["miss20_belief"] + 0.1)
    assert links_shift.compare_j0(bad, S.strip(tables.link_table(d, n_boot=50, seed=paths.BOOT_SEED))) == \
        ["miss20_belief"]


def test_link_summary_counts():
    def r(shift, b, a, ev=1, err=""):
        return dict(shift=shift, error=err, evaluable=ev, miss20_belief=b, miss20_age=a, miss20_e2=a, miss20_e7=a,
                    har_vote_gated=0.01, harh_vote_gated=0.02, av_vote_gated=0.9, har_tree_gated=0.0,
                    harh_tree_gated=0.02, av_tree_gated=0.9)
    rows = [r(0, 0.2, 0.3), r(1, 0.4, 0.3), r(2, 0.1, 0.3), r(3, 0.3, 0.3), r(4, 0.0, 0.0, ev=0)]
    s = links_shift.summarize_link(rows, 5)
    assert s["wins_age"] == 2                                  # equal miss and no detector row count as no win
    assert s["median_d_age"] == pytest.approx(-0.05)
    assert s["percentile_j0_age"] == pytest.approx(100 * 2 / 5)  # d_0 = -0.1: itself and d_2 = -0.2
    rows[0] = r(0, 0, 0, ev=0)
    s = links_shift.summarize_link(rows, 5)
    assert s["percentile_j0_age"] == 100.0 and math.isclose(s["median_har_vote_gated"], 0.01)


def test_across_link_summary_on_synthetic_summaries():
    def summ(key, md, wins, t3=0):
        d = dict(key=key, t3=t3)
        for x in ("age", "e2", "e7"):
            d[f"median_d_{x}"], d[f"wins_{x}"] = md, wins
        return d
    s = [summ("a", -0.10, 22), summ("b", 0.05, 3), summ("c", -0.02, 20), summ("d", math.nan, 0),
         summ("T3", -0.9, 25, t3=1)]
    out = {r["comparator"]: r for r in links_shift.across_links(s, 25)}
    a = out["age"]
    assert a["n_links"] == 4 and a["n_links_with_median_d"] == 3 and a["n_links_without_detector_rows"] == 1
    assert a["median_over_links_of_median_d"] == pytest.approx(-0.02)     # T3 and the link without a median left out
    assert a["n_links_wins_ge_need"] == 2 and a["need"] == 20
    assert links_shift.across_links(s, 21)[0]["need"] == 17
    s2 = [summ("a", -0.10, 22), summ("b", 0.06, 3)]
    assert links_shift.across_links(s2, 25)[1]["median_over_links_of_median_d"] == pytest.approx(-0.02)
