"""Tests of the real-links detector study.  Detector code runs on synthetic delivery vectors only; the comparison with
published tables uses the two simulated D1 cells (set REALLINKS_FULL=1 for the full 10,000-resample comparison)."""
import json
import os

import numpy as np
import pandas as pd
import pytest

import common
import cell
import family
import links
import run_reallinks as RR
import tables

RAW = os.path.join(common.RUNNER, "..", "data", "d1_series", "chronic", "IoT_Cleaned_ForLLM.csv")
needs_raw = pytest.mark.skipif(not os.path.exists(RAW), reason="D1 series not extracted")


def synthetic_delivery(n, seed, p_bad=0.03, p_good=0.25, loss_bad=0.9, loss_good=0.05):
    """Two-state channel, for tests only."""
    rng = np.random.default_rng(seed)
    state, d = 0, np.zeros(n, bool)
    for i in range(n):
        state = (1 if rng.random() < p_bad else 0) if state == 0 else (0 if rng.random() < p_good else 1)
        d[i] = rng.random() > (loss_bad if state else loss_good)
    d[0] = True
    return d


# ----------------------------------------------------------------------------- channel statistics
def test_outage_stats():
    d = np.array([1, 0, 0, 1, 1, 0, 1, 0, 0, 0], bool)
    o = common.outage_stats(d)
    assert o["n_outages"] == 3 and o["max_len"] == 3 and o["loss_pct"] == 60.0
    assert o["mean_len"] == 2.0 and o["share_len1_pct"] == pytest.approx(100 / 3)
    assert o["p_loss_after_loss"] == pytest.approx(100 * 3 / 5)      # after the 5 lost slots (last excluded): 3 lost


# ----------------------------------------------------------------------------- segment rule on synthetic frames
def _frames():
    t0, rows = 1_600_000_000.0, []

    def add(gw, dev, slots, fcnt, times):
        for s, f, t in zip(slots, fcnt, times):
            rows.append(dict(gateway=gw, device_address=dev, ts=t, fcnt=int(f), spreading_factor=7, rssi=-100, snr=1.0))
    i = np.array([j for j in range(100) if j not in (5, 6, 50)] + [10])           # three lost frames, one repeat
    i.sort(kind="stable")
    add("g1", "a", i, (65500 + i) % 65536, t0 + 300 * i)                          # counter wraps at 65536
    j = np.arange(120)
    add("g1", "b", j, np.where(j < 60, j, j + 2940), t0 + 300 * j)               # counter jump > 1,000
    k = np.arange(80)
    add("g1", "c", k, k, t0 + 300 * (k + np.where(k >= 40, 10, 0)))              # time jump, counter step 1
    m = np.array([x for x in range(103) if x not in (50, 51, 52)])
    add("g2", "d", m, m, t0 + 300 * m)                                           # gateway silent for 20 min
    add("g3", "d2", m, m, t0 + 300 * m)                                          # same, gateway busy
    add("g3", "f", np.arange(103), np.arange(103), t0 + 150 + 300 * np.arange(103))
    a = pd.DataFrame(rows)
    return a.sort_values(["gateway", "device_address", "ts"], kind="stable").reset_index(drop=True), t0


def test_segment_rule_synthetic():
    a, t0 = _frames()
    seg, seqs = links.segments(a, minlen=40, keep_min_slots=40)
    by = {(r.gateway, r.device): [] for r in seg.itertuples()}
    for r in seg.itertuples():
        by[(r.gateway, r.device)].append(r)
    (sa,) = by[("g1", "a")]
    assert sa.n_slots == 100 and sa.n_delivered == 97
    assert not seqs[sa.key][[5, 6, 50]].any() and seqs[sa.key].sum() == 97
    assert sa.key == f"g1_a_{int(t0)}"
    assert sorted((r.n_slots, r.n_delivered) for r in by[("g1", "b")]) == [(60, 60), (60, 60)]
    assert sorted(r.n_slots for r in by[("g1", "c")]) == [40, 40]
    assert sorted(r.n_slots for r in by[("g2", "d")]) == [50, 50]                # cut, no loss counted
    (sd2,) = by[("g3", "d2")]
    assert sd2.n_slots == 103 and sd2.n_delivered == 100                          # loss counted
    assert all(abs(r.period_s - 300) < 1e-9 for r in seg.itertuples())


def test_link_selection_rule():
    seg = pd.DataFrame(dict(
        key=["k1", "k2", "k3", "k4", "k5"], gateway=["g", "g", "g", "0000024b0b031c97", "g"],
        device=["a", "b", "c", "14000006", "e"], period_s=[300.4, 299.0, 301.5, 300.0, 300.0],
        n_slots=[37_500, 38_000, 37_600, 37_580, 37_499]))
    cand, sel = links.select(seg)
    assert list(cand.key) == ["k1", "k2", "k4"]
    assert list(sel.key) == ["k1", "k2"]                                          # the excluded link is left out


def test_delivery_file_roundtrip(tmp_path):
    d = synthetic_delivery(500, 1)
    fp = tmp_path / "x.csv"
    common.write_text(str(fp), links.delivery_csv(d))
    assert np.array_equal(links.read_delivery(str(fp)), d)
    assert open(fp, "rb").read().startswith(b"slot,delivered\n0,1\n")


def test_links_json_has_no_detector_output():
    fp = os.path.join(common.HERE, "links.json")
    if not os.path.exists(fp):
        pytest.skip("links.json not built")
    txt = open(fp, encoding="utf-8").read()
    for word in ('"auc"', '"miss', "belief", '"diff', "ci95"):
        assert word not in txt
    doc = json.loads(txt)
    assert all(not links.is_excluded(i["gateway"], i["device"]) for i in doc["links"])
    assert all(i["n_slots_native"] >= common.MIN_SLOTS and i["n_slots_used"] <= common.MAX_SLOTS for i in doc["links"])
    assert all(c["identical_to_package_file"] for c in doc["excluded_check"])


# ----------------------------------------------------------------------------- the cell
@needs_raw
def test_link_cell_series_and_restore():
    import datasets
    d = synthetic_delivery(37_600, 2)
    before = dict(datasets.REGIMES)
    with cell.link_cell(d):
        series, dd = datasets.load(cell.DATASET, cell.REGIME)
        full, _ = datasets.load("greenhouse", "chronic")
    assert series.n == 37_600 and series.kb_n == common.KB_SLOTS and np.array_equal(dd, d)
    assert series.df.equals(full.df.iloc[:37_600].reset_index(drop=True))
    assert datasets.REGIMES == before
    with pytest.raises(ValueError):
        with cell.link_cell(np.ones(common.MAX_SLOTS + 1, bool)):
            pass
    with pytest.raises(ValueError):
        with cell.link_cell(np.ones(common.KB_SLOTS, bool)):
            datasets.load(cell.DATASET, cell.REGIME)


@needs_raw
def test_link_cell_equals_real_trace_plugins():
    """With the delivery file of the real-trace cell, the plug-ins give the same series and indicator as those of the
    package (only inputs are compared)."""
    import cells_extra as CX
    import datasets
    d = links.read_delivery(CX.T3_FILE)
    with cell.link_cell(d):
        s1, d1 = datasets.load(cell.DATASET, cell.REGIME)
    with CX.plugins():
        s2, d2 = datasets.load("greenhouse", "trace")
    assert s1.df.equals(s2.df) and np.array_equal(d1, d2) and s1.kb_n == s2.kb_n and s1.n == s2.n


@needs_raw
def test_pool_strata_independent():
    d = synthetic_delivery(37_700, 3)
    st = cell.pool_strata(d)
    series, _ = cell.derived(d)
    y = (series.df[series.actuators].to_numpy() == "ON")
    last = np.maximum.accumulate(np.where(d, np.arange(len(d)), -1))
    S = V = F = 0
    eps, in_ep, ep_has_s, n_ep_s = 0, False, False, 0
    for t in range(common.KB_SLOTS, len(d)):
        if d[t]:
            F += 1
            if in_ep:
                n_ep_s += ep_has_s
            in_ep = False
            continue
        if not in_ep:
            eps, in_ep, ep_has_s = eps + 1, True, False
        if (y[t] != y[last[t]]).any():
            S, ep_has_s = S + 1, True
        else:
            V += 1
    n_ep_s += in_ep and ep_has_s
    assert (st["F"], st["V"], st["S"], st["n_outage_episodes"], st["n_episodes_with_S"]) == (F, V, S, eps, n_ep_s)


@needs_raw
def test_link_table_synthetic_is_package_path():
    """Where the calibration check passes, the table is the package's CPU table on the cell (no change by the rule)."""
    import score as S
    d = synthetic_delivery(37_920, 4)
    t = tables.link_table(d, n_boot=40)
    with cell.link_cell(d):
        ref = S.cpu_tables(cell.DATASET, cell.REGIME, n_boot=40)
    if t["calibration"]["refit"] is not None:
        pytest.skip("the check triggered on this synthetic vector")
    for k in ("miss_belief", "miss_age_gate", "miss_e2", "miss_e7", "ci95", "ci95_e2", "ci95_e7", "p", "detectors",
              "e2_sensitivity", "mode_T", "n_S", "n_episodes_with_S"):
        assert RR.compare(S.strip(ref[k]) if isinstance(ref[k], (dict, list)) else ref[k],
                          S.strip(t[k]) if isinstance(t[k], (dict, list)) else t[k]) == [], k
    assert t["strata"]["S"] == t["n_S"] and t["strata"]["n_episodes_with_S"] == t["n_episodes_with_S"]
    assert "balance" not in t and "rebuild_matches_shipped_work_order" not in t
    names = [x["name"] for x in t["detectors"]]
    assert any(n.startswith("age gate") for n in names) and any(n.startswith("random gate") for n in names)
    assert sum(n.startswith("robustness") for n in names) == 0
    json.dumps(S.strip(t))


@needs_raw
def test_weighted_refit_path():
    import score as S
    d = synthetic_delivery(37_650, 5)
    t = tables.link_table(d, n_boot=20, force_refit=True)
    cal = t["calibration"]
    assert cal["refit"] is not None and "check_after" in cal["refit"] and cal["after"] == cal["refit"]["check_after"]
    assert cal["refit"]["unweighted_h"] in (6, 12, 24, 48)
    rob = [x for x in t["detectors"] if x["name"].startswith("robustness: belief with the unweighted fit")]
    assert len(rob) == 1 and 0 <= rob[0]["auc"] <= 1
    json.dumps(S.strip(t))


# ----------------------------------------------------------------------------- family and sentences
def _rows(ds, devices=None, qual=None):
    return [dict(key=f"k{i:02d}", device=(devices[i] if devices else f"dev{i}"), built=True,
                 qualifies=True if qual is None else qual[i], d={"age gate": a, "E2": b, "E7": c})
            for i, (a, b, c) in enumerate(ds)]


def test_sign_test_values():
    r = family.sign_test([-1] * 9 + [1])
    assert (r["n_negative"], r["n_positive"], r["n_ties"]) == (9, 1, 0)
    assert r["p"] == pytest.approx(22 / 1024)                                     # 2 * (1 + 10) / 2**10
    r = family.sign_test([-1, -1, 0, 0, 1])
    assert r["n_used"] == 3 and r["n_ties"] == 2 and r["p"] == pytest.approx(1.0)
    assert family.sign_test([0, 0])["p"] == 1.0
    assert family.wilcoxon_p([0, 0, 0]) is None


def test_family_holm_and_threshold():
    ds = [(-0.2, -0.01, 0.01)] * 8
    f = family.test_family(_rows(ds))
    m = {x["comparator"]: x for x in f["main"]["members"]}
    assert f["main"]["tested"] and m["age gate"]["n_negative"] == 8
    assert m["age gate"]["p"] == pytest.approx(2 / 256) and m["age gate"]["p_holm"] == pytest.approx(3 * 2 / 256)   # three equal p-values
    assert m["E7"]["n_positive"] == 8
    few = family.test_family(_rows(ds[:5]))
    assert not few["main"]["tested"] and few["main"]["n_links"] == 5
    q = family.test_family(_rows(ds, qual=[True] * 5 + [False] * 3))
    assert q["n_qualifying"] == 5 and not q["main"]["tested"]


def test_one_link_per_device():
    ds = [(-0.1, 0, 0)] * 7
    rows = _rows(ds, devices=["x", "x", "y", "z", "z", "w", "v"])
    sub = family.one_per_device(rows)
    assert [r["key"] for r in sub] == ["k00", "k02", "k03", "k05", "k06"]
    f = family.test_family(rows)
    assert f["main"]["tested"] and not f["sensitivity_one_link_per_device"]["tested"]


def test_sentences_logic():
    win = family.test_family(_rows([(-0.3, -0.2, -0.2)] * 10))
    s = family.sentences(win)
    assert sum(x.startswith("Over the 10 qualifying") for x in s) == 3
    assert not any("did not hold consistently" in x for x in s)
    assert not any("on a par with the logistic baseline" in x for x in s)                                    # E7 significant for the belief
    lose = family.test_family(_rows([(0.1, 0.0, 0.05)] * 6 + [(-0.1, 0.0, -0.05)] * 4))
    s = family.sentences(lose)
    assert any("did not hold consistently" in x for x in s) and any("on a par with the logistic baseline" in x for x in s)
    assert any("on 4 of 10 links" in x for x in s)
    assert any("not greenhouse links" in x for x in s) and any("fixed before any detector output" in x for x in s)
    s = family.sentences(family.test_family(_rows([(-0.1, 0, 0)] * 3)))
    assert any("family is not tested" in x for x in s)


# ----------------------------------------------------------------------------- the table run (synthetic tables)
def _fake_table(seed, qualifies=True):
    rng = np.random.default_rng(seed)
    mb, ma, me2, me7 = rng.uniform(0, 1, 4)
    det = [dict(name=n, auc=0.5, miss={"0.1": 0.9, "0.2": 0.8, "0.35": 0.65}, native=None)
           for n in ("belief", "age gate (k)", "E2", "E7", "random gate")]
    o = common.outage_stats(synthetic_delivery(300, seed))
    return dict(miss_belief=mb, miss_age_gate=ma, miss_e2=me2, miss_e7=me7, diff=mb - ma, diff_e2=mb - me2,
                diff_e7=mb - me7, ci95=[-1, 1], ci95_e2=[-1, 1], ci95_e7=[-1, 1], p=0.5, p_e2=0.5, p_e7=0.5,
                n_episodes=10, n_resamples_without_S=0, detectors=det, qualifies=qualifies,
                calibration=dict(mean_g=0.1, outcome_rate=0.1, difference=0.0, refit=None, after=None),
                channel=dict(n_slots=300, loss_pct=o["loss_pct"], outages=o),
                strata=dict(n_pool=100, F=50, V=40, S=10, n_held=50, n_outage_episodes=12, n_episodes_with_S=5))


def test_table_run_prints_hashes_and_flags(tmp_path, monkeypatch, capsys):
    keys = [f"gw_dev{i}_100" for i in range(7)]
    doc = dict(n_links=7, qualification="q", excluded=[], links=[
        dict(key=k, gateway="gw", device=f"dev{i}", n_slots_native=37_600, n_slots_used=37_600,
             delivery_file=f"link_{k}.csv") for i, k in enumerate(keys)])
    tabs = {k: _fake_table(i, qualifies=(i != 3)) for i, k in enumerate(keys)}

    def fake_one(args):
        key = args[0]
        if key == keys[6]:
            return key, None, "ValueError: synthetic failure"
        return key, tabs[key], None
    monkeypatch.setattr(links, "verify_inputs", lambda work: (doc, []))
    monkeypatch.setattr(RR, "_one", fake_one)
    a = type("A", (), dict(work=str(tmp_path), out=str(tmp_path / "tables"), jobs=1))
    assert RR.cmd_tables(a) == 0
    out = capsys.readouterr().out
    js, tx = tmp_path / "tables" / RR.OUT_JSON, tmp_path / "tables" / RR.OUT_TXT
    assert common.sha256_file(str(js)) in out and common.sha256_file(str(tx)) in out
    assert "links built: 6 of 7" in out and "qualifying links: 5" in out
    assert f"{keys[3]}: does not qualify" in out and f"{keys[6]}: build failed" in out
    for k in keys:                                                                 # no value of any table is printed
        assert f"{100 * tabs[k]['miss_belief']:.2f}" not in out
    r = json.loads(js.read_text())
    assert r["family"]["main"]["n_links"] == 5 and not r["family"]["main"]["tested"]
    assert len(r["per_link"]) == 7 and r["per_link"][3]["marked"] and r["per_link"][6]["build_error"]
    assert "Fixed sentences" in tx.read_text()
    assert RR.cmd_tables(a) == 1                                               # never rewritten
    monkeypatch.setattr(links, "verify_inputs", lambda work: (doc, ["changed"]))
    a.out = str(tmp_path / "other")
    assert RR.cmd_tables(a) == 1 and not os.path.exists(a.out)


# ----------------------------------------------------------------------------- published simulated cells
@needs_raw
def test_validation_on_published_cells():
    full = os.environ.get("REALLINKS_FULL") == "1"
    rep = RR.validate(n_boot=10_000 if full else 200, regimes=("burst", "chronic") if full else ("chronic",))
    for rg, x in rep.items():
        assert x["n_differ"] == 0, (rg, x["differences"])
        assert not x["refit"]


@needs_raw
def test_compute_all_parallel_is_deterministic(tmp_path):
    os.makedirs(tmp_path / "inputs")
    items = []
    for i, seed in enumerate((11, 12)):
        d = synthetic_delivery(23_400 + 50 * i, seed, p_bad=0.08)
        name = f"link_s{i}.csv"
        common.write_text(str(tmp_path / "inputs" / name), links.delivery_csv(d))
        items.append(dict(key=f"s{i}", gateway="g", device=f"d{i}", n_slots_native=len(d), n_slots_used=len(d),
                          delivery_file=name))
    doc = dict(n_links=2, qualification="q", excluded=[], links=items)
    r1 = RR.compute_all(doc, str(tmp_path), n_boot=10, jobs=1)
    r2 = RR.compute_all(doc, str(tmp_path), n_boot=10, jobs=2)
    assert common.dumps(r1) == common.dumps(r2)
    assert all(e["built"] for e in r1["per_link"])
    RR.to_text(r1)
