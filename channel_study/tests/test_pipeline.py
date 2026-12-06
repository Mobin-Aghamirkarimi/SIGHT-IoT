"""End-to-end run of the main blocks on a reduced design (two channels, one subset cell, three remedies, test seeds
outside every seed range of the study, synthetic link tables): every output file, the readings and the figures are
produced and the outputs do not depend on the number of workers."""
import os
import re

import numpy as np
import pytest

import paths

SEEDS = dict(sweep=999000161, fresh=999000162, published=999000163)


@pytest.fixture(scope="module")
def reduced(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    root = tmp_path_factory.mktemp("pipeline")
    mp.setattr(paths, "WORK", str(root / "work"))
    mp.setattr(paths, "OUT", str(root / "out"))
    mp.setattr(paths, "SWEEP_SEEDS", [SEEDS["sweep"]])
    mp.setattr(paths, "FRESH_SEEDS", [SEEDS["fresh"]])
    mp.setattr(paths, "PUBLISHED_SEED", SEEDS["published"])
    mp.setattr(paths, "CHANNEL_IDS", ["O(0.20, 50)", "M(0.60)"])
    mp.setattr(paths, "SUBSET_IDS", ["M(0.60)"])
    mp.setattr(paths, "MAIN_TABLE_IDS", ["A-burst", "A-chronic", "M(0.60)"])
    mp.setattr(paths, "REBUILT_BASELINES", ["rep3", "chg3", "conf2"])
    import baselines
    import figures
    import links_channel
    import summarize
    import sweep
    cut = dict(steps=[])
    rows = sweep.run(cut, workers=4)
    sweep_rows = summarize.read_rows(os.path.join(paths.OUT, "sweep_realizations.csv"))
    baselines.run(cut, sweep_rows, workers=4)
    # synthetic stand-ins for the real-link tables (the real-link fits are not computed in the tests)
    ch, fit, uni = [], [], []
    for k, (seed, loss) in enumerate(((1, 0.6), (2, 0.9))):
        d = np.random.default_rng([SEEDS["sweep"], seed]).random(paths.N_SLOTS) > loss
        info = dict(key=f"syn{k}", device=f"dev{k}", t3=k == 1, n_slots_native=len(d), days=130.0, period_s=300.0,
                    sf_mode=12, rssi_med=-107.0 - k * 5, snr_med=-10.0)
        ch.append(links_channel.channel_row(info, d))
        fit.append(links_channel.fit_row(info["key"], d))
        uni.append(dict(key=info["key"], device=info["device"], frames_other_gateways=k * 3,
                        union_minus_single_points=-0.05 * k))
    paths.write_csv(os.path.join(paths.OUT, "links_channel.csv"), ch)
    paths.write_csv(os.path.join(paths.OUT, "links_gefit.csv"), fit)
    paths.write_csv(os.path.join(paths.OUT, "links_union_counts.csv"), uni)
    summarize.run()
    figures.run()
    yield root, rows
    mp.undo()


def test_outputs_exist(reduced):
    root, rows = reduced
    out = root / "out"
    for f in ("sweep_realizations.csv", "anchors.csv", "sweep_cells.csv", "sweep_stats.csv", "baselines_realizations.csv",
              "baselines_summary.csv", "classA.csv", "airtime.csv", "readings.md", "figures/a_decision_stale.pdf",
              "figures/c_availability_gain.csv", "figures/table_baselines_main.csv"):
        assert (out / f).exists(), f
    assert len(rows) == 4 and all(r["error"] == "" for r in rows)


def test_readings_filled(reduced):
    root, _ = reduced
    text = (root / "out" / "readings.md").read_text()
    for tag in ("S1", "S2.1", "S2.2", "S2.3", "S2.4", "S2.5", "S2.6", "S2.7", "S2.8", "S3.0", "S3.1", "S3.2", "S3.3",
                "S3.4", "S3.5", "S3.6", "S3.7", "S4.1", "S4.2", "S4.4"):
        assert tag in text, tag
    assert "{" not in text and not re.search(r"<[A-Za-z]", text)          # no unfilled placeholder


def test_baseline_rows_and_class_a(reduced):
    import summarize
    root, _ = reduced
    rows = summarize.read_rows(str(root / "out" / "baselines_realizations.csv"))
    v = {(r["cell"], r["seed"], r["variant"]) for r in rows}
    for cell in ("A-burst", "A-chronic"):
        for s in (SEEDS["fresh"], SEEDS["published"]):
            for b in ("base", "rep3", "chg3", "conf2", "tok", "sod1", "sod3"):
                assert (cell, s, b) in v
    assert ("A-chronic", SEEDS["fresh"], "rep3c") in v and ("A-burst", SEEDS["fresh"], "rep3c") not in v
    assert ("M(0.60)", SEEDS["sweep"], "base") in v and ("M(0.60)", SEEDS["sweep"], "conf2") in v
    for r in rows:
        if r["variant"] in ("rep3", "rep3c", "chg3", "conf2"):
            base = [b for b in rows if (b["cell"], b["seed"], b["variant"]) == (r["cell"], r["seed"], "base")][0]
            assert r["delivery_whole"] >= base["delivery_whole"]
            assert r["pi_S"] <= base["pi_S"] + 0.01
    ca = summarize.read_rows(str(root / "out" / "classA.csv"))
    assert len(ca) == 2 * 2 * 7


def test_same_outputs_with_one_worker(reduced, tmp_path, monkeypatch):
    import sweep
    root, _ = reduced
    monkeypatch.setattr(paths, "SWEEP_SEEDS", [SEEDS["sweep"]])
    monkeypatch.setattr(paths, "CHANNEL_IDS", ["O(0.20, 50)", "M(0.60)"])
    monkeypatch.setattr(paths, "WORK", str(tmp_path / "work"))  # computed again, in one process
    monkeypatch.setattr(paths, "OUT", str(tmp_path))
    sweep.run(dict(steps=[]), workers=1)
    assert (tmp_path / "sweep_realizations.csv").read_bytes() == (root / "out" / "sweep_realizations.csv").read_bytes()
