"""The dataset / regime plug-in interface: stubs are loud, and a toy plug-in runs through prepare.py."""
import numpy as np
import pandas as pd
import pytest

import config as C
import datasets
import prepare


def test_stubs_raise_clearly():
    with pytest.raises(NotImplementedError):
        datasets.load("agc", "trace")
    with pytest.raises(NotImplementedError):
        datasets.REGIMES[("greenhouse", "trace")](None)
    with pytest.raises(KeyError):
        datasets.load("greenhouse", "nonsense")


def test_greenhouse_series_is_the_same_in_both_regime_files(built):
    a, da = datasets.load("greenhouse", "burst")
    b, db = datasets.load("greenhouse", "chronic")
    cols = a.signals + a.actuators
    assert a.df[cols].equals(b.df[cols]) and not np.array_equal(da, db)
    # the derived held value and age equal the columns stored by the simulator
    import estimator as est
    s = est.derive(b, db)
    assert np.array_equal(s["k"], b.df["consecutive_failures"].to_numpy())
    assert np.allclose(s["xh"], b.df[["received_" + c for c in b.signals]].to_numpy(float))


def test_toy_plugin_end_to_end(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    n = 6000
    def ar1(mu, sd):                                 # mean-reverting, so the actuators keep switching
        z = np.zeros(n)
        e = rng.normal(0, sd, n)
        for t in range(1, n):
            z[t] = 0.95 * z[t - 1] + e[t]
        return np.clip(mu + z, 0, 100).round()
    a, b = ar1(55, 3.0), ar1(45, 2.0)
    df = pd.DataFrame(dict(a=a, b=b, u=np.where(a > 55, "ON", "OFF"), v=np.where((b < 45) & (a > 30), "ON", "OFF")))

    def load_toy(regime=None):
        return datasets.Series(name="toy", df=df, signals=["a", "b"], actuators=["u", "v"],
                               signal_text=[("A", ""), ("B", " %")], actuator_keys=["U", "V"],
                               role_text="You control a toy plant.", actuator_gloss="Actuators: U, V.",
                               slot_minutes=1.0, tree_depth="select")

    def toy_delivery(series):
        d = np.random.default_rng(1).random(series.n) > 0.5
        d[0] = True
        d[series.kb_n - 1] = True
        return d
    monkeypatch.setitem(datasets.DATASETS, "toy", load_toy)
    monkeypatch.setitem(datasets.REGIMES, ("toy", "half"), toy_delivery)
    monkeypatch.setattr(C, "WORK_DIR", str(tmp_path))
    monkeypatch.setattr(C, "S_CAP", 100)
    full, wo, meta = prepare.build("toy", "half", verbose=False)
    assert meta["estimator"]["tree_depth"] in (2, 3, 4) and meta["estimator"]["depth_info"]["n_test"] > 0
    assert meta["n_pool"] == 2400 and len(wo) == meta["samples"]["n2400"]["n"]
    assert set(wo["stratum"]) == {"F", "V", "S"}
    import prompts
    import run_llm
    w2, m2, cfg = run_llm.load_cell("toy", "half")
    row = w2.iloc[0].to_dict()
    row["permflag"] = row["permflag_n2400"]
    p = prompts.build_prompt(row, "C5", cfg)
    assert "You control a toy plant." in p and '"U": "ON|OFF|ABSTAIN"' in p
    assert prompts.answer_schema(cfg)["required"] == ["U", "V"]
