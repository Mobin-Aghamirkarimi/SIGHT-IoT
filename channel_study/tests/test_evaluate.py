"""Reproduction of published numbers on the two simulated regimes: Table IV, the per-realization detector and controller
figures of the study package (published realization and two fresh realizations), and the sequential local-bus
accounting of the published realization."""
import json
import os

import numpy as np
import pytest

import paths
import baselines
import channel
import evaluate

PUBLISHED = os.path.join(paths.PAPER, "results", "cpu_reference", "realisations.json")
TABLE_IV = {"burst": dict(N_F=12387, N_V=2391, N_S=390, n_episodes=274, n_episodes_S=24, kb_delivered=18335, blocks=293),
            "chronic": dict(N_F=6422, N_V=8320, N_S=426, n_episodes=3456, n_episodes_S=201, kb_delivered=9764,
                            blocks=304)}
# sequential accounting of the published realization (actuator keeps the controller's last command), percent:
# 5-NN majority, control-law tree; identical with and without the belief gate
SEQUENTIAL = {"burst": (3.01, 2.58), "chronic": (3.93, 2.82)}
KEYS = {"loss_rate_pool": "loss_pool", "n_held": "n_held", "n_S": "N_S", "pi_S": "pi_S", "h": "h", "f": "f",
        "calibration_difference": "cal_diff", "flag at c=0.05, % of held": "q_c050", "miss at c=0.05": "m_c050"}
for _a, _b in (("belief", "belief"), ("age gate", "age"), ("E2", "e2"), ("E7", "e7")):
    KEYS[f"AUC {_a}"], KEYS[f"miss at 20% {_a}"] = f"auc_{_b}", f"miss20_{_b}"
for _a, _b in (("REF-Hold", "refhold"), ("5-NN majority, gated", "vote_gated"), ("5-NN majority, ungated", "vote_ungated"),
               ("control-law tree, gated", "tree_gated"), ("control-law tree, ungated", "tree_ungated")):
    KEYS[f"HAR {_a}"], KEYS[f"HAR-hold {_a}"], KEYS[f"AV {_a}"] = f"har_{_b}", f"harh_{_b}", f"av_{_b}"


def published():
    with open(PUBLISHED, encoding="utf-8") as f:
        return json.load(f)


def assert_same(ours, ref):
    n = 0
    for k_ref, k in KEYS.items():
        if k_ref in ref:
            assert ours[k] == ref[k_ref], (k, ours[k], ref[k_ref])
            n += 1
    assert n >= 30


@pytest.fixture(scope="module", params=["burst", "chronic"])
def seed42(request):
    regime = request.param
    d = channel.simulate(paths.CELLS[f"A-{regime}"], paths.PUBLISHED_SEED)
    out, A = evaluate.evaluate(d, arrays=True)
    return regime, d, out, A


def test_table_iv(seed42):
    regime, d, o, _ = seed42
    for k, v in TABLE_IV[regime].items():
        if k != "blocks":
            assert o[k] == v, k
    pool = np.arange(paths.N_SLOTS - paths.KB_SLOTS)
    fresh = d[paths.KB_SLOTS:]
    assert len(np.unique((pool // 50)[fresh])) == TABLE_IV[regime]["blocks"]
    assert o["refit"] == 0 and o["error"] == "" and o["evaluable"] == 1


def test_equals_package_and_label_does_not_matter(seed42):
    """evaluate() (regime label burst) equals realisations.one_realisation with the other label, and the published
    figures of the package."""
    import realisations
    regime, d, o, _ = seed42
    other = realisations.one_realisation("greenhouse", "chronic" if regime == "burst" else "burst", delivery=d)
    assert_same(o, other)
    assert_same(o, published()[f"greenhouse/{regime}"]["published"])


@pytest.mark.parametrize("regime", ["burst", "chronic"])
@pytest.mark.parametrize("seed", [20261118, 20261217])
def test_fresh_realizations_equal_package(regime, seed):
    ref = [r for r in published()[f"greenhouse/{regime}"]["realisations"] if r["seed"] == seed][0]
    o = evaluate.evaluate(channel.simulate(paths.CELLS[f"A-{regime}"], seed))
    assert_same(o, ref)


def test_sequential_local_bus(seed42):
    regime, d, o, A = seed42
    rows = {r["config"]: r for r in baselines.local_bus_rows(A)}
    vote, tree = SEQUENTIAL[regime]
    for g in ("ungated", "gated"):
        assert round(100 * rows[f"local bus, 5-NN vote, {g}"]["state_error"], 2) == vote
        assert round(100 * rows[f"local bus, tree, {g}"]["state_error"], 2) == tree
    assert rows["local bus, tree, ungated"]["command_share"] == 1.0


def test_class_a_at_the_node_unregistered_seed():
    """Class A at the node on a seed outside every seed range of the study: a downlink exactly after a delivered,
    not erased uplink; commands held between downlinks; the tree on the node uses no downlink."""
    seed = 999000171
    cell = paths.CELLS["A-chronic"]
    d = channel.simulate(cell, seed)
    o, A = evaluate.evaluate(d, arrays=True)
    rows = {r["config"]: r for r in baselines.node_rows(cell, seed, A)}
    state, _, _ = channel.slot_states(paths.N_SLOTS, cell["args"], seed)
    dl = (d & (channel.downlink_uniforms(seed) > channel.erasure(cell, state)))[paths.KB_SLOTS:]
    share = rows["Class A at the node, tree"]["command_share"]
    assert share == float(dl.mean()) and share <= 1 - o["loss_pool"]
    days = (paths.N_SLOTS - paths.KB_SLOTS) / paths.SLOTS_PER_DAY
    assert rows["Class A at the node, 5-NN vote"]["downlinks_per_day"] == float(d[paths.KB_SLOTS:].sum() / days)
    a0 = A["y_all"][paths.KB_SLOTS - 1]
    z = A["z"][paths.KB_SLOTS:]
    held, wrong = a0.copy(), np.zeros(len(dl), bool)       # slot-by-slot reference of the hold logic
    for t in range(len(dl)):
        if dl[t]:
            held = z[t].copy()
        wrong[t] = np.any(held != A["y_pool"][t])
    assert rows["Class A at the node, tree"]["state_error"] == float(wrong.mean())
    assert rows["tree on the node"]["state_error"] == float(np.any(z != A["y_pool"], axis=1).mean())


def test_hold_last_command_by_hand():
    cmd = np.array([[-1, -1], [1, -1], [-1, 0], [-1, -1]])
    y = np.array([[0, 1], [1, 1], [1, 0], [0, 0]])
    a0 = np.array([0, 1])
    assert baselines.hold_last_command(cmd, a0, y).tolist() == [False, False, False, True]


def test_node_token_equals_build(seed42):
    regime, d, o, A = seed42
    z, y = evaluate.node_token(d)
    assert np.array_equal(z, A["z"]) and np.array_equal(y, A["y_all"])


def test_cost_formulas(seed42):
    _, _, o, _ = seed42
    for c, t in ((0.05, "050"), (0.10, "100"), (0.03, "030")):
        w = (1 - c) / c
        assert o[f"cost_never_c{t}"] == w * o["N_S"]
        assert o[f"cost_all_c{t}"] == o["N_V"]
        flagged_v = o[f"q_c{t}"] * o["n_held"] - (1 - o[f"m_c{t}"]) * o["N_S"]
        assert o[f"cost_belief_c{t}"] == pytest.approx(w * o[f"m_c{t}"] * o["N_S"] + flagged_v, rel=1e-12)
    assert o["av_all"] == o["pi_F"]
    assert o["av_belief"] == pytest.approx(o["av_vote_gated"], abs=1e-12)


def test_build_error_is_recorded():
    d = np.zeros(paths.N_SLOTS, bool)
    d[paths.KB_SLOTS + 5] = True                 # no delivery before the pool: the build of the package stops
    o = evaluate.evaluate(d)
    assert o["error"].startswith("AssertionError")
