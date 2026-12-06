"""Row-level equality with an independent second implementation of the estimator on all 15,168 pool slots of
both regimes.  Because D1 is licensed under CC BY-ND 4.0, derived row CSVs are not redistributed; instead,
tests/reference/REFERENCE_SHA256.json stores the SHA-256 digests of the independent reference in canonical form."""
import hashlib
import json
import os

import pytest

from conftest import RAW, REFERENCE

CANON_COLS = [
    "slot",
    "row_uid",
    "delivered",
    "k",
    "episode",
    "stratum",
    "r",
    "g",
    "flag_c003",
    "flag_c005",
    "flag_c010",
    "tree_Fan",
    "tree_Watering",
    "tree_WaterPump",
    "true_Fan",
    "true_Watering",
    "true_WaterPump",
]


def _load_digests():
    with open(os.path.join(REFERENCE, "REFERENCE_SHA256.json"), encoding="utf-8") as f:
        return json.load(f)


def _fmt12(v):
    x = float(v)
    if x == 0.0:
        x = 0.0
    return f"{x:.12g}"


def canonical_rows_sha256(df):
    h = hashlib.sha256()
    h.update((",".join(CANON_COLS) + "\n").encode("utf-8"))
    for i in range(len(df)):
        row = df.iloc[i]
        parts = [
            str(int(row["slot"])),
            str(int(row["row_uid"])),
            str(int(row["delivered"])),
            str(int(row["k"])),
            str(int(row["episode"])),
            str(row["stratum"]),
            _fmt12(row["r"]),
            _fmt12(row["g"]),
            str(int(row["flag_c003"])),
            str(int(row["flag_c005"])),
            str(int(row["flag_c010"])),
            str(row["tree_Fan"]),
            str(row["tree_Watering"]),
            str(row["tree_WaterPump"]),
            str(row["true_Fan"]),
            str(row["true_Watering"]),
            str(row["true_WaterPump"]),
        ]
        h.update((",".join(parts) + "\n").encode("utf-8"))
    return h.hexdigest()


def canonical_votes_nontie_sha256(df):
    h = hashlib.sha256()
    h.update(b"slot,votes_Fan,votes_Watering,votes_WaterPump\n")
    sub = df.loc[df["nb_tie5"].to_numpy() == 0]
    for s, f, w, p in zip(sub["slot"], sub["votes_Fan"], sub["votes_Watering"], sub["votes_WaterPump"]):
        h.update(f"{int(s)},{int(f)},{int(w)},{int(p)}\n".encode("utf-8"))
    return h.hexdigest(), int(len(sub))


@pytest.mark.parametrize("regime", ["burst", "chronic"])
def test_rows_equal_the_second_implementation(built, regime):
    if not os.path.exists(RAW):
        pytest.skip("D1 not present; run data/fetch_d1.sh and reproduce.sh data")
    df = built[regime][0]
    rec = _load_digests()["regimes"][regime]
    assert len(df) == rec["rows"] == 15168
    got = canonical_rows_sha256(df)
    assert got == rec["canonical_rows_sha256"], (
        f"{regime}: canonical rows SHA-256 mismatch (got {got}, expected {rec['canonical_rows_sha256']})"
    )


@pytest.mark.parametrize("regime", ["burst", "chronic"])
def test_neighbour_votes_equal_the_second_implementation_except_distance_ties(built, regime):
    """The estimator uses the tie rule (distance, knowledge-base slot index); the second implementation used the
    library order.  Votes must match the recorded reference digest on every row without a tie at the fifth neighbour."""
    if not os.path.exists(RAW):
        pytest.skip("D1 not present; run data/fetch_d1.sh and reproduce.sh data")
    df = built[regime][0]
    rec = _load_digests()["regimes"][regime]
    got, n_nontie = canonical_votes_nontie_sha256(df)
    assert n_nontie == rec["nontie_row_count"]
    assert got == rec["canonical_votes_nontie_sha256"], (
        f"{regime}: non-tie votes SHA-256 mismatch (got {got}, expected {rec['canonical_votes_nontie_sha256']})"
    )


@pytest.mark.parametrize("regime,n_s,sel", [("burst", 390, (6, 0.0)), ("chronic", 426, (6, 0.0))])
def test_counts_and_selection(built, regime, n_s, sel):
    if not os.path.exists(RAW):
        pytest.skip("D1 not present; run data/fetch_d1.sh and reproduce.sh data")
    df, _, meta = built[regime]
    assert (df["stratum"] == "S").sum() == n_s == meta["N_h"]["S"]
    assert (meta["estimator"]["h"], meta["estimator"]["f"]) == sel
    held = df["k"] > 0
    assert not df.loc[~held, ["flag_c003", "flag_c005", "flag_c010", "flag_markov"]].to_numpy().any()
    assert (df.loc[~held, "r"] == 0).all()
