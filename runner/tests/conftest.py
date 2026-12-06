import os
import sys

import pytest

RUNNER = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, RUNNER)

import config as C  # noqa: E402

SHIPPED_WORK = C.WORK_DIR
REFERENCE = os.path.join(os.path.dirname(__file__), "reference")   # SHA-256 digests of an independent second implementation
SNAP = os.path.join(os.path.dirname(__file__), "snapshots")


RAW = os.path.join(C.REPO, "data", "d1_series", "chronic", "IoT_Cleaned_ForLLM.csv")


@pytest.fixture(scope="session")
def built(tmp_path_factory):
    """Rebuilds both greenhouse cells from the raw series into a temporary work directory."""
    if not os.path.exists(RAW):
        pytest.skip("D1 not present; run data/fetch_d1.sh and reproduce.sh data")
    import prepare
    tmp = str(tmp_path_factory.mktemp("work"))
    old = C.WORK_DIR
    C.WORK_DIR = tmp
    try:
        out = {rg: prepare.build("greenhouse", rg, verbose=False) for rg in ("burst", "chronic")}
    finally:
        C.WORK_DIR = old
    out["_dir"] = tmp
    return out


@pytest.fixture()
def shipped():
    """The tests of the GPU step use the shipped work orders (runner/work)."""
    assert os.path.exists(C.work_path("greenhouse", "chronic")), "run prepare.py first"
    return SHIPPED_WORK


@pytest.fixture()
def cfg_chronic():
    import run_llm
    wo, meta, cfg = run_llm.load_cell("greenhouse", "chronic")
    return wo, meta, cfg


@pytest.fixture(scope="session")
def full_mock(tmp_path_factory):
    """The runs of dataset D1 with the mock backend: G-1 (69,600), G-2 (12,000), G-5 (18,000)."""
    out = str(tmp_path_factory.mktemp("full"))
    import sys
    import run_llm as RL
    old = sys.argv
    try:
        for run_ in ("G-1", "G-2", "G-5"):
            sys.argv = ["run_llm.py", "run", run_, "--backend", "mock", "--out", out]
            RL.main()
    finally:
        sys.argv = old
    return out


@pytest.fixture(scope="session")
def full_closed(full_mock, tmp_path_factory):
    """A copy of the full mock run with the extension block G-X closed before it started (base samples)."""
    import shutil
    import run_llm as RL
    out = str(tmp_path_factory.mktemp("full_closed") / "o")
    shutil.copytree(full_mock, out)
    RL.close_extension(out)
    return out


@pytest.fixture(scope="session")
def full_score(full_closed):
    import score as S
    return S.score_all(full_closed, n_boot=200)


@pytest.fixture(scope="session")
def cpu():
    if not os.path.exists(RAW):
        pytest.skip("D1 not present; run data/fetch_d1.sh and reproduce.sh data")
    import score as S
    return {rg: S.cpu_tables("greenhouse", rg, n_boot=30) for rg in ("burst", "chronic")}


@pytest.fixture(scope="session")
def full_mock_ext(full_mock, tmp_path_factory):
    """A copy of the full mock run plus the extension block G-X (38,592 mock calls)."""
    import shutil
    import sys
    import run_llm as RL
    out = str(tmp_path_factory.mktemp("full_ext") / "o")
    shutil.copytree(full_mock, out)
    old = sys.argv
    try:
        sys.argv = ["run_llm.py", "run", "G-X", "--backend", "mock", "--out", out]
        RL.main()
    finally:
        sys.argv = old
    return out
