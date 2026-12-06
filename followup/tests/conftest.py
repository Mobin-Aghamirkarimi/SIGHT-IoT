import hashlib
import os
import shutil
import sys

import pytest

HERE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, HERE)

import cells_followup as F  # noqa: E402

RUNNER = F.RUNNER
RAW = os.path.join(F.C.REPO, "data", "d1_series", "chronic", "IoT_Cleaned_ForLLM.csv")


def runner_state():
    """relative path -> SHA-256 of every file of the frozen package (caches excluded)."""
    out = {}
    for root, dirs, files in os.walk(RUNNER):
        dirs[:] = [d for d in dirs if d not in ("__pycache__", ".pytest_cache", ".venv") and not d.startswith("results")]
        for f in files:
            if f.endswith(".pyc"):
                continue
            fp = os.path.join(root, f)
            with open(fp, "rb") as fh:
                out[os.path.relpath(fp, RUNNER)] = hashlib.sha256(fh.read()).hexdigest()
    return out


@pytest.fixture(scope="session")
def runner_before():
    return runner_state()


class Interrupting:
    """Mock model that raises KeyboardInterrupt at a given call (a power cut in the middle of a block)."""

    def __init__(self, at):
        import backends
        self.at, self.n = at, 0
        self.base = backends.MockBackend()

    def __getattr__(self, k):
        return getattr(self.base, k)

    def generate(self, *a, **kw):
        self.n += 1
        if self.n == self.at:
            raise KeyboardInterrupt
        return self.base.generate(*a, **kw)


@pytest.fixture(scope="session")
def mock_main(tmp_path_factory):
    """A results folder of the main study made with the frozen package and the mock model: G-1, G-2, G-5, G-6, with
    the extension block closed (so that score.py scores the base samples)."""
    import run_llm as RL
    out = str(tmp_path_factory.mktemp("main"))
    old = sys.argv
    try:
        for r in ("G-1", "G-2", "G-5", "G-6"):
            sys.argv = ["run_llm.py", "run", r, "--backend", "mock", "--out", out]
            RL.main()
    finally:
        sys.argv = old
    RL.close_extension(out)
    return out


@pytest.fixture(scope="session")
def e2e(tmp_path_factory, mock_main, runner_before):
    """The whole follow-up with the mock model: interrupted at call 30,000 (inside F-R02), a copy of that state kept,
    then resumed with the same command until every block is complete."""
    import backends
    import run_followup as R
    base = tmp_path_factory.mktemp("fu")
    out, partial = str(base / "results_followup"), str(base / "partial")
    args = ["run", "--backend", "mock", "--out", out, "--main-out", mock_main, "--no-score"]
    orig = backends.make
    stopper = Interrupting(30_000)
    backends.make = lambda name, **kw: stopper if name == "mock" else orig(name, **kw)
    try:
        with pytest.raises(KeyboardInterrupt):
            R.main(args)
    finally:
        backends.make = orig
    shutil.copytree(out, partial)
    R.main(args)
    return dict(out=out, partial=partial, main=mock_main, calls_before_stop=stopper.n)


@pytest.fixture(scope="session")
def complete_main(tmp_path_factory):
    """A finished main study made with the frozen package and the mock model: every planned run complete, scored and
    packed by run_all.py itself (results/ and results_<date>.zip in one folder)."""
    import subprocess
    base = tmp_path_factory.mktemp("complete_main")
    out = os.path.join(str(base), "results")
    r = subprocess.run([sys.executable, os.path.join(RUNNER, "run_all.py"), "--backend", "mock", "--out", out,
                        "--boot", "20"], capture_output=True, text=True, cwd=str(base),
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return str(base)
