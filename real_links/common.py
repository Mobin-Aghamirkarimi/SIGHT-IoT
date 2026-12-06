"""common.py - constants and small helpers shared by the programs of this folder.

The detector computation itself is not in this folder: it is imported from the study package (../runner), whose files
are only read, so that every link is scored by exactly the code path of the D1 cells.
"""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def _runner_dir():
    """The folder of the study package: $SIGHT_RUNNER, else ../runner (repository layout)."""
    for d in (os.environ.get("SIGHT_RUNNER"), os.path.join(os.path.dirname(HERE), "runner")):
        if d and os.path.isfile(os.path.join(d, "estimator.py")) and os.path.isfile(os.path.join(d, "score.py")):
            return os.path.abspath(d)
    sys.exit("The study package (estimator.py, score.py) was not found in ../runner. Set SIGHT_RUNNER to its folder.")


RUNNER = _runner_dir()
if RUNNER not in sys.path:
    sys.path.insert(0, RUNNER)

# ----------------------------------------------------------------------------- archive
ARCHIVE_NAME = "LoED_LoRaWAN_at_edge_dataset.zip"
ARCHIVE_URL = "https://zenodo.org/api/records/4121430/files/LoED_LoRaWAN_at_edge_dataset.zip/content"
ARCHIVE_SHA256 = "8960cc3ad25b8bd3c99a5d9f371b191bae25e2bd5ca8b9f0cedd5fa4452cf3f3"
ARCHIVE_CITATION = ("L. Bhatia, M. Breza, R. Marfievici, J. A. McCann, LoED: The LoRaWAN at the Edge Dataset, "
                    "Proc. DATA '20, 2020; Zenodo, doi:10.5281/zenodo.4121430 (CC BY 4.0)")

# ----------------------------------------------------------------------------- link rule
PERIOD_S, PERIOD_TOL_S = 300.0, 1.0      # one slot = one five-minute report
MIN_SLOTS = 37_500                       # frame-counter slots a segment must cover
MAX_SLOTS = 37_920                       # longer segments: their first 37,920 slots (length of the D1 series)
KB_SLOTS = 22_752                        # knowledge base = slots [0, 22,752); pool = [22,752, n_L)
EXCLUDED = [dict(gateway="0000024b0b031c97", device="14000006",
                 reason="the link of the D1 cell under the real trace; scored on its own, never pooled")]

# ----------------------------------------------------------------------------- qualification and family
QUAL_MIN_S, QUAL_MIN_EPISODES = 20, 10   # a link qualifies with >= 20 S rows in >= 10 outage episodes of its pool
FAMILY_MIN_LINKS = 6                     # the family is tested only with >= 6 qualifying links
MATCHED_RATE = 0.20                      # miss of S at a matched 20 % of held readings
COMPARATORS = [("age gate", "age gate (k)"), ("E2", "E2 (FBS-style"), ("E7", "E7 (logistic regression")]
ALPHA = 0.05


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(fp, lf=True):
    """SHA-256 of a file; text files are hashed with line endings normalised to LF (as in the study package)."""
    with open(fp, "rb") as f:
        b = f.read()
    return sha256_bytes(b.replace(b"\r\n", b"\n") if lf else b)


def sha256_file_raw(fp, chunk=1 << 22):
    h = hashlib.sha256()
    with open(fp, "rb") as f:
        for blk in iter(lambda: f.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def dumps(obj):
    """Canonical JSON text (sorted keys, LF, trailing newline): the bytes that are hashed."""
    return json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=True, allow_nan=True) + "\n"


def write_text(fp, txt, exclusive=False):
    os.makedirs(os.path.dirname(os.path.abspath(fp)), exist_ok=True)
    with open(fp, "x" if exclusive else "w", encoding="utf-8", newline="\n") as f:
        f.write(txt)
    return sha256_bytes(txt.encode("utf-8"))


def outage_stats(d):
    """Outage statistics of a delivery indicator (True = delivered).  Outage = maximal run of undelivered slots."""
    import numpy as np
    d = np.asarray(d, bool)
    x = np.concatenate([[1], d.astype(int), [1]])
    starts = np.flatnonzero((x[1:-1] == 0) & (x[:-2] == 1))
    ends = np.flatnonzero((x[1:-1] == 0) & (x[2:] == 1))
    L = ends - starts + 1
    out = dict(n=int(len(d)), loss_pct=float(100 * (1 - d.mean())), n_outages=int(len(L)))
    if len(L):
        out.update(mean_len=float(L.mean()), median_len=float(np.median(L)), p90_len=float(np.percentile(L, 90)),
                   max_len=int(L.max()), share_len1_pct=float(100 * np.mean(L == 1)), n_ge6=int((L >= 6).sum()),
                   n_ge12=int((L >= 12).sum()), lost_in_ge6_pct=float(100 * L[L >= 6].sum() / max(1, L.sum())))
    prev, cur = d[:-1], d[1:]
    out["p_loss_after_loss"] = float(100 * np.mean(~cur[~prev])) if (~prev).any() else float("nan")
    out["p_loss_after_ok"] = float(100 * np.mean(~cur[prev])) if prev.any() else float("nan")
    return out
