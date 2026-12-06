#!/usr/bin/env python3
"""Rebuild the frozen prompt inputs (work orders and reference side files) that contain rows of the D1 series.

    python data/prepare_inputs.py [--check-only]

These files are not distributed because the D1 source is licensed without permission to share adapted material.
They are rebuilt here from data/d1_series/ (see data/derive_d1.py) with the programs that built them:

    runner:   prepare.py ; prepare.py --ext ; prepare_extra.py --cell greenhouse trace
    followup: prepare_followup.py          (40 work orders of fresh loss realisations, about 6 minutes)

Every file of runner/work and followup/work is then compared with the SHA-256 recorded in
channel_study/frozen.sha256 (line endings normalised to LF); exit status 1 on any difference.
Files that already exist with the recorded SHA-256 are not rebuilt.
"""
import argparse
import hashlib
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PS = os.path.dirname(HERE)
LIST = os.path.join(PS, "channel_study", "frozen.sha256")


def sha_lf(fp):
    return hashlib.sha256(open(fp, "rb").read().replace(b"\r\n", b"\n")).hexdigest()


def recorded():
    out = {}
    for line in open(LIST, encoding="utf-8"):
        if line.strip():
            h, rel = line.split(None, 1)
            rel = rel.strip()
            if "/work/" in rel:
                out[rel] = h
    return out


def status(rec):
    bad = []
    for rel, h in rec.items():
        fp = os.path.join(PS, rel)
        if not os.path.exists(fp):
            bad.append(("missing", rel))
        elif sha_lf(fp) != h:
            bad.append(("changed", rel))
    return bad


def run(cwd, *args):
    print(f"[{os.path.relpath(cwd, PS)}] python {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, *args], cwd=cwd, check=True, stdout=subprocess.DEVNULL)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    rec = recorded()
    bad = status(rec)
    if bad and not a.check_only:
        changed = [rel for kind, rel in bad if kind == "changed"]
        if changed:
            sys.exit("These files exist but differ from their recorded SHA-256; restore them from the artifact:\n  "
                     + "\n  ".join(changed))
        missing = {rel for _, rel in bad}
        runner, followup = os.path.join(PS, "runner"), os.path.join(PS, "followup")
        if any(r.startswith("runner/work/workorder_greenhouse_b") or r.startswith("runner/work/workorder_greenhouse_c")
               or r.startswith("runner/work/refprev_greenhouse_b") or r.startswith("runner/work/refprev_greenhouse_c")
               for r in missing):
            run(runner, "prepare.py")
        if any(r.startswith("runner/work/workorder_ext_") for r in missing):
            run(runner, "prepare.py", "--ext")
        if any("greenhouse_trace" in r for r in missing):
            run(runner, "prepare_extra.py", "--cell", "greenhouse", "trace")
        if any(r.startswith("followup/work/") for r in missing):
            run(followup, "prepare_followup.py")
        bad = status(rec)
    for kind, rel in bad:
        print(f"{kind}: {rel}")
    print(f"{len(rec) - len(bad)} of {len(rec)} frozen input files present with the recorded SHA-256")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
