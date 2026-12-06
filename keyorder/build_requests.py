"""Builds the request files of the field-order test and checks them against the archive of the main study.

    python3 build_requests.py [--runner DIR] [--archive PATH] [--out DIR]

1. Checks the frozen inputs (pinned SHA-256) and the main study's model lock.
2. For every model, regime and condition of the test, rebuilds the frozen-order prompt of each of the 1,500 rows and
   requires that its SHA-256, the request fingerprint, the model digest and the Ollama version equal those stored
   with the answer of the main study (this proves that the requests are the frozen ones).
3. Writes one JSON body per request into out/requests/<block>/<row>.json and an index per block; the bodies of the
   reversed order differ from the frozen ones only in the answer line of the prompt and in the order of the keys of
   the `format` schema (checked here for every request).
Standard library only.  Re-running is safe: an existing request folder is kept if it is identical.
"""
import argparse
import hashlib
import json
import os
import sys

sys.dont_write_bytecode = True          # no cache files next to the code or in the frozen package

import archive as A
import study as S


def build(runner=None, archive_path=None, out=None, quiet=False):
    S.package(runner)
    out = os.path.abspath(out or os.path.join(S.HERE, "out"))
    arch = A.Archive(archive_path or A.default_archive())
    say = (lambda *a: None) if quiet else print
    lines = []

    def log(s):
        lines.append(s)
        say(s)

    say(f"frozen package: {S.runner_dir()}")
    say(f"archive: {arch.path}")
    log("frozen inputs: pinned SHA-256 of prompts.py, config.py and the two work orders checked")
    bad = A.check_lock(arch.lock())
    if bad:
        sys.exit("STOP. models.lock.json of the main study:\n  " + "\n  ".join(bad))
    log("models.lock.json: five digests and Ollama version as fixed by the test")

    # ---- 2. the frozen requests equal the recorded ones
    failures = []
    log("model                 regime   cond  rows  found  prompt  request  digest  version  valid")
    for m in S.MODELS:
        for rg in S.REGIMES:
            c = S.cell(rg)
            for cond in S.CONDITIONS:
                _, n = A.frozen_answers(arch, m, rg, cond, c["rows"], c["cfg"])
                log(f"{m:21s} {rg:8s} {cond:4s} {n['rows']:5d} {n['found']:6d} {n['prompt_ok']:7d} {n['request_ok']:8d} "
                    f"{n['digest_ok']:7d} {n['version_ok']:8d} {n['valid']:6d}")
                if not (n["found"] == n["prompt_ok"] == n["request_ok"] == n["digest_ok"] == n["version_ok"] == n["rows"]):
                    failures.append(f"{m} {rg} {cond}: {n}")
    if failures:
        sys.exit("STOP. Rebuilt frozen requests differ from the archive:\n  " + "\n  ".join(failures))
    log("every rebuilt frozen-order prompt and request fingerprint equals the recorded one")

    # ---- 3. request files
    req_root = os.path.join(out, "requests")
    os.makedirs(req_root, exist_ok=True)
    manifest = {}
    for b in S.blocks():
        c = S.cell(b["regime"])
        cfg = c["cfg"]
        rsha = S.request_sha(b["order"], cfg)
        d = os.path.join(req_root, b["id"])
        files, index, h = {}, [], hashlib.sha256()
        for row in S.block_rows(b):
            u = int(row["row_uid"])
            p = S.prompt(row, b["condition"], b["order"], cfg)
            body = S.body(b["model"], p, b["order"], cfg)
            if b["order"] == "reversed":
                fz = S.body(b["model"], S.prompt(row, b["condition"], "frozen", cfg), "frozen", cfg)
                same = {k: v for k, v in fz.items() if k not in ("prompt", "format")}
                ok = (same == {k: v for k, v in body.items() if k not in ("prompt", "format")}
                      and fz["prompt"].split("\n")[:-1] == p.split("\n")[:-1]
                      and list(body["format"]["properties"]) == S.REVERSED_KEYS == body["format"]["required"]
                      and {k: body["format"]["properties"][k] for k in S.KEYS} == fz["format"]["properties"])
                if not ok:
                    sys.exit(f"STOP. {b['id']} row {u}: the reversed body differs from the frozen one in more than "
                             f"the answer line and the order of the schema keys.")
            text = json.dumps(body)                        # the serialisation of the frozen package
            files[f"{u}.json"] = text
            index.append(f"{u}\t{S.prompt_sha(p)}\t{rsha}")
            h.update(text.encode("utf-8") + b"\n")
        manifest[b["id"]] = dict(block=b, n=len(index), bodies_sha256=h.hexdigest(), request_sha=rsha)
        idx_text = "\n".join(index) + "\n"
        if os.path.exists(os.path.join(d, "index.tsv")):
            with open(os.path.join(d, "index.tsv"), encoding="utf-8") as f:
                if f.read() != idx_text:
                    sys.exit(f"STOP. {d} exists with other requests. Move it away first (nothing was changed).")
        os.makedirs(d, exist_ok=True)
        for name, text in files.items():
            fp = os.path.join(d, name)
            if os.path.exists(fp):
                with open(fp, encoding="utf-8") as f:
                    if f.read() != text:
                        sys.exit(f"STOP. {fp} exists with another body.")
                continue
            with open(fp + ".tmp", "w", encoding="utf-8", newline="\n") as f:
                f.write(text)
            os.replace(fp + ".tmp", fp)
        with open(os.path.join(d, "index.tsv"), "w", encoding="utf-8", newline="\n") as f:
            f.write(idx_text)
    total = sum(v["n"] for v in manifest.values())
    mtext = json.dumps(dict(blocks=manifest, total=total), indent=1)
    msha = hashlib.sha256(mtext.encode("utf-8")).hexdigest()
    if msha != S.REQUEST_MANIFEST_SHA256:
        sys.exit(f"STOP. The request manifest has SHA-256 {msha}, expected {S.REQUEST_MANIFEST_SHA256}. "
                 f"The requests are different from the expected requests; nothing is asked.")
    with open(os.path.join(req_root, "manifest.json"), "w", encoding="utf-8", newline="\n") as f:
        f.write(mtext)
    log(f"{len(manifest)} blocks, {total} requests written")
    say(f"request manifest SHA-256 {msha} (verified)")
    say(f"request folder: {req_root}")
    with open(os.path.join(out, "verify_archive.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runner", help="folder of the frozen study package")
    ap.add_argument("--archive", help="results folder or results zip of the main study")
    ap.add_argument("--out", help="output folder (default: out/ next to this file)")
    a = ap.parse_args()
    build(a.runner, a.archive, a.out)


if __name__ == "__main__":
    main()
