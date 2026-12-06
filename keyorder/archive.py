"""Read-only access to the answer archive of the main study (the results folder or the packed results zip).

Only the frozen-order answers that this test pairs with are ever read: runs G-1 and G-2, dataset greenhouse, regimes
burst and chronic, conditions C1 and C3, plus models.lock.json.  Any other member is refused by name.
Standard library only.
"""
import json
import os
import re
import zipfile

import study as S

ALLOWED = re.compile(r"^(G-1|G-2)/greenhouse_(burst|chronic)/[A-Za-z0-9_\-]+/(C1|C3)\.jsonl$|^models\.lock\.json$")


def default_archive():
    """The results folder of the server copy, or that of the runner in the repository."""
    cands = [os.path.join(S.find_runner(None), "results"),
             os.path.join(S.REPO_GUESS, "runner", "results")]
    for c in cands:
        if os.path.isfile(os.path.join(c, "models.lock.json")) or (os.path.isfile(c) and c.endswith(".zip")):
            return c
    return None


class Archive:
    def __init__(self, path):
        if path is None:
            raise SystemExit("The archive of the main study was not found (give --archive PATH).")
        self.path = os.path.abspath(path)
        self.zip = None
        if os.path.isfile(self.path) and self.path.endswith(".zip"):
            self.zip = zipfile.ZipFile(self.path)
            names = self.zip.namelist()
            self.prefix = "results/" if "results/models.lock.json" in names else ""
        elif os.path.isdir(self.path) and os.path.isfile(os.path.join(self.path, "models.lock.json")):
            self.prefix = None
        else:
            raise SystemExit(f"{self.path} is neither the results folder (with models.lock.json) nor a results zip.")

    def read_text(self, rel):
        if not ALLOWED.match(rel):
            raise PermissionError(f"not read by this test: {rel}")
        if self.zip is not None:
            name = self.prefix + rel
            try:
                return self.zip.read(name).decode("utf-8")
            except KeyError:
                return None
        fp = os.path.join(self.path, rel)
        if not os.path.exists(fp):
            return None
        with open(fp, encoding="utf-8") as f:
            return f.read()

    def lock(self):
        t = self.read_text("models.lock.json")
        if t is None:
            raise SystemExit(f"models.lock.json not found in {self.path}")
        return json.loads(t)

    def records(self, model, regime, condition):
        """Records of the frozen-order answers of one block (run of ARCHIVE_RUN), torn lines skipped."""
        rel = f"{S.ARCHIVE_RUN[model]}/{S.DATASET}_{regime}/{S.safe(model)}/{condition}.jsonl"
        t = self.read_text(rel)
        if t is None:
            return None, rel
        out = []
        for line in t.splitlines():
            if not line.strip():
                continue
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
        return out, rel


def check_lock(lock):
    """Problems of the main study's lock against the digests and Ollama version fixed by this test."""
    bad = []
    for m, dg in S.LOCKED_DIGESTS.items():
        e = lock.get(m)
        if not e:
            bad.append(f"{m}: not in models.lock.json")
            continue
        if e.get("digest") != dg:
            bad.append(f"{m}: locked digest {e.get('digest')} differs from {dg}")
        if e.get("ollama") != S.OLLAMA_VERSION:
            bad.append(f"{m}: locked Ollama version {e.get('ollama')} differs from {S.OLLAMA_VERSION}")
    return bad


def frozen_answers(arch, model, regime, condition, rows, cfg):
    """dict row_uid -> record for the given rows; a record counts only if its prompt hash equals the hash of the
    prompt rebuilt from the work order, its request fingerprint equals the frozen one and its model digest is the
    locked one.  Returns (answers, counts)."""
    recs, rel = arch.records(model, regime, condition)
    want = {int(r["row_uid"]): r for r in rows}
    cnt = dict(file=rel, rows=len(want), found=0, prompt_ok=0, request_ok=0, digest_ok=0, version_ok=0, valid=0)
    out = {}
    if recs is None:
        cnt["missing_file"] = True
        return out, cnt
    rsha = S.request_sha("frozen", cfg)
    for r in recs:
        u = int(r.get("row_uid", -1))
        if u not in want or u in out or int(r.get("rep", 0)) != 0 or float(r.get("temperature", 0)) != 0:
            continue
        cnt["found"] += 1
        ok_p = r.get("prompt_sha") == S.prompt_sha(S.prompt(want[u], condition, "frozen", cfg))
        ok_r = r.get("request_sha") == rsha
        ok_d = r.get("model_digest") == S.LOCKED_DIGESTS[model]
        ok_v = r.get("backend_version") == S.OLLAMA_VERSION
        cnt["prompt_ok"] += ok_p
        cnt["request_ok"] += ok_r
        cnt["digest_ok"] += ok_d
        cnt["version_ok"] += ok_v
        if ok_p and ok_r and ok_d and ok_v:
            cnt["valid"] += bool(r.get("valid"))
            out[u] = r
    cnt["accepted"] = len(out)
    return out, cnt
