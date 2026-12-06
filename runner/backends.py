"""LLM backends: Ollama (real runs) and a deterministic mock (tests only; never a result)."""
import hashlib
import http.client
import json
import time
import urllib.error
import urllib.request

import config as C


class BackendError(RuntimeError):
    pass


# Everything that means "no usable HTTP answer": network errors, HTTP errors, a body cut short, a reply that is
# not HTTP, invalid UTF-8 or invalid JSON.  All of them are retried.
TRANSPORT_ERRORS = (urllib.error.URLError, TimeoutError, ConnectionError, OSError, http.client.HTTPException,
                    ValueError)


class OllamaBackend:
    name = "ollama"

    def __init__(self, base_url="http://localhost:11434", timeout=300, retries=4):
        self.base, self.timeout, self.retries = base_url.rstrip("/"), timeout, retries

    def _post(self, path, payload, timeout=None):
        req = urllib.request.Request(self.base + path, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:
            return json.loads(r.read().decode())

    def _get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=30) as r:
            return json.loads(r.read().decode())

    def version(self):
        try:
            return self._get("/api/version").get("version")
        except Exception as e:                       # noqa
            return f"unknown ({e})"

    def gpu_placement(self, model):
        """What /api/ps says about the loaded model: (size, size_vram) in bytes, or None if unknown."""
        try:
            want = {model, model + ":latest"} if ":" not in model else {model}
            for m in self._get("/api/ps").get("models", []):
                if m.get("name") in want or m.get("model") in want:
                    return {"size": m.get("size"), "size_vram": m.get("size_vram")}
        except Exception:                            # noqa
            pass
        return None

    def digest(self, model):
        """Digest of the local copy of a tag, from /api/tags."""
        try:
            tags = self._get("/api/tags").get("models", [])
        except TRANSPORT_ERRORS as e:
            raise BackendError(f"Ollama does not answer at {self.base} ({e}). Start Ollama first.")
        want = {model, model + ":latest"} if ":" not in model else {model}
        for m in tags:
            if m.get("name") in want or m.get("model") in want:
                return m.get("digest")
        raise BackendError(f"model {model!r} is not pulled (ollama pull {model})")

    def details(self, model):
        try:
            b = self._post("/api/show", {"model": model}, timeout=30)
            d = b.get("details", {}) or {}
            out = {k: d.get(k) for k in ("family", "parameter_size", "quantization_level", "format")}
            # No `system` field is ever sent, so the default system text and the template of the
            # package apply; both are stored at `lock` and printed
            out.update(system=b.get("system"), template=b.get("template"), parameters=b.get("parameters"))
            return out
        except Exception as e:                       # noqa
            return {"error": str(e)}

    def unload(self, model):
        try:
            self._post("/api/generate", {"model": model, "keep_alive": 0}, timeout=60)
        except Exception:                            # noqa
            pass

    def warmup(self, model):
        """Loads the model with one short request that is not a data row.  Only the transport is checked
        (the text of this answer is not used)."""
        payload = {"model": model, "prompt": "Say OK.", "stream": False, "keep_alive": "30m",
                   "options": dict(C.DECODE_OPTIONS, temperature=0.0, seed=int(C.SEED), num_predict=8,
                                   num_ctx=C.NUM_CTX, top_k=1)}
        last = None
        for attempt in range(self.retries + 1):
            try:
                b = self._post("/api/generate", payload)
                if isinstance(b, dict) and "error" not in b:
                    return
                last = f"error from the server: {b.get('error') if isinstance(b, dict) else b!r}"
            except TRANSPORT_ERRORS as e:
                last = e
            if attempt < self.retries:
                time.sleep(min(3 * 2 ** attempt, 60))
        raise BackendError(f"model {model!r} could not be loaded by Ollama after {self.retries + 1} attempts: {last}")

    @staticmethod
    def body_fault(b):
        """None if an HTTP 200 body carries a finished model answer; otherwise the reason why it is a
        server-side fault.  A fault is retried and never stored as an answer.
        A truncated answer (done_reason = length) that has text is NOT a fault: it is the model's answer
        and is stored as it is (invalid, by the protocol)."""
        if not isinstance(b, dict):
            return f"body is not a JSON object: {str(b)[:120]!r}"
        if "error" in b:
            return f"error from the server: {str(b.get('error'))[:200]}"
        if "response" not in b:
            return "no 'response' field in the body"
        if b.get("done") is not True:
            return f"answer not finished (done = {b.get('done')!r})"
        if not isinstance(b["response"], str):
            return f"'response' is not text: {str(b['response'])[:120]!r}"
        if b["response"] == "":
            return f"empty answer (done_reason = {b.get('done_reason')!r})"
        return None

    def generate(self, model, prompt, schema, seed, temperature=0.0, num_predict=C.NUM_PREDICT):
        """One request, no streaming.  Returns (text, info); text is always a non-empty string produced by
        the model.  Network errors, HTTP errors and HTTP 200 bodies without a finished answer are retried;
        BackendError is raised if no answer was obtained after the retries (the caller then stops; nothing
        is written for that row)."""
        opts = dict(C.request_options(temperature, num_predict), seed=int(seed))
        payload = {"model": model, "prompt": prompt, "stream": False, "format": schema, "options": opts,
                   "keep_alive": "30m"}
        last = None
        for attempt in range(self.retries + 1):
            try:
                b = self._post("/api/generate", payload)
                fault = self.body_fault(b)
                if fault is None:
                    info = {"done_reason": b.get("done_reason"), "eval_count": b.get("eval_count"),
                            "prompt_eval_count": b.get("prompt_eval_count"), "eval_duration_ns": b.get("eval_duration"),
                            "prompt_eval_duration_ns": b.get("prompt_eval_duration"),
                            "total_duration_ns": b.get("total_duration"), "load_duration_ns": b.get("load_duration"),
                            "attempts": attempt + 1}
                    return b["response"], info
                last = fault
            except TRANSPORT_ERRORS as e:
                last = e
            if attempt < self.retries:
                time.sleep(min(3 * 2 ** attempt, 60))
        raise BackendError(f"no usable answer from Ollama after {self.retries + 1} attempts: {last}")


class MockBackend:
    """Deterministic stand-in.  The answer is a pure function of (model, prompt, seed, temperature).
    Behaviour: FLAGGED -> ABSTAIN (9 in 10), otherwise copies the first retrieved case or the token, with
    hash-driven deviations; about 1 answer in 40 is deliberately invalid.  MOCK OUTPUT IS NOT DATA."""
    name = "mock"

    def __init__(self, flip_every=0, **_):
        self.flip_every = flip_every          # >0: every n-th call returns a different answer (bench tests)
        self.n_calls = 0

    def version(self):
        return "mock-1"

    def digest(self, model):
        return "mock:" + hashlib.sha256(model.encode()).hexdigest()[:12]

    def details(self, model):
        return {"family": "mock"}

    def gpu_placement(self, model):
        return None

    def unload(self, model):
        pass

    def warmup(self, model):
        pass

    def generate(self, model, prompt, schema, seed, temperature=0.0, num_predict=C.NUM_PREDICT):
        self.n_calls += 1
        key = f"{model}|{seed}|{temperature}|{prompt}"
        h = hashlib.sha256(key.encode()).digest()
        keys = [k for k in schema["properties"] if k != "reason"]
        base = None
        for line in prompt.splitlines():
            if line.startswith("1. ") and "->" in line:
                base = [p.split()[-1] for p in line.split("->")[1].split(",")]
                break
            if line.startswith("Decision code") and base is None:
                base = [p.split()[-1].rstrip(".") for p in line.split("):")[1].split(",")]
        if base is None or len(base) != len(keys):
            base = ["ON" if h[10 + i] % 2 else "OFF" for i in range(len(keys))]
        vals = list(base)
        if "FLAGGED" in prompt and h[0] % 10 != 0:
            vals = ["ABSTAIN"] * len(keys)
        for i in range(len(keys)):
            if h[1 + i] % 12 == 0:
                vals[i] = {"ON": "OFF", "OFF": "ON", "ABSTAIN": "ON"}[vals[i]]
            elif h[1 + i] % 12 == 1:
                vals[i] = "ABSTAIN"
        if self.flip_every and self.n_calls % self.flip_every == 0:
            vals[0] = {"ON": "OFF", "OFF": "ABSTAIN", "ABSTAIN": "ON"}[vals[0]]
        obj = {}
        if "reason" in schema["properties"]:
            obj["reason"] = "mock"
        obj.update(dict(zip(keys, vals)))
        text = json.dumps(obj)
        if h[5] % 40 == 0:
            text = text[: len(text) // 2]            # truncated, invalid JSON
        dur = 200_000_000 + int.from_bytes(h[6:8], "big") * 10_000
        info = {"done_reason": "stop", "eval_count": 20, "prompt_eval_count": len(prompt) // 4,
                "eval_duration_ns": dur, "prompt_eval_duration_ns": dur // 4, "total_duration_ns": dur * 5 // 4,
                "load_duration_ns": 0, "attempts": 1}
        return text, info


def make(name, **kw):
    if name == "ollama":
        return OllamaBackend(**{k: v for k, v in kw.items() if k in ("base_url", "timeout", "retries") and v is not None})
    if name == "mock":
        return MockBackend(**{k: v for k, v in kw.items() if k == "flip_every"})
    raise ValueError(name)
