"""Safeguards of the run and of the scoring.

  scoring never writes into work/            a server fault is never stored as an answer
  Python version check                       stored answers are checked against the package
  pinned sampler options                     Ollama version against the lock
  fully rejected cells stay visible          one process per results folder
  cut-rule switch                            prompt wording of the flag lines

The HTTP tests talk to a fake Ollama server that runs inside the test process (no model, no GPU).
"""
import json
import os
import shutil
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import backends
import bench
import config as C
import prompts
import run_llm as RL
import score as S

GOOD = '{"Fan": "ON", "Watering": "OFF", "WaterPump": "ABSTAIN"}'
SHA_BURST = "fcc24e9b2f716ed53a2195e0754cd2261263416c0c05af2bbf3943c8e7d2e8c4"
SHA_CHRONIC = "a7b9102df7db63a4714c237e547abef38999ee74127146a99ad940af1061c680"


# ----------------------------------------------------------------------------- helpers
def run(argv, monkeypatch):
    monkeypatch.setattr("sys.argv", ["run_llm.py"] + argv)
    RL.main()


def work_state():
    """name -> (bytes, mtime in ns) of every file of the shipped work/ folder."""
    out = {}
    for f in sorted(os.listdir(C.WORK_DIR)):
        fp = os.path.join(C.WORK_DIR, f)
        out[f] = (open(fp, "rb").read(), os.stat(fp).st_mtime_ns)
    return out


@pytest.fixture(autouse=True)
def _cut_rule_off():
    yield
    C.apply_cut_rule(False)


class FakeOllama:
    """Minimal /api/generate, /api/tags, /api/version, /api/show, /api/ps with fault injection."""

    def __init__(self):
        st = self.state = dict(bodies=[], n_gen=0, mode="ok", fail_next=0, digest="sha256:aaa", version="0.9.9",
                               vram=100)

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, obj):
                b = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self):
                if self.path == "/api/version":
                    return self._send(200, {"version": st["version"]})
                if self.path == "/api/tags":
                    return self._send(200, {"models": [{"name": "llama3.2:latest", "model": "llama3.2:latest",
                                                        "digest": st["digest"]}]})
                if self.path == "/api/ps":
                    return self._send(200, {"models": [{"name": "llama3.2:latest", "size": 100, "size_vram": st["vram"]}]})
                self._send(404, {})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/api/show":
                    return self._send(200, {"details": {"family": "fake", "quantization_level": "Q4_K_M"},
                                            "system": "You are Fake, a test model.", "template": "{{ .System }} {{ .Prompt }}",
                                            "parameters": "stop \"<|end|>\""})
                if "prompt" not in body:                              # unload
                    return self._send(200, {"done": True, "done_reason": "unload"})
                if "format" not in body:                              # warm-up (not a data row)
                    return self._send(200, {"response": "OK", "done": True, "done_reason": "stop"})
                st["bodies"].append(body)
                st["n_gen"] += 1
                if st["fail_next"] > 0:
                    st["fail_next"] -= 1
                    return self._send(500, {"error": "boom"})
                ok = {"done": True, "done_reason": "stop", "eval_count": 20, "prompt_eval_count": 300,
                      "eval_duration": 1, "total_duration": 2}
                m = st["mode"]
                if m == "cutbody":                                    # announces more bytes than it sends
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", "500")
                    self.end_headers()
                    self.wfile.write(b'{"response": "{\\"Fan\\": ')
                    return
                if m == "badutf8":
                    b = b'{"response": "\xff\xfe", "done": true}'
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(b)))
                    self.end_headers()
                    self.wfile.write(b)
                    return
                if m == "error200":
                    return self._send(200, {"error": "model runner has unexpectedly stopped"})
                if m == "noresponse":
                    return self._send(200, dict(ok))
                if m == "notdone":
                    return self._send(200, dict(ok, response=GOOD, done=False))
                if m == "empty":
                    return self._send(200, dict(ok, response=""))
                if m == "trunc":
                    return self._send(200, dict(ok, response='{"Fan": "ON", "Watering": "ABST', done_reason="length",
                                                eval_count=48))
                self._send(200, dict(ok, response=GOOD))

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


@pytest.fixture()
def fake(monkeypatch):
    f = FakeOllama()
    monkeypatch.setattr(backends.time, "sleep", lambda s: None)       # no waiting between retries
    yield f
    f.close()


def fake_args(fake, out, limit, cond="C1"):
    return ["run", "G-7", "--url", fake.url, "--out", out, "--models", "llama3.2", "--no-power",
            "--limit", str(limit), "--conditions", cond]


def locked(fake, out, monkeypatch):
    run(["lock", "--url", fake.url, "--out", out, "--models", "llama3.2"], monkeypatch)


def recs_of(out, cond, run_="G-7", cell=("greenhouse", "chronic"), model="llama3.2"):
    return RL.read_jsonl(RL.jsonl_path(out, run_, cell[0], cell[1], model, cond))[0]


# ----------------------------------------------------------------------------- scoring is read-only
def test_full_scoring_run_keeps_work_bytes_and_mtime(tmp_path, shipped, monkeypatch, capsys):
    """A complete scoring run with --detector (the RUNBOOK command) must leave the shipped files of work/
    exactly as they are: same bytes and same modification time."""
    before = work_state()
    assert {"workorder_greenhouse_burst.csv", "workorder_greenhouse_burst.meta.json",
            "workorder_greenhouse_chronic.csv", "workorder_greenhouse_chronic.meta.json"} <= set(before)
    out = str(tmp_path)
    run(["run", "G-2", "--backend", "mock", "--out", out, "--limit", "40"], monkeypatch)
    monkeypatch.setattr("sys.argv", ["score.py", "--out", out, "--detector", "--boot", "40"])
    S.main()
    assert work_state() == before
    assert sorted(os.listdir(C.WORK_DIR)) == sorted(before)           # no new file either
    res = json.load(open(os.path.join(out, "score", "score.json"), encoding="utf-8"))
    if os.path.exists(os.path.join(C.REPO, "data", "d1_series", "chronic", "IoT_Cleaned_ForLLM.csv")):
        assert [t["regime"] for t in res["P3"]] == ["burst", "chronic"]
        assert all(t["rebuild_matches_shipped_work_order"] for t in res["P3"])
    else:
        assert res["P3"] == [] and any("SKIPPED" in n for n in res["notes"])


def test_detector_is_skipped_with_a_note_when_the_raw_series_is_absent(tmp_path, shipped, monkeypatch):
    import datasets
    monkeypatch.setattr(datasets, "_gh_file", lambda regime: str(tmp_path / "not_there" / f"{regime}.csv"))
    before = work_state()
    res = S.score_all(str(tmp_path), n_boot=20, detector=True)        # must not raise
    assert res["P3"] == []
    notes = [n for n in res["notes"] if n.startswith("P3 detector")]
    assert len(notes) == 2 and all("SKIPPED" in n and "raw series is not on this machine" in n for n in notes)
    assert not any(m["test"].startswith("P3") for f in res["families"].values() for m in f["members"])
    assert work_state() == before
    assert "SKIPPED" in S.to_markdown(res)


def test_build_without_write_touches_no_file(tmp_path, built, monkeypatch):
    import prepare
    empty = tmp_path / "w"
    empty.mkdir()
    monkeypatch.setattr(C, "WORK_DIR", str(empty))
    df, wo, meta = prepare.build("greenhouse", "burst", verbose=False, write=False)
    assert os.listdir(str(empty)) == []
    assert meta["workorder_sha256"] == SHA_BURST == built["burst"][2]["workorder_sha256"]


def test_work_order_sha256_are_the_pinned_ones(shipped):
    import prepare
    assert prepare.file_sha(C.work_path("greenhouse", "burst")) == SHA_BURST
    assert prepare.file_sha(C.work_path("greenhouse", "chronic")) == SHA_CHRONIC
    cc = {r["run"]: r["calls"] for r in json.load(open(os.path.join(C.WORK_DIR, "call_counts.json")))}
    assert cc == {"G-0": 2000, "G-1": 69600, "G-2": 12000, "G-3a": 0, "G-3b": 0, "G-4": 0, "G-5": 18000, "G-6": 7500,
                  "G-6r": 500, "G-7": 4500, "G-X": 38592, "G-8": 18000}


# ----------------------------------------------------------------------------- Python version
def test_python_version_check():
    for old in [(3, 8), (3, 10), (3, 11)]:
        with pytest.raises(SystemExit) as e:
            C.check_python(old + (0,))
        assert "needs Python 3.12" in str(e.value) and f"{old[0]}.{old[1]}" in str(e.value)
    C.check_python((3, 12, 0))
    C.check_python((3, 13, 5))
    C.check_python()                                                   # the interpreter of this test run


def test_runbooks_name_python_312():
    txt = open(os.path.join(C.HERE, "RUNBOOK.md"), encoding="utf-8").read()
    assert "3.12" in txt and "3.13" in txt and "3.10" not in txt


# ----------------------------------------------------------------------------- sampler options
def test_request_body_pins_the_sampler_options(tmp_path, fake, monkeypatch):
    out = str(tmp_path)
    locked(fake, out, monkeypatch)
    run(fake_args(fake, out, 4), monkeypatch)
    bodies = fake.state["bodies"]
    assert len(bodies) == 4
    for b in bodies:
        assert b["options"] == {"temperature": 0.0, "seed": 20261117, "num_predict": 48, "num_ctx": 4096, "top_k": 1,
                                "repeat_penalty": 1.0, "top_p": 1.0, "min_p": 0.0, "repeat_last_n": 0}
        assert b["stream"] is False and b["keep_alive"] == "30m" and b["model"] == "llama3.2"
        assert b["format"] == prompts.answer_schema({"actuator_keys": ["Fan", "Watering", "WaterPump"]})
        assert sorted(b) == ["format", "keep_alive", "model", "options", "prompt", "stream"]
    # temperature > 0 (G-8): the same pinned options, no top_k
    be = backends.OllamaBackend(fake.url)
    be.generate("llama3.2", "x", {"type": "object"}, seed=7, temperature=0.4)
    o = fake.state["bodies"][-1]["options"]
    assert o == {"temperature": 0.4, "seed": 7, "num_predict": 48, "num_ctx": 4096,
                 "repeat_penalty": 1.0, "top_p": 1.0, "min_p": 0.0, "repeat_last_n": 0}


def test_lock_stores_and_prints_system_text_and_template(tmp_path, fake, monkeypatch, capsys):
    out = str(tmp_path)
    locked(fake, out, monkeypatch)
    d = json.load(open(RL.lock_path(out)))["llama3.2"]["details"]
    assert d["system"] == "You are Fake, a test model." and d["template"] == "{{ .System }} {{ .Prompt }}"
    assert d["parameters"] == 'stop "<|end|>"' and d["quantization_level"] == "Q4_K_M"
    assert "default system text of the package: 'You are Fake, a test model.'" in capsys.readouterr().out
    run(fake_args(fake, out, 2), monkeypatch)
    assert all("system" not in b and "template" not in b for b in fake.state["bodies"])     # never sent


# ----------------------------------------------------------------------------- server faults
@pytest.mark.parametrize("mode", ["error200", "noresponse", "notdone", "empty", "cutbody", "badutf8"])
def test_http_200_without_a_finished_answer_is_a_transport_failure(tmp_path, fake, monkeypatch, mode):
    out = str(tmp_path)
    locked(fake, out, monkeypatch)
    run(fake_args(fake, out, 3), monkeypatch)                          # 3 good rows
    fake.state["mode"] = mode
    n0 = fake.state["n_gen"]
    with pytest.raises(SystemExit) as e:
        run(fake_args(fake, out, 8), monkeypatch)
    assert "STOP" in str(e.value) and e.value.code not in (0, None)
    assert fake.state["n_gen"] - n0 == 5                               # one row, 5 attempts, then stop
    r = recs_of(out, "C1")
    assert len(r) == 3 and all(x["valid"] and x["raw"] == GOOD for x in r)       # nothing stored for the failed row
    fake.state["mode"] = "ok"                                          # healthy again: the same command resumes
    n0 = fake.state["n_gen"]
    run(fake_args(fake, out, 8), monkeypatch)
    r = recs_of(out, "C1")
    assert fake.state["n_gen"] - n0 == 5 and len(r) == 8 and len({x["row_uid"] for x in r}) == 8
    assert all(isinstance(x["raw"], str) and x["raw"] for x in r)


def test_fault_then_success_is_retried_and_stored_once(tmp_path, fake, monkeypatch):
    out = str(tmp_path)
    locked(fake, out, monkeypatch)
    be = backends.OllamaBackend(fake.url)
    seq = iter(["error200", "empty", "noresponse", "ok"])
    orig = be._post

    def post(path, payload, timeout=None):
        if path == "/api/generate":
            fake.state["mode"] = next(seq)
        return orig(path, payload, timeout)
    monkeypatch.setattr(be, "_post", post)
    text, info = be.generate("llama3.2", "p", {"type": "object"}, seed=1)
    assert text == GOOD and info["attempts"] == 4


def test_truncated_answer_with_text_stays_an_invalid_answer(tmp_path, fake, monkeypatch):
    out = str(tmp_path)
    locked(fake, out, monkeypatch)
    fake.state["mode"] = "trunc"
    run(fake_args(fake, out, 4, "C3"), monkeypatch)
    r = recs_of(out, "C3")
    assert len(r) == 4 and fake.state["n_gen"] == 4                    # one request per row, no retry
    assert all(x["valid"] is False and x["states"] is None and x["raw"] == '{"Fan": "ON", "Watering": "ABST'
               and x["done_reason"] == "length" for x in r)
    fake.state["mode"] = "ok"
    run(fake_args(fake, out, 4, "C3"), monkeypatch)
    assert fake.state["n_gen"] == 4                                    # kept as answered, never asked again


def test_body_fault_unit():
    f = backends.OllamaBackend.body_fault
    ok = {"response": GOOD, "done": True, "done_reason": "stop"}
    assert f(ok) is None
    assert f(dict(ok, response='{"Fan": "ON", "Wat', done_reason="length")) is None       # truncated text is kept
    assert f(dict(ok, response="   \n", done_reason="length")) is None                    # model text (whitespace)
    for bad in [{"error": "x"}, dict(ok, error="x"), {"done": True}, dict(ok, done=False), dict(ok, response=""),
                dict(ok, response=None), [], "text", {k: v for k, v in ok.items() if k != "done"}]:
        assert f(bad) is not None
    with pytest.raises(backends.BackendError):                         # the storing layer refuses non-text too
        class NoText(backends.MockBackend):
            def generate(self, *a, **k):
                return None, {}
        RL.one_call(NoText(), "m", "p", {"actuator_keys": ["Fan"]}, "C1", 1, 0.0)


# ----------------------------------------------------------------------------- stored answers vs package
def test_changed_prompt_stops_the_run_and_status_is_not_complete(tmp_path, shipped, monkeypatch, capsys):
    out = str(tmp_path)
    base = ["run", "G-6r", "--backend", "mock", "--out", out]
    run(base, monkeypatch)                                             # 500 rows, complete
    monkeypatch.setattr("sys.argv", ["run_llm.py", "status", "--backend", "mock", "--out", out])
    capsys.readouterr()
    RL.main()
    line = [l for l in capsys.readouterr().out.splitlines() if l.startswith("G-6r")][0]
    assert "COMPLETE" in line and "500 /     500" in line and "MISMATCH" not in line
    fp = RL.jsonl_path(out, "G-6r", "greenhouse", "chronic", "llama3.2", "C3R")
    data = open(fp, "rb").read()
    # the prompt text changes, PROMPT_VERSION stays the same
    monkeypatch.setattr(prompts, "T_TASK", prompts.T_TASK.replace("ABSTAIN sends no command", "ABSTAIN sends nothing"))
    with pytest.raises(SystemExit) as e:                               # first line of defence: the frozen prompt texts
        run(base, monkeypatch)
    assert "prompts.py does not produce the frozen prompt texts any more" in str(e.value)
    monkeypatch.setattr(RL, "check_frozen", lambda: None)              # second: the prompt hash stored with every answer
    calls = []
    monkeypatch.setattr(backends.MockBackend, "generate", lambda self, *a, **k: calls.append(1))
    with pytest.raises(SystemExit) as e:
        run(base, monkeypatch)
    msg = str(e.value)
    assert "STOP" in msg and "500 answer(s): prompt text changed" in msg and "Nothing was sent" in msg
    assert calls == [] and open(fp, "rb").read() == data               # nothing asked, file untouched
    monkeypatch.setattr("sys.argv", ["run_llm.py", "status", "--backend", "mock", "--out", out])
    capsys.readouterr()
    RL.main()
    line = [l for l in capsys.readouterr().out.splitlines() if l.startswith("G-6r")][0]
    assert "COMPLETE" not in line.replace("NOT complete", "") and "MISMATCH: 500" in line and "      0 /     500" in line
    ev = [json.loads(l) for l in open(os.path.join(out, "G-6r", "manifest.jsonl"), encoding="utf-8")]
    assert ev[-1]["event"] == "stop_mismatch"


def test_mismatch_in_a_later_block_stops_before_the_first_request(tmp_path, shipped, monkeypatch):
    out = str(tmp_path)
    base = ["run", "G-7", "--backend", "mock", "--out", out, "--models", "llama3.2", "--no-power", "--limit", "5"]
    run(base + ["--conditions", "C5"], monkeypatch)                    # C5 is the LAST condition of G-7
    monkeypatch.setattr(prompts, "T_TOKEN", prompts.T_TOKEN.replace("Decision code", "Decision  code"))
    monkeypatch.setattr(RL, "check_frozen", lambda: None)
    calls = []
    monkeypatch.setattr(backends.MockBackend, "generate", lambda self, *a, **k: calls.append(1))
    with pytest.raises(SystemExit):
        run(base, monkeypatch)                                         # C1, C3 would come first
    assert calls == []


def _one_record(tmp_path, monkeypatch):
    out = str(tmp_path / "o")
    run(["run", "G-7", "--backend", "mock", "--out", out, "--models", "llama3.2", "--no-power", "--limit", "6",
         "--conditions", "C3"], monkeypatch)
    return out, RL.jsonl_path(out, "G-7", "greenhouse", "chronic", "llama3.2", "C3")


@pytest.mark.parametrize("field,value,problem", [
    ("model_digest", "mock:other", "model digest differs"),
    ("workorder_sha256", "0" * 64, "work order changed"),
    ("backend_version", "mock-0", "Ollama version differs"),
    ("seed", 1, "seed or temperature differs"),
    ("request_sha", "0" * 64, "decode settings differ"),
    ("condition", "C1", "answer is in the wrong file"),
    ("row_uid", 10 ** 9, "row is not in the work order"),
    ("prompt_sha", "f" * 64, "prompt text changed"),
])
def test_every_identity_field_is_checked(tmp_path, shipped, monkeypatch, field, value, problem):
    out, fp = _one_record(tmp_path, monkeypatch)
    recs, _ = RL.read_jsonl(fp)
    recs[2][field] = value
    with open(fp, "w", encoding="utf-8", newline="\n") as f:
        f.write("".join(json.dumps(r) + "\n" for r in recs))
    with pytest.raises(SystemExit) as e:
        run(["run", "G-7", "--backend", "mock", "--out", out, "--models", "llama3.2", "--no-power", "--limit", "9",
             "--conditions", "C3"], monkeypatch)
    assert f"1 answer(s): {problem}" in str(e.value)
    assert len(RL.read_jsonl(fp)[0]) == 6                              # nothing appended


def test_changed_work_order_stops_the_run(tmp_path, shipped, monkeypatch):
    """A work order rebuilt with other content (a consistent pair of CSV and meta, as prepare.py would
    write it) is detected through the SHA-256 stored with every answer."""
    out, fp = _one_record(tmp_path, monkeypatch)
    w = str(tmp_path / "work")
    shutil.copytree(shipped, w)
    monkeypatch.setattr(C, "WORK_DIR", w)
    wp, mp = C.work_path("greenhouse", "chronic"), C.meta_path("greenhouse", "chronic")
    txt = open(wp, encoding="utf-8").read().replace(",V,", ",S,", 1)
    open(wp, "w", encoding="utf-8", newline="\n").write(txt)
    import prepare
    meta = json.load(open(mp, encoding="utf-8"))
    meta["workorder_sha256"] = prepare.file_sha(wp)
    json.dump(meta, open(mp, "w", encoding="utf-8"), indent=1)
    args = ["run", "G-7", "--backend", "mock", "--out", out, "--models", "llama3.2", "--no-power", "--limit", "9",
            "--conditions", "C3"]
    with pytest.raises(SystemExit) as e:                               # first line of defence: the pinned hashes
        run(args, monkeypatch)
    assert "Frozen files of the package are not the pinned ones" in str(e.value) and "workorder_greenhouse_chronic.csv" in str(e.value)
    monkeypatch.setattr(RL, "check_frozen", lambda: None)              # second: the hash stored with every answer
    with pytest.raises(SystemExit) as e:
        run(args, monkeypatch)
    assert "6 answer(s): work order changed" in str(e.value)


def test_records_carry_work_order_sha_and_version(tmp_path, shipped, monkeypatch):
    out, fp = _one_record(tmp_path, monkeypatch)
    for r in RL.read_jsonl(fp)[0]:
        assert r["workorder_sha256"] == SHA_CHRONIC and r["backend_version"] == "mock-1"
        assert r["prompt_version"] == prompts.PROMPT_VERSION == "v2"


# ----------------------------------------------------------------------------- Ollama version
def test_ollama_version_change_stops_the_run(tmp_path, fake, monkeypatch):
    out = str(tmp_path)
    locked(fake, out, monkeypatch)
    assert json.load(open(RL.lock_path(out)))["llama3.2"]["ollama"] == "0.9.9"
    run(fake_args(fake, out, 3), monkeypatch)
    assert all(r["backend_version"] == "0.9.9" and r["model_digest"] == "sha256:aaa" for r in recs_of(out, "C1"))
    fake.state["version"] = "0.99.0"                                   # the desktop app updated itself
    n0 = fake.state["n_gen"]
    with pytest.raises(SystemExit) as e:
        run(fake_args(fake, out, 9), monkeypatch)
    assert "Ollama version changed" in str(e.value) and "0.99.0" in str(e.value) and "0.9.9" in str(e.value)
    assert fake.state["n_gen"] == n0 and len(recs_of(out, "C1")) == 3
    with pytest.raises(SystemExit) as e:                               # `lock` does not silently accept it either
        locked(fake, out, monkeypatch)
    assert "Do not mix Ollama versions" in str(e.value)
    with pytest.raises(SystemExit):                                    # G-0 (bench.py) has the same check
        monkeypatch.setattr("sys.argv", ["bench.py", "--url", fake.url, "--out", out, "--models", "llama3.2"])
        bench.main()
    assert fake.state["n_gen"] == n0
    fake.state["version"] = "0.9.9"                                    # back to the locked version: resumes
    run(fake_args(fake, out, 9), monkeypatch)
    assert len(recs_of(out, "C1")) == 9


def test_version_change_in_the_middle_of_a_run_stops_at_the_next_check(tmp_path, fake, monkeypatch):
    out = str(tmp_path)
    locked(fake, out, monkeypatch)
    orig = backends.OllamaBackend.generate

    def gen(self, *a, **k):
        r = orig(self, *a, **k)
        if fake.state["n_gen"] == 4:                                   # after the first block (C1, 4 rows)
            fake.state["version"] = "0.99.0"
        return r
    monkeypatch.setattr(backends.OllamaBackend, "generate", gen)
    with pytest.raises(SystemExit) as e:
        run(["run", "G-7", "--url", fake.url, "--out", out, "--models", "llama3.2", "--no-power", "--limit", "4",
             "--conditions", "C1", "C3"], monkeypatch)
    assert "Ollama version changed" in str(e.value)
    # the change is seen by the check right after the 4th call: that answer is not stored, C3 is never asked
    assert len(recs_of(out, "C1")) == 3 and recs_of(out, "C3") == []


# ----------------------------------------------------------------------------- one process
def test_second_process_on_the_same_results_folder_is_refused(tmp_path, shipped, monkeypatch):
    out = str(tmp_path)
    args = ["run", "G-7", "--backend", "mock", "--out", out, "--models", "llama3.2", "--no-power", "--limit", "3",
            "--conditions", "C1"]
    with RL.RunLock(out):
        with pytest.raises(SystemExit) as e:
            run(args, monkeypatch)
        assert "Another run_llm.py or bench.py is already running" in str(e.value)
        assert recs_of(out, "C1") == []
        with pytest.raises(SystemExit):
            monkeypatch.setattr("sys.argv", ["bench.py", "--backend", "mock", "--out", out, "--models", "llama3.2"])
            bench.main()
    run(args, monkeypatch)                                             # lock released: runs
    assert len(recs_of(out, "C1")) == 3
    run(args, monkeypatch)                                             # and no stale lock is left behind


# ----------------------------------------------------------------------------- rejected answers stay visible
def test_fully_rejected_planned_cell_is_listed_with_the_number_of_rejections(tmp_path, shipped, monkeypatch):
    out = str(tmp_path)
    run(["run", "G-2", "--backend", "mock", "--out", out, "--conditions", "C3", "--limit", "50"], monkeypatch)
    RL.close_extension(out)
    res = S.score_all(out, n_boot=20)
    st = res["runs"]["G-2"]
    assert st["state"] == "incomplete" and len(st["missing"]) == 8             # 2 cells x 4 conditions
    item = dict(cell="greenhouse/chronic", sample="n1500", model="llama3.1:8b", condition="C3", have=50, want=1500,
                rejected_prompt_hash=0, files=1, records_in_files=50)
    assert item in st["missing"]
    # the scoring machine has another prompt text: every stored answer is rejected by its hash
    monkeypatch.setattr(prompts, "T_TASK", prompts.T_TASK + " ")
    res = S.score_all(out, n_boot=20)
    assert dict(item, have=0, rejected_prompt_hash=50) in res["runs"]["G-2"]["missing"]
    assert set(res["cells"]) == {"greenhouse/burst/n1500", "greenhouse/chronic/n1500"}       # the cells do not vanish
    for cell in res["cells"].values():
        assert cell["scored"] is False and cell["llm"] == {} and S.REF_HOLD in cell["references"]
    md = S.to_markdown(res)
    assert md.count("Incomplete, NOT scored: llama3.1:8b C3 greenhouse/") == 2
    assert md.count("0/1500 rows accepted; 50 stored answer(s) in 1 file(s); rejected by prompt hash: 50") == 2
    assert "Every stored answer was rejected" in md and "REF-Hold" in md


# ----------------------------------------------------------------------------- cut rule
def test_cut_rule_switch(tmp_path, shipped, monkeypatch, capsys):
    out = str(tmp_path)
    base = ["run", "G-1", "--backend", "mock", "--out", out, "--models", "llama3.2", "--conditions", "C4", "C1"]
    run(base, monkeypatch)                                             # full table: C1 on n2400, C4 on n1500
    assert not os.path.exists(RL.cut_rule_path(out))
    assert {c: len(recs_of(out, c, "G-1")) for c in ("C1", "C4")} == {"C1": 2400, "C4": 1500}
    c4 = recs_of(out, "C4", "G-1")
    run(base + ["--cut-rule"], monkeypatch)                            # switch on: remembered in the results folder
    assert json.load(open(RL.cut_rule_path(out)))["active"] is True
    assert C.RUNS["G-1"]["sample"] == "n1500" and "G-3b" not in C.PRIORITY
    # nothing is asked again: C1 answers of the n1500 rows are re-used, C4 was on n1500 from the start
    assert len(recs_of(out, "C1", "G-1")) == 2400 and recs_of(out, "C4", "G-1") == c4
    capsys.readouterr()
    monkeypatch.setattr("sys.argv", ["run_llm.py", "status", "--backend", "mock", "--out", out])
    RL.main()                                                          # no switch needed any more
    o = capsys.readouterr().out
    assert "CUT RULE ACTIVE" in o and not any(l.startswith("G-3b") for l in o.splitlines())
    line = [l for l in o.splitlines() if l.startswith("G-1")][0]
    assert line.split("/")[0].split()[-1] == "6000" and line.split("/")[1].split()[0] == "48000"
    assert "1800 answer(s) of another sample kept, not counted" in line          # the 900 extra C1 rows x 2 regimes
    with pytest.raises(SystemExit) as e:
        run(["run", "G-3b", "--backend", "mock", "--out", out], monkeypatch)
    assert "dropped by the cut rule" in str(e.value)
    T = S.cell_tables("greenhouse", "chronic", "n1500")
    for c in ("C1", "C4"):
        assert S.load_condition(out, T, "greenhouse", "chronic", "llama3.2", c)["complete"] is True
    # bench projection with the switch (not remembered)
    out2 = str(tmp_path / "b")
    monkeypatch.setattr("sys.argv", ["bench.py", "--backend", "mock", "--out", out2, "--models", "llama3.2", "--cut-rule"])
    bench.main()
    proj = json.load(open(os.path.join(out2, "G-0", "bench.json")))["projection"]
    assert proj["G-1"]["calls"] == 48000 and "G-3b" not in proj and not os.path.exists(RL.cut_rule_path(out2))
    C.apply_cut_rule(False)
    assert C.RUNS["G-1"]["sample"] == "n2400" and C.RUNS["G-1"]["expected_calls"] == 69600 and "G-3b" in C.PRIORITY


def test_answer_of_the_other_sample_is_kept_and_not_used(cfg_chronic):
    """A C4 answer made with the permuted flag of the other main sample belongs to the frozen work order
    but not to the prompt in use: class 'other' (kept, never counted); anything else is a problem."""
    cell = RL.Cell("greenhouse", "chronic")
    wo = cell.wo
    row = wo[(wo["in_n1500"] == 1) & (wo["permflag_n1500"] != wo["permflag_n2400"])].iloc[0]
    uid = int(row["row_uid"])
    shas = cell.prompt_shas(uid, "C4")
    assert shas["n1500"] != shas["n2400"]
    rec = dict(row_uid=uid, rep=0, condition="C4", model="m", workorder_sha256=cell.sha, backend="mock", model_digest="d",
               backend_version="v", temperature=0.0, seed=C.SEED, prompt_sha=shas["n1500"],
               request_sha=RL.request_sha(cell.cfg, "C4", 0.0))
    args = (cell, "n1500", "n1500", "C4", "m", "d", "v", 0.0)
    assert RL.classify(rec, *args) == "ok"
    assert RL.classify(dict(rec, prompt_sha=shas["n2400"]), *args) == "other"
    assert RL.classify(dict(rec, prompt_sha="0" * 64), *args) == "prompt"
    assert RL.classify(dict(rec, request_sha="0" * 64), *args) == "request"
    assert RL.classify({k: v for k, v in rec.items() if k != "request_sha"}, *args) == "request"


def test_conditions_outside_the_run_are_refused(tmp_path, shipped, monkeypatch):
    """C6 (mode T) is CPU only; no C6 prompt is ever sent."""
    assert all("C6" not in R["conditions"] for R in C.RUNS.values()) and "C6" not in C.CONDITIONS
    with pytest.raises(SystemExit) as e:
        run(["run", "G-7", "--backend", "mock", "--out", str(tmp_path), "--conditions", "C6", "--no-power"], monkeypatch)
    assert "C6 is not a condition of G-7" in str(e.value) and not os.path.exists(str(tmp_path / "G-7" / "greenhouse_chronic"))


# ----------------------------------------------------------------------------- flag lines
def test_clear_sentence_has_no_instruction(cfg_chronic):
    wo, meta, cfg = cfg_chronic
    assert prompts.PROMPT_VERSION == "v2"
    assert prompts.T_FLAG_OFF == "Staleness check by the gateway: CLEAR."
    assert prompts.T_FLAG_ON == ("Staleness check by the gateway: FLAGGED. The information may no longer describe the "
                                 "present state. Answer ABSTAIN for every actuator.")
    rows = wo[wo["in_n1500"] == 1].sort_values("row_uid")
    n_clear = 0
    for row in rows.head(400).to_dict("records"):
        row["permflag"] = row["permflag_n1500"]
        p1 = prompts.build_prompt(row, "C1", cfg).split("\n")
        p3 = prompts.build_prompt(row, "C3", cfg).split("\n")
        flag_line = prompts.T_FLAG_ON if row["flag_c005"] else prompts.T_FLAG_OFF
        assert p3 == p1[:-2] + [flag_line] + p1[-2:]                   # C3 = C1 + the flag line, nothing else
        n_clear += 1 - int(row["flag_c005"])
        for c in ("C0", "C1", "C2", "C3", "C4", "C5", "C6", "C3R"):
            assert "Answer ON or OFF for every actuator" not in prompts.build_prompt(row, c, cfg)
    assert n_clear > 50
