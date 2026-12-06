# Order of the answer keys (Appendix A)

Asks the requests of the main study again with one change: the three actuator keys are listed in reverse order
(WaterPump, Watering, Fan) in the JSON schema sent as `format` and in the answer line that ends the prompt. Rows:
the n1500 sample of D1, burst and chronic regimes; flag prompt (C3) and plain prompt (C1); the five main models.
The frozen-order answers on the same rows already exist in the archive of the main study, so only the reversed order
is asked (30,000 calls), plus a re-ask control of the frozen request (C3, chronic, 300 rows per model, 1,500 calls).

The folder is standalone: it imports the frozen study package (`../runner`, or its copy in `~/sight_run`)
read-only and writes only into its own output folder (`out/` by default). It changes no file of the study package, of
the follow-up runs or of their results folders, and it never pulls a model.

| File | What |
|---|---|
| `study.py` | run table (models, blocks, order), hard stop, locked digests, pinned inputs, request builders |
| `archive.py` | read-only access to the frozen-order answers in the main study's results folder or zip |
| `build_requests.py` | rebuilds every frozen-order prompt and checks it against the recorded one, then writes the request files |
| `run.sh` | asks the requests one at a time with curl, in the fixed order, with the stopping rule |
| `kit.py` | helpers of `run.sh` (checks, fit rule, resume, status, pack) |
| `analyze.py` | scoring with the study's frozen scorer and the specified tests |

## On the GPU server

Keep this folder outside `~/sight_run`. The test runs while the follow-up runs are paused after their unit F-RPs
(before F-R06):

```
cd ~/sight_run/followup && ./followup.sh status   # wait until F-RPs is complete
./followup.sh stop                                  # pause the follow-up (every answer is kept)
bash run.sh                                         # in this folder: checks, build, run, status, pack
bash run.sh                                         # after any stop: asks only the rows without an answer
cd ~/sight_run/followup && ./followup.sh run       # only after run.sh has exited
python3 kit.py status --out out                     # progress at any time
```

`run.sh` refuses while any program of the study runs (`run_followup.py`, `score_followup.py`, `prepare_followup.py`,
`run_llm.py`, `run_all.py`, `bench.py`, `score.py`; checked again before every call) and unless the status table of
the follow-up runs shows F-RPs complete. If the follow-up is already inside F-R06 or a later unit when it is stopped,
its partial unit is resumed later under its own rules.

Options: `--url` (default `http://localhost:11434`), `--runner DIR` (frozen package; default `~/sight_run`, else
`../runner`; required when this folder is used outside the repository), `--archive PATH`
(results folder or zip of the main study; default `<runner>/results`), `--out DIR`, `--followup DIR` (default
`~/sight_run/followup`), `--followup-python PY` (default `~/sight_run/.venv/bin/python`). Needs bash, curl and
python3; `jq` is used when present, otherwise python3 checks each answer.

Checks: the frozen inputs have their pinned SHA-256; every rebuilt frozen-order prompt and request fingerprint equals
the one stored with the answer of the main study, and the request manifest has its specified SHA-256; the server runs
the locked Ollama version and model digests (at the start of every block, every 200 calls and after any retried call);
the model is fully in GPU memory and is released at the end of its block. A block starts
only if all of it fits before the hard stop (2026-11-21T08:00Z) at 1.5 times the seconds per call measured so far; if
it does not fit, no later block starts. No call, first attempt or retry, is sent after the hard stop. Answers are appended to
`out/answers/<block>.jsonl`; `run.sh` ends with `out/keyorder_results_<time>.tar.gz` and its SHA-256.

## Scoring (no GPU)

```
python3 analyze.py --answers out [--archive PATH] [--runner DIR]
```

Needs numpy and pandas (the environment of the study package). Writes `out/keyorder_report.md` and
`out/keyorder_results.json`. `--boot 2000` gives a quick look; the specified number of resamples is 10,000.
