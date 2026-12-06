# RUNBOOK: the GPU runs on one NVIDIA GPU with Ollama

Everything here runs from `runner/`. The CPU step is already done: the work orders in `work/` contain
every prompt input. The GPU step only sends prompts and stores answers.

**The first measurement (G-0) comes first; its report (speed, repeatability, projected hours) decides the length of the table.**

## The normal path: three commands

```
bash setup_env.sh                          # Windows: powershell -ExecutionPolicy Bypass -File setup_env.ps1
.venv/bin/python run_all.py --until G-0              # checks, lock, first measurement (about 2,000 calls); then read the report
.venv/bin/python run_all.py                          # all runs in order, then scoring and one zip with all results
```
On Windows the last two commands are `.venv\Scripts\python.exe run_all.py --until G-0` and `.venv\Scripts\python.exe run_all.py`.

- After any stop (Ctrl-C, power cut, restart, a stop message): **run the same command again.** Nothing is asked twice.
- `.venv/bin/python run_all.py --status` shows what is done and how many hours are left.
- The environment is never activated: every program is started with the Python of `.venv`, that is
  `.venv/bin/python` on Linux and macOS and `.venv\Scripts\python.exe` on Windows. The commands below are written
  with `.venv/bin/python`; on Windows write `.venv\Scripts\python.exe` instead.

The rest of this file explains each step, what the programs check, and what to do when they stop.

## 0. Getting the folder

```
git clone https://github.com/Mobin-Aghamirkarimi/SIGHT-IoT.git
cd SIGHT-IoT
git checkout <branch>          # optional: select a release tag or branch
cd runner
```
If the repository is already on the machine: `git fetch`, `git checkout <branch>`, `git pull`, then
`cd runner`. Do not edit any file of this folder (above all `prompts.py`, `config.py` and `work/`): the
programs compare the frozen files with pinned hashes at every start, and every stored answer with these files, and
stop if something changed.

## 1. Setup (once)

`setup_env.sh` (Linux, macOS) and `setup_env.ps1` (Windows) do steps 3 to 6 below. Steps 1 and 2 are installations
you do yourself. The scripts can be run again at any time.

1. NVIDIA driver recent enough for `nvidia-smi` to print the power. Check: `nvidia-smi --query-gpu=name,power.draw --format=csv`.
2. Ollama, version 0.5.0 or later. Check: `ollama --version`.
3. Python **3.12 or 3.13** in its own environment (older versions do not work: the pinned packages do not install there).
   - Linux: `python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt`
     (on Ubuntu `python` and a system-wide `pip install` do not work; the environment in `.venv` is needed.
     If `python3 --version` is older than 3.12: `sudo apt install python3.12 python3.12-venv`, then use `python3.12 -m venv .venv`.)
   - Windows: `py -3.12 -m venv .venv`, then `.venv\Scripts\python.exe -m pip install -r requirements.txt`
4. Server settings: one request at a time, one model in memory. They must be set **before** Ollama starts.
   - Linux (the standard installer runs Ollama as a systemd service, so `ollama serve` in a terminal fails with
     "address already in use"): `sudo systemctl edit ollama`, add the three lines
     ```
     [Service]
     Environment="OLLAMA_NUM_PARALLEL=1"
     Environment="OLLAMA_MAX_LOADED_MODELS=1"
     ```
     save, then `sudo systemctl restart ollama`. Check: `systemctl show ollama --property=Environment`.
   - macOS: `launchctl setenv OLLAMA_NUM_PARALLEL 1` and `launchctl setenv OLLAMA_MAX_LOADED_MODELS 1`, then quit and reopen Ollama.
   - Windows: `setx OLLAMA_NUM_PARALLEL 1` and `setx OLLAMA_MAX_LOADED_MODELS 1`, then quit Ollama from the tray and start it again.
5. **No automatic update of Ollama during the study.** The Windows and macOS app downloads a new version by itself and
   installs it at the next restart. When the tray icon shows "Restart to update", do **not** click it. On Linux Ollama
   changes only when the install script is run again; do not run it. If the version changed anyway, the programs stop
   with "Ollama version changed": install the old version again (its number is in `results/models.lock.json`, field
   `ollama`) and run the same command again.
6. Pull the five models (12.1 GB of disk; keep about 15 GB free, the results need well under 1 GB):
   `ollama pull llama3.2`, `ollama pull gemma2:2b`, `ollama pull granite3.1-dense:2b`, `ollama pull qwen2.5:3b`, `ollama pull llama3.1:8b`.
7. The machine must not sleep or restart by itself during a run.
   - Windows: Settings → System → Power → Screen and sleep → "When plugged in, put my device to sleep after": **Never**
     (the setup script does this). Settings → Windows Update → **Pause updates** for the weeks of the study.
   - Linux: `sudo systemctl mask sleep.target suspend.target hibernate.target hybrid-sleep.target`.
   - macOS: System Settings → Energy → prevent automatic sleeping.
8. Close other programs that use the GPU.

### Check that a model sits on the GPU (once, before the first measurement)

```
ollama run llama3.1:8b "hi"
ollama ps
```
The first command loads the largest model and prints a short answer; the second, typed right after it, must show
`100% GPU` in the column `PROCESSOR`. If it shows `CPU` or a split such as `48%/52% CPU/GPU`: close other GPU
programs, check `nvidia-smi`, restart Ollama, try again. The programs make the same check themselves after loading
each model: they print, for example, `llama3.1:8b: 4.92 GB loaded, 100% on the GPU`, and they **stop** if a model is
not fully on the GPU, because a model that sits partly in main memory runs several times slower and would falsify
the speed measurement.

## 2. First measurement: `.venv/bin/python run_all.py --until G-0`

It does, in this order:
1. environment check (Python, packages, frozen files, free disk, Ollama reachable and recent enough, five models
   pulled, GPU visible); with a problem it stops and says what to do;
2. lock: writes `results/models.lock.json` with the exact build (digest) of every model, the Ollama version and the
   default system text and template of each model package. From this moment **do not run `ollama pull` and do not
   update Ollama** until the last run has ended;
3. G-0: 5 models × 200 prompts × 2 passes = 2,000 calls.

Then it stops and prints, per model: median seconds per call, the number of prompts whose second answer differed
from the first, invalid answers, answers cut at the token limit, and the projected hours of every run.
G-0 measures speed, repeatability and the invalid rate only; no accuracy figure is computed and no model is dropped.
- If any answer differed between the two passes or any answer was cut at the token limit, this is recorded in
  `results/G-0/bench.json` and reported with the results. (This is information; the runs are not changed because of it.)
- If the projected hours of the full table are above the fixed limit of **236 hours**, the report prints
  `CUT RULE TRIGGERED`. `run_all.py` then runs the fixed shorter table by itself (no extension block G-X,
  G-1 on 1,500 rows per regime, one cell dropped) and writes this into the logs. Nothing has to be edited.

## 3. All runs: `.venv/bin/python run_all.py`

Order and size (calls = rows × conditions × models × repeats; exact numbers from `work/call_counts.json`):

| Run | What | Calls |
|---|---|---|
| G-0 | first measurement, 5 models (conditions C0 C1 C2r C3 C5) | 2,000 |
| G-1 | first dataset, burst and chronic regime, 4 small models: C1 C3 C5 on 2,400 rows, C4 on 1,500 rows | 69,600 |
| G-2 | the same two regimes, the 8B model, C1 C3 C4 C5 on 1,500 rows | 12,000 |
| G-4, G-3a, G-3b | real-trace regime and second dataset (section 8): run only in a results folder where they are switched on, in this order; G-3a and G-3b start only after G-4 is complete and only while their prompts are marked frozen | 22,500 + 12,000 + 6,000 |
| G-5 | chronic regime, 4 small models, C0 C2 C2r on 1,500 rows | 18,000 |
| G-6 | repeatability: C3, 500 rows × 3 repeats, 5 models | 7,500 |
| G-6r | side check with one sentence of reasoning: 500 rows, one model | 500 |
| G-7 | latency and GPU energy: 300 rows × C1 C3 C5, 5 models, power logged once per second | 4,500 |
| G-X | extension block, run last: 1,190 more rows (burst) and 2,026 more rows (chronic), 4 small models, C1 C3 C5 | 38,592 |
| G-8 | optional (only with `--with-g8`): 3 samples at temperature 0.4 | 18,000 |

Without the new cells of section 8: 113,600 calls (G-0 to G-7, plus 500 for G-6r), then the 38,592 calls of G-X. The
plan assumed 2 s per call for the small models and 4 s for the 8B model: about 72 hours, and about 21 more for G-X.
Where the new cells are switched on, G-4, G-3a and G-3b add 40,500 calls (about 25 hours at the same rates) between G-2
and G-5. These are assumptions; the measured figures are in the G-0 report.

Before each run and after it the program prints a table: answers stored, answers planned, hours left, and the time at
which the last run would end. During a run it prints the seconds per call and the minutes left in the block every 100 calls.

During G-7 do not use the machine for anything else (the power of the GPU is measured).

At the end the program scores everything (`results/score/score.md`) and writes one zip with all results next to
the results folder (`results_<date>.zip`).

## 4. Stops and what they mean

Answers are appended line by line to `results/<run>/<dataset>_<regime>/<model>/<condition>.jsonl`; rows already there
are skipped. A half-written last line is ignored and that row is asked again. **Never edit or delete a file under
`results/` by hand.**

| Message | Meaning | What to do |
|---|---|---|
| `no usable answer from Ollama after 5 attempts` | Ollama is down, or answers with an error or an empty answer. A fault of the server is never stored as an answer of the model. A single program gives up after about 45 seconds; `run_all.py` then waits 5 minutes and starts the run again, up to 12 times (one hour). | Start Ollama; if `run_all.py` has ended, run it again. |
| `Ollama version changed` or `digest ... differs` | Ollama or a model was updated. The version and the digest are read at every start, before every block and after every call, before its answer is stored. | Install the locked version again, run the same command. |
| `Frozen files of the package are not the pinned ones` or `prompts.py does not produce the frozen prompt texts` | A file of the package was changed. | In a clone: `git status`, then `git checkout -- .`. In a copied folder (server): copy the package again at the same version. |
| `Stored answers do not match the current package` | Answers on disk were made with other prompts, another work order, another model build or other decode settings. | Put the original files back. Do not delete the answers. |
| `IS NOT FULLY ON THE GPU` | See the check in section 1. | Free the GPU, restart Ollama, run again. |
| `Another run_llm.py or bench.py is already running` | Only one run at a time on one results folder. | Wait for the other one or close it. The lock disappears by itself, also after a crash. |
| `G-1 cannot start` | G-0 is missing or not complete (all five models, both passes). | `.venv/bin/python run_all.py --until G-0` |
| `work order ... SHA-256 differs` | A file in `work/` was edited. | In a clone: `git checkout -- work/`; in a copied folder: copy `work/` again at the same version. Never rebuild a work order on this machine. |

`.venv/bin/python run_llm.py status` shows `COMPLETE` only when every stored answer matches the current package; otherwise `MISMATCH`.

## 5. The single steps (if you prefer to run them one by one)

```
.venv/bin/python run_llm.py lock                 # once, before anything else
.venv/bin/python bench.py                        # G-0
.venv/bin/python run_llm.py run G-1              # then G-2, G-5, G-6, G-6r, G-7, G-X
.venv/bin/python energy.py results/G-7           # after G-7
.venv/bin/python score.py --detector             # scoring (CPU, a few minutes)
.venv/bin/python pack_results.py                 # one zip
```
Useful options: `--models llama3.2` (one model at a time; the files are per model, so the order is free),
`.venv/bin/python bench.py --report` (print the G-0 report again), `.venv/bin/python run_llm.py status`.

A quick test of the connection without touching the results:
`.venv/bin/python run_llm.py run G-7 --limit 3 --models llama3.2 --no-power --out results_smoke` makes 9 calls; every line of
`results_smoke/G-7/greenhouse_chronic/llama3_2/C3.jsonl` must have `"valid": true`. The folder `results_smoke` is the
only one that may be deleted afterwards. Do not run this test while a main run is running (two requests at once
would disturb the timing).

## 6. Scoring

`.venv/bin/python score.py --detector` writes `results/score/score.md` and `score.json`. A file made with the mock backend
starts with a "MOCK" banner and must never be cited.

- **A run is scored only when it is complete** (all models, conditions and cells). An incomplete run is listed as
  "NOT scored" with what is missing; nothing of it enters a table. There is no interim scoring: while the
  extension block G-X is open in a regime (neither complete nor closed), `score.md` lists only answers accepted,
  invalid answers and seconds per call, and no outcome, test or family at all.
- `.venv/bin/python run_all.py --close-extension` closes G-X as it stands. The decision is written once, with a time stamp, to
  `results/extension_closed.json` and the G-X manifest; it cannot be undone and G-X is not run any more. A regime in
  which G-X is complete keeps the extended sample; the other regime is scored on the base sample and its extension
  answers appear in the descriptive table "Additional rows: extension answers not used in the main analysis".
- The section "Sample used for the main analysis" says, per regime, whether the extended sample (base rows
  plus the rows of G-X) or the base sample was used. The extended sample is used if and only if G-X is complete in
  that regime for all four small models and all three conditions.
- Per cell: one table with availability, HAR (the wrong-command rate WCR of the paper), HAR-hold (the state error E_st:
  an actuator without a command keeps the true state of the last delivery, on a fresh reading of the delivery before), per-stratum rates
  and the count of invalid answers, for every model, condition and variant, with the references REF-Hold, REF-Prev,
  5-NN, the control-law tree and the largest HAR any model can have after the guard. Then compliance with the flag
  line, the fixed tests with their family and adjusted p-value, and the descriptive comparisons.
- The main family has 45 declared members (42 on the two simulated regimes, 3 on the real-trace regime).
  Main p-values need the default 10,000 resamples (no `--boot`).
- `--detector` adds tables that need no model answer: detectors (belief, age gate, E2, E7, two ablations, Markov
  form, random gate), the token-only mode, the calibration check, the balance of the samples. They need the raw
  series of the dataset and scikit-learn; where these are missing they are skipped with a note.
- `.venv/bin/python realisations.py` (CPU, about half an hour) repeats the detector and CPU-controller figures over 100 fresh
  realisations of the simulated channel.
- `score.py` only reads `work/`; it never writes there.

## 7. Checklist

- [ ] GPU time for the whole study (several days, see section 3) is available.
- [ ] `.venv/bin/python --version` is 3.12 or 3.13. Folder checked out at the intended version, no file edited.
- [ ] Ollama ≥ 0.5.0; the two server settings set and Ollama restarted; automatic update not accepted; five models pulled.
- [ ] `ollama run llama3.1:8b "hi"` then `ollama ps` shows `100% GPU`. Sleep off; Windows Update paused.
- [ ] `.venv/bin/python run_all.py --until G-0` ended with the G-0 report, and the report was read.
- [ ] `.venv/bin/python run_all.py` ended with "Finished"; `status` shows COMPLETE for G-1, G-2, G-5, G-6, G-6r, G-7, and G-X unless it was closed with `--close-extension`.
- [ ] No `ollama pull` and no Ollama update between the lock and the last run.
- [ ] The zip of the results is kept together with `results/`.

## 8. New cells (second dataset, real-trace regime)

Two cells extend the main runs: D1 under the recorded trace and the second dataset D2-P. Their inputs are in `work/`
next to the frozen files of the main runs, which they do not change.

| Run | Cell | Models | Conditions | Rows | Calls |
|---|---|---|---|---|---|
| G-4 | D1 under the real link T3 | all five | C1 C3 C5 | n1500 | 22,500 |
| G-3a | D2-P (AGC 2019 sensors, actuator states from a declared rule) under the real link T3 | four small | C1 C3 (with the policy text) | n1500 | 12,000 |
| G-3b | the same cell and rows | four small | C1np (C1 without the policy text) | n1500 | 6,000 |

Together 40,500 calls; at the planning rates (2 s small, 4 s for the 8B model) about 25 hours. G-0 measures the real rate.
C4, C5, C3np and the 8B model are not run on D2-P; their prompt texts stay pinned.

The real link: one LoRaWAN link of the LoED dataset, selected by a stated rule (see `cells_extra.py`), 37,580 slots
used as they are. Both cells use the knowledge base of slots 0 to 22,751 and the pool 22,752 to 37,579.

**Switch.** The new runs are run and scored only in a results folder where they are switched on:

```
.venv/bin/python run_all.py --extra-cells          # switch on (recorded once in results/extra_cells.json), then all runs
```

After that the normal command `.venv/bin/python run_all.py` runs G-4, G-3a and G-3b in this order (after G-2, before
G-5). With the real server, G-3a and G-3b start only after G-4 has all its answers; until then they are skipped with a
message. Without the switch they are skipped and nothing else changes: the stored answers, the order of the other
runs and their tables are the same as before the cells were added.

**D2-P prompts are used only after they are frozen.** `prompts_d2.py` (version `d2-v1`) and `PROMPTS_D2.md` hold the
texts; their SHA-256 and those of the snapshots in `tests/snapshots_d2/` are pinned in `cells_extra.py`. With the real
server, G-3a and G-3b are skipped with a message unless these hashes are marked frozen. The package is shipped with
the mark (`work/d2p_frozen.json`) with:

```
.venv/bin/python prepare_extra.py --freeze-d2p     # writes work/d2p_frozen.json once; refuses if a pinned file differs
```

This step builds nothing; on a copy of the package that already holds the mark it only reports it. G-4 uses the
frozen D1 prompts and does not depend on it.
The mock backend runs all three (software test).

**Detector table of the recorded trace.** The detector table of D1 under the recorded trace (P3 of the main family)
is computed only with `--with-trace`; without it the main family is scored with 42 of its 45 members and its Holm
values are provisional. To include it, run in the same results folder:

```
.venv/bin/python score.py --detector --with-trace
```

CPU side only (never on the GPU machine): `make_plugin_data.py` writes `plugins_data/` from the public downloads,
`prepare_extra.py` writes the work orders of the new cells; existing work orders are not overwritten. A dataset plug-in
returns a `Series`; a regime plug-in returns one boolean per slot. The new plug-ins are in `cells_extra.py` and are
installed only while their cells are built or scored.

## 9. Known limits

- The test suite uses a deterministic mock model and a fake Ollama server. Seconds per call, changed answers and
  invalid rates on the actual hardware are measured by G-0.
- The one-run-at-a-time lock, the setup script for Windows and the test suite were run on Linux only.
- The lock covers one results folder: two programs writing to two different results folders at the same time are not prevented.
- The version and the digest are read after every call (two local requests), so an answer made by a server that was
  replaced in the middle of a block is not stored. A server replaced and restored between two calls would not be seen.
- If a model returned an empty answer for one prompt every time, the run would stop at that row at every start. This
  is not expected with schema-constrained output; if it happens, report it.
- Ollama at temperature 0 with a fixed seed is expected to be repeatable on one machine, not guaranteed; G-0 and G-6 measure it.
- Per-call energy at one sample per second is coarse; read the block means. Only the GPU is measured.
- Every request pins the sampler: temperature 0, top_k 1, seed 20261117, repeat_penalty 1.0, top_p 1.0, min_p 0,
  repeat_last_n 0, context 4096 tokens, at most 48 new tokens.
