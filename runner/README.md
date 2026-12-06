# Runner: prompts, model runs and scoring

Code and frozen inputs of the evaluation in the paper *SIGHT: A Staleness-Aware Guard Against Wrong Commands From
Small LLM Controllers Under Lossy IoT Telemetry*. The package asks five local language models, served by Ollama on one GPU, to
decide three greenhouse actuators from sensor readings that may be stale, and scores how often a wrong command
is issued, how often a command is available, and what a deterministic guard at the receiver changes.

## What is in here

| Part | Files |
|---|---|
| Frozen inputs: sampled readings with everything a prompt needs, and their hashes | `work/` |
| Exact prompt texts and their frozen copies | `prompts.py`, `PROMPTS.md`, `tests/snapshots/` |
| The runs (resumable, one request at a time, fixed seed, schema-constrained answers) | `run_all.py`, `bench.py`, `run_llm.py`, `energy.py` |
| Scoring: metric, cluster bootstrap, fixed tests, CPU-only tables | `score.py`, `realisations.py` |
| Building the inputs from the raw series (already done; CPU only) | `prepare.py`, `estimator.py`, `datasets.py` |
| The two added cells (D1 under a real LoRaWAN link; second dataset D2-P) | `cells_extra.py`, `prepare_extra.py`, `estimator_d2.py`, `prompts_d2.py`, `PROMPTS_D2.md`, `score_extra.py`, `make_plugin_data.py`, `plugins_data/` |
|| Step-by-step instructions for the machine with the GPU | `RUNBOOK.md` ||
| Tests (deterministic mock model and a fake server; no GPU needed) | `tests/` |

The protocol (samples, conditions, tests, families, cut rule) is fixed in the code, which refuses to run if a frozen file, a prompt text, a model build or the Ollama version differs from what was fixed.

## Requirements

- Python 3.12 or 3.13; packages pinned in `requirements.txt` (numpy, pandas; scipy and scikit-learn only for the CPU steps).
- Ollama 0.5.0 or later with the models `llama3.2`, `gemma2:2b`, `granite3.1-dense:2b`, `qwen2.5:3b`, `llama3.1:8b` (12.1 GB).
- One NVIDIA GPU with 24 GB of memory (the largest model needs about 5 GB); `nvidia-smi` for the power log.
- The CPU-only steps (`prepare.py`, the CPU tables of `score.py`, `realisations.py`) also need the raw series of the
  dataset under `data/d1_series/` of the repository (`bash reproduce.sh data`).

## Reproduce

```
bash setup_env.sh                      # Windows: powershell -ExecutionPolicy Bypass -File setup_env.ps1
.venv/bin/python run_all.py --until G-0          # checks, locks the model builds, measures speed and repeatability
.venv/bin/python run_all.py                      # all runs in the fixed order, then scoring and one zip
```

The environment is not activated; the programs are started with the Python of `.venv`: `.venv/bin/python` on Linux
and macOS, `.venv\Scripts\python.exe` on Windows (for example `.venv\Scripts\python.exe run_all.py --until G-0`).

Everything is resumable: after any interruption run the same command again. `.venv/bin/python run_all.py --status` shows what
is done and the hours left. Without a GPU the whole pipeline can be exercised with a deterministic stand-in:
`.venv/bin/python run_all.py --backend mock --out results_mock` (its output is labelled MOCK and is not data), and
`.venv/bin/python -m pytest tests -q` runs the test suite.

CPU-only results (no model involved): `.venv/bin/python score.py --detector` prints the detector tables;
`.venv/bin/python realisations.py` repeats them over 100 new loss sequences of each simulated regime, and
`.venv/bin/python score.py --detector --with-trace` adds the detector table of D1 under the recorded trace.

## Runtime

The runtime depends on the GPU and is measured by the first step: `.venv/bin/python run_all.py --until G-0` makes 2,000 calls
and prints the projected hours of every run. The run table has 113,600 calls on the first dataset (plus an
extension block of 38,592 calls that is run last); as a planning assumption of 2 s per call for the small models
and 4 s for the 8B model this is about 72 hours without and 93 hours with the extension. While the extension block
is open (neither complete nor closed with `run_all.py --close-extension`), the scoring reports counts only. If the measured
projection exceeds a fixed limit, a fixed shorter table is run instead; the decision is mechanical and is logged.

The two added cells (runs G-4, G-3a and G-3b, in this order: 40,500 calls, about 25 hours at
the planning rates) are run and scored only in a results folder where they are switched on: `.venv/bin/python run_all.py --extra-cells`
(RUNBOOK, section 8). The prompts of the second dataset (version `d2-v1`) are pinned by their hashes; G-3a and G-3b
are asked of a real model only while these hashes are marked frozen (`work/d2p_frozen.json`, written by
`prepare_extra.py --freeze-d2p`) and only after G-4 is complete. The detector
table of D1 under the recorded trace is computed with `score.py --detector --with-trace`.

## Outputs

`results/` holds one JSON line per call (raw answer, validity, model digest, Ollama version, hashes of the prompt,
of the work order and of the decode settings), the manifests, `G-0/bench.json`, the power log of G-7 and
`score/score.md` with all tables. Answers are never repaired or dropped: an invalid answer is stored as it is and
scored as "no command" (with a sensitivity column that counts it as wrong).

## Third-party data

`plugins_data/agc2019_reference_sensors.csv`: six sensor channels of the Autonomous Greenhouse Challenge, Second Edition
(2019), compartment Reference (Hemming et al., 4TU.ResearchData, doi:10.4121/uuid:88d22c60-21b3-4ea8-90db-20249a5be2a7,
CC0). `plugins_data/loed_link_T3_delivery.csv`: the delivery sequence of one uplink of LoED, The LoRaWAN at the Edge
Dataset (Bhatia, Breza, Marfievici, McCann, DATA '20; Zenodo, doi:10.5281/zenodo.4121430, CC BY 4.0). Both are
derived by `make_plugin_data.py` from the published files; see `plugins_data/README.md`.

## Citation

To be added with the paper.
