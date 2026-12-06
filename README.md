# SIGHT: A Staleness-Aware Guard Against Wrong Commands From Small LLM Controllers Under Lossy IoT Telemetry

Code, frozen inputs and CPU results for the paper *SIGHT: A Staleness-Aware Guard Against Wrong Commands From Small
LLM Controllers Under Lossy IoT Telemetry* (submitted to the IEEE Internet of Things Journal).
Repository: `https://github.com/Mobin-Aghamirkarimi/SIGHT-IoT`.

SIGHT is a deterministic guard on the site controller of an IoT deployment, placed between a small language-model
(LLM) controller and the actuators, for sites whose sensor nodes report over a lossy low-power link. It needs no access
to the model weights, no extra model call and no radio traffic, and it only withholds commands, so it never raises the
wrong-command rate (WCR). Its staleness gate withholds every command when a closed-form staleness belief, built from
decision margins, signal drift and age and calibrated on self-labeled pairs of delivered readings, marks the held
reading as probably decision-stale; its evidence check withholds a command that contradicts five unanimous retrieved
cases. The evaluation uses greenhouse data: the logged readings and actuator states of a smart greenhouse (D1) are
replayed under simulated burst and chronic loss and a recorded LoRaWAN trace for five open-weight models of 2 to 8
billion parameters served by Ollama and nine further checkpoints, complemented by a second greenhouse dataset with a
prompt-stated policy (D2-P), a sweep of 72 channels with transmitter-side remedies and 21 further recorded links. The
detectors, the channel study and the figures run on the CPU; the LLM runs need one GPU.

## Requirements

- Linux or macOS with bash; Python 3.12 or 3.13. Packages are pinned in `requirements.txt` (numpy, pandas, scipy,
  scikit-learn, matplotlib, pytest); `bash reproduce.sh setup` creates `.venv/` with them.
- About 1 GB of free disk for the CPU parts (2 GB more for the LoED archive used by the real-link and channel steps).
- GPU parts only: one NVIDIA GPU with 24 GB of memory (the paper used an RTX 4090), Ollama 0.5.0 or later, about
  30 GB of disk for the five main models and up to 70 GB more for the further checkpoints.

## Quick start (CPU only)

```
bash reproduce.sh setup        # .venv from requirements.txt (about 1 min)
bash data/fetch_d1.sh          # D1 source file (Kaggle account needed, see data/README.md)
bash reproduce.sh data         # D1 series and the frozen inputs, all SHA-256 checked (about 7 min)
bash reproduce.sh test         # test suites of all packages (about 1 h on 2 cores)
bash reproduce.sh quick        # detector tables (simulated regimes, recorded trace, D2-P), Figs. 2-4 (about 10 min)
```

`bash reproduce.sh all-cpu` runs these steps in order. `bash reproduce.sh cpu-full` recomputes every CPU result from
scratch: 100 new loss sequences per regime, the further detector analyses, the 21 further LoED links and the
72-channel study (about 16 core-hours; `JOBS` sets the number of processes). Every step checks its inputs against
recorded SHA-256 values and stops with a message if anything differs. Outputs go to `results/cpu/`.

## Mapping: paper item -> command -> output

GPU commands run in `runner/` (or the folder named) after `bash reproduce.sh data`; see "GPU runs" below. The scoring
step of the GPU runs writes `runner/results/score/score.md` and `score.json` (short: `score.md`).

| Paper item | Command | Output |
|---|---|---|
| Table I (positioning), Table II (notation), Fig. 1 (architecture) | none (literature, definitions, drawing) | - |
| Table III: AV, H_F, H_V, H_S, WCR and E_st without and with SIGHT, five models, burst and chronic; guard bound | GPU: `python run_all.py` | `score.md`: cells `greenhouse/burst` and `greenhouse/chronic`, plain prompt, raw and gate + evidence check, guard bound |
| Table IV: flag line and obedience (16 prompt tests, Holm) | GPU: `python run_all.py` | `score.md`: main test family (flag line P1r; obedience under the randomized-flag prompt P4) |
| Table V: SIGHT on the recorded trace and on D2-P | GPU: `python run_all.py --extra-cells` (`runner/RUNBOOK.md`, section 8) | `score.md`: cells `greenhouse/trace` and `agc/trace` |
| Table VI: nine further checkpoints | GPU: `followup/` (`followup/README.md`) | `results_followup/score/score_followup.md`, `.json` |
| Fig. 2: missed decision-stale readings of the detectors (burst, chronic, recorded trace) | `bash reproduce.sh quick` (or `figures` after `quick`) | `results/cpu/figures/fig_detectors.pdf` (committed copy: `figures/fig_detectors.pdf`); inputs `results/cpu_reference/realisations.json` and `results/cpu/detector_trace/score/score.json` |
| Fig. 3: channel sweep over 72 channels | `bash reproduce.sh quick` (maps from the stored tables); `bash reproduce.sh cpu-full` (tables from scratch) | `results/cpu/figures/fig_sweep.pdf` (committed copy: `figures/fig_sweep.pdf`); tables `channel_study/out/figures/*.csv` |
| Fig. 4: transmitter-side remedy and gate on four channels | `bash reproduce.sh quick`; `bash reproduce.sh cpu-full` | `results/cpu/figures/fig_remedies.pdf` (committed copy: `figures/fig_remedies.pdf`); table `channel_study/out/figures/table_baselines_main.csv` |
| Fig. 5: prompt lines on D1 | none (verbatim prompt) | `runner/prompts.py`, `runner/PROMPTS.md`, `runner/tests/snapshots/` |
| Section VI-A: strata of D1 and of the recorded trace | `bash reproduce.sh quick` | `results/cpu/detector/score/score.md` (checked against `results/cpu_reference/detector_score.json`), `results/cpu/detector_trace/score/score.md` |
| Section VI-B and Appendix C: loss regimes and their parameters | `bash reproduce.sh data` | `data/d1_series/<regime>/network_sim_params.json` (parameters and selection rule) |
| Sections VI-C and VI-E: decoding repeatability, sampling design | GPU: `python run_all.py`; the work orders are built by `runner/prepare.py` | `score.md` (repeatability), `runner/work/*.meta.json` (samples and weights) |
| Section VII-A: overall effect, where the models fail, role of each part, availability and cost, SIGHT as a monitor, robustness to the prompt format, actuator state | GPU: `python run_all.py` | `score.md`, `score.json`: plain, flag, randomized-flag and no-case prompts, each raw, behind the gate, the evidence check and both; references of each cell |
| Section VII-A and Appendix A: order of the answer keys | GPU: `keyorder/` (`keyorder/README.md`) | `keyorder/out/keyorder_report.md`, `keyorder_results.json` |
| Section VII-B: commissioning, belief, age gate and baselines on the main sequences | `bash reproduce.sh quick` | `results/cpu/detector/score/score.md` |
| Section VII-B: chronic, burst and learned baselines over 100 new loss sequences | `bash reproduce.sh cpu-full` (`runner/realisations.py`; 10 sequences in `quick`) | `results/cpu/realisations/realisations/realisations.md` (stored: `results/cpu_reference/realisations.md`, `.json`) |
| Section VII-B: recorded trace (belief, age gate, logistic baseline, volatility horizon; Holm-adjusted tests) | `bash reproduce.sh quick` | `results/cpu/detector_trace/score/score.md` |
| Section VII-B and Appendix D: 21 further LoED links | `bash reproduce.sh cpu-full` (`real_links/run.sh tables`) | `results/cpu/real_links/reallinks_detector.txt`, `.json` |
| Section VII-C and Appendix C: channel dependence, usefulness of the gate, remedies, time on air, acknowledgments, repetition | `bash reproduce.sh cpu-full` (`channel_study/run.sh`) | `channel_study/out/`: `readings.md`, `sweep_cells.csv`, `sweep_stats.csv`, `anchors.csv`, `baselines_summary.csv`, `baselines_realizations.csv`, `classA.csv`, `airtime.csv` |
| Section VII-D: new loss sequences, model size and newer releases | GPU: `followup/` | `results_followup/score/score_followup.md` |
|| Section VII-D: recorded trace and D2-P transfer test | GPU: `python run_all.py --extra-cells`; detector part (belief, baselines, gate miss on D2-P): `bash reproduce.sh quick` | `score.md`: cells `greenhouse/trace` and `agc/trace`; `results/cpu/detector_trace/score/score.md` (cell `agc/trace`) ||
| Section VIII: inference latency on the GPU | GPU: `python run_all.py` (run G-7) | `runner/results/G-7/energy_latency.json` |
| Section VIII: inference latency on a laptop CPU | `python latency/bench_latency.py run` (Ollama on the CPU) | `latency/latency_results.json`, `latency_summary.md` (recorded run) |
||| Appendix B: margin, raw belief, volatility horizon and logistic baseline, declared-policy form and calibration check on D2-P | `bash reproduce.sh quick`; `bash reproduce.sh cpu-full` (`analyses/reproduce.py`: margin alone and further detector analyses over loss sequences) | `results/cpu/detector/score/score.md`, `results/cpu/detector_trace/score/score.md` (cells `greenhouse/trace`, `agc/trace`), `results/cpu/analyses/reproduced.md`; code `runner/estimator.py`, `runner/estimator_d2.py` |||
| Appendix C: statistics and fits of the recorded links | `bash reproduce.sh cpu-full` | `channel_study/out/links_channel.csv`, `links_gefit.csv`, `links_union_counts.csv` |
| Data and code availability: additional per-model, per-channel and per-condition results | none | `results/additional_results.md` |

The outputs of the programs use short codes: C0, C1, C3 and C4 are the no-case, plain, flag and randomized-flag
prompts; HAR is the WCR and HAR-hold the state error E_st; ECC-a is the evidence check; E2 is the volatility horizon
and E7 the logistic baseline (full list: `results/README.md`).

## GPU runs

Run on the machine with the GPU, from `runner/` (details and troubleshooting: `runner/RUNBOOK.md`):

```
bash setup_env.sh                                  # .venv, checks Ollama, pulls the five models
.venv/bin/python run_all.py --until G-0            # checks, locks model builds, measures speed (2,000 calls)
.venv/bin/python run_all.py                        # every run in the fixed order, then scoring
.venv/bin/python run_all.py --extra-cells          # D1 under the recorded trace and D2-P (RUNBOOK, section 8)
.venv/bin/python score.py --detector --with-trace  # scoring with the detector tables of the recorded trace
```

The frozen inputs must be in place first (`bash reproduce.sh data`). Runtime: 113,600 calls on D1 plus an extension
block of 38,592 calls (about 72 h and 93 h at the planning rates of 2 s per call for the small models and 4 s for the
8B model), and 40,500 calls of the added cells (about 25 h). All runs are resumable; `run_all.py --status` shows the
hours left. Without a GPU the whole pipeline can be exercised with a deterministic stand-in model:
`.venv/bin/python run_all.py --backend mock --out results_mock` (its output is labelled MOCK and is not data).

The further checkpoints and new loss sequences (`followup/README.md`) and the answer-key order test
(`keyorder/README.md`) use the same frozen runner. The scoring step of the key-order test
(`python analyze.py --answers out --archive <results of the main runs> --runner ../runner`) needs no GPU.

## Layout

| Folder | Content |
|---|---|
| `runner/` | prompts, model runs, scoring (metric, cluster bootstrap, tests, detector tables), preparation of the inputs, tests; `work/` holds the frozen inputs |
| `followup/` | further checkpoints and new loss sequences (Table VI, Appendix D) |
| `keyorder/` | answer keys in reverse order (Appendix A) |
| `real_links/` | detectors on the 21 further LoED links (CPU) |
| `channel_study/` | channel sweep, transmitter-side remedies, time on air, recorded-link statistics (CPU); `out/` holds the results |
| `analyses/` | further detector analyses over loss sequences (CPU) |
| `figures/` | scripts of Figs. 2-4 (they read stored result tables only) and the three figures |
| `latency/` | standalone CPU latency benchmark with Ollama and the recorded laptop run |
| `data/` | download, derivation and checks of the third-party data (`data/README.md`); `d1_series/` holds the D1 series per loss regime and the channel parameters |
| `results/` | `cpu_reference/`: stored CPU outputs used in the paper; `additional_results.md`; `cpu/`: outputs of `reproduce.sh` |

Each package checks its own files and the files it imports against recorded SHA-256 lists (`MANIFEST.sha256`,
`channel_study/frozen.sha256`, `channel_study/inputs.sha256`); a changed file stops the run.

## Data sources and licences

| Data | Source | Licence | In this repository |
|---|---|---|---|
| D1: greenhouse sensor and actuator series (37,920 five-minute rows) | W. D. Abdullah, M. I. Lafta, "IoT Agriculture 2024", Kaggle, https://www.kaggle.com/datasets/wisam1985/iot-agriculture-2024; M. I. Lafta, W. D. Abdullah, Samarra J. Pure Appl. Sci. 6(2):232-241, 2024, doi:10.54153/sjpas.2024.v6i2.837 | CC BY-ND 4.0 | not included; `data/fetch_d1.sh` downloads it, `data/derive_d1.py` and `data/prepare_inputs.py` rebuild every derived file with SHA-256 checks |
| D2-P: Autonomous Greenhouse Challenge, 2nd edition (2019), compartment Reference | S. Hemming, F. de Zwart, A. Elings, A. Petropoulou, I. Righini, 4TU.ResearchData, doi:10.4121/uuid:88d22c60-21b3-4ea8-90db-20249a5be2a7 | CC0 | six sensor channels in `runner/plugins_data/agc2019_reference_sensors.csv` (rebuilt by `runner/make_plugin_data.py agc`) |
| LoED: The LoRaWAN at the Edge Dataset | L. Bhatia, M. Breza, R. Marfievici, J. A. McCann, Proc. DATA '20, 2020, doi:10.1145/3419016.3431491; Zenodo, doi:10.5281/zenodo.4121430 | CC BY 4.0 | delivery sequence of the recorded-trace link in `runner/plugins_data/loed_link_T3_delivery.csv`; the archive (398 MB) is downloaded by `real_links/run.sh` and `channel_study/run.sh` and SHA-256 checked |
| Language models | Ollama library: `llama3.2`, `gemma2:2b`, `granite3.1-dense:2b`, `qwen2.5:3b`, `llama3.1:8b`; further checkpoints in `followup/cells_followup.py` | licences of the model publishers | not included; pulled by the setup scripts and pinned by digest |

## Citation

To be added with the paper.
