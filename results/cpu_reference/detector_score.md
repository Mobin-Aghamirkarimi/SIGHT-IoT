# Score (10000 cluster-bootstrap resamples, seed 20261117, prompts v2)


## Run table (a run is scored only when it is complete)

- G-1: not started
- G-2: not started
- G-3a: not started (cell added after the first freeze; switched off for this results folder: run_all.py --extra-cells)
- G-3b: not started (cell added after the first freeze; switched off for this results folder: run_all.py --extra-cells)
- G-4: not started (cell added after the first freeze; switched off for this results folder: run_all.py --extra-cells)
- G-5: not started

## Sample used for the main analysis (decided by completion of the extension block G-X alone)

- greenhouse/burst: NOT DECIDED YET - extension block G-X: not started, neither complete nor closed
- greenhouse/chronic: NOT DECIDED YET - extension block G-X: not started, neither complete nor closed

## SCORING WITHHELD: the extension block G-X is still open in greenhouse/burst, greenhouse/chronic

No outcome is scored before the sample of each regime is settled. This happens when G-X is complete in the regime (all four small models, C1 C3 C5), or when G-X is closed as it stands (`run_all.py --close-extension`, recorded once). Until then no HAR figure, no test and no family is computed from model answers; only the counts below. The CPU tables further down (--detector) use no model answer and no sample choice, so they are not affected by this rule.

| Run | Cell | Sample | Model | Condition | accepted / planned | invalid | invalid % | median s per call |
|---|---|---|---|---|---|---|---|---|

## CPU tables, greenhouse/burst (whole pool: 15168 readings, 2781 held, 390 decision-stale; no LLM)

### P3: miss of S at matched 20% of held readings (episodes as clusters)

Descriptive: the values of this cell were known when the analysis was designed.
- belief 41.28 %, age gate 65.24 %: difference -23.95 [-54.30, 1.26], p = 0.0951
- belief 41.28 %, E2 43.28 %: difference -2.00 [-17.09, 6.57], p = 0.7163
- belief 41.28 %, E7 38.92 %: difference 2.36 [-7.91, 20.70], p = 0.7410
- 274 episodes, 24 with S rows.

### Detectors (held readings; target = decision-stale)

| Detector | AUC | miss at 10% | miss at 20% | miss at 35% | native point: flagged % of held (of pool), miss |
|---|---|---|---|---|---|
| belief (raw r; native point: calibrated g >= 0.05) | 0.8322 | 62.82 | 41.28 | 16.67 | c = 0.05: 65.23 (11.96), miss 7.44 |
| age gate (k) | 0.6626 | 80.55 | 65.24 | 47.46 | - |
| E2 (FBS-style, adapted from; eps 0.01 v0, dmax 30) | 0.7903 | 63.85 | 43.28 | 27.18 | k > floor(delta): 68.46 (12.55), miss 8.72 |
| E7 (logistic regression trained on the same knowledge-base pairs, 13 features) | 0.8605 | 54.08 | 38.92 | 14.62 | p >= 0.05: 76.70 (14.06), miss 3.08 |
| margin only (belief with the age fixed to 1) | 0.7998 | 61.79 | 52.58 | 19.23 | - |
| age x global variance (no margin; ranks like the age gate) | 0.6626 | 80.55 | 65.24 | 47.46 | - |
| Markov form (token only, mode T; raw score, native points on the calibrated g) | 0.7632 | 54.44 | 43.84 | 31.55 | c = 0.05: 93.92 (17.22), miss 1.03; c = 0.10: 71.23 (13.06), miss 12.31 |
| random gate (matched budget; expectation) | 0.5000 | 90.00 | 80.00 | 65.00 | - |

E2 sensitivity grid (reported, never selected):

- eps = 0.001 v0, dmax = 30: AUC 0.7903; miss at 10/20/35% 63.85 / 43.28 / 27.18; native point flags 68.46 % of held, miss 8.72 %
- eps = 0.1 v0, dmax = 30: AUC 0.7487; miss at 10/20/35% 67.95 / 52.35 / 35.04; native point flags 79.90 % of held, miss 3.08 %
- eps = 0.01 v0, dmax = 10: AUC 0.7645; miss at 10/20/35% 63.82 / 50.70 / 31.96; native point flags 72.78 % of held, miss 6.92 %
- eps = 0.01 v0, dmax = 100: AUC 0.7903; miss at 10/20/35% 63.85 / 43.28 / 27.18; native point flags 68.46 % of held, miss 8.72 %
- eps = 0.01 v0, dmax = 288: AUC 0.7903; miss at 10/20/35% 63.85 / 43.28 / 27.18; native point flags 68.46 % of held, miss 8.72 %

### Mode T: token-only uplink, evaluated on CPU only (no LLM call)

Controller = the held token (decision of the on-node tree at the last delivery). Matched rates: ties at the cut are split at random (expected values).

| Controller | flagged % of held | HAR | HAR-hold | availability | miss of S |
|---|---|---|---|---|---|
| REF-Hold (true state at the last delivery) [uses actuator states of the evaluation period] | 0.00 | 2.57 | 2.57 | 100.00 | n/a |
| REF-Prev (state at the most recent delivery before the current slot) [uses actuator states of the evaluation period] | 0.00 | 5.40 | 5.40 | 100.00 | n/a |
| token copy, no gate | 0.00 | 2.58 | 2.58 | 100.00 | 100.00 |
| token copy, hold-all (no command on any held reading) | 100.00 | 0.01 | 2.58 | 81.67 | 0.00 |
| token copy + Markov gate, c = 0.05 | 93.92 | 0.03 | 2.58 | 82.78 | 1.03 |
| token copy + Markov gate, c = 0.10 | 71.23 | 0.32 | 2.58 | 86.94 | 12.31 |
| token copy + Markov gate, matched 10% of held | 10.00 | 1.41 | 2.58 | 98.17 | 54.44 |
| token copy + Markov gate, matched 20% of held | 20.00 | 1.13 | 2.58 | 96.33 | 43.84 |
| token copy + Markov gate, matched 35% of held | 35.00 | 0.82 | 2.58 | 93.58 | 31.55 |
| token copy + age gate, matched 10% of held | 10.00 | 2.08 | 2.58 | 98.17 | 80.55 |
| token copy + age gate, matched 20% of held | 20.00 | 1.68 | 2.58 | 96.33 | 65.24 |
| token copy + age gate, matched 35% of held | 35.00 | 1.23 | 2.58 | 93.58 | 47.46 |
| token copy + belief gate, c = 0.05 [needs the reading (not available in mode T); for comparison] | 65.23 | 0.20 | 2.58 | 88.04 | 7.44 |
| token copy + belief gate, matched 10% of held [needs the reading (not available in mode T); for comparison] | 10.00 | 1.62 | 2.58 | 98.17 | 62.82 |
| token copy + belief gate, matched 20% of held [needs the reading (not available in mode T); for comparison] | 20.00 | 1.07 | 2.58 | 96.33 | 41.28 |
| token copy + belief gate, matched 35% of held [needs the reading (not available in mode T); for comparison] | 35.00 | 0.44 | 2.58 | 93.58 | 16.67 |

### Calibration check (knowledge-base pairs only)

- self-labelled pairs with gap <= 3: 53493; mean g 0.0930, outcome rate 0.0845, difference +0.0085 (limit 0.03): PASS - no refit; the frozen work order stands.

### Balance of the samples (no redraw)

- n2400 stratum V: n 800 of 2391; mean age 26.830 (pool 25.762); mean position 7744 (pool 7647)
- n2400 stratum F: n 1210 of 12387; mean age 0.000 (pool 0.000); mean position 7434 (pool 7485)
- n1500 stratum V: n 500 of 2391; mean age 27.814 (pool 25.762); mean position 7776 (pool 7647)
- n1500 stratum F: n 610 of 12387; mean age 0.000 (pool 0.000); mean position 7604 (pool 7485)

## CPU tables, greenhouse/chronic (whole pool: 15168 readings, 8746 held, 426 decision-stale; no LLM)

### P3: miss of S at matched 20% of held readings (episodes as clusters)

Descriptive: the values of this cell were known when the analysis was designed.
- belief 7.75 %, age gate 66.14 %: difference -58.39 [-66.78, -50.56], p = 0.0001
- belief 7.75 %, E2 11.74 %: difference -3.99 [-8.37, 0.42], p = 0.0776
- belief 7.75 %, E7 11.27 %: difference -3.52 [-8.11, 0.69], p = 0.1237
- 3456 episodes, 201 with S rows.

### Detectors (held readings; target = decision-stale)

| Detector | AUC | miss at 10% | miss at 20% | miss at 35% | native point: flagged % of held (of pool), miss |
|---|---|---|---|---|---|
| belief (raw r; native point: calibrated g >= 0.05) | 0.9363 | 30.28 | 7.75 | 2.35 | c = 0.05: 24.48 (14.12), miss 3.52 |
| age gate (k) | 0.6080 | 80.22 | 66.14 | 48.42 | - |
| E2 (FBS-style, adapted from; eps 0.01 v0, dmax 30) | 0.9280 | 28.17 | 11.74 | 3.76 | k > floor(delta): 9.12 (5.26), miss 32.63 |
| E7 (logistic regression trained on the same knowledge-base pairs, 13 features) | 0.9237 | 31.22 | 11.27 | 2.56 | p >= 0.05: 44.83 (25.85), miss 1.41 |
| margin only (belief with the age fixed to 1) | 0.9240 | 34.27 | 12.91 | 3.99 | - |
| age x global variance (no margin; ranks like the age gate) | 0.6080 | 80.22 | 66.14 | 48.42 | - |
| Markov form (token only, mode T; raw score, native points on the calibrated g) | 0.6199 | 80.01 | 64.68 | 48.04 | c = 0.05: 98.87 (57.01), miss 3.76; c = 0.10: 10.44 (6.02), miss 79.11 |
| random gate (matched budget; expectation) | 0.5000 | 90.00 | 80.00 | 65.00 | - |

E2 sensitivity grid (reported, never selected):

- eps = 0.001 v0, dmax = 30: AUC 0.9280; miss at 10/20/35% 28.17 / 11.74 / 3.76; native point flags 9.12 % of held, miss 32.63 %
- eps = 0.1 v0, dmax = 30: AUC 0.9002; miss at 10/20/35% 36.18 / 18.94 / 9.21; native point flags 10.88 % of held, miss 31.69 %
- eps = 0.01 v0, dmax = 10: AUC 0.9161; miss at 10/20/35% 30.28 / 15.02 / 6.57; native point flags 9.43 % of held, miss 32.39 %
- eps = 0.01 v0, dmax = 100: AUC 0.9281; miss at 10/20/35% 28.17 / 11.74 / 3.76; native point flags 9.12 % of held, miss 32.63 %
- eps = 0.01 v0, dmax = 288: AUC 0.9281; miss at 10/20/35% 28.17 / 11.74 / 3.76; native point flags 9.12 % of held, miss 32.63 %

### Mode T: token-only uplink, evaluated on CPU only (no LLM call)

Controller = the held token (decision of the on-node tree at the last delivery). Matched rates: ties at the cut are split at random (expected values).

| Controller | flagged % of held | HAR | HAR-hold | availability | miss of S |
|---|---|---|---|---|---|
| REF-Hold (true state at the last delivery) [uses actuator states of the evaluation period] | 0.00 | 2.81 | 2.81 | 100.00 | n/a |
| REF-Prev (state at the most recent delivery before the current slot) [uses actuator states of the evaluation period] | 0.00 | 4.62 | 4.62 | 100.00 | n/a |
| token copy, no gate | 0.00 | 2.82 | 2.82 | 100.00 | 100.00 |
| token copy, hold-all (no command on any held reading) | 100.00 | 0.01 | 2.82 | 42.34 | 0.00 |
| token copy + Markov gate, c = 0.05 | 98.87 | 0.11 | 2.82 | 42.99 | 3.76 |
| token copy + Markov gate, c = 0.10 | 10.44 | 2.23 | 2.82 | 93.98 | 79.11 |
| token copy + Markov gate, matched 10% of held | 10.00 | 2.25 | 2.82 | 94.23 | 80.01 |
| token copy + Markov gate, matched 20% of held | 20.00 | 1.82 | 2.82 | 88.47 | 64.68 |
| token copy + Markov gate, matched 35% of held | 35.00 | 1.36 | 2.82 | 79.82 | 48.04 |
| token copy + age gate, matched 10% of held | 10.00 | 2.26 | 2.82 | 94.23 | 80.22 |
| token copy + age gate, matched 20% of held | 20.00 | 1.86 | 2.82 | 88.47 | 66.14 |
| token copy + age gate, matched 35% of held | 35.00 | 1.37 | 2.82 | 79.82 | 48.42 |
| token copy + belief gate, c = 0.05 [needs the reading (not available in mode T); for comparison] | 24.48 | 0.11 | 2.82 | 85.88 | 3.52 |
| token copy + belief gate, matched 10% of held [needs the reading (not available in mode T); for comparison] | 10.00 | 0.86 | 2.82 | 94.23 | 30.28 |
| token copy + belief gate, matched 20% of held [needs the reading (not available in mode T); for comparison] | 20.00 | 0.22 | 2.82 | 88.47 | 7.75 |
| token copy + belief gate, matched 35% of held [needs the reading (not available in mode T); for comparison] | 35.00 | 0.07 | 2.82 | 79.82 | 2.35 |

### Calibration check (knowledge-base pairs only)

- self-labelled pairs with gap <= 3: 13481; mean g 0.1037, outcome rate 0.0989, difference +0.0048 (limit 0.03): PASS - no refit; the frozen work order stands.

### Balance of the samples (no redraw)

- n2400 stratum V: n 800 of 8320; mean age 2.341 (pool 2.473); mean position 7673 (pool 7673)
- n2400 stratum F: n 1174 of 6422; mean age 0.000 (pool 0.000); mean position 7549 (pool 7554)
- n1500 stratum V: n 500 of 8320; mean age 2.320 (pool 2.473); mean position 7790 (pool 7673)
- n1500 stratum F: n 574 of 6422; mean age 0.000 (pool 0.000); mean position 7619 (pool 7554)
