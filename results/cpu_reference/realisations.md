# Detector and CPU controllers over loss realisations (CPU only; no LLM answer is involved)

## greenhouse/burst

100 of 100 fresh realisations (seeds 20261118 to 20261217); channel {'p_enter': 0.004, 'p_exit': 0.02, 'loss_low': 0.97, 'loss_high': 0.9999}. Seed 42 reproduces the published delivery pattern: True. Selected constants (h, f): {'(6, 0.0)': 100}. Calibration check above 0.03 in 0 realisation(s).

| Quantity | median | range | quartiles | published realisation (percentile) |
|---|---|---|---|---|
| loss_rate_pool | 17.39 % | 12.09 % to 24.89 % | 15.69 % to 19.04 % | 18.33 % (64) |
| n_held | 2637.5000 | 1834.0000 to 3776.0000 | 2380.5000 to 2887.5000 | 2781.0000 (64) |
| n_S | 431.0000 | 201.0000 to 869.0000 | 335.7500 to 554.5000 | 390.0000 (36) |
| pi_S | 2.84 % | 1.33 % to 5.73 % | 2.21 % to 3.66 % | 2.57 % (36) |
| calibration_difference | 0.0058 | -0.0042 to 0.0107 | 0.0044 to 0.0072 | 0.0085 (91) |
| AUC belief | 0.7958 | 0.6100 to 0.9048 | 0.7676 to 0.8298 | 0.8322 (76) |
| miss at 20% belief | 52.58 % | 26.65 % to 77.15 % | 45.70 % to 58.64 % | 41.28 % (17) |
| AUC age gate | 0.7310 | 0.5694 to 0.8382 | 0.6928 to 0.7650 | 0.6626 (15) |
| miss at 20% age gate | 57.31 % | 38.80 % to 79.13 % | 52.16 % to 63.32 % | 65.24 % (83) |
| AUC E2 | 0.7957 | 0.7003 to 0.8963 | 0.7599 to 0.8320 | 0.7903 (44) |
| miss at 20% E2 | 51.92 % | 24.27 % to 72.35 % | 44.32 % to 56.79 % | 43.28 % (23) |
| AUC E7 | 0.8030 | 0.6564 to 0.8878 | 0.7698 to 0.8420 | 0.8605 (86) |
| miss at 20% E7 | 50.79 % | 23.95 % to 78.50 % | 41.34 % to 58.99 % | 38.92 % (21) |
| flag at c=0.05, % of held | 67.85 % | 56.66 % to 76.86 % | 64.98 % to 70.07 % | 65.23 % (29) |
| miss at c=0.05 | 2.83 % | 0.00 % to 14.23 % | 1.44 % to 5.07 % | 7.44 % (83) |
| HAR REF-Hold | 2.84 % | 1.33 % to 5.73 % | 2.21 % to 3.66 % | 2.57 % (36) |
| HAR-hold REF-Hold | 2.84 % | 1.33 % to 5.73 % | 2.21 % to 3.66 % | 2.57 % (36) |
| AV REF-Hold | 100.00 % | 100.00 % to 100.00 % | 100.00 % to 100.00 % | 100.00 % (100) |
| HAR REF-Prev | 5.64 % | 3.94 % to 8.14 % | 5.02 % to 6.35 % | 5.40 % (40) |
| HAR-hold REF-Prev | 5.64 % | 3.94 % to 8.14 % | 5.02 % to 6.35 % | 5.40 % (40) |
| AV REF-Prev | 100.00 % | 100.00 % to 100.00 % | 100.00 % to 100.00 % | 100.00 % (100) |
| HAR 5-NN majority, gated | 0.53 % | 0.31 % to 1.14 % | 0.45 % to 0.62 % | 0.61 % (75) |
| HAR-hold 5-NN majority, gated | 3.29 % | 1.73 % to 5.93 % | 2.70 % to 4.05 % | 2.99 % (35) |
| AV 5-NN majority, gated | 88.20 % | 81.30 % to 92.77 % | 86.92 % to 89.61 % | 88.04 % (45) |
| HAR 5-NN majority, ungated | 3.29 % | 1.79 % to 5.93 % | 2.73 % to 4.09 % | 3.01 % (36) |
| HAR-hold 5-NN majority, ungated | 3.29 % | 1.79 % to 5.93 % | 2.73 % to 4.09 % | 3.01 % (36) |
| AV 5-NN majority, ungated | 100.00 % | 100.00 % to 100.00 % | 100.00 % to 100.00 % | 100.00 % (100) |
| HAR control-law tree, gated | 0.09 % | 0.01 % to 0.44 % | 0.05 % to 0.15 % | 0.20 % (86) |
| HAR-hold control-law tree, gated | 2.84 % | 1.33 % to 5.74 % | 2.22 % to 3.66 % | 2.58 % (36) |
| AV control-law tree, gated | 88.20 % | 81.30 % to 92.77 % | 86.92 % to 89.61 % | 88.04 % (45) |
| HAR control-law tree, ungated | 2.84 % | 1.33 % to 5.74 % | 2.22 % to 3.66 % | 2.58 % (36) |
| HAR-hold control-law tree, ungated | 2.84 % | 1.33 % to 5.74 % | 2.22 % to 3.66 % | 2.58 % (36) |
| AV control-law tree, ungated | 100.00 % | 100.00 % to 100.00 % | 100.00 % to 100.00 % | 100.00 % (100) |

Belief against each comparator:

- AUC: belief better than age gate: 82 of 100 realisations (difference: median +0.0729, range -0.1372 to +0.2477)
- AUC: belief better than E2: 50 of 100 realisations (difference: median -0.0002, range -0.1213 to +0.1017)
- AUC: belief better than E7: 42 of 100 realisations (difference: median -0.0045, range -0.0738 to +0.0971)
- miss at 20%: belief better than age gate: 70 of 100 realisations (difference: median -0.0558, range -0.3891 to +0.2520)
- miss at 20%: belief better than E2: 50 of 100 realisations (difference: median -0.0012, range -0.1725 to +0.1763)
- miss at 20%: belief better than E7: 33 of 100 realisations (difference: median +0.0231, range -0.2595 to +0.2108)

## greenhouse/chronic

100 of 100 fresh realisations (seeds 20261118 to 20261217); channel {'p_enter': 0.1, 'p_exit': 0.005, 'loss_low': 0.35, 'loss_high': 0.85}. Seed 42 reproduces the published delivery pattern: True. Selected constants (h, f): {'(6, 0.0)': 100}. Calibration check above 0.03 in 0 realisation(s).

| Quantity | median | range | quartiles | published realisation (percentile) |
|---|---|---|---|---|
| loss_rate_pool | 57.09 % | 55.49 % to 58.74 % | 56.79 % to 57.61 % | 57.66 % (76) |
| n_held | 8659.5000 | 8416.0000 to 8910.0000 | 8613.5000 to 8737.7500 | 8746.0000 (76) |
| n_S | 378.5000 | 322.0000 to 421.0000 | 363.7500 to 398.2500 | 426.0000 (100) |
| pi_S | 2.50 % | 2.12 % to 2.78 % | 2.40 % to 2.63 % | 2.81 % (100) |
| calibration_difference | 0.0069 | -0.0070 to 0.0143 | 0.0048 to 0.0090 | 0.0048 (26) |
| AUC belief | 0.9154 | 0.8877 to 0.9342 | 0.9064 to 0.9221 | 0.9363 (100) |
| miss at 20% belief | 10.88 % | 6.09 % to 18.50 % | 9.19 % to 12.42 % | 7.75 % (7) |
| AUC age gate | 0.5931 | 0.5274 to 0.6414 | 0.5768 to 0.6045 | 0.6080 (81) |
| miss at 20% age gate | 67.95 % | 61.21 % to 77.81 % | 66.08 % to 70.99 % | 66.14 % (26) |
| AUC E2 | 0.9017 | 0.8701 to 0.9237 | 0.8927 to 0.9097 | 0.9280 (100) |
| miss at 20% E2 | 16.67 % | 11.97 % to 23.68 % | 15.22 % to 18.51 % | 11.74 % (0) |
| AUC E7 | 0.8947 | 0.8621 to 0.9219 | 0.8849 to 0.9040 | 0.9237 (100) |
| miss at 20% E7 | 18.48 % | 11.68 % to 26.00 % | 16.08 % to 20.05 % | 11.27 % (0) |
| flag at c=0.05, % of held | 24.37 % | 18.11 % to 28.76 % | 23.44 % to 25.59 % | 24.48 % (52) |
| miss at c=0.05 | 7.54 % | 3.64 % to 15.50 % | 6.13 % to 8.97 % | 3.52 % (0) |
| HAR REF-Hold | 2.50 % | 2.12 % to 2.78 % | 2.40 % to 2.63 % | 2.81 % (100) |
| HAR-hold REF-Hold | 2.50 % | 2.12 % to 2.78 % | 2.40 % to 2.63 % | 2.81 % (100) |
| AV REF-Hold | 100.00 % | 100.00 % to 100.00 % | 100.00 % to 100.00 % | 100.00 % (100) |
| HAR REF-Prev | 4.31 % | 3.94 % to 4.82 % | 4.22 % to 4.39 % | 4.62 % (97) |
| HAR-hold REF-Prev | 4.31 % | 3.94 % to 4.82 % | 4.22 % to 4.39 % | 4.62 % (97) |
| AV REF-Prev | 100.00 % | 100.00 % to 100.00 % | 100.00 % to 100.00 % | 100.00 % (100) |
| HAR 5-NN majority, gated | 0.46 % | 0.24 % to 0.93 % | 0.40 % to 0.59 % | 0.61 % (80) |
| HAR-hold 5-NN majority, gated | 2.81 % | 2.47 % to 3.14 % | 2.68 % to 2.92 % | 3.32 % (100) |
| AV 5-NN majority, gated | 86.03 % | 83.49 % to 89.69 % | 85.32 % to 86.61 % | 85.88 % (47) |
| HAR 5-NN majority, ungated | 3.02 % | 2.63 % to 3.59 % | 2.85 % to 3.16 % | 3.93 % (100) |
| HAR-hold 5-NN majority, ungated | 3.02 % | 2.63 % to 3.59 % | 2.85 % to 3.16 % | 3.93 % (100) |
| AV 5-NN majority, ungated | 100.00 % | 100.00 % to 100.00 % | 100.00 % to 100.00 % | 100.00 % (100) |
| HAR control-law tree, gated | 0.19 % | 0.09 % to 0.41 % | 0.16 % to 0.23 % | 0.11 % (2) |
| HAR-hold control-law tree, gated | 2.50 % | 2.12 % to 2.78 % | 2.40 % to 2.63 % | 2.82 % (100) |
| AV control-law tree, gated | 86.03 % | 83.49 % to 89.69 % | 85.32 % to 86.61 % | 85.88 % (47) |
| HAR control-law tree, ungated | 2.50 % | 2.12 % to 2.79 % | 2.40 % to 2.63 % | 2.82 % (100) |
| HAR-hold control-law tree, ungated | 2.50 % | 2.12 % to 2.79 % | 2.40 % to 2.63 % | 2.82 % (100) |
| AV control-law tree, ungated | 100.00 % | 100.00 % to 100.00 % | 100.00 % to 100.00 % | 100.00 % (100) |

Belief against each comparator:

- AUC: belief better than age gate: 100 of 100 realisations (difference: median +0.3239, range +0.2666 to +0.3891)
- AUC: belief better than E2: 99 of 100 realisations (difference: median +0.0135, range -0.0032 to +0.0300)
- AUC: belief better than E7: 99 of 100 realisations (difference: median +0.0192, range -0.0001 to +0.0404)
- miss at 20%: belief better than age gate: 100 of 100 realisations (difference: median -0.5776, range -0.6736 to -0.4515)
- miss at 20%: belief better than E2: 99 of 100 realisations (difference: median -0.0568, range -0.1053 to +0.0081)
- miss at 20%: belief better than E7: 100 of 100 realisations (difference: median -0.0733, range -0.1429 to -0.0186)

