# Further detector analyses over loss sequences

These scripts reproduce detector results of Section VII-B and of `results/additional_results.md` (S2) that are not
produced by `runner/realisations.py`: the comparison of the published realisation with 200 fresh realisations of the loss
process, the margin alone and the age scaled by the local variance over 100 fresh realisations, and the two
extra E7 figures (30 fresh realisations; untransformed features). They run on the CPU only; no language model
is involved.

## Run

From this folder, with the Python environment of `runner/` (`runner/requirements.txt`: numpy 2.5.3,
pandas 3.0.5, scipy 1.18.1, scikit-learn 1.9.1) and the D1 series in `data/d1_series/`:

    python reproduce.py

This computes 402 realisations (published + 200 fresh, two regimes; about 10 s each, four processes by
default, about 17 minutes on four cores), caches them in `results/realisation_table.json`, prints every figure
next to the reported value ("printed": paper or `results/additional_results.md`) and writes `results/reproduced.md` and `results/reproduced.json`.
The exit code is 0 when every figure equals the printed value. Options: `--out DIR` (output folder),
`--processes N`. A second run reuses the cache.

The data loading, the channel generator, the estimator, the AUC and the matched-rate miss are imported from
`runner/` unchanged (`datasets`, `realisations.simulate_delivery`, `prepare.build`, `estimator`,
`score.auc_ties`, `score.curve_miss_at`); nothing in `runner/` is modified or written.

## Files

| File | Content |
|---|---|
| `common.py` | seeds, the two detectors not in the package (age scaled by the local variance; E7 with untransformed features), and the per-realisation evaluation |
| `realisation_table.py` | computes and caches the per-realisation figures (`python realisation_table.py` alone builds the cache) |
| `reproduce.py` | derives every reported figure from the cache and compares it with the reported value |

## Definitions

- **Realisations.** Published: seed 42, which reproduces the delivery pattern of the data file (checked at start).
  Fresh, first set: seeds 20261118 to 20261217 (the 100 realisations of `runner/realisations.py`).
  Fresh, second set: seeds 7110001 to 7110100. "200 fresh realizations" = both sets; "100" = the first set;
  the 30 realisations of E7 = seeds 7110001 to 7110030. For every realisation the whole estimator is rebuilt.
- **Held readings**: pool slots with age k > 0; decision-stale = stratum S.
- **AUC**: Mann-Whitney AUC on held readings, target decision-stale, ties one half.
- **Miss at 20 %**: share of decision-stale readings not flagged when the top 20 % of held readings by the score
  are flagged, ties split by linear interpolation.
- **Belief beats X**: strictly higher AUC, or strictly lower miss at 20 %, in the same realisation.
- **Gap**: miss at 20 % of the age gate minus that of the belief.
- **Percentile**: share of fresh realisations with a strictly smaller value than the published realisation.
- **Margin alone**: the belief with the age fixed to one slot (`estimator.margin_only`).
- **Age scaled by the local variance**: k times the sum over signals of s2_j / sigma_g,j^2, where s2_j is the
  local variance in force (selected half-life and floor) and sigma_g,j^2 the global variance; signals with zero
  global variance are skipped (none in D1).
- **E7**: `estimator.e7_scores` (13 features after log(1 + x), standardised on the pairs, logistic regression,
  C = 1). **E7 untransformed**: the same without the log(1 + x) transform.
- Rounding: once, half up, from full precision.

## Expected output

Before the table, `reproduce.py` prints that the selected constants are (h, f) = (6, 0) in every realisation of both
regimes. Then (`results/reproduced.md`; "printed" is the reported value, "none" is shown as 0, "every one of 200"
as 200 of 200):

| where | figure | printed | reproduced | match |
|---|---|---|---|---|
| VII-B | chronic: published belief AUC | 0.936 | 0.936 | yes |
| VII-B | chronic: fresh realisations with a lower belief AUC than the published one | 200 of 200 | 200 of 200 | yes |
| VII-B | chronic: median belief AUC over the 200 | 0.915 | 0.915 | yes |
| VII-B | burst: belief lower miss at 20% than the age gate | 137 of 200 | 137 of 200 | yes |
| VII-B | burst: median gap (age gate minus belief, miss at 20%, points) | 5.6 | 5.6 | yes |
| Loss realizations | burst: percentile among 200, decision-stale share | 32.5 | 32.5 | yes |
| Loss realizations | burst: percentile among 200, episodes with decision-stale readings | 20 | 20 | yes |
| Loss realizations | burst: percentile among 200, AUC belief | 75 | 75 | yes |
| Loss realizations | burst: percentile among 200, AUC age gate | 13 | 13 | yes |
| Loss realizations | burst: percentile among 200, miss at 20% belief | 15.5 | 15.5 | yes |
| Loss realizations | burst: percentile among 200, miss at 20% age gate | 82 | 82 | yes |
| Loss realizations | burst: percentile among 200, flag rate of the belief at c = 0.05 | 29.5 | 29.5 | yes |
| Loss realizations | burst: percentile among 200, miss of the belief at c = 0.05 | 84.5 | 84.5 | yes |
| Loss realizations | burst: percentile among 200, belief minus age gate, miss at 20% | 10 | 10 | yes |
| Loss realizations | chronic: percentile among 200, decision-stale share | 96.5 | 96.5 | yes |
| Loss realizations | chronic: percentile among 200, episodes with decision-stale readings | 83 | 83 | yes |
| Loss realizations | chronic: percentile among 200, AUC belief | 100 | 100 | yes |
| Loss realizations | chronic: percentile among 200, AUC age gate | 81.5 | 81.5 | yes |
| Loss realizations | chronic: percentile among 200, miss at 20% belief | 4 | 4 | yes |
| Loss realizations | chronic: percentile among 200, miss at 20% age gate | 22.5 | 22.5 | yes |
| Loss realizations | chronic: percentile among 200, flag rate of the belief at c = 0.05 | 46.5 | 46.5 | yes |
| Loss realizations | chronic: percentile among 200, miss of the belief at c = 0.05 | 0.5 | 0.5 | yes |
| Loss realizations | chronic: percentile among 200, belief minus age gate, miss at 20% | 45 | 45 | yes |
| Table (detectors) | burst, margin alone: AUC, published | 0.800 | 0.800 | yes |
| Table (detectors) | burst, margin alone: AUC, median (range) over 100 | 0.676 (0.454--0.849) | 0.676 (0.454--0.849) | yes |
| Table (detectors) | burst, margin alone: miss at 20%, published | 52.6 | 52.6 | yes |
| Table (detectors) | burst, margin alone: miss at 20%, median (range) over 100 | 58.4 (37.4--88.3) | 58.4 (37.4--88.3) | yes |
| Table (detectors) | burst, age x local variance: AUC, published | 0.834 | 0.834 | yes |
| Table (detectors) | burst, age x local variance: AUC, median (range) over 100 | 0.789 (0.612--0.901) | 0.789 (0.612--0.901) | yes |
| Table (detectors) | burst, age x local variance: miss at 20%, published | 31.8 | 31.8 | yes |
| Table (detectors) | burst, age x local variance: miss at 20%, median (range) over 100 | 52.1 (30.7--80.2) | 52.1 (30.7--80.2) | yes |
| Table (detectors) | chronic, margin alone: AUC, published | 0.924 | 0.924 | yes |
| Table (detectors) | chronic, margin alone: AUC, median (range) over 100 | 0.900 (0.863--0.928) | 0.900 (0.863--0.928) | yes |
| Table (detectors) | chronic, margin alone: miss at 20%, published | 12.9 | 12.9 | yes |
| Table (detectors) | chronic, margin alone: miss at 20%, median (range) over 100 | 14.3 (8.3--21.3) | 14.3 (8.3--21.3) | yes |
| Table (detectors) | chronic, age x local variance: AUC, published | 0.832 | 0.832 | yes |
| Table (detectors) | chronic, age x local variance: AUC, median (range) over 100 | 0.822 (0.776--0.857) | 0.822 (0.776--0.857) | yes |
| Table (detectors) | chronic, age x local variance: miss at 20%, published | 33.1 | 33.1 | yes |
| Table (detectors) | chronic, age x local variance: miss at 20%, median (range) over 100 | 33.4 (26.0--40.9) | 33.4 (26.0--40.9) | yes |
| VII-B | chronic: margin alone AUC, published | 0.924 | 0.924 | yes |
| VII-B | chronic: margin alone AUC, median over 100 | 0.900 | 0.900 | yes |
| VII-B | chronic: age x local variance AUC, published | 0.832 | 0.832 | yes |
| VII-B | burst: margin alone AUC, median over 100 | 0.676 | 0.676 | yes |
| VII-B | burst: belief higher AUC than age x local variance | 60 of 100 | 60 of 100 | yes |
| Loss realizations | burst: belief higher AUC than margin alone, of 100 | 100 | 100 | yes |
| Loss realizations | burst: belief lower miss at 20% than margin alone, of 100 | 82 | 82 | yes |
| Loss realizations | chronic: belief higher AUC than margin alone, of 100 | 100 | 100 | yes |
| Loss realizations | chronic: belief lower miss at 20% than margin alone, of 100 | 97 | 97 | yes |
| Loss realizations | burst: belief higher AUC than age x local variance, of 100 | 60 | 60 | yes |
| Loss realizations | burst: belief lower miss at 20% than age x local variance, of 100 | 51 | 51 | yes |
| Loss realizations | chronic: belief higher AUC than age x local variance, of 100 | 100 | 100 | yes |
| Loss realizations | chronic: belief lower miss at 20% than age x local variance, of 100 | 100 | 100 | yes |
| VII-B | burst: E7 higher AUC than the belief, of 30 (printed '14') | 14 | 14 | yes |
| VII-B | chronic: E7 higher AUC than the belief, of 30 (printed 'none') | 0 | 0 | yes |
| VII-B | burst: E7 AUC, published (log(1+x) features) | 0.8605 | 0.8605 | yes |
| VII-B | burst: E7 AUC with untransformed features, published | 0.793 | 0.793 | yes |
| VII-B | burst: belief AUC, published | 0.832 | 0.832 | yes |
| VII-B | chronic: E7 AUC, published (log(1+x) features) | 0.9237 | 0.9237 | yes |
| VII-B | chronic: E7 AUC with untransformed features, published | 0.873 | 0.873 | yes |
| VII-B | chronic: belief AUC, published | 0.936 | 0.936 | yes |

60 of 60 figures equal to the printed value.
