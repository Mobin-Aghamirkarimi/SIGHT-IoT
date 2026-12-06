# Detector on further real links (CPU only)

The staleness detectors of the study (belief, age gate, volatility horizon E2, logistic baseline E7, random gate) are scored on the D1 greenhouse series
replayed under the delivery pattern of every LoRaWAN link of the LoED dataset that meets a fixed rule. No language
model is called.

| File | What |
|---|---|
| `links.py` | LoED archive (SHA-256 checked) -> uplink frames -> frame-counter segments -> the links of the rule; writes one delivery file per link, `links.json` and `inputs_manifest.json` |
| `cell.py` | the D1 cell under one link (true series cut to the link length, knowledge base `[0, 22752)`, pool `[22752, n_L)`), and the calibration check with its single weighted refit |
| `tables.py` | the detector table of one link: the CPU tables of the study package (`../runner/score.py`) on that cell, plus channel statistics, strata and qualification |
| `family.py` | sign tests over the qualifying links (Holm over three comparators), sensitivity with one link per device, fixed sentences |
|| `run_reallinks.py` | commands `links`, `verify`, `validate`, `tables` ||
| `run.sh` | one-command runner |
| `links.json`, `inputs_manifest.json` | the link list (no detector output) and the SHA-256 of every input |
| `tests/` | tests on synthetic delivery vectors and on the two published simulated D1 cells |

Link rule: CRC-valid uplink data frames; link = (gateway, device address); repeated counters dropped; a counter step of
`s` counts `s - 1` lost frames; a segment is cut where the step exceeds 1,000, where the gateway received nothing for
more than 15 minutes, or where the time per frame departs from the median period by more than a factor 3; every
segment with a median period of 300 s +- 1 s and at least 37,500 frame-counter slots is a link, except the link of the
D1 cell under the real trace (gateway `0000024b0b031c97`, device `14000006`), which is scored on its own. Links longer
than 37,920 slots are cut to their first 37,920 slots; no link is extended.

```
bash run.sh              # download and check the archive, build the links, run the tests and the validation
bash run.sh tables       # compute the tables of all links; writes reallinks_detector.json / .txt and prints their SHA-256
```

The detector code is that of the study package in `../runner`, imported and not modified. `run.sh validate` runs the
per-link code on the delivery patterns of the two simulated D1 regimes and compares every value with their published
tables (`../results/cpu_reference/detector_score.json`).

Data: L. Bhatia, M. Breza, R. Marfievici, J. A. McCann, "LoED: The LoRaWAN at the Edge Dataset", Proc. DATA '20, 2020;
Zenodo, doi:10.5281/zenodo.4121430, licence CC BY 4.0. Requirements: `../requirements.txt`.
