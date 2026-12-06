# Results

| Path | Content |
|---|---|
| `cpu_reference/` | stored CPU outputs used in the paper: `detector_score.json`, `.md` (detector tables of the two simulated regimes, written by `runner/score.py --detector`; `reproduce.sh quick` compares its own output with the JSON value by value), `realisations.json`, `.md` (100 new loss sequences per regime, `runner/realisations.py`; input of Fig. 2), `sample_references.csv`, `.txt` and `refprev_pool.txt` (reference controllers on the evaluation samples) |
| `additional_results.md` | additional per-model, per-channel and per-condition results that accompany the paper |
| `cpu/` | outputs of `reproduce.sh quick` and `cpu-full` (not tracked) |

The outputs of the language-model runs are written by the runner into its results folder (`runner/results/`, with
`score/score.md` and `score.json`), those of the further checkpoints into `results_followup/` and those of the
answer-key test into `keyorder/out/` (see the README of each folder).

## Codes used in the outputs

| Code | Term in the paper |
|---|---|
| HAR; HAR-hold | wrong-command rate (WCR); state error E_st |
| H_F, H_V, H_S | rates on fresh, still-valid (V) and decision-stale (S) readings |
| AV; AVa | availability (share of slots with at least one command); share of actuator decisions with a command |
| C0, C1, C3, C4 | no-case prompt; plain prompt; flag prompt; randomized-flag prompt |
| C2, C2r, C3R, C5, C6, C1np | further prompt variants of the runner that are not reported in the paper |
| gate; ECC-a; ECC-r | staleness gate (c = 0.05); evidence check per actuator; evidence check per reading |
| gate + ECC-a | SIGHT (staleness gate and evidence check) |
| E2; E7 | volatility horizon; logistic baseline |
| belief; age gate; random | staleness belief; age gate; flagging at random |
| P1r; P4; P5; P3 | flag-line test; obedience test; 8B model against the small models; detector tests on the recorded trace |
| greenhouse; agc | D1; D2-P |
| burst, chronic, trace (T3) | burst regime; chronic regime; recorded trace (one LoED link) |
| n2400, x2400, n1500 | first evaluation sample; evaluation sample extended along the same orderings; sample of n = 1,500 |
| published realisation; fresh realisations | main loss sequence (seed 42); new loss sequences |
| M(l), O(l, s), P | memoryless channel with loss l; outage channel with loss l and mean bad-state sojourn s slots; partial-loss channels |
| B-rep k, B-chg k, B-conf k, B-sod3 | k copies per slot; k copies when the node's decision changes; confirmed uplink with up to k retransmissions; send-on-delta |
| G-0 ... G-8, G-X, F-..., A-burst, A-chronic | run and unit names of the runner and of the follow-up runs; the two study regimes in the channel study |
