# Channel dependence of the staleness detectors (CPU only)

This folder characterizes how the detector and controller results of the study depend on the loss channel. No
language model is called. The estimator, detectors and controllers are those of the study package (`../runner`) and
the real-link package (`../real_links`), imported unchanged; every file of `../runner`, `../real_links` and `../followup`
is checked against `frozen.sha256`, and the D1 data files against `inputs.sha256`, before anything is computed.

What is computed:

| Part | What |
|---|---|
| Channel sweep | 72 Gilbert-Elliott channels (57 with near-total loss in the bad state, 6 with 60 % bad-state loss, 9 memoryless) and the two simulated regimes of the study, 30 loss sequences each (seeds 20261119000 + r). Each realization rebuilds the estimator and knowledge base from its own delivered rows and records strata, detector AUC and miss (belief, age, E2, E7), native points, costs at c = 0.03 / 0.05 / 0.10, availability and the 5-NN vote and tree controllers. |
| Transmitter-side baselines | repetition (NbTrans 2, 3), repetition on a decision change, confirmed uplink (2 and 7 retransmissions), send-on-delta and one token frame per slot, on the two simulated regimes (seed 42 and seeds 20261118-20261147) and seven sweep cells; delivery, decision-stale share, controller outcomes with and without the belief gate, airtime per day and duty-cycle feasibility per SF. |
| Deployment sensitivity | actuators at the controller site (each actuator keeps its last command) against actuators behind a LoRaWAN Class A device at the node. |
| Real links | the 22 LoED links regenerated from the archive (SHA-256 checked): loss and outage statistics, Bernoulli, Gilbert and Gilbert-Elliott (EM) fits, the nearest sweep cell, and the receptions of the same devices at the other LoED gateways (counts only). |
|| Summaries | per-cell medians, quartiles and ranges, paired differences, the criteria of Section VII-C (useful, selective, ranking) and the fixed sentences (`out/readings.md`); maps and tables of the sweep (`out/figures/`, read by `../figures/`). ||
| Shifted real-link patterns | the detectors and controllers under 25 cyclic shifts of every real link; run separately, see below. |

## Run

```
pip install -r requirements.txt
bash run.sh                 # checks, tests, then: pilot timing and cut rule, real links, sweep, baselines,
                            # summaries, figures, output manifest (out/manifest.json)
bash run.sh test            # tests only
```

`python run_netstudy.py <step>` runs one step (`archive`, `pilot`, `links`, `sweep`, `baselines`, `summarize`,
`figures`, `manifest`, or `all`); `--workers` sets the number of processes (default 4; every process
single-threaded). Results do not depend on the number of workers.

LoED archive (Zenodo 4121430, 398 MB, not distributed with this code): `--archive <zip>` or `NETSTUDY_ARCHIVE=<zip>`
uses an existing copy; otherwise it is downloaded once to `work/archive/`. Its SHA-256 (`8960cc3a...4452cf3f3`) is
checked before every use.

```
NETSTUDY_ARCHIVE=/path/to/LoED_LoRaWAN_at_edge_dataset.zip bash run.sh
```

Cache: results are cached per realization in `work/cache/<fingerprint>/`, so an interrupted run resumes where it
stopped. The fingerprint is the SHA-256 of the program files of this folder, `frozen.sha256`, `inputs.sha256`, the
fixed parameters and the library versions; every cache record also stores the SHA-256 of its task arguments. A
record with another fingerprint or other arguments is never used (results of an earlier version stay in their own
folder). A build that the study package cannot complete is recorded with its message only if a second computation
gives the same record, and it is computed again on every resume; a task that raises twice stops the run with its
message. `work/` is machine-specific and ignored by version control.

The pilot step times eleven fixed builds on a seed used nowhere else and, if the projected compute exceeds 16
core-hours, removes parts in a fixed order; the decision is written to `out/pilot.json` with the fingerprint and used
by every later step. A `pilot.json` with another fingerprint is not used: the builds are timed again and the previous
projection is kept in the file under `superseded`.

Study package: `SIGHT_RUNNER` may point to another copy of `../runner`; its files are checked against
`frozen.sha256` there, and a copy that differs is refused unless `NETSTUDY_ALLOW_UNPINNED_RUNNER=1`, in which case
the fingerprint, `out/pilot.json` and `out/manifest.json` mark the results as computed with a study package that is
not pinned. `frozen.sha256` also pins the prepared files in `../runner/work` and `../followup/work` (work orders and
reference files of those packages).

Readings: the fixed sentences are printed as worded; after each sentence whose wording presumes a sign or a size of a
measured quantity, a line `Consistency: ...` states the presumption, the measured value and whether it holds.

The shifted real-link patterns need the per-link detector tables (`../real_links/run.sh tables`) and the D1 table
under the recorded trace (`../runner/score.py --detector --with-trace`):

```
bash run.sh links-shift --links-tables <reallinks_detector.json> --trace-score <score.json>
```

## Outputs (`out/`)

`pilot.json`; `sweep_realizations.csv`, `anchors.csv` (one row per realization); `sweep_cells.csv` (criteria and key
medians per cell), `sweep_stats.csv` (statistics of every outcome); `baselines_realizations.csv`,
`baselines_summary.csv`, `classA.csv`, `airtime.csv`; `links_channel.csv`, `links_gefit.csv`,
`links_union_counts.csv`; `readings.md`; `figures/` (maps as PDF with their data as CSV); `manifest.json` (SHA-256 of
every output, the fingerprint and the pilot decision). The shifted patterns write `out_links/` (`links_shift.csv`,
`links_shift_summary.csv`, `links_shift_across.csv` with the median over the 21 links of the per-link median
difference, `readings_links.md`, `manifest.json`).

| File | Content |
|---|---|
| `paths.py` | locations, seeds, the channel grid, file checks, the cached task runner |
| `channel.py` | slot states of the simulator, copies, acknowledgements and the baselines |
| `evaluate.py` | every outcome of one delivery mask |
| `airtime.py` | time on air, airtime per day, duty-cycle feasibility |
| `sweep.py`, `baselines.py` | the sweep and the baselines (with the deployment sensitivity) |
| `gefit.py`, `links_channel.py`, `links_union_counts.py` | channel fits and real-link statistics |
| `links_shift.py` | shifted real-link patterns |
| `pilot.py`, `summarize.py`, `figures.py`, `run_netstudy.py`, `run.sh` | timing and cut rule, summaries and readings, maps, driver |

Data: D1 greenhouse series (`../data/d1_series/`); L. Bhatia, M. Breza, R. Marfievici, J. A. McCann, "LoED:
The LoRaWAN at the Edge Dataset", Proc. DATA '20, 2020; Zenodo, doi:10.5281/zenodo.4121430, licence CC BY 4.0.
