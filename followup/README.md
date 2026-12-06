# New loss sequences and further checkpoints (Section VII-D, Table VI, Appendix D)

Runs that extend the main study: the four small models on new loss sequences of the simulated channel (F-R01 ...
F-R20; the paper reports the 18 that were run in each regime), larger members of model families of the main study
(F-S1 with F-RPs: Qwen 2.5 7B, 14B and 32B, Gemma 2 9B and 27B) and newer releases (F-N1 with F-RPn: Qwen3 4B,
Gemma 3 4B, Granite 4.1 3B, Ministral 3 3B). The fixed run table also holds units whose results the paper does not
report (F-A01 ... F-A10, F-E1a, F-E1b, F-S2). The run order is fixed; the later units start only if they fit before
the hard stop. Every request goes through the frozen package in `../runner` (on the server: the parent folder), whose
files are not changed: same prompts, request options, answer schema, checks of every stored answer and resume. The
answers go to `results_followup/` next to the results folder of the main runs; `score_followup.py` writes
`results_followup/score/score_followup.md` and `.json` (Table VI, Appendix D).

| File | What |
|---|---|
| `cells_followup.py` | the run table (seeds, model tags, groups, blocks, run order, smoke-test rule, disk tiers, planning speeds, hard stop) and the hooks into the frozen package |
| `prepare_followup.py` | builds the 40 work orders of the fresh realisations into `work/` (CPU, already done) |
| `run_followup.py` | disk tier, pull, lock, smoke test and selection, the runs in their fixed order, status, close, pack |
| `score_followup.py` | tables and secondary tests of the follow-up |
| `install_followup.sh`, `followup.sh` | installation on the server and the launcher (tmux) |
| `tests/` | tests with the deterministic mock model (no GPU) |

On the server, after the main study has ended, been scored and packed (the installer and the launcher refuse before
that and list what is missing; `python run_followup.py main-state` shows the same):

```
bash followup/install_followup.sh                  # checks, copies into ~/sight_run/followup, disk tier, pulls, locks
cd ~/sight_run/followup && ./followup.sh run       # then: ./followup.sh status | watch | stop | pack
```

Without a GPU: `python run_followup.py run --backend mock --out /tmp/f --main-out /tmp/m` runs the whole order with
the mock model (its output is labelled MOCK and is not data); `python -m pytest tests -q` runs the tests.
