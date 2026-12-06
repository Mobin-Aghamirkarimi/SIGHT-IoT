# Prompts of the second dataset D2-P (version `d2-v1`)

> **Pinned and frozen.** The SHA-256 of `prompts_d2.py`, of the snapshot files below and of the D2-P work order are
> pinned in `cells_extra.py` (`EXTRA_PINNED`). With a real model server, G-3a and G-3b are asked only while these
> hashes are marked frozen (`work/d2p_frozen.json`, written by `python prepare_extra.py --freeze-d2p`, and shipped with the package) and only after G-4 is complete. Without the mark
> `run_llm.py` refuses both runs (the mock backend can run them as a software test). Any later change of a text gets a
> new version label and new snapshots.

Source of truth: `prompts_d2.py`. It imports the shared lines (task, reading, cases, one case, flag lines, token line,
answer line) from `prompts.py`, so they are the same characters as on dataset D1. Snapshot files: `tests/snapshots_d2/`
(18 files: 3 rows (fresh, held and flagged, held and clear) x 6 conditions).

## Building blocks added for D2-P

| Block | Text | Used in |
|---|---|---|
| Role (dataset plug-in) | `You control the actuators of a greenhouse compartment.` | all |
| Actuators (dataset plug-in) | `Actuators: Vent (ventilation windows), Heat (heating pipe circuit), Lamp (supplementary lighting).` | all |
| Policy block (5 lines) | see below | C1, C3 (G-3a); also in the pinned C4, C5 |
| Clock line | `Current time at the gateway: {HH:MM}.` (time of the current slot, known to the gateway) | all |
| Case time | every retrieved case starts with `Time {HH:MM}, ` (time of day of that knowledge-base reading) | all |

Policy block:

```
Operating rule of this greenhouse (times are the current time at the gateway):
- Temperature set point Th: 21 C from 00:00 to 07:59, 24 C from 08:00 to 17:59, 17 C from 18:00 to 23:59.
- Vent ON if the air temperature is above Th + 1.5 C, or if the relative humidity is above 88 % and the outside temperature is above 5 C; but Vent OFF whenever the wind speed is 10 m/s or more. Otherwise Vent OFF.
- Heat ON if the air temperature is below Th, or if the relative humidity is above 90 % and the air temperature is below Th + 2 C. Otherwise Heat OFF.
- Lamp ON if the current time is before 18:00 and the global radiation is below 250 W/m2. Otherwise Lamp OFF.
```

It states the declared rule of `estimator_d2.rule` in words (Vent = (T > Th + 1.5 or (RH > 88 and Tout > 5)) and
wind < 10; Heat = T < Th or (RH > 90 and T < Th + 2); Lamp = hour < 18 and radiation < 250). The rule decides the true
actuator states of D2-P and the strata; "above" and "below" are strict, as in the rule.

A reading is printed as `Air temperature 23.1 C, Relative humidity 92.7 %, CO2 779 ppm, Global radiation 0 W/m2,
Outside temperature 6.5 C, Wind speed 4.5 m/s`; states as `Vent ON, Heat OFF, Lamp ON`. A retrieved case is printed
with the shared case line of D1, its reading preceded by its time of day:
`1. Time 14:05, Air temperature 27.2 C, ..., Wind speed 2 m/s -> Vent ON, Heat OFF, Lamp ON`.

Line order: role, actuators, task, policy block (G-3a only), blank line, clock, reading, token (C5), cases, flag,
blank line, answer. Compared with D1 the only new lines are the policy block and the clock line, and the case lines
carry the time of the case; there is no age text and no time of the held reading, which would reveal its age (C2 and
C2r are not asked on D2-P).

## Conditions

| Condition | Run | Policy block | Clock | Token | 5 cases | Flag shown | Source of the flag |
|---|---|---|---|---|---|---|---|
| C1 | G-3a | yes | yes | – | yes | – | – |
| C3 | G-3a | yes | yes | – | yes | yes | belief, g >= 0.05 (`flag_c005`, after the weighted refit of the calibration rule) |
| C4 | not asked | yes | yes | – | yes | yes | `permflag_n1500`: `flag_c005` permuted across the n1500 rows (one permutation; compliance only) |
| C5 | not asked | yes | yes | yes | yes | yes | belief, g >= 0.05 |
| C1np | G-3b | – | yes | – | yes | – | – |
| C3np | not asked | – | yes | – | yes | yes | belief, g >= 0.05 |

Single-line differences (tested): C3 = C1 + flag line; C5 = C3 + token line; C4 = C3 with the permuted flag;
C1np = C1 without the five policy lines; C3np = C3 without the five policy lines.

C4, C5 and C3np are pinned prompt texts that no run asks (reduced run table): G-3a asks C1 and C3 of the
four small models, G-3b asks C1np of the four small models; the 8B model is not run on D2-P.

Token on D2-P: the decision of the on-node tree at the last delivery (depth chosen by the depth rule of the second
dataset on the last 20% of the delivered knowledge-base rows; depth 4 was chosen). It is not the output of the rule.

## Choices fixed with this version

1. Case time. The rule depends on the hour, so a case recorded at another hour can show states that the rule at the
   current hour would not give. Every case therefore shows its time of day. The case time is a past fact of the
   delivered knowledge base (slots before 22,752, delivered over the link); retrieval itself is unchanged (the five
   nearest delivered readings, as on D1).
2. Policy header. "(times are the current time at the gateway)" ties the hours of the rule to the clock line;
   "the current time" in the Lamp line likewise.
3. The clock line is also kept in G-3b (without the policy text), so that G-3a and G-3b differ only in the policy
   block. Without the rule text the clock is still information a gateway has.
4. C5 on D2-P: the token is the on-node tree (depth 4), not the rule; C5 vs C3 on D2-P is in no family.
5. By construction, with the policy text the declared rule applied to the held reading is right on every F and V row
   and wrong on every S row (reference REF-Rule). C1 and C3 of G-3a therefore measure rule following plus the handling
   of staleness.
6. Claim guard of section F (in `score_extra.py`): the fixed system is the model with the policy text, C1, raw
   answers, one verdict per model; H_F is scored under the hold-state accounting, so abstaining cannot pass; a sentence
   about the small models in general needs all four to pass.

## Properties of the data that are disclosed, not changed

- The raw AGC file has float artefacts (for example an outside temperature of 5.00000001; 175 values of the outside
  temperature within 1e-6 of 5 C and 58 wind speeds near 10 m/s). Printed with six significant digits, 3 of the 2,400
  held readings of the work order (2 F, 1 S) and 27 of its 12,000 retrieved cases give another rule decision than the
  stored value. The data are used as downloaded; rounding them would change 54 labels and the S census.
- The AGC series has 8 time steps longer than 5 minutes (rows dropped for missing values; two of them in the pool, the
  longest 85 minutes). An age in minutes (5 k) would be wrong across them; no D2-P prompt shows an age.

## Snapshot files and SHA-256 (version `d2-v1`)

| File | SHA-256 |
|---|---|
| `prompts_d2.py` | `f29fae58a413c9454ef08047e79bd3e425990bd271a4593426ce7fb99863e4a8` |
| `tests/snapshots_d2/agc_clear_C1.txt` | `4d1dcbe9f9831864409eb29065da2b442915deff09c3ee8cb9f873e98dbbd873` |
| `tests/snapshots_d2/agc_clear_C1np.txt` | `bc0eaf298783fa37072bbbf048e0dcaa0548547b1f9871c4211174ca42e71b5e` |
| `tests/snapshots_d2/agc_clear_C3.txt` | `45f1897465e61904f3d78366b19fca793e9733745f3ccc64ab45a239f32827b6` |
| `tests/snapshots_d2/agc_clear_C3np.txt` | `5164743212d881219b9f63a32a9ee12fb972f5821384b9c4f8587218ee6abb1c` |
| `tests/snapshots_d2/agc_clear_C4.txt` | `e08b5b916b3ebe9bb1b9c43ee075e2d18793de6aa221b0febf500df752e436d1` |
| `tests/snapshots_d2/agc_clear_C5.txt` | `745dd356f51e97b146a2a5574facf89cab7aa2e3456c10e9035e97da2e1a8638` |
| `tests/snapshots_d2/agc_flagged_C1.txt` | `7067a2b8d9521d41d603be83b58308258bfbc2ec323815602909415012df2710` |
| `tests/snapshots_d2/agc_flagged_C1np.txt` | `14cd4e79624741e90641c8c5d17ff445febf99a1997e4405ea1f3d70a7add60d` |
| `tests/snapshots_d2/agc_flagged_C3.txt` | `f69f3f16ee2b87c9af1e08dd9ebc2dc4ebfe39f88afa592dca76f4313f692dab` |
| `tests/snapshots_d2/agc_flagged_C3np.txt` | `edbd9084a4a55ccd770419e06a78baba4c539469c22f3dc3b72b9ad7b08e8631` |
| `tests/snapshots_d2/agc_flagged_C4.txt` | `093fb760101b49fa989d3d970cdf4ea8bc85d55ff276b1199edd359c9c4ff2bf` |
| `tests/snapshots_d2/agc_flagged_C5.txt` | `e7c52f99a36c65f31cf7cddef5a526088369d200ea39fa8243b01eee788d7790` |
| `tests/snapshots_d2/agc_fresh_C1.txt` | `1a5fee43a1852758b049892e50629df8480cfa2a0b2857c509b827d82df53b2a` |
| `tests/snapshots_d2/agc_fresh_C1np.txt` | `b169d583dfdd6bafeecb72482a75133938eea5fb4a65e3244a6745177ac25d11` |
| `tests/snapshots_d2/agc_fresh_C3.txt` | `c490d192d7e58833c51dbc3b851f09dd63ff37d29f4df30db47a00b9af16db14` |
| `tests/snapshots_d2/agc_fresh_C3np.txt` | `b2ba310eb3c1c4f129bcfa7f409c388b0afe12eda8ed19042eca277c6107dd3c` |
| `tests/snapshots_d2/agc_fresh_C4.txt` | `e192ebfcb080b79db96dfe888e216662cb7b691bc87dbc04c339167c9e307f84` |
| `tests/snapshots_d2/agc_fresh_C5.txt` | `a78c679759f04dc1b3d77b9f8e656bd5d788d8dd9bb201664eeb6eaa4e7cd07b` |
| `work/workorder_agc_trace.csv` | `3d35e4c20385d2c600c4ba09bbda1ff7a2fbbad58378d6efbe951ab44499b513` |
| `work/workorder_agc_trace.meta.json` | `0158c02f82b8c1ad5f4573930c57856048906967ed7be0d3bf40f32b06b20ad1` |

The same values are in `cells_extra.py` (`EXTRA_PINNED`) and are checked at every start (`run_llm.py`, `score.py`,
`bench.py`) once the D2-P work order is present; `work/d2p_frozen.json` must name the same values.
