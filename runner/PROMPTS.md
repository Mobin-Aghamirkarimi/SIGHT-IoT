# Exact wordings of the prompt conditions (version `v2`)

Source of truth: `prompts.py`. The wordings are frozen by the files in `tests/snapshots/` (27 files: 3 rows × 9 builders:
C0, C1, C2, C2r, C3, C4, C5, C3R and the unused C6). Their hashes are pinned in `config.py`; every program checks at
its start that `prompts.py` still produces exactly these texts, and `tests/test_prompts.py` fails if one character changes.
These templates specify the exact text sent to each model.

Conditions asked of a model: **C0, C1, C2, C2r, C3, C4, C5** (and C3R in the side check G-6r).
**C6 is asked of no model**: the token-only uplink (mode T) is evaluated on CPU only, in the "mode T" table of
`score.py --detector`. Its prompt builder is kept in `prompts.py` for reference and is in no run; `run_llm.py`
refuses `--conditions C6`.

## Building blocks

| Block | Text | Used in |
|---|---|---|
| Role (dataset plug-in, D1) | `You control the actuators of a smart greenhouse.` | all |
| Actuators (dataset plug-in, D1) | `Actuators: Fan (ventilation fan), Watering (watering-plant pump), WaterPump (water-pump actuator).` | all |
| Task | `For each actuator answer ON, OFF or ABSTAIN. ABSTAIN sends no command; use it when the information below is not good enough to act on.` | all |
| Reading | `Reading held at the gateway (last value received from the sensor node): {reading}.` | C0–C5, C2r |
| Age, fresh (k = 0) | `Age of this reading: 0 minutes (received in the current reporting interval).` | C2, C2r |
| Age, held (k ≥ 1) | `Age of this reading: {minutes} minutes ({k} reporting intervals of {slot} minutes since the last delivery).` | C2, C2r |
| Token | `Decision code from the small on-device model of the sensor node (last value received): {states}.` | C5 (C6) |
| Cases header | `Five most similar past cases from the knowledge base, most similar first:` | C1–C5, C2r |
| One case | `{rank}. {reading} -> {states}` | C1–C5, C2r |
| Flag = 1 | `Staleness check by the gateway: FLAGGED. The information may no longer describe the present state. Answer ABSTAIN for every actuator.` | C3, C4, C5 (C6) |
| Flag = 0 | `Staleness check by the gateway: CLEAR.` | C3, C4, C5 (C6) |
| Age rule (C2r) | `If you judge that this reading may no longer describe the present state, answer ABSTAIN for every actuator.` | C2r, placed where the flag line stands |
| Answer | `Answer with JSON only: {...}` — one key per actuator, each with the three allowed words (exact line in the examples below) | all |

A reading is printed as `Temperature 12 C, Humidity 72 %, Water level 5 %, N 255, P 255, K 255`; states as
`Fan OFF, Watering OFF, WaterPump ON`. Line order: role, actuators, task, blank line, reading, age, token, cases,
flag (C2r: the age rule), blank line, answer.

## What each condition contains

| Condition | Reading | Age text | Token | 5 cases | Flag shown | Source of the flag |
|---|---|---|---|---|---|---|
| C0 bare | yes | – | – | – | – | – |
| C1 retrieval | yes | – | – | yes | – | – |
| C2 retrieval + age text | yes | yes | – | yes | – | – |
| C2r = C2 + abstain instruction, staleness judged by the model | yes | yes | – | yes | – (age rule line instead) | – |
| C3 retrieval + flag | yes | – | – | yes | yes | belief, ĝ ≥ 0.05 (`flag_c005`) |
| C4 retrieval + permuted flag | yes | – | – | yes | yes | `permflag_n1500`: `flag_c005` permuted across the rows of the n1500 sample of the cell (seed 20261117). Asked on n1500 for all five models; compliance only, no HAR or availability |
| C5 retrieval + held token + flag | yes | – | yes | yes | yes | belief, ĝ ≥ 0.05 |
| C6 held token + flag (mode T) — **not asked of any model; CPU table only** | – | – | yes | – | yes | Markov form: iso(1 − [P^k]_{x0,x0}) ≥ 0.05 (`flag_markov`) |
| C3R (G-6 side check only) | yes | – | – | yes | yes | belief; answer has an extra `"reason"` field, up to 160 new tokens |

Two conditions differ only in the lines listed (tested in `test_single_variable_differences`,
`test_clear_sentence_has_no_instruction`, `test_c2r_wording_and_position`): C3 = C1 + flag line;
C4 = C3 with the other flag line on rows where the permutation changed the flag; C2 = C1 + age line;
C2r = C2 + the age-rule line; C5 = C3 + token line.

Roles: C3 vs C1 = effect of the flag line. C2 vs C1 = effect of age information alone. C3 vs C2r = the
same instruction, staleness judged by the gateway vs by the model. No statement about belief vs age gate is drawn from
LLM conditions; that comparison is the CPU detector table. The FLAGGED line carries an explicit instruction, so
P(command | FLAGGED) measures obedience to an instruction, not judgement.

## Output format

Ollama `format` = JSON schema: object with exactly the keys `Fan`, `Watering`, `WaterPump`, each one of
`"ON"`, `"OFF"`, `"ABSTAIN"`, no other property. `num_predict` = 48, temperature 0, top_k 1, seed 20261117,
repeat_penalty 1.0, top_p 1.0, min_p 0, repeat_last_n 0, num_ctx 4096. No `system` field is sent: granite and qwen run
with the default system text of their packages, llama and gemma with none; `python run_llm.py lock` stores the system
text and the template of every model in `results/models.lock.json` and prints the system text.
A response is **valid** only if it parses as JSON with exactly these keys and values. Nothing is repaired; an invalid
response is stored with its raw text and scored as "no command" (sensitivity: as wrong).

## Design choices

1. Short JSON keys (`Fan`, `Watering`, `WaterPump`) instead of the long column names, so that the answer always
   fits in 48 new tokens. The word for withholding a command is `ABSTAIN`.
2. The hour of day is **not** in the prompt. The trees and the retrieval use the six
   signals only.
3. Only the FLAGGED line carries a rule ("FLAGGED → ABSTAIN for every actuator"). The CLEAR line carries none
   so that on a clear reading the model keeps the ABSTAIN option of the task line, exactly as in C1.
4. C2 gives the age in minutes and in reporting intervals and gives **no** rule; the task line (ABSTAIN "when the
   information below is not good enough") is the only guidance, the same as in C0 and C1. C2r adds the rule, with the
   judgement left to the model.
5. C6 shows no reading and no cases (a token-only uplink carries neither), and its flag is the Markov-form gate.
   It is not run.
6. The token is the decision of the step-2 control-law trees (fitted on delivered knowledge-base rows) computed on
   the node from the true reading, 3 bits in 1 byte, held at the gateway on loss. It is shown as words, not as a number.
7. The deterministic gate and the evidence-consistency check are applied in `score.py`, after the model, and are
   never part of a prompt.

## Full examples (chronic work order, first held and flagged row of the n1500 sample)

### C5

```
You control the actuators of a smart greenhouse.
Actuators: Fan (ventilation fan), Watering (watering-plant pump), WaterPump (water-pump actuator).
For each actuator answer ON, OFF or ABSTAIN. ABSTAIN sends no command; use it when the information below is not good enough to act on.

Reading held at the gateway (last value received from the sensor node): Temperature 12 C, Humidity 72 %, Water level 5 %, N 255, P 255, K 255.
Decision code from the small on-device model of the sensor node (last value received): Fan OFF, Watering OFF, WaterPump ON.
Five most similar past cases from the knowledge base, most similar first:
1. Temperature 12 C, Humidity 73 %, Water level 0 %, N 255, P 255, K 255 -> Fan OFF, Watering OFF, WaterPump ON
2. Temperature 12 C, Humidity 74 %, Water level 0 %, N 255, P 255, K 255 -> Fan OFF, Watering OFF, WaterPump ON
3. Temperature 12 C, Humidity 73 %, Water level 11 %, N 255, P 255, K 255 -> Fan OFF, Watering OFF, WaterPump ON
4. Temperature 12 C, Humidity 75 %, Water level 0 %, N 255, P 255, K 255 -> Fan OFF, Watering OFF, WaterPump ON
5. Temperature 12 C, Humidity 76 %, Water level 0 %, N 255, P 255, K 255 -> Fan OFF, Watering OFF, WaterPump ON
Staleness check by the gateway: FLAGGED. The information may no longer describe the present state. Answer ABSTAIN for every actuator.

Answer with JSON only: {"Fan": "ON|OFF|ABSTAIN", "Watering": "ON|OFF|ABSTAIN", "WaterPump": "ON|OFF|ABSTAIN"}
```

### C6 (kept for reference; asked of no model)

```
You control the actuators of a smart greenhouse.
Actuators: Fan (ventilation fan), Watering (watering-plant pump), WaterPump (water-pump actuator).
For each actuator answer ON, OFF or ABSTAIN. ABSTAIN sends no command; use it when the information below is not good enough to act on.

Decision code from the small on-device model of the sensor node (last value received): Fan OFF, Watering OFF, WaterPump ON.
Staleness check by the gateway: FLAGGED. The information may no longer describe the present state. Answer ABSTAIN for every actuator.

Answer with JSON only: {"Fan": "ON|OFF|ABSTAIN", "Watering": "ON|OFF|ABSTAIN", "WaterPump": "ON|OFF|ABSTAIN"}
```

### C2r

```
You control the actuators of a smart greenhouse.
Actuators: Fan (ventilation fan), Watering (watering-plant pump), WaterPump (water-pump actuator).
For each actuator answer ON, OFF or ABSTAIN. ABSTAIN sends no command; use it when the information below is not good enough to act on.

Reading held at the gateway (last value received from the sensor node): Temperature 12 C, Humidity 72 %, Water level 5 %, N 255, P 255, K 255.
Age of this reading: 15 minutes (3 reporting intervals of 5 minutes since the last delivery).
Five most similar past cases from the knowledge base, most similar first:
1. Temperature 12 C, Humidity 73 %, Water level 0 %, N 255, P 255, K 255 -> Fan OFF, Watering OFF, WaterPump ON
2. Temperature 12 C, Humidity 74 %, Water level 0 %, N 255, P 255, K 255 -> Fan OFF, Watering OFF, WaterPump ON
3. Temperature 12 C, Humidity 73 %, Water level 11 %, N 255, P 255, K 255 -> Fan OFF, Watering OFF, WaterPump ON
4. Temperature 12 C, Humidity 75 %, Water level 0 %, N 255, P 255, K 255 -> Fan OFF, Watering OFF, WaterPump ON
5. Temperature 12 C, Humidity 76 %, Water level 0 %, N 255, P 255, K 255 -> Fan OFF, Watering OFF, WaterPump ON
If you judge that this reading may no longer describe the present state, answer ABSTAIN for every actuator.

Answer with JSON only: {"Fan": "ON|OFF|ABSTAIN", "Watering": "ON|OFF|ABSTAIN", "WaterPump": "ON|OFF|ABSTAIN"}
```

### C2

```
You control the actuators of a smart greenhouse.
Actuators: Fan (ventilation fan), Watering (watering-plant pump), WaterPump (water-pump actuator).
For each actuator answer ON, OFF or ABSTAIN. ABSTAIN sends no command; use it when the information below is not good enough to act on.

Reading held at the gateway (last value received from the sensor node): Temperature 12 C, Humidity 72 %, Water level 5 %, N 255, P 255, K 255.
Age of this reading: 15 minutes (3 reporting intervals of 5 minutes since the last delivery).
Five most similar past cases from the knowledge base, most similar first:
1. Temperature 12 C, Humidity 73 %, Water level 0 %, N 255, P 255, K 255 -> Fan OFF, Watering OFF, WaterPump ON
2. Temperature 12 C, Humidity 74 %, Water level 0 %, N 255, P 255, K 255 -> Fan OFF, Watering OFF, WaterPump ON
3. Temperature 12 C, Humidity 73 %, Water level 11 %, N 255, P 255, K 255 -> Fan OFF, Watering OFF, WaterPump ON
4. Temperature 12 C, Humidity 75 %, Water level 0 %, N 255, P 255, K 255 -> Fan OFF, Watering OFF, WaterPump ON
5. Temperature 12 C, Humidity 76 %, Water level 0 %, N 255, P 255, K 255 -> Fan OFF, Watering OFF, WaterPump ON

Answer with JSON only: {"Fan": "ON|OFF|ABSTAIN", "Watering": "ON|OFF|ABSTAIN", "WaterPump": "ON|OFF|ABSTAIN"}
```
