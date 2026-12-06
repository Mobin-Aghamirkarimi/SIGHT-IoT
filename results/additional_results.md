# Additional results

This file accompanies the paper *SIGHT: A Staleness-Aware Guard Against Wrong Commands From Small LLM Controllers
Under Lossy IoT Telemetry*. It archives per-model, per-channel and per-condition results that support the paper;
notation and section numbers follow the paper. Sections S1 to S8 are local to this file. Per-channel tables are in
`channel_study/out/`, and the complete prompts are in `runner/PROMPTS.md` and `runner/PROMPTS_D2.md`.

Names used below: plain prompt (C1 in the outputs), flag prompt (C3), randomized-flag prompt (C4), no-case prompt
(C0); volatility horizon (E2), logistic baseline (E7); main sequence (the loss sequence of the LLM runs) and new
sequences (other seeds); burst, chronic and recorded trace (one LoED link). Channels of the sweep: M(l) memoryless
with loss l, O(l, s) outage channel with loss l and mean bad-state sojourn s slots, P partial-loss channels.
Remedies: B-rep k (k copies per slot), B-chg k (k copies when the node's decision changes), B-conf k (confirmed uplink
with up to k retransmissions), B-sod3 (decision-level send-on-delta).

## S1. Staleness belief: further properties and forms

Related paper material: Section V and Appendix B.

**Raw belief.** The age k_t enters without a cap. The walk has no drift term; a diurnal trend enters only through the
local variance. Using the nearer distance on both sides of a leaf that is open or asymmetric also leans toward
flagging.

**Calibration check.** On the self-labeled pairs with gap m <= 3, the unweighted mean of the calibrated belief is
compared with the unweighted outcome rate; if the two differ by more than 0.03, the selection of (h, f) and the
calibration are repeated once with the pair weights w(m) = p_KB(m) / p_pairs(m). There is no second check. On D1 the
difference is +0.0085 in burst, +0.0048 in chronic and +0.014 on the recorded trace, so no refit is made. The check
uses pairs with a gap of at most 3 slots because large gaps are more frequent among the self-labeled pairs than long
outages are among held readings.

**Declared-policy form (D2-P).** On D2-P the unweighted calibration check fails (+0.180) because long delivered-pair
gaps outnumber short held-slot ages; the importance weights correct this shift and select h = 6, f = 0.01 (weighted
self-labeled AUC 0.793). Both fits are reported in the detector table of D2-P.

**Volatility horizon.** The native rule (flag when k_t > floor(delta)) flags 68.5% (burst) and 9.1% (chronic) of held
readings and misses 8.7% and 32.6% of the decision-stale ones on the main sequence. A sensitivity grid over the floor
and the largest horizon, never used for selection, keeps its AUC between 0.749 and 0.790 in burst and between 0.900
and 0.928 in chronic.

**Logistic baseline.** It is trained on the same self-labeled pairs as the belief, with 13 features (age, per-signal
leaf margins, per-signal local variances) after a log(1 + x) transform.

## S2. Detectors: exact values and further results

Related paper material: Section VII-B, Fig. 2 and Appendix B.

**What the belief uses.** The margin carries most of the gain over the age: against the margin alone (AUC 0.924 in
chronic, median 0.900) the belief has the lower miss with 20% flagged in 82 (burst) and 97 (chronic) of 100 loss
sequences, while in burst the age scaled by the local variance ranks on a par with the belief (the belief has the
higher AUC in 60 of 100).

**Table S2.1. Staleness detectors on held readings of D1.** Miss at 20%: share of decision-stale readings left
unflagged (%) when 20% of held readings are flagged. Main: main sequence. Median (range): median and minimum to maximum
over 100 new loss sequences.

| Regime | Detector | AUC, main | AUC, median (range) | Miss at 20%, main | Miss at 20%, median (range) |
|---|---|---|---|---|---|
| Burst | Belief | 0.832 | 0.796 (0.610-0.905) | 41.3 | 52.6 (26.6-77.2) |
| Burst | Age gate (a) | 0.663 | 0.731 (0.569-0.838) | 65.2 | 57.3 (38.8-79.1) |
| Burst | Logistic baseline | 0.860 | 0.803 (0.656-0.888) | 38.9 | 50.8 (23.9-78.5) |
| Burst | Volatility horizon | 0.790 | 0.796 (0.700-0.896) | 43.3 | 51.9 (24.3-72.3) |
| Burst | Margin only | 0.800 | 0.676 (0.454-0.849) | 52.6 | 58.4 (37.4-88.3) |
| Chronic | Belief | 0.936 | 0.915 (0.888-0.934) | 7.7 | 10.9 (6.1-18.5) |
| Chronic | Age gate (a) | 0.608 | 0.593 (0.527-0.641) | 66.1 | 67.9 (61.2-77.8) |
| Chronic | Logistic baseline | 0.924 | 0.895 (0.862-0.922) | 11.3 | 18.5 (11.7-26.0) |
| Chronic | Volatility horizon | 0.928 | 0.902 (0.870-0.924) | 11.7 | 16.7 (12.0-23.7) |
| Chronic | Margin only | 0.924 | 0.900 (0.863-0.928) | 12.9 | 14.3 (8.3-21.3) |
| Recorded trace | Belief | 0.903 | - | 15.4 | - |
| Recorded trace | Age gate | 0.609 | - | 67.9 | - |
| Recorded trace | Logistic baseline | 0.861 | - | 26.0 | - |
| Recorded trace | Volatility horizon | 0.891 | - | 19.3 | - |

(a) Identical to the age scaled by the global variance. On D1 every comparison in this table is descriptive. The rule
that flags every held reading has AUC 0.5 and misses 80% at this flag rate. -: one recorded link, no new loss
sequences.

**A second set of new loss sequences.** A second set of 100 new loss sequences per regime, with the same loss process,
estimator rebuild and detector definitions, confirms the results. The selection rule picks h = 6 and f = 0 in all of
them and the calibration check never fails. In chronic the belief has a higher AUC and a lower miss with 20% flagged
than the age gate in 100 of 100, and the main sequence has a higher belief AUC (0.936) than each of them; in burst the
belief has the lower miss in 67 of these 100 (137 of all 200 new sequences, median gap 5.6 points). The logistic
baseline has a higher AUC than the belief in 41 (burst) and 1 (chronic) of them, and the belief is cheaper than
flagging every held reading in 92 of the 100 burst loss sequences.

**D2-P.** On the recorded trace, with the refitted constants, the belief has an AUC of 0.836 on held readings and
misses 44.9% of the decision-stale readings with 20% flagged; the volatility horizon with the decision-relevant
margins is on a par (AUC 0.832, miss 44.0%) and the logistic baseline is weak (AUC 0.634). In the miss with 20%
flagged, the belief minus the age gate is -19.5 points, minus the volatility horizon +1.0 and minus the logistic
baseline -18.1 (descriptive).

## S3. Prompts

Related paper material: Section VI-D, Fig. 5 and Appendix A.

The models were served by Ollama with the tags `llama3.2` (Q4_K_M), `gemma2:2b` (Q4_0), `granite3.1-dense:2b`
(Q4_K_M), `qwen2.5:3b` (Q4_K_M) and `llama3.1:8b` (Q4_K_M), each pinned by its digest before the runs. No system
prompt is sent. Granite 3.1 and Qwen 2.5 then use the default system text of their model packages; Llama 3.2,
Gemma 2 and the 8B model use none. The default system texts, as recorded from the served model packages, are
"Knowledge Cutoff Date: April 2024. You are Granite, developed by IBM." (Granite 3.1, two lines) and "You are Qwen,
created by Alibaba Cloud. You are a helpful assistant." (Qwen 2.5).

The user prompt is assembled from the lines of Fig. 5 in this order: role, actuators, task, a blank line, reading,
cases, flag, a blank line, answer. The no-case prompt contains the reading but not the cases; the plain prompt the
reading and the five cases; the flag prompt adds the flag line; the randomized-flag prompt is the flag prompt with the
flag permuted across the sample. The five cases are the stored cases nearest to the held reading, ordered by distance
and then by slot index, so a tie at the fifth neighbor goes to the earlier case. A reading is printed as in the
examples of `runner/PROMPTS.md` and the states as "Fan OFF, Watering OFF, WaterPump ON". The answer is constrained by
a schema to an object with exactly the keys Fan, Watering and WaterPump, each ON, OFF or ABSTAIN; at most 48 new
tokens are generated.

The D2-P prompts keep this structure with their own role, actuator (Vent, Heat, Lamp) and answer lines, add the five
lines of the operating rule after the task line and a line with the current time before the reading, and start every
retrieved case with its time of day; the plain prompt on D2-P omits the staleness line, and the plain prompt without
the policy text omits the operating rule. The prompt texts are pinned by their SHA-256 (`runner/cells_extra.py`).

## S4. Second dataset D2-P

Related paper material: Sections VI-A and VII-D.

D2-P uses the sensor series of the reference compartment of the second Autonomous Greenhouse Challenge at five-minute
slots, with the split of D1. Its actuator states come from a declared policy, thresholds on the signals and the hour
of day, whose text is in the prompt; a slot is decision-stale when the policy gives different decisions for the held
and the true reading at the current hour. D2-P runs under the recorded trace (pool ending at slot 37,579): of its
14,828 pool slots, 5,835 are fresh, 7,691 still valid and 1,302 decision-stale, the latter in 562 of 3,309 outages. The
sample has 400 fresh, 500 still-valid and a simple random sample of 600 decision-stale readings (n = 1,500; weight
N_S/600). In three sampled readings and a few retrieved cases the printed value gives a policy decision that differs
from the stored one, because of rounding in the raw file; these are kept. The four small models answer the plain and
flag prompts with the policy text and the plain prompt without it (18,000 calls; the runs without the policy text are
descriptive).

## S5. Setup details

Related paper material: Section VI and Appendix C.

**Selection of the channel parameters.** Among the eligible combinations of the grid of 120 (Appendix C), the least
severe was taken, ordered by the stationary loss and then the upper end of the bad-state erasure range (burst), and by
the upper and then the lower end of that range and, among those, the one with the largest share of time in the bad
state (chronic). The tolerance-based stale rate is used for this selection only. Drawing each slot's erasure
probability from the stated ranges gives the same channel as in the paper for one transmission per slot.

**Recorded trace: strata.** The trace is shorter than the series, so the pool ends at slot 37,579. The recorded link
loses 59.01% of its 37,580 slots and 60.65% of the 14,828 slots of the evaluation pool. The 8,993 held pool readings
fall in 3,309 outages; 5,835 readings are fresh, 8,609 still valid and 384 decision-stale (2.6%), the latter in 165
outages. No five-minute link of the dataset matches the nearly lossless good state of the burst regime. At c = 0.05
the belief misses 8.3% of the decision-stale readings on the recorded trace and flags 27.1% of held readings.

**Table S5.1. Strata of the D1 evaluation pool (15,168 slots per regime) and bootstrap clusters.**

| | Burst | Chronic |
|---|---|---|
| F, fresh | 12,387 (81.67%) | 6,422 (42.34%) |
| V, held and still valid | 2,391 (15.76%) | 8,320 (54.85%) |
| S, held and decision-stale | 390 (2.57%) | 426 (2.81%) |
| Outages | 274 | 3,456 |
| Outages with S readings | 24 | 201 |
| Mean / longest outage (slots) | 10.1 / 119 | 2.5 / 17 |
| Blocks of 50 slots with F readings | 293 | 304 |
| Delivered knowledge-base readings | 18,335 | 9,764 |

**Table S5.2. Samples of D1 per regime (burst / chronic) and their use.** S: 390 / 426. The recorded trace and D2-P
have their own samples with n = 1,500 (Section VI-E of the paper, S4).

| Sample | S | V; F | Used by |
|---|---|---|---|
| First sample, n = 2,400 | all | 800; 1,210 / 1,174 | first part of the evaluation sample |
| Evaluation sample | all | 800 / 1,600; 2,400 | four small models, plain and flag prompts |
| n = 1,500 | all | 500; the rest | 8B model, no-case and randomized-flag prompts; answer-key order; new loss sequences and further checkpoints |

**Samples and resolution of the tests.** Dataset D1 has 37,922 published records; the two without a timestamp are
dropped, which leaves 37,920 consecutive readings. The first sample of each regime contains all readings of stratum S,
a simple random sample of 800 readings of V and a simple random sample of F of the remaining size (1,210 in burst,
1,174 in chronic), for n = 2,400. The sample is not redrawn: the evaluation sample continues the same random orderings
to 2,400 readings of F per regime and 1,600 of V in chronic for the four small models and the plain and flag prompts,
and a regime is scored on it only if it is complete for all four models; it was complete in both regimes. A p-value
is (1 + b)/(B + 1) with B = 10,000: the bootstrap distribution of a contrast is centered at its null value, and b
counts the centered resamples at least as extreme as the observed contrast, in absolute value for the two-sided tests
and in the direction of the alternative for one-sided tests.

**Time on air.** Time on air is computed for a LoRaWAN uplink under the EU868 regional parameters with 125 kHz
bandwidth, coding rate 4/5, a preamble of 8 symbols, explicit header, cyclic redundancy check, and 13 bytes of
LoRaWAN overhead added to the application payload. With spreading factor SF, payload length L in bytes including the
overhead, and D = 1 when low-data-rate optimization is on (SF >= 11) and 0 otherwise, the number of payload symbols and
the time on air follow the Semtech LoRa formula:

    n_pay = 8 + 5 * max(ceil((8 L - 4 SF + 44) / (4 (SF - 2 D))), 0)
    T_air = (12.25 + n_pay) * 2^SF / 125 kHz

## S6. Channel dependence

Related paper material: Section VII-C, Figs. 3 and 4, and Appendix C.

The channel sweep, the transmitter-side remedies, the Class A sensitivity, the per-link channel fits and the cyclic
alignments use no language model and are descriptive. Medians are over 30 loss sequences per channel (sweep seeds) or
over the 30 new loss sequences of each study regime; loss sequences of different channels share their random numbers,
so channels are not independent. `channel_study/out/` gives the numbers per channel and remedy.

**Channel sweep: criteria.** A channel has a material network effect if the median decision-stale share is at least 1%
of slots. The gate is useful at threshold c if the effect is material and, in at least 24 of 30 loss sequences, the
belief at c has a strictly lower cost at the ratio (1 - c)/c than withholding every held reading, never withholding,
and the age gate at the belief's flagged share. The belief ranks better than a comparator if it has the strictly lower
miss with 20% flagged in at least 24 of 30 loss sequences; the gate is selective if its median flagged share is at
most half of the held readings.

**Channel sweep: results.** The gate was useful on 46 of 72 channels, among them all six memoryless channels from 30%
loss upward and both study regimes; at c = 0.10 and 0.03, each with its own cost ratio, on 40 and 48. Where
decision-stale readings exceeded 1% of slots, the gate kept a median 3.11 to 52.83 points more readings actionable
than withholding every held reading, at 0.05 to 1.35 points more wrong commands of the gated vote. Usefulness does not
require selectivity: the gate flagged more than half of the held readings on 24 of these channels, and of the 19
channels with at least 5% of slots decision-stale it is selective on two, O(0.60, 10) and O(0.80, 10), while the
criterion fails on five, all with sojourns of 50 or 100 slots and decision-stale shares of 13.6 to 21.0%. The 17
channels without a consistent ranking against the age gate are all outage channels with sojourns of at least 20
slots. On every channel the state error of the gated tree differed from the decision-stale share by at most 0.01
points: the gate alters which commands are sent rather than the plant state.

**Transmitter-side remedies: definitions.** B-rep2 and B-rep3 send every frame two or three times within its slot;
B-chg2 and B-chg3 do so only when the node's decision changes; B-conf2 and B-conf7 are confirmed uplinks with up to
two or seven retransmissions; B-sod3 sends a 1-byte frame with the node's decision only when it changes (three
copies) and once per hour otherwise. In a confirmed uplink the network acknowledges every delivered attempt with a
downlink; each acknowledgment is lost independently, with the erasure probability of the slot's channel state that
also applies to further uplink copies, and a further attempt is sent only while no acknowledgment of an earlier
attempt of the slot has arrived. The duty-cycle check counts the uplink attempts only: the gateway's downlink duty
cycle and collisions between acknowledgments are not modeled. The best remedy of a channel has the lowest median state
error of the ungated tree. The gate complements a remedy on a channel if, in at least 24 of 30 loss sequences, the
gated tree issues at most half the wrong commands of the ungated tree under that remedy and the median availability
cost of the gate is at most 10 points. A remedy is feasible at a spreading factor if all transmissions of a slot, each
followed by its off-time under the 1% duty cycle, fit in the five-minute slot.

**Transmitter-side remedies: results.** On every channel of Fig. 4 (burst, chronic, M(0.60), O(0.20, 50)) the gate
still removed wrong commands on top of the best feasible remedy, so the two are complementary (Table S6.1 for the two
simulated regimes; the other channels, the best-remedy and send-on-delta state errors and the non-dominated systems
are in `channel_study/out/baselines_summary.csv` and `readings.md`). Over all nine channels given remedies, the gate
complements the best remedy (B-conf7) for the tree on seven; it does not on M(0.30), where nothing is left to remove,
nor on O(0.60, 3), where its availability cost is 12.5 points. On O(0.60, 3) the best feasible remedy lowers the
tree's state error by only 0.49 points (2.86% to 2.37%), below the 0.50-point threshold of the criterion. The gain of
repetition depends on how copies are lost: with copies at least 5 s apart at SF7 and 132 s at SF12 lost independently
given the channel state, repetition within a slot recovered 63.87% of the lost slots under memoryless loss at 60% but
only 6.26% and 8.30% on O(0.30, 10) and O(0.20, 50), where copies share the outage; with fully correlated copies it
recovers none, and a slot-level loss record cannot tell which applies.

**Table S6.1. Transmitter-side remedies on the two simulated regimes** (%, points, s per day; medians over 30 loss
sequences).

| Channel | Remedy | SF | Deliv. | pi_S | s/day SF7 | s/day SF12 | x Air | Gate removes | Gate AV cost | C. | Duty | Alone | Gated tree WCR | Gated tree AV | Gated tree E_st | Gated vote WCR | Gated vote E_st |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Burst | None | 12 | 83.31 | 2.90 | | | | | | | | 2.90 | 0.09 | 88.62 | 2.90 | | |
| Burst | B-rep2 | 12 | 84.82 | 2.15 | 29.6 | 759.7 | 2.00 | 2.06 | 9.63 | yes | 87.9 | 2.15 | 0.11 | 90.37 | 2.15 | 0.54 | 2.71 |
| Burst | B-rep3 | 11 | 85.07 | 1.94 | 44.5 | - | 3.00 | 1.83 | 8.57 | yes | 74.1 | 1.94 | 0.11 | 91.43 | 1.94 | 0.56 | 2.42 |
| Burst | B-chg2 | 12 | 83.35 | 2.75 | 15.7 | 402.8 | 1.06 | 2.60 | 11.27 | no | 46.6 | 2.76 | 0.09 | 88.73 | 2.76 | 0.52 | 3.27 |
| Burst | B-chg3 | 11 | 83.36 | 2.75 | 16.6 | - | 1.12 | 2.60 | 11.27 | no | 27.7 | 2.76 | 0.09 | 88.73 | 2.76 | 0.53 | 3.26 |
| Burst | B-conf2 | 11 | 85.07 | 1.94 | 20.0 | - | 1.35 | 1.83 | 8.57 | yes | 33.3 | 1.94 | 0.11 | 91.43 | 1.94 | 0.56 | 2.42 |
| Burst | B-conf7 | 10 | 86.12 | 1.10 | 31.9 | - | 2.15 | 1.04 | 5.53 | yes | 23.7 | 1.10 | 0.09 | 94.47 | 1.10 | 0.52 | 1.52 |
| Chronic | None | 12 | 42.94 | 2.43 | | | | | | | | 2.44 | 0.20 | 85.94 | 2.43 | | |
| Chronic | B-rep2 | 12 | 65.88 | 1.20 | 29.6 | 759.7 | 2.00 | 1.12 | 6.97 | yes | 87.9 | 1.20 | 0.09 | 93.03 | 1.20 | 0.43 | 1.56 |
| Chronic | B-rep3 | 11 | 79.48 | 0.68 | 44.5 | - | 3.00 | 0.63 | 3.84 | yes | 74.1 | 0.69 | 0.05 | 96.16 | 0.69 | 0.44 | 1.07 |
| Chronic | B-chg2 | 12 | 43.73 | 1.63 | 15.7 | 402.8 | 1.06 | 1.56 | 14.66 | no | 46.6 | 1.64 | 0.11 | 85.34 | 1.64 | 0.47 | 1.98 |
| Chronic | B-chg3 | 11 | 44.15 | 1.01 | 16.6 | - | 1.12 | 0.98 | 14.91 | no | 27.7 | 1.02 | 0.07 | 85.09 | 1.02 | 0.46 | 1.43 |
| Chronic | B-conf2 | 11 | 79.48 | 0.68 | 36.6 | - | 2.47 | 0.63 | 3.84 | yes | 61.0 | 0.69 | 0.05 | 96.16 | 0.69 | 0.44 | 1.07 |
| Chronic | B-conf7 | 10 | 98.42 | 0.05 | 67.0 | - | 4.52 | 0.04 | 0.28 | yes | 49.7 | 0.05 | 0.01 | 99.72 | 0.05 | 0.47 | 0.51 |

SF: largest feasible spreading factor. Deliv.: delivered slots. s/day: uplink airtime per day at SF7 and SF12 (-: not
feasible at SF12). x Air: airtime relative to no remedy. Gate removes, Gate AV cost: wrong commands the gate removes
on top of the remedy and its availability cost (points); C.: complementary. Duty: share of a 1% duty cycle at the
largest feasible SF. Alone: state error of the ungated tree. Gated tree and gated vote: behind the gate, with WCR,
availability and state error E_st. Row None: no remedy; its gated columns are those of the gate alone. The tree's
state error behind the gate equals its ungated state error within 0.00 points.

**Recorded links.** The recorded links are high-loss, weakly correlated channels. Each is the reception record of one
gateway, an upper bound on the device's network-level loss, and the 22 links share that gateway; five of them, the
recorded-trace link among them, run at SF12, where B-conf7 does not fit. Gilbert-Elliott fits give a stationary loss
of 10.3 to 95.4% and a mean bad-state sojourn of 1.1 to 3,118.4 slots; on 21 of 22 links P(loss | loss) exceeds
P(loss | delivery) by fewer than 15 points, so they lie near the memoryless family of the sweep, 1 lies outside the
grid (loss above 95%), and 19 lie nearest to a channel where the gate is useful. 10 of 22 links resemble the burst
regime in the bad state only (`channel_study/out/links_gefit.csv`): their good state also loses 64 to 92% of frames
(1.5% in the burst regime), so they are not claimed to follow the burst regime. Nineteen of the 22 devices were heard
by no other LoED gateway during their link span, and for the other 3 a union over gateways changes the loss by at most
0.109 points. Over 25 cyclic alignments of each link's loss pattern on the sensor series, the belief missed fewer
decision-stale readings than the age gate with 20% flagged in a median of 25 of 25 alignments per link, than the
logistic baseline in 20 and than the volatility horizon in 17: on real links its advantage over the volatility
horizon depends on how the loss pattern falls on the plant's trajectory.

## S7. New loss sequences, further checkpoints and further links

Related paper material: Section VII-D, Table VI and Appendix D.

**Design.** On D1 burst and chronic with n = 1,500: (i) the four small models answer the plain and flag prompts on 18
new loss sequences per regime; (ii) four newer small 4-bit releases and (iii) larger Qwen 2.5 (7 to 32B) and Gemma 2
(9B, 27B) models answer the plain, flag and randomized-flag prompts; (iv) the belief and its three baselines run on
the 21 other five-minute LoED links that meet the selection rule. Each block has its own Holm family.

**Units run.** The newest small 4-bit releases chosen by rule were Qwen3 4B, Gemma 3 4B, Granite 4.1 3B and
Ministral 3 3B; the size series ran Qwen 2.5 7B, 14B and 32B and Gemma 2 9B and 27B. The four small models answered
the plain and flag prompts on 18 new loss sequences per regime, and no scored answer was invalid.

**New loss sequences.** The main sequence is typical for the unguarded contrasts: the flag-line contrast over the new
loss sequences (two-sided one-sample t test, Holm over 8) is significant in 7 of 8 members; the exception (Granite 3.1
in burst, mean 0.04 points) is not significant on the main sequence either, and every main-sequence value lies inside
its 95% prediction interval for a single new sequence.

**Newer and larger models.** Obedience to the flagged line is complete from the second size on (Table S7.1): every
larger member issued a command on 0.00% of the readings that carried the flagged line (Qwen 2.5 7B, 14B and 32B;
Gemma 2 9B and 27B; both regimes), against 29.27% (burst) and 26.13% (chronic) for Qwen 2.5 3B and 100.00% for
Gemma 2 2B. Because the share falls to zero at the first larger size, a slope per doubling describes it only roughly:
-7.93 points (95% interval -9.68 to -6.23) in Qwen 2.5 in burst and -7.08 points (-8.46 to -5.76) in chronic; in
Gemma 2 the shares do not vary under resampling, so its slope of -27.79 points carries no interval. In 9 of 10 larger
model-regime pairs the flag line changed the wrong-command rate in the same direction as in their small family
member, in 8 of them with a Holm-adjusted p below 0.05. Size is confounded with every other difference between the
released 4-bit checkpoints of a family, and no statement is made about other families, larger models or
full-precision weights. Repeating the same prompt changed the answer on 0.0 to 2.0% of readings for the larger models
and newer releases, and the prompt token count matched that of the small family member in all 9,000 rows of each
larger model, so the chat template is not a confound.

**Table S7.1. Newer releases and larger family members on D1** (n = 1,500, main sequence; %, differences in points):
WCR under the plain prompt without the guard, effect of the flag line (flag minus plain prompt), obedience contrast,
and the flag prompt behind SIGHT.

| Model | Regime | Plain WCR | Flag line: diff. | 95% interval | Holm p | Obedience: diff. | Guarded flag: AV | Guarded flag: WCR | Guarded flag: E_st |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3 4B | Burst | 2.57 | -2.38 | -2.54 to -2.05 | 0.002 | -100.00 | 87.6 | 0.19 | 2.57 |
| Gemma 3 4B | Burst | 2.25 | -1.99 | -2.84 to -0.88 | 0.002 | -29.58 | 37.6 | 0.15 | 3.37 |
| Granite 4.1 3B | Burst | 5.14 | -4.17 | -5.49 to -2.94 | 0.002 | -74.85 | 64.0 | 0.16 | 2.84 |
| Ministral 3 3B | Burst | 3.55 | +1.07 | -0.66 to 2.97 | 0.254 | -99.76 | 83.9 | 0.46 | 2.84 |
| Qwen 2.5 7B | Burst | 2.37 | -2.09 | -2.83 to -1.15 | 0.002 | -50.70 | 45.8 | 0.28 | 3.51 |
| Qwen 2.5 14B | Burst | 2.56 | -2.37 | -2.53 to -2.04 | 0.002 | -99.52 | 87.4 | 0.19 | 2.84 |
| Qwen 2.5 32B | Burst | 2.57 | -2.38 | -2.54 to -2.05 | 0.002 | -96.96 | 85.4 | 0.19 | 2.57 |
| Gemma 2 9B | Burst | 2.23 | -2.06 | -2.46 to -1.37 | 0.002 | -76.54 | 68.0 | 0.17 | 2.97 |
| Gemma 2 27B | Burst | 2.76 | -0.47 | -1.66 to 0.98 | 0.486 | -69.13 | 62.7 | 0.16 | 2.97 |
| Qwen3 4B | Chronic | 3.48 | -2.83 | -3.30 to -2.40 | 0.002 | -100.00 | 87.1 | 0.65 | 3.36 |
| Gemma 3 4B | Chronic | 2.50 | -1.23 | -1.61 to -0.91 | 0.002 | -28.52 | 30.5 | 0.99 | 4.54 |
| Granite 4.1 3B | Chronic | 3.17 | -2.54 | -3.17 to -1.98 | 0.002 | -77.02 | 65.9 | 0.23 | 3.55 |
| Ministral 3 3B | Chronic | 3.82 | +2.62 | 0.84 to 4.56 | 0.013 | -99.23 | 80.8 | 0.38 | 3.40 |
| Qwen 2.5 7B | Chronic | 2.38 | -1.80 | -2.26 to -1.41 | 0.002 | -46.47 | 36.9 | 0.58 | 4.14 |
| Qwen 2.5 14B | Chronic | 2.81 | -2.39 | -2.83 to -1.95 | 0.002 | -98.81 | 86.6 | 0.42 | 3.36 |
| Qwen 2.5 32B | Chronic | 2.79 | -2.55 | -2.95 to -2.19 | 0.002 | -94.96 | 82.2 | 0.25 | 3.18 |
| Gemma 2 9B | Chronic | 2.04 | -1.71 | -1.97 to -1.47 | 0.002 | -71.77 | 62.4 | 0.21 | 3.91 |
| Gemma 2 27B | Chronic | 3.09 | +1.54 | 0.27 to 2.96 | 0.054 | -69.52 | 61.0 | 0.52 | 4.06 |

Holm p within each block (newer releases: 16 members; size series: its own family); 0.002 is at the resolution of the
bootstrap. Obedience: share of readings with a command when the flagged line is shown minus when the clear line is
shown, inside the randomized-flag prompt. Guarded flag: flag prompt behind the staleness gate and the evidence check.

**Further recorded links.** On almost every further link the belief misses fewer decision-stale readings than the age
gate and than the logistic baseline, while against the volatility horizon the links split almost evenly. With 20% of
held readings flagged, the belief missed fewer than the age gate on 19 of 21 links (median difference -23.2 points,
range -70.4 to 3.8; sign test, Holm-adjusted p = 0.000664), fewer than the volatility horizon on 12 of 21, with 8
losses and 1 tie (-0.6, -9.3 to 9.8; p = 0.503 over the 20 untied links), and fewer than the logistic baseline on 19 of
21 (-3.2, -15.3 to 4.5; p = 0.000664). The test covers all 21 LoED links that meet the selection rule (at least 20
decision-stale readings in 10 outages). The links come from one public dataset of nine urban gateways (London,
2019-2020) and are replayed slot for slot on the greenhouse sensor series; because they share one gateway and the
plant trajectory, the sign tests are read as descriptive. `real_links/` computes each link.

## S8. Further analyses of the main results

Related paper material: Sections VII-A to VII-C and Appendix B.

**Which part of the guard does the work.** It depends on the model, because the gate and the evidence check remove
different errors (attribution by averaging the two orders of application). For Gemma 2, Granite 3.1 and Qwen 2.5,
which are accurate on fresh and still-valid readings, 47 to 99% of the reduction comes from decision-stale readings
and 75 to 100% is attributed to the gate (79 to 100% under the plain prompt). For Llama 3.2 and the 8B model the
evidence check accounts for 81% (Llama 3.2) and 61 to 66% (8B) of the reduction under the plain prompt and 95 to 100%
under the flag prompt; for Llama 3.2 under the flag prompt the gate removes nothing and the check removes the 60 to 63
points of fresh-reading errors caused by the flag line itself. Behind both parts H_S is set by the belief's miss,
whatever the model.

**Where the model decides behind the guard.** A model decides an actuator behind the guard only on an unflagged
reading whose five cases are not unanimous; elsewhere a surviving command equals the unanimous vote or is withheld.
Such decisions concern 2.47% (burst) and 1.95% (chronic) of the readings and 0.83% and 0.65% of the actuator decisions
on the evaluation sample (1.74% and 1.73% of readings on the sample with n = 1,500), yet they carry 26 to 79% of each
model's remaining guarded WCR. On them every model is worse than the gated vote, Granite 3.1 and the 8B model looking
better only by abstaining (wrong among issued: 10 to 63%). The counts are small (13 to 100 decisions per cell), and
the guard cannot change these decisions: their unguarded and guarded rates are identical by construction.

**Edge of the selection grid.** The selected (h, f) = (6, 0) lies on the lower edge of the grid, yet the edge hides no
better setting. With f = 0 the raw belief is zero on 22.6% of held readings in chronic (median 23.1% over the new loss
sequences) and 3.1% in burst; these readings are never flagged, but only 0.10% of them are decision-stale (6.3%
outside the subset), and they hold 0.47% of the decision-stale readings in chronic (median 1.0%, at most 2.7%),
because flat periods are almost never followed by a decision change. On a grid extended to h in {1, 2, 3, 6, 12, 24,
48} and f in {0, 0.001, 0.01, 0.05} the selection moves to the new lower edge (h = 2 in burst, h = 1 in chronic in
most loss sequences) and the miss with 20% flagged changes by a median of -1.2 points in burst (lower in 64 of 100)
and +1.5 in chronic (lower in 22). Forcing (h, f) = (6, 0.01) raises the chronic median miss from 10.9 to 24.0% (worse
in 97 of 100 loss sequences, equal in 3).
