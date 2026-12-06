# Fixed readings (Sections VI-VIII), filled from the outputs

Medians over realizations: anchors over the 30 fresh realizations (seeds 20261118-20261147; the published realization is a marked row), sweep cells over the 30 sweep seeds.

## S1

With the actuators behind a Class A device at the sensor node, a command could reach them after 81.93% of slots in burst and 19.93% in chronic; the state error was 4.19% (5-NN vote) and 3.65% (tree) in burst and 5.86% and 5.37% in chronic, against 0.01% and 0.01% for a tree on the node, and against 3.32% / 2.90% (burst) and 2.97% / 2.45% (chronic) for the vote and the tree behind the gate with actuators at the controller site. The downlink was erased with the uplink's probability, which is conservative for a gateway transmitter.

## S2

S2.1 Over 57 Gilbert-Elliott channels with near-total loss in the bad state (stationary loss 5 to 95%, mean bad-state sojourn 1 to 100 slots), 6 with 60% loss in the bad state (stationary loss 30 and 45%, sojourn 5 to 100 slots) and 9 memoryless channels (5 to 95%), 30 realizations each, decision-stale readings were a median of 0.15% to 21.03% of slots across channels; they exceeded 1% of slots in 51 of 72 channels and 5% in 19.

S2.2 The belief gate met the pre-declared usefulness criterion in 46 of 72 channels: family O: O(0.10, 50), O(0.10, 100), O(0.20, 5), O(0.20, 10), O(0.20, 20), O(0.20, 50), O(0.20, 100), O(0.30, 2), O(0.30, 3), O(0.30, 5), O(0.30, 10), O(0.30, 20), O(0.30, 50), O(0.30, 100), O(0.45, 1), O(0.45, 2), O(0.45, 3), O(0.45, 5), O(0.45, 10), O(0.45, 20), O(0.45, 50), O(0.45, 100), O(0.60, 2), O(0.60, 3), O(0.60, 5), O(0.60, 10), O(0.60, 20), O(0.60, 50), O(0.80, 5), O(0.80, 10), O(0.80, 20), O(0.90, 20), O(0.90, 50), O(0.95, 50); family P: P(0.30, 5), P(0.30, 20), P(0.30, 100), P(0.45, 5), P(0.45, 20), P(0.45, 100); family M: 30%, 45%, 60%, 80%, 90%, 95%. At c = 0.10 / 0.03, each with its own cost ratio, it was met in 40 / 48 channels. The burst anchor met it, the chronic anchor met it.

S2.3 The belief ranked decision-stale readings better than the age in 55 channels and the age better than the belief in 0 channels (lower miss with 20% of held readings flagged in at least 24 of 30 realizations). Against E2 the belief ranked better in 38 channels and E2 better in 0; against the logistic regression E7, 36 and 0.

S2.4 Where decision-stale readings exceeded 1% of slots, the belief gate kept a median 3.11 to 52.83 points more readings actionable than withholding every held reading, and the gated vote issued 0.05 to 1.35 points more wrong commands than under that rule. Selectivity: The gate flagged more than half of the held readings in 24 of these channels, where it is close to withholding every held reading.

Consistency: the wording presumes "more readings actionable" presumes that every per-cell median availability gain is >= 0; measured: smallest median gain +3.11 points; holds.

Consistency: the wording presumes "more wrong commands" presumes that every per-cell median of HAR(gated vote) - HAR(vote behind flag-all-held) is >= 0; measured: smallest median difference +0.05 points; holds.

S2.5 In every channel the hold-state error of the gated tree differed from the decision-stale share by at most 0.01 points: the gate changes issued commands, not the plant state.

Consistency: the wording presumes "not the plant state" presumes e <= 0.50 points and a median change of the tree's state error by the gate of at most 0.50 points in every channel; measured: e = 0.01 points, largest |median change by the gate| = 0.01 points (channels above 0.50: none); holds.

S2.6 (additional results) The channels nearest to chronic, O(0.60, 2), O(0.60, 3) and M(0.60) in loss rate and mean loss run and P(0.45, 100) in bad-state loss and sojourn, gave decision-stale shares of 2.42%, 2.85%, 2.66% and 1.96% and paired belief-minus-age differences in miss of -60.82, -55.97, -58.89, -59.47 points, against 2.48% and -59.06 points on the chronic anchor with the same seeds.

S2.7 The calibration check triggered its single refit in 8 of 2,220 realizations (O(0.95, 50): 3, M(0.90): 1, M(0.95): 4); 0 builds failed (none), and 0 cells had fewer than 24 detector-evaluable realizations (none).

S2.8 The sweep replays one greenhouse open loop at five-minute sampling; it characterizes the channel dependence of the findings, not other plants. Each realization refits the estimator on its own delivered history, so high-loss cells also have a thinner knowledge base (median 1,122 to 21,629 delivered knowledge-base readings).

## S3

### A-burst

S3.0 Transmitter-side remedies lowered the state error from 2.90% (no remedy) to 1.10% (B-conf7, feasible at SF <= 10); no receiver-side gate lowers it (the gated tree's state error differed from the ungated tree's by 0.00 points).

Consistency: the wording presumes "lowered" presumes that the best remedy's state error is below the no-remedy state error; measured: 1.10% against 2.90%; holds.

S3.1 On A-burst, B-rep2 (feasible at SF <= 12) raised the delivery ratio from 83.31% to 84.82% and lowered decision-stale readings from 2.90% to 2.15% of slots, at 2.00 times the uplink airtime (29.6 s per day at SF7, 759.7 s at SF12, 87.9% of a 1% duty cycle at SF12).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 83.31% -> 84.82%, decision-stale 2.90% -> 2.15%; holds.

S3.2 Once B-rep2 (feasible at SF <= 12) is used, the gate still removes 2.06 points of wrong commands (tree 2.15% -> 0.11%) at 9.63 points of availability, so the two remedies are complementary on this channel.

Consistency: the wording presumes "still removes" presumes a positive median of removed wrong commands; measured: +2.06 points; holds.

S3.2 (reported row) B-rep2 (feasible at SF <= 12) alone issued 2.15% wrong commands at 100% availability, against 0.09% at 88.62% availability for the belief gate without a remedy.

S3.3 With B-rep2 (feasible at SF <= 12) and the belief gate together, the tree issued 0.11% wrong commands at 90.37% availability with a state error of 2.15%; the vote 0.54% at 90.37% availability with a state error of 2.71%.

S3.1 On A-burst, B-rep3 (feasible at SF <= 11) raised the delivery ratio from 83.31% to 85.07% and lowered decision-stale readings from 2.90% to 1.94% of slots, at 3.00 times the uplink airtime (44.5 s per day at SF7, not feasible at SF12, 74.1% of a 1% duty cycle at SF11).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 83.31% -> 85.07%, decision-stale 2.90% -> 1.94%; holds.

S3.2 Once B-rep3 (feasible at SF <= 11) is used, the gate still removes 1.83 points of wrong commands (tree 1.94% -> 0.11%) at 8.57 points of availability, so the two remedies are complementary on this channel.

Consistency: the wording presumes "still removes" presumes a positive median of removed wrong commands; measured: +1.83 points; holds.

S3.2 (reported row) B-rep3 (feasible at SF <= 11) alone issued 1.94% wrong commands at 100% availability, against 0.09% at 88.62% availability for the belief gate without a remedy.

S3.3 With B-rep3 (feasible at SF <= 11) and the belief gate together, the tree issued 0.11% wrong commands at 91.43% availability with a state error of 1.94%; the vote 0.56% at 91.43% availability with a state error of 2.42%.

S3.1 On A-burst, B-chg2 (feasible at SF <= 12) raised the delivery ratio from 83.31% to 83.35% and lowered decision-stale readings from 2.90% to 2.75% of slots, at 1.06 times the uplink airtime (15.7 s per day at SF7, 402.8 s at SF12, 46.6% of a 1% duty cycle at SF12).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 83.31% -> 83.35%, decision-stale 2.90% -> 2.75%; holds.

S3.2 Once B-chg2 (feasible at SF <= 12) is used, the gate removes 2.60 points of wrong commands at 11.27 points of availability; its value is confined to links where B-chg2 is not feasible (SF > 12) or not available.

Consistency: the wording presumes "removes" presumes a median of removed wrong commands >= 0; measured: +2.60 points; holds.

S3.2 (reported row) B-chg2 (feasible at SF <= 12) alone issued 2.76% wrong commands at 100% availability, against 0.09% at 88.62% availability for the belief gate without a remedy.

S3.3 With B-chg2 (feasible at SF <= 12) and the belief gate together, the tree issued 0.09% wrong commands at 88.73% availability with a state error of 2.76%; the vote 0.52% at 88.73% availability with a state error of 3.27%.

S3.1 On A-burst, B-chg3 (feasible at SF <= 11) raised the delivery ratio from 83.31% to 83.36% and lowered decision-stale readings from 2.90% to 2.75% of slots, at 1.12 times the uplink airtime (16.6 s per day at SF7, not feasible at SF12, 27.7% of a 1% duty cycle at SF11).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 83.31% -> 83.36%, decision-stale 2.90% -> 2.75%; holds.

S3.2 Once B-chg3 (feasible at SF <= 11) is used, the gate removes 2.60 points of wrong commands at 11.27 points of availability; its value is confined to links where B-chg3 is not feasible (SF > 11) or not available.

Consistency: the wording presumes "removes" presumes a median of removed wrong commands >= 0; measured: +2.60 points; holds.

S3.2 (reported row) B-chg3 (feasible at SF <= 11) alone issued 2.76% wrong commands at 100% availability, against 0.09% at 88.62% availability for the belief gate without a remedy.

S3.3 With B-chg3 (feasible at SF <= 11) and the belief gate together, the tree issued 0.09% wrong commands at 88.73% availability with a state error of 2.76%; the vote 0.53% at 88.73% availability with a state error of 3.26%.

S3.1 On A-burst, B-conf2 (feasible at SF <= 11) raised the delivery ratio from 83.31% to 85.07% and lowered decision-stale readings from 2.90% to 1.94% of slots, at 1.35 times the uplink airtime (20.0 s per day at SF7, not feasible at SF12, 33.3% of a 1% duty cycle at SF11).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 83.31% -> 85.07%, decision-stale 2.90% -> 1.94%; holds.

S3.2 Once B-conf2 (feasible at SF <= 11) is used, the gate still removes 1.83 points of wrong commands (tree 1.94% -> 0.11%) at 8.57 points of availability, so the two remedies are complementary on this channel.

Consistency: the wording presumes "still removes" presumes a positive median of removed wrong commands; measured: +1.83 points; holds.

S3.2 (reported row) B-conf2 (feasible at SF <= 11) alone issued 1.94% wrong commands at 100% availability, against 0.09% at 88.62% availability for the belief gate without a remedy.

S3.3 With B-conf2 (feasible at SF <= 11) and the belief gate together, the tree issued 0.11% wrong commands at 91.43% availability with a state error of 1.94%; the vote 0.56% at 91.43% availability with a state error of 2.42%.

S3.1 On A-burst, B-conf7 (feasible at SF <= 10) raised the delivery ratio from 83.31% to 86.12% and lowered decision-stale readings from 2.90% to 1.10% of slots, at 2.15 times the uplink airtime (31.9 s per day at SF7, not feasible at SF12, 23.7% of a 1% duty cycle at SF10).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 83.31% -> 86.12%, decision-stale 2.90% -> 1.10%; holds.

S3.2 Once B-conf7 (feasible at SF <= 10) is used, the gate still removes 1.04 points of wrong commands (tree 1.10% -> 0.09%) at 5.53 points of availability, so the two remedies are complementary on this channel.

Consistency: the wording presumes "still removes" presumes a positive median of removed wrong commands; measured: +1.04 points; holds.

S3.2 (reported row) B-conf7 (feasible at SF <= 10) alone issued 1.10% wrong commands at 100% availability, against 0.09% at 88.62% availability for the belief gate without a remedy.

S3.3 With B-conf7 (feasible at SF <= 10) and the belief gate together, the tree issued 0.09% wrong commands at 94.47% availability with a state error of 1.10%; the vote 0.52% at 94.47% availability with a state error of 1.52%.

S3.3 On A-burst the systems not dominated on wrong commands, state error, availability and airtime were no remedy (feasible at SF <= 12) / ungated tree, no remedy (feasible at SF <= 12) / gated tree, B-rep2 (feasible at SF <= 12) / gated tree, B-chg2 (feasible at SF <= 12) / ungated tree, B-chg2 (feasible at SF <= 12) / gated tree, B-chg3 (feasible at SF <= 11) / ungated tree, B-chg3 (feasible at SF <= 11) / gated tree, B-conf2 (feasible at SF <= 11) / ungated tree, B-conf2 (feasible at SF <= 11) / gated tree, B-conf7 (feasible at SF <= 10) / ungated tree, B-conf7 (feasible at SF <= 10) / gated tree.

S3.6 (additional results) Sending the decision only when it changes (three copies, hourly heartbeat; feasible at SF <= 11) used 25.0% of the airtime of one token frame per slot and left the copied decision wrong on 3.80% of slots, against 2.90% with one token frame per slot.

### A-chronic

S3.0 Transmitter-side remedies lowered the state error from 2.44% (no remedy) to 0.05% (B-conf7, feasible at SF <= 10); no receiver-side gate lowers it (the gated tree's state error differed from the ungated tree's by 0.00 points).

Consistency: the wording presumes "lowered" presumes that the best remedy's state error is below the no-remedy state error; measured: 0.05% against 2.44%; holds.

S3.1 On A-chronic, B-rep2 (feasible at SF <= 12) raised the delivery ratio from 42.94% to 65.88% and lowered decision-stale readings from 2.43% to 1.20% of slots, at 2.00 times the uplink airtime (29.6 s per day at SF7, 759.7 s at SF12, 87.9% of a 1% duty cycle at SF12).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 42.94% -> 65.88%, decision-stale 2.43% -> 1.20%; holds.

S3.2 Once B-rep2 (feasible at SF <= 12) is used, the gate still removes 1.12 points of wrong commands (tree 1.20% -> 0.09%) at 6.97 points of availability, so the two remedies are complementary on this channel.

Consistency: the wording presumes "still removes" presumes a positive median of removed wrong commands; measured: +1.12 points; holds.

S3.2 (reported row) B-rep2 (feasible at SF <= 12) alone issued 1.20% wrong commands at 100% availability, against 0.20% at 85.94% availability for the belief gate without a remedy.

S3.3 With B-rep2 (feasible at SF <= 12) and the belief gate together, the tree issued 0.09% wrong commands at 93.03% availability with a state error of 1.20%; the vote 0.43% at 93.03% availability with a state error of 1.56%.

S3.1 On A-chronic, B-rep3 (feasible at SF <= 11) raised the delivery ratio from 42.94% to 79.48% and lowered decision-stale readings from 2.43% to 0.68% of slots, at 3.00 times the uplink airtime (44.5 s per day at SF7, not feasible at SF12, 74.1% of a 1% duty cycle at SF11).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 42.94% -> 79.48%, decision-stale 2.43% -> 0.68%; holds.

S3.2 Once B-rep3 (feasible at SF <= 11) is used, the gate still removes 0.63 points of wrong commands (tree 0.69% -> 0.05%) at 3.84 points of availability, so the two remedies are complementary on this channel.

Consistency: the wording presumes "still removes" presumes a positive median of removed wrong commands; measured: +0.63 points; holds.

S3.2 (reported row) B-rep3 (feasible at SF <= 11) alone issued 0.69% wrong commands at 100% availability, against 0.20% at 85.94% availability for the belief gate without a remedy.

S3.3 With B-rep3 (feasible at SF <= 11) and the belief gate together, the tree issued 0.05% wrong commands at 96.16% availability with a state error of 0.69%; the vote 0.44% at 96.16% availability with a state error of 1.07%.

S3.1 On A-chronic, B-chg2 (feasible at SF <= 12) raised the delivery ratio from 42.94% to 43.73% and lowered decision-stale readings from 2.43% to 1.63% of slots, at 1.06 times the uplink airtime (15.7 s per day at SF7, 402.8 s at SF12, 46.6% of a 1% duty cycle at SF12).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 42.94% -> 43.73%, decision-stale 2.43% -> 1.63%; holds.

S3.2 Once B-chg2 (feasible at SF <= 12) is used, the gate removes 1.56 points of wrong commands at 14.66 points of availability; its value is confined to links where B-chg2 is not feasible (SF > 12) or not available.

Consistency: the wording presumes "removes" presumes a median of removed wrong commands >= 0; measured: +1.56 points; holds.

S3.2 (reported row) B-chg2 (feasible at SF <= 12) alone issued 1.64% wrong commands at 100% availability, against 0.20% at 85.94% availability for the belief gate without a remedy.

S3.3 With B-chg2 (feasible at SF <= 12) and the belief gate together, the tree issued 0.11% wrong commands at 85.34% availability with a state error of 1.64%; the vote 0.47% at 85.34% availability with a state error of 1.98%.

S3.1 On A-chronic, B-chg3 (feasible at SF <= 11) raised the delivery ratio from 42.94% to 44.15% and lowered decision-stale readings from 2.43% to 1.01% of slots, at 1.12 times the uplink airtime (16.6 s per day at SF7, not feasible at SF12, 27.7% of a 1% duty cycle at SF11).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 42.94% -> 44.15%, decision-stale 2.43% -> 1.01%; holds.

S3.2 Once B-chg3 (feasible at SF <= 11) is used, the gate removes 0.98 points of wrong commands at 14.91 points of availability; its value is confined to links where B-chg3 is not feasible (SF > 11) or not available.

Consistency: the wording presumes "removes" presumes a median of removed wrong commands >= 0; measured: +0.98 points; holds.

S3.2 (reported row) B-chg3 (feasible at SF <= 11) alone issued 1.02% wrong commands at 100% availability, against 0.20% at 85.94% availability for the belief gate without a remedy.

S3.3 With B-chg3 (feasible at SF <= 11) and the belief gate together, the tree issued 0.07% wrong commands at 85.09% availability with a state error of 1.02%; the vote 0.46% at 85.09% availability with a state error of 1.43%.

S3.1 On A-chronic, B-conf2 (feasible at SF <= 11) raised the delivery ratio from 42.94% to 79.48% and lowered decision-stale readings from 2.43% to 0.68% of slots, at 2.47 times the uplink airtime (36.6 s per day at SF7, not feasible at SF12, 61.0% of a 1% duty cycle at SF11).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 42.94% -> 79.48%, decision-stale 2.43% -> 0.68%; holds.

S3.2 Once B-conf2 (feasible at SF <= 11) is used, the gate still removes 0.63 points of wrong commands (tree 0.69% -> 0.05%) at 3.84 points of availability, so the two remedies are complementary on this channel.

Consistency: the wording presumes "still removes" presumes a positive median of removed wrong commands; measured: +0.63 points; holds.

S3.2 (reported row) B-conf2 (feasible at SF <= 11) alone issued 0.69% wrong commands at 100% availability, against 0.20% at 85.94% availability for the belief gate without a remedy.

S3.3 With B-conf2 (feasible at SF <= 11) and the belief gate together, the tree issued 0.05% wrong commands at 96.16% availability with a state error of 0.69%; the vote 0.44% at 96.16% availability with a state error of 1.07%.

S3.1 On A-chronic, B-conf7 (feasible at SF <= 10) raised the delivery ratio from 42.94% to 98.42% and lowered decision-stale readings from 2.43% to 0.05% of slots, at 4.52 times the uplink airtime (67.0 s per day at SF7, not feasible at SF12, 49.7% of a 1% duty cycle at SF10).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 42.94% -> 98.42%, decision-stale 2.43% -> 0.05%; holds.

S3.2 Once B-conf7 (feasible at SF <= 10) is used, the gate still removes 0.04 points of wrong commands (tree 0.05% -> 0.01%) at 0.28 points of availability, so the two remedies are complementary on this channel.

Consistency: the wording presumes "still removes" presumes a positive median of removed wrong commands; measured: +0.04 points; holds.

S3.2 (reported row) B-conf7 (feasible at SF <= 10) alone issued 0.05% wrong commands at 100% availability, against 0.20% at 85.94% availability for the belief gate without a remedy.

S3.3 With B-conf7 (feasible at SF <= 10) and the belief gate together, the tree issued 0.01% wrong commands at 99.72% availability with a state error of 0.05%; the vote 0.47% at 99.72% availability with a state error of 0.51%.

S3.3 On A-chronic the systems not dominated on wrong commands, state error, availability and airtime were no remedy (feasible at SF <= 12) / ungated tree, no remedy (feasible at SF <= 12) / gated tree, B-rep2 (feasible at SF <= 12) / gated tree, B-chg2 (feasible at SF <= 12) / ungated tree, B-chg2 (feasible at SF <= 12) / gated tree, B-chg3 (feasible at SF <= 11) / ungated tree, B-chg3 (feasible at SF <= 11) / gated tree, B-conf2 (feasible at SF <= 11) / ungated tree, B-conf2 (feasible at SF <= 11) / gated tree, B-conf7 (feasible at SF <= 10) / ungated tree, B-conf7 (feasible at SF <= 10) / gated tree.

S3.6 (additional results) Sending the decision only when it changes (three copies, hourly heartbeat; feasible at SF <= 11) used 25.0% of the airtime of one token frame per slot and left the copied decision wrong on 4.55% of slots, against 2.44% with one token frame per slot.

### M(0.30)

S3.0 Transmitter-side remedies lowered the state error from 1.07% (no remedy) to 0.01% (B-conf7, feasible at SF <= 10); no receiver-side gate lowers it (the gated tree's state error differed from the ungated tree's by 0.00 points).

Consistency: the wording presumes "lowered" presumes that the best remedy's state error is below the no-remedy state error; measured: 0.01% against 1.07%; holds.

S3.1 On M(0.30), B-rep2 (feasible at SF <= 12) raised the delivery ratio from 70.03% to 90.97% and lowered decision-stale readings from 1.06% to 0.30% of slots, at 2.00 times the uplink airtime (29.6 s per day at SF7, 759.7 s at SF12, 87.9% of a 1% duty cycle at SF12).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 70.03% -> 90.97%, decision-stale 1.06% -> 0.30%; holds.

S3.2 Once B-rep2 (feasible at SF <= 12) is used, the gate still removes 0.28 points of wrong commands (tree 0.31% -> 0.03%) at 1.65 points of availability, so the two remedies are complementary on this channel.

Consistency: the wording presumes "still removes" presumes a positive median of removed wrong commands; measured: +0.28 points; holds.

S3.2 (reported row) B-rep2 (feasible at SF <= 12) alone issued 0.31% wrong commands at 100% availability, against 0.06% at 94.07% availability for the belief gate without a remedy.

S3.3 With B-rep2 (feasible at SF <= 12) and the belief gate together, the tree issued 0.03% wrong commands at 98.35% availability with a state error of 0.31%; the vote 0.45% at 98.35% availability with a state error of 0.74%.

S3.1 On M(0.30), B-rep3 (feasible at SF <= 11) raised the delivery ratio from 70.03% to 97.26% and lowered decision-stale readings from 1.06% to 0.08% of slots, at 3.00 times the uplink airtime (44.5 s per day at SF7, not feasible at SF12, 74.1% of a 1% duty cycle at SF11).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 70.03% -> 97.26%, decision-stale 1.06% -> 0.08%; holds.

S3.2 Once B-rep3 (feasible at SF <= 11) is used, the gate still removes 0.08 points of wrong commands (tree 0.09% -> 0.01%) at 0.48 points of availability, so the two remedies are complementary on this channel.

Consistency: the wording presumes "still removes" presumes a positive median of removed wrong commands; measured: +0.08 points; holds.

S3.2 (reported row) B-rep3 (feasible at SF <= 11) alone issued 0.09% wrong commands at 100% availability, against 0.06% at 94.07% availability for the belief gate without a remedy.

S3.3 With B-rep3 (feasible at SF <= 11) and the belief gate together, the tree issued 0.01% wrong commands at 99.52% availability with a state error of 0.09%; the vote 0.47% at 99.52% availability with a state error of 0.55%.

S3.1 On M(0.30), B-chg2 (feasible at SF <= 12) raised the delivery ratio from 70.03% to 70.71% and lowered decision-stale readings from 1.06% to 0.35% of slots, at 1.06 times the uplink airtime (15.7 s per day at SF7, 402.8 s at SF12, 46.6% of a 1% duty cycle at SF12).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 70.03% -> 70.71%, decision-stale 1.06% -> 0.35%; holds.

S3.2 Once B-chg2 (feasible at SF <= 12) is used, the gate still removes 0.33 points of wrong commands (tree 0.36% -> 0.02%) at 5.55 points of availability, so the two remedies are complementary on this channel.

Consistency: the wording presumes "still removes" presumes a positive median of removed wrong commands; measured: +0.33 points; holds.

S3.2 (reported row) B-chg2 (feasible at SF <= 12) alone issued 0.36% wrong commands at 100% availability, against 0.06% at 94.07% availability for the belief gate without a remedy.

S3.3 With B-chg2 (feasible at SF <= 12) and the belief gate together, the tree issued 0.02% wrong commands at 94.45% availability with a state error of 0.36%; the vote 0.42% at 94.45% availability with a state error of 0.77%.

S3.1 On M(0.30), B-chg3 (feasible at SF <= 11) raised the delivery ratio from 70.03% to 70.91% and lowered decision-stale readings from 1.06% to 0.10% of slots, at 1.12 times the uplink airtime (16.6 s per day at SF7, not feasible at SF12, 27.7% of a 1% duty cycle at SF11).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 70.03% -> 70.91%, decision-stale 1.06% -> 0.10%; holds.

S3.2 Once B-chg3 (feasible at SF <= 11) is used, the gate still removes 0.09 points of wrong commands (tree 0.11% -> 0.01%) at 5.43 points of availability, so the two remedies are complementary on this channel.

Consistency: the wording presumes "still removes" presumes a positive median of removed wrong commands; measured: +0.09 points; holds.

S3.2 (reported row) B-chg3 (feasible at SF <= 11) alone issued 0.11% wrong commands at 100% availability, against 0.06% at 94.07% availability for the belief gate without a remedy.

S3.3 With B-chg3 (feasible at SF <= 11) and the belief gate together, the tree issued 0.01% wrong commands at 94.57% availability with a state error of 0.11%; the vote 0.42% at 94.57% availability with a state error of 0.52%.

S3.1 On M(0.30), B-conf2 (feasible at SF <= 11) raised the delivery ratio from 70.03% to 97.26% and lowered decision-stale readings from 1.06% to 0.08% of slots, at 1.77 times the uplink airtime (26.2 s per day at SF7, not feasible at SF12, 43.7% of a 1% duty cycle at SF11).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 70.03% -> 97.26%, decision-stale 1.06% -> 0.08%; holds.

S3.2 Once B-conf2 (feasible at SF <= 11) is used, the gate still removes 0.08 points of wrong commands (tree 0.09% -> 0.01%) at 0.48 points of availability, so the two remedies are complementary on this channel.

Consistency: the wording presumes "still removes" presumes a positive median of removed wrong commands; measured: +0.08 points; holds.

S3.2 (reported row) B-conf2 (feasible at SF <= 11) alone issued 0.09% wrong commands at 100% availability, against 0.06% at 94.07% availability for the belief gate without a remedy.

S3.3 With B-conf2 (feasible at SF <= 11) and the belief gate together, the tree issued 0.01% wrong commands at 99.52% availability with a state error of 0.09%; the vote 0.47% at 99.52% availability with a state error of 0.55%.

S3.1 On M(0.30), B-conf7 (feasible at SF <= 10) raised the delivery ratio from 70.03% to 99.99% and lowered decision-stale readings from 1.06% to 0.00% of slots, at 2.03 times the uplink airtime (30.1 s per day at SF7, not feasible at SF12, 22.3% of a 1% duty cycle at SF10).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 70.03% -> 99.99%, decision-stale 1.06% -> 0.00%; holds.

S3.2 Once B-conf7 (feasible at SF <= 10) is used, the gate removes 0.00 points of wrong commands at 0.00 points of availability; its value is confined to links where B-conf7 is not feasible (SF > 10) or not available.

Consistency: the wording presumes "removes" presumes a median of removed wrong commands >= 0; measured: +0.00 points; holds.

S3.2 (reported row) B-conf7 (feasible at SF <= 10) alone issued 0.01% wrong commands at 100% availability, against 0.06% at 94.07% availability for the belief gate without a remedy.

S3.3 With B-conf7 (feasible at SF <= 10) and the belief gate together, the tree issued 0.01% wrong commands at 100.00% availability with a state error of 0.01%; the vote 0.47% at 100.00% availability with a state error of 0.47%.

S3.3 On M(0.30) the systems not dominated on wrong commands, state error, availability and airtime were no remedy (feasible at SF <= 12) / ungated tree, no remedy (feasible at SF <= 12) / gated tree, B-chg2 (feasible at SF <= 12) / ungated tree, B-chg2 (feasible at SF <= 12) / gated tree, B-chg3 (feasible at SF <= 11) / ungated tree, B-chg3 (feasible at SF <= 11) / gated tree, B-conf2 (feasible at SF <= 11) / ungated tree, B-conf2 (feasible at SF <= 11) / gated tree, B-conf7 (feasible at SF <= 10) / ungated tree, B-conf7 (feasible at SF <= 10) / gated tree.

S3.6 (additional results) Sending the decision only when it changes (three copies, hourly heartbeat; feasible at SF <= 11) used 25.0% of the airtime of one token frame per slot and left the copied decision wrong on 0.56% of slots, against 1.07% with one token frame per slot.

### M(0.60)

S3.0 Transmitter-side remedies lowered the state error from 2.67% (no remedy) to 0.05% (B-conf7, feasible at SF <= 10); no receiver-side gate lowers it (the gated tree's state error differed from the ungated tree's by 0.00 points).

Consistency: the wording presumes "lowered" presumes that the best remedy's state error is below the no-remedy state error; measured: 0.05% against 2.67%; holds.

S3.1 On M(0.60), B-rep2 (feasible at SF <= 12) raised the delivery ratio from 39.95% to 63.91% and lowered decision-stale readings from 2.66% to 1.34% of slots, at 2.00 times the uplink airtime (29.6 s per day at SF7, 759.7 s at SF12, 87.9% of a 1% duty cycle at SF12).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 39.95% -> 63.91%, decision-stale 2.66% -> 1.34%; holds.

S3.2 Once B-rep2 (feasible at SF <= 12) is used, the gate still removes 1.26 points of wrong commands (tree 1.34% -> 0.09%) at 7.49 points of availability, so the two remedies are complementary on this channel.

Consistency: the wording presumes "still removes" presumes a positive median of removed wrong commands; measured: +1.26 points; holds.

S3.2 (reported row) B-rep2 (feasible at SF <= 12) alone issued 1.34% wrong commands at 100% availability, against 0.17% at 84.73% availability for the belief gate without a remedy.

S3.3 With B-rep2 (feasible at SF <= 12) and the belief gate together, the tree issued 0.09% wrong commands at 92.51% availability with a state error of 1.34%; the vote 0.42% at 92.51% availability with a state error of 1.66%.

S3.1 On M(0.60), B-rep3 (feasible at SF <= 11) raised the delivery ratio from 39.95% to 78.32% and lowered decision-stale readings from 2.66% to 0.78% of slots, at 3.00 times the uplink airtime (44.5 s per day at SF7, not feasible at SF12, 74.1% of a 1% duty cycle at SF11).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 39.95% -> 78.32%, decision-stale 2.66% -> 0.78%; holds.

S3.2 Once B-rep3 (feasible at SF <= 11) is used, the gate still removes 0.73 points of wrong commands (tree 0.79% -> 0.05%) at 4.08 points of availability, so the two remedies are complementary on this channel.

Consistency: the wording presumes "still removes" presumes a positive median of removed wrong commands; measured: +0.73 points; holds.

S3.2 (reported row) B-rep3 (feasible at SF <= 11) alone issued 0.79% wrong commands at 100% availability, against 0.17% at 84.73% availability for the belief gate without a remedy.

S3.3 With B-rep3 (feasible at SF <= 11) and the belief gate together, the tree issued 0.05% wrong commands at 95.92% availability with a state error of 0.79%; the vote 0.43% at 95.92% availability with a state error of 1.17%.

S3.1 On M(0.60), B-chg2 (feasible at SF <= 12) raised the delivery ratio from 39.95% to 40.68% and lowered decision-stale readings from 2.66% to 1.74% of slots, at 1.06 times the uplink airtime (15.7 s per day at SF7, 402.8 s at SF12, 46.6% of a 1% duty cycle at SF12).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 39.95% -> 40.68%, decision-stale 2.66% -> 1.74%; holds.

S3.2 Once B-chg2 (feasible at SF <= 12) is used, the gate removes 1.65 points of wrong commands at 16.04 points of availability; its value is confined to links where B-chg2 is not feasible (SF > 12) or not available.

Consistency: the wording presumes "removes" presumes a median of removed wrong commands >= 0; measured: +1.65 points; holds.

S3.2 (reported row) B-chg2 (feasible at SF <= 12) alone issued 1.75% wrong commands at 100% availability, against 0.17% at 84.73% availability for the belief gate without a remedy.

S3.3 With B-chg2 (feasible at SF <= 12) and the belief gate together, the tree issued 0.08% wrong commands at 83.96% availability with a state error of 1.75%; the vote 0.41% at 83.96% availability with a state error of 2.12%.

S3.1 On M(0.60), B-chg3 (feasible at SF <= 11) raised the delivery ratio from 39.95% to 41.22% and lowered decision-stale readings from 2.66% to 1.20% of slots, at 1.12 times the uplink airtime (16.6 s per day at SF7, not feasible at SF12, 27.7% of a 1% duty cycle at SF11).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 39.95% -> 41.22%, decision-stale 2.66% -> 1.20%; holds.

S3.2 Once B-chg3 (feasible at SF <= 11) is used, the gate removes 1.15 points of wrong commands at 16.48 points of availability; its value is confined to links where B-chg3 is not feasible (SF > 11) or not available.

Consistency: the wording presumes "removes" presumes a median of removed wrong commands >= 0; measured: +1.15 points; holds.

S3.2 (reported row) B-chg3 (feasible at SF <= 11) alone issued 1.21% wrong commands at 100% availability, against 0.17% at 84.73% availability for the belief gate without a remedy.

S3.3 With B-chg3 (feasible at SF <= 11) and the belief gate together, the tree issued 0.05% wrong commands at 83.52% availability with a state error of 1.20%; the vote 0.40% at 83.52% availability with a state error of 1.57%.

S3.1 On M(0.60), B-conf2 (feasible at SF <= 11) raised the delivery ratio from 39.95% to 78.32% and lowered decision-stale readings from 2.66% to 0.78% of slots, at 2.55 times the uplink airtime (37.7 s per day at SF7, not feasible at SF12, 62.9% of a 1% duty cycle at SF11).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 39.95% -> 78.32%, decision-stale 2.66% -> 0.78%; holds.

S3.2 Once B-conf2 (feasible at SF <= 11) is used, the gate still removes 0.73 points of wrong commands (tree 0.79% -> 0.05%) at 4.08 points of availability, so the two remedies are complementary on this channel.

Consistency: the wording presumes "still removes" presumes a positive median of removed wrong commands; measured: +0.73 points; holds.

S3.2 (reported row) B-conf2 (feasible at SF <= 11) alone issued 0.79% wrong commands at 100% availability, against 0.17% at 84.73% availability for the belief gate without a remedy.

S3.3 With B-conf2 (feasible at SF <= 11) and the belief gate together, the tree issued 0.05% wrong commands at 95.92% availability with a state error of 0.79%; the vote 0.43% at 95.92% availability with a state error of 1.17%.

S3.1 On M(0.60), B-conf7 (feasible at SF <= 10) raised the delivery ratio from 39.95% to 98.34% and lowered decision-stale readings from 2.66% to 0.04% of slots, at 4.70 times the uplink airtime (69.6 s per day at SF7, not feasible at SF12, 51.6% of a 1% duty cycle at SF10).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 39.95% -> 98.34%, decision-stale 2.66% -> 0.04%; holds.

S3.2 Once B-conf7 (feasible at SF <= 10) is used, the gate still removes 0.04 points of wrong commands (tree 0.05% -> 0.01%) at 0.29 points of availability, so the two remedies are complementary on this channel.

Consistency: the wording presumes "still removes" presumes a positive median of removed wrong commands; measured: +0.04 points; holds.

S3.2 (reported row) B-conf7 (feasible at SF <= 10) alone issued 0.05% wrong commands at 100% availability, against 0.17% at 84.73% availability for the belief gate without a remedy.

S3.3 With B-conf7 (feasible at SF <= 10) and the belief gate together, the tree issued 0.01% wrong commands at 99.71% availability with a state error of 0.05%; the vote 0.47% at 99.71% availability with a state error of 0.51%.

S3.3 On M(0.60) the systems not dominated on wrong commands, state error, availability and airtime were no remedy (feasible at SF <= 12) / ungated tree, no remedy (feasible at SF <= 12) / gated tree, B-rep2 (feasible at SF <= 12) / gated tree, B-chg2 (feasible at SF <= 12) / ungated tree, B-chg2 (feasible at SF <= 12) / gated tree, B-chg3 (feasible at SF <= 11) / ungated tree, B-chg3 (feasible at SF <= 11) / gated tree, B-conf2 (feasible at SF <= 11) / ungated tree, B-conf2 (feasible at SF <= 11) / gated tree, B-conf7 (feasible at SF <= 10) / ungated tree, B-conf7 (feasible at SF <= 10) / gated tree.

S3.6 (additional results) Sending the decision only when it changes (three copies, hourly heartbeat; feasible at SF <= 11) used 25.0% of the airtime of one token frame per slot and left the copied decision wrong on 5.39% of slots, against 2.67% with one token frame per slot.

### M(0.80)

S3.0 Transmitter-side remedies lowered the state error from 4.86% (no remedy) to 0.56% (B-conf7, feasible at SF <= 10); no receiver-side gate lowers it (the gated tree's state error differed from the ungated tree's by 0.00 points).

Consistency: the wording presumes "lowered" presumes that the best remedy's state error is below the no-remedy state error; measured: 0.56% against 4.86%; holds.

S3.1 On M(0.80), B-rep2 (feasible at SF <= 12) raised the delivery ratio from 20.10% to 36.04% and lowered decision-stale readings from 4.84% to 2.96% of slots, at 2.00 times the uplink airtime (29.6 s per day at SF7, 759.7 s at SF12, 87.9% of a 1% duty cycle at SF12).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 20.10% -> 36.04%, decision-stale 4.84% -> 2.96%; holds.

S3.2 Once B-rep2 (feasible at SF <= 12) is used, the gate removes 2.74 points of wrong commands at 17.47 points of availability; its value is confined to links where B-rep2 is not feasible (SF > 12) or not available.

Consistency: the wording presumes "removes" presumes a median of removed wrong commands >= 0; measured: +2.74 points; holds.

S3.2 (reported row) B-rep2 (feasible at SF <= 12) alone issued 2.97% wrong commands at 100% availability, against 0.38% at 72.02% availability for the belief gate without a remedy.

S3.3 With B-rep2 (feasible at SF <= 12) and the belief gate together, the tree issued 0.20% wrong commands at 82.53% availability with a state error of 2.97%; the vote 0.53% at 82.53% availability with a state error of 3.32%.

S3.1 On M(0.80), B-rep3 (feasible at SF <= 11) raised the delivery ratio from 20.10% to 48.82% and lowered decision-stale readings from 4.84% to 2.10% of slots, at 3.00 times the uplink airtime (44.5 s per day at SF7, not feasible at SF12, 74.1% of a 1% duty cycle at SF11).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 20.10% -> 48.82%, decision-stale 4.84% -> 2.10%; holds.

S3.2 Once B-rep3 (feasible at SF <= 11) is used, the gate removes 1.99 points of wrong commands at 11.53 points of availability; its value is confined to links where B-rep3 is not feasible (SF > 11) or not available.

Consistency: the wording presumes "removes" presumes a median of removed wrong commands >= 0; measured: +1.99 points; holds.

S3.2 (reported row) B-rep3 (feasible at SF <= 11) alone issued 2.11% wrong commands at 100% availability, against 0.38% at 72.02% availability for the belief gate without a remedy.

S3.3 With B-rep3 (feasible at SF <= 11) and the belief gate together, the tree issued 0.15% wrong commands at 88.47% availability with a state error of 2.11%; the vote 0.45% at 88.47% availability with a state error of 2.38%.

S3.1 On M(0.80), B-chg2 (feasible at SF <= 12) raised the delivery ratio from 20.10% to 20.54% and lowered decision-stale readings from 4.84% to 4.14% of slots, at 1.06 times the uplink airtime (15.7 s per day at SF7, 402.8 s at SF12, 46.6% of a 1% duty cycle at SF12).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 20.10% -> 20.54%, decision-stale 4.84% -> 4.14%; holds.

S3.2 Once B-chg2 (feasible at SF <= 12) is used, the gate removes 3.94 points of wrong commands at 31.79 points of availability; its value is confined to links where B-chg2 is not feasible (SF > 12) or not available.

Consistency: the wording presumes "removes" presumes a median of removed wrong commands >= 0; measured: +3.94 points; holds.

S3.2 (reported row) B-chg2 (feasible at SF <= 12) alone issued 4.14% wrong commands at 100% availability, against 0.38% at 72.02% availability for the belief gate without a remedy.

S3.3 With B-chg2 (feasible at SF <= 12) and the belief gate together, the tree issued 0.23% wrong commands at 68.21% availability with a state error of 4.14%; the vote 0.50% at 68.21% availability with a state error of 4.47%.

S3.1 On M(0.80), B-chg3 (feasible at SF <= 11) raised the delivery ratio from 20.10% to 20.92% and lowered decision-stale readings from 4.84% to 3.57% of slots, at 1.12 times the uplink airtime (16.6 s per day at SF7, not feasible at SF12, 27.7% of a 1% duty cycle at SF11).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 20.10% -> 20.92%, decision-stale 4.84% -> 3.57%; holds.

S3.2 Once B-chg3 (feasible at SF <= 11) is used, the gate removes 3.42 points of wrong commands at 34.39 points of availability; its value is confined to links where B-chg3 is not feasible (SF > 11) or not available.

Consistency: the wording presumes "removes" presumes a median of removed wrong commands >= 0; measured: +3.42 points; holds.

S3.2 (reported row) B-chg3 (feasible at SF <= 11) alone issued 3.57% wrong commands at 100% availability, against 0.38% at 72.02% availability for the belief gate without a remedy.

S3.3 With B-chg3 (feasible at SF <= 11) and the belief gate together, the tree issued 0.15% wrong commands at 65.61% availability with a state error of 3.57%; the vote 0.44% at 65.61% availability with a state error of 3.89%.

S3.1 On M(0.80), B-conf2 (feasible at SF <= 11) raised the delivery ratio from 20.10% to 48.82% and lowered decision-stale readings from 4.84% to 2.10% of slots, at 2.88 times the uplink airtime (42.7 s per day at SF7, not feasible at SF12, 71.2% of a 1% duty cycle at SF11).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 20.10% -> 48.82%, decision-stale 4.84% -> 2.10%; holds.

S3.2 Once B-conf2 (feasible at SF <= 11) is used, the gate removes 1.99 points of wrong commands at 11.53 points of availability; its value is confined to links where B-conf2 is not feasible (SF > 11) or not available.

Consistency: the wording presumes "removes" presumes a median of removed wrong commands >= 0; measured: +1.99 points; holds.

S3.2 (reported row) B-conf2 (feasible at SF <= 11) alone issued 2.11% wrong commands at 100% availability, against 0.38% at 72.02% availability for the belief gate without a remedy.

S3.3 With B-conf2 (feasible at SF <= 11) and the belief gate together, the tree issued 0.15% wrong commands at 88.47% availability with a state error of 2.11%; the vote 0.45% at 88.47% availability with a state error of 2.38%.

S3.1 On M(0.80), B-conf7 (feasible at SF <= 10) raised the delivery ratio from 20.10% to 83.29% and lowered decision-stale readings from 4.84% to 0.55% of slots, at 6.96 times the uplink airtime (103.2 s per day at SF7, not feasible at SF12, 76.5% of a 1% duty cycle at SF10).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 20.10% -> 83.29%, decision-stale 4.84% -> 0.55%; holds.

S3.2 Once B-conf7 (feasible at SF <= 10) is used, the gate still removes 0.52 points of wrong commands (tree 0.56% -> 0.04%) at 3.13 points of availability, so the two remedies are complementary on this channel.

Consistency: the wording presumes "still removes" presumes a positive median of removed wrong commands; measured: +0.52 points; holds.

S3.2 (reported row) B-conf7 (feasible at SF <= 10) alone issued 0.56% wrong commands at 100% availability, against 0.38% at 72.02% availability for the belief gate without a remedy.

S3.3 With B-conf7 (feasible at SF <= 10) and the belief gate together, the tree issued 0.04% wrong commands at 96.87% availability with a state error of 0.56%; the vote 0.44% at 96.87% availability with a state error of 0.97%.

S3.3 On M(0.80) the systems not dominated on wrong commands, state error, availability and airtime were no remedy (feasible at SF <= 12) / ungated tree, no remedy (feasible at SF <= 12) / gated tree, B-rep2 (feasible at SF <= 12) / ungated tree, B-rep2 (feasible at SF <= 12) / gated tree, B-chg2 (feasible at SF <= 12) / ungated tree, B-chg2 (feasible at SF <= 12) / gated tree, B-chg3 (feasible at SF <= 11) / ungated tree, B-chg3 (feasible at SF <= 11) / gated tree, B-conf2 (feasible at SF <= 11) / ungated tree, B-conf2 (feasible at SF <= 11) / gated tree, B-conf7 (feasible at SF <= 10) / ungated tree, B-conf7 (feasible at SF <= 10) / gated tree.

S3.6 (additional results) Sending the decision only when it changes (three copies, hourly heartbeat; feasible at SF <= 11) used 25.0% of the airtime of one token frame per slot and left the copied decision wrong on 16.53% of slots, against 4.86% with one token frame per slot.

### M(0.90)

S3.0 Transmitter-side remedies lowered the state error from 7.96% (no remedy) to 1.64% (B-conf7, feasible at SF <= 10); no receiver-side gate lowers it (the gated tree's state error differed from the ungated tree's by 0.00 points).

Consistency: the wording presumes "lowered" presumes that the best remedy's state error is below the no-remedy state error; measured: 1.64% against 7.96%; holds.

S3.1 On M(0.90), B-rep2 (feasible at SF <= 12) raised the delivery ratio from 10.10% to 19.08% and lowered decision-stale readings from 7.95% to 5.07% of slots, at 2.00 times the uplink airtime (29.6 s per day at SF7, 759.7 s at SF12, 87.9% of a 1% duty cycle at SF12).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 10.10% -> 19.08%, decision-stale 7.95% -> 5.07%; holds.

S3.2 Once B-rep2 (feasible at SF <= 12) is used, the gate removes 4.66 points of wrong commands at 30.11 points of availability; its value is confined to links where B-rep2 is not feasible (SF > 12) or not available.

Consistency: the wording presumes "removes" presumes a median of removed wrong commands >= 0; measured: +4.66 points; holds.

S3.2 (reported row) B-rep2 (feasible at SF <= 12) alone issued 5.07% wrong commands at 100% availability, against 0.49% at 49.49% availability for the belief gate without a remedy.

S3.3 With B-rep2 (feasible at SF <= 12) and the belief gate together, the tree issued 0.37% wrong commands at 69.89% availability with a state error of 5.07%; the vote 0.62% at 69.89% availability with a state error of 5.39%.

S3.1 On M(0.90), B-rep3 (feasible at SF <= 11) raised the delivery ratio from 10.10% to 27.04% and lowered decision-stale readings from 7.95% to 3.84% of slots, at 3.00 times the uplink airtime (44.5 s per day at SF7, not feasible at SF12, 74.1% of a 1% duty cycle at SF11).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 10.10% -> 27.04%, decision-stale 7.95% -> 3.84%; holds.

S3.2 Once B-rep3 (feasible at SF <= 11) is used, the gate removes 3.53 points of wrong commands at 21.96 points of availability; its value is confined to links where B-rep3 is not feasible (SF > 11) or not available.

Consistency: the wording presumes "removes" presumes a median of removed wrong commands >= 0; measured: +3.53 points; holds.

S3.2 (reported row) B-rep3 (feasible at SF <= 11) alone issued 3.84% wrong commands at 100% availability, against 0.49% at 49.49% availability for the belief gate without a remedy.

S3.3 With B-rep3 (feasible at SF <= 11) and the belief gate together, the tree issued 0.30% wrong commands at 78.04% availability with a state error of 3.84%; the vote 0.56% at 78.04% availability with a state error of 4.07%.

S3.1 On M(0.90), B-chg2 (feasible at SF <= 12) raised the delivery ratio from 10.10% to 10.38% and lowered decision-stale readings from 7.95% to 7.46% of slots, at 1.06 times the uplink airtime (15.7 s per day at SF7, 402.8 s at SF12, 46.6% of a 1% duty cycle at SF12).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 10.10% -> 10.38%, decision-stale 7.95% -> 7.46%; holds.

S3.2 Once B-chg2 (feasible at SF <= 12) is used, the gate removes 7.12 points of wrong commands at 52.15 points of availability; its value is confined to links where B-chg2 is not feasible (SF > 12) or not available.

Consistency: the wording presumes "removes" presumes a median of removed wrong commands >= 0; measured: +7.12 points; holds.

S3.2 (reported row) B-chg2 (feasible at SF <= 12) alone issued 7.46% wrong commands at 100% availability, against 0.49% at 49.49% availability for the belief gate without a remedy.

S3.3 With B-chg2 (feasible at SF <= 12) and the belief gate together, the tree issued 0.32% wrong commands at 47.85% availability with a state error of 7.46%; the vote 0.56% at 47.85% availability with a state error of 7.74%.

S3.1 On M(0.90), B-chg3 (feasible at SF <= 11) raised the delivery ratio from 10.10% to 10.63% and lowered decision-stale readings from 7.95% to 6.91% of slots, at 1.12 times the uplink airtime (16.6 s per day at SF7, not feasible at SF12, 27.7% of a 1% duty cycle at SF11).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 10.10% -> 10.63%, decision-stale 7.95% -> 6.91%; holds.

S3.2 Once B-chg3 (feasible at SF <= 11) is used, the gate removes 6.59 points of wrong commands at 54.40 points of availability; its value is confined to links where B-chg3 is not feasible (SF > 11) or not available.

Consistency: the wording presumes "removes" presumes a median of removed wrong commands >= 0; measured: +6.59 points; holds.

S3.2 (reported row) B-chg3 (feasible at SF <= 11) alone issued 6.94% wrong commands at 100% availability, against 0.49% at 49.49% availability for the belief gate without a remedy.

S3.3 With B-chg3 (feasible at SF <= 11) and the belief gate together, the tree issued 0.27% wrong commands at 45.60% availability with a state error of 6.91%; the vote 0.48% at 45.60% availability with a state error of 7.15%.

S3.1 On M(0.90), B-conf2 (feasible at SF <= 11) raised the delivery ratio from 10.10% to 27.04% and lowered decision-stale readings from 7.95% to 3.84% of slots, at 2.97 times the uplink airtime (44.0 s per day at SF7, not feasible at SF12, 73.4% of a 1% duty cycle at SF11).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 10.10% -> 27.04%, decision-stale 7.95% -> 3.84%; holds.

S3.2 Once B-conf2 (feasible at SF <= 11) is used, the gate removes 3.53 points of wrong commands at 21.96 points of availability; its value is confined to links where B-conf2 is not feasible (SF > 11) or not available.

Consistency: the wording presumes "removes" presumes a median of removed wrong commands >= 0; measured: +3.53 points; holds.

S3.2 (reported row) B-conf2 (feasible at SF <= 11) alone issued 3.84% wrong commands at 100% availability, against 0.49% at 49.49% availability for the belief gate without a remedy.

S3.3 With B-conf2 (feasible at SF <= 11) and the belief gate together, the tree issued 0.30% wrong commands at 78.04% availability with a state error of 3.84%; the vote 0.56% at 78.04% availability with a state error of 4.07%.

S3.1 On M(0.90), B-conf7 (feasible at SF <= 10) raised the delivery ratio from 10.10% to 57.02% and lowered decision-stale readings from 7.95% to 1.64% of slots, at 7.73 times the uplink airtime (114.5 s per day at SF7, not feasible at SF12, 84.9% of a 1% duty cycle at SF10).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 10.10% -> 57.02%, decision-stale 7.95% -> 1.64%; holds.

S3.2 Once B-conf7 (feasible at SF <= 10) is used, the gate still removes 1.54 points of wrong commands (tree 1.64% -> 0.11%) at 9.23 points of availability, so the two remedies are complementary on this channel.

Consistency: the wording presumes "still removes" presumes a positive median of removed wrong commands; measured: +1.54 points; holds.

S3.2 (reported row) B-conf7 (feasible at SF <= 10) alone issued 1.64% wrong commands at 100% availability, against 0.49% at 49.49% availability for the belief gate without a remedy.

S3.3 With B-conf7 (feasible at SF <= 10) and the belief gate together, the tree issued 0.11% wrong commands at 90.77% availability with a state error of 1.64%; the vote 0.41% at 90.77% availability with a state error of 1.95%.

S3.3 On M(0.90) the systems not dominated on wrong commands, state error, availability and airtime were no remedy (feasible at SF <= 12) / ungated tree, no remedy (feasible at SF <= 12) / gated tree, B-rep2 (feasible at SF <= 12) / ungated tree, B-rep2 (feasible at SF <= 12) / gated tree, B-chg2 (feasible at SF <= 12) / ungated tree, B-chg2 (feasible at SF <= 12) / gated tree, B-chg3 (feasible at SF <= 11) / ungated tree, B-chg3 (feasible at SF <= 11) / gated tree, B-conf2 (feasible at SF <= 11) / ungated tree, B-conf2 (feasible at SF <= 11) / gated tree, B-conf7 (feasible at SF <= 10) / ungated tree, B-conf7 (feasible at SF <= 10) / gated tree.

S3.6 (additional results) Sending the decision only when it changes (three copies, hourly heartbeat; feasible at SF <= 11) used 25.0% of the airtime of one token frame per slot and left the copied decision wrong on 28.32% of slots, against 7.96% with one token frame per slot.

### O(0.60, 3)

S3.0 Transmitter-side remedies lowered the state error from 2.86% (no remedy) to 2.37% (B-conf7, feasible at SF <= 10); no receiver-side gate lowers it (the gated tree's state error differed from the ungated tree's by 0.00 points).

Consistency: the wording presumes "lowered" presumes that the best remedy's state error is below the no-remedy state error; measured: 2.37% against 2.86%; holds.

S3.1 On O(0.60, 3), B-rep2 (feasible at SF <= 12) raised the delivery ratio from 40.03% to 41.43% and lowered decision-stale readings from 2.85% to 2.71% of slots, at 2.00 times the uplink airtime (29.6 s per day at SF7, 759.7 s at SF12, 87.9% of a 1% duty cycle at SF12).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 40.03% -> 41.43%, decision-stale 2.85% -> 2.71%; holds.

S3.2 Once B-rep2 (feasible at SF <= 12) is used, the gate removes 2.51 points of wrong commands at 14.81 points of availability; its value is confined to links where B-rep2 is not feasible (SF > 12) or not available.

Consistency: the wording presumes "removes" presumes a median of removed wrong commands >= 0; measured: +2.51 points; holds.

S3.2 (reported row) B-rep2 (feasible at SF <= 12) alone issued 2.71% wrong commands at 100% availability, against 0.24% at 84.43% availability for the belief gate without a remedy.

S3.3 With B-rep2 (feasible at SF <= 12) and the belief gate together, the tree issued 0.23% wrong commands at 85.19% availability with a state error of 2.71%; the vote 0.50% at 85.19% availability with a state error of 3.01%.

S3.1 On O(0.60, 3), B-rep3 (feasible at SF <= 11) raised the delivery ratio from 40.03% to 42.39% and lowered decision-stale readings from 2.85% to 2.66% of slots, at 3.00 times the uplink airtime (44.5 s per day at SF7, not feasible at SF12, 74.1% of a 1% duty cycle at SF11).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 40.03% -> 42.39%, decision-stale 2.85% -> 2.66%; holds.

S3.2 Once B-rep3 (feasible at SF <= 11) is used, the gate removes 2.42 points of wrong commands at 14.71 points of availability; its value is confined to links where B-rep3 is not feasible (SF > 11) or not available.

Consistency: the wording presumes "removes" presumes a median of removed wrong commands >= 0; measured: +2.42 points; holds.

S3.2 (reported row) B-rep3 (feasible at SF <= 11) alone issued 2.67% wrong commands at 100% availability, against 0.24% at 84.43% availability for the belief gate without a remedy.

S3.3 With B-rep3 (feasible at SF <= 11) and the belief gate together, the tree issued 0.23% wrong commands at 85.29% availability with a state error of 2.67%; the vote 0.50% at 85.29% availability with a state error of 2.91%.

S3.1 On O(0.60, 3), B-chg2 (feasible at SF <= 12) raised the delivery ratio from 40.03% to 40.07% and lowered decision-stale readings from 2.85% to 2.79% of slots, at 1.06 times the uplink airtime (15.7 s per day at SF7, 402.8 s at SF12, 46.6% of a 1% duty cycle at SF12).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 40.03% -> 40.07%, decision-stale 2.85% -> 2.79%; holds.

S3.2 Once B-chg2 (feasible at SF <= 12) is used, the gate removes 2.55 points of wrong commands at 15.48 points of availability; its value is confined to links where B-chg2 is not feasible (SF > 12) or not available.

Consistency: the wording presumes "removes" presumes a median of removed wrong commands >= 0; measured: +2.55 points; holds.

S3.2 (reported row) B-chg2 (feasible at SF <= 12) alone issued 2.80% wrong commands at 100% availability, against 0.24% at 84.43% availability for the belief gate without a remedy.

S3.3 With B-chg2 (feasible at SF <= 12) and the belief gate together, the tree issued 0.24% wrong commands at 84.52% availability with a state error of 2.80%; the vote 0.51% at 84.52% availability with a state error of 3.07%.

S3.1 On O(0.60, 3), B-chg3 (feasible at SF <= 11) raised the delivery ratio from 40.03% to 40.09% and lowered decision-stale readings from 2.85% to 2.75% of slots, at 1.12 times the uplink airtime (16.6 s per day at SF7, not feasible at SF12, 27.7% of a 1% duty cycle at SF11).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 40.03% -> 40.09%, decision-stale 2.85% -> 2.75%; holds.

S3.2 Once B-chg3 (feasible at SF <= 11) is used, the gate removes 2.53 points of wrong commands at 15.47 points of availability; its value is confined to links where B-chg3 is not feasible (SF > 11) or not available.

Consistency: the wording presumes "removes" presumes a median of removed wrong commands >= 0; measured: +2.53 points; holds.

S3.2 (reported row) B-chg3 (feasible at SF <= 11) alone issued 2.76% wrong commands at 100% availability, against 0.24% at 84.43% availability for the belief gate without a remedy.

S3.3 With B-chg3 (feasible at SF <= 11) and the belief gate together, the tree issued 0.23% wrong commands at 84.53% availability with a state error of 2.75%; the vote 0.52% at 84.53% availability with a state error of 3.04%.

S3.1 On O(0.60, 3), B-conf2 (feasible at SF <= 11) raised the delivery ratio from 40.03% to 42.39% and lowered decision-stale readings from 2.85% to 2.66% of slots, at 2.22 times the uplink airtime (32.9 s per day at SF7, not feasible at SF12, 54.9% of a 1% duty cycle at SF11).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 40.03% -> 42.39%, decision-stale 2.85% -> 2.66%; holds.

S3.2 Once B-conf2 (feasible at SF <= 11) is used, the gate removes 2.42 points of wrong commands at 14.71 points of availability; its value is confined to links where B-conf2 is not feasible (SF > 11) or not available.

Consistency: the wording presumes "removes" presumes a median of removed wrong commands >= 0; measured: +2.42 points; holds.

S3.2 (reported row) B-conf2 (feasible at SF <= 11) alone issued 2.67% wrong commands at 100% availability, against 0.24% at 84.43% availability for the belief gate without a remedy.

S3.3 With B-conf2 (feasible at SF <= 11) and the belief gate together, the tree issued 0.23% wrong commands at 85.29% availability with a state error of 2.67%; the vote 0.50% at 85.29% availability with a state error of 2.91%.

S3.1 On O(0.60, 3), B-conf7 (feasible at SF <= 10) raised the delivery ratio from 40.03% to 46.55% and lowered decision-stale readings from 2.85% to 2.36% of slots, at 5.24 times the uplink airtime (77.6 s per day at SF7, not feasible at SF12, 57.5% of a 1% duty cycle at SF10).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 40.03% -> 46.55%, decision-stale 2.85% -> 2.36%; holds.

S3.2 Once B-conf7 (feasible at SF <= 10) is used, the gate removes 2.13 points of wrong commands at 12.55 points of availability; its value is confined to links where B-conf7 is not feasible (SF > 10) or not available.

Consistency: the wording presumes "removes" presumes a median of removed wrong commands >= 0; measured: +2.13 points; holds.

S3.2 (reported row) B-conf7 (feasible at SF <= 10) alone issued 2.37% wrong commands at 100% availability, against 0.24% at 84.43% availability for the belief gate without a remedy.

S3.3 With B-conf7 (feasible at SF <= 10) and the belief gate together, the tree issued 0.19% wrong commands at 87.45% availability with a state error of 2.36%; the vote 0.47% at 87.45% availability with a state error of 2.61%.

S3.3 On O(0.60, 3) the systems not dominated on wrong commands, state error, availability and airtime were no remedy (feasible at SF <= 12) / ungated tree, no remedy (feasible at SF <= 12) / gated tree, B-rep2 (feasible at SF <= 12) / ungated tree, B-rep2 (feasible at SF <= 12) / gated tree, B-chg2 (feasible at SF <= 12) / ungated tree, B-chg2 (feasible at SF <= 12) / gated tree, B-chg3 (feasible at SF <= 11) / ungated tree, B-chg3 (feasible at SF <= 11) / gated tree, B-conf2 (feasible at SF <= 11) / ungated tree, B-conf2 (feasible at SF <= 11) / gated tree, B-conf7 (feasible at SF <= 10) / ungated tree, B-conf7 (feasible at SF <= 10) / gated tree.

S3.6 (additional results) Sending the decision only when it changes (three copies, hourly heartbeat; feasible at SF <= 11) used 25.0% of the airtime of one token frame per slot and left the copied decision wrong on 12.27% of slots, against 2.86% with one token frame per slot.

### O(0.30, 10)

S3.0 Transmitter-side remedies lowered the state error from 2.32% (no remedy) to 1.50% (B-conf7, feasible at SF <= 10); no receiver-side gate lowers it (the gated tree's state error differed from the ungated tree's by 0.00 points).

Consistency: the wording presumes "lowered" presumes that the best remedy's state error is below the no-remedy state error; measured: 1.50% against 2.32%; holds.

S3.1 On O(0.30, 10), B-rep2 (feasible at SF <= 12) raised the delivery ratio from 69.78% to 71.19% and lowered decision-stale readings from 2.32% to 2.19% of slots, at 2.00 times the uplink airtime (29.6 s per day at SF7, 759.7 s at SF12, 87.9% of a 1% duty cycle at SF12).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 69.78% -> 71.19%, decision-stale 2.32% -> 2.19%; holds.

S3.2 Once B-rep2 (feasible at SF <= 12) is used, the gate removes 2.06 points of wrong commands at 11.54 points of availability; its value is confined to links where B-rep2 is not feasible (SF > 12) or not available.

Consistency: the wording presumes "removes" presumes a median of removed wrong commands >= 0; measured: +2.06 points; holds.

S3.2 (reported row) B-rep2 (feasible at SF <= 12) alone issued 2.20% wrong commands at 100% availability, against 0.21% at 87.29% availability for the belief gate without a remedy.

S3.3 With B-rep2 (feasible at SF <= 12) and the belief gate together, the tree issued 0.21% wrong commands at 88.46% availability with a state error of 2.20%; the vote 0.59% at 88.46% availability with a state error of 2.62%.

S3.1 On O(0.30, 10), B-rep3 (feasible at SF <= 11) raised the delivery ratio from 69.78% to 71.61% and lowered decision-stale readings from 2.32% to 2.02% of slots, at 3.00 times the uplink airtime (44.5 s per day at SF7, not feasible at SF12, 74.1% of a 1% duty cycle at SF11).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 69.78% -> 71.61%, decision-stale 2.32% -> 2.02%; holds.

S3.2 Once B-rep3 (feasible at SF <= 11) is used, the gate removes 1.86 points of wrong commands at 10.80 points of availability; its value is confined to links where B-rep3 is not feasible (SF > 11) or not available.

Consistency: the wording presumes "removes" presumes a median of removed wrong commands >= 0; measured: +1.86 points; holds.

S3.2 (reported row) B-rep3 (feasible at SF <= 11) alone issued 2.03% wrong commands at 100% availability, against 0.21% at 87.29% availability for the belief gate without a remedy.

S3.3 With B-rep3 (feasible at SF <= 11) and the belief gate together, the tree issued 0.18% wrong commands at 89.20% availability with a state error of 2.03%; the vote 0.59% at 89.20% availability with a state error of 2.50%.

S3.1 On O(0.30, 10), B-chg2 (feasible at SF <= 12) raised the delivery ratio from 69.78% to 69.82% and lowered decision-stale readings from 2.32% to 2.31% of slots, at 1.06 times the uplink airtime (15.7 s per day at SF7, 402.8 s at SF12, 46.6% of a 1% duty cycle at SF12).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 69.78% -> 69.82%, decision-stale 2.32% -> 2.31%; holds.

S3.2 Once B-chg2 (feasible at SF <= 12) is used, the gate removes 2.14 points of wrong commands at 12.78 points of availability; its value is confined to links where B-chg2 is not feasible (SF > 12) or not available.

Consistency: the wording presumes "removes" presumes a median of removed wrong commands >= 0; measured: +2.14 points; holds.

S3.2 (reported row) B-chg2 (feasible at SF <= 12) alone issued 2.31% wrong commands at 100% availability, against 0.21% at 87.29% availability for the belief gate without a remedy.

S3.3 With B-chg2 (feasible at SF <= 12) and the belief gate together, the tree issued 0.21% wrong commands at 87.22% availability with a state error of 2.31%; the vote 0.58% at 87.22% availability with a state error of 2.71%.

S3.1 On O(0.30, 10), B-chg3 (feasible at SF <= 11) raised the delivery ratio from 69.78% to 69.83% and lowered decision-stale readings from 2.32% to 2.31% of slots, at 1.12 times the uplink airtime (16.6 s per day at SF7, not feasible at SF12, 27.7% of a 1% duty cycle at SF11).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 69.78% -> 69.83%, decision-stale 2.32% -> 2.31%; holds.

S3.2 Once B-chg3 (feasible at SF <= 11) is used, the gate removes 2.14 points of wrong commands at 12.77 points of availability; its value is confined to links where B-chg3 is not feasible (SF > 11) or not available.

Consistency: the wording presumes "removes" presumes a median of removed wrong commands >= 0; measured: +2.14 points; holds.

S3.2 (reported row) B-chg3 (feasible at SF <= 11) alone issued 2.31% wrong commands at 100% availability, against 0.21% at 87.29% availability for the belief gate without a remedy.

S3.3 With B-chg3 (feasible at SF <= 11) and the belief gate together, the tree issued 0.20% wrong commands at 87.23% availability with a state error of 2.31%; the vote 0.58% at 87.23% availability with a state error of 2.71%.

S3.1 On O(0.30, 10), B-conf2 (feasible at SF <= 11) raised the delivery ratio from 69.78% to 71.61% and lowered decision-stale readings from 2.32% to 2.02% of slots, at 1.62 times the uplink airtime (23.9 s per day at SF7, not feasible at SF12, 39.9% of a 1% duty cycle at SF11).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 69.78% -> 71.61%, decision-stale 2.32% -> 2.02%; holds.

S3.2 Once B-conf2 (feasible at SF <= 11) is used, the gate removes 1.86 points of wrong commands at 10.80 points of availability; its value is confined to links where B-conf2 is not feasible (SF > 11) or not available.

Consistency: the wording presumes "removes" presumes a median of removed wrong commands >= 0; measured: +1.86 points; holds.

S3.2 (reported row) B-conf2 (feasible at SF <= 11) alone issued 2.03% wrong commands at 100% availability, against 0.21% at 87.29% availability for the belief gate without a remedy.

S3.3 With B-conf2 (feasible at SF <= 11) and the belief gate together, the tree issued 0.18% wrong commands at 89.20% availability with a state error of 2.03%; the vote 0.59% at 89.20% availability with a state error of 2.50%.

S3.1 On O(0.30, 10), B-conf7 (feasible at SF <= 10) raised the delivery ratio from 69.78% to 73.65% and lowered decision-stale readings from 2.32% to 1.49% of slots, at 3.10 times the uplink airtime (45.9 s per day at SF7, not feasible at SF12, 34.0% of a 1% duty cycle at SF10).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 69.78% -> 73.65%, decision-stale 2.32% -> 1.49%; holds.

S3.2 Once B-conf7 (feasible at SF <= 10) is used, the gate still removes 1.36 points of wrong commands (tree 1.50% -> 0.13%) at 8.34 points of availability, so the two remedies are complementary on this channel.

Consistency: the wording presumes "still removes" presumes a positive median of removed wrong commands; measured: +1.36 points; holds.

S3.2 (reported row) B-conf7 (feasible at SF <= 10) alone issued 1.50% wrong commands at 100% availability, against 0.21% at 87.29% availability for the belief gate without a remedy.

S3.3 With B-conf7 (feasible at SF <= 10) and the belief gate together, the tree issued 0.13% wrong commands at 91.66% availability with a state error of 1.50%; the vote 0.54% at 91.66% availability with a state error of 1.89%.

S3.3 On O(0.30, 10) the systems not dominated on wrong commands, state error, availability and airtime were no remedy (feasible at SF <= 12) / ungated tree, no remedy (feasible at SF <= 12) / gated tree, B-chg2 (feasible at SF <= 12) / ungated tree, B-chg2 (feasible at SF <= 12) / gated tree, B-chg3 (feasible at SF <= 11) / gated tree, B-conf2 (feasible at SF <= 11) / ungated tree, B-conf2 (feasible at SF <= 11) / gated tree, B-conf7 (feasible at SF <= 10) / ungated tree, B-conf7 (feasible at SF <= 10) / gated tree.

S3.6 (additional results) Sending the decision only when it changes (three copies, hourly heartbeat; feasible at SF <= 11) used 25.0% of the airtime of one token frame per slot and left the copied decision wrong on 4.21% of slots, against 2.32% with one token frame per slot.

### O(0.20, 50)

S3.0 Transmitter-side remedies lowered the state error from 3.05% (no remedy) to 1.10% (B-conf7, feasible at SF <= 10); no receiver-side gate lowers it (the gated tree's state error differed from the ungated tree's by 0.00 points).

Consistency: the wording presumes "lowered" presumes that the best remedy's state error is below the no-remedy state error; measured: 1.10% against 3.05%; holds.

S3.1 On O(0.20, 50), B-rep2 (feasible at SF <= 12) raised the delivery ratio from 79.31% to 80.66% and lowered decision-stale readings from 3.05% to 2.43% of slots, at 2.00 times the uplink airtime (29.6 s per day at SF7, 759.7 s at SF12, 87.9% of a 1% duty cycle at SF12).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 79.31% -> 80.66%, decision-stale 3.05% -> 2.43%; holds.

S3.2 Once B-rep2 (feasible at SF <= 12) is used, the gate removes 2.30 points of wrong commands at 11.74 points of availability; its value is confined to links where B-rep2 is not feasible (SF > 12) or not available.

Consistency: the wording presumes "removes" presumes a median of removed wrong commands >= 0; measured: +2.30 points; holds.

S3.2 (reported row) B-rep2 (feasible at SF <= 12) alone issued 2.44% wrong commands at 100% availability, against 0.13% at 86.23% availability for the belief gate without a remedy.

S3.3 With B-rep2 (feasible at SF <= 12) and the belief gate together, the tree issued 0.13% wrong commands at 88.26% availability with a state error of 2.44%; the vote 0.61% at 88.26% availability with a state error of 2.91%.

S3.1 On O(0.20, 50), B-rep3 (feasible at SF <= 11) raised the delivery ratio from 79.31% to 80.98% and lowered decision-stale readings from 3.05% to 1.96% of slots, at 3.00 times the uplink airtime (44.5 s per day at SF7, not feasible at SF12, 74.1% of a 1% duty cycle at SF11).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 79.31% -> 80.98%, decision-stale 3.05% -> 1.96%; holds.

S3.2 Once B-rep3 (feasible at SF <= 11) is used, the gate removes 1.86 points of wrong commands at 10.18 points of availability; its value is confined to links where B-rep3 is not feasible (SF > 11) or not available.

Consistency: the wording presumes "removes" presumes a median of removed wrong commands >= 0; measured: +1.86 points; holds.

S3.2 (reported row) B-rep3 (feasible at SF <= 11) alone issued 1.96% wrong commands at 100% availability, against 0.13% at 86.23% availability for the belief gate without a remedy.

S3.3 With B-rep3 (feasible at SF <= 11) and the belief gate together, the tree issued 0.16% wrong commands at 89.82% availability with a state error of 1.96%; the vote 0.63% at 89.82% availability with a state error of 2.49%.

S3.1 On O(0.20, 50), B-chg2 (feasible at SF <= 12) raised the delivery ratio from 79.31% to 79.35% and lowered decision-stale readings from 3.05% to 3.01% of slots, at 1.06 times the uplink airtime (15.7 s per day at SF7, 402.8 s at SF12, 46.6% of a 1% duty cycle at SF12).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 79.31% -> 79.35%, decision-stale 3.05% -> 3.01%; holds.

S3.2 Once B-chg2 (feasible at SF <= 12) is used, the gate removes 2.93 points of wrong commands at 13.74 points of availability; its value is confined to links where B-chg2 is not feasible (SF > 12) or not available.

Consistency: the wording presumes "removes" presumes a median of removed wrong commands >= 0; measured: +2.93 points; holds.

S3.2 (reported row) B-chg2 (feasible at SF <= 12) alone issued 3.01% wrong commands at 100% availability, against 0.13% at 86.23% availability for the belief gate without a remedy.

S3.3 With B-chg2 (feasible at SF <= 12) and the belief gate together, the tree issued 0.12% wrong commands at 86.26% availability with a state error of 3.01%; the vote 0.57% at 86.26% availability with a state error of 3.42%.

S3.1 On O(0.20, 50), B-chg3 (feasible at SF <= 11) raised the delivery ratio from 79.31% to 79.36% and lowered decision-stale readings from 3.05% to 2.83% of slots, at 1.12 times the uplink airtime (16.6 s per day at SF7, not feasible at SF12, 27.7% of a 1% duty cycle at SF11).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 79.31% -> 79.36%, decision-stale 3.05% -> 2.83%; holds.

S3.2 Once B-chg3 (feasible at SF <= 11) is used, the gate removes 2.69 points of wrong commands at 13.73 points of availability; its value is confined to links where B-chg3 is not feasible (SF > 11) or not available.

Consistency: the wording presumes "removes" presumes a median of removed wrong commands >= 0; measured: +2.69 points; holds.

S3.2 (reported row) B-chg3 (feasible at SF <= 11) alone issued 2.84% wrong commands at 100% availability, against 0.13% at 86.23% availability for the belief gate without a remedy.

S3.3 With B-chg3 (feasible at SF <= 11) and the belief gate together, the tree issued 0.11% wrong commands at 86.27% availability with a state error of 2.84%; the vote 0.55% at 86.27% availability with a state error of 3.21%.

S3.1 On O(0.20, 50), B-conf2 (feasible at SF <= 11) raised the delivery ratio from 79.31% to 80.98% and lowered decision-stale readings from 3.05% to 1.96% of slots, at 1.40 times the uplink airtime (20.8 s per day at SF7, not feasible at SF12, 34.7% of a 1% duty cycle at SF11).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 79.31% -> 80.98%, decision-stale 3.05% -> 1.96%; holds.

S3.2 Once B-conf2 (feasible at SF <= 11) is used, the gate removes 1.86 points of wrong commands at 10.18 points of availability; its value is confined to links where B-conf2 is not feasible (SF > 11) or not available.

Consistency: the wording presumes "removes" presumes a median of removed wrong commands >= 0; measured: +1.86 points; holds.

S3.2 (reported row) B-conf2 (feasible at SF <= 11) alone issued 1.96% wrong commands at 100% availability, against 0.13% at 86.23% availability for the belief gate without a remedy.

S3.3 With B-conf2 (feasible at SF <= 11) and the belief gate together, the tree issued 0.16% wrong commands at 89.82% availability with a state error of 1.96%; the vote 0.63% at 89.82% availability with a state error of 2.49%.

S3.1 On O(0.20, 50), B-conf7 (feasible at SF <= 10) raised the delivery ratio from 79.31% to 82.39% and lowered decision-stale readings from 3.05% to 1.09% of slots, at 2.35 times the uplink airtime (34.9 s per day at SF7, not feasible at SF12, 25.9% of a 1% duty cycle at SF10).

Consistency: the wording presumes "raised the delivery ratio" and "lowered decision-stale readings" presume a higher delivery ratio and a lower decision-stale share than without a remedy; measured: delivery 79.31% -> 82.39%, decision-stale 3.05% -> 1.09%; holds.

S3.2 Once B-conf7 (feasible at SF <= 10) is used, the gate still removes 0.87 points of wrong commands (tree 1.10% -> 0.13%) at 6.30 points of availability, so the two remedies are complementary on this channel.

Consistency: the wording presumes "still removes" presumes a positive median of removed wrong commands; measured: +0.87 points; holds.

S3.2 (reported row) B-conf7 (feasible at SF <= 10) alone issued 1.10% wrong commands at 100% availability, against 0.13% at 86.23% availability for the belief gate without a remedy.

S3.3 With B-conf7 (feasible at SF <= 10) and the belief gate together, the tree issued 0.13% wrong commands at 93.70% availability with a state error of 1.10%; the vote 0.60% at 93.70% availability with a state error of 1.47%.

S3.3 On O(0.20, 50) the systems not dominated on wrong commands, state error, availability and airtime were no remedy (feasible at SF <= 12) / ungated tree, no remedy (feasible at SF <= 12) / gated tree, B-rep2 (feasible at SF <= 12) / gated tree, B-chg2 (feasible at SF <= 12) / ungated tree, B-chg2 (feasible at SF <= 12) / gated tree, B-chg3 (feasible at SF <= 11) / ungated tree, B-chg3 (feasible at SF <= 11) / gated tree, B-conf2 (feasible at SF <= 11) / ungated tree, B-conf2 (feasible at SF <= 11) / gated tree, B-conf7 (feasible at SF <= 10) / ungated tree, B-conf7 (feasible at SF <= 10) / gated tree.

S3.6 (additional results) Sending the decision only when it changes (three copies, hourly heartbeat; feasible at SF <= 11) used 25.0% of the airtime of one token frame per slot and left the copied decision wrong on 4.49% of slots, against 3.05% with one token frame per slot.

### Across channels

S3.4 Repetition within a slot recovered 63.87% of the lost slots under memoryless loss at 60% and 6.26% and 8.30% on the outage channels O(0.30, 10) and O(0.20, 50), assuming that copies, at least 5 s apart at SF7 and 132 s at SF12, are lost independently given the channel state; with fully correlated copies it recovers none. A slot-level loss record cannot tell which applies. With the drawn per-slot erasure probability shared by the copies, three copies on the chronic anchor lowered decision-stale readings to 0.80% instead of 0.68%.

S3.5 On every channel tested the gate still removed wrong commands on top of the best feasible transmitter-side remedy; the two are complementary. The paper does not claim the gate as an alternative to link-layer reliability.

S3.7 Under the hold-state accounting the transmitter-side remedies are the ones that change the state error; the gate changes which commands are issued.

Consistency: the wording presumes the clause presumes that on every channel the best remedy lowers the tree's state error by more than 0.50 points and the gate changes it by at most 0.50 points; measured: channels where no remedy lowers it by more than 0.50 points: O(0.60, 3); gate changes above 0.50 points: none; DOES NOT HOLD.

(marked row) A-burst, published realization, no remedy: pi_S 2.57%, tree HAR 2.58% / gated 0.20%, state error 2.58%.

(marked row) A-burst, published realization, B-chg2: pi_S 2.54%, tree HAR 2.55% / gated 0.19%, state error 2.55%.

(marked row) A-burst, published realization, B-chg3: pi_S 2.54%, tree HAR 2.55% / gated 0.19%, state error 2.55%.

(marked row) A-burst, published realization, B-conf2: pi_S 1.26%, tree HAR 1.27% / gated 0.11%, state error 1.27%.

(marked row) A-burst, published realization, B-conf7: pi_S 0.92%, tree HAR 0.92% / gated 0.15%, state error 0.92%.

(marked row) A-burst, published realization, B-rep2: pi_S 2.08%, tree HAR 2.09% / gated 0.14%, state error 2.09%.

(marked row) A-burst, published realization, B-rep3: pi_S 1.26%, tree HAR 1.27% / gated 0.11%, state error 1.27%.

(marked row) A-burst, published realization, B-sod1: pi_S n/a%, tree HAR n/a% / gated n/a%, state error n/a%.

(marked row) A-burst, published realization, B-sod3: pi_S n/a%, tree HAR n/a% / gated n/a%, state error n/a%.

(marked row) A-burst, published realization, mode Tok: pi_S n/a%, tree HAR n/a% / gated n/a%, state error n/a%.

(marked row) A-chronic, published realization, no remedy: pi_S 2.81%, tree HAR 2.82% / gated 0.11%, state error 2.82%.

(marked row) A-chronic, published realization, B-chg2: pi_S 1.79%, tree HAR 1.79% / gated 0.06%, state error 1.79%.

(marked row) A-chronic, published realization, B-chg3: pi_S 1.03%, tree HAR 1.04% / gated 0.03%, state error 1.04%.

(marked row) A-chronic, published realization, B-chg3 (copies share the slot's erasure probability): pi_S 1.07%, tree HAR 1.07% / gated 0.03%, state error 1.07%.

(marked row) A-chronic, published realization, B-conf2: pi_S 0.61%, tree HAR 0.62% / gated 0.03%, state error 0.62%.

(marked row) A-chronic, published realization, B-conf7: pi_S 0.06%, tree HAR 0.07% / gated 0.01%, state error 0.07%.

(marked row) A-chronic, published realization, B-rep2: pi_S 1.32%, tree HAR 1.33% / gated 0.06%, state error 1.33%.

(marked row) A-chronic, published realization, B-rep3: pi_S 0.61%, tree HAR 0.62% / gated 0.03%, state error 0.62%.

(marked row) A-chronic, published realization, B-rep3 (copies share the slot's erasure probability): pi_S 0.67%, tree HAR 0.67% / gated 0.03%, state error 0.67%.

(marked row) A-chronic, published realization, B-sod1: pi_S n/a%, tree HAR n/a% / gated n/a%, state error n/a%.

(marked row) A-chronic, published realization, B-sod3: pi_S n/a%, tree HAR n/a% / gated n/a%, state error n/a%.

(marked row) A-chronic, published realization, mode Tok: pi_S n/a%, tree HAR n/a% / gated n/a%, state error n/a%.

## S4

S4.1 A LoED link is the reception record of one gateway for one device. A LoRaWAN network server combines the receptions of every gateway in range, so for a network that receives this gateway's frames a link's loss is an upper bound on the device's network-level loss. All 22 links were received by one gateway; 20 of them have a median RSSI between -109 and -106 dBm, at the edge of its range; the links share that gateway and are not independent channels.

S4.2 A Gilbert-Elliott model fitted to each of the 22 links gives a stationary loss of 10.3 to 95.4% and a mean bad-state sojourn of 1.1 to 3118.4 slots; on 21 of 22 links P(loss | loss) exceeds P(loss | delivery) by fewer than 15 points, i.e. they lie near the memoryless family of the sweep; 1 lie outside the grid (loss above 95%); and 19 lie nearest to a channel where the belief gate met the usefulness criterion. 10 of 22 links resemble the burst regime (0000024b0b031c97_00715eb0_1587782276, 0000024b0b031c97_017279e8_1587779358, 0000024b0b031c97_14000000_1587778829, 0000024b0b031c97_14000004_1587779090, 0000024b0b031c97_14000005_1587777163, 0000024b0b031c97_20000017_1587776616, 0000024b0b031c97_2000008b_1587777545, 0000024b0b031c97_2000008c_1587778776, 0000024b0b031c97_200000f0_1587776549, 0000024b0b031c97_20000111_1587778577).

S4.4 LoED cannot give a network-level loss pattern for these devices: 19 of the 22 were heard by no other LoED gateway during their link span, and for the other 3 a union over gateways changes the loss by at most 0.109 points. For a network that receives this gateway's frames, the single-gateway loss is an upper bound on the network loss of these devices.

S4.3 is computed at the combined analysis (out_links/readings_links.md).
