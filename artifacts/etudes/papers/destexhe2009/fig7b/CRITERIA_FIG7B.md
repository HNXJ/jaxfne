# Destexhe (2009), Fig. 7B: criteria

Written 2026-12-25, before any run of this design. Unsigned draft: the results are scored by these rules and stay
marked unsigned until the owner signs.

**Question.** Does making 5 % of the excitatory cells rebound-bursting (LTS) keep a cortical network of 500 cells
active for longer than the same network without them?

**Paper.** Fig. 7B: N = 500, 5 % LTS, sustained asynchronous irregular activity, CV of the interspike intervals
2.07, pairwise correlation 0.05, one network. Fig. 9: smallest network with such activity 1800 cells at 0 % LTS and
300 cells at 5 %.

## Network

From the authors' script (ModelDB 126466, `demo_cx05_N500b_LTS.py`, read as data): 400 excitatory and 100 inhibitory
cells; connection probability 0.08, at most 32 excitatory and 8 inhibitory inputs per cell; 6 nS and 67 nS; decay 5 ms
and 10 ms; reversal 0 and -80 mV; delay and step 0.1 ms; start at -60 mV with no adaptation current. The first 100
excitatory cells receive 20 random inputs each (mean interval 70 ms, 6 nS) for 50 ms, then nothing. Total time 5000 ms.
Each excitatory cell is marked with probability 0.05.

| Arm | Marked cells | Other excitatory cells |
|---|---|---|
| `none` | a = 1 nS, b = 5 pA | a = 1 nS, b = 5 pA |
| `lts` | a = 20 nS, b = 0 | the same |
| `b0` | a = 1 nS, b = 0 | the same |

For one seed the three arms share wiring, kick and marked cells. `b0` removes spike-triggered adaptation without adding
rebound, so it separates the two changes that turn a regular cell into an LTS cell.

Seeds 201 to 210; none was used before in this folder. The unit is one seed (one network). No seed is dropped or added.

## Measures

- Survival time: time of the last spike of any cell, from the start of the run, at most 5000 ms.
- Alive: at least one spike in the last 200 ms.
- CV and correlation: `cv_isi` and `pairwise_cc_binned_disjoint` (5 ms bins) from 50 to 5000 ms, in alive `lts` runs.

## Rules

| Id | Rule |
|---|---|
| S1 | `lts` survives strictly longer than `none` in at least 9 of 10 seeds (one-sided sign test, p = 0.011); a tie counts against |
| S2 | `lts` survives strictly longer than `b0` in at least 9 of 10 seeds; a tie counts against |
| S3 | at least 8 of 10 `lts` networks are alive, and at most 2 of 10 `none` networks |
| S4 | median CV of the alive `lts` runs within 10 % of 2.07, and median correlation between 0 and 0.1; with fewer than 3 alive runs it fails |

S1 and S2 carry the lesson. All four pass: it holds. S1 and S2 pass and S3 or S4 fails: it holds with a condition, which
is named. S1 passes and S2 fails: partly, because the gain is not specific to rebound. S1 fails: it fails.

Reported, not scored: `none` and `lts` again at a step of 0.05 ms (delay kept at 0.1 ms), firing rates, and the number
of marked cells. If S1 changes at the smaller step, the result says so beside the verdict.
