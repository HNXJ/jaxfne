# Which way does activity grow along the tree? (question Q1 of SPEC.md)

Status: criteria fixed 2026-12-22, before any run on seeds 2 to 6 and before any look at the count variance of design B. Scored once, the same day: R1, R3 and R4 pass in both designs, **R2 fails in both** (see Result).

## Question and estimand

A fractal genome fixes how much excitation a cell receives from every tree distance `h`. Two sums decide the slow dynamics of level `l`:
the gain from E to E cells (`A_l`) and from E to inhibitory cells (`C_l`), where the input of level `l + 1` enters with the opposite sign.
With all inhibition local (`B` onto E, `D` onto inhibitory cells),

    det_l = (1 - A_l)(1 + D) + B C_l ,        F_l = [f0_E (1 + D)^2 + f0_I B^2 (r_I/N_I)/(r_E/N_E)] / det_l^2 .

This `F_l` holds at frequency zero. All predictions of `F_l` integrate the same expression over the 500 ms window (`ladder.predicted`), which changes it by up to 13 % (17 % with the slopes in the network); the responses of the second question use frequency zero.

Estimand: `F_l`, the variance of the E spike count of a level-`l` contrast in windows of 500 ms over the mean count of one module.
Independent Poisson cells give 1. If long-range E to I drive over E to E drive equals `r* = (1 + D)/B`, `det_l` is the same at every level;
below `r*` large scales fluctuate most, above `r*` small ones do.

`B`, `D` and the two gains come from unconnected cells (`transfer.py`, `slopes.py`) and the declared degrees; `f0` is the Fano factor of an
unconnected cell. Nothing is fitted to a network. The measured mean rates of a run enter the prediction, because a gain caused by spikes
grows with the presynaptic rate.

## Networks

| | design A | design B |
|---|---|---|
| tree | `b = 2`, `d = 5`, 32 modules, `rho = 0.6` | `b = 3`, `d = 3`, 27 modules, `rho = 0.7` |
| target rates E, inhibitory | 4, 8 Hz | 4, 10 Hz |
| mean inhibition onto E, inhibitory cells | 9, 9 nS | 9, 12 nS |
| E to E gain, local and long-range | 0.15, 1.2 | 0.1, 1.1 |
| seen before the criteria | all of `F_l`, seed 1 | mean rates alone, seed 1 |

Four genomes per design: ratio 0.5, 1 and 2 times `r*`, and the 0.5 case with the same degrees spread over all modules ("shuffled"). The
external drives were corrected once from the mean rates of seed 1 (`trim.py`; design B then ran at 3.6 to 4.1 and 9.9 to 10.0 Hz). 1000 cells per module, 800 of them E; no adaptation; no plasticity.

## Runs

Genome seeds 2 to 6 (wiring and drive), 20 s after 1 s of warm-up, all eight genomes: 40 runs. `F_l` is averaged over the seeds. Each run is
used once. A run with an undelivered spike or a mean rate more than 15 % from its target is reported and fails its design. Seeds 401 to 405 and
411 are reserved for the kernel and are not used.

## Criteria

- **R1, direction.** At 0.5 `r*`, `F_top / F_0 > 3` in every seed; at 2 `r*`, `F_0 / F_top > 3` in every seed; at `r*`, the seed mean of
  `F_top / F_0` lies between 1/1.6 and 1.6.
- **R2, size.** In every level whose predicted determinant is at least 3, the seed mean of `F_l` is within a factor 1.5 of the prediction, and
  the median factor over these levels is at most 1.25. Levels with a smaller determinant are ill-conditioned (an error of 3 % in a gain moves
  `F` by 30 % or more); they are reported without a limit. Predicted determinants are taken at the target rates.
- **R3, wiring.** In the shuffled networks the seed means of `F_0 .. F_(d-1)` are within a factor 1.5 of each other.
- **R4, against rivals.** Over all levels, ill-conditioned ones included, the root mean square of `ln(F / F_predicted)` is less than half that
  of (a) `F_l` equal at every level, with the best constant for each network, and (b) `F_l = 1`.

R1 and R3 in both designs support "the ratio decides the direction". R2 and R4 in both support "single cells and the genome predict the
size". Design B decides whether the theory generalizes; design A alone does not.

## Result

Seed means of `F_l`, level 0 first (`data/heldout_A.json`, `data/heldout_B.json`); the ratio is measured over predicted, `*` marks a determinant below 3.

| network | A: `F_l` | A: ratio | B: `F_l` | B: ratio |
|---|---|---|---|---|
| 0.5 `r*` | 1.6 4.0 8.6 19 40 96 | .79 .89 .99 1.25 1.70* 2.57* | 1.5 3.0 5.1 12 | .86 .97 .99 1.30* |
| `r*` | 2.9 2.8 2.7 2.6 2.8 3.0 | .86 .80 .74 .70 .74 .80 | 2.1 2.0 2.0 2.2 | .87 .80 .77 .82 |
| 2 `r*` | 23 1.9 .94 .62 .50 .52 | 1.34 .84 .76 .66 .61 .70 | 4.1 1.1 .55 .40 | .96 .76 .66 .69 |
| 0.5 `r*`, shuffled | 2.8 2.8 2.7 2.8 2.7 66 | .85 .86 .84 .85 .82 1.81* | 2.0 1.9 1.9 17 | .91 .89 .90 1.61* |

| criterion | design A | design B |
|---|---|---|
| R1: top over bottom at 0.5 `r*`; bottom over top at 2 `r*`; mean top over bottom at `r*` | 35 to 75; 36 to 50; 1.06: pass | 5.7 to 11.7; 6.3 to 15.4; 1.04: pass |
| R2: largest factor (limit 1.5); median (limit 1.25) | 1.65; 1.249: **fail** | 1.51; 1.15: **fail** |
| R3: spread of the lower levels, shuffled | 1.05: pass | 1.02: pass |
| R4: error of the theory; equal levels; `F = 1` (root mean square of ln) | 0.35; 1.13; 1.94: pass | 0.24; 0.75; 1.25: pass |

The ratio of long-range drives decides which scale fluctuates most, and spreading the same connections over all modules removes the ladder. The size is not
predicted to the accuracy asked for: levels 3 and 4 of design A and level 2 of design B at 2 `r*` miss the limit, all with less variance than predicted.
All rates stayed within 15 % of their targets and no spike was lost (a run stops at the first one).

Six runs were cut off by time limits of the queue (seed 4: A `r*`, B 0.5 `r*`; seed 5: A `r*`, B `r*`; seed 6: A `r*`, A 2 `r*`). They left no data, only
the mean rates printed on the way, and were started again with the same seed and command.

**After the scoring (exploratory).** With the slopes in the network, measured for the second question, the well-conditioned levels (determinant at least 3)
all miss by a similar factor: 0.76 in design A (14 levels, 0.66 to 0.83, standard deviation of ln 0.08; its shuffled network has no measured slopes) and 0.80 in
design B (14 levels, 0.74 to 0.84, 0.05). The slopes thus seem to account for the dependence on the level. `sources.py` looks at the rest (`data/sources_A.json`,
`data/sources_B.json`): for windows of 100, 200 and 500 ms the same theory gives the variance of the inhibitory rate within 8 % on average over the levels, and the
correlation of the E and inhibitory rates within 0.19 at every level. Only the E variance is too high, by 17 to 38 %. To match it, the noise of an E cell
would have to be 0.0 to 0.5 instead of 0.80, while that of an inhibitory cell stays at 0.61 to 0.77 (unconnected cells 0.63 and 0.66).

One error of the theory is known: `f0` was measured with Poisson recurrent input, whose noise the network equations add again. Without that part `f0` is
0.55 to 0.57 (E) and 0.31 to 0.40 (inhibitory). This alone is not the explanation, because it lowers the inhibitory noise as well, which was right before. What
would lower the noise of the E cells alone is **open** (measured on single cells: The noise of a cell in its network, below). All of this was read off the scored runs and needs new seeds.

## What the pilots showed (seed 1, not evidence)

- Design A after trimming, 20 s: 0.5 `r*` 1.7, 4.1, 9.5, 23, 37, 114 against 2.1, 4.7, 9.7, 18, 29, 50 predicted; `r*` 3.1, 2.9, 3.4, 1.6, 3.7, 3.3
  against 3.4 to 3.8; 2 `r*` 23, 1.9, 1.1, 0.9, 0.4, 0.6 against 17, 2.3, 1.3, 0.9, 0.8, 0.7; shuffled 2.6 to 3.4, then 68, against 3.4, then 43. The
  limits above were set after seeing these numbers; the top level of the 0.5 case (determinant 1.8) misses by a factor 2.3.
- A design with weaker inhibition onto inhibitory cells (mean 6 and 3 nS, `D = 3.4`) has a second state at 50 to 60 Hz. At 0.5 `r*` it went there from
  every start tried: full drive, working conductances, a ramp from 90 % drive, and a ramp from silence through 85 %. It was dropped.
- Every module oscillates at about 70 Hz (E and inhibitory cells). The static theory does not contain this; `modes_delay.py` puts a damped mode there.

## Second question: how much does each level amplify a stimulus?

Status: criteria S1 to S6 and T fixed 2026-12-22, before any stimulated run on seeds 7 to 9. Scored once, the same day: all that could be evaluated hold (see Result of the stimulus; design A gives no S3 and no S1 below `r*`, because these networks left the low state, as T predicts).

The same theory says that a weak input whose pattern lives on level `l` alone comes back multiplied by `chi_l = (1 + D) / det_l`
(`ladder.amplification`), so that the relative E response is `gain * slope * chi_l`, and `response_l^2 / F_l` is the same for every level.
`level_response.py` drives one level at a time: +0.4 % and -0.4 % of the total excitation of the E cells, 500 ms each, ten pairs per level.

**Slopes in the network.** The pilots missed the prediction from unconnected cells by up to a factor 1.5. `insitu_slope.py` measures the
slope of the cells where they are: a random half of the E cells and of the inhibitory cells of every module gets more drive, the other half
less, so the recurrent input stays the same to first order. One number per cell type and genome results, `k_E` and `k_I`: the slope in the network
over that of an unconnected cell. The theory uses it for every input of the cell, inhibition included, which is an assumption.
Nothing is fitted to a level response.

| pilot, seed 1 | `k_E`, `k_I` | response by level, measured | with slopes in the network | with unconnected cells |
|---|---|---|---|---|
| A, 2 `r*` | 1.13, 1.13 | .243 .062 .043 .037 .033 .033 | .248 .063 .043 .037 .033 .031 | .160 .056 .040 .035 .032 .030 |
| B, 0.5 `r*` | 1.17, 1.13 | .068 .096 .134 .222 | .067 .095 .136 .224 | .057 .077 .103 .146 |

The correction was found after the misses were seen, so these two runs are no evidence for it.

**Why the slopes differ.** `replay_cells.py` gives unconnected cells the conductances recorded in the network (seed 1, A at 2 `r*` and B at 0.5 `r*`).
Slope as relative rate change per relative change of the total excitation, in brackets the mean rate in Hz:

| input of the unconnected cell | A, E | A, inhibitory | B, E | B, inhibitory |
|---|---|---|---|---|
| Poisson, as in `slopes.py` | 13.7 (4.43) | 11.2 (8.06) | 13.6 (4.46) | 10.6 (10.11) |
| recorded module means, private part white with the recorded variance | 14.4 (4.52) | 11.6 (8.18) | 15.0 (4.13) | 11.7 (10.03) |
| recorded module means, private part with the recorded spectrum | 15.3 (4.28) | 12.7 (8.06) | 16.4 (3.79) | 12.2 (9.93) |
| all recorded | 16.7 ± .1 (4.02) | 14.2 ± .2 (8.01) | 17.4 ± .1 (3.63) | 13.8 ± .2 (9.95) |
| in the network | 16.6 ± .1 | 12.9 ± .1 | 17.2 ± .1 | 12.5 ± .1 |

For E cells the whole recorded input accounts for the slope. The steps between the rows mix two effects, because the rate falls as well and a slower cell is more sensitive: `slopes.py` has 14.7
at 3.95 Hz for the Poisson input of design A. On a straight line through the two Poisson points the rate explains just under 30 % of the rise from the first to the fourth row in A and 45 % in B (there the line is extended below its points);
common fluctuations, spectrum and timing share the rest. For inhibitory cells the
replay is 10 % too steep. Expected cause: self-connections (1.4 to 1.5 per inhibitory cell), whose inhibition follows the cell in the network and stays fixed in a
replay. `self_connections.py` sorts the cells by them. The replayed slope does rise with self-inhibition (12.2, 13.2, 15.4 in A; 11.9, 12.8, 14.8 in B), the slope in the
network hardly changes (13.3, 12.9, 12.8; 12.7, 12.8, 12.4), but the prediction written down before, agreement within 2 standard errors for cells without
self-connections, fails: the replay of these cells is too shallow, by 4 standard errors in each design. A replay is therefore no clean measurement for inhibitory cells, and
their slope stays unexplained.

**Runs.** Seeds 7, 8, 9 (wiring, drive and patterns); design A at `r*` and 2 `r*`, design B at 0.5, 1 and 2 `r*` and shuffled: 18 runs, each used once.
`k_E` and `k_I` of each genome come from seed 1 and are fixed before the runs. An E rate above three times its target stops a run; a stopped
run fails every criterion of its design.

- **S1, direction.** Top over bottom level: above 2 in every seed at 0.5 `r*`, below 0.5 in every seed at 2 `r*`, seed mean within a factor 1.25 of 1 at `r*`.
- **S2, size.** At every level the seed mean is within a factor 1.12 of the prediction with the slopes in the network; the median factor is at most 1.05.
- **S3, wiring.** In the shuffled network of design B the levels 0 to `d - 1` respond alike, within a factor 1.25.
- **S4, against rivals.** The root mean square of the log error is less than half that of the same theory with unconnected cells, and less
  than a quarter of that of a response equal at every level (best constant for each network).
- **S5, fluctuation and response.** `ln(response_l^2 / F_l)`, with `F_l` from the spontaneous runs of seeds 2 to 6, has a standard deviation of at most
  ln 1.5 over all levels and genomes of a design, and less than a third of that of `ln F_l`.
- **S6, inhibitory cells.** Their rate change over that of the E cells (Hz per Hz) is within 0.03 of `C_l / (1 + D)` at every level.
- **T, tipping.** `meanfield.py` gives design A at 0.5 `r*` a tipping point at 9.8 Hz, and the low state is gone when all E cells get
  0.4 % more excitation. Prediction: under the same stimulus design A at 0.5 `r*` leaves the low state in all three seeds, its shuffled network in at least two,
  design B in none. In the pilots the two networks of A left after 1 and 5 pairs, B at 0.5 `r*` stayed for all 41.

S1 to S4 and S6 in both designs support "single cells in the network and the genome predict the response of every level". An earlier version of the
stimulus, one driven module at +1 %, was dropped: one module excites all levels at once, and design A at 0.5 `r*` left the low state after about 20 s.

### Result of the stimulus

Relative E response to 0.4 % more excitation on one level, seed means, level 0 first (`data/response_A.json`, `data/response_B.json`):

| network | measured | predicted, slopes in the network | predicted, unconnected cells |
|---|---|---|---|
| A, `r*` | .079 .080 .080 .081 .082 .080 | .078 .080 .081 .081 .081 .082 | .068 .070 .071 .071 .072 .072 |
| A, 2 `r*` | .233 .066 .044 .038 .034 .031 | .245 .063 .043 .037 .033 .031 | .159 .056 .040 .035 .032 .030 |
| B, 0.5 `r*` | .069 .100 .140 .208 | .067 .094 .133 .212 | .057 .077 .101 .141 |
| B, 0.5 `r*`, shuffled | .078 .075 .075 .231 | .075 .075 .075 .225 | .063 .063 .063 .147 |
| B, `r*` | .076 .074 .077 .075 | .075 .076 .077 .078 | .065 .066 .067 .068 |
| B, 2 `r*` | .112 .055 .040 .031 | .109 .054 .040 .032 | .088 .049 .037 .031 |

| criterion | design A | design B |
|---|---|---|
| S1: top over bottom at 0.5 `r*`; 2 `r*`; seed mean at `r*` | not run to the end; 0.13 to 0.14; 1.01: pass | 2.99 to 3.05; 0.28 to 0.28; 0.98: pass |
| S2: largest factor (limit 1.12); median (limit 1.05) | 1.054; 1.017: pass | 1.060; 1.025: pass |
| S3: spread of the lower levels, shuffled (limit 1.25) | not run to the end | 1.04: pass |
| S4: error of the theory; with unconnected cells; equal levels (root mean square of ln) | 0.025; 0.158; 0.486: pass | 0.030; 0.227; 0.396: pass |
| S5: standard deviation of `ln(response^2 / F)`; of `ln F` | 0.077; 1.014: pass | 0.108; 0.932: pass |
| S6: largest difference, inhibitory over E (limit 0.03) | 0.018: pass | 0.008: pass |
| T: left the low state | 3 of 3 at 0.5 `r*`, 3 of 3 shuffled: as predicted | 0 of 12: as predicted |

The theory gives the response of all 28 levels within 6.1 %. From the network it uses the two slopes of each genome, measured in seed 1, and the mean rates of the scored run; with the mean
rates of seed 1 instead, the largest error is 8.4 % and S2 still holds (`evaluate_response.py --seed-1-rates`). With the target rates it would be 38 %, at the top level of design B at 0.5 `r*`,
which is close to its critical point and runs at 3.6 instead of 4 Hz. The two networks of design A at 0.5 `r*` left the
low state in pair 1, 3 and 2 (seeds 7, 8, 9), the first pair in which all modules got more drive at once; they give no response by level, so design B alone tests the case below `r*`.

S5 says that the count variance of a level goes with the square of its response. The couplings thus account for the dependence on the level in both questions; the factor of about 0.78 that the
first one missed is common to the well-conditioned levels, so it does not lie in the long-range couplings.

Two runs (design B, 2 `r*`, seeds 7 and 8) were cut off by a time limit after 30 of their 40 pairs. They left the mean rates printed on the way and no response, and were started again with the
same seed and command.

**The noise of a cell in its network.** `private_noise.py` measures it from the counts of single cells (seed 1, 40 s; `data/private_noise.json`). The prediction written into the script before the
first run, `f_E` at most 0.55 and `f_I` between 0.58 and 0.78, **fails for both cell types**:

| network | `f_E` | `f_I` |
|---|---|---|
| A: `r*`; 2 `r*` | .62; .62 | .44; .42 |
| B: 0.5 `r*`; `r*` | .65; .62 | .41; .40 |
| unconnected cells, A; B | .80; .80 | .66; .63 |
| the same without recurrent spikes | .55 to .57 | .31 to .40 |
| asked for by the count variances | .00 to .50 | .61 to .77 |

Like for like: the counts of a cell in the network vary slightly less than those of an unconnected cell (`F_private` .76 to .79 against .80 for E, .58 to .60 against .63 to .66 for inhibitory cells), and
the source, without what recurrent spikes add, is somewhat larger in the network (last but one row).

With these sources in the theory (`sources.py --private`, `data/sources_*.json`) the E variance agrees within 3 to 11 %, but the inhibitory variance, which was right, is now too small. Predicted over
measured, geometric mean over the well-conditioned levels, 500 ms:

| network | E, with `f0` | E, `f_E` alone measured | E, `f_I` alone measured | E, both measured | inhibitory, with `f0` | inhibitory, both measured |
|---|---|---|---|---|---|---|
| A, `r*` | 1.38 | 1.28 | 1.06 | .97 | 1.07 | .75 |
| A, 2 `r*` | 1.31 | 1.23 | .99 | .90 | .92 | .63 |
| B, 0.5 `r*` | 1.25 | 1.16 | 1.00 | .90 | 1.00 | .67 |
| B, `r*` | 1.28 | 1.17 | 1.00 | .89 | 1.02 | .68 |

Most of the change in the E variance comes from the smaller source of the inhibitory cells, the same change that takes away 25 to 37 % of the inhibitory variance. If that were put back, most of the E excess would return, so
the agreement for E may be two errors that cancel. No pair of sources that agrees with single cells fits both variances; what the theory misses is **open**.
Limits: four of the eight genomes, one seed; the largest part of the correction uses a slope for inhibition in the network that is assumed (`k`), never measured; the counts of single cells were not kept.

## Files

`transfer.py` rates of unconnected cells; `design.py` genomes from them; `trim.py` drive correction; `slopes.py` precise slopes and `f0`;
`network_run.py` one run; `ladder.py` measured and predicted `F_l` and `chi_l` (`test_ladder.py`); `evaluate.py` the criteria R1 to R4;
`level_response.py`, `insitu_slope.py`, `evaluate_response.py` the stimulated runs, the slopes in the network and the criteria S1 to S6;
`replay_cells.py`, `self_connections.py` why the slopes differ; `sources.py` the noise that the theory needs, `private_noise.py` the noise that a cell has;
`meanfield.py`, `modes_delay.py` fixed points and modes. `genomes/A`, `genomes/B`: the eight genomes as run (drives trimmed); `data/`: the transfer table, the
designs (before the trim), the single-cell slopes, the slopes in the network, the scores and the replays.

This is a statement about a circuit model with these cells and this wiring, not about a brain.
