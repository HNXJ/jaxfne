# Which way does activity grow along the tree? (question Q1 of SPEC.md)

Status: criteria fixed 2026-12-22, before any run on seeds 2 to 6 and before any look at the count variance of design B.

## Question and estimand

A fractal genome fixes how much excitation a cell receives from every tree distance `h`. Two sums decide the slow dynamics of level `l`:
the gain from E to E cells (`A_l`) and from E to inhibitory cells (`C_l`), where the input of level `l + 1` enters with the opposite sign.
With all inhibition local (`B` onto E, `D` onto inhibitory cells),

    det_l = (1 - A_l)(1 + D) + B C_l ,        F_l = [f0_E (1 + D)^2 + f0_I B^2 (r_I/N_I)/(r_E/N_E)] / det_l^2 .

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

## What the pilots showed (seed 1, not evidence)

- Design A after trimming, 20 s: 0.5 `r*` 1.7, 4.1, 9.5, 23, 37, 114 against 2.1, 4.7, 9.7, 18, 29, 50 predicted; `r*` 3.1, 2.9, 3.4, 1.6, 3.7, 3.3
  against 3.4 to 3.8; 2 `r*` 23, 1.9, 1.1, 0.9, 0.4, 0.6 against 17, 2.3, 1.3, 0.9, 0.8, 0.7; shuffled 2.6 to 3.4, then 68, against 3.4, then 43. The
  limits above were set after seeing these numbers; the top level of the 0.5 case (determinant 1.8) misses by a factor 2.3.
- A design with weaker inhibition onto inhibitory cells (mean 6 and 3 nS, `D = 3.4`) has a second state at 50 to 60 Hz. At 0.5 `r*` it went there from
  every start tried: full drive, working conductances, a ramp from 90 % drive, and a ramp from silence through 85 %. It was dropped.
- Every module oscillates at about 70 Hz (E and inhibitory cells). The static theory does not contain this; `modes_delay.py` puts a damped mode there.

## Files

`transfer.py` rates of unconnected cells; `design.py` genomes from them; `trim.py` drive correction; `slopes.py` precise slopes and `f0`;
`network_run.py` one run; `ladder.py` measured and predicted `F_l` (`test_ladder.py`); `evaluate.py` the criteria; `meanfield.py`,
`modes_delay.py` fixed points and modes. `genomes/A`, `genomes/B`: the eight genomes as run (drives trimmed); `data/`: the transfer table, the
designs (before the trim) and the single-cell slopes.

This is a statement about a circuit model with these cells and this wiring, not about a brain.
