# Timescales of a self-similar circuit with separate E and I cells

Theory for question Q1 of `SPEC.md`, written 2026-12-22, before any spiking run. Section 4 of the spec treats a module as one population.
A module has E and I cells, and long-range input reaches both. This note gives the modes for that case and what they predict.
Numbers come from `ei_modes_check.py` (output `ei_modes.json`). Everything here is linear rate theory.

## Setting

Modules are leaves of a `b`-ary tree of depth `d`. For rates `x = (E, I)` in each module, `T dx/dt = -x + W x + noise`, `T = diag(tau_E, tau_I)`.
The input a module receives in total from distance `h` is a 2x2 matrix `K_h`, spread evenly over the modules at that distance:

- local, `h = 0`: E to E `a_0`, E to I `c_0`, I to E `-B`, I to I `-D`;
- long range, `h >= 1`: E sources alone, E to E `a_h`, E to I `c_h`.

## Result

1. **Modes.** All eigenvalues come from `d + 1` matrices of size 2x2: `Lambda_l = sum_{h<=l} K_h - K_{l+1}/(b-1)` with multiplicity
   `(b-1) b^(d-l-1)`, and `Lambda_d = sum_h K_h` once. (Direct eigenvalues agree to 2.4e-15; without the sibling term the error is at least 0.0176.)
2. **One number per level.** With `A_l`, `C_l` the E columns of `Lambda_l`, `det(1 - Lambda_l) = (1 - A_l)(1 + D) + B C_l`. This is linear in the long-range
   input, so it equals `(1 + D)` times the value for one population with coupling

   `k_h = a_h - c_h B/(1 + D)`:

   direct excitation minus the inhibition it recruits. The slow rate of level `l` is `det_l / (tau_E (1+D) + tau_I (1-A_l))` near `det_l = 0`.
3. **Exponent.** For `a_h`, `c_h` proportional to `rho^h` and `k_h > 0`, successive timescales near criticality differ by `1/rho`, and one module's spectrum falls as
   `f^-alpha`, `alpha = 2 - ln b/ln(1/rho)`, for `rho^2 < 1/b`. The local E-I circuit moves the corner frequencies and leaves `alpha` unchanged. (Fitted slopes within 0.011 on five trees.)
4. **Critical ratio.** At `c_h/a_h = (1 + D)/B` every level has the same determinant: long-range input no longer orders the slow modes (their timescales
   still differ a little, because `A_l` enters the slow rate in point 2) and the slope is that of one time constant (2.000 on the same trees). Above it `k_h < 0` and the order inverts: patterns shared by distant modules decay faster than local ones.
5. **Oscillation limit.** The slow mode at the top is reached without oscillation if and only if `tau_I B C_d < tau_E (1 + D)^2`. Otherwise the trace changes sign first.
   (60 of 60 values of `tau_I`, both outcomes present.)

## Relation to earlier work

The critical ratio is not new. Li and Wang (2022, doi:10.1073/pnas.2110274119) define `delta = mu_EE/mu_IE - w_EI/(w_II + 1/beta_I)` and call
small `delta` the detailed balance of long-range excitation and local inhibition; with `B = beta_E w_EI`, `D = beta_I w_II` it is zero exactly at the ratio in point 4.
Their published parameters give `delta = 0.038`, and 0.378 for strong amplification (they state 0.38), so 2.9 % and 18.7 % of the long-range E to E input is net excitation.

The two accounts use the balance in opposite ways:

| | Li and Wang | this note |
|---|---|---|
| Areas | differ: a gradient of excitation | identical |
| Origin of the timescales | each area's own circuit | patterns shared across levels of the tree |
| Role of `delta` near 0 | needed: keeps slow modes local | removes the ladder |
| Role of `delta > 0` | mixes the areas' timescales | creates the ladder |

So raising long-range E to I input at fixed local circuits separates them: it should sharpen a hierarchy that comes from a gradient and flatten one that comes from the tree.
Both can act together. No search was exhaustive: the closed form for an ultrametric E-I network and this contrast were not found in the three searches
made on 2026-12-22, which is not evidence that they are new. Closed-form spectra of ultrametric networks as such are known.

## Predictions for the spiking network, fixed now

The circuit is the fractal kernel with adaptive exponential neurons. The two gains `B` and `D` are measured first, on an isolated module (`d = 0`), from the
rate responses to small current steps on E and on I at the working point. They give a predicted critical ratio `r* = (1 + D)/B` with no free parameter.

Then trees with `b = 2`, one `rho`, one total long-range E to E input, and `c/a` at `0.5 r*`, `r*` and `2 r*`. External drive is adjusted so that
E and I rates match across the three within 10 %. A long-range rule of the kernel also gives a module some input from itself (level 0); the local
in-degree is lowered by that amount, so the total local coupling is the same in all three.

- **P1.** The timescale of the difference between two halves of the tree at level `l`, from the autocorrelation of the summed rates, rises with `l` at `0.5 r*`,
  is flat at `r*` (ratio of top to bottom between 0.8 and 1.25) and falls with `l` at `2 r*`.
- **P2.** At `0.5 r*` the order of the levels disappears when the long-range sources are drawn at random over modules with the same degrees.
- **P3.** A second module with stronger I to I coupling has a larger `r*`, and its flat point moves with it.

P1 fails if the levels keep their order at `r*`, or if the flat point lies outside `[0.7 r*, 1.4 r*]`. The slope `alpha` is reported without a threshold: it needs a network close
to criticality, and a spiking circuit at the working point may be far from it. The range of the ladder is `(1 - lambda_0)/(1 - lambda_d)`, so it is computed from the measured
gains before the run and the test is made only where it exceeds 1.5.

### Amendment, 2026-12-22: P1 is tested on count variances first

Written after pilot runs of spiking networks had been seen (seed 1), and before any run used as evidence.

- "Ratio of top to bottom" in P1 means the timescale of level `d` over that of level 0.
- At `r*` the determinants of all levels are equal, the timescales are not. In the linear theory with `tau_E` 20 ms, `tau_I` 10 ms, `B` 1.2, `D` 0.5,
  `rho` 0.5 the ratio falls as the ladder gets longer (range at `0.5 r*` from 1.5 to 6): from 0.99 to 0.87 if the slowest level at every ratio has 0.5 s,
  from 0.97 to 0.71 at 0.2 s, and from 0.93 to 0.40 at 0.1 s. So the limits 0.8 to 1.25 follow from the theory only for slow networks; for
  faster ones the measured ratio has to be compared with the exact one.
- The spiking modules oscillate at about 70 Hz, which the two-exponential estimator of `timescales/` does not describe.
- The first test of the direction therefore uses the slow count variance of each level, `F_l ~ 1/det_l^2` at zero frequency, which is flat at `r*` exactly. Its
  limits are its own (between 1/1.6 and 1.6 at `r*`) and stand with the other criteria in `regime/README.md` (branch `_temp_jdna_fractal_regime`).
  The limits of P1 on timescales are unchanged and untested.

### The timescale estimator

`timescales/level_timescales.py` was frozen (`bfa5a3c4`) before its validation on seeds 100 to 199 (`level_timescales.json`). The records come from the
linear model it assumes, with Poisson counts added; it has not been validated on spiking networks. With trees of depth 4 to 7, a slowest level of 0.5 s and 300 s of data,
each of the three conditions is called right in at least 95 % of 100 seeds for ladder ranges up to 2, in at least 91 % up to 4, and in 79 to 89 % at range 6; the
call at `r*` is the hard one. Timescales are then right on average within 4 % for ranges up to 4. At range 6 and `2 r*`, where the slow and fast parts of a level
come close, they are overestimated by up to 0.37 in the logarithm; the order of the levels is still right.

Linear theory leaves out: synaptic delays and receptor time constants, adaptation (which adds a slow negative feedback of its own), spiking noise that changes with the rate, and plasticity. Runs are made with plasticity off.
