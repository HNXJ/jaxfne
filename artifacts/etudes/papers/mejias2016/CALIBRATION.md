# mejias2016 calibration record (RESIDUAL_PROTOCOL.md, Records)

Status: P2 (smoke pilot, seed 0, unscored; B8). No comparison claim: the
pilot shows the route runs end to end only. Every number below is reopened
from `scratch/mejias2016_pilot/manifest.json` (checklist R2); verdicts use
the status tags (checklist R3).

## P2 smoke pilot (seed 0, unscored, B8)

Engine: lif stand-in S1 (`PORT_SPEC.md`; gap G1: no rate emitter). Route:
single-area two-layer module, n=20 per layer (40 cells), T=1.0 s, dt=0.5 ms
(2000 steps), CPU, float32, poisson 400 Hz / 2 mV, seed 0. Wall 3.2 s total
(construct 2.37 s, simulate 0.70 s); outputs under
`scratch/mejias2016_pilot/` (gitignored).

Measured values (reopened from the manifest): spikes 561; rate_hz 14.025;
cv_isi 0.6739; kappa 0.0726; active_fraction 1.0; spectral_peak_excess
1.2829; label "irregular"; layer_rates_hz L23 14.55, L56 13.5. V finite
(asserted in `run`). Verdict: runs (no score, no band).

## Rate smoke (seed 0, unscored; G1 closed)

Engine: core `rate` route (`jaxfne/emitters_rate.py`,
`jaxfne/_construct_rate.py`; PORT_SPEC.md row 1). Route: single-area
single-layer pair, 2 cells (1 E + 1 I), T=20.0 ms, dt=0.5 ms (40 steps),
CPU, float32, no Poisson drive, seed 0 (the `test_wilson_rate_emitter`
fixture, observed from this tree).

Measured values (observed from the run): rates shape (40, 2); finite True;
min 0.2962, max 4.5474, mean 3.0054; spikes 0 (the route emits none; rates
ride `V_m`); `metadata["emitter_family"] == "rate"`; n_edges 2,
n_floored_to_one_step 2 (no declared delay on the fixture rule).
Verdict: runs (no score, no band).

## Multi-layer two-area rate-route B8 pilot (seed 0, unscored)

Engine: core `rate` route (`build_rate_spec(two_area=True, sigma=0.3)`,
`transfer="x_over_one_minus_exp"`, `tau_ms=6/15` in `L23`, `30/75` in `L56`,
`V1<->V4` FF/FB, `T=2.0 s`, `dt=0.5 ms`, `4000` steps, `cpu`, `float32`,
raw output under `/home/hamm/.cache/claude-tmp/track2_pilots/mejias2016`).
Wall: `construct 0.964 s`, `simulate 0.233 s`.

Measured values (observed): `n=8` units, all finite; `v1_l23_mean=0.8080`,
`v1_l56_mean=0.8171`; `l23_peak_hz=7.0 Hz`, `l56_peak_hz=3.0 Hz`;
`dai_10hz=0.01424`, `dai_40hz=0.04851` (uncalibrated weights under `G6`;
prior to upstream code recovery). Verdict: runs (no score, no band).

## Upstream OpenSourceBrain Weight Recovery (`v0.5.17` Batch 2)

`build_mejias_original_rate_spec` recovers the exact `OpenSourceBrain/MejiasEtAl2016`
(`Matlab/fig{2,3,5}/parameters.m`, `trial.m`, `trialstat.m`) weights (`J=[[1.5, -3.25], [3.5, -2.5]]`,
`J2e=1.0`, `J5i=0.75`, `FF V1_L23E->V4_L23E=1.0`, `FB` `2*s=0.1` / `1-s=0.95` / `0.5` / `0.5`,
`tau=[6, 15, 30, 75] ms`, `dt=0.2 ms`, `I_E=8.0`) through `NeuronalTensor` + `AreaConnection`
with `w_scale = sqrt(total neurons)` (`2 * sqrt(2)` for two areas, `2` for one) and `allow_self=True` on
self-loops, verified against `rate_edge_arrays(model)["weight"]` for two areas in
`test_mejias_original_rate_spec_weight_parity_and_rhythm_separation` and for one area in `fig3/test_fig3.py`.

Correction, 2026-12-24: until this date the one-area network also used `2 * sqrt(2)`, so its weights were `sqrt(2)`
too large (1.5 became 2.12). Only the isolated-layer check in the first test above used it; every stored run of this
builder has two areas and is unaffected.

## Linearized Eigenmode & Transfer-Function Analysis (`H(iw) = (iwI - J)^-1 B`)

1. **Simulator validation (`test_linearized_transfer_psd_matches_core_rate_simulator`):** At small noise (`sigma=0.01`, `dt=0.25 ms`, `8.0 s`, `x_over_one_minus_exp` with `phi'(0)=0.5`), analytical `transfer_psd` matches simulated `jaxfne` `emitter="rate"` `rate_welch_psd` over `2–80 Hz` with `log10_psd_corr = 0.9486` and `median_ratio(sim/ana) = 0.9098`.
2. **Mechanistic sensitivity (`build_mejias_linear_circuit`, `tau_L23=(3.5,4.0) ms`, `tau_L56=(14,16) ms`):**

| Case | Stable | Max Re($\lambda$) ($\mathrm{s}^{-1}$) | Oscillatory eigenmodes (Hz) | `asym_10hz` | `asym_40hz` |
|---|---|---|---|---|---|
| `nominal_FF_FB` | `True` | `-52.09` | `7.55, 7.89` (`L56`), `30.06, 31.10` (`L23`) | `-0.692` | `+0.819` |
| `zero_interlaminar` | `True` | `-51.79` | `7.66, 30.65` (unsplit) | `-0.692` | `+0.831` |
| `strong_interlaminar` | `True` | `-53.32` | `7.56, 8.25, 29.58, 31.13` | `-0.673` | `+0.806` |
| `weak_EI_loop` (`w_ei=0.8`) | `True` | `-50.87` | `1.98, 2.52, 7.45, 8.98` | `-0.081` | `+0.792` |
| `fb_dominated` | `True` | `-52.13` | `7.60, 7.85, 30.18, 30.97` | `-0.993` | `-0.659` |

**Mechanistic conclusion:** Local E–I loop gain (`w_ei`) and `tau` set the `L23` gamma (`~30–31 Hz`) vs `L56` alpha (`~7.6–7.9 Hz`) damped-focus eigenmodes; interlaminar coupling splits area modes without flipping directional asymmetry; laminar-specific FF (`L23E->L23E`) vs infra-weighted FB (`L56E->L56/L23`) sets `asym_40hz > 0` and `asym_10hz < 0`.

## Poles vs Residues & Analytical Modal Sensitivities ($H(s) = \sum_j \frac{C v_j w_j^\top B}{s - \lambda_j}$)

1. **Cross-areal modal residues & damping quality factors (`pole_residue_decomposition`, nominal two-area circuit):**
   - **Gamma modes (`31.10 Hz`, $\mathrm{Re}=-207.99\text{ s}^{-1}$, $Q=0.470$; `30.06 Hz`, $\mathrm{Re}=-205.44\text{ s}^{-1}$, $Q=0.460$):** $\|R_\gamma(\mathrm{V1}\to\mathrm{V4})\|_F = 1.439$ vs $\|R_\gamma(\mathrm{V4}\to\mathrm{V1})\|_F = 0.023$ (**62× FF-dominated**).
   - **Alpha modes (`7.89 Hz`, $\mathrm{Re}=-52.09\text{ s}^{-1}$, $Q=0.476$; `7.55 Hz`, $\mathrm{Re}=-52.34\text{ s}^{-1}$, $Q=0.453$):** $\|R_\alpha(\mathrm{V4}\to\mathrm{V1})\|_F = 0.804$ vs $\|R_\alpha(\mathrm{V1}\to\mathrm{V4})\|_F = 0.011$ (**74× FB-dominated**).
   - **Strong-damping qualification:** All oscillatory modes have $Q = |\mathrm{Im}\,\lambda|/(2|\mathrm{Re}\,\lambda|) \approx 0.45\text{--}0.48 < 0.5$; these are strongly damped noise-driven resonances, not sustained autonomous oscillations.
2. **Top analytical pole sensitivities ($\frac{\partial \lambda_j}{\partial W_{ab}} = \frac{1000\,g_{\mathrm{slope}}}{\tau_a} w_{j,a} v_{j,b}$, verified vs finite differences):**
   - Gamma mode (`31.10 Hz`): `V4_L23E -> V1_L23E` ($|\partial\lambda/\partial W| = 317.2$, $\partial f/\partial W = -15.71\text{ Hz}$), `V4_L23E -> V1_L23I` ($293.8$, $-34.00\text{ Hz}$), `V4_L23I -> V1_L23E` ($292.7$, $+34.00\text{ Hz}$), `V4_L23I -> V1_L23I` ($271.0$, $-40.09\text{ Hz}$).
   - Alpha mode (`7.89 Hz`): `V1_L56E -> V4_L56E` ($88.2$, $-13.80\text{ Hz}$), `V1_L56I -> V4_L56E` ($82.3$), `V1_L56E -> V4_L56I` ($80.7$), `V1_L56I -> V4_L56I` ($75.3$).
3. **Generation vs expression (`generation_vs_expression_demo`):** On the identical circuit poles ($\lambda_\gamma = -207.99 + i\,195.40$), standard `V1_L23E` readout has $\|R_\gamma\|_F = 0.1339$, whereas an observation vector $C_\perp$ orthogonal to $v_\gamma$ suppresses $\|R_\gamma\|_F$ to `2.32e-16` (`> 5e14x` reduction) without altering any intrinsic pole.

## Provenance

- Code SHA: (fill; one SHA per output directory, enforced by
  `mejias2016_api.write_run` via `lane_kit`).
- Backend, dtype, seeds: (fill per run; float32 default, one float64 check per
  scored result, checklist P3).

## 1. Estimand table

e = |z - y| / |y| (absolute error for estimands near 0, with the scale named).

| Id | y (paper) | z at theta0 | z at theta* | e | Band |
|---|---|---|---|---|---|
| (fill) | | | | | |

## 2. Simplifications, fidelity fixes, X forms (checklist F1-F4)

- (fill: each step with its file and seed; a fidelity fix carries a test
  that fails on the code before the fix)

## 3. D (degrees of freedom, declared before any fit)

- (fill: each parameter with its range and reason; never a parameter the
  paper states exactly, unless declared as a deviation with a reason)

## 4. Held-out result and claim (checklist P6)

- Fit on seeds 1-3, score on held-out seeds 4-8. Claim: "reproduced after
  calibration of [theta in D] (post hoc), held-out seeds 4-8" or "needs X:
  [form], |a| = ...".
