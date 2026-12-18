# zhang2025_spatial_predictive: port specification (draft for owner review)

Source record: `SOURCE_P1.md`. Preregistration: `PREREG.md` (draft, not scored). Status: design only; no scored run.

The paper is experimental (two-photon calcium imaging in mouse V1 and higher areas). No model is published. This port is therefore a construction: each element below is either a reported quantity (R), an inferred or declared choice (D), or a jaxfne route (J). Every choice is listed so the owner can challenge it before scoring.

## 1. Model form

- **Neurons:** AdEx point neurons, E and I types, per spatial population (route J: `jaxfne.emitters_adex`, `adex_step`). Reason: AdEx is the reduced model the standard names for 2-Ca or imaging proxies. Parameters: D (standard AdEx regular-spiking E and fast-spiking-like I values; declared, not fitted to the paper).
- **Sheet:** a 2D grid of positions with E and I neurons, one spatial population per cell class A, B, C, D, and G (non-stimulus). Scored network size: D (proposed 4,000 neurons, 80% E). Paper recorded 5,846-22,711 neurons across areas; population size is not a replication target, only the per-class response statistics.
- **Input:** each stimulus is a sparse binary spatial pattern over the sheet (D: 25% active, as in the prelim). The paper uses natural images; the spatial pattern is the model stand-in (D). Novel stimulus N is a new random pattern never presented before training.
- **Timing:** VR-equivalent slot = 1.67 s per landmark (R: 300 px at 180 px/s, C3 window approx 1,667 ms); static slots use the reported durations (R: 2, 1, 3, 1 s for A1B2C3G4; 1, 2, 1, 2, 3 s for A1B2A3C4G5).
- **Training:** D: reduced to 40 standard trials for the scored run (paper: 5-7 days of standard sequence, 100-300 trials per day). The reduction is a declared deviation and is shown to be sufficient in the smoke run (PREREG §5).
- **Cell classes:** assigned from C3 training trials only, peak-time window (R: "C3 train trials", Methods). No test-trial information is used.

## 2. Mechanisms compared (matched constraints)

All five conditions share the same sheet, input, timing, observation model, seeds, and training trial count. They differ only in the added term.

| Id | Condition | Added term | Route |
|---|---|---|---|
| M0 | base | none (static feedforward + recurrent synapses) | J (AdEx, synapse in `jaxfne`) |
| M1 | synaptic | short-term synaptic depression on recurrent E synapses | GAP: no verified public route; in-lane implementation, must be unit-tested before use |
| M2 | H-state | slow spike-driven per-neuron state H (tau_H 2 s), subtracted from input | GAP: no public spike-driven H rule for AdEx verified; `jaxfne.hdp_rule` registry is a candidate carrier (route check pending) |
| M3 | ephaptic | distance-weighted voltage coupling Phi = alpha M (v - v_rest) | J: `jaxfne.hdp_rules_ephaptic` (`ephaptic_kernel`, `ephaptic_rule_params`, `ephaptic_field`) |
| M4 | combined | M2 + M3 | J + GAP as above |

Matched constraints: same N, same connectivity seed, same input seeds, same observation model, same number of training trials, same free-parameter budget. Each mechanism's strength parameter is calibrated on pilot seeds (0-2) only, then frozen (PREREG §4). Mechanism superiority is not presupposed; the prediction is which conditions reproduce the panel pattern.

## 3. Observation model (explicit calcium pathway)

The paper's signals are GCaMP8s fluorescence processed by Suite2p, then deconvolved to spike estimates (R). The port reproduces that chain in two domains:

1. **Spike domain (primary, panels labelled "Est. spikes/s"):** model spike rate per cell class, smoothed by a 100 ms causal window, compared to the paper's deconvolved trace. This is the rate-matched analogue (R: axes in spikes/s).
2. **Calcium domain (secondary, for significance tests):** F(t) = g * (s * k)(t), k a double-exponential kernel with rise tau_r and decay tau_d, sampled at the frame rate (R: 3.17 Hz VR, 30 Hz static), plus Gaussian noise sigma_F, then normalized as dF/F relative to the gray or baseline window (R: baseline [-150, -50] px or final 100-200 ms of gray). Parameters: tau_r and tau_d are NOT reported by the paper, so they are D: tau_d in {0.3, 0.6, 1.0} s as a sensitivity sweep (no single value chosen by fit to panels); g fixed on pilot seeds to match the reported Est. spikes/s range (R, approx 0.2-4.5 in Figures 1-3).
3. **Cell selection and ROI filter:** D-equivalent of SNR > 0.3 is applied to model traces (the same filter definition as Methods, applied to the calcium domain).

## 4. Statistics mirror

- Paired two-sided t-tests across "mice" (R). A model mouse = one independent network instance (distinct connectivity and input seed), n equal to the paper's panel n (SOURCE §3).
- No multiple-comparison correction, as in the paper (R). This is reported as a limitation, not corrected.
- Baselines and windows as the paper states, in the spike domain and the calcium domain.

## 5. Routes and gaps before scored execution

- GAP-1 (synaptic depression, M1): no verified public route. Needed: implementation plus a unit test on a known depression time constant.
- GAP-2 (H-state, M2/M4): no verified public spike-driven H route for AdEx. Needed: a tested rule that realizes H and its readout.
- GAP-3 (ephaptic kernel scale): the kernel uses positions in arbitrary units; the spatial scale must be declared (D) and checked to produce a nonzero, not runaway, effect. Earlier runs in the summary model showed runaway above alpha 0.1 (non-AdEx, preliminary).
- GAP-4 (AdEx parameters): values declared, not from the paper. Sensitivity check needed on ±20% changes.

## 6. Resource bounds (proposed; owner to confirm before scored run)

- Per scored network: N = 4,000; dt = 0.1 ms; simulated time per mechanism per mouse = 40 training trials + 60 test trials, about 8 s each (about 800 s total).
- CPU bound: at most 30 minutes CPU per (mechanism, mouse); total for 5 mechanisms x up to 8 mice = at most 20 CPU hours, run detached and checkpointed.
- Memory bound: at most 8 GB per run.
- Build once per (mechanism, mouse), reuse across trials (repo rule: reuse built models).
- Smoke run (N = 400, 40 trials) before scoring; its wall time is recorded but does not change bounds.

## 7. Known deviations from the paper (declared)

- Natural images replaced by sparse random spatial patterns (D).
- Training reduced from days to 40 trials (D).
- Population size reduced from 5,846-22,711 to 4,000 (D).
- Behavior (running, pupil) not modeled; behavior panels exempt (SOURCE §6).
- Retinotopic mapping not modeled (exempt).
- Indicator kinetics not reported; swept (D).
