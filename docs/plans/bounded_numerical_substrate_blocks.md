# Bounded Numerical Substrate Development Blocks (JaxFNE)

Status: **Design specifications only** — scoped for consumer-driven activation without public API bloat. Follows Fable 5.2 High review (`2026-12-20`) and Block D.1/D.2 oracle results.

## Block D-Stoch (E3): Exact Stochastic Transition Laws
- **Targets:** `jaxfne/emitters_hh.py` (`ou_noise_step`), `jaxfne/emitters_rate.py`, `jaxfne/emitters_lif.py` (`poisson_conductance_step`).
- **Mathematical upgrade:**
  - Exact OU transition (replaces Euler–Maruyama stationary variance inflation `σ²/(1 - x/2)`):
    `n⁺ = μ + (n - μ) e^{-x} + σ √(1 - e^{-2x}) ξ`, `x = dt / τ`.
  - Exact Campbell-variance shot noise (removes documented `-7.58%` variance deficit at `x = 1`):
    `g⁺ = g e^{-x} + w (k φ + √(k ψ) ξ)`, `ψ = (1 - e^{-2x}) / (2x) - φ²`.
- **Verification / falsifier:** Extend `tests/test_dt_invariance_oracle.py` so stationary variance and lag-1 autocorrelation are `dt`-invariant across `x ∈ {0.01, 0.1, 0.5, 1.0}` within Monte Carlo SE. Zero public API additions (opt-in flag only if pinned legacy receipts require bit-exact Euler–Maruyama compatibility).

## Block D-Exp (E1 + E4): Unified Exponential Propagator & Multirate Coupling Order
- **Targets:** `jaxfne/emitters_adex.py`, `jaxfne/multiscale/pkpd.py`, `jaxfne/multiscale/coupling.py`.
- **Mathematical upgrade:**
  - Consolidate existing fragments (`phi_step_avg`, `zoh_lif_drive_step`, `_trace_decay_dH`, `step_kinetic_synapse`) into one private propagator `x⁺ = e^{A dt} x + dt φ₁(A dt) (b + N(x))` with closed-form `2×2` `e^{A dt}` for AdEx `(V, w)` and linear PK compartments.
  - Upgrade `simulate_coupled_system` with an optional second-order coupling mode (Strang symmetric ordering or linear interpolation of slow inputs across substeps) and typed `mean` (intensive) vs `sum` (extensive) reducers.
- **Verification / falsifier:** AdEx with `Δ_T = 0` matches exact exponential solution to rounding for `dt ∈ [0.01, 1.0] ms`; two coupled linear decays show log-log error slope `2` vs `1` in `dt_macro`.

## Block D-HybridAD (E2 + E5 + E7): Hybrid Event Sensitivities, Memory-Bounded AD & Surrogate Parameterization
- **Targets:** `jaxfne/emitters_adex.py`, `jaxfne/emitters_lif.py`, `jaxfne/emitters.py`, `jaxfne/multiscale/mechanisms.py`, `jaxfne/analysis/fisher_design.py`.
- **Mathematical upgrade:**
  - Sub-step threshold-crossing interpolation `δ = dt (v_thr - V_n) / (V_cand - V_n)` with post-reset propagation over `dt - δ`, enabling exact discrete saltation matrix gradients `Ξ = DR + (f⁺ - DR f⁻) ∇gᵀ / (∇gᵀ f⁻)` away from grazing.
  - Two-level checkpointed scan (`jax.checkpoint` over chunks matching `simulate_adex_chunks`) reducing reverse-mode memory from `O(T·n)` to `O(√T·n)`, plus forward-mode `vmap(jax.jvp)` sensitivity path for `d ≲ 50` parameters feeding directly into `fisher_design.py`.
  - Unify spike-derivative parameterization to a single width parameter in `mV` across `emitters.spike_sigmoid_beta` (`1/mV`) and `multiscale.mechanisms` (`surrogate_beta`, `mV`).
- **Verification / falsifier:** ISI error scales as `O(dt²)` vs `O(dt)` on grid; `jax.grad` of spike time wrt `I` matches analytic LIF derivative; checkpointed/forward/reverse sensitivities agree to `1e-5` relative in `float64` with `√T` peak memory scaling.

## Implementation Status & Bounded Transitive Consumer Exposure (2026-12-20)
All three blocks are implemented with backward-compatible opt-in defaults (zero new root public exports; `len(jaxfne.__all__) == 210` unchanged) and verified by analytical oracles (`tests/test_d_stoch_oracle.py`, `tests/test_d_exp_oracle.py`, `tests/test_d_hybrid_ad_oracle.py`).

| Symbol | `jaxfne-research` hits | `jaxfne` internal hits (`examples/`, `artifacts/etudes/`) | Default Compatibility |
| --- | ---: | ---: | --- |
| `_evaluate_soft_rate_targets` | `0` | `0` | Repaired (telescoping `dt`-invariant + `V_m.dtype`) |
| `Model.tune()` | `0` | `7` | Default seeds unchanged (`T56C`); CRN/reeval opt-in |
| `ou_step` | `0` | `4` | `exact=False` default bit-identical |
| `poisson_bg_conductance_step` | `0` | `0` | `exact_variance=False` default bit-identical |
| `step_compartment_pk` | `0` | `8` | `integrator="rk4"` default bit-identical |
| `simulate_coupled_system` | `0` | `9` | `coupling_order=1` default bit-identical |
| `adex_step` / `simulate_adex` | `25` | `32` | `integrator="euler"`, `substep_events=False`, `checkpoint_every=None` bit-identical |

## Explicit Numerical Admissibility Boundaries
- **`_exp_integrators.phi2`:** Uses a 5-term Horner Taylor expansion with empirically swept dtype-specific thresholds vs a 60-digit `Decimal` reference over `|z| in [1e-8, 10]`: `tau = 1e-2` in `float64` (worst-case `rel_err = 2.24e-14`) and `tau = 2e-1` in `float32` (worst-case `rel_err = 2.83e-7`, reducing the previous `1.40e-4` cancellation pocket by `~493x`).
- **`_exp_integrators.expm_2x2_step`:** Exact to rounding for non-singular `|det(A) dt²| >= sing_tol` (`1e-10` in `float64`, `1e-5` in `float32` to prevent catastrophic cancellation in `(e^{A dt} - I) / det(A)`) AND exact rank-1/rank-0 singular `A` (via Cayley–Hamilton `p = dt·b + dt²·phi2(tr(A)·dt)·(A b)`) for any `Re(λ dt)` below IEEE-754 `exp` overflow (`< 80` in `float32`, `< 700` in `float64`). In the near-singular strip `0 < |det(A) dt²| < sing_tol`, the rank-1 limit incurs bounded `O(|det(A) dt²|)` perturbation error.
- **`adex_step(..., substep_events=True)`:** Propagates `(V, w)` to crossing time `delta_ms`, applies `b_pA` jump at crossing, and propagates the remainder `dt_ms - delta_ms` with the chosen `integrator` (including `exp_current` at `Vreset_mV`). Valid for `Tref_ms == 0` or `dt_ms <= Tref_ms` (integer refractory step clamp).
- **`simulate_adex(..., checkpoint_every=K)`:** Supported when `source_feedback is None`, no delay-0 fixed-point edges, and `K` divides `n_steps`; fails closed otherwise.
- **`simulate_coupled_system(..., coupling_order=2)`:** Conserves `"sum"`-reduced extensive quantities across both half-steps (`obs_half + obs_full`), averages `"mean"` observables uniformly across both half-steps for all `n_sub >= 1` (`0.5 * (obs_half + obs_full)`), returns end-of-macro-step `obs_full` for `"last"`, and carries `obs_full` into the next step's Strang start. Unequal/non-dividing substep durations are explicitly rejected by `_validate_graph`.
