# `task-ephaptic` Unified Mathematical & Architectural Contract (v0.5.12)

Scope: freeze the unified continuous-time / discrete-step contract for `ephaptic_field` and registered `drive_bias` rules across LIF, Izhikevich, and AdEx routes prior to implementation in `0.5.12`. Baseline: `dev@ead48e54` (`v0.5.11` published `100/100`). Zero `jaxfne/` edits occur in this design step; consequential behavioral/unit/lag changes await owner rulings `E1–E5` in `artifacts/release/v0_5_12_owner_decision_packet.md`.

---

## 1. Current Defect Surface (Observed at `ead48e54`)

Two distinct mechanisms currently coexist under different semantics and lags (`jaxfne/hdp_rules_ephaptic.py:12-27`):

| Family | Route(s) | Current `drive_bias` unit | Current `alpha` unit | Current causal lag (steps) | Current status |
|---|---|---|---|---|---|
| **LIF** | `simulate_lif_edge` (`emitters_lif.py:3162-3187`), `Model._simulate_lif` (`_model_simulate.py:2877`), `simulate_lif_seed_batch` (`_model_simulate.py:3857`) | Per-step $\Delta V$ ($\mathrm{mV}$) added raw to `I_tot` after synaptic filter (`emitters_lif.py:3162-3163`) | Step increment / $\mathrm{mV}$ ($\alpha / \Delta t$ in $\mathrm{ms}^{-1}$) | **1** (`ctx.v = V_n` post-step, `:3179-3180`) | Active; scales with $\Delta t$ for fixed $\alpha$; missing `tau_m_ms > 0` validation on `make_lif_params` (`:129-178`) & `simulate_lif_edge` (`:2760-2776`) |
| **Izhikevich** | `simulate_edge_recurrent_izhikevich_hdp_registered` (`_hdp_registrable_kernel.py:378-632`), `_simulate_arrays`, `_simulate_continuation_arrays`, `simulate_batch`, `compile_step_fn` | $\mathrm{mV}/\mathrm{ms}$ entering `dv/dt` (`current_native`, `:384,423,562,603`) | $\mathrm{ms}^{-1}$ | **2** (`_apply_rule` reads pre-step `(v, u)` at `:396-398,435-437,575-577,616-618`) | Active; inconsistent 2-step lag (`Phi[1]` uses `v0`, `Phi[t]` uses `V[t-2]`) |
| **AdEx** | `simulate_adex_hdp_registered` (`emitters_adex.py:2047-2559`), `Model._simulate_adex` (`_model_simulate.py:2356`), `simulate_adex_seed_batch` (`:4006`) | Refused (`FAMILY_THETA_SUPPORT["adex"] = ("edge_weight",)` at `_hdp_family_kernel.py:67`) | N/A | Would be **1** (`apply_registered_rule_update` reads post-step `v=V` at `:2456`) | `drive_bias` refused on registered kernel; ALL HDP refused in `Model.simulate()` (`_construct_adex.py:35-98,542-558`) |

Note: `_construct_adex.py` and `emitters_adex.py:1958-2016` already implement `Simulation.source_feedback` (`Signals.q`, current feedback in $\mathrm{pA}$ from receptor currents $I_{jr} = g_{jr}(E_r - V_j)$ with self-field subtraction $C q - \mathrm{self}$). `simulate_adex_hdp_registered` refuses `source_feedback` (`emitters_adex.py:2184-2188`). `task-ephaptic` keeps `source_feedback` completely separate in API, state, and semantics.

---

## 2. Unified Continuous & Discrete Contract (Proposed for `0.5.12`)

### 2.1 Continuous Operator & Naming (`T-98` / `R13`)
For all supported families with per-neuron state `(V, ...)` and registered coupling rule (`ephaptic_field` / distance-weighted lateral voltage coupling):
$$b_i(t) = \text{drive\_bias}_i(t) \quad [\mathrm{mV}/\mathrm{ms}], \qquad \Phi_i(t) = \alpha \sum_{j=1}^N M_{ij}\bigl(V_j(t) - V_{\mathrm{rest}}\bigr) \quad [\mathrm{mV}/\mathrm{ms}]$$
with $\alpha$ in $\mathrm{ms}^{-1}$, $M_{ij}$ dimensionless (`ephaptic_kernel`, row-normalized or raw Gaussian per owner ruling `E3`), and $V_{\mathrm{rest}}$ in $\mathrm{mV}$. User-facing text names this mechanism a **distance-weighted lateral voltage coupling** carried via the HDP registry (neither RBD nor derived from `field()`/`source_feedback`). Legacy alias retention vs deprecation for `"ephaptic_field"` is ruled in `E3`.

### 2.2 Uniform One-Step Causal Feedback Timing
On every step $t \in \{0, \dots, n_{\mathrm{steps}}-1\}$ across all three families:
1. Advance neuron state $(V_t, \dots) \to (V^{\mathrm{post}}_t, \dots)$ using carry bias $b_t$ (`b_0 = b_init`, `0` on cold start).
2. Evaluate registered HDP rule context `HDPRuleContext` (`jaxfne/hdp_rule.py:86-115`, docstring frozen to **post-step, post-reset** `(V, u)` under `E2`), passing **post-step, post-reset state** $V^{\mathrm{post}}_t$ (and on Izhikevich $u^{\mathrm{post}}_t$):
   $$\Phi_t = \alpha M (V^{\mathrm{post}}_t - V_{\mathrm{rest}}), \qquad b_{t+1} = b_t + \Delta t \cdot d\theta_{\mathrm{drive\_bias}} + j\theta_{\mathrm{drive\_bias}}$$
   For `ephaptic_field` (`hdp_rules_ephaptic.py:104-111`), $j\theta_{\mathrm{drive\_bias}} = \Phi_t - \mathrm{aux}_t$ and $\mathrm{aux}_{t+1} = \Phi_t$, yielding by induction $b_t = (b_{\mathrm{init}} - \mathrm{aux}_{\mathrm{init}}) + \Phi_{t-1}\ \forall t \ge 1$. Under the required precondition **`b_init == aux_init`** (satisfied on cold start `0 == 0` and clean continuation checkpoints; callers seeding `bias` must seed matching `aux` or face a permanent DC offset), this gives exact 1-step causal feedback:
   $$b_0 = b_{\mathrm{init}} (= 0), \qquad b_t = \Phi_{t-1} = \alpha M\bigl(V^{\mathrm{post}}_{t-1} - V_{\mathrm{rest}}\bigr) \quad \forall t \ge 1.$$

- **Post-reset & `superpose_hdp_rules` contracts (`S2`, `N2`):**
  - Passing post-reset `V` avoids coarse-Euler $0.04 v^2$ spike overshoot, so on spike steps $\Phi_t$ reads $V_{\mathrm{reset}} - V_{\mathrm{rest}}$ (`0 mV` Izhikevich/AdEx E&PV, `-10 mV` AdEx SOM & PCL LIF).
  - Fix the misleading docstring in `hdp_rules_ephaptic.py:29-32` (*"superposed rules that also write `drive_bias`"*): `superpose_hdp_rules` (`hdp_rule.py:668-674,693-700`) raises `ValueError` for `aux_layout != "none"` and mismatched `b_bounds` (other rules default to `(-50.0, 50.0)`). Aux-capable superposition stays out of `0.5.12` scope unless separately authorized.

**Exhaustive non-ephaptic rule audit (`ead48e54`):**
All 9 registered rules + `superpose_hdp_rules` across `jaxfne/` and `tests/` were audited (`synthetic_presyn_gain`, `eligibility_trace_gain`, `trace_ltp`, `trace_ltd`, `trace_stdp`, `superpose_hdp_rules`, `ephaptic_field`, `pcl_stdp`, `istdp_vogels2011`). **`ephaptic_field` (`hdp_rules_ephaptic.py:108`) is the ONLY rule reading `ctx.v`; ZERO rules read `ctx.u`.** Therefore, moving `_apply_rule` to post-step `(v_reset, u_reset)` in all 4 scan step closures of `_hdp_registrable_kernel.py` (`step:396`, `step_forced:435`, `step_delayed:575`, `step_delayed_forced:616`) has **zero numerical effect on any other registered HDP rule**. Note for downstream `T-94` (`R20`/`R21`): on Izhikevich, `source_proxy` (`emitters.py:51`) includes `current_native` and therefore directly includes `drive_bias`.

### 2.3 Family-Specific Injection & Dimensional Consistency

1. **LIF (ZOH Exact Exponential Injection — `jaxfne/emitters_lif.py`):**
   - Subthreshold membrane ODE on $[t_n, t_n + \Delta t]$ with piecewise-constant bias $b$ ($\mathrm{mV}/\mathrm{ms}$) held over the step:
     $$\frac{dV}{dt} = -\frac{V}{\tau_m} + b \quad \Longrightarrow \quad V(t_n + \Delta t) = e^{-\Delta t / \tau_m} V(t_n) + \tau_m\bigl(1 - e^{-\Delta t / \tau_m}\bigr) b.$$
   - Numerically stable implementation without catastrophic cancellation as $\Delta t / \tau_m \to 0$:
     $$\Delta V_{\mathrm{bias}} = -\tau_m \cdot \mathrm{expm1}\!\left(-\frac{\Delta t}{\tau_m}\right) b \qquad [\mathrm{ms} \cdot (\mathrm{mV}/\mathrm{ms}) = \mathrm{mV}].$$
     Note Taylor check: $-\tau_m \mathrm{expm1}(-\Delta t/\tau_m) = \Delta t\bigl(1 - \frac{\Delta t}{2\tau_m} + O(\Delta t^2/\tau_m^2)\bigr)$, and steady-state equilibrium satisfies $V_\infty = e^{-\Delta t/\tau_m} V_\infty + \tau_m(1 - e^{-\Delta t/\tau_m}) b \iff V_\infty = \tau_m b$ (independent of $\Delta t$, unlike naive Euler $b \cdot \Delta t$ whose equilibrium drifts by $(1 - e^{-\Delta t/\tau_m})^{-1} \Delta t / \tau_m = 1 + \frac{\Delta t}{2\tau_m} + \dots$).
   - **Order, edge-case placement & `expm1` scan hoisting (`S1`, `N1`):** Precompute `zoh_scale = -tau_m * expm1(-dt / tau_m)` ONCE **outside** `body` (`emitters_lif.py:3137`), host-folded in run dtype when concrete (preventing a new GPU `R-FOLD` site on device `expm1`), and add `zoh_scale * bias` to `I_tot` after `use_filter` (`:3150-3163`). Thus:
     - `drive_bias` bypasses the synaptic filter `tau_syn_ms` and never enters `n_net`;
     - Under `use_cascade` (`_cascade_step:210-308`, requiring `Kg > 0` / `n_net > 0`), a cell with `n_net == 0` integrates `drive_bias` into `V_fin` (`:282`) but cannot spike from `drive_bias` alone (matching `I_ext_pA`), and winners discard `Ig` after reset (`:272,280`);
     - `v_min_mV` (`lif_step:357`) and hard refractory clamps (`:364,395-396`) bind cleanly (`ref == True` discards `bias`);
     - Small-$\Delta t$ float32 tests must account for the `Vd = V * exp(-dt / tau_m)` (`:353`) steady-state rounding floor $\sim u / (\Delta t / \tau_m)$ (e.g., $\sim 10^{-5}$ at $\Delta t=0.1, \tau_m=18$; $\sim 3 \times 10^{-3}$ at $\Delta t=0.001, \tau_m=50$).
   - **Required `tau_m_ms` & `dt_ms` validation (`S1`):** For `dt > 0`, `tau_m = 0` yields silent `0.0` bias, `+inf` yields `NaN` (`0 * inf`), `< 0` overflows to `+inf`, and `NaN` yields `NaN`. Close validation gaps across `make_lif_params` (`:129-178`), `lif_network_params_from_labels`, `apply_lif_triple_param_overrides`, `simulate_lif_edge` (`:2760-2776`), **`lif_step`** (`:311-399`), and **`_cascade_step`** (`:210-308`) with finite positive non-bool `tau_m_ms > 0`, and tighten `dt_ms > 0` (`:349,2751`) with `is_real_scalar` + `math.isfinite` (refusing `bool` / `+inf`). Guard runtime `tau_m_ms` checks with `TracerArrayConversionError` (`emitters_lif.py:3063-3068` pattern; note `tau_syn_ms` at `:2767`) so `jax.jit(lambda p: ...)` remains intact.

2. **Izhikevich (Explicit Euler — `jaxfne/_hdp_registrable_kernel.py`):**
   - Already integrates `bias` directly inside `dv/dt` (`current_native = drive + sched_t + bias + syn + noise_coef * noise_t`, `:384,423,562,603`), so `v_next = v + dt * dv` applies $\Delta V_{\mathrm{bias}} = \Delta t \cdot b$ directly with `bias` in $\mathrm{mV}/\mathrm{ms}$.
   - `source_proxy` (`_hdp_registrable_kernel.py:402-404,441-443,583-585,624-626`) includes `current_native`, so `bias` contributes consistently with `dv/dt`.
   - Switch all 4 scan step functions (`step`, `step_forced`, `step_delayed`, `step_delayed_forced`) to compute `(v_reset, u_reset)` before `_apply_rule` and pass `(v_reset, u_reset)` into `_apply_rule` (giving 1-step lag matching LIF and AdEx).

3. **AdEx (Capacitance Current Conversion — `jaxfne/emitters_adex.py`, `_hdp_family_kernel.py`, `_construct_adex.py`, `_model_simulate.py`):**
   - From `adex_step` (`emitters_adex.py:261-266`), `dV = (gL*(EL - V) + exp_current - w + I_pA) / C_pF * dt_ms` with `pA / pF = mV / ms` (`:8`).
   - Exact bias current conversion:
     $$I_{\mathrm{bias,pA}} = C_{\mathrm{pF}} \odot b_{\mathrm{mV/ms}} \qquad [\mathrm{pF} \cdot (\mathrm{mV}/\mathrm{ms}) = \mathrm{pA}],$$
     yielding exact membrane contribution $(I_{\mathrm{bias,pA}} / C_{\mathrm{pF}}) \Delta t = b \cdot \Delta t$ during non-refractory active steps (`ref <= 0`), and automatically clamped/ignored when `ref > 0` inside `adex_step` (`:272-275`), matching synaptic/external `I_tot`.
   - `C_pF` is already validated finite positive (`> 0`, non-bool) in `_check_physical_adex_override` (`emitters_adex.py:206-213`) and `_construct_adex.py:286-325,747-759`; add **unconditional** runtime shape/finiteness/`> 0` check on `params.C_pF` in `simulate_adex_hdp_registered` (guarded with `TracerArrayConversionError` to preserve `jax.jit` over `params`, since `adex_step:266` always divides by `C_pF`). Note under `step_order="brian2"`, synaptic/external delays shift by `+1` (`emitters_adex.py:2227,2254`) while `drive_bias` stays at **1-step lag** (`apply_registered_rule_update` reads post-step `V` at `:2456`; `:2450,2488` currently discard `b_next`, which `E4` fixes).
   - Update `FAMILY_THETA_SUPPORT[FAMILY_ADEX]` (`_hdp_family_kernel.py:67`) to `("edge_weight", "drive_bias")`; update `simulate_adex_hdp_registered` (`emitters_adex.py:2265-2559`) to wire `use_b = "drive_bias" in descriptor.theta_targets` (`if use_b: I_tot = I_tot + params.C_pF * bias`), pass `b_next` through carry, and **align `_last_hdp_diag` / `metadata["hdp"]` across all 3 families (`S3`)**: note at `ead48e54`, `simulate_lif_edge` (`emitters_lif.py:3278-3282`) returns `b_final` only, `_simulate_lif` (`_model_simulate.py:3364-3369`) omits `b_final`/`aux_final`, and `_simulate_continuation_arrays` (`_model_simulate.py:1669-1684`) omits `b_trace`/`aux_trace` unlike `_simulate_arrays` (`:1079-1086`). Align `_last_hdp_diag` to expose `b_final` and `aux_final` consistently across LIF, Izhikevich, and AdEx (keeping `_HDP_STATE_KEYS` `"bias"` compatible).
   - **Public `Model.simulate()` route parity & fail-closed refusal matrix (`E5` / `B2`):** Wire `enable_hdp` / `hdp_params` / `hdp_rule` through `_construct_adex.py` & `_model_simulate.py:_simulate_adex` (dispatching `simulate_adex_hdp_registered` when HDP is enabled, while preserving static `simulate_adex` bit-for-bit when `enable_hdp=False`). Explicitly freeze a **10-item fail-closed refusal matrix** on AdEx HDP entry points (`ValueError`, `P-069` compliant):
     1. `RuntimeConfig.edge_delivery == "event"` (`_construct_adex.py:51`, `_model_simulate.py:2400`)
     2. Delay-0 edges `edge0_*` / `intra_step_rounds` (`_construct_adex.py:1102-1118`)
     3. Multi-entry list `poisson_drive` (`extm_*`, `_construct_adex.py:528-536`)
     4. Grouped `rate_hz` (`ext_target_groups`, `_construct_adex.py:1245-1249`)
     5. Same-step `poisson_drive` (`same_step=True`, `ext_delay_steps=0`, `emitters_adex.py:2259-2263`)
     6. `Simulation.silence`, `Simulation.replace`, `Simulation.edge_gain` (`emitters_adex.py:2169-2183`)
     7. `Simulation.source_feedback` + `enable_hdp=True` (`emitters_adex.py:2184-2188`)
     8. `with_hdp_initial_state` (`hdp_initial_H`, `hdp_initial_w`, not supported on `simulate_adex_hdp_registered`)
     9. Unrealized `hdp_params` (`_refuse_unrealized_hdp_params(..., consumed=(), route="adex")` when `enable_hdp=False`, plus `_ADEX_HDP_CONSUMED_KEYS` check when `enable_hdp=True`, mirroring `_LIF_HDP_CONSUMED_KEYS` at `_model_simulate.py:2850,3172-3177`)
     10. `simulate_adex_seed_batch` with `enable_hdp=True` (scoped fail-closed until `hdp_key` + `sim.seed == 0` / empty-drive `key` semantics at `_model_simulate.py:3998-4052` are explicitly wired).

### 2.4 Disabled-Mode Bitwise Parity Guarantee
- **`enable_hdp=False`**: unchanged code paths in all 3 families (`simulate_lif_edge` `descriptor=None`; Izhikevich `simulate_edge_recurrent_izhikevich`; AdEx `simulate_adex`), preserving CPU bitwise output against `v0.5.11` (`ead48e54`).
- **Undeclared `drive_bias`** (`use_b=False`, e.g., STDP/iSTDP/RBS rules): static Python `if use_b:` guard ensures `I_tot`, `current_native`, and step arithmetic execute identical operations to `v0.5.11` (`0` rounding/ULP drift).
- **`ephaptic_field` with `alpha=0.0`**: `phi = 0.0`, `bias = 0.0`, preserving `x + 0.0 == x` bitwise parity for normal floats (`+0.0` preserve, verified by `test_hdp_zero_rule_public_identity.py`).

---

## 3. Impacted Tests & Falsifiable Verification Plan

Every assertion in existing tests that encodes the legacy defects (per-step LIF `alpha` or 2-step Izhikevich lag or AdEx `drive_bias` refusal) is enumerated below for explicit update under `task-ephaptic` alongside red-first tests:

| File & symbol | Legacy assertion / line | `0.5.12` disposition |
|---|---|---|
| `tests/test_hdp_rules_ephaptic.py:275-343` (`test_lif_alpha_is_per_step_coupling_across_dt`) | Pins per-step `alpha = a * dt` vs continuous matrix exp | Update positive arm to fixed `alpha = a` (`1/ms`) under ZOH `-tau_m * expm1(-dt/tau_m) * b` + negative arm `alpha = a * 0.1/dt` (`ratio in [1.8, 2.2]` vs `< 1.0`) |
| `tests/test_hdp_rules_ephaptic.py:195-206` (`test_lif_field_is_generated_by_activity`) | `alpha=0.05` raw step increment | Update expected magnitude (`-tau_m * expm1(-dt/tau_m) * 0.05 * M @ V`); verify spike-change guard remains non-vacuous |
| `tests/test_hdp_rules_ephaptic.py:710-715, 745-750, 794-870` (`_r19_lif_field`, `_r19_izh_field`, R19 contrast) | Raw LIF `Phi`; 2-step Izhikevich `Phi[2:] = ...[:-2]` | Re-align `_r19_lif_field` to ZOH current/voltage equivalent & `_r19_izh_field` to 1-step lag `[:-1]`; verify Group B bitwise invariance (`0.0 mV`) & `+/- alpha` contrast preserve strictly |
| `tests/test_hdp_rules_ephaptic.py:617-673`, `test_hdp_discrete_map_dt.py:489-539` | Izhikevich $O(\Delta t)$ convergence ratio `[1.8, 2.2]` | Keep continuous ODE reference; verify ratio `[1.8, 2.2]` still holds under 1-step lag |
| `tests/test_hdp_rules_ephaptic.py:466-489, 508-513`, `test_hdp_family_g3.py:224-247`, `test_adex_route.py:365,372`, `test_simulate_seed_determinism.py:474-494` | Expect `ValueError` on AdEx `drive_bias` / HDP | Flip to positive AdEx `drive_bias` execution + $I=C_m b$ invariance tests (varying $C_m$ at fixed $b$) & 1-step lag; keep refusal of truly unknown params / `source_feedback + enable_hdp` overlap |
| `tests/test_hdp_rules_ephaptic.py:346-348` (`P-069` comment) | Stale comment referencing `xfail(strict)` | Clean stale comment (`0` active xfails exist; `P-069` already enforces hard refusals) |

**Mandatory new falsifying tests before closing `task-ephaptic`:**
1. **Cross-family one-alpha contract:** Subthreshold linear-regime pair (LIF ZOH vs continuous matrix-exp reference; Izhikevich & AdEx vs dt/8 Richardson reference; positive fixed $\alpha$ $\mathrm{ms}^{-1}$ yields $O(\Delta t)$ convergence ratio $\in [1.8, 2.2]$, unscaled $\alpha$ yields ratio $< 1.0$).
2. **AdEx $C_{\mathrm{pF}}$-invariance test:** Doubled membrane capacitance $2 C_{\mathrm{pF}}$ with doubled conductance/adaptation maintains identical subthreshold $dV/dt$ response to fixed $b_{\mathrm{mV/ms}}$ (proving $I_{\mathrm{bias,pA}} = C_{\mathrm{pF}} b$ cancels $C_{\mathrm{pF}}$ in $I/C_{\mathrm{pF}}$), while broken `I_bias = b` (factor 1 pA/(mV/ms)) fails by factor 2.
3. **Uniform 1-step lag oracle:** Exact single-step perturbation of neuron $j$ at step $t$ leaves neighbor $i$ unperturbed at step $t$ and perturbs neighbor $i$ at step $t+1$ on ALL three families (including delayed & forced-spike Izhikevich kernels).
4. **LIF $\tau_m \le 0$ / NaN / Inf refusal** across all entry points + **AdEx `ref > 0` clamp exclusion** + **disabled-mode bitwise parity** (`enable_hdp=False`, `use_b=False`, `alpha=0`).

---

## 4. Open Owner Rulings (Consolidated in `v0_5_12_owner_decision_packet.md`)

- **`E1` (Drive unit & LIF ZOH exponential):** Standardize `drive_bias` to $\mathrm{mV}/\mathrm{ms}$ across LIF/Izhikevich/AdEx and inject $-\tau_m \mathrm{expm1}(-\Delta t/\tau_m) b$ on LIF with finite positive $\tau_m > 0$ validation (vs Euler $b \cdot \Delta t$).
- **`E2` (Uniform 1-step causal lag):** Advance Izhikevich `_apply_rule` to post-step, post-reset `(v_reset, u_reset)` across all 4 scan closures (`step`, `step_forced`, `step_delayed`, `step_delayed_forced`).
- **`E3` (Naming & default normalization — `solmind_0510_plan.md:216`):** Keep `"ephaptic_field"` as a compatibility registry name with updated distance-weighted lateral voltage coupling docstring (or introduce alias `lateral_voltage_coupling`), and keep `normalize="row"` vs `"none"` default fixed.
- **`E4` (AdEx `drive_bias` activation):** Allow `"drive_bias"` on AdEx via $I_{\mathrm{pA}} = C_{\mathrm{pF}} b$, preserving complete API/state separation from `Simulation.source_feedback`.
- **`E5` (AdEx public `Model.simulate()`, diagnostics & parity):** Route `enable_hdp` / `hdp_params` through `_construct_adex.py` & `Model.simulate()` (`_simulate_adex`), enforcing the 10-item fail-closed refusal matrix (refusing `event` delivery, `edge0`, `extm`, `ext_target_groups`, `same_step=True`, `silence`/`replace`/`edge_gain`, `source_feedback`, `with_hdp_initial_state`, unrealized `hdp_params`, and HDP seed-batching), aligning `_last_hdp_diag` (`b_final`, `aux_final`) across all 3 families, updating R19 / dt-scaling pins (`tests/test_hdp_rules_ephaptic.py`), and preserving disabled-mode bitwise parity.

---

## 5. `T-94` (`A06`) Post-`E1`/`E2` R20 & R21 Protocol & Observed Results

Executed on `N=20` (`3` spatial groups: `A` `0..7` at `0–28 um`, `B_near` `8..13` at `32–52 um`, `C_far` `14..19` at `100–120 um`; `n_steps=500`, `burn_in=100`, `dt=0.1 ms`, `sigma=15.0 um`, `cutoff=35.0 um`) under the unified `mV/ms` + 1-step lag contract (`/mnt/f/warehouse/jaxfne/v0512_campaign/t94_r20_r21_ephaptic_receipt.json`):

- **R20 (Shared variability, `n=10` seeds):** On LIF (`alpha=0.25 ms^-1`), endogenous coupling increases trial-to-trial spike-count correlation to **`+0.1689`** vs `frozen_exogenous` (`-0.0273`), `alpha_zero` (`-0.0511`), `cutoff_null` (`-0.0511`), and `coord_permuted` (`+0.0304`). On subthreshold Izhikevich (`alpha=0.02 ms^-1`), spike-count correlation stays near zero (`-0.0016` vs `-0.0113` null; `V_m` corr `0.7993` vs `0.7989` exogenous and `0.6924` null — subthreshold null reported honestly).
- **R21 (Stimulus decoding & spatial specificity, `n=40` trials = `20`/class):** Modulating Group A (`0..7`) and decoding stimulus class (LOO) from unstimulated `B_near` (`8..13`) LIF spike counts yields **`0.925` (`37/40`, exact two-sided binomial `p = 1.95e-8`)** for `endogenous`, vs **`0.375`** on distant `C_far` (`14..19`, outside `cutoff=35 um` — spatial specificity), **`0.550` (`p = 0.636`)** for `frozen_exogenous`, **`0.500` (`p = 1.0`)** for `alpha_zero` & `cutoff_null`, and **`mean = 0.514, p95 = 0.675`** across `200` `trial_label_shuffle_null` permutations. `coord_permuted` (geometry ablation) degrades specificity (`B_near = 0.800`, `C_far = 0.725`).
- **Bounded claim (`R21`):** `ephaptic_field` is a distance-weighted lateral voltage coupling mechanism that induces shared spike-count variability (`+0.1689`) and spatially specific cross-group stimulus decoding (`0.925` near vs `0.375` far, `p = 1.95e-8`) above exogenous/null/shuffle controls, without claiming physical volume-conductor field-solver causality.
