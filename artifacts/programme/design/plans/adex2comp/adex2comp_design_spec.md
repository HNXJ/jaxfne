# `AdEx2Comp` Design & Interface Specification

Status: `CANONICAL_ON_DEV` (`3153d973` fast-forward integrated into `dev` from `f2c53550`; `D1`–`D4` ruled `2026-12-07`; Phase C deferred under demand-driven hold; Phase B receipt: [adex2comp_phase_b_receipt.md](adex2comp_phase_b_receipt.md)) · Date: `2026-12-07`

---

## 1. Scope, Status & Hard Holds

This document specifies the bounded two-compartment Adaptive Exponential Integrate-and-Fire (`AdEx2Comp`) architecture, mathematical integrator, `jaxfne` API/registry contract, LANSA/`jomission` consumer interface, and falsifiable verification gates (`V1`–`V7`) prior to any `jaxfne/` runtime implementation.

Active holds preserved verbatim:
1. **`v0.5.13` release-cycle stop:** no `0.5.14` campaign, tag, PyPI upload, or `main` push without explicit owner authorization.
2. **`G-0` manuscript freeze:** [g0_manuscript_revised_2026-12-07.pdf](file:///mnt/f/warehouse/jaxfne/v0513_campaign/g0_manuscript_revised_2026-12-07.pdf) (`sha256=3e575e09...`) remains untouched for owner review.
3. **`jomission` simulation hold & `Node 0 -> PVE-KIN-2` ordering:** [lansa_ocma_forward_lfp_assessment_2026-12-06.md](file:///mnt/e/repos/jaxfne/artifacts/programme/paper/publication/lansa_ocma_forward_lfp_assessment_2026-12-06.md) stays in force; `AdEx2Comp` runtime work begins only after owner rulings `D1`–`D4` and explicit execution authorization.

---

## 2. Scientific Motivation (`v -> F_theta` Closure)

Track 2 (`mazzoni2015`, `mejias2016`, `lee2025` Stage 0) and `P-056` ([p056_s08_column_study.md](file:///mnt/e/repos/jaxfne/artifacts/programme/design/plans/v0513/p056_s08_column_study.md)) established an open-loop decomposition:
$$\dot{x} = F_\theta(x, u), \qquad J_{\mathrm{syn}} = S_\theta(x), \qquad C\dot{v} + Gv = B J_{\mathrm{syn}}, \qquad y = L_{\mathrm{eff}} v,$$
where compartmental cable filtering (`jaxfne/fields/kernel_lfp.py`) and two-compartment dipole projection (`jaxfne.fields.head.line_source_lfp`) operate strictly downstream of spiking dynamics $F_\theta$. In point-neuron AdEx (`jaxfne/emitters_adex.py`), dendritic (`SST`/`L1`/feedback) and perisomatic (`PV`/feedforward) inputs collapse into a single scalar current $I_{\mathrm{tot}}$, preventing compartmental voltage $v = (V_s, V_d)$ from shaping spike initiation, somatic–dendritic shunting asymmetry, or endogenous axial dipole currents.

`AdEx2Comp` closes the loop $v = (V_s, V_d) \to F_\theta(x, u)$ inside the emitter while emitting exact Kirchhoff-conserving axial currents
$$I_{\mathrm{ax}, i}(t) = g_{c,i}\bigl(V_{d,i}(t) - V_{s,i}(t)\bigr)$$
directly as `Signals.sources` (`[T, N]`, $\mathrm{pA}$) for `line_source_lfp`, `column_dipole`, and `signals_dipole` (`jaxfne/fields/head.py:33-120`), eliminating whole-cell monopole cancellation without post-hoc dipole reconstruction.

---

## 3. Mathematical Formulation & Dimensional Audit

### 3.1 Units
All quantities use `jaxfne` native AdEx units (`jaxfne/emitters_adex.py:8`):
$$\mathrm{mV}, \quad \mathrm{ms}, \quad \mathrm{pF}, \quad \mathrm{nS}, \quad \mathrm{pA} \qquad (\mathrm{nS}\cdot\mathrm{mV} = \mathrm{pA},\ \mathrm{pA}/\mathrm{pF} = \mathrm{mV}/\mathrm{ms}).$$

### 3.2 Tier 0: Baseline Passive Two-Compartment AdEx
For neuron $i \in \{0,\dots,N-1\}$ with somatic state $(V_{s,i}, w_i, \mathrm{ref}_i)$, dendritic potential $V_{d,i}$, and compartment-indexed receptor conductances $g_{i,c,r} \ge 0$ ($c \in \{s, d\}$, receptor $r \in \{0,\dots,R-1\}$):

$$C_{s,i}\frac{dV_{s,i}}{dt} = g_{L,s,i}(E_{L,s,i} - V_{s,i}) + I_{\mathrm{exp},i}(V_{s,i}) - w_i + I_{\mathrm{syn},s,i} + I_{\mathrm{ext},s,i} + I_{\mathrm{bias},s,i} + g_{c,i}(V_{d,i} - V_{s,i}),$$
$$\tau_{w,i}\frac{dw_i}{dt} = a_i(V_{s,i} - E_{L,s,i}) - w_i,$$
$$C_{d,i}\frac{dV_{d,i}}{dt} = g_{L,d,i}(E_{L,d,i} - V_{d,i}) + I_{\mathrm{syn},d,i} + I_{\mathrm{ext},d,i} + g_{c,i}(V_{s,i} - V_{d,i}),$$
where:
- $I_{\mathrm{exp},i}(V_s) = 0$ if $\Delta_{T,i} = 0$ (exact conductance-LIF limit), else $g_{L,\mathrm{exp},i}\Delta_{T,i}\exp\!\bigl(\min((V_s - V_{T,i})/\Delta_{T,i}, 20.0)\bigr)$ (`_EXP_ARG_MAX = 20.0`, `jaxfne/emitters_adex.py:34`, `jaxfne/emitters_adex2comp.py:419`). In `matched_partition` (`make_adex2comp_matched_params`), $g_{L,\mathrm{exp},i} = g_{L,\mathrm{base},i} = g_{L,s,i} + g_{L,d,i}$ so the $g_c \to \infty$ isopotential limit matches point-AdEx for any $\alpha_{\mathrm{soma}} \in (0, 1]$; in `explicit_compartment` (`make_adex2comp_explicit_params`), `gL_exp_nS` defaults to $g_{L,s,i} + g_{L,d,i}$ or accepts an explicit finite value $\ge 0$ (e.g. $g_{L,s,i}$ for somatic-only exponential scaling).
- $I_{\mathrm{syn},c,i} = \sum_{r=0}^{R-1} g_{i,c,r}(E_{\mathrm{rev},r} - V_{c,i})$, with receptor decay $g_{i,c,r} \leftarrow \gamma_r g_{i,c,r} + \Delta g_{i,c,r}$ where $\gamma_r = e^{-\Delta t/\tau_r}$ (`decay="exp"`) or $1 - \Delta t/\tau_r$ (`decay="euler"`).
- **Spike, reset, and refractory contract (preserving `adex_step`):**
  - Threshold: $V_{\mathrm{thr},i} = V_{\mathrm{peak},i}$ if finite, else $V_{T,i} + 5\Delta_{T,i}$ (`jaxfne/emitters_adex.py:258-260`).
  - Active step ($\mathrm{ref}_i \le 0$): if $V_{s,i}^{n+1} \ge V_{\mathrm{thr},i}$, emit spike, set $V_{s,i}^{n+1} \leftarrow V_{\mathrm{reset},i}$, $w_i^{n+1} \leftarrow w_i^{n+1} + b_i$, $\mathrm{ref}_i \leftarrow \mathrm{round}(T_{\mathrm{ref},i}/\Delta t)$ (or $\mathrm{round}(T_{\mathrm{ref},i}/\Delta t) - 1$ for `step_order="brian2"`).
  - Refractory step ($\mathrm{ref}_i > 0$): $V_{s,i}$ is clamped to $V_{\mathrm{reset},i}$, $w_i$ evolves with $V_s = V_{\mathrm{reset},i}$, and $V_{d,i}$ continues evolving coupled to the clamped somatic boundary $V_{s,i} = V_{\mathrm{reset},i}$ (`ref` decrements by $1$).

### 3.3 Exact Mathematical Reductions
1. **Point-AdEx reduction ($g_{c,i} = 0$, somatic drive/edges only):** somatic equations decouple identically from $V_d$ and execute bit-for-bit identically to `adex_step` / `simulate_adex` (`jaxfne/emitters_adex.py:234,1016`). This allows mixed populations (e.g., closed-field `PV`/`SOM`/`VIP` with $g_c = 0$ and two-compartment `E` with $g_c > 0$) inside one uniform `"adex2comp"` kernel.
2. **Passive cable reduction ($\Delta_T = 0, a = b = 0$, subthreshold):** reduces exactly to a 2-compartment `CableCell` (`jaxfne/fields/kernel_lfp.py:55,184`) with $C = \mathrm{diag}(C_s, C_d)$ and $G = \mathrm{diag}(g_{L,s}, g_{L,d}) + g_c \begin{bmatrix}1 & -1\\ -1 & 1\end{bmatrix}$.
3. **Exact Kirchhoff conservation & dipole moment:** defining outward transmembrane currents $i_{m,s} = C_s \dot{V}_s - g_c(V_d - V_s) - I_{\mathrm{in},s}$ and $i_{m,d} = C_d \dot{V}_d - g_c(V_s - V_d) - I_{\mathrm{in},d}$ yields $i_{m,s} + i_{m,d} \equiv 0$ identically, with soma-to-dendrite return current $I_{\mathrm{ax}} = g_c(V_d - V_s)$ and dipole moment $p_i(t) = I_{\mathrm{ax},i}(t)\, L_i$ along apical length $L_i$.

### 3.4 Cancellation-Free $2\times 2$ Semi-Implicit Integrator (`D2`, Reused from `CL1-T2` `c572d5b7`)
Explicit Euler on $g_c(V_d - V_s)$ imposes a restrictive CFL bound $\Delta t < 2 \min(C_s, C_d)/g_c$ for strongly coupled compartments. Following the canonical `CL1-T2` solver (`jaxfne/emitters_adex2comp.py`), leak, synaptic conductances ($G_s, G_d$), and axial coupling $g_c$ are solved implicitly via the cancellation-free $2\times 2$ system:
$$a_{11} = C_s + \Delta t(g_{L,s} + G_s), \qquad a_{22} = C_d + \Delta t(g_{L,d} + G_d), \qquad h g_c = \Delta t\, g_c,$$
$$\det = a_{11} a_{22} + h g_c (a_{11} + a_{22}) > 0,$$
with right-hand sides $b_s = C_s V_s^n + \Delta t(g_{L,s} E_{L,s} + S_s + I_{\mathrm{exp}}(V_s^n) - w^n + I_{\mathrm{ext},s} + I_{\mathrm{bias},s})$ and $b_d = C_d V_d^n + \Delta t(g_{L,d} E_{L,d} + S_d + I_{\mathrm{ext},d})$:
- **Uncoupled / 1-comp ($C_d = 0$ or $g_c = 0$):** $V_s^+ = b_s / a_{11}$, $V_d^+ = b_d / a_{22}$ ($E_{L,d}$ if $C_d = 0$).
- **Coupled active ($\mathrm{ref} \le 0$):** $V_s^+ = (a_{22} b_s + h g_c(b_s + b_d)) / \det$, $V_d^+ = (a_{11} b_d + h g_c(b_s + b_d)) / \det$.
- **Refractory clamp ($\mathrm{ref} > 0$):** $V_s^+ = V_{\mathrm{reset}}$, $V_d^+ = (b_d + h g_c V_{\mathrm{reset}}) / (a_{22} + h g_c)$.

**Stability qualification (D2):** The linear leak + synaptic + axial $2\times 2$ substep is unconditionally A-stable ($\det > 0$ for all $g_c, G_s, G_d \ge 0$). Complete nonlinear integrator stability still depends on explicit $I_{\mathrm{exp}}(V_s)$, explicit adaptation $w$ ($\Delta t < 2\tau_w$), spike reset, and receptor decay (`decay="euler"` requires $\Delta t < \tau_r$; `decay="exp"` is unconditionally stable).

**Matched limit & explicit parameterization (Qualifications A & C):** `make_adex2comp_matched_params` partitions $(C_{\mathrm{base}}, g_{L,\mathrm{base}})$ by $\alpha_{\mathrm{soma}} \in (0, 1]$ while preserving $g_{L,\mathrm{exp}} = g_{L,\mathrm{base}}$, so $C_{\mathrm{eff}} = C_s + C_d = C_{\mathrm{base}}$, $g_{L,\mathrm{eff}} = g_{L,s} + g_{L,d} = g_{L,\mathrm{base}}$, and $I_{\mathrm{exp}}$ match point-AdEx as $g_c \to \infty$. `make_adex2comp_explicit_params` requires all five compartment parameters explicitly with no silent defaults (`gL_exp_nS` defaults to $g_{L,s} + g_{L,d}$ or explicit $\ge 0$); `illustrative_adex2comp_defaults()` is example-only.

**Physical source & spike/reset accounting (Qualification B & OCMA L4):** `adex2comp_step` computes `I_ax_solved` via cancellation-free algebraic identities (`jaxfne/emitters_adex2comp.py:427-478`, avoiding `g_c * (V_d - V_s)` subtractive cancellation at stiff $g_c$) and separates `I_ax_solved` (exact KCL-conserving solved axial current), `I_ax_raw` (post-reset), `I_ax_active` (excluding spike/refractory clamp), and `I_reset_pA = C_s (V_reset - V_s^+) / \Delta t`, without silently redefining `Signals.sources`.

### 3.5 Optional Tier 1 Extension: Active Dendritic $\mathrm{Ca}^{2+}$ / bAP (Naud & Sprekeler 2018)
Staged for Phase 2 unless owner ruling `D1` requests bundled delivery:
$$I_{\mathrm{act},d} = g_{\mathrm{Ca}}\,\sigma\!\left(\frac{V_d - E_d}{D_d}\right) + c_{\mathrm{bAP}}\,K_{\mathrm{bAP}}(t - t_{\mathrm{spk}}) - w_d, \qquad \tau_{w_d}\frac{dw_d}{dt} = -w_d + a_d\,\sigma\!\left(\frac{V_d - E_d}{D_d}\right),$$
where $\sigma(z) = (1 + e^{-z})^{-1}$ and $K_{\mathrm{bAP}}$ is a somatic spike-triggered dendritic pulse (1-step or kernel-delayed). Setting $g_{\mathrm{Ca}} = c_{\mathrm{bAP}} = 0$ reduces Tier 1 bit-for-bit to Tier 0.

---

## 4. `jaxfne` Architecture, Registry & API Compatibility Contract

### 4.1 Additive Emitter Registration (Zero Edits to `"adex"`)
- Register `"adex2comp"` in `jaxfne/emitter_registry.py` (`EmitterDescriptor`, `register_emitter`) and `ROUTABLE_TENSOR_EMITTER_FAMILIES` (`jaxfne/neuronal_tensor.py:94`).
- Implement in new modules `jaxfne/emitters_adex2comp.py` and `jaxfne/_construct_adex2comp.py`, preserving `"adex"` (`jaxfne/emitters_adex.py`, `jaxfne/_construct_adex.py`) bit-for-bit.
- Update `artifacts/assurance/api_contracts/public_surface_contract_v0413.json` additively only during implementation.

### 4.2 `AdEx2CompParams` & Explicit Compartment Parameterization
`AdEx2CompParams(NamedTuple)` holds `18` fields (`jaxfne/emitters_adex2comp.py:57-79`): `Cs_pF`, `Cd_pF`, `gLs_nS`, `gLd_nS`, `ELs_mV`, `ELd_mV`, `gc_nS`, `gL_exp_nS`, `VT_mV`, `Delta_mV`, `Vreset_mV`, `tauw_ms`, `a_nS`, `b_pA`, `Tref_ms`, `Vpeak_mV`, `labels`, `parameterization_mode` (`"matched_partition"` or `"explicit_compartment"`).
- Scientific configurations (`Configuration.cell_params()`, `NeuronType.emitter_params`) require explicit compartment parameters per cell type (`alpha_soma`, `g_c_nS` or `Cs_pF`, `Cd_pF`, `gLs_nS`, `gLd_nS`, `gc_nS`, optional `ELs_mV`, `ELd_mV`, `gL_exp_nS`) with no silent defaults; `illustrative_adex2comp_defaults()` is non-canonical example-only.
- Somatic AdEx base parameters (`VT_mV`, `Delta_mV`, `Vreset_mV`, `tauw_ms`, `a_nS`, `b_pA`, `Tref_ms`, `Vpeak_mV`) inherit from `ADEX_CELL_TYPE_DEFAULTS` (`jaxfne/emitters_adex.py:37-58`) unless overridden.

### 4.3 Compartmental Routing (`target_compartment`)
- Add optional `target_compartment: Literal["soma", "dendrite"] | None = None` to `InterConnection` (`jaxfne/neuronal_tensor.py:590`), `AreaConnection` (`:881`), `Configuration.connections()` (`jaxfne/_config.py:1042`), and `Simulation.poisson_drive` entries.
- On `"adex2comp"`, `None` resolves to `"soma"` (backward-compatible default). Any value outside `{None, "soma", "dendrite"}` raises `ValueError`.
- On single-compartment families (`adex`, `lif`, `izhikevich`, `rate`, `hh`), any non-`None` `target_compartment` raises `ValueError` (`P-014`/`P-015`: no unconsumed parameters).

### 4.4 Vectorized Conductance & Delay-Ring Layout
- Delay ring `ring` stays `[L, N]` (spike boolean per neuron — **zero** extra delay-ring memory).
- Conductance state expands from `[N, R]` to `g[N, 2, R]` (`0 = soma`, `1 = dendrite`).
- Flat scatter segment index: `seg = (post * 2 + comp) * R + receptor` (`num_segments = 2 * N * R`), reusing `jax.ops.segment_sum` and `_event_delivery` (`jaxfne/emitters_adex.py:757,1567-1607`) verbatim.

### 4.5 `Signals` & Readout Contract (`jaxfne/_signals.py:570`)
- `Signals.V_m`: remains somatic voltage $V_s$ (`[T, N]`, $\mathrm{mV}$) so all existing spike/voltage consumers work unchanged.
- `Signals.V_d: Optional[jax.Array] = None`: trailing optional field holding dendritic voltage $V_d$ (`[T, N]`, $\mathrm{mV}$) when `record_v=True`, accessible via `Signals.get("vd")` / `Signals.get("V_d")`.
- `Signals.sources`: `None` by default (preserving single-compartment source-field semantics); populated with $I_{\mathrm{ax,solved}}$ or $I_{\mathrm{ax,active}}$ (`[T, N]`, $\mathrm{pA}$) when `Simulation(axial_source_mode="i_ax_solved" | "i_ax_active")` is opted in with `record_sources=True` (`jaxfne/_model_simulate.py`), directly feeding `jaxfne.fields.head.line_source_lfp`, `column_dipole`, and `signals_dipole`.

### 4.6 HDP / Ephaptic (`drive_bias`) & `source_feedback`
- **HDP / `drive_bias`:** follows [ephaptic_unified_contract.md](file:///mnt/e/repos/jaxfne/artifacts/programme/design/plans/v0512/ephaptic_unified_contract.md): `FAMILY_THETA_SUPPORT["adex2comp"] = ("edge_weight", "drive_bias")` (`jaxfne/_hdp_family_kernel.py:66`), 1-step post-reset lag reading somatic `V_s`, somatic current conversion $I_{\mathrm{bias},s} = C_s \odot b_{\mathrm{mV/ms}}$, and the same fail-closed refusal matrix (`jaxfne/_model_simulate.py`, `_ADEX_HDP_CONSUMED_KEYS`).
- **`Simulation.source_feedback`:** deferred in Phase B and explicitly refused on `adex2comp` (`jaxfne/_construct_adex2comp.py`).

---

## 5. LANSA / `jomission` Consumer Interface Contract

1. **Authority & seal preservation:** `jomission` `manifests/current_state.json` and sealed `E0`/`E1` baselines on `"adex"` remain untouched; `AdEx2Comp` is strictly opt-in via `emitter="adex2comp"`.
2. **Laminar `S/M/D` & 17-population anatomical mapping:**
   - **Pyramidal `E` cells (`L23`, `L4`, `L5`, `L6` / `S`, `M`, `D`):** `gc_nS > 0`; depth-graded `Cd_pF`, `gLd_nS`, and `dendrite_length` (`mazzoni2015` / `kernel_lfp` bounds) replace soma-only `E_SIZE_FIELDS` scaling (`jomission/laminar/caminos_stack.py:69`).
   - **Interneurons (`PV`, `SOM`, `VIP`):** `gc_nS = 0.0` (closed field; zero monopole/dipole leakage).
   - **Compartmental synaptic wiring:** `PV -> soma`, `SOM/SST -> dendrite`, feedforward (`L4 -> L23`, `FF`) `-> soma`, feedback (`L1`, `FB`) `-> dendrite`.
3. **Endogenous LFP & Route A cross-check:** `Signals.sources` (`I_ax_pA`) drives `line_source_lfp` (`dendrite_length < 0` pial-directed for `E`, `0.0` for interneurons) directly, eliminating `P-056` whole-cell cancellation while permitting direct comparison against Route A passive `kernel_lfp`.
4. **Compute & VRAM footprint (`vlix` RTX A4000, `Regime HI`):** At `N = 4,000`, `R = 2`, `float32`: `V_d` (`16 KB`) + `g[N, 2, R]` delta (`+32 KB`) = **`+48 KB` carry**, zero extra delay-ring memory, estimated `~1.2–1.4x` step cost over `"adex"`.

---

## 6. Falsifiable Verification Gates (`V1`–`V7`, Red-First)

Every gate below requires a red-first test (failing under a planted defect) before acceptance:

| Gate | Requirement | Falsifier / Failure Criterion |
|---|---|---|
| **`V1`** | **Point-AdEx bitwise parity:** `gc_nS=0`, somatic edges/drive reproduces `simulate_adex` bit-for-bit on `V_m`, `w`, `spikes`. | Planted `gc_nS = 1e-3` or `target_compartment="dendrite"` breaks bitwise parity. |
| **`V2`** | **Passive cable equivalence:** subthreshold ($\Delta_T=0, a=b=0$) matches $2\times 2$ `scipy.linalg.expm` & `kernel_lfp.passive_membrane_currents` ($O(\Delta t)$ ratio $\in [1.85, 2.15]$; steady-state $V_s^\infty/V_d^\infty = g_c/(g_{L,s}+g_c)$ to `< 1e-12` in float64). | Explicit Euler or wrong $C_d$/$g_c$ normalization fails steady-state or $O(\Delta t)$ slope. |
| **`V3`** | **Stiff isopotential limit:** $g_c \in [1, 10^6]\,\mathrm{nS}$ at $\Delta t = 0.1\,\mathrm{ms}$ stays finite and converges to lumped single-compartment AdEx $(C_s+C_d, g_{L,s}+g_{L,d})$. | Explicit axial Euler blows up for $g_c > 2 \min(C_s, C_d)/\Delta t$. |
| **`V4`** | **Kirchhoff & LFP dipole conservation:** $\|i_{m,s} + i_{m,d}\|_\infty \le 10^{-12}\,\mathrm{pA}$ (float64); `I_ax == 0` when `gc_nS == 0`; apical sink produces negative superficial / positive deep `line_source_lfp`. | Broken sign or missing axial term breaks conservation or flips LFP polarity. |
| **`V5`** | **Compartmental shunting asymmetry:** dendritic GABA (`SOM`) attenuates dendritic EPSP more strongly than somatic EPSP (and vice versa for somatic `PV` GABA) at matched conductance. | Collapsed single-compartment routing yields identical attenuation (`P-014` defect). |
| **`V6`** | **Fail-closed validation & perturbation:** `Cd_pF <= 0`, `gLd_nS <= 0`, `gc_nS < 0`, bool/NaN/Inf, unknown `target_compartment`, and `target_compartment != None` on `"adex"`/`"lif"`/`"izhikevich"`/`"rate"` raise `ValueError`. | Silent coercion or unconsumed `target_compartment` on `"adex"`. |
| **`V7`** | **Determinism, JIT, HDP & repo gates:** seed reproducibility, `jax.jit` tracer safety, HDP `drive_bias` 1-step lag + $C_s$-invariance, `public_surface_contract`, and `scripts/run_test_gate.py broad`. | Any non-determinism, tracer error, or contract regression. |

---

## 7. Phased Roadmap & Owner Rulings (`D1`–`D4`)

### Execution Phases & Approved Rulings (`D1`–`D4`)
1. **Phase A (Kernel & Physics — COMPLETE on `_temp_adex2comp_phase_a`):** Implemented canonical `jaxfne/emitters_adex2comp.py` reusing Jomission `CL1-T2` (`c572d5b7`), passed `tests/test_emitters_adex2comp.py` + `adex` regressions (`129 passed`), and recorded `artifacts/programme/design/plans/adex2comp/adex2comp_phase_a_receipt.{json,md}`.
2. **Phase B (Network Integration & Qualification — COMPLETE on `_temp_adex2comp_phase_a`):**
   - Implemented `jaxfne/_construct_adex2comp.py`, registered `"adex2comp"` in `emitter_registry.py` and `neuronal_tensor.py` requiring explicit compartment parameters in scientific configurations.
   - Added `Signals.V_d` (preserving `Signals.V_m` and `Signals.sources=None` default) and explicit axial-current readouts (`I_ax_solved`, `I_ax_raw`, `I_ax_active`, `I_reset`), mapping into `Signals.sources` only through `Simulation.axial_source_mode`.
   - Wired HDP `drive_bias` (`I_bias_s_pA = Cs_pF * bias`) and `edge_weight`, integrated OCMA's cancellation-free `I_ax_solved`, verified `CL1-T2` (`c572d5b7`) parity, and recorded `artifacts/programme/design/plans/adex2comp/adex2comp_phase_b_receipt.{json,md}`.
3. **Phase C (Deferred):** Active dendritic $\mathrm{Ca}^{2+}$ / bAP (`Naud & Sprekeler 2018`), deferred until demonstrated scientific need.

### Approved Owner Rulings (`2026-12-07`)

| ID | Ruling | Qualification |
|---|---|---|
| **`D1`** | **Approved Option 1:** Passive two-compartment first | Defer $\mathrm{Ca}^{2+}$ and bAP until demonstrated scientific need. |
| **`D2`** | **Approved Option 1:** Axial-implicit integration | Qualify stability of the complete nonlinear update, not only axial coupling. |
| **`D3`** | **Approved Modified Option 1:** Additive `adex2comp` family | Require explicit compartment parameters in scientific configs; separate illustrative vs matched limits. |
| **`D4`** | **Approved Modified Option 1:** Separate `Signals.V_d` | Preserve `Signals.V_m` & `Signals.sources` semantics; expose axial current explicitly. |
