# `AdEx2Comp` Design & Interface Specification

Status: `SPECIFIED` (design-only; **0** `jaxfne/` runtime edits) · Baseline: `jaxfne@dev@1e0b092f` (`v0.5.13` published) · Date: `2026-12-07`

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
- $I_{\mathrm{exp},i}(V_s) = 0$ if $\Delta_{T,i} = 0$ (exact conductance-LIF limit), else $g_{L,s,i}\Delta_{T,i}\exp\!\bigl(\min((V_s - V_{T,i})/\Delta_{T,i}, 20.0)\bigr)$ (`_EXP_ARG_MAX = 20.0`, `jaxfne/emitters_adex.py:34,265-270`).
- $I_{\mathrm{syn},c,i} = \sum_{r=0}^{R-1} g_{i,c,r}(E_{\mathrm{rev},r} - V_{c,i})$, with receptor decay $g_{i,c,r} \leftarrow \gamma_r g_{i,c,r} + \Delta g_{i,c,r}$ where $\gamma_r = e^{-\Delta t/\tau_r}$ (`decay="exp"`) or $1 - \Delta t/\tau_r$ (`decay="euler"`).
- **Spike, reset, and refractory contract (preserving `adex_step`):**
  - Threshold: $V_{\mathrm{thr},i} = V_{\mathrm{peak},i}$ if finite, else $V_{T,i} + 5\Delta_{T,i}$ (`jaxfne/emitters_adex.py:258-260`).
  - Active step ($\mathrm{ref}_i \le 0$): if $V_{s,i}^{n+1} \ge V_{\mathrm{thr},i}$, emit spike, set $V_{s,i}^{n+1} \leftarrow V_{\mathrm{reset},i}$, $w_i^{n+1} \leftarrow w_i^{n+1} + b_i$, $\mathrm{ref}_i \leftarrow \mathrm{round}(T_{\mathrm{ref},i}/\Delta t)$ (or $\mathrm{round}(T_{\mathrm{ref},i}/\Delta t) - 1$ for `step_order="brian2"`).
  - Refractory step ($\mathrm{ref}_i > 0$): $V_{s,i}$ is clamped to $V_{\mathrm{reset},i}$, $w_i$ evolves with $V_s = V_{\mathrm{reset},i}$, and $V_{d,i}$ continues evolving coupled to the clamped somatic boundary $V_{s,i} = V_{\mathrm{reset},i}$ (`ref` decrements by $1$).

### 3.3 Exact Mathematical Reductions
1. **Point-AdEx reduction ($g_{c,i} = 0$, somatic drive/edges only):** somatic equations decouple identically from $V_d$ and execute bit-for-bit identically to `adex_step` / `simulate_adex` (`jaxfne/emitters_adex.py:234,1016`). This allows mixed populations (e.g., closed-field `PV`/`SOM`/`VIP` with $g_c = 0$ and two-compartment `E` with $g_c > 0$) inside one uniform `"adex2comp"` kernel.
2. **Passive cable reduction ($\Delta_T = 0, a = b = 0$, subthreshold):** reduces exactly to a 2-compartment `CableCell` (`jaxfne/fields/kernel_lfp.py:55,184`) with $C = \mathrm{diag}(C_s, C_d)$ and $G = \mathrm{diag}(g_{L,s}, g_{L,d}) + g_c \begin{bmatrix}1 & -1\\ -1 & 1\end{bmatrix}$.
3. **Exact Kirchhoff conservation & dipole moment:** defining outward transmembrane currents $i_{m,s} = C_s \dot{V}_s - g_c(V_d - V_s) - I_{\mathrm{in},s}$ and $i_{m,d} = C_d \dot{V}_d - g_c(V_s - V_d) - I_{\mathrm{in},d}$ yields $i_{m,s} + i_{m,d} \equiv 0$ identically, with soma-to-dendrite return current $I_{\mathrm{ax}} = g_c(V_d - V_s)$ and dipole moment $p_i(t) = I_{\mathrm{ax},i}(t)\, L_i$ along apical length $L_i$.

### 3.4 Closed-Form Axial-Implicit Integrator (Recommended `D2`)
Explicit Euler on $g_c(V_d - V_s)$ imposes a restrictive CFL bound $\Delta t < 2 \min(C_s, C_d)/g_c$ for strongly coupled compartments. Instead, split each step into:

1. **Explicit non-axial half-update** (evaluating all local currents at pre-step $(V_s^n, V_d^n, w^n)$):
   $$\tilde{V}_s = V_s^n + \frac{\Delta t}{C_s}\Bigl(g_{L,s}(E_{L,s} - V_s^n) + I_{\mathrm{exp}}(V_s^n) - w^n + I_{\mathrm{syn},s}^n + I_{\mathrm{ext},s}^n + I_{\mathrm{bias},s}^n\Bigr),$$
   $$\tilde{V}_d = V_d^n + \frac{\Delta t}{C_d}\Bigl(g_{L,d}(E_{L,d} - V_d^n) + I_{\mathrm{syn},d}^n + I_{\mathrm{ext},d}^n\Bigr).$$
2. **Exact closed-form implicit axial solve** on $\alpha_s = \frac{\Delta t\, g_c}{C_s}$, $\alpha_d = \frac{\Delta t\, g_c}{C_d}$:
   - **Active cells ($\mathrm{ref} \le 0$):** solve $(1 + \alpha_s)V_s^{n+1} - \alpha_s V_d^{n+1} = \tilde{V}_s$ and $-\alpha_d V_s^{n+1} + (1 + \alpha_d)V_d^{n+1} = \tilde{V}_d$:
     $$D = 1 + \alpha_s + \alpha_d, \qquad \Delta V_{\mathrm{ax}} = \frac{\tilde{V}_d - \tilde{V}_s}{D}, \qquad V_s^{n+1} = \tilde{V}_s + \alpha_s \Delta V_{\mathrm{ax}}, \qquad V_d^{n+1} = \tilde{V}_d - \alpha_d \Delta V_{\mathrm{ax}}.$$
   - **Refractory cells ($\mathrm{ref} > 0$):** soma clamped at $V_s^{n+1} = V_{\mathrm{reset}}$; dendrite solves $(1 + \alpha_d)V_d^{n+1} = \tilde{V}_d + \alpha_d V_{\mathrm{reset}}$:
     $$V_d^{n+1} = \frac{\tilde{V}_d + \alpha_d V_{\mathrm{reset}}}{1 + \alpha_d}.$$

**Proven properties:**
- **Bitwise $g_c = 0$ parity:** $\alpha_s = \alpha_d = 0 \implies D = 1,\ V_s^{n+1} = \tilde{V}_s$ identically to `adex_step`.
- **Exact discrete charge conservation:** $C_s(V_s^{n+1} - \tilde{V}_s) + C_d(V_d^{n+1} - \tilde{V}_d) = \Delta t\, g_c \Delta V_{\mathrm{ax}} - \Delta t\, g_c \Delta V_{\mathrm{ax}} = 0$.
- **Unconditional A-stability & stiff limit:** $D \ge 1$ for all $g_c \in [0, \infty)$; as $g_c \to \infty$, $V_s^{n+1}, V_d^{n+1} \to \frac{C_s \tilde{V}_s + C_d \tilde{V}_d}{C_s + C_d}$, recovering the exact lumped single-compartment capacitance $C_s + C_d$.
- **First-order accuracy:** $O(\Delta t)$ global convergence to the continuous ODE, with $O(\Delta t)$ step-consistency and zero matrix inversion overhead (`3` scalar ops per neuron).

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

### 4.2 `AdEx2CompParams` & Literature Defaults
`AdEx2CompParams(NamedTuple)` extends the `11` fields of `AdExParams` (`jaxfne/emitters_adex.py:66-80`) with `4` dendritic/coupling fields:
- `Cd_pF > 0` (finite real, non-bool), `gLd_nS > 0` (finite real, non-bool), `ELd_mV` (finite real, non-bool), `gc_nS >= 0` (finite real, non-bool).

Default table (`ADEX2COMP_CELL_TYPE_DEFAULTS`):
- **Somatic parameters (`E`, `PV`, `SOM`, `VIP`):** identical to `ADEX_CELL_TYPE_DEFAULTS` (`jaxfne/emitters_adex.py:37-58`; Tahvili, Vinck & di Volo 2026 Table 1; Prönneke et al. 2015 Table 1).
- **Interneurons (`PV`, `SOM`, `VIP`):** `gc_nS = 0.0` (closed-field point reduction; `Cd_pF = C_pF`, `gLd_nS = gL_nS`, `ELd_mV = EL_mV` inert when `gc_nS = 0.0`).
- **Excitatory (`E`) baseline (tagged `"calibrated_proxy"` until per-area calibration):** `Cd_pF = 200.0`, `gLd_nS = 10.0`, `ELd_mV = -65.0`, `gc_nS = 10.0` (symmetric 1:1 soma–dendrite passive baseline, $\tau_m = 20\,\mathrm{ms}$, $\lambda$-coupling ratio $g_c / (g_{L,d} + g_c) = 0.5$, overridable per `(area, layer, cell_type)` via `cell_params()` / `NeuronType.emitter_params`).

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
- `Signals.sources`: when `record_sources=True`, populated with $I_{\mathrm{ax}} = g_c (V_d - V_s)$ (`[T, N]`, $\mathrm{pA}$), directly feeding `jaxfne.fields.head.line_source_lfp`, `column_dipole`, and `signals_dipole`.

### 4.6 HDP / Ephaptic (`drive_bias`) & `source_feedback`
- **HDP / `drive_bias`:** follows [ephaptic_unified_contract.md](file:///mnt/e/repos/jaxfne/artifacts/programme/design/plans/v0512/ephaptic_unified_contract.md): `FAMILY_THETA_SUPPORT["adex2comp"] = ("edge_weight", "drive_bias")` (`jaxfne/_hdp_family_kernel.py:66`), 1-step post-reset lag reading somatic `V_s`, somatic current conversion $I_{\mathrm{bias},s} = C_s \odot b_{\mathrm{mV/ms}}$, and the same 10-item fail-closed refusal matrix (`jaxfne/_model_simulate.py:2499-2550`, `_ADEX_HDP_CONSUMED_KEYS`).
- **`Simulation.source_feedback`:** supports `record_only` / `closed_loop` / `replay` (`jaxfne/emitters_adex.py:846,1975-2034`) kept strictly separate from HDP (`ValueError` if combined with `enable_hdp=True`).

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

### Execution Phases (Post-Authorization)
1. **Phase A (Kernel & Physics):** Implement `jaxfne/emitters_adex2comp.py` (`AdEx2CompParams`, `adex2comp_step`, `simulate_adex2comp`) and pass `V1`–`V5`.
2. **Phase B (Config, Tensor, HDP & Signals):** Implement `jaxfne/_construct_adex2comp.py`, `emitter_registry.py` + `neuronal_tensor.py` routing, `Signals.V_d` / `Signals.sources`, HDP `drive_bias`, and pass `V6`–`V7` + `broad` gate.
3. **Phase C (Optional Tier 1):** Active dendritic $\mathrm{Ca}^{2+}$ / bAP (`Naud & Sprekeler 2018`), gated on `D1` or separate owner authorization.

### Owner Rulings Required Before Implementation

| ID | Decision | Ranked Options | Impact |
|---|---|---|---|
| **`D1`** | **Scope staging** | **1. (Recommended) Tier 0 passive 2-comp first** (`Phase A+B`), Tier 1 Ca/bAP in `Phase C`; 2. Bundle Tier 0 + Tier 1 together. | Isolates cable physics & `V1`–`V5` validation before active nonlinearities. |
| **`D2`** | **Axial integrator** | **1. (Recommended) Closed-form axial-implicit** (§3.4); 2. Explicit Euler with CFL check. | Unconditional A-stability across $g_c \in [0, \infty)$, exact $g_c=0$ & charge invariants. |
| **`D3`** | **Emitter identity & defaults** | **1. (Recommended) Additive `"adex2comp"` family** + symmetric `E` baseline (`Cd=200 pF, gLd=10 nS, gc=10 nS`, `PV/SOM/VIP gc=0`); 2. Overload `"adex"` or require explicit `Cd/gLd/gc` with no default. | Zero risk to sealed `"adex"` / `E0`–`E1` baselines; clean mixed-population runs. |
| **`D4`** | **`Signals` & dipole readout** | **1. (Recommended) Trailing `Signals.V_d` + `Signals.sources = I_ax_pA`**; 2. Pack `[N, 2]` into `V_m`. | Preserves `[T, N]` `V_m` compatibility while feeding `line_source_lfp` / `signals_dipole` directly. |
