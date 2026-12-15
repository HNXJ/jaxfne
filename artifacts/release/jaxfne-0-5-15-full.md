# JaxFNE v0.5.15 — Multiscale Biophysical Modeling, Public-API Extensibility & Scientific Qualification

**Candidate revision:** `HNXJ/jaxfne@dev` (`47f8f8e7897794d4f5324f4f775f38fc6d72f205`, superseding historical `659cef59`; see `jason_two_email_report.md` and `fable_coauthor_review_response.md` for Email 2 & Fable High coauthor review updates) · **Package version:** `jaxfne==0.5.15` (pre-release candidate on the development branch; PyPI publication follows final release review)  
**Repository:** [https://github.com/HNXJ/jaxfne](https://github.com/HNXJ/jaxfne)

---

## 1. Executive Summary

JaxFNE (`JAX Field Neural Equations`) v0.5.15 unifies cellular biophysics, plastic spiking microcircuits, macroscopic neural-mass populations, pharmacokinetic/pharmacodynamic (PK/PD) modulation, and extracellular volume conduction within a single composable, differentiable Python/JAX framework.

This release directly addresses two core challenges in computational neuroscience:
1. **Multiscale composition with bidirectional feedback:** Coupling molecular drug kinetics and an 80-cell heterogeneous biophysical thalamocortical population (`20 TC + 20 RE + 40 two-compartment PY`, $\Delta t_{\mathrm{micro}} = 0.2\,$ms) bidirectionally with a 4-region macroscopic cortical Jansen–Rit network ($\Delta t_{\mathrm{macro}} = 2.0\,$ms) and projecting both onto volumetric SI 1D laminar current-source density (CSD) and spherical scalp EEG sensors.
2. **Researcher-first extensibility and exposition:** Allowing neuroscientists to define custom pure-JAX ion channels, population ODEs, pharmacological targets, and cross-scale coupling edges strictly through the public API (`import jaxfne as jtfne`) without modifying package internals, while restructuring the companion manuscript around worked scientific workflows rather than low-level solver diagnostics.

---

## 2. Point-by-Point Correspondence with Jason's Feedback

| Recommendation from Jason Sherfey | Implemented Solution in JaxFNE v0.5.15 | Primary Evidence & Location |
|---|---|---|
| **1. General-purpose PK/PD & concentration-dependent modulation** | Drug-agnostic `CompartmentPKParams` (1–3 compartments + effect-site $k_{e0}$), `hill_occupancy`, `allosteric_modulation`, `make_pkpd_node`, and auto-registered H-State rule `pkpd_modulation` (`0` hardcoded drug names in `jaxfne/`). | `jaxfne/multiscale/pkpd.py`, `jaxfne/hdp_rules_pkpd.py` |
| **2. Support domains independently & composed together** | Each domain (`ChannelSpec` cells, `AdEx`/`AdEx2Comp`/Hines/Izhikevich/LIF, `JansenRit`/`Rate`, `PK/PD`, `experimental_poisson_1d`, `eeg_sphere_leadfield`) runs standalone or composes via `SubsystemNode` + `CouplingEdge` + `simulate_coupled_system(..., strict_units=True)` with exact $0$ / $d \ge 1$ delays. | `jaxfne/multiscale/coupling.py`, `jaxfne/multiscale/observation.py` |
| **3. All-in-one propofol multiscale demonstration** | Independent published-literature pipeline: Schnider (1998) PK $\to$ Hill $\mathrm{GABA}_A$ PD $\to$ 80-cell sparse Ching (2010)-inspired `TC–RE–PY` population ($I_T$, $I_h$, kinetic synapses, 2nd-order Strang `exponential_midpoint`) $\leftrightarrow$ 4-region Jansen–Rit cortex ($10\,$ms delays) $\to$ volumetric SI 1D CSD & 8-sensor EEG (`1,038x` steady-state EEG alpha surge, `478x` SI CSD surge, `5.22x` 16 s live induction, firing-restored No $I_T/I_h$ control `202x` below propofol). | `examples/propofol_multiscale_flagship.py`, `examples/propofol_three_cell_motif_tutorial.py`, `examples/propofol_multiscale_demo.ipynb` |
| **4. Exploit H-State via unified composition** | Unified `QuantityKind` (`B -> R -> E`) H-State registry hosts `pkpd_modulation` and `register_macro_bridge_rule`; `hdp_rule_to_subsystem_node` lifts registered H-State rules directly into `simulate_coupled_system`. | `jaxfne/hdp_rule.py`, `jaxfne/hdp_rules_multiscale.py`, `jaxfne/multiscale/coupling.py` |
| **5. Straightforward public-API custom equations & channels** | `jtfne.multiscale.ChannelSpec`, `jtfne.emitter_registry.register_channel`, `jtfne.multiscale.CustomPopulationSpec`, `jtfne.hdp_rules_pkpd`, and `jtfne.hdp_rules_multiscale` exposed directly via `import jaxfne as jtfne` (`209` public exports), verified with an independent Morris–Lecar + Wilson–Cowan model. | `examples/hstate_public_api_extensions.py`, `tests/test_hstate_public_api_extensions.py`, `tests/test_unseen_public_api_model.py` |
| **6. Mathematical, numerical, AD & biological qualification** | Verified 2nd-order Strang active-HH convergence (Richardson ratios `4.015` and `4.008`), PK $C_e$ convergence ($4.44\times 10^{-16}\,\mu\mathrm{g/mL}$), step-size sensitivity (`274x–1,302x` at `12.0 Hz`), `10.0 ms` delay causality, `strict_units=True` refusal, Parseval PSD consistency ($\le 2.82\times 10^{-16}$), `80 ms` `float64` AD-vs-FD ($\le 4.68\times 10^{-6}$), and `2,000 ms` AD divergence disclosure. | `paper/source_to_field/data/propofol_multiscale_qualification.json`, `tests/test_multiscale.py`, `tests/test_propofol_flagship.py` |
| **7. Researcher-oriented manuscript & precise ephaptic framing** | Restructured around 6 worked examples and scientific applications; explicit `"Field effects on neurons"` row & footnote in Table 6 (`tab:simulators`); low-level solver proofs & benchmarks moved to Supplement; updated Section 6 + Fig. 13 + Table 5. | `paper/source_to_field/main.pdf`, `paper/source_to_field/supplement.pdf` |

---

## 3. Unified H-State Architecture & Mathematical Formulation

JaxFNE organizes multiscale dynamics around a four-stage source-to-field pipeline:
$$M(z)\,\dot{z} = F\big(z, u, \mathcal{E}(z); \theta\big), \qquad \mathbf{s}(t) = \mathcal{D}_{\mathcal{G}}\,\mathcal{C}_{\mathcal{M}}\!\big(z(t), \dot{z}(t), u(t); \theta\big), \qquad \mathcal{L}_\sigma \phi = \mathbf{s}, \qquad y = \mathcal{H}(z, \phi) + \epsilon.$$

Within this formulation, the **H-State** (`HDPRuleDescriptor`) provides a single composable state-modulation grammar following `QuantityKind` (`B -> R -> E`), and `hdp_rule_to_subsystem_node` lifts registered H-State rules into the multirate `SubsystemNode` graph:
- **Baseline (`B`):** Intrinsic membrane parameters, synaptic weights, and external drives.
- **Relative (`R`):** Rule-owned auxiliary state (`aux`), such as compartment drug concentrations $[C_1, C_2, C_3, C_e]$ and Hill receptor occupancy $\theta_{\mathrm{occ}} \in [0, 1]$, or a circular delay ring buffer coupled to a macroscopic population state.
- **Effective (`E`):** Realized per-step synaptic weight multipliers (`edge_weight`), intrinsic drive biases (`drive_bias`), and macroscopic feedback currents injected into the biophysical step.

---

## 4. Independent Modeling Capabilities & Integrated Multiscale Composition

Each modeling layer operates independently and composes cleanly through typed interfaces:
- **Cellular biophysics:** Hodgkin–Huxley (`simulate_hh`), branched Hines cables (`HHMorphology`), AdEx / two-compartment AdEx (`simulate_adex2comp`), and user-defined pure-JAX conductance cells (`ChannelSpec` + `build_conductance_cell_step` with symmetric 2nd-order Strang `exponential_midpoint` and upward-crossing `spike_event`/`spike_rate_hz` in Hz).
- **Plastic microcircuits & neural masses:** Event-driven LIF, Izhikevich E/I, inhibitory STDP (`istdp_vogels2011`), Wilson–Cowan / laminar rate networks, Jansen–Rit cortical columns (`simulate_jansen_rit`), and custom population ODEs (`CustomPopulationSpec`).
- **Extracellular forward & inverse solvers:** Exact $O(N)$ telescopic-flux 1D Neumann Poisson (`experimental_poisson_1d` separating numerical backward error $\eta_{\mathrm{num}}$ from source-compatibility defect $\eta_{\mathrm{compat}}$), volumetric SI 1D CSD (`laminar_csd_from_dipole(..., column_area_m2)` in $\mathrm{A/m}^3 \to \mathrm{V}$), conserved 3D line-source LFP (`line_source_lfp`), Parseval-exact `onesided_psd_and_bandpower`, and spherical-head EEG leadfields (`eeg_sphere_leadfield`).
- **Multirate, unit-checked coupling:** `SubsystemNode` (with integer-divisible $\Delta t_i \mid \Delta t_{\mathrm{macro}}$, `output_reducers`, and declared `input_units`/`output_units`) and `CouplingEdge` (with exact $0$ or $d \ge 1$ slot delay ring buffers and `strict_units=True` validation) compose arbitrary subsystems inside `simulate_coupled_system`.

---

## 5. General-Purpose Pharmaceutical Modeling

The pharmacological layer (`jaxfne.multiscale.pkpd` and `jaxfne.hdp_rules_pkpd`) is completely drug-agnostic:
- **Linear $K$-compartment PK + effect-site ODE (`CompartmentPKParams`, `step_compartment_pk`):** Integrated via RK4 for arbitrary compartment count $K \ge 1$, transfer matrix $A \in \mathbb{R}^{K\times K}$, volumes $V \in \mathbb{R}_{>0}^K$, and effect-site equilibration rate $k_{e0}$.
- **Hill receptor occupancy & allosteric modulation (`hill_occupancy`, `allosteric_modulation`):** Computes $\theta_{\mathrm{occ}} = E_{\max} C_e^n / (\mathrm{EC}_{50}^n + C_e^n)$ and maps occupancy multiplicatively (`base * (1 + gain * occ)`) or additively (`base + gain * occ`) onto synaptic conductances, decay time constants, or intrinsic drives.
- **Zero hardcoded drug or circuit assumptions:** Neither `jaxfne/multiscale/` nor `jaxfne/hdp_rules_pkpd.py` contains propofol-specific, thalamocortical-specific, or Jansen–Rit-specific constants.

---

## 6. Propofol Multiscale Flagship: Architecture, Results, Controls & Qualification

> **Provenance boundary:** This demonstration is constructed independently from published literature—Schnider et al. (1998) human PK ($V_1=4.27\,$L, $k_{e0}=0.456\,\mathrm{min}^{-1}$), Ching et al. (2010)-inspired thalamic $I_T$/$I_h$ rebound bursting, Destexhe–Mainen–Sejnowski (1994) kinetic synapses, and a 4-region Jansen & Rit (1995) cortical network—rather than clinical patient fitting or external tutorial specifications. For a minimal 3-cell tutorial motif (`1 TC + 1 RE + 1 PY`), see `examples/propofol_three_cell_motif_tutorial.py`.

### Architecture
1. **PK/PD:** 180 s clinical Schnider (1998) pre-induction drives effect-site concentration to $C_e = 3.54\,\mu\mathrm{g/mL}$, yielding Hill $\mathrm{GABA}_A$ modulation factor $2.18\times$ ($\mathrm{EC}_{50}=2.0\,\mu\mathrm{g/mL}, n=1.8$) via `hdp_rule_to_subsystem_node("pkpd", "pkpd_modulation")`. A live 16 s continuous-induction protocol (`0..3 s` awake baseline, `3..5 s` bolus, `5..16 s` maintenance; $C_e: 0.00 \to 2.99\,\mu\mathrm{g/mL}$) tracks real-time rhythm emergence.
2. **80-cell biophysical population ($\Delta t_{\mathrm{micro}} = 0.2\,$ms):** `20 TC + 20 RE + 40 two-compartment PY` heterogeneous cells with sparse Bernoulli connectivity ($p=0.45$), continuous-time kinetic synapses (`step_kinetic_synapse`), and symmetric 2nd-order Strang `exponential_midpoint` integration generating conserved axial currents ($I_{\mathrm{ax}} \le 137.44\,$nA).
3. **Macroscopic cortex ($\Delta t_{\mathrm{macro}} = 2.0\,$ms) & bidirectional loop:** 4-region Jansen–Rit network coupled bidirectionally to `TC–RE–PY` over exact $10.0\,$ms delays (`strict_units=True`).
4. **Observation:** `conserved_dipole_sources` projects pyramidal dipoles onto volumetric SI 1D laminar CSD (`laminar_csd_from_dipole`, $A=10^{-6}\,\mathrm{m}^2$, $\mathrm{A/m}^3 \to \mathrm{V}$) and linearly superposes physical dipoles with explicitly typed `neural_mass_dipole_proxy` cortical dipoles onto 8 spherical EEG sensors (`combine_multiscale_eeg`, Parseval-normalized PSD).

### Controls & Continuous Induction (Verified on GPU & CPU)

| Condition | $C_e$ ($\mu\mathrm{g/mL}$) | 8–14 Hz EEG Power ($\mathrm{V}^2$) | 8–14 Hz SI CSD Power ($\mathrm{V}^2$) | Result |
|---|---|---|---|---|
| **Baseline (tonic `138.35 Hz` PY)** | `0.00` | $1.64 \times 10^{-21}$ | $1.34 \times 10^{-13}$ | Fast tonic firing; low alpha |
| **Propofol (coupled, `12.0 Hz` PY)** | `3.54` | $1.70 \times 10^{-18}$ (**1,038×**) | $6.38 \times 10^{-11}$ (**478×**) | `12.0 Hz` $I_T$/$I_h$ rebound alpha surge |
| **No $I_T / I_h$ ablation** | `3.54` | $2.26 \times 10^{-26}$ | $2.86 \times 10^{-20}$ | Network silenced (`0.0 Hz`) |
| **Firing-restored No $I_T / I_h$ (`+45 uA/cm^2`)** | `3.54` | $8.40 \times 10^{-21}$ | — | Active firing (`89.88 Hz` PY), **202×** below propofol |
| **Zero PD gain** | `3.54` | $1.64 \times 10^{-21}$ | $1.34 \times 10^{-13}$ | Alpha surge abolished |
| **No macro feedback ($w_{\mathrm{fb}}=0$)** | `3.54` | $1.73 \times 10^{-18}$ (**+1.7%**) | $7.20 \times 10^{-11}$ | Bidirectional feedback shifts power |
| **Live 16 s continuous induction** | `0.00 -> 2.99` | $1.18\times 10^{-21} \to 6.18\times 10^{-21}$ (**5.22×**) | — | Smaller than steady state due to threshold/hysteresis near $C_e \approx 2.5$–$3.0$ |

### Mathematical & Biological Qualification (`propofol_multiscale_qualification.json`)
- **2nd-order integrator & step-size sensitivity:** Active-HH Richardson error ratios for `exponential_midpoint` are `4.015` ($0.1 \to 0.05\,$ms) and `4.008` ($0.05 \to 0.025\,$ms). PK $C_e$ converges across all tested step sizes (spread $4.44\times 10^{-16}\,\mu\mathrm{g/mL}$). The coupled 80-cell circuit preserves the $12.0\,$Hz alpha peak across all 5 grid points, reflecting both baseline-denominator sensitivity (`1.32e-21..9.43e-21 V^2`) and genuine dynamical mode-locking transition at finer microsteps: `1,038×` ($\Delta t_{\mathrm{mic}}=0.2\,$ms: base `1.64e-21`, prop `1.70e-18`, PY `12.0 Hz`, CV `0.0`), `274×` ($0.1\,$ms: base `6.29e-21`, prop `1.72e-18`, PY `12.0 Hz`, CV `0.0`), `419×` ($0.05\,$ms: base `9.43e-21`, prop `3.95e-18`, PY `19.98 Hz`, CV `0.208`), `392×` ($0.025\,$ms: base `5.86e-21`, prop `2.30e-18`, PY `14.98 Hz`, CV `0.301`), and `1,302×` ($\Delta t_{\mathrm{mac}}=1.0\,$ms: base `1.32e-21`, prop `1.72e-18`, PY `12.0 Hz`, CV `0.0`).
- **Scale-interface semantics:** Exact $10.0\,$ms impulse delay verified; `strict_units=True` raises `ValueError` on unit mismatch; `hdp_rule_to_subsystem_node` lifts `pkpd_modulation` and `register_macro_bridge_rule` into the multirate graph.
- **Gradient accuracy (`float64`, horizon-, observable-, and method-qualified):** Over an 80 ms smooth horizon, `jax.grad` matches central finite differences ($\epsilon=10^{-5}$) to relative errors $6.69\times 10^{-7}$ ($\mathrm{EC}_{50}$), $4.68\times 10^{-6}$ (`pd_gain`), and $7.19\times 10^{-8}$ ($w_{\mathrm{fb}}$). Over the full 2,000 ms (10,000 microsteps) spiking window, unregularized reverse-mode AD diverges exponentially ($\sim 3.45\times 10^{19}$), making long-horizon surrogate sensitivities directional rather than exact derivatives; the single-step central FD (`-1.91e-15`) is likewise not independently sufficient to establish the true derivative on the discontinuous 2,000 ms spiking map.
- **Structural regression invariants & efficiency:** 80-cell pyramidal dipole ($0.096\,\mu\mathrm{V}$ scalp EEG), exact Kirchhoff balance ($\max|\sum I| = 0.0\,$nA), zero Poisson compatibility defect ($\eta_{\mathrm{compat}}=0.0$), and Parseval PSD consistency ($\le 2.82\times 10^{-16}$). Cold compile+run: $14.26\,$s; warm run: $3.42\,$s ($4.17\times$ speedup) on RTX A4000.

---

## 7. Minimal Executable Public-API Examples

Users extend JaxFNE solely via `import jaxfne as jtfne` (`examples/hstate_public_api_extensions.py` and `tests/test_unseen_public_api_model.py`, which builds a Morris–Lecar + H-State `pkpd_modulation` + 2-region Wilson–Cowan model via the public API alone):

```python
import jax, jax.numpy as jnp
import jaxfne as jtfne

# 1. Register a custom pure-JAX channel without editing package internals
m_chan = jtfne.multiscale.ChannelSpec(
    name="demo_km_public", n_gates=1, e_rev_mV=-85.0,
    init_gates=lambda v, p: jax.nn.sigmoid((v + 35.0) / 10.0)[..., None],
    step_gates=lambda g, v, dt, p: (
        jax.nn.sigmoid((v + 35.0) / 10.0)[..., None]
        + (g - jax.nn.sigmoid((v + 35.0) / 10.0)[..., None]) * jnp.exp(-dt / 40.0)
    ),
    conductance=lambda g, v, p: p["g_bar"] * g[..., 0],
)
jtfne.emitter_registry.register_channel(m_chan)

# 2. Lift auto-registered PK/PD or custom macro-bridge rules into SubsystemNode
pk_node = jtfne.multiscale.hdp_rule_to_subsystem_node(
    "pkpd", jtfne.hdp_rules_pkpd.PKPD_RULE_NAME, dt_ms=2.0,
    init_w=jnp.array([1.0], dtype=jnp.float64), exc_mask=jnp.array([False]),
)
```

---

## 8. Manuscript Improvements & Corrected Scientific Framing

- **Researcher-first narrative (`paper/source_to_field/main.pdf`, 18 pp):** Structured around six worked examples (`sec:ex1`–`sec:ex6`), unified mathematical framework, reference validation, closed-loop identifiability, and 80-cell multiscale pharmacological modeling (`sec:multiscale`, Fig. 13, Table 5). Detailed solver derivations and benchmark tables reside in `paper/source_to_field/supplement.pdf` (15 pp).
- **Accurate ephaptic framing:** Table 6 (`tab:simulators`) explicitly states `"Pairwise voltage kernel; computed \phi not fed back"` under `"Field effects on neurons"`, with an explicit footnote noting that self-consistent 3D EMI/FEM field feedback is not implemented.

---

## 9. Numerical, Scientific & Software Verification

- **Release-candidate gates (`47f8f8e7897794d4f5324f4f775f38fc6d72f205`):**
  - Core & paper-lane CPU suite (`scripts/run_test_gate.py broad --no-stamp`): **`9,136` passed, `55` skipped, `0` failed** (`681.03s`) + `15/15` reference-model paper lanes (**`575` passed, `14` skipped, `0` failed**: 11 established lanes plus `wacongne2012` `10/10`, `soplata2017` `2/2`, `liang2015_pknmm` `1/1`, `propofol_macaque_multiscale` `2/2`), plus `13/13` foundational models inside `broad`.
  - Targeted GPU suite (`test_soplata2017_api.py`, `test_liang2015_api.py`, `test_propofol_macaque_api.py`, `test_propofol_flagship.py`, `test_multiscale.py`, `test_export_dashboard_notebook.py`, `test_wacongne2012_api.py`): **`32` passed in `921.25s`, `0` failed**.
  - Static & packaging gates: `run_test_gate.py report` PASS, `test_hh_batch.py` `20 passed` across `py315ci` (f32/f64) & `jaxfne`, `test_script_repo_root_guard.py` `3 passed`, `check_tree_size.py` (`2,987` files, `71,359,206` B, `violations=0`), `check_record_integrity.py --check` (`304/304 pinned, violations=0`), `mkdocs build --strict` PASS (`3.06s`), `python -m build` + `twine check` PASS, isolated-venv wheel install + smoke (`hstate_public_api_extensions.py` & `test_unseen_public_api_model.py` `1 passed in 6.63s`) PASS.
- **Wacongne et al. (2012) Single Frozen Canonical Configuration Audit (`N_TOTAL = 1,320`, `wacongne2012_canonical_single_config.json`):**
  - Under ONE frozen parameter vector (`C_canon_B_ca35_inst`: `w_M_chain=4.5`, `ca_scale=3.5`, `ca_tau_ms=0.0`, `w_mp_readout_scale=2.0`, `n=5` seeds, no per-paradigm retuning at evaluation): **6/8 paradigms PASS** (Fig. 3 delay line `g392=449.50 ms`, Fig. 2 `10%` oddball `d=6.71` & monotonic `sMMN_layer`, Fig. 4 learned weight `0.155` at stage `179`, Fig. 6 local–global `d=4.07` & `-4.20 Hz`, Fig. 7 omission `AMPA d=3.33` & `98.7%` vs `-71.6%`, Fig. 9 `AA > AB` `+2.24 Hz, d=1.35, p=0.0389`) and **2/8 honest PARTIAL** (Fig. 5 even-index alternating `P_A` NMDA `p=0.0382`, `D_A` rate `p=0.0513`; Fig. 8 duration `200 ms` omit `d=3.68`, `150 ms` `DB` `d=0.95, p=0.101`).
  - **Provenance & negative results:** Literal `L0` failure (`W_MA->PB = 0.0`) and `C_canon_A` pilot failure (`d=-0.042`) are preserved; `C_canon_B` inherits `w_M_chain=4.5` and `w_mp_readout_scale=2.0` from prior mechanistic diagnostics (`L0/L1b/M1/M2` lineages), with 3-seed pilot overlap on Figs. 2 and 7 (`calibrated/pilot-overlapping` on Figs. 2, 7, 9; `out-of-pilot evaluation` on Figs. 3, 4, 5, 6, 8).

---

## 10. Remaining Limitations & Next Scientific Programme

- **Limitations:** Qualitative Ching-inspired `TC–RE–PY` circuitry and phenomenological Jansen–Rit dipole proxies are not calibrated patient fits; unregularized reverse-mode AD diverges over 2,000 ms spiking horizons; 3D self-consistent EMI/FEM ephaptic feedback and active dendritic $\mathrm{Ca}^{2+}$/bAP mechanisms remain future work.
- **Post-v0.5.15 scientific programme (separate isolated feature branches; Soplata 2017, Liang 2015, and exploratory macaque `M1`–`M5` ablation are already delivered in this RC):** Generalized signed 4-component extracellular power & population cross-spectral/coherence metrics (`task-post0515-field-spectral`), active dendritic $\mathrm{Ca}^{2+}$/bAP mechanisms (`task-post0515-active-dendrites`, Phase C hold), general multi-protocol Fisher/Jacobian experimental design (`task-post0515-experimental-design`), and pure-JAX scan-unroll / workload-default evaluations (`task-post0515-jax-scan-unroll`, `task-post0515-jax-workload-defaults`).

---

## 11. Permanent GitHub Links (`47f8f8e7897794d4f5324f4f775f38fc6d72f205`)

- **Tree root:** [https://github.com/HNXJ/jaxfne/tree/47f8f8e7897794d4f5324f4f775f38fc6d72f205](https://github.com/HNXJ/jaxfne/tree/47f8f8e7897794d4f5324f4f775f38fc6d72f205)
- **Executable Propofol Notebook:** [`examples/propofol_multiscale_demo.ipynb`](https://github.com/HNXJ/jaxfne/blob/47f8f8e7897794d4f5324f4f775f38fc6d72f205/examples/propofol_multiscale_demo.ipynb)
- **Three-Cell Tutorial Motif & Public-API Examples:** [`examples/propofol_three_cell_motif_tutorial.py`](https://github.com/HNXJ/jaxfne/blob/47f8f8e7897794d4f5324f4f775f38fc6d72f205/examples/propofol_three_cell_motif_tutorial.py), [`examples/hstate_public_api_extensions.py`](https://github.com/HNXJ/jaxfne/blob/47f8f8e7897794d4f5324f4f775f38fc6d72f205/examples/hstate_public_api_extensions.py)
- **Propofol Flagship & Qualification:** [`examples/propofol_multiscale_flagship.py`](https://github.com/HNXJ/jaxfne/blob/47f8f8e7897794d4f5324f4f775f38fc6d72f205/examples/propofol_multiscale_flagship.py), [`paper/source_to_field/data/propofol_multiscale_qualification.json`](https://github.com/HNXJ/jaxfne/blob/47f8f8e7897794d4f5324f4f775f38fc6d72f205/paper/source_to_field/data/propofol_multiscale_qualification.json), [`fig13_multiscale_propofol.pdf`](https://github.com/HNXJ/jaxfne/blob/47f8f8e7897794d4f5324f4f775f38fc6d72f205/paper/source_to_field/figures/fig13_multiscale_propofol.pdf)
- **Manuscript & Supplement:** [`paper/source_to_field/main.pdf`](https://github.com/HNXJ/jaxfne/blob/47f8f8e7897794d4f5324f4f775f38fc6d72f205/paper/source_to_field/main.pdf), [`paper/source_to_field/supplement.pdf`](https://github.com/HNXJ/jaxfne/blob/47f8f8e7897794d4f5324f4f775f38fc6d72f205/paper/source_to_field/supplement.pdf)
- **Dashboard Notebooks:** [`dashboard/notebooks/propofol-multiscale.html`](https://github.com/HNXJ/jaxfne/blob/47f8f8e7897794d4f5324f4f775f38fc6d72f205/dashboard/notebooks/propofol-multiscale.html), [`dashboard/notebooks/wacongne-2012.html`](https://github.com/HNXJ/jaxfne/blob/47f8f8e7897794d4f5324f4f775f38fc6d72f205/dashboard/notebooks/wacongne-2012.html), [`dashboard/notebooks/propofol-macaque-multiscale.html`](https://github.com/HNXJ/jaxfne/blob/47f8f8e7897794d4f5324f4f775f38fc6d72f205/dashboard/notebooks/propofol-macaque-multiscale.html)
- **Wacongne (2012) Single-Config & Lineages:** [`artifacts/etudes/papers/wacongne2012/results/wacongne2012_canonical_single_config.json`](https://github.com/HNXJ/jaxfne/blob/47f8f8e7897794d4f5324f4f775f38fc6d72f205/artifacts/etudes/papers/wacongne2012/results/wacongne2012_canonical_single_config.json), [`artifacts/etudes/papers/wacongne2012/results/wacongne2012_lineage_investigation.json`](https://github.com/HNXJ/jaxfne/blob/47f8f8e7897794d4f5324f4f775f38fc6d72f205/artifacts/etudes/papers/wacongne2012/results/wacongne2012_lineage_investigation.json)
