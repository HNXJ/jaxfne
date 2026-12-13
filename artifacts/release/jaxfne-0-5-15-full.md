# JaxFNE v0.5.15 — Multiscale Biophysical Modeling, Public-API Extensibility & Scientific Qualification

**Candidate revision:** `HNXJ/jaxfne@dev` (`c5f7f891f7a5ae7123ed759eb4d559745b144363`) · **Package version:** `jaxfne==0.5.15` (pre-release candidate on the development branch; PyPI publication follows final release review)  
**Repository:** [https://github.com/HNXJ/jaxfne](https://github.com/HNXJ/jaxfne)

---

## 1. Executive Summary

JaxFNE (`JAX Field Neural Equations`) v0.5.15 unifies cellular biophysics, plastic spiking microcircuits, macroscopic neural-mass populations, pharmacokinetic/pharmacodynamic (PK/PD) modulation, and extracellular volume conduction within a single composable, differentiable Python/JAX framework.

This release directly addresses two core challenges in computational neuroscience:
1. **Multiscale composition with bidirectional feedback:** Coupling molecular drug kinetics and biophysical spiking neurons ($\Delta t = 0.2\,$ms) bidirectionally with macroscopic cortical neural-mass regions ($\Delta t = 0.5\,$ms) and projecting both onto conserved 1D laminar current-source density (CSD) and spherical scalp EEG sensors.
2. **Researcher-first extensibility and exposition:** Allowing neuroscientists to define custom pure-JAX ion channels, population ODEs, pharmacological targets, and cross-scale coupling edges strictly through the public API (`import jaxfne as jtfne`) without modifying package internals, while restructuring the companion manuscript around worked scientific workflows rather than low-level solver diagnostics.

---

## 2. Point-by-Point Correspondence with Jason's Feedback

| Recommendation from Jason Sherfey | Implemented Solution in JaxFNE v0.5.15 | Primary Evidence & Location |
|---|---|---|
| **1. General-purpose PK/PD & concentration-dependent modulation** | Drug-agnostic `CompartmentPKParams` (1–3 compartments + effect-site $k_{e0}$), `hill_occupancy`, `allosteric_modulation`, `make_pkpd_node`, and auto-registered H-State rule `pkpd_modulation` (`0` hardcoded drug names in `jaxfne/`). | [`jaxfne/multiscale/pkpd.py`](https://github.com/HNXJ/jaxfne/blob/c5f7f891f7a5ae7123ed759eb4d559745b144363/jaxfne/multiscale/pkpd.py), [`jaxfne/hdp_rules_pkpd.py`](https://github.com/HNXJ/jaxfne/blob/c5f7f891f7a5ae7123ed759eb4d559745b144363/jaxfne/hdp_rules_pkpd.py) |
| **2. Support domains independently & composed together** | Each domain (`ChannelSpec` cells, `AdEx`/`AdEx2Comp`/Hines/Izhikevich/LIF, `JansenRit`/`Rate`, `PK/PD`, `experimental_poisson_1d`, `eeg_sphere_leadfield`) runs standalone or composes via `SubsystemNode` + `CouplingEdge` + `simulate_coupled_system(..., strict_units=True)`. | [`jaxfne/multiscale/coupling.py`](https://github.com/HNXJ/jaxfne/blob/c5f7f891f7a5ae7123ed759eb4d559745b144363/jaxfne/multiscale/coupling.py), [`jaxfne/multiscale/observation.py`](https://github.com/HNXJ/jaxfne/blob/c5f7f891f7a5ae7123ed759eb4d559745b144363/jaxfne/multiscale/observation.py) |
| **3. All-in-one propofol multiscale demonstration** | Independent published-literature pipeline: Schnider (1998) 180 s PK $\to$ Hill $\mathrm{GABA}_A$ PD $\to$ Ching (2010)-inspired `TC–RE–PY` column ($I_T$, $I_h$) $\leftrightarrow$ 4-region Jansen–Rit cortex (10 ms delays) $\to$ 1D CSD & 8-sensor EEG (`70.1x` EEG alpha surge, `152.2x` CSD alpha surge, 4 falsifiable controls). | [`examples/propofol_multiscale_flagship.py`](https://github.com/HNXJ/jaxfne/blob/c5f7f891f7a5ae7123ed759eb4d559745b144363/examples/propofol_multiscale_flagship.py), [`examples/propofol_multiscale_demo.ipynb`](https://github.com/HNXJ/jaxfne/blob/c5f7f891f7a5ae7123ed759eb4d559745b144363/examples/propofol_multiscale_demo.ipynb) |
| **4. Exploit H-State via unified composition** | Unified `QuantityKind` (`B -> R -> E`) H-State registry hosts both `pkpd_modulation` and arbitrary `register_macro_bridge_rule` bidirectional micro–macro coupling inside `simulate_adex_hdp_registered` / `simulate_adex2comp_hdp_registered`. | [`jaxfne/hdp_rule.py`](https://github.com/HNXJ/jaxfne/blob/c5f7f891f7a5ae7123ed759eb4d559745b144363/jaxfne/hdp_rule.py), [`jaxfne/hdp_rules_multiscale.py`](https://github.com/HNXJ/jaxfne/blob/c5f7f891f7a5ae7123ed759eb4d559745b144363/jaxfne/hdp_rules_multiscale.py) |
| **5. Straightforward public-API custom equations & channels** | `jtfne.multiscale.ChannelSpec`, `jtfne.emitter_registry.register_channel`, `jtfne.multiscale.CustomPopulationSpec`, `jtfne.hdp_rules_pkpd`, and `jtfne.hdp_rules_multiscale` exposed directly via `import jaxfne as jtfne`. | [`examples/hstate_public_api_extensions.py`](https://github.com/HNXJ/jaxfne/blob/c5f7f891f7a5ae7123ed759eb4d559745b144363/examples/hstate_public_api_extensions.py), [`tests/test_hstate_public_api_extensions.py`](https://github.com/HNXJ/jaxfne/blob/c5f7f891f7a5ae7123ed759eb4d559745b144363/tests/test_hstate_public_api_extensions.py) |
| **6. Mathematical, numerical, AD & biological qualification** | Verified PK $C_e$ convergence ($4.44\times 10^{-16}\,$ug/mL), step-size sensitivity, 10.0 ms delay causality, `strict_units=True` refusal, short-horizon `float64` AD-vs-FD ($\le 1.72\times 10^{-5}$), long-horizon Lyapunov growth disclosure, and single-cell vs macrocolumn units. | [`paper/source_to_field/data/propofol_multiscale_qualification.json`](https://github.com/HNXJ/jaxfne/blob/c5f7f891f7a5ae7123ed759eb4d559745b144363/paper/source_to_field/data/propofol_multiscale_qualification.json), [`tests/test_propofol_flagship.py`](https://github.com/HNXJ/jaxfne/blob/c5f7f891f7a5ae7123ed759eb4d559745b144363/tests/test_propofol_flagship.py) |
| **7. Researcher-oriented manuscript & precise ephaptic framing** | Restructured around 6 worked examples and scientific applications; explicit `"Field effects on neurons"` row & footnote in Table 6 (`tab:simulators`); low-level solver proofs & benchmarks moved to Supplement; new Section 6 + Fig. 13 + Table 5. | [`paper/source_to_field/main.pdf`](https://github.com/HNXJ/jaxfne/blob/c5f7f891f7a5ae7123ed759eb4d559745b144363/paper/source_to_field/main.pdf), [`paper/source_to_field/supplement.pdf`](https://github.com/HNXJ/jaxfne/blob/c5f7f891f7a5ae7123ed759eb4d559745b144363/paper/source_to_field/supplement.pdf) |

---

## 3. Unified H-State Architecture & Mathematical Formulation

JaxFNE organizes multiscale dynamics around a four-stage source-to-field pipeline:
$$M(z)\,\dot{z} = F\big(z, u, \mathcal{E}(z); \theta\big), \qquad \mathbf{s}(t) = \mathcal{D}_{\mathcal{G}}\,\mathcal{C}_{\mathcal{M}}\!\big(z(t), \dot{z}(t), u(t); \theta\big), \qquad \mathcal{L}_\sigma \phi = \mathbf{s}, \qquad y = \mathcal{H}(z, \phi) + \epsilon.$$

Within this formulation, the **H-State** (`HDPRuleDescriptor`) provides a single composable state-modulation grammar following `QuantityKind` (`B -> R -> E`):
- **Baseline (`B`):** Intrinsic membrane parameters, synaptic weights, and external drives.
- **Relative (`R`):** Rule-owned auxiliary state (`aux`), such as compartment drug concentrations $[C_1, C_2, C_3, C_e]$ and Hill receptor occupancy $\theta_{\mathrm{occ}} \in [0, 1]$, or a circular delay ring buffer coupled to a macroscopic population state.
- **Effective (`E`):** Realized per-step synaptic weight multipliers (`edge_weight`), intrinsic drive biases (`drive_bias`), and macroscopic feedback currents injected into the biophysical step without duplicating the time-stepping kernel.

---

## 4. Independent Modeling Capabilities & Integrated Multiscale Composition

Each modeling layer operates independently and composes cleanly through typed interfaces:
- **Cellular biophysics:** Hodgkin–Huxley (`simulate_hh`), branched Hines cables (`HHMorphology`), AdEx / two-compartment AdEx (`simulate_adex2comp`), and user-defined pure-JAX conductance cells (`ChannelSpec` + `build_conductance_cell_step`).
- **Plastic microcircuits & neural masses:** Event-driven LIF, Izhikevich E/I, inhibitory STDP (`istdp_vogels2011`), Wilson–Cowan / laminar rate networks, Jansen–Rit cortical columns (`simulate_jansen_rit`), and custom population ODEs (`CustomPopulationSpec`).
- **Extracellular forward & inverse solvers:** Exact $O(N)$ telescopic-flux 1D Neumann Poisson (`experimental_poisson_1d` separating numerical backward error $\eta_{\mathrm{num}}$ from source-compatibility defect $\eta_{\mathrm{compat}}$), conserved 3D line-source LFP (`line_source_lfp`), and spherical-head EEG leadfields (`eeg_sphere_leadfield`).
- **Multirate, unit-checked coupling:** `SubsystemNode` (with integer-divisible $\Delta t_i \mid \Delta t_{\mathrm{macro}}$ and declared `input_units`/`output_units`) and `CouplingEdge` (with explicit delay ring buffers and `strict_units=True` validation) compose arbitrary subsystems inside `simulate_coupled_system`.

---

## 5. General-Purpose Pharmaceutical Modeling

The pharmacological layer (`jaxfne.multiscale.pkpd` and `jaxfne.hdp_rules_pkpd`) is completely drug-agnostic:
- **Linear $K$-compartment PK + effect-site ODE (`CompartmentPKParams`, `step_compartment_pk`):** Integrated via RK4 for arbitrary compartment count $K \ge 1$, transfer matrix $A \in \mathbb{R}^{K\times K}$, volumes $V \in \mathbb{R}_{>0}^K$, and effect-site equilibration rate $k_{e0}$.
- **Hill receptor occupancy & allosteric modulation (`hill_occupancy`, `allosteric_modulation`):** Computes $\theta_{\mathrm{occ}} = E_{\max} C_e^n / (\mathrm{EC}_{50}^n + C_e^n)$ and maps occupancy multiplicatively (`base * (1 + gain * occ)`) or additively (`base + gain * occ`) onto synaptic conductances, decay time constants, or intrinsic drives.
- **Zero hardcoded drug or circuit assumptions:** Neither `jaxfne/multiscale/` nor `jaxfne/hdp_rules_pkpd.py` contains propofol-specific, thalamocortical-specific, or Jansen–Rit-specific constants.

---

## 6. Propofol Multiscale Flagship: Architecture, Results, Controls & Qualification

> **Provenance boundary:** This demonstration is constructed independently from published literature—Schnider et al. (1998) human PK ($V_1=4.27\,$L, $k_{e0}=0.456\,\mathrm{min}^{-1}$), Ching et al. (2010)-inspired thalamic $I_T$/$I_h$ rebound bursting, and a 4-region Jansen & Rit (1995) cortical network—rather than clinical patient fitting or external tutorial specifications.

### Architecture
1. **PK/PD:** 180 s clinical Schnider (1998) induction (20 s loading bolus at $3.0\,\mathrm{mg/s}$ + 160 s maintenance at $0.10\,\mathrm{mg/s}$) drives effect-site concentration to $C_e = 3.54\,\mu\mathrm{g/mL}$, yielding Hill $\mathrm{GABA}_A$ modulation factor $2.18\times$ ($\mathrm{EC}_{50}=2.0\,\mu\mathrm{g/mL}, n=1.8$).
2. **Biophysical column ($\Delta t = 0.2\,$ms):** `TC` and `RE` conductance cells (2-gate HH `Na`/`K` + custom pure-JAX $I_T$ and $I_h$ channels) coupled to a two-compartment `PY` cell generating conserved axial currents ($I_{\mathrm{ax}} \le 5.26\,$nA).
3. **Macroscopic cortex ($\Delta t = 0.5\,$ms) & bidirectional loop:** 4-region Jansen–Rit network coupled bidirectionally to `TC–RE–PY` over $10.0\,$ms delays ($\Delta t_{\mathrm{macro}} = 2.0\,$ms, `strict_units=True`).
4. **Observation:** `conserved_dipole_sources` projects pyramidal dipoles onto 1D laminar CSD (`laminar_csd_from_dipole`) and linearly superposes physical dipoles with explicitly typed `neural_mass_dipole_proxy` cortical dipoles onto 8 spherical EEG sensors (`combine_multiscale_eeg`).

### Four Falsifiable Controls (Verified on GPU & CPU)

| Condition | $C_e$ ($\mu\mathrm{g/mL}$) | 8–14 Hz EEG Power ($\mathrm{V}^2$) | 8–14 Hz CSD Power | Result |
|---|---|---|---|---|
| **Baseline** | `0.00` | $2.56 \times 10^{-20}$ | $1.09 \times 10^{-15}$ | Fast tonic TC firing; low alpha |
| **Propofol (coupled)** | `3.54` | $1.79 \times 10^{-18}$ (**70.1×**) | $1.65 \times 10^{-13}$ (**152.2×**) | $I_T$/$I_h$ rebound alpha surge |
| **No $I_T / I_h$ ablation** | `3.54` | $6.06 \times 10^{-24}$ | $4.79 \times 10^{-23}$ | Alpha surge abolished |
| **Zero PD gain** | `3.54` | $2.56 \times 10^{-20}$ | $1.09 \times 10^{-15}$ | Alpha surge abolished |
| **No macro feedback ($w_{\mathrm{fb}}=0$)** | `3.54` | $1.40 \times 10^{-18}$ (**-21.9%**) | $1.20 \times 10^{-13}$ | Bidirectional feedback verified |

### Mathematical & Biological Qualification (`propofol_multiscale_qualification.json`)
- **Numerical convergence:** PK $C_e$ converges across all tested step sizes (spread $4.44\times 10^{-16}\,\mu\mathrm{g/mL}$). The coupled spiking circuit preserves the alpha surge at $\Delta t_{\mathrm{macro}}=2.0, 1.0\,$ms ($70.1\times, 41.0\times$) and $\Delta t_{\mathrm{micro}}=0.1\,$ms ($2.47\times$), while $\Delta t_{\mathrm{micro}}=0.05\,$ms exposes $O(\Delta t)$ semi-implicit spike-width sensitivity in the fast $\tau_m=0.1\,$ms $\mathrm{Na}^+$ channel ($0.38\times$).
- **Scale-interface semantics:** Exact $10.0\,$ms impulse delay verified; `strict_units=True` raises `ValueError` on unit mismatch; `spike_mode="hard"` zeroes spike-path gradients (leaving subthreshold residuals $\le 9.50\times 10^{-22}$), whereas `spike_mode="smooth"` propagates nonzero gradients.
- **Gradient accuracy (`float64`):** Over an 80 ms smooth horizon, `jax.grad` matches central finite differences ($\epsilon=10^{-5}$) to relative errors $2.48\times 10^{-6}$ ($\mathrm{EC}_{50}$), $1.72\times 10^{-5}$ (`pd_gain`), and $1.87\times 10^{-8}$ ($w_{\mathrm{fb}}$). Over the full 2,000 ms oscillatory spiking window, adjoints exhibit expected Lyapunov sensitivity growth relative to finite differences.
- **Observation units & efficiency:** Single pyramidal dipole ($0.031\,\mu\mathrm{V}$ scalp EEG; $10^4$-cell macrocolumn $\sim 312.5\,\mu\mathrm{V}$), exact Kirchhoff balance ($\max|\sum I| = 0.0\,$nA), and zero Poisson compatibility defect ($\eta_{\mathrm{compat}}=0.0$). Cold compile+run: $19.28\,$s; warm run: $2.63\,$s ($7.34\times$ speedup) on RTX A4000.

---

## 7. Minimal Executable Public-API Examples

Users extend JaxFNE solely via `import jaxfne as jtfne` ([`examples/hstate_public_api_extensions.py`](https://github.com/HNXJ/jaxfne/blob/c5f7f891f7a5ae7123ed759eb4d559745b144363/examples/hstate_public_api_extensions.py)):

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

# 2. Attach auto-registered PK/PD or custom macro-bridge rules to H-State
# jtfne.hdp_rules_pkpd.PKPD_RULE_NAME == "pkpd_modulation"
# jtfne.hdp_rules_multiscale.register_macro_bridge_rule(...)
```

---

## 8. Manuscript Improvements & Corrected Scientific Framing

- **Researcher-first narrative (`paper/source_to_field/main.pdf`, 17 pp):** Structured around six worked examples (`sec:ex1`–`sec:ex6`), unified mathematical framework, reference validation, closed-loop identifiability, and multiscale pharmacological modeling (`sec:multiscale`, Fig. 13, Table 5). Detailed solver derivations and benchmark tables reside in `paper/source_to_field/supplement.pdf` (12 pp).
- **Accurate ephaptic framing:** Table 6 (`tab:simulators`) explicitly states `"Pairwise voltage kernel; computed \phi not fed back"` under `"Field effects on neurons"`, with an explicit footnote noting that self-consistent 3D EMI/FEM field feedback is not implemented.

---

## 9. Numerical, Scientific & Software Verification

- **Release-candidate gates (`c5f7f891f7a5ae7123ed759eb4d559745b144363`):**
  - Core & paper-lane CPU suite (`scripts/run_test_gate.py broad --no-stamp`): **`9,131` passed, `55` skipped, `0` failed** (including `12/12` reference-model paper lanes: `570` passed, `14` skipped, `0` failed, with `wacongne2012` `10/10`, plus `13/13` foundational models).
  - Targeted GPU suite (`tests/test_public_surface_contract_v0413.py`, `test_hstate_public_api_extensions.py`, `test_multiscale.py`, `test_propofol_flagship.py`, `test_export_dashboard_notebook.py`, `test_wacongne2012_api.py`): **`42` passed, `0` failed**.
  - Static & packaging gates: `run_test_gate.py report` PASS, `mkdocs build --strict` PASS, `python -m build` + `twine check` PASS, isolated-venv wheel install + public-API smoke PASS.
- **Wacongne et al. (2012) distinct lineages (`N_TOTAL = 1,320`):**
  - **`L0` (Literal printed equations):** Preserved failure ($I_{\mathrm{NMDA}} \le 1.294 < \mathit{Th}_{\mathrm{Ca}} = 2.5$; $W_{M\to P} = 0.0$).
  - **`L1` (Near-literal $\mathrm{Ca}^{2+}$ resolution):** Instantaneous $I_{\mathrm{Ca}}=I_{\mathrm{NMDA}}$ at `ca_scale=1.0` fails even down to $c_d=20$, whereas physiological postsynaptic calcium integration ($\tau_{\mathrm{Ca}}=20\,$ms) restores causal STDP at **`ca_scale=1.0`** ($W_{M_A\to P_B}=0.539$, Fig. 7 omission $d=6.62, p=0.0075$).
  - **`M1` (Corrected alternating Fig. 5):** Fixing an odd-index tone-sampling bug yields an honest modest `AAA > AB` contrast at $\mathrm{ISI}=200\,$ms ($P_A$ NMDA $d=1.32, p=0.0414$; $D_A$ rate $d=0.98, p=0.093$).
  - **`M2` (Fig. 9 resolution):** Doubling predictive $M\to P$ readout efficacy (`w_mp_readout_scale=2.0`) after 1,500-pair pretraining overcomes column $A$'s local adaptation floor to recover **`AA > AB`** ($+7.36\,$Hz, $d=4.03, p=8.38\times 10^{-4}$) while preserving Fig. 7 omission ($d=2.64, p=0.0448$).

---

## 10. Remaining Limitations & Collaboration Opportunities

- **Limitations:** Qualitative Ching-inspired `TC–RE–PY` circuitry and phenomenological Jansen–Rit dipole proxies are not calibrated patient fits; semi-implicit stepping exhibits $O(\Delta t)$ spike-width sensitivity at $\Delta t_{\mathrm{micro}}=0.05\,$ms; long-horizon spiking adjoints diverge under Lyapunov sensitivity; 3D self-consistent EMI/FEM ephaptic feedback and active dendritic $\mathrm{Ca}^{2+}$/bAP mechanisms remain future work.
- **Collaboration with Jason:** Ready to plug in exact reference equations and tutorial specifications for André's propofol thalamocortical–cortical model directly through `ChannelSpec`, `pkpd_modulation`, `register_macro_bridge_rule`, and `simulate_coupled_system`.

---

## 11. Permanent GitHub Links (`c5f7f891f7a5ae7123ed759eb4d559745b144363`)

- **Tree root:** [https://github.com/HNXJ/jaxfne/tree/c5f7f891f7a5ae7123ed759eb4d559745b144363](https://github.com/HNXJ/jaxfne/tree/c5f7f891f7a5ae7123ed759eb4d559745b144363)
- **Executable Propofol Notebook:** [`examples/propofol_multiscale_demo.ipynb`](https://github.com/HNXJ/jaxfne/blob/c5f7f891f7a5ae7123ed759eb4d559745b144363/examples/propofol_multiscale_demo.ipynb)
- **Public-API H-State Examples:** [`examples/hstate_public_api_extensions.py`](https://github.com/HNXJ/jaxfne/blob/c5f7f891f7a5ae7123ed759eb4d559745b144363/examples/hstate_public_api_extensions.py)
- **Propofol Flagship & Qualification:** [`examples/propofol_multiscale_flagship.py`](https://github.com/HNXJ/jaxfne/blob/c5f7f891f7a5ae7123ed759eb4d559745b144363/examples/propofol_multiscale_flagship.py), [`paper/source_to_field/data/propofol_multiscale_qualification.json`](https://github.com/HNXJ/jaxfne/blob/c5f7f891f7a5ae7123ed759eb4d559745b144363/paper/source_to_field/data/propofol_multiscale_qualification.json), [`fig13_multiscale_propofol.pdf`](https://github.com/HNXJ/jaxfne/blob/c5f7f891f7a5ae7123ed759eb4d559745b144363/paper/source_to_field/figures/fig13_multiscale_propofol.pdf)
- **Manuscript & Supplement:** [`paper/source_to_field/main.pdf`](https://github.com/HNXJ/jaxfne/blob/c5f7f891f7a5ae7123ed759eb4d559745b144363/paper/source_to_field/main.pdf), [`paper/source_to_field/supplement.pdf`](https://github.com/HNXJ/jaxfne/blob/c5f7f891f7a5ae7123ed759eb4d559745b144363/paper/source_to_field/supplement.pdf)
- **Dashboard Notebooks:** [`dashboard/notebooks/propofol-multiscale.html`](https://github.com/HNXJ/jaxfne/blob/c5f7f891f7a5ae7123ed759eb4d559745b144363/dashboard/notebooks/propofol-multiscale.html), [`dashboard/notebooks/wacongne-2012.html`](https://github.com/HNXJ/jaxfne/blob/c5f7f891f7a5ae7123ed759eb4d559745b144363/dashboard/notebooks/wacongne-2012.html)
- **Wacongne (2012) Lineages:** [`artifacts/etudes/papers/wacongne2012/results/wacongne2012_lineage_investigation.json`](https://github.com/HNXJ/jaxfne/blob/c5f7f891f7a5ae7123ed759eb4d559745b144363/artifacts/etudes/papers/wacongne2012/results/wacongne2012_lineage_investigation.json)
