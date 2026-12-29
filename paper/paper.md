---
title: 'JaxFNE: Differentiable Multiscale Neural Modeling and Extracellular Field Simulation in JAX'
tags:
  - Python
  - JAX
  - computational neuroscience
  - multiscale neural modeling
  - extracellular field simulation
  - spiking neural networks
authors:
  - name: '[OWNER-FILL: Full Name]'
    orcid: '[OWNER-FILL: 0000-0000-0000-0000]'
    corresponding: true
    affiliation: 1
affiliations:
  - name: '[OWNER-FILL: Institution, City, Country]'
    index: 1
date: 2026-12-29
bibliography: paper.bib
---

# Summary

`JaxFNE` is an open-source Python and JAX software package for unified, differentiable, multiscale computational neuroscience. Rather than gluing separate simulators together for ion channels, spiking circuits, pharmacology, extracellular recordings, and macroscopic neural masses, `JaxFNE` provides one shared `jax.lax.scan` biophysical core onto which extensions attach or detach through a single typed state-evolution contract (`HDP` / `H`-state rules). Above the core, a bi-directional generative codec (`JDNA`) maps compact rule-based `PseudoGenome` specifications to realized `NeuronalTensor` phenotypes and compresses realized models back to validated structural genomes. Below the core, a pure downstream observation pipeline extracts simultaneous patch/voltage-clamp currents, cleft neurotransmitter and ligand-receptor occupancies, laminar spike rasters, intracellular membrane potentials, Kirchhoff-conserved 1D Poisson potentials, hybrid line-source local field potentials (LFPs) on 3D tilted and impedance-filtered Neuropixels and linear laminar (DBC) probes, and spherical-head EEG and MEG leadfields. Public configuration, unit, and scope boundaries are validated fail-closed across supported routes, and differentiable routes support `jax.grad`, `jax.jacfwd` Fisher information analysis, and Optax- or AGSDR-based parameter recovery with common-random-number (CRN) evaluation.

# Statement of Need

Contemporary multiscale neuroscience workflows typically split across incompatible tools: one simulator for ion channels and cables, another for spiking networks, a third for extracellular potentials and probes, a fourth for whole-brain neural-mass dynamics, and ad-hoc scripts for pharmacokinetics/pharmacodynamics (PK/PD) or optimization. Bridging these stacks manually creates three recurring scientific failures: (1) end-to-end automatic differentiation breaks at simulator boundaries; (2) implicit unit conversions and current-balance assumptions obscure whether a macroscopic field or probe readout preserves Kirchhoff conservation or inadvertently perturbs neural state; and (3) ablating or toggling a biological mechanism—such as inhibitory plasticity, extracellular potassium accumulation, ligand modulation, ephaptic coupling, or thalamocortical feedback—often requires rewriting the simulation loop rather than flipping a rule descriptor.

`JaxFNE` addresses all three gaps inside one JAX-native package. Supported biophysical extensions attach to the shared compiled core via explicit, descriptor-checked rules; in tested configurations (`pkpd_modulation`, `ion_nernst_k_accumulation`, and `register_macro_bridge_rule` on `AdEx2Comp`), disabling a rule or zeroing its modulation gain recovers the unaugmented base core trajectory within floating-point tolerance. Default observation operators are pure functions $Y = \mathcal{O}(X, Q)$ evaluated strictly downstream of neural state $X$ with explicit epistemic and unit metadata (`RELATIVE_PROXY`, `REDUCED_PHYSICAL`, `CALIBRATED`), so recording choices do not mutate $X$; linear field operators additionally satisfy null-source invariance ($Q = 0 \Rightarrow Y = 0$). Numerical routes pair exact exponential or semi-implicit integrators with fail-closed validation across supported public interfaces and reproducible PRNG domain separation across development ($K_D$), runtime simulation ($K_S$), and optimization ($K_A$).

# State of the Field

Established simulators excel at complementary niches. `NEURON` [@Hines1997] and `NetPyNE` [@DuraBernal2019] are gold-standard environments for morphologically detailed biophysical networks. `Brian 2` [@Stimberg2019] provides equation-oriented spiking simulation with flexible code generation. `LFPy 2.0` [@Hagen2018] computes multimodal extracellular potentials (LFP, ECoG, EEG, and MEG) from multicompartment transmembrane currents using the hybrid scheme [@Hagen2016]. `The Virtual Brain` (`TVB`) [@SanzLeon2013] models whole-brain neural-mass networks. Within the JAX ecosystem, `Jaxley` [@Deistler2025] enables differentiable simulation and gradient-based training of detailed multicompartment neurons.

The table below summarizes representative capabilities relative to the cited versions and published documentation of `NEURON`/`NetPyNE` [@Hines1997; @DuraBernal2019], `Brian 2` [@Stimberg2019], `LFPy 2.0` [@Hagen2018], `TVB` [@SanzLeon2013], and `Jaxley` [@Deistler2025] (scope notes reflect primary public APIs rather than custom third-party extensions):

| Capability | NEURON / NetPyNE | Brian 2 | LFPy 2.0 | TVB | Jaxley | `JaxFNE` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Spiking + population emitters | Detailed & point | Equation-defined | Via host simulator | Neural-mass models | Multicompartment | Point, 2-comp & mass |
| Composable state/drug/plasticity plugins | NMODL / Python hooks | User equations | Host-managed | Custom models | Custom channels | Typed `HDP`/`H`-state |
| Conserved CSD + 3D probes + impedance | Via cable / LFPy | External scripts | Line/point LFP + impedance (NumPy) | Not built in | External scripts | Built-in (JAX, RC filter) |
| EEG / MEG leadfields | Via LFPy | External scripts | Spherical & FEM/BEM | Spherical & BEM/FEM | External scripts | Spherical-head (JAX) |
| Bi-directional rule-based genome (`JDNA`) | Not built in | Not built in | Not built in | Not built in | Not built in | `develop` $\leftrightarrow$ `compress` |
| Differentiable AD + Fisher / OED + CRN | External / non-JAX | Non-JAX | Non-JAX | Non-JAX | JAX AD (grad / Optax) | JAX AD + Fisher / CRN |
| Fail-closed unit / scope / conservation checks | Partial (domain-specific) | Dimensional units | Geometry/current API | Model-specific | Partial | Unit, scope & Neumann |

`JaxFNE` complements rather than replaces these tools. It does not target full 3D reconstructed active-dendrite morphologies at `NEURON` scale or subject-specific finite/boundary-element (FEM/BEM) head meshes; instead, it unifies composable multiscale biophysics, toggleable state extensions, realistic downstream probe/field models, generative specification, and JAX-native differentiability in one lightweight Python package.

# Software Architecture

`JaxFNE` is organized around four composable layers illustrated in Figure 1.

![JaxFNE architecture showing the bi-directional JDNA codec, the shared `jax.lax.scan` biophysical core with toggleable `H`-state/`HDP` rule sockets (ion/Nernst, ligand PK/PD, plasticity, and multirate macro bridge), JAX automatic differentiation/OED loop, and the pure downstream observation pipeline spanning patch-clamp through 3D probes and EEG/MEG leadfields.](fig1_architecture.png)

## 1. Bi-Directional `JDNA` Generative Codec (`jaxfne.jdna`)

Circuit structure is expressed through a canonical pipeline:

$$\text{PseudoGenome (JDNA)} \xrightleftharpoons[\text{compress\_to\_jdna}]{\text{develop}(K_D)} \text{NeuronalTensor} \xrightarrow{\text{construct}} \text{Model} \xrightarrow{\text{simulate}(K_S)} \text{Signals}$$

`PseudoGenome` declarations capture areas, laminar depth bands, cell-type fractions with optional tolerance bands, within- and between-area connection rules, mechanism time constants, and reversal potentials. `develop(genome, seed)` realizes a deterministic `NeuronalTensor` carrying SHA-256 provenance and per-value origin metadata. Conversely, `compress_to_jdna(source)` performs deterministic, lossy **structural/statistical** compression of a `NeuronalTensor` (or `Model` exposing one) back into a schema-validated `PseudoGenome`, paired with `jdna_compression_report(...)` to quantify canonical byte size and exact round-trip error in layer counts, cell-type fractions, probabilities, weights, and delays. For very large implicit circuits, an experimental `O(1)`-genome extension (`jaxfne.experimental_hpc.fractal_jdna`) compiles hierarchical networks lazily without materializing dense edge tables.

## 2. One Shared Core with Toggleable `HDP` / `H`-State Rules

Compiled `jax.lax.scan` kernels support Izhikevich [@Izhikevich2003], conductance-based Adaptive Exponential Integrate-and-Fire (`AdEx`, 1- and 2-compartment) [@Brette2005], LIF, Hodgkin–Huxley, Jansen–Rit, and rate emitters across CPU and CUDA backends. Every dynamical extension—homeostatic/inhibitory STDP (`istdp_vogels2011`), distance-weighted lateral ephaptic coupling (`ephaptic_field`), drug-agnostic volume-conserved PK/PD modulation (`pkpd_modulation`), dynamic extracellular `[K+]_o` Nernst shifts (`ion_nernst_k_accumulation`), and bidirectional multirate coupling to arbitrary `CustomPopulationSpec` macroscopic nodes (`register_macro_bridge_rule`)—plugs into the same rule contract:

$$(H, X, B, \Theta) \xrightarrow{\;P\;} (dH, d\Theta), \qquad B \xrightarrow{\;R\;} E$$

Each descriptor explicitly declares its `H`-coordinate layout, auxiliary carries, and plastic targets (`edge_weight`, `drive_bias`); undeclared keys fail loudly rather than being silently ignored. In tested configurations on the shared `AdEx2Comp` core (`pkpd_modulation`, `ion_nernst_k_accumulation`, and `register_macro_bridge_rule`), disabling a rule or setting its modulation gain to zero recovers the unaugmented base core trajectory within floating-point tolerance (`0.0 mV` in the showcase below). Under active `pkpd_modulation`, reversible multiplicative scaling enforces a strictly positive lower bound (`min_w_scale > 0`) documented explicitly in module contracts.

## 3. Pure Downstream Observation & 3D Probe Operators (`jaxfne.multiscale`, `jaxfne.fields`)

Default probes are pure downstream operators $Y = \mathcal{O}(X, Q)$ evaluated on recorded neural state $X$ and current sources $Q$ without mutating $X$; physical feedback from fields into neural dynamics occurs only when explicitly enabled through an `H`-state rule (such as `ephaptic_field`). Separately, linear field operators satisfy null-source invariance ($Q = 0 \Rightarrow Y = 0$), ensuring zero-current inputs produce identically zero field outputs:

- **Microscale ionic, neurotransmitter, and patch-clamp interfaces:** `ChannelSpec`, `IonPoolSpec`, `nernst_potential_mV`, and `step_ion_concentration` integrate dynamic ion concentrations with exact exponential relaxation and CODATA Nernst potentials; `step_neurotransmitter_pool` tracks cleft neurotransmitter clearance `[T](t)` coupled to two-state receptor occupancy; `simulate_voltage_clamp` implements ideal ($R_s = 0$) and finite series-resistance ($R_s > 0$) patch-clamp protocols with exact unit consistency ($I_{\text{clamp}} = (V_{\text{cmd}} - V_m)/R_s$).
- **Conserved dipolar sources & 1D Poisson potential:** `conserved_dipole_sources` builds strictly zero-net-current somatic–dendritic dipoles (`net_current_nA == 0`), and `laminar_csd_from_dipole` solves 1D volume conduction with Neumann compatibility checks and process-local HMAC receipts.
- **3D tilted probes & electrode impedance:** `ElectrodeProbe`, `make_dbc_probe` (linear laminar), and `make_neuropixels_probe` (staggered 2-column geometry inspired by Neuropixels [@Jun2017]) place contacts at arbitrary 3D tip coordinates, tilt angle, and azimuth. `line_source_matrix_3d` and `probe_synapse_kernel` evaluate hybrid line-source kernels [@Hagen2016] using exact 3D lateral distances, and `apply_probe_impedance` applies a causal, differentiable exponential-ZOH RC voltage-divider filter $H(\omega) = G_{\mathrm{DC}} / (1 + j\omega\tau_{\mathrm{eff}})$.
- **Macroscopic leadfields:** Spherical-head `eeg_sphere_leadfield` and Sarvas `meg_sphere_leadfield` map column dipoles directly to scalp EEG and MEG sensors.

## 4. Differentiable Simulation, Optimization & Identifiability

Exact exponential integrators, configurable surrogate/hybrid spike gradients (`hard`, `ste`, `smooth`), `Model.tune` (supporting Optax, `GSDR`, and `AGSDR` transforms), CRN-paired candidate evaluation, and `jax.jacfwd` Fisher information design (`jaxfne.analysis.fisher_design`) allow direct sensitivity analysis and parameter recovery from simulated neural and extracellular observables.

# All-in-One Cortical Circuit Showcase

The standalone reproducible script `examples/joss_all_in_one_cortical_circuit.py` (CPU runtime ~9 s) exercises the entire vertical stack on a single cortical circuit and generates Figure 2:

1. **JDNA round-trip:** Develops `canonical-v1-column-1000n` (`1,000` neurons), compresses it via `compress_to_jdna` (`8,339` canonical JSON bytes), and re-develops it with `0` layer-count error and `0.0` maximum error across cell-type fractions, connection probabilities, and weight gains.
2. **Live toggleable `H`-state rules on one shared core:** Runs `pkpd_modulation`, `ion_nernst_k_accumulation`, and `joss_macro_bridge` inside the same two-compartment `AdEx2Comp` `simulate_adex2comp_hdp_registered` loop; enabling each rule shifts inhibitory synaptic efficacy (`3.0 -> 3.60131 nS`), membrane trajectory via Nernst `[K+]_o` bias (`max |dV_s| = 1.95668 mV`), and multirate macroscopic feedback (`max |dV_s| = 13.84759 mV`), while setting each gain to zero matches the unaugmented `simulate_adex2comp` baseline trajectory exactly (`max |dV_s| = 0.0 mV`).
3. **Simultaneous multimodal readouts:** Simulates an 80E/20I cortical column (`24.3 Hz` mean excitatory rate), records Hodgkin–Huxley patch/voltage-clamp sodium currents showing series-resistance escape (peak inward `I_Na = -182.82 nA` ideal vs. `-87.862 nA` at $R_s = 15\;\mathrm{M}\Omega$), tracks cleft neurotransmitter occupancy, ligand Hill occupancy (peak `0.8217`), and extracellular `[K+]_o` accumulation (`3.5 → 4.7731 mM`, Nernst shift `+7.7633 mV`).
4. **Conserved fields & 3D probes:** Forms Kirchhoff-conserved somatic–dendritic dipoles (`max |net_current| = 0.0 nA`), solves the 1D Poisson laminar potential, evaluates spherical-head EEG, and records Hagen line-source LFP simultaneously on a vertical `0°` DBC linear probe (peak `0.0044 mV`) and a `30°` tilted staggered Neuropixels probe (ideal peak `0.591 µV` vs. `0.557 µV` after causal RC impedance filtering at `5 MΩ`, `180 pF`, **`5.689%` peak attenuation**).
5. **JAX gradient recovery:** Recovers an unknown synaptic gain from the simulated DBC probe LFP in 30 gradient steps (`true = 1.65`, `estimated = 1.64997`, relative error `2.0e-5`).

![Live output of `examples/joss_all_in_one_cortical_circuit.py`: (A) laminar E/I spike raster; (B) Hodgkin–Huxley voltage-clamp `I_Na` and `I_K` currents comparing ideal ($R_s=0$) and $R_s=15\;\mathrm{M}\Omega$ clamp; (C) reversible ligand Hill occupancy, cleft neurotransmitter occupancy, and extracellular `[K+]_o` accumulation; (D) Kirchhoff-conserved 1D Poisson dipolar potential (µV); (E) simultaneous 3D LFP on a vertical `0°` DBC probe vs. a `30°` tilted Neuropixels probe with/without RC impedance filtering; and (F) JAX gradient parameter recovery from the simulated probe LFP.](fig2_cortical_showcase.png)

# Quality Control, Benchmarks & Research Usage

`JaxFNE` maintains an automated regression suite of over 10,900 tests across CPU and CUDA environments (partitionable into fresh-process quarters to bound JAX compilation-cache memory), tracked-tree size and record-integrity gates, optional Neurodata Without Borders (`NWB`) interoperability via `jnwb` [@Ruebel2022], and `26` registered benchmark entries in `dashboard/data/replications.json`: **`17` staged literature replication studies** (including Brunel [@Brunel2000], Potjans–Diesmann [@Potjans2014], Izhikevich [@Izhikevich2003], and Destexhe/CAMINOS benchmarks [@Tahvili2026]) plus **`9` analytical core-method verification suites**, with conditional (`2`), mixed (`4`), in-progress (`5`), and pending (`6`) verdicts preserved transparently and `23/23` known findings audited with zero unlisted violations under `scripts/check_replications.py`. Detailed numerical derivations, PDE convergence studies, and parameter-degeneracy analyses appear in the companion technical preprint (`paper/source_to_field/`). Downstream domain-science applications—including spectrolaminar cortical forward modeling, pathophysiology, multiscale anesthesia PK/PD, predictive omission circuits, biophysical optimal experimental design, and generative-genome learning studies—live separately in the public companion repository [`HNXJ/jaxfne-research`](https://github.com/HNXJ/jaxfne-research).

# AI Usage Disclosure

AI coding assistants (Claude and Gemini models) were used under human direction for software refactoring, feature implementation, test generation, benchmark execution, figure layout, and manuscript drafting. [OWNER-CONFIRM: Prior to submission, the human author reviewed and approved all architectural choices, scientific claims, numerical acceptance checks, verification receipts, and manuscript text, and takes full responsibility for the software and text.]

# Acknowledgements

[OWNER-FILL: Funding and contributor acknowledgements]

# References
