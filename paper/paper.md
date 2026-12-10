---
title: 'JaxFNE: Tensor-Field Neural Equations, Compositional Simulation, and Reproducible Validation in JAX'
tags:
  - Python
  - JAX
  - computational neuroscience
  - spiking neural networks
  - laminar cortex
authors:
  - name: '[OWNER-FILL: Full Name]'
    orcid: '[OWNER-FILL: 0000-0000-0000-0000]'
    corresponding: true
    affiliation: 1
affiliations:
  - name: '[OWNER-FILL: Institution, City, Country]'
    index: 1
date: 2026-12-06
bibliography: paper.bib
---

# Summary

`JaxFNE` is an open-source Python and JAX software package for constructing and simulating multi-population spiking neural networks with explicit, contract-checked separation between neural dynamics, synaptic/external sources, field-proxy readouts, and probe operators. Built around a Tensor-Field Neural Equations (`TFNE`) composition grammar, `JaxFNE` lets researchers declare laminar and multi-area architectures (`Configuration`, `NeuronalTensor`), compile sparse connectivity rules deterministically with explicit PRNG key derivation, and run compiled JAX simulations across Izhikevich [@Izhikevich2003], conductance-based Adaptive Exponential Integrate-and-Fire (`AdEx`) [@Brette2005], and Hodgkin–Huxley emitter routes. Implemented readouts carry explicit scope metadata distinguishing relative proxy observables (`physical_amplitude_calibrated = False`) from physically calibrated units, and configuration/simulation validators refuse silent parameter drops or unconsumed options at construction or simulation time.

# Statement of Need

Multi-scale neural modeling workflows routinely couple spiking network kernels, external inputs, synaptic plasticity, and extracellular field projections (e.g., LFP proxies) inside monolithic scripts. When stage boundaries and units remain implicit, it becomes difficult to verify whether an observation probe perturbs underlying neural state, whether a model extension reduces cleanly to its base semantics, or which numerical regime (CPU vs. GPU, `float32` vs. `float64`) a published result depends on. `JaxFNE` addresses this by encoding stage ownership, reduction identities, and claim boundaries directly in the software API and validation suite.

# State of the Field

Established simulators provide complementary capabilities. `NEURON` [@Hines1997] and `NetPyNE` [@DuraBernal2019] are standard environments for morphologically detailed biophysical networks, while `Brian 2` [@Stimberg2019] offers equation-oriented spiking simulation with flexible code generation. `LFPy 2.0` [@Hagen2018] computes extracellular potentials (LFP, ECoG, EEG, and MEG) from multicompartment transmembrane currents. Within the JAX ecosystem, `Jaxley` [@Deistler2025] enables differentiable simulation and gradient-based fitting of biophysically detailed neuron models.

`JaxFNE` complements these tools rather than replacing them: it focuses on typed `TFNE` stage composition (dynamics, source, field proxy, probe) with fail-closed configuration validation, deterministic PRNG domain separation, and explicit separation between uncalibrated proxy readouts and physical solvers. Currently, `JaxFNE` implements linear laminar field proxies and point-neuron/laminar network emitters without active dendritic multicompartment network biophysics or FEM/BEM realistic-head MEG solvers, and gradient-free tuning (`Model.tune` candidate batching) is separated from verified differentiable routes.

# Software Design

`JaxFNE` organizes simulation pipelines into four typed stages:

1. **Declarative specification (`Configuration`, `NeuronalTensor`):** Users define populations, cell types, laminar/area geometry, receptor mechanisms, and sparse connection rules (`density`, `bernoulli`, `capped_bernoulli`, `fixed_indegree`, `multinomial`, and spatially localized sampling). `refuse_*` validators reject unconsumed or conflicting arguments loudly.
2. **Deterministic compilation (`compile_connection_rules`, `construct`):** Connection rules compile host-side into compact `int32`/`float32` edge arrays (or `float64` when both `dtype="float64"` and `jax_enable_x64=True` are set, preserving exact `float64` delay step rounding) using `jax.random.fold_in` per rule, preserving deterministic seed reproducibility under fixed JAX and runtime versions.
3. **Compiled simulation kernels (`simulate`):** `jax.lax.scan`-based kernels integrate Izhikevich (`EdgeList` and dense), `AdEx` (exponential and Euler decay, optional intra-step fixed-point rounds for zero-delay same-step edges, per-layer `poisson_drive`, and opt-in manipulation hooks), and Hodgkin–Huxley emitters on CPU and CUDA GPUs.
4. **Observation purity and interoperability:** Default `field()` and `probe()` operators execute strictly downstream of neural state (preserving probe-independent neural state $X$, with zero-source linearity $Q = 0 \Rightarrow Y = 0$; opt-in `source_feedback` and `ephaptic_field` hooks expose explicit feedback paths), with Neurodata Without Borders (`NWB`) [@Ruebel2022] interoperability via the companion `jnwb` package.

# Research Impact Statement

`JaxFNE` (`v0.5.13` published on PyPI) underpins reproducible cortical circuit benchmarks and ongoing laminar omitted-stimulus modeling (`jomission`). Published-model replication suites in the repository cover Brunel balanced networks [@Brunel2000], Izhikevich cortical rhythms [@Izhikevich2003], Potjans–Diesmann cortical microcircuits [@Potjans2014], and AdEx cortical parameterizations/mean-field benchmarks [@Tahvili2026], alongside documented negative and unresolved preregistered results retained without post-hoc retuning. In `v0.5.13`, `JaxFNE` adds Prönneke et al. [@Pronneke2015] `VIP` AdEx defaults (`ADEX_CELL_TYPE_DEFAULTS`) and layer-targeted `poisson_drive` supporting four-class explicit-`L1` column configurations, deprecates `pynwb_compat` in favor of `jaxfne.jnwb_view` while preserving `0.5.x` compatibility, and enables construction and CUDA execution up to 66,552-neuron (`23.4M`-edge) cortical column scales within bounded memory (`1,204 MiB` GPU memory and `4,209 MiB` host RSS for `71.7 Hz`-driven `50 ms` runs on an NVIDIA RTX A4000).

# AI Usage Disclosure

AI coding assistants (Claude and Gemini models) were used during software refactoring, test generation, benchmark execution, and manuscript drafting under human direction. All architectural decisions, scientific claims, numerical acceptance thresholds, and final verification outputs were reviewed and verified by the human author, who takes full responsibility for the software and text.

# Acknowledgements

[OWNER-FILL: Funding and contributor acknowledgements]

# References
