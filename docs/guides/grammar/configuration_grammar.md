# Configuration Grammar

Define a cortical circuit **declaratively**: layers, cell types, connectivity,
stimulus, probes, and runtime, without editing package source. Chain fluent
methods on `Configuration`, then `construct()` compiles your specification into
a runnable model.

`Configuration` is the primary builder for the fluent API path. Everything else:
emitters, source tensors, field proxies, probes, objectives, and manifests, is
*compiled from it*.

```text
        Configuration  (declarative specification — the dial you turn)
              │
         construct()       ← the compiler
              ▼
   Emitter → Source → Field → Probe → Objective → Optimizer → Manifest
```

How biophysical the output is: amplitude calibration, morphology, channel detail,
follows how much detail you put into the `Configuration` (and any
[Jaxley](../interop/jaxley_interop.md) models you bridge in); there is no fixed ceiling in the
backend. Each method below adds specificity to the same chain.

Each method returns a `Configuration`, so the whole model reads as one fluent
sequence:

```python
import jaxfne as jtfne

cfg = (
    jtfne.Configuration()
      .runtime(seed=0, duration_ms=1000.0, dt_ms=0.5)
      .column(name="V1", layers=["L1", "L2/3", "L4", "L5", "L6"], n=1000)
      .geometry(layer_thickness={"L1": 0.1, "L2/3": 0.3, "L4": 0.2, "L5": 0.3, "L6": 0.3})
      .cell_types({"E": 0.8, "PV": 0.1, "SST": 0.07, "VIP": 0.03})
      .connectivity(mode="sparse")
      .set_emitter("izhikevich", "cortical_eig")
      .probes(["spikes", "V_m", "LFP", "CSD"], n_contacts=16)
      .field(domain="laminar_column", conductivity="proxy")
)
model = jtfne.construct(cfg)
```

The sections below follow the operator chain top to bottom. Each says **what it
specifies** and **how it raises biophysical specificity**.

---

## Runtime

`.runtime(...)` / `.set_runtime(...)`: execution substrate: `seed`, `dtype`,
`backend`, `jit`, `vmap`, `duration_ms`, `dt_ms`.

Specificity dial: a stable, explicit runtime is the precondition for everything
else. Enable x64 (`jtfne.enable_x64()`) **before** building arrays, keep `dt_ms`
small enough for the dynamics you specify, and fix `seed` for reproducibility.
The runtime does not change the biology; it determines whether the biology you
specified is computed faithfully.

## Geometry

`.geometry(layer_thickness=, layer_cell_types=)`, `.layer_fractions(...)`,
`.column(name, layers, n)` / `.add_column(...)`, `.areas([...])`,
`.uniform3d(radius_mm=, height_mm=)`. A configuration has one network: `.column()`
calls accumulate into it, and a plain `.network(n=...)` is declared once, before
`.cell_types(...)`. `.network()` reads `name`, `n` and `cell_types`, and `kind` is a
label; layers come from `.column()`, and a `p_connect` must match the realized
connectivity.

Specificity dial: geometry is where laminar structure enters. `.column()` names
the layers and total count; `.geometry(layer_thickness=...)` turns thicknesses
into cumulative depth bands; `.layer_fractions(...)` makes per-layer neuron counts
proportional to thickness (or an explicit fraction). Real depth bands are what
let LFP/CSD and spectrolaminar readouts express depth structure: `.uniform3d()`
placement collapses layer identity and should be used only for non-laminar models.
Under `.uniform3d()` every column is one `uniform_3d` layer: `construct()` refuses
column layers, `.layer_fractions(...)` and per-layer cell-type tables there.

## Cell types

`.cell_types({...})` / `.set_cell_types(...)`, `.area_layer_cell_types(area, {...})`,
`.cell_params(selector, params)`.

Specificity dial: the E:I composition and its laminar gradient. A single global
`.cell_types({"E": 0.8, ...})` is the coarse setting; `.area_layer_cell_types(...)`
expresses the verified canonical-reference gradient (E rises with depth, inhibition
peaks superficially, PV peaks at L2/L3). `.cell_params(...)` overrides
per-selector neuron parameters. The more layer- and type-resolved the
composition, the more laminar structure the readouts can resolve.

!!! tip "Canonical prior"
    `jtfne.build_laminar_column(n=1000, ei_profile="canonical")` applies the
    verified per-layer E:I gradient and laminar placement for you; a good
    starting point you then refine with the methods above.

## Connectivity

`.connectivity(**)` / `.set_connectivity(**)`, `.connections(name=, source=, target=,
probability=, weight=, sign=, mechanism=)`,
`.inter_column_connectivity(source_area=, target_area=, layer_to_layer_map=, ...)`,
`.mechanisms(name=, kind=, params=)`.

Specificity dial: the circuit. `.connections(...)` declares explicit
source→target rules with probability, weight, sign, and synaptic mechanism;
`.inter_column_connectivity(...)` adds laminar-aware inter-area edges
(feedforward L2/3→L4, feedback L6→L1/L5). Prefer sparse construction at scale.
Richer, sign- and mechanism-resolved connectivity can produce emergent
oscillations and the band-localized structure spectrolaminar readouts depend on.

**Mechanism resolution now drives simulated tau when fully declared.**
`construct()` compiles `.connections()` rules through one of two compilers: a
sign-only fallback (receptor inferred from weight sign, tau hardcoded
exc=2 ms/inh=5 ms: the only path that ever ran before this switch) or a
mechanism-aware path that resolves each rule's `mechanism=` against a
declared `.mechanisms(name=, kind=, tau_ms=, sign=)` entry for real
per-edge tau. The mechanism-aware path is selected **only when every**
declared connection rule has a resolvable mechanism reference; a model with
no mechanisms, or a mixed rule set where even one rule omits `mechanism=`,
runs entirely on the unchanged sign-only path. See
`tests/test_mechanism_aware_connection_compiler.py` for the parity and
divergence checks.

**Selectors.** `source` and `target` map `area`, `layer`/`layers` and
`cell_type`/`cell_types` to names; a missing key, or one set to `None`, matches
any value, so `{}` selects every cell. `layer` and `cell_type` take a name or a
list of names, like their plural forms. `ids` lists neuron ids (the row index of
`neuron_table()`) and narrows the other keys. Both rule compilers (and
inter-column `layer_to_layer_map` routing) resolve layer names area-locally
after the other keys (in `connect()` ensembles, per `(model_idx, area)`): a
requested label that exists in an area selects only itself there; an absent
superficial name (`"L2"`, `"L3"`, `"L2/3"`, `"L23"`) falls back to the
superficial labels present there; any other absent name selects nothing.
An `area` or `cell_type` value is matched as a name and
`"all"` is not a wildcard: `{"cell_type": "all"}` selects no cell unless a cell
type has that name. A key the population cannot be selected by, such as a
misspelled one, is refused at `construct` with the rule name and the valid keys,
and so is a key given in both its singular and its plural form. A rule
whose selectors match no pair compiles zero edges and is recorded, with status
`"compiled_no_matching_edges"` and `compiled_n_edges` 0 in
`metadata["circuit"]["connections"]`.

**Composition.** `.connections()` augments the realized graph and
replaces no prior edges. Connectivity composes as an additive multiset union:
baseline within-area edges (from `.connectivity(p_connect=...)`) plus each
compiled rule. Parallel `(pre, post)` pairs are retained when rules overlap;
their synaptic currents sum at the postsynaptic segment reduction. Set
`connectivity(p_connect=0.0)` to suppress the within-area baseline when a rule
alone should define the projection (for example bounded `max_in_degree` with
`E = N \cdot K`). After `construct()`, call `model.connectivity_summary()` (also
exposed under `model.summary()["connectivity"]`) to read baseline vs rule edge
counts, parallel-edge statistics, and per-rule `compiled_n_edges`. A rule
declaring `max_in_degree` without a resolvable `mechanism=` is refused rather
than silently compiled without the cap. See
`tests/test_connectivity_request_realization.py`.

## Emitters

`.set_emitter(family="izhikevich", preset="cortical_eig")` / `.emitter(family=, preset=)`,
`.drive(baseline_drive_by_cell_type={...})`. construct builds one emitter;
declare it before `.probes(...)`, which inserts the default Izhikevich emitter
when none is declared. Layer/area drives, time
schedules, evoked windows, oddball schedules and trial variability are
refused (no consumer; P-015); `noise_policy` takes only its canonical label
`additive_poisson`.
`.cell_type_drives({...})` is refused (it was never consumed; P-014).

Specificity dial: the neuron model and its input. The built-in Izhikevich emitter
is tunable and float32-stable; `.drive(...)` sets the baseline input per cell
type; time-varying input is `stimulus_schedule(...)` passed as `paradigm`, and
noise is `Simulation(poisson_drive=...)`. For real channel biophysics and morphology, bridge a **Jaxley** model
in as the emitter (see [Jaxley Interoperability](../interop/jaxley_interop.md)); a Jaxley
HH network exports real transmembrane ionic current, the physical generator of
the extracellular field.

## Sources

The source tensor is *emergent*; `construct()`/`simulate()` build it from the
emitter output according to the emitter family and field settings (built-in
spike/current proxy, or reconstructed HH ionic current via the Jaxley bridge).

Specificity dial: a voltage/spike proxy source is coarse; a real transmembrane
**current** source (Jaxley HH) is the physically meaningful generator. The
emitter thus sets the source's fidelity. See
`JaxleyBridge.simulate_laminar_field` in the Bridges API (`docs/reference/api/model/bridges.md`: repository-internal reference, excluded from the built site).

## Fields

`.field(domain=, conductivity=, boundary=, gauge=)`. Each key takes only the value
the laminar proxy realizes: `laminar_column`, `proxy`, `mean_zero_neumann` (or
`declared_proxy`), `mean_zero`. `solver="experimental_poisson_1d"` adds a
final-timestep Poisson diagnostic.

Specificity dial: how the source becomes an extracellular field readout. The
laminar proxy (Gaussian projection + finite-difference CSD) is a structural
`linear_solver` readout; its outputs carry the `*_proxy` suffix and remain
uncalibrated unless you supply calibration. Density-preserving projection
preserves laminar depth structure (row-normalization erases it). Finer geometry +
calibration is the path from proxy to physical amplitude.

## Probes

`.probes([...])` / `.set_probes(modes, n_contacts=)` / `.probe(**)`. Contacts sit
at `linspace(0, 1, n_contacts)` with projection width 0.10; other positions,
widths, references and filters raise an error.

Specificity dial: what you measure and at what resolution: `spikes`, `V_m`,
`LFP`, `CSD`, `EEG`, `MEG`, spectrolaminar, with contact geometry (`n_contacts`).
More contacts and modalities expose more of the model's structure; probes read
the model without changing it.

## Objectives

`.objective(firing_rate_target=, spectrolaminar_profile_target=, band_definitions=,
synchrony_metrics=, null_controls=, ablations=, rejection_gates=)`,
`.objective_outputs(name=, dtype=, shape=)`.

Specificity dial: what "correct" means:

- targets: rate, synchrony, spectrolaminar profile;
- **null controls and ablations** that make a result interpretable rather than a fit.

A specified null/ablation turns a metric into evidence.

## Optimizers

`.optimizer(optimizer_family="AGSDR", differentiability_status=, surrogate_status=,
search_space=, budget=, seed=, hard_gates=)`, `.trainables(name=, path=, selector=,
bounds=)`.

Specificity dial: how parameters are searched toward the objective. Declare the
trainable parameters (`.trainables(...)`), the search space and budget, and the
differentiability/surrogate status. Hard spike reset is non-differentiable, so the
surrogate status governs whether gradient-based tuning is admissible.

## Manifests

`jtfne.manifest(cfg, signals=...)`, `.validate()`, `.update_metadata(**)`.

Specificity dial: the receipt. The manifest binds configuration, runtime
report, artifact hashes, and status fields into a strict JSON-safe record.
`.validate()` checks the specification before you run. The manifest is what makes
a result reproducible and auditable, the closing operator of the chain.

---

## NeuronalTensor: a second on-ramp into the same chain

`Configuration` is not the only way onto the `construct()` compiler.
`NeuronalTensor`: a declarative `Areas x Layers x NeuronTypes` data model
(see [`docs/reference/api/model/neuronal_tensor.md`](../../reference/api/model/neuronal_tensor.md)), is a second,
explicit circuit-definition surface that converges on the same `Model` and the
same downstream Emitter→Source→Field→Probe→Objective→Optimizer→Manifest chain:

```python
tensor = jtfne.NeuronalTensor(areas=[...])               # the declarative spec
model  = jtfne.construct(tensor, jtfne.RuntimeConfiguration(...))  # same compiler
```

Pick `Configuration` for the fluent-builder style above; pick `NeuronalTensor`
when you want an explicit, JSON-round-trippable Areas/Layers/NeuronTypes object
(e.g. for HDP homeostatic plasticity: see [HDP](../state/hdp.md) § "Tensor-first").
`RuntimeConfiguration` (the tensor path's runtime object) is distinct from the
`RuntimeConfig` used by `.runtime(...)` above; see HDP guide for the override
pattern that lets a tensor-built `Model` still use `RuntimeConfig`'s
`enable_hdp` field.

## Configured → Realized → Executed → Effective (vocabulary note)

`configured` is the declarative specification (e.g. a connection probability
`p_EI` or `duration_ms` in `Configuration`/`NeuronalTensor`). `realized` is the
concrete `Model` after `construct`: inspectable `EdgeList`,
`positions` (N×3), `neuron_table()`. `executed` is the runtime-realized quantity
after `simulate`: the actual `Signals` time axis (`dt_ms`, `n_steps`,
`duration_ms`), `dtype`, and `H`/`W` sizes, which may differ from realized via
dtype downgrade, dt rounding, or HDP enable. `effective` is reserved for causal
evidence `ΔX` under intervention (ablation/shuffle/lesion comparison);
realization and execution do not imply effectiveness. See
[PseudoGenome (JDNA)](jdna.md) § Configured → Realized → Executed → Effective.

## Why this matters

Reading `Configuration` as a compiler reframes the whole package: the object
grammar (the fluent `cfg` chain) and the TFNE operator grammar
(Emitter→Source→Field→Probe→Objective→Optimizer→Manifest) are two views of the
same system. You specify a model declaratively; jaxfne compiles and computes it.
The fidelity of the result reflects the specification you wrote, which is
why `Configuration` is the primary surface for specifying models.

## See also

- [Objective Grammar](objective_grammar.md): the user-facing run sequence (construct/simulate/probe/tune/validate/export) this builder feeds into.
- [NeuronalTensor API reference](../../reference/api/model/neuronal_tensor.md) · [HDP](../state/hdp.md): the second, tensor-first on-ramp into `construct()`.
- [Tensor-Field Workflows](../readout/tensor_field_workflows.md): the operator chain in depth.
- TFNE Operator Doctrine (`docs/theory/operator_doctrine.md`: repository-internal reference, excluded from the built site): the per-stage rule table for this same operator chain.
- [Jaxley Interoperability](../interop/jaxley_interop.md): real channels/morphology as emitters.
- Bridges API (`docs/reference/api/model/bridges.md`: repository-internal reference, excluded from the built site) · [Fields API](../../reference/api/readout/fields.md) · [Objectives API](../../reference/api/readout/objectives.md)

## Interactive atlas (dark)

Dark-theme Plotly panels from a smoke-scale 200 ms run (dt 0.5 ms, seed 0) of the 1000-neuron head config above (the guide shows 1000 ms): [Circuit schematic](https://hnxj.github.io/jaxfne/figures/config_grammar_1000/schema.html) · [Network 3D](https://hnxj.github.io/jaxfne/figures/config_grammar_1000/network_3d.html) · [Spike raster](https://hnxj.github.io/jaxfne/figures/config_grammar_1000/raster.html) · [LFP proxy](https://hnxj.github.io/jaxfne/figures/config_grammar_1000/lfp.html) · [Oscillatory response](https://hnxj.github.io/jaxfne/figures/config_grammar_1000/oscillatory.html)

Regenerate: `python scripts/generate_doc_page_atlases.py --slug config_grammar_1000`.
