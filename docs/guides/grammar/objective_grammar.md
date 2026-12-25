# Objective Grammar

This guide shows a **complete script**: from circuit definition to
simulated signals, objectives, tuning, and export, using the real top-level
calls in order.

```text
Configuration → construct() → Paradigm → simulate() → probe() → Objective → tune() → validate → export
```

Related views (unchanged):

- [Configuration Grammar](configuration_grammar.md): builder methods on `Configuration`
  (`.runtime()`, `.column()`, `.connectivity()`, …).
- TFNE Operator Doctrine (`docs/theory/operator_doctrine.md`: repository-internal reference, excluded from the built site): internal tensor-operator rules.

Every call below ran against the installed package. None is illustrative pseudocode.

## The chain

### 1. Configuration

```python
cfg = (
    jtfne.Configuration()
    .runtime(seed=0, duration_ms=200.0, dt_ms=0.5)
    .column(name="V1", layers=["L1", "L4", "L6"], n=60)
    .cell_types({"E": 0.8, "PV": 0.2})
    .set_emitter("izhikevich", "cortical_eig")
    .probes(["spikes", "V_m", "LFP", "CSD"], n_contacts=8)
)
```

See [Configuration Grammar](configuration_grammar.md) for the full builder-method
reference.

### 2. construct()

```python
model = jtfne.construct(cfg)
# construct(cfg: Configuration, *, geometry: LaminarSourceGeometry | None = None) -> Model
```

`construct()` is the slow step (tens of seconds at 10k neurons:
`artifacts/runs/perf/scaling/w11_atlas_10k.jsonl`, ~20 s build); build once,
reuse the `Model` across seeds/trials/sweeps.

### 3. Paradigm (optional)

```python
paradigm = jtfne.omission_oddball_paradigm(
    standard_onset_ms=50.0, standard_duration_ms=20.0,
    deviant_drive_amplitude=10.0,
)
```

Other paradigm constructors: `jtfne.paradigm(...)`,
`jtfne.general_sequential_oddball_paradigm(...)` (the backbone for
omission/global/local/DMS/explicit-event-list designs; see the
`jaxfne-paradigm-design` skill). A paradigm is optional; `simulate()` runs a
plain drive-only trial without one.

### 4. simulate()

```python
# simulate() takes one condition; a full multi-condition Paradigm is refused.
signals = jtfne.simulate(
    model, duration_ms=200.0, dt_ms=0.5, seed=1,
    paradigm=paradigm.condition("expected"),
)
# simulate(model: Model, sim: Simulation | None = None, paradigm: Any | None = None, **kwargs) -> Signals
```

`signals` is a `Signals` object; read individual channels with
`signals.get(key)` (keys: `"V_m"`/`"vm"`, `"spikes"`/`"spk"`, `"lfp_contacts"`,
`"csd_contacts"`, `"source"`, ...) or get everything with `signals.summary()`.

### 5. probe()

```python
readout = model.probe(signals, ["spikes", "V_m"])
# Model.probe(self, signals: Signals, modes: Sequence[str] | None = None) -> dict[str, Any]
```

`probe()` lives on `Model`. `Signals` only exposes `.get()`
and `.summary()`.

### 6. Objective

```python
nt = model.neuron_table()
groups = {"E": [i for i, row in enumerate(nt) if row["cell_type"] == "E"]}
objective = jtfne.rate_targets(groups, {"E": 10.0})
# rate_targets(groups: dict, targets_hz: dict[str, float], weights: dict | None = None, *,
#              burn_in_ms: float = 0.0, window_end_ms: float | None = None, epsilon: float = 1e-6) -> Objective
```

`jtfne.rate_targets(...)` always takes both `groups` *and* `targets_hz`.
`targets_hz` is required. By default the initial potential is random and many
Izhikevich neurons start above threshold and spike once at onset, which raises the
rate of a short run. Set `burn_in_ms` to leave the onset out, or build the model with
`runtime(random_v0=False)`. `jtfne.rate_synchrony_targets(...)` adds
a synchrony (`kappa`) term to the same kind of objective.

### 7. tune()

```python
result = model.tune(objective=objective, optimizer=jtfne.agsdr(), steps=2, seed=0)
# Model.tune(self, objective=None, optimizer=None, steps=0, seed=0, scope=None,
#            strict=False, simulation=None, parameter=None, bounds=None,
#            parameters=None, generations=None, population_size=None,
#            objectives=None) -> TuneResult
```

Tuning is a method on `Model` (`model.tune(...)`), rather than a free-standing
`jtfne.optimize(...)` function; there is no top-level `optimize()`.
`jtfne.agsdr(alpha=0.7, exploration=0.05, deselect_factor=2.0)` returns the
canonical AGSDR (Adaptive Genetic Stochastic Delta Rule) optimizer spec, a
state spec, rather than a stateful optimizer object or an `.optimize()` method;
`model.tune()` is the entry point that runs it. (The legacy
`jtfne.AGSDR` class is a COMPATIBILITY adapter retained for old notebooks;
prefer `jtfne.agsdr(...)`.)

### 8. Validate

```python
status = jtfne.validate_configuration(cfg)
# validate_configuration(cfg: Configuration, strict: bool = True) -> dict[str, Any]
# -> {"status": "PASS", "issues": [], "truth_gates": {...}}
```

Other validation entry points: `jtfne.validate_source_field_status(...)` for
field-stage status checks, `jtfne.validation_report(config_valid, issues,
metadata)` for a freeform validation record.

### 9. Export

```python
man = jtfne.manifest(cfg, signals=signals)
# manifest(cfg, signals=None, readout=None, runtime_config=None, paradigm=None,
#          objective=None, evaluation=None, tuning=None, dataset=None) -> dict[str, Any]
jtfne.save_json(man, "run_manifest.json")
```

`jtfne.manifest(...)` returns a plain JSON-safe `dict`; there is no
`Manifest` object with `.save()`/`.validate()` methods. Persist it with
`jtfne.save_json(obj, path)` (`allow_nan=False`), or use
`jtfne.export_tutorial_artifacts(output_dir, manifest=..., metrics=..., validation=...)`
to write a full artifact bundle at once.

## Interactive atlas (dark)

Dark-theme Plotly panels from the pre-tune run of the chain above (200 ms, dt 0.5 ms, seed 1, with the page's paradigm): [Circuit schematic](https://hnxj.github.io/jaxfne/figures/objective_60/schema.html) · [Network 3D](https://hnxj.github.io/jaxfne/figures/objective_60/network_3d.html) · [Spike raster](https://hnxj.github.io/jaxfne/figures/objective_60/raster.html) · [LFP proxy](https://hnxj.github.io/jaxfne/figures/objective_60/lfp.html) · [Oscillatory response](https://hnxj.github.io/jaxfne/figures/objective_60/oscillatory.html)

Regenerate: `python scripts/generate_doc_page_atlases.py --slug objective_60`.

## Why this page exists separately

`Configuration` exposes ~30 builder methods; the operator rules describe
7 tensor stages with domain/codomain rules. Neither answers "what do I
actually type, in order, to run something." This page is that answer.

## See also

- [Configuration Grammar](configuration_grammar.md): the builder-method reference this chain's step 1 draws from.
- TFNE Operator Doctrine (`docs/theory/operator_doctrine.md`: repository-internal reference, excluded from the built site): the tensor rule each stage satisfies internally.
- Tensor Operator Registry (`docs/reference/api/readout/tensor_operators.md`: repository-internal reference, excluded from the built site): per-operator inventory.
- Operator Inventory (generated) (`docs/_generated/operator_inventory.md`: repository-internal reference, excluded from the built site): the full live export surface, regenerated from code.
