# Emitters API

Neuron models and emitter implementations for neural dynamics simulation.

## Izhikevich Model

```python
cfg = jtfne.Configuration().set_emitter("izhikevich", "cortical_eig")
```

The Izhikevich neuron model is a phenomenological spiking model with two state variables (v, u), trading biophysical detail for speed at tutorial scale.

> **Reduced-class wording.** Labels `E`, `PV`, `SST`, `VIP` (and aliases `Inl`, `Ing`)
> denote **reduced emitter classes** — `E-like`, `PV-like`, `SST-like`, `VIP-like` —
> i.e. phenomenological Izhikevich presets with distinct `(a,b,c,d,drive,sign)`
> kinetics. The reduced scaffold does **not** warrant literal transcriptomic/
> morphological identity (no claim of biological PV/SST/VIP cells). Use `-like`
> when describing dynamics; the stored config keys remain bare (`"PV"` etc.).

`Configuration.set_emitter(family="izhikevich", preset="cortical_eig")` is a thin chainable
wrapper over `Configuration.emitter(**kwargs)`; it records `family`/`preset` as metadata on
the config (`jaxfne/_config.py:860`). Across `Configuration` and `NeuronalTensor` (`RuntimeConfiguration`),
seven emitter families are supported:

| Family | Entry route | Membrane / rate equation & units |
|---|---|---|
| `"izhikevich"` | `Configuration` / `NeuronalTensor` | `dv/dt = 0.04*v^2 + 5*v + 140 - u + I` (default `E`/`PV`/`SST`), or class-1 `0.04*v^2 + 4.1*v + 108 - u + I` (`VIP`/`I`, rheobase `2.25`); `du/dt = a*(b*v - u)`; uncalibrated internal units (`v >= 30 -> c, u += d`); `drive_bias` in `mV/ms` |
| `"homeostatic_ei"` | `Configuration` | Izhikevich scaffold with homeostatic activity-trace scaling (`_construct_core.py`) |
| `"adex"` | `Configuration(emitter="adex")` / `NeuronalTensor(emitter="adex")` | `C_pF * dV/dt = gL*(EL - V) + gL*Delta*exp((V - VT)/Delta) - w + I_pA` (`V` in `mV`, `w`/`I_pA` in `pA`, `C_pF` in `pF`; `pA/pF = mV/ms`); HDP `drive_bias` enters as `I_bias_pA = C_pF * b` |
| `"adex2comp"` | `Configuration().emitter(family="adex2comp", adex_decay=...)` / `NeuronalTensor(emitter="adex2comp")` | Two-compartment somatic–dendritic AdEx (`Cs_pF`, `Cd_pF`, `gLs_nS`, `gLd_nS`, `gc_nS` explicit); cancellation-free 2x2 semi-implicit voltage and `I_ax_solved` solve (`pA`, `pF*mV = fC`); exposes `Signals.V_d`, `I_ax_solved`, `I_ax_active`, `I_reset` (`Signals.sources = None` default unless `Simulation.axial_source_mode` is set); HDP `drive_bias` enters soma as `I_bias_s_pA = Cs_pF * b` |
| `"lif"` | `NeuronalTensor(emitter="lif")` | Exponential-decay LIF (`V*exp(-dt/tau_m)`), PCL refractory rule (each arrival, whatever its weight, also subtracts `eta_rp*exp(-(t - t_last)/tau_rp) + A` from a cell that has spiked, so many weak synapses can act as net inhibition), synaptic current filter `tau_syn_ms`, ZOH HDP `drive_bias` injection `-tau_m * expm1(-dt/tau_m) * b` (`mV/ms` -> `mV`) |
| `"hh"` | `Configuration(emitter="hh")` / `NeuronalTensor(emitter="hh")` | Hodgkin-Huxley split step: exact exponential-Euler gates `(m, h, n)` + backward-Euler voltage `(v + dt*c_tot/Cm) / (1 + dt*g_tot/Cm)` (`mV`, `mS/cm^2`, `uF/cm^2`, `EL = -54.3 mV`) |
| `"jansen_rit"` | `Configuration().emitter(family="jansen_rit", jansen_rit_params=..., jansen_rit_drive=...)` | Jansen-Rit neural-mass column (`n` independent columns of three populations): per-synapse second-order PSPs `y'' = G S(.) - 2 c y' - c^2 y` with `(G, c) = (A a, a)` or `(B b, b)`, `S(v) = 2 e0 / (1 + exp(r (v0 - v)))`, input `p(t)` (pulses/s, uniform draws held `hold_ms`, seeded by `Simulation.seed`), `C1..C4 = C, 0.8 C, 0.25 C, 0.25 C`; fixed-step RK4 with `dt` in seconds (`A`, `B`, `v0` in `mV`, `a`, `b` in `1/s`, `r` in `1/mV`). `V_m` is the EEG-like proxy `y1 - y2` (`mV`); `spikes` is an all-False placeholder and spike metrics report `no_spikes` |
| `"rate"` | `NeuronalTensor(emitter="rate")` | Wilson-Cowan / Mejias / Lee rate unit `tau_ms * dr/dt = -r + phi(I_rec + I_ext) + noise`, unit-baseline `phi(0)=1` (`threshold_linear`, `sigmoid`, `x_over_one_minus_exp`) or zero-intercept `phi(0)=0` (`relu`) |

`preset` is a free-form string tag on `"izhikevich"`; per-neuron behavior differences come from **reduced-class label** (`E/PV/SST/VIP/Inl/Ing`-like), rather than from `preset`. Treat `preset="cortical_eig"` as the conventional default tag, rather than a switch between named dynamical regimes.

### State Variables

- `v` (internal units, uncalibrated relative to mV): Membrane-potential-like state variable. Reset value
  `c` defaults to `-65.0`; spike threshold is a fixed `30.0` (see Dynamics below).
- `u` (internal units): Recovery variable (adaptation/refractory effects).

### Dynamics

```
dv/dt = 0.04*v^2 + 5*v + 140 - u + I
du/dt = a*(b*v - u)
```

If `v >= 30.0`, a spike occurs and the states reset:
```
v <- c
u <- u + d
```

This runs inside the `jax.lax.scan` step functions of:

- `simulate_eig_izhikevich`, `simulate_edge_recurrent_izhikevich`,
  `simulate_edge_recurrent_izhikevich_homeostatic`,
  `simulate_edge_recurrent_izhikevich_hdp`, and `simulate_receptor_exponential_izhikevich`
  (`jaxfne/emitters.py`); each simulate function inlines the same dynamics with its own
  synaptic/plasticity wrapper, rather than sharing one standalone "Izhikevich integrator" function.

`I` (`current_native` in source) is an **uncalibrated internal drive**, distinct from a physical current in
amperes — every kernel in this module sets `source_calibration_status` to a value such as
`"uncalibrated_izhikevich_native_current"`.

### Canonical source representation

Canonical `Q^(r)` map (see [Source/Field Equations](../../../theory/source_field_equations.md) and [Source Schema](../readout/source_schema.md)):

```text
Q^(r) = source_scale * (current_native + DEFAULT_SPIKE_IMPULSE_GAIN * spikes)
current_native = drive + recurrent_synaptic + noise
```

| Field | Source |
|---|---|
| `source_scale` | per-neuron scale |
| `DEFAULT_SPIKE_IMPULSE_GAIN` | `jaxfne.presets` (shared across kernels) |

### Parameters

Canonical per-cell-type parameter defaults live in
`IZHIKEVICH_CELL_TYPE_DEFAULTS` (`jaxfne/emitters.py`), keyed by reduced-class label
(`E`, `PV`, `Inl`, `SST`, `Ing`, `VIP` — read as `E-like`, `PV-like`, etc.; no literal
identity claim — see wording note above):

| Label (reduced class) | `a` | `b` | `c` (mV-like) | `d` | `drive` | `sign` | Read as |
|-------|-----|-----|-----|-----|---------|--------|---------|
| `E`   | 0.02 | 0.20  | -65.0 | 8.0 | 5.0 | +1.0 | E-like regular-spiking |
| `PV`  | 0.10 | 0.20  | -65.0 | 2.0 | 3.0 | -1.0 | PV-like fast-spiking |
| `Inl` | 0.10 | 0.20  | -65.0 | 2.0 | 3.0 | -1.0 | PV-like (Inl alias) |
| `SST` | 0.05 | 0.25  | -65.0 | 2.0 | 3.5 | -1.0 | SST-like low-threshold |
| `Ing` | 0.05 | 0.25  | -65.0 | 2.0 | 3.5 | -1.0 | SST-like (Ing alias) |
| `VIP` | 0.02 | -0.10 | -55.0 | 6.0 | 3.0 | -1.0 | VIP-like inhibitory/disinhibitory |
| `I`   | 0.02 | -0.10 | -55.0 | 6.0 | 3.0 | -1.0 | generic inhibitory (VIP alias) |

An unrecognized cell-type label raises `ValueError`. These values feed the `a`/`b`/`c`/`d`/`drive`/`sign` fields of
`IzhikevichParams` — see the dataclass table below. There is
no `I_injected` field; the closest analogue is the per-cell `drive` value plus, at simulate time, an
optional `drive_schedule` argument.

**v equation.** The membrane equation is `v' = 0.04 v^2 + v_lin v + v_const - u + I`. `E`, `PV`,
`Inl`, `SST` and `Ing` use the standard `v_lin = 5`, `v_const = 140` (Izhikevich 2003). `VIP` and
`I` carry Izhikevich 2004's class-1 excitable `a`/`b`/`c`/`d` (`figure1.m`, panel G) and that
panel's `v_lin = 4.1`, `v_const = 108`. `IzhikevichParams.v_lin` and `v_const` hold the per-cell
values; both are `None` when every cell is standard.

**Default drives and rheobase.** Under constant input `I` the model has a stable rest while
`(v_lin - b)^2 > 0.16 (v_const + I)`, so the rheobase is `(v_lin - b)^2 / 0.16 - v_const`:

| Label | rheobase | default `drive` | uncoupled cell at the default |
|-------|----------|-----------------|-------------------------------|
| `E` | 4.0 | 5.0 | fires |
| `PV`, `Inl` | 4.0 | 3.0 | silent |
| `SST`, `Ing` | 1.02 | 3.5 | fires |
| `VIP`, `I` | 2.25 | 3.0 | fires |

A network built on the defaults is driven by `E`, `SST` and `VIP` until recurrent or external
input lifts `PV` above rheobase; for a model meant to match
physiological rates, set the drive per cell type (`.drive(baseline_drive_by_cell_type=...)`, or
`.cell_params(selector, {"drive": ...})`) and check each type's rate.

> **Reduced-emitter caveat — labels are not warranted literal cell-type identities.** The Izhikevich kernel is a reduced point-neuron scaffold. Labels `E`/`PV`/`SST`/`VIP` (`Inl`/`Ing` aliases) are **functional scaffold identities** that index distinct dynamical rows in `IZHIKEVICH_CELL_TYPE_DEFAULTS` (heterogeneous `a`/`b`/`c`/`d`/`drive`/`sign`; `source_calibration_status="uncalibrated_izhikevich_native_current"`, `value_tag="relative"`). A label match does **not** warrant transcriptomic, morphological, or biophysical identity with the named biological class. Do not present results as if `PV` in the model is proven to be biological PV interneurons; report as "PV-like reduced scaffold" unless an independent calibration/validation study supplies that warrant. See [Scope & status — Biological calibration](../../project/scope_and_status.md#biological-calibration-status-canonical-v1-column) and [Calibration — Biological status](../../../guides/state/calibration.md#biological-calibration-status) (`quantitative_cell_fraction = false`, `quantitative_connectivity = false`, `qualitative_laminar_scaffold = true`). HH-level identity requires the separate `JaxleyBridge` path and its own calibration.

### Building Parameters

```python
# From explicit cell-type fractions (random assignment order):
params = jtfne.emitters.izhikevich_eig_params(
    n=128,
    cell_type_fractions={"E": 0.8, "PV": 0.1, "SST": 0.07, "VIP": 0.03},
    dtype="float32",
)

# From an explicit, ordered list of per-neuron labels (deterministic):
params = jtfne.emitters.izhikevich_params_from_labels(
    labels=("E", "E", "PV", "SST"),
    layer_labels=("L4", "L4", "L4", "L2/3"),   # optional, must match len(labels)
    dtype="float32",
    drive_overrides={"E": 6.0},                # optional per-type drive override
    source_scale=1.0,
)
```

`izhikevich_eig_params(n, cell_type_fractions, *, dtype="float32")` (`jaxfne/emitters.py:212`)
walks `cell_type_fractions` in dict order, rounding counts; unknown-label edge cases
fall into the last fraction bucket. `izhikevich_params_from_labels`
(`jaxfne/emitters.py:262`) instead takes an explicit, ordered `labels` sequence and raises
`ValueError` when the `labels` tuple is empty, when `layer_labels` length differs, or when
a label falls outside `IZHIKEVICH_CELL_TYPE_DEFAULTS`.

---

## IzhikevichParams

```python
jaxfne.IzhikevichParams
```

Frozen dataclass for a reduced Izhikevich population
(`jaxfne/emitters.py:84`), registered as a JAX pytree.

### Fields

| Field | Type | Description |
|-------|------|-------------|
| `a` | `jax.Array` | Per-neuron recovery timescale |
| `b` | `jax.Array` | Per-neuron coupling strength |
| `c` | `jax.Array` | Per-neuron reset voltage (internal units) |
| `d` | `jax.Array` | Per-neuron recovery reset increment |
| `drive` | `jax.Array` | Per-neuron baseline internal drive current |
| `sign` | `jax.Array` | Per-neuron +1.0 (excitatory) / -1.0 (inhibitory) sign |
| `W` | `jax.Array` | Dense recurrent weight matrix, shape `(n, n)` |
| `v0` | `jax.Array` | Initial membrane state, shape `(n,)` |
| `u0` | `jax.Array` | Initial recovery state, shape `(n,)` |
| `source_scale` | `jax.Array` | Scalar (or per-neuron) scale applied to the source proxy |
| `labels` | `tuple[str, ...]` | Per-neuron cell-type labels |
| `layer_labels` | `tuple[str, ...] \| None` | Optional per-neuron layer labels (default `None`) |
| `source_calibration_status` | `str` | Default `"uncalibrated_izhikevich_native_current"` |
| `v_lin` | `jax.Array \| None` | Per-neuron linear coefficient of the v equation; `None` (default) is 5 for every cell |
| `v_const` | `jax.Array \| None` | Per-neuron constant of the v equation; `None` (default) is 140 for every cell |

### Properties

#### `n_neurons -> int`

Number of neurons, i.e. `v0.shape[0]`.

**Example:**
```python
params = jtfne.emitters.izhikevich_eig_params(128, {"E": 0.8, "PV": 0.2})
print(params.n_neurons)  # 128
```

Build `IzhikevichParams` with
`izhikevich_eig_params(...)` and `izhikevich_params_from_labels(...)`
documented above.

---

## ReceptorSpec

```python
jaxfne.ReceptorSpec
```

Frozen dataclass metadata declaration for a synaptic receptor (`jaxfne/emitters.py:44`).
Metadata only — distinct from a biological kernel; `emitters.py` leaves the conductance
and reversal-potential equations undefined for these fields.

### Fields

| Field | Type | Description |
|-------|------|-------------|
| `name` | `str` | Receptor name, e.g. `"AMPA"` |
| `receptor_index` | `int` | Integer channel index used by `edges.receptor_index` |
| `sign` | `int` | `+1` excitatory / `-1` inhibitory |
| `tau_ms` | `float` | Time constant (ms) |
| `reversal_mV` | `float \| None` | Reversal potential, metadata only (not used in dynamics) |
| `source_calibration_status` | `str` | Default `"metadata_only_uncalibrated"` |
| `claim_level` | `str` | Default `"computational_scaffold"` |

### Standard Receptors

Access via `jaxfne.standard_receptor_specs()` (`jaxfne/emitters.py:205`), which returns a
`dict[str, ReceptorSpec]`:

| Name | `receptor_index` | `sign` | `tau_ms` | `reversal_mV` |
|------|-------------------|--------|----------|---------------|
| `AMPA` | 0 | +1 | 2.0 | 0.0 |
| `GABA_A` | 1 | -1 | 5.0 | -80.0 |
| `NMDA` | 2 | +1 | 100.0 | 0.0 |
| `GABA_B` | 3 | -1 | 150.0 | -95.0 |

**Example:**
```python
receptors = jtfne.standard_receptor_specs()
print(receptors["AMPA"].tau_ms)  # 2.0
```

Note: the recurrent kernels' binary excitatory/inhibitory split (see `EdgeList` below)
uses `receptor_index` values `0` and `1` only; `NMDA`/`GABA_B` are declared
here but run as combined excitatory/inhibitory channels rather than separate synaptic populations.

#### AMPA / GABA implementation table

Kernel operations and declared metadata specifications. Δscience=0.

| Mechanism | Sign | Kernel | Conductance | Reversal | Kinetics |
|-----------|------|--------|-------------|----------|----------|
| `AMPA` | +1 (excitatory) | single-exponential low-pass: `s_next = s*exp(-dt/tau) + spike_pre` (`synaptic_current_tensor`); one scalar state per edge | **current-based**: `weight * syn_state` summed via `segment_sum` to postsynaptic `syn`; dynamics use current-based summation | `0.0` mV, specification value (`ReceptorSpec.reversal_mV`, `source_calibration_status="metadata_only_uncalibrated"`) | `tau_ms = 2.0` ms |
| `GABA_A` | -1 (inhibitory) | same single-pole kernel, `tau=5 ms` (`EdgeList.tau_ms` per edge from `receptor_index`) | **current-based**: `weight * syn_state`; inhibitory sign via negative `weight` (`sign=-1`, `receptor_index=1`) | `-80.0` mV, specification value | `tau_ms = 5.0` ms |
| `NMDA` | +1 (excitatory) | same kernel family when instantiated via `synaptic_tau_from_mechanism` / `synaptic_current_tensor` | current-based when used | `0.0` mV, specification value | `tau_ms = 100.0` ms (declared; not in default `EdgeList` excitatory split, available via `synaptic_current_tensor`) |
| `GABA_B` | -1 (inhibitory) | same kernel family | current-based when used | `-95.0` mV, specification value | `tau_ms = 150.0` ms (declared; not in default `EdgeList`, available via `synaptic_current_tensor`) |

Notes:
- **Kernel** is the declared computation; single-pole decay (matches `simulate_edge_recurrent_izhikevich` / `simulate_receptor_exponential_izhikevich`).
- **Conductance** column: the shipped dynamics are current-based; `g_mech`/`reversal_potentials_mV` in `StaticParams` and `ReceptorSpec.reversal_mV` are provenance metadata surfacing in `cfg.metadata["circuit"]["mechanisms"]`.
- **Reversal** values are the standard specs (`standard_receptor_specs()`); they are declarative specifications.
- The default `EdgeList` construction from dense weights assigns `tau=2.0` for `weight >= 0` and `tau=5.0` for `weight < 0`; mechanism-specific dynamics need the mechanism-aware `edges.tau_ms` wiring (see `synaptic_tau_from_mechanism` inertness note — additive; compilation into `core._compile_connection_rules` is pending).

---

## SynapseSpec

```python
jaxfne.SynapseSpec
```

Frozen dataclass metadata declaration for a synapse (`jaxfne/emitters.py:57`). Small `SynapseSpec` wrapper bundling a tuple of `ReceptorSpec` objects
plus calibration-status metadata, with `source_idx`/`target_idx`/`weight`/`delay` fields left out —
distinct from a per-connection edge record (`EdgeList` below).

### Fields

| Field | Type | Description |
|-------|------|-------------|
| `receptors` | `tuple[ReceptorSpec, ...]` | Receptor specs composing this synapse |
| `source_calibration_status` | `str` | Default `"metadata_only_uncalibrated"` |
| `physical_amplitude_calibrated` | `bool` | Default `False` |

---

## EIGNetwork

```python
jaxfne.EIGNetwork
```

Frozen dataclass for an E/PV-like/SST-like/VIP-like reduced network
(`jaxfne/emitters.py:172`); labels are reduced emitter classes (read as `-like`; no literal identity).

### Fields

| Field | Type | Description |
|-------|------|-------------|
| `params` | `IzhikevichParams` | The population's Izhikevich parameters |
| `positions` | `jax.Array` | Per-neuron `(x, y, depth)` positions, shape `(n, 3)` |
| `metadata` | `dict` | Free-form metadata (e.g. `emitter_family`, `source_calibration_status`, `position_units`) |

### Properties

#### `n_neurons -> int`

Delegates to `self.params.n_neurons`.

`EIGNetwork` has no `EIGNetwork(n_exc=..., n_inh=...)` constructor and no `to_dense()` method — build via
`make_eig_network(...)` (below).

---

## EdgeList

```python
jaxfne.EdgeList
```

Frozen dataclass registered as a JAX pytree class (`@jax.tree_util.register_pytree_node_class`) —
sparse recurrent connectivity (`jaxfne/emitters.py:459`). Weights stay internal/unphysical
until a future calibration bridge.

### Fields

| Field | Type | Description |
|-------|------|-------------|
| `pre` | `jax.Array` | Presynaptic neuron index per edge, shape `(n_edges,)` |
| `post` | `jax.Array` | Postsynaptic neuron index per edge, shape `(n_edges,)` |
| `weight` | `jax.Array` | Signed internal weight per edge |
| `receptor_index` | `jax.Array` | Position of the edge's mechanism in the declared receptor table. HDP takes excitation and inhibition from the sign of `weight`; the index decides only for a weight of zero (`0`=excitatory) |
| `tau_ms` | `jax.Array` | Per-edge synaptic decay time constant (ms) |
| `source_calibration_status` | `str` | Default `"uncalibrated_izhikevich_native_current"` |

### Properties and Methods

#### `n_edges -> int`

Number of edges, i.e. `pre.shape[0]`.

#### `tree_flatten()` / `tree_unflatten(aux, children)`

JAX pytree protocol methods (children = the six arrays `pre`, `post`, `weight`, `receptor_index`, `tau_ms`, `delay_steps`; aux = `source_calibration_status`).

#### `to_dict() -> dict`

Returns a JSON-safe summary: `backend`, `n_edges`, a `receptors` label map
(`{"0": "excitatory_native", "1": "inhibitory_native"}`), `source_calibration_status`, and
`physical_amplitude_calibrated=False`.

`EdgeList` has no `from_dense(...)` classmethod. Use the module-level
function `make_edge_list_from_dense(weights, *, threshold=1e-12, dtype="float32")`
(`jaxfne/emitters.py:503`):

```python
W = jnp.ones((100, 100))
edges = jtfne.make_edge_list_from_dense(W, threshold=1e-12, dtype="float32")
```

`weights` uses rows as postsynaptic targets and columns as presynaptic sources (matching
`weights @ spikes` in the baseline dense backend). Entries with `abs(weight) <= threshold` are
dropped. `tau_ms` per edge is `2.0` (excitatory, `weight >= 0`) or `5.0` (inhibitory,
`weight < 0`), matching the excitatory/inhibitory tau split used elsewhere in this module.

---

## Emitter Functions

### `make_eig_network(n=128, cell_type_fractions=None, *, dtype="float32") -> EIGNetwork`

Build a minimal EIG network with laminar depth positions (`jaxfne/emitters.py:323`).

**Parameters:**
- `n` (int, default 128): Number of neurons; depth positions are spread evenly over `[0, 1]`
  (x/y are fixed at 0).
- `cell_type_fractions` (`Mapping[str, float]`, optional): E/PV-like/SST-like/VIP-like reduced-class fractions. Default:
  `{"E": 0.8, "PV": 0.1, "SST": 0.07, "VIP": 0.03}` (keys bare; read as `-like`).
- `dtype` (str, `keyword-only`, default `"float32"`): Array dtype policy.

**Returns:** `EIGNetwork`, with `metadata` containing `emitter_family="izhikevich"`,
`source_calibration_status`, and `position_units="relative_laminar_depth_proxy"`.

**Example:**
```python
network = jtfne.make_eig_network(n=128, cell_type_fractions={"E": 0.8, "PV": 0.1, "SST": 0.07, "VIP": 0.03})
```

---

### `simulate_eig_izhikevich(params, n_steps, dt_ms, key, *, dtype="float32", drive_schedule=None, silence_mask=None, noise_scale=None) -> (voltages, spikes, sources)`

Simulate a reduced EIG Izhikevich scaffold with `jax.lax.scan`, using dense (`params.W`)
recurrent coupling (`jaxfne/emitters.py:358`).

**Parameters:**
- `params` (`IzhikevichParams`): Population parameters, including `W`.
- `n_steps` (int): Number of simulation timesteps.
- `dt_ms` (float): Timestep in milliseconds.
- `key` (`jax.Array`): PRNG key.
- `dtype` (str, `keyword-only`, default `"float32"`).
- `drive_schedule` (`jax.Array | None`, `keyword-only`): Optional `(n_steps, n_neurons)` internal
  current added to `params.drive` at every step.
- `silence_mask` (`jax.Array | None`, `keyword-only`): Optional `(n_neurons,)` mask; neurons with
  mask `<= 0.5` are clamped at `c`.
- `noise_scale` (`jax.Array | float | None`, `keyword-only`): Stochastic-current coefficient;
  `None` keeps the historical `0.5` scalar.

**Returns:** `(voltages, spikes, sources)`, each shape `(n_steps, n_neurons)`.

**Example:**
```python
key = jax.random.PRNGKey(7)
voltages, spikes, sources = jtfne.simulate_eig_izhikevich(params, n_steps=1000, dt_ms=0.1, key=key)
```

A backwards-compatible alias `simulate_izhikevich_eig` (from v0.0.3) is the same function.

---

### `make_edge_list_from_dense(weights, *, threshold=1e-12, dtype="float32") -> EdgeList`

Convert a dense recurrent weight matrix into a sparse `EdgeList`. See the `EdgeList` section
above for exact semantics.

---

### `simulate_edge_recurrent_izhikevich(params, edges, n_steps, dt_ms, key, *, dtype="float32", drive_schedule=None, silence_mask=None, noise_scale=None, init_state=None, step_indices=None, record_edge_current=False, record_current_trace=False, record_u_trace=False) -> (voltages, spikes, sources, final_state)`

Simulate reduced Izhikevich emitters with **sparse** recurrent synapses, with `jax.lax.scan`
over time and `jax.ops.segment_sum` over edges (`jaxfne/emitters.py:532`). JIT/vmap compatible.

**Parameters:** same as `simulate_eig_izhikevich`, plus `edges` (`EdgeList`) in place of dense
`params.W` coupling.

**Returns:** `(voltages, spikes, sources, final_state)` where `final_state` is a dict with keys
`v`, `u`, `prev_spikes`, `syn_state` — resumes a simulation.

**`edge_delivery="event"`** (default `"all_edges"`): visits only the out-edges of the cells that
spiked and keeps one synaptic state per target neuron and distinct time constant
(`final_state["event_syn_state"]`, shape `(n_neurons, n_time_constants)`) in place of `syn_state`.
It takes concrete edges and emitter parameters, refuses `init_state`, `step_indices`,
`record_edge_current` and more than 16 time constants, and parts from the default by floating-point
rounding (see [`RuntimeConfig`](../core/runtime.md)).

---

### `simulate_edge_recurrent_izhikevich_homeostatic(...) -> (voltages, spikes, sources, diagnostics_dict)`

As `simulate_edge_recurrent_izhikevich`, plus a per-neuron homeostatic excitability bias
`g_i = clip(k_gain * (r_star - r_i), g_min, g_max)` driven by a slow activity trace `r_i`, and
optional homeostatic synaptic plasticity (`eta != 0`) (`jaxfne/emitters.py:650`). Key extra
`keyword-only` parameters: `r_star=0.05`, `tau_r_ms=300.0`, `alpha=1.0`, `k_gain=1.0`,
`g_min=-12.0`, `g_max=8.0`, `r_max=1.0`, `eta=0.0` (disables plasticity when `0.0`),
`tau_x_ms=100.0`, `w_min=-10.0`, `w_max=10.0`, plus hard numerical-stability bounds
(`v_floor`, `v_ceiling`, `u_abs_max`, `syn_abs_max`) and `init_state` for pause/resume.
`k_gain` provides one-sided damping.
`diagnostics_dict` includes `g_bias` and `r_trace`, each shape `(n_steps, n_neurons)`, plus
(when `eta != 0`) `w_trace` shape `(n_steps, n_edges)`.

---

### `simulate_edge_recurrent_izhikevich_rbd(...) -> (voltages, spikes, sources, final_state)`

Protocol H1 — **Relative Biophysical Dynamics** with **fixed weights** (\(\dot W=0\),
\(d_H=1\)). Composes the edge-recurrent Izhikevich kernel (including Protocol D
``delay_steps`` when nonzero) with scalar per-neuron RBS coordinates ``H_i``.

**H1c-C (postsynaptic recurrent gain):**

\[
I_i^{\mathrm{drive}} = I_i^{\mathrm{ext}} + G_H(H_i;\beta_H)\,I_i^{\mathrm{rec}} + \text{noise},
\quad G_H = 1 + \beta_H(H-1).
\]

External drive is untouched. ``F_H`` uses **pre-gain** ``I_i^rec`` for
``kappa_H * I_i^rel``. ``beta_h=0`` and ``H=1`` recover H1a / legacy activity.
``G_H`` must stay positive; values at or below zero end the step.

**H2 continuation:** pass ``init_state`` with ``v``, ``u``, ``prev_spikes``,
``syn_state``, ``H_final``/``H``, ``delay_state`` (when delays active), and
``continuation_step_offset``. Returns the same fields plus ``H_trace``.

``rbd_family`` selects:

| ID | Dynamics |
|----|----------|
| ``"f0"`` | RBS disabled: ``H_i ≡ 1`` |
| ``"f1"`` | ``tau_H * dH_i/dt = (1 - H_i) + kappa_H * I_i^rel`` |
| ``"f2"`` | ``tau_H * dH_i/dt = (H_i^{-1} - 1) + kappa_H * I_i^rel`` (requires ``H>0``) |

``I_i^rel`` is total recurrent synaptic input at neuron ``i`` divided by ``i_ref``.
F2 trajectories with ``H<=0`` propagate non-finite ``H``; values are unclipped.
``final_state`` includes ``H_trace``, ``H_final``, and ``w_fixed`` (the constant edge
weights). Zero-delay continuation only; nonzero-delay continuation awaits Protocol H2.

Authority: [protocol_h_rbd_memory.md](../../../theory/memory/protocol_h_rbd_memory.md).

---

### `simulate_edge_recurrent_izhikevich_hdp(...) -> (voltages, spikes, sources, diagnostics_dict)`

As `simulate_edge_recurrent_izhikevich`, plus **Hidden-state Dependent Plasticity (HDP)**:
per-neuron Relative Biophysical State (RBS) coordinates `H_i` (default scalar
1.0, clamped to `[H_min, H_max]`) that both synaptic
drive and the neuron's own spiking feed back into, and that drives a weight-update rule selected
by `hdp_rule` (`"signed_linear"` default, or `"signed_quadratic"`, `"hebbian_product"`)
(`jaxfne/emitters.py:1039`). For an edge `i -> j`, define
`Delta_H = H_post - H_pre` and `w = q*m`; the difference-family magnitude term is
`q*K_HDP*phi(Delta_H)*m`, with `phi(x)=x` for `"signed_linear"` and
`phi(x)=x*abs(x)` for `"signed_quadratic"`. `"hebbian_product"` is separate product
modulation using `H_pre*H_post`, a product rule. The independent
`K_w_ctrl*(m0-m)` term restores magnitude toward the declared baseline. All
H income/spending gains (`alpha`, `beta`, `gamma`, `delta`, `C_spike`) default to
`0.0`, and `K_HDP` defaults to `1.0` but multiplies a zero weight-update
term when those gains are `0.0` — so the defaults are an H-state/weight-term null,
not a general full-system equivalence claim. Per-neuron `tau_i =
tau_0_ms * size_i**3`, with per-cell-type `size_i` from `DEFAULT_HDP_SIZE_SCALE_BY_CELL_TYPE`
(`jaxfne/emitters.py:978`: `E=5.0`, `PV=1.0`, `Inl=1.0`, `SST=1.5`, `Ing=1.5`, `VIP=1.5`), unless
overridden via `size_scale_by_cell_type` or `size_scale_override`. `diagnostics_dict` includes —
the current scalar HDP realization is the `d_H=1` case. `H_trace` has shape
`(n_steps, n_neurons)` for `h_state_dim=1` and
`(n_steps, n_neurons, h_state_dim)` for vector H. The diagnostics also include
`w_trace`, `H_final`, and `w_final`, plus optional
per-term `dH_*_trace` diagnostics when `record_dH_components=True` and `edge_current_trace` when
`record_edge_current=True`. `record_weight_trace` (default `True`) controls whether `w_trace`
(shape `(n_steps, n_edges)`, the dominant memory cost at scale — e.g. 10,000 steps x 2,000,000
edges x 4 bytes = 80GB) is stacked at all; set `False` to get `w_trace=None` while `w_final` and
HDP's actual dynamics stay unaffected. For `h_state_dim>1`, componentwise H
dynamics are the default; `h_state_readout` supplies the current scalar
adaptation projection and `h_state_coupling` supplies an optional square
component-coupling matrix. See the docstring in `jaxfne/emitters.py:1042` for the full parameter
reference.

---

### `simulate_receptor_exponential_izhikevich(params, edges, n_steps, dt_ms, key, *, dtype="float32", drive_schedule=None, silence_mask=None) -> (voltages, spikes, sources, final_state)`

v0.0.11 receptor-indexed exponential recurrent kernel (`jaxfne/emitters.py:1538`). One
scalar synaptic state per edge; per-edge decay comes from `edges.receptor_index` via
`standard_receptor_tau_table()`. Two receptor channels on the same anatomical connection are
two separate edges with identical `pre`/`post` but different `receptor_index` —
the kernel does not expand state to `(n_edges, n_receptors)`. Reversal potentials remain
metadata-only; no `g * (V - E_rev)` conductance equation is computed. `final_state` additionally
includes `tau_per_edge`.

---

### `simulate_dynamic_ei_coupling(params, n_steps, dt_ms, key, *, g_ei=5.0, g_ie=3.0, tau_syn_e_ms=5.0, tau_syn_i_ms=10.0, dtype="float32") -> (voltages, spikes, syn_currents, sources)`

Simulates a fixed **two-neuron** E/I pair (`params` must have `n_neurons=2`, neuron 0 = E,
neuron 1 = I) with dynamic exponential synaptic coupling (`jaxfne/emitters.py:1665`). Not a
general-`n` kernel — for small illustrative demos.

---

### `simulate_multi_area_izhikevich(neurons_df, positions_m, W, source_tensor=None, control_params=None, cfg=None, n_steps=None, dt_ms=0.1, seed=0, dtype="float32") -> (spikes, voltages)`

Multi-area Izhikevich simulation from a neuron metadata mapping (`neurons_df` with
`area`/`layer`/`cell_type` keys), a dense connectivity matrix `W` (rescaled by `0.1` for gain
compatibility), and an optional `source_tensor` used as `drive_schedule`
(`jaxfne/emitters.py:1780`). `control_params` takes `drive_scale` (default 1.0) and `noise_scale`
(undeclared: the kernel's 0.5). Note the return order is `(spikes, voltages)`, the reverse of the
other `simulate_*` functions' `(voltages, spikes, ...)` order.

---

### `standard_receptor_specs() -> dict[str, ReceptorSpec]`

Get standard synaptic receptor specifications (`jaxfne/emitters.py:66`).

**Returns:** Dictionary of receptor type -> `ReceptorSpec`.

**Available types:** `AMPA`, `GABA_A`, `NMDA`, `GABA_B`.

**Example:**
```python
receptors = jtfne.standard_receptor_specs()
print(receptors["AMPA"])
```

---

### `standard_receptor_tau_table(dtype="float32") -> jax.Array`

Returns the `receptor_index -> tau_ms` lookup table, built from `standard_receptor_specs()` so
kernels and declarative metadata stay synchronized (`jaxfne/emitters.py:1422`).

---

### `synaptic_tau_from_mechanism(mechanism, *, dtype="float32") -> tau_ms`

Map declared receptor-mechanism names to per-edge tau (Synaptic Tensor, tau stage).

**Parameters:**
- `mechanism` (`Sequence[str]`): per-edge mechanism names, e.g. `["AMPA", "NMDA", ...]`.
  Valid names match `standard_receptor_specs()`: `AMPA`, `GABA_A`, `NMDA`, `GABA_B`.

**Returns:** `tau_ms` (`jax.Array`, milliseconds, shape `[E]`).

**Description:**
Vectorized lookup over `standard_receptor_specs()` / `standard_receptor_tau_table()`
keyed by mechanism name. Additive extension —
`core._compile_connection_rules` infers tau today (it still derives receptor type
from weight sign, setting `tau=2.0` for excitatory / `5.0` for inhibitory
edges regardless of any declared `mechanism` string — known, separately-tracked
inertness). Raises `ValueError` on an unrecognized mechanism name rather than
substituting unverified kinetics.

**Example:**
```python
tau_ms = jtfne.synaptic_tau_from_mechanism(["AMPA", "GABA_A", "NMDA", "GABA_B"])
# -> [2.0, 5.0, 100.0, 150.0]
```

---

### `synaptic_current_tensor(spikes_pre, tau_ms, dt_ms) -> filtered`

Standalone single-pole synaptic current tensor (Synaptic Tensor, filter stage).

**Parameters:**
- `spikes_pre` (`jax.Array`): per-channel spike/input trace, shape `[T, E]`.
- `tau_ms` (`jax.Array`): per-channel time constant in milliseconds, shape `[E]`.
  Build with `synaptic_tau_from_mechanism`.
- `dt_ms` (float): simulation timestep in milliseconds.

**Returns:** synaptic state trace, shape `[T, E]`.

**Description:**
Factors out the exact per-edge synaptic state update used inline by
`simulate_edge_recurrent_izhikevich` / `simulate_receptor_exponential_izhikevich`
(`syn_next = syn_state * exp(-dt/tau) + spike`) as an explicit, named, reusable
operator — usable outside the full `simulate()` orchestration for diagnostics or
parameter sweeps. Single-exponential decay, matching the kernels exactly.

Validated falsification (500 ms, periodic 20 Hz input, `order` n/a — single pole):
NMDA (tau=100 ms) sustains mean current ~37.6x AMPA's (tau=2 ms) under identical
input, confirming the tensor is genuinely mechanism-selective.

**Example:**
```python
tau_ms = jtfne.synaptic_tau_from_mechanism(["AMPA", "NMDA"])
trace = jtfne.synaptic_current_tensor(spikes_pre, tau_ms, dt_ms=0.5)
```

---

### `synaptic_tensor_report(tau_ms, mechanism=None) -> dict`

JSON-safe status-gate report for a `synaptic_current_tensor` call.

**Parameters:**
- `tau_ms` (`jax.Array`): the same per-channel tau array passed to `synaptic_current_tensor`.
- `mechanism` (`Sequence[str] | None`): the mechanism names used, if any.

**Returns:** a `dict` with `tau_ms_mean/min/max`, `mechanism`, `finite_tau`,
`source_calibration_status="metadata_only_uncalibrated"`,
`physical_amplitude_calibrated=False`, `claim_level="computational_scaffold"`.

**Example:**
```python
report = jtfne.synaptic_tensor_report(tau_ms, mechanism=["AMPA", "NMDA"])
assert report["finite_tau"]
```

---

## Emitter Facade Classes

`emitters.py` also exposes a small object-oriented facade layer for tutorials/smoke tests
(`jaxfne/emitters.py:1896` onward), separate from the functional `simulate_*` kernels above:

- **`EmitterState`** (`NamedTuple`): `v`, `u`, `spikes`, `key`, `step_count`.
- **`EmitterOutput`** (`NamedTuple`): `voltage`, `spikes`, `source`, `finite`; has a `dtype`
  property returning `str(self.voltage.dtype)`.
- **`Emitter`**: base class with `initial_state(seed=0) -> EmitterState` and
  `step(state, input_t, *, dt_ms=0.1) -> (EmitterState, EmitterOutput)`, both `NotImplementedError`
  stubs on the base class.
- **`IzhikevichEmitter(Emitter)`**: concrete single-step facade over the same dense-`W` Izhikevich
  dynamics as `simulate_eig_izhikevich`. Constructor: `IzhikevichEmitter(n=None, *, n_neurons=None,
  dtype="float32", cell_type_fractions=None)` — accepts either `n` or `n_neurons` (at least one
  required, `n` takes precedence), default `cell_type_fractions={"E": 0.75, "PV": 0.10, "SST": 0.08,
  "VIP": 0.07}`.
- **`GLIFEmitter(Emitter)`**, **`LIFEmitter(Emitter)`**: unimplemented stubs — both raise
  `NotImplementedError` on construction (`__init__` immediately raises).
- **`SynapseState`** (`NamedTuple`): `trace` — a JAX-pytree-compatible carry for `SynapseLayer`.
- **`SynapseLayer`**: `SynapseLayer(n, W, tau_ms=5.0, dtype="float32")`, dense exponential synapse
  layer with `initial_state() -> SynapseState` and `step(state, pre_spikes, *, dt_ms=0.1) ->
  (SynapseState, current)`.

```python
emitter = jtfne.IzhikevichEmitter(n=64, cell_type_fractions={"E": 0.8, "PV": 0.2})
state = emitter.initial_state(seed=0)
state, output = emitter.step(state, input_t=jnp.zeros(64), dt_ms=0.1)
```

---

## homeostatic_ei (second canonical HDP sanity emitter)

`jaxfne/emitters_homeostatic_ei.py`. A **separate emitter family from Izhikevich** —
not a variant. State `x` is continuous, bounded, differentiable rate-like state,
distinct from an Izhikevich threshold-and-reset system. Smallest system built to exercise HDP: three explicit, separately staged
timescales (never fused):

```
dx/dt = f(x, G, u)        fast neuronal dynamics      (tau_x_ms)
dG/dt = f_G(x, H, is_e)    intermediate conductance     (tau_G_ms)
dH/dt = f_H(x, H, is_e)    slow HDP homeostasis         (tau_H_ms)
```

```python
cfg = (
    jtfne.Configuration()
    .runtime(seed=0, duration_ms=1000.0, dt_ms=0.5)
    .network(name="ei8", n=8)
    .set_emitter("homeostatic_ei", activation_rule="cubic", conductance_rule="hebbian",
                 homeostasis_rule="linear", bound_mode="minimal")
    .field()
    .probe(modes=["vm"])
)
model = jtfne.construct(cfg)
signals = model.simulate(jtfne.simulation(duration_ms=1000.0, dt_ms=0.5, seed=0))
```

`n` (from `.network(n=...)`) can be any value `>=2` — split E/I via
`_homeostatic_ei_cell_type_split` (`~75%`/`~25%`, at least 1 of each).
`Model.summary()`/`.neuron_table()`/`.checkpoint()`/`.with_emitter_parameters()`/
`.simulate_batch()` all raise `NotImplementedError` for this family.

### Rule registries (`ACTIVATION_RULES`/`CONDUCTANCE_RULES`/`HOMEOSTASIS_RULES`)

Registry **names** pass through `Configuration` (which stays JSON-safe); a
custom Python callable bypasses `Configuration` entirely, via
`jaxfne.emitters_homeostatic_ei.simulate_homeostatic_ei(...)`.

- **activation_rule**: `"linear"` (`dx = -x + G@x + u`), `"cubic"` (`dx = -x^3 + G@x + u`,
  the default — bounds runaway growth; `"linear"` diverges once G-adaptation is on),
  `"logistic"` (`dx = -x + G@sigmoid(x) + u`).
- **conductance_rule**: `"hebbian"` (`dG_ij = H_i*x_i*x_j - G_ij`), `"bcm"`, `"linear"`,
  **`"hebbian_pairwise"`** — independent gains per population pair (E-E/E-I/I-E/I-I)
  instead of one flat Hebbian rate; default gains all `1.0` (numerically identical to
  plain `"hebbian"`). Custom gains: `conductance_rule=jaxfne.emitters_homeostatic_ei.make_hebbian_pairwise_rule(k_ee=1.0, k_ei=5.0, k_ie=0.2, k_ii=1.0)` (a callable, reachable via
  `simulate_homeostatic_ei`, bypassing `Configuration`).
- **homeostasis_rule**: `"linear"` (`dH = -(x-1)*H` — one-sided rate-drain; collapses to
  `H_min` at higher N, unbounded from below), `"logistic"`, `"cubic_penalty"`
  (adds a two-sided cubic restoring force toward `H=1`, avoiding the floor-collapse),
  **`"cubic_penalty_coupled"`** — adds an E<->I cross-population coupling term on top of
  `cubic_penalty` (I's H rises when E's population-mean activity exceeds target, and
  vice versa) — every other rule's `dH` depends solely on that neuron's own `x`.

### `bound_mode` (`"minimal"` | `"stable"`, default `"minimal"`)

- `"minimal"`: `jnp.clip` on `G`/`H`; `x` is entirely **unbounded**. A large
  step (explicit Euler on the cubic term overshoots once `|x|` exceeds
  `~2.58` at the canonical `dt_x`) can diverge to
  `NaN` — reproduced at N=16 with the shipped flat `G_max=5.0` default.
- `"stable"`: smooth `tanh` soft-bound (`_soft_bound`) on `x`, `G`, and `H`
  every step instead of `jnp.clip` — a bounded *codomain* constraint: cannot be
  outrun by any step size, N, or gain, and is gradient-friendly everywhere
  (unlike `jnp.clip`'s zero-gradient boundary). Requires `HomeostaticEIParams.x_min`/
  `.x_max` (new fields; default a very wide `+-1e6`, safe/inert for `"minimal"` mode).

### `make_minimal_ei_params(n=8, e_fraction=0.75, *, x0_value=0.1, H0_value=0.3, drive_e=0.5, drive_i=0.3, tau_x_ms=5.0, tau_G_ms=200.0, tau_H_ms=1000.0, G_max=None, H_min=0.1, H_max=10.0, x_min=-10.0, x_max=10.0, source_scale_value=1.0) -> HomeostaticEIParams`

Builds a minimal all-pairwise E/I `HomeostaticEIParams` for any `n>=2` — the
`scripts/`-level analog of `Configuration.set_emitter("homeostatic_ei")`, for ad hoc
experiment scripts needing a `HomeostaticEIParams` without
`Configuration`/`construct()`. `G_max` defaults to `10.0/n` —
holds the aggregate per-row Hebbian feedback ceiling (`n * G_max`) constant across `n`.
</content>

## AdEx family (conductance-based, `jaxfne/emitters_adex.py`)

`family="adex"` builds conductance-based AdEx cells (Tahvili, Vinck and di Volo 2026, Methods
Eqs. 15-18). The population is `network(n=, cell_types=)` over `E`, `PV` and `SOM`. Each synapse
type is a `mechanisms()` declaration (one receptor each, indexed in declaration order), and
`connections()` rules wire them. Every rule names a mechanism and gives `weight` (nS; `|w|` is
used) and `delay_ms`.

```python
import jaxfne as jtfne

cfg = (
    jtfne.Configuration()
    .network(name="adex60", n=60, cell_types={"E": 0.8, "PV": 0.1, "SOM": 0.1})
    .emitter(family="adex", adex_decay="exp", adex_step_order="default")
    .mechanisms(name="ampa", kind="receptor", params={"tau_ms": 2.0, "reversal_mV": 0.0})
    .mechanisms(name="gaba", kind="receptor", params={"tau_ms": 8.0, "reversal_mV": -80.0})
    .connections(name="e_e", source={"cell_type": "E"}, target={"cell_type": "E"},
                 probability=0.2, weight=0.5, mechanism="ampa", delay_ms=2.0,
                 sampling="bernoulli")
    .connections(name="pv_e", source={"cell_type": "PV"}, target={"cell_type": "E"},
                 probability=0.2, weight=2.0, mechanism="gaba", delay_ms=2.0,
                 sampling="bernoulli")
    .connectivity(edge_seed=11)
)
model = jtfne.construct(cfg)
signals = model.simulate(jtfne.Simulation(duration_ms=50.0, dt_ms=0.1, seed=0))
print(signals.V_m.shape)
```

- `adex_decay` is required: construct refuses it when absent. `"exp"` uses `exp(-dt/tau)`, and
  `"euler"` uses `1 - dt/tau` (the CAMINOS reference).
- `adex_step_order` is `"default"` or `"brian2"`; `"brian2"` shifts the refractory count and the
  delay ring by one step (see `simulate_adex`).
- Edges are drawn with `connectivity(edge_seed=)`, or with the runtime seed when that is unset,
  as the plain route does.
- `simulate` realizes `round(delay_ms / dt_ms)` steps, rounded half up from the float quotient, and
  refuses a delay under one step, naming the rule, unless the rule declares `intra_step_rounds`
  (below). It returns `time_ms`, `V_m` (mV), `spikes` and
  metadata; `sources` and `field` are `None`, and `metadata["not_recorded"]` lists both.
- With the drive off, the cells start at rest with zero input current.
  `simulate_adex` takes `I_ext_pA` and `V0_mV` directly, and it takes the external
  conductance drive through `ext_targets`, `ext_lambda`, `ext_weight_nS`, `ext_receptor`,
  `ext_delay_steps` and `key` (all given or all None; see `simulate_adex`).
- `Simulation(source_feedback=...)` (`simulate_adex(source_feedback=...)`) records source signals
  `q` and can feed them back. With `I[n, r](t) = g[n, r](t) * (E_r - V[n](t))` the receptor
  current of cell `n` in step `t` (pA; `V(t)` is the voltage entering the step, positive
  depolarizes), `R` (`[M, N, n_r]`, q-unit per pA) gives `q[m](t) = sum_{n,r} R[m,n,r] * I[n,r](t)`,
  returned as `q` (`[n_steps, M]`, units of `R` times pA). `C` (`[N, M]`, pA per q-unit) returns it:
  with `lag_steps = L` (integer >= 1, default 1), cell `n` gets the extra current
  `I_fb[n](t) = sum_m C[n,m] * q[m](t - L) - sum_r D[n,r] * I[n,r](t - L)` (pA, signed, zero for
  `t < L`), added to the synaptic current of step `t`, with `D[n,r] = sum_m C[n,m] * R[m,n,r]`: a
  cell's own contribution is left out. Modes: `record_only` (`R`; `lag_steps`, when given, is 1),
  `closed_loop` (`R` and `C`), `replay` (`C` and `q_replay`, `[n_steps, M]`:
  `I_fb[n](t) = sum_m C[n,m] * q_replay[t - L, m]`; the cell's own contribution is included).
  Replaying the `q` of a closed-loop run reproduces that run only when `D = 0` (for one receptor
  `diag(C R) = 0`). With delay-0 edges, `q` uses the conductances after the delay-0 rounds of the
  step. The arrays must be real and finite.
- `Simulation(poisson_drive=...)` drives the cells. It carries exactly the keys `n_sources`
  (int >= 1), `rate_hz` (> 0), `weight_nS` (>= 0), `mechanism` (a declared mechanism name),
  `target_cell_types` (a non-empty list of declared cell types), `delay_ms` and `seed`
  (int). Each target cell draws a Poisson count per step with mean
  `n_sources * rate_hz * dt_ms / 1000`; each count adds `weight_nS` to the mechanism's
  conductance after `delay_ms` (realized by the same half-up step rule as rule delays). The
  key is `jax.random.PRNGKey(seed)`. A count drawn at step `t` acts at step `t + d`, so the
  external drive starts at step `d`. Unknown or missing keys refuse by name, as do
  `amplitude` and `target` from the current-drive schema. The optional key `"same_step": True`
  admits a `delay_ms` rounding to 0 steps, so each drawn count acts in the step it is drawn;
  the run metadata records `"same_step": True` when the flag is set. `"same_step": True` with
  a delay reaching 1 step or more, or with `step_order="brian2"`, is refused.
- The `Model` methods that read the edge list, the recurrent backend, the Izhikevich parameters or
  an HDP or coupling state raise `NotImplementedError` naming the method: `edge_table()`,
  `compile_connections()`, `connectivity_summary()`, `manifest()`, `run_receipt()`, `tune()`,
  `with_hdp_initial_state()`, `with_recurrent_coupling()`, `with_emitter_parameters()`,
  `summary()`, `checkpoint()` and `dense_recurrent_weights()`. The edges live in `static["adex"]`.
  `Model.probe()` returns the arrays of the signals it is given.
- Allowlist. The route reads a fixed set of fields. Every other field of `Configuration`,
  `RuntimeConfig` and `Simulation` must equal its default. Construct or simulate refuses a field set
  away from its default and names the field and its value. The fields the route reads are:
  - `network(name=, n=, cell_types=)`: `name` labels the run (`metadata["network"]`); `n` and
    `cell_types` set the population.
  - `emitter(family="adex", adex_decay=, adex_step_order=)`.
  - `mechanisms(name=, kind="receptor", params={"tau_ms": ..., "reversal_mV": ...})`: `name` labels
    the receptor (`metadata["receptors"]`).
  - `connections(name=, source=, target=, probability=, weight=, mechanism=, delay_ms=, sampling=, intra_step_rounds=)`:
    `name` labels the rule (`metadata["rules"]`). The optional `intra_step_rounds=R` (a positive
    int, the round cap) declares the intra-step fixed point for a rule whose delay rounds to 0
    steps: round 0 is the existing step, then rounds propagate newly spiked cells' delay-0
    conductance and re-step cells not yet spiked from the pre-step state until no newly spiked cell
    owns a delay-0 out-edge. A step that reaches R with undelivered events refuses the run. The
    manifest records the fixed point under `intra_step_fixed_point` (`rounds`, `max_rounds_used`).
  - `connectivity(edge_seed=)`, or `runtime(seed=)` when that is unset: the edge seed draws the edges.
  - `runtime(dt_ms=, duration_ms=)`: each must equal the Simulation's value, or simulate refuses the
    conflict.
  - `Simulation(poisson_drive=)`: the external drive described above.
- Route defaults: `runtime(recurrent_backend=)` defaults to `"edge_list"`; every other default is the
  `RuntimeConfig` default. A `RuntimeConfig` passed to `simulate` leaves `recurrent_backend` at
  `"auto"` (which selects edge_list here) or sets `"edge_list"`; `"dense"` is refused.
- Record flags: `Simulation(record_sources=, record_fields=)` are accepted at their defaults only and
  change nothing on this route.
- Refused by name, for example: `network(p_connect=)`, `runtime(backend=)`, `runtime(device_type=)`,
  `runtime(precision=)`, `runtime(vmap=)`, `runtime(enable_hdp=)`, `runtime(jit=)` other than
  `"auto"`, `emitter(preset=)`, `drive()`, `field()`, `probe()`, `trainables()`, `optimizer()`,
  `connections(sign=)`, `Simulation(plasticity=)` and `Simulation(ablation=)`.
- Refused explicitly: `continuation`, `return_state`, `paradigm`, `simulate_batch` and
  `simulate_condition`.

---

## Hodgkin-Huxley batched runs (`jaxfne/emitters_hh.py`)

`simulate_hh_batch(params, *, n_steps, dt_ms, batch, **shared)` runs a batch of
`simulate_hh` trials that share topology and receptor settings while varying
per-trial inputs. `batch` maps a subset of `edge_weight`, `edge_weight_uS`,
`ou_key`, `I_ext`, `I_ext_nA`, `V0_mV` and `noise_gain` to arrays stacked along
a leading batch axis; every other argument is shared. The batch runs under
`jax.jit(jax.vmap(...))` with `n_steps`, `dt_ms` and `morphology` closed over.
Output leaves match `simulate_hh` with one leading batch axis.

```python
from jaxfne.emitters_hh import simulate_hh_batch

out = simulate_hh_batch(params, n_steps=2000, dt_ms=0.1,
                        batch={"I_ext": i_ext_b, "edge_weight": w_b},
                        edge_pre=[0], edge_post=[1], edge_receptor=[0],
                        receptor_e_rev=(0.0,), receptor_tau_r=(0.2,),
                        receptor_tau_d=(2.0,), receptor_slope=(5.0,),
                        receptor_vth=(-20.0,))
```

Batch keys unknown to the kernel, keys given both batched and shared, and
mixing `edge_weight` with `edge_weight_uS` (or `I_ext` with `I_ext_nA`) are
refused with `ValueError`.

## Billeh 2020 V1 connectivity (`jaxfne/billeh2020.py`)

The recurrent connectivity of the Billeh et al. (2020) mouse V1 model for 17 populations:
`e2 e4 e5 e6` and `i<layer><class>` with P (Pvalb), S (Sst) and H (Htr3a). Tables keyed by
`(pre, post)`: `A_LITERATURE`, `SIGMA_UM`, `B_RATIO` and `NSYN_RANGE`, transcribed from the
release's `v1_conn_props.json` (`SOURCE_SHA256`). `connection_probability(pre, post, r_um)`
returns $p(r) = \min(1, A\,e^{-r^2/\sigma^2})$ at lateral distance $r$, with
$A = A_\text{lit} / ((\sigma/R_0)^2 (1 - e^{-(R_0/\sigma)^2}))$ and $R_0 = 75$ µm, so the mean of
$p$ over a 75 µm disk is the literature value. The E-to-E orientation factor is not applied.

```python
from jaxfne.billeh2020 import connection_probability

connection_probability("i5S", "e5", [0.0, 100.0])   # Sst -> E in L5
```

`jaxfne.billeh2020` is loaded on explicit submodule import to keep top-level `import jaxfne` lightweight.
