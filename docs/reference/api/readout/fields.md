# Fields API

Field solvers, source projection, and spatial operators for neural field computation.

## Overview

The fields module maps point-source neural currents into field readouts (LFP, CSD, EEG, MEG). All field computations are **proxy approximations** for tutorial-scale simulations, rather than full PDE solutions.

```
Emitter currents → Source projection → Field convolution → Probe readouts
```

## Operator ontology

The observational chain uses orthogonal metadata dimensions:

```text
operator_type: linear_projection | pde_solve
validation_status: computational | numerical | external
representation: relative | calibrated
```

`linear_projection` applies a fixed kernel, `Phi^(r) = K Q^(r)`.
`pde_solve` evaluates a declared discretized field equation,
`A_gamma Phi = Q`. The compatibility field key
`field_solver_status="linear_solver"` stays for existing consumers;
the canonical mathematical type is `operator_type`.

### Observation provenance (0.4.15+)

Eager `diagnostics["observation"]` and `LinearReadout.report()["observation"]`
record **S→F→P** identity under fused or materialized execution.

| key | role |
|-----|------|
| `execution_form` | `fused` (`Y=(P∘F)Q`) or `materialized` (retained `Φ`) |
| `operator_chain` | `{source, field, probe}` identity dicts |
| `amplitude_semantics` | `relative` \| `calibrated_proxy` \| `calibrated` |

EEG separates operator identity (`linear_leadfield`) from
`leadfield_status`. MEG sets `orientation_claim: none` on scalar `Q`. Under
`jax.jit`, traced returns omit metadata; array values are unchanged.

---

## Source Projection

### LaminarSourceGeometry

```python
jaxfne.LaminarSourceGeometry
```

*(Defined in `jaxfne/core.py`, outside `jaxfne/fields/`; re-exported at package
level as `jaxfne.LaminarSourceGeometry`.)*

A frozen dataclass grouping named `LaminarPopulation` descriptors and
materializing a deterministic `(n_units_total, 3)` positions array for
`project_laminar_sources`/`project_sources_to_laminar_field`. Depths are
proxy-normalized `[0, 1]` coordinates, rather than physical microns; no
physical-amplitude, PDE, or calibration claim is made.

### Attributes

- `populations` (`tuple[LaminarPopulation, ...]`): ordered named population descriptors
- `n_units_total` (`int`): total neuron count across all populations
- `position_units` (`str`, default `"relative_laminar_depth_proxy"`)
- `source_calibration_status` (`str`, default `"uncalibrated_izhikevich_native_current"`)
- `physical_amplitude_calibrated` (`bool`, default `False`)
- `claim_level` (`str`, default `"computational_scaffold"`)

`LaminarPopulation` (the element type of `populations`) is a frozen
dataclass: `name: str`, `cell_type: str`, `layer: str`, `depth_min: float`,
`depth_max: float`, `n_units: int`, plus the same
`source_calibration_status`/`physical_amplitude_calibrated`/`claim_level`
trio.

### Methods

#### `validate() -> dict`

Checks population sum equals `n_units_total`, that
`physical_amplitude_calibrated` stays `False`, and validates each contained
`LaminarPopulation`. Returns `{"valid": bool, "issues": list[str], "n_populations": int}`.

#### `to_dict() -> dict`

JSON-safe dict: `type`, `n_units_total`, `n_populations`, `position_units`,
`source_calibration_status`, `physical_amplitude_calibrated`, `claim_level`,
and `populations` (each population's own `to_dict()`).

#### `population_slices() -> dict[str, slice]`

Maps each population `name` to the `slice` of neuron indices it occupies
(populations are laid out contiguously in `populations` order).

#### `positions_array(dtype: str = "float32") -> jax.Array`

Returns a deterministic `(n_units_total, 3)` array: `x=0`, `y=0`, `z`
linearly spaced within each population's `[depth_min, depth_max]` range, in
population order. No random sampling; feed directly into
`project_laminar_sources(sources, positions=...)`.

### Building a `LaminarSourceGeometry`

There is no `from_dict` constructor. Build from a sequence of
`LaminarPopulation` objects, either directly or via the
`laminar_source_geometry()` helper (also `jaxfne.core`), which validates each
population and computes `n_units_total`:

```python
from jaxfne.core import LaminarPopulation, laminar_source_geometry

pops = [
    LaminarPopulation(name="L4_E", cell_type="E", layer="L4",
                       depth_min=0.4, depth_max=0.6, n_units=200),
    LaminarPopulation(name="L2_PV", cell_type="PV", layer="L2",
                       depth_min=0.1, depth_max=0.3, n_units=50),
]
geom = laminar_source_geometry(pops)
positions = geom.positions_array()  # (250, 3), feed into project_laminar_sources
```

---

### `project_laminar_sources(sources, positions, *, n_contacts=16, width=0.10, mode="density_preserving", dtype=None) -> FieldOutput`

Project emitter sources into laminar contact space.

**Parameters (keyword-only after `positions`):**
- `sources` (jax.Array): Emitter source signals `[time, n_emitters]`
- `positions` (jax.Array): Emitter positions `[n_emitters, 3]`
- `n_contacts` (int): Number of laminar contacts, default `16`
- `width` (float): Gaussian kernel width, default `0.10`
- `mode` (str): `"density_preserving"` (default) preserves absolute scale; `"row_normalize"` erases attenuation for contacts outside the modeled population
- `dtype` (str | None): `None` (default) follows the input; float64 input with x64 enabled computes in float64, otherwise float32; `"float32"` / `"float64"` force the dtype (`"float64"` needs x64 first)

**Returns:** `FieldOutput`

**Description:**
Maps point-emitter sources into distributed laminar-contact density via a Gaussian-kernel proxy projection. No full dipole or PDE solve is performed.

**Example:**
```python
field = jtfne.project_laminar_sources(sources, positions, n_contacts=16)
```

---

### `project_sources_to_laminar_field(sources, positions, n_contacts=16, *, mode="density_preserving", dtype=None) -> FieldOutput`

Convenience wrapper over `project_laminar_sources` with `n_contacts` as a
positional parameter.

**Parameters:**
- `sources` (jax.Array): Source density `[time, n_emitters]`
- `positions` (jax.Array): Emitter positions `[n_emitters, 3]`
- `n_contacts` (int, positional): Number of laminar contacts, default `16`
- `mode` (str, keyword-only): `"density_preserving"` (default) | `"row_normalize"`
- `dtype` (str | None, keyword-only): `None` (default) follows the input, see `project_laminar_sources`

**Returns:** `FieldOutput` containing LFP and CSD proxy arrays

The returned diagnostics identify `operator_type="linear_projection"`,
`representation="relative"`, the selected `normalization_mode`, and the
explicit calibration boundary. `density_preserving` and `row_normalize` are
distinct operators.

**Example:**
```python
field = jtfne.project_sources_to_laminar_field(sources, positions, n_contacts=16, mode="density_preserving")
```

---

## FieldOutput

```python
jaxfne.FieldOutput
```

Frozen dataclass for laminar proxy field/readout arrays, returned
by `project_laminar_sources` / `project_sources_to_laminar_field`.

### Attributes (dataclass fields)

- `source_proxy` (jax.Array): source density projected onto contacts, `[T, n_contacts]`
- `phi_e_proxy` (jax.Array): extracellular potential proxy, `[T, n_contacts]`
- `csd_proxy` (jax.Array): current source density proxy, `[T, n_contacts]`
- `lfp_proxy` (jax.Array): local field potential proxy, `[T, n_contacts]` (currently identical to `phi_e_proxy`: see below)
- `kernel` (jax.Array): the projection kernel/leadfield matrix, `[n_contacts, n_emitters]`
- `contact_depths` (jax.Array): normalized `[0, 1]` depth of each contact, `[n_contacts]`
- `diagnostics` (dict): field solution metadata and validation flags (see below)

### Read-only properties (aliases)

- `.phi_e` -> `phi_e_proxy`
- `.csd` -> `csd_proxy`
- `.lfp` -> `lfp_proxy`
- `.kernel_matrix` -> `kernel`

**Note:** `lfp_proxy` and `phi_e_proxy` are currently the same array
(`jaxfne/fields/proxy.py:323-324` sets `lfp_proxy = source_proxy` then
`phi_e_proxy = lfp_proxy`). The module does not yet separate an LFP
readout from the raw potential proxy. `csd_proxy` is distinct,
computed from `phi_e_proxy` via `csd_tensor`.

Neither a `FieldOutput.to_dict()` method nor a `source` attribute exists (the
field is `source_proxy`). For a JSON-safe dict of the diagnostics,
use `jaxfne.io.json_safe`:

```python
import json
from jaxfne.io import json_safe

field_dict = json_safe(field.diagnostics)
```

### Diagnostics Dictionary

`diagnostics` is produced by `validate_projection_invariants` (structural
invariants) merged with a field-solution report from
`_make_field_solution_report`, plus a few extra keys, 46 keys total as of
this writing (verified via `sorted(field.diagnostics.keys())` on a live
`project_laminar_sources` call). Every key below is always
present, regardless of projection `mode`.
The keys relevant to status-gate/claim status:

| Field | Type | Purpose |
|-------|------|---------|
| `operator_type` | str | Mathematical operator: `"linear_projection"` |
| `representation` | str | Output representation: `"relative"` |
| `validation_status` | str | Validation plane: `"computational"` |
| `calibration_transform` | str | Explicit boundary transform: `"explicit_boundary_transform"` |
| `normalization_mode` | str | `"density_preserving"` or `"row_normalize"` |
| `kernel_row_normalization_applied` | bool | Whether row normalization was selected |
| `kernel_row_normalization_valid` | bool \| None | Row-sum check; `None` for density-preserving mode |
| `kernel_row_stochastic_status` | str | Compatibility status: mode validity or row-sum validity |
| `field_solver_status` | str | Solver type: always `"linear_solver"` for these proxy operators |
| `solver_name` | str | Human-readable ID: `"laminar_proxy"` |
| `boundary_condition` | str | BC declaration: `"mean_zero_neumann"` |
| `gauge` | str | Gauge convention: `"mean_zero"` |
| `csd_sign_convention` | str | **Canonical:** `"positive_equals_extracellular_source"` |
| `current_density_layout` | str | J_e status: `"not_applicable"` |
| `solver_residual_l2_relative` | float \| None | PDE residual; `None` for proxy |
| `n_iterations` | int \| None | Solver iteration count; `None` for proxy |
| `converged` | bool \| None | Convergence flag; `None` for proxy |
| `finite_phi_e` / `finite_phi_e_proxy` | bool | Is potential array finite? |
| `finite_J_e` | bool | Is current density finite? Always `False` (J_e never computed) |
| `finite_CSD` / `finite_csd_proxy` | bool | Is CSD array finite? |
| `finite_source_proxy`, `finite_lfp_proxy`, `finite_sources`, `finite_positions`, `finite_kernel` | bool | Per-array finiteness checks |
| `field_claim_level` | str | Statement authority: `"proxy_readout"` |
| `physical_amplitude_calibrated` | bool | Can statement physical units? Always `False` for proxy |
| `source_projection_mode` | str | How sources map to field: `"proxy_no_field_solve"` |
| `source_current_conservation_status` | str | Conservation test: `"not_applicable_proxy_mode"` |
| `source_conservation_tested` | bool | Was conservation validated? Always `False` for proxy |
| `source_conservation_claim_allowed` | bool | Can statement conserved sources? Always `False` for proxy |
| `source_calibration_status` | str | `"uncalibrated_izhikevich_native_current"` |
| `source_decomposition` | str | `"proxy_reduced_emitter"` |
| `csd_operator` | dict | Declared CSD-like stencil, spacing, boundary, and representations |
| `field_admissibility` | dict | Nested dict of kernel-normalization/finiteness sub-checks |
| `warnings` | list[str] | Any structural-invariant warnings raised during validation |
| `*_shape` keys | tuple[int, ...] | Shapes of `source`/`positions`/`kernel`/`source_proxy`/`phi_e_proxy`/`csd_proxy`/`lfp_proxy` |
| `dtype` | str | dtype of the input `sources` array |

No `amplitude_status` or `field_model_status` key (previously invented here). The real names are `physical_amplitude_calibrated`
and `field_claim_level`. Similarly, `source_conservation_claim_allowed` is the
real key replacing the invented `source_conservation_status`.

---

## Field Solvers

### `probe_laminar_modes(field_output, modes=("source", "phi_e", "CSD", "LFP")) -> dict`

Extract the requested proxy readouts from a `FieldOutput`.

**Parameters:**
- `field_output` (`FieldOutput`): result of `project_laminar_sources` / `project_sources_to_laminar_field`.
- `modes` (`Sequence[str]`, default `("source", "phi_e", "CSD", "LFP")`): which
  proxies to extract. Valid values: `"source"`/`"sources"`, `"phi_e"`, `"CSD"`,
  `"LFP"`, `"J_e"`. The default extracts the full proxy set.

**Returns:** a `dict` mapping each requested proxy to its `*_proxy` array (plus a
`readout_metadata` entry). Requesting `"J_e"` returns a status string only.
Current density is never synthesized without a real field solver.

**Description:**
An accessor over the laminar proxy outputs. All returned arrays are proxy
readouts (`field_solver_status = "linear_solver"`), which are proxies and carry no physical-signal meaning.

**Example:**
```python
fo = jtfne.project_laminar_sources(sources, positions)
out = jtfne.probe_laminar_modes(fo)                  # default: source, phi_e, CSD, LFP
csd = out["csd_proxy"]; lfp = out["lfp_proxy"]
```

---

### `construct_source_tensor(*, mode="total_membrane_current_proxy", ...) -> (array, metadata)`

Assemble a proxy source tensor for laminar projection from the named `mode`.

**Parameters:**
- `mode` (str, default `"total_membrane_current_proxy"`): source basis. Also
  `"decomposed_cap_ion_plus_synaptic_proxy"` and `"spike_proxy"`. The array the
  chosen mode needs must be supplied (e.g. `total_membrane_current=...`).
- `total_membrane_current`, `decomposed_cap_ion`, `synaptic_current`,
  `spike_proxy` (`jax.Array`, optional): the per-mode source arrays.
- `scale` (float, default `1.0`): multiplicative scale.

**Returns:** `(source_array, metadata)`: the proxy source array plus a JSON-safe
metadata dict recording the mode and proxy status. A proxy source
basis; no physical current density is represented.

**Example:**
```python
src, meta = jtfne.construct_source_tensor(total_membrane_current=I_mem)  # default mode
```

---

### `cable_filter_tau(cell_type, depth_z, *, tau_e_superficial_ms=1.0, tau_e_deep_ms=5.0, tau_pv_ms=0.5, tau_sst_ms=2.0, tau_vip_ms=2.0) -> tau_s`

Build the per-neuron cable time constant array consumed by `cable_filter_sources`.

**Parameters:**
- `cell_type` (`Sequence[str]`): per-neuron cell-type labels, length `[N]`.
- `depth_z` (`jax.Array`): per-neuron normalized laminar depth in `[0, 1]`,
  length `[N]` (0=superficial, 1=deep).
- `tau_e_superficial_ms`, `tau_e_deep_ms` (float): `E`-cell tau is linearly
  interpolated between these two values by `depth_z`.
- `tau_pv_ms`, `tau_sst_ms`, `tau_vip_ms` (float): fixed tau per interneuron
  subtype. Any other/unrecognized cell type falls back to `tau_sst_ms`.

**Returns:** `tau_s` (`jax.Array`, seconds, shape `[N]`).

**Description:**
Defaults are the numerically-swept operating point for `cable_filter_sources` below
(`order=2`). `PV` gets the shortest tau (highest cutoff, passes gamma at
every depth); `E` cells get a depth-graded tau (long apical dendrites on deep
pyramidal cells => longer tau => lower cutoff).

**Example:**
```python
nt = model.neuron_table()
tau_s = jtfne.cable_filter_tau(nt["cell_type"], nt["z"])
```

---

### `cable_filter_sources(sources, tau_s, dt_ms, *, order=2, dtype=None) -> filtered_sources`

Apply a depth/cell-type-dependent passive-cable low-pass **tensor** to
per-neuron source-proxy traces. Standard pipeline stage:

```
emitter -> (source_scale gain tensor) -> source
        -> cable_filter_sources (this tensor)
        -> readout (project_laminar_sources / eeg_proxy_transform / meg_proxy_transform)
```

**Parameters:**
- `sources` (`jax.Array`): source-proxy traces, shape `[T, N]`.
- `tau_s` (`jax.Array`): per-neuron cable time constant in seconds, shape
  `[N]`. Build with `cable_filter_tau`.
- `dt_ms` (float): simulation timestep in milliseconds.
- `order` (int, default `2`): number of cascaded single-pole RC sections.
- `dtype` (str | None): `None` (default) follows the input, see `project_laminar_sources`.

**Returns:** filtered source-proxy traces, shape `[T, N]`.

**Description:**
Per neuron, applies the cascaded single-pole transfer function
`H[f, n] = 1 / (1 + 2j*pi*f*tau_s[n]) ** order` along the time
axis via FFT. A phenomenological proxy for passive dendritic cable
filtering; a Relative-value projection (`field_solver_status="linear_solver"`,
`physical_amplitude_calibrated=False`).

Validated on a 100-neuron canonical V1 column (10 trials x 6000 ms,
`cable_filter_tau` defaults, `order=2`): alpha/beta deep:superficial power
ratio 1.30 (deep-dominant, same direction as the unfiltered baseline) and
gamma deep:superficial power ratio 0.66 (flips to superficial-dominant: a
genuine absolute band-selective effect, absent from the unfiltered
flat-gain baseline). `order=1` gives the same direction but a much weaker
gamma flip (0.93); `order=2` is the sweep-selected default.

**Example:**
```python
tau_s = jtfne.cable_filter_tau(cell_type, depth_z)
filtered = jtfne.cable_filter_sources(sources, tau_s, dt_ms=0.5, order=2)
fo = jtfne.project_laminar_sources(filtered, positions, n_contacts=32)
```

---

### `cable_filter_report(tau_s, order=2) -> dict`

JSON-safe status-gate report for a `cable_filter_sources` call.

**Parameters:**
- `tau_s` (`jax.Array`): the same per-neuron tau array passed to
  `cable_filter_sources`.
- `order` (int): the same filter order passed to `cable_filter_sources`.

**Returns:** a `dict` with `tau_s_mean/min/max`, `cutoff_hz_mean`,
`field_solver_status="linear_solver"`, `physical_amplitude_calibrated=False`,
`claim_level="computational_scaffold"`, and a `finite_tau` flag.

**Example:**
```python
report = jtfne.cable_filter_report(tau_s, order=2)
assert report["finite_tau"]
```

---

### `csd_tensor(phi_e_proxy, dz) -> csd_proxy`

Spatial second-derivative CSD tensor (readout family, depth-axis stage).

**Parameters:**
- `phi_e_proxy` (`jax.Array`): extracellular-potential proxy, shape `[T, n_contacts]`.
- `dz` (`jax.Array | float`): contact spacing in the same relative-depth units
  as the contact axis.

**Returns:** CSD proxy, shape `[T, n_contacts]`. Returns zeros when `n_contacts < 3`.

**Description:**
`csd_proxy[c] = -(phi[c+1] - 2*phi[c] + phi[c-1]) / dz**2`, edge-padded at the
boundaries. Factored out of `project_laminar_sources` (which still calls this
function internally; confirmed byte-identical via regression test) so CSD
can be recomputed standalone from any `[T, n_contacts]` potential-proxy array
without re-running the full projection. Unlike `cable_filter_sources`, this is
purely spatial (no frequency-domain analysis). CSD is the 2nd
spatial derivative of its input LFP-proxy, nothing more.

**Example:**
```python
fo = jtfne.project_laminar_sources(sources, positions, n_contacts=16)
dz = fo.contact_depths[1] - fo.contact_depths[0]
csd = jtfne.csd_tensor(fo.phi_e_proxy, dz)  # == fo.csd_proxy
```

---

### `jaxfne.fields.experimental_poisson_1d(sources, conductivity, dx, boundary="mean_zero_neumann", gauge="mean_zero", precision="float32") -> (phi, residual, manifest)`

An actual 1D Poisson PDE solve, distinct from the proxy operators above and
from the fenced multi-dimensional placeholder below.

**Where this sits in the field-solver layer:**
- **Proxy layer** (`project_laminar_sources`, `csd_tensor`, etc., above): Gaussian-kernel
  / finite-difference approximations, no PDE assembled or solved. `field_solver_status`
  stays `"linear_solver"`.
- **`experimental_poisson_1d` (this function):** assembles and solves a real
  1D linear system `d/dx (conductivity * d/dx phi) = -sources` via
  `jnp.linalg.lstsq`, declaring `field_solver_status="experimental_pde_solver"`
  in its returned manifest. It is a minimal, single-dimension PDE solve. This is separate from
  the calibrated multi-dimensional volume-conductor solver the package's
  longer-term scope describes.
- **`solve_volume_conductor_experimental` / `PhysicalFieldSolverSpec`**
  (`jaxfne/experimental_hpc/`): a loud-fail skeleton for that
  multi-dimensional solver. Construction is inert; `.validate()` /
  `solve_physical_field()` raise `NotImplementedError` pending
  boundary/gauge/calibration validation (see
  the tensor-electromagnetics scope statement (repository doc, excluded from the built site)).

**Parameters:**
- `sources` (`jax.Array`): 1D array of current/charge sources.
- `conductivity` (float or `jax.Array`): conductivity scalar (uniform medium,
  original behavior, unchanged), or a per-face array of shape `(N-1,)` giving
  the conductivity between each pair of adjacent grid nodes (a piecewise-
  constant "layered" medium, e.g. distinct cortical-layer conductivities).
  The layered case discretizes the variable-coefficient flux divergence at
  cell faces, the standard finite-difference treatment for `d/dx(sigma(x) dphi/dx)`.
  Passing a scalar gives the same matrix as the uniform conductivity
  formulation (verified in `tests/test_experimental_poisson_1d_layered.py`).
- `dx` (float): grid spacing.
- `boundary` (str, default `"mean_zero_neumann"`): boundary condition declaration.
- `gauge` (str, default `"mean_zero"`): gauge choice; the returned `phi` is the
  minimum-norm least-squares solution, which satisfies the mean-zero gauge.

**Analytic validation reference:** the layered case's ground truth is the
classical "two half-space" point-source volume-conductor result (reflection
coefficient `k=(sigma1-sigma2)/(sigma1+sigma2)`, derived from continuity of
potential and normal current density): see
`tests/test_experimental_poisson_1d_layered.py`'s module docstring for the
full derivation and 3 limiting-case sanity checks (uniform medium, insulating
boundary, grounded boundary) before it's used to validate any solver output.
A separate discrete-flux-conservation check (current is exactly zero outside
a source/sink span and exactly constant within it) is verified directly
against the solver's own output in `tests/test_experimental_poisson_1d_convergence.py`.

**Known limitation:** an observed float32 conditioning failure of the dense
`jnp.linalg.lstsq` solve; no universal grid-size law is established. The recorded sweep
has residual_norm about 1e-3 at N=161 and a failed solve at N=321 (before the P-073 refinement; the sweep is the reference for the pre-P-073 behavior); the live
test requires N=321 to report `convergence_status="failed"` with residual_norm
> 1e-3. `precision="float64"` with x64 enabled converges at N=300 in that
test file.

**float32 refinement (P-073):** the float32 solve takes one iterative-refinement
step on the same `lstsq`, so float32 outputs differ from the pre-P-073 solve.
For N<=201 on the layered fixture it lowers the residual on CPU and GPU and
does not increase the forward error (it lowers it at N=81 on both). It does
not remove the rank truncation above N~240 on the layered fixture. The uniform
branch takes the same step: its GPU forward error at N=41 rises from 3.9e-6 to
4.2e-6, and its N=241 status flips to converged on both backends. `convergence_status` is a residual gate and does not by itself
establish forward accuracy.

**Returns:** `(phi, residual, manifest)`:
- `phi` (`jax.Array`): solved potential array.
- `residual` (`jax.Array`): `A @ phi - b` residual of the assembled linear system.
- `manifest` (`dict`): `claim_level="computational_scaffold"`,
  `field_solver_status="experimental_pde_solver"`, `boundary_condition`,
  `gauge_choice`, `residual_norm`, `convergence_status`
  (`"converged"` if `residual_norm < 1e-3` else `"failed"`),
  `physical_amplitude_calibrated=False`; `producer`, `producer_version`, `dx`, `n_nodes`, sha256 hashes of
  sources, conductivity, `phi` and `residual`, and `receipt`, an HMAC under a key local to this process that
  signs every field present at solve time; keys added later, such as the neuron-table bridge's bins, are unsigned
  (`jaxfne.fields.solvers.poisson_manifest_provenance` checks it).

**Example:**
```python
import jax.numpy as jnp
# Pure-Neumann Poisson is only solvable for zero-net-flux sources;
# a single nonzero entry violates that compatibility condition.
sources = jnp.zeros(32).at[8].set(1.0).at[24].set(-1.0)
phi, residual, manifest = jtfne.fields.experimental_poisson_1d(sources, conductivity=1.0, dx=0.1)
assert manifest["convergence_status"] == "converged"
```

---

### `jaxfne.fields.experimental_poisson_1d_from_neuron_table(neuron_table, sources, conductivity, n_bins, z_min=None, z_max=None, boundary="mean_zero_neumann", gauge="mean_zero") -> (phi, residual, manifest)`

Bridges real per-neuron depth positions (from `Model.neuron_table()`) and
source values (e.g. a time-slice of `Signals.sources`) into
`experimental_poisson_1d`'s 1D depth grid: direct integration of the
finite-difference experimental 1D field operator with the Model/Signals object model. A
separate opt-in accessor called after `construct()`/`simulate()`,
fully independent of `project_laminar_sources` and the default
`simulate()` field dispatch, which stay as they are.

**Parameters:**
- `neuron_table` (sequence of dict): from `Model.neuron_table()`; every row
  needs a numeric `"z"`; raises `ValueError` when a row lacks one.
- `sources` (array, shape `(n_neurons,)`): per-neuron source values. Neurons
  sharing a depth bin are **summed** (jaxfne's source values are current-
  like; summing is the physically sensible aggregation), and the summed
  value is passed to `experimental_poisson_1d` exactly as-is; per that
  function's own convention (a node value `Q` produces a flux jump of
  `Q*dx`, confirmed in `tests/test_experimental_poisson_1d_convergence.py`).
  An explicit modeling choice, always stated here rather than left implicit.
- `conductivity` (float or `jax.Array`): scalar or per-face array of shape
  `(n_bins-1,)`, always caller-supplied. Jaxfne treats every conductivity
  value as uncalibrated, so this is a required input here too, the same as
  every other field-projection entry point.
- `n_bins` (int): depth-grid resolution. Keep below ~240: the layered rank
  truncation in `experimental_poisson_1d` (P-073); the residual status was
  checked through N=201.
- `z_min`, `z_max` (float, optional): depth range; default to the actual
  min/max `z` in `neuron_table`.

**Returns:** `(phi, residual, manifest)`: as `experimental_poisson_1d`, plus
`manifest["bin_edges"]` (the depth grid) and `manifest["neurons_per_bin"]`
(neuron count per bin, for transparency about the binning step; an empty
bin simply gets source value 0).

**Example:**
```python
model = jtfne.construct(cfg)  # a laminar_column-domain Configuration
sig = jtfne.simulate(model, duration_ms=50.0, dt_ms=0.5, seed=0)
rows = model.neuron_table()
sources_last_step = sig.sources[-1]  # (n_neurons,) time-slice

phi, residual, manifest = jtfne.fields.experimental_poisson_1d_from_neuron_table(
    rows, sources_last_step, conductivity=1.5, n_bins=20)
```

---

## From one column to MEG and EEG

One simulated column becomes a cortex in four steps (`jaxfne.fields.head`):

| Step | Function | Output |
|---|---|---|
| Column dipole | `column_dipole(source, positions, axis=2)` | $p(t) = \sum_i Q_i(t)\,(z_i - \bar z)$, `[T]`, relative units |
| Cortex | `folded_sphere_surface(n_columns, radius_m=0.068, fold_amplitude_m=0.009, fold_frequencies=(12, 16), max_polar_deg=110)` | positions and outward normals `[M, 3]` |
| Copies | `tile_column_dipoles(realizations, n_columns, key, in_phase=None, in_phase_realization=0)` | dipoles `[T, M]`, one realization and circular shift per copy; `in_phase` copies share one realization with zero shift |
| Sensors | `meg_sphere_leadfield(sensor_pos, sensor_ori, dipole_pos, dipole_ori)`, `eeg_sphere_leadfield(electrode_pos, dipole_pos, dipole_ori, conductivity_s_per_m=..., average_reference=True)` | leadfields `[S, M]` in T/(A·m) and V/(A·m) |

MEG uses the Sarvas (1987) sphere, which includes volume currents and gives zero field for radial
dipoles. EEG uses the homogeneous-sphere closed form of Frank (1952), one shell. Both take
positions in metres with the sphere centred at the origin. `sphere_sensor_cap` places sensors on a
cap, and `SphereForward(modality, W, model, units)` applies a leadfield and reports its model.
The dipole is in the source's relative units until multiplied by a declared scale in A·m.
A worked run with figures is in [MEG and EEG from one column](../../../guides/readout/meg_eeg_from_one_column.md).

```python
import jax
import jax.numpy as jnp
from jaxfne.fields import (column_dipole, folded_sphere_surface, tile_column_dipoles,
                           sphere_sensor_cap, meg_sphere_leadfield, eeg_sphere_leadfield)

p = column_dipole(signals.sources, model.params["positions"])          # one column, [T]
pos, nrm = folded_sphere_surface(1500)
dip, _, _ = tile_column_dipoles(jnp.stack([p / p.std()]), 1500, jax.random.PRNGKey(0))
dip = dip * 1e-9                                                         # declared: 1 nA·m RMS per column
sens, sens_n = sphere_sensor_cap(160, 0.12)
meg = dip @ meg_sphere_leadfield(sens, sens_n, pos, nrm).T               # tesla
elec, _ = sphere_sensor_cap(64, 0.09, 120.0)
eeg = dip @ eeg_sphere_leadfield(elec, pos, nrm, conductivity_s_per_m=0.33).T   # volt
```

### Line-source laminar LFP

`line_source_lfp(source, positions, contact_depths, dendrite_length, *, min_distance, electrode_xy=None, conductivity=1.0, axis=2)`
reads the same currents on a laminar electrode with two-compartment neurons in an infinite
homogeneous medium. Neuron $i$ emits $I_i$ at its soma and takes it back evenly along a straight
dendrite of signed length $L_i$ on the column axis:

$$
\phi_c = \frac{1}{4\pi\sigma}\sum_i I_i\left[\frac{1}{\sqrt{\rho_i^2 + (z_i - z_c)^2}}
- \frac{\operatorname{asinh}\frac{z_i + L_i - z_c}{\rho_i} - \operatorname{asinh}\frac{z_i - z_c}{\rho_i}}{L_i}\right]
$$

$\rho_i$ is the lateral distance to the electrode (default: the column centre), floored at
`min_distance`. Each neuron is current-balanced, so the far field is the dipole $-I_i L_i/2$; a
zero length is a closed field. Output `[T, C]` in the inputs' units.

```python
from jaxfne.fields import line_source_lfp

pos = model.params["positions"]
is_e = jnp.array([r["cell_type"] == "E" for r in model.neuron_table()])
length = jnp.where(is_e, -pos[:, 2], 0.0)          # apical dendrites reach z = 0; interneurons closed
lfp = line_source_lfp(signals.sources, pos, jnp.linspace(0, 1, 16), length, min_distance=0.02)
```

### Hybrid kernel LFP

`jaxfne.fields.kernel_lfp` computes the laminar LFP of a point-neuron network from passive
multicompartment cells (the hybrid scheme of Hagen et al. 2016). A cell is a vertical cable,
`cable_cell(sections)`, with compartments at depths $z$ (µm below the pia). A synapse injects
$I(t) = e^{-t/\tau_s}$ nA, split over compartments by membrane area within a depth range
(`synapse_weights_in_depth_range`), and the cable

$$
C_i \dot V_i = -g_{L,i} V_i + \sum_j g_{ij}(V_j - V_i) + w_i I(t)
$$

is solved exactly on the time grid (`passive_membrane_currents`). The transmembrane current of each
compartment is $i_{m,i} = \sum_j g_{ij}(V_j - V_i)$; it sums to zero over the cell. Spread along its
segment, it gives the potential at contact depth $z_c$ (`line_source_matrix`)

$$
\phi_c = \frac{1}{4\pi\sigma}\sum_k \frac{i_{m,k}}{L_k}
\left[\operatorname{asinh}\frac{z_{k,1} - z_c}{\rho} - \operatorname{asinh}\frac{z_{k,0} - z_c}{\rho}\right],
$$

averaged with equal weight over the lateral distances $\rho$ of the cells (for cells uniform in a
disk of radius $R$, the equal-area radii $\rho_k = R\sqrt{(k + 1/2)/n}$). `synapse_kernel` returns $H(z_c, t)$ in mV
for one synapse. With $\nu_X(t)$ the spike count of connection class $X$ scaled by its synapse
count and signed peak current, `kernel_lfp` returns $\phi(z_c, t) = \sum_X (\nu_X * H_X)(z_c, t)$.
Units are µm, ms, nA, µF/cm², Ω·cm², Ω·cm and S/m; every biophysical value is an argument.

```python
import numpy as np
from jaxfne.fields import cable_cell, kernel_lfp, synapse_kernel, synapse_weights_in_depth_range

cell = cable_cell([dict(z0=900, z1=880, diam=20, n=1, parent=-1),     # soma
                   dict(z0=880, z1=50, diam=3, n=16, parent=0)])      # apical dendrite to L1
w = synapse_weights_in_depth_range(cell, 50, 300)                     # synapses in L1-L2/3
h = synapse_kernel(cell, w, np.linspace(0, 1000, 16), tau_syn_ms=2.0, dt_ms=0.1, n_steps=300,
                   cm_uF_cm2=1.0, rm_ohm_cm2=20000.0, ra_ohm_cm=150.0,
                   radii_um=300 * np.sqrt((np.arange(30) + 0.5) / 30), sigma_S_m=0.3, min_distance_um=1.0)
counts = np.random.default_rng(0).poisson(2.0, size=(2000, 1)) * 0.5   # [T, 1] spikes x synapses x nA
lfp = kernel_lfp(counts.astype(np.float32), h[None].astype(np.float32))   # [T, 16] mV
```

The passive and geometric values in the example are illustrative.

Sources sum in phase within a coherence radius $R_c$ and with independent random phase between
patches. `coherence_patches(positions_um, coherence_radius_um)` assigns each source (one column of the
spike counts, at a lateral position) to a square patch of side $2R_c$, and
`coherence_limited_lfp_power(spike_counts, kernels, positions_um, coherence_radius_um)` returns the
expected power spectrum $\sum_q |\hat\phi_q(f)|^2$, with $\phi_q$ the `kernel_lfp` of patch $q$. $R_c$ at
the sheet's half span gives $|\hat\phi(f)|^2$ of the whole sheet; $R_c$ below half the source spacing
gives the sum of per-source powers.

A compartment's `area_factor` multiplies its membrane area while its diameter alone sets the axial
resistance, so one compartment can stand for every branch at its depth. `profile_cell(soma_z_um,
soma_diam_um, soma_length_um, branches)` builds such a cell from depth profiles: per bin, the membrane
area and an axial-equivalent diameter, for example Rall's $(\sum d^{3/2})^{2/3}$ over the branches
crossing the bin.

`jaxfne.fields.hagen2016_cells` holds these profiles for the morphologies of the Hagen et al. (2016)
hybrid-LFP model, reduced in 10 µm bins from the soma, and `hagen2016_cell(population,
target_bounds_um, merge=1)` returns the cell of one population (`L23E L23I L4E L4I L5E L5I L6E L6I`) in
a column with the given layer boundaries (pia, L1|L2/3, L2/3|L4, L4|L5, L5|L6, white matter, in µm).
Depth is mapped piecewise-linearly from Hagen's column, so the soma sits at its layer's midpoint and a
tuft that reaches L1 there reaches L1 in the target. The cell keeps the membrane area per depth and
the axial-equivalent diameter; the branching is dropped.

```python
from jaxfne.fields.hagen2016_cells import hagen2016_cell

cell = hagen2016_cell("L5E", [0, 130, 1200, 1470, 1700, 2000], merge=5)   # 50 µm compartments
```

`jaxfne.fields.hagen2016_cells` is loaded on explicit submodule import to keep top-level `jaxfne.fields` lightweight.

### 3D tilted probes and contact impedance

`jaxfne.fields.kernel_lfp` also provides 3D multi-shank/tilted probe geometry and a causal, differentiable RC electrode-amplifier voltage-divider filter:

| Name | Purpose |
|---|---|
| `ElectrodeProbe(name, positions_um, angle_deg=0.0, azimuth_deg=0.0, tip_um=(0.0, 0.0, 0.0), contact_impedance_mohm=0.0, shunt_capacitance_pf=0.0, input_impedance_mohm=1000.0)` | 3D recording geometry (`[n_contacts, 3]` in µm) and linear RC impedance parameters (`MΩ`, `pF`) |
| `make_dbc_probe(n_contacts=32, pitch_um=50.0, *, tip_z_um=1600.0, x_um=0.0, y_um=0.0, angle_deg=0.0, azimuth_deg=0.0, contact_impedance_mohm=0.5, shunt_capacitance_pf=15.0, input_impedance_mohm=1000.0, name="dbc_linear")` | Linear laminar probe extending upward from `(x_um, y_um, tip_z_um)` |
| `make_neuropixels_probe(n_contacts=32, row_pitch_um=20.0, col_pitch_um=32.0, stagger_um=16.0, *, tip_z_um=1600.0, x_um=0.0, y_um=0.0, angle_deg=0.0, azimuth_deg=0.0, contact_impedance_mohm=0.15, shunt_capacitance_pf=12.0, input_impedance_mohm=1000.0, name="neuropixels_staggered")` | Staggered 2-column high-density probe geometry |
| `line_source_matrix_3d(cell, probe, *, cell_xy_um, sigma_S_m, min_distance_um)` | 3D line-source potential matrix `[n_contacts, n_comp]` (mV/nA); reduces to `line_source_matrix` when vertical at `(0, 0)` |
| `probe_synapse_kernel(cell, syn_weights, probe, *, tau_syn_ms, dt_ms, n_steps, cm_uF_cm2, rm_ohm_cm2, ra_ohm_cm, cell_xy_um, sigma_S_m, min_distance_um)` | 3D probe LFP kernel `[n_contacts, n_steps]` (mV) for one 1 nA peak synapse |
| `apply_probe_impedance(signal, dt_ms, *, contact_impedance_mohm, shunt_capacitance_pf, input_impedance_mohm=1000.0, axis=-1)` | Causal, differentiable exponential-ZOH RC filter `H(ω) = G_DC / (1 + jωτ_eff)` via `jax.lax.scan`; reduces to `G_DC * signal` at `τ_eff == 0` |

## Boundary Conditions & Constraints

### Mean-Zero Constraint

The default boundary condition enforces zero-mean field solutions:

```
∫ φ(x) dx = 0  (for LFP/CSD)
```

This prevents DC offsets and preserves charge conservation.

### Neumann Boundary Condition

Open boundary (zero normal flux at edges):

```
dφ/dn = 0  (at domain boundary)
```

For isolated laminar columns away from edge effects.

### Dirichlet Boundary Condition

Fixed boundary potential (less common in tutorials).

---

## Validation & Diagnostics

### `validate_source_field_status(field_output=None, cfg_metadata=None, *, requested_modes=None) -> dict`

Check field output for numerical consistency (all inputs optional; a bare call reports defaults).

**Parameters:**
- `field_output` (FieldOutput): Computed field

**Returns:** Dictionary of validation results

**Checks:**
- Finite values (no NaN/Inf)
- Mean-zero properties
- Conservation properties (if applicable)

**Example:**
```python
status = jtfne.validate_source_field_status(field)
assert status["all_finite"]
```

### `validate_projection_invariants(*, sources, positions, kernel, source_proxy, phi_e_proxy, csd_proxy, lfp_proxy, mode="row_normalize") -> dict`

Check structural invariants of the laminar proxy projection (kernel
row-normalization, finiteness, shape consistency). See
[Validation API](../core/validation.md#validate_projection_invariants-sources-positions-kernel-source_proxy-phi_e_proxy-csd_proxy-lfp_proxy-moderow_normalize-dict)
for the full parameter list. All keyword-only, returns a `dict` of
pass/fail diagnostics.

**Example:**
```python
report = jtfne.validate_projection_invariants(
    sources=sources, positions=positions, kernel=kernel,
    source_proxy=source_proxy, phi_e_proxy=phi_e_proxy,
    csd_proxy=csd_proxy, lfp_proxy=lfp_proxy,
)
```

### `compute_conservation_proxy_diagnostics(*, source=None, phi_e=None, csd=None, lfp=None, field_solution=None, source_calibration_status="uncalibrated_izhikevich_native_current", field_solver_status="linear_solver", field_claim_level="proxy_readout") -> dict`

Compute conservation-inspired diagnostics (keyword-only; pass `source=` and/or `field_solution=`; positional arguments are not accepted).

**Parameters (all keyword-only, all optional):**
- `source` (jax.Array): Source signals [time, locations]
- `field_solution` (FieldOutput): Field output (alternative to passing arrays directly)

**Returns:** Dictionary of diagnostic metrics

**Metrics (selection; the report carries status, norms, and residuals):**
- `"diagnostic_status"`: `proxy` on the solver-free path
- `"source_norm_l1"`, `"source_norm_l2"`, `"source_abs_mean"`: source magnitudes
- `"lfp_abs_mean"`, `"csd_abs_mean"`: field-proxy magnitudes
- `"source_conservation_proxy_residual"`: conservation residual proxy

**Example:**
```python
diag = jtfne.compute_conservation_proxy_diagnostics(source=sources, field_solution=field)
print(f"Source L1: {diag['source_norm_l1']:.3f} [{diag['diagnostic_status']}]")
```

---

## Mathematical Form

$$\phi_{\mathrm{proxy}}(t,c) = \sum_{n=1}^{N} W_{cn} S_n(t)$$

**Default (`mode="density_preserving"`):** $W_{cn} = \exp(-\|z_c - z_n\|^2 / 2\sigma^2)$; preserves source density.

**Optional (`mode="row_normalize"`):** row-stochastic $W$ with $\sum_n W_{cn} = 1$ for all contacts $c$.

$$\mathrm{CSD}_{\mathrm{proxy}}(t,c) = -\frac{\phi_{\mathrm{proxy}}(t,c+1) - 2\phi_{\mathrm{proxy}}(t,c) + \phi_{\mathrm{proxy}}(t,c-1)}{(\Delta z)^2}$$

Spacing `Δz` is relative contact-depth spacing. Boundaries use edge
padding; input is `phi_e_proxy`, output is relative
`csd_proxy`.

---

## Proxy Scope & Limitations

⚠️ **All field computations are proxy approximations:**

- **No full PDE solve:** no coupled Maxwell/Poisson equations
- **No 3D conductivity:** Anatomy is declared metadata; no solver runs on it
- **No extracellular detail:** Simplified layer-to-layer projections
- **Proxy LFP/CSD:** Spatial convolution only
- **Sign convention:** Positive CSD = extracellular current source (outward transmembrane current); negative CSD = extracellular current sink (inward transmembrane current). `csd_proxy = -d²φ/dz²` along the depth axis.
- **Field model status:** `"proxy_readout"` (relative amplitude)

**Use for:**
- Tutorial visualization
- Relative amplitude comparison
- Spatial pattern exploration
- Prototype validation

**Not suitable for:**
- Quantitative comparison with real recordings
- Source localization statements
- Biophysical parameter fitting

---

## JSON Serialization

All field outputs must be JSON-safe with `allow_nan=False`:

```python
import json
from jaxfne.io import json_safe

json.dumps(json_safe(field_output.diagnostics), allow_nan=False)
```

Outputs with NaN or Inf fail serialization and must be diagnosed.

## See also

- [Probe Operators](probes.md): Readout operators using field outputs
- [Computation Basis](../../../theory/computation_basis.md): TFNE architecture overview
- [API reference](../index.md)
