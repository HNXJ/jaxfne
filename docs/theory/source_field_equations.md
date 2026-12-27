# Source and Field Equations

## Purpose

Canonical source/field equations and manifest mappings. See [Mathematical Glossary Flow](mathematical_glossary_flow.md) for format.

---

## Source Bookkeeping and Calibration

### Definition: Source Density

The source density $q(x,t)$ is the uncalibrated relative source proxy at position $x$ and time $t$:

$$q(x,t) = P_s[z(t), I(t), \chi(x)]$$

Computationally, $q$ is an uncalibrated relative trans-membrane source proxy that provides the boundary condition for the field approximation (proxy $\neq$ calibrated physical quantity, $Q \neq I_{\rm syn}$).

### Source Modes (Mutually Exclusive)

A jaxfne model declares **exactly one** source mode per simulation run. All others are inactive.

| Mode | Equation | Status | Implementation |
|------|----------|--------|-----------------|
| **total_membrane_current** | $q = I_\mathrm{mem}(z, t)$ | Reserved (reserved) | Not active |
| **decomposed_cap_ion_syn** | $q = I_\mathrm{cap} + I_\mathrm{ion} + I_\mathrm{syn}$ | Reserved (reserved) | Not active |
| **proxy_no_field_solve** | $q = \text{declared proxy} \approx I_\mathrm{model}$ | **Active (current default)** | `jaxfne.fields.project_laminar_sources()` |
| (none declared) | Signals.sources = None | Allowed (no source) | Field=None, no readouts |

**Rule:** Declare source_projection_mode and source_calibration_status in Manifest. If both are None, Signals.sources remains None.

### Current Default: proxy_no_field_solve

The active mode is:

```
source_projection_mode = "proxy_no_field_solve"
source_calibration_status = "uncalibrated_izhikevich_native_current"
```

**What this means:**
- $q$ is computed as `Q_t = s_scale * (I_native + g_spk * s)` (`g_spk = 20.0`, `jaxfne.emitters._source_proxy_from_components`), where `I_native` sums external drive, recurrent synaptic current, and stochastic noise and `g_spk * s` adds the scaled spike impulse, so `S` maps `(X, input) -> Q` with no transmembrane current balance
- $q$ lacks validation against empirical synaptic or ionic current (calibration status: uncalibrated)
- $q$ is spatial proxy: neuron position (in laminar_source_geometry) → spatial contact coupling
- Field computation is deferred (field_solver_status = "linear_solver")
- The CSD proxy is the negative second depth derivative of the potential proxy, $-\partial^2 \phi_e/\partial z^2$
  (three-point stencil, no conductivity; `jaxfne.fields.proxy.csd_tensor`). Under the declared field equation
  with uniform $\sigma_e$ the true CSD equals $q$, so the proxy estimates $q/\sigma_e$ along depth

### Uncalibrated Readouts from Q vs Separate Kernel LFP

- **LFP, CSD, and EEG/MEG readouts from $Q$:** LFP (`jaxfne.fields.proxy`), CSD, and EEG/MEG readouts computed from $Q$ are uncalibrated proxies. In `jaxfne/fields/head.py`, `column_dipole` and `signals_dipole` reduce $Q$ along the column axis, and `meg_sphere_leadfield` (Sarvas 1987) and `eeg_sphere_leadfield` (homogeneous sphere, Frank 1952) apply textbook sphere leadfields to $Q$ (`SphereForward.report()` sets `physical_amplitude_calibrated = False`).
- **Kernel LFP (`jaxfne/fields/kernel_lfp.py`):** `kernel_lfp` and `synapse_kernel` implement a separate `spikes -> kernel` factorization outside `S -> Q -> F`. Presynaptic spike counts convolve with causal line-source LFP kernels built from passive-cable transmembrane currents that sum to zero over the cell (`passive_membrane_currents`, verified in `tests/test_kernel_lfp.py`), bypassing $Q$.

**Code example:**
```python
cfg = (
    jtfne.configuration()
    .emitter(family="izhikevich", preset="cortical_eig")
    .field(
        domain="laminar_column",
        conductivity="proxy",
        boundary="mean_zero_neumann",  # metadata-only
        gauge="mean_zero",  # metadata-only
    )
)

# In the Manifest:
manifest = model.manifest(signals, readouts)
print(manifest["source_calibration_status"])  # → "uncalibrated_izhikevich_native_current"
print(manifest["source_projection_mode"])  # → "proxy_no_field_solve"
print(manifest["field_solver_status"])  # → "linear_solver"
```

---

## Forbidden Pattern: Synaptic Double-Counting

**Critical rule: A source declaration must count synaptic current exactly once.**

### The Pattern (FORBIDDEN)

```
FORBIDDEN:
q(x,t) = χ(x) · (I_cap(t) + I_ion(t) + I_syn(t)) + q_syn_extra(t)
         ↑ Single source (membrane current)         ↑ Extra synaptic term
         
Result: I_syn is counted twice (once in total membrane, once in q_syn_extra)
```

**Why it's forbidden:**
- Current conservation: q must count each transmembrane current exactly once (the volume integral of q is zero)
- Gauge invariance breaks: mean-zero gauge cannot hold if synaptic current is duplicated
- Probe readout corruption: CSD, LFP, and EMM metrics become nonphysical

### The Pattern (ALLOWED)

**Option A: Single membrane-current source**
```
ALLOWED:
q(x,t) = χ(x) · (I_cap(t) + I_ion(t) + I_syn(t))
         Single transmembrane source, all components included once
```

**Option B: Decomposed sources (reserved source mode)**
```
ALLOWED (declared reserved):
q_cap(x,t) = χ(x) · I_cap(t)
q_ion(x,t) = χ(x) · I_ion(t)
q_syn(x,t) = χ(x) · I_syn(t)
→ Keep separate in Signals, sum only at field boundary
→ Requires explicit source_decomposition rule
```

**Option C: Proxy current (current default)**
```
ALLOWED (active):
q_proxy(x,t) = χ(x) · (I_Iz(t) + I_spike_impulse(t))
              ↑ Izhikevich model current (preserved as-is)
              ↑ Spike impulse proxy (20× gain, derived)
→ Single proxy source, no decomposition
→ source_calibration_status: "uncalibrated_izhikevich_native_current"
```

### How to Audit Your Code

Before releasing a model:

```python
# Check manifest:
manifest = model.manifest(signals, readouts)
source_cal = manifest.get("source_calibration_status")
source_mode = manifest.get("source_projection_mode")
source_decomp = manifest.get("source_decomposition", "unknown")

# Assertion:
assert source_cal in [
    "uncalibrated_izhikevich_native_current",
    "uncalibrated_hh_model_current",
    "uncalibrated_jaxley_voltage_proxy",
    None,  # no source declared
], f"Unexpected source_calibration_status: {source_cal}"

# Check: if source_decomposition is "decomposed_cap_ion_syn", 
# ensure Signals.sources has shape [n_time, n_neurons, 3] (cap, ion, syn channels)
if source_decomp == "decomposed_cap_ion_syn":
    assert signals.sources.shape[-1] == 3, "Expected 3 source channels (cap, ion, syn)"
```

---

## Field Metadata and Statement Boundaries

### Field Solver Status

The **field_solver_status** field in Manifest declares whether the field PDE is solved or proxy-only.

| Status | Solver | φ_e | Current | CSD | Statement |
|--------|--------|-----|---------|-----|-------|
| `linear_solver` | **None** | Proxy | Proxy | **Proxy** | Computational scaffold; no physical conductivity statement |
| `specified_reserved_solver` | **Reserved** | To be solved | To be solved | **Solved** | Reserved; status yet |

**Current default:**
```
field_solver_status = "linear_solver"
```

**What it means:**
- The field equation $\nabla \cdot (-\sigma_e \nabla \phi_e) = q$ is **declared for reference; forward-field computation uses laminar-proxy approximation**
- $\phi_e$, $\mathbf{J}_e$, and $\mathrm{CSD}$ are computed from $q$ using laminar-proxy kernels (proxy approximation rather than a full PDE solve or conductivity calibration)
- Boundary conditions and gauge are metadata-only (informational, separate from proxy computation)
- CSD sign convention is declared: positive = extracellular source (current flowing outward)

### Boundary Conditions and Gauge (Metadata-Only)

```python
cfg = jtfne.configuration()
    .field(
        domain="laminar_column",
        conductivity="proxy",
        boundary="mean_zero_neumann",  ← Metadata field
        gauge="mean_zero",              ← Metadata field
    )
```

These are stored in Manifest but do **not** affect simulation:

```
boundary_condition: Specifies Neumann (zero-flux) condition (reserved solver regime)
gauge: Specifies mean-zero constraint (reserved solver regime)
```

**Future:** when a field solver is added:
- boundary_condition will be enforced during PDE solve
- gauge will be applied to enforce $\int \phi_e \, dx = 0$ (mean-zero potential)

**Code example (current):**
```python
manifest = model.manifest(signals, readouts)
print(manifest["field_solver_status"])  # → "linear_solver"
print(manifest["boundary_condition"])  # → "mean_zero_neumann"
print(manifest["gauge"])  # → "mean_zero"

# These fields are informational only.
# They document intended reserved behavior.
```

### CSD Sign Convention

The current jaxfne convention:

$$\mathrm{CSD}(x,t) = \nabla \cdot \mathbf{J}_e(x,t) = -\nabla \cdot (\sigma_e \nabla \phi_e)$$

**Sign convention in jaxfne:**
- **Positive CSD** = extracellular current diverging (flowing outward) = current source = outward transmembrane current
- **Negative CSD** = extracellular current converging (flowing inward) = current sink = inward transmembrane current

**Declared in Manifest:**
```python
manifest = model.manifest(signals, readouts)
print(manifest.get("csd_sign_convention"))  # → "positive_equals_extracellular_source"
```

**Check** the CSD sign convention against external data; conventions differ across literature.

---

## Calibration Labels and Constraints

### Source Calibration Status

The **source_calibration_status** field documents the empirical grounding of the source model.

| Status | Meaning | Biological Statement | Allowed? |
|--------|---------|------------------|----------|
| `uncalibrated_izhikevich_native_current` | Izhikevich model-current proxy | Relative; computational scaffold | ✓ default |
| `uncalibrated_hh_model_current` | Hodgkin-Huxley model current, lacks empirical validation | None; computational scaffold | ✓ Reserved |
| `uncalibrated_jaxley_voltage_proxy` | Voltage trace proxy from external emitter, no empirical validation | None; computational scaffold | ✓ bridge |
| `calibrated_*` | Validated against empirical current/field data | Conditional; requires methods section & receipt | ✗ reserved |

**Current constraint:**
```
physical_amplitude_calibrated = False
```

This immutable field means:
- Readout values are NOT in physical units (no pA, mV, μA/mm³ claims)
- Voltage and current are computational proxies
- CSD and LFP are readout proxies (derived from proxy source + proxy field)
- Biological interpretation requires separate calibration and validation

---

## Mapping Equations to Implementation

### From Emitter Dynamics to Source Projection

**Equation chain:**

$$z(t) \xrightarrow{\text{Emitter}} \text{state} \xrightarrow{\text{Model current}} I(t) \xrightarrow{\text{Source projection}} q(x,t) \xrightarrow{\text{Readout}} \mathrm{CSD}(x,t)$$

**Implementation mapping:**

| Equation | Code Location | Manifest Field | Signals Field |
|----------|----------------|-----------------|----------------|
| $\frac{dz}{dt} = F_\theta(z, u, t)$ | `jaxfne.emitters.simulate_eig_izhikevich()` | `emitter_family`, `emitter_preset` | — |
| $I(t) = I_\mathrm{Iz}(z, \theta)$ | `jaxfne.emitters.simulate_eig_izhikevich()` internal | — | — |
| $q(x,t) = P_s[I(t), \chi(x)]$ | `jaxfne.fields.project_laminar_sources()` | `source_projection_mode`, `source_calibration_status` | `Signals.sources` |
| $\mathrm{CSD}_\mathrm{proxy} = -\partial^2 \phi_e / \partial z^2$ | `jaxfne.fields.proxy.csd_tensor()` (called by `project_laminar_sources()`) | `field_solver_status` | `Signals.field.csd` |

### Manifest Fields (Complete List)

**Source declaration:**
```python
manifest["source_calibration_status"]    # E.g. "uncalibrated_izhikevich_native_current"
manifest["source_projection_mode"]       # E.g. "proxy_no_field_solve"
manifest["source_decomposition"]         # E.g. "proxy_voltage_trace_not_current" (if applicable)
manifest["source_model"]                 # Struct: {"izhikevich_model_current_plus_spike_impulse_proxy": {...}}
```

**Field declaration:**
```python
manifest["field_solver_status"]          # E.g. "linear_solver"
manifest["field_scope_level"]            # E.g. "proxy_readout"
manifest["boundary_condition"]           # E.g. "mean_zero_neumann"
manifest["gauge"]                        # E.g. "mean_zero"
manifest["conductivity_status"]          # E.g. "proxy" (not "calibrated_physical")
```

**Validation gates (immutable):**
```python
manifest["physical_amplitude_calibrated"]  # Always False
manifest["claim_level"]                    # "computational_scaffold" family
```

The historical keys `amplitude_status`, `scope_status`, and `run_status`
were never written by any manifest builder and have been retired from this
document; the single immutable amplitude gate is
`physical_amplitude_calibrated=False`.

### Readout Result Fields

`compute_readout()` returns a list of `ReadoutResult` objects, one per spec:

```python
readouts = model.compute_readout(signals, [
    jtfne.readout_spec("spikes", "spike_rate_hz"),
    jtfne.readout_spec("source", "source_abs_mean"),
    jtfne.readout_spec("csd", "csd_abs_mean"),
])

# Each ReadoutResult includes:
# - result.spec_name (e.g., "spikes")
# - result.metric (e.g., "spike_rate_hz")
# - result.value (float or None)
# - result.status ("computed", "no_field", "missing_sources", "empty_time_window", "unknown_metric")
# - result.claim_level, result.physical_amplitude_calibrated (always False), result.metadata
```

---

## Minimal Code Example: Tracing Equations

### Example 1: Izhikevich → Source → CSD (Current Default)

```python
import jaxfne as jtfne

# Configuration declares source and field modes
cfg = (
    jtfne.configuration()
    .network(name="V1_proxy", kind="cortical_column", n=100)
    .emitter(family="izhikevich", preset="cortical_eig")
    .field(
        domain="laminar_column",
        conductivity="proxy",
        boundary="mean_zero_neumann",
        gauge="mean_zero",
    )
    .probe(name="laminar_probe", modes=["spikes", "source", "CSD"])
)

model = jtfne.construct(cfg)

sim = jtfne.simulation(
    duration_ms=100.0,
    dt_ms=0.1,
    record_sources=True,
    record_fields=True,
)

# Simulate
signals = model.simulate(sim)

# Check source declaration
manifest = model.manifest(signals, [])
print(f"Source calibration: {manifest['source_calibration_status']}")
# → "uncalibrated_izhikevich_native_current"

print(f"Field solver: {manifest['field_solver_status']}")
# → "linear_solver"

print(f"CSD sign convention: {manifest['csd_sign_convention']}")
# → "positive_equals_extracellular_source"

# Signals.sources [T, N] = Izhikevich model current + spike impulse
# Signals.field.csd [T, N] = -d²phi_e/dz² (proxy, no conductivity)
```

### Example 2: Jaxley Voltage Proxy → Source → LFP

```python
import jaxfne as jtfne

# External voltage trace (e.g., from Jaxley simulation)
voltage_trace = jnp.ones((1000, 100))  # [time, neurons]

# Convert to jaxfne Signals via bridge
from jaxfne.bridges import jaxley_trace_to_signals, JaxleyTraceSpec

spec = JaxleyTraceSpec(
    layout="time_by_unit",
    dt_ms=0.025,
    spike_threshold=0.0,
)

signals = jaxley_trace_to_signals(
    voltage_trace,
    spec=spec,
    source=None,  # Use voltage proxy
)

# Check source declaration (from bridge)
print(f"Source calibration: {signals.metadata.get('source_calibration_status')}")
# → "uncalibrated_jaxley_voltage_proxy"

print(f"Physical amplitude calibrated: {signals.metadata.get('physical_amplitude_calibrated')}")
# → False

# Signals.sources [T, N] = voltage proxy (no field computation)
# Signals.field = None (no field in bridge; computed downstream if needed)
```

---

## Proxy vs. Conservation-Closed Multicompartment Forward LFP and Dispersion Decomposition

`jaxfne` exposes two mathematically distinct forward-field paths. Mixing their assumptions causes unphysical monopole tails or misattributed cross-spectral power.

| Operator path | Module | Current balance | Far-field scaling | Calibration status |
|---|---|---|---|---|
| **Relative synaptic-current proxy** (`proxy_no_field_solve`) | `jaxfne.fields.proxy` | Unclosed ($\sum_i q_i(t) \neq 0$ in general) | Monopolar ($\propto r^{-1}$) if residual monopole is nonzero | `physical_amplitude_calibrated = False` |
| **Passive Rall-cable line-source LFP** | `jaxfne.fields.kernel_lfp` (`passive_membrane_currents`, `line_source_matrix`, `synapse_kernel`, `kernel_lfp`) | Kirchhoff-closed ($\sum_k i_{m,k}(t) = 0$ per cell) | Dipolar ($\propto r^{-2}$) along the probe axis | Explicit biophysical units ($\mu\mathrm{m}, \mathrm{ms}, \mathrm{nA}, \mathrm{S/m}, \mathrm{mV}$) |
| **Kirchhoff planar slab projection** | `jaxfne.fields.ephaptic.kirchhoff_planar_source_matrix` | Kirchhoff-closed row-wise ($\|\sum_p w_{r,p}\| \le \tau \sum_p \|w_{r,p}\|$) | Dipolar / multipolar (no net planar monopole) | Fail-closed validation (`ValueError` eager, `NaN` traced) |

### 1. Why single-compartment proxies differ from conservation-closed LFP

The default proxy path computes

$$Q_t = s_{\mathrm{scale}}\,(I_{\mathrm{model}} + g_{\mathrm{spk}}\,s),$$

where $I_{\mathrm{model}}$ is the summed input current (`I_native` in the code). There is no return compartment carrying the balancing axial current, so the net source sum $M(t) = \sum_i Q_i(t)$ is generally nonzero. At distance $r$ much larger than the column thickness, a nonzero monopole decays as $r^{-1}$. In contrast, a passive multicompartment cable satisfies

$$C_i \frac{dV_i}{dt} = -g_{L,i} V_i + \sum_j g_{ij}(V_j - V_i) + I_i(t), \qquad i_{m,i} = \sum_j g_{ij}(V_j - V_i),$$

so internal axial currents cancel identically over the cell: $\sum_k i_{m,k}(t) = 0$. Consequently, the monopole moment vanishes and the leading far-field contribution along the probe axis is dipolar ($\propto r^{-2}$).

### 2. Dispersion-decomposition identity for heterogeneous transfer operators

Given population-indexed complex transfer operators $K_{q,m}(c, \omega)$ (channels $c$, frequency $\omega$, cells $m = 1,\dots,M$ in population $q$) and complex source spectra $I_{k,q,m}(\omega)$ across tapers $k = 1,\dots,K_t$, write each cell's transfer operator as its population mean plus spatial fluctuation:

$$K_{q,m}(c, \omega) = \bar{K}_q(c, \omega) + \delta K_{q,m}(c, \omega), \qquad \bar{K}_q = \frac{1}{M}\sum_{m=1}^M K_{q,m}, \qquad \sum_{m=1}^M \delta K_{q,m} = 0.$$

The population pair cross-spectral power decomposes exactly (`jaxfne.analysis.field_spectral.decompose_population_pair_cross_spectra`) into:

$$P_{\mathrm{pair}} = P_{\mathrm{coh}} + P_{\mathrm{disp}}, \qquad P_{\mathrm{coh}} = \operatorname{Re}\!\left(\bar{K}_q \bar{K}_p^*\,S_{qp}\right), \qquad P_{\mathrm{disp}} = P_{\mathrm{pair}} - P_{\mathrm{coh}},$$

where $S_{qp}$ is the cross-spectrum of the population-summed currents $I_{\mathrm{sum},q} = \sum_m I_{q,m}$.

For **incoherent (uncorrelated) uniform-power sources** with $\mathbb{E}[I_m I_n^*] = \delta_{mn} S(\omega)$ within a population, the cross-terms between distinct cells vanish, and the identity specializes to the exact variance decomposition:

$$P_{\mathrm{inc}}(c, \omega) = S(\omega) \sum_{m=1}^M \lvert K_m(c, \omega)\rvert^2 = \underbrace{M\,S(\omega)\,\lvert \bar{K}(c, \omega)\rvert^2}_{P_{\mathrm{coh}}} + \underbrace{S(\omega) \sum_{m=1}^M \lvert K_m(c, \omega) - \bar{K}(c, \omega)\rvert^2}_{P_{\mathrm{disp}}}.$$

In particular, $P_{\mathrm{disp}} \ge 0$ vanishes if and only if $K_m(c, \omega)$ is spatially uniform across cells; when cells share the same summed drive but sit at distinct depths or lateral radii, $P_{\mathrm{disp}}$ quantifies the extra extracellular power created purely by spatial transfer dispersion. Machine-precision closure tests live in `tests/test_kirchhoff_lfp_dispersion_closure.py`.

---

## Audit Checklist

Before releasing a model, verify:

- [ ] Source calibration status is declared and one of: uncalibrated_izhikevich_native_current, uncalibrated_hh_model_current, uncalibrated_jaxley_voltage_proxy, or None
- [ ] Source projection mode is declared (if source_calibration_status is not None)
- [ ] Field solver status is declared and is either "linear_solver" or a reserved solver name
- [ ] Boundary condition and gauge are documented (metadata-only)
- [ ] CSD sign convention is documented: positive = extracellular source (current flowing outward)
- [ ] physical_amplitude_calibrated is False
- [ ] No forbidden synaptic double-counting pattern in source computation
- [ ] Manifest JSON is NaN/Inf-free and JSON-safe

---

## See Also

- [Mathematical Glossary Flow](mathematical_glossary_flow.md): Formal equations, term glossaries, bridge terms, statement boundaries
- [Probe Operators](../guides/readout/probe_operators.md): Readout modalities (SPK, Vm, source, LFP, CSD, EEG, MEG, EMM)
- [Output Bundles](../guides/readout/output_bundles.md): Manifest and report schema
- [Scope and Limitations](../reference/project/limitations_and_future_plans.md): statement boundaries and scope
- [Computation Basis](computation_basis.md): Per-stage source/field/probe semantics and rule boundaries
