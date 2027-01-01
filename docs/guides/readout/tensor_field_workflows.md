# Tensor-field workflows

Turn simulated neural activity into **depth-resolved readouts**: LFP-proxy,
CSD-proxy, EEG/MEG proxies, and bundled manifests, in a few defined stages.

```
Emitter/Network → Source tensors → Field operators → Probe readouts → Output bundles
```

## Pipeline overview

### 1. Emitter outputs

Start with spike or voltage outputs from:

- jaxfne Izhikevich emitters
- Jaxley-style neuron/network models
- Custom JAX arrays (organized as [time, neurons] or [time, neurons, features])

### 2. Source tensors

Organize emitter outputs into spatially localized currents:

- **Source projection:** Map emitter states to physical/proxy current
- **Spatial support:** Declare layer/depth assignments for proxy or physical forward operators (`SphereForward` EEG/MEG, `experimental_poisson_1d`, `line_source_lfp`, `kernel_lfp`, ephaptic disc/planar operators, and `CalibrationTransform` in `0.5.19+`)
- **Metadata:** Track source origin (emitter type, calibration status)

### 3. Field operators

Compute extracellular potentials and derived quantities:

- **LFP-proxy:** Average extracellular potential at contact depths
- **CSD-proxy:** Current-source density (second spatial derivative)
- **Geometry:** Laminar contact depths or custom field geometry

### 4. Probe readouts

Extract multimodal outputs:

- **SPK:** Spike times or spike matrix
- **Vm:** Membrane voltage or emitter state
- **Source:** Source tensor (projection or base)
- **LFP-proxy, CSD-proxy:** Field quantities
- **EEG-proxy, MEG-proxy:** Linear projections (toy or declared)
- **EMM-proxy:** Normalized activity cost

### 5. Output bundles

Serialize workflows as JSON-safe manifests:

- **Data arrays:** Readouts, signals, field outputs
- **Metadata:** Operator status, units, assumptions
- **Receipts:** Run ID, seed, execution time, validation flags
- **Validation:** JSON encoding enforces strict serialization (no NaN/Inf by default)

## Example: Single neuron multimodal

```python
import jaxfne as jtfne

# Configure
cfg = (
    jtfne.configuration()
    .network(n=1)
    .emitter(family="izhikevich")
    .field()
    .probe(name="single_neuron", modes=["spikes", "V_m", "source"])
)

# Build
model = jtfne.construct(cfg)

# Simulate
signals = model.simulate(jtfne.simulation(duration_ms=100.0, dt_ms=0.1))

# Readouts
readouts = model.compute_readout(signals, [
    jtfne.readout_spec("spike_count", "spike_count"),
    jtfne.readout_spec("voltage_mean", "mean_V_m"),
])

# Manifest
manifest = model.manifest(signals, readouts)
```

## Mathematical notation

The source-to-field-to-probe pipeline uses standardized operator notation:

### Source tensor construction

$$\mathbf{S}(t) \in \mathbb{R}^{T \times N} \quad \text{or} \quad \mathbf{S}(t,\ell) \in \mathbb{R}^{T \times N \times L}$$

Source tensor from emitter: $T$ time steps, $N$ neurons, optional $L$ layers/depths.

### Source-to-field proxy projection

$$\phi_{\mathrm{proxy}}(t,c) = \sum_{n=1}^{N} W_{cn} S_n(t)$$

Potential at contact $c$ via kernel $W$. **Package default:** `density_preserving`
(raw Gaussian; no row sum constraint). **Opt-in:** `row_normalize` enforces:

$$\sum_{n=1}^{N} W_{cn} = 1 \quad \forall c$$

Declarative projection-based computation; PDE solving deferred to physical solver path.

### Gaussian kernel (density-preserving default)

$$W_{cn} = \exp\left(-\frac{\|z_c - z_n\|^2}{2\sigma^2}\right)$$

### Row-normalized variant (explicit `mode="row_normalize"`)

$$W_{cn} = \frac{\exp\left(-\frac{\|z_c - z_n\|^2}{2\sigma^2}\right)}{\sum_{k=1}^{N} \exp\left(-\frac{\|z_c - z_k\|^2}{2\sigma^2}\right)}$$

### Field-to-probe readout (generic operator form)

$$Y_j(t) = \mathcal{O}_j[\phi_{\mathrm{proxy}}, \mathbf{S}, \ldots](t)$$

Generic probe operator $\mathcal{O}_j$ applies to field potential, source, or both.

### JSON-safe report sidecar

$$\mathcal{R} = \{\mathrm{field\_solver\_status}, \mathrm{gauge}, \mathrm{boundary\_condition}, \mathrm{csd\_sign\_convention}, \ldots\}$$

Report declares solver path (proxy vs. physical), convergence status, and statement constraints.

---

## Field/proxy diagnostics

jaxfne separates proxy readout paths from physical solver paths with field diagnostics:

### Proxy readout path

Laminar proxy operators map source tensors to contacts without solving a PDE:

- **Source-balance:** Deferred to physical solver path (proxy mode omits PDE validation)
- **Gauge:** Declared metadata only
- **Boundary condition:** Declared metadata only
- **Physical amplitude status:** False by default

### Physical solver path

Future versions will support full PDE solvers with these diagnostics:

- **Source-balance:** Integrated source vs boundary flux residual
- **Gauge:** Mean-zero residual checking
- **Boundary condition:** Flux residual validation
- **Manufactured residual:** PDE solver convergence metric

### Using diagnostics

```python
from jaxfne.validation import (
    make_field_operator_status,
    make_source_balance_diagnostic,
    make_gauge_diagnostic,
)

# Declare proxy path
operator = make_field_operator_status(operator_path="proxy")
# → field_solver_status: "linear_solver"

# Declare physical_candidate path
operator = make_field_operator_status(operator_path="physical_candidate")
# → field_solver_status: "physical_field_solver_candidate"
```

All diagnostics keep `physical_amplitude_calibrated: false`. Physical amplitude claims require separate calibration and validation evidence.

## Local and global summaries

Circuit-level workflows can produce:

- **Local summaries:** Per-layer or per-region spike rates, LFP power
- **Global summaries:** Whole-network activity, cross-layer synchronization
- **Traveling-wave summaries:** (Reserved) Spatiotemporal dynamics across layers/regions

See tutorials for examples.

## Interactive atlas (dark)

Dark-theme Plotly panels from the single-neuron example's scale (100 ms, dt 0.1 ms, seed 0): [Circuit schematic](https://hnxj.github.io/jaxfne/figures/single_neuron/schema.html) · [Network 3D](https://hnxj.github.io/jaxfne/figures/single_neuron/network_3d.html) · [Spike raster](https://hnxj.github.io/jaxfne/figures/single_neuron/raster.html) · [LFP proxy](https://hnxj.github.io/jaxfne/figures/single_neuron/lfp.html) · [Oscillatory response](https://hnxj.github.io/jaxfne/figures/single_neuron/oscillatory.html)

Regenerate: `python scripts/generate_doc_page_atlases.py --slug single_neuron`.

## Next steps

- **[Tutorials](../../tutorials/index.md)** for progressively detailed workflows
- **[Calibration](../state/calibration.md)** for preparing outputs for empirical validation
- **[Jaxley interoperability](../interop/jaxley_interop.md)** for using Jaxley models as sources
