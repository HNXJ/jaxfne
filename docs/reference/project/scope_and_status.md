# Scope & status

Every jaxfne output is one of two kinds:

- **Relative**: a value computed by the simulator, meaningful for comparison
  within and across runs. This is the default for every signal, readout, and
  amplitude jaxfne produces.
- **Absolute**: a value tied to real-world physical units through an explicit
  calibration step you supply. jaxfne never produces Absolute values on its own.

## What jaxfne is

JaxFNE is a Python package for biophysical source-field modeling. It couples
neural activity and biophysical state with plasticity, geometry, and population-
and field-scale dynamics, and each of these can be changed within one model.
Detail is an explicit modeling choice.

At the level of specification and readout:

$$
\text{Model} = \mathrm{JaxFNE}(\text{specification}, \text{dynamics},
\text{biophysical state}, \text{plasticity}, \text{geometry})
$$

$$
\text{Signal} = \mathrm{Probe}(\text{source}, \text{modality}, \text{geometry})
$$

**Principal capabilities (what the package is for):**

1. **Flexible biophysical state**: $H$/RBS/RBD coordinates for ionic, energetic,
   synaptic, modulatory, or other declared biophysical dependencies without a new
   simulator architecture per question.
2. **Source to field to observation**: neural dynamics → sources → fields →
   probes (spikes, population signals, LFP-like proxies; calibrated EEG/MEG-style
   modalities only with an explicit forward model and calibration receipt).
3. **Models that can develop**: JDNA generative construction is supported;
   runtime evolution and structural development are **planned** and not claimed
   as shipped unless documented with tests and receipts.

In practice: configure a circuit, simulate spikes and membrane traces, extract
field readouts. The shipped path uses a reduced laminar
population scaffold; detailed emitters and interoperability bridges are
supported where the API defines them. JAX is the execution
substrate, rather than a scientific claim.

**Modeling scope (researcher-directed and AI-assisted workflows):** JaxFNE
provides the execution, readout, objective, and manifest substrate for
researcher-directed and automated or AI-assisted model construction,
falsifiable data comparison, and constrained mechanistic revision along the
tested chain:

$$
\text{assumptions \& units} \longrightarrow \text{simulate} \longrightarrow \text{spikes / population / field proxies} \longrightarrow \text{data comparison, uncertainty \& residuals} \longrightarrow \text{constrained revision}
$$

JaxFNE does not independently validate an empirical hypothesis and does not
ship an autonomous research agent. Downstream scientific applications (such as
`JaxFNE-Research`, formerly `Jomission`) are external projects rather than built-in package workflows.

## Architecture and separation of concerns

JaxFNE separates its public modeling interface from its internal verification and archival provenance layers so researchers interact with a clean, consistent toolbox:

- **Public modeling and observation surface:** The `jaxfne` Python API (`Configuration`, `construct`, `simulate`, `Model`, `Signals`), tutorials, reference documentation, and the interactive replication dashboard (including per-paper notebooks).
- **Discovery and verification contracts:** Runtime capability discovery (`jaxfne.public_surface.capability_catalog_diagnostics()`), the `jaxfne.agent` experiment workflow (`realize`, `simulate`, `inspect`, `compare`, `observe`, `verify`), and structural epistemic-level enforcement (`RELATIVE_PROXY`, `REDUCED_PHYSICAL`, `CALIBRATED`).
- **Provenance and archival receipts:** Frozen preregistrations, scored manifests, and hash-pinned replication records retained for reproducibility audits without cluttering researcher-facing APIs.

## Status fields

These fields are stamped on every manifest and cannot be set to a stronger
value without an explicit calibration step:

| Field | Default | Meaning |
|------|---------|---------|
| `physical_amplitude_calibrated` | `False` | Amplitudes are Relative unless you supply calibration |
| `claim_level` | `computational_scaffold` | Simulated workflow |
| `field_claim_level` | `proxy_readout` | LFP/CSD/EEG outputs are Relative-value channels |
| `field_solver_status` | `linear_solver` | Laminar readouts use a Relative projection, rather than a full elliptic solve |

### Biological calibration status (canonical V1 column)

The canonical V1 column (`canonical-v1-column-1000n`) is a **qualitative laminar scaffold**; no quantitatively calibrated cortical circuit is claimed. Its biological calibration status is declared explicitly:

| Axis | Value | Meaning |
|------|-------|---------|
| `qualitative_laminar_scaffold` | `true` | Scaffold: E fraction rises with depth, inhibition peaks superficial, 6 laminar bands, typed E/PV/SST/VIP populations, E->I and I->E motifs declared. Useful for structural and dynamical method development. |
| `quantitative_cell_fraction` | `false` | Per-layer fractions (`L1 E 0.50`, `L2 E 0.648`/`VIP 0.052`, `L3 E 0.80`, `L4 E 0.75`, `L5 E 0.88`, `L6 E 0.90`, etc. in `jaxfne/jdna/genomes/canonical-v1-column-1000n.json` and `jaxfne/configs/canonical-v1-column-1000n.json`; builder constant `CANONICAL_LAYER_CELL_TYPE_FRACTIONS` is the `~66E:34I` variant) are illustrative scaffold values, uncalibrated against stereological counts. Do not treat as empirical V1 composition. |
| `quantitative_connectivity` | `false` | Within-area and cross-layer connection rules (48 typed rules such as E->PV/SST/VIP within-layer and E->E cross-layer) are **qualitative motif scaffolds** (probabilities, weights, delays are `relative` value-tags); unfitted to paired-recording or connectomic measurements. |
| `dynamical_regime` | `synchronous_regular` | Reference run (seed 0, 1000 ms, dt 0.5 ms): E 11.00 Hz, PV 0.84 Hz (subthreshold), SST 47.88 Hz (suprathreshold), CV_ISI 0.036, r_sc 0.609. An opt-in balanced preset (`canonical-v1-column-1000n-balanced.json`) shipped in `v0.5.10` for asynchronous-irregular dynamics. |

These flags are **informational provenance**; they set no solver or kernel behavior. No dynamics, solver, or numerical kernel changes. All value-tags remain `"relative"` unless you supply an explicitly validated calibration.

**Reduced emitter caveat.** The shipped emitter is a **reduced Izhikevich point-neuron** (`a`/`b`/`c`/`d`/`drive` per label). Labels `E`/`PV`/`SST`/`VIP` are **functional scaffold identities** for dynamical heterogeneity (regular-spiking vs fast-spiking vs LTS vs VIP-like); literal transcriptomic or morphologically validated cell-type identity is not warranted. See [Emitters API](../api/model/emitters.md) and [Calibration guide](../../guides/state/calibration.md#biological-calibration-status).

## Plausible ranges

*Izhikevich path: nominal mV ranges for the shipped preset; see body for calibration caveat.*

Quick checks on a finished run. The mV values below are the model's nominal
internal units (the Izhikevich preset's declared numerical scale); outputs remain relative/proxy
quantities per the status fields above.

- Resting membrane voltage ≈ −66 (nominal model mV)
- Spike peak ≈ +30, then hard reset to `c`
- Mean population rate roughly 8–25 Hz for canonical drive
- `|Vm| > 150` or NaN/Inf indicates a numerical blowup

## Jaxley bridge

Emitters integrated through `JaxleyBridge` produce Relative
voltage and field readouts like built-in emitters, unless separately
calibrated.

## Going further

- [Limitations and future plans](limitations_and_future_plans.md): reserved regimes
- [Calibration](../../guides/state/calibration.md): how to add an Absolute calibration step
- [Computation basis](../../theory/computation_basis.md): regime reference
