# Guides

**How-to articles** for building circuits, running simulations, reading out
field proxies, tuning objectives, and exporting manifests.

## Core grammar

- **[Configuration Grammar](grammar/configuration_grammar.md)**: `Configuration`, the primary chainable abstraction (and how `NeuronalTensor` converges on the same `Model` via `construct()`)
- **[Objective Grammar](grammar/objective_grammar.md)**: the user-facing run sequence: the literal chain of calls from setup to manifest
- **[PseudoGenome (JDNA)](grammar/jdna.md)**: declarative genome specification and expansion to `NeuronalTensor`
- **[Model inspection](grammar/model_inspection.md)**: inspecting constructed `Model` state, parameters, and manifests

## Plasticity and homeostasis

- **[Homeostasis](state/homeostasis.md)**: the minimal computational excitability controller (single `k_gain` dial)
- **[RBS, RBD, and HDP](state/hdp.md)**: Relative Biophysical State, dynamics, and optional hidden-state dependent plasticity; population locality and continuation scope

## Probe and readout workflows

- **[Probe operators](readout/probe_operators.md)**: Using the eight readout channels
- **[Output bundles](readout/output_bundles.md)**: Understanding JSON manifests and validation
- **[MEG and EEG from one column](readout/meg_eeg_from_one_column.md)**: Co-registered forward MEG/EEG sensor readouts from one laminar simulation

## Advanced workflows

- **[Operator Composition](readout/operator_composition.md)**: composing field/probe/objective operators
- **[Tensor-field workflows](readout/tensor_field_workflows.md)**: Pipeline overview and organization (source/field tensors; distinct from `NeuronalTensor`, the circuit-definition data model covered in Configuration Grammar above)
- **[Jaxley interoperability](interop/jaxley_interop.md)**: Using Jaxley-style models with jaxfne
- **[Canonical Atlas Suite](interop/atlas_suite.md)**: Interactive laminar-column atlas panels and suite presets
- **[Calibration](state/calibration.md)**: Preparing workflows for empirical validation

## Next steps

- **[API reference](../reference/api/index.md)** for class/function documentation
- **[Tutorials](../tutorials/index.md)** for progressively detailed examples
- **[Études](../etudes/index.md)** for frozen scientific demonstrations
