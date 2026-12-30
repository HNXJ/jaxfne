---
name: jaxfne-model
description: Choose and declare the neuron model (emitter, cell types, drives) through a NeuronalTensor, Configuration, or preset.
metadata:
  audience: agents
---
# jaxfne model

## WHEN
Picking single-neuron/population dynamics ($M(z)\dot z = F(z,u,\phi;\theta)$), cell-type mix, or drive for a circuit.

## AUTHORITIES
1. Capability discovery: `jaxfne.public_surface.discover_capabilities(query)` (works from any installed wheel, no repo checkout required).
2. Unified architecture: `NeuronalTensor` + `RuntimeConfiguration` -> `jaxfne.construct(spec, runtime)` -> `jaxfne.simulate(model)` (or `jaxfne.agent.simulate`).
3. Emitters & extensions (`jaxfne/`): `adex` (`emitters_adex.py`), `adex2comp` (`emitters_adex2comp.py`), `lif` (`emitters_lif.py`, including `zoh_lif_drive_step`, `phi_step_avg`, `count_outgoing_synaptic_events`), `hh` (`emitters_hh.py`), `rate` (`emitters_rate.py`), `jansen_rit` (`emitters_jansen_rit.py`), `izhikevich` (`emitters.py`), `adex_destexhe.py`, `billeh2020.py`, `anatomy_chen2023.py`, `emitter_registry.py` (`ChannelSpec`, `register_channel`), `multiscale.{pkpd,mechanisms,coupling}` (`CompartmentPKParams`, `hill_occupancy`, `IonPoolSpec`, `nernst_potential_mV`, `step_ion_concentration`, `step_neurotransmitter_pool`, `simulate_voltage_clamp`, `register_ion_nernst_hdp_rule`, `CustomPopulationSpec`, `SubsystemNode`, `CouplingEdge`), `jdna.genome` (`PseudoGenome`, `develop`, `compress_to_jdna`, `jdna_compression_report`), and `jaxfne.experimental_hpc.fractal_jdna` (`FractalGenome`, `region_levels`).
4. Unified microscale+macroscale composition: combine spiking/compartmental `NeuronalTensor` populations with macroscale `jansen_rit` / `rate` nodes via `multiscale.{pkpd,mechanisms,coupling}`, optional `jaxley` detailed compartments, and `SphereForward` EEG/MEG head leadfields through the single `construct -> Model -> simulate -> Signals` entry.

## RULES
- **Units:** `adex`, `adex2comp`, `lif`, `hh` emit physical membrane/current units (`mV`, `pA`, `nS`); `izhikevich` and `rate` are native/uncalibrated (`RELATIVE_PROXY`).
- **Stiffness / `dt_ms`:** LIF uses exact exponential membrane decay (`zoh_lif_drive_step` / `phi_step_avg`); AdEx uses explicit Euler on `V` and `w` (`decay ∈ {"exp", "euler"}` applies to synaptic conductances only); refractory duration is discretized as `round(Tref_ms / dt_ms)` steps. Use `dt_ms <= 0.1 ms` for `hh` and `adex2comp`; never report uncalibrated emitter voltages as physical mV. Route multirate coupling contracts to `jaxfne-simulate`.
- **No notebook-local engines:** Use `NeuronalTensor`, named presets (`suite2_single_neuron_config`, `chen2023_macaque_configuration`), or `Configuration`.

## STEPS
1. Start from `NeuronalTensor` (preferred) or `jaxfne.Configuration()`; declare `emitter` family and `cell_types({...})` fractions + drives.
2. Call `model = jaxfne.construct(spec, runtime)`; inspect `model.neuron_table()` and `jaxfne.agent.inspect(model)`.
3. Route runs to `jaxfne-simulate` (`jaxfne.agent.simulate(tensor, duration_ms=..., dt_ms=..., seed=...)`) and readouts to `jaxfne-inspect`.

## STOP
- Unknown emitter family/preset, negative/zero-mass `cell_types`, or unconsumed parameter refusal (`ValueError`).

## VERIFY
- `jaxfne.agent.inspect(model)["emitter"]` and neuron counts match declaration; `canonical_compact_summary(model, signals)` is finite.

## DONE
- Constructed model whose emitter, units, cell types, and counts match declaration.
