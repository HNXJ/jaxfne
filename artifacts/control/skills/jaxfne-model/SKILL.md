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

## v0.5.20 ROUTE-SELECTION & PERFORMANCE COOKBOOK
- **Event-driven delivery (`RuntimeConfig(edge_delivery="event")`):** Off by default (`"all_edges"` keeps baseline bit-identical). Supported on serial `adex` (`simulate_adex`) and plain `izhikevich` edge-list (`recurrent_backend="edge_list"`, `synaptic_kernel="exponential"`, at most 16 distinct time constants); visits out-edges of spiking sources (steps above the largest capacity tier fall back to all-edges sum) and stores synaptic state per `(target, tau)`. Refused (naming route) on `dense`, homeostasis, HDP, `receptor_exponential`, continuation/`return_state`, `simulate_batch`, `simulate_adex_chunks`, and per-edge traces (`record_edge_current`). Requires concrete host edge arrays and emitter params (`jit` closing over them works except `ablation="disconnected_null"`; traced args or plans for another `dt_ms`/dtype are refused). Summation order differs from `"all_edges"`, so single spikes diverge (float32: 200–320 steps on the canonical 1,000-neuron column; float64: 760–1,040 steps on the two canonical 1,000-neuron columns); compare population rates/statistics over long runs.
- **Compilation cache:** `jaxfne.enable_compilation_cache(cache_dir=None, *, max_size_bytes=..., min_compile_time_secs=0.0)` enables JAX's persistent cache (off until called; creates mode `0700` dir, refuses foreign-owned or group/world-writable dirs; requires `filelock` for size limit).
- **Scan unroll:** `RuntimeConfig.scan_unroll: int = 1` sets a validated `lax.scan` unroll factor (`>= 1`) across noise blocks, emitters, simulation, and pipeline call sites (default `1` preserves compiled graphs).
- **Block-wise noise & cached continuation:** Runs with `>= 100` steps and `> 4_000_000` steps×cells draw unit noise inside the scan in ~50-step blocks (`NoiseChain`; forward values bit-identical, reverse-mode grads can shift in last bits, measured `<= 4e-5` relative in float32; HDP runs recording every `n`-th step keep the dense array when `n` divides step count). Continuation (`return_state=True` / `continuation=`) and forced-spike segments reuse a 32-entry LRU cache (traced settings under `grad`/`vmap`/`jit` take the uncached route).
- **Field-coupling & optimizer options:** `jaxfne.fields` adds `disc_averaged_potential_v`, `disc_averaged_potential_matrix` (reciprocal coaxial disc-averaged potential), `density_conservation_scale` (`conserve` in `"total_current"`, `"coherent_power"`, `"incoherent_power"`, `"finite_coherence_power"`, `"per_cell_current"`), and `finite_coherence_ephaptic_calibration` (`"rms_field"` or `"variance_scaling"`). `from jaxfne.optim.gsdr import gsdr_mcdp_transform` adds default-off author-parity options: `a_rule` (`"legacy"` | `"judged"` | `"authors"`), `lambda_schedule="authors"` (with `lambda_tau=10.0`), and `reset_inner_state=True`.
- **Known `v0.5.20` footguns (`task-0520-compiled-entry-captures`):** Confirm concrete `event_plan` matches current weights, `dt_ms`, and dtype before reuse; avoid in-place edits of dicts/arrays before retrace on `simulate_batch` (also check `simulate_lif_seed_batch`); avoid first-call `jit` capture of tracers for `ablation="disconnected_null"` (homeostasis/HDP/registered-rule routes) and initial `H0` (HDP/registered-rule routes).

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
