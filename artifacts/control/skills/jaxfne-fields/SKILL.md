---
name: jaxfne-fields
description: Declare source-to-field operators, head forward models, PDE solvers, and calibration transforms at explicit epistemic levels.
metadata:
  audience: agents
---
# jaxfne fields

## WHEN
Computing LFP, CSD, `phi_e`, EEG/MEG sphere leadfields, 1D Poisson solves, or calibrated physical field outputs ($s = \mathcal C(z,\dot z,u;\theta)$, $\mathcal L_\sigma \phi = s$, $y = \mathcal H(z,\phi) + \epsilon$).

## AUTHORITIES
1. Field operators (`jaxfne.fields`): `project_laminar_sources` (`proxy`), `line_source_lfp`, `column_dipole`, `meg_sphere_leadfield`, `eeg_sphere_leadfield`, `SphereForward` (`head`), `kernel_lfp` (`ElectrodeProbe`, `make_dbc_probe`, `make_neuropixels_probe`, `line_source_matrix_3d`, `probe_synapse_kernel`, `apply_probe_impedance`), `experimental_poisson_1d` (`solvers`), `CalibrationTransform` / `apply_calibration` / `EpistemicRefusal` (`probes`).
2. Spectral, ephaptic & agent surfaces: query `jaxfne.public_surface.discover_capabilities("field")` for the full live inventory (`jaxfne.analysis.{spectral,field_spectral,granger}`, `jaxfne.fields.ephaptic`, `jaxfne.jnwb_view`, lazy `jaxfne.vis` `[viz]`, `jaxfne.agent.observe`). Granger directionality is predictive dependence, not causal synaptic proof. `coherence_limited_lfp_power` realizes coherence radius via an anchored spatial patch grid. `0.5.19+` operators: `disc_averaged_potential_v`, `disc_averaged_potential_matrix`, `density_conservation_scale`, and `finite_coherence_ephaptic_calibration` (`jaxfne.fields.ephaptic`), plus `cross_to_self_power_ratio` (`jaxfne.analysis.field_spectral`).

## RULES
- Every uncalibrated projection is a `RELATIVE_PROXY` (never physical Volts/Teslas); physical amplitudes require an explicit `CalibrationTransform` applied via `apply_calibration()` (direct relabeling raises `EpistemicRefusal`).
- Source, field, probe, and calibration are distinct; unrecorded readouts are refused, never synthesized from `V_m` or spikes.
- `experimental_poisson_1d` gates `convergence_status == "converged"` on both numerical backward error and source compatibility (`failure_reason == "incompatible_source"` otherwise).
- `AdEx2Comp` source accounting distinguishes `i_ax_solved` (numerically consistent axial coupling) from `i_ax_active` and `i_reset`.

## STEPS
1. Declare `.field(...)` / `.probe(...)` on `Configuration` or apply `project_laminar_sources`, `line_source_lfp`, `kernel_lfp`, `SphereForward`, or `experimental_poisson_1d` to `Signals.sources`.
2. Simulate (`jaxfne-simulate`) and inspect recorded observables via `jaxfne.agent.observe(run, key)` or `signals.get(key)`.
3. For NWB export, pass `Signals` through `to_jnwb(signals)` and verify `jnwb_series_units(view)`.

## STOP
- `observe` raises `"not recorded"`, or a request asks to report uncalibrated proxy amplitudes as physical Volts/Teslas.

## VERIFY
- `jaxfne.agent.inspect(run)["recorded"]` lists the readout; `jaxfne.agent.verify(run, "finite")` returns `PASS`.

## DONE
- Recorded field/probe readout with finite `obs.values`, `obs.units`, `obs.level` (`RELATIVE_PROXY`, `REDUCED_PHYSICAL`, or `CALIBRATED`), and `obs.calibration` provenance.
