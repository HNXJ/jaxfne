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
1. Field operators (`jaxfne/fields/`): `project_laminar_sources` (`proxy.py`), `line_source_lfp`, `column_dipole`, `meg_sphere_leadfield`, `eeg_sphere_leadfield`, `SphereForward` (`head.py`), `kernel_lfp` (`kernel_lfp.py`), `experimental_poisson_1d` (`solvers.py`), `CalibrationTransform` / `apply_calibration` (`probes.py`).
2. Bridges & agent surface: `jaxfne/jnwb_view.py` (`to_jnwb`, `jnwb_series_units`), `jaxfne/agent.py` (`observe`).

## RULES
- Every uncalibrated projection is a `RELATIVE_PROXY`; physical amplitudes require an explicit `CalibrationTransform` applied via `apply_calibration()`.
- Source, field, probe, and calibration are distinct; unrecorded readouts are refused, never synthesized from `V_m` or spikes.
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
- Recorded field/probe readout with explicit epistemic level (`RELATIVE_PROXY` or `CALIBRATED`), units, and finite values.
