# `AdEx2Comp` Phase A Runtime Qualification Receipt

- **Status:** `phase_a_qualified_isolated_branch` (`_temp_adex2comp_phase_a`, baseline `f2c535506ab75f845984e6860ba7460be7e79452`)
- **Reused canonical source:** `/mnt/d/repos/_work/_temp_jaxfne_adex2comp` (`_temp_cl1_adex2comp@c572d5b7`), upgraded with Qualifications A/B/C and 5 kernel fixes.
- **Pytest:** `129 passed` (`tests/test_emitters_adex2comp.py` + `test_emitters_adex.py` + `test_adex_event_delivery.py` + `test_adex_lif_limit.py` + `test_public_surface_contract_v0413.py`).

## Observed Qualification Summary

- **Q1 ($g_c=0$ decoupling):** `max |dV_s| = 0.0e+00 mV`, `max |I_ax| = 0.0e+00 pA`, `max |dV_d| = 79.996 mV`.
- **Q2 & Qual A ($g_c = 10^6\,\mathrm{nS}$):** matched partition `max |V_s - V_d| = 6.001e-05 mV`, `max |V_s - V_1c| = 3.341e-05 mV`; unadjusted `200 pF` dendrite diverges by `5.907 mV`.
- **Q4 (Charge & KCL, float64):** pure-axial `max |d(C_s V_s + C_d V_d)| = 1.455e-11 fC` (`pF * mV`); spiking asymmetric `max |I_m,s + I_m,d| = 1.024e-10 pA`.
- **Qual B (Spike/reset accounting):** `max |I_reset| = 26440.7 pA`, `max |I_ax_raw - I_ax_solved| = 528.8 pA`.
- **Float32 stiffness ($g_c = 10^6\,\mathrm{nS}$):** `finite = True`, subthreshold gap `8.011e-05 mV`.

## Reconciled Phase B Network Integration Plan

1. Wire `jaxfne/_construct_adex2comp.py` + `emitter_registry.py` (`"adex2comp"`) + `neuronal_tensor.py` requiring explicit compartment parameters in scientific configurations.
2. Add `Signals.V_d` (preserving `Signals.V_m`) and explicit axial-current readout, with qualified opt-in mapping into `Signals.sources`.
3. Wire HDP `drive_bias`, update `public_surface_contract_v0413.json` additively, and coordinate `CL1-T2` / `OCMA-1` handoff.
