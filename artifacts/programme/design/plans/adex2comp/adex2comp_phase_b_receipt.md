# `AdEx2Comp` Phase B Qualification Receipt

- **Status:** `phase_b_qualified_isolated_branch`
- **Branch:** `_temp_adex2comp_phase_a` (Phase A base `db690e40ed9d711db8f0458b5a89bb02d0b42cba`; `dev` baseline `f2c535506ab75f845984e6860ba7460be7e79452`)
- **Canonical runtime coordination:** Supersedes `/mnt/d/repos/_work/_temp_jaxfne_adex2comp` (`_temp_cl1_adex2comp@c572d5b757e073af628f590f73fae6a4616697fc`). One canonical runtime in `jaxfne/emitters_adex2comp.py`, `jaxfne/_construct_adex2comp.py`, `jaxfne/_model_simulate.py`, `jaxfne/_signals.py`, `jaxfne/_config.py`, `jaxfne/neuronal_tensor.py`, `jaxfne/_hdp_family_kernel.py`, and `jaxfne/emitter_registry.py` serves both `jomission` (`CL1-T2`) and `OCMA-1` with zero duplicate implementations.

## 1. Unit Audit & Float64 Qualification

- **Charge units:** $\mathrm{pF}\cdot\mathrm{mV} = \mathrm{pA}\cdot\mathrm{ms} = \mathrm{fC} = 10^{-3}\,\mathrm{pC}$; $\mathrm{pA}\cdot\mathrm{s} = \mathrm{pC}$.
- **Pure axial charge conservation error:** `0.0 fC`
- **Independent external KCL residual:** `1.859e-11 pA` (`|Im_s_indep + Im_d_indep|`); `|Im_s_indep - I_ax_solved| = 1.756e-11 pA`
- **Network $O(1/g_c)$ reduction (`alpha=0.5, gc=1e6` vs `alpha=1.0, gc=0.0`):** `1.984e-4 mV`
- **Subthreshold `jax.grad` vs central FD (`rtol`):** `4.569e-8`
- **`jax.vmap` vs serial max diff:** `7.105e-14 mV`
- **HDP `ephaptic_field` ($\alpha=0$) max diff:** `0.0 mV`
- **Jomission `CL1-T2` 1.0 s drop-in smoke ($N=400$, `group_masks`, `edge_delivery="event"`):** `2.244 s`, `18,481` spikes, `v_s_mean_mV` & `i_ax_solved_sum_pA` shapes `[10000, 2]`.

## 2. Supported-Device Performance ($N=4,000$, $80,000$ edges, $T=1.0\,\mathrm{s}$, $\Delta t=0.1\,\mathrm{ms}$)

| Device | Mode | `adex` (median s) | `adex2comp` (median s) | Ratio (`adex2comp / adex`) | Memory |
|---|---|---:|---:|---:|---|
| CPU (`cpu:0`) | `spikes_only` | `9.5439` | `13.7962` | `1.446x` | Peak RSS `7179.12 MB` |
| CPU (`cpu:0`) | `group_masks` streaming | — | `23.7074` | — | Peak RSS `7179.12 MB` |
| CPU (`cpu:0`) | `record_v` | `24.6447` | `29.6737` | `1.204x` | Peak RSS `7179.12 MB` |
| GPU (`cuda:0`, RTX A4000) | `spikes_only` | `3.0828` | `3.5081` | `1.138x` | Peak VRAM `1.36 GB` / `12.56 GB` |
| GPU (`cuda:0`, RTX A4000) | `group_masks` streaming | — | `4.1383` | — | Peak VRAM `1.36 GB` / `12.56 GB` |
| GPU (`cuda:0`, RTX A4000) | `record_v` | `3.4679` | `3.8093` | `1.098x` | Peak VRAM `1.36 GB` / `12.56 GB` |

## 3. Verification Summary

- `tests/test_hyx_doctrine.py`: `44 passed`
- `tests/test_adex2comp_route.py`, `tests/test_emitters_adex2comp.py`, `tests/test_adex_route.py`, `tests/test_hdp_rules_ephaptic.py`: `263 passed`
- `scripts/run_test_gate.py broad`: `8996 passed, 53 skipped`; 4 hash-pin tests (`test_readme_atlas_pin.py`, `test_balanced_preset_acceptance.py`, `test_w0_provenance_t25.py`, `test_jdna_area_rules_055.py`) fixed via `_CONNECTION_DEFAULTS_056["target_compartment"] = None` and re-verified (`58 passed` with `test_adex2comp_route.py`); 1 pre-existing baseline failure (`tests/test_artifacts_tree_degree.py::test_no_folder_exceeds_seven_direct_folders_or_files`, confirmed identical on clean `dev@f2c53550`).

## 4. Preserved Holds

Zero edits to `jaxfne/emitters_adex.py`, `jaxfne/__init__.py`, `jaxfne/public_surface.py`, `PREREG_P3.md`, or `record_hashes.json`. `G-0`, `v0.5.14`, Paper #4, `main`, `dev@f2c53550`, publication, and Tier 2 scientific execution holds remain intact; no Ca²⁺ or bAP expansion added.
