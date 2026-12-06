# `P-056` / `S08` Anatomy & Parameter Reconsideration (`0.5.13`)

Status: **Reconsideration only (`S08` NOT ratified; `0` unapproved `P-056` runs executed).**

## 1. Defect in Unratified `0.5.12` Draft (`v0_5_12_owner_decision_packet.md §6.3`)
- The unratified `0.5.12` draft mapped Billeh (2020) `i1H`, `i2S`, `i2H` (`Htr3a` / `VIP`-like + `SST` populations) into a single `SOM` AdEx class (`L23I = 303`) and placed `i1H` at the `L2/3` midpoint (`334.4 um`) rather than `L1`.
- **Why this fails anatomical & physiological fidelity (Herrera et al. 2026, `ALLEN_V1_REPLICA_SPEC.md:27-37, 66-68`):**
  1. `L1` (`50–169 um`, `ALLEN_V1_REPLICA_SPEC.md:29`) is an explicit `Htr3a`/`VIP` inhibitory population (`603` cells in Herrera core) with distinct laminar depth above `L2/3` (`169–357 um`).
  2. Merging `VIP` (`Htr3a`) into `SOM` (`SST`) conflates disinhibitory (`VIP -> SST`, `VIP -> PV`) and dendritic-targeting (`SST -> E/PV`) motifs that directly control `L2/3` vs `L5/L6` gamma and alpha-beta balance.
  3. Herrera et al. (2026) splits `L5 E` into `L5_IT`, `L5_ET`, and `L5_NP` and uses layer-specific LGN targeting (`lgn_params.csv`: `L4 E = 1.0`, `L2/3 E = 0.63`, `L5 ET = 0.5`, `L4 PV = 2.76`).

## 2. Required JaxFNE Enablers (`A02`)
1. **Layer-targeted `poisson_drive` (`jaxfne/_construct_adex.py:1119, 1334`, unblocked for Block 2):**
   - `poisson_drive` currently accepts `target_cell_types` only (cannot distinguish `L4 E` vs `L2/3 E` vs `L5 E`). Extend `poisson_drive` with optional `target_layers` (matching `connections()` area-local layer grammar) on the AdEx route while preserving existing `_construct_adex` call signatures for `jomission`.
2. **AdEx `VIP` / `L1_Inh` cell-type support (`jaxfne/emitters_adex.py:37, 98-109`, gated on Hamm Option A vs B):**
   - `make_adex_params` (`emitters_adex.py:98-109`) strictly rejects any `cell_type` outside `ADEX_CELL_TYPE_DEFAULTS` (`{"E", "PV", "SOM"}`). Thus separating `L2/3 VIP` (`i2H`) from `L2/3 SOM` (`i2S`) requires either adding `VIP` (and optionally `L1_Inh`) to `ADEX_CELL_TYPE_DEFAULTS` (Option A, sourced from `Tahvili, Vinck & di Volo (2026) Table 1` at `emitters_adex.py:81` and `ALLEN_V1_REPLICA_SPEC.md:66-68` `SST`/`PV` presets) or keeping `L2/3 i2H` merged in `SOM` while separating `L1 i1H` via `(area, "L1", "SOM")` triple overrides (Option B). `L5_IT`/`L5_ET`/`L5_NP` subtypes are modeled as distinct `layer` keys (`cell_type="E"`, `ALLEN_V1_REPLICA_SPEC.md:36`) with per-triple `cell_params` overrides.

## 3. Ranked Options for Revised `S08` (Target `N = 4,000`, `5` Seeds, Awaiting Hamm Ruling)
Both options share the **`P-056` closing estimand** (`p056_diagnostic_spec_v1.md`, `5` seeds): `R_L5 >= 0.05` or `R_L6 >= 0.05` (deep-layer 8–25 Hz power prominence above the 99th percentile of the per-population spike-time shuffle null), comparing `iSTDP-off` vs fixed-weight controls.
- **Option A (Recommended):** Explicit 4-class AdEx column (`N = 4,000`; `E`, `PV`, `SOM`, `VIP` defaults in `ADEX_CELL_TYPE_DEFAULTS`), explicit `L1` (`50–169 um`) for `i1H`, `L2/3–L6` Hagen/Herrera depth bounds (`L6` clamped `< 1491.7 um` per `p056_diagnostic_spec_v1.md:58`), optional `L5_IT`/`L5_ET`/`L5_NP` sub-layer overrides via `(area, layer, "E")` `cell_params`, and `target_layers` LGN/background `poisson_drive`.
- **Option B:** Keep the 3 default AdEx classes (`E`, `PV`, `SOM` — no new default class in `ADEX_CELL_TYPE_DEFAULTS`) at `N = 4,000`, separate `L1` (`50–169 um`, `i1H`) via `(area, "L1", "SOM")` per-triple `cell_params` overrides (leaving `L2/3 i2H` merged in `SOM`), clamp `L6 < 1491.7 um`, and apply `target_layers` `poisson_drive`.
