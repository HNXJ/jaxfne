# Independent Method Review — CAMINOS (`4B bottom`, `5A right`, `5B bottom left`, `5B bottom right`)

**Reviewed revision:** `_temp_jaxfne_rec_wave@c74e40d79c2b8655fcfba9c93e8f7d6f719f665a` (independent read-only `research` subagent `01c20b2c-f956-4291-b754-d4e1547c37d9`, 2026-12-30).  
**Verdict:** `VERDICT: ACCEPT WITH CAVEATS`

## Findings

- **Controls (mechanism-removing & non-vacuous):**
  - `K_4B_nopulse` (`run_recovery_tvcode.py:62-69`): sets `A=0.0` at `ratio=4`; peaks at `20.7758 Hz` (`seizure_like=false`, `reaches_200_whole_run=false`). Non-vacuous and shows the pulse triggers the excursion.
  - `K_4B_ratio1` (`run_recovery_tvcode.py:63,70-73`): lowers `ratio 4 -> 1` and scans all 20 phases; `0/20` reach `200 Hz` (vs `9/20` at `ratio=4`, `recovery_tvcode_score.json:22-25`). Non-vacuous.
  - `K_5A_no_somsom` (`run_recovery_tvcode.py:94,99-103`): checks `g_ns=0.0` in the `SOMSOM` sweep; stays oscillating at `34.9983 Hz` (`stable=false`, `recovery_tvcode_score.json:117-121`). Confirms `SOM->SOM` inhibition is needed to damp the oscillation.
  - `K_5A_swap_pvsom` (`run_recovery_tvcode.py:95-97,104-110`): scores `PVSOM` sweep against `SOMSOM` target readings; fails both `H` and `G` (`0.8 nS` vs target `1.72 nS`, `recovery_tvcode_score.json:122-128`). Confirms pathway specificity.
  - `K_5B_nodrive` (`run_recovery_tvcode.py:129,139-143`): sets `drive=0.0`; `oscillating=false`, `freq_hz=0.0` (`recovery_tvcode_score.json:179-183`). Standard input-removal control.
  - `K_5B_nosom` (`run_recovery_tvcode.py:131-136,144-149`): zeroes `Q[(SOM,E)]` and `Q[(SOM,PV)]`; `oscillating=false`, `freq_hz=0.0`, while `SOM` rises to `80.54 Hz` (`recovery_tvcode_score.json:184-193`). Genuine mechanism-removal control showing SOM output is necessary for the `33.50 Hz` oscillation.
  - Minor note: `5B bottom left` and `5B bottom right` share the same two controls (`K_5B_nodrive`, `K_5B_nosom`) rather than adding a sweep-swap specificity control analogous to `K_5A_swap_pvsom` (acceptable under `PREREG_recovery_tvcode.md:22-23`, since `L1-L3` and `R1-R3` separate `first_stable_ns`: `3.0` vs `0.3 nS`).
- **Classification & dimensional-inconsistency caveat:** `tv_form="printed" -> "code"` is properly classified as `size: "considerable"` (`PREREG_recovery_tvcode.md:11-14`, `RESULT_recovery_tvcode.md:14-17`, `recovery_tvcode_score.json:6`). Dimensional inconsistency (`A^2/s` terms beside `V^2 s` terms) is clearly stated.
- **Post-prereg 1-line fix check (`bbc1e780..c74e40d7`):** Sole diff in `run_recovery_tvcode.py` is line 66 `nopulse["peak_E_hz"]` -> `nopulse["peak_hz"]["E"]`. No criterion, parameter, or control threshold changed. Benign.
- **Exclusions:** `5B top` (spiking raster, failed `T2` at `24.67` vs `33.5 Hz`) and `5A left` (`partial` in both forms, `r_E*` dev `0.054 > 0.05`) are properly excluded and kept unchanged.
- **Receipt integrity:** `sha256sum` on `artifacts/etudes/papers/caminos/scores/mf45/fig5a_sweep_tvcode_8a6ccfc4.json` matches `aeb5bd6445b467a57f140521ed3d61440a662db25966b9e98cbd6c7ef13c275a`. Minor hygiene note: `run_recovery_tvcode.py:53-58` has an identical `if ratio == 1: ... else: ...` branch (harmless dead branching).
- **Dashboard caveats (kept verbatim beside promoted entries):** `tv_form="code"` matches the authors' Zenodo notebook (`10.5281/zenodo.20391405`) but is dimensionally inconsistent (`A^2/s` beside `V^2 s`); `tv_form="printed"` remains library default and strict `fail`; criteria (`CRITERIA_MF45_v2/v3.md`) are unsigned and post hoc, with prior exposure before freezing the 6 mechanism-removal controls; `5A left` (`partial`) and `5B top` (`recovery open`) are excluded.
