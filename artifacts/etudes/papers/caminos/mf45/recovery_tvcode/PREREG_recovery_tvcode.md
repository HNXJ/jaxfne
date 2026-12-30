# CAMINOS Figs. 4B bottom, 5A right, 5B bottom left & right: `tv_form="code"` recovery criteria

**DRAFT, NOT OWNER-SIGNED; criteria frozen before running the mechanism-removal verification script (`run_recovery_tvcode.py`).**  
Strict first runs (`tv_form="printed"`) remain preserved verbatim in `../../RESULT_MEANFIELD.md` and `dashboard/sources.json` (`status: "fail"`).  
Panels `5B top` (spiking raster failed `T2` at `24.67 Hz` vs `33.5 Hz`) and `5A left` (`partial` in both forms, `r_E*` dev `0.054 > 0.05`) are **excluded** and stay unchanged.

## Prior exposure (disclosed)

`../../RESULT_MEANFIELD.md` (and `scores/mf45/v2_v3/score_v2_{4b,5}.json`, `score_v3_5a.json`) already showed on unsigned post-hoc criteria that `tv_form="code"` passes `4B bottom`, `5A right`, `5B bottom left`, and `5B bottom right`, whereas `tv_form="printed"` fails all four. This recovery protocol freezes the **mandatory mechanism-removal controls** alongside those four panels so every panel meets `artifacts/etudes/meta/VERDICT_SCALE.md`.

## Recovery adjustment (`size`: `"considerable"`)

- Single change: `tv_form: "printed" -> "code"` in `caminos_meanfield.py`, matching the authors' public Zenodo notebook (`E_PV_SOM_Meanfield.ipynb`, `10.5281/zenodo.20391405`, CC-BY 4.0) where inhibitory inputs in `T_v` are weighted by `(Q_I U_I)^2` instead of the printed `(U_I tau_I)^2`.
- **Caveat (kept visible beside every `recovery pass`):** the code form is dimensionally inconsistent (`A^2/s` terms beside `V^2 s` terms), all criteria in `CRITERIA_MF45_v2.md` / `CRITERIA_MF45_v3.md` are unsigned and post hoc, and `tv_form="printed"` stays the library default.

## Panels and mandatory mechanism-removal controls (`tv_form="code"`)

| Panel | Recovery criterion | Mandatory controls (must break/fail as required) |
|---|---|---|
| `4B bottom` | `ratio=4`, `40 ms` pulse `A=+0.4` at read phase `0.82 ± 0.04`: `P1` (`tail_min_E >= 200 Hz` at read, lo, hi) AND `P2` (`ratio=1` stays `< 200 Hz` at read, lo, hi) | `K_4B_nopulse` (`A=0` at `ratio=4` stays `< 200 Hz`); `K_4B_ratio1` (`ratio 4 -> 1` removes elevated SOM/PV disinhibition: `0/20` onset phases reach `200 Hz`) |
| `5A right` | `SOM->SOM` sweep `0..3 nS` passes `CRITERIA_MF45_v3.md` (`A1, A2, A3, G, H, E, F` all true) | `K_5A_no_somsom` (`Q_SOM->SOM = 0` remains oscillating near `35.0 Hz`, does not damp); `K_5A_swap_pvsom` (scoring `PV->SOM` sweep against `5A right` readings fails `H` and `G`) |
| `5B bottom left` | Reduced system (`a=b=0`) `PV->SOM` sweep passes `T1-T3, L1-L3, F1, F2, F4` | `K_5B_nodrive` (`nu_ext = 0` fails `T1`, no oscillation); `K_5B_nosom` (zeroing `Q_SOM->E` and `Q_SOM->PV` breaks the `33.5 Hz` oscillation / `T1` or `F1`) |
| `5B bottom right` | Reduced system (`a=b=0`) `SOM->SOM` sweep passes `T1-T3, R1-R3, F1, F3, F4` | `K_5B_nodrive` and `K_5B_nosom` (same controls as `5B bottom left`) |

## Verdict rule

A panel earns `recovery pass (considerable)` **if and only if** its recovery criterion passes under `tv_form="code"` **and** every mandatory mechanism-removal control for that panel breaks/fails as specified. Otherwise it stays `recovery open`.
