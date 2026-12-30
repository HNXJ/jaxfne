# CAMINOS Figs. 4B bottom, 5A right, 5B bottom left & right: `tv_form="code"` recovery result

**Status:** four panels pass `recovery pass (considerable)` with all six mandatory mechanism-removal controls breaking as required (`PREREG_recovery_tvcode.md`, draft, not owner-signed).  
Strict first runs (`tv_form="printed"`) remain preserved verbatim in `../../RESULT_MEANFIELD.md` and `dashboard/sources.json` (`status: "fail"`).  
Panels `5B top` (spiking raster, `recovery open`) and `5A left` (`partial`) are excluded and unchanged.

## Provenance

- Receipt: `scores/recovery_tvcode_score.json`
- Runner: `run_recovery_tvcode.py` (`code_sha`: `0ebe6fe36d01da0079bf510c38644e8cb9b060da`, CPU, `float64`)
- Note on runner commit: after pinning `PREREG_recovery_tvcode.md` at `bbc1e780daae8d04929a316dc1455bdd3e4a90d3`, one 1-line key-name fix was applied in `run_recovery_tvcode.py` (`nopulse["peak_E_hz"]` -> `nopulse["peak_hz"]["E"]`) to read the existing return dictionary. No criterion, parameter, or control threshold was changed.
- `5A right` sweep receipt: `scores/mf45/fig5a_sweep_tvcode_8a6ccfc4.json` (sha256 `aeb5bd6445b467a57f140521ed3d61440a662db25966b9e98cbd6c7ef13c275a`)

## Recovery adjustment (`size`: `"considerable"`)

- Single change: `tv_form: "printed" -> "code"` in `caminos_meanfield.py`, matching the authors' public Zenodo notebook (`E_PV_SOM_Meanfield.ipynb`, `10.5281/zenodo.20391405`, CC-BY 4.0) where inhibitory inputs in `T_v` are weighted by `(Q_I U_I)^2` instead of the printed `(U_I tau_I)^2`.
- **Caveats:** the code form is dimensionally inconsistent (`A^2/s` terms beside `V^2 s` terms); all criteria in `CRITERIA_MF45_v2.md` / `CRITERIA_MF45_v3.md` are unsigned and post hoc; prior exposure showed `tv_form="code"` passes these four panels before freezing the controls; `tv_form="printed"` remains the library default.

## Panel results and mandatory mechanism-removal controls

| Panel | Recovery criteria (`tv_form="code"`) | Controls (all must break as required) | Verdict |
|---|---|---|---|
| `4B bottom` | `P1_read_lo_hi=[true, true, true]`, `P2_read_lo_hi=[true, true, true]`; `read_ratio4` `E` peak `482.68 Hz`, window end `480.01 Hz`, tail min `480.01 Hz`, `last1s_mean_E=3.60 Hz` (`9/20` scan phases seizure-like, `0/20` still `>200 Hz` after 4 s); `read_ratio1` `E` peak `4.59 Hz`, window end `1.67 Hz` (`0/20` seizure-like) | `K_4B_nopulse`: peak `E` `20.78 Hz`, `seizure_like=false` (breaks); `K_4B_ratio1`: `0/20` phases reaching `200 Hz` (breaks) | `recovery pass (considerable)` |
| `5A right` | `A1, A2, A3, G, H, E, F` all `true`; `first_stable_ns=1.7`; `max_dev` `H=0.0238 Hz`, `E=0.0097 Hz`, `F=0.1024 Hz` (`5A left` unchanged: `partial`) | `K_5A_no_somsom`: still oscillating at `0 nS` at `35.00 Hz` (breaks); `K_5A_swap_pvsom`: fails `H` and `G` (`0.8` vs target end `1.72 nS`, breaks) | `recovery pass (considerable)` |
| `5B bottom left` | All 13/13 reduced-system criteria (`T1-T3, L1-L3, R1-R3, F1-F4`) `true`; `freq=33.50 Hz`, `lag=3.0 ms`, `amplitude=0.549 Hz`, `PV->SOM` `first_stable_ns=3.0` | `K_5B_nodrive`: `oscillating=false`, `freq=0.0 Hz` (breaks); `K_5B_nosom`: `oscillating=false`, `freq=0.0 Hz` (breaks) | `recovery pass (considerable)` |
| `5B bottom right` | Same 13/13 reduced-system criteria all `true`; `SOM->SOM` `first_stable_ns=0.3` | `K_5B_nodrive` and `K_5B_nosom` (same controls as `5B bottom left`, both break) | `recovery pass (considerable)` |
