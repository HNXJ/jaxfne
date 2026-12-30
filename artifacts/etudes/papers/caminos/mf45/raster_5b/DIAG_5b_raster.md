# CAMINOS Fig. 5B top — Reduced Spiking Raster Diagnostic

**Status:** Remains **`recovery open`** (strict `fail` preserved; pinned `RESULT_5b_raster.md` unchanged).  
Audit confirmed `mf45/raster_5b/run_5b_raster.py` matches `caminos_jax.py` (Tables 1–2) and `mf45/run_mf45.py:reduced_params` verbatim (`a=b=0`, `E_L_SOM=-75 mV`, `Q(ext,PV)=0`, `nu_ext=1.0 Hz`).

## Single-seed CPU diagnostic (`seed=1`, `T=2.0 s`, `0.5 s` burn-in, `float32`, `edge_delivery="event"`)

| Arm | Perturbation | `T1` | `T2` | `T3` | `f` (Hz) | `lag` (ms) | Mean `E/PV/SOM` (Hz) | Max `5 ms` bin `E/PV/SOM` (Hz) |
|---|---|---|---|---|---|---|---|---|
| Baseline (`RESULT_5b_raster.md`) | `a=b=0, Q(ext,PV)=0, nu=1.0, d=2.0 ms` | True | False | True | `24.67` | `1.0` | `13.74 / 24.91 / 25.33` | `199.2 / 200.0 / 200.0` |
| `ab_on_d20` | Restore `a=4, b=50/80` | True | False | True | `7.33` | `2.0` | `4.21 / 7.81 / 10.34` | `195.1 / 197.6 / 200.0` |
| `a_on_b0_d20` | Restore `a=4, b=0` | True | True | True | `37.33` | `1.0` | `13.71 / 24.85 / 25.33` | `199.2 / 200.0 / 200.0` |
| `pv_ext_d20` | Restore `Q(ext,PV)=2.5 nS` | True | False | True | `21.33` | `8.0` | `0.63 / 4.11 / 0.11` | `2.4 / 19.7 / 6.4` |
| `nu_0p5_d20` | Lower `nu_ext=0.5 Hz` | True | False | True | `12.00` | `1.0` | `2.48 / 4.01 / 5.51` | `185.0 / 199.7 / 200.0` |
| `nu_0p25_d20` | Lower `nu_ext=0.25 Hz` | False | False | False | `0.00` | `null` | `0.00 / 0.00 / 0.00` | `0.0 / 0.0 / 0.0` |
| `qee_half_d20` | Halve `Q_EE` (`2 -> 1 nS`) | True | False | True | `24.67` | `1.0` | `6.21 / 13.70 / 25.33` | `108.2 / 200.0 / 200.0` |
| `ab_on_d1` | Restore `a=4, b=50/80, d=0.1 ms` | True | False | True | `26.00` | `1.0` | `2.24 / 12.62 / 13.33` | `41.9 / 200.0 / 200.0` |

## Reading

- Every `Q(ext,PV)=0` configuration that stays active saturates `PV` and `SOM` at the refractory ceiling (`1/T_ref = 200 Hz` in `5 ms` bins), including `a_on_b0_d20`, which hits `37.33 Hz` (`T2=True`) only as a hyper-synchronous burst (`E=13.71, PV=24.85, SOM=25.33 Hz` vs Fig. 5B `E 0.4–1.6, PV 0.3–1.35, SOM 2.7–9.4 Hz`). We do **not** treat `a_on_b0_d20` as a recovery of Fig. 5B.
- Restoring `Q(ext,PV)=2.5 nS` eliminates refractory saturation (`2.4 / 19.7 / 6.4 Hz`) but drops frequency to `21.33 Hz` and suppresses `SOM` (`0.11 Hz`).
- Lowering `nu_ext` jumps straight from hyper-synchronous bursting (`0.5 Hz`, `12.0 Hz` bursts) to silence (`0.25 Hz`).
- **Root cause:** the authors' Brian2 Fig. 5B spiking-raster script is unpublished, and Table 3's transfer-function polynomials were fitted to the adapted full model (`a=4, b=50/80, E_L_SOM=-55 mV`), not to `a=b=0, E_L_SOM=-75 mV`. `5B top` therefore stays honestly **`recovery open`**.
