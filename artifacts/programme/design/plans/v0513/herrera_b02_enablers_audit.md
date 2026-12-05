# Herrera et al. (2026) Scaled-Column Circuit Enablers (`B02`, `0.5.13`)

Receipt: `/mnt/f/warehouse/jaxfne/v0513_campaign/b02_herrera_scaled_column_receipt.json` (`sha = e6d24bff`, `gpu_reclamation_check = GPU_CLEAN_NO_JAXFNE_PROCS`).
Permanent regression tests: `tests/test_herrera_v1_column_enablers.py` (4 tests: 19-pop wiring + edge z-check + zero self-connections, non-vacuous PV silencing, `A02` layer-specific LGN drive, `record_v=False` spike parity + 1 ms binned rfft PSD).

---

## 1. Scaled-Column Enabler Verification (`scale=0.1`, `N=6,656`, `2,386,493` edges)

Built from the 19-population Allen V1 core column (`N_full = 66,552`, `allen_v1_blocks.json`, `p_eff = pmax * g[ei]`, `W1` conductance normalization, wiring `H`: 353 active blocks with within-layer `PV->SST` and `SST->SST` zeroed; `allow_self_connections=False` -> `m = npre * (npre - 1)` for `pre == post`), simulated for `T = 500 ms` (`dt = 0.1 ms`) under `A02` external Poisson drive and `200 ms` layer-specific LGN drive:

| Metric | CPU (`scale=0.1`) | CUDA (`scale=0.1`) | Target / Check |
|---|---:|---:|---|
| Active blocks / failed (`\|z\| > 5`) | `353 / 0` (`z_max = 3.1475`) | `353 / 0` (`z_max = 3.1475`) | `0` failed blocks |
| `construct_s` (s) | `72.9987` | `43.9887` | Bounded construction |
| `warm_exec_s_500ms` (s) | `45.5763` | `3.1261` (**`14.58x`**) | CUDA speedup |
| Peak host RSS / GPU VRAM (MiB) | `2,437.29` / `—` | `2,502.61` / `690.0` | Within `16 GiB` |
| Firing rates `E / PV / SOM` (Hz) | `13.626 / 30.444 / 13.887` | `13.206 / 29.676 / 12.931` | Finite, active |
| `E` 1 ms rfft PSD peak / finite | `10.0 Hz` / `True` | `10.0 Hz` / `True` | Finite PSD |
| `E` PSD bands `1-12 / 12-30 / 30-80 Hz` (`Hz^2`) | `199,627.6 / 198,158.4 / 63,244.3` | `189,869.7 / 195,093.6 / 71,747.2` | Finite band power |
| PV silencing (`VT=500, Vpeak=1000`) | `0` PV spikes | `0` PV spikes | Exact silence |
| LGN `target_layers` (`L4_Exc / L6_Exc`, Hz) | `64.569 / 46.522` | `64.569 / 46.522` | `L4_Exc > L6_Exc` |
| `record_v=False` vs `True` spike parity | `True` (`166.4 -> 33.28 MB`, `-80%`) | `True` (`166.4 -> 33.28 MB`, `-80%`) | Bitwise identical |

---

## 2. Boundary Preserved

- **Backend note:** CPU vs CUDA `E/PV/SOM` firing-rate differences (`13.626` vs `13.206 Hz` for `E`) reflect expected floating-point / atomic scatter-add nondeterminism across backends.
- **No unratified science commit:** Full 66,552-neuron `20 s` Herrera et al. (2026) parameter sweeps and `ADEX_CELL_TYPE_DEFAULTS` changes (`A03`/`S08`) remain gated on Hamm's owner ruling.
