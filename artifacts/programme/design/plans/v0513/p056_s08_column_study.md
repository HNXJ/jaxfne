# `P-056` / Revised `S08` Four-Class AdEx Column Study (`A03`, `0.5.13`)

Receipt: `/mnt/f/warehouse/jaxfne/v0513_campaign/p056_s08_column_receipt.json` (`sha = 3baad521 + uncommitted A03/D02 working tree`, `N = 4,000`, `5` seeds `0..4`, `T = 12.0 s` = `2.0 s` settle + `10.0 s` Welch, `dt = 0.1 ms`, RTX A4000 CUDA `Regime HI`, `wall_s = 1840.81 s`, `nvidia-smi` clean).

---

## 1. Reference-Grounded Four-Class Model & Anatomy

- **AdEx `ADEX_CELL_TYPE_DEFAULTS` (`jaxfne/emitters_adex.py:37-58`):**
  - `E`, `PV`, `SOM`: preserved bit-identically from Tahvili, Vinck & di Volo (2026) Table 1 (`doi:10.1371/journal.pcbi.1014378`).
  - `VIP`: added from Prönneke et al. (2015) Table 1 L2/3 VIP (`doi:10.1093/cercor/bhv202`: `R_in = 404.7 MOhm -> gL_nS = 2.47`, `tau_m = 21.4 ms -> C_pF = 52.9`, `EL_mV = Vreset_mV = -66.3`, `VT_mV = -38.2`), with `Delta_mV = 2.0, tauw_ms = 500.0, a_nS = 0.0, b_pA = 20.0, Tref_ms = 5.0`.
- **Anatomy & connectivity:** 17 Billeh et al. (2020) populations (`jaxfne.billeh2020`, `doi:10.1016/j.neuron.2020.01.040`) across explicit `L1` (`i1H -> VIP`), `L23`, `L4`, `L5`, `L6`; Hagen et al. (2016) `kernel_lfp` (`SOURCE_BOUNDS_UM = (0.0, 81.6, 587.1, 922.2, 1170.0, 1491.7) um`, `doi:10.1093/cercor/bhw237`) with explicit apical (`[0, soma - 20] um`, primary) and basal (`[soma + 20, 1491.7] um`, sensitivity) placement (`min_j max_t |K_j(t)| > 1e-7`, avoiding whole-cell cancellation `< 1e-12`).
- **Zero-recurrence engagement (`T = 1.0 s`, `2x` drive):** `E` `8.58 -> 22.29 Hz` (`2.60x`), `PV` `46.09 -> 85.10 Hz` (`1.85x`), `SOM` `10.16 -> 19.50 Hz` (`1.92x`), `VIP` `22.93 -> 47.08 Hz` (`2.05x`).

---

## 2. Five-Seed Matched-Control Results (`N = 4,000`, `12 s`)

| Condition | `R_L5` (mean ± SD) | `R_L6` (mean ± SD) | `L5` Prominence | `L6` Prominence | Paired `p_holm` vs `S08` (`R_L5` / `R_L6`) |
|---|---:|---:|---:|---:|---|
| **`S08_4class_full`** (4-class + explicit `L1` + `iSTDP`) | `5.399 ± 0.521` | `3.231 ± 0.214` | `1.676` | `1.582` | — |
| **`C_cellular_3class`** (`VIP` -> `SOM` defaults) | `6.000 ± 0.554` | `3.847 ± 0.237` | `1.810` | `2.416` | `0.481` / **`0.0418`** (`dz=-2.03`) |
| **`C_anatomical_merged_L1`** (`i1H` merged in `L23`) | `4.547 ± 0.621` | `2.934 ± 0.145` | `1.565` | `1.342` | `0.318` / `0.0768` (`dz=+1.55`) |
| **`C_connectivity_istdp_off`** (`eta = 0`) | `4.954 ± 0.562` | `3.129 ± 0.223` | `1.547` | `1.573` | `0.481` / `0.527` |
| **`C_connectivity_fixed_grown`** (`eta = 0`, grown `W`) | `4.733 ± 0.706` | `3.116 ± 0.167` | `1.585` | `1.668` | `0.481` / `0.227` |

- **Basal sensitivity (`S08_4class_full` seed 0):** `basal_R_L5 = 2.902`, `basal_R_L6 = 7.213`; physiological firing rates (`E = 0.88, PV = 12.32, SOM = 5.88, VIP = 4.84 Hz`; `L1 = 4.58, L23 = 1.03, L4 = 1.19, L5 = 1.67, L6 = 5.34 Hz`).
- **Shuffle null (`100` permutations/seed):** `shuffle_99_L5 = 2.322–2.522`, `shuffle_99_L6 = 2.970–3.336` across all `5` seeds (`0/5` seeds exceed the 99th-percentile prominence null).

---

## 3. Scientific Disposition (`P-056`)

**`BOUNDED — DEEP_POWER_PRESENT_NO_RHYTHMIC_PEAK`:** With explicit dipole placement (`|H(15 Hz)|` verified non-zero across all contacts) and active deep layers, `R_L5 = 5.40 ± 0.52` and `R_L6 = 3.23 ± 0.21` exceed `0.05` (`p_056` `R < 0.005` deficit was a whole-cell cancellation / silent-deep-layer artifact), with a statistically significant **cellular** `VIP` vs `SOM` shift on `R_L6` (`n = 5`, `p_holm = 0.0418`). However, under unpatterned Poisson drive, `8–25 Hz` peak prominence (`1.676 / 1.582`) does **not** exceed the 99th-percentile spike-time shuffle null (`2.322–2.522` / `2.970–3.336`).
