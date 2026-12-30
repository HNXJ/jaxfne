# GSDR 2026 Fig. 6 (`6E, 6F, 6G`): physical-boundary and pilot diagnostic

**Status:** unscored diagnostic (base `4a846e8e0dfa8e7b46a89385578590b1c4ba3e37`, CPU `float32`). Does **not** alter the pinned signed `P3` fit (`../../RESULT_P3_fit.md`, `FAIL`, `0/5`). Panels `6E`, `6F`, and `6G` remain **`recovery open`**.  
**Receipt:** `scores/fig6_boundary_sweep.json`.  
**Seeds untouched:** held-out trial seeds `14..18` and confirmation optimizer seeds `21..25` were not run.

## 1. Hard physical floor on absolute `G2` (`kappa_500_1000 < 0.1`)

A 160-point 2D `(g_AMPA_scale, g_GABAa_scale)` sweep (`8 x 5` grid per `(morphology, stim_amp)`, multiplying `init_conductances(PRNGKey(1))` over pilot trial seeds `1, 2, 3` plus baseline `amp=0.0`) shows that absolute `kappa_500_1000 < 0.1` is **unreachable** in healthy, coupled, in-band (`5-50 Hz`) networks under the fixed `120 Hz` sine stimulus on 18/36 E cells:

- **Uncoupled floor (`sa=0, sg=0`, all synapses off):**
  - `single`: `k_stim = 0.114` (`stim=0.6 nA`), `0.112` (`stim=1.0 nA`).
  - `reference`: `k_stim = 0.115` (`stim=0.6 nA`), `0.101` (`stim=1.0 nA`).
- **`reference` (80 grid points):** **`0 / 80`** reach `k_stim < 0.1`.
- **`single` (80 grid points):** only one non-silent point (`sa=0.003, sg=0.001`) reaches `k_stim < 0.1`, and it is a runaway artifact (`rate_penalty = 7.80e44` at `stim=0.6`, `1.52e45` at `stim=1.0`). All other `k_stim < 0.1` points on `single` are silent (`rate = 0 Hz`).

## 2. Relative stimulus desynchronization on `reference` (4-compartment cell)

The paper claims a **relative fall** of `kappa` during the stimulus rather than absolute `kappa < 0.1`. On `reference` (`stim=0.6 nA`), relative desynchronization occurs across the upper-conductance region, and `G3` (`5-50 Hz`) is reachable:

| `sa` | `sg` | `k_base` | `k_stim` | `dk` | `rate (Hz)` | `psd` |
|---|---|---|---|---|---|---|
| `1.0` | `1.0` | `0.929` | `0.604` | `-0.325` | `72.34` | `3.399` |
| `0.1` | `1.0` | `0.660` | `0.237` | `-0.423` | `49.26` | `3.309` |
| `1.0` | `0.01` | `0.479` | `0.153` | `-0.326` | `33.61` | `3.053` |
| `0.003` | `1.0` | `0.108` | `0.158` | `+0.050` | `23.83` | `2.132` |

On `single`, `k_stim >= k_base` at nearly every non-collapsed point (`dk = +0.03` to `+0.44`).

## 3. AD finiteness check

- **`single`:** `jax.value_and_grad` of `psd_mean_voltage` loss through `simulate_hh` is **all-finite** (`0` NaN, `0` Inf, `wall = 5.63 s`, `loss = 4.46`, `l2_norm = 107498.85`, `max_abs = 20167.93`, `median_abs = 1223.62`).
- **`reference`:** raises `TracerArrayConversionError` when `edge_weight_uS` is traced in the un-jitted helper (one numpy conversion).

## 4. Equal-budget 5-arm pilot on `reference` (`seed 0`, `10` gens, `pop = 4`)

Log-space parameterization `g = clip(g0 * exp(u), 1e-4, 10.0)` uS initialized at `u = 0`, sign-of-momentum inner step (`lr=0.2, momentum=0.4`) matching `HNXJ/GSDR`'s `SDR` invariance to the `~1e9` rate penalty, `gsdr_mcdp_transform(a_rule="authors", reset_inner_state=True, deselection_threshold=3.0, checkpoint_n=5, a_dynamic=True, lambda_schedule="constant")`, `misc/main.py` loss (`990 * psd + 9 * rate_penalty`, no kappa term), `stim = 0.6 nA`, pilot trials `base + s1 + s2`. *(Seed `1` hit the 900 s wall cap after seed `0` completed all four optimizing arms.)*

| Arm | `g9` loss | `psd` | `pen` | `rate (Hz)` | `k_base -> k_stim (dk)` | `med gAMPA / gGABAa` | `G3` / `G2_rel` |
|---|---|---|---|---|---|---|---|
| `K_zero` (`u=0`) | `1.04e10` | `3.493` | `1.16e9` | `70.80` | `0.929 -> 0.605 (-0.324)` | `2.73 / 5.92` | fail / fail |
| `gsdr_mcdp` | `2.089e9` | `3.208` | `2.32e8` | `69.09` | `0.916 -> 0.604 (-0.311)` | `2.04 / 5.65` | fail / fail |
| `K_nostoch` | `2.361e9` | `3.339` | `2.62e8` | `69.12` | `0.943 -> 0.597 (-0.346)` | `1.91 / 5.41` | fail / fail |
| `K_nomcdp` | `2.787e9` | `3.164` | `3.10e8` | `69.43` | `0.989 -> 0.598 (-0.391)` | `2.02 / 5.77` | fail / fail |
| `K_rand` | `2.826e9` | `3.225` | `3.14e8` | `69.71` | `0.931 -> 0.597 (-0.334)` | `0.81 / 6.62` | fail / fail |

**Conclusion:** Although `gsdr_mcdp` lowers the loss ~5× (`1.04e10 -> 2.09e9`), `K_nostoch` (`2.36e9`, identical through `gen 4`), `K_nomcdp` (`2.79e9`), and random search `K_rand` (`2.83e9`) achieve comparable reductions and all stay trapped at `~69-70 Hz` (`k_stim ~ 0.60`). Because no arm enters `G3` (`5-50 Hz`) or breaks away from `K_nostoch`/`K_rand`, panels `6E`, `6F`, and `6G` stay **`recovery open`**.
