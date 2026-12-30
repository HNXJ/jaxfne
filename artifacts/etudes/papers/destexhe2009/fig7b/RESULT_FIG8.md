# Destexhe (2009), Fig. 8: result

**Verdict: `partial` (unsigned draft, `PREREG_fig8.md`).** Four of five held-out 500-cell networks with 5% LTS cells survive the full 50 s integration (`H1_alive=True`) and exceed the circular-shift null in `[+40.0, +100.0] ms` (`H3_peak_above_null=True`), while 4 of 5 `K_no_lts` controls die within `1.70 s` (`H4_k_no_lts=True`). However, the median peak lag in `[+20.0, +150.0] ms` is `36.0 ms`, below the pre-registered `[+40.0, +100.0] ms` rebound window (`H2_peak_lag=False`).

- **Pre-registration:** `artifacts/etudes/papers/destexhe2009/fig7b/PREREG_fig8.md` (pinned in `scripts/record_hashes.json`, committed before execution at `d9688057b2aa8029e65ba614897e15446c79fad1`).
- **Receipt:** `artifacts/etudes/papers/destexhe2009/fig7b/scores/fig8_score.json` (`code_sha=d9688057b2aa8029e65ba614897e15446c79fad1`, `backend=cpu`, `dtype=float32`, `scored=true`).
- **Protocol:** `N=500` (`400 E + 100 FS`), `P_LTS=0.05`, `dt=0.1 ms`, `T=50000.0 ms`, analysis window `[2000.0, 50000.0] ms`, `bin_ms=2.0`, `lag_max_ms=150.0`, `n_null_shifts=50`, seeds `[401, 402, 403, 404, 405]`.

## Pre-registered criteria

| Criterion | Result | Value |
|---|---|---|
| `H1_alive` | `true` | `n_alive_lts = 4` of `5` |
| `H2_peak_lag` | `false` | `median_search_peak_lag_ms = 36.0` ms (window `[40.0, 100.0]` ms) |
| `H3_peak_above_null` | `true` | `n_pass_lts = 4` of `5` (`median_target_peak_val = 0.1408`) |
| `H4_k_no_lts` | `true` | `n_alive_no_lts = 1` of `5`, `n_pass_no_lts = 1` of `5` |

## Per-seed results (`lts` arm)

| Seed | `n_marked` | `survival_ms` | `alive` | `rate_e_hz` | `rate_i_hz` | `rate_lts_hz` | `cv` | `cc` | `peak_target_val` (`lag`) | `peak_search_val` (`lag`) | `peak_full_val` (`lag`) | `null_p99` | `null_max` | `peak_above_null` | `wall_s` |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---|---|---|---|---:|---|---:|
| 401 | 20 | 50000.0 | true | 49.73 | 70.67 | 73.21 | 0.0272 | -0.0046 | 0.0498 (`78.0 ms`) | 0.0498 (`78.0 ms`) | 0.0498 (`78.0 ms`) | 0.0295 | 0.0307 | true | 55.59 |
| 402 | 20 | 50000.0 | true | 64.86 | 62.88 | 62.35 | 0.0326 | -0.0089 | 0.1094 (`52.0 ms`) | 0.1094 (`52.0 ms`) | 0.1506 (`-22.0 ms`) | 0.0872 | 0.0996 | true | 37.68 |
| 403 | 11 | 4925.1 | false | 1.54 | 1.86 | 2.02 | 2.2597 | 0.1341 | null | null | null | null | null | false | 35.34 |
| 404 | 24 | 50000.0 | true | 38.46 | 39.33 | 39.77 | 2.7900 | 0.0437 | 0.1721 (`40.0 ms`) | 0.2791 (`20.0 ms`) | 0.4416 (`-4.0 ms`) | 0.0710 | 0.0771 | true | 37.56 |
| 405 | 18 | 50000.0 | true | 29.83 | 33.33 | 45.34 | 2.2947 | 0.0437 | 0.2020 (`40.0 ms`) | 0.3280 (`20.0 ms`) | 0.5047 (`0.0 ms`) | 0.0534 | 0.0561 | true | 37.47 |

## Negative control (`K_no_lts`, 0% LTS)

| Seed | `n_marked` | `survival_ms` | `alive` | `rate_e_hz` | `rate_i_hz` | `rate_lts_hz` | `cv` | `cc` | `peak_target_val` (`lag`) | `null_p99` | `null_max` | `peak_above_null` | `wall_s` |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---|---:|---:|---|---:|
| 401 | 20 | 50000.0 | true | 49.00 | 70.40 | 64.79 | 0.0288 | 0.0103 | 0.0496 (`92.0 ms`) | 0.0286 | 0.0324 | true | 37.96 |
| 402 | 20 | 1698.4 | false | 0.00 | 0.00 | 0.00 | null | null | null | null | null | false | 31.64 |
| 403 | 11 | 541.2 | false | 0.00 | 0.00 | 0.00 | null | null | null | null | null | false | 31.65 |
| 404 | 24 | 888.0 | false | 0.00 | 0.00 | 0.00 | null | null | null | null | null | false | 31.72 |
| 405 | 18 | 691.9 | false | 0.00 | 0.00 | 0.00 | null | null | null | null | null | false | 31.83 |

## Regime breakdown (diagnostic, not re-scored)

The four surviving `lts` networks split cleanly into two distinct dynamical states (consistent with the regular vs. AI split reported in `RESULT_FIG7B.md`):

1. **Asynchronous irregular (AI) regime — seeds `404` and `405`:** `cv = 2.7900` and `2.2947`, `cc = 0.0437` and `0.0437`. In both networks the full-range FS→LTS cross-correlation peaks near zero lag (`-4.0 ms`, `0.4416` for `404`; `0.0 ms`, `0.5047` for `405`) and decays monotonically across `+20.0 ms` (`0.2791`, `0.3280`) to the `+40.0 ms` boundary (`0.1721`, `0.2020`, both well above `null_p99`). Neither AI network exhibits a distinct `+70 ms` post-inhibitory rebound peak under this binned population cross-correlation estimator.
2. **Regular firing regime — seeds `401` and `402`:** `cv = 0.0272` and `0.0326`, `cc = -0.0046` and `-0.0089`. Both show peaks inside `[+40.0, +100.0] ms` (`78.0 ms` at `0.0498` for `401`; `52.0 ms` at `0.1094` for `402`). However, the `K_no_lts` control for seed `401` also settles into regular firing (`cv = 0.0288`) and produces an almost identical peak (`0.0496` at `92.0 ms`, `null_p99 = 0.0286`), showing that seed `401`'s peak does not require LTS rebound currents.
3. **Silent extinction — seed `403` (`lts`):** had the fewest marked cells (`11` vs. `18–24` in the other seeds) and went silent at `4925.1 ms`.

## Caveats

- This port does not yet reproduce a clean `+70 ms` post-inhibitory rebound peak in the AI regime under the `2.0 ms` binned population cross-correlation estimator.
- `n = 5` networks provides limited statistical power; two of four surviving LTS networks fired regularly rather than asynchronously irregularly.
- `K_no_lts` varies both `a` (`20 -> 1 nS`) and `b` (`0 -> 5 pA`) simultaneously on the marked cells, matching the `none` vs. `lts` contrast of `run_fig7b.py`.
