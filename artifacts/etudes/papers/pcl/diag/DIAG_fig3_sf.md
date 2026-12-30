# PCL Fig. 3 `3c frequency` & `3d frequency`: Recovery Audit & Diagnostic

**Status:** Both panels remain **`recovery open`** (no recovery promotion; pinned v4/v5 results unchanged).  
Audit performed read-only against the authors' archived code (`Predictive-Coding-Light_code/PCL_Python_Analysis/tuningCurves.ipynb`, `src/spiking_network/analysis/network_statistics.py`), `runs/fig3_cSTDP3/`, and `diag_runs/fig3_cSTDP3_nolocal/`.

## Summary

| Panel | Strict v5 (`even` phases `0,2,4,6,8`) | Authors' literal notebook (`phases 0–4`, `S5`) | Best sensitivity | Decision |
|---|---|---|---|---|
| `3c frequency` (simple) | `10/16 (0.625)`, `SSE/flat = 1.50` (`FAIL`) | `0.625`, `SSE/flat = 1.61` (`FAIL`) | `all 0–9`: `0.688, 1.04` (`FAIL`); `S7` (`62.5 ms`): `0.688, 1.48` (`FAIL`) | **`recovery open`** |
| `3d frequency` (complex) | `12/15 (0.800)`, `SSE/flat = 0.52` (`FAIL` guard by `0.02`) | `0.733`, `SSE/flat = 0.89` (`FAIL`) | `all 0–9` (`S4`): `0.800, 0.49` (`PASS`); `S7` (`62.5 ms`): `0.800, 0.48` (`PASS`) | **`recovery open`** |

## Key Findings

1. **Authors' notebook configuration (`tuningCurves.ipynb`):**
   - Uses **5 phases** (`surr_angles = [0, 1, 2, 3, 4]`, lines `103, 116, 169, 375, 750`), not `even` (`0,2,4,6,8`, v5 assumption A1) and not `all` (`0–9`).
   - Defines `start = 62500` µs (`62.5 ms`, lines `88–89, 113–114`), but `tuningCurvesOutputSine` (`network_statistics.py:1021–1073`) does **not** apply `start`/`end` — it counts all spikes in `visualize_potentials(...)`. `start`/`end` are only used by `sineTimeResponse` (`plot_polarity`).
   - `fig3_v5_t2.py` already matches `plot_fqcy` on the spatial-frequency axis (`(20 - sf*) / (20 - i)`), preferred-phase restriction for simple cells, normalization by `spikes_ag_0`, and rounding bin width `0.1`.
   - Simple column `2560 = 40 * 64` matches `(4, 4)` on the `9×9` grid; complex `#240` does not match `column * 32 + 0` (unconfirmed).

2. **Why `3d frequency` (complex) stays `recovery open`:**
   - Although `S4` (`all phases 0–9`: `0.800`, `SSE/flat = 0.49 <= 0.50`) and `S7` (`62.5 ms`: `0.800`, `SSE/flat = 0.48 <= 0.50`) marginally clear the guard, neither matches the authors' literal `tuningCurvesOutputSine` call (`S5`, phases `0–4`, fails badly at `0.733, 0.89`).
   - Single-column spread (`SSE = 0.14–1.09`) exceeds the `0.02` margin, and the authors' exact complex column remains unconfirmed.
   - Note that a strong mechanism-removal control already exists on disk (`diag_runs/fig3_cSTDP3_nolocal`, `--inhibition no-local`, tree-drift-excluded): complex `R_ori` collapses `5.297 -> 1.188` and complex `T2` collapses `12/15 (0.800), SSE 0.204 -> 2/15 (0.133), SSE 2.567` (flat tuning).

3. **Why `3c frequency` (simple) stays `recovery open`:**
   - Fails under every phase subset (`even`, `all`, `0–4`), every sensitivity (`S6`, `S7`), and all 25 `(phase × simple column)` combinations (`SSE = 0.17–0.38` vs guard `0.117`).
   - Two structural causes block recovery: (a) a flat line at Fig. 3c's mean already passes `15/16` points within tolerance, making the `0.5 × SSE_flat` shape guard unreachable for a flat panel; and (b) simple-cell level offset tracks complex-layer local inhibition (`no-local`: `15/16`, offset `0.034`; `full`: `10/16`, offset `0.095`; `local-only`: `3/16`, offset `0.308`; `no-local-simple`: `9/16`, offset `0.108`), so no single inhibition setting satisfies both Fig. 3c and Fig. 3d.
