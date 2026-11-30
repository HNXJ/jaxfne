- Re-recorded the heterogeneous-emitters etude digest (`metrics_post_p048.json`) under the stable-mode `x` bounds of ±10: the HEI `P_Q` centroid moves from 35.467 to 35.702 Hz, `x` stays below 2.2 in magnitude, and rates, F–I and gates are unchanged.
- `experimental_poisson_1d` float32 solves take one iterative-refinement step on the same `lstsq` (P-073). Float32
  outputs change at float32 scale; the residual gate passes at more grids, including uniform-conductivity N=241 (layered
  forward error is not increased for N<=201; uniform GPU N=41 forward error rises 6%). Float64 and the layered rank cut above
  N~240 are unchanged. `score.json` Poisson receipt values move accordingly.
