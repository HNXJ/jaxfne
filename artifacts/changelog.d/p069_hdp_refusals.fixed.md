- Fixed `simulate_adex_seed_batch` and the homeostatic E/I `simulate` route to refuse `enable_hdp=True` with a `ValueError`; both ignored the flag silently before.
- Fixed the Izhikevich `simulate` (plain, homeostasis and continuation) and `simulate_batch` routes to refuse `hdp_params` given without `enable_hdp=True` with a `ValueError` naming the keys; they ignored them silently before. The unchanged `RuntimeConfig` default parameters are still accepted, as is `noise_scale` on the plain, continuation and batch routes, which consume it with the flag off; the homeostasis routes take `noise_scale` from `homeostasis_params` and refuse it in `hdp_params`.
- Fixed `experimental_poisson_1d` accepting any `boundary` and `gauge` and only recording them in the
  manifest: it always assembles the Neumann system and takes the min-norm (mean-zero) solution, so
  `boundary="dirichlet"` returned the Neumann solution labelled Dirichlet. A `boundary` other than
  `"mean_zero_neumann"` or a `gauge` other than `"mean_zero"` now raises `ValueError` (P-070).
- Fixed two checks weaker than advertised (P-071). `build_poisson_admissibility_report` read `admissible` on a
  conductivity alone, because its validators passed on missing evidence; a gate with missing evidence now reads
  `passed: None`, `evaluated: False`, verdict `NOT_EVALUATED`, and the report reads `incomplete` (a failed gate
  wins: `not_admissible`). The E4 linearity gate G6 tested homogeneity only; it now requires additivity on Q
  and a seeded independent source and homogeneity at the negative scale -0.75, each within the float32 rounding
  bound, so a positively homogeneous nonlinearity fails it. G6 records `additivity_excess` and
  `homogeneity_excess`.
- Fixed `meg_proxy_probe` accepting and discarding `orientation_convention`: any value other than
  `"declared"` now raises `ValueError` (P-072). Known label, unchanged: `run_observation_suite` records as
  `meg_relative` the EEG leadfield with random sign flips.
