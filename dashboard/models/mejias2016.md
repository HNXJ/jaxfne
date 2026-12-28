## Question

Does the jaxfne core reproduce the laminar multi-area circuit of Mejias, Murray,
Kennedy and Wang (2016, Sci Adv 2(11):e1601335): gamma (~40 Hz) in supragranular
and alpha (~10 Hz) in infragranular Wilson-Cowan modules, their interlaminar
coupling (gamma power entrained to alpha phase, alpha tied to supragranular
suppression), and the 30-area functional hierarchy from frequency-dependent
Granger causality (FF gamma, FB alpha; SLN correlated with DAI/mDAI)?

## Model summary

A laminar network of 30 macaque visual cortical areas on tract-tracing anatomy
(directed FLN weights, SLN laminar patterns, wiring-delay propagation; graph
density about 66%). Each area holds two Wilson-Cowan excitatory-inhibitory
modules: L2/3 with noise-driven gamma and L5/6 with alpha/low-beta, coupled by
L2/3E-to-L5E excitation and L5E-to-L2/3I inhibition. Feedforward projections run
L2/3E to L2/3E; feedback runs L5/6E to all four target populations, weighted
toward infragranular. Stimulus currents used: I = 8 background with I = 8 to V1
L2/3E for the full network; laminar-specific inputs (specificity S up to 8) move
areas in the functional hierarchy.

## Source record

`artifacts/etudes/papers/mejias2016/SOURCE_P1.md` (P1): equations in symbols,
the target-figure parameter set (I values, bands 30-70 and 8-15 Hz, 30 named
areas, SLN 1/0 scale, DAI/mDAI definitions), the Fig. 2, 3, 6 and 7 claims with
the paper's numbers, and the gaps (no rate emitter, no Granger estimator,
unreachable supplement, login-walled anatomy files).

## Status

P2 + P6 public-API qualification + **P3 v2 held-out (`seeds 20–24`) local/two-area PASS** (`p3_v2/score_p3_v2.json`: `5/5` finite, `VAR(12)` stable, `5/5` seed-level pass, `mean_DAI_gamma=+0.3565`, `mean_DAI_alpha=-0.4712`, `mean_mDAI=+0.4139`; `17/17` + `2/2` P6 tests). `prereg/P3_v2_signed.md` records HN's `2026-12-25` retrospective ruling (`artifacts/etudes/meta/VERDICT_SCALE.md`): signed for the two-area model only, after the runs; the 30-area model stays not run; known weak point: gamma effect `-0.0443` at seed `101`. The recorded float32-versus-float64 difference of `0.0` was vacuous (the run used float32); the float64 audit gives a relative difference of `3.07e-9` (seed 20) and `3.28e-9` (seed 100) (`p3_v2/float64_audit_addendum.json`).

The 30-area run is not done. The authors' public repository holds the weighted feedforward and feedback fractions for the 30 areas; only the inter-area distances are missing.

Fig. 4 (2026-12-24, unsigned criteria committed before the run): driving V1 raises V4 gamma, and driving V4 lowers V1 gamma and raises V1 alpha, in jaxfne and in a NumPy transcription of the authors' code; without the connections none of this happens. A constant input of the same mean gives 41 to 44 % of the V4 gamma rise, all of the V1 gamma drop, and a share of the V1 alpha rise on which the two routes disagree (`fig4/RESULT_FIG4.md`).

Fig. 3 (2026-12-24, unsigned criteria committed before each run): with deep input raised from 4 to 10, superficial gamma and firing fall and superficial gamma follows deep alpha phase, on both routes and only with the connections between layers. The rise of deep alpha passes in jaxfne only and is larger without the connections. A first run with input 6 to 10 and shorter trials did not hold (`fig3/RESULT_FIG3.md`).
