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

P2: library-path LIF stand-in + core `emitter="rate"` multi-layer two-area B8
seed-0 pilot + linearized eigenmode/transfer-function & pole-residue analysis
($H(s)=\sum_j (C v_j w_j^\top B)/(s-\lambda_j)$ validated against `emitter="rate"` PSD
`r=0.949`; gamma mode `31.10 Hz` (`Q=0.470`) has `62x` FF residue, alpha mode `7.89 Hz`
(`Q=0.476`) has `74x` FB residue — strongly damped noise-driven resonances ($Q<0.5$), not
autonomous oscillations — and orthogonal $C_\perp$ cancels gamma residue `>5e14x` with
identical poles in `CALIBRATION.md`; `15/15` tests in `test_mejias2016_api.py`). No scored
run; Supplementary Methods weights remain open (G6).
