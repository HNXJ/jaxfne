## Question

Does the jaxfne core reproduce the Reference Weighted Sum (RWS) LFP proxy of
Mazzoni et al. (2015, PLoS Comput Biol 11(12):e1004584):
`Norm[AMPA(t - 6 ms) - 1.65 * GABA(t)]` explaining > 90% of multicompartment
LFP variance (88-91% across 1-3 spikes/ms thalamic input), the proxy ranking
(`sum |I| > -GABA > AMPA > sum I, Vm > FR`), and gamma peak tracking (Fig. 7C)?

## Model summary

A current-based LIF network (`N_E = 4000`, `N_I = 1000`, `p = 0.2`,
`V_thr = 18 mV`, `V_reset = 11 mV`, `tau_m = 20/10 ms`, `tau_ref = 2/1 ms`,
`1 ms` delay) driven by thalamic Poisson input (`0.5..3, 6 spikes/ms`). Proxies
use `jaxfne.fields.exponential_synaptic_trace`; multi-depth ground truth uses
`jaxfne.fields.kernel_lfp` with `hagen2016_cell("L23E")` as declared substitute
ground truth S-GT1 until Dryad/LFPy 3D data is evaluated.

## Source record

`artifacts/etudes/papers/mazzoni2015/SOURCE_P1.md` (P1) and `PORT_SPEC.md` (P2).

## Status

P2: library-path runner (`mazzoni2015_api.py`), unit tests (`test_mazzoni2015_api.py`, `9/9`),
B8 seed-0 pilot, held-out `M0/M1/M2`, and physically constrained cable modal reduction
`M3` ($H(\omega)=L(G+i\omega C)^{-1}B$, `CALIBRATION.md`: exact Gram-matrix $H_2$ energy
captured by 3 modes including cross-terms is `97.81%` on `S-GT1a` and `97.44%` on
`S-GT1b`, vs `98.06%`/`98.63%` diagonal-only; `M3_K3` with `7` params/depth matches
`M2`'s `163` FIR taps at `R^2=0.982` on `S-GT1a` and `0.807–0.854` on distal `S-GT1b`
across 3 held-out seeds, with remaining `~22°` distal gamma phase error), and draft
`PREREG_P3.md` (unsigned). No scored run.
