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

P2: library-path runner (`mazzoni2015_api.py`), unit tests (`test_mazzoni2015_api.py`, `7/7`),
B8 seed-0 pilot and held-out nested transfer analysis (`M0/M1/M2` under substitute cable
benchmarks `S-GT1a`/`S-GT1b` in `CALIBRATION.md`: `M2` raises held-out $R^2$ from `0.531` to
`0.985` on `S-GT1a` and from `0.134/0.515` to `0.815` on distal-filtered `S-GT1b`, cutting
spectral MAE to `0.09–0.30` decades), and draft `PREREG_P3.md` (unsigned). No scored run.
