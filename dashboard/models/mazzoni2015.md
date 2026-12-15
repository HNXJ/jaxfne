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

P2 + P6 public-API qualification (`api-qualified`): library-path runner (`mazzoni2015_api.py`), unit tests (`9/9` + `2/2` P6), B8 seed-0 pilot, and P6 fresh-seed (`100, 101`) `emitter="lif"` + `kernel_lfp` qualification (`p6/score_p6.json`: `0.5 spikes/ms` silent `0.0 Hz`, `H2` `97.81%`/`97.44%`, `M3_K3` `R^2=0.9790` on `S-GT1a` and `0.7753` on `S-GT1b` vs `163` FIR taps in `M2`), plus unsigned `prereg/P3_v2_draft.md`. Dryad/LFPy 3D oracle, `6 ms` RWS lag mismatch, and `~22°` distal gamma phase residual remain preserved; no scored P3 run.
