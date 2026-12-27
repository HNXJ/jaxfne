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

P2 + P6 public-API qualification + **P3 v2 held-out (`seeds 20–24`) surrogate-cable PASS** (`p3_v2/score_p3_v2.json`: ZOH-scaled `drive_i` + `t_ref_ms=2.0/1.0` stabilizes `lif_dt_rate_ratio=1.0064` across `0.2/0.1/0.05 ms`; `5/5` seed pass; mean `R^2`: `0.9822` `S-GT1a`, `0.8088` `S-GT1b`, `0.9819` `M-GT1` Table 4; `13/13` + `2/2` P6 tests). `prereg/P3_v2_signed.md` records HN's `2026-12-25` retrospective ruling (`artifacts/etudes/meta/VERDICT_SCALE.md`): signed after the runs as a check of our method, not as a replication. Dryad `dryad.j5r51` (`HTTP 401/403`) remains `BLOCKED`; `6 ms` RWS lag mismatch and `S-GT1b` gamma phase residual remain preserved.
