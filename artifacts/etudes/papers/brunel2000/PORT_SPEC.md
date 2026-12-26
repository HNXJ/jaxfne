# brunel2000 port specification (P2)

Paper: Brunel N (2000), J Comput Neurosci 8:183-208, doi:10.1023/A:1008925309027.
Source record: `SOURCE_P1.md`. Every paper value below is observed there (§2-§4);
every core behaviour is observed in this tree; probe numbers are observed from
the P2 probes in this run (N=50, seed 0, dt=0.5 ms). Status per row: exact
(port equals paper), deviation (port differs, declared here), gap (paper needs
what no public path offers; settled by a test in `test_brunel2000_api.py`).

Lane route (checklist E1): `NeuronalTensor` + `RuntimeConfiguration(emitter="lif")`
-> `construct(tensor, runtime)` -> `Model.simulate(Simulation(...))` (pattern:
`tests/test_inputs_xsource_t24.py:92-99,217-231`). Estimators from
`jaxfne.analysis` (checklist E3). `Configuration.set_emitter(family="lif")`
raises; the tensor route is the only lif path
(`tests/test_emitter_family_validation_v0330.py`).

## Model form (checklist E5)

- A (state): membrane voltages V (mV), spikes; no adaptation, no conductance
  state. Paper Eq. 1: `tau dVi/dt = -Vi + R Ii(t)` (`SOURCE_P1.md` §1).
- x (input): recurrent delta arrivals plus one external Poisson channel per cell.
- h (parameters): J, g, nuext, CE, CI, D below; fixed weights (no plasticity).
- y (readout): spike rasters; `activity_regime` (rate_hz, cv_isi, label) and
  `wang_buzsaki_kappa` in `jaxfne/analysis/metrics.py`.
- Geometry: one area `net`, one layer `L0`, no spatial extent; delays are
  declared per rule, not derived from positions. The paper network is
  unstructured (random, no geometry), so this is exact.

## Per-element rows

| # | Element (paper) | Core path | Status |
|---|---|---|---|
| 1 | LIF membrane, tau=20 ms, theta=20 mV, Vr=10 mV (`SOURCE_P1.md` §2) | `NeuronType.make("E"/"PV", emitter="lif", emitter_params={tau_m_ms:20, v_thresh_mV:20, v_reset_mV:10, ...})`; fields in `LIFParams` in `jaxfne/emitters_lif.py`, applied per triple in `apply_lif_triple_param_overrides` in `jaxfne/_construct_lif.py` | exact (probe: realized columns equal the declaration) |
| 2 | Rest 0 mV, V0 unspecified (paper states no V0; cells start below threshold) | V0 = 0.0, silent with no drive (probe observed) | deviation (declared: V0=0; paper unknown, `SOURCE_P1.md` §2) |
| 3 | Absolute reset to Vr, hard refractory taurp=2 ms (`SOURCE_P1.md` §1) | Reset to `v_reset_mV` exact (`lif_step` in `jaxfne/emitters_lif.py`); hard-refractory window `t_ref_ms=2.0` holds V at reset and blocks spikes for `round(2.0/dt)` steps (`lif_step` in `jaxfne/emitters_lif.py`); lane declares `t_ref_ms=2.0` | exact (reset pinned by `test_lif_extras_zero_closed_form`; refractory pinned by `test_hard_refractory`) |
| 4 | Strictness of threshold crossing ("reaches theta") | Core spikes on strict `V > v_thresh` (`lif_step` in `jaxfne/emitters_lif.py`) | deviation (measure-zero; named, not tested) |
| 5 | No voltage floor | `v_min_mV=-1000.0`: floor never binds in range (probe: V within [0, ~40] mV at pilot drive) | deviation (declared; floor value inert unless V leaves range, checked per run by finite-V assert) |
| 6 | No adaptation, no relative-refractory tail | `eta_rp_mV=0.0, delta_sra_mV=0.0` (PCL defaults carry `eta_rp=10, tau_rp=5`, `LIF_CELL_TYPE_DEFAULTS` in `jaxfne/emitters_lif.py`) | exact after zeroing (pinned by `test_lif_extras_zero_closed_form`) |
| 7 | Recurrent weights J (E), -gJ (I), delta currents (`SOURCE_P1.md` §1) | Realized edge weight `|w_mech*g_mech|/sqrt(total_n)` mV, sign from mechanism vocabulary (`_connection_edge_weight` in `jaxfne/neuronal_tensor.py`; `_check_connection_mechanism_sign` in `jaxfne/neuronal_tensor.py`); lane sets `w_mech = J*sqrt(N)` (E), `g*J*sqrt(N)` (I); edges execute signed mV arrivals (`simulate_lif_edge` in `jaxfne/emitters_lif.py`) | exact (probe: realized E +0.1, I -0.5 mV at J=0.1, g=5) |
| 8 | Fixed indegree CE/CI per cell (`SOURCE_P1.md` §2: 1000/250) | `sampling="fixed_indegree"` with `in_degree=CE/CI` per rule (`_candidate_pairs_fixed_indegree` in `jaxfne/connectivity.py`): every post cell draws exactly that many distinct partners (`_wire_connection` in `jaxfne/neuronal_tensor.py`); self pairs excluded first when `allow_self` is unset, so the count holds on kept edges | exact (per-rule totals pinned by `test_fixed_indegree_exact_totals`; per-cell counts by `test_exact_indegree`) |
| 9 | One fixed delay D=1.5 ms on every synapse (`SOURCE_P1.md` §2) | `delay_ms=1.5` per rule, realized by round-half-up (`delay_steps_from_ms` in `jaxfne/connectivity.py`); dt=0.5 gives exactly 3 steps; edges refuse delay < 1 step (`_check_edges` in `jaxfne/emitters_lif.py`) | exact for recurrent edges (pinned by `test_uniform_delay_steps`; all 246 probe edges delay 3) |
| 10 | External drive delayed by D like recurrent input (Eq. 2 covers all synapses) | Current-route poisson applies arrivals in the step drawn (`_make_poisson_drive` in `jaxfne/_signals.py`); the external trains are stationary, independent of the network and of each other, so a shift by D leaves their joint law unchanged | exact in law (no delay key is needed or added) |
| 11 | External drive: Cext independent Poisson trains per cell, rate nuext each, amplitude J (`SOURCE_P1.md` §1) | `Simulation(poisson_drive={rate_hz: nuext, amplitude: J, counts: Cext, seed})`: per step per cell one `binomial(Cext, nuext*dt/1000)` draw, the exact sum distribution of Cext independent trains, each event injecting J (`_make_poisson_drive` in `jaxfne/_signals.py`); pinned by `test_external_drive_counts`; `target` must be `"all"` | exact (Bernoulli-for-Poisson negligible at per-train p << 1) |
| 12 | Full-scale drive rates (up to Cext*nuext = 40 kHz at point B) | Per-train `p = nuext*dt/1000` stays small at every Fig. 8 point (B: 0.02 at dt=0.5), so all four points run; `prob > 1` still refused (`_make_poisson_drive` in `jaxfne/_signals.py`), and the lane re-checks it in `build_sim` | exact (guard retained, never fires on paper points) |
| 13 | No constant background current (rest follows input only) | Undeclared triple drive defaults to 5.0 (E) / 3.0 mV per step (probe observed); lane declares `drive=0.0` on both types (probe: realized 0.0, silent no-drive run) | exact after declaration (pinned by `test_zero_drive_silent`) |
| 14 | Synaptic time constant (delta currents: none) | `StaticParams.dT_ms` required by P-023 validation but inert on the lif route (probe: dT 2.0 vs 8.0 bit-identical edges and weights) | deviation (declared-but-inert; value 2.0 ms carried for inspection only) |
| 15 | Integrator, dt, duration, seeds (paper: unknown, `SOURCE_P1.md` §2) | Exact exponential decay per step (`lif_step` in `jaxfne/emitters_lif.py`); lane default dt=0.1 ms (signed `PREREG_P3_v4.md`); P2 probes and pilots at 0.5 ms, seed 0 | deviation G4 (declared; convergence check at P3) |
| 16 | Population sizes NE/NI = 0.8N/0.2N, sparse p=0.1 (`SOURCE_P1.md` §2) | Fractions 0.8/0.2 split counts exactly (probe: 40/10 at N=50); sparse wiring via `AreaConnection(probability=0.1)` (`AreaConnection` in `jaxfne/neuronal_tensor.py`); `InterConnection` has no probability (all-to-all, `InterConnection` in `jaxfne/neuronal_tensor.py`) so the lane uses same-area `AreaConnection`s | exact |
| 17 | No autapses stated (paper silent) | Self-edges dropped by default (`allow_self` None) | deviation (declared; paper unknown) |
| 18 | Estimands: single-cell rates, CV, global frequencies (Fig. 8, `SOURCE_P1.md` §3) | `activity_regime` rate_hz/cv_isi/label + `wang_buzsaki_kappa`, Welch peak via `spectral_peak_excess` (all `jaxfne.analysis`, checklist E3; no lane-local estimator) | exact (estimator choice; values scored at P3) |

## Numerics declared (G4)

The P2 pilot below ran at 0.5 ms; to repeat it, pass `dt_ms=0.5`.

- Clock-driven, one `lif_step` per 0.5 ms bin; decay `exp(-dt/tau)` exact in
  float32; ring-buffer delayed arrivals; no sub-step spike interpolation.
- Pilot: N=1250 (NE=1000, NI=250, CE~=100, CI~=25 at p=0.1), T=0.5 s, seed 0,
  CPU, float32; outputs under `scratch/brunel2000_pilot/` (gitignored).
- Scale decision (P2): full N=12500 projects to ~15.6M edges; drive-rate cap
  (row 12) already bars points A-C at full scale on this route, so no full
  run precedes the P3 protocol decision.
