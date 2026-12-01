# jaxfne issue log

Open issues only. Closed entries (I-001…I-014, P-001…P-010, P-013..P-015, P-021..P-026) and
their verdicts are archived byte-for-byte at
`artifacts/archive/0.5.x/ISSUE_LOG_2026-09-27.md` and `artifacts/archive/0.5.x/issues_closed.md`.
A new issue takes the next free P-ID; a solved issue gets a resolution line, then moves to a dated
closed batch beside them (`artifacts/archive/0.5.x/issues_closed_<date>.md`, pinned write-once like
`issues_closed.md`; P-035 and P-036: `issues_closed_2026-10-20.md`; P-038, P-039, P-041 to P-044:
`issues_closed_2026-10-25.md`; from 0.5.8 the batches sit in `artifacts/archive/0.5.x/issues_closed/`,
P-037: `issues_closed_2026-10-26.md`; P-045, P-046, P-049, P-050: `issues_closed_2026-10-27.md`; P-048, P-051, P-054:
`issues_closed_2026-11-03.md`; P-040, P-057 to P-065: `issues_closed_2026-11-21.md`; P-066:
`issues_closed_2026-11-22.md`; P-068: `issues_closed_2026-11-23.md`; P-067, P-069 to P-074, P-077: `issues_closed_2026-11-30.md`).

Entry fields: date, type (`BUG` `FRICTION` `DOC` `PERF` `SCIENCE` `IDEA`),
area, observation, severity, minimal reproduction, expected, actual, evidence,
possible future change.

## Open

### P-078

- Date: 2026-11-30. Type: BUG (two baseline ports). Area: `artifacts/runs/benchmark/b1/b1_brian2.py` `_build_M1`,
  `b1_nest.py` `_build_M2`. Severity: high for T-87 (the Stage 1 validity stop at f9db7575: 39 INVALID).
- Observation: (1) Brian2 M1 checked the threshold before the step's input (`synapses` slot) with forward Euler, so each
  input was decayed once before comparison: effective threshold θ + θ·dt/τ = θ + J. (2) NEST `izhikevich` adds a spike
  weight to V; the lane and Brian2 jump by w·dt, so NEST M2 coupling was 10x.
- Evidence (session runs, seeds 1-5 unless noted; scripts not kept):
  - Independent references: Siegert rate, external drive only, 3.226 Hz; self-consistent N 100/1000 3.28/3.82 Hz.
    Numpy model of the discrete process, external only: decay-input-threshold with exact decay 3.39 Hz; Brian2's order
    with Euler 2.75 Hz, against Brian2 measured 2.72 Hz (steady state).
  - Brian2 fixed (exact, input `before_thresholds`): external only 3.36 Hz; recurrent, the validity window [0, 1 s],
    N 100/1000 3.11±0.22/3.63±0.04 Hz. Against these, jaxfne 3.23/3.35 (+3.9%/−7.6%) and NEST 3.14/3.55 (+1.0%/−2.1%)
    are within tol 0.2. Moving the input to `before_groups` changes nothing (input is still decayed before the check).
  - NEST M2 with weights x dt, seeds 1-3: N 100/1000 5.96/6.60 Hz against Brian2 6.00/6.51 Hz; unscaled 6.75/512 Hz.
  - jaxfne: decay, input, threshold (`jaxfne/emitters_lif.py:353-358`). Residual: jaxfne M1 N1000 3.35 Hz is 12% below
    the Siegert self-consistent 3.82 Hz (diffusion limit) and 7.6% below fixed Brian2. Cause unknown. Correction
    2026-11-30 (Opus and Gemini Neon reviews, checked against the code): the earlier text said jaxfne keeps
    integrating V during refractoriness; it holds V at `v_reset_mV` and discards input in the window
    (`emitters_lif.py:340-344, 364, 396`), as NEST does, so it does not explain the residual. Open check: the
    external-drive-only jaxfne rate against the numpy discrete-process model (3.39 Hz), then a one-neuron
    refractory-duration parity check against NEST and Brian2.
  - Independent review ACCEPT (session message): reproduced Siegert, fixed Brian2 M1 3.107/3.625 Hz, fixed NEST M2
    6.10/6.49 Hz (seeds 1-3, `run_cell`), and red-first on both tests.
- Fix: both builds corrected, red-first tests in `test_b1_baselines.py`. The Stage 1 receipts stay as recorded.
- Open (Hamm): a scored rerun of the 19 baseline cells and `--check-validity` with the fixed ports changes the
  reference after the outcome was seen, so it needs a declared prereg amendment. Closes when: that rerun reads VALID or
  its failures are explained.
- Ruled 2026-11-30 (Hamm: "proceed with recommendations until the full release gate"): declared as
  `PREREG_B1_0510_amendment5.md`; N = 1e4 authorized; scored run at the 0.5.10 candidate SHA.
- Resolved 2026-12-01: the scored baselines at the fixed ports read VALID; `--check-validity` 155 VALID, 0 INVALID,
  0 UNKNOWN (`artifacts/runs/benchmark/b2_0510/validity.txt`, receipts a57b714f, validation 2364fb64). The jaxfne
  M1 residual against Siegert moves to task-m1siegert. Moves with the next closed batch.

### P-075

- Date: 2026-11-25. Type: SCIENCE. Area: AT-10-N20 atlas (`artifacts/atlas/at10_n20_055.py`; tracked result
  `artifacts/atlas/results/at10_n20_055.json`; receipt `artifacts/publication/atlas/AT-10-N20/atlas_run.json`, bound to
  474c4065). Severity: medium (the 0.5.10 atlas numbers and F2 would come from a superseded default).
- Observation: at HEAD the CPU run reproduces itself (two runs equal except `wall_s`) but not the tracked file:
  baseline 9.1736 vs 9.2374 Hz, hebbian_hdp 8.9989 vs 9.0911, noisy_hdp 9.1730 vs 9.2393; `n_significant` 11, 8, 11
  unchanged. The CPU run at the tracked commit `cd4453bd` reproduces the tracked rates exactly. The tracked JSON has
  no `h_space` block (the CPU runs have 18; `ab2cd208`), and its `psd.method` is `jaxfne.vis.core.welch_psd nperseg=256`
  where the runs write `scipy.signal.welch nperseg=256`. The GPU is not reproducible: at HEAD, GPU run 1 equals the CPU
  rates; GPU run 2 gives baseline 9.1738, hebbian 9.0190, noisy 9.1800 with `n_significant` 12 (`gpu_head_run1.json`,
  `gpu_head_run2.json`).
- Cause (bisect, 19 CPU runs on baseline rate, both boundaries checked): the first commit that moves the rates is
  `b1d9dfe1` (T-R28 wave 2, Izhikevich: default `u0 = b * v0` per cell, the P-048 ruling of 2026-10-28, and an
  instantaneous receptor). The runner does not set `u0`, so the default reaches the result. Which of the two changes
  moves the rates is not separated. Monotonicity between the boundaries is assumed, not shown.
- Also: 18 `h_space.stability` verdicts (assay and replicates 0-1, 6 arms each) pool to PERSISTING 7, RETURNING 11,
  DIVERGING 0 at `cd4453bd`, and PERSISTING 4, RETURNING 9, DIVERGING 5 at HEAD. The assay seed alone goes PERSISTING
  2 to 1, RETURNING 4 to 3, DIVERGING 0 to 2. Also shifted, not previously reported: `n_significant_vs_null` 16, 11, 16
  to 15, 10, 15; `null.rate_hz` 8.8564 to 8.7568; `null.threshold_hz` 2.7245 to 3.6327. The row-level SUPPORTED
  criterion is in neither the runner, the results file, nor the atlas, plan, fact or todo files searched, so whether the
  row verdict changes is unknown.
- Expected (superseded by the ruling below): AT-10-N20 regenerated at the frozen candidate SHA into a new bundle path (the generator refuses an existing
  AT directory), with the default change and the row criterion stated, and F2 rendered to a new file. Or Hamm rules
  that the atlas pins the pre-P-048 default, which is a runner change. Closes when one is recorded with its numbers.
- Ruling (Hamm 2026-11-29): regenerate at the P-048 default (the first option). Closes when the new bundle at the
  candidate SHA records its numbers, the default change and the row criterion.
- Resolution 2026-11-30: rerun at `6a267096` (package `jaxfne/` identical to the 0.5.10 candidate `f6dff59f`; the
  only runner change is `bc882ad0`, the manifest's jaxfne version) into `artifacts/publication/atlas/v0.5.10/AT-10-N20/`;
  the superseded 474c4065 bundle is deleted (git keeps it). Numbers: the rates, `n_significant`, vs-null counts and null
  block above (Observation, HEAD values) reproduce exactly; panel shas `4074457f`, `1f4cb9f2`, `98cfef4d`; environment
  jaxfne 0.5.10, jax 0.10.2. Default change: `b1d9dfe1` (P-048 `u0 = b * v0`, instantaneous receptor). Row criterion:
  `artifacts/publication/publication_claim_ledger.json` CL-22 (spec, seed, threshold, verdict consistency; config_hash
  `d6b789521dbf3ad6`, 1000 neurons, 68620 edges, spec_digest `b4e6945a`) and CL-26 (declared assay verdicts: H0 arms
  NO_LASTING_EFFECT, kicks STABILIZED) both hold, SUPPORTED unchanged; CL-26 null numbers updated (8.757, 3.633).
  F2 rendered from the new receipt to `artifacts/publication/atlas/v0.5.10/F2/` (0 mismatches over 1000 neurons,
  1000 positions, 68620 edges, 576 classes).
- Evidence: `artifacts/_temp/p075_evidence/` (gitignored: `cpu_a.json`, `cpu_b.json`, `cpu_base_cd4453bd.json`,
  `gpu_head_run1.json`, `gpu_head_run2.json`, and the three bisect result files). The bisect driver is outside the repo.

## Moved to 0.5.11 (Hamm 2026-11-23, plan §10.3 item 2)

Not open for 0.5.10. Each entry keeps its closing check; it returns to Open when 0.5.11 starts.

### P-076

- 2026-11-30 (Hamm: "proceed with recommendations until the full release gate"; O-P076 recommendation): moved
  to 0.5.11. Closes when: a bounded parity test (`return_state=True` vs none, V_m rtol stated with its measured
  ulp bound) passes on jax 0.10.2 and jax 0.11.x.

- Date: 2026-11-28. Type: FRICTION. Area: `simulate(..., return_state=True)` (`jaxfne/_model_simulate.py`, the
  continuation path) on jax/jaxlib 0.11.2, CPU, float32. Severity: low (1 ulp; output-only parity is not bitwise).
- Observation: on the `_small_model` fixture of `tests/test_hdp_zero_rule_public_identity.py` (n 40, 20 ms, dt 0.5,
  seed 0, `recurrent_backend="edge_list"`), `return_state=True` moves 1 of 1600 V_m values by 1 ulp (-68.7956314 vs
  -68.7956390) against the same run without it; 0 differ on jax 0.10.2. Hosted 3.15 leg of release_ci 46220025840;
  reproduced in `~/.venvs/py315`. Cause inferred: `return_state` opts into the continuation path, another compiled
  graph, and XLA 0.11 reassociates it.
- Applied: the backend-selection test now compares two `return_state=True` runs (b0d762a4).
- Possible change: a bounded parity test (`return_state` vs none, rtol about 1e-6) if parity is a public promise.

### P-047

- 2026-11-23 (Hamm): kept as designed, moved to 0.5.11. Closes when: the selector docs state that `"all"` is
  not a wildcard and `test_connections_no_match_marked_compiled_no_edges` still passes.

- Date: 2026-10-26. Type: FRICTION. Area: `Configuration.connections` selectors. Severity: low.
- A rule with `target={"cell_type": "all"}` compiles 0 edges on both compilers (`{}` selects every
  cell). It is recorded, not silent: the rule's status reads `compiled_no_matching_edges`, a design
  pinned by `test_connections_no_match_marked_compiled_no_edges`. A refusal would reverse it and break
  that test (9C-E1 core packet, 2026-10-27); left as is. An `"all"` value is not a wildcard.

### P-052

- Status 2026-11-03: the implementation part is closed (sigmoid_beta, 2026-10-27, below); open is only
  whether the surrogate gradient is fit for training (Hamm, deferred to 0.5.10). Proposed closing check
  (external audit 2026-11-03): surrogate-based optimization improves a prespecified forward-model loss on
  held-out tasks across seeds and horizons; agreement with finite differences is neither necessary nor
  sufficient.
- Date: 2026-10-27. Type: SCIENCE. Area: gradient path of the Izhikevich dense route
  (`jaxfne/optim/handles.py`, `SurrogateConfig` in `_runtime_config.py`). Severity: high for any
  training or credit-assignment claim; none for forward simulation.
- The hard spike threshold carries no derivative, and the surrogate exists only at the loss
  (sigmoid soft rate on `V_m`); `SurrogateConfig` is a declaration only. So the gradient never
  crosses from one neuron to another through `W . spikes`. Reproduction
  (`scripts/perf/recurrent_grad_check.py`, N=20 E/PV, 2000 steps, float64, CPU): Jacobian of
  per-neuron mean `V_m` w.r.t. per-neuron `a`, off-diagonal max 0 (0 of 380 nonzero), while a
  central finite difference on `a[0]` moves all 19 other neurons' mean `V_m` (max 3.8 mV per unit).
  The compiled gradient at N=3200 has one dot (forward `W @ spikes`) and no transpose in the
  backward loop, so gradient timings (precision profile 2026-10-27) are a lower bound on training.
- Possible change: a kernel-level surrogate (`custom_jvp` on the spike threshold, e.g. the declared
  `straight_through` or `sigmoid_beta`), then the same check shows nonzero off-diagonal entries
  matching the surrogate derivative. Which surrogate is Hamm's call (it defines the training model).
- Resolved 2026-10-27 (Hamm chose sigmoid_beta): `RuntimeConfig(surrogate=SurrogateConfig("sigmoid_beta",
  beta))` emits spikes through `emitters.spike_sigmoid_beta` on the dense default-order route; forward
  outputs are bit-identical, other routes refuse it (`tests/test_surrogate_gradient.py`). The check now
  shows Wᵀ in the backward graph and nonzero off-diagonal entries, whose direction disagrees with the
  finite difference (corr -0.2 to -0.4) and whose norm grows with T; record in
  `artifacts/runs/perf/profiles/precision_058.md`. The slope and whether a surrogate that disagrees with
  the finite difference is fit for training stay open (Hamm).
- 2026-11-03: deferred to 0.5.10 (Hamm); the 0.5.9 changelog entry states the surrogate is not validated for
  training.
- 2026-11-08 (Hamm, O-85): the finite-difference disagreement and the growth with T stand as recorded
  properties; fitness is decided by the held-out training-loss check above, preregistered and run in 0.5.11
  (todo 24).
- 2026-11-23 (Hamm): moved to 0.5.11. Closes when: the preregistered held-out training-loss check (O-85, R58) is
  run and scored.

### P-053

- Date: 2026-11-02. Type: SCIENCE. Area: PCL event scan (`run_tuning.run_core_events`) against the event
  oracle (`artifacts/etudes/papers/pcl/port/pcl_event_ref.py`). Severity: medium for PCL R3 to R5
  exactness; none for spikes. Status: NOT_REPRODUCED on the declared sparse fixture under criteria Amendment 1 (a diagnostic validation of
  run 1; N = 170 exploratory; result `artifacts/etudes/papers/pcl/port/P053_sparse_fixture_result.md`): spikes equal
  and `w_s`, `wi_s` within rtol 1e-12 for V0 to V3 on seeds 0 to 2, with P5 engagement and the `w_s` control met. Not a
  refutation of P-053. Review note: V1 (one entry per row) never consumes its LAT half and equals V3 bitwise in seeds
  1 and 2, so the sparse content that tested the core arm is V2 and V1-TD in seed 0. R3 (2026-11-03): the core arm is exact against C++ on training file 0
  (max relative weight difference 5.3e-15, `CALIBRATION.md` R3). Stays open for fixture forms not tried.
- Minimal reproduction: none on the declared fixture. `artifacts/etudes/papers/pcl/port/test_p053_sparse_fixture.py`:
  a synthetic lateral and top-down network, learning on, LAT and TD hand-zeroed (V1 to V3), 170 events at one pixel,
  seeds 0 to 2. The worker's 60-event fixture was not kept; 60 events give no spike.
- Expected: spikes exact and weights within rtol 1e-12, as with dense seeded init weights
  (`test_p_core_arm_equals_oracle_arm_on_chain`).
- Actual (reported): identical spikes; `w_s` differs by about 0.4%. Suspected cause: the order of STDP
  updates within an event step.
- Possible change: reproduce on a minimal fixture, then attribute in PCL R3 (`CALIBRATION.md` R3
  section), where the training files run both arms against the C++ chain. Discriminator plan (static, not run):
  `p053_p056_source_audit_2026-11-13.md`. Correction (review 2026-11-17): that plan says the oracle
  L1-normalizes the whole simple weight tensor; `pcl_event_ref.py:549,561` normalizes one depth slice `w_s[k]`
  (init likewise, `:459-460`). The plan is a pinned dated record and stays as written.
- 2026-11-23 (Hamm): moved to 0.5.11. Closes when: a fixture form not yet tried (event order, repeated addresses,
  ties, zero vs epsilon weights) reproduces the `w_s` difference and it is attributed, or each form is recorded
  NOT_REPRODUCED.

### P-055

- Date: 2026-11-03, attributed 2026-11-12. Type: SCIENCE. Area: PCL event scan (`run_tuning.py --engine core`)
  against the numba oracle on `test7`, learning off, `--inhibition no-local`. Severity: high for any event-exact
  claim of the core on `test7`; R5-exact scored FAIL under signed R4b (`pcl/prereg/P3_fig3_r5_exact_result.md`).
- Observation: 4 of 16 files equal; 6 equal in counts with complex spike times or order differing; 3 off by 1-2
  complex spikes; 3 diverge in about 300 simple and 600 complex cells. The simple layer is exact on 13 of 16;
  the first divergence is in the complex layer in every file that diverges. Receipts `F:/warehouse/pcl/r5/`
  (`diff_exact.py`, `diff_exact.log`, `approx_diff.json`).
- Expected: event-exact equality, as on the non-scored pilot file and in R3 (learning on, training file 0).
- Cause (attributed 2026-11-12): complex cells have long integration constants (`tau_m = 50 ms` vs simple `18 ms`),
  64-fold simple-to-complex fan-in, and low spike threshold (`VTHRESH = 3.0 mV`). Evaluation differences (standard
  libm `math.exp` in Numba vs XLA vector intrinsics in JAX float64) accumulate in complex membrane potentials at
  near-threshold events: on `135/0/0/0.npz`, complex cell 797 at 153986 us receives identical simple inputs and
  weights, but reaches V = 2.9788 mV in core vs 3.1950 mV in numba against threshold 3.0 mV. This delays the complex
  spike by ~1 ms (to 154989 us). On low-drive files the simple layer stays exact and complex counts stay identical;
  on high-drive files matching cell receptive fields (`0/9`, `135/9`, `23/0`), the delayed complex spike delays
  top-down inhibition (`td_on=True`), allowing a simple cell to cross threshold and triggering an avalanche.
  Scoring both arms under signed R4b yields identical test verdicts (`P3_fig3_r5_approx_result.md`). Closed.
- 2026-11-23 (Hamm): moved to 0.5.11. Closes when: the attribution is reviewed by a non-writer and the entry moves
  to a closed batch, or a complex-layer exp matched between arms makes the 16 files event-exact.

### P-056

- Date: 2026-10-20, recorded 2026-11-06 (was O-56 on the `_temp_kernel-lfp` lane). Type: SCIENCE. Area: hybrid
  kernel LFP (`jaxfne.fields.kernel_lfp`) of a column on the AdEx route (Billeh 2020 wiring, Hagen 2016 cells,
  iSTDP settle). Severity: medium for any laminar-spectrum claim from that column.
- Observation: in the lane pilot, deep layers carry under 0.5% of the L2/3 LFP power; no deep alpha-beta peak.
- Expected: deep-layer alpha-beta power, as in laminar recordings.
- Possible change: settle the column longer, then attribute the deficit (inferred candidates: deep-layer rates,
  kernel amplitude of deep pyramids, coherence radius). Closes when a settled column shows deep alpha-beta power
  or the cause is named. Discriminator plan (static, not run): `p053_p056_source_audit_2026-11-13.md`.
- 2026-11-23 (Hamm): moved to 0.5.11 while the S08 inputs (population map, per-class N, weights, drive, deep-power
  threshold) are unset. Closes when: as above (T-90).
