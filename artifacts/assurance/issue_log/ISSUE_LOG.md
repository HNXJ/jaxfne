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
`issues_closed_2026-11-22.md`; P-068: `issues_closed_2026-11-23.md`; P-067, P-069 to P-074, P-077: `issues_closed_2026-11-30.md`;
from 2026-12 one subfolder per month (the folder holds 7 files), P-075, P-078: `2026-12/issues_closed_2026-12-01.md`).

Entry fields: date, type (`BUG` `FRICTION` `DOC` `PERF` `SCIENCE` `IDEA`),
area, observation, severity, minimal reproduction, expected, actual, evidence,
possible future change.

## Open

Moved to 0.5.11 by Hamm (2026-11-23, plan §10.3 item 2; P-076 on 2026-11-30) and returned to Open on
2026-12-01, when 0.5.10 was published. Each entry keeps its closing check.

### P-079

- Date: 2026-12-01. Type: BUG (contract divergence). Area: selector matching of `Configuration.connections` on
  the two rule compilers: sign-only `_connection_selector_mask` (`jaxfne/_construct_connectivity.py:115-147`) and
  mechanism-aware `_select_indices` (`jaxfne/connectivity.py:417-466`). Severity: medium (a rule can compile to
  every cell on one compiler and to no cell on the other; which compiler runs depends on whether every rule
  names a declared mechanism). Found by the plan review of 2026-12-01, reproduced here.
- Observation (probe on the `tests/test_connections_compiler.py` two-area fixture, source V1 E, probability 1,
  CPU, jax 0.10.2; sign-only | mechanism-aware):
  - unknown key `{"bogus": 1}`: compiled, 9751 edges (the key is ignored) | `compiled_no_matching_edges`, 0;
  - merged layer `{"area": "V2", "layers": ["L2/3"]}`: 2205 edges | 0 (split `["L2", "L3"]`: 2205 | 2205);
  - list under a singular key `{"cell_type": ["E", "PV"]}`: 6223 edges | 0;
  - singular with plural `{"layer": "L4", "layers": ["L5"]}`: 1957 edges (`layers` wins silently) | ValueError.
- Expected: one contract on both compilers. The sign-only handling of an unknown key also contradicts the fact
  "declared fields a route would ignore are refused at construct".
- Ruled 2026-12-01 (open stack O-0511): an unknown selector key is refused on both compilers, with consistent
  fail-fast semantics and valid behaviour preserved.
- Part 1 done 2026-12-01: `_connection_selector_mask` and `_select_indices` refuse an unknown key (the
  mechanism-aware one checks the key against the fields of the neuron rows) and a key given in both forms,
  naming the rule and the side. Tests in `tests/test_connections_compiler.py`: 16 refusal cases over both
  compilers and both sides (12 failed on the code before), and 7 valid forms that realize the same edge count
  on both. The 62 test files that build connection rules: 1693 passed, 0 failed.
- Ruled 2026-12-01 (reply in the session, taken as Hamm's): tolerate the forms on both compilers where they are
  unambiguous and give identical selector semantics; "if any form changes selection semantics rather than
  merely syntax, escalate that specific form"; add parameterized cross-compiler parity tests.
- Part 2 done 2026-12-01 for the three syntax forms: a list under a singular key (the mechanism-aware compiler
  matched no cell), `ids` (the sign-only compiler now reads it; neuron id = row index), and a `None` value as
  absent (the sign-only compiler dropped `layer` beside `layers=None`). Tests in
  `tests/test_connections_compiler.py`: each form against its canonical selector, the same V1 to V2 edge set on
  both compilers (5 of the 7 parity cases failed before); malformed `ids` refused on both.
- Open, escalated: layer names. This form changes which cells are selected, not syntax. Probe (same fixture,
  49 V1 E sources; V2 has L2 25, L3 20, L4 10 cells; sign-only | mechanism-aware): `layers: ["L2"]` 2205 | 1225
  edges; `["L3"]` 2205 | 980; `["L2/3"]` or `["L23"]` 2205 | 0; `["L2", "L3"]` 2205 | 2205; `["L4"]` 490 | 490.
  The sign-only compiler maps any superficial name to every superficial layer (`_interarea_layer_set`,
  `_construct_connectivity.py:29-38`), so `L2` also selects L3 cells; the mechanism-aware one matches a name
  exactly. Options: (1) recommended: an alias only where the exact label is absent: a merged name selects the
  split layers of a column that has no merged label, and a split name selects a merged layer only where the
  column has no split label; a label that exists is matched exactly. It changes the sign-only result for `L2`
  or `L3` on split columns (today all superficial cells) and the mechanism-aware result for a merged name
  (today none). (2) the sign-only rule on both: changes mechanism-aware results for `L2` and `L3`. (3) exact
  names on both: breaks the documented merged-name tolerance. Any option changes realized edges for some
  existing configuration. Pinned as a strict expected failure in the test file until ruled. Closes when Hamm
  picks and the parity test passes.
- Layer names, state at the seal of 2026-12-01: recommended Option 1 refined by Hamm's reply to resolve area
  by area (after the selector's other keys, each anatomical area on its own: a label that exists there selects
  only itself; an absent superficial name falls back to the superficial labels present there; any other
  absent name selects nothing). Table given in the reply (labels in the area, selector, match): L2 L3, L2, L2;
  L2 L3, L2/3, L2 and L3; L2/3, L2, L2/3; L2/3, L3, L2/3; L2 L3 L2/3, L2, L2; L2 L3 L2/3, L2/3, L2/3. Not
  authorized: the reply asks for an owner-decision packet first. Read-only probe tooling:
  `p079_layer_probe/` beside this file; its rule reproduces the table and a mixed-area case
  (`layer_rule_selftest.py`). Measured, observe mode, the whole `tests/` tree at 026247e7 (8731 passed, 53
  skipped, 4 xfailed): 18,289 selector calls, 14,206 with a layer key, 1,740 with a superficial name in 25
  test files; the selected cells differ in 4 calls, all the pinned test cases (mechanism-aware `L2/3` and
  `L23`: 45 cells added in V2 each; sign-only `L2`: 20 removed, `L3`: 25 removed). Apply mode on
  `tests/test_connections_compiler.py`: the four pinned cases agree across the compilers, the other 49 pass.
  Not measured: the paper lanes (run stopped at the seal), realized edges (pass 2), configurations no test
  compiles. Not covered by the contract: inter-column layer maps (`_interarea_W`), which use the same alias
  function.
- Owner-decision packet complete (2026-12-01, baseline `61d2c424`, `jaxfne/` and `tests/` untouched; **still awaiting authorization, no selector code changed**): `artifacts/assurance/issue_log/p079_layer_probe/O_LAYERS_DECISION_PACKET_2026-12-01.md`.
  - All 9 pytest paper lanes (`observe` at `61d2c424`, `rc=0` on all 9): `538 passed, 14 skipped, 0 failed`; `3,030` calls, `2,274` with layer key, `528` superficial (`mejias2016`: 74; `potjans2014`: 454, both `mechanism_aware` querying exact `"L23"`), `0` diffs, `0` probe errors.
  - Pass 2 realized-edge diff (`observe+capture` vs `apply+capture` at `61d2c424`) across all 25 superficial-using test files (`observe`: `522 passed, 4 xfailed`; `apply`: `522 passed, 4 [XPASS(strict)]`; `339` paired captures + serial `test_protocol_e_e4_implementation.py` `8` paired captures) plus `mejias2016` (`7` paired) and `potjans2014` (`21` paired): realized edge deltas occur **only in the 4 pinned cases** (`tests/test_connections_compiler.py`: `[L2/3]` & `[L23]` `mechanism_aware` 19,800 → 22,005, +2,205; `[L2]` `sign_only` 22,005 → 21,025, -980; `[L3]` `sign_only` 22,005 → 20,780, -1,225; cross-compiler parity `equal=True` in `apply` mode for all 4). Zero edge deltas in `mejias2016` and `potjans2014`; `16` uncaptured superficial test IDs (`construct_neuronal_tensor` / direct `compile_connection_rules`) all had `differs=0` in both modes.
  - Packet includes static out-of-coverage inventory and ranked options for the main rule plus both scope questions (`_interarea_W` / `layer_to_layer_map` and `(model_idx, orig_area)` on ensemble `connect()`).
- Ruled and resolved 2026-12-01 (Hamm approved `1a, 2a, 3a`; block `B-2026-12-01-9`): one shared area-local resolution primitive (`_resolve_area_layer_names` / `_filter_positions_by_area_layers` in `jaxfne/connectivity.py`) now governs `_select_indices`, `_connection_selector_mask` (keyed by `(model_idx, orig_area)` in ensembles), and `_interarea_W` (independent source/destination resolution). Red-first tests (`14` failed on prior code) now pass (`293 passed` across 17 connection/ensemble/interarea/Protocol E test files; 4 xfails converted to regression tests; 3 targeted mutants killed; extended probe `569` calls, `0` diffs, `0` errors); `docs/guides/grammar/configuration_grammar.md`, `jaxfne/_config.py`, and `artifacts/changelog.d/selector_layer_resolution.changed.md` updated.
- Resolved 2026-12-01 (`task-reviewfu` (s)): both compilers now share `_parse_selector_ids` (`jaxfne/connectivity.py`), refusing strings/bytes, non-iterables, bools, and floats such as `[100.7]` (red-first `tests/test_connections_compiler.py::test_malformed_ids_are_refused`). Not probed, read in the code: the mechanism-aware compiler accepts any field of the neuron rows as a key (`x`, `neuron_id`), the sign-only one refuses them.

### P-076

- Resolved 2026-12-01 (`task-p076parity`): added `tests/test_hdp_zero_rule_public_identity.py::test_return_state_parity_bounded_on_edge_list` pinning `spikes` bitwise and `V_m` within `rtol=1e-6` / `<= 2` ULPs; passes on both `jax 0.10.2` (py314, measured `0` ULPs) and `jax 0.11.2` (py315, measured `1` ULP, `max_rel=1.11e-7`).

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
- Resolved 2026-12-01: `docs/guides/grammar/configuration_grammar.md` ("Selectors") states it;
  `test_connections_all_is_a_name_not_a_wildcard` pins `{"cell_type": "all"}` to zero edges and `{}` to every
  cell on both rule compilers (d318b1de, 4de5255f). Moves with the next closed batch.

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
