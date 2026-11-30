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
`issues_closed_2026-11-22.md`; P-068: `issues_closed_2026-11-23.md`).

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
    the Siegert self-consistent 3.82 Hz (diffusion limit) and 7.6% below fixed Brian2. A known difference, not a bug
    (read from code, not run): during refractoriness jaxfne keeps integrating V and suppresses only the spike
    (`emitters_lif.py:361-371`), Brian2 freezes v but adds input, NEST discards input.
  - Independent review ACCEPT (session message): reproduced Siegert, fixed Brian2 M1 3.107/3.625 Hz, fixed NEST M2
    6.10/6.49 Hz (seeds 1-3, `run_cell`), and red-first on both tests.
- Fix: both builds corrected, red-first tests in `test_b1_baselines.py`. The Stage 1 receipts stay as recorded.
- Open (Hamm): a scored rerun of the 19 baseline cells and `--check-validity` with the fixed ports changes the
  reference after the outcome was seen, so it needs a declared prereg amendment. Closes when: that rerun reads VALID or
  its failures are explained.
- Ruled 2026-11-30 (Hamm: "proceed with recommendations until the full release gate"): declared as
  `PREREG_B1_0510_amendment5.md`; N = 1e4 authorized; scored run at the 0.5.10 candidate SHA.

### P-077

- Date: 2026-11-29. Type: BUG (semantic, inferred). Area: `build_poisson_admissibility_report`
  (`jaxfne/validation.py:1036`). Severity: low (no production caller). Split from P-070's residual (Hamm 2026-11-29:
  track it; do not change the default silently).
- Observation: `boundary_condition` defaults to `"dirichlet"` and is copied verbatim into
  `solver_metadata.boundary_condition` (`validation.py:1127`); no gate reads or checks it. The report is the
  contract "what a Poisson solver must output" (docstring), so the field describes the boundary condition the
  reported solver implemented, not a request. The only implemented solver, `experimental_poisson_1d`, implements
  only `mean_zero_neumann` and refuses any other (P-070); `jaxfne/_config.py:72`, `jaxfne/io.py:176`, `jaxfne/fields/proxy.py:555` all default to
  `mean_zero_neumann`. A caller that omits the argument gets a report asserting a Dirichlet solve. The default
  `gauge="mean_zero"` agrees with the solver. Callers: tests (`test_poisson_admissibility_v0215.py:331` passes
  `"dirichlet"` explicitly) and the internal guide's example (`docs/guides/internal/poisson_admissibility.md:185, 228`).
- Expected (Hamm's call; public signature): ranked: (1) no default, the caller declares it (`TypeError` when
  omitted); a report never asserts a condition nobody declared; (2) default `"mean_zero_neumann"`, the implemented
  one; (3) default None, recorded as undeclared. Each needs a red-first test and review.
- Closes when: a ruling is recorded and its test passes.
- Ruling (Hamm 2026-11-29): option 1, production repair authorized. Missing, `dirichlet` (no verified solver),
  unknown, and a declaration that disagrees with the solver are refused; the declaration is validated against the
  solver's configuration or a verified solver receipt, never inferred from a caller's free-form string.
- Applied 2026-11-29 (pending broad gate and review): `boundary_condition` and a new `solver_manifest` (the
  manifest `experimental_poisson_1d` returns) are required keyword arguments (`TypeError` when omitted). The
  declared condition must be in `SUPPORTED_POISSON_BOUNDARY_CONDITIONS` (`mean_zero_neumann`), the manifest must
  carry `field_solver_status == "experimental_pde_solver"`, and its `boundary_condition` must equal the
  declaration (`ValueError` otherwise). The manifest is the solver's own output; nothing signs it, so a
  hand-written manifest with those two keys passes (inferred limit). Callers: 19 report calls in
  `tests/test_poisson_admissibility_v0215.py` now report on a real solve (`_report` helper);
  `test_report_metadata_fields` passed `"dirichlet"` and now passes `"mean_zero_neumann"`; 13 new refusal and
  acceptance tests, red before the change. Docs: the internal guide's example and `validation.md`. No production
  caller; no stored receipt holds a report (grep finds only `artifacts/.lab/bundle.json`, a generated docs/source
  snapshot that embeds the old signature, left as recorded), so no historical receipt changes. Limits, outside the
  ruling (boundary only): the report does not check `gauge` against the manifest's `gauge_choice` (a real manifest
  with `gauge="foo"` passes) nor `converged` against `convergence_status`; each would be a further refusal for
  Hamm. Review: ACCEPT on de3b9e91 (minors recorded here). Changelog fragment: task-changelogfrag.
- Ruling 2 (Hamm 2026-11-29): approve validating the declared gauge and convergence against solver evidence, and
  fail-closed manifest verification: bind the manifest to producer, configuration, execution receipt and output
  hashes, and report provenance UNKNOWN where that cannot be established. Engineering integrity only: no change to
  solver numerics or tolerances.
- Applied (722efc82, 9731a0bb):
  - `converged` is a required keyword. A declared `gauge` or `converged` that disagrees with the manifest's
    `gauge_choice` or `convergence_status` is refused.
  - `experimental_poisson_1d` signs its manifest with an HMAC under a key local to the process. The receipt
    covers the producer and version, `dx`, `n_nodes`, sha256 of sources, conductivity, `phi` and residual, and
    the reported status.
  - A `solver_provenance` gate passes only when the receipt verifies and `phi_e` is the bound potential.
    Otherwise provenance is `UNKNOWN`, the gate is not evaluated and the report reads `incomplete`.
  - A `solver_convergence` gate (Gate 5 of the internal guide, which the code had never built) fails a failed
    solve. `RESIDUAL_NORM_TOL` is unchanged.
  - Tests: 22 new; red first except one added after its mutant survived. Six mutants, each removing one check,
    are all killed. `artifacts/.lab/bundle.json` is untouched.
- Limit (by design): no authenticity is claimed across processes. A manifest saved and reloaded reads `UNKNOWN`.
- Review: REVISE on 722efc82 (a failed solve read admissible), fixed in 9731a0bb.
- Resolution 2026-11-30: closed. Ruling recorded (Hamm 2026-11-29, option 1); its tests pass: review ACCEPT on
  9731a0bb, broad gate at 9731a0bb 8567 passed, 0 failed, rc 0 (`state.md`); same suite at 1d712842, 0 failed.

### P-074

- Date: 2026-11-25. Type: BUG. Area: `with_rule_local_inhibition` (`jaxfne/connectivity.py:1746`) under
  `resolution="event_scan"`. Severity: medium (a valid declaration fails with `KeyError`, not its refusal).
- Observation: `validate_local_inhibition` returns `{"order", "resolution"}` for `event_scan` with no `rounds`
  (its docstring says so, `jaxfne/pcl_topology.py`). The patch read `normalized["rounds"]` unconditionally, so every
  `event_scan` declaration raised `KeyError: 'rounds'`. Found in passing by the F5 worker; reproduced in the lead tree.
- Reproduction: `pytest tests/test_pcl_topology.py -k event_scan_local_inhibition_patch_does_not_key_error` before the
  fix: 1 failed, `KeyError: 'rounds'` at `connectivity.py:1747`.
- Expected: no `KeyError`; the sign-only route refuses the declared spec with `ValueError` naming `local_inhibition`,
  as its sibling tests assert.
- Applied: `local_inhibition=dict(normalized)` in `449d59ab`; its test moved with the test folds in `898137c0`;
  review nits in `3918fd79`. Read from the validator's return values, the old dict and the new one carry the same
  keys in the same order for every non-`event_scan` spec (`rounds`, `order`, `resolution` if declared); not
  byte-compared. Broad gate at `3918fd79`: rc 0 (8505 passed, 54 skipped, 3 xfailed, 0 failed). Independent review:
  ACCEPT on `fef81762..898137c0` and on `3918fd79`. Resolved 2026-11-25; closed batch at the next seal.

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
- Evidence: `artifacts/_temp/p075_evidence/` (gitignored: `cpu_a.json`, `cpu_b.json`, `cpu_base_cd4453bd.json`,
  `gpu_head_run1.json`, `gpu_head_run2.json`, and the three bisect result files). The bisect driver is outside the repo.

### P-073

- Date: 2026-11-25. Type: BUG / SCIENCE. Area: `experimental_poisson_1d` (O-GPU (3)). Severity: medium (blocks P2/FNO
  admissibility). Layered fixture of `tests/test_experimental_poisson_1d_convergence.py`, N 11-321; paths CPU and GPU
  float32 (GPU default and highest+deterministic equal), float64; GPU run twice, same values.
- Status gate: float32 residual / 1e-3 at N=81 is 0.49 (CPU), 1.21 (GPU); fails at N=61, 81 and >= 161 (GPU), >= 161 (CPU).
  Normwise backward error 0.2-8.9 eps32 for N <= 201 (backward stable); the rounded exact solution leaves <= 8% of tol
  for N <= 161, so the excess is the solver's, not the residual evaluation's. Flux criteria pass for N <= 161 on every path (GPU N=81: mean 4.1e-4 of the
  1e-3 rtol). The status is not scale invariant: at N=81 Q -> 2^k Q scales the residual by 2^k at fixed backward error
  (CPU flips at Q=8, GPU at Q=2).
- Discretization: the fixture's discrete solution is exactly the continuum one at the nodes (analytic recursion vs
  float64 lstsq <= 4.7e-12), so it cannot see discretization error. Smooth oracle cos(k pi x): first order with a
  full-weight boundary source, second order with the half-cell weight (float64, N 21-321, ratio 2.0 vs 4.0); cos(2 pi x)
  with full weight is incompatible with the Neumann rows (node sum 4 pi^2) and fails at every precision.
- Rank cut: default `lstsq` rcond = eps32 N truncates the lowest physical mode once cond (0.86 N^2) > 1/(eps32 N):
  rank N-2 at N=241 and 321 on both backends, forward error 0.998, status "failed" (reported).
- Controls: interface sigma shift, 1/dx scaling, rcond 1e-3 and a 1e-3 smooth perturbation fail the status; a Dirichlet
  row at a zero-source node shifts only the gauge (residual and flux blind; forward oracle catches it). Explicit
  rcond = eps keeps the null vector on CPU (gauge error 0.2): rejected.
- Ruling (Hamm 2026-11-25, conditional): one float32 iterative-refinement step on the same min-norm `lstsq`, float32
  path only (float64 unchanged); frozen criterion kept; no rank-cutoff, tolerance, boundary or label change.
- Applied: `jaxfne/fields/solvers.py` (pending gate and review). Residual / tol at N=81: CPU 0.49 -> 0.073, GPU 1.21 -> 0.067.
  Forward error vs the exact discrete solution at N=81: GPU 3.5e-4 -> 4.3e-6, CPU 3.0e-5 -> 1.4e-5. Layered fixture:
  forward error and residual are not increased at any tested N <= 201 on either backend (all N checked, scratch
  script `/mnt/e/repos/_wt/jaxfne/_temp_diag_poisson/_temp_check_claims.py`, outside the repo); the changes at N=41, 161 and 201 are GPU 2.877e-5 -> 2.861e-5, CPU 5.497e-4 -> 5.403e-4,
  CPU 3.136e-4 -> 3.064e-4. Uniform branch: GPU N=41 forward error rises 3.931e-6 -> 4.160e-6; N=241 status flips to
  converged (residual/tol CPU 2.15 -> 0.17, GPU 6.26 -> 0.28).
- Caveat for the status: the residual gate now reads "converged" at CPU N=161 (5.4e-4 forward error) and CPU N=201
  (3.1e-4), where it read "failed" before. Forward error did not improve there. Whether the status may pass at those N
  is Hamm's call.
- Rank cut (N >= 241, layered): still "failed" at N=241 (304 x tol) and N=321 (264 x tol) on both backends. The uniform
  branch converges at N=241 with forward error 2.6e-5 (GPU) and 8.1e-5 (CPU).
- Tests: new oracle test `test_phi_matches_exact_discrete_solution_at_frozen_resolutions`; on the pre-change solver on GPU
  it and both frozen flux tests fail; on the refined solver all 7 tests in the convergence file pass on GPU and CPU.
  The new test is GPU-discriminating only: the pre-change CPU forward error at these N is below its 1e-4 threshold.
  Solver-dependent files on CPU: 252 passed, 2 xfailed. One transient failure of
  `test_precision_float64_converges_at_n300_when_x64_enabled` was seen in an independent review run; not reproduced in
  six later runs (three GPU, three CPU). Cause unknown; its subprocess timeout is 120 s (unverified hypothesis).
- Receipts: `artifacts/etudes/core_checks/fields/score.json` regenerated on CPU. `poisson_1d_flux_magnitude` error
  3.425e-05 -> 5.09e-07; `poisson_1d_flux_span` 2.570e-06 -> 1.118e-07. Pre-change values are at eb5cc9cd.
  The dashboard reads the fields lane at its pinned SHA, so it shows the old values until that lane advances (Hamm).
- Evidence: scratch scripts and jsonl in `/mnt/e/repos/_wt/jaxfne/_temp_diag_poisson/` (`_temp_oracle.py`,
  `_temp_candidates.py`, `_temp_uniform.py`; `oracle/*.jsonl`).
- Status ruling (Hamm 2026-11-25): `convergence_status` is `"converged"` exactly when the existing residual criterion
  (residual_norm < 1e-3, unchanged) holds. Forward error is a separate metric: it stays in the oracle test and in this
  entry, and is not part of the status. The uniform N=241 status change is disclosed (solvers.py, fields.md, changelog).
  No threshold, criterion or rank-cutoff change.
- Independent review: ACCEPT on 93e0257c (2026-11-25; two rounds, findings fixed in the docs commit).
- Gate: broad gate at `93e0257c` rc=0 (2026-11-25): pytest 8467 passed, 54 skipped, 5 xfailed, 0 failed; every
  lane rc=0; audit checks passed. Candidate `efc1c2d4` stopped at the public-docs language audit
  (`docs/start/faq.md`, "not validated"; reworded). Candidate `daa17386`: pytest 8467 passed, 54 skipped, 3 xfailed
  (5 at 93e0257c: two P-070 xfails became plain tests in `5f00da8d`), 3 failed: the errors-index check (2 tests) and
  the "X, not Y" docs check at `runtime.md:180`. `d5ae605f` regenerates `docs/reference/errors.md` and rewords that
  sentence; the 3 tests pass there (293 and 6 passed), and the docs-reading audits pass. The code is identical to
  `daa17386`, so no full pytest run is repeated; the dev push follows review and the state record.
- Expected: closes when the candidate gate passes and the dev push lands; then a resolution line and a move to a dated
  closed batch (the budget decision is pending, see the Solmind plan §10.8).
- Resolution 2026-11-29: closed. Review ACCEPT on 93e0257c; candidate `d5ae605f` is on dev; the broad gate at its
  descendant `f9f91973` reads 0 failed. Changelog bullet in `[Unreleased]` (to a fragment under task-changelogfrag).
  Closed-batch move waits on the file budget (O-BUDGET).

### P-072

- Date: 2026-11-25. Type: DOC / FRICTION. Area: field probes and receipts. Severity: low. Field-operator audit
  residuals, recorded for separate priority (Hamm 2026-11-25: no incidental API, label or numeric change).
- D2: `meg_proxy_probe(orientation_convention=...)` is accepted and discarded (`jaxfne/fields/probes.py:729`, documented
  as a compatibility argument): stored-but-unconsumed; refuse or keep is Hamm's call.
- D3: `csd_proxy_probe` docstring says it estimates CSD; it passes its input through (`probes.py:612-658`).
- D6: `run_observation_suite` labels `meg_relative` the EEG leadfield with random sign flips
  (`jaxfne/experiment_a/receipt.py:101-104`); labels are not changed without a ruling.
- D7: `spectrolaminar_readout` contact depth = `pos_from_l4 * 0.5`, an undeclared constant (`fields/proxy.py:1186`).
- D8: `experimental_poisson_1d` docstring claims the scalar path is bit-identical to a constant layered σ; the test
  checks `atol=1e-4` (`tests/test_experimental_poisson_1d_layered.py`, `test_layered_reduces_to_scalar_path_when_uniform`).
- Applied (pending broad gate and independent review). D2 in `16dc1b96`: `meg_proxy_probe` raises `ValueError` for any
  `orientation_convention` other than `"declared"`; this follows plan §10.8 and is to be confirmed. D3 and D7 docstrings
  corrected in `16dc1b96` (D7's constant is named, not declared as a parameter). D8 docstring in `5f00da8d`. D6: deferred
  2026-11-25 with labels unchanged; its release note is not yet written. Closes when the gate passes and that note exists.
- 2026-11-29: the gate condition is met (review ACCEPT on `16dc1b96` and `5f00da8d`, recorded in the state commit
  `fef81762`; broad gate at `f9f91973` 0 failed). Open only on the D6 note, a new changelog fragment (with the D2 refusal) under task-changelogfrag, which
  waits on the file budget (O-BUDGET).
- Changelog exception (Hamm 2026-11-30):
  - Scope: append seven entries to existing same-category fragments, adding no file. The one-file-per-change
    convention is excepted for these seven only; O-BUDGET and `budget_files` are unchanged.
  - Conditions: exact meaning kept; no unrelated changes merged into one bullet; each entry exactly once in the
    assembled output; non-writer review.
  - Entries: P-070, P-071, P-072 (D2 refusal and the D6 label note), P-073, P-077, the dashboard Notebooks tab
    and `BackgroundNoise`. The three hand-written `[Unreleased]` bullets were moved byte for byte.
  - Placement: `hei_etude_digest_xbounds.changed` (P-073), `recurrent_backend_auto.changed` (P-077),
    `kernel_lfp.added` (Notebooks tab, `BackgroundNoise`), `p069_hdp_refusals.fixed` (P-070, P-071, P-072).
  - Noted also in `artifacts/changelog.d/README.md`.
- Residual, not changed (no label change in this batch): the CSD report still carries `stencil`
  `negative_second_difference_edge_padded` and `identity` `laminar_second_derivative` (`probes.py`, observation block
  ~649-655), which describe a second difference the function does not apply. `contact_depths_m` keeps a `_m` suffix
  while its docstring says the values are not metres.
- Resolution 2026-11-30: closed with the D6 note integrated in the commit that records this; the residual above
  stays recorded, not fixed. Verification:
  - `assemble_changelog.py --dry-run` prints each entry exactly once.
  - The tree-size gate passes at 2825 of 2825 files.
  - Changelog-reading tests pass (session runs).
  - Non-writer review ACCEPT on 2026-11-30 (session message; it reran the dry-run, the tree-size gate and 3 of
    the test files, 35 passed). Its minors are fixed in this entry and in the state stamp.

### P-071

- Date: 2026-11-25. Type: BUG (checks weaker than advertised). Area: E4 linearity gate, Poisson gauge gate.
  Severity: medium (both gates can pass without establishing their property).
- D4: `verify_field_linearity` (`jaxfne/protocol_e_integration/e4_execution.py:331-357`) combines 0.7 Q and 0.3 Q, so
  it tests homogeneity only; a positively homogeneous nonlinearity F(|q|) passes it.
- D5: `validate_poisson_gauge_condition(None)` returns True (`jaxfne/validation.py:915-958`), so the report's gauge
  pass flag reads the same for missing evidence and a satisfied gauge; `test_gauge_none_data` pins that.
- Evidence (dev since 8018e191, test-only): additivity on independent sources at the E4 `lfp_ref`
  parameters holds within a rigorous float32 bound (excess 2.8e-2); F(|q|) exceeds it 7.0e4x; strict xfails
  `test_e4_linearity_gate_detects_a_homogeneous_nonlinearity` and
  `test_gauge_gate_flag_differs_for_missing_and_satisfied_mean`.
- D5 siblings (2026-11-29): `validate_poisson_source_conservation` and `validate_poisson_field_arrays` also pass on
  None, so `build_poisson_admissibility_report(conductivity=eye(3))` reads `admissible` with every gate passed, the
  same verdict as full evidence (measured); strict xfail `test_report_without_solution_evidence_is_not_admissible`.
- Decision packet (2026-11-29; production unchanged until ruled):
  - D4 current: G6 passes iff max|F(0.6·0.7Q + 0.4·0.3Q) − 0.6F(0.7Q) − 0.4F(0.3Q)| < 1e-4 (absolute); receipt
    value 4.6e-5. Proposed: (i) additivity on Q and a seeded independent Q2 (|corr| < 0.1), excess against the
    rigorous float32 bound ≤ 1 (the helper already in `tests/test_protocol_e_e4_implementation.py`); (ii)
    homogeneity at a = −0.7, which alone fails F(|q|) (derived: |−0.7q| = 0.7|q|). G6 passes iff both pass. Caller:
    `run_e4_observation_composition` only (`e4_execution.py:478`). Expected verdicts: real operator stays passed (additivity
    excess 2.8e-2); F(|q|) flips to failed. The G6 receipt keys change (`max_abs_superposition_error` → two
    excesses), so `artifacts/protocol_e_integration/e4_execution_receipt.json` (not frozen; loaded by
    `e4_protocol.py`, `fig07_evidence.py`; eight evidence/ledger JSONs cite it by path, one by
    `#execution_parent_sha`; nothing outside the producer reads the G6 keys) keeps its old G6 until E4 is re-run.
  - D5 options, ranked: (1) a gate with missing evidence reports `passed: None`, `evaluated: False`;
    `admissibility_status` is `admissible` only when every gate is True, `incomplete` when none is False and one is
    None; validators keep `(bool, msg)` but return False on None. (2) Missing evidence fails the gate (`passed:
    False`, status `not_admissible`): one fewer state, but "not run" reads as "violated". (3) Leave the flags and add
    an `evaluated` key only: no verdict changes, the report still reads `admissible` on a conductivity alone.
    Callers: `build_poisson_admissibility_report` only in tests and `docs/guides/internal/poisson_admissibility.md`;
    no production caller (the 1D solver is not wired to it); the validators also in
    `docs/reference/api/core/validation.md` and `tests/test_optim_jax_native_audit.py:76` (unsupported-gauge
    refusal, unchanged by either option). Verdict changes under (1) or (2): the None cases
    (`test_gauge_none_data`, `test_conservation_none_*`, `test_conservation_both_none`, `test_field_none_arrays`) flip
    from True; full-evidence reports stay `admissible`; the three xfails pass (D4 in `tests/test_protocol_e_e4_implementation.py`, D5 and the sibling in
    `tests/test_poisson_admissibility_v0215.py`).
- Ruling (Hamm 2026-11-29): option 1 and the G6 change, production repair authorized; a failed gate wins over a
  missing one; the five flipped tests updated explicitly; historical E4 receipts not reinterpreted.
- Applied 2026-11-29 (pending broad gate and independent review): each validator returns None for missing evidence
  (conductivity too: before, a missing conductivity failed SPD); gates carry `passed`/`evaluated`/`verdict`
  (PASS/FAIL/NOT_EVALUATED); status `admissible`/`not_admissible`/`incomplete` (the existing lowercase tokens kept,
  `incomplete` added). G6: additivity on Q and seeded Q2 plus homogeneity at a = −0.75 (exact in binary, so the
  bound needs no rounding of a), both against the analytic float32 bound; `coeff_a`/`coeff_b` removed (no caller).
  Planted controls: F(|q|) fails both checks; a 1e-3 relative error on F(q1+q2) fails additivity. The committed
  `e4_execution_receipt.json` G6 (`tolerance: float32_superposition`) is the pre-P-071 homogeneity-only predicate
  and stays as recorded until E4 is re-run. Changelog fragment waits on the file budget (task-changelogfrag).
  Review 1 (REVISE): NaN dropped out of the G6 max and NaN integrals/means/conductivity passed (NaN comparisons
  are False); an empty array passed vacuously. Fixed: nonfinite evidence fails its gate, an empty array is not
  evaluated (`test_empty_arrays` flipped, a sixth), G6 excess is inf on any nonfinite value, and G6 runs at
  float32 matmul precision (the bound fails under TF32). Review 2: ACCEPT; G6 precision set to "highest" (the host's
  verified setting; GPU run not done). Residual, not changed (outside the ruling): `validate_poisson_spd_conductivity`
  passes a zero matrix (min eigenvalue 0 ≥ −tol, semidefinite) and false-fails a batched (k,2,2) input (`.T` swaps
  the wrong axes).
- Resolution 2026-11-29: closed at e7946910 (broad gate at f9f91973 0 failed, affected tests after it pass; reviews
  ACCEPT). Closed-batch move waits on the file budget (O-BUDGET ruling, `state.md`).

### P-070

- Date: 2026-11-25. Type: BUG. Area: `experimental_poisson_1d` (`jaxfne/fields/solvers.py`). Severity: medium (an
  unsupported value silently implies a model that was not solved).
- Observation: `boundary` and `gauge` are written to the manifest only (`solvers.py:148-149`); the assembly is always
  Neumann and `lstsq` gives the min-norm (mean-zero) gauge, so `boundary="dirichlet"` returns the Neumann solution
  labelled Dirichlet. `simulate` passes the defaults only (`_model_simulate.py:1249`); direct callers reach it.
  `build_poisson_admissibility_report` defaults `boundary_condition="dirichlet"` (`validation.py:1018`), the
  opposite of the solver.
- Reproduction: strict xfails `test_unsupported_boundary_is_refused`, `test_unsupported_gauge_is_refused`
  (`tests/test_experimental_poisson_1d_layered.py`, on dev since 8018e191).
- Expected: a `ValueError` for any value other than `mean_zero_neumann` / `mean_zero`.
- Applied: `5f00da8d` (pending broad gate and independent review). The refusal follows plan §10.8 (a public parameter is
  refused, not deferred). Hamm's ruling text does not name P-070; the reading is to be confirmed. Closes when the
  candidate gate passes and the review accepts `5f00da8d`.
- Resolution 2026-11-29: closed. Review ACCEPT on `5f00da8d`; the broad gate at its descendant `f9f91973` reads 0
  failed. The refusal reading stands on the refuse-or-realize invariant (`artifacts/AGENTS.md`) and the like ruling
  on P-069 (Hamm 2026-11-28); reversible if Hamm rules otherwise. No changelog entry yet: one fragment under
  task-changelogfrag. Residual: the report's `boundary_condition="dirichlet"` default, now P-077. Review receipt: the
  state record at `fef81762` ("independent ACCEPT on 16dc1b96, 5f00da8d, …"). Closed-batch move waits on the
  file budget (O-BUDGET).

### P-069

- Date: 2026-11-23. Type: BUG. Area: simulation routes that do not realize HDP. Severity: medium (a requested rule
  is dropped without an error; the run's output carries no trace of it).
- Observation (Solmind R12, `artifacts/programme/design/plans/solmind/ephaptic_routes_r12_2026-11-23.md`): three routes run and drop
  an HDP request: `simulate_adex_seed_batch` with `enable_hdp=True`; homeostatic E/I with a simulate-time runtime
  (`Configuration.runtime(enable_hdp=True)` already refuses at construct); Izhikevich with `enable_hdp=False` and
  `hdp_params` given. Sibling routes (AdEx `Model`, HH, rate, LIF event scan) refuse with a `ValueError`.
- Reproduction: `pytest --runxfail tests/test_hdp_rules_ephaptic.py -k "seed_batch or homeostatic or without_enable"`:
  3 failed, "DID NOT RAISE".
- Expected: a `ValueError` naming the route, as on the sibling routes. Closes when the three strict xfails are
  plain tests that pass (todo T-P069).
- 2026-11-23: `simulate_adex_seed_batch` and homeostatic E/I now refuse (two xfails are plain tests, red on the
  old code). Left: the Izhikevich case, on Hamm's call (O-P069).
- Resolution 2026-11-28: O-P069 ruled refuse (Hamm 2026-11-28). `4c21c2aa` refuses non-default `hdp_params` with
  the flag off on the plain, homeostasis and continuation `simulate` routes and on `simulate_batch`; `noise_scale`
  stays accepted where the route consumes it. The last xfail is a plain test, red on the old code; 48 hdp-related
  test files 992 passed, 0 failed (CPU); independent review ACCEPT on 823d41ec (pre-amend, unreachable), then the test `match` tightened at 4c21c2aa.
  Closed; the move to a dated closed batch waits on the file budget (O-BUDGET).
- Corrections to the pinned R12 table (outside review, 2026-11-23): row 1's `v_rest` refusal is at
  `hdp_rules_ephaptic.py:106-107` (tree after the R13 docstring change), not 103-104; row 5's `drive_bias` update
  (`emitters_lif.py:3217-3223`) is drift and jump clipped to `b_min`, `b_max` (unbounded for this rule), not "jump
  add"; the "Run-time evidence" paragraph splits the second table, and rows 18-19 belong to it. The fix shifts
  `_model_simulate.py` lines after 1691 by 6 and after 3797 by 11 relative to the table's da42b095.

### P-067

- Date: 2026-11-22. Type: BUG (inferred, unmeasured). Area: `NeuronalTensor` pose, field proxy. Severity: unknown.
  Split from P-066 at its closure.
- Observation: `Pose3D.plane` "xz" and "yz" map the local depth axis to global y or x (`_PLANE_AXIS_MAP`,
  `jaxfne/neuronal_tensor.py:143-148`), while `project_laminar_sources` reads depth from `positions[:, 2]`
  (`jaxfne/fields/proxy.py`). An area posed in xz or yz would project its depth from the wrong axis.
- Expected: the proxy reads depth along the area's posed depth axis, or refuses a non-"xy" pose.
- Measured 2026-11-29 (one area, three layers, 30 neurons, 50 ms, seed 0): spikes equal across xy/xz/yz; field
  max |xz - xy| 255 and |yz - xy| 230 against an xy peak of 188. The defect holds.
- Resolution 2026-11-29: `536761d6`, `c42d7d73`. `simulate` with `record_fields=True` refuses an "xz"/"yz" pose on
  the routes that project the field (Izhikevich, homeostatic E/I) before any compute; AdEx, HH, LIF and rate record
  no field and are not refused. Refusal over a posed-axis proxy: the issue's second expected option and the
  refuse-or-realize rule; the posed-axis proxy is a 0.5.11 idea. Tests in `tests/test_neuronal_tensor_geometry.py`
  (refusal red on HEAD before; xz LIF/rate run; xy 45-degree rotation control). Reviews: REVISE on `536761d6`, ACCEPT
  on `c42d7d73`. Untested: homeostatic E/I (no tensor path constructs it) and xz AdEx/HH (they return before the check). Closed; the move to a dated closed batch
  waits on the file budget (O-BUDGET).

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
