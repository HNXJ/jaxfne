# todo stack

### T-AI-DOC — Explain AI-assisted and autonomous data-inspired modeling direction

[A then H] Proposed documentation alignment, not a new scientific feature or release criterion. Writes: `README.md`, existing `docs/reference/project/scope_and_status.md` and canonical modeling/quickstart documentation only. Blocked by: owner ruling if product scope, scientific claims or public acceptance would change.

2026-11-23: governance audit done (`docs/reference/project/for_ai_agents.md` removed; changelog and the RBS/RBD inventory shown to carry no governance; guard `tests/test_agent_context_hygiene.py::test_public_docs_carry_no_agent_governance`). Left: the OCMA reference-audit section and the direction text below. Blocked by: O-AIDOC.

JaxFNE is the biophysical neural simulation/modeling tool for researcher-directed and AI-assisted/autonomous model construction, simulation, falsifiable comparison with neural data, and iterative discovery. Keep the tested chain explicit: model assumptions and units → simulation → observable spikes/population/fields → data comparison, uncertainty and residual structure → constrained mechanistic revision. State that JaxFNE does not independently validate an empirical hypothesis and that Jomission is a downstream scientific project rather than a built-in package workflow. Do not claim a working autonomous research agent. Check: every public capability maps to current API/docs/tests, no duplicate definition or unsupported promise, original source-field identity and JDNA reduction semantics preserved, native docs/link gates and independent reviewer PASS.


Ordered smallest to largest by effort, end to end. `→` is the next step, `⇒` a branch on the outcome.
`[A]` agent, `[H]` Hamm. Each item names the command that closes it. A `∥` item runs beside the path in its own
lane (at most 3 lanes, one writer per file set, clones at `E:/repos/_wt/jaxfne/<lane>`).
Done items are deleted; history is in git.

Problems: `open_stack.md`; issues: `assurance/issue_log/ISSUE_LOG.md`; rules B1-B8:
`control/harness/evidence_and_workflow_rules.md`; paper goal G-0: `programme/design/plans/arxiv_paper_plan.md`.

## Tier 0: Solmind 0.5.10 execution (Hamm's go 2026-11-21, S19)

0. T-R49-FIX [A] (visual half moved to 0.5.11, Hamm 2026-11-25, plan §10.8; text half closed) Repair the caption findings of `artifacts/programme/design/plans/solmind/caption_audit_r49_2026-11-23.md` (text only;
   generated captions through `scripts/generate_gallery.py`). Then the visual half of R49 (print-size render).
   Closes when: every listed page:line is fixed or answered in the "R49 caption follow-up (2026-11-24)" of `solmind_0510_plan.md` (section 8), the docs gate and
   `mkdocs build --strict` pass, and an outside reviewer accepts. Blocked by: none.
   2026-11-24: text half closed (20ef57cf, e1a1cbe5; outside reviews ACCEPT). Rows with no repo source (EPSP,
   V1/V4/PFC expansions, construct 03 "mm", MVC#1 placement, `tutorials/index.md` cards) are listed for Hamm in
   `artifacts/programme/design/plans/solmind/solmind_0510_plan.md`, "R49 caption follow-up (2026-11-24)". Left: the visual half (print-size render of the 78 figures).

0. task-gpunondet [A] (moved to 0.5.11, Hamm 2026-11-25, plan §10.8: 0.5.10 acceptance is CPU) GPU run-to-run nondeterminism: the mechanism is `jax.ops.segment_sum` scatter-add
   (`jaxfne/emitters.py` `_segment_sum`); `XLA_FLAGS=--xla_gpu_deterministic_ops=true` removes it at about 2.8x per
   simulate. Measured on RTX A4000, jax 0.10.2: fresh processes differ in `sources` by up to 1.19e-6 (12 processes,
   HDP off, 60 steps x 20 neurons); V_m and spikes bitwise; CPU bitwise. Left: check whether the same cause makes
   `tests/test_paradigm.py::test_m2_chunked_rollout_equals_one_continuous_simulate` (exact V_m equality) fail on GPU
   (2 of 11 runs paired with a second test, 0 of 12 alone). Siblings fail on GPU and pass on CPU at fa62fb73
   (2026-11-25): `tests/test_hdp_dispatch.py::test_record_weight_trace_false_drops_w_trace_but_keeps_dynamics_identical`,
   `::test_simulate_batch_engages_hdp_and_default_is_unaffected`. GPU broad pytest at 29db4b15 (2026-11-25, `-n 4`,
   no preallocation): 116 failed, 8339 passed; all 116 pass on CPU. Reruns (flag x2, default x2, CPU, then
   `JAX_DEFAULT_MATMUL_PRECISION=highest` with and without the flag): 60 pass only with the flag (scatter-add); 17 pass
   with highest precision (TF32 matmul), 1 needs both; 36 fail under both, mostly CPU-pinned hashes and bit-exact
   pins (`test_inputs_xsource_t24` pins, canary chains, lane6b digest, q-oracle), plus pinned values off by up to
   abs 2.9e-4 (consolidation emitters), rel 5.6e-3 (izh2003 known answer), the experimental 1D Poisson solver not
   converging at N=81 (residual 1.21e-3 vs 1e-3) and jit vs non-jit numerics (`test_consumption_gate_055`); 2 are
   CPU-backend tests. Tables: `/mnt/e/repos/_wt/jaxfne/_temp_gpu_out/gpu_classification.md`, `gpu_h1.md` (vlix,
   not in git). Residual 36 diagnosed 2026-11-25 (`decision_matrix.md`, same folder): causes are CPU-jit codegen
   rounding recorded in the pins (CPU jit != sequential float32 in 7/8 Izhikevich cells; GPU matches), jit constant
   folding of exp/sqrt (correctly rounded) vs GPU device kernels (35.6% of float32 exp off by up to 2 ulp), summation
   order, `jax.random.normal` (4.7% of draws, <=3 ulp), and Poisson float32 conditioning. 1 fixed (`_noise_coef` host sqrt, merged 68956a75);
   O-GPU (1) ruled: `recorded_on("cpu")` on 21 pins (`_temp_pincontract`) plus a live CPU-vs-GPU check whose bound
   derivation (`live_check_bound.md`, same folder) awaits Hamm; 3 calls left in O-GPU;
   isolate the eager-vs-jit sites of `test_balanced_preset_acceptance`, composition, hdp_zero_rule, mcc2, hdp_delayed.
   `test_consumption_gate_055` tensor `[jit]` fails only at highest precision (exp fold, `emitters.py:1614`). The gates run tests on CPU (`JAX_PLATFORMS=cpu`, the CI backend). Also: the class name
   `TestProbeReportMetadata` (`tests/test_probe_operators_eeg_meg_emm.py:262`) still names `ProbeReport`. Closes
   when: each of the 116 either runs deterministic, states its tolerance with the measured bound, or is marked
   CPU-only. Deterministic GPU ops stay off by default (Hamm 2026-11-25) pending this row.

1. T-PLAN-EXECUTE [A] Work the tasks of `artifacts/programme/design/plans/solmind/solmind_0510_plan.md` (R01-R72,
   gates S01-S23; reviewed, audit 3 ACCEPT) at most 3 lanes including reviewers; a row runs only when its own gates
   are clear; recompute the frozen checklist only from exact-SHA receipts; stop at READY_FOR_OWNER_GO for Gate 5.
   R01, R03, R70, R72 done 2026-11-21; R02 and R11 done 2026-11-22 (O-7 ruled, plan amendment 2026-11-22; O-77 closed); R10 done 2026-11-22 (O-76 and O-NUM closed). Next: rows whose gates clear (plan §8 status names each
   hold). Closes when: prepublication readiness reported on one candidate SHA with Gates 1-4 green, issue-log Open
   empty and the release todo section drained (R51-R54). Blocked by: R04 by S21, R17 by S23, R57 by P-047; other
   rows by their S gate.

## Tier 1: blocked on a ruling

- T-FIG05 [A] re-freeze equivalence-gate fig05 and its C3 receipt under change control (Hamm 2026-11-23, plan §10.3
  item 10); print stdout in `_run_gate` failures. The freeze platform is macOS with matplotlib 3.10.9
  (`equivalence_gate.py` `byte_identity_pinned`), so a render from Windows or Linux cannot be the freeze. Closes when:
  `tests/test_equivalence_gate_v20260815.py` passes on darwin (O-FIG05, `assurance/mac_gate_attribution.md`).
  Blocked by: Mac access (T-MAC; `ssh vmac` timed out 2026-11-23).
- T-MAC [nonblocking; O-NUM closed 2026-11-22] macOS validation. Run `scripts/internal/onum_measure.py`, the
  five darwin-skipped tests (forced to run) and `tests/test_adex_route.py` / `tests/test_lif_tensor_route.py` on a
  Mac, and record per-test maxima with the environment and SHA in `o_num_ruling_packet.md`. Until then macOS stays
  UNKNOWN in verified coverage. Closes when: that receipt exists. Blocked by: Mac access (SSH to vmac refused).
- T-MATCH [A] run `python scripts/run_test_gate.py broad` unsandboxed on a matching host (Linux, jax 0.10.2) at the
  integrating SHA. Closes when: it reads 0 failed and CI is green on that SHA.
## Tier 2: 1 to 2 hours each

- task-crlfwriters [A] generators that rewrite a CRLF tracked file write LF on Linux (604 tracked files are CRLF in
  the index). Fixed with CRLF tests: `check_record_integrity.py --add` (2026-11-28), `sync_skills.py` manifest and
  `generate_operator_inventory.py` (2026-11-30; inventory freshness test added, it was 190 of 209 exports). Left (review
  2026-11-30, candidates by grep, each target's EOL unverified; `build_docs_assets.py:874` and `_score_common.py:90`
  checked and write no CRLF tracked file): `emit_atlas_results_055.py:68`, `measure_hdp_presets.py:100`, `hdp_v2_rho_sweep.py:221,314`,
  `generate_release_gallery.py:381`, `generate_atlas_figures.py:92`,
  `promote_atlas_state.py:66`, `gen_methods_055.py:113`,
  `generate_public_surface_contract.py:72`, `write_mcc3_seedfix_digest.py:114`, and the `run_*_etude.py`,
  `consolidate_hdp_controllability_etude.py`, `publication_figures/supplement.py`, `plot_frozen_etude_panels.py`
  writers. Closes when: each of these keeps its target's line endings (one shared helper), each with a CRLF test.

2. T-D3 [A then H] (moved to 0.5.11, Hamm 2026-11-23) Mejias 2016 G6 — re-tiered 2026-11-12 from "1 to 2 hours" to needs-a-signed-prereg. G6 is not a
   dashboard metric: `SOURCE_P1.md:70` defines it as the paper's full numerics unknown (time constants, weights,
   noise, delays, dt, seeds), and `PREREG_P3.md:1` is still "draft, UNSIGNED" with `(fill)` estimands at `:10` and
   `:26`. Missing: digitized figure targets, a verdict scorer, a rate-route driver, a P4-passing manifest, receipts.
   Closes when: a filled P3 is signed and G6 is scored under it; the inventory is in the lane's records.

## Tier 3: half a day

- task-ephaptic (T-98) [A] Ephaptic operator: rename it a distance-weighted lateral voltage coupling, take it out of HDP
  semantics, fix alpha's units and lag per route. Closes when: a test pins the same alpha meaning on LIF and
  Izhikevich.
- task-source-scope (T-99) [A] Source scope: write S's domain as (X, input) and the observation-claim scope of LFP, CSD, EEG/MEG
  from Q; name kernel LFP a separate factorization. Closes when: the scope text is reviewed.
- task-hinv (T-100) [A] H invariance: separate continuous-time invariance (barrier, `methods.md` Eq. 7) from discrete
  clamping and from stability. Outside the core claim. Closes when: the text states each with its evidence.
- task-dmap (T-103) [A] Discrete-map semantics: the discrete map defines the system; each claimed rule gets a stated
  consistency order and a dt-refinement test. Closes when: the tests pass for the core rules.
- task-n2-plant (T-104) [A] N2 extension table: each extension with its same-backend identity test and a planted break that
  fails it. Closes when: every planted break turns its test red.
- task-repl-tfne (T-105) [A] The replication record is scoped as simulator validation until at least two replication
  lanes run through `jaxfne.tfne` and the provenance map with verified receipts (2026-11-21). Closes when: two lanes'
  `jaxfne.tfne` receipts are verified and the plan's scope line is updated, or the plan states simulator validation
  as final.
- task-receipts (T-106) [A] Receipt durability: copy or hash-anchor each scored lane's receipts in a tracked location (Brunel's
  are on C:). Closes when: each scored G3 record names a tracked receipt path or sha256 that resolves.

17. T-90 [A] P-056 kernel-LFP deep-layer power. Closes when: a settled column shows deep alpha-beta power or the
    cause is named. 2026-11-15 step 1 done: the pilot's estimator, band, layer map, rates and N are not retained
    (only the diff at tag `archive/kernel-lfp`), so the deficit is unreproduced as measured; the chain
    kernel_lfp -> Welch -> 8-25 Hz power is validated on a known source (`tests/test_kernel_lfp_band_power.py`: tone
    power = analytic, x4 for x2 drive, shuffle 0.7%, zero 1e-14; a wrong-frequency expectation would miss by 14-18%).
    Spec draft: `programme/design/capabilities/p056_diagnostic_spec_v1.md` (estimand, controls, sizing; unsigned). Resource smokes done 2026-11-15 (N 1000 reviewed ACCEPT; N 2000 within limits; receipts in spec 5b, 5d): say nothing about P-056. iSTDP-off control (spec 5e, 5g): `hdp_rule_params={"eta": 0.0}` keeps I-to-E weights at 0 and removes the E-rate change under PV or SOM drive that default iSTDP produces (E ratio 0.876 and 0.969, 5 seeds, far outside spread); resource-smoke network only. Independent review of 5d to 5g: ACCEPT 2026-11-15, six minor corrections applied; open: a fixed-weight control at the grown mean separates plasticity from nonzero weights (unrun). Blocked on owner inputs: population map, per-class N, weights, drive, deep-power threshold; no P-056 intervention until set.
    Next: rebuild the column pilot from the AdEx route with its metric fixed first (bands, L2/3 normalization,
    layer map), record per-layer rates and N, then discriminate candidates (rates, deep kernel amplitude,
    coherence radius) by single-variable interventions; keep the observed deficit as the baseline row.

## Tier 4: a day or more

- task-mixfam [A] Expansion after the core (Hamm 2026-11-19, "start narrowed core, we will expand as we go"):
  mixed-family circuits through one factorization; two families in one tensor are refused since c6ee232e (2026-10-13;
  `jaxfne/neuronal_tensor.py:2953-2959`). Starts after the core's stage 2 gaps close. Closes when: a two-family
  circuit runs through `field()`/`probe()` with a test, and the plan's headline is re-reviewed.

18. T-87 [A] F4 scored benchmark across N, CPU only (checklist B2 and B3, 7 pts; the GPU half moved with task-gpunondet
    2026-11-25). Status 2026-11-28: manifest writer (`b1_harness.py --manifest`), the 20% reference check
    (`--check-validity`, amendment 3), seed-mean E rates in all four tools, the M1 timed-seed fix and the baseline venv
    `~/.venvs/b3` (brian2 2.11.0, NEST 3.10.0, pytest) are in (eeb1fd34); float64 cells run in x64 (aed1343e).
    jaxfne cost estimate 2026-11-29 (21 smokes, one sample each, 100 ms, seed 1, x10 to the 1000 ms grid, inferred linear; cell =
    construct + compile + (6 + B·[B>1]) runs; f64 ÷ f32 1.34 M1, 1.40 M2; full ≈ off): CPU h per 18 cells M1 1e2/1e3/1e4
    0.05/0.5/24.4, M2 0.05/1.9/188.4 (RSS 16 GB), M3 all 0.55; total 216 h serial. N = 1e5 inferred infeasible
    (M2 RSS and run ~N² 1e3→1e4, so ~1.6 TB; M1 run grew 48× 1e3→1e4, so 17 h (b1, ×48) to 225 h (b32, ×100) per cell). Ruled (Hamm 2026-11-29, option 1): N = 1e5 not run,
    the rest unchanged (amendment 4; `GRID_NOT_RUN`). Baseline cost 2026-11-29, inferred (15 smokes, one sample each,
    100 ms, seed 1; assumed: x10 linear to 1 s, 1 warm-up + 5 seeds, one cell per tool, model and N, Brian2 numpy target (`b1_brian2.py --target` default),
    which ran M2 N1e3 in 0.29 s against 23.6 s for cython, one sample each): run per 1 s sim at N 1e2/1e3/1e4 brian2
    M1 1.5/2.1/7.7 s, M2 1.7/2.9/2496 s; NEST M1 0.05/0.5/16.5 s, M2 0.05/11.2/30684 s; Jaxley M3 N 1/10/100
    3.5/33/329 s. Total ~56 h serial, NEST M2 1e4 ~51 h. B2 + B3 ~272 h serial (cells timed one at a time).
    Baseline plan and driver in (584b1deb + fix): `--driver --baselines --b3-python ~/.venvs/b3/bin/python
    --receipt-dir <b2_0510>/baselines`, 35 cells (8 not run); jaxfne half `--driver --only-device cpu`; cell timeout
    72 h. Left: the `budget_files` raise for the cell receipts (§10.3 item 13; jaxfne CPU 162 run cells + baselines 27,
    plus plans and manifests) and the run at the candidate SHA.
    The run is pinned to the candidate SHA, so it starts after the code work.
    Ruled (Hamm 2026-11-29): N-first serial; stage 1 (N ≤ 1e3) authorized, then re-cost and review before N = 1e4;
    no concurrent cells; the full campaign not authorized. Driver change in (f9f91973..e7946910). The stage-1 launch at
    e7946910 was stopped before any cell (2026-11-29): the driver enforced only timeout and receipt status. The driver
    now also stops on a nonfinite number in a receipt, an in-cell `validity.valid` false, and a cell over
    max(2x its estimate, 10 s) (the 10 s floor: Hamm 2026-11-29, run control only; `--estimates`, per-cell JSON
    from the smokes; a cell without one is not run; a kept receipt over its threshold stops every rerun until
    re-costed); each receipt gets a `driver` block (wall, estimate, stop threshold, loadavg before and after). The
    cross-tool 20% check stays `--check-validity` after each stage. Run plan 2026-11-29 (costs above, inferred). Mandatory: every prereg cell except
    `GRID_NOT_RUN` (jaxfne CPU 162, baselines 27); no optional cells. Smokes: done (21 + 15); one more 100 ms
    smoke per driver at the candidate SHA before the full run. Order (N ≤ 1e3 done as Stage 1, below; N = 1e4 gated): N ≤ 1e3 cells first (jaxfne ≈ 3 h, baselines
    < 1 h, so the whole small-N grid is checked inside a day), then N = 1e4 (jaxfne M1 24 h, M2 188 h; NEST M2 51 h
    in one cell).
    Checkpoint: one receipt per cell; a rerun skips cells with receipts; per-cell timeout 72 h. Stopping rules: a
    cell over 2x its estimate, a validity failure (`--check-validity`) or a nonfinite metric stops the run for
    re-costing; a timeout is recorded, not retried silently. Parallelism: the prereg names no concurrency rule and the
    metrics include wall time, so concurrent cells on one host change the measurement; serial wall time ≈ 272 h
    (≈ 11.3 d). Concurrency (k cells on disjoint pinned cores, RSS ≤ 16 GB each against 184 GB) would need a prereg
    amendment and a contention control (selected cells re-timed alone): Hamm's call.
    Stage 1 done 2026-11-30 at f9db7575 (result and re-cost in `state.md`): the validity stopping rule fired (M1 jaxfne
    and NEST vs Brian2; NEST M2 N1000 runaway). Cause: two baseline-port bugs, fixed (P-078); jaxfne is within tol of
    the fixed references. Ruled 2026-11-30 (Hamm's go on the recommendations): amendment 5 declared, N = 1e4
    authorized; next: the scored run at the 0.5.10 candidate SHA.
    Closes when: the receipt records all 6 metrics and is evaluated against the purchase gate.
20. T-C1 [A] (moved to 0.5.11, Hamm 2026-11-23) Augmentation ensemble study with provenance and the Fig. S7 panel (checklist C1, 4 pts). Closes when:
    Fig. S7 renders from pinned receipts. Blocked by: S17.
21. T-92 [A] 0.5.10 exit gates 1-5 (30 pts): broad gate, CI, replications audit and dashboard fresh on one SHA;
    version and changelog; second review receipt; then Hamm's tag and publish. Closes when:
    `python scripts/run_test_gate.py broad` and `python scripts/check_replications.py --check` exit 0 on one SHA
    and the review receipt is committed.
    Status 2026-11-25: Gate 2 needs R04 (matching-host broad run on the candidate; S21 ruled Linux jax 0.10.2, which the
    gate venv has) and R53 (RC gates on the candidate; `CI (Release & Scheduled)` is active). Gate 3 needs the 0.5.10
    version bump and `release_body.py --check`. Gate 4 needs a second review receipt. Gate 5 is Hamm's.

## 0.5.10 rows still open, carried with their checks

23. T-R28 [A] Hamm's 2026-10-28 rulings left: dashboard P1 then P2 (moved to 0.5.11 with F6, Hamm 2026-11-23; ruling text not in the repo,
    `programme/design/plans/solmind/solmind_0510_plan.md:315`); the jitter reader on larger sets; C4's arbitrary-angle S3 panel; C6
    `geometry="laminar"` with Brian2 and Jaxley baselines. Closes when: each has a commit with its test or receipt.
25. T-32 [A] (moved to 0.5.11, Hamm 2026-11-25, plan §10.8) 0.5.11 lanes picked 2026-11-08 (O-87; `etudes/papers/{lee2025,mazzoni2015}/NOTES.md`): Lee 2025 Fig 6
    and Mazzoni 2015 Fig 5 RWS proxy. Closes when: each has a signed P3 prereg.
26. T-54 [A then H] (moved to 0.5.11, Hamm 2026-11-25, plan §10.8) awesome-jax PR after 0.5.10 and 7 replicated papers. Closes when: the PR is open with Hamm's go.
27. T-11 [A] (moved to jnwb, Hamm 2026-11-25, plan §10.8) CAMINOS NWB excerpt for jnwb `tests/`. Closes when: `git -C D:/repos/jnwb grep -n caminos -- tests/`
    returns its test.
    T-RG [A] (moved to komposer, Hamm 2026-11-25, plan §10.8) komposer `run_guard.py stop` cwd fallback. Closes when: that test passes from a foreign cwd.
27. T-94 [A] (moved to 0.5.11, Hamm 2026-11-25, plan §10.8) Ephaptic coupling (Hamm 2026-11-17 spec; placement ruled: membrane via `drive_bias`): rule
    `ephaptic_field` and `ephaptic_kernel` (`jaxfne/hdp_rules_ephaptic.py`, `tests/test_hdp_rules_ephaptic.py`),
    outside review ACCEPT 2026-11-17, on dev since c25182ea (broad gate 0 failed in a regular clone). Left: the
    exogenous-field contrast (imposed field through the drive schedule vs the rule, same kernel); the poster's
    hypotheses (shared variability, decoding) as a signed prereg. P-057 closed 2026-11-18 (backend mismatch; P-062).
    Closes when: the contrast test passes (plan R19).

## Owner queue (asked one at a time, in this order)

28. [H] OCMA round 4: re-rule the rater with no reachable second model family on this host. Cause observed
    2026-11-12: Group Policy sets `ExecutionPolicy=AllSigned` so `cursor-agent.ps1` cannot run; the direct
    `node.exe index.js` launch gets past that but Cursor refuses `--sandbox` on Windows; agy produced no output.
    Options: a macOS/Linux host with Cursor; opencode Muse as the second family; defer the round.
29. [H] T-72 NeuroAI 2027: deadline 2026-11-20 23:59 AoE lapsed; the repo holds no submission receipt (last
    record a1d12c5b, 2026-11-02: draft built, three owner decisions queued). Closes when: Hamm confirms lapsed or
    supplies the receipt.
30. [A] T-25 retired names in dated records: history allowlist (asked in jchat, jynx keeper).

## Beside the path (∥, at most 3 lanes)

31. ∥ [A] T-8 standing: each new score updates `dashboard/sources.json`, regenerates, pushes dev.
32. ∥ [A] T-10b jnwb proxy-claim wording gate or a dated drop; T-42 CI plan steps at the first rc; T-49 closed lane
    folders by kind.

## Crazy Sailor M2 (merged to dev 2026-11-20; contract §12)

Scope and decisions: `programme/design/plans/crazy_sailor/m0_contract.md` §12.9. Ordered by effort.

- CS-3 [A] Generic `controller.init/step` adapter (§12.3.1). Closes when: a test drives the M2 controller through the generic interface and reproduces the rollout trajectory on the fixture.
- CS-4 [A] 60 s closed-loop episode (3000 control intervals) with spikes, motor commands, positions and distance recorded. Closes when: one reproducible run records SHA, config and seed, with 3000 intervals.
- CS-5 [A] Dashboard page "The Crazy Sailor" from the CS-4 run. Closes when: it renders from that run's data with provenance. Publishing needs Hamm's authorization.
- CS-6 [A] GIFs of the CS-4 trajectory. Closes when: the GIFs render from that run. Blocked by: CS-4.
- CS-7 [A] Spike-level feedback validation. Measured by contract §13.1 L2–L3. Closes when: a declared regime shows a reproducible nonzero change in motor counts with distance, or the null is recorded.
- CS-8 [A] Goal-directed navigation. Measured by §13.1 L3 on the held-out set, which waits on EX-12. Closes when: the decoded force points toward `p*` over the declared episode set, against the F0 and F5 controls.
- CS-9 [H] Empirical calibration of `b_i`, `g_i`, `d0`, the E/I weights, and fixed vs learned weights (§12.6). Hamm supplies the values with sources; the agent does not choose them. Closes when: the values are recorded in the contract and the M2 tests are re-frozen.

## Crazy Sailor exploration (contract §13; exploratory, not confirmatory)

Goal and checklist: `programme/design/plans/crazy_sailor/m0_contract.md` §13.1, §13.5. Lanes run in parallel, at most three.

Done (results in contract §13.8 registry): Lane A (F2, F2b, F4 vs F1, not F0), Lane B (F3, F5), Lane C (F0 zero-encoder, F1, F6); each re-derived from its JSON.

- EX-15 [A] Seeds are not replicates: the M2 fixture has no stochastic input, so every seed gives one trajectory. Add seeded start jitter (§13.7). Closes when: EX-12 passes and the held-out set is generated. Blocks: every CI in §13.
- EX-20 [H] Primary metric: the §13.4 tail mean is K-dependent for F1 (K = 600: 526; K = 3000: 4114) because F1 runs away at constant speed after the transient (R-10). Propose a metric that does not depend on K (for example time to radius r1, distance at a fixed time for each K, or drift rate), then freeze it. Closes when: Hamm's metric is frozen in contract §13.4 (O-4). Blocks: EX-12.
- EX-21 [H] Stage-1 working title and provisional abstract ("Fixation Boat", 2026-11-19) are not frozen. Mismatches with the implemented model: "biophysically detailed" (the circuit is 10 LIF neurons, contract §12.3.4, `paradigm.py` emitter "lif"); reward "when the boat enters a predefined fixation region" (implemented reward is dense −Δe, §13.3 F3; no fixation region exists); "fixation" is not a contract term (the goal is drive to p*, §13.1); "HDP-dependent STDP" (F3 uses the HDP eligibility rule, `jaxfne/hdp_rule.py`; "STDP" not checked). Closes when: Hamm picks wording that matches the implemented model, or approves a new goal and scope, recorded in `goal_stack.md` or the manuscript plan. Blocks: manuscript Stage 2.
- EX-22 [A] Revise §13.7 for the critic round (Agent C, VERDICT REVISE, 9 findings; critique file blocked by a hook, text in the handback). Fix: (1) pin the window: pre-step `errors[480:600]` gives F1 = 526.32, post-step positions 481..600 give 527.86, same trajectory; (2) gate each contrast Δ_j, not per-strategy D_j; exempt F0; add an L2 weight-change gate before any CI; (3) name the baseline per contrast (F1 for H-on-F1, F3 at η = 0, F5 for the shuffle); (4) F1 falsifier names its metric (tail D_j ≤ R: 0 of 3 so far; transient min_k ≥ 1 < R: 2 of 3, R-11); (5) F4 ≡ F2 by construction, report as duplicate, and fix its description (scales input amplitude); F2b missing from §13.3 and §13.6; (6) shuffle permutation seed per start; (7) mark R-03/R-04/R-06 CIs "no CI" (n_eff = 1); (8) pin the dev-start draw call (`default_rng(2025).uniform(0, 2π, 20)`, used in R-12). Closes when: §13.7a records each finding resolved or rejected with a reason, and a fresh reviewer (not the writer) re-reads it.
- EX-24 [A] Directional positive control on the 10-neuron fixture with the Option A encoder (owner, 2026-11-19): a known-correct controller must bring the boat to p* from all 20 dev starts. Replaces EX-9 for the critical path. Closes when: a JSON with per-start final distance and fixation occupancy, re-derived from source. Blocked by: none.
- EX-25 [A] Build the 100-neuron LIF circuit spec (E/I 80/20, fixed-seed sparse recurrence, four motor groups, Option A encoder) and run zero-drive and stationary controls. Closes when: a spec file and control JSON exist, and the controls match the expected values. Waits on Hamm's O-8 and O-9 (`open_stack.md`).
  Progress 2026-11-19: spec `code/dev100_model.py`; R1, R3, R5 PASS; R2, R4 FAIL (O-8); P1 PASS 20/20, N1 0/20, T05 20/20 (`dev100_gate_record.md`). Files moved to jomission branch `_temp_plasticity_boat` (pushed at 280ebd0; the 13 files are under `_temp_plasticity_boat/artifacts/programme/`); the next step is the jomission todo `PB-DEV100-V2-VALIDATION` (BLOCKED on O-8 and the JaxFNE pin). Open: O-8 (criteria v2 or drop), O-9 (decoder sum vs mean). Not closed: the controls do not match the frozen expected values.
- EX-26 [H] Freeze the eight-strategy list and the metric (jomission `_temp_plasticity_boat/artifacts/programme/design/plans/plasticity_boat/protocol_v0.md` §3 to §5; resolves EX-20). Blocks: all confirmatory runs. Owner decision: confirm S1 to S8, or name changes. Closes when: `protocol_v0.md` §3 to §5 are marked frozen (O-6).
- EX-28 [A] Move every figure-source JSON from `_temp/` to a tracked path before citation. Closes when: `git ls-files` lists each source and each figure's legend cites it.
- EX-29 [H] Permission to download the AAAI-27 Author Kit (https://aaai.org/authorkit27/; the file size and name are not yet known). Needed for the reproducibility checklist text and the style file for the build gate. Closes when: Hamm's yes or no is recorded here.
- EX-31 [A] Plasticity Boat checks that run in jomission `_temp_plasticity_boat`, carried here so they are not lost: the 33-file tier-0 suite under `suite_lock` (not run; the sandbox denies the shared `suite.lock`), and the `release_artifacts` gate (not examined; dist absent). Closes when: each run's summary line is read and recorded in jomission `HANDOFF.md`, or the handoff marks it not run with the reason. Blocked by: none.
- EX-17 [A] F6 rerun storing d[600] and the κ = 0 equivalence. Closes when: F6 mean is recomputed under the pinned window (errors[480:600]).
- EX-19 [A] Decoder sweep over e in [0, 5] to check the "+x at every distance" claim (critic finding 7). Closes when: the crossover e is reported from the tonic and baseline values.
- EX-9 [A] Labelled directional-encoder scenario S3-dir (separate from the fixture; gain on the +x/−x channel by sign of p_x). K=200, starts ±5. Closes when: a JSON with per-start final distance and a corrective-direction count. Blocked by: none; explicitly not the M2 fixture.
- EX-10 [A] Labelled symmetric-gain scenario S1-sym (g[1] = 24). Prediction: zero net force, boat stays. Closes when: a 40-interval probe confirms or refutes it.
- EX-11 [H] Hamm decision on the fixture defect (contract §13.7): keep the fixture, or approve a labelled separate scenario. Closes when: Hamm's choice is recorded in contract §13.7 (O-3). Blocks: confirmatory runs, §13 conclusions, integration.
- EX-12 [H] Hamm approval of §13.7 gates (after EX-8) before any held-out run. Closes when: Hamm's approval is recorded in contract §13.7a. Blocks: the held-out confirmatory set (N = 40).
- EX-13 [A] Lane A F0 vs F1 K=600 discrepancy (527.86 vs 526.32): find the cause or record it unresolved with the two paths. Closes when: a 40-interval run of both code paths is compared bit-wise and the K=600 cause is named or marked unknown.
- EX-14 [A] Scale the best one or two strategies to S2. Closes when: n ≥ 20 start-level results per cell. Blocked by: EX-11, EX-12.

## Deferred, each with its trigger

T-F5-tune (0.5.11; deferred by Hamm's F5 split 2026-11-28, O-F5SPLIT): `Model.tune` candidate batching stays serial (`CANDIDATE_BATCH_STATUS`, a string beginning `serial_only`, at `jaxfne/_model_tune.py:150-157`); no equivalence is implied for 0.5.10. Trigger: the 0.5.11 lane opens. Closes when: a test proves batched `Model.tune` results equal serial ones, including order dependence, reproducibility across seeds and the gradient tests (R39).

task-m1prof (0.5.11; amendment 6 assessment, Hamm 2026-11-30): profile M1 LIF's synaptic path before any optimization. Observed (CPU, f32, B 1, full): median 5.3 s per 1 s run at N = 1e3 (range 5.0-7.8 s, scored receipt `M1_N1000_float32_cpu_B1_full.json`); 22.4 s per 100 ms run at N = 1e4, mean E rate 2.93 Hz, compile 49 s (unscored cell, `/mnt/e/benchmarks/jaxfne_b2_0510_diag_28c8f4d1/`), extrapolated to ~224 s per 1 s (assumed linear in steps), ~42x for 10x N; dense O(N^2) work per step is inferred, not shown. Falsifier (corrected 2026-11-30 after the Opus review: at fixed p, synapse count and spikes x fan-out both scale as N^2, so N alone cannot separate them): at fixed N = 1e3, sweep in-degree (x0.5, x2) and rate (eta); per-step time that follows edge count and not rate supports the all-edges path, time that follows rate rejects it. Candidate repair (both reviews): spike-driven delivery, e.g. the AdEx tiered CSR `_event_delivery` (`jaxfne/emitters_adex.py:746-829`), and skipping the `n_net` segment sum when `eta_rp_mV == delta_sra_mV == 0` (`jaxfne/emitters_lif.py:3127-3130`). Closes when a profile receipt (per-op time at N = 1e3 and 1e4) names the dominant op. 0.5.10 stays frozen. Trigger: 0.5.11 work starts.

task-reviewfu (0.5.11; deep reviews 2026-11-30, Opus fallback and Gemini Neon, at 3d06e116; findings checked against the code before recording; fixed in 0.5.10 by Hamm's ruling: the stale compile cache and the `int(ms / dt)` step truncation). Open, each with its closing check: (a) LIF `_cascade_step` (`jaxfne/emitters_lif.py:210-300`) never reads `t_ref_ms` and nothing refuses `t_ref_ms > 0` under `event_order` (grep, not run): refuse or implement, red test first; (b) claim ledger: CL-20 says 7/7 decoded-pixel identical while O-FIG05 holds fig05 stale; CL-09 M_X values all below its own 0.08 threshold with no frozen H1-H3 receipts; CL-18 at noise_scale 0; CL-22/CL-26 on one realized network with the P-048 default flip; CL-24 against P-BALANCED passing: qualify or re-status each (Hamm's call), closes when a check lists 0 SUPPORTED rows without a reproduced-at SHA; (c) stale text: the comment at `jaxfne/neuronal_tensor.py:89-92` says `lif` is refused at bridge time while `ROUTABLE_TENSOR_EMITTER_FAMILIES` (:94) routes it; `artifacts/publication/REVIEW_NAVIGATION.md:119-122` names 0.4.16/0.4.17 as current; `Net`/`Config` still exported (`jaxfne/public_surface.py:114-115`): closes when each text matches the code (grep shows none left); (d) `key=None` becomes `PRNGKey(0)` silently (`jaxfne/emitters_lif.py:3106-3107`): closes when a test shows `key=None` is refused or documented as seed 0; (e) B1 claim discipline: Brian2 runs its `numpy` target (`artifacts/runs/benchmark/b1/b1_brian2.py:321`) and the prereg names none, so no 'faster than Brian2' text without a declared target; report CV_ISI and synchrony beside the 20% rate check: closes when the B1 report states the target and both statistics; (f) digest: claim ledger schema v2 (paper_section, reproduced_at, at_head, controls, verdict_history) with one generated view; both reviews propose it: closes on Hamm's schema ruling and a generator check. Gate 4 review of b936ebbc (Gemini Neon, NON-BLOCKING; receipt `/mnt/f/warehouse/jaxfne/rc_b936ebbc/`), held for 0.5.11 by the 0.5.10 freeze: (g) `_without_seeds` drops every `seed` key, so two calls differing only in a user-registered rule's `hdp_rule_params["seed"]` share one LIF closure (inferred; no built-in rule reads one, grep of `jaxfne/hdp_rules*.py`, `istdp_vogels2011.py`): key `hdp_rule_params` whole, red test first; (h) `_config.py:199` and `neuronal_tensor.py:565` in_degree refusals omit the `sampling="multinomial"` hint that `connectivity.py:192-206` gives: closes when all three name it; (i) `jaxfne.billeh2020` and `fields.hagen2016_cells` need an explicit submodule import: import them in the package `__init__`s or document it; (j) `_simulate_arrays` cache keys omit `sched is None` (`_model_simulate.py:770`) while `_forced_key` keys it: a test that a paradigm switch compiles a new closure; (k) log bounds `(lo, hi, "log")` lose `"log"` when exported (`optim/core.py:227`, `_model_tune.py:117`): a round-trip test. Blocked by: (b) and (f) on Hamm; the rest none. Source reports were session scratch (not kept); this row is the record.

experiment_a b0/b1/b3 receipts (P-066 review minor, z now in mm), trigger: their next regeneration; re-record them then.

P-053 follow-up, trigger: a new hypothesis or coverage requirement. T-83 (2026-11-15, `artifacts/etudes/papers/pcl/port/P053_sparse_fixture_result.md`)
is NOT_REPRODUCED under criteria Amendment 1 only; V1's LAT half is never consumed and V1 adds information beyond V3
in seed 0 through TD, so no general sparse-weight equivalence is shown. Source-only discriminators (event order,
repeated addresses, ties, zero vs epsilon weights) are in `artifacts/assurance/issue_log/p053_p056_source_audit_2026-11-13.md`. AUD-02 reproduced 2026-11-15: a pinned receipt that is corrupted, status-flipped or deleted is flagged; a new
unparseable or status-less receipt is not a record by design (`_is_final_receipt`); no bypass, pinned by
`tests/test_record_integrity.py::test_corrupt_receipt_unpinned_is_not_a_record_but_pinned_is_caught`.

File-count budget: `budget_files` 2825 (S16, Hamm 2026-11-21; tree 2813 files), `budget_bytes` 96.4 MB. Trigger: the next needed new file. Action then: find removable files with evidence (match-cleanup), or ask Hamm for a `budget_files` ruling; never raise it unasked.

AT-10-R6 RSS growth before any run over 100 s; A8 gh-pages policy; architecture split on a measured bottleneck;
C5-C7 zero/NaN contract; the UNTESTED-exact refusal tail and O-67 skips; S27 population family; agent transport
(MCP); 0.5.4 items 1b and 0; the 2026-09-20 owner calls; Atlas ladder; the mechanism rule proposal; stored-only
fields when a caller needs one; the tracked `w3b_scan_run.log` at the next W3b refreeze.
Directions, open: augmentation runs; `pcl_stdp_h2`; structural HDP; primate primary-connection mode; theory F3-F5
and Lean proofs; Python 3.15 in CI once its wheels exist.

## Long-term quality and OCMA programme (planning; no new release authorization)

The unified scope, evidence gates, thinning protocol and proposed milestones 0.5.12–0.5.15 live only in `artifacts/programme/design/plans/ocma/ocma_jaxfne_0.5.10-0.5.15.md`. Keep the ordered 0.5.10 → 0.5.11 → 0.6.0 execution path above until Hamm approves a changed release sequence. At the 0.5.11 planning boundary, translate the proposed next milestone into smallest actionable rows with explicit checks; do not duplicate the roadmap here or treat planning as a signed protocol.

## OCMA cross-project assessment routing (planning only)

Dated scorecard: `artifacts/programme/design/plans/ocma/ocma_jaxfne_goal_match_2026-11-12.md` (JaxFNE 52/100, OCMA 55/100 provisional, not release scores). The top executable JaxFNE task is T-PLAN-EXECUTE. OCMA owns its local HOLD and paused R4-1; this JaxFNE planning note changes no OCMA file or gate. On completion of 0.5.10, use the unified plan to propose the next smallest checked todo rows; do not alter existing release acceptance or owner goal/fact stacks.
