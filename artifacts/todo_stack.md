# todo stack

Ordered by release milestone (`0.5.11` through `0.5.15`, temporally optimal: prerequisites above dependents, smallest ready items first). `→` is the next step, `⇒` a branch on the outcome.
`[A]` agent, `[H]` Hamm. Each item names the command that closes it. A `∥` item runs beside the path in its own
lane (at most 3 lanes, one writer per file set, clones at `E:/repos/_wt/jaxfne/<lane>`).
Done items are deleted; history is in git.

Problems: `open_stack.md`; issues: `assurance/issue_log/ISSUE_LOG.md`; rules B1-B8:
`control/harness/evidence_and_workflow_rules.md`; paper goal G-0: `programme/design/plans/arxiv_paper_plan.md`;
long-term roadmap (`0.5.10–0.5.15`): `programme/design/plans/ocma/ocma_jaxfne_0.5.10-0.5.15.md` and
`etudes/meta/plans/release_plan_0.5.9-0.6.0.md`.

## 0.5.11 (Correctness, Semantics & Evidence Hygiene — O-0511 scope option 1)

Opened `2026-12-01` after `0.5.10` publication (`3e8af3bb` / PyPI) and Hamm's `O-0511` split ruling (`11A`, `11B`, fast `11E` diagnostics, and `task-pbtransfer` cleanup).

- task-0511plan [A] Translate the 0.5.11+ scope into rows with closing checks: one row per open checklist item
  (C1, C2, C9-C12) and figure (F8, S15) of `programme/design/plans/arxiv_paper_plan.md`, each naming its
  script or gate, plus the Stage 2 gap rows still open there. The fifteen-stage table of that plan is the
  authoritative manuscript workflow (Hamm 2026-11-22): each row maps to its open stage. The paper checklist ids
  are not the release-plan package ids: T-C1 is package C1, the augmentation study (paper checklist C7). Existing
  checkers to start from: `scripts/check_manuscript_claims.py`, `check_claim_ledger_055.py`, `build_manuscript.py`.
  The plan goes to a non-writer for review before any row runs. No new plan file. Closes when: every open
  checklist item and figure names a todo row here and `artifacts_check.py` reads no major. Blocked by: none.
  2026-12-01: packages 11A-11H, proposed goal edits, and `artifacts/` survey (cuts 1-6) drafted in
  `release_plan_0.5.9-0.6.0.md` and ruled in `O-0511` (except goal edits); cuts 1 and 3 done; roadmap unified
  through `0.5.15` across both roadmap docs, dashboard, and stacks (`B-2026-12-01-10`). Left: per-item rows for
  C1, C2, C9, F8, S15 (`11C` in `0.5.13`).

- task-p076parity [A] P-076 (issue log): bounded parity test, `return_state=True` against none, V_m rtol
  stated with its measured ulp bound. Closes when: the test passes on jax 0.10.2 (`~/.venvs/jaxfne`) and
  jax 0.11.x (`~/.venvs/py315`). Blocked by: none.

- task-annrecurse [A] (11A; review of 3e8af3bb): `_ann` in `scripts/generate_operator_inventory.py` renders a
  top-level ForwardRef or Union but not one nested in a generic (`dict[str, Optional[int]]` prints differently
  on Python 3.11 and 3.14); no `jaxfne.__all__` annotation has that form at 3e8af3bb (reviewer walk of 1,156
  annotations). Closes when: `_ann` recurses through generic args with a test case. Due at once if a non-string
  nested annotation enters `__all__`. Blocked by: none.

- task-crlfwriters [A] (11A) generators that rewrite a CRLF tracked file write LF on Linux (604 tracked files are CRLF in
  the index). Fixed with CRLF tests: `check_record_integrity.py --add` (2026-11-28), `sync_skills.py` manifest and
  `generate_operator_inventory.py` (2026-11-30; inventory freshness test added, it was 190 of 209 exports). Left (review
  2026-11-30, candidates by grep, each target's EOL unverified; `build_docs_assets.py:874` and `_score_common.py:90`
  checked and write no CRLF tracked file): `emit_atlas_results_055.py:68`, `measure_hdp_presets.py:100`, `hdp_v2_rho_sweep.py:221,314`,
  `generate_release_gallery.py:381`, `generate_atlas_figures.py:92`,
  `promote_atlas_state.py:66`, `gen_methods_055.py:113`,
  `generate_public_surface_contract.py:72`, `write_mcc3_seedfix_digest.py:114`, and the `run_*_etude.py`,
  `consolidate_hdp_controllability_etude.py`, `publication_figures/supplement.py`, `plot_frozen_etude_panels.py`
  writers. Closes when: each of these keeps its target's line endings (one shared helper), each with a CRLF test. Blocked by: none.

- task-reviewfu [A] (11A for (a),(c),(d),(h),(i),(k),(l),(q),(r),(s); fast 11E for (e); 11C / 0.5.13 for (b),(f);
  deep reviews 2026-11-30, Opus fallback and Gemini Neon, at 3d06e116; findings checked against the code before
  recording; fixed in 0.5.10 by Hamm's ruling: the stale compile cache and the `int(ms / dt)` step truncation).
  Open, each with its closing check: (a) LIF `_cascade_step` (`jaxfne/emitters_lif.py:210-300`) never reads
  `t_ref_ms` and nothing refuses `t_ref_ms > 0` under `event_order` (grep, not run): refuse or implement, red
  test first; (b) [0.5.13 / 11C] claim ledger: CL-20 says 7/7 decoded-pixel identical while O-FIG05 holds fig05
  stale; CL-09 M_X values all below its own 0.08 threshold with no frozen H1-H3 receipts; CL-18 at noise_scale 0;
  CL-22/CL-26 on one realized network with the P-048 default flip; CL-24 against P-BALANCED passing: qualify or
  re-status each (Hamm's call), closes when a check lists 0 SUPPORTED rows without a reproduced-at SHA; (c) stale
  text: the comment at `jaxfne/neuronal_tensor.py:89-92` says `lif` is refused at bridge time while
  `ROUTABLE_TENSOR_EMITTER_FAMILIES` (:94) routes it; `artifacts/publication/REVIEW_NAVIGATION.md:119-122` names
  0.4.16/0.4.17 as current; `Net`/`Config` still exported (`jaxfne/public_surface.py:114-115`): closes when each
  text matches the code (grep shows none left); (d) `key=None` becomes `PRNGKey(0)` silently
  (`jaxfne/emitters_lif.py:3106-3107`): closes when a test shows `key=None` is refused or documented as seed 0;
  (e) [fast 11E] B1 claim discipline: Brian2 runs its `numpy` target (`artifacts/runs/benchmark/b1/b1_brian2.py:321`)
  and the prereg names none, so no 'faster than Brian2' text without a declared target; report CV_ISI and synchrony
  beside the 20% rate check: closes when the B1 report states the target and both statistics; (f) [0.5.13 / 11C]
  digest: claim ledger schema v2 (paper_section, reproduced_at, at_head, controls, verdict_history) with one
  generated view; both reviews propose it: closes on Hamm's schema ruling and a generator check. Gate 4 review
  of b936ebbc (Gemini Neon, NON-BLOCKING; receipt `/mnt/f/warehouse/jaxfne/rc_b936ebbc/`), held for 0.5.11 by the
  0.5.10 freeze: (h) `_config.py:199` and `neuronal_tensor.py:565` in_degree refusals omit the
  `sampling="multinomial"` hint that `connectivity.py:192-206` gives: closes when all three name it;
  (i) `jaxfne.billeh2020` and `fields.hagen2016_cells` need an explicit submodule import: import them in the
  package `__init__`s or document it; (k) log bounds `(lo, hi, "log")` lose `"log"` when exported
  (`optim/core.py:227`, `_model_tune.py:117`): a round-trip test; (l) release-SHA delta review (Neon 2026-12-01,
  note): the v0.5.10 cache bullet's known gap (closed 2026-12-01 with (g), fragment `compile_cache_keys.fixed`)
  applied to the LIF HDP closures only (Izhikevich HDP keys keep nested seeds via
  `_homeostasis_params_cache_fingerprint`), and "differ in seed alone ... compile once" does not restate the
  ensemble `sim.seed` case (`_model_simulate.py:595`): closes when the 0.5.11 changelog states both. Plan review
  2026-12-01 (second model family, at fff85cd9; each item checked here before recording): (s) `ids` in a
  `.connections()` selector is coerced with `int()` on both rule compilers (`ids: [100.7]` selects neuron 100; a
  string is read per character; probed in the parity review): refuse a non-integer id on both, red test first
  (P-079); (q) unverified: `simulate_adex_seed_batch` may skip the `_refuse_adex_inputs` checks on `silence`,
  `replace`, `edge_gain` and `ablation` (`_model_simulate.py:2291-2311` against `:3907-3930`): read, then refuse
  or test; (r) unverified: `_call_cache_suffix` keys host-only fields (`record_sources`, `record_fields`,
  `recompilation_guard`, `jit`), which forces compiles that change nothing: measure before any change. Closes when:
  each 0.5.11 sub-item ((a),(c)-(e),(h),(i),(k),(l),(q),(r),(s)) passes its named check (sub-items (b),(f) close
  in 0.5.13). Blocked by: (b) and (f) on Hamm (0.5.13); the rest none. Source reports were session scratch (not
  kept); this row is the record.

- task-m1siegert [A] (fast 11E diagnostic; carried from P-078, resolved 2026-12-01): jaxfne M1 N = 1e3 (3.35 Hz)
  sits 12% below the Siegert self-consistent rate (3.82 Hz) and 7.6% below fixed Brian2; cause unknown (refractory
  handling ruled out, `jaxfne/emitters_lif.py:340-344`). Wiring differs between the tools (read 2026-12-01):
  jaxfne's `fixed_indegree` draws distinct partners without replacement (`jaxfne/connectivity.py:680-694`;
  `brunel2000_api.py:152`), the Brian2 port draws with replacement (`b1_brian2.py:221`, `rng.choice`) and the
  NEST port allows multapses and autapses (`b1_nest.py:174-187`). Hypothesis from the plan review, effect not
  measured: duplicate edges raise the recurrent input variance by about C/N = 10% and with it the rate; a second
  candidate is the 1 s window from V = 0 with no burn-in. Discriminating run: one exported edge list, without and
  then with replacement, 5 build seeds, the same list in jaxfne and Brian2, rate on [200, 1000] ms, plus a w = 0
  drive-only run. Closes when: the external-drive-only jaxfne rate is compared with the numpy discrete-process
  model (3.39 Hz) and a one-neuron refractory-duration parity check against NEST and Brian2 names the cause or
  records it unknown. Blocked by: none.

- task-m1prof [A] (fast 11E diagnostic; amendment 6 assessment, Hamm 2026-11-30): profile M1 LIF's synaptic path
  before any optimization. Observed (CPU, f32, B 1, full): median 5.3 s per 1 s run at N = 1e3 (range 5.0-7.8 s,
  scored receipt `M1_N1000_float32_cpu_B1_full.json`); 22.4 s per 100 ms run at N = 1e4, mean E rate 2.93 Hz,
  compile 49 s (unscored cell, `/mnt/e/benchmarks/jaxfne_b2_0510_diag_28c8f4d1/`), extrapolated to ~224 s per 1 s
  (assumed linear in steps), ~42x for 10x N; dense O(N^2) work per step is inferred, not shown. Falsifier
  (corrected 2026-11-30 after the Opus review: at fixed p, synapse count and spikes x fan-out both scale as N^2,
  so N alone cannot separate them): at fixed N = 1e3, sweep in-degree (x0.5, x2) and rate (eta); per-step time
  that follows edge count and not rate supports the all-edges path, time that follows rate rejects it. Candidate
  repair (both reviews): spike-driven delivery, e.g. the AdEx tiered CSR `_event_delivery`
  (`jaxfne/emitters_adex.py:746-829`), and skipping the `n_net` segment sum when `eta_rp_mV == delta_sra_mV == 0`
  (`jaxfne/emitters_lif.py:3127-3130`). Closes when: a profile receipt (per-op time at N = 1e3 and 1e4) names the
  dominant op. Blocked by: none.

- task-filebudget [A then H] (11B) File-count budget: `budget_files` 2988, tree 2706 files after cuts 1 and 3
  (`scripts/check_tree_size.py`, 2026-12-01), `budget_bytes` 96.4 MB. Goal proposed for 0.5.11: at most
  `budget_files` - 160 (2828), met with 122 to spare. Left: cut 2 after its preconditions (O-0511); a ruling on
  the class 7 candidates of the release plan (the 21 `runs/perf/matrices_055` cells and 5 viewer pages), after a
  name search like the one that corrected class 3 (its survey counts are upper bounds). Closes when: cut 2 is done
  or declined and class 7 is ruled. Blocked by: none for the name search.

- task-pbtransfer [A] (11H cleanup) Move the 24 Crazy Sailor and Plasticity Boat rows below (CS-3 to CS-9,
  EX-9 to EX-31 without EX-29) and the open rows O-1 to O-9 to jomission (ruled 2026-12-01, O-0511). Staged
  2026-12-01 as one additive file, rows byte for byte from dev 28e7f152, on jomission branch
  `_temp_pb_stack_transfer_20261201` at 84ae3144
  (`_temp_plasticity_boat/artifacts/programme/design/plans/plasticity_boat/JAXFNE_STACK_TRANSFER_2026-12-01.md`);
  acceptance asked on the fleet bus (`p-jomission`, message fa5a88af, queued: no agent online). The rows stay here
  until jomission's Plasticity Boat holder or Hamm accepts that branch. Closes when: the branch is merged into
  jomission `_temp_plasticity_boat` (`git ls-remote` shows the file's commit as its ancestor) and the rows are
  deleted here with a pointer. Blocked by: none.

## 0.5.12 (Core Theory Scope, GPU Qualification & Model Fidelity — proposed)

Proposed pre-0.6.0 milestone (subject to Hamm's release-sequence authority): closes Package `11F` (GPU), Package `11D` Stage-2 theory gaps, and remaining `11E` before manuscript freeze.

- task-gpunondet [A] (11F; moved from 0.5.10, Hamm 2026-11-25, plan §10.8: 0.5.10 acceptance is CPU) GPU
  run-to-run nondeterminism: the mechanism is `jax.ops.segment_sum` scatter-add (`jaxfne/emitters.py`
  `_segment_sum`); `XLA_FLAGS=--xla_gpu_deterministic_ops=true` removes it at about 2.8x per simulate. Measured on
  RTX A4000, jax 0.10.2: fresh processes differ in `sources` by up to 1.19e-6 (12 processes, HDP off, 60 steps x
  20 neurons); V_m and spikes bitwise; CPU bitwise. Left: check whether the same cause makes
  `tests/test_paradigm.py::test_m2_chunked_rollout_equals_one_continuous_simulate` (exact V_m equality) fail on GPU
  (2 of 11 runs paired with a second test, 0 of 12 alone). Siblings fail on GPU and pass on CPU at fa62fb73
  (2026-11-25): `tests/test_hdp_dispatch.py::test_record_weight_trace_false_drops_w_trace_but_keeps_dynamics_identical`,
  `::test_simulate_batch_engages_hdp_and_default_is_unaffected`. GPU broad pytest at 29db4b15 (2026-11-25, `-n 4`,
  no preallocation): 116 failed, 8339 passed; all 116 pass on CPU. Reruns (flag x2, default x2, CPU, then
  `JAX_DEFAULT_MATMUL_PRECISION=highest` with and without the flag): 60 pass only with the flag (scatter-add); 17
  pass with highest precision (TF32 matmul), 1 needs both; 36 fail under both, mostly CPU-pinned hashes and
  bit-exact pins (`test_inputs_xsource_t24` pins, canary chains, lane6b digest, q-oracle), plus pinned values off by
  up to abs 2.9e-4 (consolidation emitters), rel 5.6e-3 (izh2003 known answer), the experimental 1D Poisson solver
  not converging at N=81 (residual 1.21e-3 vs 1e-3) and jit vs non-jit numerics (`test_consumption_gate_055`); 2
  are CPU-backend tests. Tables: `/mnt/e/repos/_wt/jaxfne/_temp_gpu_out/gpu_classification.md`, `gpu_h1.md` (vlix,
  not in git). Residual 36 diagnosed 2026-11-25 (`decision_matrix.md`, same folder): causes are CPU-jit codegen
  rounding recorded in the pins (CPU jit != sequential float32 in 7/8 Izhikevich cells; GPU matches), jit constant
  folding of exp/sqrt (correctly rounded) vs GPU device kernels (35.6% of float32 exp off by up to 2 ulp),
  summation order, `jax.random.normal` (4.7% of draws, <=3 ulp), and Poisson float32 conditioning. 1 fixed
  (`_noise_coef` host sqrt, merged 68956a75); O-GPU (1) ruled: `recorded_on("cpu")` on 21 pins (`_temp_pincontract`)
  plus a live CPU-vs-GPU check whose bound derivation (`live_check_bound.md`, same folder) awaits Hamm; O-GPU (2)
  taken 2026-11-28 (ulp-bounded check on GPU); O-GPU (3) P-073 closed 2026-11-29; O-GPU (4) Izh2003 awaits Hamm;
  isolate the eager-vs-jit sites of `test_balanced_preset_acceptance`, composition, hdp_zero_rule, mcc2,
  hdp_delayed. `test_consumption_gate_055` tensor `[jit]` fails only at highest precision (exp fold,
  `emitters.py:1614`). The gates run tests on CPU (`JAX_PLATFORMS=cpu`, the CI backend). Also: the class name
  `TestProbeReportMetadata` (`tests/test_probe_operators_eeg_meg_emm.py:262`) still names `ProbeReport`. Closes
  when: each of the 116 either runs deterministic, states its tolerance with the measured bound, or is marked
  CPU-only. Deterministic GPU ops stay off by default (Hamm 2026-11-25) pending this row. Blocked by: none.

- task-b2gpu [A] (11F; the GPU half of T-87, moved by the CPU-scoped ruling Hamm 2026-11-25): the 132 GPU cells of
  `artifacts/runs/benchmark/b2_0510/grid/plan.json` (`--check-manifest` lists them missing) and the three
  purchase-gate branches the CPU receipts cannot evaluate (peak VRAM near 16 GB; GPU execution dominating; CPU/GPU
  numerical agreement), per `artifacts/runs/benchmark/prereg/PREREG_B1_0510.md`. Trigger: `task-gpunondet` closes.
  Closes when: the GPU receipts are pinned in that manifest (missing 0) and each branch has a stated outcome.
  Blocked by: task-gpunondet.

- task-ephaptic [A] (11D; T-98) Ephaptic operator: rename it a distance-weighted lateral voltage coupling, take it
  out of HDP semantics, fix alpha's units and lag per route. Closes when: a test pins the same alpha meaning on LIF
  and Izhikevich. Blocked by: none.

- T-94 [A] (11D; moved from 0.5.10, Hamm 2026-11-25, plan §10.8) Ephaptic coupling (Hamm 2026-11-17 spec;
  placement ruled: membrane via `drive_bias`): rule `ephaptic_field` and `ephaptic_kernel`
  (`jaxfne/hdp_rules_ephaptic.py`, `tests/test_hdp_rules_ephaptic.py`), outside review ACCEPT 2026-11-17, on dev
  since c25182ea (broad gate 0 failed in a regular clone). Left: the exogenous-field contrast (imposed field through
  the drive schedule vs the rule, same kernel); the poster's hypotheses (shared variability, decoding) as a signed
  prereg. P-057 closed 2026-11-18 (backend mismatch; P-062). Closes when: the contrast test passes (plan R19).
  Blocked by: none.

- task-source-scope [A] (11D; T-99) Source scope: write S's domain as (X, input) and the observation-claim scope of
  LFP, CSD, EEG/MEG from Q; name kernel LFP a separate factorization. Closes when: the scope text is reviewed.
  Blocked by: none.

- task-hinv [A] (11D; T-100) H invariance: separate continuous-time invariance (barrier, `methods.md` Eq. 7) from
  discrete clamping and from stability. Outside the core claim. Closes when: the text states each with its
  evidence. Blocked by: none.

- task-dmap [A] (11D; T-103) Discrete-map semantics: the discrete map defines the system; each claimed rule gets a
  stated consistency order and a dt-refinement test. Closes when: the tests pass for the core rules. Blocked by: none.

- task-n2-plant [A] (11D; T-104) N2 extension table: each extension with its same-backend identity test and a
  planted break that fails it. Closes when: every planted break turns its test red. Blocked by: none.

- task-repl-tfne [A] (11D; T-105) The replication record is scoped as simulator validation until at least two
  replication lanes run through `jaxfne.tfne` and the provenance map with verified receipts (2026-11-21). Closes
  when: two lanes' `jaxfne.tfne` receipts are verified and the plan's scope line is updated, or the plan states
  simulator validation as final. Blocked by: none.

- T-90 [A] (11E) P-056 kernel-LFP deep-layer power. Closes when: a settled column shows deep alpha-beta power or
  the cause is named. 2026-11-15 step 1 done: the pilot's estimator, band, layer map, rates and N are not
  retained (only the diff at tag `archive/kernel-lfp`), so the deficit is unreproduced as measured; the chain
  kernel_lfp -> Welch -> 8-25 Hz power is validated on a known source (`tests/test_kernel_lfp_band_power.py`: tone
  power = analytic, x4 for x2 drive, shuffle 0.7%, zero 1e-14; a wrong-frequency expectation would miss by 14-18%).
  Spec draft: `programme/design/capabilities/p056_diagnostic_spec_v1.md` (estimand, controls, sizing; unsigned).
  Resource smokes done 2026-11-15 (N 1000 reviewed ACCEPT; N 2000 within limits; receipts in spec 5b, 5d): say
  nothing about P-056. iSTDP-off control (spec 5e, 5g): `hdp_rule_params={"eta": 0.0}` keeps I-to-E weights at 0
  and removes the E-rate change under PV or SOM drive that default iSTDP produces (E ratio 0.876 and 0.969, 5
  seeds, far outside spread); resource-smoke network only. Independent review of 5d to 5g: ACCEPT 2026-11-15, six
  minor corrections applied; open: a fixed-weight control at the grown mean separates plasticity from nonzero
  weights (unrun). Blocked on owner inputs: population map, per-class N, weights, drive, deep-power threshold; no
  P-056 intervention until set. Next: rebuild the column pilot from the AdEx route with its metric fixed first
  (bands, L2/3 normalization, layer map), record per-layer rates and N, then discriminate candidates (rates, deep
  kernel amplitude, coherence radius) by single-variable interventions; keep the observed deficit as the baseline
  row. Blocked by: owner inputs (population map, per-class N, weights, drive, deep-power threshold).

### Remaining 11E checks (non-standard IDs)

T-F5-tune [A] (11E; deferred by Hamm's F5 split 2026-11-28, O-F5SPLIT): `Model.tune` candidate batching stays serial (`CANDIDATE_BATCH_STATUS`, a string beginning `serial_only`, at `jaxfne/_model_tune.py:150-157`); no equivalence is implied for 0.5.10. Closes when: a test proves batched `Model.tune` results equal serial ones, including order dependence, reproducibility across seeds and the gradient tests (R39). Blocked by: none.

T-R28 [A] (11E / 11G; Hamm's 2026-10-28 rulings left): dashboard P1 then P2 (moved with F6, Hamm 2026-11-23; ruling text not in the repo, `programme/design/plans/solmind/solmind_0510_plan.md:315`; ties to 0.5.13/11G); the jitter reader on larger sets; C4's arbitrary-angle S3 panel; C6 `geometry="laminar"` with Brian2 and Jaxley baselines. Closes when: each has a commit with its test or receipt. Blocked by: none.

## 0.5.13 (Paper Mechanics, OCMA Refresh & arXiv Submission — proposed)

Proposed pre-0.6.0 milestone (subject to Hamm's release-sequence authority): Package `11C` (C1/C2/C9–C12 to 100/100, F8 & S15 from dashboard, `task-0511plan` per-item rows, `task-reviewfu` (b),(f) claim-ledger v2), OCMA 24-factor refresh + second-model-family sensitivity, and Package `11G` (stages 13–15, arXiv submission on Hamm's go).

- task-receipts [A] (11C; T-106) Receipt durability: copy or hash-anchor each scored lane's receipts in a tracked
  location (Brunel's are on C:). Closes when: each scored G3 record names a tracked receipt path or sha256 that
  resolves. Blocked by: none.

### Package 11G — Manuscript, figures & submission

T-C1 [A] (moved from 0.5.10, Hamm 2026-11-23) Augmentation ensemble study with provenance and the Fig. S7 panel (checklist C1, 4 pts). Closes when: Fig. S7 renders from pinned receipts. Blocked by: S17.

T-R49-FIX [A] (visual half moved from 0.5.10, Hamm 2026-11-25, plan §10.8; text half closed) Repair the caption findings of `artifacts/programme/design/plans/solmind/caption_audit_r49_2026-11-23.md` (text only; generated captions through `scripts/generate_gallery.py`). Then the visual half of R49 (print-size render). Closes when: every listed page:line is fixed or answered in the "R49 caption follow-up (2026-11-24)" of `solmind_0510_plan.md` (section 8), the docs gate and `mkdocs build --strict` pass, and an outside reviewer accepts. 2026-11-24: text half closed (20ef57cf, e1a1cbe5; outside reviews ACCEPT). Rows with no repo source (EPSP, V1/V4/PFC expansions, construct 03 "mm", MVC#1 placement, `tutorials/index.md` cards) are listed for Hamm in `artifacts/programme/design/plans/solmind/solmind_0510_plan.md`, "R49 caption follow-up (2026-11-24)". Left: the visual half (print-size render of the 78 figures). Blocked by: none.

T-MATCH [A] run `python scripts/run_test_gate.py broad` unsandboxed on a matching host (Linux, jax 0.10.2) at the integrating SHA. Closes when: it reads 0 failed and CI is green on that SHA. 0.5.10: R04 met by acceptance exception (Hamm 2026-12-01; release receipt `gates.R04`), the broad gate ran on Python 3.14. The test matrix is Python 3.11 and 3.15 (Hamm 2026-11-28); a broad-gate receipt on Python 3.11 needs a local 3.11 (sudo or uv): Hamm. Blocked by: local Python 3.11 setup.

T-MAC [nonblocking; O-NUM closed 2026-11-22] macOS validation. Run `scripts/internal/onum_measure.py`, the five darwin-skipped tests (forced to run) and `tests/test_adex_route.py` / `tests/test_lif_tensor_route.py` on a Mac, and record per-test maxima with the environment and SHA in `o_num_ruling_packet.md`. Until then macOS stays UNKNOWN in verified coverage. Closes when: that receipt exists. Blocked by: Mac access (SSH to vmac refused).

T-FIG05 [A] re-freeze equivalence-gate fig05 and its C3 receipt under change control (Hamm 2026-11-23, plan §10.3 item 10); print stdout in `_run_gate` failures. The freeze platform is macOS with matplotlib 3.10.9 (`equivalence_gate.py` `byte_identity_pinned`), so a render from Windows or Linux cannot be the freeze. Closes when: `tests/test_equivalence_gate_v20260815.py` passes on darwin (O-FIG05, `assurance/mac_gate_attribution.md`). Blocked by: Mac access (T-MAC; `ssh vmac` timed out 2026-11-23).

### T-AI-DOC — Explain AI-assisted and autonomous data-inspired modeling direction

[A then H] Proposed documentation alignment, not a new scientific feature or release criterion. Writes: `README.md`, existing `docs/reference/project/scope_and_status.md` and canonical modeling/quickstart documentation only. Blocked by: owner ruling if product scope, scientific claims or public acceptance would change.

2026-11-23: governance audit done (`docs/reference/project/for_ai_agents.md` removed; changelog and the RBS/RBD inventory shown to carry no governance; guard `tests/test_agent_context_hygiene.py::test_public_docs_carry_no_agent_governance`). Left: the OCMA reference-audit section and the direction text below. Blocked by: O-AIDOC.

JaxFNE is the biophysical neural simulation/modeling tool for researcher-directed and AI-assisted/autonomous model construction, simulation, falsifiable comparison with neural data, and iterative discovery. Keep the tested chain explicit: model assumptions and units → simulation → observable spikes/population/fields → data comparison, uncertainty and residual structure → constrained mechanistic revision. State that JaxFNE does not independently validate an empirical hypothesis and that Jomission is a downstream scientific project rather than a built-in package workflow. Do not claim a working autonomous research agent. Check: every public capability maps to current API/docs/tests, no duplicate definition or unsupported promise, original source-field identity and JDNA reduction semantics preserved, native docs/link gates and independent reviewer PASS.

## 0.5.14 (Thinning, Slop Removal & New Replication Lanes — proposed)

Proposed pre-0.6.0 milestone (subject to Hamm's release-sequence authority): deduplicate pathways/stored-only params/dead shims (`ocma_jaxfne_0.5.10-0.5.15.md`), PCL Figs. 4–6, P-052 surrogate training prereg, and the queued items below.

- T-32 [A] (moved from 0.5.10, Hamm 2026-11-25, plan §10.8) lanes picked 2026-11-08 (O-87;
  `etudes/papers/{lee2025,mazzoni2015}/NOTES.md`): Lee 2025 Fig 6 and Mazzoni 2015 Fig 5 RWS proxy. Closes when:
  each has a signed P3 prereg. Blocked by: none.

- task-mixfam [A] Expansion after the core (Hamm 2026-11-19, "start narrowed core, we will expand as we go"):
  mixed-family circuits through one factorization; two families in one tensor are refused since c6ee232e (2026-10-13;
  `jaxfne/neuronal_tensor.py:2953-2959`). Starts after the core's stage 2 gaps close. Closes when: a two-family
  circuit runs through `field()`/`probe()` with a test, and the plan's headline is re-reviewed. Blocked by:
  task-ephaptic, task-source-scope, task-hinv, task-dmap, task-n2-plant, task-repl-tfne.

- T-54 [A then H] (moved from 0.5.10, Hamm 2026-11-25, plan §10.8) awesome-jax PR after 0.5.10 and 7 replicated
  papers. Closes when: the PR is open with Hamm's go. Blocked by: none.

### Additional 0.5.14 items (non-standard ID)

T-D3 [A then H] (moved from 0.5.10, Hamm 2026-11-23) Mejias 2016 G6 — re-tiered 2026-11-12 from "1 to 2 hours" to needs-a-signed-prereg. G6 is not a dashboard metric: `SOURCE_P1.md:70` defines it as the paper's full numerics unknown (time constants, weights, noise, delays, dt, seeds), and `PREREG_P3.md:1` is still "draft, UNSIGNED" with `(fill)` estimands at `:10` and `:26`. Missing: digitized figure targets, a verdict scorer, a rate-route driver, a P4-passing manifest, receipts. Closes when: a filled P3 is signed and G6 is scored under it; the inventory is in the lane's records. Blocked by: none.

## 0.5.15 (Integration, Observation-Specific Reduction & Pre-0.6.0 Qualification — proposed)

Proposed pre-0.6.0 milestone (subject to Hamm's release-sequence authority): full Atlas observation-specific reduction matrix, source-field approximation validation, cross-backend performance, fresh-clone reproducibility, and dashboard/OCMA evidence closure ahead of `0.6.0` post-review acceptance (`programme/design/plans/ocma/ocma_jaxfne_0.5.10-0.5.15.md`).

## Staged transfer (11H — jomission / jnwb / komposer)

Moved by Hamm's rulings (`2026-11-25` for `T-11`/`T-RG`; `2026-12-01` `O-0511` for the 24 Crazy Sailor / Plasticity Boat rows, tracked by `task-pbtransfer` in `0.5.11` until destination ownership confirms).

- T-11 [A] (moved to jnwb, Hamm 2026-11-25, plan §10.8) CAMINOS NWB excerpt for jnwb `tests/`. Closes when:
  `git -C D:/repos/jnwb grep -n caminos -- tests/` returns its test. Blocked by: none.

### Non-standard external ID (komposer)

T-RG [A] (moved to komposer, Hamm 2026-11-25, plan §10.8) komposer `run_guard.py stop` cwd fallback. Closes when: that test passes from a foreign cwd. Blocked by: none.

### Crazy Sailor M2 (merged to dev 2026-11-20; contract §12)

Scope and decisions: `programme/design/plans/crazy_sailor/m0_contract.md` §12.9. Ordered by effort.

- CS-3 [A] Generic `controller.init/step` adapter (§12.3.1). Closes when: a test drives the M2 controller through the generic interface and reproduces the rollout trajectory on the fixture.
- CS-4 [A] 60 s closed-loop episode (3000 control intervals) with spikes, motor commands, positions and distance recorded. Closes when: one reproducible run records SHA, config and seed, with 3000 intervals.
- CS-5 [A] Dashboard page "The Crazy Sailor" from the CS-4 run. Closes when: it renders from that run's data with provenance. Publishing needs Hamm's authorization.
- CS-6 [A] GIFs of the CS-4 trajectory. Closes when: the GIFs render from that run. Blocked by: CS-4.
- CS-7 [A] Spike-level feedback validation. Measured by contract §13.1 L2–L3. Closes when: a declared regime shows a reproducible nonzero change in motor counts with distance, or the null is recorded.
- CS-8 [A] Goal-directed navigation. Measured by §13.1 L3 on the held-out set, which waits on EX-12. Closes when: the decoded force points toward `p*` over the declared episode set, against the F0 and F5 controls.
- CS-9 [H] Empirical calibration of `b_i`, `g_i`, `d0`, the E/I weights, and fixed vs learned weights (§12.6). Hamm supplies the values with sources; the agent does not choose them. Closes when: the values are recorded in the contract and the M2 tests are re-frozen.

### Crazy Sailor exploration (contract §13; exploratory, not confirmatory)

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

## Owner queue, standing & triggers

### Owner queue (asked one at a time, in this order)

28. [H] OCMA round 4: re-rule the rater with no reachable second model family on this host. Cause observed
    2026-11-12: Group Policy sets `ExecutionPolicy=AllSigned` so `cursor-agent.ps1` cannot run; the direct
    `node.exe index.js` launch gets past that but Cursor refuses `--sandbox` on Windows; agy produced no output.
    Options: a macOS/Linux host with Cursor; opencode Muse as the second family; defer the round.
29. [H] T-72 NeuroAI 2027: deadline 2026-11-20 23:59 AoE lapsed; the repo holds no submission receipt (last
    record a1d12c5b, 2026-11-02: draft built, three owner decisions queued). Closes when: Hamm confirms lapsed or
    supplies the receipt.
30. [A] T-25 retired names in dated records: history allowlist (asked in jchat, jynx keeper).

### Beside the path (∥, at most 3 lanes)

31. ∥ [A] T-8 standing: each new score updates `dashboard/sources.json`, regenerates, pushes dev.
32. ∥ [A] T-10b jnwb proxy-claim wording gate or a dated drop; T-42 CI plan steps at the first rc; T-49 closed lane
    folders by kind.

### Deferred triggers & open directions

experiment_a b0/b1/b3 receipts (P-066 review minor, z now in mm), trigger: their next regeneration; re-record them then.

P-053 follow-up, trigger: a new hypothesis or coverage requirement. T-83 (2026-11-15, `artifacts/etudes/papers/pcl/port/P053_sparse_fixture_result.md`)
is NOT_REPRODUCED under criteria Amendment 1 only; V1's LAT half is never consumed and V1 adds information beyond V3
in seed 0 through TD, so no general sparse-weight equivalence is shown. Source-only discriminators (event order,
repeated addresses, ties, zero vs epsilon weights) are in `artifacts/assurance/issue_log/p053_p056_source_audit_2026-11-13.md`. AUD-02 reproduced 2026-11-15: a pinned receipt that is corrupted, status-flipped or deleted is flagged; a new
unparseable or status-less receipt is not a record by design (`_is_final_receipt`); no bypass, pinned by
`tests/test_record_integrity.py::test_corrupt_receipt_unpinned_is_not_a_record_but_pinned_is_caught`.

AT-10-R6 RSS growth before any run over 100 s; A8 gh-pages policy; architecture split on a measured bottleneck;
C5-C7 zero/NaN contract; the UNTESTED-exact refusal tail and O-67 skips; S27 population family; agent transport
(MCP); 0.5.4 items 1b and 0; the 2026-09-20 owner calls; Atlas ladder; the mechanism rule proposal; stored-only
fields when a caller needs one; the tracked `w3b_scan_run.log` at the next W3b refreeze.
Directions, open: augmentation runs; `pcl_stdp_h2`; structural HDP; primate primary-connection mode; theory F3-F5
and Lean proofs; Python 3.15 in CI once its wheels exist.

### Long-term quality and OCMA programme (planning; no new release authorization)

The unified scope, evidence gates, thinning protocol and proposed milestones `0.5.12–0.5.15` live in `artifacts/programme/design/plans/ocma/ocma_jaxfne_0.5.10-0.5.15.md` and `artifacts/etudes/meta/plans/release_plan_0.5.9-0.6.0.md` (refreshed `2026-12-01`). `0.5.11` follows `O-0511` (`2026-12-01`); `0.5.12–0.5.15` remain proposed pre-0.6.0 milestones subject to Hamm's release-sequence authority. Dated cross-project scorecard: `artifacts/programme/design/plans/ocma/ocma_jaxfne_goal_match_2026-11-12.md` (JaxFNE 52/100, OCMA 55/100 provisional, not release scores).
