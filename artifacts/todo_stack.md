# todo stack

Ordered by release milestone (`0.5.11` through `0.5.15`, temporally optimal: prerequisites above dependents, smallest ready items first). `→` is the next step, `⇒` a branch on the outcome.
`[A]` agent, `[H]` Hamm. Each item names the command that closes it. A `∥` item runs beside the path in its own
lane (at most 3 lanes, one writer per file set, clones at `/home/hamm/.cache/claude-tmp/_wt/<lane>` or Windows `E:/repos/_wt/jaxfne/<lane>`).
Done items are deleted; history is in git.

Problems: `open_stack.md`; issues: `assurance/issue_log/ISSUE_LOG.md`; rules B1-B8:
`control/harness/evidence_and_workflow_rules.md`; paper goal G-0: `programme/design/plans/arxiv_paper_plan.md`;
long-term roadmap (`0.5.10–0.5.15`): `programme/design/plans/ocma/ocma_jaxfne_0.5.10-0.5.15.md` and
`etudes/meta/plans/release_plan_0.5.9-0.6.0.md`.

## Published 0.5.x Milestones (closed)

- `0.5.11` (`2026-12-03`, `b6af88d5`), `0.5.12` (`2026-12-05`, `9acdebe6`), `0.5.13` (`2026-12-06`, `64531e43` / PyPI `0.5.13`, `main` `688268b6`), `0.5.14` (`2026-12-10`, `b56f38f9` / PyPI `0.5.14`, `main` `c4d6806f`, receipt `artifacts/release/v0_5_14_release_receipt.json`). `v0.5.15` full RC (`659cef59`: `F-01`–`F-07` closure + 2nd-order Strang `exponential_midpoint` + 80-cell propofol multiscale flagship + H-State `hdp_rule_to_subsystem_node` + Wacongne `C_canon_B_ca35_inst` single-config audit + Jason meeting packet; `broad --no-stamp` `9,135 passed, 55 skipped, 0 failed`, `12/12` paper lanes `570 passed`, GPU `46 passed`, wheel/twine/smoke PASS) qualified on `dev` (`artifacts/release/v0_5_15_owner_decision_packet.md`, `artifacts/release/jaxfne-0-5-15-full.md`); Stage B held (`O-V0515`).

## Post-0.5.15 Scientific Development (isolated feature branches)

- task-post0515-field-spectral [A] Implement generalized signed 4-component extracellular power decomposition, $Q \times Q$ population-pair cross-spectral / coherence-dispersion decomposition, and $\hat{\rho}_{\mathrm{endog}}$ vs MSC covariance metrics (`jaxfne/analysis/field_spectral.py`), plus generalized thin-disc / slab-averaged Kirchhoff-conserving planar ephaptic operators (`jaxfne/fields/ephaptic.py`), audited from `HNXJ/jaxfne-research@dev@9e10c8b6` (`artifacts/programme/design/plans/v0515/jaxfne_research_upstream_transfer_audit.md`). Closes when: `tests/test_field_spectral_and_ephaptic.py` passes on CPU & GPU, `PUBLIC_EXPORTS == 209`, and non-writer audit accepts. Blocked by: none.
- task-post0515-active-dendrites [A then H] Design and qualify active dendritic mechanisms ($Ca^{2+}$ plateau spikes and bAPs) preserving `AdEx2Comp` Phase B invariants. Closes when: preregistered analytical/AD/conservation tests pass and Phase C hold is lifted/scoped. Blocked by: Phase C hold.
- task-post0515-experimental-design [A] Extend differentiable source-to-field experimental design (`flagship_closed_loop.py` / inverse sensitivity tools) for general multi-protocol parameter identifiability. Closes when: reusable differentiable Fisher/Jacobian design helper is qualified on CPU & GPU. Blocked by: task-post0515-field-spectral.

### Post-0.5.15 Propofol–Macaque Multiscale Programme (Jason Second Email, Isolated Branch)

- task-post0515-soplata2017-pknmm-provenance [A] Acquire and reconcile canonical equations, parameters, units, and figure targets for Soplata et al. (2017, `10.1371/journal.pcbi.1005879`, `asoplata/propofol-coupling-2017-mechanisms`), Liang et al. (2015, `PMC4697853` PK–NMM), Xiong et al. (2024, `10.1073/pnas.2315160121`), and Eisen et al. (2024, `S0896-6273(24)00446-X`). Closes when: canonical provenance specs and equation diffs are recorded with non-writer math check. Blocked by: none.
- task-post0515-soplata2017-replication [A] Reconstruct Soplata et al. (2017) thalamocortical propofol model in JaxFNE using public `ChannelSpec`/`exponential_midpoint`/kinetic synapses, reproducing alpha, SWO, GABA_A/H-current interventions, and trough-max to peak-max PAC transitions (preserving literal vs modified lineages). Closes when: deterministic replication tests and atlas figures pass on GPU/CPU with non-writer review `ACCEPT`. Blocked by: task-post0515-soplata2017-pknmm-provenance.
- task-post0515-liang2015-pknmm-replication [A] Reconstruct Liang et al. (2015, `PMC4697853`) Schnider PK + Steyn-Ross NMM in JaxFNE, reproducing propofol spectral shifts, PE/SFS dynamics, and induction/recovery trajectories. Closes when: replication tests and notebook pass on GPU/CPU with non-writer review `ACCEPT`. Blocked by: task-post0515-soplata2017-pknmm-provenance.
- task-post0515-macaque-empirical-curation [A] Curate public/digitized macaque empirical targets from Xiong et al. (2024) and Eisen et al. (2024) with explicit provenance, digitization uncertainty, and data-request list for André/Jason (no unpublished data assumed). Closes when: curated target dataset and uncertainty bounds pass validation. Blocked by: task-post0515-soplata2017-pknmm-provenance.
- task-post0515-bidirectional-macaque-study [A then H] Compose qualified Soplata TC + Liang/Steyn-Ross NMM bidirectionally via H-State, calibrate against curated macaque targets with identifiability/uncertainty/held-out prediction, compare TC-only, NMM-only, PK–NMM, unidirectional, and bidirectional models across continuous IV propofol induction/recovery, and update manuscript + dedicated two-email Jason report. Closes when: full comparison receipts, notebooks, and non-writer scientific audit return `ACCEPT` (clinical/monkey-to-human translation explicitly disclaimed). Blocked by: task-post0515-soplata2017-replication, task-post0515-liang2015-pknmm-replication, task-post0515-macaque-empirical-curation.

### Post-0.5.15 Pure-JAX Performance Optimizations (non-blocking for v0.5.15)

Pure JAX is retained for `v0.5.15` (custom C++/CUDA / `jax.ffi` rejected after failing the `>= 3x` single-sim threshold across both independent `1000 ms` RTX A4000 runs: `artifacts/runs/benchmark/cuda_vs_jax_1000ms/CONSOLIDATED_REPORT.md`).

- task-post0515-jax-scan-unroll [A] Evaluate `jax.lax.scan` unroll factors (`1, 10, 20`) and nested vs flat binning across `jaxfne/emitters.py` and `jaxfne/emitters_adex2comp.py`, measuring steady-state latency, XLA compile latency, and peak VRAM/RSS (`1000 ms` benchmark showed `2–3x` GPU speedup at `N <= 500` and `~2.1x` nested-binning advantage at `N = 1,000`). Closes when: bitwise/declared numerical equivalence (CPU & GPU, `float32` & `float64`) and `G-5` JIT-cache backward compatibility (`tests/test_jit_cache_call_values.py`) pass before changing any default. Blocked by: none.
- task-post0515-jax-workload-defaults [A] Qualify workload-dependent execution guidance and defaults (small-`N` CPU vs GPU crossover at `N <= 100`, `B = 1` vs `simulate_batch` / `Model.tune(batch_candidates=True)` at `B = 16, 64` once uncontended GPU memory is free, and `record_v`/`record_sources` HBM trade-off). Closes when: targeted batched receipts (`B = 16, 64`) and backward-compatibility / numerical-equivalence tests pass before changing any default. Blocked by: none.
- **Pre-0.5.14 Consolidation & ArXiv Preprint Campaign (`2026-12-10`, `dev`):** Phase 1 archival/thinning (`4383937a`), Phase 2 ODE/PDE/JAX optimizations (`877246a7` + `e69978b4`), Phase 3 13/13 `100/100 CONFIRMED_STABLE` foundational suite (`66f23db1` + `e69978b4`), and Phase 4–5 flagship arXiv preprint + 32 figures (`paper/source_to_field/`, `a3c36d26` + `e69978b4`) complete on `dev` (no actionable agent todos remaining in campaign scope; owner publication/release decisions in `open_stack.md`).

- task-t90-p056 [A] (P0; legacy `T-90`, `0.5.13` `A03` — **`BOUNDED — DEEP_POWER_PRESENT_NO_RHYTHMIC_PEAK`**, `p056_s08_column_receipt.json`, `v0513/p056_s08_column_study.md`) P-056 kernel-LFP deep-layer power. 2026-12-05 (`jaxfne 0.5.13`): added Pronneke et al. (2015) `VIP` defaults to `ADEX_CELL_TYPE_DEFAULTS`, executed 5-seed `N=4,000` `12 s` 4-class + explicit `L1` Billeh/Hagen column with cellular/anatomical/iSTDP-off/fixed-grown/shuffle controls: apical `R_L5 = 5.399 ± 0.521`, `R_L6 = 3.231 ± 0.214` (cellular `VIP->SOM` `R_L6` `n=5`, `p_holm = 0.0418`), while `8–25 Hz` prominence (`1.676/1.582`) stays below the 99th-percentile shuffle null (`L5 2.322–2.522` / `L6 2.970–3.336`). Closes when: mechanistic follow-up preregistration for deep rhythmic generation is authorized and scored. Blocked by: none.

### Remaining 11E checks

- task-tr28 [H] (11E / 11G; legacy `T-R28`, Hamm's 2026-10-28 rulings left): local non-dashboard items (jitter reader on larger sets, C4 arbitrary-angle S3, C6 `geometry="laminar"` Brian2/Jaxley baselines) closed in `B-2026-12-03-9` (`963d84fd`); remaining: dashboard P1 then P2 (moved with F6, Hamm 2026-11-23; ruling text not in the repo, `programme/design/plans/solmind/solmind_0510_plan.md:168,267,336`; ties to `0.5.13/11G`). Blocked by: Hamm (P1/P2 text).

- task-filebudget [H] (Cut 2 deferred from `0.5.11` to `0.5.13` and held under `2026-12-06` directive unless mandatory gate requires) Remaining Cut 2 (`AT-10-N20` 24 HTML / `13.8 MB`) waits on its O-0511 preconditions (`lfp.html` time-axis audit, reversing O-66). Closes when: cut 2 is done or declined. Blocked by: Hamm (cut 2 preconditions).

- task-c1-claims [A then H] (11C; checklist C1, Stage 1) Alignment: reconcile every manuscript claim and status tier
  in the claim ledger so `0` orphan/stale claims exist. Closes when: `scripts/check_manuscript_claims.py --strict` and
  `scripts/check_claim_ledger_055.py` report `0` orphan or unsupported SUPPORTED rows at a pinned SHA (`task-reviewfu (f)` `--emit-v2-view` closed `2026-12-07`). Blocked by: none (schema/re-status calls on Hamm).

- task-c2-refreeze [A] (11C; checklist C2, Stage 12) Refreeze manuscript figures at the paper tag so every figure
  regenerates from a clean checkout via one command. Closes when: frozen figure manifest regenerates cleanly via
  `scripts/build_manuscript.py` / per-figure build scripts and `scripts/check_record_integrity.py --check` passes
  with `0` violations. Blocked by: none.

- task-c9-repro [A] (11C; checklist C9, Stage 3) Reproducibility package: verify lock file, Zenodo DOI, licence, and
  data/code availability statement alongside fresh-clone regeneration. Closes when: all reproducibility artifacts
  exist and clean-clone figure build passes. Blocked by: task-c2-refreeze.

- task-c10-manuscript [A] (11C; checklist C10, Stage 13) Manuscript currency, Crossref DOIs in
  `docs/reference/references.md`, and print-size visual-style figure audit. Closes when: `scripts/build_manuscript.py`,
  `scripts/jdna_visual_review.py`, and DOI/docs gates pass (`0` violations). Blocked by: task-c1-claims, task-c2-refreeze.

- task-c11-review [A then H] (11C; checklist C11, Stage 14) Independent science review: second reviewer then external
  reader on frozen manuscript/figures. Closes when: all findings fixed or recorded with non-writer `VERDICT: ACCEPT`.
  Blocked by: task-c10-manuscript.

- task-c12-arxiv [A then H] (11C; checklist C12, Stage 15) arXiv mechanics: build on arXiv TeX Live, verify category,
  endorsement, and ancillary files. Closes when: `scripts/build_manuscript.py` preview builds cleanly for arXiv
  with `C1-C12 = 100` and Hamm authorizes submission. Blocked by: task-c9-repro, task-c11-review.

- task-f8-alignment [A] (11C; main figure F8 / checklist C8, Stage 10) Build Figure F8 (claim coverage by status
  tier and fit-to-data summary across the replication set) directly from the claim ledger and
  `dashboard/data/replications.json`. Closes when: `scripts/build_dashboard_data.py --check` and
  `scripts/build_dashboard_figures.py --check` pass and F8 matches dashboard data. Blocked by: task-c1-claims.

- task-s15-negatives [A] (11C; supp figure S15 / checklist C8, Stage 10) Build Supplementary Figure S15 (negative
  and unresolved registered results: traveling waves, `NO_ADAPTATION`, closed loop) aligned with F8 and dashboard
  data. Closes when: S15 regenerates cleanly from pinned records and `scripts/check_replications.py --check` passes.
  Blocked by: task-f8-alignment.

### Package 11G — Manuscript, figures & submission

- task-c1-s7 [A] (legacy `T-C1`; moved from 0.5.10, Hamm 2026-11-23) Augmentation ensemble study with provenance and the Fig. S7 panel (checklist C1, 4 pts). Closes when: Fig. S7 renders from pinned receipts. Blocked by: S17.

- task-r49-visual [A] (legacy `T-R49-FIX`; visual half moved from 0.5.10, Hamm 2026-11-25, plan §10.8; text half closed) Repair the caption findings of `artifacts/programme/design/plans/solmind/caption_audit_r49_2026-11-23.md` (text only; generated captions through `scripts/generate_gallery.py`). Then the visual half of R49 (print-size render). Closes when: every listed page:line is fixed or answered in the "R49 caption follow-up (2026-11-24)" of `solmind_0510_plan.md` (section 8), the docs gate and `mkdocs build --strict` pass, and an outside reviewer accepts. 2026-11-24: text half closed (20ef57cf, e1a1cbe5; outside reviews ACCEPT). Rows with no repo source (EPSP, V1/V4/PFC expansions, construct 03 "mm", MVC#1 placement, `tutorials/index.md` cards) are listed for Hamm in `artifacts/programme/design/plans/solmind/solmind_0510_plan.md`, "R49 caption follow-up (2026-11-24)". Left: the visual half (print-size render of the 78 figures). Blocked by: none.

- task-match-py311 [A] (legacy `T-MATCH`) run `python scripts/run_test_gate.py broad` unsandboxed on a matching host (Linux, jax 0.10.2) at the integrating SHA. Closes when: it reads 0 failed and CI is green on that SHA. 0.5.10: R04 met by acceptance exception (Hamm 2026-12-01; release receipt `gates.R04`), the broad gate ran on Python 3.14. 0.5.11: O-R04 scoped local exception accepted (Hamm 2026-12-03 D5; local vlix Python 3.14 broad gate + mandatory hosted `release_ci.yml` 3.11/3.15 + local `rc` gate). The test matrix is Python 3.11 and 3.15 (Hamm 2026-11-28); a broad-gate receipt on Python 3.11 needs a local 3.11 (sudo or uv): Hamm. Blocked by: local Python 3.11 setup.

- task-mac-validation [nonblocking; legacy `T-MAC`; O-NUM closed 2026-11-22] macOS validation. Run `scripts/internal/onum_measure.py`, the five darwin-skipped tests (forced to run) and `tests/test_adex_route.py` / `tests/test_lif_tensor_route.py` on a Mac, and record per-test maxima with the environment and SHA in `o_num_ruling_packet.md`. Until then macOS stays UNKNOWN in verified coverage. Closes when: that receipt exists. Blocked by: Mac access (SSH to vmac refused).

- task-fig05-macos [A] (legacy `T-FIG05`) re-freeze equivalence-gate fig05 and its C3 receipt under change control (Hamm 2026-11-23, plan §10.3 item 10); print stdout in `_run_gate` failures. The freeze platform is macOS with matplotlib 3.10.9 (`equivalence_gate.py` `byte_identity_pinned`), so a render from Windows or Linux cannot be the freeze. Closes when: `tests/test_equivalence_gate_v20260815.py` passes on darwin (O-FIG05, `assurance/mac_gate_attribution.md`). Blocked by: Mac access (`task-mac-validation`; `ssh vmac` timed out 2026-11-23).

- task-ai-doc [A then H] (legacy `T-AI-DOC`) Explain AI-assisted and autonomous data-inspired modeling direction: proposed documentation alignment, not a new scientific feature or release criterion. Writes: `README.md`, existing `docs/reference/project/scope_and_status.md` and canonical modeling/quickstart documentation only. Blocked by: owner ruling if product scope, scientific claims or public acceptance would change. 2026-11-23: governance audit done (`docs/reference/project/for_ai_agents.md` removed; changelog and the RBS/RBD inventory shown to carry no governance; guard `tests/test_agent_context_hygiene.py::test_public_docs_carry_no_agent_governance`). Left: the OCMA reference-audit section and the direction text (JaxFNE is the biophysical neural simulation/modeling tool for researcher-directed and AI-assisted/autonomous model construction, simulation, falsifiable comparison with neural data, and iterative discovery; keep tested chain explicit; Jomission is downstream; do not claim a working autonomous research agent). Blocked by: O-AIDOC.

## 0.5.14 (Thinning, Slop Removal & New Replication Lanes — proposed)

Proposed pre-0.6.0 milestone (subject to Hamm's release-sequence authority): deduplicate pathways/stored-only params/dead shims (`ocma_jaxfne_0.5.10-0.5.15.md`), PCL Figs. 4–6, and the queued items below (`P-052` closed in `0.5.12`).

- task-lee-mazzoni-p3 [A then H] (legacy `T-32`; moved from 0.5.10, Hamm 2026-11-25, plan §10.8) lanes picked 2026-11-08 (O-87; `etudes/papers/{lee2025,mazzoni2015}/NOTES.md`): Lee 2025 Fig 6 and Mazzoni 2015 Fig 5 RWS proxy. `2026-12-07` (`8539adc0`): both promoted to `P2` in `dashboard/sources.json` with `SOURCE_P1.md`, `PORT_SPEC.md`, draft `PREREG_P3.md`, `CALIBRATION.md` B8/Stage-0 pilots, and unit tests (`4/4` each); exploratory mechanistic closure accepted by Hamm `2026-12-07` (Lee matched-edge motifs; Mazzoni 3-mode 97.5–98% transfer). Closes when: each has a signed P3 prereg. Blocked by: owner P3 signature.

- task-mixfam [A] Expansion after the core (Hamm 2026-11-19, "start narrowed core, we will expand as we go"):
  mixed-family circuits through one factorization; two families in one tensor are refused since c6ee232e (2026-10-13;
  `jaxfne/neuronal_tensor.py:2953-2959`). Starts after the core's stage 2 gaps close. Closes when: a two-family
  circuit runs through `field()`/`probe()` with a test, and the plan's headline is re-reviewed. Blocked by: none (task-ephaptic closed in v0.5.12 at 9acdebe6 / v0_5_12_release_receipt.json; deferred under 2026-12-06 release-cycle stop pending evidenced downstream need).

- task-awesome-jax [A then H] (legacy `T-54`; moved from 0.5.10, Hamm 2026-11-25, plan §10.8) awesome-jax PR after 0.5.10 and 7 replicated papers. Closes when: the PR is open with Hamm's go. Blocked by: none.

- task-mejias2016-g6 [A then H] (legacy `T-D3`; moved from 0.5.10, Hamm 2026-11-23) Mejias 2016 G6 — re-tiered 2026-11-12 from "1 to 2 hours" to needs-a-signed-prereg. G6 is not a dashboard metric: `SOURCE_P1.md:70` defines it as the paper's full numerics unknown (time constants, weights, noise, delays, dt, seeds), and `PREREG_P3.md:1` is still "draft, UNSIGNED" with `(fill)` estimands at `:10` and `:26`. `2026-12-07` (`8539adc0`): multi-layer two-area `emitter="rate"` driver (`run_rate_pilot`) and B8 pilot added to `mejias2016_api.py` (`11/11` tests); exploratory mechanistic closure accepted by Hamm `2026-12-07` (poles and directional expression distinguishable; strongly damped). Missing: digitized figure targets, a verdict scorer, a signed P3, receipts. Closes when: a filled P3 is signed and G6 is scored under it; the inventory is in the lane's records. Blocked by: owner P3 signature.

## 0.5.15 (Integration, Observation-Specific Reduction & Pre-0.6.0 Qualification — proposed)

Proposed pre-0.6.0 milestone (subject to Hamm's release-sequence authority): full Atlas observation-specific reduction matrix, source-field approximation validation, cross-backend performance, fresh-clone reproducibility, and dashboard/OCMA evidence closure ahead of `0.6.0` post-review acceptance (`programme/design/plans/ocma/ocma_jaxfne_0.5.10-0.5.15.md`).

## Staged transfer (11H — jomission / jnwb / komposer)

Moved by Hamm's rulings (`2026-11-25` for `T-11`/`T-RG`; `2026-12-01` `O-0511` for the 24 Crazy Sailor / Plasticity Boat rows, tracked by `task-pbtransfer` in `0.5.11` until destination ownership confirms).

- task-jnwb-caminos [A] (legacy `T-11`; moved to jnwb, Hamm 2026-11-25, plan §10.8) CAMINOS NWB excerpt for jnwb `tests/`. Closes when: `git -C /mnt/e/repos/jnwb grep -n caminos -- tests/` returns its test (note: `jnwb/jnwb/jaxfne.py` shipped in `0.2.19`). Blocked by: none.

- task-komposer-cwd [A] (legacy `T-RG`; moved to komposer, Hamm 2026-11-25, plan §10.8) komposer `run_guard.py stop` cwd fallback. Closes when: that test passes from a foreign cwd. Blocked by: none.

### Crazy Sailor / Plasticity Boat (`task-aaai27-kit` / `EX-29` retained in Owner queue below)

## Owner queue, standing & triggers

### Owner queue (asked one at a time, in this order)

28. [H] OCMA round 4: historical `vwin-pc` Cursor `--sandbox` / `agy` block (`2026-11-12`); on Linux `vlix`, `agy --model gemini-4-neon-high` and `opencode` are available as second model family. Options: a macOS/Linux host with Cursor; opencode Muse / `agy` on `vlix` as second family; defer the round.
29. [H] task-neuroai-2027 (legacy `T-72`): deadline 2026-11-20 23:59 AoE lapsed; the repo holds no submission receipt (last record a1d12c5b, 2026-11-02: draft built, three owner decisions queued). Closes when: Hamm confirms lapsed or supplies the receipt.
30. [A] task-retired-names (legacy `T-25`) retired names in dated records: history allowlist (asked in jchat, jynx keeper).
31. [H] task-aaai27-kit (legacy `EX-29`) Permission to download the AAAI-27 Author Kit (https://aaai.org/authorkit27/; the file size and name are not yet known). Needed for the reproducibility checklist text and the style file for the build gate. Closes when: Hamm's yes or no is recorded here.

### Beside the path (∥, at most 3 lanes)

32. ∥ [A] task-dashboard-sync (legacy `T-8`) standing: each new score updates `dashboard/sources.json`, regenerates, pushes dev.
33. ∥ [A] task-misc-parallel (legacy `T-10b`, `T-42`, `T-49`) jnwb proxy-claim wording gate or a dated drop; CI plan steps at the first rc; closed lane folders by kind.

### Deferred triggers & open directions

experiment_a b0/b1/b3 receipts (P-066 review minor, z now in mm), trigger: their next regeneration; re-record them then.

P-053 follow-up, trigger: a new hypothesis or coverage requirement. task-p053-fixture (legacy `T-83`; 2026-11-15, `artifacts/etudes/papers/pcl/port/P053_sparse_fixture_result.md`)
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
and Lean proofs.

### Long-term quality and OCMA programme (planning; no new release authorization)

The unified scope, evidence gates, thinning protocol and proposed milestones `0.5.14–0.5.15` live in `artifacts/programme/design/plans/ocma/ocma_jaxfne_0.5.10-0.5.15.md` and `artifacts/etudes/meta/plans/release_plan_0.5.9-0.6.0.md` (refreshed `2026-12-01`). `0.5.11–0.5.13` are published; `0.5.14–0.5.15` remain proposed pre-0.6.0 milestones subject to Hamm's release-sequence authority. Dated cross-project scorecard: `artifacts/programme/design/plans/ocma/ocma_jaxfne_goal_match_2026-11-12.md` (JaxFNE 52/100, OCMA 55/100 provisional, not release scores).
