# todo stack

Ordered by release milestone (temporally optimal: prerequisites above dependents, smallest ready items first). `→` is the next step, `⇒` a branch on the outcome.
`[A]` agent, `[H]` Hamm. Each item names the command that closes it. A `∥` item runs beside the path in its own
lane (at most 3 lanes, one writer per file set, clones at `/home/hamm/.cache/claude-tmp/_wt/<lane>`).
Done items are deleted; history is in git.

Problems: `open_stack.md`; issues: `assurance/issue_log/ISSUE_LOG.md`; rules B1-B8:
`control/harness/evidence_and_workflow_rules.md`; paper goal G-0: `programme/design/plans/arxiv_paper_plan.md`;
release roadmap `0.5.18–0.5.25` (proposed 2026-12-20, awaiting Hamm's rulings; `0.5.18` is published): `programme/design/plans/roadmap_0.5.18-0.5.25.md`;
earlier long-term roadmap (`0.5.10–0.5.15`): `programme/design/plans/ocma/ocma_jaxfne_0.5.10-0.5.15.md` and
archived `/mnt/f/warehouse/jaxfne/archive_pre_v0514_2026-12-10/artifacts/etudes/meta/plans/release_plan_0.5.9-0.6.0.md`.

## Published 0.5.x Milestones (closed)

- `0.5.11` (`2026-12-03`, `b6af88d5`), `0.5.12` (`2026-12-05`, `9acdebe6`), `0.5.13` (`2026-12-06`, `64531e43` / PyPI `0.5.13`, `main` `688268b6`), `0.5.14` (`2026-12-10`, `b56f38f9` / PyPI `0.5.14`, `main` `c4d6806f`, receipt `artifacts/release/v0_5_14_release_receipt.json`), `0.5.15` (`2026-12-15T00:20:39Z`, `d503c010` / tag `v0.5.15` `b91e7e21` / `main` `339c6dc9` / PR `#143` / PyPI `0.5.15` via `publish.yml` `#49428071635`, receipt `artifacts/release/v0_5_15_release_receipt.json`), `0.5.16` (`2026-12-15`, `84757c9f` / tag `v0.5.16` `c5495dc6` / `main` `cde0397e` / PR `#144` / PyPI `0.5.16` via `publish.yml` `#49617911080`, receipt `artifacts/release/v0_5_16_release_receipt.json`), `0.5.17` (`2026-12-16`, `13d516db` / tag `v0.5.17` `3acca94c` / `main` `155e02a4` / PR `#145` / PyPI `0.5.17` via `publish.yml` `#49944454163`, receipt `artifacts/release/v0_5_17_release_receipt.json`), `0.5.18` (`2026-12-22`, `d03407ab` / tag `v0.5.18` `cf206c26` / `main` `80f62be8` / PR `#146` / PyPI `0.5.18` via `publish.yml` `#51217378575`, receipt `artifacts/release/v0_5_18_release_receipt.json`).

## Adaptive Replication & Consolidation Roadmap (`0.5.16+`, Hamm 2026-12-14)

- `v0.5.17` [CLOSED] Published to PyPI (`13d516db` / `main` `155e02a4` / tag `v0.5.17` `3acca94c`, receipt `artifacts/release/v0_5_17_release_receipt.json`); returned to `maintenance_only` (no automatic `v0.5.18` campaign).
- `v0.5.18` [CLOSED] Published 2026-12-22 (`d03407ab` / `main` `80f62be8` / tag `v0.5.18` `cf206c26`, receipt `artifacts/release/v0_5_18_release_receipt.json`).
- `v0.5.19` [A] Close/promote core circuit benchmarks to `P6`: `brunel2000` (P6 at `dt=0.5 ms` `8/9` partial; `dt=0.1 ms` / full-scale `vogels2011` `R-E` `4.13 Hz` vs `3 Hz` & `jansenrit1995` `Configuration` registration remain).

### `v0.5.18` Hunted Backlog (from `0.5.17` maintenance & `jaxfne-research` consumer usage, 2026-12-17)

- task-0518-optax [A] (`O-0518-OPTAX`) `optax_adamw` & raw `optax.GradientTransformation` dispatch landed (`185181ad`); a skipped gradient loop names a missing optax as the reason (`e371ed49`); remaining: replace `v0.0.8` no-loop handle stubs (`_model_tune.py:483`, `handles.py:526`) with JIT `lax.scan` loops and slim `core.py`. Closes when: `pytest tests/test_optim_tune.py` + CPU/GPU parity tests pass.
- task-0518-agsdr [A] (`O-0518-AGSDR`) `agsdr_optax_transform` & `AGSDRStatsState` landed (`185181ad`), with the `alpha_t == 1` identity and the mixing formula tested (`c7af0420`); remaining: optional `aux_updates` wiring in `Model.tune()`. Needs a definition of what `aux_updates` holds. Closes when: that is written down and the wiring test passes.
- task-0518-doc0510 [H] (`O-0518-DOC0510`, `G-7`) `G-6` (`<= 2,828`) met at `2,774` files (2026-12-18: `40` pre-`0.5.10` docs, `7` dead scripts, `297` unpinned `b2_0510` receipts relocated to `jaxfne-research@5ecd4ce8`/`1929a925`/`853dd254`); remaining pinned Wave 2 (`32` `artifacts/legacy/` incl. `2+1` legacy skills, `28` `artifacts/archive/`, `73` `artifacts/e2/preregistration/`) awaits owner record-relocation policy in `scripts/record_hashes.json` (`72` `artifacts/protocol_*` frozen-cited `KEEP_PINNED`). Closes when: owner rules on pinned relocation policy and `check_record_integrity.py --check` PASS.
- task-0518-perf [A] (`O-0518-PERF`) Close `task-post0515-jax-scan-unroll` and `task-post0515-jax-workload-defaults`, exposed by `jaxfne-research` multi-area LIF runs and `1000 ms` GPU benchmarks. The global `compilation_registry` key (`O1-04`) is done (`02496d1e`). Closes when: numerical-equivalence tests on CPU and GPU and `tests/test_jit_cache_call_values.py` pass.
- task-0518-field [A] (`O-0518-FIELD`) Remaining LANSA/SCZ delta beyond `field_spectral`/`ephaptic`: calibrated finite-coherence ephaptic coupling and biological-density population-conservation helpers. `M_L(b)`, cross over self power in layer `L` and band `b` (HN 2026-12-22), is done (`a600fc3e`, `cross_to_self_power_ratio`). Still to be defined: whether coherence acts on the field or on its variance, the calibration target, and which quantity a density change conserves (coherent power goes as N^2, incoherent as N). Reciprocity holds for the disc-averaged potential, not the on-axis one with unequal radii. Closes when: those are written down, then conservation and reciprocity tests pass.
- task-0518-reps [A then H] (`O-0518-REPS`) Close/bound `v0.5.18` adaptive replication gaps (`brunel2000` `dt=0.1 ms` `BRU-E2`, `jansenrit1995` `Configuration` registration, `vogels2011` `4.13 Hz` full-scale check); the `jnwb` extra floor is ruled (HN 2026-12-20: `jnwb >= latest`, `>=0.3.4`, the latest on PyPI). Closes when: `check_replications.py --check` & targeted replication tests pass. 2026-12-20: (1) `brunel2000` `BRU-E2` @ `dt=0.1 ms` DONE (`p6/score_p6_dt0p1.json`, `9/9`, `BRU-E2` `183.0 Hz`, reviewer ACCEPT; `dt=0.5 ms` receipt preserved); (2) `jansenrit1995` `Configuration` registration DONE (`jansen_rit` family, design approved by Hamm 2026-12-20; `p6/score_p6_route.json`, reviewer REVISE then fixed); remaining: (3) `vogels2011` `4.13 Hz` bound, unclaimed.
- task-0520-jdna-learning-at-scale [A] (HN 2026-12-22) A genome of a few numbers whose circuit learns as well at 1e6 cells as at 1e3. The kernel runs 1.07e9 synapses (`etudes/jdna/fractal/SPEC.md`), but the learning genomes of the first JDNA contest (`HNXJ/jaxfne-research`, `docs/subprojects/jdna-contest/`) lose reliable recall from 82,944 cells on: every level adds excitation inside a group, and whole groups then fire in waves. First thing to test: long-range excitation of the inhibitory cells at the ratio `r*` of `regime/README.md`, or a plastic input that converges with depth. Closes when: one genome passes the contest benchmark at depths 4 to 14 with three seeds each, criteria written before the runs, and a non-writer review accepts it. Not worded as a model of a brain.
- task-0520-homeostatic-sign [A then H] `simulate_edge_recurrent_izhikevich_homeostatic` with `eta != 0` clips weights to `[-10, 10]` and carries them through zero: 2,520 of 2,655 positive weights end negative (`default_cortical_column_config(n=60, seed=2)`, `eta=0.5`, `r_star=0.2`, 2,000 steps of 0.5 ms). Prepare the fix that keeps signs, with the numbers it changes, for HN; it changes runs with `eta != 0` under the default weight bounds (`eta` is 0 by default)
- task-0519-jax012 [A then H] Before the cap `jax<0.12` can rise: with jax 0.12.1 ten numeric tests fail on Linux and macOS alike. Four compare two routes in one run and need the size of the difference: final `w` of the AdEx seed batch against the serial run (`test_adex_route`, `test_simulate_seed_determinism`), the HH batch (99th percentile 0.0080 mV, limit 0.005), continuation against the ordinary route (`test_mcc`). Six compare with values recorded on one machine; they and the position digest of `test_neuronal_tensor_lane6b` also change on jax 0.10.2 without fused multiply-add (`XLA_FLAGS=--xla_cpu_max_isa=AVX`), so they hold on the recording CPU target only. The four are measured, with planted defects and proposed bounds: `artifacts/assurance/o_num_ruling_packet.md`, last section. AdEx `V_m` exceeds its 1e-4 mV contract on 11 of 192 seeds with jax 0.11.2, inside the supported range (2.3e-4 mV, on the upstroke, no spike moves). Closes when: HN has ruled on the proposed bounds, on that contract and on the stored-value tests. Related: `task-mac-validation`.
- task-0519-replication-gaps [A then H] (`_temp_replication_gaps`, `_temp_vogels_fixed_point`) `potjans2014` rates against network scale, the `vogels2011` rate above `rho0` (covariance term of the rule), and the list of small changes ranked by effect. Closes when: each lane has a non-writer ACCEPT and HN has ruled on the draft rescore.
- `v0.5.19` [A] Repair & re-adjudicate `P3` failing/incomplete cortical networks: `potjans2014`, `destexhe2009`, `gsdr2026`.
- `v0.5.20+` [A] Remaining incomplete replications (`caminos-cellrep`, `izhikevich2003` `LEDGER.md`, `hh-at01`, `pcl-fig2`) and prioritized OCMA `study-list` studies + W6 prospective agent utility benchmark (`Code` vs `Code+Docs` vs `Code+Docs+Skills`).

## Post-0.5.15 Scientific Development (isolated feature branches)

- task-post0515-active-dendrites [A then H] Design and qualify active dendritic mechanisms ($Ca^{2+}$ plateau spikes and bAPs) preserving `AdEx2Comp` Phase B invariants. Closes when: preregistered analytical/AD/conservation tests pass and Phase C hold is lifted/scoped. Blocked by: Phase C hold.

### Post-0.5.15 Pure-JAX Performance Optimizations (non-blocking for v0.5.15)

Pure JAX is retained for `v0.5.15` (custom C++/CUDA / `jax.ffi` rejected after failing the `>= 3x` single-sim threshold across both independent `1000 ms` RTX A4000 runs: `artifacts/runs/benchmark/cuda_vs_jax_1000ms/CONSOLIDATED_REPORT.md`).

- task-post0515-jax-scan-unroll [A] Evaluate `jax.lax.scan` unroll factors (`1, 10, 20`) and nested vs flat binning across `jaxfne/emitters.py` and `jaxfne/emitters_adex2comp.py`, measuring steady-state latency, XLA compile latency, and peak VRAM/RSS (`1000 ms` benchmark showed `2–3x` GPU speedup at `N <= 500` and `~2.1x` nested-binning advantage at `N = 1,000`). Closes when: bitwise/declared numerical equivalence (CPU & GPU, `float32` & `float64`) and `G-5` JIT-cache backward compatibility (`tests/test_jit_cache_call_values.py`) pass before changing any default. Blocked by: none.
- task-post0515-jax-workload-defaults [A] Qualify workload-dependent execution guidance and defaults (small-`N` CPU vs GPU crossover at `N <= 100`, `B = 1` vs `simulate_batch` / `Model.tune(batch_candidates=True)` at `B = 16, 64` once uncontended GPU memory is free, and `record_v`/`record_sources` HBM trade-off). Closes when: targeted batched receipts (`B = 16, 64`) and backward-compatibility / numerical-equivalence tests pass before changing any default. Blocked by: none.

- task-t90-p056 [A] (P0; legacy `T-90`, `0.5.13` `A03` — **`BOUNDED — DEEP_POWER_PRESENT_NO_RHYTHMIC_PEAK`**, `p056_s08_column_receipt.json`, archived `/mnt/f/warehouse/jaxfne/archive_pre_v0514_2026-12-10/artifacts/programme/design/plans/v0513/p056_s08_column_study.md`) P-056 kernel-LFP deep-layer power. 2026-12-05 (`jaxfne 0.5.13`): added Pronneke et al. (2015) `VIP` defaults to `ADEX_CELL_TYPE_DEFAULTS`, executed 5-seed `N=4,000` `12 s` 4-class + explicit `L1` Billeh/Hagen column with cellular/anatomical/iSTDP-off/fixed-grown/shuffle controls: apical `R_L5 = 5.399 ± 0.521`, `R_L6 = 3.231 ± 0.214` (cellular `VIP->SOM` `R_L6` `n=5`, `p_holm = 0.0418`), while `8–25 Hz` prominence (`1.676/1.582`) stays below the 99th-percentile shuffle null (`L5 2.322–2.522` / `L6 2.970–3.336`). Closes when: mechanistic follow-up preregistration for deep rhythmic generation is authorized and scored. Blocked by: none.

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

- task-mac-validation [nonblocking; legacy `T-MAC`; O-NUM closed 2026-11-22] macOS validation. Run archived `/mnt/f/warehouse/jaxfne/archive_pre_v0514_2026-12-10/scripts/internal/onum_measure.py`, the five darwin-skipped tests (forced to run) and `tests/test_adex_route.py` / `tests/test_lif_tensor_route.py` on a Mac, and record per-test maxima with the environment and SHA in `o_num_ruling_packet.md`. Until then macOS stays UNKNOWN in verified coverage. Closes when: that receipt exists. Blocked by: Mac access (SSH to vmac refused).

- task-fig05-macos [A] (legacy `T-FIG05`) re-freeze equivalence-gate fig05 and its C3 receipt under change control (Hamm 2026-11-23, plan §10.3 item 10); print stdout in `_run_gate` failures. The freeze platform is macOS with matplotlib 3.10.9 (`equivalence_gate.py` `byte_identity_pinned`), so a render from Windows or Linux cannot be the freeze. Closes when: `tests/test_equivalence_gate_v20260815.py` passes on darwin (O-FIG05, `assurance/mac_gate_attribution.md`). Blocked by: Mac access (`task-mac-validation`; `ssh vmac` timed out 2026-11-23). G-0 proceeds under Linux-CI qualification meanwhile (2026-12-06 D-G0-2); moved here from the open stack 2026-12-20 (3-day rule).

- task-ai-doc [A then H] (legacy `T-AI-DOC`) Explain AI-assisted and autonomous data-inspired modeling direction: proposed documentation alignment, not a new scientific feature or release criterion. Writes: `README.md`, existing `docs/reference/project/scope_and_status.md` and canonical modeling/quickstart documentation only. Blocked by: owner ruling if product scope, scientific claims or public acceptance would change. 2026-11-23: governance audit done (`docs/reference/project/for_ai_agents.md` removed; changelog and the RBS/RBD inventory shown to carry no governance; guard `tests/test_agent_context_hygiene.py::test_public_docs_carry_no_agent_governance`). Left: the OCMA reference-audit section and the direction text (JaxFNE is the biophysical neural simulation/modeling tool for researcher-directed and AI-assisted/autonomous model construction, simulation, falsifiable comparison with neural data, and iterative discovery; keep tested chain explicit; Jomission is downstream; do not claim a working autonomous research agent).

## Unscheduled Replication Lanes & Follow-on Cleanup

Unscheduled post-0.5.14 items (subject to Hamm's release-sequence authority): deduplicate pathways/stored-only params/dead shims (`ocma_jaxfne_0.5.10-0.5.15.md`), PCL Figs. 4–6, and the queued items below (`P-052` closed in `0.5.12`).

- task-lee-mazzoni-p3 [A then H] (legacy `T-32`) Lee 2025 & Mazzoni 2015: `P2` + `P6` + scoped `P3 v2` held-out execution (`seeds 20–24`, `p3_v2/score_p3_v2.json`, `artifacts/release/v0_5_17_p3_owner_review_packet.md`) complete (`mazzoni2015` surrogate-cable PASS, Dryad `BLOCKED`; `lee2025` Track 1+2 PASS, `173/512` & full MNIST `DEFERRED`). Closes when: each has an owner-signed P3 prereg. Blocked by: owner P3 signature.

- task-mixfam [A] Expansion after the core (Hamm 2026-11-19, "start narrowed core, we will expand as we go"):
  mixed-family circuits through one factorization; two families in one tensor are refused since c6ee232e (2026-10-13;
  `jaxfne/neuronal_tensor.py:2953-2959`). Starts after the core's stage 2 gaps close. Closes when: a two-family
  circuit runs through `field()`/`probe()` with a test, and the plan's headline is re-reviewed. Blocked by: none (task-ephaptic closed in v0.5.12 at 9acdebe6 / v0_5_12_release_receipt.json; deferred under 2026-12-06 release-cycle stop pending evidenced downstream need).

- task-awesome-jax [A then H] (legacy `T-54`; moved from 0.5.10, Hamm 2026-11-25, plan §10.8) awesome-jax PR after 0.5.10 and 7 replicated papers. Closes when: the PR is open with Hamm's go. Blocked by: none.

- task-mejias2016-g6 [A then H] (legacy `T-D3`) Mejias 2016: `P2` + `P6` + scoped `P3 v2` held-out execution (`seeds 20–24`, `p3_v2/score_p3_v2.json`, `local-two-area PASS; 30-area BLOCKED` on login-walled `core-nets.org`) complete. Closes when: a filled P3 is signed and G6 is scored under it. Blocked by: owner P3 signature.

## Pre-0.6.0 (unscheduled; carried from proposed 0.5.15)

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

compact-grammar etude (`etudes/jdna/jdna-compact-grammar/`, hash-frozen): `inherit` and `use` rebuild a genome with the fields of the etude's date, so a parent's `emitter`, `emitter_params`, `mechanism_reversal_mV`, `mechanism_tau_ms`, `area_connection_rules`, `weight_reference_n` and `connection_streams` are lost, and layer `drive` in the layers it rebuilds, trigger: the etude is reopened.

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

The unified scope, evidence gates, thinning protocol and pre-0.6.0 roadmap live in `artifacts/programme/design/plans/ocma/ocma_jaxfne_0.5.10-0.5.15.md` and archived `/mnt/f/warehouse/jaxfne/archive_pre_v0514_2026-12-10/artifacts/etudes/meta/plans/release_plan_0.5.9-0.6.0.md`. `0.5.11–0.5.18` are published (`v0.5.18` receipt `artifacts/release/v0_5_18_release_receipt.json`); `v0.5.19+` follows `programme/design/plans/roadmap_0.5.18-0.5.25.md` (proposed; rulings pending). Dated cross-project scorecard: `artifacts/programme/design/plans/ocma/ocma_jaxfne_goal_match_2026-11-12.md` (JaxFNE 52/100, OCMA 55/100 provisional, not release scores).
