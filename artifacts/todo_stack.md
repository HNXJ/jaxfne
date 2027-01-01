# todo stack

Ordered by release milestone (temporally optimal: prerequisites above dependents, smallest ready items first). `→` is the next step, `⇒` a branch on the outcome.
`[A]` agent, `[H]` Hamm. Each item names the command that closes it. A `∥` item runs beside the path in its own
lane (at most 3 lanes, one writer per file set, clones at `/home/hamm/.cache/claude-tmp/_wt/<lane>`).
Done items are deleted; history is in git.

Problems: `open_stack.md`; issues: `assurance/issue_log/ISSUE_LOG.md`; rules B1-B8:
`control/harness/evidence_and_workflow_rules.md`; paper goal G-0: `programme/design/plans/arxiv_paper_plan.md`;
release roadmap `0.5.18–0.5.25` (proposed 2026-12-20, awaiting Hamm's rulings; `0.5.20` is published): `programme/design/plans/roadmap_0.5.18-0.5.25.md`;
earlier long-term roadmap (`0.5.10–0.5.15`): `programme/design/plans/ocma/ocma_jaxfne_0.5.10-0.5.15.md` and
archived `/mnt/f/warehouse/jaxfne/archive_pre_v0514_2026-12-10/artifacts/etudes/meta/plans/release_plan_0.5.9-0.6.0.md`.

## Published 0.5.x Milestones (closed)

- `0.5.11` (`2026-12-03`, `b6af88d5`), `0.5.12` (`2026-12-05`, `9acdebe6`), `0.5.13` (`2026-12-06`, `64531e43` / PyPI `0.5.13`, `main` `688268b6`), `0.5.14` (`2026-12-10`, `b56f38f9` / PyPI `0.5.14`, `main` `c4d6806f`, receipt `artifacts/release/v0_5_14_release_receipt.json`), `0.5.15` (`2026-12-15T00:20:39Z`, `d503c010` / tag `v0.5.15` `b91e7e21` / `main` `339c6dc9` / PR `#143` / PyPI `0.5.15` via `publish.yml` `#49428071635`, receipt `artifacts/release/v0_5_15_release_receipt.json`), `0.5.16` (`2026-12-15`, `84757c9f` / tag `v0.5.16` `c5495dc6` / `main` `cde0397e` / PR `#144` / PyPI `0.5.16` via `publish.yml` `#49617911080`, receipt `artifacts/release/v0_5_16_release_receipt.json`), `0.5.17` (`2026-12-16`, `13d516db` / tag `v0.5.17` `3acca94c` / `main` `155e02a4` / PR `#145` / PyPI `0.5.17` via `publish.yml` `#49944454163`, receipt `artifacts/release/v0_5_17_release_receipt.json`), `0.5.18` (`2026-12-22`, `d03407ab` / tag `v0.5.18` `cf206c26` / `main` `80f62be8` / PR `#146` / PyPI `0.5.18` via `publish.yml` `#51217378575`, receipt `artifacts/release/v0_5_18_release_receipt.json`), `0.5.19` (`2026-12-24`, `835f816a` / tag `v0.5.19` `e235562f` / `main` `2a361d86` / PR `#150` / PyPI `0.5.19` via `publish.yml` `#51614950535`, receipt `artifacts/release/v0_5_19_release_receipt.json`), `0.5.20` (`2026-12-31`, `e8f28fb5` / tag `v0.5.20` on `e8f28fb5` / PR `#158` / PyPI `0.5.20` via `publish.yml` `#52909983598`, `release-dist` `18305148476`, receipt `artifacts/release/v0_5_20_release_receipt.json`).

## Adaptive Replication & Consolidation Roadmap (`0.5.16+`, Hamm 2026-12-14)

- task-0521-ci-qualification-reuse [A] (Future bounded GDSS optimization opportunity; HN 2026-12-31; no broader infrastructure restructuring now) `static-docs` fail-fast expansion landed (Lane J1, `b60dcd05`: 5 check-only scripts + 7 fast pytest modules, plus bounded tree-SHA / `merge-tree` parity reuse design in `docs/reference/project/ci_policy.md`, citing `039b7735`/`5cfde2e0` tree `43c209fa...` and `22fe69cc`/`e8f28fb5` tree `28d72c0b...`). Standalone fail-closed verifier (`scripts/check_ci_qualification_reuse.py`, schema `jaxfne.ci_qualification_reuse.v1`, stdlib-only, zero network/workflow edits) and red-first unit tests (`tests/test_ci_qualification_reuse.py`) landed (Lane B5-J; `release_ci.yml`, `publish.yml`, and `RELEASE_MANIFEST.json` verification untouched). Remaining: workflow cutover awaits explicit integration verification without weakening `release-gate` or `RELEASE_MANIFEST.json` SHA256 verification. Blocked by: none.

- `v0.5.20+` [A] Close/promote core circuit benchmarks to `P6`: `brunel2000` `P6` at `dt=0.1 ms` `9/9` is closed (`p6/score_p6_dt0p1.json`, `brunel2000_api.DT_MS=0.1 ms`; `dt=0.5 ms` `8/9` preserved in `p6/score_p6.json`); `jansenrit1995` `Configuration` registration is closed (`38e2bf3f`); `vogels2011` `R-E` `4.13 Hz` vs `3 Hz` remains.

### `v0.5.18` Hunted Backlog (from `0.5.17` maintenance & `jaxfne-research` consumer usage, 2026-12-17)

- task-0518-agsdr [A] (`O-0518-AGSDR`) `agsdr_optax_transform` & `AGSDRStatsState` landed (`185181ad`), with the `alpha_t == 1` identity and the mixing formula tested (`c7af0420`); remaining: optional `aux_updates` wiring in `Model.tune()`. Needs a definition of what `aux_updates` holds (roadmap scopes it to consumer request). Closes when: that is written down and the wiring test passes.
- task-0518-perf [A] (`O-0518-PERF`) `O1-04` (`compilation_registry` key, `02496d1e`) and `RuntimeConfig.scan_unroll: int = 1` API (`3c37d83c6`) landed; for `task-post0515-jax-workload-defaults`, shared-GPU receipts (`986c949f`) and `RANDOM_SEARCH` `batch_candidates=True` parity test (`9a17f05a`) landed; remaining: uncontended-GPU repeat + `Model.tune(batch_candidates=True)` timing, plus `task-post0515-jax-scan-unroll` numerical/bench receipts (below). Closes when: uncontended-GPU benchmark receipts, `Model.tune(batch_candidates=True)` timing, and scan-unroll numerical/bench receipts pass.
- task-0520-jdna-learning-at-scale [A] (HN 2026-12-22) A genome of a few numbers whose circuit learns as well at 1e6 cells as at 1e3. The kernel runs 1.07e9 synapses (`etudes/jdna/fractal/SPEC.md`), but the learning genomes of the first JDNA contest (`HNXJ/jaxfne-research`, `docs/subprojects/jdna-contest/`) lose reliable recall from 82,944 cells on: every level adds excitation inside a group, and whole groups then fire in waves. First thing to test: long-range excitation of the inhibitory cells at the ratio `r*` of `regime/README.md`, or a plastic input that converges with depth. Closes when: one genome passes the contest benchmark at depths 4 to 14 with three seeds each, criteria written before the runs, and a non-writer review accepts it. Not worded as a model of a brain.
- task-0520-replication-rulings [A] HN ruled on 2026-12-25 (`etudes/meta/VERDICT_SCALE.md`). The verdict scale, the method checks, the panel states, the posture, the retrospective P3 v2 signatures of Mejias/Mazzoni/Lee (`prereg/P3_v2_signed.md`), the CAMINOS ruling text (`RESULT_MEANFIELD.md`), the Brunel 8A-8D panel entries, the `dashboard/models/hh_at01.md` amplitude wording (`86f006e0`), the AdEx seed-batch promise (`jaxfne/_model_simulate.py`), Izhikevich Fig. 1 Option A criteria/scoring (`izhikevich2003/fig1/RESULT_fig1.md`), GSDR Fig. 2 held-out recovery (`gsdr2026/fig2/recovery/RESULT_recovery.md`: `2A, 2B` passed independent method review with caveats, `METHOD_REVIEW_fig2.md`, 2026-12-30; `2C` `recovery open`), Izhikevich `1 FS` recovery (passed independent method review with caveats, `METHOD_REVIEW_fig1_fs_recovery.md`, 2026-12-30), CAMINOS 4 panels (`4B bottom`, `5A right`, `5B bottom left/right` passed independent method review with caveats, `METHOD_REVIEW_recovery_tvcode.md`, 2026-12-30), Soplata Fig. 5 recovery (passed independent method review with caveats, `METHOD_REVIEW_recovery_fig5.md`, 2026-12-30), the `qlearning` move to `HNXJ/jaxfne-research@dev@c4531db7` (`docs/subprojects/qlearning/`), the stored-value test split (`tests/_stored_value_policy.py`, `tests/test_stored_value_split.py`), Destexhe `1D` & `6B` recovery (`destexhe2009/recovery/RESULT_recovery_1d6b.md`: `1D` `recovery pass (considerable)`, `6B` `recovery open`), the CAMINOS `5B top` spiking raster (`caminos/mf45/raster_5b/RESULT_5b_raster.md`: `T1/T3` 3/3, `T2` fail 0/3 at `24.67 Hz`), and the 4 record repairs from the review of 2026-12-27 (Lee lesson condition noting ~45 % unexplained input power, dashboard `retrospective` badge for signatures given after the runs, `10–14` vs `20–24` seed disclosures in `RESULT_P3_V2.md` and `dashboard/sources.json`, and stale `qlearning` references removed from `dashboard/ARCHITECTURE_v2.md` and `etudes/meta/REPLICATIONS.md`) have landed. To do: the rest of the move of the paper `source_to_field` to 0.5.19 (`etudes/meta/PAPER_FIGURES_0519.md`). Destexhe Figs. 3 and 4 stay `fail` until code of their models is found. Closes when: each row of the record has landed and a non-writer review accepts it.
- task-0519-jax012 [A then H] Before the cap `jax<0.12` can rise: with jax 0.12.1 ten numeric tests fail on Linux and macOS alike. Four compare two routes in one run and need the size of the difference: final `w` of the AdEx seed batch against the serial run (`test_adex_route`, `test_simulate_seed_determinism`), the HH batch (99th percentile 0.0080 mV, limit 0.005), continuation against the ordinary route (`test_mcc`). Six compare with values recorded on one machine; they and the position digest of `test_neuronal_tensor_lane6b` also change on jax 0.10.2 without fused multiply-add (`XLA_FLAGS=--xla_cpu_max_isa=AVX`), so they hold on the recording CPU target only. The four are measured, with planted defects and proposed bounds: `artifacts/assurance/o_num_ruling_packet.md`, last section. AdEx `V_m` exceeds its 1e-4 mV contract on 11 of 192 seeds with jax 0.11.2, inside the supported range (2.3e-4 mV, on the upstroke, no spike moves). HN ruled the bounds on 2026-12-24 (they enter the tests with the cap). Closes when: HN has ruled on that contract and on the stored-value tests, and the cap has risen with the bounds. Related: `task-mac-validation`. Full fast suite on jax 0.12.1 (2026-12-24, `dev` 56134090, no h5py): 13 failed, 10,182 passed. Two of the 13 (N=8 cubic-penalty homeostasis) were a 0.5 ms step past the Euler limit, 11 of 40 seeds diverging on jax 0.10.2 too; repaired in the test and documented in `simulate_homeostatic_ei`. `test_score_field_invariant_checks` differs in one stored error value (3.47e-7 against 3.75e-7).
- task-0519-replication-gaps [A then H] (`_temp_replication_gaps`, `_temp_vogels_fixed_point`) `potjans2014` rates against network scale, the `vogels2011` rate above `rho0` (covariance term of the rule), and the list of small changes ranked by effect. Closes when: each lane has a non-writer ACCEPT and HN has ruled on the draft rescore.
- `v0.5.20+` [A] Repair & re-adjudicate `P3` failing/incomplete cortical networks: `potjans2014`, `destexhe2009`, `gsdr2026`.
- `v0.5.20+` [A] Remaining incomplete replications (`caminos-cellrep`, `izhikevich2003` `LEDGER.md`, `hh-at01`, `pcl-fig2`) and prioritized OCMA `study-list` studies + W6 prospective agent utility benchmark (`Code` vs `Code+Docs` vs `Code+Docs+Skills`).

## Post-0.5.15 Scientific Development (isolated feature branches)

- task-post0515-active-dendrites [A then H] Design and qualify active dendritic mechanisms ($Ca^{2+}$ plateau spikes and bAPs) preserving `AdEx2Comp` Phase B invariants. Closes when: preregistered analytical/AD/conservation tests pass and Phase C hold is lifted/scoped. Blocked by: Phase C hold.

### Post-0.5.15 Pure-JAX Performance Optimizations (non-blocking for v0.5.15)

Pure JAX is retained for `v0.5.15` (custom C++/CUDA / `jax.ffi` rejected after failing the `>= 3x` single-sim threshold across both independent `1000 ms` RTX A4000 runs: `artifacts/runs/benchmark/cuda_vs_jax_1000ms/CONSOLIDATED_REPORT.md`). Those runs updated every edge at every step. An event-driven CUDA kernel later passed the threshold at N = 3000 (8.70x in float32, 10.74x in float64) and not at N = 1000 (1.74x, 2.77x), measured on a GPU that other jobs shared: `pass2_event/REPORT_PASS2.md` there. Event delivery now exists in pure JAX (`edge_delivery="event"`), so a compiled kernel would have to be compared with that; reopening the decision is HN's.

- task-0520-canary-avx [A then H] On CPUs without fused multiply-add the `hdp_plastic_w` and `field_lfp_csd` canary chains fail: cell 4 spikes up to 6 steps and 1 step away from the recording. Closes when: HN rules whether a bounded step shift of a named cell may pass there.

- task-post0515-jax-scan-unroll [A] `RuntimeConfig.scan_unroll: int = 1` API, emitter threading, numerical parity, and JIT-cache preservation tests landed in `3c37d83c6`. CPU and shared-GPU `cuda:0` `float32` receipts landed (`artifacts/runs/benchmark/scan_unroll_0520/scan_unroll_0520.json`, `gpu_status="measured"`, `tests/test_scan_unroll_0520.py`, `RuntimeConfig.scan_unroll=1` unchanged): on CPU, `emitters.py` (`dense` + sparse `fan_out=20` `edge_list`, `N in (128, 500, 1000)`) matched bitwise (`dV=0.0`, exact spikes) in `float32` and `float64` while slowing cold compile `2.5–12.8x` and warmed latency `1.3–14.1x`; on CPU `emitters_adex2comp.py` (`N in (64, 256)`, `dt_ms=0.5`, both precisions, identical for `event` and `all_edges`), `unroll in (10, 20)` showed 1-ULP reassociation (`1.14e-13 mV` at step `28` in `float64`) amplified by unreset pre-spike `Vd_cand` (`~9.14e+05 mV` at `dt_ms=0.5`, `~5.32e+04 mV` at `dt_ms=0.1` even at `unroll=1`) into `dV_d ~ 8.8e+05–9.1e+05 mV` and 1-step spike flips, plus `9.2–44.8x` slower cold compile (`54–65 s`), `2.5–17.9x` slower warmed latency, and `+472–546 MiB` RSS. On shared `cuda:0` `float32` (`NVIDIA RTX A4000`, `7.33/15.99 GiB` physical VRAM free), unrolling regressed cold compile `2.11–8.95x` while speeding up warmed latency: `emitters_dense` `1.59–2.27x` faster with exact spikes (`N=500` `dV=23.41 mV` on one pre-spike upstroke step from deterministic 1-ULP reassociation, `N=1000` `dV=8.50e-3 mV`); `emitters_edge` `1.26–1.48x` faster (`N=128/500` exact spikes with `dV=3.10–25.05 mV`, `N=1000` `1–4` spike diffs matching baseline `unroll=1` repeat `float32` `atomicAdd` nondeterminism `2652/2656`, `105.8 mV`); `emitters_adex2comp` `1.28–1.64x` faster and bitwise equal (`dV=0.0`, exact spikes `3763`/`15562`). Remaining: optional uncontended-GPU repeat, nested vs flat binning, and owner review of `Vd_cand` spike-step behavior in `emitters_adex2comp.py:501-502`. Blocked by: none.
- task-post0515-jax-workload-defaults [A] Qualify workload-dependent execution guidance and defaults (small-`N` CPU vs GPU crossover at `N <= 100`, `B = 1` vs `simulate_batch` / `Model.tune(batch_candidates=True)` at `B = 16, 64` once uncontended GPU memory is free, and `record_v`/`record_sources` HBM trade-off). Shared-GPU receipts landed (`artifacts/runs/benchmark/workload_defaults_0520/workload_defaults_0520.json`, `tests/test_workload_defaults_0520.py`, no defaults changed): crossover `N=256..512`, `simulate_batch` `B=16/64` `14.25x`/`30.38x`, `(False, False)` cuts trace bytes `66.7%`. Remaining: uncontended-GPU repeat + `Model.tune(batch_candidates=True)` before changing any default. Blocked by: none.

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

- task-f8-alignment [A] (11C; legacy main figure F8 / O-7 Fig. 7 / checklist C8, Stage 10) Reconcile and build the alignment figure (claim coverage by status tier and fit-to-data summary across the replication set) from the claim ledger and `dashboard/data/replications.json`. Numbering mismatch (3-way, open): `programme/design/plans/arxiv_paper_plan.md:20-29` old table assigns `F4=scaling`, `F8=alignment`; `2026-11-19` / `O-7` ruling (`arxiv_paper_plan.md:96-115`, mirrored in `programme/paper/publication/manuscript/supplement.md:858-860`) remaps `F5-F7,F8 -> Fig. 7` (replications/failures/alignment) and `F4 -> Fig. 8` (scaling), keeping `H1` frozen mappings until stage-12 audit; whereas `scripts/publication_figures/build_g0_latex_figures.py:644-767` currently builds `build_fig7()` -> `fig7_computational_scaling.pdf` and `build_figS1()` -> `figS1_verification_and_provenance.pdf` (claim ledger, dashboard replications, C3/E2-PING nulls) with no `build_fig8()`. Checker scope: `scripts/build_dashboard_data.py --check` checks `dashboard/data/replications.json` against `dashboard/sources.json` and lane score files; `scripts/build_dashboard_figures.py --check` (`:2-13`) only checks hashes of static PNG copies of per-paper Plotly charts (`dashboard/figures/<paper>-<chart>.png` and `.dark.png`), not manuscript F8/Fig. 7. Building any new `build_fig8()` or renumbering `build_fig7()`/`build_figS1()` waits on owner/stage-12 reconciliation. Closes when: owner/stage-12 numbering is reconciled, the target figure builds cleanly from the claim ledger and `dashboard/data/replications.json`, and `scripts/build_dashboard_data.py --check` and `scripts/build_dashboard_figures.py --check` pass. Blocked by: task-c1-claims; owner/stage-12 numbering reconciliation.

- task-s15-negatives [A] (11C; supp figure S15 / checklist C8, Stage 10) Reconcile and build Supplementary Figure S15 (negative and unresolved registered results: traveling waves, `NO_ADAPTATION`, closed loop) aligned with the alignment figure (`F8` / `O-7` Fig. 7) and dashboard data. Numbering/hold status: `programme/design/plans/arxiv_paper_plan.md:49,88-89,106,113` assigns `S15 = frozen fig05` (`fig05_traveling_wave_no_wave.png`, also `supplement.md:860`, `O-FIG05` open) under `H1`, held until the stage-12 audit; `scripts/publication_figures/supplement.py` currently defines only `write_s1`, `write_s2`, `write_s4`, `write_s5`, `write_s12`, `write_s13`, `write_s14`, `write_s16` (no `write_s15()`), while `build_g0_latex_figures.py:693-752` places C3/E2-PING nulls inside `build_figS1()` (`figS1_verification_and_provenance.pdf`). Checker scope: `scripts/check_replications.py --check` (`:4,116,128-137`, also noted at `arxiv_paper_plan.md:358-359`) reads `dashboard/sources.json`, not `dashboard/data/replications.json`. Building any new `write_s15()` waits on owner/stage-12 reconciliation (and `H1` / `O-FIG05` hold resolution). Closes when: owner/stage-12 numbering is reconciled, S15 regenerates cleanly from pinned records, and `scripts/check_replications.py --check` passes (alongside `scripts/build_dashboard_data.py --check` for `dashboard/data/replications.json`). Blocked by: task-f8-alignment; owner/stage-12 reconciliation (`H1` / `O-FIG05`).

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

### Crazy Sailor / Plasticity Boat

## Owner queue, standing & triggers

### Owner queue (asked one at a time, in this order)

28. [H] OCMA round 4: historical `vwin-pc` Cursor `--sandbox` / `agy` block (`2026-11-12`); on Linux `vlix`, `agy --model gemini-4-neon-high` and `opencode` are available as second model family. Options: a macOS/Linux host with Cursor; opencode Muse / `agy` on `vlix` as second family; defer the round.
30. [A] task-retired-names (legacy `T-25`) retired names in dated records: history allowlist (asked in jchat, jynx keeper).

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

The unified scope, evidence gates, thinning protocol and pre-0.6.0 roadmap live in `artifacts/programme/design/plans/ocma/ocma_jaxfne_0.5.10-0.5.15.md` and archived `/mnt/f/warehouse/jaxfne/archive_pre_v0514_2026-12-10/artifacts/etudes/meta/plans/release_plan_0.5.9-0.6.0.md`. `0.5.11–0.5.20` are published (`v0.5.20` receipt `artifacts/release/v0_5_20_release_receipt.json`); `v0.5.21+` follows `programme/design/plans/roadmap_0.5.18-0.5.25.md` (proposed; rulings pending). Dated cross-project scorecard: `artifacts/programme/design/plans/ocma/ocma_jaxfne_goal_match_2026-11-12.md` (JaxFNE 52/100, OCMA 55/100 provisional, not release scores).
