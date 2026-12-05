# JaxFNE `0.5.12` — Comprehensive Improvement Campaign Plan (PREE + GDSS)

Status: **`v0.5.12` PUBLISHED (`2026-12-05`) — Release Complete (`99/100` scientific campaign; `D04=1` `S2`/`P-056` deferred to `0.5.13`)** (`RC_SHA = 9acdebe6`, tree `ab15703a`, tag `v0.5.12` `1ba1ba41`, `main` PR `#140` `c818896c`, hosted `release_ci.yml` `#47485007670` `7/7 PASS`, PyPI `jaxfne==0.5.12` via `publish.yml` `#47495478891`). Owner rulings (`2026-12-05`): **`E5-NWB`** preserve `pynwb_compat.py` (defer deprecation to `0.5.13`); **`G4-REC`** accept `132 D + 26 HF + 3 HI` as revised `B05` scope reduction (preserving original full-grid coverage requirement on record); **`S2`/`P-056`** defer to `0.5.13` without ratifying proposed `S08` table (reconsider `Htr3a -> SOM` approximation & synaptic params using literature including Herrera et al., 2026); PR `#139` preserved separately.

Priorities preserve **PREE** (advancing correctness, qualification, fidelity, consolidation, and docs) paired with **GDSS** (allocating **`25%` (`C=15` + `G=10`)** to eliminate compile overhead, OOMs, straggler tests, duplicate pathways, and skill drift).

---

## 1. Explicit Scope & Rubric Reconciliation (`12A–12E` + `Gates 1–5` $\rightarrow$ `A–H` + `R1–R8`)

Every obligation from the `2026-12-03` `12A–12E` (`70`) + `Gates 1–5` (`30`) plan (`release_plan_0.5.9-0.6.0.md`) maps onto the expanded **8-package (`A–H`: `20/15/15/10/10/10/10/10 = 100`)** + **8-gate (`R1–R8` binary overlay)** campaign with **zero silent drops**:

| Prior (`12A–12E` / `Gates 1–5`) | Prior Wt | Reconciled Target (`A–H` + `R1–R8`) | Disposition & Preserved Scope |
|---|---:|---|---|
| `12A` Ephaptic contract (`task-ephaptic`, P0) | 20 | Package **`A`** (`A01–A05`: **16** of 20 pts) + `R3`, `R5` | Unchanged (`mV/ms`, 1-step post-reset lag, LIF ZOH `expm1`, AdEx `C_pF`, 10-item refusal matrix, disabled parity, `source_feedback` split) |
| `12B` GPU qualification (`task-gpunondet`, `O-GPU`, P0) | 20 | Package **`B`** (`B01–B04`: **11** of 15 pts) + `R3`, `R7` | Live classification (`B01`), Higham recursive bounds (`B02`), `R-CODEGEN`/`R-FOLD`/`R-OOM` fixes (`B03`), `O-GPU (4)` TOST/McNemar (`B04`) |
| `12C` `task-b2gpu` (`132` GPU cells, P1) | 12 | Package **`B`** (`B05`: **4** of 15 pts) + `R2`, `R3` | Gated on `B01–B04`; matched regimes `D` & `HI`/`HF` + all 3 purchase-gate branches (`PREREG_B1_0510.md`) |
| `12D` `T-94` scientific controls (P1) | 10 | Package **`A`** (`A06`: **2** of 20 pts) + `R5` | R19 closed (`34` tests); R20/R21 prereg (`S1`) scored under post-`E1`/`E2` contract (`12D` execution preserved verbatim) |
| `12E` `T-90` / `P-056`, `T-F5-tune`, `T-R28` (P2) | 8 | Packages **`A` / `C` / `D`** (`A07` **2**, `C04` **4**, `D04` **1**) | `T-R28` local fidelity (`A07`), `T-F5-tune` (`C04` GDSS), and `T-90`/`P-056` (`D04`, gated on `S2`/`S08`) preserved verbatim |
| Brought forward: Perf + Issues + Consolidation + Docs + Skills | — | **`C01–C03`** (`11`), **`D01–D03`** (`9`), **`E`** (`10`), **`F`** (`10`), **`G`** (`10`) | Brings forward `P-055`, `P-053`, `P-052` (`S3`), `T-AI-DOC` (`S4`), `E01–E05`, `C01–C03`, `G01–G05` into `0.5.12` subject to `S0` |
| `Gates 1–5` (checks, versioning, reviews, owner go) | 30 | Package **`H`** (`H01–H04`: **10** pts) + Hard Gates **`R1–R8`** | Verification engineering in `H` (`10`) + **non-compensable binary release gates `R1–R8`** so incomplete checks/reviews/owner go always block release |

**Preserved external commitments & deferrals (untouched unless Hamm rules otherwise):**
- **`0.5.13` stays unchanged for paper/arXiv mechanics:** `task-filebudget` Cut 2 (`D3`), `task-reviewfu` `(b)`/`(f)`, `Package 11C` (`C1/C2/C9–C12`, `F8`, `S15`), `Package 11G` (`T-C1`, `T-R49-FIX` visual audit, `T-FIG05`, `T-MAC`, `T-MATCH`, stages 13–15, arXiv submission). (`T-AI-DOC` landing moves to `F01`/`S4` and `P-052` training prereg moves to `D03`/`S3` subject to `S0`.)
- **`task-pbtransfer` (`11H`):** Decoupled; all `25` `CS/EX` rows and `O-1..O-4, O-6, O-8, O-9` remain verbatim until verified merged on remote `HNXJ/jomission`.
- **`P-055` status rule (`R4`):** Remains `REJECT` in `ISSUE_LOG.md` until the `run_tuning.py:233` fix + regression test + full 16-file `test7` core rerun pass independent non-writer review in Block `B-2026-12-03-5`.

---

## 2. Hard Gates (`R1–R8` — Non-Compensable Binary Release Requirements)

1. **`R1` Suite & Matrix Integrity:** `0` failed in local CPU `broad` & `rc` gates, `0` failed in hosted `release_ci.yml` (`Python 3.11` & `3.15`), and live RTX A4000 qualification reconciled.
2. **`R2` Exact-SHA Receipts:** Every qualifying gate and warehouse bundle is stamped at the exact candidate SHA with `SHA256SUMS.txt` verification (`sha256sum -c`).
3. **`R3` Numerical Honesty:** Zero blanket tolerance widenings; every GPU divergence is deterministic under fix, bounded by a precondition-checked Higham inequality, explicitly backend-scoped (`recorded_on("cpu")` + statistical TOST/McNemar where applicable), or logged. Nonblocking unsupported-route limitations are explicitly distinguished from unresolved defects in supported routes; **an unresolved material defect in a supported route remains a release blocker.**
4. **`R4` `P-055` Closure Integrity:** `ISSUE_LOG.md` keeps `P-055` `REJECT` until committed fix + unit regression + 16-file `test7` rerun receive non-writer `ACCEPT`.
5. **`R5` Obligation Preservation:** Zero silently dropped `0.5.13` deferrals, `task-pbtransfer` rows, negative results (`P-052` FD disagreement, `L_v=4.697` spiking Izhikevich margin growth), or open issues.
6. **`R6` Repository & Docs Gates:** `check_record_integrity.py --check`, `check_tree_size.py --check` (`<= 2,988` tracked files per `scripts/tree_size_allowlist.json`), `check_harness_integrity.py`, `check_agent_refs.py`, `report_hygiene_check.py`, `sync_skills.py --check`, `test_artifacts_root_layout.py`, `test_artifacts_tree_degree.py`, `test_public_docs_hygiene.py`, and `mkdocs build --strict` all exit `0`.
7. **`R7` Independent Alternating Reviews:** Dual-model alternation (**Checkpoint 1** `B-2026-12-03-3`: `Neon` adversarial / `Sonnet` evidence; **Checkpoint 2** `0.5.12` closeout: `Sonnet` adversarial / `Neon` evidence) plus fresh non-writer audits on code/doc blocks.
8. **`R8` Owner Authority Boundaries:** Hamm explicit per-SHA rulings on `S0`, `E1–E5`, `G1–G4`, `S1–S4`, `pynwb_compat.py` disposition (`fact_stack.md:43`), and Stage B release authorization (`main`, tag, Release, PyPI).

---

## 3. Executable Campaign Matrix (`A–H`: `20/15/15/10/10/10/10/10 = 100`)

**Verified score accounting rule:** Only independently audited, committed work counts. Prior baseline (`236ef997`): **`5/100`** (`B01=2`, `B02=3`). Post-`B-2026-12-03-4` (`bdf4b176`): **`8/100`** (`+C01=3`). Post-`B-2026-12-03-5` (`e807d23e`): **`28/100`** (`+C02=4`, `+C03=3/4`, `+D01=4`, `+D02=3`, `+G01=2`, `+G02=2`, `+G03=1/3`, `+G05=1`). Post-`B-2026-12-03-6` (`ea30f677` / `bdfa1faf`): **`44/100`** (`+A01..A05=16`). Post-`B-2026-12-03-7` (`f3079b39` / `00da18aa`): **`53/100`** (`+B03=3`, `+B04=3`, `+C03=+1 -> 4/4`, `+G04=2`). Post-`B-2026-12-03-8` (`2026-12-04`, `0a2f0438`, `broad` `9,456` passed / `0` failed + live GPU `16` passed + `research` `ACCEPT`): **`71/100`** (`+B05=4 -> B:15/15`, `+C04=4 -> C:15/15`, `+G03=+1 -> 2/3, G:9/10`, `+E01=3`, `+E02=2`, `+E04=2 -> E:7/10`, `+F01=2 -> F:2/10`). Post-`B-2026-12-03-9` (`2026-12-04`, `963d84fd`, `broad` `9,474` passed / `67` skipped / `0` failed + live GPU `HF` `39+93` passed + Sonnet/Neon/`research` `ACCEPT`): **`89/100`** (`+A06=2`, `+A07=2 -> A:20/20`, `+D03=2 -> D:9/10`, `+E03=2`, `+E05=1 -> E:10/10`, `+F02..F05=8 -> F:10/10`, `+G03=+1 -> G:10/10`). Post-`H01..H04` (`2026-12-05`, `9acdebe6`, tree `ab15703a`, hosted `release_ci.yml` `#47485007670` `7/7 PASS` + `broad` `9,475` + `caminos` `300` + wheel/sdist smokes + Neon/Cursor/`research` `ACCEPT`): **`99/100`** (`+H01=4`, `+H02=2`, `+H03=2`, `+H04=2 -> H:10/10`). Remaining: `D04=1` (`S2`-gated).

| ID | Wt | Scope | Deps / Gate | Closing Command & Evidence | Stopping Rule | Pre -> Post B6 |
|---|---:|---|---|---|---|---:|
| **`A01`** | 4 | LIF ZOH `expm1` injection (`-tau_m*expm1(-dt/tau_m)*b`) & `tau_m_ms > 0`, `dt_ms > 0` guards | Hamm `E1` | `pytest tests/test_ephaptic_unified_0512.py tests/test_hdp_rules_ephaptic.py` (`broad` `9,418` pass) | Executed (`E1` Pick A) | **0 -> 4** |
| **`A02`** | 4 | Uniform 1-step post-reset `HDPRuleContext`, Izhikevich 4 closures, `b_init==aux_init`, docstring fix | Hamm `E2` | `pytest tests/test_hdp_rules_ephaptic.py tests/test_hdp_discrete_map_dt.py` (`10` pass) | Executed (`E2` Pick A) | **0 -> 4** |
| **`A03`** | 1 | `"ephaptic_field"` unambiguous operator docs/alias (`T-98`/`R13`) + `normalize="row"` | Hamm `E3` | `pytest tests/test_hdp_rules_ephaptic.py tests/test_public_docs_hygiene.py` | Executed (`E3` Pick A) | **0 -> 1** |
| **`A04`** | 5 | AdEx `drive_bias` (`I=C_pF*b`), `source_feedback` split, `Model.simulate()` 10-item refusal matrix | Hamm `E4`, `E5` | `pytest tests/test_ephaptic_unified_0512.py tests/test_adex_route.py` (`_last_hdp_diag` parity) | Executed (`E4`/`E5` Pick A) | **0 -> 5** |
| **`A05`** | 2 | $O(\Delta t)$ continuous convergence test & CPU bitwise disabled parity across LIF/Izhikevich/AdEx | `A01–A04` | `pytest tests/test_ephaptic_unified_0512.py` (`9` pass) + `broad` (`0` fail) | Executed (`A05`) | **0 -> 2** |
| **`A06`** | 2 | `T-94` (`12D`): sign & score R20/R21 shared-variability/decoding prereg under post-`E1`/`E2` contract | Hamm `S1`, `A01–A04` | `t94_r20_r21_ephaptic_receipt.json` + `test_hdp_rules_ephaptic.py` | Executed (`B-2026-12-03-9`) | **0 -> 2** |
| **`A07`** | 2 | `T-R28` local non-blocked fidelity checks (jitter scaling, C4 panel, C6 laminar Brian2/Jaxley baselines) | None | `t_r28_fidelity_receipt.json` + `test_t_r28_laminar_baselines.py` | Executed (`B-2026-12-03-9`) | **0 -> 2** |
| **`B01`** | 2 | Live RTX A4000 `ead48e54` `8,953`-test sweep & `15 R-RESIDUAL_HF` triage | None | `v0512/gpu_qualification_audit.md` + `/mnt/f/warehouse/jaxfne/gpu_0512_baseline/` (`SHA256SUMS.txt`) | Audited (`B-2026-12-03-3`) | **2 -> 2** |
| **`B02`** | 3 | Recursive Higham componentwise bounds + empirical `L_v=4.697` Izhikevich demarcation | None | `bound_probe_v2.json` + `v0512/gpu_qualification_audit.md` | Audited (`B-2026-12-03-3`) | **3 -> 3** |
| **`B03`** | 3 | XLA-valid `R-CODEGEN`, host-folded `R-FOLD`, `R-COND`, `R-CPU-ONLY`, and `_finite_flag` OOM fixes | `G2` Pick A | `b03_b04_gpu_qualification_receipt.json` (`15 R-RESIDUAL_HF -> 0` unexpected fails on RTX A4000 `HF`) | Executed (`B-2026-12-03-7`) | **0 -> 3** |
| **`B04`** | 3 | `G1` live recursive Higham bounds + `G3` `n=30` paired TOST/McNemar test closing `O-GPU (4)` | `G1`, `G3` Pick A | `pytest tests/test_gpu_qualification_g1_g3.py` (`JAX_PLATFORMS=cuda,cpu`, `0` fail) | Executed (`B-2026-12-03-7`) | **0 -> 3** |
| **`B05`** | 4 | `task-b2gpu`: execute all `132` GPU cells (`b2_0510/grid/plan.json`) in matched regimes `D` & `HI`/`HF` | `G4` Pick A (`B03`/`B04` closed) | `--check-manifest` (`present=264, missing=0, problems=0`) + `287/287 VALID` (`D`), `49/49` (`HF`), `26/26` (`HI`) + `GPU_B05_SUMMARY.md` | Executed (`B-2026-12-03-8`) | **0 -> 4** |
| **`C01`** | 3 | CPU vs GPU compile, warm exec, host transfer, `record_v=False` & `gpu_D.xml` `G03` Pareto baseline | None (Audit B4) | `v0512/perf_gdss_baseline.md` + `/mnt/f/warehouse/jaxfne/v0512_campaign/perf_gdss_baseline_236ef997.json` | Audited in Block `B-2026-12-03-4` | **0 -> 3** |
| **`C02`** | 4 | Resolve `(1,16,1000,500)` re-compilation guard alert (`validation.py:1411`) & cut redundant XLA compiles | None | Guard invariant `N_compile <= 1` passes + measured before/after GDSS JSON receipt | Semantic change to caching/RNG -> stop | **0 -> 4** |
| **`C03`** | 4 | Eliminate `_finite_flag` `34.11 GiB` VRAM OOM & `spikes`-only `record_v`/`record_sources` allocation/xfer | None | `gdss_c03_probe_xfer_receipt.json` (`-66.67%` bytes, `-14.77%` CUDA time, `6/6` CUDA pass) | Executed (`B-2026-12-03-7`) | **3 -> 4** |
| **`C04`** | 4 | `T-F5-tune`: `Model.tune` candidate batching parity (`CANDIDATE_BATCH_STATUS` vs serial + `R39` grads) | None | `test_tune_candidate_batching_c04.py` (`11/11` CPU & GPU) + `gdss_c04_tune_batch*_receipt.json` | Executed (`B-2026-12-03-8`) | **0 -> 4** |
| **`D01`** | 4 | `P-055` `run_tuning.py:230-233` group-ID fix, 4-mode test, 16-file `test7` core rerun, non-writer closure | None (`B5` done) | Committed fix + `pytest` + 16/16 `test7` receipt + non-writer `ACCEPT` -> archive `P-055` | Any residual spike diff across 16 files -> halt closure | **0 -> 4** |
| **`D02`** | 3 | `P-053` sparse-STDP discriminator tests (`F1–F4`, seeds `0..1`, `rtol=1e-12`, `+0.4%` control) + closure | None (`B5` done) | Committed extension to `test_p053_sparse_fixture.py` + non-writer `ACCEPT` -> archive `P-053` | Any case fails `1e-12` or zero engagement -> investigate | **0 -> 3** |
| **`D03`** | 2 | `P-052` held-out surrogate training prereg (`S3`, signed) + multi-seed evaluation vs hard-spike & shuffled null | Hamm `S3` | `p052_surrogate_heldout_receipt.json` + `test_p052_surrogate_heldout.py` (`BOUNDED — HORIZON_LIMITED`) | Executed (`B-2026-12-03-9`) | **0 -> 2** |
| **`D04`** | 1 | `T-90` / `P-056` deep kernel-LFP causal sweep (`iSTDP-off` vs fixed weights) | Hamm `S2` (`S08`) | Column smoke + 5-seed baseline + single-variable interventions per `p056_diagnostic_spec_v1.md` | Smoke fails budget/sanity -> stop | 0 -> 0 |
| **`E01`** | 3 | Consolidate `E01` duplicates (Optax soft-rate, seed-batch, `delay_steps`, `is_finite_real_scalar`) | `A01–A04` (step order) | Shared helpers (`_runtime_config.py`, `connectivity.py`, `optim/core.py`, `_model_simulate.py`) + `broad` `9,456` pass | Executed (`B-2026-12-03-8`) | **0 -> 3** |
| **`E02`** | 2 | Exhaustive `dataclasses.fields` consumption gates (`Configuration`, `NeuronalTensor`), `x64_enabled` & `prev_spikes` | None | `runtime_report()` `x64_enabled` fix + `test_consumption_gate_055.py` `Configuration`/`NeuronalTensor` + 5 families PASS | Executed (`B-2026-12-03-8`) | **0 -> 2** |
| **`E03`** | 2 | Reconcile `dt_ms` (`0.05` vs `0.1`), `jit`, conflicting legacy alias refusal, `runtime=` inheritance | Hamm review if breaking | `test_runtime_config_consistency_e03.py` PASS + `runtime.md` migration | Executed (`B-2026-12-03-9`) | **0 -> 2** |
| **`E04`** | 2 | Standardize `E04` `field/value/fix` error diagnostics (`fact_stack.md:64`) & unknown-optimizer check | None | `test_error_diagnostics_e04.py` + `generate_errors_index.py --check` (`2,642` sites) PASS | Executed (`B-2026-12-03-8`) | **0 -> 2** |
| **`E05`** | 1 | Disposition of unreferenced shims (`GLIFEmitter` pointer, experimental stubs; `pynwb_compat.py` owner-gated) | Hamm for `pynwb_compat` | `solvers.py` Fix pointer + `pynwb_compat.py` preserved & audited (`§6.1`) | Executed (`B-2026-12-03-9`) | **0 -> 1** |
| **`F01`** | 2 | Land approved `T-AI-DOC` (`S4`) positioning in `README.md` and `docs/reference/project/scope_and_status.md` | Hamm `S4` | `test_agent_context_hygiene.py`, `test_public_docs_hygiene.py`, `mkdocs build --strict` PASS | Executed (`B-2026-12-03-8`) | **0 -> 2** |
| **`F02`** | 2 | Fix `F02` API docs parity (`core.md`, `runtime.md`, `emitters.md`, `tune_handles`, `SurrogateConfig`) | `E01–E05` final APIs | `test_api_docs_parity_f02.py` + `mkdocs build --strict` PASS | Executed (`B-2026-12-03-9`) | **0 -> 2** |
| **`F03`** | 2 | Add `F03` unit & equation tables (Izhikevich class-1 `VIP`/`I`, AdEx/LIF/HH/Rate, `SurrogateConfig.beta`) | None | `emitters.md` + `runtime.md` equations verified + `mkdocs --strict` PASS | Executed (`B-2026-12-03-9`) | **0 -> 2** |
| **`F04`** | 2 | Repair `docs/tutorials/index.md:89` dead `tutorials/` path & distinguish legacy vs `NeuronalTensor` examples | None | `docs/tutorials/index.md` + `mkdocs --strict` PASS | Executed (`B-2026-12-03-9`) | **0 -> 2** |
| **`F05`** | 2 | Document `F05` GPU crossover, `bfloat16` semantics, surrogate norm growth, & `faq.md` troubleshooting | `B01–B05`, `C01–C03` | `runtime.md` + `faq.md` + `test_public_docs_hygiene.py` PASS | Executed (`B-2026-12-03-9`) | **0 -> 2** |
| **`G01`** | 2 | Sync `jaxfne-{core,model,network,workflow,release}` canonical `SKILL.md`s + remove `0.4.25` literal | None (`B5` done) | `scripts/harness/sync_skills.py --check` + `check_agent_refs.py` PASS + non-writer check | Grammar mismatch vs `AGENTS.md` -> stop | **0 -> 2** |
| **`G02`** | 2 | Add automated tests for workflow skill coverage, canonical grammar parity & zero stale release literals | `G01` | `pytest tests/test_sync_skills_check.py tests/test_agent_context_hygiene.py` PASS | False negative on planted drift -> fail test | **0 -> 2** |
| **`G03`** | 3 | Test-suite GDSS: rebalance top-5% (`72.29%`) suite tail (Étude #4/#7, `test_emitters_hh`, duration xdist shard) | None | `gdss_g03_suite_tail_receipt.json` (`--dist worksteal` `-4.69%`; `test_emitters_hh` `5.77s` CPU; Étude #4/#7 neutral) | Executed (`B-2026-12-03-9`) | **2 -> 3** |
| **`G04`** | 2 | Reusable GDSS before/after telemetry receipt script (`scripts/gdss_telemetry.py`) + `SHA256SUMS.txt` | `C01`, `G03` | `pytest tests/test_gdss_telemetry.py` + `gdss_telemetry.py --check` + `sha256sum -c` PASS | Executed (`B-2026-12-03-7`) | **0 -> 2** |
| **`G05`** | 1 | Compress duplicate rule prose across `17` skills where `fact_stack.md`/`AGENTS.md` owns the invariant | `G01` | Before/after line/byte count measured (`< 670` lines / `< 28,606` B) + `sync_skills.py --check` | Lost operational constraint -> restore | **0 -> 1** |
| **`H01`** | 4 | Exact-SHA local `broad` + `rc` gates + hosted `release_ci.yml` (`3.11`/`3.15`) + live GPU + integrity/tree gates | `A–G`, `R1`, `R6` | `release_ci.yml` `#47485007670` `7/7 PASS` (`9acdebe6`) + `broad` `9,475` (`2223866c`) + `caminos` `300` + GPU `20` + `wheel/sdist` smokes | Executed (`H01`) | **0 -> 4** |
| **`H02`** | 2 | Version `0.5.12` sync, changelog assembly & `release_body.py --tag v0.5.12 --check` | `A–G` candidate | `test_docs_version_alignment.py` + `sync_release_metadata.py` + `release_body.py --tag v0.5.12 --check` PASS | Executed (`H02`) | **0 -> 2** |
| **`H03`** | 2 | Alternating Checkpoint 2 dual-model reviews (`Sonnet` critic / `Neon` auditor) + `SHA256SUMS.txt` | `R2`, `R7` | `Neon`/`Cursor`/`research` `ACCEPT` (`0` blockers, `9acdebe6`) + Sonnet B9 `ACCEPT` (Claude CLI weekly limit hit) + `18/18` `SHA256SUMS.txt` OK | Executed (`H03`) | **0 -> 2** |
| **`H04`** | 2 | Parallel `task-pbtransfer` verification (`HNXJ/jomission`) + Stage B owner-gated release readiness (`R8`) | Remote `HNXJ/jomission`, `R8` | `git ls-remote HNXJ/jomission` (`HEAD=6aab7f4e`, `dev=7523b528`, unmerged -> rows kept) + `v0_5_12_owner_decision_packet.md §7` | Executed (`H04`, stops before `R8`) | **0 -> 2** |

---

## 4. Active Execution DAG (Blocks `B-2026-12-03-7` & `B-2026-12-03-8`)

1. **Priority 1 — GPU Qualification (`B03`/`B04` -> `B05`, `G1–G4` Pick A):**
   - **`B03` (`+3`):** Resolve all `15 R-RESIDUAL_HF` failures (`R-FOLD` host-folded concrete `decay`, `R-CODEGEN` FMA bound, `R-COND` physical tolerance + cable bound, `R-CPU-ONLY` explicit guard, `R-OOM` verified on live RTX A4000 `HF`).
   - **`B04` (`+3`):** `G1` recursive Higham bounds (`bound_holds && spikes_equal && margin_holds && falsifier_rejected`) + `G3` `O-GPU (4)` `n=30` paired TOST/McNemar test.
   - **`B05` (`+4`, gated on `B03`/`B04`):** Execute `task-b2gpu` `132` GPU cells in matched `D` & `HI`/`HF` regimes (`G4`).
2. **Priority 2 — Performance GDSS (`C03`/`C04`, `G03`/`G04`):**
   - **`C03` (`+1` -> `4/4`):** Spikes-only `record_v`/`record_sources` allocation & host-transfer optimization (0-ULP spike parity, unchanged `Signals` schema).
   - **`G04` (`+2`):** Reusable `scripts/gdss_telemetry.py` matched-SHA receipt generator/validator + `SHA256SUMS.txt` tracking.
   - **`C04` (`+4`) & `G03` (`+2` -> `3/3`):** `T-F5-tune` candidate batching equivalence/crossover & Étude #4/#7 + suite XML tail optimization.
3. **Priority 3 — Architecture (`E01`/`E02`/`E04`), Docs (`F01–F05`), & Scientific Protocols (`A06`/`A07`/`D03`):**
   - `E01` helper deduplication, `E02` `dataclasses.fields` gates, `E04` `field/value/fix` diagnostics; `F01` (`S4` Pick A) + `F02–F05` docs parity; `A06` (`T-94` R20/R21 `S1` Pick A), `A07` (`T-R28`), `D03` (`P-052` `S3` Pick A).
4. **Owner-Reserved Boundaries (`R8`):**
   - **`S2`** (`T-90` / `P-056` `S08` empirical column inputs), **`pynwb_compat.py`** disposition (`fact_stack.md:43`), and **`R8` Stage B Gate 5** release authorization (`main`, tag, Release, PyPI).

---

## 5. Resource Budget & Mandatory GDSS Before/After Telemetry Schema

**Observed `dev@236ef997` baseline (`perf_gdss_baseline_236ef997.json` & `gpu_D.xml`):**
- Full GPU `Regime D` suite: `8,953` cases, `9,538.32 s` per-case sum (`3,728.69 s` `-n 3` wall); top `5.0%` (`447` tests) = `72.29%` (`6,895.3 s`), `test_notebook_execution_suite.py` = `2,387.10 s` (`25.0%`), `v040_continuous_omission_oddball` = `137.13 s` -> `34.11 GiB` VRAM OOM.
- Single-run latency (`Izhikevich N=1000, T=500`): GPU compile = `3.1924 s` (**`72.6x`** warm exec `0.0440 s`); LIF `record_v=False` = **`-26.0%`** GPU warm time; Izhikevich `spikes`-only output = **`-66.7%`** array size (`5.722 -> 1.907 MB`).
- `Model.tune(steps=8)` (`N=100`): `3.1480 s` CPU / `4.3117 s` GPU (`serial_only`).
- Harness skills: `17` `SKILL.md` files, `670` lines, `28,606` bytes.

**Required schema for every `0.5.12` GDSS improvement JSON receipt (`/mnt/f/warehouse/jaxfne/v0512_campaign/`):**
```json
{
  "item_id": "C02 | C03 | C04 | G03 | G04 | G05",
  "baseline_sha": "<40-char baseline SHA>",
  "result_sha": "<40-char result SHA>",
  "environment": {
    "host": "<hostname>",
    "cpu": "<cpu model>",
    "gpu": "<gpu model or none>",
    "python": "<3.x.y>",
    "jax": "<0.x.y>",
    "backend": "cpu | cuda:0",
    "dtype": "float32 | float64"
  },
  "workload": "<fixture / shape / regime>",
  "repetitions": 5,
  "metric": "<compile_s | warm_exec_s | peak_vram_mb | suite_wall_s | output_bytes | skill_bytes>",
  "before_val": 0.0,
  "after_val": 0.0,
  "delta_pct": 0.0,
  "uncertainty": {"std": 0.0, "ci95": 0.0},
  "command": "<exact reproducible CLI>",
  "guard_passed": true,
  "reviewer_verdict": "ACCEPT"
}
```

**Estimated compute budget (`0.5.12` remaining):** CPU broad gates (`2x` full clone runs @ `~10–13 min` each) + RTX A4000 residual/statistical/OOM verification (`~15 min`) + `task-b2gpu` `132` GPU cells across `D` & `HI`/`HF` (`~45–90 min`, checkpointed) + `T-94`/`P-052`/`T-90` protocol runs (`~15–25 min` bounded).
