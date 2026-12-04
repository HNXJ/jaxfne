# JaxFNE `0.5.12` — Comprehensive Improvement Campaign Plan (PREE + GDSS)

Status: **Proposed expansion reconciled against frozen `2026-12-03` scope** (`dev@236ef997`, Block `B-2026-12-03-4`; `0` edits in `jaxfne/`, `run_tuning.py`, or `ISSUE_LOG.md`). Pending owner ratification **`S0`** (`artifacts/release/v0_5_12_owner_decision_packet.md`). **No `0.5.12` release authorization is granted or implied.**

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
3. **`R3` Numerical Honesty:** Zero blanket tolerance widenings; every GPU divergence is deterministic under fix, bounded by a precondition-checked Higham inequality, explicitly backend-scoped (`recorded_on("cpu")` + statistical TOST/McNemar where applicable), or logged unresolved.
4. **`R4` `P-055` Closure Integrity:** `ISSUE_LOG.md` keeps `P-055` `REJECT` until committed fix + unit regression + 16-file `test7` rerun receive non-writer `ACCEPT`.
5. **`R5` Obligation Preservation:** Zero silently dropped `0.5.13` deferrals, `task-pbtransfer` rows, negative results (`P-052` FD disagreement, `L_v=4.697` spiking Izhikevich margin growth), or open issues.
6. **`R6` Repository & Docs Gates:** `check_record_integrity.py --check`, `check_tree_size.py --check` (`<= 2,828` tracked files), `check_harness_integrity.py`, `check_agent_refs.py`, `report_hygiene_check.py`, `sync_skills.py --check`, `test_artifacts_root_layout.py`, `test_artifacts_tree_degree.py`, `test_public_docs_hygiene.py`, and `mkdocs build --strict` all exit `0`.
7. **`R7` Independent Alternating Reviews:** Dual-model alternation (**Checkpoint 1** `B-2026-12-03-3`: `Neon` adversarial / `Sonnet` evidence; **Checkpoint 2** `0.5.12` closeout: `Sonnet` adversarial / `Neon` evidence) plus fresh non-writer audits on code/doc blocks.
8. **`R8` Owner Authority Boundaries:** Hamm explicit per-SHA rulings on `S0`, `E1–E5`, `G1–G4`, `S1–S4`, `pynwb_compat.py` disposition (`fact_stack.md:43`), and Stage B release authorization (`main`, tag, Release, PyPI).

---

## 3. Executable Campaign Matrix (`A–H`: `20/15/15/10/10/10/10/10 = 100`)

**Verified score accounting rule:** Only independently audited, committed work counts. Prior baseline (`236ef997`): **`5/100`** (`B01=2`, `B02=3`). Post-`B-2026-12-03-4` (`bdf4b176`): **`8/100`** (`+C01=3`). Post-`B-2026-12-03-5` (`e807d23e`, non-writer `ACCEPT`, `broad` `9,410` passed / `0` failed): **`28/100`** (`+C02=4`, `+C03=3/4` [1 pt left for spikes-only probe xfer], `+D01=4` `P-055` `FIXED`, `+D02=3` `P-053` `CLOSED — NOT_REPRODUCED`, `+G01=2`, `+G02=2`, `+G03=1/3` [2 pts left for Étude #4/#7 & full XML tail], `+G05=1`). Post-`B-2026-12-03-6` (`2026-12-04`, `S0` Pick A + `E1–E5` Pick A under standing autonomous authorization, `broad` `9,418` passed / `0` failed): **`44/100`** (`+A01=4`, `+A02=4`, `+A03=1`, `+A04=5`, `+A05=2`).

| ID | Wt | Scope | Deps / Gate | Closing Command & Evidence | Stopping Rule | Pre -> Post B6 |
|---|---:|---|---|---|---|---:|
| **`A01`** | 4 | LIF ZOH `expm1` injection (`-tau_m*expm1(-dt/tau_m)*b`) & `tau_m_ms > 0`, `dt_ms > 0` guards | Hamm `E1` | `pytest tests/test_ephaptic_unified_0512.py tests/test_hdp_rules_ephaptic.py` (`broad` `9,418` pass) | Executed (`E1` Pick A) | **0 -> 4** |
| **`A02`** | 4 | Uniform 1-step post-reset `HDPRuleContext`, Izhikevich 4 closures, `b_init==aux_init`, docstring fix | Hamm `E2` | `pytest tests/test_hdp_rules_ephaptic.py tests/test_hdp_discrete_map_dt.py` (`10` pass) | Executed (`E2` Pick A) | **0 -> 4** |
| **`A03`** | 1 | `"ephaptic_field"` unambiguous operator docs/alias (`T-98`/`R13`) + `normalize="row"` | Hamm `E3` | `pytest tests/test_hdp_rules_ephaptic.py tests/test_public_docs_hygiene.py` | Executed (`E3` Pick A) | **0 -> 1** |
| **`A04`** | 5 | AdEx `drive_bias` (`I=C_pF*b`), `source_feedback` split, `Model.simulate()` 10-item refusal matrix | Hamm `E4`, `E5` | `pytest tests/test_ephaptic_unified_0512.py tests/test_adex_route.py` (`_last_hdp_diag` parity) | Executed (`E4`/`E5` Pick A) | **0 -> 5** |
| **`A05`** | 2 | $O(\Delta t)$ continuous convergence test & CPU bitwise disabled parity across LIF/Izhikevich/AdEx | `A01–A04` | `pytest tests/test_ephaptic_unified_0512.py` (`9` pass) + `broad` (`0` fail) | Executed (`A05`) | **0 -> 2** |
| **`A06`** | 2 | `T-94` (`12D`): sign & score R20/R21 shared-variability/decoding prereg under post-`E1`/`E2` contract | Hamm `S1`, `A01–A04` | Signed R20/R21 prereg + JSON/test verdicts on CPU/GPU | Do not score prior to `E1`/`E2` alignment | 0 -> 0 |
| **`A07`** | 2 | `T-R28` local non-blocked fidelity checks (jitter scaling, C4 panel, C6 laminar Brian2/Jaxley baselines) | None | Per-item committed test/receipt rows (non-Mac items) | Missing external baseline -> keep scoped | 0 -> 0 |
| **`B01`** | 2 | Live RTX A4000 `ead48e54` `8,953`-test sweep & `15 R-RESIDUAL_HF` triage | None | `v0512/gpu_qualification_audit.md` + `/mnt/f/warehouse/jaxfne/gpu_0512_baseline/` (`SHA256SUMS.txt`) | Audited (`B-2026-12-03-3`) | **2 -> 2** |
| **`B02`** | 3 | Recursive Higham componentwise bounds + empirical `L_v=4.697` Izhikevich demarcation | None | `bound_probe_v2.json` + `v0512/gpu_qualification_audit.md` | Audited (`B-2026-12-03-3`) | **3 -> 3** |
| **`B03`** | 3 | XLA-valid `R-CODEGEN`, traced-`dt` `R-FOLD`, and `diagnostics.py` `_finite_flag` OOM fixes | Hamm `G2` | `JAX_PLATFORMS=cuda` `HF` rerun of all 15 residual nodeids (`R-RESIDUAL_HF -> 0` unexpected fails) | Two failed CUDA fixes -> new hypothesis (`decisions.md` #6) | 0 -> 0 |
| **`B04`** | 3 | `G1` live bound enforcement + `G3` `n >= 30` multi-seed TOST/McNemar test closing `O-GPU (4)` | Hamm `G1`, `G3` | GPU statistical suite passes without lowering CPU `recorded_on("cpu")` pins | Low-power test or blanket widening -> rejected | 0 -> 0 |
| **`B05`** | 4 | `task-b2gpu`: execute all `132` GPU cells (`b2_0510/grid/plan.json`) in matched regimes `D` & `HI`/`HF` | `B03`, `B04`, `G4` | `--check-manifest` shows `0` missing GPU cells + 3 purchase-gate branches stated | Unexplained VRAM OOM or unpinned regime mixing -> stop | 0 -> 0 |
| **`C01`** | 3 | CPU vs GPU compile, warm exec, host transfer, `record_v=False` & `gpu_D.xml` `G03` Pareto baseline | None (Audit B4) | `v0512/perf_gdss_baseline.md` + `/mnt/f/warehouse/jaxfne/v0512_campaign/perf_gdss_baseline_236ef997.json` | Audited in Block `B-2026-12-03-4` | **0 -> 3** |
| **`C02`** | 4 | Resolve `(1,16,1000,500)` re-compilation guard alert (`validation.py:1411`) & cut redundant XLA compiles | None | Guard invariant `N_compile <= 1` passes + measured before/after GDSS JSON receipt | Semantic change to caching/RNG -> stop | **0 -> 4** |
| **`C03`** | 4 | Eliminate `_finite_flag` `34.11 GiB` VRAM OOM & optimize `spikes`-only probe allocation/xfer | None | `v040_continuous_omission_oddball.ipynb` passes on RTX A4000 `16 GB` + measured VRAM/time delta | Probe schema break -> stop | **0 -> 3** *(1 left: probe xfer)* |
| **`C04`** | 4 | `T-F5-tune`: `Model.tune` candidate batching parity (`CANDIDATE_BATCH_STATUS` vs serial + `R39` grads) | None | Batched vs serial + seed/order-dependence + gradient parity tests pass (`0` fail) | Batch vs serial drift -> keep `serial_only` & stop | 0 -> 0 |
| **`D01`** | 4 | `P-055` `run_tuning.py:230-233` group-ID fix, 4-mode test, 16-file `test7` core rerun, non-writer closure | None (`B5` done) | Committed fix + `pytest` + 16/16 `test7` receipt + non-writer `ACCEPT` -> archive `P-055` | Any residual spike diff across 16 files -> halt closure | **0 -> 4** |
| **`D02`** | 3 | `P-053` sparse-STDP discriminator tests (`F1–F4`, seeds `0..1`, `rtol=1e-12`, `+0.4%` control) + closure | None (`B5` done) | Committed extension to `test_p053_sparse_fixture.py` + non-writer `ACCEPT` -> archive `P-053` | Any case fails `1e-12` or zero engagement -> investigate | **0 -> 3** |
| **`D03`** | 2 | `P-052` held-out surrogate training prereg (`S3`, signed) + multi-seed evaluation vs hard-spike & shuffled null | Hamm `S3` | Signed prereg + warehouse score JSON + negative/positive disposition in `ISSUE_LOG.md` | Divergent gradients / fails beat baseline -> log negative | 0 -> 0 |
| **`D04`** | 1 | `T-90` / `P-056` deep kernel-LFP causal sweep (`iSTDP-off` vs fixed weights) | Hamm `S2` (`S08`) | Column smoke + 5-seed baseline + single-variable interventions per `p056_diagnostic_spec_v1.md` | Smoke fails budget/sanity -> stop | 0 -> 0 |
| **`E01`** | 3 | Consolidate `E01` duplicates (Optax soft-rate, edge-recurrent Izhikevich, seed-batch, `delay_steps`, `is_real_scalar`) | `A01–A04` (step order) | Shared helpers + before/after LOC delta + full CPU broad pass (`0` trajectory drift) | Any trajectory/RNG diff -> revert & isolate | 0 -> 0 |
| **`E02`** | 2 | Exhaustive `dataclasses.fields` consumption gates (`Configuration`, `NeuronalTensor`), `x64_enabled` & `prev_spikes` | None | `test_consumption_gate_055.py` generalized + all families parametrized PASS | Missing active consumer -> log `E02` defect | 0 -> 0 |
| **`E03`** | 2 | Reconcile `dt_ms` (`0.05` vs `0.1`), `jit`, conflicting legacy alias refusal, `runtime=` inheritance | Hamm review if breaking | Targeted config/runtime tests PASS + documented migration | Silent default change on public API -> ask Hamm | 0 -> 0 |
| **`E04`** | 2 | Standardize `E04` `field/value/fix` error diagnostics (`fact_stack.md:64`) & unknown-optimizer check | None | Targeted refusal message tests PASS | Changing valid-input behavior -> stop | 0 -> 0 |
| **`E05`** | 1 | Disposition of unreferenced shims (`GLIFEmitter` pointer, experimental stubs; `pynwb_compat.py` owner-gated) | Hamm for `pynwb_compat` | Dead internal stubs pruned cleanly; `pynwb_compat.py` preserved if unruled | Any external/test caller found -> keep | 0 -> 0 |
| **`F01`** | 2 | Land approved `T-AI-DOC` (`S4`) positioning in `README.md` and `docs/reference/project/scope_and_status.md` | Hamm `S4` | `test_agent_context_hygiene.py`, `test_public_docs_hygiene.py`, `mkdocs build --strict` PASS | Scope/claim drift beyond `F01` -> stop | 0 -> 0 |
| **`F02`** | 2 | Fix `F02` API docs parity (`core.md`, `runtime.md`, `emitters.md`, `tune_handles`, `SurrogateConfig`) | `E01–E05` final APIs | `mkdocs build --strict` + automated API doc symbol check PASS | Undocumented public symbol or nonexistent skill ref | 0 -> 0 |
| **`F03`** | 2 | Add `F03` unit & equation tables (Izhikevich class-1 `VIP`/`I`, AdEx/LIF/HH/Rate, `SurrogateConfig.beta`) | None | Verified equations vs emitter source + `mkdocs --strict` PASS | Equation mismatch vs source -> fix docs or file bug | 0 -> 0 |
| **`F04`** | 2 | Repair `docs/tutorials/index.md:89` dead `tutorials/` path & distinguish legacy vs `NeuronalTensor` examples | None | Link checker + `mkdocs --strict` + example import test PASS | Deleting referenced legacy example -> preserve & label | 0 -> 0 |
| **`F05`** | 2 | Document `F05` GPU crossover, `bfloat16` semantics, surrogate norm growth, & `faq.md` troubleshooting | `B01–B05`, `C01–C03` | `mkdocs --strict` + `test_public_docs_hygiene.py` PASS | Unsupported performance claim -> reject | 0 -> 0 |
| **`G01`** | 2 | Sync `jaxfne-{core,model,network,workflow,release}` canonical `SKILL.md`s + remove `0.4.25` literal | None (`B5` done) | `scripts/harness/sync_skills.py --check` + `check_agent_refs.py` PASS + non-writer check | Grammar mismatch vs `AGENTS.md` -> stop | **0 -> 2** |
| **`G02`** | 2 | Add automated tests for workflow skill coverage, canonical grammar parity & zero stale release literals | `G01` | `pytest tests/test_sync_skills_check.py tests/test_agent_context_hygiene.py` PASS | False negative on planted drift -> fail test | **0 -> 2** |
| **`G03`** | 3 | Test-suite GDSS: rebalance top-5% (`72.29%`) suite tail (Étude #4/#7, `test_emitters_hh`, duration xdist shard) | None | Measured before/after JUnit XML wall/sum delta on same host + `0` skipped coverage | Dropped/narrowed assertions -> reject | **0 -> 1** *(2 left: Étude #4/#7 & XML tail)* |
| **`G04`** | 2 | Reusable GDSS before/after telemetry receipt script + clean manifest tracking | `C01`, `G03` | `SHA256SUMS.txt` verified in warehouse + reproducible receipt JSON | Unmeasured claim -> reject | 0 -> 0 |
| **`G05`** | 1 | Compress duplicate rule prose across `17` skills where `fact_stack.md`/`AGENTS.md` owns the invariant | `G01` | Before/after line/byte count measured (`< 670` lines / `< 28,606` B) + `sync_skills.py --check` | Lost operational constraint -> restore | **0 -> 1** |
| **`H01`** | 4 | Exact-SHA local `broad` + `rc` gates + hosted `release_ci.yml` (`3.11`/`3.15`) + live GPU + integrity/tree gates | `A–G`, `R1`, `R6` | Every qualifying gate exits `0` on final `0.5.12` candidate SHA | Any failing gate or missing platform receipt | 0 -> 0 |
| **`H02`** | 2 | Version `0.5.12` sync, changelog assembly & `release_body.py --tag v0.5.12 --check` | `A–G` candidate | `test_docs_version_alignment.py` + `release_body.py --check` PASS | Stale version literal -> fail | 0 -> 0 |
| **`H03`** | 2 | Alternating Checkpoint 2 dual-model reviews (`Sonnet` critic / `Neon` auditor) + `SHA256SUMS.txt` | `R2`, `R7` | `NON-BLOCKING`/`ACCEPT` + `sha256sum -c` PASS on warehouse receipts | Any blocking finding -> fix & requalify | 0 -> 0 |
| **`H04`** | 2 | Parallel `task-pbtransfer` verification (`HNXJ/jomission`) + Stage B owner-gated release readiness (`R8`) | Remote `HNXJ/jomission`, `R8` | Remote merge confirmed (or rows kept intact) + exact-SHA owner packet (`no auth` yet) | Unmerged rows dropped or unapproved push -> halt | 0 -> 0 |

---

## 4. Ready vs Owner-Gated Execution DAG (Immediate Next Block `B-2026-12-03-5`)

1. **Ready Autonomous Work (Zero Owner Block — Queued for `B-2026-12-03-5`):**
   - **Priority 1 (`D01` `P-055` + `D02` `P-053`):** Land 1-line `run_tuning.py:233` disjoint-singleton fix (`groups[ns:] = ns + nc + ns + np.arange(nc, dtype=np.int64)`), commit 4-mode + `135/0/0/0.npz` regression tests and `F1–F4` `P-053` discriminator tests, run full 16-file `test7` core rerun, obtain independent non-writer `ACCEPT`, then move `P-053` and `P-055` to a closed issue batch.
   - **Priority 2 (`G01`/`G02`/`G05` Harness GDSS):** Fix `jaxfne-core` grammar, `jaxfne-workflow` completeness, `jaxfne-model`/`jaxfne-network` drift, stale `0.4.25` literal, prune duplicated rule prose, add automated regression tests in `test_sync_skills_check.py`.
   - **Priority 3 (`C02`–`C04` & `G03` Perf/GDSS):** Fix `(1, 16, 1000, 500)` re-compile anomaly (`validation.py:1411`), prototype `_finite_flag` OOM fix (`diagnostics.py:19-30` — also feeds `B03`), profile & rebalance `gpu_D.xml` top-5% test tail (`72.29%` runtime), advance `T-F5-tune` candidate batching equivalence.
   - **Priority 4 (`E01`/`E02`/`E04` Non-Breaking Refactor + `F02–F05` Docs + `A07` `T-R28`):** Extract duplicated Optax/Izhikevich/seed-batch/delay helpers cleanly, expand `dataclasses.fields` gates, standardize `field/value/fix` refusals, and fix non-`S4` doc parity (`core.md`, `runtime.md`, `emitters.md`, `tutorials/index.md`).

2. **Owner-Gated Work (Awaiting Hamm's Rulings in `artifacts/release/v0_5_12_owner_decision_packet.md`):**
   - **`S0`**: Ratify expanded `A–H` (`20/15/15/10/10/10/10/10 = 100`) + `R1–R8` campaign plan & moved-forward scope (`P-052`, `T-AI-DOC`).
   - **`E1–E5`**: Unlock `Package A` (`task-ephaptic` implementation) and subsequently **`S1`** (`A06` / `T-94` R20/R21 prereg).
   - **`G1–G4`**: Unlock `B03` (`R-CODEGEN`/`R-FOLD` bounds/scoping), `B04` (`O-GPU (4)` TOST/McNemar), and `B05` (`task-b2gpu` `132` GPU cells).
   - **`S2` (`T-90` / `P-056` `S08`)**, **`S3` (`P-052` prereg signature)**, **`S4` (`T-AI-DOC` `(b)` public wording)**, **`pynwb_compat.py` disposition** (`fact_stack.md:43`), and **`R8` Stage B Gate 5 release authorization** (held until all `R1–R7` close).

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
  "item_id": "C02 | C03 | C04 | G03 | G05",
  "sha": "<40-char HEAD>",
  "backend": "cpu | cuda:0",
  "metric": "<compile_s | warm_exec_s | peak_vram_mb | suite_wall_s | skill_bytes>",
  "before_val": 0.0,
  "after_val": 0.0,
  "delta_pct": 0.0,
  "command": "<exact reproducible CLI>",
  "guard_passed": true,
  "reviewer_verdict": "ACCEPT"
}
```

**Estimated compute budget (`0.5.12` remaining):** CPU broad gates (`2x` full clone runs @ `~10–12 min` each) + RTX A4000 residual/statistical/OOM verification (`~15 min`) + `task-b2gpu` `132` GPU cells across `D` & `HI`/`HF` (`~45–90 min`, checkpointed) + `P-055` 16-file `test7` core rerun (`~5–10 min` CPU) + `T-94`/`P-052`/`T-90` protocol runs (`~15–25 min` bounded).
