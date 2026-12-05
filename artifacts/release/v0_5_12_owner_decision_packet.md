# JaxFNE 0.5.12 — Consolidated Owner-Decision Packet

Prepared after `v0.5.11` publication (`b6af88d5` / `main` `f76c9e00`), updated under Block `B-2026-12-03-4` (`dev@236ef997`, `8/100`), Block `B-2026-12-03-5` (`e807d23e`, `28/100`), Block `B-2026-12-03-6` (`ea30f677`, `44/100`), Block `B-2026-12-03-7` (`f3079b39`, `53/100`), Block `B-2026-12-03-8` (`0a2f0438`, `71/100`), and Block `B-2026-12-03-9` (**`89/100`** verified at `963d84fd`: `D03` `P-052` horizon-bounded disposition + `Regime HI` spotcheck, `A06` `T-94` R20/R21 v2 controls, `A07` `T-R28` local fidelity + Brian2/Jaxley baselines, `E03`/`E05`, `F02–F05` docs parity, `G03` bounded profile, and Sonnet + Neon + `research` `ACCEPT`). Remaining owner-reserved items: **`S2`** (`T-90`/`P-056` `S08`), **`E5-NWB`** (`pynwb_compat.py`), **`G4-REC`** (`B05` `132 D + 26 HF + 3 HI`), and **`R8`** Stage B release actions (`main`, tag, Release, PyPI). **No release authorization is requested or implied for `0.5.12`.**

Supporting campaign & technical specs (`artifacts/programme/design/plans/v0512/`):
- [campaign_0512_plan.md](file:///mnt/e/repos/jaxfne/artifacts/programme/design/plans/v0512/campaign_0512_plan.md) (reconciled `A–H`: `20/15/15/10/10/10/10/10 = 100`, `25%` perf+GDSS, Hard Gates `R1–R8`, ready vs owner-gated DAG)
- [ephaptic_unified_contract.md](file:///mnt/e/repos/jaxfne/artifacts/programme/design/plans/v0512/ephaptic_unified_contract.md) (all 9 registered rules audited; LIF/Izhikevich/AdEx derivations, 10-item `E5` refusal matrix & affected tests)
- [gpu_qualification_audit.md](file:///mnt/e/repos/jaxfne/artifacts/programme/design/plans/v0512/gpu_qualification_audit.md) (live RTX A4000 `ead48e54` `8,953`-test sweep: `104` genuine GPU failures classified + true recursive Higham bounds in `bound_probe_v2.json`)
- [issues_p052_p053_p055_audit.md](file:///mnt/e/repos/jaxfne/artifacts/programme/design/plans/v0512/issues_p052_p053_p055_audit.md) (`P-055` `run_tuning.py:230-233` group-ID collision counterfactual proof, `P-053` `10/10` `NOT_REPRODUCED`, unsigned `P-052` prereg draft `S3`)
- [perf_gdss_baseline.md](file:///mnt/e/repos/jaxfne/artifacts/programme/design/plans/v0512/perf_gdss_baseline.md) (`C01`/`C03` CPU vs RTX A4000 compile/warm/xfer/VRAM + `gpu_D.xml` top-5% `72.29%` Pareto baseline)
- [arch_docs_skills_audit.md](file:///mnt/e/repos/jaxfne/artifacts/programme/design/plans/v0512/arch_docs_skills_audit.md) (`E01–E05` consolidation backlog, `T-AI-DOC` `S4` draft + `F02–F05` parity, `17`-skill `G01–G05` audit)

---

## 1. Boundary, Non-Blocked Findings (`B-2026-12-03-4`) & Campaign Ratification (`S0`)

- **`P-055` (`ISSUE_LOG.md`):** Preserved as **`REJECT`** in `B-2026-12-03-4` (`run_tuning.py` untouched). Replay & in-memory counterfactual on `135/0/0/0.npz` (`p055_replay_135_0_0_0.json`) proved the exact root cause is a singleton group-ID collision at `run_tuning.py:230-233` (`groups[797]==groups[5981]==7133`), not `exp()` ULP drift; fixing line `233` in memory yields `100%` spike parity (`138` simple, `2,537` complex to `160000 us`). Committed fix + 4-mode/`135/0/0/0.npz` test + 16-file `test7` rerun + non-writer `ACCEPT` execute in `B-2026-12-03-5` before archiving `P-055`.
- **`P-053` (`10/10` `NOT_REPRODUCED`):** All `4` remaining sparse factors (`F1_event_order_A/B`, `F2_repeated_addresses`, `F3_timestamp_ties`, `F4_zero_vs_epsilon` $\times$ seeds `0, 1`) match `PCLEventRef` (`max_ws_rel = 9.5729e-16`, `max_wc_rel = 1.3852e-15`, `all_spikes_equal=true`, `+0.4%` planted defect `all_ctrl_detected=true`); committed regression tests + closure queued for `B-2026-12-03-5`.
- **`C01` / `G03` / `E01–E05` / `G01–G05` ready groundwork:** Autonomous `B-2026-12-03-5` also handles `G01`/`G02`/`G05` skill alignment (`jaxfne-core`, `jaxfne-workflow`, `0.4.25`), `C02` `(1,16,1000,500)` re-compile guard fix (`validation.py:1411`), `C03` `_finite_flag` OOM fix (`diagnostics.py:19-30`), `G03` suite Pareto sharding, `E01`/`E02`/`E04` non-breaking consolidation, and `F02–F05` docs parity.
- **`0.5.13` deferrals & `task-pbtransfer` (`11H`):** `Cut 2` (`AT-10-N20` HTML), `task-reviewfu (b),(f)`, `11C`, `11G` arXiv mechanics stay in `0.5.13`. `task-pbtransfer` (`HNXJ/jomission` remote `dev@6aab7f4e`) stays decoupled; all `25` rows and `O-1..O-4, O-6, O-8, O-9` remain verbatim until verified merged.
- **Dual-model alternation:** Checkpoint 1 (`B-2026-12-03-3`) uses **Neon** adversarial / **Sonnet** evidence; Checkpoint 2 (`0.5.12` closeout) alternates **Sonnet** adversarial / **Neon** evidence.

| ID | Question | Options (Ranked) | Pick & Consequences |
|---|---|---|---|
| **S0** | Ratify expanded `0.5.12` `A–H` (`20/15/15/10/10/10/10/10 = 100`, `25%` perf+GDSS) + Hard Gates `R1–R8`, moving `T-AI-DOC` (`F01`/`S4`) & `P-052` (`D03`/`S3`) into `0.5.12` | **(A — Recommended)** Ratify `v0512/campaign_0512_plan.md` (`A–H` + binary `R1–R8`, preserving all `12A–12E`/`0.5.13`/`P-055 REJECT` obligations verbatim; current verified baseline `8/100` once `B-2026-12-03-4` passes audit).<br>**(B)** Keep `0.5.12` restricted to `12A–12E` (`70`) + `Gates 1–5` (`30`) and defer `C`/`E`/`F`/`G`/`P-052`/`T-AI-DOC`. | **Pick A.** Preserves `100%` of `12A–12E` while capturing verified non-blocked fixes (`P-055`, `P-053`, OOM, compile cuts, docs/skills GDSS) behind non-compensable `R1–R8`. |

---

## 2. `task-ephaptic` Rulings (`P0` — `E1` to `E5`)

| ID | Question | Options (Ranked) | Pick & Consequences |
|---|---|---|---|
| **E1** | `drive_bias` unit & LIF injection (`emitters_lif.py`) | **(A — Recommended)** Standardize `drive_bias` to $\mathrm{mV}/\mathrm{ms}$ ($\alpha$ in $\mathrm{ms}^{-1}$) and inject precomputed scan-hoisted $\Delta V_b = -\tau_m \mathrm{expm1}(-\Delta t/\tau_m) b$ in `simulate_lif_edge`, enforcing finite positive non-bool $\tau_m > 0$ & `dt_ms > 0` across all LIF entry points (`make_lif_params`, `lif_network_params_from_labels`, `apply_lif_triple_param_overrides`, `simulate_lif_edge`, `lif_step`, `_cascade_step`) with `TracerArrayConversionError` JIT safety.<br>**(B)** Keep LIF Euler $b \cdot \Delta t$ (diverges from continuous equilibrium $V_\infty = \tau_m b$ at finite $\Delta t / \tau_m$). | **Pick A.** Ensures exact steady-state $V_\infty = \tau_m b$ and cross-family unit identity with ZERO `tau_m <= 0` / `+inf` NaNs or new GPU `expm1` `R-FOLD` sites. Changes LIF `ephaptic_field` trajectory at fixed $\alpha$; disabled/zero-$\alpha$ runs stay CPU-bitwise identical. |
| **E2** | Causal feedback lag (`_hdp_registrable_kernel.py`) | **(A — Recommended)** Advance `_apply_rule` after `(v_reset, u_reset)` across all 4 Izhikevich scan closures (`step`, `step_forced`, `step_delayed`, `step_delayed_forced`), freeze `HDPRuleContext` docstring to post-step/post-reset `(V, u)`, require `b_init == aux_init`, and fix misleading superposition text in `hdp_rules_ephaptic.py:29-32`.<br>**(B)** Keep Izhikevich at 2-step lag. | **Pick A.** Audit proves `ephaptic_field` (`hdp_rules_ephaptic.py:108`) is the **only** rule reading `ctx.v` (`0` rules read `ctx.u`), so 0 other rules change. Updates Izhikevich R19 replay fixture `Phi[2:]` -> `Phi[1:]`. |
| **E3** | Naming & kernel normalization (`solmind_0510_plan.md:216`) | **(A — Recommended)** Retain `"ephaptic_field"` as compatibility registry name with unambiguous *"distance-weighted lateral voltage coupling"* docs/errors (`R13`), add explicit alias if desired, and keep `normalize="row"` default in `ephaptic_kernel`.<br>**(B)** Hard-rename `"ephaptic_field"` (breaks callers) or flip default to `"none"`. | **Pick A.** Satisfies theory-scope honesty (`11D` / `T-98`) without unnecessary public-API breakage; preserves `ephaptic_kernel` row-sum invariance. |
| **E4** | AdEx `drive_bias` activation & `source_feedback` separation | **(A — Recommended)** Admit `"drive_bias"` in `FAMILY_THETA_SUPPORT["adex"]`, inject $I_{\mathrm{bias,pA}} = C_{\mathrm{pF}} \odot b_{\mathrm{mV/ms}}$ in `simulate_adex_hdp_registered` (with unconditional `TracerArrayConversionError`-guarded `C_pF > 0` validation, `ref > 0` clamp, `brian2` 1-step lag note, and aligned `_last_hdp_diag` `b_final`/`aux_final`), and keep completely distinct from `Simulation.source_feedback` (`Signals.q`).<br>**(B)** Keep AdEx `drive_bias` refused. | **Pick A.** Exact unit identity $1\ \mathrm{pF} \cdot 1\ \mathrm{mV}/\mathrm{ms} = 1\ \mathrm{pA}$ proves $C_m$-invariance; `source_feedback` stays untouched and mutually exclusive with enabled HDP (`emitters_adex.py:2184`). |
| **E5** | AdEx `Model.simulate()` HDP wiring, refusal matrix & legacy pins | **(A — Recommended)** Route registered HDP (`enable_hdp` / `hdp_params` / `hdp_rule`) through `_construct_adex.py` & `Model.simulate()` (`_simulate_adex`), enforcing a fail-closed 10-item refusal matrix (`event` delivery, `edge0`, `extm`, `ext_target_groups`, `same_step=True`, `silence`/`replace`/`edge_gain`, `source_feedback`, `with_hdp_initial_state`, `P-069` unrealized `hdp_params` via `_ADEX_HDP_CONSUMED_KEYS`, and `simulate_adex_seed_batch` with HDP), aligning `_last_hdp_diag` across all 3 families, and updating legacy unit/lag/refusal pins.<br>**(B)** Keep `Model.simulate()` AdEx HDP refused and expose only kernel API. | **Pick A.** Delivers end-to-end public-API parity (`Model.simulate()`) with zero `enable_hdp=False` behavioral drift, strict `P-069` enforcement, and cleans stale `P-069` xfail comment (`tests/test_hdp_rules_ephaptic.py:346`). |

---

## 3. GPU Qualification Rulings (`P0` `task-gpunondet`, `O-GPU`, `P1` `task-b2gpu` — `G1` to `G4`)

Live RTX A4000 full pytest at `ead48e54`: `8,953` collected, `8,767 passed`, `76 skipped`, **`104` genuine GPU failures** (`58` `R-SCATTER`, `20` `R-TF32`, `11` `R-EITHER_OR_FLAKE` passing `HF`, `15` `R-RESIDUAL_HF`) + `6` clone `PYTHONPATH` setup items (`0` failed on CPU).

| ID | Question | Options (Ranked) | Pick & Consequences |
|---|---|---|---|
| **G1** | Live bound check for `21` `recorded_on("cpu")` pins | **(A — Recommended)** Keep CPU pins as CPU-backend ground truth, fix the 5 formula omissions in `live_check_bound.md` (affine $\gamma_n$, AdEx $g_L \Delta t/C_{\mathrm{pF}}$ + `expf` + bilinear $g(E_r-V)$ + $e_w$ + $\Delta_T=0$, LIF scale/`expf`, Izhikevich per-cell `v_lin` + reset $u$ rounding + 4-term `I`, shared CPU noise), and gate GPU bound replacement strictly on **`bound_holds && spikes_equal && margin_holds && falsifier_rejected`**. `bound_probe_v2.json` passes all 5 checks (`bound_holds=true`, ratios `0.0031–0.2034`), passes `margin_holds=true` on LIF (`+6.34e-3 mV`), AdEx (`+1.58e-2 mV`, `+0.5 pA` falsifier rejected), and subthreshold Izhikevich (`+91.58 mV`), while proving depolarized spiking Izhikevich hits `L_v=4.697` (`margin_holds=false` at step `42`, `12.863 mV` worst-case bound) — so `margin_holds=false` spiking fixtures & chaotic `canary` chains remain `recorded_on("cpu")` + GPU statistical checks.<br>**(B)** Mark all GPU differences skipped/ignored without live cross-backend check. | **Pick A.** Preserves strict physical falsifiability (`margin_holds` empirically separates certifiable bounded-gain regimes from compounding quadratic spiking regimes without blanket relaxation). |
| **G2** | `15` `R-RESIDUAL_HF` tests (`R-FOLD`, `R-CODEGEN`, `R-COND`, `R-CPU-ONLY`, `R-OOM`) | **(A — Recommended)** Fix each by XLA-valid root cause: (i) `R-CODEGEN` (`optim/core.py:95`): dispatch identical compiled kernel on baseline vs linear-only OR CPU bitwise pin + 2-ULP Higham FMA bound on GPU (not `lax.mul`/`add`, which XLA still contracts to `fma.rn.f32`); (ii) `R-FOLD` (`hdp_rule.py:547` inside `lax.scan` with traced `dt` from `_hdp_registrable_kernel.py:160`, plus `emitters.py:1616,3763`): precompute concrete host-folded `decay` before `jnp.asarray` outside `lax.scan` (no `TracerArrayConversionError` fallback), measuring CPU pin churn first; (iii) `R-CPU-ONLY` & `R-OOM`: scope the 2 CPU-backend guards explicitly and fix `_finite_flag` in `jaxfne/fields/diagnostics.py:19-30` (chunked / host-side reduction on large concrete arrays, preserving `jit`/`vmap`) to eliminate the `34.11 GiB` continuous-array VRAM OOM; (iv) pin `cable_filter_transfer` to physical error tolerance + CPU hash.<br>**(B)** Flip global `--xla_gpu_deterministic_ops=true` + `x64` everywhere (~3x–10x slowdown). | **Pick A.** Eliminates real user VRAM OOMs and HF parity defects cleanly while keeping default GPU execution unthrottled and scientifically honest. |
| **G3** | `O-GPU (4)` Izh2003 & chaotic rate pins | **(A — Recommended)** Scope single-seed `rtol=1e-12` / `atol=1e-3` CPU trajectory pins (`test_izh2003_core_path`, `test_atlas_at10_n20_055`, `test_hdp_population_restoring`) to `recorded_on("cpu")` AND pair with a pre-declared multi-seed GPU statistical equivalence test ($n_{\mathrm{seeds}} \ge 30$, or `80` matching `O-GPU (4)`): TOST / paired bootstrap 95% CI on mean rate/metric shift $|\mu_{\mathrm{gpu}} - \mu_{\mathrm{cpu}}| < 0.25\,\sigma_{\mathrm{seed}}$ and variance ratio CI, plus two-sided binomial/McNemar symmetry test on `N3`/verdict flips ($\alpha = 0.05$).<br>**(B)** Accept single-seed mismatches without formal equivalence bounds or widen pins blindly. | **Pick A.** Closes `O-GPU (4)` with a strictly falsifiable distributional protocol that cannot pass via low-power small-$n$ tests while preserving single-seed determinism on CPU. |
| **G4** | `task-b2gpu` execution regime (`132` GPU cells, `PREREG_B1_0510.md`) | **(A — Recommended)** Forbid mixing Regime `D` speed with `HF` accuracy. Execute all `132` GPU benchmark cells under matched regimes: Regime `D` (`JAX_DEFAULT_MATMUL_PRECISION` unset, `XLA_FLAGS` deterministic off — TF32 baseline) AND `HI`/`HF` (`JAX_DEFAULT_MATMUL_PRECISION=highest`, deterministic ops off/on), reporting paired `(wall-time, peak VRAM, CPU-vs-GPU drift)` per regime.<br>**(B)** Run `132` cells under `HF` only (~2.8x slower wall time). | **Pick A.** Evaluates all 3 preregistered purchase-gate branches honestly in matched regimes once `task-gpunondet` prerequisites (`G1–G3`) close. |

---

## 4. Scientific Protocols, `P-052` Prereg & `T-AI-DOC` Draft (`S1` to `S4`)

- **`S1` (`T-94` R20/R21 preregistration, `11D` / `S17`):** Sign prospective preregistration (`R20` shared variability, `R21` neural decoding under endogenous vs frozen exogenous feedback) using the **post-`E1`/`E2` unified `mV/ms` + 1-step lag contract**, rather than freezing R20/R21 on pre-fix LIF/Izhikevich units (noting Izhikevich `source_proxy` includes `drive_bias` via `current_native`). *(Pick A: approve draft preregistration after `task-ephaptic` lands.)*
- **`S2` (`T-90` / `P-056` deep-layer kernel LFP power, `11E` / `S08`):** Supply frozen `S08` column inputs declared in `artifacts/programme/design/capabilities/p056_diagnostic_spec_v1.md` (`Billeh -> Hagen` population map, per-class `N`, baseline connection weights & depth placements per `p056_diagnostic_spec_v1.md:58`, external drives, and deep-power ratio threshold `R_l`) so the `iSTDP-off` vs fixed-weight causal discrimination run can execute.
- **`S3` (`P-052` held-out surrogate-gradient training preregistration, `O-85` / `R58`):** Sign [issues_p052_p053_p055_audit.md §3](file:///mnt/e/repos/jaxfne/artifacts/programme/design/plans/v0512/issues_p052_p053_p055_audit.md) (`SurrogateConfig("sigmoid_beta", beta)` with `beta in {1.0, 5.0, 10.0}` per mV, global-norm clip `1.0e3` vs hard-spike Adam, frozen baseline & shuffled-target null on `N=100` E/PV held-out rate & temporal tasks across `T in {250, 500, 1000}`, `n=10` fixed seeds, paired Wilcoxon/bootstrap CI, zero post-hoc retuning; record negative/bounded outcome if surrogate fails to outperform hard-spike or diverges at `T=1000`). *(Pick A: sign `S3` to score in `0.5.12` `D03`; Pick B: defer `P-052` back to `0.5.14`.)*
- **`S4` (`T-AI-DOC` `(b)` public positioning draft, `arch_docs_skills_audit.md` §2.1):** Approve landing exact drafted text in `README.md:14-25` and `docs/reference/project/scope_and_status.md` (`F01`), keeping `JDNA` reduction & source-field semantics, tested chain (`assumptions & units -> simulate -> spikes/population/field proxies -> comparison, uncertainty & residuals -> constrained revision`), explicit disclaimer of no empirical self-validation or autonomous research agent, external `Jomission` note, and zero internal agent governance (`test_agent_context_hygiene.py`). *(Pick A: approve exact `S4` draft; Pick B: supply edits or defer to `0.5.13`.)*

---

## 5. Verification Receipts & Dual-Model Audit Trail

Warehouse SHA-256 manifests: `/mnt/f/warehouse/jaxfne/gpu_0512_baseline/SHA256SUMS.txt` (`B-2026-12-03-3`) and `/mnt/f/warehouse/jaxfne/v0512_campaign/SHA256SUMS.txt` (`B-2026-12-03-4`, verified via `sha256sum -c`).
- **Neon** (adversarial mathematical, numerical & architectural review — `/mnt/f/warehouse/jaxfne/gpu_0512_baseline/neon_0512_review.md`): Initial `VERDICT: BLOCKING` identified 3 critical defects (`B1` naive non-recursive Higham bounds & missing shared-noise Izhikevich probe; `B2` 7+ incompatible `ADEX_CONSUMED` features & missing `P-069` guard in `E5`; `B3` invalid `jax.lax.mul` FMA & traced `dt` `R-FOLD` mechanisms) plus `S1–S4` & `N1–N3`. **All resolved cleanly prior to owner handoff:** `bound_probe_v2.json` verified on live RTX A4000 (confirming `B1` depolarized `L_v=4.697` margin growth); 10-item fail-closed `E5` refusal matrix, LIF scan-hoisted `expm1` & `tau_m`/`dt` guards, `_last_hdp_diag` schema alignment, XLA-valid `G2` (`diagnostics.py:19-30`), pre-declared `G3` TOST/McNemar test, and matched-regime `G4` incorporated across the contract, GPU audit, and this packet.
- **Sonnet** (independent evidence evaluation — `/mnt/f/warehouse/jaxfne/gpu_0512_baseline/sonnet_0512_review.md`): Initial `VERDICT: REVISE` identified `HNXJ/jomission` remote `dev@6aab7f4e` (vs local `_jomission_clone_2` `a37f1641`), `76` skip breakdown (`21` CPU-pin + `55` env/artifact), `T-90` / `task-gpunondet` retained lines in `todo_stack.md`, and JSON vs analytical Higham table distinctions. **All resolved cleanly.**
- *(Checkpoint 2 alternates roles: Sonnet takes adversarial closeout criticism and Neon takes independent evidence evaluation once authorized `0.5.12` implementation finishes.)*

---

## 6. Remaining Owner-Reserved Rulings (`B-2026-12-03-9`)

### 6.1 `pynwb_compat.py` Public-API Exposure Audit (`fact_stack.md:43`)

| Surface | Status (`0.5.12`) | Evidence |
|---|---|---|
| Root package (`jaxfne.__all__`) | **Absent & blocked** | `tests/test_public_surface_contract_v0413.py:264-279` (`_UNDECLARED_ROOT_STUBS`), `tests/test_pynwb_compat.py:51-52` |
| Submodule import (`from jaxfne import pynwb_compat`) | **Active** | `jaxfne/pynwb_compat.py:1-97` (`write_nwb`, `read_nwb`) |
| Optional extra (`pip install 'jaxfne[jnwb]'`) | **Documented** | `pyproject.toml:66-68` (Python 3.11 `pynwb>=3.1` fallback) & `docs/reference/references.md:107` |
| Internal / downstream callers | **`0` callers** | `0` imports in `jaxfne/`, `jomission`, `jnwb`; only `tests/test_pynwb_compat.py`, `tests/test_jnwb_view.py:11,374,389`, `tests/test_compare_pytest_junit.py:63` |

| ID | Question | Options (Ranked) | Pick & Consequences |
|---|---|---|---|
| **E5-NWB** | Disposition of `jaxfne/pynwb_compat.py` | **(A — Recommended)** Deprecate in `0.5.12` (emit `DeprecationWarning` pointing to `jnwb` / `jaxfne.jnwb_view`), preserve `[jnwb]` Python 3.11 tests, and remove in `0.6.0`.<br>**(B)** Delete immediately in `0.5.12` (breaks Python 3.11 `[jnwb]` shim & requires updating `pyproject.toml:67`, `references.md:107`, and 3 tests).<br>**(C)** Keep indefinitely. | **Pick A.** Respects semantic versioning on a documented `[jnwb]` submodule shim while signalling `0.6.0` removal cleanly. |

### 6.2 `B05` `HF`/`HI` Coverage Contract Reconciliation (`G4-REC`)

| ID | Question | Options (Ranked) | Pick & Consequences |
|---|---|---|---|
| **G4-REC** | Reconcile `G4` Pick A (`132` GPU cells in `D` + matched `HI`/`HF`) against executed `132 D + 26 HF + 3 HI` (`GPU_B05_SUMMARY.md §5`) | **(A — Recommended)** Accept `132 D + 26 HF + 3 HI` as closing `G4` (deterministic scatter serialization in `HF` causes `5.29x–9.30x` slowdown and `M1_N10000_f64` exceeded `17 min`).<br>**(B)** Also run all `132` cells in fast `Regime HI` (`highest`, default ops, `0.36–0.92 s` warm per cell, `~15 min` incl. compile/startup). | **Pick A.** Preserves exact regime separation without multi-hour `HF` redundancy; Pick B remains bounded (`~15 min` incl. compile) if full `132`-cell `highest`-matmul coverage is desired. |

### 6.3 `S2` (`T-90` / `P-056`) Proposed `S08` Column Parameter Table (**PROPOSED — ZERO RUNS EXECUTED**)

Derived strictly from `jaxfne/billeh2020.py`, `jaxfne/fields/hagen2016_cells.py`, `artifacts/etudes/papers/potjans2014/potjans2014_api.py:59-68`, and `artifacts/programme/design/capabilities/p056_diagnostic_spec_v1.md`:

- **Column scale & population map (`N = 4,000`, Potjans 2014 Table 5 proportions, `total = 77,169`):**

| Hagen Pop (`8`) | Billeh Populations (`17`) | AdEx Class (`E, PV, SOM`) | Proposed `N` (`4,000`) | Soma Layer Midpoint (`um`, `hagen2016_cells.py`) |
|---|---|---|---:|---:|
| `L23E` | `e2` | `E` | `1,072` | `334.4` (`L2/3`: `81.6–587.1`) |
| `L23I` | `i1H`, `i2P`, `i2S`, `i2H` | `PV` (`i2P`), `SOM` (`i1H,i2S,i2H`) | `303` | `334.4` (`i1H` merged into `L2/3I`) |
| `L4E` | `e4` | `E` | `1,136` | `754.7` (`L4`: `587.1–922.2`) |
| `L4I` | `i4P`, `i4S`, `i4H` | `PV` (`i4P`), `SOM` (`i4S,i4H`) | `284` | `754.7` |
| `L5E` | `e5` | `E` | `251` | `1,046.1` (`L5`: `922.2–1,170.0`) |
| `L5I` | `i5P`, `i5S`, `i5H` | `PV` (`i5P`), `SOM` (`i5S,i5H`) | `55` | `1,046.1` |
| `L6E` | `e6` | `E` | `746` | `1,330.9` (`L6`: `1,170.0–1,491.7`) |
| `L6I` | `i6P`, `i6S`, `i6H` | `PV` (`i6P`), `SOM` (`i6S,i6H`) | `153` | `1,330.9` |

- **Synaptic depth placement (`p056_diagnostic_spec_v1.md:58` guard):** Place excitatory `E -> E` apical synapses within `[81.6, 587.1] um` (`L2/3`), basal/somatic `E -> I` and `I -> E/I` within `[layer_lo, min(layer_hi, 1491.7)] um` (explicitly clamping `L6E` below `1491.7 um` to prevent the `7.5%` white-matter overshoot cancellation defect).
- **Proposed baseline weights, drives & criterion:** `w_E = 1.0 nS` (scaled by `billeh2020.connection_probability`), `w_I = 3.0 nS` (Vogels 2011 iSTDP plastic on `I -> E`, `|w| in [0, 100] nS`), `tau_syn = (2.0, 5.0) ms`, `E_rev = (0.0, -80.0) mV`, `I_ext = 300.0 pA` baseline (or Potjans `k_ext` Poisson equivalent), `dt = 0.1 ms`, `12.0 s` (`2.0 s` settle + `10.0 s` Welch). **Deep alpha-beta threshold:** `R_L5 >= 0.05` or `R_L6 >= 0.05` with 8–25 Hz peak prominence above the 99th percentile of the per-population spike-time shuffle null. *(Awaiting Hamm's `S2` ruling before any run.)*

---

## 7. Final `0.5.12` RC Qualification & Stage B (`R8`) Owner-Authorization Packet (`99/100`)

**Status:** **PUBLISHED (`2026-12-05`)** at exact **`RC_SHA = 9acdebe6a605addcf45f35efb45e26f8697b01a6`** (tree **`ab15703ab10520ddfaf046bab67afb3fccba329e`**, tag `v0.5.12` `1ba1ba41`, `main` PR `#140` `c818896c`, PyPI `0.5.12` via `publish.yml` `47495478891`, receipt `artifacts/release/v0_5_12_release_receipt.json`). Owner rulings (`2026-12-05`): `E5-NWB` preserve `pynwb_compat.py` (defer deprecation to `0.5.13`); `G4-REC` accept `132 D + 26 HF + 3 HI` as revised `B05` scope reduction (preserving original full-grid coverage requirement); `S2`/`P-056` (`D04`, `1` pt) deferred to `0.5.13` WITHOUT ratifying the proposed `§6.3` `S08` table (reconsider `Htr3a -> SOM` & Herrera et al., 2026); active unmerged draft PR `#139` (`b7c9db17 -> 3c0d2817`) kept separate.

### 7.1 Exact-SHA Qualification Receipts (`9acdebe6`)
- **Hosted `CI (Release)` (`release_ci.yml`, Run [`47485007670`](https://github.com/HNXJ/jaxfne/actions/runs/47485007670)):** **7/7 PASS (`success`)** on `9acdebe6`:
  - `static-docs` (`59s`), `publication` (`1m24s`), `paper-lanes` (`14m36s`), `release-test (3.15)` (`1h6m49s`), `release-test (3.11)` (`1h29m49s`), `release-build` (`45s`), `release-gate` (`3s`).
- **Local CPU `broad --no-stamp` (clean shared clone at `2223866c`, + `caminos` `--dist worksteal` rerun at `9acdebe6`):** **`9,475 passed, 67 skipped, 0 failed`** (`8,937` `pytest_broad` + `538` across 9 `paper-lanes`, incl. `300 passed` `caminos` at `9acdebe6` after fixing the `run_plos_rasters.py` `cf.PARAM_SET` xdist worker leak exposed by CI run `47476734805`).
- **Local `examples` gate (`2223866c`):** `PASS` (`rc=0`).
- **Local Packaging & Isolated Install Smokes (`9acdebe6`):**
  - `jaxfne-0.5.12-py3-none-any.whl`: `twine check PASSED`, sha256 `6ecb593834419b9b8a2ffb9c4f3eb775c214d897bcaf918c2522106971384a93`, `wheel smoke OK: 0.5.12`.
  - `jaxfne-0.5.12.tar.gz`: `twine check PASSED`, sha256 `2426767b90ffb2df81a2b28879e60de966953887afa3427f1f16e9b9d69d0b36`, `sdist smoke: OK 0.5.12`.
- **Live RTX A4000 GPU (`JAX_PLATFORMS=cuda,cpu`, `2223866c`):** `20 passed in 122.59s` (`test_gpu_qualification_g1_g3.py`, `test_ephaptic_unified_0512.py`, `test_runtime_config_consistency_e03.py`, `test_p052_surrogate_heldout.py`).
- **Static / Docs / Integrity (`b7c9db17` / `9acdebe6`):** `tree-size` (`2,855` files, `0` violations), `record-integrity` (`291/291`, `0` violations), `sync_skills.py --check` (`17` canonical skills OK), `generate_errors_index.py --check` (`2,644` raise sites OK), `sync_release_metadata.py` (`OK: 0.5.12`), `release_body.py --tag v0.5.12 --check` (`PASS`), `mkdocs build --strict` (`4.27s`), `310` docs/version/hygiene tests PASS, warehouse `SHA256SUMS.txt` (`18/18 OK`).
- **`H04` (`task-pbtransfer`):** `git ls-remote git@github.com:HNXJ/jomission.git` confirmed `HEAD=6aab7f4e`, `refs/heads/dev=7523b528` (`task-pbtransfer` unmerged; all `24 CS/EX` + `O-1..O-9` rows preserved verbatim).
- **Checkpoint 2 Reviews:** **Neon** (`ACCEPT`, `0` blockers on `b7c9db17` & `9acdebe6`), **Cursor Agent** (`ACCEPT`, `0` blockers on `b7c9db17` & `9acdebe6`), **internal `research`** (`ACCEPT` on `2223866c` & `9acdebe6`), and **Sonnet** (`ACCEPT` at Block 9 `c9fe6892` feature freeze; `claude -p --model sonnet` hit weekly quota limit until 5am America/Chicago during CP2).

### 7.2 Exact Stage B (`R8`) Authorization Template (STOPPED — Owner-Gated)
To execute Stage B publication after reviewing `§6` (`E5-NWB`, `G4-REC`, `S2`) and `§7`:
```text
Stage B GO for JaxFNE v0.5.12.
Authorized RC_SHA: 9acdebe6a605addcf45f35efb45e26f8697b01a6
Authorized release tree: ab15703ab10520ddfaf046bab67afb3fccba329e
Proceed with Gate 5: integrate release tree into main, tag v0.5.12 at RC_SHA, create GitHub Release, publish wheel/sdist to PyPI, and run post-publish doc alignment (`PUBLISHED_PYPI_VERSION = "0.5.12"`).
```
