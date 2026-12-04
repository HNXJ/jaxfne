# GPU Qualification Audit & Higham Bound Feasibility (`ead48e54`, `task-gpunondet`)

Live RTX A4000 qualification sweep at `dev@ead48e54` (published `v0.5.11`, Linux, NVIDIA RTX A4000 `16,376 MiB`, driver `595.112.07`, `jax 0.10.2`, `float32`, `x64=False`). Warehouse receipts: `/mnt/f/warehouse/jaxfne/gpu_0512_baseline/` (`gpu_D.xml`, `subset_{DET,HI,HF,CPU}.xml`, `classification_ead48e54.tsv`, `bound_probe.json`, `bound_probe_v2.json`).

---

## 1. Live `ead48e54` vs `2026-11-25` (`29db4b15`) Telemetry Summary

- **Full GPU default (`Regime D`: `JAX_PLATFORMS=cuda`, `-p xdist -n 3`, `XLA_PYTHON_CLIENT_PREALLOCATE=false`):** `8,953` tests collected -> **`8,767 passed`, `76 skipped`, `105 failed`, `5 errors`** (`110` failing/errored nodeids; wall time `3,729.56 s` log / `3,728.69 s` XML). Note: `76 skipped` comprises **`21` `@pytest.mark.recorded_on("cpu")` skips** (from 17 decorator sites expanded by parametrization, added since `29db4b15`, where `116` failed out of `8,455` collected) plus **`55` environment/artifact/optional-dependency skips** (`playwright`, `kaleido`, catalog, external artifact/device).
- **Subset re-runs (`110` nodeids with `PYTHONPATH` pointed at the clone, serially across regimes):**

| Regime / Class | `D` | `DET` | `HI` | `HF` | `CPU` | Count | Mechanism & disposition |
|---|---|---|---|---|---|---|---|
| `R-SCATTER` | FAIL | PASS | FAIL | PASS | PASS | **58** | `jax.ops.segment_sum` atomic scatter-add nondeterminism (`emitters.py`); resolved by `XLA_FLAGS=--xla_gpu_deterministic_ops=true` (`~2.8x` cost; kept off by default per 2026-11-25 ruling) |
| `R-TF32` | FAIL | FAIL | PASS | PASS | PASS | **20** | Default GPU TensorFloat-32 matmul truncation (`~1.1e-1` vs f64); resolved by `JAX_DEFAULT_MATMUL_PRECISION=highest` |
| `R-EITHER_OR_FLAKE` | FAIL | PASS | PASS | PASS | PASS | **11** | Low-probability `segment_sum` race / indeterminism failures that failed `D` under load and happened to pass single-process `HI` & `DET` & `HF` (same `R-SCATTER` atomic-add root cause; `0` failures in `HF`/`CPU`) |
| `R-RESIDUAL_HF` | FAIL | FAIL | FAIL | FAIL | PASS | **15** | Persist under `HF` (deterministic ops + highest matmul precision); pass on CPU (`0` failed in `CPU` subset) — itemized in §2 |
| `ENV_CLONE_PYTHONPATH` | FAIL | PASS | PASS | PASS | PASS | **6** | Clone test guard (`5` `test_supplement_generators.py` setup errors + `test_jaxfne_imports_from_this_repo`) caused by omitting `PYTHONPATH=.` in the `D` invocation; pass cleanly once `PYTHONPATH` points to the tested tree |
| `CPU_ALSO_FAILS` | — | — | — | — | FAIL | **0** | Zero CPU regressions across all 110 failing nodeids |

**Headline result:** Excluding the `6` missing-`PYTHONPATH` clone items, **`104` genuine GPU failures** occurred under Regime D: **`89/104` (`85.6%`) pass cleanly under `HF`**, and **`15/104` persist under `HF` (`R-RESIDUAL_HF`)** while passing `100%` on CPU. No `@pytest.mark.recorded_on("cpu")` pin is relaxed without a rigorous bound or explicit owner ruling.

---

## 2. Exact Breakdown of the `15` `R-RESIDUAL_HF` Failures

All 15 pass `CPU` (`0` failed) and fail `GPU HF`:

| # | Nodeid (`tests/...`) | Mechanism class | Observed `HF` failure & mechanism |
|---|---|---|---|
| 1 | `test_agsdr_log_scale.py::test_linear_only_matches_baseline_bit_for_bit` | `R-CODEGEN` | 2/8 candidate proposals differ by 1–2 ULP (`2.8155050` vs `2.8155053`); FMA contraction in XLA (`jaxfne/optim/core.py:95`; matches `decision_matrix.md` #11) |
| 2 | `test_balanced_preset_acceptance.py::test_caller_argument_overrides_preset` | `R-FOLD` | Eager vs JIT device `jnp.exp` (1 ULP at step 1–2 flips a spike at step 249; matches `decision_matrix.md` #12) |
| 3 | `test_composition_aspects_054.py::test_continuation_matches_continuous_and_solo` | `R-FOLD` | Eager vs JIT device `jnp.exp` (`decision_matrix.md` #13) |
| 4 | `test_hdp_delayed_registrable.py::test_forced_spike_continuation_hdp_trace_stdp` | `R-FOLD` | Eager vs JIT device `jnp.exp` at step 0 (`hdp_rule.py:547`; `decision_matrix.md` #16) |
| 5 | `test_hdp_delayed_registrable.py::test_forced_spike_continuation_noisy_equivalence` | `R-FOLD` | Eager vs JIT device `jnp.exp` (`decision_matrix.md` #17) |
| 6 | `test_hdp_delayed_registrable.py::test_forced_spike_continuation_plasticity_mask` | `R-FOLD` | Eager vs JIT device `jnp.exp` (`decision_matrix.md` #18) |
| 7 | `test_mcc.py::test_mcc2_scalar_ordinary_and_continuation_dispatch_are_identical` | `R-FOLD` | Eager vs JIT device `jnp.exp` (`decision_matrix.md` #15) |
| 8 | `test_izh2003_core_path.py::test_score_seed_known_answer_matches_p5_seed1` | `R-RNG + R-CODEGEN` (`O-GPU (4)`) | `N1.mean_rate_hz` differs `abs 0.0219`, `rel 2.55e-3` vs `rtol=1e-12` CPU oracle (chaotic spike growth; `O-GPU (4)`) |
| 9 | `test_izh2003_core_path.py::test_score_one_seed_known_answer_matches_p5_seed2` | `R-RNG + R-CODEGEN` (`O-GPU (4)`) | `N1.mean_rate_hz` differs `abs 0.0315`, `rel 3.72e-3` vs `rtol=1e-12` CPU oracle (`O-GPU (4)`) |
| 10 | `test_atlas_at10_n20_055.py::test_primary_assay_reproduces_committed_verdicts` | `R-RNG + R-CODEGEN` | All `declared_tests` (`STABILIZED`) PASS; `reference_window_rates_hz` (`9.415 vs 9.417`, `8.681 vs 8.704`, `9.251 vs 9.195`) misses committed CPU single-seed `atol=1e-3` by `~0.002–0.061 Hz` |
| 11 | `test_hdp_population_restoring.py::test_population_restoring_etude_regression_metrics` | `R-RNG + R-CODEGEN` | `off` & `scalar` `R_EI` pass; `vector` `R_EI = 0.98256` vs CPU `0.87334 ± 0.04367` over `15 s` stochastic run (`R-RNG` + chaotic branching) |
| 12 | `test_score_field_invariant_checks.py::test_recompute_matches_within_rtol_1e_9` | `R-COND / pin` | `cable_filter_transfer.error`: `3.4748e-7` vs CPU receipt `3.2630e-7` (`rtol=1e-9` pins float32 backward rounding residual; absolute diff `2.1e-8`) |
| 13 | `test_gate_docs.py::test_slow_collection_runs_on_cpu_with_a_cap` | `R-CPU-ONLY` | Explicit backend test asserting `jax.default_backend() == "cpu"`, got `"cuda"` |
| 14 | `test_runtime_backend_device_v0340.py::test_cpu_backend_resolves_and_is_enforced` | `R-CPU-ONLY` | Explicit CPU backend resolution guard (`_resolve_backend_device("cpu")` disabled when `JAX_PLATFORMS=cuda`) |
| 15 | `test_notebook_execution_suite.py::test_release_notebook_executes_cleanly[versioned/jaxfne_v040_continuous_omission_oddball.ipynb]` | `R-OOM` (16 GB VRAM) | `JaxRuntimeError: RESOURCE_EXHAUSTED` trying to allocate `34.11 GiB` for `_finite_flag(sources)` over `924,800` continuous steps (`fields/diagnostics.py:86`) |

*Note on Poisson (`decision_matrix.md` #2–5):* At `ead48e54`, `test_experimental_poisson_1d_convergence.py` and `_poisson_case` in `test_score_field_invariant_checks.py` passed (`< 1e-3` residual); only `cable_filter_transfer` (`O(1e-8)` float32 rounding residual) triggered `rtol=1e-9` in `test_recompute_matches_within_rtol_1e_9` under `HF`.

---

## 3. True Recursive Higham A-Priori Bounds & `live_check_bound.md` Corrections

Following adversarial numerical review (`neon_0512_review.md` `B1`), naive constant-scale formulas in the preliminary probe (`bound_probe.json`) were replaced by **true step-by-step recursive Higham bounds** in `/mnt/f/warehouse/jaxfne/gpu_0512_baseline/bound_probe_v2.json` ($u = 2^{-24}$, $\gamma_k = k u / (1 - k u)$, CUDA `expf` two-backend relative bound $4 u$, **shared CPU float32 noise array**, zero fitted factors):

| Check (100 steps, $N=20$, shared float32 inputs) | Measured `max|GPU - CPU|` | True recursive Higham bound $B$ | Max ratio | `L_v` / `spikes` | Threshold margin & planted falsifier |
|---|---|---|---|---|---|
| Affine projection `I_ext @ W_proj^T` ($\gamma_{20}$) | `7.629e-6` | `1.780e-4` ($2 \gamma_{20} |I||W^T|$) | `0.0642` | — | `bound_holds=true`; `W[0,0]+1e-4` -> `7.982e-4` **rejected (`true`)** |
| LIF zero-noise exp decay (`simulate_lif_edge`, `dt=0.1`) | `1.001e-5 mV` | `1.457e-4 mV` (per-step $|V|, |I|$, `expf`) | `0.2034` | `40` spk, `spikes_equal=true` | `bound_holds=true`, `min_margin=+6.335e-3 mV` **`margin_holds=true`** |
| AdEx zero-noise Euler (`simulate_adex`, `E/PV/SOM`, `dt=0.1`) | `3.815e-6 mV` | `1.981e-2 mV` (exact `adex_step` Jacobian, `expf`, `e_w`) | `0.0031` | `L_v=1.674`, `4` spk, `spikes_equal=true` | `bound_holds=true`, `min_margin=+1.584e-2 mV` **`margin_holds=true`**; `I0+0.5 pA` -> `2.020e-2 mV` **rejected (`true`)** |
| Izhikevich shared-noise **subthreshold** (`E/PV/VIP`, delay ring, `dt=0.5`) | `3.052e-5 mV` | `2.157e-3 mV` (per-cell `v_lin`, `4`-term `I`, ring) | `0.0373` | `L_v=0.900`, `0` spk, `spikes_equal=true` | `bound_holds=true`, `min_margin=+91.581 mV` **`margin_holds=true`** |
| Izhikevich shared-noise **spiking** (`E/PV/VIP`, delay ring, `dt=0.5`) | `1.385e-3 mV` | `12.863 mV` (`5.214 mV` at final step) | `0.0206` | **`L_v=4.697`**, `62` spk, `spikes_equal=true` | `bound_holds=true`, **`margin_holds=false`** (step `42`, `min_margin=-29.950 mV`) |

**Key empirical & mathematical conclusions (`B1`):**
1. **Corrections required in `live_check_bound.md` before `G1` implementation:** Fix all 5 mathematical omissions before writing any bound helper: (i) affine inner product length $n \to \gamma_n$ (not $\gamma_{n-1}$); (ii) AdEx missing $g_L \Delta t / C_{\mathrm{pF}}$ multiplier (`emitters_adex.py:259,266`), CUDA `expf` transcendental rounding, bilinear $e_g|E_r - V_b| + |g_b|e_V + e_g e_V$ (`:1722`), $e_w$ coupling (`:267-268`), and $\Delta_T = 0$ branch (`:255-260`); (iii) LIF missing per-step $|V_b|+|I|$ scale and `expf` error (`emitters_lif.py:353`); (iv) Izhikevich hardcoded `v_lin=5` instead of per-cell `v_lin` (`4.1` on `VIP`/`I`, `emitters.py:138-146,324`), missing spike-reset addition rounding $2\gamma_1(|u_{\mathrm{next}}| + |d|)$, and missing 4-term `current_native` rounding; (v) explicit shared CPU noise array prerequisite (`R-RNG`).
2. **Depolarized Izhikevich quadratic gain (`L_v = 4.697 > 1` for `v_b > -62.5 mV`):** Because worst-case forward error compounds exponentially over sustained depolarized spiking bursts (`margin_holds=false` at step `42` in `izh_spiking_shared_noise`), `G1` MUST enforce `margin_holds == true` per fixture: Higham trajectory bounds certify short/subthreshold/fast-resetting fixtures (`bound_holds && margin_holds && falsifier_rejected`), while depolarized spiking tests where `margin_holds == false` (plus chaotic long chains) stay `recorded_on("cpu")` trajectory pins paired with GPU distributional/rate checks.
3. **Trace observability (`live_check_bound.md:94-96`):** `tests/test_consolidation_emitters.py:315-343` already obtains `u_trace`, `current_trace`, `edge_current_trace`, `syn_state`, and `delay_state` via `_simulate_edge_recurrent_izhikevich_delayed(..., record_edge_current=True, record_current_trace=True, record_u_trace=True)`; `Model.simulate(..., return_state=True)` / test-only state replay wrappers cover `Signals`-only tests without modifying public `Signals`.

---

## 4. `task-b2gpu` Prerequisites & Current State (`132` GPU Cells)

- `artifacts/runs/benchmark/b1/b1_harness.py --check-manifest --receipt-dir artifacts/runs/benchmark/b2_0510/grid` confirms at `ead48e54`:
  `manifest: cells=396 present=132 missing=132 not_run=132 problems=0`.
- Per `PREREG_B1_0510.md` and Hamm's frozen `0.5.12` sequence, executing the `132` GPU cells (`M1`, `M2`, `M3` across `N`, `float32`/`float64`, `batch=1/8/32`, `full`/`reduced`/`off`) and closing its three purchase-gate branches (VRAM near `16 GiB`, GPU execution dominance, CPU/GPU agreement) remains **gated on `task-gpunondet` prerequisites (`G1–G4`)**.

---

## 5. GPU Owner Rulings Queued (`G1–G4` in `v0_5_12_owner_decision_packet.md`)

- **`G1` (`recorded_on("cpu")` live check):** Correct the 5 formulas in `live_check_bound.md` and gate any cross-backend Higham check strictly on **`bound_holds && spikes_equal && margin_holds && planted_defect_rejected`**. Admits recursive Higham checks on subthreshold / bounded-gain fixtures (LIF, AdEx, short Izhikevich), while any depolarized Izhikevich spiking burst with `margin_holds == false` (e.g., `dt=0.5 ms` multi-spike runs with `L_v > 1`) and chaotic `canary` chains remain `recorded_on("cpu")` trajectory pins plus GPU statistical/rate checks.
- **`G2` (`R-CODEGEN`, `R-FOLD`, & `R-OOM`):**
  - `R-CODEGEN` (`optim/core.py:95`): `*`/`+` already lower to `jax.lax.mul`/`add` and XLA still contracts into `fma.rn.f32`; therefore either dispatch identical compiled kernels on linear-only vs baseline OR scope bitwise equality to CPU with a 2-ULP Higham FMA bound on GPU.
  - `R-FOLD` (`hdp_rule.py:547` `_trace_decay_dH` inside `lax.scan` under `compile_step_fn` where `dt = jnp.asarray(dt_ms, dtype=jdtype)` at `_hdp_registrable_kernel.py:160` is traced): do **not** use a `TracerArrayConversionError` fallback (which reproduces eager-vs-JIT mismatch); instead precompute concrete host-folded `decay` before `jnp.asarray` outside `lax.scan` (alongside `emitters.py:1616,3763`, measuring CPU pin churn first).
  - `R-CPU-ONLY` & `R-OOM`: scope the 2 explicit CPU-backend tests to CPU, and fix `_finite_flag` in `jaxfne/fields/diagnostics.py:19-30` (chunked / host-side reduction for large concrete non-tracer arrays, preserving `jit`/`vmap`) rather than only skipping the `34.11 GiB` continuous notebook on `16 GiB` GPUs.
- **`G3` (`O-GPU (4)` Izh2003 & chaotic rate pins):** Scope single-seed `rtol=1e-12` / `atol=1e-3` CPU trajectory pins (`test_izh2003_core_path`, `test_atlas_at10_n20_055`, `test_hdp_population_restoring`) to `recorded_on("cpu")` AND pair with a pre-declared multi-seed GPU statistical equivalence protocol ($n_{\mathrm{seeds}} \ge 30$, or `80` matching `O-GPU (4)`): TOST / paired bootstrap 95% CI on mean rate/metric shift $|\mu_{\mathrm{gpu}} - \mu_{\mathrm{cpu}}| < \Delta_{\max}$ ($\Delta_{\max} = 0.25\,\sigma_{\mathrm{seed}}$) and variance ratio CI, plus two-sided binomial/McNemar symmetry test on `N3` / verdict flips ($\alpha = 0.05$).
- **`G4` (`task-b2gpu` execution regime):** Never pair Regime `D` throughput with `HF` accuracy on the purchase gate. Execute all `132` GPU benchmark cells under matched regimes: Regime `D` (`JAX_DEFAULT_MATMUL_PRECISION` unset, `XLA_FLAGS` deterministic off — default TF32 hardware speed/VRAM) AND `HI`/`HF` (`JAX_DEFAULT_MATMUL_PRECISION=highest`, with deterministic ops off/on), reporting paired `(wall-time, peak VRAM, CPU-vs-GPU drift)` per regime.
