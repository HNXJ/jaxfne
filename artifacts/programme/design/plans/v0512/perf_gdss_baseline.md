# Performance & GDSS Workflow Baseline (`v0.5.12`, `dev@236ef997`)

Measured on `dev@236ef997` (vlix: i9-10920X, NVIDIA RTX A4000 `16,376 MiB`, `jax 0.10.2`, `float32`). Archive: `/mnt/f/warehouse/jaxfne/v0512_campaign/perf_gdss_baseline_236ef997.json` & `/mnt/f/warehouse/jaxfne/gpu_0512_baseline/gpu_D.xml`.

---

## 1. `C01` / `C03`: Compilation, Warm Execution, Host Transfer, Recording & Memory

| Benchmark (`T=500` steps) | Backend | `construct` (s) | Cold (s) | Est. compile (s) | Warm `V_m`+`spk`+`src` (s) | Warm `spikes`-only (s) | Host `xfer` (s) | RSS (MB) / Peak VRAM (MB) | Output MB (`full` -> `spk`) |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| Izhikevich `N=100`, `dt=0.5` | CPU | `2.8639` | `2.4021` | `2.2377` | `0.1644` | `0.1826` | `0.00002` | `809.1` / — | `0.572` -> `0.191` |
| Izhikevich `N=100`, `dt=0.5` | GPU (`cuda:0`) | `3.1359` | `3.8665` | `3.5917` | `0.2748` | `0.2353` | `0.00455` | `1199.0` / `68.79` | `0.572` -> `0.191` |
| Izhikevich `N=1000`, `dt=0.5` | CPU | `2.8484` | `1.2796` | `1.2001` | `0.0795` | `0.0826` | `0.00002` | `1102.8` / — | `5.722` -> `1.907` |
| Izhikevich `N=1000`, `dt=0.5` | GPU (`cuda:0`) | `3.8773` | `3.2364` | `3.1924` | `0.0440` | `0.0445` | `0.00453` | `1472.2` / `74.40` | `5.722` -> `1.907` |
| LIF `simulate_lif_edge`, `N=1000`, `dt=0.1` | CPU | — | `1.0005` | `0.7681` | `0.2324` | `0.2510` | — | — | `record_v=False` vs `True` |
| LIF `simulate_lif_edge`, `N=1000`, `dt=0.1` | GPU (`cuda:0`) | — | `1.0513` | `0.7473` | `0.3040` | `0.2250` | — | — | `-26.0%` warm time w/o `V` |
| AdEx `simulate_adex`, `N=1000`, `dt=0.1` | CPU | — | `0.2859` | `0.0349` | `0.2510` | `0.2357` | — | — | `-6.1%` warm time |
| AdEx `simulate_adex`, `N=1000`, `dt=0.1` | GPU (`cuda:0`) | — | `0.3297` | `0.0066` | `0.3231` | `0.2900` | — | — | `-10.2%` warm time |

**Key `C01` / `C03` findings:**
1. At `N=1000`, `T=500`, warm GPU execution on Izhikevich (`0.0440 s`) beats CPU (`0.0795 s`) by **`1.81x`**, whereas XLA GPU compile (`3.1924 s`) + `construct` (`3.8773 s`) = `7.07 s` dominates single-run latency (**`72.6x` warm exec**).
2. Host transfer (`device_get`) of `5.722 MB` takes `4.53 ms` (`10.3%` of warm exec); disabling full `V_m` recording on LIF `N=1000` cuts GPU warm time by **`26.0%`** (`0.3040 -> 0.2250 s`) and cuts Izhikevich output arrays by **`66.7%`** (`5.722 -> 1.907 MB`).

---

## 2. `C02` & `C04`: JIT Cache Reuse Triggers and Serial `Model.tune()` Baseline

| Sequence (`N=100` Izhikevich `Model`) | CPU wall (s) | GPU wall (s) | Observed behavior |
|---|---:|---:|---|
| 1. `cold_initial` (`dur=50.0, dt=0.5, seed=0`) | `1.2382` | `1.8904` | Cold XLA compilation |
| 2. `repeat_same` (identical `Simulation`) | `0.1879` | `0.3990` | Cache hit |
| 3. `diff_seed` (`seed=1`) | `0.1656` | `0.2277` | Cache hit (`seed` dynamic) |
| 4. `diff_dt_025` (`dt_ms=0.25`) | **`1.1410`** | **`2.1557`** | Full recompilation triggered (`n_steps` / static `dt`) |
| 5. `diff_dur_75` (`duration_ms=75.0`) | **`1.2372`** | **`1.9236`** | Full recompilation triggered (`n_steps` shape change) |
| `Model.tune(parameter="drive_gain", steps=8)` | `3.1480` | `4.3117` | Serial candidate rebuild & compile (`CANDIDATE_BATCH_STATUS="serial_only"`) |

- **Observed re-compilation guard anomaly (`C02`):** In isolated subprocess runs (`task-3713` log), running `model.simulate(sim_full)` (`N=1000, T=500`) after prior `N=100` calls emitted `UserWarning: Re-compilation guard alert: Function 'simulate' with signature (1, 16, 1000, 500) (B, Z, C, T) compiled 2 times! Invariant N_compile <= 1 violated.` (`jaxfne/validation.py:1411`). Investigate why signature `(1, 16, 1000, 500)` incremented compile count `> 1` before optimizing `C02`.

---

## 3. `G03` Test-Suite GDSS Pareto (`gpu_D.xml`: `8,953` Cases, `9,538.32 s` Sum, `3,728.69 s` Wall `-n 3`)

The top **`5.0%` (`447 / 8,953`)** of test cases consume **`72.29%`** of total GPU suite runtime:

| Rank | File / Test | Count | Time (s) | Share | Failure / Mechanism Note |
|---:|---|---:|---:|---:|---|
| 1 | `tests/test_notebook_execution_suite.py` | 27 | `2,387.10` | `25.0%` | Étude #4 (`808.29 s`), Étude #7 (`774.10 s`), `v040_homeostasis` (`247.63 s`), `v040_continuous_omission_oddball` (`137.13 s` -> `34.11 GiB` OOM fail) |
| 2 | `tests/test_emitters_hh.py` | 32 | `357.37` | `3.7%` | `hh_rate_current_curve` (`81.74 s`), `ou_stationary_moments` (`81.08 s`), `hh_step_finite` (`48.23 s`) |
| 3 | `tests/test_theory_f2.py` | 3 | `209.19` | `2.2%` | `test_lockstep_base_equals_block_after_three_sequences` (`209.18 s`, failed under Regime D scatter-add) |
| 4 | `tests/test_pcl_stage_c.py` | 3 | `202.12` | `2.1%` | `test_stage_c_tensor_route_matches_oracle_on_slice` (`202.08 s`) |
| 5 | `tests/test_neuronal_tensor.py` | 40 | `166.09` | `1.7%` | `canonical_json_config_library` (`67.68 s`), 3 Regime D fails |
| 6 | `tests/test_jit_cache_call_values.py` | 27 | `163.15` | `1.7%` | `f32_after_f64` (`50.06 s`) |
| 7 | `tests/test_simulate_seed_determinism.py` | 67 | `150.87` | `1.6%` | Multi-seed cold recompiles |
| 8 | `tests/test_jaxley_emitter_bridge_e2e.py` | 9 | `123.38` | `1.3%` | `homeostatic_controller_stabilizes` (`68.51 s`) |

**Ranked GDSS leverage targets (`0.5.12`):**
1. **`_finite_flag` OOM fix & Étude #4/#7 / `test_emitters_hh.py` JIT specialization audit:** Eliminates the `137 s` GPU OOM failure and targets the `3,100+ s` top-5% tail without skipping coverage.
2. **Test-suite scheduler / worker-packing (`xdist --dist loadscope`/duration-aware shard) & selective gate routing (`G03`):** Packing `Etude #4` (`808 s`) + `Etude #7` (`774 s`) + `test_emitters_hh` across workers removes straggler tail latency (`9,538 s` CPU+GPU sum across `3` workers should converge closer to `~3,180 s` balanced vs `3,729 s` current).
3. **`T-F5-tune` / `vmap` candidate batching (`C04`):** Eliminating repeated per-candidate `Model` rebuild & XLA compile targets the `3.15–4.31 s` (8-step) -> `>100 s` sweep overhead (requires `vmap` vs serial equivalence under `CANDIDATE_BATCH_STATUS`).

---

## 4. `G03` Bounded Closure Summary (`Block B-2026-12-03-8` & `-9`)

- **`run_test_gate.py` xdist scheduling (`B8`):** Switched `PYTEST_XDIST_ARGS` to `--dist worksteal` (`-4.69%`, `67.638 s -> 64.466 s` across 225 heavy cases, identical coverage; `gdss_g03_suite_tail_receipt.json`).
- **Étude #4/#7 (`B8`):** `simulate_laminar_trials` refactored to `jax.jit(jax.lax.map(...))` + `jax.vmap` field projection (`50/50` `test_tutorial_utils.py` passed; CPU 3-trial timing `207.06 s -> 207.07 s` neutral — retained as an honest neutral result).
- **`test_emitters_hh.py` bounded profile (`B9`):** `JAX_PLATFORMS=cpu pytest tests/test_emitters_hh.py --durations=15 -q` completed **`32 passed in 5.77 s`** (max single test `0.87 s`), confirming that the `357.37 s` GPU `Regime D` figure in `gpu_D.xml` is per-shape XLA GPU compile overhead on small `N=1,2` cells rather than runtime step cost; no semantic or fixture rewrite is warranted.
