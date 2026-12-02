# Package 11A Closeout Evidence Receipt — 2026-12-02

Scoped CPU closure receipt for Package 11A block `B-2026-12-02-2` on `/mnt/e/repos/jaxfne` (`dev`). GPU verification remains a separate open obligation (`task-gpunondet`, `O-GPU`).

## 1. Accepted Commits on `dev`

| SHA | Scope |
|---|---|
| `268f343c` | `task-reviewfu` `(a)`, `(d)`, `(i)`, `(l)`, `(q)`, `(r)` + `REVIEW_NAVIGATION.md` (historical snapshot) |
| `ca8bf8ab` | `task-crlfwriters` (`scripts/_eol.py` `write_text_keep_eol`, 14 writer scripts, `53` passing tests across 5 CRLF/script test files) |
| `101555a7` | `simulate_adex_seed_batch` refusal precedence & scope fix (`bfloat16`/`seed`/`enable_hdp` preserved; `silence`, `replace`, `edge_gain`, `ablation` refused) + `errors.md` (`2575` raise sites in `121` modules) |
| `c1100866` | `artifacts/state.md` (`B-2026-12-02-2` stamp) and `artifacts/todo_stack.md` (`task-adexbatchallow` logged for `0.5.11`) |

## 2. Broad Gate & Explicit Regression Verification (`101555a7`)

- **Broad gate stamp:** `written_utc: 2026-12-02T18:36:41.462897+00:00`, `head: 101555a7b2532c1821211a596c2fd072313a6c8d` (`cl-broad-cand` detached shared clone, CPU, Python 3.14.4, JAX 0.10.2, `PYTEST_XDIST_AUTO_NUM_WORKERS=6`), exit `0`:
  - **Pre-checks:** `compileall`, `ruff`, `audit_public_docs_language`, `audit_notebook_grammar` (`40/40`), `audit_vocabulary`, `check_docs_orphans`, `audit_doc_code_integrity`, `docs-figures-check` (`82` stills, `0` problems in `134` pages), `tree-size` (`2719` files, `0` violations), `record-integrity` (`282` pinned, `0` violations), `check_replications` — all PASS.
  - **Main pytest suite:** `8723 passed, 50 skipped, 0 xfailed, 0 failed` (`689.97 s`).
  - **Paper lanes (`9/9 PASS`, `538 passed, 14 skipped, 0 failed`):** `brunel2000` (`25`, `14.56 s`), `caminos` (`300`, `268.54 s`), `gsdr2026` (`15`, `52.55 s`), `jansenrit1995` (`19`, `1.44 s`), `mejias2016` (`10`, `6.46 s`), `pcl` (`89` passed, `14` skipped, `18.77 s`), `potjans2014` (`36`, `129.79 s`), `qlearning` (`9`, `12.75 s`), `vogels2011` (`35`, `9.14 s`).
- **Explicit 5/5 `ca8bf8ab`-failure regression check (`pytest -v`, CPU at `101555a7`):** `5 passed in 2.11 s`:
  - `tests/test_bfloat16_storage_only.py::test_route_integrates_in_float32_then_casts_voltages_once[adex_seed_batch]`
  - `tests/test_bfloat16_storage_only.py::test_route_spikes_are_the_float32_spikes[adex_seed_batch]`
  - `tests/test_hdp_rules_ephaptic.py::test_adex_seed_batch_refuses_ephaptic_request`
  - `tests/test_simulate_seed_determinism.py::test_adex_seed_batch_refuses_a_nondefault_simulation_seed`
  - `tests/test_simulate_seed_determinism.py::test_adex_seed_batch_refuses_plasticity`

## 3. `(r)` Compile-Cache Benchmark (`1abcb8b0` vs `101555a7`)

- **Methodology:** Sequential fresh CPU subprocesses (`JAX_PLATFORMS=cpu`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`) against detached shared clones of `1abcb8b0` and `101555a7` (`sys.path.insert(0, repo)` + `jaxfne.__file__` path assertion). Workload matches `tests/test_jit_cache_call_values.py::test_host_only_call_fields_compile_once` (60-neuron V1 Izhikevich column, base call + 4 host-only variants modifying `record_sources`, `record_fields`, `jit="auto"`, `recompilation_guard="off"`), instrumented with `time.perf_counter`, `tracemalloc`, and `resource.getrusage(resource.RUSAGE_SELF).ru_maxrss`.

| Metric | Baseline (`1abcb8b0`) | Candidate (`101555a7`) | Delta |
|---|---:|---:|---:|
| `_compiled_cache` entries (compilations) | `5` | `1` | `-4` (`-80%`) |
| Call 1 latency (cold compile + run) | `0.5510 s` | `0.5550 s` | `+0.0040 s` |
| Calls 2–5 latency (4 host-only variants) | `2.9681 s` | `1.1686 s` | `-60.6%` (`2.54x` faster) |
| Total 5-call wall time | `3.5191 s` | `1.7236 s` | `-51.0%` |
| Python `tracemalloc` peak | `1.90 MiB` | `1.42 MiB` | `-25.3%` |
| Process `ru_maxrss` | `945.89 MiB` | `848.76 MiB` | `-97.13 MiB` (`-10.3%`) |

Qualification: compilation-count reduction (`5 -> 1`) is structural from excluding host-only fields in `_call_cache_suffix`; wall-clock and RSS deltas are workload-specific single-benchmark observations.

## 4. 64-Skip CPU Acceptance-Scope Audit (`50` main + `14` `pcl` = `64`)

- **Main pytest suite (`50` skips):**
  - `6` GPU-device skips (`JAX_PLATFORMS=cpu` / CPU acceptance gate): `tests/test_emitters_generalized.py:124` (`4`), `tests/test_lif_cpu_gpu_b5.py:33` (`2`).
  - `21` opt-in tutorial-output checks (`JAXFNE_VALIDATE_TUTORIAL_OUTPUTS=1`): `tests/test_v038_lfp_csd_readout_tutorial.py` (`10`), `tests/test_v036_100_neuron_ei_population_tutorial.py` (`11`).
  - `9` fresh-checkout ungenerated/gitignored artifact checks: `tests/test_agent_api_catalog.py` (`6`, gitignored internal catalog), `tests/test_etude3_v1_spectrolaminar_1k.py` (`2`, Etude 3 notebook artifacts), `tests/test_notebook_structure_v0330.py:63` (`1`, executed nbclient notebook).
  - `10` optional external-tool skips: `playwright` (`4`: `test_dashboard_page_loads.py` `2`, `test_figure_theme.py` `2`), Chrome/`kaleido` (`2`: `test_vis_smoke_all.py`), `mkdocs` (`1`: `test_docs_links_v0330.py:19`), `node` (`1`: `test_lane_dashboard_page.py:42`), `mne` (`1`: `test_head_forward.py:133`), `jaxley` (`1`: `test_jaxley_bridge.py:159`).
  - `4` structural/applicability skips: `tests/test_hdp_reduction_identity.py:447` (`1`, rule declares no `edge_weight` target), `tests/test_signals_get_v0329.py:143` (`1`, config provides `neuron_metadata`), `tests/test_task_registry.py:145` (`1`, `chain5` deterministic reset), `tests/test_v0331_jaxley_lazy.py:16` (`1`, `jaxley` already imported).
- **`pcl` paper lane (`14` skips, `pytest -rs`):**
  - `4` optional `numba` core-arm skips: `port/test_p053_sparse_fixture.py:30`, `port/test_pcl_trained_load.py:28`, `port/test_run_tuning.py:32`, `port/test_run_r2_reference.py:428`.
  - `1` Windows-only MinGW DLL skip: `port/test_libstdcxx_umap.py:53` (`C:/Program Files/Git/mingw64/bin/libstdc++-6.dll`).
  - `9` local PCL raw dataset skips (`F:/warehouse/pcl/code/Predictive-Coding-Light_code/PCL_C++/data/events/shapes.h5`): `port/test_pcl_binned_jax.py:46` (`6`), `port/test_pcl_event_ref.py:40` (`3`).

All `64` skips match the declared CPU fresh-checkout scope (`0` unexplained skips). GPU validation stays open under `task-gpunondet` and `O-GPU`.
