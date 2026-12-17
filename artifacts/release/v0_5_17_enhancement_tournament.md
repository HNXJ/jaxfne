# JaxFNE `v0.5.17` Enhancement Tournament (`ocma-tournament-preegdss`)

- **Date:** 2026-12-16
- **Baseline ($S_0$):** `cf862d2ef53f1acca7a81fa69f659fa4e17b25ab` (`dev`, pre-enhancement `v0.5.17` RC)
- **Method:** Read-only 3-observer OCMA Enhancement Tournament (`Observer 1` Core/Numerics/Perf, `Observer 2` Tests/Scripts/CI, `Observer 3` Docs/Skills/Dashboard/Stacks) traversing `root -> leaves` and `backend -> midend -> frontend`, followed by `open_stack.md` ingestion, deduplication/merge, and `todo_stack.md` promotion.
- **Counts:** `28` raw verified findings (`8` Observer 1, `11` Observer 2, `9` Observer 3) -> **`9` deduplicated/merged actionable `O-T*` clusters (`SAFE_IN_V0517`)** + **`8` preserved `OWNER_HELD` / `DEFER` items** (`0` edits to `record_hashes.json`-pinned files; `PUBLIC_EXPORTS == 209` preserved).

---

## 1. Deduplicated & Merged Actionable Clusters (`O-T1..O-T9` -> `todo_stack.md` Waves 1–3)

| Cluster ID | Merged Raw IDs | Wave | Severity | Scope & Summary | Closing Check |
|---|---|---|---|---|---|
| `O-T1` | `O1-01`, `O1-03`, `O2-06` | Wave 1 | HIGH | Eliminate silent `float64` truncation & JAX `UserWarning`s when `jax_enable_x64=False` in `emitters.py:1085-1167`, `_construct_lif.py:642`, `_construct_rate.py:251`, `_edge_class_storage.py:268,286`, `multiscale/observation.py:115,122,132`, `multiscale/coupling.py:261`. | `python -W error::UserWarning` on `test_artifact_json_safety_v0330.py`, `lif`/`rate` edge resolution, `psd_from_signal`, `lift_hdp_rule_to_subsystem` (`x64=False` & `True`). |
| `O-T2` | `O1-02` | Wave 1 | HIGH | Fix `spectrolaminar_psd_jax(..., window="hann")` (`jaxfne/analysis/spectral.py:71-78`) casting Hann window to `signal.dtype` before computing `out_dtype`, which zeroes/truncates integer inputs. | Red-first test: `int32` input `(1, 100, 2)` and odd `n_steps` match `float32` PSD within `1e-6`. |
| `O-T3` | `O1-04` | Wave 1 | MEDIUM | Add `drive_2d` / `key` presence & dtype to `simulate_lif` `cache_key` and record `_warmup_times` (`jaxfne/_model_simulate.py:3830-3852`). | `pytest tests/test_v0320_recompilation_guards.py tests/test_jit_cache_call_values.py` + `drive=None` vs array cache test. |
| `O-T4` | `O1-06`, `O1-07` | Wave 2 | HIGH | Avoid `B`-fold `drive_2d` stack in `simulate_lif_seed_batch` (`_model_simulate.py:4716-4723`) when `poisson_drive is None`; omit zero `drive_schedule` allocations (5 kernels) and `noise_scale == 0.0` RNG sampling (11 kernels) in `jaxfne/emitters.py`. | Bit-identical parity tests for `simulate_lif_seed_batch`, `simulate_eig_izhikevich`, and `simulate_edge_recurrent_izhikevich`. |
| `O-T5` | `O1-08` | Wave 2 | LOW | Deduplicate internal helpers: remove nested `_nonneg_float` (`emitters_adex.py:456`), unify `_is_traced` (`field_spectral.py`, `ephaptic.py`, `solvers.py`), delegate `_to_numpy` (`vis/visualize.py`) to `prepare_static_plot_matrix` (`vis/core.py`), preserving `PUBLIC_EXPORTS == 209`. | `assert len(jaxfne.PUBLIC_EXPORTS) == 209` + `test_emitters_adex*.py` + `test_vis*.py`. |
| `O-T6` | `O2-01`, `O2-10` | Wave 2 | MEDIUM | Fix 13 `F541` lint errors in `examples/{02_omission_scaffold,02_spectrolaminar_oddball_scaffold,05_network_100_ei_multimodal,07_jaxley_trace_bridge}.py`; add `F541` & `scripts` `compileall` parity to `.github/workflows/release_ci.yml:42,49` and `scripts/run_test_gate.py:688`. | `ruff check jaxfne/ scripts/ tests/ examples/ --config pyproject.toml` and `python -m compileall -q jaxfne tests scripts examples` exit `0`. |
| `O-T7` | `O2-04`, `O2-05`, `O2-07`, `O2-08` | Wave 2 | HIGH | Add `P-025` `site-packages` guard to 4 scripts (`O2-04`), catch `Net` `DeprecationWarning` in `test_public_api_compatibility.py:4-5` (`O2-05`), add `@pytest.mark.data_gated` to `test_pcl_p055_p053_regression.py:113-117` (`O2-07`), and share module-scoped fixture in `test_herrera_v1_column_enablers.py` (`O2-08`). | `audit_doc_code_integrity.py --check`, `pytest -W error::DeprecationWarning tests/test_public_api_compatibility.py`, `pytest --collect-only -m data_gated`, `test_herrera_v1_column_enablers.py`. |
| `O-T8` | `OBS3-01`, `OBS3-02`, `OBS3-03`, `OBS3-04` | Wave 3 | HIGH | Sync midend stacks & dashboard: `artifacts/state.md:3-5`, `artifacts/todo_stack.md:3,97,106,156`, and `dashboard/sources.json` (`mejias2016`, `mazzoni2015`, `lee2025` descriptive fields synced with `dashboard/models/*.md`, preserving `in progress`/`P2` status until owner P3 signature) + regenerate `dashboard/data/replications.json` & `docs/start/replications.md`. | `build_dashboard_data.py --check`, `generate_replications_page.py --check`, `check_replications.py --check`, `check_record_integrity.py --check`. |
| `O-T9` | `OBS3-05`, `OBS3-06` (`scope_and_status.md`), `OBS3-07`, `OBS3-08` | Wave 3 | MEDIUM | Fix public docs alignment & frontend purity: `docs/start/faq.md:14` & `docs/reference/api/core/runtime.md:163` (`0.5.15 -> 0.5.16`), `docs/reference/project/scope_and_status.md:59` (`JaxFNE-Research`), `docs/etudes/models/caminos.md:68-70` (remove `F:\warehouse\...` paths), `docs/guides/interop/showcases.md:81,381` (remove broken `../../../artifacts/legacy/...` links). | `mkdocs build --strict`, `audit_public_docs_language.py --check`, `audit_doc_code_integrity.py --check`. |

---

## 2. Preserved `OWNER_HELD` & `DEFER` Items (No Action in `v0.5.17`)

| Raw ID | Disposition | Location | Reason |
|---|---|---|---|
| `O1-05` | `OWNER_HELD` | `artifacts/assurance/issue_log/ISSUE_LOG.md:24-61` (`P-052`) | Surrogate-gradient `T >= 1000` training model choice is owner-held. |
| `OBS3-06` (JOSS) | `OWNER_HELD` | `paper/paper.md:46` | JOSS manuscript version/name update held with owner publication review. |
| `O1-04` (registry) | `DEFER` | `jaxfne/validation.py:1405` | Global `compilation_registry` key change deferred to avoid cross-model test churn (`test_v0320_recompilation_guards.py`). |
| `O2-02` | `DEFER` | `scripts/benchmark_051_matrix.py`, `benchmark_055_matrix.py` | Large benchmark harness refactor (`837` lines) deferred past `v0.5.17`. |
| `O2-03` | `DEFER` | `scripts/{verify_5hz_traces,profile_050_phases,major_sanity_test}.py` | One-off script archival deferred past `v0.5.17`. |
| `O2-09` | `DEFER` | `tests/test_hdp_rules_ephaptic.py:852-920` | Multi-trial sweep `vmap`/slow reclassification deferred past `v0.5.17`. |
| `O2-11` | `DEFER` | `tests/verify_wheel_consumer_workflows.py:175` | `PUBLIC_EXPORTS == 209` literal and `wheel-smoke` wiring deferred (`209` is invariant in `v0.5.17`). |
| `OBS3-09` | `DEFER` | `docs/start/replications.md:52-54`, `docs/theory/doctrine/rbs_rbd_hdp_inventory.md:71,180` | `task-ai-doc` / OCMA reference-audit boundary (`OWNER_HELD` scope). |

---

## 3. Closure Receipts (`O-T1..O-T9` Closed)

All 9 deduplicated `SAFE_IN_V0517` clusters (`O-T1..O-T9`) are implemented, verified, and removed from `artifacts/open_stack.md` and `artifacts/todo_stack.md` (`PUBLIC_EXPORTS == 209`, `312/312` frozen records preserved, `0` blocked/deferred criteria loosened).
