# open stack

Anything open right now. Read first at session start, before `todo_stack.md`. One line per item:
`O-n <what is open> | owner | since YYYY-MM-DD | closes when <check>`. Add when it opens, delete when
it closes; at most 30 lines; a line older than 3 days moves to todo or the issue log, or is dropped.
Each line has its todo row, named in the line.

## 0.5.13 (Paper/Mac-blocked)

- O-FIG05 equivalence-gate fig05 frozen PNG stale after disclosed noise-stream change (865e74bb, 2026-09-24); CI Linux informational; G-0 arXiv proceeds under Linux-CI qualification (2026-12-06 D-G0-2) while darwin re-freeze remains open | agent; blocked on Mac access | since 2026-11-15 | closes when `tests/test_equivalence_gate_v20260815.py` passes on darwin after re-freeze (T-FIG05, T-MAC)

## Release & Preprint (owner decisions)

- O-ARXIV arXiv preprint upload & 100/100 acceptance for `paper/source_to_field/main.pdf` + `supplement.pdf` (*JaxFNE: A Differentiable Toolbox for Multiscale Neural Modeling and Extracellular Field Simulation*, `v0.5.15` clean-checkout baseline; private-review circulation independent) | Hamm | since 2026-12-10 | closes when Hamm declares 100/100 and approves/uploads to arXiv

## v0.5.17 Enhancement Tournament (deduplicated, `artifacts/release/v0_5_17_enhancement_tournament.md`)

- O-T1 Silent `float64` truncation & `UserWarning`s when `x64=False` in `emitters.py`, `_construct_{lif,rate}.py`, `_edge_class_storage.py`, `multiscale/{observation,coupling}.py` | agent | since 2026-12-16 | closes when `python -W error::UserWarning` passes on `test_artifact_json_safety_v0330.py`, edge resolution, `psd_from_signal`, `lift_hdp_rule_to_subsystem` (Wave 1)
- O-T2 `spectrolaminar_psd_jax(..., window="hann")` truncates Hann taper to integer `signal.dtype` before computing `out_dtype` | agent | since 2026-12-16 | closes when red-first `int32` & odd-length Hann PSD tests match `float32` within `1e-6` (Wave 1)
- O-T3 `simulate_lif` `cache_key` omits `drive_2d`/`key` presence & dtype and omits `_warmup_times` recording | agent | since 2026-12-16 | closes when `test_v0320_recompilation_guards.py`, `test_jit_cache_call_values.py`, and `drive=None` vs array cache test pass (Wave 1)
- O-T4 `simulate_lif_seed_batch` stacks `drive_2d` `B` times when `poisson_drive is None`; Izhikevich kernels allocate zero `drive_schedule` (5) and sample `normal` RNG at `noise_scale==0.0` (11) | agent | since 2026-12-16 | closes when bit-identical parity tests pass for `simulate_lif_seed_batch` and Izhikevich kernels (Wave 2)
- O-T5 Duplicate internal helpers (`emitters_adex.py:456` `_nonneg_float`, `_is_traced` x3, `vis/visualize.py:_to_numpy`) | agent | since 2026-12-16 | closes when deduplicated with `PUBLIC_EXPORTS == 209` and adex/vis tests green (Wave 2)
- O-T6 `examples/` has 13 `F541` lint errors and `release_ci.yml`/`run_test_gate.py` omit `F541` & `scripts` `compileall` parity | agent | since 2026-12-16 | closes when `ruff check jaxfne/ scripts/ tests/ examples/` and `compileall` pass `0` errors (Wave 2)
- O-T7 Missing `P-025` guard in 4 scripts, uncaught `Net` warning in `test_public_api_compatibility.py`, missing `data_gated` in `test_pcl_p055_p053_regression.py:113`, repeated 3,328n build in `test_herrera_v1_column_enablers.py` | agent | since 2026-12-16 | closes when all 4 checks pass including module-scoped Herrera fixture speedup (Wave 2)
- O-T8 Stale `v0.5.17`/P3 v2 state in `state.md:3-5`, `todo_stack.md:3,97,106,156`, and `dashboard/sources.json` (`mejias2016`, `mazzoni2015`, `lee2025`) | agent | since 2026-12-16 | closes when `build_dashboard_data.py --check`, `generate_replications_page.py --check`, and `check_replications.py --check` pass (Wave 3)
- O-T9 Public docs alignment & purity: `faq.md:14`, `runtime.md:163`, `scope_and_status.md:59`, `caminos.md:68-70` (`F:\warehouse`), `showcases.md:81,381` (`../../../artifacts/legacy/`) | agent | since 2026-12-16 | closes when `mkdocs build --strict`, `audit_public_docs_language.py --check`, and `audit_doc_code_integrity.py --check` pass (Wave 3)
