# state

Stamp: jaxfne@dev@bdf4b176+B-2026-12-03-5 (`v0.5.11` `100/100`; `0.5.12` `28/100` post-audit pending `S0`) · 2026-12-04
Target milestone: 0.5.12 (proposed; source & PyPI aligned at `0.5.11` per `current_release_authorities.json`)

Overwritten each session; git and the gates win over this file. Exact `0.5.11` record: `artifacts/release/v0_5_11_release_receipt.json`.

## Works (with evidence)

- **Block `B-2026-12-03-5` (`28/100` verified, non-writer `ACCEPT`, `broad` `9,410` passed / `64` skipped / `0` failed in shared clone):**
  - **`P-055` (`D01=4`, `FIXED`):** Fixed `run_tuning.py:233` (`groups[ns:] = ns + nc + ns + np.arange(nc, dtype=np.int64)`), added `tests/test_pcl_p055_p053_regression.py` (`20 passed` with `test_pcl_stage_c.py`), ran 16-file `test7` pilot core replay (`p055_r5_fixed_core`: `done=16 failed=0`), verified **`16/16` bit-for-bit parity** (`mismatches=0`, `p055_16file_parity_receipt.json`) vs `/mnt/f/warehouse/pcl/r5/exact_numba/`.
  - **`P-053` (`D02=3`, `CLOSED — NOT_REPRODUCED`, NOT `FIXED`):** Committed `F1_event_order_A/B`, `F2_repeated_addresses`, `F3_timestamp_ties`, `F4_zero_vs_epsilon` x seeds `0..1` (`rtol=1e-12`) + `+0.4%` planted defect control in `tests/test_pcl_p055_p053_regression.py`; archived `P-053` & `P-055` in `issues_closed_2026-12-04.md` (pinned `272` paths, `0` violations).
  - **`C03` (`3/4`, `gdss_c03_oom_receipt.json`):** Chunked concrete `_finite_flag` (`diagnostics.py`) + opt-in `record_weight_trace: bool = True` (`emitters.py`, `_model_simulate.py`, `TypeError` on non-bool) + `record_weight_trace=False` in `jaxfne_v040_continuous_omission_oddball.ipynb`; CPU `27 passed` (`test_homeostasis_dispatch.py` + `test_finite_flag_c03.py`), live RTX A4000 CUDA `1 passed` (`N_SEQ=20`, `0` OOM in `220.55s`); `1` pt left for `spikes`-only probe xfer.
  - **`C02` (`4/4`, `gdss_c02_compile_receipt.json`):** Added `_SHARED_COMPILED_CACHE` (`_model_simulate.py` `simulate_recurrent`/`simulate_dense` + `validation.py` reset hook + concrete `delay_steps`); compiles `2->1` (2 models) & `8->1` (`Model.tune(steps=8)`), guard warnings `1->0` & `7->0`, `best_value=0.5258316388643786` bit-exact; `tests/test_c02_shared_jit_cache.py` + `test_finite_flag_c03.py` `17 passed` on both CUDA & CPU.
  - **`G03` (`1/3`, `gdss_g03_suite_receipt.json`):** Vectorized 5 Python step loops in `tests/test_emitters_hh.py` with `jax.jit` + `jax.lax.scan`: `32 passed in 9.55s` (from `85.85s`, `8.99x`); `2` pts left for Étude #4/#7 & XML tail.
  - **`G01`/`G02`/`G05` (`2+2+1=5`, `gdss_g01_g05_skills_receipt.json`):** Aligned 5 skills, refreshed `HARNESS_MANIFEST.json`, compressed `17` skills `670L/28,606B -> 657L/28,242B`, added `_audit_skill_pack` + planted controls in `tests/test_sync_skills_check.py` (`46 passed`).
- **Prior `B-2026-12-03-4` (`8/100`):** `C01=3`, `B01=2`, `B02=3` (`v0512/` 6-doc pack); `v0.5.11` `b6af88d5` (`main` `f76c9e00`).

## Latest block receipt

- **`B-2026-12-03-5` (`2026-12-04`, `broad` `9,410` passed / `64` skipped / `0` failed):** `P-055` (`FIXED`, `16/16`), `P-053` (`CLOSED — NOT_REPRODUCED`), `C03` OOM (RTX A4000 `1` passed), `C02` shared JIT cache, `G03` HH (`8.99x`), `G01`/`G02`/`G05` skills; `28/100`.

## Broken or in flight

- **Ready `B-2026-12-03-6`:** `C03` `spikes`-only probe xfer (`1` pt), `C04` `T-F5-tune`, `G03` Étude #4/#7 & XML tail (`2` pts), `G04`, `E01`/`E02`/`E04`, `F02–F05`, `T-R28`.
- **Owner-gated (`v0_5_12_owner_decision_packet.md`):** `S0`, `E1–E5`, `G1–G4`, `S1–S4`, `O-GPU`. **Preserved:** `task-pbtransfer` (`11H`, `HNXJ/jomission` `dev@6aab7f4e`, `24 CS/EX` + `O-1..O-9`); `Cut 2`, `(b),(f)`, `11C`, `11G` in `0.5.13`; `T-FIG05`/`T-MAC` (`vmac`); `_wt/jaxfne/_temp_gpures`, `_temp_jaxfne_bd37s` admin entry.

## Open decisions for the owner

Queue: `open_stack.md` (`O-0512` -> `v0_5_12_owner_decision_packet.md`: `S0`, `E1–E5`, `G1–G4`, `S1–S4`; plus `O-GPU`, `O-FIG05`, `O-AIDOC`, `O-1..O-4, O-6, O-8, O-9`).

## Next

1. Run `B-2026-12-03-6` autonomous work (`C03` probe xfer, `C04`, `G03` tail, `G04`, `E01`/`E02`/`E04`, `F02–F05`) beside Hamm's `O-0512` rulings, then execute owner-gated `A`/`B`/`D03–D04`/`F01` + Checkpoint 2 (`Sonnet` critic / `Neon` auditor).
2. Code pushes to `dev`: `python scripts/run_test_gate.py broad` in `git clone --shared` (`PYTEST_XDIST_AUTO_NUM_WORKERS=6`, CPU) + outside review. No tag, `main`, or PyPI without Hamm's exact-SHA go.

## Generated files and their checks

| File | Generator | Check |
|---|---|---|
| `dashboard/notebooks/*.html`, `index.json` | `scripts/export_dashboard_notebook.py` | `tests/test_export_dashboard_notebook.py` |
| `dashboard/data/replications.json` | `scripts/build_dashboard_data.py` | `--check` (`Dashboard`) |
| `dashboard/figures/*.png`, `manifest.json` | `scripts/build_dashboard_figures.py` | `--check` (`Dashboard`) |
| `docs/start/replications.md` | `scripts/generate_replications_page.py` | `--check` (`Dashboard`) |
| `docs/_static/atlas*/**.html` (untracked) | `scripts/build_docs_assets.py --build` | `--check`, `tests/test_build_docs_assets.py` |
| `docs/start/gallery.md` | `scripts/generate_gallery.py` | `--check`, `tests/test_generate_gallery.py` |
| `docs/reference/errors.md` | `scripts/generate_errors_index.py` | `--check`, `tests/test_generate_errors_index.py` |
| `artifacts/assurance/api_contracts/public_surface_contract_v0413.json` | `scripts/generate_public_surface_contract.py` | `tests/test_public_surface_contract_v0413.py` |

## Environment

- vlix (`/mnt/e/repos/jaxfne`): `~/.venvs/jaxfne` (Py 3.14.4, jax 0.10.2 GPU), `~/.venvs/py315`, `~/.venvs/b3`. Suites: `JAX_PLATFORMS=cpu`, `TMPDIR` off `/tmp`. Remote `git@github.com:HNXJ/jaxfne.git`: 0 debt branches (`dev`, `gh-pages`, `main`).
