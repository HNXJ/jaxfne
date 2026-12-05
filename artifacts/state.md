# state

Stamp: jaxfne@dev@0a2f0438+B-2026-12-03-8 (`v0.5.11` `100/100`; `0.5.12` `71/100` post-audit, `S0`/`E1–E5`/`G1–G4`/`S4` executed) · 2026-12-04
Target milestone: 0.5.12 (ratified `S0` Pick A; source & PyPI aligned at `0.5.11` per `current_release_authorities.json`)

Overwritten each session; git and the gates win over this file. Exact `0.5.11` record: `artifacts/release/v0_5_11_release_receipt.json`.

## Works (with evidence)

- **Block `B-2026-12-03-8` (`71/100` verified, `CODE_SHA = 0a2f0438`, non-writer `research` `ACCEPT`, `broad` `9,456` passed / `66` skipped / `0` failed in shared clone, live GPU `16` passed / `0` failed):**
  - **GPU statistical equivalence (`tests/test_gpu_qualification_g1_g3.py`):** Added `paired_verdict_equivalence_check` (`90%/95%` paired CIs + exact Clopper-Pearson upper bound + symmetric high-flip falsifier); `5/5` pass on live RTX A4000 (`HF`).
  - **`B05` (`+4 -> B: 15/15`, `GPU_B05_SUMMARY.md`, `b05_gpu_grid_summary.json`):** Executed all `132` `Regime D` GPU cells (`present=264, missing=0, problems=0`; `287/287 VALID`), `26` `Regime HF` cells (`49/49 VALID`, proving `9.30x` deterministic scatter penalty at `M1_N10000_f32`), and `3` `Regime HI` cells (`26/26 VALID`). Peak VRAM `6,561.58 MB` (`38.2%` of `16 GiB`), compile/construct dominates -> `$0` hardware spend now.
  - **`C04` (`+4 -> C: 15/15`, `gdss_c04_tune_batch*_receipt.json`):** Opt-in `Model.tune(..., batch_candidates=True)` via `jax.jit(jax.vmap(...))` (`N=1000, K=16`: `-66.59%` CPU / `-18.80%` GPU; `N=100`: `23.4–26.0x` CPU / `19.3–21.8x` GPU), `11/11` CPU & GPU parity pass.
  - **`G03` (`+1 -> 2/3, G: 9/10`, `gdss_g03_suite_tail_receipt.json`):** `PYTEST_XDIST_ARGS` `--dist worksteal` (`-4.69%` on 225 heavy tests); `simulate_laminar_trials` `lax.map` (`50/50` pass, Étude #4/#7 `207.06s->207.07s` neutral).
  - **`E01`/`E02`/`E04`/`F01` (`+9`):** `E01` (`+3`) deduplicated `is_finite_real_scalar`, `delay_steps_from_ms(allow_zero=...)`, `_run_optax_clipped_loop`, and `_prepare_seed_batch_common`/`_run_cached_lax_map`; `E02` (`+2`) fixed `runtime_report()` `x64_enabled` & extended `test_consumption_gate_055.py` to `Configuration`/`NeuronalTensor` + 5 families; `E04` (`+2`) standardized `field/value/fix` diagnostics (`test_error_diagnostics_e04.py` `4/4`, `errors.md` `2,642` sites); `F01` (`+2`, `S4`) landed `T-AI-DOC` in `README.md` & `scope_and_status.md` (`mkdocs --strict` `0`).
- **Prior `B-2026-12-03-7` (`53/100`, `f3079b39`):** `B03` (`+3`), `B04` (`+3`), `C03` (`+1 -> 4/4`), `G04` (`+2`), Neon `A01–A05` closures.
- **Prior `B-2026-12-03-6` (`44/100`, `ea30f677`):** `A01–A05` (`+16`); **`B-2026-12-03-5` (`28/100`, `e807d23e`):** `P-055`/`P-053`/`C02`/`C03`/`G01`/`G02`/`G03`/`G05`; `v0.5.11` `b6af88d5` (`main` `f76c9e00`).

## Latest block receipt

- **`B-2026-12-03-8` (`2026-12-04`, `0a2f0438`, `broad` `9,456` passed / `66` skipped / `0` failed, GPU `16` passed):** `B05` (`+4`), `C04` (`+4`), `G03` (`+1`), `E01` (`+3`), `E02` (`+2`), `E04` (`+2`), `F01` (`+2`); `71/100`.

## Broken or in flight

- **Next autonomous queue (`B-2026-12-03-9`):** `D03` (`P-052` `S3`), `F02–F05` docs parity, `A06` (`T-94` R20/R21 `S1`), `A07` `T-R28`, `E03`/`E05`, `G03` remaining `1` pt, `H01–H04`.
- **Owner-reserved:** `S2` (`T-90`/`P-056` `S08`), `pynwb_compat.py` (`fact_stack.md:43`, zero-caller audit done), and `R8` Stage B release actions (`main`, tag, Release, PyPI). **Preserved:** `task-pbtransfer` (`11H`, `HNXJ/jomission` `dev@6aab7f4e`, `24 CS/EX` + `O-1..O-9`); `Cut 2`, `(b),(f)`, `11C`, `11G` in `0.5.13`; `T-FIG05`/`T-MAC` (`vmac`).

## Open decisions for the owner

Queue: `open_stack.md` (`O-0512` remaining `S1`/`S3`/`S2`/`pynwb_compat.py`/`R8`, `O-FIG05`, `O-1..O-4, O-6, O-8, O-9`).

## Next

1. Execute `D03` (`P-052`), `F02–F05`, `A06`/`A07`, `E03`/`E05`, `G03` tail, `H01–H04`, preserving `S2`/`pynwb_compat.py`/`R8` for Hamm.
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
