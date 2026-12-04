# state

Stamp: jaxfne@dev@f3079b39+B-2026-12-03-7 (`v0.5.11` `100/100`; `0.5.12` `53/100` post-audit, `S0`/`E1–E5`/`G1–G3` Pick A) · 2026-12-04
Target milestone: 0.5.12 (ratified `S0` Pick A; source & PyPI aligned at `0.5.11` per `current_release_authorities.json`)

Overwritten each session; git and the gates win over this file. Exact `0.5.11` record: `artifacts/release/v0_5_11_release_receipt.json`.

## Works (with evidence)

- **Block `B-2026-12-03-7` (`53/100` verified, `CODE_SHA = f3079b39`, non-writer `ACCEPT`, `broad` `9,434` passed / `66` skipped / `0` failed in shared clone):**
  - **`B03` (`+3`, `b03_b04_gpu_qualification_receipt.json`):** Closed all `15 R-RESIDUAL_HF` failures (`0` unexpected fails on live RTX A4000 `HF`): host-folded `_trace_decay_dH(..., dt_ms=...)` (`hdp_rule.py`), `R-CODEGEN` (`test_agsdr_log_scale.py` FMA companion), `R-COND` (`test_score_field_invariant_checks.py` cable bound), `R-CPU-ONLY` (`run_test_gate.py:_slow_node_ids`, `test_runtime_backend_device_v0340.py`), `R-FOLD` FMA companions (`test_composition_aspects_054.py`, `test_mcc.py`), and `R-OOM` (`v040_continuous_omission_oddball.ipynb` PASS on `HF`).
  - **`B04` (`+3`, `tests/test_gpu_qualification_g1_g3.py`):** Closed `task-gpunondet` & `O-GPU` (`G1` recursive Higham bounds + `+0.5 pA` AdEx falsifier + live GPU `adex_higham_bound` & `L_v>1` spiking demarcation `5 passed in 107.29s`; `G3` `n=30` paired Izh2003 CUDA vs CPU TOST & McNemar PASS). Unblocked `task-b2gpu` (`B05` `132` GPU cells).
  - **`C03` (`+1 -> 4/4`, `gdss_c03_probe_xfer_receipt.json`):** Added `record_v`/`record_sources` bool flags (`TypeError` on non-bool) to `simulate_edge_recurrent_izhikevich` & `_simulate_edge_recurrent_izhikevich_delayed` (`emitters.py`, `test_c03_spikes_only_xfer.py` `6/6` CUDA pass, `-66.67%` output bytes, `-14.77%` CUDA exec+xfer time).
  - **`G04` (`+2`, `scripts/gdss_telemetry.py`, `tests/test_gdss_telemetry.py`):** Extended matched-SHA (`baseline_sha`/`result_sha`/`environment`/`workload`/`repetitions`/`uncertainty`) GDSS receipt generator, `--check` validator, and `--update-sums` (`11/11` `SHA256SUMS.txt` `OK`).
  - **Neon `A01–A05` defect closures (`3a/3b/4a/4b/4c/4d`):** `_check_dt_ms_jax` + bool-array check (`emitters_lif.py`), `self.params` `hdp_initial_*` refusal + dead branch removal (`_model_simulate.py`), stale docstrings (`_hdp_family_kernel.py`, `emitters_adex.py`, `_model.py`), and `source_feedback`/`with_hdp_initial_state`/`lif_step` JIT tests (`test_ephaptic_unified_0512.py`).
  - **Campaign plan contract fixes (`campaign_0512_plan.md`):** Updated header, `R3` supported-route blocker rule, `§4` DAG, `§5` extended telemetry schema, and removed completed `P-055` compute estimate.
- **Block `B-2026-12-03-6` (`44/100`, `ea30f677`, `broad` `9,418` passed):** `A01–A05` (`+16`, `task-ephaptic` `E1–E5` Pick A).
- **Block `B-2026-12-03-5` (`28/100`, `e807d23e`, `broad` `9,410` passed):** `P-055` (`4`), `P-053` (`3`), `C03` OOM (`3/4`), `C02` (`4`), `G03` HH (`1/3`), `G01`/`G02`/`G05` (`5`).
- **Prior `B-2026-12-03-4` (`8/100`):** `C01=3`, `B01=2`, `B02=3`; `v0.5.11` `b6af88d5` (`main` `f76c9e00`).

## Latest block receipt

- **`B-2026-12-03-7` (`2026-12-04`, `f3079b39`, `broad` `9,434` passed / `66` skipped / `0` failed):** `B03` (`+3`), `B04` (`+3`), `C03` (`+1 -> 4/4`), `G04` (`+2`), Neon `A01–A05` closures; `53/100`.

## Broken or in flight

- **Next autonomous queue (`B-2026-12-03-8`):** `B05` (`task-b2gpu` `132` GPU cells — NOW UNBLOCKED), `C04` `T-F5-tune`, `G03` Étude #4/#7 & XML tail (`2` pts), `E01`/`E02`/`E04`, `F01–F05`, `A06` (`T-94` R20/R21 `S1` Pick A), `A07` `T-R28`, `D03` (`P-052` `S3` Pick A).
- **Owner-reserved:** `S2` (`T-90`/`P-056` `S08`), `pynwb_compat.py` (`fact_stack.md:43`), and `R8` Stage B release actions (`main`, tag, Release, PyPI). **Preserved:** `task-pbtransfer` (`11H`, `HNXJ/jomission` `dev@6aab7f4e`, `24 CS/EX` + `O-1..O-9`); `Cut 2`, `(b),(f)`, `11C`, `11G` in `0.5.13`; `T-FIG05`/`T-MAC` (`vmac`).

## Open decisions for the owner

Queue: `open_stack.md` (`O-0512` remaining `G4`/`S1–S4`, `O-FIG05`, `O-AIDOC`, `O-1..O-4, O-6, O-8, O-9`).

## Next

1. Execute `B05` (`132` GPU cells), `C04`, `G03` tail, `E01`/`E02`/`E04`, `F01–F05`, `A06`/`A07`, `D03`, preserving `S2`/`pynwb_compat.py`/`R8` for Hamm.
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
