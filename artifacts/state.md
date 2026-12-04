# state

Stamp: jaxfne@dev@ea30f677+B-2026-12-03-6 (`v0.5.11` `100/100`; `0.5.12` `44/100` post-audit, `S0` Pick A) · 2026-12-04
Target milestone: 0.5.12 (ratified `S0` Pick A; source & PyPI aligned at `0.5.11` per `current_release_authorities.json`)

Overwritten each session; git and the gates win over this file. Exact `0.5.11` record: `artifacts/release/v0_5_11_release_receipt.json`.

## Works (with evidence)

- **Block `B-2026-12-03-6` (`44/100` verified, `CODE_SHA = ea30f677`, non-writer `ACCEPT`, `broad` `9,418` passed / `64` skipped / `0` failed in shared clone):**
  - **`A01–A05` (`task-ephaptic` `E1–E5` Pick A = `+16`, `task_ephaptic_a01_a05_receipt.json`):**
    - `A01` (`4`): LIF ZOH `expm1` injection (`-tau_m * expm1(-dt / tau_m) * bias`, scan-hoisted in `emitters_lif.py`) + finite positive non-bool `tau_m_ms`/`dt_ms` guards across `emitters_lif.py` and `_construct_lif.py` (`TracerArrayConversionError`-safe).
    - `A02` (`4`): Uniform 1-step post-reset `HDPRuleContext` across all 4 closures in `_hdp_registrable_kernel.py`, `b_init == aux_init` precondition (`hdp_rule.py`), updated `superpose_hdp_rules` docstring (`hdp_rules_ephaptic.py`).
    - `A03` (`1`): `"ephaptic_field"` unambiguous distance-weighted lateral voltage coupling docs + `normalize="row"` (`hdp_rules_ephaptic.py`).
    - `A04` (`5`): AdEx `drive_bias` (`I = C_pF * b`, JIT-safe `C_pF > 0` check, `source_feedback` kept distinct in `emitters_adex.py`), `Model.simulate()` HDP wiring (`_construct_adex.py`, `_model_simulate.py`) with 10-item fail-closed refusal matrix, `_ADEX_HDP_CONSUMED_KEYS` (`P-069`), and `_last_hdp_diag` parity across LIF/Izhikevich/AdEx.
    - `A05` (`2`): `tests/test_ephaptic_unified_0512.py` (`9 passed in 9.47s` CPU), `tests/test_hdp_discrete_map_dt.py` (`10 passed in 9.67s` CPU), legacy pin updates (`test_hdp_rules_ephaptic.py`, `test_hdp_family_g3.py`, `test_simulate_seed_determinism.py`), `docs/reference/errors.md` (`2639` raise sites in `121` modules).
- **Block `B-2026-12-03-5` (`28/100`, `e807d23e`, `broad` `9,410` passed / `0` failed):** `P-055` (`D01=4`, `FIXED` `16/16`), `P-053` (`D02=3`, `CLOSED — NOT_REPRODUCED`), `C03` (`3/4` OOM fixed), `C02` (`4/4` shared JIT cache), `G03` (`1/3` HH `8.99x`), `G01`/`G02`/`G05` (`5`).
- **Prior `B-2026-12-03-4` (`8/100`):** `C01=3`, `B01=2`, `B02=3` (`v0512/` 6-doc pack); `v0.5.11` `b6af88d5` (`main` `f76c9e00`).

## Latest block receipt

- **`B-2026-12-03-6` (`2026-12-04`, `ea30f677`, `broad` `9,418` passed / `64` skipped / `0` failed):** `task-ephaptic` `A01–A05` (`E1–E5` Pick A); `44/100`.

## Broken or in flight

- **Next autonomous queue:** `B03–B05` (`G1–G4` Pick A), `A06` (`T-94` R20/R21 `S1` Pick A), `D03` (`P-052` `S3` Pick A), `F01` (`T-AI-DOC` `S4` Pick A), `C03` probe xfer (`1` pt), `C04` `T-F5-tune`, `G03` Étude #4/#7 & XML tail (`2` pts), `G04`, `E01–E05`, `F02–F05`, `A07` `T-R28`.
- **Owner-reserved:** `S2` (`T-90`/`P-056` `S08`), `pynwb_compat.py` (`fact_stack.md:43`), and `R8` Stage B release actions (`main`, tag, Release, PyPI). **Preserved:** `task-pbtransfer` (`11H`, `HNXJ/jomission` `dev@6aab7f4e`, `24 CS/EX` + `O-1..O-9`); `Cut 2`, `(b),(f)`, `11C`, `11G` in `0.5.13`; `T-FIG05`/`T-MAC` (`vmac`).

## Open decisions for the owner

Queue: `open_stack.md` (`O-0512` remaining `G1–G4`/`S1–S4`, `O-GPU`, `O-FIG05`, `O-AIDOC`, `O-1..O-4, O-6, O-8, O-9`).

## Next

1. Continue `0.5.12` PREE+GDSS packages (`B03–B05`, `C03` tail/`C04`, `G03` tail/`G04`, `E01–E05`, `F01–F05`, `A06`/`A07`, `D03`), preserving `S2`/`pynwb_compat.py`/`R8` for Hamm.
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
