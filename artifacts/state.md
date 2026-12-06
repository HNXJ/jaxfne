# state

Stamp: jaxfne@dev@2ba24a4d (`v0.5.13` **PUBLISHED & CLOSED** `2026-12-06`; release-cycle stopped) · 2026-12-06
Version: 0.5.13
Target milestone: release-cycle stopped (`v0.5.13` at `64531e43` / PyPI; no `0.5.14` without evidenced downstream need)

Overwritten each session; git and the gates win over this file. Exact receipts: `artifacts/release/v0_5_13_release_receipt.json`, `artifacts/release/v0_5_12_release_receipt.json`, `artifacts/programme/design/plans/v0513/campaign_0513_plan.md`.

## Works (with evidence)

- **`v0.5.13` Gate 5 Publication (`2026-12-06` UTC, `RC_SHA = 64531e43`, tree `100790a8`, tag `v0.5.13` `3ecdf83f`, `main` PR `#141` `688268b6`, PyPI `0.5.13` via `publish.yml #47605799002` then `disabled_manually`):** PyPI SHA-256s equal `release_ci.yml #47595404057` (`7/7 PASS`) artifact `15966707943` (`.whl` `dfa7d9f9...`, `.tar.gz` `f8417681...`); `broad` `9,509 passed / 67 skipped / 0 failed`, `examples` PASS, live CUDA `124 passed / 0 skipped`, `132/132` `Regime HI` B05, fresh-venv `pip install jaxfne==0.5.13` OK (`/mnt/f/warehouse/jaxfne/rc_64531e43/pypi_fresh_venv.log`), `research` & `Pro` `ACCEPT`.
- **Portfolio & Downstream Handoffs (`2026-12-06`, `5d89b1a4`):** Reconciled `ocma_jaxfne_0.5.10-0.5.15.md` and `release_plan_0.5.9-0.6.0.md`; retained 5-block operational case study in `HNXJ/ocma` (`2e3e73df`, non-comparative); delivered LANSA/Herrera $N_\star$ handoff to `HNXJ/jomission@_temp_herrera_transfer_20261205` (`4dd1d101`, `e48bedf8`, `jchat` `49a61415`); appended `jaxfne` public Gate 5/GDSS scroll + insights to `HNXJ/jynx` (`889ac22d`); `P-056` preserved `BOUNDED — DEEP_POWER_PRESENT_NO_RHYTHMIC_PEAK` (`p056_s08_column_receipt.json`); `pynwb_compat` `DeprecationWarning` (`0.5.13->0.6.0`, `0.5.x` behavior preserved).
- **Publication Prep & Demand-Driven Collaboration (`2026-12-06`):** Completed non-owner JOSS prerequisites (`paper/paper.md` `v0.5.13`, `paper/paper.bib` `Pronneke2015`, `joss_paper_preview.pdf`), drafted `G-0` synthesis (`g0_scientific_synthesis_and_negatives_2026-12-06.md`) and consolidated owner packet (`g0_owner_decision_packet_2026-12-06.md`), verified `G-0` gates (`build_manuscript.py` `4.8 MB`, `check_manuscript_claims` `34/34`, `98 passed, 1 skipped`). Queued `jchat` asks (distinct from acknowledged requirements): `p-ocma` (`c7d94201`) and `p-jomission/@lansa` (`1c6e8453`, `jaxfne.fields.kernel_lfp` Route A check).
- **Prior published baseline (`2026-12-05`, `v0.5.12`, `9acdebe6` / PyPI, `main` `c818896c`, `99/100`):** `v0_5_12_release_receipt.json`; `v0.5.11` (`b6af88d5`); `v0.5.10` (`3e8af3bb`).

## Broken or in flight

- **PR `#139`:** Merged into `dev` at `b78af18b`; remote branch `_temp_joss_fast_track_20261204` (`3c0d2817`) remains on `origin`.
- **Deferred / preserved boundaries:** `task-pbtransfer` (`11H`, `HNXJ/jomission` unmerged -> `24 CS/EX` + `O-1..O-9` preserved verbatim); `Cut 2`, `(b),(f)`, `11C`, `11G`, `T-FIG05`/`T-MAC`; `67` CPU skips, bounded GPU scope, unresolved `P-056` rhythmic generation, active `jomission` simulation hold, untested comparative OCMA efficiency.

## Open decisions for the owner

Queue: `open_stack.md` (`O-FIG05`, `O-1..O-4, O-6, O-8, O-9`).

## Next

1. **Release-cycle stopped (`2026-12-06`):** `v0.5.13` closed; initiate further JaxFNE development only on an evidenced scientific or engineering requirement from LANSA/`jomission`, `jnwb`, or `ocma`.
2. Code pushes to `dev`: `python scripts/run_test_gate.py broad` in `git clone --shared` (CPU) + outside review. No tag, `main`, or PyPI without Hamm's exact-SHA go.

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

- vlix (`/mnt/e/repos/jaxfne`): `~/.venvs/jaxfne` (Py 3.14.4, jax 0.10.2 GPU), `~/.venvs/py315`, `~/.venvs/b3`. Suites: `JAX_PLATFORMS=cpu`, `TMPDIR` off `/tmp`. Remote `git@github.com:HNXJ/jaxfne.git`: `dev`, `gh-pages`, `main`, `_temp_joss_fast_track_20261204`.
