# state

Stamp: jaxfne@dev@f76c9e00+sync (`v0.5.11` published `100/100` on `b6af88d5`, `main` `f76c9e00`, PyPI `0.5.11`) · 2026-12-03 · Next campaign: `0.5.12` (proposed)
Target milestone: 0.5.12 (proposed; source & PyPI aligned at `0.5.11` per `current_release_authorities.json`)

Overwritten each session; git and the gates win over this file. Exact `0.5.11` record: `artifacts/release/v0_5_11_release_receipt.json`.

## Works (with evidence)

- **`0.5.11` published `2026-12-03` (`100/100`):** Annotated tag `v0.5.11` (`d145933a`) on `b6af88d5` (`a94efeea`); GitHub Release [`v0.5.11`](https://github.com/HNXJ/jaxfne/releases/tag/v0.5.11); `publish.yml` (`279583621`) enabled -> run `47231182330` uploaded exact `47192443493` `release-dist` bytes -> immediately `disabled_manually`; PyPI `jaxfne==0.5.11` SHA-256 verified (`whl c8d064ff...`, `sdist fa88b597...`) + fresh Python 3.14.4 venv install/import/`pip check`/smoke PASS (`/mnt/f/warehouse/jaxfne/rc_b6af88d5/pypi_fresh_venv.log`); PR `#138` (`47231504795` `success`) merged to `main` `f76c9e00` (`origin/main^{tree} == a94efeea`).
- **`0.5.11` Stage A RC qualification (`b6af88d5`):** Hosted `release_ci.yml` `47192443493` `7/7` `success` (`3.11` `8888/8953`, `3.15` `8900/8953`, `0` failed); local `broad` (`9375` passed, `64` skipped, `0` failed, `514a02df...`) + `mkdocs --strict` `0`; `run_test_gate.py rc` PASS (`1647c3e7...`); Neon (`ed4f5e3c...`) & Sonnet (`de1f0379...`) `NON-BLOCKING`.
- B2/B3 CPU: `artifacts/runs/benchmark/b2_0510/` (155 VALID, 0 INVALID); GPU half: `task-b2gpu`. Workflow: PREE+GDSS.
- Hosted CI: `release_ci.yml` only (`main` push/PR, dispatch; Python 3.11, 3.15); `publish.yml` `disabled_manually`.

## Latest block receipt (earlier ones: this file's git history)

- **Gate 5 `0.5.11` publication (2026-12-03):** Published `v0.5.11` (`100/100`), merged `main` `f76c9e00` -> `dev`, updated `PUBLISHED_PYPI_VERSION = "0.5.11"`, `install.md`, `colab.md`, `v0_5_11_release_receipt.json` (pinned in `record_hashes.json`), `current_release_authorities.json` (`0.5.11`), `release_plan_0.5.9-0.6.0.md` (`100/100`), `todo_stack.md` (`task-pbtransfer` `24 CS/EX` + `O-1..O-9` preserved).

## Broken or in flight

- Next proposed campaign **`0.5.12`** (theory/GPU/model fidelity): `task-ephaptic`, `T-94` R20/R21, `task-gpunondet` (`O-GPU`) -> `task-b2gpu`, `T-F5-tune`, `T-90` (P-056), `T-R28`. Non-owner `task-pbtransfer` (`11H`) remains decoupled awaiting `HNXJ/jomission` destination merge.
- T-MATCH: `0.5.11` `O-R04` closed by scoped local exception; local 3.11 needs `sudo`/`uv` (Hamm). T-FIG05, T-MAC blocked (`vmac` unreachable).
- Worktrees: `_wt/jaxfne/_temp_gpures` (detached `06a1b807`), `_temp_jaxfne_bd37s` admin entry (never `git worktree prune`).

## Open decisions for the owner

Canonical rows: `open_stack.md` (`O-GPU`, `O-FIG05`, `O-AIDOC`, `T-94` S17 R20/R21 prereg, `task-ephaptic` unit/lag ruling, `O-1..O-4`, `O-6`, `O-8`, `O-9` until jomission accepts), `task-reviewfu (b),(f)` & Cut 2 (`0.5.13`).

## Next

1. Execute ready non-blocked work in `0.5.12` / `task-pbtransfer` coordination (`dev`), respecting `P-055` (`REJECT`), tolerances, and GPU bounds; present concise owner packet for `task-ephaptic` (`mV/ms` + 1-step lag) and `O-GPU`.
2. Code pushes to `dev`: `python scripts/run_test_gate.py broad` in a `git clone --shared` (`PYTEST_XDIST_AUTO_NUM_WORKERS=6`, CPU) + outside review. No tag, `main`, or PyPI without Hamm's exact-SHA go.

## Generated files and their checks

| File | Generator | Check |
|---|---|---|
| `dashboard/notebooks/*.html`, `index.json` | `scripts/export_dashboard_notebook.py` | `tests/test_export_dashboard_notebook.py` |
| `dashboard/data/replications.json` | `scripts/build_dashboard_data.py` | `--check` (workflow `Dashboard`) |
| `dashboard/figures/*.png`, `manifest.json` | `scripts/build_dashboard_figures.py` | `--check` (workflow `Dashboard`) |
| `docs/start/replications.md` | `scripts/generate_replications_page.py` | `--check` (workflow `Dashboard`) |
| `docs/_static/atlas*/**.html` (untracked) | `scripts/build_docs_assets.py --build` | `--check`, `tests/test_build_docs_assets.py` |
| `docs/start/gallery.md` | `scripts/generate_gallery.py` | `--check`, `tests/test_generate_gallery.py` |
| `docs/reference/errors.md` | `scripts/generate_errors_index.py` | `--check`, `tests/test_generate_errors_index.py` |
| `artifacts/assurance/api_contracts/public_surface_contract_v0413.json` | `scripts/generate_public_surface_contract.py` | `tests/test_public_surface_contract_v0413.py` |

## Environment

- vlix, checkout `/mnt/e/repos/jaxfne`: `~/.venvs/jaxfne` (Python 3.14.4, jax 0.10.2 GPU, jaxfne editable), `~/.venvs/py315` (Python 3.15.0, jax 0.11.2), `~/.venvs/b3` (baselines). Run suites with `JAX_PLATFORMS=cpu` and `TMPDIR` off `/tmp`. No Chrome. Push via `git@github.com:HNXJ/jaxfne.git`.
- Remote: 0 debt branches (`dev`, `gh-pages`, `main` only).
