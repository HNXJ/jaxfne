# state

Stamp: jaxfne@dev@b6af88d5 (post-RC stamp on dev; exact Stage A `RC_SHA`: `b6af88d5`, tree `a94efeea`) · 2026-12-03 · Block B-2026-12-03-2 closed (`0.5.11` RC `94/100`, Gates 1–4 PASS; Gate 5 held for Hamm)
Target milestone: 0.5.11 (source version: 0.5.11 RC; live PyPI still 0.5.10; Stage B held for Hamm)

Overwritten each session; git and the gates win over this file. The 0.5.10 release record is this file at c6e68603.

## Works (with evidence)

- 0.5.10 published 2026-12-01 (`3e8af3bb`, `main` `e44462f8`, `90.5/90.5`, `v0_5_10_release_receipt.json`). Stage B for `0.5.11` held until Hamm authorizes PR/tag `v0.5.11`/Release/`publish.yml` at `b6af88d5`.
- `0.5.11` Stage A RC (`b6af88d5`, `a94efeea`): `release_ci.yml` [`47192443493`](https://github.com/HNXJ/jaxfne/actions/runs/47192443493) `success` (all 7 jobs: `3.11` `8888/8953` `0` failed, `3.15` `8900/8953` `0` failed, `paper-lanes`, `publication`, `release-build` whl `c8d064ff...`/sdist `fa88b597...`, `release-gate`); local `broad` (`3.14.4`, `jax 0.10.2`, `xdist=6`) `8837+538=9375` passed, `64` skipped, `0` failed (`514a02df...`); `mkdocs --strict` `0`; `run_test_gate.py rc` PASS (`1647c3e7...`, `pre_release_subsumes_ci=true`, `47192443493` reuse, `0.5.11` wheel smoke OK); `release_body --tag v0.5.11 --check` PASS (`c1076151...`).
- B2/B3 CPU: `artifacts/runs/benchmark/b2_0510/` (155 VALID, 0 INVALID); GPU half: task-b2gpu. Workflow: PREE+GDSS default.
- Hosted CI: `release_ci.yml` only (`main` push/PR, dispatch; Python 3.11, 3.15); `publish.yml` disabled_manually.

## Latest block receipt (earlier ones: this file's git history)

- B-2026-12-03-2 · PREE+GDSS · `RC_SHA = b6af88d5` (`2699` files <= `2988`/`2828` goal). Applied Hamm D1–D5: `goal_stack.md` D1 + scoped `G-5`; `Net`/`Config` `"retained; removal unscheduled"` (`public_surface.py`, `__init__.py`, `neuronal_tensor.py`, `public_surface_contract_v0413.json`, `test_net_config_deprecation_wording_unscheduled`); Cut 2 + `task-reviewfu (b),(f)` moved to `0.5.13`; `O-0511` closed; `task-pbtransfer` decoupled (`24 CS/EX` + `O-1..O-9` preserved); `O-R04` D5 recorded. Bumped `0.5.11` (`manifest.json`/`gallery.md` via `build_docs_assets`, assembled `12` fragments). Isolated `test_poisson_drive_list.py` from `jax 0.10.2` `PjitFunctionCache(8192)` saturation. Dual-model audits Neon (`ed4f5e3c...`) & Sonnet (`de1f0379...`) both `NON-BLOCKING` (`/mnt/f/warehouse/jaxfne/rc_b6af88d5/`).

## Broken or in flight

- Stage B (`0.5.11` Gate 5, `0/6`): awaits Hamm go on `b6af88d5` (`main` PR, tag `v0.5.11`, Release, `publish.yml`, post-publish sync).
- T-MATCH: `0.5.11` `O-R04` scoped local exception accepted (Hamm D5; hosted `3.11`/`3.15` passed `47192443493`); local 3.11 needs `sudo`/`uv`: Hamm.
- T-FIG05, T-MAC: macOS validation blocked on Mac (`vmac` unreachable). `task-gpunondet`: CPU gates; `O-GPU` in `0.5.12`.
- Worktrees: `_wt/jaxfne/_temp_gpures` (detached 06a1b807), `_temp_jaxfne_bd37s` admin entry (never `git worktree prune`).

## Open decisions for the owner

Canonical rows: `open_stack.md` (`O-FIG05`, `O-AIDOC`, `O-GPU`, `O-1..O-4`, `O-6`, `O-8`, `O-9` until jomission accepts), `task-reviewfu` `(b),(f)` (`0.5.13`), `task-filebudget` Cut 2 (`0.5.13`), and Stage B Gate 5 go for `0.5.11` at `b6af88d5`.

## Next

1. Stage B `0.5.11` ONLY on Hamm's per-SHA go (`b6af88d5`), then `0.5.12` (`task-ephaptic`, `T-94` R20/R21, `O-GPU` -> `task-b2gpu`) / `0.5.13` / `task-pbtransfer` cleanup.
2. Code pushes to `dev`: `python scripts/run_test_gate.py broad` in a `git clone --shared` (`PYTEST_XDIST_AUTO_NUM_WORKERS=6`, CPU) + outside review. No tag, `main` or PyPI without Hamm's exact-SHA go.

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

- vlix, checkout `/mnt/e/repos/jaxfne`: `~/.venvs/jaxfne` (Python 3.14.4, jax 0.10.2 GPU, jaxfne editable),
  `~/.venvs/py315` (Python 3.15.0, jax 0.11.2), `~/.venvs/b3` (baselines). Run suites with `JAX_PLATFORMS=cpu` and
  `TMPDIR` off `/tmp`. No Chrome (kaleido tests skip). `origin` is HTTPS: push via `git@github.com:HNXJ/jaxfne.git`.
- Other hosts: Windows side, WSL `~/venv_jaxfne` (brian2, NEST), macOS (unreachable); warehouse `/mnt/f/warehouse/jaxfne`.
- Remote: 0 debt branches (`dev`, `gh-pages`, `main` only; cleaned from 9 on 2026-12-01).
