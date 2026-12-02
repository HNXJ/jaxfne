# state

Stamp: jaxfne@dev@5573cb12 · 2026-12-01 · O-LAYERS 1a/2a/3a + roadmap/dashboard/stacks landed
Version: 0.5.11

Overwritten each session; git and the gates win over this file. The 0.5.10 release record is this file at c6e68603.

## Works (with evidence)

- 0.5.10 published 2026-12-01: tag v0.5.10 on 3e8af3bb, GitHub Release, PyPI, `main` e44462f8 (PR #136 merge, the
  tagged tree). Receipt `artifacts/release/v0_5_10_release_receipt.json`: Gates 1-5, R04 by acceptance exception
  (Hamm 2026-12-01). Checklist 90.5/90.5 (`etudes/meta/plans/release_plan_0.5.9-0.6.0.md`).
- Last broad gate: 5573cb12 (clone, CPU, Python 3.14, jax 0.10.2, xdist=6): 8686 passed, 50 skipped, 0 xfailed, 0 failed, 9 lanes PASS, rc 0. `jaxfne/`+`tests/`+`docs/`+`scripts/` current at `5573cb12`.
- B2/B3 scored run, CPU: `artifacts/runs/benchmark/b2_0510/` (155 VALID, 0 INVALID, 0 UNKNOWN); GPU half: task-b2gpu.
- Hosted CI: `release_ci.yml` only (main push/PR, dispatch; Python 3.11, 3.15); `publish.yml` disabled_manually,
  enabled for one Release event. `dev` is gated locally (Hamm 2026-11-28).
- Workflow: PREE+GDSS is the default (Hamm 2026-12-01; `AGENTS.md`; jarness `dev` d6b854f, `main` ca42be7 installed).

## Latest block receipt (earlier ones: this file's git history)

- B-2026-12-01-9 · PREE · medium · O-LAYERS 1a, 2a, 3a (`33223424`, errors+P-025 `5573cb12`). Shared `_resolve_area_layer_names` / `_filter_positions_by_area_layers` in `connectivity.py` for `_select_indices`, `_interarea_W`, `connect()` `(model_idx, orig_area)`. Red-first 14 fail->293 pass (17 files); 3/3 mutants killed; probe selftest OK + 11 files 182 pass/569 calls/0 diffs; non-writer ACCEPT; broad `5573cb12` PASS.
- B-2026-12-01-10 · GDSS+PREE · Hydrogen worker (`6b8523f7`). Unified roadmap `0.5.11-0.5.15` (`ocma_jaxfne_0.5.10-0.5.15.md`, `release_plan_0.5.9-0.6.0.md`); updated dashboard `sources.json` (roadmap), `replications.json`, `docs/start/replications.md`; sorted `todo_stack`/`open_stack`; dashboard 105 pass/2 skip, record integrity 281 pinned/0 violations, non-writer ACCEPT.

## Broken or in flight

- T-MATCH: no broad-gate receipt on Python 3.11 (R04 by exception for 0.5.10); needs a local 3.11 (sudo or uv): Hamm.
- T-FIG05, T-MAC: the fig05 re-freeze and macOS validation need the Mac; vmac unreachable 2026-11-23.
- task-gpunondet: GPU broad pytest at 29db4b15 read 116 failed, all pass on CPU; matrix in the todo row; WIP
  `_temp_pincontract` 6015b92c (CPU-scoped pins); 3 calls left in O-GPU. Gates run on CPU.
- Worktrees: `_wt/jaxfne/_temp_pincontract`, `_wt/jaxfne/_temp_gpures` (detached 06a1b807), and the partial admin
  entry `_temp_jaxfne_bd37s` (prunable; repair from Windows or Hamm decides). Never `git worktree prune` here.
- Held for Hamm (audit 2026-11-21): `jit="auto"` always-jit; compact receipt JSON; atlas `lfp.html` time axis;
  results_reconstruction drafts. CAMINOS E1 not equivalent (oracle kept).

## Open decisions for the owner

Canonical rows: `open_stack.md` (O-0511: goal-text ratification, cut 2's preconditions, `Net`/`Config` text;
O-FIG05, O-AIDOC, O-GPU, O-1 to O-4, O-6, O-8, O-9 until jomission accepts).
Also the todo owner queue, `task-reviewfu` (b), (f), and `artifacts/programme/design/plans/solmind/solmind_0510_plan.md` §9, §10.3.

## Next

1. Ready Package 11A (0.5.11): `task-annrecurse`, `task-p076parity`, `task-reviewfu` (s),(h),(k),(a),(c-text),(d),(i),(l),(q),(r), `task-crlfwriters`; `task-0511plan`; `task-filebudget`; `task-pbtransfer` on jomission's reply.
2. Code pushes to `dev`: `python scripts/run_test_gate.py broad` in a `git clone --shared` at HEAD (`PYTEST_XDIST_AUTO_NUM_WORKERS=6` under 96 GB RAM cap, CPU) at 0 failed, and an outside review. No tag, `main` or PyPI without Hamm's exact-SHA go.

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
- Remote: 8 `_temp_*` branches (`git ls-remote`, 2026-12-01), merged state not checked: debt to resolve.
