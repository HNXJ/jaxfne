# state

Stamp: jaxfne@dev@29a59d94 · 2026-12-03 · Block B-2026-12-03-1 closed (0.5.11 campaign frozen, figure_env_lock ruff==0.17.6 fix, Neon+Sonnet audits, owner packet; broad PASS at `29a59d94`)
Target milestone: 0.5.11 (source version: 0.5.10; unbumped until Gate 5 / RC go)

Overwritten each session; git and the gates win over this file. The 0.5.10 release record is this file at c6e68603.

## Works (with evidence)

- 0.5.10 published 2026-12-01: tag v0.5.10 on 3e8af3bb, GitHub Release, PyPI, `main` e44462f8 (PR #136 merge, the
  tagged tree). Receipt `artifacts/release/v0_5_10_release_receipt.json`: Gates 1-5, R04 by acceptance exception
  (Hamm 2026-12-01). Checklist 90.5/90.5 (`etudes/meta/plans/release_plan_0.5.9-0.6.0.md`).
- Last broad gate (`29a59d94`, clone, CPU, Python 3.14.4, jax 0.10.2, xdist=6): `8836` passed, `50` skipped, `0` failed, `9` lanes PASS (`538` passed, `14` skipped), `mkdocs --strict` rc `0` (`/mnt/f/warehouse/jaxfne/rc_29a59d94/`). Earlier-SHA/pre-qual (`b56230ad` / `fc8a679a`, `jaxfne/` identical `b56230ad..29a59d94`): `slow` `63/3`, `notebook` `30`, `examples` `18/18`, `py315` (`jax 0.11.2`, 21 suites) `986` passed, `0.5.10` build/twine/smoke `0`. Final `0.5.11` RC qualification waits on bumped RC commit + `release_ci.yml`.
- B2/B3 scored run, CPU: `artifacts/runs/benchmark/b2_0510/` (155 VALID, 0 INVALID, 0 UNKNOWN); GPU half: task-b2gpu.
- Hosted CI: `release_ci.yml` only (main push/PR, dispatch; Python 3.11, 3.15); `publish.yml` disabled_manually,
  enabled for one Release event. `dev` is gated locally (Hamm 2026-11-28).
- Workflow: PREE+GDSS is the default (Hamm 2026-12-01; `AGENTS.md`; jarness `dev` d6b854f, `main` ca42be7 installed).

## Latest block receipt (earlier ones: this file's git history)

- B-2026-12-03-1 · PREE+GDSS · `29a59d94` (`2710` files <= `2988`/`2828` goal). Froze `0.5.11` scope (`jaxfne/` unchanged `b56230ad..29a59d94`); archived Neon adversarial review (`HOLD`, findings resolved/escalated) & Sonnet evidence eval (`/mnt/f/warehouse/jaxfne/rc_fc8a679a/`); fixed `.github/figure_env_lock.txt` (`ruff==0.17.6`, `pip --dry-run` rc 0), `ISSUE_LOG.md:104`, `tfne_replication_lanes_receipt.md` (`b37a5c36`/`9f19c339`), `dashboard/sources.json` (`jansenrit1995.verdict`, `vogels2011`, `mejias2016`), & `replications.md`; reconciled `release_plan_0.5.9-0.6.0.md` + `ocma`; queued `jchat` ask `316e63e6...` (`p-jomission,fixationboat`); wrote `artifacts/release/v0_5_11_owner_decision_packet.md`; non-writer `ACCEPT`; `29a59d94` `broad` PASS (`8836`+`538`) & `mkdocs --strict` rc 0.

## Broken or in flight

- T-MATCH: no broad-gate receipt on Python 3.11 (R04 by exception for 0.5.10); needs a local 3.11 (sudo or uv): Hamm.
- T-FIG05, T-MAC: the fig05 re-freeze and macOS validation need the Mac; vmac unreachable 2026-11-23.
- task-gpunondet: GPU broad pytest at 29db4b15 read 116 failed, all pass on CPU; matrix in the todo row;
  `recorded_on("cpu")` marker landed in `6738caf3`; 3 calls left in O-GPU. Gates run on CPU.
- Worktrees: `_wt/jaxfne/_temp_gpures` (detached 06a1b807), and `_temp_jaxfne_bd37s` admin entry (relocated working copy
  `D:/repos/_jaxfne_bd37s`; repair from Windows or Hamm decides). Never `git worktree prune` here.
- Held for Hamm (audit 2026-11-21): `jit="auto"` always-jit; compact receipt JSON; atlas `lfp.html` time axis;
  results_reconstruction drafts. CAMINOS E1 not equivalent (oracle kept).

## Open decisions for the owner

Canonical rows: `open_stack.md` (O-0511: goal-text ratification, cut 2's preconditions, `Net`/`Config` text;
O-FIG05, O-AIDOC, O-GPU, O-1 to O-4, O-6, O-8, O-9 until jomission accepts).
Also the todo owner queue, `task-reviewfu` (b), (f), and `artifacts/programme/design/plans/solmind/solmind_0510_plan.md` §9, §10.3.

## Next

1. `11D` remaining (`task-ephaptic` in `0.5.12` + `T-94` R20/R21 prereg, both pending Hamm); `11E` (`T-F5-tune`, `T-R28`, `T-90` inputs); `11F` (`task-gpunondet` on `O-GPU` -> `task-b2gpu`); `0.5.13` (`11C`/`11G`); `task-pbtransfer` on jomission reply.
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
- Remote: 0 debt branches (`dev`, `gh-pages`, `main` only; cleaned from 9 on 2026-12-01).
