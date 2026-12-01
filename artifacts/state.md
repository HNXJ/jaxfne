# state

Stamp: jaxfne@dev@9ff1232d · 2026-12-01
Version: 0.5.11

Overwritten each session; git and the gates win over this file. The 0.5.10 release record is this file at c6e68603.

## Works (with evidence)

- 0.5.10 published 2026-12-01: tag v0.5.10 on 3e8af3bb, GitHub Release, PyPI, `main` e44462f8 (PR #136 merge, the
  tagged tree). Receipt `artifacts/release/v0_5_10_release_receipt.json`: Gates 1-5, R04 by acceptance exception
  (Hamm 2026-12-01). Checklist 90.5/90.5 (`etudes/meta/plans/release_plan_0.5.9-0.6.0.md`).
- Last broad gate: d318b1de (clone, CPU, Python 3.14, jax 0.10.2): 8616 passed, 50 skipped, 0 failed, 9 lanes
  PASS, rc 0. `git diff d318b1de 9ff1232d -- jaxfne/` is one comment (3aadb391, `neuronal_tensor.py`); remote `dev`
  was pushed at 8892c96a after reviews ACCEPT.
- B2/B3 scored run, CPU: `artifacts/runs/benchmark/b2_0510/` (155 VALID, 0 INVALID, 0 UNKNOWN); GPU half: task-b2gpu.
- Hosted CI: `release_ci.yml` only (main push/PR, dispatch; Python 3.11, 3.15); `publish.yml` disabled_manually,
  enabled for one Release event. `dev` is gated locally (Hamm 2026-11-28).
- Workflow: PREE+GDSS is the default (Hamm 2026-12-01; `AGENTS.md`; jarness `dev` d6b854f, `main` ca42be7 installed).

## Latest block receipt (earlier ones: this file's git history)

- B-2026-12-01-3 · PREE, plan and review only · effort high · focus: the 0.5.11 goal list, a route for every
  open item, and an `artifacts/` survey. Baseline 8892c96a, result 9ff1232d. Verified delta: release plan section
  "0.5.11 packages (proposed)" with packages 11A-11O (every todo, open and issue row assigned), proposed goal
  edits and the survey (2987 files, 84.9 MB; `artifacts/` 1610 files, 59.8 MB; cuts 1-3 about 333 files and 24
  MB); no file moved. Evidence: inventory scripts (session scratch); plan review by a second model family at
  fff85cd9, REVISE, read-only, tree unchanged; its points were run or read here before adoption (probe: selector
  forms, drive dtype, fingerprint). Cost: review 577k tokens in, 59k out, 603 s. Failures: the first plan put
  paper mechanics in 0.5.11 and proposed a receipt format the signed prereg forbids; both corrected. Stack
  changes: O-0511; P-079; task-selectors; task-reviewfu (m)-(r); task-m1siegert hypothesis. Next: PREE, effort
  medium, focus 11A items (m), (n), (o) with (p): verified defects in the cache keys, no ruling needed.
  Terminal for the plan itself: DEFERRED_TO_OWNER (O-0511).

## Broken or in flight

- T-MATCH: no broad-gate receipt on Python 3.11 (R04 by exception for 0.5.10); needs a local 3.11 (sudo or uv): Hamm.
- T-FIG05, T-MAC: the fig05 re-freeze and macOS validation need the Mac; vmac unreachable 2026-11-23.
- task-gpunondet: GPU broad pytest at 29db4b15 read 116 failed, all pass on CPU; matrix in the todo row; WIP
  `_temp_pincontract` 6015b92c (CPU-scoped pins); 3 calls left in O-GPU. Gates run on CPU.
- Worktrees (`git worktree list`): `_wt/jaxfne/_temp_pincontract`, `_wt/jaxfne/_temp_gpures` (detached 06a1b807),
  and the partial admin entry `_temp_jaxfne_bd37s` (prunable; repair from Windows or Hamm decides). Never
  `git worktree prune` here.
- Held for Hamm (audit 2026-11-21): `jit="auto"` always-jit; compact receipt JSON; atlas `lfp.html` time axis;
  results_reconstruction drafts. CAMINOS E1 not equivalent (oracle kept).

## Open decisions for the owner

Canonical rows: `open_stack.md` (O-0511 first: scope, goals, jomission rows, cuts 1-3, selector contract; then
O-FIG05, O-AIDOC, O-GPU, O-BUDGET, O-1 to O-4, O-6, O-8, O-9). Also the todo owner queue, task-reviewfu (b) and
(f), and `artifacts/programme/design/plans/solmind/solmind_0510_plan.md` §9 gates S01, S06, S17, §10.3 items 12, 18.

## Next

1. Package 11A of the release plan ("0.5.11 packages"), in `todo_stack.md`: task-reviewfu (m), (n), (o), (p) first,
   then (a), (d), (h), (i), (k), (l), task-p076parity, task-annrecurse, task-selectors (test now, contract on
   Hamm). Everything else waits on O-0511. Issue log Open: P-079, P-076, P-052, P-053, P-055, P-056; P-047 resolved.
2. Code pushes to `dev`: `python scripts/run_test_gate.py broad` in a `git clone --shared` at HEAD (CPU, about 15
   min here) at 0 failed, and an outside review. No tag, `main` or PyPI without Hamm's exact-SHA go.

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
