# state

Stamp: jaxfne@dev@191cee26 · 2026-12-01 · O-LAYERS packet complete; handout `artifacts/release/handout_2026-12-01.md`
Version: 0.5.11

Overwritten each session; git and the gates win over this file. The 0.5.10 release record is this file at c6e68603.

## Works (with evidence)

- 0.5.10 published 2026-12-01: tag v0.5.10 on 3e8af3bb, GitHub Release, PyPI, `main` e44462f8 (PR #136 merge, the
  tagged tree). Receipt `artifacts/release/v0_5_10_release_receipt.json`: Gates 1-5, R04 by acceptance exception
  (Hamm 2026-12-01). Checklist 90.5/90.5 (`etudes/meta/plans/release_plan_0.5.9-0.6.0.md`).
- Last broad gate: 3702887f (clone, CPU, Python 3.14, jax 0.10.2): 8668 passed, 50 skipped, 4 xfailed (the
  pinned layer-name cases), 0 failed, 9 lanes PASS, rc 0. `git diff 3702887f 191cee26 -- jaxfne/ tests/` is empty.
- B2/B3 scored run, CPU: `artifacts/runs/benchmark/b2_0510/` (155 VALID, 0 INVALID, 0 UNKNOWN); GPU half: task-b2gpu.
- Hosted CI: `release_ci.yml` only (main push/PR, dispatch; Python 3.11, 3.15); `publish.yml` disabled_manually,
  enabled for one Release event. `dev` is gated locally (Hamm 2026-11-28).
- Workflow: PREE+GDSS is the default (Hamm 2026-12-01; `AGENTS.md`; jarness `dev` d6b854f, `main` ca42be7 installed).

## Latest block receipt (earlier ones: this file's git history)

- B-2026-12-01-8 · PREE · medium · focus: O-LAYERS packet (`task-selectors`). Base `61d2c424`, result `191cee26`.
  Delta: 9 paper lanes (`observe`, `rc=0`: 538 passed, 14 skipped, 3,030 calls, 528 superficial in
  `mejias2016`/`potjans2014`, 0 diffs); Pass 2 (`observe` vs `apply`, `capture=1`) on 25 test files (522 passed; 4
  `[XPASS(strict)]` in `apply`; 339 + serial E4 8 paired) + `mejias2016` (7 paired) + `potjans2014` (21 paired) —
  edge deltas only in the 4 pinned cases (`+2,205` `L2/3`/`L23`, `-980` `L2`, `-1,225` `L3`; `apply` parity
  `equal=True`); static out-of-coverage inventory + ranked options (rule + `_interarea_W` + ensemble area).
  Evidence: `O_LAYERS_DECISION_PACKET_2026-12-01.md`, non-writer review `ACCEPT`, `docs` gate PASS. Failures: none
  (16 uncaptured IDs `differs=0`). Stacks: packet pinned, `ISSUE_LOG`, `open_stack`, `todo_stack`. Next:
  `DEFERRED_TO_OWNER` for O-LAYERS; then PREE, medium, Package 11A.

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

Canonical rows: `open_stack.md` (O-LAYERS: the layer-name rule; O-0511: goal-text ratification, cut 2's
preconditions, `Net`/`Config` text; O-FIG05, O-AIDOC, O-GPU, O-1 to O-4, O-6, O-8, O-9 until jomission accepts).
Also the todo owner queue, task-reviewfu (b), (f), and `artifacts/programme/design/plans/solmind/solmind_0510_plan.md` §9, §10.3.

## Next

1. O-LAYERS awaits Hamm's ruling (`artifacts/assurance/issue_log/p079_layer_probe/O_LAYERS_DECISION_PACKET_2026-12-01.md`;
   no selector code before authorization). Ready next: release plan "0.5.11 packages", 11A: `task-reviewfu` (a),
   (d), (h), (i), (k), (l), (q), (r), (s), `task-p076parity`, `task-annrecurse`, `task-crlfwriters`; `task-filebudget`;
   `task-pbtransfer` on jomission's reply.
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
