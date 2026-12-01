# state

Stamp: jaxfne@dev@f7ff6c75 · 2026-12-01
Version: 0.5.11

Overwritten each session; git and the gates win over this file. The 0.5.10 release record is this file at c6e68603.

## Works (with evidence)

- 0.5.10 published 2026-12-01: tag v0.5.10 on 3e8af3bb, GitHub Release, PyPI, `main` e44462f8 (PR #136 merge, the
  tagged tree). Receipt `artifacts/release/v0_5_10_release_receipt.json`: Gates 1-5, R04 by acceptance exception
  (Hamm 2026-12-01). Checklist 90.5/90.5 (`etudes/meta/plans/release_plan_0.5.9-0.6.0.md`).
- Last broad gate: 3bea5e44 (clone, CPU, Python 3.14, jax 0.10.2; log `~/.cache/claude-tmp/broad_launch_3bea5e44.log`,
  session-local): 8652 passed, 50 skipped, 0 failed, 9 lanes PASS, rc 0. `git diff 3bea5e44 f7ff6c75 -- jaxfne/` is
  empty; the one test file changed after it reads 37 passed.
- B2/B3 scored run, CPU: `artifacts/runs/benchmark/b2_0510/` (155 VALID, 0 INVALID, 0 UNKNOWN); GPU half: task-b2gpu.
- Hosted CI: `release_ci.yml` only (main push/PR, dispatch; Python 3.11, 3.15); `publish.yml` disabled_manually,
  enabled for one Release event. `dev` is gated locally (Hamm 2026-11-28).
- Workflow: PREE+GDSS is the default (Hamm 2026-12-01; `AGENTS.md`; jarness `dev` d6b854f, `main` ca42be7 installed).

## Latest block receipt (earlier ones: this file's git history)

- B-2026-12-01-4 · PREE, execute · effort medium · focus: the ruled O-0511 set, first batch (ruling 2026-12-01;
  plan review done in block 3). Baseline 28e7f152, result 1dad8833. Verified delta: selector refusals on both rule
  compilers (P-079 part 1, 5f178fe1); atlas cut 1, 240 pages out with a pinned sha256 list (b73ad674; tree 2987
  to 2749 files, 84.9 to 74.3 MB); drive dtype and typed scalars in the cache keys (81a86283); jomission transfer
  staged on its branch `_temp_pb_stack_transfer_20261201` 84ae3144, not accepted. Evidence: red first (12 selector
  cases, 4 cache-key tests); mutants killed; 62 rule-building test files 1693 passed; lane checks re-run by the
  dispatcher (89 and 280 passed); all 240 hashes equal tag v0.5.10. Cost: not measured. Failures: jomission quick
  project check FAIL on its editable-install path (environment); the review's mask-dtype item had no failing case
  and was not changed. Stack changes: O-BUDGET closed (room in the tree); task-reviewfu (m)-(p) deleted;
  task-pbtransfer, task-selectors part 2. Batch review 28e7f152..3bea5e44: ACCEPT, every mutant killed, minors applied in f7ff6c75. Next: cut 3 (PREE, medium).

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
O-FIG05, O-AIDOC, O-GPU, O-1 to O-4, O-6, O-8, O-9 until jomission accepts them). Also P-079 part 2 (issue log), the
todo owner queue, task-reviewfu (b), (f), and `artifacts/programme/design/plans/solmind/solmind_0510_plan.md` §9, §10.3.

## Next

1. Release plan "0.5.11 packages": cut 3 and the class 7 reader survey (task-filebudget); 11A: task-reviewfu (a),
   (d), (h), (i), (k), (l), (q), (r), task-p076parity, task-annrecurse, task-crlfwriters; task-pbtransfer on
   jomission's reply. Issue log Open: P-079 (part 2), P-076, P-052, P-053, P-055, P-056; P-047 resolved.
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
