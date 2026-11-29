# state

Stamp: jaxfne@dev@4c21c2aa · 2026-11-28 (code; state commit on top). Since 009e7a5f: F5 output scope integrated at 85eaa989 (broad gate 8519 passed, 0 failed, 9 lanes PASS, rc 0; CI (Fast) run 46197828215 success; SHA-bound independent re-run ACCEPT, 15 F5 tests, mutations bite); CI fail-fast off and HDF5 headers for the 3.15 leg at 58252265 (CI (Fast) run 46205124198: fast-test 3.11, 3.14, 3.15 and fast-build success); P-069 Izhikevich refusal at 4c21c2aa (48 hdp-related test files 992 passed, 0 failed, CPU; two independent reviews, REVISE on the plain-route-only version, ACCEPT on 823d41ec (pre-amend, unreachable); only a test `match` tightened at 4c21c2aa, 31 passed). No broad run at 4c21c2aa; last broad gate 85eaa989. Rulings taken under Hamm's "resolve all" (2026-11-28): O-CHECKLIST (a), 0.5.10 checklist re-scoped to 90.5, score 49.5/90.5 (release plan score block); O-P069 refuse; F5 scored 1.5. Open for Hamm: O-BUDGET (tree 2825 = `budget_files` 2825 blocks A1, B2, B3). `budget_bytes=96400000`. Earlier stamps: git history of this file.

Overwritten each session. Where this file and git or a gate disagree, git and the gate win. History: git.

## Works (with evidence)

- Rulings 2026-11-28 (Hamm, voice; open rows deleted from `open_stack.md`): O-F5G = AdEx `g` bitwise on CPU, provisional, re-run in the candidate environment (T-F5-adex); O-F5H = add a LIF `H_final` rule with dH != 0 and planted controls (T-F5-lif; reading taken: a test-side rule, no shipped public rule); O-RCPT = receipts as text in this file, no `budget_files` change; O-PY311 = Hamm installs Python 3.15 with sudo; the test matrix is Python 3.11 and 3.15 only (correction the same day: both ends, not 3.11–3.13; 3.12–3.13 wait for a major release such as 0.6); open until the interpreter exists.
- F5 integrated into dev at 85eaa989 (merge of `_temp_f5_output_scope` 6633c3a0; no code difference from that WIP head): AdEx final state V, w, ref, g (g bitwise on CPU, provisional, O-F5G); LIF H_final under a test-only rule with dH != 0 and planted controls (O-F5H). Broad gate at 85eaa989 (integration clone `intg_f5`, command `run_test_gate.py broad --no-stamp`; the run still wrote `artifacts/_temp/broad_gate_stamp.json` in that clone, head 85eaa989, 2026-11-28T22:40Z): 8519 passed, 54 skipped, 3 xfailed, 0 failed, 9 lanes PASS, rc 0 (session-local log: task output `bze1vxfls.output`, summary line 1499, rc line 1595). Independent reviews ACCEPT on 97560af4, 6d23de05 and 6633c3a0. Hosted CI (Fast) run 46197828215 success on 85eaa989; F5 scored 1.5 (AdEx 0.75, LIF 0.75) on 2026-11-28.
- Python 3.15.0 built from python.org source (`/usr/local/bin/python3.15`, `make altinstall`, 2026-11-28); venv `~/.venvs/py315`. jaxlib 0.10.2 has no cp315 wheel, so the 3.15 venv runs jax 0.11.2 and jaxlib 0.11.2 (below the project ceiling of 0.12). Targeted tests on 3.15: F5 10 passed, LIF H_final and HDP contract 5 passed. CI `fast-test` matrix now 3.11, 3.14, 3.15 (3.14 kept: required check). The 3.15 leg passes in hosted CI (run 46205124198 on 58252265); O-PY311 stays open for B3 and R04.
- Hosted CI on dev 5a31ebdc (public GitHub API, 2026-11-28): `CI (Fast)` run 46191901779 completed success; ruleset required checks `fast-test (3.11)`, `fast-test (3.14)`, `fast-build` all success; 10 check runs success. The push of 2026-11-28 was accepted through a bypass of these checks before they reported. Docs gate rc 0 (293 passed) and report gate rc 0 (versions 0.5.9; report hygiene CLEAN) on 5a31ebdc, clone `gate_5a31ebdc`, receipts in the session scratchpad.
- 0.5.9 published 2026-11-04 (`v0.5.9` on `main` e0160dfc).
- 2026-11-20 to 2026-11-23: Solmind plan rows R01, R02, R03, R10, R11, R17, R70, R71, R72, P-058, S16 done; cleanup swarm wave 1; the 2026-11-23 rulings batch. Records: plan §8-§10, `ISSUE_LOG.md` ("Moved to 0.5.11"), closed batches, and those commits' messages.
- WSL `~/venv_jaxfne` (Python 3.12.3, jax 0.10.1, CUDA): brian2 2.10.1 and NEST 3.10.0 import (B3 baselines, 2026-11-23).
- F5 spikes and V_m equivalence (T-F5-adex, T-F5-lif): checker and planted-defect controls at dev 009e7a5f in `tests/test_simulate_seed_determinism.py` (8 F5 tests; 8 passed on CPU). Broad gate at 009e7a5f: 8513 passed, 54 skipped, 3 xfailed, 0 failed, 9 lanes PASS, rc 0; stamp `artifacts/_temp/broad_gate_stamp.json` in the gate clone (CPU). Reviewer ACCEPT on d7693d4b and 009e7a5f (review reports are session messages; no receipt file). Receipt logs are session-local, not in the repo: the gate log `broad_f5b.txt` and `f5_run2.txt` in the session scratchpad, the stamp in the gate clone `/home/hamm/.cache/claude-tmp/f5clone_009e7a5f/artifacts/_temp/broad_gate_stamp.json`. Not scored: the final-state outputs are outside the checker (open scope, Hamm).

## Broken or in flight

- T-MATCH (S21 host: Linux, Python 3.11, jax 0.10.2): WSL has no Python 3.11; sudo needs Hamm's password and a hook blocks installing uv. Needs Hamm.
- T-FIG05 re-freeze needs the macOS freeze platform; vmac unreachable 2026-11-23 (T-MAC).
- B2 scored run waits on plan §10.3 item 18 (B1 drive scaling, M3 drive) and the `budget_files` raise when it lands.
- Solmind execution: R57 (P-047) moved; SCIENCE rows on Hamm; S06, S17 (R20, R21) open; S01 proceeds under the frozen score.
- Audit items held for Hamm (2026-11-21): `jit="auto"` always-jit; `int(ms / dt)` truncation at 56 sites; compact receipt JSON; atlas `lfp.html` time axis; results_reconstruction drafts.
- P-067 (Pose3D xz/yz depth axis vs proxy) open, unmeasured. CAMINOS E1 not equivalent (oracle kept).
- task-gpunondet: GPU broad pytest at 29db4b15: 116 failed, all pass on CPU; 60 scatter-add (flag clears), 18 TF32 matmul, 36 residual diagnosed (matrix, todo row; 4 calls in O-GPU); 1 fixed and merged (68956a75); O-GPU (1) ruled, `_temp_pincontract` 6015b92c holds the CPU-scoped pins (WIP; merges with the live check, bound derivation with Hamm). Gates run on CPU.
- vlix worktree admin entry `_temp_jaxfne_bd37s` is partial (no HEAD); repair from Windows or Hamm decides. Never `git worktree prune` here.
- WIP `_temp_f5_output_scope` 6d23de05 (not on dev; parent 97560af4 passed the broad gate, line 25): AdEx final-state check (V, w, ref, g vs the raw kernel; dtype parity with a planted dtype control; single-cell and one-ulp controls; live preconditions); 10 F5 tests pass on CPU there, against dev's 8. 6d23de05 adds the fixture precondition to the AdEx route planted-defect test (10 F5 tests pass on CPU, line 25). Its broad gate is not run; acceptance waits on O-F5G, that gate, and an independent read of 97560af4..6d23de05 (the 645f1ddd..97560af4 read is ACCEPT).
- F5 receipts, 2026-11-28, session-local logs (scratchpad; the gate clone `/home/hamm/.cache/claude-tmp/f5clone_97560af4`): 10 F5 tests passed on CPU at 97560af4 (`f5_run6.txt`); LIF HDP and no-HDP `w_final` tests passed on CPU at dev 54e54b7c (`lif_run2.txt`, 2 passed); broad gate at 97560af4 (clone HEAD 97560af4, 2026-11-28): 8515 passed, 54 skipped, 3 xfailed, 0 failed; 9 lanes PASS; rc 0 (`broad_f5_wip2.txt`). F5 subset at 6d23de05 (clone `f5clone_97560af4`, HEAD 6d23de05): 10 passed on CPU (`f5_run8.txt`; pytest summary). The H_final measurement at 54e54b7c is in `lif_hdp_nonvacuity.txt`.
- GPU only: `tests/test_adex_route.py::test_adex_seed_batch_vmap_form_matches_contract` fails on a GPU run of the working tree before d7693d4b (scratchpad `regress1.txt`: 1 failed, 284 passed; 3 of 30000 V_m values off by up to 1.8e-4 mV against atol 1e-4). The same tests on CPU, the working tree that became d7693d4b (`regress_cpu.txt`): 285 passed, rc 0. Under the CPU-scoped ruling; belongs with task-gpunondet.

## Open decisions for the owner

- Plan §10.3 item 18 (B1 (ii)-(iii)); item 12 (R12-R16, S06); T-MATCH Python 3.11 route; S01 if a change is wanted.
- O-P069 (Izh `enable_hdp=False` with `hdp_params`: refuse or document); O-AIDOC (OCMA section, direction text); O-CHECKLIST (re-scope the 0.5.10 checklist to the moves); F5 decisions O-F5G (AdEx `g` standard), O-F5H (LIF `H_final` coverage), O-RCPT (receipt form); O-PY311 (an admissible interpreter for B3 and R04).
- Rulings (Hamm 2026-11-25): deterministic GPU ops stay off until the GPU failures are reproduced, classified and quantified (task-gpunondet); jarness `main` fast-forwarded to e46855ed on Hamm's go after review ACCEPT and gates, installed on vlix (install drift 0; cap smoke rc 124 at 2 s); vlix venv alignment accepted (`pip check` clean 2026-11-25), prior freeze kept until verification closes; `_temp_jaxfne_bd37s` preserved, repair or inspect from Windows only.
- Canonical open rows: `open_stack.md`. Gates S01-S23: plan §9.

## Next agent — grab remote and continue

1. `git fetch --all --prune`; checkout `dev`; read `artifacts/AGENTS.md`, this file, `open_stack.md`, `todo_stack.md`, plan §8-§10.
2. Release priority (Hamm 2026-11-25, restated 2026-11-28): A1/P-075, B2, B3, F5, Gates 1-4. Blockers, each with its owner: A1/P-075 needs Hamm's option (regenerate at the ruled P-048 default, or pin the pre-P-048 `u0`); B2 waits on plan §10.3 item 18 and the `budget_files` raise; B3 NEST needs a Python 3.11-3.13 interpreter (Hamm); F5 split authorized 2026-11-28 (AdEx 0.75, LIF 0.75, `Model.tune` to 0.5.11); the spikes and V_m checker passes at 009e7a5f, and scoring waits on Hamm's output-scope ruling (T-F5-adex, T-F5-lif); Gate 2 needs R04 and R53 (open) and CI; Gate 3 needs the version bump (`pyproject.toml` still reads 0.5.9); Gate 4 needs an independent review receipt; Gate 5 is Hamm's. Max 3 lanes incl. reviewers. Stop at `READY_FOR_OWNER_GO`.
3. Do not tag/`main`/PyPI without Hamm's exact-SHA go. Taskflow `ocma-pree` adopted 2026-11-28 for the 0.5.10 release work: orchestration only, not installed as a Jarness skill, no permanent role. LANSA belongs to `jomission`; it is not scored in this checklist. The version bump, release, tags and `main` stay owner-gated.

## Generated files and their checks

| File | Generator | Check |
|---|---|---|
| `dashboard/notebooks/*.html`, `index.json` | `scripts/export_dashboard_notebook.py` | `tests/test_export_dashboard_notebook.py` |
| `dashboard/data/replications.json` | `scripts/build_dashboard_data.py` | `--check` (CI `Dashboard`) |
| `dashboard/figures/*.png`, `manifest.json` | `scripts/build_dashboard_figures.py` | `--check` (CI `Dashboard`) |
| `docs/start/replications.md` | `scripts/generate_replications_page.py` | `--check` (CI `Dashboard`) |
| `docs/_static/atlas*/**.html` (untracked) | `scripts/build_docs_assets.py --build` | `--check`, `tests/test_build_docs_assets.py` |
| `docs/start/gallery.md` | `scripts/generate_gallery.py` | `--check`, `tests/test_generate_gallery.py` |
| `docs/reference/errors.md` | `scripts/generate_errors_index.py` | `--check`, `tests/test_generate_errors_index.py` |
| `artifacts/assurance/api_contracts/public_surface_contract_v0413.json` | `scripts/generate_public_surface_contract.py` | `tests/test_public_surface_contract_v0413.py` |

## Environment

- Windows (py 3.14) / WSL `~/venv_jaxfne` (py 3.12.3, jax 0.10.1, CUDA, brian2, NEST) / macOS arm64 (py 3.13, jax 0.10.1; unreachable 2026-11-23); warehouse `F:/warehouse/`.
- vlix (Ubuntu side of vwin-pc, checkout `/mnt/e/repos/jaxfne`): `~/.venvs/jaxfne` (py 3.14.4, jax 0.10.2 GPU, jaxfne editable, pytest 9.2.0, mkdocs 1.6.1), built 2026-11-24, aligned 2026-11-25 to lock pins (Jaxley 0.14.0, pynwb 4.2.0, h5py 3.16.0, jnwb 0.2.16, numpy 2.4.6; prior freeze `/mnt/e/repos/_wt/jaxfne/_temp_venv_freeze_before.txt`); no Google Chrome (kaleido export tests skip); run suites with `TMPDIR` off `/tmp`; docs gate and `mkdocs build --strict` rc 0 at 59521ff3. `origin` here is HTTPS with no credential: push via `git@github.com:HNXJ/jaxfne.git`.
- Remote branches (`git ls-remote`, 2026-11-28): `main`, `dev`, `gh-pages`, `dependabot/pip/mkdocs-material-9.8.2`, `dependabot/pip/ruff-0.17.6`, and `_temp_checkpoint_2026-11-23_jaxfne`, `_temp_crazy_sailor_m0m1_b`, `_temp_fixation_seal`, `_temp_pincontract`, `_temp_rc0510`, `_temp_state_stale_20261113`, `_temp_t86-plos-panels`, `_temp_tfne-manuscript`, `_temp_f5_output_scope` (WIP checkpoint, 449f8f20, not accepted). Merged state of each `_temp_*` branch not checked here. `_temp_onum`: deleted on the remote, left deleted (Hamm 2026-11-23); local copy on vwin-pc.
