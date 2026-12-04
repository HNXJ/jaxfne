# state

Stamp: jaxfne@dev@ead48e54+0512prep (`v0.5.11` published `100/100`; `B-2026-12-03-3` `0.5.12` frozen scope & owner packet) · 2026-12-03
Target milestone: 0.5.12 (proposed; source & PyPI aligned at `0.5.11` per `current_release_authorities.json`)

Overwritten each session; git and the gates win over this file. Exact `0.5.11` record: `artifacts/release/v0_5_11_release_receipt.json`.

## Works (with evidence)

- **Block `B-2026-12-03-3` `0.5.12` groundwork (`0` edits in `jaxfne/`):** Froze priority order (`P0` `task-ephaptic` + `task-gpunondet` -> `P1` `task-b2gpu` + `T-94` -> `P2` `T-90` + `11E`; `task-pbtransfer` decoupled) in `ocma_jaxfne_0.5.10-0.5.15.md`, `release_plan_0.5.9-0.6.0.md`, `todo_stack.md`, `open_stack.md` (`O-0512`).
- **`task-ephaptic` (`v0512/ephaptic_unified_contract.md`):** Audited all 9 HDP rules (`ephaptic_field` is ONLY `ctx.v` reader; `0` read `ctx.u`); specified `mV/ms` + 1-step post-reset lag (`E2`), scan-hoisted LIF ZOH `expm1` + `tau_m_ms`/`dt_ms` guards (`E1`), AdEx `I=C_pF*b` + 10-item fail-closed `Model.simulate()` refusal matrix + `_last_hdp_diag` parity (`E4`/`E5`).
- **Live GPU `ead48e54` (`v0512/gpu_qualification_audit.md`):** `gpu_D` (`8,953`): `8,767 passed`, `76 skipped` (`21` CPU-pin + `55` env), `105 failed`, `5 errors` -> `6` `PYTHONPATH` + **`104` genuine GPU failures** (`89/104` pass `HF`; **`15 R-RESIDUAL_HF`**; `0` fail CPU).
- **Recursive Higham (`bound_probe_v2.json`):** `bound_holds=true` (`0.0031–0.2034`) + falsifiers rejected (`true`) across affine (`gamma_20`), LIF, AdEx, subthreshold Izhikevich (`margin_holds=true`); spiking Izhikevich hits `L_v=4.697` (`margin_holds=false` step `42`), scoping `G1` to `bound_holds && spikes_equal && margin_holds && falsifier_rejected`.
- **Checkpoint 1 & owner packet (`v0_5_12_owner_decision_packet.md`):** Consolidated `E1–E5`, `G1–G4`, `S1–S2` integrating **Neon** (`BLOCKING`: `B1–B3`, `S1–S4`, `N1–N3`) & **Sonnet** (`REVISE`), sealed in `/mnt/f/warehouse/jaxfne/gpu_0512_baseline/SHA256SUMS.txt`.
- **`0.5.11` published `2026-12-03` (`100/100`):** Tag `v0.5.11` (`d145933a`) on `b6af88d5`, Release, PyPI `0.5.11` verified, `main` `f76c9e00`.
- B2/B3 CPU: `artifacts/runs/benchmark/b2_0510/` (155 VALID); `132` GPU cells: `task-b2gpu`. Workflow: PREE+GDSS. CI: `release_ci.yml` only (`publish.yml` disabled).

## Latest block receipt (earlier ones: this file's git history)

- **`B-2026-12-03-3` (`2026-12-03`, `dev@ead48e54`):** Delivered frozen `0.5.12` design/GPU pack & owner packet (`0` `jaxfne/` edits), `gpu_0512_baseline` + `bound_probe_v2.json` receipts, `HNXJ/jomission` `dev@6aab7f4e` re-check (`a37f1641` local only), and Checkpoint 1 (`Neon` + `Sonnet`) resolution.

## Broken or in flight

- **`0.5.12` campaign awaiting `O-0512` rulings (`jaxfne/` untouched):** `task-ephaptic` (`E1–E5`), `task-gpunondet` (`O-GPU` / `G1–G4`) -> `task-b2gpu`, `T-94` R20/R21 (`S1`), `T-90` P-056 (`S2`), `T-F5-tune`, `T-R28`.
- `task-pbtransfer` (`11H`) decoupled awaiting `HNXJ/jomission` destination acceptance (`dev@6aab7f4e`); `25 CS/EX` + `O-1..O-4, O-6, O-8, O-9` preserved. `Cut 2` & `task-reviewfu (b),(f)` stay in `0.5.13`; `P-055` stays `REJECT`.
- T-MATCH: `0.5.11` `O-R04` scoped local 3.11 exception (`sudo`/`uv` Hamm). T-FIG05, T-MAC blocked (`vmac` unreachable). Worktrees: `_wt/jaxfne/_temp_gpures`, `_temp_jaxfne_bd37s` admin entry (never `git worktree prune`).

## Open decisions for the owner

Canonical queue: `open_stack.md` (`O-0512` -> `artifacts/release/v0_5_12_owner_decision_packet.md`: `E1–E5`, `G1–G4`, `S1–S2`; plus `O-GPU`, `O-FIG05`, `O-AIDOC`, `O-1..O-4, O-6, O-8, O-9`).

## Next

1. On Hamm's `O-0512` rulings, execute `P0` (`task-ephaptic` then `task-gpunondet`) -> `P1` (`task-b2gpu`, `T-94`) -> `P2` (`T-90`), alternating Checkpoint 2 reviewers (`Sonnet` critic / `Neon` auditor).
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
