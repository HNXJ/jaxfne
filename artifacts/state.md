# state

Stamp: jaxfne@dev@236ef997+B-2026-12-03-4 (`v0.5.11` `100/100`; `0.5.12` reconciled `8/100` post-audit pending `S0`) · 2026-12-03
Target milestone: 0.5.12 (proposed; source & PyPI aligned at `0.5.11` per `current_release_authorities.json`)

Overwritten each session; git and the gates win over this file. Exact `0.5.11` record: `artifacts/release/v0_5_11_release_receipt.json`.

## Works (with evidence)

- **Block `B-2026-12-03-4` (`dev@236ef997`, `0` edits `jaxfne/`/`run_tuning.py`/`ISSUE_LOG.md`):** Reconciled `12A–12E`/`Gates 1–5` into `A–H` (`20/15/15/10/10/10/10/10 = 100`, `25%` perf+GDSS) + Hard Gates `R1–R8` across `v0512/campaign_0512_plan.md`, `release_plan_0.5.9-0.6.0.md`, `ocma_jaxfne_0.5.10-0.5.15.md`, `todo_stack.md`, `open_stack.md`, and `v0_5_12_owner_decision_packet.md` (`8/100`: `B01=2, B02=3, C01=3` post-audit).
- **`P-055` cause proven (`p055_replay_135_0_0_0.json`):** Replayed `test7/135/0/0/0.npz` (`no-local`, `learning=False`); refuted `exp()` ULP claim (`6,335/6,336` cells `<= 3.55e-14 mV`). Cause at `run_tuning.py:230-233`: colliding IDs (`groups[797]==groups[5981]==7133`, `members (5184, 2)`) make `_inhibit_vec(wts=0)` subtract `R(91991)=0.747206 mV` on simple `797` spike (`5` checkpoints `<= 2.22e-15 mV` residual). Disjoint IDs in memory restore `members (6336, 1)` & `100%` spikes (`138` simple, `2,537` complex to `160ms`); `ISSUE_LOG.md` stays `REJECT` until `B-2026-12-03-5` closure.
- **`P-053` (`p053_discriminators_236ef997.json`):** `10/10` (`F1–F4` x seeds `0..1`, CPU `f64`) match `PCLEventRef` (`max_ws_rel=9.57e-16`, `max_wc_rel=1.39e-15`, `all_spikes_equal=true`, `+0.4%` defect detected) -> `NOT_REPRODUCED`.
- **Perf/GDSS & Audits (`v0512/{perf_gdss_baseline,arch_docs_skills_audit}.md`):** RTX A4000 Izhikevich `N=1000` warm GPU (`0.0440s`) beats CPU (`0.0795s`) `1.81x` while compile (`3.1924s`) = `72.6x` warm; `record_v=False` `-26.0%` LIF GPU; `(1,16,1000,500)` re-compile guard alert (`validation.py:1411`); `gpu_D.xml` top-5% (`447/8,953`) = `72.29%` (`v040_continuous_omission_oddball` `34.11 GiB` OOM); `E01–E05`, `F01–F05`, `17`-skill `G01–G05` (`670` L/`28,606` B), `P-052` `S3` & `T-AI-DOC` `S4` drafted; `v0512_campaign/SHA256SUMS.txt` OK.
- **Prior `B-2026-12-03-3` + `0.5.11` (`100/100`):** `v0512/{ephaptic_unified_contract,gpu_qualification_audit}.md` (`bound_probe_v2.json`), Checkpoint 1 `Neon`+`Sonnet`; `v0.5.11` `b6af88d5` (`main` `f76c9e00`); B2/B3 CPU `155 VALID`; CI `release_ci.yml` only (`publish.yml` disabled).

## Latest block receipt

- **`B-2026-12-03-4` (`2026-12-03`, `dev@236ef997`):** 6-doc `v0512/` pack + `A–H` (`8/100` post-audit) + `P-055`/`P-053` proofs + `S3`/`S4` drafts + `SHA256SUMS.txt` (`0` edits `jaxfne/`/`run_tuning.py`/`ISSUE_LOG.md`).

## Broken or in flight

- **Ready `B-2026-12-03-5`:** `P-055` fix (`run_tuning.py:233`) + 4-mode/`135/0/0/0.npz` test + 16-file rerun + closure; `P-053` test + closure; `G01`/`G02`/`G05` skills; `C02`–`C03` re-compile/OOM; `G03` Pareto; `E01`/`E02`/`E04`, `F02–F05`, `T-R28`.
- **Owner-gated (`v0_5_12_owner_decision_packet.md`):** `S0`, `E1–E5`, `G1–G4`, `S1–S4`, `O-GPU`. **Preserved:** `task-pbtransfer` (`11H`, `HNXJ/jomission` `dev@6aab7f4e`, `25 CS/EX` + `O-1..O-9`); `Cut 2`, `(b),(f)`, `11C`, `11G` in `0.5.13`; `P-055` `REJECT`; `T-FIG05`/`T-MAC` (`vmac`); `_wt/jaxfne/_temp_gpures`, `_temp_jaxfne_bd37s` admin entry (never `prune`).

## Open decisions for the owner

Queue: `open_stack.md` (`O-0512` -> `v0_5_12_owner_decision_packet.md`: `S0`, `E1–E5`, `G1–G4`, `S1–S4`; plus `O-GPU`, `O-FIG05`, `O-AIDOC`, `O-1..O-4, O-6, O-8, O-9`).

## Next

1. Run `B-2026-12-03-5` autonomous work (`P-055`/`P-053` closures, `G01`/`G02`/`G05`, `C02`–`C03`, `G03` Pareto, `E01`/`E02`/`E04`, `F02–F05`) beside Hamm's `O-0512` rulings, then execute owner-gated `A`/`B`/`D03–D04`/`F01` + Checkpoint 2 (`Sonnet` critic / `Neon` auditor).
2. Code pushes to `dev`: `python scripts/run_test_gate.py broad` in `git clone --shared` (`PYTEST_XDIST_AUTO_NUM_WORKERS=6`, CPU) + outside review. No tag, `main`, or PyPI without Hamm's exact-SHA go.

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

- vlix (`/mnt/e/repos/jaxfne`): `~/.venvs/jaxfne` (Py 3.14.4, jax 0.10.2 GPU), `~/.venvs/py315`, `~/.venvs/b3`. Suites: `JAX_PLATFORMS=cpu`, `TMPDIR` off `/tmp`. Remote `git@github.com:HNXJ/jaxfne.git`: 0 debt branches (`dev`, `gh-pages`, `main`).
