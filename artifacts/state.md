# state

Stamp: jaxfne@dev@d57eac24 (Active autonomous development Packs 1–4 verified `2026-12-08`; `v0.5.13` **PUBLISHED & CLOSED** `2026-12-06`; specific holds on `main`/release/`G-0`/Paper #4/Phase C/Tier 2 preserved) · 2026-12-08
Version: 0.5.13
Target milestone: release-cycle stopped (`v0.5.13` at `64531e43` / PyPI; no `0.5.14` without evidenced downstream need)

Overwritten each session; git and the gates win over this file. Exact receipts: `artifacts/release/v0_5_13_release_receipt.json`, `artifacts/release/v0_5_12_release_receipt.json`, `artifacts/programme/design/plans/v0513/campaign_0513_plan.md`.

## Works (with evidence)

- **Active Development Campaign Packs 1–4 (`2026-12-08`, `d57eac24`):**
  - **Pack 1 (Parity & Round-trip):** Restored `NeuronalTensor` JSON round-trip fields (`footprint`, `weight_sharing`, `local_inhibition`, `target_compartment`) and `inter_connections` `target_compartment` refusal; unified `adex2comp` `Model` parity (`run_receipt`, `edge_table`, `compile_connections`, `x_sources`, `dynamic_state_from_model` `ValueError` guard, `metadata["poisson_drive"]`) and consolidated `_refuse_*_family` guards.
  - **Pack 2 (Numerical & AD Stability):** Replaced `_hh_rate_coeffs` removable singularities with `_x_over_expm1` (`emitters_hh.py`); fixed `line_source_lfp` on-axis `sqrt(0)` AD `NaN`, added finiteness validation to `meg_sphere_leadfield`/`eeg_sphere_leadfield`, and added `signals_dipole(..., dendrite_length=...)` (`fields/head.py`); replaced `E[V^2]-E[V]^2` group variance with centered two-pass `_group_std` (`emitters_adex2comp.py`); fixed `mcdp_factors` `sqrt(0)` AD `NaN` and isolated valid-edge z-scoring (`optim/gsdr.py`); fixed `aperiodic_spectral_peak` boundary `local_max`/log10 floor and `spectrolaminar_psd_jax` float64 preservation (`analysis/spectral.py`); switched `_trace_decay_dH` to `expm1` (`hdp_rule.py`), preserved `float64` weight dtype in `ephaptic_rule_params` (`hdp_rules_ephaptic.py`), and added `_refractory_trace` `tau_rp_ms=0` AD guard (`emitters_lif.py`).
  - **Pack 3 (Performance & Interop):** Wired `G-5` `_compiled_cache` + `make_recompilation_guard` into `_simulate_adex` and `_simulate_adex2comp` (`_construct_adex.py`, `_model_simulate.py`); hoisted `pre_pos` in `connectivity._candidate_pairs_localized` and vectorized `_compute_velocity_medians` (`neuronal_tensor.py`); added `next_fast_len` + `segment_sum` in `kernel_lfp.py`; vectorized `jnwb_view.py` `spike_times_s` and added optional `AdEx2Comp` fields (`V_d`, `I_ax_*`, `I_reset`, `q`).
  - **Pack 4 (Verification Hygiene):** Guarded `jax_enable_x64` toggles (`test_gsdr_mcdp.py`, `test_runtime_dtype_v020.py`, `test_review_findings_f1f2f3.py`); added `impact` gate (`scripts/run_test_gate.py`) and read-only `--check-static` (`scripts/build_g0_latex.py`, `8` figures, `35` citations OK); refreshed `docs/reference/errors.md` (`2,793` sites / `124` modules) and added `9f9c5c9c`'s Chen et al. (2023) DOI to `docs/reference/references.md`.
  - **Verification (`d57eac24`):** `broad --no-stamp` `9,024 passed, 53 skipped, 0 failed` (`11/11` paper lanes PASS: `brunel2000` 25, `caminos` 300, `gsdr2026` 15, `jansenrit1995` 19, `lee2025` 7, `mazzoni2015` 10, `mejias2016` 15, `pcl` 89/14 skipped, `potjans2014` 36, `qlearning` 9, `vogels2011` 35); live CUDA GPU (`test_emitters_adex2comp.py` + `test_adex2comp_route.py`) `28 passed, 0 failed`; `check_record_integrity.py` `303/303 pinned, violations=0`; `check_tree_size.py` `2,921 files, violations=0`.
- **`v0.5.13` Gate 5 (`2026-12-06` UTC, `RC=64531e43`, tag `v0.5.13` `3ecdf83f`, `main` `688268b6`, PyPI `0.5.13`):** `release_ci.yml` `7/7`, `broad` `9,509`, live CUDA `124`, `132/132` `Regime HI` B05, fresh-venv `pip install` OK, `Pro` `ACCEPT`.
- **Portfolio & Handoffs (`2026-12-06`, `5d89b1a4`):** Reconciled `ocma_jaxfne_0.5.10-0.5.15.md`/`release_plan_0.5.9-0.6.0.md`; `HNXJ/ocma` case study (`16ad45f5` L4 verified); Herrera $N_\star$ handoff to `HNXJ/jomission` (`497221cf` dev, `_temp_herrera_transfer_20261205` `4dd1d101`, `_temp_pb_stack_transfer_20261201` `84ae3144` rescued); `HNXJ/jynx` scroll (`889ac22d`); `P-056` `BOUNDED` (`p056_s08_column_receipt.json`).
- **`G-0` Paper (`2026-12-07`, `4abf6ba0` + post-audit PDF fix):** Rewrote `main.tex` around physical neural-field equations (`Eqs. 1–5`, Table 1) before $\mathcal{M}_\theta \in \mathfrak{M}_{\mathrm{adm}}$; 7 main + 1 supp figures (`14/14` inputs, `8/8` outputs); fixed `figS1` (`16 Studies + 8 Core = 24`), `Tahvili, Farzin`, `Prönneke, Alvar & Scheuer, Bianca`, `Bradbury2018`, `lines 2034--2265`, Code/Data/License + `v0.5.13`/24-entry snapshot + `O-FIG05`/`tfne/2` limitations; `/mnt/f/warehouse/jaxfne/v0513_campaign/g0_manuscript_revised_2026-12-07.pdf` (`sha256=1540c2ff...`, `SHA256SUMS.txt` `13/13 OK`, `0` Type 3/Overfull hbox).
- **Track 2 Mechanistic Closure (`2026-12-07`, `740323fc`, `0` core/`G-0` edits):** Portfolio paused at `24` entries (`16` literature studies + `8` core-method suites); shared insight `Architecture -> Dynamics -> Expression`. P0 `mazzoni2015` (`10/10`): exact Gram-matrix $H_2$ energy (`1 - ||H-H_3||^2/||H||^2`, verified `<1%` vs quadrature) is `97.81%` (`S-GT1a`) and `97.44%` (`S-GT1b`; `K=1` `60.69%` due to cross-terms); `M3_K3` (`7` params/depth) hits `R^2=0.982` (`S-GT1a`) and `0.807–0.854` (`S-GT1b`, `~22°` distal gamma phase qualification). P1 `mejias2016` (`15/15`): $H(s)=\sum_j (Cv_jw_j^\top B)/(s-\lambda_j)$ (`r=0.949` vs `rate`); gamma (`31.1 Hz`, $Q=0.470$, `62x` FF) and alpha (`7.89 Hz`, $Q=0.476$, `74x` FB) are strongly damped ($Q<0.5$), not autonomous; $C_\perp$ cancels gamma residue `>5e14x`. P1 `lee2025` (`7/7`): $\mathcal{C}_W$ (`135` univ, `76` thresh, `4` band, `297` infeas) + `256`-pair causal transitions (`VIP->VIP` `+59/0 loss`, `SST->VIP` `+35`, `PV->VIP` `+25`; `SST->PV` `-67`, `PV->SST` `-63`); exploratory closed (`173/512` non-replication). Gates: `build_dashboard_data/figures --check`, `generate_replications_page --check`, `check_replications --check` (`unlisted=0`), `check_record_integrity` (`303/303`), `check_tree_size` (`2,919` files, `0` violations), `pytest` (`259 passed`).
- **`AdEx2Comp` Phase B Canonical Integration & Deep-Audit Remediation (`2026-12-07`, `3153d973` -> `755e999e` -> `08c4bb04`):** Fast-forward integrated onto `dev` (`3153d973`), spec-aligned (`755e999e`), and remediated (`9cbfd8fc` + `08c4bb04`): `@pytest.mark.x64` + `_default_dtype()` + `test_q2_isopotential_reduction_f32` in `tests/test_emitters_adex2comp.py`; vectorized `_build_adex2comp_params_from_neuron_dicts`, per-neuron somatic `param_overrides` without layer clobbering + unmatched triple refusal, exhaustive `ADEX2COMP_CONSUMED`/`refuse_adex2comp_simulation` + `cfg.metadata` dt/duration/dtype conflict checks + physical bounds/finiteness/declared `cell_types` checks in `_construct_adex2comp.py`; HDP + non-HDP `ext_target_groups`, `t_start_ms`/`t_stop_ms`, list `poisson_drive`, and `hdp_initial_*` refusals in `_model_simulate.py`; doc/spec/config drift fixed. Verified on `08c4bb04`: `broad` (`9,007 passed / 53 skipped / 0 failed`, `11/11` lanes), live CUDA (`11 + 13 passed`), `record-integrity` (`303/303`), `tree-size` (`2,919` files, `0` violations). Preserves `G-0`, Paper #4, `v0.5.14`, `main`, publication, and Tier 2 execution holds.
- **`task-pbtransfer` (`11H`) & `G-0` Integrity (`2026-12-07`):** Verified `HNXJ/jomission@dev@6746c22` accepted `artifacts/JAXFNE_STACK_TRANSFER_2026-12-01.md`; removed transferred `CS-3..CS-9`, `EX-9..EX-31` (except `EX-29`), and `O-1..O-9` from `todo_stack.md`/`open_stack.md`. `check_record_integrity.py --check` `303/303` (`violations=0`), `check_tree_size.py` `2919` files (`violations=0`), `check_manuscript_claims.py --strict` `exit=0`.
- **`G-0` `task-reviewfu (f)` Claim-Ledger v2 View (`2026-12-07`, `C1`):** Added `--emit-v2-view` (`build_v2_view`) to `scripts/check_manuscript_claims.py` projecting `jaxfne.publication.claim_ledger.v2_view` (`34` rows, `6` v2-qualified) and rejecting malformed v2 metadata; `test_publication_claim_ledger_v20260815.py` `11 passed`, `check_manuscript_claims.py --strict` `0` orphans/uncited/outside-tier (`exit=0`), `check_claim_ledger_055.py` `VALID`. Frozen `3153d973` & claim statuses untouched.
- **JOSS & `G-0` Audit (`2026-12-06`):** `CITATION.cff`, Zenodo `21448155`, `lansa_ocma_forward_lfp_assessment_2026-12-06.md` (`Node 0`), `g0_scientific_and_visual_audit_2026-12-06.md`. Prior: `v0.5.12` (`9acdebe6`), `v0.5.11` (`b6af88d5`), `v0.5.10` (`3e8af3bb`).

## Broken or in flight

- **PR `#139`:** Merged into `dev` at `b78af18b`; remote `_temp_joss_fast_track_20261204` deleted (`2026-12-07`); local `main` synced to `688268b6`.
- **Deferred / preserved boundaries:** `task-pbtransfer` (`11H`, `HNXJ/jomission` `origin/_temp_pb_stack_transfer_20261201@84ae3144` backed up, `dev` unmerged -> `24 CS/EX` + `O-1..O-9` preserved verbatim); `Cut 2`, `(b),(f)`, `11C`, `11G`, `task-fig05-macos`/`task-mac-validation`; `67` CPU skips, bounded GPU scope, unresolved `P-056` rhythmic generation, active `jomission` simulation hold, untested comparative OCMA efficiency.

## Open decisions for the owner

Queue: `open_stack.md` (`O-FIG05`, `O-1..O-4, O-6, O-8, O-9`).

## Next

1. **Release-cycle stopped (`2026-12-06`):** `v0.5.13` closed; initiate further JaxFNE development only on an evidenced scientific or engineering requirement from LANSA/`jomission`, `jnwb`, or `ocma`.
2. Code pushes to `dev`: `python scripts/run_test_gate.py broad` in `git clone --shared` (CPU) + outside review. No tag, `main`, or PyPI without Hamm's exact-SHA go.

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

- vlix (`/mnt/e/repos/jaxfne`): `~/.venvs/jaxfne` (Py 3.14.4, jax 0.10.2 GPU), `~/.venvs/py315`, `~/.venvs/b3`. Suites: `JAX_PLATFORMS=cpu`, `TMPDIR` off `/tmp`. Remote `git@github.com:HNXJ/jaxfne.git`: `dev`, `gh-pages`, `main`.
