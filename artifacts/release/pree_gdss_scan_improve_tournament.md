# JaxFNE PREE+GDSS Scan-and-Improve Tournament

- **Base commit (`origin/dev`):** `8541b846139ed9470401eca2cd8a49fbc127ef49`
- **Tournament branch:** `_temp_pree_gdss_scan_improve`
- **Independent Diagnoser & Evaluator:** Claude Opus 5.5 CLI (`claude -p --model opus --effort high --permission-mode plan`)
- **Preserved Holds:** `v0.5.15` tag / `main` / PyPI, arXiv upload, external communications, `G-0`, Paper #4, Phase C, `goal_stack.md`, `fact_stack.md`, owner-held `open_stack.md` rows, `304/304` pinned records, `PUBLIC_EXPORTS == 209`.

## Step 0 — Stale Cleanup & Baseline Mechanical Checks

- **Stale cleanup:** Cancelled `task-21326`, `task-22394`; cleared `163` idle subagents (`manage_subagents kill_all`); killed orphan `claude daemon --origin transient` (PID `714364`). Confirmed `NO_ORPHAN_PROCESSES`.

| Check | Exit | Baseline Summary |
|---|---|---|
| `scripts/check_tree_size.py` | 0 | `files=2987 total=71362767 budget=96400000 over_cap=5 violations=0` |
| `scripts/check_record_integrity.py --check` | 0 | `records=304 pinned=304 violations=0 moves=0` |
| `scripts/harness/check_harness_integrity.py` | 0 | `integrity PASS (project manifest only, global absent, frozen paths)` |
| `scripts/harness/audit_public_private_boundary.py` | 1 | `No dist/ directory found` (expected pre-build) |
| `scripts/harness/check_agent_refs.py` | 0 | `references OK: all 19 scanned files resolve or are marked optional` |
| `scripts/harness/check_memory_hygiene.py` | 0 | `memory hygiene OK: 2 file(s)` |
| `scripts/check_docs_orphans.py` | 0 | `No orphan doc pages found.` |
| `scripts/audit_public_docs_language.py --check` | 0 | `pass: true, 0 violations` |
| `scripts/audit_doc_code_integrity.py --check` | 0 | `doc-code integrity: pass` |
| `scripts/audit_notebooks_and_assets.py` | 0 | `Complete audit check passed` |
| `scripts/check_replications.py --check` | 0 | `findings=28 known=28 unlisted=0 stale=0` |
| `scripts/build_dashboard_data.py --check` | 0 | `fresh` |
| `scripts/build_dashboard_figures.py --check` | 0 | `fresh: 12 figures match the chart data` |
| `scripts/generate_replications_page.py --check` | 0 | `replications page current` |
| `scripts/generate_errors_index.py --check` | 0 | `2854 raise sites in 129 modules` |
| `scripts/generate_gallery.py --check` | 0 | `25 validated atlases indexed` |
| `scripts/check_manuscript_claims.py --strict` | 0 | `0 uncited/orphan/outside-tier` |
| `paper/source_to_field/check_manuscript_style.py` | 0 | `OK` |
| `mkdocs build --strict` | 0 | `built in 2.88s` |
| `ruff check jaxfne tests scripts` | 1 | `Found 58 errors` |

---

## Round 1 — Root, Packaging & CI (22 files)

- **Opus 5.5 diagnosis:** `/home/hamm/.cache/claude-tmp/opus_tournament/diag_round_1.md` (`0` major, `4` minor fixes, `5` owner/release-boundary decisions).
- **Verified & Fixed:**
  - `.github/CONTRIBUTING.md`: deleted redundant pointer copy that shadowed root `CONTRIBUTING.md` on GitHub (`tests/test_v0342_evidence_inventory_paths.py:17` skips cleanly when absent).
  - `CONTRIBUTING.md:15`: removed redundant `,opt` extra (`dev` already includes `optax>=0.2`).
  - `Makefile:15`, `.gitignore:41`: updated stale `docs/ci_policy.md` -> `docs/reference/project/ci_policy.md`.
  - `.gitignore:75-80`: removed stale `skills/` comment and redundant `.cursor/`/`.opencode/` ignore lines already covered at lines 71 & 84.
  - `pyproject.toml:2-5,69-70`: updated stale Hatchling `<1.30` and `jnwb>=0.2.20` "once released" comments without altering dependencies or pins.
  - `.github/workflows/macroscope-trigger.yml:4-6`: updated stale "every PR" / nonexistent `AGENTS.md` "PR review" comment to match `branches: [main]`.
  - `.github/workflows/release_ci.yml:3`: updated "one hosted CI workflow" -> "one hosted test workflow" (`dashboard.yml` also runs on `main`).
- **Owner / Release-Boundary Decisions (REPORT_ONLY):**
  - `CITATION.cff`: `date-released: 2026-12-10` (v0.5.14 date) -> update at `v0.5.15` Stage B release.
  - `.github/workflows/publish.yml`: disabled on GitHub per PyPI hold -> re-enable when authorizing `v0.5.15` PyPI publish.
  - `.github/workflows/macroscope-trigger.yml`: disabled on GitHub since 2026-11-14 -> owner call to keep disabled or delete.
  - `pyproject.toml:71`: `jnwb>=0.2.19` floor -> owner/release call to bump to `>=0.2.20`.
  - `mkdocs.yml` / `pyproject.toml`: CRLF line endings -> normalize post-release if desired.
- **Deferred to Round 2 (`docs/`):** `docs/reference/contributing.md` drift vs `CONTRIBUTING.md`, missing `scripts/generate_showcase_figures.py` ref, `showcases.md`, internal skills folder mention.

## Round 2 — Public Documentation (`docs/`, 248 files)

- **Opus 5.5 diagnosis:** `/home/hamm/.cache/claude-tmp/opus_tournament/diag_round_2.md`.
- **Verified & Fixed:**
  - `docs/reference/changelog.md:12-18`: added `### Added` block for `v0.5.15 (candidate)` multiscale/PK-PD, Strang `exponential_midpoint`, `hdp_rule_to_subsystem_node`, propofol–macaque flagship, and Wacongne (2012) `N_TOTAL=1,320` audit.
  - `dashboard/sources.json:2106-2107` -> `scripts/generate_replications_page.py --write` -> `docs/start/replications.md`: updated stale `"0.5.14 (proposed)"` roadmap labels to `"unscheduled"`.
  - `docs/reference/contributing.md`: removed dead `scripts/generate_showcase_figures.py` reference, removed internal agent/skills lines, and aligned validation commands with root `CONTRIBUTING.md`.
  - `docs/guides/index.md`: added 4 missing nav-present guides (`PseudoGenome (JDNA)`, `Model inspection`, `MEG and EEG from one column`, `Canonical Atlas Suite`) and removed 3 excluded-page bullets.
  - `docs/reference/api/index.md`: added `Emitters`, `JDNA`, `Visualization`, and `Errors` links.
  - `docs/etudes/index.md`: added `CAMINOS reference model` row (`models/caminos.md`).
  - `docs/start/colab.md:23,85`: updated stale `0.5.13` expected install/runtime output to `0.5.14`.
  - `docs/reference/citation.md:28-46` & `docs/reference/project/zenodo_doi.md:44`: removed maintainer Zenodo checklist from public `citation.md` and dropped stale `"current 0.5.0"` text.
  - `docs/assets/showcases/circuit_geometry_column.png`: deleted unreferenced asset (`git rm`, 0 live references).
  - Checked `relative_quantity_grammar.md:102` and `computation_basis.md:291`: confirmed both are valid excluded-page annotations, not typos; kept intact.
- **Owner / Policy Decisions (REPORT_ONLY):**
  - Public API tier of `jaxfne.multiscale`, `hdp_rules_pkpd`, `hdp_rules_multiscale`, `register_channel` (`ADVANCED_NAMESPACE` vs internal).
  - `docs/reference/project/limitations_and_future_plans.md:8-16` ("every" field output in proxy units vs `multiscale/observation.py` volts when `column_area_m2` is set).
  - `dashboard/sources.json` inclusion of Wacongne / Soplata / Liang / Propofol lanes, and `jaxfne-0-5-15-full.md` §9 vs §10 wording (checked in Round 7).
  - `install.md`, `colab.md:4`, `faq.md:14`, `runtime.md:163`, `citation.md:21` (`0.5.14` published version — update at `v0.5.15` Stage B publish).
  - Excluded-page pointers (~30) and `docs/archive/` relocation (~20 test/code refs): left untouched.

## Round 3 — Examples & Dashboard (`examples/`: 26 files; `dashboard/`: 44 files)

- **Opus 5.5 diagnosis:** `/home/hamm/.cache/claude-tmp/opus_tournament/diag_round_3.md` (`1` major Round 2 regression, `5` minor fixes).
- **Verified & Fixed:**
  - `dashboard/data/replications.json`: regenerated via `scripts/build_dashboard_data.py` so `roadmap[0..1].release` matches Round 2's `dashboard/sources.json` `"unscheduled"` update (`build_dashboard_data.py --check` PASS).
  - `examples/propofol_multiscale_demo.ipynb:12` & `dashboard/notebooks/propofol-multiscale.html`: replaced relative `propofol_three_cell_motif_tutorial.py` link (404 on gh-pages) with `https://github.com/HNXJ/jaxfne/blob/dev/examples/propofol_three_cell_motif_tutorial.py` and re-exported via `scripts/export_dashboard_notebook.py`.
  - `examples/multiscale_pkpd_hybrid_prototype.py`: deleted obsolete orphan (`git rm`, 0 references across repo; `tests/test_multiscale.py` covers `make_pkpd_node` and `combine_multiscale_eeg`).
  - `examples/hstate_public_api_extensions.py:10-11`: fixed garbled inline code line break and `make_adex_params` import note in docstring.
  - `docs/tutorials/index.md:97`: added row indexing `propofol_multiscale_flagship.py`, `propofol_three_cell_motif_tutorial.py`, `hstate_public_api_extensions.py`, and `propofol_multiscale_demo.ipynb`.
  - `dashboard/DESIGN.md`: removed stale `0.5.6–0.5.10` header, updated `test_dashboard_build.py` / `export_dashboard_notebook.py` table, and documented `Figures` / `Notebooks` tabs.
- **Deferred / REPORT_ONLY:**
  - `dashboard/sources.json`: inclusion/verdict classification of Soplata 2017, Liang 2015, Propofol–Macaque, and Wacongne 2012 lanes (owner/scientific call).
  - `dashboard/data/replications.sample.json`: schema v1 fallback left as-is.
  - Cross-round notes handed to Rounds 5 & 7: `jaxfne/multiscale/__init__.py` docstring (`v0.6.0`), `jaxfne-0-5-15-full.md` lane count/wording, `export_dashboard_notebook.py` docstring slug.

## Round 4 — Manuscript & Paper Assets (`paper/`, 72 files)

- **Opus 5.5 diagnosis:** `/home/hamm/.cache/claude-tmp/opus_tournament/diag_round_4.md` (`2` major, `4` minor, `3` REPORT_ONLY).
- **Verified & Fixed:**
  - `paper/source_to_field/supplement.tex`: moved `fig_5model_ablation.pdf` block from S3.1 (`:267-272`) to after `figS20` (`:465`) so `figS01..figS20` render as `Figure S1..S20` (matching all 10 `main.tex` cross-references) and `fig_5model_ablation.pdf` renders as `Figure S21`; updated `\section{Supplementary Figures (S1--S21)}`.
  - `paper/source_to_field/main.tex:395`: fixed `Supplementary Tables~S2--S3` -> `Supplementary Tables~S5--S6`.
  - `paper/source_to_field/fig_5model_ablation.pdf`: moved via `git mv` into `paper/source_to_field/figures/fig_5model_ablation.pdf`.
  - `paper/source_to_field/README.md`: updated `32` -> `34` figures and documented `fig13_multiscale_propofol.pdf` and `fig_5model_ablation.pdf` generators.
  - `paper/source_to_field/worked_examples.py:529,549`: updated `5` -> `6` worked examples.
  - `paper/source_to_field/check_manuscript_style.py`: added `figS01.pdf..figS20.pdf` supplementary-figure ordering guard.
  - Recompiled `main.pdf` & `supplement.pdf` and synced `/mnt/d/cowork/jason_meeting_packet/`.
- **Deferred / REPORT_ONLY:**
  - `paper/paper.md:46` (`v0.5.13 published` / `jomission` / `OWNER-FILL` JOSS fields): owner-held (`G-0` / JOSS).
  - `supplement.tex` Figure S21 panel B caption reference to `M4` matched-bias control: editorial choice (left untouched).

## Round 5 — Core Package (`jaxfne/`, 218 files)

- **Opus 5.5 diagnosis:** `/home/hamm/.cache/claude-tmp/opus_tournament/diag_round_5.md` (`0` major, `12` minor/nit hygiene fixes, `6` REPORT_ONLY).
- **Verified & Fixed:**
  - `jaxfne/multiscale/__init__.py:1`: updated stale `"v0.6.0"` docstring to `"General-purpose multiscale foundations for jaxfne."` (shipped in v0.5.15).
  - Dead private symbols deleted (verified 0 references across repo): `_ZERO_GUARD` (`jaxfne/analysis/spectral.py:20`), `_w0_address_table` (`jaxfne/augment.py:722`), `_PARAMETERIZATION_MODES` (`jaxfne/emitters_adex2comp.py:49`), `_MULTI_TRIGGERS` (`jaxfne/emitters_hh.py:1444-1452`).
  - `jaxfne/vis/network3d.py:148`: removed unused `# noqa: F401` on returned `go`.
  - Docstring/comment updates (1-line replacements preserving line-number audit baselines in `sanity_delta.py`, `sanity_runtime.py`, `intervene.py`, `optim/__init__.py`, `__init__.py`, `emitters.py`): `jaxfne/emitter_registry.py` (`register_channel` / `get_channel`), `jaxfne/sanity_delta.py:1`, `jaxfne/sanity_runtime.py:1`, `jaxfne/intervene.py:1`, `jaxfne/optim/__init__.py:19` (`HYBRID`), `jaxfne/__init__.py:96` (`above` -> `below`), `jaxfne/emitters.py:5297` (`2000+` -> `5000+`).
- **Owner / Behavioral Decisions (REPORT_ONLY):**
  - `jaxfne/util.py:1163` summary fallback `'0.5.13'` vs `_JAXFNE_VERSION`.
  - `jaxfne/public_surface.py` `_ADVANCED` / `ADVANCED_NAMESPACE` missing 7 exposed module attributes (`multiscale`, `hdp_rules_pkpd`, `hdp_rules_multiscale`, `emitter_registry`, `anatomy_chen2023`, `adex_destexhe`, `hdp_rules_ephaptic`) and `0.4.13-pass1` contract identifier.
  - `jaxfne/emitters_adex2comp.py:81` `parameterization_mode` stored without validation.
  - Ruff `B023` late-binding closure warnings (`optim/core.py`, `tfne.py`, `multiscale/coupling.py`, `vis/tutorial_panels.py` — numerical paths).
  - Checkout-coupled / protocol module placement (`protocol_c/d/e`, `experiment_a`, `h3`, `h4`, `w1a`–`w3b`, `experimental_hpc`) and internal provenance tags in source.

## Round 6 — Scripts & Tests (`scripts/`: 200 files; `tests/`: 659 files)

- **Opus 5.5 diagnosis:** `/home/hamm/.cache/claude-tmp/opus_tournament/diag_round_6.md` (`1` major Round 2 clean-clone regression, `4` minor fixes, `3` REPORT_ONLY).
- **Verified & Fixed:**
  - `docs/reference/contributing.md:35`: restored `python3 scripts/evidence_inventory.py` so `tests/test_v0342_evidence_inventory_paths.py::test_agent_context_inventory_commands_resolve` passes in clean checkouts without `internal_docs/`.
  - `scripts/export_dashboard_notebook.py:8`: fixed stale `--slug caminos-plos` -> `--slug caminos-plos-2026`.
  - `scripts/audit_vocabulary.py:64,73` & `scripts/audit_public_docs_language.py:36`: removed 3 stale `EXEMPT_PREFIXES` for nonexistent `docs/v047_refactor_audit.md` and `docs/HDP_REPORT.md`.
  - `ruff check jaxfne tests scripts`: resolved all 58 baseline errors (`3` `F541` + `17` `E731` via `ruff --fix --unsafe-fixes --select F541,E731`, and `38` `E702` semicolon splits across 4 scripts and 6 tests) without altering any test assertion or tolerance.
- **Deferred / REPORT_ONLY:**
  - `scripts/run_test_gate.py:688` (`lint_ruff` checks `jaxfne/` only — widening to `tests/`/`scripts/` is a gate-scope call).
  - `scripts/build_manuscript.py:355,361,384` (`v0.5.13` G-0 manuscript freeze title — keep under G-0 freeze).
  - `scripts/generate_surface_contract.py` & `ed03`/`ed08` intentional legacy path lists.

## Round 7 — Control Stacks, Release Docs & Artifacts (`artifacts/`, 1,498 files)

- **Opus 5.5 diagnosis:** `/home/hamm/.cache/claude-tmp/opus_tournament/diag_round_7.md` (`3` major, `7` minor, `6` REPORT_ONLY).
- **Verified & Fixed:**
  - `artifacts/release/jaxfne-0-5-15-full.md`: resolved §9 vs §10 wording conflict (`:144` now reflects Soplata 2017 / Liang 2015 / macaque `M1`–`M5` already delivered in this RC and lists `task-post0515-*` as post-v0.5.15 work), clarified `15/15` lane breakdown (`11 + 4 = 15`, plus `13` foundational models inside `broad`, `:132`), updated `"rate-matched"` -> `"firing-restored"` (`:24,80`), and updated `supplement.pdf` page count (`13 pp` -> `15 pp`, `:124`).
  - `artifacts/release/v0_5_15_owner_decision_packet.md`: added `Historical / Pre-47f8f8e7 Carried Checks` sub-heading above `:23` (`ebbc46ba` rows).
  - `artifacts/release/current_release_authorities.json`: updated `0.5.13` -> `0.5.14` published authority (`v0_5_14_release_receipt.json`), preserving `O-V0515` hold.
  - `artifacts/state.md`: marked superseded `B3` metrics at `:22` (`csd_units="V"`, `FIM cond=3574.4`, `NHP2 2.74 Hz/1.09x`, `3.88 Hz`), updated receipt pointers (`:7`), and updated `2026-12-14` active posture (`:83,93`; final SHA stamp deferred to Step 8).
  - `artifacts/todo_stack.md`: updated `:15` RC summary from `659cef59` -> `47f8f8e7`, deleted completed campaign bullet (`:29`) & empty `0.5.15 proposed` section (`:103-105`), retitled `:88` to `Unscheduled Replication Lanes & Follow-on Cleanup`, fixed `:151`, dropped Windows lane path (`:5`), and repointed archived files (`release_plan_0.5.9-0.6.0.md`, `p056_s08_column_study.md`, `onum_measure.py`) to `/mnt/f/warehouse/jaxfne/archive_pre_v0514_2026-12-10/`.
  - `artifacts/README.md:30`: generalized `papers/` description across all 19 lane directories.
  - Repointed archived plan/study pointers in `artifacts/control/skills/jaxfne-release/SKILL.md:28`, `artifacts/control/harness/evidence_and_workflow_rules.md:148`, `artifacts/assurance/issue_log/ISSUE_LOG.md:22,75`, `artifacts/programme/design/plans/arxiv_paper_plan.md:81`, and `artifacts/programme/design/plans/ocma/ocma_jaxfne_0.5.10-0.5.15.md:27-28,54`, and updated `HARNESS_MANIFEST.json` via `scripts/harness/sync_skills.py --update --manifest`.
- **Owner / Process Decisions (REPORT_ONLY):**
  - `artifacts/changelog.d/`: empty; `v0.5.15` changelog block is hand-written in `docs/reference/changelog.md`.
  - Stage B SHA restamp across `v0_5_15_owner_decision_packet.md`, `jaxfne-0-5-15-full.md`, and `state.md` after Step 8 exact-SHA gates.
  - `ISSUE_LOG.md` bounded `P-052`/`P-056` vs `jaxfne-release/SKILL.md` open-section rule.
  - `open_stack.md` (`O-FIG05`, `O-V0515`, `O-ARXIV`) and `todo_stack.md` owner queue (`task-neuroai-2027`): untouched owner-held rows.
  - `artifacts/memory.md` (`jaxfne.multiscale` row pending public-tier ruling) and `58` unpinned historical files outside `etudes/`/`runs/` (future warehouse archival pass).


---

## Step 8 — Final Opus 5.5 Evaluation & Exact-SHA Qualification (`6ece874a`)

- **Final Independent Evaluation (Claude Opus 5.5 CLI):** `eval_final.md` (`REVISE`, caught R-1 pre-0.6.0 scope) -> `eval_final_r2.md` (`REVISE`, caught F1 post-0.5.14 acceptance criteria) -> `eval_final_r3.md` (**`VERDICT: ACCEPT`** on `6ece874a`).
- **Exact-SHA Qualification Gates at `6ece874aac18f5851cbe115272df62300013c382`:**
  - Isolated shared-clone CPU `scripts/run_test_gate.py broad --no-stamp`: **`9,136 passed, 55 skipped, 0 failed`** (`693.50s`) + **`15/15` paper lanes** (**`575 passed, 14 skipped, 0 failed`**).
  - `scripts/run_test_gate.py report`: **PASS** (all versions consistent `0.5.15`).
  - `scripts/check_tree_size.py`: **`files=2985 total=71399248 budget=96400000 over_cap=5 violations=0`**.
  - `scripts/check_record_integrity.py --check`: **`records=304 pinned=304 violations=0 moves=0`**.
  - `ruff check jaxfne tests scripts`: **All checks passed (`0` errors, down from `58`)**.
  - `paper/source_to_field/check_manuscript_style.py`: **OK** (`figS01..figS20` order valid).
  - `mkdocs build --strict`: **PASS (`2.71s`)**.
  - `python -m build` + `twine check` + `scripts/harness/audit_public_private_boundary.py`: **PASS**.
  - Isolated wheel smoke: **`PUBLIC_EXPORTS == 209`**, `examples/hstate_public_api_extensions.py` PASS, `tests/test_unseen_public_api_model.py` **`1 passed in 9.45s`**.
  - Targeted GPU suite (`test_multiscale.py`, `test_emitters_hh.py`, `test_emitters_adex2comp.py`, `test_propofol_flagship.py`): **`65 passed in 548.99s`, `0 failed`**.
  - `tests/test_hh_batch.py`: **`20 passed`** (`py315ci` f32 `7.19s`), **`20 passed`** (`py315ci` f64 `7.22s`), **`20 passed`** (`jaxfne` `13.17s`).
