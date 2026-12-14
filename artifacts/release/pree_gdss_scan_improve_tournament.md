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
  - `.gitignore:75-80`: removed stale `skills/` comment and redundant `.cursor/`/`.opencode/` ignore lines already covered at lines 71 & 91.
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

