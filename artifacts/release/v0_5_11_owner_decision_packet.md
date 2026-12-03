# JaxFNE v0.5.11 Owner-Decision Packet & Release Readiness Assessment

**Baseline:** `dev@9f19c339` (tested code/gate candidate `fc8a679a`; prior release `v0.5.10` `3e8af3bb` / `main` `e44462f8`).
**Campaign scope:** Frozen for `v0.5.11` (`O-0511` option 1: `11A`, `task-adex-source-feedback`, `11B`, fast `11E`, early `11D`/`11C` closures). Zero unrequested features, zero edits to `task-ephaptic` (`0.5.12`), `P-055` (`REJECT` preserved), tolerances, GPU boundaries (`O-GPU`), or `task-pbtransfer` (`11H` rows).

---

## Part 1 — Owner Decisions Needed (5 Decisions, Ranked Options)

### Decision 1 — `O-0511 (b)`: Ratify `artifacts/goal_stack.md` Text Update

Current `artifacts/goal_stack.md` carries four stale lines against repo/ruling state (`G-0` `"at most 80 references"` vs `2026-10-28` removal in `arxiv_paper_plan.md:4`; `G-1` `"script not yet ported"`; `G-3` fixture work moved to `jnwb` `T-11` on `2026-11-25`; `G-4` `"published on dev push"` vs `main` push in `.github/workflows/dashboard.yml` since `2026-11-28`), plus two new `0.5.11` checkable goals proposed in `O-0511`.

- **Option A *(Recommended)*:** Ratify the exact `artifacts/goal_stack.md` replacement below (fixes stale `G-0`..`G-4`, points `G-3` check cleanly to `jnwb` tests, adds `G-5` compile-cache reuse & `G-6` release-record budget checks):

```markdown
# goal stack

Top = current focus. Goals here are what Hamm said; agents propose edits in `p-jaxfne`. The
0.5.x programme goals stay in `todo_stack.md` ("Goals in plain words").

- G-0 be able to submit the jaxfne paper to arXiv: 8 main and 16 supplementary figures, checklist C1-C12 at 100/100 (Hamm 2026-10-25, ref cap lifted 2026-10-28). Held by: `artifacts/programme/design/plans/arxiv_paper_plan.md`; every paper task names its figure or checklist item.
- G-1 be able to read every jaxfne release as tables generated from changelog fragments, claim-checked (Hamm 2026-10-12). Held by: `python scripts/release_body.py --tag <next> --check` PASS (`tests/test_release_body_script.py`).
- G-2 be able to run CAMINOS Fig. 1 through the jaxfne API within the port's tolerance (Hamm 2026-10-12: build the features, then P6). Held by: P6 v2 PASS (`artifacts/etudes/papers/caminos/RESULT_P6.md`).
- G-3 be able to hand `jnwb` a jaxfne simulation with known lag and spectrum as a test fixture (Hamm 2026-10-12, `204dfdaa`; fixture work moved to `jnwb` `T-11`, `2026-11-25`). Held by: the recovery test in `jnwb` `tests/`.
- G-4 be able to see every scored replication at https://hnxj.github.io/jaxfne/dashboard/, published on `main` push (Hamm 2026-11-28). Held by: `python scripts/build_dashboard_data.py --check`, `python scripts/generate_replications_page.py --check`, and `.github/workflows/dashboard.yml`.
- G-5 be able to reuse one `jit` `Model` across any two calls and get a fresh `Model`'s result (0.5.11). Held by: parameter-walk & compile-cache tests over `Simulation` and `RuntimeConfig` (`tests/test_jit_cache_call_values.py`, `tests/test_consumption_gate_055.py`).
- G-6 be able to add a release's records without a file-budget emergency (0.5.11). Held by: `git ls-files` at most `budget_files - 160` (`2828`) ahead of `task-b2gpu` (`132` GPU receipts).
```

- **Option B:** Fix only stale facts in `G-0`, `G-1`, `G-4`, retire `G-3` to `jnwb`, and omit `G-5`/`G-6` from `goal_stack.md`.
- **Option C:** Keep `goal_stack.md` unchanged and defer `O-0511 (b)` to `0.5.12`.

---

### Decision 2 — `O-0511` / `task-reviewfu (c)`: Exact `Net` / `Config` Deprecation Wording & Timing

Four sites still advertise `"removed after 0.4.14"` while `Net` and `Config` remain exported compatibility aliases in `0.5.11` (`tests/test_public_surface_contract_v0413.py:69-71` keeps both in `__all__` and `COMPATIBILITY_DEPRECATIONS`; `jaxfne/__init__.py:11` also eagerly imports `Config`, so only `jaxfne.Net` warns on attribute access).

**Exact proposed wording (uniform across `public_surface.py:114-115`, `__init__.py:491`, and regenerated `artifacts/assurance/api_contracts/public_surface_contract_v0413.json`, plus updating `"Deprecated for 0.4.14 removal"` docstrings at `neuronal_tensor.py:1605,2004`):**
- `Net`: `"Use Model instead; Net is a deprecated compatibility alias scheduled for removal in 0.6.0."`
- `Config`: `"Use Configuration instead; Config is a deprecated compatibility alias scheduled for removal in 0.6.0."`
- `neuronal_tensor.py:1605,2004`: `"Deprecated compatibility alias scheduled for removal in 0.6.0; see ``jaxfne.public_surface.COMPATIBILITY_DEPRECATIONS``."`

- **Option A *(Recommended)*:** Approve the wording above for landing **in `0.5.12`**, keeping `jaxfne/` byte-identical to `fc8a679a` (`3e8af3bb..fc8a679a`) for the `0.5.11` release candidate (except the owner-authorized `0.5.11` version literal bump at RC cut).
- **Option B:** Land the 4-site wording update (plus any `test_public_surface_*` test/contract sync) **inside the `0.5.11` RC commit** before final `release_ci.yml` + `run_test_gate.py rc`.
- **Option C:** Keep `"removed after 0.4.14"` as historical metadata and drop `task-reviewfu (c)`.

---

### Decision 3 — `O-0511` / `task-filebudget` Cut 2 (AT-10-N20 24 HTML pages, 13.8 MB)

- **Recommendation *(Defer Cut 2)*:** Defer Cut 2 (`O-0511` precondition: `lfp.html` time-axis audit + reversing `O-66`). Current tracked files (`2,709` pre-packet / `2,710` with this packet) already sit `118` files below the `2,828` `0.5.11` goal (`budget_files 2,988 - 160`) and `22.3 MB` below the `96.4 MB` cap (`74.1 MB`), leaving room for `task-b2gpu`'s `132` GPU receipts later without disturbing frozen `AT-10-N20` / `F2` evidence ahead of `0.5.11`.
- **Option A *(Recommended)*:** Defer Cut 2 to `0.5.13` (before manuscript/atlas refreeze) and close `task-filebudget` for `0.5.11` on cuts 1 + 3 + class 7.
- **Option B:** Hold `0.5.11` until `lfp.html` time-axis audit and `O-66` reversal execute.

---

### Decision 4 — `task-pbtransfer` (`11H`) vs `v0.5.11` Release Coupling

- **Verified remote/destination state (2026-12-03):** `HNXJ/jomission` remote exposes only `dev` (`31d546b1`) and `main` (`baeda246`). Neither `_temp_pb_stack_transfer_20261201` nor `_temp_plasticity_boat` exists on remote `origin`; commit `84ae3144` (`JAXFNE_STACK_TRANSFER_2026-12-01.md`) exists only locally in `/mnt/d/repos/_jomission_clone_2` (`NOT_MERGED_IN_ORIGIN_DEV`). A follow-up `jchat` ask (`316e63e6e64048d18438935b77cea4cf`) is queued to `p-jomission,fixationboat` (`online=[]`). All 24 CS/EX and `O-1..O-9` rows remain preserved in `jaxfne`.
- **Option A *(Recommended)*:** Decouple `task-pbtransfer` cleanup from the `0.5.11` release gate; ship `0.5.11` with source rows preserved and delete them in a later `dev` commit once `HNXJ/jomission` destination merge is verified via `git ls-remote`.
- **Option B:** Wait for Fixationboat / manual merge of `84ae3144` into `HNXJ/jomission` before cutting `v0.5.11`.

---

### Decision 5 — `O-R04` (`T-MATCH` Python 3.11) & `v0.5.11` Release Go (Two-Stage Gate 5)

- **`O-R04` options:** No local Python `3.11` venv exists on `vlix` (`sudo` / `uv` needed per `state.md:26`), matching the `0.5.10` Gate 2 posture (`v0_5_10_release_receipt.json:32`):
  - **Option A *(Recommended)*:** Grant an `O-R04` acceptance exception for `v0.5.11` matching `v0.5.10` (local Linux `jax 0.10.2` Python `3.14` `broad` gate + hosted `release_ci.yml` `release-test` Python `3.11` & `3.15` full suites + local `run_test_gate.py rc`).
  - **Option B:** Pause `v0.5.11` RC until local Python `3.11` is installed on `vlix` and runs `run_test_gate.py broad`.
- **Two-stage Release Go needed from Hamm:**
  1. **Stage A (`RC Prep Go`):** Authorize bumping `0.5.10 -> 0.5.11`, running `assemble_changelog.py`, regenerating `docs/_static/atlas/manifest.json` (`--html-only`), pushing the bumped `RC` commit on `dev` / `_temp_rc0511`, dispatching `release_ci.yml`, and running `run_test_gate.py rc`.
  2. **Stage B (`Final Gate 5 Publish Go` — per final `RC_SHA`):** After reviewing final `RC_SHA` CI + `artifacts/attestations/rc_gate_attestation.json` + delta review, explicitly authorize tag `v0.5.11`, PR to `main`, GitHub Release, `publish.yml` -> PyPI, and updating `current_release_authorities.json`.

*(Owner-resolved elsewhere outside `0.5.11` blocker scope: `P-055` remains OPEN with non-writer `REJECT` until `135/0/0/0.npz` replay to `153986 us` exists; `task-ephaptic` remains in `0.5.12`; `O-GPU` remains in `0.5.12`; `P-052` in `0.5.14`; `P-053` on trigger; `T-FIG05`/`T-MAC` on macOS access.)*

---

## Part 2 — Dual-Model Audit & Exact-SHA Readiness Summary

1. **Neon (`gemini-4-neon-high`, `14a09e24`) — Verdict `HOLD` (`neon_adversarial_review.md`):**
   - Caught **blocking `.github/figure_env_lock.txt:88` mismatch** (`ruff==0.17.5` vs `pyproject.toml:75` `ruff==0.17.6`, confirmed failing `pip install --dry-run`) — **FIXED in `B-2026-12-03-1`** (`LOCK_DRYRUN_RC=0`).
   - Caught **version-bump traps** (`jaxfne/_model.py:315`, `test_atlas_suite.py:370` `docs/_static/atlas/manifest.json`, `CITATION.cff`, `docs/reference/citation.md`, `docs/start/{install,colab}.md`, `docs/reference/public_surface_contract.md`, `current_release_authorities.json`, Chrome-free `generate_readme_atlas.py --html-only`) — **integrated into Section 3 release sequence below**.
   - Caught **planning/dashboard contradictions** (`release_plan:12`, `ISSUE_LOG.md:104` `Closed.` above `REJECT`, uncommitted `tfne_replication_lanes_receipt.md`, `jansenrit1995.verdict` missing, stale `vogels2011`/`mejias2016` open notes) — **all FIXED in `B-2026-12-03-1`**.
   - Verified `check_fidelity_fix.py --range v0.5.10..9f19c339`: `ACCEPT` (`0` tagged commits of 75), `3e8af3bb..fc8a679a` `15` modified `jaxfne/` files map cleanly to the `11` `artifacts/changelog.d/` fragments.
2. **Sonnet (`claude -p --model sonnet`, `90` lines) — Independent Evidence Evaluation (`sonnet_evidence_eval.md`):**
   - Verified `jaxfne/` byte-identical across `b56230ad..9f19c339`, all pinned receipts (`288/288`, `class7` `26` files / `775,822` B, `receipt_durability_manifest` `18` lanes, closed batches), preserved boundaries (`task-ephaptic`, `T-94` R19, `P-055` `REJECT`, tolerances, GPU `recorded_on`, `task-pbtransfer` `24` CS/EX + `O-1..O-9`, reserved release files).
   - Clarified `O-PY311` closed in `ddbaed65` (`B3` receipts + `R04` exception; `T-MATCH` stays open) and resolved `"3 failed, 31 passed"` early `test_hdp_rules_ephaptic.py` flake as default-CUDA scatter-add nondeterminism (passes `34/34` under `JAX_PLATFORMS=cpu` and fails the exact `4` LIF scatter-add tests under unflagged CUDA).
   - Identified provenance-tier conflation (`state.md` `Version: 0.5.11`, pre-qual runs on `b56230ad`/`0.5.10`, `p11a_closeout_receipt` covering `B-2026-12-02-2`, `2828` todo goal vs `2988` script cap, `11R` score vs Gate 1) — **all FIXED in `B-2026-12-03-1`**.

---

## Part 3 — Exact Release Sequence & Closing Checks (`0.5.10 -> 0.5.11`)

Run ONLY after Hamm's Stage A go (and Decision 1–5 rulings):

1. **Record owner rulings & (if Decision 1/2 approved for `0.5.11`) apply approved edits:**
   - Apply Decision 1 (`goal_stack.md`) and Decision 3 (`task-filebudget` Cut 2 deferral note in `open_stack.md`/`todo_stack.md`).
   - Only if Decision 2 Option B is chosen: update the 4 `Net`/`Config` sites and run `PYTHONPATH=. /home/hamm/.venvs/jaxfne/bin/python scripts/generate_public_surface_contract.py`.
2. **Bump package & documentation version surfaces (`0.5.10 -> 0.5.11`, release date `YYYY-MM-DD`):**
   - Update `pyproject.toml:15`, `jaxfne/_model.py:315`, `mkdocs.yml:233`, `docs/_generated/version.md:1`, `CITATION.cff:5-6`, `docs/reference/citation.md:21`, `docs/start/install.md:9,14,18`, `docs/start/colab.md:4,23,85`, and `docs/reference/public_surface_contract.md:3`.
   - Note historical references in `docs/reference/api/core/runtime.md:156,180` & `docs/start/faq.md:14` (keep CPU-only scope; update `0.5.10 acceptance` / `moves to 0.5.11` wording if Hamm confirms `0.5.12` GPU deferral).
3. **Assemble changelog & regenerate canonical atlas manifest:**
   - `/home/hamm/.venvs/jaxfne/bin/python scripts/assemble_changelog.py --version 0.5.11 --date YYYY-MM-DD`
   - `/home/hamm/.venvs/jaxfne/bin/python scripts/generate_readme_atlas.py --html-only` (bumps `docs/_static/atlas/manifest.json` to `0.5.11` without Chrome)
   - `/home/hamm/.venvs/jaxfne/bin/python scripts/sync_release_metadata.py`
   - `/home/hamm/.venvs/jaxfne/bin/python scripts/release_body.py --tag v0.5.11 --check`
4. **Targeted RC smoke & commit `RC_SHA`:**
   - `pytest -q tests/test_changelog_fragments.py tests/test_public_docs_hygiene.py tests/test_release_body_script.py tests/test_release_metadata_sync.py tests/test_atlas_suite.py`
   - Stage exact paths and commit `RC_SHA` on `dev`; push `dev` via `git push git@github.com:HNXJ/jaxfne.git dev:dev`.
5. **Run hosted Release CI (`workflow_dispatch` on `dev`) + local RC gates on `RC_SHA`:**
   - Dispatch `.github/workflows/release_ci.yml` on `dev` at `RC_SHA` -> wait for ALL 6 jobs (`static-docs`, `release-test` 3.11 & 3.15, `paper-lanes`, `release-build`, `publication`, `release-gate`) to succeed.
   - In clean `--shared` clone at `RC_SHA` (`CPU` env):
     - `python scripts/run_test_gate.py broad`
     - `python scripts/run_test_gate.py rc` (writes `artifacts/attestations/rc_gate_attestation.json`, verifies `build`, `twine check`, `validate_release_artifacts`, clean-venv `wheel-smoke` at `0.5.11`)
     - `mkdocs build --strict`
     - `python scripts/check_replications.py --check && python scripts/build_dashboard_data.py --check && python scripts/generate_replications_page.py --check && python scripts/check_record_integrity.py --check && python scripts/check_tree_size.py --check`
6. **Delta non-writer review (`fc8a679a..RC_SHA`):**
   - Archive independent delta review verdict (`ACCEPT` / `NON-BLOCKING`) + SHA-256 receipts under `/mnt/f/warehouse/jaxfne/rc_<RC_SHA>/`.
7. **STOP — Request Hamm's Stage B per-SHA go** with exact `RC_SHA`, `release_ci.yml` run ID, `artifacts/attestations/rc_gate_attestation.json`, and `release_body.py --tag v0.5.11` output.
8. **Execute Gate 5 (ONLY after Hamm's explicit per-SHA `RC_SHA` go):**
   - Open & merge PR (`dev` at `RC_SHA` -> `main` via PR so tree SHA equals `RC_SHA`), tag `v0.5.11` at `RC_SHA`, create GitHub Release with `release_body.py --tag v0.5.11`, temporarily enable `.github/workflows/publish.yml` to verify/upload exact `release-dist` SHA-256 bytes to PyPI and disable afterwards, verify fresh-venv `pip install jaxfne==0.5.11` + `pip check`, write `artifacts/release/v0_5_11_release_receipt.json`, update `current_release_authorities.json` and `release_plan_0.5.9-0.6.0.md` `100/100`, stamp `state.md` for `0.5.12`, and push `dev`.
