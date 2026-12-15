# JaxFNE `v0.5.16` Pre-Authorization Owner Decision Packet

- **Date:** 2026-12-15
- **Branch:** `dev` (integrated from `_temp_v0516_rc` / prior spillover tournament `ad09334513708f1b94c8d2b1a9ea81d0a238e209`)
- **Published Predecessor:** `v0.5.15` (`d503c010446c3f7f82ded8bc25e21374f77b08fe`, tag `v0.5.15` `b91e7e21`, `main` `339c6dc9`, PyPI `0.5.15`, receipt `artifacts/release/v0_5_15_release_receipt.json`)
- **Qualified Candidate Code/Docs/Metadata SHA (`CAND_SHA`):** `6334557662d0838415b8c97af9acebe991a3f6b7`
- **Qualified Candidate Tree SHA (`CAND_TREE`):** `689d4049e44a425552acd0e5228f323dceb730f6`
- **Package Version (`pyproject.toml` / `jaxfne.__version__`):** `0.5.16`
- **Target Release:** `v0.5.16` (**Stage B `main` promotion, tag `v0.5.16`, and PyPI publication remain HELD for exact-SHA owner authorization**)
- **Preserved Scientific & Publication Holds:** `O-ARXIV`, `G-0`, Paper #4, Phase C / `Ca2+` / bAP (`O-FIG05` / `main` holds remain untouched)

---

## 1. Exact-SHA Qualification Correspondence (`CAND_SHA = 63345576`, `CAND_TREE = 689d4049`)

All software, GPU, wheel, static, and non-writer audit gates below executed directly against `CAND_SHA = 6334557662d0838415b8c97af9acebe991a3f6b7` (`CAND_TREE = 689d4049e44a425552acd0e5228f323dceb730f6`). Only this packet, `artifacts/state.md`, `artifacts/todo_stack.md`, and `scripts/tree_size_allowlist.json` (`budget_files: 3070 -> 3071`) are added in the subsequent stamp commit (`PACK_SHA`) and `dev` merge commit, preventing receipt self-reference.

| Gate / Check | Environment | Result | Exact Verified Details |
|---|---|---|---|
| `scripts/run_test_gate.py broad --no-stamp` (`63345576`) | Clean `--shared` clone (`JAX_PLATFORMS=cpu`, Python 3.14.4) | **PASS** (`rc=0`, `35m26s`) | Main pytest: **`9,163 passed, 55 skipped, 0 failed`** (`744.92 s`) + **`16/16` paper lanes PASS** |
| Targeted CUDA GPU suite (`test_field_spectral_and_ephaptic.py`, `test_agent_api_epistemic_and_clean_cwd.py`, `test_epistemic_gate_052.py`, `test_multiscale.py`, `test_emitters_adex2comp.py`, `test_wacongne2012_api.py`, `test_liang2015_api.py`) | NVIDIA RTX A4000 (`jax 0.10.2` CUDA 12, `XLA_PYTHON_CLIENT_PREALLOCATE=false`) | **PASS** (`rc=0`) | **`77 passed, 0 failed`** (`428.77 s`) |
| `scripts/run_test_gate.py report` + `sync_release_metadata.py` + static/docs/harness/MkDocs (`63345576`) | Clean worktree (`JAX_PLATFORMS=cpu`) | **PASS** (`rc=0`) | `ruff` clean (`0` errors), `tree-size` `3,070` files (`72,832,063` B, `violations=0`), `record-integrity` `309/309 pinned, violations=0`, `check_replications.py --check` (`unlisted=0, stale=0`), `audit_doc_code_integrity.py --check` (`pass`), `audit_public_docs_language.py --check` (`pass: true`), `audit_vocabulary.py --check` (`pass`), `sync_skills.py --check` (`17` canonical skills), `check_harness_integrity.py` (`PASS`), `build_dashboard_data.py --check` (`fresh`), `mkdocs build --strict` (`3.00 s`) |
| Distribution build & `twine check` (`63345576`) | `python -m build` (`hatchling==1.33.0`) + `twine check` | **PASS** (`rc=0`) | `jaxfne-0.5.16-py3-none-any.whl` (`sha256=deb88d4e365715f12bec44fabb6f1822e0c6427dd43035ebd58a44a2a2f979c0`, bit-identical to CI) · `jaxfne-0.5.16.tar.gz` (`sha256=c8b34101f3aec4baae945dea6ca8ff5a18f7a71530bf1e282d846321cdd16465`) |
| Hosted `CI (Release)` (`release_ci.yml`, `84757c9fb407627bae288b89d6d1d7a0304a98cb` / tree `c1b8d96de564206d4f272a5ae949b68f3e15c7b0`) | GitHub Actions run [`49587279909`](https://github.com/HNXJ/jaxfne/actions/runs/49587279909) (`1h24m55s`) | **PASS** (`7/7`) | `static-docs` (`1m18s`), `release-test (3.11)` (`1h23m27s`), `release-test (3.15)` (`1h8m1s`), `paper-lanes` (`16m58s`), `publication` (`1m41s`), `release-build` (`49s`), `release-gate` (`4s`) · artifact `release-dist` ID **`16910457885`** (`41,134,385` B): wheel `deb88d4e365715f12bec44fabb6f1822e0c6427dd43035ebd58a44a2a2f979c0`, sdist `a77cb6cd668d85f9b12a983e63b7849b9fb171f413755d1db55cc38bafc6c0da`; CI-wheel isolated `verify_wheel_consumer_workflows.py` **`status: PASS`** (`site_packages_verified: true`, `catalog_count: 406`) |
| Isolated-wheel consumer qualification (`tests/verify_wheel_consumer_workflows.py --require-site-packages`) | Fresh external venv (`site-packages`, `PYTHONPATH` unset, external CWD, `JAX_PLATFORMS=cpu`) | **PASS** (`rc=0`, `13 s`) | `status: PASS`, `version: "0.5.16"`, `site_packages_verified: true`, `catalog_count: 406`, `skipped_optional_modules: []`, `obs_vm_units: "mV"`, `obs_lfp_cal_units: "uV"`, `poisson_compat_status: "converged"`, `poisson_incompat_status: "failed"` (`incompatible_source`) |
| Non-writer audit (`fcc53933` on `63345576`, `ad093345..63345576`) | Independent read-only auditor | **`VERDICT: ACCEPT`** | Verified items 1–4, `git status` clean, `PUBLIC_EXPORTS == 209`, and all exact `path:line` bindings |

---

## 2. Narrow Closure Verification (Items 2–5)

### Item 2 — Capability Discovery Filtering (`jaxfne/public_surface.py`)
- `capability_catalog_diagnostics()` (`jaxfne/public_surface.py:761-774`) resolves submodule exports exclusively through `_CURATED_SUBMODULE_EXPORTS` (`jaxfne.tutorial_utils`, `jaxfne.vis.tutorial_panels`) and module `__all__` (never raw `dir(submod)`), filtering out `_`-prefixed symbols (`_make_field_solution_report`), `_EXCLUDED_ADVANCED_SYMBOLS` (`LegacyMultiAreaSpectrolaminarObjective`, `teaching_control_spectrolaminar_resonance_source`), `_EXPERIMENTAL_INTERNAL`, and `DEPRECATED:` helpers (`save_png`).
- `PUBLIC_EXPORTS` remains `209` symbols; isolated-wheel `catalog_count` dropped from `426` to `406` (`tests/test_agent_api_catalog.py::test_capability_catalog_excludes_internal_and_deprecated_helpers` PASS).

### Item 3 — Observation Numerical, Unit, Epistemic, & Provenance Agreement (`jaxfne/fields/probes.py`, `jaxfne/agent.py`)
- `CalibrationTransform` accepts optional finite nonzero `scale`, finite `offset`, and hashable `quantity_units` (`tuple[tuple[str, str], ...]`) compatible with `FieldOutput` JAX pytree aux data; invalid values raise `EpistemicRefusal`.
- `apply_calibration()` scales compatible quantities (`lfp_proxy`/`phi_e_proxy` for potential units; `csd_proxy` for volumetric `"/"` units or explicit `quantity_units`) without mutating originals or altering `scale=None, offset=0.0` identity.
- `agent.observe()` verifies cross-quantity honesty: a potential-only `"uV"` calibration on `FieldOutput` scales `lfp_proxy` (`raw * 1e3`, `obs_cal / obs_phys == 1e6` between `uV` and `V`) while leaving `csd_proxy` at `RELATIVE_PROXY` / `"relative"` / `calibration=None` unless explicitly mapped in `quantity_units` (`tests/test_agent_api_epistemic_and_clean_cwd.py` PASS on CPU & GPU).

### Item 4 — Wacongne (`alt_idx` `620564a9`) Downstream Claim Disposition

| Surface | Disposition |
|---|---|
| `artifacts/etudes/papers/wacongne2012/RESULT_P3.md` | **Closed/Superseded:** `:3-6` explicitly excludes Fig. 5 (`V3` alternating) from the `p < 0.011` claim and marks historical `e228ffe1` Table 1 values (`16.47 vs 0.35 Hz`, `d=23.24`, `d=31.43`) superseded by `620564a9` (`§6 M1` `d=1.32`/`0.98`, `§7 C_canon_B` honest partial `d=1.36`/`1.23`). |
| `artifacts/etudes/papers/wacongne2012/RESULT_P6.md`, `LEDGER.md` | **Closed:** `WAC-V3-ALT` is `not reproduced` (`+0.61 Hz` mean over fresh seeds `100..102`, fails strict per-seed check) with `e228ffe1` provenance noted. |
| `dashboard/models/wacongne2012.md`, `dashboard/sources.json`, `docs/start/replications.md`, `dashboard/notebooks/wacongne-2012.html` | **Closed:** All four explicitly label `wacongne2012` `mixed` / `P6 FAIL` and document `V3-ALT` failure after the `620564a9` `alt_idx` fix (`wacongne-2012.html:152` explicitly marks the plotted `e228ffe1` trace superseded). |
| `paper/source_to_field/main.tex:378`, `supplement.tex:220` | **Closed:** `main.tex:378` reports the corrected even-index `P_A` NMDA contrast (`d=1.32, p=0.041`); `supplement.tex:220` reports `6/8` pass and `2/8` partial (`Figs. 5, 8`). |
| `results/wacongne2012_{receipts,full1to1_receipts}.json` | **Preserved as frozen `e228ffe1` historical receipts:** Unedited, explicitly superseded in `RESULT_P3.md` and `wacongne-2012.html`. |

### Item 5 — Observational Consolidation in Jynx & OCMA
- **Jynx (`HNXJ/jynx` `dev@4fca572624d16adf537854d2409a2e32c53a676f`):** Appended `scroll-jaxfne-20261215-v0516-spillover-tournament` to `knowledge/scrolls/portfolio_scrolls.jsonl` (`"costs": null`, observational-only, no duplicate); gates passed (`453 passed`, `artifacts_check` ACCEPT, `skills_aligned` 0 findings).
- **OCMA (`HNXJ/ocma` `dev@9dc43f00a34fa4d5c88c5ff9a44c94e3d92b9f8f`):** Appended `§5 JaxFNE v0.5.16 Replication Spillover & Skills–Docs–Code Tournament (2026-12-15, Observational-Only Addendum)` to `evidence/ocma1_cross_project/OCMA1_NATURAL_CASE_PORTFOLIO_AND_METHODOLOGY_2026-12-08.md` (`unknown` token/USD costs, `OCMA-2` non-superiority boundary preserved); gates passed (`74 passed`).

---

## 3. Replication Status & Preserved Failed Criteria (`API Qualification != Scientific Reproduction`)

| Paper | Dashboard Class | `P6` API Qualification | Scientific / `P3` Reproduction Status & Preserved Failures |
|---|---|---|---|
| `liang2015_pknmm` | `reproduced (conditional)` | **PASS** (`4/4`) | Reproduces 9 empirical covariate sets (`lambda_peak = 1.49` by construction); literal adiabatic flat PE (`0.932–0.934`) preserved. |
| `soplata2017` | `reproduced (conditional)` | **PASS** (`P6-API-HH`) | `spm=3` alpha & `127.7 deg` PAC shift pass; strict fresh-seed `spm=1/2`, `20+20` grid, and Fig. 5 fail (preserved). |
| `wacongne2012` | `mixed` | **PASS** (`3/3` parity) | `P6` `V1-ODDBALL` passes; `V3-ALT` (`+0.61 Hz`, post-`620564a9` `alt_idx` fix), `V5-OMISSION` (strict per-seed), `V7-FIG9-NEG`, and `V0-LITERAL-L0` **FAIL** (preserved). |
| `jansenrit1995` | `reproduced (conditional)` | **Partial** (`JR-P6-API-CONFIG` gap) | `JR-E1..E4` alpha `8–13 Hz` pass on fresh seeds `100, 101`; `Configuration` bridge gap preserved. |
| `brunel2000` | `reproduced (conditional)` | **PASS** (`dt=0.5 ms` `8/9`) | `BRU-E2` (`200.0 vs 180.0 Hz`) **FAIL** at `dt=0.5 ms`; `dt=0.1 ms` `12,500`-cell GPU OOM / CPU `420 s` runner limit preserved. |
| `vogels2011` | `off` | **PASS** (`VOG-P6-API`) | `VOG-RE-P3-PRESERVED` **FAIL** (`4.126 Hz` vs `3 Hz` target) preserved. |
| `potjans2014` | `off` | **PASS** (`POT-P6-API`, `n=800, 1s`) | `0.1`-scale `P3 v2` (`7,717` cells) **off** (`R-L23E`, `R-L5E`, `O-IE L5`, `CV L6E/L6PV`, `O-ORD` fail) preserved. |
| `destexhe2009` | `FAIL` | **PASS** (`DES-P6-API`, `N=200` `~217 Hz` saturated) | Full-scale `P3 v3` (`N=2000`) **FAIL** (`0/5` seeds close `E1–E3`) preserved. |
| `gsdr2026` | `FAIL` | **PASS** (`GSDR-P6-API`, undriven CPU `45` start-up spikes, `0` in `[500, 1000] ms`, `kappa=null`) | `P3` fit **FAIL** (`0/5` seeds pass `G2`/`G3`; CPU-only boundary) preserved. |
| `mejias2016` | `in progress` (`P2`) | N/A | Unsigned `P3_v2_draft.md` pinned (`>=4/5` seeds, `6–18 Hz` alpha, `/home/hamm` refactor prerequisite); awaits owner P3 signature. |

---

## 4. Release & Governance Disposition

1. **Software release `v0.5.16` (Stage B — `O-V0516`, owner-held):** Stage A complete across `CAND_SHA = 6334557662d0838415b8c97af9acebe991a3f6b7` (`CAND_TREE = 689d4049e44a425552acd0e5228f323dceb730f6`) and hosted `CI (Release)` run [`49587279909`](https://github.com/HNXJ/jaxfne/actions/runs/49587279909) (`7/7` PASS on `CI_TESTED_SHA = 84757c9fb407627bae288b89d6d1d7a0304a98cb`, `release-dist` artifact ID **`16910457885`**). Recommend authorizing Stage B (`main` promotion, tag `v0.5.16`, PyPI publication of `release-dist` `16910457885`) only on explicit exact-SHA owner sign-off.
2. **Zero branch debt:** Exclusively `main`, `dev`, `gh-pages` remain on `origin` and locally.
3. **Preserved holds:** `O-ARXIV`, `G-0`, Paper #4, Phase C / `Ca2+` / bAP remain held; subsequent replication development proceeds only under the approved roadmap (`v0.5.17` `mejias2016`/`mazzoni2015`/`lee2025` pending owner `P3` signatures).
