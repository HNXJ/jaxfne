# Downstream Compatibility (`jnwb`, `jomission`, `E5-NWB`) & `G-0` / JOSS Eligibility Audit (`dev@a03e2e8b`)

## 1. Downstream Compatibility & `E5-NWB` (`D01`)
- **`/mnt/e/repos/jnwb` (`ad611ea39970acb63c2615e39c662fb349d399eb` vs `jaxfne@a03e2e8b164799b716d94ba35f9f2ce9c8836993`, whose `jaxfne/` package tree is byte-identical to PyPI `0.5.12` `RC_SHA` `9acdebe6` / `main` `c818896c` tree `ab15703a`):**
  - `tests/test_jaxfne_ground_truth.py`: **`12 passed, 0 skipped, 0 failed` (`17.44 s`)**.
  - `jnwb/` & `pyproject.toml`: `0` runtime `jaxfne` dependencies; `artifacts/evidence/0.2.17/generate_jaxfne_delayed_broadband.py:69-72` uses `jaxfne.jnwb_view.to_jnwb_trials`. **`0` `pynwb_compat` references.**
- **`/mnt/d/repos/jomission` (`228936e370332ed979c666df73ccbc8fbdc0cb04`):**
  - Pins `jaxfne==0.5.8` (`pyproject.toml:18`). Uses public APIs (`Configuration`, `Model`, `construct`, `Simulation`, `RuntimeConfig`, `simulate`, `ContinuationState`, `hdp_rule`, `emitters`, `emitters_adex`, `analysis`, `fields.proxy`) plus internal `_construct_adex` (`construct_adex_model`, `adex_external_drive_kwargs`, `adex_kernel_args` at `allen_v1_replica.py:187,207`, `caminos_stack.py:353`), `_config._counts_from_fractions`, `_construct_population._SUITE2_LAYER_FRACTIONS`.
  - **Signature commitment (`A02`/`C01`/`C02`):** Preserve backward-compatible call signatures on `_construct_adex.{construct_adex_model, adex_external_drive_kwargs, adex_kernel_args}`, `_config._counts_from_fractions`, and `_construct_population._SUITE2_LAYER_FRACTIONS` (new parameters optional with `None`/historical defaults) until `jomission` unpins in `D04`.
  - **`0` `pynwb_compat` calls or references** across all tracked and untracked files.
- **`E5-NWB` (`jaxfne/pynwb_compat.py`) Recommendation:**
  - Safe to emit a `DeprecationWarning` in `0.5.13` (if Hamm approves `D02`) and schedule removal in `0.6.0`, while keeping `jaxfne.jnwb_view` as the canonical NWB bridge.

## 2. `G-0` & PR `#139` Day 1 Publication / JOSS Eligibility Inventory (`E01`)
- **Claim Ledger (`scripts/check_manuscript_claims.py`, `check_claim_ledger_055.py`):**
  - `claim_ledger_055 VALID`: `cited_not_in_ledger = 0`, `status_outside_tier = 0`, `orphan_candidates = 0`, **`uncited_ledger_ids = 13` (`CL-22..CL-34`)** needing manuscript mapping in `E02`.
- **Public History:** **`3,935` commits** spanning `2026-05-16` (`b57b15bb`) to `2026-12-05` (`a03e2e8b`).
- **JOSS Submission & Review Criteria Mapping (`joss.readthedocs.io`, checked `2026-12-05`):**

| JOSS Criterion | Current `jaxfne` Status | `0.5.13` Action |
|---|---|---|
| OSI open-source license | **PASS:** `LICENSE` (MIT, `1,073` B) | None |
| Public repo, history, issues/PRs | **PASS:** `HNXJ/jaxfne` (`3,935` commits) | None |
| Install, usage & API docs | **PASS:** `docs/start/install.md`, `quickstart.md`, `docs/reference/api/` | None |
| Automated test suite & CI | **PASS (`v0.5.12` `9acdebe6`):** `9,475` CPU tests, `release_ci.yml` (`3.11`/`3.15`) | None |
| Community / contributing guidelines | **CLOSED in `B-2026-12-05-1`:** `CONTRIBUTING.md` added (non-duplicative) | None |
| Metadata & archival DOI | **PASS:** `CITATION.cff` (`0.5.12`), Zenodo DOI `10.5281/zenodo.21448155` | Bump on `0.5.13` |
| `paper.md` (6 sections) + `paper.bib` + AI disclosure | **GAP (`E02`):** Summary, Need, State of the Field (NEURON/Brian2/Jaxley/NetPyNE/LFPy), Design, Impact, AI Usage Disclosure | Draft on `dev` (PR `#139` untouched) |
| Claim-ledger `C1` completeness | **GAP (`E02`):** `13` uncited IDs (`CL-22..CL-34`) | Map in `G-0` manuscript |

## 3. `D04` Post-`B2` Compatibility & `task-pbtransfer` Check (`2026-12-05`, `jaxfne@e6d24bff`)
- **`jnwb` (`tests/test_jaxfne_ground_truth.py` against `jaxfne@e6d24bff`):** **`12 passed in 17.44 s`** (`0` failures).
- **`jomission` (`/mnt/d/repos/_jomission_clone_2` at `2d5f4b51`, `tests/test_allen_v1_silence.py` + `tests/test_allen_v1_units.py` against `jaxfne@e6d24bff`):** **`12 passed in 26.20 s`** (`0` failures). Internal symbols consumed by `jomission` (`_construct_adex.{construct_adex_model, adex_external_drive_kwargs, adex_kernel_args}`, `_config._counts_from_fractions`, `_construct_population._SUITE2_LAYER_FRACTIONS`) remain intact with backward-compatible signatures.
- **`task-pbtransfer` (`HNXJ/jomission` remote checked `2026-12-05` via `git ls-remote`):** `refs/heads/dev = 2d5f4b51fa9bcb3dbb3ec120c764f45007ddcd7f`, `refs/heads/main = 6aab7f4ebffc87d2214e0eea73b68a38ce8d3178`. No `_temp_pb_stack_transfer_20261201` branch or merged transfer exists on remote `origin`, so `24 CS/EX` + `O-1..O-9` remain preserved verbatim in `artifacts/todo_stack.md`.
