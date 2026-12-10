# JaxFNE `v0.5.14` Pre-Authorization Owner Decision Packet

- **Date:** 2026-12-10
- **Branch:** `dev`
- **Qualified Candidate SHA:** `058a15b81493f3696f25a17c7bcad3268d10b265` (`tree 05814415b0d60150c84891a310ffe06748a7ee09`)
- **Current Package Version (`pyproject.toml`):** `0.5.13` (unbumped per release hold)
- **Target Release:** `v0.5.14`
- **Preprint:** *"From Sources to Fields: A Unified Toolbox for Computational Neural Biophysics"* (`paper/source_to_field/{main,supplement}.pdf`, arXiv-first, venue-neutral)

---

## 1. Canonical Qualification Results at `058a15b81493f3696f25a17c7bcad3268d10b265`

All gates ran in an isolated shared clone (`/home/hamm/.cache/claude-tmp/_clone_v0514`) checked out at `058a15b8`.

| Gate / Check | Environment | Result | Details |
|---|---|---|---|
| `scripts/run_test_gate.py broad --no-stamp` | CPU (`JAX_PLATFORMS=cpu`, Python 3.14.4) | **PASS** (`rc=0`, 20m55s) | Main pytest: `9,076 passed, 55 skipped, 0 failed, 0 errors` (602.28s) |
| Etudes 11 paper lanes (inside `broad`) | CPU (`JAX_PLATFORMS=cpu`) | **PASS** (`11/11`) | `brunel2000` (25), `caminos` (300), `gsdr2026` (15), `jansenrit1995` (19), `lee2025` (7), `mazzoni2015` (10), `mejias2016` (15), `pcl` (89, 14 skipped), `potjans2014` (36), `qlearning` (9), `vogels2011` (35) — subtotal `560 passed, 14 skipped, 0 failed` |
| `scripts/run_test_gate.py examples` | CPU (`JAX_PLATFORMS=cpu`) | **PASS** (`rc=0`, 59s) | All example scripts passed |
| Clean-clone LaTeX rebuild (`paper/source_to_field/main.tex`) | `pdflatex` + `bibtex` (x3) | **PASS** | `main.pdf`: `931,221` B, `18` pages, `0` errors / undefined / overfull; `supplement.pdf`: `931,128` B, `18` pages, `0` venue hits |
| Wheel build (`python -m build`) | Isolated build (`hatchling==1.33.0`) | **PASS** | `jaxfne-0.5.13-py3-none-any.whl`: `1,175,427` B (`sha256=ffa6da5f06af84189d5af99a904a1c496c057abcbfb2127924645d53ad87476e`); `jaxfne-0.5.13.tar.gz`: `34,557,799` B (`sha256=d6d695609650ead21a8dc11a18191d80239b451a485230344280579be8a75fb4`) |
| `scripts/run_test_gate.py wheel-smoke` + export check | Fresh venv (`_venv_v0514`, CPU) | **PASS** | `wheel smoke OK: 0.5.13`; `PUBLIC_EXPORTS=209` verified from `site-packages/jaxfne/__init__.py` |
| Live CUDA GPU pytest (`test_gpu_qualification_g1_g3.py`, `test_emitters_hh.py`, `test_solvers.py`) | NVIDIA RTX A4000 (`jax 0.10.2` CUDA 12) | **PASS** (`rc=0`, 139.12s) | `50 passed, 0 failed` |
| `scripts/replications/run_foundational_suite.py --all --no-traces` | NVIDIA RTX A4000 CUDA GPU | **PASS** (`rc=0`) | `13/13` `100/100 CONFIRMED_STABLE` (`R01` 4.39s, `R02` 8.35s, `R03` 1.83s, `R04` 3.51s, `R05` 2.86s, `R06` 15.54s, `R07` 1.62s, `R08` 12.10s, `R09` 8.67s, `R10` 2.05s, `R11` 5.80s, `R12` 12.77s, `R13` 2.83s) |
| `scripts/check_record_integrity.py --check` | Static repo audit | **PASS** | `records=303 pinned=303 violations=0 moves=0` |
| `scripts/check_tree_size.py --check` | Static repo audit | **PASS** | `files=2844 total=63930993 budget=96400000 over_cap=5 violations=0` (`058a15b8`; `2,845` files after adding this decision packet) |
| `scripts/check_replications.py --check` | Static repo audit | **PASS** | `findings=28 known=28 unlisted=0 stale=0` |
| `scripts/generate_errors_index.py --check` | Static repo audit | **PASS** | `2807 raise sites in 124 modules` |
| `ruff check jaxfne/` + `ruff check scripts/ tests/ examples/ --select E711,E712,E721,E722,F601,F632,F811,F821,F823,F402,F401,F841,E741,E402` | Static lint gate | **PASS** | `All checks passed!` |

---

## 2. Archive Recoverability & Phase 6A Calibrations

1. **Warehouse Archive Recoverability (`/mnt/f/warehouse/jaxfne/archive_pre_v0514_2026-12-10/`):**
   - Verified `140/140` `SHA256SUMS.txt` entries on disk and `140/140` deleted blobs from `0b5a5556..4383937a` (`git show 0b5a5556:<path>`); receipt saved to `/home/hamm/.cache/claude-tmp/archive_recoverability_receipt.json`.
   - Verified `0` `/mnt/f/` references in `jaxfne/`, `scripts/replications/`, or `paper/source_to_field/`.
   - During full-suite qualification (`8f3c0764`), `12` test-referenced legacy helper scripts (`scripts/internal/__init__.py`, 10 files in `scripts/internal/publication/`, `scripts/mcc3_10s_scientific_checkpoint.py`) were restored from `0b5a5556`, leaving `128` net archived files.
2. **Preprint Scientific Calibrations (`c1355640`, `8f3c0764`):**
   - **Algorithmic attribution (Sections 3.1 & 3.2, S2):** Credited classical finite-volume telescopic flux integration, Hines (1984) elimination, and classical RK4 as established algorithms; distinguished JaxFNE's JAX-native, AD-safe implementation and verification.
   - **Discrete vs. continuous accuracy (Section 3.1, S2):** Distinguished machine-precision solution of the discrete finite-volume linear system from $O(\Delta z^2)$ continuous-PDE discretization accuracy.
   - **Targeted-phenomenon scope & 28-finding reconciliation (Sections 4, 7, S1):** Clarified each `R01`–`R13` `100/100 CONFIRMED_STABLE` score qualifies a declared target phenomenon/figure (not whole-paper reproduction), and explicitly reconciled `13/13` with the `28` allowlisted legacy structural findings in `artifacts/etudes/papers/` (`6` `R1`, `6` `R6`, `11` `S1`, `5` `S2`).
   - **AD & fallback boundaries (Section 5.1):** Stated explicit AD scope (`experimental_poisson_1d` for $\sigma>0$, `simulate_hh` + Hines w.r.t. `I_ext`/`I_ext_nA`, `simulate_adex2comp`, soft-rate `Model.tune()` `optax_adam`) alongside non-differentiable / CPU-only boundaries (`emitters_rate.py` CPU NumPy, dense `lstsq` fallback for non-positive $\sigma$, `optim/core.py` eager fallback, `AGSDR`/`GSDR`, CPU-qualified `gsdr2026` `vmap`).
   - **Agent accessibility framing (Section 6.1):** Framed skills, manifests, and guards as a design contribution; explicitly noted comparative superiority over unaided modeling workflows is untested and deferred to future controlled studies.

---

## 3. Owner Decisions Required

| ID | Decision | Options | Preserved Default Until Owner Speaks |
|---|---|---|---|
| **D1** | Authorize `v0.5.14` release (`pyproject.toml` version bump, `main` push, `v0.5.14` tag, PyPI & `gh-pages` publication) | Approve `058a15b8` (plus this closure docs commit) for `v0.5.14` / Defer | **HELD** (`pyproject.toml` stays `0.5.13`; `main`, tags, PyPI, `gh-pages` untouched) |
| **D2** | Authorize arXiv preprint submission for `paper/source_to_field/{main,supplement}.pdf` | Approve submission / Request revisions / Defer | **HELD** (PDFs built & backed up to `/mnt/f/warehouse/jaxfne/source_to_field_preprint/`) |
| **D3** | Confirm carrying forward `O-FIG05` (Darwin `fig05` re-freeze) & `G-0` manuscript freeze | Carry forward as open items / Schedule Mac access | **CARRIED FORWARD** (`O-FIG05` informational on Linux; `G-0` untouched) |

---

## 4. Preserved Holds

`main` push, `v0.5.14` tag, `pyproject.toml` bump, PyPI publish, `gh-pages` publish, arXiv upload, frozen `G-0` manuscript (`303/303` pinned records), Paper #4, Phase C / Ca²⁺ / bAP expansion, and held `jomission` Tier 2 simulations remain untouched and preserved.
