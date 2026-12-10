# JaxFNE `v0.5.14` Pre-Authorization Owner Decision Packet

- **Date:** 2026-12-10
- **Branch:** `dev`
- **Qualified Candidate SHA:** `36bfe5715f57b69d838fd2d45700c8a246b90145` (code/tests/paper closure; `jaxfne/` package tree is byte-identical to `broad`/`examples`/`wheel-smoke`-qualified `b0d3875ab0bcb770d09c7cada06ce4e60fb0180d`, `tree 04a72c9e471ebd75d46e6d9af16f1af025fefb17`, `git diff b0d3875a..36bfe571 -- jaxfne/` empty)
- **Current Package Version (`pyproject.toml`):** `0.5.13` (unbumped per release hold)
- **Target Release:** `v0.5.14`
- **Preprint:** *"From Sources to Fields: A Unified Toolbox for Computational Neural Biophysics"* (`paper/source_to_field/{main,supplement}.pdf`, arXiv-first, venue-neutral)

---

## 1. Canonical Qualification Results at `b0d3875ab0bcb770d09c7cada06ce4e60fb0180d`

All gates ran in an isolated shared clone (`/home/hamm/.cache/claude-tmp/_clone_v0514`) checked out at `b0d3875a`.

| Gate / Check | Environment | Result | Details |
|---|---|---|---|
| `scripts/run_test_gate.py broad --no-stamp` | CPU (`JAX_PLATFORMS=cpu`, Python 3.14.4) | **PASS** (`rc=0`, 24m22s) | Main pytest: `9,077 passed, 55 skipped, 0 failed, 0 errors` (759.58s) |
| Etudes 11 paper lanes (inside `broad`) | CPU (`JAX_PLATFORMS=cpu`) | **PASS** (`11/11`) | `brunel2000` (25), `caminos` (300), `gsdr2026` (15), `jansenrit1995` (19), `lee2025` (7), `mazzoni2015` (10), `mejias2016` (15), `pcl` (89, 14 skipped), `potjans2014` (36), `qlearning` (9), `vogels2011` (35) — subtotal `560 passed, 14 skipped, 0 failed` |
| `scripts/run_test_gate.py examples` | CPU (`JAX_PLATFORMS=cpu`) | **PASS** (`rc=0`, 1m6s) | All example scripts passed |
| Clean-clone LaTeX rebuild (`paper/source_to_field/main.tex`) | `pdflatex` + `bibtex` (x3) | **PASS** | At `b0d3875a`: `main.pdf` `949,989` B; updated at `36bfe571`: `main.pdf` `950,551` B (`18` pp), `supplement.pdf` `953,591` B (`18` pp), `0` errors / undefined / venue hits |
| Wheel build (`python -m build`) | Isolated build (`hatchling==1.33.0`) | **PASS** | `jaxfne-0.5.13-py3-none-any.whl`: `1,175,530` B (`sha256=36ebbffb907e650fded5170a9886ac6b5117af53bf4fc5d4d64f71ca1c612485`); `jaxfne-0.5.13.tar.gz`: `34,640,979` B (`sha256=99d4fd021f9d2430806ace18001472c249d11fd71a42282cdeecff4c7329eb3b`) |
| `scripts/run_test_gate.py wheel-smoke` + export check | Fresh venv (`_venv_v0514`, CPU) | **PASS** | `wheel smoke OK: 0.5.13`; `PUBLIC_EXPORTS=209` verified from `site-packages/jaxfne/__init__.py` |
| Live CUDA GPU pytest (`test_gpu_qualification_g1_g3.py`, `test_emitters_hh.py`, `test_solvers.py`, `test_flagship_closed_loop.py`) | NVIDIA RTX A4000 (`jax 0.10.2` CUDA 12) | **PASS** (`rc=0`, 191.71s at `36bfe571`) | `52 passed, 0 failed` (including non-vacuous `F1a` with `column_height_mm=1000.0` + `max\|csd\|>1.0`) |
| `scripts/replications/run_foundational_suite.py --all --no-traces` | NVIDIA RTX A4000 CUDA GPU (11 JAX) + CPU NumPy (R07, R09) | **PASS** (`rc=0`) | `13/13` `100/100 CONFIRMED_STABLE` (`R01` 4.39s, `R02` 8.61s, `R03` 1.88s, `R04` 3.89s, `R05` 3.38s, `R06` 19.20s, `R07` 2.13s, `R08` 12.84s, `R09` 8.97s, `R10` 2.18s, `R11` 6.05s, `R12` 12.94s, `R13` 3.01s) |
| `scripts/check_record_integrity.py --check` | Static repo audit | **PASS** | `records=303 pinned=303 violations=0 moves=0` |
| `scripts/check_tree_size.py --check` | Static repo audit | **PASS** | `files=2848 total=64095836 budget=96400000 over_cap=5 violations=0` (`36bfe571`; `64,075,890` B at `b0d3875a`) |
| `scripts/check_replications.py --check` | Static repo audit | **PASS** | `findings=28 known=28 unlisted=0 stale=0` |
| `scripts/generate_errors_index.py --check` | Static repo audit | **PASS** | `2807 raise sites in 124 modules` |
| `ruff check jaxfne/` + `ruff check scripts/ tests/ examples/ --select E711,E712,E721,E722,F601,F632,F811,F821,F823,F402,F401,F841,E741,E402` | Static lint gate | **PASS** | `All checks passed!` |

---

## 2. Tier 1 + Strengthened Tier 2 Preprint & Core Improvements (`b0d3875a`)

1. **Backward-Compatible Poisson Manifest Diagnostics (`jaxfne/fields/solvers.py`, `tests/test_solvers.py`):**
   - Added `relative_residual_norm` ($\|A\phi - b\|_2/\|b\|_2$, defined as `0.0` for zero-source inputs) and `compatibility_residual` ($|\sum_i s_i|\,\Delta z$ in $[s]\cdot[\Delta z]$) to `experimental_poisson_1d`'s signed manifest while preserving `RESIDUAL_NORM_TOL = 1e-3` and `_RECEIPT_REQUIRED`.
2. **Flagship Closed-Loop Composition, Identifiability & Inverse Recovery (`scripts/replications/flagship_closed_loop.py`, `tests/test_flagship_closed_loop.py`, `flagship_closed_loop.json`):**
   - Couples $N=16$ two-compartment AdEx neurons (`simulate_adex2comp_hdp_registered`, `float64`) with endogenous ephaptic return ($\alpha^*=0.032\,\mathrm{ms}^{-1} < g_L/C_m=0.05\,\mathrm{ms}^{-1}$), KCL-conserved 21-bin dipolar sources ($\max_t|\sum_i s_i|=3.188\times 10^{-17}$), layered 1D Poisson PDE, and sparse noisy electrode contacts (`8` train, `4` held-out; no latent states and no LFP-derived CSD double-counting).
   - Coupled temporal AD-vs-FD parity across all 5 parameters: `max rel err = 1.295e-8`.
   - Noise-whitened Fisher analysis ($\mathcal{I}=J_w^\top J_w$): single-condition `cond_single = 198,042.00` (`ff null align = 1.0000` with $(s,\sigma)\mapsto(cs,c\sigma)$) resolved by calibrated perturbation (`cond_multi = 11.96`, `sv_min gain = 25,278.44x`).
   - Inverse recovery from noisy LFP alone: Protocol 1 ridge bias `[22.15, 22.22, 0.60, 0.02, 0.65]%` (`train_base_nrmse = 0.0015`, `heldout_nrmse = 0.1813`) vs. Protocol 2 identification `[0.04, 0.04, 0.07, 0.04, 0.19]%` (`heldout_nrmse = 0.0004`) vs. ephaptic-ablated $\alpha=0$ (`heldout_nrmse = 0.1158`) vs. matched isopotential reduction ($g_c=10^4\,\mathrm{nS}$, $\max|V_s-V_d|=0.0079\,\mathrm{mV}$) vs. compartmental decoupling ($g_c=0$, $I_{\mathrm{ax}}\equiv 0$).
3. **Manuscript Refocus, Capability Matrix & 6 Technical Fixes (`main.tex`, `supplement.tex`, Fig. 1, Fig. 12, Fig. S20):**
   - Refocused Abstract/Intro on physical/numerical architecture and closed-loop inverse identifiability; added Version-Pinned Capability Matrix (Table 2: NEURON v8.2, Brian 2 v2.7, NEST v3.8, LFPy v2.3, Jaxley v0.6, JaxFNE); relocated repo-engineering metrics/panels to Supplement Section S4 and 4-panel Fig. S20.
   - Resolved all 6 technical catches (Hines associative scatter-add `.at[:, ps_d].add(...)`, $\psi(x)$ numerical continuity jump bounds, Rall Fig. 4C `"Quantitative agreement"`, explicit `11` GPU / `2` CPU attribution in Section 4 & Fig. 1D, Poisson scale/units/zero-source definition, and ephaptic subthreshold linear-leak + row-normalized kernel assumptions) and verified rendered pages visually (`0` overlap/clip findings).
4. **Archive Recoverability (`/mnt/f/warehouse/jaxfne/archive_pre_v0514_2026-12-10/`):**
   - `140/140` `SHA256SUMS.txt` disk + `0b5a5556` git verified (`0` `/mnt/f/` refs in `jaxfne/`, `scripts/replications/`, `paper/source_to_field/`; `12` test-referenced scripts restored in `8f3c0764` -> `128` net archived files).

---

## 3. Owner Decisions Required

| ID | Decision | Options | Preserved Default Until Owner Speaks |
|---|---|---|---|
| **D1** | Authorize `v0.5.14` release (`pyproject.toml` version bump, `main` push, `v0.5.14` tag, PyPI & `gh-pages` publication) | Approve `36bfe571` (plus this closure docs commit) for `v0.5.14` / Defer | **HELD** (`pyproject.toml` stays `0.5.13`; `main`, tags, PyPI, `gh-pages` untouched) |
| **D2** | Authorize arXiv preprint submission for `paper/source_to_field/{main,supplement}.pdf` | Approve submission / Request revisions / Defer | **HELD** (PDFs built & backed up to `/mnt/f/warehouse/jaxfne/source_to_field_preprint/`) |
| **D3** | Confirm carrying forward `O-FIG05` (Darwin `fig05` re-freeze) & `G-0` manuscript freeze | Carry forward as open items / Schedule Mac access | **CARRIED FORWARD** (`O-FIG05` informational on Linux; `G-0` untouched) |

---

## 4. Preserved Holds

`main` push, `v0.5.14` tag, `pyproject.toml` bump, PyPI publish, `gh-pages` publish, arXiv upload, frozen `G-0` manuscript (`303/303` pinned records), Paper #4, Phase C / Ca²⁺ / bAP expansion, and held `jomission` Tier 2 simulations remain untouched and preserved.
