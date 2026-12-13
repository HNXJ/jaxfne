# JaxFNE `v0.5.15` Pre-Authorization Owner Decision Packet

- **Date:** 2026-12-13 (updated from 2026-12-11 `F-01`–`F-07` baseline)
- **Branch:** `dev` (integrated from `_temp_v0515_jason_packet`, superseding `_temp_f01_f07_revision`)
- **Baseline (`v0.5.14` / Referee Baseline):** `12ebf2dc008a282716b0d49d0f997dfdb8eabd0f` (preserved in `artifacts/release/v0_5_14_release_receipt.json` and `/mnt/f/warehouse/jaxfne/referee_verification_12ebf2dc/`)
- **Qualified Code/Docs/Manuscript SHA:** `659cef59ef23c296d53ca17b238f0e1cb0f69772` (full v0.5.15 G1+G2+Jason meeting packet + `REVISE` closure over `82e7644f`)
- **Package Version (`pyproject.toml`):** `0.5.15`
- **Target Release:** `v0.5.15` (patch release; **Stage B tag / `main` / PyPI remain HELD for owner authorization**)
- **Preprint:** *"JaxFNE: A Differentiable Toolbox for Multiscale Neural Modeling and Extracellular Field Simulation"* (`paper/source_to_field/{main,supplement}.pdf`, arXiv upload & 100/100 declaration remain HELD separately for owner decision; private-review PDFs prepared externally)

---

## 1. Qualification Summary

| Gate / Check | Environment | Result | Details |
|---|---|---|---|
| `scripts/run_test_gate.py broad --no-stamp` (`659cef59`) | CPU (`JAX_PLATFORMS=cpu`, Python 3.14.4) | **PASS** (`rc=0`) | Main pytest: `9,135 passed, 55 skipped, 0 failed` (`788.52s`) + `12/12` paper lanes (`570 passed, 14 skipped, 0 failed`) |
| Etudes 12 paper lanes (inside `broad` at `c5f7f891`) | CPU (`JAX_PLATFORMS=cpu`) | **PASS** (`12/12`) | `brunel2000` (25), `caminos` (300), `gsdr2026` (15), `jansenrit1995` (19), `lee2025` (7), `mazzoni2015` (10), `mejias2016` (15), `pcl` (89, 14 skipped), `potjans2014` (36), `qlearning` (9), `vogels2011` (35), `wacongne2012` (10) — subtotal `570 passed, 14 skipped, 0 failed` |
| Targeted GPU multiscale & Wacongne suite (`test_public_surface_contract_v0413.py`, `test_hstate_public_api_extensions.py`, `test_unseen_public_api_model.py`, `test_multiscale.py`, `test_propofol_flagship.py`, `test_export_dashboard_notebook.py`, `test_wacongne2012_api.py`) | NVIDIA RTX A4000 (`jax 0.10.2` CUDA 12) | **PASS** (`46 passed in 624.99s`, `0` failed) | `PUBLIC_EXPORTS == 209`, 80-cell propofol qualification, Wacongne `C_canon_B_ca35_inst` + lineages, dashboard HTMLs |
| `scripts/run_test_gate.py report` + dashboard + `mkdocs --strict` + wheel/twine/smoke (`c5f7f891`) | Isolated shared clone + fresh venv (CPU) | **PASS** (`rc=0`) | `record-integrity` `304/304 pinned, 0 violations`, dashboard data/figures/replications fresh, `mkdocs build --strict` PASS, `python -m build` + `twine check` PASSED, wheel smoke `examples/hstate_public_api_extensions.py` PASS |
| Researcher-facing summary & Jason meeting packet | `artifacts/release/jaxfne-0-5-15-full.md` + `/mnt/d/cowork/jason_meeting_packet/` | **PASS** | Standalone release summary, `propofol_multiscale_demo.{ipynb,html}`, `hstate_public_api_extensions.py`, `fig13_multiscale_propofol.pdf`, `propofol_multiscale_qualification.json`, `JaxFNE_{Main,Supplement}.pdf` |
| `scripts/run_test_gate.py examples` | CPU (`JAX_PLATFORMS=cpu`) | **PASS** (`rc=0`) | All release examples passed |
| `tests/test_flagship_closed_loop.py` | CPU (`JAX_PLATFORMS=cpu`) | **PASS** (`1 passed in 11.75s`) | Aligned with `THETA_INIT=[180.0, 0.45, ...]` |
| Live CUDA GPU pytest (`test_poisson_v0515_qualification.py`, `test_poisson_contract_f03.py`, `test_gpu_qualification_g1_g3.py`, `test_emitters_adex2comp.py`, `test_flagship_closed_loop.py`) | NVIDIA RTX A4000 (`jax 0.10.2` CUDA 12) | **PASS** (`61 passed in 317.20s`, `0 failed`) | Includes 7D Poisson contract + traced invalid-input `NaN` propagation |
| Wheel & sdist build + `validate_release_artifacts.py --version 0.5.15` | Isolated build (`hatchling==1.33.0`) | **PASS** | `jaxfne-0.5.15-py3-none-any.whl` (`sha256=9dbff59e...`), `jaxfne-0.5.15.tar.gz` (`sha256=ae0e855c...`) |
| `scripts/run_test_gate.py wheel-smoke` + `worked_examples.py --examples-only` | Fresh external venv (`site-packages`, CPU) | **PASS** | `wheel smoke OK: 0.5.15`; 6/6 worked examples passed (`ex1`..`ex6`) |
| Clean-checkout figure & LaTeX reproduction (`git archive HEAD` at `ebbc46ba`) | `JAXFNE_PREPRINT_DATA` unset, `pdflatex` + `bibtex` | **PASS** | `32/32` vector figures (`max 383.3 KB`, `0` overlap/clip findings); `main.pdf` (17 pp) + `supplement.pdf` (12 pp) `CLEAN_TEX_LOGS` |
| Independent Scientific Referee (`46e1b8ca`) | Non-writer audit + RTX A4000 (`125/125` Poisson tests, `6/6` worked examples, `12/12` main figs) | **`ACCEPT`** | Explicit closure of `F-01`–`F-07` verified |
| `scripts/run_test_gate.py report` + static gates | Repo-wide static checks | **PASS** (`rc=0`) | `ruff`, `check_record_integrity.py` (`violations=0`), `check_tree_size.py` (`violations=0`), `sync_release_metadata.py` (`0.5.15`), `test_docs_version_alignment.py` (`14 passed`) |

---

## 2. Explicit `F-01`–`F-07` Closure Matrix

| ID | Implementation Repair | Mathematical Correction | Manuscript / Figure Revision | Independent Verification | Residual Scope Boundary |
|---|---|---|---|---|---|
| **F-01** | `scripts/replications/flagship_closed_loop.py:53` sets `THETA_INIT = [180.0, 0.45, 2.7, 9.75, 0.016]` (`flagship_multiseed.json`); `build_main_figures.py:1111-1117` computes Fig 12C annotations dynamically; `tests/test_flagship_closed_loop.py:48-52` checks `> 3.0` and `> 10x` Protocol 2 error | Five-property identifiability taxonomy; algebraic dependence $\kappa_2(\mathcal{I}) = \kappa_2(J_w)^2$ in log-parameters | `main.tex:22,463-504,526`, `supplement.tex:80-87` reframe around matched-model local practical identifiability & $\mathbf{u}^* = \arg\max \sigma_{\min}(J_w)$ | `test_flagship_closed_loop.py` PASS (CPU & GPU); `fig12.pdf` clean | Matched-model local identifiability only; global uniqueness & biological misspecification unassessed |
| **F-02** | Existing `emitters_adex2comp.py:510-562` accounting verified exact | Two-stage $\mathbf{s} = \mathcal{D}_{\mathcal{G}}\mathcal{C}_{\mathcal{M}}$; volumetric $s_k = I_k/(A_k \Delta z_k)$ vs proxy; `Im_s`/`Im_d` balanced dipolar ($\mathbf{s}_{\mathrm{dipolar}}$, $\sum I_m=0$) | `main.tex:254-276,306-325` Table 2 (`tab:obs_operators`); `supplement.tex:75`; `build_main_figures.py:589-654` (`fig07.pdf` labels) | `fig07.pdf` rebuilt (`0` overlaps); `solvers.py:363-366` docstring aligned | Unscaled 1D binned Poisson remains `mV (proxy)` up to geometric factor |
| **F-03** | `jaxfne/fields/solvers.py:16-47,249-325` separates `numerical_backward_error` & `source_compatibility_error`, gates `convergence_status` on both, HMAC-signs fields; `jaxfne/validation.py:1141-1178` fails `source_conservation` closed when `source_compatible=False` | Dimensionless $\eta_{\mathrm{num}}$ (against $\Pi b$) & $\eta_{\mathrm{compat}} = \|(I-\Pi)s\|_2/\|s\|_2$ with zero-denom guards | `main.tex:22,339-344`, `supplement.tex:63` | `125/125` GPU Poisson/admissibility tests PASS (referee `46e1b8ca`) | Under `jax.jit`, `convergence_status="traced"`; callers inspect `residual = A\phi - b` (`-(I-\Pi)b`) |
| **F-03a** | `jaxfne/fields/solvers.py:99-107,195-233` enforces eager `ValueError` and traced `jnp.where(..., ..., jnp.nan)` fail-closed on nonpositive/nonfinite `dx`, `conductivity`, eager `sources` | Enforces $\sigma_{\mathrm{face}} > 0, \Delta z > 0$ uniformly across eager & traced paths without `x*NaN` AD leakage | `main.tex:339,344`, `supplement.tex:63` | `test_f03a_*` + `test_08_traced_invalid_inputs_and_downstream_optimization_propagation` PASS (CPU & GPU) | Raw `optax.adam` without `isfinite(loss)` guard sees `grad==0.0` on `NaN` loss (`Model.tune()` guards `isfinite`) |
| **F-03b** | `jaxfne/fields/solvers.py:121-133,214-247` removes dense `lstsq` / `float32` iterative-refinement fallback | Unified $O(N)$ telescopic-flux solve for uniform & layered positive $\sigma$ | `main.tex:339`, `supplement.tex:63` | `test_f03_balanced_large_f32_converges_via_backward_error` & `test_05` (`N=4..4096`) PASS | Discrete rounding ($\eta_{\mathrm{num}} < 10^{-4}$ f32 / $10^{-10}$ f64) distinct from $O(\Delta z^2)$ PDE error |
| **F-04** | `build_main_figures.py:152-169` drives Fig 2B directly from Listing 1 (`10 uA/cm^2` step) | Protocol alignment | `main.tex:119,125` aligns peaks (`+42.02`, `-75.11`, `-55.05 mV`) and links `15 uA/cm^2` blockade to Fig S1 | `worked_examples.py` `ex1` & `fig02.pdf` clean | None |
| **F-05** | `paper/source_to_field/data/` archives 23 inputs; `build_figures.py` / `build_main_figures.py` / `build_supp_figures.py` default to `JAXFNE_PREPRINT_DATA` and load dynamic JSONs | None | `paper/source_to_field/README.md`, `main.tex:566` | `git grep "/home/hamm/.cache" -- paper/` `0` hits; clean-checkout `32/32` figs PASS | None |
| **F-06** | `build_main_figures.py:111-137` replaces PDE->Neural arrow with pairwise-V self-loop + `feedforward (no PDE feedback)` | Distinguishes pairwise voltage ephaptic loop from PDE $\phi \to F$ feedback | `main.tex:40,261` | `fig01.pdf` (`39.1 KB`, `0` overlap/clip findings) | None |
| **F-07** | `worked_examples.py:197-246,545` adds `example_6_continuous_source_to_field()` (`AdEx2Comp` -> `I_ax_solved_pA` -> dipole `B` -> `experimental_poisson_1d` -> `jax.jacfwd`) | End-to-end differentiable composition with $\eta_{\mathrm{compat}}=0.0$ and ill-conditioned singular spectrum ($\sigma_{\max}/\sigma_{\min}\approx 2.3\times 10^7$) | `main.tex:216`, `supplement.tex:92` | `worked_examples.py` `ex6` PASS (`3.676e-17` backward err) | None |

---

## 3. Release & Publication Disposition

1. **Software release `v0.5.15` (Stage B — `O-V0515`, owner-held):** Qualified on `dev`. Ready for owner Stage B authorization (`tag v0.5.15`, `main` promotion, PyPI publication of `jaxfne-0.5.15` wheel/sdist).
2. **Preprint `paper/source_to_field/` (`O-ARXIV`, owner-held):** Isolated at the `v0.5.15` reproducible baseline. External private review is independent of software development; arXiv upload and final `100/100` acceptance remain owner-reserved.
