# JaxFNE v0.5.17 Batch 2 — Unsigned P3 v2 Owner Review Packet

**Status:** `UNSIGNED` (awaits owner signature; no `P3` score promoted).  
**Branch:** `dev` (integrated from `_temp_v0517_batch2` after `01a3f9e0` / `a1f50628`).  
**Fresh held-out evaluation seeds (post-signature):** `20, 21, 22, 23, 24` (`n = 5`, disjoint from pilot seed `0` and P6 seeds `100, 101`).

---

## 1. Disposition of Batch-1 Non-Blocking Reviewer Findings (M1–M6)

| ID | Finding | Disposition | Location |
|---|---|---|---|
| **M1** | `rate_transfer()` docstring & `emitters.md` omitted `"relu"` (`phi(0)=0`) vs unit-baseline (`phi(0)=1`) | **Fixed** | `jaxfne/emitters_rate.py`, `docs/reference/api/model/emitters.md` |
| **M2** | Local `/home/hamm` warning paths leaked into exported `dashboard/notebooks/*.html` | **Fixed + Guarded** | `tests/test_export_dashboard_notebook.py` (`test_exported_dashboard_notebooks_contain_no_local_home_paths`) |
| **M3** | `mejias2016` reported extreme `suppression_ratio` without absolute residual reductions | **Fixed** | `artifacts/etudes/papers/mejias2016/p6/{run_p6_public_api.py, RESULT_P6.md, LEDGER.md}` |
| **M4** | `lee2025` `RESULT_P6.md` & `dashboard/models/lee2025.md` omitted `[135, 215]` alongside `173/512` | **Fixed** | `artifacts/etudes/papers/lee2025/p6/RESULT_P6.md`, `dashboard/models/lee2025.md` |
| **M5** | `score_p6.json` `git_sha` must stamp the actual committed code revision | **Fixed** | Committed code (`01a3f9e0`, `a1f50628`) prior to running all three `p6/run_p6_public_api.py` scripts |
| **M6** | Base-env test hygiene in `test_agent_api_catalog.py` & `test_verify_wheel_consumer_workflows.py` | **Fixed + Qualified** | `tests/test_agent_api_catalog.py`, `tests/test_verify_wheel_consumer_workflows.py`, dual-profile `base`/`viz` wheel checks |

---

## 2. Batch-2 Scientific & Consumer-Defect Outcomes (P6 / API Qualification Only)

1. **Base-installation capability discovery (`[viz]` optional preserved):** `capability_catalog()` and `test_agent_api_catalog.py` pass without `matplotlib`, with `unavailable_optional_exports` reporting explicit diagnostics for visualization exports.
2. **Mejias et al. (2016):**
   - Recovered exact local and two-area `V1<->V4` parameters (`dt=0.2 ms`, `tau=[6, 15, 30, 75] ms`, `J=[[1.5, -3.25], [3.5, -2.5]]`, `J2e=1.0`, `J5i=0.75`, `Gw=1.0`, `s=0.05`, `Iext=8.0`, `eta=0.2`) from `OpenSourceBrain/MejiasEtAl2016` (`Matlab/fig{2,3,5}/parameters.m`, `trial.m`, `trialstat.m`), verified against realized `rate_edge_arrays(model)["weight"]` (`w_scale = 2*sqrt(2)` + `allow_self=True`).
   - Reported absolute residuals (`std_gamma_residue_norm = 0.13388`, `orth_gamma_residue_norm = 2.07e-16`, `abs_residue_reduction = 0.13388`, `machine_eps_f64 = 2.22e-16`) alongside `std_peak_psd = 5.14e-6` vs `orth_peak_psd = 5.31e-6` (`abs_psd_reduction = -1.68e-7`, since $C_\perp$ retains alpha projection).
   - **Preserved gap:** 30-area `core-nets.org` SLN/FLN anatomy remains login-walled (`MEJ-P3-PRESERVED = False`).
3. **Mazzoni et al. (2015):**
   - Dryad API v2 metadata (`versions/661/files`) confirms `electrode_LFP15.out` (`8,242,400` B) and `lfp_15.1.out` (`18,686,712` B) at `20 kHz`, while automated download endpoints return `HTTP 401/403`. `evaluate_dryad_j5r51_reference()` is wired and ready if files are placed locally.
   - Added Mazzoni Table 4 multicompartment layout `M-GT1` (`Rm=30000 ohm*cm^2`, `Ra=150 ohm*cm`, `Cm=1.0 uF/cm^2`, homogeneous AMPA `min..max`, perisomatic GABA `300..max`): `H2` `97.82%`, `M3_K3` $R^2 = 0.9786$.
   - Added `evaluate_complex_cross_spectral_agreement()` and `dt=0.2 ms` vs `0.05 ms` diagnostic on `S-GT1b` `M3_K3`: at `t_s=0.8`, `dt=0.2 ms` achieves $R^2 = 0.6922$, `coherence_gamma = 0.9304`, `abs_phase_err_gamma_deg = 22.90 deg`, `complex_corr_gamma = 0.9557`, whereas `dt=0.05 ms` degrades to $R^2 = 0.3485$, `coherence_gamma = 0.5895`, `abs_phase_err_gamma_deg = 38.95 deg` (preserved discretization sensitivity + `6 ms` RWS lag mismatch; `MAZ-P3-PRESERVED = False`).
4. **Lee, Pennartz & Mejias (2025) & ReLU Qualification:**
   - Added `rate_hebbian_weight_update()` and `check_relu_fixed_point_and_stability()` to `jaxfne/emitters_rate.py` (`PUBLIC_EXPORTS=209` unchanged).
   - Qualified Layer-1 KKT active-set consistency (`max_abs_err = 9.54e-8`) + Layer-2 continuous/discrete/delayed spectral stability across `(BU, TD)` contrasts, plus an unstable negative control (`W=[[1.5]]`, `u=[-0.5]`, `r=[1.0]`) that passes KKT (`0.0`) and is caught as dynamically unstable (`cont_max_real=+0.025 > 0`, `disc_rho=1.0125 > 1`).
   - Added `run_cocopc_exact_stage0_search` (`E->E=+1`, `input=1.0, offset=0.5`: `78` universal vs `135` in `characterize_feasible_contrast_sets` and `173` published) and `run_stage1_hebbian_pc_experiment` (`80` epochs, MSE `0.1982 -> 0.0874`, `2.27x` vs `lr=0` null `0.1982`, plus `Control`, `PV_off`, `SST_off`, `VIP_off` ablations).
   - **Preserved gap:** Exact Fig. 7 stimulus magnitudes (`173` vs `[135, 215]`) and full MNIST Stage-1 scale remain open (`LEE-P3-PRESERVED = False`).

---

## 3. Unsigned Draft P3 v2 Protocols (Awaiting Owner Signature)

> **Policy:** No observed pilot or P6 value is retrospectively preregistered below. All scored P3 v2 runs must execute on fresh held-out seeds `20..24` **after** owner signature.

### 3.1 `mejias2016` (`P3 v2` Draft — Local & Two-Area `V1<->V4`)
- **Primary target:** Exact `OpenSourceBrain/MejiasEtAl2016` local and two-area `V1<->V4` rate circuit (`build_mejias_original_rate_spec`, `dt=0.2 ms`, `T_s=10.0 s`, seeds `20..24`, float64 check).
- **Criteria:**
  1. `MEJ-P3-V2-RHYTHM`: `L23` gamma peak power (`30–70 Hz`) exceeds `L56` gamma peak power, and `L56` alpha/low-beta peak power (`6–18 Hz`) exceeds `L23` alpha peak power across seeds `20..24`.
  2. `MEJ-P3-V2-DAI`: Mean `DAI(30–70 Hz) > 0` (`V1 -> V4` feedforward gamma) and mean `DAI(6–18 Hz) < 0` (`V4 -> V1` feedback alpha) across seeds `20..24`.
  3. `MEJ-P3-V2-30AREA`: Held `FAIL / BLOCKED` unless `core-nets.org` 30-area FLN/SLN matrices are authorized and supplied.

### 3.2 `mazzoni2015` (`P3 v2` Draft — Cable Modal Transfer & Complex Cross-Spectra)
- **Primary target:** `emitter="lif"` + `kernel_lfp` (`S-GT1a`, `S-GT1b`, `M-GT1` Table 4) on fresh held-out seeds `20..24` (`dt=0.2 ms`, `T_s=1.2 s`, fit seed `0`).
- **Criteria:**
  1. `MAZ-P3-V2-M3`: `M3_K3` (`7` params/depth) achieves `mean R^2 >= 0.90` on `S-GT1a` and `M-GT1` and `>= 0.70` on `S-GT1b`, with `complex_corr_gamma >= 0.85`.
  2. `MAZ-P3-V2-PHASE-DIAG`: Report `circ_phase_err_gamma_deg`, `abs_phase_err_gamma_deg`, and `dt=0.2` vs `0.05 ms` sensitivity honestly without tuning to suppress the `S-GT1b` phase residual.
  3. `MAZ-P3-V2-DRYAD`: Held `BLOCKED` until Dryad `dryad.j5r51` files (`electrode_LFP15.out`, `lfp_15.1.out`) are supplied locally by the owner.

### 3.3 `lee2025` (`P3 v2` Draft — Stage-0 ReLU Motifs & Stage-1 Hebbian PC)
- **Primary target:** Native `transfer="relu"` Stage-0 `(BU, TD)` motifs + Stage-1 2-layer `CoCoPC` Hebbian predictive coding on fresh held-out seeds `20..24`.
- **Criteria:**
  1. `LEE-P3-V2-STABILITY`: All evaluated Stage-0 `(BU, TD)` fixed points pass both Layer-1 KKT consistency (`<= 1e-4`) and Layer-2 continuous/discrete/delayed stability (`check_relu_fixed_point_and_stability`), while an unstable negative control is caught.
  2. `LEE-P3-V2-HEBBIAN`: Stage-1 Hebbian learning reduces reconstruction MSE relative to the `lr=0` null across seeds `20..24`, and reports all 4 interneuron silencing ablations (`Control`, `PV_off`, `SST_off`, `VIP_off`).
  3. `LEE-P3-V2-FULLSCALE`: Full-scale MNIST Stage-1 and exact `173/512` Fig. 7 stimulus magnitude recovery remain explicitly scoped/deferred unless authorized.

---

**Owner Sign-off:** `[ ] Approved for P3 v2 execution (seeds 20..24)` · Date: `__________` · Signature: `__________`
