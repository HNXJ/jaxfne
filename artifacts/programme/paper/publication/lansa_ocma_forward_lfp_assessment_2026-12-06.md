# Forward-LFP & Intermittent-Bursting Technical Evaluation: `jaxfne.fields.kernel_lfp` vs LANSA / OCMA (`2026-12-06`)

> **Disposition:** Hold `JaxFNE` `0.5.14` and Paper #4 (`Hagen et al., 2016`) with **zero `jaxfne` code changes now**. Intermittent synchronized bursting is a strong candidate dynamical mechanism, not yet established as the sole or primary bottleneck independent of the observation operator. Under $S_X(f) \xrightarrow{H(f)} H(f) S_X(f) H(f)^*$, a passive forward operator $H(f)$ cannot eliminate bursting in underlying neural trajectories $S_X(f)$, but can substantially alter how bursting contributes to the observed spectral motif. Therefore: **Node 0** quantifies $H(f)$ first, **`PVE-KIN-2`** tests causal dynamical dependence next, and any reusable `JaxFNE` extensions follow demonstrated scientific demand.

---

## 1. Primary OCMA / LANSA Evidence (`2026-12-06`)

Verified directly from `/mnt/d/repos/jynx/knowledge/collaborations/jomission_lansa_2026-12-06/` (`route_a_biophysical_range_results.json`, `lansa_linear_response_residual_results.json`, `INDEPENDENT_REVIEW_RECEIPT.md` — `ACCEPT`, `55/55` + `40/40` K2 SHA-256 verified):

1. **297-config anatomy-preserving Tier A Route A sweep:**
   - Swept `D_apical_p150` (`243`), `D_apical_L1_p750` (`27`), and `D_mixed_L5L6` (`27`) across diameter profiles (`thin`/`mid`/`thick`), axial resistivity `R_i`, membrane time constant `tau_m`, circular population sheet radius `R_pop in {250, 500, 1000} um`, and pial-truncated Gaussian soma-depth dispersion `sigma_z in {0, 75, 100} um`.
   - **`Stage2:Ref` motif correlation:** `r_ab` median **`+0.3280`** (`[-0.1726, +0.4652]`), `r_gm` median **`+0.1779`** (`[-0.3890, +0.3126]`), **`0/297` configs reach `r >= 0.6`** (`frac_s2_ref_r_ab_ge_06 = 0.0`, `frac_s2_ref_r_gm_ge_06 = 0.0`).
   - **Surviving relative invariants:** `Inv1` (`Stage2:Ref > A1 r_ab`: `97.0%`, `0.9697`), `Inv3` (`T8B:ref > rflat/rrev`: `100%`), `Inv2` (`T8B:ref < dflat/drev`: `51.2%`, `0.5118`). Classification: `OBSERVATION_MODEL_SENSITIVE`.
2. **40-run linear-response residual decomposition (`M0..M2`):**
   - All four linear models fail `Ref -> A1/A2` (`mean_r2_log_psd_E`: `M0 = -9.461`, `M1 = -12.620`, `M2_sqrt_rate_gain = -12.230`, `M2_emp_chi_gain = -12.589`, with `W1` unstable at `max_spectral_radius = 1.0229`).
   - Empirical diagnostics and algebraic forcing inversion $Q_{\mathrm{eff}}(f) = (I - G(f)) S_{\mathrm{obs}}(f) (I - G(f))^H$ under the static-gain `M0`/`M1` loop matrix $G(f)$ show the failure is driven by **intermittent synchronized bursting & coherent non-Poisson forcing**: `A1` (`fano_10ms_SE = 2726.27`, `kurt_10ms_SE = 249.12`) and `A2` (`fano_10ms_SE = 461.60`, `kurt_10ms_SE = 282.94`) vs `Ref` (`10.88`, `0.35`), with `M0`/`M1` inverted forcing excess `Q_eff_SE_excess_10_30` jumping `18.5x (Ref) -> 308.6x (W1) -> 552.5x (A2) -> 1970.1x (A1)` (`M2` gives `1753.8x`/`1804.7x` for `A1` and `631.4x`/`406.1x` for `A2`) and `(S_E, M_E)` forcing coherence rising `0.186 -> 0.617`.

---

## 2. Capability Audit: `jaxfne/fields/kernel_lfp.py` (`1–335`) vs Route A

| Capability | Existing `jaxfne/fields/kernel_lfp.py` | LANSA / OCMA Route A (`route_a_biophysical_range_analysis.py`) | Gap Assessment |
|---|---|---|---|
| Vertical multicompartment passive RC cable | `CableCell`, `profile_cell` (per-compartment `diam_um`, `area_factor`), exact matrix-exp `passive_membrane_currents` (`sum i_m = 0`) | 3-compartment passive RC cable admittance $Y(\omega)$ with asymmetric `g_ax` (`sum i_trans = 0`, `max_k1_err = 1.028e-15`) | **COVERED** (both solve Kirchhoff-conserving passive RC cables; time-domain expm vs freq-domain $Y(\omega)$). |
| Lateral population sheet averaging | `line_source_matrix` (disk-averaged `asinh` over `radii_um` at fixed compartment depth) | Closed-form 2D circular sheet `(sqrt(dz^2 + R_pop^2) - |dz|) / (2*pi*sigma_e*R_pop^2)` | **MINOR GAP** — `kernel_lfp.py` uses numerical quadrature over `radii_um`; lacks the closed-form 2D sheet helper. |
| Soma-depth dispersion `sigma_z` (pial-truncated) | Not built in (fixed compartment `z_um`) | 21-pt Gauss-Hermite `sigma_z` truncated at $z \le Z_{\mathrm{pia}} = 1050\text{ }\mu\text{m}$ | **GAP** — requires external averaging or a helper wrapper if `sigma_z > 0` is needed. |
| Input / spectral transfer | Time-domain spike-count streams + `exp(-t/tau_syn)` via `rfft`/`irfft` (`kernel_lfp`) | Pre-filtered conductance streams `g_nS` linearized via `I(f) = F[g(t)] * (E_rev - V_0)` -> `K S_II K^H` | **GAP** — `kernel_lfp` operates on spike counts, not `g_nS` cross-spectra directly. |
| Spatial coherence modulation | `coherence_patches`, `coherence_limited_lfp_power` (`R_c` patch interpolation) | 50/50 incoherent power blend for `D_mixed_L5L6`; no active `I_h` or 3D morphology | **COVERED** for spatial coherence; **SHARED LIMIT** (neither implements `LFPykernels` active `I_h` or 3D morphology). |

---

## 3. Precise Requirement, Exact Gap, and Minimum Sufficient Solution

1. **Precise scientific requirement (Node 0 -> `PVE-KIN-2`):**
   - **Spectral separation:** Under $S_X(f) \xrightarrow{H(f)} H(f) S_X(f) H(f)^*$, a passive forward operator $H(f)$ cannot eliminate bursting in underlying neural trajectories $S_X(f)$, but can substantially alter how bursting contributes to the observed spectral motif. Intermittent synchronized bursting (`fano_10ms_SE 2726/462`, `Q_eff` `1754x–1970x`) is a strong candidate dynamical mechanism rather than a proven exclusive bottleneck.
   - **Stage 1 (`Node 0` — observation operator):** Quantify the $H(f)$ contribution first (`sigma_z` soma-depth dispersion, conductance-stream cross-spectral transfer `g_nS -> K S_II K^H`, and whether quasi-active `I_h` or 3D morphology is required beyond passive 3-compartment cables).
   - **Stage 2 (`PVE-KIN-2` — causal dynamical dependence):** Test causal dynamical dependence of the bursting regime in `jomission` (`A1`/`A2` vs `Ref`) after `Node 0` characterizes $H(f)$.
2. **Current capability vs exact gap:** `jaxfne.fields.kernel_lfp` already covers Kirchhoff-conserving asymmetric `CableCell` currents, disk-averaged line-source projections, and `R_c` spatial-coherence power scaling. Its exact gaps relative to Route A are only (a) `g_nS` frequency-domain cross-spectral transfer `K S_II K^H` and (b) pial-truncated `sigma_z` sheet averaging — neither of which can remove bursting in $S_X(f)$, though $H(f)$ determines how $S_X(f)$ maps to the observed field spectrum.
3. **Minimum sufficient solution (demand-driven):**
   - **Now (`v0.5.13` maintenance):** **Zero `jaxfne` code changes.** Hold `0.5.14` and Paper #4 (`Hagen et al.`), awaiting `Node 0` evidence first and `PVE-KIN-2` second.
   - **If requested by LANSA after `Node 0` / `PVE-KIN-2`:** Add a ~60–90 LOC additive helper in `jaxfne/fields/kernel_lfp.py` (`sheet_lead_field` with pial-truncated `sigma_z` + frequency-domain `K(z, f, c)` transfer), keeping `LFPykernels`/Paper #4 deferred unless active `I_h` or 3D morphology is demonstrably required.
