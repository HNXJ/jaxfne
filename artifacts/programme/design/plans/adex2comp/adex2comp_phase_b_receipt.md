# `AdEx2Comp` Phase B Qualification & Closure Receipt

- **Status:** `canonical_dev_integrated`
- **Canonical Fast-Forward SHA:** `3153d973b49503f512409839d6431c306ce12f90` on `dev` (from `f2c535506ab75f845984e6860ba7460be7e79452`; Phase A `db690e40ed9d711db8f0458b5a89bb02d0b42cba`; Phase B initial `ddeca0a9ecc6cb43f9caa02c694d196cf9504ae8`)
- **Canonical runtime coordination:** Supersedes `/mnt/d/repos/_work/_temp_jaxfne_adex2comp` (`_temp_cl1_adex2comp@c572d5b757e073af628f590f73fae6a4616697fc`). One canonical runtime serves `jomission` (`CL1-T2`) and `OCMA-1` with zero duplicate implementations.

## 1. OCMA Stiff-Coupling Cancellation Audit & Canonical Repair (L4 Verified Downstream Contribution)

OCMA's cross-project numerical audit of `db690e40` identified `float32` subtractive cancellation in `I_ax_solved = g_c * (Vd_solved - Vs_solved)` at stiff $g_c$. JaxFNE integrated the cancellation-free algebraic identities into `adex2comp_step` (`jaxfne/emitters_adex2comp.py`) and verified against `float64` at $g_c = 10^6\,\mathrm{nS}$ ($C_s=C_d=200\,\mathrm{pF}, g_{L,s}=g_{L,d}=10\,\mathrm{nS}, g=[5.0, 2.0]\,\mathrm{nS}, E_{\mathrm{rev}}=[0.0, -70.0]\,\mathrm{mV}, \Delta t=0.1\,\mathrm{ms}$; error cuts: `4,727×` active, `16,104×` refractory, `411×` spike):

| Regime ($g_c = 10^6\,\mathrm{nS}$) | Naive `f32` Abs Err (pA) | Naive `f32` Rel Err | Cancellation-Free `f32` Abs Err (pA) | Cancellation-Free `f32` Rel Err |
|---|---:|---:|---:|---:|
| Active subthreshold | `0.3018` | `2.586e-4` | `6.384e-5` | `5.471e-8` |
| Refractory | `4.0066` | `2.880e-4` | `2.488e-4` | `1.788e-8` |
| Spike | `0.3240` | `2.140e-5` | `7.890e-4` | `5.211e-8` |

## 2. Integrator-Consistent KCL Conservation (CPU/GPU × `float32`/`float64`)

Evaluating `I_exp` at the integrator's pre-step `V_s` (not post-step `V_s1`):

| Cell | Device | `|Im_s + Im_d|` (pA) | Capacitive ULP Bound (pA) | `|Im_s - diag.Im_s|` (pA) |
|---|---|---:|---:|---:|
| CPU `float32` | `cpu:0` | `0.001381` | `0.007629` | `0.0` |
| CPU `float64` | `cpu:0` | `1.859e-11` | `1.421e-11` (2× = `2.842e-11`) | `0.0` |
| GPU `float32` | `cuda:0` | `0.003990` | `0.007629` | `0.0` |
| GPU `float64` | `cuda:0` | `1.859e-11` | `1.421e-11` (2× = `2.842e-11`) | `0.0` |

## 3. Isolated-Process Memory (`VmHWM`) & Steady-State Performance ($N=4,000, E=80,000, T=1.0\,\mathrm{s}$)

Each `VmHWM` row was measured in a fresh isolated subprocess (`/proc/self/status` `VmHWM` and GPU `memory_stats()`), eliminating inherited parent RSS:

| Workload | CPU `VmHWM` (MiB) | GPU `VmHWM` (MiB) | GPU Peak VRAM (MiB) | Steady CPU (s) | Steady GPU (s) |
|---|---:|---:|---:|---:|---:|
| `adex_spikes` | `758.49` | `971.10` | `86.21` | `9.5439` | `3.0828` |
| `adex2comp_spikes` | `765.29` | `970.93` | `70.79` | `13.7962` (`1.446x`) | `3.5081` (`1.138x`) |
| `adex2comp_streaming` (`group_masks`) | `779.72` | `1085.10` | `77.99` | `23.7074` | `4.1383` |
| `adex_record_v` | `911.12` | `981.23` | `326.57` | `24.6447` | `3.4679` |
| `adex2comp_record_v` | `1684.17` | `1035.74` | `1221.52` | `29.6737` (`1.204x`) | `3.8093` (`1.098x`) |

## 4. Jomission `CL1-T2` (`_temp_cl1_adex2comp@c572d5b7`) Consumer Parity

On identical `CL1-T2` inputs ($N=400$, $8,000$ edges, $T=1.0\,\mathrm{s}$, $\Delta t=0.1\,\mathrm{ms}$, $\alpha_{\mathrm{soma}}=0.5$, $g_c=20.0\,\mathrm{nS}$, `receptor_comp=(0,1)`, `ext_comp=0`, `group_masks`, `edge_delivery="event"`):
- `total_spikes = 18,465`, **`spike_mismatches = 0`** (`float32` and `float64`).
- `v_s_mean_mV`, `v_d_mean_mV`, `v_s_std_mV`, `v_d_std_mV`, `g_mean_nS`, `gv_mean`, `i_syn_sum_pA`: **`0.0`** max abs diff (`float32` and `float64`).
- `i_ax_raw_sum_pA` / `i_ax_active_sum_pA`: `9.46e-11` / `9.82e-11 pA` (`float64`), `0.0362 pA` across 400-cell sum (`float32`).

## 5. Physical Source Contract

| Readout | Intended interpretation |
|---|---|
| `i_ax_solved` | Numerically consistent axial coupling current (cancellation-free KCL-conserving) |
| `i_ax_active` | Clamp-excluded axial current (`0` on spike and refractory steps) |
| `I_reset_pA` | Numerical somatic reset contribution $C_s (V_{\mathrm{reset}} - V_s^{\mathrm{cand}}) / \Delta t$ |
| `Signals.sources` | Explicitly selected source representation via `Simulation.axial_source_mode` (`None` by default); extracellular field mapping remains conditional on declared source geometry and current-accounting assumptions |

## 6. Verification & Preserved Holds

- `tests/test_adex2comp_route.py`: `10 passed` on CPU and `10 passed` on GPU (`f32`, `x64`, OCMA).
- `tests/test_consumption_gate_055.py` + 4 hash-pin suites: `275 passed` (duplicate `AreaConnection.target_compartment` removed).
- `tests/test_artifacts_tree_degree.py`: `3 passed` (`artifacts/programme/design/plans` reduced to 7 folders, 7 files `<= 7`; frozen G-0 publication exemptions documented); `check_record_integrity.py --check`: `303/303 pinned, violations=0`.
- Final-SHA `scripts/run_test_gate.py broad` at `3153d973b49503f512409839d6431c306ce12f90`: **`9,003 passed, 53 skipped, 0 failed`**, `11/11` replication lanes `PASS`.
- Remaining qualifications: consumer parity at $N=400, T=1\,\mathrm{s}$ (not exhaustive full-network equivalence); near-zero axial current explicit coverage not established; tree-degree exemptions accepted narrowly for two frozen publication directories only; extracellular source KCL consistency does not establish biological source adequacy; release readiness separate from `dev` integration.
- Preserved holds: 0 edits to `emitters_adex.py`, `__init__.py`, `public_surface.py`, `PREREG_P3.md`, `record_hashes.json`; `G-0`, `v0.5.14`, Paper #4, `main`, publication, Tier 2 scientific execution hold, and no Ca²⁺/bAP expansion.
