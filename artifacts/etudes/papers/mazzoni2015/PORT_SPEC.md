# Mazzoni et al. (2015) — P2 Port Specification

Library-path implementation: `NeuronalTensor + RuntimeConfiguration(emitter="lif") -> construct -> Model -> simulate -> Signals` (`mazzoni2015_api.py`).

## Core Mapping

| Paper Component | jaxfne Public API | Status / Gap |
|---|---|---|
| E/I LIF neurons ($V_{\mathrm{thr}}=18$, $V_{\mathrm{reset}}=11$ mV, $\tau_m=20/10$ ms, $\tau_{\mathrm{ref}}=2/1$ ms) | `nt.NeuronType.make(..., emitter="lif", emitter_params=...)` | Realized on `emitter="lif"` |
| Sparse random connectivity ($p=0.2$, $1\text{ ms}$ delay, AMPA / GABA\_A) | `nt.AreaConnection(..., mechanism="AMPA"/"GABA_A", delay_ms=1.0, probability=0.2)` | Realized (`G1` below for synaptic rise time) |
| Thalamic Poisson drive | `J.Simulation(poisson_drive={"rate_hz": ..., "amplitude": ..., "seed": ...})` | Realized (pilot uses scaled Poisson drive) |
| AMPA / GABA synaptic current sums on E cells | `jaxfne.fields.exponential_synaptic_trace` | Realized (single-exponential decay $\tau_{\mathrm{AMPA}}=2\text{ ms}$, $\tau_{\mathrm{GABA}}=5\text{ ms}$) |
| RWS & candidate LFP proxies (Eqs. 2–4) | `compute_rws_proxies` in `mazzoni2015_api.py` | Realized on core traces |
| 3D multicompartment LFP ground truth | `jaxfne.fields.kernel_lfp` + `jaxfne.fields.hagen2016_cells.hagen2016_cell("L23E", ...)` | **Declared substitute ground truth S-GT1** (`G3`) |

## Declared Gaps

- **G1 (Bi-exponential synapse rise times):** The core `lif` route uses single-exponential synaptic filtering (`dT_ms`), whereas Mazzoni et al. (2015) use bi-exponential rise/decay kernels ($0.4/2\text{ ms}$ AMPA onto E, $0.25/5\text{ ms}$ GABA). The port uses single-exponential decay $\tau_{\mathrm{AMPA}}=2\text{ ms}$, $\tau_{\mathrm{GABA}}=5\text{ ms}$.
- **G2 (Cortical OU noise):** Mazzoni et al. add an Ornstein-Uhlenbeck cortical current ($\tau=16\text{ ms}$, $\sigma=0.25\text{ mV}$) alongside the thalamic Poisson input. `Simulation(poisson_drive=...)` provides white Poisson drive; exact OU drive is omitted in the Stage-0/B8 pilot.
- **G3 (Substitute Ground Truth S-GT1 — Hagen 2016 `L23E` kernel LFP vs 3D LFPy):** Until the Dryad deposit (`doi:10.5061/dryad.j5r51`) or an external LFPy oracle arm is evaluated, ground-truth multi-depth LFP is generated via `jaxfne.fields.kernel_lfp` using `hagen2016_cell("L23E", ...)` with AMPA placed on the apical/upper dendrites (`0..280 um`) and GABA restricted to the somatic/basal lower zone (`300..max um`) — uniform-area AMPA over the whole passive cable yields zero axial return current in `kernel_lfp`, so apical-vs-somatic separation is required to realize the dipole of Mazzoni Fig. 1B. Because S-GT1 is a reduced passive cable rather than Mazzoni's 5000-cell 3D LFPy network, quantitative $R^2$ and optimal $\alpha$ values are explicitly labeled as S-GT1 results.
- **G4 (Pilot network scale):** The B8 unscored pilot uses `N_E=400, N_I=100` ($N=500$, $10\times$ downscale from $N=5000$) at $dt=0.5\text{ ms}$ for $1.0\text{ s}$ (full scale `N=5000`, $dt=0.05\text{ ms}$, $10.1\text{ s}$ reserved for P3-signed P5 runs).
- **G5 (Dryad `dryad.j5r51` access & Table 4 `M-GT1` + complex cross-spectra, `v0.5.17` Batch 2):** Dryad API v2 metadata (`versions/661/files`) confirms `electrode_LFP15.out` (`8,242,400` B, `sha256:cbe761d5...`) and `lfp_15.1.out` (`18,686,712` B, `sha256:3b7ca8ef...`) at `20 kHz` (`12` columns), while automated download endpoints return `HTTP 401/403` without an interactive browser/token. `evaluate_dryad_j5r51_reference(dryad_dir)` is ready whenever the files are placed locally. Alongside `S-GT1a`/`S-GT1b`, `compute_mazzoni_table4_cable_lfp` implements Mazzoni Table 4 multicompartment layout `M-GT1` (`Rm=30000 ohm*cm^2`, `Ra=150 ohm*cm`, `Cm=1.0 uF/cm^2`, homogeneous AMPA across `min..max`, perisomatic GABA `300..max`), and `evaluate_complex_cross_spectral_agreement` evaluates depth-resolved coherence, gamma phase error, and complex gamma correlation.
