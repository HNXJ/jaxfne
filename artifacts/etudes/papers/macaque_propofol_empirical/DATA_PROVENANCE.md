# Data Provenance, Public Availability & Collaborator Data-Request List

## 1. Public Repositories & Archives (Verified 2026-12-13)
- **Eisen et al. (2024) Analysis & Figure Code:** `https://github.com/adamjeisen/ChaoticConsciousness` (22 files, Zenodo `10.5281/zenodo.11167883`).
- **DeLASE Stability Estimation Package:** `https://github.com/adamjeisen/DeLASE` (20 files, Zenodo `10.5281/zenodo.11168145`).
- **Xiong et al. (2024) Processed Data:** Figshare `https://doi.org/10.6084/m9.figshare.26980630.v1` — contains `TFR_all.mat` (`590,850,519` bytes). No raw LFP/spike NWB archive or analysis code is deposited.
- **Eisen et al. (2024) Raw Electrophysiology:** Explicitly **"available from the lead contact upon request"** (`ekmiller@mit.edu`). No DANDI/OSF archive.

## 2. Explicit Gap List & Data Request for André Bastos & Jason Sherfey
1. **Raw continuous & trial-level electrophysiology (LFP, MUA, sorted units)** across all 21 Eisen/Bastos sessions (256-ch Utah arrays) and 8 Xiong sessions (16-ch laminar U-probes + 64-ch Utah arrays) in NWB/DANDI format.
2. **Measured plasma/effect-site propofol assays** (or NHP-specific PK parameters), since NHP 1 and NHP 2 required 2–4× different mg/kg/min doses (`0.58/0.32` vs `0.285/0.075`) and neither paper measured blood propofol.
3. **Per-session LOC/ROC timestamps, infusion pump logs, and physiological vitals** (HR, SpO₂, etCO₂, BP, pupil/eyelid traces).
4. **Canonical-band baseline PSD tables, LFP–LFP coherence, and spectral Granger causality** stratified by area and cortical layer (`L2/3, L4, L5/6`).
5. **Thalamic recordings (if any exist in unpublished sessions)** to directly constrain thalamocortical coupling.
6. **Putative E vs I cell-type waveforms/classifications** for single units.
7. **Exact numeric summary arrays** underlying figure-only plots (per-area DeLASE $\mathrm{Re}(\lambda)$ in $\mathrm{s}^{-1}$, band probability masses, tone-puff decay constants) if raw data transfer is delayed.
