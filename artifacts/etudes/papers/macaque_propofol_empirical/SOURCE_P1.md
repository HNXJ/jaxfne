# Source Provenance: Macaque Propofol Empirical Targets (Xiong 2024 & Eisen 2024)

1. **Xiong et al. (2024):** Xiong Y, Donoghue JA, Lundqvist M, Mahnke M, Major AJ, Brown EN, Miller EK, Bastos AM (2024). *Propofol-mediated loss of consciousness disrupts predictive routing and local field phase modulation of neural activity*. PNAS 121(42): e2315160121. DOI: `10.1073/pnas.2315160121`, PMCID `PMC11494327`.
2. **Eisen et al. (2024):** Eisen AJ, Kozachkov L, Bastos AM, Donoghue JA, Mahnke MK, Brincat SL, Chandra S, Brown EN, Fiete IR, Miller EK (2024). *Propofol anesthesia destabilizes neural dynamics across cortex*. Neuron 112(16): 2799–2813.e9. PII `S0896-6273(24)00446-X`, DOI: `10.1016/j.neuron.2024.06.011`, PMCID `PMC11923585`.

## Verified Published Protocols & Quantitative Targets
- **Xiong 2024 (2 NHPs, 8 sessions, Tpt & FEF + PFC decoding, no thalamic recordings):**
  - Loading ~20 min + maintenance ~40 min; LOC (eyelid closure / nonresponsiveness) at 37–77 min; no burst suppression; auditory local/global oddball task; 64-ch Utah + 16-ch laminar U-probes (`N=128` Tpt, `N=99` FEF).
  - Baseline firing rate: `~6–8 Hz` (awake) $\to$ `~1 Hz` (LOC).
  - Baseline LFP: slow (~1 Hz) power increases; alpha/beta (8–30 Hz) & gamma (40–100 Hz) power decrease.
  - Oddball gamma peak center frequency (0–200 ms): `82 Hz` (awake) $\to$ `40 Hz` (LOC); Tpt late oddball MUA (158–383 ms) preserved/disinhibited in LOC, FEF differential oddball spiking eliminated.
  - Tpt laminar CSD (0–200 ms): awake middle-layer (L4) sink shifts to superficial-layer (L2/3) sink in LOC (`P < 0.05`).
  - Within-area spike–LFP modulation: alpha/beta Tpt `-65.6%` (`A: 0.0176 -> 0.0055`), FEF `-28.6%` (`0.0081 -> 0.0043`); gamma Tpt `-81.1%` (`0.0220 -> 0.0033`), FEF `-79.9%` (`0.0105 -> 0.0018`), all `P < 0.001`. Inter-area alpha/beta `-24.8%` / `-31.9%`, gamma `-58.3%` / `-61.3%`.
- **Eisen 2024 (2 NHPs, 21 sessions: 10 NHP 1 [8y, ~6.6 kg], 11 NHP 2 [14y, ~13.0 kg]; 4 cortical Utah arrays: vlPFC, FEF, PPC, STG, no laminar/thalamic):**
  - 60 min two-step IV infusion: NHP 1 `0.58` (0–30 min) / `0.32 mg/kg/min` (30–60 min); NHP 2 `0.285` / `0.075 mg/kg/min`; continuous recording into recovery (>60 min).
  - DeLASE top-10% characteristic roots (15 s windows, 1 ms lag): unconscious perturbation timescale **~2× slower** (less stable, higher $\mathrm{Re}(\lambda)$) across **all 4 cortical areas** (`p < 0.001` for every NHP $\times$ area).
  - Dose–instability linear-log regression: $R^2 = 0.873$ (NHP 1), $R^2 = 0.853$ (NHP 2).
  - Characteristic-root frequency probability mass: delta band increases in LOC (`p < 0.01` both NHPs); beta (NHP 1) and gamma (NHP 2) decrease (`p < 0.01`).
  - Recovery: root distribution shifts back toward awake (`p < 0.001`).
