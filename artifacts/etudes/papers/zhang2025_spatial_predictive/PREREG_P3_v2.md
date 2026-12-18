# zhang2025_spatial_predictive: preregistration (v2: v1 plus transcription correction; not yet approved for scoring)

Status: v2 supersedes v1 (`PREREG_P3.md`, approved by Hamm 2026-12-18) for one change only: the Figure 1E D-cell p-value list was transcribed with three values; the high-resolution render of PDF page 12 shows four (one per region). All other content is unchanged from v1.

Region mapping: the paper prints four p-values per class in Figure 1E, 1H, 2B, 2E, 2H, 5B, 5E, 5H, and four regions appear as columns (V1, medial, lateral, anterior). The order inside each list is assumed to follow the columns (left to right); this is the remaining inference, recorded for owner check.

Question: which combination of a conventional synaptic term, an H state and an ephaptic term reproduces the panel pattern of Zhang et al. (2025), Figures 1-5 and S2, under matched constraints? No mechanism is presupposed to be superior.

## 1. Scoring

- Unit: one result panel (SOURCE §6). Exempt panels are excluded from the denominator and listed.
- Per panel: pass = 1, partial = 0.5, fail = 0.
- Replica (per mechanism) = mean panel score x 100 over the 31 replicable result panels in §3.
- A panel is evaluated for each mechanism M0-M4 separately; the best mechanism is reported with all five.
- Verdict per panel is computed from the rules in §3 only. No panel is re-scored after the outcome is seen.

## 2. Seeds, calibration and held-out

- Calibration seeds: 0, 1, 2 (pilot). Used only to set: AdEx neuron constants within declared ranges (§7), the spike-to-calcium gain g, each mechanism's strength (alpha for M3, H gain for M2, depression parameters for M1), and the kernel scale for M3.
- Held-out scoring seeds: 100-107 (8 model mice). Scoring uses these seeds only.
- Tau_d sweep (0.3, 0.6, 1.0 s) is reported in full; no value is selected by panel outcome.
- Calibration targets are the reported mean rate ranges (SOURCE §5) and the reported C3 classification pattern, not the statistics in §3. This keeps the statistical tests held out.

## 3. Panel metrics, tolerances and pass rules

Notation: n = mice in the paper panel (SOURCE §3). Model n = same n, drawn from seeds 100-107. p-values from paired two-sided t-tests across mice, as in the paper (uncorrected).

Metric codes:
- **S (significance pattern):** sign of the effect matches the paper's claim, and p < 0.05 or p >= 0.05 matches the paper's listed p-value class (paper significant: p < 0.05).
- **E (effect size):** model effect within ±50% of the read-off paper effect (read-off error tagged; if the read-off is not stated, E is not applicable and the panel uses S only).
- **N (null):** paper p >= 0.05 is matched by model p >= 0.05 AND |model effect| <= 0.25 x the paper's stimulus-evoked effect in that window (declared).
- **T (tile):** fraction of cells whose peak falls within their assigned class window (window from C3-training trials only) >= 0.80. The 0.80 threshold is declared (D), not reported by the paper.
- **Q (qualitative trace):** the named stimulus window contains the largest population response of the trial, and the claimed ordering (for example N > C, or C3 > N3 after training) holds.

Pass rule per panel: pass = all listed metrics satisfied; partial = at least one metric satisfied and at least half of the metrics for that panel satisfied; fail otherwise.

### Figure 1 (VR)

| Panel | Claim (paper) | Metric | Paper stat | Pass rule |
|---|---|---|---|---|
| 1C | cells tile preferred positions after training | T | none | T >= 0.80 |
| 1D | N3 raises response in B and D cells | Q, S | — | Q and sign N3 > C3 |
| 1E | N3 > C3 for B and D cells in V1, medial, lateral, anterior | S, E | B: 2.68e-4 / 1.41e-3 / 9.17e-3 / 1.76e-3; D: 4.83e-4 / 4.96e-3 / 5.90e-3 / 0.0731 (corrected in v2: four values per class, one per region; verified on the high-resolution render of PDF page 12) | S for each listed p; E on V1 B and D |
| 1G | D3 replacing C3 in repeated trials: no mismatch | Q | — | Q (trained response = C3 response) |
| 1H | D4 vs D3 indistinguishable | N | B: 0.370 / 0.0815 / 0.478 / 0.599; D: 0.348 / 0.165 / 0.599 / 0.920 | N for each listed p |
| 1J | N3 mismatch on open-loop trials (treadmill blocked) | Q | — | Q |
| 1K | mismatch present with treadmill blocked | S | B: 2.54e-3 / 0.0990 / 0.107 / 0.116; D: 0.0419 / 0.0440 / 0.499 / 0.0723 | S per listed p (verify ordering) |

### Figure 2 (VR manipulations)

| Panel | Claim | Metric | Paper stat | Pass rule |
|---|---|---|---|---|
| 2A | shortened C3 (c3): responses to the half-stimulus | Q | — | Q |
| 2B | c3 vs C3 offset: no difference | N | C: 0.133 / 0.184 / 0.827 / 0.586; D: 0.0588 / 0.121 / 0.861 / 0.0742 | N per listed p |
| 2D | omitted C3 (G3) on trained trials: elevated response | Q | — | Q |
| 2E | G3 trained: significant response increase | S | B: 0.685 / 0.0543 / 0.0574 / 0.0365; D: 5.30e-3 / 0.0191 / 0.0162 / 0.0713; G: 3.27e-3 / 9.49e-3 / 0.0891 / 0.105 | S per listed p (verify ordering) |
| 2G | G3 naive: response present | Q | — | Q |
| 2H | G3 naive: significant response | S | B: 5.08e-3 / 0.538 / 0.168 / 0.188; D: 0.0281 / 0.431 / 0.872 / 0.182; G: 0.0284 / 2.58e-3 / 0.0649 / 0.510 | S per listed p (verify ordering) |

### Figure 3 (static images)

| Panel | Claim | Metric | Paper stat | Pass rule |
|---|---|---|---|---|
| 3B | trained responses sorted by peak time | T | none | T >= 0.80 |
| 3C | N2 raises response | Q | — | Q |
| 3D | B2 vs N2 significant increase in A and C cells | S, E | A: 0.0250; C: 8.88e-3 | S for A and C; E on C |
| 3F | G2 omission response | Q | — | Q |
| 3G | B2 vs G2 significant in A and C | S | A: 7.79e-3; C: 4.94e-3 | S |

### Figure 4 (static, sequence-level)

| Panel | Claim | Metric | Paper stat | Pass rule |
|---|---|---|---|---|
| 4B | N4 response (novel stimulus) | Q | — | Q |
| 4C | C4 vs N4 significant in A and B cells | S, E | A: 1.23e-3; B: 5.42e-5 | S for A and B |
| 4E | B4 repeated (trained-like) | Q | — | Q |
| 4F | B2 vs B4 n.s. in left panel; G5 vs G5 significant in right panel | S | left: A 0.174, B 0.214; right: A 0.0245, B 3.42e-3 | S per listed p |

### Figure 5 (extended stimuli)

| Panel | Claim | Metric | Paper stat | Pass rule |
|---|---|---|---|---|
| 5A | ccc3 extension: third c slightly elevated | Q | — | Q |
| 5B | C3 vs ccc3: significant in C cells, not D | S | C: 3.40e-3 / 8.26e-3 / 0.623 / 0.0948; D: 0.0489 / 0.0986 / 0.618 / 0.0335 | S per listed p (verify ordering) |
| 5D | eight repeated c (8xc3): ramping activity | Q | — | Q |
| 5E | 8xc3 vs C3: significant ramp in C cells, n.s. for later D | S | C: 5.80e-4 / 0.0126 / 0.838 / 3.00e-3; D: 1.82e-4 / 0.0437 / 0.934 / 0.548 | S per listed p |
| 5G | 8xc3 naive: ramp absent | Q | — | Q |
| 5H | naive 8xc3 vs C3 | S | C: 0.282 / 0.181 / 0.0199 / 0.257; D: 0.146 / 0.0109 / 0.0965 / 0.852 | S per listed p (verify ordering) |

### Supplement S2 (anesthesia)

| Panel | Claim | Metric | Paper stat | Pass rule |
|---|---|---|---|---|
| S2A | anesthetized: sorted responses to C3 and N3 | Q | — | Q (no clear N3 excess) |
| S2B | anesthetized B and D cells: C3 and N3 traces similar | Q | — | Q |
| S2C | anesthetized: C3 vs N3 not significant | N | 0.0237 / 0.730 / 0.235 / 4.50e-3 / 0.268 / 0.174 (class and region order not stated; verify) | N per listed p (blocker until order confirmed) |

Count: 31 replicable panels (Fig 1: 7; Fig 2: 6; Fig 3: 5; Fig 4: 4; Fig 5: 6; S2: 3).

## 4. Calcium and spike observation (fixed before scoring)

- Primary domain: model spike rate per class, 100 ms causal smoothing, compared with paper "Est. spikes/s" axis.
- Secondary domain (significance tests): dF/F from the calcium proxy in §3 of PORT_SPEC, normalized to the stated baseline windows (paper Methods, Baseline and response windows), sampled at 3.17 Hz (VR) or 30 Hz (static).
- The primary domain carries E and T metrics; the secondary domain carries S and N metrics.

## 5. Training and trial counts

- Paper: 5-7 days of standard sequence, then manipulations; 100-400 trials per day.
- Model: 40 training trials per session and 60 test trials (with manipulations interleaved as in §3 of PORT_SPEC). Deviation declared in PORT_SPEC §7.
- Before scored execution, a smoke run must show that the standard-trial response is stable by trial 40 (criterion: change in population C3 response over the last 10 trials < 10%). This criterion is set now; failure means the trial count is raised in v2 before scoring.

## 6. Resource bounds

- N = 4,000 per mechanism per model mouse; dt = 0.1 ms; about 8 s per trial.
- At most 30 CPU minutes per (mechanism, mouse); at most 8 GB memory per run. Runs longer than a few minutes are detached and checkpointed; each run records git SHA, config and seed.
- Bounds are proposed (owner to confirm, §8).

## 7. Declared free parameters and their ranges

- AdEx E and I constants: declared ranges set from standard AdEx regular-spiking and fast-spiking values (owner to confirm exact ranges).
- Mechanism strengths (calibration seeds only): alpha (M3) in [0, 0.2] 1/ms; H gain (M2) in [0, 10]; depression time constant and amount (M1) in declared ranges.
- Spike-to-calcium gain g: set so that the C3 response falls in the reported Est. spikes/s range.
- No parameter is fitted to any §3 statistic.

## 8. Open items for owner (blockers before scored run)

1. Confirm the p-value to panel mapping in §3 (the paper prints lists without labels). Blocker for 1E, 1K, 2E, 2H, 5B, 5E, 5H, 4F and S2C.
2. Confirm the 0.80 tile threshold (T) and the 25% null tolerance (N).
3. Confirm the exemption of behavior panels (running, pupil) and of retinotopy and imaging hardware. This document treats them as exempt.
4. Confirm N = 4,000, 40+60 trials and the resource bounds in §6.
5. Confirm the model placement. The summary model (`scripts/replications/spatial_predictive_zhang2025.py`) is preliminary evidence, not a completed replication. Model development belongs in the research repository unless a library deficiency is found; the GAP items in PORT_SPEC §5 are candidate library work and need owner approval.
6. Approve PREREG v1 for pinning as `PREREG_P3.md`.

No scored run has been executed. Earlier outputs (the summary model, alpha sweep) are preliminary and are not evidence for or against any panel.
