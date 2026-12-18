# zhang2025_spatial_predictive: source record (P1)

Paper: Zhang Q, Grødem S, Gracias A, Lensjø KK, Fyhn M, Stringer C, Pachitariu M (2025), "Spatial predictive coding in visual cortical neurons", bioRxiv, doi:10.1101/2025.09.17.676794 (posted 2025-09-19, preprint, not peer reviewed). Read in full: main text, Figures 1-5 with legends, Methods, Statistical tests, Retinotopy, Supplementary Figures S1-S2, references. Figure values below are read from the rendered PDF and are approximate unless marked as reported text.

Status: P1 source record. Not a scored replication.

## 1. Reported parameters (text or legend, verbatim-equivalent)

| Item | Value | Where |
|---|---|---|
| Animals, VR experiment | 8 mice (4 F, 4 M), age 5-15 mo; 5 GCaMP8s transgenic, 3 GCaMP8s virus-injected (AAV) | Methods, Animals |
| Animals, static-image experiment | 9 mice (5 F, 4 M), age 4-15 mo; 5 GCaMP8s, 3 transgenic Ai14 or C57BL/6J with soma-targeted RiboL1 | Methods, Animals |
| Imaging, VR | 2p-RAM mesoscope; 3.17 Hz frame rate; online Z correction; ScanImage | Methods, Imaging |
| Imaging, static | Bergamo II microscope; 29-30 Hz frame rate (3 additional mice) | Methods, Imaging |
| Neuron counts per recording | 5,846-22,711 (primary V1 and higher visual areas) | Results, first section |
| Preprocessing | Suite2p: motion correction, ROI and neuropil extraction; neuropil coefficient 1; ROIs with SNR > 0.3 kept; SNR = 1 - var_t(x_t - x_{t-1}) / (2 var_t(x_t)) | Methods, Processing |
| Spike inference | Suite2p neural-network deconvolution (ground-truth-trained) | Methods, Processing |
| Cell classes | A, B, C, D by peak-response window of C3 training trials; G = gray-screen windows | Methods, Train/test split |
| Train/test split | C3 trials split 50/50; sorting from training half; applied to test half | Methods |
| Stimulus (VR) | Concatenated natural images A, B, C, D interleaved with random-dot gray walls; 2700 x 150 px corridor | Methods, VR presentation |
| VR speed | 180 px/s, closed loop: advance only when running above 1.5 cm/s threshold; open loop 180 px/s; trial 15 s | Methods |
| Landmark positions (VR) | A1 at ~0-300 px, B2 ~675-975, C3 ~1350-1650, D4 ~2025-2325 (Fig 1A axis) | Figure 1A |
| Stimulus (static) | Sequence A1B2C3G4 (durations 2, 1, 3, 1 s) and A1B2A3C4G5 (durations 1, 2, 1, 2, 3 s); gray G screens | Methods, Static image presentation |
| Running gate (static) | Stationary when running speed < 1 mm/s for at least 5 consecutive frames (60 Hz monitor); stimulus advance counted only if running | Methods |
| Trials per session | VR: 100-300 trials/day; static: 100-400 trials/day; sessions 1-1.5 h | Methods |
| Manipulation trials | 7-12% of trials | Behavioral training |
| Training | 5-7 days standard sequence only, then 1-week period with manipulations; 1-2 manipulation types per day | Behavioral training |
| Animal speed (mean) | 19.4 cm/s (VR); 29.8 cm/s (static transition criterion) | Results; Methods |
| Anesthesia (S2) | 3% isoflurane induction, 1% maintenance, ~1 breath/s | Methods, Anesthetized |
| Pupil | recorded; analyzed in S1 | Figures S1 |
| Retinotopy | 500 natural images x3 repeats, 200 spatial kernels; sign map segmentation, reference mouse | Methods, Retinotopy |
| Surgery | 4 mm craniotomy; 150 nL virus across 3 sites (AP +1.9, ML +2.6; AP 0, ML +1.6; AP 0, ML +3.6) | Methods |
| Analysis software | Python 3, numpy, scipy, matplotlib, Jupyter | Methods |
| Statistics | Paired two-sided t-tests across mice; * p<0.05, ** p<0.01, *** p<0.001 | Figure legends, Statistical tests |
| Multiple-comparison correction | none stated | Statistical tests |

## 2. Experimental conditions (VR, Figure 1-2, 4-5)

Sequences and trial names (text, Methods, VR analysis):
- C3 trials: A1B2C3D4 (standard).
- N3 trials: A1B2N3D4 (novel spatial pattern in slot 3).
- D3 trials: A1B2D3D4 (trained pattern in slot 3).
- G3 trials: A1B2G3D4 (gray screen in slot 3).
- c3 trials: A1B2c3D4 (half of C, shortened).
- 8xc3 trials: A1B28xc3D4; ccc3: A1B2ccc3D4.
- Batch 1 (3 mice) and batch 2 (4 mice) had different manipulation orders and different natural image sets (A, B, C, D).
- Batch orders are listed in Methods, Behavioral training.

Static (Figures 3-4):
- B2 trials: A1B2C3G4 (standard).
- N2 trials: A1N2C3G4 (novel stimulus replacing B2).
- G2 trials: A1G2C3G4 (gray replacing B2).
- C4 trials: A1B2A3C4G5; N4: A1B2A3N4G5; B4: A1B2A3B4G5.
- Manipulation orders per Methods: (5 mice) A1G2C3G4, A1N2C3G4; (6 mice) A1B2A3B4G5, A1B2A3N4G5.

## 3. Panel sample sizes (mice) from legends

| Figure | Panels | n mice |
|---|---|---|
| 1 | D-F | 7 (population averages, right) |
| 1 | G-I | 5 |
| 1 | J-L | 3 |
| 2 | A-C | 6 |
| 2 | D-F | 6 |
| 2 | G-I | 6 |
| 3 | C-E | 4 |
| 3 | F-H | 5 |
| 4 | B-D | 6 |
| 4 | E-G | 6 |
| 5 | A-C | 7 |
| 5 | D-F | 7 |
| 5 | G-I | 6 |
| S1 | A (pupil, C3 vs N3) | 7 |
| S1 | B-F (pupil, each control) | 5, 6, 6, 7, 7 (B, C, D, E, F in caption order) |
| S2 | A-C (anesthesia) | 4 (B and C); A is a sorted raster |

S1 and S2 n values are from the captions as printed; S1 B-F assignment order follows the caption.

## 4. Reported statistics (Statistical tests section, verbatim values)

Listed as P values in the order the paper prints them. The paper does not define the order of comparisons within each panel; the mapping to specific bars is inferred and marked for owner check (see PREREG §6).

| Panel | Reported P values | Note |
|---|---|---|
| 1E | B cells: 2.68e-4 / 1.41e-3 / 9.17e-3 / 1.76e-3; D cells: 4.83e-4 / 4.96e-3 / 5.90e-3 / 0.0731 (corrected from the render of PDF page 12: four values per class, one per region) | region order assumed left-to-right |
| 1F | 0.0348 | running speed, exempt (behavior) |
| 1H | B: 0.370 / 0.0815 / 0.478 / 0.599; D: 0.348 / 0.165 / 0.599 / 0.920 | D3 vs D4 null |
| 1I | 0.249 | behavior, exempt |
| 1K | B: 2.54e-3 / 0.0990 / 0.107 / 0.116; D: 0.0419 / 0.0440 / 0.499 / 0.0723 | treadmill blocked |
| 2B | C: 0.133 / 0.184 / 0.827 / 0.586; D: 0.0588 / 0.121 / 0.861 / 0.0742 | c3 offset vs C3, null |
| 2C | 0.199 | behavior, exempt |
| 2E | B: 0.685 / 0.0543 / 0.0574 / 0.0365; D: 5.30e-3 / 0.0191 / 0.0162 / 0.0713; G: 3.27e-3 / 9.49e-3 / 0.0891 / 0.105 | G3 trained |
| 2F | 0.0179 | behavior, exempt |
| 2H | B: 5.08e-3 / 0.538 / 0.168 / 0.188; D: 0.0281 / 0.431 / 0.872 / 0.182; G: 0.0284 / 2.58e-3 / 0.0649 / 0.510 | G3 naive |
| 2I | 0.721 | behavior, exempt |
| 3D | A: 0.0250; C: 8.88e-3 | B2 vs N2 |
| 3E | 0.497 | behavior, exempt |
| 3G | A: 7.79e-3; C: 4.94e-3 | B2 vs G2 |
| 3H | 0.312 | behavior, exempt |
| 4C | A: 1.23e-3; B: 5.42e-5 | C4 vs N4 |
| 4D | 0.078 | behavior, exempt |
| 4F | left: A 0.174, B 0.214; right: A 0.0245, B 3.42e-3 | B2/B4, G5 |
| 4G | 0.297 | behavior, exempt |
| 5B | C: 3.40e-3 / 8.26e-3 / 0.623 / 0.0948; D: 0.0489 / 0.0986 / 0.618 / 0.0335 | C3 vs ccc3 |
| 5C | 0.425 | behavior, exempt |
| 5E | C: 5.80e-4 / 0.0126 / 0.838 / 3.00e-3; D: 1.82e-4 / 0.0437 / 0.934 / 0.548 | C3 vs 8xc3 |
| 5F | 0.649 | behavior, exempt |
| 5H | C: 0.282 / 0.181 / 0.0199 / 0.257; D: 0.146 / 0.0109 / 0.0965 / 0.852 | 8xc3 naive |
| 5I | 0.864 | behavior, exempt |
| S1C | B: 0.255 / 0.245 / 0.0690 / 0.760; D: 0.637 / 0.203 / 0.839 / 0.193 | pupil, exempt |
| S2C (printed "1S2") | 0.0237 / 0.730 / 0.235 / 4.50e-3 / 0.268 / 0.174 | anesthesia; six values, class and region order not stated |

Transcription check: the values above were read from the rendered PDF (pages 12 and 13 layout). Before any scored use, a second reader must re-verify every value against the PDF.

## 5. Unavailable or inferred (not in paper)

- Data: "The data will be made available upon publication." Analysis code: "made available upon publication." No raw traces, no per-cell tables, no ROI counts per session.
- Per-cell counts per panel: not reported (5,846-22,711 total only). Matched-population size for the model is a declared choice.
- Calcium indicator kinetics (GCaMP8s rise and decay constants): not reported in the text; the observation model in PORT_SPEC uses declared values with a sensitivity sweep.
- Synaptic and cell-type connectivity: not reported. No network model in the paper.
- Neuron biophysics (AdEx/LIF parameters, synapse weights): not reported. The paper is experimental.
- Pupil and running traces: reported only as figure traces and statistics; exempt from replication.
- Spatial receptive-field maps (Figure 4A-style): schematic only.
- Mean rates per cell class: appear only as axis values (Est. spikes/s, roughly 0.2-1.6 in Figures 1-2 and 0.4-4.5 in 3C); read approximately.
- Trial timing for the VR closed loop depends on running; in simulation, this is a declared input choice.

## 6. Figure inventory summary (for PREREG)

Replicable figure panels (neural signals): 1C, 1D, 1E, 1G, 1H, 1J, 1K; 2A, 2B, 2D, 2E, 2G, 2H; 3B, 3C, 3D, 3F, 3G; 4B, 4C, 4E, 4F; 5A, 5B, 5D, 5E, 5G, 5H; S2A, S2B, S2C.

Exempt (subject behavior, pupil, imaging hardware, schematics, retinotopy, anatomy): 1A, 1B, 1F, 1I, 1L; 2C, 2F, 2I; 3A, 3E, 3H; 4A, 4D, 4G; 5C, 5F, 5I; S1 (all panels, pupil).

Count: main figures 1-5 are all replicable at panel level (each has neural panels). Exemption is per panel, not per figure, so the 3-of-9 example in the standard does not apply here. Supplement S2 is replicable (anesthesia neural data).

## 7. Source gaps to close before scored run

- Owner: confirm that panel-to-P-value mapping (§4) is correct (the printed order is ambiguous).
- Owner: decide whether behavior panels (running, pupil) are exempt or may be proxied by model input driver (default: exempt).
- Owner: confirm the reduced trial count per condition (paper: 100-400 trials/day; the model uses fewer trials, see PORT_SPEC).
