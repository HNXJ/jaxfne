# Wacongne, Changeux & Dehaene (2012) Claim Ledger

One row per scored criterion across prospective `P3/P6 v1` (`seeds=[100, 101, 102]`) and preserved `v0.5.15` mechanistic evidence (`RESULT_P3.md`).

| id | claim (paper / API) | prereg | verdict | value | reason | evidence |
|---|---|---|---|---|---|---|
| WAC-P6-API-RS | Public API `construct()` + `.simulate()` matches RS neuron (`a=0.02, b=0.2, c=-65, d=8`) | P3/P6 v1 | reproduced | 5 vs 5 spikes (`diff=0`) | Exact spike count parity | `p6/score_p6.json` |
| WAC-P6-API-FS | Public API `construct()` + `.simulate()` matches FS neuron (`dt=0.1 ms`) | P3/P6 v1 | reproduced | 27 vs 26 spikes (`diff=1`) | Step-converged parity (`<= 1`) | `p6/score_p6.json` |
| WAC-P6-API-EI | Public API `construct()` + `.simulate()` runs 200-cell E/I cortical network | P3/P6 v1 | reproduced | E=14.53 Hz, I=15.00 Hz | Finite bounded activity | `p6/score_p6.json` |
| WAC-V1-ODDBALL | 10% oddball (`B` deviant vs `A` standard) increases `D` rate and `P` NMDA | P3/P6 v1 | reproduced | `D`: 10.63 vs 8.72 Hz; `P_NMDA`: 4.44 vs 3.91 | All 3 fresh seeds pass (`+1.91 Hz`) | `p6/score_p6.json` |
| WAC-V3-ALT | Alternating `ABAB` rare `AAA` > frequent `AB` in `D(A)` and `P(A)` NMDA | P3/P6 v1 | not reproduced | `D`: 15.94 vs 15.33 Hz (`+0.61 Hz`); `P_NMDA`: 2.65 vs 2.54 | Strict all-3-seeds check fails; earlier `16.47 vs 0.35 Hz` in `wacongne2012_receipts.json` (`e228ffe1`) compared against odd tone `B` before `620564a9` fixed `alt_idx` to even tone `A` | `p6/score_p6.json` |
| WAC-V5-OMISSION | Omission evokes `P(B)` predictive response (`AB > A`-only) and `D(B)` suppression (`AB < AB`-present) | P3/P6 v1 | not reproduced | `P_B`: 1.15 vs 0.77 Hz (`+0.37 Hz`); `D_B`: 0.46 vs 9.56 Hz | 3-seed mean passes, but strict all-3-seeds check fails on 1 of 3 seeds (4 omission trials) | `p6/score_p6.json` |
| WAC-V7-FIG9-NEG | Fig. 9 120-pair `AA` > `AB` (`D` response) | P3/P6 v1 | not reproduced | `AA` 9.54 Hz vs `AB` 10.52 Hz (`-0.98 Hz`) | Preserved reversal under frozen `WacongneConfig` | `p6/score_p6.json` |
| WAC-V0-LITERAL-L0 | Unscaled literal `L0` (`tone_amp=1, nmda_dp_scale=1, ca_scale=1`) produces oddball NMDA | P3/P6 v1 | not reproduced | `P_B NMDA = 0.116` (`< 1.5`) | Preserved literal negative result | `p6/score_p6.json` |

Standards (2026-12-24): `run_diag3_delay_line_secondary_peak` also used the first standards and now takes `standard_selection`; it is missing from the list in `notes/NOTE_2026-12-24_standards_sites.md`.
