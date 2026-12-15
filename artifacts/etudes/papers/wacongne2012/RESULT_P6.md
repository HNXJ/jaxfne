# Wacongne, Changeux & Dehaene (2012) P6 Result: Public-API Parity & Fresh-Seed Qualification

Preregistration: `prereg/P3_v1_prospective.md` (prospective `2026-12-14`, disjoint from historical `v0.5.15` seeds `0..7` in `RESULT_P3.md`).
Receipt: `p6/score_p6.json` and `p6/manifest.json` (`seeds=[100, 101, 102]`, RTX A4000 GPU).

**Verdict: `mixed` (`3/3` public-API parity checks PASS; `library_verdict = fail` under strict all-3-seeds rule on `V3-ALT` and `V5-OMISSION`).**

## 1. Public-API & Fresh-Seed Results (`p6/score_p6.json`)

| Criterion | Outcome | Observed Value | Notes |
| --- | --- | --- | --- |
| `P6-API-RS` | **pass** | `api=5` vs `ref=5` spikes (`diff=0`) | `jaxfne.construct(family="izhikevich").simulate(...)` |
| `P6-API-FS` | **pass** | `api=27` vs `ref=26` spikes (`diff=1`, `dt=0.1 ms`) | Step-converged parity |
| `P6-API-EI` | **pass** | `E=14.53 Hz`, `I=15.00 Hz` (`200` cells) | Finite bounded cortical column |
| `V1-ODDBALL` | **pass** | `D`: `10.63` vs `8.72 Hz` (`+1.91 Hz`); `P_NMDA`: `4.44` vs `3.91` | Passes all 3 fresh seeds (`100..102`) |
| `V3-ALT` | **fail** | `D(A)`: `15.94` vs `15.33 Hz` (`+0.61 Hz`); `P_NMDA`: `2.65` vs `2.54` | 3-seed mean is positive (`AAA > AB`), but strict per-seed check fails |
| `V5-OMISSION` | **fail** | `P(B)`: `1.15` vs `0.77 Hz` (`+0.37 Hz`); `D(B)`: `0.46` vs `9.56 Hz` | 3-seed mean passes both contrasts, 1 seed misses on 4-trial subset |
| `V7-FIG9-NEG` | **fail** | `AA 9.54 Hz` vs `AB 10.52 Hz` (`-0.98 Hz`) | Preserved known Fig. 9 reversal |
| `V0-LITERAL-L0` | **fail** | `P_B NMDA = 0.116` (`< 1.5`) | Preserved literal unscaled `L0` failure |

## 2. Scientific Discovery on `V3-ALT` (`620564a9` `alt_idx` Audit)

The historical `wacongne2012_receipts.json` value (`D(A) = 16.47 vs 0.35 Hz`) was generated at `e228ffe1`, where `alt_idx` used odd indices (`range(41, n_tones - 2, 2)` — tone `B`, where `D(A)` was trivially silent). Commit `620564a9` corrected `alt_idx` to even indices (`range(42, n_tones - 2, 2)` — tone `A`), exposing that the true `AAA` vs `AB` contrast on tone `A` under frozen `WacongneConfig` is modest (`+0.61 Hz` across fresh seeds `100..102`). Both the historical `RESULT_P3.md` evidence and this prospective `P6` finding are preserved without altering the preregistration.
