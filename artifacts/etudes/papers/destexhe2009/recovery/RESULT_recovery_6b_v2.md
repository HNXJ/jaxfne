# Destexhe 2009 Fig. 6B: recovery result v2

Criteria: `PREREG_recovery_6b_v2.md` (**draft, not owner-signed; pinned and committed at `0ebe6fe36d01da0079bf510c38644e8cb9b060da` before running held-out seeds `30..34`**).  
Script: `run_recovery_6b_v2.py` · Receipt: `scores/recovery_6b_v2_score.json` · Backend: CPU (`float32`, `dt = 0.1 ms`).  
Strict first run preserved beside this record: `../RESULT_P3.md` (`FAIL`, `0/5` on seeds `9..13`).

**Verdict: `recovery open`** (`3/5` alive, `2/5` pass `E1 & E2 & E3`; frozen rule requires `>= 4/5`). Do **not** promote `6B`.

## Adjustment (`size`: `"minimal"`)

- Single parameter change: `gi_nS: 67.0 -> 78.0 nS` (`+16.4%`, selected on pilot seeds `0, 1, 2` where it gave `3/3` alive, `3/3` pass, `CV=[2.5425, 2.5087, 2.4970]`, `max_e=0.02936`).

## Held-out confirmation (`seeds 30..34`)

| Seed | `E1` alive | `last_spike_s` | `CV_ISI` (`e`) | `CC` | `mean` Hz | `E1/E2/E3` | Pass |
|---|---|---|---|---|---|---|---|
| `30` | no | `3.2691` | `2.4780` (`0.00324`) | `0.09187` | `14.51` | fail / pass / fail | no |
| `31` | yes | `9.9999` | `2.5554` (`0.03459`) | `0.00292` | `44.65` | pass / pass / pass | **yes** |
| `32` | yes | `9.9999` | `2.5166` (`0.01885`) | `0.00538` | `42.05` | pass / pass / pass | **yes** |
| `33` | yes | `9.9999` | `2.6008` (`0.05294`) | `0.00271` | `42.48` | pass / fail / pass | no |
| `34` | no | `2.5472` | `2.3999` (`0.02838`) | `0.11330` | `11.57` | fail / pass / fail | no |

Controls (seeds `30, 31`, both pass their negative expectation):
- **`C1` (`RS b = 40 pA, gi = 78 nS`):** dead on `2/2` (`last_spike_s = 0.1174 s, 0.1908 s`).
- **`K_no_rec` (`ge = 0, gi = 0`):** dead on `2/2` (`last_spike_s = 0.0095 s, 0.0094 s`).

## Reading

Raising `gi` from `67.0` to `75.0` (v1, seeds `20..24`: `4/5` alive, `2/5` pass) and `78.0 nS` (v2, seeds `30..34`: `3/5` alive, `2/5` pass) reduces the `CV_ISI` bias slightly relative to strict `gi = 67 nS` (`0/5` pass), but stochastic extinction (`1/5`–`2/5` seeds) and `CV_ISI` spread (`2.3999`–`2.6008` on v2 seeds `30..34`, vs `2.47 ± 0.1235`) keep single-parameter `gi` tuning below the `4/5` bar. `6B` remains honestly **`recovery open`**.
