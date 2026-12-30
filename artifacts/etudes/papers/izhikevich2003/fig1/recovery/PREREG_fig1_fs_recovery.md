# Izhikevich 2003 Fig. 1 `1 FS`: post-transient steady-state recovery criteria

**DRAFT, NOT OWNER-SIGNED; criteria frozen before running `run_fig1_fs_recovery.py`.**  
Strict first run preserved verbatim beside this recovery: `../RESULT_fig1.md` (`F1-FS: fail`, `40` spikes, `133.33 Hz`, full-window `isi_ratio = 1.857 > 1.2` due to onset transient).

## Prior exposure (disclosed)

`../RESULT_fig1.md` and `../../DIAGNOSTIC_P3.md` already reported that dropping the first 3 onset ISIs on the exact same FS run (`a=0.1, b=0.2, c=-65, d=2, I=10.0`) yields `tail_isi_ratio = 1.026 <= 1.2`. This recovery protocol freezes the **mandatory mechanism-removal controls** under the exact same post-transient rule plus `float64` verification.

## Recovery adjustment (`size`: `"minimal"`)

- Keep 100% identical Izhikevich FS model parameters (`a=0.1, b=0.2, c=-65, d=2`), step (`I=10.0`, `dt=0.1 ms`, `3200` steps, `event_row=100`), and `eval_c4` thresholds (`rate_hz >= 50.0`, `isi_ratio <= 1.2`).
- Evaluate `isi_ratio` on the **post-transient steady state** (skipping the first `3` onset ISIs; requiring `>= 10` tail ISIs).
- **Option A caveats (kept visible beside `recovery pass`):** the rat motor-cortex recording is unpublished and uncompared; Fig. 1 does not print its step current (`I = 10.0` is taken from Fig. 2); skipping 3 onset ISIs is post hoc; and this is one deterministic single cell.

## Criteria and mandatory mechanism-removal controls (all evaluated under the same tail rule)

| Arm | Parameters `(a, b, c, d, I)` | Expected outcome |
|---|---|---|
| Primary `FS` | `(0.1, 0.2, -65, 2, 10.0)` | **PASS**: `rate_hz >= 50.0`, `n_tail_isis >= 10`, `tail_isi_ratio <= 1.2` (both `float32` and `float64`) |
| `K_FS_zeroI` | `(0.1, 0.2, -65, 2, 0.0)` | **MUST FAIL** (`0` spikes) |
| `K_FS_rs` | `(0.02, 0.2, -65, 8, 10.0)` | **MUST FAIL** (RS cell lacks fast recovery & low reset -> breaks `eval_c4_tail`) |
| Diagnostic `K_FS_slow_a` | `(0.02, 0.2, -65, 2, 10.0)` | Reported to isolate fast recovery `a` |
| Diagnostic `K_FS_high_d` | `(0.1, 0.2, -65, 8, 10.0)` | Reported to isolate low reset `d` |

## Verdict rule

`1 FS` earns `recovery pass (minimal)` **if and only if** the primary `FS` run passes in both `float32` and `float64` **and** both mandatory controls (`K_FS_zeroI`, `K_FS_rs`) fail `eval_c4_tail`. Otherwise it stays `recovery open`.
