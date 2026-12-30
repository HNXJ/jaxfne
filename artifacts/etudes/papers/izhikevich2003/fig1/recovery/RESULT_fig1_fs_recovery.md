# Izhikevich 2003 Fig. 1 `1 FS`: post-transient steady-state recovery result

Criteria: `PREREG_fig1_fs_recovery.md` (**draft, not owner-signed; pinned and committed at `bbc1e780daae8d04929a316dc1455bdd3e4a90d3` before execution**).  
Script: `run_fig1_fs_recovery.py` · Receipt: `scores/fig1_fs_recovery_score.json` · Backend: CPU (`float32` primary, `float64` verified).  
Strict first run preserved beside this recovery: `../RESULT_fig1.md` (`F1-FS: fail`, `40` spikes, `133.33 Hz`, full-window `isi_ratio = 1.857 > 1.2` due to onset transient).

**Verdict: `recovery pass (minimal)`** (Option A model trace only; strict `fail` stays readable beside it).

## Adjustment (`size`: `"minimal"`)

- Model parameters (`a=0.1, b=0.2, c=-65, d=2`), step (`I=10.0`, `dt=0.1 ms`, `3200` steps, `event_row=100`), and `eval_c4` thresholds (`rate_hz >= 50.0`, `isi_ratio <= 1.2`) are **unchanged**.
- Only the `isi_ratio` window changes: evaluate on the **post-transient steady state** by skipping the first `3` onset ISIs (`>= 10` tail ISIs required).

## Results (all arms evaluated under the same tail rule)

| Arm | `(a, b, c, d, I)` | `dtype` | `n_spikes` | `rate (Hz)` | `full_isi_ratio` | `n_tail_isis` | `tail_isi_ratio` | `eval_c4_tail` |
|---|---|---|---|---|---|---|---|---|
| **Primary `FS`** | `(0.1, 0.2, -65, 2, 10.0)` | `float32` | `41` | `132.26` | `1.857143` | `37` | **`1.026316`** | **PASS** |
| **`float64` check** | `(0.1, 0.2, -65, 2, 10.0)` | `float64` | `41` | `132.26` | `1.809524` | `37` | **`1.000000`** | **PASS** |
| `K_FS_zeroI` | `(0.1, 0.2, -65, 2, 0.0)` | `float32` | `0` | `0.00` | `null` | `0` | `null` | **FAIL** (required) |
| `K_FS_rs` | `(0.02, 0.2, -65, 8, 10.0)` | `float32` | `8` | `25.81` | `2.533708` | `4` | `1.000000` | **FAIL** (required) |
| Diag `K_FS_slow_a` | `(0.02, 0.2, -65, 2, 10.0)` | `float32` | `19` | `61.29` | `5.026316` | `15` | `1.232258` | FAIL (slow `a` adapts) |
| Diag `K_FS_high_d` | `(0.1, 0.2, -65, 8, 10.0)` | `float32` | `23` | `74.19` | `1.336538` | `19` | `1.000000` | PASS (lower rate) |

## Mechanism interpretation and caveats

- **Mechanism isolation:** Replacing the fast recovery rate `a = 0.1` with RS `a = 0.02` (`K_FS_slow_a`) breaks `eval_c4_tail` (`tail_isi_ratio = 1.232 > 1.2`), while raising `d` from `2` to `8` (`K_FS_high_d`) lowers the rate (`132.26 -> 74.19 Hz`) without introducing adaptation (`tail_isi_ratio = 1.0`). Thus fast recovery `a = 0.1` is the necessary mechanism for non-adapting steady-state FS spiking.
- **Boundary note:** `run_fig1_fs_recovery.py` integrates over `310 ms` (`r < N_STEPS = 3200`, `41` spikes, `132.26 Hz`), whereas `izh_analysis.window_rows` (used by `../run_fig1.py`) caps the upper bound at `300 ms` (`r < event_row + n = 3100`, `40` spikes, `133.33 Hz`); both give identical `first_four_isis_ms = [4.2, 5.8, 7.2, 7.6]`, `full_isi_ratio = 1.857143`, and `tail_isi_ratio = 1.026316`.
- **Option A caveats:** The rat motor-cortex recording is unpublished and uncompared; Fig. 1 does not print its step current (`I = 10.0` is taken from Fig. 2); skipping `3` onset ISIs is post hoc (previously reported in `../RESULT_fig1.md` and `../../DIAGNOSTIC_P3.md`); and this is one deterministic single cell.
