# Destexhe 2009 Figs. 1D and 6B: recovery result

Criteria: `PREREG_recovery_1d6b.md` (**draft, not owner-signed; frozen at `375ef343` before confirmation**). The receipt's `code_sha`, `27330d7bf926ae7eaa3af71310d35c54ef90a75b`, is the same freeze commit before it was rebased onto `dev`; it is not on the remote, and its criteria and runner files are identical to those of `375ef343`.
Script: `run_recovery_1d6b.py` · Receipt: `scores/recovery_1d6b_score.json` · Backend: CPU (`float32`, `jax 0.10.2`, `dt = 0.1 ms`).
Strict first runs preserved beside this result:
- `1D`: `../RESULT_FIGS1_4.md` (`FAIL`: `29/10` spikes, first `9.8/20.5 ms`, mean ISI `13.69/35.74 ms`, rebound `4/2`, ISI ratio `1.192 < 1.2`).
- `6B`: `../RESULT_P3.md` (`FAIL`: `0/5` seeds `9..13` pass `E1-E3`; 3 died, 2 alive at `46 Hz`, `CV 2.606/2.604`, `e = 0.055/0.054 > 0.05`).

Destexhe Figs. 3 and 4 are untouched.

## Summary verdicts (`VERDICT_SCALE.md`)

| Panel | Strict first run | Recovery adjustment (`size`) | Controls | Derived state |
|---|---|---|---|---|
| `1D` (LTS single cell) | `FAIL` (`3/7`, `r=1.192`, `reb=4`) | `Vpeak=-40.0 mV`, `VT=-48.0 mV`, `a=30.0 nS` (`considerable`) | `K3 (a=0)`: `FAIL` (`r=1.0`, `reb=0`) | **`recovery pass (considerable)`** |
| `6B` (2000-cell cortex) | `FAIL` (`0/5` on seeds `9..13`) | `gi: 67.0 → 75.0 nS` (`minimal`) | `C1 (6A)`: `2/2` dead; `K_no_rec`: `2/2` dead | **`recovery open`** (`2/5` pass held-out seeds `20..24`) |

## Panel `1D` (LTS single cell)

Changes vs `DESTEXHE_CELL_DEFAULTS["LTS"]`: `Vpeak_mV: -50.0 → -40.0` (spike-detection threshold unstated in paper; baseline clipped exponential upstroke at `VT`), `VT_mV: -50.0 → -48.0` (paper §2.3 indexes `VT_i` by type without printing per-type values, gap `G7`), `a_nS: 20.0 → 30.0` (`+50%` over printed `0.02 uS`). All other parameters unchanged (`b = 0.0 pA` preserved, `EL = Vreset = -60 mV`, `gL = 10 nS`, `C = 200 pF`, `tauw = 600 ms`, `Delta = 2.5 mV`, `Tref = 2.5 ms`).

**Post hoc.** The three values were chosen by sweeps scored against the same digitized Fig. 1D trace, and had passed 7/7 there before the criteria were frozen (`PREREG_recovery_1d6b.md`, prior exposure). The run is one deterministic cell, so it repeats that result and is no independent confirmation. The control `K3` is what shows the mechanism.

| Arm | Verdict | `claim` | `ISI ratio` | `D1` spikes | `D2` first ms | `D3` mean ISI ms | `D4` reset-rest mV | `H1` rebound | `H2` latency ms | `H3` min V mV |
|---|---|---|---|---|---|---|---|---|---|---|
| Paper digitized (`fig1_digitized.json`) | — | — | `2.29` | `10` | `20.5` | `35.74` | `0.0` | `2` | `40.1` | `-19.18` |
| Baseline (`a=20, VT=-50, Vpeak=-50`) | `FAIL` | `false` | `1.192` | `29` (fail) | `9.8` (fail) | `13.69` (fail) | `-0.03` (pass) | `4` (fail) | `33.2` (pass) | `-21.85` (pass) |
| **Recovery (`a=30, VT=-48, Vpeak=-40`)** | **`PASS`** | **`true`** | **`2.3755`** | **`11` (pass)** | **`20.0` (pass)** | **`34.3` (pass)** | **`-0.01` (pass)** | **`2` (pass)** | **`43.9` (pass)** | **`-20.97` (pass)** |
| Control `K3` (`a=0, VT=-48, Vpeak=-40`) | `FAIL` | `false` | `1.0` | `18` (fail) | `19.6` (pass) | `22.2` (fail) | `-0.02` (pass) | `0` (fail) | `null` (fail) | `-25.02` (fail) |
| Sensitivity (`Vpeak=-40` only) | `PARTIAL` | `true` | `1.4242` | `17` (fail) | `16.8` (pass) | `23.61` (fail) | `-0.03` (pass) | `2` (pass) | `48.9` (pass) | `-21.85` (pass) |

Mechanism check: keeping `b = 0.0` and removing subthreshold adaptation (`K3: a = 0`) abolishes both spike-frequency adaptation (`ISI ratio 2.3755 → 1.0`) and post-hyperpolarization rebound (`2 → 0` spikes). Note: `Vpeak = -40 mV` alone already recovers the qualitative claim and `5/7` quantitative checks, failing `D1` and `D3`.

## Panel `6B` (2000-cell cortical network, held-out seeds `20..24`)

Single-parameter adjustment: `gi_nS: 67.0 → 75.0` (`+11.9%`). On pilot seeds `0, 1, 2` this gave `3/3` pass (`CV = 2.559, 2.433, 2.513`; `CC = 0.0035, 0.0055, 0.0054`; all alive at `10 s`). On **fresh held-out seeds `20..24`**, survival improved (`4/5` alive vs `2/5` at `gi = 67` in `RESULT_P3.md`), `4/5` alive seeds closed `E3` (`CC`), and `RS < FS` held on every alive seed, but only **`2/5`** closed `E2` (`e <= 0.05`).

| Seed | `E1` alive | `last_spike_s` | `CV_ISI` (`e`) | `CC` (active CC) | `mean` / `RS` / `FS` Hz | `E1/E2/E3` | Pass |
|---|---|---|---|---|---|---|---|
| `20` | no | `2.3899` | `2.3496` (`0.0488`) | `0.10447` (`-0.00465`) | `10.11` / `9.87` / `11.09` | fail / pass / fail | no |
| `21` | yes | `9.9999` | `2.6371` (`0.0677`) | `0.00528` (`0.00528`) | `45.55` / `44.96` / `47.91` | pass / fail / pass | no |
| `22` | yes | `9.9999` | `2.5522` (`0.0333`) | `0.00539` (`0.00539`) | `45.29` / `44.75` / `47.46` | pass / pass / pass | **yes** |
| `23` | yes | `9.9999` | `2.6410` (`0.0692`) | `0.00964` (`0.00964`) | `44.13` / `43.01` / `48.60` | pass / fail / pass | no |
| `24` | yes | `9.9999` | `2.4518` (`0.0074`) | `0.00630` (`0.00630`) | `45.33` / `44.68` / `47.91` | pass / pass / pass | **yes** |

Controls (seeds `20, 21`, both pass their negative expectation):
- **`C1` (`6A` strong adaptation, `RS b = 40 pA`, `gi = 75 nS`):** dead on `2/2` (`last_spike_s = 0.1169 s, 0.0823 s`; `mean_rate = 0.36, 0.28 Hz`).
- **`K_no_rec` (`ge = 0, gi = 0`):** dead on `2/2` (`last_spike_s = 0.0085 s, 0.0096 s`; `mean_rate = 0.01, 0.01 Hz`).

Because the frozen `>= 4/5` held-out criterion is **not** met (`2/5` pass), **`6B` stays honestly `"recovery open"`**. The failure mode on the three non-passing held-out seeds is narrow: seed `20` extinguished at `2.39 s`, and seeds `21, 23` stayed alive and asynchronous (`CC = 0.0053, 0.0096`) but overshot `CV_ISI = 2.47` by `0.068–0.069` in relative error (limit `0.05`).

## `dashboard/sources.json` state

- **`1D`:** `recovery pass (considerable)` (preserving strict first run `FAIL` beside it).
- **`6B`:** `recovery open` (do NOT promote to `recovery pass`).
