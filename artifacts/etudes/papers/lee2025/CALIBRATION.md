# Lee, Pennartz & Mejias (2025) — Stage-0 B8 Pilot Calibration

- **Status:** Unscored Stage-0 B8 pilot (`seed 0`; raw outputs kept outside the repo under `/home/hamm/.cache/claude-tmp/track2_pilots/lee2025`, never under `scored/`).
- **Command:** `/home/hamm/.venvs/jaxfne/bin/python .../run_lee_pilot.py` calling `lee2025_motif_check.run_stage0_pilot(seed=0)` on `cpu`, `float32`, `tau = 20 ms`, `dt = 1.0 ms`, `1000` Euler steps (`1.0 s`).

## Observed Stage-0 Motif Search (`512 x 64 = 32,768` combinations)

| Scenario `(eq / bu_gt / td_gt)` | `PE-` `(W, M)` | `PE+` `(W, M)` | Connectivity matrices with both `PE+` & `PE-` | Paired `(W, M+, M-)` | Paper Fig. 7 |
|---|---|---|---|---|---|
| `(1,1) / (2,1) / (1,2)` | `3,491` | `295` | `141 / 512` | `1,836` | `173` combinations |
| `(0.5,0.5) / (1,0) / (0,1)` | `4,546` | `313` | `132 / 512` | `2,494` | `173` combinations |

## Core `emitter="rate"` Microcircuit Wiring Smoke

- **Route:** `build_microcircuit_spec()` (`E, PV, SST, VIP`, `emitter="rate"`, `transfer="threshold_linear"`, `tau_ms=20.0`, `dt=0.5 ms`, `100 ms`, `cpu`, `float32`).
- **Observed:** `rates.shape == (200, 4)`, all values finite, wall time `1.01 s` (`search` wall time `22.63 s` for both sweeps).

## Remaining Gaps Before Stage 1 (Fig. 6)

1. Main-text `Fig. 7` input magnitudes and exact `S1 Table` weights are **unknown** without inspecting `CoCoPC` / `S1 Table`, accounting for the `141` vs `173` connectivity-count difference.
2. Stage 1 (`Fig. 6` silencing) remains blocked on core gaps **G1** (zero-intercept `ReLU` transfer in `jaxfne/emitters_rate.py`), **G2** (Hebbian learning Eq. 2), and **G3** (CIFAR-10 + training hyperparameters).
