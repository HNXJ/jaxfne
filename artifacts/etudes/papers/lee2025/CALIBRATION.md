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

## Visual Fig. 7A/B Recovery & Analytical Input-Cone Classification

- **Fig. 7A/B visual verification (`paper.pdf` p. 19):** The 7 fixed white connectivity cells (`E -> all = +1`, `PV/SST -> E = -1`, `VIP -> SST = -1`), 9 red variable connectivity cells, 2 fixed white input cells (`BU -> E = +1`, `TD -> VIP = +1`), and 6 red variable input cells match `lee2025_motif_check.py` cell-for-cell.
- **Analytical feasible input cones (`analyze_feasible_input_cones`, positive 1-homogeneity over $\rho = \mathrm{TD}/\mathrm{BU} \in [1.2, 100.0]$):**

| Classification | `PE+` `(W, M)` | `PE-` `(W, M)` | Connectivity matrices supporting both | Share of `512` |
|---|---|---|---|---|
| `cone_complete` (all $\rho \in [1.2, 100]$) | `258` | `3,097` | `135 / 512` | `26.4%` |
| `mild_contrast` ($\rho = 1.2$) | `275` | `3,105` | `139 / 512` | `27.1%` |
| `default_2x` ($\rho = 2.0$) | `295` | `3,491` | `141 / 512` | `27.5%` |
| `extreme_contrast` ($\rho = 100.0$) | `704` | `4,754` | `215 / 512` | `42.0%` |

- **Structural vs dynamical boundary:** `135 / 512` (`26.4%`) are ratio-universal across all tested contrasts (`1.2..100`), verified against the exact active-set KKT fixed point $(I - W_A)^{-1} u_A$ (`test_positive_homogeneity_and_analytical_kkt_match`). The paper's `173 / 512` (`33.8%`) lies in the contrast-dependent region between `135` and `215`, reflecting unreported stimulus magnitudes and classification thresholds rather than a structural mismatch.

## Feasible Contrast Set Partition ($\mathcal{C}_W = \{\rho : \mathrm{PE}^+(W,\rho) \land \mathrm{PE}^-(W,\rho)\}$)

Evaluated across $\rho \in \{1.05, 1.1, 1.2, 1.5, 2.0, 3.0, 5.0, 10.0, 100.0\}$ (`characterize_feasible_contrast_sets`, partitioning all `512` connectivity matrices):

| Class | Count (`/512`) | Share | Definition |
|---|---|---|---|
| `universal` | `135` | `26.4%` | $\mathcal{C}_W$ contains all 9 tested ratios `[1.05..100]` |
| `threshold_gated` | `76` | `14.8%` | Empty at `1.05`, monotone above some $\rho_{\min} > 1.05$ |
| `band_limited` | `4` | `0.8%` | Non-empty intermediate $\mathcal{C}_W$, fails at `100` (or non-monotone) |
| `infeasible` | `297` | `58.0%` | $\mathcal{C}_W = \emptyset$ across all tested ratios |

**Structural graph invariants (presence rate in `universal` vs `infeasible`):**
- Enriched in `universal`: `VIP->VIP` (`71.9%` vs `50.5%`), `SST->VIP` (`63.0%` vs `36.7%`), `PV->VIP` (`59.3%` vs `43.8%`) — stabilizing `VIP` prevents over-disinhibition at `BU == TD`.
- Suppressed in `universal`: `SST->PV` (`25.2%` vs `58.9%`), `PV->SST` (`26.7%` vs `57.6%`), `SST->SST` (`33.3%` vs `65.7%`), `VIP->E` (`32.6%` vs `55.9%`).
- **Qualification:** The paper's `173/512` falling inside the contrast-dependent range `[135, 215]` does **not** establish replication because the authors' original stimulus specification remains unresolved.

## Matched-Edge Causal Transitions (`256` Pairs per Edge, Exploratory Closure)

Comparing matched connectivity matrices `(c0, c1)` differing only in adding edge `e` (`0 -> -1`, `matched_edge_transitions`):

| Edge (`0 -> -1`) | `gain_univ` | `lose_univ` | `keep_univ` | `net_univ_delta` | `net_feasible_delta` | Causal role |
|---|---|---|---|---|---|---|
| `VIP->VIP` | `59` | `0` | `38` | **`+59`** | `-3` | Never breaks universality (`0` losses) |
| `SST->VIP` | `39` | `4` | `46` | **`+35`** | **`+79`** | Strongly promotes universality & feasibility |
| `PV->VIP` | `39` | `14` | `41` | **`+25`** | **`+37`** | Net stabilizing effect on `VIP` |
| `VIP->PV` | `15` | `28` | `46` | `-13` | `+11` | Mixed / context-dependent |
| `PV->PV` | `4` | `37` | `47` | `-33` | `-55` | Net loss of universality |
| `SST->SST` | `2` | `47` | `43` | `-45` | `-93` | Net loss of universality & feasibility |
| `VIP->E` | `14` | `61` | `30` | `-47` | `-35` | Direct `VIP->E` inhibition degrades PE |
| `PV->SST` | `0` | `63` | `36` | **`-63`** | `-45` | Never gains universality (`0` gains) |
| `SST->PV` | `1` | `68` | `33` | **`-67`** | `-53` | Strongly breaks universality |

*Exploratory Stage-0 stage closed at this causal edge characterization; Stage 1 awaits original stimulus definitions and demonstrated core demand.*
