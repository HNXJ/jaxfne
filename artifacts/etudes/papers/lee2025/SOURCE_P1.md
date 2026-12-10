# Lee, Pennartz & Mejias (2025) — P1 Source Record

- **Citation:** Lee K, Pennartz CMA, Mejias JF (2025). Cortical networks with multiple interneuron types generate oscillatory patterns during predictive coding. *PLOS Computational Biology* 21(9):e1013469. `doi:10.1371/journal.pcbi.1013469` (Crossref-verified 2026-11-08; CC BY).
- **Local source:** `F:/warehouse/papers_o87/lee2025/paper.pdf` and `paper_lines.txt`.
- **External code:** `github.com/Kwangjun-uva/CoCoPC` (L27–28; not yet inspected).

## Equations and Architecture

- Firing-rate model (Eq. 1, L575–591):
  $$\tau_k \frac{\partial r_i}{\partial t} = -r_i + \mathrm{ReLU}\!\left(\sum_j W_{ij} r_j\right), \quad \tau_E = \tau_I = 20\text{ ms}.$$
- Two-area predictive coding network (L596–617):
  - **Area 1:** `1024` L4 E units ($32 \times 32$ grayscale CIFAR-10 pixels), plus `2 x 1024` L2/3 microcircuits (`PE+` and `PE-`), each containing 4 rate units (`E, PV, SST, VIP`) with within-circuit weights fixed at `±1` (L703–704).
  - **Area 2:** `784` each of L4 E, L4 PV, and L5 E.
  - **Inter-area plasticity (Eq. 2, L663–692):** symmetric shared `W` updated via Hebbian rule with `(r_{PE+} - r_{PE-}) * r_{Rep}` and learning rate $\gamma_w$.

## Combinatorial Microcircuit Search (Fig. 7, L618–643)

- `4 x 4` microcircuit connectivity over `(E, PV, SST, VIP)` (visually verified from `paper.pdf` p. 19, Fig. 7A): 7 fixed white entries (`E -> {E, PV, SST, VIP} = +1`, `PV -> E = -1`, `SST -> E = -1`, `VIP -> SST = -1`) and 9 variable red entries (`PV -> {PV, SST, VIP}`, `SST -> {PV, SST, VIP}`, `VIP -> {E, PV, VIP}`, giving `2^9 = 512` connectivity matrices).
- `2 x 4` external input pattern (visually verified from `paper.pdf` p. 19, Fig. 7B): 2 fixed white entries (`BU -> E = +1`, `TD -> VIP = +1`) and 6 variable red entries (`BU -> {PV, SST, VIP}`, `TD -> {E, PV, SST}`, giving `2^6 = 64` input patterns), for `512 x 64 = 32,768` combinations. Fig. 7C bar plots show `BU = TD -> ~0.0`, `BU > TD -> ~0.45–0.5`, `BU < TD -> ~0.5` (a.u.), without printing the exact test-input magnitudes or steady-state threshold.
- Evaluated across three scenarios: `BU = TD` (no prediction error, $r_E = 0$), `BU > TD` (negative PE), and `BU < TD` (positive PE), yielding `173` passing motifs (L639–640).

## Target Claims and Unknowns

| Target | Claim | Paper Value | Locator |
|---|---|---|---|
| Fig. 7C | Exhaustive search over `32,768` motif combinations | `173` passing combinations | L634–640 |
| Fig. 4C–D | Damped oscillations in Rep, PE+, PE- | `~6 Hz` at $\tau = 20\text{ ms}$ | L283–290 |
| Fig. 6 | Silencing classes & final reconstruction MSE / SSIM | Control `0.00538 / 0.923`, PV off `0.0132 / 0.847`, SST off `0.0711 / 0.521`, VIP off `0.223 / 0.311` | L344–373, L436–438 |
| Unknowns | Training $\gamma_w$, integration `dt`, initial `W`, exact Fig. 7 test input magnitudes, n images/seeds for Fig. 6 | **unknown** in main text (S1 Table / CoCoPC repo) | L753, L436–438 |
