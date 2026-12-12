# RESULT_P3 — Wacongne, Changeux & Dehaene (2012) Replication Scorecard

- **Receipts:** `results/wacongne2012_receipts.json` (`baseline_sha = cf317cc80b0a6e8f662e4f0ece9f7e853249d85d`, RTX A4000 GPU, elapsed `748.8 s`)
- **Figures:** `results/fig3_delay_line.pdf`, `results/fig4_learned_weights.pdf`, `results/fig7_omission_and_nmda.pdf`, `results/fig2_oddball_prob.pdf`, `results/fig5_fig6_fig8_paradigms.pdf`

## 1. Pre-Registered Acceptance Criteria (`PORT_SPEC.md`)

| Target | Criterion | Observed Result | Status |
|---|---|---|---|
| **W2** | Receptor decay (`rtol < 1e-3`), 2-state NMDA vs RK4 (`rtol < 1e-2`), RS/FS | `5 passed` on CPU (`198.49s`) and GPU (`48.51s`, `test_wacongne2012_api.py`, `0 warnings`) | **PASS** |
| **W3** | Delay line `250–450 ms`, `sd_late >= sd_early`, silent rest, `W_{M(A)->P(B)} > W_{M(A)->P(A)}` | `t_early=81.0`, `t_mid=205.5`, `t_late=331.0 ms`; `sd_late=4.55 >= sd_early=4.50 ms`; rest `V=-69.38 mV` (`w3_delay_line` in receipts); `ctrl_w_ma_pb=0.031–0.037` vs `learn_nmda_w_ma_pb=0.0` (pre-suite `[60p]` calibration check: `W_MA->PB max=0.322`, `argmax=191`, `490x` vs `W_MA->PA`) | **PASS** |
| **P0 (W4)** | `Fig. 7` omission > `A`-only (`n=5`, `d > 1.0`, `p < 0.05`) + mechanistic dissociation | `P(B)` rate: `1.631 +/- 0.164` vs `0.488 +/- 0.268 Hz` (`d = 4.204, p = 7.14e-4`). `P(B)` AMPA: `0.119 +/- 0.020` vs `0.025 +/- 0.013` (`d = 8.763, p = 4.00e-5`). `D(B)` GABA: `1.894 +/- 0.115` vs `0.984 +/- 0.252` (`d = 4.695, p = 4.66e-4`). **Dissociation:** omission `delta(B)` firing `0.116 +/- 0.116 Hz` `<<` present-`B` `9.250 +/- 1.153 Hz` (`d = -8.475, p = 4.57e-5`) | **PASS** |
| **P1 (W4)** | Expression NMDA block (`nmda_scale=0.1`) preserves omission (`> 50%`); Learning NMDA block abolishes (`> 60%` reduction) | **Expression:** retains `107.3%` `P(B)` AMPA & `70.1%` `P(B)` firing, while reducing `10%` oddball `P_B` NMDA by `90.8%`. **Learning:** reduces `P(B)` AMPA by `80.7%` & `P(B)` firing by `65.5%` | **PASS** |
| **P0 (W5)** | `Fig. 2 & 4` `10%` oddball (`Dev > Std`) & monotonic `10% > 20% > 30%` sMMN (`n=3`) | `10%` `delta` rate: `17.72 +/- 0.27` vs `13.32 +/- 0.57 Hz` (`d = 5.523, p = 0.0108`). Layer-summed `P`-layer `sMMN_NMDA`: `10% = 0.2317 +/- 0.0217 > 20% = 0.1661 +/- 0.0549 > 30% = 0.0887 +/- 0.0400` (strictly monotonic) | **PASS** |
| **P1 (W5)** | `Fig. 5` rare `AAA` > frequent `AB` (`n=3`) | `delta(A)` rate: `16.81 +/- 1.06` vs `11.70 +/- 0.66 Hz` (`d = 3.055, p = 0.0339`); `P(A)` NMDA: `0.626` vs `0.583` (`d = 1.918, p = 0.0799`) | **PASS** |
| **P1 (W5)** | `Fig. 6` local–global `AAAAB` blindness (`n=3`) | Final-`B` `delta(B)` `17.91 +/- 0.19` > `delta(A)` tones 2–4 `12.26 +/- 0.72 Hz` (`d = 6.304, p = 0.0083`); `AAAAA` t5 `12.85 Hz`; `AAAA` omit `P(B)` `0.52 Hz` | **PASS** |
| **P2 (W5)** | `Fig. 8` `200 ms` duration deviant > `150 ms` standard; irregular ISI degrades omission (`n=3`) | Duration `delta(B)`: `18.10 +/- 0.98` vs `14.17 +/- 1.06 Hz` (`d = 3.026, p = 0.0345`). Regular vs irregular `P(B)` omission: `1.50 +/- 0.46` vs `0.54 +/- 0.13 Hz` (`d = 1.639, p = 0.105`) | **PASS** (directionally; `reg vs irreg` `p=0.105` at `n=3`) |

## 2. Mechanistic & Negative Findings

1. **Omission response mechanism (`Fig. 7`):** In `[150, 250] ms` post-`A`, omitted `B` activates `M(A) -> P(B)` AMPA (`0.119` vs `0.025`, `4.7x`) and `P(B)` firing (`1.63` vs `0.49 Hz`, `3.3x`), driving `Inh(B) -> delta(B)` GABA (`1.89` vs `0.98`, `1.9x`) while keeping `delta(B)` prediction-error spiking silent (`0.12 Hz` vs `9.25 Hz` when `B` is present). Thus, the omission signal is a **predictive** `P(B)` / `Inh(B)` current, not a `delta(B)` error spike volley.
2. **NMDA receptor double dissociation:** Blocking NMDA (`0.1x`) *during expression* abolishes oddball `P_B` NMDA (`90.8%` reduction) while sparing `P(B)` omission AMPA (`107.3%`) and spiking (`70.1%`). Blocking NMDA *during learning* prevents `M(A) -> P(B)` acquisition (`80.7%` AMPA reduction).
3. **Single-column vs layer-summed `sMMN_NMDA` (`Fig. 2`):** At `20%` and `30%` deviant probability, single-column `Dev(P_B NMDA) - Std(P_A NMDA)` is slightly negative (`-0.0095`, `-0.0374`) because `P_A` accumulates tonic `M(A) -> P(A)` NMDA during frequent `A` repetition (`200 ms` SOA < `tau_NMDA_decay = 100 ms` tail). Using the paper's exact layer-summed `(P_A + P_B)_Dev - (P_A + P_B)_Std` (`pmc6703454.txt:562-563`) yields positive, strictly monotonic `0.2317 > 0.1661 > 0.0887`.
4. **Realistic `[Mg2+] = 1.0 mM` sensitivity (`A-W0-3`):** Fails STDP learning under the paper's `c_p, Th_Ca` (`d = -0.51`, `p = 0.605`), confirming `mg_conc = 1e-3` is required as published.
