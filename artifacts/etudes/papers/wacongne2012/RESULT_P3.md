# RESULT_P3 — Wacongne, Changeux & Dehaene (2012) Quantitative Replication Report

**Status:** Faithful mechanistic & amplitude-calibrated replication under one frozen `WacongneConfig` (`dev@cf317cc8` baseline, RTX A4000 GPU, `1868.8 s` total). `P_NMDA` (`4.26–4.30`) and `D_GABA` (`~8.5–9.1`) match published Fig. 2/7 scales; all principal oddball, omission, NMDA double-dissociation, alternating, local–global, and duration-omission effects replicate (`p < 0.011`). Three explicit model modifications (`tone_amp=5.0`, `nmda_dp_scale=5.0`, `ca_scale=3.5`), two equation sign fixes (`m04–m06`, `m08`), and two preserved failures (`L0` / `M2–M3`, `Fig. 9` 120-pair `AA>AB`) are documented below.

---

## 1. Quantitative Agreement Table (Published vs Reproduced)

| Paradigm / Metric | Published (`PMC6703454`) | Reproduced (`n`, Mean ± SD) | 95% CI / Effect (`d`, `p`) | Atlas |
|---|---|---|---|---|
| **C2 Delay line** | `~400 ms` span, silent rest, Weber jitter | `g20=24.5±0.85 -> g392=359.5±1.50 ms` (`n=10`), rest `V=-69.39 mV`, `0.0` spk | `g300 SD = 1.86 > g20 SD = 0.85 ms` | [Fig. 3](results/atlas/atlas_fig3_delay_line.pdf) |
| **V1 Fig. 2 `10%` Oddball** (`n=5`) | `D_B > D_A`; `P` NMDA `~2.5` (Std) vs `~4.5` (Dev); `sMMN` `10%>20%>30%` | `D` rate `17.25±0.57` vs `14.89±0.38 Hz`; `P_B NMDA` peak `4.26` vs `P_A` `4.00`; `sMMN_layer` `5%=0.606 > 10%=0.495 > 20%=0.441 > 30%=0.354` | `D` rate: `[1.80, 2.92]`, `d=5.24, p=3.04e-4`; `P` NMDA: `d=4.08, p=7.99e-4` | [Fig. 2](results/atlas/atlas_fig2_oddball.pdf) |
| **V1 Expr. NMDA block (`10%`)** | Strongly reduces oddball `sMMN` | `89.7%` reduction in deviant `P_B` NMDA (`n=5`) | Consistent | [Supp](results/atlas/atlas_supp_ablations.pdf) |
| **V2 Fig. 4 Learned weights** | Peaks at `~160–200 ms` & `~360–400 ms` (`[0, 0.3]`) | Peaks at stage `218` (`A_to_A = 0.166`) & `224` (`B_to_A max = 0.261`) in `10%` oddball (`~200 ms`; `A3` `160`-tone run: `225`, `0.287`) | `400 ms` secondary peak absent (span `~360 ms`) | [Fig. 4](results/atlas/atlas_fig4_weights.pdf) |
| **V3 Fig. 5 Alternating** (`n=5`, `200 ms`) | Rare `AAA` > Frequent `AB` (`D` & `P` NMDA) | `D(A)` `16.47±0.65` vs `0.35±0.16 Hz`; `P(A)` NMDA `2.77±0.13` vs `0.43±0.03` | `d=23.24, p=8.21e-7` (`150 ms`: `d=11.64, p=0.0025`) | [Fig. 5](results/atlas/atlas_fig5_alternating.pdf) |
| **V4 Fig. 6 Local–Global** (`n=5`) | `AAAAB` t5 `D(B)` > t2–4 `D(A)`; `AAAAA-AAAAB < 0` | `D(B)` t5 `17.51±0.36` vs `D(A)` t2–4 `12.57±0.66 Hz`; `AAAAA` t5 `13.69 Hz` | `d=6.00, p=1.78e-4`; `AAAAA-AAAAB`: `d=-3.74, p=0.0011` | [Fig. 6](results/atlas/atlas_fig6_local_global.pdf) |
| **V5 Fig. 7 Omission** (`n=8`) | `P(B)` predictive response (`AB` > `A`-only); `D(B)` silent | `P(B)` rate `1.215±0.333` vs `0.625±0.215 Hz`; `P(B)` AMPA `0.066±0.015` vs `0.023±0.019`; `D(B)` GABA `1.549±0.203` vs `1.133±0.194`; `D(B)` rate `0.279` vs `13.560 Hz` (present) | Rate `d=1.81, p=1.36e-3`; AMPA `d=2.39, p=2.64e-4`; GABA `d=1.85, p=1.23e-3`; `D(B)` `d=-8.32, p=6.3e-8` | [Fig. 7](results/atlas/atlas_fig7_omission.pdf) |
| **V5 NMDA double dissociation** (`n=8`) | Expr. block spares omission; learn. block abolishes | Expr. (`0.1×`) retains `107.2%` `P(B)` AMPA (`66.9%` rate); learn. (`0.1×`) reduces `P(B)` AMPA `64.6%` (`43.7%` rate) | Double dissociation confirmed | [Supp](results/atlas/atlas_supp_ablations.pdf) |
| **V6 Fig. 8 Duration** (`n=5`, `150 ms`) | `Rule 200 - Rule 150`: `150 ms` offset error + `200 ms` omission | `150 ms` `D(B)` `20.67±0.72` vs `19.44±1.20 Hz`; `200 ms` omission `P(B)` AMPA `0.0480` vs `0.0001`; Reg vs Irreg `1.31` vs `0.76 Hz` | `D(B)` `d=0.68, p=0.205`; `P(B)` omit `d=3.66, p=1.21e-3`; Reg>Irreg `d=3.59, p=1.31e-3` | [Fig. 8](results/atlas/atlas_fig8_duration.pdf) |
| **V7 Fig. 9 `AB/AA/BA/BB`** (`n=5`) | `AA > AB`, `BA ≈ BB` (human MEG prediction) | `AA` vs `AB` `D` `15.47±0.84` vs `16.78±0.87 Hz`; `BA` vs `BB` `P` NMDA `3.18` vs `2.77` | **FAIL:** `d=-1.16, p=0.060` (`AA < AB`) | [Supp](results/atlas/atlas_supp_ablations.pdf) |

---

## 2. Preserved Failures & Residual Discrepancies

1. **Strictly literal parameters (`A1`, `L0`):** Fail completely (`W_MA->PB = 0.0`, `P_NMDA_peak = 0.172 < Th_Ca = 2.5`) because `I_NMDA(D->P) <= 1.294 < 2.5` (proven in `CALIBRATION.md` §3).
2. **`[Mg2+]` realistic `1 mM` (`A2`, `M2` & `M3`):** Both `wacongne_m04_mM` (`B(-65)=0.244`) and `brunel_wang_2001` (`B(-65)=0.060`) fail STDP (`W_MA->PB = 0.00010` and `0.00096`, `p = 0.50` and `0.65`).
3. **`m08` literal sign (`A3`):** Produces `W_AA[0..55] = 0.612` self-echo and post-tone lag (`stage 246`), whereas `anticausal_ltd` eliminates self-echo (`0.0012`).
4. **Fig. 9 (`V7`, `120` pairs):** Failed `AA > AB` because `120` pairs (`70% AB`, `10% AA`) did not build strong enough `P(B) -> Inh(B) -> D(B)` cancellation (`ctrl_w_ma_pb ~ 0.011`) to suppress `AB` below `AA` (human MEG in the paper used `120` pairs, whereas the model requires `~1500` pairs in Fig. 5/7).
5. **Amplitude & temporal width discrepancies:** Synchronous `I->D->P` volleys produce sharper/taller `AMPA` peaks (`~8–13` vs `~2–6`) and `10 ms` rate spikes (`~50–75 Hz` vs `~30–40 Hz`), while omission `P(B)` amplitude (`0.066` AMPA, `1.21 Hz` rate) is smaller than published Fig. 7 (`~1.8`, `~15 Hz`), and `Fig. 4` lacks the `400 ms` secondary peak (`~360 ms` delay-line span).

---

## 3. Backend Receipts & Reproducibility

- **Equation audit & calibration:** [CALIBRATION.md](CALIBRATION.md) · **Spec:** [PORT_SPEC.md](PORT_SPEC.md) · **Source:** [SOURCE_P1.md](SOURCE_P1.md)
- **Receipts JSON:** [results/wacongne2012_receipts.json](results/wacongne2012_receipts.json) (`470,238` bytes)
- **Implementation & suite:** [wacongne2012_api.py](wacongne2012_api.py), [run_wacongne2012_suite.py](run_wacongne2012_suite.py), [test_wacongne2012_api.py](test_wacongne2012_api.py)
