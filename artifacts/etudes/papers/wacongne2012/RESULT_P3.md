# RESULT_P3 — Wacongne, Changeux & Dehaene (2012) Quantitative Replication Report

> [!WARNING] Historical Supersession — Fig. 5 Alternating-Tone Indexing (`alt_idx`)
> The historical Fig. 5 `V3` row (`16.47±0.65 vs 0.35±0.16 Hz`, `d=23.24, p=8.21e-7`) and the `1500`-pair Fig. 5 entry (`d=31.43, p=2.46e-7`) recorded from `e228ffe1` in `wacongne2012_receipts.json` and `wacongne2012_full1to1_receipts.json` sampled odd-index tone `B` instead of even-index tone `A` in `...B-A-B...`. Those `e228ffe1` Fig. 5 values are **explicitly superseded** by the `620564a9` even-index `alt_idx` correction (`M1` in §6: `P(A)` NMDA `d=1.32, p=0.0414`, `D(A)` rate `d=0.98, p=0.093`; `C_canon_B` in §7: `P(A)` NMDA `d=1.36, p=0.0382`, `D(A)` rate `d=1.23, p=0.0513`; and prospective `P6` `WAC-V3-ALT` `not reproduced` in [RESULT_P6.md](RESULT_P6.md) and [LEDGER.md](LEDGER.md)). Historical numbers are preserved below verbatim for provenance.

**Status:** Faithful mechanistic & amplitude-calibrated replication under one frozen `WacongneConfig` (`dev@cf317cc8` baseline, RTX A4000 GPU, `1868.8 s` total). `P_NMDA` (`4.26–4.30`) and `D_GABA` (`~8.5–9.1`) match published Fig. 2/7 scales; oddball, omission, NMDA double-dissociation, local–global, and duration-omission effects replicate (`p < 0.011` for those paradigms), while historical Fig. 5 (`V3` alternating) in Table 1 is **explicitly superseded** by the `620564a9` even-index `alt_idx` audit (§6 `M1`, §7 `C_canon_B` honest partial, and prospective `P6` `WAC-V3-ALT` `not reproduced` in [RESULT_P6.md](RESULT_P6.md)). Three explicit model modifications (`tone_amp=5.0`, `nmda_dp_scale=5.0`, `ca_scale=3.5`), two equation sign fixes (`m04–m06`, `m08`), and two preserved failures (`L0` / `M2–M3`, `Fig. 9` 120-pair `AA>AB`) are documented below.

---

## 1. Quantitative Agreement Table (Published vs Reproduced)

| Paradigm / Metric | Published (`PMC6703454`) | Reproduced (`n`, Mean ± SD) | 95% CI / Effect (`d`, `p`) | Atlas |
|---|---|---|---|---|
| **C2 Delay line** | `~400 ms` span, silent rest, Weber jitter | `g20=24.5±0.85 -> g392=359.5±1.50 ms` (`n=10`), rest `V=-69.39 mV`, `0.0` spk | `g300 SD = 1.86 > g20 SD = 0.85 ms` | [Fig. 3](results/atlas/atlas_fig3_delay_line.pdf) |
| **V1 Fig. 2 `10%` Oddball** (`n=5`) | `D_B > D_A`; `P` NMDA `~2.5` (Std) vs `~4.5` (Dev); `sMMN` `10%>20%>30%` | `D` rate `17.25±0.57` vs `14.89±0.38 Hz`; `P_B NMDA` peak `4.26` vs `P_A` `4.00`; `sMMN_layer` `5%=0.606 > 10%=0.495 > 20%=0.441 > 30%=0.354` | `D` rate: `[1.80, 2.92]`, `d=5.24, p=3.04e-4`; `P` NMDA: `d=4.08, p=7.99e-4` | [Fig. 2](results/atlas/atlas_fig2_oddball.pdf) |
| **V1 Expr. NMDA block (`10%`)** | Strongly reduces oddball `sMMN` | `89.7%` reduction in deviant `P_B` NMDA (`n=5`) | Consistent | [Supp](results/atlas/atlas_supp_ablations.pdf) |
| **V2 Fig. 4 Learned weights** | Peaks at `~160–200 ms` & `~360–400 ms` (`[0, 0.3]`) | Peaks at stage `218` (`A_to_A = 0.166`) & `224` (`B_to_A max = 0.261`) in `10%` oddball (`~200 ms`; `A3` `160`-tone run: `225`, `0.287`) | `400 ms` secondary peak absent (span `~360 ms`) | [Fig. 4](results/atlas/atlas_fig4_weights.pdf) |
| **V3 Fig. 5 Alternating** (`n=5`, `200 ms`) †[superseded by `620564a9`] | Rare `AAA` > Frequent `AB` (`D` & `P` NMDA) | `D(A)` `16.47±0.65` vs `0.35±0.16 Hz`; `P(A)` NMDA `2.77±0.13` vs `0.43±0.03` | `d=23.24, p=8.21e-7` (`150 ms`: `d=11.64, p=0.0025`) †[odd-index `e228ffe1` artifact; see §6 `M1`, §7, `RESULT_P6.md`] | [Fig. 5](results/atlas/atlas_fig5_alternating.pdf) |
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

## 3. Mechanistic Diagnostics (`D1–D5`, Frozen Baseline, `4502.2 s`)

Targeted interventions under the frozen `WacongneConfig` (no per-paradigm retuning) resolve all five mechanistic questions ([Atlas Fig.](results/atlas/atlas_supp_mechanistic_diagnostics.pdf)):

| Diagnostic | Question & Intervention | Quantitative Outcome | Mechanistic Conclusion |
|---|---|---|---|
| **D1 Scaling identifiability** | Iso-product ridge `dp*ca = 17.5` + off-product `(6.0, 3.5)`, `(5.0, 4.2)` (`n=3`) | `J_learn` $\kappa = 33.95$; `J_joint` (`[P_NMDA_peak, W_MA->PB]`) $\kappa = 7.08$ (`P_NMDA`: `0.935 -> 4.216 -> 7.900`) | Learning alone is collinear; `P_NMDA` uniquely identifies `nmda_dp_scale` |
| **D2 Physiological $\mathrm{Mg}^{2+}$** | Active-state `g_NMDA` compensation `k_comp = 4.265` (`M2`), `20.365` (`M3`) (`n=3`) | `M2`: Fig. 7 `d=3.70, p=0.0235`, expr `103.6%`, learn `-83.5%`, oddball `d=3.80`; `M3`: Fig. 7 `d=3.07, p=0.0336`, oddball `d=0.58` | Double dissociation survives realistic `1 mM` $\mathrm{Mg}^{2+}$ with `g_NMDA` scaling |
| **D3 `540`-neuron delay line** | Extend `n_mem_groups = 135` (`540` E, `501.0 ms` at `g532`, `rest_spk = 0.0`, `n=5`) | `W_AA` `400 ms` peak `0.1155` vs trough `0.0` (`d=4.70, p=4.64e-4`); `W_BA` `0.1548` vs `0.00034` (`d=3.25, p=1.91e-3`) | Missing `400 ms` peak was solely due to `360 ms` delay-line truncation |
| **D4 Fig. 9 reversal** | `arm0` (`noPl, zero_W`) through `arm5` (`pretrain600+120`) (`n=5`) | `arm0` already `AA < AB` (`-2.108 Hz, d=-2.01, p=0.0109`; `D_GABA` `+0.545`); `arm4` (`600p`): `-1.374 Hz, p=0.020`; `arm5`: `-0.976 Hz, p=0.113` | Residual same-column `Inh(A)->D(A)` GABA + `u` adaptation drives reversal |
| **D5 Generalization** | Untrained SOAs (`100–400 ms`), `AAB` triplet, `P(B\|A) in {0.2, 0.5, 0.8}` (`n=3`) | `G1`: stage `110..334` (`slope=1.106, R^2=0.999`), fails at `400 ms` (`W=0.0033`); `G2`: `AAA>AAB` `d=4.84, p=0.0139`, omit `d=0.76, p=0.319`; `G3`: `W_pk = 0.000 -> 0.058 -> 0.221` | Temporal-basis STDP generalizes across SOAs (`<=300 ms`) & `P(B\|A)` without retuning |

---

## 4. Priority 6 — Transferable Mechanisms for JaxFNE-Research / Omission

1. **Learning–expression synaptic separation:** NMDA drives associative STDP acquisition (`M -> P`), while AMPA expresses predictive cancellation (`P -> Inh -> D`); blocking NMDA during testing spares omission (`107.2%`) while abolishing oddball `P` NMDA (`-89.7%`).
2. **Delay-line temporal horizon:** A `100`-group synfire chain supports predictive timing up to `~300–350 ms` (`R^2 = 0.999`) and fails sharply at `400 ms`; modeling multi-interval `400 ms+` omission paradigms requires `n_mem_groups >= 135`.
3. **Adaptation–prediction competition (Fig. 9 diagnostic):** Post-stimulus `Inh -> D` GABA (`+0.545`) and spike-frequency adaptation bias repeated stimuli (`AA < AB`) unless predictive `M -> P -> Inh -> D` weights exceed the local adaptation floor.

---

## 5. Backend Receipts & Reproducibility

- **Equation audit & calibration:** [CALIBRATION.md](CALIBRATION.md) · **Spec:** [PORT_SPEC.md](PORT_SPEC.md) · **Source:** [SOURCE_P1.md](SOURCE_P1.md)
- **Receipts JSON:** [results/wacongne2012_receipts.json](results/wacongne2012_receipts.json) (`470,238` bytes) · **Diagnostics JSON:** [results/wacongne2012_mechanistic_diagnostics.json](results/wacongne2012_mechanistic_diagnostics.json) (`53,680` bytes) · **Full 1:1 JSON:** [results/wacongne2012_full1to1_receipts.json](results/wacongne2012_full1to1_receipts.json) (`12,204` bytes, `4839.1 s` GPU: `2000`-tone oddball `sMMN` `0.551 > 0.484 > 0.374` with `400 ms` Fig. 4 peak `0.1604`, `d=4.08, p=8.04e-4` at `N_TOTAL=1320`; `1500`-pair Fig. 7 omission `AMPA d=5.32, p=2.87e-4`, expr `102.5%` vs learn `-69.8%`, residual `0.0717` amplitude; `1500`-pair Fig. 5 `d=31.43, p=2.46e-7` †[superseded by `620564a9` even-index `alt_idx`; see §6 `M1`, `RESULT_P6.md`]; `1500`-pair Fig. 9 `AA<AB` `d=-1.11, p=0.0687`)
- **Diagnostics Atlas:** [results/atlas/atlas_supp_mechanistic_diagnostics.pdf](results/atlas/atlas_supp_mechanistic_diagnostics.pdf) · **Dashboard Notebook:** [results/wacongne2012_replication.ipynb](results/wacongne2012_replication.ipynb)
- **Implementation & suite:** [wacongne2012_api.py](wacongne2012_api.py), [run_wacongne2012_suite.py](run_wacongne2012_suite.py), [test_wacongne2012_api.py](test_wacongne2012_api.py)

---

## 6. Distinct Lineages & Resolution Summary (`results/wacongne2012_lineage_investigation.json`, `2424.3 s`)

1. **Literal (`L0`) vs Near-Literal Calcium (`L1`):** Strictly literal `L0` fails (`W_MA->PB = 0.0`, `P_NMDA = 0.970 < 2.5`). Under `nmda_dp_scale = 5.0` and `ca_scale = 1.0`, instantaneous `I_Ca = I_NMDA` fails even down to `c_d = 20.0` (`W_MA->PB = 1.91e-4`), and `literal_sym` produces `W_AA_echo55 = 0.189` self-echo. Introducing physiological postsynaptic calcium integration (`ca_tau_ms = 20.0 ms`) at **`ca_scale = 1.0`** restores causal STDP (`W_MA->PB = 0.539`) and Fig. 7 omission (`d = 6.62, p = 0.0075`, `n=3`) without `ca_scale > 1`.
2. **Corrected Fig. 5 (`M1`):** Fixing the odd-index `alt_idx` bug (previously sampling tone `B` instead of tone `A` in `...B-A-B...`) yields a modest positive `AAA > AB` contrast at `ISI = 200 ms` (`1000` tones, `w_M_chain = 4.5`: `P(A)` NMDA `d = 1.32, p = 0.0414`; `D(A)` rate `d = 0.98, p = 0.093`) rather than the inflated `d > 23` artifact.
3. **Fig. 9 Resolution (`M2`):** After `1500`-pair `AB` pretraining (`w_M_chain = 4.5`, full-profile `W_MA->PB = 0.255` at stage `177.8`), doubling `M -> P` readout efficacy (`w_mp_readout_scale = 2.0`) overcomes column `A`'s local GABA/adaptation floor to produce **`AA > AB` (`+7.36 Hz, d = 4.03, p = 8.38e-4`)** while preserving Fig. 7 omission (`d = 2.64, p = 0.0448`, `97.9%` expr / `-71.9%` learn).

---

## 7. Single Frozen Canonical Configuration Audit (`results/wacongne2012_canonical_single_config.json`, `3373.4 s`)

Evaluating **one single frozen configuration** (`C_canon_B_ca35_inst`: `N_TOTAL = 1,320`, `w_M_chain = 4.5`, `ca_scale = 3.5`, `ca_tau_ms = 0.0`, `w_mp_readout_scale = 2.0`, executed on `_temp_v0515_revise` over `82e7644f`) across all 8 paradigms (`n=5` seeds, no cross-lineage aggregation, `L0` literal failure preserved; Figs. 2, 7, 9 `calibrated/pilot-overlapping` with `0..2` pilot seed overlap and prior `w_M_chain`/`w_mp_readout_scale` calibration; Figs. 3, 4, 5, 6, 8 `out-of-pilot evaluation`):
- **Full PASS (6/8 paradigms):** Fig. 3 delay line (`g392 = 449.50 ms`), Fig. 2 oddball (`10%` `D` `d = 6.71, p = 1.15e-4`; monotonic `sMMN_layer` `0.653 > 0.631 > 0.517 > 0.404`), Fig. 4 learned weight peak (`0.155` at stage `179`), Fig. 6 local–global (`d = 4.07, p = 8.06e-4`; `AAAAA - AAAAB` `d = -2.61, p = 0.0043`), Fig. 7 omission (`PB` AMPA `d = 3.33, p = 0.0017`; double dissociation `98.7%` vs `-71.6%`), and Fig. 9 (`AA > AB`: `+2.24 Hz, d = 1.35, p = 0.0389`, `BA ≈ BB` `p = 0.283`).
- **Honest PARTIAL (2/8 paradigms):** Fig. 5 corrected even-index alternating (`P_A` NMDA `d = 1.36, p = 0.0382`; `D_A` rate `+1.38 Hz, d = 1.23, p = 0.0513`) and Fig. 8 duration (`200 ms` omit `d = 3.68, p = 0.0012`; Reg>Irreg `d = 2.69, p = 0.0038`; `150 ms` `DB` positive trend `d = 0.95, p = 0.101`).
- **Preserved negative results:** Literal `L0` fails (`W_MA->PB = 0.0`), and `C_canon_A` (`ca_scale=1.0, ca_tau_ms=20.0`) failed the pilot Fig. 2 oddball (`d = -0.042`).
