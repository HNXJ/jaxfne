# CALIBRATION — Equation Audit & Calibration (`C1–C3`) vs Validation (`V1–V7`)

- **Baseline SHA:** `cf317cc80b0a6e8f662e4f0ece9f7e853249d85d`
- **Source:** `PMC6703454` (*J. Neurosci.* 32(11):3665–3678)

## 1. Line-by-Line Equation, Parameter, Unit, and Initial-Condition Reconciliation

| Component | Original Paper (`PMC6703454`) | Implementation (`wacongne2012_api.py`) | Status & Notes |
|---|---|---|---|
| **Neuron ODE (`m01`)** | $dv/dt = 0.04v^2 + 5v + 140 - u + I_{\mathrm{syn}}$, $du/dt = a(bv - u)$ | `izhikevich_step` (2 × `0.25 ms` semi-implicit substeps, `denom = 1 + h * G_syn`) | **Exact ODE**; semi-implicit `G_syn` denominator prevents GABA `w_IE=22` Euler overshoot |
| **Reset (`m02`)** | If $v \ge 30\,\mathrm{mV}$: $v \leftarrow c$, $u \leftarrow u + d$ | `v = jnp.where(spk, c, v)`, `u = jnp.where(spk, u + d, u)` | **Exact** |
| **RS / FS params** | RS: $a=0.02, b=0.2+0.04r^2, c=-65+10r^2, d=8-2r^2$; FS: $a=0.06+0.04r^2, b=0.2, c=-65, d=2$ | `build_network` (`r2 = rng.random(N_TOTAL)**2`) | **Exact** |
| **Initial state** | Implicit resting state | `v0 = -65.0`, `u0 = b * v0`, `s_ampa = s_gaba = x_nmda = s_nmda = 0` | **Explicitly documented** |
| **Total current (`m03`)** | $I_{\mathrm{syn}} = I_{\mathrm{AMPA}} + I_{\mathrm{NMDA}} + I_{\mathrm{GABA}} + I_{\mathrm{ext}}$ | `I_syn = I_AMPA + I_NMDA + I_GABA + noise + I_tone` | **Exact** |
| **Receptor currents (`m04`)** | Printed $g(v - V_{\mathrm{rev}})$ (sign typo -> hyperpolarizing) | Corrected to $g(V_{\mathrm{rev}} - v)$ (`V_E=40, V_I=-80, g_AMPA=7.5e-3, g_NMDA=2e-3, g_GABA=7.5e-3`) | **Sign fix (`A-W0-1`)**; `g_*` literal |
| **AMPA / GABA (`m05`)** | Printed $+s/\tau$ (sign typo -> blow-up), $\tau_{\mathrm{AMPA}}=2, \tau_{\mathrm{GABA}}=10\,\mathrm{ms}$ | Corrected to $-s/\tau$ exact exponential decay + spike impulse | **Sign fix (`A-W0-1`)** |
| **2-state NMDA (`m06`)** | Printed $+x/\tau_{\mathrm{rise}}, +s/\tau_{\mathrm{decay}}$, $\alpha=0.5\,\mathrm{ms}^{-1}, \tau_{\mathrm{rise}}=2, \tau_{\mathrm{decay}}=100\,\mathrm{ms}$ | Corrected to $-x/\tau_{\mathrm{rise}}$ exact + RK2 midpoint $-s/\tau_{\mathrm{decay}} + \alpha x(1-s)$ clipped `[0, 1]` | **Sign fix (`A-W0-1`)** |
| **Weight distribution** | Gaussian, "variance of 20% of the mean" | `scale = 0.20 * mean`, clamped `>= 0` (CV `0.20` vs `sqrt(0.20)=0.447` ambiguity noted) | **Minor convention choice** |
| **Noise & tone drive** | Noise variance `2.5 (I), 2.0 (P, delta), 3.8 (Inh)`; tone `+1.9` for `10 ms` | `noise_is_variance=False` (`sigma=[2.5, 2.0, 2.0, 3.8]/sqrt(dt)`), `tone_amp=5.0` | **Modified (`A-W0-5`)**; literal `L0` fails (`A1`) |
| **STDP (`m07`–`m09`)** | $c_p=60, \tau_p=30\,\mathrm{ms}, c_d=100, \mathit{Th}=2.5$; `m07`–`m08` print $\exp(+(t-t_{\mathrm{spk}})/\tau_p)$; `m08` omits minus sign | Corrected to $\exp(-|\Delta t|/\tau_p)$ + anticausal LTD (`m08_mode="anticausal_ltd"`), `lr_scale=2.5e-4`, `w_max=1.0`, `ca_scale=3.5` | **Sign fix (`A-W0-1`) + Mod (`A-W0-4, A-W0-7`)** |

## 2. Explicit Resolution of the $[\mathrm{Mg}^{2+}]$ Convention (`A-W0-3`)

Physically, $10^{-3}\,\mathrm{M} \equiv 1\,\mathrm{mM}$ (identical physical concentration). The discrepancy arises solely from **which numerical value is inserted into which $\mathrm{Mg}^{2+}$-block formula**:

| Label | Formula | $B(-65\,\mathrm{mV})$ | $B(-50\,\mathrm{mV})$ | $B(-20\,\mathrm{mV})$ | Empirical Result (`A2`, `n=3`) |
|---|---|---|---|---|---|
| **`M1` (`wacongne_literal_m04`)** | $\frac{1}{1 + 10^{-3}\exp(-0.062 v / 3.57)}$ | `0.99692` | `0.99762` | `0.99859` | **Works:** `P_NMDA_peak=4.303`, `W_MA->PB=0.0109`, `Fig. 7` `d=9.38, p=0.0038` |
| **`M2` (`wacongne_m04_mM`)** | $\frac{1}{1 + 1.0\exp(-0.062 v / 3.57)}$ | `0.24437` | `0.29560` | `0.41403` | **Fails STDP:** `W_MA->PB=0.00010`, `Fig. 7` `d=0.47, p=0.499` |
| **`M3` (`brunel_wang_2001`)** | $\frac{1}{1 + (1.0/3.57)\exp(-0.062 v)}$ | `0.05967` | `0.13854` | `0.50814` | **Fails STDP:** `W_MA->PB=0.00096`, `Fig. 7` `d=0.30, p=0.652` |

`PMC6703454` wrote Brunel & Wang's `3.57` denominator inside the exponent (`-0.062 v / 3.57`) and inserted `[Mg2+] = 10^-3` into `m04`, making `B(v) ≈ 0.997` (unblocked). Under true `1 mM` Jahr–Stevens / Brunel–Wang blocking (`M3`), `B(-65) = 0.0597` suppresses `I_NMDA` ~16.7×, abolishing learning under the paper's `c_p, Th_Ca, c_d` constants.

## 3. Mathematical Bound on `I_NMDA(D -> P)` and Classification of `nmda_dp_scale` & `ca_scale`

Under strictly literal `g_NMDA = 2e-3`, `w_EE = 1.4`, `nmda_ampa_ratio = 0.2`, `N_SUB = 40`, `p_delta_to_P = 0.55` ($22$ expected synapses), `V_E = 40`, `v = -65`, and saturated gating $s_j^{\mathrm{NMDA}} \le 1$:

$$I_{\mathrm{NMDA}}^{\max}(D \to P) = 2\times 10^{-3} \times (40 - (-65)) \times 22 \times (0.2 \times 1.4) \times 1.0 = 1.2936 < \mathit{Th}_{\mathrm{Ca}} = 2.5.$$

Even with `100%` NMDA saturation on every `D -> P` synapse, `I_NMDA` cannot cross `Th_Ca = 2.5`. Empirically, strictly literal `L0` (`A1`) yields `P_NMDA_peak = 0.172` (with `noise_is_variance=True, tone_amp=1.9`) or `0.985` (with `tone_amp=5.0`), and `W_MA->PB = 0.0`.
- **Derived `D -> P` NMDA hypothesis (`nmda_dp_scale = 5.0`):** Matches published Fig. 2/7 `I_NMDA(P)` peaks (`4.303`, `4.26` in Fig. 2 deviant).
- **Explicit model modifications:** Neither `nmda_dp_scale = 5.0` nor `ca_scale = 3.5` is derivable from the printed `m07`–`m09` constants alone: even at `I_NMDA = 4.303`, `pre_tr * c_p * (4.303 - 2.5) ≈ 70.3 < c_d = 100`. Both are explicit modifications required to sustain causal STDP against `-c_d = -100`.

## 4. Anticausal LTD Verification (`m08`, Ablation `A3`)

In `A3` (`n=3`, `10%` oddball):
- `literal_sym` (`+drive_ca * post_tr - c_d`): induces `W_AA_echo55_max = 0.6122` self-echo and post-tone lag (`stage 246`).
- `anticausal_ltd` (`-max(drive_ca, 0) * post_tr - c_d`): eliminates self-echo (`0.0012`), stabilizes `W_BA_peak = 0.2871` at `stage 225` (`~200 ms`), and gives `sMMN_layer_10pct = 0.540`.
- `causal_only` (`-c_d` only): `W_AA_echo55_max = 0.0714`, `W_BA_peak = 0.3116`.

## 5. Strict Separation of Calibration (`C1–C3`) vs Validation (`V1–V7`)

| Phase | Target | Calibrated / Frozen Outcome |
|---|---|---|
| **`C1` Single-tone baseline & volley** | Spontaneous rest (`I,D,P ~1–3 Hz`, `Inh` tonic `|I_GABA|` on `D`) + tone-evoked `P_NMDA ~ 4.3` | `noise_is_variance=False, tone_amp=5.0, nmda_dp_scale=5.0`: `P_NMDA_peak = 4.303`, `D_NMDA_peak = 1.469`, `D_GABA_rest = 0.418`, `D_GABA_peak = 7.587`, `P_A_post_mean = 2.92 Hz` |
| **`C2` Delay-line span & Weber jitter** | `400 E + 100 I` (`100 × (4E+1I)`) AMPA-only synfire wave (`n=10` trials) | `w_M_chain=5.5, w_M_inh_E=5.0, w_M_inh_I=22.0, noise_var_M=0.45`: `rest_spk = 0.0`, `rest_V = -69.39 mV`; latencies `g20=24.5±0.85 -> g392=359.5±1.50 ms` |
| **`C3` STDP latency & stability** | `A -> B (150 ms)` `25p` & `60p` learning without saturation | `ca_scale=3.5, lr_scale=2.5e-4, w_max=1.0, m08_mode="anticausal_ltd"`: causal `W_MA->PB` stabilizes in `[0.20, 0.40]` near `~150 ms`; `W_MA->PA < 1e-3` |
| **`V1–V7` Validation** | `Figs. 2–9` (`n=5–8` seeds) | Executed under **frozen** `WacongneConfig` with zero per-paradigm retuning |

## 6. Protocol & Discrepancy Notes

1. **Alternating `ISI` (`Fig. 5`):** `Methods` (`pmc6703454.txt:386`) states `ISI = 200 ms` (matching Fig. 5's `0.10 s` / `0.30 s` dashed markers); `Results` (`line 705`) states `150 ms`. Both are run (`n=5` at `200 ms`, `n=3` at `150 ms`).
2. **Trial-count scaling:** `Fig. 7` (`60` train + `80` test pairs vs `1500` pairs), `Fig. 2/4` (`240` tones vs `2000`), `Fig. 5` (`240` tones vs `1500` pairs), `Fig. 6` (`20 + 100` exact paper count), `Fig. 8` (`120` trials), `Fig. 9` (`20 + 100` pairs, `1200 ms` inter-pair vs `10–20 s` MEG inter-pair).

## 7. Three-Dimension Qualification Matrix (`D1` & `D2`)

We separate (i) **equation faithfulness**, (ii) **computational mechanism faithfulness**, and (iii) **physiological plausibility** (`results/wacongne2012_mechanistic_diagnostics.json`):

| Dimension | Finding & Quantitative Evidence | Qualification Status |
|---|---|---|
| **1. Equation faithfulness** | Literal `m01`–`m09` fail (`L0`: `W_MA->PB = 0.0`, `I_NMDA <= 1.2936 < 2.5`) due to `m04`–`m06`/`m08` sign typos and unscaled drive/plasticity (`tone_amp=5.0, nmda_dp_scale=5.0, ca_scale=3.5`). | **Qualified reconstruction** (not literal) |
| **2. Mechanism faithfulness & identifiability (`D1`)** | Along the iso-product ridge `nmda_dp_scale * ca_scale = 17.5` (`(1.0, 17.5)` to `(10.0, 1.75)`), learning/omission observables alone are ill-conditioned (`J_learn` $\kappa = 33.95$, $\sigma = [4.127, 0.122]$). Adding `P_NMDA_peak_10pct` (`0.935 -> 4.216 -> 7.900`, invariant to `ca_scale`: `4.216` vs `4.222`) breaks degeneracy (`J_joint` $\kappa = 7.08$, $\sigma = [3.602, 0.509]$; `4.8×` improvement). | **Jointly identifiable** |
| **3. Physiological plausibility (`D2`, `1 mM` $\mathrm{Mg}^{2+}$)** | Baseline `V_P_rest = -67.38 mV`, `V_P_active = -68.38 mV`. Active-state `g_NMDA` compensation preserves Fig. 7 omission & NMDA double dissociation under `M2` (`1 mM`, `k_comp = 4.265`: `d=3.70, p=0.0235`, expr retains `103.6%`, learn `-83.5%`, `10%` oddball `d=3.80`) and `M3` (`Brunel-Wang`, `k_comp = 20.365`: `d=3.07, p=0.0336`, expr `80.0%`, learn `-94.6%`), though population-mean `V_P` yields `B_act/B_rest = 0.94–0.99×` and weaker `M3` oddball (`d=0.58`). | **Conditionally qualified** (requires explicit `g_NMDA` compensation) |

## 8. Full 1:1 Scale & Discrepancy Investigation (`results/wacongne2012_full1to1_receipts.json`)

- **Literal `ca_scale = 1.0` + `50 ms` tone duration (`I1`, `300` pairs):** Fails across `tone_amp in {1.9, 2.5, 3.0}` (`W_MA->PB_peak = 0.0, 6.3e-6, 2.55e-5` even when `P_NMDA_peak = 4.301`), proving `ca_scale > 1` (or smaller `c_d`) is mathematically required under `m07`–`m09`.
- **Original `400 E + 100 I` (`N_TOTAL = 1320`) delay-line span (`I2`):** Calibrating `w_M_chain = 4.5` extends the original `400`-E chain to `g392 = 451.75 ms` (`g200 = 235.25 ms`, `rest_spk = 0.0`), recovering **both** the `~200 ms` primary peak (`0.2302`) and the `~400 ms` secondary peak (`0.1604`, `d = 4.08, p = 8.04e-4`) in `2000`-tone `10%` oddball without expanding `N_TOTAL` beyond `1320`.

## 9. Distinct Lineages & Calcium/Fig. 5/Fig. 9 Resolution (`results/wacongne2012_lineage_investigation.json`)

| Lineage | Configuration / Intervention | Key Quantitative Outcome | Status |
|---|---|---|---|
| **`L0` (Literal printed)** | `tone_amp=1.9`, `noise_is_variance=True`, `nmda_dp_scale=1.0`, `ca_scale=1.0`, `m08_mode="literal_sym"` | `P_NMDA_peak = 0.970 < Th_Ca = 2.5`, `W_MA->PB_peak = 0.0` | **Preserved failure** |
| **`L1a` (`ca_scale=1`, `literal_sym`)** | `nmda_dp_scale=5.0`, `ca_scale=1.0`, `m08_mode="literal_sym"` across `tone_dur in {10,30,50} ms`, `tone_amp in {3,5}` | `tone_amp=3.0` fails (`W <= 9.2e-4`); `tone_amp=5.0` yields `W_MA->PB = 0.169–0.173` **with** `W_AA_echo55 = 0.185–0.189` self-echo | **Self-echo artifact** |
| **`L1b` (`ca_scale=1`, temporal $\mathrm{Ca}^{2+}$)** | `ca_scale=1.0`, `anticausal_ltd`, `d[Ca]/dt = -[Ca]/tau_Ca + I_NMDA` (`tau_Ca = 20, 50 ms`) | `tau_Ca = 20 ms`: `W_MA->PB = 0.539`, `W_AA_echo55 = 0.068`, Fig. 7 `AMPA d=6.62, p=0.0075` (`n=3`). `tau_Ca = 50 ms`: `W_AA_echo55 = 0.223`, Fig. 7 `p=0.106` | **`tau_Ca=20 ms` eliminates `ca_scale>1`** |
| **`L1c` (`ca_scale=1`, `c_d` sweep)** | `ca_scale=1.0`, `ca_tau_ms=0.0`, `anticausal_ltd`, `c_d in {100,50,30,20}` | `W_MA->PB = 1.91e-4` across all `c_d` (`I_NMDA` burst duration too brief without `tau_Ca` or `ca_scale`) | **Preserved negative** |
| **`M1` (Corrected Fig. 5)** | Fixed `alt_idx` even indices (tone `A` in `...B-A-B...`) | `w_M_chain=5.5` `240`t `200 ms`: `D(A)` `d=0.61, p=0.247`; `150 ms`: `d=-0.80, p=0.147`; `w_M_chain=4.5` `1000`t `200 ms`: `D(A)` `d=0.98, p=0.093`, `P(A)` NMDA `d=1.32, p=0.0414` | **Honest reduced effect** |
| **`M2` (Fig. 9 resolution)** | `1500`-pair `AB` pretrain (`w_M_chain=4.5`), `W_MA->PB_full_peak = 0.255` at stage `177.8`, `w_mp_readout_scale in {1,2,4,6}` | At `scale=1.0`: `AA vs AB` `+0.14 Hz` (`pl=False`) / `-1.14 Hz` (`pl=True`). At `scale=2.0`: **`AA > AB` `+7.36 Hz` (`d=4.03, p=8.38e-4`)** & Fig. 7 `d=2.64, p=0.0448` (`97.9%` expr / `-71.9%` learn) | **Resolved at `2.0x` readout** |

## 10. Single Frozen Canonical Configuration Audit (`results/wacongne2012_canonical_single_config.json`)

After `C_canon_A` (`ca_scale=1.0, ca_tau_ms=20.0`) failed the pilot Fig. 2 `10%` oddball (`D_rate d=-0.042`) and Fig. 7 omission (`PB_ampa d=-0.269`), **`C_canon_B_ca35_inst`** (`N_TOTAL=1,320`, `w_M_chain=4.5`, `ca_scale=3.5`, `ca_tau_ms=0.0`, `w_mp_readout_scale=2.0`, `m08_mode="anticausal_ltd"`) was frozen and evaluated across **all 8 paradigms (Figs. 2–9, `n=5` seeds)** without per-paradigm parameter retuning at evaluation. Provenance disclosure: `C_canon_B` inherits two previously calibrated parameters (`w_M_chain=4.5` from delay-line/omission lineage, `w_mp_readout_scale=2.0` from the Fig. 9 readout sweep), the 3-seed pilot overlapped seeds `0..2` of the `n=5` evaluation on Figs. 2 and 7 (tagging Figs. 2, 7, 9 as `calibrated/pilot-overlapping` and Figs. 3, 4, 5, 6, 8 as `out-of-pilot evaluation`), and the run executed on the uncommitted `_temp_v0515_revise` tree over base commit `82e7644f`:

| Paradigm | Quantitative Result under Frozen `C_canon_B_ca35_inst` | Provenance Classification | Status |
|---|---|---|---|
| **Fig. 3 Delay line** (`n=10`) | `g20=26.58±0.91 -> g392=449.50±1.51 ms`; rest `V=-69.39 mV`, `0.0` spk; `g300 SD=2.42 > g20 SD=0.91 ms` | Empirical calibration (`w_M_chain=4.5`) | **PASS** |
| **Fig. 2 Oddball** (`n=5`, `2000` t) | `10%` `D` `17.46±0.35` vs `13.59±0.23 Hz` (`d=6.71, p=1.15e-4`); `sMMN_layer` `5%=0.653 > 10%=0.631 > 20%=0.517 > 30%=0.404` | Source reconciliation (`m04–m06`) + calibration | **PASS** |
| **Fig. 4 Learned weights** (`10%`) | `B_to_A_peak = 0.155` at stage `179` (`~200 ms`) | Empirical calibration (`ca_scale=3.5, lr_scale`) | **PASS** |
| **Fig. 5 Alternating** (`n=5`, `1000` t) | `P_A` NMDA `d=1.36, p=0.0382`; `D_A` rate `+1.38 Hz, d=1.23, p=0.0513` | Implementation repair (even-index `alt_idx`) | **PARTIAL** |
| **Fig. 6 Local–Global** (`n=5`) | `DB_t5 > DA_t24`: `17.37` vs `12.87 Hz` (`d=4.07, p=8.06e-4`); `AAAAA-AAAAB = -4.20 Hz` (`d=-2.61, p=0.0043`) | Frozen `C_canon` | **PASS** |
| **Fig. 7 Omission + NMDA** (`n=5`) | `PB` rate `d=3.20, p=0.0020`, `PB` AMPA `d=3.33, p=0.0017`, `DB` `-12.33 Hz` (`d=-8.63`); expr `98.7%`, learn `-71.6%` | Calibrated prior parameter (`w_mp_readout_scale=2.0`) | **PASS** |
| **Fig. 8 Duration** (`n=5`) | `200 ms` omit `d=3.68, p=0.0012`; Reg>Irreg `d=2.69, p=0.0038`; `150 ms` `DB` `20.51` vs `18.99 Hz` (`d=0.95, p=0.101`) | Frozen `C_canon` | **PARTIAL** |
| **Fig. 9 Paired tones** (`n=5`) | `AA > AB` (`15.68` vs `13.44 Hz`, `+2.24 Hz, d=1.35, p=0.0389`), `BA ≈ BB` (`p=0.283`) | Calibrated prior parameter (`w_mp_readout_scale=2.0`) | **PASS** |
| **`L0` Literal printed** | `P_NMDA_peak = 0.970 < Th_Ca = 2.5`, `W_MA->PB_peak = 0.0` | Literal source equations | **Preserved FAIL** |
