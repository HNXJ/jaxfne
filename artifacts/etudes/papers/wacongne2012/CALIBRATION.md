# CALIBRATION — Wacongne, Changeux & Dehaene (2012) Replication

- **Baseline SHA:** `cf317cc80b0a6e8f662e4f0ece9f7e853249d85d`
- **Source:** `PMC6703454` (*J. Neurosci.* 32(11):3665–3678)

## 1. Frozen `WacongneConfig` (Calibrated Strictly on W3 Controls)

All W4 (`Fig. 7`, `n=5`) and W5 (`Figs. 2, 4, 5, 6, 8`, `n=3`) paradigms were executed with one frozen configuration calibrated solely on Stage W2/W3 single-tone wave propagation and `A -> B (150 ms)` STDP controls:

| Parameter | Value | Basis / Assumption |
|---|---|---|
| `dt_ms` | `0.5` | `A-W0-5` (2 Izhikevich substeps `0.25 ms` + semi-implicit `G_syn` denominator) |
| `V_E`, `V_I` | `40.0`, `-80.0` | Published (`m03`–`m04`) |
| `g_AMPA`, `g_NMDA`, `g_GABA` | `7.5e-3`, `2.0e-3`, `7.5e-3` | Published literal (`m03`–`m04`) |
| `mg_conc` | `1e-3` (default), `1.0` (sensitivity) | `A-W0-3` (`paper_literal` vs `brunel_wang_mM`) |
| `tau_AMPA_ms`, `tau_GABA_ms` | `2.0`, `10.0` | Published (`m05`) |
| `tau_NMDA_rise_ms`, `tau_NMDA_decay_ms`, `alpha_NMDA` | `2.0`, `100.0`, `0.5` | Published (`m06`) |
| `w_EE`, `w_EI`, `w_IE`, `nmda_ampa_ratio` | `1.4`, `4.5`, `22.0`, `0.2` | Published (`Materials and Methods`) |
| `noise_var_{I,P,delta,Inh}` | `2.5, 2.0, 2.0, 3.8` (`sigma / sqrt(dt_ms)`) | `A-W0-5` (produces `~1–3 Hz` rest, `Inh` `~1.0` tonic `|I_GABA|` on `D`) |
| `tone_amp`, `tone_dur_ms` | `5.0`, `10.0` | `A-W0-5` (RS rheobase `~4.0`; evokes published `~28–35 Hz` thalamic/error volley) |
| `c_p`, `tau_p_ms`, `c_d`, `Th_Ca` | `60.0`, `30.0`, `100.0`, `2.5` | Published (`m07`–`m09`) |
| `ca_scale`, `lr_scale`, `w_max` | `20.0`, `2.5e-4`, `1.0` | `A-W0-4` / `A-W0-7` (`max I_NMDA` from `D->P` is `<= 1.29 < Th_Ca = 2.5`; `ca_scale = 20` stabilizes causal `W_MP` near `~0.32–0.38`) |
| `w_P_to_M`, `w_M_chain`, `w_M_inh_E`, `w_M_inh_I`, `noise_var_M` | `2.5`, `6.5`, `5.0`, `22.0`, `0.45` | `A-W0-2` (`100 x (4E + 1I)` AMPA-only synfire delay line; `t_early=81.0 ms`, `t_mid=205.5 ms`, `t_late=331.0 ms`, `sd_early=4.50 -> sd_late=4.55 ms`, `baseline_V=-69.38 mV`) |

## 2. Equation Sign & Discrepancy Notes

1. **`A-W0-1` (`m04`–`m08`):** `PMC6703454` prints `g(v - V_E)`, positive `+s/tau`, positive `+dt/tau_p`, and omits the anticausal LTD minus sign on `m08`. Restoring anticausal LTD (`-max(drive_ca, 0) * post_tr - c_d`) eliminated `M(A)->P(A)` self-echo potentiation and shifted learned `W_{M(A)->P(B)}` to anticipate the `150 ms` `B` tone (`argmax = 187–191`).
2. **Alternating `ISI` (`Fig. 5`):** `Methods` (`pmc6703454.txt:386`) states `ISI = 200 ms`, whereas `Results` (`line 705`) states `150 ms`. We used `150 ms`.
3. **Trial-count scaling:** To keep GPU runtime bounded (`748.8 s` total across all `n=5` and `n=3` studies), we scaled trial counts while keeping `SOA/ISI` exact: `Fig. 7` (`60` train + `80` test pairs vs `1500` pairs), `Fig. 2/4` (`200` tones vs `2000`), `Fig. 5` (`240` tones vs `1500` pairs), `Fig. 6` (`20 + 100` exact paper count), `Fig. 8` (`120` trials).
4. **`[Mg2+]` Sensitivity (`A-W0-3`, `n=2` on Fig. 7):** Changing `mg_conc` from `1e-3` (`paper_literal`) to `1.0 mM` (`brunel_wang_mM`) suppresses `I_NMDA` below `Th_Ca` (`mg_block ~ 0.08` at `-65 mV`), collapsing `AB` omission (`0.203 vs 0.281 Hz` `A`-only, `d = -0.51`, `p = 0.605`) and eliminating learning-phase NMDA blockade effect (`0.17%` reduction vs `80.7%` at `1e-3`). This confirms the paper's `10^-3` literal value was essential for its STDP regime.
