# SOURCE_P1 — Wacongne, Changeux & Dehaene (2012)

- **Reference:** Wacongne, C., Changeux, J.-P., & Dehaene, S. (2012). *A Neuronal Model of Predictive Coding Accounting for the Mismatch Negativity.* The Journal of Neuroscience, 32(11), 3665–3678. `doi:10.1523/JNEUROSCI.5003-11.2012` (`PMC6703454`).
- **Original Code Availability:** Not publicly uploaded to ModelDB or GitHub (`UNKNOWN` / unavailable); reconstructed verbatim from Materials & Methods, Equations `m01`–`m09`, Results, and Figures 1–8 of `PMC6703454`.

---

## 1. Architecture & Population Sizes

Two frequency-selective cortical columns (`A`, `B`), each comprising:
1. **Thalamic input** $I(A), I(B)$: `40` excitatory neurons each.
2. **Prediction-error layer (layer 4)** $\delta(A), \delta(B)$: `40` excitatory neurons each, plus **inhibitory interneurons** $\mathrm{Inh}(A), \mathrm{Inh}(B)$: `40` inhibitory neurons each.
3. **Predictive layer (layer 2/3)** $P(A), P(B)$: `40` excitatory neurons each.
4. **Memory trace / delay line** $M(A), M(B)$: `400` excitatory neurons + `100` inhibitory neurons per frequency (`1,000` memory neurons total).
- **Total neurons:** $2 \times (40 + 40 + 40 + 40 + 400 + 100) = 1{,}320$ spiking neurons.

### Connectivity
- $I(c) \to \delta(c)$: excitatory (`w_EE = 1.4`), $p = 0.9$.
- $P(c) \to \mathrm{Inh}(c)$: excitatory (`w_EI = 4.5`), $p = 0.55$.
- $\mathrm{Inh}(c) \to \delta(c)$: inhibitory (`w_IE = 22`), $p = 0.55$.
- $\delta(c) \to P(c)$: excitatory (`w_EE = 1.4`), feedforward error feedback (Thomson & Lamy, 2007).
- $P(c) \to M(c)$: excitatory (`w_EE = 1.4`), triggers delay-line propagation.
- $M(A), M(B) \to P(A), P(B)$ (all-to-all across columns): plastic excitatory synapses, initialized at `w = 0.4` (Gaussian variance `20%`), $p = 0.5$.
- **Excitatory receptor split:** Each excitatory synapse carries AMPA weight $w^{\mathrm{AMPA}}$ (`w_EE=1.4`, `w_EI=4.5`, or plastic `w`) and NMDA weight $w^{\mathrm{NMDA}} = 0.2 \cdot w^{\mathrm{AMPA}}$.
- **Weight heterogeneity:** Gaussian distribution with variance `20%` of the mean (clamped $\ge 0$).

---

## 2. Spiking Neuron Model (Izhikevich 2003, `m01`–`m02`)

$$\frac{dv}{dt} = 0.04 v^2 + 5 v + 140 - u + I_{\mathrm{syn}}, \qquad \frac{du}{dt} = a(bv - u)$$
$$\text{if } v \ge 30\,\mathrm{mV}, \text{ then } v \leftarrow c,\; u \leftarrow u + d.$$

- **Excitatory (RS):** $a = 0.02$, $b = 0.2 + 0.04 r^2$, $c = -65 + 10 r^2$, $d = 8 - 2 r^2$ ($r \sim \mathcal{U}(0, 1)$).
- **Inhibitory (FS):** $a = 0.06 + 0.04 r^2$, $b = 0.2$, $c = -65$, $d = 2$.

---

## 3. Synaptic Currents & Receptor Kinetics (Brunel & Wang 2001, `m03`–`m06`)

$$I_{\mathrm{syn}}(t) = I_{\mathrm{AMPA}}(t) + I_{\mathrm{NMDA}}(t) + I_{\mathrm{GABA}}(t) + I_{\mathrm{ext}}(t)$$

Note: In `PMC6703454` `m04` (inward/outward sign convention) and `m05`–`m06` (missing minus signs on decay terms), the standard Brunel–Wang (2001) depolarizing conductance sign is $g(V_{\mathrm{rev}} - v)$ (see `A-W0-1` below):
- $I_{\mathrm{AMPA}}(t) = g_{\mathrm{AMPA}} (V_E - v(t)) \sum_{j=1}^{C_E} w_j^{\mathrm{AMPA}} s_j^{\mathrm{AMPA}}(t)$
- $I_{\mathrm{NMDA}}(t) = \frac{g_{\mathrm{NMDA}} (V_E - v(t))}{1 + [\mathrm{Mg}^{2+}] \exp(-0.062 v(t) / 3.57)} \sum_{j=1}^{C_E} w_j^{\mathrm{NMDA}} s_j^{\mathrm{NMDA}}(t)$
- $I_{\mathrm{GABA}}(t) = g_{\mathrm{GABA}} (V_I - v(t)) \sum_{j=1}^{C_I} w_j^{\mathrm{GABA}} s_j^{\mathrm{GABA}}(t)$
- Parameters: $V_E = 40$, $V_I = -80$, $g_{\mathrm{AMPA}} = 7.5 \times 10^{-3}$, $g_{\mathrm{NMDA}} = 2 \times 10^{-3}$, $g_{\mathrm{GABA}} = 7.5 \times 10^{-3}$, $[\mathrm{Mg}^{2+}] = 10^{-3}$ (literal; see `A-W0-3`).
- Receptor gating:
  - $\frac{ds_j^{\mathrm{AMPA}}}{dt} = -\frac{s_j^{\mathrm{AMPA}}}{\tau_{\mathrm{AMPA}}} + \sum_k \delta(t - t_j^k)$, $\tau_{\mathrm{AMPA}} = 2\,\mathrm{ms}$.
  - $\frac{ds_j^{\mathrm{GABA}}}{dt} = -\frac{s_j^{\mathrm{GABA}}}{\tau_{\mathrm{GABA}}} + \sum_k \delta(t - t_j^k)$, $\tau_{\mathrm{GABA}} = 10\,\mathrm{ms}$.
  - $\frac{dx_j}{dt} = -\frac{x_j}{\tau_{\mathrm{NMDA,rise}}} + \sum_k \delta(t - t_j^k)$, $\frac{ds_j^{\mathrm{NMDA}}}{dt} = -\frac{s_j^{\mathrm{NMDA}}}{\tau_{\mathrm{NMDA,decay}}} + \alpha x_j(t)(1 - s_j^{\mathrm{NMDA}}(t))$, with $\tau_{\mathrm{NMDA,rise}} = 2\,\mathrm{ms}$, $\tau_{\mathrm{NMDA,decay}} = 100\,\mathrm{ms}$, $\alpha = 0.5\,\mathrm{ms}^{-1}$.

---

## 4. Synaptic Plasticity (`m07`–`m09`)

Applied **only** to $M \to P$ synapses, gated by postsynaptic NMDA current $I_{\mathrm{Ca}^{2+}} = I_{\mathrm{NMDA}}$:
- **Postsynaptic spike at $t$ following presynaptic spike ($t_{\mathrm{pre}} \le t$):** $\Delta w = c_p (I_{\mathrm{Ca}^{2+}} - \mathit{Th}) \exp\!\bigl(-\frac{t - t_{\mathrm{pre}}}{\tau_p}\bigr)$ (note `m07` omits minus sign; see `A-W0-1`).
- **Presynaptic spike at $t$ following postsynaptic spike ($t_{\mathrm{post}} < t$):** $\Delta w = c_p (I_{\mathrm{Ca}^{2+}} - \mathit{Th}) \exp\!\bigl(-\frac{t - t_{\mathrm{post}}}{\tau_p}\bigr)$.
- **Presynaptic LTD (`m09`):** $\Delta w = -c_d \delta(t - t_{\mathrm{pre}})$.
- Published constants: $c_p = 60$, $\tau_p = 30\,\mathrm{ms}$, $c_d = 100$, $\mathit{Th} = 2.5$.

---

## 5. External Noise, Inputs & Simulation Protocols

- External Gaussian noise $I_{\mathrm{ext}}$ (mean $0$): variance `2.5` ($I$), `2.0` ($P, \delta$), `3.8` ($\mathrm{Inh}$).
- Tone stimulation: $+1.9$ extra current onto $I(A)$ or $I(B)$ for `10 ms` (onset).
- **Oddball (Figs. 2, 4):** 2,000 tones (`SOA = 200 ms`), `10/20/30%` deviant `B` (non-consecutive; post-deviant standard excluded; first 200 tones excluded from Fig. 4 weight average).
- **Alternating (Fig. 5):** 1,500 pairs (`ABAB...`, `ISI = 150 ms` in Results line 705; rare `AAA`).
- **Local–Global (Fig. 6):** 20 `AAAAB` standard sequences (`ISI = 150 ms`, sequence `SOA = 1200 ms`) followed by 100 sequences (`70% AAAAB`, `20% AAAAA`, `10% AAAA`).
- **Omission (Fig. 7):** Pairs `AB` (`ISI = 150 ms`, `500 ms` inter-pair), 10% omitted `B` (`A`-only), compared against physically identical `A`-only block (`500 ms` ISI).
- **Duration deviance (Fig. 8):** `150 ms` standard (`A`=onset, `B`=offset) vs `200 ms` rare `10%` deviant (`ISI = 300 ms`), and converse.

---

## 6. Explicit Reconstruction Assumptions (`A-W0-1`–`A-W0-7`)

1. **`A-W0-1` (Published equation sign typos):** `m04` writes $g(v - V_E)$ (which is hyperpolarizing for $v < V_E$), `m05`–`m06` omit minus signs on $-s/\tau$ and $-x/\tau$, `m07`–`m08` write $\exp(+(t - t_{\mathrm{spike}})/\tau_p)$ which diverges, and `m08` omits the anticausal LTD minus sign on post-before-pre spikes. Standard physics & Bi–Poo (1999) STDP require $g(V_{\mathrm{rev}} - v)$, $-s/\tau$, $\exp(-|t - t_{\mathrm{spike}}|/\tau_p)$, and anticausal LTD on `m08`.
2. **`A-W0-2` (Delay-line internal chain):** Paper states `400 E + 100 I` neurons where activation propagates linearly over `~400 ms` with increasing temporal jitter (Weber's law, Fig. 3), without specifying internal weight matrix. Reconstructed as an explicit feedforward chain across 400 E stages (`E[i] -> E[i+1..i+k]`) with recurrent FS inhibition (`100 I`) calibrated solely on Stage W3 single-wave propagation (`0..400 ms`, silent baseline) before running any paradigm.
3. **`A-W0-3` (`[Mg2+]` constant):** Paper prints `[Mg2+] = 10^-3` (in M, i.e., `1 mM`), whereas `exp(-0.062 v / 3.57)` expects `mM` (`1.0`). We default to `paper_literal = 1e-3` and provide `brunel_wang_mM = 1.0` as an explicit sensitivity switch.
4. **`A-W0-4` (Plasticity step scaling `lr_scale` & weight bounds `[0, w_max]`):** Paper states `c_p = 60, c_d = 100` while Fig. 4 weights remain in `[0, 0.3]` (initialized at `0.4`). We use `lr_scale = 2.5e-4` and `w_max = 1.0` (calibrated on Stage W3 $A \to B$ latency learning so causal weights stabilize at peak `~0.32–0.38` without runaway saturation).
5. **`A-W0-5` (Integration `dt_ms = 0.5 ms`, noise scaling & tone drive):** Gaussian noise `sigma / sqrt(dt_ms)` with `sigma = (2.5, 2.0, 2.0, 3.8)` for `(I, P, delta, Inh)` (`0.45` for `M` delay line) preserves diffusion variance while maintaining spontaneous `Inh` baseline; `tone_amp = 5.0` (`10 ms`) evokes the published `~30-40 Hz` (`~1` spike/neuron) thalamic volley (since RS rheobase is `~4.0`).
6. **`A-W0-6` (Plot polarity):** Figs. 2, 5–8 plot positive magnitudes $|I_{\mathrm{AMPA}}|, |I_{\mathrm{NMDA}}|, |I_{\mathrm{GABA}}|$ for layer-summed synaptic currents.
7. **`A-W0-7` (D->P NMDA & Calcium-gating modifications `nmda_dp_scale = 5.0`, `ca_scale = 3.5`):** Under literal `g_NMDA = 2e-3`, `nmda_ampa_ratio = 0.2`, `N_SUB = 40`, `p = 0.55`, `w_EE = 1.4`, single-neuron `I_NMDA` from `D -> P` is mathematically bounded by `<= 1.294 < Th_Ca = 2.5`. Setting `nmda_dp_scale = 5.0` (`w_NMDA(D->P) = 1.0 * w_EE`) matches published Fig. 2/7 `I_NMDA(P)` peaks (`4.303`), and `ca_scale = 3.5` enables causal STDP to overcome `-c_d = -100`. Both are explicit model modifications documented in `CALIBRATION.md`.
8. **Open-Access Reference Figures (`reference_figures/`):** `zns9991115280002.jpg`–`zns9991115280008.jpg` are copied verbatim from open-access `PMC6703454` (Wacongne, Changeux & Dehaene 2012, *J. Neurosci.* 32(11):3665–3678) solely for side-by-side Original-vs-Reproduced atlas comparison.
