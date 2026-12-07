# Mazzoni et al. (2015) — P1 Source Record

- **Citation:** Mazzoni A, Lindén H, Cuntz H, Lansner A, Panzeri S, Einevoll GT (2015). Computing the Local Field Potential (LFP) from Integrate-and-Fire Network Models. *PLOS Computational Biology* 11(12):e1004584. `doi:10.1371/journal.pcbi.1004584` (Crossref-verified 2026-11-08; CC BY).
- **Local source:** `F:/warehouse/papers_o87/mazzoni2015/paper.pdf` and `paper_lines.txt`.
- **External code/data:** LIF model ModelDB 152539; 3D LFP via LFPy; generated data on Dryad `doi:10.5061/dryad.j5r51` (not yet inspected: **unknown**).

## Equations and Sign Convention

- Point LIF network: $N_E = 4000$, $N_I = 1000$, connection probability $p = 0.2$ (random sparse).
- Membrane parameters (Table 2, L434–474):
  - $V_{\mathrm{thr}} = 18\text{ mV}$, $V_{\mathrm{reset}} = 11\text{ mV}$ (both E and I).
  - $\tau_m = 20\text{ ms}$ (E), $10\text{ ms}$ (I); $\tau_{\mathrm{ref}} = 2\text{ ms}$ (E), $1\text{ ms}$ (I).
  - Conduction delay $1\text{ ms}$, synaptic latency $1\text{ ms}$, integration step $dt = 0.05\text{ ms}$, duration $10.1\text{ s}$ (first $100\text{ ms}$ discarded).
- Synaptic currents (current-based, bi-exponential rise/decay):
  - AMPA onto E: rise $0.4\text{ ms}$, decay $2.0\text{ ms}$, $J_{\mathrm{AMPA,cort}} = 0.42\text{ mV}$, $J_{\mathrm{AMPA,th}} = 0.55\text{ mV}$.
  - AMPA onto I: rise $0.2\text{ ms}$, decay $2.0\text{ ms}$, $J_{\mathrm{AMPA,cort}} = 0.70\text{ mV}$, $J_{\mathrm{AMPA,th}} = 0.95\text{ mV}$.
  - GABA onto E/I: rise $0.25\text{ ms}$, decay $5.0\text{ ms}$, $J_{\mathrm{GABA}} = -1.7\text{ mV}$ (onto E), $-2.7\text{ mV}$ (onto I).
- External drive:
  - Thalamic Poisson input: $0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 6.0\text{ spikes/ms}$ (reference Figs. 1–4: $1.5\text{ spikes/ms}$).
  - Cortical OU noise: $\tau = 16\text{ ms}$, $\sigma = 0.25\text{ mV}$.
- Sign convention (L915–918): AMPA currents are positive (depolarizing) and GABA currents are negative (hyperpolarizing).
- Proxies (z-scored via $\mathrm{Norm}[\cdot]$, Eqs. 2–4):
  - $\sum |I|$ (Eq. 2): $\mathrm{Norm}[\sum_{\mathrm{pyr}}\mathrm{AMPA}(t-\tau) - \sum_{\mathrm{pyr}}\mathrm{GABA}(t-\tau)]$.
  - Weighted sum WS (Eq. 3): $\mathrm{Norm}[\sum_{\mathrm{pyr}}\mathrm{AMPA}(t-\tau_{\mathrm{AMPA}}) - \alpha\sum_{\mathrm{pyr}}\mathrm{GABA}(t-\tau_{\mathrm{GABA}})]$.
  - Reference weighted sum RWS (Eq. 4): $\alpha = 1.65$, $\tau_{\mathrm{AMPA}} = 6\text{ ms}$, $\tau_{\mathrm{GABA}} = 0\text{ ms}$.

## Target Claims and Numbers

| Target | Claim | Paper Value | Locator |
|---|---|---|---|
| Fig. 4F–G | Proxy ranking at 1.5 spikes/ms (mean $R^2$ over depth) | $\sum\|I\|$ 0.83 > $-\mathrm{GABA}$ 0.81 > $\mathrm{AMPA}$ 0.78 > $\sum I, V_m$ 0.69 > $\mathrm{FR}$ 0.51 | L955–960 |
| Fig. 5A–B | WS optimal $\alpha > 0$, $\tau_{\mathrm{AMPA}} \in [5,7]$ ms, $\tau_{\mathrm{GABA}} \in [-1,1]$ ms, $R^2$ up to 0.93 | $\alpha_{\mathrm{mean}} = 1.65$ | L1012–1022 |
| Fig. 5B–C, 6C | RWS explains $>90\%$ LFP variance at 1.5 spikes/ms; $88\text{--}91\%$ for $1\text{--}3\text{ spikes/ms}$; $87\%$ at $6\text{ spikes/ms}$; fails at $0.5\text{ spikes/ms}$ | $R^2 \ge 0.88$ ($1\text{--}3$ spikes/ms) | L1023–1054, L1107–1118 |
| Fig. 7C | Gamma peak frequency predicted by all proxies above $1\text{ spikes/ms}$ | WS/RWS underestimate gamma power at $6\text{ spikes/ms}$ | L1164–1165 |
