# Finding a stable regime for the fractal genome

Receipts are in `receipts/` (JSON, one per run). Cell model `adex_step`, dt 0.1 ms, receptors tau 5 ms (E rev 0 mV, I rev -80 mV).
Cell parameters are the library defaults (E: gL 10 nS, VT - EL = 15 mV, a = 4 nS, tauw 500 ms; PV: no adaptation), so
the E rheobase is about gL (VT - EL) = 150 pA before adaptation. External drive: per cell and step, a binomial of 4 hashed Bernoulli trials
(mean `ext_rate_hz` events per second) into receptor 0.

| # | Change | Reason | Observed (16k cells, d = 2, from rest, 0.5 s unless noted) |
|---|--------|--------|----------|
| 0 | first guess: ext 2000 Hz x 0.02 nS, w(PV->E) = w(PV->PV) = 0.1 nS | wiring and weights chosen from in-degree only | silent: 0 spikes (`receipts/00_first_guess_16k_silent.json`). Mean external conductance 2000 x 0.02 x 5 ms = 0.2 nS, about 13 pA at -65 mV, against a rheobase of 150 pA |
| 1 | ext 4 kHz x 0.1 nS | 10x the mean external conductance (2 nS) | still 0 spikes with w(PV->E) 0.1 nS |
| 2 | w(PV->E) = w(PV->PV) = 0.05 nS | each cell has 170 x 2.39 = 406 inhibitory inputs; at 8 Hz that is 0.1 x 406 x 8 x 5 ms = 1.6 nS, about the size of the drive | ext 0.1 nS: still 0 spikes; 0.15 nS: E 1.3 Hz, PV 5.9 Hz, 34 % of E cells silent in 0.5 s |
| 3 | ext 0.2 nS (E), 0.15 nS (PV) | silent fraction fell to 0 at 0.17/0.12 (E 2.95 Hz, PV 2.05 Hz) and 0.18/0.15 (E 2.5, PV 7.0) | E 4.1 Hz, PV 8.4 Hz, 0 silent cells (genome v1) |
| 4 | same parameters at d = 3 (64k) | does depth change the rates? | E 4.09, PV 8.27 Hz: no. Recurrent excitation is about 645 x 4 Hz x 0.02 nS x 5 ms = 0.26 nS against 4 nS external, so the rates are set by the drive |
| 5 | 256k, 0.2 s | check scale | chunks of 50 ms: E 19, 4.2, 7.8, 4.5 Hz: onset synchrony from V = EL in every cell |
| 6 | full size: first run aborted at 100 ms | 279,659 spikes beyond the cap of 4096 per type and step, reported by the overflow counter (`receipts/01_...`) | none lost silently; the run stopped |
| 7 | initial V uniform in [EL, VT) by a cell hash; cap 32768 spikes per type and step; 0.5 s warm-up not counted | the burst came from every cell starting at rest with the same drive; the loop runs only the blocks that hold spikes, so a large cap costs nothing | full size: no overflow in 1.5 s and 3.5 s runs |
| 8 | genome v2: `a_plus` 0.05, `a_minus` 0.052 (v1: 0.002, 0.0021) | at 1.2 Hz and a 20 ms trace one pairing moves a weight by 0.002 x 255 x 0.024 = 0.012 bytes; v1 changed the mean byte by less than 0.1 % in 1.5 s | mean byte 87.40 -> 87.14 in 3.5 s, 0 to 0.00004 % of weights at a bound |

Result (`07_v2_1m_byte_3s.json`): 1.0709e9 synapses, 5.259e8 plastic, E 1.23 Hz, PV 5.77 Hz, 0 silent cells in 3 s, highest cell rate 9.7 Hz.
The population rate is not stationary: chunks of 100 ms range from 0.46 to 1.63 Hz (E) with a period of about 0.6 s that decays over 3 s (inferred: E adaptation, tauw 500 ms; not tested).

Known limits of this regime: coupling is weak (rates barely depend on depth), so questions Q1 and Q3 of the spec cannot be answered with it;
modules are almost identical in rate (level-0 range 1.21 to 1.26 Hz). A regime with `g` near 1 needs a larger recurrent weight with the external drive lowered.
The receipts of the three v2 runs record git SHA 84eb3265, the parent of the commit that added the weight statistics to `run_scale.py`.
