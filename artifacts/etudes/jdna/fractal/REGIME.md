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
| 7 | initial V uniform in [EL, VT) by a cell hash; cap 32768 spikes per type and step; 0.5 s warm-up not counted | the burst was expected to come from every cell starting at rest with the same drive; the loop runs only the blocks that hold spikes, so a large cap costs nothing | full size: no overflow in 1.5 s and 3.5 s runs. The spread of initial voltages did NOT cure the onset burst (first 100 ms still E 11.8 Hz, PV 14.5 Hz, `receipts/04_v1_1m_byte.json`); the larger cap removed the overflow. |
| 8 | genome v2: `a_plus` 0.05, `a_minus` 0.052 (v1: 0.002, 0.0021) | at 1.2 Hz and a 20 ms trace one pairing moves a weight by 0.002 x 255 x 0.024 = 0.012 bytes; v1 changed the mean byte by less than 0.1 % in 1.5 s | mean byte 87.40 -> 87.14 in 3.5 s, 0 to 0.00004 % of weights at a bound |

Receipts: rows 0, 5 and 6 have receipts (`00_`, `00b_`, `01_`); rows 1 to 4 were console output of a sweep script and have none.

Result (`07_v2_1m_byte_3s.json`, earlier drive hash): 1.0709e9 synapses, 5.259e8 plastic, E 1.23 Hz, PV 5.77 Hz, 0 silent cells in 3 s, highest cell rate 9.7 Hz.
Plasticity off (`08_...`): E 1.2329 Hz, PV 5.7658 Hz against 1.2325 and 5.7652 with plasticity on; with plasticity off the weights do not move; on, the mean byte goes 87.40 -> 87.14 in 3.5 s. The rates do not tell the two apart.
The population rate is not stationary: measured chunks of 100 ms range from 0.78 to 1.63 Hz (E; the 0.46 Hz chunk is in the warm-up) with a period of about 0.6 s that decays over 3 s (inferred: E adaptation, tauw 500 ms; not tested).

Known limits of this regime: coupling is weak (rates barely depend on depth), so questions Q1 and Q3 of the spec cannot be answered with it;
modules are almost identical in rate (level-0 range 1.21 to 1.26 Hz). A regime with `g` near 1 needs a larger recurrent weight with the external drive lowered.
There are four v2 runs (`06_` 64k bytes, `07_`, `08_`, `09_` repeat), not three; they record git SHA 84eb3265, the parent of the commit that added the weight statistics to `run_scale.py`. After the review the drive hash changed (seed hashed on its own), so the old receipts are not reproducible with the current code; `11_` and `12_` are the current ones (seed 1, memory limit 7.87e9 bytes, git bc481ff6): see below.

## Current receipts (after the review fixes)

Genome v2, seed 1, 1,024,000 cells, 1.0709e9 synapses, 0.5 s warm-up then 3 s measured, preallocated with `XLA_PYTHON_CLIENT_MEM_FRACTION=0.47` (limit 7.873e9 bytes).

| run | E Hz | PV Hz | silent cells | max cell Hz | s per simulated s | events per s | peak bytes | overflow |
|---|---|---|---|---|---|---|---|---|
| bytes (`11_`) | 1.2334 | 5.7663 | 0 | 10.0 | 37.3 | 8.5e7 | 1.43e9 | 0 |
| off (`12_`) | 1.2335 | 5.7664 | 0 | 10.0 | 35.0 | 9.1e7 | 3.9e8 | 0 |

Mean byte, rule 0: 87.401 at the start, 87.146 at the end (0.3 %). Weight bytes at the end are hashed per rule (`weights_final_sha256`). Spike-count hash: bytes `2fa47746...`, off `d79994aa...`. Onset: first 100 ms E 11.8 Hz, PV 14.5 Hz.
