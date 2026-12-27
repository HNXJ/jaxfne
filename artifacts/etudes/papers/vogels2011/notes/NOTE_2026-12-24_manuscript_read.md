# Note 2026-12-24: the accepted manuscript was read after this record was written

Status: open question. This note changes no parameter, criterion or verdict.

`SOURCE_P1.md` (line 3 and section 5, G-source) and `PORT_SPEC.md` (line 39) say the paper text is
unreachable. The accepted manuscript (`Vogels2011_Science_AM.pdf`, Imperial Spiral copy) was read later; the
reading is logged in `dashboard/sources.json` (the `vogels2011` entry: "Main-text Figs. 1-4 of the accepted
manuscript ..., read 2026-10-31" and "Accepted manuscript readable ...; it states the Fig. 4B AI state at
3-15 Hz"). What it states, checked again on 2026-12-24:

| Item | Manuscript | This lane |
|---|---|---|
| Settled rate in the recurrent network (Fig. 4B, p. 5) | "firing rates between 3 and 15 Hz" | 4.04-4.19 Hz per seed; the signed row R-E asks for 3 Hz |
| Basic weight unit, Table 2 (p. 40) | 3 nS, all excitatory synapses | 0.3 nS (`W_E_NS`, `vogels2011_api.py` line 50) |
| Inhibitory scaling gamma, Table 2 | 10, so inhibitory-to-inhibitory is 30 nS | 3.0 nS (`W_II_NS`, line 51) |
| Plasticity, Table 2 | alpha 0.14, eta 5e-3 | alpha 0.12 (rho0 3 Hz), eta 1e-2 (`jaxfne/istdp_vogels2011.py`) |

Open question: the lane's weights are one tenth of Table 2. The table also has a plain error (membrane
capacitance printed as "10 nS"), so it is not known which weights produced Fig. 4. No run with the
Table 2 values exists, so whether the regime differs is untested. The signed result (`RESULT_P3.md`: off on
R-E at 4.126 Hz) stands as recorded. Its R-E target of 3 Hz is the target-rate parameter, not a value the
manuscript states for Fig. 4.
