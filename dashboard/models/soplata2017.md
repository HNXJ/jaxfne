## Question

Does a Hodgkin-Huxley thalamocortical (`50 TC + 50 RE`) network model reproduce propofol-induced thalamic alpha (`8-13 Hz`) emergence, high-dose slowing (`spm=4..8`), `(gH, Iapp)` parameter-plane expansion, and slow-wave-oscillation (SWO) trough-max to peak-max phase-amplitude coupling (PAC) reversal from Soplata et al. (2017)?

## Formulation

Single-compartment HH-type TC (`I_Na, I_K, I_L, I_T, I_h`) and RE (`I_Na, I_K, I_L, I_T_RE`) neurons coupled via AMPA, GABA_A (propofol-modulated `spm = 1..8`), and GABA_B synapses (`dt = 0.01 ms`).

## Implementation & Interactive Notebook

- Standalone JAX implementation: `artifacts/etudes/papers/soplata2017/soplata2017_api.py`
- Public-API `P6` qualification: `artifacts/etudes/papers/soplata2017/p6/run_p6_public_api.py`
- Interactive notebook: [soplata-2017.html](../notebooks/soplata-2017.html)

## Status

Class: `mixed`.

- **Historical suite (`v0.5.15`, `RESULT_P3.md`, `seed=0`, `50 TC + 50 RE`):** Reproduces Fig. 2/6 `spm=1..8` alpha emergence and slowing (`11.2 -> 7.0 Hz`), Fig. 3-4 `(gH, Iapp)` expansion (`0/99 -> 23/99`, `max gH = 0.0266`), and Fig. 7-8 PAC reversal (`125.6 deg` circular-mean shift). Preserves Fig. 5 baseline (`Iapp=0.1, spm=1`) growth instead of waning (`1.92 -> 16.84 mV^2`).
- **Prospective `P6` qualification (`v0.5.16`, `RESULT_P6.md`, fresh seeds `100..102`):** `P6-API-HH` passes (`construct(family="hh")` + `multiscale.allosteric_modulation` / `ChannelSpec`); `spm=3` alpha (`85.65 mV^2`), slowing (`10.5 -> 8.5 Hz`), and `127.7 deg` PAC phase reversal reproduce, while strict `3000 ms` `spm=1/2` thresholds, the compact `20+20` grid, `spm=2` `DOWN/UP` ratio (`0.84`), and Fig. 5 baseline waning fail.
