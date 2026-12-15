# Prospective Qualification Protocol (P3/P6 v1): Soplata et al. (2017)

**Date:** 2026-12-14 (written prospectively before executing `v0.5.16` P6 runs)
**Target:** `jaxfne` public API (`jaxfne.construct(...)` + `.simulate(...)` + `jaxfne.multiscale`) and `soplata2017_api.py`.

## Provenance Separation
- **Historical `v0.5.15` evidence (`RESULT_P3.md`):** Preserved untouched (`N_TC=50, N_RE=50`, `dt=0.01 ms`, `seed=0`).
- **New `v0.5.16` prospective P6 runs:** Executed on fresh held-out seeds `seeds = [100, 101, 102]` (disjoint from `seed=0`) plus public-API `jaxfne.construct(...)` + `.simulate(...)` + `jaxfne.multiscale` parity checks.

## Declared Criteria

1. **`P6-API-HH` (Library Parity — Biophysical Excitable Cell & Propofol PD):** Single-cell Hodgkin–Huxley excitability through `jaxfne.construct(family="hh", ...).simulate(...)` and `jaxfne.multiscale.allosteric_modulation` / `ChannelSpec` matches finite reference excitability and propofol GABA_A decay-time scaling (`spm=1..8`).
2. **`S-FIG2-6-ALPHA` (Fresh Seeds `[100, 101, 102]`):** Baseline (`spm=1`) remains silent/low-alpha (`alpha_power < 1.0 mV^2`); propofol (`spm=2..3`) induces strong sustained alpha (`8–13 Hz`, `alpha_power >= 50.0 mV^2`); high propofol (`spm=8`) slows peak frequency relative to `spm=3` (`f_peak(spm=8) < f_peak(spm=3)`).
3. **`S-FIG3-4-PLANE` (Grid Emergence):** Across `(gH, Iapp)` sweep, `spm=1` has `0` sustained alpha points while `spm=3` has `> 10` sustained alpha points with `max gH >= 0.020 mS/cm^2`.
4. **`S-FIG7-8-PAC` (Fresh Seeds `[100, 101, 102]`):** Under `11 s` triple-switch SWO drive, `spm=2` exhibits trough-max (`DOWN > UP` alpha amplitude, ratio `> 1.2`) and `spm=3` flips to peak-max (`UP > DOWN` alpha amplitude, ratio `> 2.0`), with circular-mean phase shift `> 60°`.
5. **`S-FIG5-BASE-NEG` (Preserved Discrepancy):** Fig. 5 (`Iapp=0.1`, `spm=1` baseline) in the paper wanes over time, whereas the ported model grows (`late_power > early_power`); scored against the paper's waning claim as **fail** to preserve the documented discrepancy.

## Library-Path Rule (`P6`)
- `library_verdict = "pass"` iff `P6-API-HH`, `S-FIG2-6-ALPHA`, `S-FIG3-4-PLANE`, and `S-FIG7-8-PAC` all pass on the pinned code SHA.
- Overall paper class remains **`mixed`** because `S-FIG5-BASE-NEG` fails.
