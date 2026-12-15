# Soplata et al. (2017) P6 Result: Public-API Parity & Fresh-Seed Qualification

Preregistration: `prereg/P3_v1_prospective.md` (prospective `2026-12-14`, disjoint from historical `v0.5.15` `seed=0` in `RESULT_P3.md`).
Receipt: `p6/score_p6.json` and `p6/manifest.json` (`seeds=[100, 101, 102]`, RTX A4000 GPU).

**Verdict: `mixed` (`P6-API-HH` PASS; `library_verdict = fail` under strict prospective fresh-seed & compact-grid thresholds).**

## 1. Public-API & Fresh-Seed Results (`p6/score_p6.json`)

| Criterion | Outcome | Observed Value | Notes |
| --- | --- | --- | --- |
| `P6-API-HH` | **pass** | `2` spikes (`50 ms`), `V_max=41.26 mV`, `tau_scales=[1.0..3.0]` | `jaxfne.construct(family="hh").simulate(...)` + `jaxfne.multiscale` |
| `S-FIG2-6-ALPHA` | **fail** | `spm1=1.15`, `spm2=8.75`, `spm3=85.65 mV^2`, `10.5 -> 8.5 Hz` | `spm=3` (`85.65 mV^2`) & slowing (`10.5 -> 8.5 Hz`) hold; `spm=1` & `spm=2` miss strict bounds at `3000 ms` |
| `S-FIG3-4-PLANE` | **fail** | `spm1=1` pt, `spm3=5` pts, `max gH=0.010` | Compact `20+20` grid at `2500 ms` narrower than `50+50` `RESULT_P3.md` (`0/99 -> 23/99`, `max gH=0.0266`) |
| `S-FIG7-8-PAC` | **fail** | `spm2 DOWN/UP=0.84`, `spm3 UP/DOWN=2.64`, `dphi=127.7 deg` | `127.7 deg` phase reversal & `spm=3` peak-max (`2.64x`) hold; `spm=2` `DOWN/UP` fails `>1.2` |
| `S-FIG5-BASE-NEG` | **fail** | `early=7.99` -> `late=9.40 mV^2` | Preserved Fig. 5 baseline growth discrepancy |
