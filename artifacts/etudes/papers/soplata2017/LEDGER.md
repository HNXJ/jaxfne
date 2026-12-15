# Soplata et al. (2017) Claim Ledger

One row per scored criterion across prospective `P3/P6 v1` (`seeds=[100, 101, 102]`) and preserved `v0.5.15` evidence (`RESULT_P3.md`).

| id | claim (paper / API) | prereg | verdict | value | reason | evidence |
|---|---|---|---|---|---|---|
| SOP-P6-API-HH | Public API `construct(family="hh")` + `.simulate()` and `multiscale.allosteric_modulation` / `ChannelSpec` | P3/P6 v1 | reproduced | 2 spikes, `V_max=41.26 mV`, monotonic `tau_scales` | Biophysical excitability and PD scaling pass | `p6/score_p6.json` |
| SOP-S-FIG2-6-ALPHA | Propofol `spm=2..3` induces sustained `8-13 Hz` alpha (`>=50 mV^2`) and `spm=8` slows vs `spm=3` | P3/P6 v1 | not reproduced | `spm1=1.15`, `spm2=8.75`, `spm3=85.65 mV^2`, `10.5 -> 8.5 Hz` | `spm=3` & slowing pass, but `spm=1` (`1.15 > 1.0`) and `spm=2` (`8.75 < 50.0`) miss strict `3000 ms` fresh-seed bounds | `p6/score_p6.json` |
| SOP-S-FIG3-4-PLANE | `(gH, Iapp)` sustained-alpha region expands from `0` (`spm=1`) to `max gH >= 0.020` (`spm=3`) | P3/P6 v1 | not reproduced | `spm1=1`, `spm3=5` pts, `max gH=0.010` | Compact `20+20` grid has 1 `spm=1` point and `max gH=0.010 < 0.020` (vs `50+50` `0/99 -> 23/99` in `RESULT_P3.md`) | `p6/score_p6.json` |
| SOP-S-FIG7-8-PAC | `spm=2` trough-max (`DOWN/UP > 1.2`) flips to `spm=3` peak-max (`UP/DOWN > 2.0`, `>60 deg`) | P3/P6 v1 | not reproduced | `spm2 DOWN/UP=0.84`, `spm3 UP/DOWN=2.64`, `dphi=127.7 deg` | `spm=3` peak-max (`2.64x`) & `127.7 deg` phase reversal pass, but `spm=2` mean amplitude ratio `0.84 < 1.2` | `p6/score_p6.json` |
| SOP-S-FIG5-BASE-NEG | Fig. 5 baseline (`Iapp=0.1, spm=1`) wanes over time | P3/P6 v1 | not reproduced | early `7.99` -> late `9.40 mV^2` | Preserved discrepancy: baseline grows rather than waning | `p6/score_p6.json` |
