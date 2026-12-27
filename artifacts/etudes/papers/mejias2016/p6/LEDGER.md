# mejias2016 claim ledger

Source: Mejias, Murray, Kennedy & Wang (2016), *Sci Adv* 2(11):e1601335 (`prereg/P3_v2_draft.md`, unsigned).

| id | claim (paper) | prereg | verdict | value | reason | evidence |
|---|---|---|---|---|---|---|
| MEJ-P2-EIGEN | Two-area laminar linearized circuit poles & residues | P2 | api-qualified | `31.10 Hz` (`Q=0.470`, `62x` FF); `7.89 Hz` (`Q=0.476`, `74x` FB); `std->orth` gamma residue `0.1339->2.07e-16` (`abs_psd_reduction=-1.68e-7`) | Linearized modal analysis (`CALIBRATION.md`); `G6` 30-area `core-nets.org` open | `CALIBRATION.md`, `score_p6.json` |
| MEJ-P6-API | Public `construct` + `simulate` (`emitter="rate"`) + OSB `fig2/3/5` weights (`T=10 s`, `dt=0.2 ms`, seeds `100, 101`) | P6 | api-qualified | Finite trajectories + Welch PSD + DAI/mDAI (`seed 100`: `DAI_alpha=-0.480`, `DAI_gamma=+0.365`); `30`-area SLN/FLN open | API qualification (not full 30-area reproduction); `P3` unsigned | `score_p6.json` |
| MEJ-P3-V2-LOCAL | Held-out `seeds 20–24` OSB `V1<->V4` (`T=12 s`, `2 s` burn-in, `VAR(12)` stable, frozen `FREQS_*`) | P3_v2 | pass (local); 30-area BLOCKED | `5/5` finite (`f64` diff `3.07e-9`; the receipt's `0.0` came from a float32 run, corrected 2026-12-24 in `../p3_v2/NOTE_2026-12-24_float64_control.md`; the same `0.0` is also quoted in `artifacts/release/v0_5_17_p3_owner_review_packet.md` line 76, `RESULT_P3_V2.md` and the receipt, left as recorded); `5/5` seed-level; `mean_DAI_gamma=+0.3565`, `mean_DAI_alpha=-0.4712`, `mean_mDAI=+0.4139` | Local/two-area passes; `30`-area `core-nets.org` remains `BLOCKED` | `../p3_v2/score_p3_v2.json` |
