# mejias2016 claim ledger

Source: Mejias, Murray, Kennedy & Wang (2016), *Sci Adv* 2(11):e1601335 (`prereg/P3_v2_draft.md`, unsigned).

| id | claim (paper) | prereg | verdict | value | reason | evidence |
|---|---|---|---|---|---|---|
| MEJ-P2-EIGEN | Two-area laminar linearized circuit poles & residues | P2 | api-qualified | `31.10 Hz` (`Q=0.470`, `62x` FF); `7.89 Hz` (`Q=0.476`, `74x` FB); `C_perp > 5e14x` | Linearized modal analysis (`CALIBRATION.md`); `G6` weights open | `CALIBRATION.md` |
| MEJ-P6-API | Public `construct` + `simulate` (`emitter="rate"`) + spectral/Granger on fresh seeds (`100, 101`) | P6 | api-qualified | Finite trajectories + Welch PSD + DAI (`T=4.0 s`); `G6` weights open | API qualification (not full paper reproduction); `P3` unsigned | `score_p6.json` |
