# mazzoni2015 claim ledger

Source: Mazzoni et al. (2015), *PLOS Comput Biol* 11(12):e1004584 (`prereg/P3_v2_draft.md`, unsigned).

| id | claim (paper) | prereg | verdict | value | reason | evidence |
|---|---|---|---|---|---|---|
| MAZ-P2-M3 | Cable modal reduction `M3_K3` vs `M2` under `S-GT1a`/`S-GT1b`/`M-GT1` | P2 | api-qualified | `H2` `97.81%`/`97.44%`/`97.82%`; `M3_K3` `R^2` `0.979` (`S-GT1a`), `0.775` (`S-GT1b`), `0.979` (`M-GT1`) | Substitute cable `S-GT1`/`M-GT1`; Dryad `HTTP 401/403` gate; matched-grid `dt` `0.05->0.2 ms` monotonic (`1.0->0.930`), `S-GT1b` gamma phase error preserved | `CALIBRATION.md`, `score_p6.json` |
| MAZ-P6-API | Public `construct` + `simulate` (`emitter="lif"`) + `kernel_lfp` + complex cross-spectra (`100, 101`) | P6 | api-qualified | `0.5 spikes/ms` silent (`0.0 Hz`); `M3_K3` `R^2` > `0.95`/`0.75`/`0.90` | API qualification (not full 3D LFPy reproduction); `P3` unsigned | `score_p6.json` |
| MAZ-P3-V2-CABLE | Held-out `seeds 20–24` surrogate cable (`S-GT1a/b`, `M-GT1`) + ZOH/`t_ref_ms` `dt` invariance | P3_v2 | pass (cable); Dryad BLOCKED | `5/5` seed pass; mean `R^2`: `0.9822` (`S_GT1a`), `0.8088` (`S_GT1b`), `0.9819` (`M_GT1`); `lif_dt_ratio=1.0064` | Surrogate cable passes; Dryad `dryad.j5r51` remains `BLOCKED` (`HTTP 401/403`) | `../p3_v2/score_p3_v2.json` |
