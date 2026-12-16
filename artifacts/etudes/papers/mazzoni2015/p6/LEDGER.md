# mazzoni2015 claim ledger

Source: Mazzoni et al. (2015), *PLOS Comput Biol* 11(12):e1004584 (`prereg/P3_v2_draft.md`, unsigned).

| id | claim (paper) | prereg | verdict | value | reason | evidence |
|---|---|---|---|---|---|---|
| MAZ-P2-M3 | Cable modal reduction `M3_K3` vs `M2` under `S-GT1a`/`S-GT1b`/`M-GT1` | P2 | api-qualified | `H2` `97.81%`/`97.44%`/`97.82%`; `M3_K3` `R^2` `0.979` (`S-GT1a`), `0.775` (`S-GT1b`), `0.979` (`M-GT1`) | Substitute cable `S-GT1`/`M-GT1`; Dryad `HTTP 401/403` gate; matched-grid `dt` `0.05->0.2 ms` monotonic (`1.0->0.930`), `S-GT1b` gamma phase error preserved | `CALIBRATION.md`, `score_p6.json` |
| MAZ-P6-API | Public `construct` + `simulate` (`emitter="lif"`) + `kernel_lfp` + complex cross-spectra (`100, 101`) | P6 | api-qualified | `0.5 spikes/ms` silent (`0.0 Hz`); `M3_K3` `R^2` > `0.95`/`0.75`/`0.90` | API qualification (not full 3D LFPy reproduction); `P3` unsigned | `score_p6.json` |
