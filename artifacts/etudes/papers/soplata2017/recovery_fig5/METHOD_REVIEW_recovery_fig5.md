# Independent Method Review — Soplata et al. (2017) `Fig5`

**Reviewed revision:** `_temp_jaxfne_rec_wave2@d89aaff1cf24998c57ab194c92641731f25fe00c` (independent read-only `research` subagent `67cabb49-e05d-4cec-a607-d1111d818eb8`, 2026-12-30).  
**Verdict:** `VERDICT: ACCEPT WITH CAVEATS`

## Findings

- **`minimal` classification (`VERDICT_SCALE.md:17`):** Faithful. Zero ODE, parameter, reversal, or solver changes; matches the authors' Fig. 5 spindling runscript (`p1d1w2f5s1to6r1_20170107_spindling_comparison.m`, where `iPoissonSpiketrainUncorr` is commented out: `use_poisson=False, N=50+50, gH=0.0032, Iapp=0.1, total_ms=8000, spm=1 vs 3, L0_literal`) and scores waning on `[0..1 s]` vs `[1..4 s]` plus rebound on `[6..8 s]`.
- **Held-out seed disjointness:** `seeds=[201, 202, 203]` are disjoint from pilot `seed=0` and `P6` `seeds=[100, 101, 102]`. `PREREG_recovery_fig5.md` was committed at `d2b8105a2a4a48578c46c205a74354e419b7e90a` before execution (`code_sha` matches).
- **Mechanism-removal controls:**
  - `K_no_iH` (`g_h=0.0, spm=1, seed=201`): initiates first spindle (`5.36 Hz`, `alpha_0_1=24.0249 mV^2`), then stays silent `[1..8 s]` (`rate [6..8]=0.0` vs intact `2.03 Hz`). Non-vacuous.
  - `K_no_gabaa` (`g_gabaa_base=0.0, spm=3, seed=201`): initiates first spindle (`7.84 Hz`, `alpha_0_1=25.1836 mV^2`), then collapses (`alpha [4..8]=0.1371 mV^2`, `rate [2..4]=0.0 Hz` vs intact `126.4875 mV^2`, `21.26 Hz`). Non-vacuous.
- **Numeric fidelity:** All rows, bins, rates, alpha powers, booleans, and `code_sha` in `RESULT_recovery_fig5.md` match `scores/recovery_fig5_score.json` verbatim.
- **Minor observations:** Controls ran on `seed=201` only (as preregistered); `propofol_spm3` locks to an exact deterministic `20.64 Hz` in `3..8 s` across all 3 seeds (expected from `use_poisson=False`).
- **Dashboard caveats (verbatim beside promoted entry):** Draft/unsigned post hoc criteria (committed at `d2b8105a` before held-out seeds `201-203`); `use_poisson=False`, `N=50+50`, `8000 ms`, first-spindle window `[0..1]` vs `[1..4] s`; `sample_dt_ms=1.0` vs authors' `0.06 ms`; population `v_mean`/rate rather than single-cell `tc_neuron=20` `-I_H`/`h_T` traces; controls run on seed `201` only; strict `S-FIG5-BASE-NEG` fail preserved beside this recovery.
