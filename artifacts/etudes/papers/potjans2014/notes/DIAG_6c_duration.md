# Potjans & Diesmann (2014) Fig. 6C: `60 s` Duration Recovery Diagnostic

**Status:** Remains **`recovery open`** (strict `P3 v2` `FAIL` preserved; pinned `RESULT_P3.md` unchanged).

## Observed measurements

- Strict `P3 v2` (`RESULT_P3.md`, `scale=0.1`, `7,717` cells, `T=10 s`, `9.5 s` kept, seeds `4–8`): six of eight populations exceed `CV_ISI = 0.80` (`0.814–0.882`); `L6E = 0.7972` and `L6PV = 0.7968` miss `0.800` by `0.003`.
- Paper Fig. 6C (`SOURCE_P1.md:86`) computes `CV_ISI` over **60 s** spike trains per neuron (whereas `P3 v2` ran `10 s`).
- Existing scale pilots (`pilots/scale_pilot_results.json`, `T=3.0 s`, GPU) show steady-state runtime scaling at `scale=0.1`:
  - `construct ≈ 95.8–116.0 s`
  - `simulate ≈ 110.9–115.2 s` per `3.0 s` (`~37 s` per simulated second)
  - Extrapolated `T=60.5 s` runtime per single seed: `~2,335 s` (`~39 min`).
- Wave-2 single-seed pilot (`seed=0`, `scale=0.1`, `T_kept=60.0 s`, `diag_potjans_6c.py`, GPU `14G RAM / 2 CPUs / 6G VRAM`): terminated cleanly by `suite_lock.py` at its `1800 s` (`30 min`) wall-clock cap before completing `60.0 s` (no receipt written).

## Reading

`60 s` at `scale=0.1` exceeds `~39 min` per seed (`~2.6 h` for 3 disjoint held-out seeds plus a mechanism-removal control). Rather than shortening the window below the paper's `60 s` or blocking Wave-2 integration on a saturated host GPU queue, `6C` remains honestly **`recovery open`**, queued for a dedicated low-contention GPU run with `>= 3000 s` per seed (or a faster kernel/sparse-update path).
