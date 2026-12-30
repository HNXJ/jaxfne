"""Destexhe (2009), Fig. 8: LTS-FS post-inhibitory rebound cross-correlation (N=500, 50 s).

Implements the unsigned draft pre-registration in ``PREREG_fig8.md`` using the
exact network construction and initiation kick from ``run_fig7b.py``.

    python run_fig8.py
    python run_fig8.py --seeds 991 --t-ms 5000 --out /tmp/fig8_smoke.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
ROOT = Path(__file__).resolve().parents[5]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(PARENT) not in sys.path:
    sys.path.insert(0, str(PARENT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import jaxfne as jtfne  # noqa: E402

assert "site-packages" not in jtfne.__file__, "run_fig8.py must use checkout jaxfne"

import destexhe_api as D  # noqa: E402
import run_fig7b as F7  # noqa: E402

SCORE_PATH = HERE / "scores" / "fig8_score.json"

SEEDS = (401, 402, 403, 404, 405)
DT_MS = 0.1
T_MS = 50000.0
TRANSIENT_MS = 2000.0
ALIVE_MS = 200.0
BIN_MS = 2.0
LAG_MAX_MS = 150.0
TARGET_LAG_WIN = (40.0, 100.0)
SEARCH_LAG_WIN = (20.0, 150.0)
MIN_POP_SPIKES = 50
N_NULL_SHIFTS = 50
NULL_MIN_SHIFT_BINS = 250  # 500 ms at 2 ms bins


def _bin_counts(spikes_bool: np.ndarray, dt_ms: float, bin_ms: float) -> np.ndarray:
    """Sum population spikes per bin for a 2D (steps, cells) boolean array."""
    steps_per_bin = int(round(bin_ms / dt_ms))
    n_bins = spikes_bool.shape[0] // steps_per_bin
    trimmed = spikes_bool[: n_bins * steps_per_bin]
    return trimmed.reshape(n_bins, steps_per_bin, -1).sum(axis=(1, 2)).astype(np.float64)


def _pearson_xcorr(x: np.ndarray, y: np.ndarray, max_lag_bins: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute C(lag) = corr(x[t], y[t + lag]) for lag in [-max_lag_bins, +max_lag_bins]."""
    lags = np.arange(-max_lag_bins, max_lag_bins + 1, dtype=int)
    vals = np.full(lags.shape, np.nan, dtype=np.float64)
    n = x.shape[0]
    for i, lag in enumerate(lags):
        if lag >= 0:
            xs = x[: n - lag]
            ys = y[lag:]
        else:
            xs = x[-lag:]
            ys = y[: n + lag]
        xm = xs - xs.mean()
        ym = ys - ys.mean()
        denom = float(np.sqrt(np.dot(xm, xm) * np.dot(ym, ym)))
        vals[i] = float(np.dot(xm, ym) / denom) if denom > 0.0 else 0.0
    return lags, vals


def _analyze_run(
    spikes: np.ndarray,
    marked_idx: np.ndarray,
    seed: int,
    dt_ms: float,
    t_ms: float,
    transient_ms: float,
) -> dict:
    """Compute survival, rates, CV/CC, FS->LTS cross-correlation, and circular-shift null."""
    active_steps = np.flatnonzero(spikes.any(axis=1))
    survival_ms = float((active_steps[-1] + 1) * dt_ms) if active_steps.size else 0.0
    tail_steps = int(round(ALIVE_MS / dt_ms))
    fired_end = bool(spikes[-tail_steps:].any())

    start_step = int(round(transient_ms / dt_ms))
    win = spikes[start_step:]
    seconds = win.shape[0] * dt_ms / 1000.0
    n_spikes_fs = int(win[:, F7.N_E :].sum())
    n_spikes_lts = int(win[:, marked_idx].sum())
    n_spikes_e = int(win[:, : F7.N_E].sum())
    alive = bool(fired_end and n_spikes_fs >= MIN_POP_SPIKES and n_spikes_lts >= MIN_POP_SPIKES)

    cv = float(D.cv_isi(win, dt_ms)) if win.any() else float("nan")
    cc = float(D.pairwise_cc(win, dt_ms, seed=int(seed))) if win.any() else float("nan")

    max_lag_bins = int(round(LAG_MAX_MS / BIN_MS))
    lags_bins = np.arange(-max_lag_bins, max_lag_bins + 1, dtype=int)
    lags_ms = (lags_bins * BIN_MS).astype(float)

    row = {
        "seed": int(seed),
        "n_marked": int(marked_idx.size),
        "survival_ms": survival_ms,
        "fired_end": fired_end,
        "alive": alive,
        "n_spikes_fs": n_spikes_fs,
        "n_spikes_lts": n_spikes_lts,
        "rate_e_hz": float(n_spikes_e / F7.N_E / seconds) if seconds > 0 else 0.0,
        "rate_i_hz": float(n_spikes_fs / F7.N_I / seconds) if seconds > 0 else 0.0,
        "rate_lts_hz": float(n_spikes_lts / max(marked_idx.size, 1) / seconds) if seconds > 0 else 0.0,
        "cv": cv if np.isfinite(cv) else None,
        "cc": cc if np.isfinite(cc) else None,
        "spikes_sha256": hashlib.sha256(np.packbits(spikes).tobytes()).hexdigest(),
        "lags_ms": lags_ms.tolist(),
        "xcorr": None,
        "null_mean": None,
        "null_p99": None,
        "null_max": None,
        "peak_target_val": None,
        "peak_target_lag_ms": None,
        "peak_search_val": None,
        "peak_search_lag_ms": None,
        "peak_full_val": None,
        "peak_full_lag_ms": None,
        "peak_above_null": False,
    }

    if not alive:
        return row

    r_fs = _bin_counts(win[:, F7.N_E :], dt_ms, BIN_MS)
    r_lts = _bin_counts(win[:, marked_idx], dt_ms, BIN_MS)
    _, xc = _pearson_xcorr(r_fs, r_lts, max_lag_bins)

    target_mask = (lags_ms >= TARGET_LAG_WIN[0]) & (lags_ms <= TARGET_LAG_WIN[1])
    search_mask = (lags_ms >= SEARCH_LAG_WIN[0]) & (lags_ms <= SEARCH_LAG_WIN[1])

    def _peak(mask: np.ndarray) -> tuple[float, float]:
        sub_xc = xc[mask]
        sub_lg = lags_ms[mask]
        j = int(np.argmax(sub_xc))
        return float(sub_xc[j]), float(sub_lg[j])

    pt_val, pt_lag = _peak(target_mask)
    ps_val, ps_lag = _peak(search_mask)
    pf_val, pf_lag = _peak(np.ones_like(lags_ms, dtype=bool))

    n_bins = r_lts.shape[0]
    min_shift = min(NULL_MIN_SHIFT_BINS, max(1, n_bins // 4))
    max_shift = max(min_shift + 1, n_bins - min_shift)
    rng = np.random.default_rng([8, int(seed)])
    shifts = rng.integers(min_shift, max_shift, size=N_NULL_SHIFTS)
    null_curves = np.empty((N_NULL_SHIFTS, lags_ms.size), dtype=np.float64)
    null_target_peaks = np.empty(N_NULL_SHIFTS, dtype=np.float64)
    for k, sh in enumerate(shifts):
        _, c_null = _pearson_xcorr(r_fs, np.roll(r_lts, int(sh)), max_lag_bins)
        null_curves[k] = c_null
        null_target_peaks[k] = float(np.max(c_null[target_mask]))

    null_p99 = float(np.percentile(null_target_peaks, 99))
    null_max = float(np.max(null_target_peaks))
    peak_above_null = bool(pt_val > 0.0 and pt_val > null_p99)

    row.update(
        {
            "xcorr": [float(v) for v in xc],
            "null_mean": [float(v) for v in null_curves.mean(axis=0)],
            "null_p99": null_p99,
            "null_max": null_max,
            "peak_target_val": pt_val,
            "peak_target_lag_ms": pt_lag,
            "peak_search_val": ps_val,
            "peak_search_lag_ms": ps_lag,
            "peak_full_val": pf_val,
            "peak_full_lag_ms": pf_lag,
            "peak_above_null": peak_above_null,
        }
    )
    return row


def score_fig8(lts_rows: list[dict], no_lts_rows: list[dict]) -> dict:
    """Apply the pre-registered criteria in PREREG_fig8.md."""
    alive_lts = [r for r in lts_rows if r["alive"]]
    n_alive_lts = len(alive_lts)
    n_pass_lts = sum(bool(r["peak_above_null"]) for r in lts_rows)
    n_alive_no_lts = sum(bool(r["alive"]) for r in no_lts_rows)
    n_pass_no_lts = sum(bool(r["peak_above_null"]) for r in no_lts_rows)

    median_search_lag = (
        float(np.median([r["peak_search_lag_ms"] for r in alive_lts])) if alive_lts else None
    )
    median_target_peak = (
        float(np.median([r["peak_target_val"] for r in alive_lts])) if alive_lts else None
    )

    h1_alive = n_alive_lts >= 3
    h2_peak_lag = (
        median_search_lag is not None
        and TARGET_LAG_WIN[0] <= median_search_lag <= TARGET_LAG_WIN[1]
    )
    h3_peak_above_null = (n_pass_lts >= 3) and (n_pass_lts > n_alive_lts / 2.0)
    h4_k_no_lts = (n_pass_no_lts <= 1) and (n_pass_no_lts < n_pass_lts)

    if h1_alive and h3_peak_above_null and h4_k_no_lts:
        verdict = "pass" if h2_peak_lag else "partial"
    else:
        verdict = "fail"

    return {
        "criteria": {
            "H1_alive": bool(h1_alive),
            "H2_peak_lag": bool(h2_peak_lag),
            "H3_peak_above_null": bool(h3_peak_above_null),
            "H4_k_no_lts": bool(h4_k_no_lts),
        },
        "summary": {
            "n_seeds": len(lts_rows),
            "n_alive_lts": n_alive_lts,
            "n_pass_lts": n_pass_lts,
            "n_alive_no_lts": n_alive_no_lts,
            "n_pass_no_lts": n_pass_no_lts,
            "median_search_peak_lag_ms": median_search_lag,
            "median_target_peak_val": median_target_peak,
        },
        "verdict": verdict,
    }


def main(argv: list[str] | None = None) -> int:
    import jax

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=SCORE_PATH)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--t-ms", type=float, default=T_MS)
    ap.add_argument("--transient-ms", type=float, default=TRANSIENT_MS)
    args = ap.parse_args(argv)

    scored = tuple(args.seeds) == SEEDS and args.t_ms == T_MS and args.transient_ms == TRANSIENT_MS
    backend = jax.default_backend()
    dtype = "float32"
    code_sha = D.lane_kit.git_sha(ROOT)

    lts_rows: list[dict] = []
    no_lts_rows: list[dict] = []

    for seed in args.seeds:
        base = D.build_spec(n_rs=F7.N_E, n_fs=F7.N_I, seed=seed, probability=F7.PROBABILITY)
        marked = F7.marked_cells(seed)
        for arm, bucket in (("lts", lts_rows), ("none", no_lts_rows)):
            t0 = time.time()
            spikes = F7.simulate(F7.with_arm(base, arm, seed), seed, DT_MS, args.t_ms)
            row = _analyze_run(spikes, marked, seed, DT_MS, args.t_ms, args.transient_ms)
            row["arm"] = arm
            row["wall_s"] = round(time.time() - t0, 2)
            bucket.append(row)
            print(
                json.dumps(
                    {
                        "seed": seed,
                        "arm": arm,
                        "alive": row["alive"],
                        "survival_ms": row["survival_ms"],
                        "peak_target_val": row["peak_target_val"],
                        "peak_target_lag_ms": row["peak_target_lag_ms"],
                        "peak_search_lag_ms": row["peak_search_lag_ms"],
                        "null_p99": row["null_p99"],
                        "peak_above_null": row["peak_above_null"],
                        "wall_s": row["wall_s"],
                    }
                ),
                flush=True,
            )

    scoring = score_fig8(lts_rows, no_lts_rows)
    payload = {
        "prereg": "artifacts/etudes/papers/destexhe2009/fig7b/PREREG_fig8.md",
        "code_sha": code_sha,
        "backend": backend,
        "dtype": dtype,
        "scored": scored,
        "dt_ms": DT_MS,
        "t_ms": args.t_ms,
        "transient_ms": args.transient_ms,
        "bin_ms": BIN_MS,
        "lag_max_ms": LAG_MAX_MS,
        "target_lag_win_ms": list(TARGET_LAG_WIN),
        "search_lag_win_ms": list(SEARCH_LAG_WIN),
        "n_null_shifts": N_NULL_SHIFTS,
        "heldout_seeds": [int(s) for s in args.seeds],
        "lts_runs": lts_rows,
        "control_K_no_lts": no_lts_rows,
        **scoring,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(scoring, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
