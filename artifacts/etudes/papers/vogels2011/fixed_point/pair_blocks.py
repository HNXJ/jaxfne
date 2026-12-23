"""Connected and unconnected covariance terms in blocks of 5 s, with block standard errors, for the runs that settled.

Same quantity as ``net_analyze.py`` (``-sum Cov / (2 tau sum r_pre)`` in Hz), except that means are removed within a block and
all unconnected I-E pairs are used instead of a random sample. The error covers one run: one wiring, one seed.

Usage: pair_blocks.py RAW_DIR; output pair_blocks.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

HERE = Path(__file__).parent
TAU_S, BLOCK_S = 0.020, 5.0
LABELS = ("A1000", "D1000", "E2000", "F2000")


def terms(si: np.ndarray, se: np.ndarray, conn: np.ndarray, dt_s: float) -> tuple[float, float]:
    """Excess (Hz) from connected and from unconnected pairs; ``si``, ``se``: (steps, cells), pre arrivals and post spikes."""
    decay = 1 - dt_s / TAU_S
    # a[t] is the trace before the spike of step t
    ai, ae = (np.concatenate([np.zeros((1, s.shape[1]), np.float32), lfilter([1.0], [1.0, -decay], s, axis=0)[:-1].astype(np.float32)])
              for s in (si, se))
    n_pre, n_post = si.sum(0), se.sum(0)
    cov = si.T @ ae + ai.T @ se - np.outer(n_pre, ae.mean(0)) - np.outer(ai.mean(0), n_post)
    n = np.broadcast_to(n_pre[:, None], conn.shape)
    return tuple(float(-cov[m].sum() / (2 * TAU_S * n[m].sum())) for m in (conn, ~conn))


def run_blocks(z, dt_ms: float) -> np.ndarray:
    is_e = z["is_e"]
    spikes = z["spikes"]
    where = np.cumsum(is_e) - 1, np.cumsum(~is_e) - 1
    mask = z["mask"]
    conn = np.zeros((int((~is_e).sum()), int(is_e.sum())), bool)
    conn[where[1][z["pre"][mask]], where[0][z["post"][mask]]] = True
    size = int(round(BLOCK_S * 1000 / dt_ms))
    out = []
    for k in range(spikes.shape[0] // size):
        s = spikes[k * size : (k + 1) * size]
        si = np.zeros((size, conn.shape[0]), np.float32)
        si[1:] = s[:-1, ~is_e]
        out.append(terms(si, s[:, is_e].astype(np.float32), conn, dt_ms * 1e-3))
    return np.array(out)


def main(raw: str) -> None:
    out, rng = {}, np.random.default_rng(0)
    boot = {}
    for lab in LABELS:
        meta = json.loads((HERE / f"{lab}_run.json").read_text())
        with np.load(Path(raw) / lab / "run.npz") as z:
            x = run_blocks({k: z[k] for k in z.files}, meta["dt_ms"])
        diff = x[:, 0] - x[:, 1]
        se = np.sqrt(len(x)) ** -1 * np.std(np.column_stack([x, diff]), axis=0, ddof=1)
        boot[lab] = diff[rng.integers(0, len(x), (4000, len(x)))].mean(1)
        out[lab] = {"blocks": len(x), "conn_hz": x[:, 0].mean(), "unconn_hz": x[:, 1].mean(), "c_minus_u_hz": diff.mean(),
                    "se_hz": se.tolist(), "c_minus_u_per_block": diff.tolist()}
        print(lab, {k: np.round(v, 3).tolist() for k, v in out[lab].items() if k != "c_minus_u_per_block"}, flush=True)
    for a in ("E2000", "A1000"):
        q = np.quantile(boot["F2000"] / boot[a], [0.025, 0.5, 0.975])
        out[f"F2000/{a}"] = {"c_minus_u_ratio_q025_q50_q975": q.tolist()}
        print(f"F2000/{a}", np.round(q, 3))
    (HERE / "pair_blocks.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
