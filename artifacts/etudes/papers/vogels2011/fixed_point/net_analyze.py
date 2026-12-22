"""Decompose the measured I-to-E drift of a ``net_run.py`` run into rate and covariance parts.

Per I-to-E pair (I cell j -> E cell i, over the saved window of T s), with the rule's own
discrete traces (``a[t+1] = (1 - dt/tau) a[t] + s[t]``, pre arrival = emission + 1 step):

  drift_ji / eta = (1/T) sum_t [ s_pre a_post + s_post a_pre ] - alpha n_pre / T
  rate part      = n_pre mean(a_post) + n_post mean(a_pre) - alpha n_pre
  cov part Cov   = drift - rate part      (the sum of pre/post cross-covariance weighted by exp(-|s|/tau))
  predicted rate r_i^(j) = rho0 - Cov / (2 tau r_j)        (zero drift)

Reported for connected pairs and for the same number of random unconnected I-E pairs, plus
the weight-bound statistics and the cell-wise rate statistics. Usage: net_analyze.py RUN_DIR OUT.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

TAU_MS = 20.0
RHO0 = 3.0
CHUNK = 20000


def main(run_dir, out_json, seed=20):
    run = Path(run_dir)
    meta = json.loads((run / "run.json").read_text())
    z = np.load(run / "run.npz")
    dt = float(meta["dt_ms"])
    sp = z["spikes"]
    is_e = z["is_e"]
    pre, post, mask = z["pre"], z["post"], z["mask"]
    steps = sp.shape[0]
    T = steps * dt * 1e-3
    spp = int(round(1000.0 / dt))
    e_idx = np.flatnonzero(is_e)
    i_idx = np.flatnonzero(~is_e)
    tau = TAU_MS * 1e-3

    # arrival = emission one step later (delay 1 step): n_pre counts arrivals inside the window
    n_post = sp[:, e_idx].sum(0).astype(np.float64)
    n_pre = sp[:-1, i_idx].sum(0).astype(np.float64)
    term1 = np.zeros((i_idx.size, e_idx.size))  # sum s_pre * a_post
    term2 = np.zeros((i_idx.size, e_idx.size))  # sum s_post * a_pre
    mean_a_post = np.zeros(e_idx.size)
    mean_a_pre = np.zeros(i_idx.size)
    # chunked with a carried trace state
    d = 1.0 - dt / TAU_MS
    acc_e = np.zeros(e_idx.size)
    acc_i = np.zeros(i_idx.size)
    last_i = np.zeros(i_idx.size, np.float32)
    for c0 in range(0, steps, CHUNK):
        se = sp[c0:c0 + CHUNK][:, e_idx].astype(np.float32)
        emit = sp[c0:c0 + CHUNK][:, i_idx].astype(np.float32)
        si = np.empty_like(emit)
        si[0] = last_i
        si[1:] = emit[:-1]
        last_i = emit[-1]
        ae = np.empty(se.shape, np.float32)
        ai = np.empty(si.shape, np.float32)
        for t in range(se.shape[0]):
            ae[t] = acc_e
            ai[t] = acc_i
            acc_e = acc_e * d + se[t]
            acc_i = acc_i * d + si[t]
        term1 += si.T @ ae
        term2 += ai.T @ se
        mean_a_post += ae.sum(0)
        mean_a_pre += ai.sum(0)
    mean_a_post /= steps
    mean_a_pre /= steps
    r_e = n_post / T
    r_i = n_pre / T

    # map global edge ids to (i_local, e_local)
    gi = {g: k for k, g in enumerate(i_idx)}
    ge = {g: k for k, g in enumerate(e_idx)}
    conn = np.zeros((i_idx.size, e_idx.size), bool)
    for p_, q_ in zip(pre[mask], post[mask]):
        conn[gi[p_], ge[q_]] = True

    def decompose(sel):
        rate = n_pre[:, None] * mean_a_post[None, :] + n_post[None, :] * mean_a_pre[:, None]
        cov1 = term1 - n_pre[:, None] * mean_a_post[None, :]
        cov2 = term2 - n_post[None, :] * mean_a_pre[:, None]
        cov = (cov1 + cov2) / T
        with np.errstate(divide="ignore", invalid="ignore"):
            pred = RHO0 - cov / (2.0 * tau * r_i[:, None])
        ok = sel & (r_i[:, None] > 0)
        return cov[ok], cov1[ok] / T, cov2[ok] / T, pred, ok

    cov_c, c1_c, c2_c, pred_c, ok_c = decompose(conn)
    rng = np.random.default_rng(seed)
    unc = ~conn
    # same number of unconnected pairs, same E cells
    unc_sel = np.zeros_like(unc)
    for k in range(e_idx.size):
        n_c = int(conn[:, k].sum())
        cand = np.flatnonzero(unc[:, k])
        if n_c and cand.size:
            unc_sel[rng.choice(cand, size=min(n_c, cand.size), replace=False), k] = True
    cov_u, c1_u, c2_u, pred_u, ok_u = decompose(unc_sel)

    # pooled per E cell: zero summed drift gives r_i = rho0 - sum_j Cov_ji / (2 tau sum_j r_j) over the cell's synapses
    def pooled_cell(cov_mat_ok, ok):
        out = np.full(e_idx.size, np.nan)
        for k in range(e_idx.size):
            m = ok[:, k]
            if m.any():
                out[k] = RHO0 - cov_full[m, k].sum() / (2.0 * tau * r_i[m].sum())
        return out

    cov_full = (term1 - n_pre[:, None] * mean_a_post[None, :]
                + term2 - n_post[None, :] * mean_a_pre[:, None]) / T
    cell_pred = pooled_cell(None, ok_c)
    cell_pred_u = pooled_cell(None, ok_u)

    # excess attributable to a pair class, in Hz, pooled: -sum Cov / (2 tau sum r_pre)
    def excess(cov, ok):
        rr = np.broadcast_to(r_i[:, None], ok.shape)[ok]
        return float(-cov.sum() / (2.0 * tau * rr.sum()))

    w = z["w_final"][mask]
    res = {
        "n": int(is_e.size), "n_e": int(e_idx.size), "n_i": int(i_idx.size), "window_s": float(T), "dt_ms": dt,
        "e_rate_mean_hz": float(r_e.mean()), "e_rate_median_hz": float(np.median(r_e)),
        "e_rate_p10_p90_hz": [float(np.percentile(r_e, 10)), float(np.percentile(r_e, 90))],
        "e_rate_per_s_window_hz": [float(x) for x in
                                   sp[:steps // spp * spp, e_idx].reshape(-1, spp, e_idx.size).sum((1, 2)) / e_idx.size],
        "i_rate_mean_hz": float(r_i.mean()),
        "connected_pairs": int(ok_c.sum()), "unconnected_pairs": int(ok_u.sum()),
        "excess_measured_hz": float(r_e.mean() - RHO0),
        "pred_rate_connected_cellmean_hz": float(np.nanmean(cell_pred)),
        "pred_rate_unconnected_cellmean_hz": float(np.nanmean(cell_pred_u)),
        "excess_from_connected_pairs_hz": excess(cov_c, ok_c),
        "excess_from_unconnected_pairs_hz": excess(cov_u, ok_u),
        "cov_connected_total_per_s": float(cov_c.mean()), "cov_unconnected_total_per_s": float(cov_u.mean()),
        "cov_connected_pre_before_post_per_s": float(c2_c.mean()),
        "cov_connected_post_before_pre_per_s": float(c1_c.mean()),
        "cov_unconnected_pre_before_post_per_s": float(c2_u.mean()),
        "cov_unconnected_post_before_pre_per_s": float(c1_u.mean()),
        "w_final_mean_nS": float(w.mean()), "w_frac_le_1e-9": float((w <= 1e-9).mean()),
        "w_frac_ge_100": float((w >= 100.0 - 1e-9).mean()),
    }
    # cells whose I-to-E weights are all positive
    cell_min_w = np.full(e_idx.size, np.inf)
    for p_, q_, ww in zip(pre[mask], post[mask], w):
        k = ge[q_]
        cell_min_w[k] = min(cell_min_w[k], ww)
    allpos = cell_min_w > 1e-9
    res["frac_cells_with_any_zero_weight"] = float(1.0 - allpos.mean())
    res["e_rate_mean_cells_all_weights_positive_hz"] = float(r_e[allpos].mean()) if allpos.any() else None
    # stationarity check (the covariance identity holds only at stationarity)
    h = steps // 2
    r1 = sp[:h][:, e_idx].sum(0) / (h * dt * 1e-3)
    r2 = sp[h:2 * h][:, e_idx].sum(0) / (h * dt * 1e-3)
    seg_n = max(1, int(round(float(meta.get("window", T)) / float(meta.get("segment", 5.0)))))
    wseg = np.asarray(meta["w_ie_mean_per_seg"][-seg_n:], float)
    wslope = float(np.polyfit(np.arange(wseg.size) * float(meta.get("segment", 5.0)), wseg, 1)[0]) if wseg.size > 2 else None
    res["stationarity"] = {
        "e_rate_first_half_hz": float(r1.mean()), "e_rate_second_half_hz": float(r2.mean()),
        "half_difference_hz": float(r2.mean() - r1.mean()),
        "cell_rate_corr_halves": float(np.corrcoef(r1, r2)[0, 1]),
        "w_mean_slope_nS_per_s": wslope,
        "measured_minus_identity_hz": float(r_e.mean() - np.nanmean(cell_pred)),
    }
    Path(out_json).write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        print(k, v)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
