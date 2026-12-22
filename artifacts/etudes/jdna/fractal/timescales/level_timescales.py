"""Slow timescale of every level of a self-similar E-I tree, from module spike counts.

Input: counts of shape (b**d modules, N bins). Level l < d has one orthonormal set of b-1 contrasts per block of
b**(l+1) modules (for b = 2: mean of one half minus the other); level d is the mean over all modules.
Every contrast of a level has the same dynamics (the 2x2 block Lambda_l of EI_MODES.md), so their
autocovariances are averaged before one fit.

Estimator (per level):
 1. mean of each contrast removed, autocovariance C(k) = sum_t x_t x_{t+k} / (N-k) by FFT, averaged over the contrasts;
 2. lag 0 is left out (Poisson noise adds to it alone);
 3. model C(k) = A_s r_s^k + A_f r_f^k (two exponentials, one 2x2 block), with the expected effect of removing the
    sample mean written into the model in closed form, so the finite-record bias of slow modes is corrected;
 4. generalised least squares on 40 lags spaced geometrically from 1 to 4 tau_s (tau_s from an integrated-autocorrelation
    start, then refitted twice); weights are the Bartlett covariance of the autocovariance from the fitted model.
    The fast part is kept at tau_f <= 0.25 tau_s unless the data reject that (chi2 gain > 9, then tau_f <= 0.9 tau_s);
 5. standard error of log tau_s from the sandwich of the same fit. Where tau_s is within 2.5 tau_f the two modes are not
    separable and tau_s is biased upward (about +0.3 in log at tau_s = 1.2 tau_f); this never touched a decision.

Simulator: linear stochastic E-I tree, exact discretisation (matrix exponential in each 2x2 block), mapped to modules,
Poisson counts for N_E cells per module around a base rate. The drive is shot noise of N_E and N_I cells scaled so that a
module's E rate has standard deviation cv * r0 (cv = 0.2: the rate stays positive, so the linear theory applies).
`python level_timescales.py -h` lists the shard runner (`run`) and the summary (`merge`).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import fft as sfft
from scipy import linalg, optimize, signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ei_modes_check as eim  # noqa: E402  (closed forms: couplings, blocks, dets)

PAR = dict(tE=0.020, tI=0.010, B=1.2, D=0.5, c0=1.5, rho=0.5, NE=800, NI=200, r0=5.0, rI=5.0, dt=0.002)
CONDS = (("0.5r*", 0.5), ("r*", 1.0), ("2r*", 2.0))
INTENDED = {"0.5r*": "rises", "r*": "flat", "2r*": "falls"}
LO, HI = 0.8, 1.25


# ---------------------------------------------------------------- circuit
def exact_levels(K, b, d, tE, tI):
    """Per level: slow timescale (s), fast timescale (s), slow eigenvalue complex?  From the 2x2 blocks."""
    Ti = np.diag([1 / tE, 1 / tI])
    slow, fast, osc = [], [], []
    for L, _ in eim.blocks(K, b, d):
        ev = np.linalg.eigvals(Ti @ (L - np.eye(2)))
        ev = ev[np.argsort(-ev.real)]
        slow.append(-1 / ev[0].real)
        fast.append(-1 / ev[1].real)
        osc.append(bool(abs(ev[0].imag) > 1e-9 * abs(ev[0])))
        if ev[0].real >= 0 or ev[1].real >= 0:
            raise ValueError("unstable block")
    return np.array(slow), np.array(fast), osc


def circuit(b, d, a_lr, x, tau_max, par=PAR):
    """Couplings at c/a = x r*, local a0 chosen so that the slowest level has timescale tau_max (s)."""
    B, D, c0, rho, tE, tI = (par[k] for k in ("B", "D", "c0", "rho", "tE", "tI"))
    c = x * (1 + D) / B * a_lr
    det0 = eim.dets(eim.couplings(d, rho, 0.0, c0, a_lr, c, B, D), b, d)

    def make(eps):
        return eim.couplings(d, rho, (det0.min() - eps) / (1 + D), c0, a_lr, c, B, D)

    def f(le):
        return exact_levels(make(np.exp(le)), b, d, tE, tI)[0].max() - tau_max

    eps = np.exp(optimize.brentq(f, np.log(1e-5), np.log(5.0), xtol=1e-12))
    return make(eps)


def ladder_range(K, b, d):
    """(1 - lambda_0)/(1 - lambda_d) = det_0 / det_d."""
    dd = eim.dets(K, b, d)
    return dd[0] / dd[-1]


def a_lr_for_range(b, d, R, tau_max, par=PAR):
    """Total long-range E to E input that gives ladder range R at c/a = 0.5 r*."""
    return optimize.brentq(lambda a: ladder_range(circuit(b, d, a, 0.5, tau_max, par), b, d) - R, 1e-4, 3.0, xtol=1e-10)


# ---------------------------------------------------------------- simulator
def helmert(b):
    """(b-1) x b orthonormal rows, each orthogonal to the all-ones vector."""
    H = np.zeros((b - 1, b))
    for m in range(1, b):
        H[m - 1, :m] = 1.0
        H[m - 1, m] = -m
        H[m - 1] /= np.sqrt(m * (m + 1))
    return H


def _simulate_mode_E(L, nmodes, N, dt, par, noise_scale, rng):
    """E component of nmodes independent copies of T dx/dt = (Lambda - 1) x + xi, sampled every dt (exact)."""
    tE, tI = par["tE"], par["tI"]
    Ti = np.diag([1 / tE, 1 / tI])
    M = Ti @ (L - np.eye(2))
    S = Ti @ np.diag([par["r0"] / par["NE"], par["rI"] / par["NI"]]) @ Ti * noise_scale**2
    Phi = linalg.expm(M * dt)
    Pinf = linalg.solve_continuous_lyapunov(M, -S)
    Q = Pinf - Phi @ Pinf @ Phi.T
    chol = []
    for P in (Pinf, Q):
        w, v = np.linalg.eigh((P + P.T) / 2)
        chol.append(v * np.sqrt(np.clip(w, 0, None)))
    lam, V = np.linalg.eig(Phi)
    Vi = np.linalg.inv(V)
    noise = np.empty((2, nmodes, N))
    noise[:, :, 0] = chol[0] @ rng.standard_normal((2, nmodes))
    noise[:, :, 1:] = np.einsum("ij,jmn->imn", chol[1], rng.standard_normal((2, nmodes, N - 1)))
    u = np.einsum("ij,jmn->imn", Vi, noise)
    xE = 0.0
    for i in range(2):
        z = signal.lfilter([1.0], [1.0, -lam[i]], u[i], axis=-1)
        xE = xE + V[0, i] * z
    return np.real(xE)


def mode_variance(L, par=PAR):
    """Stationary variance (Hz^2) of the E rate of one mode, unit noise scale (shot noise of NE and NI cells)."""
    Ti = np.diag([1 / par["tE"], 1 / par["tI"]])
    S = Ti @ np.diag([par["r0"] / par["NE"], par["rI"] / par["NI"]]) @ Ti
    return linalg.solve_continuous_lyapunov(Ti @ (L - np.eye(2)), -S)[0, 0]


def noise_scale_for_cv(K, b, d, cv, par=PAR):
    """Noise scale at which the E rate of one module has standard deviation cv * r0 (keeps the rate positive)."""
    tot = sum(m * mode_variance(L, par) for L, m in eim.blocks(K, b, d)) / b**d
    return cv * par["r0"] / np.sqrt(tot)


def simulate_rates(K, b, d, N, dt, par=PAR, noise_scale=1.0, rng=None):
    """E-rate deviation (Hz) of every module, shape (b**d, N), float32."""
    rng = rng or np.random.default_rng()
    n = b**d
    out = np.zeros((n, N), np.float32)
    H = helmert(b)
    for lev, (L, mult) in enumerate(eim.blocks(K, b, d)):
        amp = _simulate_mode_E(L, mult, N, dt, par, noise_scale, rng)
        if lev == d:
            out += (amp[0] / np.sqrt(n)).astype(np.float32)
            continue
        nblk = n // b ** (lev + 1)
        amp = amp.reshape(nblk, b - 1, N)
        contrib = np.einsum("mc,jmn->jcn", H, amp) / np.sqrt(b**lev)
        out.reshape(nblk, b, b**lev, N)[...] += contrib[:, :, None, :].astype(np.float32)
    return out


def poisson_counts(rates, par=PAR, dt=None, rng=None):
    """Spike counts per bin for NE cells per module at rate r0 + deviation."""
    dt = dt or par["dt"]
    rng = rng or np.random.default_rng()
    lam = np.clip(par["r0"] + rates.astype(np.float64), 0, None) * (par["NE"] * dt)
    return rng.poisson(lam).astype(np.float32)


# ---------------------------------------------------------------- estimator
def level_contrasts(counts, b, d, lev):
    """Orthonormal contrasts of level `lev`, shape (n_contrasts, N)."""
    n, N = counts.shape
    if lev == d:
        return counts.sum(0, keepdims=True) / np.sqrt(n)
    nblk = n // b ** (lev + 1)
    child = counts.reshape(nblk, b, b**lev, N).sum(2, dtype=np.float64)
    return (np.einsum("mc,jcn->jmn", helmert(b), child) / np.sqrt(b**lev)).reshape(-1, N)


def mean_acov(X, kmax):
    """Autocovariance sum_t x~_t x~_{t+k}/(N-k), k = 0..kmax, mean removed per row, averaged over rows."""
    N = X.shape[1]
    nfft = sfft.next_fast_len(N + kmax)
    F = sfft.rfft(X - X.mean(1, keepdims=True), n=nfft, axis=1)
    P = (F.real**2 + F.imag**2).mean(0)
    return sfft.irfft(P, n=nfft)[: kmax + 1] / (N - np.arange(kmax + 1))


def _gsum(r, s0, s1, N):
    """sum_{s=s0}^{s1} sum_{u=0}^{N-1} r^|s-u|."""
    n = s1 - s0 + 1
    return ((1 + r) * n - (r ** (s0 + 1.0) + r ** (N - s1 * 1.0)) * (1 - r**n) / (1 - r)) / (1 - r)


def expected_acov(A, tau, lags, N, dt, nv=0.0, correct=True):
    """E of the mean-removed estimator for C(k) = sum A_i exp(-k dt/tau_i) plus white noise nv (k >= 1)."""
    k = np.asarray(lags, float)
    out = np.zeros(len(k))
    for a, t in zip(A, tau):
        r = np.exp(-dt / t)
        c = a * r**k
        if correct:
            c = c - a * (_gsum(r, 0, N - k - 1, N) + _gsum(r, k, N - 1, N)) / ((N - k) * N) + a * _gsum(r, 0, N - 1, N) / N**2
        out += c
    return out - (nv / N if correct else 0.0)


def _basis(logts, u, lags, N, dt, correct):
    ts = np.exp(logts)
    cols = [expected_acov([1.0], [t], lags, N, dt, 0.0, correct) for t in (ts, ts * u)]
    return np.stack(cols, 1)


def _lags(kmax, lag0, n=40):
    k = np.unique(np.round(np.geomspace(1, kmax, n)).astype(int))
    return np.concatenate([[0], k]) if lag0 else k


def _bartlett(C, N, nb, dt, A, tau, lags, kmax):
    """Covariance of the autocovariance estimate at `lags` (Bartlett), from the fitted model and the observed C(0)."""
    M = int(min(N - 1, 12 * max(tau) / dt + 2 * kmax))
    m = np.arange(0, M + 1)
    half = sum(a * np.exp(-m * dt / t) for a, t in zip(A, tau))
    half[0] = C[0]
    full = np.concatenate([half[:0:-1], half])
    Q = signal.fftconvolve(full, full[::-1])[len(full) - 1 :]
    kk, jj = lags[None, :], lags[:, None]
    return (Q[np.abs(kk - jj)] + Q[kk + jj]) / (N * nb)


def _whiten(Sig):
    """Inverse Cholesky factor of Sig with a small nugget (model-error floor)."""
    S = Sig + 1e-3 * np.diag(np.diag(Sig))
    return linalg.solve_triangular(np.linalg.cholesky(S), np.eye(len(S)), lower=True)


def _fit_once(C, N, dt, kmax, nv, lag0, correct, starts, Wh, umax):
    """Generalised least squares for (log tau_s, u = tau_f/tau_s); amplitudes by linear solve."""
    lags = _lags(kmax, lag0)
    scale = max(abs(C[1]), 1e-30)
    off = 0.0 if lag0 else (nv / N if correct else 0.0)
    ys = Wh @ ((C[lags] + off) / scale)

    def solve(p):
        X = Wh @ _basis(p[0], p[1], lags, N, dt, correct)
        A, *_ = np.linalg.lstsq(X, ys, rcond=None)
        return X, A

    def res(p):
        X, A = solve(p)
        return np.concatenate([X @ A - ys, [max(0.0, -A[0]) * 10.0]])  # slow amplitude positive

    lo = [np.log(2 * dt), 0.01]
    hi = [np.log(max(N * dt / 3, 4 * dt)), umax]
    best = None
    for ts, u in starts:
        p0 = [np.clip(np.log(ts), lo[0] + 1e-6, hi[0] - 1e-6), u]
        try:
            r = optimize.least_squares(res, p0, bounds=(lo, hi), x_scale=[1.0, 0.1])
        except (ValueError, FloatingPointError):
            continue
        if best is None or r.cost < best.cost:
            best = r
    _, A = solve(best.x)
    return best.x, A * scale, lags, 2 * best.cost


def _tau_int(C, dt, c=5.0):
    """Integrated autocorrelation time from lags >= 1 with an automatic window (starting value only)."""
    rho = C[1:] / C[1]
    tint = 0.5 + np.cumsum(rho)
    w = np.nonzero(np.arange(1, len(rho) + 1) >= c * tint)[0]
    w = w[0] if len(w) else len(rho) - 1
    return max(dt * tint[w], 3 * dt)


def fit_slow(C, N, nb, dt, lag0=False, correct=True, kcap=None):
    """Slow timescale from the averaged autocovariance C(0..kcap) of nb independent contrasts of one level.

    Returns dict(tau, se_log, tau_f, A, nv, kmax).
    """
    kcap = kcap or len(C) - 1
    tau = min(_tau_int(C, dt), N * dt / 6)
    kmax = int(np.clip(4 * tau / dt, 30, kcap))
    nv = 0.0
    A, taus = [C[1], 0.0], [tau, tau / 5]
    for _ in range(2):
        lags = _lags(kmax, lag0)
        Wh = _whiten(_bartlett(C, N, nb, dt, A, taus, lags, kmax) / max(C[1], 1e-30) ** 2)
        # fast part kept fast (tau_f <= 0.25 tau_s) unless the data reject that by more than 3 sigma (chi2 gain > 9)
        narrow = _fit_once(C, N, dt, kmax, nv, lag0, correct, [(tau, 0.08)], Wh, 0.25)
        p, A, lags, chi2 = narrow
        if chi2 > len(lags) + 2 * np.sqrt(2 * len(lags)):  # the wide fit is tried only when the narrow one is poor
            wide = _fit_once(C, N, dt, kmax, nv, lag0, correct, [(tau, 0.5)], Wh, 0.9)
            if chi2 - wide[3] > 9:
                p, A, lags, chi2 = wide
        tau = float(np.exp(p[0]))
        taus = [tau, tau * p[1]]
        nv = max(C[0] - (A[0] + A[1]), 0.0)
        kmax = int(np.clip(4 * tau / dt, 30, kcap))
    out = dict(tau=tau, tau_f=taus[1], A=[float(A[0]), float(A[1])], nv=float(nv), kmax=kmax)
    out["se_log"] = _se_log(C, N, nb, dt, p, A, kmax, nv, lag0, correct)
    return out


def _se_log(C, N, nb, dt, p, A, kmax, nv, lag0, correct):
    """Sandwich standard error of log tau_s for the weighted fit (weights from the same Bartlett covariance)."""
    lags = _lags(kmax, lag0)
    theta = np.array([p[0], p[0] + np.log(p[1]), A[0], A[1]])

    def f(th):
        return expected_acov(th[2:], np.exp(th[:2]), lags, N, dt, nv, correct)

    J = np.empty((len(lags), 4))
    for j in range(4):
        h = 1e-5 * max(abs(theta[j]), 1.0)
        tp, tm = theta.copy(), theta.copy()
        tp[j] += h
        tm[j] -= h
        J[:, j] = (f(tp) - f(tm)) / (2 * h)
    Sig = _bartlett(C, N, nb, dt, A, np.exp(theta[:2]), lags, kmax)
    Wh = _whiten(Sig)
    Jw = Wh @ J
    cov = np.linalg.pinv(Jw.T @ Jw) @ Jw.T @ Wh @ Sig @ Wh.T @ Jw @ np.linalg.pinv(Jw.T @ Jw)
    return float(np.sqrt(max(cov[0, 0], 0.0)))


def estimate_levels(counts, b, d, dt=PAR["dt"], lag0=False, correct=True, series=None):
    """tau (s) and se of log tau for levels 0..d. `series`: use this (m, N) array for every level instead of contrasts."""
    N = counts.shape[1]
    kcap = min(N // 4, int(6.0 / dt))
    tau, se = np.zeros(d + 1), np.zeros(d + 1)
    for lev in range(d + 1):
        X = series if series is not None else level_contrasts(counts, b, d, lev)
        C = mean_acov(X.astype(np.float64), kcap)
        r = fit_slow(C, N, X.shape[0], dt, lag0, correct, kcap)
        tau[lev], se[lev] = r["tau"], r["se_log"]
    return tau, se


def decide(tau, lo=LO, hi=HI):
    r = tau[-1] / tau[0]
    return "falls" if r < lo else ("rises" if r > hi else "flat")


# ---------------------------------------------------------------- validation
def _r(x, n=4):
    return np.round(np.asarray(x, float), n).tolist()


def _agg(taus, ses, exact, truth, intended, drop_top=False):
    """Summary over seeds. drop_top: levels 0..d-1 only (the mean over all modules is unchanged by a permutation)."""
    taus, ses = np.array(taus), np.array(ses)
    if drop_top:
        taus, ses, exact = taus[:, :-1], ses[:, :-1], np.asarray(exact)[:-1]
        truth = decide(exact)
    lr = np.log(taus / exact)
    dec = [decide(t) for t in taus]
    ratio = taus[:, -1] / taus[:, 0]
    return dict(
        n=len(dec),
        mean_log_err=_r(lr.mean(0)),  # log(estimate / exact), per level
        rms_log_err=_r(np.sqrt((lr**2).mean(0))),
        sd_log_tau=_r(lr.std(0, ddof=1)),
        mean_se_log=_r(ses.mean(0)),
        z_sd=_r((lr / ses).std(0, ddof=1)),
        ratio_median=_r(np.median(ratio)),  # top over bottom level (levels d-1 and 0 when drop_top)
        log_ratio_mean=_r(np.log(ratio).mean()),
        ratio_q05_q95=_r(np.quantile(ratio, [0.05, 0.95])),
        frac_correct=_r(np.mean([x == intended for x in dec])),
        frac_matching_exact=_r(np.mean([x == truth for x in dec])),
        decisions={k: dec.count(k) for k in ("rises", "flat", "falls")},
    )


def _task(arg):
    """One simulated record (one condition, one seed), estimated at every duration."""
    b, d, R, a_lr, tau_max, cv, ci, seed, durations, controls = arg
    par, dt = PAR, PAR["dt"]
    K = circuit(b, d, a_lr, CONDS[ci][1], tau_max, par)
    ns = noise_scale_for_cv(K, b, d, cv, par)
    rng = np.random.default_rng([seed, ci, d, int(round(R * 100))])
    counts = poisson_counts(simulate_rates(K, b, d, int(round(max(durations) / dt)), dt, par, ns, rng), par, dt, rng)
    out = {}
    for T in durations:
        cs = counts[:, : int(round(T / dt))]
        o = out.setdefault(T, {})
        o["main"] = estimate_levels(cs, b, d, dt)
        if controls:
            o["permuted"] = estimate_levels(cs[rng.permutation(b**d)], b, d, dt)
            o["lag0"] = estimate_levels(cs, b, d, dt, lag0=True)
            o["nocorr"] = estimate_levels(cs, b, d, dt, correct=False)
            o["single"] = estimate_levels(cs, b, d, dt, series=cs[:1])
    return ci, seed, out


def run_shard(b, d, R, seeds, durations, controls, tau_max, cv, workers=1):
    """Raw estimates for seeds x three conditions; circuits as in `circuit`, ladder range R at c/a = 0.5 r*."""
    a_lr = a_lr_for_range(b, d, R, tau_max)
    tasks = [(b, d, R, a_lr, tau_max, cv, ci, s, durations, controls) for ci in range(len(CONDS)) for s in seeds]
    if workers > 1:
        import multiprocessing as mp

        with mp.get_context("fork").Pool(workers) as pool:
            done = list(pool.imap_unordered(_task, tasks))
    else:
        done = [_task(t) for t in tasks]
    res = dict(b=b, d=d, R=R, a_lr=a_lr, tau_max=tau_max, cv=cv, conds={})
    for ci, (cname, x) in enumerate(CONDS):
        K = circuit(b, d, a_lr, x, tau_max)
        slow, fast, osc = exact_levels(K, b, d, PAR["tE"], PAR["tI"])
        raw = {}
        for c2, seed, out in sorted(done, key=lambda t: t[1]):
            if c2 != ci:
                continue
            for T, o in out.items():
                for key, (tau, se) in o.items():
                    r = raw.setdefault(str(T), {}).setdefault(key, {"seed": [], "tau": [], "se": []})
                    r["seed"].append(seed)
                    r["tau"].append(tau.tolist())
                    r["se"].append(se.tolist())
        res["conds"][cname] = dict(
            c_over_a=x, exact_tau=slow.tolist(), exact_fast=fast.tolist(), slow_oscillatory=osc,
            exact_ratio=float(slow[-1] / slow[0]), exact_decision=decide(slow), intended=INTENDED[cname],
            det_range=float(ladder_range(K, b, d)), raw=raw)
    return res


def aggregate(shards):
    """Merge raw shards of equal (b, d, R) and summarise; then the answer table."""
    groups = {}
    for s in shards:
        groups.setdefault((s["b"], s["d"], s["R"], s["cv"], s["tau_max"]), []).append(s)
    points = []
    for (b, d, R, _, _), ss in sorted(groups.items()):
        pt = dict(b=b, d=d, R=R, a_lr=_r(ss[0]["a_lr"], 5), tau_max=ss[0]["tau_max"], cv=ss[0]["cv"], conds={})
        for cname, _ in CONDS:
            c0 = ss[0]["conds"][cname]
            entry = {k: v for k, v in c0.items() if k != "raw"}
            for k in ("exact_tau", "exact_fast"):
                entry[k] = _r(entry[k])
            entry["det_range"] = _r(entry["det_range"])
            entry["exact_ratio"] = _r(entry["exact_ratio"])
            entry["exact_ratio_levels_dm1_to_0"] = _r(entry["exact_tau"][-2] / entry["exact_tau"][0])
            entry["durations"] = {}
            for T in c0["raw"]:
                entry["durations"][T] = {}
                for key in c0["raw"][T]:
                    seeds = sorted(s_ for sh in ss if key in sh["conds"][cname]["raw"].get(T, {})
                                   for s_ in sh["conds"][cname]["raw"][T][key]["seed"])
                    assert len(seeds) == len(set(seeds)), "duplicate seeds"
                    taus = [t for sh in ss if key in sh["conds"][cname]["raw"].get(T, {})
                            for t in sh["conds"][cname]["raw"][T][key]["tau"]]
                    ses = [t for sh in ss if key in sh["conds"][cname]["raw"].get(T, {})
                           for t in sh["conds"][cname]["raw"][T][key]["se"]]
                    entry["durations"][T][key] = _agg(taus, ses, np.array(entry["exact_tau"]), entry["exact_decision"],
                                                      entry["intended"], drop_top=key == "permuted")
                    entry["durations"][T][key]["seeds"] = [seeds[0], seeds[-1]]
            pt["conds"][cname] = entry
        points.append(pt)
    return dict(points=points, answer=answer(points))


def answer(points, level=0.95):
    """Per d and duration: smallest R (of those run) with every condition decided right in >= level of seeds."""
    table = {}
    for p in points:
        if (p["cv"], p["tau_max"]) != (0.2, 0.5):  # sensitivity runs are reported in `points` only
            continue
        durs = p["conds"]["r*"]["durations"]
        for T in durs:
            if "main" not in durs[T]:
                continue
            fr = {c: p["conds"][c]["durations"][T]["main"]["frac_correct"] for c in p["conds"]}
            ok = min(fr.values()) >= level
            truth_ok = all(p["conds"][c]["exact_decision"] == p["conds"][c]["intended"] for c in p["conds"])
            table.setdefault(f"d={p['d']}", {}).setdefault(T, []).append(
                dict(R=p["R"], frac_correct=fr, all_ok=bool(ok and truth_ok), exact_matches_intended=truth_ok))
    out = {}
    for dk, byT in table.items():
        out[dk] = {}
        for T, rows in sorted(byT.items(), key=lambda kv: float(kv[0])):
            good = [r["R"] for r in sorted(rows, key=lambda r: r["R"]) if r["all_ok"]]
            out[dk][T] = dict(smallest_R_all_ok=min(good) if good else None, rows=sorted(rows, key=lambda r: r["R"]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="raw estimates for one (d, R) and a range of seeds")
    r.add_argument("--d", type=int, required=True)
    r.add_argument("--R", type=float, required=True)
    r.add_argument("--b", type=int, default=2)
    r.add_argument("--seeds", default="100:200")
    r.add_argument("--durations", default="10,30,100,300")
    r.add_argument("--tau-max", type=float, default=0.5)
    r.add_argument("--cv", type=float, default=0.2, help="std of a module's E rate over its base rate")
    r.add_argument("--controls", action="store_true")
    r.add_argument("--workers", type=int, default=2)
    r.add_argument("--out", required=True)
    m = sub.add_parser("merge", help="summarise raw shard files into the json")
    m.add_argument("shards", nargs="+")
    m.add_argument("--out", required=True)
    m.add_argument("--commit", default="", help="commit of the frozen estimator, recorded in the json")
    a = ap.parse_args()
    if a.cmd == "run":
        lo, hi = map(int, a.seeds.split(":"))
        t0 = time.time()
        res = run_shard(a.b, a.d, a.R, range(lo, hi), [float(x) for x in a.durations.split(",")],
                        a.controls, a.tau_max, a.cv, a.workers)
        res["seeds"] = [lo, hi]
        res["seconds"] = time.time() - t0
        Path(a.out).write_text(json.dumps(res))
        print(f"d={a.d} R={a.R} seeds {lo}:{hi} done in {res['seconds']:.0f} s -> {a.out}")
    else:
        out = aggregate([json.loads(Path(p).read_text()) for p in a.shards])
        out["config"] = dict(PAR, conds=[c for c, _ in CONDS], limits=[LO, HI], estimator_commit=a.commit,
                             decision="top (level d, mean over modules) over bottom (level 0) timescale; rises > 1.25, "
                                      "falls < 0.8; permuted control uses levels d-1 and 0",
                             unit="seconds; log errors are log(estimate / exact) per level 0..d")
        pts = ",\n".join(json.dumps(p, separators=(",", ":")) for p in out["points"])
        Path(a.out).write_text('{"config":%s,\n"answer":%s,\n"points":[\n%s\n]}\n' % (
            json.dumps(out["config"], separators=(",", ":")), json.dumps(out["answer"], separators=(",", ":")), pts))
        print(f"merged {len(a.shards)} shards -> {a.out}")


if __name__ == "__main__":
    main()
