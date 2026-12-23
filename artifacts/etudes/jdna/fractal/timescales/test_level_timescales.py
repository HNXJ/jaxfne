"""Checks of level_timescales.py: bias formula, exact recovery, simulator against theory, controls that must fail."""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import linalg, optimize, signal

sys.path.insert(0, str(Path(__file__).resolve().parent))
import level_timescales as lt  # noqa: E402

PAR = lt.PAR
DT = PAR["dt"]


def _truth(K, b, d, lev, scale=1.0):
    """Exact amplitudes and timescales of the E-rate autocovariance (counts^2) of level `lev`."""
    L = lt.eim.blocks(K, b, d)[lev][0]
    Ti = np.diag([1 / PAR["tE"], 1 / PAR["tI"]])
    S = Ti @ np.diag([PAR["r0"] / PAR["NE"], PAR["rI"] / PAR["NI"]]) @ Ti * scale**2
    M = Ti @ (L - np.eye(2))
    P = linalg.solve_continuous_lyapunov(M, -S) * (PAR["NE"] * DT) ** 2
    lam, V = np.linalg.eig(M)
    return (V[0, :] * (np.linalg.inv(V) @ P)[:, 0]).real, -1 / lam.real


def test_mean_removal_bias_formula():
    rng = np.random.default_rng(0)
    tau, N, n = 0.5, 2000, 3000
    r = np.exp(-DT / tau)
    w = rng.standard_normal((n, N)) * np.sqrt(1 - r * r)
    w[:, 0] = rng.standard_normal(n)
    x = signal.lfilter([1.0], [1.0, -r], w, axis=-1)
    C = np.array([lt.mean_acov(x[i : i + 1], 300) for i in range(n)])
    lags = np.array([1, 50, 150, 300])
    se = C[:, lags].std(0) / np.sqrt(n)
    formula = lt.expected_acov([1.0], [tau], lags, N, DT)
    naive = np.exp(-lags * DT / tau)
    assert np.all(np.abs(C.mean(0)[lags] - formula) < 4 * se + 2e-3)
    assert np.abs(C.mean(0)[300] - naive[3]) > 0.05  # uncorrected value is off at the longest lag: control


def test_exact_autocovariance_gives_exact_timescale_every_level():
    b, d = 2, 4
    a = lt.a_lr_for_range(b, d, 3.0, 0.5)
    for _, x in lt.CONDS:
        K = lt.circuit(b, d, a, x, 0.5)
        exact = lt.exact_levels(K, b, d, PAR["tE"], PAR["tI"])[0]
        for lev in range(d + 1):
            A, tau = _truth(K, b, d, lev)
            N = 100000
            lags = np.arange(2001)
            C = lt.expected_acov(A, tau, lags, N, DT, 8.0)
            C[0] = A.sum() + 8.0
            fit = lt.fit_slow(C, N, 1, DT, kcap=2000)
            assert abs(fit["tau"] / exact[lev] - 1) < 2e-3


def test_single_exponential_is_not_exact():
    """Fitting one exponential to lags 1..4 tau of the exact autocovariance is off by more than 2 % at some level."""
    b, d = 2, 4
    a = lt.a_lr_for_range(b, d, 3.0, 0.5)
    K = lt.circuit(b, d, a, 2.0, 0.5)
    exact = lt.exact_levels(K, b, d, PAR["tE"], PAR["tI"])[0]
    worst = 0.0
    for lev in range(d + 1):
        A, tau = _truth(K, b, d, lev)
        k = np.arange(1, int(4 * exact[lev] / DT))
        C = sum(a_ * np.exp(-k * DT / t) for a_, t in zip(A, tau))
        p, _ = optimize.curve_fit(lambda k, a_, t: a_ * np.exp(-k * DT / t), k, C, p0=[C[0], exact[lev]])
        worst = max(worst, abs(p[1] / exact[lev] - 1))
    assert worst > 0.02


def test_simulator_matches_theory():
    b, d = 2, 3
    a = lt.a_lr_for_range(b, d, 3.0, 0.5)
    K = lt.circuit(b, d, a, 0.5, 0.5)
    ns = lt.noise_scale_for_cv(K, b, d, 0.2)
    rng = np.random.default_rng(3)
    N = 100000
    rates = lt.simulate_rates(K, b, d, N, DT, PAR, ns, rng)
    assert abs(rates.std(1).mean() / (0.2 * PAR["r0"]) - 1) < 0.1
    x = rates.astype(np.float64) * (PAR["NE"] * DT)
    for lev in (0, 1):  # levels with several contrasts; the top level has one record and sampling error near 7 %
        X = lt.level_contrasts(x, b, d, lev)
        C = lt.mean_acov(X, 400)
        A, tau = _truth(K, b, d, lev, ns)
        th = lt.expected_acov(A, tau, np.array([1, 100, 400]), N, DT)
        assert np.all(np.abs(C[[1, 100, 400]] - th) < 0.08 * th[0])


def test_estimator_and_controls_on_one_circuit():
    """Main estimate is within 25 % at every level and calls rises; permuted modules, lag 0 and one module fail."""
    b, d = 2, 4
    a = lt.a_lr_for_range(b, d, 4.0, 0.5)
    K = lt.circuit(b, d, a, 0.5, 0.5)
    exact = lt.exact_levels(K, b, d, PAR["tE"], PAR["tI"])[0]
    ns = lt.noise_scale_for_cv(K, b, d, 0.2)
    rng = np.random.default_rng(11)
    counts = lt.poisson_counts(lt.simulate_rates(K, b, d, 100000, DT, PAR, ns, rng), PAR, DT, rng)
    tau, _ = lt.estimate_levels(counts, b, d, DT)
    assert np.all(np.abs(tau / exact - 1) < 0.25)
    assert lt.decide(tau) == "rises"
    perm, _ = lt.estimate_levels(counts[rng.permutation(b**d)], b, d, DT)
    # the mean over all modules is unchanged by a permutation, so compare the contrast levels 0 and d-1
    assert abs(np.log(perm[d - 1] / perm[0])) < abs(np.log(tau[d - 1] / tau[0])) / 2  # level order vanishes
    single, _ = lt.estimate_levels(counts, b, d, DT, series=counts[:1])
    assert lt.decide(single) != "rises"
    lag0, _ = lt.estimate_levels(counts, b, d, DT, lag0=True)
    assert np.abs(np.log(lag0 / exact)).mean() > np.abs(np.log(tau / exact)).mean()  # lag 0 adds bias


def test_standard_error_and_spread_on_a_known_process():
    """150 records of one timescale in white noise: the stated error is the spread, near that of the best estimator."""
    tau, N, nb = 0.1, 20000, 4
    r = np.exp(-DT / tau)
    rng = np.random.default_rng(5)
    est, se = [], []
    for _ in range(150):
        w = rng.standard_normal((nb, N)) * np.sqrt(1 - r * r)
        w[:, 0] = rng.standard_normal(nb)
        x = signal.lfilter([1.0], [1.0, -r], w, axis=-1) + 0.3 * rng.standard_normal((nb, N))
        fit = lt.fit_slow(lt.mean_acov(x, 2000), N, nb, DT)
        est.append(np.log(fit["tau"] / tau))
        se.append(fit["se_log"])
        assert fit["kmax"] == int(np.clip(4 * fit["tau"] / DT, 30, 2000))
        assert fit["tau_f"] <= 0.9 * fit["tau"]
    sd, best = np.std(est, ddof=1), np.sqrt(2 * tau / (N * nb * DT))  # the second: noise-free record of one exponential
    assert 0.75 < np.mean(se) / sd < 1.33
    assert abs(np.mean(est)) < 3 * sd / np.sqrt(150) + 0.02
    assert 0.85 * best < sd < 2.5 * best  # 1.9; with weights that ignore the covariance of the lags 6.4


def test_summary_on_hand_made_estimates():
    exact = np.array([0.1, 0.2, 0.4])
    taus = [[0.1, 0.2, 0.4], [0.1, 0.2, 0.2], [0.2, 0.2, 0.1]]  # top over bottom 4, 2, 0.5
    out = lt._agg(taus, np.full((3, 3), 0.5), exact, "rises", "rises")
    assert out["ratio_median"] == 2.0 and out["decisions"] == {"rises": 2, "flat": 0, "falls": 1}
    assert out["frac_correct"] == pytest.approx(2 / 3, abs=1e-4)
    np.testing.assert_allclose(out["mean_log_err"], np.array([1, 0, -3]) * np.log(2) / 3, atol=1e-4)
    low = lt._agg(taus, np.full((3, 3), 0.5), exact, "rises", "rises", drop_top=True)  # levels 1 and 0: 2, 2, 1
    assert low["ratio_median"] == 2.0 and low["decisions"] == {"rises": 2, "flat": 1, "falls": 0}


def test_answer_needs_every_condition():
    def point(R, right, top="rises"):
        conds = {c: {"durations": {"100": {"main": {"frac_correct": f}}}, "exact_decision": lt.INTENDED[c], "intended": lt.INTENDED[c]}
                 for c, f in zip(lt.INTENDED, right)}
        conds["0.5r*"]["exact_decision"] = top
        return {"d": 4, "R": R, "cv": 0.2, "tau_max": 0.5, "conds": conds}

    pts = [point(1.5, (1.0, 1.0, 1.0), top="flat"), point(2.0, (1.0, 0.94, 1.0)), point(3.0, (0.95, 0.95, 0.96)), point(4.0, (1.0, 1.0, 1.0))]
    out = lt.answer(pts)["d=4"]["100"]
    assert out["smallest_R_all_ok"] == 3.0
    assert [r["all_ok"] for r in out["rows"]] == [False, False, True, True]
