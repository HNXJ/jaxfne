"""Check the closed-form modes of a self-similar E-I tree against direct linear algebra.

A module is one E and one I rate. Modules are leaves of a b-ary tree of depth d; the coupling a module
receives in total from distance h is the 2x2 matrix K_h (row = target, column = source), spread evenly
over the (b-1) b^(h-1) modules at that distance. Long-range (h >= 1) sources are E alone.

    T dx/dt = -x + W x + noise,   T = diag(tau_E, tau_I) in every module

Claims under test (each has a control that must fail):
 1. The spectrum of T^-1 (W - 1) is the union over levels l of the 2x2 blocks
    Lambda_l = sum_{h<=l} K_h - K_{l+1}/(b-1), multiplicity (b-1) b^(d-l-1), and Lambda_d = sum K_h, once.
 2. det(1 - Lambda_l) = (1-A_l)(1+D) + B C_l is that of one population with coupling
    k_h = a_h - c_h B/(1+D), scaled by (1+D).
 3. The slow rate of level l is det_l / (tau_E (1+D) + tau_I (1-A_l)) to first order in det_l.
 4. Long-range drive onto I at c/a = (1+D)/B makes every level's determinant equal; above it the order inverts.
 5. At det_d = 0 the slow mode is reached without oscillation only if tau_I B C_d < tau_E (1+D)^2.
 6. A module's low-frequency spectrum falls with alpha = 2 - ln b / ln(1/rho), as for one population.
"""
import json
import sys

import numpy as np


def height(i, j, b):
    h = 0
    while i != j:
        i, j, h = i // b, j // b, h + 1
    return h


def full_matrix(K, b, d):
    n = b**d
    W = np.zeros((2 * n, 2 * n))
    for i in range(n):
        for j in range(n):
            h = height(i, j, b)
            W[2 * i:2 * i + 2, 2 * j:2 * j + 2] = K[h] / (1 if h == 0 else (b - 1) * b**(h - 1))
    return W


def blocks(K, b, d):
    out, acc = [], np.zeros((2, 2))
    for l in range(d):
        acc = acc + K[l]
        out.append((acc - K[l + 1] / (b - 1), (b - 1) * b**(d - l - 1)))
    out.append((acc + K[d], 1))
    return out


def couplings(d, rho, a0, c0, a, c, B, D):
    """Local block plus long-range E sources with a_h = a (1-rho) rho^(h-1), c_h likewise."""
    K = [np.array([[a0, -B], [c0, -D]])]
    for h in range(1, d + 1):
        f = (1 - rho) * rho**(h - 1)
        K.append(np.array([[a * f, 0.0], [c * f, 0.0]]))
    return K


def match(x, y):
    """Largest distance in a greedy one-to-one matching of two sets of complex numbers."""
    y, worst = list(y), 0.0
    for v in x:
        k = int(np.argmin([abs(v - w) for w in y]))
        worst = max(worst, abs(v - y.pop(k)))
    return worst


def dets(K, b, d):
    return np.array([np.linalg.det(np.eye(2) - L) for L, _ in blocks(K, b, d)])


def tune_top(p, d, rho, target):
    """Local a0 that puts det_d at ``target``: det is linear in a0 with slope -(1+D)."""
    K = couplings(d, rho, 0.0, p["c0"], p["a"], p["c"], p["B"], p["D"])
    return (np.linalg.det(np.eye(2) - sum(K)) - target) / (1 + p["D"])


def module_spectrum(K, b, d, tE, tI, w):
    """Power of one module's E rate for unit white noise on every E and I cell."""
    S = np.zeros_like(w)
    for l, (L, _) in enumerate(blocks(K, b, d)):
        weight = (b - 1) / b**(l + 1) if l < d else 1 / b**d
        for k, om in enumerate(w):
            G = np.linalg.inv(np.diag([1j * om * tE, 1j * om * tI]) + np.eye(2) - L)
            S[k] += weight * np.sum(np.abs(G[0])**2)
    return S


def main():
    rng = np.random.default_rng(0)
    out = {}

    # 1. eigenvalues, with a control that drops the sibling term
    worst, control = 0.0, np.inf
    for b, d in ((2, 5), (3, 3), (4, 3), (5, 2)):
        for _ in range(3):
            K = [rng.normal(size=(2, 2)) for _ in range(d + 1)]
            Ti = np.diag([1 / 20.0, 1 / 10.0])
            n = b**d
            direct = np.linalg.eigvals(np.kron(np.eye(n), Ti) @ (full_matrix(K, b, d) - np.eye(2 * n)))
            form = np.concatenate([np.tile(np.linalg.eigvals(Ti @ (L - np.eye(2))), m) for L, m in blocks(K, b, d)])
            worst = max(worst, match(direct, form))
            acc, bad = np.zeros((2, 2)), []
            for l in range(d + 1):
                acc = acc + K[l]
                bad.append(np.tile(np.linalg.eigvals(Ti @ (acc - np.eye(2))), (b - 1) * b**(d - l - 1) if l < d else 1))
            control = min(control, match(direct, np.concatenate(bad)))
    out["1_eigenvalue_error_per_ms"] = worst
    out["1_control_without_sibling_term"] = control

    # 2. determinant equals that of one population with k_h, scaled by (1+D)
    worst = 0.0
    for _ in range(200):
        b, d, rho = int(rng.integers(2, 6)), int(rng.integers(2, 6)), rng.uniform(0.1, 0.9)
        a0, c0, a, c, B, D = rng.uniform(0, 3, 6)
        K = couplings(d, rho, a0, c0, a, c, B, D)
        k = [m[0, 0] - m[1, 0] * B / (1 + D) for m in K]
        lam = [sum(k[:l + 1]) - k[l + 1] / (b - 1) for l in range(d)] + [sum(k)]
        worst = max(worst, np.max(np.abs(dets(K, b, d) - (1 + D) * (1 - np.array(lam)))))
    out["2_determinant_error"] = worst

    # 3 to 6 on one circuit family
    base = {"c0": 1.5, "a": 0.6, "c": 0.2, "B": 1.2, "D": 0.5}
    tE, tI = 20.0, 10.0
    b, d, rho = 2, 10, 0.4
    a0 = tune_top(base, d, rho, 1e-4)
    K = couplings(d, rho, a0, base["c0"], base["a"], base["c"], base["B"], base["D"])
    Ti = np.diag([1 / tE, 1 / tI])
    exact = np.array([-np.max(np.linalg.eigvals(Ti @ (L - np.eye(2))).real) for L, _ in blocks(K, b, d)])
    first = np.array([np.linalg.det(np.eye(2) - L) / (tE * (1 + base["D"]) + tI * (1 - L[0, 0])) for L, _ in blocks(K, b, d)])
    rel = np.abs(first / exact - 1)
    out["3_det_by_level"] = dets(K, b, d).tolist()
    out["3_relative_error_of_slow_rate_by_level"] = rel.tolist()
    out["3_timescale_ms_by_level"] = (1 / exact).tolist()
    out["3_ratio_of_successive_timescales_levels_4_to_7"] = (exact[4:7] / exact[5:8]).tolist()
    out["3_expected_ratio"] = 1 / rho

    crit = (1 + base["D"]) / base["B"]
    signs = {}
    for name, ratio in (("half", 0.5 * crit), ("critical", crit), ("double", 2 * crit)):
        p = dict(base, c=base["a"] * ratio)
        a0r = tune_top(p, d, rho, 0.3)
        dd = dets(couplings(d, rho, a0r, p["c0"], p["a"], p["c"], p["B"], p["D"]), b, d)
        signs[name] = {"c_over_a": ratio, "det_level0_minus_top": float(dd[0] - dd[-1])}
    out["4_order_of_levels"] = signs

    osc = []
    for tau_i in np.geomspace(1.0, 200.0, 60):
        A_top, C_top = sum(m[0, 0] for m in K), sum(m[1, 0] for m in K)
        predicted = tau_i * base["B"] * C_top < tE * (1 + base["D"])**2
        # the top block at det = 0+: stable (slow, real) or already unstable (oscillation came first)
        L = np.array([[A_top, -base["B"]], [C_top, -base["D"]]])
        ev = np.linalg.eigvals(np.diag([1 / tE, 1 / tau_i]) @ (L - np.eye(2)))
        osc.append((bool(predicted), bool(np.max(ev.real) < 0)))
    out["5_agree"] = f"{sum(p == q for p, q in osc)} of {len(osc)}; both outcomes present: {len(set(osc)) == 2}"

    slopes = {}
    for b, rho, d in ((2, 0.5, 14), (2, 0.4, 12), (3, 1 / 3, 10), (3, 0.25, 9), (4, 0.3, 9)):
        for label, c in (("net_excitatory", base["c"]), ("at_critical_ratio", base["a"] * crit)):
            p = dict(base, c=c)
            K = couplings(d, rho, tune_top(p, d, rho, 1e-9), p["c0"], p["a"], p["c"], p["B"], p["D"])
            r = np.array([-np.max(np.linalg.eigvals(Ti @ (L - np.eye(2))).real) for L, _ in blocks(K, b, d)])
            if label == "net_excitatory":
                lo, hi = r[d - 2], r[2]
            w = np.geomspace(lo * 3, hi / 3, 60)
            S = module_spectrum(K, b, d, tE, tI, w)
            slopes[f"b={b} rho={rho:.3f} {label}"] = {
                "fitted": float(-np.polyfit(np.log(w), np.log(S), 1)[0]),
                "formula": 2 - np.log(b) / np.log(1 / rho), "decades": float(np.log10(w[-1] / w[0]))}
    out["6_slopes"] = slopes

    # 7. the critical ratio is the detailed balance of Li and Wang (2022): delta = mu_EE/mu_IE - w_EI/(w_II + 1/beta_I)
    bE, bI, wII, muIE = 0.066, 0.351, 12.5, 25.5
    for name, wEI, muEE in (("main_model", 19.7, 33.7), ("strong_amplification", 25.2, 51.5)):
        B, D, a, c = bE * wEI, bI * wII, bE * muEE, bI * muIE
        delta = muEE / muIE - wEI / (wII + 1 / bI)
        out[f"7_li_wang_{name}"] = {"delta": delta, "net_fraction_of_long_range_EE": 1 - (c / a) * B / (1 + D),
                                    "same_from_delta": delta * muIE / muEE}

    json.dump(out, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
