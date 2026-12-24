"""Modes of a self-similar (tree) network: closed form against direct numerics.

Modules are leaves of a b-ary tree of depth d. A module receives total coupling k_h = k0 rho^h from
the modules whose lowest common ancestor with it is h levels up (h = 0: itself), spread evenly.
Claims under test, for tau dx/dt = -x + W x + noise:
  lambda_l = sum_{h<=l} k_h - k_{l+1}/(b-1),  multiplicity (b-1) b^(d-l-1), l = 0..d-1
  lambda_d = sum_{h<=d} k_h,                  multiplicity 1
  with k0 = g (1-rho): 1-lambda_l = (1-g) + g rho^(l+1) (1 + (1-rho)/(b-1))
  spectrum of one module between the fastest and slowest corner, at g = 1:
  S(f) ~ f^-alpha, alpha = 2 - ln b / ln(1/rho), for rho^2 < 1/b
"""
import numpy as np


def coupling(b, d, k):
    n = b ** d
    idx = np.arange(n)
    level = np.zeros((n, n), int)
    for h in range(1, d + 1):
        level += (idx[:, None] // b ** (h - 1)) != (idx[None, :] // b ** (h - 1))
    counts = np.array([1] + [(b - 1) * b ** (h - 1) for h in range(1, d + 1)])
    return (np.asarray(k) / counts)[level]


def modes(b, d, k):
    k = np.asarray(k, float)
    lam = [k[: l + 1].sum() - k[l + 1] / (b - 1) for l in range(d)] + [k.sum()]
    mult = [(b - 1) * b ** (d - l - 1) for l in range(d)] + [1]
    return np.array(lam), np.array(mult)


print("1. eigenvalues, closed form against numpy")
for b, d, rho, g in ((2, 7, 0.6, 0.9), (4, 4, 0.25, 1.0), (4, 4, 0.4, 0.95), (3, 5, 0.3, -2.0)):
    k = g * (1 - rho) * rho ** np.arange(d + 1)
    lam, mult = modes(b, d, k)
    direct = np.sort(np.linalg.eigvalsh(coupling(b, d, k)))
    ours = np.sort(np.repeat(lam, mult))
    print(f"   b={b} d={d} rho={rho} g={g}: n={b ** d}, max error {np.abs(direct - ours).max():.1e}")

print("2. aperiodic exponent of one module, d large, g = 1 (global mode kept stable by the finite depth)")
tau = 10e-3
for b, rho in ((4, 0.25), (4, 0.125), (4, 0.35), (2, 0.5), (2, 0.25), (8, 0.125), (10, 0.2)):
    d = 14
    k = (1 - rho) * rho ** np.arange(d + 1)
    lam, mult = modes(b, d, k)
    leak = 1 - lam
    weight = mult / mult.sum()
    f = np.logspace(-9, 3, 4001)
    s = (weight / (leak ** 2 + (2 * np.pi * f[:, None] * tau) ** 2)).sum(1)
    lo, hi = leak[-4] / (2 * np.pi * tau), leak[3] / (2 * np.pi * tau)
    band = (f > lo) & (f < hi)
    slope = -np.polyfit(np.log(f[band]), np.log(s[band]), 1)[0]
    print(f"   b={b:2d} rho={rho:5.3f}: predicted {2 - np.log(b) / np.log(1 / rho):.3f}, fitted {slope:.3f} "
          f"over {np.log10(hi / lo):.1f} decades")

print("3. how much of the band survives away from criticality (b=4, rho=1/4, d=6)")
for g in (1.0, 0.999, 0.99, 0.95, 0.9, 0.5):
    b, d, rho = 4, 6, 0.25
    lam, mult = modes(b, d, g * (1 - rho) * rho ** np.arange(d + 1))
    print(f"   g={g}: tau_l/tau = {np.round(1 / (1 - lam), 1).tolist()}")
