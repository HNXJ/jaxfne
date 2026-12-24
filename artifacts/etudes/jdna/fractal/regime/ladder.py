"""Slow count variance of every tree level: measured in a run, and predicted from single cells alone.

Measured. The E counts of the modules are projected on the orthonormal contrasts of each level (level ``l < d``:
differences between the parts of a block of ``b**(l+1)`` modules; level ``d``: the mean of all). The variance of a
contrast in windows of ``--window-ms``, divided by the mean count of a module in that window, is the Fano factor ``F_l``.
Independent Poisson modules give ``F_l = 1`` at every level.

Predicted. In the linear theory a contrast of level ``l`` obeys ``x = H(f) Lambda_l(f) x + noise``: ``Lambda_l`` holds the
slopes of the measured transfer functions times the design's connection shares, ``H`` the synaptic and membrane filters,
and the noise is the spiking of an unconnected cell with Fano factor ``f0`` (``transfer.fano``). At zero frequency

    F_l = [f0_E (1 + D)^2 + f0_I B^2 (r_I / N_I) / (r_E / N_E)] / det(1 - Lambda_l)^2 ,

so the ladder ``F_l / F_0`` is ``(det_0 / det_l)^2``. The window average integrates the same expression over frequency.
No quantity is fitted to the network. The mean rates of the run enter as measured (``at_point``): a gain that is caused
by presynaptic spikes grows in proportion to the presynaptic rate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

N_E, N_I = 800, 200
TAU_SYN, C_M, G_L = 5.0, 200.0, 10.0  # ms, pF, nS


def helmert(b: int) -> np.ndarray:
    """``(b - 1, b)`` orthonormal rows, each orthogonal to the constant vector."""
    H = np.zeros((b - 1, b))
    for m in range(1, b):
        H[m - 1, :m], H[m - 1, m] = 1.0, -m
        H[m - 1] /= np.sqrt(m * (m + 1))
    return H


def contrasts(x: np.ndarray, b: int, d: int, lev: int) -> np.ndarray:
    """Contrasts of level ``lev``, shape ``(count, bins)``, each a unit vector over the ``b**d`` modules."""
    n, bins = x.shape
    if lev == d:
        return x.sum(0, keepdims=True) / np.sqrt(n)
    child = x.reshape(n // b ** (lev + 1), b, b**lev, bins).sum(2) / np.sqrt(b**lev)
    return np.einsum("mc,jcn->jmn", helmert(b), child).reshape(-1, bins)


def measured(counts: np.ndarray, b: int, d: int, bin_ms: float, window_ms: float):
    """``F_l`` and the number of independent terms for every level; ``counts`` is ``(modules, bins)``."""
    k = int(round(window_ms / bin_ms))
    n = counts.shape[1] // k
    x = counts[:, : n * k].reshape(counts.shape[0], n, k).sum(2).astype(float)
    y = [contrasts(x, b, d, lev) for lev in range(d + 1)]
    return np.array([v.var(1, ddof=1).mean() for v in y]) / x.mean(), np.array([v.shape[0] * (n - 1) for v in y])


def at_point(design: dict, cells: dict, rates=None, in_network=(1.0, 1.0)) -> dict:
    """The design with the slopes and Fano factors of ``transfer.slopes`` / ``fano`` and the mean rates of a run.

    ``in_network``: slope of an E and of an inhibitory cell inside its network over that of an unconnected cell
    (``insitu_slope.py``). It multiplies every input of the cell, inhibition included, which was not measured on its own.
    """
    k_e, k_i = in_network
    a = design["args"]
    e, i = cells["E"], cells["I"]
    re0, ri0 = float(a["re"]), float(a["ri"])
    re, ri = (re0, ri0) if rates is None else map(float, rates)
    return {**design, "rates": (re, ri), "f0": (e["f0"], i["f0"]),
            "gain_a": k_e * e["recurrent"] / design["slopes_E"][0] * re / re0,
            "gain_c": k_i * i["recurrent"] / design["slopes_I"][0] * ri / ri0,
            "B": -k_e * (re / ri) * e["inhibition"], "D": -k_i * i["inhibition"]}


def couplings(design: dict, ratio: float, shuffled: bool = False):
    """E to E gain ``a[h]`` and E to I gain ``c[h]`` from tree distance ``h``."""
    a = design["args"]
    h = np.arange(1, a["d"] + 1)
    shape = np.array(a["b"] if shuffled else a["rho"], float) ** h  # shuffled: every module of the network alike
    shape = shape / shape.sum()
    far_e = a["al"] * shape
    ga, gc = design["gain_a"], design["gain_c"]
    return ga * np.concatenate([[a["a0"]], far_e]), gc * np.concatenate([[0.0], ratio * design["r_star"] * far_e])


def level_lambda(design: dict, ratio: float, lev: int, s, shuffled: bool = False, delays=(0.5, 0.5)):
    """``Lambda_l(s)`` for an array of ``s`` (1/ms), shape ``(len(s), 2, 2)``; ``delays``: ms at h = 0 and per level."""
    a, c = couplings(design, ratio, shuffled)
    b, d = design["args"]["b"], design["args"]["d"]
    s = np.atleast_1d(np.asarray(s, complex))
    lag = np.exp(-s[:, None] * (delays[0] + delays[1] * np.arange(d + 1)))
    use = np.concatenate([np.ones(lev + 1), np.zeros(d - lev)])
    if lev < d:
        use[lev + 1] = -1.0 / (b - 1)
    out = np.empty((s.size, 2, 2), complex)
    out[:, 0, 0], out[:, 1, 0] = (lag * a * use).sum(1), (lag * c * use).sum(1)
    out[:, 0, 1], out[:, 1, 1] = -design["B"] * lag[:, 0], -design["D"] * lag[:, 0]
    return out


def dets(design: dict, ratio: float, shuffled: bool = False) -> np.ndarray:
    """``det(1 - Lambda_l)`` at zero frequency: how far each level is from its critical point."""
    return np.array([np.linalg.det(np.eye(2) - level_lambda(design, ratio, lev, 0.0, shuffled)[0]).real
                     for lev in range(design["args"]["d"] + 1)])


def predicted(design: dict, ratio: float, shuffled: bool = False, window_ms: float | None = None) -> np.ndarray:
    """``F_l`` for every level: at zero frequency, or for counts in windows of ``window_ms``. ``design``: ``at_point``."""
    a, f0, (re, ri) = design["args"], design["f0"], design["rates"]
    rel = f0[1] * (ri / N_I) / (re / N_E)
    f = np.zeros(1) if window_ms is None else np.linspace(0.0, 0.25, 20001)  # 1/ms
    s = 2j * np.pi * f
    tau = [C_M / (G_L + design["Ge_E"] + a["gi_e"]), C_M / (G_L + design["Ge_I"] + a["gi_i"])]
    H = 1.0 / ((1 + s[:, None] * TAU_SYN) * (1 + s[:, None] * np.array(tau)))
    out = []
    for lev in range(a["d"] + 1):
        M = np.linalg.inv(np.eye(2) - H[:, :, None] * level_lambda(design, ratio, lev, s, shuffled))
        S = f0[0] * np.abs(M[:, 0, 0]) ** 2 + rel * np.abs(M[:, 0, 1]) ** 2
        if window_ms is None:
            out.append(S[0])
        else:  # variance of the count in a window over its mean: 2 T int_0^inf S(f) sinc(f T)^2 df
            w = 2 * window_ms * np.sinc(f * window_ms) ** 2
            out.append(np.trapezoid(S * w, f) + f0[0] * (1 - np.trapezoid(w, f)))
    return np.array(out)


def amplification(design: dict, ratio: float, shuffled: bool = False) -> np.ndarray:
    """``chi_l = (1 + D) / det_l``: steady E response of level ``l`` per unit of open-loop change on that level."""
    return (1 + design["D"]) / dets(design, ratio, shuffled)


def response(design: dict, ratio: float, shuffled: bool = False) -> np.ndarray:
    """Steady relative change of the E rate at tree distance ``h`` from a driven module, per unit of open-loop change.

    Level ``l`` amplifies its part of the input by ``chi_l``. The parts are projections on block means,
    so at ``r*``, where every ``chi_l`` is the same, they add up to the driven module alone.
    """
    b, d = design["args"]["b"], design["args"]["d"]
    chi = amplification(design, ratio, shuffled)
    out = np.zeros(d + 1)
    for h in range(d + 1):
        for lev in range(d + 1):
            out[h] += chi[lev] * ((h <= lev) / b**lev - (lev < d and h <= lev + 1) / b ** (lev + 1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("design", type=Path, help="json of design.py")
    ap.add_argument("cells", type=Path, help="json of slopes.py: precise slopes and Fano factors of single cells")
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--window-ms", type=float, default=500.0)
    a = ap.parse_args()
    design, cells = json.loads(a.design.read_text()), json.loads(a.cells.read_text())
    for path in a.runs:
        z = np.load(path)
        meta = json.loads(str(z["meta"]))
        g = meta["genome"]
        ratio = float(g["name"].split("_")[1][1:])
        F, dof = measured(z["counts"][:, 0, :], g["b"], g["d"], meta["bin_ms"], a.window_ms)
        shuffled = "shuffled" in g["name"]
        des = at_point(design, cells, meta["rates_hz"])
        print(f"{path.name}: rates {np.round(meta['rates_hz'], 2)}, {meta['seconds']:.0f} s")
        for label, v in (("measured F", F), ("1 SE", F * np.sqrt(2 / dof)),
                         ("predicted", predicted(des, ratio, shuffled, a.window_ms)),
                         ("determinant", dets(des, ratio, shuffled))):
            print(f"   {label:12s}" + " ".join(f"{x:7.2f}" for x in v))


if __name__ == "__main__":
    main()
