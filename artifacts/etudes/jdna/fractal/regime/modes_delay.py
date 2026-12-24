"""Modes of a designed network with synaptic filter, membrane filter and delays, level by level.

The rate response of population ``a`` to input from ``h`` is taken as ``K_ab(h) exp(-s d_h) / ((1 + s tau_syn)(1 + s tau_a))``
with ``tau_a = C / (gL + Ge + Gi)``, the membrane time constant at the working point (assumed; not fitted). The modes of
level ``l`` are the zeros of ``det(1 - H(s) Lambda_l(s))``. A zero with a positive real part means that the working
point is unstable although the static theory allows it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

TAU_SYN, C_M, G_L = 5.0, 200.0, 10.0


def level_matrix(row, d, args, r_star, B, D, delay_ms):
    """``Lambda_l(s)`` as a function of ``s`` for every level."""
    b, depth, rho = args["b"], args["d"], args["rho"]
    shape = np.array([rho**h for h in range(1, depth + 1)])
    shape /= shape.sum()
    a = np.concatenate([[args["a0"]], args["al"] * shape])
    c = np.concatenate([[0.0], row["ratio_over_r_star"] * r_star * args["al"] * shape])

    def K(h, s):
        m = np.array([[a[h], 0.0], [c[h], 0.0]], complex)
        if h == 0:
            m[:, 1] = (-B, -D)
        return m * np.exp(-s * delay_ms[h])

    def lam(lev, s):
        m = sum(K(h, s) for h in range(lev + 1))
        return m - K(lev + 1, s) / (b - 1) if lev < depth else m

    return lam


def zeros(det, re=(-0.35, 0.25), im=(0.0, 1.3)):
    """Zeros of ``det`` in the box (1/ms) by Newton from a grid of starts."""
    found = []
    for x in np.linspace(*re, 13):
        for y in np.linspace(*im, 14):
            s = complex(x, y)
            for _ in range(60):
                f = det(s)
                g = (det(s + 1e-6) - det(s - 1e-6)) / 2e-6
                if g == 0 or not np.isfinite(g):
                    break
                step = f / g
                s -= step if abs(step) < 0.1 else 0.1 * step / abs(step)
                if abs(step) < 1e-12:
                    break
            if abs(det(s)) < 1e-9 and s.imag > -1e-9 and all(abs(s - q) > 1e-5 for q in found):
                found.append(s)
    return sorted(found, key=lambda q: -q.real)


def analyse(design: dict, delay_base=0.5, delay_level=0.5):
    args = design["args"]
    gi = {"E": args["gi_e"], "I": args["gi_i"]}
    tau = np.array([C_M / (G_L + design["Ge_E"] + gi["E"]), C_M / (G_L + design["Ge_I"] + gi["I"])])
    delays = [delay_base + delay_level * h for h in range(args["d"] + 1)]
    out = []
    for row in design["rows"]:
        lam = level_matrix(row, design, args, design["r_star"], design["B"], design["D"], delays)
        levels = []
        for lev in range(args["d"] + 1):
            def det(s, lev=lev):
                H = np.diag(1.0 / ((1 + s * TAU_SYN) * (1 + s * tau)))
                return np.linalg.det(np.eye(2) - H @ lam(lev, s))

            z = zeros(det)
            slow = next((q for q in z if abs(q.imag) < 1e-6), None)
            fast = next((q for q in z if q.imag > 0.05), None)
            levels.append((slow, fast))
        out.append((row["ratio_over_r_star"], levels))
    return tau, out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("designs", type=Path, nargs="+")
    a = ap.parse_args()
    for path in a.designs:
        d = json.loads(path.read_text())
        tau, res = analyse(d)
        print(f"{path.name}: D {d['D']:.2f}, membrane {tau[0]:.1f} (E) and {tau[1]:.1f} ms (I)")
        for q, levels in res:
            slow = " ".join("  none" if s is None else f"{-1 / s.real:6.1f}" for s, _ in levels)
            osc = " ".join("  none" if f is None else f"{f.imag * 1e3 / (2 * np.pi):4.0f}/{-1 / f.real:+.0f}" for _, f in levels)
            print(f"  C/A {q:g} r*: slow (ms) by level {slow} | oscillation Hz/decay ms {osc}")


if __name__ == "__main__":
    main()
