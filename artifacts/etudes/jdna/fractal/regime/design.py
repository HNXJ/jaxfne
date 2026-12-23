"""From measured transfer functions to a genome whose level ladder is predicted before the run.

Input: the json of ``transfer.py`` and a working point. Rates near the point follow
``r = phi(Ge, Gi)``; the logarithmic slopes of ``phi`` give the coupling of the linear theory (EI_MODES.md):

    A_h = e_E * (share of E's excitation that comes from distance h)          e_E = d ln r_E / d ln Ge
    B   = -(r_E / r_I) d ln r_E / d ln Gi        (all inhibition is local and recurrent)
    C_h = (r_I / r_E) * e_I * (share of I's excitation from distance h)       D = -d ln r_I / d ln Gi

The shares set the in-degrees, the rest of the excitation is the external drive. Nothing is fitted to a network run.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

TAU_S = 5e-3
N_E, N_I = 800, 200


class Phi:
    """Smooth ``ln r`` over the measured grid, with the slopes at a point."""

    def __init__(self, ge, gi, rate, se):
        self.ge, self.gi = ge, gi
        self.rate = rate
        ln = np.log(np.maximum(rate, 1e-3))
        # weight = 1 / standard error of ln r; points without spikes carry almost no weight
        rel = np.where(rate > 0.05, np.maximum(se, 0.01) / np.maximum(rate, 0.05), 30.0)
        self.s = RectBivariateSpline(ge, gi, ln, kx=3, ky=3)
        self.rel = rel

    def ln(self, ge, gi, dx=0, dy=0):
        return float(self.s(ge, gi, dx=dx, dy=dy)[0, 0])

    def solve_ge(self, rate, gi):
        """Excitatory conductance that gives ``rate`` at inhibition ``gi``; None if outside the grid."""
        f = lambda g: self.ln(g, gi) - np.log(rate)  # noqa: E731
        grid = np.linspace(self.ge[0], self.ge[-1], 281)
        v = np.array([f(g) for g in grid])
        up = np.flatnonzero((v[:-1] < 0) & (v[1:] >= 0))
        return None if up.size == 0 else brentq(f, grid[up[-1]], grid[up[-1] + 1])

    def slopes(self, ge, gi, h=0.1):
        """Logarithmic slopes ``(d ln r/d ln ge, d ln r/d ln gi)`` by central differences over ``+-h`` of the point."""
        e = (self.ln(ge * (1 + h), gi) - self.ln(ge * (1 - h), gi)) / np.log((1 + h) / (1 - h))
        i = (self.ln(ge, gi * (1 + h)) - self.ln(ge, gi * (1 - h))) / np.log((1 + h) / (1 - h))
        return e, i


def ladder(a, c, B, D, b, d, tau_e, tau_i):
    """Slow eigenvalue (1/ms, negative = stable) and determinant per level from the 2x2 blocks."""
    K = [np.array([[a[0], -B], [c[0], -D]])] + [np.array([[a[h], 0.0], [c[h], 0.0]]) for h in range(1, d + 1)]
    out = []
    Ti = np.diag([1 / tau_e, 1 / tau_i])
    for lev in range(d + 1):
        L = sum(K[: lev + 1]) - (K[lev + 1] / (b - 1) if lev < d else 0.0)
        ev = np.linalg.eigvals(Ti @ (L - np.eye(2)))
        ev = ev[np.argsort(-ev.real)]
        out.append((ev[0], float(np.linalg.det(np.eye(2) - L))))
    return out


def genome(a, row, meta, w_rec: float, shuffled: bool):
    """The genome that realizes one row: local inhibition and E to E, long-range E to E and E to I."""
    from jaxfne.experimental_hpc.fractal_jdna import CellType, Conn, FractalGenome

    gain = meta["we"] / w_rec  # more, weaker synapses with the same mean conductance
    kE, kI = np.array(row["k_EE"]) * gain, np.array(row["k_EI_from_E"]) * gain

    def far(k):
        """``k0`` and ``rho`` that give in-degree ``k[h]`` at each level, or the same sum spread over all modules."""
        if not shuffled:
            return float(k[1] / a.rho), a.rho
        return float(k[1:].sum() / sum(a.b**h for h in range(1, a.d + 1))), float(a.b)

    (k0E, rE), (k0I, rI) = far(kE), far(kI)
    return FractalGenome(
        name=f"ladder_q{row['ratio_over_r_star']:g}" + ("_shuffled" if shuffled else ""),
        seed=a.seed, b=a.b, d=a.d, rho=a.rho,
        module=(
            CellType("E", a.e_cell, N_E, True, ext_rate_hz=round(row["ext_events_per_s_E"], 1), ext_weight_nS=meta["we"]),
            CellType("PV", "PV", N_I, False, ext_rate_hz=round(row["ext_events_per_s_I"], 1), ext_weight_nS=meta["we"]),
        ),
        conns=(
            Conn("E", "E", round(float(kE[0]), 2), w_rec, rho=0.0),
            Conn("E", "E", round(k0E, 4), w_rec, plastic=True, rho=rE, first_level=1),
            Conn("E", "PV", round(k0I, 4), w_rec, rho=rI, first_level=1),
            Conn("PV", "E", round(row["k_IE"], 2), meta["wi"], rho=0.0),
            Conn("PV", "PV", round(row["k_II"], 2), meta["wi"], rho=0.0),
        ),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("table", type=Path)
    ap.add_argument("--e-cell", default="PV", help="cell parameters of the E population (PV: no adaptation)")
    ap.add_argument("--re", type=float, default=4.0)
    ap.add_argument("--ri", type=float, default=8.0)
    ap.add_argument("--gi-e", type=float, default=9.0)
    ap.add_argument("--gi-i", type=float, default=9.0)
    ap.add_argument("--a0", type=float, default=0.15, help="local E to E gain")
    ap.add_argument("--al", type=float, default=1.2, help="long-range E to E gain, all levels h >= 1")
    ap.add_argument("--ratios", type=float, nargs="+", default=[0.5, 1.0, 2.0], help="C/A of the long range over r*")
    ap.add_argument("--b", type=int, default=2)
    ap.add_argument("--d", type=int, default=5)
    ap.add_argument("--rho", type=float, default=0.6)
    ap.add_argument("--tau", type=float, nargs=2, default=(10.0, 10.0), help="rate time constants of E and I (ms), assumed")
    ap.add_argument("--w-rec", type=float, default=0.05, help="weight (nS) of a recurrent excitatory synapse")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--genomes", type=Path, help="folder for one genome per ratio and the shuffled control of the first")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    z = json.loads(a.table.read_text())
    meta = z.pop("meta")
    z = {k: np.array(v) for k, v in z.items()}
    pE = Phi(z["ge"], z["gi"], z[a.e_cell], z[a.e_cell + "_se"])
    pI = Phi(z["ge"], z["gi"], z["PV"], z["PV_se"])
    geE, geI = pE.solve_ge(a.re, a.gi_e), pI.solve_ge(a.ri, a.gi_i)
    if geE is None or geI is None:
        raise SystemExit(f"no excitation on the grid gives these rates: Ge_E {geE}, Ge_I {geI}")
    eE, iE = pE.slopes(geE, a.gi_e)
    eI, iI = pI.slopes(geI, a.gi_i)
    B, D = -(a.re / a.ri) * iE, -iI
    r_star = (1 + D) / B
    print(f"working point: Ge_E {geE:.2f} nS, Ge_I {geI:.2f} nS; slopes E ({eE:.2f}, {iE:.2f}), I ({eI:.2f}, {iI:.2f})")
    print(f"B {B:.2f}, D {D:.2f}, critical ratio r* {r_star:.2f}")
    syn = TAU_S * 1.0
    k_ei = a.gi_e / (a.ri * meta["wi"] * syn)
    k_ii = a.gi_i / (a.ri * meta["wi"] * syn)
    shape = np.array([a.rho**h for h in range(1, a.d + 1)])
    shape /= shape.sum()
    rows = []
    for q in a.ratios:
        al = np.concatenate([[a.a0], a.al * shape])
        cl = np.concatenate([[0.0], q * r_star * a.al * shape])
        fE, fI = al.sum() / eE, cl.sum() * (a.re / a.ri) / eI
        lev = ladder(al, cl, B, D, a.b, a.d, *a.tau)
        tau_l = [-1.0 / e.real if e.real < 0 else float("inf") for e, _ in lev]
        osc = [abs(e.imag) * 1e3 / (2 * np.pi) for e, _ in lev]
        kE = al / eE * geE / (a.re * meta["we"] * syn)  # in-degree from each distance
        kI = cl * (a.re / a.ri) / eI * geI / (a.re * meta["we"] * syn)
        row = {
            "ratio_over_r_star": q, "recurrent_share_E": fE, "recurrent_share_I": fI,
            "k_EE": kE.tolist(), "k_EI_from_E": kI.tolist(), "k_IE": k_ei, "k_II": k_ii,
            "ext_events_per_s_E": geE * (1 - fE) / (meta["we"] * syn),
            "ext_events_per_s_I": geI * (1 - fI) / (meta["we"] * syn),
            "tau_ms": tau_l, "freq_Hz": osc, "det": [x for _, x in lev],
        }
        rows.append(row)
        print(f"C/A = {q:g} r*: recurrent share E {fE:.2f}, I {fI:.2f}; in-degree E<-E {kE.sum():.0f}, I<-E {kI.sum():.0f}, "
              f"E<-I {k_ei:.0f}, I<-I {k_ii:.0f}; external {row['ext_events_per_s_E']:.0f} and {row['ext_events_per_s_I']:.0f} /s")
        print("   tau by level (ms): " + " ".join(f"{t:.1f}" for t in tau_l) + " | Hz: " + " ".join(f"{f:.0f}" for f in osc))
    if a.genomes:
        a.genomes.mkdir(parents=True, exist_ok=True)
        for g in [genome(a, r, meta, a.w_rec, False) for r in rows] + [genome(a, rows[0], meta, a.w_rec, True)]:
            g.save(a.genomes / f"{g.name}.json")
    if a.json:
        args = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
        a.json.write_text(json.dumps({"args": args, "B": B, "D": D, "r_star": r_star, "Ge_E": geE, "Ge_I": geI,
                                      "slopes_E": [eE, iE], "slopes_I": [eI, iI], "rows": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
