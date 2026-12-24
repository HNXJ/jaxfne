"""Fixed points of a designed network's mean rates, from the measured transfer functions without linearization.

For every E rate ``x`` the I rate that is consistent with it is solved first; ``F(x)`` is then the E rate that the
total input produces. ``F(x) = x`` are the fixed points: the lowest stable one is the working point, the next
one above it is the tipping point beyond which the rates run away to a high state.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

from design import TAU_S, Phi  # noqa: E402
from scipy.optimize import brentq  # noqa: E402


def fixed_points(design: dict, table: dict, row: dict, trim=(0.0, 0.0), n: int = 400):
    """Return ``(x, F(x), r_I(x), fixed points)``; ``trim`` are relative changes of the total excitation."""
    we, wi = table["meta"]["we"], table["meta"]["wi"]
    z = {k: np.array(v) for k, v in table.items() if k != "meta"}
    e_cell = design["args"]["e_cell"]
    pE = Phi(z["ge"], z["gi"], z[e_cell], z[e_cell + "_se"])
    pI = Phi(z["ge"], z["gi"], z["PV"], z["PV_se"])
    unit = TAU_S * we
    gEx = row["ext_events_per_s_E"] * unit + trim[0] * design["Ge_E"]
    gIx = row["ext_events_per_s_I"] * unit + trim[1] * design["Ge_I"]
    jEE, jIE = sum(row["k_EE"]) * unit, sum(row["k_EI_from_E"]) * unit
    jEI, jII = row["k_IE"] * wi * TAU_S, row["k_II"] * wi * TAU_S
    ge_hi, gi_hi = z["ge"][-1], z["gi"][-1]
    x_max = min((ge_hi - gEx) / jEE, 19.0)
    x = np.linspace(0.2, x_max, n)
    F, rI = np.full(n, np.nan), np.full(n, np.nan)
    for i, xe in enumerate(x):
        ge = gIx + jIE * xe
        if ge > ge_hi:
            break
        f = lambda r: np.exp(pI.ln(ge, min(jII * r, gi_hi))) - r  # noqa: B023, E731
        hi = gi_hi / jII
        if f(0.0) * f(hi) > 0:
            break
        rI[i] = brentq(f, 0.0, hi)
        if jEI * rI[i] > gi_hi:
            break
        F[i] = np.exp(pE.ln(gEx + jEE * xe, jEI * rI[i]))
    h = F - x
    ok = np.isfinite(h[:-1]) & np.isfinite(h[1:]) & (np.sign(h[:-1]) != np.sign(h[1:]))
    pts = []
    for i in np.flatnonzero(ok):
        t = h[i] / (h[i] - h[i + 1])
        pts.append((float(x[i] + t * (x[i + 1] - x[i])), "stable" if h[i] > 0 else "tipping"))
    return x, F, rI, pts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("table", type=Path)
    ap.add_argument("designs", type=Path, nargs="+", help="json files of design.py")
    ap.add_argument("--extra", type=float, default=0.0, help="relative change of the excitation of all E cells")
    a = ap.parse_args()
    table = json.loads(a.table.read_text())
    for path in a.designs:
        d = json.loads(path.read_text())
        print(f"{path.name}: r* {d['r_star']:.2f}, B {d['B']:.2f}, D {d['D']:.2f}")
        for row in d["rows"]:
            x, F, rI, pts = fixed_points(d, table, row, (a.extra, 0.0))
            seen = x[np.isfinite(F)]
            txt = ", ".join(f"{p:.1f} Hz ({k})" for p, k in pts) or "none"
            print(f"  C/A {row['ratio_over_r_star']:g} r*: fixed points {txt}; searched up to {seen[-1]:.1f} Hz")


if __name__ == "__main__":
    main()
