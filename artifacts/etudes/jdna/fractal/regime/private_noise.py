"""The noise source of a cell inside its network, measured from the spike counts of single cells. Nothing is fitted to a level.

The count of every cell in windows of 500 ms is regressed on the E and the inhibitory count of its module. The residual variance over the mean count
is ``F_private``. It holds the source ``f`` and what the private spike noise of the presynaptic cells adds through their synapses:

    F_private_E = f_E + P_EI F_private_I + P_EE F_private_E ,    F_private_I = f_I + P_II F_private_I + P_IE F_private_E

``P`` = (slope in the network * share of the input)^2 * spread * r_post / (K r_pre). Written before the first run (2026-12-22), the prediction was: if the
linear theory only lacks the right sources, f_E is at most 0.55 and f_I lies between 0.58 and 0.78, the values the count variances ask for
(``sources.py``), against 0.80 and 0.63 to 0.66 of unconnected cells. If f_E is near 0.8, the theory misses something other than the strength of the sources.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

from sources import SPREAD  # noqa: E402


def private_fano(parts):
    """``parts``: counts (window, module, cell) of the E and of the inhibitory cells. Returns ``F_private``, its error over modules and the plain Fano factor."""
    windows, n = parts[0].shape[:2]
    priv, se, raw = [], [], []
    for p in parts:
        v = np.empty(n)
        for m in range(n):
            X = np.stack([np.ones(windows), parts[0][:, m].mean(1), parts[1][:, m].mean(1)], 1).astype(float)
            Y = p[:, m].astype(float)
            R = Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0]
            v[m] = (R**2).sum() / (windows - 3) / (p.shape[2] - 1) / Y.mean()
        priv.append(float(v.mean()))
        se.append(float(v.std(ddof=1) / np.sqrt(n)))
        raw.append(float(p.var(0, ddof=1).mean() / p.mean()))
    return priv, se, raw


def gains(cells: dict, row: dict, k, rates) -> dict:
    """``P`` of the module text; ``row``: the degrees and shares of the genome in the design, ``k``: slopes in the network over unconnected ones."""
    e, i, r = cells["E"], cells["I"], rates[0] / rates[1]
    return {"EI": (k[0] * e["inhibition"]) ** 2 * SPREAD * r / row["k_IE"],
            "EE": (k[0] * e["recurrent"] * row["recurrent_share_E"]) ** 2 * SPREAD / sum(row["k_EE"]),
            "II": (k[1] * i["inhibition"]) ** 2 * SPREAD / row["k_II"],
            "IE": (k[1] * i["recurrent"] * row["recurrent_share_I"]) ** 2 * SPREAD / r / sum(row["k_EI_from_E"])}


def source(priv, P: dict) -> tuple[float, float]:
    return priv[0] - P["EI"] * priv[1] - P["EE"] * priv[0], priv[1] - P["II"] * priv[1] - P["IE"] * priv[0]


def main() -> None:
    import jax

    from jaxfne.experimental_hpc import fractal_jdna as fj

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("genome", "design", "cells", "in_network"):
        ap.add_argument(x, type=Path)
    ap.add_argument("--seconds", type=float, default=40.0)
    ap.add_argument("--window-ms", type=float, default=500.0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    g = dataclasses.replace(fj.FractalGenome.load(a.genome), seed=1)
    design, cells = json.loads(a.design.read_text()), json.loads(a.cells.read_text())
    sim = fj.FractalSim(g, fj.SimConfig(plasticity="off", v_init="spread", max_spikes=32768))
    n, size = sim.net.n_modules, sim.net.type_count
    steps = int(round(a.window_ms / g.dt_ms))

    @jax.jit
    def window(st):
        before = st["cell_counts"]
        st, o = sim._chunk(st, steps)
        return st, st["cell_counts"] - before, o["overflow_spikes"].sum() + o["overflow_range"].sum()

    t0, st, C = time.time(), sim.init(), []
    for i in range(2 + int(a.seconds * 1e3 / a.window_ms)):  # the first two windows are a warm-up
        st, c, lost = window(st)
        if int(lost):
            raise SystemExit(f"{int(lost)} spikes not delivered in window {i}")
        if i >= 2:
            C.append(np.asarray(c).reshape(n, -1).astype(np.float32))
    C = np.stack(C)
    parts = [C[:, :, : size[0]], C[:, :, size[0]: size[0] + size[1]]]
    rates = [float(p.mean()) / (a.window_ms * 1e-3) for p in parts]
    priv, se, raw = private_fano(parts)
    row = next(r for r in design["rows"] if r["ratio_over_r_star"] == float(g.name.split("_")[1][1:]))
    P = gains(cells, row, json.loads(a.in_network.read_text())["ratio"], rates)
    f = source(priv, P)
    f0 = [cells["E"]["f0"], cells["I"]["f0"]]
    res = {"genome": g.name, "seed": 1, "window_ms": a.window_ms, "windows": len(C), "rates_hz": rates, "F_single_cell": raw, "F_private": priv,
           "F_private_se": se, "P": P, "f_E": f[0], "f_I": f[1], "f0": f0, "wall_s": round(time.time() - t0, 1)}
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    print(f"{g.name}: rates {np.round(rates, 2)}; Fano of single cells {np.round(raw, 3)}, private {np.round(priv, 3)} +- {np.round(se, 3)}; "
          f"source f_E {f[0]:.3f}, f_I {f[1]:.3f} (unconnected {np.round(f0, 3)}); {res['wall_s']} s", flush=True)


if __name__ == "__main__":
    main()
