"""Open-loop slope of the cells while they sit in their network, to compare with unconnected cells (``slopes.py``).

In every module and every cell type a random half of the cells gets its external drive raised by ``gain`` (relative to the
total excitation at the working point) and the other half lowered. The rates of a module then stay the same to first order, so no
recurrent input changes, and the difference between the halves over their mean is ``gain`` times the open-loop slope. The halves
are drawn anew for every pair of blocks, and each half gets both signs once, which removes the cells' own differences.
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

BLOCK_MS, SKIP_MS = 500.0, 150.0


def halves(size, n_modules: int, rng: np.random.Generator) -> np.ndarray:
    """``(n_modules, cells)`` signs that sum to zero over every cell type of every module (types of even size)."""
    out = []
    for n in size:
        if n % 2:
            raise ValueError(f"a cell type of odd size {n} has no balanced halves")
        s = np.repeat([1.0, -1.0], n // 2)
        out.append(np.array([rng.permutation(s) for _ in range(n_modules)]))
    return np.concatenate(out, axis=1)


def main() -> None:
    import jax

    from jaxfne.experimental_hpc import fractal_jdna as fj

    ap = argparse.ArgumentParser()
    ap.add_argument("genome", type=Path)
    ap.add_argument("design", type=Path)
    ap.add_argument("cells", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--pairs", type=int, default=12)
    ap.add_argument("--gain", type=float, default=0.01)
    a = ap.parse_args()
    des, cells = json.loads(a.design.read_text()), json.loads(a.cells.read_text())
    g = dataclasses.replace(fj.FractalGenome.load(a.genome), seed=a.seed)
    sim = fj.FractalSim(g, fj.SimConfig(plasticity="off", v_init="spread", max_spikes=32768))
    n, size = sim.net.n_modules, sim.net.type_count
    edge = np.concatenate([[0], np.cumsum(size)])
    st = sim.init()
    base = np.asarray(st["ext_thr"]).astype(np.float64).reshape(n, -1)
    skip, rest = (int(round(x / g.dt_ms)) for x in (SKIP_MS, BLOCK_MS - SKIP_MS))
    unit = [des[k] / (c.ext_weight_nS * 5e-3) / c.ext_rate_hz for k, c in zip(("Ge_E", "Ge_I"), g.module)]

    @jax.jit
    def block(st):
        st, o1 = sim._chunk(st, skip)
        before = st["cell_counts"]
        st, o2 = sim._chunk(st, rest)
        return st, st["cell_counts"] - before, sum(o[k].sum() for o in (o1, o2) for k in ("overflow_spikes", "overflow_range"))

    rng = np.random.default_rng(a.seed)
    out, rates, t0 = [], [], time.time()
    for k in range(-1, a.pairs):  # pair -1 is a warm-up
        s = halves(size, n, rng)
        change = np.concatenate([s[:, edge[q]:edge[q + 1]] * unit[q] for q in range(2)], axis=1)
        diff, total = np.zeros(2), np.zeros(2)
        for sign in (1.0, -1.0):
            st["ext_thr"] = jax.numpy.asarray(np.minimum(np.round(base * (1 + sign * a.gain * change)), 2.0**32 - 1).astype(np.uint32).ravel())
            st, c, lost = block(st)
            if int(lost):
                raise SystemExit(f"{int(lost)} spikes not delivered in pair {k}")
            c = np.asarray(c).reshape(n, -1).astype(float)
            for q in range(2):
                part = slice(edge[q], edge[q + 1])
                diff[q] += sign * (c[:, part] * s[:, part]).sum()
                total[q] += c[:, part].sum()
        rate = total / (n * np.array(size) * 2 * (BLOCK_MS - SKIP_MS) * 1e-3)
        if rate[0] > 3 * des["args"]["re"]:
            raise SystemExit(f"{g.name} seed {a.seed}: left the low state in pair {k}, rates {np.round(rate, 1)}")
        if k >= 0:
            out.append(diff / total / a.gain)
            rates.append(rate)
    x, single = np.array(out), np.array([cells[k]["external"] for k in ("E", "I")])
    mean, se = x.mean(0), x.std(0, ddof=1) / np.sqrt(a.pairs)
    res = {"genome": g.name, "seed": a.seed, "gain": a.gain, "pairs": a.pairs, "rates_hz": np.mean(rates, 0).tolist(), "slope": mean.tolist(),
           "se": se.tolist(), "unconnected": single.tolist(), "ratio": (mean / single).tolist(), "wall_s": round(time.time() - t0, 1)}
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    print(f"{g.name} seed {a.seed}: rates {np.round(res['rates_hz'], 2)}, slope E, I {np.round(mean, 2)} +- {np.round(se, 2)}, unconnected {np.round(single, 2)}, "
          f"ratio {np.round(mean / single, 3)}  ({res['wall_s']:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
