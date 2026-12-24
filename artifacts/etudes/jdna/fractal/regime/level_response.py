"""Measure how strongly every tree level amplifies its input: the response to a stimulus that lives on one level alone.

A pattern of level ``l < d`` gives the parts of every block of ``b**(l+1)`` modules the signs +1, -1 (and 0 for the rest) in
random order; level ``d`` drives all modules alike. A pair of 500 ms blocks raises the external drive of the E cells by
``gain`` (relative to the total excitation at the working point) times the pattern, then by minus the pattern. Half the
difference of the E counts, taken from 150 ms after each switch and projected on the pattern, is the response; changes of
even order in the stimulus drop out. The linear theory predicts

    response_l = gain * (slope of an unconnected cell) * chi_l ,    chi_l = (1 + D) / det_l   (``ladder.amplification``).

A network whose mean E rate passes three times its target has left the state the theory describes: the run stops there.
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


def pattern(b: int, d: int, lev: int, rng: np.random.Generator) -> np.ndarray:
    """``b**d`` values in {-1, 0, 1} whose projection on every level but ``lev`` is zero."""
    if lev == d:
        return np.ones(b**d)
    parts = np.zeros(b)
    parts[: b // 2], parts[b // 2 : 2 * (b // 2)] = 1.0, -1.0
    return np.concatenate([np.repeat(rng.permutation(parts), b**lev) for _ in range(b ** (d - lev - 1))])


def project(up: np.ndarray, down: np.ndarray, s: np.ndarray) -> float:
    """Relative response along ``s``: half the difference of the counts over their mean."""
    return float((up - down) @ s / (s @ s) / (up + down).mean())


def main() -> None:
    import jax

    from jaxfne.experimental_hpc import fractal_jdna as fj

    ap = argparse.ArgumentParser()
    ap.add_argument("genome", type=Path)
    ap.add_argument("design", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--repeats", type=int, default=10, help="pairs for each level")
    ap.add_argument("--gain", type=float, default=0.004)
    a = ap.parse_args()
    des = json.loads(a.design.read_text())
    g = dataclasses.replace(fj.FractalGenome.load(a.genome), seed=a.seed)
    sim = fj.FractalSim(g, fj.SimConfig(plasticity="off", v_init="spread", max_spikes=32768))
    n, n_e, n_mod = sim.net.n_modules, sim.net.type_count[0], sim.net.n_mod
    size = np.array(sim.net.type_count)
    st = sim.init()
    base = np.asarray(st["ext_thr"]).astype(np.float64)
    skip, rest = (int(round(x / g.dt_ms)) for x in (SKIP_MS, BLOCK_MS - SKIP_MS))
    # external events per second that carry the mean total excitation of an E cell, relative to the external rate
    unit = des["Ge_E"] / (g.module[0].ext_weight_nS * 5e-3) / g.module[0].ext_rate_hz

    @jax.jit
    def block(st):
        st, o1 = sim._chunk(st, skip)
        before = st["mod_counts"]
        st, o2 = sim._chunk(st, rest)
        lost = sum(o[k].sum() for o in (o1, o2) for k in ("overflow_spikes", "overflow_range"))
        return st, st["mod_counts"] - before, lost

    rng = np.random.default_rng(a.seed)
    levels = [-1] + [lev for _ in range(a.repeats) for lev in rng.permutation(g.d + 1)]  # -1: one unstimulated pair first
    out, rates, t0 = [], [], time.time()
    for k, lev in enumerate(levels):
        s = np.zeros(n) if lev < 0 else pattern(g.b, g.d, lev, rng)
        pair = []
        for sign in (1.0, -1.0):
            thr = base.copy()
            thr.reshape(n, n_mod)[:, :n_e] *= (1 + sign * a.gain * unit * s)[:, None]
            st["ext_thr"] = jax.numpy.asarray(np.minimum(np.round(thr), 2.0**32 - 1).astype(np.uint32))
            st, c, lost = block(st)
            if int(lost) or not np.isfinite(np.asarray(st["V"])).all():
                raise SystemExit(f"stopped in pair {k}: {int(lost)} spikes not delivered or a voltage is not finite")
            pair.append(np.asarray(c).astype(float))
            rate = pair[-1].sum(0) / (n * size * (BLOCK_MS - SKIP_MS) * 1e-3)
            if rate[0] > 3 * des["args"]["re"]:
                raise SystemExit(f"{g.name} seed {a.seed}: left the low state in pair {k} (level {lev}, sign {sign:+.0f}), rates {np.round(rate, 1)}")
        if k % 10 == 0:
            print(f"  pair {k} level {lev}: rates {np.round(rate, 2)}  ({time.time() - t0:.0f} s)", flush=True)
        if lev >= 0:
            out.append((lev, *(project(pair[0][:, q], pair[1][:, q], s) for q in range(2))))
            rates.append((pair[0] + pair[1]).sum(0) / (2 * n * size * (BLOCK_MS - SKIP_MS) * 1e-3))
    r = np.array(out)
    meta = {"genome": g.to_dict(), "gain": a.gain, "repeats": a.repeats, "rates_hz": np.mean(rates, 0).tolist(), "wall_s": time.time() - t0}
    np.savez_compressed(a.out, level=r[:, 0].astype(int), response=r[:, 1:], meta=json.dumps(meta))
    x = np.array([r[r[:, 0] == lev, 1] for lev in range(g.d + 1)])
    print(f"{g.name} seed {a.seed}: rates {np.round(meta['rates_hz'], 2)}, {meta['wall_s']:.0f} s; E response by level",
          np.round(x.mean(1), 4), "+-", np.round(x.std(1, ddof=1) / np.sqrt(a.repeats), 4), flush=True)


if __name__ == "__main__":
    main()
