"""Run one fractal genome without plasticity and save the spike counts of every module and cell type per bin."""

from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
import sys
import time
from pathlib import Path

import jax
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

from jaxfne.experimental_hpc import fractal_jdna as fj  # noqa: E402

assert "site-packages" not in sys.modules["jaxfne"].__file__, ("P-025: jaxfne resolved outside the repo", sys.modules["jaxfne"].__file__)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("genome", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--warm-s", type=float, default=0.5)
    ap.add_argument("--bin-ms", type=float, default=2.0)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--depth", type=int)
    ap.add_argument("--max-spikes", type=int, default=32768)
    ap.add_argument("--ramp", type=float, nargs="*", default=[],
                    help="external drive, relative to the genome's, in the first half seconds of the warm-up")
    a = ap.parse_args()
    g = fj.FractalGenome.load(a.genome)
    if a.seed is not None:
        g = dataclasses.replace(g, seed=a.seed)
    if a.depth is not None:
        g = g.with_depth(a.depth)
    sim = fj.FractalSim(g, fj.SimConfig(plasticity="off", v_init="spread", max_spikes=a.max_spikes))
    per_bin = int(round(a.bin_ms / g.dt_ms))
    chunk = int(round(500.0 / a.bin_ms))  # bins per call: half a simulated second

    def one_bin(st, _):
        before = st["mod_counts"]
        st, out = sim._chunk(st, per_bin)
        return st, (st["mod_counts"] - before, out["overflow_spikes"].sum(), out["overflow_range"].sum())

    run = jax.jit(lambda st: jax.lax.scan(one_bin, st, None, length=chunk), donate_argnums=(0,))
    st = sim.init()
    full = np.asarray(st["ext_thr"], np.float64)
    n_warm, n_meas = (int(np.ceil(s / 0.5)) for s in (a.warm_s, a.seconds))
    t0, kept, lost = time.time(), [], 0
    if len(a.ramp) >= n_warm and a.ramp:
        raise SystemExit("the ramp must end inside the warm-up")
    for i in range(n_warm + n_meas):
        if i <= len(a.ramp) and a.ramp:
            level = a.ramp[i] if i < len(a.ramp) else 1.0
            st["ext_thr"] = jax.numpy.asarray((full * level).astype(np.uint32))
        st, (c, o1, o2) = run(st)
        lost += int(o1.sum()) + int(o2.sum())
        c = np.asarray(c)
        r = c.sum((0, 1)) / (sim.net.n_modules * np.array(sim.net.type_count) * 0.5)
        if i < n_warm + 2 or i % 20 == 0:
            print(f"{0.5 * (i + 1):6.1f} s  rates {np.round(r, 2)} Hz  lost {lost}  ({time.time() - t0:.0f} s)", flush=True)
        if lost or not np.isfinite(np.asarray(st["V"])).all():
            raise SystemExit(f"stopped at {0.5 * (i + 1)} s: {lost} spikes not delivered or a voltage is not finite")
        if i >= n_warm:
            kept.append(c)
    counts = np.concatenate(kept).transpose(1, 2, 0)  # modules, types, bins
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
    rate = counts.sum((0, 2)) / (sim.net.n_modules * np.array(sim.net.type_count) * n_meas * 0.5)
    meta = {"genome": g.to_dict(), "git_sha": sha, "bin_ms": a.bin_ms, "seconds": n_meas * 0.5, "warm_s": n_warm * 0.5, "ramp": a.ramp,
            "rates_hz": rate.tolist(), "silent_cells": int((np.asarray(st["cell_counts"]) == 0).sum()),
            "n_synapses": int(sum(r.total for r in sim.net.rules)), "wall_s": time.time() - t0}
    np.savez_compressed(a.out, counts=counts.astype(np.int16), meta=json.dumps(meta))
    print("mean rates", np.round(rate, 3), "synapses", meta["n_synapses"], "silent", meta["silent_cells"])


if __name__ == "__main__":
    main()
