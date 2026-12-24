"""Run a fractal JDNA genome at a given size in chunks and write a JSON receipt (criteria 6, 8, 9).

    XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 python run_scale.py --genome genome_v1.json --cells 16000 \
        --seconds 1.0 --plasticity byte --out receipt_16k.json

``--cells`` must equal ``cells_per_module * b**d`` of the genome; the depth is taken from it. The receipt
is rewritten after every chunk, so an interrupted run leaves its last complete chunk.
"""

from __future__ import annotations

import argparse
import hashlib
import dataclasses
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import jax
import jax.numpy as jnp

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from jaxfne.experimental_hpc import fractal_jdna as fj  # noqa: E402

assert "site-packages" not in sys.modules["jaxfne"].__file__, ("P-025: jaxfne resolved outside the repo", sys.modules["jaxfne"].__file__)


def _git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except Exception:  # not a git checkout
        return "unknown"


def _whash(state) -> dict:
    """sha256 of the weight bytes of every plastic rule, read back in chunks."""
    out = {}
    for rid, W in state["W"].items():
        h = hashlib.sha256()
        for s in range(0, W.shape[0], 1 << 26):
            h.update(np.asarray(W[s : s + (1 << 26)]).tobytes())
        out[str(rid)] = h.hexdigest()
    return out


def _wstats(state) -> dict:
    """Mean byte and the fractions at the two bounds, per plastic rule (byte weights only)."""
    out = {}
    for rid, W in state["W"].items():
        if W.dtype != jnp.uint8:
            continue
        out[str(rid)] = {
            "mean_byte": float(jnp.mean(W, dtype=jnp.float32)),
            "frac_at_0": float(jnp.mean(W == 0)), "frac_at_255": float(jnp.mean(W == 255)),
        }
    return out


def _mem() -> dict:
    stats = jax.devices()[0].memory_stats() or {}
    return {k: int(stats[k]) for k in ("bytes_in_use", "peak_bytes_in_use", "bytes_limit") if k in stats}


def _level_rates(counts: np.ndarray, net: fj.CompiledNet, seconds: float) -> dict:
    """Rate in Hz of each type per tree level: mean and range over the blocks of ``b**level`` modules."""
    g = net.genome
    out = {}
    for lvl in range(g.d + 1):
        size = g.b**lvl
        blocks = counts.reshape(net.n_modules // size, size, -1).sum(axis=1)
        for ti, c in enumerate(g.module):
            r = blocks[:, ti] / (size * c.count * seconds)
            out[f"{c.name}@level{lvl}"] = {
                "mean_hz": float(r.mean()), "min_hz": float(r.min()), "max_hz": float(r.max()),
                "n_blocks": int(r.size),
            }
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--genome", required=True)
    ap.add_argument("--cells", type=int, required=True)
    ap.add_argument("--seconds", type=float, default=1.0, help="measured simulated seconds")
    ap.add_argument("--warmup-s", type=float, default=0.0, help="simulated seconds run before the measured window")
    ap.add_argument("--chunk-ms", type=float, default=100.0)
    ap.add_argument("--plasticity", default="byte", choices=["off", "float", "byte"])
    ap.add_argument("--seed", type=int, default=None, help="wiring seed; default: the genome's")
    ap.add_argument("--max-spikes", type=int, default=32768, help="per source type and step")
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", action="append", default=[], help="genome field override, name=json")
    args = ap.parse_args(argv)

    genome = fj.FractalGenome.load(args.genome)
    over = {}
    for item in args.set:
        key, val = item.split("=", 1)
        over[key] = json.loads(val)
    if args.seed is not None:
        over["seed"] = args.seed
    if over:
        genome = dataclasses.replace(genome, **over)
    n_mod = sum(c.count for c in genome.module)
    if args.cells % n_mod or round(np.log(args.cells // n_mod) / np.log(genome.b), 9) % 1:
        raise SystemExit(f"--cells {args.cells} is not {n_mod} * {genome.b}**d")
    genome = genome.with_depth(int(round(np.log(args.cells // n_mod) / np.log(genome.b))))

    receipt: dict = {
        "git_sha": _git_sha(), "argv": sys.argv, "genome": genome.to_dict(), "seed": genome.seed,
        "plasticity": args.plasticity, "dtype": args.dtype, "jax": jax.__version__,
        "device": str(jax.devices()[0]),
        "env": {k: os.environ.get(k) for k in ("XLA_PYTHON_CLIENT_MEM_FRACTION",
                                               "XLA_PYTHON_CLIENT_PREALLOCATE")},
        "status": "started",
    }
    out_path = Path(args.out)

    def write():
        out_path.write_text(json.dumps(receipt, indent=2) + "\n")

    t0 = time.perf_counter()
    cfg = fj.SimConfig(dtype=args.dtype, plasticity=args.plasticity, block=args.block,
                       max_spikes=args.max_spikes, v_init="spread")
    sim = fj.FractalSim(genome, cfg)
    net = sim.net
    state = sim.init()
    jax.block_until_ready(state)
    receipt["n_cells"] = net.n_cells
    receipt["n_synapses"] = net.n_synapses
    receipt["n_plastic_synapses"] = sum(r.total for r in net.rules if r.plastic)
    receipt["in_degrees"] = [dataclasses.asdict(x) for x in net.in_degrees]
    print("level conn  src->dst   wanted  realized")
    for x in net.in_degrees:
        print(f"{x.level:5d} {x.conn:4d}  {x.src}->{x.dst}  {x.wanted:8.2f}  {x.realized:6d}" + ("" if x.kept else f"  DROPPED ({x.reason})"))
    receipt["rules"] = [
        {"rid": r.rid, "level": r.level, "src": genome.module[r.src].name,
         "dst": genome.module[r.dst].name, "k_in": r.k_in, "k_out": r.k_out, "delay_steps": r.delay,
         "plastic": r.plastic, "synapses": r.total} for r in net.rules
    ]
    receipt["genome_bytes"] = len(genome.to_json().encode())
    receipt["edge_list_bytes_12B"] = 12 * net.n_synapses
    receipt["plastic_weight_bytes"] = (
        receipt["n_plastic_synapses"] * (1 if args.plasticity == "byte" else 4)
        if args.plasticity != "off" else 0
    )
    receipt["build_s"] = time.perf_counter() - t0
    receipt["memory_after_build"] = _mem()
    receipt["weights_initial"] = _wstats(state)
    write()

    chunk_steps = max(1, int(round(args.chunk_ms / genome.dt_ms)))
    chunk_s = chunk_steps * genome.dt_ms * 1e-3
    n_warm = int(round(args.warmup_s / chunk_s))
    n_meas = max(1, int(round(args.seconds / chunk_s)))
    n_chunks = n_warm + n_meas
    receipt["window"] = {"warmup_s": n_warm * chunk_s, "measured_s": n_meas * chunk_s,
                         "chunk_steps": chunk_steps}
    t1 = time.perf_counter()
    compiled = sim._run.lower(state, chunk_steps).compile()
    receipt["compile_s"] = time.perf_counter() - t1
    receipt["memory_after_compile"] = _mem()
    write()

    n_types = len(genome.module)
    tot_spk = np.zeros(n_types, np.int64)
    tot_events = 0
    tot_ovf = 0
    base_counts = np.zeros((net.n_modules, n_types), np.int64)
    base_cells = np.zeros(net.n_cells, np.int64)
    wall_meas = 0.0
    wall_all = 0.0
    chunks = []
    for ci in range(n_chunks):
        t2 = time.perf_counter()
        state, out = compiled(state)
        jax.block_until_ready(out)
        dt_wall = time.perf_counter() - t2
        wall_all += dt_wall
        ns = np.asarray(out["n_spikes"], np.int64).sum(axis=0)
        ev = int(np.asarray(out["events"], np.int64).sum())
        ovf = int(np.asarray(out["overflow_spikes"], np.int64).sum()) + int(
            np.asarray(out["overflow_range"], np.int64).sum())
        tot_ovf += ovf
        finite = bool(np.isfinite(np.asarray(state["V"])).all())
        warm = ci < n_warm
        chunks.append({
            "chunk": ci, "warmup": warm, "wall_s": dt_wall, "events": ev, "overflow": ovf,
            "finite_V": finite,
            "rate_hz": {c.name: float(ns[i] / (c.count * net.n_modules * chunk_s))
                        for i, c in enumerate(genome.module)},
        })
        if warm:
            if ci == n_warm - 1:
                base_counts = np.asarray(state["mod_counts"], np.int64)
                base_cells = np.asarray(state["cell_counts"], np.int64)
        else:
            tot_spk += ns
            tot_events += ev
            wall_meas += dt_wall
            sim_s = (ci + 1 - n_warm) * chunk_s
            counts = np.asarray(state["mod_counts"], np.int64) - base_counts
            cc = np.asarray(state["cell_counts"], np.int64) - base_cells
            receipt.update({
                "simulated_s": sim_s, "run_wall_s": wall_meas,
                "seconds_computing_per_simulated_second": wall_meas / sim_s,
                "synaptic_events": tot_events, "events_per_wall_second": tot_events / wall_meas,
                "rates_hz": {c.name: float(tot_spk[i] / (c.count * net.n_modules * sim_s))
                             for i, c in enumerate(genome.module)},
                "rates_per_level": _level_rates(counts, net, sim_s),
                "silent_cell_fraction": {
                    c.name: float(np.mean(cc[sim.type_index == i] == 0))
                    for i, c in enumerate(genome.module)},
                "max_cell_rate_hz": float(cc.max() / sim_s),
            })
        receipt.update({
            "status": "running" if ci + 1 < n_chunks else "done",
            "overflow_total": tot_ovf, "all_finite_V": all(c["finite_V"] for c in chunks),
            "wall_all_s": wall_all, "chunks": chunks, "memory_now": _mem(),
        })
        write()
        if not finite or tot_ovf:
            receipt["status"] = "aborted: " + ("non-finite V" if not finite else "overflow")
            write()
            return 2
    receipt["memory_peak"] = _mem()
    receipt["weights_final"] = _wstats(state)
    receipt["weights_final_sha256"] = _whash(state)
    receipt["cell_counts_sha256"] = hashlib.sha256(
        np.asarray(state["cell_counts"]).tobytes()).hexdigest()
    write()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
