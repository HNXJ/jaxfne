"""Shared tools of the learning-at-scale study: train as in the contest, freeze copies, change bytes, watch groups.

The contest benchmark (``bench.py`` of the contest, unchanged) is loaded from the folder in ``JDNA_CONTEST_CODE``; its hash is checked.
"""
from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from jaxfne.experimental_hpc import fractal_jdna as fj  # noqa: E402

assert "site-packages" not in sys.modules["jaxfne"].__file__, ("P-025: jaxfne resolved outside the repo", sys.modules["jaxfne"].__file__)

HERE = Path(__file__).resolve().parent
BENCH_SHA = "21466a5a6ff45f556da89541789f5930148cc1d0d76abf174802b4a31c4702bc"
BIN = 50  # steps of 0.1 ms: 5 ms
TICK = 100  # 10 ms, the step of the random schedule
SHARE = 0.25  # share of the cells of a type that may spike in one step


def load_bench():
    p = Path(os.environ["JDNA_CONTEST_CODE"]) / "bench.py"
    assert hashlib.sha256(p.read_bytes()).hexdigest() == BENCH_SHA, f"{p} is not the benchmark of the contest"
    spec = importlib.util.spec_from_file_location("contest_bench", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["contest_bench"] = mod
    spec.loader.exec_module(mod)
    mod.simulator = simulator
    return mod


def simulator(genome, plasticity):
    most = max(c.count for c in genome.module) * genome.b**genome.d
    return fj.FractalSim(genome, fj.SimConfig(plasticity=plasticity, v_init="spread", max_spikes=max(256, int(SHARE * most)), block=64))


def genome(name: str):
    return fj.FractalGenome.from_json((HERE / "genomes" / f"{name}.json").read_text())


def copy(st):
    return jax.tree.map(lambda x: jnp.array(x, copy=True), st)


def train(bench, g, seed: int, cues=("AB", "", "C", "", "D", "")):
    """The contest experiment with the states kept: ``(lab, state before learning, state after learning)``."""
    lab = bench.Lab(g, seed)
    st = lab.sim.init()
    for _ in range(bench.WARM):
        st, _ = lab.run(st)
    naive = copy(st)
    for _ in range(bench.TRAIN_TRIALS):
        for cue in cues:
            st, _ = lab.run(st, cue)
    for _ in range(bench.REST):
        st, _ = lab.run(st)
    return lab, naive, st


def contest_score(bench, lab, naive, st) -> dict:
    r = {"seed": lab.g.seed, "before": lab.test(naive), "after": lab.test(st)}
    return {**bench.judge({**r, "lost": lab.lost, "finite": lab.finite}), "B_each": r["after"]["B_to_A"], "D_each": r["after"]["D_to_C"]}


def frozen_lab(bench, lab):
    """The same network with a rule that changes nothing: weights stay at their learned bytes."""
    return bench.Lab(dataclasses.replace(lab.g, a_plus=0.0, a_minus=0.0), lab.g.seed)


def plastic_rules(lab):
    return sorted((r for r in lab.sim.net.rules if r.plastic), key=lambda r: r.level)


def byte_table(lab, st) -> list[dict]:
    """Mean and sd of the bytes per tree level, for the half with A and B and the half with C and D (``b = 2``)."""
    assert lab.g.b == 2
    ab_first = bool(lab.members[0][: lab.n // 2].any())
    rows = []
    for r in plastic_rules(lab):
        w = st["W"][r.rid]
        halves = {"all": w}
        if r.level < lab.g.d:  # instances are target blocks in the order of the modules
            h = r.total // 2
            halves["AB"], halves["CD"] = (w[:h], w[h:]) if ab_first else (w[h:], w[:h])
        rows.append({"level": r.level, "synapses": r.total, "nS_per_byte": r.byte_scale * 2.0**-lab.g.frac_bits,
                     **{f"{k}_{f}": float(getattr(jnp, f)(x.astype(jnp.float32))) for k, x in halves.items() for f in ("mean", "std")}})
    return rows


def with_bytes(st, change):
    """A copy of the state with ``change(rid, bytes)`` applied to every plastic rule."""
    st = copy(st)
    return {**st, "W": {rid: change(rid, w) for rid, w in st["W"].items()}}


def digest(st) -> str:
    h = hashlib.sha256()
    for rid in sorted(st["W"]):
        h.update(np.asarray(st["W"][rid]).tobytes())
    return h.hexdigest()


def run_bins(lab, st, n_bins: int):
    """``n_bins`` bins of 5 ms without a cue: rates per bin as ``(n_bins, 4 groups)`` for E and for the inhibitory cells, in Hz."""
    st = {**st, "i_ext": jnp.asarray(lab.base)}
    e, i, last = [], [], np.asarray(st["mod_counts"])
    ne, ni = (lab.n // 4 * lab.size[k].sum() for k in (lab.exc, ~lab.exc))
    for _ in range(n_bins):
        st, out = lab.sim.run(st, BIN)
        now = np.asarray(st["mod_counts"])
        c, last = now - last, now
        e.append([c[m][:, lab.exc].sum() / ne for m in lab.members])
        i.append([c[m][:, ~lab.exc].sum() / ni for m in lab.members])
        lab.lost += int(np.asarray(out["overflow_spikes"]).sum() + np.asarray(out["overflow_range"]).sum())
    lab.finite &= bool(np.isfinite(np.asarray(st["V"])).all())
    s = BIN * lab.g.dt_ms * 1e-3
    return st, np.array(e, float) / s, np.array(i, float) / s


def describe(e: np.ndarray, i: np.ndarray) -> dict:
    """Group sd over 50 ms windows, spectrum peak and rates of a recording in 5 ms bins."""
    w = e[: len(e) // 10 * 10].reshape(-1, 10, 4).mean(1)
    x = e - e.mean(0)
    p = (np.abs(np.fft.rfft(x, axis=0)) ** 2).mean(1)
    f = np.fft.rfftfreq(len(e), BIN * 1e-4)
    ok = (f > 0.3) & (f <= 12)
    k = np.flatnonzero(ok)[np.argmax(p[ok])]
    total, any_f = p[1:].sum(), f > 0.5
    band = {n: float(p[(f >= lo) & (f < hi)].sum() / total) if total else None for n, lo, hi in (("below_1", 0.01, 1), ("3_6", 3, 6), ("15_25", 15, 25))}
    return {"sd_hz": float(w.std(0, ddof=1).mean()), "sd_each": w.std(0, ddof=1).tolist(), "peak_hz": float(f[k]), "peak_hz_section_13": float(f[any_f][np.argmax(p[any_f])]), "share_of_power": band,
            "rate_E": float(e.mean()), "rate_I": float(i.mean()), "sd_rate_I_5ms": float(i.std(0, ddof=1).mean()), "windows": len(w)}


def minus_sham(got, cue: str, group: int) -> dict:
    """Mean answer of a group to a cue minus its answer to sham, from blocks that hold both, with a 95 % interval."""
    x = np.array(got[cue])[:, group]
    s = np.array(got[""])[: len(x), group]
    mean, se = float(x.mean() - s.mean()), float(np.sqrt((x.var(ddof=1) + s.var(ddof=1)) / len(x)))
    return {"mean": mean, "se": se, "ci95": [mean - 2.02 * se, mean + 2.02 * se], "trials_each": len(x)}


def contest_order(lab, st, second: str) -> list[float]:
    """The contest test with ``second`` as the cue in the place of C ("" leaves it out): the answers of D."""
    st, got = copy(st), []
    for _ in range(8):
        for cue in ("A", second):
            st, _ = lab.run(st)
            st, before = lab.run(st)
            st, during = lab.run(st, cue)
        got.append(lab.rate(during, "D") - lab.rate(before, "D"))
    return got


def probe(lab, st, schedule_seed: int, blocks=5, extra=15, half_width=1.5) -> dict:
    """The random schedule of SPEC.md, section 6: cues to A, to C and sham in random order with gaps of 100 to 300 ms.

    Five blocks of four cues each, then up to ``extra`` blocks of six C and six sham cues until the 95 % interval of D minus sham is
    at most ``half_width`` wide on each side. Every block starts from a fresh copy. The answer of a group is its E rate during the 50 ms of the cue minus that in the 50 ms before.
    Returns the answers of all four groups per kind, ``(trials, A B C D)`` in Hz, and the rates in the windows before the cues.
    """
    rng = np.random.default_rng(schedule_seed)
    got, rest = {"A": [], "C": [], "": []}, []

    def go(s, ticks, cue=""):
        s = {**s, "i_ext": jnp.asarray(lab.current(cue))}
        c0 = np.asarray(s["mod_counts"])
        for _ in range(ticks):
            s, out = lab.sim.run(s, TICK)
            lab.lost += int(np.asarray(out["overflow_spikes"]).sum() + np.asarray(out["overflow_range"]).sum())
        return s, np.asarray(s["mod_counts"]) - c0

    for block in range(blocks + extra):
        if block >= blocks and 2.02 * minus_sham(got, "C", 3)["se"] <= half_width:
            break
        s, _ = go(copy(st), int(rng.integers(10, 61)))
        for cue in rng.permutation(["A", "C", ""] * 4 if block < blocks else ["C", ""] * 6):
            s, _ = go(s, int(rng.integers(10, 31)) - 5)
            s, before = go(s, 5)
            s, during = go(s, 5, str(cue))
            got[str(cue)].append([lab.rate(during, k) - lab.rate(before, k) for k in "ABCD"])
            rest.append(before)
        lab.finite &= bool(np.isfinite(np.asarray(s["V"])).all())
    m = np.mean(rest, 0)
    return {"A": got["A"], "C": got["C"], "sham": got[""], "B_minus_sham": minus_sham(got, "A", 1), "D_minus_sham": minus_sham(got, "C", 3), "rate_by_type": [float(m[:, k].sum() / (lab.n * lab.size[k]) / 0.05) for k in range(lab.types)]}
