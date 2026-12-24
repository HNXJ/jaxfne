"""Why is a cell more sensitive in its network than alone? Unconnected cells that receive conductances recorded in the network.

The conductances of all cells of one type in a few modules are recorded at every step and split into the mean of the module and the
remainder of each cell. Unconnected copies of the same cells then get

    poisson    constant means and white private arrivals with the variance of Poisson input (the cells of ``slopes.py``);
    white      the recorded module means; private arrivals white, with the variance recorded in the cells;
    modulated  as ``white``, with the inhibitory private arrivals as strong at each step as the module's inhibition is then;
    spectrum   the recorded module means; every cell's own remainder with its phases drawn at random (same spectrum, nothing else kept);
    own        the recorded conductances of the cell itself.

``own`` has to give the rate and the slope of the network (``insitu_slope.py``), or something other than the input matters. The first of the
others that does so as well names the property of the input that a cell alone does not see in ``slopes.py``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

DT, TAU, STEP, CHUNK = 0.1, 5.0, 0.01, 2000  # ms, ms, relative change of the total excitation, steps
CONDITIONS = ("poisson", "white", "modulated", "spectrum", "own")
DECAY = np.exp(-DT / TAU)


def filtered(z: np.ndarray, sd) -> np.ndarray:
    """Conductance ``(time, ...)`` that follows arrivals ``sd * z`` and decays with the synaptic time constant; starts stationary."""
    out, p = np.empty_like(z), None
    for k in range(z.shape[0]):
        s = sd[k] if np.ndim(sd) else sd
        p = s * z[k] / np.sqrt(1 - DECAY**2) if p is None else p * DECAY + s * z[k]
        out[k] = p
    return out


def random_phases(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Every column of ``x (time, cells)`` with the same power spectrum and random phases."""
    f = np.fft.rfft(x, axis=0)
    turn = np.exp(2j * np.pi * rng.random(f.shape))
    turn[0] = 1.0
    if x.shape[0] % 2 == 0:
        turn[-1] = 1.0
    return np.fft.irfft(np.abs(f) * np.where(np.arange(f.shape[0])[:, None] == 0, np.sign(f.real), turn), x.shape[0], axis=0).astype(np.float32)


def surrogate(condition: str, common: np.ndarray, private: np.ndarray, poisson, rng: np.random.Generator):
    """``(common, private)`` of one receptor under a condition; ``common (time, modules)``, ``private (time, modules * cells)``."""
    n_mod, per = common.shape[1], private.shape[1] // common.shape[1]
    if condition == "own":
        return common, private
    if condition == "spectrum":
        return common, random_phases(private, rng)
    z = rng.standard_normal(private.shape, dtype=np.float32)
    variance = poisson if condition == "poisson" else float(private.var())
    sd = np.sqrt(variance * (1 - DECAY**2))
    if condition == "poisson":
        return np.full_like(common, common.mean()), filtered(z, sd)
    if condition == "modulated":
        arrivals = np.maximum(np.diff(common, axis=0, prepend=common[:1] * DECAY) + (1 - DECAY) * np.concatenate([common[:1] * 0, common[:-1]]), 0.0)
        arrivals[0] = arrivals[1:].mean(0)
        sd = sd * np.repeat(np.sqrt(arrivals / arrivals.mean()), per, axis=1).astype(np.float32)
        assert sd.shape == (private.shape[0], n_mod * per)
    return common, filtered(z, sd)


def main() -> None:
    import jax
    import jax.numpy as jnp

    from jaxfne.emitters_adex import adex_step, make_adex_params
    from jaxfne.experimental_hpc import fractal_jdna as fj

    ap = argparse.ArgumentParser()
    ap.add_argument("genome", type=Path)
    ap.add_argument("design", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--warm-s", type=float, default=1.0)
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--modules", type=int, default=3)
    ap.add_argument("--types", nargs="+", default=["E", "I"])
    a = ap.parse_args()
    des = json.loads(a.design.read_text())
    g = dataclasses.replace(fj.FractalGenome.load(a.genome), seed=a.seed)
    if g.dt_ms != DT or any(t != TAU for t in g.receptor_tau_ms):
        raise SystemExit("time step or receptor time constant differs from this script's")
    lead = int(round(200.0 / DT))  # the cells settle during the first 200 ms of the recording
    chunks = int(round(a.seconds * 1e3 / DT)) // CHUNK
    steps = chunks * CHUNK
    out = {"genome": g.name, "seed": a.seed, "seconds": steps * DT * 1e-3, "modules": a.modules, "types": {}}
    for name in a.types:
        q = ("E", "I").index(name)
        sim = fj.FractalSim(g, fj.SimConfig(plasticity="off", v_init="spread", max_spikes=32768))
        size = sim.net.type_count[q]
        cell = (np.arange(a.modules)[:, None] * sim.net.n_mod + sim.net.type_off[q] + np.arange(size)).ravel()
        st, _ = sim.run(sim.init(), int(round(a.warm_s * 1e3 / DT)))

        def look(st, _, sim=sim, cell=cell):
            st, o = sim._step(st)
            return st, (st["g"][cell], o["overflow_spikes"])

        record = jax.jit(lambda s: jax.lax.scan(look, s, None, length=CHUNK))
        parts = []
        for k in range(chunks):
            if k * CHUNK == lead:
                before = np.asarray(st["cell_counts"])[cell]
            st, (x, lost) = record(st)
            if int(np.asarray(lost).sum()):
                raise SystemExit("spikes were not delivered")
            parts.append(np.asarray(x))
        seconds = (steps - lead) * DT * 1e-3
        spikes = np.asarray(st["cell_counts"])[cell] - before
        G = np.concatenate(parts)  # (time, cells, receptor)
        del parts, st, sim
        common = G.reshape(steps, a.modules, size, 2).mean(2)
        private = G - np.repeat(common, size, axis=1)
        module, ge = g.module[q], des[("Ge_E", "Ge_I")[q]]
        spread, f = 1.0 + g.w_jitter**2 / 3.0, (1 - DECAY) / (1 - DECAY**2)
        ext = module.ext_rate_hz * DT * 1e-3 * module.ext_weight_nS / (1 - DECAY)  # mean external conductance
        w_rec, w_inh = (next(c.weight_nS for c in g.conns if c.src == s and c.dst == module.name) for s in ("E", "PV"))
        mean = common.mean((0, 1)).astype(float)
        poisson = f * np.array([ext * module.ext_weight_nS + (mean[0] - ext) * w_rec * spread, mean[1] * w_inh * spread])
        row = {"network_rate_hz": float(spikes.mean() / seconds), "mean_nS": mean.tolist(), "variance_common": common.var(0).mean(0).tolist(),
               "variance_private": private.var((0, 1), dtype=np.float64).tolist(), "variance_poisson": poisson.tolist()}  # float32 loses terms here
        print(f"{g.name} {name}: network {row['network_rate_hz']:.2f} Hz; conductance {np.round(mean, 2)} nS; variance e, i: common "
              f"{np.round(row['variance_common'], 3)}, private {np.round(row['variance_private'], 3)}, Poisson {np.round(poisson, 3)}", flush=True)

        m = a.modules * size
        params = make_adex_params([module.adex] * (3 * m))
        shift = jnp.repeat(jnp.array([0.0, STEP, -STEP], jnp.float32) * ge, m)
        added = np.array([0.0, STEP, -STEP]) * ge * module.ext_weight_nS * f  # variance that the added drive brings
        rng = np.random.default_rng(100 + q)

        @jax.jit
        def advance(c, ce, pe, ci, pi, scale, first):
            def step(c, x):
                (V, w, ref, cnt), (k, me, xe, mi, xi) = c, x
                e = jnp.tile(jnp.repeat(me, size), 3) + shift + scale * jnp.tile(xe, 3)
                i = jnp.tile(jnp.repeat(mi, size) + xi, 3)
                (V, w, ref), spk = adex_step((V, w, ref), jnp.maximum(e, 0) * (0.0 - V) + jnp.maximum(i, 0) * (-80.0 - V), params, DT, "default")
                return (V, w, ref, cnt + jnp.where(k >= lead, spk, False).astype(jnp.int32)), None

            return jax.lax.scan(step, c, (first + jnp.arange(CHUNK), ce, pe, ci, pi))[0]

        for condition in CONDITIONS:
            # excitation is external for the most part and not modulated: white wherever the inhibition is white or modulated
            ce, pe = surrogate("white" if condition == "modulated" else condition, common[:, :, 0], private[:, :, 0], poisson[0], rng)
            ci, pi = surrogate(condition, common[:, :, 1], private[:, :, 1], poisson[1], rng)
            scale = jnp.repeat(jnp.asarray(np.sqrt(1 + added / pe.var()), jnp.float32), m)
            c = (jnp.full((3 * m,), -60.0, jnp.float32), jnp.zeros((3 * m,), jnp.float32), jnp.zeros((3 * m,), jnp.int32), jnp.zeros((3 * m,), jnp.int32))
            for k in range(chunks):
                part = slice(k * CHUNK, (k + 1) * CHUNK)
                c = advance(c, *(jnp.asarray(x[part], jnp.float32) for x in (ce, pe, ci, pi)), scale, k * CHUNK)
            n = np.asarray(c[3]).reshape(3, m).astype(float)
            diff, total = n[1] - n[2], (n[1] + n[2]).mean()
            row[condition] = {"rate_hz": float(n[0].mean() / seconds), "slope": float(diff.mean() / total / STEP),
                              "slope_se": float(diff.std(ddof=1) / np.sqrt(m) / total / STEP)}
            same = f", spikes per cell equal to the network's in {np.mean(n[0] == spikes):.0%} of cells" if condition == "own" else ""
            print(f"   {condition:9s} {row[condition]['rate_hz']:6.2f} Hz   slope {row[condition]['slope']:6.2f} +- {row[condition]['slope_se']:.2f}{same}", flush=True)
        out["types"][name] = row
        a.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
