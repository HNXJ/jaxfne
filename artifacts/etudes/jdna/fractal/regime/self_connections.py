"""Do self-connections explain why inhibitory cells are 10 % less sensitive in the network than when their own recorded input is replayed?

Written before the run. In a replay the inhibition that a cell gave itself stays at the recorded spike times; in the network it moves with the
spikes. Predictions, slopes sorted by the self-inhibition of a cell (sum of its autaptic weights over the mean weight, u):
 H1 (autapses): at u = 0 the two slopes agree within 2 standard errors, and the ratio network / replay falls with u.
 H0 (something else): the ratio is about 0.91 at every u, u = 0 included.
usage: self_connections.py GENOME DESIGN OUT
"""
import dataclasses
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

from insitu_slope import halves  # noqa: E402

from jaxfne.emitters_adex import adex_step, make_adex_params  # noqa: E402
from jaxfne.experimental_hpc import fractal_jdna as fj  # noqa: E402

assert "site-packages" not in sys.modules["jaxfne"].__file__, ("P-025: jaxfne resolved outside the repo", sys.modules["jaxfne"].__file__)

DT, STEP, CHUNK, MODULES, SECONDS, PAIRS = 0.1, 0.01, 2000, 10, 6.0, 24
g = dataclasses.replace(fj.FractalGenome.load(Path(sys.argv[1])), seed=1)
des = json.loads(Path(sys.argv[2]).read_text())
sim = fj.FractalSim(g, fj.SimConfig(plasticity="off", v_init="spread", max_spikes=32768))
net = sim.net
size, n_mod, n = net.type_count[1], net.n_mod, net.n_modules
ids = (np.arange(n)[:, None] * n_mod + net.type_off[1] + np.arange(size)).ravel()

# self-inhibition of every inhibitory cell, in mean weights of its rule
u = np.zeros(ids.size)
with np.errstate(over="ignore"):
    for r in net.rules:
        if r.offA != net.type_off[1] or r.receptor != 1:
            continue
        syn, partner, valid = fj.outgoing(r, ids.astype(np.uint32), np)
        assert valid.all()
        hit = np.asarray(partner).astype(np.int64) == ids[:, None]
        if hit.any():
            w = np.asarray(fj.initial_weight_units(r, np.asarray(syn).reshape(-1), np)).astype(float).reshape(hit.shape)
            u += (w * hit).sum(1) / w.mean()
print(f"{g.name}: self-inhibition u: mean {u.mean():.3f}, cells with none {np.mean(u == 0):.1%}", flush=True)
classes = [u == 0, (u > 0) & (u <= 1.25), u > 1.25]


def report(name, diff, total, mask):
    """slope per class from per-cell differences and sums (the mean rate of the class normalizes)"""
    rows = []
    for m in mask:
        d, t = diff[m], total[m].mean()
        rows.append((float(d.mean() / t / STEP), float(d.std(ddof=1) / np.sqrt(m.sum()) / t / STEP), int(m.sum()), float(t)))
    d, t = diff, total.mean()
    rows.append((float(d.mean() / t / STEP), float(d.std(ddof=1) / np.sqrt(d.size) / t / STEP), int(d.size), float(t)))
    print(name, "  ".join(f"{a:.2f} +- {b:.2f} (n {c})" for a, b, c, _ in rows), flush=True)
    return rows


# 1. in the network, the protocol of insitu_slope.py with counts kept per cell
base = None
st = sim.init()
base = np.asarray(st["ext_thr"]).astype(np.float64).reshape(n, -1)
unit = [des[k] / (c.ext_weight_nS * 5e-3) / c.ext_rate_hz for k, c in zip(("Ge_E", "Ge_I"), g.module)]


@jax.jit
def block(st):
    st, _ = sim._chunk(st, 1500)
    before = st["cell_counts"]
    st, _ = sim._chunk(st, 3500)
    return st, st["cell_counts"] - before


rng = np.random.default_rng(1)
edge = np.concatenate([[0], np.cumsum(net.type_count)])
diff, total = np.zeros(ids.size), np.zeros(ids.size)
for k in range(-1, PAIRS):
    s = halves(net.type_count, n, rng)
    change = np.concatenate([s[:, edge[q]:edge[q + 1]] * unit[q] for q in range(2)], axis=1)
    for sign in (1.0, -1.0):
        st["ext_thr"] = jnp.asarray(np.minimum(np.round(base * (1 + sign * STEP * change)), 2.0**32 - 1).astype(np.uint32).ravel())
        st, c = block(st)
        if k >= 0:
            c = np.asarray(c)[ids].astype(float)
            diff += sign * c * s[:, edge[1]:].ravel()
            total += c
out = {"genome": g.name, "classes": "u = 0; 0 < u <= 1.25; u > 1.25; all", "u_mean": float(u.mean())}
out["network"] = report("network", diff, total, classes)

# 2. replay of the recorded input
st = sim.init()
st, _ = sim.run(st, 10000)
some = ids[: MODULES * size]


def look(st, _):
    st, o = sim._step(st)
    return st, st["g"][some]


record = jax.jit(lambda s: jax.lax.scan(look, s, None, length=CHUNK))
chunks, lead = int(SECONDS * 1e3 / DT) // CHUNK, 2000
m = some.size
params = make_adex_params([g.module[1].adex] * (3 * m))
module = g.module[1]
f = 1 / (1 + np.exp(-DT / 5.0))
ge = des["Ge_I"]
shift = jnp.repeat(jnp.array([0.0, STEP, -STEP], jnp.float32) * ge, m)


@jax.jit
def advance(c, G, scale, mean, first):
    def step(c, x):
        (V, w, ref, cnt), (k, gg) = c, x
        e = jnp.tile(gg[:, 0] - mean, 3) * scale + mean + shift
        i = jnp.tile(gg[:, 1], 3)
        (V, w, ref), spk = adex_step((V, w, ref), jnp.maximum(e, 0) * (0.0 - V) + jnp.maximum(i, 0) * (-80.0 - V), params, DT, "default")
        return (V, w, ref, cnt + jnp.where(k >= lead, spk, False).astype(jnp.int32)), None

    return jax.lax.scan(step, c, (first + jnp.arange(CHUNK), G))[0]


c = (jnp.full((3 * m,), -60.0, jnp.float32), jnp.zeros((3 * m,), jnp.float32), jnp.zeros((3 * m,), jnp.int32), jnp.zeros((3 * m,), jnp.int32))
mean = scale = None
for k in range(chunks):
    if k * CHUNK == lead:
        before = np.asarray(st["cell_counts"])[some]
    st, G = record(st)
    if mean is None:
        mean, var = float(G[:, :, 0].mean()), float(np.asarray(G[:, :, 0]).astype(np.float64).var())
        added = np.array([0.0, STEP, -STEP]) * ge * module.ext_weight_nS * f
        scale = jnp.repeat(jnp.asarray(np.sqrt(1 + added / var), jnp.float32), m)
    c = advance(c, G, scale, mean, k * CHUNK)
spikes = np.asarray(st["cell_counts"])[some] - before
r = np.asarray(c[3]).reshape(3, m).astype(float)
print(f"replay without a change: {np.mean(r[0] == spikes):.1%} of cells have the network's spike count", flush=True)
out["replay_equal_counts"] = float(np.mean(r[0] == spikes))
out["replay"] = report("replay ", r[1] - r[2], (r[1] + r[2]), [q[:m] for q in classes])
Path(sys.argv[3]).write_text(json.dumps(out, indent=1) + "\n")
