"""Transfer functions of unconnected AdEx cells: rate against mean excitatory and inhibitory conductance.

Each grid point drives ``n`` cells with conductance noise through 5 ms receptors, 0.1 ms steps, the cell model of
the kernel. Excitation has the mean and variance of the kernel's external drive (in the designed networks it is
about 90 % external); inhibition those of Poisson events with the genome's weight spread. Both are Gaussian per
step. Output: a json with the rate and its standard error per point, used by ``design.py``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

from jaxfne.emitters_adex import adex_step, make_adex_params  # noqa: E402

assert "site-packages" not in sys.modules["jaxfne"].__file__, ("P-025: jaxfne resolved outside the repo", sys.modules["jaxfne"].__file__)

TAU, DT, REV_E, REV_I, JITTER = 5.0, 0.1, 0.0, -80.0, 0.5


def window_counts(adex: str, ge, gi, we: float, wi: float, n: int, warm_s: float, window_s: float, windows: int, seed: int,
                  g_rec=0.0, w_rec: float = 0.05, paired: bool = False):
    """Spike counts ``(windows, points, n)`` of ``n`` unconnected cells per pair ``(ge, gi)`` of mean conductances (nS).

    ``g_rec`` adds excitation from recurrent synapses: Poisson events of mean weight ``w_rec`` with the genome's spread.
    ``paired`` gives cell ``k`` of every point the same random numbers.
    """
    ge, gi = np.repeat(np.asarray(ge, float), n), np.repeat(np.asarray(gi, float), n)
    m = ge.size
    g_rec = np.repeat(np.broadcast_to(np.asarray(g_rec, float), m // n), n)
    params = make_adex_params([adex] * m)
    decay = np.exp(-DT / TAU)
    # a mean conductance G is held by arrivals of mean G (1 - decay) / decay per step (added after the decay)
    spread = 1.0 + JITTER**2 / 3.0  # E[w^2] / E[w]^2 for weights uniform in [1 - j, 1 + j]
    mean_e, mean_i = ge * (1 - decay), gi * (1 - decay)
    # excitation is treated as the kernel's external drive: 4 Bernoulli trials per step, one fixed weight
    p_trial = np.minimum(mean_e / we / 4.0, 1.0)
    var_rec = g_rec * (1 - decay) * w_rec * spread
    sd_e, sd_i = np.sqrt(mean_e * we * (1.0 - p_trial) + var_rec), np.sqrt(mean_i * wi * spread)
    mean_e = mean_e + g_rec * (1 - decay)
    mean_e, mean_i, sd_e, sd_i = (jnp.asarray(x, jnp.float32) for x in (mean_e, mean_i, sd_e, sd_i))
    key0 = jax.random.PRNGKey(seed)

    def step(carry, t):
        V, w, ref, g_e, g_i, cnt = carry
        z = jax.random.normal(jax.random.fold_in(key0, t), (2, n if paired else m), jnp.float32)
        if paired:
            z = jnp.tile(z, (1, m // n))
        g_e = jnp.maximum(g_e * decay + mean_e + sd_e * z[0], 0.0)
        g_i = jnp.maximum(g_i * decay + mean_i + sd_i * z[1], 0.0)
        cur = g_e * (REV_E - V) + g_i * (REV_I - V)
        (V, w, ref), spk = adex_step((V, w, ref), cur, params, DT, "default")
        cnt = cnt + spk.astype(jnp.int32)
        return (V, w, ref, g_e, g_i, cnt), None

    warm, per = int(round(warm_s * 1e3 / DT)), int(round(window_s * 1e3 / DT))
    z0 = jnp.zeros((m,), jnp.float32)
    none = jnp.zeros((m,), jnp.int32)
    start = jax.jit(lambda c: jax.lax.scan(step, c, jnp.arange(warm))[0])(
        (jnp.full((m,), -60.0, jnp.float32), z0, none, z0, z0, none))

    def window(c, k):
        c, _ = jax.lax.scan(step, (*c[:5], none), warm + k * per + jnp.arange(per))
        return c, c[5]

    counts = jax.jit(lambda c: jax.lax.scan(window, c, jnp.arange(windows)))(start)[1]
    return np.asarray(counts).reshape(windows, -1, n)


def rates(adex: str, ge, gi, we: float, wi: float, n: int, warm_s: float, meas_s: float, seed: int):
    """Mean rate (Hz) and its standard error over cells, per pair ``(ge, gi)`` of mean conductances (nS)."""
    r = window_counts(adex, ge, gi, we, wi, n, warm_s, meas_s, 1, seed)[0] / meas_s
    return r.mean(1), r.std(1, ddof=1) / np.sqrt(n)


def fano(adex: str, ge: float, gi: float, we: float, wi: float, n: int, window_s: float, windows: int, seed: int):
    """Fano factor of the count of one unconnected cell in ``window_s``, its standard error over cells, and the rate."""
    c = window_counts(adex, [ge], [gi], we, wi, n, 1.5, window_s, windows, seed)[:, 0, :].astype(float)
    v = c.var(0, ddof=1) / c.mean()
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(n)), float(c.mean() / window_s)


def slopes(adex: str, ge: float, gi: float, share: float, we: float, wi: float, w_rec: float, n: int, seconds: float,
           seed: int, h: float = 0.01) -> dict:
    """``d ln r / d ln g`` at one point for external excitation, recurrent excitation and inhibition, with standard errors.

    ``share`` is the recurrent part of the excitation. Each slope is per relative change of the TOTAL excitatory (or
    inhibitory) conductance. All seven runs use the same random numbers, so the differences are paired per cell.
    """
    ext, rec = ge * (1 - share), ge * share
    points = [(0, 0, 0), (h, 0, 0), (-h, 0, 0), (0, h, 0), (0, -h, 0), (0, 0, h), (0, 0, -h)]
    e = np.array([ext + ge * p[0] for p in points])
    r = np.array([rec + ge * p[1] for p in points])
    i = np.array([gi * (1 + p[2]) for p in points])
    c = window_counts(adex, e, i, we, wi, n, 1.5, seconds, 1, seed, g_rec=r, w_rec=w_rec, paired=True)[0].astype(float) / seconds
    base = c[0].mean()
    out = {"rate_hz": base, "rate_se": c[0].std(ddof=1) / np.sqrt(n)}
    for k, name in enumerate(("external", "recurrent", "inhibition")):
        diff = (c[1 + 2 * k] - c[2 + 2 * k]) / (2 * h)
        mid = (c[1 + 2 * k].mean() + c[2 + 2 * k].mean()) / 2
        out[name], out[name + "_se"] = float(diff.mean() / mid), float(diff.std(ddof=1) / np.sqrt(n) / mid)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--we", type=float, default=0.2)
    ap.add_argument("--wi", type=float, default=0.8)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--warm-s", type=float, default=1.5)
    ap.add_argument("--meas-s", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    ge = np.linspace(2.0, 14.0, 25)
    gi = np.linspace(0.0, 21.0, 15)
    GE, GI = (x.ravel() for x in np.meshgrid(ge, gi, indexing="ij"))
    res = {}
    for name in ("E", "PV"):
        t0 = time.time()
        r, se = rates(name, GE, GI, a.we, a.wi, a.n, a.warm_s, a.meas_s, a.seed)
        res[name], res[name + "_se"] = r.reshape(ge.size, gi.size), se.reshape(ge.size, gi.size)
        print(name, f"{time.time() - t0:.0f} s, rates {r.min():.2f} to {r.max():.1f} Hz", flush=True)
    meta = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    table = {k: np.round(v, 4).tolist() for k, v in {"ge": ge, "gi": gi, **res}.items()}
    a.out.write_text(json.dumps({"meta": meta, **table}) + "\n")


if __name__ == "__main__":
    main()
