"""Transfer functions of unconnected AdEx cells: rate against mean excitatory and inhibitory conductance.

Each grid point drives ``n`` cells with conductance noise through 5 ms receptors, 0.1 ms steps, the cell model of
the kernel. Excitation has the mean and variance of the kernel's external drive (in the designed networks it is
about 90 % external); inhibition those of Poisson events with the genome's weight spread. Both are Gaussian per
step. Output: a json with the rate and its standard error per point, used by ``design.py``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from jaxfne.emitters_adex import adex_step, make_adex_params

TAU, DT, REV_E, REV_I, JITTER = 5.0, 0.1, 0.0, -80.0, 0.5


def rates(adex: str, ge, gi, we: float, wi: float, n: int, warm_s: float, meas_s: float, seed: int):
    """Mean rate (Hz) and its standard error over cells, per pair ``(ge, gi)`` of mean conductances (nS)."""
    ge, gi = np.repeat(ge, n), np.repeat(gi, n)
    m = ge.size
    params = make_adex_params([adex] * m)
    decay = np.exp(-DT / TAU)
    # a mean conductance G is held by arrivals of mean G (1 - decay) / decay per step (added after the decay)
    spread = 1.0 + JITTER**2 / 3.0  # E[w^2] / E[w]^2 for weights uniform in [1 - j, 1 + j]
    mean_e, mean_i = ge * (1 - decay), gi * (1 - decay)
    # excitation is treated as the kernel's external drive: 4 Bernoulli trials per step, one fixed weight
    p_trial = np.minimum(mean_e / we / 4.0, 1.0)
    sd_e, sd_i = np.sqrt(mean_e * we * (1.0 - p_trial)), np.sqrt(mean_i * wi * spread)
    mean_e, mean_i, sd_e, sd_i = (jnp.asarray(x, jnp.float32) for x in (mean_e, mean_i, sd_e, sd_i))
    key0 = jax.random.PRNGKey(seed)

    def step(carry, t):
        V, w, ref, g_e, g_i, cnt = carry
        z = jax.random.normal(jax.random.fold_in(key0, t), (2, m), jnp.float32)
        g_e = jnp.maximum(g_e * decay + mean_e + sd_e * z[0], 0.0)
        g_i = jnp.maximum(g_i * decay + mean_i + sd_i * z[1], 0.0)
        cur = g_e * (REV_E - V) + g_i * (REV_I - V)
        (V, w, ref), spk = adex_step((V, w, ref), cur, params, DT, "default")
        cnt = cnt + jnp.where(t >= warm, spk, False).astype(jnp.int32)
        return (V, w, ref, g_e, g_i, cnt), None

    warm = int(round(warm_s * 1e3 / DT))
    total = warm + int(round(meas_s * 1e3 / DT))
    z0 = jnp.zeros((m,), jnp.float32)
    init = (jnp.full((m,), -60.0, jnp.float32), z0, jnp.zeros((m,), jnp.int32), z0, z0, jnp.zeros((m,), jnp.int32))
    out, _ = jax.jit(lambda c: jax.lax.scan(step, c, jnp.arange(total)))(init)
    r = np.asarray(out[-1]).reshape(-1, n) / meas_s
    return r.mean(1), r.std(1, ddof=1) / np.sqrt(n)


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
