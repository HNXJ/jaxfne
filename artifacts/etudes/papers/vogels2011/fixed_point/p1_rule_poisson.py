"""P1: drift of the registered rule on independent Poisson pre and post trains.

Calls the rule's own step function; integrates aux and w as the adex kernel does
(``x + dt * dx``). Unscored pilot. Usage: p1_rule_poisson.py OUT.json [T_s] [seed]
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from jaxfne.hdp_rule import HDPRuleContext, get_hdp_rule  # noqa: E402
from jaxfne.istdp_vogels2011 import ISTDP_RULE_NAME  # noqa: E402

assert "site-packages" not in sys.modules["jaxfne"].__file__, ("P-025: jaxfne resolved outside the repo", sys.modules["jaxfne"].__file__)

DT_MS = 0.1
R_PRE_HZ = 10.0
R_POST_HZ = (1.0, 2.0, 3.0, 4.0, 6.0)
EDGES_PER_RATE = 1000


def main(out, t_s=50.0, seed=20):
    n_steps = int(round(t_s * 1000.0 / DT_MS))
    rates = np.repeat(np.asarray(R_POST_HZ), EDGES_PER_RATE)
    e = rates.size
    _, rule = get_hdp_rule(ISTDP_RULE_NAME)
    p_pre = jnp.full((e,), R_PRE_HZ * DT_MS * 1e-3)
    p_post = jnp.asarray(rates * DT_MS * 1e-3)
    pre_idx = jnp.arange(e)
    post_idx = e + jnp.arange(e)
    dt = jnp.asarray(DT_MS)

    def step(carry, key):
        aux, w = carry
        k1, k2 = jax.random.split(key)
        pre_sp = (jax.random.uniform(k1, (e,)) < p_pre).astype(jnp.float64)
        post_sp = (jax.random.uniform(k2, (e,)) < p_post).astype(jnp.float64)
        spikes = jnp.concatenate([pre_sp, post_sp])
        ctx = HDPRuleContext(
            H=jnp.ones((2 * e,)), aux=aux, v=jnp.zeros((2 * e,)), u=jnp.zeros((2 * e,)),
            spikes=spikes, prev_spikes=jnp.zeros((2 * e,)), syn_state=jnp.zeros((e,)),
            w=w, pre=pre_idx, post=post_idx, exc_mask=jnp.zeros((e,), bool), dt=dt,
            n_neurons=2 * e, rule_params={}, key=key, pre_sp=pre_sp, dt_ms=DT_MS)
        upd = rule(ctx)
        return (aux + dt * upd.d_aux, w + dt * upd.d_theta["edge_weight"]), None

    keys = jax.random.split(jax.random.PRNGKey(seed), n_steps)
    (aux, w), _ = jax.jit(lambda c, k: jax.lax.scan(step, c, k))(
        (jnp.zeros((e, 2)), jnp.full((e,), 1e6)), keys)
    drift = (np.asarray(w) - 1e6) / t_s
    res = {"t_s": t_s, "seed": seed, "r_pre_hz": R_PRE_HZ, "edges_per_rate": EDGES_PER_RATE, "points": []}
    for r in R_POST_HZ:
        d = drift[rates == r]
        res["points"].append({"r_post_hz": r, "drift_nS_per_s": float(d.mean()),
                              "se": float(d.std(ddof=1) / np.sqrt(d.size)),
                              "predicted": 0.004 * (r - 3.0)})
    x = np.asarray(R_POST_HZ)
    y = np.array([p["drift_nS_per_s"] for p in res["points"]])
    slope, icpt = np.polyfit(x, y, 1)
    res["slope_nS_per_s_per_Hz"] = float(slope)
    res["zero_crossing_hz"] = float(-icpt / slope)
    Path(out).write_text(json.dumps(res, indent=1))
    print("slope %.5f (pred 0.004)  zero crossing %.4f Hz" % (slope, -icpt / slope))
    for p in res["points"]:
        print(p)


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 50.0,
         int(sys.argv[3]) if len(sys.argv) > 3 else 20)
