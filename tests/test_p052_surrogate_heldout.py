"""D03 (P-052): Surrogate gradient training regression & shuffled-target control."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import optax

import jaxfne as jtfne
from jaxfne.emitters import IzhikevichParams, simulate_eig_izhikevich


def _small_epv_params(n: int = 20):
    cfg = (
        jtfne.configuration()
        .network(n=n, cell_types={"E": 0.8, "PV": 0.2})
        .runtime(seed=101)
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(domain="laminar_column", conductivity="proxy")
        .probe(name="p", n_contacts=2)
    )
    em = jtfne.construct(cfg).params["emitter"]
    labels = tuple(str(x) for x in em.labels)
    drive = np.where(np.array(labels) == "E", 9.0, 6.5).astype(np.float32)
    w_base = np.asarray(em.W, dtype=np.float32).copy()
    np.fill_diagonal(w_base, 0.0)
    col_sign = np.array([1.0 if lb == "E" else -1.0 for lb in labels], dtype=np.float32)
    sign_mask = jnp.asarray((1.0 - np.eye(n, dtype=np.float32)) * col_sign[None, :])
    e_mask = jnp.asarray([1.0 if lb == "E" else 0.0 for lb in labels], dtype=jnp.float32)
    izh = IzhikevichParams(
        a=jnp.asarray(em.a, dtype=jnp.float32),
        b=jnp.asarray(em.b, dtype=jnp.float32),
        c=jnp.asarray(em.c, dtype=jnp.float32),
        d=jnp.asarray(em.d, dtype=jnp.float32),
        drive=jnp.asarray(drive, dtype=jnp.float32),
        sign=jnp.asarray(em.sign, dtype=jnp.float32),
        W=jnp.asarray(w_base, dtype=jnp.float32),
        v0=jnp.asarray(em.v0, dtype=jnp.float32),
        u0=jnp.asarray(em.u0, dtype=jnp.float32),
        source_scale=jnp.asarray(em.source_scale, dtype=jnp.float32),
        labels=labels,
    )
    return izh, sign_mask, e_mask


def test_p052_surrogate_has_nonzero_w_grad_and_finite_t1000_clipped_grad():
    izh, sign_mask, e_mask = _small_epv_params(20)
    key = jax.random.PRNGKey(0)
    w_init = jnp.abs(izh.W) * 4.0

    def loss_fn(w_mag, n_steps, beta):
        w_eff = jnp.abs(w_mag) * sign_mask
        p = IzhikevichParams(
            a=izh.a, b=izh.b, c=izh.c, d=izh.d, drive=izh.drive,
            sign=izh.sign, W=w_eff, v0=izh.v0, u0=izh.u0,
            source_scale=izh.source_scale, labels=izh.labels,
        )
        v_m, _, _ = simulate_eig_izhikevich(
            p, n_steps, 0.1, key, dtype="float32", noise_scale=0.5, surrogate_beta=beta
        )
        # Loss on neuron 0 only: hard-spike gradient wrt W[:, j] -> 0 off-row;
        # surrogate routes through W @ spikes so off-row W[k, j] gets nonzero grad.
        soft_r = jax.nn.sigmoid((v_m[:, 0] - (-45.0)) / 5.0)
        return jnp.mean((jnp.mean(soft_r) - 0.3) ** 2)

    g_hard = np.asarray(jax.grad(loss_fn)(w_init, 250, None))
    g_surr = np.asarray(jax.grad(loss_fn)(w_init, 250, 5.0))
    assert np.all(g_hard[1:, :] == 0.0)
    assert np.max(np.abs(g_surr[1:, :])) > 0.0

    # T=1000 gradient remains finite under global-norm clip 1e3
    g_1000 = jax.grad(loss_fn)(w_init, 1000, 5.0)
    opt = optax.chain(optax.clip_by_global_norm(1.0e3), optax.adam(1e-2))
    updates, _ = opt.update(g_1000, opt.init(w_init), w_init)
    assert bool(jnp.all(jnp.isfinite(updates)))


def test_p052_heldout_and_shuffled_control_pipeline():
    izh, sign_mask, e_mask = _small_epv_params(20)
    rng = np.random.default_rng(101)
    w_true = jnp.asarray(np.abs(np.asarray(izh.W)) * rng.uniform(2.0, 6.0, size=(20, 20)), dtype=jnp.float32)
    w_0 = 0.1 * w_true
    k_tr, k_ho = jax.random.PRNGKey(10), jax.random.PRNGKey(201)

    def eval_rate(w_mag, key, beta=None):
        p = IzhikevichParams(
            a=izh.a, b=izh.b, c=izh.c, d=izh.d, drive=izh.drive,
            sign=izh.sign, W=jnp.abs(w_mag) * sign_mask, v0=izh.v0, u0=izh.u0,
            source_scale=izh.source_scale, labels=izh.labels,
        )
        v_m, _, _ = simulate_eig_izhikevich(p, 200, 0.1, key, dtype="float32", noise_scale=0.5, surrogate_beta=beta)
        return jnp.mean(jax.nn.sigmoid((v_m - (-45.0)) / 5.0) * e_mask[None, :])

    target_tr = jax.lax.stop_gradient(eval_rate(w_true, k_tr))
    target_ho = float(eval_rate(w_true, k_ho))
    loss_fn = jax.jit(jax.value_and_grad(lambda w, tgt: (eval_rate(w, k_tr, 5.0) - tgt) ** 2))
    opt = optax.chain(optax.clip_by_global_norm(1.0e3), optax.adam(1e-2))

    def train(tgt):
        st, th = opt.init(w_0), w_0
        for _ in range(10):
            _, g = loss_fn(th, tgt)
            u, st = opt.update(g, st, th)
            th = jnp.clip(optax.apply_updates(th, u), 0.0, 5.0)
        return float((eval_rate(th, k_ho) - target_ho) ** 2)

    l_matched = train(target_tr)
    l_shuffled = train(target_tr + 0.35)
    assert np.isfinite(l_matched) and np.isfinite(l_shuffled)
    assert l_matched < l_shuffled
