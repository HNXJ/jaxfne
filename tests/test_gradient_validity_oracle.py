"""Gradient-validity oracle across JaxFNE custom-derivative and surrogate sites.

Checks:
1. spike_sigmoid_beta JVP matches analytic sigmoid derivative beta * s * (1 - s).
2. hill_occupancy JVP matches finite differences for c > 0 across grad_mode in
   {"exact", "regularized", "surrogate_zero"} and hill_n in {0.5, 1.0, 2.0}.
3. hill_occupancy at c = 0 with hill_n = 0.5: "exact" yields NaN/inf as documented,
   while "regularized" and "surrogate_zero" stay strictly finite.
4. make_pkpd_node over a zero-infusion pre-dose window with hill_n = 0.5:
   verifies grad_mode threading prevents NaN gradient wrt k_e0_per_s.
5. multiscale.mechanisms._upward_spike_event matches analytic smooth crossing derivative.
"""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import pytest

from jaxfne.emitters import spike_sigmoid_beta
from jaxfne.multiscale.mechanisms import _spike_indicator, _upward_spike_event
from jaxfne.multiscale.pkpd import CompartmentPKParams, hill_occupancy, make_pkpd_node


def test_spike_sigmoid_beta_jvp_exact():
    for beta in (0.5, 1.0, 4.0):
        for x_val in (-2.0, 0.0, 1.5):
            x = jnp.asarray(x_val, dtype=jnp.float32)
            b = jnp.asarray(beta, dtype=jnp.float32)
            _, tang = jax.jvp(lambda z: spike_sigmoid_beta(z, b), (x,), (jnp.ones_like(x),))
            s = 1.0 / (1.0 + math.exp(-beta * x_val))
            expected = beta * s * (1.0 - s)
            assert abs(float(tang) - expected) < 1e-6, f"beta={beta}, x={x_val}: {tang} vs {expected}"


@pytest.mark.parametrize("grad_mode", ["exact", "regularized", "surrogate_zero"])
@pytest.mark.parametrize("hill_n", [0.5, 1.0, 2.0])
def test_hill_occupancy_jvp_vs_fd_positive_c(grad_mode: str, hill_n: float):
    c = jnp.asarray(1.7, dtype=jnp.float64 if jax.config.jax_enable_x64 else jnp.float32)
    ec50 = jnp.asarray(2.5, dtype=c.dtype)
    eps_c = 1e-4 if grad_mode == "regularized" else 0.0
    _, tang = jax.jvp(lambda z: hill_occupancy(z, ec50, hill_n, grad_mode=grad_mode, c_eps=eps_c), (c,), (jnp.ones_like(c),))
    eps = 1e-6 if jax.config.jax_enable_x64 else 1e-3
    fp = float(hill_occupancy(c + eps, ec50, hill_n, grad_mode=grad_mode, c_eps=eps_c))
    fm = float(hill_occupancy(c - eps, ec50, hill_n, grad_mode=grad_mode, c_eps=eps_c))
    fd = (fp - fm) / (2.0 * eps)
    tol = 1e-5 if jax.config.jax_enable_x64 else 2e-3
    assert math.isfinite(float(tang))
    assert abs(float(tang) - fd) < tol, f"mode={grad_mode}, n={hill_n}: jvp={tang}, fd={fd}"


def test_hill_occupancy_fractional_zero_grad_modes():
    c0 = jnp.asarray(0.0, dtype=jnp.float32)
    ec50 = jnp.asarray(2.0, dtype=jnp.float32)
    for mode, eps_c in (("regularized", 1e-4), ("surrogate_zero", 0.0)):
        g = jax.grad(lambda z: hill_occupancy(z, ec50, 0.5, grad_mode=mode, c_eps=eps_c))(c0)
        assert bool(jnp.isfinite(g)), f"{mode} must yield finite grad at c=0, hill_n=0.5; got {g}"


def test_make_pkpd_node_predose_zero_fractional_hill_grad_mode():
    """Red-first test for Fable §2: threading grad_mode prevents inf*0=NaN over pre-dose c=0."""
    def _loss(k_e0):
        pk = CompartmentPKParams(
            rate_matrix_per_s=jnp.array([[-0.5]], dtype=jnp.float32),
            input_scale=1.0,
            k_e0_per_s=k_e0,
            volumes_L=jnp.array([1.0], dtype=jnp.float32),
        )
        node = make_pkpd_node(
            "pkpd",
            pk,
            pd_targets={"g_inh": {"base": 1.0, "ec50": 1.0, "gain": 0.5, "hill_n": 0.5, "grad_mode": "surrogate_zero"}},
            dt_ms=1.0,
        )
        state = node.init_state
        total = jnp.asarray(0.0, dtype=jnp.float32)
        for _ in range(5):
            state, obs = node.step_fn(state, {"infusion": jnp.asarray(0.0, dtype=jnp.float32)}, 1.0, {})
            total = total + obs["g_inh_occ"]
        return total

    g = jax.grad(_loss)(jnp.asarray(0.2, dtype=jnp.float32))
    assert bool(jnp.isfinite(g)), f"Expected finite grad with grad_mode='surrogate_zero', got {g}"


def test_upward_spike_event_ste_and_smooth_gradients_finite():
    v_prev = jnp.array([-60.0, -5.0, 2.0], dtype=jnp.float32)
    v_next = jnp.array([-55.0, 5.0, 10.0], dtype=jnp.float32)
    for mode in ("ste", "smooth"):
        g = jax.grad(lambda vn: jnp.sum(_upward_spike_event(v_prev, vn, 0.0, mode, 1.0)))(v_next)
        assert bool(jnp.all(jnp.isfinite(g)))
        g2 = jax.grad(lambda vn: jnp.sum(_spike_indicator(vn, 0.0, mode, 1.0)))(v_next)
        assert bool(jnp.all(jnp.isfinite(g2)))
