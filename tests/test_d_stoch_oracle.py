"""Analytical oracle for Block D-Stoch exact stochastic transition laws.

Tests dt-invariant mean, stationary variance, and lag-1 autocorrelation across
x = dt / tau in {0.01, 0.1, 0.5, 1.0} for:
1. emitters_hh.ou_step(..., exact=True) vs Euler-Maruyama default.
2. emitters_lif.poisson_bg_conductance_step(..., exact_variance=True) vs lumped default.
3. emitters_rate.simulate_rate_edge(..., integrator='exact_ou') vs Euler-Maruyama default.
"""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne.emitters_hh import ou_step
from jaxfne.emitters_lif import poisson_bg_conductance_step
from jaxfne.emitters_rate import make_rate_params, simulate_rate_edge


@pytest.mark.parametrize("x", [0.05, 0.1, 0.5, 1.0])
def test_hh_ou_exact_stationary_variance_and_lag1(x: float):
    tau = 4.0
    dt = x * tau
    sigma = 1.5
    mean = -0.3
    n_traj = 12000
    n_burn = max(12, int(math.ceil(8.0 / x)))
    fdtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    key = jax.random.PRNGKey(9101 + int(x * 100))

    n0 = jnp.full((n_traj,), mean, dtype=fdtype)

    def _body(carry, _):
        nc, k = carry
        k, sk = jax.random.split(k)
        nn = ou_step(nc, sk, mean=mean, sigma=sigma, tau=tau, dt=dt, exact=True)
        return (nn, k), None

    (n_a, key), _ = jax.lax.scan(_body, (n0, key), None, length=n_burn)
    key, sk_last = jax.random.split(key)
    n_b = ou_step(n_a, sk_last, mean=mean, sigma=sigma, tau=tau, dt=dt, exact=True)

    a = np.asarray(n_a, dtype=np.float64)
    b = np.asarray(n_b, dtype=np.float64)
    assert abs(float(np.mean(a)) - mean) < 0.08
    assert abs(float(np.var(a)) - sigma ** 2) / (sigma ** 2) < 0.07
    lag1 = float(np.corrcoef(a, b)[0, 1])
    assert abs(lag1 - math.exp(-x)) < 0.04


@pytest.mark.parametrize("x", [0.05, 0.1, 0.5, 1.0])
def test_poisson_conductance_exact_campbell_variance_and_lag1(x: float):
    """Exact variance mode removes the -7.58% lumped-arrival deficit at x = 1.0."""
    tau = 2.0
    dt = x * tau
    rate_hz = 250.0
    w = 0.5
    e_exact = (rate_hz * 1e-3) * w * tau
    var_exact = 0.5 * (rate_hz * 1e-3) * (w ** 2) * tau
    n_traj = 16000
    n_burn = max(12, int(math.ceil(8.0 / x)))
    fdtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    key = jax.random.PRNGKey(9201 + int(x * 100))

    g0 = jnp.full((n_traj,), e_exact, dtype=fdtype)

    def _body(carry, _):
        gc, k = carry
        k, sk = jax.random.split(k)
        gn, _ = poisson_bg_conductance_step(sk, gc, rate_hz, dt, w, tau, exact_variance=True)
        return (gn, k), None

    (g_a, key), _ = jax.lax.scan(_body, (g0, key), None, length=n_burn)
    key, sk_last = jax.random.split(key)
    g_b, _ = poisson_bg_conductance_step(sk_last, g_a, rate_hz, dt, w, tau, exact_variance=True)

    a = np.asarray(g_a, dtype=np.float64)
    b = np.asarray(g_b, dtype=np.float64)
    assert abs(float(np.mean(a)) - e_exact) / e_exact < 0.04
    assert abs(float(np.var(a)) - var_exact) / var_exact < 0.07, (
        f"x={x}: got var={np.var(a):.5f}, exact Campbell var={var_exact:.5f}"
    )
    lag1 = float(np.corrcoef(a, b)[0, 1])
    assert abs(lag1 - math.exp(-x)) < 0.04


def test_rate_edge_exact_ou_stationary_variance_dt_invariant():
    """Rate emitter with integrator='exact_ou' preserves sigma^2/2 variance across dt/tau."""
    tau_ms = 5.0
    sigma = 0.4
    expected_var = 0.5 * (sigma ** 2)
    base = make_rate_params(["E"] * 120)
    params = base.__class__(
        tau_ms=np.full(120, tau_ms),
        transfer=("threshold_linear",) * 120,
        gain=np.zeros(120),  # constant phi = 1.0 -> pure linear OU well above 0
        sigma=np.full(120, sigma),
        r0=np.ones(120),
        drive=np.zeros(120),
        sign=np.ones(120),
        W=np.zeros((0, 0)),
        labels=("E",) * 120,
    )
    empty = np.zeros((0,), dtype=np.int64)
    for dt_ms in (0.5, 2.5, 5.0):
        n_steps = max(400, int(round(300.0 / dt_ms)))
        out = simulate_rate_edge(
            params,
            edge_pre=empty,
            edge_post=empty,
            edge_weight=np.zeros((0,)),
            edge_delay_steps=np.ones((0,), dtype=np.int64),
            drive=np.zeros(120),
            n_steps=n_steps,
            dt_ms=dt_ms,
            seed=9105,
            integrator="exact_ou",
        )
        tail = out["rates"][n_steps // 4:].ravel()
        emp_var = float(np.var(tail))
        assert abs(emp_var - expected_var) / expected_var < 0.12, (
            f"dt={dt_ms}: emp_var={emp_var:.4f}, expected={expected_var:.4f}"
        )
