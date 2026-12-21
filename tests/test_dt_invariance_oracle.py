"""Timestep-invariance property oracle across JaxFNE emitters and stochastic primitives.

Verifies (and explicitly characterizes known Euler/lumping errors where pinned
compatibility requires preserving legacy defaults):
1. LIF subthreshold ZOH drive (zoh_lif_drive_step, phi_step_avg): exact dt-invariance in x64.
2. Lumped Poisson conductance (poisson_conductance_step):
   - first moment E[g] is dt-invariant;
   - second moment matches documented Campbell factor 2 * tanh(x / 2) / x (x = dt / tau).
3. HH OU noise (emitters_hh.ou_noise_step): verifies stationary variance matches the
   known Euler-Maruyama factor 1 / (1 - x / 2) (inflating variance at larger x = dt / tau).
4. AdEx LIF limit (Delta_mV = 0, constant subthreshold current): characterizes O(dt) error
   of explicit Euler vs exact exponential analytic solution.
5. Soft-rate surrogate (_evaluate_soft_rate_targets): dt-invariance and ~0 Hz at rest.
"""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne._model_evaluate import _evaluate_soft_rate_targets
from jaxfne.emitters_adex import adex_step, make_adex_params
from jaxfne.emitters_hh import ou_step
from jaxfne.emitters_lif import phi_step_avg, poisson_bg_conductance_step, zoh_lif_drive_step


def test_lif_zoh_drive_exact_dt_invariance():
    """Exact ZOH drive integration gives dt-invariant V(T) for constant subthreshold current."""
    tau_ms = 20.0
    e_l = -70.0
    u_mv_per_ms = 0.5  # continuous drive rate -> V_inf = -60 mV
    t_total_ms = 40.0
    v_exact = e_l + u_mv_per_ms * tau_ms * (1.0 - math.exp(-t_total_ms / tau_ms))

    fdtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    for dt_ms in (0.05, 0.1, 0.25, 0.5, 1.0, 2.0):
        n_steps = int(round(t_total_ms / dt_ms))
        decay = math.exp(-dt_ms / tau_ms)
        inc = float(zoh_lif_drive_step(jnp.asarray(u_mv_per_ms, dtype=fdtype), dt_ms, tau_ms))
        v = float(e_l)
        for _ in range(n_steps):
            v = e_l + (v - e_l) * decay + inc
        tol = 1e-10 if jax.config.jax_enable_x64 else 0.02
        assert abs(v - v_exact) < tol, f"dt={dt_ms}: got {v}, expected {v_exact}"


def test_phi_step_avg_limits_and_positivity():
    """phi_step_avg(dt, tau) = tau/dt * (1 - exp(-dt/tau)) matches Taylor limit at small x."""
    for dt_ms in (1e-6, 1e-3, 0.05, 0.1, 0.5, 1.0, 5.0):
        tau_ms = 2.0
        x = dt_ms / tau_ms
        val = float(phi_step_avg(dt_ms, tau_ms))
        expected = 1.0 - 0.5 * x + (x * x) / 6.0 if x < 1e-4 else (1.0 - math.exp(-x)) / x
        assert 0.0 < val <= 1.0
        assert abs(val - expected) < 1e-5, f"x={x}: got {val}, expected {expected}"


def test_poisson_conductance_first_and_second_moments():
    """E[g] is dt-invariant; Var[g] matches exact discrete Campbell factor 2*tanh(x/2)/x."""
    tau_ms = 2.0
    rate_hz = 250.0
    weight = 0.5
    e_exact = (rate_hz * 1e-3) * weight * tau_ms
    var_campbell = 0.5 * (rate_hz * 1e-3) * (weight ** 2) * tau_ms
    n_traj = 4000
    n_burn = 40

    key = jax.random.PRNGKey(9101)
    for dt_ms in (0.1, 0.5, 1.0, 2.0):
        x = dt_ms / tau_ms
        campbell_factor = (2.0 * math.tanh(0.5 * x) / x)
        expected_var = var_campbell * campbell_factor

        g = jnp.full((n_traj,), e_exact, dtype=jnp.float32)

        def _body(carry, _):
            g_cur, k = carry
            k, sk = jax.random.split(k)
            g_next, _ = poisson_bg_conductance_step(sk, g_cur, rate_hz, dt_ms, weight, tau_ms)
            return (g_next, k), None

        (g_end, key), _ = jax.lax.scan(_body, (g, key), None, length=n_burn)
        arr = np.asarray(g_end, dtype=np.float64)
        mean_err = abs(float(np.mean(arr)) - e_exact) / e_exact
        var_err = abs(float(np.var(arr)) - expected_var) / expected_var
        assert mean_err < 0.06, f"dt={dt_ms}: mean_err={mean_err:.4f}"
        assert var_err < 0.12, f"dt={dt_ms}: var_err={var_err:.4f}, got={np.var(arr):.5f}, exp={expected_var:.5f}"


def test_hh_ou_euler_maruyama_variance_characterization():
    """Documents that current Euler-Maruyama OU inflates stationary variance by 1/(1 - x/2)."""
    tau_ms = 2.0
    sigma = 1.0
    n_traj = 4000
    key = jax.random.PRNGKey(9102)
    ratios = {}
    for dt_ms in (0.1, 0.5, 1.0):
        x = dt_ms / tau_ms
        n = jnp.zeros((n_traj,), dtype=jnp.float32)
        n_steps = max(40, int(round(30.0 / dt_ms)))

        def _body(carry, _):
            nc, k = carry
            k, sk = jax.random.split(k)
            nn = ou_step(nc, sk, mean=0.0, sigma=sigma, tau=tau_ms, dt=dt_ms)
            return (nn, k), None

        (n_end, key), _ = jax.lax.scan(_body, (n, key), None, length=n_steps)
        emp_var = float(np.var(np.asarray(n_end, dtype=np.float64)))
        expected_em_var = (sigma ** 2) / (1.0 - 0.5 * x)
        ratios[dt_ms] = emp_var / expected_em_var
        assert abs(emp_var - expected_em_var) / expected_em_var < 0.12, (
            f"dt={dt_ms}: emp_var={emp_var:.4f}, expected_em_var={expected_em_var:.4f}"
        )
    assert all(0.88 <= r <= 1.12 for r in ratios.values())


def test_adex_lif_limit_euler_error_scales_linearly_in_dt():
    """AdEx with Delta_mV=0, a=0, b=0 uses explicit Euler on V, giving O(dt) subthreshold error."""
    p = make_adex_params(["E"])
    p = p._replace(
        Delta_mV=jnp.array([0.0], dtype=jnp.float32),
        a_nS=jnp.array([0.0], dtype=jnp.float32),
        b_pA=jnp.array([0.0], dtype=jnp.float32),
        VT_mV=jnp.array([100.0], dtype=jnp.float32),
        Vpeak_mV=jnp.array([100.0], dtype=jnp.float32),
    )
    tau_ms = float(p.C_pF[0] / p.gL_nS[0])
    e_l = float(p.EL_mV[0])
    i_pA = 100.0
    dv_inf = i_pA / float(p.gL_nS[0])
    t_total = 20.0
    v_exact = e_l + dv_inf * (1.0 - math.exp(-t_total / tau_ms))

    errs = []
    for dt_ms in (1.0, 0.25):
        n_steps = int(round(t_total / dt_ms))
        state = (
            jnp.array([e_l], dtype=jnp.float32),
            jnp.array([0.0], dtype=jnp.float32),
            jnp.array([0], dtype=jnp.int32),
        )
        i_vec = jnp.array([i_pA], dtype=jnp.float32)

        def _body(st, _):
            st_n, _ = adex_step(st, i_vec, p, dt_ms)
            return st_n, None

        (v_end, _, _), _ = jax.lax.scan(_body, state, None, length=n_steps)
        errs.append(abs(float(v_end[0]) - v_exact))

    # Explicit Euler error shrinks ~4x when dt shrinks 4x
    ratio = errs[0] / max(errs[1], 1e-12)
    assert 3.0 <= ratio <= 5.0, f"expected O(dt) ratio ~4.0, got {ratio:.2f} (errs={errs})"


def test_soft_rate_surrogate_rest_zero_and_dt_invariant():
    """Block A.3 / D.2 regression: silent resting neuron at -65 mV yields ~0 Hz independent of dt."""
    duration_ms = 50.0
    rates = []
    for dt_ms in (1.0, 0.5, 0.2, 0.1, 0.05):
        n_steps = int(round(duration_ms / dt_ms))
        v_rest = jnp.full((n_steps, 4), -65.0, dtype=jnp.float32)
        # With target_hz=0.0, loss = (soft_rate_hz / 1.0)^2 -> soft_rate_hz = sqrt(loss)
        loss = _evaluate_soft_rate_targets(
            V_m=v_rest,
            groups={"E": [0, 1, 2, 3]},
            targets_hz={"E": 0.0},
            duration_ms=duration_ms,
            dt_ms=dt_ms,
        )
        rates.append(math.sqrt(float(loss)))
    assert max(rates) < 1.0, f"Silent neuron at -65 mV must have soft rate < 1 Hz across dt; got {rates}"
    assert abs(rates[-1] - rates[0]) < 0.5, f"Rest soft rate must not scale as 1/dt; got {rates}"


def test_soft_rate_surrogate_preserves_float64_dtype():
    """Block A.3 / D.2 regression: _evaluate_soft_rate_targets must preserve V_m.dtype."""
    target_dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    v = jnp.full((100, 4), -65.0, dtype=target_dtype)
    loss = _evaluate_soft_rate_targets(
        V_m=v,
        groups={"E": [0, 1, 2, 3]},
        targets_hz={"E": 10.0},
        duration_ms=50.0,
        dt_ms=0.5,
    )
    assert loss.dtype == target_dtype, f"Expected {target_dtype} output for {target_dtype} input, got {loss.dtype}"
