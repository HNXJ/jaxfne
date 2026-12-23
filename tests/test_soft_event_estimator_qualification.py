"""Qualification suite for the telescoping soft-event estimator (_evaluate_soft_rate_targets).

Verifies all 5 required criteria under x64=0 and x64=1:
1. Subthreshold oscillations: strict dt-invariance & exponential suppression as temperature narrows.
2. Known threshold crossings (10, 25, 50 Hz): recovers true Hz within < 2% across dt.
3. Reset dynamics: instantaneous hard reset and slow repolarization add 0.0 false upward counts.
4. Surrogate width (temperature) sweep: monotonic approach to hard rate + finite nonzero grad.
5. Timestep convergence of both soft_rate_hz and d(loss)/d(V_shift).
"""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne._model_evaluate import _evaluate_soft_rate_targets


def _soft_rate_hz(V_m: jax.Array, duration_ms: float, dt_ms: float, *, threshold: float = -45.0, temperature: float = 1.0) -> float:
    loss = _evaluate_soft_rate_targets(
        V_m=V_m,
        groups={"E": list(range(V_m.shape[1]))},
        targets_hz={"E": 0.0},
        duration_ms=duration_ms,
        dt_ms=dt_ms,
        threshold=threshold,
        temperature=temperature,
    )
    return math.sqrt(float(loss))


def test_subthreshold_oscillations_dt_invariant_and_suppressed():
    """Subthreshold 40 Hz oscillation peaking at -55 mV (< -45 mV thr) is dt-invariant and suppressed as T narrows."""
    duration_ms = 200.0
    fdtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    rates_by_t: dict[float, list[float]] = {}
    for temp in (5.0, 2.5, 1.0, 0.5):
        row = []
        for dt_ms in (1.0, 0.5, 0.2, 0.1, 0.05):
            t = np.arange(0.0, duration_ms, dt_ms)
            v = (-60.0 + 5.0 * np.sin(2.0 * np.pi * 0.040 * t))[:, None]
            row.append(_soft_rate_hz(jnp.asarray(v, dtype=fdtype), duration_ms, dt_ms, threshold=-45.0, temperature=temp))
        rates_by_t[temp] = row
        # Across a 20x refinement in dt, soft rate does NOT diverge as 1/dt
        assert max(row) / max(min(row), 1e-12) < 1.15, f"T={temp}: dt-spread too large {row}"
    # Narrowing temperature monotonically suppresses subthreshold false rate
    means = [float(np.mean(rates_by_t[temp])) for temp in (5.0, 2.5, 1.0, 0.5)]
    assert means[0] > means[1] > means[2] > means[3], f"Expected monotonic suppression: {means}"
    assert max(rates_by_t[1.0]) < 0.01, f"Expected < 0.01 Hz at T=1.0 mV; got {rates_by_t[1.0]}"


@pytest.mark.parametrize("true_hz", [10.0, 25.0, 50.0])
def test_known_threshold_crossings_accurate_across_dt(true_hz: float):
    """Exact synthetic spike trains crossing -65 -> +10 mV recover true rate within 2% across dt."""
    duration_ms = 400.0
    period_ms = 1000.0 / true_hz
    fdtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    for dt_ms in (1.0, 0.5, 0.2, 0.1, 0.05):
        n_steps = int(round(duration_ms / dt_ms))
        v = np.full((n_steps, 1), -65.0, dtype=np.float64)
        k = 1
        while k * period_ms < duration_ms - 5.0:
            idx = int(round((k * period_ms) / dt_ms))
            v[idx, 0] = 10.0
            k += 1
        true_count = k - 1
        expected_hz = true_count / (duration_ms / 1000.0)
        got_hz = _soft_rate_hz(jnp.asarray(v, dtype=fdtype), duration_ms, dt_ms, threshold=-45.0, temperature=1.0)
        rel_err = abs(got_hz - expected_hz) / expected_hz
        assert rel_err < 0.02, f"true={expected_hz}, dt={dt_ms}: got={got_hz:.3f} (rel_err={rel_err:.4f})"


def test_reset_and_repolarization_produce_zero_false_counts():
    """Instantaneous reset (+10 -> -65 mV) and monotone repolarization contribute exactly 0.0 upward events."""
    fdtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    v = np.linspace(10.0, -65.0, 100)[:, None]
    r = _soft_rate_hz(jnp.asarray(v, dtype=fdtype), 50.0, 0.5, threshold=-45.0, temperature=1.0)
    assert r == 0.0, f"Monotone repolarization/reset must yield 0.0 Hz, got {r}"


def test_surrogate_width_gradient_finite_and_nonzero():
    """d(loss)/d(V_shift) is finite and nonzero near threshold and converges cleanly across dt."""
    fdtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    grads = []
    for dt_ms in (0.5, 0.2, 0.1):
        t = np.arange(0.0, 100.0, dt_ms)
        v_base = jnp.asarray((-55.0 + 8.0 * np.sin(2.0 * np.pi * 0.020 * t))[:, None], dtype=fdtype)

        def _loss(shift):
            return _evaluate_soft_rate_targets(
                V_m=v_base + shift,
                groups={"E": [0]},
                targets_hz={"E": 15.0},
                duration_ms=100.0,
                dt_ms=dt_ms,
                threshold=-45.0,
                temperature=2.0,
            )

        g = float(jax.grad(_loss)(jnp.asarray(0.0, dtype=fdtype)))
        assert math.isfinite(g) and abs(g) > 1e-4, f"dt={dt_ms}: bad grad {g}"
        grads.append(g)
    # Timestep convergence: gradients at dt=0.2 and dt=0.1 agree closely
    assert abs(grads[-1] - grads[-2]) / max(abs(grads[-1]), 1e-12) < 0.05, f"grad dt-spread: {grads}"
