"""Private exact exponential-integrator primitives (zero public API exports).

Provides:
- ``phi1(z)``: exact ``(exp(z) - 1) / z`` with Taylor guard near zero (JIT & grad safe).
- ``expm_2x2_step(...)``: exact propagator for 2D linear ODE ``dx/dt = A x + b``
  across real distinct, repeated, and complex-conjugate eigenvalue regimes without
  complex arithmetic or NaN gradients.
- ``_surrogate_sigmoid_width_mV(dx_mV, width_mV)``: unified spike-derivative width
  parameterization (``width_mV = 1.0 / beta_per_mV``).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp


def phi1(z: jax.Array) -> jax.Array:
    """Compute ``phi_1(z) = (exp(z) - 1) / z`` smoothly through ``z = 0``."""
    z_arr = jnp.asarray(z)
    if jnp.issubdtype(z_arr.dtype, jnp.complexfloating):
        raise TypeError(f"phi1 requires real inputs; got dtype {z_arr.dtype}")
    dtype = z_arr.dtype if jnp.issubdtype(z_arr.dtype, jnp.floating) else (
        jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    )
    z_arr = z_arr.astype(dtype)
    small = jnp.abs(z_arr) < jnp.asarray(1e-4, dtype=dtype)
    safe_z = jnp.where(small, jnp.ones_like(z_arr), z_arr)
    exact = jnp.expm1(safe_z) / safe_z
    taylor = 1.0 + 0.5 * z_arr + (z_arr * z_arr) / 6.0 + (z_arr * z_arr * z_arr) / 24.0
    return jnp.where(small, taylor, exact)


def phi2(z: jax.Array) -> jax.Array:
    """Compute ``phi_2(z) = (exp(z) - 1 - z) / z^2`` smoothly through ``z = 0``.

    Uses a 5-term Horner Taylor expansion with empirically swept dtype-specific
    switching thresholds (vs 60-digit Decimal reference on ``|z| in [1e-8, 10]``):
    - ``float64``: ``tau = 1e-2`` (worst-case ``rel_err = 2.24e-14`` at ``z = 8.91e-3``)
    - ``float32``: ``tau = 2e-1`` (worst-case ``rel_err = 2.83e-7`` at ``z = -3.16e-1``)
    """
    z_arr = jnp.asarray(z)
    if jnp.issubdtype(z_arr.dtype, jnp.complexfloating):
        raise TypeError(f"phi2 requires real inputs; got dtype {z_arr.dtype}")
    dtype = z_arr.dtype if jnp.issubdtype(z_arr.dtype, jnp.floating) else (
        jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    )
    z_arr = z_arr.astype(dtype)
    tau = jnp.asarray(1e-2 if dtype == jnp.float64 else 2e-1, dtype=dtype)
    small = jnp.abs(z_arr) < tau
    safe_z = jnp.where(small, jnp.ones_like(z_arr), z_arr)
    exact = (jnp.expm1(safe_z) - safe_z) / (safe_z * safe_z)
    taylor = 0.5 + z_arr * (
        (1.0 / 6.0) + z_arr * ((1.0 / 24.0) + z_arr * ((1.0 / 120.0) + z_arr * (1.0 / 720.0)))
    )
    return jnp.where(small, taylor, exact)


def expm_2x2_step(
    a11: jax.Array,
    a12: jax.Array,
    a21: jax.Array,
    a22: jax.Array,
    b1: jax.Array,
    b2: jax.Array,
    x1: jax.Array,
    x2: jax.Array,
    dt: jax.Array | float,
) -> tuple[jax.Array, jax.Array]:
    """Advance linear 2D ODE ``dx/dt = A x + b`` over ``dt`` exactly in real arithmetic.

    Handles distinct real (``D > 0``), repeated (``D ~ 0``), and complex-conjugate
    (``D < 0``) eigenvalues of ``A`` via ``e^{A dt} = e^{m} [cosh(s) I + (sinh(s)/s) (A dt - m I)]``.

    Admissibility boundary:
    - Exact to rounding for non-singular ``|det(A) dt^2| >= sing_tol`` (``1e-10`` in
      ``float64``, ``1e-5`` in ``float32`` to avoid catastrophic cancellation in
      ``(e^{A dt} - I) / det(A)``) and exact rank-1/rank-0 singular ``A`` (via
      Cayley-Hamilton ``A^2 = tr(A) A``, yielding
      ``p = dt * b + dt^2 * phi2(tr(A) * dt) * (A b)``) for any ``Re(lambda * dt)``
      below IEEE-754 ``exp`` overflow (``< 80`` in float32, ``< 700`` in float64).
    - Near-singular transition strip ``0 < |det(A) dt^2| < sing_tol`` uses the exact
      rank-1 limit with bounded ``O(|det(A) dt^2|)`` perturbation error.
    """
    dtype = jnp.result_type(x1, x2, a11, a12, a21, a22, b1, b2, jnp.float32)
    dt_j = jnp.asarray(dt, dtype=dtype)
    a11 = jnp.asarray(a11, dtype=dtype)
    a12 = jnp.asarray(a12, dtype=dtype)
    a21 = jnp.asarray(a21, dtype=dtype)
    a22 = jnp.asarray(a22, dtype=dtype)
    b1 = jnp.asarray(b1, dtype=dtype)
    b2 = jnp.asarray(b2, dtype=dtype)
    x1 = jnp.asarray(x1, dtype=dtype)
    x2 = jnp.asarray(x2, dtype=dtype)

    # Half-trace m and traceless part B = A*dt - m*I
    m = 0.5 * (a11 + a22) * dt_j
    b_11 = a11 * dt_j - m
    b_12 = a12 * dt_j
    b_21 = a21 * dt_j
    b_22 = a22 * dt_j - m
    # Discriminant D = b_11^2 + b_12 * b_21 (real: cosh/sinh; neg: cos/sinc; zero: 1/1)
    disc = b_11 * b_11 + b_12 * b_21
    abs_d = jnp.abs(disc)
    small_tol = jnp.asarray(1e-5 if dtype == jnp.float64 else 1e-2, dtype=dtype)
    is_small = abs_d < small_tol
    is_pos = disc > jnp.asarray(0.0, dtype=dtype)
    pos_large = is_pos & ~is_small
    neg_large = (~is_pos) & ~is_small

    # Double-where guards keep unused branches finite in reverse-mode AD.
    safe_pos = jnp.sqrt(jnp.where(pos_large, disc, jnp.ones_like(disc)))
    safe_neg = jnp.sqrt(jnp.where(neg_large, -disc, jnp.ones_like(disc)))
    safe_m_pos = jnp.where(pos_large, m, jnp.zeros_like(m))
    safe_m_other = jnp.where(pos_large, jnp.zeros_like(m), m)

    # Shifted exponentials avoid 0 * inf = NaN when m < 0 and sqrt(disc) is large.
    ep = jnp.exp(safe_m_pos + safe_pos)
    em_ = jnp.exp(safe_m_pos - safe_pos)
    em_c_pos = 0.5 * (ep + em_)
    em_s_pos = 0.5 * ep * (-jnp.expm1(-2.0 * safe_pos)) / safe_pos

    em = jnp.exp(safe_m_other)
    c_taylor = 1.0 + 0.5 * disc + (disc * disc) / 24.0
    s_taylor = 1.0 + disc / 6.0 + (disc * disc) / 120.0 + (disc * disc * disc) / 5040.0

    em_c = jnp.where(
        is_small,
        em * c_taylor,
        jnp.where(is_pos, em_c_pos, em * jnp.cos(safe_neg)),
    )
    em_s = jnp.where(
        is_small,
        em * s_taylor,
        jnp.where(is_pos, em_s_pos, em * (jnp.sin(safe_neg) / safe_neg)),
    )

    e11 = em_c + em_s * b_11
    e12 = em_s * b_12
    e21 = em_s * b_21
    e22 = em_c + em_s * b_22

    # Homogeneous update: e^{A dt} x
    x1_h = e11 * x1 + e12 * x2
    x2_h = e21 * x1 + e22 * x2

    # Particular integral: A^{-1} (e^{A dt} - I) b (exact whenever det(A) != 0)
    det_a = a11 * a22 - a12 * a21
    sing_tol = jnp.asarray(1e-10 if dtype == jnp.float64 else 1e-5, dtype=dtype)
    sing = jnp.abs(det_a * dt_j * dt_j) < sing_tol
    safe_det = jnp.where(sing, jnp.ones_like(det_a), det_a)

    # r = (e^{A dt} - I) b
    r1 = (e11 - 1.0) * b1 + e12 * b2
    r2 = e21 * b1 + (e22 - 1.0) * b2
    p1_ex = (a22 * r1 - a12 * r2) / safe_det
    p2_ex = (-a21 * r1 + a11 * r2) / safe_det

    # Exact Cayley-Hamilton singular fallback (det(A) = 0 => A^2 = tr(A) * A):
    # p = dt * b + dt^2 * phi2(tr(A) * dt) * (A b), exact for all tr(A) * dt below exp overflow.
    tr_a = a11 + a22
    safe_tr_a = jnp.where(sing, tr_a, jnp.zeros_like(tr_a))
    p2_val = phi2(safe_tr_a * dt_j)
    ab1 = a11 * b1 + a12 * b2
    ab2 = a21 * b1 + a22 * b2
    p1_sing = dt_j * b1 + (dt_j * dt_j) * p2_val * ab1
    p2_sing = dt_j * b2 + (dt_j * dt_j) * p2_val * ab2

    p1 = jnp.where(sing, p1_sing, p1_ex)
    p2 = jnp.where(sing, p2_sing, p2_ex)
    return x1_h + p1, x2_h + p2


@jax.custom_jvp
def _surrogate_sigmoid_width_mV(dx_mV: jax.Array, width_mV: jax.Array) -> jax.Array:
    """Unified Heaviside spike indicator with sigmoid surrogate width in mV.

    Equivalent to ``emitters.spike_sigmoid_beta(dx_mV, 1.0 / width_mV)`` and
    ``multiscale.mechanisms._spike_indicator(dx_mV, 0.0, 'ste', width_mV)``.
    """
    return (dx_mV >= 0.0).astype(dx_mV.dtype)


@_surrogate_sigmoid_width_mV.defjvp
def _surrogate_sigmoid_width_mV_jvp(primals, tangents):
    dx, w = primals
    dx_dot, _ = tangents
    inv_w = 1.0 / w
    s = jax.nn.sigmoid(dx * inv_w)
    return (dx >= 0.0).astype(dx.dtype), inv_w * s * (1.0 - s) * dx_dot
