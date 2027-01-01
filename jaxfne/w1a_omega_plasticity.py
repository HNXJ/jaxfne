"""Protocol W1a: single-edge log-weight plasticity (prescribed ΔH, no emitters).

Scalar state equation (W0 frozen):

    τ_W ω̇ = κ_W ΔH(t) − λ_W ω(t),    W(t) = W_0 exp(ω(t)).

See ``docs/theory/memory/protocol_w_hdp_parameter_memory.md`` and
``artifacts/protocol_w/w0_mathematical_contract.json``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np

_JDTYPE = jnp.float64


def _require_finite_real(value: float, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite real number, not bool")
    if isinstance(value, (complex, np.complexfloating)):
        raise ValueError(f"{name} must be a finite real number, not complex")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return val


def _require_nonneg_int(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    n = int(value)
    if n < 0:
        raise ValueError(f"{name} must be >= 0, got {n}")
    return n


@dataclass(frozen=True)
class W1aConfig:
    """Frozen W1a scalar/single-edge integrator parameters."""

    tau_w: float = 100.0
    kappa_w: float = 1.0
    lambda_w: float = 0.1
    w0: float = 1.0
    dt: float = 1.0

    def __post_init__(self) -> None:
        tau_w = _require_finite_real(self.tau_w, "tau_w")
        _require_finite_real(self.kappa_w, "kappa_w")
        lambda_w = _require_finite_real(self.lambda_w, "lambda_w")
        w0 = _require_finite_real(self.w0, "w0")
        dt = _require_finite_real(self.dt, "dt")
        if tau_w <= 0:
            raise ValueError("tau_w must be > 0")
        if w0 <= 0:
            raise ValueError("w0 must be > 0")
        if dt <= 0:
            raise ValueError("dt must be > 0")
        if lambda_w < 0:
            raise ValueError("lambda_w must be >= 0")

    @property
    def euler_a(self) -> float:
        """Discrete multiplier ``a = 1 - λ_W Δt / τ_W``."""
        return 1.0 - self.lambda_w * self.dt / self.tau_w

    @property
    def euler_stability_ratio(self) -> float:
        """``λ_W Δt / τ_W``: explicit Euler stability parameter."""
        return self.lambda_w * self.dt / self.tau_w

    @property
    def memory_timescale(self) -> float:
        """``τ_mem,W = τ_W / λ_W``; ``inf`` when ``λ_W=0``."""
        if self.lambda_w == 0.0:
            return float("inf")
        return self.tau_w / self.lambda_w


def omega_infinity(delta_h: float, cfg: W1aConfig) -> float:
    """Steady ω under constant drive; only valid when ``λ_W > 0``."""
    dh = _require_finite_real(delta_h, "delta_h")
    if cfg.lambda_w == 0.0:
        raise ValueError("omega_infinity requires lambda_w > 0")
    return cfg.kappa_w * dh / cfg.lambda_w


def weight_from_omega(omega: jax.Array | float, cfg: W1aConfig) -> jax.Array:
    """``W = W_0 exp(ω)``: structural positivity for finite ω."""
    omega_arr = jnp.asarray(omega)
    dtype = jnp.result_type(omega_arr, jnp.float32)
    return jnp.asarray(cfg.w0, dtype=dtype) * jnp.exp(omega_arr.astype(dtype))


def euler_step_omega(
    omega: jax.Array | float,
    delta_h: jax.Array | float,
    cfg: W1aConfig,
) -> jax.Array:
    """One explicit-Euler step of the W1a ω equation."""
    omega_arr = jnp.asarray(omega)
    dh = jnp.asarray(delta_h)
    dt = jnp.asarray(cfg.dt)
    tau = jnp.asarray(cfg.tau_w)
    if cfg.lambda_w == 0.0:
        return omega_arr + cfg.kappa_w * dh * dt / tau
    a = 1.0 - cfg.lambda_w * dt / tau
    drive = cfg.kappa_w * dh * dt / tau
    return a * omega_arr + drive


def omega_discrete_exact_constant_delta(
    n_steps: int,
    delta_h: float,
    *,
    omega_0: float = 0.0,
    cfg: W1aConfig,
) -> float:
    """Exact n-step Euler recurrence under constant ``ΔH=δ`` (bit-exact contract)."""
    n = _require_nonneg_int(n_steps, "n_steps")
    dh = _require_finite_real(delta_h, "delta_h")
    w0 = _require_finite_real(omega_0, "omega_0")
    if cfg.lambda_w == 0.0:
        return w0 + n * cfg.kappa_w * dh * cfg.dt / cfg.tau_w
    if n == 0:
        return w0
    a = cfg.euler_a
    omega_inf = omega_infinity(dh, cfg)
    if omega_inf == 0.0 and w0 == 0.0:
        return 0.0
    diff = w0 - omega_inf
    if diff == 0.0:
        return float(omega_inf)
    try:
        a_n = float(a) ** n
    except OverflowError:
        sign = -1.0 if (a < 0.0 and (n % 2 == 1)) else 1.0
        return math.copysign(float("inf"), sign * diff)
    if not math.isfinite(a_n):
        sign = -1.0 if (a < 0.0 and (n % 2 == 1)) else 1.0
        return math.copysign(float("inf"), sign * diff)
    if omega_inf == 0.0:
        return float(a_n * w0)
    return float(a_n * w0 + omega_inf * (1.0 - a_n))


def omega_continuous_writing(
    t: float,
    delta_h: float,
    *,
    omega_0: float = 0.0,
    cfg: W1aConfig,
) -> float:
    """Continuous solution during constant drive ``ΔH=δ`` for ``t >= 0``."""
    t_val = _require_finite_real(t, "t")
    dh = _require_finite_real(delta_h, "delta_h")
    w0 = _require_finite_real(omega_0, "omega_0")
    if t_val < 0:
        raise ValueError("t must be >= 0")
    if cfg.lambda_w == 0.0:
        return w0 + cfg.kappa_w * dh * t_val / cfg.tau_w
    omega_inf = omega_infinity(dh, cfg)
    decay = np.exp(-cfg.lambda_w * t_val / cfg.tau_w)
    return float(omega_inf + (w0 - omega_inf) * decay)


def omega_at_pulse_offset(
    pulse_duration: float,
    delta_h: float,
    *,
    omega_0: float = 0.0,
    cfg: W1aConfig,
) -> float:
    """ω at ``t = T_p`` after rectangular pulse."""
    return omega_continuous_writing(
        pulse_duration, delta_h, omega_0=omega_0, cfg=cfg
    )


def omega_continuous_forgetting(
    t: float,
    omega_p: float,
    pulse_duration: float,
    *,
    cfg: W1aConfig,
) -> float:
    """Continuous solution for ``t >= T_p`` with drive off."""
    t_val = _require_finite_real(t, "t")
    wp = _require_finite_real(omega_p, "omega_p")
    tp = _require_finite_real(pulse_duration, "pulse_duration")
    if t_val < tp:
        raise ValueError("t must be >= pulse_duration in forgetting phase")
    if cfg.lambda_w == 0.0:
        return wp
    dt_forget = t_val - tp
    return float(wp * np.exp(-cfg.lambda_w * dt_forget / cfg.tau_w))


def rectangular_delta_h_schedule(
    n_pulse_steps: int,
    n_after_steps: int,
    delta_h: float,
    *,
    cfg: W1aConfig,
) -> jax.Array:
    """Prescribed ``ΔH`` pulse then zero drive."""
    n_pulse = _require_nonneg_int(n_pulse_steps, "n_pulse_steps")
    n_after = _require_nonneg_int(n_after_steps, "n_after_steps")
    dh = _require_finite_real(delta_h, "delta_h")
    pulse = jnp.full((n_pulse,), dh, dtype=_JDTYPE)
    after = jnp.zeros((n_after,), dtype=_JDTYPE)
    return jnp.concatenate([pulse, after], axis=0)


def integrate_prescribed_delta_h(
    delta_h_schedule: jax.Array,
    *,
    omega_0: float = 0.0,
    cfg: W1aConfig,
) -> tuple[jax.Array, jax.Array]:
    """Integrate ω over a prescribed ``ΔH(t)`` schedule; return ``(omega_trace, W_trace)``."""
    w0 = _require_finite_real(omega_0, "omega_0")
    schedule = jnp.asarray(delta_h_schedule, dtype=_JDTYPE)

    def step(omega: jax.Array, dh: jax.Array) -> tuple[jax.Array, jax.Array]:
        omega_next = euler_step_omega(omega, dh, cfg)
        return omega_next, omega_next

    omega_final, omega_trace = jax.lax.scan(
        step, jnp.asarray(w0, dtype=_JDTYPE), schedule
    )
    w_trace = weight_from_omega(omega_trace, cfg)
    return omega_trace, w_trace


def simulate_rectangular_pulse(
    *,
    pulse_duration_steps: int,
    post_steps: int,
    delta_h: float,
    omega_0: float = 0.0,
    cfg: W1aConfig,
) -> dict[str, jax.Array | float | W1aConfig]:
    """Full W1a receipt for a rectangular ``ΔH`` pulse."""
    n_pulse = _require_nonneg_int(pulse_duration_steps, "pulse_duration_steps")
    n_post = _require_nonneg_int(post_steps, "post_steps")
    dh = _require_finite_real(delta_h, "delta_h")
    w0 = _require_finite_real(omega_0, "omega_0")
    schedule = rectangular_delta_h_schedule(
        n_pulse, n_post, dh, cfg=cfg
    )
    omega_trace, w_trace = integrate_prescribed_delta_h(
        schedule, omega_0=w0, cfg=cfg
    )
    omega_p = float(omega_trace[n_pulse - 1]) if n_pulse > 0 else w0
    return {
        "config": cfg,
        "delta_h_schedule": schedule,
        "omega_trace": omega_trace,
        "weight_trace": w_trace,
        "omega_pulse_end": omega_p,
        "pulse_duration_steps": n_pulse,
        "post_steps": n_post,
        "delta_h": dh,
        "omega_0": w0,
    }
