"""Modular, drug-agnostic pharmacokinetic (PK) and pharmacodynamic (PD) operators."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ..validation import _asarray_fixed, _holds_tracer
from .coupling import SubsystemNode


@dataclass(frozen=True)
class CompartmentPKParams:
    """Linear K-compartment pharmacokinetic + effect-site parameters.

    Attributes:
        rate_matrix_per_s: ``(K, K)`` linear transfer/elimination rate matrix ``A`` in s^-1
            where ``dC/dt = A @ C + (infusion / V_1) * e_1`` (central compartment index 0).
        input_scale: Multiplier converting external infusion input to concentration rate.
        k_e0_per_s: Effect-site equilibration rate constant ``k_e0`` (s^-1).
        volumes_L: ``(K,)`` compartment volumes in liters (positive).
    """

    rate_matrix_per_s: jax.Array
    input_scale: float
    k_e0_per_s: float
    volumes_L: jax.Array


def _is_bool_like(value: Any) -> bool:
    for leaf in jax.tree_util.tree_leaves(value):
        if isinstance(leaf, bool):
            return True
        if hasattr(leaf, "dtype") and bool(jnp.issubdtype(leaf.dtype, jnp.bool_)):
            return True
    return False


def _is_complex_like(value: Any) -> bool:
    for leaf in jax.tree_util.tree_leaves(value):
        if isinstance(leaf, complex):
            return True
        if hasattr(leaf, "dtype") and bool(jnp.issubdtype(leaf.dtype, jnp.complexfloating)):
            return True
    return False


def _scalar_refused(value: Any) -> bool:
    """True when a scalar parameter is bool, complex, non-scalar, negative, or not finite.

    A fixed value is evaluated at compile time, so it is judged inside ``jax.jit`` as it is eagerly.
    A traced value is judged when it carries a concrete value (``jax.grad``, ``jax.jvp``) and passes when it
    does not (``jax.jit``).
    """
    if _is_bool_like(value) or _is_complex_like(value):
        return True
    if _holds_tracer(value):
        arr = jnp.asarray(value)
    else:
        try:
            arr = _asarray_fixed(value)
        except (OverflowError, TypeError, ValueError):
            return True
    if (
        arr.ndim != 0
        or jnp.issubdtype(arr.dtype, jnp.bool_)
        or jnp.issubdtype(arr.dtype, jnp.complexfloating)
    ):
        return True
    if _holds_tracer(arr):
        try:
            return bool(arr < 0.0 or not jnp.isfinite(arr))
        except jax.errors.ConcretizationTypeError:
            return False
    with jax.ensure_compile_time_eval():
        return bool(arr < 0.0 or not jnp.isfinite(arr))


def _as_real_array_for_validation(value: Any, name: str) -> Any:
    if _is_bool_like(value) or _is_complex_like(value):
        raise ValueError(
            f"{name} must be real numeric, not bool or complex, got {value!r}"
        )
    if _holds_tracer(value):
        arr = jnp.asarray(value)
    else:
        raw = np.asarray(value)
        if raw.dtype.kind in ("b", "c", "U", "S", "O"):
            raise ValueError(f"{name} must be real numeric, got dtype {raw.dtype}")
        try:
            arr = _asarray_fixed(value)
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be real numeric, got {value!r}") from exc
    if jnp.issubdtype(arr.dtype, jnp.bool_) or jnp.issubdtype(arr.dtype, jnp.complexfloating):
        raise ValueError(
            f"{name} must be real numeric, not bool or complex, got dtype {arr.dtype}"
        )
    return arr


def validate_pk_params(params: CompartmentPKParams) -> None:
    """Eagerly validate positivity and finiteness of ``CompartmentPKParams``.

    A fixed parameter is checked inside ``jax.jit`` too. A traced one is checked when it carries a
    concrete value (``jax.grad``, ``jax.jvp``) and passes inside ``jax.jit``.
    """
    A = _as_real_array_for_validation(params.rate_matrix_per_s, "rate_matrix_per_s")
    V = _as_real_array_for_validation(params.volumes_L, "volumes_L")
    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] < 1:
        raise ValueError(f"rate_matrix_per_s must be square (K, K) with K>=1, got {A.shape}")
    if V.shape != (A.shape[0],):
        raise ValueError(f"volumes_L must have shape ({A.shape[0]},), got {V.shape}")
    # Inside jit a jnp operation on a fixed array is traced unless it is evaluated at compile time.
    with jax.ensure_compile_time_eval():
        if not isinstance(A, jax.core.Tracer) and not bool(jnp.all(jnp.isfinite(A))):
            raise ValueError("rate_matrix_per_s must be finite")
        if not isinstance(V, jax.core.Tracer) and not bool(jnp.all(jnp.isfinite(V) & (V > 0.0))):
            raise ValueError("volumes_L must be finite and strictly positive")
    if _scalar_refused(params.input_scale):
        raise ValueError(f"input_scale must be finite and >= 0, got {params.input_scale}")
    if _scalar_refused(params.k_e0_per_s):
        raise ValueError(f"k_e0_per_s must be finite and >= 0, got {params.k_e0_per_s}")


def step_compartment_pk(
    state: jax.Array,
    infusion_rate: jax.Array,
    dt_s: float,
    params: CompartmentPKParams,
    *,
    integrator: str = "rk4",
) -> tuple[jax.Array, jax.Array]:
    """Advance ``(K + 1,)`` PK+effect-site state by ``dt_s`` seconds.

    ``state[:K]`` holds compartment amounts/concentrations; ``state[K]`` holds ``c_e``.
    Default ``integrator="rk4"`` preserves legacy behavior; ``integrator="exp"`` uses
    the exact augmented matrix exponential (unconditionally stable for stiff ``dt_s``).
    """
    if integrator not in ("rk4", "exp"):
        raise ValueError(f"integrator must be 'rk4' or 'exp', got {integrator!r}")
    state_arr = jnp.asarray(state)
    dtype = jnp.result_type(state_arr, jnp.float32)
    state = jnp.asarray(state_arr, dtype=dtype)
    A = jnp.asarray(params.rate_matrix_per_s, dtype=dtype)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] < 1:
        raise ValueError(f"rate_matrix_per_s must be square (K, K) with K>=1, got {A.shape}")
    K = A.shape[0]
    if state.shape != (K + 1,):
        raise ValueError(f"state must have shape ({K + 1},), got {state.shape}")
    V = jnp.asarray(params.volumes_L, dtype=dtype)
    if V.shape != (K,):
        raise ValueError(f"volumes_L must have shape ({K},), got {V.shape}")
    V1 = V[0]
    dt = jnp.asarray(dt_s, dtype=dtype)
    k_e0 = jnp.asarray(params.k_e0_per_s, dtype=dtype)
    inp = jnp.asarray(params.input_scale, dtype=dtype) * jnp.asarray(infusion_rate, dtype=dtype) / V1

    if integrator == "exp":
        M = jnp.zeros((K + 2, K + 2), dtype=dtype)
        M = M.at[:K, :K].set(A)
        M = M.at[K, 0].set(k_e0)
        M = M.at[K, K].set(-k_e0)
        M = M.at[0, K + 1].set(inp)
        aug0 = jnp.concatenate([state, jnp.ones((1,), dtype=dtype)], axis=0)
        aug1 = jnp.matmul(jax.scipy.linalg.expm(M * dt), aug0)
        next_state = aug1[: K + 1]
        return next_state, next_state[K]

    def _rhs(y: jax.Array) -> jax.Array:
        c = y[:K]
        ce = y[K]
        dc = jnp.matmul(A, c)
        dc = dc.at[0].add(inp)
        dce = k_e0 * (c[0] - ce)
        return jnp.concatenate([dc, jnp.atleast_1d(dce)], axis=0)

    k1 = _rhs(state)
    k2 = _rhs(state + 0.5 * dt * k1)
    k3 = _rhs(state + 0.5 * dt * k2)
    k4 = _rhs(state + dt * k3)
    next_state = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return next_state, next_state[K]


_HILL_GRAD_MODES = ("exact", "regularized", "surrogate_zero")


def _finite_refused(value: Any) -> bool:
    """True when a scalar or array parameter has any non-finite entry."""
    if _holds_tracer(value):
        try:
            arr = jnp.asarray(value)
            return not bool(jnp.all(jnp.isfinite(arr)))
        except jax.errors.ConcretizationTypeError:
            return False
    arr = _asarray_fixed(value)
    with jax.ensure_compile_time_eval():
        return not bool(jnp.all(jnp.isfinite(arr)))


def _cast_for_check(value: Any, dtype: Any) -> Any:
    if _holds_tracer(value):
        return jnp.asarray(value, dtype=dtype)
    with jax.ensure_compile_time_eval():
        return _asarray_fixed(value).astype(dtype)


def _positive_finite_refused(value: Any) -> bool:
    """True when a scalar or array parameter has any non-finite or non-positive entry.

    A fixed value is evaluated at compile time, so it is judged inside ``jax.jit`` as it is eagerly.
    A traced value is judged when it carries a concrete value (``jax.grad``, ``jax.jvp``) and passes when it
    does not (``jax.jit``).
    """
    if _holds_tracer(value):
        try:
            arr = jnp.asarray(value)
            return not bool(jnp.all(jnp.isfinite(arr) & (arr > 0.0)))
        except jax.errors.ConcretizationTypeError:
            return False
    arr = _asarray_fixed(value)
    with jax.ensure_compile_time_eval():
        return not bool(jnp.all(jnp.isfinite(arr) & (arr > 0.0)))


def _hill_unregularized_impl(
    c_e: jax.Array,
    ec50: jax.Array,
    hill_n: jax.Array,
    e_max: jax.Array,
    *,
    surrogate_zero_cusp: bool,
) -> jax.Array:
    @jax.custom_jvp
    def _fn(c: jax.Array, ec_in: jax.Array, n_in: jax.Array, em_in: jax.Array) -> jax.Array:
        dtype = c.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        c_pos = jnp.maximum(c, zero)
        ec = jnp.maximum(ec_in, jnp.asarray(1e-12, dtype=dtype))
        pos = c_pos > zero
        safe_c = jnp.where(pos, c_pos, one)
        logit = n_in * (jnp.log(safe_c) - jnp.log(ec))
        return em_in * jnp.where(pos, jax.nn.sigmoid(logit), zero)

    @_fn.defjvp
    def _jvp(primals, tangents):
        c, ec_in, n_in, em_in = primals
        c_dot, ec_dot, n_dot, em_dot = tangents
        dtype = c.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        ec_floor = jnp.asarray(1e-12, dtype=dtype)

        pos = c > zero
        at_zero = c == zero
        ec_active = ec_in > ec_floor
        ec = jnp.maximum(ec_in, ec_floor)

        safe_c = jnp.where(pos, c, one)
        log_diff = jnp.log(safe_c) - jnp.log(ec)
        p = jnp.where(pos, jax.nn.sigmoid(n_in * log_diff), zero)
        dp = p * (one - p)
        y = em_in * p

        # Exact partials for c > 0 using p * (1 - p) without squaring denom
        df_dc_pos = em_in * n_in * dp / safe_c
        df_dec_pos = -em_in * n_in * dp / ec
        df_dn_pos = jnp.where(dp > zero, em_in * dp * log_diff, zero)

        # Exact right derivative f'(0+) at c == 0:
        #   n > 1 -> 0; n == 1 -> e_max / ec; 0 < n < 1 -> sign(e_max) * inf (exact) or 0 (surrogate_zero)
        inf_signed = jnp.where(
            em_in == zero, zero, jnp.sign(em_in) * jnp.asarray(jnp.inf, dtype=dtype)
        )
        cusp_val = zero if surrogate_zero_cusp else inf_signed
        df_dc_zero = jnp.where(
            n_in > one,
            zero,
            jnp.where(n_in == one, em_in / ec, cusp_val),
        )
        df_dc = jnp.where(pos, df_dc_pos, jnp.where(at_zero, df_dc_zero, zero))
        df_dec = jnp.where(pos & ec_active, df_dec_pos, zero)
        df_dn = jnp.where(pos, df_dn_pos, zero)
        df_dem = p

        y_dot = df_dc * c_dot + df_dec * ec_dot + df_dn * n_dot + df_dem * em_dot
        return y, y_dot

    return _fn(c_e, ec50, hill_n, e_max)


def _hill_regularized_impl(
    c_e: jax.Array,
    ec50: jax.Array,
    hill_n: jax.Array,
    e_max: jax.Array,
    eps_val: float,
) -> jax.Array:
    @jax.custom_jvp
    def _fn(c: jax.Array, ec_in: jax.Array, n_in: jax.Array, em_in: jax.Array) -> jax.Array:
        dtype = c.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        c_pos = jnp.maximum(c, zero)
        ec = jnp.maximum(ec_in, jnp.asarray(1e-12, dtype=dtype))
        eps = jnp.asarray(eps_val, dtype=dtype)
        pos = c_pos > zero
        u = c_pos + eps
        use_diff = c_pos > eps
        safe_c_over_eps = jnp.where(use_diff, zero, c_pos) / eps
        log_u_minus_eps = jnp.where(use_diff, jnp.log(u) - jnp.log(eps), jnp.log1p(safe_c_over_eps))
        neg_delta = -n_in * log_u_minus_eps
        factor = -jnp.expm1(neg_delta)
        safe_factor = jnp.where(pos, factor, one)
        logit = n_in * (jnp.log(u) - jnp.log(ec)) + jnp.log(safe_factor)
        return em_in * jnp.where(pos, jax.nn.sigmoid(logit), zero)

    @_fn.defjvp
    def _jvp(primals, tangents):
        c, ec_in, n_in, em_in = primals
        c_dot, ec_dot, n_dot, em_dot = tangents
        dtype = c.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        ec_floor = jnp.asarray(1e-12, dtype=dtype)

        nonneg = c >= zero
        pos = c > zero
        ec_active = ec_in > ec_floor
        c_pos = jnp.maximum(c, zero)
        ec = jnp.maximum(ec_in, ec_floor)
        eps = jnp.asarray(eps_val, dtype=dtype)

        u = c_pos + eps
        use_diff = c_pos > eps
        safe_c_over_eps = jnp.where(use_diff, zero, c_pos) / eps
        log_u_minus_eps = jnp.where(use_diff, jnp.log(u) - jnp.log(eps), jnp.log1p(safe_c_over_eps))
        log_u_minus_ec = jnp.log(u) - jnp.log(ec)
        neg_delta = -n_in * log_u_minus_eps
        q = jnp.exp(neg_delta)
        factor = -jnp.expm1(neg_delta)
        safe_factor = jnp.where(pos, factor, one)
        a = n_in * log_u_minus_ec
        logit = a + jnp.log(safe_factor)
        logit_safe = jnp.where(pos, logit, zero)
        p = jnp.where(pos, jax.nn.sigmoid(logit_safe), zero)
        one_minus_p = one - p
        sp = jnp.where(pos, jax.nn.softplus(logit_safe), zero)
        p_over_factor = jnp.exp(a - sp)
        y = em_in * p

        df_dc = jnp.where(nonneg, em_in * one_minus_p * (n_in / u) * p_over_factor, zero)
        df_dec = jnp.where(nonneg & ec_active, -em_in * n_in * p * one_minus_p / ec, zero)
        q_log = jnp.where(q > zero, q * log_u_minus_eps, zero)
        df_dn = jnp.where(
            nonneg,
            em_in * one_minus_p * (p * log_u_minus_ec + p_over_factor * q_log),
            zero,
        )
        df_dem = p

        y_dot = df_dc * c_dot + df_dec * ec_dot + df_dn * n_dot + df_dem * em_dot
        return y, y_dot

    return _fn(c_e, ec50, hill_n, e_max)


def hill_occupancy(
    c_e: jax.Array,
    ec50: jax.Array | float,
    hill_n: jax.Array | float = 1.0,
    e_max: jax.Array | float = 1.0,
    *,
    grad_mode: str = "exact",
    c_eps: float = 0.0,
) -> jax.Array:
    """Compute bounded Hill receptor occupancy ``e_max * c_e^n / (ec50^n + c_e^n)``.

    Explicitly separates mathematical, regularized, and surrogate-gradient semantics:

    - ``grad_mode="exact"`` (default): Unregularized forward evaluation with exact
      analytical derivatives via ``jax.custom_jvp``. For ``c_e < 0`` all partials are
      ``0``. At ``c_e == 0``, partials with respect to ``ec50``, ``hill_n``, and
      ``e_max`` are exactly ``0`` for all ``hill_n > 0`` (no ``NaN``), while the right
      derivative ``d/dc_e (0+)`` is ``0`` for ``hill_n > 1``, ``e_max / ec50`` for
      ``hill_n == 1``, and ``sign(e_max) * inf`` (``0`` when ``e_max == 0``) for
      ``0 < hill_n < 1`` (true cusp singularity).
      Under reverse-mode ``jax.grad`` symbolic zero prevents ``inf * 0``; forward-mode
      ``jax.jvp`` with a concrete float tangent ``c_dot = 0.0`` at the ``0 < hill_n < 1``
      cusp produces ``NaN`` — use ``grad_mode="regularized"`` or ``"surrogate_zero"``
      for forward-mode differentiation through ``c_e == 0``.
    - ``grad_mode="regularized"`` (requires finite ``c_eps > 0``): Smooth shifted
      occupancy ``e_max * ((c_+ + c_eps)^n - c_eps^n) / (ec50^n + (c_+ + c_eps)^n - c_eps^n)``
      with ``f(0) == 0`` and finite right derivative ``e_max * n * c_eps^(n-1) / ec50^n``
      at ``c_e == 0`` even for fractional ``0 < hill_n < 1``.
    - ``grad_mode="surrogate_zero"``: Exact unregularized forward value, identical to
      ``"exact"`` everywhere except at the singular cusp ``c_e == 0, 0 < hill_n < 1``,
      where ``d/dc_e`` is replaced by the explicit surrogate ``0.0`` (preserving exact
      ``e_max / ec50`` at ``hill_n == 1``).
    """
    if grad_mode not in _HILL_GRAD_MODES:
        raise ValueError(f"grad_mode must be one of {_HILL_GRAD_MODES}, got {grad_mode!r}")
    if _is_bool_like(c_eps):
        raise ValueError(f"c_eps must be numeric, not bool, got {c_eps!r}")
    if _is_complex_like(c_eps):
        raise ValueError(f"c_eps must be real numeric, not complex, got {c_eps!r}")
    try:
        eps_f = float(c_eps)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"c_eps must be finite and >= 0.0, got {c_eps!r}") from exc
    if not (math.isfinite(eps_f) and eps_f >= 0.0):
        raise ValueError(f"c_eps must be finite and >= 0.0, got {c_eps!r}")
    if grad_mode == "regularized" and eps_f <= 0.0:
        raise ValueError("grad_mode='regularized' requires c_eps > 0.0")
    if grad_mode != "regularized" and eps_f != 0.0:
        raise ValueError(f"c_eps must be 0.0 when grad_mode={grad_mode!r}, got {c_eps!r}")

    if _is_bool_like(c_e):
        raise ValueError(f"c_e must be numeric, not bool, got {c_e!r}")
    if _is_bool_like(ec50):
        raise ValueError(f"ec50 must be numeric, not bool, got {ec50!r}")
    if _is_bool_like(hill_n):
        raise ValueError(f"hill_n must be numeric, not bool, got {hill_n!r}")
    if _is_bool_like(e_max):
        raise ValueError(f"e_max must be numeric, not bool, got {e_max!r}")

    c_arr = jnp.asarray(c_e)
    dtype = c_arr.dtype if jnp.issubdtype(c_arr.dtype, jnp.floating) else (
        jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    )
    c_arr = c_arr.astype(dtype)

    if grad_mode == "regularized" and _positive_finite_refused(_cast_for_check(c_eps, dtype)):
        raise ValueError(f"c_eps must be finite and strictly positive in {dtype}, got {c_eps!r}")
    if _positive_finite_refused(_cast_for_check(ec50, dtype)):
        raise ValueError(f"ec50 must be finite and strictly positive in {dtype}, got {ec50!r}")
    if _positive_finite_refused(_cast_for_check(hill_n, dtype)):
        raise ValueError(f"hill_n must be finite and strictly positive in {dtype}, got {hill_n!r}")
    if _finite_refused(_cast_for_check(e_max, dtype)):
        raise ValueError(f"e_max must be finite in {dtype}, got {e_max!r}")

    ec_arr = jnp.asarray(ec50, dtype=dtype)
    n_arr = jnp.asarray(hill_n, dtype=dtype)
    em_arr = jnp.asarray(e_max, dtype=dtype)

    if grad_mode == "regularized":
        return _hill_regularized_impl(c_arr, ec_arr, n_arr, em_arr, eps_f)
    return _hill_unregularized_impl(
        c_arr,
        ec_arr,
        n_arr,
        em_arr,
        surrogate_zero_cusp=(grad_mode == "surrogate_zero"),
    )


def allosteric_modulation(
    base_value: jax.Array | float,
    occupancy: jax.Array,
    gain: jax.Array | float,
    *,
    mode: str = "multiplicative",
) -> jax.Array:
    """Map receptor occupancy onto a target biophysical parameter."""
    base = jnp.asarray(base_value, dtype=occupancy.dtype)
    g = jnp.asarray(gain, dtype=occupancy.dtype)
    if mode == "multiplicative":
        return base * (1.0 + g * occupancy)
    if mode == "additive":
        return base + g * occupancy
    raise ValueError(f"mode must be 'multiplicative' or 'additive', got {mode!r}")


def make_pkpd_node(
    name: str,
    pk_params: CompartmentPKParams,
    pd_targets: dict[str, dict[str, Any]],
    dt_ms: float,
) -> SubsystemNode:
    """Wrap a PK+PD model as a standard ``SubsystemNode`` for coupled multiscale scans.

    ``pd_targets`` maps output observable names (e.g. ``'g_inh_scale'``) to dicts
    with keys ``base``, ``ec50_key`` (or float ``ec50``), ``gain_key`` (or float ``gain``),
    ``hill_n`` (optional, default 1.0), and ``mode`` (optional, default ``'multiplicative'``).
    """
    validate_pk_params(pk_params)
    K = int(jnp.asarray(pk_params.volumes_L).shape[0])
    init_state = jnp.zeros((K + 1,), dtype=jnp.float64 if jax.config.jax_enable_x64 else jnp.float32)

    def step_fn(
        state: jax.Array,
        inputs: dict[str, jax.Array],
        step_dt_ms: float,
        node_params: dict[str, Any],
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        infusion = inputs.get("infusion", jnp.zeros((), dtype=state.dtype))
        next_state, c_e = step_compartment_pk(
            state,
            infusion,
            step_dt_ms * 1e-3,
            pk_params,
            integrator=node_params.get("pk_integrator", "rk4"),
        )
        obs: dict[str, jax.Array] = {"c_effect": c_e}
        for target_name, spec in pd_targets.items():
            ec50 = node_params[spec["ec50_key"]] if "ec50_key" in spec else spec["ec50"]
            gain = node_params[spec["gain_key"]] if "gain_key" in spec else spec["gain"]
            occ = hill_occupancy(
                c_e,
                ec50,
                spec.get("hill_n", 1.0),
                spec.get("e_max", 1.0),
                grad_mode=spec.get("grad_mode", "exact"),
                c_eps=spec.get("c_eps", 0.0),
            )
            obs[f"{target_name}_occ"] = occ
            obs[target_name] = allosteric_modulation(
                spec["base"], occ, gain, mode=spec.get("mode", "multiplicative")
            )
        return next_state, obs

    out_units = {"c_effect": "conc"}
    for target_name, spec in pd_targets.items():
        out_units[f"{target_name}_occ"] = "fraction"
        out_units[target_name] = str(spec.get("unit", "dimensionless"))

    return SubsystemNode(
        name=name,
        step_fn=step_fn,
        dt_ms=dt_ms,
        init_state=init_state,
        output_units=out_units,
        input_units={"infusion": "conc_mass_per_s"},
    )
