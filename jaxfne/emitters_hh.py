"""Hodgkin-Huxley network kernel: OU noise and graded tanh synapses on an edge list.

Reference: Nejat, Sherfey, Bastos 2026, PLoS One 21(8): e0354021 (GSDR),
Methods Eq. 1; the code that produced Fig. 6 (``HNXJ/GSDR`` ``misc/main.py``
run, read as data): stock Jaxley ``HH()`` plus one per-cell ``Inoise`` OU
channel, ``GradedAMPA``/``GradedGABAa`` with tanh activation. The HH kinetic
parameters below are the classic values assumed in
``artifacts/etudes/gsdr2026/PORT_SPEC.md`` A1 (the reference names ``C_m``
only); a fidelity fix can replace them.

Units are mV, ms, mS/cm2, uF/cm2, uA/cm2 (mS * mV = uA; uA / uF = mV / ms).
The paper's Eq. 1 sign convention holds for intrinsic and synaptic currents
(positive outward hyperpolarizes); the injected drive ``I_inj`` is
depolarizing-positive (inward), matching how the reference adds its stimulus.

Numerics follow the reference solver (jaxley 0.14.0, read as data):
gates advance by exact exponential Euler (``solver_gate``), voltages by
backward Euler with the ionic and synaptic currents linearized at frozen
gates (the reference ``bwd_euler`` split: channels stepped before voltage),
compartments init at ``v = -70`` mV (single-compartment gates at their rate
fixed point; multi-compartment gates at the reference default 0.2, since
the reference never calls ``init_state``), and the ``exp`` arguments are
clipped at 20
(``save_exp``). The HH rate shapes are the classic ones; ``eLeak = -54.3``
is the reference value (``channels/hh.py``).

Function-level only. Configuration, construct and simulate wiring is not here.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import jax
import jax.errors
import jax.numpy as jnp
import numpy as np

from .validation import _holds_tracer, _is_bool_like

# PORT_SPEC.md A1: reference HH values (jaxley channels/hh.py, read as data).
HH_CELL_TYPE_DEFAULTS: dict[str, dict[str, float]] = {
    "E": {
        "gNa_mS_cm2": 120.0, "gK_mS_cm2": 36.0, "gL_mS_cm2": 0.3,
        "ENa_mV": 50.0, "EK_mV": -77.0, "EL_mV": -54.3, "Cm_uF_cm2": 1.0,
    },
    "Ig": {
        "gNa_mS_cm2": 120.0, "gK_mS_cm2": 36.0, "gL_mS_cm2": 0.3,
        "ENa_mV": 50.0, "EK_mV": -77.0, "EL_mV": -54.3, "Cm_uF_cm2": 1.0,
    },
    "Il": {
        "gNa_mS_cm2": 120.0, "gK_mS_cm2": 36.0, "gL_mS_cm2": 0.3,
        "ENa_mV": 50.0, "EK_mV": -77.0, "EL_mV": -54.3, "Cm_uF_cm2": 1.0,
    },
}

_PARAM_FIELDS = (
    "gNa_mS_cm2", "gK_mS_cm2", "gL_mS_cm2",
    "ENa_mV", "EK_mV", "EL_mV", "Cm_uF_cm2",
)

# PORT_SPEC.md section 3, Fig. 6 run values (the builder defaults differ;
# the run values win): per-cell tau ~ U(10, 50), sigma = clip(U(-0.1, 0.1)).
# No in-tree code imports these three names (the GSDR runner draws from the
# same ranges via literals in run_gsdr.py:ou_hyperparams); they are kept as
# the documented run values, not wired defaults.
HH_OU_TAU_LO = 10.0
HH_OU_TAU_HI = 50.0
HH_OU_SIGMA_CLIP = 0.05

# PORT_SPEC.md A5: spike readout threshold of the reference loss.
HH_SPIKE_THR_MV = -20.0

# Resting voltage used for V0 when the caller passes none (reference v_init).
HH_V_REST_MV = -70.0

# Reference gate default state (jaxley 0.14.0 ``channels/hh.py`` default
# ``m = h = n = 0.2``). The reference integrate path never calls
# ``init_state``, so gates start here, not at their rate fixed point. The
# multi-compartment path uses this when ``gate_init`` is None; the
# single-compartment path keeps its rate-fixed-point init unless
# ``gate_init`` is given explicitly.
HH_GATE_DEFAULT = 0.2

# Clip of exp() arguments (the reference save_exp(max_value=20.0)).
_SAVE_EXP_MAX = 20.0


# Declared entry-point defaults with PORT_SPEC.md reference values (finding 3).
# Section 4, Fig. 6 run values (code-observed, all three graded classes):
# tanh slope 5.0 mV, threshold -20.0 mV; s(0) 0.1 for the connected classes
# (AMPA, GABAa; GABAb s(0) 0.01 is defined but never connected).
HH_GRADED_SLOPE_DEFAULT = 5.0
HH_GRADED_VTH_DEFAULT = -20.0
HH_GRADED_S0_DEFAULT = 0.1

# Section 3, Fig. 6 run value: OU sigma clip upper (clip(U(-0.1, 0.1), 0, 0.05));
# the lane works in uA/cm2, so the GSDR runner scales it by 1000 (mA/cm2 -> uA/cm2).
HH_OU_SIGMA_DEFAULT = 0.05

# Lane-local OU tau fallback (ms): used when ou_tau is absent and noise is
# not live (no ou_key, or effective sigma all zero). PORT_SPEC.md section 3
# gives a per-cell U(10, 50) range, not a single value, so a live noise run
# must pass ou_tau explicitly (refused when absent). Note the fallback is
# consumed when ou_key is present with zero effective sigma: the channel
# still steps, holding ou at 0.
HH_OU_TAU_FALLBACK_MS = 20.0


def _save_exp(x):
    """``exp(min(x, 20))``: the reference overflow guard (solver_gate)."""
    return jnp.exp(jnp.minimum(x, _SAVE_EXP_MAX))


_X_OVER_EXPM1_SMALL = 0.25
_X_OVER_EXPM1_LARGE = 38.0


def _x_over_expm1(x):
    """Smooth ``x / (exp(x) - 1)`` accurate in float32/float64 for value and AD across all regimes."""
    small = jnp.abs(x) < _X_OVER_EXPM1_SMALL
    large = x > _X_OVER_EXPM1_LARGE
    safe_x = jnp.where(small | large, 1.0, x)
    x_small = jnp.where(small, x, 0.0)
    x2 = x_small * x_small
    # 12th-order Bernoulli series (Horner in x^2): remainder < 4e-16 for |x| <= 0.5
    taylor = 1.0 - 0.5 * x_small + x2 * (
        1.0 / 12.0
        + x2 * (
            -1.0 / 720.0
            + x2 * (
                1.0 / 30240.0
                + x2 * (
                    -1.0 / 1209600.0
                    + x2 * (1.0 / 47900160.0 - (691.0 / 1307674368000.0) * x2)
                )
            )
        )
    )
    exact = x / jnp.expm1(safe_x)
    x_pos = jnp.where(large, x, _X_OVER_EXPM1_LARGE)
    asymp = x_pos * jnp.exp(-x_pos)
    return jnp.where(small, taylor, jnp.where(large, asymp, exact))


def _hh_rate_coeffs(v):
    """Classic HH rate coefficients at absolute voltage ``v`` (elementwise).

    Same kinetics as the reference ``HH.m/h/n_gate`` (absolute-voltage form);
    ``vv = v + 65`` is the rest-relative frame.
    """
    vv = v + 65.0
    am = _x_over_expm1((25.0 - vv) / 10.0)
    bm = 4.0 * _save_exp(-vv / 18.0)
    ah = 0.07 * _save_exp(-vv / 20.0)
    bh = 1.0 / (_save_exp((30.0 - vv) / 10.0) + 1.0)
    an = 0.1 * _x_over_expm1((10.0 - vv) / 10.0)
    bn = 0.125 * _save_exp(-vv / 80.0)
    return am, bm, ah, bh, an, bn


def _exp_euler_gate(x, dt_ms, alpha, beta):
    """Exact exponential-Euler step for ``dx/dt = alpha(1-x) - beta x``."""
    tau = 1.0 / (alpha + beta)
    x_inf = alpha * tau
    ratio = dt_ms / tau
    e = _save_exp(-ratio)
    one_minus_e = jnp.where(ratio < 1e-3, -jnp.expm1(-ratio), 1.0 - e)
    return x * e + x_inf * one_minus_e


_DISALLOWED_DTYPE_KINDS = ("b", "U", "S", "O", "c")


def _is_nonreal_scalar(value: Any) -> bool:
    """Return True for bool-like, string/bytes, bytearray, complex, or 0-D non-real arrays."""
    if _is_bool_like(value) or isinstance(value, (str, bytes, bytearray, complex, np.complexfloating)):
        return True
    dtype = getattr(value, "dtype", None)
    if dtype is not None and getattr(value, "ndim", None) == 0:
        try:
            return np.dtype(dtype).kind in _DISALLOWED_DTYPE_KINDS
        except TypeError:
            return False
    return False


def _check_real_array_input(value: Any, name: str, *, msg: str | None = None) -> np.ndarray:
    """Convert concrete real array-like ``value`` to float64, refusing non-real dtypes/elements."""
    err = msg or f"{name} must hold real numbers; got {value!r}"
    if isinstance(value, (np.ndarray, jax.Array)):
        if np.dtype(value.dtype).kind in _DISALLOWED_DTYPE_KINDS:
            raise ValueError(err)
    else:
        stack = [value]
        while stack:
            item = stack.pop()
            if isinstance(item, (list, tuple)):
                stack.extend(item)
            elif isinstance(item, (np.ndarray, jax.Array)):
                if np.dtype(item.dtype).kind in _DISALLOWED_DTYPE_KINDS:
                    raise ValueError(err)
            elif _is_nonreal_scalar(item):
                raise ValueError(err)
    raw = np.asarray(value)
    if raw.dtype.kind in _DISALLOWED_DTYPE_KINDS:
        raise ValueError(err)
    try:
        return raw.astype(np.float64)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(err)


def _exact_int(value: Any, name: str) -> int:
    """Validate and return a non-bool, non-string exact integer."""
    if _is_nonreal_scalar(value):
        raise ValueError(f"{name} must hold integers; got {value!r}")
    if isinstance(value, (int, np.integer)):
        return int(value)
    dtype = getattr(value, "dtype", None)
    if dtype is not None and getattr(value, "ndim", None) == 0:
        try:
            if np.dtype(dtype).kind in ("i", "u"):
                return int(value)
        except TypeError:
            pass
    raise ValueError(f"{name} must hold integers; got {value!r}")


def _host_all(given: Any, dtype: Any, converted: jax.Array, predicate) -> bool:
    """``bool(all(predicate(x)))`` for a concrete or concrete-primal input of ``simulate_hh``.

    A fixed ``given`` is converted and judged at compile time, so inside ``jax.jit`` it gets the answer it gets
    eagerly (``converted`` is traced there). A tracer with a concrete primal (e.g. eager ``jax.jvp``) is
    checked on ``converted``; an abstract tracer (e.g. ``jax.jit``) skips host evaluation and returns ``True``.
    """
    if not _holds_tracer(given):
        with jax.ensure_compile_time_eval():
            return bool(jnp.all(predicate(jnp.asarray(given, dtype))))
    try:
        return bool(jnp.all(predicate(converted)))
    except jax.errors.ConcretizationTypeError:
        return True


def _require_finite_dt(value: Any, name: str) -> None:
    """Refuse ``value`` unless it is finite and > 0 (eager calls only).

    Under ``jit`` the ``float()`` conversion fails loudly instead of
    validating; jitted use validates ``dt`` once at the entry point
    (:func:`simulate_hh` refuses a non-finite or non-positive ``dt_ms``).
    A ``str``, ``bytes``, ``bytearray``, or bool-like value is refused with
    ``TypeError``, since ``float()`` would parse or coerce it silently.
    """
    if isinstance(value, (str, bytes, bytearray)) or _is_bool_like(value):
        raise TypeError(f"{name} must be a real number; got {value!r}")
    dtype = getattr(value, "dtype", None)
    if dtype is not None and getattr(value, "ndim", None) == 0:
        try:
            bad_kind = np.dtype(dtype).kind in ("U", "S", "O")
        except TypeError:
            bad_kind = False
        if bad_kind:
            raise TypeError(f"{name} must be a real number; got {value!r}")
    try:
        dt = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must be finite and > 0; got {value!r}")
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"{name} must be finite and > 0; got {value!r}")


def hh_gate_inf(v):
    """Rate fixed point ``(m, h, n)`` at voltage ``v`` (the reference init)."""
    am, bm, ah, bh, an, bn = _hh_rate_coeffs(v)
    return (am / (am + bm), ah / (ah + bh), an / (an + bn))


def _check_gate_init(value: Any) -> float | None:
    """Validate the ``gate_init`` kernel argument; return a float or None."""
    if value is None:
        return None
    if _is_nonreal_scalar(value):
        raise ValueError(
            f"gate_init must be a finite number or None; got {value!r}"
        )
    try:
        g = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(
            f"gate_init must be a finite number or None; got {value!r}"
        )
    if not math.isfinite(g):
        raise ValueError(
            f"gate_init must be a finite number or None; got {value!r}"
        )
    return g


class HHParams:
    """Per-neuron HH parameters: float arrays of shape [N], with cell labels."""

    def __init__(self, labels: tuple[str, ...], **columns: jax.Array) -> None:
        self.labels = labels
        for field in _PARAM_FIELDS:
            setattr(self, field, columns[field])

    _fields = _PARAM_FIELDS

    def _replace(self, **kwargs: jax.Array) -> "HHParams":
        columns = {f: kwargs.get(f, getattr(self, f)) for f in _PARAM_FIELDS}
        return HHParams(labels=self.labels, **columns)


def _check_physical_hh_override(ctype: str, type_fields: Mapping[str, float]) -> None:
    """Refuse non-real, non-finite, or unphysical HH parameter overrides."""
    defaults = HH_CELL_TYPE_DEFAULTS[ctype]

    def _resolved(field: str) -> float:
        raw = type_fields.get(field, defaults[field])
        if isinstance(raw, (bool, np.bool_, str, bytes)):
            raise ValueError(
                f"overrides for cell type {ctype!r}: {field}={raw!r} must be "
                "a finite real number"
            )
        try:
            value = float(raw)
        except (TypeError, ValueError):
            raise ValueError(
                f"overrides for cell type {ctype!r}: {field}={raw!r} must be "
                "a finite real number"
            )
        if not math.isfinite(value):
            raise ValueError(
                f"overrides for cell type {ctype!r}: {field}={raw!r} must be "
                "a finite real number"
            )
        return value

    for field in _PARAM_FIELDS:
        value = _resolved(field)
        if field == "Cm_uF_cm2" and not value > 0.0:
            raise ValueError(
                f"overrides for cell type {ctype!r}: {field}={value} must be "
                "above 0 for the kernel to integrate it"
            )
        if field in ("gNa_mS_cm2", "gK_mS_cm2", "gL_mS_cm2") and not value >= 0.0:
            raise ValueError(
                f"overrides for cell type {ctype!r}: {field}={value} must be "
                "at or above 0 for the kernel to integrate it"
            )


def _check_receptors(
    receptor_e_rev,
    receptor_tau_r,
    receptor_tau_d,
    receptor_slope,
    receptor_vth,
    receptor_s0,
):
    """Validate receptor arrays and initial gating ``s0`` on the host."""
    e_rev = _check_real_array_input(
        receptor_e_rev, "receptor_e_rev",
        msg=f"receptor_e_rev must hold finite real numbers; got {receptor_e_rev!r}",
    ).reshape(-1)
    tau_r = _check_real_array_input(
        receptor_tau_r, "receptor_tau_r",
        msg=f"receptor_tau_r must hold finite real numbers; got {receptor_tau_r!r}",
    ).reshape(-1)
    tau_d = _check_real_array_input(
        receptor_tau_d, "receptor_tau_d",
        msg=f"receptor_tau_d must hold finite real numbers; got {receptor_tau_d!r}",
    ).reshape(-1)
    slope = _check_real_array_input(
        receptor_slope, "receptor_slope",
        msg=f"receptor_slope must hold finite real numbers; got {receptor_slope!r}",
    ).reshape(-1)
    vth = _check_real_array_input(
        receptor_vth, "receptor_vth",
        msg=f"receptor_vth must hold finite real numbers; got {receptor_vth!r}",
    ).reshape(-1)
    if not (e_rev.shape == tau_r.shape == tau_d.shape == slope.shape == vth.shape):
        raise ValueError(
            "receptor_e_rev, receptor_tau_r, receptor_tau_d, receptor_slope and "
            f"receptor_vth must have the same length; got {[a.size for a in (e_rev, tau_r, tau_d, slope, vth)]}"
        )
    for name, arr in (
        ("receptor_e_rev", e_rev),
        ("receptor_tau_r", tau_r),
        ("receptor_tau_d", tau_d),
        ("receptor_slope", slope),
        ("receptor_vth", vth),
    ):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} must be finite for every receptor; got {arr.tolist()}")
    if np.any(tau_r <= 0):
        raise ValueError(f"receptor_tau_r must be > 0 for every receptor; got {tau_r.tolist()}")
    if np.any(tau_d <= 0):
        raise ValueError(f"receptor_tau_d must be > 0 for every receptor; got {tau_d.tolist()}")
    if np.any(slope <= 0):
        raise ValueError(f"receptor_slope must be > 0 for every receptor; got {slope.tolist()}")
    if _is_nonreal_scalar(receptor_s0):
        raise ValueError(f"receptor_s0 must be a number; got {receptor_s0!r}")
    try:
        s0 = float(receptor_s0)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"receptor_s0 must be a number; got {receptor_s0!r}")
    if not math.isfinite(s0):
        raise ValueError(f"receptor_s0 must be finite; got {receptor_s0!r}")
    return e_rev, tau_r, tau_d, slope, vth, s0


def make_hh_params(
    labels: Sequence[str],
    overrides: Mapping[str, Mapping[str, float]] | None = None,
) -> HHParams:
    """Build :class:`HHParams` for one cell type per neuron.

    Defaults: classic HH values (``HH_CELL_TYPE_DEFAULTS``; PORT_SPEC.md A1).

    ``overrides`` maps a cell type to a dict of field overrides (field names as
    in :class:`HHParams`). Unknown cell types, unknown fields, and overrides
    for a cell type absent from ``labels`` raise ``ValueError``.
    """
    labels = tuple(str(lab) for lab in labels)
    for lab in labels:
        if lab not in HH_CELL_TYPE_DEFAULTS:
            raise ValueError(
                f"unknown HH cell type {lab!r}; expected one of {sorted(HH_CELL_TYPE_DEFAULTS)}"
            )
    overrides = {} if overrides is None else overrides
    for ctype, fields in overrides.items():
        if ctype not in HH_CELL_TYPE_DEFAULTS:
            raise ValueError(
                f"overrides name unknown HH cell type {ctype!r}; "
                f"expected one of {sorted(HH_CELL_TYPE_DEFAULTS)}"
            )
        if ctype not in labels:
            raise ValueError(f"overrides name cell type {ctype!r}, which is not in labels {labels}")
        for field in fields:
            if field not in _PARAM_FIELDS:
                raise ValueError(
                    f"unknown HH parameter field {field!r} for cell type {ctype!r}; "
                    f"expected one of {_PARAM_FIELDS}"
                )
        _check_physical_hh_override(ctype, fields)
    columns = {}
    for field in _PARAM_FIELDS:
        values = [
            float(overrides.get(lab, {}).get(field, HH_CELL_TYPE_DEFAULTS[lab][field]))
            for lab in labels
        ]
        columns[field] = jnp.asarray(np.asarray(values, dtype=np.float64))
    return HHParams(labels=labels, **columns)


def hh_step(state, I_inj, params: HHParams, dt_ms: float):
    """One split step of the classic HH equations for a vector of cells.

    Gates advance by exact exponential Euler at frozen voltage; then voltage
    advances by backward Euler with the ionic current linearized at the new
    gates (``(v + dt*c/Cm) / (1 + dt*G/Cm)``): the reference operator split
    (channels stepped before voltage). ``state`` is ``(v, m, h, n)``:
    membrane voltage (mV, absolute) and gating variables. ``I_inj`` is
    depolarizing-positive injected current (inward). Returns ``(v, m, h, n)``.
    Pure ``jax.numpy``; dtype follows the inputs. ``dt_ms`` is validated by
    the caller (:func:`simulate_hh` and
    :func:`jaxfne._construct_hh.hh_kernel_args` refuse a non-finite or
    non-positive ``dt``); the stepper itself stays jittable.
    """
    v, m, h, n = state
    p = params
    am, bm, ah, bh, an, bn = _hh_rate_coeffs(v)
    m = _exp_euler_gate(m, dt_ms, am, bm)
    h = _exp_euler_gate(h, dt_ms, ah, bh)
    n = _exp_euler_gate(n, dt_ms, an, bn)
    g_na = p.gNa_mS_cm2 * m ** 3 * h
    g_k = p.gK_mS_cm2 * n ** 4
    g_l = p.gL_mS_cm2
    g_tot = g_na + g_k + g_l
    c_tot = g_na * p.ENa_mV + g_k * p.EK_mV + g_l * p.EL_mV + I_inj
    v = (v + c_tot / p.Cm_uF_cm2 * dt_ms) / (1.0 + g_tot / p.Cm_uF_cm2 * dt_ms)
    return (v, m, h, n)


def graded_activation(v_pre, v_th: float = HH_GRADED_VTH_DEFAULT,
                      slope: float = HH_GRADED_SLOPE_DEFAULT):
    """Tanh activation of the graded synapses: ``0.5 * (1 + tanh((Vpre-Vth)/slope))``.

    Defaults are the Fig. 6 run values (PORT_SPEC.md section 4).
    """
    return 0.5 * (1.0 + jnp.tanh((v_pre - v_th) / slope))


def _graded_syn_raw(s, v_pre, tau_d, tau_r, slope, v_th, dt):
    act = graded_activation(v_pre, v_th, slope)
    return s + ((-s / tau_d) + act * (1.0 - s) / tau_r) * dt


def _graded_syn_step_held(s, v_pre, tau_d, tau_r, slope, v_th, dt):
    """AD-safe graded-synapse step that holds ``s`` when the update is non-finite."""
    raw = _graded_syn_raw(
        jax.lax.stop_gradient(s),
        jax.lax.stop_gradient(v_pre),
        jax.lax.stop_gradient(tau_d),
        jax.lax.stop_gradient(tau_r),
        jax.lax.stop_gradient(slope),
        jax.lax.stop_gradient(v_th),
        jax.lax.stop_gradient(dt),
    )
    ok = jnp.isfinite(raw)
    new_s = _graded_syn_raw(
        jnp.where(ok, s, 0.0),
        jnp.where(ok, v_pre, 0.0),
        jnp.where(ok, tau_d, 1.0),
        jnp.where(ok, tau_r, 1.0),
        jnp.where(ok, slope, 1.0),
        jnp.where(ok, v_th, 0.0),
        jnp.where(ok, dt, 1.0),
    )
    return jnp.where(ok, new_s, s), ok


def graded_syn_step(s, v_pre, tau_d: float, tau_r: float,
                    slope: float = HH_GRADED_SLOPE_DEFAULT,
                    v_th: float = HH_GRADED_VTH_DEFAULT, dt: float = 0.1):
    """One graded-synapse gating step: ``ds/dt = -s/tauD + act*(1-s)/tauR``.

    ``slope``/``v_th`` default to the Fig. 6 run values (PORT_SPEC.md
    section 4). A non-finite update keeps the old ``s`` (the reference
    float32 barrier). ``dt`` is validated by the caller (:func:`simulate_hh`
    refuses a non-finite or non-positive ``dt``); the stepper itself stays
    pure ``jax.numpy`` (jittable and differentiable).
    """
    s_next, _ = _graded_syn_step_held(s, v_pre, tau_d, tau_r, slope, v_th, dt)
    return s_next


def graded_syn_current(g, s, v_post, e_rev):
    """``I_syn = g * s * (Vpost - E_rev)``, outward-positive (paper Eq. 1)."""
    return g * s * (v_post - e_rev)


def _ou_raw(n, xi, mean, sigma, tau, dt, dtype, exact: bool):
    mean_j = jnp.asarray(mean, dtype=dtype)
    sigma_j = jnp.asarray(sigma, dtype=dtype)
    tau_j = jnp.asarray(tau, dtype=dtype)
    dt_j = jnp.asarray(dt, dtype=dtype)
    if exact:
        x = dt_j / tau_j
        decay = jnp.exp(-x)
        std = sigma_j * jnp.sqrt(jnp.maximum(-jnp.expm1(-2.0 * x), 0.0))
        return mean_j + (n - mean_j) * decay + std * xi
    return n + (mean_j - n) / tau_j * dt_j + sigma_j * jnp.sqrt(2.0 / tau_j) * xi * jnp.sqrt(dt_j)


def _ou_step_held(n, xi, mean, sigma, tau, dt, dtype, exact: bool = False):
    """AD-safe OU step that holds ``n`` when the update is non-finite."""
    raw = _ou_raw(
        jax.lax.stop_gradient(n),
        xi,
        jax.lax.stop_gradient(mean),
        jax.lax.stop_gradient(sigma),
        jax.lax.stop_gradient(tau),
        jax.lax.stop_gradient(dt),
        dtype,
        exact,
    )
    ok = jnp.isfinite(raw)
    new_n = _ou_raw(
        jnp.where(ok, n, 0.0),
        xi,
        jnp.where(ok, mean, 0.0),
        jnp.where(ok, sigma, 0.0),
        jnp.where(ok, tau, 1.0),
        jnp.where(ok, dt, 1.0),
        dtype,
        exact,
    )
    return jnp.where(ok, new_n, n), ok


def ou_step(n, key, mean: float = 0.0, sigma: float = HH_OU_SIGMA_DEFAULT,
            tau: float = HH_OU_TAU_FALLBACK_MS, dt: float = 0.1,
            *, exact: bool = False):
    """One Ornstein-Uhlenbeck step (the reference ``Inoise.update_states``).

    Default (``exact=False``) preserves bit-exact Euler-Maruyama compatibility:
    ``n += (mean - n)/tau * dt + sigma * sqrt(2/tau) * xi * sqrt(dt)`` with
    ``xi ~ N(0, 1)`` drawn from ``key``; the noise current is ``-n``
    (outward-positive). When ``exact=True``, uses the exact OU transition law
    ``mean + (n - mean) * exp(-dt/tau) + sigma * sqrt(1 - exp(-2*dt/tau)) * xi``,
    preserving exact stationary variance ``sigma^2`` and lag-1 autocorrelation
    ``exp(-dt/tau)`` for every ``dt > 0``. A non-finite update keeps the old ``n``.
    """
    dtype = jnp.asarray(n).dtype
    xi = jax.random.normal(key, shape=jnp.shape(n), dtype=dtype)
    n_next, _ = _ou_step_held(n, xi, mean, sigma, tau, dt, dtype, exact=exact)
    return n_next


_EDGE_ARGS = ("edge_pre", "edge_post", "edge_weight", "edge_receptor")


def _check_edges(N, R, given):
    """Validate the four edge arrays; return numpy arrays, or None when all are absent.

    ``edge_weight`` may be a JAX tracer (``jax.jit``/``jax.grad`` through the
    kernel): only its static checks (ndim, length) apply then, since value
    checks need concrete values. Every concrete input takes the strict path
    exactly as before.
    """
    missing = [k for k in _EDGE_ARGS if given[k] is None]
    if missing and len(missing) < len(_EDGE_ARGS):
        raise ValueError(f"edge arrays must be all given or all None; missing {missing}")
    if missing:
        return None
    arrs: dict[str, Any] = {}
    abstract_weight = False
    for k in _EDGE_ARGS:
        v = given[k]
        if k == "edge_weight" and isinstance(v, jax.Array):
            try:
                arrs[k] = np.asarray(v)
            except Exception:
                # A tracer under jit/grad (a concrete JAX array always
                # converts): keep it in JAX land, check values never.
                arrs[k] = jnp.asarray(v)
                abstract_weight = True
        else:
            arrs[k] = np.asarray(v)
        if arrs[k].ndim != 1:
            raise ValueError(f"{k} must be one-dimensional, got shape {arrs[k].shape}")
    lengths = {k: a.shape[0] for k, a in arrs.items()}
    if len(set(lengths.values())) > 1:
        raise ValueError(f"edge arrays must have equal lengths; got {lengths}")

    def _ints(name):
        a = _check_real_array_input(given[name], name, msg=f"{name} must hold integers")
        if not np.all(np.isfinite(a)) or np.any(a != np.round(a)):
            raise ValueError(f"{name} must hold integers")
        return a.astype(np.int64)

    pre = _ints("edge_pre")
    post = _ints("edge_post")
    rec = _ints("edge_receptor")
    if pre.size and (pre.min() < 0 or pre.max() >= N):
        raise ValueError(f"edge_pre must index cells in [0, {N}); got min {pre.min()}, max {pre.max()}")
    if post.size and (post.min() < 0 or post.max() >= N):
        raise ValueError(f"edge_post must index cells in [0, {N}); got min {post.min()}, max {post.max()}")
    if rec.size and (rec.min() < 0 or rec.max() >= R):
        raise ValueError(f"edge_receptor must index receptors in [0, {R}); got min {rec.min()}, max {rec.max()}")
    weight = arrs["edge_weight"]
    if abstract_weight:
        # Static checks only; finiteness and sign need concrete values.
        return {"pre": pre, "post": post, "weight": weight, "receptor": rec}
    weight = _check_real_array_input(
        given["edge_weight"],
        "edge_weight",
        msg=f"edge_weight must be finite real numbers; got {given['edge_weight']!r}",
    )
    if not np.all(np.isfinite(weight)):
        raise ValueError(f"edge_weight must be finite; got {weight}")
    if np.any(weight < 0.0):
        raise ValueError(f"edge_weight must be >= 0 (the reversal sets the sign); got min {weight.min()}")
    return {"pre": pre, "post": post, "weight": weight, "receptor": rec}


# ---------------------------------------------------------------------------
# Optional per-cell compartment morphology (multi-compartment HH route).
#
# The default kernel path is one compartment per cell. The reference GSDR
# cell instead has 4 compartments (2 branches x ncomp=2, jaxley defaults
# r = 1 um, l = 10 um, Ra = 5000 ohm cm, HH in every compartment;
# ``artifacts/etudes/papers/gsdr2026/CALIBRATION.md`` section 6.10):
# presynaptic V and recording at branch 0 loc 0.0, synapses onto branch 1
# loc 1.0, stimulus onto branch 1 loc 0.0. The mapping to compartment
# indices is branch 0 loc 0.0 -> 0, branch 0 loc 1.0 -> 1,
# branch 1 loc 0.0 -> 2, branch 1 loc 1.0 -> 3
# (:func:`reference_4comp_morphology`).
#
# Axial coupling follows the reference discretization (jaxley 0.14.0, read
# as data): ``compute_axial_conductances`` in
# ``site-packages/jaxley/utils/morph_attributes.py`` (half-segment
# resistive loads ``(l/2)/r^2/pi``, series resistance over the two halves,
# divided by the sink compartment area and capacitance, ``1e7`` for
# ``S/cm/um`` -> ``mS/cm2``) and the implicit backward-Euler voltage update
# ``step_voltage_implicit_with_dhs_solve`` in
# ``site-packages/jaxley/solver_voltage.py`` (diagonals ``1 + dt*g/Cm``
# plus the axial terms, right-hand side ``v + dt*c/Cm``; the reference
# branchpoint node is eliminated by substitution, which for a pairwise
# junction equals the two-half series formula used here). Per-compartment
# HH gates step exactly as the single-compartment path
# (:func:`_exp_euler_gate` at frozen voltage, then the linearized
# backward-Euler voltage step). Point-process inputs convert by the target
# compartment area (``convert_point_process_to_distributed`` in
# ``site-packages/jaxley/utils/cell_utils.py``: ``nA / area_um2 * 1e5``).
# ---------------------------------------------------------------------------


def point_process_to_distributed(current_nA, area_um2):
    """Convert a point-process current (nA) to a density (uA/cm2).

    ``current_nA / area_um2 * 1e5``: the reference
    ``convert_point_process_to_distributed`` (jaxley 0.14.0,
    ``site-packages/jaxley/utils/cell_utils.py``), applied with the target
    compartment area for synapse conductances (uS -> mS/cm2, same factor)
    and stimulus currents (nA -> uA/cm2).
    """
    if _holds_tracer(current_nA, area_um2):
        return jnp.asarray(current_nA) / jnp.asarray(area_um2) * 1e5
    return np.asarray(current_nA, dtype=np.float64) / np.asarray(area_um2, dtype=np.float64) * 1e5


class HHMorphology:
    """Per-cell compartment geometry shared by every cell of a population.

    ``parents[k]`` is the index of compartment ``k``'s parent, ``-1`` for
    the root; ``length_um[k]`` / ``radius_um[k]`` are the per-compartment
    cylinder length and radius (um); ``ra_ohmcm`` is the scalar axial
    resistivity (ohm cm). Areas (um2) are ``2*pi*r*l`` per compartment.
    """

    def __init__(self, parents, length_um, radius_um, ra_ohmcm=5000.0) -> None:
        self.parents = tuple(_exact_int(p, "morphology parents") for p in parents)
        self.length_um = tuple(float(v) for v in length_um)
        self.radius_um = tuple(float(v) for v in radius_um)
        self.ra_ohmcm = float(ra_ohmcm)
        self.area_um2 = tuple(
            2.0 * math.pi * r * le
            for r, le in zip(self.radius_um, self.length_um)
        )

    @property
    def n_comp(self) -> int:
        """Number of compartments."""
        return len(self.parents)


def reference_4comp_morphology() -> HHMorphology:
    """The GSDR reference geometry: 2 branches x 2 compartments (4 total).

    jaxley defaults (``site-packages/jaxley/modules/compartment.py``:
    ``Compartment.compartment_params``): length 10 um, radius 1 um, axial
    resistivity 5000 ohm cm, capacitance 1 uF/cm2. Compartments form the
    chain 0 - 1 - 2 - 3 (branch 0 loc 0.0 -> 0 through branch 1 loc 1.0
    -> 3), so ``parents == (-1, 0, 1, 2)``.
    """
    return HHMorphology(
        parents=(-1, 0, 1, 2),
        length_um=(10.0, 10.0, 10.0, 10.0),
        radius_um=(1.0, 1.0, 1.0, 1.0),
        ra_ohmcm=5000.0,
    )


def _check_morphology(morphology) -> dict[str, Any]:
    """Validate ``morphology``; return arrays, links and base axial conductances."""
    if not isinstance(morphology, HHMorphology):
        raise ValueError(
            f"morphology must be an HHMorphology; got {morphology!r}"
        )
    parents = np.asarray(morphology.parents)
    length = np.asarray(morphology.length_um, dtype=np.float64)
    radius = np.asarray(morphology.radius_um, dtype=np.float64)
    try:
        ra = float(morphology.ra_ohmcm)
    except (TypeError, ValueError):
        raise ValueError(f"morphology ra_ohmcm must be a number; got {morphology.ra_ohmcm!r}")
    area = np.asarray(morphology.area_um2, dtype=np.float64)
    n_comp = int(parents.shape[0])
    if not (length.shape == (n_comp,) and radius.shape == (n_comp,) and area.shape == (n_comp,)):
        raise ValueError(
            "morphology parents, length_um, radius_um and area_um2 must have "
            f"equal lengths; got {parents.shape}, {length.shape}, {radius.shape}, {area.shape}"
        )
    if n_comp < 1:
        raise ValueError(f"morphology must hold at least one compartment; got {n_comp}")
    if not (np.all(np.isfinite(length)) and np.all(length > 0.0)):
        raise ValueError(f"morphology length_um must be finite and > 0; got {length}")
    if not (np.all(np.isfinite(radius)) and np.all(radius > 0.0)):
        raise ValueError(f"morphology radius_um must be finite and > 0; got {radius}")
    if not (math.isfinite(ra) and ra > 0.0):
        raise ValueError(f"morphology ra_ohmcm must be finite and > 0; got {morphology.ra_ohmcm!r}")
    if not (np.all(np.isfinite(area)) and np.all(area > 0.0)):
        raise ValueError(f"morphology area_um2 must be finite and > 0; got {area}")
    if not np.all(np.isfinite(parents)) or np.any(parents != np.round(parents)):
        raise ValueError(f"morphology parents must hold integers; got {parents}")
    parents = parents.astype(np.int64)
    if int(np.sum(parents == -1)) != 1:
        raise ValueError(
            f"morphology parents must hold exactly one root (-1); got {parents.tolist()}"
        )
    if np.any(parents < -1) or np.any(parents >= n_comp):
        raise ValueError(
            f"morphology parents must index compartments in [0, {n_comp}) or be -1; "
            f"got {parents.tolist()}"
        )
    if np.any(parents == np.arange(n_comp)):
        raise ValueError(
            f"morphology parents must not self-parent; got {parents.tolist()}"
        )
    for k in range(n_comp):
        seen = 0
        node = k
        while parents[node] != -1:
            node = int(parents[node])
            seen += 1
            if seen > n_comp:
                raise ValueError(
                    f"morphology parents must be acyclic; got {parents.tolist()}"
                )
    link_child = np.asarray(
        [k for k in range(n_comp) if parents[k] != -1], dtype=np.int64
    )
    link_parent = parents[link_child]
    # Base axial conductances (mS/cm2 at Cm = 1) per link and direction,
    # sink side first: A[link, 0] sinks in link_child, A[link, 1] in
    # link_parent (the reference ``compute_axial_conductances`` c2c form).
    load = (length / 2.0) / radius ** 2 / math.pi
    rsum = (load[link_child] + load[link_parent]) * ra
    axial = np.zeros((link_child.shape[0], 2), dtype=np.float64)
    axial[:, 0] = 1.0 / rsum / area[link_child] * 1e7
    axial[:, 1] = 1.0 / rsum / area[link_parent] * 1e7
    if not np.all(np.isfinite(axial)) or np.any(axial <= 0.0):
        raise ValueError(f"morphology yields non-finite axial conductances; got {axial}")
    return {
        "n_comp": n_comp,
        "parents": parents,
        "area": area,
        "link_child": link_child,
        "link_parent": link_parent,
        "axial_base": axial,
    }


def _comp_index_array(values, n, lo_name: str) -> np.ndarray:
    """Broadcast-or-check an integer compartment selection of length ``n``."""
    if values is None:
        return np.zeros((n,), dtype=np.int64)
    a = _check_real_array_input(values, lo_name, msg=f"{lo_name} must hold integers; got {values!r}")
    if a.ndim == 0:
        a = np.full((n,), float(a))
    if a.ndim != 1 or a.shape[0] != n:
        raise ValueError(
            f"{lo_name} must be a scalar or shape ({n},); got shape {a.shape}"
        )
    if not np.all(np.isfinite(a)) or np.any(a != np.round(a)):
        raise ValueError(f"{lo_name} must hold integers; got {a}")
    return a.astype(np.int64)


def _check_comp_range(comp, n_comp: int, lo_name: str) -> None:
    if comp.size and (comp.min() < 0 or comp.max() >= n_comp):
        raise ValueError(
            f"{lo_name} must index compartments in [0, {n_comp}); "
            f"got min {comp.min()}, max {comp.max()}"
        )


def _tolerant_asarray(value, dtype):
    """``np.asarray`` that passes tracers through as JAX arrays.

    Batch-only: called only with ``_prevalidated=True``, after
    :func:`simulate_hh_batch` validated every batch element's values on the
    host. Shapes stay static under tracing.
    """
    try:
        return np.asarray(value, dtype=dtype)
    except (jax.errors.TracerArrayConversionError, jax.errors.ConcretizationTypeError):
        return jnp.asarray(value, dtype=dtype)


class _HHScanConfig(NamedTuple):
    """Hashable static configuration for :func:`_run_hh_scan`."""

    N: int
    n_steps: int
    n_edges: int
    dt_ms: float
    noise_on: bool
    record_v: bool
    dtype: Any


class _HHScanConsts(NamedTuple):
    """Explicit traced array inputs for :func:`_run_hh_scan` (never closed over)."""

    g_na: jax.Array
    g_k: jax.Array
    g_l: jax.Array
    e_na: jax.Array
    e_k: jax.Array
    e_l: jax.Array
    cm: jax.Array
    pre_j: jax.Array
    post_j: jax.Array
    w_j: jax.Array
    rec_j: jax.Array
    erev_j: jax.Array
    taur_j: jax.Array
    taud_j: jax.Array
    slope_j: jax.Array
    vth_j: jax.Array
    tau_j: jax.Array
    sig_j: jax.Array
    I_const: jax.Array
    thr: jax.Array


@functools.partial(jax.jit, static_argnums=(0,))
def _run_hh_scan(
    cfg: _HHScanConfig,
    consts: _HHScanConsts,
    carry0,
    I_all,
):
    """Module-level jitted scan kernel for single-compartment :func:`simulate_hh`."""
    N = cfg.N
    n_edges = cfg.n_edges
    dt_ms = cfg.dt_ms
    noise_on = cfg.noise_on
    record_v = cfg.record_v
    dtype = cfg.dtype

    def body(carry, I_t):
        v, m, h, n, ou, s, prev_v, rkey, n_held_s, n_held_ou = carry
        if noise_on:
            rkey, uk = jax.random.split(rkey)
        I_t = consts.I_const if I_t is None else I_t
        g_syn = jnp.zeros((N,), dtype)
        c_syn = jnp.zeros((N,), dtype)
        if n_edges:
            v_pre = v[consts.pre_j]
            # The reference float32 barrier: a non-finite update keeps the
            # old gating; held steps are counted in the scan carry and
            # reported as held_steps (the GSDR fit maps a NaN loss to inf
            # and reverts the generation: PORT_SPEC.md section 10).
            s, ok_s = _graded_syn_step_held(
                s,
                v_pre,
                consts.taud_j[consts.rec_j],
                consts.taur_j[consts.rec_j],
                consts.slope_j[consts.rec_j],
                consts.vth_j[consts.rec_j],
                dt_ms,
            )
            n_held_s = n_held_s + jnp.sum((~ok_s).astype(jnp.int32)).astype(jnp.int32)
            gs = consts.w_j * s
            g_syn = jax.ops.segment_sum(gs, consts.post_j, num_segments=N)
            c_syn = jax.ops.segment_sum(gs * consts.erev_j[consts.rec_j], consts.post_j, num_segments=N)
        if noise_on:
            xi = jax.random.normal(uk, shape=(N,), dtype=dtype)
            # As above: hold the old noise, count the held update.
            ou, ok_ou = _ou_step_held(ou, xi, 0.0, consts.sig_j, consts.tau_j, dt_ms, dtype)
            n_held_ou = n_held_ou + jnp.sum((~ok_ou).astype(jnp.int32)).astype(jnp.int32)
        i_noise = -ou
        am, bm, ah, bh, an, bn = _hh_rate_coeffs(v)
        m = _exp_euler_gate(m, dt_ms, am, bm)
        h = _exp_euler_gate(h, dt_ms, ah, bh)
        n = _exp_euler_gate(n, dt_ms, an, bn)
        g_na = consts.g_na * m ** 3 * h
        g_k = consts.g_k * n ** 4
        g_l = consts.g_l
        g_tot = g_na + g_k + g_l + g_syn
        c_tot = (g_na * consts.e_na
                 + g_k * consts.e_k
                 + g_l * consts.e_l
                 + c_syn - i_noise + I_t)
        cm = consts.cm
        v_new = (v + c_tot / cm * dt_ms) / (1.0 + g_tot / cm * dt_ms)
        spk = (prev_v < consts.thr) & (v_new >= consts.thr)
        out = (spk, v_new) if record_v else spk
        return (v_new, m, h, n, ou, s, v_new, rkey, n_held_s, n_held_ou), out

    return jax.lax.scan(body, carry0, I_all, length=cfg.n_steps)


class _HHMultiScanConfig(NamedTuple):
    """Hashable static configuration for :func:`_run_hh_multi_scan`."""

    N: int
    C: int
    n_steps: int
    n_edges: int
    n_links: int
    dt_ms: float
    noise_on: bool
    record_v: bool
    use_hines: bool
    has_hines_levels: bool
    root_idx: int
    dtype: Any


class _HHMultiScanConsts(NamedTuple):
    """Explicit traced array inputs for :func:`_run_hh_multi_scan` (never closed over)."""

    g_na: jax.Array
    g_k: jax.Array
    g_l: jax.Array
    e_na: jax.Array
    e_k: jax.Array
    e_l: jax.Array
    cm: jax.Array
    pre_j: jax.Array
    post_j: jax.Array
    w_j: jax.Array
    rec_j: jax.Array
    prec_j: jax.Array
    postc_j: jax.Array
    erev_j: jax.Array
    taur_j: jax.Array
    taud_j: jax.Array
    slope_j: jax.Array
    vth_j: jax.Array
    tau_j: jax.Array
    sig_j: jax.Array
    rec_cj: jax.Array
    I_const_j: jax.Array
    thr: jax.Array
    la: jax.Array
    lb: jax.Array
    dt_ax0: jax.Array
    dt_ax1: jax.Array
    hines_levels: tuple[tuple[jax.Array, jax.Array, jax.Array], ...] | None
    hines_order: tuple[jax.Array, jax.Array, jax.Array] | None


@functools.partial(jax.jit, static_argnums=(0,))
def _run_hh_multi_scan(
    cfg: _HHMultiScanConfig,
    consts: _HHMultiScanConsts,
    carry0,
    I_all_j,
):
    """Module-level jitted scan kernel for multi-compartment :func:`_simulate_hh_multi`."""
    N = cfg.N
    C = cfg.C
    n_edges = cfg.n_edges
    n_links = cfg.n_links
    dt_ms = cfg.dt_ms
    noise_on = cfg.noise_on
    record_v = cfg.record_v
    use_hines = cfg.use_hines
    has_hines_levels = cfg.has_hines_levels
    root_idx = cfg.root_idx
    dtype = cfg.dtype
    eye_c = None if use_hines else jnp.eye(C, dtype=dtype)

    def body(carry, I_t):
        v, m, h, n, ou, s, prev_v, rkey, n_held_s, n_held_ou = carry
        if noise_on:
            rkey, uk = jax.random.split(rkey)
        I_t = consts.I_const_j if I_t is None else I_t
        g_syn = jnp.zeros((N, C), dtype)
        c_syn = jnp.zeros((N, C), dtype)
        if n_edges:
            v_pre = v[consts.pre_j, consts.prec_j]
            s, ok_s = _graded_syn_step_held(
                s,
                v_pre,
                consts.taud_j[consts.rec_j],
                consts.taur_j[consts.rec_j],
                consts.slope_j[consts.rec_j],
                consts.vth_j[consts.rec_j],
                dt_ms,
            )
            n_held_s = n_held_s + jnp.sum((~ok_s).astype(jnp.int32)).astype(jnp.int32)
            gs = consts.w_j * s
            flat = (consts.post_j * C + consts.postc_j).astype(jnp.int32)
            g_syn = jax.ops.segment_sum(gs, flat, num_segments=N * C).reshape(N, C)
            c_syn = jax.ops.segment_sum(gs * consts.erev_j[consts.rec_j], flat, num_segments=N * C).reshape(N, C)
        if noise_on:
            xi = jax.random.normal(uk, shape=(N, C), dtype=dtype)
            tau_c = consts.tau_j[:, None]
            sig_c = consts.sig_j[:, None]
            ou, ok_ou = _ou_step_held(ou, xi, 0.0, sig_c, tau_c, dt_ms, dtype)
            n_held_ou = n_held_ou + jnp.sum((~ok_ou).astype(jnp.int32)).astype(jnp.int32)
        i_noise = -ou
        am, bm, ah, bh, an, bn = _hh_rate_coeffs(v)
        m = _exp_euler_gate(m, dt_ms, am, bm)
        h = _exp_euler_gate(h, dt_ms, ah, bh)
        n = _exp_euler_gate(n, dt_ms, an, bn)
        g_na = consts.g_na[:, None] * m ** 3 * h
        g_k = consts.g_k[:, None] * n ** 4
        g_l = consts.g_l[:, None] * jnp.ones((N, C), dtype)
        g_tot = g_na + g_k + g_l + g_syn
        cm_c = consts.cm[:, None]
        c_tot = (g_na * consts.e_na[:, None] + g_k * consts.e_k[:, None]
                 + g_l * consts.e_l[:, None] + c_syn - i_noise + I_t)
        # Implicit backward-Euler voltage solve over the axial tree (the
        # reference ``step_voltage_implicit_with_dhs_solve`` system).
        diag = 1.0 + dt_ms * g_tot / cm_c
        if n_links:
            diag = diag.at[:, consts.la].add(consts.dt_ax0)
            diag = diag.at[:, consts.lb].add(consts.dt_ax1)
        rhs = v + dt_ms * c_tot / cm_c
        if use_hines:
            if has_hines_levels:
                assert consts.hines_levels is not None
                d_work = diag
                r_work = rhs
                for cs_d, ps_d, l_idx_d in consts.hines_levels:
                    a_cp_d = consts.dt_ax0[:, l_idx_d]
                    a_pc_d = consts.dt_ax1[:, l_idx_d]
                    fac = a_pc_d / d_work[:, cs_d]
                    d_work = d_work.at[:, ps_d].add(-fac * a_cp_d)
                    r_work = r_work.at[:, ps_d].add(fac * r_work[:, cs_d])
                v_new = jnp.zeros_like(r_work).at[:, root_idx].set(
                    r_work[:, root_idx] / d_work[:, root_idx]
                )
                for cs_d, ps_d, l_idx_d in reversed(consts.hines_levels):
                    a_cp_d = consts.dt_ax0[:, l_idx_d]
                    v_new = v_new.at[:, cs_d].set(
                        (r_work[:, cs_d] + a_cp_d * v_new[:, ps_d]) / d_work[:, cs_d]
                    )
            else:
                assert consts.hines_order is not None
                cs_ord, ps_ord, l_ord = consts.hines_order
                a_cp_ord = consts.dt_ax0[:, l_ord].T  # [C-1, N]
                a_pc_ord = consts.dt_ax1[:, l_ord].T  # [C-1, N]

                def _fwd_hines(carry, link):
                    d_w, r_w = carry
                    c_i, p_i, acp, apc = link
                    fac = apc / d_w[:, c_i]
                    d_w = d_w.at[:, p_i].add(-fac * acp)
                    r_w = r_w.at[:, p_i].add(fac * r_w[:, c_i])
                    return (d_w, r_w), None

                (d_work, r_work), _ = jax.lax.scan(
                    _fwd_hines, (diag, rhs), (cs_ord, ps_ord, a_cp_ord, a_pc_ord)
                )
                v_new = jnp.zeros_like(r_work).at[:, root_idx].set(
                    r_work[:, root_idx] / d_work[:, root_idx]
                )

                def _bwd_hines(v_w, link):
                    c_i, p_i, acp = link
                    v_w = v_w.at[:, c_i].set(
                        (r_work[:, c_i] + acp * v_w[:, p_i]) / d_work[:, c_i]
                    )
                    return v_w, None

                v_new, _ = jax.lax.scan(
                    _bwd_hines, v_new, (cs_ord, ps_ord, a_cp_ord), reverse=True
                )
        else:
            assert eye_c is not None
            mat = eye_c[None, :, :] * diag[:, :, None]
            if n_links:
                mat = mat.at[:, consts.la, consts.lb].add(-consts.dt_ax0)
                mat = mat.at[:, consts.lb, consts.la].add(-consts.dt_ax1)
            v_new = jnp.linalg.solve(mat, rhs[..., None]).squeeze(-1)
        rec_v = v_new[jnp.arange(N), consts.rec_cj]
        rec_prev = prev_v[jnp.arange(N), consts.rec_cj]
        spk = (rec_prev < consts.thr) & (rec_v >= consts.thr)
        out = (spk, v_new) if record_v else spk
        return (v_new, m, h, n, ou, s, v_new, rkey, n_held_s, n_held_ou), out

    return jax.lax.scan(body, carry0, I_all_j, length=cfg.n_steps)


def simulate_hh(
    params: HHParams,
    *,
    n_steps: int,
    dt_ms: float,
    edge_pre=None,
    edge_post=None,
    edge_weight=None,
    edge_receptor=None,
    receptor_e_rev=(),
    receptor_tau_r=(),
    receptor_tau_d=(),
    receptor_slope=(),
    receptor_vth=(),
    receptor_s0: float = HH_GRADED_S0_DEFAULT,
    ou_tau=None,
    ou_sigma=None,
    ou_key=None,
    noise_gain: float = 1.0,
    I_ext=None,
    I_ext_nA=None,
    V0_mV=None,
    gate_init=None,
    record_v: bool = True,
    morphology=None,
    edge_pre_comp=None,
    edge_post_comp=None,
    edge_weight_uS=None,
    stim_comp=None,
    record_comp=None,
    _prevalidated: bool = False,
) -> dict[str, Any]:
    """Simulate HH cells with OU noise and graded tanh synapses on an edge list.

    Cells: classic Hodgkin-Huxley (:func:`hh_step`). Synapses: the reference
    graded form (PORT_SPEC.md section 4): each edge ``e`` runs from
    ``edge_pre[e]`` to ``edge_post[e]`` through receptor ``edge_receptor[e]``
    with conductance ``edge_weight[e]`` (mS/cm2, >= 0); the gating variable of
    edge ``e`` evolves as ``ds/dt = -s/tauD + act(Vpre)*(1-s)/tauR`` with
    ``act`` the tanh activation, and contributes
    ``g * s * (Vpost - E_rev)`` (outward-positive) to its post cell. The
    presynaptic voltage is read at the current step: the reference has no
    delay ring, so this kernel takes no ``edge_delay_steps`` argument.

    Noise: per-cell OU channel (:func:`ou_step`) with time constants
    ``ou_tau`` ([N], ms), amplitudes ``ou_sigma`` ([N]) and key ``ou_key``;
    the noise current is ``-ou``. Noise is live only when a key is given and
    the effective sigma (``ou_sigma`` times ``noise_gain``) is nonzero; only
    a live run requires ``ou_tau``. ``noise_gain`` is a nonnegative scalar
    multiplier on ``ou_sigma`` (lane-4e residual X: the noise level; the
    default 1.0 reproduces the unscaled channel bit-exactly).

    ``I_ext`` is None, shape ``[N]`` (every step), or ``[n_steps, N]``:
    depolarizing-positive injected current. ``V0_mV`` is None (rest at -70 mV)
    or shape ``[N]``. ``gate_init`` is None (single-compartment gates start at
    their rate fixed point) or an explicit gating value for every m/h/n gate.

    Multi-compartment form: pass ``morphology`` (an :class:`HHMorphology`;
    every cell shares it) with per-edge ``edge_pre_comp``/``edge_post_comp``
    (presynaptic-V and synapse compartments, default 0), per-cell
    ``stim_comp``/``record_comp`` (stimulus and spike-readout compartments,
    default 0), and point-process inputs ``edge_weight_uS`` (uS, converted
    by the post compartment area) and ``I_ext_nA`` (nA, converted by the
    stimulus compartment area) instead of the density forms ``edge_weight``
    (mS/cm2) and ``I_ext`` (uA/cm2). Mixing the two forms of either input
    is refused, as is any out-of-range compartment. ``V_mV`` is then
    ``[n_steps, N, C]`` and the final states are ``[N, C]``; spikes are
    upward crossings of each cell's ``record_comp``. Gates init at the
    reference default state 0.2 (``channels/hh.py``; the reference never
    calls ``init_state``), unless ``gate_init`` gives an explicit value.
    Without ``morphology`` (and no other new argument) the call runs the
    single-compartment path bit-identically to before.

    Per step, in order: synapse gates update from the current voltages
    (a non-finite update keeps the old gating: the reference float32
    barrier); synaptic conductance and offset terms accumulate per post
    cell; the OU channel updates (same hold barrier); gates advance by
    exact exponential Euler and voltage by backward Euler at frozen gates
    (the :func:`hh_step` split); upward crossings of -20 mV are spikes.
    Held (non-finite) updates are counted in the scan carry and reported as
    ``held_steps`` (``{"s": n, "ou": n}``): ``s`` is one per edge per held
    step, ``ou`` one per OU element per held step, so each count is a count
    of held element updates summed over the run, not of steps. The GSDR fit
    maps a NaN loss to inf and reverts the generation (PORT_SPEC.md section 10).

    Returns a dict: ``spikes`` (bool ``[n_steps, N]``), ``V_mV``
    (``[n_steps, N]``, after each step's update, only if ``record_v``), the
    final ``v``, ``m``, ``h``, ``n``, ``ou`` and ``s``, and ``held_steps``.
    Implemented with ``jax.lax.scan``; no dense ``N x N`` matrix. dtype
    follows ``params``.

    Gradients: ``edge_weight`` is read as a JAX array and carries a gradient
    through the full scan (``tests/test_hh_full_kernel_grad.py``). The
    receptor arrays, ``receptor_s0``, and ``noise_gain`` are read as host
    numbers for validation, so none of them carries a gradient (in
    :func:`simulate_hh_batch`, ``noise_gain`` is likewise validated on the
    host via ``float()`` per element).

    Raises ``ValueError`` naming the argument for every refused input
    (``dt_ms`` must be finite and > 0; ``ou_tau`` is required when noise is
    live and must be finite and > 0; ``ou_sigma`` must be finite).
    """
    if not (
        isinstance(n_steps, (int, np.integer))
        and not isinstance(n_steps, (bool, np.bool_))
        and n_steps >= 1
    ):
        raise ValueError(f"n_steps must be a positive integer, got {n_steps!r}")
    _require_finite_dt(dt_ms, "dt_ms")

    if (
        morphology is not None
        or edge_pre_comp is not None
        or edge_post_comp is not None
        or edge_weight_uS is not None
        or stim_comp is not None
        or record_comp is not None
        or I_ext_nA is not None
    ):
        return _simulate_hh_multi(
            params, n_steps=n_steps, dt_ms=dt_ms,
            edge_pre=edge_pre, edge_post=edge_post, edge_weight=edge_weight,
            edge_receptor=edge_receptor, receptor_e_rev=receptor_e_rev,
            receptor_tau_r=receptor_tau_r, receptor_tau_d=receptor_tau_d,
            receptor_slope=receptor_slope, receptor_vth=receptor_vth,
            receptor_s0=receptor_s0, ou_tau=ou_tau, ou_sigma=ou_sigma,
            ou_key=ou_key, noise_gain=noise_gain, I_ext=I_ext,
            I_ext_nA=I_ext_nA, V0_mV=V0_mV, gate_init=gate_init,
            record_v=record_v, morphology=morphology,
            edge_pre_comp=edge_pre_comp, edge_post_comp=edge_post_comp,
            edge_weight_uS=edge_weight_uS, stim_comp=stim_comp,
            record_comp=record_comp, _prevalidated=_prevalidated,
        )

    cfg, consts, carry0, I_all, _, _ = _prepare_hh_single_scan(
        params, n_steps=n_steps, dt_ms=dt_ms,
        edge_pre=edge_pre, edge_post=edge_post, edge_weight=edge_weight,
        edge_receptor=edge_receptor, receptor_e_rev=receptor_e_rev,
        receptor_tau_r=receptor_tau_r, receptor_tau_d=receptor_tau_d,
        receptor_slope=receptor_slope, receptor_vth=receptor_vth,
        receptor_s0=receptor_s0, ou_tau=ou_tau, ou_sigma=ou_sigma,
        ou_key=ou_key, noise_gain=noise_gain, I_ext=I_ext,
        V0_mV=V0_mV, gate_init=gate_init, record_v=record_v,
        _prevalidated=_prevalidated,
    )
    (v, m, h, n, ou, s, _, _, n_held_s, n_held_ou), ys = _run_hh_scan(cfg, consts, carry0, I_all)
    result = {
        "spikes": ys[0] if record_v else ys,
        "v": v,
        "m": m,
        "h": h,
        "n": n,
        "ou": ou,
        "s": s,
        "held_steps": {"s": n_held_s, "ou": n_held_ou},
    }
    if record_v:
        result["V_mV"] = ys[1]
    return result


def _prepare_hh_single_scan(
    params: HHParams,
    *,
    n_steps: int,
    dt_ms: float,
    edge_pre=None,
    edge_post=None,
    edge_weight=None,
    edge_receptor=None,
    receptor_e_rev=(),
    receptor_tau_r=(),
    receptor_tau_d=(),
    receptor_slope=(),
    receptor_vth=(),
    receptor_s0: float = HH_GRADED_S0_DEFAULT,
    ou_tau=None,
    ou_sigma=None,
    ou_key=None,
    noise_gain: float = 1.0,
    I_ext=None,
    V0_mV=None,
    gate_init=None,
    record_v: bool = True,
    _prevalidated: bool = False,
):
    """Validate single-compartment HH inputs and return scan arguments."""
    N = int(jnp.shape(params.gNa_mS_cm2)[0])
    dtype = jnp.asarray(params.gNa_mS_cm2).dtype
    e_rev, tau_r, tau_d, slope, vth, s0 = _check_receptors(
        receptor_e_rev, receptor_tau_r, receptor_tau_d,
        receptor_slope, receptor_vth, receptor_s0,
    )
    R = int(e_rev.size)

    edges = _check_edges(
        N, R,
        {"edge_pre": edge_pre, "edge_post": edge_post,
         "edge_weight": edge_weight, "edge_receptor": edge_receptor},
    )
    if edges is None:
        edges = {
            "pre": np.zeros((0,), np.int64),
            "post": np.zeros((0,), np.int64),
            "weight": np.zeros((0,), np.float64),
            "receptor": np.zeros((0,), np.int64),
        }
    n_edges = int(edges["pre"].shape[0])

    pre_j = jnp.asarray(edges["pre"], jnp.int32)
    post_j = jnp.asarray(edges["post"], jnp.int32)
    w_j = jnp.asarray(edges["weight"], dtype)
    if (
        not _prevalidated
        and not _holds_tracer(edges["weight"])
        and not _host_all(edges["weight"], dtype, w_j, jnp.isfinite)
    ):
        raise ValueError(f"edge_weight must be finite; got {edges['weight']}")
    rec_j = jnp.asarray(edges["receptor"], jnp.int32)
    erev_j = jnp.asarray(e_rev, dtype)
    taur_j = jnp.asarray(tau_r, dtype)
    taud_j = jnp.asarray(tau_d, dtype)
    slope_j = jnp.asarray(slope, dtype)
    vth_j = jnp.asarray(vth, dtype)

    if ou_sigma is None:
        sig_j = jnp.zeros((N,), dtype)
    else:
        sig_j = jnp.asarray(ou_sigma, dtype)
        if sig_j.shape != (N,):
            raise ValueError(f"ou_sigma must be None or shape ({N},); got {sig_j.shape}")
        # Shared input: with _prevalidated its finiteness was checked on the
        # host (element 0 runs the full serial validation), and the
        # jnp.asarray above is a tracer under the batch jit.
        if not _prevalidated and not _host_all(ou_sigma, dtype, sig_j, jnp.isfinite):
            raise ValueError(f"ou_sigma must be finite; got {ou_sigma!r}")
    sig_base = sig_j
    if _prevalidated:
        # Batch path: this element's gain was validated on the host and the
        # slice may be a tracer, so take it as-is without value judgments.
        # ``eff_nonzero`` stays None (falsy below): the per-element liveness
        # raises already ran in :func:`simulate_hh_batch`.
        gain_arr = jnp.asarray(noise_gain, dtype=dtype)
        sig_j = sig_j * gain_arr
        eff_nonzero = None
    else:
        if _is_nonreal_scalar(noise_gain):
            raise ValueError(f"noise_gain must be a number; got {noise_gain!r}")
        try:
            gain = float(noise_gain)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"noise_gain must be a number; got {noise_gain!r}")
        if not math.isfinite(gain) or gain < 0.0:
            raise ValueError(f"noise_gain must be finite and >= 0; got {noise_gain!r}")
        sig_j = sig_j * jnp.asarray(gain, dtype)
        # Noise is live only when a key is given and the effective sigma
        # (ou_sigma times noise_gain) is nonzero; only a live run needs ou_tau.
        if not _holds_tracer(ou_sigma):
            # ``sig_j`` is traced inside ``jax.jit`` even for a fixed ``ou_sigma``: judge liveness on the host.
            with jax.ensure_compile_time_eval():
                fixed_sigma = jnp.zeros((N,), dtype) if ou_sigma is None else jnp.asarray(ou_sigma, dtype)
                eff_nonzero = bool(jnp.any(fixed_sigma * jnp.asarray(gain, dtype) != 0.0))
        else:
            eff_nonzero = gain != 0.0
    if ou_tau is None:
        if ou_key is not None and eff_nonzero:
            raise ValueError(
                "ou_tau is required when OU noise is live (ou_key given and "
                "ou_sigma * noise_gain nonzero); got None "
                "(PORT_SPEC.md section 3 gives a per-cell U(10, 50) range, not a default)"
            )
        tau_j = jnp.full((N,), HH_OU_TAU_FALLBACK_MS, dtype=dtype)
    else:
        tau_j = jnp.asarray(ou_tau, dtype)
        if tau_j.shape != (N,):
            raise ValueError(f"ou_tau must be None or shape ({N},); got {tau_j.shape}")
        # Shared input, same batch rationale as ou_sigma above.
        if not _prevalidated and not (
            _host_all(ou_tau, dtype, tau_j, jnp.isfinite) and _host_all(ou_tau, dtype, tau_j, lambda t: t > 0.0)
        ):
            raise ValueError(f"ou_tau must be finite and > 0; got {ou_tau!r}")
    if eff_nonzero and ou_key is None:
        raise ValueError("ou_key is required when ou_sigma * noise_gain is nonzero")
    noise_on = ou_key is not None
    if ou_key is not None:
        try:
            jax.random.split(ou_key)
        except (TypeError, ValueError):
            # Probed on this tree's JAX: split raises TypeError for every
            # malformed key tried (str, None, int, float, list, wrong dtype
            # or shape); ValueError is caught for other JAX versions.
            raise ValueError(f"ou_key must be a JAX PRNG key; got {ou_key!r}")

    I_const = jnp.zeros((N,), dtype)
    I_all = None
    if I_ext is not None:
        I_arr = jnp.asarray(I_ext, dtype)
        if I_arr.shape == (N,):
            I_const = I_arr
        elif I_arr.shape == (n_steps, N):
            I_all = I_arr
        else:
            raise ValueError(
                f"I_ext must be None, shape ({N},) or ({n_steps}, {N}); got {I_arr.shape}"
            )
        if not _prevalidated and not _holds_tracer(I_ext):
            if (
                not bool(np.all(np.isfinite(np.asarray(I_ext, dtype=np.float64))))
                or not _host_all(I_ext, dtype, I_arr, jnp.isfinite)
            ):
                raise ValueError(f"I_ext must be finite; got {I_ext!r}")

    if V0_mV is None:
        V0 = jnp.full((N,), HH_V_REST_MV, dtype)
    else:
        V0 = jnp.asarray(V0_mV, dtype)
        if V0.shape != (N,):
            raise ValueError(f"V0_mV must be None or shape ({N},); got {V0.shape}")
        if not _prevalidated and not _holds_tracer(V0_mV):
            if (
                not bool(np.all(np.isfinite(np.asarray(V0_mV, dtype=np.float64))))
                or not _host_all(V0_mV, dtype, V0, jnp.isfinite)
            ):
                raise ValueError(f"V0_mV must be finite; got {V0_mV!r}")

    thr = jnp.asarray(HH_SPIKE_THR_MV, dtype)
    dt_f = float(dt_ms)

    if ou_key is None:
        rkey0 = jnp.zeros((), jnp.int32)
    else:
        rkey0 = ou_key
    g_init = _check_gate_init(gate_init)
    if g_init is None:
        m0, h0, n0 = hh_gate_inf(V0)
        m0_j, h0_j, n0_j = (
            jnp.asarray(m0, dtype), jnp.asarray(h0, dtype), jnp.asarray(n0, dtype))
    else:
        m0_j = h0_j = n0_j = jnp.full((N,), g_init, dtype)
    carry0 = (
        V0,
        m0_j,
        h0_j,
        n0_j,
        jnp.zeros((N,), dtype),
        jnp.full((n_edges,), s0, dtype),
        V0,
        rkey0,
        jnp.zeros((), dtype=jnp.int32),
        jnp.zeros((), dtype=jnp.int32),
    )
    cfg = _HHScanConfig(
        N=N,
        n_steps=int(n_steps),
        n_edges=n_edges,
        dt_ms=dt_f,
        noise_on=noise_on,
        record_v=bool(record_v),
        dtype=dtype,
    )
    consts = _HHScanConsts(
        g_na=jnp.asarray(params.gNa_mS_cm2, dtype),
        g_k=jnp.asarray(params.gK_mS_cm2, dtype),
        g_l=jnp.asarray(params.gL_mS_cm2, dtype),
        e_na=jnp.asarray(params.ENa_mV, dtype),
        e_k=jnp.asarray(params.EK_mV, dtype),
        e_l=jnp.asarray(params.EL_mV, dtype),
        cm=jnp.asarray(params.Cm_uF_cm2, dtype),
        pre_j=pre_j,
        post_j=post_j,
        w_j=w_j,
        rec_j=rec_j,
        erev_j=erev_j,
        taur_j=taur_j,
        taud_j=taud_j,
        slope_j=slope_j,
        vth_j=vth_j,
        tau_j=tau_j,
        sig_j=sig_j,
        I_const=I_const,
        thr=thr,
    )
    return cfg, consts, carry0, I_all, sig_base, g_init is None


def _simulate_hh_multi(
    params: HHParams,
    *,
    n_steps: int,
    dt_ms: float,
    edge_pre=None,
    edge_post=None,
    edge_weight=None,
    edge_receptor=None,
    receptor_e_rev=(),
    receptor_tau_r=(),
    receptor_tau_d=(),
    receptor_slope=(),
    receptor_vth=(),
    receptor_s0: float = HH_GRADED_S0_DEFAULT,
    ou_tau=None,
    ou_sigma=None,
    ou_key=None,
    noise_gain: float = 1.0,
    I_ext=None,
    I_ext_nA=None,
    V0_mV=None,
    gate_init=None,
    record_v: bool = True,
    morphology=None,
    edge_pre_comp=None,
    edge_post_comp=None,
    edge_weight_uS=None,
    stim_comp=None,
    record_comp=None,
    _prevalidated: bool = False,
) -> dict[str, Any]:
    """Multi-compartment ``simulate_hh`` (see its docstring for the contract).

    Same split as the single-compartment path, with per-compartment HH
    gates and the reference implicit voltage solve over the axial tree.
    """
    cfg, consts, carry0, I_all_j, _, _ = _prepare_hh_multi_scan(
        params, n_steps=n_steps, dt_ms=dt_ms,
        edge_pre=edge_pre, edge_post=edge_post, edge_weight=edge_weight,
        edge_receptor=edge_receptor, receptor_e_rev=receptor_e_rev,
        receptor_tau_r=receptor_tau_r, receptor_tau_d=receptor_tau_d,
        receptor_slope=receptor_slope, receptor_vth=receptor_vth,
        receptor_s0=receptor_s0, ou_tau=ou_tau, ou_sigma=ou_sigma,
        ou_key=ou_key, noise_gain=noise_gain, I_ext=I_ext,
        I_ext_nA=I_ext_nA, V0_mV=V0_mV, gate_init=gate_init,
        record_v=record_v, morphology=morphology,
        edge_pre_comp=edge_pre_comp, edge_post_comp=edge_post_comp,
        edge_weight_uS=edge_weight_uS, stim_comp=stim_comp,
        record_comp=record_comp, _prevalidated=_prevalidated,
    )
    (v, m, h, n, ou, s, _, _, n_held_s, n_held_ou), ys = _run_hh_multi_scan(cfg, consts, carry0, I_all_j)
    result = {
        "spikes": ys[0] if record_v else ys,
        "v": v,
        "m": m,
        "h": h,
        "n": n,
        "ou": ou,
        "s": s,
        "held_steps": {"s": n_held_s, "ou": n_held_ou},
    }
    if record_v:
        result["V_mV"] = ys[1]
    return result


def _prepare_hh_multi_scan(
    params: HHParams,
    *,
    n_steps: int,
    dt_ms: float,
    edge_pre=None,
    edge_post=None,
    edge_weight=None,
    edge_receptor=None,
    receptor_e_rev=(),
    receptor_tau_r=(),
    receptor_tau_d=(),
    receptor_slope=(),
    receptor_vth=(),
    receptor_s0: float = HH_GRADED_S0_DEFAULT,
    ou_tau=None,
    ou_sigma=None,
    ou_key=None,
    noise_gain: float = 1.0,
    I_ext=None,
    I_ext_nA=None,
    V0_mV=None,
    gate_init=None,
    record_v: bool = True,
    morphology=None,
    edge_pre_comp=None,
    edge_post_comp=None,
    edge_weight_uS=None,
    stim_comp=None,
    record_comp=None,
    _prevalidated: bool = False,
):
    """Validate multi-compartment HH inputs and return scan arguments."""
    if morphology is None:
        raise ValueError(
            "morphology is required when any compartment selection or "
            "point-process input is given"
        )
    mx = _check_morphology(morphology)
    C = mx["n_comp"]
    N = int(jnp.shape(params.gNa_mS_cm2)[0])
    dtype = jnp.asarray(params.gNa_mS_cm2).dtype

    e_rev, tau_r, tau_d, slope, vth, s0 = _check_receptors(
        receptor_e_rev, receptor_tau_r, receptor_tau_d,
        receptor_slope, receptor_vth, receptor_s0,
    )
    R = int(e_rev.size)

    if edge_weight_uS is not None and edge_weight is not None:
        raise ValueError(
            "edge_weight_uS and edge_weight are alternative input forms; got both"
        )
    use_uS = edge_weight_uS is not None
    if use_uS:
        w_us_traced = _holds_tracer(edge_weight_uS)
        w_us_shape = (
            jnp.asarray(edge_weight_uS).shape
            if w_us_traced
            else np.asarray(edge_weight_uS, dtype=np.float64).shape
        )
        if len(w_us_shape) != 1:
            raise ValueError(
                f"edge_weight_uS must be one-dimensional, got shape {w_us_shape}"
            )
        if int(w_us_shape[0]) == 0:
            # An empty uS list behaves like an empty density list: no edges,
            # even when the cell/post/receptor lists are absent.
            return _prepare_hh_multi_scan(
                params, n_steps=n_steps, dt_ms=dt_ms,
                edge_pre=None, edge_post=None, edge_weight=None,
                edge_receptor=None, receptor_e_rev=receptor_e_rev,
                receptor_tau_r=receptor_tau_r, receptor_tau_d=receptor_tau_d,
                receptor_slope=receptor_slope, receptor_vth=receptor_vth,
                receptor_s0=receptor_s0, ou_tau=ou_tau, ou_sigma=ou_sigma,
                ou_key=ou_key, noise_gain=noise_gain, I_ext=I_ext,
                I_ext_nA=I_ext_nA, V0_mV=V0_mV, gate_init=gate_init,
                record_v=record_v, morphology=morphology,
                edge_pre_comp=None, edge_post_comp=None,
                edge_weight_uS=None, stim_comp=stim_comp,
                record_comp=record_comp, _prevalidated=_prevalidated,
            )
        for k in ("edge_pre", "edge_post", "edge_receptor"):
            given = {"edge_pre": edge_pre, "edge_post": edge_post,
                     "edge_receptor": edge_receptor}[k]
            if given is None:
                raise ValueError(
                    f"edge arrays must be all given or all None; missing {[k]}"
                )
        if w_us_traced:
            w_us = jnp.asarray(edge_weight_uS, dtype)
            post_c = _comp_index_array(edge_post_comp, int(w_us.shape[0]), "edge_post_comp")
            _check_comp_range(post_c, C, "edge_post_comp")
            pre_c = _comp_index_array(edge_pre_comp, int(w_us.shape[0]), "edge_pre_comp")
            _check_comp_range(pre_c, C, "edge_pre_comp")
            dens = point_process_to_distributed(w_us, jnp.asarray(mx["area"][post_c], dtype))
        else:
            w_us = np.asarray(edge_weight_uS, dtype=np.float64)
            post_c = _comp_index_array(edge_post_comp, int(w_us.shape[0]), "edge_post_comp")
            _check_comp_range(post_c, C, "edge_post_comp")
            pre_c = _comp_index_array(edge_pre_comp, int(w_us.shape[0]), "edge_pre_comp")
            _check_comp_range(pre_c, C, "edge_pre_comp")
            if (
                not np.all(np.isfinite(w_us))
                or (not _prevalidated and not _host_all(w_us, dtype, w_us, jnp.isfinite))
            ):
                raise ValueError(f"edge_weight_uS must be finite; got {w_us}")
            if np.any(w_us < 0.0):
                raise ValueError(
                    f"edge_weight_uS must be >= 0 (the reversal sets the sign); got min {w_us.min()}"
                )
            dens = point_process_to_distributed(w_us, mx["area"][post_c])
        edges = _check_edges(
            N, R,
            {"edge_pre": edge_pre, "edge_post": edge_post,
             "edge_weight": dens, "edge_receptor": edge_receptor},
        )
    else:
        edges = _check_edges(
            N, R,
            {"edge_pre": edge_pre, "edge_post": edge_post,
             "edge_weight": edge_weight, "edge_receptor": edge_receptor},
        )
        n_e = 0 if edges is None else int(edges["pre"].shape[0])
        pre_c = _comp_index_array(edge_pre_comp, n_e, "edge_pre_comp")
        _check_comp_range(pre_c, C, "edge_pre_comp")
        post_c = _comp_index_array(edge_post_comp, n_e, "edge_post_comp")
        _check_comp_range(post_c, C, "edge_post_comp")
    if edges is None:
        edges = {
            "pre": np.zeros((0,), np.int64),
            "post": np.zeros((0,), np.int64),
            "weight": np.zeros((0,), np.float64),
            "receptor": np.zeros((0,), np.int64),
        }
        pre_c = np.zeros((0,), np.int64)
        post_c = np.zeros((0,), np.int64)
    n_edges = int(edges["pre"].shape[0])

    pre_j = jnp.asarray(edges["pre"], jnp.int32)
    post_j = jnp.asarray(edges["post"], jnp.int32)
    w_j = jnp.asarray(edges["weight"], dtype)
    if (
        not _prevalidated
        and not _holds_tracer(edges["weight"])
        and not _host_all(edges["weight"], dtype, w_j, jnp.isfinite)
    ):
        raise ValueError(
            f"{'edge_weight_uS' if use_uS else 'edge_weight'} must be finite; got {edges['weight']}"
        )
    rec_j = jnp.asarray(edges["receptor"], jnp.int32)
    erev_j = jnp.asarray(e_rev, dtype)
    taur_j = jnp.asarray(tau_r, dtype)
    taud_j = jnp.asarray(tau_d, dtype)
    slope_j = jnp.asarray(slope, dtype)
    vth_j = jnp.asarray(vth, dtype)
    prec_j = jnp.asarray(pre_c, jnp.int32)
    postc_j = jnp.asarray(post_c, jnp.int32)

    stim_c = _comp_index_array(stim_comp, N, "stim_comp")
    _check_comp_range(stim_c, C, "stim_comp")
    rec_c = _comp_index_array(record_comp, N, "record_comp")
    _check_comp_range(rec_c, C, "record_comp")
    rec_cj = jnp.asarray(rec_c, jnp.int32)

    sig_host = None
    sig_traced = _holds_tracer(ou_sigma)
    if ou_sigma is None:
        sig_j = jnp.zeros((N,), dtype)
        eff_nonzero = False
    elif _prevalidated or sig_traced:
        sig_j = jnp.asarray(ou_sigma, dtype)
        if sig_j.shape != (N,):
            raise ValueError(f"ou_sigma must be None or shape ({N},); got {sig_j.shape}")
        if not _prevalidated and not _host_all(ou_sigma, dtype, sig_j, jnp.isfinite):
            raise ValueError(f"ou_sigma must be finite; got {ou_sigma!r}")
    else:
        sig_host = np.asarray(ou_sigma, dtype=np.float64)
        if sig_host.shape != (N,):
            raise ValueError(f"ou_sigma must be None or shape ({N},); got {sig_host.shape}")
        if (
            not bool(np.all(np.isfinite(sig_host)))
            or not _host_all(ou_sigma, dtype, sig_host, jnp.isfinite)
        ):
            raise ValueError(f"ou_sigma must be finite; got {ou_sigma!r}")
        sig_j = jnp.asarray(ou_sigma, dtype)
    sig_base = sig_j
    if _prevalidated:
        # Batch path: this element's gain was validated on the host and the
        # slice may be a tracer, so take it as-is without value judgments.
        # ``eff_nonzero`` stays None (falsy below): the per-element liveness
        # raises already ran in :func:`simulate_hh_batch`.
        gain_arr = jnp.asarray(noise_gain, dtype=dtype)
        sig_j = sig_j * gain_arr
        eff_nonzero = None
    else:
        if _is_nonreal_scalar(noise_gain):
            raise ValueError(f"noise_gain must be a number; got {noise_gain!r}")
        try:
            gain = float(noise_gain)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"noise_gain must be a number; got {noise_gain!r}")
        if not math.isfinite(gain) or gain < 0.0:
            raise ValueError(f"noise_gain must be finite and >= 0; got {noise_gain!r}")
        sig_j = sig_j * jnp.asarray(gain, dtype)
        # Host-side nonzero check on the params-dtype values the scan consumes:
        # identical to the old ``bool(jnp.any(...))`` eagerly, and keeps Python
        # control flow off traced values (jittable).
        if ou_sigma is None:
            eff_nonzero = False
        elif sig_traced:
            eff_nonzero = gain != 0.0
        else:
            with jax.ensure_compile_time_eval():
                eff_nonzero = bool(
                    jnp.any(jnp.asarray(ou_sigma, dtype) * jnp.asarray(gain, dtype) != 0.0)
                )
    if ou_tau is None:
        if ou_key is not None and eff_nonzero:
            raise ValueError(
                "ou_tau is required when OU noise is live (ou_key given and "
                "ou_sigma * noise_gain nonzero); got None"
            )
        tau_j = jnp.full((N,), HH_OU_TAU_FALLBACK_MS, dtype=dtype)
    elif _prevalidated or _holds_tracer(ou_tau):
        tau_j = jnp.asarray(ou_tau, dtype)
        if tau_j.shape != (N,):
            raise ValueError(f"ou_tau must be None or shape ({N},); got {tau_j.shape}")
        if not _prevalidated and not (
            _host_all(ou_tau, dtype, tau_j, jnp.isfinite)
            and _host_all(ou_tau, dtype, tau_j, lambda t: t > 0.0)
        ):
            raise ValueError(f"ou_tau must be finite and > 0; got {ou_tau!r}")
    else:
        tau_host = np.asarray(ou_tau, dtype=np.float64)
        if tau_host.shape != (N,):
            raise ValueError(f"ou_tau must be None or shape ({N},); got {tau_host.shape}")
        if (
            not bool(np.all(np.isfinite(tau_host)))
            or bool(np.any(tau_host <= 0.0))
            or not _host_all(ou_tau, dtype, tau_host, jnp.isfinite)
            or not _host_all(ou_tau, dtype, tau_host, lambda t: t > 0.0)
        ):
            raise ValueError(f"ou_tau must be finite and > 0; got {ou_tau!r}")
        tau_j = jnp.asarray(ou_tau, dtype)
    if eff_nonzero and ou_key is None:
        raise ValueError("ou_key is required when ou_sigma * noise_gain is nonzero")
    noise_on = ou_key is not None
    if ou_key is not None:
        try:
            jax.random.split(ou_key)
        except (TypeError, ValueError):
            raise ValueError(f"ou_key must be a JAX PRNG key; got {ou_key!r}")

    if I_ext is not None and I_ext_nA is not None:
        raise ValueError("I_ext and I_ext_nA are alternative input forms; got both")
    I_all = None
    I_const = None
    # Under the batch vmap, I_ext slices are tracers that np.asarray cannot
    # read; with _prevalidated their values were checked per element on the
    # host, so read them through JAX instead. The serial path keeps np.asarray.
    i_traced = _holds_tracer(I_ext, I_ext_nA)
    host_array = _tolerant_asarray if (_prevalidated or i_traced) else np.asarray
    arr_dtype = dtype if i_traced else np.float64
    if I_ext_nA is not None:
        nA = host_array(I_ext_nA, dtype=arr_dtype)
        if nA.shape == (N,):
            I_all = None
            I_const = point_process_to_distributed(nA, mx["area"][stim_c])
        elif nA.shape == (n_steps, N):
            I_all = point_process_to_distributed(
                nA, np.broadcast_to(mx["area"][stim_c], (n_steps, N))
            )
        else:
            raise ValueError(
                f"I_ext_nA must be None, shape ({N},) or ({n_steps}, {N}); got {nA.shape}"
            )
        if not _prevalidated and not i_traced:
            if not bool(np.all(np.isfinite(nA))) or not _host_all(nA, dtype, nA, jnp.isfinite):
                raise ValueError(f"I_ext_nA must be finite; got {I_ext_nA!r}")
            conv = I_const if I_const is not None else I_all
            if conv is not None and not _host_all(conv, dtype, conv, jnp.isfinite):
                raise ValueError(f"I_ext_nA must be finite; got {I_ext_nA!r}")
    elif I_ext is not None:
        I_arr = host_array(I_ext, dtype=arr_dtype)
        if I_arr.shape == (N,):
            I_const = I_arr
        elif I_arr.shape == (n_steps, N):
            I_all = I_arr
        else:
            raise ValueError(
                f"I_ext must be None, shape ({N},) or ({n_steps}, {N}); got {I_arr.shape}"
            )
        if not _prevalidated and not i_traced:
            if not bool(np.all(np.isfinite(I_arr))) or not _host_all(I_arr, dtype, I_arr, jnp.isfinite):
                raise ValueError(f"I_ext must be finite; got {I_ext!r}")
    onehot = np.zeros((N, C), dtype=np.float64)
    onehot[np.arange(N), stim_c] = 1.0
    onehot_j = jnp.asarray(onehot, dtype)
    if I_const is None:
        I_const_j = jnp.zeros((N, C), dtype)
    else:
        I_const_j = jnp.asarray(host_array(I_const, dtype=arr_dtype)[:, None] * onehot_j, dtype)
    if I_all is not None:
        I_all_j = jnp.asarray(host_array(I_all, dtype=arr_dtype)[:, :, None] * onehot_j[None], dtype)
    else:
        I_all_j = None

    if V0_mV is None:
        V0 = jnp.full((N, C), HH_V_REST_MV, dtype)
    else:
        V0 = jnp.asarray(V0_mV, dtype)
        if V0.shape == (N,):
            V0 = jnp.broadcast_to(V0[:, None], (N, C))
        if V0.shape != (N, C):
            raise ValueError(f"V0_mV must be None, shape ({N},) or ({N}, {C}); got {V0.shape}")
        if not _prevalidated and not _holds_tracer(V0_mV):
            if (
                not bool(np.all(np.isfinite(np.asarray(V0_mV, dtype=np.float64))))
                or not _host_all(V0_mV, dtype, V0, jnp.isfinite)
            ):
                raise ValueError(f"V0_mV must be finite; got {V0_mV!r}")

    thr = jnp.asarray(HH_SPIKE_THR_MV, dtype)
    cm_j = jnp.asarray(params.Cm_uF_cm2, dtype)
    gna_j = jnp.asarray(params.gNa_mS_cm2, dtype)
    gk_j = jnp.asarray(params.gK_mS_cm2, dtype)
    gl_j = jnp.asarray(params.gL_mS_cm2, dtype)
    ena_j = jnp.asarray(params.ENa_mV, dtype)
    ek_j = jnp.asarray(params.EK_mV, dtype)
    el_j = jnp.asarray(params.EL_mV, dtype)

    # Axial conductances per cell (mS/cm2, already divided by Cm): the
    # reference ``compute_axial_conductances`` values divided by each
    # cell's capacitance.
    la = jnp.asarray(mx["link_child"], jnp.int32)
    lb = jnp.asarray(mx["link_parent"], jnp.int32)
    ax0 = jnp.asarray(mx["axial_base"][:, 0], dtype) / cm_j[:, None]
    ax1 = jnp.asarray(mx["axial_base"][:, 1], dtype) / cm_j[:, None]
    dt_ax0 = dt_ms * ax0
    dt_ax1 = dt_ms * ax1
    dt_f = float(dt_ms)
    use_hines = C >= 5
    root_idx = 0
    hines_levels = None
    hines_order = None
    if use_hines:
        parents_np = mx["parents"]
        root_idx = int(np.where(parents_np == -1)[0][0])
        depths = np.zeros(C, dtype=np.int64)
        for k in range(C):
            d = 0
            node = k
            while parents_np[node] != -1:
                node = int(parents_np[node])
                d += 1
            depths[k] = d
        max_depth = int(depths.max())
        lc_np = mx["link_child"]
        lp_np = mx["link_parent"]
        link_depths = depths[lc_np]
        if max_depth <= 16:
            levels = []
            for d in range(max_depth, 0, -1):
                l_idx = np.where(link_depths == d)[0]
                if l_idx.size:
                    levels.append((
                        jnp.asarray(lc_np[l_idx], jnp.int32),
                        jnp.asarray(lp_np[l_idx], jnp.int32),
                        jnp.asarray(l_idx, jnp.int32),
                    ))
            hines_levels = tuple(levels)
        else:
            order_np = np.argsort(-link_depths, kind="stable")
            hines_order = (
                jnp.asarray(lc_np[order_np], jnp.int32),
                jnp.asarray(lp_np[order_np], jnp.int32),
                jnp.asarray(order_np, jnp.int32),
            )

    if ou_key is None:
        rkey0 = jnp.zeros((), jnp.int32)
    else:
        rkey0 = ou_key
    # Gate init is the reference default state 0.2 (jaxley 0.14.0,
    # ``channels/hh.py`` default states; ``init_state`` is not called on the
    # reference integrate path), not the rate fixed point the
    # single-compartment path uses, unless ``gate_init`` is given explicitly.
    g_init = _check_gate_init(gate_init)
    gate0 = jnp.full((N, C), HH_GATE_DEFAULT if g_init is None else g_init, dtype)
    carry0 = (
        V0,
        gate0,
        gate0,
        gate0,
        jnp.zeros((N, C), dtype),
        jnp.full((n_edges,), s0, dtype),
        V0,
        rkey0,
        jnp.zeros((), dtype=jnp.int32),
        jnp.zeros((), dtype=jnp.int32),
    )
    cfg = _HHMultiScanConfig(
        N=N,
        C=C,
        n_steps=int(n_steps),
        n_edges=n_edges,
        n_links=int(la.shape[0]),
        dt_ms=dt_f,
        noise_on=noise_on,
        record_v=bool(record_v),
        use_hines=use_hines,
        has_hines_levels=hines_levels is not None,
        root_idx=root_idx,
        dtype=dtype,
    )
    consts = _HHMultiScanConsts(
        g_na=gna_j,
        g_k=gk_j,
        g_l=gl_j,
        e_na=ena_j,
        e_k=ek_j,
        e_l=el_j,
        cm=cm_j,
        pre_j=pre_j,
        post_j=post_j,
        w_j=w_j,
        rec_j=rec_j,
        prec_j=prec_j,
        postc_j=postc_j,
        erev_j=erev_j,
        taur_j=taur_j,
        taud_j=taud_j,
        slope_j=slope_j,
        vth_j=vth_j,
        tau_j=tau_j,
        sig_j=sig_j,
        rec_cj=rec_cj,
        I_const_j=I_const_j,
        thr=thr,
        la=la,
        lb=lb,
        dt_ax0=dt_ax0,
        dt_ax1=dt_ax1,
        hines_levels=hines_levels,
        hines_order=hines_order,
    )
    return cfg, consts, carry0, I_all_j, sig_base, onehot_j


# Keys that may vary across the leading batch axis of simulate_hh_batch.
# Everything else (topology, receptors, morphology, compartment selections,
# OU scales) is shared: it is validated once on the host and closed over,
# hence static under jit.
_HH_BATCH_KEYS = (
    "edge_weight",
    "edge_weight_uS",
    "ou_key",
    "I_ext",
    "I_ext_nA",
    "V0_mV",
    "noise_gain",
)


class _HHBatchConfig(NamedTuple):
    """Hashable static configuration for :func:`_run_hh_batch`."""

    scan_cfg: _HHScanConfig | _HHMultiScanConfig
    is_multi: bool
    gate_init_is_none: bool


@functools.partial(jax.jit, static_argnums=(0,))
def _run_hh_batch(
    bcfg: _HHBatchConfig,
    consts: _HHScanConsts | _HHMultiScanConsts,
    carry0,
    I_all,
    sig_base: jax.Array,
    onehot_j: jax.Array | None,
    stacked: dict[str, jax.Array],
):
    """Module-level jitted vmap kernel for :func:`simulate_hh_batch`."""
    scan_cfg = bcfg.scan_cfg
    is_multi = bcfg.is_multi
    gate_init_is_none = bcfg.gate_init_is_none
    dtype = scan_cfg.dtype

    def _single(slices):
        c_updates: dict[str, Any] = {}
        i_all_i = I_all
        c_v, c_m, c_h, c_n, c_ou, c_s, c_prev, c_key, c_hs, c_hou = carry0

        if "edge_weight" in slices:
            c_updates["w_j"] = jnp.asarray(slices["edge_weight"], dtype)
        if "noise_gain" in slices:
            c_updates["sig_j"] = sig_base * jnp.asarray(slices["noise_gain"], dtype=dtype)
        if "ou_key" in slices:
            c_key = slices["ou_key"]
        if "I_ext" in slices:
            i_arr = jnp.asarray(slices["I_ext"], dtype)
            if is_multi:
                assert onehot_j is not None
                if i_arr.ndim == 1:
                    c_updates["I_const_j"] = i_arr[:, None] * onehot_j
                    i_all_i = None
                else:
                    c_updates["I_const_j"] = jnp.zeros((scan_cfg.N, scan_cfg.C), dtype)
                    i_all_i = i_arr[:, :, None] * onehot_j[None]
            else:
                if i_arr.ndim == 1:
                    c_updates["I_const"] = i_arr
                    i_all_i = None
                else:
                    c_updates["I_const"] = jnp.zeros((scan_cfg.N,), dtype)
                    i_all_i = i_arr
        if "V0_mV" in slices:
            v0_i = jnp.asarray(slices["V0_mV"], dtype)
            if is_multi:
                if v0_i.shape == (scan_cfg.N,):
                    v0_i = jnp.broadcast_to(v0_i[:, None], (scan_cfg.N, scan_cfg.C))
                c_v = v0_i
                c_prev = v0_i
            else:
                c_v = v0_i
                c_prev = v0_i
                if gate_init_is_none:
                    m0_i, h0_i, n0_i = hh_gate_inf(v0_i)
                    c_m = jnp.asarray(m0_i, dtype)
                    c_h = jnp.asarray(h0_i, dtype)
                    c_n = jnp.asarray(n0_i, dtype)

        consts_i = consts._replace(**c_updates) if c_updates else consts
        carry0_i = (c_v, c_m, c_h, c_n, c_ou, c_s, c_prev, c_key, c_hs, c_hou)
        if is_multi:
            return _run_hh_multi_scan(scan_cfg, consts_i, carry0_i, i_all_i)
        return _run_hh_scan(scan_cfg, consts_i, carry0_i, i_all_i)

    return jax.vmap(_single)(stacked)


def simulate_hh_batch(
    params: HHParams,
    *,
    n_steps: int,
    dt_ms: float,
    batch=None,
    **shared: Any,
) -> dict[str, Any]:
    """Simulate a batch of HH runs that share topology but vary per-trial inputs.

    Every element runs :func:`simulate_hh` with the same ``params``,
    ``n_steps``, ``dt_ms`` and shared arguments. ``batch`` maps a subset of
    input names to values stacked along a leading axis B: ``edge_weight``
    ``(B, E)``, ``edge_weight_uS`` ``(B, E)``, ``ou_key`` (one key per
    element), ``I_ext`` ``(B, N)`` or ``(B, n_steps, N)``, ``I_ext_nA`` (same
    shapes), ``V0_mV`` ``(B, N)`` (or ``(B, N, C)`` on the multi-compartment
    path) and ``noise_gain`` ``(B,)``. All batch values must share one B;
    unknown keys, keys given both batched and shared, and mixing
    ``edge_weight`` with ``edge_weight_uS`` (or ``I_ext`` with ``I_ext_nA``)
    are refused with ``ValueError``.

    Each batch element's values are validated on the host before tracing
    (element 0 through :func:`simulate_hh` itself, the rest against the same
    value rules), and point-process inputs (``edge_weight_uS``,
    ``I_ext_nA``) are converted to density forms on the host per element, so
    the traced kernel only ever sees the density path. The batch runs under
    the hoisted module-level :func:`_run_hh_batch` kernel with static
    scan configuration (``n_steps``, ``dt_ms``, array shapes, flags,
    ``dtype``) and all numerical arrays passed as traced arguments.
    Output leaves match :func:`simulate_hh` with one
    leading batch axis (``spikes`` ``[B, n_steps, N]``, ``V_mV``
    ``[B, n_steps, N]``, final states ``[B, N]``, ``held_steps`` counts
    ``[B]``).
    """
    if not (
        isinstance(n_steps, (int, np.integer))
        and not isinstance(n_steps, (bool, np.bool_))
        and n_steps >= 1
    ):
        raise ValueError(f"n_steps must be a positive integer, got {n_steps!r}")
    _require_finite_dt(dt_ms, "dt_ms")
    if not isinstance(batch, Mapping) or not batch:
        raise ValueError(
            "batch must be a non-empty mapping of batch key to stacked values; "
            f"got {batch!r}"
        )
    unknown = [k for k in batch if k not in _HH_BATCH_KEYS]
    if unknown:
        raise ValueError(
            f"unknown batch keys {unknown}; expected a subset of {list(_HH_BATCH_KEYS)}"
        )
    dupes = [k for k in batch if k in shared]
    if dupes:
        raise ValueError(
            f"batch keys {dupes} are also given as shared arguments; pass each input once"
        )
    stacked: dict[str, Any] = {}
    B = None
    for key, value in batch.items():
        if key == "noise_gain" and not _holds_tracer(value):
            _check_real_array_input(
                value, "noise_gain", msg=f"noise_gain must be a number; got {value!r}"
            )
        arr = jnp.asarray(value)
        if arr.ndim < 1:
            raise ValueError(
                f"batch[{key!r}] must stack B elements along a leading axis; "
                f"got shape {arr.shape}"
            )
        if key == "noise_gain" and arr.ndim != 1:
            raise ValueError(f"batch['noise_gain'] must have shape (B,); got {arr.shape}")
        if B is None:
            B = int(arr.shape[0])
            if B < 1:
                raise ValueError(f"batch must hold at least one element; got B={B}")
        elif int(arr.shape[0]) != B:
            raise ValueError(
                f"batch keys must share one leading size B; {key!r} has "
                f"{int(arr.shape[0])}, expected {B}"
            )
        stacked[key] = arr
    assert B is not None
    if (("edge_weight_uS" in stacked or shared.get("edge_weight_uS") is not None)
            and ("edge_weight" in stacked or shared.get("edge_weight") is not None)):
        raise ValueError(
            "edge_weight_uS and edge_weight are alternative input forms; got both"
        )
    if (("I_ext_nA" in stacked or shared.get("I_ext_nA") is not None)
            and ("I_ext" in stacked or shared.get("I_ext") is not None)):
        raise ValueError("I_ext and I_ext_nA are alternative input forms; got both")
    N = int(jnp.shape(params.gNa_mS_cm2)[0])
    p_dtype = jnp.asarray(params.gNa_mS_cm2).dtype

    if ("edge_weight_uS" in stacked or shared.get("edge_weight_uS") is not None
            or "I_ext_nA" in stacked or shared.get("I_ext_nA") is not None):
        if shared.get("morphology") is None:
            raise ValueError(
                "morphology is required when any compartment selection or "
                "point-process input is given"
            )
        mx = _check_morphology(shared["morphology"])
        area = mx["area"]
        n_comp = mx["n_comp"]
        if "edge_weight_uS" in stacked:
            uw = stacked.pop("edge_weight_uS")
            if uw.ndim != 2:
                raise ValueError(
                    f"batch['edge_weight_uS'] must have shape (B, E); got {uw.shape}"
                )
            n_e = int(uw.shape[1])
            missing = [k for k in ("edge_pre", "edge_post", "edge_receptor")
                       if shared.get(k) is None]
            if n_e == 0 and len(missing) == 3:
                # Match simulate_hh: empty uS edges with all edge index lists
                # absent mean no edges. Keep a (B, 0) batched array so vmap
                # preserves the leading batch size B even if this is the only key.
                empty_i = np.zeros((0,), dtype=np.int64)
                shared["edge_pre"] = empty_i
                shared["edge_post"] = empty_i
                shared["edge_receptor"] = empty_i
                stacked["edge_weight"] = jnp.zeros((B, 0), dtype=uw.dtype)
            else:
                if missing:
                    raise ValueError(
                        f"edge arrays must be all given or all None; missing {missing}"
                    )
                post_c = _comp_index_array(shared.get("edge_post_comp"), n_e, "edge_post_comp")
                _check_comp_range(post_c, n_comp, "edge_post_comp")
                pre_c = _comp_index_array(shared.get("edge_pre_comp"), n_e, "edge_pre_comp")
                _check_comp_range(pre_c, n_comp, "edge_pre_comp")
                if _holds_tracer(uw):
                    stacked["edge_weight"] = point_process_to_distributed(uw, area[post_c][None, :])
                else:
                    dens = np.empty((B, n_e), dtype=np.float64)
                    for b in range(B):
                        wb = np.asarray(uw[b], dtype=np.float64)
                        if not np.all(np.isfinite(wb)):
                            raise ValueError(f"edge_weight_uS must be finite; got {wb}")
                        if np.any(wb < 0.0):
                            raise ValueError(
                                "edge_weight_uS must be >= 0 (the reversal sets the sign); "
                                f"got min {wb.min()}"
                            )
                        dens[b] = point_process_to_distributed(wb, area[post_c])
                    stacked["edge_weight"] = jnp.asarray(dens)
        if shared.get("edge_weight_uS") is not None:
            w_us_raw = shared.pop("edge_weight_uS")
            w_us_traced = _holds_tracer(w_us_raw)
            if w_us_traced:
                w_us_shape = jnp.asarray(w_us_raw).shape
            else:
                w_us = _check_real_array_input(
                    w_us_raw,
                    "edge_weight_uS",
                    msg=f"edge_weight_uS must be finite real numbers; got {w_us_raw!r}",
                )
                w_us_shape = w_us.shape
            if len(w_us_shape) != 1:
                raise ValueError(
                    f"edge_weight_uS must be one-dimensional, got shape {w_us_shape}"
                )
            if int(w_us_shape[0]) == 0 and all(
                shared.get(k) is None for k in ("edge_pre", "edge_post", "edge_receptor")
            ):
                empty_i = np.zeros((0,), dtype=np.int64)
                shared["edge_pre"] = empty_i
                shared["edge_post"] = empty_i
                shared["edge_receptor"] = empty_i
                shared["edge_weight"] = (
                    jnp.zeros((0,), dtype=jnp.asarray(w_us_raw).dtype)
                    if w_us_traced
                    else np.zeros((0,), dtype=np.float64)
                )
            elif w_us_traced:
                w_us_j = jnp.asarray(w_us_raw)
                post_c = _comp_index_array(
                    shared.get("edge_post_comp"), int(w_us_j.shape[0]), "edge_post_comp"
                )
                _check_comp_range(post_c, n_comp, "edge_post_comp")
                shared["edge_weight"] = point_process_to_distributed(w_us_j, area[post_c])
            else:
                if not np.all(np.isfinite(w_us)) or not _host_all(w_us, p_dtype, w_us, jnp.isfinite):
                    raise ValueError(f"edge_weight_uS must be finite; got {w_us}")
                if np.any(w_us < 0.0):
                    raise ValueError(
                        "edge_weight_uS must be >= 0 (the reversal sets the sign); "
                        f"got min {w_us.min()}"
                    )
                post_c = _comp_index_array(
                    shared.get("edge_post_comp"), int(w_us.shape[0]), "edge_post_comp"
                )
                _check_comp_range(post_c, n_comp, "edge_post_comp")
                shared["edge_weight"] = point_process_to_distributed(w_us, area[post_c])
        stim_c = _comp_index_array(shared.get("stim_comp"), N, "stim_comp")
        _check_comp_range(stim_c, n_comp, "stim_comp")
        if "I_ext_nA" in stacked:
            nA_b = stacked.pop("I_ext_nA")
            if _holds_tracer(nA_b):
                if nA_b.shape == (B, N):
                    stacked["I_ext"] = point_process_to_distributed(nA_b, area[stim_c][None, :])
                elif nA_b.shape == (B, n_steps, N):
                    stacked["I_ext"] = point_process_to_distributed(
                        nA_b, area[stim_c][None, None, :]
                    )
                else:
                    raise ValueError(
                        f"I_ext_nA must be None, shape ({N},) or ({n_steps}, {N}); "
                        f"got {nA_b.shape[1:]}"
                    )
            else:
                conv = []
                for b in range(B):
                    nb = np.asarray(nA_b[b], dtype=np.float64)
                    if nb.shape == (N,):
                        if not np.all(np.isfinite(nb)):
                            raise ValueError(f"I_ext_nA must be finite; got {nb!r}")
                        conv.append(point_process_to_distributed(nb, area[stim_c]))
                    elif nb.shape == (n_steps, N):
                        if not np.all(np.isfinite(nb)):
                            raise ValueError(f"I_ext_nA must be finite; got {nb!r}")
                        conv.append(point_process_to_distributed(
                            nb, np.broadcast_to(area[stim_c], (n_steps, N))))
                    else:
                        raise ValueError(
                            f"I_ext_nA must be None, shape ({N},) or ({n_steps}, {N}); "
                            f"got {nb.shape}"
                        )
                stacked["I_ext"] = jnp.asarray(np.asarray(conv, dtype=np.float64))
        if shared.get("I_ext_nA") is not None:
            nA_raw = shared.pop("I_ext_nA")
            if _holds_tracer(nA_raw):
                nA = jnp.asarray(nA_raw)
                if nA.shape == (N,):
                    shared["I_ext"] = point_process_to_distributed(nA, area[stim_c])
                elif nA.shape == (n_steps, N):
                    shared["I_ext"] = point_process_to_distributed(
                        nA, np.broadcast_to(area[stim_c], (n_steps, N)))
                else:
                    raise ValueError(
                        f"I_ext_nA must be None, shape ({N},) or ({n_steps}, {N}); "
                        f"got {nA.shape}"
                    )
            else:
                nA = np.asarray(nA_raw, dtype=np.float64)
                if nA.shape == (N,):
                    if not np.all(np.isfinite(nA)):
                        raise ValueError(f"I_ext_nA must be finite; got {nA!r}")
                    shared["I_ext"] = point_process_to_distributed(nA, area[stim_c])
                elif nA.shape == (n_steps, N):
                    if not np.all(np.isfinite(nA)):
                        raise ValueError(f"I_ext_nA must be finite; got {nA!r}")
                    shared["I_ext"] = point_process_to_distributed(
                        nA, np.broadcast_to(area[stim_c], (n_steps, N)))
                else:
                    raise ValueError(
                        f"I_ext_nA must be None, shape ({N},) or ({n_steps}, {N}); "
                        f"got {nA.shape}"
                    )

    # Host validation: element 0 runs through the same prepare/validate path
    # as simulate_hh (exact shared and per-element errors), the rest against
    # the same value rules (shapes are static and raise inside the traced call
    # either way).
    elem0 = dict(shared)
    for key, arr in stacked.items():
        elem0[key] = arr[0]
    is_multi = (
        elem0.get("morphology") is not None
        or elem0.get("edge_pre_comp") is not None
        or elem0.get("edge_post_comp") is not None
        or elem0.get("edge_weight_uS") is not None
        or elem0.get("stim_comp") is not None
        or elem0.get("record_comp") is not None
        or elem0.get("I_ext_nA") is not None
    )
    if is_multi:
        scan_cfg, consts, carry0, I_all, sig_base, onehot_j = _prepare_hh_multi_scan(
            params, n_steps=n_steps, dt_ms=dt_ms, **elem0
        )
        gate_init_is_none = False
    else:
        scan_cfg, consts, carry0, I_all, sig_base, gate_init_is_none = _prepare_hh_single_scan(
            params, n_steps=n_steps, dt_ms=dt_ms, **elem0
        )
        onehot_j = None

    sig_shared = shared.get("ou_sigma")
    sig_traced = _holds_tracer(sig_shared)
    if shared.get("noise_gain") is not None and "noise_gain" not in stacked:
        raw_sg = shared["noise_gain"]
        if _is_nonreal_scalar(raw_sg):
            raise ValueError(f"noise_gain must be a number; got {raw_sg!r}")
        try:
            shared_gain = float(raw_sg)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"noise_gain must be a number; got {raw_sg!r}")
    else:
        shared_gain = 1.0
    key_present_shared = shared.get("ou_key") is not None
    tau_present = shared.get("ou_tau") is not None
    w_traced = "edge_weight" in stacked and _holds_tracer(stacked["edge_weight"])
    i_ext_traced = "I_ext" in stacked and _holds_tracer(stacked["I_ext"])
    v0_traced = "V0_mV" in stacked and _holds_tracer(stacked["V0_mV"])
    for b in range(1, B):
        if "edge_weight" in stacked and not w_traced:
            wb = np.asarray(stacked["edge_weight"][b], dtype=np.float64)
            if not np.all(np.isfinite(wb)) or not _host_all(wb, scan_cfg.dtype, wb, jnp.isfinite):
                raise ValueError(f"edge_weight must be finite; got {wb}")
            if np.any(wb < 0.0):
                raise ValueError(
                    "edge_weight must be >= 0 (the reversal sets the sign); "
                    f"got min {wb.min()}"
                )
        if "I_ext" in stacked and not i_ext_traced:
            ib = np.asarray(stacked["I_ext"][b], dtype=np.float64)
            if not np.all(np.isfinite(ib)) or not _host_all(ib, scan_cfg.dtype, ib, jnp.isfinite):
                raise ValueError(f"I_ext must be finite; got {ib!r}")
        if "V0_mV" in stacked and not v0_traced:
            vb = np.asarray(stacked["V0_mV"][b], dtype=np.float64)
            if not np.all(np.isfinite(vb)) or not _host_all(vb, scan_cfg.dtype, vb, jnp.isfinite):
                raise ValueError(f"V0_mV must be finite; got {vb!r}")
        if "ou_key" in stacked:
            try:
                jax.random.split(stacked["ou_key"][b])
            except (TypeError, ValueError):
                raise ValueError(
                    f"ou_key must be a JAX PRNG key; got {stacked['ou_key'][b]!r}"
                )
        if "noise_gain" in stacked:
            gb = stacked["noise_gain"][b]
            if _is_nonreal_scalar(gb):
                raise ValueError(f"noise_gain must be a number; got {gb!r}")
            try:
                g = float(gb)
            except (TypeError, ValueError, OverflowError):
                raise ValueError(f"noise_gain must be a number; got {gb!r}")
            if not math.isfinite(g) or g < 0.0:
                raise ValueError(f"noise_gain must be finite and >= 0; got {gb!r}")
        else:
            g = shared_gain
        if sig_traced:
            eff = g != 0.0
        elif sig_shared is None:
            eff = False
        else:
            with jax.ensure_compile_time_eval():
                eff = bool(
                    jnp.any(
                        jnp.asarray(sig_shared, scan_cfg.dtype)
                        * jnp.asarray(g, scan_cfg.dtype)
                        != 0.0
                    )
                )
        if not tau_present and (key_present_shared or "ou_key" in stacked) and eff:
            raise ValueError(
                "ou_tau is required when OU noise is live (ou_key given and "
                "ou_sigma * noise_gain nonzero); got None "
                "(PORT_SPEC.md section 3 gives a per-cell U(10, 50) range, not a default)"
            )
        if eff and not key_present_shared and "ou_key" not in stacked:
            raise ValueError("ou_key is required when ou_sigma * noise_gain is nonzero")

    bcfg = _HHBatchConfig(
        scan_cfg=scan_cfg,
        is_multi=is_multi,
        gate_init_is_none=gate_init_is_none,
    )
    (v, m, h, n, ou, s, _, _, n_held_s, n_held_ou), ys = _run_hh_batch(
        bcfg, consts, carry0, I_all, sig_base, onehot_j, stacked
    )
    result = {
        "spikes": ys[0] if scan_cfg.record_v else ys,
        "v": v,
        "m": m,
        "h": h,
        "n": n,
        "ou": ou,
        "s": s,
        "held_steps": {"s": n_held_s, "ou": n_held_ou},
    }
    if scan_cfg.record_v:
        result["V_mV"] = ys[1]
    return result
