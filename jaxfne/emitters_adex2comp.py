"""Canonical two-compartment somatic-dendritic AdEx network kernel (Phase A).

Additive extension to ``jaxfne.emitters_adex`` (``emitters_adex.py`` is preserved
untouched). Reuses ``AdExParams``, ``ADEX_CELL_TYPE_DEFAULTS``, ``make_adex_params``,
``_EXP_ARG_MAX``, ``_STEP_ORDERS``, ``_DECAYS``, ``_check_edges``,
``_check_external_drive``, and ``_event_delivery`` directly from ``emitters_adex``.

Integrates the cancellation-free 2x2 semi-implicit voltage solver from Jomission
``CL1-T2`` (``_temp_cl1_adex2comp@c572d5b7``) with explicit compartment parameter
constructors (Qualifications A & C), explicit KCL-consistent physical source and
spike/reset current accounting (Qualification B), and per-edge or per-receptor
compartment routing.

Units are jaxfne's: mV, ms, pF, nS, pA (nS * mV = pA; pA / pF = mV / ms;
pF * mV = pA * ms = fC = 1e-3 pC; pA * s = pC).

Stability boundary (D2 qualification):
    The linear leak + synaptic + axial 2x2 substep is unconditionally A-stable
    (``det > 0`` for all ``g_c, G_s, G_d >= 0``). Complete nonlinear integrator
    stability still depends on explicit ``I_exp(V_s)``, explicit adaptation ``w``
    (``dt < 2 * tau_w``), spike reset, and receptor decay (``decay="euler"``
    requires ``dt < tau_r``; ``decay="exp"`` is unconditionally stable).
"""

from __future__ import annotations

import functools
import math
import numbers
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .emitters_adex import (
    _DECAYS,
    _EXP_ARG_MAX,
    _PARAM_FIELDS as _ADEX_PARAM_FIELDS,
    _STEP_ORDERS,
    ADEX_CELL_TYPE_DEFAULTS,
    AdExParams,
    _EventDeliveryArrays,
    _EventDeliverySpec,
    _check_edges,
    _check_external_drive,
    _event_deliver,
    _event_delivery_core,
    make_adex_params,
)
from .validation import _holds_tracer

_ADEX2COMP_MATCHED_KEYS = ("alpha_soma", "g_c_nS")
_ADEX2COMP_EXPLICIT_KEYS = ("Cs_pF", "Cd_pF", "gLs_nS", "gLd_nS", "gc_nS")
_ADEX2COMP_OPTIONAL_COMPARTMENT_KEYS = ("ELs_mV", "ELd_mV", "gL_exp_nS")
_ADEX2COMP_COMPARTMENT_FIELDS = (
    _ADEX2COMP_MATCHED_KEYS
    + _ADEX2COMP_EXPLICIT_KEYS
    + _ADEX2COMP_OPTIONAL_COMPARTMENT_KEYS
)
_ADEX2COMP_PARAM_FIELDS = tuple(_ADEX_PARAM_FIELDS) + _ADEX2COMP_COMPARTMENT_FIELDS


class AdEx2CompParams(NamedTuple):
    """Per-neuron two-compartment AdEx parameters: float arrays of shape [N], jaxfne units."""

    Cs_pF: jax.Array
    Cd_pF: jax.Array
    gLs_nS: jax.Array
    gLd_nS: jax.Array
    ELs_mV: jax.Array
    ELd_mV: jax.Array
    gc_nS: jax.Array
    gL_exp_nS: jax.Array
    VT_mV: jax.Array
    Delta_mV: jax.Array
    Vreset_mV: jax.Array
    tauw_ms: jax.Array
    a_nS: jax.Array
    b_pA: jax.Array
    Tref_ms: jax.Array
    Vpeak_mV: jax.Array
    labels: tuple[str, ...]
    parameterization_mode: str = "explicit_compartment"


def _checked_real_array(
    value: Any,
    name: str,
    n: int,
    *,
    gt: float | None = None,
    ge: float | None = None,
    le: float | None = None,
) -> np.ndarray | jax.Array:
    """Validate a scalar or [N] real numeric array (refusing bools, NaN, Inf)."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a real number or [{n}] array, not bool")
    if isinstance(value, jax.core.Tracer) or any(isinstance(x, jax.core.Tracer) for x in jax.tree_util.tree_leaves(value)):
        return jnp.broadcast_to(jnp.asarray(value), (n,))
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a real number or [{n}] array; got {value!r}") from exc
    if raw.dtype == np.bool_:
        raise ValueError(f"{name} must be a real numeric array, not bool")
    try:
        arr = np.broadcast_to(np.asarray(raw, dtype=np.float64), (n,)).copy()
    except ValueError as exc:
        raise ValueError(f"{name} must broadcast to shape ({n},); got {raw.shape}") from exc
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must hold finite values")
    if gt is not None and bool(np.any(arr <= gt)):
        raise ValueError(f"{name} must be > {gt}; got min {float(arr.min())}")
    if ge is not None and bool(np.any(arr < ge)):
        raise ValueError(f"{name} must be >= {ge}; got min {float(arr.min())}")
    if le is not None and bool(np.any(arr > le)):
        raise ValueError(f"{name} must be <= {le}; got max {float(arr.max())}")
    return arr


def _checked_int_array(
    value: Any,
    name: str,
    n: int,
    allowed: tuple[int, ...],
) -> np.ndarray:
    """Validate a 1D integer array of shape (n,) with entries in ``allowed`` (bools refused)."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a 1D integer array of shape ({n},), not bool")
    raw = np.asarray(value)
    if raw.dtype == np.bool_:
        raise ValueError(f"{name} must hold integers in {allowed}, not bool")
    if raw.ndim != 1 or raw.shape != (n,):
        raise ValueError(f"{name} must have shape ({n},); got {raw.shape}")
    try:
        arr_f = raw.astype(np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must hold integers in {allowed}; got {value!r}") from exc
    if not np.all(np.isfinite(arr_f)) or np.any(arr_f != np.round(arr_f)):
        raise ValueError(f"{name} must hold finite integer values in {allowed}")
    arr_i = arr_f.astype(np.int64)
    if not np.all(np.isin(arr_i, allowed)):
        raise ValueError(f"{name} entries must be in {allowed}; got {arr_i.tolist()}")
    return arr_i


def _checked_positive_float(name: str, value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite float > 0, not bool")
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite float > 0; got {value!r}") from exc
    if not math.isfinite(out) or out <= 0.0:
        raise ValueError(f"{name} must be finite and > 0; got {value!r}")
    return out


def _check_finite_non_bool(val: Any, label: str) -> None:
    """Reject bool dtype and non-finite entries when ``val`` holds no tracer."""
    if _holds_tracer(val):
        return
    if isinstance(val, bool):
        raise ValueError(f"{label} must hold finite numeric values, not bool")
    raw = np.asarray(val)
    if raw.dtype == np.bool_:
        raise ValueError(f"{label} must hold finite numeric values, not bool")
    try:
        arr_f = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must hold finite numeric values; got {val!r}") from exc
    if not np.all(np.isfinite(arr_f)):
        raise ValueError(f"{label} must hold finite values (got NaN/inf)")


def make_adex2comp_matched_params(
    base: AdExParams,
    *,
    alpha_soma: Any,
    g_c_nS: Any,
) -> AdEx2CompParams:
    """Build matched single-compartment-partitioned :class:`AdEx2CompParams`.

    Partitions ``base.C_pF`` and ``base.gL_nS`` by ``alpha_soma`` in ``(0, 1]`` so
    that in the isopotential limit ``g_c -> inf``, ``C_eff = C_s + C_d = C_base``
    and ``gL_eff = gL_s + gL_d = gL_base`` are preserved exactly (Qualification A).
    Cells with ``alpha_soma == 1.0`` run as exact 1-compartment cells (``Cd_pF=0``,
    ``gLd_nS=0``, ``gc_nS=0``).
    """
    if not isinstance(base, AdExParams):
        raise TypeError(f"base must be AdExParams; got {type(base).__name__}")
    n = int(base.C_pF.shape[0])
    dtype = jnp.asarray(base.C_pF).dtype
    alpha = _checked_real_array(alpha_soma, "alpha_soma", n, gt=0.0, le=1.0)
    gc = _checked_real_array(g_c_nS, "g_c_nS", n, ge=0.0)
    if _holds_tracer(alpha, gc, base):
        alpha_j = jnp.asarray(alpha, dtype)
        gc_j = jnp.asarray(gc, dtype)
        c_tot_j = jnp.asarray(base.C_pF, dtype)
        gl_tot_j = jnp.asarray(base.gL_nS, dtype)
        is_1c_j = alpha_j >= jnp.asarray(1.0, dtype)
        cs_j = jnp.where(is_1c_j, c_tot_j, alpha_j * c_tot_j)
        cd_j = jnp.where(is_1c_j, jnp.asarray(0.0, dtype), (jnp.asarray(1.0, dtype) - alpha_j) * c_tot_j)
        gls_j = jnp.where(is_1c_j, gl_tot_j, alpha_j * gl_tot_j)
        gld_j = jnp.where(is_1c_j, jnp.asarray(0.0, dtype), (jnp.asarray(1.0, dtype) - alpha_j) * gl_tot_j)
        gc_eff_j = jnp.where(is_1c_j, jnp.asarray(0.0, dtype), gc_j)
        return AdEx2CompParams(
            Cs_pF=cs_j,
            Cd_pF=cd_j,
            gLs_nS=gls_j,
            gLd_nS=gld_j,
            ELs_mV=jnp.asarray(base.EL_mV, dtype),
            ELd_mV=jnp.asarray(base.EL_mV, dtype),
            gc_nS=gc_eff_j,
            gL_exp_nS=jnp.asarray(base.gL_nS, dtype),
            VT_mV=jnp.asarray(base.VT_mV, dtype),
            Delta_mV=jnp.asarray(base.Delta_mV, dtype),
            Vreset_mV=jnp.asarray(base.Vreset_mV, dtype),
            tauw_ms=jnp.asarray(base.tauw_ms, dtype),
            a_nS=jnp.asarray(base.a_nS, dtype),
            b_pA=jnp.asarray(base.b_pA, dtype),
            Tref_ms=jnp.asarray(base.Tref_ms, dtype),
            Vpeak_mV=jnp.asarray(base.Vpeak_mV, dtype),
            labels=base.labels,
            parameterization_mode="matched_partition",
        )
    c_tot = np.asarray(base.C_pF, dtype=np.float64)
    gl_tot = np.asarray(base.gL_nS, dtype=np.float64)
    is_1c = alpha >= 1.0
    cs = np.where(is_1c, c_tot, alpha * c_tot)
    cd = np.where(is_1c, 0.0, (1.0 - alpha) * c_tot)
    gls = np.where(is_1c, gl_tot, alpha * gl_tot)
    gld = np.where(is_1c, 0.0, (1.0 - alpha) * gl_tot)
    gc_eff = np.where(is_1c, 0.0, gc)
    return AdEx2CompParams(
        Cs_pF=jnp.asarray(cs, dtype),
        Cd_pF=jnp.asarray(cd, dtype),
        gLs_nS=jnp.asarray(gls, dtype),
        gLd_nS=jnp.asarray(gld, dtype),
        ELs_mV=jnp.asarray(base.EL_mV, dtype),
        ELd_mV=jnp.asarray(base.EL_mV, dtype),
        gc_nS=jnp.asarray(gc_eff, dtype),
        gL_exp_nS=jnp.asarray(base.gL_nS, dtype),
        VT_mV=jnp.asarray(base.VT_mV, dtype),
        Delta_mV=jnp.asarray(base.Delta_mV, dtype),
        Vreset_mV=jnp.asarray(base.Vreset_mV, dtype),
        tauw_ms=jnp.asarray(base.tauw_ms, dtype),
        a_nS=jnp.asarray(base.a_nS, dtype),
        b_pA=jnp.asarray(base.b_pA, dtype),
        Tref_ms=jnp.asarray(base.Tref_ms, dtype),
        Vpeak_mV=jnp.asarray(base.Vpeak_mV, dtype),
        labels=base.labels,
        parameterization_mode="matched_partition",
    )


def make_adex2comp_explicit_params(
    labels: Sequence[str],
    *,
    Cs_pF: Any,
    Cd_pF: Any,
    gLs_nS: Any,
    gLd_nS: Any,
    gc_nS: Any,
    ELs_mV: Any = None,
    ELd_mV: Any = None,
    gL_exp_nS: Any = None,
    overrides: Mapping[str, Mapping[str, float]] | None = None,
) -> AdEx2CompParams:
    """Build :class:`AdEx2CompParams` from explicit compartment parameters (Qualification C).

    All five compartment parameters (``Cs_pF``, ``Cd_pF``, ``gLs_nS``, ``gLd_nS``,
    ``gc_nS``) are required with no silent defaults. Setting ``Cd_pF == 0``
    requires ``gLd_nS == 0`` and ``gc_nS == 0`` (exact 1-compartment cell).
    """
    base = make_adex_params(labels, overrides=overrides)
    n = len(base.labels)
    dtype = jnp.asarray(base.C_pF).dtype
    cs = _checked_real_array(Cs_pF, "Cs_pF", n, gt=0.0)
    cd = _checked_real_array(Cd_pF, "Cd_pF", n, ge=0.0)
    gls = _checked_real_array(gLs_nS, "gLs_nS", n, gt=0.0)
    gld = _checked_real_array(gLd_nS, "gLd_nS", n, ge=0.0)
    gc = _checked_real_array(gc_nS, "gc_nS", n, ge=0.0)

    if not isinstance(cd, jax.core.Tracer):
        cd_zero = cd == 0.0
        bad_gld = (
            not isinstance(gld, jax.core.Tracer) and bool(np.any(cd_zero & (gld != 0.0)))
        )
        bad_gc = (
            not isinstance(gc, jax.core.Tracer) and bool(np.any(cd_zero & (gc != 0.0)))
        )
        if bad_gld or bad_gc:
            raise ValueError(
                "cells with Cd_pF == 0.0 represent 1-compartment neurons and must have "
                "gLd_nS == 0.0 and gc_nS == 0.0"
            )

    els = (
        np.asarray(base.EL_mV, dtype=np.float64)
        if ELs_mV is None
        else _checked_real_array(ELs_mV, "ELs_mV", n)
    )
    eld = (
        np.asarray(base.EL_mV, dtype=np.float64)
        if ELd_mV is None
        else _checked_real_array(ELd_mV, "ELd_mV", n)
    )
    gl_exp = (
        gls + gld
        if gL_exp_nS is None
        else _checked_real_array(gL_exp_nS, "gL_exp_nS", n, ge=0.0)
    )
    return AdEx2CompParams(
        Cs_pF=jnp.asarray(cs, dtype),
        Cd_pF=jnp.asarray(cd, dtype),
        gLs_nS=jnp.asarray(gls, dtype),
        gLd_nS=jnp.asarray(gld, dtype),
        ELs_mV=jnp.asarray(els, dtype),
        ELd_mV=jnp.asarray(eld, dtype),
        gc_nS=jnp.asarray(gc, dtype),
        gL_exp_nS=jnp.asarray(gl_exp, dtype),
        VT_mV=jnp.asarray(base.VT_mV, dtype),
        Delta_mV=jnp.asarray(base.Delta_mV, dtype),
        Vreset_mV=jnp.asarray(base.Vreset_mV, dtype),
        tauw_ms=jnp.asarray(base.tauw_ms, dtype),
        a_nS=jnp.asarray(base.a_nS, dtype),
        b_pA=jnp.asarray(base.b_pA, dtype),
        Tref_ms=jnp.asarray(base.Tref_ms, dtype),
        Vpeak_mV=jnp.asarray(base.Vpeak_mV, dtype),
        labels=base.labels,
        parameterization_mode="explicit_compartment",
    )


def illustrative_adex2comp_defaults() -> dict[str, Any]:
    """Return non-canonical illustrative compartment presets for examples only.

    Never auto-injected by :func:`simulate_adex2comp`. Explicitly separates
    the matched single-compartment partition from an unadjusted additive dendrite
    (whose lumped ``C_eff = 400 pF`` and ``gL_eff = 20 nS`` double the reference
    single-compartment load).
    """
    return {
        "status": "illustrative_example_only",
        "matched_single_comp_partition_E": {
            "alpha_soma": 0.5,
            "g_c_nS": 20.0,
            "Cs_pF": 100.0,
            "Cd_pF": 100.0,
            "gLs_nS": 5.0,
            "gLd_nS": 5.0,
            "C_eff_inf_pF": 200.0,
            "gL_eff_inf_nS": 10.0,
            "interneurons": {
                k: {"alpha_soma": 1.0, "g_c_nS": 0.0, "C_pF": ADEX_CELL_TYPE_DEFAULTS[k]["C_pF"]}
                for k in ("PV", "SOM", "VIP")
            },
        },
        "unadjusted_additive_dendrite_E": {
            "Cs_pF": 200.0,
            "Cd_pF": 200.0,
            "gLs_nS": 10.0,
            "gLd_nS": 10.0,
            "gc_nS": 10.0,
            "C_eff_inf_pF": 400.0,
            "gL_eff_inf_nS": 20.0,
            "note": "Not matched to 1-comp AdEx (doubles total C and g_L in g_c -> inf limit).",
        },
    }


def _resolve_params(
    params: AdEx2CompParams | AdExParams,
    alpha_soma: Any,
    g_c_nS: Any,
) -> AdEx2CompParams:
    if isinstance(params, AdEx2CompParams):
        if alpha_soma is not None or g_c_nS is not None:
            raise ValueError(
                "alpha_soma and g_c_nS must be None when passing AdEx2CompParams "
                "(compartment parameters are already bound)"
            )
        return params
    if isinstance(params, AdExParams):
        if alpha_soma is None or g_c_nS is None:
            raise ValueError(
                "explicit alpha_soma and g_c_nS are required when passing AdExParams "
                "(no silent compartment defaults)"
            )
        return make_adex2comp_matched_params(params, alpha_soma=alpha_soma, g_c_nS=g_c_nS)
    raise TypeError(
        f"params must be AdEx2CompParams or AdExParams; got {type(params).__name__}"
    )


def adex2comp_step(
    state: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    g_nS: jax.Array,
    rev_mV: jax.Array,
    comp_is_dend: jax.Array,
    I_ext_s_pA: jax.Array,
    I_ext_d_pA: jax.Array,
    params: AdEx2CompParams | AdExParams,
    alpha_soma: jax.Array | None = None,
    g_c_nS: jax.Array | None = None,
    dt_ms: float = 0.1,
    step_order: str = "default",
    g_ext_nS: jax.Array | None = None,
    rev_ext_mV: float = 0.0,
    ext_comp: int = 0,
    I_bias_s_pA: jax.Array | None = None,
) -> tuple[tuple[jax.Array, jax.Array, jax.Array, jax.Array], jax.Array, dict[str, jax.Array]]:
    """Advance one cancellation-free 2x2 semi-implicit AdEx2Comp step for N cells.

    Returns ``((V_s_new, V_d_new, w_new, ref_new), spk, diag)``. ``diag``
    exposes explicit KCL-consistent current accounting:
      - ``I_ax_solved``: axial current ``g_c * (V_d_solved - V_s_solved)`` at the
        solved step (pre-reset on spike steps; clamped boundary on refractory steps).
      - ``I_ax_raw``: ``g_c * (V_d_new - V_s_new)`` post-reset.
      - ``I_ax_active``: ``I_ax_raw`` on non-spiking active steps, ``0.0`` otherwise.
      - ``I_reset_pA``: discontinuous somatic reset current ``C_s * (Vreset - V_s_cand) / dt``.
      - ``Im_s``, ``Im_d``: discrete transmembrane currents satisfying ``Im_s + Im_d == 0``.
      - ``dend_mask``: boolean ``[N, R]`` mask for dendritic receptor routing.
    """
    if step_order not in _STEP_ORDERS:
        raise ValueError(f"step_order must be 'default' or 'brian2', got {step_order!r}")
    if isinstance(ext_comp, bool) or ext_comp not in (0, 1):
        raise ValueError(f"ext_comp must be 0 or 1, got {ext_comp!r}")
    p2 = _resolve_params(params, alpha_soma, g_c_nS)

    V_s, V_d, w, ref = state
    dt_args: list[Any] = [
        V_s,
        V_d,
        w,
        g_nS,
        rev_mV,
        I_ext_s_pA,
        I_ext_d_pA,
        dt_ms,
        p2.Cs_pF,
        p2.Cd_pF,
        p2.gLs_nS,
        p2.gLd_nS,
        p2.ELs_mV,
        p2.ELd_mV,
        p2.gL_exp_nS,
        p2.gc_nS,
        p2.VT_mV,
        p2.Delta_mV,
        p2.Vreset_mV,
        p2.tauw_ms,
        p2.a_nS,
        p2.b_pA,
        p2.Tref_ms,
        p2.Vpeak_mV,
    ]
    if g_ext_nS is not None:
        dt_args.append(g_ext_nS)
    if rev_ext_mV is not None:
        dt_args.append(rev_ext_mV)
    if I_bias_s_pA is not None:
        dt_args.append(I_bias_s_pA)
    dtype = jnp.result_type(*dt_args)
    if not jnp.issubdtype(dtype, jnp.floating):
        dtype = jnp.result_type(dtype, jnp.float32)
    V_s = jnp.asarray(V_s, dtype)
    V_d = jnp.asarray(V_d, dtype)
    w = jnp.asarray(w, dtype)
    h = jnp.asarray(dt_ms, dtype)

    C_s = p2.Cs_pF.astype(dtype)
    C_d = p2.Cd_pF.astype(dtype)
    gL_s = p2.gLs_nS.astype(dtype)
    gL_d = p2.gLd_nS.astype(dtype)
    EL_s = p2.ELs_mV.astype(dtype)
    EL_d = p2.ELd_mV.astype(dtype)
    gL_exp = p2.gL_exp_nS.astype(dtype)
    gc = p2.gc_nS.astype(dtype)

    is_1comp = C_d <= jnp.asarray(0.0, dtype)
    dend_mask = (~is_1comp)[:, None] & comp_is_dend[None, :]
    soma_mask = ~dend_mask

    G_s = jnp.sum(jnp.where(soma_mask, g_nS, jnp.asarray(0.0, dtype)), axis=1)
    S_s = jnp.sum(jnp.where(soma_mask, g_nS * rev_mV[None, :], jnp.asarray(0.0, dtype)), axis=1)
    G_d = jnp.sum(jnp.where(dend_mask, g_nS, jnp.asarray(0.0, dtype)), axis=1)
    S_d = jnp.sum(jnp.where(dend_mask, g_nS * rev_mV[None, :], jnp.asarray(0.0, dtype)), axis=1)
    if g_ext_nS is not None:
        ext_dend = (~is_1comp) & (int(ext_comp) == 1)
        g_ext_s = jnp.where(ext_dend, jnp.asarray(0.0, dtype), g_ext_nS)
        g_ext_d = jnp.where(ext_dend, g_ext_nS, jnp.asarray(0.0, dtype))
        r_ext = jnp.asarray(rev_ext_mV, dtype)
        G_s = G_s + g_ext_s
        S_s = S_s + g_ext_s * r_ext
        G_d = G_d + g_ext_d
        S_d = S_d + g_ext_d * r_ext

    VT = p2.VT_mV.astype(dtype)
    Delta = p2.Delta_mV.astype(dtype)
    Vreset = p2.Vreset_mV.astype(dtype)
    tauw = p2.tauw_ms.astype(dtype)
    a_nS = p2.a_nS.astype(dtype)
    b_pA = p2.b_pA.astype(dtype)

    v_thr = jnp.where(
        jnp.isnan(p2.Vpeak_mV.astype(dtype)),
        VT + jnp.asarray(5.0, dtype) * Delta,
        p2.Vpeak_mV.astype(dtype),
    )
    is_lif = Delta == jnp.asarray(0.0, dtype)
    safe_delta = jnp.where(is_lif, jnp.ones_like(Delta), Delta)
    arg = jnp.minimum((V_s - VT) / safe_delta, jnp.asarray(_EXP_ARG_MAX, dtype))
    I_exp = jnp.where(is_lif, jnp.zeros_like(arg), gL_exp * Delta * jnp.exp(arg))

    a11_t = C_s + h * (gL_s + G_s)
    a22_t = C_d + h * (gL_d + G_d)
    gc_eff = jnp.where(is_1comp, jnp.asarray(0.0, dtype), gc)
    hgc = h * gc_eff

    I_s_drive = I_ext_s_pA if I_bias_s_pA is None else (I_ext_s_pA + I_bias_s_pA)
    r_s = gL_s * (EL_s - V_s) + (S_s - G_s * V_s) + I_exp - w + I_s_drive
    r_d = gL_d * (EL_d - V_d) + (S_d - G_d * V_d) + I_ext_d_pA
    b_s = C_s * V_s + h * (gL_s * EL_s + S_s + I_exp - w + I_s_drive)
    b_d = C_d * V_d + h * (gL_d * EL_d + S_d + I_ext_d_pA)

    # Cancellation-free 2x2 solve via isopotential V_iso + delta_sd:
    # avoids g_c*(V_d - V_s) & (b_s+b_d) cancellation in both forward and AD at stiff g_c,
    # and preserves exact d/dg_c at g_c = 0 by gating uncoupled only on is_1comp.
    safe_a22 = jnp.where(is_1comp, jnp.ones_like(a22_t), a22_t)
    sum_a = a11_t + safe_a22
    det = a11_t * safe_a22 + hgc * sum_a
    V_iso = (b_s + b_d) / sum_a
    delta_sd = a11_t * safe_a22 * (V_d - V_s) + h * (a11_t * r_d - safe_a22 * r_s)

    Vs_stiff = V_iso - (safe_a22 / sum_a) * (delta_sd / det)
    Vd_stiff = V_iso + (a11_t / sum_a) * (delta_sd / det)
    Vs_weak = b_s / a11_t + hgc * (a11_t * b_d - safe_a22 * b_s) / (a11_t * det)
    Vd_weak = b_d / safe_a22 + hgc * (safe_a22 * b_s - a11_t * b_d) / (safe_a22 * det)
    Vs_coupled = jnp.where(hgc < jnp.asarray(1e-3, dtype) * a11_t, Vs_weak, Vs_stiff)
    Vd_coupled = jnp.where(hgc < jnp.asarray(1e-3, dtype) * safe_a22, Vd_weak, Vd_stiff)
    Vs_uncoupled = b_s / a11_t
    Vd_uncoupled = EL_d

    Vs_cand = jnp.where(is_1comp, Vs_uncoupled, Vs_coupled)
    Vd_cand = jnp.where(is_1comp, Vd_uncoupled, Vd_coupled)

    active = ref <= 0
    spk = active & (Vs_cand >= v_thr)

    n_ref = jnp.round(p2.Tref_ms.astype(dtype) / h).astype(jnp.int32)
    if step_order == "brian2":
        n_ref = n_ref - jnp.int32(1)

    Vd_ref = jnp.where(is_1comp, EL_d, (b_d + hgc * Vreset) / (safe_a22 + hgc))

    Vs_new = jnp.where(spk, Vreset, jnp.where(active, Vs_cand, Vreset))
    Vd_new = jnp.where(active, Vd_cand, Vd_ref)

    dw_act = (a_nS * (V_s - EL_s) - w) / tauw * h
    dw_ref = (a_nS * (Vreset - EL_s) - w) / tauw * h
    w_new = jnp.where(active, w + dw_act + jnp.where(spk, b_pA, jnp.asarray(0.0, dtype)), w + dw_ref)
    ref_new = jnp.where(spk, n_ref, jnp.maximum(ref - 1, 0))

    # Cancellation-free KCL-consistent axial current (OCMA stiff-coupling audit):
    I_ax_act = jnp.where(
        is_1comp,
        jnp.asarray(0.0, dtype),
        gc_eff * (delta_sd / det),
    )
    I_ax_ref = jnp.where(
        is_1comp,
        jnp.asarray(0.0, dtype),
        gc_eff * ((safe_a22 * (V_d - Vreset) + h * r_d) / (safe_a22 + hgc)),
    )
    I_ax_solved = jnp.where(active, I_ax_act, I_ax_ref)
    I_ax_raw = jnp.where(spk, gc_eff * (Vd_new - Vs_new), I_ax_solved)
    I_ax_active = jnp.where(active & (~spk), I_ax_solved, jnp.asarray(0.0, dtype))
    I_reset_pA = jnp.where(spk, C_s * (Vreset - Vs_cand) / h, jnp.asarray(0.0, dtype))

    # Cancellation-free discrete transmembrane currents (finite as dt -> 0, no (V_cand - V)/h):
    dVs_dt_act = (r_s + I_ax_act) / a11_t
    dVd_dt_act = (r_d - I_ax_act) / safe_a22
    dVd_dt_ref = (r_d - I_ax_ref) / safe_a22
    Im_d_act = (
        C_d * dVd_dt_act
        + gL_d * (Vd_cand - EL_d)
        + (G_d * Vd_cand - S_d)
        - I_ext_d_pA
    )
    Im_s_act = (
        C_s * dVs_dt_act
        + gL_s * (Vs_cand - EL_s)
        - I_exp
        + w
        + (G_s * Vs_cand - S_s)
        - I_s_drive
    )
    Im_d_ref = (
        C_d * dVd_dt_ref
        + gL_d * (Vd_ref - EL_d)
        + (G_d * Vd_ref - S_d)
        - I_ext_d_pA
    )
    Im_d = jnp.where(is_1comp, jnp.asarray(0.0, dtype), jnp.where(active, Im_d_act, Im_d_ref))
    Im_s = jnp.where(is_1comp, jnp.asarray(0.0, dtype), jnp.where(active, Im_s_act, -Im_d_ref))

    diag = {
        "I_ax_solved": I_ax_solved,
        "I_ax_raw": I_ax_raw,
        "I_ax_active": I_ax_active,
        "I_reset_pA": I_reset_pA,
        "Im_s": Im_s,
        "Im_d": Im_d,
        "dend_mask": dend_mask,
    }
    return (Vs_new, Vd_new, w_new, ref_new), spk, diag


class _AdEx2CompScanConfig(NamedTuple):
    """Hashable static configuration for :func:`_run_adex2comp_scan`."""

    N: int
    R_eff: int
    L: int
    M: int
    E: int
    n_steps: int
    dt_ms: float
    step_order: str
    ext_comp: int
    record_v: bool
    has_ext: bool
    d_ext: int
    rec_ext: int
    has_groups: bool
    event_spec: _EventDeliverySpec | None
    unroll: int
    dtype: Any


class _AdEx2CompScanConsts(NamedTuple):
    """Explicit traced array inputs for :func:`_run_adex2comp_scan` (never closed over)."""

    param_arrays: tuple[jax.Array, ...]
    comp_is_dend_j: jax.Array
    decay_j: jax.Array
    rev_j: jax.Array
    Is_const: jax.Array
    Id_const: jax.Array
    pre_j: jax.Array
    seg_j: jax.Array
    absw_j: jax.Array
    lag_j: jax.Array
    event_arrays: _EventDeliveryArrays | None
    src_pre_j: jax.Array | None
    src_lag_j: jax.Array | None
    targets_j: jax.Array | None
    w_ext_j: jax.Array | None
    rev_ext_j: jax.Array | None
    lam_f: jax.Array | None
    lam_1d: jax.Array | None
    lam_2d: jax.Array | None
    gm_f: jax.Array | None
    gm_n: jax.Array | None


@functools.partial(jax.jit, static_argnums=(0,))
def _run_adex2comp_scan(
    cfg: _AdEx2CompScanConfig,
    consts: _AdEx2CompScanConsts,
    init,
    inputs,
):
    """Module-level jitted scan kernel for :func:`simulate_adex2comp`.

    Every array input arrives through ``consts``, ``init``, or ``inputs``, and every
    control-flow/shape choice lives in the hashable ``cfg``, so repeated calls with identical
    structure hit JAX's in-memory compilation cache without closing over or retaining arrays.
    """
    N = cfg.N
    R_eff = cfg.R_eff
    L = cfg.L
    M = cfg.M
    E = cfg.E
    dt_f = cfg.dt_ms
    step_order = cfg.step_order
    ext_comp = cfg.ext_comp
    record_v = cfg.record_v
    has_ext = cfg.has_ext
    d_ext = cfg.d_ext
    rec_ext = cfg.rec_ext
    dtype = cfg.dtype
    p2 = AdEx2CompParams(*consts.param_arrays, labels=())

    def _arrivals(ring, t):
        if not E:
            return jnp.zeros((N, R_eff), dtype)
        if cfg.event_spec is not None:
            assert consts.event_arrays is not None
            assert consts.src_pre_j is not None and consts.src_lag_j is not None
            return _event_deliver(
                consts.event_arrays,
                cfg.event_spec,
                ring[(t - consts.src_lag_j) % L, consts.src_pre_j],
                None,
            ).reshape(N, R_eff)
        arrived = ring[(t - consts.lag_j) % L, consts.pre_j]
        return jax.ops.segment_sum(
            jnp.where(arrived, consts.absw_j, 0.0), consts.seg_j, num_segments=N * R_eff
        ).reshape(N, R_eff)

    def body(carry, step_inputs):
        Vs, Vd, w, ref, g, g_ext, ring, ering, t, rkey = carry
        Is_t, Id_t = step_inputs
        Is_t = consts.Is_const if Is_t is None else Is_t
        Id_t = consts.Id_const if Id_t is None else Id_t

        if has_ext:
            rkey, ks = jax.random.split(rkey)
            if consts.lam_f is not None:
                lam_step = consts.lam_f
            elif consts.lam_1d is not None:
                lam_step = consts.lam_1d[t]
            else:
                assert consts.lam_2d is not None
                lam_step = consts.lam_2d[t]
            extc = jax.random.poisson(ks, lam_step, shape=(M,)).astype(jnp.int32)
        g = g * consts.decay_j[None, :] + _arrivals(ring, t)
        if has_ext:
            assert consts.targets_j is not None and consts.w_ext_j is not None
            assert consts.rev_ext_j is not None
            earr = extc if d_ext == 0 else ering[(t - d_ext) % L]
            g_ext = g_ext * consts.decay_j[rec_ext]
            g_ext = g_ext.at[consts.targets_j].add(consts.w_ext_j * earr.astype(dtype))
            rev_ext: Any = consts.rev_ext_j
        else:
            rev_ext = 0.0

        (Vs_n, Vd_n, w_n, ref_n), spk, diag = adex2comp_step(
            (Vs, Vd, w, ref),
            g,
            consts.rev_j,
            consts.comp_is_dend_j,
            Is_t,
            Id_t,
            p2,
            None,
            None,
            dt_f,
            step_order,
            g_ext_nS=g_ext if has_ext else None,
            rev_ext_mV=rev_ext,
            ext_comp=ext_comp,
        )
        ring = ring.at[t % L].set(spk)
        if has_ext and d_ext > 0:
            ering = ering.at[t % L].set(extc)

        outs: list[jax.Array] = [spk]
        if record_v:
            outs.extend([
                Vs_n,
                Vd_n,
                diag["I_ax_solved"],
                diag["I_ax_raw"],
                diag["I_ax_active"],
                diag["I_reset_pA"],
            ])
        if cfg.has_groups:
            assert consts.gm_f is not None and consts.gm_n is not None
            gm_f = consts.gm_f
            gm_n = consts.gm_n
            vs_m = jnp.matmul(gm_f, Vs_n, precision=jax.lax.Precision.HIGHEST) / gm_n
            vd_m = jnp.matmul(gm_f, Vd_n, precision=jax.lax.Precision.HIGHEST) / gm_n

            def _group_std(vals: jax.Array, mean: jax.Array) -> jax.Array:
                dv = vals[None, :] - mean[:, None]
                var = jnp.sum(gm_f * (dv * dv), axis=1) / gm_n
                safe_var = jnp.where(var > 0.0, var, jnp.asarray(1.0, dtype))
                return jnp.where(var > 0.0, jnp.sqrt(safe_var), jnp.asarray(0.0, dtype))

            vs_s = _group_std(Vs_n, vs_m)
            vd_s = _group_std(Vd_n, vd_m)
            V_comp = jnp.where(diag["dend_mask"], Vd_n[:, None], Vs_n[:, None])  # [N, R_eff]
            g_sum_gr = jnp.einsum("gn,nr->gr", gm_f, g, precision=jax.lax.Precision.HIGHEST)
            g_m = g_sum_gr / gm_n[:, None]
            gv_m = (
                jnp.einsum("gn,nr->gr", gm_f, g * V_comp, precision=jax.lax.Precision.HIGHEST)
                / gm_n[:, None]
            )
            i_syn = jnp.einsum(
                "gn,nr->gr",
                gm_f,
                g * (consts.rev_j[None, :] - V_comp),
                precision=jax.lax.Precision.HIGHEST,
            )
            iax_r = jnp.matmul(gm_f, diag["I_ax_raw"], precision=jax.lax.Precision.HIGHEST)
            iax_a = jnp.matmul(gm_f, diag["I_ax_active"], precision=jax.lax.Precision.HIGHEST)
            iax_s = jnp.matmul(gm_f, diag["I_ax_solved"], precision=jax.lax.Precision.HIGHEST)
            outs.extend([vs_m, vd_m, vs_s, vd_s, g_m, gv_m, i_syn, iax_r, iax_a, iax_s])

        return (Vs_n, Vd_n, w_n, ref_n, g, g_ext, ring, ering, t + 1, rkey), tuple(outs)

    (Vs_f, Vd_f, w_f, ref_f, g_f, _, _, _, _, _), seq = jax.lax.scan(
        body, init, inputs, length=cfg.n_steps, unroll=cfg.unroll
    )
    return (Vs_f, Vd_f, w_f, ref_f, g_f), seq


def simulate_adex2comp(
    params: AdEx2CompParams | AdExParams,
    *,
    n_steps: int,
    dt_ms: float,
    alpha_soma: Any = None,
    g_c_nS: Any = None,
    receptor_comp: Any = (),
    edge_compartment: Any = None,
    ext_comp: int = 0,
    edge_pre=None,
    edge_post=None,
    edge_weight_nS=None,
    edge_receptor=None,
    edge_delay_steps=None,
    receptor_reversal_mV=(),
    receptor_tau_ms=(),
    decay: str,
    step_order: str = "default",
    I_ext_s_pA=None,
    I_ext_d_pA=None,
    V0_mV=None,
    V0_d_mV=None,
    record_v: bool = False,
    group_masks=None,
    ext_targets=None,
    ext_lambda=None,
    ext_weight_nS=None,
    ext_receptor=None,
    ext_delay_steps=None,
    key=None,
    edge_delivery: str = "event",
    unroll: int = 1,
) -> dict[str, Any]:
    """Simulate 2-compartment AdEx cells on a sparse edge list with optional group streaming."""
    from ._noise_blocks import validate_scan_unroll

    unroll = validate_scan_unroll(unroll)
    if decay not in _DECAYS:
        raise ValueError(f"decay must be 'exp' or 'euler', got {decay!r}")
    if step_order not in _STEP_ORDERS:
        raise ValueError(f"step_order must be 'default' or 'brian2', got {step_order!r}")
    if edge_delivery not in ("all_edges", "event"):
        raise ValueError(f"edge_delivery must be 'all_edges' or 'event', got {edge_delivery!r}")
    if isinstance(ext_comp, bool) or ext_comp not in (0, 1):
        raise ValueError(f"ext_comp must be 0 or 1, got {ext_comp!r}")
    if isinstance(n_steps, bool) or not isinstance(n_steps, numbers.Integral) or int(n_steps) <= 0:
        raise ValueError(f"n_steps must be a positive integer, got {n_steps!r}")
    n_steps_i = int(n_steps)
    dt_f = _checked_positive_float("dt_ms", dt_ms)

    p2 = _resolve_params(params, alpha_soma, g_c_nS)
    N = int(p2.Cs_pF.shape[0])
    dtype = jnp.asarray(p2.Cs_pF).dtype

    rev = np.asarray(receptor_reversal_mV, dtype=np.float64).reshape(-1)
    tau = np.asarray(receptor_tau_ms, dtype=np.float64).reshape(-1)
    if rev.shape != tau.shape:
        raise ValueError("receptor_reversal_mV and receptor_tau_ms must have equal length")
    R_base = int(rev.size)
    if R_base > 0:
        if not np.all(np.isfinite(rev)):
            raise ValueError("receptor_reversal_mV must hold finite values")
        if not np.all(np.isfinite(tau)) or bool(np.any(tau <= 0.0)):
            raise ValueError("receptor_tau_ms must hold finite values > 0")
        if decay == "euler" and bool(np.any(tau <= dt_f)):
            raise ValueError(
                f"decay='euler' requires receptor_tau_ms > dt_ms ({dt_f}); "
                f"got min tau={float(tau.min())}"
            )

    edges = _check_edges(
        N,
        R_base,
        {
            "edge_pre": edge_pre,
            "edge_post": edge_post,
            "edge_weight_nS": edge_weight_nS,
            "edge_receptor": edge_receptor,
            "edge_delay_steps": edge_delay_steps,
        },
    )
    if edges is None:
        edges = {
            "pre": np.zeros((0,), np.int64),
            "post": np.zeros((0,), np.int64),
            "weight": np.zeros((0,), np.float64),
            "receptor": np.zeros((0,), np.int64),
            "delay": np.zeros((0,), np.int64),
        }
    E = int(edges["pre"].shape[0])

    if edge_compartment is not None:
        rc_given = np.asarray(receptor_comp).reshape(-1)
        if rc_given.size > 0:
            raise ValueError(
                "edge_compartment and receptor_comp are mutually exclusive; pass one or the other"
            )
        ecomp = _checked_int_array(edge_compartment, "edge_compartment", E, (0, 1))
        R_eff = 2 * R_base
        rev_eff = np.concatenate([rev, rev]) if R_base else rev
        tau_eff = np.concatenate([tau, tau]) if R_base else tau
        comp_arr_eff = np.concatenate([np.zeros(R_base, np.int64), np.ones(R_base, np.int64)])
        edge_rec_eff = edges["receptor"] + ecomp * R_base
    else:
        R_eff = R_base
        rev_eff = rev
        tau_eff = tau
        comp_arr_eff = _checked_int_array(receptor_comp, "receptor_comp", R_base, (0, 1))
        edge_rec_eff = edges["receptor"]

    comp_is_dend_j = jnp.asarray(comp_arr_eff == 1, dtype=jnp.bool_)

    delay_eff = edges["delay"] + (1 if step_order == "brian2" else 0)
    L_edge = int(delay_eff.max()) if E else 0

    ext_given = any(
        v is not None for v in (ext_targets, ext_lambda, ext_weight_nS, ext_receptor, ext_delay_steps, key)
    )
    if ext_given:
        ext = _check_external_drive(
            N,
            R_base,
            {
                "ext_targets": ext_targets,
                "ext_lambda": ext_lambda,
                "ext_weight_nS": ext_weight_nS,
                "ext_receptor": ext_receptor,
                "ext_delay_steps": ext_delay_steps,
                "key": key,
            },
            allow_zero_delay=True,
        )
        assert ext is not None
        d_ext_raw = int(ext["delay"])
        if d_ext_raw == 0 and step_order == "brian2":
            raise ValueError("ext_delay_steps=0 (same-step drive) is refused under step_order='brian2'")
        d_ext = d_ext_raw + (1 if step_order == "brian2" else 0)
        L = max(L_edge, d_ext, 1)
        M = int(ext["targets"].shape[0])
    else:
        ext = None
        d_ext = 0
        L = max(L_edge, 1)
        M = 0

    pre_j = jnp.asarray(edges["pre"], jnp.int32)
    seg_j = jnp.asarray(edges["post"] * R_eff + edge_rec_eff, jnp.int32)
    if isinstance(edges["weight"], jax.core.Tracer):
        absw_in: Any = jnp.abs(jnp.asarray(edges["weight"], dtype))
        absw_j = absw_in
    else:
        absw_in = np.abs(edges["weight"])
        absw_j = jnp.asarray(absw_in, dtype)
    lag_j = jnp.asarray(delay_eff, jnp.int32)
    event_arrays: _EventDeliveryArrays | None = None
    event_spec: _EventDeliverySpec | None = None
    src_pre_j: jax.Array | None = None
    src_lag_j: jax.Array | None = None
    if edge_delivery == "event" and E:
        src_key, src_of_edge = np.unique(
            edges["pre"].astype(np.int64) * (L + 1) + delay_eff.astype(np.int64), return_inverse=True
        )
        src_pre_j = jnp.asarray(src_key // (L + 1), jnp.int32)
        src_lag_j = jnp.asarray(src_key % (L + 1), jnp.int32)
        event_arrays, event_spec, _ = _event_delivery_core(
            src_of_edge.reshape(-1),
            int(src_key.size),
            edges["post"] * R_eff + edge_rec_eff,
            absw_in,
            None,
            N * R_eff,
            dtype,
        )

    decay_r = np.exp(-dt_f / tau_eff) if decay == "exp" else 1.0 - dt_f / tau_eff
    decay_j = jnp.asarray(decay_r, dtype)
    rev_j = jnp.asarray(rev_eff, dtype)

    targets_j: jax.Array | None = None
    w_ext_j: jax.Array | None = None
    rev_ext_j: jax.Array | None = None
    rec_ext = 0
    lam_f: jax.Array | None = None
    lam_1d: jax.Array | None = None
    lam_2d: jax.Array | None = None
    if ext is not None:
        targets_j = jnp.asarray(ext["targets"], jnp.int32)
        w_ext_j = jnp.asarray(ext["weight"], dtype)
        rec_ext = int(ext["receptor"])
        rev_ext_j = jnp.asarray(float(rev_eff[rec_ext]), dtype)
        lam_kind, lam_val = ext["lambda"]
        if lam_kind == "scalar":
            lam_f = jnp.asarray(float(lam_val), dtype)
        else:
            sched = np.asarray(lam_val, dtype=np.float64)
            if sched.ndim == 1:
                if sched.shape[0] != n_steps_i:
                    raise ValueError(
                        f"ext_lambda 1-d schedule must have shape ({n_steps_i},); got {sched.shape}"
                    )
                lam_1d = jnp.asarray(sched, dtype)
            else:
                if sched.shape != (n_steps_i, M):
                    raise ValueError(
                        f"ext_lambda 2-d schedule must have shape ({n_steps_i}, {M}); got {sched.shape}"
                    )
                lam_2d = jnp.asarray(sched, dtype)

    def _prep_iext(val, label):
        if val is None:
            return jnp.zeros((N,), dtype), None
        _check_finite_non_bool(val, label)
        arr = jnp.asarray(val, dtype)
        if arr.shape == (N,):
            return arr, None
        if arr.shape == (n_steps_i, N):
            return jnp.zeros((N,), dtype), arr
        raise ValueError(f"{label} must be None, ({N},) or ({n_steps_i}, {N}); got {arr.shape}")

    Is_const, Is_all = _prep_iext(I_ext_s_pA, "I_ext_s_pA")
    Id_const, Id_all = _prep_iext(I_ext_d_pA, "I_ext_d_pA")

    if V0_mV is not None:
        _check_finite_non_bool(V0_mV, "V0_mV")
        V0_s = jnp.asarray(V0_mV, dtype)
        if V0_s.shape != (N,):
            raise ValueError(f"V0_mV must be None or shape ({N},); got {V0_s.shape}")
    else:
        V0_s = jnp.asarray(p2.ELs_mV, dtype)
    if V0_d_mV is not None:
        _check_finite_non_bool(V0_d_mV, "V0_d_mV")
        V0_d = jnp.asarray(V0_d_mV, dtype)
    else:
        V0_d = jnp.asarray(p2.ELd_mV, dtype) if V0_mV is None else V0_s
    if V0_d.shape != (N,):
        raise ValueError(f"V0_d_mV must be None or shape ({N},); got {V0_d.shape}")

    if group_masks is not None:
        gm = np.asarray(group_masks)
        if gm.dtype != np.bool_ or gm.ndim != 2 or gm.shape[1] != N:
            raise ValueError(f"group_masks must be bool array of shape (G, {N}); got {gm.dtype} {gm.shape}")
        gm_f: jax.Array | None = jnp.asarray(gm, dtype)  # [G, N]
        gm_n: jax.Array | None = jnp.maximum(jnp.sum(gm_f, axis=1), jnp.asarray(1.0, dtype))  # [G]
    else:
        gm_f = gm_n = None

    w0 = jnp.zeros((N,), dtype)
    ref0 = jnp.zeros((N,), jnp.int32)
    g0 = jnp.zeros((N, R_eff), dtype)
    g_ext0 = jnp.zeros((N,), dtype)
    ring0 = jnp.zeros((L, N), jnp.bool_)
    ering0 = jnp.zeros((L, M), jnp.int32) if (ext is not None and d_ext > 0) else jnp.zeros((1, 1), jnp.int32)
    rkey0 = ext["key"] if ext is not None else jax.random.PRNGKey(0)

    init = (V0_s, V0_d, w0, ref0, g0, g_ext0, ring0, ering0, jnp.int32(0), rkey0)
    cfg = _AdEx2CompScanConfig(
        N=N,
        R_eff=R_eff,
        L=L,
        M=M,
        E=E,
        n_steps=n_steps_i,
        dt_ms=dt_f,
        step_order=step_order,
        ext_comp=ext_comp,
        record_v=bool(record_v),
        has_ext=ext is not None,
        d_ext=d_ext,
        rec_ext=rec_ext,
        has_groups=gm_f is not None,
        event_spec=event_spec,
        unroll=unroll,
        dtype=dtype,
    )
    consts = _AdEx2CompScanConsts(
        param_arrays=tuple(p2[:-2]),
        comp_is_dend_j=comp_is_dend_j,
        decay_j=decay_j,
        rev_j=rev_j,
        Is_const=Is_const,
        Id_const=Id_const,
        pre_j=pre_j,
        seg_j=seg_j,
        absw_j=absw_j,
        lag_j=lag_j,
        event_arrays=event_arrays,
        src_pre_j=src_pre_j,
        src_lag_j=src_lag_j,
        targets_j=targets_j,
        w_ext_j=w_ext_j,
        rev_ext_j=rev_ext_j,
        lam_f=lam_f,
        lam_1d=lam_1d,
        lam_2d=lam_2d,
        gm_f=gm_f,
        gm_n=gm_n,
    )
    (Vs_f, Vd_f, w_f, ref_f, g_f), seq = _run_adex2comp_scan(cfg, consts, init, (Is_all, Id_all))

    idx = 0
    res: dict[str, Any] = {
        "spikes": seq[idx],
        "V_s": Vs_f,
        "V_d": Vd_f,
        "w": w_f,
        "ref": ref_f,
        "g": g_f,
    }
    idx += 1
    if record_v:
        res["V_s_mV"] = seq[idx]
        res["V_d_mV"] = seq[idx + 1]
        res["I_ax_solved_pA"] = seq[idx + 2]
        res["I_ax_raw_pA"] = seq[idx + 3]
        res["I_ax_active_pA"] = seq[idx + 4]
        res["I_reset_pA"] = seq[idx + 5]
        idx += 6
    if gm_f is not None:
        res["v_s_mean_mV"] = seq[idx]
        res["v_d_mean_mV"] = seq[idx + 1]
        res["v_s_std_mV"] = seq[idx + 2]
        res["v_d_std_mV"] = seq[idx + 3]
        res["g_mean_nS"] = seq[idx + 4]
        res["gv_mean"] = seq[idx + 5]
        res["i_syn_sum_pA"] = seq[idx + 6]
        res["i_ax_raw_sum_pA"] = seq[idx + 7]
        res["i_ax_active_sum_pA"] = seq[idx + 8]
        res["i_ax_solved_sum_pA"] = seq[idx + 9]
    return res


def simulate_adex2comp_hdp_registered(
    params: AdEx2CompParams | AdExParams,
    *,
    n_steps: int,
    dt_ms: float,
    alpha_soma: Any = None,
    g_c_nS: Any = None,
    receptor_comp: Any = (),
    edge_compartment: Any = None,
    ext_comp: int = 0,
    edge_pre=None,
    edge_post=None,
    edge_weight_nS=None,
    edge_receptor=None,
    edge_delay_steps=None,
    receptor_reversal_mV=(),
    receptor_tau_ms=(),
    decay: str,
    step_order: str = "default",
    I_ext_s_pA=None,
    I_ext_d_pA=None,
    V0_mV=None,
    V0_d_mV=None,
    record_v: bool = False,
    ext_targets=None,
    ext_lambda=None,
    ext_weight_nS=None,
    ext_receptor=None,
    ext_delay_steps=None,
    key=None,
    hdp_rule: str,
    hdp_rule_params: Mapping[str, Any] | None = None,
    plasticity_mask=None,
    hdp_key=None,
    seed: int | None = None,
    record_w_trace: bool = True,
    unroll: int = 1,
) -> dict[str, Any]:
    """Two-compartment AdEx conductance network with a registered HDP rule.

    Supports ``edge_weight`` and ``drive_bias`` (``I_bias_s_pA = Cs_pF * bias``)
    with uniform 1-step post-reset somatic voltage lag ``v = V_s_new`` and
    zero ``u`` coordinate, matching :func:`simulate_adex_hdp_registered`.
    """
    from ._hdp_family_kernel import (
        FAMILY_ADEX2COMP,
        check_rule_family_support,
        hdp_init_carry,
        resolve_registered_rule,
    )

    from ._noise_blocks import validate_scan_unroll

    unroll = validate_scan_unroll(unroll)
    if decay not in _DECAYS:
        raise ValueError(f"decay must be 'exp' or 'euler', got {decay!r}")
    if step_order not in _STEP_ORDERS:
        raise ValueError(f"step_order must be 'default' or 'brian2', got {step_order!r}")
    if isinstance(ext_comp, bool) or ext_comp not in (0, 1):
        raise ValueError(f"ext_comp must be 0 or 1, got {ext_comp!r}")
    if isinstance(n_steps, bool) or not isinstance(n_steps, numbers.Integral) or int(n_steps) <= 0:
        raise ValueError(f"n_steps must be a positive integer, got {n_steps!r}")
    n_steps_i = int(n_steps)
    dt_f = _checked_positive_float("dt_ms", dt_ms)

    p2 = _resolve_params(params, alpha_soma, g_c_nS)
    N = int(p2.Cs_pF.shape[0])
    dtype = jnp.asarray(p2.Cs_pF).dtype

    rev = np.asarray(receptor_reversal_mV, dtype=np.float64).reshape(-1)
    tau = np.asarray(receptor_tau_ms, dtype=np.float64).reshape(-1)
    if rev.shape != tau.shape:
        raise ValueError("receptor_reversal_mV and receptor_tau_ms must have equal length")
    R_base = int(rev.size)
    if R_base > 0:
        if not np.all(np.isfinite(rev)):
            raise ValueError("receptor_reversal_mV must hold finite values")
        if not np.all(np.isfinite(tau)) or bool(np.any(tau <= 0.0)):
            raise ValueError("receptor_tau_ms must hold finite values > 0")
        if decay == "euler" and bool(np.any(tau <= dt_f)):
            raise ValueError(
                f"decay='euler' requires receptor_tau_ms > dt_ms ({dt_f}); "
                f"got min tau={float(tau.min())}"
            )

    edges = _check_edges(
        N,
        R_base,
        {
            "edge_pre": edge_pre,
            "edge_post": edge_post,
            "edge_weight_nS": edge_weight_nS,
            "edge_receptor": edge_receptor,
            "edge_delay_steps": edge_delay_steps,
        },
    )
    if edges is None:
        edges = {
            "pre": np.zeros((0,), np.int64),
            "post": np.zeros((0,), np.int64),
            "weight": np.zeros((0,), np.float64),
            "receptor": np.zeros((0,), np.int64),
            "delay": np.zeros((0,), np.int64),
        }
    E = int(edges["pre"].shape[0])

    if edge_compartment is not None:
        rc_given = np.asarray(receptor_comp).reshape(-1)
        if rc_given.size > 0:
            raise ValueError(
                "edge_compartment and receptor_comp are mutually exclusive; pass one or the other"
            )
        ecomp = _checked_int_array(edge_compartment, "edge_compartment", E, (0, 1))
        R_eff = 2 * R_base
        rev_eff = np.concatenate([rev, rev]) if R_base else rev
        tau_eff = np.concatenate([tau, tau]) if R_base else tau
        comp_arr_eff = np.concatenate([np.zeros(R_base, np.int64), np.ones(R_base, np.int64)])
        edge_rec_eff = edges["receptor"] + ecomp * R_base
    else:
        R_eff = R_base
        rev_eff = rev
        tau_eff = tau
        comp_arr_eff = _checked_int_array(receptor_comp, "receptor_comp", R_base, (0, 1))
        edge_rec_eff = edges["receptor"]

    comp_is_dend_j = jnp.asarray(comp_arr_eff == 1, dtype=jnp.bool_)
    delay_eff = edges["delay"] + (1 if step_order == "brian2" else 0)
    L_edge = int(delay_eff.max()) if E else 0

    ext_given = any(
        v is not None for v in (ext_targets, ext_lambda, ext_weight_nS, ext_receptor, ext_delay_steps, key)
    )
    if ext_given:
        ext = _check_external_drive(
            N,
            R_base,
            {
                "ext_targets": ext_targets,
                "ext_lambda": ext_lambda,
                "ext_weight_nS": ext_weight_nS,
                "ext_receptor": ext_receptor,
                "ext_delay_steps": ext_delay_steps,
                "key": key,
            },
            allow_zero_delay=True,
        )
        assert ext is not None
        if int(ext["delay"]) == 0:
            raise ValueError(
                "ext_delay_steps=0 requests a same-step drive, which the registered-HDP "
                "kernel does not realize: use simulate_adex2comp, or a delay >= 1 step"
            )
        d_ext = int(ext["delay"]) + (1 if step_order == "brian2" else 0)
        L = max(L_edge, d_ext, 1)
        M = int(ext["targets"].shape[0])
    else:
        ext = None
        d_ext = 0
        L = max(L_edge, 1)
        M = 0

    descriptor, rule_step, rule_params = resolve_registered_rule(hdp_rule, hdp_rule_params)
    check_rule_family_support(descriptor, family=FAMILY_ADEX2COMP, rule_name=hdp_rule)
    use_b = "drive_bias" in descriptor.theta_targets
    if plasticity_mask is not None:
        if _holds_tracer(plasticity_mask):
            _mask_j = jnp.asarray(plasticity_mask)
            if _mask_j.ndim != 1 or _mask_j.shape[0] != E:
                raise ValueError(f"plasticity_mask must have shape ({E},), got {_mask_j.shape}")
            plastic_edge = _mask_j > 0.5
        else:
            _mask_raw = np.asarray(plasticity_mask)
            if _mask_raw.ndim != 1 or _mask_raw.shape[0] != E:
                raise ValueError(f"plasticity_mask must have shape ({E},), got {_mask_raw.shape}")
            if not (
                np.issubdtype(_mask_raw.dtype, np.floating)
                or np.issubdtype(_mask_raw.dtype, np.integer)
                or _mask_raw.dtype == np.bool_
            ):
                raise ValueError(
                    f"plasticity_mask must be real numeric or bool; got dtype {_mask_raw.dtype}"
                )
            if _mask_raw.dtype != np.bool_ and not bool(np.all(np.isfinite(_mask_raw))):
                raise ValueError("plasticity_mask must be finite (got NaN/inf)")
            plastic_edge = jnp.asarray(_mask_raw > 0.5)
    else:
        plastic_edge = None

    pre_j = jnp.asarray(edges["pre"], jnp.int32)
    post_j = jnp.asarray(edges["post"], jnp.int32)
    seg_j = jnp.asarray(edges["post"] * R_eff + edge_rec_eff, jnp.int32)
    wmag0 = jnp.asarray(np.abs(edges["weight"]), dtype)
    lag_j = jnp.asarray(delay_eff, jnp.int32)
    decay_r = np.exp(-dt_f / tau_eff) if decay == "exp" else 1.0 - dt_f / tau_eff
    decay_j = jnp.asarray(decay_r, dtype)
    rev_j = jnp.asarray(rev_eff, dtype)

    targets_j: jax.Array | None = None
    w_ext_j: jax.Array | None = None
    rev_ext_j: jax.Array | None = None
    rec_ext = 0
    lam_f: jax.Array | None = None
    lam_1d: jax.Array | None = None
    lam_2d: jax.Array | None = None
    ext_lam_mode = "none"
    if ext is not None:
        targets_j = jnp.asarray(ext["targets"], jnp.int32)
        w_ext_j = jnp.asarray(ext["weight"], dtype)
        rec_ext = int(ext["receptor"])
        rev_ext_j = jnp.asarray(float(rev_eff[rec_ext]), dtype)
        lam_kind, lam_val = ext["lambda"]
        if lam_kind == "scalar":
            lam_f = jnp.asarray(float(lam_val), dtype)
            ext_lam_mode = "scalar"
        else:
            sched = np.asarray(lam_val, dtype=np.float64)
            if sched.ndim == 1:
                if sched.shape[0] != n_steps_i:
                    raise ValueError(
                        f"ext_lambda 1-d schedule must have shape ({n_steps_i},); got {sched.shape}"
                    )
                lam_1d = jnp.asarray(sched, dtype)
                ext_lam_mode = "1d"
            else:
                if sched.shape != (n_steps_i, M):
                    raise ValueError(
                        f"ext_lambda 2-d schedule must have shape ({n_steps_i}, {M}); got {sched.shape}"
                    )
                lam_2d = jnp.asarray(sched, dtype)
                ext_lam_mode = "2d"

    def _prep_iext(val, label):
        if val is None:
            return jnp.zeros((N,), dtype), None
        _check_finite_non_bool(val, label)
        arr = jnp.asarray(val, dtype)
        if arr.shape == (N,):
            return arr, None
        if arr.shape == (n_steps_i, N):
            return jnp.zeros((N,), dtype), arr
        raise ValueError(f"{label} must be None, ({N},) or ({n_steps_i}, {N}); got {arr.shape}")

    Is_const, Is_all = _prep_iext(I_ext_s_pA, "I_ext_s_pA")
    Id_const, Id_all = _prep_iext(I_ext_d_pA, "I_ext_d_pA")

    if V0_mV is not None:
        _check_finite_non_bool(V0_mV, "V0_mV")
        V0_s = jnp.asarray(V0_mV, dtype)
        if V0_s.shape != (N,):
            raise ValueError(f"V0_mV must be None or shape ({N},); got {V0_s.shape}")
    else:
        V0_s = jnp.asarray(p2.ELs_mV, dtype)
    if V0_d_mV is not None:
        _check_finite_non_bool(V0_d_mV, "V0_d_mV")
        V0_d = jnp.asarray(V0_d_mV, dtype)
    else:
        V0_d = jnp.asarray(p2.ELd_mV, dtype) if V0_mV is None else V0_s
    if V0_d.shape != (N,):
        raise ValueError(f"V0_d_mV must be None or shape ({N},); got {V0_d.shape}")

    H0, aux0, b0 = hdp_init_carry(descriptor, n_neurons=N, n_edges=E, jdtype=dtype)
    if hdp_key is not None:
        try:
            jax.random.split(hdp_key)
        except Exception:
            raise ValueError(f"hdp_key must be a JAX PRNG key; got {hdp_key!r}") from None
        rule_base = hdp_key
    elif seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise ValueError(f"seed must be an int or None; got {seed!r}")
        rule_base = jax.random.fold_in(jax.random.PRNGKey(int(seed)), 0xAD3E)
    elif ext is not None:
        rule_base = jax.random.fold_in(ext["key"], 9147)
    else:
        rule_base = jax.random.PRNGKey(0)

    rkey0 = ext["key"] if ext is not None else jax.random.PRNGKey(0)
    ering0 = jnp.zeros((L, M), jnp.int32) if ext is not None else jnp.zeros((1, 1), jnp.int32)
    carry0 = (
        V0_s,
        V0_d,
        jnp.zeros((N,), dtype),
        jnp.zeros((N,), jnp.int32),
        jnp.zeros((N, R_eff), dtype),
        jnp.zeros((N,), dtype),
        jnp.zeros((L, N), bool),
        ering0,
        jnp.int32(0),
        rkey0,
        H0,
        wmag0,
        aux0,
        b0,
        jnp.zeros((N,), dtype),
    )
    if hdp_rule == "ephaptic_field" and all(
        rule_params.get(k) is not None for k in ("src", "dst", "weight", "v_rest")
    ):
        from .hdp_rules_ephaptic import _check_id_range, _check_n, _check_weight

        _check_weight(rule_params["weight"])
        _n_ep = _check_n(rule_params.get("n"))
        if not (isinstance(_n_ep, int) and _n_ep != N):
            for _k_ep in ("src", "dst"):
                _ids_ep = rule_params[_k_ep]
                if not _holds_tracer(_ids_ep):
                    _check_id_range(_k_ep, np.asarray(_ids_ep), N, _n_ep is not None)
    from .emitters_adex import _IdentityRef, _freeze_rule_params

    rule_params_spec, rule_params_arrays = _freeze_rule_params(rule_params)
    scan_cfg = _AdEx2CompHDPScanConfig(
        N=N,
        R_eff=R_eff,
        L=L,
        M=M,
        E=E,
        n_steps=n_steps_i,
        dt_ms=dt_f,
        step_order=step_order,
        ext_comp=ext_comp,
        record_v=bool(record_v),
        record_w_trace=bool(record_w_trace),
        has_ext=ext is not None,
        d_ext=d_ext,
        rec_ext=rec_ext,
        ext_lam_mode=ext_lam_mode,
        use_b=bool(use_b),
        has_plastic_mask=plastic_edge is not None,
        unroll=unroll,
        dtype=dtype,
        hdp_rule=str(hdp_rule),
        descriptor_ref=_IdentityRef(descriptor),
        rule_step_ref=_IdentityRef(rule_step),
        rule_params_spec=rule_params_spec,
    )
    scan_consts = _AdEx2CompHDPScanConsts(
        param_arrays=tuple(p2[:-2]),
        comp_is_dend_j=comp_is_dend_j,
        decay_j=decay_j,
        rev_j=rev_j,
        Is_const=Is_const,
        Id_const=Id_const,
        pre_j=pre_j,
        post_j=post_j,
        seg_j=seg_j,
        lag_j=lag_j,
        targets_j=targets_j,
        w_ext_j=w_ext_j,
        rev_ext_j=rev_ext_j,
        lam_f=lam_f,
        lam_1d=lam_1d,
        lam_2d=lam_2d,
        rule_base=rule_base,
        plastic_edge=plastic_edge,
        rule_params_arrays=rule_params_arrays,
    )
    (Vs_f, Vd_f, w_f, ref_f, g_f, _, _, _, _, _, Hf, wmagf, auxf, biasf, _), ys = (
        _run_adex2comp_hdp_scan(scan_cfg, scan_consts, carry0, (Is_all, Id_all))
    )
    idx = 0
    result: dict[str, Any] = {
        "spikes": ys[idx],
        "V_s": Vs_f,
        "V_d": Vd_f,
        "w": w_f,
        "ref": ref_f,
        "g": g_f,
        "H_final": Hf,
        "w_final_nS": wmagf,
        "aux_final": auxf,
        "b_final": biasf,
        "H_trace": ys[idx + 1],
        "hdp_rule": hdp_rule,
        "hdp_rule_registered": True,
    }
    idx += 2
    if record_w_trace:
        result["w_trace_nS"] = ys[idx]
        idx += 1
    if record_v:
        result["V_s_mV"] = ys[idx]
        result["V_d_mV"] = ys[idx + 1]
        result["I_ax_solved_pA"] = ys[idx + 2]
        result["I_ax_raw_pA"] = ys[idx + 3]
        result["I_ax_active_pA"] = ys[idx + 4]
        result["I_reset_pA"] = ys[idx + 5]
    return result


class _AdEx2CompHDPScanConfig(NamedTuple):
    """Hashable static configuration for :func:`_run_adex2comp_hdp_scan`."""

    N: int
    R_eff: int
    L: int
    M: int
    E: int
    n_steps: int
    dt_ms: float
    step_order: str
    ext_comp: int
    record_v: bool
    record_w_trace: bool
    has_ext: bool
    d_ext: int
    rec_ext: int
    ext_lam_mode: str
    use_b: bool
    has_plastic_mask: bool
    unroll: int
    dtype: Any
    hdp_rule: str
    descriptor_ref: Any
    rule_step_ref: Any
    rule_params_spec: Any


class _AdEx2CompHDPScanConsts(NamedTuple):
    """Explicit traced array inputs for :func:`_run_adex2comp_hdp_scan` (never closed over)."""

    param_arrays: tuple[jax.Array, ...]
    comp_is_dend_j: jax.Array
    decay_j: jax.Array
    rev_j: jax.Array
    Is_const: jax.Array
    Id_const: jax.Array
    pre_j: jax.Array
    post_j: jax.Array
    seg_j: jax.Array
    lag_j: jax.Array
    targets_j: jax.Array | None
    w_ext_j: jax.Array | None
    rev_ext_j: jax.Array | None
    lam_f: jax.Array | None
    lam_1d: jax.Array | None
    lam_2d: jax.Array | None
    rule_base: Any
    plastic_edge: jax.Array | None
    rule_params_arrays: tuple[Any, ...]


@functools.partial(jax.jit, static_argnums=(0,))
def _run_adex2comp_hdp_scan(
    cfg: _AdEx2CompHDPScanConfig,
    consts: _AdEx2CompHDPScanConsts,
    carry0,
    inputs,
):
    """Module-level jitted scan kernel for :func:`simulate_adex2comp_hdp_registered`.

    Every array input arrives through ``consts``, ``carry0``, or ``inputs``, and every
    control-flow/shape choice plus rule identity lives in the hashable ``cfg``, so
    repeated calls hit JAX's in-memory compilation cache without closing over or
    retaining stale runtime arrays.
    """
    from ._hdp_family_kernel import apply_registered_rule_update
    from .emitters_adex import _thaw_rule_params

    N = cfg.N
    R_eff = cfg.R_eff
    L = cfg.L
    M = cfg.M
    E = cfg.E
    dt_f = cfg.dt_ms
    step_order = cfg.step_order
    ext_comp = cfg.ext_comp
    has_ext = cfg.has_ext
    d_ext = cfg.d_ext
    rec_ext = cfg.rec_ext
    dtype = cfg.dtype
    p2 = AdEx2CompParams(*consts.param_arrays, labels=())
    descriptor = cfg.descriptor_ref.obj
    rule_step = cfg.rule_step_ref.obj
    rule_params = _thaw_rule_params(cfg.rule_params_spec, consts.rule_params_arrays)
    dt_arr = jnp.asarray(dt_f, dtype=dtype)
    u_zero = jnp.zeros((N,), dtype)
    plastic_edge = consts.plastic_edge if cfg.has_plastic_mask else None

    def body_hdp(carry, step_inputs):
        Vs, Vd, w, ref, g, g_ext, ring, ering, t, rkey, H, wmag, aux, bias, prev_spk = carry
        Is_t, Id_t = step_inputs
        Is_t = consts.Is_const if Is_t is None else Is_t
        Id_t = consts.Id_const if Id_t is None else Id_t

        if has_ext:
            rkey, ks = jax.random.split(rkey)
        if E:
            arrived = ring[(t - consts.lag_j) % L, consts.pre_j]
            arrived_f = arrived.astype(dtype)
            added = jax.ops.segment_sum(
                wmag * arrived_f, consts.seg_j, num_segments=N * R_eff
            ).reshape(N, R_eff)
        else:
            arrived_f = jnp.zeros((0,), dtype)
            added = jnp.zeros((N, R_eff), dtype)
        g = g * consts.decay_j[None, :] + added
        if has_ext:
            assert consts.targets_j is not None and consts.w_ext_j is not None
            assert consts.rev_ext_j is not None
            earr = ering[(t - d_ext) % L]
            g_ext = g_ext * consts.decay_j[rec_ext]
            g_ext = g_ext.at[consts.targets_j].add(consts.w_ext_j * earr.astype(dtype))
            rev_ext: Any = consts.rev_ext_j
        else:
            rev_ext = 0.0

        I_bias = (p2.Cs_pF.astype(dtype) * bias) if cfg.use_b else None
        (Vs_n, Vd_n, w_n, ref_n), spk, diag = adex2comp_step(
            (Vs, Vd, w, ref),
            g,
            consts.rev_j,
            consts.comp_is_dend_j,
            Is_t,
            Id_t,
            p2,
            None,
            None,
            dt_f,
            step_order,
            g_ext_nS=g_ext if has_ext else None,
            rev_ext_mV=rev_ext,
            ext_comp=ext_comp,
            I_bias_s_pA=I_bias,
        )
        spk_f = spk.astype(dtype)
        H_next, wmag_next, aux_next, b_next = apply_registered_rule_update(
            descriptor=descriptor,
            rule_step=rule_step,
            H=H,
            aux=aux,
            bias=bias,
            v=Vs_n,
            u=u_zero,
            spikes=spk_f,
            prev_spikes=prev_spk,
            syn_state=wmag * arrived_f,
            w=wmag,
            pre=consts.pre_j,
            post=consts.post_j,
            exc_mask=None,
            dt=dt_arr,
            n_neurons=N,
            rule_params=rule_params,
            key=jax.random.fold_in(consts.rule_base, t),
            pre_sp=arrived_f,
            rule_name=cfg.hdp_rule,
            plasticity_mask=plastic_edge,
            dt_ms=dt_f,
        )
        ring = ring.at[t % L].set(spk)
        if has_ext:
            if cfg.ext_lam_mode == "scalar":
                assert consts.lam_f is not None
                lam_t = consts.lam_f
            elif cfg.ext_lam_mode == "1d":
                assert consts.lam_1d is not None
                lam_t = consts.lam_1d[t]
            else:
                assert consts.lam_2d is not None
                lam_t = consts.lam_2d[t]
            extc = jax.random.poisson(ks, lam_t, shape=(M,)).astype(jnp.int32)
            ering = ering.at[t % L].set(extc)

        outs: list[jax.Array] = [spk, H_next]
        if cfg.record_w_trace:
            outs.append(wmag_next)
        if cfg.record_v:
            outs.extend([
                Vs_n,
                Vd_n,
                diag["I_ax_solved"],
                diag["I_ax_raw"],
                diag["I_ax_active"],
                diag["I_reset_pA"],
            ])
        carry_out = (
            Vs_n, Vd_n, w_n, ref_n, g, g_ext, ring, ering, t + 1, rkey,
            H_next, wmag_next, aux_next, b_next, spk_f,
        )
        return carry_out, tuple(outs)

    return jax.lax.scan(body_hdp, carry0, inputs, length=cfg.n_steps, unroll=cfg.unroll)

