"""AdEx network kernel: conductance synapses and a per-edge delay ring.

Reference: Tahvili, Vinck, di Volo, PLoS Comput Biol 2026 (DOI 10.1371/journal.pcbi.1014378),
Methods Eqs. 15-18 and Tables 1-2. ``adex_step`` mirrors the CAMINOS etude's ``adex_step``
(``artifacts/etudes/papers/caminos/caminos_jax.py``, reference branch ``l2-caminos``); the cell table
mirrors ``PORT_SPEC.md`` Table 1. Nothing is imported from the etude.

Units are jaxfne's: mV, ms, pF, nS, pA (nS * mV = pA; pA / pF = mV / ms).

Function-level only. Configuration, construct and simulate wiring is not here.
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

from .validation import _asarray_fixed, _holds_tracer, _is_traced

_STEP_ORDERS = ("default", "brian2")
_DECAYS = ("exp", "euler")
# State keys `simulate_adex` writes under `return_state=True` and reads back under `state=...`.
_ADEX_STATE_KEYS = (
    "V_mV", "w_pA", "ref_steps", "g_nS", "delay_ring", "ext_ring", "step",
    "ext_key", "n_neurons", "n_receptors", "ring_length", "n_ext_targets",
)
# State keys `simulate_adex_hdp_registered` writes under `return_state=True`
# and reads back under `state=...`.
_HDP_STATE_KEYS = (
    "V_mV", "w_pA", "ref_steps", "g_nS", "delay_ring", "ext_ring", "step",
    "ext_key", "hdp_key", "H", "W_nS", "aux", "bias", "prev_spikes",
    "n_neurons", "n_edges", "n_receptors", "ring_length", "n_ext_targets",
)
# Same clip as the reference: the spike threshold binds at an argument of 5.
_EXP_ARG_MAX = 20.0

# Tahvili, Vinck, di Volo 2026, PLoS Comput Biol, Table 1 (values as in PORT_SPEC.md).
ADEX_CELL_TYPE_DEFAULTS: dict[str, dict[str, float]] = {
    "E": {
        "C_pF": 200.0, "gL_nS": 10.0, "EL_mV": -65.0, "VT_mV": -50.0, "Delta_mV": 2.0,
        "Vreset_mV": -65.0, "tauw_ms": 500.0, "a_nS": 4.0, "b_pA": 50.0, "Tref_ms": 5.0,
    },
    "PV": {
        "C_pF": 200.0, "gL_nS": 10.0, "EL_mV": -65.0, "VT_mV": -50.0, "Delta_mV": 0.5,
        "Vreset_mV": -65.0, "tauw_ms": 500.0, "a_nS": 0.0, "b_pA": 0.0, "Tref_ms": 5.0,
    },
    "SOM": {
        "C_pF": 200.0, "gL_nS": 10.0, "EL_mV": -55.0, "VT_mV": -50.0, "Delta_mV": 2.0,
        "Vreset_mV": -65.0, "tauw_ms": 500.0, "a_nS": 4.0, "b_pA": 80.0, "Tref_ms": 5.0,
    },
    # Passive & threshold values from Pronneke et al. (2015), Cereb. Cortex 25(12):4854-4868,
    # doi:10.1093/cercor/bhv202, Table 1 L2/3 VIP (R_in=404.7 MOhm -> gL=2.47 nS, tau_m=21.4 ms
    # -> C=52.9 pF, RMP=-66.3 mV, V_thresh=-38.2 mV); AdEx slope/adaptation conventions adapted
    # from Tahvili, Vinck & di Volo (2026) Table 1 for mild-adapting VIP interneurons.
    "VIP": {
        "C_pF": 52.9, "gL_nS": 2.47, "EL_mV": -66.3, "VT_mV": -38.2, "Delta_mV": 2.0,
        "Vreset_mV": -66.3, "tauw_ms": 500.0, "a_nS": 0.0, "b_pA": 20.0, "Tref_ms": 5.0,
    },
}

_PARAM_FIELDS = (
    "C_pF", "gL_nS", "EL_mV", "VT_mV", "Delta_mV", "Vreset_mV", "tauw_ms", "a_nS", "b_pA", "Tref_ms",
    "Vpeak_mV",
)


class AdExParams(NamedTuple):
    """Per-neuron AdEx parameters: float arrays of shape [N], jaxfne units."""

    C_pF: jax.Array
    gL_nS: jax.Array
    EL_mV: jax.Array
    VT_mV: jax.Array
    Delta_mV: jax.Array
    Vreset_mV: jax.Array
    tauw_ms: jax.Array
    a_nS: jax.Array
    b_pA: jax.Array
    Tref_ms: jax.Array
    Vpeak_mV: jax.Array
    labels: tuple[str, ...]


def make_adex_params(
    labels: Sequence[str],
    overrides: Mapping[str, Mapping[str, float]] | None = None,
) -> AdExParams:
    """Build :class:`AdExParams` for one cell type per neuron.

    Defaults: ``E``, ``PV``, ``SOM`` from Tahvili, Vinck & di Volo (2026), Table 1,
    doi:10.1371/journal.pcbi.1014378; ``VIP`` passive/threshold values from
    Pronneke et al. (2015), Table 1, doi:10.1093/cercor/bhv202.

    ``overrides`` maps a cell type to a dict of field overrides (field names as in
    :class:`AdExParams`). Unknown cell types, unknown fields, and overrides for a cell
    type absent from ``labels`` raise ``ValueError``.

    ``Vpeak_mV`` is the per-type spike-detection threshold (NaN = absent = the
    reference ``VT + 5 * Delta``). An explicit value must be finite and above
    that type's ``EL`` (bools refused, never coerced); absent, every entry is
    NaN and the kernel runs the reference threshold bit-identically.

    Every override must also keep the kernel integrable: ``C_pF``, ``gL_nS``
    and ``tauw_ms`` above 0, ``Tref_ms`` and ``Delta_mV`` at or above 0
    (``Delta_mV`` 0 runs the conductance-LIF limit). An ``EL_mV`` above
    ``VT_mV`` is a valid tonically firing regime and is realized.
    """
    labels = tuple(str(lab) for lab in labels)
    for lab in labels:
        if lab not in ADEX_CELL_TYPE_DEFAULTS:
            raise ValueError(
                f"unknown AdEx cell type {lab!r}; expected one of {sorted(ADEX_CELL_TYPE_DEFAULTS)}"
            )
    overrides = {} if overrides is None else overrides
    for ctype, fields in overrides.items():
        if ctype not in ADEX_CELL_TYPE_DEFAULTS:
            raise ValueError(
                f"overrides name unknown AdEx cell type {ctype!r}; "
                f"expected one of {sorted(ADEX_CELL_TYPE_DEFAULTS)}"
            )
        if ctype not in labels:
            raise ValueError(f"overrides name cell type {ctype!r}, which is not in labels {labels}")
        for field in fields:
            if field not in _PARAM_FIELDS:
                raise ValueError(
                    f"unknown AdEx parameter field {field!r} for cell type {ctype!r}; "
                    f"expected one of {_PARAM_FIELDS}"
                )
        _check_physical_adex_override(ctype, fields)
        if "Vpeak_mV" in fields:
            _check_vpeak_override(ctype, fields["Vpeak_mV"], overrides.get(ctype, {}))
    columns = {}
    for field in _PARAM_FIELDS:
        if field == "Vpeak_mV":
            values = [
                float(overrides.get(lab, {}).get(field, math.nan)) for lab in labels
            ]
        else:
            values = [
                float(overrides.get(lab, {}).get(field, ADEX_CELL_TYPE_DEFAULTS[lab][field]))
                for lab in labels
            ]
        columns[field] = jnp.asarray(np.asarray(values, dtype=np.float64))
    return AdExParams(labels=labels, **columns)


def _check_vpeak_override(ctype: str, value: Any, type_fields: Mapping[str, float]) -> None:
    """Refuse a non-finite ``Vpeak_mV`` override or one at or below ``EL``.

    ``EL`` is the type's override when one is declared, else its reference
    value; NaN (or any other non-finite value, or a bool) is refused, absence
    is declared by omitting the key, never by an explicit NaN.
    """
    if isinstance(value, bool):
        raise ValueError(
            f"overrides for cell type {ctype!r}: Vpeak_mV must be a finite float "
            f"above EL; got {value!r}"
        )
    try:
        vpeak = float(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"overrides for cell type {ctype!r}: Vpeak_mV must be a finite float "
            f"above EL; got {value!r}"
        )
    if not math.isfinite(vpeak):
        raise ValueError(
            f"overrides for cell type {ctype!r}: Vpeak_mV must be a finite float "
            f"above EL; got {value!r}"
        )
    el_raw = type_fields.get("EL_mV", ADEX_CELL_TYPE_DEFAULTS[ctype]["EL_mV"])
    if isinstance(el_raw, (bool, np.bool_)):
        raise ValueError(
            f"overrides for cell type {ctype!r}: Vpeak_mV={vpeak} cannot be checked "
            f"against a non-real EL_mV={el_raw!r}"
        )
    try:
        el = float(el_raw)
    except (TypeError, ValueError):
        raise ValueError(
            f"overrides for cell type {ctype!r}: Vpeak_mV={vpeak} cannot be checked "
            f"against a non-real EL_mV={el_raw!r}"
        )
    if not math.isfinite(el) or vpeak <= el:
        raise ValueError(
            f"overrides for cell type {ctype!r}: Vpeak_mV={vpeak} must be above "
            f"EL_mV={el_raw!r}"
        )


def _check_physical_adex_override(ctype: str, type_fields: Mapping[str, float]) -> None:
    """Refuse an override the kernel cannot integrate.

    ``C_pF``, ``gL_nS`` and ``tauw_ms`` take values above 0; ``Tref_ms`` and
    ``Delta_mV`` take values at or above 0 (``Delta_mV`` 0 runs the
    conductance-LIF limit). An ``EL_mV`` above ``VT_mV`` is a valid
    tonically firing regime and is realized. Non-real values are refused
    here as ``ValueError`` (never coerced); finiteness rides the same refusal.
    """
    defaults = ADEX_CELL_TYPE_DEFAULTS[ctype]

    def _resolved(field: str) -> Any:
        raw = type_fields.get(field, defaults[field])
        if isinstance(raw, bool):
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

    positive = {"C_pF": "above 0", "gL_nS": "above 0", "tauw_ms": "above 0"}
    for field, bound in positive.items():
        value = _resolved(field)
        if not value > 0:
            raise ValueError(
                f"overrides for cell type {ctype!r}: {field}={value} must be "
                f"{bound} for the kernel to integrate it"
            )
    nonnegative = {"Tref_ms": "at or above 0", "Delta_mV": "at or above 0"}
    for field, bound in nonnegative.items():
        value = _resolved(field)
        if not value >= 0:
            raise ValueError(
                f"overrides for cell type {ctype!r}: {field}={value} must be "
                f"{bound} for the kernel to integrate it"
            )


def _checked_state_step(step):
    """Return ``step`` when it is a traced value or a concrete integer >= 0, else raise ``ValueError``.

    A concrete value is a Python or NumPy integer, or a 0-d integer array (``bool`` is refused).
    """
    if _is_traced(step):
        return step
    if isinstance(step, (jax.Array, np.ndarray)):
        if step.ndim != 0 or not jnp.issubdtype(step.dtype, jnp.integer):
            raise ValueError(f"state['step'] must be an int step counter; got {step!r}")
        value = int(step)
    elif isinstance(step, bool) or not isinstance(step, (int, np.integer)):
        raise ValueError(f"state['step'] must be an int step counter; got {step!r}")
    else:
        value = int(step)
    if value < 0:
        raise ValueError(f"state['step'] must be >= 0; got {value}")
    return step


def adex_step(
    state,
    I_pA,
    params: AdExParams,
    dt_ms: float,
    step_order: str = "default",
    *,
    integrator: str = "euler",
    substep_events: bool = False,
    return_crossing_dt: bool = False,
):
    """One step of the AdEx equations for a vector of cells.

    Cell model: Brette & Gerstner (2005), doi:10.1152/jn.00686.2005; the refractory
    clamp and the spike threshold ``VT + 5 * Delta`` follow Tahvili et al. (2026).

    Default (``integrator="euler"``, ``substep_events=False``) preserves bit-exact
    explicit-Euler grid compatibility. Opt-in modes:
    - ``integrator="exp"``: exact closed-form 2x2 exponential propagation of the
      linear ``(V, w)`` subsystem (``exp_current`` held across step) and exact 1D
      exponential decay of ``w`` during refractory periods.
    - ``substep_events=True``: computes linear threshold-crossing offset
      ``delta_ms = dt_ms * (v_thr - V) / (v_cand - V)``, resets at ``t + delta_ms``
      (applying ``b_pA`` to ``w`` at crossing), and propagates the remaining
      ``dt_ms - delta_ms`` with the selected ``integrator`` (including
      ``exp_current`` at ``Vreset_mV``). The crossing time is sub-step; the refractory
      period stays a whole number of steps (``round(Tref_ms / dt_ms)``), counted from the
      next step, so the next spike comes about one step late, up to one and a half. A cell with
      ``0 < Tref_ms < dt_ms`` would stay clamped for the rest of its step and lose most of
      its free evolution, so ``substep_events=True`` refuses it with ``ValueError``. The
      check compares every cell against ``dt_ms`` (a scalar, or an array that broadcasts
      against the cells) with a relative margin of 1e-6 for float32 rounding; a traced
      ``Tref_ms`` or ``dt_ms`` passes unchecked.
    """
    if step_order not in _STEP_ORDERS:
        raise ValueError(f"step_order must be 'default' or 'brian2', got {step_order!r}")
    if substep_events and not (_is_traced(params.Tref_ms) or _is_traced(dt_ms)):
        _tref = np.asarray(params.Tref_ms, dtype=np.float64)
        _dt = np.asarray(dt_ms, dtype=np.float64)
        # The margin covers float32 rounding: float32(0.7) is just below 0.7.
        if bool(np.any((_tref > 0.0) & (_tref < _dt * (1.0 - 1e-6)))):
            raise ValueError(
                "adex_step: substep_events=True needs Tref_ms == 0 or Tref_ms >= dt_ms for every cell; "
                f"got Tref_ms in (0, dt_ms={dt_ms}): the cell would stay clamped for the rest "
                "of its step. Use a smaller dt_ms or substep_events=False"
            )
    if integrator not in _DECAYS:
        raise ValueError(f"integrator must be 'euler' or 'exp', got {integrator!r}")
    V, w, ref = state
    p = params
    v_thr = jnp.where(
        jnp.isnan(p.Vpeak_mV), p.VT_mV + 5.0 * p.Delta_mV, p.Vpeak_mV
    )
    # LIF limit: Delta == 0 zeroes the exponential current exactly. The safe
    # denominator keeps the quotient finite under jit; the where() below then
    # selects the exact limit per cell, so mixed populations step each cell
    # under its own model.
    is_lif = p.Delta_mV == 0.0
    safe_delta = jnp.where(is_lif, jnp.ones_like(p.Delta_mV), p.Delta_mV)
    arg = jnp.minimum((V - p.VT_mV) / safe_delta, _EXP_ARG_MAX)
    exp_current = jnp.where(
        is_lif, jnp.zeros_like(arg), p.gL_nS * p.Delta_mV * jnp.exp(arg)
    )
    if integrator == "exp":
        from ._exp_integrators import expm_2x2_step

        inv_c = 1.0 / p.C_pF
        inv_tw = 1.0 / p.tauw_ms
        v_cand, w_act = expm_2x2_step(
            -p.gL_nS * inv_c,
            -inv_c,
            p.a_nS * inv_tw,
            -inv_tw,
            (p.gL_nS * p.EL_mV + exp_current + I_pA) * inv_c,
            -p.a_nS * p.EL_mV * inv_tw,
            V,
            w,
            dt_ms,
        )
        decay_w = jnp.exp(-dt_ms * inv_tw)
        w_ss = p.a_nS * (p.Vreset_mV - p.EL_mV)
        w_ref = w_ss + (w - w_ss) * decay_w
    else:
        dV = (
            p.gL_nS * (p.EL_mV - V)
            + exp_current
            - w
            + I_pA
        ) / p.C_pF * dt_ms
        dw_act = (p.a_nS * (V - p.EL_mV) - w) / p.tauw_ms * dt_ms
        dw_ref = (p.a_nS * (p.Vreset_mV - p.EL_mV) - w) / p.tauw_ms * dt_ms
        v_cand = V + dV
        w_act = w + dw_act
        w_ref = w + dw_ref

    n_ref = jnp.round(p.Tref_ms / dt_ms).astype(jnp.int32)
    if step_order == "brian2":
        n_ref = n_ref - jnp.int32(1)
    active = ref <= 0
    spk = active & (v_cand >= v_thr)
    dv_cross = v_cand - V
    safe_dv = jnp.where(dv_cross > 1e-12, dv_cross, jnp.ones_like(dv_cross))
    delta_ms = jnp.where(
        spk,
        jnp.clip(dt_ms * (v_thr - V) / safe_dv, 0.0, dt_ms),
        jnp.full_like(v_cand, dt_ms),
    )
    if substep_events:
        # 1. Propagate (V, w) to crossing time delta_ms and apply adaptation jump b_pA at crossing
        rem_dt = jnp.where(spk, jnp.maximum(dt_ms - delta_ms, 0.0), jnp.zeros_like(delta_ms))
        no_ref = p.Tref_ms <= 0.0
        arg_reset = jnp.minimum((p.Vreset_mV - p.VT_mV) / safe_delta, _EXP_ARG_MAX)
        exp_curr_reset = jnp.where(
            is_lif, jnp.zeros_like(arg_reset), p.gL_nS * p.Delta_mV * jnp.exp(arg_reset)
        )
        if integrator == "exp":
            from ._exp_integrators import expm_2x2_step

            inv_c = 1.0 / p.C_pF
            inv_tw = 1.0 / p.tauw_ms
            _, w_at_spike = expm_2x2_step(
                -p.gL_nS * inv_c,
                -inv_c,
                p.a_nS * inv_tw,
                -inv_tw,
                (p.gL_nS * p.EL_mV + exp_current + I_pA) * inv_c,
                -p.a_nS * p.EL_mV * inv_tw,
                V,
                w,
                delta_ms,
            )
            w_reset = w_at_spike + p.b_pA
            v_post_free, w_post_free = expm_2x2_step(
                -p.gL_nS * inv_c,
                -inv_c,
                p.a_nS * inv_tw,
                -inv_tw,
                (p.gL_nS * p.EL_mV + exp_curr_reset + I_pA) * inv_c,
                -p.a_nS * p.EL_mV * inv_tw,
                p.Vreset_mV,
                w_reset,
                rem_dt,
            )
            decay_w_rem = jnp.exp(-rem_dt * inv_tw)
            w_ss = p.a_nS * (p.Vreset_mV - p.EL_mV)
            w_post_ref = w_ss + (w_reset - w_ss) * decay_w_rem
        else:
            frac = delta_ms / dt_ms
            w_at_spike = w + (w_act - w) * frac
            w_reset = w_at_spike + p.b_pA
            dv_post = (
                p.gL_nS * (p.EL_mV - p.Vreset_mV) + exp_curr_reset - w_reset + I_pA
            ) / p.C_pF * rem_dt
            dw_post = (p.a_nS * (p.Vreset_mV - p.EL_mV) - w_reset) / p.tauw_ms * rem_dt
            v_post_free = p.Vreset_mV + dv_post
            w_post_free = w_reset + dw_post
            w_post_ref = w_reset + dw_post
        V_new = jnp.where(
            spk, jnp.where(no_ref, v_post_free, p.Vreset_mV), jnp.where(active, v_cand, p.Vreset_mV)
        )
        w_new = jnp.where(
            spk, jnp.where(no_ref, w_post_free, w_post_ref), jnp.where(active, w_act, w_ref)
        )
    else:
        V_new = jnp.where(spk, p.Vreset_mV, jnp.where(active, v_cand, p.Vreset_mV))
        w_new = jnp.where(active, w_act + jnp.where(spk, p.b_pA, 0.0), w_ref)
    ref_new = jnp.where(spk, n_ref, jnp.maximum(ref - 1, 0))
    if return_crossing_dt:
        return (V_new, w_new, ref_new), spk, delta_ms
    return (V_new, w_new, ref_new), spk


_EDGE_ARGS = (
    "edge_pre", "edge_post", "edge_weight_nS", "edge_receptor", "edge_delay_steps",
)

_EDGE0_ARGS = (
    "edge0_pre", "edge0_post", "edge0_weight_nS", "edge0_receptor",
)

_EXT_ARGS = (
    "ext_targets", "ext_lambda", "ext_weight_nS", "ext_receptor", "ext_delay_steps", "key",
)

# Multi-target external drive (one adex drive list entry per target subset):
# per-target mean counts, weights, receptors and delays, plus one int entry
# size per entry (entries hold contiguous target blocks summing to ``M``).
# ``extm_lambda`` is a scalar (shared by every target), a 1-d ``[M]``
# per-target vector, or a 2-d ``[n_steps, M]`` per-target schedule;
# ``extm_weight_nS`` is a scalar or ``[M]``; ``extm_receptor``/``extm_delay_steps``
# are ``[M]`` integer arrays. ``key`` holds one JAX PRNG key per entry with
# shape ``(n_entries, 2)`` (each entry's mapping-path seed through
# ``jax.random.PRNGKey``); entry ``e`` owns ``extm_entry_sizes[e]`` targets.
_EXTM_ARGS = (
    "extm_targets", "extm_lambda", "extm_weight_nS", "extm_receptor",
    "extm_delay_steps", "extm_entry_sizes", "key",
)


def _check_adex_run_and_params(
    params: AdExParams,
    n_steps: Any,
    dt_ms: Any,
    receptor_reversal_mV: Any,
    receptor_tau_ms: Any,
    decay: str,
) -> tuple[int, float, np.ndarray, np.ndarray]:
    """Validate run scalars, concrete AdExParams fields, and receptor arrays."""
    if isinstance(n_steps, (bool, np.bool_)) or not isinstance(n_steps, (int, np.integer)) or int(n_steps) < 1:
        raise ValueError(f"n_steps must be a positive integer, got {n_steps!r}")
    if isinstance(dt_ms, (bool, np.bool_)):
        raise ValueError(f"dt_ms must be a finite real > 0, got {dt_ms!r}")
    if isinstance(dt_ms, (np.ndarray, jax.Array)):
        _dt_raw = np.asarray(dt_ms)
        if _dt_raw.ndim != 0 or _dt_raw.dtype == np.bool_ or np.issubdtype(_dt_raw.dtype, np.complexfloating):
            raise ValueError(f"dt_ms must be a finite real > 0, got {dt_ms!r}")
    try:
        dt_f = float(dt_ms)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"dt_ms must be a finite real > 0, got {dt_ms!r}") from exc
    if not math.isfinite(dt_f) or not dt_f > 0.0:
        raise ValueError(f"dt_ms must be a finite real > 0, got {dt_ms!r}")

    N = int(jnp.shape(params.C_pF)[0])
    _positive_fields = ("C_pF", "gL_nS", "tauw_ms")
    _nonneg_fields = ("Delta_mV", "Tref_ms")
    for _fname in _PARAM_FIELDS:
        _raw_col = getattr(params, _fname)
        if _holds_tracer(_raw_col):
            continue
        try:
            _col_raw = np.asarray(jax.device_get(_raw_col))
        except (jax.errors.TracerArrayConversionError, jax.errors.ConcretizationTypeError, TypeError, ValueError):
            continue
        if _col_raw.dtype == np.bool_ or np.issubdtype(_col_raw.dtype, np.complexfloating):
            raise ValueError(f"params.{_fname} must hold real numeric values, not {_col_raw.dtype}")
        _col = np.asarray(_col_raw, dtype=np.float64)
        if _col.shape != (N,):
            raise ValueError(f"params.{_fname} must have shape ({N},); got {_col.shape}")
        if _fname == "Vpeak_mV":
            # NaN is the sentinel for "absent" (uses VT + 5 * Delta); reject +/-Inf.
            if bool(np.any(np.isinf(_col))):
                raise ValueError("params.Vpeak_mV must not hold infinite values")
            continue
        if not bool(np.all(np.isfinite(_col))):
            raise ValueError(f"params.{_fname} must be finite with shape ({N},)")
        if _fname in _positive_fields and bool((_col <= 0.0).any()):
            raise ValueError(f"params.{_fname} must be finite and > 0 with shape ({N},)")
        if _fname in _nonneg_fields and bool((_col < 0.0).any()):
            raise ValueError(f"params.{_fname} must be finite and >= 0 with shape ({N},)")

    def _check_receptor_vec(name: str, values: Any, *, positive: bool = False) -> np.ndarray:
        if _holds_tracer(values):
            raise ValueError(f"{name} must be concrete real numeric values")
        raw = np.asarray(values)
        if raw.dtype == np.bool_ or raw.dtype.kind not in ("i", "u", "f"):
            raise ValueError(f"{name} must hold real numeric values, not {raw.dtype}")
        arr = np.asarray(raw, dtype=np.float64).reshape(-1)
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"{name} must hold finite values; got {arr.tolist()}")
        if positive and bool(np.any(arr <= 0.0)):
            raise ValueError(f"{name} must be > 0 for every receptor; got {arr.tolist()}")
        return arr

    rev = _check_receptor_vec("receptor_reversal_mV", receptor_reversal_mV)
    tau = _check_receptor_vec("receptor_tau_ms", receptor_tau_ms, positive=True)
    if N * max(int(tau.size), 1) >= 2**31:
        raise ValueError(f"N * n_receptors must be < 2**31 (int32 segment ids); N = {N}")
    if rev.shape != tau.shape:
        raise ValueError(
            "receptor_reversal_mV and receptor_tau_ms must have the same length; "
            f"got {rev.size} and {tau.size}"
        )
    if decay == "euler" and np.any(tau <= dt_f):
        raise ValueError(
            f"decay='euler' needs receptor_tau_ms > dt_ms ({dt_f}); got {tau.tolist()}"
        )
    return N, dt_f, rev, tau


def _checked_real_array(name: str, value: Any, dtype: Any) -> jax.Array:
    """Convert ``value`` to ``dtype``, rejecting bool/non-real dtypes and non-finite concrete entries."""
    if _holds_tracer(value):
        arr_j = jnp.asarray(value)
        if arr_j.dtype == jnp.bool_ or not (
            jnp.issubdtype(arr_j.dtype, jnp.floating) or jnp.issubdtype(arr_j.dtype, jnp.integer)
        ):
            raise ValueError(f"{name} must hold real numeric values, not {arr_j.dtype}")
        return jnp.asarray(arr_j, dtype)
    raw = np.asarray(value)
    if raw.dtype == np.bool_ or raw.dtype.kind not in ("i", "u", "f"):
        raise ValueError(f"{name} must hold real numeric values, not {raw.dtype}")
    arr_f = np.asarray(raw, dtype=np.float64)
    if not bool(np.all(np.isfinite(arr_f))):
        raise ValueError(f"{name} must hold finite values")
    return jnp.asarray(raw, dtype)


def _nonneg_float(name, value):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite float >= 0; got {value!r}")
    if isinstance(value, (np.ndarray, jax.Array)) and value.dtype == np.bool_:
        raise ValueError(f"{name} must be a finite float >= 0; got {value!r}")
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number; got {value!r}")
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"{name} must be a finite float >= 0; got {value!r}")
    return out


def _checked_lambda(value):
    """Validate ``ext_lambda``: a scalar mean or a per-step schedule array.

    A scalar (or 0-d) value takes the historical path: a finite float >= 0.
    Anything else must be a 1-d (``[n_steps]``) or 2-d (``[n_steps, M]``)
    array of finite values >= 0 (bools refused, never coerced); its shape is
    checked against the run in :func:`simulate_adex` and
    :func:`simulate_adex_hdp_registered`, where ``n_steps`` and ``M`` are
    known. Returns ``("scalar", lam)`` or ``("schedule", array)``.
    """
    raw = np.asarray(value)
    if raw.dtype == np.bool_ or np.issubdtype(raw.dtype, np.complexfloating):
        raise ValueError(
            "ext_lambda must be a finite float >= 0, a 1-d [n_steps] array, or a "
            f"2-d [n_steps, M] array; got {value!r}"
        )
    try:
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "ext_lambda must be a finite float >= 0, a 1-d [n_steps] array, or a "
            f"2-d [n_steps, M] array; got {value!r}"
        ) from exc
    if arr.ndim == 0:
        return ("scalar", _nonneg_float("ext_lambda", value))
    if arr.ndim not in (1, 2):
        raise ValueError(
            "ext_lambda must be a finite float >= 0, a 1-d [n_steps] array, or a "
            f"2-d [n_steps, M] array; got {value!r}"
        )
    if arr.shape[0] == 0 or (arr.ndim == 2 and arr.shape[1] == 0):
        raise ValueError(f"ext_lambda schedule must be non-empty; got shape {arr.shape}")
    if not bool(np.all(np.isfinite(arr))) or bool(np.any(arr < 0.0)):
        raise ValueError("ext_lambda schedule must hold finite values >= 0")
    return ("schedule", arr)


def _check_target_groups(groups, M, n_steps, lam):
    """Validate ``ext_target_groups`` against the drive; return a spec dict, or None."""
    if groups is None:
        return None
    g = np.asarray(groups)
    if g.ndim != 1 or g.shape[0] != M:
        raise ValueError(
            "ext_target_groups must hold one int group per target "
            f"(shape ({M},)); got shape {g.shape}"
        )
    gf = g.astype(np.float64)
    if not np.all(np.isfinite(gf)) or np.any(gf != np.round(gf)) or np.any(gf < 0):
        raise ValueError("ext_target_groups must hold integers >= 0")
    kind, val = lam
    if kind != "schedule" or np.asarray(val).ndim != 2:
        raise ValueError(
            "ext_target_groups needs a 2-d [n_steps, G] ext_lambda schedule "
            f"(one rate per group per step); got {kind}"
        )
    sched = np.asarray(val, dtype=np.float64)
    if sched.shape[0] != n_steps:
        raise ValueError(
            "ext_lambda schedule with per-group rates must have shape "
            f"({n_steps}, G); got {sched.shape}"
        )
    G = int(sched.shape[1])
    gi = gf.astype(np.int64)
    if gi.max() >= G:
        raise ValueError(
            f"ext_target_groups names group {int(gi.max())} but the ext_lambda "
            f"schedule holds {G} groups"
        )
    sizes = [int(np.sum(gi == c)) for c in range(G)]
    if any(s == 0 for s in sizes):
        raise ValueError(
            f"ext_target_groups leaves a group empty (sizes {sizes}): "
            "every group needs at least one target cell"
        )
    order = np.argsort(gi, kind="stable")
    unorder = np.argsort(order, kind="stable")
    return {"G": G, "sizes": sizes, "order": order, "unorder": unorder}


def _check_drive_window(n_steps, t_start_steps, t_stop_steps) -> "tuple[int, int] | None":
    """Validate the kernel's optional drive-window step bounds.

    Both bounds come together or not at all; absent, the drive runs every
    step (the historical path). Present, they must be integers with
    ``0 <= t_start < t_stop <= n_steps``: the schedule carries the scalar
    mean on steps ``[t_start, t_stop)`` and 0 elsewhere, drawn under the same
    key stream, so windowed steps reproduce the scalar run bit-for-bit.
    """
    if t_start_steps is None and t_stop_steps is None:
        return None
    for name, bound in (("ext_t_start_steps", t_start_steps), ("ext_t_stop_steps", t_stop_steps)):
        if (
            isinstance(bound, bool)
            or not isinstance(bound, (int, np.integer))
        ):
            raise ValueError(
                f"{name} must be an int step index or None (with its pair); got {bound!r}"
            )
    t0, t1 = int(t_start_steps), int(t_stop_steps)
    if not (0 <= t0 < t1 <= int(n_steps)):
        raise ValueError(
            f"ext_t_start_steps={t0} and ext_t_stop_steps={t1} must satisfy "
            f"0 <= t_start < t_stop <= n_steps ({int(n_steps)})"
        )
    return (t0, t1)


def _check_external_drive(N, R, given, allow_zero_delay: bool = False):
    """Validate the six external-drive arguments; return a dict, or None when all are absent."""
    missing = [k for k in _EXT_ARGS if given[k] is None]
    if missing and len(missing) < len(_EXT_ARGS):
        raise ValueError(
            "external drive arguments (ext_targets, ext_lambda, ext_weight_nS, ext_receptor, "
            f"ext_delay_steps, key) must be all given or all None; missing {missing}"
        )
    if missing:
        return None
    targets = np.asarray(given["ext_targets"])
    if targets.ndim != 1:
        raise ValueError(f"ext_targets must be one-dimensional, got shape {targets.shape}")
    t64 = targets.astype(np.float64)
    if not np.all(np.isfinite(t64)) or np.any(t64 != np.round(t64)):
        raise ValueError("ext_targets must hold integers")
    t64 = t64.astype(np.int64)
    if t64.size == 0:
        raise ValueError("ext_targets must hold at least one cell index")
    if t64.min() < 0 or t64.max() >= N:
        raise ValueError(
            f"ext_targets must index cells in [0, {N}); got min {t64.min()}, max {t64.max()}"
        )
    if np.unique(t64).size != t64.size:
        raise ValueError(f"ext_targets must hold unique cell indices; got {t64.tolist()}")

    lam = _checked_lambda(given["ext_lambda"])
    weight = _nonneg_float("ext_weight_nS", given["ext_weight_nS"])
    rec = given["ext_receptor"]
    if (
        isinstance(rec, bool)
        or not isinstance(rec, (int, np.integer, float, np.floating))
        or not math.isfinite(float(rec))
        or float(rec) != round(float(rec))
        or int(rec) < 0
        or int(rec) >= R
    ):
        raise ValueError(f"ext_receptor must index receptors in [0, {R}); got {rec!r}")
    delay = given["ext_delay_steps"]
    lo = 0 if allow_zero_delay else 1
    if (
        isinstance(delay, bool)
        or not isinstance(delay, (int, np.integer, float, np.floating))
        or not math.isfinite(float(delay))
        or float(delay) != round(float(delay))
        or int(delay) < lo
    ):
        raise ValueError(f"ext_delay_steps must be an integer >= {lo}; got {delay!r}")
    try:
        key = given["key"]
        jax.random.split(key)
    except Exception:
        raise ValueError(f"key must be a JAX PRNG key; got {given['key']!r}")
    return {
        "targets": t64,
        "lambda": lam,
        "weight": weight,
        "receptor": int(rec),
        "delay": int(delay),
        "key": key,
    }


def _checked_lambda_multi(value, M):
    """Validate ``extm_lambda``: scalar, ``[M]`` or ``[n_steps, M]`` (shape-checked later)."""
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "extm_lambda must be a finite float >= 0, a 1-d [M] array, or a "
            f"2-d [n_steps, M] array; got {value!r}"
        ) from exc
    if arr.ndim == 0:
        return ("scalar", _nonneg_float("extm_lambda", value))
    if np.asarray(value).dtype == np.bool_ or arr.ndim not in (1, 2):
        raise ValueError(
            "extm_lambda must be a finite float >= 0, a 1-d [M] array, or a "
            f"2-d [n_steps, M] array; got {value!r}"
        )
    if arr.ndim == 1 and arr.shape[0] != M:
        raise ValueError(
            f"extm_lambda with per-target rates must have shape ({M},); got {arr.shape}"
        )
    if arr.ndim == 1 and (arr.shape[0] == 0 or not bool(np.all(np.isfinite(arr)))
                           or bool(np.any(arr < 0.0))):
        raise ValueError("extm_lambda vector must hold finite values >= 0")
    if arr.ndim == 2 and (arr.shape[1] != M or arr.shape[0] == 0):
        raise ValueError(
            f"extm_lambda schedule must have shape (n_steps, {M}); got {arr.shape}"
        )
    if not bool(np.all(np.isfinite(arr))) or bool(np.any(arr < 0.0)):
        raise ValueError("extm_lambda schedule must hold finite values >= 0")
    if arr.ndim == 1:
        return ("vector", arr)
    return ("schedule", arr)


def _checked_drive_key_stack(key):
    """One JAX PRNG key per drive entry, stacked with shape ``(n_entries, 2)``.

    A single key is refused (it names no entry count): stack one
    ``jax.random.PRNGKey(seed)`` per entry, in entry order.
    """
    try:
        arr = jnp.asarray(key)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "extm key must hold one JAX PRNG key per entry with shape "
            f"(n_entries, 2); got {key!r}"
        ) from exc
    if arr.shape == (2,):
        raise ValueError(
            "extm key holds one JAX PRNG key per entry with shape (n_entries, 2); "
            "got a single key of shape (2,): stack one key per entry"
        )
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] != 2:
        raise ValueError(
            "extm key must hold one JAX PRNG key per entry with shape "
            f"(n_entries, 2); got shape {tuple(arr.shape)}"
        )
    try:
        jax.vmap(jax.random.split)(arr)
    except Exception as exc:
        raise ValueError(f"extm key must hold valid JAX PRNG keys; got {key!r}") from exc
    return arr


def _check_external_drive_multi(N, R, given):
    """Validate the seven multi-target drive arguments; a dict, or None when all are absent."""
    missing = [k for k in _EXTM_ARGS if given[k] is None]
    if missing and len(missing) < len(_EXTM_ARGS):
        raise ValueError(
            "multi-target drive arguments (extm_targets, extm_lambda, extm_weight_nS, "
            f"extm_receptor, extm_delay_steps, extm_entry_sizes, key) must be all given or all None; missing {missing}"
        )
    if missing:
        return None
    targets = np.asarray(given["extm_targets"])
    if targets.ndim != 1:
        raise ValueError(f"extm_targets must be one-dimensional, got shape {targets.shape}")
    t64 = targets.astype(np.float64)
    if not np.all(np.isfinite(t64)) or np.any(t64 != np.round(t64)):
        raise ValueError("extm_targets must hold integers")
    t64 = t64.astype(np.int64)
    if t64.size == 0:
        raise ValueError("extm_targets must hold at least one cell index")
    if t64.min() < 0 or t64.max() >= N:
        raise ValueError(
            f"extm_targets must index cells in [0, {N}); got min {t64.min()}, max {t64.max()}"
        )
    if np.unique(t64).size != t64.size:
        raise ValueError(f"extm_targets must hold unique cell indices; got {t64.tolist()}")
    M = int(t64.size)
    lam = _checked_lambda_multi(given["extm_lambda"], M)
    w_raw = np.asarray(given["extm_weight_nS"])
    if w_raw.dtype == np.bool_ or np.issubdtype(w_raw.dtype, np.complexfloating):
        raise ValueError(
            f"extm_weight_nS must be a finite float >= 0 or a 1-d [{M}] array; "
            f"got {given['extm_weight_nS']!r}"
        )
    try:
        w_arr = np.asarray(w_raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"extm_weight_nS must be a finite float >= 0 or a 1-d [{M}] array; "
            f"got {given['extm_weight_nS']!r}"
        ) from exc
    if w_arr.ndim == 0:
        if not math.isfinite(float(w_arr)) or float(w_arr) < 0.0:
            raise ValueError(
                f"extm_weight_nS must be a finite float >= 0 or a 1-d [{M}] array; "
                f"got {given['extm_weight_nS']!r}"
            )
        weight: Any = float(w_arr)
    elif w_arr.ndim == 1 and w_arr.shape == (M,) and bool(np.all(np.isfinite(w_arr))) \
            and bool(np.all(w_arr >= 0.0)):
        weight = w_arr
    else:
        raise ValueError(
            f"extm_weight_nS must be a finite float >= 0 or a 1-d [{M}] array; "
            f"got {given['extm_weight_nS']!r}"
        )
    rec = np.asarray(given["extm_receptor"])
    if rec.ndim != 1 or rec.shape != (M,):
        raise ValueError(f"extm_receptor must have shape ({M},); got {rec.shape}")
    recf = rec.astype(np.float64)
    if not np.all(np.isfinite(recf)) or np.any(recf != np.round(recf)) \
            or recf.min() < 0 or recf.max() >= R:
        raise ValueError(f"extm_receptor must index receptors in [0, {R}); got {rec.tolist()}")
    delay = np.asarray(given["extm_delay_steps"])
    if delay.ndim != 1 or delay.shape != (M,):
        raise ValueError(f"extm_delay_steps must have shape ({M},); got {delay.shape}")
    delayf = delay.astype(np.float64)
    if not np.all(np.isfinite(delayf)) or np.any(delayf != np.round(delayf)) \
            or delayf.min() < 1:
        raise ValueError(f"extm_delay_steps must hold integers >= 1; got {delay.tolist()}")
    keys = _checked_drive_key_stack(given["key"])
    n_entries = int(keys.shape[0])
    try:
        sizes_arr = np.asarray(given["extm_entry_sizes"])
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "extm_entry_sizes must hold one int entry size per key row "
            f"(shape ({n_entries},)); got {given['extm_entry_sizes']!r}"
        ) from exc
    if sizes_arr.ndim != 1 or sizes_arr.shape[0] != n_entries:
        raise ValueError(
            "extm_entry_sizes must hold one int entry size per key row "
            f"(shape ({n_entries},)); got shape {sizes_arr.shape}"
        )
    sizesf = sizes_arr.astype(np.float64)
    if not np.all(np.isfinite(sizesf)) or np.any(sizesf != np.round(sizesf)) \
            or sizesf.min() < 1:
        raise ValueError(
            f"extm_entry_sizes must hold integers >= 1; got {sizes_arr.tolist()}"
        )
    sizes = sizes_arr.astype(np.int64)
    if int(sizes.sum()) != M:
        raise ValueError(
            f"extm_entry_sizes sums to {int(sizes.sum())} but extm_targets holds "
            f"{M} cells; entries hold contiguous target blocks covering every target"
        )
    return {
        "targets": t64,
        "lambda": lam,
        "weight": weight,
        "receptor": rec.astype(np.int64),
        "delay": delay.astype(np.int64),
        "keys": keys,
        "entry_sizes": tuple(int(s) for s in sizes),
    }


def _check_edges(N, R, given):
    """Validate the five edge arrays; return numpy arrays, or None when all are absent."""
    missing = [k for k in _EDGE_ARGS if given[k] is None]
    if missing and len(missing) < len(_EDGE_ARGS):
        raise ValueError(f"edge arrays must be all given or all None; missing {missing}")
    if missing:
        return None
    arrs = {}
    weight_is_tracer = _holds_tracer(given["edge_weight_nS"])
    for k in _EDGE_ARGS:
        if k == "edge_weight_nS" and weight_is_tracer:
            w = jnp.asarray(given[k])
            if len(w.shape) != 1:
                raise ValueError(f"{k} must be one-dimensional, got shape {w.shape}")
            if getattr(w, "dtype", None) == np.bool_:
                raise ValueError(f"{k} must hold numeric values, not bool")
            arrs[k] = w
            continue
        a = np.asarray(given[k])
        if a.ndim != 1:
            raise ValueError(f"{k} must be one-dimensional, got shape {a.shape}")
        if a.dtype == np.bool_:
            raise ValueError(f"{k} must hold numeric values, not bool")
        arrs[k] = a
    lengths = {k: a.shape[0] for k, a in arrs.items()}
    if len(set(lengths.values())) > 1:
        raise ValueError(f"edge arrays must have equal lengths; got {lengths}")

    def _ints(name):
        a = arrs[name].astype(np.float64)
        if not np.all(np.isfinite(a)) or np.any(a != np.round(a)):
            raise ValueError(f"{name} must hold integers")
        return a.astype(np.int64)

    pre = _ints("edge_pre")
    post = _ints("edge_post")
    rec = _ints("edge_receptor")
    delay = _ints("edge_delay_steps")
    if pre.size and (pre.min() < 0 or pre.max() >= N):
        raise ValueError(f"edge_pre must index cells in [0, {N}); got min {pre.min()}, max {pre.max()}")
    if post.size and (post.min() < 0 or post.max() >= N):
        raise ValueError(f"edge_post must index cells in [0, {N}); got min {post.min()}, max {post.max()}")
    if delay.size and delay.min() < 1:
        raise ValueError(f"edge_delay_steps must be >= 1; got min {delay.min()}")
    if rec.size and (rec.min() < 0 or rec.max() >= R):
        raise ValueError(f"edge_receptor must index receptors in [0, {R}); got min {rec.min()}, max {rec.max()}")
    if weight_is_tracer:
        weight_out = arrs["edge_weight_nS"]
    else:
        weight_out = arrs["edge_weight_nS"].astype(np.float64)
        if weight_out.size and not bool(np.all(np.isfinite(weight_out))):
            raise ValueError("edge_weight_nS must hold finite values")
    return {
        "pre": pre,
        "post": post,
        "weight": weight_out,
        "receptor": rec,
        "delay": delay,
    }


def _check_zero_delay_edges(N, R, given):
    """Validate the four delay-0 edge arrays; return numpy arrays, or None when all are absent."""
    missing = [k for k in _EDGE0_ARGS if given[k] is None]
    if missing and len(missing) < len(_EDGE0_ARGS):
        raise ValueError(f"delay-0 edge arrays must be all given or all None; missing {missing}")
    if missing:
        return None
    arrs = {}
    weight_is_tracer = _holds_tracer(given["edge0_weight_nS"])
    for k in _EDGE0_ARGS:
        if k == "edge0_weight_nS" and weight_is_tracer:
            w = jnp.asarray(given[k])
            if len(w.shape) != 1:
                raise ValueError(f"{k} must be one-dimensional, got shape {w.shape}")
            if getattr(w, "dtype", None) == np.bool_:
                raise ValueError(f"{k} must hold numeric values, not bool")
            arrs[k] = w
            continue
        a = np.asarray(given[k])
        if a.ndim != 1:
            raise ValueError(f"{k} must be one-dimensional, got shape {a.shape}")
        if a.dtype == np.bool_:
            raise ValueError(f"{k} must hold numeric values, not bool")
        arrs[k] = a
    lengths = {k: a.shape[0] for k, a in arrs.items()}
    if len(set(lengths.values())) > 1:
        raise ValueError(f"delay-0 edge arrays must have equal lengths; got {lengths}")

    def _ints(name):
        a = arrs[name].astype(np.float64)
        if not np.all(np.isfinite(a)) or np.any(a != np.round(a)):
            raise ValueError(f"{name} must hold integers")
        return a.astype(np.int64)

    pre = _ints("edge0_pre")
    post = _ints("edge0_post")
    rec = _ints("edge0_receptor")
    if pre.size and (pre.min() < 0 or pre.max() >= N):
        raise ValueError(f"edge0_pre must index cells in [0, {N}); got min {pre.min()}, max {pre.max()}")
    if post.size and (post.min() < 0 or post.max() >= N):
        raise ValueError(f"edge0_post must index cells in [0, {N}); got min {post.min()}, max {post.max()}")
    if rec.size and (rec.min() < 0 or rec.max() >= R):
        raise ValueError(f"edge0_receptor must index receptors in [0, {R}); got min {rec.min()}, max {rec.max()}")
    if weight_is_tracer:
        weight = arrs["edge0_weight_nS"]
    else:
        weight = arrs["edge0_weight_nS"].astype(np.float64)
        if weight.size and not bool(np.all(np.isfinite(weight))):
            raise ValueError("edge0_weight_nS must hold finite values")
    return {
        "pre": pre,
        "post": post,
        "weight": weight,
        "receptor": rec,
    }


EDGE_DELIVERIES = ("all_edges", "event")
_EVENT_TIER_GROWTH = 8


class _EventDeliveryArrays(NamedTuple):
    """Device arrays backing event-driven delayed-edge delivery (no closures)."""

    src_d: jax.Array
    seg_d: jax.Array
    w_d: jax.Array
    gm_d: jax.Array | None
    seg_c: jax.Array
    w_c: jax.Array
    gm_c: jax.Array | None
    start_c: jax.Array
    deg_c: jax.Array
    off: jax.Array
    caps_j: jax.Array


class _EventDeliverySpec(NamedTuple):
    """Static metadata for :func:`_event_deliver`."""

    caps: tuple[int, ...]
    n_src: int
    E: int
    n_out: int
    dtype: Any


def _event_deliver(
    arrays: _EventDeliveryArrays,
    spec: _EventDeliverySpec,
    active: jax.Array,
    g_t: jax.Array | None = None,
) -> jax.Array:
    """Apply event-driven delivery using explicit array and static spec arguments."""
    one = jnp.asarray(1.0, spec.dtype)

    def _all_edges(act, gain):
        w = arrays.w_d if arrays.gm_d is None else arrays.w_d * jnp.where(arrays.gm_d, gain, one)
        return jax.ops.segment_sum(
            jnp.where(act[arrays.src_d], w, 0.0), arrays.seg_d, num_segments=spec.n_out
        )

    if not spec.caps:
        return _all_edges(active, g_t)

    def _tier(cap):
        def run(act, gain):
            ids = jnp.nonzero(act, size=cap, fill_value=spec.n_src)[0]
            slot = arrays.start_c[ids][:, None] + arrays.off[None, :]
            slot = jnp.where(arrays.off[None, :] < arrays.deg_c[ids][:, None], slot, spec.E).reshape(-1)
            w = arrays.w_c[slot]
            if arrays.gm_c is not None:
                w = w * jnp.where(arrays.gm_c[slot], gain, one)
            return jnp.zeros((spec.n_out,), spec.dtype).at[arrays.seg_c[slot]].add(w, mode="drop")

        return run

    branches = [_tier(c) for c in spec.caps] + [_all_edges]
    n = jnp.sum(active, dtype=jnp.int32)
    return jax.lax.switch(jnp.sum(n > arrays.caps_j, dtype=jnp.int32), branches, active, g_t)


def _event_delivery_core(src, n_src, seg, absw, gain_mask, n_out, dtype):
    """Build explicit ``(arrays, spec, info)`` for event-driven delayed-edge delivery."""
    src = np.asarray(src, dtype=np.int64)
    seg = np.asarray(seg, dtype=np.int64)
    absw_is_tracer = isinstance(absw, jax.core.Tracer)
    if not absw_is_tracer:
        absw = np.asarray(absw, dtype=np.float64)
    E = int(src.size)
    perm = np.argsort(src, kind="stable")
    deg = np.bincount(src, minlength=n_src)
    start = np.zeros(n_src + 1, np.int64)
    np.cumsum(deg, out=start[1:])
    D = int(deg.max())
    by_seg = np.argsort(seg, kind="stable")
    same = seg[by_seg][1:] == seg[by_seg][:-1]
    src_by_seg = src[by_seg]
    order_exact = bool(np.all(src_by_seg[1:][same] >= src_by_seg[:-1][same]))
    caps: list[int] = []
    k = _EVENT_TIER_GROWTH
    while k < n_src and 2 * k * D <= E:
        caps.append(k)
        k *= _EVENT_TIER_GROWTH

    if absw_is_tracer:
        w_d = jnp.asarray(absw, dtype)
        w_c = jnp.append(w_d[jnp.asarray(perm, jnp.int32)], jnp.asarray(0.0, dtype))
    else:
        w_d = jnp.asarray(absw, dtype)
        w_c = jnp.asarray(np.append(absw[perm], 0.0), dtype)

    arrays = _EventDeliveryArrays(
        src_d=jnp.asarray(src, jnp.int32),
        seg_d=jnp.asarray(seg, jnp.int32),
        w_d=w_d,
        gm_d=None if gain_mask is None else jnp.asarray(gain_mask),
        # CSR arrays with one pad slot at index E: weight 0, target n_out (dropped).
        seg_c=jnp.asarray(np.append(seg[perm], n_out), jnp.int32),
        w_c=w_c,
        gm_c=None if gain_mask is None else jnp.asarray(np.append(np.asarray(gain_mask)[perm], False)),
        start_c=jnp.asarray(start, jnp.int32),  # start_c[n_src] = E: the fill source's slots pad
        deg_c=jnp.asarray(np.append(deg, 0), jnp.int32),
        off=jnp.arange(D, dtype=jnp.int32),
        caps_j=jnp.asarray(caps, jnp.int32),
    )
    spec = _EventDeliverySpec(
        caps=tuple(caps), n_src=int(n_src), E=E, n_out=int(n_out), dtype=dtype
    )
    info = {"tiers": caps, "max_out_degree": D, "n_sources": int(n_src), "order_exact": order_exact}
    return arrays, spec, info


def _event_delivery(src, n_src, seg, absw, gain_mask, n_out, dtype):
    """Per-step synaptic sum over the out-edges of active sources only.

    Edge ``e`` leaves source ``src[e]`` (in ``[0, n_src)``) and lands on flat
    target ``seg[e]`` (in ``[0, n_out)``) with weight ``absw[e]`` (the AdEx kernels pass
    magnitudes, the Izhikevich edge-list kernel its signed weights). Returns
    ``(deliver, info)``; ``deliver(active, g_t)`` equals the all-edges sum
    ``segment_sum(where(active[src], w, 0), seg, n_out)`` with
    ``w = absw * where(gain_mask, g_t, 1)`` (``absw`` when ``gain_mask`` is None).

    Edges are held in CSR order (stable sort by source). A step with ``n``
    active sources runs the smallest capacity tier ``k >= n`` of ``8, 64, 512,
    ...`` (tiers kept while ``k < n_src`` and ``2 k D <= E``, ``D`` the max out-degree):
    it gathers the out-edges of ``k`` sources, padded to ``D``, and
    scatter-adds them, costing ``k D`` instead of ``E``. A step with more
    active sources than the largest tier runs the all-edges sum, so no event is
    dropped. ``lax.switch`` runs one branch per step.

    Summation order: each target gets its terms in (source, edge index) order;
    the all-edges sum adds them in edge index order. ``info["order_exact"]`` is
    True when the two orders agree for every target (along edge index, the
    sources reaching one target never decrease); the sums are then
    bit-identical on CPU, where XLA scatter-adds in update order (unordered
    GPU atomics make neither path deterministic); otherwise they may differ by
    rounding.
    """
    arrays, spec, info = _event_delivery_core(src, n_src, seg, absw, gain_mask, n_out, dtype)

    def deliver(active, g_t=None):
        return _event_deliver(arrays, spec, active, g_t)

    return deliver, info


_SF_KEYS = frozenset({"R", "C", "lag_steps", "q_replay"})


def _validate_source_feedback(
    source_feedback: Any,
    *,
    N: int | None = None,
    n_r: int | None = None,
    n_steps: int | None = None,
    dtype: Any = None,
) -> dict[str, Any]:
    """Validate and normalize ``source_feedback`` for ``simulate_adex``.

    Admits three modes: ``record_only`` (``R``), ``closed_loop`` (``R`` + ``C``),
    or ``replay`` (``C`` + ``q_replay``), with optional ``lag_steps >= 1`` (default 1;
    ``record_only`` accepts only 1). ``R``, ``C`` and ``q_replay`` are real arrays: bool and
    complex dtypes are refused. Equations: :func:`simulate_adex`.
    """
    if not isinstance(source_feedback, Mapping):
        raise ValueError(
            "source_feedback must be a mapping with keys in "
            f"{sorted(_SF_KEYS)}; got {type(source_feedback).__name__}"
        )
    if not source_feedback:
        raise ValueError(
            "source_feedback must not be empty; pass one of "
            "record_only ({R}), closed_loop ({R, C}), or replay ({C, q_replay})"
        )
    unknown = sorted(str(k) for k in source_feedback if k not in _SF_KEYS)
    if unknown:
        raise ValueError(
            f"source_feedback has unknown key(s) {unknown}; "
            f"allowed keys are {sorted(_SF_KEYS)}"
        )

    R_raw = source_feedback.get("R", None)
    C_raw = source_feedback.get("C", None)
    q_raw = source_feedback.get("q_replay", None)
    has_R = R_raw is not None
    has_C = C_raw is not None
    has_q = q_raw is not None
    if has_R and not has_C and not has_q:
        mode = "record_only"
    elif has_R and has_C and not has_q:
        mode = "closed_loop"
    elif not has_R and has_C and has_q:
        mode = "replay"
    else:
        raise ValueError(
            "source_feedback must select exactly one mode: "
            "record_only (R only), closed_loop (R and C), or replay (C and q_replay); "
            f"got R={has_R}, C={has_C}, q_replay={has_q}"
        )

    if "lag_steps" in source_feedback:
        lag_raw = source_feedback["lag_steps"]
        if (
            isinstance(lag_raw, bool)
            or not isinstance(lag_raw, numbers.Integral)
            or int(lag_raw) < 1
        ):
            raise ValueError(
                f"source_feedback['lag_steps'] must be an integer >= 1; got {lag_raw!r}"
            )
        lag_steps = int(lag_raw)
        if mode == "record_only" and lag_steps != 1:
            raise ValueError(
                f"source_feedback['lag_steps']={lag_steps} has no effect in record_only mode "
                "(R only, nothing is fed back); omit it"
            )
    else:
        lag_steps = 1

    def _checked_array(raw: Any, name: str, ndim: int) -> jax.Array:
        if isinstance(raw, bool):
            raise ValueError(f"source_feedback[{name!r}] must be a numeric array, not bool")
        try:
            raw_j = _asarray_fixed(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"source_feedback[{name!r}] must be a numeric array; got {raw!r}"
            ) from exc
        if raw_j.dtype == jnp.bool_:
            raise ValueError(f"source_feedback[{name!r}] must be a numeric array, not bool")
        if jnp.issubdtype(raw_j.dtype, jnp.complexfloating):
            raise ValueError(
                f"source_feedback[{name!r}] must be a real array, not complex ({raw_j.dtype})"
            )
        if dtype is not None:
            try:
                arr_j = _asarray_fixed(raw_j, dtype)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"source_feedback[{name!r}] could not be cast to {dtype}"
                ) from exc
        else:
            arr_j = raw_j
        if arr_j.ndim != ndim:
            raise ValueError(
                f"source_feedback[{name!r}] must have ndim == {ndim}; got shape {arr_j.shape}"
            )
        if not isinstance(arr_j, jax.core.Tracer):
            arr_np = np.asarray(arr_j)
            if not np.issubdtype(arr_np.dtype, np.number):
                raise ValueError(
                    f"source_feedback[{name!r}] must be numeric; got dtype {arr_np.dtype}"
                )
            if not bool(np.all(np.isfinite(arr_np))):
                raise ValueError(f"source_feedback[{name!r}] must hold finite entries")
        return arr_j

    if N is not None and N < 1:
        raise ValueError(f"source_feedback requires N >= 1; got N={N}")

    sf_M: int | None = None
    R_j: jax.Array | None = None
    C_j: jax.Array | None = None
    q_rep_j: jax.Array | None = None

    if has_R:
        R_j = _checked_array(R_raw, "R", 3)
        if int(R_j.shape[0]) < 1 or int(R_j.shape[1]) < 1 or int(R_j.shape[2]) < 1:
            raise ValueError(
                "source_feedback['R'] must have shape (M >= 1, N >= 1, n_r >= 1); "
                f"got {R_j.shape}"
            )
        if N is not None and int(R_j.shape[1]) != int(N):
            raise ValueError(
                f"source_feedback['R'] axis 1 must match N={N}; got shape {R_j.shape}"
            )
        if n_r is not None and (int(n_r) < 1 or int(R_j.shape[2]) != int(n_r)):
            raise ValueError(
                f"source_feedback['R'] axis 2 must match n_r={n_r} (>= 1); got shape {R_j.shape}"
            )
        sf_M = int(R_j.shape[0])

    if has_C:
        C_j = _checked_array(C_raw, "C", 2)
        if int(C_j.shape[0]) < 1 or int(C_j.shape[1]) < 1:
            raise ValueError(
                f"source_feedback['C'] must have shape (N >= 1, M >= 1); got {C_j.shape}"
            )
        if N is not None and int(C_j.shape[0]) != int(N):
            raise ValueError(
                f"source_feedback['C'] axis 0 must match N={N}; got shape {C_j.shape}"
            )
        if R_j is not None and int(C_j.shape[0]) != int(R_j.shape[1]):
            raise ValueError(
                f"source_feedback['C'] N={C_j.shape[0]} does not match R N={R_j.shape[1]}"
            )
        if sf_M is not None and int(C_j.shape[1]) != sf_M:
            raise ValueError(
                f"source_feedback['C'] M={C_j.shape[1]} does not match R M={sf_M}"
            )
        sf_M = int(C_j.shape[1])

    if has_q:
        q_rep_j = _checked_array(q_raw, "q_replay", 2)
        if int(q_rep_j.shape[0]) < 1 or int(q_rep_j.shape[1]) < 1:
            raise ValueError(
                "source_feedback['q_replay'] must have shape (n_steps >= 1, M >= 1); "
                f"got {q_rep_j.shape}"
            )
        if n_steps is not None and int(q_rep_j.shape[0]) != int(n_steps):
            raise ValueError(
                f"source_feedback['q_replay'] axis 0 must match n_steps={n_steps}; "
                f"got shape {q_rep_j.shape}"
            )
        if sf_M is not None and int(q_rep_j.shape[1]) != sf_M:
            raise ValueError(
                f"source_feedback['q_replay'] M={q_rep_j.shape[1]} does not match C M={sf_M}"
            )

    assert sf_M is not None
    return {
        "mode": mode,
        "R": R_j,
        "C": C_j,
        "q_replay": q_rep_j,
        "lag_steps": lag_steps,
        "M": sf_M,
    }


class _AdExScanConfig(NamedTuple):
    """Hashable static configuration for the hoisted ``_run_adex_scan`` kernel."""

    N: int
    R: int
    L: int
    M: int
    E: int
    n_steps: int
    dt_ms: float
    step_order: str
    record_v: bool
    has_zero: bool
    n_rounds: int
    event_spec: _EventDeliverySpec | None
    has_gain: bool
    has_mask: bool
    onset_j: int
    has_rep: bool
    ext_mode: str
    d_ext: int
    rec_ext: int
    grp_G: int
    grp_sizes: tuple[int, ...]
    mentry_sizes: tuple[int, ...]
    mentry_offs: tuple[int, ...]
    window: tuple[int, int] | None
    checkpoint_every: int | None
    sf_mode: str | None
    sf_lag: int
    sf_M: int
    dtype: Any


class _AdExScanConsts(NamedTuple):
    """Explicit traced array inputs for :func:`_run_adex_scan` (never closed over)."""

    param_arrays: tuple[jax.Array, ...]
    decay_j: jax.Array
    rev_j: jax.Array
    I_const: jax.Array
    pre_j: jax.Array
    seg_j: jax.Array
    absw_j: jax.Array
    lag_j: jax.Array
    event_arrays: _EventDeliveryArrays | None
    src_pre_j: jax.Array | None
    src_lag_j: jax.Array | None
    gain_mask_j: jax.Array | None
    gain_sched_j: jax.Array | None
    gain0_j: jax.Array | None
    pre0_j: jax.Array | None
    seg0_j: jax.Array | None
    absw0_j: jax.Array | None
    has_out0_j: jax.Array | None
    mask_j: jax.Array | None
    rep_j: jax.Array | None
    rep_lam_j: jax.Array | None
    rep_base: Any
    targets_j: jax.Array | None
    w_ext_j: jax.Array | None
    lam_f: jax.Array | None
    lam_1d: jax.Array | None
    lam_2d: jax.Array | None
    grp_unorder_j: jax.Array | None
    grp_base: Any
    mt_j: jax.Array | None
    md_j: jax.Array | None
    mr_j: jax.Array | None
    mw_j: jax.Array | None
    mlam_f: jax.Array | None
    mlam_v: jax.Array | None
    mlam_2d: jax.Array | None
    sf_R_j: jax.Array | None
    sf_C_j: jax.Array | None
    sf_D_j: jax.Array | None
    sf_q_rep_j: jax.Array | None


@functools.partial(jax.jit, static_argnums=(0,))
def _run_adex_scan(cfg: _AdExScanConfig, consts: _AdExScanConsts, base_carry0, I_all):
    """Module-level jitted scan kernel for :func:`simulate_adex`.

    Every array input arrives through ``consts``, ``base_carry0``, or ``I_all``, and every
    control-flow/shape choice lives in the hashable ``cfg``, so repeated calls with identical
    structure hit JAX's in-memory compilation cache without closing over or retaining arrays.
    """
    N = cfg.N
    R = cfg.R
    L = cfg.L
    M = cfg.M
    E = cfg.E
    dt_ms = cfg.dt_ms
    step_order = cfg.step_order
    record_v = cfg.record_v
    has_zero = cfg.has_zero
    n_rounds = cfg.n_rounds
    dtype = cfg.dtype
    params = AdExParams(*consts.param_arrays, labels=())
    has_ext = cfg.ext_mode in ("ext", "ext0")
    use_grouped = cfg.grp_G > 0

    def _arrivals(ring, t):
        """Conductance increments ``[N, R]`` from the delayed edges arriving at step ``t``."""
        if not E:
            return jnp.zeros((N, R), dtype)
        if cfg.event_spec is not None:
            assert consts.event_arrays is not None
            assert consts.src_pre_j is not None and consts.src_lag_j is not None
            g_t = None if not cfg.has_gain else consts.gain_sched_j[t]
            return _event_deliver(
                consts.event_arrays,
                cfg.event_spec,
                ring[(t - consts.src_lag_j) % L, consts.src_pre_j],
                g_t,
            ).reshape(N, R)
        arrived = ring[(t - consts.lag_j) % L, consts.pre_j]
        if not cfg.has_gain:
            return jax.ops.segment_sum(
                jnp.where(arrived, consts.absw_j, 0.0), consts.seg_j, num_segments=N * R
            ).reshape(N, R)
        g_t = consts.gain_sched_j[t]
        w_eff = consts.absw_j * jnp.where(consts.gain_mask_j, g_t, jnp.asarray(1.0, dtype))
        return jax.ops.segment_sum(
            jnp.where(arrived, w_eff, 0.0), consts.seg_j, num_segments=N * R
        ).reshape(N, R)

    def _step_conductance_and_adex(V, w, ref, g, I_t, t, rep_po, I_fb):
        """Step 4-5: synaptic current (plus optional ``I_fb`` last) and AdEx update."""
        if not has_zero:
            V_step4 = V
            I_tot = jnp.sum(g * (consts.rev_j[None, :] - V[:, None]), axis=1) + I_t
            if I_fb is not None:
                I_tot = I_tot + I_fb
            (V, w, ref), spk = adex_step((V, w, ref), I_tot, params, dt_ms, step_order)
            n_unres = n_done = None
        else:
            I_tot = jnp.sum(g * (consts.rev_j[None, :] - V[:, None]), axis=1) + I_t
            if I_fb is not None:
                I_tot = I_tot + I_fb
            (V1, w1, ref1), spk0 = adex_step((V, w, ref), I_tot, params, dt_ms, step_order)
            if cfg.has_rep:
                spk0 = jnp.where(consts.rep_j, rep_po, spk0)
            if cfg.has_mask:
                spk0 = spk0 & ~(consts.mask_j & (t >= cfg.onset_j))
            V_pre, w_pre, ref_pre = V, w, ref

            def _fp_cond(fp_carry):
                _, _, _, _, _, prev_new, done = fp_carry
                return (done < n_rounds) & jnp.any(prev_new & consts.has_out0_j)

            def _fp_round(fp_carry):
                spk_acc, Vc, wc, refc, gc, prev_new, done = fp_carry
                if consts.gain0_j is None:
                    add0 = jax.ops.segment_sum(
                        jnp.where(prev_new[consts.pre0_j], consts.absw0_j, 0.0),
                        consts.seg0_j,
                        num_segments=N * R,
                    ).reshape(N, R)
                else:
                    g_t0 = consts.gain_sched_j[t]
                    w0_eff = consts.absw0_j * jnp.where(
                        consts.gain0_j, g_t0, jnp.asarray(1.0, dtype)
                    )
                    add0 = jax.ops.segment_sum(
                        jnp.where(prev_new[consts.pre0_j], w0_eff, 0.0),
                        consts.seg0_j,
                        num_segments=N * R,
                    ).reshape(N, R)
                gc = gc + add0
                I_2 = jnp.sum(gc * (consts.rev_j[None, :] - V_pre[:, None]), axis=1) + I_t
                if I_fb is not None:
                    I_2 = I_2 + I_fb
                (Vn, wn, refn), spkn = adex_step(
                    (V_pre, w_pre, ref_pre), I_2, params, dt_ms, step_order
                )
                if cfg.has_rep:
                    spkn = jnp.where(consts.rep_j, rep_po, spkn)
                if cfg.has_mask:
                    spkn = spkn & ~(consts.mask_j & (t >= cfg.onset_j))
                take = ~spk_acc
                Vc = jnp.where(take, Vn, Vc)
                wc = jnp.where(take, wn, wc)
                refc = jnp.where(take, refn, refc)
                return (spk_acc | spkn, Vc, wc, refc, gc, spkn & ~spk_acc, done + 1)

            spk_acc, V, w, ref, g, _prev, n_done = jax.lax.while_loop(
                _fp_cond, _fp_round, (spk0, V1, w1, ref1, g, spk0, jnp.int32(0))
            )
            spk = spk_acc
            V_step4 = V_pre
            n_unres = jnp.sum(_prev & consts.has_out0_j).astype(jnp.int32)
        if cfg.has_rep:
            spk = jnp.where(consts.rep_j, rep_po, spk)
        if cfg.has_mask:
            spk = spk & ~(consts.mask_j & (t >= cfg.onset_j))
        return V, w, ref, g, spk, V_step4, n_unres, n_done

    def _pack_out(spk, V, n_unres, n_done):
        if has_zero:
            return (spk, V, n_unres, n_done) if record_v else (spk, n_unres, n_done)
        return (spk, V) if record_v else spk

    def _draw_ext(t, ks):
        if use_grouped:
            assert consts.grp_base is not None and consts.grp_unorder_j is not None
            lam_g = consts.lam_2d[t]
            segs = [
                jax.random.poisson(
                    jax.random.fold_in(jax.random.fold_in(consts.grp_base, g), t),
                    lam_g[g],
                    shape=(cfg.grp_sizes[g],),
                )
                for g in range(cfg.grp_G)
            ]
            extc = jnp.concatenate(segs)[consts.grp_unorder_j].astype(jnp.int32)
        elif consts.lam_1d is None and consts.lam_2d is None:
            extc = jax.random.poisson(ks, consts.lam_f, shape=(M,)).astype(jnp.int32)
        elif consts.lam_2d is None:
            extc = jax.random.poisson(ks, consts.lam_1d[t], shape=(M,)).astype(jnp.int32)
        else:
            extc = jax.random.poisson(ks, consts.lam_2d[t], shape=(M,)).astype(jnp.int32)
        if cfg.window is not None:
            t0, t1 = cfg.window
            extc = jnp.where((t >= t0) & (t < t1), extc, jnp.zeros_like(extc))
        return extc

    def _body_impl(carry, I_t, I_fb):
        V, w, ref, g, ring, ering, t, rkey = carry
        if has_ext:
            rkey, ks = jax.random.split(rkey)
        else:
            ks = None
        rep_po = (
            jax.random.poisson(jax.random.fold_in(consts.rep_base, t), consts.rep_lam_j, shape=(N,)) > 0
            if cfg.has_rep
            else None
        )
        I_t = consts.I_const if I_t is None else I_t
        g = g * consts.decay_j[None, :] + _arrivals(ring, t)
        if has_ext:
            earr = ering[(t - cfg.d_ext) % L]
            g = g.at[consts.targets_j, cfg.rec_ext].add(consts.w_ext_j * earr.astype(dtype))
        V, w, ref, g, spk, V_step4, n_unres, n_done = _step_conductance_and_adex(
            V, w, ref, g, I_t, t, rep_po, I_fb
        )
        ring = ring.at[t % L].set(spk)
        if has_ext:
            extc = _draw_ext(t, ks)
            ering = ering.at[t % L].set(extc)
        return (V, w, ref, g, ring, ering, t + 1, rkey), V_step4, g, _pack_out(
            spk, V, n_unres, n_done
        )

    def _body0_impl(carry, I_t, I_fb):
        V, w, ref, g, ring, ering, t, rkey = carry
        rkey, ks = jax.random.split(rkey)
        rep_po = (
            jax.random.poisson(jax.random.fold_in(consts.rep_base, t), consts.rep_lam_j, shape=(N,)) > 0
            if cfg.has_rep
            else None
        )
        I_t = consts.I_const if I_t is None else I_t
        g = g * consts.decay_j[None, :] + _arrivals(ring, t)
        extc = _draw_ext(t, ks)
        g = g.at[consts.targets_j, cfg.rec_ext].add(consts.w_ext_j * extc.astype(dtype))
        V, w, ref, g, spk, V_step4, n_unres, n_done = _step_conductance_and_adex(
            V, w, ref, g, I_t, t, rep_po, I_fb
        )
        ring = ring.at[t % L].set(spk)
        return (V, w, ref, g, ring, ering, t + 1, rkey), V_step4, g, _pack_out(
            spk, V, n_unres, n_done
        )

    def _bodyM_impl(carry, I_t, I_fb):
        V, w, ref, g, ring, ering, t, rkey = carry
        split_all = jax.vmap(jax.random.split)(rkey)
        rep_po = (
            jax.random.poisson(jax.random.fold_in(consts.rep_base, t), consts.rep_lam_j, shape=(N,)) > 0
            if cfg.has_rep
            else None
        )
        rkey, kss = split_all[:, 0], split_all[:, 1]
        I_t = consts.I_const if I_t is None else I_t
        g = g * consts.decay_j[None, :] + _arrivals(ring, t)
        rows_m = (t - consts.md_j) % L
        earr = ering[rows_m, jnp.arange(M)]
        g = g.at[consts.mt_j, consts.mr_j].add(consts.mw_j * earr.astype(dtype))
        V, w, ref, g, spk, V_step4, n_unres, n_done = _step_conductance_and_adex(
            V, w, ref, g, I_t, t, rep_po, I_fb
        )
        ring = ring.at[t % L].set(spk)
        segs = []
        for _e, _size in enumerate(cfg.mentry_sizes):
            _off = cfg.mentry_offs[_e]
            if consts.mlam_f is not None:
                segs.append(
                    jax.random.poisson(kss[_e], consts.mlam_f, shape=(_size,)).astype(jnp.int32)
                )
            elif consts.mlam_v is not None:
                segs.append(jax.random.poisson(kss[_e], consts.mlam_v[_off:_off + _size]))
            else:
                assert consts.mlam_2d is not None
                segs.append(jax.random.poisson(kss[_e], consts.mlam_2d[t, _off:_off + _size]))
        extc = jnp.concatenate(segs).astype(jnp.int32)
        if cfg.window is not None:
            t0, t1 = cfg.window
            extc = jnp.where((t >= t0) & (t < t1), extc, jnp.zeros_like(extc))
        ering = ering.at[t % L].set(extc)
        return (V, w, ref, g, ring, ering, t + 1, rkey), V_step4, g, _pack_out(
            spk, V, n_unres, n_done
        )

    step_impl = (
        _body0_impl if cfg.ext_mode == "ext0"
        else (_bodyM_impl if cfg.ext_mode == "extm" else _body_impl)
    )
    if cfg.sf_mode is None:
        def scan_body(carry, I_t):
            next_carry, _, _, out = step_impl(carry, I_t, None)
            return next_carry, out

        if cfg.checkpoint_every is not None:
            ck = cfg.checkpoint_every
            n_chunks = cfg.n_steps // ck
            I_chunks = (
                None if I_all is None else I_all.reshape((n_chunks, ck, *I_all.shape[1:]))
            )

            @jax.checkpoint
            def _chunk_fn(carry, chunk_I):
                return jax.lax.scan(scan_body, carry, chunk_I, length=ck)

            final_carry, ys_chunks = jax.lax.scan(
                _chunk_fn, base_carry0, I_chunks, length=n_chunks
            )
            ys = jax.tree_util.tree_map(
                lambda a: a.reshape((cfg.n_steps, *a.shape[2:])), ys_chunks
            )
        else:
            final_carry, ys = jax.lax.scan(
                scan_body, base_carry0, I_all, length=cfg.n_steps
            )
        return final_carry, ys, None
    if cfg.sf_mode == "record_only":
        assert consts.sf_R_j is not None

        def scan_body(carry, I_t):
            next_carry, V_step4, g_step4, out = step_impl(carry, I_t, None)
            I_jr = g_step4 * (consts.rev_j[None, :] - V_step4[:, None])
            q_t = jnp.einsum("mnr,nr->m", consts.sf_R_j, I_jr, precision=jax.lax.Precision.HIGHEST)
            return next_carry, (out, q_t)

        final_carry, (ys, q_trace) = jax.lax.scan(
            scan_body, base_carry0, I_all, length=cfg.n_steps
        )
        return final_carry, ys, q_trace
    if cfg.sf_mode == "closed_loop":
        assert consts.sf_R_j is not None and consts.sf_C_j is not None and consts.sf_D_j is not None
        q_ring0 = jnp.zeros((cfg.sf_lag, cfg.sf_M), dtype)
        self_ring0 = jnp.zeros((cfg.sf_lag, N), dtype)

        def scan_body(carry, I_t):
            base_carry, q_ring, self_ring = carry
            t = base_carry[6]
            slot = t % cfg.sf_lag
            I_fb = jnp.matmul(consts.sf_C_j, q_ring[slot], precision=jax.lax.Precision.HIGHEST) - self_ring[slot]
            next_base, V_step4, g_step4, out = step_impl(base_carry, I_t, I_fb)
            I_jr = g_step4 * (consts.rev_j[None, :] - V_step4[:, None])
            q_t = jnp.einsum("mnr,nr->m", consts.sf_R_j, I_jr, precision=jax.lax.Precision.HIGHEST)
            self_t = jnp.sum(consts.sf_D_j * I_jr, axis=1)
            q_ring = q_ring.at[slot].set(q_t)
            self_ring = self_ring.at[slot].set(self_t)
            return (next_base, q_ring, self_ring), (out, q_t)

        (final_carry, _, _), (ys, q_trace) = jax.lax.scan(
            scan_body, (base_carry0, q_ring0, self_ring0), I_all, length=cfg.n_steps
        )
        return final_carry, ys, q_trace
    assert cfg.sf_mode == "replay" and consts.sf_C_j is not None and consts.sf_q_rep_j is not None
    q_ring0 = jnp.zeros((cfg.sf_lag, cfg.sf_M), dtype)

    def scan_body(carry, I_t):
        base_carry, q_ring = carry
        t = base_carry[6]
        slot = t % cfg.sf_lag
        I_fb = jnp.matmul(consts.sf_C_j, q_ring[slot], precision=jax.lax.Precision.HIGHEST)
        next_base, _, _, out = step_impl(base_carry, I_t, I_fb)
        q_ring = q_ring.at[slot].set(consts.sf_q_rep_j[t])
        return (next_base, q_ring), out

    (final_carry, _), ys = jax.lax.scan(
        scan_body, (base_carry0, q_ring0), I_all, length=cfg.n_steps
    )
    return final_carry, ys, consts.sf_q_rep_j


def simulate_adex(
    params: AdExParams,
    *,
    n_steps: int,
    dt_ms: float,
    edge_pre=None,
    edge_post=None,
    edge_weight_nS=None,
    edge_receptor=None,
    edge_delay_steps=None,
    edge0_pre=None,
    edge0_post=None,
    edge0_weight_nS=None,
    edge0_receptor=None,
    intra_step_rounds=None,
    receptor_reversal_mV=(),
    receptor_tau_ms=(),
    decay: str,
    step_order: str = "default",
    I_ext_pA=None,
    V0_mV=None,
    record_v: bool = False,
    ext_targets=None,
    ext_lambda=None,
    ext_weight_nS=None,
    ext_receptor=None,
    ext_delay_steps=None,
    key=None,
    extm_targets=None,
    extm_lambda=None,
    extm_weight_nS=None,
    extm_receptor=None,
    extm_delay_steps=None,
    extm_entry_sizes=None,
    ext_target_groups=None,
    ext_t_start_steps=None,
    ext_t_stop_steps=None,
    spike_out_mask=None,
    spike_out_onset_step=0,
    spike_replace_mask=None,
    spike_replace_lam=None,
    spike_replace_key=None,
    edge_gain_mask=None,
    edge_gain_schedule=None,
    edge0_gain_mask=None,
    edge_delivery: str = "all_edges",
    source_feedback: Mapping[str, Any] | None = None,
    state: Mapping[str, Any] | None = None,
    return_state: bool = False,
    checkpoint_every: int | None = None,
    _scan_cache: dict | None = None,
) -> dict[str, Any]:
    """Simulate conductance-based AdEx cells on a sparse edge list.

    Cells: Brette & Gerstner (2005), doi:10.1152/jn.00686.2005. Network, synapses and
    external drive: Tahvili, Vinck & di Volo (2026), Methods Eqs. 15-18,
    doi:10.1371/journal.pcbi.1014378.

    Each edge ``e`` runs from ``edge_pre[e]`` to ``edge_post[e]`` through receptor
    ``edge_receptor[e]``, with weight ``edge_weight_nS[e]`` and delay ``edge_delay_steps[e]``.
    Negative weights are accepted and ``|w|`` is used; the receptor reversal sets the sign of
    the current.

    Per step ``t``, in order:

    1. the drive key is split once (``rkey, ks = split(rkey)``); with no external drive
       the key stays absent and no draw happens;
    2. arrivals: each edge reads the spike vector of step ``t - d_e`` (``d_e`` plus 1 under
       ``step_order="brian2"``) from a ring of length ``max(d_e)`` (plus 1 for brian2), and
       each external target reads the Poisson count drawn ``d_ext`` steps earlier (plus 1
       under ``step_order="brian2"``) from an int32 ring of the same length, except
       ``ext_delay_steps=0`` (same-step drive): the count for step ``t`` is drawn first
       and joins ``g`` before the current, under the same key stream;
    3. conductance ``g[N, R] = g * decay_r + scatter_add(post, receptor, |w| * arrival)``,
       with ``decay_r = exp(-dt / tau_r)`` for ``decay="exp"`` or ``1 - dt / tau_r`` for
       ``decay="euler"`` (the CAMINOS reference; required, no default, because the two differ
       by 0.951229 vs 0.95 per step at dt 0.1 ms, tau 2 ms); each external target adds
       ``ext_weight_nS * count`` at ``[target, ext_receptor]``, keeping multiplicities;
    4. current ``I = sum_r g[:, r] * (E_r - V) + I_ext[t]``;
    5. :func:`adex_step`;
    6. this step's spikes are written into the ring, and fresh counts
       ``poisson(ks, ext_lambda)`` per target are written into the external ring, so a
       count drawn at step ``t`` acts at step ``t + d_ext`` and the first ``d_ext`` steps
       carry no external drive (under same-step drive nothing is written: the count
       acts at once).

    The external drive is opt-in through six keyword arguments that are all given or all
    None: ``ext_targets`` (int ``[M]`` cell indices, unique, in range), ``ext_lambda``
    (mean count per step per target, >= 0, either a scalar float, or a per-step
    schedule array ``[n_steps]`` (shared by every target) or ``[n_steps, M]`` (per
    target); finite values >= 0, bools refused), ``ext_weight_nS`` (conductance per count, >= 0),
    ``ext_receptor`` (a valid receptor index), ``ext_delay_steps`` (int >= 0; 0 is the
    same-step drive above and is refused under ``step_order="brian2"``; a delay >= 1
    gains 1 under brian2, as for edges), and
    ``key`` (a JAX PRNG key). A scalar
    ``ext_lambda`` takes the historical path bit-identically; a schedule is drawn
    per step (``poisson(ks, lam[t])`` under the same one-split-per-step key
    stream) and validated against ``(n_steps, M)`` here, where both are known.

    ``spike_out_mask`` (bool ``[N]``) with ``spike_out_onset_step`` (int in
    ``[0, n_steps)``) silences the emitted spike of masked cells on steps
    ``t >= spike_out_onset_step``: the mask acts before the same-step fixed
    point, so from the onset on a masked cell never enters a step's spike
    accumulator and its spike reaches neither delay-0 targets, the delay
    ring, nor the recorded spikes, while ``V``, ``w`` and the refractory
    counters keep evolving, after the CAMINOS step-loop mask
    (``artifacts/etudes/papers/caminos/caminos_jax.py`` lines 812, 840-846).
    ``None`` (the default) takes the historical path bit-identically; an onset
    without a mask, a wrong shape or dtype, or an onset outside
    ``[0, n_steps)`` is refused. With ``state=``, the onset is compared with the global step
    count but must lie in ``[0, n_steps)`` of the current call, so an onset in a later block
    cannot be reproduced by block runs.

    ``spike_replace_mask`` (bool ``[N]``) with ``spike_replace_lam`` (float
    ``[N]``, the mean Poisson count per step of each cell, every entry
    finite and >= 0 with 0 outside the mask) and ``spike_replace_key`` (a
    JAX PRNG key) replaces the emitted spike of masked cells by an
    independent per-step draw: ``where(mask, poisson(fold_in(key, t),
    lam_vec) > 0, spk)``. The draw folds the passed key
    per step and never touches the drive ``rkey`` stream, so the default
    draws are unchanged; the replacement acts wherever ``spike_out_mask``
    acts (round 0, fixed-point rounds, final spikes), before silencing, so a
    masked-and-silenced cell stays silent, after the CAMINOS step-loop
    replacement (``artifacts/etudes/papers/caminos/caminos_jax.py`` lines
    833-839). All three are given or all None (``None`` takes the historical
    path bit-identically); an all-False mask leaves the run unchanged
    whatever ``lam_vec`` is.

    ``edge_gain_mask`` (bool ``[E]``) with ``edge_gain_schedule`` (float
    ``[n_steps]``, every entry finite and >= 0) scales the conductance
    weight of masked edges by the per-step factor ``schedule[t]``: each
    masked edge adds ``|w| * schedule[t]`` where it arrives, each unmasked
    edge adds ``|w|``. ``edge0_gain_mask`` (bool ``[E0]``) does the same
    for the delay-0 edges; it is required with the pair when delay-0 edges
    exist and refused when none exist. All given or all None (``None``
    takes the historical path bit-identically); an all-ones schedule is
    bit-exact and an all-False mask leaves the run unchanged whatever the
    schedule is.

    ``ext_target_groups`` (int ``[M]``, one group per target, given with the six
    drive arguments or refused) selects the grouped path: ``ext_lambda`` must
    then be a 2-d ``[n_steps, G]`` per-group schedule, each group non-empty,
    and step ``t`` draws each group ``g`` separately as
    ``poisson(fold_in(fold_in(key, g), t), lam[t, g])`` over its member cells,
    so groups own independent streams while the scalar path above is
    byte-identical.

    The multi-target drive (``extm_targets``, ``extm_lambda``, ``extm_weight_nS``,
    ``extm_receptor``, ``extm_delay_steps``, ``extm_entry_sizes``, ``key``: all
    given or all None, never beside ``ext_*``) carries one Poisson stream per
    entry: ``extm_lambda`` is a scalar, a 1-d ``[M]`` vector, or a 2-d
    ``[n_steps, M]`` schedule; weights are a scalar or ``[M]``; receptors and
    delays (integers >= 1) are ``[M]``. ``extm_entry_sizes`` holds one int size
    per entry (entries hold contiguous target blocks covering every target);
    ``key`` holds one JAX PRNG key per entry with shape ``(n_entries, 2)``.
    Each step splits every entry key once and draws that entry's segment under
    its own stream, so one entry's seed leaves every other entry's counts
    unchanged; target ``m`` reads its count ``delay[m]`` steps later from its
    own ring column and adds ``weight[m] * count`` at ``[target[m],
    receptor[m]]``. The shared window above applies unchanged;
    ``ext_target_groups`` is refused with this path.

    ``ext_t_start_steps``/``ext_t_stop_steps`` (both given or both None) restrict
    the drive to steps ``[t_start, t_stop)``: they must be int step indices with
    ``0 <= t_start < t_stop <= n_steps``. Every step still splits the drive key,
    and the Poisson count is drawn and then zeroed outside the window, so steps
    inside the window reproduce the all-steps drive run bit-for-bit. Given
    without the six drive arguments, they are refused rather than silently
    ignored.

    ``return_state=True`` adds ``state`` to the result: ``V_mV``, ``w_pA``, ``ref_steps``,
    ``g_nS``, ``delay_ring`` (spikes of the last ``ring_length`` steps), ``ext_ring`` (pending
    external counts), ``step`` (a 0-d ``int32`` count of steps run), ``ext_key`` (the drive key as
    it stood after the last step) and the sizes ``n_neurons``, ``n_receptors``, ``ring_length`` and
    ``n_ext_targets``. ``state=`` resumes from such a mapping with the same network and drive
    arguments; the key chain continues from ``state["ext_key"]``, so ``key`` is not used again.
    Run in blocks, the spikes and voltages equal those of one unsegmented run
    (``tests/test_emitters_adex.py``, ``simulate_adex_chunks``). Arrays indexed by step
    (``I_ext_pA`` of shape ``[n_steps, N]``) start at index 0 in every call, so pass each block its own
    slice. ``state`` or ``return_state`` is refused with ``edge_delivery="event"``,
    ``source_feedback``, ``spike_replace_*`` and ``edge_gain_schedule``; ``state`` is also
    refused with ``V0_mV`` (the state holds ``V``), a per-step ``ext_lambda`` schedule (1-d or
    2-d), a 2-d ``extm_lambda`` schedule and an ``ext_t_start_steps`` / ``ext_t_stop_steps``
    window, and when its sizes differ from this network's, when ``step`` is missing or is not
    an integer >= 0 (a traced value passes), when ``ext_key`` is missing, or, with an external
    drive, when ``ext_key`` is neither a PRNG key nor a ``uint32`` array of shape ``(2,)``
    (``(n_entries, 2)`` with the multi-target drive).

    ``checkpoint_every=K`` (None by default) recomputes the scan in blocks of ``K`` steps
    (``jax.checkpoint``) during reverse-mode differentiation, which lowers the memory a gradient
    through a long run needs and leaves the forward result unchanged. ``K`` must be a positive
    divisor of ``n_steps``; it is refused with ``source_feedback`` and with delay-0 edges.

    ``I_ext_pA`` is None, shape ``[N]`` (every step), or ``[n_steps, N]``. ``V0_mV`` is None
    (rest at ``EL``) or shape ``[N]``. ``edge_*`` arrays are all given or all None. Edge
    delays must be integers >= 1.

    The declared intra-step fixed point for zero-delay edges rides the
    ``edge0_*`` arrays (``edge0_pre``, ``edge0_post``, ``edge0_weight_nS``,
    ``edge0_receptor``: all given or all None, same shapes as ``edge_*``
    minus the delay) plus ``intra_step_rounds`` (a positive int R, the cap):
    within one step, round 0 is the step above giving ``spk``; then further
    rounds run while some cell that newly spiked in the last round owns a
    delay-0 out-edge and fewer than R rounds have run. Each such round adds
    the newly spiked cells' delay-0 weights to the post cells' ``g`` for this
    step, and every cell not yet spiked this step is re-stepped from the same
    pre-step ``(V, w, ref)`` with the updated ``g``; spikes are OR-ed, never
    undone. The loop stops at quiescence (a round whose newly spiked cells
    own no delay-0 out-edge adds no conductance, so stopping changes
    nothing); the cap stops it otherwise, and then the run is refused rather
    than returning dropped events. The final ``g`` includes all delay-0
    arrivals of the step, and the final ``spk`` is written to the ring.
    Absent ``edge0_*``/``intra_step_rounds`` (both None) the scan body
    is the step above byte-for-byte; one without the other is refused.

    ``edge_delivery`` selects how step 3 sums the delayed-edge arrivals:
    ``"all_edges"`` (default) reads every edge each step; ``"event"`` sums
    only the out-edges of the (cell, delay) sources that spiked ``delay``
    steps earlier, in capacity tiers with the all-edges sum as the overflow
    tier (:func:`_event_delivery`), and returns ``event_delivery`` (tiers,
    max out-degree, source count, ``order_exact``). With ``order_exact`` True
    the two are bit-identical on CPU; otherwise they may differ in rounding of the
    per-target sum. Delay-0 fixed-point rounds read all ``edge0_*`` edges
    under both.

    ``source_feedback`` (a mapping, default None) records source signals ``q`` and can feed
    them back. Let ``I[n, r](t) = g[n, r](t) * (E_r - V[n](t))`` be the receptor current of
    cell ``n`` in step ``t`` (pA; step 4 above, ``V(t)`` the voltage entering the step, positive
    depolarizes). ``R`` (``[M, N, n_r]``, q-unit per pA) gives ``q[m](t) = sum_{n,r}
    R[m, n, r] * I[n, r](t)``, returned as ``q`` (``[n_steps, M]``, units of ``R`` times pA).
    ``C`` (``[N, M]``, pA per q-unit) returns it: with ``lag_steps = L`` (integer >= 1, default
    1), cell ``n`` gets the extra current ``I_fb[n](t) = sum_m C[n, m] * q[m](t - L) -
    sum_r D[n, r] * I[n, r](t - L)`` (pA, signed, zero for ``t < L``), added to the synaptic
    current of step ``t``, with ``D[n, r] = sum_m C[n, m] * R[m, n, r]``: a cell's own
    contribution is left out. Three modes: ``record_only`` (``R``; ``lag_steps``, when given,
    is 1), ``closed_loop`` (``R`` and ``C``) and ``replay`` (``C`` and ``q_replay``,
    ``[n_steps, M]``: ``I_fb[n](t) = sum_m C[n, m] * q_replay[t - L, m]``; the cell's own
    contribution is included, and ``q`` is returned unchanged). Replaying the ``q`` of a
    closed-loop run therefore reproduces that run only when ``D = 0`` (for one receptor
    ``diag(C R) = 0``). With delay-0 edges, ``q`` uses the conductances after the delay-0
    rounds of the step. ``R``, ``C`` and ``q_replay`` must be real, finite and numeric
    (traced values pass).

    Returns a dict: ``spikes`` (bool ``[n_steps, N]``), ``V_mV`` (``[n_steps, N]``, after each
    step's update, only if ``record_v``: 4.6 GB in float32 at 9500 cells and 120000 steps),
    and the final ``V``, ``w``, ``ref`` and ``g``. With delay-0 edges, also
    ``fixed_point_unresolved`` (int32 ``[n_steps]``: per step, the number of
    cells that newly spiked in the final round and own delay-0 out-edges;
    nonzero only where the cap stopped the loop) and ``fixed_point_rounds``
    (int32 ``[n_steps]``: rounds run after round 0); absent otherwise. A nonzero
    unresolved count anywhere refuses with ``ValueError`` naming the cap, the
    first such step and the total, saying to raise ``intra_step_rounds``;
    nothing partial is returned.
    Implemented with ``jax.lax.scan``; no dense ``N x N`` matrix. dtype follows ``params``.

    Raises ``ValueError`` naming the argument for every refused input.
    """
    if step_order not in _STEP_ORDERS:
        raise ValueError(f"step_order must be 'default' or 'brian2', got {step_order!r}")
    if decay not in _DECAYS:
        raise ValueError(f"decay must be 'exp' or 'euler', got {decay!r}")
    if edge_delivery not in EDGE_DELIVERIES:
        raise ValueError(f"edge_delivery must be one of {EDGE_DELIVERIES}, got {edge_delivery!r}")

    N, dt_ms, rev, tau = _check_adex_run_and_params(
        params, n_steps, dt_ms, receptor_reversal_mV, receptor_tau_ms, decay
    )
    dtype = jnp.asarray(params.C_pF).dtype
    R = int(rev.size)
    if spike_out_mask is None:
        if spike_out_onset_step != 0:
            raise ValueError(
                "spike_out_onset_step without spike_out_mask is not realized: "
                f"got onset {spike_out_onset_step!r} with no mask -- pass both or neither"
            )
        mask_j = None
        onset_j = 0
    else:
        mask_arr = np.asarray(spike_out_mask)
        if mask_arr.dtype != np.bool_:
            raise ValueError(
                "spike_out_mask must be a bool array of shape "
                f"({N},); got dtype {mask_arr.dtype}"
            )
        if mask_arr.shape != (N,):
            raise ValueError(
                "spike_out_mask must be a bool array of shape "
                f"({N},); got shape {mask_arr.shape}"
            )
        if (
            isinstance(spike_out_onset_step, bool)
            or not isinstance(spike_out_onset_step, (int, np.integer))
            or not 0 <= int(spike_out_onset_step) < int(n_steps)
        ):
            raise ValueError(
                "spike_out_onset_step must be an int in [0, n_steps) "
                f"([0, {int(n_steps)})); got {spike_out_onset_step!r}"
            )
        mask_j = jnp.asarray(mask_arr)
        onset_j = int(spike_out_onset_step)
    _rep_given = (
        spike_replace_mask is not None,
        spike_replace_lam is not None,
        spike_replace_key is not None,
    )
    if not any(_rep_given):
        rep_j = None
        rep_lam_j = None
        rep_base = None
    elif not all(_rep_given):
        raise ValueError(
            "spike_replace_mask, spike_replace_lam and spike_replace_key must be "
            "all given or all None; got "
            f"mask={_rep_given[0]}, lam={_rep_given[1]}, key={_rep_given[2]}"
        )
    else:
        rep_arr = np.asarray(spike_replace_mask)
        if rep_arr.dtype != np.bool_:
            raise ValueError(
                "spike_replace_mask must be a bool array of shape "
                f"({N},); got dtype {rep_arr.dtype}"
            )
        if rep_arr.shape != (N,):
            raise ValueError(
                "spike_replace_mask must be a bool array of shape "
                f"({N},); got shape {rep_arr.shape}"
            )
        lam_raw = np.asarray(spike_replace_lam)
        if lam_raw.dtype == np.bool_ or np.issubdtype(lam_raw.dtype, np.complexfloating):
            raise ValueError(
                "spike_replace_lam must hold numeric finite entries, not bool or complex; "
                f"got {spike_replace_lam!r}"
            )
        try:
            lam_arr = np.asarray(lam_raw, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "spike_replace_lam must be a float array of shape "
                f"({N},); got {spike_replace_lam!r}"
            ) from exc
        if lam_arr.shape != (N,):
            raise ValueError(
                "spike_replace_lam must be a float array of shape "
                f"({N},); got shape {lam_arr.shape}"
            )
        if not np.all(np.isfinite(lam_arr)):
            raise ValueError(
                "spike_replace_lam must hold finite entries; "
                f"got {spike_replace_lam!r}"
            )
        if bool(np.any(lam_arr < 0.0)):
            raise ValueError(
                "spike_replace_lam must hold entries >= 0; "
                f"got {spike_replace_lam!r}"
            )
        try:
            jax.random.split(spike_replace_key)
        except Exception:
            raise ValueError(
                f"spike_replace_key must be a JAX PRNG key; got {spike_replace_key!r}"
            )
        rep_j = jnp.asarray(rep_arr)
        rep_lam_j = jnp.asarray(lam_arr)
        rep_base = spike_replace_key

    edges = _check_edges(
        N,
        R,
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
    delay_eff = edges["delay"] + (1 if step_order == "brian2" else 0)
    ext_given = any(v is not None for v in (
        ext_targets, ext_lambda, ext_weight_nS, ext_receptor, ext_delay_steps,
    ))
    extm_given = any(v is not None for v in (
        extm_targets, extm_lambda, extm_weight_nS, extm_receptor, extm_delay_steps,
        extm_entry_sizes,
    ))
    if ext_given and extm_given:
        raise ValueError(
            "ext_* and extm_* drive arguments cannot combine: pass one drive path or neither"
        )
    if ext_given:
        ext = _check_external_drive(
            N,
            R,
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
        extm = None
    elif extm_given or key is not None:
        ext = None
        extm = _check_external_drive_multi(
            N,
            R,
            {
                "extm_targets": extm_targets,
                "extm_lambda": extm_lambda,
                "extm_weight_nS": extm_weight_nS,
                "extm_receptor": extm_receptor,
                "extm_delay_steps": extm_delay_steps,
                "extm_entry_sizes": extm_entry_sizes,
                "key": key,
            },
        )
    else:
        ext = extm = None
    L_edge = int(delay_eff.max()) if E else 0
    use_multi = extm is not None
    if ext is None and extm is None:
        if ext_target_groups is not None:
            raise ValueError(
                "ext_target_groups needs the external drive; got "
                f"{np.asarray(ext_target_groups).tolist()} with no ext_targets -- "
                "pass the six drive arguments with a 2-d [n_steps, G] schedule, or neither"
            )
        if ext_t_start_steps is not None or ext_t_stop_steps is not None:
            raise ValueError(
                "ext_t_start_steps/ext_t_stop_steps need the external drive; got "
                f"{ext_t_start_steps!r}/{ext_t_stop_steps!r} with no ext_targets — "
                "pass the six drive arguments or neither bound"
            )
        L = L_edge if E else 1
        d_ext = 0
        M = 0
        window = None
        grouped = None
    else:
        if use_multi:
            assert extm is not None
            if ext_target_groups is not None:
                raise ValueError(
                    "ext_target_groups needs the single-drive path; the multi-target "
                    "path carries one stream per target already"
                )
            d_j = np.asarray(extm["delay"], dtype=np.int64)
            d_ext_j = d_j + (1 if step_order == "brian2" else 0)
            L = int(max(L_edge, int(d_ext_j.max()), 1))
            M = int(extm["targets"].shape[0])
            window = _check_drive_window(n_steps, ext_t_start_steps, ext_t_stop_steps)
            grouped = None
            d_ext = 0
        else:
            assert ext is not None
            d_ext = int(ext["delay"]) + (1 if step_order == "brian2" else 0)
            L = max(L_edge, d_ext, 1)
            M = int(ext["targets"].shape[0])
            window = _check_drive_window(n_steps, ext_t_start_steps, ext_t_stop_steps)
            grouped = _check_target_groups(ext_target_groups, M, n_steps, ext["lambda"])
            if int(ext["delay"]) == 0 and step_order == "brian2":
                raise ValueError(
                    "ext_delay_steps=0 requests a same-step drive, which step_order='brian2' "
                    "does not realize (it reads every arrival one step later): use a delay >= 1"
                )

    zero = _check_zero_delay_edges(
        N,
        R,
        {
            "edge0_pre": edge0_pre,
            "edge0_post": edge0_post,
            "edge0_weight_nS": edge0_weight_nS,
            "edge0_receptor": edge0_receptor,
        },
    )
    if zero is None and intra_step_rounds is None:
        has_zero = False
        n_rounds = 0
    elif zero is None:
        raise ValueError(
            f"intra_step_rounds={intra_step_rounds!r} needs the delay-0 edge arrays "
            "(edge0_pre, edge0_post, edge0_weight_nS, edge0_receptor); pass both or neither"
        )
    elif intra_step_rounds is None:
        raise ValueError(
            "delay-0 edge arrays (edge0_pre, edge0_post, edge0_weight_nS, edge0_receptor) "
            "need intra_step_rounds; pass both or neither"
        )
    else:
        from .pcl_topology import validate_rounds

        n_rounds = validate_rounds(intra_step_rounds, label="intra_step_rounds")
        has_zero = True

    _gain_given = (
        edge_gain_mask is not None
        or edge_gain_schedule is not None
        or edge0_gain_mask is not None
    )
    if not _gain_given:
        gain_mask_j = None
        gain_sched_j = None
        gain0_j = None
    else:
        if edge_gain_mask is None or edge_gain_schedule is None:
            raise ValueError(
                "edge_gain_mask and edge_gain_schedule must be both given or both None; "
                f"got mask={edge_gain_mask is not None}, schedule={edge_gain_schedule is not None}"
            )
        mask_arr = np.asarray(edge_gain_mask)
        if mask_arr.dtype != np.bool_:
            raise ValueError(
                "edge_gain_mask must be a bool array of shape "
                f"({E},); got dtype {mask_arr.dtype}"
            )
        if mask_arr.shape != (E,):
            raise ValueError(
                "edge_gain_mask must be a bool array of shape "
                f"({E},); got shape {mask_arr.shape}"
            )
        sched_raw = np.asarray(edge_gain_schedule)
        if sched_raw.dtype == np.bool_:
            raise ValueError(
                "edge_gain_schedule must be a float array of shape "
                f"({n_steps},), not bools"
            )
        try:
            sched_arr = np.asarray(edge_gain_schedule, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "edge_gain_schedule must be a float array of shape "
                f"({n_steps},); got {edge_gain_schedule!r}"
            ) from exc
        if sched_arr.shape != (n_steps,):
            raise ValueError(
                "edge_gain_schedule must be a float array of shape "
                f"({n_steps},); got shape {sched_arr.shape}"
            )
        if not np.all(np.isfinite(sched_arr)):
            raise ValueError("edge_gain_schedule must hold finite entries")
        if bool(np.any(sched_arr < 0.0)):
            raise ValueError(
                "edge_gain_schedule must hold entries >= 0; "
                f"got min {float(sched_arr.min())}"
            )
        if has_zero:
            if edge0_gain_mask is None:
                raise ValueError(
                    "edge_gain_mask and edge_gain_schedule need edge0_gain_mask when "
                    "delay-0 edges exist; pass all three or all None"
                )
            mask0_arr = np.asarray(edge0_gain_mask)
            E0 = int(zero["pre"].shape[0]) if zero is not None else 0
            if mask0_arr.dtype != np.bool_:
                raise ValueError(
                    "edge0_gain_mask must be a bool array of shape "
                    f"({E0},); got dtype {mask0_arr.dtype}"
                )
            if mask0_arr.shape != (E0,):
                raise ValueError(
                    "edge0_gain_mask must be a bool array of shape "
                    f"({E0},); got shape {mask0_arr.shape}"
                )
            gain0_j = jnp.asarray(mask0_arr)
        else:
            if edge0_gain_mask is not None:
                raise ValueError(
                    "edge0_gain_mask is not realized with no delay-0 edges; "
                    "pass edge_gain_mask and edge_gain_schedule only, or all None"
                )
            gain0_j = None
        gain_mask_j = jnp.asarray(mask_arr)
        gain_sched_j = jnp.asarray(sched_arr, dtype)

    pre_j = jnp.asarray(edges["pre"], jnp.int32)
    seg_j = jnp.asarray(edges["post"] * R + edges["receptor"], jnp.int32)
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
    event_info = None
    if edge_delivery == "event" and not E:
        event_info = {"tiers": [], "max_out_degree": 0, "n_sources": 0, "order_exact": True}
    elif edge_delivery == "event":
        # One source per distinct (pre, delay) pair, active at step t when its cell
        # spiked delay steps earlier. Pre-major keys keep a pre-sorted edge list
        # in its own per-target order (order_exact).
        src_key, src_of_edge = np.unique(
            edges["pre"].astype(np.int64) * (L + 1) + delay_eff.astype(np.int64), return_inverse=True
        )
        src_pre_j = jnp.asarray(src_key // (L + 1), jnp.int32)
        src_lag_j = jnp.asarray(src_key % (L + 1), jnp.int32)
        event_arrays, event_spec, event_info = _event_delivery_core(
            src_of_edge.reshape(-1), int(src_key.size), edges["post"] * R + edges["receptor"],
            absw_in, None if gain_mask_j is None else np.asarray(gain_mask_j),
            N * R, dtype,
        )

    pre0_j: jax.Array | None = None
    seg0_j: jax.Array | None = None
    absw0_j: jax.Array | None = None
    has_out0_j: jax.Array | None = None
    if has_zero:
        assert zero is not None
        pre0_j = jnp.asarray(zero["pre"], jnp.int32)
        seg0_j = jnp.asarray(zero["post"] * R + zero["receptor"], jnp.int32)
        if isinstance(zero["weight"], jax.core.Tracer):
            absw0_j = jnp.abs(jnp.asarray(zero["weight"], dtype))
        else:
            absw0_j = jnp.asarray(np.abs(zero["weight"]), dtype)
        has_out0_j = jnp.asarray(np.bincount(zero["pre"], minlength=N) > 0)
    decay_r = np.exp(-dt_ms / tau) if decay == "exp" else 1.0 - dt_ms / tau
    decay_j = jnp.asarray(decay_r, dtype)
    rev_j = jnp.asarray(rev, dtype)
    targets_j: jax.Array | None = None
    w_ext_j: jax.Array | None = None
    rec_ext = 0
    lam_f: jax.Array | None = None
    lam_1d: jax.Array | None = None
    lam_2d: jax.Array | None = None
    grp_G = 0
    grp_sizes: tuple[int, ...] = ()
    grp_unorder_j: jax.Array | None = None
    grp_base: Any = None
    if ext is not None:
        targets_j = jnp.asarray(ext["targets"], jnp.int32)
        w_ext_j = jnp.asarray(ext["weight"], dtype)
        rec_ext = int(ext["receptor"])
        lam_kind, lam_val = ext["lambda"]
        if lam_kind == "scalar":
            lam_f = jnp.asarray(float(lam_val), dtype)
        else:
            sched = np.asarray(lam_val, dtype=np.float64)
            if sched.ndim == 1:
                if sched.shape[0] != n_steps:
                    raise ValueError(
                        "ext_lambda schedule with one shared rate must have shape "
                        f"({n_steps},); got {sched.shape}"
                    )
                lam_1d = jnp.asarray(sched, dtype)
            elif grouped is None:
                if sched.shape != (n_steps, M):
                    raise ValueError(
                        "ext_lambda schedule with per-target rates must have shape "
                        f"({n_steps}, {M}); got {sched.shape}"
                    )
                lam_2d = jnp.asarray(sched, dtype)
            else:
                assert grouped is not None
                lam_2d = jnp.asarray(sched, dtype)
                grp_G = int(grouped["G"])
                grp_sizes = tuple(int(s) for s in grouped["sizes"])
                grp_unorder_j = jnp.asarray(grouped["unorder"])
                grp_base = ext["key"]
    mt_j: jax.Array | None = None
    md_j: jax.Array | None = None
    mr_j: jax.Array | None = None
    mw_j: jax.Array | None = None
    mlam_f: jax.Array | None = None
    mlam_v: jax.Array | None = None
    mlam_2d: jax.Array | None = None
    mentry_sizes: tuple[int, ...] = ()
    mentry_offs: tuple[int, ...] = ()
    mkey0: Any = None
    if extm is not None:
        assert ext is None
        mt_j = jnp.asarray(extm["targets"], jnp.int32)
        md_j = jnp.asarray(extm["delay"], jnp.int32) + (
            jnp.int32(1) if step_order == "brian2" else jnp.int32(0)
        )
        mr_j = jnp.asarray(extm["receptor"], jnp.int32)
        mw_raw = extm["weight"]
        mw_j = (
            jnp.asarray(float(mw_raw), dtype)
            if isinstance(mw_raw, float)
            else jnp.asarray(np.asarray(mw_raw, dtype=np.float64), dtype)
        )
        mlam_kind, mlam_val = extm["lambda"]
        if mlam_kind == "scalar":
            mlam_f = jnp.asarray(float(mlam_val), dtype)
        elif mlam_kind == "vector":
            mlam_v = jnp.asarray(np.asarray(mlam_val, dtype=np.float64), dtype)
        else:
            sched_m = np.asarray(mlam_val, dtype=np.float64)
            if sched_m.shape != (n_steps, M):
                raise ValueError(
                    "extm_lambda schedule with per-target rates must have shape "
                    f"({n_steps}, {M}); got {sched_m.shape}"
                )
            mlam_2d = jnp.asarray(sched_m, dtype)
        mkey0 = extm["keys"]
        mentry_sizes = tuple(int(s) for s in extm["entry_sizes"])
        mentry_offs = (0,)
        for _size in mentry_sizes:
            mentry_offs = mentry_offs + (mentry_offs[-1] + _size,)

    # A constant current is closed over, so no [n_steps, N] array is built for it.
    I_const = jnp.zeros((N,), dtype)
    I_all = None
    if I_ext_pA is not None:
        I_arr = _checked_real_array("I_ext_pA", I_ext_pA, dtype)
        if I_arr.shape == (N,):
            I_const = I_arr
        elif I_arr.shape == (n_steps, N):
            I_all = I_arr
        else:
            raise ValueError(
                f"I_ext_pA must be None, shape ({N},) or ({n_steps}, {N}); got {I_arr.shape}"
            )

    if V0_mV is None:
        V0 = jnp.asarray(params.EL_mV, dtype)
    else:
        V0 = _checked_real_array("V0_mV", V0_mV, dtype)
        if V0.shape != (N,):
            raise ValueError(f"V0_mV must be None or shape ({N},); got {V0.shape}")

    sf = (
        None
        if source_feedback is None
        else _validate_source_feedback(
            source_feedback, N=N, n_r=R, n_steps=int(n_steps), dtype=dtype
        )
    )
    sf_mode = None if sf is None else sf["mode"]
    sf_R_j = None if sf is None else sf["R"]
    sf_C_j = None if sf is None else sf["C"]
    sf_q_rep_j = None if sf is None else sf["q_replay"]
    sf_lag = 0 if sf is None else int(sf["lag_steps"])
    sf_M = 0 if sf is None else int(sf["M"])
    sf_D_j = (
        jnp.einsum("nm,mnr->nr", sf_C_j, sf_R_j, precision=jax.lax.Precision.HIGHEST)
        if sf_mode == "closed_loop"
        else None
    )

    if state is not None or return_state:
        if edge_delivery == "event":
            raise ValueError("simulate_adex: state/return_state is not supported with edge_delivery='event'")
        if sf_mode is not None:
            raise ValueError("simulate_adex: state/return_state is not supported with source_feedback")
        if spike_replace_mask is not None or spike_replace_lam is not None or spike_replace_key is not None:
            raise ValueError("simulate_adex: state/return_state is not supported with spike_replace_*")
        if edge_gain_schedule is not None:
            raise ValueError("simulate_adex: state/return_state is not supported with edge_gain_schedule")
    if state is not None:
        if not isinstance(state, Mapping):
            raise ValueError(
                f"simulate_adex: state must be a mapping from return_state=True; got {type(state).__name__}"
            )
        missing_keys = [k for k in _ADEX_STATE_KEYS if k not in state]
        if missing_keys:
            raise ValueError(
                f"simulate_adex: state is missing keys {missing_keys}; pass back the full state mapping unmodified"
            )
        if V0_mV is not None:
            raise ValueError("simulate_adex: V0_mV cannot be combined with state")
        if ext is not None and (lam_1d is not None or lam_2d is not None):
            raise ValueError("simulate_adex: 1D/2D per-step ext_lambda schedule is not supported with state")
        if window is not None:
            raise ValueError("simulate_adex: ext_t_start_steps/ext_t_stop_steps window is not supported with state")
        if extm is not None and mlam_2d is not None:
            raise ValueError("simulate_adex: 2D per-step extm_lambda schedule is not supported with state")
        if int(state["n_neurons"]) != N:
            raise ValueError(f"simulate_adex: state n_neurons={state['n_neurons']} != N={N}")
        if int(state["n_receptors"]) != R:
            raise ValueError(f"simulate_adex: state n_receptors={state['n_receptors']} != R={R}")
        if int(state["ring_length"]) != L:
            raise ValueError(f"simulate_adex: state ring_length={state['ring_length']} != L={L}")
        if int(state["n_ext_targets"]) != M:
            raise ValueError(f"simulate_adex: state n_ext_targets={state['n_ext_targets']} != M={M}")
        if state["step"] is None:
            raise ValueError("simulate_adex: state['step'] is required and must be an integer")
        step_val = _checked_state_step(state["step"])
        if state["ext_key"] is None:
            raise ValueError("simulate_adex: state['ext_key'] is required")
        ext_key_val = state["ext_key"]
        expected_key = ext["key"] if ext is not None else (extm["keys"] if extm is not None else None)
        expected_key_shape = tuple(jnp.shape(expected_key)) if expected_key is not None else ()
        if expected_key is not None:
            if not (hasattr(ext_key_val, "shape") and hasattr(ext_key_val, "dtype")):
                raise ValueError(
                    f"simulate_adex: malformed state['ext_key']: expected JAX PRNG key array, "
                    f"got {type(ext_key_val).__name__}"
                )
            is_typed_key = jax.dtypes.issubdtype(ext_key_val.dtype, jax.dtypes.prng_key)
            is_legacy_key = ext_key_val.dtype == jnp.uint32
            if not (is_typed_key or is_legacy_key) or tuple(ext_key_val.shape) != expected_key_shape:
                raise ValueError(
                    f"simulate_adex: malformed state['ext_key']: expected PRNG key with shape "
                    f"{expected_key_shape}, got dtype={ext_key_val.dtype}, shape={ext_key_val.shape}"
                )
        base_carry0 = (
            jnp.asarray(state["V_mV"], dtype),
            jnp.asarray(state["w_pA"], dtype),
            jnp.asarray(state["ref_steps"], jnp.int32),
            jnp.asarray(state["g_nS"], dtype),
            jnp.asarray(state["delay_ring"], bool),
            jnp.asarray(state["ext_ring"], jnp.int32),
            jnp.asarray(step_val, jnp.int32),
            ext_key_val,
        )
        _fresh_shapes = (
            V0.shape, (N,), (N,), (N, R), (L, N),
            ((L, M) if (ext is not None or extm is not None) else (0,)),
            (),
            expected_key_shape,
        )
        for value, want_shape in zip(base_carry0, _fresh_shapes):
            if tuple(jnp.shape(value)) != tuple(want_shape):
                raise ValueError(
                    f"simulate_adex: state carry shape {tuple(jnp.shape(value))} does not match "
                    f"this network (expected {tuple(want_shape)})"
                )
    else:
        if ext is not None:
            rkey0 = ext["key"]
            ering0 = jnp.zeros((L, M), jnp.int32)
        elif extm is not None:
            rkey0 = mkey0
            ering0 = jnp.zeros((L, M), jnp.int32)
        else:
            rkey0 = jnp.zeros((), jnp.int32)
            ering0 = jnp.zeros((0,), jnp.int32)
        base_carry0 = (
            V0,
            jnp.zeros((N,), dtype),
            jnp.zeros((N,), jnp.int32),
            jnp.zeros((N, R), dtype),
            jnp.zeros((L, N), bool),
            ering0,
            jnp.int32(0),
            rkey0,
        )
    if checkpoint_every is not None and sf_mode is not None:
        raise ValueError("checkpoint_every is currently supported only when source_feedback is None")
    ck: int | None = None
    if sf_mode is None and checkpoint_every is not None:
        is_int = isinstance(checkpoint_every, (int, np.integer)) and not isinstance(checkpoint_every, bool)
        ck = int(checkpoint_every) if is_int else 0
        if ck < 1 or (int(n_steps) % ck) != 0:
            raise ValueError(
                f"checkpoint_every must be a positive divisor of n_steps ({n_steps}); got {checkpoint_every!r}"
            )
        if has_zero:
            raise ValueError("checkpoint_every is not supported with delay-0 fixed-point edges")
    del _scan_cache  # kept for signature compatibility; module-level _run_adex_scan reuses compiles
    ext_mode = (
        "ext0" if (ext is not None and d_ext == 0)
        else ("extm" if use_multi else ("ext" if ext is not None else "none"))
    )
    scan_cfg = _AdExScanConfig(
        N=N,
        R=R,
        L=L,
        M=M,
        E=E,
        n_steps=int(n_steps),
        dt_ms=float(dt_ms),
        step_order=step_order,
        record_v=bool(record_v),
        has_zero=has_zero,
        n_rounds=n_rounds,
        event_spec=event_spec,
        has_gain=gain_mask_j is not None,
        has_mask=mask_j is not None,
        onset_j=onset_j,
        has_rep=rep_j is not None,
        ext_mode=ext_mode,
        d_ext=d_ext,
        rec_ext=rec_ext,
        grp_G=grp_G,
        grp_sizes=grp_sizes,
        mentry_sizes=mentry_sizes,
        mentry_offs=mentry_offs,
        window=None if window is None else (int(window[0]), int(window[1])),
        checkpoint_every=ck,
        sf_mode=sf_mode,
        sf_lag=sf_lag,
        sf_M=sf_M,
        dtype=dtype,
    )
    scan_consts = _AdExScanConsts(
        param_arrays=tuple(params[:-1]),
        decay_j=decay_j,
        rev_j=rev_j,
        I_const=I_const,
        pre_j=pre_j,
        seg_j=seg_j,
        absw_j=absw_j,
        lag_j=lag_j,
        event_arrays=event_arrays,
        src_pre_j=src_pre_j,
        src_lag_j=src_lag_j,
        gain_mask_j=gain_mask_j,
        gain_sched_j=gain_sched_j,
        gain0_j=gain0_j,
        pre0_j=pre0_j,
        seg0_j=seg0_j,
        absw0_j=absw0_j,
        has_out0_j=has_out0_j,
        mask_j=mask_j,
        rep_j=rep_j,
        rep_lam_j=rep_lam_j,
        rep_base=rep_base,
        targets_j=targets_j,
        w_ext_j=w_ext_j,
        lam_f=lam_f,
        lam_1d=lam_1d,
        lam_2d=lam_2d,
        grp_unorder_j=grp_unorder_j,
        grp_base=grp_base,
        mt_j=mt_j,
        md_j=md_j,
        mr_j=mr_j,
        mw_j=mw_j,
        mlam_f=mlam_f,
        mlam_v=mlam_v,
        mlam_2d=mlam_2d,
        sf_R_j=sf_R_j,
        sf_C_j=sf_C_j,
        sf_D_j=sf_D_j,
        sf_q_rep_j=sf_q_rep_j,
    )
    (V, w, ref, g, ringf, eringf, tf, rkeyf), ys, q_trace = _run_adex_scan(
        scan_cfg, scan_consts, base_carry0, I_all
    )

    result = {
        "spikes": ys[0] if (record_v or has_zero) else ys,
        "V": V,
        "w": w,
        "ref": ref,
        "g": g,
    }
    if record_v:
        result["V_mV"] = ys[1]
    if return_state:
        result["state"] = {
            "V_mV": V,
            "w_pA": w,
            "ref_steps": ref,
            "g_nS": g,
            "delay_ring": ringf,
            "ext_ring": eringf,
            "step": jnp.asarray(tf, dtype=jnp.int32),
            "ext_key": rkeyf,
            "n_neurons": N,
            "n_receptors": R,
            "ring_length": L,
            "n_ext_targets": M,
        }
    if q_trace is not None:
        result["q"] = q_trace
    if event_info is not None:
        result["event_delivery"] = event_info
    if has_zero:
        result["fixed_point_unresolved"] = ys[2] if record_v else ys[1]
        result["fixed_point_rounds"] = ys[3] if record_v else ys[2]
        if not isinstance(result["fixed_point_unresolved"], jax.core.Tracer):
            _unres_h = np.asarray(
                result["fixed_point_unresolved"], dtype=np.int64
            ).reshape(-1)
            _n_unres = int(_unres_h.sum())
            if _n_unres:
                raise ValueError(
                    f"intra-step fixed point reached its cap intra_step_rounds={n_rounds} "
                    f"with {_n_unres} undelivered same-step spikes, "
                    f"first at step {int(np.argmax(_unres_h > 0))}; raise intra_step_rounds"
                )
    return result


class _IdentityRef:
    """Hashable static wrapper keyed by object identity while retaining a strong reference."""

    __slots__ = ("obj",)

    def __init__(self, obj: Any) -> None:
        self.obj = obj

    def __hash__(self) -> int:
        return id(self.obj)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _IdentityRef) and self.obj is other.obj


def _freeze_rule_params(rule_params: Mapping[str, Any]) -> tuple[Any, tuple[Any, ...]]:
    """Split ``rule_params`` into a hashable static template and explicit array leaves."""
    arrays: list[Any] = []

    def _freeze(val: Any) -> Any:
        if val is None or isinstance(val, (bool, int, str, bytes)):
            return ("_scalar", type(val), val)
        if isinstance(val, float):
            if math.isnan(val):
                return ("_nan", float)
            return ("_scalar", float, val)
        if isinstance(val, complex):
            return (
                "_complex",
                complex,
                "_nan" if math.isnan(val.real) else val.real,
                "_nan" if math.isnan(val.imag) else val.imag,
            )
        if isinstance(val, (jax.Array, np.ndarray)) or _is_traced(val):
            idx = len(arrays)
            arrays.append(jnp.asarray(val) if isinstance(val, np.ndarray) else val)
            return ("_arr", idx)
        if isinstance(val, np.generic):
            item = val.item()
            if isinstance(item, float) and math.isnan(item):
                return ("_np_nan", type(val))
            if isinstance(item, complex):
                return (
                    "_np_complex",
                    type(val),
                    "_nan" if math.isnan(item.real) else item.real,
                    "_nan" if math.isnan(item.imag) else item.imag,
                )
            return ("_np_scalar", type(val), item)
        if isinstance(val, Mapping):
            items = sorted(val.items(), key=lambda kv: (type(kv[0]).__qualname__, repr(kv[0])))
            return ("_map", tuple((k, _freeze(v)) for k, v in items))
        if isinstance(val, tuple):
            return ("_tuple", tuple(_freeze(x) for x in val))
        if isinstance(val, list):
            return ("_list", tuple(_freeze(x) for x in val))
        try:
            hash(val)
        except TypeError:
            return ("_id", _IdentityRef(val))
        return ("_obj", val)

    return _freeze(rule_params), tuple(arrays)


def _thaw_rule_params(spec: Any, arrays: tuple[Any, ...]) -> Any:
    """Reconstruct ``rule_params`` from the static template and dynamic array leaves."""
    tag = spec[0]
    if tag in ("_scalar", "_obj"):
        return spec[-1]
    if tag == "_nan":
        return float("nan")
    if tag == "_complex":
        re = float("nan") if spec[2] == "_nan" else spec[2]
        im = float("nan") if spec[3] == "_nan" else spec[3]
        return complex(re, im)
    if tag == "_arr":
        return arrays[spec[1]]
    if tag == "_np_nan":
        return spec[1]("nan")
    if tag == "_np_complex":
        re = float("nan") if spec[2] == "_nan" else spec[2]
        im = float("nan") if spec[3] == "_nan" else spec[3]
        return spec[1](complex(re, im))
    if tag == "_np_scalar":
        return spec[1](spec[2])
    if tag == "_map":
        return {k: _thaw_rule_params(v, arrays) for k, v in spec[1]}
    if tag == "_tuple":
        return tuple(_thaw_rule_params(x, arrays) for x in spec[1])
    if tag == "_list":
        return [_thaw_rule_params(x, arrays) for x in spec[1]]
    if tag == "_id":
        return spec[1].obj
    raise AssertionError(f"unknown frozen rule_params tag {tag!r}")


class _AdExHDPScanConfig(NamedTuple):
    """Hashable static configuration for the hoisted ``_run_adex_hdp_scan`` kernel."""

    N: int
    R: int
    L: int
    M: int
    E: int
    n_steps: int
    dt_ms: float
    step_order: str
    record_w_trace: bool
    has_ext: bool
    d_ext: int
    rec_ext: int
    ext_lam_mode: str
    window: tuple[int, int] | None
    use_b: bool
    has_plastic_mask: bool
    dtype: Any
    hdp_rule: str
    descriptor_ref: _IdentityRef
    rule_step_ref: _IdentityRef
    rule_params_spec: Any


class _AdExHDPScanConsts(NamedTuple):
    """Explicit traced array inputs for :func:`_run_adex_hdp_scan` (never closed over)."""

    param_arrays: tuple[jax.Array, ...]
    decay_j: jax.Array
    rev_j: jax.Array
    I_const: jax.Array
    pre_j: jax.Array
    post_j: jax.Array
    seg_j: jax.Array
    lag_j: jax.Array
    targets_j: jax.Array | None
    w_ext_j: jax.Array | None
    lam_f: jax.Array | None
    lam_1d: jax.Array | None
    lam_2d: jax.Array | None
    rule_base: Any
    plastic_edge: jax.Array | None
    rule_params_arrays: tuple[Any, ...]


@functools.partial(jax.jit, static_argnums=(0,))
def _run_adex_hdp_scan(
    cfg: _AdExHDPScanConfig,
    consts: _AdExHDPScanConsts,
    carry0,
    I_all,
):
    """Module-level jitted scan kernel for :func:`simulate_adex_hdp_registered`.

    Every array input arrives through ``consts``, ``carry0``, or ``I_all``, and every
    control-flow/shape choice plus rule identity lives in the hashable ``cfg``, so
    repeated calls hit JAX's in-memory compilation cache without closing over or
    retaining stale runtime arrays.
    """
    from ._hdp_family_kernel import apply_registered_rule_update

    N = cfg.N
    R = cfg.R
    L = cfg.L
    M = cfg.M
    E = cfg.E
    dt_ms = cfg.dt_ms
    step_order = cfg.step_order
    dtype = cfg.dtype
    params = AdExParams(*consts.param_arrays, labels=())
    descriptor = cfg.descriptor_ref.obj
    rule_step = cfg.rule_step_ref.obj
    rule_params = _thaw_rule_params(cfg.rule_params_spec, consts.rule_params_arrays)
    dt_arr = jnp.asarray(dt_ms, dtype=dtype)
    u_zero = jnp.zeros((N,), dtype)
    plastic_edge = consts.plastic_edge if cfg.has_plastic_mask else None

    def body_hdp(carry, I_t):
        V, w, ref, g, ring, ering, t, rkey, H, wmag, aux, bias, prev_spk = carry
        if cfg.has_ext:
            rkey, ks = jax.random.split(rkey)
        I_t = consts.I_const if I_t is None else I_t
        if E:
            arrived = ring[(t - consts.lag_j) % L, consts.pre_j]
            arrived_f = arrived.astype(dtype)
            added = jax.ops.segment_sum(
                wmag * arrived_f, consts.seg_j, num_segments=N * R
            ).reshape(N, R)
        else:
            arrived_f = jnp.zeros((0,), dtype)
            added = jnp.zeros((N, R), dtype)
        g = g * consts.decay_j[None, :] + added
        if cfg.has_ext:
            earr = ering[(t - cfg.d_ext) % L]
            g = g.at[consts.targets_j, cfg.rec_ext].add(
                consts.w_ext_j * earr.astype(dtype)
            )
        I_tot = jnp.sum(g * (consts.rev_j[None, :] - V[:, None]), axis=1) + I_t
        if cfg.use_b:
            I_tot = I_tot + params.C_pF.astype(dtype) * bias
        (V, w, ref), spk = adex_step((V, w, ref), I_tot, params, dt_ms, step_order)
        spk_f = spk.astype(dtype)
        H_next, wmag_next, aux_next, b_next = apply_registered_rule_update(
            descriptor=descriptor,
            rule_step=rule_step,
            H=H,
            aux=aux,
            bias=bias,
            v=V,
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
            dt_ms=dt_ms,
        )
        ring = ring.at[t % L].set(spk)
        if cfg.has_ext:
            if cfg.ext_lam_mode == "scalar":
                lam_t = consts.lam_f
            elif cfg.ext_lam_mode == "1d":
                lam_t = consts.lam_1d[t]
            else:
                lam_t = consts.lam_2d[t]
            extc = jax.random.poisson(ks, lam_t, shape=(M,)).astype(jnp.int32)
            if cfg.window is not None:
                t0, t1 = cfg.window
                extc = jnp.where((t >= t0) & (t < t1), extc, jnp.zeros_like(extc))
            ering = ering.at[t % L].set(extc)
        carry_out = (
            V, w, ref, g, ring, ering, t + 1, rkey,
            H_next, wmag_next, aux_next, b_next, spk_f,
        )
        out = (spk, V, H_next, wmag_next) if cfg.record_w_trace else (spk, V, H_next)
        return carry_out, out

    return jax.lax.scan(body_hdp, carry0, I_all, length=cfg.n_steps)


def simulate_adex_hdp_registered(
    params: AdExParams,
    *,
    n_steps: int,
    dt_ms: float,
    edge_pre=None,
    edge_post=None,
    edge_weight_nS=None,
    edge_receptor=None,
    edge_delay_steps=None,
    receptor_reversal_mV=(),
    receptor_tau_ms=(),
    decay: str,
    step_order: str = "default",
    I_ext_pA=None,
    V0_mV=None,
    record_v: bool = False,
    ext_targets=None,
    ext_lambda=None,
    ext_weight_nS=None,
    ext_receptor=None,
    ext_delay_steps=None,
    key=None,
    ext_t_start_steps=None,
    ext_t_stop_steps=None,
    hdp_rule: str,
    hdp_rule_params: Mapping[str, Any] | None = None,
    plasticity_mask=None,
    hdp_key=None,
    seed: int | None = None,
    record_w_trace: bool = True,
    state: Mapping[str, Any] | None = None,
    return_state: bool = False,
    spike_out_mask=None,
    spike_out_onset_step=0,
    spike_replace_mask=None,
    spike_replace_lam=None,
    spike_replace_key=None,
    edge_gain_mask=None,
    edge_gain_schedule=None,
    edge0_gain_mask=None,
    source_feedback=None,
) -> dict[str, Any]:
    """AdEx conductance network with a registered HDP rule (lane 7, gap G3).

    Same conductance network as :func:`simulate_adex`; same validation,
    delays, external drive, and per-step order, except each edge's
    conductance weight is the plastic magnitude ``|w|`` (nS) carried under
    HDP: the HDP layer (``jaxfne._hdp_family_kernel``) supplies presynaptic
    arrivals, postsynaptic spikes, ``aux``, ``H`` and ``W`` to any rule in
    ``hdp_rule.list_registered_hdp_rules()``, while the AdEx family supplies
    its step ``(state, I, params, dt) -> (state, spikes, v)``.

    Per step ``t``, in order: arrivals are read from the delay ring (as in
    :func:`simulate_adex`); conductance ``g`` is built from the current
    plastic magnitudes; current and :func:`adex_step` give this step's
    spikes; the rule observes delayed arrivals as per-edge ``pre_sp`` (so
    the qualified chain ``event_{t-d} -> H_t`` holds) and current spikes,
    and its update integrates ``H``/``aux``/``|w|`` for step ``t + 1``.

    AdEx notes: the family has no recovery variable, so the rule context
    carries a zero ``u`` coordinate; the current sign lives in the receptor
    reversal, so every edge updates by magnitude and ``exc_mask`` is
    ``None``. Supports ``edge_weight`` and ``drive_bias`` (``I_bias_pA = C_pF * bias``);
    rules declaring any other target are refused naming the rule. Unknown
    ``hdp_rule`` names and unconsumed ``hdp_rule_params`` keys fail closed.
    Identity rule params (e.g. ``synthetic_presyn_gain`` defaults) leave the
    ``simulate_adex`` outputs bit-identical provided baseline ``|w|`` lies
    within the rule's ``w_bounds`` (the declared clip still applies).
    ``spike_out_mask``/``spike_out_onset_step`` are refused here (fail closed):
    the rule observes the emitted spikes, so masking would need a rule-gated
    form of the same :func:`simulate_adex` rule; silence on the HDP path is
    not realized. ``spike_replace_mask``/``spike_replace_lam``/
    ``spike_replace_key`` are refused for the same reason: replacement would
    need its own rule-gated form; pass the replacement to
    :func:`simulate_adex` only.

    ``plasticity_mask`` is ``None`` (every edge plastic) or a per-edge
    finite mask; ``hdp_key`` seeds the per-step rule-noise stream, else
    ``seed`` (an int seed) via a domain-separated fold of
    ``PRNGKey(seed)`` so an explicit ``seed=0`` never equals the
    all-None ``PRNGKey(0)`` below, else ``fold_in`` of the external key
    when present, else a fixed base; never drawn from, so
    the external stream stays bit-identical. This kernel has no model
    route (the adex ``simulate()`` path runs ``simulate_adex`` and
    refuses HDP inputs), so callers pass ``seed`` explicitly; a non-int
    seed is refused by name.
    ``record_w_trace`` records per-step ``|w|``. Returns the
    :func:`simulate_adex` dict plus ``H_final``, ``w_final_nS``,
    ``aux_final``, ``b_final``, ``H_trace``, ``w_trace_nS`` (when recorded),
    ``hdp_rule`` and ``hdp_rule_registered``.

    ``state`` resumes a run from a state ``return_state=True`` returned:
    the full final carry (``V``, adaptation current, refractory counters,
    per-receptor conductances, the delay ring, plastic weights ``W``, rule
    ``aux`` traces, ``H``, the step counter, and the external-drive and HDP
    keys as they stood after the last step). A resumed call with the same
    network arguments continues the unsegmented run bit-for-bit: spikes,
    final ``V``/``W``/``aux``, and the Poisson drive (the key chain
    continues from the state, so ``key``/``seed`` only rebuild the same
    streams). A state from a different network size is refused, as are a
    per-step ``ext_lambda`` schedule, a drive window, and ``V0_mV`` with
    ``state`` (the carry restores ``V``). Defaults are unchanged: a call
    without these arguments is bit-identical to the baseline.
    """
    from ._hdp_family_kernel import (  # lazy: hdp_rule owns .emitters, so top-level would cycle
        check_rule_family_support,
        hdp_init_carry,
        resolve_registered_rule,
    )
    # (registry access goes through resolve_registered_rule above)
    if step_order not in _STEP_ORDERS:
        raise ValueError(f"step_order must be 'default' or 'brian2', got {step_order!r}")
    if decay not in _DECAYS:
        raise ValueError(f"decay must be 'exp' or 'euler', got {decay!r}")

    N, dt_ms, rev, tau = _check_adex_run_and_params(
        params, n_steps, dt_ms, receptor_reversal_mV, receptor_tau_ms, decay
    )
    if (spike_out_mask is not None or spike_out_onset_step != 0
            or spike_replace_mask is not None or spike_replace_lam is not None
            or spike_replace_key is not None):
        raise ValueError(
            "spike_out_mask/spike_replace_mask is not realized for the HDP kernel "
            "simulate_adex_hdp_registered: silence/replacement there would need its own "
            "rule-gated masking; pass the mask to simulate_adex only"
        )
    if (edge_gain_mask is not None or edge_gain_schedule is not None
            or edge0_gain_mask is not None):
        raise ValueError(
            "edge_gain_mask/edge_gain_schedule is not realized for the HDP kernel "
            "simulate_adex_hdp_registered: gain there would need its own "
            "rule-gated scaling; pass the gain to simulate_adex only"
        )
    if source_feedback is not None:
        raise ValueError(
            "source_feedback is not realized for the HDP kernel "
            "simulate_adex_hdp_registered: pass source_feedback to simulate_adex only"
        )
    dtype = jnp.asarray(params.C_pF).dtype
    R = int(rev.size)

    edges = _check_edges(
        N,
        R,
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
    delay_eff = edges["delay"] + (1 if step_order == "brian2" else 0)
    ext = _check_external_drive(
        N,
        R,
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
    L_edge = int(delay_eff.max()) if E else 0
    if ext is None:
        if ext_t_start_steps is not None or ext_t_stop_steps is not None:
            raise ValueError(
                "ext_t_start_steps/ext_t_stop_steps need the external drive; got "
                f"{ext_t_start_steps!r}/{ext_t_stop_steps!r} with no ext_targets — "
                "pass the six drive arguments or neither bound"
            )
        L = L_edge if E else 1
        d_ext = 0
        M = 0
        window = None
    else:
        d_ext = int(ext["delay"]) + (1 if step_order == "brian2" else 0)
        L = max(L_edge, d_ext, 1)
        M = int(ext["targets"].shape[0])
        window = _check_drive_window(n_steps, ext_t_start_steps, ext_t_stop_steps)

    if ext is not None and int(ext["delay"]) == 0:
        raise ValueError(
            "ext_delay_steps=0 requests a same-step drive, which the registered-HDP "
            "kernel does not realize: use simulate_adex, or a delay >= 1 step"
        )
    descriptor, rule_step, rule_params = resolve_registered_rule(hdp_rule, hdp_rule_params)
    check_rule_family_support(descriptor, family="adex", rule_name=hdp_rule)
    use_b = "drive_bias" in descriptor.theta_targets
    if plasticity_mask is not None:
        if _holds_tracer(plasticity_mask):
            _mask_j = jnp.asarray(plasticity_mask)
            if _mask_j.ndim != 1 or _mask_j.shape[0] != E:
                raise ValueError(
                    f"plasticity_mask must have shape ({E},), got {_mask_j.shape}"
                )
            if not (
                jnp.issubdtype(_mask_j.dtype, jnp.floating)
                or jnp.issubdtype(_mask_j.dtype, jnp.integer)
                or _mask_j.dtype == jnp.bool_
            ):
                raise ValueError(
                    f"plasticity_mask must hold real numeric or bool values; got dtype {_mask_j.dtype}"
                )
            plastic_edge = _mask_j > 0.5
        else:
            _mask_raw = np.asarray(plasticity_mask)
            if _mask_raw.ndim != 1 or _mask_raw.shape[0] != E:
                raise ValueError(
                    f"plasticity_mask must have shape ({E},), got {_mask_raw.shape}"
                )
            if _mask_raw.dtype.kind not in ("b", "i", "u", "f"):
                raise ValueError(
                    f"plasticity_mask must hold real numeric or bool values; got dtype {_mask_raw.dtype}"
                )
            if not bool(np.all(np.isfinite(_mask_raw))):
                raise ValueError("plasticity_mask must be finite (got NaN/inf)")
            plastic_edge = jnp.asarray(_mask_raw > 0.5)
    else:
        plastic_edge = None

    pre_j = jnp.asarray(edges["pre"], jnp.int32)
    post_j = jnp.asarray(edges["post"], jnp.int32)
    seg_j = jnp.asarray(edges["post"] * R + edges["receptor"], jnp.int32)
    if _holds_tracer(edges["weight"]):
        wmag0 = jnp.abs(jnp.asarray(edges["weight"], dtype))
    else:
        wmag0 = jnp.asarray(np.abs(edges["weight"]), dtype)
    lag_j = jnp.asarray(delay_eff, jnp.int32)
    decay_r = np.exp(-dt_ms / tau) if decay == "exp" else 1.0 - dt_ms / tau
    decay_j = jnp.asarray(decay_r, dtype)
    rev_j = jnp.asarray(rev, dtype)
    targets_j: jax.Array | None = None
    w_ext_j: jax.Array | None = None
    rec_ext = 0
    lam_f: jax.Array | None = None
    lam_1d: jax.Array | None = None
    lam_2d: jax.Array | None = None
    ext_lam_mode = "none"
    if ext is not None:
        targets_j = jnp.asarray(ext["targets"], jnp.int32)
        w_ext_j = jnp.asarray(ext["weight"], dtype)
        rec_ext = int(ext["receptor"])
        lam_kind, lam_val = ext["lambda"]
        if lam_kind == "scalar":
            lam_f = jnp.asarray(float(lam_val), dtype)
            ext_lam_mode = "scalar"
        else:
            sched = np.asarray(lam_val, dtype=np.float64)
            if sched.ndim == 1:
                if sched.shape[0] != n_steps:
                    raise ValueError(
                        "ext_lambda schedule with one shared rate must have shape "
                        f"({n_steps},); got {sched.shape}"
                    )
                lam_1d = jnp.asarray(sched, dtype)
                ext_lam_mode = "1d"
            else:
                if sched.shape != (n_steps, M):
                    raise ValueError(
                        "ext_lambda schedule with per-target rates must have shape "
                        f"({n_steps}, {M}); got {sched.shape}"
                    )
                lam_2d = jnp.asarray(sched, dtype)
                ext_lam_mode = "2d"

    # A constant current is closed over, so no [n_steps, N] array is built for it.
    I_const = jnp.zeros((N,), dtype)
    I_all = None
    if I_ext_pA is not None:
        I_arr = _checked_real_array("I_ext_pA", I_ext_pA, dtype)
        if I_arr.shape == (N,):
            I_const = I_arr
        elif I_arr.shape == (n_steps, N):
            I_all = I_arr
        else:
            raise ValueError(
                f"I_ext_pA must be None, shape ({N},) or ({n_steps}, {N}); got {I_arr.shape}"
            )

    if V0_mV is None:
        V0 = jnp.asarray(params.EL_mV, dtype)
    else:
        V0 = _checked_real_array("V0_mV", V0_mV, dtype)
        if V0.shape != (N,):
            raise ValueError(f"V0_mV must be None or shape ({N},); got {V0.shape}")

    H0, aux0, b0 = hdp_init_carry(descriptor, n_neurons=N, n_edges=E, jdtype=dtype)
    if hdp_key is not None:
        try:
            jax.random.split(hdp_key)
        except Exception:
            raise ValueError(f"hdp_key must be a JAX PRNG key; got {hdp_key!r}")
        rule_base = hdp_key
    elif seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise ValueError(f"seed must be an int or None; got {seed!r}")
        rule_base = jax.random.fold_in(jax.random.PRNGKey(int(seed)), 0xAD3E)
    elif ext is not None:
        rule_base = jax.random.fold_in(ext["key"], 9147)
    else:
        rule_base = jax.random.PRNGKey(0)

    if state is not None:
        if not isinstance(state, Mapping):
            raise ValueError(
                f"state must be a mapping from return_state=True; got {type(state).__name__}"
            )
        missing = [k for k in _HDP_STATE_KEYS if k not in state]
        if missing:
            raise ValueError(
                f"state is missing keys {missing}; pass back the full state mapping unmodified"
            )
        for name, want in (("n_neurons", N), ("n_edges", E),
                           ("n_receptors", R), ("ring_length", L),
                           ("n_ext_targets", M)):
            if int(state[name]) != int(want):
                raise ValueError(
                    f"state {name}={state[name]} does not match this network "
                    f"({name}={want}); a state resumes only the network that wrote it"
                )
        if V0_mV is not None:
            raise ValueError(
                "V0_mV does not combine with state; the state carry restores V"
            )
        if window is not None:
            raise ValueError(
                "ext_t_start_steps/ext_t_stop_steps do not combine with state; "
                "a window is per call, while a state continues the step counter"
            )
        if ext is not None and (lam_1d is not None or lam_2d is not None):
            raise ValueError(
                "a per-step ext_lambda schedule does not combine with state; "
                "it is indexed per call, while a state continues the step counter"
            )
        try:
            jax.random.split(state["hdp_key"])
        except Exception:
            raise ValueError("state['hdp_key'] must be a JAX PRNG key") from None
        rule_base = state["hdp_key"]
        step_val = _checked_state_step(state["step"])
        carry_from_state = (
            jnp.asarray(state["V_mV"], dtype),
            jnp.asarray(state["w_pA"], dtype),
            jnp.asarray(state["ref_steps"], np.int32),
            jnp.asarray(state["g_nS"], dtype),
            jnp.asarray(state["delay_ring"], bool),
            jnp.asarray(state["ext_ring"], np.int32),
            jnp.asarray(step_val, jnp.int32),
            state["ext_key"],
            jnp.asarray(state["H"], dtype),
            jnp.asarray(state["W_nS"], dtype),
            jnp.asarray(state["aux"], dtype),
            jnp.asarray(state["bias"], dtype),
            jnp.asarray(state["prev_spikes"], dtype),
        )
        _fresh_shapes = (
            V0.shape, (N,), (N,), (N, R), (L, N),
            ((L, M) if ext is not None else (0,)),
            (),
            (tuple(jnp.shape(ext["key"])) if ext is not None else ()),
            H0.shape, wmag0.shape, aux0.shape,
            b0.shape, (N,),
        )
        for value, want_shape in zip(carry_from_state, _fresh_shapes):
            if tuple(jnp.shape(value)) != tuple(want_shape):
                raise ValueError(
                    f"state carry shape {tuple(jnp.shape(value))} does not match "
                    f"this network (expected {tuple(want_shape)})"
                )

    if ext is not None:
        rkey0 = ext["key"]
        ering0 = jnp.zeros((L, M), jnp.int32)
    else:
        rkey0 = jnp.zeros((), jnp.int32)
        ering0 = jnp.zeros((0,), jnp.int32)
    carry0 = (
        V0,
        jnp.zeros((N,), dtype),
        jnp.zeros((N,), jnp.int32),
        jnp.zeros((N, R), dtype),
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
    if state is not None:
        carry0 = carry_from_state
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
    rule_params_spec, rule_params_arrays = _freeze_rule_params(rule_params)
    scan_cfg = _AdExHDPScanConfig(
        N=N,
        R=R,
        L=L,
        M=M,
        E=E,
        n_steps=int(n_steps),
        dt_ms=float(dt_ms),
        step_order=step_order,
        record_w_trace=bool(record_w_trace),
        has_ext=ext is not None,
        d_ext=d_ext,
        rec_ext=rec_ext,
        ext_lam_mode=ext_lam_mode,
        window=None if window is None else (int(window[0]), int(window[1])),
        use_b=bool(use_b),
        has_plastic_mask=plastic_edge is not None,
        dtype=dtype,
        hdp_rule=str(hdp_rule),
        descriptor_ref=_IdentityRef(descriptor),
        rule_step_ref=_IdentityRef(rule_step),
        rule_params_spec=rule_params_spec,
    )
    scan_consts = _AdExHDPScanConsts(
        param_arrays=tuple(params[:-1]),
        decay_j=decay_j,
        rev_j=rev_j,
        I_const=I_const,
        pre_j=pre_j,
        post_j=post_j,
        seg_j=seg_j,
        lag_j=lag_j,
        targets_j=targets_j,
        w_ext_j=w_ext_j,
        lam_f=lam_f,
        lam_1d=lam_1d,
        lam_2d=lam_2d,
        rule_base=rule_base,
        plastic_edge=plastic_edge,
        rule_params_arrays=rule_params_arrays,
    )
    (Vf, wf, reff, gf, ringf, eringf, tf, rkeyf,
     Hf, wmagf, auxf, biasf, prevf), ys = _run_adex_hdp_scan(
        scan_cfg, scan_consts, carry0, I_all
    )
    result = {
        "spikes": ys[0],
        "V": Vf,
        "w": wf,
        "ref": reff,
        "g": gf,
        "H_final": Hf,
        "w_final_nS": wmagf,
        "aux_final": auxf,
        "b_final": biasf,
        "H_trace": ys[2],
        "hdp_rule": hdp_rule,
        "hdp_rule_registered": True,
    }
    if return_state:
        result["state"] = {
            "V_mV": Vf,
            "w_pA": wf,
            "ref_steps": reff,
            "g_nS": gf,
            "delay_ring": ringf,
            "ext_ring": eringf,
            "step": jnp.asarray(tf, dtype=jnp.int32),
            "ext_key": rkeyf,
            "hdp_key": rule_base,
            "H": Hf,
            "W_nS": wmagf,
            "aux": auxf,
            "bias": biasf,
            "prev_spikes": prevf,
            "n_neurons": N,
            "n_edges": E,
            "n_receptors": R,
            "ring_length": L,
            "n_ext_targets": M,
        }
    if record_v:
        result["V_mV"] = ys[1]
    if record_w_trace:
        result["w_trace_nS"] = ys[3]
    return result


def simulate_adex_chunks(
    model: Any,
    sim: Any,
    *,
    chunk_steps: int,
    record_v: bool = False,
) -> Any:
    """Stream chunked host spike (and optional ``V_mV``) blocks for an AdEx ``Model``.

    Avoids full-run membrane-voltage allocation (e.g. ``53 GB`` for 66k cells × 20 s)
    and eliminates any need to import private ``_construct_adex`` helpers or use a
    dummy HDP rule. Carries the full :func:`simulate_adex` state bit-for-bit across
    chunks with no HDP weight-bound restriction. Validates all arguments eagerly
    before returning the generator.

    Yields
    ------
    dict[str, Any]
        Per-chunk dictionary containing ``spikes`` (bool ndarray), ``step_start``,
        ``step_stop``, and optionally ``V_mV`` when ``record_v=True``.
    """
    from ._construct_adex import adex_external_drive_kwargs, adex_kernel_args

    if not (isinstance(chunk_steps, (int, np.integer)) and int(chunk_steps) >= 1):
        raise ValueError(f"chunk_steps must be a positive integer, got {chunk_steps!r}")
    if int(sim.n_steps) < 1:
        raise ValueError(f"sim.n_steps must be >= 1, got {sim.n_steps!r}")
    emitter = getattr(model, "params", {}).get("emitter")
    if not isinstance(emitter, AdExParams):
        raise ValueError("simulate_adex_chunks requires an AdEx Model (emitter must be AdExParams)")

    # R-02: Fail-closed on unsupported Simulation manipulations and RuntimeConfig settings
    for fld in ("silence", "replace", "edge_gain", "source_feedback"):
        val = getattr(sim, fld, None)
        if val is not None and (not isinstance(val, (list, tuple, dict)) or len(val) > 0):
            raise ValueError(f"simulate_adex_chunks does not support Simulation.{fld}; use model.simulate() instead")
    rt = getattr(sim, "runtime", None) or getattr(sim, "resolved_runtime", None)
    if getattr(rt, "edge_delivery", None) == "event":
        raise ValueError("simulate_adex_chunks does not support edge_delivery='event'")
    if bool(getattr(rt, "enable_hdp", False)):
        raise ValueError("simulate_adex_chunks does not support enable_hdp=True")

    # R-05: Eagerly refuse time-varying rate_schedule_hz or drive windows
    pdrive = getattr(sim, "poisson_drive", None)
    if pdrive is not None:
        drives = pdrive if isinstance(pdrive, (list, tuple)) else [pdrive]
        for drv in drives:
            _get = (lambda k, d=drv: d.get(k)) if isinstance(drv, dict) else (lambda k, d=drv: getattr(d, k, None))
            if _get("rate_schedule_hz") is not None:
                raise ValueError("simulate_adex_chunks does not support poisson_drive.rate_schedule_hz")
            if _get("t_start_ms") is not None or _get("t_stop_ms") is not None:
                raise ValueError("simulate_adex_chunks does not support poisson_drive time windows (t_start_ms/t_stop_ms)")

    # R-06: Use compute_dtype (matching model.simulate) rather than actual_dtype
    dtype = getattr(getattr(sim, "resolved_runtime", None), "compute_dtype", jnp.float32)
    kk = adex_kernel_args(model, sim.dt_ms, dtype=dtype)
    dk = adex_external_drive_kwargs(model, sim) if pdrive is not None else {}

    def _gen():
        state = None
        done = 0
        total = int(sim.n_steps)
        step_chunk = int(chunk_steps)
        while done < total:
            n = min(step_chunk, total - done)
            out = simulate_adex(
                **kk,
                **dk,
                n_steps=n,
                dt_ms=sim.dt_ms,
                record_v=record_v,
                state=state,
                return_state=True,
            )
            state = out["state"]
            chunk: dict[str, Any] = {
                "spikes": np.asarray(out["spikes"], dtype=bool),
                "step_start": done,
                "step_stop": done + n,
            }
            if record_v:
                chunk["V_mV"] = np.asarray(out["V_mV"])
            del out
            done += n
            yield chunk

    return _gen()
