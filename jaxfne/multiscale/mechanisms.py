"""Pure-JAX custom ion-channel, equation, and population interfaces."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import jax
import jax.numpy as jnp

_VALID_SPIKE_MODES = frozenset({"hard", "ste", "smooth"})
_VALID_INTEGRATORS = frozenset({"semi_implicit", "exponential_midpoint"})


@dataclass(frozen=True)
class ChannelSpec:
    """Pure-JAX specification for an arbitrary ionic or synaptic conductance channel.

    Attributes:
        name: Unique channel identifier.
        n_gates: Number of gating state variables maintained per compartment.
        e_rev_mV: Reversal potential in millivolts (or parameter key if dynamic).
        init_gates: ``fn(v_mV, params) -> gates`` returning shape ``(..., n_gates)``.
        step_gates: ``fn(gates, v_mV, dt_ms, params) -> next_gates``.
        conductance: ``fn(gates, v_mV, params) -> g_mS_cm2``.
    """

    name: str
    n_gates: int
    e_rev_mV: float
    init_gates: Callable[[jax.Array, dict[str, Any]], jax.Array]
    step_gates: Callable[[jax.Array, jax.Array, float, dict[str, Any]], jax.Array]
    conductance: Callable[[jax.Array, jax.Array, dict[str, Any]], jax.Array]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("ChannelSpec.name must be non-empty")
        if self.n_gates < 0:
            raise ValueError(f"ChannelSpec.n_gates must be >= 0, got {self.n_gates}")


@dataclass(frozen=True)
class CustomPopulationSpec:
    """Pure-JAX specification for an arbitrary dynamical-system population node.

    Attributes:
        name: Population identifier.
        init_fn: ``fn(params) -> state`` initializing the population state pytree.
        step_fn: ``fn(state, inputs, dt_ms, params) -> (next_state, observables)``.
        output_units: Optional mapping from observable key to physical unit string.
        input_units: Optional mapping from input key to physical unit string.
    """

    name: str
    init_fn: Callable[[dict[str, Any]], Any]
    step_fn: Callable[[Any, dict[str, jax.Array], float, dict[str, Any]], tuple[Any, dict[str, jax.Array]]]
    output_units: dict[str, str] = field(default_factory=dict)
    input_units: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("CustomPopulationSpec.name must be non-empty")


def _spike_indicator(
    v_mV: jax.Array,
    thresh_mV: float,
    spike_mode: str,
    surrogate_beta: float,
) -> jax.Array:
    """Compute spike event indicator under hard, STE, or smooth surrogate mode."""
    if spike_mode not in _VALID_SPIKE_MODES:
        raise ValueError(f"spike_mode must be one of {sorted(_VALID_SPIKE_MODES)}, got {spike_mode!r}")
    hard = (v_mV >= thresh_mV).astype(v_mV.dtype)
    if spike_mode == "hard":
        return hard
    sig = jax.nn.sigmoid((v_mV - thresh_mV) / jnp.asarray(surrogate_beta, dtype=v_mV.dtype))
    if spike_mode == "smooth":
        return sig
    return jax.lax.stop_gradient(hard - sig) + sig


def step_kinetic_synapse(
    s: jax.Array,
    v_pre_mV: jax.Array,
    dt_ms: float | jax.Array,
    alpha_per_ms: float | jax.Array,
    beta_per_ms: float | jax.Array,
    v_half_mV: float | jax.Array = 0.0,
    slope_mV: float | jax.Array = 5.0,
) -> jax.Array:
    """Exact exponential-Euler step for a Destexhe-Mainen-Sejnowski (1994) kinetic synapse.

    Integrates ``ds/dt = alpha * T(V_pre) * (1 - s) - beta * s`` with
    ``T(V_pre) = sigmoid((V_pre - v_half_mV) / slope_mV)``.
    Unconditionally bounded in ``[0, 1]`` and smooth in ``V_pre`` for all ``dt_ms > 0``.
    """
    dtype = s.dtype
    dt = jnp.asarray(dt_ms, dtype=dtype)
    alpha = jnp.asarray(alpha_per_ms, dtype=dtype)
    beta = jnp.asarray(beta_per_ms, dtype=dtype)
    t_rel = jax.nn.sigmoid((jnp.asarray(v_pre_mV, dtype=dtype) - jnp.asarray(v_half_mV, dtype=dtype)) / jnp.asarray(slope_mV, dtype=dtype))
    rate = alpha * t_rel + beta
    safe_rate = jnp.where(rate > jnp.asarray(1e-12, dtype=dtype), rate, jnp.asarray(1.0, dtype=dtype))
    s_inf = jnp.where(rate > jnp.asarray(1e-12, dtype=dtype), (alpha * t_rel) / safe_rate, jnp.zeros_like(s))
    return s_inf + (s - s_inf) * jnp.exp(-rate * dt)


def _upward_spike_event(
    v_prev_mV: jax.Array,
    v_next_mV: jax.Array,
    thresh_mV: float,
    spike_mode: str,
    surrogate_beta: float,
) -> jax.Array:
    """Compute upward threshold-crossing spike event (fires once per AP)."""
    hard = ((v_prev_mV < thresh_mV) & (v_next_mV >= thresh_mV)).astype(v_next_mV.dtype)
    if spike_mode == "hard":
        return hard
    beta = jnp.asarray(surrogate_beta, dtype=v_next_mV.dtype)
    sig_cross = jax.nn.sigmoid((v_next_mV - thresh_mV) / beta) * jax.nn.sigmoid((thresh_mV - v_prev_mV) / beta)
    if spike_mode == "smooth":
        return sig_cross
    return jax.lax.stop_gradient(hard - sig_cross) + sig_cross


def build_conductance_cell_step(
    channels: tuple[ChannelSpec, ...] | list[ChannelSpec],
    *,
    c_m_uF_cm2: float = 1.0,
    g_leak_mS_cm2: float = 0.1,
    e_leak_mV: float = -65.0,
    g_axial_mS_cm2: float = 0.0,
    c_m_d_uF_cm2: float = 1.0,
    g_leak_d_mS_cm2: float = 0.1,
    e_leak_d_mV: float = -65.0,
    area_cm2: float = 1e-4,
    spike_thresh_mV: float = 0.0,
    spike_mode: str = "hard",
    surrogate_beta: float = 0.25,
    integrator: str = "semi_implicit",
) -> tuple[
    Callable[[jax.Array, dict[str, Any]], dict[str, Any]],
    Callable[[dict[str, Any], dict[str, jax.Array], float, dict[str, Any]], tuple[dict[str, Any], dict[str, jax.Array]]],
]:
    """Build pure-JAX ``(init_fn, step_fn)`` for a 1- or 2-compartment conductance cell.

    Supports ``integrator="semi_implicit"`` (1st-order backward Euler) and
    ``integrator="exponential_midpoint"`` (2nd-order Strang / Rush-Larsen midpoint).
    """
    if spike_mode not in _VALID_SPIKE_MODES:
        raise ValueError(f"spike_mode must be one of {sorted(_VALID_SPIKE_MODES)}, got {spike_mode!r}")
    if integrator not in _VALID_INTEGRATORS:
        raise ValueError(f"integrator must be one of {sorted(_VALID_INTEGRATORS)}, got {integrator!r}")
    if c_m_uF_cm2 <= 0.0 or c_m_d_uF_cm2 <= 0.0:
        raise ValueError("Membrane capacitances must be positive")
    if area_cm2 <= 0.0:
        raise ValueError("area_cm2 must be positive")
    ch_tuple = tuple(channels)

    def init_fn(v_init_mV: jax.Array, params: dict[str, Any]) -> dict[str, Any]:
        v_s = jnp.asarray(v_init_mV)
        gates = {ch.name: ch.init_gates(v_s, params.get(ch.name, {})) for ch in ch_tuple}
        state: dict[str, Any] = {"v_soma_mV": v_s, "gates": gates}
        if g_axial_mS_cm2 > 0.0:
            state["v_dend_mV"] = jnp.asarray(v_init_mV)
        return state

    def step_fn(
        state: dict[str, Any],
        inputs: dict[str, jax.Array],
        dt_ms: float,
        params: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, jax.Array]]:
        v_s = state["v_soma_mV"]
        dt = jnp.asarray(dt_ms, dtype=v_s.dtype)
        i_ext_s = inputs.get("i_ext_uA_cm2", jnp.zeros_like(v_s))

        if integrator == "exponential_midpoint":
            # Symmetric 2nd-order Strang / midpoint step:
            # 1) Half-step gates at v_s -> g_mid
            mid_gates = {
                ch.name: ch.step_gates(state["gates"][ch.name], v_s, 0.5 * dt_ms, params.get(ch.name, {}))
                for ch in ch_tuple
            }
            # 2) Compute midpoint voltage predictor v_pred = v_s + 0.5 * dt * dV/dt(v_s, g_mid)
            g_tot_0 = jnp.full_like(v_s, g_leak_mS_cm2)
            g_e_0 = jnp.full_like(v_s, g_leak_mS_cm2 * e_leak_mV)
            for ch in ch_tuple:
                ch_p = params.get(ch.name, {})
                cond0 = ch.conductance(mid_gates[ch.name], v_s, ch_p)
                g_tot_0 = g_tot_0 + cond0
                g_e_0 = g_e_0 + cond0 * ch.e_rev_mV

            if g_axial_mS_cm2 <= 0.0:
                dv0 = (g_e_0 - g_tot_0 * v_s + i_ext_s) / c_m_uF_cm2
                v_pred = v_s + 0.5 * dt * dv0
                g_tot_s = jnp.full_like(v_s, g_leak_mS_cm2)
                g_e_s = jnp.full_like(v_s, g_leak_mS_cm2 * e_leak_mV)
                for ch in ch_tuple:
                    ch_p = params.get(ch.name, {})
                    cond_m = ch.conductance(mid_gates[ch.name], v_pred, ch_p)
                    g_tot_s = g_tot_s + cond_m
                    g_e_s = g_e_s + cond_m * ch.e_rev_mV
                safe_gtot = jnp.where(g_tot_s > 1e-12, g_tot_s, jnp.ones_like(g_tot_s))
                v_inf = (g_e_s + i_ext_s) / safe_gtot
                v_exp = v_inf + (v_s - v_inf) * jnp.exp(-dt * safe_gtot / c_m_uF_cm2)
                v_s_next = jnp.where(g_tot_s > 1e-12, v_exp, v_s + dt * i_ext_s / c_m_uF_cm2)
                v_d_next = None
                i_ax_nA = jnp.zeros_like(v_s_next)
            else:
                v_d = state["v_dend_mV"]
                i_ext_d = inputs.get("i_ext_dend_uA_cm2", jnp.zeros_like(v_d))
                g_tot_d = jnp.full_like(v_d, g_leak_d_mS_cm2)
                g_e_d = jnp.full_like(v_d, g_leak_d_mS_cm2 * e_leak_d_mV)
                gc = jnp.asarray(g_axial_mS_cm2, dtype=v_s.dtype)
                dv0 = (g_e_0 - g_tot_0 * v_s + gc * (v_d - v_s) + i_ext_s) / c_m_uF_cm2
                v_pred = v_s + 0.5 * dt * dv0
                g_tot_s = jnp.full_like(v_s, g_leak_mS_cm2)
                g_e_s = jnp.full_like(v_s, g_leak_mS_cm2 * e_leak_mV)
                for ch in ch_tuple:
                    ch_p = params.get(ch.name, {})
                    cond_m = ch.conductance(mid_gates[ch.name], v_pred, ch_p)
                    g_tot_s = g_tot_s + cond_m
                    g_e_s = g_e_s + cond_m * ch.e_rev_mV
                gc_half = 0.5 * gc
                a_ss = c_m_uF_cm2 / dt + 0.5 * (g_tot_s + gc)
                a_dd = c_m_d_uF_cm2 / dt + 0.5 * (g_tot_d + gc)
                b_s = (c_m_uF_cm2 / dt - 0.5 * (g_tot_s + gc)) * v_s + gc_half * v_d + g_e_s + i_ext_s
                b_d = (c_m_d_uF_cm2 / dt - 0.5 * (g_tot_d + gc)) * v_d + gc_half * v_s + g_e_d + i_ext_d
                det = a_ss * a_dd - gc_half * gc_half
                v_s_next = (a_dd * b_s + gc_half * b_d) / det
                v_d_next = (gc_half * b_s + a_ss * b_d) / det
                dv_ds_next = ((a_ss * b_d - a_dd * b_s) + gc_half * (b_s - b_d)) / det
                i_ax_uA_cm2 = gc * 0.5 * ((v_d - v_s) + dv_ds_next)
                i_ax_nA = i_ax_uA_cm2 * jnp.asarray(area_cm2 * 1e3, dtype=v_s.dtype)

            # 3) Second half-step gates at v_s_next (symmetric Strang)
            next_gates = {
                ch.name: ch.step_gates(mid_gates[ch.name], v_s_next, 0.5 * dt_ms, params.get(ch.name, {}))
                for ch in ch_tuple
            }
        else:
            g_tot_s = jnp.full_like(v_s, g_leak_mS_cm2)
            g_e_s = jnp.full_like(v_s, g_leak_mS_cm2 * e_leak_mV)
            next_gates = {}
            for ch in ch_tuple:
                ch_p = params.get(ch.name, {})
                g_cur = ch.step_gates(state["gates"][ch.name], v_s, dt_ms, ch_p)
                next_gates[ch.name] = g_cur
                cond = ch.conductance(g_cur, v_s, ch_p)
                g_tot_s = g_tot_s + cond
                g_e_s = g_e_s + cond * ch.e_rev_mV

            if g_axial_mS_cm2 <= 0.0:
                v_s_next = (c_m_uF_cm2 * v_s + dt * (g_e_s + i_ext_s)) / (c_m_uF_cm2 + dt * g_tot_s)
                v_d_next = None
                i_ax_nA = jnp.zeros_like(v_s_next)
            else:
                v_d = state["v_dend_mV"]
                i_ext_d = inputs.get("i_ext_dend_uA_cm2", jnp.zeros_like(v_d))
                g_tot_d = jnp.full_like(v_d, g_leak_d_mS_cm2)
                g_e_d = jnp.full_like(v_d, g_leak_d_mS_cm2 * e_leak_d_mV)
                gc = jnp.asarray(g_axial_mS_cm2, dtype=v_s.dtype)
                a_ss = c_m_uF_cm2 / dt + g_tot_s + gc
                a_dd = c_m_d_uF_cm2 / dt + g_tot_d + gc
                b_s = (c_m_uF_cm2 / dt) * v_s + g_e_s + i_ext_s
                b_d = (c_m_d_uF_cm2 / dt) * v_d + g_e_d + i_ext_d
                det = a_ss * a_dd - gc * gc
                v_s_next = (a_dd * b_s + gc * b_d) / det
                v_d_next = (gc * b_s + a_ss * b_d) / det
                dv_ds = ((a_ss * b_d - a_dd * b_s) + gc * (b_s - b_d)) / det
                i_ax_nA = gc * dv_ds * jnp.asarray(area_cm2 * 1e3, dtype=v_s.dtype)

        spk = _spike_indicator(v_s_next, spike_thresh_mV, spike_mode, surrogate_beta)
        spk_evt = _upward_spike_event(v_s, v_s_next, spike_thresh_mV, spike_mode, surrogate_beta)
        spk_rate_hz = spk_evt / (dt * jnp.asarray(1e-3, dtype=v_s.dtype))
        next_state: dict[str, Any] = {"v_soma_mV": v_s_next, "gates": next_gates}
        obs: dict[str, jax.Array] = {
            "v_soma_mV": v_s_next,
            "spike": spk,
            "spike_event": spk_evt,
            "spike_rate_hz": spk_rate_hz,
            "i_axial_nA": i_ax_nA,
        }
        if v_d_next is not None:
            next_state["v_dend_mV"] = v_d_next
            obs["v_dend_mV"] = v_d_next
        return next_state, obs

    return init_fn, step_fn
