"""Pure-JAX custom ion-channel, equation, and population interfaces."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import jax
import jax.numpy as jnp

_VALID_SPIKE_MODES = frozenset({"hard", "ste", "smooth"})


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
) -> tuple[
    Callable[[jax.Array, dict[str, Any]], dict[str, Any]],
    Callable[[dict[str, Any], dict[str, jax.Array], float, dict[str, Any]], tuple[dict[str, Any], dict[str, jax.Array]]],
]:
    """Build pure-JAX ``(init_fn, step_fn)`` for a 1- or 2-compartment conductance cell.

    When ``g_axial_mS_cm2 > 0``, constructs a somatic-dendritic two-compartment cell
    and solves the coupled 2x2 semi-implicit linear voltage step analytically,
    returning conserved pre-reset axial current ``i_axial_nA`` for dipolar LFP/CSD
    deposition.
    """
    if spike_mode not in _VALID_SPIKE_MODES:
        raise ValueError(f"spike_mode must be one of {sorted(_VALID_SPIKE_MODES)}, got {spike_mode!r}")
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

        g_tot_s = jnp.full_like(v_s, g_leak_mS_cm2)
        g_e_s = jnp.full_like(v_s, g_leak_mS_cm2 * e_leak_mV)
        next_gates: dict[str, jax.Array] = {}
        for ch in ch_tuple:
            ch_p = params.get(ch.name, {})
            g_prev = state["gates"][ch.name]
            g_next = ch.step_gates(g_prev, v_s, dt_ms, ch_p)
            next_gates[ch.name] = g_next
            cond = ch.conductance(g_next, v_s, ch_p)
            g_tot_s = g_tot_s + cond
            g_e_s = g_e_s + cond * ch.e_rev_mV

        if g_axial_mS_cm2 <= 0.0:
            # 1-compartment semi-implicit Euler: C_m (V' - V)/dt = -g_tot V' + g_e + I_ext
            v_s_next = (c_m_uF_cm2 * v_s + dt * (g_e_s + i_ext_s)) / (c_m_uF_cm2 + dt * g_tot_s)
            spk = _spike_indicator(v_s_next, spike_thresh_mV, spike_mode, surrogate_beta)
            next_state = {"v_soma_mV": v_s_next, "gates": next_gates}
            obs = {
                "v_soma_mV": v_s_next,
                "spike": spk,
                "i_axial_nA": jnp.zeros_like(v_s_next),
            }
            return next_state, obs

        v_d = state["v_dend_mV"]
        i_ext_d = inputs.get("i_ext_dend_uA_cm2", jnp.zeros_like(v_d))
        g_tot_d = jnp.full_like(v_d, g_leak_d_mS_cm2)
        g_e_d = jnp.full_like(v_d, g_leak_d_mS_cm2 * e_leak_d_mV)

        # Coupled 2x2 backward Euler:
        # a_ss V_s' - gc V_d' = b_s
        # -gc V_s' + a_dd V_d' = b_d
        gc = jnp.asarray(g_axial_mS_cm2, dtype=v_s.dtype)
        a_ss = c_m_uF_cm2 / dt + g_tot_s + gc
        a_dd = c_m_d_uF_cm2 / dt + g_tot_d + gc
        b_s = (c_m_uF_cm2 / dt) * v_s + g_e_s + i_ext_s
        b_d = (c_m_d_uF_cm2 / dt) * v_d + g_e_d + i_ext_d
        det = a_ss * a_dd - gc * gc
        v_s_next = (a_dd * b_s + gc * b_d) / det
        v_d_next = (gc * b_s + a_ss * b_d) / det
        # Cancellation-free axial difference:
        # det * (V_d' - V_s') = (a_ss * b_d - a_dd * b_s) + gc * (b_s - b_d)
        dv_ds = ((a_ss * b_d - a_dd * b_s) + gc * (b_s - b_d)) / det
        i_ax_uA_cm2 = gc * dv_ds
        i_ax_nA = i_ax_uA_cm2 * jnp.asarray(area_cm2 * 1e3, dtype=v_s.dtype)
        spk = _spike_indicator(v_s_next, spike_thresh_mV, spike_mode, surrogate_beta)
        next_state = {"v_soma_mV": v_s_next, "v_dend_mV": v_d_next, "gates": next_gates}
        obs = {
            "v_soma_mV": v_s_next,
            "v_dend_mV": v_d_next,
            "spike": spk,
            "i_axial_nA": i_ax_nA,
        }
        return next_state, obs

    return init_fn, step_fn
