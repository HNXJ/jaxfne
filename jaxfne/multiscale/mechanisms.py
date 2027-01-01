"""Pure-JAX custom ion-channel, equation, and population interfaces."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import jax
import jax.numpy as jnp

_VALID_SPIKE_MODES = frozenset({"hard", "ste", "smooth"})
_VALID_INTEGRATORS = frozenset({"semi_implicit", "exponential_midpoint"})


def _as_float_array(value: Any, dtype: Any = None) -> jax.Array:
    arr = jnp.asarray(value)
    if jnp.issubdtype(arr.dtype, jnp.floating):
        return arr if dtype is None else arr.astype(dtype)
    target = (jnp.float64 if jax.config.read("jax_enable_x64") else jnp.float32) if dtype is None else dtype
    return arr.astype(target)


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
        v_s = _as_float_array(v_init_mV)
        gates = {ch.name: ch.init_gates(v_s, params.get(ch.name, {})) for ch in ch_tuple}
        state: dict[str, Any] = {"v_soma_mV": v_s, "gates": gates}
        if g_axial_mS_cm2 > 0.0:
            state["v_dend_mV"] = _as_float_array(v_init_mV, dtype=v_s.dtype)
        return state

    def step_fn(
        state: dict[str, Any],
        inputs: dict[str, jax.Array],
        dt_ms: float,
        params: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, jax.Array]]:
        v_s = _as_float_array(state["v_soma_mV"])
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
                v_d = jnp.asarray(state["v_dend_mV"], dtype=v_s.dtype)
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
                v_d = jnp.asarray(state["v_dend_mV"], dtype=v_s.dtype)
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


# CODATA 2018 gas constant and Faraday constant (exact SI definitions).
GAS_CONSTANT_J_MOL_K = 8.314462618
FARADAY_C_MOL = 96485.33212


def nernst_potential_mV(
    c_out_mM: float | jax.Array,
    c_in_mM: float | jax.Array,
    *,
    valence: int = 1,
    temperature_K: float = 310.15,
) -> jax.Array:
    """Exact Nernst equilibrium potential (mV): ``(R * T / (z * F)) * ln(c_out / c_in) * 1e3``."""
    z = int(valence)
    if z == 0:
        raise ValueError("valence must be non-zero")
    if float(temperature_K) <= 0.0:
        raise ValueError(f"temperature_K must be > 0, got {temperature_K}")
    c_out = _as_float_array(c_out_mM)
    c_in = jnp.asarray(c_in_mM, dtype=c_out.dtype)
    if not isinstance(c_out, jax.core.Tracer) and not isinstance(c_in, jax.core.Tracer):
        with jax.ensure_compile_time_eval():
            if not bool(jnp.all(c_out > 0.0) and jnp.all(c_in > 0.0)):
                raise ValueError("concentrations c_out_mM and c_in_mM must be strictly positive")
    rt_zf_mv = jnp.asarray((GAS_CONSTANT_J_MOL_K * float(temperature_K) / (z * FARADAY_C_MOL)) * 1e3, dtype=c_out.dtype)
    return rt_zf_mv * jnp.log(c_out / c_in)


@dataclass(frozen=True)
class IonPoolSpec:
    """Single-compartment exponential ionic concentration pool with dynamic Nernst potential."""

    ion_name: str
    valence: int
    c_rest_mM: float
    c_other_mM: float
    is_extracellular: bool
    tau_clear_ms: float
    flux_scale_mM_per_uA_cm2_ms: float
    temperature_K: float = 310.15
    c_min_mM: float = 1e-6

    def __post_init__(self) -> None:
        if not self.ion_name:
            raise ValueError("IonPoolSpec.ion_name must be non-empty")
        if int(self.valence) == 0:
            raise ValueError("IonPoolSpec.valence must be non-zero")
        if float(self.c_rest_mM) <= 0.0 or float(self.c_other_mM) <= 0.0 or float(self.c_min_mM) <= 0.0:
            raise ValueError("IonPoolSpec concentrations must be strictly positive")
        if float(self.tau_clear_ms) <= 0.0:
            raise ValueError(f"IonPoolSpec.tau_clear_ms must be > 0, got {self.tau_clear_ms}")
        if float(self.temperature_K) <= 0.0:
            raise ValueError(f"IonPoolSpec.temperature_K must be > 0, got {self.temperature_K}")


def step_ion_concentration(
    c_mM: jax.Array,
    i_ion_uA_cm2: jax.Array,
    dt_ms: float | jax.Array,
    spec: IonPoolSpec,
) -> tuple[jax.Array, jax.Array]:
    """Exact exponential step for an ionic pool returning ``(c_next_mM, e_rev_mV)``."""
    c = _as_float_array(c_mM)
    dtype = c.dtype
    dt = jnp.asarray(dt_ms, dtype=dtype)
    tau = jnp.asarray(spec.tau_clear_ms, dtype=dtype)
    c_rest = jnp.asarray(spec.c_rest_mM, dtype=dtype)
    c_other = jnp.asarray(spec.c_other_mM, dtype=dtype)
    gamma = jnp.asarray(spec.flux_scale_mM_per_uA_cm2_ms, dtype=dtype)
    c_inf = c_rest + tau * gamma * jnp.asarray(i_ion_uA_cm2, dtype=dtype)
    c_next = jnp.maximum(
        jnp.asarray(spec.c_min_mM, dtype=dtype),
        c_inf + (c - c_inf) * jnp.exp(-dt / tau),
    )
    if spec.is_extracellular:
        e_rev = nernst_potential_mV(c_next, c_other, valence=spec.valence, temperature_K=spec.temperature_K)
    else:
        e_rev = nernst_potential_mV(c_other, c_next, valence=spec.valence, temperature_K=spec.temperature_K)
    return c_next, e_rev


def step_neurotransmitter_pool(
    nt_mM: jax.Array,
    r_occ: jax.Array,
    drive_release: jax.Array,
    dt_ms: float | jax.Array,
    *,
    tau_clear_ms: float | jax.Array = 2.0,
    release_gain_mM: float | jax.Array = 1.0,
    alpha_per_mM_ms: float | jax.Array = 1.1,
    beta_per_ms: float | jax.Array = 0.19,
) -> tuple[jax.Array, jax.Array]:
    """Exponential cleft neurotransmitter clearance coupled to two-state receptor occupancy.

    Returns ``(nt_next_mM, r_next)`` with ``r_next`` unconditionally bounded in ``[0, 1]``.
    """
    nt = _as_float_array(nt_mM)
    dtype = nt.dtype
    r = jnp.asarray(r_occ, dtype=dtype)
    dt = jnp.asarray(dt_ms, dtype=dtype)
    tau = jnp.asarray(tau_clear_ms, dtype=dtype)
    gain = jnp.asarray(release_gain_mM, dtype=dtype)
    alpha = jnp.asarray(alpha_per_mM_ms, dtype=dtype)
    beta = jnp.asarray(beta_per_ms, dtype=dtype)

    nt_next = jnp.maximum(
        jnp.asarray(0.0, dtype=dtype),
        nt * jnp.exp(-dt / tau) + gain * jnp.asarray(drive_release, dtype=dtype),
    )
    rate = alpha * nt_next + beta
    safe_rate = jnp.where(rate > jnp.asarray(1e-12, dtype=dtype), rate, jnp.asarray(1.0, dtype=dtype))
    r_inf = jnp.where(rate > jnp.asarray(1e-12, dtype=dtype), (alpha * nt_next) / safe_rate, jnp.zeros_like(r))
    r_next = jnp.clip(r_inf + (r - r_inf) * jnp.exp(-rate * dt), 0.0, 1.0)
    return nt_next, r_next


def simulate_voltage_clamp(
    channels: tuple[ChannelSpec, ...] | list[ChannelSpec],
    v_cmd_mV: jax.Array,
    dt_ms: float,
    *,
    c_m_uF_cm2: float = 1.0,
    g_leak_mS_cm2: float = 0.3,
    e_leak_mV: float = -65.0,
    area_cm2: float = 1e-4,
    r_series_mohm: float = 0.0,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Pure-JAX patch/voltage-clamp protocol with optional series resistance ``R_s`` (MOhm).

    When ``r_series_mohm == 0.0`` (ideal clamp), ``v_m = v_cmd`` and
    ``i_clamp_nA = i_leak_nA + sum(i_channels_nA) + i_cap_nA``.
    When ``r_series_mohm > 0.0``, couples membrane voltage to ``v_cmd`` via
    ``g_clamp = 1e-3 / (r_series_mohm * area_cm2)`` (mS/cm^2) so
    ``i_clamp_nA = (v_cmd - v_m) / r_series_mohm`` exactly.
    """
    if float(dt_ms) <= 0.0:
        raise ValueError(f"dt_ms must be > 0, got {dt_ms}")
    if float(c_m_uF_cm2) <= 0.0:
        raise ValueError(f"c_m_uF_cm2 must be > 0, got {c_m_uF_cm2}")
    if float(area_cm2) <= 0.0:
        raise ValueError(f"area_cm2 must be > 0, got {area_cm2}")
    if float(r_series_mohm) < 0.0:
        raise ValueError(f"r_series_mohm must be >= 0, got {r_series_mohm}")

    v_cmd = _as_float_array(v_cmd_mV)
    if v_cmd.ndim != 1 or v_cmd.shape[0] < 1:
        raise ValueError(f"v_cmd_mV must be non-empty 1D [T], got shape {v_cmd.shape}")
    dtype = v_cmd.dtype
    dt = jnp.asarray(dt_ms, dtype=dtype)
    cm = jnp.asarray(c_m_uF_cm2, dtype=dtype)
    gl = jnp.asarray(g_leak_mS_cm2, dtype=dtype)
    el = jnp.asarray(e_leak_mV, dtype=dtype)
    area_scale = jnp.asarray(area_cm2 * 1e3, dtype=dtype)  # (uA/cm^2) * area_scale -> nA
    ch_tuple = tuple(channels)
    p = {} if params is None else params

    v0 = v_cmd[0]
    g0 = {ch.name: ch.init_gates(v0, p.get(ch.name, {})) for ch in ch_tuple}
    ideal = float(r_series_mohm) == 0.0
    g_clamp = jnp.asarray(0.0 if ideal else 1e-3 / (float(r_series_mohm) * float(area_cm2)), dtype=dtype)
    r_s = jnp.asarray(float(r_series_mohm), dtype=dtype)

    def _step(carry: tuple[jax.Array, dict[str, jax.Array]], vc: jax.Array):
        v_prev, gates_prev = carry
        next_gates: dict[str, jax.Array] = {}
        g_ch: dict[str, jax.Array] = {}
        g_tot = gl
        ge_tot = gl * el
        for ch in ch_tuple:
            ch_p = p.get(ch.name, {})
            gv = ch.step_gates(gates_prev[ch.name], v_prev, dt_ms, ch_p)
            next_gates[ch.name] = gv
            cond = ch.conductance(gv, v_prev, ch_p)
            g_ch[ch.name] = cond
            g_tot = g_tot + cond
            ge_tot = ge_tot + cond * jnp.asarray(ch.e_rev_mV, dtype=dtype)

        if ideal:
            v_next = vc
            i_cap = cm * ((vc - v_prev) / dt) * area_scale
            i_leak = gl * (v_next - el) * area_scale
            i_ch = {
                ch.name: g_ch[ch.name] * (v_next - jnp.asarray(ch.e_rev_mV, dtype=dtype)) * area_scale
                for ch in ch_tuple
            }
            i_clamp = i_leak + i_cap
            for arr in i_ch.values():
                i_clamp = i_clamp + arr
        else:
            v_next = (cm * v_prev + dt * (ge_tot + g_clamp * vc)) / (cm + dt * (g_tot + g_clamp))
            i_leak = gl * (v_next - el) * area_scale
            i_ch = {
                ch.name: g_ch[ch.name] * (v_next - jnp.asarray(ch.e_rev_mV, dtype=dtype)) * area_scale
                for ch in ch_tuple
            }
            i_clamp = (vc - v_next) / r_s

        out = {
            "v_m_mV": v_next,
            "i_clamp_nA": i_clamp,
            "i_leak_nA": i_leak,
            "i_channels_nA": i_ch,
            "g_channels_mS_cm2": g_ch,
        }
        return (v_next, next_gates), out

    _, trace = jax.lax.scan(_step, (v0, g0), v_cmd)
    return trace


ION_NERNST_RULE_NAME = "ion_nernst_k_accumulation"


def register_ion_nernst_hdp_rule(name: str = ION_NERNST_RULE_NAME) -> Any:
    """Register a per-neuron extracellular ``[K+]_o`` Nernst-shift rule on ``jaxfne.hdp_rule``.

    Tracks ``aux = [k_out_mM, prev_bias]`` per neuron. Each spike raises ``[K+]_o`` by
    ``delta_k_mM`` while clearing exponentially toward ``k_rest_mM`` with ``tau_k_ms``.
    The Nernst shift ``dE_K = E_K(k_out) - E_K(k_rest)`` modulates ``drive_bias`` by
    ``gain_bias_per_mV * dE_K`` (reducing identically to zero when either gain or delta is 0).
    """
    from ..hdp_rule import HDPRuleContext, HDPRuleDescriptor, HDPRuleUpdate, _REGISTRY, register_hdp_rule

    if name in _REGISTRY:
        return _REGISTRY[name][0]

    def _step(ctx: HDPRuleContext) -> HDPRuleUpdate:
        p = ctx.rule_params
        dtype = ctx.v.dtype
        dt = ctx.dt
        k_rest = jnp.asarray(p["k_rest_mM"], dtype=dtype)
        k_in = jnp.asarray(p["k_in_mM"], dtype=dtype)
        tau_k = jnp.asarray(p["tau_k_ms"], dtype=dtype)
        delta_k = jnp.asarray(p["delta_k_mM"], dtype=dtype)
        gain = jnp.asarray(p["gain_bias_per_mV"], dtype=dtype)
        temp_k = float(p["temperature_K"])

        k_prev = jnp.where(ctx.aux[:, 0] > 0.0, ctx.aux[:, 0], k_rest)
        prev_bias = ctx.aux[:, 1]
        k_next = jnp.maximum(
            jnp.asarray(1e-6, dtype=dtype),
            k_rest + (k_prev - k_rest) * jnp.exp(-dt / tau_k) + ctx.spikes.astype(dtype) * delta_k,
        )
        e_now = nernst_potential_mV(k_next, k_in, valence=1, temperature_K=temp_k)
        e_rest = nernst_potential_mV(k_rest, k_in, valence=1, temperature_K=temp_k)
        bias_next = gain * (e_now - e_rest)
        j_aux = jnp.stack([k_next - ctx.aux[:, 0], bias_next - prev_bias], axis=-1)
        return HDPRuleUpdate(
            dH=jnp.zeros_like(ctx.H),
            j_aux=j_aux,
            j_theta={"drive_bias": bias_next - prev_bias},
        )

    desc = HDPRuleDescriptor(
        name=name,
        h_coords=("H",),
        theta_targets=("drive_bias",),
        aux_coords=("k_out_mM", "prev_bias"),
        aux_layout="per_neuron",
        scope="node",
        b_bounds=(-float("inf"), float("inf")),
        default_params={
            "k_rest_mM": 3.5,
            "k_in_mM": 140.0,
            "tau_k_ms": 500.0,
            "delta_k_mM": 0.05,
            "gain_bias_per_mV": 0.0,
            "temperature_K": 310.15,
        },
    )
    register_hdp_rule(desc, _step)
    return desc
