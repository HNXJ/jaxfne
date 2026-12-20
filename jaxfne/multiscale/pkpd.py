"""Modular, drug-agnostic pharmacokinetic (PK) and pharmacodynamic (PD) operators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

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


def validate_pk_params(params: CompartmentPKParams) -> None:
    """Eagerly validate positivity and finiteness of ``CompartmentPKParams``."""
    A = jnp.asarray(params.rate_matrix_per_s)
    V = jnp.asarray(params.volumes_L)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] < 1:
        raise ValueError(f"rate_matrix_per_s must be square (K, K) with K>=1, got {A.shape}")
    if V.shape != (A.shape[0],):
        raise ValueError(f"volumes_L must have shape ({A.shape[0]},), got {V.shape}")
    if not isinstance(A, jax.core.Tracer) and not bool(jnp.all(jnp.isfinite(A))):
        raise ValueError("rate_matrix_per_s must be finite")
    if not isinstance(V, jax.core.Tracer) and (not bool(jnp.all(jnp.isfinite(V))) or not bool(jnp.all(V > 0.0))):
        raise ValueError("volumes_L must be finite and strictly positive")
    if params.input_scale < 0.0 or not jnp.isfinite(params.input_scale):
        raise ValueError(f"input_scale must be finite and >= 0, got {params.input_scale}")
    if params.k_e0_per_s < 0.0 or not jnp.isfinite(params.k_e0_per_s):
        raise ValueError(f"k_e0_per_s must be finite and >= 0, got {params.k_e0_per_s}")


def step_compartment_pk(
    state: jax.Array,
    infusion_rate: jax.Array,
    dt_s: float,
    params: CompartmentPKParams,
) -> tuple[jax.Array, jax.Array]:
    """Advance ``(K + 1,)`` PK+effect-site state by ``dt_s`` seconds using RK4.

    ``state[:K]`` holds compartment amounts/concentrations; ``state[K]`` holds ``c_e``.
    """
    A = jnp.asarray(params.rate_matrix_per_s, dtype=state.dtype)
    V1 = jnp.asarray(params.volumes_L[0], dtype=state.dtype)
    K = A.shape[0]
    dt = jnp.asarray(dt_s, dtype=state.dtype)
    k_e0 = jnp.asarray(params.k_e0_per_s, dtype=state.dtype)
    inp = jnp.asarray(params.input_scale, dtype=state.dtype) * jnp.asarray(infusion_rate, dtype=state.dtype) / V1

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


def hill_occupancy(
    c_e: jax.Array,
    ec50: jax.Array | float,
    hill_n: jax.Array | float = 1.0,
    e_max: jax.Array | float = 1.0,
) -> jax.Array:
    """Compute bounded Hill receptor occupancy ``e_max * c_e^n / (ec50^n + c_e^n)``."""
    c_pos = jnp.maximum(c_e, 0.0)
    ec = jnp.maximum(jnp.asarray(ec50, dtype=c_pos.dtype), 1e-12)
    n = jnp.asarray(hill_n, dtype=c_pos.dtype)
    safe_c = jnp.where(c_pos > 0.0, c_pos, jnp.ones_like(c_pos))
    c_pow = jnp.where(c_pos > 0.0, safe_c ** n, jnp.zeros_like(c_pos))
    ec_pow = ec ** n
    return jnp.asarray(e_max, dtype=c_pos.dtype) * (c_pow / (ec_pow + c_pow))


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
        next_state, c_e = step_compartment_pk(state, infusion, step_dt_ms * 1e-3, pk_params)
        obs: dict[str, jax.Array] = {"c_effect": c_e}
        for target_name, spec in pd_targets.items():
            ec50 = node_params[spec["ec50_key"]] if "ec50_key" in spec else spec["ec50"]
            gain = node_params[spec["gain_key"]] if "gain_key" in spec else spec["gain"]
            occ = hill_occupancy(c_e, ec50, spec.get("hill_n", 1.0), spec.get("e_max", 1.0))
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
