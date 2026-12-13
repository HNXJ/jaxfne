"""Bidirectional multirate macroscopic coupling via registered H-State rules."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from .hdp_rule import HDPRuleContext, HDPRuleDescriptor, HDPRuleUpdate, register_hdp_rule
from .multiscale.mechanisms import CustomPopulationSpec


def register_macro_bridge_rule(
    name: str,
    macro_spec: CustomPopulationSpec,
    *,
    n_macro_state: int,
    macro_state_shape: tuple[int, ...] | None = None,
    delay_steps: int = 0,
    macro_stride: int = 1,
    macro_input_key: str = "micro_rate_hz",
    output_key: str = "feedback",
) -> HDPRuleDescriptor:
    """Register an H-State rule coupling spiking microcircuits bidirectionally to any ``CustomPopulationSpec``.

    At each biophysical step:
    - Computes mean firing rate (Hz) across ``micro_mask`` neurons,
    - Pushes the rate into a circular delay ring buffer of length ``delay_steps + 1``,
    - Advances ``macro_spec.step_fn`` every ``macro_stride`` steps (multirate),
    - Injects ``w_fb * obs[output_key]`` into ``drive_bias`` on ``target_mask`` neurons.
    """
    if n_macro_state < 1:
        raise ValueError(f"n_macro_state must be >= 1, got {n_macro_state}")
    if delay_steps < 0:
        raise ValueError(f"delay_steps must be >= 0, got {delay_steps}")
    if macro_stride < 1:
        raise ValueError(f"macro_stride must be >= 1, got {macro_stride}")
    shape = (int(n_macro_state),) if macro_state_shape is None else tuple(macro_state_shape)
    buf_len = int(delay_steps) + 1
    aux_coords = tuple(
        [f"m_{i}" for i in range(n_macro_state)]
        + [f"ring_{i}" for i in range(buf_len)]
        + ["step_idx", "prev_bias"]
    )

    def _step(ctx: HDPRuleContext) -> HDPRuleUpdate:
        p = ctx.rule_params
        dtype = ctx.v.dtype

        m_mask = p["micro_mask"]
        if m_mask is None:
            m_mask_arr = jnp.ones((ctx.n_neurons,), dtype=dtype)
        else:
            m_mask_arr = jnp.asarray(m_mask, dtype=dtype)
        t_mask = p["target_mask"]
        if t_mask is None:
            t_mask_arr = jnp.ones((ctx.n_neurons,), dtype=dtype)
        else:
            t_mask_arr = jnp.asarray(t_mask, dtype=dtype)

        n_m = jnp.maximum(jnp.sum(m_mask_arr), jnp.asarray(1.0, dtype=dtype))
        rate_hz = jnp.sum(ctx.spikes * m_mask_arr) / (n_m * ctx.dt * jnp.asarray(1e-3, dtype=dtype))

        macro_flat = ctx.aux[:n_macro_state]
        ring = ctx.aux[n_macro_state : n_macro_state + buf_len]
        step_idx = jnp.round(ctx.aux[n_macro_state + buf_len]).astype(jnp.int32)
        prev_bias = ctx.aux[n_macro_state + buf_len + 1]

        write_slot = step_idx % buf_len
        ring_next = ring.at[write_slot].set(rate_hz)
        read_slot = (step_idx - delay_steps) % buf_len
        delayed_rate = jnp.where(delay_steps == 0, rate_hz, ring_next[read_slot])

        macro_st = jnp.reshape(macro_flat, shape)
        macro_dt_ms = ctx.dt * jnp.asarray(float(macro_stride), dtype=dtype)
        macro_params: dict[str, Any] = p["macro_params"] or {}

        def _do_macro(st: jax.Array) -> tuple[jax.Array, jax.Array]:
            st_n, obs = macro_spec.step_fn(st, {macro_input_key: delayed_rate}, macro_dt_ms, macro_params)
            return jnp.reshape(st_n, (n_macro_state,)), jnp.asarray(obs[output_key], dtype=dtype)

        def _hold_macro(st: jax.Array) -> tuple[jax.Array, jax.Array]:
            # Re-evaluate observable without advancing state on off-stride steps
            return jnp.reshape(st, (n_macro_state,)), prev_bias / jnp.where(
                jnp.abs(jnp.asarray(p["w_fb"], dtype=dtype)) > 1e-12,
                jnp.asarray(p["w_fb"], dtype=dtype),
                jnp.asarray(1.0, dtype=dtype),
            )

        macro_next_flat, fb_raw = jax.lax.cond(
            (step_idx % macro_stride) == 0, _do_macro, _hold_macro, macro_st
        )
        w_fb = jnp.asarray(p["w_fb"], dtype=dtype)
        target_bias = w_fb * fb_raw
        jb = (target_bias - prev_bias) * t_mask_arr

        next_aux = jnp.concatenate(
            [
                macro_next_flat,
                ring_next,
                jnp.asarray([(step_idx + 1).astype(dtype), target_bias], dtype=dtype),
            ],
            axis=0,
        )
        return HDPRuleUpdate(
            dH=jnp.zeros_like(ctx.H),
            j_aux=next_aux - ctx.aux,
            j_theta={"drive_bias": jb},
        )

    descriptor = HDPRuleDescriptor(
        name=name,
        h_coords=("H",),
        theta_targets=("drive_bias",),
        aux_coords=aux_coords,
        aux_layout="scalar",
        scope="node",
        b_bounds=(-float("inf"), float("inf")),
        default_params={
            "w_fb": 0.0,
            "micro_mask": None,
            "target_mask": None,
            "macro_params": None,
        },
    )
    register_hdp_rule(descriptor, _step)
    return descriptor
