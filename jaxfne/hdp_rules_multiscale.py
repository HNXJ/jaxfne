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
    - Accumulates spikes across ``macro_stride`` micro-steps and computes mean firing rate
      (Hz) across ``micro_mask`` neurons at each macro update,
    - Pushes the rate into a circular delay ring buffer of length ``max(1, delay_steps)``
      (indexed in macro strides, giving exact ``delay_steps * macro_stride * dt`` lag),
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
    buf_len = max(1, int(delay_steps))
    aux_coords = tuple(
        [f"m_{i}" for i in range(n_macro_state)]
        + [f"ring_{i}" for i in range(buf_len)]
        + ["step_idx", "prev_bias", "spike_accum"]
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
        step_spikes = jnp.sum(ctx.spikes * m_mask_arr)

        macro_flat = ctx.aux[:n_macro_state]
        ring = ctx.aux[n_macro_state : n_macro_state + buf_len]
        step_idx = jnp.round(ctx.aux[n_macro_state + buf_len]).astype(jnp.int32)
        prev_bias = ctx.aux[n_macro_state + buf_len + 1]
        spike_accum = ctx.aux[n_macro_state + buf_len + 2] + step_spikes

        macro_st = jnp.reshape(macro_flat, shape)
        macro_dt_ms = ctx.dt * jnp.asarray(float(macro_stride), dtype=dtype)
        macro_params: dict[str, Any] = p["macro_params"] or {}

        def _do_macro(args: tuple[jax.Array, jax.Array, jax.Array]):
            st, r_buf, s_acc = args
            elapsed_dt_ms = jnp.where(step_idx == 0, ctx.dt, macro_dt_ms)
            rate_hz = s_acc / (n_m * elapsed_dt_ms * jnp.asarray(1e-3, dtype=dtype))
            macro_idx = step_idx // macro_stride
            slot = macro_idx % buf_len
            delayed_rate = jnp.where(delay_steps == 0, rate_hz, r_buf[slot])
            r_next = r_buf if delay_steps == 0 else r_buf.at[slot].set(rate_hz)
            st_n, obs = macro_spec.step_fn(st, {macro_input_key: delayed_rate}, macro_dt_ms, macro_params)
            return (
                jnp.reshape(st_n, (n_macro_state,)),
                r_next,
                jnp.asarray(obs[output_key], dtype=dtype),
                jnp.asarray(0.0, dtype=dtype),
            )

        def _hold_macro(args: tuple[jax.Array, jax.Array, jax.Array]):
            st, r_buf, s_acc = args
            w_val = jnp.asarray(p["w_fb"], dtype=dtype)
            has_w = jnp.abs(w_val) > jnp.asarray(1e-12, dtype=dtype)
            safe_w = jnp.where(has_w, w_val, jnp.asarray(1.0, dtype=dtype))
            fb_prev = jnp.where(has_w, prev_bias / safe_w, jnp.asarray(0.0, dtype=dtype))
            return jnp.reshape(st, (n_macro_state,)), r_buf, fb_prev, s_acc

        macro_next_flat, ring_next, fb_raw, accum_next = jax.lax.cond(
            (step_idx % macro_stride) == 0,
            _do_macro,
            _hold_macro,
            (macro_st, ring, spike_accum),
        )
        w_fb = jnp.asarray(p["w_fb"], dtype=dtype)
        target_bias = w_fb * fb_raw
        jb = (target_bias - prev_bias) * t_mask_arr

        next_aux = jnp.concatenate(
            [
                macro_next_flat,
                ring_next,
                jnp.asarray([(step_idx + 1).astype(dtype), target_bias, accum_next], dtype=dtype),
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
