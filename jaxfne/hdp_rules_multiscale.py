"""Bidirectional multirate macroscopic coupling via registered H-State rules."""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .hdp_rule import HDPRuleContext, HDPRuleDescriptor, HDPRuleUpdate, register_hdp_rule
from .multiscale.mechanisms import CustomPopulationSpec


def _require_int(name: str, value: Any, *, min_value: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {min_value}, got {value!r}")
    out = int(value)
    if out < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {out}")
    return out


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
    n_macro_state = _require_int("n_macro_state", n_macro_state, min_value=1)
    delay_steps = _require_int("delay_steps", delay_steps, min_value=0)
    macro_stride = _require_int("macro_stride", macro_stride, min_value=1)
    if macro_state_shape is None:
        shape = (n_macro_state,)
    else:
        shape = tuple(_require_int("macro_state_shape dim", d, min_value=1) for d in macro_state_shape)
        if math.prod(shape) != n_macro_state:
            raise ValueError(
                f"macro_state_shape {shape} has product {math.prod(shape)}, "
                f"expected n_macro_state={n_macro_state}"
            )
    buf_len = max(1, delay_steps)
    aux_coords = tuple(
        [f"m_{i}" for i in range(n_macro_state)]
        + [f"ring_{i}" for i in range(buf_len)]
        + ["fb_raw", "ring_slot", "started", "step_idx", "prev_bias", "spike_accum"]
    )

    def _step(ctx: HDPRuleContext) -> HDPRuleUpdate:
        p = ctx.rule_params
        dtype = ctx.v.dtype

        m_mask = p["micro_mask"]
        if m_mask is None:
            m_mask_arr = jnp.ones((ctx.n_neurons,), dtype=dtype)
        else:
            m_mask_arr = jnp.asarray(m_mask, dtype=dtype)
            if m_mask_arr.shape != (ctx.n_neurons,):
                raise ValueError(
                    f"micro_mask must have shape ({ctx.n_neurons},), got {m_mask_arr.shape}"
                )
        t_mask = p["target_mask"]
        if t_mask is None:
            t_mask_arr = jnp.ones((ctx.n_neurons,), dtype=dtype)
        else:
            t_mask_arr = jnp.asarray(t_mask, dtype=dtype)
            if t_mask_arr.shape != (ctx.n_neurons,):
                raise ValueError(
                    f"target_mask must have shape ({ctx.n_neurons},), got {t_mask_arr.shape}"
                )

        n_m = jnp.maximum(jnp.sum(m_mask_arr), jnp.asarray(1.0, dtype=dtype))
        step_spikes = jnp.sum(ctx.spikes * m_mask_arr)

        macro_flat = ctx.aux[:n_macro_state]
        ring = ctx.aux[n_macro_state : n_macro_state + buf_len]
        base = n_macro_state + buf_len
        fb_prev_raw = ctx.aux[base]
        ring_slot = jnp.round(ctx.aux[base + 1]).astype(jnp.int32)
        started = ctx.aux[base + 2]
        phase = jnp.round(ctx.aux[base + 3]).astype(jnp.int32)
        prev_bias = ctx.aux[base + 4]
        spike_accum = ctx.aux[base + 5] + step_spikes

        macro_st = jnp.reshape(macro_flat, shape)
        macro_dt_ms = ctx.dt * jnp.asarray(float(macro_stride), dtype=dtype)
        macro_params: dict[str, Any] = p["macro_params"] or {}

        def _do_macro(args: tuple[jax.Array, jax.Array, jax.Array]):
            st, r_buf, s_acc = args
            elapsed_dt_ms = jnp.where(started < jnp.asarray(0.5, dtype=dtype), ctx.dt, macro_dt_ms)
            rate_hz = s_acc / (n_m * elapsed_dt_ms * jnp.asarray(1e-3, dtype=dtype))
            slot = ring_slot % buf_len
            delayed_rate = jnp.where(delay_steps == 0, rate_hz, r_buf[slot])
            r_next = r_buf if delay_steps == 0 else r_buf.at[slot].set(rate_hz)
            st_n, obs = macro_spec.step_fn(st, {macro_input_key: delayed_rate}, elapsed_dt_ms, macro_params)
            next_slot = jnp.asarray(0, dtype=jnp.int32) if delay_steps == 0 else (slot + 1) % buf_len
            return (
                jnp.reshape(st_n, (n_macro_state,)),
                r_next,
                jnp.asarray(obs[output_key], dtype=dtype),
                next_slot,
                jnp.asarray(1.0, dtype=dtype),
                jnp.asarray(0.0, dtype=dtype),
            )

        def _hold_macro(args: tuple[jax.Array, jax.Array, jax.Array]):
            st, r_buf, s_acc = args
            return (
                jnp.reshape(st, (n_macro_state,)),
                r_buf,
                fb_prev_raw,
                ring_slot % buf_len,
                started,
                s_acc,
            )

        macro_next_flat, ring_next, fb_raw, slot_next, started_next, accum_next = jax.lax.cond(
            (phase % macro_stride) == 0,
            _do_macro,
            _hold_macro,
            (macro_st, ring, spike_accum),
        )
        w_fb = jnp.asarray(p["w_fb"], dtype=dtype)
        zero_w = w_fb == jnp.asarray(0.0, dtype=dtype)
        safe_fb = jnp.where(zero_w, jnp.asarray(0.0, dtype=dtype), fb_raw)
        target_bias = jnp.where(zero_w, jnp.asarray(0.0, dtype=dtype), w_fb * safe_fb)
        jb = (target_bias - prev_bias) * t_mask_arr
        next_phase = (phase + 1) % macro_stride

        next_aux = jnp.concatenate(
            [
                macro_next_flat,
                ring_next,
                jnp.asarray(
                    [
                        fb_raw,
                        slot_next.astype(dtype),
                        started_next,
                        next_phase.astype(dtype),
                        target_bias,
                        accum_next,
                    ],
                    dtype=dtype,
                ),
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
