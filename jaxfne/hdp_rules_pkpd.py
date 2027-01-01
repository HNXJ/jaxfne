"""Drug-agnostic PK/PD modulation as a registered H-State rule (``pkpd_modulation``).

Follows the ``QuantityKind`` (``B -> R -> E``) grammar:
- ``B`` (baseline): base synaptic weights and intrinsic excitability,
- ``R`` (relative): Hill receptor occupancy ``occ in [0, 1]`` driven by effect-site
  concentration ``c_e(t)`` from a 1..3-compartment linear PK ODE,
- ``E`` (effective): multiplicative modulation ``w_eff = w_base * (1 + gain_w * occ)``
  on targeted edges (default: inhibitory edges ``~ctx.exc_mask``) and optional
  additive ``drive_bias`` modulation ``gain_bias * occ`` on targeted neurons.

Lower-bound modeling constraint:
  Because incremental multiplicative updates ``(w_scale_next / w_scale_prev) - 1``
  require strictly positive scaling factors for reversible washout and recovery,
  ``w_scale_next`` is clamped from below at ``min_w_scale > 0`` (default ``1e-4``,
  matching ``w_bounds = (1e-4, 50.0)``). Consequently, ``pkpd_modulation`` cannot
  represent exact zero conductance (``w_eff == 0``) or sign inversion
  (``gain_w * occ <= -1``); strong inhibition saturates at ``min_w_scale * |w_base|``.
  When ``w_bounds`` clips targeted edges, ``aux[5]`` stores the effective applied
  scale ratio so washout recovers ``w_base`` exactly for single or homogeneous-
  baseline targeted edges (for heterogeneous baselines where only a subset clips,
  the mean effective ratio across targeted edges is stored because ``aux`` is scalar).
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from .hdp_rule import HDPRuleContext, HDPRuleDescriptor, HDPRuleUpdate, register_hdp_rule
from .multiscale.pkpd import (
    CompartmentPKParams,
    allosteric_modulation,
    hill_occupancy,
    step_compartment_pk,
    validate_pk_params,
)
from .validation import _asarray_fixed, _holds_tracer

PKPD_RULE_NAME = "pkpd_modulation"
_W_BOUNDS = (1e-4, 50.0)


def _step(ctx: HDPRuleContext) -> HDPRuleUpdate:
    p = ctx.rule_params
    raw_min_scale = p.get("min_w_scale", 1e-4)
    if _holds_tracer(raw_min_scale):
        ms_arr = jnp.asarray(raw_min_scale)
        if (
            ms_arr.ndim != 0
            or jnp.issubdtype(ms_arr.dtype, jnp.bool_)
            or jnp.issubdtype(ms_arr.dtype, jnp.complexfloating)
        ):
            min_scale_bad = True
        else:
            try:
                min_scale_bad = not bool(jnp.isfinite(ms_arr) & (ms_arr > 0.0))
            except jax.errors.ConcretizationTypeError:
                min_scale_bad = False
    else:
        min_scale_dtype = getattr(raw_min_scale, "dtype", None)
        min_scale_ndim = getattr(raw_min_scale, "ndim", None)
        min_scale_kind = None
        if min_scale_dtype is not None:
            try:
                min_scale_kind = np.dtype(min_scale_dtype).kind
            except TypeError:
                min_scale_kind = None
        if (
            isinstance(
                raw_min_scale,
                (bool, np.bool_, str, bytes, bytearray, complex, np.complexfloating),
            )
            or (min_scale_ndim is not None and min_scale_ndim != 0)
            or min_scale_kind in ("b", "c", "U", "S", "O")
        ):
            min_scale_bad = True
        else:
            try:
                with jax.ensure_compile_time_eval():
                    min_scale_val = float(raw_min_scale)
                min_scale_bad = not (math.isfinite(min_scale_val) and min_scale_val > 0.0)
            except (TypeError, ValueError, OverflowError):
                min_scale_bad = True
    if min_scale_bad:
        raise ValueError(
            "pkpd_modulation requires finite, strictly positive min_w_scale "
            f"for reversible ratio updates, got {raw_min_scale!r}"
        )
    dt_s = ctx.dt * jnp.asarray(1e-3, dtype=ctx.v.dtype)

    # Validate raw PK params before casting/converting (preserving compile-time checks inside jit)
    raw_rate_mat = p["rate_matrix_per_s"]
    raw_volumes = p["volumes_L"]
    validate_pk_params(
        CompartmentPKParams(
            rate_matrix_per_s=raw_rate_mat,
            input_scale=p["input_scale"],
            k_e0_per_s=p["k_e0_per_s"],
            volumes_L=raw_volumes,
        )
    )
    rate_mat = _asarray_fixed(raw_rate_mat, dtype=ctx.v.dtype)
    volumes = _asarray_fixed(raw_volumes, dtype=ctx.v.dtype)
    k_comp = int(rate_mat.shape[0])
    if k_comp < 1 or k_comp > 3:
        raise ValueError(
            f"pkpd_modulation supports 1..3-compartment rate_matrix_per_s, got K={k_comp}"
        )

    # Unpack 3-compartment PK + effect-site state from aux[0:4]; pad K < 3 with decoupled dummies
    pk_state = ctx.aux[:4]
    if k_comp < 3:
        padded_rate = jnp.zeros((3, 3), dtype=ctx.v.dtype)
        rate_mat = padded_rate.at[:k_comp, :k_comp].set(rate_mat)
        padded_vols = jnp.ones((3,), dtype=ctx.v.dtype)
        volumes = padded_vols.at[:k_comp].set(volumes)
    pk_params = CompartmentPKParams(
        rate_matrix_per_s=rate_mat,
        input_scale=p["input_scale"],
        k_e0_per_s=p["k_e0_per_s"],
        volumes_L=volumes,
    )
    infusion = jnp.asarray(p["infusion_rate"], dtype=ctx.v.dtype)
    pk_next, c_e = step_compartment_pk(
        pk_state,
        infusion,
        dt_s,
        pk_params,
        integrator=p.get("pk_integrator", "rk4"),
    )

    occ = hill_occupancy(
        c_e,
        p["ec50"],
        p["hill_n"],
        e_max=1.0,
        grad_mode=p["grad_mode"],
        c_eps=p["c_eps"],
    )
    min_w_scale = jnp.asarray(raw_min_scale, dtype=ctx.v.dtype)
    w_scale_next = jnp.maximum(
        allosteric_modulation(1.0, occ, p["gain_w"], mode="multiplicative"),
        min_w_scale,
    )
    w_scale_prev = jnp.where(ctx.aux[5] > 0.0, ctx.aux[5], jnp.asarray(1.0, dtype=ctx.v.dtype))

    # Multiplicative edge-weight update preserving w_base without drift
    edge_mask = p["target_edge_mask"]
    if edge_mask is None:
        edge_mask = ~ctx.exc_mask
    else:
        edge_mask = jnp.asarray(edge_mask, dtype=bool)
    mag = jnp.abs(ctx.w)
    ratio = w_scale_next / w_scale_prev
    ratio_delta = ratio - jnp.asarray(1.0, dtype=ctx.v.dtype)
    jw_unclipped = mag * ratio_delta
    w_target = mag * ratio
    w_lo = jnp.asarray(_W_BOUNDS[0], dtype=ctx.v.dtype)
    w_hi = jnp.asarray(_W_BOUNDS[1], dtype=ctx.v.dtype)
    w_clipped = jnp.clip(w_target, w_lo, w_hi)
    was_clipped = edge_mask & (w_target != w_clipped)
    jw = jnp.where(edge_mask, jnp.where(was_clipped, w_clipped - mag, jw_unclipped), jnp.zeros_like(mag))
    safe_mag = jnp.where(mag > 0.0, mag, jnp.ones_like(mag))
    eff_scale_e = jnp.where(
        was_clipped & (mag > 0.0),
        w_scale_prev * (w_clipped / safe_mag),
        w_scale_next,
    )
    any_target = jnp.any(edge_mask)
    any_clipped = jnp.any(was_clipped)
    target_count = jnp.maximum(jnp.sum(edge_mask.astype(ctx.v.dtype)), jnp.asarray(1.0, dtype=ctx.v.dtype))
    mean_eff_scale = jnp.sum(jnp.where(edge_mask, eff_scale_e, jnp.zeros_like(eff_scale_e))) / target_count
    w_scale_stored = jnp.where(any_target & any_clipped, mean_eff_scale, w_scale_next)

    # Optional additive drive_bias modulation (delta relative to previous step)
    prev_occ = ctx.aux[4]
    gain_b = jnp.asarray(p["gain_bias"], dtype=ctx.v.dtype)
    neuron_mask = p["target_neuron_mask"]
    if neuron_mask is None:
        n_mask = jnp.ones((ctx.n_neurons,), dtype=ctx.v.dtype)
    else:
        n_mask = jnp.asarray(neuron_mask, dtype=ctx.v.dtype)
    jb = gain_b * (occ - prev_occ) * n_mask

    next_aux = jnp.concatenate(
        [pk_next, jnp.asarray([occ, w_scale_stored], dtype=ctx.v.dtype)], axis=0
    )
    return HDPRuleUpdate(
        dH=jnp.zeros_like(ctx.H),
        j_aux=next_aux - ctx.aux,
        j_theta={"edge_weight": jw, "drive_bias": jb},
    )


register_hdp_rule(
    HDPRuleDescriptor(
        name=PKPD_RULE_NAME,
        h_coords=("H",),
        theta_targets=("edge_weight", "drive_bias"),
        aux_coords=("c1", "c2", "c3", "ce", "occ", "w_scale_prev"),
        aux_layout="scalar",
        scope="node",
        w_bounds=_W_BOUNDS,
        b_bounds=(-float("inf"), float("inf")),
        default_params={
            "rate_matrix_per_s": [[-0.5, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            "volumes_L": [1.0, 1.0, 1.0],
            "input_scale": 1.0,
            "k_e0_per_s": 0.5,
            "infusion_rate": 0.0,
            "ec50": 1.0,
            "hill_n": 1.0,
            "gain_w": 0.0,
            "gain_bias": 0.0,
            "min_w_scale": 1e-4,
            "grad_mode": "exact",
            "c_eps": 0.0,
            "pk_integrator": "rk4",
            "target_edge_mask": None,
            "target_neuron_mask": None,
        },
    ),
    _step,
)
