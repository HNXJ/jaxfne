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
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .hdp_rule import HDPRuleContext, HDPRuleDescriptor, HDPRuleUpdate, register_hdp_rule
from .multiscale.pkpd import CompartmentPKParams, allosteric_modulation, hill_occupancy, step_compartment_pk

PKPD_RULE_NAME = "pkpd_modulation"


def _step(ctx: HDPRuleContext) -> HDPRuleUpdate:
    p = ctx.rule_params
    raw_min_scale = p.get("min_w_scale", 1e-4)
    if not isinstance(raw_min_scale, jax.core.Tracer) and float(raw_min_scale) <= 0.0:
        raise ValueError(
            f"pkpd_modulation requires strictly positive min_w_scale for reversible ratio updates, got {raw_min_scale!r}"
        )
    dt_s = ctx.dt * jnp.asarray(1e-3, dtype=ctx.v.dtype)

    # Unpack 3-compartment PK + effect-site state from aux[0:4]
    pk_state = ctx.aux[:4]
    rate_mat = jnp.asarray(p["rate_matrix_per_s"], dtype=ctx.v.dtype)
    volumes = jnp.asarray(p["volumes_L"], dtype=ctx.v.dtype)
    pk_params = CompartmentPKParams(
        rate_matrix_per_s=rate_mat,
        input_scale=p["input_scale"],
        k_e0_per_s=p["k_e0_per_s"],
        volumes_L=volumes,
    )
    infusion = jnp.asarray(p["infusion_rate"], dtype=ctx.v.dtype)
    pk_next, c_e = step_compartment_pk(pk_state, infusion, dt_s, pk_params)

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
    ratio_delta = (w_scale_next / w_scale_prev) - jnp.asarray(1.0, dtype=ctx.v.dtype)
    jw = jnp.where(edge_mask, mag * ratio_delta, jnp.zeros_like(mag))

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
        [pk_next, jnp.asarray([occ, w_scale_next], dtype=ctx.v.dtype)], axis=0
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
        w_bounds=(1e-4, 50.0),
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
            "target_edge_mask": None,
            "target_neuron_mask": None,
        },
    ),
    _step,
)
