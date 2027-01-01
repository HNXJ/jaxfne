"""PCL causal STDP as a registered core HDP rule (``pcl_stdp``).

Reference: N'dri, Barbier, Teuliere, Triesch, Nat Commun 16:8880 (2025),
doi:10.1038/s41467-025-64234-z, Eqs. 4-11. The update is copied exactly from
the oracle transcription ``artifacts/etudes/papers/pcl/pcl_hdp_rule.py`` (read as
data); that module's ``register()`` now skips ``pcl_stdp`` as a no-op when
this core module has already registered it.

Per-edge aux coordinates (aux_layout="per_edge", shape (n_edges, 3)):
  ltp   sum of exp(-(t - t_i)/tau) over presynaptic events since the last postsynaptic spike
  ltd   sum of exp(-(t_i - t_{s-1})/tau) over the same events (deferred LTD)
  ypost exp(-(t - t_{s-1})/tau), the postsynaptic spike trace copied onto each edge
At a postsynaptic spike (paper Eqs. 4-11):
  dw = (w_max - w) f eta ltp - w f eta ltd,  w >= 0,
  then the post neuron's incoming weights of the same group are L1-normalized to lam
  (only where ``norm`` = 1 and ``eta`` != 0), and ltp/ltd reset. Updates are returned
  as direct jumps (``j_aux``, ``j_theta``) with no division by ``dt``.
Per-edge parameters are arrays of length n_edges; ``n_groups`` is the number of
(post neuron, connection type) groups. The modulated variant (``pcl_stdp_m``)
stays in the artifacts oracle; it is not part of this core rule.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from .hdp_rule import (
    HDPRuleDescriptor,
    HDPRuleUpdate,
    list_registered_hdp_rules,
    register_hdp_rule,
)
from .validation import _holds_tracer

NAME = "pcl_stdp"
PARAM_KEYS = ("tau", "w_max", "eta", "f", "lam", "norm", "group", "n_groups")


def _require_nonneg_int(name, value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"pcl_stdp {name} must be a non-negative integer, got {value!r}")
    out = int(value)
    if out < 0:
        raise ValueError(f"pcl_stdp {name} must be >= 0, got {out}")
    return out


def _check_tau(tau, *, target_dtype=None):
    if _holds_tracer(tau):
        arr = jnp.asarray(tau)
        if not (jnp.issubdtype(arr.dtype, jnp.floating) or jnp.issubdtype(arr.dtype, jnp.integer)):
            raise ValueError(f"pcl_stdp tau must be real, got {arr.dtype}")
        return
    arr = np.asarray(tau)
    if arr.dtype == np.bool_ or np.iscomplexobj(arr) or not (
        np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)
    ):
        raise ValueError(f"pcl_stdp tau must be real and finite > 0, got {arr.dtype}")
    if arr.size == 0:
        return
    if not np.all(np.isfinite(arr) & (arr > 0)):
        raise ValueError(f"pcl_stdp tau must be finite and > 0, got {tau!r}")
    if target_dtype is not None:
        with np.errstate(over="ignore"):
            cast = np.asarray(arr, dtype=np.dtype(target_dtype))
        if not np.all(np.isfinite(cast) & (cast > 0)):
            raise ValueError(
                f"pcl_stdp tau must be finite and > 0 in {np.dtype(target_dtype)}, got {tau!r}"
            )


def _check_group(group, n_groups, *, expected_len=None):
    if _holds_tracer(group):
        arr = jnp.asarray(group)
        if arr.ndim != 1 or arr.dtype.kind not in "iu":
            raise ValueError(f"pcl_stdp group must be a 1-d integer array, got {arr.dtype} shape {arr.shape}")
        if expected_len is not None and arr.shape[0] != expected_len:
            raise ValueError(f"pcl_stdp group length {arr.shape[0]} != expected {expected_len}")
        return
    arr = np.asarray(group)
    if arr.ndim != 1 or arr.dtype.kind not in "iu":
        raise ValueError(f"pcl_stdp group must be a 1-d integer array, got {arr.dtype} shape {arr.shape}")
    if expected_len is not None and arr.shape[0] != expected_len:
        raise ValueError(f"pcl_stdp group length {arr.shape[0]} != expected {expected_len}")
    if arr.size > 0 and (int(arr.min()) < 0 or int(arr.max()) >= n_groups):
        raise ValueError(
            f"pcl_stdp group ids must lie in [0, {n_groups}), got [{int(arr.min())}, {int(arr.max())}]"
        )


def _seg_sum(values, ids, n):
    return jax.ops.segment_sum(values, ids, num_segments=n)


def _pcl(ctx, eta):
    """PCL update with learning rate ``eta``; returns (w, w_next, first three aux columns next)."""
    p = ctx.rule_params
    dt = ctx.dt
    n_groups = _require_nonneg_int("n_groups", p["n_groups"])
    _check_tau(p["tau"], target_dtype=ctx.w.dtype)
    n_edges = int(ctx.w.shape[0])
    _check_group(p["group"], n_groups, expected_len=n_edges)
    for key in ("tau", "w_max", "eta", "f", "lam", "norm"):
        arr = jnp.asarray(p[key])
        if arr.ndim > 0 and arr.shape != (n_edges,):
            raise ValueError(f"pcl_stdp {key} shape {arr.shape} does not match n_edges={n_edges}")
    A, B, Y = ctx.aux[:, 0], ctx.aux[:, 1], ctx.aux[:, 2]
    decay = jnp.exp(-dt / p["tau"])
    pre_sp = ctx.pre_sp if ctx.pre_sp is not None else ctx.spikes[ctx.pre]
    post_sp = ctx.spikes[ctx.post]
    A1 = A * decay + pre_sp
    B1 = B + pre_sp * Y * decay
    w = jnp.abs(ctx.w)
    dW = post_sp * ((p["w_max"] - w) * p["f"] * eta * A1 - w * p["f"] * eta * B1)
    w1 = jnp.maximum(w + dW, 0.0)
    sums = _seg_sum(w1, p["group"], n_groups)[p["group"]]
    w_norm = jnp.where((p["norm"] > 0) & (eta != 0), w1 * p["lam"] / jnp.maximum(sums, 1e-12), w1)
    w2 = jnp.where(post_sp > 0, w_norm, w)
    keep = 1.0 - post_sp
    return w, w2, [A1 * keep, B1 * keep, jnp.where(post_sp > 0, 1.0, Y * decay)]


def _step(ctx):
    w, w2, cols = _pcl(ctx, ctx.rule_params["eta"])
    aux_next = jnp.stack(cols, axis=-1)
    return HDPRuleUpdate(
        dH=jnp.zeros_like(ctx.H),
        j_aux=aux_next - ctx.aux,
        j_theta={"edge_weight": w2 - w},
    )


def register():
    """Register ``pcl_stdp`` unless it is already registered (idempotent)."""
    if NAME in list_registered_hdp_rules():
        return
    register_hdp_rule(
        HDPRuleDescriptor(
            name=NAME, h_coords=("H",), theta_targets=("edge_weight",),
            aux_coords=("ltp", "ltd", "ypost"), aux_layout="per_edge", scope="node",
            w_bounds=(0.0, 1e9), default_params={k: 0.0 for k in PARAM_KEYS},
        ),
        _step,
    )


def rule_params(tau, w_max, eta, f, lam, norm, group, n_groups):
    """Per-edge arrays (float32) plus integer groups for ``hdp_rule_params``."""
    n_groups = _require_nonneg_int("n_groups", n_groups)
    _check_tau(tau, target_dtype=np.float32)
    _check_group(group, n_groups)

    def as_f(x):
        return jnp.asarray(x, jnp.float32)

    float_fields = {
        "tau": as_f(tau),
        "w_max": as_f(w_max),
        "eta": as_f(eta),
        "f": as_f(f),
        "lam": as_f(lam),
        "norm": as_f(norm),
    }
    group_arr = jnp.asarray(group, jnp.int32)
    expected_len = int(group_arr.shape[0])
    for key, arr in float_fields.items():
        if arr.ndim != 1 or int(arr.shape[0]) != expected_len:
            raise ValueError(
                f"pcl_stdp {key} must be 1-d with length {expected_len}, got shape {arr.shape}"
            )
    return dict(**float_fields, group=group_arr, n_groups=n_groups)


register()
