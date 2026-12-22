"""Distance-weighted lateral voltage coupling as a registered HDP rule (``ephaptic_field``).

The registry name ``ephaptic_field`` is retained for compatibility. The rule uses the HDP
registry as a carrier only: it is neither RBD nor HDP dynamics and is not derived from the
source-field chain or ``Simulation.source_feedback``.

Each neuron receives a coupling term built from its neighbours' membrane potentials:

    Phi_i = alpha * sum_j M_ij (v_j - v_rest)   [mV/ms]

``M`` is a sparse spatial kernel (``src``, ``dst``, ``weight`` arrays, one entry per
ordered pair j -> i), so memory and work scale with the number of neighbour pairs,
never with N^2. ``Phi`` enters the membrane through the kernel's ``drive_bias``
coordinate in ``mV/ms`` with ``alpha`` in ``1/ms`` across all supported families:
- Izhikevich integrates ``drive_bias`` inside ``dv/dt``;
- LIF injects ZOH exact exponential contribution ``-tau_m * expm1(-dt/tau_m) * drive_bias``;
- AdEx injects capacitance-scaled current ``C_pF * drive_bias`` (in ``pA``).
``v_rest`` has no default: it is the route's resting potential (0 mV for PCL LIF,
near -65 mV for Izhikevich, ``EL_mV`` for AdEx). ``alpha = 0`` gives ``Phi = 0`` and
preserves CPU bitwise parity with rule-free runs on the same backend (engaged rules run
edge_list, ISSUE_LOG P-057 and P-062).

Timing: the coupling term set during step t is applied at step t + 1 (uniform 1-step
post-reset lag across LIF, Izhikevich, and AdEx; requires ``b_init == aux_init``).

The rule's own contribution to ``drive_bias`` is tracked in the per-neuron aux
coordinate ``phi`` (``aux_layout="per_neuron"``, ``b_bounds=(-inf, inf)``). Note that
``superpose_hdp_rules`` refuses rules with ``aux_layout != "none"`` or mismatched
``b_bounds``.
"""

from __future__ import annotations

import numbers

import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial import cKDTree

from .hdp_rule import HDPRuleContext, HDPRuleDescriptor, HDPRuleUpdate, register_hdp_rule

#: Registry name of the rule.
EPHAPTIC_RULE_NAME = "ephaptic_field"

_KERNEL_KEYS = ("src", "dst", "weight")


def ephaptic_kernel(positions, *, sigma, cutoff, normalize="row"):
    """Sparse Gaussian kernel ``M_ij = exp(-d_ij^2 / (2 sigma^2))`` for ``0 < d_ij <= cutoff``.

    ``positions`` is ``(N, D)``; ``sigma`` and ``cutoff`` are in the unit of
    ``positions``. Self pairs and coincident positions (``d_ij^2 = 0`` in float64) are excluded.
    ``normalize="row"`` scales each row to sum 1; a row without neighbours, or whose
    weights all underflow to 0, stays 0. ``"none"`` keeps the raw Gaussian.
    Returns ``{"src", "dst", "weight", "n"}``: numpy arrays, entry k adds
    ``weight[k] * (v[src[k]] - v_rest)`` to neuron ``dst[k]``, and ``n`` is the number of
    positions, which the rule compares with the model's neuron count.
    """
    pos = np.asarray(positions, dtype=np.float64)
    if pos.ndim != 2:
        raise ValueError(f"positions must be (N, D), got shape {pos.shape}")
    if not (sigma > 0 and cutoff > 0):
        raise ValueError(f"sigma and cutoff must be > 0, got sigma={sigma}, cutoff={cutoff}")
    if normalize not in ("row", "none"):
        raise ValueError(f"normalize must be 'row' or 'none', got {normalize!r}")
    pairs = cKDTree(pos).query_pairs(r=float(cutoff), output_type="ndarray")
    src = np.concatenate([pairs[:, 0], pairs[:, 1]]).astype(np.int32)
    dst = np.concatenate([pairs[:, 1], pairs[:, 0]]).astype(np.int32)
    d2 = np.sum((pos[src] - pos[dst]) ** 2, axis=1)
    keep = d2 > 0.0  # coincident positions (d = 0) give no pair
    src, dst, d2 = src[keep], dst[keep], d2[keep]
    weight = np.exp(-d2 / (2.0 * float(sigma) ** 2))
    if normalize == "row":
        row = np.bincount(dst, weights=weight, minlength=pos.shape[0])[dst]
        # A row whose weights all underflow to 0 stays 0 instead of 0/0.
        weight = np.divide(weight, row, out=np.zeros_like(weight), where=row > 0.0)
    return {"src": src, "dst": dst, "weight": weight, "n": int(pos.shape[0])}


_INT32_MAX = int(np.iinfo(np.int32).max)


def _is_real(dtype):
    return jnp.issubdtype(dtype, jnp.floating) or jnp.issubdtype(dtype, jnp.integer)


def _check_scalar(name, value):
    """Return ``value`` as a float when it is a finite real number; a traced real value passes."""
    if isinstance(value, jax.core.Tracer):
        if value.shape != () or not _is_real(value.dtype):
            raise ValueError(f"ephaptic_field {name} must be a finite real scalar, got a traced "
                             f"{value.dtype} array of shape {value.shape}")
        return value
    bad = value is None or isinstance(value, (bool, np.bool_, str, bytes))
    arr = None if bad else np.asarray(value)
    if bad or arr.ndim != 0 or not _is_real(arr.dtype) or not np.isfinite(arr):
        raise ValueError(f"ephaptic_field {name} must be a finite real number, got {value!r}")
    return float(arr)


def _check_ids(name, value):
    """Return the ids as a numpy array (``None`` when traced) after the integer and sign checks."""
    if isinstance(value, jax.core.Tracer):
        if value.ndim != 1 or value.dtype.kind not in "iu":
            raise ValueError(f"kernel {name!r} must be a 1-d integer array, got {value.dtype} "
                             f"of shape {value.shape}")
        return None
    arr = np.asarray(value)
    if arr.size == 0 and arr.ndim == 1:
        return arr.astype(np.int32)
    if arr.ndim != 1 or arr.dtype.kind not in "iu":
        raise ValueError(f"kernel {name!r} must be a 1-d integer array, got dtype {arr.dtype} "
                         f"of shape {arr.shape}")
    if int(arr.min()) < 0:
        raise ValueError(f"kernel {name!r} holds a negative id ({int(arr.min())})")
    if int(arr.max()) > _INT32_MAX:
        raise ValueError(f"kernel {name!r} holds an id ({int(arr.max())}) beyond int32")
    return arr


def ephaptic_rule_params(kernel, *, alpha, v_rest):
    """``hdp_rule_params`` for ``ephaptic_field`` from a kernel and the two scalars.

    Refuses ids that are not integers (bool and float included) or are negative, arrays of
    unequal length, non-finite weights, and ``alpha`` or ``v_rest`` that is not a finite real
    number (a traced value passes). The kernel's number of positions ``n`` is carried when
    given; the rule compares it with the model's neuron count.
    """
    missing = [k for k in _KERNEL_KEYS if k not in kernel]
    if missing:
        raise ValueError(f"kernel lacks {missing}; build it with ephaptic_kernel")
    alpha = _check_scalar("alpha", alpha)
    v_rest = _check_scalar("v_rest", v_rest)
    ids = {k: _check_ids(k, kernel[k]) for k in ("src", "dst")}
    weight = jnp.asarray(
        kernel["weight"],
        dtype=jnp.float64 if bool(jax.config.jax_enable_x64) else jnp.float32,
    )
    lengths = {"src": np.shape(kernel["src"]), "dst": np.shape(kernel["dst"]), "weight": weight.shape}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"kernel src, dst and weight must have equal length, got {lengths}")
    if not isinstance(weight, jax.core.Tracer) and not bool(np.all(np.isfinite(np.asarray(weight)))):
        raise ValueError("kernel weight must be finite")
    n = kernel.get("n")
    if n is not None:
        if isinstance(n, (bool, np.bool_)) or not isinstance(n, numbers.Integral) or int(n) < 0:
            raise ValueError(f"kernel 'n' must be a non-negative integer, got {n!r}")
        n = int(n)
        for k, arr in ids.items():
            if arr is not None and arr.size and int(arr.max()) >= n:
                raise ValueError(f"kernel {k!r} holds id {int(arr.max())}, outside [0, {n}) "
                                 f"for a kernel of {n} positions")
    return {
        "alpha": alpha,
        "v_rest": v_rest,
        "src": jnp.asarray(kernel["src"], jnp.int32),
        "dst": jnp.asarray(kernel["dst"], jnp.int32),
        "weight": weight,
        "n": n,
    }


def ephaptic_field(v, *, src, dst, weight, alpha, v_rest):
    """``Phi = alpha * M (v - v_rest)`` by segment sum over the kernel pairs."""
    contrib = jnp.asarray(weight, v.dtype) * (v[src] - jnp.asarray(v_rest, v.dtype))
    return jnp.asarray(alpha, v.dtype) * jax.ops.segment_sum(contrib, dst, num_segments=v.shape[0])


def _step(ctx: HDPRuleContext) -> HDPRuleUpdate:
    p = ctx.rule_params
    if any(p[k] is None for k in (*_KERNEL_KEYS, "v_rest")):
        raise ValueError("ephaptic_field needs src, dst, weight and v_rest; use ephaptic_rule_params")
    _check_scalar("alpha", p["alpha"])
    _check_scalar("v_rest", p["v_rest"])
    n_model = int(ctx.n_neurons)
    n_kernel = p["n"]
    if n_kernel is not None and not isinstance(n_kernel, jax.core.Tracer):
        if int(n_kernel) != n_model:
            raise ValueError(f"ephaptic_field kernel was built for {int(n_kernel)} positions but the "
                             f"model has {n_model} neurons")
    elif n_kernel is None:
        for k in ("src", "dst"):
            if isinstance(p[k], jax.core.Tracer) or np.size(p[k]) == 0:
                continue
            ids = np.asarray(p[k])
            if int(ids.min()) < 0 or int(ids.max()) >= n_model:
                raise ValueError(f"ephaptic_field kernel {k!r} holds ids in [{int(ids.min())}, "
                                 f"{int(ids.max())}], outside [0, {n_model}) of the model's "
                                 f"{n_model} neurons")
    phi = ephaptic_field(ctx.v, src=p["src"], dst=p["dst"], weight=p["weight"],
                         alpha=p["alpha"], v_rest=p["v_rest"])
    jump = phi - ctx.aux
    return HDPRuleUpdate(dH=jnp.zeros_like(ctx.H), j_aux=jump, j_theta={"drive_bias": jump})


register_hdp_rule(
    HDPRuleDescriptor(
        name=EPHAPTIC_RULE_NAME,
        h_coords=("H",),
        theta_targets=("drive_bias",),
        aux_coords=("phi",),
        aux_layout="per_neuron",
        scope="node",
        b_bounds=(-float("inf"), float("inf")),
        default_params={"alpha": 0.0, "v_rest": None, "src": None, "dst": None, "weight": None,
                        "n": None},
    ),
    _step,
)
