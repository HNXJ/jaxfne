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

import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial import cKDTree

from .hdp_rule import HDPRuleContext, HDPRuleDescriptor, HDPRuleUpdate, register_hdp_rule
from .validation import _asarray_fixed, _holds_tracer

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


def _host_array(value):
    """``value`` as a NumPy array; entries such as ``Fraction`` or ``Decimal`` become float64."""
    arr = np.asarray(value)
    if arr.dtype == object and not any(isinstance(x, (bool, np.bool_, str, bytes)) for x in arr.flat):
        try:
            arr = np.array([float(x) for x in arr.flat], np.float64).reshape(arr.shape)
        except (TypeError, ValueError, OverflowError):
            pass  # the dtype stays object, which the callers refuse
    return arr


def _target_float_dtype():
    return np.float64 if bool(jax.config.jax_enable_x64) else np.float32


def _check_scalar(name, value, *, target_dtype=None):
    """Return ``value`` as a float when it is a finite real number; a traced real value passes."""
    if _holds_tracer(value):
        arr = jnp.asarray(value)
        if arr.shape != () or not _is_real(arr.dtype):
            raise ValueError(f"ephaptic_field {name} must be a finite real scalar, got a traced "
                             f"{arr.dtype} array of shape {arr.shape}")
        return value
    arr = _host_array(value)
    out = float(arr) if arr.ndim == 0 and _is_real(arr.dtype) else None
    if out is None or not np.isfinite(out):
        raise ValueError(f"ephaptic_field {name} must be a finite real number, got {value!r}")
    if target_dtype is not None:
        with np.errstate(over="ignore"):
            cast = np.asarray(out, dtype=np.dtype(target_dtype))
        if not np.isfinite(cast):
            raise ValueError(
                f"ephaptic_field {name} must be finite in {np.dtype(target_dtype)}, got {value!r}"
            )
    return out


def _check_finite_real(name, value, *, target_dtype=None):
    """Refuse a value of any shape that is not real or, when fixed, not finite."""
    traced = _holds_tracer(value)
    arr = jnp.asarray(value) if traced else _host_array(value)
    if not _is_real(arr.dtype) or (not traced and not np.all(np.isfinite(arr))):
        raise ValueError(f"ephaptic_field {name} must be real and finite, got {arr.dtype} {value!r}")
    if not traced and target_dtype is not None:
        with np.errstate(over="ignore"):
            cast = np.asarray(arr, dtype=np.dtype(target_dtype))
        if not np.all(np.isfinite(cast)):
            raise ValueError(
                f"ephaptic_field {name} must be finite in {np.dtype(target_dtype)}, got {value!r}"
            )


def _check_n(n):
    """``n`` as an int, or as the traced integer scalar; ``None`` stays ``None``."""
    if n is None or isinstance(n, jax.core.Tracer) and n.shape == () and n.dtype.kind in "iu":
        return n
    arr = None if isinstance(n, jax.core.Tracer) else np.asarray(n)
    if arr is None or arr.ndim != 0 or arr.dtype.kind not in "iu" or int(arr) < 0:
        raise ValueError(f"kernel 'n' must be a non-negative integer scalar, got {n!r}")
    return int(arr)


def _check_weight(weight):
    """Refuse complex weights and, when fixed, weights that are not finite."""
    if any(np.iscomplexobj(leaf) for leaf in jax.tree_util.tree_leaves(weight)):
        raise ValueError("kernel 'weight' must be real, got complex values")
    if not _holds_tracer(weight) and not np.all(np.isfinite(np.asarray(weight, np.float64))):
        raise ValueError("kernel weight must be finite")


def _check_id_range(name, ids, n, n_given):
    """Refuse concrete ids outside ``[0, n)``; ``n_given`` says whether ``n`` is the kernel's own."""
    if np.size(ids) == 0 or (int(np.min(ids)) >= 0 and int(np.max(ids)) < n):
        return
    span = f"[{int(np.min(ids))}, {int(np.max(ids))}]"
    if n_given:
        raise ValueError(f"ephaptic_field kernel {name!r} holds ids in {span}, outside [0, {n}) of "
                         f"the kernel's {n} positions. n is the kernel's own number of positions; "
                         "a kernel for a block of a larger model needs n set to the model's "
                         "neuron count")
    raise ValueError(f"ephaptic_field kernel {name!r} holds ids in {span}, outside [0, {n}) of "
                     f"the model's {n} neurons")


def _check_ids(name, value):
    """Return the ids as a numpy array (``None`` when traced) after the integer and sign checks."""
    if _holds_tracer(value):
        arr = jnp.asarray(value)
        if arr.ndim != 1 or arr.dtype.kind not in "iu":
            raise ValueError(f"kernel {name!r} must be a 1-d integer array, got {arr.dtype} "
                             f"of shape {arr.shape}")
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
    unequal length (one scalar ``weight`` serves every pair), complex or non-finite weights, and
    ``alpha`` or ``v_rest`` that is not a finite real number (a traced value passes, and so does a
    number that converts to a finite float, such as ``Fraction`` or ``Decimal``). The kernel's
    number of positions ``n`` (an integer scalar, concrete or traced) is carried when given and
    left out when not; the rule compares a concrete ``n`` with the model's neuron count, and a
    traced ``n`` cannot be compared.
    """
    missing = [k for k in _KERNEL_KEYS if k not in kernel]
    if missing:
        raise ValueError(f"kernel lacks {missing}; build it with ephaptic_kernel")
    target_dtype = _target_float_dtype()
    alpha = _check_scalar("alpha", alpha, target_dtype=target_dtype)
    v_rest = _check_scalar("v_rest", v_rest, target_dtype=target_dtype)
    ids = {k: _check_ids(k, kernel[k]) for k in ("src", "dst")}
    _check_weight(kernel["weight"])
    # Fixed arrays stay concrete inside jit, so the rule can check them there as well.
    arrays = {
        "src": _asarray_fixed(kernel["src"], jnp.int32),
        "dst": _asarray_fixed(kernel["dst"], jnp.int32),
        "weight": _asarray_fixed(kernel["weight"], jnp.dtype(target_dtype)),
    }
    _check_weight(arrays["weight"])  # a finite float64 weight may overflow float32
    lengths = {k: a.shape for k, a in arrays.items() if k != "weight" or a.ndim > 0}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"kernel src, dst and weight must have equal length, got {lengths}")
    params = {"alpha": alpha, "v_rest": v_rest, **arrays}
    n = _check_n(kernel.get("n"))
    if n is not None:
        if isinstance(n, int):
            for k, arr in ids.items():
                if arr is not None:
                    _check_id_range(k, arr, n, True)
        params["n"] = n
    return params


def ephaptic_field(v, *, src, dst, weight, alpha, v_rest):
    """``Phi = alpha * M (v - v_rest)`` by segment sum over the kernel pairs."""
    alpha_arr = jnp.asarray(alpha, v.dtype)
    is_zero = alpha_arr == jnp.asarray(0.0, v.dtype)
    contrib = jnp.asarray(weight, v.dtype) * (v[src] - jnp.asarray(v_rest, v.dtype))
    raw = jax.ops.segment_sum(contrib, dst, num_segments=v.shape[0])
    safe_raw = jnp.where(is_zero & ~jnp.isfinite(raw), jnp.asarray(0.0, v.dtype), raw)
    return alpha_arr * safe_raw


def _step(ctx: HDPRuleContext) -> HDPRuleUpdate:
    p = ctx.rule_params
    if any(p[k] is None for k in (*_KERNEL_KEYS, "v_rest")):
        raise ValueError("ephaptic_field needs src, dst, weight and v_rest; use ephaptic_rule_params")
    target_dtype = np.dtype(ctx.v.dtype)
    _check_finite_real("alpha", p["alpha"], target_dtype=target_dtype)
    _check_finite_real("v_rest", p["v_rest"], target_dtype=target_dtype)
    _check_weight(p["weight"])
    n_model = int(ctx.n_neurons)
    n_kernel = _check_n(p.get("n"))
    if isinstance(n_kernel, int) and n_kernel != n_model:
        raise ValueError(f"ephaptic_field kernel was built for {n_kernel} positions but the "
                         f"model has {n_model} neurons; a kernel for a block of a larger model "
                         "needs n set to the model's neuron count")
    for k in ("src", "dst"):
        if not _holds_tracer(p[k]):
            _check_id_range(k, np.asarray(p[k]), n_model, n_kernel is not None)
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
