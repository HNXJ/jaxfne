"""Physically grounded thin-disc volume-conductor and Kirchhoff-conserving planar ephaptic operators.

All physical inputs use explicit units (micrometers for coordinates/radii/slabs,
millimeters for ephaptic coupling sensitivity ``k_eph_mm``, siemens per meter for
conductivity ``sigma_s_per_m``, picoamperes for currents, nanosiemens for leak
conductance), pure JAX operations with ``Precision.HIGHEST`` contractions, and
automatic-differentiation-safe boundaries at ``delta_um = 0``.

Sign convention. The axis ``z`` increases toward the pia. The axial field is
``E_axis = -E_z = +dPhi/dz``. With a positive gain, a positive ``E_axis`` gives a
depolarizing current at the soma of a cell whose apical dendrite points toward the pia;
a negative ``E_axis`` gives a hyperpolarizing one. Depths in micrometers below the pia,
as the package stores them, are passed to these functions as ``z = -depth``.
"""

from __future__ import annotations

import contextlib
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ..validation import _asarray_fixed as _array, _holds_tracer, _is_traced


def _eager_when_fixed(*args: Any):
    """Context for an operation on arguments as the caller gave them.

    Inside ``jit`` every ``jnp`` operation is traced, also on a fixed argument. When no argument
    holds a tracer the operation runs at compile time, so its result stays concrete and the host
    checks below see it; otherwise the operation is traced as usual.
    """
    if _holds_tracer(*args):
        return contextlib.nullcontext()
    return jax.ensure_compile_time_eval()


def _check_real_numeric(arr: Any, name: str) -> None:
    dtype = getattr(arr, "dtype", None)
    if dtype is None:
        return
    if jnp.issubdtype(dtype, jnp.bool_):
        raise ValueError(f"{name} must be real numeric (not bool), got dtype {dtype}")
    if jnp.issubdtype(dtype, jnp.complexfloating):
        raise ValueError(f"{name} must be real (not complex), got dtype {dtype}")


def _check_positive_finite_eager(arr: jax.Array, name: str) -> None:
    _check_real_numeric(arr, name)
    if not _is_traced(arr):
        arr_np = np.asarray(jax.device_get(arr), dtype=np.float64)
        if not np.all(np.isfinite(arr_np)) or not np.all(arr_np > 0.0):
            raise ValueError(f"{name} must be finite and strictly positive")


def _check_finite_eager(arr: jax.Array, name: str) -> None:
    _check_real_numeric(arr, name)
    if not _is_traced(arr):
        arr_np = np.asarray(jax.device_get(arr), dtype=np.float64)
        if not np.all(np.isfinite(arr_np)):
            raise ValueError(f"{name} must be finite")


def _check_slab_edges_eager(lo_um: jax.Array, hi_um: jax.Array) -> None:
    _check_real_numeric(lo_um, "slab_lo_um")
    _check_real_numeric(hi_um, "slab_hi_um")
    # On the host, as above: inside jit a jnp comparison of fixed arrays is traced.
    if not _is_traced(lo_um) and not _is_traced(hi_um):
        if not np.all(np.asarray(jax.device_get(hi_um)) > np.asarray(jax.device_get(lo_um))):
            raise ValueError("slab_hi_um must be strictly greater than slab_lo_um")


def disc_on_axis_potential_v(
    delta_um: jax.Array | float,
    radius_um: jax.Array | float,
    current_pA: jax.Array | float = 1.0,
    sigma_s_per_m: jax.Array | float = 0.3,
) -> jax.Array:
    """Analytical on-axis extracellular potential (V) of a uniform thin disc source.

    Evaluates ``Phi(delta) = I / (2 * pi * sigma * (sqrt(R^2 + delta^2) + |delta|))``
    in volts. This equals ``(I / (2 * pi * R^2 * sigma)) * (sqrt(R^2 + delta^2) - |delta|)``
    without the cancellation of the difference form far from the disc. The gradient at
    ``delta_um == 0`` is 0, and an invalid radius or conductivity gives NaN when traced.
    """
    d_um = _array(delta_um)
    r_um = _array(radius_um)
    curr = _array(current_pA)
    sig = _array(sigma_s_per_m)
    _check_real_numeric(d_um, "delta_um")
    _check_real_numeric(r_um, "radius_um")
    _check_real_numeric(curr, "current_pA")
    _check_real_numeric(sig, "sigma_s_per_m")
    # At least float32: the 1e-12 pA-to-A factor underflows in float16.
    out_dtype = jnp.promote_types(jnp.result_type(d_um, r_um, curr, sig), jnp.float32)
    d_um = _array(d_um, out_dtype)
    r_um = _array(r_um, out_dtype)
    curr = _array(curr, out_dtype)
    sig = _array(sig, out_dtype)

    _check_finite_eager(d_um, "delta_um")
    _check_finite_eager(curr, "current_pA")
    _check_positive_finite_eager(r_um, "radius_um")
    _check_positive_finite_eager(sig, "sigma_s_per_m")

    one = jnp.asarray(1.0, dtype=out_dtype)
    zero = jnp.asarray(0.0, dtype=out_dtype)
    valid = jnp.isfinite(r_um) & (r_um > 0.0) & jnp.isfinite(sig) & (sig > 0.0)
    safe_r_um = jnp.where(valid, r_um, one)
    safe_sig = jnp.where(valid, sig, one)

    # Double-where guard on |d| so jax.grad at d_um == 0 evaluates cleanly to 0.
    nonzero = d_um != 0.0
    abs_d_um = jnp.where(nonzero, jnp.abs(d_um), zero)
    # Normalize in micrometers by max(R, |d|) to avoid float32 underflow/overflow.
    scale_um = jnp.where(jnp.isfinite(abs_d_um), jnp.maximum(safe_r_um, abs_d_um), one)
    r_norm = safe_r_um / scale_um
    d_norm = abs_d_um / scale_um
    denom_norm = jnp.sqrt(r_norm * r_norm + d_norm * d_norm) + d_norm
    phi = (curr * 1e-6) / (2.0 * math.pi * safe_sig * scale_um * denom_norm)
    return jnp.where(valid, phi, jnp.asarray(jnp.nan, dtype=out_dtype))


def slab_mean_axial_field_mv_per_mm(
    z_disc_um: jax.Array | float,
    radius_um: jax.Array | float,
    slab_lo_um: jax.Array | float,
    slab_hi_um: jax.Array | float,
    current_pA: jax.Array | float = 1.0,
    sigma_s_per_m: jax.Array | float = 0.3,
) -> jax.Array:
    """Exact slab-averaged axial electric field ``E_axis = -E_z`` in ``mV/mm`` (``= V/m``).

    ``z`` increases toward the pia and ``E_axis = +dPhi/dz``; pass depths below the pia as ``-depth``.
    """
    z_d = _array(z_disc_um)
    r_raw = _array(radius_um)
    a_um = _array(slab_lo_um)
    b_um = _array(slab_hi_um)
    c_raw = _array(current_pA)
    s_raw = _array(sigma_s_per_m)
    _check_real_numeric(z_d, "z_disc_um")
    _check_real_numeric(r_raw, "radius_um")
    _check_real_numeric(a_um, "slab_lo_um")
    _check_real_numeric(b_um, "slab_hi_um")
    _check_real_numeric(c_raw, "current_pA")
    _check_real_numeric(s_raw, "sigma_s_per_m")
    out_dtype = jnp.promote_types(
        jnp.result_type(z_d, r_raw, a_um, b_um, c_raw, s_raw),
        jnp.float32,
    )
    z_d = _array(z_d, out_dtype)
    a_um = _array(a_um, out_dtype)
    b_um = _array(b_um, out_dtype)

    _check_finite_eager(z_d, "z_disc_um")
    _check_finite_eager(a_um, "slab_lo_um")
    _check_finite_eager(b_um, "slab_hi_um")
    _check_slab_edges_eager(a_um, b_um)

    valid_slab = jnp.isfinite(a_um) & jnp.isfinite(b_um) & (b_um > a_um)
    safe_dz_m = jnp.where(valid_slab, (b_um - a_um) * 1e-6, jnp.asarray(1.0, dtype=out_dtype))
    phi_a = disc_on_axis_potential_v(a_um - z_d, radius_um, current_pA, sigma_s_per_m)
    phi_b = disc_on_axis_potential_v(b_um - z_d, radius_um, current_pA, sigma_s_per_m)
    mean_ez = (phi_a - phi_b) / safe_dz_m  # V/m == mV/mm
    return jnp.where(valid_slab, -mean_ez, jnp.asarray(jnp.nan, dtype=out_dtype))


def kirchhoff_planar_source_matrix(plane_weights: jax.Array | np.ndarray, tol: float = 1e-12) -> jax.Array:
    """Validate and return Kirchhoff-conserving planar source weights ``(n_sources, n_planes)``.

    Conservation is judged on the values as given, before any cast to the JAX default
    dtype. A row passes when
    ``|sum_p w_{r,p}| <= max(tol, min(4 * n_planes * eps, 0.01)) * sum_p |w_{r,p}|``,
    where ``eps`` is the machine epsilon of the input dtype (float64 for integer input), so
    ``tol`` is relative to the row's ``sum |w|`` and the rounding allowance never exceeds one
    percent, whatever the dtype. An all-zero row passes.

    Raises ``ValueError`` if ``tol`` is not finite and ``>= 0`` (whenever ``tol`` itself is not
    traced), if ``plane_weights`` is complex, non-2D, nonfinite, or has a row that fails. For
    traced input a row that fails becomes NaN, as in the disc functions; its sums are taken in
    at least float32.
    """
    tol_traced = _holds_tracer(tol)
    if not tol_traced:
        if isinstance(tol, (bool, np.bool_, str, bytes, bytearray, complex, np.complexfloating)):
            raise ValueError(f"tol must be a finite real scalar >= 0, got {tol!r}")
        tol_raw = np.asarray(jax.device_get(tol))
        if (
            tol_raw.ndim != 0
            or tol_raw.dtype.kind in ("b", "c", "U", "S", "O")
        ):
            raise ValueError(f"tol must be a finite real scalar >= 0, got {tol!r}")
        try:
            tol_f = float(tol_raw)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"tol must be a finite real scalar >= 0, got {tol!r}") from exc
        if not math.isfinite(tol_f) or tol_f < 0.0:
            raise ValueError(f"tol must be finite and >= 0, got {tol_f}")
    if not _holds_tracer(plane_weights):
        # Fixed weights get their shape, dtype and finiteness checked on the host even when ``tol``
        # is traced; the conservation test depends on ``tol``.
        given = np.asarray(jax.device_get(plane_weights))
        if np.issubdtype(given.dtype, np.bool_):
            raise ValueError(f"plane_weights must be real numeric (not bool), got dtype {given.dtype}")
        if np.iscomplexobj(given):
            raise ValueError(f"plane_weights must be real, got dtype {given.dtype}")
        if given.dtype.kind in ("U", "S", "O"):
            raise ValueError(
                f"plane_weights must be finite real numeric, got dtype {given.dtype}"
            )
        if given.ndim != 2 or given.shape[0] <= 0 or given.shape[1] <= 0:
            raise ValueError(f"plane_weights must be a non-empty 2D array, got shape {given.shape}")
        try:
            values = np.asarray(given, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                f"plane_weights must be finite real numeric, got dtype {given.dtype}"
            ) from exc
        if not np.all(np.isfinite(values)):
            raise ValueError("plane_weights must be finite")
        if not tol_traced:
            eps = float(jnp.finfo(given.dtype).eps) if jnp.issubdtype(given.dtype, jnp.floating) else float(np.finfo(np.float64).eps)
            threshold = max(tol_f, min(4.0 * given.shape[1] * eps, 0.01))
            row_max = np.max(np.abs(values), axis=1, keepdims=True)
            safe_max = np.where(row_max > 0.0, row_max, 1.0)
            scaled_vals = values / safe_max
            scale = np.sum(np.abs(scaled_vals), axis=1)
            row_abs_sum = np.abs(np.sum(scaled_vals, axis=1))
            excess = row_abs_sum - threshold * scale
            bad_mask = ~np.isfinite(excess) | (excess > 0.0)
            if np.any(bad_mask):
                score = np.where(bad_mask, np.where(np.isfinite(excess), excess, np.inf), -np.inf)
                worst = int(np.argmax(score))
                rel = float(row_abs_sum[worst] / scale[worst])
                raise ValueError(
                    "Kirchhoff conservation violated in plane_weights: "
                    f"max |row sum| / sum |w| = {rel:.3e} > {threshold:.3e} (row {worst})"
                )
            return jnp.asarray(plane_weights)

    w = _array(plane_weights)
    if w.ndim != 2 or w.shape[0] <= 0 or w.shape[1] <= 0:
        raise ValueError(f"plane_weights must be a non-empty 2D array, got shape {w.shape}")
    if jnp.issubdtype(w.dtype, jnp.bool_):
        raise ValueError(f"plane_weights must be real numeric (not bool), got dtype {w.dtype}")
    if jnp.issubdtype(w.dtype, jnp.complexfloating):
        raise ValueError(f"plane_weights must be real, got dtype {w.dtype}")
    if jnp.issubdtype(w.dtype, jnp.floating):
        eps = float(jnp.finfo(w.dtype).eps)
    else:
        eps = float(np.finfo(np.float64).eps)
        w = _array(w, jnp.result_type(float))
    acc = jnp.promote_types(w.dtype, jnp.float32)
    w_acc = _array(w, acc)
    tol_arr = jnp.asarray(tol)
    if tol_arr.ndim != 0:
        raise ValueError(f"tol must be a scalar, got shape {tol_arr.shape}")
    if jnp.issubdtype(tol_arr.dtype, jnp.bool_) or jnp.issubdtype(tol_arr.dtype, jnp.complexfloating):
        raise ValueError(f"tol must be a real scalar, got dtype {tol_arr.dtype}")
    tol_acc = tol_arr.astype(acc)
    tol_valid = jnp.isfinite(tol_acc) & (tol_acc >= 0.0)
    safe_tol = jnp.where(tol_valid, tol_acc, jnp.asarray(0.0, dtype=acc))
    threshold = jnp.maximum(safe_tol, min(4.0 * w.shape[1] * eps, 0.01))
    row_finite = jnp.all(jnp.isfinite(w), axis=1) & jnp.all(jnp.isfinite(w_acc), axis=1)
    safe_w = jnp.where(row_finite[:, None], w_acc, jnp.asarray(0.0, dtype=acc))
    row_max = jnp.max(jnp.abs(safe_w), axis=1, keepdims=True)
    safe_max = jnp.where(row_max > 0.0, row_max, jnp.asarray(1.0, dtype=acc))
    # Scale by an exact power of two instead of dividing by row_max, because XLA CPU can flush
    # reciprocal 1 / row_max to 0 for finite values near finfo.max (e.g. 1e38 in float32).
    _, row_exp = jnp.frexp(safe_max)
    e1 = -(row_exp // 2)
    e2 = -row_exp - e1
    w_scaled = jnp.ldexp(jnp.ldexp(safe_w, e1), e2)
    row_ok = (
        row_finite
        & tol_valid
        & (jnp.abs(jnp.sum(w_scaled, axis=1)) <= threshold * jnp.sum(jnp.abs(w_scaled), axis=1))
    )
    return jnp.where(row_ok[:, None], w, jnp.asarray(jnp.nan, dtype=w.dtype))


def disc_potential_matrix(
    source_z_um: jax.Array,
    source_radius_um: jax.Array | float,
    obs_z_um: jax.Array,
    sigma_s_per_m: jax.Array | float = 0.3,
) -> jax.Array:
    """Build on-axis disc potential matrix ``G_sigma[K_obs, M_src]`` in ``V / pA``."""
    z_src = _array(source_z_um)
    r_src = _array(source_radius_um)
    z_obs = _array(obs_z_um)
    if z_src.ndim != 1 or z_src.shape[0] <= 0:
        raise ValueError(f"source_z_um must be 1D non-empty, got shape {z_src.shape}")
    if r_src.ndim == 0:
        with _eager_when_fixed(r_src):
            r_src = jnp.broadcast_to(r_src, z_src.shape)
    elif r_src.shape != z_src.shape:
        raise ValueError(
            f"source_radius_um shape {r_src.shape} must match source_z_um shape {z_src.shape}"
        )
    if z_obs.ndim != 1 or z_obs.shape[0] <= 0:
        raise ValueError(f"obs_z_um must be 1D non-empty, got shape {z_obs.shape}")

    sig = _array(sigma_s_per_m)
    _check_real_numeric(z_src, "source_z_um")
    _check_real_numeric(r_src, "source_radius_um")
    _check_real_numeric(z_obs, "obs_z_um")
    _check_real_numeric(sig, "sigma_s_per_m")
    out_dtype = jnp.promote_types(jnp.result_type(z_src, r_src, z_obs, sig), jnp.float32)
    z_src = _array(z_src, out_dtype)
    r_src = _array(r_src, out_dtype)
    z_obs = _array(z_obs, out_dtype)
    sig = _array(sig, out_dtype)

    # Each position is checked by itself: their difference is traced as soon as one of them is, and
    # two fixed arrays on different devices can be subtracted inside ``jit`` but not eagerly.
    _check_finite_eager(z_src, "source_z_um")
    _check_finite_eager(z_obs, "obs_z_um")
    with _eager_when_fixed(r_src):
        radius_row = r_src[None, :]
    return disc_on_axis_potential_v(
        z_obs[:, None] - z_src[None, :],
        radius_row,
        current_pA=jnp.asarray(1.0, dtype=out_dtype),
        sigma_s_per_m=sig,
    )


def planar_ephaptic_field_operator(
    source_z_um: jax.Array,
    source_radius_um: jax.Array | float,
    obs_slabs_um: jax.Array,
    sigma_s_per_m: jax.Array | float = 0.3,
) -> jax.Array:
    """Build slab-averaged planar ephaptic field matrix ``e[K_obs, M_src]`` in ``mV/mm per pA``.

    ``z`` increases toward the pia and ``E_axis = +dPhi/dz``; pass depths below the pia as ``-depth``.
    """
    slabs = _array(obs_slabs_um)
    if slabs.ndim != 2 or slabs.shape[1] != 2 or slabs.shape[0] <= 0:
        raise ValueError(f"obs_slabs_um must have shape (K_obs, 2), got {slabs.shape}")
    _check_finite_eager(slabs, "obs_slabs_um")
    if not _is_traced(slabs):
        edges = np.asarray(jax.device_get(slabs))
        _check_slab_edges_eager(edges[:, 0], edges[:, 1])

    with _eager_when_fixed(slabs):
        lo_um, hi_um = slabs[:, 0], slabs[:, 1]
    phi_a = disc_potential_matrix(source_z_um, source_radius_um, lo_um, sigma_s_per_m)
    phi_b = disc_potential_matrix(source_z_um, source_radius_um, hi_um, sigma_s_per_m)
    # Each edge is cast before the subtraction, so low-precision edges are not differenced in low precision.
    with _eager_when_fixed(lo_um, hi_um):
        lo_um_f = jnp.asarray(lo_um, dtype=phi_a.dtype)
        hi_um_f = jnp.asarray(hi_um, dtype=phi_a.dtype)
    if not _is_traced(slabs):
        _check_slab_edges_eager(lo_um_f, hi_um_f)
    dz_m = hi_um_f * 1e-6 - lo_um_f * 1e-6
    valid_slab = jnp.isfinite(lo_um_f) & jnp.isfinite(hi_um_f) & jnp.isfinite(dz_m) & (dz_m > 0.0)
    safe_dz_m = jnp.where(valid_slab, dz_m, jnp.asarray(1.0, dtype=phi_a.dtype))
    e = -(phi_a - phi_b) / safe_dz_m[:, None]
    return jnp.where(valid_slab[:, None], e, jnp.asarray(jnp.nan, dtype=phi_a.dtype))


def planar_ephaptic_coupling_matrix(
    field_op: jax.Array,
    obs_index: jax.Array,
    gL_nS: jax.Array,
    k_eph_mm: jax.Array | float,
    alpha: jax.Array | float = 1.0,
    local_mask: jax.Array | None = None,
) -> jax.Array:
    """Build dimensionless ephaptic feedback coupling matrix ``C[N_cells, M_src]`` in ``pA/pA``.

    ``C[i, m] = alpha_i * gL_i * k_i * e[obs_index[i], m] * local_mask[i, m]``. ``z`` increases
    toward the pia and ``E_axis = +dPhi/dz``. With a positive gain, a positive ``E_axis`` gives a
    depolarizing current at the soma of a cell whose apical dendrite points toward the pia; a
    negative ``E_axis`` gives a hyperpolarizing one.

    ``obs_index`` is an integer array in ``[0, K_obs)`` (not bool, not float), checked on the
    values as given; ``alpha`` is a scalar or has shape ``(N_cells,)``; ``gL_nS >= 0``;
    ``local_mask`` is finite (a boolean mask is accepted). Floating inputs are promoted to a
    common floating dtype. Eager violations raise ``ValueError``. For traced input an index out
    of range or a negative (or NaN) ``gL_nS`` gives a NaN row; other non-finite values
    propagate by ordinary arithmetic.
    """
    e = _array(field_op)
    gL = _array(gL_nS)
    k_mm = _array(k_eph_mm)
    alp = _array(alpha)
    if e.ndim != 2:
        raise ValueError(f"field_op must be 2D (K_obs, M_src), got shape {e.shape}")
    idx_traced = _holds_tracer(obs_index)
    given_idx = jnp.asarray(obs_index) if idx_traced else np.asarray(jax.device_get(obs_index))
    if not jnp.issubdtype(given_idx.dtype, jnp.integer):
        raise ValueError(f"obs_index must be an integer array (not bool or float), got dtype {given_idx.dtype}")
    if not idx_traced and given_idx.size and (int(given_idx.min()) < 0 or int(given_idx.max()) >= e.shape[0]):
        raise ValueError(f"obs_index must lie in [0, {e.shape[0]}), the K_obs axis of field_op")
    idx = jnp.asarray(given_idx)
    # int32, or int64 when x64 is on: result_type(uint64, int32) is a float.
    idx = idx.astype(jax.dtypes.canonicalize_dtype(jnp.int64))
    if idx.ndim != 1 or gL.shape != idx.shape:
        raise ValueError(
            f"obs_index and gL_nS must be 1D with matching length, got {idx.shape} vs {gL.shape}"
        )
    if k_mm.ndim == 0:
        with _eager_when_fixed(k_mm):
            k_mm = jnp.broadcast_to(k_mm, gL.shape)
    elif k_mm.shape != gL.shape:
        raise ValueError(f"k_eph_mm shape {k_mm.shape} must match gL_nS shape {gL.shape}")
    if alp.ndim > 1 or (alp.ndim == 1 and alp.shape != gL.shape):
        raise ValueError(f"alpha must be a scalar or have shape {gL.shape}, got {alp.shape}")

    _check_real_numeric(e, "field_op")
    _check_real_numeric(gL, "gL_nS")
    _check_real_numeric(k_mm, "k_eph_mm")
    _check_real_numeric(alp, "alpha")
    dtype = jnp.promote_types(jnp.result_type(e, gL, k_mm, alp), jnp.float32)
    e = _array(e, dtype)
    gL = _array(gL, dtype)
    k_mm = _array(k_mm, dtype)
    alp = _array(alp, dtype)

    _check_finite_eager(e, "field_op")
    _check_finite_eager(gL, "gL_nS")
    _check_finite_eager(k_mm, "k_eph_mm")
    _check_finite_eager(alp, "alpha")
    if not _is_traced(gL) and np.any(np.asarray(jax.device_get(gL)) < 0.0):
        raise ValueError("gL_nS must be >= 0")

    in_range = (idx >= 0) & (idx < e.shape[0])
    row_ok = in_range & (gL >= 0.0)
    gain = alp * gL * k_mm
    C = gain[:, None] * e[jnp.where(in_range, idx, 0), :]
    if local_mask is not None:
        mask = _array(local_mask)
        if mask.shape != C.shape:
            raise ValueError(f"local_mask shape {mask.shape} must match C shape {C.shape}")
        if jnp.issubdtype(mask.dtype, jnp.complexfloating):
            raise ValueError(f"local_mask must be real (not complex), got dtype {mask.dtype}")
        if not _is_traced(mask):
            mask_np = np.asarray(jax.device_get(mask), dtype=np.float64)
            if not np.all(np.isfinite(mask_np)):
                raise ValueError("local_mask must be finite")
        C = C * jnp.asarray(mask, dtype=dtype)
    return jnp.where(row_ok[:, None], C, jnp.asarray(jnp.nan, dtype=dtype))


def ephaptic_operator_diagnostics(
    field_op: jax.Array | np.ndarray,
    coupling_matrix: jax.Array | np.ndarray,
    *,
    potential_matrix: jax.Array | np.ndarray | None = None,
    source_matrix: jax.Array | np.ndarray | None = None,
) -> dict[str, Any]:
    """Separate Kirchhoff conservation, reciprocity, field symmetry, static-operator bounds, and units.

    ``source_matrix`` is ``B[n_sources, n_planes]``, the output of
    ``kirchhoff_planar_source_matrix``; ``coupling_matrix`` is ``C[N_cells, n_planes]``. The
    return operator closes the loop cell current -> plane current via ``B.T`` -> cell feedback
    via ``C``, so ``M = C @ B.T`` has shape ``(N_cells, n_sources)`` and must be square. The
    plane axes of ``C`` and ``B`` (axis 1 of both) must have equal length. Without
    ``source_matrix`` the return operator is ``C``.

    ``z`` increases toward the pia and ``E_axis = +dPhi/dz``. With a positive gain, a positive
    ``E_axis`` gives a depolarizing current at the soma of a cell whose apical dendrite points
    toward the pia; a negative ``E_axis`` gives a hyperpolarizing one.

    Reciprocity (``potential_reciprocity_rel_err``) is meaningful only when sources and
    observers sit at the same positions. ``field_symmetry_rel_err`` is
    ``||E - E.T||_F / ||E||_F``: 2 for an exactly antisymmetric field and 0 for a symmetric one.
    The contraction margin is ``1 - spectral radius``, not a norm bound; ``l1_norm`` and
    ``linf_norm`` of the return operator are returned beside it.

    Note: ``static_operator_spectral_radius`` and ``static_operator_contraction_margin``
    characterize only the isolated static linear return operator ``x_{t+1} = M x_t + u``;
    they do not establish stability of nonlinear, delayed, or spiking neuronal dynamics.
    """
    e_np = np.asarray(jax.device_get(field_op), dtype=np.float64)
    c_np = np.asarray(jax.device_get(coupling_matrix), dtype=np.float64)
    if e_np.ndim != 2 or c_np.ndim != 2:
        raise ValueError("field_op and coupling_matrix must be 2D arrays")

    kirchhoff_err: float | None = None
    eff_op = c_np
    if source_matrix is not None:
        b_np = np.asarray(jax.device_get(source_matrix), dtype=np.float64)
        if b_np.ndim != 2:
            raise ValueError(f"source_matrix must be 2D, got shape {b_np.shape}")
        kirchhoff_err = float(np.max(np.abs(np.sum(b_np, axis=1)))) if b_np.shape[0] > 0 else 0.0
        if c_np.shape[1] != b_np.shape[1]:
            raise ValueError(
                f"coupling_matrix has {c_np.shape[1]} planes (axis 1, shape {c_np.shape}) but "
                f"source_matrix has {b_np.shape[1]} planes (axis 1, shape {b_np.shape})"
            )
        eff_op = c_np @ b_np.T

    if eff_op.shape[0] != eff_op.shape[1]:
        raise ValueError(
            f"Effective return operator must be square for spectral stability analysis, got {eff_op.shape}"
        )

    def _rel_asym_fro(mat: np.ndarray) -> float:
        if not np.all(np.isfinite(mat)):
            return float("nan")
        if mat.size == 0:
            return 0.0
        scale = float(np.max(np.abs(mat)))
        if scale == 0.0:
            return 0.0
        scaled = mat / scale
        return float(
            np.linalg.norm(scaled - scaled.T, ord="fro") / np.linalg.norm(scaled, ord="fro")
        )

    pot_reciprocity: float | None = None
    if potential_matrix is not None:
        g_np = np.asarray(jax.device_get(potential_matrix), dtype=np.float64)
        if g_np.ndim == 2 and g_np.shape[0] == g_np.shape[1]:
            pot_reciprocity = _rel_asym_fro(g_np)

    field_sym: float | None = None
    if e_np.shape[0] == e_np.shape[1]:
        field_sym = _rel_asym_fro(e_np)

    if not np.all(np.isfinite(eff_op)):
        spectral_radius = float("nan")
    elif eff_op.size == 0:
        spectral_radius = 0.0
    else:
        eigs = np.linalg.eigvals(eff_op)
        spectral_radius = float(np.max(np.abs(eigs)))
    l1_norm = float(np.linalg.norm(eff_op, ord=1))
    linf_norm = float(np.linalg.norm(eff_op, ord=np.inf))

    return {
        "kirchhoff_max_row_sum": kirchhoff_err,
        "potential_reciprocity_rel_err": pot_reciprocity,
        "field_symmetry_rel_err": field_sym,
        "static_operator_spectral_radius": spectral_radius,
        "l1_norm": l1_norm,
        "linf_norm": linf_norm,
        "static_operator_contraction_margin": float(1.0 - spectral_radius),
        "stability_scope": "static_linear_operator_only",
        "guarantees_nonlinear_spiking_stability": False,
        "stability_caveat": (
            "Spectral radius and contraction margin characterize only the isolated static linear "
            "operator; they do not establish stability of nonlinear, delayed, or spiking neuronal dynamics."
        ),
        "units": {
            "potential_matrix": "V/pA",
            "field_operator": "mV/mm per pA (= V/m per pA)",
            "coupling_matrix": "pA/pA",
            "source_matrix": "dimensionless",
        },
    }


_GL64_NODES_NP, _GL64_WEIGHTS_NP = np.polynomial.legendre.leggauss(64)
_GL64_PSI_NP = (0.25 * math.pi) * (_GL64_NODES_NP + 1.0)
_GL64_W_NP = (0.25 * math.pi) * _GL64_WEIGHTS_NP
_GL64_COS_NP = np.cos(_GL64_PSI_NP)
_GL64_SIN_NP = np.sin(_GL64_PSI_NP)
_GL64_COS2_NP = np.cos(2.0 * _GL64_PSI_NP)
_GL64_SIN2_NP = np.sin(2.0 * _GL64_PSI_NP)

_DENSITY_CONSERVATION_MODES = frozenset({
    "total_current",
    "coherent_power",
    "incoherent_power",
    "finite_coherence_power",
    "per_cell_current",
})


def _check_nonneg_finite_eager(arr: jax.Array, name: str) -> None:
    _check_real_numeric(arr, name)
    if not _is_traced(arr):
        arr_np = np.asarray(jax.device_get(arr), dtype=np.float64)
        if not np.all(np.isfinite(arr_np)) or not np.all(arr_np >= 0.0):
            raise ValueError(f"{name} must be finite and >= 0")


def disc_averaged_potential_v(
    delta_um: jax.Array | float,
    source_radius_um: jax.Array | float,
    obs_radius_um: jax.Array | float,
    current_pA: jax.Array | float = 1.0,
    sigma_s_per_m: jax.Array | float = 0.3,
) -> jax.Array:
    """Analytical coaxial disc-averaged mutual extracellular potential (V).

    Averages the potential produced by a uniform thin source disc of radius
    ``source_radius_um`` carrying ``current_pA`` over a coaxial receiving disc of
    radius ``obs_radius_um`` separated axially by ``delta_um``. Unlike the on-axis
    potential, this quantity is strictly reciprocal for unequal radii:
    ``G_avg(delta, R1, R2) == G_avg(-delta, R2, R1)``.

    Uses the exact decomposition of the circle-circle overlap integral evaluated
    with 64-point Gauss-Legendre quadrature on ``(0, pi/2)``. The gradient with
    respect to ``delta_um`` at ``0`` evaluates cleanly to ``0``. Invalid radii or
    conductivity raise ``ValueError`` eagerly and return ``NaN`` when traced.
    """
    d_um = _array(delta_um)
    r1_um = _array(source_radius_um)
    r2_um = _array(obs_radius_um)
    curr = _array(current_pA)
    sig = _array(sigma_s_per_m)
    _check_real_numeric(d_um, "delta_um")
    _check_real_numeric(r1_um, "source_radius_um")
    _check_real_numeric(r2_um, "obs_radius_um")
    _check_real_numeric(curr, "current_pA")
    _check_real_numeric(sig, "sigma_s_per_m")
    out_dtype = jnp.promote_types(jnp.result_type(d_um, r1_um, r2_um, curr, sig), jnp.float32)
    d_um = _array(d_um, out_dtype)
    r1_um = _array(r1_um, out_dtype)
    r2_um = _array(r2_um, out_dtype)
    curr = _array(curr, out_dtype)
    sig = _array(sig, out_dtype)

    _check_finite_eager(d_um, "delta_um")
    _check_finite_eager(curr, "current_pA")
    _check_positive_finite_eager(r1_um, "source_radius_um")
    _check_positive_finite_eager(r2_um, "obs_radius_um")
    _check_positive_finite_eager(sig, "sigma_s_per_m")

    valid = (
        jnp.isfinite(r1_um) & (r1_um > 0.0)
        & jnp.isfinite(r2_um) & (r2_um > 0.0)
        & jnp.isfinite(sig) & (sig > 0.0)
        & jnp.isfinite(d_um)
        & jnp.isfinite(curr)
    )
    one = jnp.asarray(1.0, dtype=out_dtype)
    zero = jnp.asarray(0.0, dtype=out_dtype)
    safe_r1 = jnp.where(valid, r1_um, one)
    safe_r2 = jnp.where(valid, r2_um, one)
    safe_sig = jnp.where(valid, sig, one)
    safe_d = jnp.where(valid, d_um, zero)

    # Normalize radii by max(R1, R2) and axial terms by max(R1, R2, |d|) so
    # far-field |d| / max(R1, R2) never overflows to inf / inf = NaN in float32.
    r_scale_um = jnp.maximum(safe_r1, safe_r2)
    u1 = safe_r1 / r_scale_um
    u2 = safe_r2 / r_scale_um

    # Double-where guard on |d| so jax.grad at delta_um == 0 evaluates cleanly to 0.
    nz_d = safe_d != 0.0
    abs_d = jnp.where(nz_d, jnp.abs(safe_d), zero)
    scale = jnp.maximum(r_scale_um, abs_d)
    # In the extreme point-receiver limit (R_min / R_max <= sqrt(eps)), the on-axis formula
    # matches to machine precision without catastrophic cancellation in area_tilde.
    point_thresh = math.sqrt(float(jnp.finfo(out_dtype).eps))
    use_point = jnp.minimum(u1, u2) <= point_thresh
    safe_u1 = jnp.where(use_point, one, u1)
    safe_u2 = jnp.where(use_point, one, u2)
    u_diff = safe_u1 - safe_u2
    u_sum = safe_u1 + safe_u2
    u_min = jnp.minimum(safe_u1, safe_u2)

    r_over_scale = r_scale_um / scale
    ud_s = abs_d / scale
    u_diff_s = u_diff * r_over_scale
    u_sum_s = u_sum * r_over_scale

    # Inner region 0 <= s <= |R1 - R2| (cancellation-free rationalized form).
    arg1 = u_diff_s * u_diff_s + ud_s * ud_s
    nz_arg1 = arg1 > 0.0
    denom1 = jnp.where(nz_arg1, jnp.sqrt(jnp.where(nz_arg1, arg1, one)), zero) + ud_s
    nz_denom1 = denom1 > 0.0
    safe_denom1 = jnp.where(nz_denom1, denom1, one)
    i1_tilde = jnp.where(
        nz_denom1,
        (2.0 * (math.pi ** 2)) * (u_min * u_min) * (u_diff * u_diff) / safe_denom1,
        zero,
    )

    # Outer region |R1 - R2| <= s <= R1 + R2 via 64-point Gauss-Legendre on (0, pi/2).
    cos_p = jnp.asarray(_GL64_COS_NP, dtype=out_dtype)
    sin_p = jnp.asarray(_GL64_SIN_NP, dtype=out_dtype)
    cos2_p = jnp.asarray(_GL64_COS2_NP, dtype=out_dtype)
    sin2_p = jnp.asarray(_GL64_SIN2_NP, dtype=out_dtype)
    w_p = jnp.asarray(_GL64_W_NP, dtype=out_dtype)

    u1_e = safe_u1[..., None]
    u2_e = safe_u2[..., None]
    u_diff_e = u_diff_s[..., None]
    u_sum_e = u_sum_s[..., None]
    ud_sq_e = (ud_s * ud_s)[..., None]

    s_sq = (u_diff_e * cos_p) ** 2 + (u_sum_e * sin_p) ** 2
    denom2 = jnp.sqrt(s_sq + ud_sq_e)
    u12 = u1_e * u2_e
    alpha1 = jnp.arctan2(u2_e * sin2_p, u1_e - u2_e * cos2_p)
    alpha2 = jnp.arctan2(u1_e * sin2_p, u2_e - u1_e * cos2_p)
    area_tilde = (u1_e * u1_e) * alpha1 + (u2_e * u2_e) * alpha2 - u12 * sin2_p
    integrand = ((4.0 * math.pi) * u12 * sin2_p / denom2) * area_tilde
    i2_tilde = jnp.sum(integrand * w_p, axis=-1)

    prefactor = (curr * 1e-6) / (
        (4.0 * (math.pi ** 3)) * safe_sig * scale * (safe_u1 * safe_u1) * (safe_u2 * safe_u2)
    )
    phi_quad = prefactor * (i1_tilde + i2_tilde)
    phi_ax = disc_on_axis_potential_v(safe_d, r_scale_um, curr, safe_sig)
    phi = jnp.where(use_point, phi_ax, phi_quad)
    return jnp.where(valid, phi, jnp.asarray(jnp.nan, dtype=out_dtype))


def disc_averaged_potential_matrix(
    source_z_um: jax.Array,
    source_radius_um: jax.Array | float,
    obs_z_um: jax.Array,
    obs_radius_um: jax.Array | float,
    sigma_s_per_m: jax.Array | float = 0.3,
) -> jax.Array:
    """Build reciprocal coaxial disc-averaged potential matrix ``G_avg[K_obs, M_src]`` in ``V / pA``."""
    z_src = _array(source_z_um)
    r_src = _array(source_radius_um)
    z_obs = _array(obs_z_um)
    r_obs = _array(obs_radius_um)
    if z_src.ndim != 1 or z_src.shape[0] <= 0:
        raise ValueError(f"source_z_um must be 1D non-empty, got shape {z_src.shape}")
    if r_src.ndim == 0:
        with _eager_when_fixed(r_src):
            r_src = jnp.broadcast_to(r_src, z_src.shape)
    elif r_src.shape != z_src.shape:
        raise ValueError(
            f"source_radius_um shape {r_src.shape} must match source_z_um shape {z_src.shape}"
        )
    if z_obs.ndim != 1 or z_obs.shape[0] <= 0:
        raise ValueError(f"obs_z_um must be 1D non-empty, got shape {z_obs.shape}")
    if r_obs.ndim == 0:
        with _eager_when_fixed(r_obs):
            r_obs = jnp.broadcast_to(r_obs, z_obs.shape)
    elif r_obs.shape != z_obs.shape:
        raise ValueError(
            f"obs_radius_um shape {r_obs.shape} must match obs_z_um shape {z_obs.shape}"
        )

    sig = _array(sigma_s_per_m)
    _check_real_numeric(z_src, "source_z_um")
    _check_real_numeric(r_src, "source_radius_um")
    _check_real_numeric(z_obs, "obs_z_um")
    _check_real_numeric(r_obs, "obs_radius_um")
    _check_real_numeric(sig, "sigma_s_per_m")
    out_dtype = jnp.promote_types(jnp.result_type(z_src, r_src, z_obs, r_obs, sig), jnp.float32)
    z_src = _array(z_src, out_dtype)
    r_src = _array(r_src, out_dtype)
    z_obs = _array(z_obs, out_dtype)
    r_obs = _array(r_obs, out_dtype)
    sig = _array(sig, out_dtype)

    _check_finite_eager(z_src, "source_z_um")
    _check_finite_eager(z_obs, "obs_z_um")
    with _eager_when_fixed(r_src):
        r_src_row = r_src[None, :]
    with _eager_when_fixed(r_obs):
        r_obs_col = r_obs[:, None]
    return disc_averaged_potential_v(
        z_obs[:, None] - z_src[None, :],
        r_src_row,
        r_obs_col,
        current_pA=jnp.asarray(1.0, dtype=out_dtype),
        sigma_s_per_m=sig,
    )


def density_conservation_scale(
    n_sim: jax.Array | float,
    n_bio: jax.Array | float,
    *,
    conserve: str,
    coherence_sim: jax.Array | float = 0.0,
    coherence_bio: jax.Array | float | None = None,
) -> jax.Array:
    """Return per-cell current scaling factor ``beta`` conserving the declared population quantity.

    Supported ``conserve`` modes:

    - ``"total_current"`` / ``"coherent_power"``: ``beta = n_sim / n_bio``
      (conserves ``N * beta`` and coherent field power ``N^2 * beta^2``).
    - ``"incoherent_power"``: ``beta = sqrt(n_sim / n_bio)``
      (conserves incoherent field power ``N * beta^2``).
    - ``"finite_coherence_power"``:
      ``beta = sqrt((n_sim * (1 + c_sim * (n_sim - 1))) / (n_bio * (1 + c_bio * (n_bio - 1))))``
      (conserves total expected field power / variance under pairwise coherence ``c`` in ``[0, 1]``).
    - ``"per_cell_current"``: ``beta = 1.0``.
    """
    if conserve not in _DENSITY_CONSERVATION_MODES:
        raise ValueError(
            f"conserve must be one of {sorted(_DENSITY_CONSERVATION_MODES)}, got {conserve!r}"
        )
    ns = _array(n_sim)
    nb = _array(n_bio)
    c_s = _array(coherence_sim)
    c_b = c_s if coherence_bio is None else _array(coherence_bio)
    _check_real_numeric(ns, "n_sim")
    _check_real_numeric(nb, "n_bio")
    _check_real_numeric(c_s, "coherence_sim")
    _check_real_numeric(c_b, "coherence_bio")
    out_dtype = jnp.promote_types(jnp.result_type(ns, nb, c_s, c_b), jnp.float32)
    ns = _array(ns, out_dtype)
    nb = _array(nb, out_dtype)
    c_s = _array(c_s, out_dtype)
    c_b = _array(c_b, out_dtype)

    if conserve == "finite_coherence_power":
        if not _is_traced(ns):
            ns_np = np.asarray(jax.device_get(ns), dtype=np.float64)
            if not np.all(np.isfinite(ns_np)) or not np.all(ns_np >= 1.0):
                raise ValueError("n_sim must be finite and >= 1 for finite_coherence_power")
        if not _is_traced(nb):
            nb_np = np.asarray(jax.device_get(nb), dtype=np.float64)
            if not np.all(np.isfinite(nb_np)) or not np.all(nb_np >= 1.0):
                raise ValueError("n_bio must be finite and >= 1 for finite_coherence_power")
        if not _is_traced(c_s):
            cs_np = np.asarray(jax.device_get(c_s), dtype=np.float64)
            if not np.all(np.isfinite(cs_np)) or not np.all((cs_np >= 0.0) & (cs_np <= 1.0)):
                raise ValueError("coherence_sim must be finite and in [0, 1]")
        if not _is_traced(c_b):
            cb_np = np.asarray(jax.device_get(c_b), dtype=np.float64)
            if not np.all(np.isfinite(cb_np)) or not np.all((cb_np >= 0.0) & (cb_np <= 1.0)):
                raise ValueError("coherence_bio must be finite and in [0, 1]")
        valid = (
            jnp.isfinite(ns) & (ns >= 1.0)
            & jnp.isfinite(nb) & (nb >= 1.0)
            & jnp.isfinite(c_s) & (c_s >= 0.0) & (c_s <= 1.0)
            & jnp.isfinite(c_b) & (c_b >= 0.0) & (c_b <= 1.0)
        )
        one = jnp.asarray(1.0, dtype=out_dtype)
        safe_ns = jnp.where(valid, ns, one)
        safe_nb = jnp.where(valid, nb, one)
        safe_cs = jnp.where(valid, c_s, jnp.asarray(0.0, dtype=out_dtype))
        safe_cb = jnp.where(valid, c_b, jnp.asarray(0.0, dtype=out_dtype))
        ratio = (safe_ns / safe_nb) * (
            (1.0 + safe_cs * (safe_ns - 1.0)) / (1.0 + safe_cb * (safe_nb - 1.0))
        )
        return jnp.where(valid, jnp.sqrt(ratio), jnp.asarray(jnp.nan, dtype=out_dtype))

    _check_positive_finite_eager(ns, "n_sim")
    _check_positive_finite_eager(nb, "n_bio")
    valid = jnp.isfinite(ns) & (ns > 0.0) & jnp.isfinite(nb) & (nb > 0.0)
    one = jnp.asarray(1.0, dtype=out_dtype)
    safe_ns = jnp.where(valid, ns, one)
    safe_nb = jnp.where(valid, nb, one)
    if conserve in {"total_current", "coherent_power"}:
        val = safe_ns / safe_nb
    elif conserve == "incoherent_power":
        val = jnp.sqrt(safe_ns / safe_nb)
    else:  # per_cell_current
        val = jnp.broadcast_to(one, jnp.broadcast_shapes(safe_ns.shape, safe_nb.shape))
    return jnp.where(valid, val, jnp.asarray(jnp.nan, dtype=out_dtype))


def finite_coherence_ephaptic_calibration(
    field_op: jax.Array,
    obs_index: jax.Array,
    gL_nS: jax.Array,
    k_eph_mm: jax.Array | float,
    *,
    n_sim: jax.Array | float,
    n_bio: jax.Array | float | None = None,
    coherence_sim: jax.Array | float = 0.0,
    coherence_bio: jax.Array | float | None = None,
    cross_to_self_ratio: jax.Array | float | None = None,
    target_rms_mv_per_mm: jax.Array | float | None = None,
    model_rms_mv_per_mm: jax.Array | float | None = None,
    conserve: str = "finite_coherence_power",
    local_mask: jax.Array | None = None,
) -> dict[str, Any]:
    """Calibrate planar ephaptic coupling with explicit coherence-on-variance and density rules.

    Coherence acts on the **field power / variance** (``M_L(b) = P_cross / P_self = c * (N - 1)``),
    so the RMS field amplitude factor is ``sqrt(1 + M_L(b))``.

    Calibration mode:

    - ``"rms_field"`` when both ``target_rms_mv_per_mm`` and ``model_rms_mv_per_mm`` are given:
      ``alpha_calibrated = target_rms_mv_per_mm / model_rms_mv_per_mm``.
    - ``"variance_scaling"`` when neither RMS argument is given:
      ``power_factor = finite_coherence_power_ratio * density_scale^2`` and
      ``alpha_calibrated = sqrt(power_factor)``. Under ``conserve="finite_coherence_power"``
      this equals ``1.0`` (variance conserved); under ``conserve="per_cell_current"`` with
      ``n_sim == n_bio`` and ``coherence_sim == 0`` it equals ``sqrt(1 + M_bio)``.
    Passing only one of the two RMS arguments, both ``cross_to_self_ratio`` and
    ``coherence_bio``, or ``cross_to_self_ratio > n_bio - 1`` raises ``ValueError``.
    """
    if (target_rms_mv_per_mm is None) != (model_rms_mv_per_mm is None):
        raise ValueError("Provide both target_rms_mv_per_mm and model_rms_mv_per_mm, or neither")
    if cross_to_self_ratio is not None and coherence_bio is not None:
        raise ValueError("Provide either cross_to_self_ratio or coherence_bio, not both")

    nb_arg = n_sim if n_bio is None else n_bio
    ns_raw = _array(n_sim)
    nb_raw = _array(nb_arg)
    cs_raw = _array(coherence_sim)
    cb_raw = _array(0.0 if coherence_bio is None else coherence_bio)
    mb_raw = _array(0.0 if cross_to_self_ratio is None else cross_to_self_ratio)
    _check_real_numeric(ns_raw, "n_sim")
    _check_real_numeric(nb_raw, "n_bio")
    _check_real_numeric(cs_raw, "coherence_sim")
    if coherence_bio is not None:
        _check_real_numeric(cb_raw, "coherence_bio")
    if cross_to_self_ratio is not None:
        _check_real_numeric(mb_raw, "cross_to_self_ratio")
    out_dtype = jnp.promote_types(
        jnp.result_type(ns_raw, nb_raw, cs_raw, cb_raw, mb_raw),
        jnp.float32,
    )
    ns = _array(ns_raw, out_dtype)
    nb = _array(nb_raw, out_dtype)
    c_s = _array(cs_raw, out_dtype)
    if not _is_traced(c_s):
        cs_np = np.asarray(jax.device_get(c_s), dtype=np.float64)
        if not np.all(np.isfinite(cs_np)) or not np.all((cs_np >= 0.0) & (cs_np <= 1.0)):
            raise ValueError("coherence_sim must be finite and in [0, 1]")

    # Derive effective biological pairwise coherence BEFORE calling density_conservation_scale
    # so cross_to_self_ratio = c * (n_bio - 1) and coherence_bio = c are strictly identical.
    valid_m = True
    if cross_to_self_ratio is not None:
        m_bio = _array(mb_raw, out_dtype)
        _check_nonneg_finite_eager(m_bio, "cross_to_self_ratio")
        if not _is_traced(m_bio) and not _is_traced(nb):
            mb_np = np.asarray(jax.device_get(m_bio), dtype=np.float64)
            nb_np = np.asarray(jax.device_get(nb), dtype=np.float64)
            max_m = np.maximum(nb_np - 1.0, 0.0)
            if np.any(mb_np > max_m):
                raise ValueError("cross_to_self_ratio must be <= max(n_bio - 1, 0)")
        safe_nm1 = jnp.where(nb > 1.0, nb - 1.0, jnp.asarray(1.0, dtype=out_dtype))
        c_b_eff = jnp.where(nb > 1.0, m_bio / safe_nm1, jnp.asarray(0.0, dtype=out_dtype))
        valid_m = jnp.isfinite(m_bio) & (m_bio >= 0.0) & (m_bio <= jnp.maximum(nb - 1.0, 0.0))
    else:
        c_b_eff = c_s if coherence_bio is None else _array(cb_raw, out_dtype)
        if not _is_traced(c_b_eff):
            cb_np = np.asarray(jax.device_get(c_b_eff), dtype=np.float64)
            if not np.all(np.isfinite(cb_np)) or not np.all((cb_np >= 0.0) & (cb_np <= 1.0)):
                raise ValueError("coherence_bio must be finite and in [0, 1]")
        m_bio = c_b_eff * jnp.maximum(nb - 1.0, 0.0)

    if conserve == "finite_coherence_power":
        valid_n = jnp.isfinite(ns) & (ns >= 1.0) & jnp.isfinite(nb) & (nb >= 1.0)
    else:
        valid_n = jnp.isfinite(ns) & (ns > 0.0) & jnp.isfinite(nb) & (nb > 0.0)

    valid_coh = (
        valid_n
        & jnp.isfinite(c_s) & (c_s >= 0.0) & (c_s <= 1.0)
        & jnp.isfinite(c_b_eff) & (c_b_eff >= 0.0) & (c_b_eff <= 1.0)
        & valid_m
    )

    beta = density_conservation_scale(
        ns,
        nb,
        conserve=conserve,
        coherence_sim=c_s,
        coherence_bio=c_b_eff,
    )
    one = jnp.asarray(1.0, dtype=out_dtype)
    zero = jnp.asarray(0.0, dtype=out_dtype)
    nan_out = jnp.asarray(jnp.nan, dtype=out_dtype)
    safe_ns = jnp.where(valid_coh, ns, one)
    safe_nb = jnp.where(valid_coh, nb, one)
    safe_cs = jnp.where(valid_coh, c_s, zero)
    safe_m_bio = jnp.where(valid_coh, m_bio, zero)
    nb_over_ns = safe_nb / safe_ns
    finite_coh_power_ratio = jnp.where(
        valid_coh,
        nb_over_ns * ((1.0 + safe_m_bio) / (1.0 + safe_cs * jnp.maximum(safe_ns - 1.0, 0.0))),
        nan_out,
    )

    if target_rms_mv_per_mm is not None and model_rms_mv_per_mm is not None:
        t_raw = _array(target_rms_mv_per_mm)
        m_raw = _array(model_rms_mv_per_mm)
        _check_real_numeric(t_raw, "target_rms_mv_per_mm")
        _check_real_numeric(m_raw, "model_rms_mv_per_mm")
        rms_dtype = jnp.promote_types(beta.dtype, jnp.result_type(t_raw, m_raw))
        t_rms = _array(t_raw, rms_dtype)
        m_rms = _array(m_raw, rms_dtype)
        _check_positive_finite_eager(t_rms, "target_rms_mv_per_mm")
        _check_positive_finite_eager(m_rms, "model_rms_mv_per_mm")
        calibration_mode = "rms_field"
        valid_rms = (
            valid_coh
            & jnp.isfinite(t_rms) & (t_rms > 0.0)
            & jnp.isfinite(m_rms) & (m_rms > 0.0)
        )
        safe_m_rms = jnp.where(valid_rms, m_rms, jnp.asarray(1.0, dtype=rms_dtype))
        alpha_cal = jnp.where(valid_rms, t_rms / safe_m_rms, jnp.asarray(jnp.nan, dtype=rms_dtype))
        power_factor = alpha_cal * alpha_cal
        rms_factor = alpha_cal
    else:
        calibration_mode = "variance_scaling"
        power_factor = finite_coh_power_ratio * (beta * beta)
        rms_factor = jnp.sqrt(power_factor)
        alpha_cal = rms_factor

    coupling = planar_ephaptic_coupling_matrix(
        field_op, obs_index, gL_nS, k_eph_mm, alpha=alpha_cal, local_mask=local_mask
    )
    return {
        "coupling_matrix": coupling,
        "alpha_calibrated": alpha_cal,
        "calibration_mode": calibration_mode,
        "coherence_acts_on": "field_variance_power",
        "conserved_quantity": conserve,
        "density_scale": beta,
        "coherent_power_ratio": jnp.where(valid_coh, nb_over_ns ** 2, nan_out),
        "incoherent_power_ratio": jnp.where(valid_coh, nb_over_ns, nan_out),
        "finite_coherence_power_ratio": finite_coh_power_ratio,
        "rms_amplitude_factor": rms_factor,
        "power_factor": power_factor,
        "units": {
            "field_operator": "mV/mm per pA (= V/m per pA)",
            "coupling_matrix": "pA/pA",
            "alpha_calibrated": "dimensionless",
            "density_scale": "dimensionless",
        },
    }


__all__ = [
    "density_conservation_scale",
    "disc_averaged_potential_matrix",
    "disc_averaged_potential_v",
    "disc_on_axis_potential_v",
    "disc_potential_matrix",
    "ephaptic_operator_diagnostics",
    "finite_coherence_ephaptic_calibration",
    "kirchhoff_planar_source_matrix",
    "planar_ephaptic_coupling_matrix",
    "planar_ephaptic_field_operator",
    "slab_mean_axial_field_mv_per_mm",
]
