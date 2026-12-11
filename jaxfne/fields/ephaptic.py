"""Physically grounded thin-disc volume-conductor and Kirchhoff-conserving planar ephaptic operators.

All physical inputs use explicit units (micrometers for coordinates/radii/slabs,
millimeters for ephaptic coupling sensitivity ``k_eph_mm``, siemens per meter for
conductivity ``sigma_s_per_m``, picoamperes for currents, nanosiemens for leak
conductance), pure JAX operations with ``Precision.HIGHEST`` contractions, and
automatic-differentiation-safe boundaries at ``delta_um = 0``.
"""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
from jax import core as jax_core
import numpy as np


def _is_traced(val: Any) -> bool:
    return isinstance(val, jax_core.Tracer)


def _check_positive_finite_eager(arr: jax.Array, name: str) -> None:
    if not _is_traced(arr):
        arr_np = np.asarray(jax.device_get(arr), dtype=np.float64)
        if not np.all(np.isfinite(arr_np)) or not np.all(arr_np > 0.0):
            raise ValueError(f"{name} must be finite and strictly positive")


def _check_finite_eager(arr: jax.Array, name: str) -> None:
    if not _is_traced(arr):
        arr_np = np.asarray(jax.device_get(arr), dtype=np.float64)
        if not np.all(np.isfinite(arr_np)):
            raise ValueError(f"{name} must be finite")


def disc_on_axis_potential_v(
    delta_um: jax.Array | float,
    radius_um: jax.Array | float,
    current_pA: jax.Array | float = 1.0,
    sigma_s_per_m: jax.Array | float = 0.3,
) -> jax.Array:
    """Analytical on-axis extracellular potential (V) of a uniform thin disc source.

    Evaluates
    ``Phi(delta) = (I / (2 * pi * R^2 * sigma)) * (sqrt(R^2 + delta^2) - |delta|)``
    in volts, with AD-safe subgradient handling at ``delta_um == 0``.
    """
    d_um = jnp.asarray(delta_um)
    r_um = jnp.asarray(radius_um)
    curr = jnp.asarray(current_pA)
    sig = jnp.asarray(sigma_s_per_m)
    out_dtype = jnp.result_type(d_um, r_um, curr, sig)
    if not jnp.issubdtype(out_dtype, jnp.floating):
        out_dtype = jnp.result_type(out_dtype, jnp.float32)
    d_um = jnp.asarray(d_um, dtype=out_dtype)
    r_um = jnp.asarray(r_um, dtype=out_dtype)
    curr = jnp.asarray(current_pA, dtype=out_dtype)
    sig = jnp.asarray(sigma_s_per_m, dtype=out_dtype)

    _check_finite_eager(d_um, "delta_um")
    _check_finite_eager(curr, "current_pA")
    _check_positive_finite_eager(r_um, "radius_um")
    _check_positive_finite_eager(sig, "sigma_s_per_m")

    valid = jnp.isfinite(r_um) & (r_um > 0.0) & jnp.isfinite(sig) & (sig > 0.0)
    safe_r_m = jnp.where(valid, r_um * 1e-6, jnp.asarray(1.0, dtype=out_dtype))
    safe_sig = jnp.where(valid, sig, jnp.asarray(1.0, dtype=out_dtype))
    d_m = d_um * 1e-6

    # Double-where guard on |d| so jax.grad at d_m == 0 evaluates cleanly to 0
    nonzero = d_m != 0.0
    abs_d_m = jnp.where(nonzero, jnp.abs(d_m), jnp.asarray(0.0, dtype=out_dtype))
    surf_density = (curr * 1e-12) / (math.pi * safe_r_m * safe_r_m)
    phi = surf_density / (2.0 * safe_sig) * (jnp.sqrt(safe_r_m * safe_r_m + d_m * d_m) - abs_d_m)
    return jnp.where(valid, phi, jnp.asarray(jnp.nan, dtype=out_dtype))


def slab_mean_axial_field_mv_per_mm(
    z_disc_um: jax.Array | float,
    radius_um: jax.Array | float,
    slab_lo_um: jax.Array | float,
    slab_hi_um: jax.Array | float,
    current_pA: jax.Array | float = 1.0,
    sigma_s_per_m: jax.Array | float = 0.3,
) -> jax.Array:
    """Exact slab-averaged axial electric field ``E_axis = -E_z`` in ``mV/mm`` (``= V/m``)."""
    z_d = jnp.asarray(z_disc_um)
    a_um = jnp.asarray(slab_lo_um)
    b_um = jnp.asarray(slab_hi_um)
    out_dtype = jnp.result_type(
        z_d,
        jnp.asarray(radius_um),
        a_um,
        b_um,
        jnp.asarray(current_pA),
        jnp.asarray(sigma_s_per_m),
    )
    if not jnp.issubdtype(out_dtype, jnp.floating):
        out_dtype = jnp.result_type(out_dtype, jnp.float32)
    z_d = jnp.asarray(z_d, dtype=out_dtype)
    a_um = jnp.asarray(a_um, dtype=out_dtype)
    b_um = jnp.asarray(b_um, dtype=out_dtype)

    _check_finite_eager(z_d, "z_disc_um")
    _check_finite_eager(a_um, "slab_lo_um")
    _check_finite_eager(b_um, "slab_hi_um")
    if not _is_traced(a_um) and not _is_traced(b_um):
        if not bool(jnp.all(b_um > a_um)):
            raise ValueError("slab_hi_um must be strictly greater than slab_lo_um")

    valid_slab = jnp.isfinite(a_um) & jnp.isfinite(b_um) & (b_um > a_um)
    safe_dz_m = jnp.where(valid_slab, (b_um - a_um) * 1e-6, jnp.asarray(1.0, dtype=out_dtype))
    phi_a = disc_on_axis_potential_v(a_um - z_d, radius_um, current_pA, sigma_s_per_m)
    phi_b = disc_on_axis_potential_v(b_um - z_d, radius_um, current_pA, sigma_s_per_m)
    mean_ez = (phi_a - phi_b) / safe_dz_m  # V/m == mV/mm
    return jnp.where(valid_slab, -mean_ez, jnp.asarray(jnp.nan, dtype=out_dtype))


def kirchhoff_planar_source_matrix(plane_weights: jax.Array | np.ndarray, tol: float = 1e-12) -> jax.Array:
    """Validate and return Kirchhoff-conserving planar source weights ``(n_sources, n_planes)``.

    Raises ``ValueError`` if ``plane_weights`` is non-2D, nonfinite, or any row
    violates ``|sum_p w_{r,p}| <= tol``.
    """
    w = jnp.asarray(plane_weights)
    if w.ndim != 2 or w.shape[0] <= 0 or w.shape[1] <= 0:
        raise ValueError(f"plane_weights must be a non-empty 2D array, got shape {w.shape}")
    _check_finite_eager(w, "plane_weights")
    if not _is_traced(w):
        row_sums = np.abs(np.sum(np.asarray(jax.device_get(w), dtype=np.float64), axis=1))
        max_err = float(np.max(row_sums))
        if max_err > float(tol):
            raise ValueError(
                f"Kirchhoff conservation violated in plane_weights: max |row sum|={max_err:.3e} > tol={tol:.3e}"
            )
    return w


def planar_ephaptic_field_operator(
    source_z_um: jax.Array,
    source_radius_um: jax.Array | float,
    obs_slabs_um: jax.Array,
    sigma_s_per_m: jax.Array | float = 0.3,
) -> jax.Array:
    """Build slab-averaged planar ephaptic field matrix ``e[K_obs, M_src]`` in ``mV/mm per pA``."""
    z_src = jnp.asarray(source_z_um)
    r_src = jnp.asarray(source_radius_um)
    slabs = jnp.asarray(obs_slabs_um)
    if z_src.ndim != 1 or z_src.shape[0] <= 0:
        raise ValueError(f"source_z_um must be 1D non-empty, got shape {z_src.shape}")
    if r_src.ndim == 0:
        r_src = jnp.broadcast_to(r_src, z_src.shape)
    elif r_src.shape != z_src.shape:
        raise ValueError(
            f"source_radius_um shape {r_src.shape} must match source_z_um shape {z_src.shape}"
        )
    if slabs.ndim != 2 or slabs.shape[1] != 2 or slabs.shape[0] <= 0:
        raise ValueError(f"obs_slabs_um must have shape (K_obs, 2), got {slabs.shape}")

    out_dtype = jnp.result_type(z_src, r_src, slabs, jnp.asarray(sigma_s_per_m))
    if not jnp.issubdtype(out_dtype, jnp.floating):
        out_dtype = jnp.result_type(out_dtype, jnp.float32)
    z_src = jnp.asarray(z_src, dtype=out_dtype)
    r_src = jnp.asarray(r_src, dtype=out_dtype)
    slabs = jnp.asarray(slabs, dtype=out_dtype)
    sig = jnp.asarray(sigma_s_per_m, dtype=out_dtype)

    return slab_mean_axial_field_mv_per_mm(
        z_src[None, :],
        r_src[None, :],
        slabs[:, 0:1],
        slabs[:, 1:2],
        current_pA=jnp.asarray(1.0, dtype=out_dtype),
        sigma_s_per_m=sig,
    )


def planar_ephaptic_coupling_matrix(
    field_op: jax.Array,
    obs_index: jax.Array,
    gL_nS: jax.Array,
    k_eph_mm: jax.Array | float,
    alpha: jax.Array | float = 1.0,
    local_mask: jax.Array | None = None,
) -> jax.Array:
    """Build dimensionless ephaptic feedback coupling matrix ``C[N_cells, M_src]`` in ``pA/pA``."""
    e = jnp.asarray(field_op)
    idx = jnp.asarray(obs_index, dtype=jnp.int32)
    gL = jnp.asarray(gL_nS)
    k_mm = jnp.asarray(k_eph_mm)
    if e.ndim != 2:
        raise ValueError(f"field_op must be 2D (K_obs, M_src), got shape {e.shape}")
    if idx.ndim != 1 or gL.shape != idx.shape:
        raise ValueError(
            f"obs_index and gL_nS must be 1D with matching length, got {idx.shape} vs {gL.shape}"
        )
    if k_mm.ndim == 0:
        k_mm = jnp.broadcast_to(k_mm, gL.shape)
    elif k_mm.shape != gL.shape:
        raise ValueError(f"k_eph_mm shape {k_mm.shape} must match gL_nS shape {gL.shape}")

    _check_finite_eager(e, "field_op")
    _check_finite_eager(gL, "gL_nS")
    _check_finite_eager(k_mm, "k_eph_mm")
    alp = jnp.asarray(alpha, dtype=e.dtype)
    _check_finite_eager(alp, "alpha")

    gain = alp * jnp.asarray(gL, dtype=e.dtype) * jnp.asarray(k_mm, dtype=e.dtype)
    C = gain[:, None] * e[idx, :]
    if local_mask is not None:
        mask = jnp.asarray(local_mask, dtype=e.dtype)
        if mask.shape != C.shape:
            raise ValueError(f"local_mask shape {mask.shape} must match C shape {C.shape}")
        C = C * mask
    return C


__all__ = [
    "disc_on_axis_potential_v",
    "kirchhoff_planar_source_matrix",
    "planar_ephaptic_coupling_matrix",
    "planar_ephaptic_field_operator",
    "slab_mean_axial_field_mv_per_mm",
]
