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

from ..validation import _is_traced


def _eager_when_fixed(*args: Any):
    """Context for an operation on arguments as the caller gave them.

    Inside ``jit`` every ``jnp`` operation is traced, also on a fixed argument. When no argument
    holds a tracer the operation runs at compile time, so its result stays concrete and the host
    checks below see it; otherwise the operation is traced as usual.
    """
    if any(_is_traced(leaf) for arg in args for leaf in jax.tree_util.tree_leaves(arg)):
        return contextlib.nullcontext()
    return jax.ensure_compile_time_eval()


def _array(x: Any, dtype: Any = None) -> jax.Array:
    """``jnp.asarray(x, dtype)``, concrete when ``x`` holds no tracer."""
    with _eager_when_fixed(x):
        return jnp.asarray(x, dtype=dtype)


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


def _check_slab_edges_eager(lo_um: jax.Array, hi_um: jax.Array) -> None:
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

    valid = jnp.isfinite(r_um) & (r_um > 0.0) & jnp.isfinite(sig) & (sig > 0.0)
    safe_r_m = jnp.where(valid, r_um * 1e-6, jnp.asarray(1.0, dtype=out_dtype))
    safe_sig = jnp.where(valid, sig, jnp.asarray(1.0, dtype=out_dtype))
    d_m = d_um * 1e-6

    # Double-where guard on |d| so jax.grad at d_m == 0 evaluates cleanly to 0
    nonzero = d_m != 0.0
    abs_d_m = jnp.where(nonzero, jnp.abs(d_m), jnp.asarray(0.0, dtype=out_dtype))
    phi = (curr * 1e-12) / (2.0 * math.pi * safe_sig * (jnp.sqrt(safe_r_m * safe_r_m + d_m * d_m) + abs_d_m))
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
    a_um = _array(slab_lo_um)
    b_um = _array(slab_hi_um)
    out_dtype = jnp.promote_types(
        jnp.result_type(
            z_d,
            _array(radius_um),
            a_um,
            b_um,
            _array(current_pA),
            _array(sigma_s_per_m),
        ),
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
    tol_traced = _is_traced(tol)
    if not tol_traced:
        tol_f = float(tol)
        if not math.isfinite(tol_f) or tol_f < 0.0:
            raise ValueError(f"tol must be finite and >= 0, got {tol_f}")
    if not any(_is_traced(leaf) for leaf in jax.tree_util.tree_leaves(plane_weights)):
        # Fixed weights get their shape, dtype and finiteness checked on the host even when ``tol``
        # is traced; the conservation test depends on ``tol``.
        given = np.asarray(jax.device_get(plane_weights))
        if np.iscomplexobj(given):
            raise ValueError(f"plane_weights must be real, got dtype {given.dtype}")
        if given.ndim != 2 or given.shape[0] <= 0 or given.shape[1] <= 0:
            raise ValueError(f"plane_weights must be a non-empty 2D array, got shape {given.shape}")
        values = np.asarray(given, dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise ValueError("plane_weights must be finite")
        if not tol_traced:
            eps = float(jnp.finfo(given.dtype).eps) if jnp.issubdtype(given.dtype, jnp.floating) else float(np.finfo(np.float64).eps)
            threshold = max(tol_f, min(4.0 * given.shape[1] * eps, 0.01))
            scale = np.sum(np.abs(values), axis=1)
            excess = np.abs(np.sum(values, axis=1)) - threshold * scale
            if np.any(excess > 0.0):
                worst = int(np.argmax(excess))
                rel = float(np.abs(np.sum(values[worst])) / scale[worst])
                raise ValueError(
                    "Kirchhoff conservation violated in plane_weights: "
                    f"max |row sum| / sum |w| = {rel:.3e} > {threshold:.3e} (row {worst})"
                )
            return jnp.asarray(plane_weights)

    w = _array(plane_weights)
    if w.ndim != 2 or w.shape[0] <= 0 or w.shape[1] <= 0:
        raise ValueError(f"plane_weights must be a non-empty 2D array, got shape {w.shape}")
    if jnp.issubdtype(w.dtype, jnp.complexfloating):
        raise ValueError(f"plane_weights must be real, got dtype {w.dtype}")
    if jnp.issubdtype(w.dtype, jnp.floating):
        eps = float(jnp.finfo(w.dtype).eps)
    else:
        eps = float(np.finfo(np.float64).eps)
        w = _array(w, jnp.result_type(float))
    acc = jnp.promote_types(w.dtype, jnp.float32)
    w_acc = _array(w, acc)
    threshold = jnp.maximum(jnp.asarray(tol, dtype=acc), min(4.0 * w.shape[1] * eps, 0.01))
    row_ok = jnp.abs(jnp.sum(w_acc, axis=1)) <= threshold * jnp.sum(jnp.abs(w_acc), axis=1)
    row_ok = row_ok & jnp.all(jnp.isfinite(w), axis=1)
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
    dz_m = (jnp.asarray(hi_um, dtype=phi_a.dtype) - jnp.asarray(lo_um, dtype=phi_a.dtype)) * 1e-6
    valid_slab = jnp.isfinite(dz_m) & (dz_m > 0.0)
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
    idx_traced = any(_is_traced(leaf) for leaf in jax.tree_util.tree_leaves(obs_index))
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

    dtype = jnp.result_type(e, gL, k_mm, alp)
    if not jnp.issubdtype(dtype, jnp.floating):
        dtype = jnp.result_type(dtype, jnp.float32)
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
        _check_finite_eager(mask, "local_mask")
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

    pot_reciprocity: float | None = None
    if potential_matrix is not None:
        g_np = np.asarray(jax.device_get(potential_matrix), dtype=np.float64)
        if g_np.ndim == 2 and g_np.shape[0] == g_np.shape[1]:
            g_norm = float(np.linalg.norm(g_np, ord="fro"))
            pot_reciprocity = float(np.linalg.norm(g_np - g_np.T, ord="fro") / max(g_norm, 1e-30))

    field_sym: float | None = None
    if e_np.shape[0] == e_np.shape[1]:
        e_norm = float(np.linalg.norm(e_np, ord="fro"))
        field_sym = float(np.linalg.norm(e_np - e_np.T, ord="fro") / max(e_norm, 1e-30))

    eigs = np.linalg.eigvals(eff_op)
    spectral_radius = float(np.max(np.abs(eigs))) if eigs.size else 0.0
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


__all__ = [
    "disc_on_axis_potential_v",
    "disc_potential_matrix",
    "ephaptic_operator_diagnostics",
    "kirchhoff_planar_source_matrix",
    "planar_ephaptic_coupling_matrix",
    "planar_ephaptic_field_operator",
    "slab_mean_axial_field_mv_per_mm",
]
