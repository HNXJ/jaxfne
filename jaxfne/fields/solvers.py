"""Experimental PDE field solvers for jaxfne."""

import hashlib
import hmac
import json
import os

import jax
import jax.numpy as jnp
import numpy as np
from typing import Any, Mapping, Sequence, Tuple, Dict

from ..validation import _holds_tracer, _is_traced

# Legacy absolute residual-norm threshold retained for backward import compatibility;
# convergence_status is now gated by normalized backward error and relative source compatibility.
RESIDUAL_NORM_TOL = 1e-3
BACKWARD_ERROR_TOL_F32 = 1e-4
BACKWARD_ERROR_TOL_F64 = 1e-10
COMPATIBILITY_REL_TOL_F32 = 1e-5
COMPATIBILITY_REL_TOL_F64 = 1e-10

# P-077 (Hamm 2026-11-29): each manifest experimental_poisson_1d returns carries an HMAC receipt under a key that
# lives only in this process. It binds the producer, configuration, input and output hashes and the reported
# status. A hand-written manifest, one edited after the solve, or one from another process does not verify.
_RECEIPT_KEY = os.urandom(32)
_RECEIPT_KIND = "hmac-sha256/process-local"
_RECEIPT_REQUIRED = (
    "producer",
    "producer_version",
    "dx",
    "n_nodes",
    "sources_sha256",
    "conductivity_sha256",
    "phi_sha256",
    "residual_sha256",
    "field_solver_status",
    "boundary_condition",
    "gauge_choice",
    "residual_norm",
    "projected_residual_norm",
    "numerical_backward_error",
    "source_compatibility_error",
    "numerical_converged",
    "source_compatible",
    "convergence_status",
    "failure_reason",
    "precision",
)


def _array_sha256(x: Any) -> str:
    """sha256 of an array's shape and float64 values (float32 -> float64 is exact, so either copy hashes alike)."""
    a = np.ascontiguousarray(np.asarray(x, dtype=np.float64))
    return hashlib.sha256(repr(a.shape).encode() + a.tobytes()).hexdigest()


def _receipt_digest(manifest: Mapping[str, Any], keys: Sequence[str]) -> str:
    payload = json.dumps({k: manifest.get(k) for k in keys}, sort_keys=True)
    return hmac.new(_RECEIPT_KEY, payload.encode(), hashlib.sha256).hexdigest()


def _sign_manifest(manifest: Dict[str, Any], *, dx: float, sources: Any, conductivity: Any, phi: Any,
                   residual: Any) -> None:
    from .._model import _JAXFNE_VERSION

    manifest.update({
        "producer": "jaxfne.fields.solvers.experimental_poisson_1d",
        "producer_version": _JAXFNE_VERSION,
        "dx": float(dx),
        "n_nodes": int(np.shape(sources)[0]),
        "sources_sha256": _array_sha256(sources),
        "conductivity_sha256": _array_sha256(conductivity),
        "phi_sha256": _array_sha256(phi),
        "residual_sha256": _array_sha256(residual),
    })
    keys = sorted(manifest)
    manifest["receipt"] = {"kind": _RECEIPT_KIND, "signed_keys": keys, "digest": _receipt_digest(manifest, keys)}


def poisson_manifest_provenance(manifest: Any, phi: Any) -> str:
    """``"VERIFIED"`` iff ``manifest`` carries this process's experimental_poisson_1d receipt, its signed fields
    are unchanged, and ``phi`` has the values and shape the receipt binds; else ``"UNKNOWN"``. Keys added after
    the solve (the neuron-table bridge's bins) are not signed."""
    receipt = manifest.get("receipt") if isinstance(manifest, Mapping) else None
    if not isinstance(receipt, Mapping) or receipt.get("kind") != _RECEIPT_KIND:
        return "UNKNOWN"
    keys = receipt.get("signed_keys")
    if not isinstance(keys, list) or not set(_RECEIPT_REQUIRED) <= set(keys) or "receipt" in keys:
        return "UNKNOWN"
    digest = receipt.get("digest")
    if not isinstance(digest, str) or not digest.isascii():
        return "UNKNOWN"
    if not hmac.compare_digest(digest, _receipt_digest(manifest, keys)):
        return "UNKNOWN"
    if phi is None:
        return "UNKNOWN"
    try:
        phi_hash = _array_sha256(phi)
    except (TypeError, ValueError):
        return "UNKNOWN"
    return "VERIFIED" if phi_hash == manifest.get("phi_sha256") else "UNKNOWN"

def _is_bool_like(val: Any) -> bool:
    if isinstance(val, (bool, np.bool_)):
        return True
    dtype = getattr(val, "dtype", None)
    if dtype is None:
        return False
    try:
        return np.dtype(dtype) == np.bool_
    except TypeError:
        return False


def _contains_bool_leaf(val: Any) -> bool:
    if _is_bool_like(val):
        return True
    if isinstance(val, (list, tuple)):
        return any(_contains_bool_leaf(item) for item in val)
    if isinstance(val, np.ndarray) and val.dtype == object:
        return any(_contains_bool_leaf(item) for item in val.flat)
    return False


def _check_positive_finite_eager(val: Any, name: str) -> None:
    if _contains_bool_leaf(val):
        raise ValueError(f"{name} must be numeric, not boolean")
    raw = np.asarray(jax.device_get(val))
    if raw.dtype == np.bool_:
        raise ValueError(f"{name} must be numeric, not boolean")
    arr = raw.astype(np.float64)
    if not np.all(np.isfinite(arr)) or bool(np.any(arr <= 0.0)):
        raise ValueError(f"{name} must be finite and strictly positive (> 0)")


def experimental_poisson_1d(
    sources: jax.Array,
    conductivity: "float | jax.Array",
    dx: float,
    boundary: str = "mean_zero_neumann",
    gauge: str = "mean_zero",
    precision: str = "float32",
) -> Tuple[jax.Array, jax.Array, Dict[str, Any]]:
    """Experimental 1D Poisson solver with Neumann boundaries and mean-zero gauge.

    Solves: d/dx (conductivity * d/dx phi) = -sources

    ``conductivity`` accepts either a scalar (uniform medium) or a per-face
    array of shape ``(N-1,)`` giving the positive conductivity between each pair
    of adjacent grid nodes (a piecewise-constant layered medium). Both uniform
    and layered inputs execute the exact ``O(N)`` telescopic-flux integration of
    the 1D Neumann Laplacian ``-(1/dx^2) D^T diag(sigma_face) D phi = -sources``
    after projecting ``b = -sources`` onto the zero-mean subspace ``1^perp`` and
    applying mean-zero gauge centering.

    Physical domain: ``dx`` must be finite and strictly positive, and all face
    conductivities must be finite and strictly positive (``sigma_face > 0``).
    Eager calls with nonpositive or nonfinite ``dx`` or ``conductivity`` raise
    ``ValueError``; under ``jax.jit`` tracing, nonpositive face conductivities
    fail closed with ``NaN`` outputs.

    Convergence contract: ``convergence_status == "converged"`` requires both:
    (1) ``numerical_converged``: normalized backward error on the projected
        consistent system ``||A phi - Pi b||_2 / (||A||_F ||phi||_2 + ||Pi b||_2)``
        within precision tolerance (``1e-4`` for float32, ``1e-10`` for float64;
        ``0.0`` when both numerator and denominator are zero), and
    (2) ``source_compatible``: relative Neumann compatibility defect
        ``||(I - Pi) b||_2 / ||b||_2`` within tolerance (``1e-5`` for float32,
        ``1e-10`` for float64; ``0.0`` when ``||b||_2 == 0``).

    Parameters
    ----------
    sources : jax.Array
        1D array of current/charge sources.
    conductivity : float or jax.Array
        Strictly positive conductivity scalar (uniform medium) or per-face
        array of shape ``(N-1,)`` (layered medium).
    dx : float
        Strictly positive grid spacing.
    boundary : str, default "mean_zero_neumann"
        Boundary condition choice.
    gauge : str, default "mean_zero"
        Gauge choice.
    precision : str, default "float32"
        Numerical dtype for the solve (``"float32"`` or ``"float64"``).
        Pass ``"float64"`` (with ``jax.config.update("jax_enable_x64", True)``
        already enabled) for double precision. This function never mutates the
        global JAX config itself.

    Returns
    -------
    phi : jax.Array
        Solved potential array.
    residual : jax.Array
        Residual array of the original system ``(A @ phi - b)``.
    manifest : dict
        Solver metadata manifest with separated numerical and compatibility diagnostics.
    """
    if precision not in ("float32", "float64"):
        raise ValueError(
            f"precision must be 'float32' or 'float64', got {precision!r}"
        )
    # P-070: boundary and gauge are not consumed by the solver; refuse unsupported values, do not record only.
    if boundary != "mean_zero_neumann":
        raise ValueError(
            f"boundary must be 'mean_zero_neumann' (the only supported boundary), got {boundary!r}"
        )
    if gauge != "mean_zero":
        raise ValueError(
            f"gauge must be 'mean_zero' (the only supported gauge), got {gauge!r}"
        )
    if precision == "float64" and not jax.config.jax_enable_x64:
        raise ValueError(
            "experimental_poisson_1d(precision='float64') requires x64 to already be "
            "enabled -- call jax.config.update('jax_enable_x64', True) before creating "
            "any array in this process (this repo's standing x64-before-arrays "
            "convention). Refusing to silently fall back to float32 or silently return "
            "float64-labeled-but-actually-truncated output."
        )
    solve_dtype = jnp.float64 if precision == "float64" else jnp.float32

    if _contains_bool_leaf(dx):
        raise ValueError("dx must be numeric, not boolean")
    if not _holds_tracer(dx):
        _check_positive_finite_eager(dx, "dx")
    dx_arr = jnp.asarray(dx, dtype=solve_dtype)
    if dx_arr.ndim != 0:
        raise ValueError(f"dx must be a scalar, got shape {dx_arr.shape}")
    safe_dx = jnp.where(jnp.isfinite(dx_arr) & (dx_arr > 0.0), dx_arr, jnp.nan) if _holds_tracer(dx) else dx_arr

    sources_jnp = jnp.asarray(sources, dtype=solve_dtype)
    if sources_jnp.ndim != 1 or sources_jnp.shape[0] < 1:
        raise ValueError(f"sources must be a non-empty 1D array, got shape {sources_jnp.shape}")
    if not _is_traced(sources_jnp):
        if not np.all(np.isfinite(np.asarray(jax.device_get(sources_jnp), dtype=np.float64))):
            raise ValueError("sources must be finite")
    N = sources_jnp.shape[0]

    if _contains_bool_leaf(conductivity):
        raise ValueError("conductivity must be numeric, not boolean")
    cond_arr = jnp.asarray(conductivity, dtype=solve_dtype)
    if cond_arr.ndim not in (0, 1):
        raise ValueError(
            f"conductivity must be a scalar or 1D array of shape (N-1,)={N - 1}, got shape {cond_arr.shape}"
        )
    layered = cond_arr.ndim > 0
    if layered and cond_arr.shape != (N - 1,):
        raise ValueError(
            f"conductivity array must have shape (N-1,)={N - 1}, got {cond_arr.shape}"
        )

    if not _holds_tracer(cond_arr):
        _check_positive_finite_eager(cond_arr, "conductivity")

    b = -sources_jnp
    sigma_face = cond_arr if layered else jnp.full((max(N - 1, 0),), cond_arr, dtype=solve_dtype)

    # Unified O(N) telescopic-flux solve for the 1D Neumann Laplacian with mean-zero gauge:
    # A = -(1/dx^2) D^T diag(sigma_face) D. Projecting b onto 1^perp makes the singular
    # system consistent and uniquely solvable by forward flux cumsum + mean-zero centering.
    if N == 1:
        invalid_cond_1 = jnp.asarray(False) if layered else ((~jnp.isfinite(cond_arr)) | (cond_arr <= 0.0))
        invalid_1 = (~jnp.isfinite(sources_jnp)) | (~jnp.isfinite(safe_dx)) | (safe_dx <= 0.0) | invalid_cond_1
        phi = jnp.where(invalid_1, jnp.nan, jnp.zeros((1,), dtype=solve_dtype))
        b_perp = jnp.zeros((1,), dtype=solve_dtype)
        a_phi = jnp.zeros((1,), dtype=solve_dtype)
        residual = jnp.where(invalid_1, jnp.nan, -b)
        projected_residual = jnp.zeros((1,), dtype=solve_dtype)
        a_frob = jnp.asarray(0.0, dtype=solve_dtype)
    else:
        b_perp = b - jnp.mean(b)
        flux = jnp.cumsum(b_perp[:-1])
        safe_sigma = jnp.where(jnp.isfinite(sigma_face) & (sigma_face > 0.0), sigma_face, jnp.nan)
        dphi = ((safe_dx * safe_dx) / safe_sigma) * flux
        phi_raw = jnp.concatenate([jnp.zeros((1,), dtype=solve_dtype), jnp.cumsum(dphi)])
        phi = phi_raw - jnp.mean(phi_raw)
        j_check = safe_sigma * (phi[1:] - phi[:-1]) / (safe_dx * safe_dx)
        if N == 2:
            a_phi = jnp.stack([j_check[0], -j_check[0]])
            diag_a = jnp.stack([-safe_sigma[0], -safe_sigma[0]])
        else:
            a_phi = jnp.concatenate([j_check[:1], j_check[1:] - j_check[:-1], -j_check[-1:]])
            diag_a = jnp.concatenate(
                [-safe_sigma[:1], -(safe_sigma[:-1] + safe_sigma[1:]), -safe_sigma[-1:]]
            )
        residual = a_phi - b
        projected_residual = a_phi - b_perp
        a_frob = jnp.sqrt(jnp.sum(diag_a ** 2) + 2.0 * jnp.sum(safe_sigma ** 2)) / (safe_dx * safe_dx)

    is_traced = _is_traced(residual)
    residual_norm = None if is_traced else float(jnp.linalg.norm(residual))
    projected_residual_norm = None if is_traced else float(jnp.linalg.norm(projected_residual))
    b_norm = None if is_traced else float(jnp.linalg.norm(b))
    if is_traced:
        relative_residual_norm = None
        compatibility_residual = None
        numerical_backward_error = None
        source_compatibility_error = None
        numerical_converged = None
        source_compatible = None
        convergence_status = "traced"
        failure_reason = None
    else:
        phi_np = np.asarray(jax.device_get(phi), dtype=np.float64)
        phi_finite = bool(np.all(np.isfinite(phi_np)))
        phi_norm = float(np.linalg.norm(phi_np)) if phi_finite else float("nan")
        b_perp_norm = float(jnp.linalg.norm(b_perp))
        a_frob_f = float(a_frob)

        if not np.isfinite(b_norm):
            relative_residual_norm = None
            source_compatibility_error = None
        elif b_norm == 0.0:
            relative_residual_norm = 0.0 if residual_norm == 0.0 else None
            source_compatibility_error = 0.0
        else:
            rel_res = residual_norm / b_norm
            compat_err = float(jnp.linalg.norm(b - b_perp)) / b_norm
            relative_residual_norm = rel_res if np.isfinite(rel_res) else None
            source_compatibility_error = compat_err if np.isfinite(compat_err) else None
        compatibility_residual = float(jnp.abs(jnp.sum(sources_jnp)) * dx_arr)

        denom_num = a_frob_f * phi_norm + b_perp_norm if phi_finite else float("nan")
        if not phi_finite or not np.isfinite(projected_residual_norm) or not np.isfinite(denom_num):
            numerical_backward_error = None
            numerical_converged = False
        elif denom_num == 0.0:
            numerical_backward_error = 0.0 if projected_residual_norm == 0.0 else None
            numerical_converged = projected_residual_norm == 0.0
        else:
            numerical_backward_error = projected_residual_norm / denom_num
            tol_num = BACKWARD_ERROR_TOL_F64 if precision == "float64" else BACKWARD_ERROR_TOL_F32
            numerical_converged = numerical_backward_error <= tol_num

        tol_compat = COMPATIBILITY_REL_TOL_F64 if precision == "float64" else COMPATIBILITY_REL_TOL_F32
        source_compatible = (
            source_compatibility_error is not None
            and bool(np.isfinite(source_compatibility_error))
            and source_compatibility_error <= tol_compat
        )
        if numerical_converged and source_compatible:
            convergence_status = "converged"
            failure_reason = None
        else:
            convergence_status = "failed"
            failure_reason = "incompatible_source" if not source_compatible else "numerical_residual"

    manifest = {
        "claim_level": "computational_scaffold",
        "operator_type": "pde_solve",
        "representation": "relative",
        "validation_status": "numerical",
        "calibration_transform": "explicit_boundary_transform",
        "field_solver_status": "experimental_pde_solver",
        "field_claim_level": "proxy_readout",
        "boundary_condition": boundary,
        "gauge_choice": gauge,
        "residual_norm": residual_norm,
        "projected_residual_norm": projected_residual_norm,
        "relative_residual_norm": relative_residual_norm,
        "compatibility_residual": compatibility_residual,
        "numerical_backward_error": numerical_backward_error,
        "source_compatibility_error": source_compatibility_error,
        "numerical_converged": numerical_converged,
        "source_compatible": source_compatible,
        "convergence_status": convergence_status,
        "failure_reason": failure_reason,
        "physical_amplitude_calibrated": False,
        "layered_conductivity": bool(layered),
        "precision": precision,
    }
    if not is_traced:
        _sign_manifest(manifest, dx=dx_arr, sources=sources_jnp, conductivity=cond_arr, phi=phi, residual=residual)

    return phi, residual, manifest


def experimental_poisson_1d_from_neuron_table(
    neuron_table: Sequence[Mapping[str, Any]],
    sources: "jax.Array | np.ndarray",
    conductivity: "float | jax.Array",
    n_bins: int,
    z_min: "float | None" = None,
    z_max: "float | None" = None,
    boundary: str = "mean_zero_neumann",
    gauge: str = "mean_zero",
    precision: str = "float32",
) -> Tuple[jax.Array, jax.Array, Dict[str, Any]]:
    """Bridge real per-neuron depth positions and source values into
    :func:`experimental_poisson_1d`'s 1D depth grid -- the first real
    integration of the (previously standalone) experimental solver with the
    Model/Signals object model. Does NOT
    touch the existing ``project_laminar_sources``/``simulate()`` dispatch
    (that machinery is unchanged) -- this is a separate, explicitly opt-in
    accessor a caller invokes after ``construct()``/``simulate()``, not a new
    default source-projection mode.

    Parameters
    ----------
    neuron_table : sequence of dict
        From ``Model.neuron_table()``. Each row must have a numeric ``"z"``
        (depth) field -- raises ``ValueError`` if any row's ``z`` is
        ``None`` (e.g. a model built without laminar position metadata).
    sources : array, shape (n_neurons,)
        Per-neuron source values -- e.g. a single time-slice of
        ``Signals.sources``, or a caller-computed time-average. Neurons
        falling in the same depth bin are SUMMED (not averaged): jaxfne's
        source values are current-like quantities, so summing multiple
        neurons' contributions at the same depth is the physically sensible
        aggregation. Per :func:`experimental_poisson_1d`'s own established
        convention (confirmed empirically in
        tests/test_experimental_poisson_1d_convergence.py: a node value
        ``Q`` produces a discrete flux jump of ``Q*dx``, not ``Q``), the
        summed value at each bin is used AS-IS as a relative source-density
        proxy -- no division by cross-sectional area ``A_k`` or bin width
        ``dz_k`` is applied (to obtain volumetric current source density
        ``s_k = I_k / (A_k dz_k)``, callers must pre-scale their inputs).
    conductivity : float or jax.Array
        Conductivity scalar or per-face array of shape ``(n_bins-1,)`` --
        caller-supplied; jaxfne has no calibrated conductivity data, so this
        is never inferred from the network itself.
    n_bins : int
        Number of depth-grid nodes for the 1D solve. The float32 dense
        solve is observed to fail its 1e-3 residual check at N=321; that
        is not a universal ceiling (see :func:`experimental_poisson_1d`).
    z_min, z_max : float, optional
        Depth range for the grid; default to the min/max ``z`` actually
        present in ``neuron_table``. ``bin_edges`` are the ``n_bins`` nodal
        coordinates spanning ``[z_min, z_max]``; depths outside this range are
        clamped to the boundary nodes ``0`` and ``n_bins - 1``.
    boundary, gauge, precision : str
        Forwarded to :func:`experimental_poisson_1d`.

    Returns
    -------
    phi, residual : jax.Array
        As :func:`experimental_poisson_1d`.
    manifest : dict
        As :func:`experimental_poisson_1d`, plus ``"bin_edges"`` (the depth
        grid, shape ``(n_bins,)``) and ``"neurons_per_bin"`` (shape
        ``(n_bins,)``, for transparency about how many neurons contributed
        to each bin -- an empty bin gets source value 0, not an error).
    """
    if precision not in ("float32", "float64"):
        raise ValueError(
            f"precision must be 'float32' or 'float64', got {precision!r}"
        )
    if precision == "float64" and not jax.config.jax_enable_x64:
        raise ValueError(
            "experimental_poisson_1d_from_neuron_table(precision='float64') requires x64 "
            "to already be enabled -- call jax.config.update('jax_enable_x64', True) "
            "before creating any array in this process."
        )
    if len(neuron_table) < 1:
        raise ValueError("neuron_table must be non-empty")
    if isinstance(n_bins, bool) or not isinstance(n_bins, (int, np.integer)) or int(n_bins) < 2:
        raise ValueError(f"n_bins must be an integer >= 2, got {n_bins!r}")
    n_bins = int(n_bins)

    raw_z = [row.get("z") for row in neuron_table]
    if any(z is None for z in raw_z):
        raise ValueError(
            "experimental_poisson_1d_from_neuron_table requires every neuron_table row "
            "to have a numeric 'z' -- got at least one None (model built without laminar "
            "position metadata?)."
        )
    if any(_contains_bool_leaf(z) for z in raw_z):
        raise ValueError("neuron_table 'z' values must be numeric, not boolean")
    z_values = np.array(raw_z, dtype=object).astype(np.float64)
    if not np.all(np.isfinite(z_values)):
        raise ValueError("neuron_table 'z' values must be finite")
    sources_np = np.asarray(sources, dtype=np.float64)
    if sources_np.ndim != 1 or sources_np.shape[0] != z_values.shape[0]:
        raise ValueError(
            f"sources must be 1D with length matching neuron_table length "
            f"{z_values.shape[0]}, got shape {sources_np.shape}"
        )

    if z_min is not None and _contains_bool_leaf(z_min):
        raise ValueError("z_min must be numeric, not boolean")
    if z_max is not None and _contains_bool_leaf(z_max):
        raise ValueError("z_max must be numeric, not boolean")
    z_lo = float(z_values.min()) if z_min is None else float(z_min)
    z_hi = float(z_values.max()) if z_max is None else float(z_max)
    if not (np.isfinite(z_lo) and np.isfinite(z_hi)) or z_hi <= z_lo:
        raise ValueError(f"z_max ({z_hi}) must be finite and greater than finite z_min ({z_lo})")

    bin_edges = np.linspace(z_lo, z_hi, n_bins)
    dx = float(bin_edges[1] - bin_edges[0])
    bin_index = np.clip(
        np.searchsorted(bin_edges, z_values, side="right") - 1, 0, n_bins - 1
    )

    binned_sources = np.zeros(n_bins, dtype=np.float64)
    neurons_per_bin = np.zeros(n_bins, dtype=np.int64)
    np.add.at(binned_sources, bin_index, sources_np)
    np.add.at(neurons_per_bin, bin_index, 1)

    solve_dtype = jnp.float64 if precision == "float64" else jnp.float32
    phi, residual, manifest = experimental_poisson_1d(
        jnp.asarray(binned_sources, dtype=solve_dtype), conductivity, dx,
        boundary=boundary, gauge=gauge, precision=precision,
    )
    manifest = dict(manifest)
    manifest["bin_edges"] = bin_edges.tolist()
    manifest["neurons_per_bin"] = neurons_per_bin.tolist()
    return phi, residual, manifest
