"""Experimental PDE field solvers for jaxfne."""

import hashlib
import hmac
import json
import os

import jax
import jax.numpy as jnp
import numpy as np
from typing import Any, Mapping, Sequence, Tuple, Dict

# Absolute residual-norm threshold for the experimental Poisson manifest.
# Scale-blind by construction (relative proxy fields have no absolute scale);
# revisit with a relative tolerance if a calibrated solver ever lands.
RESIDUAL_NORM_TOL = 1e-3

# P-077 (Hamm 2026-11-29): each manifest experimental_poisson_1d returns carries an HMAC receipt under a key that
# lives only in this process. It binds the producer, configuration, input and output hashes and the reported
# status. A hand-written manifest, one edited after the solve, or one from another process does not verify.
_RECEIPT_KEY = os.urandom(32)
_RECEIPT_KIND = "hmac-sha256/process-local"
_RECEIPT_REQUIRED = ("producer", "producer_version", "dx", "n_nodes", "sources_sha256", "conductivity_sha256",
                     "phi_sha256", "residual_sha256", "field_solver_status", "boundary_condition", "gauge_choice",
                     "residual_norm", "convergence_status", "precision")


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
    if not hmac.compare_digest(str(receipt.get("digest")), _receipt_digest(manifest, keys)):
        return "UNKNOWN"
    if phi is None:
        return "UNKNOWN"
    try:
        phi_hash = _array_sha256(phi)
    except (TypeError, ValueError):
        return "UNKNOWN"
    return "VERIFIED" if phi_hash == manifest.get("phi_sha256") else "UNKNOWN"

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

    ``conductivity`` accepts either a scalar (uniform medium, the original
    behavior -- unchanged) or a per-face array of shape ``(N-1,)`` giving the
    conductivity between each pair of adjacent grid nodes (a piecewise-constant
    "layered" medium, e.g. distinct cortical-layer conductivities). The
    layered case discretizes the variable-coefficient flux divergence at cell
    faces (the standard finite-difference treatment for
    ``d/dx(sigma(x) dphi/dx)``, not a per-node conductivity, which would be
    ambiguous at a node sitting exactly on a layer boundary):
    ``[sigma_{i+1/2}(phi_{i+1}-phi_i) - sigma_{i-1/2}(phi_i-phi_{i-1})] / dx**2``.
    Passing a scalar gives the same matrix as the uniform-conductivity
    formulation, up to rounding (the two branches build it in a different
    order); the solutions agree within atol 1e-4 (verified in
    tests/test_experimental_poisson_1d_layered.py). The float32 refinement
    step (P-073) applies to both forms and changes float32 outputs for every
    caller.

    KNOWN LIMITATION (float32 dense ``lstsq``, both conductivity paths): an
    observed conditioning failure, not a universal grid-size law. The
    2026-07-18 sweep (before the P-073 refinement) recorded in
    ``tests/test_experimental_poisson_1d_convergence.py`` has residual_norm
    about 1e-3 at N=161 and a failed solve at N=321; the live test still
    requires N=321 to report ``convergence_status="failed"`` with
    residual_norm > 1e-3, on the layered path, and removing the 1/dx**2
    scale did not move that failure. N=21, 41, and 81 converge in the flux
    check in that file. ``precision="float64"`` with x64 enabled converges
    at N=300 there, so the failure is this float32 dense solve, not every
    solve of this size.

    float32 refinement (P-073): the float32 solve takes one iterative-refinement
    step on the same min-norm ``lstsq``. On the layered fixture, for N<=201 it
    lowers the residual on both CPU and GPU, and it does not increase the
    forward error against the exact discrete solution (it lowers it at N=81 on
    both). On the layered fixture, above N~240 it changes nothing: the rank
    truncation remains and the solve still reports ``"failed"``. On the uniform
    branch it does change results: GPU forward error at N=41 rises from 3.9e-6
    to 4.2e-6, and the N=241 status flips to converged. Status is a residual
    gate: it does not by itself establish forward accuracy.

    Parameters
    ----------
    sources : jax.Array
        1D array of current/charge sources.
    conductivity : float or jax.Array
        Conductivity scalar (uniform medium) or per-face array of shape
        (N-1,) (layered medium).
    dx : float
        Grid spacing.
    boundary : str, default "mean_zero_neumann"
        Boundary condition choice.
    gauge : str, default "mean_zero"
        Gauge choice.
    precision : str, default "float32"
        Numerical dtype for the assembly + solve. The default ``"float32"``
        applies one iterative-refinement step (P-073), so its outputs differ
        from the pre-P-073 solve at float32 rounding and refinement scale.
        Pass ``"float64"`` to opt
        into the real double-precision solve path that resolves the
        float32 convergence ceiling documented above (float64 converges
        cleanly at every N up to 500 with the identical dense-Laplacian +
        ``jnp.linalg.lstsq`` method -- confirmed empirically, not merely
        expected). Requesting ``"float64"`` REQUIRES the caller to have
        already run ``jax.config.update("jax_enable_x64", True)`` before
        any array in this process was created (this repo's standing
        x64-before-arrays convention, see the
        ``neuro-biophysics-units-sanity`` skill) -- if x64 is not enabled,
        this raises ``ValueError`` rather than silently downgrading to
        float32 or silently returning truncated double-precision-looking
        output that is actually still float32 under the hood. This
        function never mutates the global JAX config itself -- enabling
        x64 is the caller's responsibility, not this function's.

    Returns
    -------
    phi : jax.Array
        Solved potential array.
    residual : jax.Array
        Residual array of system (A @ phi - b).
    manifest : dict
        Solver metadata manifest.
    """
    if precision not in ("float32", "float64"):
        raise ValueError(
            f"precision must be 'float32' or 'float64', got {precision!r}"
        )
    # P-070: boundary and gauge are not consumed by the assembly or the lstsq gauge; refuse, do not record only.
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

    sources_jnp = jnp.asarray(sources, dtype=solve_dtype)
    N = sources_jnp.shape[0]

    cond_arr = jnp.asarray(conductivity, dtype=solve_dtype)
    layered = cond_arr.ndim > 0
    if layered and cond_arr.shape[0] != N - 1:
        raise ValueError(
            f"conductivity array must have shape (N-1,)={N - 1}, got {cond_arr.shape}"
        )

    b = -sources_jnp
    sigma_face = cond_arr if layered else jnp.full((max(N - 1, 0),), cond_arr, dtype=solve_dtype)
    use_tridiag = N >= 1 and (
        isinstance(sigma_face, jax.core.Tracer)
        or N == 1
        or bool(np.all(np.asarray(jax.device_get(sigma_face)) > 0.0))
    )

    if use_tridiag:
        # Exact O(N) telescopic flux solve for the 1D Neumann Laplacian with mean-zero gauge:
        # A = -(1/dx^2) D^T diag(sigma_face) D. Projecting b onto 1^perp makes the singular
        # system consistent and uniquely solvable by forward flux cumsum + mean-zero centering.
        if N == 1:
            phi = jnp.zeros((1,), dtype=solve_dtype)
            residual = -b
        else:
            b_perp = b - jnp.mean(b)
            flux = jnp.cumsum(b_perp[:-1])
            dphi = ((dx * dx) / sigma_face) * flux
            phi_raw = jnp.concatenate([jnp.zeros((1,), dtype=solve_dtype), jnp.cumsum(dphi)])
            phi = phi_raw - jnp.mean(phi_raw)
            j_check = sigma_face * (phi[1:] - phi[:-1]) / (dx * dx)
            if N == 2:
                a_phi = jnp.stack([j_check[0], -j_check[0]])
            else:
                a_phi = jnp.concatenate([j_check[:1], j_check[1:] - j_check[:-1], -j_check[-1:]])
            residual = a_phi - b
    else:
        if layered:
            main_diag = jnp.zeros(N, dtype=solve_dtype)
            main_diag = main_diag.at[1:-1].add(-(sigma_face[:-1] + sigma_face[1:])) if N > 2 else main_diag
            main_diag = main_diag.at[0].set(-sigma_face[0])
            main_diag = main_diag.at[N - 1].set(-sigma_face[-1])
            A = jnp.diag(main_diag) + jnp.diag(sigma_face, 1) + jnp.diag(sigma_face, -1)
            A = A / (dx ** 2)
        else:
            main_diag = -2.0 * jnp.ones(N, dtype=solve_dtype)
            if N > 1:
                main_diag = main_diag.at[0].set(-1.0)
                main_diag = main_diag.at[N - 1].set(-1.0)
            off_diag = jnp.ones(N - 1, dtype=solve_dtype)
            A = jnp.diag(main_diag) + jnp.diag(off_diag, 1) + jnp.diag(off_diag, -1)
            A = (A / (dx ** 2)) * cond_arr

        # Solve minimal norm (which satisfies mean-zero gauge)
        phi, _, _, _ = jnp.linalg.lstsq(A, b)
        if solve_dtype == jnp.float32:
            phi = phi + jnp.linalg.lstsq(
                A, b - jnp.matmul(A, phi, precision=jax.lax.Precision.HIGHEST)
            )[0]
        residual = jnp.matmul(A, phi, precision=jax.lax.Precision.HIGHEST) - b

    is_traced = isinstance(sources_jnp, jax.core.Tracer) or isinstance(sigma_face, jax.core.Tracer)
    residual_norm = None if is_traced else float(jnp.linalg.norm(residual))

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
        "convergence_status": (
            "traced"
            if residual_norm is None
            else ("converged" if residual_norm < RESIDUAL_NORM_TOL else "failed")
        ),
        "physical_amplitude_calibrated": False,
        "layered_conductivity": bool(layered),
        "precision": precision,
    }
    if not is_traced:
        _sign_manifest(manifest, dx=dx, sources=sources_jnp, conductivity=cond_arr, phi=phi, residual=residual)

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
        summed value at each bin is used AS-IS as that bin's density-like
        input -- no additional density normalization is applied. This is an
        explicit modeling choice, not a hidden one: if a caller wants a
        specific total injected current at a depth, they should pre-scale
        their input accordingly.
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
        present in ``neuron_table``.
    boundary, gauge : str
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
    z_values = np.array([row.get("z") for row in neuron_table], dtype=object)
    if any(z is None for z in z_values):
        raise ValueError(
            "experimental_poisson_1d_from_neuron_table requires every neuron_table row "
            "to have a numeric 'z' -- got at least one None (model built without laminar "
            "position metadata?)."
        )
    z_values = z_values.astype(np.float64)
    sources_np = np.asarray(sources, dtype=np.float64)
    if sources_np.shape[0] != z_values.shape[0]:
        raise ValueError(
            f"sources length {sources_np.shape[0]} must match neuron_table length "
            f"{z_values.shape[0]}"
        )

    z_lo = float(z_values.min()) if z_min is None else float(z_min)
    z_hi = float(z_values.max()) if z_max is None else float(z_max)
    if z_hi <= z_lo:
        raise ValueError(f"z_max ({z_hi}) must be greater than z_min ({z_lo})")

    bin_edges = np.linspace(z_lo, z_hi, n_bins)
    dx = float(bin_edges[1] - bin_edges[0])
    bin_index = np.clip(
        np.searchsorted(bin_edges, z_values, side="right") - 1, 0, n_bins - 1
    )

    binned_sources = np.zeros(n_bins, dtype=np.float64)
    neurons_per_bin = np.zeros(n_bins, dtype=np.int64)
    np.add.at(binned_sources, bin_index, sources_np)
    np.add.at(neurons_per_bin, bin_index, 1)

    phi, residual, manifest = experimental_poisson_1d(
        jnp.asarray(binned_sources, dtype=jnp.float32), conductivity, dx,
        boundary=boundary, gauge=gauge,
    )
    manifest = dict(manifest)
    manifest["bin_edges"] = bin_edges.tolist()
    manifest["neurons_per_bin"] = neurons_per_bin.tolist()
    return phi, residual, manifest
