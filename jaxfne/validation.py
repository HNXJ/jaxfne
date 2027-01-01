"""Field admissibility validation for v0.2.0 theoretical gates.

Docs: ``docs/reference/api/core/validation.md`` (https://jaxfne.readthedocs.io/en/latest/reference/api/core/validation/):
update that page when this module's public API changes.

This module provides validation functions for conductivity tensors, field finiteness,
source conservation, gauge/boundary metadata, and JSON-safe field admissibility reports.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Optional

import jax
import jax.numpy as jnp
import numpy as np


def _to_numpy(arr: Any) -> np.ndarray:
    """Convert JAX array or similar to numpy for numerical operations."""
    if hasattr(arr, "toarray"):  # scipy sparse
        return arr.toarray()
    if hasattr(arr, "tolist"):
        return np.asarray(arr.tolist())
    return np.asarray(arr)


def _is_bool_like(val: Any) -> bool:
    """Return True for Python, NumPy, or 0-D boolean array scalars."""
    if isinstance(val, (bool, np.bool_)):
        return True
    dtype = getattr(val, "dtype", None)
    ndim = getattr(val, "ndim", None)
    if ndim == 0 and dtype is not None:
        try:
            return np.dtype(dtype) == np.dtype(bool)
        except TypeError:
            return False
    return False


def _parse_real_scalar(val: Any) -> float:
    """Convert a non-boolean real scalar to Python float."""
    if _is_bool_like(val):
        raise TypeError(f"Expected real scalar, got boolean {val!r}")
    if isinstance(val, (complex, np.complexfloating)):
        raise TypeError(f"Expected real scalar, got complex {val!r}")
    dtype = getattr(val, "dtype", None)
    if dtype is not None and getattr(val, "ndim", None) == 0:
        try:
            np_dtype = np.dtype(dtype)
        except TypeError:
            np_dtype = None
        if np_dtype is not None and np_dtype.kind in {"b", "c"}:
            raise TypeError(f"Expected real scalar, got dtype {np_dtype}")
    return float(val)


def _parse_tolerance(tolerance: Any) -> float:
    """Validate and return a finite non-negative real tolerance."""
    tol = _parse_real_scalar(tolerance)
    if not math.isfinite(tol) or tol < 0.0:
        raise ValueError(f"tolerance must be finite and >= 0, got {tolerance!r}")
    return tol


def _all_finite_no_downcast(arr: Any) -> bool:
    """Check finiteness without downcasting NumPy float64 arrays through JAX."""
    if isinstance(arr, np.ndarray):
        return bool(np.all(np.isfinite(arr)))
    return bool(jnp.isfinite(arr).all())


def is_valid_signal(signals: Any) -> bool:
    """Check if signal arrays contain only finite values (no NaN/Inf).

    Validates that a Signals object or signal dict has required arrays with
    finite values. Checks V_m (membrane potential) and spikes (spike raster)
    as the core required signals.

    Parameters
    ----------
    signals : Signals or dict
        Either a jaxfne.Signals object or a dict-like object with 'V_m' and
        'spikes' keys (both jax.Array or compatible).

    Returns
    -------
    bool
        True if all required signal arrays are present and finite;
        False if any required array is missing, contains NaN/Inf, or input
        type is invalid.

    Examples
    --------
    >>> import jaxfne as jtfne
    >>> cfg = jtfne.suite2_four_celltype_config(seed=0, duration_ms=10.0)
    >>> model = jtfne.construct(cfg)
    >>> signals = jtfne.simulate(model, duration_ms=10.0, dt_ms=0.1, seed=0)
    >>> assert jtfne.is_valid_signal(signals)
    """
    try:
        if hasattr(signals, "V_m") and hasattr(signals, "spikes"):
            v_m = signals.V_m
            spikes = signals.spikes
        elif hasattr(signals, "vm") and hasattr(signals, "spk"):
            v_m = signals.vm
            spikes = signals.spk
        elif isinstance(signals, dict):
            if "V_m" in signals:
                v_m = signals["V_m"]
            elif "vm" in signals:
                v_m = signals["vm"]
            else:
                return False

            if "spikes" in signals:
                spikes = signals["spikes"]
            elif "spk" in signals:
                spikes = signals["spk"]
            else:
                return False
        else:
            return False

        # Check that arrays are finite without downcasting NumPy float64 arrays.
        # Evaluate both before combining so ConcretizationTypeError is never masked.
        v_m_finite = _all_finite_no_downcast(v_m)
        spikes_finite = _all_finite_no_downcast(spikes)

        return bool(v_m_finite and spikes_finite)
    except jax.errors.ConcretizationTypeError:
        raise
    except (AttributeError, KeyError, TypeError, ValueError):
        return False


def validate_scalar_conductivity(
    sigma: Any, *, tolerance: float = 1e-10
) -> dict[str, Any]:
    """Validate scalar conductivity σ.

    Returns:
        dict with keys: is_valid, is_positive, is_finite, value, status, evidence
    """
    tol = _parse_tolerance(tolerance)
    try:
        sigma_float = _parse_real_scalar(sigma)
    except (TypeError, ValueError):
        return {
            "is_valid": False,
            "is_positive": False,
            "is_finite": False,
            "value": None,
            "status": "not_numeric",
            "evidence": f"Cannot convert to float: {type(sigma)}",
        }

    is_finite = math.isfinite(sigma_float)
    is_positive = sigma_float > tol if is_finite else False
    is_valid = is_finite and is_positive

    return {
        "is_valid": is_valid,
        "is_positive": is_positive,
        "is_finite": is_finite,
        "value": sigma_float if is_finite else None,
        "status": "passed" if is_valid else ("non_positive" if is_finite else "non_finite"),
        "evidence": None if is_valid else f"sigma={sigma_float}",
    }


def validate_diagonal_conductivity(
    sigma: Any, *, tolerance: float = 1e-10
) -> dict[str, Any]:
    """Validate diagonal conductivity tensor σ = diag([σ_x, σ_y, σ_z]).

    Returns:
        dict with keys: is_valid, is_spd, is_finite, diag_values, min_eigenvalue, status, evidence
    """
    tol = _parse_tolerance(tolerance)
    try:
        arr = _to_numpy(sigma)
    except (TypeError, ValueError):
        return {
            "is_valid": False,
            "is_spd": False,
            "is_finite": False,
            "diag_values": None,
            "min_eigenvalue": None,
            "status": "not_convertible_to_array",
            "evidence": f"Cannot convert to array: {type(sigma)}",
        }

    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        return {
            "is_valid": False,
            "is_spd": False,
            "is_finite": False,
            "diag_values": None,
            "min_eigenvalue": None,
            "status": "not_square_matrix",
            "evidence": f"Shape {arr.shape}; expected (N, N)",
        }

    if arr.size == 0:
        return {
            "is_valid": False,
            "is_spd": False,
            "is_finite": False,
            "diag_values": None,
            "min_eigenvalue": None,
            "status": "empty_matrix",
            "evidence": "Empty matrix",
        }

    if arr.dtype.kind == "b":
        return {
            "is_valid": False,
            "is_spd": False,
            "is_finite": False,
            "diag_values": None,
            "min_eigenvalue": None,
            "status": "boolean_dtype",
            "evidence": f"Boolean dtype is not a valid conductivity tensor: {arr.dtype}",
        }

    if arr.dtype.kind == "c":
        return {
            "is_valid": False,
            "is_spd": False,
            "is_finite": False,
            "diag_values": None,
            "min_eigenvalue": None,
            "status": "complex_dtype",
            "evidence": f"Complex dtype is not a valid conductivity tensor: {arr.dtype}",
        }

    if arr.dtype.kind not in {"f", "i", "u"}:
        return {
            "is_valid": False,
            "is_spd": False,
            "is_finite": False,
            "diag_values": None,
            "min_eigenvalue": None,
            "status": "not_numeric",
            "evidence": f"Non-numeric dtype: {arr.dtype}",
        }

    if not np.all(np.isfinite(arr)):
        return {
            "is_valid": False,
            "is_spd": False,
            "is_finite": False,
            "diag_values": None,
            "min_eigenvalue": None,
            "status": "non_finite_elements",
            "evidence": "Found NaN or Inf in tensor",
        }

    # Check if diagonal by verifying off-diagonal elements are near zero
    off_diag = arr - np.diag(np.diag(arr))
    max_off_diag = float(np.max(np.abs(off_diag)))
    is_diagonal = bool(max_off_diag <= tol)

    if not is_diagonal:
        return {
            "is_valid": False,
            "is_spd": False,
            "is_finite": True,
            "diag_values": None,
            "min_eigenvalue": None,
            "status": "not_diagonal",
            "evidence": f"Max off-diagonal element: {max_off_diag}",
        }

    diag_vals = np.diag(arr)
    is_finite = True
    is_positive = bool(np.all(diag_vals > tol))
    min_eig = float(np.min(diag_vals))
    is_spd = is_finite and is_positive
    is_valid = is_spd

    return {
        "is_valid": is_valid,
        "is_spd": is_spd,
        "is_finite": is_finite,
        "diag_values": [float(v) for v in diag_vals],
        "min_eigenvalue": min_eig,
        "status": "passed" if is_valid else "non_positive",
        "evidence": None if is_valid else f"min_eigenvalue={min_eig}",
    }


def validate_full_spd_conductivity(
    sigma: Any, *, tolerance: float = 1e-10
) -> dict[str, Any]:
    """Validate full symmetric positive-definite (SPD) conductivity tensor σ.

    Returns:
        dict with keys: is_valid, is_spd, is_symmetric, is_finite, min_eigenvalue,
                       condition_number, status, evidence
    """
    tol = _parse_tolerance(tolerance)
    try:
        arr = _to_numpy(sigma)
    except (TypeError, ValueError):
        return {
            "is_valid": False,
            "is_spd": False,
            "is_symmetric": False,
            "is_finite": False,
            "min_eigenvalue": None,
            "condition_number": None,
            "status": "not_convertible_to_array",
            "evidence": f"Cannot convert to array: {type(sigma)}",
        }

    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        return {
            "is_valid": False,
            "is_spd": False,
            "is_symmetric": False,
            "is_finite": False,
            "min_eigenvalue": None,
            "condition_number": None,
            "status": "not_square_matrix",
            "evidence": f"Shape {arr.shape}; expected (N, N)",
        }

    if arr.size == 0:
        return {
            "is_valid": False,
            "is_spd": False,
            "is_symmetric": False,
            "is_finite": False,
            "min_eigenvalue": None,
            "condition_number": None,
            "status": "empty_matrix",
            "evidence": "Empty matrix",
        }

    if arr.dtype.kind == "b":
        return {
            "is_valid": False,
            "is_spd": False,
            "is_symmetric": False,
            "is_finite": False,
            "min_eigenvalue": None,
            "condition_number": None,
            "status": "boolean_dtype",
            "evidence": f"Boolean dtype is not a valid conductivity tensor: {arr.dtype}",
        }

    if arr.dtype.kind == "c":
        return {
            "is_valid": False,
            "is_spd": False,
            "is_symmetric": False,
            "is_finite": False,
            "min_eigenvalue": None,
            "condition_number": None,
            "status": "complex_dtype",
            "evidence": f"Complex dtype is not a valid conductivity tensor: {arr.dtype}",
        }

    if arr.dtype.kind not in {"f", "i", "u"}:
        return {
            "is_valid": False,
            "is_spd": False,
            "is_symmetric": False,
            "is_finite": False,
            "min_eigenvalue": None,
            "condition_number": None,
            "status": "not_numeric",
            "evidence": f"Non-numeric dtype: {arr.dtype}",
        }

    is_finite = bool(np.all(np.isfinite(arr)))
    if not is_finite:
        return {
            "is_valid": False,
            "is_spd": False,
            "is_symmetric": False,
            "is_finite": False,
            "min_eigenvalue": None,
            "condition_number": None,
            "status": "non_finite_elements",
            "evidence": "Found NaN or Inf in tensor",
        }

    # Check symmetry
    diff = float(np.max(np.abs(arr - arr.T)))
    is_symmetric = bool(diff <= tol)

    if not is_symmetric:
        return {
            "is_valid": False,
            "is_spd": False,
            "is_symmetric": False,
            "is_finite": True,
            "min_eigenvalue": None,
            "condition_number": None,
            "status": "not_symmetric",
            "evidence": f"Max asymmetry: {diff}",
        }

    # Check positive-definiteness via eigenvalues
    try:
        evals = np.linalg.eigvalsh(arr)
        min_eig = float(np.min(evals))
        max_eig = float(np.max(evals))
        cond = (max_eig / min_eig) if min_eig > 0.0 else np.inf
        is_spd = bool(min_eig > tol)
        is_valid = is_spd
    except Exception as e:
        return {
            "is_valid": False,
            "is_spd": False,
            "is_symmetric": True,
            "is_finite": True,
            "min_eigenvalue": None,
            "condition_number": None,
            "status": "eigenvalue_computation_failed",
            "evidence": str(e),
        }

    return {
        "is_valid": is_valid,
        "is_spd": is_spd,
        "is_symmetric": is_symmetric,
        "is_finite": is_finite,
        "min_eigenvalue": min_eig if np.isfinite(min_eig) else None,
        "condition_number": float(cond) if np.isfinite(cond) else None,
        "status": "passed" if is_valid else "not_positive_definite",
        "evidence": None if is_valid else f"min_eigenvalue={min_eig}",
    }


def validate_field_arrays_finite(
    phi_e: Optional[Any] = None,
    J_e: Optional[Any] = None,
    CSD: Optional[Any] = None,
) -> dict[str, Any]:
    """Check that field arrays are finite (no NaN, no Inf).

    Returns:
        dict with keys: all_finite, all_provided, phi_e_finite, J_e_finite,
        CSD_finite, evidence. `all_finite` is vacuously True when no arrays are
        passed at all -- check `all_provided` to distinguish "everything
        supplied was finite" from "nothing was supplied to check".
    """
    results = {
        "phi_e_finite": None,
        "J_e_finite": None,
        "CSD_finite": None,
    }
    evidence = []

    if phi_e is not None:
        try:
            arr = _to_numpy(phi_e)
            finite = bool(np.all(np.isfinite(arr)))
            results["phi_e_finite"] = finite
            if not finite:
                evidence.append("phi_e contains NaN or Inf")
        except Exception as e:
            results["phi_e_finite"] = False
            evidence.append(f"phi_e validation error: {e}")

    if J_e is not None:
        try:
            arr = _to_numpy(J_e)
            finite = bool(np.all(np.isfinite(arr)))
            results["J_e_finite"] = finite
            if not finite:
                evidence.append("J_e contains NaN or Inf")
        except Exception as e:
            results["J_e_finite"] = False
            evidence.append(f"J_e validation error: {e}")

    if CSD is not None:
        try:
            arr = _to_numpy(CSD)
            finite = bool(np.all(np.isfinite(arr)))
            results["CSD_finite"] = finite
            if not finite:
                evidence.append("CSD contains NaN or Inf")
        except Exception as e:
            results["CSD_finite"] = False
            evidence.append(f"CSD validation error: {e}")

    all_provided = all(v is not None for v in results.values())
    all_finite = all(v is True for v in results.values() if v is not None)

    return {
        "all_finite": all_finite,
        "all_provided": all_provided,
        "phi_e_finite": results["phi_e_finite"],
        "J_e_finite": results["J_e_finite"],
        "CSD_finite": results["CSD_finite"],
        "evidence": evidence if evidence else None,
    }


def build_field_admissibility_report(
    field_output: Optional[Any] = None,
    cfg_metadata: Optional[dict[str, Any]] = None,
    signals_field: Optional[Any] = None,
) -> dict[str, Any]:
    """Build a field admissibility report for v0.2.0 compliance.

    Returns a JSON-safe dict with all required v0.2.0 field admissibility fields.
    """
    metadata = dict(cfg_metadata or {})
    field_diag = {}

    if field_output is not None and hasattr(field_output, "diagnostics"):
        field_diag = dict(field_output.diagnostics)
    elif signals_field is not None and hasattr(signals_field, "diagnostics"):
        field_diag = dict(signals_field.diagnostics)

    report: dict[str, Any] = {
        "operator_type": metadata.get(
            "operator_type", field_diag.get("operator_type", "linear_projection")
        ),
        "representation": metadata.get(
            "representation", field_diag.get("representation", "relative")
        ),
        "validation_status": metadata.get(
            "validation_status", field_diag.get("validation_status", "computational")
        ),
        "calibration_transform": metadata.get(
            "calibration_transform",
            field_diag.get("calibration_transform", "explicit_boundary_transform"),
        ),
        "normalization_mode": metadata.get(
            "normalization_mode", field_diag.get("normalization_mode", "density_preserving")
        ),
        "field_solver_status": metadata.get(
            "field_solver_status", field_diag.get("field_solver_status", "linear_solver")
        ),
        "field_claim_level": metadata.get(
            "field_claim_level", field_diag.get("field_claim_level", "proxy_readout")
        ),
        "boundary_condition": metadata.get("boundary_condition", "mean_zero_neumann"),
        "gauge": metadata.get("gauge", "mean_zero"),
        "CSD_sign_convention": metadata.get(
            "CSD_sign_convention",
            field_diag.get(
                "CSD_sign_convention",
                field_diag.get(
                    "csd_sign_convention",
                    "proxy_positive_equals_extracellular_source_like",
                ),
            ),
        ),
        "conductivity_status": "proxy_not_solved",  # For laminar proxy paths
        "conductivity_is_spd": None,  # Not applicable for proxy mode
        "conductivity_min_eigenvalue": None,  # Not applicable for proxy mode
        "passivity_check_passed": None,  # Not enforced for proxy mode
        "source_conservation_status": "not_applicable_proxy_mode",
        "integrated_source": None,
        "integrated_boundary_flux": None,
        "source_flux_residual": None,
        "source_flux_residual_tolerance": None,
        "mean_phi_e": None,
        "gauge_residual": None,
        "finite_phi_e": field_diag.get("finite_phi_e_proxy", field_diag.get("finite_phi_e", True)),
        "finite_J_e": None,  # Not computed in proxy mode
        "finite_CSD": field_diag.get("finite_csd_proxy", field_diag.get("finite_CSD", True)),
        "solver_residual_l2_relative": None,  # Not applicable for proxy mode
        "physical_amplitude_calibrated": False,  # Always False for uncalibrated proxy
    }

    return report


# ─── v0.2.5 Calibration Specification and Reporting ──────────────────────────────


class CalibrationSpec:
    """Calibration specification contract for v0.2.5.

    Allows users to declare calibration state without upgrading physical amplitude claims.
    All proxy readouts remain computational proxies unless a workflow supplies full
    calibration, geometry, and validation evidence.
    """

    ALLOWED_MODES = {
        "uncalibrated_native",
        "toy_scale",
        "relative_normalized",
        "empirical_gain_candidate",
        "physical_units_candidate",
        "calibrated_empirical",
    }

    def __init__(
        self,
        *,
        name: str,
        target: str,
        mode: str = "uncalibrated_native",
        scale: float | None = None,
        units: str | None = None,
        reference: str | None = None,
        description: str | None = None,
    ):
        """Initialize a calibration specification.

        Parameters
        ----------
        name : str
            Name of the calibration spec.
        target : str
            Target: 'source', 'field', 'probe', 'readout', or 'objective'.
        mode : str, optional
            Calibration mode. Default 'uncalibrated_native'.
        scale : float, optional
            Scale factor if applicable.
        units : str, optional
            Physical or proxy units.
        reference : str, optional
            Reference dataset, method, or publication.
        description : str, optional
            Human-readable description.

        Raises
        ------
        ValueError
            If mode is not in ALLOWED_MODES or target is empty.
        """
        if mode not in self.ALLOWED_MODES:
            raise ValueError(
                f"Invalid mode '{mode}'. Allowed: {self.ALLOWED_MODES}"
            )
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name must be a non-empty string")
        if not isinstance(target, str) or not target.strip():
            raise ValueError("target must be a non-empty string")

        scale_val: float | None = None
        if scale is not None:
            scale_val = _parse_real_scalar(scale)
            if not math.isfinite(scale_val) or scale_val <= 0.0:
                raise ValueError(f"scale must be finite and > 0, got {scale!r}")

        self.name = name
        self.target = target
        self.mode = str(mode)
        self.scale = scale_val
        self.units = str(units) if units is not None else None
        self.reference = str(reference) if reference is not None else None
        self.description = str(description) if description is not None else None

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-safe representation of the calibration spec."""
        return {
            "name": self.name,
            "target": self.target,
            "mode": self.mode,
            "scale": self.scale,
            "units": self.units,
            "reference": self.reference,
            "description": self.description,
        }


def make_calibration_report(
    spec: CalibrationSpec | dict,
    *,
    readout_kind: str | None = None,
) -> dict[str, Any]:
    """Create a calibration status report from a CalibrationSpec.

    Parameters
    ----------
    spec : CalibrationSpec or dict
        Calibration specification.
    readout_kind : str, optional
        Type of readout (e.g., 'lfp_proxy', 'spk', 'vm').

    Returns
    -------
    dict
        JSON-safe calibration report with status, claim levels, and warnings.
    """
    # Convert dict to CalibrationSpec if needed
    if isinstance(spec, dict):
        spec = CalibrationSpec(**spec)

    mode = spec.mode
    target = spec.target
    has_scale = spec.scale is not None
    has_units = spec.units is not None
    has_reference = spec.reference is not None

    # v0.2.5: Always keep physical_amplitude_calibrated false
    # Empirical calibration is declared metadata only, not validated.
    physical_amplitude_calibrated = False
    calibration_claim_level = "computational_proxy_with_declared_metadata"

    # Generate warnings for incomplete high-claim modes
    warnings: list[str] = []
    if mode == "calibrated_empirical":
        if not (has_reference and has_units and has_scale and target):
            warnings.append(
                "calibrated_empirical mode requires reference, units, scale, and target; treating as metadata_declared_not_validated"
            )
        if not has_units:
            warnings.append("calibrated_empirical missing units")
        if not has_reference:
            warnings.append("calibrated_empirical missing reference")
        if not has_scale:
            warnings.append("calibrated_empirical missing scale")

    if mode in {"physical_units_candidate", "empirical_gain_candidate"}:
        warnings.append(f"mode {mode} is candidate status, not validated")

    return {
        "calibration_name": spec.name,
        "target": target,
        "mode": mode,
        "status": "metadata_declared",
        "operator_type": "calibration_transform",
        "input_representation": "relative",
        "output_representation": "relative",
        "declared_target_representation": (
            "calibrated" if mode == "calibrated_empirical" else "relative"
        ),
        "validation_status": "computational",
        "units": spec.units,
        "scale": spec.scale,
        "reference": spec.reference,
        "description": spec.description,
        "readout_kind": readout_kind,
        "physical_amplitude_calibrated": physical_amplitude_calibrated,
        "calibration_claim_level": calibration_claim_level,
        "empirical_reference_declared": has_reference,
        "empirical_units_declared": has_units,
        "empirical_scale_declared": has_scale,
        "assumptions": [
            "proxy readouts are simulated computational mathematical proxies",
            "empirical calibration parameters are metadata declarations",
            "physical amplitude claims are excluded under proxy mode",
        ],
        "warnings": warnings,
    }


# ─── v0.2.6 Field/Proxy Diagnostic Scaffolding ────────────────────────────────


def make_source_balance_diagnostic(
    sources: Any | None = None,
    *,
    operator_path: str = "proxy",
    residual: float | None = None,
) -> dict[str, Any]:
    """Field/proxy source-balance diagnostic report.

    In proxy mode, source balance is not applicable (no PDE solve).
    In physical_candidate mode, users can supply an observed residual.

    Parameters
    ----------
    sources : array-like, optional
        Source array for future physical path integration.
    operator_path : str
        Path designation: 'proxy' (default) or 'physical_candidate'.
    residual : float, optional
        Observed source balance residual (for candidate mode).

    Returns
    -------
    dict
        JSON-safe source-balance diagnostic report.
    """
    if operator_path == "proxy":
        status = "not_applicable_proxy_mode"
        residual_value = None
    elif operator_path == "physical_candidate":
        if residual is None:
            status = "candidate_only"
            residual_value = None
        else:
            residual_value = _parse_real_scalar(residual)
            if not math.isfinite(residual_value):
                raise ValueError(f"residual must be finite, got {residual!r}")
            status = "checked"
    else:
        raise ValueError(f"Invalid operator_path: {operator_path}")

    return {
        "diagnostic_kind": "source_balance",
        "operator_path": operator_path,
        "status": status,
        "residual": residual_value,
        "physical_amplitude_calibrated": False,
        "assumptions": [
            "proxy mode: source balance is not applicable",
            "physical_candidate mode: residual is declared metadata only, not validated",
        ],
    }


def make_gauge_diagnostic(
    field_array: Any | None = None,
    *,
    operator_path: str = "proxy",
    gauge_mode: str = "mean_zero",
) -> dict[str, Any]:
    """Field/proxy gauge diagnostic report.

    In proxy mode, gauge is declared metadata only.
    In physical_candidate mode, users can supply a field array to check.

    Parameters
    ----------
    field_array : array-like, optional
        Field array (phi_e or similar) for gauge checking.
    operator_path : str
        Path designation: 'proxy' (default) or 'physical_candidate'.
    gauge_mode : str
        Declared gauge mode: 'mean_zero' (default) or other.

    Returns
    -------
    dict
        JSON-safe gauge diagnostic report.
    """
    if operator_path == "proxy":
        status = "declared_metadata_only"
        residual_value = None
    elif operator_path == "physical_candidate":
        status = "not_tested"
        if field_array is not None:
            arr = _to_numpy(field_array)
            if arr.size == 0:
                raise ValueError("field_array must be non-empty")
            if arr.dtype.kind == "b":
                raise TypeError(f"field_array must be numeric, got boolean dtype {arr.dtype}")
            if arr.dtype.kind == "c":
                raise TypeError(f"field_array must be real numeric, got complex dtype {arr.dtype}")
            if arr.dtype.kind not in {"f", "i", "u"}:
                raise TypeError(f"field_array must be numeric, got dtype {arr.dtype}")
            if not np.all(np.isfinite(arr)):
                raise ValueError("field_array contains non-finite values")
            residual_value = float(np.mean(arr))
            if not math.isfinite(residual_value):
                raise ValueError("field_array mean is non-finite")
            status = "checked"
        else:
            residual_value = None
    else:
        raise ValueError(f"Invalid operator_path: {operator_path}")

    return {
        "diagnostic_kind": "gauge",
        "operator_path": operator_path,
        "gauge_mode": gauge_mode,
        "status": status,
        "residual": residual_value,
        "physical_amplitude_calibrated": False,
        "assumptions": [
            "proxy mode: gauge is declared metadata only",
            "physical_candidate mode: residual is diagnostic scaffold, not validation",
        ],
    }


def make_boundary_diagnostic(
    operator_path: str = "proxy",
) -> dict[str, Any]:
    """Field/proxy boundary-condition diagnostic report.

    Parameters
    ----------
    operator_path : str
        Path designation: 'proxy' (default) or 'physical_candidate'.

    Returns
    -------
    dict
        JSON-safe boundary diagnostic report.
    """
    if operator_path not in {"proxy", "physical_candidate"}:
        raise ValueError(f"Invalid operator_path: {operator_path}")

    status = "declared_metadata_only" if operator_path == "proxy" else "candidate_only"

    return {
        "diagnostic_kind": "boundary",
        "operator_path": operator_path,
        "status": status,
        "boundary_condition_status": status,
        "physical_amplitude_calibrated": False,
        "assumptions": [
            "proxy mode: boundary condition is declared metadata only",
            "physical_candidate mode: boundary condition is candidate, not validated",
        ],
    }


def make_manufactured_residual_diagnostic(
    *,
    operator_path: str = "proxy",
    residual_l2_relative: float | None = None,
) -> dict[str, Any]:
    """Field/proxy manufactured-residual diagnostic report.

    Manufactured residual is a diagnostic scaffold for future PDE solver validation.
    In v0.2.6, it remains scaffolding only.

    Parameters
    ----------
    operator_path : str
        Path designation: 'proxy' (default) or 'physical_candidate'.
    residual_l2_relative : float, optional
        L2 relative residual (for physical_candidate mode).

    Returns
    -------
    dict
        JSON-safe manufactured-residual diagnostic report.
    """
    if operator_path == "proxy":
        status = "not_applicable_proxy_mode"
        residual_value = None
    elif operator_path == "physical_candidate":
        if residual_l2_relative is None:
            status = "candidate_only"
            residual_value = None
        else:
            residual_value = _parse_real_scalar(residual_l2_relative)
            if not math.isfinite(residual_value) or residual_value < 0.0:
                raise ValueError(
                    f"residual_l2_relative must be finite and >= 0, got {residual_l2_relative!r}"
                )
            status = "checked"
    else:
        raise ValueError(f"Invalid operator_path: {operator_path}")

    return {
        "diagnostic_kind": "manufactured_residual",
        "operator_path": operator_path,
        "status": status,
        "residual_l2_relative": residual_value,
        "physical_amplitude_calibrated": False,
        "assumptions": [
            "proxy mode: manufactured residual is not applicable",
            "physical_candidate mode: residual is diagnostic scaffold, not validation",
            "v0.2.6: no full PDE solver exists yet",
        ],
    }


def make_field_operator_status(
    *,
    operator_path: str,
) -> dict[str, Any]:
    """Field operator path and status crosswalk for proxy vs physical.

    Parameters
    ----------
    operator_path : str
        Path designation: 'proxy' or 'physical_candidate'.

    Returns
    -------
    dict
        JSON-safe operator status report.

    Raises
    ------
    ValueError
        If operator_path is invalid.
    """
    if operator_path not in {"proxy", "physical_candidate"}:
        raise ValueError(
            f"Invalid operator_path: {operator_path}. "
            "Allowed: 'proxy', 'physical_candidate'"
        )

    if operator_path == "proxy":
        field_solver_status = "linear_solver"
        field_solver_selected = False
    else:  # physical_candidate
        field_solver_status = "physical_field_solver_candidate"
        field_solver_selected = False  # Still candidate in v0.2.6

    return {
        "diagnostic_kind": "field_operator_status",
        "operator_path": operator_path,
        "field_solver_selected": field_solver_selected,
        "field_solver_status": field_solver_status,
        "physical_field_solver_status": "not_selected",
        "physical_amplitude_calibrated": False,
        "assumptions": [
            "proxy path: laminar proxy projection, no PDE solve",
            "physical_candidate path: designated for future PDE integration, not yet implemented",
            "v0.2.6: no full PDE solver exists; all physical claims remain false",
        ],
    }


# ─── v0.2.15 Poisson Admissibility Specification ────────────────────────────────


def validate_poisson_spd_conductivity(
    conductivity: Any,
    tolerance: float = 1e-8,
) -> tuple[bool, str]:
    """Validate that conductivity tensor is Symmetric Positive Definite (SPD).

    For future Poisson solver: conductivity must be SPD to ensure well-posedness
    and unique solution existence.

    Parameters
    ----------
    conductivity : Any
        Conductivity tensor or matrix (any shape).
    tolerance : float, optional
        Tolerance for negative eigenvalues (default 1e-8).

    Returns
    -------
    tuple[bool or None, str]
        (is_spd, diagnostic_message); is_spd is None when no conductivity is given (not evaluated).
    """
    tol = _parse_tolerance(tolerance)
    if conductivity is None:
        return None, "conductivity SPD: not evaluated (data not available)"
    try:
        cond_np = _to_numpy(conductivity)
        if cond_np.size == 0:
            return False, "conductivity is empty"
        if cond_np.dtype.kind == "b":
            return False, "conductivity has boolean dtype"
        if cond_np.dtype.kind == "c":
            return False, "conductivity has complex dtype"
        if cond_np.dtype.kind not in {"f", "i", "u"}:
            return False, f"conductivity has non-real numeric dtype {cond_np.dtype}"
        if not np.all(np.isfinite(cond_np)):
            return False, "conductivity has nonfinite entries"
        if cond_np.ndim == 0:
            return False, "conductivity is scalar; requires matrix/tensor"
        if cond_np.ndim < 2 or cond_np.shape[-2] != cond_np.shape[-1]:
            return False, f"conductivity must be square matrix/tensor; got shape {cond_np.shape}"

        # Check symmetry on the last two axes (supports 3D+ batched tensors)
        cond_t = np.swapaxes(cond_np, -1, -2)
        sym_err = np.linalg.norm(cond_np - cond_t, axis=(-2, -1)) / (
            np.linalg.norm(cond_np, axis=(-2, -1)) + 1e-16
        )
        max_sym_err = float(np.max(sym_err))
        if max_sym_err > tol:
            return False, f"conductivity not symmetric; relative error {max_sym_err:.2e}"

        # Check positive definiteness (compute eigenvalues)
        evals = np.linalg.eigvalsh(cond_np)
        min_eval = float(np.min(evals))
        if not math.isfinite(min_eval):
            return False, "conductivity eigenvalues are nonfinite"
        if min_eval <= 0.0:
            return False, f"conductivity not positive definite; min eigenvalue {min_eval:.2e}"

        return True, f"SPD verified; min eigenvalue {min_eval:.2e}"
    except Exception as e:
        return False, f"SPD check failed: {str(e)}"


def validate_poisson_source_conservation(
    integrated_source: Optional[float],
    integrated_boundary_flux: Optional[float],
    tolerance: float = 1e-6,
) -> tuple[bool, str, Optional[float]]:
    """Validate source conservation: source integral + boundary flux integral ≈ 0.

    For future Poisson solver: integrated source must equal negative integrated
    boundary flux (within tolerance) for charge/current conservation.

    Mathematical form: ∫ I_src = -∫ σ ∇φ_e · n̂ (by divergence theorem)
    Or equivalently: ∫ I_src + ∫ σ ∇φ_e · n̂ = 0

    Parameters
    ----------
    integrated_source : float or None
        Integral of source/sink over domain.
    integrated_boundary_flux : float or None
        Integral of normal flux over boundary (≈ ∫ σ ∇φ_e · n̂).
    tolerance : float, optional
        Absolute tolerance for residual (default 1e-6).

    Returns
    -------
    tuple[bool or None, str, float or None]
        (is_conserved, diagnostic_message, residual); is_conserved is None when either integral is missing
        (not evaluated).
    """
    tol = _parse_tolerance(tolerance)
    if integrated_source is None or integrated_boundary_flux is None:
        return None, "source conservation: not evaluated (data not available)", None

    try:
        src_val = _parse_real_scalar(integrated_source)
        flux_val = _parse_real_scalar(integrated_boundary_flux)
        if not (math.isfinite(src_val) and math.isfinite(flux_val)):
            return False, f"source conservation: nonfinite integral (source {src_val}, flux {flux_val})", None
        # Conservation: source + flux = 0 (flux already includes the negative)
        residual = abs(src_val + flux_val)

        if residual > tol:
            return (
                False,
                f"source not conserved; residual {residual:.2e} > tol {tol:.2e}",
                residual,
            )

        return True, f"source conserved; residual {residual:.2e}", residual
    except Exception as e:
        return False, f"conservation check failed: {str(e)}", None


def validate_poisson_gauge_condition(
    mean_potential: Optional[float],
    gauge: str = "mean_zero",
    tolerance: float = 1e-6,
) -> tuple[bool, str]:
    """Validate gauge condition (e.g., mean-zero potential).

    For future Poisson solver with mean-zero gauge: mean(phi_e) should be ≈ 0.

    Parameters
    ----------
    mean_potential : float or None
        Mean of potential field over domain.
    gauge : str, optional
        Gauge type ('mean_zero', 'other'). Default 'mean_zero'.
    tolerance : float, optional
        Tolerance for mean potential (default 1e-6).

    Returns
    -------
    tuple[bool or None, str]
        (gauge_satisfied, diagnostic_message); gauge_satisfied is None when no mean is given (not evaluated).
    """
    tol = _parse_tolerance(tolerance)
    if mean_potential is None:
        return None, f"gauge ({gauge}): not evaluated (data not available)"

    try:
        mean_val = _parse_real_scalar(mean_potential)
        if not math.isfinite(mean_val):
            return False, f"gauge {gauge}: nonfinite mean(phi_e) {mean_val}"

        if gauge == "mean_zero":
            if abs(mean_val) > tol:
                return False, f"gauge {gauge} violated; |mean(phi_e)| {abs(mean_val):.2e} > tol"
            return True, f"gauge {gauge} satisfied; |mean(phi_e)| {abs(mean_val):.2e}"
        else:
            raise NotImplementedError(
                f"Unsupported Poisson gauge validation: {gauge!r}. "
                "Only gauge='mean_zero' is implemented."
            )
    except NotImplementedError:
        raise
    except Exception as e:
        return False, f"gauge check failed: {str(e)}"


def validate_poisson_field_arrays(
    phi_e: Optional[Any] = None,
    J_e: Optional[Any] = None,
    CSD: Optional[Any] = None,
) -> dict[str, Optional[bool]]:
    """Validate finiteness of Poisson field solution arrays.

    All outputs must be finite (no NaN, no Inf) for valid solver output.

    Parameters
    ----------
    phi_e : Any, optional
        Extracellular potential field.
    J_e : Any, optional
        Extracellular current density.
    CSD : Any, optional
        Current source density.

    Returns
    -------
    dict[str, bool or None]
        Finiteness status for each array; None for an array not given or empty (not evaluated).
    """
    results = {}

    if phi_e is not None:
        phi_np = _to_numpy(phi_e)
        # an empty array carries no evidence (np.all of nothing is True)
        results["finite_phi_e"] = bool(np.all(np.isfinite(phi_np))) if phi_np.size else None
    else:
        results["finite_phi_e"] = None  # not evaluated

    if J_e is not None:
        J_np = _to_numpy(J_e)
        # an empty array carries no evidence (np.all of nothing is True)
        results["finite_J_e"] = bool(np.all(np.isfinite(J_np))) if J_np.size else None
    else:
        results["finite_J_e"] = None  # not evaluated

    if CSD is not None:
        csd_np = _to_numpy(CSD)
        # an empty array carries no evidence (np.all of nothing is True)
        results["finite_CSD"] = bool(np.all(np.isfinite(csd_np))) if csd_np.size else None
    else:
        results["finite_CSD"] = None  # not evaluated

    return results


def _gate_verdict(passed: Optional[bool]) -> dict[str, Any]:
    """Gate fields: passed True/False/None, with None meaning the evidence was missing (P-071)."""
    verdict = "NOT_EVALUATED" if passed is None else ("PASS" if passed else "FAIL")
    return {"passed": passed, "evaluated": passed is not None, "verdict": verdict}


# P-077 (Hamm 2026-11-29): the boundary conditions a solver implements; experimental_poisson_1d refuses all others.
SUPPORTED_POISSON_BOUNDARY_CONDITIONS = ("mean_zero_neumann",)


def _checked_solver_declarations(boundary_condition: Any, gauge: Any, converged: Any, solver_manifest: Any) -> str:
    """The declared boundary condition, refused unless supported; boundary condition, gauge and convergence refused
    unless equal to what the solver's manifest records."""
    if boundary_condition not in SUPPORTED_POISSON_BOUNDARY_CONDITIONS:
        raise ValueError(
            f"boundary_condition must be one of {SUPPORTED_POISSON_BOUNDARY_CONDITIONS} (the conditions a solver "
            f"implements), got {boundary_condition!r}"
        )
    if not isinstance(solver_manifest, Mapping) or solver_manifest.get("field_solver_status") != "experimental_pde_solver":
        raise ValueError(
            "solver_manifest must be the manifest returned by experimental_poisson_1d "
            "(field_solver_status 'experimental_pde_solver')"
        )
    if solver_manifest.get("boundary_condition") != boundary_condition:
        raise ValueError(
            f"declared boundary_condition {boundary_condition!r} disagrees with the solver manifest's "
            f"{solver_manifest.get('boundary_condition')!r}"
        )
    if solver_manifest.get("gauge_choice") != gauge:
        raise ValueError(
            f"declared gauge {gauge!r} disagrees with the solver manifest's {solver_manifest.get('gauge_choice')!r}"
        )
    status = solver_manifest.get("convergence_status")
    if status not in ("converged", "failed"):
        raise ValueError(f"solver_manifest convergence_status must be 'converged' or 'failed', got {status!r}")
    if not isinstance(converged, bool) or converged != (status == "converged"):
        raise ValueError(
            f"declared converged {converged!r} disagrees with the solver manifest's convergence_status {status!r}"
        )
    return boundary_condition


def build_poisson_admissibility_report(
    *,
    conductivity: Optional[Any] = None,
    integrated_source: Optional[float] = None,
    integrated_boundary_flux: Optional[float] = None,
    mean_potential: Optional[float] = None,
    phi_e: Optional[Any] = None,
    J_e: Optional[Any] = None,
    CSD: Optional[Any] = None,
    solver_residual_l2: Optional[float] = None,
    n_iterations: Optional[int] = None,
    converged: bool,
    gauge: str = "mean_zero",
    boundary_condition: str,
    solver_manifest: Mapping[str, Any],
    csd_sign_convention: str = "positive_equals_extracellular_source",
) -> dict[str, Any]:
    """Build a Poisson solver admissibility report for v0.2.15+.

    This report contract specifies what a Poisson solver must output to be
    admissible. Used for validating solver implementations before integration.

    **v0.2.15 invariant:** physical_amplitude_calibrated is ALWAYS false
    because v0.2.15 is specification-only (no solver implemented yet).
    All gates may pass on synthetic data, but no physical amplitude claims
    are allowed until a solver exists and calibration/units are validated.

    Parameters
    ----------
    conductivity : Any, optional
        Conductivity tensor/matrix.
    integrated_source : float, optional
        Integral of source over domain.
    integrated_boundary_flux : float, optional
        Integral of boundary flux.
    mean_potential : float, optional
        Mean of potential field.
    phi_e : Any, optional
        Extracellular potential field.
    J_e : Any, optional
        Extracellular current density.
    CSD : Any, optional
        Current source density.
    solver_residual_l2 : float, optional
        Relative L2 residual of solution.
    n_iterations : int, optional
        Number of solver iterations.
    converged : bool
        Whether the solver converged; required. Must equal ``solver_manifest["convergence_status"] ==
        "converged"``, else ``ValueError``.
    gauge : str, optional
        Gauge condition applied (default 'mean_zero'). Must equal ``solver_manifest["gauge_choice"]``, else
        ``ValueError``.
    boundary_condition : str
        Boundary condition the solver implemented; required, no default. Must be in
        ``SUPPORTED_POISSON_BOUNDARY_CONDITIONS`` and equal ``solver_manifest["boundary_condition"]``, else
        ``ValueError``.
    solver_manifest : Mapping
        Manifest returned by ``experimental_poisson_1d`` for the solve this report describes; required. The
        ``solver_provenance`` gate passes only when the manifest carries that solver's receipt from this process,
        unedited, and ``phi_e`` is the potential it binds (``poisson_manifest_provenance``); otherwise provenance
        is ``UNKNOWN``, the gate is not evaluated and the report cannot read ``admissible``.
    csd_sign_convention : str, optional
        CSD sign convention (default 'positive_equals_extracellular_source').

    Returns
    -------
    dict
        JSON-safe Poisson admissibility report. Each gate carries ``passed`` (True, False, or None when its
        evidence is missing), ``evaluated`` and ``verdict`` (PASS, FAIL, NOT_EVALUATED).
        ``admissibility_status`` is ``admissible`` iff every gate passed, ``not_admissible`` if any gate
        failed, else ``incomplete``.
    """
    from .fields.solvers import poisson_manifest_provenance

    boundary_condition = _checked_solver_declarations(boundary_condition, gauge, converged, solver_manifest)
    if solver_residual_l2 is not None:
        solver_residual_l2 = _parse_real_scalar(solver_residual_l2)
        if not math.isfinite(solver_residual_l2) or solver_residual_l2 < 0.0:
            raise ValueError(
                f"solver_residual_l2 must be finite and >= 0, got {solver_residual_l2!r}"
            )
    if n_iterations is not None:
        if _is_bool_like(n_iterations) or not isinstance(n_iterations, (int, np.integer)):
            raise TypeError(
                f"n_iterations must be a non-negative integer, got {n_iterations!r}"
            )
        n_iterations = int(n_iterations)
        if n_iterations < 0:
            raise ValueError(f"n_iterations must be >= 0, got {n_iterations!r}")
    provenance = poisson_manifest_provenance(solver_manifest, phi_e)
    cond_spd, cond_msg = validate_poisson_spd_conductivity(conductivity)

    cons_ok, cons_msg, cons_residual = validate_poisson_source_conservation(
        integrated_source, integrated_boundary_flux
    )
    if solver_manifest.get("source_compatible") is False:
        cons_ok = False
        cons_residual = solver_manifest.get("compatibility_residual")
        eta_c = solver_manifest.get("source_compatibility_error")
        eta_str = f"{eta_c:.2e}" if isinstance(eta_c, (int, float)) else str(eta_c)
        cons_msg = f"solver manifest reports incompatible source (eta_compat={eta_str})"

    # Check gauge
    gauge_ok, gauge_msg = validate_poisson_gauge_condition(
        mean_potential, gauge=gauge
    )

    # Check field arrays finiteness
    field_finite = validate_poisson_field_arrays(phi_e=phi_e, J_e=J_e, CSD=CSD)

    # P-071: a missing array leaves the gate not evaluated unless a given array is nonfinite.
    finite_vals = list(field_finite.values())
    finite_ok = False if False in finite_vals else (None if None in finite_vals else True)
    gates = {
        "conductivity_spd": {**_gate_verdict(cond_spd), "message": cond_msg},
        "source_conservation": {**_gate_verdict(cons_ok), "message": cons_msg, "residual": cons_residual},
        "gauge_condition": {**_gate_verdict(gauge_ok), "message": gauge_msg, "gauge": gauge},
        "field_finiteness": {
            **_gate_verdict(finite_ok),
            "phi_e_finite": field_finite["finite_phi_e"],
            "J_e_finite": field_finite["finite_J_e"],
            "CSD_finite": field_finite["finite_CSD"],
        },
        # Gate 5 of docs/guides/internal/poisson_admissibility.md; `converged` already equals the manifest's status.
        "solver_convergence": {
            **_gate_verdict(converged),
            "convergence_status": solver_manifest["convergence_status"],
            "numerical_converged": solver_manifest.get("numerical_converged"),
            "source_compatible": solver_manifest.get("source_compatible"),
            "numerical_backward_error": solver_manifest.get("numerical_backward_error"),
            "source_compatibility_error": solver_manifest.get("source_compatibility_error"),
            "failure_reason": solver_manifest.get("failure_reason"),
        },
        # P-077 (Hamm 2026-11-29): an unverified manifest is not evidence; the gate stays not evaluated (fail closed).
        "solver_provenance": {**_gate_verdict(True if provenance == "VERIFIED" else None), "provenance": provenance},
    }
    # P-071 (Hamm 2026-11-29): admissible iff every gate was evaluated and passed; a failed gate wins over a
    # missing one.
    passed = [g["passed"] for g in gates.values()]
    status = "not_admissible" if False in passed else ("incomplete" if None in passed else "admissible")

    return {
        "diagnostic_kind": "poisson_admissibility",
        "admissibility_status": status,
        "gates": gates,
        "solver_metadata": {
            "solver_residual_l2_relative": solver_residual_l2,
            "n_iterations": n_iterations,
            "converged": converged,
            "boundary_condition": boundary_condition,
            "gauge": gauge,
            "csd_sign_convention": csd_sign_convention,
            "solver_provenance": provenance,
        },
        "physical_amplitude_calibrated": False,  # v0.2.15: specification-only, no solver yet
        "v0215_note": (
            "Admissibility report for Poisson solver specification (v0.2.15). "
            "v0.2.15 is specification-only: no solver implemented, physical amplitude claims remain false. "
            "v0.2.16+: Poisson solver implementation will validate all gates and optionally allow "
            "physical amplitude claims only after: (1) solver exists, (2) all gates pass, (3) calibration/units validated."
        ),
    }


# ──────────────────────────────────────────────────────────────
# v0.2.26 computation-basis validation
# ──────────────────────────────────────────────────────────────


def validate_basis_spec(spec: Any) -> dict[str, Any]:
    """Validate a BasisSpec or basis dict against computation-basis contracts.

    Parameters
    ----------
    spec : BasisSpec or dict
        A BasisSpec dataclass (preferred) or dict with equivalent fields.

    Returns
    -------
    dict
        JSON-safe report with keys: valid, issues, warnings, field_by_field.
        Never raises; invalid inputs produce ``valid: False``.
    """
    # Import here to avoid circular import; core imports validation, not vice versa
    try:
        from .core import (
            BasisSpec,
            _FUTURE_FIELD_REGIMES,
        )
    except ImportError:
        return {"valid": False, "issues": ["import_error_core_unavailable"], "warnings": []}

    # Normalize dict to BasisSpec for uniform validation
    if isinstance(spec, dict):
        try:
            spec = BasisSpec(
                space_basis=spec.get("space_basis", "laminar_depth"),
                time_basis=spec.get("time_basis", "continuous_ms"),
                field_regime=spec.get("field_regime", "laminar_proxy"),
                source_mode=spec.get("source_mode", "proxy_no_field_solve"),
                probe_basis=spec.get("probe_basis", "multimodal_proxy"),
            )
        except Exception as e:
            return {"valid": False, "issues": [f"dict_normalization_error:{e}"], "warnings": []}

    if not isinstance(spec, BasisSpec):
        return {"valid": False, "issues": ["not_a_BasisSpec_instance"], "warnings": []}

    validation = spec.validate()
    warnings: list[str] = []

    # Extra warnings (non-fatal)
    if spec.field_regime in _FUTURE_FIELD_REGIMES:
        warnings.append(
            f"future_regime_{spec.field_regime}:implemented=False,claim_allowed=False"
        )
    if spec.field_regime == "solved_poisson":
        warnings.append(
            "solved_poisson:not_implemented_in_v0.2.x:treated_as_future_specification"
        )
    if spec.source_mode != "proxy_no_field_solve":
        warnings.append(
            f"source_mode_{spec.source_mode}:not_active_in_v0.2.x:proxy_no_field_solve_only"
        )

    validation["warnings"] = warnings
    # Guarantee physical_amplitude_calibrated is never escalated
    validation["physical_amplitude_calibrated"] = False
    return validation


def basis_claim_gate(
    spec: Any,
    *,
    source_calibration_status: str,
    field_solver_status: str,
) -> dict[str, Any]:
    """Evaluate claim eligibility given a BasisSpec and current runtime status.

    Parameters
    ----------
    spec : BasisSpec or dict
        Computation basis specification.
    source_calibration_status : str
        From manifest (e.g. ``"uncalibrated_izhikevich_native_current"``).
    field_solver_status : str
        From manifest (e.g. ``"linear_solver"``).

    Returns
    -------
    dict
        JSON-safe gate result. ``physical_amplitude_calibrated`` is always
        ``False`` as of v0.5.x.
    """
    validation = validate_basis_spec(spec)
    issues = list(validation.get("issues", []))
    warnings = list(validation.get("warnings", []))

    # Physical claim gate: requires solved field AND calibrated source
    proxy_solver = field_solver_status in (
        "linear_solver",
        "not_computed",
        None,
        "",
    )
    uncalibrated_source = source_calibration_status.startswith("uncalibrated") if isinstance(
        source_calibration_status, str
    ) else True

    if proxy_solver:
        warnings.append("claim_gate:field_not_solved:laminar_proxy")
    if uncalibrated_source:
        warnings.append(f"claim_gate:source_uncalibrated:{source_calibration_status}")

    return {
        "valid": validation.get("valid", False),
        "issues": issues,
        "warnings": warnings,
        "physical_amplitude_calibrated": False,
        "claim_rationale": (
            "proxy_scaffold_no_physical_claim_allowed"
            if (proxy_solver or uncalibrated_source)
            else "calibration_required_for_future_claim"
        ),
        "source_calibration_status": source_calibration_status,
        "field_solver_status": field_solver_status,
        "basis_implemented": validation.get("implemented", False),
        "basis_future_regime": validation.get("future_regime", False),
    }


# ─── v0.3.20 JAX Re-compilation Detection Guards ──────────────────────────────


class CompilationRegistry:
    """Automated JAX tracing and compilation tracking registry for v0.3.20.

    Monitors shape signatures (B, Z, C, T) during JAX compilation phases
    and alerts or blocks execution if duplicate compilation or shape
    mutations occur.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Reset the compilation counter, signature baselines, and modes."""
        import sys

        self.traced_signatures: dict[tuple[str, tuple[int, int, int, int]], int] = {}
        self.traced_cache_keys: dict[tuple[str, tuple], int] = {}
        self.baselines: dict[str, tuple[int, int, int, int]] = {}
        self.mode = "warning"  # "warning" | "exception" | "off"
        _sim_mod = sys.modules.get("jaxfne._model_simulate")
        if _sim_mod is not None and hasattr(_sim_mod, "_clear_shared_compiled_cache"):
            _sim_mod._clear_shared_compiled_cache()

    def set_mode(self, mode: str) -> None:
        """Set the guard alert behavior mode.

        Parameters
        ----------
        mode : str
            Choose 'warning', 'exception', or 'off'.
        """
        if mode not in {"warning", "exception", "off"}:
            raise ValueError(f"recompilation_guard mode must be 'warning', 'exception', or 'off'; got {mode!r}")
        self.mode = mode

    def track_trace(
        self,
        name: str,
        signature: tuple[int, int, int, int],
        cache_key: tuple | None = None,
        compile_cache: Any = None,
    ) -> None:
        """Track a tracer evaluation (compilation) for a function and check invariants.

        Parameters
        ----------
        name : str
            Name of the monitored execution path (e.g., 'simulate').
        signature : tuple
            Execution shape signature (B, Z, C, T).
        cache_key : tuple, optional
            The caller's compile-cache key. ``traced_signatures`` counts every trace per
            shape; the N_compile <= 1 check counts per cache key when one is given
            (``traced_cache_keys``), so two entries that share a shape but differ in dtype,
            backend or parameters are two expected compiles.
        compile_cache : object with a ``compile_counts`` dict, optional
            A Model's own compile cache. The per-key count that raises "compiled N times" is kept on
            it, so it is freed with the Model; a key first traced in this cache that another
            cache traced before gives a ``UserWarning`` (every Model compiles for itself), never an
            exception. Without it (the process-wide shared cache) the registry's count decides.
            ``traced_signatures`` and the shape baseline stay process-wide.
        """
        if self.mode == "off":
            return

        key = (name, signature)
        self.traced_signatures[key] = self.traced_signatures.get(key, 0) + 1
        compiled_elsewhere = False
        if cache_key is None:
            n_compiles = self.traced_signatures[key]
        else:
            ck = (name, cache_key)
            self.traced_cache_keys[ck] = n_process = self.traced_cache_keys.get(ck, 0) + 1
            if compile_cache is None:
                n_compiles = n_process
            else:
                counts = compile_cache.compile_counts
                counts[ck] = n_compiles = counts.get(ck, 0) + 1
                compiled_elsewhere = n_compiles == 1 and n_process > 1

        # 1. Establish/Validate Baseline Signature
        if name not in self.baselines:
            self.baselines[name] = signature
        else:
            baseline = self.baselines[name]
            if signature != baseline:
                msg = (
                    f"Re-compilation guard alert: Function '{name}' underwent shape mutation compile loop! "
                    f"Baseline signature: {baseline} (B, Z, C, T), New signature: {signature} (B, Z, C, T)."
                )
                if self.mode == "exception":
                    raise ValueError(msg)
                else:
                    import warnings
                    warnings.warn(msg, UserWarning)

        # 2. Assert Compilation Invariant (N_compile <= 1 per cache key, else per signature)
        if n_compiles > 1:
            msg = (
                f"Re-compilation guard alert: Function '{name}' with signature {signature} (B, Z, C, T) "
                f"compiled {n_compiles} times! Invariant N_compile <= 1 violated."
            )
            if self.mode == "exception":
                raise ValueError(msg)
            else:
                import warnings
                warnings.warn(msg, UserWarning)
        elif compiled_elsewhere:
            import warnings

            warnings.warn(
                f"Function '{name}' was compiled again for another Model with the same shapes and settings "
                f"({n_process} compiles in this process). One Model reused across runs compiles once; "
                "Models with different parameters each compile for themselves.",
                UserWarning,
            )


# Global singleton instance of compilation registry
compilation_registry = CompilationRegistry()


def make_recompilation_guard(
    fn: Any,
    name: str,
    recompilation_guard: str,
    B: int,
    Z: int,
    C: int,
    T: int,
    cache_key: tuple | None = None,
    compile_cache: Any = None,
) -> Any:
    """Wrap a Python function to track and guard compilation trace-time bounds.

    IMPORTANT constraint (verified 2026-07-05, not previously documented): the
    caller MUST pass the returned ``wrapped`` function straight into
    ``jax.jit(...)`` before ever calling it, and always call the JIT-wrapped
    result -- never ``wrapped`` itself directly. ``track_trace`` counts Python
    executions of ``wrapped``'s body, which is only equivalent to "genuine XLA
    trace/compile events" when ``wrapped`` is itself the target of jax.jit
    (JAX only re-executes a jitted function's Python body on an actual
    retrace, not on cache-hit calls). Calling ``wrapped`` directly (bypassing
    jax.jit) makes it count every Python call as a "compile", triggering
    false-positive re-compilation warnings/exceptions even when no XLA
    compilation occurred. Every current call site in jaxfne/_model.py follows
    the required jax.jit(make_recompilation_guard(...)) pattern; this
    docstring exists so a future call site doesn't skip that step.

    Parameters
    ----------
    fn : Callable
        Function to be compiled.
    name : str
        Diagnostics identifier (e.g. 'simulate').
    recompilation_guard : str
        Guard behavior mode ('warning', 'exception', or 'off').
    B : int
        Batch dimension or seed count.
    Z : int
        Layer contact count.
    C : int
        Neuron/compartment count.
    T : int
        Time simulation steps.
    cache_key : tuple, optional
        The caller's compile-cache key; compiles are counted per key (``track_trace``).
    compile_cache : object with a ``compile_counts`` dict, optional
        The Model's own compile cache; omit it for the shared, process-wide cache. See
        ``CompilationRegistry.track_trace``: a repeat within one cache alerts, a first compile of a key
        another Model's cache already compiled warns. The shape baseline is process-wide.
    """
    def wrapped(*args, **kwargs):
        # Runs once per genuine JAX retrace ONLY if this function is itself
        # passed to jax.jit before being called -- see the docstring above.
        """Documented public function `wrapped`."""
        prev_mode = compilation_registry.mode
        try:
            compilation_registry.set_mode(recompilation_guard)
            compilation_registry.track_trace(name, (B, Z, C, T), cache_key, compile_cache)
        finally:
            compilation_registry.mode = prev_mode
        return fn(*args, **kwargs)
    return wrapped


def _is_traced(val: Any) -> bool:
    """Return True when ``val`` is an active JAX tracer."""
    import jax

    return isinstance(val, jax.core.Tracer)


def _holds_tracer(*values: Any) -> bool:
    """Return True when a leaf of ``values`` is a tracer.

    An input that holds none is fixed. Inside ``jax.jit`` a ``jnp`` operation on it is traced all the
    same, so a check of it runs under ``jax.ensure_compile_time_eval`` or on the host.
    """
    import jax

    return any(_is_traced(leaf) for value in values for leaf in jax.tree_util.tree_leaves(value))


def _asarray_fixed(value: Any, dtype: Any = None) -> Any:
    """``jnp.asarray(value, dtype)`` that keeps a fixed ``value`` concrete inside ``jax.jit``.

    A value that holds no tracer is converted at compile time, so later host checks see it whatever its
    type; a tracer, or a list holding one, is converted as usual.
    """
    import jax
    import jax.numpy as jnp

    if _holds_tracer(value):
        return jnp.asarray(value, dtype)
    with jax.ensure_compile_time_eval():
        return jnp.asarray(value, dtype)
