"""I/O, hashing, strict JSON, and manifest helpers."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import subprocess
import tempfile
import warnings
from pathlib import Path
from typing import Any, Optional

import numpy as np


def _warn_nonfinite() -> None:
    """Declared NaN/Inf → None substitution point for strict JSON output."""
    warnings.warn(
        "json_safe: non-finite float (NaN/Inf) substituted with None; "
        "validate finiteness before serialization if this is unexpected",
        UserWarning,
        stacklevel=3,
    )
    return None


def json_safe(obj: Any) -> Any:
    """Convert an object into strictly JSON-serializable equivalents.

    Non-finite floats (NaN, +Inf, -Inf) are substituted with ``None`` so the
    serialized manifest stays strict-JSON valid. The substitution is declared,
    not silent: a :class:`UserWarning` is emitted each time it occurs, and
    callers that require loud failure should validate finiteness before
    serialization (see goal "explicit failure" in project doctrine).
    """
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: json_safe(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            sk = str(k)
            if sk in out:
                raise ValueError(f"json_safe: colliding dict key after str(): {sk!r}")
            out[sk] = json_safe(v)
        return out
    if isinstance(obj, (set, frozenset)):
        items = [json_safe(x) for x in obj]
        try:
            return sorted(items)
        except TypeError:
            return sorted(
                items,
                key=lambda x: (type(x).__name__, json.dumps(x, sort_keys=True, allow_nan=False)),
            )
    if isinstance(obj, (list, tuple)):
        return [json_safe(x) for x in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if hasattr(obj, "shape") and hasattr(obj, "tolist"):
        return json_safe(obj.tolist())
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        value = float(obj)
        return value if math.isfinite(value) else _warn_nonfinite()
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else _warn_nonfinite()
    if isinstance(obj, (str, int, bool)) or obj is None:
        return obj
    return str(obj)


def config_hash(cfg: Any) -> str:
    """Return a compact SHA256 hash for a configuration-like object."""

    payload = json.dumps(json_safe(cfg), sort_keys=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def sha256_text(text: str) -> str:
    """Return SHA256 for a text payload."""

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    """Return SHA256 for a file."""

    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _activity_regime_block(signals: Any) -> Optional[dict[str, Any]]:
    """Per-cell-type activity-regime classification for a run manifest.

    Groups spike columns by ``metadata['neuron_metadata'][i]['cell_type']``
    and classifies each group with
    :func:`jaxfne.analysis.metrics.activity_regimes` over the whole recorded
    trace, so ``kept_window_ms`` is [first, last] sample time. The step comes
    from the signals' own time grid. A silent run (all-zero spikes) is a
    regime and is labelled ``silent``. Returns ``None`` only when the spike
    array is missing, empty (size 0), not 2-D, or no per-neuron cell-type
    table exists; the caller then omits the key entirely (never null).
    """
    spikes = getattr(signals, "spikes", None)
    if spikes is None:
        return None
    arr = np.asarray(spikes)
    if arr.size == 0 or arr.ndim != 2:
        return None
    metadata = getattr(signals, "metadata", None) or {}
    table = metadata.get("neuron_metadata")
    if table is None or len(table) != int(arr.shape[-1]):
        return None
    groups: dict[str, list[int]] = {}
    for i, row in enumerate(table):
        get = getattr(row, "get", None)
        if get is None:
            return None
        label = get("cell_type", None)
        if label is None:
            return None
        groups.setdefault(str(label), []).append(i)
    if not groups:
        return None
    # Step from the signals' own time grid: float32 grids round dt (0.1 ->
    # 0.10000000149), so round back to 9 decimals. A downsampled pair then
    # reports its true step rather than the declared one.
    time_ms = np.asarray(getattr(signals, "time_ms", None))
    if (
        time_ms.ndim != 1
        or time_ms.shape[0] != arr.shape[0]
        or time_ms.shape[0] < 2
        or time_ms.dtype.kind not in ("i", "u", "f")
    ):
        return None
    diffs = np.diff(np.asarray(time_ms, dtype=np.float64))
    raw_dt = float(diffs[0])
    if not math.isfinite(raw_dt) or raw_dt <= 0.0:
        return None
    rtol = 1e-3 if time_ms.dtype == np.float32 else 1e-5
    if not np.all(np.isfinite(diffs)) or not np.allclose(diffs, raw_dt, rtol=rtol, atol=0.0):
        return None
    rounded_dt = round(raw_dt, 9)
    dt_ms = rounded_dt if rounded_dt > 0.0 else raw_dt
    from .analysis.metrics import ACTIVITY_REGIME_DEFAULTS, activity_regimes

    populations = {name: np.asarray(idx, dtype=int) for name, idx in groups.items()}
    return {
        "populations": activity_regimes(arr, dt_ms, populations),
        "kept_window_ms": [float(time_ms[0]), float(time_ms[-1])],
        "thresholds": dict(ACTIVITY_REGIME_DEFAULTS),
    }


def manifest(
    cfg: Any,
    signals: Optional[Any] = None,
    readout: Optional[dict[str, Any]] = None,
    runtime_config: Optional[Any] = None,
    paradigm: Optional[dict[str, Any]] = None,
    objective: Optional[dict[str, Any]] = None,
    evaluation: Optional[dict[str, Any]] = None,
    tuning: Optional[dict[str, Any]] = None,
    dataset: Optional[dict[str, Any]] = None,
    model: Optional[Any] = None,
) -> dict[str, Any]:
    """Build a strict JSON-safe run manifest.

    Optional v0.0.5 arguments (paradigm, objective, evaluation, tuning) extend the
    manifest without changing the base schema version.  All v0.0.4 truth gates are
    always emitted.  Objective/evaluation/tuning sections carry explicit claim labels
    so downstream readers cannot mistake them for empirical validation results.

    ``model`` (a :class:`Model`) supplies the constant ``x_sources`` rows from
    its derived :attr:`Model.x_sources` property: ``(area, layer,
    cell_type)`` triples with per-entry ``n_neurons`` counts, the single
    manifest vocabulary (shared with :meth:`Model.manifest`). Without a
    model no constant rows are emitted (a bare configuration cannot name
    the realized population); Poisson rows always merge from the run's
    signals metadata.
    """
    from .fields import validate_source_field_status
    from ._config import clamp_truth_gate_metadata

    cfg_metadata = clamp_truth_gate_metadata(getattr(cfg, "metadata", {}) or {})
    data: dict[str, Any] = {
        "package": "jaxfne",
        "manifest_schema_version": cfg_metadata.get("manifest_schema_version", "0.0.16"),
        "claim_level": cfg_metadata.get("claim_level", "computational_scaffold"),
        "source_calibration_status": cfg_metadata.get(
            "source_calibration_status", "uncalibrated_izhikevich_native_current"
        ),
        "source_projection_mode": cfg_metadata.get("source_projection_mode", "proxy_no_field_solve"),
        "source_decomposition": cfg_metadata.get("source_decomposition", "proxy_reduced_emitter"),
        "boundary_condition": cfg_metadata.get("boundary_condition", "mean_zero_neumann"),
        "gauge": cfg_metadata.get("gauge", "mean_zero"),
        "csd_sign_convention": cfg_metadata.get(
            "csd_sign_convention", "positive_equals_extracellular_source"
        ),
        "field_solver_status": cfg_metadata.get("field_solver_status", "linear_solver"),
        "field_claim_level": cfg_metadata.get("field_claim_level", "proxy_readout"),
        "physical_amplitude_calibrated": False,
        "operator_status": cfg_metadata.get("operator_status", {}),
        "plasticity": cfg_metadata.get("plasticity"),
        "homeostasis": cfg_metadata.get("homeostasis"),
        "hdp": cfg_metadata.get("hdp"),
        "config_hash": config_hash(cfg),
    }
    if runtime_config is not None:
        if isinstance(runtime_config, dict):
            report = runtime_config
        else:
            report = runtime_config.runtime_report()
        data["runtime"] = report
        data["runtime_report"] = report  # v0.0.3 compatibility
    if signals is not None:
        data["signals"] = {
            "n_time": int(signals.time_ms.shape[0]),
            "n_neurons": int(signals.V_m.shape[1]),
            "has_field": signals.field is not None,
            "metadata": signals.metadata,
            "dtype": str(signals.V_m.dtype),
        }
        if signals.field is not None:
            requested_modes = []
            if readout is not None:
                requested_modes = list(readout.get("requested_modes", []))
            data["field_diagnostics"] = signals.field.diagnostics
            data["source_field_status"] = validate_source_field_status(
                signals.field, cfg_metadata, requested_modes=requested_modes
            )
        # The classifier's input refusals (ValueError: grid, bin or shape)
        # are recorded in the manifest; any other error propagates.
        try:
            _regime_block = _activity_regime_block(signals)
        except ValueError as exc:
            _regime_block = {"refused": str(exc)}
        if _regime_block is not None:
            data["activity_regimes"] = _regime_block
    # v0.0.5 optional extension blocks; always include claim labels to prevent
    # downstream misreading of computational reports as empirical validation.
    _v005_present = any(x is not None for x in (paradigm, objective, evaluation, tuning))
    if _v005_present:
        data["v005_claim_labels"] = {
            "objective_status": "computational_diagnostic",
            "tuning_status": "blackbox_loop_or_metadata_scaffold_v0.0.8",
            "optimizer_claim_level": "metadata_only",
            "empirical_validation_status": "not_empirically_validated",
            "mechanism_claim_status": "not_claimed",
            "field_claim_level": "proxy_readout",
            "physical_amplitude_calibrated": False,
        }
    if paradigm is not None:
        data["paradigm"] = paradigm
    if objective is not None:
        data["objective"] = objective
    if evaluation is not None:
        data["evaluation"] = evaluation
    if tuning is not None:
        data["tuning"] = tuning
    if dataset is not None:
        data["dataset"] = dataset
        data["dataset_claim_labels"] = {
            "dataset_status": "schema_only_no_data_loaded",
            "empirical_validation_status": "not_empirically_validated",
            "mechanism_claim_status": "not_claimed",
            "physical_amplitude_calibrated": False,
        }
    # T-24 frozen input sources: constant rows come only from a realized
    # model's derived entries (single triple vocabulary); Poisson rows merge
    # from the run's signals metadata (route auto-detected). Without a model
    # there are no constant rows to emit.
    from .inputs import (
        compile_poisson_sources_from_signals_metadata,
        xsource_to_dict,
    )

    _manifest_x = (
        *((tuple(model.x_sources) if model is not None else ())),
        *compile_poisson_sources_from_signals_metadata(
            signals.metadata if signals is not None else None
        ),
    )
    data["x_sources"] = [xsource_to_dict(s) for s in _manifest_x]
    return json_safe(data)


def _atomic_write_json(obj: Any, path: Path, *, overwrite: bool) -> None:
    payload = json.dumps(json_safe(obj), indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        if overwrite:
            os.replace(tmp_path, path)
        else:
            os.link(tmp_path, path)
            tmp_path.unlink()
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def save_receipt(receipt: Any, path: "str | Path", *, overwrite: bool = False) -> None:
    """Save a RunReceipt as strict JSON.

    Args:
        receipt: RunReceipt (or any object with a to_dict() method).
        path: Destination file path.
        overwrite: If False (default), raises if the file already exists.

    Raises:
        ValueError: with token ``receipt_file_exists`` if path exists and
                    overwrite is False.
    """
    path = Path(path)
    if not overwrite and (path.exists() or path.is_symlink()):
        raise ValueError(f"receipt_file_exists: {path}")
    d = receipt.to_dict() if hasattr(receipt, "to_dict") else json_safe(receipt)
    try:
        _atomic_write_json(d, path, overwrite=overwrite)
    except FileExistsError as exc:
        raise ValueError(f"receipt_file_exists: {path}") from exc


def save_json(obj: Any, path: str | Path) -> None:
    """Save strict JSON with ``allow_nan=False`` atomically."""

    _atomic_write_json(obj, Path(path), overwrite=True)


def load_json(path: str | Path) -> Any:
    """Load JSON from disk."""

    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def validation_report(
    config_valid: bool,
    issues: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a validation report JSON bundle.

    Args:
        config_valid: Whether configuration passed validation.
        issues: List of validation issues (if any).
        metadata: Additional metadata (truth gates, etc.).

    Returns:
        JSON-safe dict with validation status and details.
    """
    return json_safe({
        "valid": bool(config_valid),
        "issues": issues or [],
        "metadata": metadata or {},
    })


def probe_report(
    n_probes: int,
    probe_types: dict[str, int] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a probe operator report JSON bundle.

    Args:
        n_probes: Total number of probes.
        probe_types: Breakdown by type (e.g., {"V_m": 1, "spikes": 1}).
        metadata: Additional metadata.

    Returns:
        JSON-safe dict with probe information.
    """
    return json_safe({
        "n_probes": int(n_probes),
        "probe_types": probe_types or {},
        "metadata": metadata or {},
    })


def asset_hashes(
    assets: dict[str, str | Path],
) -> dict[str, str]:
    """Create a SHA256 hash manifest for assets.

    Args:
        assets: Dict mapping asset names to file paths.

    Returns:
        Dict mapping asset names to their SHA256 hashes.
    """
    hashes = {}
    for name, path in assets.items():
        if isinstance(path, (str, Path)):
            hashes[name] = sha256_file(path)
        else:
            hashes[name] = None
    return json_safe(hashes)


# Backwards-compatible name from v0.0.1.
hash_file = sha256_file


def _git_head(root: str | Path) -> str:
    """HEAD commit of the git repository at ``root`` (provenance stamp)."""
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
