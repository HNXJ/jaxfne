"""Optimization manifests and serialization helpers for jaxfne.optim.

Evaluated as an uncalibrated computational scaffold.
Outputs are handled as a structured simulation proxy (amplitude_claim_allowed=False).
"""
from __future__ import annotations

import dataclasses
import json
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ..io import _warn_nonfinite


def _serialize_value(value: Any) -> Any:
    """Recursively convert ``value`` into a detached JSON-safe Python object."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (complex, np.complexfloating)):
        return str(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else _warn_nonfinite()
    if isinstance(value, (jax.Array, jnp.ndarray, np.ndarray)):
        try:
            return _serialize_value(value.tolist())
        except Exception:
            return str(value)
    if isinstance(value, np.generic):
        try:
            return _serialize_value(value.item())
        except (OverflowError, ValueError, TypeError):
            return str(value)
    if isinstance(value, str):
        return value
    if isinstance(value, (bytes, bytearray)):
        return str(value)
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            sk = str(k)
            if sk in out:
                raise ValueError(
                    f"serialize_optimization_manifest: colliding dict key after str(): {sk!r}"
                )
            out[sk] = _serialize_value(v)
        return out
    if isinstance(value, (list, tuple)):
        return [_serialize_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        items = [_serialize_value(item) for item in value]
        try:
            return sorted(items)
        except TypeError:
            return sorted(
                items,
                key=lambda x: (type(x).__name__, json.dumps(x, sort_keys=True, allow_nan=False)),
            )
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _serialize_value(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if hasattr(value, "_asdict") and callable(value._asdict):
        return _serialize_value(value._asdict())
    return str(value)


def serialize_optimization_manifest(state: Any, hyperparams: dict) -> dict[str, Any]:
    """Serializes the current optimization state and hyperparams into a JSON-safe dictionary.

    Converts JAX/NumPy arrays and scalars to Python equivalents, preserves
    bool/int values, substitutes non-finite floats with ``None``, and
    stringifies complex or other non-JSON types.
    """
    manifest: dict[str, Any] = {
        "hyperparams": {
            str(k): _serialize_value(v)
            for k, v in hyperparams.items()
            if not callable(v)
        },
        "state": {},
    }

    if state is not None:
        if dataclasses.is_dataclass(state) and not isinstance(state, type):
            state_dict = {f.name: getattr(state, f.name) for f in dataclasses.fields(state)}
        elif hasattr(state, "_asdict") and callable(state._asdict):
            state_dict = state._asdict()
        elif hasattr(state, "__dict__"):
            state_dict = state.__dict__
        else:
            state_dict = {}

        manifest["state"] = {
            str(k): _serialize_value(v) for k, v in state_dict.items()
        }

    return manifest
