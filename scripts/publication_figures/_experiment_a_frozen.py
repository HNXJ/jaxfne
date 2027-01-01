"""Load frozen Experiment A canonical dataset for publication figures."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json
from dataclasses import dataclass
from typing import Any

import numpy as np

from jaxfne.experiment_a.canonical import CanonicalDataset, array_sha256, load_frozen_canonical_dataset
from jaxfne.experiment_a.observe import apply_independent_probe, materialize_field, verify_b2_invariants
from jaxfne.experiment_a.protocol import load_protocol_spec

assert "site-packages" not in sys.modules["jaxfne"].__file__, (
    "P-025: expected the repo jaxfne on sys.path, not site-packages"
)

_REPO = Path(__file__).resolve().parents[2]
B1_RECEIPT = _REPO / "artifacts" / "etudes" / "experiment_a" / "b1_canonical_receipt.json"
B2_RECEIPT = _REPO / "artifacts" / "etudes" / "experiment_a" / "b2_probe_receipt.json"
CANONICAL_NPZ = _REPO / "artifacts" / "etudes" / "experiment_a" / "canonical_source.npz"


@dataclass(frozen=True)
class ExperimentAFrozenBundle:
    dataset: CanonicalDataset
    spec: dict[str, Any]
    q_hash: str
    b1_receipt: dict[str, Any]
    b2_receipt: dict[str, Any]
    field_output: Any
    shallow: Any
    deep: Any
    csd: Any
    b2_invariants: dict[str, Any]


def _reject_non_finite_constant(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant: {token!r}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def _load_json_strict(path: Path) -> Any:
    return json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=_reject_non_finite_constant,
        object_pairs_hook=_reject_duplicate_keys,
    )


def load_experiment_a_bundle() -> ExperimentAFrozenBundle:
    spec = load_protocol_spec()
    dataset = load_frozen_canonical_dataset(npz_path=CANONICAL_NPZ, receipt_path=B1_RECEIPT)
    q_hash = array_sha256(dataset.Q)
    b1 = _load_json_strict(B1_RECEIPT)
    b2 = _load_json_strict(B2_RECEIPT)
    field = materialize_field(dataset, "lfp_ref", spec=spec)
    shallow = apply_independent_probe(dataset, field, "lfp_contact_shallow", spec)
    deep = apply_independent_probe(dataset, field, "lfp_contact_deep", spec)
    csd = apply_independent_probe(dataset, field, "csd_from_lfp_ref", spec)
    invariants = verify_b2_invariants(dataset, spec=spec)
    return ExperimentAFrozenBundle(
        dataset=dataset,
        spec=spec,
        q_hash=q_hash,
        b1_receipt=b1,
        b2_receipt=b2,
        field_output=field,
        shallow=shallow,
        deep=deep,
        csd=csd,
        b2_invariants=invariants,
    )


def pick_display_units(positions: np.ndarray, n: int = 4) -> list[int]:
    """Pick neuron indices spanning laminar depth for compact panels."""
    z = positions[:, 2] if positions.shape[1] >= 3 else positions[:, 0]
    order = np.argsort(z)
    idx = np.linspace(0, len(order) - 1, n, dtype=int)
    return [int(order[i]) for i in idx]


def time_window_mask(time_ms: np.ndarray, t0: float, t1: float) -> np.ndarray:
    return (time_ms >= t0) & (time_ms <= t1)
