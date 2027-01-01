"""Shared helpers for jaxfne evidence figure generators.

Dependency-light manifest helpers delegate to ``jaxfne.vis.evidence_manifest``.
Matplotlib save/close delegates to ``jaxfne.vis.evidence_export``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from typing import Any

import jax.numpy as jnp

import jaxfne as jtfne
from jaxfne.vis.evidence_export import save_matplotlib_evidence_figure
from jaxfne.vis.evidence_manifest import (
    ensure_evidence_dirs,
    evidence_checklist_path,
    jaxfne_version,
    manifest_path_for,
    repo_root,
    repo_sha,
    save_figure_manifest,
    sha256_file,
    truth_gates,
    utc_now_iso,
    write_json_strict,
)

_EXPECTED_REPO_ROOT = Path(__file__).resolve().parents[2]


def _require_repo_jaxfne() -> None:
    """Fail loudly (even under python -O) if jaxfne was not loaded from this repo."""
    jaxfne_file = getattr(sys.modules.get("jaxfne"), "__file__", None)
    if jaxfne_file is None:
        raise RuntimeError(
            "P-025: expected the repo jaxfne on sys.path, got module without __file__"
        )
    resolved = Path(jaxfne_file).resolve()
    if "site-packages" in resolved.parts or not resolved.is_relative_to(_EXPECTED_REPO_ROOT):
        raise RuntimeError(
            f"P-025: expected the repo jaxfne under {_EXPECTED_REPO_ROOT}, got {resolved}"
        )


_require_repo_jaxfne()

__all__ = [
    "_finite_array",
    "_finite_status",
    "_load_checklist",
    "_load_json_strict",
    "_read_json_if_exists",
    "_read_json_strict",
    "_require_repo_jaxfne",
    "_two_neuron_config",
    "ensure_evidence_dirs",
    "evidence_checklist_path",
    "jaxfne_version",
    "manifest_path_for",
    "repo_root",
    "repo_sha",
    "save_figure_manifest",
    "save_matplotlib_figure",
    "sha256_file",
    "truth_gates",
    "utc_now_iso",
    "write_json_strict",
]


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-strict JSON constant not allowed: {token}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"Duplicate JSON object key not allowed: {key!r}")
        out[key] = value
    return out


def _load_json_strict(text: str) -> Any:
    """Parse JSON rejecting NaN/Infinity constants and duplicate object keys."""
    return json.loads(
        text,
        parse_constant=_reject_json_constant,
        object_pairs_hook=_reject_duplicate_keys,
    )


def _read_json_strict(path: Path) -> Any:
    """Read and strictly parse a JSON file."""
    return _load_json_strict(path.read_text(encoding="utf-8"))


def _finite_array(data) -> bool:
    if data is None:
        return False
    try:
        arr = jnp.asarray(data)
    except (TypeError, ValueError):
        return False
    if jnp.issubdtype(arr.dtype, jnp.bool_):
        return True
    if not jnp.issubdtype(arr.dtype, jnp.number):
        return False
    return bool(jnp.all(jnp.isfinite(arr)))


def _finite_status(signals, readout: dict) -> bool:
    checks = [_finite_array(signals.V_m), _finite_array(signals.spikes)]
    for key in ("CSD", "LFP", "csd_proxy", "lfp_proxy"):
        if key in readout:
            checks.append(_finite_array(readout[key]))
    return bool(all(checks))


def _load_checklist() -> dict:
    path = evidence_checklist_path()
    return _read_json_strict(path)


def _read_json_if_exists(path: Path) -> dict | None:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    return _load_json_strict(text)


def _two_neuron_config() -> jtfne.Configuration:
    return (
        jtfne.configuration()
        .network(
            name="two_neuron_ei",
            kind="coupled_neurons",
            n=2,
            cell_types={"E": 0.5, "I": 0.5},
        )
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(
            domain="laminar_column",
            conductivity="proxy",
            boundary="declared_proxy",
            gauge="mean_zero",
        )
        .probe(
            name="multimodal_two_neuron_ei",
            modes=["spikes", "V_m", "source", "phi_e", "J_e", "CSD", "LFP"],
        )
    )


def save_matplotlib_figure(fig, path, *, dpi: int = 150) -> str:
    """Save and close a matplotlib figure via ``jaxfne.vis`` (grammar rule 2 bridge)."""
    return save_matplotlib_evidence_figure(
        fig, path, dpi=dpi, bbox_inches="tight", facecolor="white", close=True,
    )
