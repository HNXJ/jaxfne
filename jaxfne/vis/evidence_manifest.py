"""Evidence-figure manifest helpers (truth gates, strict JSON, SHA receipts).

Used by ``scripts/evidence_figures/`` generators. Matplotlib export lives in
``evidence_export.py`` (``jaxfne.vis`` grammar).
"""
from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from jaxfne.io import sha256_file

_MANIFEST_SCHEMA = "jaxfne.evidence_figure_manifest.v0.1.0"
_RESERVED_MANIFEST_KEYS = frozenset(
    {
        "schema_version",
        "figure_id",
        "title",
        "output_path",
        "sha256",
        "generated_at_utc",
        "jaxfne_version",
        "repo_sha",
        "truth_gates",
        "source_files",
        "physical_amplitude_calibrated",
    }
)


def repo_root() -> Path:
    """Repository root (parent of ``jaxfne/``)."""
    return Path(__file__).resolve().parent.parent.parent


def repo_sha() -> str:
    """Current git HEAD SHA, or ``unknown`` if unavailable."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root(),
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
        return result.stdout.strip()
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError, OSError):
        return "unknown"


def jaxfne_version() -> str:
    """Installed jaxfne version, or pyproject.toml project.version fallback."""
    try:
        import jaxfne as jtfne

        version = getattr(jtfne, "__version__", None)
        if version:
            return str(version)
    except Exception:
        pass
    try:
        from importlib.metadata import version as _pkg_version

        return _pkg_version("jaxfne")
    except Exception:
        pass
    try:
        import tomllib

        data = tomllib.loads((repo_root() / "pyproject.toml").read_text(encoding="utf-8"))
        project = data.get("project", {})
        if isinstance(project, dict) and "version" in project:
            return str(project["version"])
    except Exception:
        pass
    return "unknown"


def utc_now_iso() -> str:
    """UTC timestamp in ISO-8601 compact form."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def evidence_checklist_path() -> Path:
    """Return the evidence checklist path (artifacts/programme/paper/publication/)."""
    return repo_root() / "artifacts" / "programme" / "paper" / "publication" / "evidence_checklist.json"


def truth_gates() -> dict:
    """Default evidence truth gates (copy safe for manifests)."""
    return {
        "claim_level": "computational_scaffold",
        "field_solver_status": "linear_solver",
        "field_claim_level": "proxy_readout",
        "physical_amplitude_calibrated": False,
    }


def write_json_strict(path: Path, obj: dict) -> None:
    """Write JSON with NaN/Inf rejected."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def ensure_evidence_dirs() -> dict[str, Path]:
    """Create and return standard evidence output directories (under artifacts/_temp/)."""
    root = repo_root()
    temp = root / "artifacts" / "_temp"
    figures = temp / "figures" / "evidence"
    outputs = temp / "outputs" / "evidence"
    figures.mkdir(parents=True, exist_ok=True)
    outputs.mkdir(parents=True, exist_ok=True)
    return {
        "repo_root": root,
        "figures": figures,
        "outputs": outputs,
    }


def manifest_path_for(output_path: Path) -> Path:
    """Standard manifest path: artifacts/_temp/outputs/evidence/<stem>_manifest.json."""
    dirs = ensure_evidence_dirs()
    return dirs["outputs"] / f"{output_path.stem}_manifest.json"


def save_figure_manifest(
    *,
    figure_id: str,
    title: str,
    output_path: Path,
    source_files: list[str],
    extra: dict | None = None,
) -> dict:
    """Build and write a strict JSON manifest for a generated figure PNG."""
    root = repo_root()
    output_path = Path(output_path)
    if not output_path.is_file():
        raise FileNotFoundError(f"Figure output not found: {output_path}")

    for src in source_files:
        if not (root / src).is_file():
            raise FileNotFoundError(f"Source file not found: {src}")

    sha = sha256_file(output_path)
    resolved_output = output_path.resolve()
    try:
        output_path_str = str(resolved_output.relative_to(root.resolve()))
    except ValueError:
        output_path_str = str(resolved_output)
    manifest: dict = {
        "schema_version": _MANIFEST_SCHEMA,
        "figure_id": figure_id,
        "title": title,
        "output_path": output_path_str,
        "sha256": sha,
        "generated_at_utc": utc_now_iso(),
        "jaxfne_version": jaxfne_version(),
        "repo_sha": repo_sha(),
        "truth_gates": truth_gates(),
        "source_files": list(source_files),
        "physical_amplitude_calibrated": False,
    }
    if extra:
        collisions = sorted(_RESERVED_MANIFEST_KEYS & set(extra.keys()))
        if collisions:
            raise ValueError(
                f"extra cannot overwrite reserved manifest key(s): {collisions}"
            )
        manifest.update(extra)

    manifest_path = manifest_path_for(output_path)
    write_json_strict(manifest_path, manifest)
    return manifest
