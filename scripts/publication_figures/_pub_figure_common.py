"""Shared helpers for jaxfne publication figure generators (0.4.17)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import hashlib
import json
import os
import subprocess
import tempfile
from datetime import datetime, timezone
from typing import Any

from jaxfne.vis.evidence_export import save_matplotlib_evidence_figure

_REPO_ROOT = Path(__file__).resolve().parents[2]
_jaxfne_mod = sys.modules.get("jaxfne")
_jaxfne_file = getattr(_jaxfne_mod, "__file__", None)
if not _jaxfne_file:
    raise RuntimeError("P-025: expected the repo jaxfne on sys.path, got __file__=None")
_jaxfne_resolved = Path(_jaxfne_file).resolve()
if "site-packages" in _jaxfne_resolved.parts or "dist-packages" in _jaxfne_resolved.parts:
    raise RuntimeError(
        f"P-025: expected the repo jaxfne on sys.path, not site-packages/dist-packages: {_jaxfne_resolved}"
    )
try:
    _jaxfne_resolved.relative_to(_REPO_ROOT.resolve())
except ValueError as exc:
    raise RuntimeError(
        f"P-025: expected the repo jaxfne under {_REPO_ROOT.resolve()}, got {_jaxfne_resolved}"
    ) from exc

_PUBLICATION_ARTIFACTS = _REPO_ROOT / "artifacts" / "publication"
_PUBLICATION_FIGURES = _REPO_ROOT / "artifacts" / "figures" / "publication"


def repo_root() -> Path:
    return _REPO_ROOT


def repo_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=_REPO_ROOT,
            text=True,
            encoding="utf-8",
            timeout=60,
        ).strip()
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError, OSError):
        return "unknown"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reject_non_finite_constant(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant: {token!r}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def load_json_strict(path: Path) -> Any:
    return json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=_reject_non_finite_constant,
        object_pairs_hook=_reject_duplicate_keys,
    )


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def figures_match_records(pairs: list[tuple[Path, Path]]) -> bool:
    """Reuse gate for committed figures.

    PNG rendering is not cross-platform byte-deterministic (font/library
    backends differ between CI hosts), so a generator must NOT re-render a
    committed figure whose bytes still match the sha256 recorded in its
    semantic audit or generation receipt: re-rendering would change the
    recorded figure_sha256 and trip the write-once guard in
    write_json_strict on CI. Returns True only when pairs is non-empty and
    every (figure, record) pair exists on disk and byte-matches. A missing
    record or mismatch falls through to full regeneration (the write-once
    guard then protects the frozen record as before). Corrupt or non-strict
    JSON records fail closed by raising.
    """
    if not pairs:
        return False
    for figure_path, record_path in pairs:
        if not figure_path.is_file() or not record_path.is_file():
            return False
        data = load_json_strict(record_path)
        if not isinstance(data, dict):
            raise ValueError(f"record {record_path} must be a JSON object")
        recorded = data.get("figure_sha256")
        if not isinstance(recorded, str) or not recorded or sha256_file(figure_path) != recorded:
            return False
    return True


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def ensure_publication_dirs() -> dict[str, Path]:
    _PUBLICATION_FIGURES.mkdir(parents=True, exist_ok=True)
    _PUBLICATION_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    return {
        "repo_root": _REPO_ROOT,
        "figures": _PUBLICATION_FIGURES,
        "artifacts": _PUBLICATION_ARTIFACTS,
    }


def save_matplotlib_figure(fig, path: Path, *, dpi: int = 200) -> str:
    return save_matplotlib_evidence_figure(
        fig, path, dpi=dpi, bbox_inches="tight", facecolor="white", close=True
    )


_FROZEN_MANIFEST: dict | None = None
_FROZEN_MANIFEST_PATH: Path | None = None
_METADATA_IGNORE_KEYS = ("repo_head", "audited_at_utc")


def _frozen_path_set() -> set[str]:
    global _FROZEN_MANIFEST, _FROZEN_MANIFEST_PATH
    manifest_path = _REPO_ROOT / "artifacts/publication/frozen_manifest.json"
    if _FROZEN_MANIFEST is None or _FROZEN_MANIFEST_PATH != manifest_path:
        try:
            data = load_json_strict(manifest_path)
        except (OSError, ValueError, TypeError) as exc:
            raise RuntimeError(
                f"failed to read frozen manifest {manifest_path}: {exc}"
            ) from exc
        if not isinstance(data, dict):
            raise RuntimeError(
                f"frozen manifest {manifest_path} must be a JSON object"
            )
        raw_files = data.get("files")
        if raw_files is None:
            raw_files = data.get("paths")
        if not raw_files or not isinstance(raw_files, (dict, list)):
            raise RuntimeError(
                f"frozen manifest {manifest_path} has missing or empty 'files'/'paths'"
            )
        if not all(isinstance(p, str) and p for p in raw_files):
            raise RuntimeError(
                f"frozen manifest {manifest_path} contains invalid path entry"
            )
        _FROZEN_MANIFEST = data
        _FROZEN_MANIFEST_PATH = manifest_path
    raw_files = _FROZEN_MANIFEST.get("files")
    if raw_files is None:
        raw_files = _FROZEN_MANIFEST.get("paths")
    if not raw_files or not isinstance(raw_files, (dict, list)):
        raise RuntimeError(
            f"frozen manifest {manifest_path} has missing or empty 'files'/'paths'"
        )
    return {str(p) for p in raw_files}


def _describe_diff(old: Any, new: Any, at: str) -> str:
    if isinstance(old, dict) and isinstance(new, dict):
        for key in sorted(set(old) | set(new), key=str):
            if at == "" and key in _METADATA_IGNORE_KEYS:
                continue
            if key not in old:
                return f"{at}.{key}: new-only key"
            if key not in new:
                return f"{at}.{key}: missing in regeneration"
            found = _describe_diff(old[key], new[key], f"{at}.{key}")
            if found:
                return found
        return ""
    if isinstance(old, list) and isinstance(new, list):
        if len(old) != len(new):
            return f"{at}: list length {len(old)} != {len(new)}"
        for i, (a, b) in enumerate(zip(old, new)):
            found = _describe_diff(a, b, f"{at}[{i}]")
            if found:
                return found
        return ""
    if isinstance(old, bool) != isinstance(new, bool):
        return f"{at}: type mismatch {type(old).__name__}({old!r}) != {type(new).__name__}({new!r})"
    if old != new:
        return f"{at}: {str(old)[:80]!r} != {str(new)[:80]!r}"
    return ""


def write_json_strict(path: Path, obj: dict, *, default=None) -> None:
    raw_root = Path(os.path.abspath(_REPO_ROOT))
    resolved_root = _REPO_ROOT.resolve()
    raw_path = Path(os.path.abspath(path))
    resolved_path = path.resolve()
    try:
        raw_rel: str | None = raw_path.relative_to(raw_root).as_posix()
    except ValueError:
        raw_rel = None
    try:
        resolved_rel: str | None = resolved_path.relative_to(resolved_root).as_posix()
    except ValueError:
        resolved_rel = None
    if path.is_symlink() and resolved_rel is None:
        raise RuntimeError(
            f"refusing to write through symlink pointing outside repo root: {path} -> {resolved_path}"
        )
    if raw_rel is not None and resolved_rel is None:
        raise RuntimeError(
            f"refusing to write through path escaping repo root: {path} -> {resolved_path}"
        )
    rel = resolved_rel or raw_rel
    payload_text = json.dumps(obj, indent=2, allow_nan=False, default=default)
    if rel is not None:
        frozen = _frozen_path_set()
        if path.is_symlink() and ((raw_rel in frozen) or (resolved_rel in frozen)):
            raise RuntimeError(
                f"refusing to write through symlink targeting frozen path: {path} -> {resolved_path}"
            )
        if raw_rel is not None and raw_rel in frozen and resolved_rel != raw_rel:
            raise RuntimeError(
                f"refusing to write frozen path through redirected target: {raw_rel} -> {resolved_rel}"
            )
        if rel in frozen and resolved_path.is_file():
            existing = load_json_strict(resolved_path)
            regenerated = json.loads(
                payload_text,
                parse_constant=_reject_non_finite_constant,
                object_pairs_hook=_reject_duplicate_keys,
            )
            drift = _describe_diff(existing, regenerated, "")
            if not drift:
                return
            raise RuntimeError(
                f"frozen artifact drift at {rel}: {drift}. "
                "Write-once: frozen files must not be regenerated in place. "
                "Restore with `git checkout -- <path>` before re-running."
            )
    atomic_write_bytes(path, (payload_text + "\n").encode("utf-8"))
