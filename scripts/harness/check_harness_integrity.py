#!/usr/bin/env python3
"""Harness v2.1 integrity verification.

Verifies every file listed in the project and global HARNESS_MANIFEST.json
against its recorded sha256, plus the frozen-path manifest
(.opencode/frozen_paths.json) for write-once publication artifacts.

Exit codes: 0 PASS; 1 CANONICAL_CHANGED/other content mismatch;
2 MIRROR_DRIFT (manual edit of a generated mirror); 3 SOURCE_MISSING;
4 FROZEN_MISMATCH (a frozen publication artifact changed).
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROJECT_MANIFEST = ROOT / "scripts" / "harness" / "HARNESS_MANIFEST.json"
GLOBAL_MANIFEST = Path.home() / ".config" / "opencode" / "harness" / "HARNESS_MANIFEST.json"
FROZEN_PATHS = ROOT / "artifacts" / "publication" / "frozen_manifest.json"
# DEPRECATED: legacy .opencode/frozen_paths.json fallback kept for migration from the
# pre-artifacts layout; do not add new references to it.
_FROZEN_PATHS_OLD = ROOT / ".opencode" / "frozen_paths.json"
MIRROR_PREFIXES = (".opencode/skills/", ".cursor/skills/")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _reject_json_constant(token: str) -> None:
    raise ValueError(f"invalid JSON constant: {token!r}")


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict:
    out: dict = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key: {key!r}")
        out[key] = value
    return out


def _load_json_strict(path: Path) -> dict:
    data = json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=_reject_json_constant,
        object_pairs_hook=_reject_duplicate_keys,
    )
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return data


def _resolve_contained(base: Path, raw: object, *, allow_home: bool = False) -> Path:
    if not isinstance(raw, str) or not raw or "\x00" in raw:
        raise ValueError(f"invalid path {raw!r}")
    if allow_home and raw.startswith("~/"):
        expanded = Path.home() / raw[2:]
        if ".." in expanded.parts:
            raise ValueError(f"path traversal rejected: {raw!r}")
        target = expanded.resolve()
    else:
        p = Path(raw)
        if p.is_absolute() or ".." in p.parts:
            raise ValueError(f"path escapes base: {raw!r}")
        target = (base / p).resolve()
    base_resolved = base.resolve()
    try:
        target.relative_to(base_resolved)
    except ValueError as exc:
        raise ValueError(f"path escapes base: {raw!r}") from exc
    return target


def verify_manifest(manifest: Path, base: Path, *, required: bool = True):
    if not manifest.exists():
        if not required:
            print(f"INFO: manifest not present (expected for {manifest})")
            return [], [], []
        return [], [f"manifest missing ({manifest})"], []
    try:
        m = _load_json_strict(manifest)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        return [f"manifest invalid ({manifest}): {exc}"], [], []
    components = m.get("components", {})
    if not isinstance(components, dict):
        return [f"manifest components must be an object ({manifest})"], [], []
    mismatched, missing, drift = [], [], []
    allow_home = not required
    for comp, entry in components.items():
        if isinstance(entry, dict) and "file" in entry:
            raw_file = entry["file"]
            try:
                f = _resolve_contained(base, raw_file, allow_home=allow_home)
            except ValueError as exc:
                mismatched.append(f"{comp} ({exc})")
                continue
            want = entry.get("sha256")
            if not isinstance(want, str):
                mismatched.append(f"{comp} (missing/invalid sha256)")
                continue
            got = None if not f.exists() else sha(f)
            if got is None:
                missing.append(f"{comp} ({f})")
                continue
            if got != want:
                if any(p in str(f) or p in raw_file for p in MIRROR_PREFIXES):
                    drift.append(f"{comp} ({f})")
                else:
                    mismatched.append(f"{comp} ({f})")
        elif isinstance(entry, dict):
            for rel, item in entry.items():
                if isinstance(item, dict) and "file" in item:
                    raw_file = item["file"]
                    want = item.get("sha256")
                else:
                    want = item
                    if comp == "canonical_skills":
                        raw_file = f"artifacts/control/skills/{rel}/SKILL.md"
                    else:
                        raw_file = rel
                try:
                    f = _resolve_contained(base, raw_file, allow_home=allow_home)
                except ValueError as exc:
                    mismatched.append(f"{comp}/{rel} ({exc})")
                    continue
                if not isinstance(want, str):
                    mismatched.append(f"{comp}/{rel} (missing/invalid sha256)")
                    continue
                got = None if not f.exists() else sha(f)
                if got is None:
                    missing.append(f"{comp}/{rel} ({f})")
                    continue
                if got != want:
                    if comp == "mirrors" or any(p in str(f) or p in raw_file for p in MIRROR_PREFIXES):
                        drift.append(f"{comp}/{rel} ({f})")
                    else:
                        mismatched.append(f"{comp}/{rel} ({f})")
    return mismatched, missing, drift


def verify_frozen() -> list[str]:
    # Migration: prefer new neutral owner, fallback to old .opencode path
    path = FROZEN_PATHS if FROZEN_PATHS.exists() else _FROZEN_PATHS_OLD
    if not path.exists():
        return ["frozen_paths.json missing (checked %s and %s)" % (FROZEN_PATHS, _FROZEN_PATHS_OLD)]
    try:
        m = _load_json_strict(path)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        return [f"frozen manifest invalid ({path}): {exc}"]
    files = m.get("files", {})
    if not isinstance(files, dict):
        return [f"frozen manifest files must be an object ({path})"]
    bad = []
    for rel, want in files.items():
        try:
            f = _resolve_contained(ROOT, rel)
        except ValueError as exc:
            bad.append(f"unsafe frozen path {rel!r} ({exc})")
            continue
        if not isinstance(want, str) or not f.exists() or sha(f) != want:
            bad.append(rel)
    return bad


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--project-manifest", type=Path, default=PROJECT_MANIFEST,
                    help="override project manifest path (adversarial replay)")
    a = ap.parse_args()
    rc = 0
    pm, pmiss, pdrift = verify_manifest(a.project_manifest, ROOT, required=True)
    gm, gmiss, gdrift = verify_manifest(GLOBAL_MANIFEST, Path.home() / ".config" / "opencode", required=False)
    frozen_bad = verify_frozen()
    for label, items in [
        ("PROJECT-CONTENT", pm), ("GLOBAL-CONTENT", gm),
        ("PROJECT-DRIFT", pdrift), ("GLOBAL-DRIFT", gdrift),
        ("MISSING", pmiss + gmiss), ("FROZEN", frozen_bad),
    ]:
        for it in items:
            print(f"FAIL[{label}]: {it}")
    if pm or gm:
        rc = 1
    if pdrift or gdrift:
        rc = 2
    if pmiss or gmiss:
        rc = 3
    if frozen_bad:
        rc = 4
    if rc == 0:
        scope = "project + global manifests" if GLOBAL_MANIFEST.exists() else "project manifest only, global absent"
        print(f"integrity PASS ({scope}, frozen paths)")
    else:
        print(f"integrity FAIL (exit {rc})")
    return rc


if __name__ == "__main__":
    sys.exit(main())