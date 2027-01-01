#!/usr/bin/env python3
import re
import sys
import tomllib
from argparse import ArgumentParser
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent

# Ensure repository root is on sys.path to allow jaxfne import
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _nonempty_str(value: object) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def get_version_from_pyproject(repo_root: Path = REPO_ROOT) -> str | None:
    """Extract [project].version from pyproject.toml."""
    pyproject_path = repo_root / "pyproject.toml"
    if not pyproject_path.is_file():
        return None
    try:
        data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as e:
        print(f"Error reading {pyproject_path}: {e}", file=sys.stderr)
        return None
    project = data.get("project") if isinstance(data, dict) else None
    if not isinstance(project, dict):
        return None
    return _nonempty_str(project.get("version"))


def get_version_from_import(repo_root: Path = REPO_ROOT) -> str | None:
    """Import jaxfne, verify it resolves inside repo_root, and read __version__."""
    try:
        import jaxfne
    except ImportError as e:
        print(f"Error importing jaxfne: {e}", file=sys.stderr)
        return None
    module_file = getattr(jaxfne, "__file__", None)
    if module_file is None:
        raise RuntimeError(
            f"jaxfne.__file__ is None; expected repo package inside {repo_root.resolve()}"
        )
    resolved_file = Path(module_file).resolve()
    resolved_root = repo_root.resolve()
    if not resolved_file.is_relative_to(resolved_root):
        raise RuntimeError(
            f"imported jaxfne from {resolved_file}, expected inside {resolved_root}"
        )
    return _nonempty_str(getattr(jaxfne, "__version__", None))


def get_version_from_mkdocs(repo_root: Path = REPO_ROOT) -> str | None:
    """Extract extra.jaxfne_version from mkdocs.yml."""
    mkdocs_path = repo_root / "mkdocs.yml"
    if not mkdocs_path.is_file():
        return None
    try:
        data = yaml.safe_load(mkdocs_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as e:
        print(f"Error reading {mkdocs_path}: {e}", file=sys.stderr)
        return None
    extra = data.get("extra") if isinstance(data, dict) else None
    if not isinstance(extra, dict):
        return None
    return _nonempty_str(extra.get("jaxfne_version"))


def get_version_from_doc_version(repo_root: Path = REPO_ROOT) -> str | None:
    """Extract anchored version string from docs/_generated/version.md."""
    doc_path = repo_root / "docs" / "_generated" / "version.md"
    if not doc_path.is_file():
        return None
    try:
        content = doc_path.read_text(encoding="utf-8")
    except OSError as e:
        print(f"Error reading {doc_path}: {e}", file=sys.stderr)
        return None
    normalized = content.replace("\r\n", "\n").replace("\r", "\n").strip()
    match = re.fullmatch(r"Current source version:\s*(\S+)", normalized)
    return match.group(1) if match else None


def check_consistency(repo_root: Path = REPO_ROOT) -> bool:
    """Check if all required version strings exist and match exactly."""
    pyproject_ver = get_version_from_pyproject(repo_root)
    import_ver = get_version_from_import(repo_root)
    mkdocs_ver = get_version_from_mkdocs(repo_root)
    doc_ver = get_version_from_doc_version(repo_root)

    versions = {
        "pyproject.toml": pyproject_ver,
        "jaxfne.__version__ (import)": import_ver,
        "mkdocs.yml": mkdocs_ver,
        "docs/_generated/version.md": doc_ver,
    }

    print("Current versions:")
    all_present = True
    for name, ver in versions.items():
        status = "ok" if ver else "MISSING"
        print(f"  {status} {name}: {ver or 'NOT FOUND'}")
        if not ver:
            all_present = False

    if not all_present:
        print("\nERROR: Missing required version metadata source(s). Check failed.", file=sys.stderr)
        return False

    ver_list = list(versions.values())
    all_match = all(v == ver_list[0] for v in ver_list)

    if all_match:
        print(f"\nOK: All versions consistent: {ver_list[0]}")
        return True
    print("\nERROR: Version mismatch detected across metadata sources.", file=sys.stderr)
    return False


def main() -> int:
    parser = ArgumentParser(description="Check consistency of release metadata versions.")
    parser.parse_args()  # check-only: no flags, invoking it runs the check
    try:
        success = check_consistency()
    except RuntimeError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
