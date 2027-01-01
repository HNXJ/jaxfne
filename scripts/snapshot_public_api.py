from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if not sys.path or sys.path[0] != str(REPO_ROOT):
    sys.path.insert(0, str(REPO_ROOT))


def validate_module_origin(mod, repo_root: Path = REPO_ROOT) -> Path:
    """Ensure the imported module resolves inside ``repo_root``."""
    mod_file = getattr(mod, "__file__", None)
    if mod_file is None:
        raise RuntimeError(
            f"P-025: expected the repo jaxfne with non-None __file__ inside {repo_root.resolve()}"
        )
    resolved = Path(mod_file).resolve()
    resolved_root = repo_root.resolve()
    if not resolved.is_relative_to(resolved_root):
        raise RuntimeError(
            f"P-025: expected the repo jaxfne inside {resolved_root}, got {resolved}"
        )
    return resolved


def build_snapshot(mod=None, repo_root: Path = REPO_ROOT) -> dict:
    """Build a JSON-serializable public API snapshot with fail-closed checks."""
    if mod is None:
        root_str = str(repo_root)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
        import jaxfne as mod

    validate_module_origin(mod, repo_root)

    if hasattr(mod, "__all__"):
        raw_all = list(mod.__all__)
        seen: set[str] = set()
        duplicates: list[str] = []
        for name in raw_all:
            if name in seen:
                duplicates.append(name)
            seen.add(name)
        if duplicates:
            raise RuntimeError(f"Duplicate entries in __all__: {duplicates}")
        missing = [name for name in raw_all if not hasattr(mod, name)]
        if missing:
            raise RuntimeError(f"Names in __all__ missing from module: {missing}")
        public_names = sorted(raw_all)
    else:
        public_names = sorted(name for name in dir(mod) if not name.startswith("_"))

    return {
        "version": mod.__version__,
        "public_names": public_names,
        "has_Configuration": hasattr(mod, "Configuration"),
        "has_Config": hasattr(mod, "Config"),
        "has_Model": hasattr(mod, "Model"),
        "has_Simulation": hasattr(mod, "Simulation"),
        "has_Signals": hasattr(mod, "Signals"),
        "has_RuntimeConfig": hasattr(mod, "RuntimeConfig"),
        "has_construct": hasattr(mod, "construct"),
        "has_simulate": hasattr(mod, "simulate"),
    }


def main() -> int:
    try:
        snapshot = build_snapshot()
    except RuntimeError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(json.dumps(snapshot, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
