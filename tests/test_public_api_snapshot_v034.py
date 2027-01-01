import json
from pathlib import Path
import jaxfne as jtfne

def test_public_api_matches_snapshot():
    snapshot_path = Path("artifacts/assurance/api_contracts/public_api_before.json")
    assert snapshot_path.exists(), "Public API snapshot file missing"
    
    with open(snapshot_path, "r") as f:
        snapshot = json.load(f)
        
    expected_names = set(snapshot["public_names"])
    
    current_names = set(list(jtfne.__all__)) if hasattr(jtfne, "__all__") else set([name for name in dir(jtfne) if not name.startswith("_")])
    
    # Require that all snapshot names match exactly
    assert current_names == expected_names, (
        f"Public API changed!\n"
        f"Added: {current_names - expected_names}\n"
        f"Removed: {expected_names - current_names}"
    )

def test_essential_facade_symbols_present():
    """Double check that the main facade classes/functions are exposed."""
    for name in ["Configuration", "Config", "Model", "Simulation", "Signals", "RuntimeConfig", "construct", "simulate"]:
        assert hasattr(jtfne, name), f"jtfne is missing essential facade symbol: {name}"


def test_snapshot_script_import_does_not_execute_and_fails_closed(tmp_path, capsys):
    """Importing snapshot_public_api must not execute; origin and __all__ fail closed."""
    import importlib
    import types
    import pytest

    if "scripts.snapshot_public_api" in __import__("sys").modules:
        del __import__("sys").modules["scripts.snapshot_public_api"]
    mod = importlib.import_module("scripts.snapshot_public_api")
    assert capsys.readouterr().out == ""

    repo_root = tmp_path / "repo"
    pkg_init = repo_root / "jaxfne" / "__init__.py"
    pkg_init.parent.mkdir(parents=True)
    pkg_init.write_text("", encoding="utf-8")

    with pytest.raises(RuntimeError, match="non-None __file__"):
        mod.build_snapshot(types.SimpleNamespace(__file__=None, __version__="0.0.0", __all__=[]), repo_root)

    with pytest.raises(RuntimeError, match="expected the repo jaxfne"):
        mod.build_snapshot(
            types.SimpleNamespace(__file__=str(tmp_path / "other" / "__init__.py"), __version__="0.0.0", __all__=[]),
            repo_root,
        )

    with pytest.raises(RuntimeError, match="Duplicate"):
        mod.build_snapshot(
            types.SimpleNamespace(__file__=str(pkg_init), __version__="0.0.0", __all__=["a", "a"], a=1),
            repo_root,
        )

    with pytest.raises(RuntimeError, match="missing"):
        mod.build_snapshot(
            types.SimpleNamespace(__file__=str(pkg_init), __version__="0.0.0", __all__=["missing_sym"]),
            repo_root,
        )
