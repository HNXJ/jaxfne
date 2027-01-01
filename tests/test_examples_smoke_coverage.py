"""Smoke coverage for example scripts, including fresh-cwd and public-API checks."""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import py_compile
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = REPO_ROOT / "examples"
EXAMPLE_FILES = sorted(EXAMPLES_DIR.glob("*.py"))

UNREFERENCED_SYMBOLS: dict[str, tuple[str, ...]] = {
    "09_lif_timestep_drive_diagnostic.py": ("zoh_lif_drive_mV", "main"),
    "hstate_public_api_extensions.py": (
        "demo_custom_channel_and_population",
        "demo_hstate_pkpd_and_macro_bridge",
    ),
    "propofol_multiscale_flagship.py": (
        "schnider1998_pk_params",
        "build_thalamocortical_channels",
        "run_propofol_condition",
        "run_continuous_induction",
        "qualify_propofol_multiscale",
        "main",
    ),
    "propofol_three_cell_motif_tutorial.py": ("run_three_cell_motif",),
}

FAST_UNREFERENCED_EXAMPLES: list[tuple[str, tuple[str, ...]]] = [
    (
        "09_lif_timestep_drive_diagnostic.py",
        ("Unscaled per-step rates", "ZOH-scaled rates", "realized dtype=float64"),
    ),
    (
        "hstate_public_api_extensions.py",
        ("Channel & Population:", "H-State PK/PD & Macro Bridge:"),
    ),
    (
        "propofol_three_cell_motif_tutorial.py",
        ("Baseline 3-cell motif:", "Dosed 3-cell motif:"),
    ),
]


def _subprocess_env() -> dict[str, str]:
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_ROOT)
    return env


def _load_module_from_path(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None, f"Could not load spec for {path}"
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return module


def test_examples_directory_nonempty() -> None:
    assert len(EXAMPLE_FILES) >= 27


@pytest.mark.parametrize("example_path", EXAMPLE_FILES, ids=lambda p: p.name)
def test_example_parses_cleanly(example_path: Path) -> None:
    source = example_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(example_path))
    assert isinstance(tree, ast.Module)


def test_jaxley_bridge_smoke_runs_from_empty_cwd(tmp_path: Path) -> None:
    script = EXAMPLES_DIR / "03_jaxley_bridge_smoke.py"
    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        env=_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    manifest_path = tmp_path / "outputs" / "jaxley_bridge_smoke_manifest.json"
    assert manifest_path.is_file(), f"Missing manifest at {manifest_path}"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["manifest_version"] == "1.0"
    assert manifest["mock_bridge"] is True
    assert manifest["source_mode"] == "transmembrane_current"
    assert manifest["compartment_axis"] == "last"
    assert manifest["extracted_sources_shape"] == [1000, 15]

    if importlib.util.find_spec("jaxley") is not None:
        assert "Successfully imported real Jaxley" in proc.stdout


@pytest.mark.parametrize(
    ("filename", "expected_symbols"),
    sorted(UNREFERENCED_SYMBOLS.items()),
    ids=[k for k, _ in sorted(UNREFERENCED_SYMBOLS.items())],
)
def test_unreferenced_example_compiles_and_exports_symbols(
    filename: str, expected_symbols: tuple[str, ...], tmp_path: Path
) -> None:
    path = EXAMPLES_DIR / filename
    assert path.is_file(), f"Missing example file: {path}"
    cfile = tmp_path / f"{path.stem}.pyc"
    compiled = py_compile.compile(str(path), cfile=str(cfile), doraise=True)
    assert compiled == str(cfile) and cfile.is_file()

    mod_name = f"_example_smoke_{path.stem}"
    previous = sys.modules.pop(mod_name, None)
    try:
        mod = _load_module_from_path(mod_name, path)
        for sym in expected_symbols:
            assert hasattr(mod, sym), f"{filename} missing expected symbol {sym!r}"
            assert callable(getattr(mod, sym)), f"{filename}.{sym} is not callable"
    finally:
        sys.modules.pop(mod_name, None)
        if previous is not None:
            sys.modules[mod_name] = previous


def test_propofol_flagship_lightweight_builders() -> None:
    """Verify flagship pure constructors without invoking main() (which writes paper artifacts)."""
    path = EXAMPLES_DIR / "propofol_multiscale_flagship.py"
    mod_name = "_example_smoke_propofol_flagship_builders"
    previous = sys.modules.pop(mod_name, None)
    try:
        mod = _load_module_from_path(mod_name, path)
        pk = mod.schnider1998_pk_params()
        rate_mat = np.asarray(pk.rate_matrix_per_s, dtype=np.float64)
        volumes = np.asarray(pk.volumes_L, dtype=np.float64)
        assert rate_mat.shape == (3, 3)
        assert np.all(np.isfinite(rate_mat))
        assert float(pk.k_e0_per_s) > 0.0
        assert volumes.shape == (3,) and np.all(volumes > 0.0)

        channels = mod.build_thalamocortical_channels()
        assert tuple(ch.name for ch in channels) == ("na", "k", "ca_t", "hcn")
    finally:
        sys.modules.pop(mod_name, None)
        if previous is not None:
            sys.modules[mod_name] = previous


@pytest.mark.parametrize(
    ("filename", "expected_markers"),
    FAST_UNREFERENCED_EXAMPLES,
    ids=[name for name, _ in FAST_UNREFERENCED_EXAMPLES],
)
def test_fast_unreferenced_example_executes(
    filename: str, expected_markers: tuple[str, ...], tmp_path: Path
) -> None:
    script = EXAMPLES_DIR / filename
    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        env=_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    for marker in expected_markers:
        assert marker in proc.stdout, f"Missing marker {marker!r} in stdout:\n{proc.stdout}"
