"""Unit tests for installed-wheel consumer isolation checks (R3)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "verify_wheel_consumer_workflows",
    REPO / "tests" / "verify_wheel_consumer_workflows.py",
)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def test_isolation_accepts_clean_site_packages_and_clean_cwd(tmp_path):
    clean_cwd = tmp_path / "clean_cwd"
    clean_cwd.mkdir()
    fake_pkg = tmp_path / "venv" / "lib" / "python3.14" / "site-packages" / "jaxfne" / "__init__.py"
    fake_pkg.parent.mkdir(parents=True)
    fake_pkg.write_text("", encoding="utf-8")

    info = mod.check_distribution_isolation(
        jaxfne_file=fake_pkg,
        require_site_packages=True,
        forbid_repo_root=REPO,
        cwd=clean_cwd,
        pythonpath="",
        sys_path=[str(fake_pkg.parent.parent)],
    )
    assert info["site_packages_verified"] is True


def test_isolation_refuses_repo_checkout_or_pythonpath(tmp_path):
    clean_cwd = tmp_path / "clean_cwd"
    clean_cwd.mkdir()
    fake_pkg = tmp_path / "venv" / "lib" / "python3.14" / "site-packages" / "jaxfne" / "__init__.py"
    fake_pkg.parent.mkdir(parents=True)
    fake_pkg.write_text("", encoding="utf-8")

    with pytest.raises(RuntimeError, match="PYTHONPATH"):
        mod.check_distribution_isolation(
            jaxfne_file=fake_pkg,
            cwd=clean_cwd,
            pythonpath=str(REPO),
        )

    with pytest.raises(RuntimeError, match="forbidden repo"):
        mod.check_distribution_isolation(
            jaxfne_file=REPO / "jaxfne" / "__init__.py",
            require_site_packages=False,
            forbid_repo_root=REPO,
            cwd=clean_cwd,
            pythonpath="",
            sys_path=[],
        )

    with pytest.raises(RuntimeError, match="repo checkout"):
        mod.check_distribution_isolation(
            jaxfne_file=fake_pkg,
            cwd=REPO,
            pythonpath="",
            sys_path=[],
        )


def test_install_profile_diagnostics_base_and_viz():
    base_diag = {
        "entries": [
            {"name": "Model", "available": True, "optional_extra": None},
            {"name": "plot_raster", "available": False, "optional_extra": "viz"},
            {"name": "plot_spectrolaminar_suite", "available": False, "optional_extra": "viz"},
            {"name": "plot_stdp_adaptation_suite", "available": False, "optional_extra": "viz"},
            {"name": "vis", "available": False, "optional_extra": "viz"},
            {"name": "activity_trace_suite", "available": False, "optional_extra": "viz"},
            {"name": "spectrolaminar_suite_3panel", "available": False, "optional_extra": "viz"},
            {"name": "visualize_laminar_column_3d", "available": False, "optional_extra": "viz"},
        ],
        "unavailable_optional_exports": [
            {"name": "plot_raster", "tier": "CANONICAL", "extra": "viz", "error": "No module named 'matplotlib'"},
            {"name": "plot_spectrolaminar_suite", "tier": "CANONICAL", "extra": "viz", "error": "No module named 'matplotlib'"},
            {"name": "plot_stdp_adaptation_suite", "tier": "ADVANCED", "extra": "viz", "error": "No module named 'matplotlib'"},
            {"name": "vis", "tier": "CANONICAL", "extra": "viz", "error": "No module named 'matplotlib'"},
            {"name": "activity_trace_suite", "tier": "ADVANCED", "extra": "viz", "error": "No module named 'matplotlib'"},
            {"name": "spectrolaminar_suite_3panel", "tier": "ADVANCED", "extra": "viz", "error": "No module named 'matplotlib'"},
            {"name": "visualize_laminar_column_3d", "tier": "ADVANCED", "extra": "viz", "error": "No module named 'matplotlib'"},
        ],
        "skipped_optional_modules": [
            {"module": "jaxfne.vis.tutorial_panels", "extra": "viz", "error": "No module named 'matplotlib'"}
        ],
        "availability": {"base_ready": True, "viz_available": False, "available_count": 1, "unavailable_count": 7},
    }
    assert mod.check_install_profile_diagnostics(base_diag, install_profile="auto", matplotlib_present=False) == "base"
    assert mod.check_install_profile_diagnostics(base_diag, install_profile="base", matplotlib_present=False) == "base"
    with pytest.raises(AssertionError, match="viz profile requires matplotlib"):
        mod.check_install_profile_diagnostics(base_diag, install_profile="viz", matplotlib_present=False)

    viz_diag = {
        "entries": [
            {"name": "Model", "available": True, "optional_extra": None},
            {"name": "plot_raster", "available": True, "optional_extra": "viz"},
        ],
        "unavailable_optional_exports": [],
        "skipped_optional_modules": [],
        "availability": {"base_ready": True, "viz_available": True, "available_count": 2, "unavailable_count": 0},
    }
    assert mod.check_install_profile_diagnostics(viz_diag, install_profile="auto", matplotlib_present=True) == "viz"
    assert mod.check_install_profile_diagnostics(viz_diag, install_profile="viz", matplotlib_present=True) == "viz"
    with pytest.raises(AssertionError, match="base profile requires matplotlib to be absent"):
        mod.check_install_profile_diagnostics(viz_diag, install_profile="base", matplotlib_present=True)
