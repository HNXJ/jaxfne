"""Unit tests for installed-wheel consumer isolation checks (R3)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "verify_wheel_consumer_workflows",
    REPO / "scripts" / "verify_wheel_consumer_workflows.py",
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
