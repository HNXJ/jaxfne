"""A source checkout lists and reads the same consumer skills the wheel bundles."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from jaxfne.public_surface import list_bundled_skills, read_bundled_skill

ROOT = Path(__file__).resolve().parents[1]


def _wheel_skills() -> list[str]:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    force = pyproject["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"]
    return sorted(Path(dest).name for dest in force.values() if dest.startswith("jaxfne/_skills/"))


def test_checkout_lists_exactly_the_wheel_skills():
    wheel = _wheel_skills()
    assert len(wheel) >= 10
    folders = {p.name for p in (ROOT / "artifacts" / "control" / "skills").iterdir() if p.is_dir()}
    # Control: the checkout holds more folders than the wheel, so the filter is not vacuous.
    assert folders - set(wheel)
    assert list(list_bundled_skills()) == wheel


def test_checkout_reads_a_bundled_skill_and_refuses_a_folder_the_wheel_leaves_out():
    assert read_bundled_skill("jaxfne-workflow").strip()
    with pytest.raises(FileNotFoundError):
        read_bundled_skill("vocabulary-audit")
    with pytest.raises(ValueError):
        read_bundled_skill("../x")
