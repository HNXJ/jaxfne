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


def _skill(folder: Path, name: str, with_file: bool = True) -> None:
    (folder / name).mkdir(parents=True)
    if with_file:
        (folder / name / "SKILL.md").write_text(f"# {name}\n", encoding="utf-8")


def test_wheel_layout_lists_and_reads_skills_and_skips_folders_without_skill_file(tmp_path, monkeypatch):
    from jaxfne import public_surface

    _skill(tmp_path / "jaxfne" / "_skills", "alpha")
    _skill(tmp_path / "jaxfne" / "_skills", "beta")
    _skill(tmp_path / "jaxfne" / "_skills", "empty", with_file=False)
    monkeypatch.setattr(public_surface, "__file__", str(tmp_path / "jaxfne" / "public_surface.py"))
    assert list_bundled_skills() == ("alpha", "beta")
    assert read_bundled_skill("beta") == "# beta\n"
    with pytest.raises(FileNotFoundError):
        read_bundled_skill("empty")


def test_pyproject_without_hatch_tables_lists_no_skills(tmp_path, monkeypatch):
    from jaxfne import public_surface

    _skill(tmp_path / "artifacts" / "control" / "skills", "alpha")
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "other"\n', encoding="utf-8")
    monkeypatch.setattr(public_surface, "__file__", str(tmp_path / "jaxfne" / "public_surface.py"))
    assert list_bundled_skills() == ()
