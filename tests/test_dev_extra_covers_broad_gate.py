"""The dev extra installs what the broad gate's scripts import.

The local broad gate runs in an environment with ``.[dev,viz,jaxley,jnwb]`` and runs
``scripts/check_docs_orphans.py``; that script imports ``yaml``, so the dev extra must carry PyYAML.
"""

import pathlib
import re
import tomllib

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

REPO = pathlib.Path(__file__).resolve().parents[1]


def _requirement_names(specs):
    return {re.split(r"[<>=!~;\[ ]", spec, maxsplit=1)[0].strip().lower() for spec in specs}


def test_dev_extra_carries_pyyaml_for_check_docs_orphans():
    script = (REPO / "scripts" / "check_docs_orphans.py").read_text(encoding="utf-8")
    assert re.search(r"^import yaml$", script, re.MULTILINE), "precondition: the script imports yaml"
    extras = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "optional-dependencies"
    ]
    assert "pyyaml" in _requirement_names(extras["dev"])


def test_dev_extra_carries_filelock_for_the_compilation_cache_tests():
    helper = (REPO / "jaxfne" / "compilation_cache.py").read_text(encoding="utf-8")
    assert "filelock" in helper, "precondition: the cache helper needs filelock"
    extras = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "optional-dependencies"
    ]
    assert "filelock" in _requirement_names(extras["dev"])


def _missing_from_lock(specs, lock_text):
    """Requirements of the hosted publication job (Python 3.11, Linux) that the lock does not pin to an allowed version."""
    pins = dict(line.split("==", 1) for line in lock_text.splitlines() if line and not line.startswith("#"))
    pins = {canonicalize_name(name): version for name, version in pins.items()}
    env = {"python_version": "3.11", "python_full_version": "3.11.0", "sys_platform": "linux", "platform_system": "Linux"}
    out = []
    for req in map(Requirement, specs):
        if req.marker is not None and not req.marker.evaluate(env):
            continue
        version = pins.get(canonicalize_name(req.name))
        if version is None or not req.specifier.contains(version, prereleases=True):
            out.append(str(req))
    return out


def test_the_figure_lock_covers_what_the_publication_job_installs():
    """The job compares every installed package with the lock, and it does not run on a pull request.

    Only direct requirements are checked here; a change in what they install in turn still shows on main first.
    """
    workflow = (REPO / ".github" / "workflows" / "release_ci.yml").read_text(encoding="utf-8")
    line = re.search(r'pip install -c \.github/figure_env_lock\.txt -e "\.\[([a-z,]+)\]"', workflow)
    assert line, "precondition: the publication job installs under the lock"
    project = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    specs = list(project["dependencies"])
    for extra in line.group(1).split(","):
        specs += project["optional-dependencies"][extra]
    lock = (REPO / ".github" / "figure_env_lock.txt").read_text(encoding="utf-8")
    assert _missing_from_lock(specs, lock) == []
    without = "\n".join(row for row in lock.splitlines() if not row.startswith("filelock=="))
    assert [Requirement(spec).name for spec in _missing_from_lock(specs, without)] == ["filelock"]
    assert _missing_from_lock(["ruff==0.0.1"], lock) == ["ruff==0.0.1"]


def test_viz_extra_carries_markdown_for_reportlab_manuscript():
    script = (REPO / "scripts" / "build_manuscript.py").read_text(encoding="utf-8")
    assert re.search(r"^\s+import markdown$", script, re.MULTILINE), "precondition: the build imports markdown"
    extras = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "optional-dependencies"
    ]
    assert {"reportlab", "markdown"} <= _requirement_names(extras["viz"])
