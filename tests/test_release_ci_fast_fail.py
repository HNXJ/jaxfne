"""Guards for fail-fast checks in `.github/workflows/release_ci.yml`."""

from __future__ import annotations

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "release_ci.yml"

EXPECTED_FAST_SCRIPTS = (
    "PYTHONPATH=. python scripts/check_record_integrity.py --check",
    "PYTHONPATH=. python scripts/build_dashboard_data.py --check",
    "PYTHONPATH=. python scripts/generate_replications_page.py --check",
    "PYTHONPATH=. python scripts/generate_gallery.py --check",
    "PYTHONPATH=. python scripts/sync_release_metadata.py",
)

EXPECTED_FAST_TEST_FILES = (
    "tests/test_public_docs_hygiene.py",
    "tests/test_generate_gallery.py",
    "tests/test_docs_version_alignment.py",
    "tests/test_docs_version_currency.py",
    "tests/test_generate_errors_index.py",
    "tests/test_script_repo_root_guard.py",
    "tests/test_artifacts_tree_degree.py",
)


def _load_workflow() -> dict:
    text = WORKFLOW_PATH.read_text(encoding="utf-8")
    doc = yaml.safe_load(text)
    assert isinstance(doc, dict), "release_ci.yml did not parse as a YAML mapping"
    return doc


def _step_commands(job: dict) -> list[str]:
    return [str(step.get("run", "")) for step in job.get("steps", []) if "run" in step]


def test_release_ci_yaml_valid_and_has_required_jobs() -> None:
    doc = _load_workflow()
    jobs = doc.get("jobs", {})
    assert isinstance(jobs, dict)
    for required in ("static-docs", "release-test", "paper-lanes", "release-build", "publication", "release-gate"):
        assert required in jobs, f"missing required job {required!r}"


def test_static_docs_includes_fast_fail_scripts() -> None:
    jobs = _load_workflow()["jobs"]
    commands = "\n".join(_step_commands(jobs["static-docs"]))
    for expected in EXPECTED_FAST_SCRIPTS:
        assert expected in commands, f"static-docs missing fast-fail script: {expected!r}"


def test_static_docs_includes_fast_fail_pytest_step() -> None:
    jobs = _load_workflow()["jobs"]
    pytest_cmds = [
        cmd
        for cmd in _step_commands(jobs["static-docs"])
        if "python -m pytest" in cmd and "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1" in cmd
    ]
    assert len(pytest_cmds) == 1, f"expected one fast-fail pytest step in static-docs, found {len(pytest_cmds)}"
    cmd = pytest_cmds[0]
    assert "PYTHONPATH=." in cmd
    assert "-q --tb=short" in cmd
    for test_file in EXPECTED_FAST_TEST_FILES:
        assert test_file in cmd, f"static-docs fast pytest step missing {test_file!r}"


def test_release_jobs_remain_intact() -> None:
    jobs = _load_workflow()["jobs"]

    release_test = jobs["release-test"]
    assert release_test["strategy"]["fail-fast"] is False
    assert release_test["strategy"]["matrix"]["python-version"] == ["3.11", "3.15"]
    rt_cmds = _step_commands(release_test)
    assert any("python -m pytest" in cmd and " -m " not in cmd.split("pytest", 1)[1] and "--ignore" not in cmd for cmd in rt_cmds)
    assert any("scripts/run_test_gate.py examples" in cmd for cmd in rt_cmds)

    release_build = jobs["release-build"]
    assert release_build["needs"] == ["static-docs", "release-test"]
    rb_cmds = _step_commands(release_build)
    assert any("python -m build" in cmd for cmd in rb_cmds)
    assert any("scripts/build_release_manifest.py" in cmd for cmd in rb_cmds)
    assert any("python -m twine check" in cmd for cmd in rb_cmds)
    assert any("scripts/run_test_gate.py wheel-smoke" in cmd for cmd in rb_cmds)

    release_gate = jobs["release-gate"]
    assert release_gate["if"] == "always()"
    assert set(release_gate["needs"]) == {"static-docs", "release-test", "paper-lanes", "release-build", "publication"}
    rg_cmds = "\n".join(_step_commands(release_gate))
    assert '[ "$r" = success ] || exit 1' in rg_cmds
