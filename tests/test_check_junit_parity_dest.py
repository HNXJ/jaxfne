"""Destination handling for the CI JUnit download in scripts/check_junit_parity.py.

`gh run download` refuses to overwrite, so downloading every SHA into one
shared directory makes a rerun on a new SHA fail with "file exists". The
destination must be keyed by SHA (two SHAs never mix) and cleared for a
same-SHA rerun. No `gh` or network here: `_gh` is stubbed with a fake that
mimics the real refusal.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import scripts.check_junit_parity as parity

OLD_SHA = "a0" * 20  # 40 hex chars, like a real SHA
NEW_SHA = "b1" * 20
FRESH_PAYLOAD = "fresh evidence for this SHA"
STALE_PAYLOAD = "stale evidence from an earlier run"


class _Result:
    """Minimal stand-in for subprocess.CompletedProcess."""

    def __init__(self, returncode=0, stdout="", stderr=""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def _fake_gh(payload):
    """Mimic `gh`: list answers a run id; download refuses into a non-empty dir."""

    def _gh(*args):
        if args[:2] == ("run", "list"):
            return _Result(0, stdout="12345\n", stderr="")
        assert args[:2] == ("run", "download"), args[:2]
        dest = Path(args[args.index("--dir") + 1])
        existing = [p for p in dest.rglob("*") if p.is_file()] if dest.exists() else []
        if existing:
            return _Result(1, stdout="", stderr=f"file exists: {existing[0].name}")
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "pytest-results-3.11.xml").write_text(payload, encoding="utf-8")
        return _Result(0, stdout="", stderr="")

    return _gh


def test_rerun_on_new_sha_ignores_old_sha_files(tmp_path, monkeypatch):
    """A stale old-SHA file must not fail, nor leak into, a new-SHA run."""
    dest = tmp_path / "ci-junit"
    stale = dest / OLD_SHA / "pytest-results-3.11.xml"
    stale.parent.mkdir(parents=True)
    stale.write_text(STALE_PAYLOAD, encoding="utf-8")

    monkeypatch.setattr(parity, "_gh", _fake_gh(FRESH_PAYLOAD))
    found = parity.fetch_ci_junit(NEW_SHA, dest)

    assert [p.name for p in found] == ["pytest-results-3.11.xml"]
    assert all(OLD_SHA not in str(p) for p in found)
    assert (dest / NEW_SHA / "pytest-results-3.11.xml").read_text(encoding="utf-8") == (
        FRESH_PAYLOAD
    )


def test_rerun_on_same_sha_replaces_stale_files(tmp_path, monkeypatch):
    """A same-SHA rerun clears this SHA's directory before downloading."""
    dest = tmp_path / "ci-junit"
    stale = dest / NEW_SHA / "pytest-results-3.11.xml"
    stale.parent.mkdir(parents=True)
    stale.write_text(STALE_PAYLOAD, encoding="utf-8")

    monkeypatch.setattr(parity, "_gh", _fake_gh(FRESH_PAYLOAD))
    found = parity.fetch_ci_junit(NEW_SHA, dest)

    assert [p.name for p in found] == ["pytest-results-3.11.xml"]
    assert all(NEW_SHA in str(p) for p in found)
    assert found[0].read_text(encoding="utf-8") == FRESH_PAYLOAD


@pytest.mark.parametrize("bad_sha", ["", "..", "../" + "a0" * 19, "a0" * 4])
def test_non_sha_is_refused_before_clearing(tmp_path, monkeypatch, bad_sha):
    """An empty or path-like sha would make the cleared target dest itself or escape it."""
    dest = tmp_path / "ci-junit"
    keep = dest / OLD_SHA / "pytest-results-3.11.xml"
    keep.parent.mkdir(parents=True)
    keep.write_text(STALE_PAYLOAD, encoding="utf-8")

    monkeypatch.setattr(parity, "_gh", _fake_gh(FRESH_PAYLOAD))
    with pytest.raises(SystemExit, match="not a full commit SHA"):
        parity.fetch_ci_junit(bad_sha, dest)
    assert keep.read_text(encoding="utf-8") == STALE_PAYLOAD


def _write_minimal_rc(att: Path) -> None:
    att.mkdir(parents=True, exist_ok=True)
    xml = '<?xml version="1.0" ?><testsuites><testsuite><testcase classname="a" name="t1"/></testsuite></testsuites>'
    for name in parity.RC_JUNIT:
        (att / name).write_text(xml, encoding="utf-8")


def test_main_refuses_empty_ci_junit_flag_without_falling_back_to_fetch(tmp_path, monkeypatch):
    att = tmp_path / "att"
    _write_minimal_rc(att)
    monkeypatch.setattr(parity, "ATTESTATIONS", att)
    monkeypatch.setattr(
        parity,
        "fetch_ci_junit",
        lambda *a, **k: pytest.fail("fetch_ci_junit must not be called when --ci-junit is passed empty"),
    )
    with pytest.raises(SystemExit):
        parity.main(["--ci-junit", "--sha", NEW_SHA, "--out", str(tmp_path / "out.json")])


@pytest.mark.parametrize("bad_sha", ["not-hex!", "zzzzzzz", "abc", "../" + "a" * 37])
def test_main_refuses_non_hex_sha(tmp_path, monkeypatch, bad_sha):
    att = tmp_path / "att"
    _write_minimal_rc(att)
    monkeypatch.setattr(parity, "ATTESTATIONS", att)
    ci = tmp_path / "ci.xml"
    ci.write_text(
        '<?xml version="1.0" ?><testsuites><testsuite><testcase classname="a" name="t1"/></testsuite></testsuites>',
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="sha|SHA"):
        parity.main(["--ci-junit", str(ci), "--sha", bad_sha, "--out", str(tmp_path / "out.json")])


def test_main_keys_reports_by_unique_path(tmp_path, monkeypatch):
    import json

    att = tmp_path / "att"
    _write_minimal_rc(att)
    monkeypatch.setattr(parity, "ATTESTATIONS", att)
    xml = '<?xml version="1.0" ?><testsuites><testsuite><testcase classname="a" name="t1"/></testsuite></testsuites>'
    ci1 = tmp_path / "d1" / "ci.xml"
    ci2 = tmp_path / "d2" / "ci.xml"
    ci1.parent.mkdir()
    ci2.parent.mkdir()
    ci1.write_text(xml, encoding="utf-8")
    ci2.write_text(xml, encoding="utf-8")
    out = tmp_path / "out.json"
    assert parity.main(["--ci-junit", str(ci1), str(ci2), "--sha", NEW_SHA, "--out", str(out)]) == 0
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert set(doc["comparisons"]) == {str(ci1), str(ci2)}


def test_main_refuses_zero_count_comparison(tmp_path, monkeypatch):
    att = tmp_path / "att"
    _write_minimal_rc(att)
    monkeypatch.setattr(parity, "ATTESTATIONS", att)
    ci = tmp_path / "ci.xml"
    ci.write_text(
        '<?xml version="1.0" ?><testsuites><testsuite><testcase classname="a" name="t1"/></testsuite></testsuites>',
        encoding="utf-8",
    )
    monkeypatch.setattr(
        parity,
        "compare",
        lambda *a, **k: {
            "rc_count": 0,
            "ci_count": 1,
            "rc_only": [],
            "ci_only": [],
            "outcome_differences": [],
            "unjustified_differences": [],
            "failures_or_errors": [],
            "pass": True,
        },
    )
    with pytest.raises(SystemExit, match="[Ee]mpty"):
        parity.main(["--ci-junit", str(ci), "--sha", NEW_SHA, "--out", str(tmp_path / "out.json")])
