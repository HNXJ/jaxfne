"""sync_skills --check is honored: clean tree passes, --check+--update is refused."""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "sync_skills", REPO / "scripts" / "harness" / "sync_skills.py"
)
ss = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ss)


def test_check_passes_on_clean_tree(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["sync_skills.py", "--check"])
    assert ss.main() == 0


def test_check_and_update_are_mutually_exclusive(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["sync_skills.py", "--check", "--update"])
    with pytest.raises(SystemExit) as exc:
        ss.main()
    assert exc.value.code == 2
    assert "not allowed with argument" in capsys.readouterr().err


def _run(script, *args, cwd=None):
    import subprocess

    return subprocess.run(
        [sys.executable, str(REPO / "scripts" / script), *args],
        capture_output=True, text=True, cwd=cwd,
    )


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_memory_hygiene_flags_a_short_sha(tmp_path):
    f = tmp_path / "m.md"
    f.write_text("Evidence: run on 226a7952 failed.\n", encoding="utf-8")
    r = _run("harness/check_memory_hygiene.py", str(f))
    assert r.returncode == 1 and "short sha" in r.stdout


def test_memory_hygiene_scans_the_project_memory():
    mh = _load("mh", "harness/check_memory_hygiene.py")
    assert mh.PROJECT_MEMORY.is_file() and mh.PROJECT_MEMORY.name == "memory.md"


def test_release_validation_says_when_nothing_was_examined(tmp_path):
    ok = _run("release/validate_release_artifacts.py", "--version", "0",
              "--allow-missing-dist", cwd=tmp_path)
    assert ok.returncode == 0 and "NOT EXAMINED" in ok.stdout
    assert _run("release/validate_release_artifacts.py", "--version", "0",
                cwd=tmp_path).returncode == 1


def test_harness_integrity_names_the_absent_global_manifest(monkeypatch, capsys, tmp_path):
    hi = _load("hi", "harness/check_harness_integrity.py")
    monkeypatch.setattr(hi, "GLOBAL_MANIFEST", tmp_path / "absent.json")
    monkeypatch.setattr(sys, "argv", ["check_harness_integrity.py"])
    assert hi.main() == 0
    assert "global absent" in capsys.readouterr().out


def test_manifest_refresh_keeps_line_endings(tmp_path):
    crlf, lf = tmp_path / "crlf.json", tmp_path / "lf.json"
    crlf.write_bytes(b'{\r\n  "a": 1\r\n}\r\n')
    lf.write_bytes(b'{\n  "a": 1\n}\n')
    for p in (crlf, lf):
        ss.write_keep_eol(p, '{\n  "a": 2\n}\n')
    assert crlf.read_bytes() == b'{\r\n  "a": 2\r\n}\r\n'
    assert lf.read_bytes() == b'{\n  "a": 2\n}\n'


def test_operator_inventory_keeps_crlf(monkeypatch, tmp_path):
    inv = _load("inv", "generate_operator_inventory.py")
    out = tmp_path / "operator_inventory.md"
    out.write_bytes(b"old\r\n")
    monkeypatch.setattr(inv, "OUTPUT_PATH", out)
    monkeypatch.setattr(inv, "ROOT_DIR", tmp_path)
    inv.main()
    data = out.read_bytes()
    assert data.count(b"\n") > 10 and data.count(b"\n") == data.count(b"\r\n")


def test_operator_inventory_signature_is_python_version_independent():
    """Python 3.11 keeps ForwardRef and Union[...] reprs that 3.14 prints as X and A | B (release CI 46585946381)."""
    import typing

    import numpy as np

    inv = _load("inv", "generate_operator_inventory.py")

    def f(spikes, kept_window, state, n=0):
        return 0.0

    f.__annotations__ = {
        "spikes": typing.Union[np.ndarray, typing.ForwardRef("jax.Array")],
        "kept_window": typing.Union[tuple, list, None],
        "state": typing.ForwardRef("DynamicState"),
        "n": typing.ForwardRef("int"),
        "return": typing.Optional[typing.ForwardRef("jax.Array")],
    }
    assert inv._signature(f) == (
        "(spikes: numpy.ndarray | jax.Array, kept_window: tuple | list | None, state: DynamicState, n: int = 0)"
        " -> jax.Array | None"
    )


def test_operator_inventory_signature_recurses_into_nested_generics():
    """Nested generics normalize ForwardRef, Optional/Union, and typing aliases identically across Python versions."""
    import collections.abc
    import typing

    inv = _load("inv", "generate_operator_inventory.py")

    def f(mapping, states, dims, arrays):
        return None

    f.__annotations__ = {
        "mapping": dict[str, typing.Optional[int]],
        "states": list[typing.ForwardRef("DynamicState")],
        "dims": tuple[typing.ForwardRef("int"), ...],
        "arrays": typing.Dict[str, typing.Optional[typing.ForwardRef("jax.Array")]],
        "return": typing.Callable[[int, typing.ForwardRef("State")], typing.Optional[typing.ForwardRef("jax.Array")]],
    }
    expected = (
        "(mapping: dict[str, int | None], states: list[DynamicState], dims: tuple[int, ...], "
        "arrays: dict[str, jax.Array | None]) -> collections.abc.Callable[[int, State], jax.Array | None]"
    )
    assert inv._signature(f) == expected

    f.__annotations__["return"] = collections.abc.Callable[
        [int, typing.ForwardRef("State")], typing.Optional[typing.ForwardRef("jax.Array")]
    ]
    assert inv._signature(f) == expected
    assert inv._ann(typing.Callable[..., typing.Optional[int]]) == "collections.abc.Callable[..., int | None]"
    assert inv._ann(typing.Annotated[typing.Optional[typing.ForwardRef("State")], "meta"]) == "Annotated[State | None, 'meta']"


def test_operator_inventory_is_current():
    """The published inventory equals a fresh render of jaxfne.__all__ (stale at 190 of 209 exports, 2026-11-30)."""
    inv = _load("inv", "generate_operator_inventory.py")
    on_disk = inv.OUTPUT_PATH.read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
    assert on_disk == "\n".join(inv.build_lines()) + "\n", "run scripts/generate_operator_inventory.py"


def _audit_skill_pack(skills_dir: pathlib.Path) -> list[str]:
    """Return violations for workflow routing, core grammar parity, and stale 0.4.25 literals."""
    issues: list[str] = []
    skill_files = sorted(skills_dir.glob("*/SKILL.md"))
    active_names = [p.parent.name for p in skill_files]
    wf = (skills_dir / "jaxfne-workflow" / "SKILL.md").read_text(encoding="utf-8")
    for name in active_names:
        if name not in wf:
            issues.append(f"jaxfne-workflow omits active skill {name}")
    core = (skills_dir / "jaxfne-core" / "SKILL.md").read_text(encoding="utf-8")
    if "CircuitSpec -> construct -> Model -> simulate -> Signals" not in core:
        issues.append("jaxfne-core missing canonical execution grammar")
    for p in skill_files:
        txt = p.read_text(encoding="utf-8")
        if "0.4.25" in txt:
            issues.append(f"{p.parent.name} contains stale 0.4.25 release literal")
    return issues


def test_canonical_skills_routing_grammar_and_no_stale_literals(tmp_path):
    skills_dir = REPO / "artifacts" / "control" / "skills"
    assert _audit_skill_pack(skills_dir) == []

    # Planted-defect negative control: missing route, wrong grammar, stale literal must be caught.
    bad_dir = tmp_path / "skills"
    for src in skills_dir.glob("*/SKILL.md"):
        dst = bad_dir / src.parent.name / "SKILL.md"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    (bad_dir / "jaxfne-workflow" / "SKILL.md").write_text("# empty\n", encoding="utf-8")
    (bad_dir / "jaxfne-core" / "SKILL.md").write_text("TFNE -> JDNA -> Model\n", encoding="utf-8")
    (bad_dir / "jaxfne-release" / "SKILL.md").write_text("from 0.4.25 on\n", encoding="utf-8")
    bad = _audit_skill_pack(bad_dir)
    assert any("jaxfne-workflow omits active skill" in m for m in bad)
    assert any("missing canonical execution grammar" in m for m in bad)
    assert any("stale 0.4.25 release literal" in m for m in bad)


_CONSUMER_SKILLS = (
    "jaxfne-model",
    "jaxfne-network",
    "jaxfne-state",
    "jaxfne-plasticity",
    "jaxfne-fields",
    "jaxfne-simulate",
    "jaxfne-inspect",
    "jaxfne-verify",
)
_FORBIDDEN_CONSUMER_PATTERNS = (
    "artifacts/",
    "scripts/",
    "docs/",
    "AGENTS.md",
    "fact_stack.md",
    "Gate 0",
    "review_packet_template",
    "capability_inventory",
)


def _find_consumer_skill_repo_leaks(text: str) -> list[str]:
    """Return any repo-checkout-only paths or prerequisites found in consumer skill text."""
    return [pat for pat in _FORBIDDEN_CONSUMER_PATTERNS if pat in text]


def test_consumer_skills_have_no_repo_checkout_prerequisites():
    """All 8 consumer skills and jaxfne-core Consumer mode must work from an installed wheel alone."""
    skills_dir = REPO / "artifacts" / "control" / "skills"
    for name in _CONSUMER_SKILLS:
        txt = (skills_dir / name / "SKILL.md").read_text(encoding="utf-8")
        leaks = _find_consumer_skill_repo_leaks(txt)
        assert not leaks, f"consumer skill {name} references repo-only paths/prerequisites: {leaks}"

    core_txt = (skills_dir / "jaxfne-core" / "SKILL.md").read_text(encoding="utf-8")
    consumer_lines = [ln for ln in core_txt.splitlines() if "Consumer mode" in ln]
    assert consumer_lines, "jaxfne-core/SKILL.md must declare a Consumer mode authority line"
    for ln in consumer_lines:
        assert "docs/" not in ln and "scripts/" not in ln and "AGENTS.md" not in ln, (
            f"jaxfne-core Consumer mode leaks repo path: {ln}"
        )

    # Known-positive counterexample proves the leak detector is non-vacuous.
    sample = "Read artifacts/AGENTS.md and docs/theory/doctrine/rbs_rbd_hdp.md after Gate 0."
    assert set(_find_consumer_skill_repo_leaks(sample)) >= {"artifacts/", "docs/", "AGENTS.md", "Gate 0"}
