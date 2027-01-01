"""Tests for scripts/audit_doc_code_integrity.py recursive traversal & planted errors."""

from __future__ import annotations

import sys
from pathlib import Path
from scripts.audit_doc_code_integrity import check_fences, check_skill_refs  # noqa: E402
from scripts.report_hygiene_check import REPO_ROOT, is_excluded, scan_file
import os
import subprocess
import locale
import scripts.harness.audit_public_private_boundary as boundary
import pytest
import jaxfne.vis.evidence_manifest as em
import pathlib
from scripts.harness import check_agent_refs
import json
from scripts.internal.publication.pec_protocol import (
    PEC_CONSOLIDATION_RECEIPT_PATH,
    load_pec_spec,
    load_publication_evidence_index,
    panel_ids,
    validate_pec_spec,
    validate_publication_evidence_index,
    write_pec_consolidation_receipt,
)
from test_notebook_execution_suite import RELEASE_FACING_NOTEBOOKS

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))



def test_live_docs_and_skills_pass_recursively():
    stats: dict[str, int] = {}
    violations = check_fences(stats=stats) + check_skill_refs()
    assert violations == [], f"Unexpected doc/skill violations: {violations}"
    # Must traverse nested guides and tutorials (>20 files total, not just top-level)
    assert stats["files_scanned"] >= 25
    assert stats["fences_checked"] >= 50


def test_planted_missing_symbol_in_nested_guide_fails(tmp_path):
    guide = tmp_path / "docs" / "guides" / "state" / "nested_planted.md"
    guide.parent.mkdir(parents=True)
    (tmp_path / "docs" / "tutorials").mkdir(parents=True)
    guide.write_text(
        "# Nested guide\n\n```python\nimport jaxfne as jtfne\njtfne.nonexistent_planted_symbol_xyz()\n```\n",
        encoding="utf-8",
    )
    violations = check_fences(root=tmp_path)
    assert any(
        v["kind"] == "missing-symbol"
        and v["file"] == "docs/guides/state/nested_planted.md"
        and v["text"] == "nonexistent_planted_symbol_xyz"
        for v in violations
    ), f"Planted nested guide error was not detected: {violations}"


def test_planted_unparsed_fence_in_nested_tutorial_fails(tmp_path):
    tut = tmp_path / "docs" / "tutorials" / "construct" / "nested_planted.md"
    tut.parent.mkdir(parents=True)
    (tmp_path / "docs" / "guides").mkdir(parents=True)
    tut.write_text(
        "# Nested tutorial\n\n```python\ndef broken_syntax(:\n    pass\n```\n",
        encoding="utf-8",
    )
    violations = check_fences(root=tmp_path)
    assert any(
        v["kind"] == "unparsed-fence" and v["file"] == "docs/tutorials/construct/nested_planted.md"
        for v in violations
    ), f"Planted nested tutorial syntax error was not detected: {violations}"


# --- Consolidated from tests/test_report_hygiene_registry.py ---



def test_record_hash_registry_excluded():
    registry = REPO_ROOT / "scripts" / "record_hashes.json"
    assert scan_file(registry), "fixture must hold a pattern the gate forbids"
    assert is_excluded(registry)


# --- Consolidated from tests/test_audit_docs_pages_encoding.py ---


_AUDIT_DOCS_PAGES_ENCODING__ROOT = Path(__file__).resolve().parents[1]


def test_audit_docs_pages_reads_utf8_under_legacy_locale():
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONIOENCODING", "PYTHONUTF8")}
    env["PYTHONUTF8"] = "0"
    run = subprocess.run(
        [sys.executable, "scripts/harness/audit_81_docs_pages.py"],
        cwd=_AUDIT_DOCS_PAGES_ENCODING__ROOT, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    assert "UnicodeDecodeError" not in run.stderr, run.stderr[-500:]
    assert "AUDIT RESULT: PASS" in run.stdout, run.stdout[-500:]


# --- Consolidated from tests/test_audit_public_private_boundary.py ---




def test_audit_public_docs_reads_utf8_under_non_utf8_locale(tmp_path, monkeypatch):
    """A UTF-8 docs page must audit cleanly even when the locale is not UTF-8."""
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "page.md").write_bytes("curly quote: \u201d\n".encode("utf-8"))
    (tmp_path / "mkdocs.yml").write_text("nav:\n  - Home: page.md\n", encoding="utf-8")
    monkeypatch.setattr(boundary, "ROOT", tmp_path)
    monkeypatch.setattr("locale.getpreferredencoding", lambda *a, **k: "cp1252")
    if hasattr(locale, "getencoding"):
        monkeypatch.setattr("locale.getencoding", lambda *a, **k: "cp1252")
    assert boundary.audit_public_docs() == []


# --- Consolidated from tests/test_evidence_manifest_sources.py ---




def _output(tmp_path, monkeypatch):
    monkeypatch.setattr(em, "repo_root", lambda: tmp_path)
    out = tmp_path / "fig.png"
    out.write_bytes(b"fake-png")
    return out


def test_missing_source_raises_naming_it(tmp_path, monkeypatch):
    out = _output(tmp_path, monkeypatch)
    with pytest.raises(FileNotFoundError, match="no-such-source"):
        em.save_figure_manifest(
            figure_id="t",
            title="t",
            output_path=out,
            source_files=["docs/no-such-source.json"],
        )


def test_existing_source_passes(tmp_path, monkeypatch):
    out = _output(tmp_path, monkeypatch)
    (tmp_path / "checklist.json").write_text("{}", encoding="utf-8")
    manifest = em.save_figure_manifest(
        figure_id="t",
        title="t",
        output_path=out,
        source_files=["checklist.json"],
    )
    assert manifest["source_files"] == ["checklist.json"]


# --- Consolidated from tests/test_audit_results_draft_no_write.py ---


_AUDIT_RESULTS_DRAFT_NO_WRITE__REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = _AUDIT_RESULTS_DRAFT_NO_WRITE__REPO_ROOT / "scripts" / "audit_results_draft.py"
RECEIPT = _AUDIT_RESULTS_DRAFT_NO_WRITE__REPO_ROOT / "artifacts" / "publication" / "results_reconstruction" / "results_audit_receipt.json"


def test_default_run_does_not_rewrite_receipt():
    assert RECEIPT.exists(), "precondition: the committed receipt must exist"
    before = RECEIPT.read_bytes()
    env = {k: v for k, v in os.environ.items() if k != "PYTHONIOENCODING"}
    proc = subprocess.run(
        [sys.executable, str(SCRIPT)],
        cwd=_AUDIT_RESULTS_DRAFT_NO_WRITE__REPO_ROOT, env=env, capture_output=True, text=True,
        encoding="utf-8", errors="replace", check=False,
    )
    assert proc.returncode == 0, proc.stdout[-500:] + proc.stderr[-500:]
    assert "0 failures" in proc.stdout, proc.stdout[-500:]
    assert RECEIPT.read_bytes() == before, "the audit rewrote the write-once receipt"


# --- Consolidated from tests/test_check_agent_refs.py ---


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "harness"))



def _repo(tmp_path: Path, doc: str) -> Path:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / ".gitignore").write_text("artifacts/_temp/\n", encoding="utf-8")
    (tmp_path / "artifacts" / "_temp").mkdir(parents=True)
    (tmp_path / "artifacts" / "_temp" / "CURRENT_TASK.md").write_text("mode: CODE\n", encoding="utf-8")
    (tmp_path / "artifacts" / "tracked.md").write_text("x\n", encoding="utf-8")
    (tmp_path / "artifacts" / "AGENTS.md").write_text(doc, encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "add", "artifacts/tracked.md", ".gitignore"], check=True)
    return tmp_path


def test_a_gitignored_path_on_disk_is_a_broken_reference(tmp_path):
    root = _repo(tmp_path, "Temp lives in `artifacts/_temp/CURRENT_TASK.md`.\n")
    assert (root / "artifacts" / "_temp" / "CURRENT_TASK.md").is_file(), "fixture must hold the ignored file"
    assert check_agent_refs.run([root / "artifacts" / "AGENTS.md"], root=root) == 1


def test_an_optional_marker_excuses_a_gitignored_path(tmp_path):
    root = _repo(tmp_path, "Temp lives in `artifacts/_temp/`. <!-- optional -->\n")
    assert check_agent_refs.run([root / "artifacts" / "AGENTS.md"], root=root) == 0


def test_tracked_files_their_folders_and_new_unignored_files_resolve(tmp_path):
    root = _repo(tmp_path, "See `artifacts/tracked.md`, `artifacts/` and `artifacts/new.md`.\n")
    (root / "artifacts" / "new.md").write_text("y\n", encoding="utf-8")
    assert check_agent_refs.run([root / "artifacts" / "AGENTS.md"], root=root) == 0


# --- Consolidated from tests/test_publication_evidence_index.py ---




def test_pec_spec_frozen():
    spec = load_pec_spec()
    assert spec["status"] == "FROZEN"
    assert spec["checkpoint"] == "PEC"
    assert spec["execution_authorization"]["figure_rendering_authorized"] is False


def test_evidence_index_covers_figures_and_e5():
    index = load_publication_evidence_index()
    figures = {p["figure"] for p in index["panels"]}
    assert {1, 2, 3, 4, 5, 6, 7}.issubset(figures)
    e5 = [p for p in index["panels"] if p["panel_id"].startswith("Fig07.E5")]
    assert len(e5) >= 2
    assert any(p["polarity"] == "POSITIVE" and p["claim_level"] == "DEMONSTRATED" for p in e5)


def test_negative_and_unresolved_panels_present():
    index = load_publication_evidence_index()
    pol = {p["polarity"] for p in index["panels"]}
    assert "NEGATIVE" in pol
    assert "UNRESOLVED" in pol
    h4 = next(p for p in index["panels"] if p["panel_id"] == "Fig06.H4_negative")
    assert h4["claim_level"] == "DEMONSTRATED" and h4["polarity"] == "NEGATIVE"


def test_validate_index_receipt_paths_exist():
    validate_publication_evidence_index()


def test_validate_pec_spec():
    validate_pec_spec()


def test_write_consolidation_receipt(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "scripts.internal.publication.pec_protocol.PEC_CONSOLIDATION_RECEIPT_PATH",
        tmp_path / "pec_consolidation_receipt.json",
    )
    receipt = write_pec_consolidation_receipt(artifact_commit_sha="abc123")
    assert receipt["panel_count"] == len(panel_ids())
    assert receipt["figure_rendering_authorized"] is False


def test_frozen_pec_receipt_on_disk():
    receipt = json.loads(PEC_CONSOLIDATION_RECEIPT_PATH.read_text(encoding="utf-8"))
    assert receipt["status"] == "FROZEN"
    assert receipt["next_checkpoint"] == "figure_1_generation"


# --- Consolidated from tests/test_publish_provenance.py ---


_PUBLISH_PROVENANCE__ROOT = Path(__file__).resolve().parents[1]


def test_publish_consumes_validated_artifacts_and_never_builds():
    """Both publish jobs must ship retained bytes, not bytes made at publish time.

    Supersedes the earlier isolated-outdir rule. Building into a clean outdir
    stopped publish from shipping stale local ``dist/``, but the bytes it did
    ship had still passed no gate: twine check, the wheel smoke and the
    clean-room verification all ran against a different build. The invariant is
    now the stronger one -- publish builds nothing, and uploads only after
    SHA256 equality with the manifest generated beside those artifacts.
    """
    text = (_PUBLISH_PROVENANCE__ROOT / ".github" / "workflows" / "publish.yml").read_text(encoding="utf-8")
    executable = [
        line for line in text.splitlines()
        if not line.lstrip().startswith("#") and "python -m build" in line
    ]
    assert executable == [], f"publish.yml still builds distributions: {executable}"

    jobs = text.count("pypa/gh-action-pypi-publish")
    assert jobs >= 2, "expected a TestPyPI job and a PyPI job"
    assert text.count("fetch_release_artifacts.sh") == jobs, (
        "every publish job must fetch the artifacts validated for its exact commit"
    )
    assert text.count("build_release_manifest.py --verify") == jobs, (
        "every publish job must require SHA256 equality before uploading"
    )


def test_dist_is_gitignored_and_untracked():
    """dist/ must stay gitignored so stale local bytes can never be the candidate."""
    gitignore = (_PUBLISH_PROVENANCE__ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "dist/" in gitignore
    res = subprocess.run(
        ["git", "ls-files", "dist/"], capture_output=True, text=True, cwd=str(_PUBLISH_PROVENANCE__ROOT)
    )
    assert res.stdout.strip() == "", "dist/ files are tracked; release must not depend on them"


# --- Consolidated from tests/test_notebook_status_doc_consistency.py ---



TUTORIALS_DIR = Path(__file__).parent.parent / "artifacts" / "tutorials"

EXECUTED_ELSEWHERE = {
    "jaxfne_suite_no_1_computational_biophysics.ipynb",
    "jaxfne_suite_no_4_oscillatory_push_pull_laminar.ipynb",
}


def test_release_facing_notebook_list_matches_status_doc():
    """Every execution-tested notebook must be named in NOTEBOOK_STATUS.md,
    and every notebook on disk must be classified there (release-facing,
    archived, or template) so an unclassified notebook can't silently
    appear."""
    status_text = (TUTORIALS_DIR / "status" / "NOTEBOOK_STATUS.md").read_text(encoding="utf-8")

    execution_tested = {
        nb.rsplit("/", 1)[-1] for nb in RELEASE_FACING_NOTEBOOKS
    } | EXECUTED_ELSEWHERE

    for basename in execution_tested:
        assert basename in status_text, (
            f"{basename} is execution-tested but missing from NOTEBOOK_STATUS.md"
        )

    for nb_path in TUTORIALS_DIR.rglob("*.ipynb"):
        if "outputs" in nb_path.parts or "executed" in nb_path.parts:
            continue
        if nb_path.relative_to(TUTORIALS_DIR).as_posix().startswith("templates/"):
            continue
        basename = nb_path.name
        if basename not in execution_tested:
            # Archived notebooks are intentionally excluded from execution
            # coverage; just confirm NOTEBOOK_STATUS.md still lists them
            # somewhere so an unclassified notebook can't silently appear.
            assert basename in status_text, (
                f"{basename} is neither execution-tested nor listed in "
                f"NOTEBOOK_STATUS.md -- classify it as release-facing, "
                f"archived, or template"
            )


# --- Consolidated from tests/test_etude1_notebook_thinness.py ---


NOTEBOOK_PATH = (
    Path(__file__).parent.parent
    / "artifacts"
    / "tutorials"
    / "etudes"
    / "jaxfne_etude_no_1_multi_laminar_cortical_agsdr.ipynb"
)

REQUIRED_TOKENS = (
    "import jaxfne as jtfne",
    "tutorial_utils",
    "activity_trace_suite",
    "spectrolaminar_suite_3panel",
)

FORBIDDEN_TOKENS = (
    "jbiophysic",
    "git clone",
    "sys.path.insert",
    "def simulate_emitters",
    "def build_tfne_izhikevich_model",
    "def activity_suit",
    "def spectrolaminar_from_trials",
    "Configuration(",
)


def _notebook_source() -> str:
    assert NOTEBOOK_PATH.exists(), f"Notebook not found: {NOTEBOOK_PATH}"
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    return "\n".join("".join(cell.get("source", [])) for cell in nb.get("cells", []))


def test_notebook_contains_required_tokens():
    src = _notebook_source()
    missing = [token for token in REQUIRED_TOKENS if token not in src]
    assert not missing, f"Notebook missing required tokens: {missing}"


def test_notebook_lacks_forbidden_tokens():
    src = _notebook_source()
    present = [token for token in FORBIDDEN_TOKENS if token in src]
    assert not present, f"Notebook contains forbidden tokens: {present}"


def test_audit_doc_code_integrity_fails_closed(tmp_path, monkeypatch):
    from scripts import audit_doc_code_integrity as adci

    missing_allow = tmp_path / "missing_allow.json"
    monkeypatch.setattr(adci, "ALLOWLIST_PATH", missing_allow)
    with pytest.raises(RuntimeError, match="cannot load allowlist"):
        adci.load_allowlist()

    bad_allow = tmp_path / "bad_allow.json"
    bad_allow.write_text("[]", encoding="utf-8")
    monkeypatch.setattr(adci, "ALLOWLIST_PATH", bad_allow)
    with pytest.raises(RuntimeError, match="JSON object"):
        adci.load_allowlist()

    for payload, msg in (
        ('{"non_python_fences": [], "non_python_fences": []}', "duplicate JSON key"),
        ('{"non_python_fences": NaN}', "invalid JSON constant"),
        ('{"non_python_fences": Infinity}', "invalid JSON constant"),
        ('{"non_python_fences": -Infinity}', "invalid JSON constant"),
    ):
        bad_allow.write_text(payload, encoding="utf-8")
        with pytest.raises(RuntimeError, match=msg):
            adci.load_allowlist()

    good_allow = tmp_path / "good_allow.json"
    good_allow.write_text('{"non_python_fences": [], "allowed_missing": [], "generated_skill_refs": []}', encoding="utf-8")
    monkeypatch.setattr(adci, "ALLOWLIST_PATH", good_allow)

    empty_root = tmp_path / "empty_docs"
    (empty_root / "docs" / "tutorials").mkdir(parents=True)
    (empty_root / "docs" / "guides").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="no markdown files"):
        adci.check_fences(root=empty_root)

    fake_root = tmp_path / "skill_root"
    skill = fake_root / "artifacts/control/skills/jaxfne-audit/SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("Bad `artifacts/../../outside.md` and `docs/abs\x00bad`.\n", encoding="utf-8")
    monkeypatch.setattr(adci, "ROOT", fake_root)
    violations = adci.check_skill_refs()
    assert any(v["kind"] == "unsafe-ref" for v in violations), violations


def test_check_docs_orphans_fails_closed(tmp_path, monkeypatch):
    from scripts import check_docs_orphans as cdo

    mk = tmp_path / "mkdocs.yml"
    docs = tmp_path / "docs"
    monkeypatch.setattr(cdo, "MKDOCS_YML", mk)
    monkeypatch.setattr(cdo, "DOCS_DIR", docs)

    # Missing mkdocs.yml
    assert cdo.main() == 1

    # Empty / null mkdocs.yml
    docs.mkdir()
    (docs / "index.md").write_text("# Home\n", encoding="utf-8")
    mk.write_text("", encoding="utf-8")
    assert cdo.main() == 1

    # Non-dict mkdocs.yml
    mk.write_text("- a\n- b\n", encoding="utf-8")
    assert cdo.main() == 1

    # Invalid exclude_docs type
    mk.write_text("nav:\n  - Home: index.md\nexclude_docs: [index.md]\n", encoding="utf-8")
    assert cdo.main() == 1

    # Missing / empty docs dir
    mk.write_text("nav:\n  - Home: index.md\n", encoding="utf-8")
    (docs / "index.md").unlink()
    assert cdo.main() == 1
    docs.rmdir()
    assert cdo.main() == 1


def test_audit_public_docs_language_fails_closed_and_boundaries(tmp_path, monkeypatch):
    from scripts import audit_public_docs_language as apdl

    assert apdl.is_exempt("docs/reference/changelog.md") is True
    assert apdl.is_exempt("docs/reference/changelog.md.bak") is False

    monkeypatch.setattr(apdl, "ROOT", tmp_path)
    monkeypatch.setattr(apdl, "GOVERNANCE_NAV_PAGES_FILE", tmp_path / "mkdocs.yml")

    # Missing mkdocs.yml
    with pytest.raises(RuntimeError, match="cannot load"):
        apdl._nav_page_paths()

    # Empty / null mkdocs.yml
    (tmp_path / "mkdocs.yml").write_text("", encoding="utf-8")
    with pytest.raises(RuntimeError, match="YAML mapping"):
        apdl._nav_page_paths()

    # Malformed YAML
    (tmp_path / "mkdocs.yml").write_text("nav: [unclosed\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="cannot load"):
        apdl._nav_page_paths()

    # Zero matching doc or code files
    (tmp_path / "mkdocs.yml").write_text("nav:\n  - Home: index.md\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="no documentation files"):
        apdl.audit_docs()
    with pytest.raises(RuntimeError, match="no source files"):
        apdl.audit_obfuscated_identifiers()

    # _nav_page_paths cached outside loop
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("hello\n", encoding="utf-8")
    (docs / "b.md").write_text("world\n", encoding="utf-8")
    calls = 0
    orig = apdl._nav_page_paths

    def counted():
        nonlocal calls
        calls += 1
        return orig()

    monkeypatch.setattr(apdl, "_nav_page_paths", counted)
    apdl.audit_docs()
    assert calls == 1
