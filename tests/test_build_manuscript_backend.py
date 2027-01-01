"""P1 build contract: --out X.pdf must always produce PDF, scientific captions, DOI validator rename."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import scripts.build_manuscript as bm


def test_backend_choices_deterministic():
    assert bm.build.__code__.co_varnames[1] == "backend"
    # Direct check: build rejects unknown backend
    try:
        bm.build(Path("/tmp/should_fail.pdf"), backend="bogus")
        assert False, "unknown backend should raise SystemExit"
    except SystemExit as e:
        assert "unknown backend" in str(e)


def test_validate_doi_syntax_renamed_and_alias():
    assert hasattr(bm, "validate_doi_syntax"), "validate_doi_syntax missing (rename required)"
    assert hasattr(bm, "verify_dois"), "verify_dois alias missing for backward compat"
    # Both should be callable and equivalent (regex-only syntax check)
    bm.validate_doi_syntax()
    bm.verify_dois()


def test_inject_scientific_captions_no_audit_language(tmp_path):
    md = "Intro Fig. 1 text.\n\nMore Fig. 5 text.\n\nAlso Fig. 2 Fig. 6 Fig. 7."
    out = bm.inject(md)
    assert "PASSED" not in out, "audit PASSED leaked into caption"
    assert "SHA" not in out, "audit SHA leaked into caption"
    # Scientific captions expected
    assert "TFNE grammar" in out, "Figure 1 scientific caption missing"
    assert "traveling" in out.lower() or "Traveling" in out, "Figure 5 scientific caption missing"
    assert "RBS" in out or "HDP" in out, "Figure 6 scientific caption missing"
    assert "E-integration" in out or "integration" in out.lower(), "Figure 7 scientific caption missing"
    # Figures 2-4 shared caption
    assert "Canonical source" in out or "Figures 2" in out


def test_build_reportlab_always_pdf(tmp_path):
    try:
        import reportlab  # noqa: F401
    except ImportError:
        import pytest
        pytest.skip("reportlab not installed (viz extra not in dev CI)")
    out = tmp_path / "manuscript.pdf"
    res = bm.build(out, backend="reportlab")
    assert res.suffix == ".pdf", f"reportlab backend returned {res.suffix}, expected .pdf"
    assert res.exists() and res.stat().st_size > 0
    # Content is PDF (starts with %PDF)
    assert res.read_bytes()[:4] == b"%PDF"


def test_build_auto_always_pdf_without_pandoc(monkeypatch, tmp_path):
    try:
        import reportlab  # noqa: F401
    except ImportError:
        import pytest
        pytest.skip("reportlab not installed (viz extra not in dev CI)")
    # Simulate pandoc absent
    monkeypatch.setattr(bm.shutil, "which", lambda x: None)
    out = tmp_path / "auto_no_pandoc.pdf"
    res = bm.build(out, backend="auto")
    assert res.suffix == ".pdf"
    assert res.exists()
    assert res.read_bytes()[:4] == b"%PDF"


def test_build_auto_always_pdf_with_mock_pandoc_no_pdf_engine(monkeypatch, tmp_path):
    """Reproduced defect: pandoc present but no pdf engine must not return .tex when .pdf requested."""
    try:
        import reportlab  # noqa: F401
    except ImportError:
        import pytest
        pytest.skip("reportlab not installed (viz extra not in dev CI)")
    monkeypatch.setattr(bm.shutil, "which", lambda cmd: "/usr/bin/pandoc" if cmd == "pandoc" else None)

    orig_run = bm.subprocess.run

    def fake_run(cmd, check=False, capture_output=False, timeout=None, **kw):
        if isinstance(cmd, list) and cmd and cmd[0] == "pandoc":
            out_path = Path(cmd[3])
            if out_path.suffix == ".pdf":
                # Simulate missing pdf engine: do NOT create file
                return subprocess.CompletedProcess(cmd, 0)
            if out_path.suffix in (".tex",) or out_path.name.endswith(".tmp.tex"):
                out_path.write_text("fake tex")
                return subprocess.CompletedProcess(cmd, 0)
        return orig_run(cmd, check=check, capture_output=capture_output, timeout=timeout, **kw)

    monkeypatch.setattr(bm.subprocess, "run", fake_run)
    out = tmp_path / "audit-manuscript.pdf"
    res = bm.build(out, backend="auto")
    assert res.suffix == ".pdf", f"auto with mock pandoc returned {res.suffix}, expected .pdf (defect: returned .tex)"
    assert res.exists()
    assert res.read_bytes()[:4] == b"%PDF"
    # Ensure we did NOT return the intermediate tex as final output
    assert res.name == "audit-manuscript.pdf"


def test_build_pandoc_backend_fallback_to_reportlab_when_no_pdf_engine(monkeypatch, tmp_path):
    try:
        import reportlab  # noqa: F401
    except ImportError:
        import pytest
        pytest.skip("reportlab not installed (viz extra not in dev CI)")
    monkeypatch.setattr(bm.shutil, "which", lambda cmd: "/usr/bin/pandoc" if cmd == "pandoc" else None)
    orig_run = bm.subprocess.run

    def fake_run(cmd, check=False, capture_output=False, timeout=None, **kw):
        if isinstance(cmd, list) and cmd and cmd[0] == "pandoc":
            out_path = Path(cmd[3])
            if out_path.suffix == ".pdf":
                return subprocess.CompletedProcess(cmd, 0)
            out_path.write_text("fake tex")
            return subprocess.CompletedProcess(cmd, 0)
        return orig_run(cmd, check=check, capture_output=capture_output, timeout=timeout, **kw)

    monkeypatch.setattr(bm.subprocess, "run", fake_run)
    out = tmp_path / "pandoc_fallback.pdf"
    res = bm.build(out, backend="pandoc")
    assert res.suffix == ".pdf"
    assert res.read_bytes()[:4] == b"%PDF"


def test_build_tex_explicit_honored_with_pandoc(monkeypatch, tmp_path):
    monkeypatch.setattr(bm.shutil, "which", lambda cmd: "/usr/bin/pandoc" if cmd == "pandoc" else None)
    orig_run = bm.subprocess.run

    def fake_run(cmd, check=False, capture_output=False, timeout=None, **kw):
        if isinstance(cmd, list) and cmd and cmd[0] == "pandoc":
            out_path = Path(cmd[3])
            out_path.write_text("fake tex")
            return subprocess.CompletedProcess(cmd, 0)
        return orig_run(cmd, check=check, capture_output=capture_output, timeout=timeout, **kw)

    monkeypatch.setattr(bm.subprocess, "run", fake_run)
    out = tmp_path / "explicit.tex"
    res = bm.build(out, backend="pandoc")
    assert res.suffix == ".tex"
    assert res.exists()


def test_verify_flag_removed(monkeypatch, capsys):
    """--verify was parsed and never read (build() always verifies); it is refused."""
    monkeypatch.setattr(sys, "argv", ["build_manuscript.py", "--verify"])
    with pytest.raises(SystemExit) as exc:
        bm.main()
    assert exc.value.code == 2
    assert "unrecognized arguments: --verify" in capsys.readouterr().err


def test_absolute_value_pipes_in_prose_not_truncated(monkeypatch, tmp_path):
    """Prose with |...| absolute-value bars must not be parsed as a table or drop lines."""
    try:
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Table
    except ImportError:
        pytest.skip("reportlab not installed (viz extra not in dev CI)")

    prose_md = (
        "# Results\n\n"
        "First line without pipes should survive.\n"
        "Second line has (max |ΔV_m| = 0.0) inside prose.\n"
        "Third line without pipes must also survive.\n"
    )
    parts_dir = tmp_path / "manuscript"
    parts_dir.mkdir()
    for name in bm.ORDER:
        (parts_dir / f"{name}.md").write_text(prose_md if name == "results" else f"# {name.title()}\n\nOk.\n", encoding="utf-8")

    monkeypatch.setattr(bm, "verify_figs", lambda: None)
    monkeypatch.setattr(bm, "validate_doi_syntax", lambda: None)
    orig_root = bm.ROOT

    class _FakeRoot:
        def __truediv__(self, rel):
            if "manuscript/" in str(rel):
                return tmp_path / "manuscript" / Path(rel).name
            return orig_root / rel

    monkeypatch.setattr(bm, "ROOT", _FakeRoot())

    captured_stories: list[list[object]] = []
    orig_doc_build = SimpleDocTemplate.build

    def _capture_build(self, flowables, *args, **kwargs):
        captured_stories.append(list(flowables))
        return orig_doc_build(self, flowables, *args, **kwargs)

    monkeypatch.setattr(SimpleDocTemplate, "build", _capture_build)

    out = tmp_path / "pipe_prose.pdf"
    bm.build(out, backend="reportlab")

    assert out.exists() and out.read_bytes().startswith(b"%PDF-")
    assert len(captured_stories) == 1
    story = captured_stories[0]
    assert not any(isinstance(f, Table) for f in story), "prose with |...| was misparsed as a Table"
    story_text = " ".join(f.getPlainText() for f in story if isinstance(f, Paragraph))
    story_norm = " ".join(story_text.split())
    assert "First line without pipes should survive" in story_norm
    assert "Second line has (max |ΔV_m| = 0.0) inside prose" in story_norm
    assert "Third line without pipes must also survive" in story_norm

    if shutil.which("pdftotext") is not None:
        extracted = subprocess.run(
            ["pdftotext", str(out), "-"], capture_output=True, text=True, check=True
        ).stdout
        norm = " ".join(extracted.split())
        assert "First line without pipes should survive" in norm
        assert "Second line has (max |ΔV_m| = 0.0) inside prose" in norm
        assert "Third line without pipes must also survive" in norm


def test_markdown_table_preserves_inline_and_escaped_pipes():
    """Table rows must not split on \\| or |...| inside inline code spans."""
    cases = [
        (r"| `|x|` | max\|V_m\| | `a|b` |", ["`|x|`", "max|V_m|", "`a|b`"]),
        (r"| \|w\| bounded | implementation-bounded | pulls \|w\| toward baseline |", ["|w| bounded", "implementation-bounded", "pulls |w| toward baseline"]),
        (r"| \|v\|, \|u\|, \|syn\| finiteness | implementation-bounded | hard-bounded |", ["|v|, |u|, |syn| finiteness", "implementation-bounded", "hard-bounded"]),
        (r"| Phase velocity v̂ | derived mm/s from ω̂/\|k̂\| | Relative | estimator |", ["Phase velocity v̂", "derived mm/s from ω̂/|k̂|", "Relative", "estimator"]),
        (r"| Synaptic state bound | \|syn_state\| ≤ 1e4 | Relative | emitters |", ["Synaptic state bound", "|syn_state| ≤ 1e4", "Relative", "emitters"]),
        (r"| Seed | Classification | Q \|Δt·\| | Y \|Δt·\| |", ["Seed", "Classification", "Q |Δt·|", "Y |Δt·|"]),
        (r"| **SI_source** (mean \|sources\| co-primary) | **0.0026** | Sign | **Fail** |", ["**SI_source** (mean |sources| co-primary)", "**0.0026**", "Sign", "**Fail**"]),
    ]
    for raw, want in cases:
        assert bm._split_table_row(raw) == want


# ---- fail-closed hardening tests ----


@pytest.mark.parametrize("content, match", [
    ("# References\n\nNo DOIs here.\n", "no DOIs found"),
    ("Stub doi:10.1/a in text.\n", "malformed DOIs"),
    ("Trailing dot doi:10.1000/abc. in text.\n", "malformed DOIs"),
    ("Unmatched paren doi:10.1000/abc) in text.\n", "malformed DOIs"),
    ("Unmatched open doi:10.1000/abc(1 in text.\n", "malformed DOIs"),
])
def test_validate_doi_syntax_non_vacuous_and_rejects_malformed(monkeypatch, tmp_path, content, match):
    refs = tmp_path / "docs/reference/references.md"
    refs.parent.mkdir(parents=True)
    refs.write_text(content, encoding="utf-8")
    monkeypatch.setattr(bm, "ROOT", tmp_path)
    with pytest.raises(SystemExit, match=match):
        bm.validate_doi_syntax()


def test_validate_doi_syntax_accepts_balanced_paren_doi_link(monkeypatch, tmp_path):
    refs = tmp_path / "docs/reference/references.md"
    refs.parent.mkdir(parents=True)
    refs.write_text(
        "[doi:10.1016/S0006-3495(61)86902-6](https://doi.org/10.1016/S0006-3495(61)86902-6)\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(bm, "ROOT", tmp_path)
    bm.validate_doi_syntax()


def test_verify_figs_fails_closed_on_missing_fig_and_bad_receipt(monkeypatch, tmp_path):
    fig_path = tmp_path / "fig1.png"
    receipt = tmp_path / "artifacts/publication/polish/fig1_polish_receipt.json"
    receipt.parent.mkdir(parents=True)
    monkeypatch.setattr(bm, "ROOT", tmp_path)
    monkeypatch.setattr(bm, "FIG_MAP", {1: fig_path})

    # Missing figure fails before reading receipt or hashing
    with pytest.raises(SystemExit, match="missing figure"):
        bm.verify_figs()

    # Missing polish receipt fails closed
    fig_path.write_bytes(b"png-bytes")
    with pytest.raises(SystemExit, match="missing polish receipt"):
        bm.verify_figs()

    # Missing/falsy hash key fails closed
    receipt.write_text('{"png_sha256": ""}', encoding="utf-8")
    with pytest.raises(SystemExit, match="missing a valid 64-hex"):
        bm.verify_figs()

    # Non-object receipt fails closed
    receipt.write_text("[]", encoding="utf-8")
    with pytest.raises(SystemExit, match="not a JSON object"):
        bm.verify_figs()

    # Mismatched sha fails closed
    receipt.write_text('{"png_sha256": "' + "0" * 64 + '"}', encoding="utf-8")
    with pytest.raises(SystemExit, match="SHA mismatch"):
        bm.verify_figs()


def test_patch_pdf_determinism_preserves_lengths_and_two_element_id():
    id_a = b"a1" * 16
    id_b = b"b2" * 16
    sample = (
        b"/CreationDate (D:20250102030405Z) "
        b"/ModDate (D:20250102030405+05'30') "
        b"/ID [<" + id_a + b"><" + id_b + b">]"
    )
    patched = bm._patch_pdf_determinism(sample)
    assert len(patched) == len(sample)
    assert b"/CreationDate (D:20261206000000Z)" in patched
    assert b"/ModDate (D:20261206000000+00'00')" in patched
    assert b"/ID [<" + b"0" * 32 + b"><" + b"0" * 32 + b">]" in patched

    # Variable-length date is left untouched instead of shifting xref byte offsets
    odd = b"/CreationDate (D:20250102)"
    assert bm._patch_pdf_determinism(odd) == odd


def test_reportlab_missing_or_corrupt_figure_fails_closed(monkeypatch, tmp_path):
    try:
        import reportlab  # noqa: F401
    except ImportError:
        pytest.skip("reportlab not installed")
    parts_dir = tmp_path / "artifacts/programme/paper/publication/manuscript"
    parts_dir.mkdir(parents=True)
    fig_path = tmp_path / "artifacts/figures/publication/final/fig01.png"
    fig_path.parent.mkdir(parents=True)
    for name in bm.ORDER:
        body = f"# {name.title()}\n\nOk.\n"
        if name == "results":
            body = f"# Results\n\n![]({fig_path.as_posix()})\n\n*Figure 1 — caption*\n"
        (parts_dir / f"{name}.md").write_text(body, encoding="utf-8")

    monkeypatch.setattr(bm, "ROOT", tmp_path)
    monkeypatch.setattr(bm, "verify_figs", lambda: None)
    monkeypatch.setattr(bm, "validate_doi_syntax", lambda: None)
    monkeypatch.setattr(bm, "inject", lambda md: md)

    with pytest.raises(SystemExit, match="missing figure image"):
        bm.build(tmp_path / "out.pdf", backend="reportlab")

    fig_path.write_bytes(b"not-a-valid-png")
    with pytest.raises(SystemExit, match="failed to embed figure"):
        bm.build(tmp_path / "out2.pdf", backend="reportlab")


def test_tex_output_fails_closed_when_pandoc_missing_or_fails(monkeypatch, tmp_path):
    parts_dir = tmp_path / "artifacts/programme/paper/publication/manuscript"
    parts_dir.mkdir(parents=True)
    for name in bm.ORDER:
        (parts_dir / f"{name}.md").write_text(f"# {name.title()}\n\nOk.\n", encoding="utf-8")
    monkeypatch.setattr(bm, "ROOT", tmp_path)
    monkeypatch.setattr(bm, "verify_figs", lambda: None)
    monkeypatch.setattr(bm, "validate_doi_syntax", lambda: None)

    monkeypatch.setattr(bm.shutil, "which", lambda _cmd: None)
    with pytest.raises(SystemExit, match="pandoc is required"):
        bm.build(tmp_path / "out.tex", backend="auto")

    with pytest.raises(SystemExit, match="cannot produce .tex"):
        bm.build(tmp_path / "out.tex", backend="reportlab")

    monkeypatch.setattr(bm.shutil, "which", lambda cmd: "/usr/bin/pandoc" if cmd == "pandoc" else None)
    monkeypatch.setattr(
        bm.subprocess,
        "run",
        lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 1, stdout=b"", stderr=b"boom"),
    )
    with pytest.raises(SystemExit, match="pandoc failed to produce"):
        bm.build(tmp_path / "out.tex", backend="pandoc")
