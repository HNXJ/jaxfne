#!/usr/bin/env python3
"""Deterministic manuscript PDF: P1-publication, Δscience=0. v0.4.17

Concatenates artifacts/programme/paper/publication/manuscript/*.md in fixed order
abstract→introduction→methods→results→discussion→supplement,
injects figure embeds from artifacts/figures/publication/final/ (300 DPI, SHA-verified),
reads captions from fig*_semantic_audit.json (no science vocab added),
and emits PDF via reportlab (deterministic) or pandoc if available.

Backend contract (P1):
- ``--out X.pdf`` ALWAYS produces a PDF (suffix .pdf), regardless of pandoc presence.
- ``--backend auto|reportlab|pandoc`` (default ``auto``) controls engine choice:
  * auto: try pandoc PDF directly if available; if pandoc PDF engine unavailable,
    fall back to reportlab PDF. Never return .tex when .pdf was requested.
  * reportlab: deterministic reportlab PDF always (ignore pandoc).
  * pandoc: try pandoc PDF; if pdf engine missing, fall back to reportlab PDF;
    if ``--out`` is ``.tex`` explicitly, produce TeX.
- Scientific captions injected from frozen specs (provenance hashes kept in
  supplement/receipts, not in caption text).

Writes to /tmp/manuscript.pdf by default (no repo mutation).
"""
from __future__ import annotations

import argparse
import hashlib
import html as htmlmod
import json
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORDER = ["abstract", "introduction", "methods", "results", "discussion", "supplement"]
FIG_MAP = {
    1: ROOT / "artifacts/figures/publication/final/fig01_tfne_grammar.png",
    2: ROOT / "artifacts/figures/publication/final/fig02_emitter_source.png",
    3: ROOT / "artifacts/figures/publication/final/fig03_local_observation.png",
    4: ROOT / "artifacts/figures/publication/final/fig04_multiscale_boundary.png",
    5: ROOT / "artifacts/figures/publication/final/fig05_traveling_wave_no_wave.png",
    6: ROOT / "artifacts/figures/publication/final/fig06_rbs_hdp_ladder.png",
    7: ROOT / "artifacts/figures/publication/final/fig07_e_integration.png",
}
FIXED_EPOCH = "D:20261206000000Z"

# Scientific captions (Δscience=0; text from frozen specs, no audit PASSED/SHA).
# Hashes/provenance remain in supplement and JSON receipts.
SCIENTIFIC_CAPTIONS: dict[int | str, str] = {
    1: "Figure 1 — TFNE grammar: biological hierarchy, complete state (X, H, \u0398, B, G), containment ladder, and Source \u2192 Field \u2192 Probe composition.",
    5: "Figure 5 — Traveling-wave analysis: validated planar-wave estimator and null result across six preregistered conditions (60 cells; no traveling wave detected).",
    6: "Figure 6 — RBS/RBD/HDP ladder: state memory, writing, expression, and closed-loop stages across biological RBS levels D0–D3.",
    7: "Figure 7 — E-integration ladder: hierarchical substrate, typed delays, local RBS ownership, observation, and causal multilevel propagation.",
    "2-4": "Figures 2–4 — Canonical source and observation: relative source (Fig. 2), local LFP/CSD proxy (Fig. 3), and multiscale boundary (Fig. 4, EEG/MEG analysis-only).",
}


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


_TABLE_SEP_RE = re.compile(r"^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?$")


def _is_markdown_table(block: str) -> bool:
    """Return True only for genuine Markdown pipe tables with a header + separator row."""
    lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
    if len(lines) < 2:
        return False
    if "|" not in lines[0] or not _TABLE_SEP_RE.match(lines[1]):
        return False
    return all("|" in ln for ln in lines)


def _inline_markup(text: str) -> str:
    """Escape XML first, then render inline `code` and **bold** safely for ReportLab Paragraph."""
    esc = htmlmod.escape(text)
    esc = re.sub(r"`([^`]+)`", r'<font name="DejaVuMono">\1</font>', esc)
    esc = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", esc)
    return esc


def _split_table_row(line: str) -> list[str]:
    """Split a Markdown table row on unescaped '|' outside inline `...` code spans."""
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith("\\|"):
        s = s[:-1]
    cells: list[str] = []
    buf: list[str] = []
    in_code = False
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "\\" and i + 1 < len(s) and s[i + 1] == "|":
            buf.append("|")
            i += 2
            continue
        if ch == "`":
            in_code = not in_code
            buf.append(ch)
            i += 1
            continue
        if ch == "|" and not in_code:
            cells.append("".join(buf).strip())
            buf = []
            i += 1
            continue
        buf.append(ch)
        i += 1
    cells.append("".join(buf).strip())
    return cells


_DOI_CANDIDATE_RE = re.compile(r"(?<![0-9A-Za-z._/])10\.\d+/[^\s\]>\"']+")
_DOI_VALID_RE = re.compile(r"^10\.\d{4,9}/\S+$")
_PDF_DATE_RE = re.compile(rb"(/(?:CreationDate|ModDate)\s*\()(D:[^)]+)(\))")
_PDF_ID_RE = re.compile(rb"(/ID\s*\[\s*<)([0-9A-Fa-f]+)(>\s*<)([0-9A-Fa-f]+)(>\s*\])")
_FIXED_EPOCH_BYTES = FIXED_EPOCH.encode("ascii")
_FIXED_EPOCH_TZ_BYTES = b"D:20261206000000+00'00'"


def _patch_pdf_determinism(data: bytes) -> bytes:
    """Patch PDF dates and /ID without changing byte lengths (preserves xref offsets)."""

    def _repl_date(match: re.Match[bytes]) -> bytes:
        old = match.group(2)
        if len(old) == len(_FIXED_EPOCH_BYTES):
            new = _FIXED_EPOCH_BYTES
        elif len(old) == len(_FIXED_EPOCH_TZ_BYTES):
            new = _FIXED_EPOCH_TZ_BYTES
        else:
            new = old
        return match.group(1) + new + match.group(3)

    def _repl_id(match: re.Match[bytes]) -> bytes:
        return (
            match.group(1)
            + b"0" * len(match.group(2))
            + match.group(3)
            + b"0" * len(match.group(4))
            + match.group(5)
        )

    patched = _PDF_DATE_RE.sub(_repl_date, data)
    patched = _PDF_ID_RE.sub(_repl_id, patched)
    return patched


def verify_figs() -> None:
    for i, p in FIG_MAP.items():
        if not p.exists():
            raise SystemExit(f"missing figure {p}")
        receipt = ROOT / f"artifacts/publication/polish/fig{i}_polish_receipt.json"
        if not receipt.exists():
            raise SystemExit(f"missing polish receipt {receipt}")
        try:
            data = json.loads(receipt.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise SystemExit(f"unreadable polish receipt {receipt}: {exc}") from exc
        if not isinstance(data, dict):
            raise SystemExit(f"polish receipt {receipt} is not a JSON object")
        want = data.get("png_sha256") or data.get("png_300dpi_sha256") or data.get("png_300dpi_sha") or data.get("sha256")
        if not isinstance(want, str) or not re.fullmatch(r"[0-9a-f]{64}", want):
            raise SystemExit(f"figure {i} polish receipt {receipt} is missing a valid 64-hex png_sha256")
        if sha256(p) != want:
            raise SystemExit(f"figure {i} SHA mismatch: {p} vs receipt")


def validate_doi_syntax() -> None:
    """Validate DOI syntax (non-vacuous check on references.md); not a bibliography-identity check."""
    refs_path = ROOT / "docs/reference/references.md"
    text = refs_path.read_text(encoding="utf-8")
    dois: list[str] = []
    for m in _DOI_CANDIDATE_RE.finditer(text):
        cand = m.group(0)
        # Strip an enclosing markdown link's closing ')' only for doi.org/ URLs; keep balanced parens inside DOIs.
        if text[max(0, m.start() - len("doi.org/")):m.start()] == "doi.org/":
            while cand.endswith(")") and cand.count(")") > cand.count("("):
                cand = cand[:-1]
        dois.append(cand)
    if not dois:
        raise SystemExit(f"no DOIs found in {refs_path}")
    bad = [
        d
        for d in dois
        if not _DOI_VALID_RE.fullmatch(d)
        or d[-1] in ".,;:!?"
        or d.count("(") != d.count(")")
    ]
    if bad:
        raise SystemExit(f"malformed DOIs: {bad}")


# Backward-compat alias: verify_dois was the previous public name (regex-only).
def verify_dois() -> None:
    return validate_doi_syntax()


def inject(md: str) -> str:
    # Insert figure + caption blocks after the first matching paragraph in Results (never mid-sentence or inside captions/tables)
    def _caption(fig_no: int) -> str:
        if fig_no in SCIENTIFIC_CAPTIONS:
            return f"*{SCIENTIFIC_CAPTIONS[fig_no]}*"
        if fig_no in (2, 3, 4):
            return f"*{SCIENTIFIC_CAPTIONS['2-4']}*"
        return f"*Figure {fig_no}*"

    orig_blocks = re.split(r"\n\s*\n", md)
    in_results = False
    results_range: list[int] = []
    for idx, blk in enumerate(orig_blocks):
        st = blk.strip()
        if st == "# Results":
            in_results = True
        elif st.startswith("# ") and st != "# Results" and in_results:
            in_results = False
        if in_results:
            results_range.append(idx)
    if not results_range:
        results_range = list(range(len(orig_blocks)))

    insert_after: dict[int, list[str]] = {}
    for n in range(1, 8):
        pat = re.compile(rf"\bFig\. {n}\b")
        placed = False
        for idx in results_range:
            st = orig_blocks[idx].strip()
            if st.startswith(("#", "|", "```")):
                continue
            if pat.search(st):
                insert_after.setdefault(idx, []).extend([f"![]({FIG_MAP[n].as_posix()})", _caption(n)])
                placed = True
                break
        if not placed and n == 5:
            for idx in results_range:
                if orig_blocks[idx].strip() == "## Preregistered null coverage of ring regimes":
                    insert_after.setdefault(idx, []).extend([f"![]({FIG_MAP[n].as_posix()})", _caption(n)])
                    break

    out_blocks: list[str] = []
    for idx, blk in enumerate(orig_blocks):
        out_blocks.append(blk)
        if idx in insert_after:
            out_blocks.extend(insert_after[idx])
    return "\n\n".join(out_blocks)


def _try_pandoc_pdf(tmp_md: Path, out_pdf: Path) -> bool:
    """Attempt pandoc markdown -> PDF directly. Return True iff PDF exists and non-empty."""
    try:
        cmd = ["pandoc", str(tmp_md), "-o", str(out_pdf)]
        subprocess.run(cmd, check=False, capture_output=True, timeout=60)
        return out_pdf.exists() and out_pdf.stat().st_size > 0
    except Exception:
        return False


def build(out: Path, backend: str = "auto") -> Path:
    if backend not in ("auto", "reportlab", "pandoc"):
        raise SystemExit(f"unknown backend {backend!r}; expected auto|reportlab|pandoc")
    verify_figs()
    validate_doi_syntax()
    parts = []
    for name in ORDER:
        p = ROOT / f"artifacts/programme/paper/publication/manuscript/{name}.md"
        if not p.exists():
            raise SystemExit(f"missing manuscript part {p}")
        parts.append(p.read_text(encoding="utf-8"))
    concat = "\n\n---\n\n".join(parts)
    injected = inject(concat)
    tmp_md = out.with_suffix(".concat.md")
    tmp_md.write_text(injected, encoding="utf-8")

    requested_suffix = out.suffix.lower()
    want_pdf = requested_suffix == ".pdf"
    want_tex = requested_suffix == ".tex"
    pandoc_available = shutil.which("pandoc") is not None

    # Explicit backend contract: --out X.pdf must ALWAYS produce .pdf.
    # Never return .tex when .pdf was requested.
    if want_pdf and backend in ("auto", "pandoc") and pandoc_available:
        if _try_pandoc_pdf(tmp_md, out):
            # Patch pandoc PDF determinism without shifting xref byte lengths.
            data = out.read_bytes()
            patched = _patch_pdf_determinism(data)
            if patched != data:
                out.write_bytes(patched)
            return out
        # Pandoc PDF failed (e.g. no pdf engine). Generate intermediate .tex for provenance
        # but DO NOT return it when .pdf was requested; fall through to reportlab.
        try:
            tmp_tex = out.with_suffix(".tmp.tex")
            subprocess.run(["pandoc", str(tmp_md), "-o", str(tmp_tex)], check=False, capture_output=True, timeout=60)
        except Exception:
            pass
        # fall through to reportlab PDF

    if want_tex:
        if backend == "reportlab":
            raise SystemExit("backend 'reportlab' cannot produce .tex output")
        if not pandoc_available:
            raise SystemExit(f"pandoc is required to produce .tex output ({out})")
        cmd = ["pandoc", str(tmp_md), "-o", str(out)]
        proc = subprocess.run(cmd, check=False, capture_output=True, timeout=60)
        if proc.returncode != 0 or not out.exists() or out.stat().st_size == 0:
            err = proc.stderr.decode("utf-8", "replace").strip()
            raise SystemExit(f"pandoc failed to produce {out} (rc={proc.returncode}): {err}")
        return out

    # Fallback: markdown -> HTML -> reportlab PDF (deterministic canvas)
    # If reportlab is asked explicitly or auto/pandoc fell back, produce PDF for .pdf, else html.
    try:
        import markdown
        from reportlab.lib.pagesizes import letter
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage, PageBreak, KeepTogether, Preformatted
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.pdfbase.ttfonts import TTFont
        from reportlab.pdfbase import pdfmetrics
    except ImportError:
        if want_pdf:
            raise SystemExit("reportlab not available and pandoc PDF engine unavailable; cannot produce .pdf (backend=%s)" % backend)
        # No reportlab and not requesting PDF: emit HTML only
        import markdown as md_lib  # type: ignore[no-redef]

        html = md_lib.markdown(injected, extensions=["tables", "toc", "fenced_code"])
        out_html = out.with_suffix(".html") if out.suffix.lower() != ".html" else out
        out_html.write_text(html, encoding="utf-8")
        return out_html
    html = markdown.markdown(injected, extensions=["tables", "toc", "fenced_code"])
    # --- font registration: DejaVu for Unicode Greek, embeds subset ---
    dejavu_path = None
    dejavu_mono_path = None
    try:
        import matplotlib

        mpl_ttf = Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf"
        cand = mpl_ttf / "DejaVuSans.ttf"
        if cand.exists():
            dejavu_path = cand
        cand2 = mpl_ttf / "DejaVuSansMono.ttf"
        if cand2.exists():
            dejavu_mono_path = cand2
    except Exception:
        pass
    if dejavu_path is None:
        for cand in [Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")]:
            if cand.exists():
                dejavu_path = cand
                break
    if dejavu_mono_path is None:
        for cand in [Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf")]:
            if cand.exists():
                dejavu_mono_path = cand
                break
    if dejavu_path is None:
        try:
            import matplotlib.font_manager as fm

            fp = fm.findfont("DejaVu Sans", fallback_to_default=False)
            if fp and Path(fp).exists():
                dejavu_path = Path(fp)
        except Exception:
            pass
    if dejavu_mono_path is None and dejavu_path is not None:
        # fallback mono to regular if not found separate
        try:
            import matplotlib.font_manager as fm2

            fp2 = fm2.findfont("DejaVu Sans Mono", fallback_to_default=False)
            if fp2 and Path(fp2).exists():
                dejavu_mono_path = Path(fp2)
        except Exception:
            pass
    # register fonts
    if dejavu_path and dejavu_path.exists():
        try:
            pdfmetrics.registerFont(TTFont('DejaVu', str(dejavu_path)))
        except Exception:
            pass
    else:
        # last resort: try Windows path already handled via mpl_ttf
        pass
    if dejavu_mono_path and dejavu_mono_path.exists():
        try:
            pdfmetrics.registerFont(TTFont('DejaVuMono', str(dejavu_mono_path)))
        except Exception:
            pass
    elif dejavu_path and dejavu_path.exists():
        # use DejaVu as mono fallback
        try:
            pdfmetrics.registerFont(TTFont('DejaVuMono', str(dejavu_path)))
        except Exception:
            pass

    # Always emit PDF at the requested .pdf path (reportlab path guarantees .pdf suffix contract)
    pdf_out = out if want_pdf else out.with_suffix(".pdf") if out.suffix.lower() not in (".pdf",) else out
    # If caller requested .html explicitly but reportlab is the engine, we still produce pdf per contract
    # unless they requested non-pdf/non-tex; contract says .pdf request => .pdf result.
    # For non-pdf requests that fell through, produce pdf as fallback (never html when pdf requested).
    if not want_pdf and not want_tex and out.suffix.lower() == ".html":
        # caller asked html but we have reportlab; emit html instead of pdf if no pdf requested? Keep html fallback disabled;
        # we produce pdf at sibling .pdf to honor deterministic pdf pipeline. Prefer html only when markdown engine used.
        pass
    # Ensure pdf_out is the contract path: if want_pdf, it is out; else if generic, use pdf sibling
    if not want_pdf and not want_tex:
        # For generic/unspecified suffix fallback, use pdf_out derived above
        pass

    doc = SimpleDocTemplate(str(pdf_out), pagesize=letter, title="JaxFNE Manuscript (v0.5.13)", author="HN")
    # When want_pdf is false but we fell through, ensure we don't overwrite a .html expectation with pdf at wrong path;
    # contract prefers pdf at pdf_out. Normalize: if out.suffix.lower() == ".html" and backend reportlab fallback requested html, we already handled.
    # For pdf contract, use pdf_out.
    target = pdf_out if want_pdf else (out if out.suffix.lower() == ".pdf" else pdf_out)
    if str(target) != str(pdf_out):
        doc = SimpleDocTemplate(str(target), pagesize=letter, title="JaxFNE Manuscript (v0.5.13)", author="HN")
        pdf_out = target
    styles = getSampleStyleSheet()
    # set all styles to DejaVu to ensure embedding and Greek coverage; keep Symbol only for missing glyphs via fallback
    for sname in list(styles.byName.keys()):
        try:
            styles[sname].fontName = 'DejaVu'
        except Exception:
            pass
    # custom styles
    normal_style = styles['Normal']
    normal_style.fontName = 'DejaVu'
    normal_style.fontSize = 9
    normal_style.leading = 11
    # heading styles
    heading1_style = ParagraphStyle('Heading1_DejaVu', parent=styles['Heading1'], fontName='DejaVu', fontSize=14, leading=16, spaceAfter=8, keepWithNext=True)
    heading2_style = ParagraphStyle('Heading2_DejaVu', parent=styles['Heading2'], fontName='DejaVu', fontSize=11, leading=13, spaceAfter=6, keepWithNext=True)
    heading3_style = ParagraphStyle('Heading3_DejaVu', parent=styles['Heading3'], fontName='DejaVu', fontSize=10, leading=12, spaceAfter=4, keepWithNext=True)
    mono_style = ParagraphStyle('Mono7', parent=normal_style, fontName='DejaVuMono', fontSize=7, leading=8, leftIndent=6)
    eq_style = ParagraphStyle('EqMono', parent=mono_style, fontSize=8, leading=10)

    story = []
    # title
    story.append(Paragraph("JaxFNE Manuscript (v0.5.13)", heading1_style))
    story.append(Spacer(1, 12))

    blocks = re.split(r"\n\s*\n", injected)
    i = 0
    while i < len(blocks):
        block = blocks[i]
        stripped = block.strip()
        if not stripped:
            i += 1
            continue
        if stripped in ("---", "***", "___"):
            story.append(PageBreak())
            i += 1
            continue
        # Image + caption KeepTogether with aspect preserve
        if stripped.startswith("![]("):
            m = re.search(r"\(([^)]+)\)", block)
            caption_text = None
            if i + 1 < len(blocks) and blocks[i + 1].strip().startswith("*Figure"):
                caption_text = blocks[i + 1].strip()
            if not m:
                raise SystemExit(f"malformed figure embed: {stripped[:120]}")
            img = Path(m.group(1))
            if not img.exists():
                raise SystemExit(f"missing figure image: {img}")
            try:
                w_pt = 450.0
                h_pt = 300.0
                try:
                    from PIL import Image as PILImage
                except ImportError:
                    PILImage = None
                if PILImage is not None:
                    with PILImage.open(img) as im:
                        iw, ih = im.size
                        if iw and ih:
                            scale = min(w_pt / iw, h_pt / ih)
                            w_pt = iw * scale
                            h_pt = ih * scale
                img_flow = RLImage(str(img), width=w_pt, height=h_pt)
                img_flow.hAlign = 'CENTER'
                if caption_text is not None:
                    cap_inner = caption_text.strip().strip("*").strip()
                    cap_para = Paragraph(htmlmod.escape(cap_inner), normal_style)
                    story.append(KeepTogether([img_flow, Spacer(1, 6), cap_para, Spacer(1, 12)]))
                    i += 2
                    continue
                story.append(KeepTogether([img_flow, Spacer(1, 12)]))
                i += 1
                continue
            except Exception as exc:
                raise SystemExit(f"failed to embed figure {img}: {exc}") from exc
        # Headings
        if stripped.startswith("#"):
            level = len(stripped) - len(stripped.lstrip("#"))
            text = stripped.lstrip("#").strip()
            esc = _inline_markup(text)
            if level == 1:
                story.append(Paragraph(esc, heading1_style))
            elif level == 2:
                story.append(Paragraph(esc, heading2_style))
            else:
                story.append(Paragraph(esc, heading3_style))
            story.append(Spacer(1, 6))
            i += 1
            continue
        # Code fences -> split equations into separate Preformatted with DejaVuSansMono, no truncation, Greek via Unicode
        if "```" in block:
            parts_fence = block.split("```")
            for idx, part in enumerate(parts_fence):
                if idx % 2 == 1:
                    lines = part.splitlines()
                    # drop language identifier if first line is known language
                    if lines and lines[0].strip().lower() in ("text", "python", "json", "bash", "yaml", "markdown", "md"):
                        content = "\n".join(lines[1:])
                    else:
                        content = part
                    content = content.strip("\n")
                    if not content.strip():
                        continue
                    # Preserve internal newlines; split into separate Preformatted if multi-line equations
                    # Keep as one Preformatted to preserve line-breaks, but also ensure no truncation
                    story.append(Preformatted(content, eq_style))
                    story.append(Spacer(1, 6))
                else:
                    if part.strip():
                        for line in part.splitlines():
                            if line.strip():
                                story.append(Paragraph(_inline_markup(line.strip()), normal_style))
                                story.append(Spacer(1, 2))
            i += 1
            continue
        # Tables: strict Markdown pipe-table detection (must have separator row; never split prose |...|)
        if _is_markdown_table(block):
            lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
            from reportlab.lib import colors
            from reportlab.platypus import Table, TableStyle

            cell_style = ParagraphStyle('TableCell7', parent=normal_style, fontName='DejaVu', fontSize=6.8, leading=8.5)
            expected_cols = len(_split_table_row(lines[1]))
            rows = []
            for ln in lines:
                raw_cells = _split_table_row(ln)
                if all(re.fullmatch(r"[:\-\s]+", c or "-") for c in raw_cells):
                    continue
                if len(raw_cells) != expected_cols:
                    raise SystemExit(
                        f"malformed markdown table row ({len(raw_cells)} cells != {expected_cols}): {ln[:120]}"
                    )
                rows.append([Paragraph(_inline_markup(c), cell_style) for c in raw_cells])
            if rows:
                col_w = [doc.width / expected_cols] * expected_cols
                tbl = Table(rows, colWidths=col_w, repeatRows=1)
                tbl.setStyle(TableStyle([
                    ("GRID", (0, 0), (-1, -1), 0.35, colors.grey),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.whitesmoke),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 3),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                    ("TOPPADDING", (0, 0), (-1, -1), 2),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                ]))
                story.append(tbl)
                story.append(Spacer(1, 6))
                i += 1
                continue
        # Bullet / ordered list handling (join wrapped continuation lines onto previous item)
        if stripped.startswith("- ") or stripped.startswith("* ") or re.match(r"\d+\.\s", stripped):
            items: list[str] = []
            for line in block.splitlines():
                ls = line.strip()
                if not ls:
                    continue
                if ls.startswith("- ") or ls.startswith("* ") or re.match(r"\d+\.\s", ls) or not items:
                    items.append(ls)
                else:
                    items[-1] = f"{items[-1]} {ls}"
            for item in items:
                story.append(Paragraph(_inline_markup(item), normal_style))
                story.append(Spacer(1, 3))
            i += 1
            continue
        # Generic paragraph: no truncation, keep Δscience=0, replace single newlines with space for wrapping
        txt_single = re.sub(r"\s*\n\s*", " ", block.strip())
        if txt_single:
            story.append(Paragraph(_inline_markup(txt_single), normal_style))
            story.append(Spacer(1, 6))
        i += 1

    doc.build(story)
    # Determinism fix: patch CreationDate/ModDate/ID without shifting xref byte lengths.
    data = pdf_out.read_bytes()
    patched = _patch_pdf_determinism(data)
    if patched != data:
        pdf_out.write_bytes(patched)
    return pdf_out


def main() -> int:
    ap = argparse.ArgumentParser(description="Deterministic manuscript PDF build")
    ap.add_argument("--out", type=Path, default=Path("/tmp/manuscript.pdf"), help="output PDF/HTML path")
    ap.add_argument("--backend", choices=["auto", "reportlab", "pandoc"], default="auto", help="PDF backend: auto (default, guarantees .pdf suffix), reportlab (deterministic), pandoc (markdown→pdf/tex)")
    args = ap.parse_args()
    out = build(args.out, backend=args.backend)
    # Enforce suffix contract post-build
    if args.out.suffix.lower() == ".pdf" and out.suffix.lower() != ".pdf":
        raise SystemExit(f"backend contract violation: --out {args.out} requested .pdf but produced {out} (backend={args.backend})")
    print(f"wrote {out} {out.stat().st_size} bytes sha {sha256(out)[:8]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
