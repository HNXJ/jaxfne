#!/usr/bin/env python3
"""Deterministic LaTeX builder and provenance verifier for the G-0 manuscript."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
LATEX_DIR = REPO_ROOT / "artifacts" / "programme" / "paper" / "publication" / "g0_latex"
MANIFEST_PATH = LATEX_DIR / "figures" / "g0_figure_manifest.json"
DEFAULT_OUT = Path(tempfile.gettempdir()) / "g0_manuscript_revised_2026-12-07.pdf"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_figure_manifest(manifest_path: Path) -> None:
    """Verify all inputs and figures in g0_figure_manifest.json exist and match SHA-256 and byte size."""
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    inputs = data.get("inputs", {})
    if not inputs:
        raise RuntimeError(f"No inputs recorded in {manifest_path}")
    for rel_path, expected_sha in inputs.items():
        if Path(rel_path).is_absolute():
            raise RuntimeError(f"Manifest input must be repository-relative, got absolute path: {rel_path}")
        in_path = REPO_ROOT / rel_path
        if not in_path.is_file():
            raise FileNotFoundError(f"Missing manifest input: {in_path}")
        actual_sha = _sha256(in_path)
        if actual_sha != expected_sha:
            raise RuntimeError(
                f"Manifest input SHA mismatch for {rel_path}: expected {expected_sha}, got {actual_sha}"
            )

    figures = data.get("figures", {})
    if not figures:
        raise RuntimeError(f"No figures recorded in {manifest_path}")
    for name, entry in figures.items():
        fig_path = REPO_ROOT / entry["path"]
        if not fig_path.is_file():
            raise FileNotFoundError(f"Missing manifest figure {name}: {fig_path}")
        actual_bytes = fig_path.stat().st_size
        actual_sha = _sha256(fig_path)
        if actual_bytes != entry["bytes"] or actual_sha != entry["sha256"]:
            raise RuntimeError(
                f"Manifest mismatch for {name}: expected ({entry['bytes']}, {entry['sha256']}), "
                f"got ({actual_bytes}, {actual_sha})"
            )


def _run(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )
    return proc


def build_pdf(out_path: Path) -> tuple[int, str]:
    """Verify manifest, compile main.tex cleanly, check log and pdffonts, and write PDF."""
    verify_figure_manifest(MANIFEST_PATH)
    with tempfile.TemporaryDirectory(prefix="g0_latex_build_") as tmp:
        workdir = Path(tmp) / "g0_latex"
        shutil.copytree(LATEX_DIR, workdir)
        for cmd in (
            ["pdflatex", "-interaction=nonstopmode", "main.tex"],
            ["bibtex", "main"],
            ["pdflatex", "-interaction=nonstopmode", "main.tex"],
            ["pdflatex", "-interaction=nonstopmode", "main.tex"],
        ):
            _run(cmd, cwd=workdir)

        log_text = (workdir / "main.log").read_text(encoding="utf-8", errors="replace")
        bad_patterns = (
            r"There were undefined references",
            r"There were undefined citations",
            r"Citation `[^']+' on page \d+ undefined",
            r"Reference `[^']+' on page \d+ undefined",
            r"LaTeX Warning: Label\(s\) may have changed",
            r"Overfull \\hbox",
        )
        for pat in bad_patterns:
            if re.search(pat, log_text):
                raise RuntimeError(f"LaTeX log check failed on pattern {pat!r}")

        pdf_file = workdir / "main.pdf"
        if not pdf_file.is_file():
            raise FileNotFoundError(f"Expected compiled PDF missing: {pdf_file}")

        fonts_proc = _run(["pdffonts", str(pdf_file)], cwd=workdir)
        if re.search(r"\bType 3\b", fonts_proc.stdout):
            raise RuntimeError(f"Type 3 font detected in compiled PDF:\n{fonts_proc.stdout}")

        out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pdf_file, out_path)
        return out_path.stat().st_size, _sha256(out_path)


def check_static_manuscript() -> tuple[int, int]:
    """Read-only static consistency check: manifest, \\includegraphics targets, and \\cite keys."""
    verify_figure_manifest(MANIFEST_PATH)
    tex_files = sorted(LATEX_DIR.glob("*.tex"))
    bib_files = sorted(LATEX_DIR.glob("*.bib"))
    bib_keys: set[str] = set()
    for bf in bib_files:
        text = bf.read_text(encoding="utf-8", errors="replace")
        bib_keys.update(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", text))

    n_figs = 0
    cite_keys: set[str] = set()
    for tf in tex_files:
        text = tf.read_text(encoding="utf-8", errors="replace")
        for inc in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text):
            n_figs += 1
            fig_path = LATEX_DIR / inc
            if not fig_path.is_file() and not any(
                (LATEX_DIR / f"{inc}{ext}").is_file() for ext in (".pdf", ".png", ".jpg", ".eps")
            ):
                raise FileNotFoundError(f"Missing \\includegraphics target {inc!r} in {tf.name}")
        for grp in re.findall(r"\\cite\w*(?:\[[^\]]*\])*\{([^}]+)\}", text):
            for k in grp.split(","):
                k = k.strip()
                if k:
                    cite_keys.add(k)

    missing_cites = sorted(cite_keys - bib_keys)
    if missing_cites:
        raise RuntimeError(f"Undefined citation key(s) in {LATEX_DIR}: {missing_cites}")
    return n_figs, len(cite_keys)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build and verify the G-0 LaTeX manuscript PDF.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output PDF path.")
    parser.add_argument(
        "--check-static",
        action="store_true",
        help="Read-only check of figure manifest, \\includegraphics paths, and \\cite keys.",
    )
    args = parser.parse_args()
    if args.check_static:
        n_figs, n_cites = check_static_manuscript()
        print(f"G-0 static check OK ({n_figs} figures, {n_cites} unique citations)")
        return 0
    nbytes, digest = build_pdf(args.out)
    print(f"Built G-0 PDF -> {args.out} ({nbytes} bytes, sha256={digest})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
