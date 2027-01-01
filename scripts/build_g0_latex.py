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


BAD_LATEX_PATTERNS = (
    r"There were undefined references",
    r"There were undefined citations",
    r"Citation `[^']+' on page \d+ undefined",
    r"Reference `[^']+' on page \d+ undefined",
    r"LaTeX Warning: Label\(s\) may have changed",
    r"Rerun to get cross-references right",
    r"Missing character:",
    r"multiply-defined",
    r"Overfull \\hbox",
)


def _reject_json_constant(token: str) -> None:
    raise ValueError(f"invalid JSON constant {token!r}")


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def _load_strict_json(path: Path) -> dict:
    data = json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=_reject_json_constant,
        object_pairs_hook=_reject_duplicate_keys,
    )
    if not isinstance(data, dict):
        raise RuntimeError(f"Expected JSON object root in {path}, got {type(data).__name__}")
    return data


def _resolve_contained(root: Path, rel_path: object, label: str) -> Path:
    if not isinstance(rel_path, str) or not rel_path:
        raise RuntimeError(f"{label} must be a non-empty relative path string, got {rel_path!r}")
    if "\x00" in rel_path:
        raise RuntimeError(f"{label} contains NUL byte: {rel_path!r}")
    p = Path(rel_path)
    if p.is_absolute():
        raise RuntimeError(f"{label} must be repository-relative, got absolute path: {rel_path!r}")
    if ".." in p.parts:
        raise RuntimeError(f"{label} must not contain '..': {rel_path!r}")
    root_resolved = root.resolve()
    resolved = (root / p).resolve()
    if not resolved.is_relative_to(root_resolved):
        raise RuntimeError(f"{label} escapes root {root_resolved}: {rel_path!r}")
    return resolved


def _strip_latex_comments(text: str) -> str:
    """Drop LaTeX comments starting at the first unescaped ``%`` on each line."""
    out: list[str] = []
    for line in text.splitlines():
        match = re.search(r"(?<!\\)(?:\\\\)*%", line)
        if match is not None:
            line = line[:match.end() - 1]
        out.append(line)
    return "\n".join(out)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_figure_manifest(manifest_path: Path) -> None:
    """Verify all inputs and figures in g0_figure_manifest.json exist and match SHA-256 and byte size."""
    data = _load_strict_json(manifest_path)
    inputs = data.get("inputs")
    if not isinstance(inputs, dict) or not inputs:
        raise RuntimeError(f"No inputs recorded in {manifest_path}")
    for rel_path, expected_sha in inputs.items():
        if not isinstance(expected_sha, str):
            raise RuntimeError(f"Manifest input SHA for {rel_path!r} must be a string, got {expected_sha!r}")
        in_path = _resolve_contained(REPO_ROOT, rel_path, "Manifest input")
        if not in_path.is_file():
            raise FileNotFoundError(f"Missing manifest input: {in_path}")
        actual_sha = _sha256(in_path)
        if actual_sha != expected_sha:
            raise RuntimeError(
                f"Manifest input SHA mismatch for {rel_path}: expected {expected_sha}, got {actual_sha}"
            )

    figures = data.get("figures")
    if not isinstance(figures, dict) or not figures:
        raise RuntimeError(f"No figures recorded in {manifest_path}")
    for name, entry in figures.items():
        if not isinstance(entry, dict):
            raise RuntimeError(f"Manifest figure entry {name!r} must be an object, got {type(entry).__name__}")
        fig_path = _resolve_contained(REPO_ROOT, entry.get("path"), f"Manifest figure {name!r}")
        expected_bytes = entry.get("bytes")
        if not isinstance(expected_bytes, int) or isinstance(expected_bytes, bool) or expected_bytes < 0:
            raise RuntimeError(
                f"Manifest figure {name!r} bytes must be a non-negative int, got {expected_bytes!r}"
            )
        expected_sha = entry.get("sha256")
        if not isinstance(expected_sha, str):
            raise RuntimeError(f"Manifest figure {name!r} sha256 must be a string, got {expected_sha!r}")
        if not fig_path.is_file():
            raise FileNotFoundError(f"Missing manifest figure {name}: {fig_path}")
        actual_bytes = fig_path.stat().st_size
        actual_sha = _sha256(fig_path)
        if actual_bytes != expected_bytes or actual_sha != expected_sha:
            raise RuntimeError(
                f"Manifest mismatch for {name}: expected ({expected_bytes}, {expected_sha}), "
                f"got ({actual_bytes}, {actual_sha})"
            )


def _run(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, cwd=cwd, text=True, encoding="utf-8", errors="replace", capture_output=True)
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
        for pat in BAD_LATEX_PATTERNS:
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
        text = _strip_latex_comments(tf.read_text(encoding="utf-8", errors="replace"))
        for inc in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text):
            n_figs += 1
            fig_path = _resolve_contained(LATEX_DIR, inc, f"\\includegraphics target in {tf.name}")
            if not fig_path.is_file():
                found = False
                for ext in (".pdf", ".png", ".jpg", ".eps"):
                    cand = _resolve_contained(
                        LATEX_DIR, f"{inc}{ext}", f"\\includegraphics target in {tf.name}"
                    )
                    if cand.is_file():
                        found = True
                        break
                if not found:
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
