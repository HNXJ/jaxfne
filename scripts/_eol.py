"""Line-ending-preserving text writer for repository scripts."""

from __future__ import annotations

from pathlib import Path


def write_text_keep_eol(path: Path, text: str) -> None:
    """Write UTF-8 text preserving CRLF if the existing file uses CRLF, else LF."""
    eol = b"\r\n" if path.exists() and b"\r\n" in path.read_bytes() else b"\n"
    normalized = text.replace("\r\n", "\n")
    path.write_bytes(normalized.encode("utf-8").replace(b"\n", eol))
