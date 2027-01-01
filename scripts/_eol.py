"""Line-ending-preserving and atomic file writers for repository scripts."""

from __future__ import annotations

import os
import stat
import tempfile
from pathlib import Path


def write_bytes(path: Path, data: bytes) -> None:
    """Atomically write exact bytes to ``path``, refusing symlinks and preserving mode."""
    target = Path(path)
    if target.is_symlink():
        raise ValueError(f"Refusing to write through symlink: {target}")
    existing_mode: int | None = None
    if target.exists():
        existing_mode = stat.S_IMODE(target.lstat().st_mode)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
    )
    tmp_path = Path(tmp_name)
    fd_owned = False
    try:
        stream = os.fdopen(fd, "wb")
        fd_owned = True
        with stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if existing_mode is not None:
            os.chmod(tmp_path, existing_mode)
        if target.is_symlink():
            raise ValueError(f"Refusing to replace symlink: {target}")
        os.replace(tmp_path, target)
    except BaseException:
        if not fd_owned:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def write_text_keep_eol(path: Path, text: str) -> None:
    """Atomically write UTF-8 text preserving CRLF if the existing file uses CRLF, else LF."""
    target = Path(path)
    if target.is_symlink():
        raise ValueError(f"Refusing to write through symlink: {target}")
    eol = b"\r\n" if target.exists() and b"\r\n" in target.read_bytes() else b"\n"
    normalized = text.replace("\r\n", "\n")
    write_bytes(target, normalized.encode("utf-8").replace(b"\n", eol))
