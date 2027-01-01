"""Opt-in persistent JAX compilation cache.

JAX can store compiled programs on disk and reuse them in later processes, which
removes most of the compile time of a repeated construction. It is off unless
:func:`enable_compilation_cache` is called.
"""

from __future__ import annotations

import importlib.util
import math
import os
import stat
import threading
import warnings
from pathlib import Path
from typing import Any

import jax

__all__ = ["enable_compilation_cache"]

_DEFAULT_MAX_SIZE_BYTES = 2 * 1024**3
_CACHE_CONFIG_LOCK = threading.Lock()


def _filelock_available() -> bool:
    return importlib.util.find_spec("filelock") is not None


def _default_cache_dir() -> Path:
    home = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return Path(home) / "jaxfne" / "jax_compilation_cache"


def _private_cache_dir(cache_dir: "str | os.PathLike[str] | None") -> Path:
    """Create the folder with mode 0700, or accept an existing one only the user can write to."""
    raw = Path(cache_dir).expanduser() if cache_dir is not None else _default_cache_dir()
    path = Path(os.path.normpath(raw.absolute()))
    missing = []
    for folder in (path, *path.parents):
        if folder.is_symlink() and not folder.exists():
            raise FileNotFoundError(f"compilation cache path contains a dangling symlink: {folder}")
        if folder.exists():
            break
        missing.append(folder)
    created = False  # true only when this process made the folder itself
    for folder in reversed(missing):  # mkdir(parents=True) would give the parents the default mode
        try:
            folder.mkdir(mode=0o700)
        except FileExistsError:  # another process made it first: it is checked like any existing folder
            continue
        if os.name == "posix":
            os.chmod(folder, 0o700)  # the process umask can only remove bits from the mkdir mode
        created = created or folder == path
    info = os.stat(path)
    if not stat.S_ISDIR(info.st_mode):
        raise NotADirectoryError(f"compilation cache path is not a folder: {path}")
    if os.name == "posix":
        if not created and (info.st_uid != os.getuid() or info.st_mode & (stat.S_IWGRP | stat.S_IWOTH)):
            raise PermissionError(
                f"compilation cache folder {path} is writable by other users or owned by another user; "
                "use a folder only you can write to (for example chmod 700)"
            )
        reported = set()
        for chain in dict.fromkeys((path, path.resolve())):  # the path as given, and where its links lead
            for parent in chain.parents:
                mode = os.stat(parent).st_mode
                if mode & (stat.S_IWGRP | stat.S_IWOTH) and not mode & stat.S_ISVTX:
                    if parent not in reported:
                        reported.add(parent)
                        warnings.warn(
                            f"folder {parent} above the compilation cache is writable by other users; they "
                            f"can replace {path} and so make your process run code",
                            UserWarning,
                            stacklevel=3,
                        )
                    break
    return path


def enable_compilation_cache(
    cache_dir: "str | os.PathLike[str] | None" = None,
    *,
    max_size_bytes: int = _DEFAULT_MAX_SIZE_BYTES,
    min_compile_time_secs: float = 0.0,
) -> dict[str, Any]:
    """Turn on JAX's persistent compilation cache for this process.

    Compiled programs are written to ``cache_dir`` and reused by later processes
    that run the same code on the same JAX version and hardware. Call it before
    the first computation; a later call (or a cache already set through
    ``JAX_COMPILATION_CACHE_DIR``) moves the cache to the new folder and limit.
    Nothing is cached unless this is called.

    Needs the ``filelock`` package, which JAX uses to enforce the size limit.

    Security: cached entries are compiled executables that JAX loads and runs
    without checking where they came from. Anyone who can write to the folder can
    make your process run code. Use a folder only you can write to. A new folder
    is created with mode ``0700``; an existing folder that is owned by another
    user or writable by group or others is refused (POSIX). Missing parent
    folders are created with mode ``0700`` as well; an existing parent that group
    or others can write to, without the sticky bit, gives a ``UserWarning``,
    because its writers can replace the cache folder; the parents of the path with its
    links resolved are checked as well.

    Parameters
    ----------
    cache_dir : path or None
        Folder for the cache. ``None`` uses ``jaxfne/jax_compilation_cache``
        under ``$XDG_CACHE_HOME`` (default ``~/.cache``).
    max_size_bytes : int, default 2 GiB
        Size limit of the folder; JAX evicts the least recently used entries
        beyond it. Must be a positive integer.
    min_compile_time_secs : float, default 0.0
        Only programs that took at least this long to compile are stored; the
        default stores every program.

    Returns
    -------
    dict
        ``cache_dir``, ``max_size_bytes``, ``min_compile_time_secs`` and ``status``.
    """
    if isinstance(max_size_bytes, bool) or not isinstance(max_size_bytes, int) or max_size_bytes <= 0:
        raise ValueError(f"max_size_bytes must be a positive integer, got {max_size_bytes!r}")
    if isinstance(min_compile_time_secs, bool) or not isinstance(min_compile_time_secs, (int, float)):
        raise ValueError(f"min_compile_time_secs must be a finite number >= 0, got {min_compile_time_secs!r}")
    try:
        min_compile_time = float(min_compile_time_secs)
    except OverflowError as exc:
        raise ValueError(f"min_compile_time_secs must be a finite number >= 0, got {min_compile_time_secs!r}") from exc
    if not math.isfinite(min_compile_time) or min_compile_time < 0.0:
        raise ValueError(f"min_compile_time_secs must be a finite number >= 0, got {min_compile_time_secs!r}")
    if not hasattr(jax.config, "jax_compilation_cache_max_size"):
        raise RuntimeError(
            f"jax {jax.__version__} has no compilation cache size limit; upgrade JAX to use enable_compilation_cache"
        )
    if not _filelock_available():
        raise ImportError(
            "enable_compilation_cache sets a size limit, which JAX enforces with the `filelock` "
            "package; install it (pip install filelock)"
        )
    path = _private_cache_dir(cache_dir)
    config_keys = (
        "jax_compilation_cache_dir",
        "jax_persistent_cache_min_compile_time_secs",
        "jax_compilation_cache_max_size",
        "jax_enable_compilation_cache",
    )
    with _CACHE_CONFIG_LOCK:
        prev = {key: getattr(jax.config, key) for key in config_keys}
        try:
            jax.config.update("jax_compilation_cache_dir", str(path))
            jax.config.update("jax_persistent_cache_min_compile_time_secs", min_compile_time)
            jax.config.update("jax_compilation_cache_max_size", int(max_size_bytes))
            jax.config.update("jax_enable_compilation_cache", True)
            # JAX opens its cache once and keeps it; reset it so a cache that was already
            # active (an earlier call, or JAX_COMPILATION_CACHE_DIR) moves to this folder and limit.
            from jax.experimental.compilation_cache import compilation_cache as _jax_cache

            _jax_cache.reset_cache()
        except BaseException:
            for key, value in prev.items():
                try:
                    jax.config.update(key, value)
                except Exception:
                    pass
            raise
    return {
        "cache_dir": str(path),
        "max_size_bytes": int(max_size_bytes),
        "min_compile_time_secs": min_compile_time,
        "status": "enabled",
    }
