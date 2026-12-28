"""Runtime policy for splitting stored-value tests (HN ruling, 2026-12-25).

Stored values (sha256 digests, tight float pins) are exact on the CPU type and
JAX version that recorded them: Linux x86_64 CPU without ``--xla_cpu_max_isa``
disabling FMA (when the flag repeats, the last one counts), and ``jax < 0.12``
(i.e. 0.10.x / 0.11.x). An unparsable jax version selects the strict branch.
On non-recording targets (no-FMA AVX, macOS/ARM, non-CPU backend, or
``jax >= 0.12``), tests keep exact spikes (raster hashes included)/counts/
shapes/topology and apply a measured rounding bound to floats, demonstrated to
catch planted errors. A data path whose spike times move on such a target fails
there.
"""

from __future__ import annotations

import os
import platform
import re

import jax

_NON_FMA_ISAS = frozenset({"SSE", "SSE2", "SSE3", "SSSE3", "SSE4_1", "SSE4_2", "AVX"})
_XLA_ISA_RE = re.compile(r"--xla_cpu_max_isa=([A-Za-z0-9_]+)")
_JAX_VER_RE = re.compile(r"^(\d+)\.(\d+)")


def _parse_jax_major_minor(version: str) -> tuple[int, int] | None:
    match = _JAX_VER_RE.match(version.strip())
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


def _xla_disables_fma(xla_flags: str) -> bool:
    isas = _XLA_ISA_RE.findall(xla_flags)
    return bool(isas) and isas[-1].upper() in _NON_FMA_ISAS


def is_recording_target(
    *,
    system: str | None = None,
    machine: str | None = None,
    backend: str | None = None,
    jax_version: str | None = None,
    xla_flags: str | None = None,
) -> bool:
    """Return True iff the runtime matches the stored-value recording target."""
    sys_name = platform.system() if system is None else system
    mach = platform.machine() if machine is None else machine
    bck = jax.default_backend() if backend is None else backend
    ver = jax.__version__ if jax_version is None else jax_version
    flags = os.environ.get("XLA_FLAGS", "") if xla_flags is None else xla_flags

    if sys_name != "Linux":
        return False
    if mach not in {"x86_64", "AMD64"}:
        return False
    if bck != "cpu":
        return False
    if _xla_disables_fma(flags):
        return False
    parsed = _parse_jax_major_minor(ver)
    if parsed is None:
        return True
    major, minor = parsed
    return major == 0 and 0 < minor < 12
