"""Stimulus generation for jaxfne."""

from __future__ import annotations
import jax.numpy as jnp
import numpy as np

from ._runtime_config import is_finite_real_scalar

def triangular_drive(
    duration_ms: float,
    dt_ms: float,
    freq_hz: float = 6.0,
    amplitude: float = 5.0,
) -> jnp.ndarray:
    """Generates a triangular drive trace.

    Fully deterministic given ``duration_ms``/``dt_ms``/``freq_hz``/``amplitude``
    -- there is no stochastic element, so this takes no PRNG key or seed.

    Args:
        duration_ms: Total stimulus duration in milliseconds.
        dt_ms: Simulation timestep in milliseconds.
        freq_hz: Wave frequency in Hz (default 6.0 Hz).
        amplitude: Peak amplitude.

    Returns:
        jnp.ndarray: Triangular drive signal.
    """
    for name, value in (
        ("duration_ms", duration_ms),
        ("dt_ms", dt_ms),
        ("freq_hz", freq_hz),
        ("amplitude", amplitude),
    ):
        if not is_finite_real_scalar(value):
            raise ValueError(
                f"triangular_drive {name} must be a finite real scalar; got {value!r}."
            )
    duration_f = float(duration_ms)
    dt_f = float(dt_ms)
    freq_f = float(freq_hz)
    amp_f = float(amplitude)
    if duration_f <= 0.0:
        raise ValueError(f"triangular_drive duration_ms must be > 0; got {duration_ms!r}.")
    if dt_f <= 0.0:
        raise ValueError(f"triangular_drive dt_ms must be > 0; got {dt_ms!r}.")
    if freq_f <= 0.0:
        raise ValueError(f"triangular_drive freq_hz must be > 0; got {freq_hz!r}.")
    span = duration_f / dt_f
    if not np.isfinite(span):
        raise ValueError(
            f"triangular_drive duration_ms / dt_ms must be finite; "
            f"got duration_ms={duration_ms!r}, dt_ms={dt_ms!r}."
        )
    if abs(span - round(span)) > 1e-9 * max(1.0, span):
        raise ValueError(
            f"duration_ms={duration_ms} is not a whole number of dt_ms={dt_ms} steps: "
            f"the drive would silently drop the remainder (minor batch). "
            f"Adjust duration_ms to {round(span) * dt_ms}."
        )
    n_steps = int(round(span))
    if n_steps < 1:
        raise ValueError(
            f"triangular_drive requires at least 1 step "
            f"(duration_ms={duration_ms!r}, dt_ms={dt_ms!r})."
        )
    t = np.arange(n_steps) * dt_f / 1000.0  # seconds
    period = 1.0 / freq_f
    # Triangular wave formula centered around 0 in [-amplitude, amplitude]
    phase = t / period - np.floor(t / period + 0.5)
    wave = 2.0 * np.abs(2.0 * phase)
    drive = amp_f * (wave - 1.0)
    return jnp.array(drive)
