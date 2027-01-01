"""Spectral plotting submodules for jaxfne/vis.

NumPy-isolated graphics for power spectral density (PSD) and spectrograms.
"""
from __future__ import annotations

from typing import Any

import jax
import numpy as np
from scipy import signal

from .core import (
    FigureResult,
    _validate_positive_real,
    prepare_static_plot_matrix,
    require_matplotlib,
    welch_psd,
)


def plot_spectrogram_profiles(lfp_signals_tensor: jax.Array, time_steps: np.ndarray) -> Any:
    """Renders a real spectrogram computed from a raw LFP-proxy tensor.

    ``lfp_signals_tensor`` is expected as ``(n_steps,)`` or ``(n_channels,
    n_steps)`` (the first channel is used if multi-channel). ``time_steps``
    gives the sample times in ms, used to derive the sampling rate for
    :func:`scipy.signal.spectrogram`.
    """
    require_matplotlib()
    import matplotlib.pyplot as plt

    static_lfp_matrix = np.asarray(jax.device_get(lfp_signals_tensor))
    trace = static_lfp_matrix if static_lfp_matrix.ndim == 1 else static_lfp_matrix[0]
    if trace.size == 0 or not np.all(np.isfinite(trace)):
        raise ValueError("lfp_signals_tensor must be non-empty and finite")

    time_arr = np.asarray(time_steps, dtype=float)
    if time_arr.size < 2 or not np.all(np.isfinite(time_arr)):
        raise ValueError("time_steps must contain at least 2 finite samples")
    dt_ms = float(np.median(np.diff(time_arr)))
    if not np.isfinite(dt_ms) or dt_ms <= 0.0:
        raise ValueError(f"time_steps must have positive median step dt_ms, got {dt_ms!r}")
    fs_hz = 1000.0 / dt_ms

    nperseg = min(256, max(1, trace.shape[0] // 4))
    freqs, times_s, sxx = signal.spectrogram(trace, fs=fs_hz, nperseg=nperseg)

    fig, ax = plt.subplots(figsize=(10, 4))
    pcm = ax.pcolormesh(times_s * 1000.0, freqs, 10 * np.log10(sxx + 1e-20), shading="auto", cmap="viridis")
    fig.colorbar(pcm, ax=ax, label="Power (dB, proxy)")
    ax.set_title("Simulated LFP Spectrogram Profiles (proxy)")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Frequency (Hz)")
    return fig


def psd(signals: Any, **kwargs: Any) -> Any:
    """Plot Power Spectral Density."""
    require_matplotlib()
    import matplotlib.pyplot as plt

    dt_ms = kwargs.pop("dt_ms", None)

    if hasattr(signals, "field") and signals.field is not None:
        data = prepare_static_plot_matrix(signals.field.lfp_proxy)
        if dt_ms is None:
            meta = getattr(signals, "metadata", {})
            dt_ms = meta.get("dt_ms", 0.1) if isinstance(meta, dict) else 0.1
    elif isinstance(signals, dict) and "lfp_proxy" in signals:
        data = prepare_static_plot_matrix(signals["lfp_proxy"])
        if dt_ms is None:
            meta = signals.get("metadata", {})
            dt_ms = meta.get("dt_ms", 0.1) if isinstance(meta, dict) else 0.1
    elif hasattr(signals, "lfp_proxy"):
        data = prepare_static_plot_matrix(signals.lfp_proxy)
        if dt_ms is None:
            dt_ms = 0.1
    else:
        data = prepare_static_plot_matrix(signals)
        if dt_ms is None:
            dt_ms = 0.1

    dt_ms_f = _validate_positive_real(dt_ms, "dt_ms")
    fs = 1000.0 / dt_ms_f
    freqs, psds = welch_psd(data, fs, nperseg=256)

    fig = plt.figure(**kwargs)
    ax = fig.add_subplot(111)

    if psds.ndim > 1:
        mean_psd = np.mean(psds, axis=1)
    else:
        mean_psd = psds

    ax.loglog(freqs, mean_psd, c="#7048e8", lw=1.5)
    ax.set_title("Simulated LFP Power Spectral Density Proxy", fontsize=12, fontweight="bold")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Power (proxy)")
    ax.grid(True, which="both", linestyle="--", alpha=0.3)
    return fig


def psd_with_meta(signals: Any, **kwargs: Any) -> FigureResult:
    """Plot PSD with JSON-safe metadata container."""
    fig = psd(signals, **kwargs)
    return FigureResult(fig, {"plot_type": "psd", "proxy_safe": True})


def spectrogram(signals: Any, **kwargs: Any) -> Any:
    """Plot Spectrogram heatmap."""
    require_matplotlib()
    import matplotlib.pyplot as plt

    dt_ms = kwargs.pop("dt_ms", None)

    if hasattr(signals, "field") and signals.field is not None:
        data = prepare_static_plot_matrix(signals.field.lfp_proxy)
        if dt_ms is None:
            meta = getattr(signals, "metadata", {})
            dt_ms = meta.get("dt_ms", 0.1) if isinstance(meta, dict) else 0.1
    elif isinstance(signals, dict) and "lfp_proxy" in signals:
        data = prepare_static_plot_matrix(signals["lfp_proxy"])
        if dt_ms is None:
            meta = signals.get("metadata", {})
            dt_ms = meta.get("dt_ms", 0.1) if isinstance(meta, dict) else 0.1
    elif hasattr(signals, "lfp_proxy"):
        data = prepare_static_plot_matrix(signals.lfp_proxy)
        if dt_ms is None:
            dt_ms = 0.1
    else:
        data = prepare_static_plot_matrix(signals)
        if dt_ms is None:
            dt_ms = 0.1

    dt_ms_f = _validate_positive_real(dt_ms, "dt_ms")
    fs = 1000.0 / dt_ms_f
    if data.ndim > 1 and data.shape[1] == 0:
        raise ValueError("spectrogram requires a non-empty 1D or 2D signal")
    x = np.asarray(data[:, 0] if data.ndim > 1 else data)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("spectrogram requires a non-empty 1D or 2D signal")
    if not np.all(np.isfinite(x)):
        raise ValueError("spectrogram signal must be finite")
    if x.shape[0] < 2:
        raise ValueError("spectrogram requires at least 2 samples")
    nperseg = min(128, int(x.shape[0]))
    f, t_spec, Sxx = signal.spectrogram(x, fs=fs, nperseg=nperseg)

    fig = plt.figure(**kwargs)
    ax = fig.add_subplot(111)

    im = ax.pcolormesh(t_spec * 1000.0, f, 10 * np.log10(Sxx + 1e-10), cmap="magma", shading="gouraud")
    ax.set_title("Simulated Spectrogram Time-Frequency Proxy", fontsize=12, fontweight="bold")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Frequency (Hz)")
    fig.colorbar(im, ax=ax, label="Power (dB)")
    return fig


def spectrogram_with_meta(signals: Any, **kwargs: Any) -> FigureResult:
    """Plot spectrogram with JSON-safe metadata container."""
    fig = spectrogram(signals, **kwargs)
    return FigureResult(fig, {"plot_type": "spectrogram", "proxy_safe": True})


def windowed_band_power(
    window_labels: Any,
    band_values: dict,
    **kwargs: Any,
) -> Any:
    """Plot a grouped bar chart of named proxy band-power values across labeled windows.

    Parameters
    ----------
    window_labels:
        Sequence of window names (e.g. ``["baseline", "event", "post"]``).
    band_values:
        Mapping of band name -> sequence of proxy power values aligned with
        ``window_labels`` (e.g. ``{"alpha_beta_proxy_power": [...], "gamma_proxy_power": [...]}``).
        One subplot is generated per band.
    """
    require_matplotlib()
    import matplotlib.pyplot as plt

    figsize = kwargs.pop("figsize", (6 * max(len(band_values), 1), 5))
    colors = kwargs.pop("colors", None)
    if colors is not None:
        if isinstance(colors, str):
            colors = [colors]
        elif isinstance(colors, (bytes, bytearray)):
            raise ValueError(f"colors must be a sequence of color strings, got {colors!r}")
        else:
            colors = list(colors)

    labels = list(window_labels)
    band_names = list(band_values.keys())
    n_bands = max(len(band_names), 1)

    fig, axes = plt.subplots(1, n_bands, figsize=figsize)
    if n_bands == 1:
        axes = [axes]

    default_colors = ["steelblue", "coral", "seagreen", "purple"]
    for i, band_name in enumerate(band_names):
        ax = axes[i]
        values = prepare_static_plot_matrix(np.asarray(band_values[band_name], dtype=float))
        color = colors[i % len(colors)] if colors else default_colors[i % len(default_colors)]
        ax.bar(labels, values, color=color, alpha=0.7)
        ax.set_ylabel(band_name)
        ax.set_title(f"Windowed proxy power: {band_name}")
        ax.tick_params(axis="x", rotation=45)

    fig.tight_layout()
    return fig
