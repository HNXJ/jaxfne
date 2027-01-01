"""Core visualization utilities and metadata containers for jaxfne/vis.

Evaluated as an uncalibrated computational scaffold.
Outputs are handled as a structured simulation proxy (amplitude_claim_allowed=False).
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import Any
import jax
import numpy as np

from jaxfne.analysis.metrics import _validate_bin_steps


def _validate_finite_real(value: Any, name: str) -> float:
    """Validate and coerce a real finite scalar, rejecting bool/complex/bytes/str."""
    if isinstance(value, (bool, np.bool_, str, bytes, bytearray, complex, np.complexfloating)):
        raise ValueError(f"{name} must be a finite real number; got {value!r}")
    if isinstance(value, (np.ndarray, np.generic, jax.Array)):
        if getattr(value, "ndim", 0) != 0 or value.dtype.kind not in ("i", "u", "f"):
            raise ValueError(f"{name} must be a finite real scalar; got {value!r}")
        value = value.item()
    if isinstance(value, (bool, np.bool_, complex, np.complexfloating)):
        raise ValueError(f"{name} must be a finite real number; got {value!r}")
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite real number; got {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite; got {value!r}")
    return out


def _validate_positive_real(value: Any, name: str) -> float:
    """Validate and coerce a strictly positive finite real scalar."""
    out = _validate_finite_real(value, name)
    if out <= 0.0:
        raise ValueError(f"{name} must be positive and finite; got {value!r}")
    return out


def _safe_scale(arr: Any) -> float:
    """Return a positive finite std scale for stacked trace plotting, or 1.0."""
    arr_np = np.asarray(arr)
    finite = arr_np[np.isfinite(arr_np)]
    if finite.size == 0:
        return 1.0
    scale = float(np.std(finite))
    if not math.isfinite(scale) or scale <= 0.0:
        return 1.0
    return scale


def _safe_abs_max(arr: Any, floor: float = 1e-12) -> float:
    """Return max absolute value over finite entries, floored, or 1.0 if none finite."""
    arr_np = np.asarray(arr)
    finite = arr_np[np.isfinite(arr_np)]
    if finite.size == 0:
        return 1.0
    peak = float(np.max(np.abs(finite)))
    if not math.isfinite(peak):
        return 1.0
    return peak if peak >= floor else floor


@dataclass(frozen=True)
class FigureResult:
    """Rich container holding a matplotlib figure and JSON-safe metadata.

    Evaluated as an uncalibrated computational scaffold.
    """

    fig: Any
    metadata: dict[str, Any]


def require_matplotlib() -> None:
    """Raise ImportError if matplotlib is not available."""
    import importlib.util

    if importlib.util.find_spec("matplotlib") is None:
        raise ImportError(
            "The visualization features require the optional dependency 'matplotlib'. "
            "Please install it via `pip install matplotlib` or `pip install jaxfne[viz]`."
        )


def close_all() -> None:
    """Close all open matplotlib figures (``plt.close("all")``).

    The one matplotlib call every caller needs that isn't "render a figure" --
    exists so scripts/examples never need a raw ``import matplotlib.pyplot``
    just for cleanup. Lazily imports matplotlib; no-op if it's not installed.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    plt.close("all")


def prepare_static_plot_matrix(arr: Any) -> Any:
    """Extracts JAX or NumPy arrays safely to a static NumPy array on the host.

    Protects trace compilation context by forcing immediate device-to-host transfer.
    """
    if arr is None:
        return None
    try:
        # Check if the array is an accelerator array (has a device method or attribute)
        if hasattr(arr, "device") or hasattr(arr, "device_buffer"):
            return np.asarray(jax.device_get(arr))
    except Exception:
        pass
    return np.asarray(arr)


def is_E_cell_type(cell_type: str) -> bool:
    """True for excitatory class labels (shared viewer helper)."""
    return str(cell_type) == "E"


def get_time_ms(signals: Any, default_len: int) -> np.ndarray:
    """Time axis for a Signals-like or dict payload (shared viewer helper).

    Falls back to ``np.arange(default_len)`` (sample indices, NOT
    milliseconds) when the payload carries no ``time_ms``. Callers must use
    :func:`time_axis` so the axis label reflects which case applied.
    """
    time_raw = getattr(signals, "time_ms", None)
    if time_raw is None and isinstance(signals, dict):
        time_raw = signals.get("time_ms")
    time_ms = prepare_static_plot_matrix(time_raw)
    if time_ms is None:
        return np.arange(default_len)
    return time_ms


_MS_LABEL = "Time (ms)"
_INDEX_LABEL = "Time step index"


def time_axis(signals: Any, default_len: int) -> tuple[np.ndarray, str]:
    """Time axis plus the honest axis label.

    Returns ``(axis, label)`` where ``label`` is ``"Time (ms)"`` when the
    payload carries ``time_ms`` and ``"Time step index"`` when falling back
    to sample indices. Use this instead of :func:`get_time_ms` + a hardcoded
    ``"Time (ms)"`` label (P3: index data labeled as ms).
    """
    time_raw = getattr(signals, "time_ms", None)
    if time_raw is None and isinstance(signals, dict):
        time_raw = signals.get("time_ms")
    time_ms = prepare_static_plot_matrix(time_raw)
    if time_ms is None:
        return np.arange(default_len), _INDEX_LABEL
    return time_ms, _MS_LABEL


def binned_population_rate_hz(
    spikes: Any, dt_ms: float, bin_ms: float = 10.0
) -> tuple[np.ndarray, np.ndarray]:
    """Population mean firing rate (Hz) in non-overlapping bins.

    Canonical numeric contract shared by the matplotlib
    (:func:`jaxfne.vis.traces.rate`) and Plotly
    (:func:`jaxfne.vis.plotly.raster.plot_population_rates`) renderers (P5):
    ``rate = mean over units and steps in bin * (1000 / dt_ms)``. ``spikes``
    is ``(n_steps, n_units)``. Returns ``    (centers_ms, rate_hz)`` with centers
    relative to the first sample. ``bin_ms`` must be a positive multiple of
    ``dt_ms``. Short inputs (``T < bin_steps``) yield one
    bin over the available steps (overall mean, as in the tutorials).
    Input dtype is preserved through the reduction (no float32→float64 upcast).
    """
    arr = np.asarray(spikes)
    if arr.ndim != 2:
        raise ValueError(f"binned_population_rate_hz expects (n_steps, n_units), got {arr.shape}")
    dt_ms_f = _validate_positive_real(dt_ms, "dt_ms")
    bin_ms_f = _validate_positive_real(bin_ms, "bin_ms")
    n_steps, n_units = arr.shape
    # The time grid is float32, so dt read back from it carries ~1e-8 relative error.
    bin_steps = _validate_bin_steps(bin_ms_f, dt_ms_f, name="bin_ms", rel_tol=1e-6)
    out_dtype = np.dtype(arr.dtype) if np.issubdtype(arr.dtype, np.floating) else np.dtype(np.float64)
    if n_steps == 0 or n_units == 0:
        return np.empty(0, dtype=out_dtype), np.empty(0, dtype=out_dtype)
    n_bins = n_steps // bin_steps
    inv_dt_s = out_dtype.type(1000.0 / dt_ms_f)
    if n_bins == 0:
        mean_val = arr.mean(dtype=out_dtype)
        return (
            np.array([0.5 * n_steps * dt_ms_f], dtype=out_dtype),
            np.array([mean_val * inv_dt_s], dtype=out_dtype),
        )
    trimmed = arr[: n_bins * bin_steps]
    per_bin = trimmed.reshape(n_bins, bin_steps, -1).mean(axis=(1, 2), dtype=out_dtype)
    rate_hz = per_bin * inv_dt_s
    centers_ms = (
        (np.arange(n_bins, dtype=out_dtype) + out_dtype.type(0.5))
        * out_dtype.type(bin_steps * dt_ms_f)
    )
    return centers_ms, rate_hz


@functools.lru_cache(maxsize=1)
def _jnwb_compute_psd():
    """``jnwb.compute_psd`` if jnwb is installed and takes ``axis`` and ``nperseg``, else None.

    Probed once per process. Any failure (jnwb absent, broken on this interpreter,
    or a signature that cannot be read) leaves the local path, which is exact.
    """
    import inspect

    try:
        import jnwb

        fn = jnwb.compute_psd
        params = inspect.signature(fn).parameters
    except Exception:
        return None
    return fn if {"axis", "nperseg"} <= set(params) else None


def welch_psd(
    x: Any, fs_hz: float, *, nperseg: int = 256, freq_max_hz: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Shared Welch PSD along axis 0 (P5 canonical spectral contract).

    ``nperseg`` is clamped to the input length (scipy degrades gracefully;
    Item-9 probe 6 refuted the tiny-T crash). Returns ``(freqs, pxx)``.
    Input dtype is preserved (scipy keeps float32→float32); no upcast.

    Finite float64 input with a segment of at least 2 is computed by
    ``jnwb.compute_psd`` when the installed jnwb takes ``nperseg`` (item 0d,
    option A, 2026-09-30); it makes the same ``scipy.signal.welch`` call, so
    the result is bit-identical. Other input stays here: jnwb upcasts to
    float64 and refuses non-finite or 1-sample traces.
    """
    from scipy import signal as _signal

    arr = np.asarray(x)
    if arr.ndim < 1:
        raise ValueError(f"welch_psd requires at least a 1D array, got shape {arr.shape}")
    if arr.shape[0] < 1:
        raise ValueError("welch_psd needs at least one sample along axis 0")
    fs_hz_f = _validate_positive_real(fs_hz, "fs_hz")
    if (
        isinstance(nperseg, (bool, np.bool_))
        or (isinstance(nperseg, (np.ndarray, np.generic, jax.Array)) and nperseg.dtype.kind == "b")
        or not isinstance(nperseg, (int, np.integer))
    ):
        raise ValueError(f"nperseg must be a positive integer; got {nperseg!r}")
    nperseg_i = int(nperseg)
    if nperseg_i < 1:
        raise ValueError(f"nperseg must be >= 1; got {nperseg!r}")
    freq_max_f: float | None = None
    if freq_max_hz is not None:
        freq_max_f = _validate_finite_real(freq_max_hz, "freq_max_hz")
        if freq_max_f < 0.0:
            raise ValueError(f"freq_max_hz must be non-negative; got {freq_max_hz!r}")
    seg = min(nperseg_i, int(arr.shape[0]))
    psd = _jnwb_compute_psd() if arr.dtype == np.float64 and seg >= 2 else None
    if psd is not None and np.all(np.isfinite(arr)):
        freqs, pxx = psd(arr, fs_hz_f, axis=0, nperseg=seg)
    else:
        freqs, pxx = _signal.welch(arr, fs=fs_hz_f, axis=0, nperseg=seg)
    if freq_max_f is not None:
        keep = freqs <= freq_max_f
        freqs, pxx = freqs[keep], pxx[keep]
    return freqs, pxx


def inband_power_mean(pxx: np.ndarray, freqs: np.ndarray, lo_hz: float, hi_hz: float) -> np.ndarray:
    """Mean PSD over in-band freqs per trailing channel (absolute proxy units).

    Canonical band-power contract (P5): absolute, per-contact, mean over the
    band. Returns 0.0 (or zeros) when the band is uncovered by the grid.
    Input dtype is preserved (no upcast).
    """
    pxx = np.asarray(pxx)
    freqs = np.asarray(freqs)
    lo_f = _validate_finite_real(lo_hz, "lo_hz")
    hi_f = _validate_finite_real(hi_hz, "hi_hz")
    if lo_f > hi_f:
        raise ValueError(f"lo_hz ({lo_f}) must be <= hi_hz ({hi_f})")
    if freqs.ndim != 1:
        raise ValueError(f"freqs must be 1D, got shape {freqs.shape}")
    if pxx.ndim < 1 or pxx.shape[0] != freqs.shape[0]:
        raise ValueError(
            f"pxx axis 0 ({pxx.shape[0] if pxx.ndim >= 1 else None}) must match freqs ({freqs.shape[0]})"
        )
    out_dtype = np.dtype(pxx.dtype) if np.issubdtype(pxx.dtype, np.floating) else np.dtype(np.float64)
    mask = (freqs >= lo_f) & (freqs <= hi_f)
    if not np.any(mask):
        return np.zeros(pxx.shape[1:], dtype=out_dtype) if pxx.ndim > 1 else out_dtype.type(0.0)
    return np.mean(pxx[mask], axis=0)


def neuron_rows(signals: Any) -> list[dict[str, Any]]:
    """Copies of the neuron-table rows carried in signal metadata (shared)."""
    meta = (
        getattr(signals, "metadata", {})
        if not isinstance(signals, dict)
        else signals.get("metadata", {})
    )
    rows = meta.get("neuron_metadata") if isinstance(meta, dict) else None
    return [dict(row) for row in rows] if rows else []


def geometry3d_from_config(cfg: Any, *, areas=None, cell_types=None, figsize=(9, 7)) -> Any:
    """Internal: synthesise 3D geometry scatter from Configuration metadata.

    SYNTHETIC PROVENANCE (P4): the plotted coordinates are uniform random
    draws (``rng(42)``), NOT declared geometry; they stand in for column
    layout only. Axes are relative/synthetic units; no calibrated-mm mapping
    is implied. Do not use for field/geometry claims.
    """
    import matplotlib.pyplot as plt

    meta = cfg.metadata
    columns = meta.get("columns", [])
    ct_fracs = meta.get("cell_types", {})
    if isinstance(ct_fracs, dict) and not ct_fracs:
        ct_fracs = {"E": 0.75, "PV": 0.1, "SST": 0.08, "VIP": 0.07}
    all_cell_types = (
        list(ct_fracs.keys()) if isinstance(ct_fracs, dict) else ["E", "PV", "SST", "VIP"]
    )
    if cell_types is not None:
        all_cell_types = [c for c in all_cell_types if c in cell_types]

    rng = np.random.default_rng(42)
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection="3d")
    colors_map = {
        ct: plt.cm.Set1(i / max(len(all_cell_types), 1)) for i, ct in enumerate(all_cell_types)
    }

    for col_idx, col in enumerate(columns):
        if areas is not None and col.get("name") not in areas:
            continue
        n = int(col.get("n", 50))
        x_off = col_idx * 0.6  # offset columns laterally
        for ct in all_cell_types:
            frac = float((ct_fracs if isinstance(ct_fracs, dict) else {}).get(ct, 0.25))
            n_ct = max(1, int(n * frac))
            x = rng.uniform(0, 0.5, n_ct) + x_off
            y = rng.uniform(0, 0.5, n_ct)
            z = rng.uniform(0, 1.6, n_ct)
            ax.scatter(
                x,
                y,
                z,
                s=6,
                alpha=0.55,
                label=ct if col_idx == 0 else "",
                color=colors_map.get(ct, "gray"),
            )

    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=colors_map.get(ct, "gray"),
            markersize=8,
            label=ct,
        )
        for ct in all_cell_types
    ]
    ax.legend(handles=handles, title="Cell type", bbox_to_anchor=(1.05, 1), loc="upper left")
    ax.set_title(
        "Synthetic 3D geometry (Configuration proxy — NOT declared coordinates)", fontsize=11
    )
    ax.set_xlabel("x (synthetic relative units)")
    ax.set_ylabel("y (synthetic relative units)")
    ax.set_zlabel("z — synthetic depth (relative)")
    fig.tight_layout()
    return fig
