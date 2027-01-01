"""Small plotting and summary helpers for tutorial notebooks.

Docs: the laminar/spectrolaminar trial pipeline is documented in
``docs/tutorials/`` (https://jaxfne.readthedocs.io/en/latest/tutorials/) and the
API catalog ``docs/reference/api/index.md``: update those when this module changes.
"""
from __future__ import annotations

import numbers
import warnings
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import Sequence, Mapping, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd


@dataclass(frozen=True)
class ConfigSummary:
    """Summary of configured model."""
    name: str
    n_neurons: int
    layers: Sequence[str]
    cell_types: Mapping[str, float]
    connectivity: str
    emitter_family: str
    emitter_preset: str
    probes: Sequence[str]


def _finish_figure(fig, show: bool):
    """Display or close a Matplotlib figure (delegates to jaxfne.vis)."""
    from .vis.tutorial_array_plots import _finish_figure as _vis_finish_figure
    return _vis_finish_figure(fig, show)


def save_png(fig, name: str, fig_dir: Path, show: bool = False) -> str:
    """DEPRECATED: use ``jaxfne.vis.export_figure``."""
    warnings.warn(
        "jaxfne.tutorial_utils.save_png is deprecated; use "
        "jaxfne.vis.export_figure instead (handles matplotlib + plotly, "
        "explicit formats=).",
        DeprecationWarning,
        stacklevel=2,
    )
    from .vis.exporters import export_figure
    fig_dir = Path(fig_dir)
    written = export_figure(fig, fig_dir / name, formats=("png",), dpi=150)
    path = Path(written["png"])
    _finish_figure(fig, show)
    print(f"saved: {path} ({path.stat().st_size / 1024:.1f} KB)")
    return str(path)


def finite_status(*arrays) -> bool:
    """Check if all arrays contain only finite values."""
    return all(bool(np.all(np.isfinite(np.asarray(a)))) for a in arrays if a is not None)


def _finite_real_scalar(value, name: str) -> float:
    """Validate and convert a strict finite real scalar to float.

    Rejects booleans (bool, np.bool_, 0-d bool arrays including JAX bool_),
    strings/bytes/bytearray, complex values, object arrays, non-0-d arrays,
    overflowing ints, and NaN/Inf.
    """
    if isinstance(
        value,
        (bool, np.bool_, str, bytes, bytearray, complex, np.complexfloating, np.str_, np.bytes_),
    ):
        raise ValueError(f"{name} must be a finite real scalar; got {value!r}")
    if isinstance(value, np.ndarray) or (hasattr(value, "ndim") and hasattr(value, "dtype")):
        if value.ndim != 0:
            raise ValueError(f"{name} must be a finite real scalar; got {value!r}")
        dtype_kind = np.dtype(value.dtype).kind
        if dtype_kind not in ("i", "u", "f"):
            raise ValueError(f"{name} must be a finite real scalar; got {value!r}")
        value = value.item()
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{name} must be a finite real scalar; got {value!r}")
    elif not isinstance(value, (numbers.Real, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite real scalar; got {value!r}")
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite real scalar; got {value!r}") from exc
    if not np.isfinite(out):
        raise ValueError(f"{name} must be finite; got {out}")
    return out


def _positive_dt_ms(dt_ms, name: str = "dt_ms") -> float:
    """Validate dt_ms as a strict finite positive real scalar."""
    dt = _finite_real_scalar(dt_ms, name)
    if dt <= 0.0:
        raise ValueError(f"{name} must be positive; got {dt}")
    return dt


def _nonnegative_int(value, name: str) -> int:
    """Validate value as a strict non-negative integer (rejecting booleans)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (numbers.Integral, np.integer)):
        raise ValueError(f"{name} must be a non-negative integer; got {value!r}")
    iv = int(value)
    if iv < 0:
        raise ValueError(f"{name} must be non-negative; got {iv}")
    return iv


def population_rate_hz(spikes: np.ndarray, dt_ms: float) -> float:
    """Compute mean population firing rate in Hz."""
    dt_ms = _positive_dt_ms(dt_ms)
    spikes = np.asarray(spikes)
    return float(spikes.mean(dtype=np.float64) * (1000.0 / dt_ms)) if spikes.size else 0.0


def hann_absolute_psd(
    y: np.ndarray, dt_ms: float, window: str = "hann"
) -> tuple[np.ndarray, np.ndarray]:
    """Absolute power spectral density (host-side numpy, tutorial helper).

    Demeans, tapers (``"hann"`` or ``"rectangular"``), and returns
    ``(freqs_hz, psd)`` with density scaling ``sum(w^2) * fs`` so values are
    comparable across window choices and signal lengths. This is the canonical
    home of the estimator previously inlined in the low-frequency-scaling
    tutorial; keep formulas synchronized via this function only.
    """
    raw = np.asarray(y)
    if np.iscomplexobj(raw):
        raise ValueError("hann_absolute_psd expects a real-valued 1-D signal")
    y = np.asarray(raw, dtype=np.float64)
    if y.ndim != 1:
        raise ValueError("hann_absolute_psd expects a 1-D signal")
    if y.size == 0:
        raise ValueError("hann_absolute_psd expects a non-empty 1-D signal")
    dt_ms = _positive_dt_ms(dt_ms)
    fs = 1000.0 / dt_ms
    y = y - np.mean(y)
    if window == "hann":
        if y.size == 2:
            raise ValueError(
                "hann window is identically zero for length-2 signals; "
                "use size >= 3 or window='rectangular'"
            )
        w = np.hanning(y.size)
    elif window == "rectangular":
        w = np.ones(y.size)
    else:
        raise ValueError(f"unsupported window {window!r}; expected 'hann' or 'rectangular'")
    yw = y * w
    scale = np.sum(w**2) * fs
    spec = np.abs(np.fft.rfft(yw)) ** 2 / max(scale, 1e-15)
    freq = np.fft.rfftfreq(y.size, d=1.0 / fs)
    return freq, spec


def log_log_power_law_exponent(
    freq: np.ndarray,
    psd: np.ndarray,
    band: tuple[float, float],
) -> float:
    """Power-law exponent from a log-log fit over ``band`` (tutorial helper).

    Canonical home of the estimator previously inlined in the
    low-frequency-scaling tutorial; returns 0.0 when fewer than 2 valid
    positive bins fall inside ``band``.
    """
    freq = np.asarray(freq, dtype=np.float64)
    psd = np.asarray(psd, dtype=np.float64)
    if freq.ndim != 1 or psd.ndim != 1 or freq.shape != psd.shape:
        raise ValueError(
            f"log_log_power_law_exponent expects 1-D equal-length arrays; "
            f"got shapes {freq.shape} and {psd.shape}"
        )
    mask = (
        (freq >= band[0])
        & (freq <= band[1])
        & (freq > 0)
        & (psd > 0)
        & np.isfinite(freq)
        & np.isfinite(psd)
    )
    if int(mask.sum()) < 2:
        return 0.0
    log_f = np.log10(freq[mask])
    log_p = np.log10(psd[mask])
    p = np.polyfit(log_f, log_p, 1)
    return float(-p[0])


def absolute_band_power(
    x: np.ndarray, dt_ms: float, lo_hz: float, hi_hz: float
) -> np.ndarray:
    """Per-channel absolute band power via rectangular-window rfft bins.

    Sums ``|rfft|**2`` bins with ``lo_hz <= f < hi_hz`` for a 1-D or 2-D
    ``(n_steps, n_channels)`` array. Rectangular by definition; callers needing
    tapering should use :func:`hann_absolute_psd` per channel instead.
    """
    x = np.asarray(x)
    dt_ms = _positive_dt_ms(dt_ms)
    if x.ndim not in (1, 2):
        raise ValueError("absolute_band_power expects 1-D or 2-D input")
    f = np.fft.rfftfreq(x.shape[0], d=dt_ms / 1000.0)
    spec = np.abs(np.fft.rfft(x, axis=0)) ** 2
    m = (f >= lo_hz) & (f < hi_hz)
    return spec[m].sum(axis=0)


def display_run_summary(label: str, spikes: np.ndarray, V_m: np.ndarray,
                       dt_ms: float, finite: bool) -> None:
    """Print a compact simulation summary."""
    rate_hz = population_rate_hz(spikes, dt_ms)
    voltage = np.asarray(V_m)
    v_min = float(voltage.min()) if voltage.size else float("nan")
    v_max = float(voltage.max()) if voltage.size else float("nan")
    print(f"\n{label}:")
    spike_array = np.asarray(spikes)
    print(
        f"  Spikes: {int(spike_array.sum())} | "
        f"Shape: {spike_array.shape} | Rate: {rate_hz:.2f} Hz"
    )
    print(f"  Voltage: [{v_min:.1f}, {v_max:.1f}] mV | Finite: {finite}")


def hh_reference_trace_jaxley(duration_ms: float = 500.0, dt_ms: float = 0.1,
                              current_amplitude: float = 10.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hodgkin-Huxley reference trace via optional Jaxley bridge.

    **Scope:** HH emitter reference generated through the optional Jaxley bridge.
    **Evidence:** Simulated voltage trace for tutorial comparison.
    **Interpretation:** Emitter-level reference before TFNE source/readout projection.

    Parameters
    ----------
    duration_ms : float
        Simulation duration in milliseconds.
    dt_ms : float
        Time step in milliseconds.
    current_amplitude : float
        Injected current amplitude in μA/cm².

    Returns
    -------
    t : ndarray (n_steps,)
        Time in ms.
    V : ndarray (n_steps,)
        Membrane potential in mV.
    I_inj : ndarray (n_steps,)
        Injected current in μA/cm².

    Raises
    ------
    NotImplementedError
        If Jaxley HH bridge is not available. Install jaxley to use this path.
    """
    from .bridges import hh_jaxley_reference_trace
    return hh_jaxley_reference_trace(
        duration_ms=duration_ms,
        dt_ms=dt_ms,
        current_amplitude=current_amplitude,
    )


def hh_numpy_reference_trace(duration_ms: float = 500.0, dt_ms: float = 0.1,
                             current_amplitude: float = 10.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standalone tutorial/reference Hodgkin-Huxley single-compartment trace.

    **Scope:** Standalone NumPy Hodgkin-Huxley trace, NOT Jaxley bridge validation,
    and NOT evidence that JaxleyBridge executed.
    """
    from .bridges import hh_numpy_reference_trace
    return hh_numpy_reference_trace(
        duration_ms=duration_ms,
        dt_ms=dt_ms,
        current_amplitude=current_amplitude,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Suite No. 2 analysis helpers (Phase 5b: AGSDR tuning)
# ─────────────────────────────────────────────────────────────────────────────


def select_neurons(model, area: str | None = None, layer: str | None = None,
                  cell_type: str | None = None) -> np.ndarray:
    """
    Select neuron indices matching given criteria (area, layer, cell_type).

    Args:
        model: Model object with neuron_table()
        area: area name (e.g., "V1", "V4"); if None, all areas included
        layer: layer name (e.g., "L4", "L5"); if None, all layers included
        cell_type: cell type label (e.g., "E", "PV"); if None, all types included

    Returns:
        ndarray of neuron indices matching the criteria

    Example:
        >>> v1_l4_e_indices = select_neurons(model, area="V1", layer="L4", cell_type="E")
        >>> len(v1_l4_e_indices)
        75
    """
    # Access neuron table from model
    if not hasattr(model, 'neuron_table') or not callable(model.neuron_table):
        raise ValueError(
            "select_neurons requires a model with a callable neuron_table; "
            f"got {type(model).__name__} with no usable neuron_table"
        )

    try:
        rows = model.neuron_table()
    except Exception as exc:
        raise ValueError(
            f"select_neurons could not read model.neuron_table(): {exc!r}"
        ) from exc

    if rows is None:
        raise ValueError(
            "select_neurons got no neuron table (model.neuron_table() returned None)"
        )

    if not rows:
        return np.array([], dtype=int)

    matches = []
    for row in rows:
        if area is not None and str(row.get("area", "")) != area:
            continue
        if layer is not None and str(row.get("layer", "")) != layer:
            continue
        if cell_type is not None and str(row.get("cell_type", "")) != cell_type:
            continue
        matches.append(int(row.get("neuron_id", 0)))

    return np.array(matches, dtype=int)


def kappa_synchrony(spikes: np.ndarray, dt_ms: float = 0.1) -> float:
    """
    Compute spike synchrony measure (kappa statistic) across neurons.

    Args:
        spikes: spike matrix [n_timesteps, n_neurons] with boolean values
        dt_ms: timestep in milliseconds (default 0.1)

    Returns:
        float: kappa synchrony value in [-1, 1].
        0 indicates asynchronous spiking.
        1 indicates perfect synchrony.
        -1 indicates perfect anti-synchrony.
        NaN where the correlation is undefined (empty input, fewer than 2
        neurons, or fewer than 2 neurons with non-zero variance); a defined
        0.0 stays 0.0.

    Notes:
        - Computes pairwise correlation of spike trains across neurons (columns)
        - Returns the mean pairwise spike-time (Pearson) correlation over all
          neuron pairs with non-zero variance; constant/silent neurons (std == 0,
          which includes all-zero and all-spike trains) are excluded.
        - Proxy metric; not a biological invariant

    Implementation:
        Vectorized via the normalized correlation matrix. With the variance>0
        columns z-scored to ``U`` (shape ``[T, M]``), ``C = (Uᵀ U) / T`` holds all
        pairwise correlations, its diagonal is 1, and the mean over the
        ``M(M-1)`` off-diagonal entries equals ``(C.sum() - M) / (M(M-1))``. This
        is mathematically identical to the pairwise loop but runs as a single
        BLAS matmul, O(N²·T) with no Python-level pair loop (≈1000× faster at
        N≈400, and the only tractable form at N≈1000).
    """
    spikes = np.asarray(spikes, dtype=float)
    if spikes.size == 0 or spikes.ndim != 2:
        return float("nan")

    # Shape is [T, N]; n_neurons is the second dimension
    n_timesteps, n_neurons = spikes.shape
    if n_neurons < 2 or n_timesteps < 1:
        return float("nan")

    # Keep only neurons with non-zero variance (silent/constant trains contribute
    # no defined correlation and were skipped by the original pairwise loop).
    if not np.all(np.isfinite(spikes)):
        return float("nan")
    std = spikes.std(axis=0)
    valid = std > 0.0
    n_valid = int(valid.sum())
    if n_valid < 2:
        return float("nan")

    cols = spikes[:, valid]
    normalized = (cols - cols.mean(axis=0)) / cols.std(axis=0)  # [T, M], z-scored
    corr = (normalized.T @ normalized) / n_timesteps            # [M, M], diag == 1
    # Mean over the M(M-1) off-diagonal entries (== 2 * sum over i<j pairs).
    mean_offdiag = (corr.sum() - n_valid) / (n_valid * (n_valid - 1))
    return float(mean_offdiag)


def rate_synchrony_targets(
    target_rate_hz: float = 10.0,
    target_kappa_synchrony: float = 0.0,
    rate_weight: float = 1.0,
    synchrony_weight: float = 0.25,
):
    """
    Create an objective specification for AGSDR tuning toward rate and synchrony targets.

    Args:
        target_rate_hz: target population firing rate (Hz). Default 10.0; the
            canonical balanced cortical operating point.
        target_kappa_synchrony: target kappa synchrony value. Default 0.0
            (asynchronous-irregular), required for an unbiased spectrolaminar
            readout (a global rhythm masks laminar band structure).
        rate_weight: weight for rate term in objective
        synchrony_weight: weight for synchrony term in objective

    Returns:
        Objective instance with rate and synchrony loss terms

    Example:
        >>> objective = rate_synchrony_targets(target_rate_hz=5.0, target_kappa_synchrony=0.0)
        >>> print(objective.name)
        rate_synchrony_targets

    Notes:
        - Returned Objective can be used with Model.evaluate() and Model.tune()
        - Surrogate objective for inner-loop optimization only; not a biological claim gate
        - Weights control relative importance of rate vs. synchrony targets
        - Truth gates preserved: computational_scaffold
    """
    # Import Objective here to avoid circular imports
    import jaxfne as jtfne

    obj = jtfne.Objective(
        name="rate_synchrony_targets",
        kind="rate_synchrony_targets",
    )

    # Add rate loss term.
    # metric must match jaxfne.core._KNOWN_METRICS / _compute_all_metrics;
    # the computed population-rate metric is "spike_rate_hz_mean".
    obj = obj.loss(
        name="population_firing_rate",
        target=float(target_rate_hz),
        weight=float(rate_weight),
        metric="spike_rate_hz_mean",
        metadata={
            "target_rate_hz": float(target_rate_hz),
        }
    )

    # Add synchrony loss term
    obj = obj.loss(
        name="kappa_synchrony",
        target=float(target_kappa_synchrony),
        weight=float(synchrony_weight),
        metric="kappa_synchrony",
        metadata={
            "target_kappa_synchrony": float(target_kappa_synchrony),
        }
    )

    # Add truth gates

    obj = obj.gate(
        name="claim_level",
        threshold="computational_scaffold",
        criterion="exact",
        metric="claim_level"
    )

    return obj


# ─────────────────────────────────────────────────────────────────────────────
# Etude No. 1: Compact laminar column helpers (golden notebook port)
# ─────────────────────────────────────────────────────────────────────────────

import json
from dataclasses import dataclass, field


@dataclass
class CellTypePreset:
    """Single cell type preset with Izhikevich parameters."""
    name: str
    color: str
    sign: float  # ±1.0
    a: float
    b: float
    c: float
    d: float
    drive: float
    noise_std: float


@dataclass(frozen=True)
class LaminarColumnConfig:
    """Immutable configuration for multi-area laminar column scaffold.

    This dataclass encodes the complete specification for building and running
    a multi-area V1-V4-PFC cortical network with per-layer cell distributions,
    Izhikevich emitters, and spectrolaminar readout objectives.
    """
    # Anatomy
    areas: Tuple[str, ...]
    layers: Tuple[str, ...]
    cell_types: Tuple[str, ...]
    cell_dist: np.ndarray  # (n_layers, n_cell_types), normalized rows
    layer_fractions: Tuple[Tuple[str, float, float], ...]  # [(name, frac_min, frac_max), ...]
    layer_count_frac: dict
    layer_cell_type_frac: dict
    cell_colors: dict
    cell_signs: dict

    # Network
    n_neuron_per_column: int
    area_x_rel: Tuple[float, ...]
    cx_m: float
    cy_m: float
    cz_m: float
    radius_rel: float
    l4_ref_rel: float

    # Simulation
    dt_ms: float
    duration_ms: float
    seed: int
    dtype: str
    n_trials: int

    # Field & Readout
    n_contacts: int
    freq_min_hz: float
    freq_max_hz: float
    freq_count: int

    # I/O
    output_dir: Path
    base_control: dict = field(default_factory=dict)

    # Per-cell-type Izhikevich parameter overrides, e.g.
    #   {"E": {"a": 0.015, "b": 0.20, "c": -60.0, "d": 10.0, "drive": 7.0}, ...}
    # Any subset of {a, b, c, d, drive} per cell type overrides the package
    # default for every neuron of that type. Lets a tutorial shape per-type
    # waveform/frequency content (e.g. a WIDER, slower E AP -> more alpha-beta;
    # fast PV -> gamma) to test spectrolaminar properties. Native/uncalibrated
    # proxy units; does not change truth gates.
    cell_type_izh_params: dict = field(default_factory=dict)

    # Inter-area projection rules. Each rule wires presynaptic source neurons
    # (matched by area/layers/cell_types) to postsynaptic destination neurons,
    # added on top of within-area recurrent connectivity. Default = canonical
    # feedforward (V1 L2/3 E -> V4 L4) + feedback (V4 L2/3 E -> V1 L5/6). Each
    # rule may name a control_key whose value in base_control scales its weight.
    connectivity_spec: tuple = field(default_factory=tuple)

    # Lesion / knock-out rules: each {area, layers, cell_types} silences the
    # matching neurons (silence_mask=0) for the run. Empty = intact network.
    lesion_spec: tuple = field(default_factory=tuple)

    # Truth gates (immutable by frozen dataclass)
    claim_level: str = "computational_scaffold"
    field_solver_status: str = "linear_solver"
    field_claim_level: str = "proxy_readout"
    physical_amplitude_calibrated: bool = False

    @property
    def cell_dist_frame(self) -> "pd.DataFrame":
        """Return cell distribution as DataFrame."""
        import pandas as pd
        return pd.DataFrame(
            self.cell_dist,
            index=list(self.layers),
            columns=list(self.cell_types)
        )

    @property
    def truth_gates(self) -> dict:
        """Return immutable truth gate values."""
        return {
            'claim_level': self.claim_level,
            'field_solver_status': self.field_solver_status,
            'field_claim_level': self.field_claim_level,
            'physical_amplitude_calibrated': self.physical_amplitude_calibrated,
        }

    def to_manifest_dict(self) -> dict:
        """Export configuration to JSON-safe manifest dict."""
        return {
            'areas': list(self.areas),
            'layers': list(self.layers),
            'cell_types': list(self.cell_types),
            'cell_dist_shape': self.cell_dist.shape,
            'n_neuron_per_column': self.n_neuron_per_column,
            'total_neurons': len(self.areas) * self.n_neuron_per_column,
            'dt_ms': float(self.dt_ms),
            'duration_ms': float(self.duration_ms),
            'seed': int(self.seed),
            'dtype': str(self.dtype),
            'n_trials': int(self.n_trials),
            'n_contacts': int(self.n_contacts),
            'freq_min_hz': float(self.freq_min_hz),
            'freq_max_hz': float(self.freq_max_hz),
            'freq_count': int(self.freq_count),
            'truth_gates': self.truth_gates,
        }


def _normalize_row(values: Sequence, eps: float = 1e-12) -> np.ndarray:
    """Normalize a row to sum to 1.0."""
    arr = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Row must contain only finite values")
    if np.any(arr < 0.0):
        raise ValueError("Row must contain only non-negative values")
    total = float(arr.sum(dtype=np.float64))
    if total <= eps:
        raise ValueError(f"Row must have positive mass; got sum={total}")
    return (arr / total).astype(np.float32)


def make_cell_dist(
    layers: Sequence[str],
    cell_types: Sequence[str],
    layer_cell_type_frac: Mapping | None = None,
) -> np.ndarray:
    """Create cell distribution matrix (n_layers × n_cell_types).

    Each row is normalized to sum to 1.0, representing the per-layer
    cell-type composition.

    Parameters
    ----------
    layers : sequence of str
        Layer names (e.g., ["L1", "L2", "L3", "L4", "L5", "L6"])
    cell_types : sequence of str
        Cell type names (e.g., ["E", "PV", "SST", "VIP"])
    layer_cell_type_frac : dict or None
        Per-layer cell-type fractions, e.g.:
        {"L1": {"E": 0.75, "PV": 0.0, "SST": 0.0, "VIP": 0.25}, ...}
        If None, uniform distribution is used.

    Returns
    -------
    ndarray of shape (len(layers), len(cell_types))
        Each row sums to 1.0.

    Raises
    ------
    ValueError
        If any row has zero mass.
    """
    if not layers:
        raise ValueError("layers must be non-empty")
    if not cell_types:
        raise ValueError("cell_types must be non-empty")

    out = np.zeros((len(layers), len(cell_types)), dtype=np.float32)

    for i, layer in enumerate(layers):
        layer_frac = layer_cell_type_frac.get(layer, {}) if layer_cell_type_frac else {}
        vals = [float(layer_frac.get(ct, 1.0 / len(cell_types))) for ct in cell_types]
        out[i] = _normalize_row(vals)

    return out


def make_cell_type_catalog(
    selected: Sequence[str] | None = None,
    control: dict | None = None,
) -> dict[str, CellTypePreset]:
    """Create cell type catalog with Izhikevich presets.

    Parameters
    ----------
    selected : sequence of str or None
        Cell types to include (e.g., ["E", "PV", "SST", "VIP"]).
        If None, all types are included.
    control : dict or None
        Control dict with izhikevich parameters (currently unused).

    Returns
    -------
    dict mapping cell_type -> CellTypePreset
    """
    from .emitters import CELL_TYPE_SIGN, IZHIKEVICH_CELL_TYPE_DEFAULTS as _IZH_TYPES

    # own a/b/c/d; drive from emitters.IZHIKEVICH_CELL_TYPE_DEFAULTS; signs from emitters.CELL_TYPE_SIGN
    catalog = {
        'E': CellTypePreset(
            name='E-Regular',
            color='#1f77b4',  # blue
            sign=CELL_TYPE_SIGN['E'],
            a=0.02, b=0.2, c=-65.0, d=8.0,
            drive=_IZH_TYPES['E']['drive'],
            noise_std=0.85,
        ),
        'PV': CellTypePreset(
            name='PV-Fast-Spiking',
            color='#d62728',  # red
            sign=CELL_TYPE_SIGN['PV'],
            a=0.1, b=0.2, c=-65.0, d=2.0,
            drive=_IZH_TYPES['PV']['drive'],
            noise_std=0.75,
        ),
        'SST': CellTypePreset(
            name='SST-Martinotti',
            color='#2ca02c',  # green
            sign=CELL_TYPE_SIGN['SST'],
            a=0.08, b=0.25, c=-65.0, d=3.0,
            drive=_IZH_TYPES['SST']['drive'],
            noise_std=0.70,
        ),
        'VIP': CellTypePreset(
            name='VIP-Disinhibitory',
            color='#9467bd',  # purple
            sign=CELL_TYPE_SIGN['VIP'],
            a=0.05, b=0.26, c=-65.0, d=4.0,
            drive=_IZH_TYPES['VIP']['drive'],
            noise_std=0.72,
        ),
    }

    if selected is not None:
        catalog = {k: v for k, v in catalog.items() if k in selected}

    return catalog


def cell_catalog_frame(catalog: dict[str, CellTypePreset]) -> "pd.DataFrame":
    """Return cell catalog as DataFrame for display."""
    import pandas as pd
    rows = []
    for cell_type, preset in catalog.items():
        rows.append({
            'Cell Type': cell_type,
            'Name': preset.name,
            'Color': preset.color,
            'Sign': preset.sign,
            'a': preset.a,
            'b': preset.b,
            'c': preset.c,
            'd': preset.d,
            'Drive': preset.drive,
            'Noise': preset.noise_std,
        })
    return pd.DataFrame(rows)


def _validate_cell_type_izh_params(cell_type_izh_params: dict) -> None:
    """Validate per-cell-type Izhikevich parameters for nonnegative noise and finite numerics."""
    if cell_type_izh_params is None:
        return
    for cell_type, params in cell_type_izh_params.items():
        for key in ("noise", "drive", "a", "b", "c", "d"):
            if key in params:
                val = _finite_real_scalar(params[key], f"{cell_type}.{key}")
                if key == "noise" and val < 0.0:
                    raise ValueError(f"{cell_type}.noise must be nonnegative; got {val}")


def make_laminar_column_config(
    *,
    areas=("V1", "V4", "PFC"),
    area_x_rel=None,
    layers=("L1", "L2", "L3", "L4", "L5", "L6"),
    layer_fractions=(
        ("L1", 0.00, 0.08),
        ("L2", 0.08, 0.20),
        ("L3", 0.20, 0.35),
        ("L4", 0.35, 0.45),
        ("L5", 0.45, 0.75),
        ("L6", 0.75, 1.00),
    ),
    layer_count_frac=None,
    layer_cell_type_frac=None,
    cell_types=("E", "PV", "SST", "VIP"),
    cell_colors=None,
    cell_signs=None,
    n_neuron_per_column=500,
    cx_m=1.0e-3,
    cy_m=1.0e-3,
    cz_m=1.0e-3,
    radius_rel=0.10,
    l4_ref_rel=0.50,
    dt_ms=0.1,
    duration_ms=1000.0,
    seed=20260512,
    dtype="float32",
    n_trials=10,
    n_contacts=32,
    freq_min_hz=1.0,
    freq_max_hz=150.0,
    freq_count=96,
    output_dir="outputs/jaxfne_etude_no_1",
    base_control=None,
    cell_type_izh_params=None,
    connectivity_spec=None,
    lesion_spec=None,
    claim_level="computational_scaffold",
    field_solver_status="linear_solver",
    field_claim_level="proxy_readout",
    physical_amplitude_calibrated=False,
) -> LaminarColumnConfig:
    """Create a laminar column configuration with all defaults visible.

    Parameters
    ----------
    areas : tuple of str
        Area names (e.g., ("V1", "V4", "PFC"))
    area_x_rel : tuple of float or None
        Relative x offset per area for spatial separation. If None, evenly
        spaced over ``[-1.0, 1.0]`` across ``areas``.
    layers : tuple of str
        Layer names (e.g., ("L1", "L2", "L3", "L4", "L5", "L6"))
    layer_fractions : tuple of (str, float, float)
        Layer depth ranges as (name, frac_min, frac_max)
    layer_count_frac : dict or None
        Per-layer neuron count fractions. If None, uniform.
    layer_cell_type_frac : dict or None
        Per-layer per-cell-type fractions. If None, uniform.
    cell_types : tuple of str
        Cell type names (e.g., ("E", "PV", "SST", "VIP"))
    cell_colors : dict or None
        Hex colors per cell type. If None, use defaults.
    cell_signs : dict or None
        ±1.0 per cell type. If None, use defaults.
    n_neuron_per_column : int
        Neurons per area
    cx_m, cy_m, cz_m : float
        Grid spacing in meters
    radius_rel : float
        Column radius relative to spacing
    l4_ref_rel : float
        L4 position for depth reference (0-1)
    dt_ms : float
        Time step in milliseconds
    duration_ms : float
        Simulation duration
    seed : int
        PRNG seed
    dtype : str
        NumPy/JAX dtype (usually "float32")
    n_trials : int
        Default number of trials
    n_contacts : int
        Number of electrode contacts
    freq_min_hz, freq_max_hz, freq_count : float/int
        Spectrolaminar frequency range and resolution
    output_dir : str or Path
        Output directory
    base_control : dict or None
        Base control dict (plasticity, noise_scale, gains). If None, use defaults.
    truth_* : str or bool
        Truth gate values (immutable after config creation)

    Returns
    -------
    LaminarColumnConfig (frozen)
    """
    # Fill defaults for None arguments
    if layer_count_frac is None:
        layer_count_frac = {
            "L1": 0.08,
            "L2": 0.12,
            "L3": 0.15,
            "L4": 0.10,
            "L5": 0.30,
            "L6": 0.25,
        }

    if layer_cell_type_frac is None:
        layer_cell_type_frac = {L: {ct: 1.0 / len(cell_types) for ct in cell_types} for L in layers}

    if cell_colors is None:
        cell_colors = {
            'E': '#1f77b4',
            'PV': '#d62728',
            'SST': '#2ca02c',
            'VIP': '#9467bd',
        }

    if cell_signs is None:
        # Signs come from the emitter table (emitters.IZHIKEVICH_CELL_TYPE_DEFAULTS),
        # the source simulate_laminar_trials uses for each neuron's Dale's-law sign.
        from .emitters import IZHIKEVICH_CELL_TYPE_DEFAULTS as _IZH_TYPES
        cell_signs = {
            ct: float(_IZH_TYPES[ct]['sign'])
            for ct in ('E', 'PV', 'SST', 'VIP')
        }

    if base_control is None:
        base_control = {
            'plasticity': 0.10,
            'noise_scale': 1.00,
            'local_exc_gain': 1.00,
            'local_inh_gain': 1.00,
            'feedforward_gain': 1.00,
            'feedback_gain': 1.00,
            'supra_to_deep_gain': 1.00,
            'supra_to_deep_inh_gain': 1.00,
        }

    if cell_type_izh_params is None:
        # Default per-cell-type Izhikevich params + internal drive/noise tuned for
        # a STABLE network: average ~5-10 Hz/neuron and peak < ~40 Hz. E is the
        # "E-Wide" slow/wide AP (more alpha-beta); PV is fast-spiking; VIP uses
        # b=+0.20 so it is firable at modest drive (b=-0.10 has rheobase ~23).
        # `drive` is the per-type internal excitability knob; `noise` is the
        # per-type stochastic-current std (stability knob). Override any subset.
        cell_type_izh_params = {
            'E':   {'a': 0.015, 'b': 0.20,  'c': -60.0, 'd': 10.0, 'drive': 3.5, 'noise': 0.5},
            'PV':  {'a': 0.10,  'b': 0.20,  'c': -65.0, 'd': 2.0,  'drive': 3.5, 'noise': 0.5},
            'SST': {'a': 0.02,  'b': 0.25,  'c': -65.0, 'd': 2.0,  'drive': 3.0, 'noise': 0.5},
            'VIP': {'a': 0.02,  'b': 0.20,  'c': -55.0, 'd': 6.0,  'drive': 5.0, 'noise': 0.5},
        }

    _validate_cell_type_izh_params(cell_type_izh_params)

    if connectivity_spec is None:
        # Canonical hierarchical defaults: feedforward V1 L2/3 (E) -> V4 L4,
        # feedback V4 L2/3 (E) -> V1 L5/6. Edit/extend for custom hierarchies;
        # rules referencing absent areas are simply skipped.
        connectivity_spec = (
            {
                'name': 'feedforward', 'src_area': 'V1',
                'src_layers': ('L2', 'L3'), 'src_cell_types': ('E',),
                'dst_area': 'V4', 'dst_layers': ('L4',), 'dst_cell_types': None,
                'weight': 8.0, 'control_key': 'feedforward_gain',
            },
            {
                'name': 'feedback', 'src_area': 'V4',
                'src_layers': ('L2', 'L3'), 'src_cell_types': ('E',),
                'dst_area': 'V1', 'dst_layers': ('L5', 'L6'), 'dst_cell_types': None,
                'weight': 8.0, 'control_key': 'feedback_gain',
            },
            # Intra-column L4 -> L2/3 pathways
            {
                'name': 'L4_to_L23_V1', 'src_area': 'V1',
                'src_layers': ('L4',), 'src_cell_types': ('E',),
                'dst_area': 'V1', 'dst_layers': ('L2', 'L3'), 'dst_cell_types': None,
                'weight': 12.0, 'control_key': 'feedforward_gain',
            },
            {
                'name': 'L4_to_L23_V4', 'src_area': 'V4',
                'src_layers': ('L4',), 'src_cell_types': ('E',),
                'dst_area': 'V4', 'dst_layers': ('L2', 'L3'), 'dst_cell_types': None,
                'weight': 12.0, 'control_key': 'feedforward_gain',
            },
            {
                'name': 'L4_to_L23_PFC', 'src_area': 'PFC',
                'src_layers': ('L4',), 'src_cell_types': ('E',),
                'dst_area': 'PFC', 'dst_layers': ('L2', 'L3'), 'dst_cell_types': None,
                'weight': 12.0, 'control_key': 'feedforward_gain',
            },
            # Intra-column deep -> L2/3 pathways
            {
                'name': 'deep_to_L23_V1', 'src_area': 'V1',
                'src_layers': ('L5', 'L6'), 'src_cell_types': ('E',),
                'dst_area': 'V1', 'dst_layers': ('L2', 'L3'), 'dst_cell_types': None,
                'weight': 12.0, 'control_key': 'feedback_gain',
            },
            {
                'name': 'deep_to_L23_V4', 'src_area': 'V4',
                'src_layers': ('L5', 'L6'), 'src_cell_types': ('E',),
                'dst_area': 'V4', 'dst_layers': ('L2', 'L3'), 'dst_cell_types': None,
                'weight': 12.0, 'control_key': 'feedback_gain',
            },
            {
                'name': 'deep_to_L23_PFC', 'src_area': 'PFC',
                'src_layers': ('L5', 'L6'), 'src_cell_types': ('E',),
                'dst_area': 'PFC', 'dst_layers': ('L2', 'L3'), 'dst_cell_types': None,
                'weight': 12.0, 'control_key': 'feedback_gain',
            },
            # Intra-column L2/3 (E) -> deep (L5/6 E) descending drive. Completes
            # the canonical L4 -> L2/3 -> L5/6 microcircuit so superficial activity
            # drives the deep layers (counters the intrinsic superficial-hotter
            # bias). Tunable via base_control['supra_to_deep_gain'].
            {
                'name': 'L23_to_deep_V1', 'src_area': 'V1',
                'src_layers': ('L2', 'L3'), 'src_cell_types': ('E',),
                'dst_area': 'V1', 'dst_layers': ('L5', 'L6'), 'dst_cell_types': ('E',),
                'weight': 30.0, 'control_key': 'supra_to_deep_gain',
            },
            {
                'name': 'L23_to_deep_V4', 'src_area': 'V4',
                'src_layers': ('L2', 'L3'), 'src_cell_types': ('E',),
                'dst_area': 'V4', 'dst_layers': ('L5', 'L6'), 'dst_cell_types': ('E',),
                'weight': 30.0, 'control_key': 'supra_to_deep_gain',
            },
            {
                'name': 'L23_to_deep_PFC', 'src_area': 'PFC',
                'src_layers': ('L2', 'L3'), 'src_cell_types': ('E',),
                'dst_area': 'PFC', 'dst_layers': ('L5', 'L6'), 'dst_cell_types': ('E',),
                'weight': 30.0, 'control_key': 'supra_to_deep_gain',
            },
            # Symmetric inhibitory L2/3 (I) -> deep (L5/6 E) descending pathway.
            # Source cell types are the interneurons (PV/SST/VIP); the presynaptic
            # sign is negative, so this contributes inhibition. Mirrors the E->E
            # rules above. Tunable via base_control['supra_to_deep_inh_gain'].
            {
                'name': 'L23_inh_to_deep_V1', 'src_area': 'V1',
                'src_layers': ('L2', 'L3'), 'src_cell_types': ('PV', 'SST', 'VIP'),
                'dst_area': 'V1', 'dst_layers': ('L5', 'L6'), 'dst_cell_types': ('E',),
                'weight': 30.0, 'control_key': 'supra_to_deep_inh_gain',
            },
            {
                'name': 'L23_inh_to_deep_V4', 'src_area': 'V4',
                'src_layers': ('L2', 'L3'), 'src_cell_types': ('PV', 'SST', 'VIP'),
                'dst_area': 'V4', 'dst_layers': ('L5', 'L6'), 'dst_cell_types': ('E',),
                'weight': 30.0, 'control_key': 'supra_to_deep_inh_gain',
            },
            {
                'name': 'L23_inh_to_deep_PFC', 'src_area': 'PFC',
                'src_layers': ('L2', 'L3'), 'src_cell_types': ('PV', 'SST', 'VIP'),
                'dst_area': 'PFC', 'dst_layers': ('L5', 'L6'), 'dst_cell_types': ('E',),
                'weight': 30.0, 'control_key': 'supra_to_deep_inh_gain',
            },
        )

    if lesion_spec is None:
        lesion_spec = ()

    # Create cell distribution matrix
    cell_dist = make_cell_dist(layers, cell_types, layer_cell_type_frac)

    # Ensure area_x_rel matches areas length (default None -> evenly spaced)
    if area_x_rel is None:
        area_x_rel = tuple(float(v) for v in np.linspace(-1.0, 1.0, len(areas)))
    else:
        area_x_rel = tuple(area_x_rel)
        if len(area_x_rel) != len(areas):
            raise ValueError(
                f"area_x_rel length ({len(area_x_rel)}) must match areas length ({len(areas)})"
            )

    # Truth-gate clamp: this function's claim_level/field_solver_status/
    # field_claim_level/physical_amplitude_calibrated kwargs previously let a
    # caller escalate unchecked (e.g. claim_level="validated" passed straight
    # through) -- these never routed through Configuration's
    # clamp_truth_gate_metadata() the way Configuration.update_metadata()
    # does. Route through the same helper so this factory can't escalate any
    # differently than the rest of the package.
    from ._config import clamp_truth_gate_metadata
    _clamped = clamp_truth_gate_metadata({
        "claim_level": claim_level,
        "field_solver_status": field_solver_status,
        "field_claim_level": field_claim_level,
    })
    physical_amplitude_calibrated = False

    return LaminarColumnConfig(
        areas=tuple(areas),
        layers=tuple(layers),
        cell_types=tuple(cell_types),
        cell_dist=cell_dist,
        layer_fractions=tuple(layer_fractions),
        layer_count_frac=dict(layer_count_frac),
        layer_cell_type_frac=dict(layer_cell_type_frac),
        cell_colors=dict(cell_colors),
        cell_signs=dict(cell_signs),
        n_neuron_per_column=int(n_neuron_per_column),
        area_x_rel=tuple(area_x_rel),
        cx_m=float(cx_m),
        cy_m=float(cy_m),
        cz_m=float(cz_m),
        radius_rel=float(radius_rel),
        l4_ref_rel=float(l4_ref_rel),
        dt_ms=float(dt_ms),
        duration_ms=float(duration_ms),
        seed=int(seed),
        dtype=str(dtype),
        n_trials=int(n_trials),
        n_contacts=int(n_contacts),
        freq_min_hz=float(freq_min_hz),
        freq_max_hz=float(freq_max_hz),
        freq_count=int(freq_count),
        output_dir=Path(output_dir),
        base_control=dict(base_control),
        cell_type_izh_params={k: dict(v) for k, v in dict(cell_type_izh_params).items()},
        connectivity_spec=tuple(dict(r) for r in connectivity_spec),
        lesion_spec=tuple(dict(r) for r in lesion_spec),
        claim_level=_clamped["claim_level"],
        field_solver_status=_clamped["field_solver_status"],
        field_claim_level=_clamped["field_claim_level"],
        physical_amplitude_calibrated=physical_amplitude_calibrated,
    )


def config_summary_frame(cfg: LaminarColumnConfig) -> "pd.DataFrame":
    """Return config as a summary DataFrame."""
    import pandas as pd
    rows = [
        ('Areas', ', '.join(cfg.areas)),
        ('Layers', ', '.join(cfg.layers)),
        ('Cell Types', ', '.join(cfg.cell_types)),
        ('Neurons per Area', cfg.n_neuron_per_column),
        ('Total Neurons', len(cfg.areas) * cfg.n_neuron_per_column),
        ('Cell Dist Shape', cfg.cell_dist.shape),
        ('Duration (ms)', cfg.duration_ms),
        ('dt (ms)', cfg.dt_ms),
        ('Seed', cfg.seed),
        ('Contacts', cfg.n_contacts),
        ('Freq Range (Hz)', f'{cfg.freq_min_hz}-{cfg.freq_max_hz}'),
        ('Claim Level', cfg.claim_level),
        ('Field Status', cfg.field_solver_status),
    ]
    return pd.DataFrame(rows, columns=['Parameter', 'Value'])


def make_izhikevich_control_panel(
    cfg: LaminarColumnConfig | None = None,
    duration_ms: float = 20.0,
    dt_ms: float = 0.25,
    preset: str = "PV",
    theme: str = "gold_purple_dark",
) -> object:
    """Create interactive Izhikevich waveform control panel (ipywidgets).

    Parameters
    ----------
    cfg : LaminarColumnConfig or None
        Configuration (currently for reference)
    duration_ms, dt_ms : float
        Waveform simulation duration and timestep
    preset : str
        Initial cell type preset (e.g., "PV", "E", "SST", "VIP")
    theme : str
        Visual theme name

    Returns
    -------
    ipywidgets.VBox or similar
        Interactive panel widget

    Notes
    -----
    This function may not work in all environments (requires ipywidgets).
    It returns a display widget for interactive exploration.
    """
    try:
        import ipywidgets as widgets
    except ImportError:
        print("WARNING: ipywidgets not available; returning None")
        return None

    # Create simple placeholder widget with preset selector
    preset_widget = widgets.Dropdown(
        options=['E', 'PV', 'SST', 'VIP'],
        value=preset,
        description='Preset:',
    )

    info_widget = widgets.HTML(
        f"<b>Izhikevich Waveform Control Panel</b><br>"
        f"Duration: {duration_ms} ms, dt: {dt_ms} ms<br>"
        f"Selected: {preset}"
    )

    return widgets.VBox([info_widget, preset_widget])


def collect_izhikevich_control(panel: object) -> dict:
    """Extract control values from interactive panel.

    Parameters
    ----------
    panel : widget or None
        Panel returned by make_izhikevich_control_panel()

    Returns
    -------
    dict
        Control dictionary (currently empty or placeholder)
    """
    return {'preset': 'PV'}  # Placeholder


def make_stimulus(
    *,
    kind: str = "constant",
    duration_ms: float = 1000.0,
    dt_ms: float = 0.1,
    amplitude: float = 1.0,
    frequency_hz: float = 10.0,
    phase_rad: float = 0.0,
    onset_ms: float = 0.0,
    offset_ms: float | None = None,
    baseline: float = 0.0,
    pulse_width_ms: float = 5.0,
    pulse_period_ms: float = 50.0,
    noise_std: float = 1.0,
    seed: int = 0,
    dtype: str = "float32",
) -> np.ndarray:
    """Create stimulus array for neural simulation.

    Parameters
    ----------
    kind : str
        Stimulus type: "constant", "sine", "step", "pulses", "noise"
    duration_ms : float
        Duration in milliseconds
    dt_ms : float
        Time step in milliseconds
    amplitude : float
        Stimulus amplitude
    frequency_hz : float
        Frequency for sine stimulus
    phase_rad : float
        Phase offset for sine stimulus
    onset_ms, offset_ms : float
        Stimulus on/off times
    baseline : float
        Baseline/DC level
    pulse_width_ms, pulse_period_ms : float
        Pulse parameters
    noise_std : float
        Noise standard deviation
    seed : int
        PRNG seed for noise
    dtype : str
        NumPy dtype

    Returns
    -------
    ndarray of shape (n_steps,)
        Stimulus array
    """
    from ._signals import _n_steps_from_grid

    n_steps = _n_steps_from_grid(duration_ms, dt_ms, owner="make_stimulus")
    t = np.arange(n_steps) * dt_ms

    if offset_ms is None:
        offset_ms = duration_ms

    stim = np.full(n_steps, baseline, dtype=dtype)

    # Apply stimulus window
    mask = (t >= onset_ms) & (t < offset_ms)

    if kind == "constant":
        stim[mask] = baseline + amplitude
    elif kind == "sine":
        omega = 2.0 * np.pi * frequency_hz / 1000.0
        stim[mask] = baseline + amplitude * np.sin(omega * t[mask] + phase_rad)
    elif kind == "step":
        stim[mask] = baseline + amplitude
    elif kind == "pulses":
        period_ms = _finite_real_scalar(pulse_period_ms, "pulse_period_ms")
        width_ms = _finite_real_scalar(pulse_width_ms, "pulse_width_ms")
        try:
            pulse_period_dt = int(round(period_ms / dt_ms))
            pulse_width_dt = int(round(width_ms / dt_ms))
        except OverflowError as exc:
            raise ValueError(
                f"pulse_period_ms={period_ms} or pulse_width_ms={width_ms} overflows "
                f"when divided by dt_ms={dt_ms}"
            ) from exc
        if pulse_period_dt < 1:
            raise ValueError(
                f"pulse_period_dt must be >= 1; got {pulse_period_dt} "
                f"(pulse_period_ms={period_ms}, dt_ms={dt_ms})"
            )
        if pulse_width_dt < 0:
            raise ValueError(
                f"pulse_width_dt must be >= 0; got {pulse_width_dt} "
                f"(pulse_width_ms={width_ms}, dt_ms={dt_ms})"
            )
        for i in np.where(mask)[0]:
            if (i % pulse_period_dt) < pulse_width_dt:
                stim[i] = baseline + amplitude
    elif kind == "noise":
        rng = np.random.RandomState(seed)
        stim[mask] = baseline + amplitude * rng.randn(mask.sum()) * noise_std
    else:
        raise ValueError(
            f"Unsupported stimulus kind {kind!r}; expected one of "
            "('constant', 'sine', 'step', 'pulses', 'noise')"
        )

    return np.asarray(stim, dtype=dtype)


def build_laminar_column(cfg: LaminarColumnConfig) -> dict:
    """Build a laminar column scaffold model.

    Parameters
    ----------
    cfg : LaminarColumnConfig
        Configuration specifying the network architecture

    Returns
    -------
    dict
        Model dict with keys: neurons, positions_m, W_parts, truth_gates
    """
    import pandas as pd
    # Create neuron table
    neuron_id = 0
    neurons = []

    # Pre-compute per-layer neuron counts (largest-remainder from layer_count_frac).
    _layer_keys = list(cfg.layers)
    _lcf_vals = np.array(
        [_finite_real_scalar(cfg.layer_count_frac.get(layer, 1.0), f"layer_count_frac[{layer!r}]")
         for layer in _layer_keys],
        dtype=np.float64,
    )
    if np.any(_lcf_vals < 0.0) or _lcf_vals.sum(dtype=np.float64) <= 0.0:
        raise ValueError("layer_count_frac values must be non-negative with positive sum")
    _lcf_vals /= _lcf_vals.sum(dtype=np.float64)
    _n_raw      = _lcf_vals * cfg.n_neuron_per_column
    _n_floor    = np.floor(_n_raw).astype(int)
    _remainder  = int(cfg.n_neuron_per_column - _n_floor.sum())
    _topup      = np.argsort(-(_n_raw - _n_floor))[:_remainder]
    _layer_n    = _n_floor.copy()
    _layer_n[_topup] += 1

    # Per-layer per-cell-type integer counts (largest-remainder from cell_dist).
    _layer_cell_counts: list[list[int]] = []
    for li in range(len(_layer_keys)):
        row = np.array(cfg.cell_dist[li], dtype=float)
        raw = row * _layer_n[li]
        fl  = np.floor(raw).astype(int)
        rem = int(_layer_n[li] - fl.sum())
        fl[np.argsort(-(raw - fl))[:rem]] += 1
        _layer_cell_counts.append(fl.tolist())

    for area_idx, area in enumerate(cfg.areas):
        # Expand (layer, cell_type) pairs then shuffle within area for uniform geometry.
        _neuron_list: list[tuple[str, str]] = []
        for li, layer in enumerate(_layer_keys):
            for ci, ct in enumerate(cfg.cell_types):
                _neuron_list.extend([(layer, ct)] * _layer_cell_counts[li][ci])
        _rng_shuf = np.random.RandomState(int(cfg.seed) + area_idx * 997)
        _rng_shuf.shuffle(_neuron_list)

        for n, (layer, cell_type) in enumerate(_neuron_list):

            # Vertical-cylinder geometry: depth runs along z; the (x, y) base is a
            # circular cross-section of radius ``radius_rel * cx_m`` centred on the
            # area. This is the "cylindric rule": each area is a slender vertical
            # column, areas separated along x by ``area_x_rel``.
            layer_frac_min, layer_frac_max = next(
                (f[1:] for f in cfg.layer_fractions if f[0] == layer),
                (0.0, 1.0)
            )
            rng = np.random.RandomState(cfg.seed + neuron_id)

            # Depth (z) sampled within this layer's depth band -> vertical axis.
            z_rel = rng.uniform(layer_frac_min, layer_frac_max)
            z_m = z_rel * cfg.cz_m

            # Position from L4 reference.
            l4_z = cfg.l4_ref_rel * cfg.cz_m
            pos_from_l4 = z_m - l4_z

            # Circular base: uniform over a disk of radius ``radius_rel * cx_m``
            # centred at (area_x, 0). sqrt(U) gives uniform area density.
            radius_m = cfg.radius_rel * cfg.cx_m
            theta = rng.uniform(0.0, 2.0 * np.pi)
            r = radius_m * np.sqrt(rng.uniform(0.0, 1.0))
            x_m = cfg.area_x_rel[area_idx] * cfg.cx_m + r * np.cos(theta)
            y_m = r * np.sin(theta)

            neurons.append({
                'neuron_id': neuron_id,
                'area': area,
                'layer': layer,
                'cell_type': cell_type,
                'x_m': float(x_m),
                'y_m': float(y_m),
                'z_m': float(z_m),
                'pos_from_l4': float(pos_from_l4),
            })
            neuron_id += 1

    if neurons:
        neurons_df = pd.DataFrame(neurons)
        positions_m = neurons_df[['x_m', 'y_m', 'z_m']].values.astype(np.float32)
    else:
        neurons_df = pd.DataFrame(
            columns=['neuron_id', 'area', 'layer', 'cell_type', 'x_m', 'y_m', 'z_m', 'pos_from_l4']
        )
        positions_m = np.zeros((0, 3), dtype=np.float32)

    # Scaffold-only DENSE random connection matrices, not sparse (fixed 2026-07-05
    # comment: the prior "placeholder: sparse random" text was wrong on both
    # counts -- these are dense n_neurons x n_neurons draws, and they are dead
    # weight, never read by the real simulation engine. simulate_laminar_trials
    # (this module's actual Etude No. 1 pipeline) builds its own independent
    # connectivity matrix from scratch (Dale's-law recurrence + connectivity_spec
    # inter-area projections) and never touches model['W_parts']. W_parts and
    # build_laminar_connections() are kept only because tests/test_tutorial_utils.py
    # exercises their shapes directly -- not wired into anything that runs.
    n_neurons = len(neurons_df)
    rng = np.random.RandomState(cfg.seed)

    W_local_exc = rng.randn(n_neurons, n_neurons).astype(np.float32) * 0.01
    W_local_inh = rng.randn(n_neurons, n_neurons).astype(np.float32) * (-0.01)
    W_ff = rng.randn(n_neurons, n_neurons).astype(np.float32) * 0.005
    W_fb = rng.randn(n_neurons, n_neurons).astype(np.float32) * 0.005

    return {
        'neurons': neurons_df,
        'positions_m': positions_m,
        'W_parts': {
            'local_exc': W_local_exc,
            'local_inh': W_local_inh,
            'feedforward': W_ff,
            'feedback': W_fb,
        },
        'truth_gates': cfg.truth_gates,
    }


def build_laminar_connections(model: dict, cfg: LaminarColumnConfig) -> Tuple:
    """Extract the dense scaffold connection matrices from build_laminar_column()'s model dict.

    Dead-weight extraction: these dense random matrices are never read by
    simulate_laminar_trials (the real Etude No. 1 pipeline), which builds its
    own independent connectivity. This function exists because
    tests/test_tutorial_utils.py exercises its output shape directly.

    Parameters
    ----------
    model : dict
        Model dict from build_laminar_column()
    cfg : LaminarColumnConfig
        Configuration

    Returns
    -------
    tuple of (W_local_exc, W_local_inh, W_ff, W_fb)
    """
    W_parts = model['W_parts']
    return (
        W_parts['local_exc'],
        W_parts['local_inh'],
        W_parts['feedforward'],
        W_parts['feedback'],
    )


def select_cells(
    model: dict,
    area: str | None = None,
    layers: Sequence[str] | None = None,
    cell_types: Sequence[str] | None = None,
    fraction: float = 1.0,
    max_cells: int | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Select cell indices from model matching criteria.

    Parameters
    ----------
    model : dict
        Model from build_laminar_column()
    area : str or None
        Area name to filter
    layers : sequence of str or None
        Layer names to include
    cell_types : sequence of str or None
        Cell type names to include
    fraction : float
        Fraction of matched cells to select (0-1)
    max_cells : int or None
        Maximum number of cells to return
    seed : int
        PRNG seed

    Returns
    -------
    ndarray of cell indices
    """
    frac = _finite_real_scalar(fraction, "fraction")
    if not (0.0 <= frac <= 1.0):
        raise ValueError(f"fraction must be in [0.0, 1.0]; got {frac}")
    if max_cells is not None:
        max_cells = _nonnegative_int(max_cells, "max_cells")

    df = model['neurons']
    mask = np.ones(len(df), dtype=bool)

    if area is not None:
        mask &= (df['area'] == area).values

    if layers is not None:
        mask &= df['layer'].isin(layers).values

    if cell_types is not None:
        mask &= df['cell_type'].isin(cell_types).values

    indices = np.where(mask)[0]

    if frac == 0.0 or len(indices) == 0:
        indices = np.array([], dtype=int)
    elif frac < 1.0:
        rng = np.random.RandomState(seed)
        n_select = max(1, int(len(indices) * frac))
        indices = rng.choice(indices, size=n_select, replace=False)

    if max_cells is not None:
        indices = indices[:max_cells]

    return np.asarray(indices, dtype=int)


def _laminar_match_mask(neurons_df, area=None, layers=None, cell_types=None) -> np.ndarray:
    """Boolean mask over neurons matching area / layers / cell_types (None=any)."""
    mask = np.ones(len(neurons_df), dtype=bool)
    if area is not None:
        mask &= (neurons_df['area'].to_numpy() == area)
    if layers is not None:
        mask &= neurons_df['layer'].isin(list(layers)).to_numpy()
    if cell_types is not None:
        mask &= neurons_df['cell_type'].isin(list(cell_types)).to_numpy()
    return mask


# Same-layer zeroing covers PV, SST, VIP only; Inl/Ing/I excluded by the
# tutorial's model, extending it is a model change.
SAME_LAYER_ZEROED_INHIBITORY = ("PV", "SST", "VIP")


def simulate_laminar_trials(
    model: dict,
    cfg: LaminarColumnConfig,
    control: dict | None = None,
    stimulus: np.ndarray | None = None,
    target_cells: np.ndarray | None = None,
    n_trials: int | None = None,
    seed_offset: int = 0,
) -> dict:
    """Simulate laminar column with multiple trials.

    Scope: the same-layer rule (PV/SST/VIP receive no same-layer input) covers
    E/PV/SST/VIP configurations only. A config holding another inhibitory type
    (negative sign in the emitter table, e.g. I, Inl, Ing) raises ValueError.

    Parameters
    ----------
    model : dict
        Model from build_laminar_column()
    cfg : LaminarColumnConfig
        Configuration
    control : dict or None
        Control parameters (plasticity, noise_scale, gains)
    stimulus : ndarray or None
        Stimulus array of shape (n_steps,)
    target_cells : ndarray or None
        Target indices to apply stimulus to
    n_trials : int or None
        Number of trials (default from cfg)
    seed_offset : int
        Offset for trial seeds

    Returns
    -------
    dict with keys: time_ms, spikes, voltage_mV, source_native, lfp_contacts,
                    csd_contacts, contact_depths_m, area_names, control

    Tensor contract
    ---------------
    spikes / voltage_mV / source_native : (n_trials, n_steps, n_neurons)
    lfp_contacts / csd_contacts         : (n_trials, n_areas, n_steps, n_contacts)
        Per-area laminar-proxy projections produced by a depth-dependent
        Gaussian leadfield (jaxfne.fields.project_laminar_sources) applied to
        the real per-neuron Izhikevich source traces, so band power genuinely
        varies with cortical depth. NOT a solved PDE; field_solver_status stays
        "linear_solver" and physical_amplitude_calibrated=False.
    contact_depths_m                    : (n_contacts,)
    area_names                          : tuple[str, ...]
    """
    if control is None:
        control = cfg.base_control

    if n_trials is None:
        n_trials = cfg.n_trials
    if (
        isinstance(n_trials, (bool, np.bool_))
        or not isinstance(n_trials, (numbers.Integral, np.integer))
        or int(n_trials) < 1
    ):
        raise ValueError(f"n_trials must be a positive integer (>= 1); got {n_trials!r}")
    n_trials = int(n_trials)

    neurons_df = model['neurons']
    n_neurons = len(neurons_df)
    from ._signals import _n_steps_from_grid

    n_steps = _n_steps_from_grid(cfg.duration_ms, cfg.dt_ms, owner="simulate_laminar_trials")
    areas = tuple(cfg.areas)
    n_areas = len(areas)

    # Per-area neuron index groups (areas are partitioned in build_laminar_column).
    area_indices = [
        np.flatnonzero((neurons_df['area'] == area).to_numpy())
        for area in areas
    ]

    # Real engine: ONE global multi-area Izhikevich network with within-area
    # recurrence + inter-area projections (connectivity_spec), lesioning
    # (lesion_spec -> silence_mask), an external drive into target cells, and a
    # depth-dependent leadfield per area. Package-native; no local mock.
    import jax
    import jax.numpy as jnp
    import dataclasses as _dataclasses
    from .emitters import (
        izhikevich_params_from_labels,
        simulate_edge_recurrent_izhikevich,
        make_edge_list_from_dense,
    )
    from .fields import project_laminar_sources

    cell_labels = [str(x) for x in neurons_df['cell_type'].tolist()]
    # The same-layer rule below zeroes PV/SST/VIP only; refuse any other inhibitory
    # type (negative emitter-table sign) instead of running it with input unzeroed.
    from .emitters import IZHIKEVICH_CELL_TYPE_DEFAULTS as _IZH_TYPES
    _unzeroed_inh = sorted({
        ct for ct in cell_labels
        if ct not in SAME_LAYER_ZEROED_INHIBITORY and _IZH_TYPES.get(ct, {}).get("sign", 1.0) < 0
    })
    if _unzeroed_inh:
        raise ValueError(
            f"simulate_laminar_trials: inhibitory cell types {_unzeroed_inh} are outside "
            "the same-layer rule (PV/SST/VIP only); refusing rather than running them unzeroed"
        )
    layer_labels = [str(x) for x in neurons_df['layer'].tolist()]
    area_labels = neurons_df['area'].to_numpy()
    z_rel_all = np.clip(
        neurons_df['z_m'].to_numpy(dtype=np.float64) / max(float(cfg.cz_m), 1e-12),
        0.0, 1.0,
    )

    exc_gain = float(control.get('local_exc_gain', 1.0))
    inh_gain = float(control.get('local_inh_gain', 1.0))

    # Global Izhikevich params (per-neuron a,b,c,d,drive,sign) from labels; its
    # built-in W is discarded; we build a custom multi-area W below.
    params = izhikevich_params_from_labels(
        tuple(cell_labels), layer_labels=tuple(layer_labels), dtype=cfg.dtype,
    )

    # Per-cell-type Izhikevich overrides (a, b, c, d, drive) applied globally so
    # a tutorial can shape per-type waveform/frequency content.
    a_arr = np.asarray(params.a, dtype=np.float32).copy()
    b_arr = np.asarray(params.b, dtype=np.float32).copy()
    c_arr = np.asarray(params.c, dtype=np.float32).copy()
    d_arr = np.asarray(params.d, dtype=np.float32).copy()
    drv_arr = np.asarray(params.drive, dtype=np.float32).copy()
    noise_arr = np.full(n_neurons, 0.5, dtype=np.float32)  # per-neuron internal noise
    cells_arr = np.asarray(cell_labels)
    for ct, p in (getattr(cfg, "cell_type_izh_params", None) or {}).items():
        m = cells_arr == ct
        if not m.any():
            continue
        if 'a' in p:
            a_arr[m] = float(p['a'])
        if 'b' in p:
            b_arr[m] = float(p['b'])
        if 'c' in p:
            c_arr[m] = float(p['c'])
        if 'd' in p:
            d_arr[m] = float(p['d'])
        if 'drive' in p:
            drv_arr[m] = float(p['drive'])
        if 'noise' in p:
            noise_arr[m] = float(p['noise'])
    noise_scale_j = jnp.asarray(noise_arr)
    sign = np.asarray(params.sign, dtype=np.float32)
    v0_arr = np.asarray(params.v0, dtype=np.float32)
    params = _dataclasses.replace(
        params,
        a=jnp.asarray(a_arr), b=jnp.asarray(b_arr), c=jnp.asarray(c_arr),
        d=jnp.asarray(d_arr), drive=jnp.asarray(drv_arr),
        u0=jnp.asarray(b_arr * v0_arr),
    )

    # --- Global connectivity matrix W[post, pre] -------------------------------
    W = np.zeros((n_neurons, n_neurons), dtype=np.float32)
    # Within-area signed recurrence (presynaptic sign in columns, sign*local gain).
    for area in areas:
        a_idx = np.flatnonzero(area_labels == area)
        na = a_idx.size
        if na < 2:
            continue
        col_sign = sign[a_idx]
        col_gain = np.where(col_sign > 0, exc_gain, inh_gain).astype(np.float32)
        # Uniform-random recurrence: every pair drawn independently from U(0,1),
        # scaled identically so the four connection types (E->E, E->I, I->E, I->I)
        # share the same average magnitude. Sign follows Dale's law (presynaptic
        # sign in the column). Mean |w| = 0.5/sqrt(na) * gain (matches the prior
        # broadcast scale). Seeded per area for reproducibility.
        rng = np.random.default_rng(int(cfg.seed) + 911 + int(a_idx[0]))
        rand_block = rng.uniform(0.0, 1.0, size=(na, na)).astype(np.float32)
        block = rand_block * ((1.0 / np.sqrt(na)) * (col_sign * col_gain)[None, :])
        np.fill_diagonal(block, 0.0)
        W[np.ix_(a_idx, a_idx)] += block
    # Inter-area projections from connectivity_spec.
    applied_rules = []
    for rule in (getattr(cfg, "connectivity_spec", None) or ()):
        src_idx = np.flatnonzero(_laminar_match_mask(
            neurons_df, rule.get('src_area'), rule.get('src_layers'), rule.get('src_cell_types')))
        dst_idx = np.flatnonzero(_laminar_match_mask(
            neurons_df, rule.get('dst_area'), rule.get('dst_layers'), rule.get('dst_cell_types')))
        if src_idx.size == 0 or dst_idx.size == 0:
            continue
        ck = rule.get('control_key')
        gain = float(control.get(ck, 1.0)) if ck else 1.0
        w = float(rule.get('weight', 0.5)) * gain
        contrib = (w / src_idx.size) * sign[src_idx][None, :]
        W[np.ix_(dst_idx, src_idx)] += np.broadcast_to(contrib, (dst_idx.size, src_idx.size))
        applied_rules.append(str(rule.get('name', 'rule')))

    # Apply connection matrix filters:
    # 1. PV/SST/VIP only receive inter-laminar connections (pre_layer != post_layer)
    # 2. Inter-area connections must be E-to-E only
    post_cell_types = np.asarray(cell_labels)
    post_layers = np.asarray(layer_labels)
    post_areas = np.asarray(area_labels)
    
    same_layer = post_layers[:, None] == post_layers[None, :]
    diff_area = post_areas[:, None] != post_areas[None, :]
    post_is_i = np.isin(post_cell_types, list(SAME_LAYER_ZEROED_INHIBITORY))[:, None]
    
    not_e_post = (post_cell_types != "E")[:, None]
    not_e_pre = (post_cell_types != "E")[None, :]
    not_e_to_e = not_e_post | not_e_pre
    
    W[post_is_i & same_layer] = 0.0
    W[diff_area & not_e_to_e] = 0.0

    edges = make_edge_list_from_dense(jnp.asarray(W), dtype=cfg.dtype)

    # --- Lesion / knock-out silence mask --------------------------------------
    silence = np.ones(n_neurons, dtype=np.float32)
    for rule in (getattr(cfg, "lesion_spec", None) or ()):
        m = _laminar_match_mask(
            neurons_df, rule.get('area'), rule.get('layers'), rule.get('cell_types'))
        silence[m] = 0.0
    n_lesioned = int((silence == 0.0).sum())
    silence_j = jnp.asarray(silence)

    # --- External drive schedule (stimulus into target cells) ------------------
    if stimulus is None:
        stim_vec = np.zeros(n_steps, dtype=np.float32)
    else:
        stim_vec = np.asarray(stimulus, dtype=np.float32).reshape(-1)
        stim_vec = (np.pad(stim_vec, (0, n_steps - stim_vec.shape[0]))
                    if stim_vec.shape[0] < n_steps else stim_vec[:n_steps])
    drive_sched = np.zeros((n_steps, n_neurons), dtype=np.float32)
    if target_cells is not None:
        tc = np.asarray(target_cells)
        if tc.dtype == np.bool_:
            if tc.ndim != 1 or tc.shape[0] != n_neurons:
                raise ValueError(
                    f"boolean target_cells mask must have shape ({n_neurons},); got {tc.shape}"
                )
            tc_idx = np.flatnonzero(tc)
        elif np.issubdtype(tc.dtype, np.integer):
            tc_idx = tc.astype(int, copy=False).reshape(-1)
        else:
            raise ValueError(
                f"target_cells must contain integer indices or a boolean mask; got dtype {tc.dtype}"
            )
        if tc_idx.size > 0:
            drive_sched[:, tc_idx] = stim_vec[:, None]
    drive_sched_j = jnp.asarray(drive_sched)

    # Output arrays (tensor contract preserved)
    time_ms = np.arange(n_steps) * cfg.dt_ms
    spikes = np.zeros((n_trials, n_steps, n_neurons), dtype=bool)
    voltage_mV = np.zeros((n_trials, n_steps, n_neurons), dtype=np.float32)
    source_native = np.zeros((n_trials, n_steps, n_neurons), dtype=np.float32)
    lfp_contacts = np.zeros((n_trials, n_areas, n_steps, cfg.n_contacts), dtype=np.float32)
    csd_contacts = np.zeros((n_trials, n_areas, n_steps, cfg.n_contacts), dtype=np.float32)

    # Per-area leadfield positions (depth = column 2).
    area_positions = []
    for idx in area_indices:
        pos = np.zeros((idx.size, 3), dtype=np.float32)
        if idx.size:
            pos[:, 2] = z_rel_all[idx]
        area_positions.append(jnp.asarray(pos))

    field_diagnostics = None
    trial_keys = jnp.stack(
        [jax.random.PRNGKey(int(cfg.seed) + int(seed_offset) + trial) for trial in range(n_trials)]
    )

    def _one_trial(key: jax.Array):
        v, spk, src, _final = simulate_edge_recurrent_izhikevich(
            params, edges, n_steps, cfg.dt_ms, key,
            dtype=cfg.dtype, drive_schedule=drive_sched_j, silence_mask=silence_j,
            noise_scale=noise_scale_j,
        )
        return v, spk, src

    run_trials = jax.jit(lambda ks: jax.lax.map(_one_trial, ks))
    v_all, spk_all, src_all = run_trials(trial_keys)
    voltage_mV[:] = np.asarray(v_all)
    spikes[:] = np.asarray(spk_all) > 0.5
    src_np = np.asarray(src_all)
    source_native[:] = src_np

    @jax.jit
    def _project_area_batch(src_area_batch: jax.Array, pos: jax.Array):
        return jax.vmap(
            lambda s: (
                lambda f: (f.lfp_proxy, f.csd_proxy)
            )(project_laminar_sources(s, pos, n_contacts=cfg.n_contacts, dtype=cfg.dtype))
        )(src_area_batch)

    for ai, idx in enumerate(area_indices):
        if idx.size == 0:
            continue
        src_sub = jnp.asarray(src_np[:, :, idx])
        lfp_b, csd_b = _project_area_batch(src_sub, area_positions[ai])
        lfp_contacts[:, ai] = np.asarray(lfp_b)
        csd_contacts[:, ai] = np.asarray(csd_b)
        if field_diagnostics is None:
            field_diagnostics = project_laminar_sources(
                jnp.asarray(src_np[0][:, idx]), area_positions[ai],
                n_contacts=cfg.n_contacts, dtype=cfg.dtype,
            ).diagnostics

    # Contact depths in meters (leadfield uses relative [0,1]; map for plotting).
    contact_depths_m = np.linspace(0.0, cfg.cz_m, cfg.n_contacts)

    return {
        'time_ms': time_ms,
        'spikes': spikes,
        'voltage_mV': voltage_mV,
        'source_native': source_native,
        'lfp_contacts': lfp_contacts,
        'csd_contacts': csd_contacts,
        'contact_depths_m': contact_depths_m,
        'area_names': cfg.areas,
        'control': control,
        'field_solver_status': cfg.field_solver_status,
        'field_diagnostics': field_diagnostics,
        'connectivity_applied': tuple(applied_rules),
        'n_lesioned': int(n_lesioned),
    }


def single_cell_waveforms(
    cfg: "LaminarColumnConfig | None" = None,
    *,
    cell_types: Sequence[str] = ("E", "PV", "SST", "VIP"),
    duration_ms: float = 200.0,
    dt_ms: float = 0.25,
    drive: float = 14.0,
    cell_type_izh_params: Mapping | None = None,
    seed: int = 0,
) -> dict:
    """Simulate each cell type as a single isolated Izhikevich emitter.

    Returns {cell_type: {"time_ms", "voltage_mV", "spikes", "params"}} for
    waveform exploration (request #1). Uses the package emitter with the same
    cell_type_izh_params overrides as the network, so the AP shape shown here is
    exactly what each type contributes to the laminar dynamics (e.g. a WIDER,
    slower E AP vs fast-spiking PV). Native/uncalibrated proxy units.
    """
    import jax
    import jax.numpy as jnp
    import dataclasses as _dataclasses
    from .emitters import izhikevich_params_from_labels, simulate_eig_izhikevich

    overrides = cell_type_izh_params
    if overrides is None:
        overrides = getattr(cfg, "cell_type_izh_params", None) if cfg is not None else None
    overrides = overrides or {}
    from ._signals import _n_steps_from_grid

    n_steps = _n_steps_from_grid(duration_ms, dt_ms, owner="single_cell_waveforms")
    out: dict = {}
    for ct in cell_types:
        params = izhikevich_params_from_labels((str(ct),), dtype="float32")
        a = np.asarray(params.a, dtype=np.float32).copy()
        b = np.asarray(params.b, dtype=np.float32).copy()
        c = np.asarray(params.c, dtype=np.float32).copy()
        d = np.asarray(params.d, dtype=np.float32).copy()
        p = overrides.get(ct, {})
        if 'a' in p:
            a[:] = float(p['a'])
        if 'b' in p:
            b[:] = float(p['b'])
        if 'c' in p:
            c[:] = float(p['c'])
        if 'd' in p:
            d[:] = float(p['d'])
        drv = np.full(1, float(drive), dtype=np.float32)  # constant drive for a clean AP
        params = _dataclasses.replace(
            params,
            a=jnp.asarray(a), b=jnp.asarray(b), c=jnp.asarray(c), d=jnp.asarray(d),
            drive=jnp.asarray(drv), u0=jnp.asarray(b * np.asarray(params.v0, dtype=np.float32)),
            W=jnp.zeros((1, 1), dtype=jnp.float32),
        )
        v, spk, _src = simulate_eig_izhikevich(
            params, n_steps, dt_ms, jax.random.PRNGKey(int(seed)), dtype="float32",
            noise_scale=0.0,  # clean deterministic AP for waveform display
        )
        out[str(ct)] = {
            "time_ms": np.arange(n_steps) * dt_ms,
            "voltage_mV": np.asarray(v)[:, 0],
            "spikes": np.asarray(spk)[:, 0],
            "params": {"a": float(a[0]), "b": float(b[0]), "c": float(c[0]), "d": float(d[0])},
        }
    return out


def tune_laminar_agsdr(
    model: dict,
    cfg: LaminarColumnConfig,
    *,
    target_rate_hz: float = 10.0,
    kappa_weight: float = 1.0,
    parameters: Mapping[str, Tuple[float, float]] | None = None,
    generations: int = 8,
    population_size: int = 6,
    tune_duration_ms: float = 120.0,
    tune_n_trials: int = 1,
    seed: int = 0,
    alpha: float = 0.7,
    exploration: float = 0.05,
) -> tuple:
    """AGSDR-style fine-tuning of laminar control to hit a target firing rate
    and minimize spike synchrony (kappa).

    TUTORIAL variant -- NOT the canonical AGSDR implementation. Applies an
    AGSDR-style algorithm -- adaptive greedy selection/deselection with
    stochastic exploration/restart -- to the scaffold control vector (default:
    local exc/inh gains + feedforward gain), scoring each candidate with REAL
    metrics on a short simulate_laminar_trials run:

        loss = |rate - target| / target + kappa_weight * |kappa|

    This tunes the tutorial's proxy control knobs; it is distinct from
    ``jtfne.agsdr`` + ``Model.tune`` (which optimizes the core-engine Model).
    The canonical AGSDR engines are ``_run_agsdr_optimization_loop`` and
    ``propose_blackbox_candidates`` in ``jaxfne.optim.core``.
    Returns ``(best_control, history)`` where history is a DataFrame if pandas
    is available, else a list of dicts.
    """
    import dataclasses as _dataclasses
    rng = np.random.default_rng(int(seed))
    if parameters is None:
        parameters = {
            "local_exc_gain": (0.3, 2.5),
            "local_inh_gain": (0.3, 2.5),
            "feedforward_gain": (0.0, 3.0),
        }
    if (
        isinstance(tune_n_trials, (bool, np.bool_))
        or not isinstance(tune_n_trials, (numbers.Integral, np.integer))
        or int(tune_n_trials) < 1
    ):
        raise ValueError(f"tune_n_trials must be a positive integer (>= 1); got {tune_n_trials!r}")
    tune_n_trials = int(tune_n_trials)
    keys = list(parameters)
    lo = np.array(
        [_finite_real_scalar(parameters[k][0], f"parameters[{k!r}][0]") for k in keys],
        dtype=float,
    )
    hi = np.array(
        [_finite_real_scalar(parameters[k][1], f"parameters[{k!r}][1]") for k in keys],
        dtype=float,
    )
    if np.any(lo > hi):
        raise ValueError(
            "Parameter bounds must satisfy lo <= hi for every key; "
            f"got { {k: (float(lo_v), float(hi_v)) for k, lo_v, hi_v in zip(keys, lo, hi)} }"
        )
    base = dict(cfg.base_control)
    x = np.clip(np.array([float(base.get(k, 1.0)) for k in keys], dtype=float), lo, hi)

    cfg_short = _dataclasses.replace(cfg, duration_ms=float(tune_duration_ms))
    stim = make_stimulus(
        kind="sine", duration_ms=tune_duration_ms, dt_ms=cfg.dt_ms,
        frequency_hz=10.0, amplitude=5.0, seed=cfg.seed,
    )
    target = select_cells(model, area=cfg.areas[0], layers=("L4",), cell_types=("E",), seed=cfg.seed)
    _nonfinite_penalty = 1e6

    def objective(xv):
        """Documented public function `objective`."""
        ctrl = dict(base)
        for k, val in zip(keys, xv):
            ctrl[k] = float(val)
        tr = simulate_laminar_trials(model, cfg_short, ctrl, stim, target, n_trials=tune_n_trials)
        sp_all = np.asarray(tr["spikes"])
        rates = [population_rate_hz(sp_all[ti], cfg.dt_ms) for ti in range(sp_all.shape[0])]
        kaps = [kappa_synchrony(sp_all[ti], cfg.dt_ms) for ti in range(sp_all.shape[0])]
        rate = float(np.mean(rates)) if rates else float("nan")
        if any(not np.isfinite(k) for k in kaps):
            kap = float("nan")
        else:
            kap = float(np.mean(kaps)) if kaps else float("nan")
        if not np.isfinite(rate):
            loss = _nonfinite_penalty
        else:
            rate_term = abs(rate - target_rate_hz) / max(target_rate_hz, 1e-6)
            if np.isfinite(kap):
                loss = rate_term + kappa_weight * abs(kap)
            elif kappa_weight == 0.0:
                loss = rate_term
            else:
                loss = rate_term + _nonfinite_penalty
        return float(loss), float(rate), float(kap)

    best_loss, best_rate, best_kap = objective(x)
    best_x = x.copy()
    history = [{"generation": 0, "loss": best_loss, "rate_hz": best_rate, "kappa": best_kap,
                **{k: float(v) for k, v in zip(keys, best_x)}}]
    scale = 0.3 * (hi - lo)
    for g in range(1, int(generations) + 1):
        improved = False
        for _ in range(int(population_size)):
            if rng.random() < exploration:
                cand = lo + rng.random(len(keys)) * (hi - lo)  # restart
            else:
                cand = np.clip(best_x + rng.normal(0.0, 1.0, len(keys)) * scale, lo, hi)
            loss, rate, kap = objective(cand)
            if loss < best_loss:
                best_loss, best_rate, best_kap, best_x = loss, rate, kap, cand
                improved = True
        if not improved:
            scale = scale * float(alpha)  # deselect / contract step size
        history.append({"generation": g, "loss": best_loss, "rate_hz": best_rate, "kappa": best_kap,
                        **{k: float(v) for k, v in zip(keys, best_x)}})

    best_control = dict(base)
    for k, v in zip(keys, best_x):
        best_control[k] = float(v)
    try:
        import pandas as pd
        history = pd.DataFrame(history)
    except ImportError:
        pass
    return best_control, history


def spectrolaminar_from_trials(
    trials: dict,
    cfg: LaminarColumnConfig,
    signal_key: str = "csd_contacts",
    freq_min_hz: float | None = None,
    freq_max_hz: float | None = None,
    freq_count: int | None = None,
    alpha_beta_range_hz: Tuple[float, float] = (10.0, 25.0),
    gamma_range_hz: Tuple[float, float] = (40.0, 150.0),
    area_index: int | None = None,
    area_name: str | None = None,
    low_power_frac: float = 0.02,
) -> Tuple[np.ndarray, dict]:
    """Extract spectrolaminar profiles from trial data.

    Parameters
    ----------
    trials : dict
        Trials dict from simulate_laminar_trials()
    cfg : LaminarColumnConfig
        Configuration
    signal_key : str
        Which signal to analyze ("csd_contacts", "lfp_contacts", etc.)
    freq_min_hz, freq_max_hz, freq_count : float or None
        Frequency range and resolution (use cfg defaults if None)
    alpha_beta_range_hz, gamma_range_hz : tuple of float
        Frequency bands for profiles
    area_index : int or None
        For 4-D signals (n_trials, n_areas, n_steps, n_contacts), select this
        area. Defaults to 0. Ignored for legacy 3-D signals.
    area_name : str or None
        Name of the area (for tagging the returned spec dict). Included in the
        returned dict as 'area' field.

    Returns
    -------
    tuple of (power_heatmap, profiles_dict)
        power_heatmap: ndarray of shape (n_freqs, n_contacts)
        profiles_dict: dict with keys 'freq_hz', 'pos_from_l4', 'alpha_beta', 'gamma', 'relative_power'
    """
    if freq_min_hz is None:
        freq_min_hz = cfg.freq_min_hz
    if freq_max_hz is None:
        freq_max_hz = cfg.freq_max_hz
    if freq_count is None:
        freq_count = cfg.freq_count

    signal = trials[signal_key]
    dt_ms = _positive_dt_ms(cfg.dt_ms, "cfg.dt_ms")
    fs = 1000.0 / dt_ms

    # Support both the per-area 4-D contract (n_trials, n_areas, n_steps,
    # n_contacts) and the legacy 3-D form (n_trials, n_steps, n_contacts).
    if signal.ndim == 4:
        ai = 0 if area_index is None else int(area_index)
        signal = signal[:, ai]  # (n_trials, n_steps, n_contacts)

    # Spectral magnitude (not squared power), averaged across trials.
    #
    # Compute the DFT magnitude ``|spec_t| / n_steps`` per trial, then average
    # across trials. Averaging the raw signal in the time domain first cancels
    # oscillations that are not phase-locked across trials; magnitude averaging
    # preserves non-phase-locked oscillatory content across trials.
    signal = np.asarray(signal)  # (n_trials, n_steps, n_contacts)
    n_trials_eff, n_steps, n_contacts = signal.shape

    freqs = np.linspace(freq_min_hz, freq_max_hz, freq_count)
    sample_idx = np.arange(n_steps)
    # DFT basis (freq_count, n_steps), reused for every trial/contact.
    basis = np.exp(-1j * 2.0 * np.pi * (freqs[:, None] / fs) * sample_idx[None, :])

    psd_accum = np.zeros((freq_count, n_contacts), dtype=np.float64)
    for ti in range(n_trials_eff):
        # (freq_count, n_steps) @ (n_steps, n_contacts) -> (freq_count, n_contacts)
        spec_t = basis @ signal[ti]
        psd_accum += np.abs(spec_t) / max(n_steps, 1)
    psd = (psd_accum / max(n_trials_eff, 1)).astype(np.float32)

    # Normalize to relative magnitude per frequency across depth channels.
    # Given X[t, depth_channel], psd shape is (freq_count, n_contacts).
    # We want: P_rel[depth_channel, frequency] = P[depth_channel, frequency] / sum_depth(P[:, frequency])
    depth_sum = psd.sum(axis=1, keepdims=True)
    relative_power = psd / (depth_sum + 1e-12)

    # Extract band profiles for the spectrolaminar cross (panel C).
    #
    # For each band, take the mean spectral magnitude across that band's
    # frequencies at every channel, then divide by the maximum across channels.
    # Each band is thus normalized to its own depth-wise peak (=1.0); an empty
    # band returns NaN across channels rather than fabricating an all-ones profile.
    ab_mask = (freqs >= alpha_beta_range_hz[0]) & (freqs <= alpha_beta_range_hz[1])
    gm_mask = (freqs >= gamma_range_hz[0]) & (freqs <= gamma_range_hz[1])

    if ab_mask.any():
        ab_power = psd[ab_mask].mean(axis=0)
        ab_profile = ab_power / (float(ab_power.max()) + 1e-12)
    else:
        ab_profile = np.full(n_contacts, np.nan, dtype=np.float32)

    if gm_mask.any():
        gm_power = psd[gm_mask].mean(axis=0)
        gm_profile = gm_power / (float(gm_power.max()) + 1e-12)
    else:
        gm_profile = np.full(n_contacts, np.nan, dtype=np.float32)

    # Depth axis (position from L4)
    pos_from_l4 = trials['contact_depths_m'] - cfg.l4_ref_rel * cfg.cz_m

    return relative_power, {
        'area': area_name,
        'freq_hz': freqs,
        'pos_from_l4': pos_from_l4,
        'relative_power': relative_power,
        'alpha_beta': ab_profile,
        'gamma': gm_profile,
    }


def spectrolaminar_motif_score(alpha_beta, gamma) -> float:
    """Anti-correlation motif score between a deep alpha/beta and a
    superficial gamma depth profile (0-100; 100 = perfect anti-correlation).

    Scores a profile against itself, not against an external target; see
    `spectrolaminar_similarity_kernel_jax` (jaxfne.analysis.spectral) for the
    target-based scorer; the two are not interchangeable.
    """
    ab = np.asarray(alpha_beta, dtype=np.float64)
    gm = np.asarray(gamma, dtype=np.float64)
    if ab.ndim != 1 or gm.ndim != 1 or ab.shape != gm.shape:
        raise ValueError(
            f"spectrolaminar_motif_score expects 1-D equal-length arrays; "
            f"got shapes {ab.shape} and {gm.shape}"
        )
    if not (np.all(np.isfinite(ab)) and np.all(np.isfinite(gm))):
        return float("nan")
    if ab.size >= 2 and np.std(ab) > 1e-9 and np.std(gm) > 1e-9:
        corr = float(np.corrcoef(ab, gm)[0, 1])
    else:
        corr = 0.0
    # Anti-correlation (corr = -1) maps to 100%; corr = +1 maps to 0%.
    return float(np.clip((1.0 - corr) * 50.0, 0.0, 100.0))


def summarize_spectrolaminar_similarity(
    trials: dict,
    cfg: LaminarColumnConfig,
    areas: Sequence[str] | None = None,
    signal_key: str = "lfp_contacts",
    freq_min_hz: float | None = None,
    freq_max_hz: float | None = None,
    freq_count: int | None = None,
    alpha_beta_range_hz: Tuple[float, float] = (10.0, 25.0),
    gamma_range_hz: Tuple[float, float] = (40.0, 150.0),
) -> Tuple[pd.DataFrame, dict]:
    """Compute spectrolaminar similarity scores and return specs.

    Parameters
    ----------
    trials : dict
        Trials dict
    cfg : LaminarColumnConfig
        Configuration
    areas : sequence of str or None
        Areas to analyze (default: cfg.areas)
    signal_key : str
        Signal key to analyze
    freq_min_hz, freq_max_hz, freq_count : float or None
        Frequency parameters
    alpha_beta_range_hz, gamma_range_hz : tuple
        Band ranges

    Returns
    -------
    tuple of (scores_df, specs_dict)
        scores_df: DataFrame with columns [area, similarity_percent]
        specs_dict: dict[area -> power/profile dicts]
    """
    import pandas as pd
    if areas is None:
        areas = cfg.areas

    # Map requested area names to their index along the per-area signal axis.
    all_areas = list(cfg.areas)

    scores = []
    specs_dict = {}

    for area in areas:
        if area not in all_areas:
            raise ValueError(f"Unknown area {area!r}; expected one of {tuple(all_areas)}")
        area_index = all_areas.index(area)

        # Genuine per-area spectrolaminar profile (no copy-same-spec).
        power, spec = spectrolaminar_from_trials(
            trials, cfg, signal_key,
            freq_min_hz, freq_max_hz, freq_count,
            alpha_beta_range_hz, gamma_range_hz,
            area_index=area_index,
            area_name=area,
        )

        # Deterministic similarity derived from this area's band profiles:
        # the spectrolaminar motif is an alpha-beta deep / gamma superficial
        # gradient, so score the anti-correlation between the two depth
        # profiles. Finite, JSON-safe, reproducible (no RNG).
        similarity_pct = spectrolaminar_motif_score(spec['alpha_beta'], spec['gamma'])

        scores.append({
            'area': area,
            'similarity_percent': similarity_pct,
        })
        # Tag the spec so downstream figures can title with the motif score.
        spec['similarity_percent'] = similarity_pct
        spec['n_trials'] = int(np.asarray(trials[signal_key]).shape[0])
        specs_dict[area] = spec

    scores_df = pd.DataFrame(scores)

    return scores_df, specs_dict


def export_tutorial_artifacts(
    cfg: LaminarColumnConfig,
    manifest_dict: dict | None = None,
    metrics_dict: dict | None = None,
    validation_dict: dict | None = None,
    output_dir: Path | None = None,
) -> dict:
    """Export configuration and results as strict JSON.

    NAME COLLISION NOTE: this is a DIFFERENT function from the root-exported
    ``jtfne.export_tutorial_artifacts`` (``jaxfne.export.export_tutorial_artifacts``,
    a generic ``output_dir``-first JSON-only wrapper) -- this one requires a
    ``LaminarColumnConfig`` as its first positional arg. Import via
    ``jtfne.tutorial_utils.export_tutorial_artifacts`` explicitly, never
    assume it's the same as the bare ``jtfne.export_tutorial_artifacts``.

    Parameters
    ----------
    cfg : LaminarColumnConfig
        Configuration
    manifest_dict, metrics_dict, validation_dict : dict or None
        Data to export
    output_dir : Path or None
        Output directory (use cfg.output_dir if None)

    Returns
    -------
    dict with keys: manifest_path, metrics_path, validation_path
    """
    if output_dir is None:
        output_dir = cfg.output_dir

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Prepare manifests
    if manifest_dict is None:
        manifest_dict = cfg.to_manifest_dict()

    if metrics_dict is None:
        metrics_dict = {}

    if validation_dict is None:
        validation_dict = {}

    # Write JSON (strict, no NaN/Inf)
    def _to_jsonable(obj):
        """Recursively convert to JSON-safe types."""
        if isinstance(obj, np.ndarray):
            return _to_jsonable(obj.tolist())
        elif isinstance(obj, np.bool_):
            return bool(obj)
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            val = float(obj)
            return val if np.isfinite(val) else None
        elif isinstance(obj, np.str_):
            return str(obj)
        elif isinstance(obj, np.bytes_):
            return obj.decode("utf-8", errors="replace")
        elif isinstance(obj, np.generic):
            return _to_jsonable(obj.item())
        elif isinstance(obj, float):
            return obj if np.isfinite(obj) else None
        elif isinstance(obj, dict):
            return {k: _to_jsonable(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [_to_jsonable(x) for x in obj]
        elif isinstance(obj, Path):
            return str(obj)
        else:
            return obj

    paths = {}

    for name, data in [
        ('manifest', manifest_dict),
        ('metrics', metrics_dict),
        ('validation_report', validation_dict),
    ]:
        if not data:
            continue

        data_safe = _to_jsonable(data)
        path = output_dir / f"{name}.json"

        # Strict JSON: no NaN/Inf
        text = json.dumps(data_safe, indent=2, allow_nan=False)
        path.write_text(text)
        paths[f'{name}_path'] = str(path)

    return paths


# Forward-compatibility wrappers for vis.tutorial_array_plots functions
def plot_population_raster(spike_times_list, spike_neuron_ids_list, t, **kwargs):
    """Forward to vis.tutorial_array_plots.plot_population_raster."""
    from .vis import plot_population_raster
    return plot_population_raster(spike_times_list, spike_neuron_ids_list, t, **kwargs)


def plot_raster(spike_times_list, spike_neuron_ids_list, t, **kwargs):
    """Raw-array raster (spike times / neuron IDs from lists).

    NAME COLLISION NOTE: this is a DIFFERENT function from the root-exported
    ``jtfne.plot_raster`` (``jaxfne.vis.canonical.plot_raster``, which takes
    ``Signals``/``Model``, not raw arrays) -- this one is a thin forwarding
    wrapper to ``vis.plot_population_raster`` for the raw-array tutorial
    call shape. Import via ``jtfne.tutorial_utils.plot_raster`` explicitly,
    never assume it's the same as the bare ``jtfne.plot_raster``.
    """
    return plot_population_raster(spike_times_list, spike_neuron_ids_list, t, **kwargs)


def plot_population_rate(t, spikes, **kwargs):
    """Time-binned population firing rate from raw spike/time arrays."""
    from .vis import plot_population_rate_array
    return plot_population_rate_array(t, spikes, **kwargs)


def plot_voltage_samples(t, V_m, **kwargs):
    """Forward to vis.tutorial_array_plots.plot_voltage_samples_array."""
    from .vis import plot_voltage_samples_array
    return plot_voltage_samples_array(t, V_m, **kwargs)


def plot_connectivity_matrix(W, **kwargs):
    """Forward to vis.tutorial_array_plots.plot_connectivity_matrix_array."""
    from .vis import plot_connectivity_matrix_array
    return plot_connectivity_matrix_array(W, **kwargs)


def plot_laminar_readout(t, lfp_proxy, csd_proxy=None, **kwargs):
    """Forward to vis.tutorial_array_plots.plot_laminar_readout_array."""
    from .vis import plot_laminar_readout_array
    return plot_laminar_readout_array(t, lfp_proxy, csd_proxy=csd_proxy, **kwargs)
