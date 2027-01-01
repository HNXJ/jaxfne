"""Hand simulation output to jnwb in jnwb's conventions.

jnwb: data/signal -> processing -> analysis -> results.
jaxfne: model/signal -> implementation -> simulation -> results.

``to_jnwb`` turns one ``Signals`` into plain numpy arrays and metadata that
jnwb functions take directly: sampling rate in Hz, times in seconds, spikes
as per-unit spike-time arrays, time on axis 0. It reads only ``Signals`` and
its ``FieldOutput`` and does not import jnwb, so it works without jnwb
installed.

Field readouts stay proxies. ``lfp_proxy``, ``csd_proxy`` and ``phi_e_proxy``
carry ``field_level`` (``RELATIVE_PROXY`` until an explicit calibration) and
``field_calibration`` and are never relabelled as volts; jnwb operations
that require volts, such as ``current_source_density_1d``, are not valid on
a ``RELATIVE_PROXY`` view. ``contact_depths`` are passed as recorded, with no
unit attached.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Optional

import jax.numpy as jnp
import numpy as np

# Bridges whose ``spikes`` mark every sample at or above a voltage threshold,
# not spike events. The trace bridges also record ``metadata['spike_threshold']``.
_LEVEL_SPIKE_BRIDGES = frozenset({"jaxley_hh_laminar_field"})


@dataclass(frozen=True)
class JnwbView:
    """One simulation run as jnwb inputs. Arrays are read-only numpy, time on axis 0."""

    fs_hz: float
    dt_ms: float
    t0_s: float
    n_steps: int
    spike_times_s: tuple[np.ndarray, ...]
    V_m: np.ndarray
    sources: Optional[np.ndarray]
    lfp_proxy: Optional[np.ndarray]
    csd_proxy: Optional[np.ndarray]
    phi_e_proxy: Optional[np.ndarray]
    contact_depths: Optional[np.ndarray]
    field_level: Optional[str]
    field_calibration: Any
    representation: Optional[str]
    neuron_metadata: Any
    metadata: dict[str, Any]
    V_d: Optional[np.ndarray] = None
    I_ax_solved: Optional[np.ndarray] = None
    I_ax_raw: Optional[np.ndarray] = None
    I_ax_active: Optional[np.ndarray] = None
    I_reset: Optional[np.ndarray] = None
    q: Optional[np.ndarray] = None

    @property
    def time_s(self) -> np.ndarray:
        """Sample times in seconds, float64, rebuilt from ``t0_s`` and ``dt_ms``."""
        return self.t0_s + np.arange(self.n_steps, dtype=np.float64) * (self.dt_ms / 1000.0)


def _array(x: Any) -> Optional[np.ndarray]:
    """Read-only numpy view; sub-32-bit floats (bfloat16, float16) widen exactly to float32."""
    if x is None:
        return None
    arr = np.asarray(x)
    if jnp.issubdtype(arr.dtype, jnp.floating) and arr.dtype.itemsize < 4:
        arr = arr.astype(np.float32)
    else:
        arr = arr.view()
    arr.flags.writeable = False
    return arr


def _resolve_dt_ms(time_ms: np.ndarray, metadata: dict[str, Any]) -> float:
    from ._runtime_config import is_finite_real_scalar

    n = time_ms.shape[0]
    meta_dt = metadata.get("dt_ms")
    if meta_dt is not None:
        if not is_finite_real_scalar(meta_dt):
            raise ValueError(f"to_jnwb: metadata dt_ms must be positive and finite, got {meta_dt!r}")
        dt = float(meta_dt)
        if dt <= 0.0:
            raise ValueError(f"to_jnwb: metadata dt_ms must be positive and finite, got {meta_dt!r}")
    elif n < 2:
        raise ValueError("to_jnwb: one sample and no metadata dt_ms; the sampling rate is unknown")
    else:
        dt = (float(time_ms[-1]) - float(time_ms[0])) / (n - 1)
        if not (np.isfinite(dt) and dt > 0):
            raise ValueError(f"to_jnwb: time_ms is not finite and increasing (derived dt_ms={dt!r})")
    if n < 2:
        return dt
    t = time_ms.astype(np.float64)
    if not np.all(np.isfinite(t)) or t[-1] <= t[0]:
        raise ValueError("to_jnwb: time_ms is not finite and increasing")
    # Each sample must sit within a quarter step of t0 + k*dt, widened to the
    # rounding the time axis dtype allows (a bfloat16 axis rounds 0.1 to 0.10009766).
    eps = float(jnp.finfo(time_ms.dtype).eps) if jnp.issubdtype(time_ms.dtype, jnp.floating) else 0.0
    tol = np.maximum(0.25 * dt, 4.0 * eps * np.abs(t))
    dev = np.abs(t - (t[0] + np.arange(n, dtype=np.float64) * dt))
    if np.any(dev > tol):
        k = int(np.argmax(dev - tol))
        raise ValueError(
            f"to_jnwb: time_ms is not uniform at dt_ms={dt}: sample {k} is {t[k]} ms, "
            f"expected {t[0] + k * dt} ms; the sampling rate is ambiguous"
        )
    return dt


def to_jnwb(signals: Any) -> JnwbView:
    """Return ``signals`` as a ``JnwbView``.

    The sampling rate comes from ``metadata['dt_ms']`` when present, else from
    the span of ``time_ms``, and every sample of ``time_ms`` must agree with
    it. ``t0`` is ``time_ms[0]``; a spike at step ``k`` has time
    ``t0 + k * dt`` (float64, seconds), so the rounding of later ``time_ms``
    samples does not reach spike times. A count of ``c`` at one step gives
    ``c`` equal times. Bridge spikes that mark every sample at or above a
    voltage threshold (Jaxley bridges) become one event per upward crossing,
    recorded as ``metadata['jnwb_view_spikes']``. The view copies ``metadata``
    and exposes arrays read-only, so changing the view cannot change
    ``signals``.

    Raises:
        ValueError: ``V_m`` or ``spikes`` is not ``(n_steps, n_units)``; the
            time axis is not finite, increasing and uniform at ``dt_ms``; or
            ``spikes`` holds values other than non-negative integers (0 or 1
            for threshold levels).
    """
    time_ms = np.asarray(signals.time_ms)
    spikes = np.asarray(signals.spikes)
    metadata = copy.deepcopy(dict(signals.metadata or {}))
    if time_ms.ndim != 1:
        raise ValueError(f"to_jnwb: time_ms must be 1D, got shape {time_ms.shape}")
    n = time_ms.shape[0]
    V_m = _array(signals.V_m)
    for name, arr in (("V_m", V_m), ("spikes", spikes)):
        if arr is None or arr.ndim != 2 or arr.shape[0] != n:
            shape_desc = "None" if arr is None else str(arr.shape)
            raise ValueError(
                f"to_jnwb: {name} must be (n_steps={n}, n_units), got shape {shape_desc}; "
                "trial batches convert one run at a time"
            )
    if spikes.shape != V_m.shape:
        raise ValueError(f"to_jnwb: spikes {spikes.shape} and V_m {V_m.shape} differ in shape")
    if spikes.dtype.kind not in ("b", "i", "u", "f"):
        raise ValueError(
            f"to_jnwb: spikes must have a real numeric or boolean dtype, got {spikes.dtype}"
        )
    if metadata.get("spike_threshold") is not None or metadata.get("bridge") in _LEVEL_SPIKE_BRIDGES:
        # Threshold levels -> upward crossings (0 -> 1). A trace already above
        # threshold at step 0 has no observed crossing there and gives no event.
        if spikes.dtype.kind == "b":
            level_bool = spikes
        elif spikes.dtype.kind in ("i", "u"):
            if not np.all((spikes == 0) | (spikes == 1)):
                raise ValueError("to_jnwb: threshold-level spikes must be 0 or 1")
            level_bool = spikes == 1
        else:
            level = spikes.astype(np.float64)
            if not np.all(np.isin(level, (0.0, 1.0))):
                raise ValueError("to_jnwb: threshold-level spikes must be 0 or 1")
            level_bool = level == 1.0
        spikes = np.zeros(level_bool.shape, dtype=np.int64)
        spikes[1:] = level_bool[1:] & ~level_bool[:-1]
        metadata["jnwb_view_spikes"] = "upward_crossings_of_threshold_levels"

    dt_ms = _resolve_dt_ms(time_ms, metadata)
    if "sources_unit" not in metadata and isinstance(metadata.get("source_contract"), Mapping):
        sc_unit = metadata["source_contract"].get("unit") or metadata["source_contract"].get("units")
        if sc_unit is not None:
            metadata["sources_unit"] = str(sc_unit)
    t0_s = float(time_ms[0]) / 1000.0 if n else 0.0
    dt_s = dt_ms / 1000.0
    i64_max = np.iinfo(np.int64).max
    if spikes.dtype.kind == "b":
        counts = spikes.astype(np.int64)
    elif spikes.dtype.kind == "i":
        if np.any(spikes < 0):
            raise ValueError(
                "to_jnwb: spikes must be non-negative integer counts per step; "
                "a rate or probability readout has no spike times"
            )
        counts = spikes.astype(np.int64, copy=False)
    elif spikes.dtype.kind == "u":
        if np.any(spikes > np.uint64(i64_max)):
            raise ValueError(f"to_jnwb: spike count exceeds int64 max ({i64_max})")
        counts = spikes.astype(np.int64)
    else:
        counts_f = spikes.astype(np.float64)
        if not np.all(np.isfinite(counts_f)) or np.any(counts_f < 0) or np.any(counts_f != np.rint(counts_f)):
            raise ValueError(
                "to_jnwb: spikes must be non-negative integer counts per step; "
                "a rate or probability readout has no spike times"
            )
        if np.any(counts_f >= float(2**63)):
            raise ValueError(f"to_jnwb: spike count exceeds int64 max ({i64_max})")
        counts = counts_f.astype(np.int64)
    # A count c at step k becomes c spike times at t0 + k*dt.
    n_units = counts.shape[1]
    t_idx, u_idx = np.nonzero(counts)
    if t_idx.size == 0:
        empty = _array(np.empty((0,), dtype=np.float64))
        assert empty is not None
        spike_times_s = tuple(empty for _ in range(n_units))
    else:
        c_nz = counts[t_idx, u_idx]
        if c_nz.max() > 1:
            t_rep = np.repeat(t_idx, c_nz)
            u_rep = np.repeat(u_idx, c_nz)
        else:
            t_rep = t_idx
            u_rep = u_idx
        order = np.argsort(u_rep, kind="stable")
        t_sorted = t0_s + t_rep[order].astype(np.float64) * dt_s
        edges = np.cumsum(np.bincount(u_rep, minlength=n_units))[:-1]
        spike_times_s = tuple(_array(part) for part in np.split(t_sorted, edges))

    field = signals.field
    sources = _array(signals.sources)
    V_d = _array(getattr(signals, "V_d", None))
    I_ax_solved = _array(getattr(signals, "I_ax_solved", None))
    I_ax_raw = _array(getattr(signals, "I_ax_raw", None))
    I_ax_active = _array(getattr(signals, "I_ax_active", None))
    I_reset = _array(getattr(signals, "I_reset", None))
    q = _array(getattr(signals, "q", None))

    if V_d is not None or metadata.get("emitter_family") == "adex2comp":
        metadata.setdefault("V_m_unit", "mV")
    if V_d is not None:
        metadata.setdefault("V_d_unit", "mV")
    for name, arr in (
        ("I_ax_solved", I_ax_solved),
        ("I_ax_raw", I_ax_raw),
        ("I_ax_active", I_ax_active),
        ("I_reset", I_reset),
    ):
        if arr is not None:
            metadata.setdefault(f"{name}_unit", "pA")
    if sources is not None and metadata.get("axial_source_mode") in ("i_ax_solved", "i_ax_active"):
        metadata.setdefault("sources_unit", "pA")
    if q is not None:
        metadata.setdefault("q_unit", "dimensionless")

    return JnwbView(
        fs_hz=1000.0 / dt_ms,
        dt_ms=dt_ms,
        t0_s=t0_s,
        n_steps=n,
        spike_times_s=spike_times_s,
        V_m=V_m,
        sources=sources,
        lfp_proxy=None if field is None else _array(field.lfp_proxy),
        csd_proxy=None if field is None else _array(field.csd_proxy),
        phi_e_proxy=None if field is None else _array(field.phi_e_proxy),
        contact_depths=None if field is None else _array(field.contact_depths),
        field_level=None if field is None else str(field.epistemic_level),
        field_calibration=None if field is None else copy.deepcopy(field.calibration),
        representation=metadata.get("representation"),
        neuron_metadata=metadata.get("neuron_metadata"),
        metadata=metadata,
        V_d=V_d,
        I_ax_solved=I_ax_solved,
        I_ax_raw=I_ax_raw,
        I_ax_active=I_ax_active,
        I_reset=I_reset,
        q=q,
    )


@dataclass(frozen=True)
class JnwbTrials:
    """A trial batch as jnwb inputs: one ``JnwbView`` per trial on a shared time grid."""

    fs_hz: float
    dt_ms: float
    t0_s: float
    n_steps: int
    trial_ids: tuple[str, ...]
    condition_labels: tuple[Optional[str], ...]
    views: tuple[JnwbView, ...]
    batch_id: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def stack(self, name: str) -> np.ndarray:
        """``(n_trials, n_steps, ...)`` read-only array of view field ``name`` (trials on axis 0)."""
        parts = [getattr(v, name) for v in self.views]
        if any(p is None for p in parts):
            raise ValueError(f"to_jnwb_trials: {name!r} was not recorded in every trial")
        if not all(isinstance(p, np.ndarray) and p.shape[:1] == (self.n_steps,) for p in parts):
            raise ValueError(f"to_jnwb_trials: {name!r} is not a per-step array")
        out = np.stack(parts)
        out.flags.writeable = False
        return out


def to_jnwb_trials(batch: Any) -> JnwbTrials:
    """Return a ``TrialBatchResult`` as ``JnwbTrials``, trial order kept.

    Every trial is converted with ``to_jnwb`` and must share ``dt_ms``, ``t0``,
    ``n_steps`` and the unit count, so trial ``i`` of ``stack(...)`` is
    ``batch.results[i]``.

    Raises:
        ValueError: the batch is empty, a trial failed or has no signals (a
            dropped trial would shift every later index; filter the batch
            first), or the trials do not share one time grid and unit count.
    """
    results = tuple(batch.results)
    if not results:
        raise ValueError("to_jnwb_trials: empty batch")
    failed = [r.trial_id for r in results if not r.success or r.signals is None]
    if failed:
        raise ValueError(f"to_jnwb_trials: trials without signals {failed}; filter the batch first")
    views = tuple(to_jnwb(r.signals) for r in results)
    first = views[0]
    for r, v in zip(results, views):
        if (v.dt_ms, v.t0_s, v.n_steps, v.V_m.shape) != (first.dt_ms, first.t0_s, first.n_steps, first.V_m.shape):
            raise ValueError(
                f"to_jnwb_trials: trial {r.trial_id!r} has dt_ms={v.dt_ms}, t0_s={v.t0_s}, "
                f"V_m {v.V_m.shape}; trial {results[0].trial_id!r} has dt_ms={first.dt_ms}, "
                f"t0_s={first.t0_s}, V_m {first.V_m.shape}"
            )
    return JnwbTrials(
        fs_hz=first.fs_hz,
        dt_ms=first.dt_ms,
        t0_s=first.t0_s,
        n_steps=first.n_steps,
        trial_ids=tuple(str(r.trial_id) for r in results),
        condition_labels=tuple(r.condition_label for r in results),
        views=views,
        batch_id=getattr(batch, "batch_id", None),
        metadata=copy.deepcopy(dict(getattr(batch, "metadata", None) or {})),
    )


def jnwb_series_units(view: JnwbView) -> dict[str, str]:
    """Return physical or proxy unit strings for each present time-series on ``view``."""
    meta = view.metadata or {}
    units: dict[str, str] = {}
    for key in ("V_m", "V_d", "I_ax_solved", "I_ax_raw", "I_ax_active", "I_reset", "sources", "q"):
        if getattr(view, key, None) is not None:
            unit = meta.get(f"{key}_unit")
            if unit is None and key == "sources" and isinstance(meta.get("source_contract"), Mapping):
                unit = meta["source_contract"].get("unit") or meta["source_contract"].get("units")
            if unit is not None:
                units[key] = str(unit)
    for proxy_key in ("lfp_proxy", "csd_proxy", "phi_e_proxy"):
        if getattr(view, proxy_key, None) is not None:
            cal_obj = view.field_calibration
            tx = getattr(cal_obj, "transform", None)
            if tx is None and isinstance(cal_obj, Mapping):
                tx = cal_obj.get("transform")
            q_units_raw = getattr(tx, "quantity_units", None)
            if q_units_raw is None and isinstance(tx, Mapping):
                q_units_raw = tx.get("quantity_units")
            q_units = dict(q_units_raw or ())
            tx_units = getattr(tx, "units", None)
            if tx_units is None and isinstance(tx, Mapping):
                tx_units = tx.get("units")

            cal_unit: Optional[str] = None
            if proxy_key in q_units:
                cal_unit = q_units[proxy_key]
            elif proxy_key in ("lfp_proxy", "phi_e_proxy") and isinstance(tx_units, str) and tx_units.strip():
                cal_unit = tx_units
            elif proxy_key == "csd_proxy" and isinstance(tx_units, str) and "/" in tx_units:
                cal_unit = tx_units
            elif isinstance(cal_obj, Mapping):
                explicit_key = cal_obj.get(f"{proxy_key}_unit")
                if isinstance(explicit_key, str) and explicit_key.strip():
                    cal_unit = explicit_key
                else:
                    fallback = cal_obj.get("units") or cal_obj.get("unit")
                    if isinstance(fallback, str) and fallback.strip() and (
                        proxy_key != "csd_proxy" or "/" in fallback
                    ):
                        cal_unit = fallback

            if cal_obj is not None and cal_unit is None:
                unit = meta.get(f"{proxy_key}_unit") or "RELATIVE_PROXY"
            else:
                unit = meta.get(f"{proxy_key}_unit") or cal_unit or view.field_level
            units[proxy_key] = str(unit) if unit is not None else "proxy (uncalibrated)"
    return units


__all__ = ["JnwbTrials", "JnwbView", "jnwb_series_units", "to_jnwb", "to_jnwb_trials"]
