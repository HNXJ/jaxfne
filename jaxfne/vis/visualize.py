"""Standard 8-panel simulation visualization bundle (optional, zero-overhead).

`sources = jtfne.simulate(model)` remains the sole simulation contract.
`jtfne.visualize(model, signals)` is an additive, optional post-hoc layer
that reuses the existing jaxfne.vis surface; it adds no numerics, no new
field solver, and no physical-amplitude claim. All panels are proxy
readouts (relative units) backed by the same Izhikevich scaffold.

8 panels
--------
1. Network structure (positions/layers/E-I)
2. Connectivity (matrix / sparse)
3. Parameter summary (weights/delays/state ownership)
4. Raster
5. Population rates
6. State traces (V, H, W)
7. Source Q (source proxy)
8. Field/probe (LFP-like)

Backend
-------
* ``backend="static"``: matplotlib (default, Agg-safe, no GUI)
* ``backend="plotly"``: interactive Plotly (requires ``pip install jaxfne[viz]``)
* ``backend="both"``: return dict with ``*_static`` + ``*_plotly`` keys

Large-network handling
----------------------
All panels downsample deterministically for N > thresholds (no OOM, no
dense NxN allocation). See ``LARGE_N_*`` constants below.

Zero-overhead guarantee
-----------------------
This module is *not* imported by ``jaxfne.core`` or ``jaxfne._model``.
It is loaded lazily on first ``jtfne.visualize`` / ``jtfne.vis.visualize``
attribute access (see :class:`jaxfne._RuntimeModuleWrapper`). A fresh
``import jaxfne.core`` must not attach matplotlib/plotly; covered by
``test_simulation_engine_has_zero_graphics_overhead``.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

# Large-network thresholds; deterministic, artifact-visible in receipt.
LARGE_N_RASTER = 2000
LARGE_N_CONNECTIVITY = 600
LARGE_N_GEOMETRY = 5000
MAX_RASTER_POINTS = 200_000
MAX_CONNECTIVITY_EDGES = 8000
MAX_TRACE_NEURONS = 8
DEFAULT_SAMPLE_SEED = 0

PANEL_KEYS: tuple[str, ...] = (
    "01_network_structure",
    "02_connectivity",
    "03_parameter_summary",
    "04_raster",
    "05_population_rates",
    "06_state_traces",
    "07_source",
    "08_field_probe",
)


# ── small helpers (no graphics import) ─────────────────────────────────────

def _to_numpy(arr: Any) -> Any:
    """Device-to-host safe conversion without importing matplotlib/plotly."""
    if arr is None:
        return None
    from .core import prepare_static_plot_matrix

    try:
        return prepare_static_plot_matrix(arr)
    except Exception:
        return arr


def _get_time_ms(signals: Any) -> Any:
    raw = getattr(signals, "time_ms", None)
    if raw is None and isinstance(signals, dict):
        raw = signals.get("time_ms")
    arr = _to_numpy(raw)
    if arr is None:
        return None
    return arr


def _get_spikes(signals: Any) -> Any:
    raw = getattr(signals, "spikes", None)
    if raw is None and isinstance(signals, dict):
        raw = signals.get("spikes")
    return _to_numpy(raw)


def _get_sources(signals: Any) -> Any:
    raw = getattr(signals, "sources", None)
    if raw is None and isinstance(signals, dict):
        raw = signals.get("sources")
    return _to_numpy(raw)


def _get_vm(signals: Any) -> Any:
    raw = getattr(signals, "V_m", None)
    if raw is None and isinstance(signals, dict):
        raw = signals.get("V_m")
    return _to_numpy(raw)


def _get_field(signals: Any) -> Any:
    field = getattr(signals, "field", None)
    if field is None and isinstance(signals, dict):
        field = signals.get("field")
    return field


def _get_metadata(signals: Any) -> dict[str, Any]:
    meta = signals.get("metadata") if isinstance(signals, dict) else getattr(signals, "metadata", None)
    return meta if isinstance(meta, dict) else {}


def _infer_dt_ms(signals: Any, time_ms: Any, *, default: float | None = None) -> float | None:
    """Derive positive finite dt_ms from metadata, else time_ms[1] - time_ms[0], else default."""
    import math

    meta = _get_metadata(signals)
    raw = meta.get("dt_ms")
    if raw is not None and not isinstance(raw, bool):
        try:
            dt = float(raw)
            if math.isfinite(dt) and dt > 0.0:
                return dt
        except Exception:
            pass
    if time_ms is not None:
        try:
            import numpy as _np

            t = _np.asarray(time_ms)
            if t.ndim == 1 and t.size >= 2:
                dt = float(t[1] - t[0])
                if math.isfinite(dt) and dt > 0.0:
                    return dt
        except Exception:
            pass
    return default


def _trace_time_axis(time_ms: Any, n_steps: int) -> tuple[Any, str]:
    """Return (x, xlabel) matching n_steps without slicing time_ms or mislabeling indices."""
    import numpy as _np

    if time_ms is None:
        return _np.arange(n_steps), "Time step index"
    t = _np.asarray(time_ms)
    if t.ndim != 1 or t.size == 0:
        return _np.arange(n_steps), "Time step index"
    if t.size == n_steps:
        return t, "Time (ms)"
    if t.size >= 2:
        return _np.linspace(float(t[0]), float(t[-1]), n_steps), "Time (ms, uniform grid)"
    return _np.arange(n_steps), "Time step index"


def _plotly_fallback_figure(title: str, message: str, cause: BaseException | None = None) -> Any:
    """Return a placeholder Plotly figure, or raise ImportError if Plotly is absent."""
    try:
        import plotly.graph_objects as go
    except ImportError as import_exc:
        if cause is not None:
            raise ImportError(
                f"{title}: Plotly backend unavailable ({import_exc}); original error: {cause}"
            ) from cause
        raise ImportError(f"{title}: Plotly backend unavailable ({import_exc})") from import_exc
    fig = go.Figure()
    fig.add_annotation(text=message.replace("\n", "<br>"), showarrow=False)
    fig.update_layout(title=title)
    return fig


def _close_mpl_figures(figures: Dict[str, Any]) -> None:
    mpl_figs = [f for f in figures.values() if f is not None and type(f).__module__.startswith("matplotlib.")]
    if not mpl_figs:
        return
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return
    for fig in mpl_figs:
        try:
            plt.close(fig)
        except Exception:
            pass


def _neuron_rows(model: Any, signals: Any) -> list[dict[str, Any]]:
    """Resolve neuron metadata rows, preferring model.neuron_table, then signals.metadata."""
    # model path
    if model is not None and hasattr(model, "neuron_table"):
        try:
            rows = model.neuron_table()
            if rows:
                return [dict(r) for r in rows]
        except Exception:
            pass
    # also handle model.static["neuron_metadata"]
    if model is not None and hasattr(model, "static"):
        try:
            rows = (model.static or {}).get("neuron_metadata")
            if rows:
                return [dict(r) for r in rows]
        except Exception:
            pass
    rows = _get_metadata(signals).get("neuron_metadata")
    if rows:
        return [dict(r) for r in rows]
    return []


def _edge_info(model: Any) -> Optional[dict[str, Any]]:
    """Return edge_list info if present, else None."""
    if model is None or not hasattr(model, "params"):
        return None
    try:
        edge = model.params.get("edge_list") if isinstance(model.params, dict) else getattr(model.params, "edge_list", None)
    except Exception:
        edge = None
    if edge is None:
        return None
    try:

        pre = _to_numpy(edge.pre)
        post = _to_numpy(edge.post)
        if getattr(edge, "weight_storage", "per_edge") == "per_edge":
            w = _to_numpy(edge.weight)
        else:
            from jaxfne.emitters import resolve_edge_weight

            _get = getattr(model.params, "get", None)
            emitter = _get("emitter") if callable(_get) else getattr(model.params, "emitter", None)
            w = _to_numpy(
                resolve_edge_weight(
                    edge,
                    edge.weight.dtype,
                    presynaptic_sign=getattr(emitter, "sign", None),
                )
            )
        from jaxfne.emitters import resolve_edge_delay_steps, resolve_edge_tau_ms

        tau = (
            _to_numpy(resolve_edge_tau_ms(edge, edge.weight.dtype))
            if hasattr(edge, "tau_ms")
            else None
        )
        delay = (
            _to_numpy(resolve_edge_delay_steps(edge))
            if hasattr(edge, "delay_steps")
            else None
        )
        return {"pre": pre, "post": post, "weight": w, "tau_ms": tau, "delay_steps": delay, "n_edges": int(pre.shape[0]) if pre is not None else 0}
    except Exception:
        return None


def _dense_weight_matrix(model: Any) -> Any:
    if model is None or not hasattr(model, "params"):
        return None
    try:
        params = model.params
        emitter = None
        if isinstance(params, dict):
            emitter = params.get("emitter")
        else:
            emitter = getattr(params, "emitter", None)
        if emitter is None:
            return None
        W = getattr(emitter, "W", None)
        if W is None:
            W = getattr(emitter, "G", None)
        arr = _to_numpy(W)
        if arr is None or arr.size == 0 or arr.shape == (0, 0):
            return None
        return arr
    except Exception:
        return None


def _hdp_diagnostics(model: Any, signals: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    # model.last_hdp_diagnostics()
    if model is not None and hasattr(model, "last_hdp_diagnostics"):
        try:
            d = model.last_hdp_diagnostics()
            if isinstance(d, dict):
                out.update(d)
        except Exception:
            pass
        # also direct attribute
        try:
            d2 = getattr(model, "_last_hdp_diag", None)
            if isinstance(d2, dict):
                for k, v in d2.items():
                    out.setdefault(k, v)
        except Exception:
            pass
    meta = _get_metadata(signals)
    if "hdp" in meta and isinstance(meta["hdp"], dict):
        for k, v in meta["hdp"].items():
            out.setdefault(k, _to_numpy(v) if hasattr(v, "shape") else v)
    # convert any JAX arrays
    for k, v in list(out.items()):
        if hasattr(v, "shape") and hasattr(v, "dtype"):
            out[k] = _to_numpy(v)
    return out


# ── per-panel builders (import matplotlib/plotly lazily inside each) ────────

def _panel_network_structure(model: Any, signals: Any, *, backend: str = "static") -> Any:
    if backend == "plotly":
        try:
            # Prefer canonical vis entry point (adds consistent layout override handling).
            from jaxfne.vis.canonical import plot_network_3d

            fig = plot_network_3d(model, signals, backend="plotly")
            return fig
        except Exception:
            # fallback: direct visualize_network_3d
            try:
                from jaxfne.vis.network3d import visualize_network_3d

                # Cap for very large networks; caller-visible sample
                rows = _neuron_rows(model, signals)
                if len(rows) > LARGE_N_GEOMETRY:
                    import numpy as _np

                    rng = _np.random.default_rng(DEFAULT_SAMPLE_SEED)
                    idx = rng.choice(len(rows), size=LARGE_N_GEOMETRY, replace=False)
                    idx = sorted(idx)
                    rows_sub = [rows[i] for i in idx]
                    # build a DataFrame-like list passed to visualize_network_3d
                    fig = visualize_network_3d(rows_sub, show_layers=False)
                    # annotate sampling
                    try:
                        fig.add_annotation(text=f"sampled {LARGE_N_GEOMETRY}/{len(rows)} neurons", showarrow=False)
                    except Exception:
                        pass
                    return fig
                return visualize_network_3d(model if hasattr(model, "neuron_table") else signals)
            except Exception as exc:
                return _plotly_fallback_figure(
                    "Network structure — fallback",
                    f"Network structure (plotly unavailable):\n{exc}",
                    cause=exc,
                )
    # static
    from jaxfne.vis.core import require_matplotlib

    require_matplotlib()
    import matplotlib.pyplot as plt

    rows = _neuron_rows(model, signals)
    if not rows:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "neuron_metadata not available\n(declared geometry proxy requires model with positions)", ha="center", va="center")
        ax.set_title("Network structure — no geometry metadata")
        return fig
    # Delegate to existing geometry3d (handles subsampling internally) but ensure cap
    try:
        from jaxfne.vis.network3d import geometry3d

        # geometry3d can take either signals or model; pass whichever has rows
        obj = signals if _get_metadata(signals).get("neuron_metadata") else model
        # large-N cap: pass a truncated row list via transient object
        if len(rows) > LARGE_N_GEOMETRY:
            # Build a lightweight signals-like holder with truncated rows
            import types

            import numpy as _np

            rng = _np.random.default_rng(DEFAULT_SAMPLE_SEED)
            idx = sorted(rng.choice(len(rows), size=LARGE_N_GEOMETRY, replace=False).tolist())
            rows_sub = [rows[i] for i in idx]
            holder = types.SimpleNamespace(metadata={"neuron_metadata": rows_sub})
            fig = geometry3d(holder)
            # add small annotation about sampling
            try:
                fig.text(0.5, 0.01, f"sampled {LARGE_N_GEOMETRY}/{len(rows)} neurons for display", ha="center", fontsize=8, color="gray")
            except Exception:
                pass
            return fig
        return geometry3d(obj)
    except Exception as exc:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, f"geometry3d failed:\n{exc}", ha="center", va="center", fontsize=9)
        ax.set_title("Network structure — error fallback")
        return fig


def _panel_connectivity(model: Any, signals: Any, *, backend: str = "static") -> Any:
    if backend == "plotly":
        try:
            from jaxfne.vis.canonical import plot_connectivity

            # cap edges for plotly: sampling inside plot_connectivity via max_neurons
            n_neurons = 0
            try:
                n_neurons = len(_neuron_rows(model, signals)) or 0
            except Exception:
                pass
            if n_neurons > LARGE_N_CONNECTIVITY:
                return plot_connectivity(model, backend="plotly", max_neurons=LARGE_N_CONNECTIVITY)
            return plot_connectivity(model, backend="plotly")
        except Exception as exc:
            return _plotly_fallback_figure(
                "Connectivity — fallback",
                f"Plotly connectivity unavailable:\n{exc}",
                cause=exc,
            )
    # static: handle dense vs sparse without O(N^2) alloc
    from jaxfne.vis.core import require_matplotlib

    require_matplotlib()
    import matplotlib.pyplot as plt
    import numpy as _np

    edge = _edge_info(model)
    W = _dense_weight_matrix(model)

    n_neurons = 0
    try:
        rows = _neuron_rows(model, signals)
        n_neurons = len(rows)
        if n_neurons == 0 and W is not None:
            n_neurons = int(W.shape[0])
        elif n_neurons == 0 and edge is not None:
            # infer from max index
            m = int(max(int(_np.max(edge["pre"])), int(_np.max(edge["post"]))) + 1) if edge["n_edges"] > 0 else 0
            n_neurons = m
    except Exception:
        pass

    # Choose rendering path
    if edge is not None and edge["n_edges"] > 0:
        n_edges = edge["n_edges"]
        # Large-edge cap; deterministic subsample
        if n_edges > MAX_CONNECTIVITY_EDGES:
            rng = _np.random.default_rng(DEFAULT_SAMPLE_SEED)
            sel = rng.choice(n_edges, size=MAX_CONNECTIVITY_EDGES, replace=False)
            sel = _np.sort(sel)
            pre = edge["pre"][sel]
            post = edge["post"][sel]
            w = edge["weight"][sel]
            subtitle = f"sparse scatter — sampled {MAX_CONNECTIVITY_EDGES}/{n_edges} edges (N={n_neurons})"
        else:
            pre, post, w = edge["pre"], edge["post"], edge["weight"]
            subtitle = f"sparse scatter — {n_edges} edges (N={n_neurons})"
        tau = edge["tau_ms"]
        delay = edge["delay_steps"]
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [3, 1]})
        ax0, ax1 = axes
        w_finite = w[_np.isfinite(w)]
        vmax = float(_np.max(_np.abs(w_finite))) if w_finite.size else 1.0
        if not _np.isfinite(vmax) or vmax == 0.0:
            vmax = 1.0
        sc = ax0.scatter(pre, post, c=w, s=6, cmap="RdBu_r", vmin=-vmax, vmax=vmax, alpha=0.8, edgecolors="none")
        ax0.set_xlabel("Pre neuron")
        ax0.set_ylabel("Post neuron")
        ax0.set_title(f"Connectivity (edge-list) — {subtitle}", fontsize=10)
        fig.colorbar(sc, ax=ax0, label="Weight (proxy, native units)")
        ax0.grid(True, alpha=0.2)
        # weight histogram
        if w_finite.size:
            ax1.hist(w_finite, bins=40, color="steelblue", alpha=0.8, edgecolor="white")
        else:
            ax1.text(0.5, 0.5, "no finite weights", ha="center", va="center", transform=ax1.transAxes)
        ax1.set_title("Weight distribution", fontsize=10)
        ax1.set_xlabel("Weight")
        ax1.set_ylabel("Count")
        ax1.grid(True, alpha=0.2)
        # annotate tau/delay summaries from full arrays if present
        extra = []
        if tau is not None:
            try:
                tau_fin = tau[_np.isfinite(tau)]
                if tau_fin.size:
                    extra.append(f"tau_ms: mean={float(_np.mean(tau_fin)):.2f} [{float(_np.min(tau_fin)):.1f},{float(_np.max(tau_fin)):.1f}]")
            except Exception:
                pass
        if delay is not None:
            try:
                delay_fin = delay[_np.isfinite(delay)]
                if delay_fin.size:
                    extra.append(f"delay_steps: max={int(_np.max(delay_fin))}  nonzero={int(_np.count_nonzero(delay_fin))}")
            except Exception:
                pass
        if extra:
            ax1.text(0.5, -0.22, "\n".join(extra), transform=ax1.transAxes, ha="center", fontsize=8, color="dimgray")
        fig.tight_layout()
        return fig

    if W is not None:
        n = W.shape[0]
        if n > LARGE_N_CONNECTIVITY:
            # downsample matrix uniformly across [0, n-1] so tail neurons are retained
            idx = _np.linspace(0, n - 1, LARGE_N_CONNECTIVITY, dtype=int)
            W_disp = W[_np.ix_(idx, idx)]
            subtitle = f"dense heatmap — downsampled {W_disp.shape[0]}x{W_disp.shape[0]} of {n}x{n} (uniform)"
        else:
            W_disp = W
            subtitle = f"dense heatmap — {n}x{n}"
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [3, 1]})
        ax0, ax1 = axes
        w_finite = W_disp[_np.isfinite(W_disp)]
        vmax = float(_np.max(_np.abs(w_finite))) if w_finite.size else 1.0
        if not _np.isfinite(vmax) or vmax == 0.0:
            vmax = 1.0
        im = ax0.imshow(W_disp, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto", origin="upper")
        ax0.set_title(f"Connectivity — {subtitle}", fontsize=10)
        ax0.set_xlabel("Pre (sampled)" if n > LARGE_N_CONNECTIVITY else "Pre")
        ax0.set_ylabel("Post (sampled)" if n > LARGE_N_CONNECTIVITY else "Post")
        fig.colorbar(im, ax=ax0, label="Weight (proxy)")
        if w_finite.size:
            ax1.hist(w_finite, bins=40, color="steelblue", alpha=0.8, edgecolor="white")
        else:
            ax1.text(0.5, 0.5, "no finite weights", ha="center", va="center", transform=ax1.transAxes)
        ax1.set_title("Weight distribution", fontsize=10)
        ax1.set_xlabel("Weight")
        fig.tight_layout()
        return fig

    # fallback
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.text(0.5, 0.5, "No connectivity payload found\n(edge_list and emitter.W absent)", ha="center", va="center")
    ax.set_title("Connectivity — unavailable")
    return fig


def _panel_parameter_summary(model: Any, signals: Any, *, backend: str = "static") -> Any:
    # summary is intentionally identical across backends; text/table is a static concept;
    # for backend=plotly we return a Plotly Table figure.
    import numpy as _np

    rows = _neuron_rows(model, signals)
    edge = _edge_info(model)
    W = _dense_weight_matrix(model)
    time_ms = _get_time_ms(signals)
    meta_model = {}
    try:
        meta_model = getattr(model, "cfg", None).metadata if model is not None and hasattr(model, "cfg") else {}
        if meta_model is None:
            meta_model = {}
    except Exception:
        meta_model = {}
    try:
        static = getattr(model, "static", {}) or {}
    except Exception:
        static = {}

    # counts
    vm = _get_vm(signals)
    n_neurons = len(rows) if rows else (int(W.shape[0]) if W is not None else (int(vm.shape[1]) if vm is not None and vm.ndim > 1 else 0))
    n_steps = int(time_ms.shape[0]) if time_ms is not None else 0
    dt_ms = _infer_dt_ms(signals, time_ms, default=None)
    raw_contacts = static.get("n_contacts") if isinstance(static, dict) else None
    n_contacts = int(raw_contacts) if raw_contacts is not None else None
    n_edges = int(edge["n_edges"]) if edge is not None else (int(_np.count_nonzero(_np.isfinite(W) & (W != 0))) if W is not None else 0)

    weight_stats = None
    w_hist_source = _np.array([])
    if edge is not None and edge["weight"] is not None and edge["weight"].size:
        w_fin = edge["weight"][_np.isfinite(edge["weight"])]
        w_hist_source = w_fin
        if w_fin.size:
            weight_stats = {"mean": float(_np.mean(w_fin)), "std": float(_np.std(w_fin)), "min": float(_np.min(w_fin)), "max": float(_np.max(w_fin)), "source": "edge_list"}
    elif W is not None and W.size:
        w_fin = W[_np.isfinite(W)]
        w_hist_source = w_fin
        if w_fin.size:
            weight_stats = {"mean": float(_np.mean(w_fin)), "std": float(_np.std(w_fin)), "min": float(_np.min(w_fin)), "max": float(_np.max(w_fin)), "source": "dense W"}

    # delay / tau
    tau_summary = None
    delay_summary = None
    if edge is not None:
        if edge["tau_ms"] is not None and edge["tau_ms"].size:
            tau_fin = edge["tau_ms"][_np.isfinite(edge["tau_ms"])]
            if tau_fin.size:
                tau_summary = f"{float(_np.mean(tau_fin)):.2f} ms (range {float(_np.min(tau_fin)):.1f}..{float(_np.max(tau_fin)):.1f})"
        if edge["delay_steps"] is not None and edge["delay_steps"].size:
            delay_fin = edge["delay_steps"][_np.isfinite(edge["delay_steps"])]
            if delay_fin.size:
                delay_summary = f"max {int(_np.max(delay_fin))}, nonzero {int(_np.count_nonzero(delay_fin))}, mean {float(_np.mean(delay_fin)):.2f} steps"

    # cell-type / layer breakdown
    ct_counts: dict[str, int] = {}
    layer_counts: dict[str, int] = {}
    for r in rows:
        ct = str(r.get("cell_type", "unknown"))
        layer = str(r.get("layer", "unspecified"))
        ct_counts[ct] = ct_counts.get(ct, 0) + 1
        layer_counts[layer] = layer_counts.get(layer, 0) + 1

    # state ownership
    param_keys = []
    static_keys = []
    try:
        if model is not None and hasattr(model, "params") and isinstance(model.params, dict):
            param_keys = sorted(model.params.keys())
        if isinstance(static, dict):
            static_keys = sorted(static.keys())
    except Exception:
        pass

    # calibration / truth
    src_calib = None
    claim_level = None
    try:
        if isinstance(meta_model, dict):
            src_calib = meta_model.get("source_calibration_status")
            claim_level = meta_model.get("claim_level")
    except Exception:
        pass
    sig_meta = _get_metadata(signals)
    src_calib = sig_meta.get("source_calibration_status") or src_calib

    dt_str = f"{dt_ms} ms" if dt_ms is not None else "—"
    dur_str = f"{n_steps * dt_ms:.1f} ms" if dt_ms is not None else "—"
    contacts_str = str(n_contacts) if n_contacts is not None else "—"

    if backend == "plotly":
        try:
            import plotly.graph_objects as go

            header = ["Field", "Value"]
            cells_a: list[str] = []
            cells_b: list[str] = []
            def add(k: str, v: str) -> None:
                cells_a.append(k)
                cells_b.append(v)
            add("n_neurons", str(n_neurons))
            add("n_steps / dt_ms / duration", f"{n_steps} / {dt_str} / {dur_str}")
            add("n_contacts", contacts_str)
            add("n_edges", str(n_edges))
            add("weight", f"{weight_stats}" if weight_stats else "—")
            add("tau_ms", tau_summary or "—")
            add("delay_steps", delay_summary or "—")
            add("cell_types", ", ".join(f"{k}:{v}" for k, v in sorted(ct_counts.items())) or "—")
            add("layers", ", ".join(f"{k}:{v}" for k, v in sorted(layer_counts.items())) or "—")
            add("params keys", ", ".join(param_keys) or "—")
            add("static keys", ", ".join(static_keys) or "—")
            add("source_calibration", str(src_calib) if src_calib else "—")
            add("claim_level", str(claim_level) if claim_level else "—")
            add("field", "proxy_readout (uncalibrated)")
            fig = go.Figure(data=[go.Table(header=dict(values=header, fill_color="black", font=dict(color="white")), cells=dict(values=[cells_a, cells_b], fill_color="lavender"))])
            fig.update_layout(title="Parameter summary — state ownership & calibration (proxy, no physical claim)")
            return fig
        except Exception as exc:
            return _plotly_fallback_figure(
                "Parameter summary — fallback",
                f"Plotly parameter summary unavailable:\n{exc}",
                cause=exc,
            )

    # static matplotlib path
    from jaxfne.vis.core import require_matplotlib

    require_matplotlib()
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(10, 6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 0.9], hspace=0.35, wspace=0.25)
    ax_top = fig.add_subplot(gs[0, :])
    ax_top.axis("off")
    title = "Parameter summary — weights / delays / state ownership (proxy, no physical claim)"
    ax_top.set_title(title, fontsize=11, fontweight="bold", pad=12)
    # Build text block
    lines: list[str] = []
    lines.append(f"Network:  N={n_neurons}  |  edges={n_edges}  |  steps={n_steps}  dt={dt_str}  |  contacts={contacts_str}")
    if weight_stats:
        lines.append(f"Weights ({weight_stats['source']}):  mean {weight_stats['mean']:+.3f}  std {weight_stats['std']:.3f}  range [{weight_stats['min']:+.2f}, {weight_stats['max']:+.2f}]")
    else:
        lines.append("Weights: — (no payload)")
    if tau_summary:
        lines.append(f"Tau: {tau_summary}")
    if delay_summary:
        lines.append(f"Delays: {delay_summary}")
    else:
        lines.append("Delays: all zero / not declared")
    if ct_counts:
        lines.append("Cell types: " + ", ".join(f"{k}={v}" for k, v in sorted(ct_counts.items())))
    if layer_counts:
        lines.append("Layers: " + ", ".join(f"{k}={v}" for k, v in sorted(layer_counts.items())))
    lines.append(f"State ownership — params: {', '.join(param_keys) or '—'}")
    lines.append(f"State ownership — static: {', '.join(static_keys) or '—'}")
    calib_line = f"Calibration: source={src_calib or 'uncalibrated_izhikevich_native_current'}  claim_level={claim_level or 'computational_scaffold'}  field=proxy_readout"
    lines.append(calib_line)
    lines.append("Note: all values are relative proxy units; no physical-amplitude claim.")
    ax_top.text(0.02, 0.98, "\n".join(lines), ha="left", va="top", fontsize=9, family="monospace", transform=ax_top.transAxes)

    # Bottom panels: weight hist + layer/cell-type bar (if available)
    ax_bl = fig.add_subplot(gs[1, 0])
    ax_br = fig.add_subplot(gs[1, 1])
    if weight_stats is not None:
        if w_hist_source.size:
            ax_bl.hist(w_hist_source, bins=40, color="steelblue", alpha=0.8, edgecolor="white")
            ax_bl.set_title("Weight distribution", fontsize=10)
            ax_bl.set_xlabel("Weight (proxy)")
            ax_bl.grid(True, alpha=0.2)
        else:
            ax_bl.text(0.5, 0.5, "no finite weights", ha="center", va="center")
    else:
        ax_bl.text(0.5, 0.5, "no weight payload", ha="center", va="center")
        ax_bl.set_title("Weight distribution")
    if ct_counts:
        keys = sorted(ct_counts)
        vals = [ct_counts[k] for k in keys]
        ax_br.bar(keys, vals, color="darkorange", alpha=0.85)
        ax_br.set_title("Neurons per cell type", fontsize=10)
        ax_br.set_ylabel("Count")
        ax_br.tick_params(axis="x", rotation=15)
        for i, v in enumerate(vals):
            ax_br.text(i, v, str(v), ha="center", va="bottom", fontsize=8)
    elif layer_counts:
        keys = sorted(layer_counts)
        vals = [layer_counts[k] for k in keys]
        ax_br.bar(keys, vals, color="seagreen", alpha=0.85)
        ax_br.set_title("Neurons per layer", fontsize=10)
    else:
        ax_br.text(0.5, 0.5, "no layer/cell-type breakdown", ha="center", va="center")
        ax_br.set_title("Composition")
    fig.tight_layout()
    return fig


def _panel_raster(model: Any, signals: Any, *, backend: str = "static") -> Any:
    if backend == "plotly":
        try:
            from jaxfne.vis.canonical import plot_raster

            return plot_raster(signals, model, backend="plotly")
        except Exception as exc:
            return _plotly_fallback_figure(
                "Raster — fallback",
                f"Plotly raster unavailable:\n{exc}",
                cause=exc,
            )
    from jaxfne.vis.core import require_matplotlib

    require_matplotlib()
    import matplotlib.pyplot as plt
    import numpy as _np

    spikes = _get_spikes(signals)
    time_ms = _get_time_ms(signals)
    if spikes is None:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No spikes in signals", ha="center", va="center")
        ax.set_title("Raster — no data")
        return fig
    # Large handling: random cap on rendered points (spike dots), deterministic
    # Keep the underlying rate truth intact; only rendering is subsampled.
    if spikes.size > 0:
        spikes_arr = _np.asarray(spikes)
        n_neurons = spikes_arr.shape[1] if spikes_arr.ndim > 1 else 1
        spike_mask = _np.isfinite(spikes_arr) & (spikes_arr > 0)
        total_dots = int(_np.count_nonzero(spike_mask))
        if total_dots > MAX_RASTER_POINTS or n_neurons > LARGE_N_RASTER:
            if spikes_arr.ndim == 1:
                t_idx = _np.where(spike_mask)[0]
                n_idx = _np.zeros_like(t_idx)
            else:
                t_idx, n_idx = _np.where(spike_mask)
            if len(t_idx) > MAX_RASTER_POINTS:
                rng = _np.random.default_rng(DEFAULT_SAMPLE_SEED)
                sel = rng.choice(len(t_idx), size=MAX_RASTER_POINTS, replace=False)
                sel = _np.sort(sel)
                t_idx, n_idx = t_idx[sel], n_idx[sel]
                note = f"sampled {MAX_RASTER_POINTS}/{total_dots} spikes for display (N={n_neurons})"
            else:
                note = f"N={n_neurons} (large), all {total_dots} spikes shown" if total_dots else ""
            # synthesize a lightweight signals holder that raster() understands; reuse raw arrays
            # Build a minimal holder and call raster with subsampled spikes matrix reconstructed as
            # sparse scatter here rather than reconstructing dense matrix.
            fig, ax = plt.subplots(figsize=(10, 4))
            if time_ms is not None and _np.asarray(time_ms).ndim == 1 and len(time_ms) == spikes_arr.shape[0]:
                x = _np.asarray(time_ms)[t_idx]
                xlabel = "Time (ms)"
            else:
                x = t_idx
                xlabel = "Time step index"
            rows = _neuron_rows(model, signals)
            if len(rows) == n_neurons:
                order = _np.argsort([float(r.get("z", i)) for i, r in enumerate(rows)])
                rank = _np.empty_like(order)
                rank[order] = _np.arange(order.shape[0])
                y = rank[n_idx]
                ylabel = "Neuron rank (by z)"
            else:
                y = n_idx
                ylabel = "Neuron index"
            ax.scatter(x, y, s=2, marker="|", alpha=0.6)
            ax.set_title(f"Spike raster (proxy) — {note}" if note else "Spike raster (proxy)")
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.2)
            return fig
    # small: use existing vis
    try:
        from jaxfne.vis.rasters import raster

        return raster(signals)
    except Exception as exc:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, f"raster failed: {exc}", ha="center", va="center")
        return fig


def _panel_population_rates(model: Any, signals: Any, *, backend: str = "static") -> Any:
    if backend == "plotly":
        try:
            from jaxfne.vis.canonical import plot_population_rate

            return plot_population_rate(signals, model, backend="plotly")
        except Exception as exc:
            return _plotly_fallback_figure(
                "Population rates — fallback",
                f"Plotly population rates unavailable:\n{exc}",
                cause=exc,
            )
    from jaxfne.vis.core import require_matplotlib

    require_matplotlib()
    import matplotlib.pyplot as plt
    import numpy as _np

    spikes = _get_spikes(signals)
    time_ms = _get_time_ms(signals)
    if spikes is None or time_ms is None:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "spikes/time_ms not available", ha="center", va="center")
        ax.set_title("Population rates — no data")
        return fig
    spikes = _np.asarray(spikes)
    time_ms = _np.asarray(time_ms)
    if spikes.ndim != 2 or time_ms.ndim != 1 or len(time_ms) != spikes.shape[0]:
        fig, ax = plt.subplots()
        ax.text(
            0.5,
            0.5,
            f"Population rates — invalid shape: spikes must be 2D and match time_ms length "
            f"(got spikes={spikes.shape}, time_ms={time_ms.shape})",
            ha="center",
            va="center",
        )
        ax.set_title("Population rates — invalid input")
        return fig
    dt_ms = _infer_dt_ms(signals, time_ms, default=0.1)
    assert dt_ms is not None
    # Try per-cell-type rates if small and metadata present
    rows = _neuron_rows(model, signals)
    fig = None
    if rows and len(rows) == spikes.shape[1] and len(rows) <= LARGE_N_RASTER:
        # Use vis.traces.rate for the mean (handles binning), then overlay binned per-type rates
        try:
            from jaxfne.vis.core import binned_population_rate_hz
            from jaxfne.vis.traces import rate

            fig = rate(signals, dt_ms=dt_ms, bin_ms=10.0)
            ax = fig.axes[0] if fig.axes else None
            if ax is not None and len(rows) <= 800:
                t0 = float(time_ms[0]) if time_ms.size else 0.0
                ct_vals = [str(r.get("cell_type", "unknown")) for r in rows]
                uniq = sorted(set(ct_vals))
                for ct in uniq:
                    mask = _np.asarray([v == ct for v in ct_vals])
                    if not _np.any(mask):
                        continue
                    centers_ms, r_hz = binned_population_rate_hz(spikes[:, mask], dt_ms, bin_ms=10.0)
                    ax.plot(centers_ms + t0, r_hz, label=ct, alpha=0.7, linewidth=1.0)
                ax.legend(fontsize=8, title="Cell type")
                ax.set_title("Population rates — mean + per-type (proxy Hz)")
            return fig
        except Exception:
            if fig is not None:
                plt.close(fig)
    # fallback: mean rate only
    try:
        from jaxfne.vis.traces import rate

        return rate(signals, dt_ms=dt_ms, bin_ms=10.0)
    except Exception:
        fig, ax = plt.subplots()
        mean_rate = _np.mean(spikes, axis=1) * (1000.0 / dt_ms)
        ax.plot(time_ms, mean_rate, color="#c0392b")
        ax.set_title("Population mean rate (Hz, proxy)")
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("Hz")
        return fig


def _panel_state_traces(model: Any, signals: Any, *, backend: str = "static") -> Any:
    # State traces panel is static-first; plotly path builds traces explicitly.
    diag = _hdp_diagnostics(model, signals)
    has_H = any(diag.get(k) is not None for k in ("H_trace", "H", "H_final"))
    has_W = any(diag.get(k) is not None for k in ("w_trace", "G_trace", "w_final", "W"))
    Vm = _get_vm(signals)
    time_ms = _get_time_ms(signals)

    # Resolve H and W payloads identically across backends.
    h_key = next((k for k in ("H_trace", "H", "H_final") if diag.get(k) is not None), None)
    h_arr = _to_numpy(diag[h_key]) if h_key is not None else None
    h_is_hist = h_key == "H_final" and h_arr is not None

    w_key = next((k for k in ("w_trace", "G_trace", "w_final", "W") if diag.get(k) is not None), None)
    w_arr = _to_numpy(diag[w_key]) if w_key is not None else None
    w_is_trace = w_key in ("w_trace", "G_trace") and w_arr is not None and w_arr.ndim >= 1
    w_is_hist = has_W and not w_is_trace

    if backend == "plotly":
        try:
            import numpy as _np
            import plotly.graph_objects as go
            from plotly.subplots import make_subplots

            rows_plot = 1 + int(has_H) + int(has_W)
            titles = ["V_m (proxy mV)"]
            if has_H:
                titles.append("H — final distribution (proxy)" if h_is_hist else "H (control state, proxy)")
            if has_W:
                titles.append(f"{w_key} — mean evolution (proxy)" if w_is_trace else "W (edge weights, proxy)")
            any_hist = h_is_hist or w_is_hist
            fig = make_subplots(
                rows=rows_plot,
                cols=1,
                shared_xaxes=not any_hist,
                vertical_spacing=0.08,
                subplot_titles=tuple(titles),
            )
            v_xlabel = "Time (ms)" if time_ms is not None else "Time step index"
            if Vm is not None:
                Vm_arr = _np.asarray(Vm)
                t, v_xlabel = _trace_time_axis(time_ms, Vm_arr.shape[0])
                cols = min(MAX_TRACE_NEURONS, Vm_arr.shape[1] if Vm_arr.ndim > 1 else 1)
                idx = _np.linspace(0, Vm_arr.shape[1] - 1, cols, dtype=int) if Vm_arr.ndim > 1 else [0]
                for c in idx:
                    y = Vm_arr[:, c] if Vm_arr.ndim > 1 else Vm_arr
                    fig.add_trace(go.Scatter(x=t, y=y, mode="lines", name=f"V[{c}]"), row=1, col=1)
            fig.update_xaxes(title_text=v_xlabel, row=1, col=1)

            cur_row = 2
            if has_H:
                h_xlabel = "H final (proxy)" if h_is_hist else v_xlabel
                if h_arr is not None:
                    ha = _np.asarray(h_arr)
                    if h_is_hist:
                        hf = ha.ravel()
                        hf = hf[_np.isfinite(hf)]
                        if hf.size:
                            fig.add_trace(go.Histogram(x=hf, name="H final"), row=cur_row, col=1)
                    elif ha.ndim == 1:
                        th, h_xlabel = _trace_time_axis(time_ms, ha.shape[0])
                        fig.add_trace(go.Scatter(x=th, y=ha, mode="lines", name="H"), row=cur_row, col=1)
                    elif ha.ndim == 2:
                        th, h_xlabel = _trace_time_axis(time_ms, ha.shape[0])
                        fig.add_trace(go.Scatter(x=th, y=_np.mean(ha, axis=1), mode="lines", name="H mean"), row=cur_row, col=1)
                    elif ha.ndim == 3:
                        th, h_xlabel = _trace_time_axis(time_ms, ha.shape[0])
                        fig.add_trace(go.Scatter(x=th, y=_np.mean(ha, axis=(1, 2)), mode="lines", name="H mean"), row=cur_row, col=1)
                fig.update_xaxes(title_text=h_xlabel, row=cur_row, col=1)
                cur_row += 1

            if has_W:
                w_xlabel = "Weight (proxy)" if w_is_hist else v_xlabel
                if w_arr is not None:
                    wa = _np.asarray(w_arr)
                    if w_is_trace:
                        tw, w_xlabel = _trace_time_axis(time_ms, wa.shape[0])
                        wy = wa if wa.ndim == 1 else _np.mean(wa, axis=tuple(range(1, wa.ndim)))
                        fig.add_trace(go.Scatter(x=tw, y=wy, mode="lines", name=f"{w_key} mean"), row=cur_row, col=1)
                    else:
                        wf = wa.ravel()
                        wf = wf[_np.isfinite(wf)]
                        if wf.size:
                            fig.add_trace(go.Histogram(x=wf, name="W final"), row=cur_row, col=1)
                fig.update_xaxes(title_text=w_xlabel, row=cur_row, col=1)

            fig.update_layout(title="State traces — V, H, W (proxy, uncalibrated)", height=260 * rows_plot)
            return fig
        except Exception as exc:
            return _plotly_fallback_figure(
                "State traces — fallback",
                f"Plotly state traces unavailable:\n{exc}",
                cause=exc,
            )

    # static matplotlib
    from jaxfne.vis.core import require_matplotlib

    require_matplotlib()
    import matplotlib.pyplot as plt
    import numpy as _np

    # Decide grid (do not share x-axis when any subplot is a histogram)
    show_H = has_H
    show_W = has_W
    n_rows = 1 + int(show_H) + int(show_W)
    any_hist = h_is_hist or w_is_hist
    fig, axes = plt.subplots(n_rows, 1, figsize=(10, 3.0 * n_rows), sharex=not any_hist, squeeze=False)
    axes = axes[:, 0].tolist()

    # Row 0: V traces
    ax = axes[0]
    v_xlabel = "Time (ms)" if time_ms is not None else "Time step index"
    if Vm is not None:
        Vm_arr = _np.asarray(Vm)
        t_v, v_xlabel = _trace_time_axis(time_ms, Vm_arr.shape[0])
        if Vm_arr.ndim == 1:
            ax.plot(t_v, Vm_arr, linewidth=0.8)
        else:
            cols = min(MAX_TRACE_NEURONS, Vm_arr.shape[1])
            idx = _np.linspace(0, Vm_arr.shape[1] - 1, cols, dtype=int)
            for c in idx:
                ax.plot(t_v, Vm_arr[:, c], label=f"n{c}", alpha=0.85, linewidth=0.8)
            if cols <= 8:
                ax.legend(fontsize=7, ncol=4)
            else:
                ax.text(0.02, 0.95, f"showing {cols}/{Vm_arr.shape[1]} neurons (sampled)", transform=ax.transAxes, fontsize=8, va="top", color="dimgray")
        ax.set_ylabel("V_m (proxy mV)")
        ax.grid(True, alpha=0.2)
        ax.set_title("State traces — V / H / W (proxy, uncalibrated)", fontsize=11)
    else:
        ax.text(0.5, 0.5, "V_m not available", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("State traces — V / H / W (proxy)")
    ax.set_xlabel(v_xlabel)

    # Row 1: H
    if show_H:
        ax_h = axes[1]
        if h_arr is not None:
            ha = _np.asarray(h_arr)
            try:
                if h_is_hist:
                    hf = ha.ravel()
                    hf = hf[_np.isfinite(hf)]
                    if hf.size:
                        ax_h.hist(hf, bins=min(40, max(5, hf.size)), color="teal", alpha=0.8, edgecolor="white")
                    else:
                        ax_h.text(0.5, 0.5, "no finite H values", ha="center", va="center", transform=ax_h.transAxes)
                    ax_h.set_title("H — final distribution", fontsize=9)
                    ax_h.set_xlabel("H final (proxy)")
                    ax_h.set_ylabel("Count")
                    ax_h.grid(True, alpha=0.2)
                else:
                    t_h, h_xlabel = _trace_time_axis(time_ms, ha.shape[0] if ha.ndim >= 1 else 0)
                    if ha.ndim == 1:
                        ax_h.plot(t_h, ha, color="teal")
                    elif ha.ndim == 2:
                        # (steps, neurons) -> mean + std band
                        mean = _np.mean(ha, axis=1)
                        std = _np.std(ha, axis=1)
                        ax_h.plot(t_h, mean, color="teal", label="H mean")
                        ax_h.fill_between(t_h, mean - std, mean + std, color="teal", alpha=0.18)
                        ax_h.legend(fontsize=8)
                    elif ha.ndim == 3:
                        mean = _np.mean(ha, axis=(1, 2))
                        ax_h.plot(t_h, mean, color="teal", label="H mean (pop)")
                        ax_h.legend(fontsize=8)
                    ax_h.set_ylabel("H (proxy)")
                    ax_h.set_xlabel(h_xlabel)
                    ax_h.grid(True, alpha=0.2)
            except Exception as exc:
                ax_h.text(0.5, 0.5, f"H plot failed: {exc}", ha="center", va="center", transform=ax_h.transAxes)
        else:
            ax_h.text(0.5, 0.5, "H_trace not available (enable_hdp=True to record)", ha="center", va="center", transform=ax_h.transAxes)
            ax_h.set_ylabel("H (proxy)")

    # Row 2: W
    if show_W:
        ax_w = axes[-1]
        if w_arr is not None:
            wa = _np.asarray(w_arr)
            try:
                if w_is_trace:
                    t_w, w_xlabel = _trace_time_axis(time_ms, wa.shape[0])
                    wy = wa if wa.ndim == 1 else _np.mean(wa, axis=tuple(range(1, wa.ndim)))
                    ax_w.plot(t_w, wy, color="purple")
                    ax_w.set_ylabel("W mean (proxy)")
                    ax_w.set_xlabel(w_xlabel)
                    ax_w.grid(True, alpha=0.2)
                    ax_w.set_title(f"{w_key} — mean evolution", fontsize=9)
                else:
                    wf = wa.ravel()
                    wf = wf[_np.isfinite(wf)]
                    if wf.size:
                        ax_w.hist(wf, bins=40, color="purple", alpha=0.8, edgecolor="white")
                    else:
                        ax_w.text(0.5, 0.5, "no finite weights", ha="center", va="center", transform=ax_w.transAxes)
                    ax_w.set_title("W — final weight distribution", fontsize=9)
                    ax_w.set_xlabel("Weight (proxy)")
                    ax_w.set_ylabel("Count")
                    ax_w.grid(True, alpha=0.2)
            except Exception as exc:
                ax_w.text(0.5, 0.5, f"W trace plot failed: {exc}", ha="center", va="center", transform=ax_w.transAxes)
        else:
            ax_w.text(0.5, 0.5, "W trace/final not available (enable_hdp/record_weight_trace)", ha="center", va="center", transform=ax_w.transAxes)
            ax_w.set_ylabel("W (proxy)")
    fig.tight_layout()
    return fig


def _panel_source(model: Any, signals: Any, *, backend: str = "static") -> Any:
    if backend == "plotly":
        try:
            # Plotly path: build time series traces explicitly
            import plotly.graph_objects as go
            import numpy as _np

            src = _get_sources(signals)
            t = _to_numpy(_get_time_ms(signals))
            if src is None or t is None:
                fig = go.Figure()
                fig.add_annotation(text="sources not recorded (record_sources=True)", showarrow=False)
                return fig
            # large-N: plot mean +/- std rather than per-neuron spaghetti
            if src.ndim > 1 and src.shape[1] > MAX_TRACE_NEURONS:
                mean = _np.mean(src, axis=1)
                std = _np.std(src, axis=1)
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=t, y=mean, mode="lines", name="mean source"))
                fig.add_trace(go.Scatter(x=t, y=mean + std, mode="lines", line=dict(width=0), showlegend=False))
                fig.add_trace(go.Scatter(x=t, y=mean - std, mode="lines", fill="tonexty", line=dict(width=0), name="±1 std"))
                fig.update_layout(title=f"Source proxy — mean ± std (N={src.shape[1]})", xaxis_title="Time (ms)", yaxis_title="Source (proxy)")
                return fig
            # small: per-neuron
            fig = go.Figure()
            cols = min(src.shape[1] if src.ndim > 1 else 1, MAX_TRACE_NEURONS)
            for i in range(cols):
                y = src[:, i] if src.ndim > 1 else src
                fig.add_trace(go.Scatter(x=t, y=y, mode="lines", name=f"src[{i}]"))
            fig.update_layout(title="Source proxy Q(t) — per-neuron (proxy, uncalibrated)", xaxis_title="Time (ms)", yaxis_title="Source (proxy)")
            return fig
        except Exception as exc:
            return _plotly_fallback_figure(
                "Source proxy — fallback",
                f"Plotly source unavailable:\n{exc}",
                cause=exc,
            )
    # static
    from jaxfne.vis.core import require_matplotlib

    require_matplotlib()
    import matplotlib.pyplot as plt
    import numpy as _np

    src = _get_sources(signals)
    t = _to_numpy(_get_time_ms(signals))
    if src is None:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.text(0.5, 0.5, "sources not recorded\n(run with record_sources=True)", ha="center", va="center")
        ax.set_title("Source Q — unavailable")
        return fig
    t, xlabel = _trace_time_axis(t, src.shape[0])
    fig, axes = plt.subplots(2, 1, figsize=(10, 5), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
    ax_top, ax_bot = axes
    # Top: traces (mean +/- std for large, sampled for small large)
    if src.ndim > 1 and src.shape[1] > MAX_TRACE_NEURONS:
        if src.shape[1] > 64:
            mean = _np.mean(src, axis=1)
            std = _np.std(src, axis=1)
            ax_top.plot(t, mean, color="darkgreen", linewidth=1.0, label="mean")
            ax_top.fill_between(t, mean - std, mean + std, color="darkgreen", alpha=0.18, label="±1 std")
            ax_top.legend(fontsize=8)
            ax_top.set_title(f"Source Q(t) — mean ± std (N={src.shape[1]}, proxy, uncalibrated)", fontsize=11)
        else:
            cols = min(src.shape[1], MAX_TRACE_NEURONS)
            idx = _np.linspace(0, src.shape[1] - 1, cols, dtype=int)
            for c in idx:
                ax_top.plot(t, src[:, c], alpha=0.75, linewidth=0.8, label=f"n{c}")
            ax_top.legend(fontsize=7, ncol=4)
            ax_top.set_title(f"Source Q(t) — {cols}/{src.shape[1]} neurons sampled (proxy)", fontsize=11)
    else:
        if src.ndim == 1:
            ax_top.plot(t, src, color="darkgreen", linewidth=1.0)
        else:
            cols = min(src.shape[1], MAX_TRACE_NEURONS)
            idx = _np.linspace(0, src.shape[1] - 1, cols, dtype=int)
            for c in idx:
                ax_top.plot(t, src[:, c], alpha=0.8, linewidth=0.8, label=f"n{c}")
            if cols > 1:
                ax_top.legend(fontsize=7, ncol=4)
        ax_top.set_title("Source Q(t) — per-neuron traces (proxy, uncalibrated)", fontsize=11)
    ax_top.set_ylabel("Source (proxy)")
    ax_top.grid(True, alpha=0.2)
    # Bottom: absolute-mean evolution as Q summary (same semantics as _compute_all_metrics)
    try:
        q_abs_mean = _np.mean(_np.abs(src), axis=1) if src.ndim > 1 else _np.abs(src)
        ax_bot.plot(t, q_abs_mean, color="teal", linewidth=1.0)
        ax_bot.set_title("Source |Q| — absolute-mean (proxy)", fontsize=9)
        ax_bot.set_ylabel("|Q|")
        ax_bot.grid(True, alpha=0.2)
    except Exception:
        pass
    ax_bot.set_xlabel(xlabel)
    fig.tight_layout()
    return fig


def _panel_field_probe(model: Any, signals: Any, *, backend: str = "static") -> Any:
    field = _get_field(signals)
    t = _to_numpy(_get_time_ms(signals))
    if field is None:
        # Try to provide a helpful static placeholder
        if backend == "plotly":
            return _plotly_fallback_figure(
                "Field / probe (LFP-like) — unavailable",
                "field not recorded (record_fields=True) — no LFP/CSD proxy available\nProbe readout requires a laminar source projection",
            )
        from jaxfne.vis.core import require_matplotlib

        require_matplotlib()
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.text(0.5, 0.5, "field not recorded (record_fields=True)\nNo LFP/CSD proxy available.\nProbe readout requires laminar source projection.", ha="center", va="center", fontsize=11)
        ax.set_title("Field / probe (LFP-like) — unavailable (proxy)")
        return fig
    if backend == "plotly":
        try:
            from jaxfne.vis.canonical import plot_lfp

            return plot_lfp(signals, backend="plotly")
        except Exception as exc:
            return _plotly_fallback_figure(
                "Field / probe (LFP-like) — fallback",
                f"Plotly field probe unavailable:\n{exc}",
                cause=exc,
            )
    # static: delegate to existing vis, but also handle stacking for readability
    try:
        from jaxfne.vis.traces import lfp as _lfp_static

        fig = _lfp_static(signals)
        # Upgrade title to make proxy claim explicit if not already
        try:
            ax = fig.axes[0] if fig.axes else None
            if ax is not None and "proxy" not in ax.get_title().lower():
                ax.set_title(ax.get_title() + " (proxy)")
        except Exception:
            pass
        return fig
    except Exception:
        from jaxfne.vis.core import require_matplotlib

        require_matplotlib()
        import matplotlib.pyplot as plt

        # manual fallback: heatmap of lfp_proxy
        try:
            lfp_arr = _to_numpy(field.lfp_proxy) if hasattr(field, "lfp_proxy") else _to_numpy(field.get("lfp_proxy") if isinstance(field, dict) else None)
            if lfp_arr is None:
                raise ValueError("no lfp_proxy")
            fig, ax = plt.subplots(figsize=(10, 4))
            t, xlabel = _trace_time_axis(t, lfp_arr.shape[0])
            im = ax.imshow(lfp_arr.T, cmap="viridis", aspect="auto", origin="upper", extent=[float(t[0]), float(t[-1]), lfp_arr.shape[1], 0])
            ax.set_title("Field / probe — LFP proxy heatmap (proxy, uncalibrated)", fontsize=11)
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Contact (depth)")
            fig.colorbar(im, ax=ax, label="LFP proxy")
            return fig
        except Exception as exc:
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots()
            ax.text(0.5, 0.5, f"field panel failed: {exc}", ha="center", va="center")
            return fig


# ── public bundle ──────────────────────────────────────────────────────────

def visualize(
    model: Any,
    signals: Any,
    *,
    backend: str = "static",
    save_dir: Optional[str] = None,
    formats: Sequence[str] = ("png",),
    dpi: int = 150,
    show: bool = False,
) -> Any:
    """Build the standard 8-panel post-hoc visualization bundle.

    Parameters
    ----------
    model : Model | None
        The :class:`jaxfne.Model` used to produce ``signals``. May be
        ``None`` when only ``signals``-only panels (raster/rates/…) are
        desired; panels 1–3 will render as "unavailable" placeholders.
    signals : Signals
        The :class:`jaxfne.Signals` returned by :func:`jaxfne.simulate`
        (or ``model.simulate``). Must carry ``time_ms`` and ``spikes`` at
        minimum; ``sources`` and ``field`` are optional (their panels fall
        back to placeholders).
    backend : {"static","plotly","both"}
        Rendering backend. ``static`` (default) returns matplotlib
        ``Figure`` objects (``Agg``-safe). ``plotly`` returns
        ``plotly.graph_objects.Figure``. ``both`` returns a dict with both
        variants keyed ``"<panel>_static"`` / ``"<panel>_plotly"``.
    save_dir : str | None
        If provided, figures are written to this directory (and the manifest
        is returned alongside). ``formats`` controls file extensions.
    formats : Sequence[str]
        Export formats for ``save_dir`` (e.g. ``("png","pdf","html")``;
        ``html`` is only written for plotly figures).
    dpi : int
        Matplotlib export DPI.
    show : bool
        If ``True``, call ``plt.show()`` / ``fig.show()`` for interactive
        use. Default ``False`` (headless-safe).

    Returns
    -------
    FigureBundle | dict
        When ``save_dir`` is ``None``, a :class:`jaxfne.vis.exporters.FigureBundle`
        whose keys are the 8 panel names (or 16 keys when ``backend="both"``).
        When ``save_dir`` is set, the bundle is still returned and files are
        written as a side-effect; an additional ``.manifest`` attribute
        (or second return element) is not needed; inspect ``bundle.figures``.

    Notes
    -----
    * This function adds *no* simulation numerics. It is safe to call many
      times on the same ``(model, signals)`` without re-running the kernel.
    * Large networks are handled by deterministic downsampling (seed 0);
      panels never allocate ``N×N`` dense matrices for ``N > 600``.
    * All panels that show physical-like axes are explicitly labelled
      "proxy" / "uncalibrated"; no physical-amplitude claim.

    Examples
    --------
    >>> import jaxfne as jtfne
    >>> model = jtfne.construct(jtfne.configuration(n_neurons=80))
    >>> signals = jtfne.simulate(model, jtfne.simulation(duration_ms=200, dt_ms=0.5))
    >>> bundle = jtfne.visualize(model, signals)            # 8 static figs
    >>> bundle.export("artifacts/viz_run0")                 # write pngs
    >>> bundle_plotly = jtfne.visualize(model, signals, backend="plotly")
    >>> bundle_both = jtfne.visualize(model, signals, backend="both")
    """
    if backend not in ("static", "plotly", "both"):
        raise ValueError(f"backend must be 'static', 'plotly', or 'both', got {backend!r}")
    if isinstance(dpi, bool) or not isinstance(dpi, int) or dpi <= 0:
        raise ValueError(f"dpi must be a positive integer, got {dpi!r}")

    # Build dispatch
    figures: Dict[str, Any] = {}
    try:
        if backend == "both":
            static_figs = _visualize_static(model, signals)
            figures.update({f"{k}_static": v for k, v in static_figs.items()})
            plotly_figs = _visualize_plotly(model, signals)
            figures.update({f"{k}_plotly": v for k, v in plotly_figs.items()})
            figures = {
                key: figures[key]
                for k in PANEL_KEYS
                for key in (f"{k}_static", f"{k}_plotly")
            }
        elif backend == "plotly":
            figures = _visualize_plotly(model, signals)
        else:
            figures = _visualize_static(model, signals)

        from jaxfne.vis.exporters import FigureBundle

        bundle = FigureBundle(figures)

        if save_dir is not None:
            # Export may raise if formats include "html" for static figs; export_figures
            # already skips html for matplotlib figures, so this is safe.
            bundle.export(save_dir, formats=tuple(formats), dpi=dpi)
    except BaseException:
        _close_mpl_figures(figures)
        raise

    if show:
        if backend in ("static", "both"):
            try:
                import matplotlib.pyplot as plt

                plt.show()
            except Exception:
                pass
        if backend in ("plotly", "both"):
            for fig in figures.values():
                try:
                    fig.show()
                except Exception:
                    pass

    return bundle


def _visualize_static(model: Any, signals: Any) -> Dict[str, Any]:
    builders = (
        ("01_network_structure", _panel_network_structure),
        ("02_connectivity", _panel_connectivity),
        ("03_parameter_summary", _panel_parameter_summary),
        ("04_raster", _panel_raster),
        ("05_population_rates", _panel_population_rates),
        ("06_state_traces", _panel_state_traces),
        ("07_source", _panel_source),
        ("08_field_probe", _panel_field_probe),
    )
    built: Dict[str, Any] = {}
    try:
        for key, builder in builders:
            built[key] = builder(model, signals, backend="static")
    except BaseException:
        _close_mpl_figures(built)
        raise
    return built


def _visualize_plotly(model: Any, signals: Any) -> Dict[str, Any]:
    return {
        "01_network_structure": _panel_network_structure(model, signals, backend="plotly"),
        "02_connectivity": _panel_connectivity(model, signals, backend="plotly"),
        "03_parameter_summary": _panel_parameter_summary(model, signals, backend="plotly"),
        "04_raster": _panel_raster(model, signals, backend="plotly"),
        "05_population_rates": _panel_population_rates(model, signals, backend="plotly"),
        "06_state_traces": _panel_state_traces(model, signals, backend="plotly"),
        "07_source": _panel_source(model, signals, backend="plotly"),
        "08_field_probe": _panel_field_probe(model, signals, backend="plotly"),
    }


# Backwards-tick alias: some notebooks used `visualise` spelling historically.
# Not advertised, but do not break search-and-replace across siloed copies.
visualise = visualize

__all__ = ["visualize", "visualise", "PANEL_KEYS", "LARGE_N_RASTER", "LARGE_N_CONNECTIVITY", "LARGE_N_GEOMETRY", "MAX_RASTER_POINTS", "MAX_CONNECTIVITY_EDGES"]
