"""Focused guard tests for ``jaxfne.vis.visualize``.

Covers binning/dt consistency, state-trace axes and keys, finite filtering,
large-N downsampling, Plotly fallback semantics, honest axis labels,
metadata lookup, and bundle validation/cleanup.
"""

from __future__ import annotations

import builtins
import importlib
import types

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

vis_mod = importlib.import_module("jaxfne.vis.visualize")


def _close_new_figs(before: set[int]) -> None:
    for num in set(plt.get_fignums()) - before:
        plt.close(num)


def _dummy_edge_model(pre, post, weight, tau_ms=None, delay_steps=None, static=None):
    edge = types.SimpleNamespace(
        pre=np.asarray(pre, dtype=int),
        post=np.asarray(post, dtype=int),
        weight=np.asarray(weight, dtype=float),
        weight_storage="per_edge",
        tau_storage="per_edge",
        delay_storage="per_edge",
        uniform_delay_steps=None,
        n_edges=len(pre),
    )
    if tau_ms is not None:
        edge.tau_ms = np.asarray(tau_ms, dtype=float)
    if delay_steps is not None:
        edge.delay_steps = np.asarray(delay_steps, dtype=int)
    return types.SimpleNamespace(params={"edge_list": edge}, static=static or {})


def _dummy_dense_model(W, static=None):
    emitter = types.SimpleNamespace(W=np.asarray(W, dtype=float))
    return types.SimpleNamespace(params={"emitter": emitter}, static=static or {})


# ── H5: _panel_population_rates ─────────────────────────────────────────────


def test_population_rates_bins_per_type_and_matches_dt_from_time_ms():
    before = set(plt.get_fignums())
    dt_ms = 0.5
    n_steps = 40  # 20 ms -> 2 bins of 10 ms
    time_ms = np.arange(n_steps, dtype=float) * dt_ms
    spikes = np.zeros((n_steps, 2), dtype=float)
    spikes[0, 0] = 1.0  # E spike in bin 0
    spikes[20, 1] = 1.0  # I spike in bin 1
    signals = types.SimpleNamespace(
        time_ms=time_ms,
        spikes=spikes,
        metadata={
            "neuron_metadata": [
                {"cell_type": "E"},
                {"cell_type": "I"},
            ]
        },
    )
    try:
        fig = vis_mod._panel_population_rates(None, signals, backend="static")
        ax = fig.axes[0]
        assert len(ax.lines) == 3  # mean + E + I
        mean_x = np.asarray(ax.lines[0].get_xdata(), dtype=float)
        mean_y = np.asarray(ax.lines[0].get_ydata(), dtype=float)
        per_type_x = [np.asarray(line.get_xdata(), dtype=float) for line in ax.lines[1:]]
        per_type_y = [np.asarray(line.get_ydata(), dtype=float) for line in ax.lines[1:]]
        for x in per_type_x:
            assert len(x) == len(mean_x)
            np.testing.assert_allclose(x, mean_x)
        # Average of equal-sized E and I populations must match population mean.
        np.testing.assert_allclose(0.5 * (per_type_y[0] + per_type_y[1]), mean_y)
    finally:
        _close_new_figs(before)


def test_population_rates_rejects_1d_and_mismatched_spikes():
    before = set(plt.get_fignums())
    sig_1d = types.SimpleNamespace(
        time_ms=np.arange(10, dtype=float),
        spikes=np.zeros(10, dtype=float),
        metadata={"dt_ms": 1.0},
    )
    sig_mismatch = types.SimpleNamespace(
        time_ms=np.arange(10, dtype=float),
        spikes=np.zeros((12, 2), dtype=float),
        metadata={"dt_ms": 1.0},
    )
    try:
        fig1 = vis_mod._panel_population_rates(None, sig_1d, backend="static")
        fig2 = vis_mod._panel_population_rates(None, sig_mismatch, backend="static")
        txt1 = " ".join(t.get_text() for ax in fig1.axes for t in ax.texts)
        txt2 = " ".join(t.get_text() for ax in fig2.axes for t in ax.texts)
        assert "2D" in txt1 or "shape" in txt1.lower() or "invalid" in txt1.lower()
        assert "match" in txt2.lower() or "mismatch" in txt2.lower() or "length" in txt2.lower()
    finally:
        _close_new_figs(before)


def test_population_rates_closes_fig_on_overlay_exception(monkeypatch):
    import jaxfne.vis.core as vis_core
    import jaxfne.vis.traces as vis_traces

    before = set(plt.get_fignums())
    created: list[plt.Figure] = []
    closed: list[object] = []
    real_close = plt.close

    def _spy_close(fig=None):
        closed.append(fig)
        return real_close(fig)

    def _fake_rate(signals, **kwargs):
        f, _ = plt.subplots()
        created.append(f)
        return f

    def _boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(plt, "close", _spy_close)
    monkeypatch.setattr(vis_traces, "rate", _fake_rate)
    monkeypatch.setattr(vis_core, "binned_population_rate_hz", _boom)

    signals = types.SimpleNamespace(
        time_ms=np.arange(20, dtype=float) * 0.5,
        spikes=np.zeros((20, 2), dtype=float),
        metadata={"dt_ms": 0.5, "neuron_metadata": [{"cell_type": "E"}, {"cell_type": "I"}]},
    )
    try:
        fig = vis_mod._panel_population_rates(None, signals, backend="static")
        assert len(created) == 2, "expected initial figure then fallback figure"
        assert created[0] in closed, "first figure was not closed after overlay error"
        assert fig is created[1]
    finally:
        monkeypatch.setattr(plt, "close", real_close)
        _close_new_figs(before)


# ── H6 & H7: _panel_state_traces ────────────────────────────────────────────


def test_state_traces_histogram_does_not_share_x_or_overwrite_xlabel():
    before = set(plt.get_fignums())
    time_ms = np.linspace(0.0, 100.0, 50)
    signals = {
        "time_ms": time_ms,
        "V_m": np.zeros((50, 2)),
        "metadata": {"hdp": {"w_final": np.array([0.1, 0.2, 0.3, np.nan])}},
    }
    try:
        fig = vis_mod._panel_state_traces(None, signals, backend="static")
        assert len(fig.axes) == 2
        ax_v, ax_w = fig.axes
        assert ax_w not in ax_v.get_shared_x_axes().get_siblings(ax_v)
        assert ax_w.get_xlabel() == "Weight (proxy)"
        assert ax_v.get_xlabel() == "Time (ms)"
    finally:
        _close_new_figs(before)


def test_state_traces_time_none_uses_step_index_and_renders_vm():
    before = set(plt.get_fignums())
    signals = {
        "V_m": np.linspace(-70.0, -50.0, 30)[:, None],
        "metadata": {"hdp": {"H_trace": np.ones((15, 2))}},
    }
    try:
        fig = vis_mod._panel_state_traces(None, signals, backend="static")
        ax_v, ax_h = fig.axes
        assert len(ax_v.lines) == 1
        assert ax_v.get_xlabel() == "Time step index" or ax_h.get_xlabel() == "Time step index"
        assert len(ax_h.lines) == 1
        np.testing.assert_allclose(ax_h.lines[0].get_xdata(), np.arange(15))
    finally:
        _close_new_figs(before)


def test_state_traces_harmonizes_keys_and_resamples_mismatched_time():
    before = set(plt.get_fignums())
    time_ms = np.linspace(0.0, 100.0, 50)
    # 1D H_final -> histogram; G_trace -> line trace resampled across [0, 100]
    signals_h = {
        "time_ms": time_ms,
        "V_m": np.zeros((50, 2)),
        "metadata": {"hdp": {"H_final": np.array([1.0, 2.0, 3.0, 4.0])}},
    }
    signals_g = {
        "time_ms": time_ms,
        "V_m": np.zeros((50, 2)),
        "metadata": {"hdp": {"G_trace": np.linspace(0.0, 1.0, 20)}},
    }
    signals_w = {
        "time_ms": time_ms,
        "V_m": np.zeros((50, 2)),
        "metadata": {"hdp": {"W": np.array([[0.1, 0.2], [0.3, 0.4]])}},
    }
    try:
        fig_h = vis_mod._panel_state_traces(None, signals_h, backend="static")
        assert len(fig_h.axes) == 2
        assert len(fig_h.axes[1].patches) > 0, "1D H_final should render as histogram"
        assert len(fig_h.axes[1].lines) == 0

        fig_g = vis_mod._panel_state_traces(None, signals_g, backend="static")
        assert len(fig_g.axes) == 2
        assert len(fig_g.axes[1].lines) == 1, "G_trace should render as line trace, not histogram"
        gx = np.asarray(fig_g.axes[1].lines[0].get_xdata(), dtype=float)
        assert gx.shape == (20,)
        assert gx[0] == pytest.approx(0.0)
        assert gx[-1] == pytest.approx(100.0)

        fig_w = vis_mod._panel_state_traces(None, signals_w, backend="static")
        assert len(fig_w.axes) == 2
        assert len(fig_w.axes[1].patches) > 0, "W key must be recognized by static backend"
    finally:
        _close_new_figs(before)


def test_state_traces_plotly_row_count_and_g_trace():
    pytest.importorskip("plotly")
    time_ms = np.linspace(0.0, 100.0, 50)
    signals = {
        "time_ms": time_ms,
        "V_m": np.zeros((50, 2)),
        "metadata": {"hdp": {"G_trace": np.linspace(0.0, 1.0, 20)}},
    }
    fig = vis_mod._panel_state_traces(None, signals, backend="plotly")
    # Only V and W are present -> 2 rows, not 3.
    assert fig.layout.yaxis2.domain is not None
    assert not hasattr(fig.layout, "yaxis3") or fig.layout.yaxis3.domain is None
    w_traces = [tr for tr in fig.data if tr.yaxis == "y2"]
    assert len(w_traces) == 1
    assert w_traces[0].type == "scatter"
    assert float(w_traces[0].x[-1]) == pytest.approx(100.0)


# ── H8 & M17: _panel_connectivity ───────────────────────────────────────────


def test_connectivity_all_nan_dense_and_sparse_do_not_crash():
    before = set(plt.get_fignums())
    try:
        m_dense = _dummy_dense_model(np.full((4, 4), np.nan))
        fig_d = vis_mod._panel_connectivity(m_dense, None, backend="static")
        clim_d = fig_d.axes[0].images[0].get_clim()
        assert clim_d == (-1.0, 1.0)

        m_sparse = _dummy_edge_model([0, 1], [1, 0], [np.nan, np.inf])
        fig_s = vis_mod._panel_connectivity(m_sparse, None, backend="static")
        clim_s = fig_s.axes[0].collections[0].get_clim()
        assert clim_s == (-1.0, 1.0)
    finally:
        _close_new_figs(before)


def test_connectivity_dense_linspace_includes_tail_neurons():
    before = set(plt.get_fignums())
    n = 800  # inside [601, 1199] where old stride=1 dropped 600..799
    W = np.zeros((n, n), dtype=float)
    W[-1, -1] = 7.0
    model = _dummy_dense_model(W)
    try:
        fig = vis_mod._panel_connectivity(model, None, backend="static")
        arr = np.asarray(fig.axes[0].images[0].get_array())
        assert arr.shape == (vis_mod.LARGE_N_CONNECTIVITY, vis_mod.LARGE_N_CONNECTIVITY)
        assert float(arr[-1, -1]) == pytest.approx(7.0)
    finally:
        _close_new_figs(before)


def test_connectivity_tau_delay_summary_uses_full_arrays(monkeypatch):
    before = set(plt.get_fignums())
    monkeypatch.setattr(vis_mod, "MAX_CONNECTIVITY_EDGES", 4)
    n_edges = 20
    tau = np.ones(n_edges, dtype=float)
    tau[-1] = 99.0
    delay = np.zeros(n_edges, dtype=int)
    delay[-1] = 42
    model = _dummy_edge_model(
        pre=np.arange(n_edges) % 5,
        post=(np.arange(n_edges) + 1) % 5,
        weight=np.ones(n_edges),
        tau_ms=tau,
        delay_steps=delay,
    )
    try:
        fig = vis_mod._panel_connectivity(model, None, backend="static")
        note = " ".join(t.get_text() for t in fig.axes[1].texts)
        assert "99.0" in note
        assert "max=42" in note
    finally:
        _close_new_figs(before)


# ── M16: backend="plotly" fallback contract ─────────────────────────────────


def test_plotly_fallback_returns_plotly_figure_when_available(monkeypatch):
    go = pytest.importorskip("plotly.graph_objects")
    import jaxfne.vis.canonical as vis_canonical

    def _boom(*args, **kwargs):
        raise RuntimeError("forced failure")

    monkeypatch.setattr(vis_canonical, "plot_connectivity", _boom)
    monkeypatch.setattr(vis_canonical, "plot_raster", _boom)
    monkeypatch.setattr(vis_canonical, "plot_population_rate", _boom)
    monkeypatch.setattr(vis_canonical, "plot_lfp", _boom)

    signals = {"metadata": {}, "field": types.SimpleNamespace(lfp_proxy=np.zeros((5, 2)))}
    for fn in (
        vis_mod._panel_connectivity,
        vis_mod._panel_raster,
        vis_mod._panel_population_rates,
        vis_mod._panel_field_probe,
    ):
        fig = fn(None, signals, backend="plotly")
        assert isinstance(fig, go.Figure), f"{fn.__name__} returned {type(fig)} instead of go.Figure"


def test_plotly_fallback_raises_when_plotly_absent(monkeypatch):
    real_import = builtins.__import__

    def _no_plotly(name, *args, **kwargs):
        if name == "plotly" or name.startswith("plotly."):
            raise ImportError("plotly disabled")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_plotly)
    with pytest.raises(ImportError, match="Plotly"):
        vis_mod._panel_parameter_summary(None, {}, backend="plotly")
    with pytest.raises(ImportError, match="Plotly"):
        vis_mod._panel_state_traces(None, {}, backend="plotly")
    with pytest.raises(ImportError, match="Plotly"):
        vis_mod._panel_source(None, {}, backend="plotly")
    with pytest.raises(ImportError, match="Plotly"):
        vis_mod._panel_field_probe(None, {}, backend="plotly")


# ── M18: _panel_parameter_summary ───────────────────────────────────────────


def test_parameter_summary_no_fabricated_defaults_and_finite_edges():
    before = set(plt.get_fignums())
    W = np.array([[0.0, 1.0], [np.nan, np.inf]])
    model = _dummy_dense_model(W, static={})
    try:
        fig = vis_mod._panel_parameter_summary(model, {}, backend="static")
        text = "\n".join(t.get_text() for t in fig.axes[0].texts)
        assert "0.05" not in text
        assert "contacts=16" not in text
        assert "dt=—" in text
        assert "contacts=—" in text
        assert "edges=1" in text
    finally:
        _close_new_figs(before)


# ── M19 & LOW: honest labels ────────────────────────────────────────────────


def test_raster_source_field_use_step_index_without_time_ms(monkeypatch):
    before = set(plt.get_fignums())
    monkeypatch.setattr(vis_mod, "MAX_RASTER_POINTS", 2)
    try:
        sig_raster = {"spikes": np.array([[1.0, np.nan], [0.0, 1.0], [1.0, 1.0]])}
        fig_r = vis_mod._panel_raster(None, sig_raster, backend="static")
        assert fig_r.axes[0].get_xlabel() == "Time step index"
        # NaN must not be counted as a spike (4 finite > 0 spikes, not 5).
        assert "2/4 spikes" in fig_r.axes[0].get_title()

        sig_src = {"sources": np.ones((10, 2))}
        fig_s = vis_mod._panel_source(None, sig_src, backend="static")
        assert fig_s.axes[-1].get_xlabel() == "Time step index"

        import jaxfne.vis.traces as vis_traces

        def _force_fallback(*args, **kwargs):
            raise RuntimeError("force manual")

        monkeypatch.setattr(vis_traces, "lfp", _force_fallback)
        sig_f = {"field": {"lfp_proxy": np.zeros((10, 3))}}
        fig_f = vis_mod._panel_field_probe(None, sig_f, backend="static")
        assert fig_f.axes[0].get_xlabel() == "Time step index"
    finally:
        _close_new_figs(before)


def test_source_plotly_title_drops_sampled_band():
    pytest.importorskip("plotly")
    signals = {
        "time_ms": np.arange(10, dtype=float),
        "sources": np.ones((10, vis_mod.MAX_TRACE_NEURONS + 2)),
    }
    fig = vis_mod._panel_source(None, signals, backend="plotly")
    title = fig.layout.title.text or ""
    assert "mean ± std" in title
    assert "sampled band" not in title


# ── M20: _panel_network_structure dict metadata ─────────────────────────────


def test_network_structure_dict_metadata_passed_to_geometry3d(monkeypatch):
    import jaxfne.vis.network3d as vis_n3d

    seen = {}

    def _fake_geometry3d(obj):
        seen["obj"] = obj
        f, _ = plt.subplots()
        return f

    monkeypatch.setattr(vis_n3d, "geometry3d", _fake_geometry3d)
    signals = {"metadata": {"neuron_metadata": [{"x": 0.0, "y": 0.0, "z": 0.1}]}}
    before = set(plt.get_fignums())
    try:
        vis_mod._panel_network_structure(None, signals, backend="static")
        assert seen["obj"] is signals
    finally:
        _close_new_figs(before)


# ── LOW: visualize() dpi validation & cleanup ───────────────────────────────


@pytest.mark.parametrize("bad_dpi", [True, False, 0, -100, 150.5, "150"])
def test_visualize_rejects_invalid_dpi(bad_dpi):
    with pytest.raises(ValueError, match="dpi"):
        vis_mod.visualize(None, {}, dpi=bad_dpi)


def test_visualize_both_closes_static_figures_if_plotly_raises(monkeypatch):
    before = set(plt.get_fignums())

    def _boom(*args, **kwargs):
        raise RuntimeError("plotly exploded")

    monkeypatch.setattr(vis_mod, "_visualize_plotly", _boom)
    try:
        with pytest.raises(RuntimeError, match="plotly exploded"):
            vis_mod.visualize(None, {}, backend="both")
        assert set(plt.get_fignums()) == before
    finally:
        _close_new_figs(before)
