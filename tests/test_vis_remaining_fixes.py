"""Regression tests for bugs in the 13 remaining jaxfne/vis modules."""
from __future__ import annotations

import json
import types
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest


# ---------------------------------------------------------------------------
# 1. exporters.py — path traversal and format allowlist
# ---------------------------------------------------------------------------


def test_export_figure_rejects_disallowed_format(tmp_path):
    from jaxfne.vis.exporters import export_figure

    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    try:
        for bad_fmt in ("../evil", "py", "exe", ""):
            with pytest.raises(ValueError, match="unsupported.*format"):
                export_figure(fig, tmp_path / "out", formats=(bad_fmt,))
    finally:
        plt.close(fig)


@pytest.mark.parametrize(
    "bad_name",
    ["", ".", "..", "../escape", "sub/fig", "sub\\fig", "a..b", "/abs/path"],
)
def test_export_figures_rejects_path_traversal_names(tmp_path, bad_name):
    from jaxfne.vis.exporters import export_figures

    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    try:
        with pytest.raises(ValueError, match="invalid figure name"):
            export_figures({bad_name: fig}, tmp_path, formats=("png",))
    finally:
        plt.close(fig)


def test_export_figures_rejects_disallowed_format(tmp_path):
    from jaxfne.vis.exporters import export_figures

    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    try:
        with pytest.raises(ValueError, match="unsupported.*format"):
            export_figures({"ok": fig}, tmp_path, formats=("../escape",))
    finally:
        plt.close(fig)


# ---------------------------------------------------------------------------
# 2. pseudogenome_viewer.py — single seed, empty seeds, area-qualified keys,
#    valid-edge filtering, verification booleans & empty in_deg guard
# ---------------------------------------------------------------------------


def _two_area_genome():
    from jaxfne.jdna import pseudogenome_from_dict

    layer = {
        "name": "L2",
        "n_neurons": 10,
        "depth_band": [0.0, 0.5],
        "cell_type_fractions": {"E": 0.8, "PV": 0.2},
        "fraction_tolerance": {"E": [0.7, 0.9], "PV": [0.1, 0.3]},
        "geometry": {"distribution": "uniform_random", "x_range": [0.0, 1.0], "y_range": [0.0, 1.0]},
    }
    raw = {
        "name": "two-area-test",
        "schema_version": "pseudogenome_v1",
        "description": "synthetic test genome",
        "emitter": "izhikevich",
        "development_parameters": {"fraction_jitter_sigma": 0.05},
        "areas": [
            {"name": "A1", "layers": [layer], "inter_connections": []},
            {"name": "A2", "layers": [dict(layer)], "inter_connections": []},
        ],
        "area_connections": [],
    }
    return pseudogenome_from_dict(raw)


def test_pseudogenome_viewer_rejects_empty_seeds(tmp_path):
    from jaxfne.vis.pseudogenome_viewer import (
        collect_pseudogenome_development_data,
        render_pseudogenome_development_viewer,
    )

    genome = _two_area_genome()
    with pytest.raises(ValueError, match="at least one seed"):
        collect_pseudogenome_development_data(genome, seeds=())
    with pytest.raises(ValueError, match="at least one seed"):
        render_pseudogenome_development_viewer(genome, seeds=(), output_path=tmp_path / "v.html")


def test_pseudogenome_viewer_single_seed_renders(tmp_path):
    from jaxfne.vis.pseudogenome_viewer import render_pseudogenome_development_viewer

    genome = _two_area_genome()
    out = tmp_path / "single.html"
    path, summary = render_pseudogenome_development_viewer(genome, seeds=(0,), output_path=out)
    assert path.exists() and path.stat().st_size > 0
    assert summary["seeds_KD"] == [0]
    assert summary["phenotype_hash_0"] == summary["phenotype_hash_1"]


def test_pseudogenome_viewer_phenotype_counts_qualified_by_area():
    from jaxfne.vis.pseudogenome_viewer import collect_pseudogenome_development_data

    data = collect_pseudogenome_development_data(_two_area_genome(), seeds=(0,))
    keys = set(data["developments"][0]["phenotype_counts"].keys())
    assert "A1/L2/E" in keys and "A2/L2/E" in keys
    assert "L2/E" not in keys


def test_pseudogenome_viewer_invalid_edges_excluded_from_ii_and_bincount(monkeypatch):
    import jaxfne as jtfne
    from jaxfne.vis.pseudogenome_viewer import _collect_one_development

    genome = _two_area_genome()
    orig_construct = jtfne.construct

    def _patched_construct(*args, **kwargs):
        import jax.numpy as jnp
        from jaxfne.emitters import EdgeList

        model = orig_construct(*args, **kwargs)
        # Inject one out-of-range edge (-1 -> 999999)
        model.params["edge_list"] = EdgeList(
            pre=jnp.array([-1, 0], dtype=jnp.int32),
            post=jnp.array([999999, 1], dtype=jnp.int32),
            weight=jnp.array([0.5, 0.5], dtype=jnp.float32),
            receptor_index=jnp.array([0, 0], dtype=jnp.int32),
            tau_ms=jnp.array([5.0, 5.0], dtype=jnp.float32),
            delay_steps=jnp.array([0, 0], dtype=jnp.int32),
        )
        return model

    monkeypatch.setattr(jtfne, "construct", _patched_construct)
    dev = _collect_one_development(genome, 0)
    assert dev["cat_counts"]["I→I"] == 0
    assert dev["out_deg"].shape == (dev["n_model"],)
    assert dev["in_deg"].shape == (dev["n_model"],)
    assert int(dev["out_deg"].sum()) == 1
    assert int(dev["in_deg"].sum()) == 1


def test_pseudogenome_viewer_empty_in_deg_and_real_verification_bools(monkeypatch, tmp_path):
    from jaxfne.vis import pseudogenome_viewer as pv

    genome = _two_area_genome()
    orig_collect = pv.collect_pseudogenome_development_data

    def _fake_collect(*args, **kwargs):
        d = orig_collect(*args, **kwargs)
        for dev in d["developments"]:
            dev["in_deg"] = np.zeros(0, dtype=int)
            dev["out_deg"] = np.zeros(0, dtype=int)
            dev["layer_realized"][0]["ok"] = False
            xs = np.array(dev["xs"], dtype=float, copy=True)
            xs[0] = float("nan")
            dev["xs"] = xs
            dev["weight"] = np.array([float("nan")])
        return d

    monkeypatch.setattr(pv, "collect_pseudogenome_development_data", _fake_collect)
    _, summary = pv.render_pseudogenome_development_viewer(
        genome, seeds=(0, 1), output_path=tmp_path / "bad.html"
    )
    ver = summary["verification"]
    assert ver["counts_within_bands"] is False
    assert ver["positions_finite"] is False
    assert ver["weights_finite"] is False


# ---------------------------------------------------------------------------
# 3. network3d.py — box wireframe has 4 bottom, 4 top, 4 vertical edges
# ---------------------------------------------------------------------------


def test_network3d_box_wireframe_has_all_12_edges():
    pytest.importorskip("plotly")
    from jaxfne.vis.network3d import visualize_network_3d

    rows = [
        {"node_id": 0, "x_m": 0.0, "y_m": 0.0, "z_m": 0.0, "cell_type": "E", "layer": "L1", "area": "A"},
        {"node_id": 1, "x_m": 1.0, "y_m": 2.0, "z_m": 3.0, "cell_type": "E", "layer": "L2", "area": "A"},
    ]
    fig = visualize_network_3d(
        rows,
        coordinate_unit="relative",
        display_unit="relative",
        show_column_shells=True,
        column_shape="box",
    )
    shell = next(t for t in fig.data if t.name == "A shell")
    segs = set()
    xs, ys, zs = list(shell.x), list(shell.y), list(shell.z)
    cur = []
    for x, y, z in zip(xs, ys, zs):
        if x is None or y is None or z is None:
            for p, q in zip(cur, cur[1:]):
                segs.add(tuple(sorted((p, q))))
            cur = []
        else:
            cur.append((round(float(x), 6), round(float(y), 6), round(float(z), 6)))
    for p, q in zip(cur, cur[1:]):
        segs.add(tuple(sorted((p, q))))

    expected = {
        # 4 bottom (z=0)
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
        ((1.0, 0.0, 0.0), (1.0, 2.0, 0.0)),
        ((0.0, 2.0, 0.0), (1.0, 2.0, 0.0)),
        ((0.0, 0.0, 0.0), (0.0, 2.0, 0.0)),
        # 4 top (z=3)
        ((0.0, 0.0, 3.0), (1.0, 0.0, 3.0)),
        ((1.0, 0.0, 3.0), (1.0, 2.0, 3.0)),
        ((0.0, 2.0, 3.0), (1.0, 2.0, 3.0)),
        ((0.0, 0.0, 3.0), (0.0, 2.0, 3.0)),
        # 4 vertical
        ((0.0, 0.0, 0.0), (0.0, 0.0, 3.0)),
        ((1.0, 0.0, 0.0), (1.0, 0.0, 3.0)),
        ((1.0, 2.0, 0.0), (1.0, 2.0, 3.0)),
        ((0.0, 2.0, 0.0), (0.0, 2.0, 3.0)),
    }
    assert segs == expected


# ---------------------------------------------------------------------------
# 4. report_plots.py — origin="lower", >4 cell types, rectangular gain matrix
# ---------------------------------------------------------------------------


def test_spike_grid_heatmap_uses_origin_lower():
    from jaxfne.vis.report_plots import spike_grid_heatmap

    spikes = np.zeros((10, 4))
    spikes[2, 0] = 1.0
    fig = spike_grid_heatmap(spikes, duration_s=1.0)
    try:
        assert fig.axes[0].images[0].origin == "lower"
    finally:
        plt.close(fig)


def test_celltype_sweep_heatmap_grid_more_than_four_types():
    from jaxfne.vis.report_plots import celltype_sweep_heatmap_grid

    cts = ("E", "PV", "SST", "VIP", "NGC")
    grids = {ct: np.arange(6).reshape(2, 3) for ct in cts}
    fig = celltype_sweep_heatmap_grid(
        grids,
        title="5 types",
        ylabel="y",
        xlabel="x",
        xticklabels=[1.0, 2.0, 3.0],
        yticklabels=[0.1, 0.2],
        cell_types=cts,
    )
    try:
        assert len(fig.axes) >= 5
    finally:
        plt.close(fig)


def test_gain_matrix_heatmap_supports_rectangular_matrix():
    from jaxfne.vis.report_plots import gain_matrix_heatmap

    g = np.array([[0.1, 1.2, 2.3], [0.5, 1.8, 2.9]])
    fig = gain_matrix_heatmap(g, ["R0", "R1"])
    try:
        ax = fig.axes[0]
        assert len(ax.get_xticks()) == 3
        assert len(ax.get_yticks()) == 2
    finally:
        plt.close(fig)


# ---------------------------------------------------------------------------
# 5. tutorial_panels.py — positional masks, dt_ms inference & masked lfp,
#    band range kwargs, profile_smooth_sigma=0, (trials, N, steps), last bin
# ---------------------------------------------------------------------------


def test_visualize_laminar_column_3d_non_contiguous_index():
    pd = pytest.importorskip("pandas")
    from jaxfne.vis.tutorial_panels import visualize_laminar_column_3d

    neurons_df = pd.DataFrame(
        {"cell_type": ["E", "PV", "E"], "x_m": [0.0, 0.1, 0.2], "y_m": [0.0, 0.0, 0.1], "z_m": [0.1, 0.2, 0.3]},
        index=[10, 20, 30],
    )
    positions_m = np.array([[0.0, 0.0, 0.1], [0.1, 0.0, 0.2], [0.2, 0.1, 0.3]])
    fig = visualize_laminar_column_3d({"neurons": neurons_df, "positions_m": positions_m}, None)
    plt.close(fig)


def test_activity_trace_suite_derives_dt_and_slices_lfp(monkeypatch):
    from jaxfne.vis import core, tutorial_panels

    seen = {}

    def _spy(x, fs, nperseg=256):
        seen["shape"] = np.asarray(x).shape
        seen["fs"] = fs
        return np.linspace(1.0, 150.0, 20), np.ones((20, np.asarray(x).shape[1]))

    monkeypatch.setattr(core, "welch_psd", _spy)
    t_len = 100
    time_ms = np.arange(t_len) * 0.5  # dt_ms = 0.5 -> fs = 2000 Hz
    trials = {
        "spikes": np.zeros((1, t_len, 2)),
        "time_ms": time_ms,
        "lfp_contacts": np.ones((1, t_len, 3)),
        "csd_contacts": np.ones((1, t_len, 3)),
    }
    fig = tutorial_panels.activity_trace_suite(
        trials, object(), duration_window_ms=(10.0, 30.0)
    )
    plt.close(fig)
    assert seen["fs"] == pytest.approx(2000.0)
    assert seen["shape"][0] == 41  # (30 - 10) / 0.5 + 1


def test_spectrolaminar_suite_3panel_positional_index_last_bin_and_bands():
    pd = pytest.importorskip("pandas")
    from jaxfne.vis.tutorial_panels import spectrolaminar_suite_3panel

    neurons_df = pd.DataFrame(
        {"area": ["V1", "V1"], "cell_type": ["E", "PV"], "layer": ["L2", "L6"], "pos_from_l4": [-0.0005, 0.0005]},
        index=[100, 200],
    )
    cfg = SimpleNamespace(areas=["V1"], duration_ms=100.0, dt_ms=1.0, n_trials=1, output_dir=None)
    # Use (trials, N, steps) layout with steps != N
    spikes = np.zeros((1, 2, 100))
    spikes[0, 1, :5] = 1.0  # neuron at max depth (0.0005) fires at 50 Hz
    spec = {
        "V1": {
            "pos_from_l4": np.array([-0.0005, 0.0, 0.0005]),
            "freq_hz": np.linspace(1.0, 100.0, 50),
            "relative_power": np.full((50, 3), 0.5),
            "alpha_beta": np.array([0.2, 0.5, 0.8]),
            "gamma": np.array([0.8, 0.5, 0.2]),
        }
    }
    figs = spectrolaminar_suite_3panel(
        spec,
        {"neurons": neurons_df},
        cfg,
        trials={"spikes": spikes},
        alpha_beta_range_hz=(12.0, 20.0),
        gamma_range_hz=(50.0, 90.0),
        profile_smooth_sigma=0.0,
    )
    fig = figs["V1"]
    try:
        # Panel A curve should keep unsmoothed values when profile_smooth_sigma=0
        axA, _axB, axC, axD = fig.axes[:4]
        np.testing.assert_allclose(axC.lines[0].get_xdata(), [0.2, 0.5, 0.8])
        # Last depth bin in Panel D must include neuron at depth max (rate 50 Hz)
        tot_x = np.asarray(axD.lines[2].get_xdata(), dtype=float)
        assert np.isfinite(tot_x[-1]) and tot_x[-1] == pytest.approx(50.0)
        # Shaded spans in Panel A should honor custom alpha_beta_range_hz=(12, 20)
        spans = [(p.get_x(), p.get_x() + p.get_width()) for p in axA.patches]
        assert any(np.allclose(s, (12.0, 20.0)) for s in spans)
        assert any(np.allclose(s, (50.0, 90.0)) for s in spans)
    finally:
        plt.close(fig)


# ---------------------------------------------------------------------------
# 6. tutorial_array_plots.py
# ---------------------------------------------------------------------------


def test_plot_population_rate_array_validation_and_bins():
    from jaxfne.vis.tutorial_array_plots import plot_population_rate_array

    t = np.linspace(100.0, 200.0, 101)  # dt=1.0, shifted away from 0
    spikes = np.ones_like(t)
    fig, rates = plot_population_rate_array(t, spikes, bin_ms=25.0, dt_ms=None, show=False)
    plt.close(fig)
    assert len(rates) == 4
    assert all(np.isfinite(r) and r == pytest.approx(1000.0) for r in rates)

    with pytest.raises(ValueError, match="dt_ms"):
        plot_population_rate_array(t, spikes, bin_ms=25.0, dt_ms=0.0, show=False)
    with pytest.raises(ValueError, match="bin_ms"):
        plot_population_rate_array(t, spikes, bin_ms=-5.0, dt_ms=1.0, show=False)


def test_plot_spectrolaminar_power_array_removes_dc_and_squares_magnitude():
    from jaxfne.vis.tutorial_array_plots import plot_spectrolaminar_power_array

    fs = 1000.0
    t = np.arange(1000) / fs * 1000.0
    # Pure DC offset + 20 Hz sine of amplitude 2.0 (two-sided DFT mag 1.0 -> power 1.0)
    sig = 50.0 + 2.0 * np.sin(2.0 * np.pi * 20.0 * t / 1000.0)
    fig = plot_spectrolaminar_power_array(t, sig, freq_min=1.0, freq_max=50.0, n_freqs=99, show=False)
    try:
        psd = np.asarray(fig.axes[0].images[0].get_array())
        freqs = np.linspace(1.0, 50.0, max(64, 99))
        i_low = int(np.argmin(np.abs(freqs - 1.0)))
        i_20 = int(np.argmin(np.abs(freqs - 20.0)))
        assert psd[i_low, 0] < 1e-2  # DC removed
        # Amplitude 2 -> |X/N| = 1.0; double amplitude -> 4x power
        sig2 = 50.0 + 4.0 * np.sin(2.0 * np.pi * 20.0 * t / 1000.0)
        fig2 = plot_spectrolaminar_power_array(t, sig2, freq_min=1.0, freq_max=50.0, n_freqs=99, show=False)
        try:
            psd2 = np.asarray(fig2.axes[0].images[0].get_array())
            assert psd2[i_20, 0] / psd[i_20, 0] == pytest.approx(4.0, rel=1e-2)
        finally:
            plt.close(fig2)
    finally:
        plt.close(fig)


# ---------------------------------------------------------------------------
# 7. column_viewer.py
# ---------------------------------------------------------------------------


def test_column_viewer_invalid_edges_and_js_loop_and_sample_size(monkeypatch, tmp_path):
    import jax.numpy as jnp
    from jaxfne.emitters import EdgeList
    from jaxfne.vis import column_viewer as cv
    from jaxfne.vis.column_viewer import collect_column_viewer_data, render_column_viewer

    el = EdgeList(
        pre=jnp.array([-1, 0], dtype=jnp.int32),
        post=jnp.array([99, 1], dtype=jnp.int32),
        weight=jnp.array([0.5, 0.5], dtype=jnp.float32),
        receptor_index=jnp.array([0, 0], dtype=jnp.int32),
        tau_ms=jnp.array([5.0, 5.0], dtype=jnp.float32),
        delay_steps=jnp.array([0, 0], dtype=jnp.int32),
    )
    rows = [
        {"neuron_id": 0, "area": "V1", "layer": "L4", "cell_type": "E", "x": 0.0, "y": 0.0, "z": 0.0},
        {"neuron_id": 1, "area": "V1", "layer": "L4", "cell_type": "PV", "x": 0.1, "y": 0.0, "z": 0.1},
    ]
    model = types.SimpleNamespace(
        neuron_table=lambda: rows,
        params={"edge_list": el, "hdp_initial_H": np.array([1.0, 1.2])},
        cfg=SimpleNamespace(metadata={}),
    )
    data = collect_column_viewer_data(model, max_edges_for_stats=1)
    assert data["cat_counts"]["I→I"] == 0
    assert data["out_deg"].shape == (2,)
    assert data["in_deg"].shape == (2,)
    assert int(data["out_deg"].sum()) == 1
    assert data["w_sample"].size == 1

    monkeypatch.setattr(cv, "collect_column_viewer_data", lambda m: collect_column_viewer_data(m, max_edges_for_stats=1))
    out, _ = render_column_viewer(model, output_path=tmp_path / "col.html", max_edges_total=1)
    html = out.read_text(encoding="utf-8")
    assert "Math.min(...hVals)" not in html
    assert "Math.max(...hVals)" not in html
    assert "sampled from up to 1 edges" in html


# ---------------------------------------------------------------------------
# 8. network_inspect.py
# ---------------------------------------------------------------------------


def test_network_inspect_cycle_empty_stages_bounds_and_dt(tmp_path):
    from jaxfne.vis import network_inspect as NI

    # Cycle A -> B -> C -> A (strictly heavier in one direction)
    projs = [
        {"source_area": "A", "target_area": "B", "n_edges": 10},
        {"source_area": "B", "target_area": "C", "n_edges": 10},
        {"source_area": "C", "target_area": "A", "n_edges": 10},
    ]
    st = NI.infer_stages(["A", "B", "C"], projs)
    assert st == {"A": 0, "B": 0, "C": 0}

    rows = [
        {"neuron_id": 0, "area": "A", "layer": "L1", "cell_type": "E"},
        {"neuron_id": 1, "area": "B", "layer": "L1", "cell_type": "E"},
    ]
    el = types.SimpleNamespace(
        pre=np.array([0, 99], dtype=int),
        post=np.array([1, 0], dtype=int),
        weight=np.array([0.5, 0.5], dtype=float),
        receptor_index=np.array([0, 0], dtype=int),
    )
    m = types.SimpleNamespace(neuron_table=lambda: rows, params={"edge_list": el})
    d = NI.describe(m)
    assert d["n_edges_long_range"] == 1  # out-of-bounds edge excluded from long_range count

    # Empty stages rejected
    with pytest.raises(ValueError, match="stage"):
        NI.network_hspice(m, stages=[])
    with pytest.raises(ValueError, match="stage"):
        NI.network_hspice_plotly(m, stages=[])

    # Negative neuron_id rejected
    bad_rows = [{"neuron_id": -1, "area": "A", "layer": "L1", "cell_type": "E"}]
    bad_m = types.SimpleNamespace(neuron_table=lambda: bad_rows, params={"edge_list": el})
    with pytest.raises(ValueError, match="neuron_id"):
        NI.describe(bad_m)

    # dt_ms validation and non-finite spike filtering
    with pytest.raises(ValueError, match="dt_ms"):
        NI.network_raster(m, np.zeros((10, 2)), dt_ms=0.0)
    spikes_nan = np.array([[float("nan"), 1.0], [0.0, float("inf")]])
    info = NI.network_raster(m, spikes_nan, path=tmp_path / "r.png")
    assert info["n_spikes"] == 1


def test_network_hspice_plotly_inhibitory_preserves_channel():
    pytest.importorskip("plotly")
    from jaxfne.vis import network_inspect as NI

    rows = [
        {"neuron_id": 0, "area": "A", "layer": "L1", "cell_type": "E"},
        {"neuron_id": 1, "area": "B", "layer": "L1", "cell_type": "E"},
    ]
    el = types.SimpleNamespace(
        pre=np.array([0], dtype=int),
        post=np.array([1], dtype=int),
        weight=np.array([-0.5], dtype=float),
        receptor_index=np.array([1], dtype=int),
    )
    m = types.SimpleNamespace(neuron_table=lambda: rows, params={"edge_list": el})
    res = NI.network_hspice_plotly(m, stages=[["A"], ["B"]])
    arrows = [a for a in res["fig"].layout.annotations if a.showarrow]
    assert len(arrows) == 1
    # Feedforward arrow runs from A's right edge to B's left edge (not across boxes)
    a_rects = [
        s for s in res["fig"].layout.shapes
        if s.type == "rect" and s.x0 > 0.1 and s.x1 < 0.9 and s.line.width == 1.6
    ]
    a_right = min(s.x1 for s in a_rects)
    b_left = max(s.x0 for s in a_rects)
    assert arrows[0].ax == pytest.approx(a_right)
    assert arrows[0].x == pytest.approx(b_left)


def test_network_hspice_unidirectional_lateral_uses_single_arrowhead(monkeypatch):
    from jaxfne.vis import network_inspect as NI

    rows = [
        {"neuron_id": 0, "area": "A", "layer": "L1", "cell_type": "E"},
        {"neuron_id": 1, "area": "B", "layer": "L1", "cell_type": "E"},
    ]
    el = types.SimpleNamespace(
        pre=np.array([0], dtype=int),
        post=np.array([1], dtype=int),
        weight=np.array([0.5], dtype=float),
        receptor_index=np.array([0], dtype=int),
    )
    m = types.SimpleNamespace(neuron_table=lambda: rows, params={"edge_list": el})
    styles = []
    import matplotlib.axes

    orig = matplotlib.axes.Axes.annotate

    def _spy(self, *args, **kwargs):
        ap = kwargs.get("arrowprops")
        if ap and "arrowstyle" in ap:
            styles.append(ap["arrowstyle"])
        return orig(self, *args, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, "annotate", _spy)
    NI.network_hspice(m, stages=[["A", "B"]])
    assert "<|-|>" not in styles
    assert "-|>" in styles


# ---------------------------------------------------------------------------
# 9. network_glow.py — empty stages raises ValueError
# ---------------------------------------------------------------------------


def test_network_glow_rejects_empty_stages():
    from jaxfne.vis.network_glow import render_columns

    with pytest.raises(ValueError, match="stage"):
        render_columns({}, [], None, {}, x="x", y="y", title=None, path=None, dpi=100, figsize=None, save=lambda *a: None)


# ---------------------------------------------------------------------------
# 10. rasters.py — filter non-finite spikes
# ---------------------------------------------------------------------------


def test_plot_spike_rasters_ignores_non_finite():
    from jaxfne.vis.rasters import plot_spike_rasters

    mat = np.array([[0.0, float("nan"), 1.0, float("inf"), 0.0], [0.0, 0.0, 0.0, 0.0, 0.0]])
    fig = plot_spike_rasters(mat, {"n_neurons_axis": 0})
    try:
        offsets = fig.axes[0].collections[0].get_offsets()
        assert len(offsets) == 1
        assert tuple(offsets[0]) == (2.0, 0.0)
    finally:
        plt.close(fig)


# ---------------------------------------------------------------------------
# 11. atlas_suite.py — fallback validation when used, allow_nan=False
# ---------------------------------------------------------------------------


def test_classify_dt_ms_validates_fallback_only_when_used():
    from jaxfne.vis.atlas_suite import DT_SOURCE_INFERRED, classify_dt_ms

    # Unused sentinel NaN succeeds when time_ms is valid
    res = classify_dt_ms(np.array([0.0, 0.5, 1.0]), float("nan"))
    assert res.dt_source == DT_SOURCE_INFERRED
    assert res.dt_ms == pytest.approx(0.5)

    # Invalid fallback fails when used
    for bad in (float("nan"), 0.0, -0.5, True):
        with pytest.raises(ValueError):
            classify_dt_ms(None, bad)
        with pytest.raises(ValueError):
            classify_dt_ms(np.array([0.0]), bad)


def test_render_atlas_manifest_disallows_nan(tmp_path):
    pytest.importorskip("plotly")
    from jaxfne.vis.atlas_suite import render_atlas

    rows = [{"neuron_id": 0, "area": "V1", "layer": "L4", "cell_type": "E", "x": 0.0, "y": 0.0, "z": 0.0}]
    el = types.SimpleNamespace(
        pre=np.zeros(0, dtype=int), post=np.zeros(0, dtype=int),
        weight=np.zeros(0, dtype=float), receptor_index=np.zeros(0, dtype=int),
    )
    model = types.SimpleNamespace(
        neuron_table=lambda: rows,
        edge_table=lambda: [],
        summary=lambda: {"n_units": 1, "config_hash": "abc"},
        params={"edge_list": el, "positions": np.zeros((1, 3))},
    )
    sig = SimpleNamespace(
        time_ms=np.array([0.0, 0.5, 1.0]),
        spikes=np.zeros((3, 1)),
        V_m=np.zeros((3, 1)),
        sources=None,
        field=None,
    )
    with pytest.raises(ValueError):
        render_atlas(model, sig, out_dir=str(tmp_path / "nan"), duration_ms=float("nan"))


# ---------------------------------------------------------------------------
# 12. plasticity_viz.py — dt_ms/downsample kwargs and safe slicing
# ---------------------------------------------------------------------------


def test_plasticity_viz_accepts_kwargs_and_short_stimulus(tmp_path):
    from jaxfne.vis.plasticity_viz import plot_stdp_adaptation_suite

    trajectories = {"vm": np.zeros((50, 4)), "spk": np.zeros((50, 4))}
    W = np.zeros((4, 4))
    short_stim = np.linspace(0.0, 1.0, 100)  # shorter than 50 * 10
    plot_stdp_adaptation_suite(
        trajectories, W, W, short_stim, str(tmp_path), prefix="p_", dt_ms=1.0, downsample=5
    )
    assert len(list(tmp_path.glob("p_*.png"))) == 4


# ---------------------------------------------------------------------------
# 13. script_reports.py — mode validation
# ---------------------------------------------------------------------------


def test_hdp_state_trajectories_rejects_invalid_mode():
    from jaxfne.vis.script_reports import hdp_state_trajectories

    per_type = {"E": {"t_ms": np.array([0.0, 1.0]), "mean_H_t": np.array([1.0, 1.1])}}
    with pytest.raises(ValueError, match="mode"):
        hdp_state_trajectories(per_type, mode="presure")
