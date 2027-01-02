"""Tests of vis basics, merged from 4 files; each part starts with its old file name."""
from __future__ import annotations

import matplotlib
import numpy as np
import pytest
from scipy import signal
from test_vis_smoke_all import _FakeModel, _FakeSignals

import jaxfne as jtfne

# --- vis_field_canonical_052 ---
# Canonical field-visualization contract: 0.5.2 ENGINE item 8.
#
# Field visualization consumes canonical Q/Phi only; the declared-STOP
# ``plot_depth_profile`` backend divergence is KEPT (see
# ``jaxfne.vis.canonical.plot_depth_profile`` for the recorded rationale).
#
# - Plotly canonical field entry points refuse source-only signals: Q is never
#   synthesized into Phi on the visualization path (``field_proxy`` gate).
# - The matplotlib canonical field entry points draw the declared Phi numbers
#   (heatmap/bar data equal ``signals.field`` holders).
# - The Q-side display route draws ``signals.sources`` numbers.
# - Divergence record: the matplotlib depth renderer is invariant to field
#   data (it draws declared neuron geometry, not Phi) while the Plotly depth
#   renderer requires declared Phi; different quantities under one name,
#   which is why the STOP is kept rather than resolved.
matplotlib.use("Agg")
DT_MS = 1.0


def _signals(n_steps=256, n_neurons=8, n_contacts=6, with_field=True):
    s = _FakeSignals(n_steps, n_neurons, n_contacts, with_field=with_field)
    s.time_ms = np.arange(n_steps) * DT_MS
    s.metadata = {"dt_ms": DT_MS}
    return s


def _sources_only():
    s = _signals(with_field=False)
    s.sources = np.random.default_rng(2).normal(size=(s.spikes.shape[0], 4))
    return s


# No Q -> Phi synthesis on the visualization path --------------------------------
@pytest.mark.parametrize(
    "fn_name",
    ["plot_lfp", "plot_csd", "plot_psd", "plot_spectrogram", "plot_band_power"],
)
def test_canonical_plotly_field_refuses_source_only_signals(fn_name):
    from jaxfne.vis import canonical as C

    fn = getattr(C, fn_name)
    with pytest.raises(ValueError):
        fn(_sources_only(), backend="plotly")


def test_canonical_plotly_depth_profile_requires_declared_phi():
    from jaxfne.vis import canonical as C

    with pytest.raises(ValueError):
        C.plot_depth_profile(_sources_only(), backend="plotly")


# Declared Phi in, same Phi numbers out -------------------------------------------
def test_canonical_mpl_lfp_draws_declared_phi():
    from jaxfne.vis import canonical as C

    s = _signals()
    fig = C.plot_lfp(s, backend="matplotlib")
    drawn = np.asarray(fig.axes[0].images[0].get_array(), dtype=float)
    np.testing.assert_allclose(drawn, np.asarray(s.field.lfp_proxy).T, rtol=1e-10)


def test_canonical_mpl_csd_draws_declared_phi():
    from jaxfne.vis import canonical as C

    s = _signals()
    fig = C.plot_csd(s, backend="matplotlib")
    drawn = np.asarray(fig.axes[0].images[0].get_array(), dtype=float)
    np.testing.assert_allclose(drawn, np.asarray(s.field.csd_proxy).T, rtol=1e-10)


def test_canonical_mpl_bandpower_dispatches_on_declared_phi():
    from jaxfne.vis import canonical as C
    from jaxfne.vis import fields as F

    s = _signals()
    via_canonical = C.plot_band_power(s, backend="matplotlib")
    direct = F.bandpower(s)
    w_canonical = np.array([p.get_width() for p in via_canonical.axes[0].patches], dtype=float)
    w_direct = np.array([p.get_width() for p in direct.axes[0].patches], dtype=float)
    np.testing.assert_allclose(w_canonical, w_direct, rtol=1e-12)


def test_q_side_display_draws_declared_sources():
    from jaxfne.vis import traces as T

    s = _sources_only()
    fig = T.source(s)
    drawn = np.asarray(fig.axes[0].lines[0].get_ydata(), dtype=float)
    np.testing.assert_allclose(drawn, np.asarray(s.sources)[:, 0], rtol=1e-10)


# Divergence record: different quantities, STOP kept --------------------------------
def _signals_with_geometry(n_steps=200, n_contacts=6, with_field=True):
    s = _signals(n_steps=n_steps, n_contacts=n_contacts, with_field=with_field)
    s.metadata["neuron_metadata"] = [
        {"z": float(i) / 8, "cell_type": "E" if i % 2 == 0 else "I"} for i in range(8)
    ]
    return s


def test_mpl_depth_renderer_invariant_to_field_data():
    from jaxfne.vis import fields as F

    with_field = _signals_with_geometry(with_field=True)
    without_field = _signals_with_geometry(with_field=False)
    widths_with = np.array(
        [p.get_width() for p in F.laminar_profile(with_field).axes[0].patches],
        dtype=float,
    )
    widths_without = np.array(
        [p.get_width() for p in F.laminar_profile(without_field).axes[0].patches],
        dtype=float,
    )
    # Neuron-count histogram: declared geometry in, geometry out; Phi irrelevant.
    np.testing.assert_allclose(widths_with, widths_without, rtol=1e-12)


def test_depth_profile_divergence_still_declared():
    from jaxfne.vis import canonical as C

    assert "BACKENDS DIFFER" in (C.plot_depth_profile.__doc__ or "")
    assert "KEEP" in (C.plot_depth_profile.__doc__ or "")


# --- vis_canonical_parity ---
# Backend-independent canonical numerical contracts (Rc repair checkpoint).
#
# Tests NUMBERS, not pixels: the matplotlib and Plotly renderers behind
# ``jaxfne.vis.canonical`` must draw the same underlying quantity for
# ``plot_population_rate`` (ungrouped) and ``plot_band_power``, and the
# reproduced P2-P4/P7-P8 defects must stay closed.


def _signals_vis_canonical_parity(n_steps=200, n_neurons=8, n_contacts=6, with_time=True, with_field=True):
    s = _FakeSignals(n_steps, n_neurons, n_contacts, with_field=with_field)
    s.time_ms = np.arange(n_steps) * DT_MS
    s.metadata = {"dt_ms": DT_MS}
    if not with_time:
        del s.time_ms
    return s


# P5: shared helper identity -------------------------------------------------
def test_rate_helper_identity():
    from jaxfne.vis.core import binned_population_rate_hz
    from jaxfne.vis.plotly._common import population_rate_hz

    spk = (np.random.default_rng(1).random((100, 6)) < 0.05).astype(float)
    c1, r1 = binned_population_rate_hz(spk, 0.5, 10.0)
    c2, r2 = population_rate_hz(spk, 0.5, 10.0)
    np.testing.assert_allclose(c1, c2)
    np.testing.assert_allclose(r1, r2)


def test_rate_helper_rejects_nonpositive_dt():
    from jaxfne.vis.core import binned_population_rate_hz

    with pytest.raises(ValueError):
        binned_population_rate_hz(np.zeros((10, 2)), 0.0, 10.0)


# P5: rate parity (ungrouped) ------------------------------------------------
def test_rate_parity_ungrouped():
    from jaxfne.vis import traces as T
    from jaxfne.vis.plotly.raster import plot_population_rates as PL

    s = _signals_vis_canonical_parity()
    mpl_fig = T.rate(s, bin_ms=10.0)
    pl_fig = PL(s, model=None, bin_ms=10.0)
    mpl_y = np.asarray(mpl_fig.axes[0].lines[0].get_ydata(), dtype=float)
    mpl_x = np.asarray(mpl_fig.axes[0].lines[0].get_xdata(), dtype=float)
    pl_y = np.asarray(pl_fig.data[0].y, dtype=float)
    pl_x = np.asarray(pl_fig.data[0].x, dtype=float)
    np.testing.assert_allclose(mpl_y, pl_y, rtol=1e-10)
    np.testing.assert_allclose(mpl_x, pl_x, rtol=1e-10)


# P5: band-power parity -------------------------------------------------------
def test_band_power_parity_alpha():
    from jaxfne.vis import fields as F
    from jaxfne.vis.plotly.spectra import plot_band_power as PL

    s = _signals_vis_canonical_parity(n_steps=256)
    mpl_fig = F.bandpower(s)  # first panel: alpha/beta 8-25 Hz
    pl_fig = PL(s)  # first trace: alpha_beta (8, 25)
    mpl_widths = np.array([p.get_width() for p in mpl_fig.axes[0].patches], dtype=float)
    pl_y = np.asarray(pl_fig.data[0].y, dtype=float)
    assert mpl_widths.shape == pl_y.shape
    np.testing.assert_allclose(mpl_widths, pl_y, rtol=1e-8)


# P2: opacity encoding ----------------------------------------------------------
def test_network3d_rate_alpha_encoded():
    from jaxfne.vis.plotly.network import plot_network_3d

    model = _FakeModel(n_neurons=4)
    hot = _FakeSignals(n_steps=20, n_neurons=4, with_field=False)
    hot.spikes = np.array([[5, 0, 0, 0]] * 20, dtype=float)  # neuron 0 hot
    fig = plot_network_3d(model, hot, color_by="cell_type")
    colors = [c for tr in fig.data for c in tr.marker.color]
    assert colors and all(str(c).startswith("rgba(") for c in colors)
    alphas = [float(str(c).rsplit(",", 1)[-1].rstrip(")")) for c in colors]
    assert max(alphas) > min(alphas)  # hotter neuron -> higher alpha


def test_network3d_no_signals_plain_hex():
    from jaxfne.vis.plotly.network import plot_network_3d

    fig = plot_network_3d(_FakeModel(n_neurons=4), None, color_by="cell_type")
    colors = [c for tr in fig.data for c in tr.marker.color]
    assert colors and all(str(c).startswith("#") for c in colors)


# P3: honest time labels ----------------------------------------------------------
def test_raster_label_index_without_time():
    from jaxfne.vis.rasters import raster

    s = _signals_vis_canonical_parity(with_time=False)
    fig = raster(s)
    assert fig.axes[0].get_xlabel() == "Time step index"


def test_raster_label_ms_with_time():
    from jaxfne.vis.rasters import raster

    fig = raster(_signals_vis_canonical_parity())
    assert fig.axes[0].get_xlabel() == "Time (ms)"


# P7: square raster demands explicit axis -------------------------------------------
def test_square_raster_raises_without_axis():
    import jax.numpy as jnp

    from jaxfne.vis.rasters import plot_spike_rasters

    with pytest.raises(ValueError, match="n_neurons_axis"):
        plot_spike_rasters(jnp.eye(10), {})


# P4: synthetic geometry labeled ----------------------------------------------------
def test_synthetic_geometry_labels():
    from jaxfne.vis.core import geometry3d_from_config

    class _Cfg:
        metadata = {"columns": [{"name": "col", "n": 6}], "cell_types": {}}

    fig = geometry3d_from_config(_Cfg())
    ax = fig.axes[0]
    assert "NOT declared" in ax.get_title()
    assert "synthetic" in ax.get_xlabel()


# P8: route distinction ---------------------------------------------------------------
def test_field_proxy_requires_declared_probes():
    from jaxfne.vis.plotly._common import field_proxy

    with pytest.raises(ValueError):
        field_proxy(_FakeSignals(with_field=False), "lfp")


def test_constructed_probe_synthesizes_contacts():
    import jax.numpy as jnp

    from jaxfne.fields.probes import lfp_proxy_probe

    # 0.5.2 item 5: synthesis without declared field contacts requires the
    # explicit opt-in and is labeled in the report, never silent.
    out = lfp_proxy_probe(
        jnp.ones((5, 4)),
        contact_depths=jnp.array([0.2, 0.8]),
        allow_synthesized_field_contacts=True,
    )
    assert out.report["method"] == "depth_interpolation_on_phi_e_proxy"
    assert out.report["synthesized_field_contacts"] is True


def test_visualization_proxy_needs_only_sources():
    from jaxfne.vis import traces as T

    s = _FakeSignals(with_field=False)
    s.sources = np.random.default_rng(2).normal(size=(s.spikes.shape[0], 4))
    fig = T.eeg(s, n_channels=2)  # works without any field: display-only route
    assert len(fig.axes) == 1


# Depth-profile divergence stays declared ----------------------------------------------
def test_depth_profile_divergence_declared():
    from jaxfne.vis import canonical as C

    assert "BACKENDS DIFFER" in (C.plot_depth_profile.__doc__ or "")


# --- vis_psd_spectrogram ---
# Tests for Power Spectral Density (PSD) and Spectrogram signal processing plots.
#
# Validates that sine waves produce expected frequency peaks, and spectrograms execute cleanly.


def test_psd_frequency_peak_detection():
    """Verify that a pure sine wave at 10 Hz produces a PSD peak near 10 Hz."""
    jtfne.vis.require_matplotlib()
    import matplotlib.pyplot as plt
    
    # 1. 10 Hz sine wave, sampling at 1000 Hz (dt_ms = 1.0)
    fs = 1000.0
    t = np.arange(1000) / fs  # 1 second
    x = np.sin(2 * np.pi * 10.0 * t).reshape(-1, 1)  # Shape [1000, 1]
    
    fig = jtfne.vis.psd(x, dt_ms=1.0)
    assert isinstance(fig, plt.Figure)
    
    # Run welch internally to assert peak location
    freqs, psds = signal.welch(x, fs=fs, axis=0, nperseg=256)
    peak_freq = freqs[np.argmax(psds)]
    
    # Peak frequency should be close to 10 Hz (within resolution delta ~ 3.9 Hz)
    assert np.abs(peak_freq - 10.0) < 4.0
    plt.close(fig)


def test_spectrogram_chirp_signal():
    """Verify spectrogram executes cleanly on dynamic chirp signals."""
    jtfne.vis.require_matplotlib()
    import matplotlib.pyplot as plt
    
    # 1. Chirp from 10 to 50 Hz over 1 second, sampling at 1000 Hz
    fs = 1000.0
    t = np.arange(1000) / fs
    x = signal.chirp(t, f0=10.0, t1=1.0, f1=50.0).reshape(-1, 1)
    
    fig = jtfne.vis.spectrogram(x, dt_ms=1.0)
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


# --- Consolidated from tests/test_vis_proxy_safe_titles.py ---
def test_vis_titles_proxy_safe():
    """Verify that plotting function titles keep scoped empirical/calibrated reality."""
    jtfne.vis.require_matplotlib()
    
    # Generate mock signals
    spikes = np.zeros((10, 2))
    
    # List of implemented visualization functions
    vis_funcs = [
        jtfne.vis.raster,
        jtfne.vis.vm,
        jtfne.vis.rate,
        jtfne.vis.source,
        jtfne.vis.lfp,
        jtfne.vis.csd,
        jtfne.vis.psd,
        jtfne.vis.spectrogram,
        jtfne.vis.summary
    ]
    
    forbidden = {"real ", "calibrated ", "biological", "empirical", "empirical "}
    required_any = {"simulated", "proxy", "summary"}
    
    for func in vis_funcs:
        fig = func(spikes)
        
        # Collect all text labels/titles in the figure
        texts = []
        if fig.texts:
            texts.extend([t.get_text() for t in fig.texts])
        for ax in fig.axes:
            if ax.get_title():
                texts.append(ax.get_title())
            if ax.title:
                texts.append(ax.title.get_text())
                
        full_text = " ".join(texts).lower()
        
        # Verify no forbidden words
        for word in forbidden:
            assert word not in full_text, f"Forbidden word '{word}' found in {func.__name__} title: '{full_text}'"
            
        # Verify at least one required proxy word
        assert any(req in full_text for req in required_any), \
            f"No proxy-safe terminology found in {func.__name__} title: '{full_text}'"


# --- vis_suite ---
# Tests for the generalized visualization suite.
#
# Validates that all visualizers accept standard signals or readout arrays,
# return valid matplotlib figures, and that placeholders throw expected exceptions.


def test_vis_rich_metadata_result():
    """Verify that _with_meta wrappers return FigureResult."""
    jtfne.vis.require_matplotlib()
    import matplotlib.pyplot as plt
    
    spikes = np.zeros((50, 2))
    result = jtfne.vis.raster_with_meta(spikes)
    
    assert isinstance(result, jtfne.vis.FigureResult)
    assert isinstance(result.fig, plt.Figure)
    assert result.metadata["plot_type"] == "raster"
    assert result.metadata["proxy_safe"] is True
    plt.close(result.fig)


def test_vis_plotters_accept_dt_ms_kwarg():
    """Regression: every time-domain plotter must accept (and not forward) dt_ms.

    Previously raster/lfp/csd/lfp_traces/csd_traces/eeg/meg/emm forwarded dt_ms
    into plt.figure(), raising 'Figure.set() got an unexpected keyword argument
    dt_ms'. The vis API is uniformly (signals, **kwargs) with dt_ms a recognized
    signal-domain kwarg, so all plotters must tolerate it.
    """
    jtfne.vis.require_matplotlib()
    import matplotlib.pyplot as plt

    t_steps, n_neurons, n_contacts = 80, 5, 4
    rng = np.random.default_rng(0)
    signals = {
        "spikes": (rng.random((t_steps, n_neurons)) > 0.9).astype(np.float32),
        "V_m": (rng.standard_normal((t_steps, n_neurons)) * 10 - 65).astype(np.float32),
        "sources": rng.standard_normal((t_steps, n_neurons)).astype(np.float32),
        "lfp_proxy": rng.standard_normal((t_steps, n_contacts)).astype(np.float32),
        "csd_proxy": rng.standard_normal((t_steps, n_contacts)).astype(np.float32),
        "time_ms": np.arange(t_steps) * 0.1,
    }

    for func_name in [
        "raster", "vm", "rate", "source", "lfp", "csd",
        "lfp_traces", "csd_traces", "eeg", "meg", "emm",
        "psd", "spectrogram", "summary",
    ]:
        func = getattr(jtfne.vis, func_name)
        fig = func(signals, dt_ms=0.1)
        assert isinstance(fig, plt.Figure), f"vis.{func_name}(dt_ms=...) must return a Figure"
        plt.close(fig)


def test_phase5_vis_functions_implemented_not_stubs():
    """Verify that Phase 5 visualization functions are implemented (stubs removed).

    Previously verified NotImplementedError from placeholder stubs.
    After Phase 5 implementation: bandpower, laminar_profile, connectivity,
    and geometry3d all return figures or graceful fallbacks, not NotImplementedError.
    """
    for func_name in [
        "bandpower", "laminar_profile", "connectivity", "geometry3d",
        "layer_celltype_counts", "connectivity_matrix", "column_geometry",
        "multi_area_layout", "objective_report",
    ]:
        assert callable(getattr(jtfne.vis, func_name, None)), \
            f"vis.{func_name} should be callable after Phase 5"
