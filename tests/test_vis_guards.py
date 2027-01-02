"""Tests of vis guards, merged from 3 files; each part starts with its old file name."""
from __future__ import annotations

import types
from types import SimpleNamespace

import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

from jaxfne.vis import (
    canonical,
    core,
    evidence_manifest,
    fields,
    hdp_diagnostics,
    raster_arrays,
    spectra,
    traces,
)

# --- vis_bug_fixes ---
# Regression tests for visualization validation, layout, and manifest integrity.
matplotlib.use("Agg")
_BAD_SCALARS = [
    True,
    False,
    np.bool_(True),
    np.array(True),
    jnp.bool_(True),
    10**400,
    1 + 2j,
    b"12",
    bytearray(b"12"),
    "12",
    float("nan"),
    float("inf"),
    float("-inf"),
    0.0,
    -1.0,
]


@pytest.fixture(autouse=True)
def _close_figs():
    yield
    plt.close("all")


def _make_signals(n_steps: int = 256, n_neurons: int = 4, n_contacts: int = 3, with_time: bool = True):
    rng = np.random.default_rng(7)
    field = {
        "lfp_proxy": rng.normal(size=(n_steps, n_contacts)),
        "csd_proxy": rng.normal(size=(n_steps, n_contacts)),
        "contact_depths": np.linspace(0.0, 1.0, n_contacts),
    }

    class _Field:
        lfp_proxy = field["lfp_proxy"]
        csd_proxy = field["csd_proxy"]
        contact_depths = field["contact_depths"]

    class _Sig:
        spikes = (rng.random((n_steps, n_neurons)) < 0.05).astype(float)
        V_m = rng.normal(size=(n_steps, n_neurons))
        sources = rng.normal(size=(n_steps, n_neurons))
        metadata = {
            "dt_ms": 1.0,
            "neuron_metadata": [
                {"z": float(i) / n_neurons, "cell_type": "E" if i % 2 == 0 else "I"}
                for i in range(n_neurons)
            ],
        }

    s = _Sig()
    s.field = _Field()
    if with_time:
        s.time_ms = np.arange(n_steps, dtype=float) * 1.0
    return s


# ---------------------------------------------------------------------------
# canonical.py layout defaults & overrides
# ---------------------------------------------------------------------------
def test_canonical_mpl_preserves_backend_labels():
    s = _make_signals()
    s_no_time = _make_signals(with_time=False)

    bp_fig = canonical.plot_band_power(s, backend="matplotlib")
    assert bp_fig.axes[0].get_xlabel() == "Power (proxy a.u.)"
    assert bp_fig.axes[0].get_ylabel() == "Contact"

    dp_fig = canonical.plot_depth_profile(s, backend="matplotlib")
    assert dp_fig.axes[0].get_xlabel() == "Neuron count"
    assert dp_fig.axes[0].get_ylabel() == "Depth z (mm or relative)"

    r_fig = canonical.plot_raster(s_no_time, backend="matplotlib")
    assert r_fig.axes[0].get_xlabel() == "Time step index"

    rate_fig = canonical.plot_population_rate(s_no_time, backend="matplotlib")
    assert rate_fig.axes[0].get_xlabel() == "Time step index"

    conn_fig = canonical.plot_connectivity(np.eye(3), backend="matplotlib")
    assert conn_fig.axes[0].get_xlabel() == "Source neuron (pre-synaptic)"
    assert conn_fig.axes[0].get_ylabel() == "Target neuron (post-synaptic)"
    assert conn_fig.axes[1].get_ylabel() == "Weight (proxy a.u.)"

    obj_fig = canonical.plot_objective_history([1.0, 0.5, 0.25], backend="matplotlib")
    assert "Objective value" in obj_fig.axes[0].get_ylabel()
    assert obj_fig.axes[1].get_ylabel() == "Δ value"


def test_canonical_apply_layout_skips_colorbar_and_handles_str_colors():
    s = _make_signals()
    fig = canonical.plot_lfp(s, backend="matplotlib", xlabel="Custom X", ylabel="Custom Y", colors="red")
    assert fig.axes[0].get_xlabel() == "Custom X"
    assert fig.axes[0].get_ylabel() == "Custom Y"
    # Colorbar axis label must remain intact.
    assert fig.axes[1].get_ylabel() == "Potential (proxy units)"


def test_canonical_apply_layout_skips_twinx_secondary_axis():
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    ax.set_ylabel("Primary")
    twin = ax.twinx()
    twin.plot([0, 1], [1, 2])
    twin.set_ylabel("Secondary")
    canonical._apply_layout(fig, "matplotlib", ylabel="Override", colors="navy")
    assert ax.get_ylabel() == "Override"
    assert twin.get_ylabel() == "Secondary"


def test_canonical_apply_layout_colors_str_does_not_split_chars():
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    ax.plot([0, 1], [1, 2])
    canonical._apply_layout(fig, "matplotlib", colors="red")
    for line in ax.get_lines():
        assert line.get_color() == "red"


def test_canonical_apply_layout_width_height_uses_is_not_none():
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([0, 1], [0, 1])
    canonical._apply_layout(fig, "matplotlib", width=800, height=None)
    w, h = fig.get_size_inches()
    assert np.isclose(w, 8.0)
    assert np.isclose(h, 4.0)


def test_canonical_apply_layout_plotly_str_colors():
    import plotly.graph_objects as go

    fig = go.Figure(data=[go.Scatter(x=[0, 1], y=[0, 1])])
    canonical._apply_layout(fig, "plotly", colors="#ff0000")
    assert fig.data[0].marker.color == "#ff0000"
    assert fig.data[0].line.color == "#ff0000"


# ---------------------------------------------------------------------------
# fields.py
# ---------------------------------------------------------------------------
def test_fields_bandpower_rejects_nonfinite():
    s = _make_signals()
    s.field.lfp_proxy = s.field.lfp_proxy.copy()
    s.field.lfp_proxy[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        fields.bandpower(s)


def test_fields_connectivity_rejects_nonfinite():
    w = np.eye(3)
    w[0, 1] = np.inf
    with pytest.raises(ValueError, match="finite"):
        fields.connectivity(w)


def test_fields_connectivity_labels_match_post_pre_convention():
    fig = fields.connectivity(np.eye(3))
    assert fig.axes[0].get_xlabel() == "Source neuron (pre-synaptic)"
    assert fig.axes[0].get_ylabel() == "Target neuron (post-synaptic)"


def test_fields_objective_report_accepts_array_history_and_preserves_inf():
    arr_hist = np.array([1.0, 0.5, np.inf, 0.2], dtype=float)
    fig = fields.objective_report({"score_history": arr_hist})
    ydata = np.asarray(fig.axes[0].lines[0].get_ydata(), dtype=float)
    assert np.isinf(ydata[2])
    finite = ydata[np.isfinite(ydata)]
    assert finite.size == 3
    assert not np.any(np.abs(finite) > 1e300)


def test_fields_objective_report_fallback_to_next_key():
    arr_hist = np.array([2.0, 1.0, 0.5], dtype=float)
    fig = fields.objective_report({"score_history": None, "objective_history": arr_hist})
    ydata = np.asarray(fig.axes[0].lines[0].get_ydata(), dtype=float)
    np.testing.assert_allclose(ydata, arr_hist)


def test_fields_spectrolaminar_labels_linear_psd_not_db():
    s = _make_signals()
    fig = fields.spectrolaminar(s)
    labels = " ".join(ax.get_ylabel() for ax in fig.axes)
    assert "dB-proxy" not in labels


def test_fields_spectrolaminar_rejects_nonfinite_csd():
    s = _make_signals()
    s.field.csd_proxy = s.field.csd_proxy.copy()
    s.field.csd_proxy[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        fields.spectrolaminar(s)


def test_fields_spectrolaminar_suite_dict_metadata_dt_ms():
    rng = np.random.default_rng(1)
    n_steps, n_contacts = 256, 3
    payload = {
        "spikes": (rng.random((n_steps, 4)) < 0.1).astype(float),
        "sources": rng.normal(size=(n_steps, 4)),
        "lfp_proxy": rng.normal(size=(n_steps, n_contacts)),
        "csd_proxy": rng.normal(size=(n_steps, n_contacts)),
        "time_ms": np.arange(n_steps, dtype=float) * 2.0,
        "metadata": {"dt_ms": 2.0},
    }
    fig = fields.spectrolaminar_suite(payload)
    # Nyquist at dt=2.0 ms is 250 Hz (df ~ 1.95 Hz), distinct from dt=0.1 ms (5000 Hz, df ~ 19.5 Hz).
    xdata = np.asarray(fig.axes[3].lines[0].get_xdata(), dtype=float)
    assert xdata.size > 20


def test_fields_spectrolaminar_suite_overflow_sum_and_empty_array():
    n_steps = 16
    huge = np.full((n_steps, 2), 1e307, dtype=float)
    assert not np.isfinite(np.sum(huge))
    payload = {
        "spikes": np.zeros((n_steps, 2), dtype=float),
        "sources": np.zeros((n_steps, 2), dtype=float),
        "lfp_proxy": huge,
        "csd_proxy": np.zeros((n_steps, 2), dtype=float),
        "time_ms": np.arange(n_steps, dtype=float),
        "metadata": {"dt_ms": 1.0},
    }
    fig = fields.spectrolaminar_suite(payload)
    assert len(fig.axes[1].images) == 1

    empty_payload = {
        "spikes": np.zeros((n_steps, 2), dtype=float),
        "sources": np.zeros((0, 2), dtype=float),
        "lfp_proxy": np.zeros((0, 2), dtype=float),
        "csd_proxy": np.zeros((0, 2), dtype=float),
        "time_ms": np.arange(n_steps, dtype=float),
        "metadata": {"dt_ms": 1.0},
    }
    fig_empty = fields.spectrolaminar_suite(empty_payload)
    assert len(fig_empty.axes[1].images) == 0
    assert len(fig_empty.axes[2].images) == 0
    assert "unavailable" in " ".join(t.get_text() for t in fig_empty.axes[1].texts).lower()


# ---------------------------------------------------------------------------
# traces.py
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad", _BAD_SCALARS)
def test_traces_rate_rejects_bad_dt_ms(bad):
    with pytest.raises(ValueError):
        traces.rate(np.zeros((20, 2)), dt_ms=bad, bin_ms=5.0)


@pytest.mark.parametrize("bad", _BAD_SCALARS)
def test_traces_rate_rejects_bad_bin_ms(bad):
    with pytest.raises(ValueError):
        traces.rate(np.zeros((20, 2)), dt_ms=1.0, bin_ms=bad)


def test_traces_csd_rejects_nonfinite_and_empty():
    bad = np.zeros((10, 2))
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        traces.csd(bad)
    with pytest.raises(ValueError, match="empty"):
        traces.csd(np.zeros((0, 2)))


def test_traces_stacked_all_nan_scale_stays_1():
    all_nan = np.full((20, 2), np.nan)
    fig = traces.lfp_traces(all_nan)
    assert len(fig.axes[0].lines) == 2
    fig2 = traces.csd_traces(all_nan)
    assert len(fig2.axes[0].lines) == 2
    fig3 = traces.eeg({"sources": all_nan, "time_ms": np.arange(20, dtype=float)}, n_channels=2)
    assert len(fig3.axes[0].lines) == 2
    fig4 = traces.meg({"sources": all_nan, "time_ms": np.arange(20, dtype=float)}, n_channels=2)
    assert len(fig4.axes[0].lines) == 2


def test_traces_emm_dict_field_and_nan_safe_norm():
    payload = {
        "spikes": np.zeros((10, 2)),
        "sources": np.ones((10, 2)),
        "field": {"lfp_proxy": np.full((10, 2), 2.0)},
        "time_ms": np.arange(10, dtype=float),
    }
    fig = traces.emm(payload)
    ydata = np.asarray(fig.axes[0].lines[0].get_ydata(), dtype=float)
    np.testing.assert_allclose(ydata, np.ones(10))

    nan_payload = {
        "spikes": np.full((10, 2), np.nan),
        "sources": np.full((10, 2), np.nan),
        "time_ms": np.arange(10, dtype=float),
    }
    fig_nan = traces.emm(nan_payload)
    assert len(fig_nan.axes[0].lines) == 1


def test_traces_summary_distinct_lfp_messages():
    base = {"spikes": np.zeros((10, 2)), "time_ms": np.arange(10, dtype=float)}

    fig_missing = traces.summary(base)
    txt_missing = " ".join(t.get_text() for t in fig_missing.axes[1].texts).lower()
    assert "not available" in txt_missing

    fig_nan = traces.summary({**base, "lfp_proxy": np.full((10, 2), np.nan)})
    txt_nan = " ".join(t.get_text() for t in fig_nan.axes[1].texts).lower()
    assert "non-finite" in txt_nan

    fig_badshape = traces.summary({**base, "lfp_proxy": np.zeros((10,))})
    txt_badshape = " ".join(t.get_text() for t in fig_badshape.axes[1].texts).lower()
    assert "shape" in txt_badshape or "empty" in txt_badshape


# ---------------------------------------------------------------------------
# core.py
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad", _BAD_SCALARS)
def test_core_binned_rate_rejects_bad_dt_and_bin(bad):
    with pytest.raises(ValueError):
        core.binned_population_rate_hz(np.zeros((10, 2)), dt_ms=bad, bin_ms=5.0)
    with pytest.raises(ValueError):
        core.binned_population_rate_hz(np.zeros((10, 2)), dt_ms=1.0, bin_ms=bad)


def test_core_binned_rate_empty_short_and_dtype():
    c, r = core.binned_population_rate_hz(np.zeros((0, 2), dtype=np.float32), 1.0, 5.0)
    assert c.size == 0 and r.size == 0 and r.dtype == np.float32

    c_short, r_short = core.binned_population_rate_hz(np.ones((4, 2), dtype=np.float32), 1.0, 10.0)
    assert c_short.dtype == np.float32 and r_short.dtype == np.float32
    np.testing.assert_allclose(c_short, [2.0])
    np.testing.assert_allclose(r_short, [1000.0])


@pytest.mark.parametrize("bad", _BAD_SCALARS)
def test_core_welch_psd_rejects_bad_fs(bad):
    with pytest.raises(ValueError):
        core.welch_psd(np.ones(16), fs_hz=bad)


@pytest.mark.parametrize("bad_seg", [True, False, np.bool_(True), 0, -4, 4.5, 1 + 2j, b"8"])
def test_core_welch_psd_rejects_bad_nperseg(bad_seg):
    with pytest.raises(ValueError):
        core.welch_psd(np.ones(16), fs_hz=100.0, nperseg=bad_seg)


def test_core_welch_psd_rejects_0d_and_bad_freq_max():
    with pytest.raises(ValueError):
        core.welch_psd(np.array(1.0), fs_hz=100.0)
    with pytest.raises(ValueError):
        core.welch_psd(np.ones(16), fs_hz=100.0, freq_max_hz=-1.0)
    with pytest.raises(ValueError):
        core.welch_psd(np.ones(16), fs_hz=100.0, freq_max_hz=True)


def test_core_inband_power_mean_preserves_dtype_and_validates():
    pxx = np.ones((5, 3), dtype=np.float32)
    freqs = np.array([0.0, 10.0, 20.0, 30.0, 40.0], dtype=np.float32)
    empty_band = core.inband_power_mean(pxx, freqs, 100.0, 200.0)
    assert empty_band.dtype == np.float32
    assert empty_band.shape == (3,)

    empty_1d = core.inband_power_mean(pxx[:, 0], freqs, 100.0, 200.0)
    assert empty_1d.dtype == np.float32

    with pytest.raises(ValueError):
        core.inband_power_mean(pxx, freqs, 50.0, 10.0)
    with pytest.raises(ValueError):
        core.inband_power_mean(pxx, freqs[:3], 10.0, 20.0)
    with pytest.raises(ValueError):
        core.inband_power_mean(pxx, freqs.reshape(5, 1), 10.0, 20.0)


# ---------------------------------------------------------------------------
# spectra.py
# ---------------------------------------------------------------------------
def test_spectra_plot_spectrogram_profiles_validates_time_steps():
    with pytest.raises(ValueError):
        spectra.plot_spectrogram_profiles(np.ones(16), np.array([0.0]))
    with pytest.raises(ValueError):
        spectra.plot_spectrogram_profiles(np.ones(16), np.zeros(16))


@pytest.mark.parametrize("bad", _BAD_SCALARS)
def test_spectra_psd_and_spectrogram_reject_bad_dt_ms(bad):
    x = np.sin(np.linspace(0, 10, 64))
    with pytest.raises(ValueError):
        spectra.psd(x, dt_ms=bad)
    with pytest.raises(ValueError):
        spectra.spectrogram(x, dt_ms=bad)


def test_spectra_psd_labels_linear_not_db():
    fig = spectra.psd(np.sin(np.linspace(0, 10, 256)), dt_ms=1.0)
    assert "dB-proxy" not in fig.axes[0].get_ylabel()


def test_spectra_spectrogram_rejects_empty_and_single_sample():
    with pytest.raises(ValueError):
        spectra.spectrogram(np.zeros((0,)), dt_ms=1.0)
    with pytest.raises(ValueError):
        spectra.spectrogram(np.zeros((1,)), dt_ms=1.0)


def test_spectra_windowed_band_power_handles_str_colors():
    fig = spectra.windowed_band_power(
        ["base", "post"],
        {"alpha": [1.0, 2.0], "gamma": [0.5, 1.5]},
        colors="steelblue",
    )
    assert len(fig.axes) == 2


# ---------------------------------------------------------------------------
# hdp_diagnostics.py
# ---------------------------------------------------------------------------
def test_hdp_voltage_trace_computes_actual_rate():
    t = np.linspace(0.0, 500.0, 501)
    v = np.full_like(t, -65.0)
    s = np.zeros_like(t)
    s[[100, 200, 300, 400]] = 1.0
    fig = hdp_diagnostics.voltage_trace_with_spikes_by_celltype(
        t,
        {"E": v},
        {"E": s},
        {"E": {"drive": 1.0, "noise": 0.1, "spike_count": 4}},
    )
    title = fig.axes[0].get_title()
    assert "8.0 Hz" in title
    assert "5.0 Hz" not in title


def test_hdp_stacked_lfp_handles_all_nan():
    fig = hdp_diagnostics.lfp_traces_stacked_by_depth(
        np.arange(10, dtype=float),
        np.full((10, 2), np.nan),
        np.array([0.1, 0.9]),
    )
    assert len(fig.axes[0].lines) == 2


# ---------------------------------------------------------------------------
# raster_arrays.py
# ---------------------------------------------------------------------------
def test_raster_arrays_validates_time_ms():
    with pytest.raises(ValueError):
        raster_arrays.raster_from_arrays(np.array([1.0]), np.array([0]), np.array([]))
    with pytest.raises(ValueError):
        raster_arrays.raster_from_arrays(np.array([1.0]), np.array([0]), np.array([0.0, np.nan]))
    fig = raster_arrays.raster_from_arrays(np.array([1.0]), np.array([0]), [0.0, 10.0])
    assert fig.axes[0].get_xlim() == (0.0, 10.0)


# ---------------------------------------------------------------------------
# evidence_manifest.py
# ---------------------------------------------------------------------------
def test_evidence_manifest_outside_repo_and_reserved_keys(tmp_path, monkeypatch):
    fake_repo = tmp_path / "repo"
    fake_repo.mkdir()
    outside = tmp_path / "outside_fig.png"
    outside.write_bytes(b"png")
    (fake_repo / "src.txt").write_text("ok", encoding="utf-8")
    monkeypatch.setattr(evidence_manifest, "repo_root", lambda: fake_repo)

    manifest = evidence_manifest.save_figure_manifest(
        figure_id="f1",
        title="t1",
        output_path=outside,
        source_files=["src.txt"],
        extra={"custom_note": "ok"},
    )
    assert manifest["output_path"] == str(outside.resolve())
    assert manifest["custom_note"] == "ok"

    for key in (
        "sha256",
        "truth_gates",
        "physical_amplitude_calibrated",
        "schema_version",
        "repo_sha",
        "output_path",
    ):
        with pytest.raises(ValueError, match="reserved"):
            evidence_manifest.save_figure_manifest(
                figure_id="f1",
                title="t1",
                output_path=outside,
                source_files=["src.txt"],
                extra={key: "tampered"},
            )


def test_evidence_manifest_jaxfne_version_reads_project_table(tmp_path, monkeypatch):
    import sys

    (tmp_path / "pyproject.toml").write_text(
        '[tool.other]\nversion = "9.9.9"\n\n[project]\nname = "jaxfne"\nversion = "1.2.3"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(evidence_manifest, "repo_root", lambda: tmp_path)
    monkeypatch.setitem(sys.modules, "jaxfne", None)

    import importlib.metadata as importlib_metadata

    monkeypatch.setattr(
        importlib_metadata,
        "version",
        lambda name: (_ for _ in ()).throw(importlib_metadata.PackageNotFoundError(name)),
    )
    assert evidence_manifest.jaxfne_version() == "1.2.3"


# --- vis_remaining_fixes ---
# Regression tests for bugs in the 13 remaining jaxfne/vis modules.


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


# --- visualize_guards ---
# Focused guard tests for ``jaxfne.vis.visualize``.
#
# Covers binning/dt consistency, state-trace axes and keys, finite filtering,
# large-N downsampling, Plotly fallback semantics, honest axis labels,
# metadata lookup, and bundle validation/cleanup.
import builtins
import importlib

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
