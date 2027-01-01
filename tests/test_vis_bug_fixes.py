"""Regression tests for visualization validation, layout, and manifest integrity."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pytest

from jaxfne.vis import canonical, core, evidence_manifest, fields, hdp_diagnostics, raster_arrays, spectra, traces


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
