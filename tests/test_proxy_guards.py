"""Guard and numerical-contract tests for jaxfne.fields.proxy."""

from __future__ import annotations

from contextlib import contextmanager

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import signal as scipy_signal

from jaxfne.fields.probes import CanonicalSource
from jaxfne.fields.proxy import (
    LinearReadout,
    cable_filter_report,
    cable_filter_sources,
    cable_filter_tau,
    construct_source_tensor,
    cross_area_coherence,
    csd_tensor,
    exponential_synaptic_trace,
    filtered_spike_source,
    make_laminar_connectivity,
    population_rate,
    project_laminar_sources,
    project_model_sources,
    spectrolaminar_bandpower,
    spectrolaminar_psd,
    spectrolaminar_readout,
    spectrolaminar_similarity,
    synaptic_current,
    validate_source_field_status,
)
from jaxfne.vis import core as vis_core


@contextmanager
def _x64_enabled():
    prev = bool(jax.config.read("jax_enable_x64"))
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", prev)


class _StubModel:
    def __init__(self, positions, column_height_mm=None):
        self.params = {"positions": positions}
        if column_height_mm is not None:
            self.params["column_height_mm"] = column_height_mm


# ============================================================================
# spectrolaminar_psd fallback scaling and dt_ms validation
# ============================================================================


@pytest.mark.parametrize("n_samples", [512, 513])
def test_spectrolaminar_psd_fallback_matches_one_sided_density(monkeypatch, n_samples):
    """Fallback periodogram must match one-sided density scaling (unit^2 / Hz)."""

    def _fail_welch(x, fs_hz, *, nperseg=256, freq_max_hz=None):
        raise ValueError("forced fallback")

    monkeypatch.setattr(vis_core, "welch_psd", _fail_welch)
    dt_ms = 0.5
    fs = 1000.0 / dt_ms
    t = np.arange(n_samples) * (dt_ms / 1000.0)
    rng = np.random.default_rng(7)
    x = (np.sin(2.0 * np.pi * 40.0 * t) + 0.25 * rng.standard_normal(n_samples)).astype(np.float32)

    freqs, psd = spectrolaminar_psd(x, dt_ms=dt_ms, n_freqs=64, freq_min=5.0, freq_max=150.0)
    ref_f, ref_pxx = scipy_signal.periodogram(
        x, fs=fs, window="boxcar", detrend="constant", scaling="density"
    )
    expected = np.interp(np.asarray(freqs, dtype=np.float64), ref_f, ref_pxx)
    np.testing.assert_allclose(np.asarray(psd[:, 0]), expected, rtol=1e-4, atol=1e-7)


@pytest.mark.parametrize("bad_dt", [0.0, -0.5, float("nan"), float("inf"), True])
def test_spectrolaminar_psd_rejects_invalid_dt_ms(bad_dt):
    sig = np.ones((64, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="dt_ms"):
        spectrolaminar_psd(sig, dt_ms=bad_dt)


# ============================================================================
# spectrolaminar_readout subsampling order and n_contacts validation
# ============================================================================


def test_spectrolaminar_readout_preserves_depth_order_and_spans_range():
    """Subsampled contacts must stay ordered by depth and span shallow to deep."""
    depths = np.array([0.9, -0.6, 0.3, -0.2, 0.7, -0.9, 0.1, 0.5, -0.4, 0.8])
    n = len(depths)
    rng = np.random.default_rng(11)
    sig = rng.standard_normal((400, n)).astype(np.float32)
    neurons = {"area": ["V1"] * n, "pos_from_l4": depths}

    readout = spectrolaminar_readout(sig, neurons, area="V1", n_contacts=4, dt_ms=0.5)
    pos = np.asarray(readout["pos_from_l4"])
    assert pos.shape == (4,)
    assert np.all(np.diff(pos) >= 0.0), f"expected depth-ordered contacts, got {pos}"
    assert float(pos[0]) == pytest.approx(float(depths.min()))
    assert float(pos[-1]) == pytest.approx(float(depths.max()))


@pytest.mark.parametrize("bad_contacts", [0, -2, False, 2.5])
def test_spectrolaminar_readout_rejects_invalid_n_contacts(bad_contacts):
    sig = np.ones((100, 6), dtype=np.float32)
    neurons = {"area": ["V1"] * 6, "pos_from_l4": np.linspace(-0.5, 0.5, 6)}
    with pytest.raises(ValueError, match="n_contacts"):
        spectrolaminar_readout(sig, neurons, area="V1", n_contacts=bad_contacts)


# ============================================================================
# JIT tracer handling for CanonicalSource, width, and column_height_mm
# ============================================================================


def test_project_laminar_sources_jit_with_traced_width_and_column_height():
    sources = jnp.ones((16, 4), dtype=jnp.float32)
    positions = jnp.array(
        [[0.0, 0.0, 0.2], [0.0, 0.0, 0.5], [0.0, 0.0, 0.8], [0.0, 0.0, 1.0]],
        dtype=jnp.float32,
    )

    fn = jax.jit(
        lambda s, p, w, h: project_laminar_sources(
            s, p, n_contacts=6, width=w, column_height_mm=h
        )
    )
    out = fn(sources, positions, jnp.float32(0.15), jnp.float32(2.0))
    assert out.lfp_proxy.shape == (16, 6)
    assert out.diagnostics == {}
    assert bool(jnp.all(jnp.isfinite(out.lfp_proxy)))


def test_project_model_sources_jit_with_canonical_source_and_traced_width():
    positions = jnp.array(
        [[0.0, 0.0, 0.1], [0.0, 0.0, 0.4], [0.0, 0.0, 0.7], [0.0, 0.0, 0.9]],
        dtype=jnp.float32,
    )
    model = _StubModel(positions, column_height_mm=2.0)

    def _run(src, w):
        q = CanonicalSource(data=src, representation="relative", source_mode="test")
        return project_model_sources(model, q, n_contacts=5, width=w)

    out = jax.jit(_run)(jnp.ones((12, 4), dtype=jnp.float32), jnp.float32(0.12))
    assert out.lfp_proxy.shape == (12, 5)
    assert out.diagnostics == {}
    assert bool(jnp.all(jnp.isfinite(out.lfp_proxy)))


# ============================================================================
# cable_filter_sources validation
# ============================================================================


@pytest.mark.parametrize("bad_order", [True, False, 0, -1, 1.5, 2.0, float("nan")])
def test_cable_filter_sources_rejects_invalid_order(bad_order):
    sources = jnp.ones((16, 3), dtype=jnp.float32)
    tau_s = jnp.full((3,), 0.002, dtype=jnp.float32)
    with pytest.raises(ValueError, match="order"):
        cable_filter_sources(sources, tau_s, dt_ms=0.5, order=bad_order)


@pytest.mark.parametrize("bad_tau", [0.0, -0.001, float("nan"), float("inf")])
def test_cable_filter_sources_rejects_nonpositive_or_nonfinite_tau(bad_tau):
    sources = jnp.ones((16, 2), dtype=jnp.float32)
    tau_s = jnp.array([0.002, bad_tau], dtype=jnp.float32)
    with pytest.raises(ValueError, match="tau_s"):
        cable_filter_sources(sources, tau_s, dt_ms=0.5)


@pytest.mark.parametrize("bad_dt", [0.0, -0.5, float("nan"), float("inf"), True])
def test_cable_filter_sources_rejects_invalid_dt_ms(bad_dt):
    sources = jnp.ones((16, 2), dtype=jnp.float32)
    tau_s = jnp.full((2,), 0.002, dtype=jnp.float32)
    with pytest.raises(ValueError, match="dt_ms"):
        cable_filter_sources(sources, tau_s, dt_ms=bad_dt)


# ============================================================================
# csd_tensor ndim, dtype promotion, and dz validation
# ============================================================================


def test_csd_tensor_supports_1d_and_3d_and_promotes_integers():
    quad_1d = jnp.arange(6, dtype=jnp.int32) ** 2
    csd_1d = csd_tensor(quad_1d, dz=0.5)
    assert csd_1d.shape == (6,)
    assert jnp.issubdtype(csd_1d.dtype, jnp.floating)
    # Interior d^2(k^2)/dk^2 = 2 -> -(2)/dz^2 = -8
    np.testing.assert_allclose(np.asarray(csd_1d[1:-1]), -8.0, rtol=1e-5)

    phi_3d = jnp.broadcast_to(quad_1d.astype(jnp.float32), (2, 4, 6))
    csd_3d = csd_tensor(phi_3d, dz=0.5)
    assert csd_3d.shape == (2, 4, 6)
    np.testing.assert_allclose(np.asarray(csd_3d[..., 1:-1]), -8.0, rtol=1e-5)


def test_csd_tensor_rejects_scalar_input():
    with pytest.raises(ValueError, match="at least 1 dimension"):
        csd_tensor(jnp.float32(1.0), dz=0.1)


@pytest.mark.parametrize("bad_dz", [0.0, float("nan"), float("inf"), True])
def test_csd_tensor_rejects_invalid_dz(bad_dz):
    phi = jnp.ones((4, 5), dtype=jnp.float32)
    with pytest.raises(ValueError, match="dz"):
        csd_tensor(phi, dz=bad_dz)


# ============================================================================
# project_laminar_sources input validation
# ============================================================================


def test_project_laminar_sources_validates_shapes_and_scalars():
    sources = jnp.ones((10, 4), dtype=jnp.float32)
    positions = jnp.zeros((4, 3), dtype=jnp.float32)

    with pytest.raises(ValueError, match=r"\(N, 3\)"):
        project_laminar_sources(sources, jnp.zeros((4, 2), dtype=jnp.float32))
    with pytest.raises(ValueError, match=r"\(T, N\)"):
        project_laminar_sources(jnp.ones((4,), dtype=jnp.float32), positions)
    with pytest.raises(ValueError, match=r"\(T, N\)"):
        project_laminar_sources(jnp.ones((10, 3), dtype=jnp.float32), positions)
    for bad_contacts in (0, -1, False, 1.5):
        with pytest.raises(ValueError, match="n_contacts"):
            project_laminar_sources(sources, positions, n_contacts=bad_contacts)
    for bad_width in (0.0, -0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="width"):
            project_laminar_sources(sources, positions, width=bad_width)
    for bad_h in (0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="column_height_mm"):
            project_laminar_sources(sources, positions, column_height_mm=bad_h)


# ============================================================================
# dtype propagation under x64 and exponential_synaptic_trace tau validation
# ============================================================================


@pytest.mark.parametrize("bad_tau", [0.0, -1.0, float("nan"), float("inf"), True])
def test_exponential_synaptic_trace_rejects_invalid_tau_ms(bad_tau):
    spikes = jnp.ones((16, 2), dtype=jnp.float32)
    with pytest.raises(ValueError, match="tau_ms"):
        exponential_synaptic_trace(spikes, tau_ms=bad_tau, dt_ms=0.5)


def test_proxy_helpers_preserve_float64_under_x64_and_float32_otherwise():
    with _x64_enabled():
        spikes64 = jnp.ones((64, 3), dtype=jnp.float64)
        w64 = jnp.eye(3, dtype=jnp.float64)
        trace64 = exponential_synaptic_trace(spikes64, tau_ms=5.0, dt_ms=0.5)
        assert trace64.dtype == jnp.float64
        curr64 = synaptic_current(spikes64, w64, tau_ms=5.0, dt_ms=0.5)
        assert curr64.dtype == jnp.float64
        src64, _ = filtered_spike_source(
            spikes64, {"cell_type": ["E", "PV", "E"]}, tau_ms=5.0, dt_ms=0.5
        )
        assert src64.dtype == jnp.float64

        spikes32 = jnp.ones((64, 3), dtype=jnp.float32)
        assert exponential_synaptic_trace(spikes32, tau_ms=5.0, dt_ms=0.5).dtype == jnp.float32

        sig64 = np.random.default_rng(0).standard_normal((256, 2)).astype(np.float64)
        freqs64, psd64 = spectrolaminar_psd(sig64, dt_ms=0.5, n_freqs=32)
        assert freqs64.dtype == jnp.float64
        assert psd64.dtype == jnp.float64
        bp64 = spectrolaminar_bandpower(psd64, freqs64)
        assert bp64["alpha_beta"].dtype == jnp.float64

        ro64 = spectrolaminar_readout(
            sig64,
            {"area": ["V1", "V1"], "pos_from_l4": np.array([-0.2, 0.2], dtype=np.float64)},
            area="V1",
            n_freqs=32,
            dt_ms=0.5,
        )
        assert ro64["freq_hz"].dtype == np.float64
        assert ro64["relative_power"].dtype == np.float64
        assert ro64["alpha_beta"].dtype == np.float64
        assert ro64["gamma"].dtype == np.float64

        tau64 = cable_filter_tau(["E", "PV"], jnp.array([0.2, 0.8], dtype=jnp.float64))
        assert tau64.dtype == jnp.float64


# ============================================================================
# cross_area_coherence 1D and frequency bound validation
# ============================================================================


def test_cross_area_coherence_rejects_non_1d_and_bad_freq_args():
    rng = np.random.default_rng(5)
    x = rng.standard_normal(320)
    y = rng.standard_normal(320)

    with pytest.raises(ValueError, match="1D"):
        cross_area_coherence(x.reshape(16, 20), y.reshape(16, 20), dt_ms=0.5)
    with pytest.raises(ValueError, match="1D"):
        cross_area_coherence(x.reshape(1, -1), y, dt_ms=0.5)
    for bad_n_freqs in (0, -4, False, 10.5):
        with pytest.raises(ValueError, match="n_freqs"):
            cross_area_coherence(x, y, dt_ms=0.5, n_freqs=bad_n_freqs)
    # dt_ms=0.5 -> fs=2000 Hz, Nyquist=1000 Hz
    for fmin, fmax in (
        (-1.0, 50.0),
        (50.0, 50.0),
        (80.0, 50.0),
        (1.0, 1001.0),
        (float("nan"), 50.0),
        (1.0, float("inf")),
    ):
        with pytest.raises(ValueError, match="freq"):
            cross_area_coherence(x, y, dt_ms=0.5, freq_min=fmin, freq_max=fmax)


# ============================================================================
# construct_source_tensor dtype promotion, shape check, and spike_proxy report
# ============================================================================


@pytest.mark.parametrize("dtype", [jnp.int32, jnp.bool_])
def test_construct_source_tensor_promotes_int_and_bool_before_scale(dtype):
    arr = jnp.array([[1, 0], [1, 1]], dtype=dtype)
    src_a, _ = construct_source_tensor(
        mode="total_membrane_current_proxy",
        total_membrane_current=arr,
        scale=0.5,
    )
    assert src_a.dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(src_a), [[0.5, 0.0], [0.5, 0.5]])

    src_b, _ = construct_source_tensor(
        mode="decomposed_cap_ion_plus_synaptic_proxy",
        decomposed_cap_ion=arr,
        synaptic_current=arr,
        scale=0.25,
    )
    assert src_b.dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(src_b), [[0.5, 0.0], [0.5, 0.5]])

    src_s, rep_s = construct_source_tensor(
        mode="spike_proxy",
        spike_proxy=arr,
        scale=0.5,
    )
    assert src_s.dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(src_s), [[0.5, 0.0], [0.5, 0.5]])
    assert rep_s["double_count_evidence"]["synaptic_term"] == "not_applicable_spike_proxy"


def test_construct_source_tensor_rejects_decomposed_shape_mismatch():
    cap_ion = jnp.ones((4, 3), dtype=jnp.float32)
    syn = jnp.ones((1, 3), dtype=jnp.float32)
    with pytest.raises(ValueError, match="shape"):
        construct_source_tensor(
            mode="decomposed_cap_ion_plus_synaptic_proxy",
            decomposed_cap_ion=cap_ion,
            synaptic_current=syn,
        )


# ============================================================================
# cable_filter_sources tau_s rank check and cable_filter_report edge cases
# ============================================================================


@pytest.mark.parametrize("bad_tau_shape", [(), (3, 1), (1, 3)])
def test_cable_filter_sources_rejects_non_1d_tau_s(bad_tau_shape):
    sources = jnp.ones((8, 3), dtype=jnp.float32)
    tau_s = jnp.full(bad_tau_shape, 0.002, dtype=jnp.float32)
    with pytest.raises(ValueError, match="1D"):
        cable_filter_sources(sources, tau_s, dt_ms=0.5)


def test_cable_filter_report_handles_empty_and_nonpositive_and_overflow():
    empty_rep = cable_filter_report(jnp.array([], dtype=jnp.float32))
    assert empty_rep["tau_s_mean"] is None
    assert empty_rep["tau_s_min"] is None
    assert empty_rep["tau_s_max"] is None
    assert empty_rep["cutoff_hz_mean"] is None

    zero_rep = cable_filter_report(jnp.array([0.0, 0.01], dtype=jnp.float32))
    assert zero_rep["cutoff_hz_mean"] is None

    neg_rep = cable_filter_report(jnp.array([-0.01, 0.01], dtype=jnp.float32))
    assert neg_rep["cutoff_hz_mean"] is None

    tiny_rep = cable_filter_report(np.array([1e-320], dtype=np.float64))
    assert tiny_rep["cutoff_hz_mean"] is None


# ============================================================================
# filtered_spike_source rank and cell_type length checks
# ============================================================================


def test_filtered_spike_source_validates_spikes_ndim_and_cell_types():
    with pytest.raises(ValueError, match="2D"):
        filtered_spike_source(jnp.ones((8,), dtype=jnp.float32), {"cell_type": ["E"]})
    with pytest.raises(ValueError, match="cell_type"):
        filtered_spike_source(jnp.ones((8, 3), dtype=jnp.float32), {"cell_type": ["E", "PV"]})


# ============================================================================
# population_rate rejects bool and np.bool_ dt_ms
# ============================================================================


@pytest.mark.parametrize("bad_dt", [True, np.bool_(True), False, np.bool_(False)])
def test_population_rate_rejects_bool_dt_ms(bad_dt):
    spikes = jnp.ones((10, 2), dtype=jnp.float32)
    with pytest.raises(ValueError, match="dt_ms"):
        population_rate(spikes, dt_ms=bad_dt)


# ============================================================================
# LinearReadout __post_init__ validates W.ndim == 2
# ============================================================================


@pytest.mark.parametrize("bad_w_shape", [(4,), (2, 3, 4)])
def test_linear_readout_rejects_non_2d_weights(bad_w_shape):
    with pytest.raises(ValueError, match="2D"):
        LinearReadout(name="bad", W=jnp.ones(bad_w_shape, dtype=jnp.float32))


# ============================================================================
# spectrolaminar_similarity empty gamma and mismatched correlation lengths
# ============================================================================


def test_spectrolaminar_similarity_handles_empty_gamma_and_mismatched_lengths():
    ro_empty_gamma = {"alpha_beta": np.array([0.8, 0.2]), "gamma": np.array([])}
    assert spectrolaminar_similarity(ro_empty_gamma) == 50.0

    ro_ok = {"alpha_beta": np.array([0.8, 0.2]), "gamma": np.array([0.2, 0.8])}
    assert spectrolaminar_similarity(ro_ok, np.array([0.8, 0.2]), np.array([])) == 50.0

    ro_mismatch = {"alpha_beta": np.array([0.8, 0.5, 0.2]), "gamma": np.array([0.2, 0.8])}
    score = spectrolaminar_similarity(ro_mismatch)
    assert np.isfinite(score)
    assert 0.0 <= score <= 100.0


# ============================================================================
# validate_source_field_status negated calibration strings
# ============================================================================


@pytest.mark.parametrize(
    "status,expected",
    [
        ("not_calibrated", False),
        ("non_calibrated", False),
        ("not-calibrated", False),
        ("non calibrated", False),
        ("un_calibrated", False),
        ("uncalibrated_izhikevich_native_current", False),
        ("calibrated_and_uncalibrated", False),
        ("recalibrated", False),
        ("calibrated", True),
        ("calibrated_empirical", True),
    ],
)
def test_validate_source_field_status_calibration_tokens(status, expected):
    report = validate_source_field_status(
        None,
        cfg_metadata={"source_calibration_status": status},
    )
    assert report["is_calibrated"] is expected


# ============================================================================
# make_laminar_connectivity local_decay_m and empty-area exclusions
# ============================================================================


@pytest.mark.parametrize("bad_decay", [0.0, -0.001, float("nan"), float("inf"), True])
def test_make_laminar_connectivity_rejects_invalid_local_decay_m(bad_decay):
    import pandas as pd

    neurons = pd.DataFrame(
        {"area": ["V1", "V1"], "layer": ["L2", "L4"], "cell_type": ["E", "E"]}
    )
    pos = np.zeros((2, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="local_decay_m"):
        make_laminar_connectivity(neurons, pos, local_decay_m=bad_decay)


def test_make_laminar_connectivity_excludes_empty_area_from_ff_fb():
    import pandas as pd

    # Empty-area neuron L2 E -> V2 (rank 1) L4 E would have delta=1 if "" got rank 0.
    # Also V2 (rank 1) L2 E -> empty-area L5 E would have delta=-1 (FB) if "" got rank 0.
    neurons = pd.DataFrame(
        {
            "area": ["", "V1", "V2"],
            "layer": ["L2", "L4", "L4"],
            "cell_type": ["E", "E", "E"],
        }
    )
    pos = np.zeros((3, 3), dtype=np.float32)
    out = make_laminar_connectivity(
        neurons, pos, seed=0, p_feedforward=1.0, p_feedback=1.0, p_local_e=0.0
    )
    W = np.asarray(out["W"])
    assert np.all(W[:, 0] == 0.0)
    assert np.all(W[0, :] == 0.0)

    neurons_fb = pd.DataFrame(
        {
            "area": ["", "V1", "V2"],
            "layer": ["L5", "L4", "L2"],
            "cell_type": ["E", "E", "E"],
        }
    )
    out_fb = make_laminar_connectivity(
        neurons_fb, pos, seed=0, p_feedforward=1.0, p_feedback=1.0, p_local_e=0.0
    )
    W_fb = np.asarray(out_fb["W"])
    assert np.all(W_fb[0, :] == 0.0)
    assert np.all(W_fb[:, 0] == 0.0)


# ============================================================================
# csd_tensor rejects complex inputs
# ============================================================================


@pytest.mark.parametrize("cdtype", [jnp.complex64])
def test_csd_tensor_rejects_complex_input(cdtype):
    phi = jnp.array([[1.0 + 2.0j, 2.0 + 1.0j, 3.0 + 0.0j, 4.0 - 1.0j]], dtype=cdtype)
    with pytest.raises(ValueError, match="complex"):
        csd_tensor(phi, dz=0.5)
