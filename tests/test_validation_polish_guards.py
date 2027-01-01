"""Regression tests for validation and edge-case guards across fields, optim, vis, and helpers."""

from __future__ import annotations

import importlib
import math

import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne import connectivity as conn_mod
from jaxfne import neuronal_tensor as nt
from jaxfne.fields import ephaptic, proxy
from jaxfne.tutorial_utils import (
    build_laminar_column,
    make_laminar_column_config,
    make_stimulus,
    simulate_laminar_trials,
)
from jaxfne.vis import exporters, spectra, traces

kernel_lfp = importlib.import_module("jaxfne.fields.kernel_lfp")


# ---------------------------------------------------------------------------
# 2. kernel_lfp: _positive routes through _finite_real; ElectrodeProbe.tip_um
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [True, np.bool_(True), "2.0", 1 + 0j, np.array([1.0]), 10**400, 0.0, -1.0, float("nan"), float("inf")])
def test_kernel_lfp_positive_rejects_bad_scalars(bad) -> None:
    with pytest.raises(ValueError):
        kernel_lfp._positive("x", bad)


@pytest.mark.parametrize("bad_tip", [np.array(1.0), np.ones((3, 1))])
def test_electrode_probe_rejects_non_1d_tip_um(bad_tip) -> None:
    pos = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    with pytest.raises(ValueError, match="tip_um"):
        kernel_lfp.ElectrodeProbe(name="p", positions_um=pos, tip_um=bad_tip)


# ---------------------------------------------------------------------------
# 3. ephaptic: plane_weights rejects string/object/bool/complex array dtypes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_weights",
    [
        np.array([["1.0", "-1.0"]]),
        np.array([[b"1.0", b"-1.0"]]),
        np.array([[1.0, -1.0]], dtype=object),
        np.array([[True, False]]),
        np.array([[1.0 + 0j, -1.0 + 0j]]),
    ],
)
def test_kirchhoff_rejects_disallowed_plane_weights_dtypes(bad_weights) -> None:
    with pytest.raises(ValueError, match="plane_weights"):
        ephaptic.kirchhoff_planar_source_matrix(bad_weights)


# ---------------------------------------------------------------------------
# 4. proxy: exponential_synaptic_trace tau_ms and teaching_control dt_ms
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_tau", [True, np.bool_(True), "1.0", 1 + 0j, np.array([1.0]), 10**400, 0.0, -1.0, float("nan"), float("inf")])
def test_exponential_synaptic_trace_rejects_bad_tau_ms(bad_tau) -> None:
    spikes = jnp.zeros((4, 2), dtype=jnp.float32)
    with pytest.raises(ValueError, match="tau_ms"):
        proxy.exponential_synaptic_trace(spikes, tau_ms=bad_tau, dt_ms=0.5)


@pytest.mark.parametrize("bad_dt", [True, np.bool_(True), "0.5", 1 + 0j, np.array([0.5]), 10**400, 0.0, -0.5, float("nan"), float("inf")])
def test_teaching_control_resonance_source_rejects_bad_dt_ms(bad_dt) -> None:
    neurons = {"area": ["V1", "V1"], "layer": ["L23", "L5"]}
    with pytest.raises(ValueError, match="dt_ms"):
        proxy.teaching_control_spectrolaminar_resonance_source(neurons, n_steps=4, dt_ms=bad_dt)


# ---------------------------------------------------------------------------
# 5. optax_loops: overflow-safe midpoint 0.5 * lows + 0.5 * highs
# ---------------------------------------------------------------------------


def test_optax_loops_midpoint_formula_is_overflow_safe() -> None:
    lows = jnp.asarray([2e38], dtype=jnp.float32)
    highs = jnp.asarray([3e38], dtype=jnp.float32)
    naive = 0.5 * (lows + highs)
    safe = 0.5 * lows + 0.5 * highs
    assert not math.isfinite(float(naive[0]))
    assert math.isfinite(float(safe[0]))
    assert float(safe[0]) == pytest.approx(2.5e38, rel=1e-5)

    # Opposite-sign extremes overflow highs - lows, while 0.5 * lows + 0.5 * highs stays finite.
    neg_low = jnp.asarray([-3e38], dtype=jnp.float32)
    pos_high = jnp.asarray([3e38], dtype=jnp.float32)
    diff_form = neg_low + 0.5 * (pos_high - neg_low)
    split_form = 0.5 * neg_low + 0.5 * pos_high
    assert not math.isfinite(float(diff_form[0]))
    assert math.isfinite(float(split_form[0]))
    assert float(split_form[0]) == 0.0

    # Guard that optax_loops.py uses the overflow-safe split midpoint formula.
    import inspect
    from jaxfne.optim import optax_loops

    src = inspect.getsource(optax_loops)
    assert "0.5 * (lows + highs)" not in src
    assert "0.5 * lows + 0.5 * highs" in src


# ---------------------------------------------------------------------------
# 6. connectivity: _validate_multinomial_in_degree OverflowError -> ValueError
# ---------------------------------------------------------------------------


def test_validate_multinomial_in_degree_overflow_raises_value_error() -> None:
    with pytest.raises(ValueError, match="in_degree"):
        conn_mod._validate_multinomial_in_degree("conn", 10**400)


# ---------------------------------------------------------------------------
# 7. neuronal_tensor: _wire_connection rejects non-finite reversal_mV
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_rev", [float("nan"), float("inf"), float("-inf")])
def test_wire_connection_rejects_non_finite_reversal_mV(bad_rev) -> None:
    import jaxfne as jtfne

    conn = nt.AreaConnection(
        source_area="V1",
        target_area="V1",
        source_layer="L4",
        target_layer="L4",
        source_neuron_type="E",
        target_neuron_type="E",
        mechanism="AMPA",
        probability=0.5,
        static=nt.StaticParams(
            dT_ms=5.0,
            reversal_potentials_mV={"AMPA": bad_rev},
        ),
        plastic=nt.PlasticParams(w_mech=0.1),
    )
    cfg = jtfne.configuration().network(n=4)
    with pytest.raises(ValueError, match="non-finite reversal potential"):
        nt._wire_connection(
            cfg,
            conn,
            rule_name="r0",
            source_area="V1",
            target_area="V1",
            total_n=4,
            declared_mechanisms={},
        )


# ---------------------------------------------------------------------------
# 8. vis.traces.summary: invalid dt_ms must not leak an open figure
# ---------------------------------------------------------------------------


def test_traces_summary_invalid_dt_ms_does_not_leak_figure() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.close("all")
    before = len(plt.get_fignums())
    with pytest.raises(ValueError, match="dt_ms"):
        traces.summary(np.zeros((10, 2)), dt_ms=-1.0)
    assert len(plt.get_fignums()) == before


# ---------------------------------------------------------------------------
# 9. vis.spectra.spectrogram: 2-D array with 0 columns raises ValueError
# ---------------------------------------------------------------------------


def test_spectrogram_rejects_zero_column_2d_array() -> None:
    import matplotlib

    matplotlib.use("Agg")
    with pytest.raises(ValueError, match="non-empty"):
        spectra.spectrogram(np.zeros((10, 0), dtype=np.float64))


# ---------------------------------------------------------------------------
# 10. tutorial_utils: make_stimulus OverflowError; simulate_laminar_trials empty target_cells
# ---------------------------------------------------------------------------


def test_make_stimulus_pulses_overflow_raises_value_error() -> None:
    with pytest.raises(ValueError, match="overflows"):
        make_stimulus(
            duration_ms=10.0,
            dt_ms=0.5,
            kind="pulses",
            pulse_period_ms=1e308,
            pulse_width_ms=1.0,
        )


def test_simulate_laminar_trials_validates_empty_target_cells_dtype_and_shape() -> None:
    cfg = make_laminar_column_config(
        areas=("V1",),
        cell_types=("E", "PV"),
        n_neuron_per_column=12,
        duration_ms=5.0,
        dt_ms=0.5,
        n_trials=1,
        n_contacts=4,
        freq_count=8,
    )
    model = build_laminar_column(cfg)
    stim = np.ones(10, dtype=np.float32)
    with pytest.raises(ValueError, match="dtype"):
        simulate_laminar_trials(
            model, cfg, stimulus=stim, target_cells=np.array([], dtype=np.float64), n_trials=1
        )
    with pytest.raises(ValueError, match="shape"):
        simulate_laminar_trials(
            model, cfg, stimulus=stim, target_cells=np.array([], dtype=bool), n_trials=1
        )


# ---------------------------------------------------------------------------
# 11. vis.exporters: dead plotly branch removed; invalid format still refused
# ---------------------------------------------------------------------------


def test_export_figure_rejects_unsupported_format(tmp_path) -> None:
    with pytest.raises(ValueError, match="unsupported export format"):
        exporters.export_figure(object(), tmp_path / "fig", formats=("bmp",))
