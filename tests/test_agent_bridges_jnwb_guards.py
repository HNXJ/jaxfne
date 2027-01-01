"""Regression tests for jaxfne.agent, bridges, jnwb_view, augment, and geometry guards."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

import jaxfne as J
from jaxfne import agent as A
from jaxfne import bridges
from jaxfne import neuronal_tensor as nt
from jaxfne._signals import Signals
from jaxfne.augment import (
    AugmentationSpec,
    PoseEdit,
    RangeEdit,
    ScaleN,
    _scaled_count,
    augment,
)
from jaxfne.bridges import (
    BridgeSpec,
    JaxleyBridge,
    JaxleyTraceSpec,
    jaxley_trace_to_signals,
)
from jaxfne.fields.probes import (
    CalibrationTransform,
    EPISTEMIC_CALIBRATED,
    apply_calibration,
)
from jaxfne.geometry import make_ei_cloud_network
from jaxfne.jnwb_view import jnwb_series_units, to_jnwb


_BAD_SCALARS = [
    True,
    False,
    np.bool_(True),
    np.bool_(False),
    jnp.bool_(True),
    np.array(True),
    np.array([1.0]),
    10**400,
    1 + 2j,
    "12",
    b"12",
    bytearray(b"12"),
]


# ---------------------------------------------------------------------------
# jaxfne.agent
# ---------------------------------------------------------------------------


def test_agent_adex2comp_current_and_q_units_are_consistent():
    cfg = (
        J.Configuration()
        .network(name="V1", n=4, cell_types={"E": 0.5, "PV": 0.5})
        .emitter(family="adex2comp", adex_decay="exp")
        .cell_params({"cell_type": "E"}, {"alpha_soma": 0.5, "g_c_nS": 10.0})
        .cell_params({"cell_type": "PV"}, {"alpha_soma": 1.0, "g_c_nS": 0.0})
        .runtime(seed=0)
    )
    run = A.simulate(cfg, duration_ms=2.0, dt_ms=0.1, seed=0)
    for key in ("I_ax_solved", "I_ax_raw", "I_ax_active", "I_reset"):
        if key in A.inspect(run)["recorded"]:
            obs = A.observe(run, key)
            assert obs.units == "pA", f"expected pA for {key}, got {obs.units!r}"

    # Verify fallback table units when metadata has no *_unit keys
    sig_no_meta = Signals(
        time_ms=np.arange(4, dtype=np.float32) * 0.5,
        V_m=np.zeros((4, 2), dtype=np.float32),
        spikes=np.zeros((4, 2), dtype=np.float32),
        sources=np.ones((4, 2), dtype=np.float32),
        field=None,
        metadata={},
        I_ax_solved=np.zeros((4, 2), dtype=np.float32),
        I_ax_raw=np.zeros((4, 2), dtype=np.float32),
        I_ax_active=np.zeros((4, 2), dtype=np.float32),
        I_reset=np.zeros((4, 2), dtype=np.float32),
        q=np.zeros((4, 2), dtype=np.float32),
    )
    run_no_meta = A.Run(model=run.model, signals=sig_no_meta, duration_ms=2.0, dt_ms=0.5, seed=0)
    for key in ("I_ax_solved", "I_ax_raw", "I_ax_active", "I_reset"):
        assert A.observe(run_no_meta, key).units == "pA"
    assert A.observe(run_no_meta, "q").units == "dimensionless"

    # Explicit metadata unit overrides for non-field signals (e.g. sources_unit)
    sig_meta = dataclasses.replace(sig_no_meta, metadata={"sources_unit": "pA", "q_unit": "custom"})
    run_meta = dataclasses.replace(run_no_meta, signals=sig_meta)
    assert A.observe(run_meta, "sources").units == "pA"
    assert A.observe(run_meta, "q").units == "custom"


@pytest.mark.parametrize("bad", _BAD_SCALARS)
def test_agent_checked_time_rejects_bad_scalars(bad):
    r = A.realize(
        "O[k] := [direction = >; mechanism = AMPA; probability = 1.0; weight = 0.5];\n"
        "A := [C = {E}; N = 2]; B := [C = {E}; N = 2];\n"
        "x : A O[k] B : y\n",
        seed=1,
    )
    with pytest.raises((TypeError, ValueError)):
        A.simulate(r, duration_ms=bad, dt_ms=1.0, seed=0)
    with pytest.raises((TypeError, ValueError)):
        A.simulate(r, duration_ms=10.0, dt_ms=bad, seed=0)


def test_agent_checked_time_rejects_nonfinite_ratio():
    r = A.realize(
        "O[k] := [direction = >; mechanism = AMPA; probability = 1.0; weight = 0.5];\n"
        "A := [C = {E}; N = 2]; B := [C = {E}; N = 2];\n"
        "x : A O[k] B : y\n",
        seed=1,
    )
    with pytest.raises(ValueError, match="finite"):
        A.simulate(r, duration_ms=1e308, dt_ms=1e-308, seed=0)


@pytest.mark.parametrize("bad_seed", [True, False, np.bool_(True), jnp.bool_(True), 1.0, "0", b"0", 1 + 2j, np.array(0)])
def test_agent_simulate_rejects_non_integral_or_bool_seed(bad_seed):
    r = A.realize(
        "O[k] := [direction = >; mechanism = AMPA; probability = 1.0; weight = 0.5];\n"
        "A := [C = {E}; N = 2]; B := [C = {E}; N = 2];\n"
        "x : A O[k] B : y\n",
        seed=1,
    )
    with pytest.raises(TypeError, match="seed"):
        A.simulate(r, duration_ms=4.0, dt_ms=1.0, seed=bad_seed)


def test_agent_realized_edges_rejects_negative_delay():
    fake_r = SimpleNamespace(
        s={
            "edge_pre": np.array([0], dtype=np.int64),
            "edge_post": np.array([1], dtype=np.int64),
            "edge_weight": np.array([0.5], dtype=np.float64),
            "mechanism_table": [{"name": "AMPA"}],
            "edge_mechanism": np.array([0], dtype=np.int64),
            "edge_delay_ms": np.array([-1.0], dtype=np.float64),
        }
    )
    with pytest.raises(ValueError, match="delay_ms"):
        A._realized_edges(fake_r, 1.0)


# ---------------------------------------------------------------------------
# jaxfne.bridges
# ---------------------------------------------------------------------------


def test_bridges_square_source_transposes_in_unit_by_time():
    trace = jnp.arange(9, dtype=jnp.float32).reshape(3, 3)
    src = jnp.arange(10, 19, dtype=jnp.float32).reshape(3, 3)
    sig = jaxley_trace_to_signals(trace, layout="unit_by_time", source=src)
    assert jnp.allclose(sig.V_m, trace.T)
    assert jnp.allclose(sig.sources, src.T)


def test_bridges_simulate_homeostatic_strict_finite_false(monkeypatch):
    recs = pd.DataFrame({"state": ["v"], "rec_index": [0]})
    win_data = np.array([[-70.0, np.nan, -65.0]], dtype=float)

    class _View:
        def data_stimulate(self, cur, data_stimuli=None):
            return cur

    class _Mod:
        def __init__(self) -> None:
            self.recordings = recs
            self.nodes = pd.DataFrame({"x": [0.0], "y": [0.0], "z": [0.0]})

        def select(self, nodes):
            return _View()

    monkeypatch.setattr(
        bridges,
        "require_jaxley",
        lambda: SimpleNamespace(integrate=lambda module, **kw: (win_data, {"ok": True})),
    )
    sig = JaxleyBridge(model=_Mod()).simulate_homeostatic(
        duration_ms=2.0,
        dt_ms=1.0,
        window_ms=2.0,
        strict_finite=False,
    )
    assert sig.metadata["homeostasis"]["all_finite"] is False
    assert np.isnan(np.asarray(sig.V_m)[1, 0])

    with pytest.raises(FloatingPointError):
        JaxleyBridge(model=_Mod()).simulate_homeostatic(
            duration_ms=2.0,
            dt_ms=1.0,
            window_ms=2.0,
            strict_finite=True,
        )


@pytest.mark.parametrize("bad", _BAD_SCALARS)
def test_bridges_trace_spec_rejects_bad_dt_and_spike_threshold(bad):
    with pytest.raises(ValueError, match="dt_ms"):
        JaxleyTraceSpec(dt_ms=bad)
    with pytest.raises(ValueError, match="spike_threshold"):
        JaxleyTraceSpec(spike_threshold=bad)


def test_bridges_trace_spec_normalizes_float_fields():
    spec = JaxleyTraceSpec(dt_ms=np.float32(0.5), spike_threshold=np.int64(-40))
    assert type(spec.dt_ms) is float and spec.dt_ms == 0.5
    assert type(spec.spike_threshold) is float and spec.spike_threshold == -40.0


@pytest.mark.parametrize("bad_arr", [
    np.zeros((2, 2), dtype=np.complex64),
    np.zeros((2, 2), dtype=bool),
])
def test_bridges_rejects_complex_and_bool_trace_and_source(bad_arr):
    good = np.zeros((2, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="real numeric dtype"):
        jaxley_trace_to_signals(bad_arr)
    with pytest.raises(ValueError, match="real numeric dtype"):
        jaxley_trace_to_signals(good, source=bad_arr)


def test_bridges_spec_metadata_cannot_overwrite_canonical_keys():
    spec = JaxleyTraceSpec(
        dt_ms=0.5,
        spike_threshold=-20.0,
        metadata={
            "dt_ms": 999.0,
            "n_time": 999,
            "n_units": 999,
            "spike_threshold": 999.0,
            "trace_layout_canonical": "bogus",
            "custom_tag": "keep_me",
        },
    )
    sig = jaxley_trace_to_signals(np.zeros((4, 2), dtype=np.float32), spec=spec)
    assert sig.metadata["dt_ms"] == 0.5
    assert sig.metadata["n_time"] == 4
    assert sig.metadata["n_units"] == 2
    assert sig.metadata["spike_threshold"] == -20.0
    assert sig.metadata["trace_layout_canonical"] == "time_by_unit"
    assert sig.metadata["custom_tag"] == "keep_me"


def test_bridge_spec_to_dict_copies_metadata():
    meta = {"a": 1}
    d = BridgeSpec(name="n", backend="b", metadata=meta).to_dict()
    assert d["metadata"] == {"a": 1}
    d["metadata"]["a"] = 2
    assert meta["a"] == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"tau_r_ms": 0.0},
        {"tau_r_ms": -10.0},
        {"tau_r_ms": True},
        {"tau_r_ms": float("nan")},
        {"current_clip_nA": -0.1},
        {"current_clip_nA": False},
        {"current_clip_nA": float("inf")},
        {"g_min": 5.0, "g_max": 1.0},
        {"g_min": True},
        {"g_max": np.bool_(True)},
        {"k_gain": float("nan")},
        {"target_rate_hz": 10**400},
        {"bias_current_scale": b"1"},
        {"spike_threshold_mV": 1 + 2j},
        {"base_current_nA": True},
        {"base_current_nA": np.nan},
    ],
)
def test_bridges_simulate_homeostatic_validates_params(monkeypatch, kwargs):
    recs = pd.DataFrame({"state": ["v"], "rec_index": [0]})
    mod = SimpleNamespace(recordings=recs, nodes=pd.DataFrame({"x": [0.0], "y": [0.0], "z": [0.0]}))
    monkeypatch.setattr(bridges, "require_jaxley", lambda: SimpleNamespace(integrate=lambda *a, **k: None))
    with pytest.raises(ValueError):
        JaxleyBridge(model=mod).simulate_homeostatic(duration_ms=4.0, dt_ms=1.0, window_ms=2.0, **kwargs)


# ---------------------------------------------------------------------------
# jaxfne.jnwb_view
# ---------------------------------------------------------------------------


def test_jnwb_view_rejects_dt_overflow():
    sig = Signals(
        time_ms=np.array([-1e308, 1e308], dtype=np.float64),
        V_m=np.zeros((2, 1), dtype=np.float32),
        spikes=np.zeros((2, 1), dtype=np.int64),
        sources=None,
        field=None,
        metadata={},
    )
    with pytest.raises(ValueError, match="increasing"):
        to_jnwb(sig)


@pytest.mark.parametrize("bad", _BAD_SCALARS)
def test_jnwb_view_rejects_bad_meta_dt(bad):
    sig = Signals(
        time_ms=np.array([0.0, 1.0], dtype=np.float64),
        V_m=np.zeros((2, 1), dtype=np.float32),
        spikes=np.zeros((2, 1), dtype=np.int64),
        sources=None,
        field=None,
        metadata={"dt_ms": bad},
    )
    with pytest.raises(ValueError, match="dt_ms"):
        to_jnwb(sig)


def test_jnwb_view_rejects_none_vm():
    sig = Signals(
        time_ms=np.array([0.0, 1.0], dtype=np.float64),
        V_m=None,
        spikes=np.zeros((2, 1), dtype=np.int64),
        sources=None,
        field=None,
        metadata={"dt_ms": 1.0},
    )
    with pytest.raises(ValueError, match="V_m"):
        to_jnwb(sig)


def test_jnwb_view_rejects_complex_and_overflowing_spikes():
    base_kw = dict(
        time_ms=np.array([0.0, 1.0], dtype=np.float64),
        V_m=np.zeros((2, 1), dtype=np.float32),
        sources=None,
        field=None,
        metadata={"dt_ms": 1.0},
    )
    with pytest.raises(ValueError, match="real numeric"):
        to_jnwb(Signals(spikes=np.zeros((2, 1), dtype=np.complex64), **base_kw))
    with pytest.raises(ValueError, match="int64 max"):
        to_jnwb(Signals(spikes=np.array([[np.uint64(2**63)], [0]], dtype=np.uint64), **base_kw))
    with pytest.raises(ValueError, match="int64 max"):
        to_jnwb(Signals(spikes=np.array([[float(2**63)], [0.0]], dtype=np.float64), **base_kw))


def test_jnwb_series_units_respects_quantity_units_and_csd_slash_rule():
    fld = J.project_laminar_sources(np.ones((4, 2)), np.zeros((2, 3)), n_contacts=4)
    tx_pot_only = CalibrationTransform(
        units="uV",
        conductivity=0.33,
        distance=100.0,
        target_level=EPISTEMIC_CALIBRATED,
        method="test_method",
    )
    sig_pot = Signals(
        time_ms=np.arange(4, dtype=np.float64),
        V_m=np.zeros((4, 2), dtype=np.float32),
        spikes=np.zeros((4, 2), dtype=np.int64),
        sources=None,
        field=apply_calibration(fld, tx_pot_only),
        metadata={},
    )
    u_pot = jnwb_series_units(to_jnwb(sig_pot))
    assert u_pot["lfp_proxy"] == "uV"
    assert u_pot["csd_proxy"] != "uV"
    assert u_pot["csd_proxy"] == "RELATIVE_PROXY"

    tx_multi = CalibrationTransform(
        units="uV",
        conductivity=0.33,
        distance=100.0,
        target_level=EPISTEMIC_CALIBRATED,
        method="test_method",
        quantity_units={"lfp_proxy": "mV", "csd_proxy": "uA/mm^3"},
    )
    sig_multi = dataclasses.replace(sig_pot, field=apply_calibration(fld, tx_multi))
    u_multi = jnwb_series_units(to_jnwb(sig_multi))
    assert u_multi["lfp_proxy"] == "mV"
    assert u_multi["csd_proxy"] == "uA/mm^3"


# ---------------------------------------------------------------------------
# jaxfne.augment
# ---------------------------------------------------------------------------


def test_augment_scaled_count_overflow_raises_value_error():
    with pytest.raises(ValueError, match="ScaleN"):
        _scaled_count(10, 1e308)


def test_augment_scale_n_refuses_duplicate_area_names():
    def _area():
        return nt.Area(
            name="V1",
            layers=[nt.Layer(name="L4", n_neurons=10, neuron_types=[nt.NeuronType.make("E")])],
        )

    tensor = nt.NeuronalTensor(areas=[_area(), _area()], name="dup")
    with pytest.raises(ValueError, match="duplicate Area name"):
        augment(tensor, AugmentationSpec(transforms=[ScaleN(factor=2.0)]))


@pytest.mark.parametrize("bad_vec", [{0: 1.0, 1: 2.0, 2: 3.0}, "123", b"123", bytearray(b"123")])
def test_augment_pose_edit_rejects_mapping_and_bytes_vector3(bad_vec):
    with pytest.raises(ValueError, match="3-tuple"):
        PoseEdit(area="V1", translation=bad_vec)


@pytest.mark.parametrize("bad_rng", [{0: 0.1, 1: 0.9}, "01", b"\x00\x01", bytearray(b"\x00\x01")])
def test_augment_range_edit_rejects_mapping_and_bytes_unit_range(bad_rng):
    with pytest.raises(ValueError, match="pair"):
        RangeEdit(area="V1", layer="L4", x_range=bad_rng)


# ---------------------------------------------------------------------------
# jaxfne.geometry
# ---------------------------------------------------------------------------


def test_geometry_exact_ei_split_for_90_neurons():
    _, exc_mask, inh_mask, _ = make_ei_cloud_network(90, seed=0)
    assert int(jnp.sum(exc_mask)) == 63
    assert int(jnp.sum(inh_mask)) == 27


@pytest.mark.parametrize("bad_n", [0, -5, True, False, np.bool_(True), 10.0, "10", b"10", 1 + 2j])
def test_geometry_rejects_invalid_n_neurons(bad_n):
    with pytest.raises(ValueError, match="n_neurons"):
        make_ei_cloud_network(bad_n, seed=0)


@pytest.mark.parametrize("bad_seed", [True, False, np.bool_(True), 0.5, "0", b"0", 1 + 2j])
def test_geometry_rejects_invalid_seed(bad_seed):
    with pytest.raises(ValueError, match="seed"):
        make_ei_cloud_network(10, seed=bad_seed)
