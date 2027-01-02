"""Tests of bridges io guards, merged from 4 files; each part starts with its old file name."""
from __future__ import annotations

import dataclasses
import json
import math
import os
import subprocess
import sys
import threading
import types
import warnings
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

import jaxfne as J
import jaxfne.bridges as bridges_bridges_guards
from jaxfne import agent as A
from jaxfne import bridges, compilation_cache
from jaxfne import neuronal_tensor as nt
from jaxfne._signals import Signals
from jaxfne.augment import (
    H0,
    W0,
    AugmentationSpec,
    GeometryTransform,
    PoseEdit,
    RangeEdit,
    ScaleN,
    ThetaC,
    ThetaX,
    _scaled_count,
    augment,
)
from jaxfne.bridges import (
    BridgeSpec,
    JaxleyBridge,
    JaxleyTraceSpec,
    _normalize_trace_layout,
    _reconstruct_hh_ionic_current,
    hh_numpy_reference_trace,
    jaxley_trace_to_signals,
)
from jaxfne.fields.probes import (
    EPISTEMIC_CALIBRATED,
    CalibrationTransform,
    apply_calibration,
)
from jaxfne.geometry import make_ei_cloud_network
from jaxfne.io import _activity_regime_block, config_hash, json_safe, save_json, save_receipt
from jaxfne.jnwb_view import jnwb_series_units, to_jnwb

# --- agent_bridges_jnwb_guards ---
# Regression tests for jaxfne.agent, bridges, jnwb_view, augment, and geometry guards.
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


# --- bridges_guards ---
# Guard and regression tests for ``jaxfne.bridges``.
#
# Covers mixed-state recording selection, temporary recording cleanup,
# HH ionic-current unit labels, upward-crossing spike detection,
# parameter/source/position validation, x64 dtype preservation, and
# traced JIT compatibility.


def _make_laminar_mock(rec_matrix: np.ndarray, *, comps: int = 2, integrate_exc: Exception | None = None):
    """Minimal mock Jaxley HH module for laminar-field guard tests."""

    class FakeModule:
        def __init__(self) -> None:
            self.nodes = pd.DataFrame(
                {
                    "global_comp_index": list(range(comps)),
                    "HH": [True] * comps,
                    "HH_gNa": [0.12] * comps,
                    "HH_gK": [0.036] * comps,
                    "HH_gLeak": [0.0003] * comps,
                    "HH_eNa": [50.0] * comps,
                    "HH_eK": [-77.0] * comps,
                    "HH_eLeak": [-54.3] * comps,
                    "x": [0.0] * comps,
                    "y": [0.0] * comps,
                    "z": [float(i) for i in range(comps)],
                }
            )
            self.recordings = pd.DataFrame({"state": pd.Series(dtype=str), "rec_index": pd.Series(dtype=int)})
            self.integrate_calls = 0

        def select(self, nodes):
            mod = self

            class _View:
                def record(self, state: str, verbose: bool = False) -> None:
                    row = pd.DataFrame({"state": [state], "rec_index": [nodes[0]]})
                    mod.recordings = pd.concat([mod.recordings, row], ignore_index=True)

            return _View()

    mod = FakeModule()

    def _fake_integrate(module, **kwargs):
        mod.integrate_calls += 1
        if integrate_exc is not None:
            raise integrate_exc
        base_rows = max(0, len(module.recordings) - 4 * comps)
        if base_rows:
            pad = np.zeros((base_rows, rec_matrix.shape[1]), dtype=float)
            return np.concatenate([pad, rec_matrix], axis=0)
        return rec_matrix

    fake_jx = SimpleNamespace(integrate=_fake_integrate)
    return mod, fake_jx


# ---------------------------------------------------------------------------
# Mixed-state recording selection in simulate and simulate_homeostatic
# ---------------------------------------------------------------------------
def test_simulate_homeostatic_slices_matching_state_rows(monkeypatch):
    """simulate_homeostatic must slice only rows matching record_state."""
    # Recordings order: [HH_m(comp 0), v(comp 0), v(comp 1)] with non-contiguous index.
    recs = pd.DataFrame(
        {"state": ["HH_m", "v", "v"], "rec_index": [0, 0, 1]},
        index=[10, 20, 30],
    )
    # Two windows of 5 samples (4 steps at dt=1.0 ms -> window_ms=4.0, duration_ms=8.0).
    # HH_m stays in [0, 1] (no crossings); v0 crosses once per window; v1 never crosses.
    win_data = np.array(
        [
            [0.1, 0.2, 0.5, 0.9, 0.4],       # HH_m (distractor)
            [-70.0, 20.0, -70.0, -70.0, -70.0],  # v cell 0: 1 upward crossing
            [-70.0, -65.0, -60.0, -55.0, -50.0], # v cell 1: 0 crossings
        ],
        dtype=float,
    )

    class _View:
        def data_stimulate(self, cur, data_stimuli=None):
            return cur

    class _Mod:
        def __init__(self) -> None:
            self.recordings = recs
            self.nodes = pd.DataFrame(
                {"x": [0.0, 0.0], "y": [0.0, 0.0], "z": [0.0, 1.0]}
            )

        def select(self, nodes):
            return _View()

    def _fake_integrate(module, **kwargs):
        return win_data, {"dummy": True}

    monkeypatch.setattr(bridges_bridges_guards, "require_jaxley", lambda: SimpleNamespace(integrate=_fake_integrate))
    sig, diag = JaxleyBridge(model=_Mod()).simulate_homeostatic(
        duration_ms=8.0,
        dt_ms=1.0,
        window_ms=4.0,
        record_state="v",
        base_current_nA=0.0,
        target_rate_hz=100.0,
        spike_threshold_mV=0.0,
        return_diagnostics=True,
    )
    assert sig.V_m.shape == (9, 2)
    assert diag["rate_hz"].shape == (2, 2)
    assert diag["controlled_rec_index"] == [0, 1]
    assert np.allclose(np.asarray(sig.V_m)[:, 0], np.concatenate([win_data[1], win_data[1, 1:]]))
    assert np.allclose(np.asarray(sig.V_m)[:, 1], np.concatenate([win_data[2], win_data[2, 1:]]))
    # 1 crossing in 4 ms = 250 Hz for cell 0; 0 Hz for cell 1.
    assert np.allclose(diag["rate_hz"][:, 0], 250.0)
    assert np.allclose(diag["rate_hz"][:, 1], 0.0)


def test_simulate_slices_matching_state_rows(monkeypatch):
    """simulate must slice only rows matching record_state when recordings are mixed."""
    recs = pd.DataFrame(
        {"state": ["HH_m", "v"], "rec_index": [0, 0]},
        index=[5, 11],
    )
    raw_rec = np.array(
        [
            [0.1, 0.2, 0.3],        # HH_m (distractor)
            [-70.0, 15.0, -65.0],   # v
        ],
        dtype=float,
    )

    class _Mod:
        def __init__(self) -> None:
            self.recordings = recs
            self.nodes = pd.DataFrame({"x": [0.0], "y": [0.0], "z": [0.0]})

        def record(self, *args, **kwargs):
            raise AssertionError("record must not be called when recordings exist")

    monkeypatch.setattr(
        bridges_bridges_guards, "require_jaxley", lambda: SimpleNamespace(integrate=lambda *a, **k: raw_rec)
    )
    sig, returned_rec = JaxleyBridge(model=_Mod()).simulate(
        duration_ms=2.0, dt_ms=1.0, record_state="v", return_recordings=True
    )
    assert sig.V_m.shape == (3, 1)
    assert np.allclose(np.asarray(sig.V_m)[:, 0], raw_rec[1])
    assert np.asarray(returned_rec).shape == (1, 3)
    assert np.allclose(np.asarray(returned_rec)[0], raw_rec[1])


def test_simulate_raises_when_no_recording_matches_state(monkeypatch):
    """simulate must raise ValueError if existing recordings lack record_state."""
    recs = pd.DataFrame({"state": ["HH_m"], "rec_index": [0]})

    class _Mod:
        def __init__(self) -> None:
            self.recordings = recs

        def record(self, *args, **kwargs):
            raise AssertionError("record must not mutate pre-populated recordings")

    monkeypatch.setattr(
        bridges_bridges_guards,
        "require_jaxley",
        lambda: SimpleNamespace(
            integrate=lambda *a, **k: (_ for _ in ()).throw(AssertionError("integrate unreachable"))
        ),
    )
    with pytest.raises(ValueError, match="no recordings for state 'v'"):
        JaxleyBridge(model=_Mod()).simulate(duration_ms=2.0, dt_ms=1.0, record_state="v")


# ---------------------------------------------------------------------------
# Temporary recording cleanup in simulate_laminar_field
# ---------------------------------------------------------------------------
def test_simulate_laminar_field_restores_recordings_on_repeat_and_error(monkeypatch):
    """simulate_laminar_field must restore module.recordings even on exception."""
    n_comp, n_time = 2, 5
    rec_matrix = np.zeros((4 * n_comp, n_time), dtype=float)
    rec_matrix[:n_comp] = -65.0
    mod, fake_jx = _make_laminar_mock(rec_matrix, comps=n_comp)
    monkeypatch.setattr(bridges_bridges_guards, "require_jaxley", lambda: fake_jx)

    bridge = JaxleyBridge(model=mod)
    assert len(mod.recordings) == 0
    bridge.simulate_laminar_field(duration_ms=4.0, dt_ms=1.0, n_contacts=4)
    assert len(mod.recordings) == 0
    bridge.simulate_laminar_field(duration_ms=4.0, dt_ms=1.0, n_contacts=4)
    assert len(mod.recordings) == 0

    mod_err, fake_jx_err = _make_laminar_mock(
        rec_matrix, comps=n_comp, integrate_exc=RuntimeError("boom")
    )
    mod_err.recordings = pd.DataFrame({"state": ["v"], "rec_index": [0]})
    monkeypatch.setattr(bridges_bridges_guards, "require_jaxley", lambda: fake_jx_err)
    with pytest.raises(RuntimeError, match="boom"):
        JaxleyBridge(model=mod_err).simulate_laminar_field(duration_ms=4.0, dt_ms=1.0, n_contacts=4)
    assert len(mod_err.recordings) == 1
    assert mod_err.recordings["state"].tolist() == ["v"]


# ---------------------------------------------------------------------------
# Unit labels and numerical scale for HH ionic current
# ---------------------------------------------------------------------------
def test_hh_ionic_current_unit_labels_are_mA_per_cm2(monkeypatch):
    """S/cm^2 * mV = mA/cm^2; unit metadata and docstring must not claim uA/cm^2."""
    assert "mA/cm²" in (_reconstruct_hh_ionic_current.__doc__ or "")
    assert "µA/cm²" not in (_reconstruct_hh_ionic_current.__doc__ or "")

    n_comp, n_time = 2, 4
    rec_matrix = np.zeros((4 * n_comp, n_time), dtype=float)
    rec_matrix[:n_comp] = -65.0
    mod, fake_jx = _make_laminar_mock(rec_matrix, comps=n_comp)
    monkeypatch.setattr(bridges_bridges_guards, "require_jaxley", lambda: fake_jx)

    sig = JaxleyBridge(model=mod).simulate_laminar_field(duration_ms=3.0, dt_ms=1.0, n_contacts=4)
    assert sig.metadata["source_units_status"] == "mA_per_cm2_proxy_uncalibrated"
    # Numerical scale preserved: gLeak * (v - eLeak) = 0.0003 * (-65 - (-54.3)) = -0.00321 mA/cm^2.
    expected = 0.0003 * (-65.0 - (-54.3))
    assert np.allclose(np.asarray(sig.sources), expected, atol=1e-6)


# ---------------------------------------------------------------------------
# Upward-crossing spike detection in simulate_laminar_field & docstring parity
# ---------------------------------------------------------------------------
def test_simulate_laminar_field_uses_upward_crossings(monkeypatch):
    """simulate_laminar_field spikes must mark upward crossings, not level >= threshold."""
    n_comp, n_time = 2, 5
    rec_matrix = np.zeros((4 * n_comp, n_time), dtype=float)
    rec_matrix[0] = [10.0, 10.0, -70.0, 10.0, 10.0]   # 1 upward crossing at t=3
    rec_matrix[1] = [-70.0, 0.0, 10.0, -5.0, 0.0]     # 2 upward crossings at t=1, t=4
    mod, fake_jx = _make_laminar_mock(rec_matrix, comps=n_comp)
    monkeypatch.setattr(bridges_bridges_guards, "require_jaxley", lambda: fake_jx)

    sig = JaxleyBridge(model=mod).simulate_laminar_field(
        duration_ms=4.0, dt_ms=1.0, n_contacts=4, spike_threshold_mV=0.0
    )
    expected = np.array(
        [
            [0.0, 0.0],
            [0.0, 1.0],
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )
    assert np.array_equal(np.asarray(sig.spikes), expected)


def test_simulate_laminar_field_single_timestep_has_zero_spikes(monkeypatch):
    """A 1-sample trace cannot contain an upward crossing."""
    n_comp = 2
    rec_matrix = np.zeros((4 * n_comp, 1), dtype=float)
    rec_matrix[:n_comp] = 50.0
    mod, fake_jx = _make_laminar_mock(rec_matrix, comps=n_comp)
    monkeypatch.setattr(bridges_bridges_guards, "require_jaxley", lambda: fake_jx)

    sig = JaxleyBridge(model=mod).simulate_laminar_field(
        duration_ms=0.0, dt_ms=1.0, n_contacts=4, spike_threshold_mV=0.0
    )
    assert np.array_equal(np.asarray(sig.spikes), np.zeros((1, n_comp), dtype=np.float32))


def test_jaxley_trace_to_signals_documents_level_threshold():
    """Docstring must explicitly document level-threshold semantics."""
    doc = (jaxley_trace_to_signals.__doc__ or "").lower()
    assert "level-threshold" in doc or "level threshold" in doc


# ---------------------------------------------------------------------------
# dt_ms, source, and dtype validation in JaxleyTraceSpec & jaxley_trace_to_signals
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_dt", [True, False, np.bool_(True), float("nan"), float("inf"), float("-inf"), 0.0, -0.1])
def test_trace_spec_rejects_invalid_dt_ms(bad_dt):
    with pytest.raises(ValueError, match="dt_ms"):
        JaxleyTraceSpec(dt_ms=bad_dt)


@pytest.mark.parametrize("bad_dt", [True, False, np.bool_(True), float("nan"), float("inf"), float("-inf"), 0.0, -0.1])
def test_jaxley_trace_to_signals_rejects_invalid_dt_override(bad_dt):
    trace = jnp.zeros((4, 2))
    with pytest.raises(ValueError, match="dt_ms"):
        jaxley_trace_to_signals(trace, dt_ms=bad_dt)


def test_jaxley_trace_to_signals_validates_source():
    trace = jnp.zeros((5, 3))
    with pytest.raises(ValueError, match="source must be 2D"):
        jaxley_trace_to_signals(trace, source=jnp.zeros((5,)))
    with pytest.raises(ValueError, match="source must be 2D"):
        jaxley_trace_to_signals(trace, source=jnp.zeros((5, 3, 1)))
    with pytest.raises(ValueError, match="non-finite"):
        jaxley_trace_to_signals(trace, source=jnp.full((5, 3), jnp.nan))
    with pytest.raises(ValueError, match="non-finite"):
        jaxley_trace_to_signals(trace, source=jnp.full((5, 3), jnp.inf))
    with pytest.raises(ValueError, match="shape"):
        jaxley_trace_to_signals(trace, source=jnp.zeros((5, 2)))


def test_jaxley_trace_to_signals_transposes_unit_by_time_source():
    trace = jnp.zeros((3, 5))
    src = jnp.arange(15, dtype=jnp.float32).reshape(3, 5)
    sig = jaxley_trace_to_signals(trace, layout="unit_by_time", source=src)
    assert sig.V_m.shape == (5, 3)
    assert sig.sources.shape == (5, 3)
    assert jnp.allclose(sig.sources, src.T)


def test_jaxley_trace_to_signals_preserves_float64_under_x64():
    prev_x64 = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        trace = jnp.linspace(-70.0, 20.0, 12, dtype=jnp.float64).reshape(4, 3)
        src = jnp.ones((4, 3), dtype=jnp.float64) * 1.25
        sig = jaxley_trace_to_signals(trace, dt_ms=0.025, source=src)
        assert sig.V_m.dtype == jnp.float64
        assert sig.time_ms.dtype == jnp.float64
        assert sig.spikes.dtype == jnp.float64
        assert sig.sources.dtype == jnp.float64
    finally:
        jax.config.update("jax_enable_x64", prev_x64)


# ---------------------------------------------------------------------------
# Tracer safety, hh_numpy_reference_trace validation, and positions validation
# ---------------------------------------------------------------------------
def test_normalize_trace_layout_and_bridge_work_under_jit():
    @jax.jit
    def _norm(x):
        return _normalize_trace_layout(x, "unit_by_time")

    @jax.jit
    def _convert(x, s):
        sig = jaxley_trace_to_signals(x, layout="time_by_unit", dt_ms=0.1, source=s)
        return sig.V_m, sig.spikes, sig.sources

    x = jnp.ones((3, 5), dtype=jnp.float32)
    assert _norm(x).shape == (5, 3)

    v = jnp.array([[-1.0, 2.0], [3.0, -4.0]], dtype=jnp.float32)
    s = jnp.ones((2, 2), dtype=jnp.float32)
    vm, spk, src = _convert(v, s)
    assert jnp.allclose(vm, v)
    assert jnp.allclose(spk, jnp.array([[0.0, 1.0], [1.0, 0.0]], dtype=jnp.float32))
    assert jnp.allclose(src, s)


@pytest.mark.parametrize("bad_val", [True, False, np.bool_(True), float("nan"), float("inf"), 0.0, -1.0])
def test_hh_numpy_reference_trace_rejects_invalid_duration_and_dt(bad_val):
    with pytest.raises(ValueError, match="duration_ms"):
        hh_numpy_reference_trace(duration_ms=bad_val, dt_ms=0.1)
    with pytest.raises(ValueError, match="dt_ms"):
        hh_numpy_reference_trace(duration_ms=1.0, dt_ms=bad_val)


@pytest.mark.parametrize(
    "bad_positions",
    [
        np.zeros((2,)),
        np.zeros((3, 3)),
        np.zeros((2, 2)),
        np.array([[0.0, 0.0, np.nan], [0.0, 0.0, 1.0]]),
        np.array([[0.0, np.inf, 0.0], [0.0, 0.0, 1.0]]),
    ],
)
def test_simulate_laminar_field_validates_explicit_positions(monkeypatch, bad_positions):
    n_comp, n_time = 2, 4
    rec_matrix = np.zeros((4 * n_comp, n_time), dtype=float)
    rec_matrix[:n_comp] = -65.0
    mod, fake_jx = _make_laminar_mock(rec_matrix, comps=n_comp)
    monkeypatch.setattr(bridges_bridges_guards, "require_jaxley", lambda: fake_jx)

    with pytest.raises(ValueError, match="positions"):
        JaxleyBridge(model=mod).simulate_laminar_field(
            duration_ms=3.0, dt_ms=1.0, n_contacts=4, positions=bad_positions
        )


# --- io_runtime_cache_guards ---
# Guard tests for jaxfne.io, jaxfne.runtime, and jaxfne.compilation_cache.


@dataclasses.dataclass
class _SampleDC:
    a: int
    b: str


@dataclasses.dataclass
class _UnpicklableFieldDC:
    name: str
    lock: threading.Lock


def test_save_json_preserves_existing_file_on_serialization_error(tmp_path, monkeypatch):
    target = tmp_path / "existing.json"
    original = '{"ok": true}\n'
    target.write_text(original, encoding="utf-8")

    def fail_json_safe(obj):
        raise RuntimeError("serialization failed")

    monkeypatch.setattr("jaxfne.io.json_safe", fail_json_safe)
    with pytest.raises(RuntimeError, match="serialization failed"):
        save_json({"new": 1}, target)

    assert target.read_text(encoding="utf-8") == original
    assert list(tmp_path.glob("*.tmp")) == []


def test_save_json_writes_via_atomic_replace(tmp_path, monkeypatch):
    target = tmp_path / "out.json"
    seen: list[tuple[str, str]] = []
    real_replace = os.replace

    def spy_replace(src, dst):
        seen.append((str(src), str(dst)))
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy_replace)
    save_json({"k": 1}, target)

    assert len(seen) == 1
    assert Path(seen[0][1]) == target
    assert Path(seen[0][0]).parent == target.parent
    assert json.loads(target.read_text(encoding="utf-8")) == {"k": 1}


def test_json_safe_handles_dataclass_type_and_instance():
    result_type = json_safe(_SampleDC)
    assert isinstance(result_type, str)

    result_inst = json_safe(_SampleDC(a=1, b="x"))
    assert result_inst == {"a": 1, "b": "x"}

    # Dataclass with non-deepcopyable field (lock) must not raise via asdict()
    result_lock = json_safe(_UnpicklableFieldDC(name="n", lock=threading.Lock()))
    assert result_lock["name"] == "n"
    assert isinstance(result_lock["lock"], str)


def test_json_safe_sorts_sets_and_frozensets_deterministically():
    assert json_safe({3, 1, 2}) == [1, 2, 3]
    assert json_safe(frozenset({"b", "a", "c"})) == ["a", "b", "c"]

    mixed = json_safe({1, "a", None, 2})
    assert isinstance(mixed, list)
    assert len(mixed) == 4

    # Cross-process determinism across PYTHONHASHSEED
    script = (
        "from jaxfne.io import config_hash; "
        "print(config_hash({'s': {'alpha', 'beta', 'gamma', 'delta'}, 'f': frozenset({1, 'a', None})}))"
    )
    hashes = set()
    for seed in ("1", "2", "3", "42", "999"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        out = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=True,
            env=env,
        )
        hashes.add(out.stdout.strip())
    assert len(hashes) == 1


def test_json_safe_raises_on_colliding_dict_keys():
    with pytest.raises(ValueError, match="colliding"):
        json_safe({1: "int", "1": "str"})


def test_json_safe_preserves_numpy_bool_as_python_bool():
    t = json_safe(np.True_)
    f = json_safe(np.False_)
    assert type(t) is bool and t is True
    assert type(f) is bool and f is False
    arr_out = json_safe(np.array([True, False]))
    assert [type(x) for x in arr_out] == [bool, bool]
    assert arr_out == [True, False]
    encoded = json.dumps({"t": t, "f": f, "a": arr_out}, allow_nan=False)
    assert json.loads(encoded) == {"t": True, "f": False, "a": [True, False]}


def test_config_hash_stable_for_sets():
    assert config_hash({"s": {"c", "a", "b"}}) == config_hash({"s": frozenset({"b", "c", "a"})})


def test_activity_regime_block_handles_numpy_table_and_validates_time_grid():
    spikes = np.zeros((10, 2), dtype=np.float32)
    table_arr = np.array([{"cell_type": "E"}, {"cell_type": "PV"}], dtype=object)
    time_ok = np.arange(10, dtype=np.float64) * 0.5
    signals = types.SimpleNamespace(
        spikes=spikes,
        time_ms=time_ok,
        metadata={"neuron_metadata": table_arr},
    )
    block = _activity_regime_block(signals)
    assert block is not None
    assert set(block["populations"]) == {"E", "PV"}

    # Non-finite dt / time_ms
    for bad_time in (
        np.array([0.0, np.nan, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5]),
        np.array([0.0, np.inf, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5]),
        np.array([0.0, 0.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5]),  # non-uniform
        np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),  # zero dt
    ):
        bad_sig = types.SimpleNamespace(
            spikes=spikes,
            time_ms=bad_time,
            metadata={"neuron_metadata": [{"cell_type": "E"}, {"cell_type": "PV"}]},
        )
        assert _activity_regime_block(bad_sig) is None


def test_activity_regime_block_sub_1e9_step_not_rounded_to_zero(monkeypatch):
    captured: list[float] = []
    import jaxfne.analysis.metrics as metrics_mod

    def spy_activity_regimes(arr, dt_ms, populations):
        captured.append(dt_ms)
        return {name: {"label": "silent"} for name in populations}

    monkeypatch.setattr(metrics_mod, "activity_regimes", spy_activity_regimes)
    spikes = np.zeros((4, 2), dtype=np.float32)
    time_ms = np.array([0.0, 1e-12, 2e-12, 3e-12], dtype=np.float64)
    signals = types.SimpleNamespace(
        spikes=spikes,
        time_ms=time_ms,
        metadata={"neuron_metadata": [{"cell_type": "E"}, {"cell_type": "PV"}]},
    )
    block = _activity_regime_block(signals)
    assert block is not None
    assert len(captured) == 1
    assert captured[0] > 0.0
    assert np.isclose(captured[0], 1e-12, rtol=1e-12)


@pytest.mark.skipif(os.name != "posix", reason="symlinks")
def test_save_receipt_refuses_dangling_symlink(tmp_path):
    link = tmp_path / "dangling.json"
    os.symlink(tmp_path / "missing_target.json", link)
    with pytest.raises(ValueError, match="receipt_file_exists"):
        save_receipt({"id": 1}, link, overwrite=False)
    assert link.is_symlink()
    assert not (tmp_path / "missing_target.json").exists()


def test_save_receipt_exclusive_create_raises_when_file_appears_concurrently(tmp_path, monkeypatch):
    target = tmp_path / "race.json"
    real_exists = Path.exists

    def fake_exists(self):
        if self == target:
            # Simulate rival creating file right after exists() check
            self.write_text('{"rival": true}\n', encoding="utf-8")
            return False
        return real_exists(self)

    monkeypatch.setattr(Path, "exists", fake_exists)
    with pytest.raises(ValueError, match="receipt_file_exists"):
        save_receipt({"id": 2}, target, overwrite=False)
    assert json.loads(target.read_text(encoding="utf-8")) == {"rival": True}


def test_set_precision_policy_validates_dtype_and_reports_true_state(monkeypatch):
    from jaxfne.runtime import set_precision_policy

    orig_x64 = bool(jax.config.read("jax_enable_x64"))
    try:
        with pytest.raises(ValueError, match="float32"):
            set_precision_policy(dtype="float16", enable_x64=False)

        # Enable x64 first
        jax.config.update("jax_enable_x64", True)
        res_unchanged = set_precision_policy(dtype="float64", enable_x64=True)
        assert res_unchanged["x64_enabled"] is True
        assert res_unchanged["actual_dtype"] == "float64"
        assert res_unchanged["status"] == "unchanged"

        # Now disable x64 via set_precision_policy
        res_disable = set_precision_policy(dtype="float32", enable_x64=False)
        assert res_disable["x64_enabled"] is False
        assert res_disable["actual_dtype"] == "float32"
        assert res_disable["status"] == "set"
        assert bool(jax.config.read("jax_enable_x64")) is False

        # Second disable should report unchanged
        res_again = set_precision_policy(dtype="float32", enable_x64=False)
        assert res_again["status"] == "unchanged"

        # If update fails when x64 is True (non-strict), actual state must still be True/float64
        jax.config.update("jax_enable_x64", True)
        monkeypatch.delenv("JAXFNE_STRICT", raising=False)

        def fail_update(name, value):
            if name == "jax_enable_x64":
                raise RuntimeError("locked")

        monkeypatch.setattr(jax.config, "update", fail_update)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res_fail = set_precision_policy(dtype="float32", enable_x64=False)
        assert res_fail["x64_enabled"] is True
        assert res_fail["actual_dtype"] == "float64"
        assert res_fail["status"] == "unchanged"
        assert any(issubclass(w.category, RuntimeWarning) for w in caught)
    finally:
        monkeypatch.undo()
        jax.config.update("jax_enable_x64", orig_x64)


def test_set_precision_policy_strict_mode(monkeypatch):
    from jaxfne.runtime import set_precision_policy

    orig_x64 = bool(jax.config.read("jax_enable_x64"))
    try:
        jax.config.update("jax_enable_x64", False)
        monkeypatch.setenv("JAXFNE_STRICT", "1")
        with pytest.raises(ValueError, match="float64"):
            set_precision_policy(dtype="float64", enable_x64=False)

        def fail_update(name, value):
            if name == "jax_enable_x64":
                raise RuntimeError("locked")

        monkeypatch.setattr(jax.config, "update", fail_update)
        with pytest.raises(RuntimeError, match="locked"):
            set_precision_policy(dtype="float64", enable_x64=True)
    finally:
        monkeypatch.undo()
        jax.config.update("jax_enable_x64", orig_x64)


def test_private_cache_dir_normalizes_dotdot_without_creating_skipped_parent(tmp_path):
    skipped = tmp_path / "should_not_exist"
    target = skipped / ".." / "real_cache"
    result = compilation_cache._private_cache_dir(target)
    assert result == tmp_path / "real_cache"
    assert not skipped.exists()
    assert result.is_dir()


@pytest.mark.skipif(os.name != "posix", reason="symlinks")
def test_private_cache_dir_rejects_dangling_symlink_clearly(tmp_path):
    link = tmp_path / "dangling"
    os.symlink(tmp_path / "no_such_dir", link)
    with pytest.raises(FileNotFoundError, match="dangling symlink"):
        compilation_cache._private_cache_dir(link)


def test_enable_compilation_cache_rejects_overflow_min_compile_time_before_mutating(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(compilation_cache, "_filelock_available", lambda: True)
    options = (
        "jax_compilation_cache_dir",
        "jax_persistent_cache_min_compile_time_secs",
        "jax_compilation_cache_max_size",
        "jax_enable_compilation_cache",
    )
    saved = {k: getattr(jax.config, k) for k in options}
    try:
        for bad in (float("nan"), float("inf"), float("-inf"), -1.0, 10**400, True):
            with pytest.raises(ValueError, match="min_compile_time_secs"):
                compilation_cache.enable_compilation_cache(
                    tmp_path / "c", min_compile_time_secs=bad
                )
            assert {k: getattr(jax.config, k) for k in options} == saved
            assert not (tmp_path / "c").exists()
    finally:
        for k, v in saved.items():
            jax.config.update(k, v)


def test_enable_compilation_cache_rolls_back_on_exception_and_uses_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(compilation_cache, "_filelock_available", lambda: True)
    assert hasattr(compilation_cache, "_CACHE_CONFIG_LOCK")
    options = (
        "jax_compilation_cache_dir",
        "jax_persistent_cache_min_compile_time_secs",
        "jax_compilation_cache_max_size",
        "jax_enable_compilation_cache",
    )
    saved = {k: getattr(jax.config, k) for k in options}
    real_update = jax.config.update
    calls = {"n": 0}

    def flaky_update(name, value):
        if name == "jax_compilation_cache_max_size" and calls["n"] == 0:
            calls["n"] += 1
            raise RuntimeError("boom on max size")
        return real_update(name, value)

    try:
        monkeypatch.setattr(jax.config, "update", flaky_update)
        with pytest.raises(RuntimeError, match="boom on max size"):
            compilation_cache.enable_compilation_cache(tmp_path / "c", max_size_bytes=123456)
        assert {k: getattr(jax.config, k) for k in options} == saved
    finally:
        monkeypatch.undo()
        for k, v in saved.items():
            real_update(k, v)


# --- augment_guards ---
# Focused guard tests for jaxfne.augment (isolation, validation, refusals).


def _tensor_with_delay_and_prob(n=10):
    def _layer(name):
        return nt.Layer(
            name=name,
            n_neurons=n,
            neuron_types=[nt.NeuronType.make("E"), nt.NeuronType.make("PV")],
        )

    def _conn(layer):
        return nt.InterConnection(
            source_layer=layer,
            source_neuron_type="E",
            target_layer=layer,
            target_neuron_type="PV",
            mechanism="AMPA",
            static=nt.StaticParams(g_mech={"AMPA": 1.0}, dT_ms=2.0),
            plastic=nt.PlasticParams(w_mech=2.0, H=1.0),
            delay_ms=1.0,
            probability=0.5,
        )

    a0 = nt.Area(
        name="A0",
        layers=[_layer("L4")],
        inter_connections=[_conn("L4")],
    )
    return nt.NeuronalTensor(areas=[a0], name="aug_guards")


def _single_layer_tensor(neuron_types, n=10):
    layer = nt.Layer(name="L4", n_neurons=n, neuron_types=neuron_types)
    area = nt.Area(name="V1", layers=[layer])
    return nt.NeuronalTensor(areas=[area], name="aug_nt_guards")


def _duplicate_area_tensor():
    def _area():
        layer = nt.Layer(
            name="L4",
            n_neurons=10,
            neuron_types=[nt.NeuronType.make("E"), nt.NeuronType.make("PV")],
        )
        conn = nt.InterConnection(
            source_layer="L4",
            source_neuron_type="E",
            target_layer="L4",
            target_neuron_type="PV",
            mechanism="AMPA",
            static=nt.StaticParams(g_mech={"AMPA": 1.0}, dT_ms=2.0),
            plastic=nt.PlasticParams(w_mech=2.0, H=1.0),
            delay_ms=1.0,
            probability=0.5,
        )
        return nt.Area(name="V1", layers=[layer], inter_connections=[conn])

    return nt.NeuronalTensor(areas=[_area(), _area()], name="dup_area")


def test_thetax_g_only_ignores_untouched_invalid_dt():
    tensor = _tensor_with_delay_and_prob()
    tensor.areas[0].inter_connections[0].static.dT_ms = -1.0
    out, record = augment(tensor, AugmentationSpec(transforms=[ThetaX(g_factor=2.0)]))
    assert out.areas[0].inter_connections[0].static.g_mech["AMPA"] == pytest.approx(2.0)
    assert out.areas[0].inter_connections[0].static.dT_ms == -1.0
    assert [e.address for e in record.changes] == ["A0/inter/0.static.g_mech.AMPA"]


def test_thetac_delay_only_ignores_untouched_invalid_probability():
    tensor = _tensor_with_delay_and_prob()
    tensor.areas[0].inter_connections[0].probability = 1.5
    out, record = augment(tensor, AugmentationSpec(transforms=[ThetaC(delay_factor=2.0)]))
    assert out.areas[0].inter_connections[0].delay_ms == pytest.approx(2.0)
    assert out.areas[0].inter_connections[0].probability == 1.5
    assert [e.address for e in record.changes] == ["A0/inter/0.delay_ms"]


def test_thetac_probability_only_ignores_untouched_invalid_delay():
    tensor = _tensor_with_delay_and_prob()
    tensor.areas[0].inter_connections[0].delay_ms = -1.0
    out, record = augment(
        tensor, AugmentationSpec(transforms=[ThetaC(probability_factor=0.5)])
    )
    assert out.areas[0].inter_connections[0].probability == pytest.approx(0.25)
    assert out.areas[0].inter_connections[0].delay_ms == -1.0
    assert [e.address for e in record.changes] == ["A0/inter/0.probability"]


def test_thetax_and_thetac_still_refuse_invalid_requested_fields():
    tensor = _tensor_with_delay_and_prob()
    tensor.areas[0].inter_connections[0].static.dT_ms = -1.0
    with pytest.raises(ValueError, match="A0/inter/0.static.dT_ms"):
        augment(tensor, AugmentationSpec(transforms=[ThetaX(tau_factor=2.0)]))

    tensor = _tensor_with_delay_and_prob()
    tensor.areas[0].inter_connections[0].delay_ms = -1.0
    with pytest.raises(ValueError, match="A0/inter/0.delay_ms"):
        augment(tensor, AugmentationSpec(transforms=[ThetaC(delay_factor=2.0)]))

    tensor = _tensor_with_delay_and_prob()
    tensor.areas[0].inter_connections[0].probability = 1.5
    with pytest.raises(ValueError, match="A0/inter/0.probability"):
        augment(tensor, AugmentationSpec(transforms=[ThetaC(probability_factor=0.5)]))


def test_scale_n_refuses_duplicate_neuron_types():
    tensor = _single_layer_tensor(
        [nt.NeuronType.make("E", fraction=0.5), nt.NeuronType.make("E", fraction=0.5)]
    )
    with pytest.raises(ValueError, match="duplicate NeuronType"):
        augment(tensor, AugmentationSpec(transforms=[ScaleN(factor=2)]))


def test_scale_n_refuses_partial_neuron_type_fractions():
    tensor = _single_layer_tensor(
        [nt.NeuronType.make("E", fraction=0.7), nt.NeuronType.make("PV")]
    )
    with pytest.raises(ValueError, match="partial NeuronType.fraction"):
        augment(tensor, AugmentationSpec(transforms=[ScaleN(factor=2)]))


def test_geometry_refuses_nonfinite_resulting_pose():
    tensor = _tensor_with_delay_and_prob()
    tensor.areas[0].pose.translation = (1e308, 0.0, 0.0)
    with pytest.raises(ValueError, match="not finite"):
        augment(
            tensor,
            AugmentationSpec(
                transforms=[
                    GeometryTransform(
                        pose_edits=[PoseEdit(area="A0", translation_scale=10.0)]
                    )
                ]
            ),
        )

    tensor = _tensor_with_delay_and_prob()
    tensor.areas[0].pose.rotation_deg = 1e308
    with pytest.raises(ValueError, match="not finite"):
        augment(
            tensor,
            AugmentationSpec(
                transforms=[
                    GeometryTransform(
                        pose_edits=[PoseEdit(area="A0", rotation_deg=1e308)]
                    )
                ]
            ),
        )

    tensor = _tensor_with_delay_and_prob()
    tensor.areas[0].pose.translation = (1e308, 0.0, 0.0)
    with pytest.raises(ValueError, match="not finite"):
        augment(
            tensor,
            AugmentationSpec(
                transforms=[
                    GeometryTransform(
                        pose_edits=[PoseEdit(area="A0", translation=(1e308, 0.0, 0.0))]
                    )
                ]
            ),
        )


@pytest.mark.parametrize("bad_kv", [-1, -100, True, False, np.bool_(True), 1.5, "1"])
def test_augmentation_spec_refuses_bad_kv(bad_kv):
    with pytest.raises(ValueError, match="k_v"):
        AugmentationSpec(k_v=bad_kv)


def test_augmentation_spec_accepts_zero_and_numpy_int_kv():
    assert AugmentationSpec(k_v=0).k_v == 0
    assert AugmentationSpec(k_v=np.int64(7)).k_v == 7


def test_augmentation_spec_digest_normalizes_negative_zero():
    assert (
        AugmentationSpec(transforms=[H0(offset=-0.0)]).digest()
        == AugmentationSpec(transforms=[H0(offset=0.0)]).digest()
    )
    assert (
        AugmentationSpec(transforms=[H0(jitter=-0.0)]).digest()
        == AugmentationSpec(transforms=[H0(jitter=0.0)]).digest()
    )
    assert (
        AugmentationSpec(transforms=[ThetaC(delay_jitter=-0.0)]).digest()
        == AugmentationSpec(transforms=[ThetaC(delay_jitter=0.0)]).digest()
    )
    assert (
        AugmentationSpec(transforms=[ThetaX(g_jitter=-0.0)]).digest()
        == AugmentationSpec(transforms=[ThetaX(g_jitter=0.0)]).digest()
    )
    assert (
        AugmentationSpec(transforms=[W0(jitter=-0.0)]).digest()
        == AugmentationSpec(transforms=[W0(jitter=0.0)]).digest()
    )
    neg_geom = GeometryTransform(
        pose_edits=[PoseEdit(area="A0", translation=(-0.0, 0.0, -0.0), rotation_deg=-0.0)],
        range_edits=[RangeEdit(area="A0", layer="L4", x_range=(-0.0, 1.0))],
    )
    pos_geom = GeometryTransform(
        pose_edits=[PoseEdit(area="A0", translation=(0.0, 0.0, 0.0), rotation_deg=0.0)],
        range_edits=[RangeEdit(area="A0", layer="L4", x_range=(0.0, 1.0))],
    )
    assert (
        AugmentationSpec(transforms=[neg_geom]).digest()
        == AugmentationSpec(transforms=[pos_geom]).digest()
    )


def test_thetac_positive_delay_underflow_to_zero_refused():
    tensor = _tensor_with_delay_and_prob()
    tensor.areas[0].inter_connections[0].delay_ms = 1e-320
    with pytest.raises(ValueError, match="A0/inter/0.delay_ms"):
        augment(tensor, AugmentationSpec(transforms=[ThetaC(delay_factor=1e-10)]))


def test_thetac_zero_delay_remains_zero():
    tensor = _tensor_with_delay_and_prob()
    tensor.areas[0].inter_connections[0].delay_ms = 0.0
    out, record = augment(tensor, AugmentationSpec(transforms=[ThetaC(delay_factor=2.0)]))
    assert out.areas[0].inter_connections[0].delay_ms == 0.0
    assert math.isfinite(out.areas[0].inter_connections[0].delay_ms)
    assert record.changes == ()


@pytest.mark.parametrize("bad_bool", [True, False, np.bool_(True), np.bool_(False)])
def test_stored_bool_values_refused_across_axes(bad_bool):
    tensor = _tensor_with_delay_and_prob()
    tensor.areas[0].inter_connections[0].plastic.w_mech = bad_bool
    with pytest.raises(ValueError, match="w_mech"):
        augment(tensor, AugmentationSpec(transforms=[W0(factor=2.0)]))

    tensor = _tensor_with_delay_and_prob()
    tensor.areas[0].inter_connections[0].static.g_mech["AMPA"] = bad_bool
    with pytest.raises(ValueError, match="g_mech"):
        augment(tensor, AugmentationSpec(transforms=[ThetaX(g_factor=2.0)]))

    tensor = _tensor_with_delay_and_prob()
    tensor.areas[0].inter_connections[0].static.dT_ms = bad_bool
    with pytest.raises(ValueError, match="dT_ms"):
        augment(tensor, AugmentationSpec(transforms=[ThetaX(tau_factor=2.0)]))

    tensor = _tensor_with_delay_and_prob()
    tensor.areas[0].inter_connections[0].delay_ms = bad_bool
    with pytest.raises(ValueError, match="delay_ms"):
        augment(tensor, AugmentationSpec(transforms=[ThetaC(delay_factor=2.0)]))

    tensor = _tensor_with_delay_and_prob()
    tensor.areas[0].inter_connections[0].probability = bad_bool
    with pytest.raises(ValueError, match="probability"):
        augment(tensor, AugmentationSpec(transforms=[ThetaC(probability_factor=0.5)]))

    tensor = _tensor_with_delay_and_prob()
    tensor.areas[0].inter_connections[0].plastic.H = bad_bool
    with pytest.raises(ValueError, match="stored H"):
        augment(tensor, AugmentationSpec(transforms=[H0(offset=0.5)]))


def test_duplicate_area_names_refused_in_geometry_and_connection_axes():
    tensor = _duplicate_area_tensor()
    specs = [
        AugmentationSpec(
            transforms=[GeometryTransform(pose_edits=[PoseEdit(area="V1", translation=(1.0, 0.0, 0.0))])]
        ),
        AugmentationSpec(transforms=[W0(factor=2.0)]),
        AugmentationSpec(transforms=[ThetaX(g_factor=2.0)]),
        AugmentationSpec(transforms=[ThetaC(delay_factor=2.0)]),
        AugmentationSpec(transforms=[H0(offset=0.5)]),
    ]
    for spec in specs:
        with pytest.raises(ValueError, match="duplicate Area name"):
            augment(tensor, spec)


def test_huge_int_raises_value_error_not_overflow():
    huge = 10**400
    for maker in (
        lambda: ScaleN(factor=huge),
        lambda: PoseEdit(area="A0", rotation_deg=huge),
        lambda: PoseEdit(area="A0", translation_scale=huge),
        lambda: PoseEdit(area="A0", translation=(huge, 0.0, 0.0)),
        lambda: RangeEdit(area="A0", layer="L4", x_range=(0.0, huge)),
        lambda: ThetaC(delay_factor=huge),
        lambda: ThetaC(delay_jitter=huge),
        lambda: ThetaX(g_factor=huge),
        lambda: ThetaX(tau_jitter=huge),
        lambda: W0(factor=huge),
        lambda: W0(jitter=huge),
        lambda: H0(offset=huge),
        lambda: H0(jitter=huge),
    ):
        with pytest.raises(ValueError):
            maker()

    tensor = _tensor_with_delay_and_prob()
    tensor.areas[0].inter_connections[0].plastic.w_mech = huge
    with pytest.raises(ValueError, match="w_mech"):
        augment(tensor, AugmentationSpec(transforms=[W0(factor=2.0)]))

    tensor = _tensor_with_delay_and_prob()
    tensor.areas[0].inter_connections[0].probability = huge
    with pytest.raises(ValueError, match="probability"):
        augment(tensor, AugmentationSpec(transforms=[ThetaC(probability_factor=0.5)]))

    tensor = _tensor_with_delay_and_prob()
    tensor.areas[0].inter_connections[0].plastic.H = huge
    with pytest.raises(ValueError, match="stored H"):
        augment(tensor, AugmentationSpec(transforms=[H0(offset=0.5)]))
