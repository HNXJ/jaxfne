"""Guard and regression tests for ``jaxfne.bridges``.

Covers mixed-state recording selection, temporary recording cleanup,
HH ionic-current unit labels, upward-crossing spike detection,
parameter/source/position validation, x64 dtype preservation, and
traced JIT compatibility.
"""

from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

import jaxfne.bridges as bridges
from jaxfne.bridges import (
    JaxleyBridge,
    JaxleyTraceSpec,
    _normalize_trace_layout,
    _reconstruct_hh_ionic_current,
    hh_numpy_reference_trace,
    jaxley_trace_to_signals,
)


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

    monkeypatch.setattr(bridges, "require_jaxley", lambda: SimpleNamespace(integrate=_fake_integrate))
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
        bridges, "require_jaxley", lambda: SimpleNamespace(integrate=lambda *a, **k: raw_rec)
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
        bridges,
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
    monkeypatch.setattr(bridges, "require_jaxley", lambda: fake_jx)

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
    monkeypatch.setattr(bridges, "require_jaxley", lambda: fake_jx_err)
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
    monkeypatch.setattr(bridges, "require_jaxley", lambda: fake_jx)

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
    monkeypatch.setattr(bridges, "require_jaxley", lambda: fake_jx)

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
    monkeypatch.setattr(bridges, "require_jaxley", lambda: fake_jx)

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
    monkeypatch.setattr(bridges, "require_jaxley", lambda: fake_jx)

    with pytest.raises(ValueError, match="positions"):
        JaxleyBridge(model=mod).simulate_laminar_field(
            duration_ms=3.0, dt_ms=1.0, n_contacts=4, positions=bad_positions
        )
