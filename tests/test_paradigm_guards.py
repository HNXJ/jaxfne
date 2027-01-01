"""Falsifiable guard tests for jaxfne.paradigm validation and serialization."""

from __future__ import annotations

import functools
import json

import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne import paradigm as _sp


@functools.lru_cache(maxsize=1)
def _sailor_model():
    from jaxfne import neuronal_tensor as nt

    def conn(src, dst, mech):
        return nt.InterConnection(
            source_layer="L",
            source_neuron_type=src,
            target_layer="L",
            target_neuron_type=dst,
            mechanism=mech,
            static=nt.StaticParams(dT_ms=5.0),
        )

    tensor = nt.NeuronalTensor(
        name="paradigm-guards-sailor",
        areas=[
            nt.Area(
                name="A",
                layers=[
                    nt.Layer(
                        name="L",
                        n_neurons=10,
                        neuron_types=[
                            nt.NeuronType.make("E", fraction=0.8),
                            nt.NeuronType.make("PV", fraction=0.2),
                        ],
                    )
                ],
                inter_connections=[
                    conn("E", "E", "AMPA"),
                    conn("E", "PV", "AMPA"),
                    conn("PV", "E", "GABA_A"),
                    conn("PV", "PV", "GABA_A"),
                ],
            )
        ],
    )
    return jtfne.construct(
        tensor,
        nt.RuntimeConfiguration(seed=0, dt_ms=1.0, emitter="lif", duration_ms=20.0),
    )


def _valid_encoder(n: int = 10):
    return _sp.SailorTonicEncoder(
        b=np.zeros(n, np.float32),
        g=np.ones(n, np.float32),
        d0=1.0,
    )


# --- H3: coop_omission_oddball_paradigm is_omission native bool ----------------


def test_coop_is_omission_is_native_python_bool():
    """Passing np.float64 omission_prob must still store native Python bool (never np.bool_)."""
    p = jtfne.coop_omission_oddball_paradigm(
        duration_ms=2000.0,
        freq_hz=5.0,
        omission_prob=np.float64(0.5),
        pre_stimulus_buffer_ms=100.0,
        seed=0,
    )
    events = p.conditions[0].events
    stim_events = [e for e in events if e.onset_ms > 0.0]
    assert stim_events, "fixture must contain stimulus events"
    for evt in stim_events:
        assert type(evt.is_omission) is bool, (
            f"expected native bool, got {type(evt.is_omission).__name__}"
        )
        assert type(evt.to_dict()["is_omission"]) is bool
    payload = json.loads(json.dumps(p.to_dict(), allow_nan=False))
    for evt_d in payload["conditions"][0]["events"]:
        assert type(evt_d["is_omission"]) is bool


# --- M9: general_sequential_oddball_paradigm ----------------------------------


@pytest.mark.parametrize("empty_labels", [(), []])
def test_general_sequential_empty_sequence_event_labels_refused(empty_labels):
    """Explicit empty sequence_event_labels must raise instead of falling back to event_windows."""
    with pytest.raises(ValueError, match="sequence_event_label"):
        jtfne.general_sequential_oddball_paradigm(
            event_windows={"p1": (0.0, 100.0)},
            sequence_event_labels=empty_labels,
            conditions={"A": ("A",)},
        )


def test_general_sequential_bare_str_sequence_event_labels_refused():
    """Bare string sequence_event_labels must be refused instead of iterating characters."""
    with pytest.raises(TypeError, match="sequence_event_labels"):
        jtfne.general_sequential_oddball_paradigm(
            event_windows={"p1": (0.0, 100.0)},
            sequence_event_labels="p1",
            conditions={"A": ("A",)},
        )


def test_general_sequential_fx_label_collision_refused():
    """Sequence label 'fx' collides with reserved fixation code 10 and must be refused."""
    with pytest.raises(ValueError, match="fx"):
        jtfne.general_sequential_oddball_paradigm(
            event_windows={"fx": (0.0, 100.0)},
            sequence_event_labels=("fx",),
            conditions={"c": ("A",)},
        )


def test_general_sequential_event_windows_str_key_collision_refused():
    """Distinct keys that collide after str() must raise ValueError."""
    with pytest.raises(ValueError, match="collid"):
        jtfne.general_sequential_oddball_paradigm(
            event_windows={1: (0.0, 100.0), "1": (100.0, 200.0)},
            sequence_event_labels=("1",),
            conditions={"c": ("A",)},
        )


def test_general_sequential_static_events_unexpected_error_propagates(monkeypatch):
    """Only TypeError/ValueError fall back to repr for static_events; other errors propagate."""

    def _boom(spec):
        raise RuntimeError("unexpected-static-boom")

    monkeypatch.setitem(
        _sp.general_sequential_oddball_paradigm.__globals__, "json_safe", _boom
    )
    with pytest.raises(RuntimeError, match="unexpected-static-boom"):
        jtfne.general_sequential_oddball_paradigm(
            event_windows={"p1": (0.0, 100.0)},
            sequence_event_labels=("p1",),
            conditions={"c": ("A",)},
            static_events={"fix": {"stimulus": "fix"}},
        )


def test_general_sequential_explicit_event_missing_label_refused():
    """Explicit event mappings in general_sequential_oddball_paradigm must carry 'label'."""
    with pytest.raises(ValueError, match="label"):
        jtfne.general_sequential_oddball_paradigm(
            event_windows={"p1": (0.0, 100.0)},
            conditions=[
                {
                    "name": "missing_label",
                    "events": [{"onset_ms": 0.0, "duration_ms": 100.0, "stimulus": "A"}],
                }
            ],
        )


# --- M10: coop_omission_oddball_paradigm --------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"freq_hz": 0.0},
        {"freq_hz": -5.0},
        {"freq_hz": float("nan")},
        {"freq_hz": float("inf")},
        {"freq_hz": True},
        {"freq_hz": 25.0},  # period 40ms < event_dur_ms 50ms
        {"freq_hz": 1e-320},  # 1000.0 / freq_hz overflows to inf
        {"omission_prob": -0.01},
        {"omission_prob": 1.01},
        {"omission_prob": float("nan")},
        {"omission_prob": True},
        {"duration_ms": 0.0},
        {"duration_ms": -100.0},
        {"duration_ms": float("inf")},
        {"duration_ms": False},
        {"dt_ms": 0.0},
        {"dt_ms": -0.5},
        {"dt_ms": float("nan")},
        {"dt_ms": True},
        {"pre_stimulus_buffer_ms": -1.0},
        {"pre_stimulus_buffer_ms": float("nan")},
        {"pre_stimulus_buffer_ms": True},
        {"standard_amplitude": float("nan")},
        {"standard_amplitude": float("inf")},
        {"standard_amplitude": True},
    ],
)
def test_coop_omission_oddball_refuses_bad_params(kwargs):
    with pytest.raises(ValueError):
        jtfne.coop_omission_oddball_paradigm(**kwargs)


def test_coop_omission_position_reflects_sampled_events():
    """omission_position must be None when omission_prob > 0 drew zero actual omissions."""
    # Single pulse: with seed=0 and small omission_prob, draw is not omitted.
    found_zero_omission = False
    for seed in range(20):
        p = jtfne.coop_omission_oddball_paradigm(
            duration_ms=400.0,
            freq_hz=5.0,
            omission_prob=0.05,
            pre_stimulus_buffer_ms=100.0,
            seed=seed,
        )
        cond = p.conditions[0]
        if not any(e.is_omission for e in cond.events):
            assert cond.omission_position is None
            found_zero_omission = True
            break
    assert found_zero_omission, "fixture must hit at least one zero-omission draw"


# --- M11: evoked_l4_drive_paradigm --------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"pre_stimulus_buffer_ms": -1.0},
        {"pre_stimulus_buffer_ms": float("nan")},
        {"pre_stimulus_buffer_ms": True},
        {"l4_onset_ms": -10.0},
        {"l4_onset_ms": float("inf")},
        {"l4_onset_ms": True},
        {"l4_duration_ms": 0.0},
        {"l4_duration_ms": -5.0},
        {"l4_duration_ms": float("nan")},
        {"l4_duration_ms": True},
        {"l4_amplitude": float("nan")},
        {"l4_amplitude": float("-inf")},
        {"l4_amplitude": False},
        {"post_stimulus_buffer_ms": -1.0},
        {"post_stimulus_buffer_ms": float("inf")},
        {"post_stimulus_buffer_ms": True},
    ],
)
def test_evoked_l4_drive_refuses_bad_params(kwargs):
    with pytest.raises(ValueError):
        jtfne.evoked_l4_drive_paradigm(**kwargs)


# --- M11: omission_oddball_paradigm -------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"omission_position": "other"},
        {"standard_duration_ms": 0.0},
        {"standard_duration_ms": float("nan")},
        {"standard_duration_ms": True},
        {"deviant_duration_ms": -1.0},
        {"deviant_duration_ms": float("inf")},
        {"deviant_duration_ms": False},
        {"pre_stimulus_buffer_ms": -1.0},
        {"pre_stimulus_buffer_ms": float("nan")},
        {"pre_stimulus_buffer_ms": True},
        {"post_stimulus_buffer_ms": -1.0},
        {"post_stimulus_buffer_ms": float("inf")},
        {"post_stimulus_buffer_ms": True},
        {"standard_drive_amplitude": True},
        {"deviant_drive_amplitude": False},
        {"standard_drive_amplitude": np.bool_(True)},
    ],
)
def test_omission_oddball_refuses_bad_params(kwargs):
    base = {"deviant_drive_amplitude": 10.0}
    base.update(kwargs)
    with pytest.raises(ValueError):
        jtfne.omission_oddball_paradigm(**base)


# --- M11: SailorWhiteNoise / SailorConfig / sailor_decode / rollout -----------


@pytest.mark.parametrize("sigma", [float("nan"), float("inf"), True, np.bool_(True)])
def test_sailor_white_noise_refuses_bad_sigma(sigma):
    with pytest.raises(ValueError):
        _sp.SailorWhiteNoise(sigma=sigma)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_dim": True, "dt": 0.1},
        {"n_dim": 2, "n_act": False, "dt": 0.1},
        {"n_dim": 2, "n_act": 1.5, "dt": 0.1},
        {"n_dim": 2, "dt": float("nan")},
        {"n_dim": 2, "dt": float("inf")},
        {"n_dim": 2, "dt": True},
        {"n_dim": 2, "dt": 0.1, "damping": float("nan")},
        {"n_dim": 2, "dt": 0.1, "damping": float("inf")},
        {"n_dim": 2, "dt": 0.1, "damping": True},
        {"n_dim": 2, "dt": 0.1, "actuator": np.array([[1.0, float("nan")], [0.0, 1.0]])},
        {"n_dim": 2, "dt": 0.1, "actuator": np.array([[True, False], [False, True]])},
        {"n_dim": 2, "dt": 0.1, "actuator": [[True, 0.0], [0.0, 1.0]]},
        {"n_dim": 2, "dt": 0.1, "actuator": np.array([[True, 0.0], [0.0, 1.0]], dtype=object)},
        {"n_dim": 2, "dt": 0.1, "actuator": [[np.array(True), 0.0], [0.0, 1.0]]},
        {"n_dim": 2, "dt": 0.1, "actuator": [[1e40, 0.0], [0.0, 1.0]]},
        {"n_dim": 2, "dt": 0.1, "target": np.array([0.0, float("inf")])},
        {"n_dim": 2, "dt": 0.1, "target": np.array([True, False])},
        {"n_dim": 2, "dt": 0.1, "target": [True, 0.0]},
        {"n_dim": 2, "dt": 0.1, "target": np.array([np.bool_(False), 1.0], dtype=object)},
        {"n_dim": 2, "dt": 0.1, "target": [1e40, 0.0]},
        {"n_dim": np.array(True), "dt": 0.1},
    ],
)
def test_sailor_config_refuses_bad_params(kwargs):
    with pytest.raises(ValueError):
        _sp.SailorConfig(**kwargs)


@pytest.mark.parametrize("f0", [float("nan"), float("inf"), True, np.bool_(False)])
def test_sailor_decode_refuses_bad_f0(f0):
    with pytest.raises(ValueError):
        _sp.sailor_decode(np.array([1, 0, 0, 0]), f0)


@pytest.mark.parametrize(
    "override",
    [
        {"f0": float("nan")},
        {"f0": True},
        {"dt_ms": 0.0},
        {"dt_ms": -1.0},
        {"dt_ms": float("nan")},
        {"dt_ms": True},
        {"control_ms": 0.0},
        {"control_ms": float("inf")},
        {"control_ms": True},
        {"n_intervals": 0},
        {"n_intervals": True},
        {"motor_idx": (True, 1, 2, 3)},
        {"motor_idx": (0.0, 1, 2, 3)},
        {"motor_idx": "0123"},
        {"enc_bad_g": True},
    ],
)
def test_sailor_neural_rollout_refuses_bad_params(override):
    cfg = _sp.SailorConfig(n_dim=2, dt=0.02, damping=0.5)
    enc = _valid_encoder(10)
    if override.get("enc_bad_g"):
        enc = _sp.SailorTonicEncoder(
            b=np.zeros(10, np.float32),
            g=np.zeros(5, np.float32),
            d0=1.0,
        )
    kw = dict(motor_idx=(0, 1, 2, 3), f0=1.0, n_intervals=1, seed=0)
    kw.update({k: v for k, v in override.items() if k != "enc_bad_g"})
    with pytest.raises(ValueError):
        _sp.sailor_neural_rollout(_sailor_model(), cfg, enc, **kw)


# --- Safe LOW checks ----------------------------------------------------------


@pytest.mark.parametrize(
    "pair",
    [
        (float("nan"), 1.0),
        (0.0, float("inf")),
        (10.0, 5.0),
        (True, 10.0),
        (0.0, False),
    ],
)
def test_normalize_window_pair_refuses_bad_windows(pair):
    with pytest.raises(ValueError):
        _sp._normalize_window_pair(pair, label="w")


def test_coerce_paradigm_event_refuses_bare_str_omission_tokens():
    with pytest.raises(TypeError, match="omission_tokens"):
        _sp._coerce_paradigm_event(
            {"label": "p1", "onset_ms": 0.0, "duration_ms": 10.0},
            sequence_token="m",
            omission_tokens="omit",
        )


@pytest.mark.parametrize(
    "event",
    [
        {"label": "p1", "onset_ms": float("nan")},
        {"label": "p1", "onset_ms": True},
        {"label": "p1", "duration_ms": float("inf")},
        {"label": "p1", "duration_ms": False},
        {"label": "p1", "code": True},
        {"label": "p1", "code": 1.5},
    ],
)
def test_coerce_paradigm_event_refuses_bad_numeric_fields(event):
    with pytest.raises(ValueError):
        _sp._coerce_paradigm_event(event)
