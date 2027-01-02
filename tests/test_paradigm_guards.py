"""Tests of paradigm guards, merged from 3 files; each part starts with its old file name."""
from __future__ import annotations

import ast
import functools
import importlib.util
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

import jaxfne as jtfne
from jaxfne import paradigm as _sp
from jaxfne.tutorial_utils import (
    _laminar_match_mask,
    _normalize_row,
    absolute_band_power,
    build_laminar_column,
    export_tutorial_artifacts,
    hann_absolute_psd,
    kappa_synchrony,
    log_log_power_law_exponent,
    make_laminar_column_config,
    make_stimulus,
    population_rate_hz,
    select_cells,
    simulate_laminar_trials,
    spectrolaminar_from_trials,
    spectrolaminar_motif_score,
    summarize_spectrolaminar_similarity,
    tune_laminar_agsdr,
)
from scripts.internal.publication import (
    fig01_protocol,
    fig02_04_protocol,
    fig05_protocol,
    fig06_evidence,
    fig06_protocol,
    fig07_evidence,
    fig07_protocol,
)

# --- paradigm_guards ---
# Falsifiable guard tests for jaxfne.paradigm validation and serialization.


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


# --- tutorial_utils_guards ---
# Regression tests for validation and edge-case guards in jaxfne.tutorial_utils.


def _bad_scalar_cases():
    return [
        True,
        False,
        np.bool_(True),
        np.array(True),
        jnp.bool_(True),
        10**400,
        1 + 2j,
        "12",
        b"12",
        bytearray(b"12"),
        np.str_("12"),
        np.bytes_(b"12"),
        np.array("12"),
        np.array(b"12"),
        np.array(1.0, dtype=object),
        np.array(1 + 2j),
        np.array([1.0]),
        float("nan"),
        float("inf"),
        float("-inf"),
    ]


def _small_cfg(**kwargs):
    defaults = dict(
        areas=("V1", "V4"),
        cell_types=("E", "PV"),
        n_neuron_per_column=12,
        duration_ms=20.0,
        dt_ms=0.5,
        n_trials=1,
        n_contacts=4,
        freq_count=8,
    )
    defaults.update(kwargs)
    return make_laminar_column_config(**defaults)


class TestLaminarMatchMask:
    def test_empty_layers_or_cell_types_matches_zero_cells(self):
        cfg = _small_cfg()
        model = build_laminar_column(cfg)
        df = model["neurons"]
        assert int(_laminar_match_mask(df, layers=()).sum()) == 0
        assert int(_laminar_match_mask(df, layers=[]).sum()) == 0
        assert int(_laminar_match_mask(df, cell_types=()).sum()) == 0
        assert int(_laminar_match_mask(df, cell_types=[]).sum()) == 0
        # None still means "any"
        assert int(_laminar_match_mask(df, layers=None, cell_types=None).sum()) == len(df)


class TestValidateCellTypeIzhParams:
    @pytest.mark.parametrize("key", ["noise", "drive", "a", "b", "c", "d"])
    @pytest.mark.parametrize("bad", _bad_scalar_cases())
    def test_rejects_invalid_scalars(self, key, bad):
        with pytest.raises(ValueError):
            make_laminar_column_config(cell_type_izh_params={"E": {key: bad}})

    def test_rejects_negative_noise(self):
        with pytest.raises(ValueError, match="noise must be nonnegative"):
            make_laminar_column_config(cell_type_izh_params={"E": {"noise": -1e-6}})


class TestMakeStimulus:
    def test_unknown_kind_raises(self):
        with pytest.raises(ValueError, match="[Uu]nsupported stimulus kind"):
            make_stimulus(kind="unknown_wave")

    @pytest.mark.parametrize("period_ms", [0.0, -5.0, 0.01])
    def test_pulses_rejects_nonpositive_period_dt(self, period_ms):
        with pytest.raises(ValueError):
            make_stimulus(kind="pulses", dt_ms=0.5, pulse_period_ms=period_ms)

    def test_pulses_rejects_negative_width_dt(self):
        with pytest.raises(ValueError):
            make_stimulus(kind="pulses", dt_ms=0.5, pulse_period_ms=5.0, pulse_width_ms=-1.0)


class TestSummarizeSpectrolaminarSimilarity:
    def test_unknown_area_raises(self):
        cfg = _small_cfg()
        model = build_laminar_column(cfg)
        trials = simulate_laminar_trials(model, cfg, n_trials=1)
        with pytest.raises(ValueError, match="Unknown area"):
            summarize_spectrolaminar_similarity(trials, cfg, areas=("V1", "MT"))


class TestTuneLaminarAgsdr:
    def test_rejects_inverted_bounds(self):
        cfg = _small_cfg(areas=("V1",))
        model = build_laminar_column(cfg)
        with pytest.raises(ValueError, match="bounds"):
            tune_laminar_agsdr(
                model,
                cfg,
                parameters={"local_exc_gain": (2.0, 1.0)},
                generations=1,
                population_size=1,
            )

    def test_nonfinite_kappa_does_not_trap_nan_loss(self, monkeypatch):
        import jaxfne.tutorial_utils as tu

        cfg = _small_cfg(areas=("V1",))
        model = build_laminar_column(cfg)
        calls = {"n": 0}

        def _fake_kappa(spikes, dt_ms=0.1):
            calls["n"] += 1
            return float("nan") if calls["n"] == 1 else 0.1

        monkeypatch.setattr(tu, "kappa_synchrony", _fake_kappa)
        _, hist = tune_laminar_agsdr(
            model,
            cfg,
            target_rate_hz=8.0,
            generations=1,
            population_size=2,
            tune_duration_ms=20.0,
            seed=0,
        )
        losses = list(hist["loss"])
        assert np.all(np.isfinite(losses))
        assert losses[-1] < losses[0]

    def test_aggregates_across_all_tune_n_trials(self, monkeypatch):
        import jaxfne.tutorial_utils as tu

        cfg = _small_cfg(areas=("V1",))
        model = build_laminar_column(cfg)
        seen_rates = []

        def _fake_rate(spikes, dt_ms):
            seen_rates.append(spikes.shape)
            return 10.0

        def _fake_kappa(spikes, dt_ms=0.1):
            return 0.2

        monkeypatch.setattr(tu, "population_rate_hz", _fake_rate)
        monkeypatch.setattr(tu, "kappa_synchrony", _fake_kappa)
        tune_laminar_agsdr(
            model,
            cfg,
            generations=0,
            population_size=1,
            tune_duration_ms=20.0,
            tune_n_trials=3,
        )
        assert len(seen_rates) == 3


class TestKappaSynchrony:
    @pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
    def test_nonfinite_input_returns_nan(self, bad_val):
        spikes = np.array(
            [
                [1.0, 0.0, 1.0],
                [0.0, 1.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        spikes[1, 0] = bad_val
        assert np.isnan(kappa_synchrony(spikes))


class TestSpectrolaminarMotifScore:
    def test_rejects_non_1d_and_mismatched_lengths(self):
        with pytest.raises(ValueError):
            spectrolaminar_motif_score(np.ones((2, 2)), np.ones((2, 2)))
        with pytest.raises(ValueError):
            spectrolaminar_motif_score([1.0, 2.0, 3.0], [1.0, 2.0])

    @pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
    def test_nonfinite_inputs_return_nan(self, bad_val):
        assert np.isnan(spectrolaminar_motif_score([bad_val, 2.0], [1.0, 2.0]))
        assert np.isnan(spectrolaminar_motif_score([1.0, 2.0], [bad_val, 2.0]))
        assert np.isnan(spectrolaminar_motif_score([bad_val], [1.0]))


class TestSelectCells:
    @pytest.mark.parametrize("bad_frac", [-0.1, 1.1, float("nan"), float("inf"), True, "0.5"])
    def test_rejects_invalid_fraction(self, bad_frac):
        cfg = _small_cfg()
        model = build_laminar_column(cfg)
        with pytest.raises(ValueError):
            select_cells(model, fraction=bad_frac)

    @pytest.mark.parametrize("bad_max", [-1, True, 1.5])
    def test_rejects_invalid_max_cells(self, bad_max):
        cfg = _small_cfg()
        model = build_laminar_column(cfg)
        with pytest.raises(ValueError):
            select_cells(model, max_cells=bad_max)

    def test_empty_match_and_zero_fraction_return_empty(self):
        cfg = _small_cfg()
        model = build_laminar_column(cfg)
        assert select_cells(model, fraction=0.0).size == 0
        assert select_cells(model, area="NO_SUCH_AREA", fraction=0.5).size == 0
        assert select_cells(model, max_cells=0).size == 0


class TestSimulateLaminarTrialsGuards:
    @pytest.mark.parametrize("bad_trials", [0, -2, True, 1.5])
    def test_rejects_invalid_n_trials(self, bad_trials):
        cfg = _small_cfg(areas=("V1",))
        model = build_laminar_column(cfg)
        with pytest.raises(ValueError):
            simulate_laminar_trials(model, cfg, n_trials=bad_trials)

    def test_boolean_mask_and_reject_float_complex_target_cells(self):
        cfg = _small_cfg(areas=("V1",), duration_ms=10.0, dt_ms=0.5)
        model = build_laminar_column(cfg)
        n_neurons = len(model["neurons"])
        mask = np.zeros(n_neurons, dtype=bool)
        mask[0] = True
        stim = np.ones(20, dtype=np.float32)
        out = simulate_laminar_trials(model, cfg, stimulus=stim, target_cells=mask, n_trials=1)
        assert np.all(np.isfinite(out["voltage_mV"]))

        with pytest.raises(ValueError):
            simulate_laminar_trials(model, cfg, stimulus=stim, target_cells=np.array([0.5, 1.5]))
        with pytest.raises(ValueError):
            simulate_laminar_trials(model, cfg, stimulus=stim, target_cells=np.array([1 + 0j]))
        with pytest.raises(ValueError):
            simulate_laminar_trials(
                model, cfg, stimulus=stim, target_cells=np.zeros(n_neurons + 1, dtype=bool)
            )

    def test_overlapping_lesions_not_double_counted(self):
        cfg = _small_cfg(
            areas=("V1",),
            duration_ms=10.0,
            dt_ms=0.5,
            lesion_spec=(
                {"area": "V1", "layers": ("L4",), "cell_types": ("E",)},
                {"area": "V1", "layers": ("L4",), "cell_types": ("E",)},
            ),
        )
        model = build_laminar_column(cfg)
        expected = int(_laminar_match_mask(model["neurons"], "V1", ("L4",), ("E",)).sum())
        assert expected > 0
        out = simulate_laminar_trials(model, cfg, n_trials=1)
        assert out["n_lesioned"] == expected


class TestNormalizeRow:
    def test_rejects_nonfinite_and_negative_values(self):
        with pytest.raises(ValueError):
            _normalize_row([np.nan, 1.0])
        with pytest.raises(ValueError):
            _normalize_row([np.inf, 1.0])
        with pytest.raises(ValueError):
            _normalize_row([-0.1, 1.1])
        out = _normalize_row([1e-8, 3e-8])
        assert np.allclose(out, [0.25, 0.75], atol=1e-6)


class TestDtMsValidation:
    @pytest.mark.parametrize("bad_dt", [0.0, -0.1, *_bad_scalar_cases()])
    def test_rejects_invalid_dt_ms(self, bad_dt):
        spikes = np.zeros((10, 4))
        sig = np.zeros(16)
        with pytest.raises(ValueError):
            population_rate_hz(spikes, bad_dt)
        with pytest.raises(ValueError):
            hann_absolute_psd(sig, bad_dt)
        with pytest.raises(ValueError):
            absolute_band_power(sig, bad_dt, 1.0, 10.0)


class TestSpectrolaminarFromTrialsGuards:
    def test_empty_band_returns_nan_profiles(self):
        cfg = _small_cfg(areas=("V1",), freq_min_hz=1.0, freq_max_hz=10.0, freq_count=8)
        model = build_laminar_column(cfg)
        trials = simulate_laminar_trials(model, cfg, n_trials=1)
        _, spec = spectrolaminar_from_trials(
            trials,
            cfg,
            alpha_beta_range_hz=(200.0, 300.0),
            gamma_range_hz=(400.0, 500.0),
        )
        assert np.all(np.isnan(spec["alpha_beta"]))
        assert np.all(np.isnan(spec["gamma"]))

    @pytest.mark.parametrize("bad_dt", [0.0, -1.0, float("nan"), float("inf"), True])
    def test_rejects_invalid_cfg_dt_ms(self, bad_dt):
        cfg = _small_cfg(areas=("V1",))
        model = build_laminar_column(cfg)
        trials = simulate_laminar_trials(model, cfg, n_trials=1)
        import dataclasses

        bad_cfg = dataclasses.replace(cfg, dt_ms=bad_dt)
        with pytest.raises(ValueError):
            spectrolaminar_from_trials(trials, bad_cfg)


class TestExportTutorialArtifactsToJsonable:
    def test_handles_numpy_scalars_and_nonfinite_arrays(self, tmp_path: Path):
        cfg = _small_cfg(output_dir=tmp_path)
        metrics = {
            "flag": np.bool_(True),
            "count": np.int64(7),
            "val": np.float32(1.5),
            "bad": np.float64(np.nan),
            "label": np.str_("ok"),
            "raw_bytes": np.bytes_(b"hi"),
            "arr": np.array([1.0, np.nan, np.inf, -np.inf]),
            "nested": [float("nan"), np.array([True, False])],
        }
        paths = export_tutorial_artifacts(cfg, metrics_dict=metrics, output_dir=tmp_path)
        data = json.loads(Path(paths["metrics_path"]).read_text(encoding="utf-8"))
        assert data["flag"] is True
        assert type(data["count"]) is int and data["count"] == 7
        assert data["val"] == pytest.approx(1.5)
        assert data["bad"] is None
        assert data["label"] == "ok"
        assert data["raw_bytes"] == "hi"
        assert data["arr"] == [1.0, None, None, None]
        assert data["nested"] == [None, [True, False]]


class TestLowPriorityGuards:
    def test_log_log_power_law_exponent_guards(self):
        with pytest.raises(ValueError):
            log_log_power_law_exponent([1.0, 2.0], [1.0, 2.0, 3.0], (0.5, 5.0))
        # Fewer than 2 positive bins -> 0.0
        assert log_log_power_law_exponent([1.0, 2.0], [0.0, 1.0], (0.5, 5.0)) == 0.0
        assert log_log_power_law_exponent([1.0], [1.0], (0.5, 5.0)) == 0.0

    def test_hann_absolute_psd_guards(self):
        with pytest.raises(ValueError):
            hann_absolute_psd(np.array([1 + 1j, 2 + 0j, 3.0, 4.0]), 1.0)
        with pytest.raises(ValueError):
            hann_absolute_psd(np.array([]), 1.0)
        with pytest.raises(ValueError):
            hann_absolute_psd(np.array([1.0, 2.0]), 1.0, window="hann")

    def test_build_laminar_column_guards(self):
        cfg_bad = make_laminar_column_config(
            areas=("V1",),
            layer_count_frac={"L1": -0.1, "L2": 0.2, "L3": 0.2, "L4": 0.2, "L5": 0.2, "L6": 0.3},
        )
        with pytest.raises(ValueError):
            build_laminar_column(cfg_bad)
        cfg_zero = make_laminar_column_config(areas=("V1",), n_neuron_per_column=0)
        model_zero = build_laminar_column(cfg_zero)
        assert isinstance(model_zero["neurons"], pd.DataFrame)
        assert len(model_zero["neurons"]) == 0
        assert model_zero["positions_m"].shape == (0, 3)

    def test_make_laminar_column_config_area_x_rel_mismatch_raises(self):
        with pytest.raises(ValueError, match="area_x_rel"):
            make_laminar_column_config(areas=("V1", "V4"), area_x_rel=(-1.0, 0.0, 1.0))


# --- perf_internal_guards ---
# Regression guards for timeouts, strict JSON loading, and atomic writes.
REPO_ROOT = Path(__file__).resolve().parents[1]
BAD_JSON_PAYLOADS = [
    '{"a": NaN}',
    '{"a": Infinity}',
    '{"a": -Infinity}',
    '{"a": 1, "a": 2}',
    "[1, 2, 3]",
]


def _load_script(name: str, rel_path: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_payload(tmp_path: Path, name: str, payload: str) -> Path:
    path = tmp_path / name
    path.write_text(payload, encoding="utf-8")
    return path


# --- 1. scripts/benchmarks/scaling_benchmark.py ------------------------------
@pytest.mark.parametrize("runner_name", ["run_case_isolated", "run_sparse_case_isolated"])
def test_scaling_benchmark_sets_timeout_and_loads_valid_json(monkeypatch, runner_name: str):
    mod = _load_script("scaling_benchmark_guard_test", "scripts/benchmarks/scaling_benchmark.py")
    seen: list[dict] = []

    def fake_run(cmd, **kwargs):
        seen.append(kwargs)
        return types.SimpleNamespace(
            stdout='noise\n{"n_neurons": 4, "timings": {}, "total_ms": 1.0, "peak_rss_mb": 2.0}\n',
            stderr="",
            returncode=0,
        )

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    runner = getattr(mod, runner_name)
    if runner_name == "run_sparse_case_isolated":
        out = runner("sparse_case", 4, 0.5)
    else:
        out = runner("dense_case", 4)

    assert len(seen) == 1
    timeout = seen[0].get("timeout")
    assert isinstance(timeout, (int, float)) and timeout > 0
    assert out["case_name"] in {"sparse_case", "dense_case"}
    assert out["n_neurons"] == 4


@pytest.mark.parametrize("runner_name", ["run_case_isolated", "run_sparse_case_isolated"])
@pytest.mark.parametrize("payload", [*BAD_JSON_PAYLOADS, "", "   \n"])
def test_scaling_benchmark_rejects_bad_worker_json(monkeypatch, runner_name: str, payload: str):
    mod = _load_script("scaling_benchmark_bad_json_test", "scripts/benchmarks/scaling_benchmark.py")

    def fake_run(cmd, **kwargs):
        return types.SimpleNamespace(stdout=payload, stderr="", returncode=0)

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    runner = getattr(mod, runner_name)
    with pytest.raises(ValueError):
        if runner_name == "run_sparse_case_isolated":
            runner("sparse_case", 4, 0.5)
        else:
            runner("dense_case", 4)


# --- 2. scripts/perf/w11_scaling_atlas.py ------------------------------------
def test_w11_scaling_atlas_sets_timeout_and_loads_valid_json(monkeypatch, tmp_path: Path):
    mod = _load_script("w11_scaling_atlas_guard_test", "scripts/perf/w11_scaling_atlas.py")
    seen: list[dict] = []

    def fake_run(cmd, **kwargs):
        seen.append(kwargs)
        return types.SimpleNamespace(
            stdout='{"N": 10, "E": 0}\n',
            stderr="",
            returncode=0,
        )

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    out_file = tmp_path / "atlas.jsonl"
    rc = mod.main(["--out", str(out_file), "--ns", "10", "--ks", "0", "--backends", "dense"])
    assert rc == 0
    assert len(seen) == 1
    timeout = seen[0].get("timeout")
    assert isinstance(timeout, (int, float)) and timeout > 0
    loaded = json.loads(out_file.read_text(encoding="utf-8").strip())
    assert loaded["N"] == 10
    assert loaded["status"] == "ok"


@pytest.mark.parametrize("payload", [*BAD_JSON_PAYLOADS, "", "   \n"])
def test_w11_scaling_atlas_rejects_bad_cell_json(monkeypatch, tmp_path: Path, payload: str):
    mod = _load_script("w11_scaling_atlas_bad_json_test", "scripts/perf/w11_scaling_atlas.py")

    def fake_run(cmd, **kwargs):
        return types.SimpleNamespace(stdout=payload, stderr="", returncode=0)

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    out_file = tmp_path / "atlas.jsonl"
    with pytest.raises(ValueError):
        mod.main(["--out", str(out_file), "--ns", "10", "--ks", "0", "--backends", "dense"])


# --- 3. scripts/replications/run_foundational_suite.py -----------------------
def test_run_foundational_suite_git_sha_sets_timeout(monkeypatch):
    mod = _load_script("run_foundational_suite_guard_test", "scripts/replications/run_foundational_suite.py")
    seen: list[dict] = []

    def fake_run(cmd, **kwargs):
        seen.append(kwargs)
        return types.SimpleNamespace(stdout="abc1234\n", stderr="", returncode=0)

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    assert mod._git_sha() == "abc1234"
    assert len(seen) == 1
    timeout = seen[0].get("timeout")
    assert isinstance(timeout, (int, float)) and timeout > 0


def test_run_foundational_suite_write_scorecard_atomic(monkeypatch, tmp_path: Path):
    mod = _load_script("run_foundational_suite_atomic_test", "scripts/replications/run_foundational_suite.py")
    fsync_calls: list[int] = []
    replace_calls: list[tuple[Path, Path]] = []
    real_fsync = os.fsync
    real_replace = os.replace

    def spy_fsync(fd: int) -> None:
        fsync_calls.append(fd)
        real_fsync(fd)

    def spy_replace(src, dst) -> None:
        replace_calls.append((Path(src), Path(dst)))
        real_replace(src, dst)

    monkeypatch.setattr(mod.os, "fsync", spy_fsync)
    monkeypatch.setattr(mod.os, "replace", spy_replace)

    rows = [
        {
            "paper_id": "R01",
            "title": "Test Paper",
            "score": 100,
            "status": "CONFIRMED_STABLE",
            "backend": "cpu",
            "wall_s": 0.12,
            "git_sha": "deadbeef",
        }
    ]
    mod.write_scorecard(rows, out_dir=tmp_path)

    assert len(fsync_calls) == 2
    replaced_dsts = {dst.name for _, dst in replace_calls}
    assert replaced_dsts == {"scorecard.json", "SUMMARY.md"}
    for src, dst in replace_calls:
        assert src.parent == dst.parent
        assert not src.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["SUMMARY.md", "scorecard.json"]


def test_run_foundational_suite_write_scorecard_cleans_tmp_on_replace_failure(monkeypatch, tmp_path: Path):
    mod = _load_script("run_foundational_suite_atomic_fail_test", "scripts/replications/run_foundational_suite.py")
    scorecard = tmp_path / "scorecard.json"
    scorecard.write_text('{"preserved": true}\n', encoding="utf-8")

    def boom_replace(src, dst):
        raise OSError("simulated replace failure")

    monkeypatch.setattr(mod.os, "replace", boom_replace)
    rows = [
        {
            "paper_id": "R01",
            "title": "Test Paper",
            "score": 100,
            "status": "CONFIRMED_STABLE",
            "backend": "cpu",
            "wall_s": 0.12,
            "git_sha": "deadbeef",
        }
    ]
    with pytest.raises(OSError, match="simulated replace failure"):
        mod.write_scorecard(rows, out_dir=tmp_path)

    assert json.loads(scorecard.read_text(encoding="utf-8")) == {"preserved": True}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["scorecard.json"]


# --- 4. scripts/consolidate_hdp_controllability_etude.py ---------------------
@pytest.mark.parametrize("payload", BAD_JSON_PAYLOADS)
def test_consolidate_hdp_load_json_rejects_bad_json(tmp_path: Path, payload: str):
    mod = _load_script("consolidate_hdp_guard_test", "scripts/consolidate_hdp_controllability_etude.py")
    bad = _write_payload(tmp_path, "bad.json", payload)
    with pytest.raises(ValueError):
        mod.load_json(bad)


def test_consolidate_hdp_load_json_accepts_valid_dict(tmp_path: Path):
    mod = _load_script("consolidate_hdp_valid_test", "scripts/consolidate_hdp_controllability_etude.py")
    good = _write_payload(tmp_path, "good.json", '{"ok": true, "n": 3}')
    assert mod.load_json(good) == {"ok": True, "n": 3}


def test_consolidate_hdp_subprocess_calls_set_timeout(monkeypatch, tmp_path: Path):
    mod = _load_script("consolidate_hdp_timeout_test", "scripts/consolidate_hdp_controllability_etude.py")
    run_kwargs: list[dict] = []
    check_output_kwargs: list[dict] = []

    orig_receipts = mod.FROZEN_RECEIPTS
    etude_json = tmp_path / "etude.json"
    etude_json.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(mod, "FROZEN_RECEIPTS", {**orig_receipts, "etude_diagnostic": etude_json})
    monkeypatch.setattr(mod, "DIAG", tmp_path)

    def fake_run(cmd, **kwargs):
        run_kwargs.append(kwargs)
        return types.SimpleNamespace(returncode=0)

    def fake_check_output(cmd, **kwargs):
        check_output_kwargs.append(kwargs)
        return "dev\n" if "branch" in cmd else "deadbeef\n"

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    monkeypatch.setattr(mod.subprocess, "check_output", fake_check_output)

    assert mod.ensure_etude_receipt(force=True) == etude_json
    assert len(run_kwargs) == 1
    assert isinstance(run_kwargs[0].get("timeout"), (int, float)) and run_kwargs[0]["timeout"] > 0

    monkeypatch.setattr(mod, "FROZEN_RECEIPTS", orig_receipts)
    manifest = mod.build_manifest({"hashes": {"protocol_sha256": "p", "controller_spec_sha256": "c"}})
    assert manifest["repository"]["branch"] == "dev"
    assert manifest["repository"]["sha"] == "deadbeef"
    assert len(check_output_kwargs) == 2
    for kw in check_output_kwargs:
        assert isinstance(kw.get("timeout"), (int, float)) and kw["timeout"] > 0


def test_consolidate_hdp_main_fails_closed_on_missing_receipts(monkeypatch, tmp_path: Path):
    mod = _load_script("consolidate_hdp_missing_receipts_test", "scripts/consolidate_hdp_controllability_etude.py")
    missing_receipts = {k: tmp_path / f"{k}.json" for k in mod.FROZEN_RECEIPTS}
    monkeypatch.setattr(mod, "DIAG", tmp_path)
    monkeypatch.setattr(mod, "FROZEN_RECEIPTS", missing_receipts)
    monkeypatch.setattr(sys, "argv", ["consolidate_hdp_controllability_etude.py"])

    with pytest.raises(SystemExit) as exc:
        mod.main()

    msg = str(exc.value)
    assert "missing local frozen receipts" in msg
    assert "local-only" in msg
    assert str(tmp_path) in msg


def test_consolidate_hdp_main_fails_closed_on_missing_runner(monkeypatch, tmp_path: Path):
    mod = _load_script("consolidate_hdp_missing_runner_test", "scripts/consolidate_hdp_controllability_etude.py")
    diag = tmp_path / "diag"
    diag.mkdir()
    receipts = {}
    for k in mod.FROZEN_RECEIPTS:
        p = diag / f"{k}.json"
        if k != "etude_diagnostic":
            p.write_text("{}", encoding="utf-8")
        receipts[k] = p
    missing_runner = tmp_path / "hdp_mvc_etude.py"
    run_called = False

    def fail_if_called(*args, **kwargs):
        nonlocal run_called
        run_called = True
        raise AssertionError("subprocess.run must not be called when runner is missing")

    monkeypatch.setattr(mod, "DIAG", diag)
    monkeypatch.setattr(mod, "FROZEN_RECEIPTS", receipts)
    monkeypatch.setattr(mod, "RUNNERS", {**mod.RUNNERS, "etude_simulation": missing_runner})
    monkeypatch.setattr(mod.subprocess, "run", fail_if_called)
    monkeypatch.setattr(sys, "argv", ["consolidate_hdp_controllability_etude.py"])

    with pytest.raises(SystemExit) as exc:
        mod.main()

    msg = str(exc.value)
    assert not run_called
    assert "hdp_mvc_etude.py" in msg
    assert "local-only" in msg


def test_consolidate_hdp_docs_match_contract():
    mod = _load_script("consolidate_hdp_docs_test", "scripts/consolidate_hdp_controllability_etude.py")
    doc = mod.__doc__ or ""
    assert "--force-etude" in doc
    assert "--force is" not in doc
    assert "local-only" in doc

    readme = mod.write_readme({"repository": {"branch": "dev", "sha": "0" * 40}})
    assert "verifies their hashes" not in readme
    assert "committed bundle remains authoritative" not in readme
    assert "--force-etude" in readme
    assert "fails closed" in readme


# --- 5. scripts/mcc3_10s_scientific_checkpoint.py ----------------------------
@pytest.mark.parametrize("func_name", ["git_head", "git_branch", "git_status"])
def test_mcc3_git_helpers_set_timeout_60(func_name: str):
    src = (REPO_ROOT / "scripts" / "mcc3_10s_scientific_checkpoint.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    matches = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == func_name]
    assert len(matches) == 1
    calls = [
        node
        for node in ast.walk(matches[0])
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "subprocess"
        and node.func.attr == "check_output"
    ]
    assert len(calls) == 1
    timeout_kws = [kw for kw in calls[0].keywords if kw.arg == "timeout"]
    assert len(timeout_kws) == 1
    assert isinstance(timeout_kws[0].value, ast.Constant)
    assert timeout_kws[0].value.value == 60


# --- 6. scripts/internal/publication/{fig01..fig07} --------------------------
@pytest.mark.parametrize(
    "loader",
    [
        fig01_protocol.load_fig01_spec,
        fig01_protocol.load_fig01_semantic_audit,
        fig01_protocol.load_fig01_generation_receipt,
        fig02_04_protocol.load_fig02_04_spec,
        fig02_04_protocol.load_fig02_04_cross_audit,
        fig05_protocol.load_fig05_spec,
        fig05_protocol.load_fig05_semantic_audit,
        fig05_protocol.load_fig05_generation_receipt,
        fig06_protocol.load_fig06_spec,
        fig06_protocol.load_fig06_semantic_audit,
        fig06_protocol.load_fig06_generation_receipt,
        fig07_protocol.load_fig07_spec,
        fig07_protocol.load_fig07_semantic_audit,
        fig07_protocol.load_fig07_generation_receipt,
    ],
)
@pytest.mark.parametrize("payload", BAD_JSON_PAYLOADS)
def test_internal_pub_protocol_path_loaders_reject_bad_json(tmp_path: Path, loader, payload: str):
    bad = _write_payload(tmp_path, "bad.json", payload)
    with pytest.raises(ValueError):
        loader(bad)


@pytest.mark.parametrize(
    ("attr", "loader"),
    [
        ("FIG02_RECEIPT_PATH", fig02_04_protocol.load_fig02_receipt),
        ("FIG03_RECEIPT_PATH", fig02_04_protocol.load_fig03_receipt),
        ("FIG04_RECEIPT_PATH", fig02_04_protocol.load_fig04_receipt),
    ],
)
@pytest.mark.parametrize("payload", BAD_JSON_PAYLOADS)
def test_fig02_04_receipt_loaders_reject_bad_json(monkeypatch, tmp_path: Path, attr: str, loader, payload: str):
    bad = _write_payload(tmp_path, "bad_receipt.json", payload)
    monkeypatch.setattr(fig02_04_protocol, attr, bad)
    with pytest.raises(ValueError):
        loader()


@pytest.mark.parametrize("payload", BAD_JSON_PAYLOADS)
def test_fig02_04_validate_receipts_rejects_bad_json(monkeypatch, tmp_path: Path, payload: str):
    good = _write_payload(tmp_path, "good.json", '{"status": "CLOSED", "neural_rerun": false}')
    bad = _write_payload(tmp_path, "bad.json", payload)
    fig = tmp_path / "fig.png"
    fig.write_bytes(b"PNG")
    monkeypatch.setattr(fig02_04_protocol, "FIG02_RECEIPT_PATH", bad)
    monkeypatch.setattr(fig02_04_protocol, "FIG03_RECEIPT_PATH", good)
    monkeypatch.setattr(fig02_04_protocol, "FIG04_RECEIPT_PATH", good)
    monkeypatch.setattr(fig02_04_protocol, "FIG02_PATH", fig)
    monkeypatch.setattr(fig02_04_protocol, "FIG03_PATH", fig)
    monkeypatch.setattr(fig02_04_protocol, "FIG04_PATH", fig)
    with pytest.raises(ValueError):
        fig02_04_protocol.validate_fig02_04_receipts()


@pytest.mark.parametrize("mod", [fig06_evidence, fig07_evidence])
@pytest.mark.parametrize("payload", BAD_JSON_PAYLOADS)
def test_internal_pub_evidence_loaders_reject_bad_json(monkeypatch, tmp_path: Path, mod, payload: str):
    _write_payload(tmp_path, "receipt.json", payload)
    monkeypatch.setattr(mod, "_REPO", tmp_path)
    with pytest.raises(ValueError):
        mod._load("receipt.json")


@pytest.mark.parametrize("mod", [fig06_evidence, fig07_evidence])
def test_internal_pub_evidence_loaders_accept_valid_dict(monkeypatch, tmp_path: Path, mod):
    _write_payload(tmp_path, "receipt.json", '{"ok": true}')
    monkeypatch.setattr(mod, "_REPO", tmp_path)
    assert mod._load("receipt.json") == {"ok": True}


def test_fig06_evidence_legacy_w3_stability_write_once_carve_out(monkeypatch, tmp_path: Path):
    rel = "artifacts/protocol_w/w3_stability/w3_stability_receipt.json"
    legacy_path = tmp_path / rel
    legacy_path.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(fig06_evidence, "_REPO", tmp_path)

    # (1) Identical "write_once": true passes for the exact legacy frozen receipt.
    legacy_path.write_text('{"write_once": true, "ok": 1, "write_once": true}', encoding="utf-8")
    assert fig06_evidence._load(rel) == {"write_once": True, "ok": 1}

    # (2) Conflicting "write_once" values still fail.
    legacy_path.write_text('{"write_once": true, "ok": 1, "write_once": false}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        fig06_evidence._load(rel)

    # (3) Any other duplicate key in the legacy receipt still fails.
    legacy_path.write_text('{"write_once": true, "ok": 1, "ok": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        fig06_evidence._load(rel)

    # (4) Identical "write_once": true fails for any other receipt path.
    other_rel = "artifacts/protocol_w/w3_stability/other_receipt.json"
    _write_payload(
        tmp_path,
        other_rel,
        '{"write_once": true, "ok": 1, "write_once": true}',
    )
    with pytest.raises(ValueError, match="duplicate JSON key"):
        fig06_evidence._load(other_rel)


def test_w11_scaling_atlas_propagates_timeout_expired(monkeypatch, tmp_path: Path):
    mod = _load_script("w11_scaling_atlas_timeout_exc_test", "scripts/perf/w11_scaling_atlas.py")

    def fake_run(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs.get("timeout", 0))

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    with pytest.raises(subprocess.TimeoutExpired):
        mod.main(["--out", str(tmp_path / "atlas.jsonl"), "--ns", "10", "--ks", "0", "--backends", "dense"])
