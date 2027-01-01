"""Regression tests for validation and edge-case guards in jaxfne.tutorial_utils."""

from __future__ import annotations

import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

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
