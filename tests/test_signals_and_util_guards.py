"""Regression and guard tests for jaxfne._signals and jaxfne.util."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne
from jaxfne._signals import (
    DatasetSpec,
    LaminarSourceGeometry,
    Objective,
    Signals,
    StimulusSchedule,
    _check_gate_criterion,
    _compute_all_metrics,
    _compute_group_rates_batch,
    _compute_metrics_batch,
    _evaluate_gate_spec,
    _evaluate_loss_spec,
    _evaluate_regularizer_spec,
    _make_poisson_drive,
    _parse_group_rate_targets_spec,
    _validate_edge_gain,
    _validate_poisson_target_indices,
)
from jaxfne.neuronal_tensor import Area, Layer, NeuronalTensor, NeuronType
from jaxfne.util import (
    canonical_compact_summary,
    format_canonical_text_bundle,
    validate_model,
    validate_neuronal_tensor,
)


def _small_edge_model():
    cfg = (
        jaxfne.Configuration()
        .runtime(seed=0, dtype="float32", duration_ms=2.0, dt_ms=0.5, recurrent_backend="edge_list")
        .column(name="V1", layers=["L4"], n=8)
        .cell_types({"E": 0.5, "PV": 0.5})
        .set_emitter("izhikevich", "cortical_eig")
        .probes(["spikes", "V_m"])
    )
    return jaxfne.construct(cfg)


# ---------------------------------------------------------------------------
# H1: Objective.gate & _evaluate_gate_spec for config-metadata flags
# ---------------------------------------------------------------------------


def test_objective_gate_defaults_config_metric_to_exact():
    obj = Objective().gate("claim_level", "computational_scaffold", metric="claim_level")
    assert obj.gates[0]["criterion"] == "exact"

    warnings: list[str] = []
    res = _evaluate_gate_spec(obj.gates[0], {}, warnings, strict=False, cfg_meta={})
    assert res["criterion"] == "exact"
    assert res["pass"] is True
    assert res["status"] == "pass"

    obj_num = Objective().gate("rate_gate", 50.0, metric="spike_rate_hz_mean")
    assert obj_num.gates[0]["criterion"] == "below"


def test_evaluate_gate_spec_refuses_numeric_criterion_on_config_flag():
    spec = {
        "name": "claim_level_numeric",
        "metric": "claim_level",
        "threshold": "computational_scaffold",
        "criterion": "below",
    }
    warnings: list[str] = []
    res = _evaluate_gate_spec(spec, {}, warnings, strict=False, cfg_meta={})
    assert res["pass"] is False
    assert "unsupported_criterion" in res["status"]
    assert warnings


# ---------------------------------------------------------------------------
# H2: _make_poisson_drive scalar validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rate_hz": float("nan"), "amplitude": 1.0, "dt_ms": 0.1},
        {"rate_hz": float("inf"), "amplitude": 1.0, "dt_ms": 0.1},
        {"rate_hz": True, "amplitude": 1.0, "dt_ms": 0.1},
        {"rate_hz": 10.0, "amplitude": 1.0, "dt_ms": 0.0},
        {"rate_hz": 10.0, "amplitude": 1.0, "dt_ms": -0.1},
        {"rate_hz": 10.0, "amplitude": 1.0, "dt_ms": float("nan")},
        {"rate_hz": 10.0, "amplitude": 1.0, "dt_ms": True},
        {"rate_hz": 10.0, "amplitude": float("nan"), "dt_ms": 0.1},
        {"rate_hz": 10.0, "amplitude": float("inf"), "dt_ms": 0.1},
        {"rate_hz": 10.0, "amplitude": False, "dt_ms": 0.1},
        {"rate_hz": 1e10, "amplitude": 1.0, "dt_ms": 1.0},
    ],
)
def test_make_poisson_drive_rejects_invalid_scalars(kwargs):
    with pytest.raises(ValueError):
        _make_poisson_drive(n_steps=10, n_neurons=4, seed=0, **kwargs)


# ---------------------------------------------------------------------------
# H3 & M5: StimulusSchedule.to_array frequency_hz and dtype
# ---------------------------------------------------------------------------


def test_stimulus_schedule_frequency_zero_is_zero_not_flat():
    sched = StimulusSchedule(
        events=({"onset_ms": 0.0, "duration_ms": 2.0, "amplitude": 5.0, "frequency_hz": 0.0},),
        n_neurons=3,
    )
    arr = np.asarray(sched.to_array(n_steps=20, dt_ms=0.1))
    assert np.all(arr == 0.0)


@pytest.mark.parametrize("bad_freq", [-1.0, float("nan"), float("inf"), True, "10"])
def test_stimulus_schedule_rejects_invalid_frequency_hz(bad_freq):
    sched = StimulusSchedule(
        events=({"onset_ms": 0.0, "duration_ms": 2.0, "amplitude": 5.0, "frequency_hz": bad_freq},),
        n_neurons=2,
    )
    with pytest.raises(ValueError, match="frequency_hz"):
        sched.to_array(n_steps=20, dt_ms=0.1)


def test_stimulus_schedule_rejects_unsupported_dtype():
    sched = StimulusSchedule(events=(), n_neurons=2)
    with pytest.raises(ValueError, match="dtype"):
        sched.to_array(n_steps=5, dt_ms=0.1, dtype="float16")


def test_stimulus_schedule_float64_preserves_precision_when_x64_enabled():
    import jax

    if not bool(jax.config.read("jax_enable_x64")):
        pytest.skip("jax_enable_x64 is disabled in this process")
    eps = 1e-10
    sched = StimulusSchedule(
        events=(
            {"onset_ms": 0.0, "duration_ms": 1.0, "amplitude": 1.0},
            {"onset_ms": 0.0, "duration_ms": 1.0, "amplitude": eps},
        ),
        n_neurons=1,
    )
    arr = np.asarray(sched.to_array(n_steps=10, dt_ms=0.1, dtype="float64"))
    assert arr.dtype == np.float64
    assert arr[0, 0] - 1.0 == pytest.approx(eps, rel=1e-6)


# ---------------------------------------------------------------------------
# M4: Non-finite metric guards in loss/regularizer/gate evaluators
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
def test_evaluators_treat_non_finite_metrics_as_unavailable(bad_val):
    metrics = {"kappa_synchrony": bad_val}
    warnings: list[str] = []

    loss_res = _evaluate_loss_spec(
        {"name": "sync_loss", "metric": "kappa_synchrony", "target": 0.0, "weight": 1.0},
        metrics,
        warnings,
        strict=False,
    )
    assert loss_res["status"] == "metric_unavailable"
    assert loss_res["value"] is None
    assert loss_res["weighted_value"] is None
    json.dumps(loss_res, allow_nan=False)

    reg_res = _evaluate_regularizer_spec(
        {"name": "sync_reg", "metric": "kappa_synchrony", "target": 0.0, "weight": 1.0},
        metrics,
        warnings,
        strict=False,
    )
    assert reg_res["status"] == "metric_unavailable"
    assert reg_res["value"] is None
    assert reg_res["weighted_value"] is None
    json.dumps(reg_res, allow_nan=False)

    gate_res = _evaluate_gate_spec(
        {"name": "sync_gate", "metric": "kappa_synchrony", "threshold": 0.5, "criterion": "below"},
        metrics,
        warnings,
        strict=False,
    )
    assert gate_res["status"] == "metric_unavailable"
    assert gate_res["value"] is None
    assert gate_res["pass"] is False
    json.dumps(gate_res, allow_nan=False)


# ---------------------------------------------------------------------------
# M6: LaminarSourceGeometry.positions_array dtype guards
# ---------------------------------------------------------------------------


def test_positions_array_refuses_float64_without_x64_and_bad_dtype():
    import jax

    geom = LaminarSourceGeometry(populations=(), n_units_total=0)
    with pytest.raises(ValueError, match="dtype"):
        geom.positions_array(dtype="bfloat16")
    if not bool(jax.config.read("jax_enable_x64")):
        with pytest.raises(ValueError, match="jax_enable_x64"):
            geom.positions_array(dtype="float64")


# ---------------------------------------------------------------------------
# M7: _validate_poisson_target_indices rejects bool/np.bool_/jnp.bool_/float
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_entry",
    [True, False, np.bool_(True), jnp.bool_(False), 1.0, np.float32(2.0), "0"],
)
def test_validate_poisson_target_indices_rejects_non_integers(bad_entry):
    with pytest.raises(ValueError, match="integer neuron indices"):
        _validate_poisson_target_indices([bad_entry], n_neurons=5)


def test_validate_poisson_target_indices_accepts_ints():
    assert _validate_poisson_target_indices([0, np.int32(2), 4], n_neurons=5) == [0, 2, 4]


# ---------------------------------------------------------------------------
# M8: _compute_group_rates_batch bounds check
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_idx", [-1, 4, 100])
def test_compute_group_rates_batch_rejects_oob_indices(bad_idx):
    spikes_b = jnp.zeros((2, 10, 4), dtype=jnp.float32)
    with pytest.raises(ValueError, match="out of bounds"):
        _compute_group_rates_batch(
            spikes_b,
            dt_ms=0.1,
            window_slices=(0, 10),
            group_indices={"g": [0, bad_idx]},
        )


# ---------------------------------------------------------------------------
# M9: spike_rate_hz_mean returns None for single-step or non-positive dt_ms
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "time_ms",
    [
        jnp.asarray([0.0], dtype=jnp.float32),
        jnp.asarray([0.0, 0.0], dtype=jnp.float32),
        jnp.asarray([1.0, 0.5], dtype=jnp.float32),
    ],
)
def test_spike_rate_hz_mean_none_for_invalid_time_axis(time_ms):
    n_t = int(time_ms.shape[0])
    spikes = jnp.ones((n_t, 3), dtype=jnp.float32)
    voltages = jnp.zeros((n_t, 3), dtype=jnp.float32)
    sig = Signals(time_ms=time_ms, V_m=voltages, spikes=spikes, sources=None, field=None, metadata={})
    assert _compute_all_metrics(sig)["spike_rate_hz_mean"] is None

    batch_rows = _compute_metrics_batch(
        time_ms,
        voltages[None, ...],
        spikes[None, ...],
        None,
        frozenset({"spike_rate_hz_mean"}),
    )
    assert batch_rows[0]["spike_rate_hz_mean"] is None


# ---------------------------------------------------------------------------
# LOW guards in _signals.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_schedule",
    [
        [True, 1.0, 1.0, 1.0],
        [np.bool_(False), 1.0, 1.0, 1.0],
        [1.0 + 0.0j, 1.0, 1.0, 1.0],
        [1.0 + 2.0j, 1.0, 1.0, 1.0],
    ],
)
def test_validate_edge_gain_rejects_mixed_bool_and_complex(bad_schedule):
    with pytest.raises(ValueError):
        _validate_edge_gain({"pre": "E", "post": "E", "schedule": bad_schedule}, n_steps=4)


@pytest.mark.parametrize("bad_sr", [float("nan"), float("inf"), True, 0.0, -10.0])
def test_dataset_spec_validate_rejects_bad_sampling_rate(bad_sr):
    spec = DatasetSpec(name="ds", sampling_rate_hz=bad_sr)
    res = spec.validate()
    assert res["valid"] is False
    assert "sampling_rate_hz_must_be_positive" in res["issues"]


def test_check_gate_criterion_rejects_unknown_and_reversed_bounds():
    with pytest.raises(ValueError, match="unknown gate criterion"):
        _check_gate_criterion(1.0, 2.0, "not_a_criterion")
    with pytest.raises(ValueError, match="lo <= hi"):
        _check_gate_criterion(1.0, (5.0, 2.0), "in_range")
    with pytest.raises(ValueError, match="finite"):
        _check_gate_criterion(1.0, (float("nan"), 2.0), "in_range")


def test_parse_group_rate_targets_spec_rejects_bool_scalars():
    base_meta = {"groups": {"e": [0]}, "targets_hz": {"e": 5.0}, "weights": {"e": 1.0}}
    for key, val in [
        ("burn_in_ms", True),
        ("window_end_ms", False),
        ("epsilon", True),
    ]:
        meta = dict(base_meta, **{key: val})
        obj = Objective(kind="group_rate_targets").gate("g", 1.0, metadata=meta)
        assert _parse_group_rate_targets_spec(obj) is None

    meta_t = dict(base_meta, targets_hz={"e": True})
    assert _parse_group_rate_targets_spec(
        Objective(kind="group_rate_targets").gate("g", 1.0, metadata=meta_t)
    ) is None

    meta_w = dict(base_meta, weights={"e": False})
    assert _parse_group_rate_targets_spec(
        Objective(kind="group_rate_targets").gate("g", 1.0, metadata=meta_w)
    ) is None


# ---------------------------------------------------------------------------
# M10: validate_model checks all emitter array attributes (no early break)
# ---------------------------------------------------------------------------


def test_validate_model_checks_drive_after_finite_v0():
    base = _small_edge_model()
    emitter = SimpleNamespace(
        n_neurons=8,
        v0=jnp.zeros((8,), dtype=jnp.float32),
        drive=jnp.asarray([0.0, float("nan"), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float32),
    )
    model = replace(base, params={**base.params, "emitter": emitter})
    warnings = validate_model(model)
    assert any("drive" in w and "non-finite" in w for w in warnings)


def test_validate_model_checks_drive_when_v0_is_none():
    base = _small_edge_model()
    emitter = SimpleNamespace(
        n_neurons=8,
        v0=None,
        drive=jnp.asarray([float("inf")] * 8, dtype=jnp.float32),
    )
    model = replace(base, params={**base.params, "emitter": emitter})
    warnings = validate_model(model)
    assert any("drive" in w and "non-finite" in w for w in warnings)


# ---------------------------------------------------------------------------
# M11: validate_model empty compact weight metadata and uniform_delay_steps=None
# ---------------------------------------------------------------------------


def test_validate_model_flags_empty_compact_weight_metadata():
    base = _small_edge_model()
    el = base.params["edge_list"]
    assert el.n_edges > 0

    el_sfr_empty = replace(
        el,
        weight_storage="sign_from_receptor",
        weight_magnitude=jnp.zeros((0,), dtype=jnp.float32),
    )
    w_sfr = validate_model(replace(base, params={**base.params, "edge_list": el_sfr_empty}))
    assert any("weight_magnitude" in w and "empty" in w for w in w_sfr)

    el_mwt_empty = replace(
        el,
        weight_storage="magnitude_times_presynaptic_sign",
        mechanism_weight_magnitude_table=jnp.zeros((0,), dtype=jnp.float32),
        weight_magnitude=None,
    )
    w_mwt = validate_model(replace(base, params={**base.params, "edge_list": el_mwt_empty}))
    assert any("mechanism_weight_magnitude_table" in w and "empty" in w for w in w_mwt)

    el_wm_fallback_empty = replace(
        el,
        weight_storage="magnitude_times_presynaptic_sign",
        mechanism_weight_magnitude_table=None,
        weight_magnitude=jnp.zeros((0,), dtype=jnp.float32),
    )
    w_fallback = validate_model(
        replace(base, params={**base.params, "edge_list": el_wm_fallback_empty})
    )
    assert any("weight_magnitude" in w and "empty" in w for w in w_fallback)


def test_validate_model_handles_uniform_delay_steps_none():
    base = _small_edge_model()
    el = replace(
        base.params["edge_list"],
        delay_storage="uniform",
        uniform_delay_steps=None,
    )
    warnings = validate_model(replace(base, params={**base.params, "edge_list": el}))
    assert any("uniform_delay_steps" in w for w in warnings)


# ---------------------------------------------------------------------------
# M12: validate_neuronal_tensor fraction and n_neurons guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_frac", [float("nan"), float("inf"), -0.2, True])
def test_validate_neuronal_tensor_flags_invalid_fractions(bad_frac):
    nt = NeuronalTensor(
        areas=(
            Area(
                name="V1",
                layers=(
                    Layer(
                        name="L4",
                        n_neurons=10,
                        neuron_types=(NeuronType(name="E", fraction=bad_frac),),
                    ),
                ),
            ),
        )
    )
    warnings = validate_neuronal_tensor(nt)
    assert any("fraction" in w for w in warnings)


@pytest.mark.parametrize("bad_n", [True, False, 1.5])
def test_validate_neuronal_tensor_flags_non_integral_or_bool_n_neurons(bad_n):
    nt = NeuronalTensor(
        areas=(
            Area(
                name="V1",
                layers=(Layer(name="L4", n_neurons=bad_n),),
            ),
        )
    )
    warnings = validate_neuronal_tensor(nt)
    assert any("n_neurons" in w for w in warnings)


# ---------------------------------------------------------------------------
# Safe LOW fixes in util.py
# ---------------------------------------------------------------------------


def test_canonical_compact_summary_marks_unknown_pop_count_guessed():
    model = _small_edge_model()
    meta = {
        **model.cfg.metadata,
        "enable_hdp": True,
        "hdp_params": {"h_state_dim": 2, "h_state_locality": "population"},
    }
    proxy = SimpleNamespace(
        cfg=replace(model.cfg, metadata=meta),
        params=model.params,
        static=model.static,
        neuron_table=lambda: [],
    )
    summary = canonical_compact_summary(proxy)
    assert summary["H"]["size"] is None
    assert any("population count unknown" in e for e in summary["H_evidence"])


def test_format_canonical_text_bundle_handles_missing_n_static_and_no_dup_blocks():
    summary = {
        "N_static": "?",
        "Theta": {"X": {"per_step": 4}, "H": {"size": 0}, "W": {"n_edges": 10}},
        "output_basis": {
            "STATE": {"V_m": {"shape": [10, 2]}},
        },
    }
    text = format_canonical_text_bundle(summary)
    assert "total Θ size ≈ ?" in text
    assert text.count("  STATE: V_m:[10, 2]") == 1


_SCALAR_GUARD_MATRIX = (
    True,
    False,
    np.bool_(True),
    np.array(True),
    jnp.bool_(True),
    10**400,
    1 + 2j,
    np.array(1 + 2j),
    b"12",
    bytearray(b"12"),
    np.str_("1.0"),
    np.array("1.0"),
    np.bytes_(b"1.0"),
    np.array(b"1.0"),
    np.array(True, dtype=object),
    np.array("1.0", dtype=object),
    np.array([1.0]),
    float("nan"),
    float("inf"),
)


@pytest.mark.parametrize("bad", _SCALAR_GUARD_MATRIX)
def test_objective_loss_and_regularizer_reject_scalar_matrix(bad):
    obj = Objective(name="guard_test")
    with pytest.raises(ValueError, match="weight"):
        obj.loss("l", weight=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="target"):
        obj.loss("l", target=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="target"):
        obj.regularizer("r", target=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="weight"):
        obj.regularizer("r", weight=bad)  # type: ignore[arg-type]
