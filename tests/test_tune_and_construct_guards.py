"""Regression tests for tune, evaluate, adex, and homeostatic_ei guards."""

from __future__ import annotations

import dataclasses
import math

import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne._construct_adex import _refuse_adex_cell_params, construct_adex_model
from jaxfne._model import EdgeParameterSpec, MatrixParameterSpec, Model
from jaxfne._model_tune import (
    _mask_for_parameter,
    _model_with_matrix_parameter,
    _validate_parameter_specs,
)


def _izh_model(n: int = 12) -> Model:
    cfg = (
        jtfne.configuration()
        .network(n=n, cell_types={"E": 0.75, "PV": 0.25})
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(
            domain="laminar_column",
            conductivity="proxy",
            boundary="mean_zero_neumann",
            gauge="mean_zero",
        )
        .probe(name="probe", modes=["spikes", "V_m"])
    )
    return jtfne.construct(cfg)


def _sim(duration_ms: float = 15.0, dt_ms: float = 0.2, seed: int = 0):
    return jtfne.Simulation(duration_ms=duration_ms, dt_ms=dt_ms, seed=seed)


def _adex_cfg(*, cell_params=(), dtype: str = "float32"):
    cfg = (
        jtfne.configuration()
        .network(n=4, cell_types={"E": 0.5, "PV": 0.5})
        .emitter(family="adex", adex_decay="exp")
        .mechanisms(name="AMPA", kind="receptor", params={"reversal_mV": 0.0, "tau_ms": 5.0})
        .runtime(dtype=dtype)
    )
    for selector, params in cell_params:
        cfg = cfg.cell_params(selector, params)
    return cfg


def _hei_cfg(bound_mode: str = "stable", **emitter_kw):
    return (
        jtfne.configuration()
        .runtime(seed=0, duration_ms=5.0, dt_ms=0.5)
        .network(n=4)
        .set_emitter("homeostatic_ei", bound_mode=bound_mode, **emitter_kw)
        .field()
        .probe(modes=["vm"])
    )


# ---------------------------------------------------------------------------
# Config-metadata gates forward cfg_meta in evaluate and batched tune paths
# ---------------------------------------------------------------------------


def _model_with_custom_claim_level(level: str = "custom_test_scaffold") -> Model:
    base = _izh_model(12)
    meta = {**base.cfg.metadata, "claim_level": level}
    return Model(
        cfg=dataclasses.replace(base.cfg, metadata=meta),
        params=dict(base.params),
        static=dict(base.static),
    )


def test_evaluate_forwards_cfg_meta_to_config_gate():
    level = "custom_test_scaffold"
    model = _model_with_custom_claim_level(level)
    sig = model.simulate(_sim())
    obj = jtfne.objective().gate("claim_check", metric="claim_level", threshold=level)
    rep = model.evaluate(sig, obj)
    assert rep["all_gates_pass"] is True
    assert rep["gates"][0]["value"] == level


def test_tune_scalar_batched_forwards_cfg_meta_to_config_gate():
    level = "custom_test_scaffold"
    model = _model_with_custom_claim_level(level)
    obj = (
        jtfne.objective()
        .loss("rate", metric="spike_rate_hz_mean", target=10.0)
        .gate("claim_check", metric="claim_level", threshold=level)
    )
    res = model.tune(
        obj,
        optimizer="RANDOM_SEARCH",
        steps=3,
        seed=5,
        simulation=_sim(),
        parameter="drive_gain",
        batch_candidates=True,
    )
    assert res.summary["candidate_batch_mode"] == "jax_vmap"
    assert all(h["all_gates_pass"] is True for h in res.summary["candidate_history"])
    assert res.summary["acceptance_decision"] == "ACCEPT_CANDIDATE"


def test_tune_multiparam_batched_forwards_cfg_meta_to_config_gate():
    level = "custom_test_scaffold"
    model = _model_with_custom_claim_level(level)
    obj = (
        jtfne.objective()
        .loss("rate", metric="spike_rate_hz_mean", target=10.0)
        .gate("claim_check", metric="claim_level", threshold=level)
    )
    res = model.tune(
        obj,
        optimizer="AGSDR",
        parameters={"drive_gain": (0.6, 1.8), "source_scale": (0.5, 2.0)},
        generations=1,
        population_size=2,
        seed=5,
        simulation=_sim(),
        batch_candidates=True,
    )
    assert res.summary["candidate_batch_mode"] == "jax_vmap"
    assert all(e["accepted"] is True for e in res.summary["candidate_evaluations"])
    assert res.summary["acceptance_decision"] == "ACCEPT_CANDIDATE"


# ---------------------------------------------------------------------------
# Gate-failing candidates with finite loss are never accepted
# ---------------------------------------------------------------------------


def test_scalar_tune_rejects_gate_failing_candidate_with_finite_loss(monkeypatch):
    model = _izh_model(12)
    monkeypatch.setattr(
        Model,
        "evaluate",
        lambda self, signals, objective, **kwargs: {
            "evaluation_status": "stub",
            "total_loss": 0.25,
            "all_gates_pass": False,
        },
    )
    obj = jtfne.objective().loss("rate", metric="spike_rate_hz_mean", target=10.0)
    res = model.tune(
        obj,
        optimizer="RANDOM_SEARCH",
        steps=3,
        seed=3,
        simulation=_sim(),
        parameter="drive_gain",
    )
    assert res.summary["acceptance_decision"] == "REVISE"
    assert res.best_score == float("inf")
    assert res.summary["same_model_unchanged"] is True
    assert all(h["accepted_as_best"] is False for h in res.summary["candidate_history"])
    assert all("failed_objective_gates" in h["rejection_reasons"] for h in res.summary["candidate_history"])


def test_multiparam_serial_tune_rejects_gate_failing_candidate_with_finite_loss(monkeypatch):
    model = _izh_model(12)
    monkeypatch.setattr(
        Model,
        "evaluate",
        lambda self, signals, objective, **kwargs: {
            "evaluation_status": "stub",
            "total_loss": 0.25,
            "all_gates_pass": False,
        },
    )
    obj = jtfne.objective().loss("rate", metric="spike_rate_hz_mean", target=10.0)
    res = model.tune(
        obj,
        optimizer="AGSDR",
        parameters={"drive_gain": (0.6, 1.8), "source_scale": (0.5, 2.0)},
        generations=1,
        population_size=2,
        seed=3,
        simulation=_sim(),
    )
    assert res.summary["acceptance_decision"] == "REVISE"
    assert res.best_score == float("inf")
    assert res.best_parameters == {}
    assert res.summary["same_model_unchanged"] is True
    assert all(s is None or not math.isfinite(s) for s in res.summary["all_scores"])
    assert all(e["accepted"] is False for e in res.summary["candidate_evaluations"])


def test_multiparam_batched_tune_rejects_gate_failing_candidate_with_finite_loss():
    model = _izh_model(12)
    obj = (
        jtfne.objective()
        .loss("rate", metric="spike_rate_hz_mean", target=10.0)
        .gate("impossible_gate", metric="spike_rate_hz_mean", threshold=-1.0, criterion="below")
    )
    res = model.tune(
        obj,
        optimizer="AGSDR",
        parameters={"drive_gain": (0.6, 1.8), "source_scale": (0.5, 2.0)},
        generations=1,
        population_size=2,
        seed=3,
        simulation=_sim(),
        batch_candidates=True,
    )
    assert res.summary["candidate_batch_mode"] == "jax_vmap"
    assert res.summary["acceptance_decision"] == "REVISE"
    assert res.best_score == float("inf")
    assert res.best_parameters == {}
    assert res.summary["same_model_unchanged"] is True
    assert all(s is None or not math.isfinite(s) for s in res.summary["all_scores"])
    assert all(e["accepted"] is False for e in res.summary["candidate_evaluations"])


# ---------------------------------------------------------------------------
# AdEx cell_params merges entries per type before Vpeak_mV > EL_mV check
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "entries",
    [
        [({"cell_type": "E"}, {"EL_mV": -40.0}), ({"cell_type": "E"}, {"Vpeak_mV": -45.0})],
        [({"cell_type": "E"}, {"Vpeak_mV": -45.0}), ({"cell_type": "E"}, {"EL_mV": -40.0})],
    ],
)
def test_adex_cell_params_merges_before_vpeak_el_check(entries):
    with pytest.raises(ValueError, match="Vpeak_mV"):
        _refuse_adex_cell_params(_adex_cfg(cell_params=entries))


def test_adex_cell_params_accepts_vpeak_above_overridden_el_below_default_el():
    entries = [({"cell_type": "E"}, {"Vpeak_mV": -70.0}), ({"cell_type": "E"}, {"EL_mV": -80.0})]
    _refuse_adex_cell_params(_adex_cfg(cell_params=entries))


# ---------------------------------------------------------------------------
# Optax fast-paths do not silently drop extra objective terms
# ---------------------------------------------------------------------------


def test_source_scale_optax_fast_path_skips_when_regularizers_or_gates_present():
    pytest.importorskip("optax")
    model = _izh_model(12)
    sim = _sim()
    opt = jtfne.optax_adam(learning_rate=0.05, differentiability_status="declared_surrogate")

    obj_reg = (
        jtfne.objective()
        .loss("hit", metric="source_proxy_abs_mean", target=1.0)
        .regularizer("reg", metric="spike_rate_hz_mean", target=10.0, weight=0.1)
    )
    res_reg = model.tune(objectives=obj_reg, optimizer=opt, simulation=sim, steps=3)
    assert res_reg.summary["tuning_status"] == "optax_guarded_path_no_loop_v0.0.8"

    obj_gate = (
        jtfne.objective()
        .loss("hit", metric="source_proxy_abs_mean", target=1.0)
        .gate("cap", metric="spike_rate_hz_mean", threshold=50.0, criterion="below")
    )
    res_gate = model.tune(objectives=obj_gate, optimizer=opt, simulation=sim, steps=3)
    assert res_gate.summary["tuning_status"] == "optax_guarded_path_no_loop_v0.0.8"


def test_soft_rate_optax_fast_path_skips_when_extra_terms_present():
    pytest.importorskip("optax")
    model = _izh_model(12)
    sim = _sim()
    opt = jtfne.optax_adam(learning_rate=0.05, differentiability_status="declared_surrogate")

    obj_loss = jtfne.rate_targets(
        groups={"all": list(range(12))}, targets_hz={"all": 15.0}
    ).loss("extra", metric="mean_V_m", target=-60.0)
    res_loss = model.tune(
        objectives=obj_loss, optimizer=opt, simulation=sim, parameter="drive_gain", steps=3
    )
    assert res_loss.summary["tuning_status"] == "optax_guarded_path_no_loop_v0.0.8"

    obj_reg = jtfne.rate_targets(
        groups={"all": list(range(12))}, targets_hz={"all": 15.0}
    ).regularizer("reg", metric="mean_V_m", target=-60.0, weight=0.1)
    res_reg = model.tune(
        objectives=obj_reg, optimizer=opt, simulation=sim, parameter="drive_gain", steps=3
    )
    assert res_reg.summary["tuning_status"] == "optax_guarded_path_no_loop_v0.0.8"

    obj_gate = jtfne.rate_targets(
        groups={"all": list(range(12))}, targets_hz={"all": 15.0}
    ).gate("cap", metric="spike_rate_hz_mean", threshold=50.0, criterion="below")
    res_gate = model.tune(
        objectives=obj_gate, optimizer=opt, simulation=sim, parameter="drive_gain", steps=3
    )
    assert res_gate.summary["tuning_status"] == "optax_guarded_path_no_loop_v0.0.8"


# ---------------------------------------------------------------------------
# _model_with_matrix_parameter validates bounds and value
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bounds, value",
    [
        ((float("nan"), 1.0), 0.5),
        ((0.0, float("inf")), 0.5),
        ((2.0, 1.0), 1.5),
        ((True, 2.0), 1.0),
        ((0.5, 2.0), float("nan")),
        ((0.5, 2.0), float("inf")),
        ((0.5, 2.0), True),
        ((0.5, 2.0), np.bool_(False)),
    ],
)
def test_model_with_matrix_parameter_rejects_bad_bounds_and_values(bounds, value):
    model = _izh_model(12)
    spec = MatrixParameterSpec(mask="E_to_E", bounds=bounds)
    with pytest.raises(ValueError):
        _model_with_matrix_parameter(model, "w", spec, value)


# ---------------------------------------------------------------------------
# _mask_for_parameter fails closed on missing/empty labels & stays consistent
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mask_type", ["E_to_E", "E_to_I", "I_to_E", "excitatory_to_all"])
@pytest.mark.parametrize("bad_labels", [(), ("E", "PV"), ("E", "", "PV", "E")])
def test_mask_for_parameter_rejects_missing_or_empty_labels(mask_type, bad_labels):
    base = _izh_model(4)
    emitter = dataclasses.replace(base.params["emitter"], labels=bad_labels)
    model = Model(cfg=base.cfg, params={**base.params, "emitter": emitter}, static=dict(base.static))
    with pytest.raises(ValueError, match="label"):
        _mask_for_parameter(model, "w", mask_type)


def test_excitatory_to_all_matches_label_based_masks_even_if_weights_disagree():
    base = _izh_model(4)
    emitter = dataclasses.replace(
        base.params["emitter"],
        labels=("E", "E", "PV", "PV"),
        W=jnp.ones((4, 4), dtype=base.params["emitter"].W.dtype),
    )
    model = Model(cfg=base.cfg, params={**base.params, "emitter": emitter}, static=dict(base.static))
    exc_mask = np.asarray(_mask_for_parameter(model, "w", "excitatory_to_all"), dtype=bool)
    e_cols = np.asarray([True, True, False, False])
    np.testing.assert_array_equal(exc_mask, np.outer(np.ones(4, dtype=bool), e_cols))


# ---------------------------------------------------------------------------
# AdEx harvested positions follow configured dtype
# ---------------------------------------------------------------------------


def test_adex_harvested_positions_use_configured_dtype():
    import jax

    cfg = _adex_cfg(dtype="float32")
    rows = [
        {"neuron_id": 0, "area": "V1", "layer": "L4", "cell_type": "E"},
        {"neuron_id": 1, "area": "V1", "layer": "L4", "cell_type": "E"},
        {"neuron_id": 2, "area": "V1", "layer": "L4", "cell_type": "PV"},
        {"neuron_id": 3, "area": "V1", "layer": "L4", "cell_type": "PV"},
    ]
    positions = np.zeros((4, 3), dtype=np.float64)
    with jax.enable_x64():
        model = construct_adex_model(cfg, neuron_rows=rows, positions=positions)
    assert model.params["positions"].dtype == jnp.float32


# ---------------------------------------------------------------------------
# reevaluate_winner prefers total_score and flags non-finite seeds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("multiparam", [False, True])
def test_reevaluate_winner_prefers_total_score_over_total_loss(multiparam, monkeypatch):
    model = _izh_model(12)
    calls = {"n": 0}

    def fake_eval(self, signals, objective, **kwargs):
        calls["n"] += 1
        # First pass (optimization) returns 1.0; reeval returns total_score=2.5 vs total_loss=99.0.
        if calls["n"] <= (2 if multiparam else 2):
            return {"evaluation_status": "stub", "total_loss": 1.0, "all_gates_pass": True}
        return {
            "evaluation_status": "stub",
            "total_score": 2.5,
            "total_loss": 99.0,
            "all_gates_pass": True,
        }

    monkeypatch.setattr(Model, "evaluate", fake_eval)
    obj = jtfne.objective().loss("rate", metric="spike_rate_hz_mean", target=10.0)
    kwargs = (
        dict(
            parameters={"drive_gain": (0.6, 1.8)},
            generations=1,
            population_size=2,
        )
        if multiparam
        else dict(parameter="drive_gain", steps=2)
    )
    res = model.tune(
        obj,
        optimizer="AGSDR",
        seed=7,
        simulation=_sim(),
        reevaluate_winner=True,
        reevaluate_seeds=2,
        **kwargs,
    )
    assert res.summary["reevaluated_best_score"] == 2.5
    assert res.summary["reevaluation_failed_count"] == 0
    assert res.summary["selection_optimism_gap"] == 1.5


@pytest.mark.parametrize("multiparam", [False, True])
def test_reevaluate_winner_reports_non_finite_seed_failure(multiparam, monkeypatch):
    model = _izh_model(12)
    calls = {"n": 0}

    def fake_eval(self, signals, objective, **kwargs):
        calls["n"] += 1
        if calls["n"] <= 2:
            return {"evaluation_status": "stub", "total_loss": 1.0, "all_gates_pass": True}
        if calls["n"] == 3:
            return {"evaluation_status": "stub", "total_loss": float("inf"), "all_gates_pass": False}
        return {"evaluation_status": "stub", "total_loss": 1.0, "all_gates_pass": True}

    monkeypatch.setattr(Model, "evaluate", fake_eval)
    obj = jtfne.objective().loss("rate", metric="spike_rate_hz_mean", target=10.0)
    kwargs = (
        dict(
            parameters={"drive_gain": (0.6, 1.8)},
            generations=1,
            population_size=2,
        )
        if multiparam
        else dict(parameter="drive_gain", steps=2)
    )
    res = model.tune(
        obj,
        optimizer="AGSDR",
        seed=7,
        simulation=_sim(),
        reevaluate_winner=True,
        reevaluate_seeds=2,
        **kwargs,
    )
    assert res.summary["reevaluation_failed_count"] == 1
    assert res.summary["reevaluated_best_score"] is None
    assert res.summary["selection_optimism_gap"] is None


# ---------------------------------------------------------------------------
# Safe LOW guards
# ---------------------------------------------------------------------------


def test_validate_parameter_specs_refuses_missing_or_none_edge_list():
    base = _izh_model(8)
    sim = jtfne.Simulation(
        duration_ms=5.0,
        dt_ms=0.2,
        seed=0,
        runtime=jtfne.RuntimeConfig(recurrent_backend="edge_list"),
    )
    spec = EdgeParameterSpec(edge_indices=(0,), bounds=(0.1, 2.0))
    no_el = Model(
        cfg=base.cfg,
        params={k: v for k, v in base.params.items() if k != "edge_list"},
        static=dict(base.static),
    )
    none_el = Model(
        cfg=base.cfg,
        params={**base.params, "edge_list": None},
        static=dict(base.static),
    )
    with pytest.raises(ValueError, match="EdgeList"):
        _validate_parameter_specs(no_el, {"e": spec}, sim)
    with pytest.raises(ValueError, match="EdgeList"):
        _validate_parameter_specs(none_el, {"e": spec}, sim)


def test_adex_negative_poisson_drive_delay_message():
    model = jtfne.construct(_adex_cfg())
    drive = {
        "n_sources": 4,
        "rate_hz": 10.0,
        "weight_nS": 1.0,
        "mechanism": "AMPA",
        "target_cell_types": ["E"],
        "delay_ms": -0.2,
        "seed": 1,
    }
    with pytest.raises(ValueError) as info:
        model.simulate(_sim(duration_ms=5.0, dt_ms=0.1, seed=0).__class__(
            duration_ms=5.0, dt_ms=0.1, seed=0, poisson_drive=drive
        ))
    msg = str(info.value)
    assert "negative" in msg
    assert "rounds to 0 steps" not in msg


def test_homeostatic_ei_refuses_mechanisms_and_tensor_triple_drive():
    cfg_mech = _hei_cfg().mechanisms(
        name="AMPA", kind="receptor", params={"reversal_mV": 0.0, "tau_ms": 5.0}
    )
    with pytest.raises(ValueError, match="not realized"):
        jtfne.construct(cfg_mech)

    cfg_drive = _hei_cfg().update_metadata(
        tensor_triple_drive=[{"area": "V1", "layer": "L4", "cell_type": "E", "drive": 1.0}]
    )
    with pytest.raises(ValueError, match="not realized"):
        jtfne.construct(cfg_drive)


@pytest.mark.parametrize(
    "key, bad",
    [
        ("homeostatic_ei_x_min", float("nan")),
        ("homeostatic_ei_x_max", float("inf")),
        ("homeostatic_ei_x_min", True),
        ("homeostatic_ei_x_max", False),
    ],
)
def test_homeostatic_ei_refuses_non_finite_or_bool_x_bounds(key, bad):
    base = _hei_cfg(bound_mode="stable")
    cfg = dataclasses.replace(base, emitters=[{**base.emitters[0], key: bad}])
    with pytest.raises(ValueError):
        jtfne.construct(cfg)


@pytest.mark.parametrize("family", ["izhikevich", "hh"])
def test_intra_step_rounds_refusal_is_adex_only(family):
    cfg = jtfne.configuration().network(n=4, cell_types={"E": 0.5, "PV": 0.5})
    if family == "izhikevich":
        cfg = cfg.emitter(family="izhikevich", preset="cortical_eig").field().probe(name="p")
    else:
        cfg = cfg.emitter(family="hh").mechanisms(
            name="AMPA", kind="receptor", params={"reversal_mV": 0.0, "tau_ms": 5.0}
        )
    cfg = cfg.connections(
        name="c",
        source={"cell_type": "E"},
        target={"cell_type": "E"},
        probability=0.5,
        weight=0.1,
        intra_step_rounds=2,
    )
    with pytest.raises(ValueError) as info:
        jtfne.construct(cfg)
    msg = str(info.value)
    assert "adex route only (emitter family 'adex')" in msg
    assert "'hh'" not in msg
