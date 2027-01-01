"""Regression tests for validation and fallback guards in jaxfne.optim.optax_loops."""
from __future__ import annotations

import math
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne.core import MatrixParameterSpec
from jaxfne.optim import optax_loops
from jaxfne.optim.core import _resolve_optimizer, _run_optax_clipped_loop


def _field_model(n: int = 8):
    cfg = (
        jtfne.configuration()
        .network(n=n, cell_types={"E": 0.75, "PV": 0.25})
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann")
        .probe(name="probe", modes=["spikes", "V_m"])
    )
    return jtfne.construct(cfg)


def _rate_obj(n: int = 8):
    return jtfne.rate_targets(groups={"all": list(range(n))}, targets_hz={"all": 15.0})


# ---------------------------------------------------------------------------
# 1. _run_optax_clipped_loop eager fallback: init loss exception
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scalar", [False, True])
def test_clipped_loop_eager_catches_init_loss_failure_and_recovers(scalar):
    optax = pytest.importorskip("optax")
    target = jnp.asarray(1.5, dtype=jnp.float32) if scalar else jnp.asarray([1.5, -0.5], dtype=jnp.float32)
    init_theta = jnp.asarray(0.0, dtype=jnp.float32) if scalar else jnp.asarray([0.0, 0.0], dtype=jnp.float32)
    lo = jnp.asarray(-3.0, dtype=jnp.float32) if scalar else jnp.asarray([-3.0, -3.0], dtype=jnp.float32)
    hi = jnp.asarray(3.0, dtype=jnp.float32) if scalar else jnp.asarray([3.0, 3.0], dtype=jnp.float32)
    calls = {"n": 0}

    def _loss(th):
        calls["n"] += 1
        if calls["n"] == 1:
            raise jax.errors.ConcretizationTypeError(th)
        if calls["n"] == 2:
            raise ValueError("init_boom")
        return jnp.sum((th - target) ** 2)

    _, best_loss, hist, _ = _run_optax_clipped_loop(
        loss_fn=_loss, init_theta=init_theta, lo=lo, hi=hi, tx=optax.sgd(0.2), n_steps=3, scalar=scalar
    )
    assert len(hist) == 3
    assert math.isfinite(best_loss)


def test_clipped_loop_eager_init_loss_failure_all_fail_returns_inf():
    optax = pytest.importorskip("optax")
    init_theta = jnp.asarray([0.0, 0.0], dtype=jnp.float32)
    lo = jnp.asarray([-3.0, -3.0], dtype=jnp.float32)
    hi = jnp.asarray([3.0, 3.0], dtype=jnp.float32)

    def _loss(th):
        raise ValueError("always_boom")

    _, best_loss, hist, fb = _run_optax_clipped_loop(
        loss_fn=_loss, init_theta=init_theta, lo=lo, hi=hi, tx=optax.sgd(0.2), n_steps=2, scalar=False
    )
    assert len(hist) == 2
    assert fb == 2
    assert best_loss == math.inf


# ---------------------------------------------------------------------------
# 2. _resolve_optax_tx: optax_adamw weight_decay validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_wd",
    [True, False, np.bool_(True), float("nan"), float("inf"), float("-inf"), -1e-4, None, "bad"],
)
def test_resolve_optax_tx_rejects_invalid_weight_decay(bad_wd):
    pytest.importorskip("optax")
    spec = jtfne.optax_adamw(
        learning_rate=1e-2,
        weight_decay=0.0,
        differentiability_status="declared_surrogate",
        metadata={"weight_decay": bad_wd},
    )
    with pytest.raises(ValueError, match="weight_decay"):
        optax_loops._resolve_optax_tx(spec)


@pytest.mark.parametrize("good_wd", [0.0, 1e-4])
def test_resolve_optax_tx_accepts_nonnegative_finite_weight_decay(good_wd):
    pytest.importorskip("optax")
    spec = jtfne.optax_adamw(
        learning_rate=1e-2,
        weight_decay=good_wd,
        differentiability_status="declared_surrogate",
    )
    tx = optax_loops._resolve_optax_tx(spec)
    assert tx is not None


# ---------------------------------------------------------------------------
# 3. _tune_source_scale_optax: bounds, clipping, non-finite scale, target/weight
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_bounds",
    [(True, 2.0), (0.5, False), (float("nan"), 2.0), (0.5, float("inf")), (2.0, 0.5)],
)
def test_source_scale_optax_rejects_invalid_bounds(bad_bounds):
    pytest.importorskip("optax")
    model = _field_model(n=8)
    sim = jtfne.simulation(duration_ms=10.0, dt_ms=0.5, seed=0)
    obj = jtfne.objective().loss("hit", metric="source_proxy_abs_mean", target=1.0)
    spec = jtfne.optax_adam(learning_rate=0.05, differentiability_status="declared_surrogate")
    with pytest.raises(ValueError, match="bounds"):
        optax_loops._tune_source_scale_optax(
            model=model,
            simulation=sim,
            objective=obj,
            spec=spec,
            bounds=bad_bounds,
            n_steps=2,
            seed=0,
            base_report={},
        )


def test_source_scale_optax_clips_init_scale_into_bounds():
    pytest.importorskip("optax")
    model = _field_model(n=8)
    sim = jtfne.simulation(duration_ms=10.0, dt_ms=0.5, seed=0)
    baseline = model.simulate(sim)
    old_scale = float(jnp.asarray(model.params["emitter"].source_scale))
    raw_abs_mean = float(jnp.mean(jnp.abs(baseline.field.source_proxy / old_scale)))
    bounds = (old_scale * 2.0, old_scale * 5.0)
    target = raw_abs_mean * bounds[0]
    obj = jtfne.objective().loss("hit", metric="source_proxy_abs_mean", target=target)
    spec = jtfne.optax_adam(learning_rate=0.05, differentiability_status="declared_surrogate")

    res = optax_loops._tune_source_scale_optax(
        model=model,
        simulation=sim,
        objective=obj,
        spec=spec,
        bounds=bounds,
        n_steps=0,
        seed=0,
        base_report={},
    )
    assert res.best_parameters["source_scale"] == pytest.approx(bounds[0])
    assert res.best_score == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("bad_scale", [0.0, float("nan"), float("inf"), float("-inf")])
def test_source_scale_optax_unavailable_for_zero_or_nonfinite_source_scale(bad_scale):
    pytest.importorskip("optax")
    base = _field_model(n=8)
    emitter = replace(base.params["emitter"], source_scale=jnp.asarray(bad_scale, dtype=jnp.float32))
    model = replace(base, params={**base.params, "emitter": emitter})
    sim = jtfne.simulation(duration_ms=10.0, dt_ms=0.5, seed=0)
    obj = jtfne.objective().loss("hit", metric="source_proxy_abs_mean", target=1.0)
    spec = jtfne.optax_adam(learning_rate=0.05, differentiability_status="declared_surrogate")

    res = optax_loops._tune_source_scale_optax(
        model=model,
        simulation=sim,
        objective=obj,
        spec=spec,
        bounds=(0.1, 10.0),
        n_steps=2,
        seed=0,
        base_report={},
    )
    assert res.summary["tuning_status"] == "differentiable_source_scale_unavailable"
    assert res.best_parameters == {}
    assert res.best_score == math.inf


@pytest.mark.parametrize("bad_target", [True, False, float("nan"), float("inf"), float("-inf")])
def test_source_scale_optax_rejects_invalid_target(bad_target):
    pytest.importorskip("optax")
    model = _field_model(n=8)
    sim = jtfne.simulation(duration_ms=10.0, dt_ms=0.5, seed=0)
    # Build raw loss spec directly so Objective.loss() does not coerce bool -> float first.
    obj = replace(
        jtfne.objective(),
        losses=[{"name": "hit", "metric": "source_proxy_abs_mean", "target": bad_target, "weight": 1.0}],
    )
    spec = jtfne.optax_adam(learning_rate=0.05, differentiability_status="declared_surrogate")
    with pytest.raises(ValueError, match="target"):
        optax_loops._tune_source_scale_optax(
            model=model,
            simulation=sim,
            objective=obj,
            spec=spec,
            bounds=(0.1, 10.0),
            n_steps=2,
            seed=0,
            base_report={},
        )


@pytest.mark.parametrize("bad_weight", [True, False, float("nan"), float("inf"), -1.0])
def test_source_scale_optax_rejects_invalid_weight(bad_weight):
    pytest.importorskip("optax")
    model = _field_model(n=8)
    sim = jtfne.simulation(duration_ms=10.0, dt_ms=0.5, seed=0)
    # Build raw loss spec directly so Objective.loss() does not coerce bool -> float first.
    obj = replace(
        jtfne.objective(),
        losses=[{"name": "hit", "metric": "source_proxy_abs_mean", "target": 1.0, "weight": bad_weight}],
    )
    spec = jtfne.optax_adam(learning_rate=0.05, differentiability_status="declared_surrogate")
    with pytest.raises(ValueError, match="weight"):
        optax_loops._tune_source_scale_optax(
            model=model,
            simulation=sim,
            objective=obj,
            spec=spec,
            bounds=(0.1, 10.0),
            n_steps=2,
            seed=0,
            base_report={},
        )


# ---------------------------------------------------------------------------
# 4 & 5. _tune_matrix_agsdr_optax: bounds, non-finite W0, target != 'W', x64
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_bounds",
    [(True, 2.0), (float("nan"), 2.0), (0.5, float("inf")), (2.0, 0.5)],
)
def test_matrix_agsdr_optax_rejects_invalid_bounds(bad_bounds):
    optax = pytest.importorskip("optax")
    model = _field_model(n=8)
    sim = jtfne.simulation(duration_ms=10.0, dt_ms=0.5, seed=0)
    param_specs = {"gAMPA_w": MatrixParameterSpec(mask="all", bounds=bad_bounds)}
    with pytest.raises(ValueError, match="bounds"):
        optax_loops._tune_matrix_agsdr_optax(
            model=model,
            objective=_rate_obj(n=8),
            parameters=param_specs,
            param_specs=param_specs,
            scalar_bounds={"gAMPA_w": bad_bounds},
            inner_optimizer=optax.adam(1e-2),
            inner_steps=1,
            inner_objective=None,
            spec=_resolve_optimizer("AGSDR"),
            generations=1,
            population_size=1,
            seed=0,
            strict=False,
            simulation=sim,
            base_report={},
        )


def test_matrix_agsdr_optax_rejects_nonfinite_entry_limits_from_w0():
    optax = pytest.importorskip("optax")
    base = _field_model(n=4)
    w_bad = jnp.asarray(base.params["emitter"].W).at[0, 0].set(jnp.nan)
    model = replace(base, params={**base.params, "emitter": replace(base.params["emitter"], W=w_bad)})
    sim = jtfne.simulation(duration_ms=10.0, dt_ms=0.5, seed=0)
    param_specs = {"gAMPA_w": MatrixParameterSpec(mask="all", bounds=(0.5, 2.0))}
    with pytest.raises(ValueError, match="non-finite"):
        optax_loops._tune_matrix_agsdr_optax(
            model=model,
            objective=_rate_obj(n=4),
            parameters=param_specs,
            param_specs=param_specs,
            scalar_bounds={"gAMPA_w": (0.5, 2.0)},
            inner_optimizer=optax.adam(1e-2),
            inner_steps=1,
            inner_objective=None,
            spec=_resolve_optimizer("AGSDR"),
            generations=1,
            population_size=1,
            seed=0,
            strict=False,
            simulation=sim,
            base_report={},
        )


def test_matrix_agsdr_optax_rejects_non_w_target():
    optax = pytest.importorskip("optax")
    model = _field_model(n=4)
    sim = jtfne.simulation(duration_ms=10.0, dt_ms=0.5, seed=0)
    param_specs = {"G0": MatrixParameterSpec(mask="all", bounds=(0.5, 2.0), target="G0")}
    with pytest.raises(ValueError, match="target"):
        optax_loops._tune_matrix_agsdr_optax(
            model=model,
            objective=_rate_obj(n=4),
            parameters=param_specs,
            param_specs=param_specs,
            scalar_bounds={"G0": (0.5, 2.0)},
            inner_optimizer=optax.adam(1e-2),
            inner_steps=1,
            inner_objective=None,
            spec=_resolve_optimizer("AGSDR"),
            generations=1,
            population_size=1,
            seed=0,
            strict=False,
            simulation=sim,
            base_report={},
        )


def test_matrix_agsdr_optax_preserves_float64_precision(monkeypatch):
    optax = pytest.importorskip("optax")
    import jaxfne.core as jcore

    base = _field_model(n=4)
    val64 = 1.0 + 1e-12
    w64 = np.full((4, 4), val64, dtype=np.float64)
    model_64 = replace(base, params={**base.params, "emitter": replace(base.params["emitter"], W=w64)})

    def _fake_model_with_params(m, scalars, specs):
        return model_64

    monkeypatch.setattr(jcore, "_model_with_parameters", _fake_model_with_params)
    monkeypatch.setattr(type(model_64), "simulate", lambda self, sim, **kw: None)
    monkeypatch.setattr(
        type(model_64),
        "evaluate",
        lambda self, sigs, obj, strict=False: {"total_loss": 1.0, "all_gates_pass": True},
    )

    sim = jtfne.simulation(duration_ms=10.0, dt_ms=0.5, seed=0)
    param_specs = {"gAMPA_w": MatrixParameterSpec(mask="all", bounds=(0.5, 2.0))}
    res = optax_loops._tune_matrix_agsdr_optax(
        model=model_64,
        objective=_rate_obj(n=4),
        parameters=param_specs,
        param_specs=param_specs,
        scalar_bounds={"gAMPA_w": (0.5, 2.0)},
        inner_optimizer=optax.adam(1e-2),
        inner_steps=0,
        inner_objective=None,
        spec=_resolve_optimizer("AGSDR"),
        generations=1,
        population_size=1,
        seed=0,
        strict=False,
        simulation=sim,
        base_report={},
    )
    assert res.best_parameters["gAMPA_w"][0][0] == val64
    assert res.summary["matrix_parameters"]["gAMPA_w"]["mean"] == pytest.approx(val64, rel=1e-14, abs=0.0)


# ---------------------------------------------------------------------------
# 6. _run_optax_clipped_loop eager fallback: 2D theta & lo_arr/hi_arr dtype
# ---------------------------------------------------------------------------


def test_clipped_loop_eager_handles_2d_theta():
    optax = pytest.importorskip("optax")
    init_theta = jnp.asarray([[0.0, 1.0], [-1.0, 0.5]], dtype=jnp.float32)
    lo = jnp.full((2, 2), -2.0, dtype=jnp.float32)
    hi = jnp.full((2, 2), 2.0, dtype=jnp.float32)
    calls = {"n": 0}

    def _loss(th):
        calls["n"] += 1
        if calls["n"] == 1:
            raise jax.errors.ConcretizationTypeError(th)
        return jnp.sum((th - 0.25) ** 2)

    best_theta, best_loss, hist, fb = _run_optax_clipped_loop(
        loss_fn=_loss, init_theta=init_theta, lo=lo, hi=hi, tx=optax.sgd(0.1), n_steps=3, scalar=False
    )
    assert len(best_theta) == 4
    assert len(hist) == 3
    assert fb == 0
    assert math.isfinite(best_loss)


def test_clipped_loop_eager_preserves_theta_dtype_under_x64():
    optax = pytest.importorskip("optax")
    with jax.enable_x64(True):
        init_theta = jnp.asarray([0.0, 0.5], dtype=jnp.float32)
        seen_dtypes = []
        calls = {"n": 0}

        def _loss(th):
            calls["n"] += 1
            if calls["n"] == 1:
                raise jax.errors.ConcretizationTypeError(th)
            seen_dtypes.append(th.dtype)
            return jnp.sum((th - jnp.asarray(1.0, dtype=th.dtype)) ** 2)

        _run_optax_clipped_loop(
            loss_fn=_loss,
            init_theta=init_theta,
            lo=jnp.asarray(-2.0, dtype=jnp.float64),
            hi=jnp.asarray(2.0, dtype=jnp.float64),
            tx=optax.sgd(0.1),
            n_steps=3,
            scalar=False,
        )
    assert seen_dtypes
    assert all(d == jnp.float32 for d in seen_dtypes), f"dtype promoted: {seen_dtypes}"


# ---------------------------------------------------------------------------
# 7. _tune_scalar_soft_rate_optax: non-finite & bool bounds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_bounds",
    [(True, 2.0), (0.5, False), (float("nan"), 2.0), (0.5, float("inf")), (float("-inf"), 1.0), (2.0, 0.5)],
)
def test_tune_scalar_soft_rate_optax_rejects_invalid_bounds(bad_bounds):
    pytest.importorskip("optax")
    model = _field_model(n=8)
    sim = jtfne.simulation(duration_ms=10.0, dt_ms=0.5, seed=0)
    spec = jtfne.optax_adam(learning_rate=0.05, differentiability_status="declared_surrogate")
    with pytest.raises(ValueError, match="bounds"):
        optax_loops._tune_scalar_soft_rate_optax(
            model=model,
            simulation=sim,
            objective=_rate_obj(n=8),
            spec=spec,
            parameter="drive_gain",
            bounds=bad_bounds,
            n_steps=2,
            seed=0,
            base_report={},
        )


# ---------------------------------------------------------------------------
# 8. _tune_matrix_agsdr_optax: empty W_array, generation_records None, targets_hz
# ---------------------------------------------------------------------------


def test_matrix_agsdr_optax_handles_empty_w_and_nonfinite_scores(monkeypatch):
    optax = pytest.importorskip("optax")
    import jaxfne.core as jcore

    base = _field_model(n=4)
    w_empty = np.zeros((0, 0), dtype=np.float32)
    empty_model = replace(base, params={**base.params, "emitter": replace(base.params["emitter"], W=w_empty)})
    monkeypatch.setattr(jcore, "_model_with_parameters", lambda m, s, p: empty_model)
    monkeypatch.setattr(type(base), "simulate", lambda self, sim, **kw: None)
    monkeypatch.setattr(
        type(base),
        "evaluate",
        lambda self, sigs, obj, strict=False: {"total_loss": 1.0, "all_gates_pass": True},
    )

    sim = jtfne.simulation(duration_ms=10.0, dt_ms=0.5, seed=0)
    param_specs = {"gAMPA_w": MatrixParameterSpec(mask="all", bounds=(0.5, 2.0))}
    res = optax_loops._tune_matrix_agsdr_optax(
        model=base,
        objective=_rate_obj(n=4),
        parameters=param_specs,
        param_specs=param_specs,
        scalar_bounds={"gAMPA_w": (0.5, 2.0)},
        inner_optimizer=optax.adam(1e-2),
        inner_steps=0,
        inner_objective=None,
        spec=_resolve_optimizer("AGSDR"),
        generations=1,
        population_size=1,
        seed=0,
        strict=False,
        simulation=sim,
        base_report={},
    )
    meta = res.summary["matrix_parameters"]["gAMPA_w"]
    assert res.summary["fallback_counts"]["diagnostics_failed"] == 0
    assert meta["finite"] is True
    assert meta["min"] is None
    assert meta["max"] is None
    assert meta["mean"] is None
    assert meta["nonzero"] == 0


def test_matrix_agsdr_optax_generation_records_use_none_for_nonfinite_scores(monkeypatch):
    optax = pytest.importorskip("optax")
    base = _field_model(n=4)

    def _boom(self, sim, **kw):
        raise RuntimeError("score_boom")

    monkeypatch.setattr(type(base), "simulate", _boom)
    sim = jtfne.simulation(duration_ms=10.0, dt_ms=0.5, seed=0)
    param_specs = {"gAMPA_w": MatrixParameterSpec(mask="all", bounds=(0.5, 2.0))}
    res = optax_loops._tune_matrix_agsdr_optax(
        model=base,
        objective=_rate_obj(n=4),
        parameters=param_specs,
        param_specs=param_specs,
        scalar_bounds={"gAMPA_w": (0.5, 2.0)},
        inner_optimizer=optax.adam(1e-2),
        inner_steps=0,
        inner_objective=None,
        spec=_resolve_optimizer("AGSDR"),
        generations=1,
        population_size=1,
        seed=0,
        strict=False,
        simulation=sim,
        base_report={},
    )
    assert res.history[0]["generation_best_score"] is None
    assert res.history[0]["best_score"] is None


def test_matrix_agsdr_optax_skips_inner_loop_when_targets_hz_missing(monkeypatch):
    optax = pytest.importorskip("optax")
    import jaxfne.core as jcore

    base = _field_model(n=4)
    sim = jtfne.simulation(duration_ms=10.0, dt_ms=0.5, seed=0)
    inner_called = {"n": 0}

    def _spy_soft_rate(**kwargs):
        inner_called["n"] += 1
        return jnp.asarray(0.0, dtype=jnp.float32)

    monkeypatch.setattr(jcore, "_evaluate_soft_rate_targets", _spy_soft_rate)

    class _ObjWithoutTargets:
        gates = [{"metadata": {"groups": {"all": [0, 1, 2, 3]}}}]

    monkeypatch.setattr(type(base), "simulate", lambda self, sim, **kw: None)
    monkeypatch.setattr(
        type(base),
        "evaluate",
        lambda self, sigs, obj, strict=False: {"total_loss": 1.0, "all_gates_pass": True},
    )

    param_specs = {"gAMPA_w": MatrixParameterSpec(mask="all", bounds=(0.5, 2.0))}
    res = optax_loops._tune_matrix_agsdr_optax(
        model=base,
        objective=_ObjWithoutTargets(),
        parameters=param_specs,
        param_specs=param_specs,
        scalar_bounds={"gAMPA_w": (0.5, 2.0)},
        inner_optimizer=optax.adam(1e-2),
        inner_steps=2,
        inner_objective=None,
        spec=_resolve_optimizer("AGSDR"),
        generations=1,
        population_size=1,
        seed=0,
        strict=False,
        simulation=sim,
        base_report={},
    )
    assert inner_called["n"] == 0
    assert res.summary["fallback_counts"]["inner_loop_step_failed"] == 0
    assert res.summary["fallback_counts"]["candidate_refinement_failed"] == 0


# ---------------------------------------------------------------------------
# 9. Helper edge cases: huge int overflow, 0-d bool ndarray, str/bytes/bytearray
# ---------------------------------------------------------------------------


def test_as_finite_real_converts_overflow_to_value_error():
    with pytest.raises(ValueError, match="finite"):
        optax_loops._as_finite_real(10**400, "x")


@pytest.mark.parametrize("bad_bool", [np.array(True), jnp.array(True)])
def test_as_finite_real_rejects_bool_arrays(bad_bool):
    with pytest.raises(ValueError, match="bool"):
        optax_loops._as_finite_real(bad_bool, "x")


@pytest.mark.parametrize("bad_bounds", ["12", b"12", bytearray(b"12")])
def test_as_finite_bounds_rejects_string_and_byte_sequences(bad_bounds):
    with pytest.raises(ValueError, match="pair"):
        optax_loops._as_finite_bounds(bad_bounds, name="bounds")


# ---------------------------------------------------------------------------
# 10. _tune_matrix_agsdr_optax: scalar_bounds validation & overflow-safe midpoint
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "extreme_bounds, expected_mid",
    [
        ((2e38, 3e38), 2.5e38),
        ((-3e38, 3e38), 0.0),
    ],
)
def test_matrix_agsdr_optax_midpoint_avoids_float32_overflow(monkeypatch, extreme_bounds, expected_mid):
    optax = pytest.importorskip("optax")
    import jaxfne.optim.core as opt_core

    base = _field_model(n=4)
    sim = jtfne.simulation(duration_ms=10.0, dt_ms=0.5, seed=0)
    captured_centers: list[np.ndarray] = []

    def _capture_candidates(center, lows, highs, exploration, noise):
        captured_centers.append(np.asarray(center))
        raise RuntimeError("captured_center")

    monkeypatch.setattr(opt_core, "_agsdr_candidates_from_noise", _capture_candidates)
    with pytest.raises(RuntimeError, match="captured_center"):
        optax_loops._tune_matrix_agsdr_optax(
            model=base,
            objective=_rate_obj(n=4),
            parameters={},
            param_specs={},
            scalar_bounds={"gAMPA_w": extreme_bounds},
            inner_optimizer=optax.adam(1e-2),
            inner_steps=0,
            inner_objective=None,
            spec=_resolve_optimizer("AGSDR"),
            generations=1,
            population_size=1,
            seed=0,
            strict=False,
            simulation=sim,
            base_report={},
        )
    assert len(captured_centers) == 1
    mid = float(captured_centers[0][0])
    assert math.isfinite(mid)
    assert math.isclose(mid, expected_mid, rel_tol=1e-5, abs_tol=1e-5)


def test_matrix_agsdr_optax_midpoint_preserves_equal_float32_subnormal(monkeypatch):
    optax = pytest.importorskip("optax")
    import jaxfne.optim.core as opt_core

    sub = float(np.float32(1.4e-45))
    assert sub > 0.0
    base = _field_model(n=4)
    sim = jtfne.simulation(duration_ms=10.0, dt_ms=0.5, seed=0)
    captured_centers: list[np.ndarray] = []

    def _capture_candidates(center, lows, highs, exploration, noise):
        captured_centers.append(np.asarray(center))
        raise RuntimeError("captured_center")

    monkeypatch.setattr(opt_core, "_agsdr_candidates_from_noise", _capture_candidates)
    with pytest.raises(RuntimeError, match="captured_center"):
        optax_loops._tune_matrix_agsdr_optax(
            model=base,
            objective=_rate_obj(n=4),
            parameters={},
            param_specs={},
            scalar_bounds={"gAMPA_w": (sub, sub)},
            inner_optimizer=optax.adam(1e-2),
            inner_steps=0,
            inner_objective=None,
            spec=_resolve_optimizer("AGSDR"),
            generations=1,
            population_size=1,
            seed=0,
            strict=False,
            simulation=sim,
            base_report={},
        )
    assert len(captured_centers) == 1
    assert float(captured_centers[0][0]) == sub


@pytest.mark.parametrize(
    "bad_bounds",
    [(2.0, 1.0), (float("nan"), 1.0), (0.0, float("inf")), (True, 2.0), (1e40, 2e40)],
)
def test_matrix_agsdr_optax_validates_scalar_bounds(bad_bounds):
    optax = pytest.importorskip("optax")
    base = _field_model(n=4)
    sim = jtfne.simulation(duration_ms=10.0, dt_ms=0.5, seed=0)
    with pytest.raises(ValueError, match="bounds"):
        optax_loops._tune_matrix_agsdr_optax(
            model=base,
            objective=_rate_obj(n=4),
            parameters={},
            param_specs={},
            scalar_bounds={"gAMPA_w": bad_bounds},
            inner_optimizer=optax.adam(1e-2),
            inner_steps=0,
            inner_objective=None,
            spec=_resolve_optimizer("AGSDR"),
            generations=1,
            population_size=1,
            seed=0,
            strict=False,
            simulation=sim,
            base_report={},
        )
