"""Tests of optim guards, merged from 6 files; each part starts with its old file name."""
from __future__ import annotations

import ast
import inspect
import math
import textwrap

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne._model import Model
from jaxfne.objectives import (
    compute_synchrony_metric,
    spectrolaminar_objective,
    spectrolaminar_objective_factory,
    spectrolaminar_profile_score,
)
from jaxfne.optim import optax_loops
from jaxfne.optim.core import _run_optax_clipped_loop

# --- objectives_guards ---
# Regression guards for spectrolaminar objectives, nulls, and synchrony checks.
TARGET_AB = np.array([0.2, 0.3, 0.15, 0.1, 0.08, 0.05, 0.03, 0.02])
TARGET_GAMMA = np.array([0.05, 0.03, 0.08, 0.15, 0.2, 0.18, 0.12, 0.08])


def _readout() -> dict:
    return {"alpha_beta": TARGET_AB.copy(), "gamma": TARGET_GAMMA.copy()}


# ── H2: custom similarity_metric receives documented readout dict schema ─────
def test_custom_similarity_metric_receives_documented_schema_in_nulls():
    seen_null_keys: list[set[str]] = []
    seen_null_types: list[str] = []

    def metric(r: dict, targets: tuple[np.ndarray, np.ndarray]) -> float:
        ab = r["alpha_beta"]
        gamma = r["gamma"]
        if "null_type" in r:
            seen_null_keys.append(set(r.keys()))
            seen_null_types.append(r["null_type"])
        t_ab, t_g = targets
        mse = float(np.mean((ab - t_ab) ** 2) + np.mean((gamma - t_g) ** 2))
        return float(100.0 * np.exp(-3.0 * mse))

    report = spectrolaminar_objective(
        _readout(),
        TARGET_AB,
        TARGET_GAMMA,
        nulls=["layer_shuffle"],
        null_n_samples=6,
        null_seed=0,
        similarity_metric=metric,
    )
    assert report["score_type"] == "null_normalized_similarity"
    assert len(seen_null_keys) == 6
    assert all({"alpha_beta", "gamma", "null_type"} <= k for k in seen_null_keys)
    assert all(t == "layer_shuffle" for t in seen_null_types)


# ── H3: null validation and total null failure fail closed ───────────────────
@pytest.mark.parametrize("bad_n", [0, -1, True, False, 2.5, "4"])
def test_non_empty_nulls_rejects_invalid_null_n_samples(bad_n):
    with pytest.raises(ValueError, match="null_n_samples"):
        spectrolaminar_objective(
            _readout(),
            TARGET_AB,
            TARGET_GAMMA,
            nulls=["layer_shuffle"],
            null_n_samples=bad_n,
        )


def test_unknown_null_name_raises_value_error():
    with pytest.raises(ValueError, match="Unknown null type"):
        spectrolaminar_objective(
            _readout(),
            TARGET_AB,
            TARGET_GAMMA,
            nulls=["layer_shuffle", "not_a_real_null"],
            null_n_samples=4,
            null_seed=0,
        )


def test_zero_surviving_null_samples_fails_closed():
    def always_invalid(r: dict, targets: tuple[np.ndarray, np.ndarray]) -> float:
        raise ValueError("invalid null draw")

    with pytest.raises(ValueError, match="0 of 5 survived"):
        spectrolaminar_objective(
            _readout(),
            TARGET_AB,
            TARGET_GAMMA,
            nulls=["layer_shuffle"],
            null_n_samples=5,
            null_seed=0,
            similarity_metric=always_invalid,
        )


def test_zero_surviving_nan_null_samples_fails_closed():
    def always_nan(r: dict, targets: tuple[np.ndarray, np.ndarray]) -> float:
        if "null_type" in r:
            return float("nan")
        return 50.0

    with pytest.raises(ValueError, match="0 of 5 survived"):
        spectrolaminar_objective(
            _readout(),
            TARGET_AB,
            TARGET_GAMMA,
            nulls=["layer_shuffle"],
            null_n_samples=5,
            null_seed=0,
            similarity_metric=always_nan,
        )


def test_zero_surviving_null_samples_honors_min_valid_samples_error():
    def always_invalid(r: dict, targets: tuple[np.ndarray, np.ndarray]) -> float:
        raise ValueError("invalid null draw")

    with pytest.raises(ValueError, match="0 of 4 survived"):
        spectrolaminar_objective(
            _readout(),
            TARGET_AB,
            TARGET_GAMMA,
            nulls=["layer_shuffle"],
            null_n_samples=4,
            null_seed=0,
            null_min_valid_samples=3,
            similarity_metric=always_invalid,
        )


# ── H4: synchrony_bin_ms and synchrony_dt_ms forwarded ───────────────────────
def test_spectrolaminar_objective_forwards_synchrony_bin_and_dt():
    rng = np.random.default_rng(7)
    spikes = rng.integers(0, 2, size=(200, 12)).astype(float)
    expected = compute_synchrony_metric(
        spikes, bin_ms=10.0, dt_ms=1.0, method="variance"
    )
    report = spectrolaminar_objective(
        _readout(),
        TARGET_AB,
        TARGET_GAMMA,
        synchrony_metric="variance",
        synchrony_spikes=spikes,
        synchrony_threshold=1.0,
        synchrony_bin_ms=10.0,
        synchrony_dt_ms=1.0,
    )
    assert report["synchrony_checked"] is True
    assert report["synchrony_value"] == pytest.approx(expected)


def test_factory_forwards_synchrony_bin_and_dt():
    rng = np.random.default_rng(13)
    spikes = rng.integers(0, 2, size=(200, 12)).astype(float)
    expected = compute_synchrony_metric(
        spikes, bin_ms=10.0, dt_ms=1.0, method="variance"
    )
    obj = spectrolaminar_objective_factory(
        TARGET_AB,
        TARGET_GAMMA,
        synchrony_metric="variance",
        synchrony_threshold=1.0,
        synchrony_bin_ms=10.0,
        synchrony_dt_ms=1.0,
    )
    report = obj(_readout(), synchrony_spikes=spikes)
    assert report["synchrony_checked"] is True
    assert report["synchrony_value"] == pytest.approx(expected)


# ── M1: synchrony_checked requires both spikes and metric ────────────────────
def test_synchrony_checked_false_when_metric_missing():
    spikes = np.ones((100, 4))
    report = spectrolaminar_objective(
        _readout(),
        TARGET_AB,
        TARGET_GAMMA,
        synchrony_spikes=spikes,
        synchrony_metric=None,
    )
    assert report["synchrony_checked"] is False
    assert report["synchrony_value"] is None


# ── M2: compute_synchrony_metric and threshold validation ────────────────────
@pytest.mark.parametrize("bad_shape", [(10,), (2, 3, 4)])
def test_compute_synchrony_metric_rejects_non_2d_spikes(bad_shape):
    with pytest.raises(ValueError, match="2-D"):
        compute_synchrony_metric(np.ones(bad_shape))


@pytest.mark.parametrize("bad_bin_ms", [0.0, -5.0, float("nan"), float("inf"), True])
def test_compute_synchrony_metric_rejects_invalid_bin_ms(bad_bin_ms):
    with pytest.raises(ValueError, match="bin_ms"):
        compute_synchrony_metric(np.ones((200, 4)), bin_ms=bad_bin_ms, dt_ms=0.1)


@pytest.mark.parametrize("bad_dt_ms", [0.0, -0.1, float("nan"), float("inf"), False])
def test_compute_synchrony_metric_rejects_invalid_dt_ms(bad_dt_ms):
    with pytest.raises(ValueError, match="dt_ms"):
        compute_synchrony_metric(np.ones((200, 4)), bin_ms=5.0, dt_ms=bad_dt_ms)


def test_compute_synchrony_metric_rejects_non_finite_spikes():
    spikes = np.ones((200, 4))
    spikes[10, 1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        compute_synchrony_metric(spikes)


def test_compute_synchrony_metric_rejects_zero_bin_steps():
    with pytest.raises(ValueError, match="bin_steps"):
        compute_synchrony_metric(np.ones((200, 4)), bin_ms=1e-320, dt_ms=1.0)


@pytest.mark.parametrize("bad_thresh", [float("nan"), float("inf"), float("-inf"), True])
def test_spectrolaminar_objective_rejects_non_finite_synchrony_threshold(bad_thresh):
    with pytest.raises(ValueError, match="synchrony_threshold"):
        spectrolaminar_objective(
            _readout(),
            TARGET_AB,
            TARGET_GAMMA,
            synchrony_spikes=np.ones((200, 4)),
            synchrony_metric="variance",
            synchrony_threshold=bad_thresh,
        )


def test_spectrolaminar_objective_fails_closed_on_non_finite_synchrony_value(monkeypatch):
    monkeypatch.setattr(
        "jaxfne.objectives.compute_synchrony_metric",
        lambda *args, **kwargs: float("nan"),
    )
    with pytest.raises(ValueError, match="non-finite"):
        spectrolaminar_objective(
            _readout(),
            TARGET_AB,
            TARGET_GAMMA,
            synchrony_spikes=np.ones((200, 4)),
            synchrony_metric="variance",
            synchrony_threshold=0.5,
        )


def test_compute_synchrony_metric_variance_docstring_notes_cv():
    doc = (compute_synchrony_metric.__doc__ or "").lower()
    assert "coefficient of variation" in doc or "cv" in doc
    assert "std" in doc and "mean" in doc


# ── M3: spectrolaminar_profile_score shape and finiteness validation ─────────
def test_profile_score_rejects_non_1d_or_empty_profiles():
    bad_2d = np.ones((2, 4))
    with pytest.raises(ValueError, match="1-D"):
        spectrolaminar_profile_score(
            {"alpha_beta": bad_2d, "gamma": TARGET_GAMMA}, TARGET_AB, TARGET_GAMMA
        )
    empty = np.array([])
    with pytest.raises(ValueError, match="non-empty"):
        spectrolaminar_profile_score(
            {"alpha_beta": empty, "gamma": empty}, empty, empty
        )


def test_profile_score_rejects_mismatched_profile_shapes():
    with pytest.raises(ValueError, match="shape"):
        spectrolaminar_profile_score(_readout(), TARGET_AB[:-1], TARGET_GAMMA)
    with pytest.raises(ValueError, match="shape"):
        spectrolaminar_profile_score(_readout(), TARGET_AB, TARGET_GAMMA[:-1])
    with pytest.raises(ValueError, match="shape"):
        spectrolaminar_profile_score(
            {"alpha_beta": TARGET_AB, "gamma": TARGET_GAMMA[:-1]},
            TARGET_AB,
            TARGET_GAMMA[:-1],
        )


@pytest.mark.parametrize("bad_sim", [float("nan"), float("inf"), float("-inf")])
def test_profile_score_rejects_non_finite_similarity(bad_sim):
    with pytest.raises(ValueError, match="finite"):
        spectrolaminar_profile_score(
            _readout(),
            TARGET_AB,
            TARGET_GAMMA,
            similarity_metric=lambda r, t: bad_sim,
        )


def test_profile_score_rejects_nan_in_default_mse():
    r = _readout()
    r["alpha_beta"][0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        spectrolaminar_profile_score(r, TARGET_AB, TARGET_GAMMA)


# --- optax_loops_b63 ---
# Regression tests for optax_loops.py numerical and fallback-accounting fixes.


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
# 1. _tune_matrix_agsdr_optax: invalid (NaN/Inf) gradients & non-array opt_state
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_matrix_inner_loop_holds_weights_and_state_on_nonfinite_grad(monkeypatch, bad_value):
    optax = pytest.importorskip("optax")
    import jaxfne.core as jcore

    @jax.custom_jvp
    def _finite_loss_bad_grad(v_m: jax.Array) -> jax.Array:
        return jnp.asarray(1.0, dtype=v_m.dtype)

    @_finite_loss_bad_grad.defjvp
    def _finite_loss_bad_grad_jvp(primals, tangents):
        (v_m,) = primals
        (v_m_dot,) = tangents
        primal_out = jnp.asarray(1.0, dtype=v_m.dtype)
        tangent_out = jnp.asarray(bad_value, dtype=v_m.dtype) * jnp.sum(v_m_dot)
        return primal_out, tangent_out

    def _stub_soft_rate(*, V_m, **kwargs):
        return _finite_loss_bad_grad(V_m)

    monkeypatch.setattr(jcore, "_evaluate_soft_rate_targets", _stub_soft_rate)

    base_tx = optax.adam(learning_rate=0.05)
    seen_counts = []

    def _init_with_tag(params):
        return (base_tx.init(params), optax.EmptyState())

    def _update_with_tag(updates, state, params=None):
        inner_state, tag = state
        new_updates, new_inner_state = base_tx.update(updates, inner_state, params=params)
        seen_counts.append(new_inner_state[0].count)
        return new_updates, (new_inner_state, tag)

    wrapped_tx = optax.GradientTransformation(_init_with_tag, _update_with_tag)

    model = _field_model(n=8)
    sim = jtfne.simulation(duration_ms=10.0, dt_ms=0.5, seed=0)
    opt = jtfne.agsdr(
        parameters={"gAMPA_w": jtfne.matrix_parameter(mask="all", bounds=(0.5, 2.0))},
        inner_optimizer=wrapped_tx,
        inner_steps=3,
        generations=1,
        population_size=1,
        seed=0,
    )
    res = model.tune(objectives=_rate_obj(n=8), optimizer=opt, simulation=sim)
    assert res.summary["fallback_counts"]["inner_loop_step_failed"] == 3
    W_out = np.asarray(res.best_parameters["gAMPA_w"], dtype=float)
    assert np.isfinite(W_out).all(), f"non-finite weights after {bad_value} grad"
    assert res.summary["fallback_counts"]["candidate_refinement_failed"] == 0


# ---------------------------------------------------------------------------
# 2. _tune_matrix_agsdr_optax: no dict mutation inside _inner_loss_fn
# ---------------------------------------------------------------------------
def test_matrix_inner_loss_fn_has_no_fallback_counts_mutation():
    src = textwrap.dedent(inspect.getsource(optax_loops._tune_matrix_agsdr_optax))
    tree = ast.parse(src)
    inner_fn = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_inner_loss_fn":
            inner_fn = node
            break
    assert inner_fn is not None
    mutated = []
    for node in ast.walk(inner_fn):
        if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Subscript):
            if isinstance(node.target.value, ast.Name) and node.target.value.id == "fallback_counts":
                mutated.append(node.lineno)
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name):
                    if tgt.value.id == "fallback_counts":
                        mutated.append(node.lineno)
    assert not mutated, f"_inner_loss_fn mutates fallback_counts at lines {mutated}"


def test_matrix_inner_loop_counts_failing_steps_via_scan_carry(monkeypatch):
    optax = pytest.importorskip("optax")
    model = _field_model(n=8)
    sim = jtfne.simulation(duration_ms=10.0, dt_ms=0.5, seed=0)
    opt = jtfne.agsdr(
        parameters={"gAMPA_w": jtfne.matrix_parameter(mask="all", bounds=(0.5, 2.0))},
        inner_optimizer=optax.adam(1e-2),
        inner_steps=3,
        generations=1,
        population_size=1,
        seed=0,
    )

    def _boom(self, simulation, **kwargs):
        raise RuntimeError("inner_boom")

    monkeypatch.setattr(Model, "simulate", _boom)
    res = model.tune(objectives=_rate_obj(n=8), optimizer=opt, simulation=sim)
    assert res.summary["fallback_counts"]["inner_loop_step_failed"] == 3


# ---------------------------------------------------------------------------
# 3. _tune_source_scale_optax: nonfinite grad guard & NaN init_loss handling
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_grad", [float("nan"), float("inf")])
def test_source_scale_optax_holds_scale_and_state_on_nonfinite_grad(monkeypatch, bad_grad):
    pytest.importorskip("optax")
    model = _field_model(n=8)
    sim = jtfne.simulation(duration_ms=10.0, dt_ms=0.5, seed=0)
    baseline = model.simulate(sim)
    old_scale = float(jnp.asarray(model.params["emitter"].source_scale))
    target = float(abs(baseline.field.source_proxy).mean()) * 1.5
    obj = jtfne.objective().loss("hit", metric="source_proxy_abs_mean", target=target)
    spec = jtfne.optax_adam(learning_rate=0.1, differentiability_status="declared_surrogate")

    real_vag = jax.value_and_grad

    def _poisoned_vag(fn):
        inner = real_vag(fn)

        def _wrapped(x):
            val, _ = inner(x)
            return val, jnp.asarray(bad_grad, dtype=x.dtype)

        return _wrapped

    monkeypatch.setattr(optax_loops.jax, "value_and_grad", _poisoned_vag)

    res = model.tune(objectives=obj, optimizer=spec, simulation=sim, steps=4)
    assert math.isfinite(res.best_score)
    for row in res.history:
        assert math.isfinite(row["source_scale"])
        np.testing.assert_allclose(row["source_scale"], old_scale, rtol=0.0, atol=0.0)


def test_source_scale_optax_recovers_from_nan_init_loss(monkeypatch):
    pytest.importorskip("optax")
    model = _field_model(n=8)
    sim = jtfne.simulation(duration_ms=10.0, dt_ms=0.5, seed=0)
    baseline = model.simulate(sim)
    target = float(abs(baseline.field.source_proxy).mean()) * 1.5
    obj = jtfne.objective().loss("hit", metric="source_proxy_abs_mean", target=target)
    spec = jtfne.optax_adam(learning_rate=0.05, differentiability_status="declared_surrogate")

    real_mean = jnp.mean
    calls = {"n": 0}

    def _nan_first_mean(x, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return jnp.asarray(jnp.nan, dtype=x.dtype)
        return real_mean(x, *args, **kwargs)

    monkeypatch.setattr(optax_loops.jnp, "mean", _nan_first_mean)

    res = model.tune(objectives=obj, optimizer=spec, simulation=sim, steps=4)
    assert math.isfinite(res.best_score), f"NaN init_loss locked best_score={res.best_score}"


# ---------------------------------------------------------------------------
# 4. _run_optax_clipped_loop: NaN init_loss & single-counted eager fallback
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("scalar", [False, True])
def test_run_optax_clipped_loop_scan_recovers_from_nan_init_loss(scalar):
    optax = pytest.importorskip("optax")
    target = jnp.asarray(1.5, dtype=jnp.float32) if scalar else jnp.asarray([1.5, -0.5], dtype=jnp.float32)
    init_theta = jnp.asarray(0.0, dtype=jnp.float32) if scalar else jnp.asarray([0.0, 0.0], dtype=jnp.float32)
    lo = jnp.asarray(-3.0, dtype=jnp.float32) if scalar else jnp.asarray([-3.0, -3.0], dtype=jnp.float32)
    hi = jnp.asarray(3.0, dtype=jnp.float32) if scalar else jnp.asarray([3.0, 3.0], dtype=jnp.float32)
    calls = {"n": 0}

    def _loss(th):
        calls["n"] += 1
        if calls["n"] == 1:
            return jnp.asarray(jnp.nan, dtype=th.dtype)
        return jnp.sum((th - target) ** 2)

    _, best_loss, _, _ = _run_optax_clipped_loop(
        loss_fn=_loss, init_theta=init_theta, lo=lo, hi=hi, tx=optax.sgd(0.2), n_steps=4, scalar=scalar
    )
    assert math.isfinite(best_loss), f"scan NaN init_loss locked best_loss={best_loss}"


@pytest.mark.parametrize("scalar", [False, True])
def test_run_optax_clipped_loop_eager_recovers_from_nan_init_loss(scalar):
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
            return jnp.asarray(jnp.nan, dtype=th.dtype)
        return jnp.sum((th - target) ** 2)

    _, best_loss, _, fb = _run_optax_clipped_loop(
        loss_fn=_loss, init_theta=init_theta, lo=lo, hi=hi, tx=optax.sgd(0.2), n_steps=4, scalar=scalar
    )
    assert fb == 0
    assert math.isfinite(best_loss), f"eager NaN init_loss locked best_loss={best_loss}"


@pytest.mark.parametrize("scalar", [False, True])
def test_run_optax_clipped_loop_eager_counts_exception_once_per_step(scalar):
    optax = pytest.importorskip("optax")
    init_theta = jnp.asarray(0.0, dtype=jnp.float32) if scalar else jnp.asarray([0.0, 0.0], dtype=jnp.float32)
    lo = jnp.asarray(-3.0, dtype=jnp.float32) if scalar else jnp.asarray([-3.0, -3.0], dtype=jnp.float32)
    hi = jnp.asarray(3.0, dtype=jnp.float32) if scalar else jnp.asarray([3.0, 3.0], dtype=jnp.float32)
    calls = {"n": 0}

    def _loss(th):
        calls["n"] += 1
        if calls["n"] == 1:
            raise jax.errors.ConcretizationTypeError(th)
        if calls["n"] == 2:
            return jnp.asarray(1.0, dtype=th.dtype)
        raise ValueError("step_boom")

    _, best_loss, hist, fb = _run_optax_clipped_loop(
        loss_fn=_loss, init_theta=init_theta, lo=lo, hi=hi, tx=optax.sgd(0.2), n_steps=4, scalar=scalar
    )
    assert len(hist) == 4
    assert fb == 4, f"expected 4 fallback counts (once per step), got {fb}"
    assert best_loss == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 5. _tune_learning_rate rejects inf; _tune_scalar_soft_rate_optax rejects inverted bounds
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_lr", [float("inf"), float("-inf"), float("nan"), 0.0, -1e-3])
def test_tune_learning_rate_rejects_nonfinite_and_nonpositive(bad_lr):
    spec = jtfne.optax_adam(learning_rate=bad_lr, differentiability_status="declared_surrogate")
    with pytest.raises(ValueError, match="learning_rate"):
        optax_loops._tune_learning_rate(spec)


def test_tune_scalar_soft_rate_optax_rejects_inverted_bounds():
    pytest.importorskip("optax")
    model = _field_model(n=8)
    sim = jtfne.simulation(duration_ms=10.0, dt_ms=0.5, seed=0)
    spec = jtfne.optax_adam(learning_rate=0.05, differentiability_status="declared_surrogate")
    with pytest.raises(ValueError, match="bounds"):
        model.tune(
            objectives=_rate_obj(n=8),
            optimizer=spec,
            simulation=sim,
            parameter="drive_gain",
            bounds=(2.0, 0.5),
            steps=2,
        )


# --- optax_loops_guards ---
# Regression tests for validation and fallback guards in jaxfne.optim.optax_loops.
from dataclasses import replace

from jaxfne.core import MatrixParameterSpec
from jaxfne.optim.core import _resolve_optimizer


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


# --- optim_core_guards ---
# Regression guards for jaxfne.optim.core and jaxfne.optim.bounds.
import json

from jaxfne.optim import (
    OptimizerSpec,
    _agsdr_candidates_from_noise,
    _run_agsdr_optimization_loop,
    agsdr,
    apply_parameter_constraints,
    enforce_parameter_bounds,
    gsdr,
    gsgd,
    optax_adam,
    optax_sgd,
    propose_blackbox_candidates,
    random_search,
)
from jaxfne.optim import _resolve_optimizer as _resolve_optimizer_optim_core_guards


def _sphere(candidate: dict[str, float]) -> float:
    return sum(v * v for v in candidate.values())


# ---------------------------------------------------------------------------
# agsdr() multi-param vs single-param defaults
# ---------------------------------------------------------------------------
class TestAgsdrDefaults:
    def test_multiparam_uses_multiparam_defaults_when_omitted(self):
        spec = agsdr(parameters={"x": (0.0, 1.0)})
        assert spec.alpha == 0.65
        assert spec.exploration == 0.18

    def test_multiparam_preserves_explicit_legacy_default_values(self):
        spec = agsdr(parameters={"x": (0.0, 1.0)}, alpha=0.7, exploration=0.05)
        assert spec.alpha == 0.7
        assert spec.exploration == 0.05

    def test_multiparam_preserves_single_explicit_override(self):
        spec_a = agsdr(parameters={"x": (0.0, 1.0)}, alpha=0.7)
        assert spec_a.alpha == 0.7
        assert spec_a.exploration == 0.18

        spec_e = agsdr(parameters={"x": (0.0, 1.0)}, exploration=0.05)
        assert spec_e.alpha == 0.65
        assert spec_e.exploration == 0.05

    def test_single_param_defaults_and_explicit_overrides(self):
        spec = agsdr()
        assert spec.alpha == 0.7
        assert spec.exploration == 0.05

        spec_override = agsdr(alpha=0.65, exploration=0.18)
        assert spec_override.alpha == 0.65
        assert spec_override.exploration == 0.18


# ---------------------------------------------------------------------------
# _run_agsdr_optimization_loop() float64 bounds precision & clamping
# ---------------------------------------------------------------------------
class TestAgsdrBoundsPrecision:
    def test_narrow_bounds_refused_when_collapsed_in_float32(self):
        orig_x64 = jax.config.read("jax_enable_x64")
        try:
            jax.config.update("jax_enable_x64", False)
            with pytest.raises(ValueError, match="collapse|zero span"):
                _run_agsdr_optimization_loop(
                    evaluate_fn=_sphere,
                    parameter_bounds={"x": (100.0, 100.000001)},
                    n_generations=2,
                    n_population=4,
                    seed=0,
                )
        finally:
            jax.config.update("jax_enable_x64", orig_x64)

    def test_narrow_bounds_run_in_float64_when_x64_enabled(self):
        orig_x64 = jax.config.read("jax_enable_x64")
        try:
            jax.config.update("jax_enable_x64", True)
            if not jax.config.read("jax_enable_x64"):
                pytest.skip("Environment does not support JAX x64 mode.")
            lo, hi = 100.0, 100.000001
            result = _run_agsdr_optimization_loop(
                evaluate_fn=_sphere,
                parameter_bounds={"x": (lo, hi)},
                n_generations=2,
                n_population=6,
                seed=0,
            )
            vals = [c["x"] for c in result["all_candidates"]]
            assert all(lo <= v <= hi for v in vals)
            assert max(vals) > min(vals)
        finally:
            jax.config.update("jax_enable_x64", orig_x64)

    def test_log_bounds_candidates_clamped_to_exact_float64_bounds(self):
        orig_x64 = jax.config.read("jax_enable_x64")
        try:
            jax.config.update("jax_enable_x64", False)
            lo, hi = 0.01, 100.0
            result = _run_agsdr_optimization_loop(
                evaluate_fn=_sphere,
                parameter_bounds={"x": (lo, hi, "log")},
                n_generations=2,
                n_population=64,
                exploration=10.0,
                seed=0,
            )
            vals = [c["x"] for c in result["all_candidates"]]
            assert all(lo <= v <= hi for v in vals), (
                f"out of [{lo}, {hi}]: min={min(vals)!r}, max={max(vals)!r}"
            )
            assert any(v == lo for v in vals)
            assert any(v == hi for v in vals)
        finally:
            jax.config.update("jax_enable_x64", orig_x64)


# ---------------------------------------------------------------------------
# _run_agsdr_optimization_loop() hyperparameter & initial value validation
# ---------------------------------------------------------------------------
class TestAgsdrInputValidation:
    @pytest.mark.parametrize(
        "bad_alpha",
        [float("nan"), float("inf"), float("-inf"), -0.01, 1.01],
    )
    def test_invalid_alpha_raises(self, bad_alpha):
        with pytest.raises(ValueError, match="alpha"):
            _run_agsdr_optimization_loop(
                evaluate_fn=_sphere,
                parameter_bounds={"x": (0.0, 1.0)},
                n_generations=1,
                n_population=2,
                alpha=bad_alpha,
            )

    @pytest.mark.parametrize("good_alpha", [0.0, 1.0])
    def test_boundary_alpha_allowed(self, good_alpha):
        res = _run_agsdr_optimization_loop(
            evaluate_fn=_sphere,
            parameter_bounds={"x": (0.0, 1.0)},
            n_generations=1,
            n_population=2,
            alpha=good_alpha,
        )
        assert math.isfinite(res["best_score"])

    @pytest.mark.parametrize(
        "bad_exploration",
        [float("nan"), float("inf"), float("-inf"), -0.01],
    )
    def test_invalid_exploration_raises(self, bad_exploration):
        with pytest.raises(ValueError, match="exploration"):
            _run_agsdr_optimization_loop(
                evaluate_fn=_sphere,
                parameter_bounds={"x": (0.0, 1.0)},
                n_generations=1,
                n_population=2,
                exploration=bad_exploration,
            )

    def test_zero_exploration_allowed(self):
        res = _run_agsdr_optimization_loop(
            evaluate_fn=_sphere,
            parameter_bounds={"x": (0.0, 1.0)},
            n_generations=1,
            n_population=3,
            exploration=0.0,
        )
        assert all(c["x"] == pytest.approx(0.5) for c in res["all_candidates"])

    @pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
    def test_nonfinite_linear_initial_parameter_raises(self, bad_val):
        with pytest.raises(ValueError, match="finite"):
            _run_agsdr_optimization_loop(
                evaluate_fn=_sphere,
                parameter_bounds={"x": (0.0, 1.0)},
                n_generations=1,
                n_population=2,
                initial_parameters={"x": bad_val},
            )

    @pytest.mark.parametrize(
        "bad_val",
        [float("nan"), float("inf"), float("-inf"), 0.0, -1.0],
    )
    def test_invalid_log_initial_parameter_raises(self, bad_val):
        with pytest.raises(ValueError):
            _run_agsdr_optimization_loop(
                evaluate_fn=_sphere,
                parameter_bounds={"x": (0.1, 10.0, "log")},
                n_generations=1,
                n_population=2,
                initial_parameters={"x": bad_val},
            )


# ---------------------------------------------------------------------------
# _resolve_optimizer() rejects unwired inner_optimizer on AGSDROptimizerSpec
# ---------------------------------------------------------------------------
class TestResolveOptimizerInnerGuard:
    def test_unwired_agsdr_transform_as_inner_optimizer_rejected(self):
        optax = pytest.importorskip("optax")
        from jaxfne.optim.agsdr import agsdr_optax_transform

        tx = agsdr_optax_transform(optax.adam(1e-2), mode="AGSDR-H")
        spec = jtfne.agsdr(
            parameters={"gAMPA_w": jtfne.matrix_parameter(mask="all", bounds=(0.1, 2.0))},
            inner_optimizer=tx,
            inner_steps=2,
        )
        with pytest.raises(ValueError, match="aux_updates"):
            _resolve_optimizer_optim_core_guards(spec)

    def test_supervised_agsdr_transform_as_inner_optimizer_allowed(self):
        optax = pytest.importorskip("optax")
        from jaxfne.optim.agsdr import agsdr_optax_transform

        tx = agsdr_optax_transform(optax.adam(1e-2), mode="supervised")
        spec = jtfne.agsdr(
            parameters={"gAMPA_w": jtfne.matrix_parameter(mask="all", bounds=(0.1, 2.0))},
            inner_optimizer=tx,
            inner_steps=2,
        )
        resolved = _resolve_optimizer_optim_core_guards(spec)
        assert resolved.optimizer == "AGSDR"

    def test_plain_optax_adam_as_inner_optimizer_allowed(self):
        optax = pytest.importorskip("optax")

        spec = jtfne.agsdr(
            parameters={"gAMPA_w": jtfne.matrix_parameter(mask="all", bounds=(0.1, 2.0))},
            inner_optimizer=optax.adam(1e-2),
            inner_steps=2,
        )
        resolved = _resolve_optimizer_optim_core_guards(spec)
        assert resolved.optimizer == "AGSDR"


# ---------------------------------------------------------------------------
# enforce_parameter_bounds() shape preservation & concrete validation
# ---------------------------------------------------------------------------
class TestEnforceParameterBounds:
    def test_1d_proposals_preserve_1d_shape(self):
        proposals = jnp.array([-1.0, 0.5, 3.0], dtype=jnp.float32)
        lows = jnp.array([0.0, 0.0, 0.0], dtype=jnp.float32)
        highs = jnp.array([1.0, 1.0, 2.0], dtype=jnp.float32)

        out = enforce_parameter_bounds(proposals, lows, highs)
        assert out.shape == (3,)
        assert jnp.allclose(out, jnp.array([0.0, 0.5, 2.0]))

        alias_out = apply_parameter_constraints(proposals, lows, highs)
        assert alias_out.shape == (3,)

    def test_2d_proposals_with_1d_bounds_broadcast_rows(self):
        proposals = jnp.array([[-1.0, 0.5], [2.0, -0.5]], dtype=jnp.float32)
        lows = jnp.array([0.0, 0.0], dtype=jnp.float32)
        highs = jnp.array([1.0, 1.0], dtype=jnp.float32)

        out = enforce_parameter_bounds(proposals, lows, highs)
        assert out.shape == (2, 2)
        assert jnp.allclose(out, jnp.array([[0.0, 0.5], [1.0, 0.0]]))

    def test_2d_proposals_with_2d_bounds(self):
        proposals = jnp.array([[-1.0, 5.0], [2.0, -0.5]], dtype=jnp.float32)
        lows = jnp.array([[0.0, 1.0], [0.5, 0.0]], dtype=jnp.float32)
        highs = jnp.array([[1.0, 4.0], [1.5, 2.0]], dtype=jnp.float32)

        out = enforce_parameter_bounds(proposals, lows, highs)
        assert out.shape == (2, 2)
        assert jnp.allclose(out, jnp.array([[0.0, 4.0], [1.5, 0.0]]))

    def test_inverted_concrete_bounds_raise(self):
        proposals = jnp.array([0.5, 0.5], dtype=jnp.float32)
        lows = jnp.array([2.0, 0.0], dtype=jnp.float32)
        highs = jnp.array([1.0, 1.0], dtype=jnp.float32)
        with pytest.raises(ValueError, match="lows <= highs"):
            enforce_parameter_bounds(proposals, lows, highs)

    def test_nan_concrete_bounds_raise(self):
        proposals = jnp.array([0.5, 0.5], dtype=jnp.float32)
        lows = jnp.array([float("nan"), 0.0], dtype=jnp.float32)
        highs = jnp.array([1.0, 1.0], dtype=jnp.float32)
        with pytest.raises(ValueError, match="NaN"):
            enforce_parameter_bounds(proposals, lows, highs)

    def test_jitted_call_works_for_1d_and_2d(self):
        fn = jax.jit(enforce_parameter_bounds)
        lows = jnp.array([0.0, -1.0], dtype=jnp.float32)
        highs = jnp.array([1.0, 1.0], dtype=jnp.float32)

        out_1d = fn(jnp.array([-2.0, 2.0], dtype=jnp.float32), lows, highs)
        assert out_1d.shape == (2,)
        assert jnp.allclose(out_1d, jnp.array([0.0, 1.0]))

        out_2d = fn(jnp.array([[-2.0, 2.0], [0.5, -0.5]], dtype=jnp.float32), lows, highs)
        assert out_2d.shape == (2, 2)
        assert jnp.allclose(out_2d, jnp.array([[0.0, 1.0], [0.5, -0.5]]))


# ---------------------------------------------------------------------------
# propose_blackbox_candidates() finite bounds & exploration guards
# ---------------------------------------------------------------------------
class TestProposeBlackboxCandidatesGuards:
    @pytest.mark.parametrize(
        "bounds",
        [
            (float("nan"), 1.0),
            (0.0, float("nan")),
            (float("-inf"), 1.0),
            (0.0, float("inf")),
        ],
    )
    def test_nonfinite_bounds_raise(self, bounds):
        with pytest.raises(ValueError, match="finite"):
            propose_blackbox_candidates(agsdr(), n_steps=4, seed=0, bounds=bounds)

    @pytest.mark.parametrize(
        "bad_exploration",
        [float("nan"), float("inf"), float("-inf"), -0.1],
    )
    def test_invalid_exploration_raises(self, bad_exploration):
        spec = OptimizerSpec(
            optimizer="AGSDR",
            optimizer_class="blackbox",
            differentiability_status="non_differentiable",
            surrogate_status="not_applicable",
            exploration=bad_exploration,
        )
        with pytest.raises(ValueError, match="exploration"):
            propose_blackbox_candidates(spec, n_steps=4, seed=0, bounds=(0.0, 1.0))

    @pytest.mark.parametrize(
        "bad_alpha",
        [float("nan"), float("inf"), float("-inf"), True, False, np.bool_(True)],
    )
    def test_invalid_alpha_raises(self, bad_alpha):
        spec = OptimizerSpec(
            optimizer="AGSDR",
            optimizer_class="blackbox",
            differentiability_status="non_differentiable",
            surrogate_status="not_applicable",
            alpha=bad_alpha,
        )
        with pytest.raises(ValueError, match="alpha"):
            propose_blackbox_candidates(spec, n_steps=6, seed=0, bounds=(0.0, 1.0))

    @pytest.mark.parametrize(
        "bad_deselect",
        [float("nan"), float("inf"), float("-inf"), True, False, np.bool_(True)],
    )
    @pytest.mark.parametrize("n_steps", [1, 6])
    def test_invalid_deselect_factor_raises(self, bad_deselect, n_steps):
        spec = OptimizerSpec(
            optimizer="AGSDR",
            optimizer_class="blackbox",
            differentiability_status="non_differentiable",
            surrogate_status="not_applicable",
            deselect_factor=bad_deselect,
        )
        with pytest.raises(ValueError, match="deselect_factor"):
            propose_blackbox_candidates(spec, n_steps=n_steps, seed=0, bounds=(0.0, 1.0))

    @pytest.mark.parametrize("factory", [agsdr, random_search, gsdr])
    def test_overflowing_bounds_span_raises(self, factory):
        with pytest.raises(ValueError, match="finite"):
            propose_blackbox_candidates(factory(), n_steps=6, seed=0, bounds=(-1e308, 1e308))

    @pytest.mark.parametrize("factory", [agsdr, random_search, gsdr])
    @pytest.mark.parametrize("n_steps", [1, 6])
    def test_large_same_sign_finite_span_stays_finite(self, factory, n_steps):
        lo, hi = 1e308, 1.5e308
        cands = propose_blackbox_candidates(factory(), n_steps=n_steps, seed=0, bounds=(lo, hi))
        assert len(cands) == n_steps
        assert all(math.isfinite(c) and lo <= c <= hi for c in cands)

    def test_agsdr_large_zero_based_span_no_uniform_overflow(self):
        lo, hi = 0.0, 1e308
        cands = propose_blackbox_candidates(agsdr(), n_steps=8, seed=0, bounds=(lo, hi))
        assert len(cands) == 8
        assert all(math.isfinite(c) and lo <= c <= hi for c in cands)
        # Phase-2 proposals must stay interior instead of collapsing via -inf + inf * rand.
        assert any(lo < c < hi for c in cands[5:])


# ---------------------------------------------------------------------------
# _run_agsdr_optimization_loop() span overflow in working dtype
# ---------------------------------------------------------------------------
class TestAgsdrBoundsSpanOverflow:
    def test_overflowing_span_float32_raises(self):
        orig_x64 = jax.config.read("jax_enable_x64")
        try:
            jax.config.update("jax_enable_x64", False)
            with pytest.raises(ValueError, match="overflow|span|collapse"):
                _run_agsdr_optimization_loop(
                    evaluate_fn=_sphere,
                    parameter_bounds={"x": (-2e38, 2e38)},
                    n_generations=2,
                    n_population=4,
                    exploration=0.0,
                    seed=0,
                )
        finally:
            jax.config.update("jax_enable_x64", orig_x64)

    def test_overflowing_span_float64_raises(self):
        orig_x64 = jax.config.read("jax_enable_x64")
        try:
            jax.config.update("jax_enable_x64", True)
            if not jax.config.read("jax_enable_x64"):
                pytest.skip("Environment does not support JAX x64 mode.")
            with pytest.raises(ValueError, match="overflow|span|collapse"):
                _run_agsdr_optimization_loop(
                    evaluate_fn=_sphere,
                    parameter_bounds={"x": (-1e308, 1e308)},
                    n_generations=2,
                    n_population=4,
                    exploration=0.0,
                    seed=0,
                )
        finally:
            jax.config.update("jax_enable_x64", orig_x64)

    def test_large_same_sign_bounds_float32_center_stays_finite(self):
        orig_x64 = jax.config.read("jax_enable_x64")
        try:
            jax.config.update("jax_enable_x64", False)
            lo, hi = 2e38, 3e38
            result = _run_agsdr_optimization_loop(
                evaluate_fn=lambda c: 0.0,
                parameter_bounds={"x": (lo, hi)},
                n_generations=1,
                n_population=3,
                exploration=0.0,
                seed=0,
            )
            vals = [c["x"] for c in result["all_candidates"]]
            assert all(math.isfinite(v) and lo < v < hi for v in vals)
        finally:
            jax.config.update("jax_enable_x64", orig_x64)

    @pytest.mark.parametrize("exploration", [0.0, 0.18])
    def test_candidates_from_noise_opposite_sign_extremes_avoid_nan(self, exploration):
        orig_x64 = jax.config.read("jax_enable_x64")
        try:
            jax.config.update("jax_enable_x64", False)
            center = jnp.asarray([0.0], dtype=jnp.float32)
            lows = jnp.asarray([-3e38], dtype=jnp.float32)
            highs = jnp.asarray([3e38], dtype=jnp.float32)
            noise = jnp.asarray([[0.0], [1.0], [-1.0], [0.0]], dtype=jnp.float32)

            out = _agsdr_candidates_from_noise(center, lows, highs, exploration, noise)
            assert out.dtype == jnp.float32
            assert bool(jnp.all(jnp.isfinite(out)))
            assert bool(jnp.all((out >= lows) & (out <= highs)))
            assert float(out[3, 0]) == 0.0
            if exploration == 0.0:
                assert bool(jnp.all(out == 0.0))
            else:
                assert float(out[0, 0]) == 0.0
                assert float(out[1, 0]) == pytest.approx(1.08e38, rel=1e-5)
                assert float(out[2, 0]) == pytest.approx(-1.08e38, rel=1e-5)
        finally:
            jax.config.update("jax_enable_x64", orig_x64)
# ---------------------------------------------------------------------------
# n_generations / n_population / generations / population_size validation
# ---------------------------------------------------------------------------
_BAD_POS_INTS = [True, False, np.bool_(True), 1.5, 2.7, float("nan"), float("inf"), 0, -1]


class TestAgsdrCountValidation:
    @pytest.mark.parametrize("bad", _BAD_POS_INTS)
    def test_loop_rejects_bad_n_generations(self, bad):
        with pytest.raises(ValueError, match="n_generations"):
            _run_agsdr_optimization_loop(
                evaluate_fn=_sphere,
                parameter_bounds={"x": (0.0, 1.0)},
                n_generations=bad,
                n_population=2,
            )

    @pytest.mark.parametrize("bad", _BAD_POS_INTS)
    def test_loop_rejects_bad_n_population(self, bad):
        with pytest.raises(ValueError, match="n_population"):
            _run_agsdr_optimization_loop(
                evaluate_fn=_sphere,
                parameter_bounds={"x": (0.0, 1.0)},
                n_generations=2,
                n_population=bad,
            )

    @pytest.mark.parametrize("bad", _BAD_POS_INTS)
    def test_agsdr_factory_rejects_bad_generations(self, bad):
        with pytest.raises(ValueError, match="generations"):
            agsdr(parameters={"x": (0.0, 1.0)}, generations=bad)

    @pytest.mark.parametrize("bad", _BAD_POS_INTS)
    def test_agsdr_factory_rejects_bad_population_size(self, bad):
        with pytest.raises(ValueError, match="population_size"):
            agsdr(parameters={"x": (0.0, 1.0)}, population_size=bad)


# ---------------------------------------------------------------------------
# _resolve_optimizer() metadata preservation & mask stringification
# ---------------------------------------------------------------------------
class _MaskStub:
    def __init__(self, mask, bounds):
        self.mask = mask
        self.bounds = bounds


class TestResolveOptimizerMetadata:
    def test_preserves_inner_fields_and_stringifies_mask(self):
        optax = pytest.importorskip("optax")
        mask_arr = np.array([[True, False], [False, True]])
        spec = jtfne.agsdr(
            parameters={"W": _MaskStub(mask=mask_arr, bounds=(0.1, 2.0))},
            inner_optimizer=optax.adam(1e-2),
            inner_steps=4,
            inner_objective="soft_rate_mse",
        )
        resolved = _resolve_optimizer_optim_core_guards(spec)
        assert resolved.metadata["inner_optimizer"] == "optax_optimizer_object_not_serialized"
        assert resolved.metadata["inner_steps"] == 4
        assert resolved.metadata["inner_objective"] == "soft_rate_mse"
        assert resolved.metadata["parameters"]["W"]["mask"] == str(mask_arr)
        dumped = json.dumps(resolved.to_dict(), allow_nan=False)
        assert isinstance(dumped, str)

    def test_preserves_none_inner_fields_when_unset(self):
        spec = jtfne.agsdr(parameters={"x": (0.1, 2.0)})
        resolved = _resolve_optimizer_optim_core_guards(spec)
        assert resolved.metadata["inner_optimizer"] is None
        assert resolved.metadata["inner_steps"] == 0
        assert resolved.metadata["inner_objective"] is None


# ---------------------------------------------------------------------------
# OptimizerSpec factories copy caller metadata dict
# ---------------------------------------------------------------------------
class TestFactoryMetadataCopy:
    @pytest.mark.parametrize(
        "factory",
        [gsdr, agsdr, random_search, optax_adam, optax_sgd, gsgd],
    )
    def test_caller_metadata_mutation_does_not_leak(self, factory):
        meta = {"note": "initial"}
        spec = factory(metadata=meta)
        meta["note"] = "mutated"
        meta["extra"] = 123
        assert spec.metadata == {"note": "initial"}

    @pytest.mark.parametrize(
        "factory",
        [gsdr, agsdr, random_search, optax_adam, optax_sgd, gsgd],
    )
    def test_empty_caller_metadata_dict_is_copied(self, factory):
        meta: dict = {}
        spec = factory(metadata=meta)
        meta["injected"] = True
        assert spec.metadata == {}


# --- optim_handles_manifests_bounds_guards ---
# Regression guards for jaxfne.optim.handles, manifests, and bounds.
import dataclasses

from jaxfne.optim.bounds import (
    enforce_parameter_bounds as enforce_parameter_bounds_optim_handles_manifests_bounds_guards,
)
from jaxfne.optim.handles import (
    _evaluate_handle_candidate,
    _handle_initial_midpoint,
    _normalize_handle_bounds,
    _rate_targets_groups,
    _tune_handles_soft_rate_optax,
)
from jaxfne.optim.manifests import serialize_optimization_manifest

_BAD_REAL_SCALARS = [
    True,
    False,
    np.bool_(True),
    jnp.bool_(True),
    np.array(True),
    jnp.array(True),
    10**400,
    1 + 2j,
    np.complex64(1 + 2j),
    "12",
    b"12",
    bytearray(b"12"),
    np.str_("12"),
    np.bytes_(b"12"),
    np.object_(object()),
    np.array("12"),
    np.array(b"12"),
    np.array(1.0, dtype=object),
]
_BAD_STRICT_INTS = [
    True,
    False,
    np.bool_(True),
    jnp.bool_(True),
    np.array(True),
    jnp.array(True),
    1.5,
    1.0,
    np.float64(1.0),
    1 + 2j,
    "1",
    b"12",
    bytearray(b"12"),
    np.str_("1"),
    np.bytes_(b"1"),
    np.object_(object()),
    np.array(1, dtype=object),
    np.array([1]),
]


def _izh_model(n: int = 8):
    cfg = (
        jtfne.configuration()
        .network(n=n, cell_types={"E": 1.0})
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann")
        .probe(name="probe", modes=["spikes", "V_m"])
    )
    return jtfne.construct(cfg)


def _izh_sim():
    return jtfne.simulation(duration_ms=40.0, dt_ms=0.5, seed=0)


def _rate_obj_optim_handles_manifests_bounds_guards(n: int = 8, target_hz: float = 10.0):
    return jtfne.rate_targets(
        groups={"all": list(range(n))}, targets_hz={"all": float(target_hz)}
    )


# ---------------------------------------------------------------------------
# handles.py
# ---------------------------------------------------------------------------
class TestHandleBoundsNormalization:
    @pytest.mark.parametrize(
        "bounds",
        [
            "ab",
            b"ab",
            bytearray(b"ab"),
            {0.1, 0.2},
            {0.1: 0.2},
        ],
    )
    def test_rejects_non_sequence_containers(self, bounds):
        with pytest.raises(ValueError, match="cells.izhikevich.a\\[all\\]"):
            _normalize_handle_bounds({"cells.izhikevich.a[all]": bounds})

    @pytest.mark.parametrize("bad", _BAD_REAL_SCALARS)
    def test_rejects_invalid_bound_scalars_linear(self, bad):
        with pytest.raises(ValueError):
            _normalize_handle_bounds({"cells.izhikevich.a[all]": (bad, 2.0)})
        with pytest.raises(ValueError):
            _normalize_handle_bounds({"cells.izhikevich.a[all]": (0.0, bad)})

    @pytest.mark.parametrize("bad", _BAD_REAL_SCALARS)
    def test_rejects_invalid_bound_scalars_log(self, bad):
        with pytest.raises(ValueError):
            _normalize_handle_bounds({"cells.izhikevich.a[all]": (bad, 2.0, "log")})
        with pytest.raises(ValueError):
            _normalize_handle_bounds({"cells.izhikevich.a[all]": (0.5, bad, "log")})

    def test_rejects_reversed_linear_bounds(self):
        with pytest.raises(ValueError, match="lo < hi"):
            _normalize_handle_bounds({"cells.izhikevich.a[all]": (2.0, 1.0)})


class TestHandleMidpointAndEvaluation:
    def test_log_midpoint_avoids_underflow_and_overflow(self):
        assert math.isclose(
            _handle_initial_midpoint((1e-300, 1e-200, "log")),
            1e-250,
            rel_tol=1e-12,
        )
        assert math.isclose(
            _handle_initial_midpoint((1e200, 1e300, "log")),
            1e250,
            rel_tol=1e-12,
        )

    def test_linear_midpoint_avoids_overflow(self):
        mid = _handle_initial_midpoint((1e308, 1.5e308))
        assert math.isfinite(mid)
        assert math.isclose(mid, 1.25e308, rel_tol=1e-12)

        sym = _handle_initial_midpoint((-1e308, 1e308))
        assert math.isfinite(sym)
        assert sym == 0.0

    def test_evaluate_candidate_forces_inf_when_gates_fail(self, monkeypatch):
        model = _izh_model()
        sim = _izh_sim()
        obj = _rate_obj_optim_handles_manifests_bounds_guards()

        def fake_evaluate(self, signals, objective, strict=False):
            return {
                "total_score": 0.123,
                "total_loss": 0.123,
                "all_gates_pass": False,
                "score_status": "finite",
            }

        monkeypatch.setattr(type(model), "evaluate", fake_evaluate)
        score, report, _ = _evaluate_handle_candidate(
            model, {"cells.izhikevich.a[all]": 0.02}, obj, sim, strict=False
        )
        assert score == float("inf")
        assert report["score_status"] == "positive_infinity"
        assert "failed_objective_gates" in report["rejection_reasons"]
        assert "non_finite_loss" not in report["rejection_reasons"]


class TestHandleSoftRateAndDispatchGuards:
    def test_rate_targets_groups_copies_inner_sequences(self):
        raw_indices = [0, 1, 2]

        class _Obj:
            gates = [{"metadata": {"groups": {"g": raw_indices}, "targets_hz": {"g": 5.0}}}]

        groups, targets = _rate_targets_groups(_Obj())
        groups["g"].append(99)
        assert raw_indices == [0, 1, 2]
        assert targets == {"g": 5.0}

    def test_soft_rate_rejects_float32_overflow_and_collapse(self):
        model = _izh_model()
        sim = _izh_sim()
        obj = _rate_obj_optim_handles_manifests_bounds_guards()
        opt = jtfne.optax_adam(learning_rate=0.05, differentiability_status="declared_surrogate")
        with pytest.raises(ValueError, match="float32"):
            jtfne.tune_handles(
                model,
                objectives=obj,
                parameters={"drive.E.rate": (1e40, 2e40)},
                optimizer=opt,
                simulation=sim,
                steps=1,
                seed=0,
                surrogate="soft_rate",
            )
        with pytest.raises(ValueError, match="float32"):
            jtfne.tune_handles(
                model,
                objectives=obj,
                parameters={"drive.E.rate": (100.0, 100.000001)},
                optimizer=opt,
                simulation=sim,
                steps=1,
                seed=0,
                surrogate="soft_rate",
            )

    def test_soft_rate_nonfinite_best_keeps_input_model(self, monkeypatch):
        import jaxfne.optim.core as core_mod

        model = _izh_model()
        sim = _izh_sim()
        obj = _rate_obj_optim_handles_manifests_bounds_guards()
        spec = jtfne.optax_adam(learning_rate=0.05, differentiability_status="declared_surrogate")

        def fake_loop(**kwargs):
            return [99.0], float("inf"), [], 1

        monkeypatch.setattr(core_mod, "_run_optax_clipped_loop", fake_loop)
        result = _tune_handles_soft_rate_optax(
            model=model,
            simulation=sim,
            objective=obj,
            spec=spec,
            bounds={"drive.E.rate": (1.0, 10.0)},
            n_steps=1,
            seed=0,
            base_report={"same_model_unchanged": True},
        )
        assert result.model is model
        assert result.best_parameters == {}
        assert result.best_score == float("inf")
        assert result.summary["same_model_unchanged"] is True
        assert result.summary["acceptance_decision"] == "REVISE"

    def test_tune_handles_blackbox_all_rejected_keeps_model_unchanged(self, monkeypatch):
        import jaxfne.optim.handles as handles_mod

        model = _izh_model()
        sim = _izh_sim()
        obj = _rate_obj_optim_handles_manifests_bounds_guards()

        def fake_agsdr(**kwargs):
            return {
                "best_parameters": {},
                "best_score": float("inf"),
                "generation_records": [],
                "all_scores": [float("inf")],
                "all_candidates": [],
            }

        monkeypatch.setattr(handles_mod, "_run_agsdr_optimization_loop", fake_agsdr)
        result = jtfne.tune_handles(
            model,
            objectives=obj,
            parameters={"cells.izhikevich.a[all]": (0.01, 0.05)},
            optimizer=jtfne.agsdr(),
            simulation=sim,
            generations=1,
            population_size=1,
            seed=0,
        )
        assert result.model is model
        assert result.summary["same_model_unchanged"] is True
        assert result.summary["acceptance_decision"] == "REVISE"

    def test_tune_handles_refuses_both_objective_and_objectives(self):
        model = _izh_model()
        obj = _rate_obj_optim_handles_manifests_bounds_guards()
        with pytest.raises(ValueError, match="not both"):
            jtfne.tune_handles(
                model,
                objective=obj,
                objectives=obj,
                parameters={"cells.izhikevich.a[all]": (0.01, 0.05)},
                simulation=_izh_sim(),
            )

    def test_tune_handles_uses_falsy_simulation_without_replacing(self):
        class _FalsySim:
            def __bool__(self):
                return False

            duration_ms = 10.0
            dt_ms = 0.5
            seed = 0

            @property
            def resolved_runtime(self):
                raise RuntimeError("falsy simulation was actually used")

        model = _izh_model()
        with pytest.raises(RuntimeError, match="falsy simulation was actually used"):
            jtfne.tune_handles(
                model,
                objectives=_rate_obj_optim_handles_manifests_bounds_guards(),
                parameters={"cells.izhikevich.a[all]": (0.01, 0.05)},
                simulation=_FalsySim(),
            )

    @pytest.mark.parametrize("bad", _BAD_STRICT_INTS + [-1])
    def test_tune_handles_rejects_invalid_steps(self, bad):
        model = _izh_model()
        with pytest.raises(ValueError, match="steps"):
            jtfne.tune_handles(
                model,
                objectives=_rate_obj_optim_handles_manifests_bounds_guards(),
                parameters={"drive.E.rate": (1.0, 10.0)},
                optimizer=jtfne.optax_adam(
                    learning_rate=0.05, differentiability_status="declared_surrogate"
                ),
                simulation=_izh_sim(),
                steps=bad,
                surrogate="soft_rate",
            )

    @pytest.mark.parametrize("bad", _BAD_STRICT_INTS + [0, -1])
    def test_tune_handles_rejects_invalid_generations_and_population_size(self, bad):
        model = _izh_model()
        with pytest.raises(ValueError, match="generations"):
            jtfne.tune_handles(
                model,
                objectives=_rate_obj_optim_handles_manifests_bounds_guards(),
                parameters={"cells.izhikevich.a[all]": (0.01, 0.05)},
                simulation=_izh_sim(),
                generations=bad,
            )
        with pytest.raises(ValueError, match="population_size"):
            jtfne.tune_handles(
                model,
                objectives=_rate_obj_optim_handles_manifests_bounds_guards(),
                parameters={"cells.izhikevich.a[all]": (0.01, 0.05)},
                simulation=_izh_sim(),
                population_size=bad,
            )

    @pytest.mark.parametrize("bad", _BAD_STRICT_INTS)
    def test_tune_handles_rejects_invalid_seed(self, bad):
        model = _izh_model()
        with pytest.raises(ValueError, match="seed"):
            jtfne.tune_handles(
                model,
                objectives=_rate_obj_optim_handles_manifests_bounds_guards(),
                parameters={"cells.izhikevich.a[all]": (0.01, 0.05)},
                simulation=_izh_sim(),
                seed=bad,
            )

    def test_tune_handles_refuses_implicit_surrogate_fallback_for_source_scale(self):
        model = _izh_model()
        sim = _izh_sim()
        obj = _rate_obj_optim_handles_manifests_bounds_guards()
        path = "cells.izhikevich.source_scale[all]"
        with pytest.raises(ValueError, match=r"cells\.izhikevich\.source_scale\[all\].*soft_rate"):
            jtfne.tune_handles(
                model,
                objectives=obj,
                parameters={path: (0.5, 2.0)},
                optimizer=jtfne.optax_adam(
                    learning_rate=0.05, differentiability_status="declared_surrogate"
                ),
                simulation=sim,
                steps=1,
                seed=0,
            )


# ---------------------------------------------------------------------------
# manifests.py
# ---------------------------------------------------------------------------
class TestSerializeOptimizationManifestGuards:
    def test_preserves_bool_and_handles_huge_int_and_arrays(self):
        nested_list = [1, True, np.int64(2), jnp.asarray(0.5)]
        hyperparams = {
            "flag": True,
            "np_flag": np.bool_(False),
            "huge": 10**400,
            "arr": jnp.asarray([1.0, 2.0]),
            "np_arr": np.array([3, 4]),
            "np_scalar": np.float32(1.25),
            "nested": nested_list,
            "fn": lambda x: x,
        }
        manifest = serialize_optimization_manifest(None, hyperparams)
        hp = manifest["hyperparams"]
        assert hp["flag"] is True
        assert hp["np_flag"] is False
        assert hp["huge"] == 10**400
        assert hp["arr"] == [1.0, 2.0]
        assert hp["np_arr"] == [3, 4]
        assert hp["np_scalar"] == pytest.approx(1.25)
        assert hp["nested"][1] is True
        assert "fn" not in hp
        # Mutating original container must not affect manifest
        nested_list.append(999)
        assert len(hp["nested"]) == 4
        json.dumps(manifest, allow_nan=False)

    def test_supports_slots_dataclass_and_json_safe_nonfinite_and_complex(self):
        @dataclasses.dataclass(slots=True)
        class _SlottedState:
            step: int
            flag: bool
            arr: np.ndarray
            scalar: np.float32
            inf_val: float
            nan_val: float
            z: complex
            raw_bytes: bytes

        state = _SlottedState(
            step=4,
            flag=True,
            arr=np.array([1.0, float("inf")]),
            scalar=np.float32(2.5),
            inf_val=float("inf"),
            nan_val=float("nan"),
            z=1 + 2j,
            raw_bytes=b"12",
        )
        manifest = serialize_optimization_manifest(
            state,
            {"inf_hp": float("inf"), "nan_hp": float("nan"), "z_hp": 1 + 2j},
        )
        st = manifest["state"]
        assert st["step"] == 4
        assert st["flag"] is True
        assert st["arr"] == [1.0, None]
        assert st["scalar"] == pytest.approx(2.5)
        assert st["inf_val"] is None
        assert st["nan_val"] is None
        assert st["z"] == "(1+2j)"
        assert st["raw_bytes"] == "b'12'"
        assert manifest["hyperparams"]["inf_hp"] is None
        assert manifest["hyperparams"]["nan_hp"] is None
        assert manifest["hyperparams"]["z_hp"] == "(1+2j)"
        json.dumps(manifest, allow_nan=False)

    def test_colliding_keys_raise_at_top_level_and_inside_object_array(self):
        with pytest.raises(ValueError, match="colliding dict key"):
            serialize_optimization_manifest(None, {1: "a", "1": "b"})

        class _BadState:
            def __init__(self):
                self.__dict__.update({1: "a", "1": "b"})

        with pytest.raises(ValueError, match="colliding dict key"):
            serialize_optimization_manifest(_BadState(), {})

        obj_arr = np.array([{1: "a", "1": "b"}], dtype=object)
        with pytest.raises(ValueError, match="colliding dict key"):
            serialize_optimization_manifest(None, {"arr": obj_arr})

    def test_jax_inf_array_serializes_to_none_list(self):
        manifest = serialize_optimization_manifest(None, {"arr": jnp.array([float("inf")])})
        assert manifest["hyperparams"]["arr"] == [None]
        json.dumps(manifest, allow_nan=False)

    def test_callable_filtered_before_top_level_key_collision_check(self):
        manifest = serialize_optimization_manifest(None, {1: lambda x: x, "1": "ok"})
        assert manifest["hyperparams"] == {"1": "ok"}


# ---------------------------------------------------------------------------
# bounds.py
# ---------------------------------------------------------------------------
class TestEnforceParameterBoundsHardening:
    @pytest.mark.parametrize("bad", _BAD_REAL_SCALARS + [[1.0, True], [1.0, 1 + 2j]])
    def test_rejects_non_real_bounds_and_proposals(self, bad):
        proposals = jnp.array([0.5, 0.5], dtype=jnp.float32)
        with pytest.raises(ValueError):
            enforce_parameter_bounds_optim_handles_manifests_bounds_guards(proposals, bad, [2.0, 2.0])
        with pytest.raises(ValueError):
            enforce_parameter_bounds_optim_handles_manifests_bounds_guards(proposals, [0.0, 0.0], bad)
        with pytest.raises(ValueError):
            enforce_parameter_bounds_optim_handles_manifests_bounds_guards(bad, [0.0, 0.0], [2.0, 2.0])

    def test_rejects_float32_overflow_bounds_post_cast(self):
        proposals = jnp.array([0.0, 1.0], dtype=jnp.float32)
        with pytest.raises(ValueError, match="overflow"):
            enforce_parameter_bounds_optim_handles_manifests_bounds_guards(proposals, [1e40, 0.0], [2e40, 1.0])
        with pytest.raises(ValueError, match="overflow"):
            enforce_parameter_bounds_optim_handles_manifests_bounds_guards(proposals, [0.0, -2e40], [1.0, -1e40])

    def test_rejects_2d_bounds_promoting_1d_proposals(self):
        proposals = jnp.array([0.5, 0.5], dtype=jnp.float32)
        lows = jnp.array([[0.0, 0.0]], dtype=jnp.float32)
        highs = jnp.array([[1.0, 1.0]], dtype=jnp.float32)
        with pytest.raises(ValueError, match="1-D"):
            enforce_parameter_bounds_optim_handles_manifests_bounds_guards(proposals, lows, highs)


# --- ci_fisher_guards ---
# Regression guards for cluster/profile CI, Hessian conditioning, and Fisher design.
from jaxfne.analysis.cluster_profile_ci import (
    _interpolate_crossings,
    cluster_bootstrap_ci,
    hessian_conditioning,
    profile_likelihood_ci,
)
from jaxfne.analysis.fisher_design import fisher_report, whitened_jacobian


# --- H3: _interpolate_crossings non-finite and degenerate-threshold guards ---
def test_interpolate_crossings_rejects_nan_profile_loss():
    grid = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    loss = np.array([np.nan, 0.5, 0.0, 0.5, 5.0])
    with pytest.raises(ValueError, match="finite"):
        _interpolate_crossings(grid, loss, threshold=2.0, theta_hat=0.0)


def test_interpolate_crossings_rejects_pos_inf_left_crossing():
    grid = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    loss = np.array([np.inf, 0.5, 0.0, 0.5, 5.0])
    with pytest.raises(ValueError, match="finite"):
        _interpolate_crossings(grid, loss, threshold=2.0, theta_hat=0.0)


def test_interpolate_crossings_rejects_pos_inf_right_crossing():
    grid = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    loss = np.array([5.0, 0.5, 0.0, 0.5, np.inf])
    with pytest.raises(ValueError, match="finite"):
        _interpolate_crossings(grid, loss, threshold=2.0, theta_hat=0.0)


def test_interpolate_crossings_rejects_neg_inf_profile_loss():
    grid = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    loss = np.array([5.0, -np.inf, 0.0, 0.5, 5.0])
    with pytest.raises(ValueError, match="finite"):
        _interpolate_crossings(grid, loss, threshold=2.0, theta_hat=0.0)


def test_interpolate_crossings_rejects_theta_hat_above_threshold():
    grid = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    loss = np.array([10.0, 5.0, 3.0, 5.0, 10.0])
    with pytest.raises(ValueError, match="threshold"):
        _interpolate_crossings(grid, loss, threshold=2.0, theta_hat=0.0)


def test_interpolate_crossings_positive_control_linear_exact():
    grid = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    loss = np.array([4.0, 1.0, 0.0, 1.0, 4.0])
    lo, hi, b_lo, b_hi = _interpolate_crossings(grid, loss, threshold=2.0, theta_hat=0.0)
    assert b_lo is True and b_hi is True
    assert lo == pytest.approx(-1.0 - 1.0 / 3.0)
    assert hi == pytest.approx(1.0 + 1.0 / 3.0)
    assert lo < 0.0 < hi


# --- M14: hessian_conditioning default dtype eps & profile_likelihood_ci outward sweep ---
def test_hessian_conditioning_float32_default_rank_tol_and_explicit_override():
    assert not jax.config.read("jax_enable_x64")
    # Diagonal entries 1.0 and 1e-7 (above 1e-10, below float32 default 2 * eps ~ 2.38e-7)
    def loss_f32(th):
        return 0.5 * (th[0] ** 2 + jnp.float32(1e-7) * th[1] ** 2)

    theta = np.zeros(2, dtype=np.float32)
    rep_default = hessian_conditioning(loss_f32, theta)
    want_tol = 2 * float(np.finfo(np.float32).eps)
    assert rep_default.rank_tol == pytest.approx(want_tol, rel=1e-6)
    assert rep_default.effective_rank == 1
    assert rep_default.is_positive_definite is False

    # Explicit rank_tol overrides default
    rep_explicit = hessian_conditioning(loss_f32, theta, rank_tol=1e-10)
    assert rep_explicit.rank_tol == pytest.approx(1e-10)
    assert rep_explicit.effective_rank == 2
    assert rep_explicit.is_positive_definite is True


def test_profile_likelihood_ci_sweeps_outward_from_theta_hat(monkeypatch):
    import jaxfne.analysis.cluster_profile_ci as mod

    seen_vals: list[float] = []
    seen_inits: list[float] = []
    orig_minimize = mod.minimize

    def spy_minimize(fun, x0, args=(), **kwargs):
        seen_vals.append(float(args[0]))
        seen_inits.append(float(np.asarray(x0)[0]))
        return orig_minimize(fun, x0, args=args, **kwargs)

    monkeypatch.setattr(mod, "minimize", spy_minimize)

    with jax.enable_x64():
        theta_hat = np.array([0.0, 2.0])

        def coupled_loss(th):
            return 0.5 * th[0] ** 2 + 0.5 * (th[1] - (2.0 + th[0])) ** 2

        grid = np.array([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0])
        prof = profile_likelihood_ci(coupled_loss, theta_hat, 0, grid, optimize_nuisance=True)

    assert prof.bounded_low and prof.bounded_high
    # Right branch visited ascending from theta_hat (0 -> 1 -> 2 -> 3),
    # left branch visited descending from theta_hat (-1 -> -2 -> -3)
    assert seen_vals == [0.0, 1.0, 2.0, 3.0, -1.0, -2.0, -3.0]
    # Both branches must start from th_hat[nuisance_idx] == 2.0
    assert seen_inits[0] == pytest.approx(2.0)
    assert seen_inits[4] == pytest.approx(2.0)


def test_profile_likelihood_ci_nonconverged_step_resets_and_fails_closed(monkeypatch):
    import jaxfne.analysis.cluster_profile_ci as mod

    seen_inits: list[float] = []
    seen_vals: list[float] = []
    orig_minimize = mod.minimize

    def spy_minimize(fun, x0, args=(), **kwargs):
        val = float(args[0])
        seen_vals.append(val)
        seen_inits.append(float(np.asarray(x0)[0]))
        res = orig_minimize(fun, x0, args=args, **kwargs)
        if val == 1.0:
            # Simulate a failed optimization returning a wildly shifted x
            res.success = False
            res.x = np.array([999.0])
            res.fun = 0.25
        return res

    monkeypatch.setattr(mod, "minimize", spy_minimize)

    with jax.enable_x64():
        theta_hat = np.array([0.0, 2.0])

        def loss(th):
            return 0.5 * th[0] ** 2 + 0.5 * (th[1] - (2.0 + 0.5 * th[0])) ** 2

        grid = np.array([-2.0, 0.0, 1.0, 2.0])
        with pytest.raises(ValueError, match="finite"):
            profile_likelihood_ci(loss, theta_hat, 0, grid, optimize_nuisance=True)

    # After failure at val == 1.0, next point (val == 2.0) must reset to th_hat[nuisance_idx] == 2.0
    idx_after = seen_vals.index(2.0)
    assert seen_inits[idx_after] == pytest.approx(2.0)


def test_profile_likelihood_ci_nonfinite_loss_fails_closed():
    with jax.enable_x64():
        theta_hat = np.array([1.0, 0.0])

        def log_loss(th):
            return 0.5 * (th[0] - 1.0) ** 2 + 0.5 * th[1] ** 2 + jnp.where(th[0] <= 0.0, jnp.inf, 0.0)

        grid = np.array([-1.0, 0.0, 1.0, 2.0, 4.0])
        with pytest.raises(ValueError, match="finite"):
            profile_likelihood_ci(log_loss, theta_hat, 0, grid, optimize_nuisance=True)


# --- M15: cluster_bootstrap_ci non-finite replicates and se_iid == 0 ---
def test_cluster_bootstrap_ci_rejects_nonfinite_cluster_replicate():
    data = np.arange(12, dtype=float)
    calls = 0

    def bad_fit(x):
        nonlocal calls
        calls += 1
        if calls == 4:
            return float("nan")
        return float(np.mean(x))

    with pytest.raises(ValueError, match="non-finite"):
        cluster_bootstrap_ci(bad_fit, data, block_size=3, n_boot=10, seed=0, compare_iid=False)


def test_cluster_bootstrap_ci_rejects_nonfinite_iid_replicate():
    data = np.arange(12, dtype=float)
    calls = 0

    def bad_fit(x):
        nonlocal calls
        calls += 1
        # Full data (1) + cluster boot (10) succeed; i.i.d. boot fails on call 13
        if calls == 13:
            return float("inf")
        return float(np.mean(x))

    with pytest.raises(ValueError, match="non-finite"):
        cluster_bootstrap_ci(bad_fit, data, block_size=3, n_boot=10, seed=0, compare_iid=True)


def test_cluster_bootstrap_ci_zero_se_iid_returns_none_vif():
    data = np.full(20, 3.0)
    rep = cluster_bootstrap_ci(
        lambda x: float(np.mean(x)),
        data,
        block_size=5,
        n_boot=20,
        seed=0,
        compare_iid=True,
    )
    assert rep.se_iid == 0.0
    assert rep.se_cluster == 0.0
    assert rep.variance_inflation_factor is None


# --- M16: fisher_design complex observable, mixed dtype eps, whitening overflow ---
def test_fisher_design_rejects_complex_observable():
    def obs_complex(th):
        return jnp.array([th[0] + 1j * th[1], th[0] - 1j * th[1]])

    with pytest.raises(ValueError, match="real"):
        whitened_jacobian(obs_complex, np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="real"):
        fisher_report([obs_complex], np.array([1.0, 2.0]))


def test_fisher_report_mixed_dtypes_uses_coarsest_eps():
    with jax.enable_x64():
        x32 = jnp.linspace(0.5, 2.0, 5, dtype=jnp.float32)
        A32 = jnp.stack([x32, x32 * jnp.float32(1.0 + 4e-7)], axis=1)

        def obs_f32(th):
            return A32 @ th.astype(jnp.float32)

        def obs_f64(th):
            return jnp.array([th[0] + th[1]], dtype=jnp.float64) * 1e-12

        rep = fisher_report([obs_f32, obs_f64], np.zeros(2, dtype=np.float64))
        want_tol = max(rep.jacobian.shape) * float(np.finfo(np.float32).eps) * rep.singular_values[0]
        assert rep.rank_tol == pytest.approx(want_tol, rel=1e-6)
        assert rep.rank == 1


def test_fisher_design_rejects_whitening_overflow():
    def obs_huge(th):
        return jnp.array([1e200 * th[0], 1e200 * th[1]])

    with jax.enable_x64():
        with pytest.raises(ValueError, match="finite"):
            whitened_jacobian(obs_huge, np.array([1.0, 1.0]), noise_sigma=1e-200)
        with pytest.raises(ValueError, match="finite"):
            fisher_report([obs_huge], np.array([1.0, 1.0]), noise_sigma=1e-200)
