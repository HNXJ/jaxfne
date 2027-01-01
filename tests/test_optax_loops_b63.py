"""Regression tests for optax_loops.py numerical and fallback-accounting fixes."""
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
from jaxfne.optim import optax_loops
from jaxfne.optim.core import _run_optax_clipped_loop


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
