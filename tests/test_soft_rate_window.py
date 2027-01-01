"""The gradient routes honour the window and the weights that ``rate_targets`` declares.

``Objective`` evaluation always read ``burn_in_ms``, ``window_end_ms`` and ``weights``; the three soft-rate
gradient routes read only the groups and targets, so a declared burn-in changed the score and not the loss
that the optimizer followed.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne._model_evaluate import _evaluate_soft_rate_targets

pytest.importorskip("optax")

N = 12
DT = 0.5


def _trace(crossings, n_steps=200):
    """One neuron at rest that crosses threshold upward once at each step in ``crossings``."""
    v = np.full((n_steps, 1), -80.0)
    for k in crossings:
        v[k : k + 2, 0] = 30.0
    return jnp.asarray(v)


def _loss(v, target=10.0, **kw):
    return float(_evaluate_soft_rate_targets(v, {"a": [0]}, {"a": target}, duration_ms=100.0, dt_ms=DT, **kw))


def _rate(v, **kw):
    """Soft rate in Hz read back from the loss at a target above any rate used here."""
    target = 1000.0
    return target * (1.0 - _loss(v, target, **kw) ** 0.5)


def test_window_counts_only_its_own_crossings_over_its_own_duration():
    v = _trace([10, 100, 150])
    assert _rate(v) == pytest.approx(30.0, abs=0.1)
    assert _rate(v, burn_in_ms=25.0) == pytest.approx(2 / 0.075, abs=0.1)
    assert _rate(v, burn_in_ms=25.0, window_end_ms=60.0) == pytest.approx(1 / 0.035, abs=0.1)
    # A crossing into the first step of the window belongs to the window, as in the spike count.
    assert _rate(v, burn_in_ms=50.0) == pytest.approx(2 / 0.05, abs=0.1)
    assert _rate(v, burn_in_ms=50.5) == pytest.approx(1 / 0.0495, abs=0.1)


def test_full_window_and_unit_weights_leave_the_loss_bitwise_unchanged():
    v = _trace([10, 100, 150])
    assert _loss(v) == _loss(v, burn_in_ms=0.0, window_end_ms=None, weights={"a": 1.0})


def test_weights_scale_each_group():
    v = jnp.concatenate([_trace([10, 100]), _trace([])], axis=1)
    groups, targets = {"a": [0], "b": [1]}, {"a": 5.0, "b": 10.0}

    def loss(**kw):
        return float(_evaluate_soft_rate_targets(v, groups, targets, duration_ms=100.0, dt_ms=DT, **kw))

    a, b = loss(weights={"a": 1.0, "b": 0.0}), loss(weights={"a": 0.0, "b": 1.0})
    assert a > 1.0 and b == pytest.approx(1.0, abs=1e-3)
    assert loss(weights={"a": 2.0, "b": 3.0}) == pytest.approx(2 * a + 3 * b, rel=1e-6)


def test_empty_window_is_refused():
    with pytest.raises(ValueError, match="empty rate window"):
        _loss(_trace([10]), burn_in_ms=100.0)


def test_clipped_loop_eager_fallback_propagates_empty_rate_window():
    import optax

    from jaxfne.optim.core import _run_optax_clipped_loop

    v = _trace([10])

    def _loss(th):
        if isinstance(th, jax.core.Tracer):
            raise jax.errors.ConcretizationTypeError(th)
        return _evaluate_soft_rate_targets(
            v, {"a": [0]}, {"a": 10.0}, duration_ms=100.0, dt_ms=DT, burn_in_ms=100.0
        )

    with pytest.raises(ValueError, match="empty rate window"):
        _run_optax_clipped_loop(
            loss_fn=_loss,
            init_theta=jnp.asarray(0.5, dtype=jnp.float32),
            lo=0.0,
            hi=1.0,
            tx=optax.sgd(0.1),
            n_steps=2,
            scalar=True,
        )


def test_gradient_ignores_samples_outside_the_window():
    v = _trace([10, 100]) + 0.0
    g = jax.grad(lambda x: _evaluate_soft_rate_targets(
        x, {"a": [0]}, {"a": 50.0}, duration_ms=100.0, dt_ms=DT, burn_in_ms=25.0, window_end_ms=75.0))(v - 0.5 * (v - -45.0))
    g = np.asarray(g)[:, 0]
    assert np.any(g[49:150] != 0.0), "the test needs a gradient inside the window"
    assert not np.any(g[:49]) and not np.any(g[150:])


def _model():
    return jtfne.construct(
        jtfne.configuration()
        .network(n=N, cell_types={"E": 1.0})
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann")
        .probe(name="probe", modes=["spikes", "V_m"])
    )


def _objective(**kw):
    return jtfne.rate_targets(groups={"all": list(range(N))}, targets_hz={"all": 15.0}, **kw)


def _adam():
    return jtfne.optax_adam(learning_rate=0.05, differentiability_status="declared_surrogate")


@pytest.mark.parametrize("parameter,bounds", [
    ("drive_gain", (0.5, 2.0)),
    ("cells.izhikevich.a[all]", (0.005, 0.08)),
])
def test_gradient_routes_follow_the_declared_window_and_weights(parameter, bounds):
    sim = jtfne.simulation(duration_ms=100.0, dt_ms=DT, seed=0)

    def score(**kw):
        if parameter == "drive_gain":
            got = _model().tune(objectives=_objective(**kw), optimizer=_adam(), parameter=parameter, bounds=bounds,
                                steps=1, simulation=sim)
        else:
            got = jtfne.tune_handles(_model(), objectives=_objective(**kw), optimizer=_adam(), simulation=sim,
                                     parameters={parameter: bounds}, steps=1, seed=0, surrogate="soft_rate")
        assert got.best_parameters
        return got.best_score

    base = score()
    assert np.isfinite(base) and base > 0
    assert score(burn_in_ms=50.0) != pytest.approx(base, rel=1e-3), "burn_in_ms was ignored"
    assert score(window_end_ms=50.0) != pytest.approx(base, rel=1e-3), "window_end_ms was ignored"
    assert score(weights={"all": 3.0}) == pytest.approx(3 * base, rel=1e-4), "weights were ignored"
    with pytest.raises(ValueError, match="empty rate window"):
        score(burn_in_ms=100.0)


def test_matrix_inner_loop_passes_the_window_and_simulates_past_the_burn_in(monkeypatch):
    """The inner loop simulates 50 ms; with a burn-in it needs 50 ms after it."""
    import optax

    import jaxfne.core as core

    seen = []
    real = core._evaluate_soft_rate_targets

    def spy(**kw):
        seen.append(kw)
        return real(**kw)

    monkeypatch.setattr(core, "_evaluate_soft_rate_targets", spy)

    def run(duration_ms, **kw):
        seen.clear()
        result = _model().tune(
            objectives=_objective(**kw),
            optimizer=jtfne.agsdr(
                parameters={"w": jtfne.matrix_parameter(mask="all", bounds=(0.3, 3.0))}, generations=1,
                population_size=1, inner_optimizer=optax.adam(1e-2), inner_steps=1, seed=0),
            simulation=jtfne.simulation(duration_ms=duration_ms, dt_ms=DT, seed=0))
        assert result.summary["fallback_counts"]["inner_loop_step_failed"] == 0
        assert seen, "the inner loss never ran"
        return seen[0]

    got = run(200.0, burn_in_ms=60.0, weights={"all": 2.0})
    assert got["duration_ms"] == 110.0 and got["V_m"].shape[0] == 220
    assert got["burn_in_ms"] == 60.0 and got["window_end_ms"] is None and got["weights"] == {"all": 2.0}
    assert run(80.0, burn_in_ms=60.0)["duration_ms"] == 80.0
    assert run(200.0)["duration_ms"] == 50.0, "without a burn-in the inner loop is unchanged"


def test_matrix_inner_loop_propagates_empty_rate_window():
    import optax

    with pytest.raises(ValueError, match="empty rate window"):
        _model().tune(
            objectives=_objective(burn_in_ms=100.0),
            optimizer=jtfne.agsdr(
                parameters={"w": jtfne.matrix_parameter(mask="all", bounds=(0.3, 3.0))},
                generations=1,
                population_size=1,
                inner_optimizer=optax.adam(1e-2),
                inner_steps=1,
                seed=0,
            ),
            simulation=jtfne.simulation(duration_ms=100.0, dt_ms=DT, seed=0),
        )
