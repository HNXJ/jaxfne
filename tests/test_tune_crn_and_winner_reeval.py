"""Tests for opt-in CRN candidate comparisons and independent winner reevaluation in Model.tune()."""
from __future__ import annotations

import math

import pytest

import jaxfne as jtfne
from jaxfne._model import Model
from jaxfne.optim.core import _candidate_sim_seed


def _model():
    cfg = (
        jtfne.configuration()
        .network(n=20, cell_types={"E": 0.8, "PV": 0.2})
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann")
        .probe(name="probe", modes=["spikes", "V_m"])
    )
    return jtfne.construct(cfg)


def _sim():
    return jtfne.simulation(duration_ms=40.0, dt_ms=0.2, seed=0)


def _obj():
    return jtfne.rate_targets(groups={"all": list(range(20))}, targets_hz={"all": 15.0})


def test_scalar_crn_shares_seed_within_scan_and_reevaluates_disjointly():
    model = _model()
    recorded: list[int] = []
    orig = Model.simulate

    def wrap(self, simulation, *args, **kwargs):
        recorded.append(int(simulation.seed))
        return orig(self, simulation, *args, **kwargs)

    Model.simulate = wrap
    try:
        res = model.tune(
            objectives=_obj(),
            optimizer=jtfne.agsdr(),
            simulation=_sim(),
            parameter="drive_gain",
            bounds=(0.5, 1.5),
            steps=4,
            seed=7,
            common_random_numbers=True,
            reevaluate_winner=True,
            reevaluate_seeds=3,
        )
    finally:
        Model.simulate = orig

    assert len(recorded) == 7  # 4 candidates + 3 independent reevals
    shared_seed = _candidate_sim_seed(7, 0, 0)
    assert recorded[:4] == [shared_seed] * 4
    reeval_seeds = recorded[4:]
    assert len(set(reeval_seeds)) == 3
    assert shared_seed not in reeval_seeds
    assert res.summary["common_random_numbers"] is True
    assert res.summary["reevaluation_seeds_disjoint"] is True
    assert res.summary["reevaluation_sim_count"] == 3
    assert len(res.summary["reevaluated_scores"]) == 3
    assert math.isfinite(res.summary["reevaluated_best_score"])
    assert math.isclose(
        res.summary["selection_optimism_gap"],
        res.summary["reevaluated_best_score"] - res.best_score,
        rel_tol=1e-9,
        abs_tol=1e-9,
    )


def test_multiparam_crn_shares_seed_per_generation_and_varies_across_generations():
    model = _model()
    recorded: list[int] = []
    orig = jtfne.Simulation.with_seed

    def wrap(self, seed_value, *args, **kwargs):
        recorded.append(int(seed_value))
        return orig(self, seed_value, *args, **kwargs)

    jtfne.Simulation.with_seed = wrap
    try:
        res = model.tune(
            objectives=_obj(),
            optimizer=jtfne.agsdr(),
            simulation=_sim(),
            parameters={"drive_gain": (0.5, 1.5), "source_scale": (0.5, 2.0)},
            generations=2,
            population_size=3,
            seed=11,
            common_random_numbers=True,
            reevaluate_winner=True,
            reevaluate_seeds=2,
        )
    finally:
        jtfne.Simulation.with_seed = orig

    assert len(recorded) == 8  # 2*3 candidates + 2 reevals
    s_g0 = _candidate_sim_seed(11, 0, 0)
    s_g1 = _candidate_sim_seed(11, 1, 0)
    assert recorded[:3] == [s_g0] * 3
    assert recorded[3:6] == [s_g1] * 3
    assert s_g0 != s_g1
    assert s_g0 not in recorded[6:] and s_g1 not in recorded[6:]
    assert res.summary["reevaluation_sim_count"] == 2
    assert res.summary["reevaluation_seeds_disjoint"] is True
    assert math.isfinite(res.summary["reevaluated_best_score"])


def test_default_tune_omits_opt_in_crn_keys():
    model = _model()
    res = model.tune(
        objectives=_obj(),
        optimizer=jtfne.agsdr(),
        simulation=_sim(),
        parameter="drive_gain",
        bounds=(0.5, 1.5),
        steps=2,
        seed=3,
    )
    assert "common_random_numbers" not in res.summary
    assert "reevaluation_seeds_disjoint" not in res.summary


try:
    import optax
except ImportError:  # optax is only the `opt` extra
    optax = None

_needs_optax = pytest.mark.skipif(optax is None, reason="path needs optax")
_OPTAX_PATHS = {"source_scale", "soft_rate", "handle", "matrix_inner_gradient"}


def _path_params(names):
    return [pytest.param(n, marks=[_needs_optax] if n in _OPTAX_PATHS else []) for n in sorted(names)]


def _adam(**kwargs):
    kwargs.setdefault("differentiability_status", "declared_surrogate")
    return jtfne.optax_adam(learning_rate=0.05, **kwargs)


def _linear_loss():
    return jtfne.objective().loss("hit_target", metric="source_proxy_abs_mean", target=1.0)


# One case per tune() path that does not use the seed options. The last item is the
# tuning_status the default call reports, which pins the case to its path.
_IGNORING_PATHS = {
    "blocked": (
        lambda: dict(objectives=_obj(), optimizer=_adam(differentiability_status="unknown"), steps=2),
        "blocked_non_differentiable_path",
    ),
    "source_scale": (
        lambda: dict(objectives=_linear_loss(), optimizer=_adam(), steps=2),
        "differentiable",
    ),
    "soft_rate": (
        lambda: dict(objectives=_obj(), optimizer=_adam(), parameter="drive_gain", steps=2),
        "differentiable_scalar_soft_rate_loop_v0.1",
    ),
    "handle": (
        lambda: dict(objectives=_obj(), optimizer=_adam(), steps=2,
                     parameter="cells.izhikevich.a[all]", bounds=(0.005, 0.08)),
        None,
    ),
    "guarded_stub": (
        lambda: dict(objectives=_linear_loss(), optimizer=_adam(), parameter="drive_gain", steps=2),
        "optax_guarded_path_no_loop_v0.0.8",
    ),
    "no_steps": (
        lambda: dict(objectives=_obj(), optimizer=jtfne.agsdr(), steps=0),
        "metadata_only_no_steps_requested",
    ),
    "matrix_inner_gradient": (
        lambda: dict(
            objectives=_obj(),
            optimizer=jtfne.agsdr(
                parameters={"gAMPA_w": jtfne.matrix_parameter(mask="E_to_E", bounds=(0.5, 2.0))},
                inner_optimizer=optax.adam(1e-2), inner_steps=1, generations=1, population_size=2,
            ),
        ),
        "",
    ),
}


@pytest.mark.parametrize("path", _path_params(_IGNORING_PATHS))
@pytest.mark.parametrize(
    "option, value",
    [("common_random_numbers", True), ("reevaluate_winner", True), ("reevaluate_seeds", 3)],
)
def test_tune_refuses_seed_options_on_paths_that_ignore_them(path, option, value, monkeypatch):
    make, _ = _IGNORING_PATHS[path]
    model = _model()

    def no_simulation(*args, **kwargs):
        raise AssertionError("simulated before the refusal")

    monkeypatch.setattr(Model, "simulate", no_simulation)
    with pytest.raises(ValueError, match=rf"{option}.*optimizer"):
        model.tune(simulation=_sim(), **make(), **{option: value})


@pytest.mark.parametrize("path", _path_params(set(_IGNORING_PATHS) - {"handle"}))
def test_tune_ignoring_path_cases_reach_their_path_with_default_options(path):
    make, status = _IGNORING_PATHS[path]
    result = _model().tune(simulation=_sim(), **make())
    assert result.summary["tuning_status"].startswith(status)


@pytest.mark.parametrize("parameters", [None, {"drive_gain": (0.5, 1.5)}])
def test_tune_refuses_reevaluate_seeds_without_reevaluate_winner(parameters):
    with pytest.raises(ValueError, match="reevaluate_seeds.*optimizer.*reevaluate_winner"):
        _model().tune(
            objectives=_obj(), optimizer=jtfne.agsdr(), simulation=_sim(),
            parameters=parameters, steps=2, reevaluate_seeds=3,
        )


@pytest.mark.parametrize("parameters", [None, {"drive_gain": (0.5, 1.5)}])
@pytest.mark.parametrize("bad", [0, -2, 1.5, True, "2"])
def test_tune_refuses_a_reevaluate_seeds_that_is_not_a_positive_integer(bad, parameters, monkeypatch):
    model = _model()

    def no_simulation(*args, **kwargs):
        raise AssertionError("simulated before the refusal")

    monkeypatch.setattr(Model, "simulate", no_simulation)
    with pytest.raises(ValueError, match=rf"reevaluate_seeds.*integer >= 1.*{bad!r}"):
        model.tune(
            objectives=_obj(), optimizer=jtfne.agsdr(), simulation=_sim(), parameters=parameters,
            steps=2, reevaluate_winner=True, reevaluate_seeds=bad,
        )


@pytest.mark.parametrize("parameters", [None, {"drive_gain": (0.5, 1.5)}])
def test_tune_reports_that_nothing_was_reevaluated_without_a_finite_score(parameters, monkeypatch):
    monkeypatch.setattr(
        Model, "evaluate", lambda *a, **k: {"total_loss": float("inf"), "all_gates_pass": False}
    )
    result = _model().tune(
        objectives=_obj(), optimizer=jtfne.agsdr(), simulation=_sim(), parameters=parameters,
        generations=None if parameters is None else 1,
        population_size=None if parameters is None else 2,
        steps=0 if parameters else 2, reevaluate_winner=True, reevaluate_seeds=3,
    )
    assert result.summary["reevaluated_best_score"] is None
    assert result.summary["selection_optimism_gap"] is None
    assert result.summary["reevaluation_sim_count"] == 0
