"""Tests for opt-in CRN candidate comparisons and independent winner reevaluation in Model.tune()."""
from __future__ import annotations

import math

import numpy as np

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
