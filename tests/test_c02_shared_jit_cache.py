"""Regression tests for C02 shared structural JIT cache across Model instances and Model.tune."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne import compilation_registry
from jaxfne._param_handles import set_parameter


def _make_model(backend: str, *, n: int = 24, seed: int = 0):
    cfg = (
        jtfne.configuration()
        .network(name=f"c02_{backend}_{n}_{seed}", kind="balanced_ei_population", n=n, cell_types={"E": 0.8, "PV": 0.2})
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(domain="laminar_column", conductivity="proxy", boundary="declared_proxy", gauge="mean_zero")
        .probe(name="p", modes=["spikes", "V_m", "source"], n_contacts=8)
    )
    return jtfne.construct(cfg)


@pytest.mark.parametrize("backend", ("dense", "edge_list"))
def test_c02_two_models_share_compile_and_respect_distinct_weights(backend: str):
    compilation_registry.reset()
    compilation_registry.set_mode("warning")

    m1 = _make_model(backend, seed=0)
    m2 = set_parameter(_make_model(backend, seed=0), "cells.izhikevich.drive[all]", 20.0)

    rt_jit = jtfne.RuntimeConfig(backend="cpu", recurrent_backend=backend, jit=True, recompilation_guard="warning")
    rt_nojit = jtfne.RuntimeConfig(backend="cpu", recurrent_backend=backend, jit=False, recompilation_guard="off")
    sim_jit = jtfne.Simulation(duration_ms=20.0, dt_ms=0.5, seed=1, runtime=rt_jit)
    sim_nojit = jtfne.Simulation(duration_ms=20.0, dt_ms=0.5, seed=1, runtime=rt_nojit)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        s1 = m1.simulate(sim_jit)
        s2 = m2.simulate(sim_jit)

    alerts = [w for w in caught if "Re-compilation guard alert" in str(w.message)]
    assert alerts == [], f"unexpected recompilation alerts: {[str(w.message) for w in alerts]}"
    assert compilation_registry.traced_signatures.get(("simulate", (1, 8, 24, 40)), 0) == 1

    ref1 = m1.simulate(sim_nojit)
    ref2 = m2.simulate(sim_nojit)
    np.testing.assert_array_equal(np.asarray(s1.V_m), np.asarray(ref1.V_m))
    np.testing.assert_array_equal(np.asarray(s2.V_m), np.asarray(ref2.V_m))
    assert not np.array_equal(np.asarray(s1.V_m), np.asarray(s2.V_m)), (
        "distinct Model emitter drive_gain must not replay stale closure values"
    )


@pytest.mark.parametrize("backend", ("dense", "edge_list"))
def test_c02_tune_compiles_once_without_guard_alerts(backend: str):
    compilation_registry.reset()
    compilation_registry.set_mode("warning")

    m = _make_model(backend, seed=3)
    rt = jtfne.RuntimeConfig(recurrent_backend=backend, jit=True, recompilation_guard="warning")
    sim = jtfne.Simulation(duration_ms=20.0, dt_ms=0.5, seed=0, runtime=rt)
    obj = jtfne.Objective(name="c02_tune").loss("rate_match", metric="mean_rate_hz", target=10.0, weight=1.0)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = m.tune(objective=obj, parameter="drive_gain", simulation=sim, bounds=(0.5, 2.0), steps=6, seed=0)

    alerts = [w for w in caught if "Re-compilation guard alert" in str(w.message)]
    assert alerts == [], f"tune triggered recompilation alerts: {[str(w.message) for w in alerts]}"
    assert compilation_registry.traced_signatures.get(("simulate", (1, 8, 24, 40)), 0) == 1
    assert np.isfinite(float(res.best_score))


def test_c02_distinct_edges_and_silence_mask_use_distinct_keys():
    compilation_registry.reset()
    compilation_registry.set_mode("exception")

    m1 = _make_model("edge_list", n=20, seed=0)
    # Build a second model with different connectivity shape or silence mask
    m2 = _make_model("edge_list", n=20, seed=0)
    edges2 = m2.params["edge_list"]
    from dataclasses import replace

    trimmed = replace(
        edges2,
        pre=edges2.pre[:-1],
        post=edges2.post[:-1],
        weight=edges2.weight[:-1] if edges2.weight is not None else None,
        tau_ms=edges2.tau_ms[:-1] if edges2.tau_ms is not None else None,
        receptor_index=edges2.receptor_index[:-1] if edges2.receptor_index is not None else None,
    )
    m2 = replace(m2, params={**m2.params, "edge_list": trimmed})

    rt = jtfne.RuntimeConfig(recurrent_backend="edge_list", jit=True, recompilation_guard="exception")
    sim_plain = jtfne.Simulation(duration_ms=15.0, dt_ms=0.5, seed=0, runtime=rt)
    sched = jtfne.stimulus_schedule(
        [{"onset_ms": 0.0, "duration_ms": 10.0, "amplitude": 8.0, "target_indices": [0, 1]}], 20
    )

    s1 = m1.simulate(sim_plain)
    s2 = m2.simulate(sim_plain)
    s3 = m1.simulate(sim_plain, paradigm=sched)
    assert np.isfinite(np.asarray(s1.V_m)).all()
    assert np.isfinite(np.asarray(s2.V_m)).all()
    assert np.isfinite(np.asarray(s3.V_m)).all()
    assert compilation_registry.traced_signatures.get(("simulate", (1, 8, 20, 30)), 0) == 3
