"""The high-level ``simulate`` must inherit the runtime declared on the model's
Configuration via ``.runtime(...)``: previously ``dtype``/``recurrent_backend``
set on the config were silently ignored (Simulation built a default RuntimeConfig).

x64 is toggled with save/restore so these tests don't pollute global JAX state.
"""
import numpy as np
import jax
import pytest
import jaxfne as jtfne

from jaxfne._construct_core import _homeostasis_params_cache_fingerprint


def test_fingerprint_accepts_nested_rule_params_mapping():
    a = _homeostasis_params_cache_fingerprint({"c": {"A_plus": 0.01}})
    hash(a)
    assert a != _homeostasis_params_cache_fingerprint({"c": {"A_plus": 0.02}})


def _build(runtime_kwargs=None, n=200):
    cfg = jtfne.build_laminar_column(n=n, ei_profile="canonical")
    if runtime_kwargs:
        cfg = cfg.runtime(**runtime_kwargs)
    cfg = (cfg.set_emitter("izhikevich", "cortical_eig")
              .probes(["spikes", "V_m", "LFP", "CSD"], n_contacts=8)
              .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann"))
    return jtfne.construct(cfg)


def test_config_dtype_float64_propagates_to_simulate():
    orig = jax.config.read("jax_enable_x64")
    try:
        jtfne.enable_x64()
        model = _build({"dtype": "float64"})
        sig = jtfne.simulate(model, duration_ms=200.0, dt_ms=0.5, seed=0)
        assert np.asarray(sig.V_m).dtype == np.float64
        assert sig.metadata["runtime"]["requested_dtype"] == "float64"
    finally:
        jax.config.update("jax_enable_x64", orig)


def test_dtype_kwarg_overrides_and_default_is_float32():
    orig = jax.config.read("jax_enable_x64")
    try:
        jtfne.enable_x64()
        model = _build()  # no runtime knobs on the config
        sig64 = jtfne.simulate(model, duration_ms=200.0, dt_ms=0.5, seed=0, dtype="float64")
        assert np.asarray(sig64.V_m).dtype == np.float64
        sig32 = jtfne.simulate(model, duration_ms=200.0, dt_ms=0.5, seed=0)
        assert np.asarray(sig32.V_m).dtype == np.float32  # backward-compatible default
    finally:
        jax.config.update("jax_enable_x64", orig)


def test_recurrent_backend_propagates_and_is_finite():
    model = _build({"recurrent_backend": "edge_list"})
    sig = jtfne.simulate(model, duration_ms=200.0, dt_ms=0.5, seed=0)
    assert sig.metadata["recurrent_backend"] == "edge_list"
    assert bool(np.isfinite(np.asarray(sig.V_m)).all())
    # default config stays on the dense backend
    dense = jtfne.simulate(_build(), duration_ms=200.0, dt_ms=0.5, seed=0)
    assert dense.metadata["recurrent_backend"] == "dense"


def test_runtime_and_dtype_keyword_conflict_raises():
    model = _build()
    with pytest.raises(ValueError):
        jtfne.simulate(model, duration_ms=200.0, dt_ms=0.5,
                       runtime=jtfne.RuntimeConfig(dtype="float64"), dtype="float64")


def test_explicit_simulation_object_still_works():
    model = _build()
    sim = jtfne.Simulation(duration_ms=200.0, dt_ms=0.5, seed=1)
    sig = jtfne.simulate(model, sim)
    assert np.asarray(sig.V_m).shape[0] == int(200.0 / 0.5)


def _conductance_model(family, seed):
    """Ten cells of ``family`` with E->all edges drawn at p = 0.5 from the Configuration seed."""
    cell_types, receptor = {"E": 0.8, "PV": 0.2}, {"tau_ms": 2.0, "reversal_mV": 0.0}
    emitter, edge = {"adex_decay": "exp"}, {"delay_ms": 1.0}
    if family == "hh":
        cell_types, emitter, edge = {"E": 0.6, "Ig": 0.2, "Il": 0.2}, {}, {"sign": "excitatory"}
        receptor.update(tau_r_ms=0.2, slope_mV=5.0, v_th_mV=-20.0, s0=0.1)
    cfg = (jtfne.configuration()
           .network(n=10, cell_types=cell_types)
           .emitter(family=family, **emitter)
           .runtime(seed=seed)
           .mechanisms(name="ampa", kind="receptor", params=receptor)
           .connections(name="e_all", source={"cell_type": "E"}, target={}, probability=0.5,
                        weight=2.5, mechanism="ampa", **edge))
    if family == "adex2comp":
        for cell_type in ("E", "PV"):
            cfg = cfg.cell_params({"cell_type": cell_type}, {"alpha_soma": 0.5, "g_c_nS": 10.0})
    return jtfne.construct(cfg)


@pytest.mark.parametrize("family", ["adex", "adex2comp", "hh"])
def test_a_construction_seed_is_not_handed_to_a_route_that_takes_no_run_seed(family):
    """``simulate(model)`` filled in the Configuration seed itself, then refused it as the caller's."""
    run = {"duration_ms": 5.0, "dt_ms": 0.05}
    model = _conductance_model(family, seed=7)
    inherited = jtfne.simulate(model, **run)
    assert np.array_equal(inherited.V_m, jtfne.simulate(model, seed=0, **run).V_m)
    # The seed did its work at construction: another one draws other edges.
    edges = [np.asarray(_conductance_model(family, seed=s).static[family]["pre"]) for s in (7, 8)]
    assert not np.array_equal(*edges)
    # A seed the caller does pass is still refused.
    with pytest.raises(ValueError, match="seed"):
        jtfne.simulate(model, seed=7, **run)
    with pytest.raises(ValueError, match="seed"):
        jtfne.simulate(model, runtime=jtfne.RuntimeConfig(seed=7), **run)


def test_a_route_that_takes_a_run_seed_still_inherits_the_configuration_seed():
    model = _build({"seed": 7})
    run = {"duration_ms": 50.0, "dt_ms": 0.5}
    inherited, seven, zero = (np.asarray(jtfne.simulate(model, **run, **kw).V_m)
                              for kw in ({}, {"seed": 7}, {"seed": 0}))
    assert np.array_equal(inherited, seven) and not np.array_equal(inherited, zero)
