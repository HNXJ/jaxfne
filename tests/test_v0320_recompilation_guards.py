import pytest
import jaxfne as jtfne
from jaxfne import compilation_registry
from jaxfne.core import RuntimeConfig


def _base_model():
    cfg = (
        jtfne.configuration()
        .network(name="test", kind="isolated_neuron", n=4, cell_types={"E": 1.0})
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann")
        .probe(name="p", modes=["spikes", "V_m", "source"], n_contacts=16)
    )
    return jtfne.construct(cfg)


def test_static_cache_verification():
    """Verify that multiple simulation calls with uniform dimensions trigger exactly one compilation."""
    compilation_registry.reset()
    compilation_registry.set_mode("exception")

    model = _base_model()
    
    # Use JIT and enable exception recompilation guard in runtime
    runtime_cfg = RuntimeConfig(jit=True, recompilation_guard="exception")
    
    sim1 = jtfne.simulation(duration_ms=10.0, dt_ms=1.0, seed=42, runtime=runtime_cfg)
    sim2 = jtfne.simulation(duration_ms=10.0, dt_ms=1.0, seed=43, runtime=runtime_cfg)
    
    # Run once - should compile (trace count = 1)
    model.simulate(sim1)

    # Run second time with same dimensions - should NOT compile (use cache, trace count stays 1)
    model.simulate(sim2)
    
    # Verify exactly 1 trace was recorded in registry for simulate JIT path
    assert ("simulate", (1, 16, 4, 10)) in compilation_registry.traced_signatures
    assert compilation_registry.traced_signatures[("simulate", (1, 16, 4, 10))] == 1


def test_dynamic_shape_regression_warning():
    """Verify that shape mutations trigger user warnings under warning mode."""
    compilation_registry.reset()
    compilation_registry.set_mode("warning")

    model = _base_model()
    runtime_cfg = RuntimeConfig(jit=True, recompilation_guard="warning")

    # 1. Compile baseline signature (1, 16, 4, 10)
    sim1 = jtfne.simulation(duration_ms=10.0, dt_ms=1.0, seed=42, runtime=runtime_cfg)
    model.simulate(sim1)

    # 2. Mutate temporal dimension: duration_ms=20.0 -> n_steps=20. Should trigger UserWarning
    sim2 = jtfne.simulation(duration_ms=20.0, dt_ms=1.0, seed=42, runtime=runtime_cfg)
    
    with pytest.warns(UserWarning, match="shape mutation compile loop"):
        model.simulate(sim2)

    # Verify both signatures are logged in registry
    assert ("simulate", (1, 16, 4, 10)) in compilation_registry.traced_signatures
    assert ("simulate", (1, 16, 4, 20)) in compilation_registry.traced_signatures


def test_compile_count_follows_the_cache_key():
    """Two cache keys at one shape are two expected compiles; one key traced twice still alerts."""
    compilation_registry.reset()
    compilation_registry.set_mode("exception")
    sig = (1, 16, 4, 10)
    compilation_registry.track_trace("simulate", sig, ("simulate", "float32"))
    compilation_registry.track_trace("simulate", sig, ("simulate", "float64"))
    assert compilation_registry.traced_signatures[("simulate", sig)] == 2
    with pytest.raises(ValueError, match="compiled 2 times"):
        compilation_registry.track_trace("simulate", sig, ("simulate", "float32"))


def test_reused_model_with_new_homeostasis_params_does_not_alert():
    """A reused Model whose second run differs only in a cache-key parameter compiles once per key."""
    model = _base_model()
    for r_star in (0.01, 0.5):
        runtime_cfg = RuntimeConfig(
            jit=True, recompilation_guard="exception", enable_homeostasis=True,
            homeostasis_params={"k_gain": 1.0, "r_star": r_star})
        model.simulate(jtfne.simulation(duration_ms=10.0, dt_ms=1.0, seed=42, runtime=runtime_cfg))
    assert len([k for k in model._compiled_cache if k[0] == "simulate_homeostatic"]) == 2, (
        "fixture must build two cache entries at one shape")
    assert compilation_registry.traced_signatures[("simulate_homeostatic", (1, 16, 4, 10))] == 2


def _guarded(**runtime_kw):
    return jtfne.simulation(duration_ms=10.0, dt_ms=1.0, seed=42, runtime=RuntimeConfig(
        jit=True, recompilation_guard="exception", **runtime_kw))


# Cache-key name of the route -> runtime settings that reach it (the name is asserted below).
_PARADIGM_ROUTES = {
    "simulate_dense": {},
    "simulate_recurrent": {"recurrent_backend": "edge_list"},
    "simulate_homeostatic": {"enable_homeostasis": True, "homeostasis_params": {"k_gain": 1.0}},
    "simulate_hdp": {"enable_hdp": True, "hdp_params": {"alpha": 0.05, "gamma": 0.5, "K_ctrl": 0.15}},
}


@pytest.mark.parametrize("route", sorted(_PARADIGM_ROUTES))
def test_paradigm_switch_is_two_expected_compiles(route):
    """A reused Model run without a paradigm, then with one: the drive argument goes from None to an
    array, which is a second trace; the cache key must tell the two apart, or the guard alerts."""
    import numpy as np

    sim = _guarded(**_PARADIGM_ROUTES[route])
    sched = jtfne.stimulus_schedule(
        [{"onset_ms": 0.0, "duration_ms": 10.0, "amplitude": 8.0, "target_indices": [0, 1]}], 4)
    # Reference: the paradigm run on its own Model. The registry counts per process, so it is reset
    # before the reused Model runs.
    driven_fresh = np.asarray(_base_model().simulate(sim, paradigm=sched).V_m)
    compilation_registry.reset()
    model = _base_model()
    plain = np.asarray(model.simulate(sim).V_m)
    n_plain = len(model._compiled_cache)
    driven = np.asarray(model.simulate(sim, paradigm=sched).V_m)
    assert len(model._compiled_cache) == n_plain + 1, "the paradigm run must take its own cache entry"
    assert {k[0] for k in model._compiled_cache} == {route}, "fixture must run the named route"
    assert not np.array_equal(plain, driven), "fixture: the paradigm must change V_m"
    np.testing.assert_array_equal(driven, driven_fresh)
    np.testing.assert_array_equal(plain, np.asarray(model.simulate(sim).V_m))
    assert compilation_registry.traced_cache_keys, "fixture: the registry must record the traces"
    assert max(compilation_registry.traced_cache_keys.values()) == 1, "a cache key was traced more than once"


@pytest.mark.parametrize("route", sorted(_PARADIGM_ROUTES))
def test_two_models_with_one_config_do_not_alert_each_other(route):
    """The registry is process-global and each Model compiles for itself: a second Model with the same
    config is its own compile, not a second trace of the first Model's function."""
    sim = _guarded(**_PARADIGM_ROUTES[route])
    compilation_registry.reset()
    compilation_registry.set_mode("exception")
    first, second = _base_model(), _base_model()
    first.simulate(sim)
    second.simulate(sim)
    assert {k[0] for k in second._compiled_cache} == {route}, "fixture must run the named route"


def test_shared_cache_route_compiles_once_across_models_and_alerts_when_the_entry_is_lost():
    """The shared cache belongs to the process: a second Model reuses the entry (no trace, no alert); if
    the entry is gone and a second Model compiles the same key, that is a true sharing failure."""
    from jaxfne import _model_simulate as sim_mod

    sim = _guarded(recurrent_backend="edge_list")
    compilation_registry.reset()
    compilation_registry.set_mode("exception")
    first, second = _base_model(), _base_model()
    first.simulate(sim)
    second.simulate(sim)
    assert {k[0] for k in second._compiled_cache} == {"simulate_recurrent"}
    assert len(sim_mod._SHARED_COMPILED_CACHE) == 1, "fixture: one shared entry for both Models"
    sim_mod._SHARED_COMPILED_CACHE.clear()
    with pytest.raises(ValueError, match="compiled 2 times"):
        _base_model().simulate(sim)


def test_compile_scopes_are_never_shared_and_follow_the_cache():
    """The scope belongs to the compile cache, not to the allocator: distinct caches never share one,
    and a shallow copy that shares the cache shares the scope."""
    import copy

    sim = _guarded()
    models = [_base_model() for _ in range(5)]
    for m in models:
        m.simulate(sim)
    scopes = [m._compiled_cache.scope for m in models]
    assert len(set(scopes)) == len(scopes)
    clone = copy.copy(models[0])
    assert clone._compiled_cache is models[0]._compiled_cache
    assert clone._compiled_cache.scope == models[0]._compiled_cache.scope


def test_one_model_traced_twice_at_one_key_still_alerts():
    """Counting per Model must not hide a real re-compile: one key traced twice on one scope alerts."""
    compilation_registry.reset()
    compilation_registry.set_mode("exception")
    sig, key = (1, 16, 4, 10), ("simulate", "float32")
    compilation_registry.track_trace("simulate", sig, key, scope=1)
    compilation_registry.track_trace("simulate", sig, key, scope=2)
    with pytest.raises(ValueError, match="compiled 2 times"):
        compilation_registry.track_trace("simulate", sig, key, scope=1)


@pytest.mark.x64
def test_float64_drive_dtype_is_a_cache_key():
    """On a float64 run a poisson drive with a paradigm is a float64 drive array, and the poisson drive
    alone is float32: two dtypes are two traces, so they need two cache keys or the guard alerts."""
    import numpy as np

    rt = RuntimeConfig(jit=True, recompilation_guard="exception", dtype="float64")
    sim = jtfne.simulation(duration_ms=10.0, dt_ms=1.0, seed=42, runtime=rt,
                           poisson_drive={"rate_hz": 50.0, "amplitude": 5.0})
    sched = jtfne.stimulus_schedule(
        [{"onset_ms": 0.0, "duration_ms": 10.0, "amplitude": 8.0, "target_indices": [0, 1]}], 4)
    plain_fresh = np.asarray(_base_model().simulate(sim).V_m)
    compilation_registry.reset()
    model = _base_model()
    model.simulate(sim, paradigm=sched)
    plain = np.asarray(model.simulate(sim).V_m)
    assert len(model._compiled_cache) == 2, "the paradigm run and the plain run are two cache entries"
    np.testing.assert_array_equal(plain, plain_fresh)


def test_dynamic_shape_regression_exception():
    """Verify that shape mutations raise ValueError under exception mode."""
    compilation_registry.reset()
    compilation_registry.set_mode("exception")

    model = _base_model()
    runtime_cfg = RuntimeConfig(jit=True, recompilation_guard="exception")

    sim1 = jtfne.simulation(duration_ms=10.0, dt_ms=1.0, seed=42, runtime=runtime_cfg)
    model.simulate(sim1)

    # Mutate Z (contacts count) to 32
    sim2_cfg = (
        jtfne.configuration()
        .network(name="test", kind="isolated_neuron", n=4, cell_types={"E": 1.0})
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann")
        .probe(name="p", modes=["spikes", "V_m", "source"], n_contacts=32)
    )
    model2 = jtfne.construct(sim2_cfg)
    sim2 = jtfne.simulation(duration_ms=10.0, dt_ms=1.0, seed=42, runtime=runtime_cfg)

    # Cross-examine signature check inside same model/sweeper context
    with pytest.raises(ValueError, match="underwent shape mutation compile loop"):
        model2.simulate(sim2)
