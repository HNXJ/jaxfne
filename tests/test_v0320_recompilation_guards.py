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


def _route_lif():
    import test_lif_tensor_route as L

    rt = RuntimeConfig(recurrent_backend="edge_list", jit=True, recompilation_guard="exception")
    sim = jtfne.Simulation(duration_ms=L.DUR_MS, dt_ms=L.DT_MS, seed=0, runtime=rt)
    return L._lif_model, lambda m: m.simulate(sim)


def _route_adex(family):
    import test_adex2comp_route as A

    rt = RuntimeConfig(recurrent_backend="edge_list", jit=True, recompilation_guard="exception")
    sim = jtfne.Simulation(duration_ms=10.0, dt_ms=0.1, seed=0, runtime=rt)
    return (lambda: jtfne.construct(A._make_two_cell_cfg(family=family, n_neurons=6, seed=0))), (
        lambda m: m.simulate(sim))


def _route_batch():
    import test_jit_cache_call_values as J

    rt = RuntimeConfig(recurrent_backend="edge_list", jit=True, vmap=True, recompilation_guard="exception")
    sim = jtfne.Simulation(duration_ms=20.0, dt_ms=0.5, seed=1, runtime=rt)
    return (lambda: J._col(recurrent_backend="edge_list")), (lambda m: m.simulate_batch(sim, n_seeds=2))


def _route_base(route):
    sim = _guarded(**_PARADIGM_ROUTES[route])
    return _base_model, (lambda m: m.simulate(sim))


# All Model routes now live on _SHARED_COMPILED_CACHE. Direct synthetic tests below
# keep coverage of CompilationRegistry's per-Model compile_cache= alert contract.
_AGAIN = "was compiled again for another Model"


def _again(caught):
    return [w for w in caught if issubclass(w.category, UserWarning) and _AGAIN in str(w.message)]


def test_second_model_with_one_config_warns_once_and_never_raises():
    """Each per-Model cache compiles for itself, but a rebuild loop pays for it every time: the
    second cache gets one UserWarning (also in exception mode), not an exception."""
    import warnings
    import jax
    from jaxfne.validation import make_recompilation_guard

    compilation_registry.reset()
    compilation_registry.set_mode("exception")
    key = ("per_model_stub", "float32")
    first, second = _CompileCountStub(), _CompileCountStub()
    fn_a = jax.jit(
        make_recompilation_guard(
            lambda x: x + 1,
            name="per_model_stub",
            recompilation_guard="exception",
            B=2,
            Z=16,
            C=4,
            T=10,
            cache_key=key,
            compile_cache=first,
        )
    )
    fn_b = jax.jit(
        make_recompilation_guard(
            lambda x: x + 1,
            name="per_model_stub",
            recompilation_guard="exception",
            B=2,
            Z=16,
            C=4,
            T=10,
            cache_key=key,
            compile_cache=second,
        )
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fn_a(1.0)
        assert _again(caught) == [], "the first compile of a key is silent"
        fn_b(1.0)
    again = _again(caught)
    assert len(again) == 1, [str(w.message) for w in caught]
    text = str(again[0].message)
    assert f"Function 'per_model_stub' {_AGAIN} with the same shapes and settings (2 compiles in this process)" in text
    assert "One Model reused across runs compiles once" in text
    assert "Models with different parameters each compile for themselves" in text


def test_same_cache_traced_twice_at_one_key_raises():
    """A key traced twice within one per-Model cache raises in exception mode."""
    compilation_registry.reset()
    compilation_registry.set_mode("exception")
    sig, key = (2, 16, 4, 10), ("per_model_stub", "float32")
    cache = _CompileCountStub()
    compilation_registry.track_trace("per_model_stub", sig, key, cache)
    with pytest.raises(ValueError, match=r"compiled 2 times! Invariant N_compile <= 1 violated"):
        compilation_registry.track_trace("per_model_stub", sig, key, cache)


def test_rebuild_loop_warns_on_every_rebuild_after_the_first():
    import warnings

    compilation_registry.reset()
    compilation_registry.set_mode("warning")
    sig, key = (2, 16, 4, 10), ("per_model_stub", "float32")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(4):
            compilation_registry.track_trace("per_model_stub", sig, key, _CompileCountStub())
    again = _again(caught)
    assert len(again) == 3, [str(w.message) for w in caught]
    assert [str(w.message).split("(")[1].split(" ")[0] for w in again] == ["2", "3", "4"]


def test_original_and_deepcopy_each_compiling_a_new_key_do_not_raise():
    import copy
    import warnings

    compilation_registry.reset()
    compilation_registry.set_mode("exception")
    sig = (2, 16, 4, 10)
    key_a, key_b = ("per_model_stub", "a"), ("per_model_stub", "b")
    cache = _CompileCountStub()
    compilation_registry.track_trace("per_model_stub", sig, key_a, cache)
    twin = _CompileCountStub()
    twin.compile_counts = copy.deepcopy(cache.compile_counts)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        compilation_registry.track_trace("per_model_stub", sig, key_b, cache)
        compilation_registry.track_trace("per_model_stub", sig, key_b, twin)
    assert len(_again(caught)) == 1, "the copy compiles the key the original compiled: a warning, no raise"


def test_registry_keeps_one_entry_per_key_however_many_models_compile_it():
    import warnings

    compilation_registry.reset()
    compilation_registry.set_mode("warning")
    sig, key = (2, 16, 4, 10), ("per_model_stub", "float32")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(50):
            compilation_registry.track_trace("per_model_stub", sig, key, _CompileCountStub())
    assert len(compilation_registry.traced_cache_keys) == 1
    assert list(compilation_registry.traced_cache_keys.values()) == [50]


@pytest.mark.parametrize(
    "route",
    [
        "simulate_recurrent",
        "simulate_recurrent_event",
        "simulate_homeostatic",
        "simulate_hdp",
        "simulate_lif",
        "simulate_adex",
        "simulate_adex2comp",
        "simulate_batch",
    ],
)
def test_shared_cache_route_compiles_once_across_models_and_alerts_when_the_entry_is_lost(route):
    """The shared cache belongs to the process: a second Model reuses the entry (no trace, no alert); if
    the entry is gone and a second Model compiles the same key, that is a true sharing failure."""
    from jaxfne import _model_simulate as sim_mod

    if route == "simulate_recurrent":
        sim = _guarded(recurrent_backend="edge_list")
        make, run = _base_model, (lambda m: m.simulate(sim))
    elif route == "simulate_recurrent_event":
        sim = _guarded(recurrent_backend="edge_list", edge_delivery="event")
        make, run = _base_model, (lambda m: m.simulate(sim))
    elif route == "simulate_homeostatic":
        make, run = _route_base("simulate_homeostatic")
    elif route == "simulate_hdp":
        make, run = _route_base("simulate_hdp")
    elif route == "simulate_lif":
        make, run = _route_lif()
    elif route == "simulate_adex":
        make, run = _route_adex("adex")
    elif route == "simulate_adex2comp":
        make, run = _route_adex("adex2comp")
    else:
        make, run = _route_batch()
    compilation_registry.reset()
    compilation_registry.set_mode("exception")
    first, second = make(), make()
    run(first)
    run(second)
    assert {k[0] for k in second._compiled_cache} == {route}
    assert len(sim_mod._SHARED_COMPILED_CACHE) == 1, "fixture: one shared entry for both Models"
    sim_mod._SHARED_COMPILED_CACHE.clear()
    with pytest.raises(ValueError, match="compiled 2 times"):
        run(make())


def test_compile_count_follows_the_compile_cache_object():
    """The per-cache count lives on the cache object: another cache starts at 0."""
    compilation_registry.reset()
    compilation_registry.set_mode("exception")
    sig, key = (1, 16, 4, 10), ("simulate", "float32")
    cache_a, cache_b = _CompileCountStub(), _CompileCountStub()
    compilation_registry.track_trace("simulate", sig, key, cache_a)
    with pytest.warns(UserWarning, match=_AGAIN):
        compilation_registry.track_trace("simulate", sig, key, cache_b)
    with pytest.raises(ValueError, match="compiled 2 times"):
        compilation_registry.track_trace("simulate", sig, key, cache_a)


class _CompileCountStub(dict):
    """A compile cache for the registry alone: any dict with a ``compile_counts`` attribute."""

    def __init__(self):
        super().__init__()
        self.compile_counts = {}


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
