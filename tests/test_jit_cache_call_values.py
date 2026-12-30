"""A reused jit=True Model must give the result of a fresh Model for every per-call value.

The compiled closures read ``dt_ms``, the hdp/homeostasis parameters and, for ensembles, the member
base seed without tracing them; a cache key without them replays the first call's closure (Gemini
Neon review 2026-11-30, reproduced: LIF max |dV| 23.5 mV across dt_ms, 15.5 mV across hdp eta).
Each case runs call A then call B on one Model and compares B with B on a fresh Model.
"""

import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jtfne
import test_lif_tensor_route as L
from jaxfne._model_simulate import _tree_fingerprint
from jaxfne.core import _homeostasis_params_cache_fingerprint

DRIVE = {"rate_hz": 50.0, "amplitude": 100.0}


def _col(n=24, **runtime_kw):
    cfg = (
        jtfne.Configuration()
        .runtime(duration_ms=20, dt_ms=0.5, seed=0, **runtime_kw)
        .column("V1", layers=["L2/3", "L4"], n=n)
        .cell_types({"E": 0.8, "PV": 0.2})
        .connectivity()
        .set_emitter(family="izhikevich")
        .probes(["spikes", "V_m"])
    )
    return jtfne.construct(cfg)


def _v(sig):
    return np.asarray(sig.V_m)


def _reuse_vs_fresh(make, call_a, call_b):
    model = make()
    call_a(model)
    reused = _v(call_b(model))
    fresh = _v(call_b(make()))
    assert np.isfinite(fresh).all()
    np.testing.assert_array_equal(reused, fresh)


def _sim(model, dur, dt, seed=1, runtime=None, **kw):
    return model.simulate(jtfne.Simulation(duration_ms=dur, dt_ms=dt, seed=seed, runtime=runtime, **kw))


# Same n_steps (40) at two dt_ms, so only dt_ms differs between the two calls.
DT_CALLS = ((20.0, 0.5), (10.0, 0.25))


@pytest.mark.parametrize("backend", ["dense", "edge_list"])
def test_izhikevich_dt_ms_not_replayed(backend):
    rt = jtfne.RuntimeConfig(recurrent_backend=backend, jit=True)
    (da, ta), (db, tb) = DT_CALLS
    _reuse_vs_fresh(lambda: _col(recurrent_backend=backend),
                    lambda m: _sim(m, da, ta, runtime=rt), lambda m: _sim(m, db, tb, runtime=rt))


def test_homeostasis_dt_ms_not_replayed():
    rt = jtfne.RuntimeConfig(recurrent_backend="edge_list", enable_homeostasis=True, jit=True,
                             homeostasis_params={"k_gain": 1.0})
    (da, ta), (db, tb) = DT_CALLS
    _reuse_vs_fresh(lambda: _col(recurrent_backend="edge_list"),
                    lambda m: _sim(m, da, ta, runtime=rt), lambda m: _sim(m, db, tb, runtime=rt))


def test_lif_dt_ms_not_replayed():
    rt = jtfne.RuntimeConfig(recurrent_backend="edge_list", jit=True)
    (da, ta), (db, tb) = DT_CALLS
    _reuse_vs_fresh(L._lif_model, lambda m: _sim(m, da, ta, runtime=rt, poisson_drive=DRIVE),
                    lambda m: _sim(m, db, tb, runtime=rt, poisson_drive=DRIVE))


def test_lif_poisson_rate_hz_not_replayed():
    rt = jtfne.RuntimeConfig(recurrent_backend="edge_list", jit=True)
    drive_a = {"rate_hz": 50.0, "amplitude": 100.0}
    drive_b = {"rate_hz": 400.0, "amplitude": 100.0}
    _reuse_vs_fresh(
        L._lif_model,
        lambda m: _sim(m, 20.0, 0.5, runtime=rt, poisson_drive=drive_a),
        lambda m: _sim(m, 20.0, 0.5, runtime=rt, poisson_drive=drive_b),
    )
    a = _v(_sim(L._lif_model(), 20.0, 0.5, runtime=rt, poisson_drive=drive_a))
    b = _v(_sim(L._lif_model(), 20.0, 0.5, runtime=rt, poisson_drive=drive_b))
    assert not np.array_equal(a, b)


def _lif_hdp(model, eta):
    n_edges = int(L._edge_arrays(model)[0].shape[0])
    hp = L._lif_hdp_runtime(L._pcl_rule_params(n_edges, eta)).hdp_params
    return jtfne.RuntimeConfig(recurrent_backend="edge_list", enable_hdp=True, hdp_params=hp, jit=True)


def test_lif_hdp_rule_params_not_replayed():
    eta0 = _v(_sim(L._spiking_lif_model(), 20.0, 0.5, runtime=None, poisson_drive=DRIVE))
    assert np.isfinite(eta0).all()
    _reuse_vs_fresh(
        L._spiking_lif_model,
        lambda m: _sim(m, 20.0, 0.5, runtime=_lif_hdp(m, 0.0), poisson_drive=DRIVE),
        lambda m: _sim(m, 20.0, 0.5, runtime=_lif_hdp(m, 0.5), poisson_drive=DRIVE),
    )


def test_lif_hdp_rule_params_change_the_result():
    """Control: the two eta values give different runs on fresh Models, so the test above has teeth."""
    a = _v(_sim(L._spiking_lif_model(), 20.0, 0.5, runtime=_lif_hdp(L._spiking_lif_model(), 0.0),
                poisson_drive=DRIVE))
    b = _v(_sim(L._spiking_lif_model(), 20.0, 0.5, runtime=_lif_hdp(L._spiking_lif_model(), 0.5),
                poisson_drive=DRIVE))
    assert not np.array_equal(a, b)


SEED_RULE = "test_cache_seed_rule"


def _lif_seed_rule(seed):
    """A registered rule whose own ``seed`` parameter sets a constant edge-weight drift."""
    from jaxfne.hdp_rule import HDPRuleDescriptor, HDPRuleUpdate, list_registered_hdp_rules, register_hdp_rule

    if SEED_RULE not in list_registered_hdp_rules():
        def _step(ctx):
            drift = jnp.asarray(ctx.rule_params["seed"], ctx.w.dtype)
            return HDPRuleUpdate(dH=jnp.zeros_like(ctx.H), d_theta={"edge_weight": jnp.ones_like(ctx.w) * drift})

        register_hdp_rule(
            HDPRuleDescriptor(name=SEED_RULE, h_coords=("H",), theta_targets=("edge_weight",), scope="node",
                              default_params={"seed": 0}),
            _step,
        )
    return jtfne.RuntimeConfig(recurrent_backend="edge_list", enable_hdp=True, jit=True,
                               hdp_params={"hdp_rule": SEED_RULE, "hdp_rule_params": {"seed": seed}})


def test_lif_rule_param_named_seed_not_replayed():
    """``hdp_rule_params`` belongs to the rule: a key named ``seed`` there is a captured value, not a PRNG seed."""
    model = L._spiking_lif_model()
    before = set(getattr(model, "_compiled_cache", {}))
    _sim(model, 20.0, 0.5, runtime=_lif_seed_rule(0), poisson_drive=DRIVE)
    reused = _v(_sim(model, 20.0, 0.5, runtime=_lif_seed_rule(3), poisson_drive=DRIVE))
    fresh = _v(_sim(L._spiking_lif_model(), 20.0, 0.5, runtime=_lif_seed_rule(3), poisson_drive=DRIVE))
    new = [k for k in model._compiled_cache if k not in before]
    assert len(new) == 2 and all(k[0] == "simulate_lif" for k in new), "two calls, two simulate_lif entries"
    assert np.isfinite(fresh).all()
    np.testing.assert_array_equal(reused, fresh)


GAIN_SEED_RULE = "test_cache_gain_seed_rule"


def _lif_gain_seed_rule(gain, seed):
    """A second registered rule: its step reads both ``gain`` and ``seed`` from its own rule parameters."""
    from jaxfne.hdp_rule import HDPRuleDescriptor, HDPRuleUpdate, list_registered_hdp_rules, register_hdp_rule

    if GAIN_SEED_RULE not in list_registered_hdp_rules():
        def _step(ctx):
            drift = jnp.asarray(ctx.rule_params["gain"] + ctx.rule_params["seed"], ctx.w.dtype)
            return HDPRuleUpdate(dH=jnp.zeros_like(ctx.H), d_theta={"edge_weight": jnp.ones_like(ctx.w) * drift})

        register_hdp_rule(
            HDPRuleDescriptor(name=GAIN_SEED_RULE, h_coords=("H",), theta_targets=("edge_weight",), scope="node",
                              default_params={"gain": 0.0, "seed": 0}),
            _step,
        )
    return jtfne.RuntimeConfig(recurrent_backend="edge_list", enable_hdp=True, jit=True,
                               hdp_params={"hdp_rule": GAIN_SEED_RULE,
                                           "hdp_rule_params": {"gain": gain, "seed": seed}})


@pytest.mark.parametrize("a, b", [({"gain": 0.0, "seed": 0}, {"gain": 0.5, "seed": 0}),
                                  ({"gain": 0.0, "seed": 0}, {"gain": 0.0, "seed": 3})],
                         ids=["differ_in_gain", "differ_in_seed"])
def test_lif_rule_params_differing_in_one_key_each_compile(a, b):
    """Calls that differ only in one rule parameter (``gain`` or ``seed``) are two closures, each
    matching a fresh Model: neither key is dropped."""
    model = L._spiking_lif_model()
    before = set(getattr(model, "_compiled_cache", {}))
    _sim(model, 20.0, 0.5, runtime=_lif_gain_seed_rule(**a), poisson_drive=DRIVE)
    reused = _v(_sim(model, 20.0, 0.5, runtime=_lif_gain_seed_rule(**b), poisson_drive=DRIVE))
    fresh = _v(_sim(L._spiking_lif_model(), 20.0, 0.5, runtime=_lif_gain_seed_rule(**b), poisson_drive=DRIVE))
    new = [k for k in model._compiled_cache if k not in before]
    assert len(new) == 2 and all(k[0] == "simulate_lif" for k in new), "two calls, two simulate_lif entries"
    assert np.isfinite(fresh).all()
    np.testing.assert_array_equal(reused, fresh)


def test_lif_rule_param_named_seed_changes_the_result():
    """Control: the two rule ``seed`` values give different runs on fresh Models, so the test above has teeth."""
    a = _v(_sim(L._spiking_lif_model(), 20.0, 0.5, runtime=_lif_seed_rule(0), poisson_drive=DRIVE))
    b = _v(_sim(L._spiking_lif_model(), 20.0, 0.5, runtime=_lif_seed_rule(3), poisson_drive=DRIVE))
    assert not np.array_equal(a, b)


def _ensemble():
    return jtfne.connect(_col(12, recurrent_backend="edge_list", jit=True),
                         _col(8, recurrent_backend="edge_list", jit=True), namespace=("A", "B"))


NOISY = jtfne.RuntimeConfig(recurrent_backend="edge_list", jit=True, hdp_params={"noise_scale": 2.0})


def test_ensemble_member_seed_not_replayed():
    _reuse_vs_fresh(_ensemble, lambda m: _sim(m, 20.0, 0.5, seed=7, runtime=NOISY),
                    lambda m: _sim(m, 20.0, 0.5, seed=8, runtime=NOISY))


def test_ensemble_seed_changes_the_result():
    """Control: the member noise streams depend on the seed, so the test above has teeth."""
    a = _v(_sim(_ensemble(), 20.0, 0.5, seed=7, runtime=NOISY))
    b = _v(_sim(_ensemble(), 20.0, 0.5, seed=8, runtime=NOISY))
    assert not np.array_equal(a, b)


def test_lif_seed_batch_dt_ms_not_replayed():
    """simulate_lif_seed_batch caches its own closure; dt_ms must key it."""
    def call(dur, dt):
        return lambda m: L.simulate_lif_seed_batch(m, L._lif_seed_batch_sim(duration_ms=dur, dt_ms=dt), [3, 4])
    (da, ta), (db, tb) = DT_CALLS
    model = L._spiking_lif_model()
    call(da, ta)(model)
    reused = np.asarray(call(db, tb)(model)["V_m"])
    fresh = np.asarray(call(db, tb)(L._spiking_lif_model())["V_m"])
    np.testing.assert_array_equal(reused, fresh)


def test_simulate_batch_dt_ms_not_replayed():
    rt = jtfne.RuntimeConfig(recurrent_backend="edge_list", jit=True, vmap=True)
    (da, ta), (db, tb) = DT_CALLS

    def call(dur, dt):
        return lambda m: m.simulate_batch(jtfne.Simulation(duration_ms=dur, dt_ms=dt, seed=1, runtime=rt), n_seeds=2)
    model = _col(recurrent_backend="edge_list")
    call(da, ta)(model)
    reused = np.asarray(call(db, tb)(model)["V_m"])
    fresh = np.asarray(call(db, tb)(_col(recurrent_backend="edge_list"))["V_m"])
    np.testing.assert_array_equal(reused, fresh)


def test_poisson_drive_seed_still_compiles_once():
    """B1 M1 sets poisson_drive['seed'] per timed run: a drive seed must not force a recompile."""
    model = L._lif_model()
    rt = jtfne.RuntimeConfig(recurrent_backend="edge_list", jit=True)
    sizes = []
    for s in (1, 2, 3):
        _sim(model, 20.0, 0.5, seed=s, runtime=rt, poisson_drive={**DRIVE, "seed": s})
        sizes.append(len(model._compiled_cache))
    assert sizes[0] == sizes[1] == sizes[2]


@pytest.mark.parametrize("make", [lambda: _col(recurrent_backend="edge_list"), L._lif_model],
                         ids=["izhikevich", "lif"])
def test_seed_still_compiles_once(make):
    """Control against over-keying: calls that differ only by seed share one compiled closure."""
    model = make()
    rt = jtfne.RuntimeConfig(recurrent_backend="edge_list", jit=True)
    kw = {"poisson_drive": DRIVE} if model.params.get("emitter") is not None and \
        type(model.params["emitter"]).__name__.startswith("LIF") else {}
    _sim(model, 20.0, 0.5, seed=1, runtime=rt, **kw)
    n = len(model._compiled_cache)
    _sim(model, 20.0, 0.5, seed=2, runtime=rt, **kw)
    assert len(model._compiled_cache) == n


def test_scalar_leaf_types_are_distinct_fingerprints():
    """1, True and 1.0 are different values of different types: a key must tell them apart."""
    keys = [_tree_fingerprint({"k": v}) for v in (1, True, 1.0)]
    assert len(set(keys)) == 3


def test_nan_scalar_leaf_fingerprint_equals_itself():
    assert _tree_fingerprint({"k": float("nan")}) == _tree_fingerprint({"k": float("nan")})


def test_float_scalar_leaf_fingerprint_equals_itself():
    assert _tree_fingerprint({"k": 0.5}) == _tree_fingerprint({"k": 0.5})


def test_nested_and_array_leaf_fingerprints_track_values():
    nested = {"a": {"b": 1.0}, "c": np.arange(4.0)}
    assert _tree_fingerprint(nested) == _tree_fingerprint({"a": {"b": 1.0}, "c": np.arange(4.0)})
    assert _tree_fingerprint(nested) != _tree_fingerprint({"a": {"b": 1.0}, "c": np.array([0.0, 1.0, 2.0, 4.0])})


def test_homeostasis_scalar_fingerprint_types_and_nan():
    """Same typed-scalar rule for the homeostasis parameter key (``jaxfne.core``)."""
    keys = [_homeostasis_params_cache_fingerprint({"k_gain": v}) for v in (1, True, 1.0)]
    assert len(set(keys)) == 3
    nan_key = _homeostasis_params_cache_fingerprint({"r_star": float("nan")})
    assert nan_key == _homeostasis_params_cache_fingerprint({"r_star": float("nan")})


@pytest.mark.x64
@pytest.mark.parametrize("ablation", [None, "E_silence", "I_silence"])
def test_float32_run_after_a_float64_run_matches_a_fresh_model(ablation):
    """Control: a float64 run, then a float32 run, on one Model gives a fresh float32 run's V_m in dtype
    and value. ``Model._silence_masks`` keeps the first call's dtype per ablation mode; the kernels cast
    the mask, so it does not reach the result (this passes with the mask keyed by mode alone)."""
    rt64 = jtfne.RuntimeConfig(recurrent_backend="edge_list", jit=True, dtype="float64")
    rt32 = jtfne.RuntimeConfig(recurrent_backend="edge_list", jit=True, dtype="float32")
    model = _col()
    _sim(model, 20.0, 0.5, runtime=rt64, ablation=ablation, poisson_drive=DRIVE)
    reused = _v(_sim(model, 20.0, 0.5, runtime=rt32, ablation=ablation, poisson_drive=DRIVE))
    fresh = _v(_sim(_col(), 20.0, 0.5, runtime=rt32, ablation=ablation, poisson_drive=DRIVE))
    assert fresh.dtype == np.float32, "fixture: the reference run is float32"
    assert reused.dtype == fresh.dtype
    np.testing.assert_array_equal(reused, fresh)


def test_host_only_call_fields_compile_once():
    """Host-only Simulation/RuntimeConfig knobs (record_sources, record_fields, recompilation_guard,
    and jit='auto' vs jit=True when effective_jit is True) must not force duplicate XLA compiles."""
    cfg = (
        jtfne.Configuration()
        .runtime(duration_ms=500.0, dt_ms=0.5, seed=0)
        .column("V1", layers=["L2/3", "L4"], n=60)
        .cell_types({"E": 0.8, "PV": 0.2})
        .connectivity()
        .set_emitter(family="izhikevich")
        .probes(["spikes", "V_m"])
        .field(domain="laminar_column", conductivity="proxy")
    )
    model = jtfne.construct(cfg)
    base = model.simulate(
        jtfne.Simulation(
            duration_ms=500.0, dt_ms=0.5, seed=0, record_sources=True, record_fields=False,
            runtime=jtfne.RuntimeConfig(recurrent_backend="dense", jit=True, recompilation_guard="warning"),
        )
    )
    assert len(model._compiled_cache) == 1
    variants = [
        jtfne.Simulation(
            duration_ms=500.0, dt_ms=0.5, seed=0, record_sources=False, record_fields=False,
            runtime=jtfne.RuntimeConfig(recurrent_backend="dense", jit=True, recompilation_guard="warning"),
        ),
        jtfne.Simulation(
            duration_ms=500.0, dt_ms=0.5, seed=0, record_sources=True, record_fields=True,
            runtime=jtfne.RuntimeConfig(recurrent_backend="dense", jit=True, recompilation_guard="warning"),
        ),
        jtfne.Simulation(
            duration_ms=500.0, dt_ms=0.5, seed=0, record_sources=True, record_fields=False,
            runtime=jtfne.RuntimeConfig(recurrent_backend="dense", jit="auto", recompilation_guard="warning"),
        ),
        jtfne.Simulation(
            duration_ms=500.0, dt_ms=0.5, seed=0, record_sources=True, record_fields=False,
            runtime=jtfne.RuntimeConfig(recurrent_backend="dense", jit=True, recompilation_guard="off"),
        ),
    ]
    ref_v = np.asarray(base.V_m)
    ref_s = np.asarray(base.spikes)
    for sim_var in variants:
        out = model.simulate(sim_var)
        assert len(model._compiled_cache) == 1
        np.testing.assert_array_equal(np.asarray(out.V_m), ref_v)
        np.testing.assert_array_equal(np.asarray(out.spikes), ref_s)


def test_simulate_lif_records_warmup_and_keys_drive_cache():
    """O-T3: simulate_lif records _warmup_times on cache miss and keys drive_2d."""
    model = L._lif_model()
    rt = jtfne.RuntimeConfig(recurrent_backend="edge_list", jit=True)
    _sim(model, 20.0, 0.5, runtime=rt, poisson_drive=DRIVE)
    assert len(getattr(model, "_warmup_times", [])) == 1
    _sim(model, 20.0, 0.5, runtime=rt, poisson_drive=DRIVE)
    assert len(model._warmup_times) == 1


@pytest.mark.parametrize("bad", [0, -1, True, 1.5])
def test_runtime_config_scan_unroll_rejects_invalid(bad):
    with pytest.raises(ValueError, match="scan_unroll"):
        jtfne.RuntimeConfig(scan_unroll=bad)


@pytest.mark.parametrize("good", [1, 2, 4])
def test_runtime_config_scan_unroll_accepts_positive_int(good):
    assert jtfne.RuntimeConfig(scan_unroll=good).scan_unroll == good


@pytest.mark.parametrize("backend", ["dense", "edge_list"])
@pytest.mark.parametrize("unroll", [2, 4])
def test_scan_unroll_equivalence_izhikevich(backend, unroll):
    model = _col(recurrent_backend=backend)
    ref = _sim(model, 20.0, 0.5, seed=3, runtime=jtfne.RuntimeConfig(recurrent_backend=backend, jit=True, scan_unroll=1))
    out = _sim(model, 20.0, 0.5, seed=3, runtime=jtfne.RuntimeConfig(recurrent_backend=backend, jit=True, scan_unroll=unroll))
    np.testing.assert_allclose(np.asarray(out.V_m), np.asarray(ref.V_m), atol=1e-6, rtol=0.0)
    np.testing.assert_array_equal(np.asarray(out.spikes), np.asarray(ref.spikes))


@pytest.mark.parametrize("unroll", [2, 4])
def test_scan_unroll_equivalence_adex2comp(unroll):
    from jaxfne.emitters_adex2comp import AdEx2CompParams, simulate_adex2comp

    p = AdEx2CompParams(
        Cs_pF=jnp.array([100.0, 100.0]),
        Cd_pF=jnp.array([100.0, 100.0]),
        gLs_nS=jnp.array([5.0, 5.0]),
        gLd_nS=jnp.array([5.0, 5.0]),
        ELs_mV=jnp.array([-70.0, -70.0]),
        ELd_mV=jnp.array([-70.0, -70.0]),
        gc_nS=jnp.array([5.0, 5.0]),
        gL_exp_nS=jnp.array([10.0, 10.0]),
        VT_mV=jnp.array([-50.0, -50.0]),
        Delta_mV=jnp.array([2.0, 2.0]),
        Vreset_mV=jnp.array([-58.0, -58.0]),
        tauw_ms=jnp.array([100.0, 100.0]),
        a_nS=jnp.array([2.0, 2.0]),
        b_pA=jnp.array([0.0, 0.0]),
        Tref_ms=jnp.array([2.0, 2.0]),
        Vpeak_mV=jnp.array([0.0, 0.0]),
        labels=("E", "E"),
    )
    kw = dict(
        n_steps=20,
        dt_ms=0.25,
        decay="exp",
        I_ext_s_pA=jnp.full((20, 2), 450.0),
        record_v=True,
        edge_delivery="all_edges",
    )
    ref = simulate_adex2comp(p, unroll=1, **kw)
    out = simulate_adex2comp(p, unroll=unroll, **kw)
    np.testing.assert_allclose(np.asarray(out["V_s_mV"]), np.asarray(ref["V_s_mV"]), atol=1e-6, rtol=0.0)
    np.testing.assert_array_equal(np.asarray(out["spikes"]), np.asarray(ref["spikes"]))


def test_scan_unroll_default_preserves_jit_cache_hits():
    model = _col(recurrent_backend="edge_list")
    rt_default = jtfne.RuntimeConfig(recurrent_backend="edge_list", jit=True)
    rt_one = jtfne.RuntimeConfig(recurrent_backend="edge_list", jit=True, scan_unroll=1)
    _sim(model, 20.0, 0.5, seed=1, runtime=rt_default)
    n_after_first = len(model._compiled_cache)
    _sim(model, 20.0, 0.5, seed=2, runtime=rt_one)
    assert len(model._compiled_cache) == n_after_first
    assert n_after_first == 1
