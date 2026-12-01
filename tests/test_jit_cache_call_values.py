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
    _reuse_vs_fresh(
        L._spiking_lif_model,
        lambda m: _sim(m, 20.0, 0.5, runtime=_lif_seed_rule(0), poisson_drive=DRIVE),
        lambda m: _sim(m, 20.0, 0.5, runtime=_lif_seed_rule(3), poisson_drive=DRIVE),
    )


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
