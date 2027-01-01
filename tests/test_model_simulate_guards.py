"""Regression guards for Model.simulate, batch, and candidate-batch dispatch."""

from __future__ import annotations

from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne import neuronal_tensor as nt
from jaxfne._model import Model
from jaxfne._model_simulate import (
    _SHARED_COMPILED_CACHE,
    _clear_shared_compiled_cache,
    _hdp_kernel_kwargs,
    _simulate_param_dict_candidate_batch_arrays,
    simulate_adex_seed_batch,
    simulate_lif_seed_batch,
)
from jaxfne.hdp_rule import (
    HDPRuleDescriptor,
    HDPRuleUpdate,
    _REGISTRY,
    register_hdp_rule,
)
from jaxfne.neuronal_tensor import BackgroundNoise, make_minimal_ei_tensor


def _izh_model(n: int = 16, *, metadata: dict | None = None, duration_ms: float = 10.0) -> Model:
    cfg = (
        jtfne.configuration()
        .runtime(seed=0, duration_ms=duration_ms, dt_ms=0.5)
        .network(name="V1", kind="cortical_column", n=n, cell_types={"E": 0.8, "PV": 0.2})
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(
            domain="laminar_column",
            conductivity="proxy",
            boundary="mean_zero_neumann",
            gauge="mean_zero",
        )
        .probe(name="p", modes=["spikes", "V_m", "LFP"])
    )
    if metadata:
        cfg = replace(cfg, metadata={**cfg.metadata, **metadata})
    return jtfne.construct(cfg)


def _lif_model(duration_ms: float = 10.0) -> Model:
    return jtfne.construct(
        make_minimal_ei_tensor(),
        jtfne.RuntimeConfiguration(duration_ms=duration_ms, dt_ms=0.5, seed=0, emitter="lif"),
    )


def _adex_model() -> Model:
    cfg = (
        jtfne.Configuration()
        .network(name="adex_g", n=20, cell_types={"E": 0.8, "PV": 0.2})
        .emitter(family="adex", adex_decay="exp", adex_step_order="default")
        .mechanisms(name="ampa", kind="receptor", params={"tau_ms": 2.0, "reversal_mV": 0.0})
        .connections(
            name="e_e",
            source={"cell_type": "E"},
            target={"cell_type": "E"},
            probability=0.2,
            weight=0.5,
            mechanism="ampa",
            delay_ms=1.0,
            sampling="bernoulli",
        )
        .connectivity(edge_seed=11)
    )
    return jtfne.construct(cfg)


def _hh_model() -> Model:
    cfg = (
        jtfne.Configuration()
        .network(name="hh_g", n=3, cell_types={"E": 2.0 / 3.0, "Ig": 1.0 / 3.0})
        .emitter(family="hh")
        .mechanisms(name="ampa", kind="receptor", params={"tau_ms": 2.0, "reversal_mV": 0.0})
        .connections(
            name="e_all",
            source={"cell_type": "E"},
            target={},
            probability=None,
            weight=4.0,
            mechanism="ampa",
        )
        .connectivity(edge_seed=0)
    )
    return jtfne.construct(cfg)


def _homeostatic_ei_model() -> Model:
    cfg = (
        jtfne.configuration()
        .runtime(seed=0, duration_ms=10.0, dt_ms=0.5)
        .network(name="ei_g", n=8)
        .set_emitter("homeostatic_ei")
        .field()
        .probe(modes=["vm"])
    )
    return jtfne.construct(cfg)


def _rate_model() -> Model:
    types = [
        nt.NeuronType.make("E", fraction=0.5, emitter="rate"),
        nt.NeuronType.make("I", fraction=0.5, emitter="rate"),
    ]
    conn = nt.InterConnection(
        source_layer="L4",
        source_neuron_type="E",
        target_layer="L4",
        target_neuron_type="I",
        mechanism="AMPA",
        static=nt.StaticParams(dT_ms=2.0),
        delay_ms=1.0,
    )
    tensor = nt.NeuronalTensor(
        name="rate_g",
        areas=[
            nt.Area(
                name="V1",
                layers=[nt.Layer(name="L4", n_neurons=6, neuron_types=types)],
                inter_connections=[conn],
            )
        ],
    )
    return jtfne.construct(
        tensor,
        jtfne.RuntimeConfiguration(duration_ms=10.0, dt_ms=0.5, seed=0, emitter="rate"),
    )


def _register_temp_const_rule(name: str, *, dH_val: float, dw_val: float) -> None:
    desc = HDPRuleDescriptor(
        name=name,
        h_coords=("H",),
        theta_targets=("edge_weight",),
        scope="node",
        h_bounds=(0.01, 100.0),
        w_bounds=(1e-3, 100.0),
    )

    def _step(ctx):
        return HDPRuleUpdate(
            dH=jnp.full_like(ctx.H, dH_val),
            d_theta={"edge_weight": jnp.full_like(ctx.w, dw_val)},
        )

    _REGISTRY.pop(name, None)
    register_hdp_rule(desc, _step)


# --- H1: simulate_batch refuses unconsumed Simulation fields and preset noise ---


@pytest.mark.parametrize(
    "sim_kwargs, match",
    [
        ({"background_noise": BackgroundNoise(rate_hz=20.0, amplitude=2.0, seed=1)}, "background_noise"),
        ({"silence": {"fractions": {"E": 0.5}, "seed": 1}}, "silence"),
        ({"replace": {"fractions": {"E": 0.5}, "rate_hz": {"E": 4.0}, "seed": 1}}, "replace"),
        ({"edge_gain": {"pre": "E", "post": "E", "schedule": [1.0] * 20}}, "edge_gain"),
        ({"axial_source_mode": "i_ax_solved"}, "axial_source_mode"),
    ],
)
def test_h1_simulate_batch_refuses_unconsumed_sim_fields(sim_kwargs, match):
    model = _izh_model()
    sim = jtfne.Simulation(duration_ms=10.0, dt_ms=0.5, seed=0, **sim_kwargs)
    with pytest.raises(ValueError, match=match):
        model.simulate_batch(sim, n_seeds=2)


def test_h1_simulate_batch_refuses_preset_background_noise():
    noise = BackgroundNoise(rate_hz=20.0, amplitude=2.0, seed=1, target="all")
    model = _izh_model(
        metadata={
            "background_noise": {
                "rate_hz": noise.rate_hz,
                "amplitude": noise.amplitude,
                "seed": noise.seed,
                "target": noise.target,
            }
        }
    )
    sim = jtfne.Simulation(duration_ms=10.0, dt_ms=0.5, seed=0)
    with pytest.raises(ValueError, match="background_noise"):
        model.simulate_batch(sim, n_seeds=2)


# --- H2: simulate_batch refuses seeded hdp_initial_H / hdp_initial_w when HDP on ---


@pytest.mark.parametrize("key_name", ["hdp_initial_H", "hdp_initial_w"])
def test_h2_simulate_batch_refuses_hdp_initial_state(key_name):
    model = _izh_model()
    n = int(model.params["emitter"].n_neurons)
    n_edges = int(model.params["edge_list"].n_edges)
    val = jnp.ones((n,), dtype=jnp.float32) if key_name == "hdp_initial_H" else jnp.ones((n_edges,), dtype=jnp.float32)
    seeded = Model(
        cfg=model.cfg,
        params={**model.params, key_name: val},
        static=model.static,
    )
    sim = jtfne.Simulation(
        duration_ms=10.0,
        dt_ms=0.5,
        seed=0,
        runtime=jtfne.RuntimeConfig(enable_hdp=True, hdp_params={"hdp_rule": "synthetic_presyn_gain"}),
    )
    with pytest.raises(ValueError, match=key_name):
        seeded.simulate_batch(sim, n_seeds=2)


# --- H3: dense candidate batch returns None for incompatible models ---


def test_h3_dense_candidate_batch_returns_none_for_incompatible_models():
    base = _izh_model()
    sim_ok = jtfne.Simulation(duration_ms=10.0, dt_ms=0.5, seed=0)

    def _call(m, sim):
        return _simulate_param_dict_candidate_batch_arrays(
            m, sim, ("drive_gain",), {"drive_gain": [1.0, 1.1]}, [0, 1]
        )

    assert _call(base, sim_ok) is not None, "control dense model must be eligible"

    sim_rec = jtfne.Simulation(
        duration_ms=10.0,
        dt_ms=0.5,
        seed=0,
        runtime=jtfne.RuntimeConfig(recurrent_backend="dense", synaptic_kernel="receptor_exponential"),
    )
    assert _call(base, sim_rec) is None

    sim_ns = jtfne.Simulation(
        duration_ms=10.0,
        dt_ms=0.5,
        seed=0,
        runtime=jtfne.RuntimeConfig(recurrent_backend="dense", hdp_params={"noise_scale": 0.1}),
    )
    assert _call(base, sim_ns) is None

    cfg_order = replace(
        base.cfg,
        emitters=[{**base.cfg.emitters[0], "izhikevich_update_order": "net_m"}],
    )
    m_order = Model(cfg=cfg_order, params=base.params, static=base.static)
    assert _call(m_order, sim_ok) is None

    cfg_rule = replace(
        base.cfg,
        metadata={
            **base.cfg.metadata,
            "circuit": {"connections": [{"name": "r1", "compiled_n_edges": 3}]},
        },
    )
    m_rule = Model(cfg=cfg_rule, params=base.params, static=base.static)
    assert _call(m_rule, sim_ok) is None

    edges = base.params["edge_list"]
    delayed = replace(
        edges,
        delay_steps=jnp.ones((int(edges.n_edges),), dtype=jnp.int32),
        delay_storage="per_edge",
    )
    m_delay = Model(cfg=base.cfg, params={**base.params, "edge_list": delayed}, static=base.static)
    assert _call(m_delay, sim_ok) is None

    cfg_pose = replace(
        base.cfg,
        metadata={
            **base.cfg.metadata,
            "tensor_pose": {"poses": {"V1": {"plane": "xz"}}},
        },
    )
    m_pose = Model(cfg=cfg_pose, params=base.params, static=base.static)
    assert _call(m_pose, sim_ok) is None


# --- H4: _silence_masks keyed by (mode, dtype, labels) ---


def test_h4_silence_masks_keyed_by_mode_dtype_and_labels():
    model = _izh_model(n=10)
    em = model.params["emitter"]
    sim_e = jtfne.Simulation(duration_ms=5.0, dt_ms=0.5, seed=0, ablation="E_silence")
    model.simulate(sim_e)
    jdtype_key = str(sim_e.resolved_runtime.jnp_compute_dtype)
    keys = list(model._silence_masks.keys())
    assert keys == [("E_silence", jdtype_key, tuple(em.labels))]

    # Mutate labels via a fresh wrapper sharing _silence_masks to prove no stale mask reuse.
    flipped = tuple("I" if lbl.startswith("E") else "E" for lbl in em.labels)
    em_flipped = replace(em, labels=flipped)
    m_flipped = Model(cfg=model.cfg, params={**model.params, "emitter": em_flipped}, static=model.static)
    object.__setattr__(m_flipped, "_silence_masks", model._silence_masks)
    m_flipped.simulate(sim_e)
    k1 = ("E_silence", jdtype_key, tuple(em.labels))
    k2 = ("E_silence", jdtype_key, flipped)
    assert k1 in model._silence_masks and k2 in model._silence_masks
    np.testing.assert_array_equal(
        np.asarray(model._silence_masks[k1]),
        1.0 - np.asarray(model._silence_masks[k2]),
    )


# --- H5: _SHARED_COMPILED_CACHE includes registered rule identity at all 4 sites ---


def test_h5_shared_compiled_cache_distinguishes_reregistered_rule():
    rule_name = "_temp_reregister_test_rule"
    _clear_shared_compiled_cache()
    try:
        izh = _izh_model(n=12, duration_ms=10.0)
        lif = _lif_model(duration_ms=10.0)
        rt = jtfne.RuntimeConfig(
            jit=True,
            recurrent_backend="edge_list",
            enable_hdp=True,
            hdp_params={"hdp_rule": rule_name},
        )
        sim_izh = jtfne.Simulation(duration_ms=10.0, dt_ms=0.5, seed=0, runtime=rt)
        sim_lif = jtfne.Simulation(duration_ms=10.0, dt_ms=0.5, seed=0, runtime=rt)

        _register_temp_const_rule(rule_name, dH_val=0.0, dw_val=0.0)
        izh_sig_a = izh.simulate(sim_izh)
        izh_h_a = np.asarray(izh._last_hdp_diag["H_final"]).copy()
        izh_bat_a = np.asarray(izh.simulate_batch(sim_izh, n_seeds=2)["V_m"]).copy()
        lif_sig_a = lif.simulate(sim_lif)
        lif_h_a = np.asarray(lif._last_hdp_diag["H_final"]).copy()
        lif_bat_a = np.asarray(simulate_lif_seed_batch(lif, sim_lif, [1, 2])["H_final"]).copy()
        assert np.allclose(izh_h_a, 1.0, atol=1e-5)
        assert np.allclose(lif_h_a, 1.0, atol=1e-5)
        assert np.allclose(lif_bat_a, 1.0, atol=1e-5)

        _register_temp_const_rule(rule_name, dH_val=50.0, dw_val=50.0)
        izh.simulate(sim_izh)
        izh_h_b = np.asarray(izh._last_hdp_diag["H_final"]).copy()
        izh_bat_b = np.asarray(izh.simulate_batch(sim_izh, n_seeds=2)["V_m"]).copy()
        lif_sig_b = lif.simulate(sim_lif)
        lif_h_b = np.asarray(lif._last_hdp_diag["H_final"]).copy()
        lif_bat_b = np.asarray(simulate_lif_seed_batch(lif, sim_lif, [1, 2])["H_final"]).copy()

        assert not np.allclose(izh_h_b, izh_h_a), "simulate_hdp reused stale rule closure"
        assert not np.allclose(lif_h_b, lif_h_a), "simulate_lif reused stale rule closure"
        assert not np.allclose(lif_bat_b, lif_bat_a), "simulate_lif_seed_batch reused stale rule closure"
        assert not np.allclose(izh_bat_b, izh_bat_a), "simulate_batch reused stale rule closure"
        assert izh_sig_a.V_m.shape == (20, 12) and lif_sig_a.V_m.shape == (20, 8) and lif_sig_b.V_m.shape == (20, 8)
    finally:
        _REGISTRY.pop(rule_name, None)
        _clear_shared_compiled_cache()


# --- M6: simulate_batch checks registered rule before normalize_hdp_params_boundary ---


def test_m6_simulate_batch_checks_registered_rule_before_normalize(monkeypatch):
    import jaxfne._hdp_registrable_kernel as rk

    rule_name = "_temp_m6_test_rule"
    seen_rules: list[str] = []
    orig_reg_kernel = rk.simulate_edge_recurrent_izhikevich_hdp_registered

    def _spy_reg_kernel(*args, **kwargs):
        seen_rules.append(str(kwargs.get("hdp_rule")))
        return orig_reg_kernel(*args, **kwargs)

    monkeypatch.setattr(rk, "simulate_edge_recurrent_izhikevich_hdp_registered", _spy_reg_kernel)
    try:
        _register_temp_const_rule(rule_name, dH_val=20.0, dw_val=20.0)
        model = _izh_model(n=12, duration_ms=10.0)
        sim = jtfne.Simulation(
            duration_ms=10.0,
            dt_ms=0.5,
            seed=0,
            runtime=jtfne.RuntimeConfig(
                jit=False,
                recurrent_backend="edge_list",
                enable_hdp=True,
                hdp_params={
                    "hdp_rule": rule_name,
                    "h_state_locality": "population",
                },
            ),
        )
        out = model.simulate_batch(sim, n_seeds=2)
        assert out["V_m"].shape == (2, 20, 12)
        assert seen_rules == [rule_name, rule_name]
    finally:
        _REGISTRY.pop(rule_name, None)


# --- M7: HH and homeostatic_ei runtime refusals, backend check, device scope ---


@pytest.mark.parametrize(
    "rt_kw, match",
    [
        ({"hdp_params": {**jtfne.RuntimeConfig().hdp_params, "alpha": 0.1}}, "hdp_params"),
        ({"enable_homeostasis": True}, "enable_homeostasis"),
        ({"synaptic_kernel": "receptor_exponential"}, "synaptic_kernel"),
        ({"vmap": True}, "vmap"),
        ({"recurrent_backend": "dense"}, "recurrent_backend"),
    ],
)
def test_m7_hh_refuses_unconsumed_runtime_fields(rt_kw, match):
    model = _hh_model()
    sim = jtfne.Simulation(duration_ms=5.0, dt_ms=0.1, seed=0, runtime=jtfne.RuntimeConfig(**rt_kw))
    with pytest.raises(ValueError, match=match):
        model.simulate(sim)


@pytest.mark.parametrize(
    "rt_kw, match",
    [
        ({"hdp_params": {**jtfne.RuntimeConfig().hdp_params, "alpha": 0.1}}, "hdp_params"),
        ({"enable_homeostasis": True}, "enable_homeostasis"),
        ({"synaptic_kernel": "receptor_exponential"}, "synaptic_kernel"),
        ({"vmap": True}, "vmap"),
        ({"recurrent_backend": "edge_list"}, "recurrent_backend"),
    ],
)
def test_m7_homeostatic_ei_refuses_unconsumed_runtime_fields(rt_kw, match):
    model = _homeostatic_ei_model()
    sim = jtfne.Simulation(duration_ms=10.0, dt_ms=0.5, seed=0, runtime=jtfne.RuntimeConfig(**rt_kw))
    with pytest.raises(ValueError, match=match):
        model.simulate(sim)


def test_m7_hh_calls_require_backend_available(monkeypatch):
    import jaxfne._model_simulate as mod

    seen: list[str] = []
    orig = mod._require_backend_available

    def _spy(backend):
        seen.append(str(backend))
        return orig(backend)

    monkeypatch.setattr(mod, "_require_backend_available", _spy)
    model = _hh_model()
    model.simulate(jtfne.Simulation(duration_ms=2.0, dt_ms=0.1, seed=0))
    assert seen, "HH simulate() must call _require_backend_available"


def test_m7_hh_and_homeostatic_ei_use_device_scope(monkeypatch):
    import contextlib
    import jaxfne._model_simulate as mod

    scopes: list[str] = []

    @contextlib.contextmanager
    def _spy_scope(backend):
        scopes.append(str(backend))
        yield

    monkeypatch.setattr(mod, "_device_scope", _spy_scope)
    _hh_model().simulate(jtfne.Simulation(duration_ms=2.0, dt_ms=0.1, seed=0))
    _homeostatic_ei_model().simulate(jtfne.Simulation(duration_ms=5.0, dt_ms=0.5, seed=0))
    assert len(scopes) == 2


# --- M8: candidate batch rejects bool/nonfinite and uses compute dtype ---


@pytest.mark.parametrize("bad", [[True, False], [np.bool_(True), np.bool_(False)], [1.0, float("nan")], [1.0, float("inf")]])
def test_m8_candidate_batch_rejects_bool_and_nonfinite(bad):
    izh = _izh_model(n=12)
    lif = _lif_model()
    sim = jtfne.Simulation(duration_ms=5.0, dt_ms=0.5, seed=0)
    assert _simulate_param_dict_candidate_batch_arrays(izh, sim, ("drive_gain",), {"drive_gain": bad}, [0, 1]) is None
    assert _simulate_param_dict_candidate_batch_arrays(lif, sim, ("drive_gain",), {"drive_gain": bad}, [0, 1]) is None


def test_m8_izh_candidate_batch_uses_compute_dtype(monkeypatch):
    import jaxfne._model_simulate as mod

    base = _izh_model(n=12)
    em = base.params["emitter"]
    izh = Model(
        cfg=base.cfg,
        params={**base.params, "emitter": replace(em, v0=em.v0.astype(jnp.bfloat16))},
        static=base.static,
    )
    sim = jtfne.Simulation(duration_ms=5.0, dt_ms=0.5, seed=0)
    seen: list[object] = []
    orig_asarray = mod.jnp.asarray

    def _spy_asarray(x, dtype=None, *args, **kwargs):
        if isinstance(x, np.ndarray) and x.shape == (2, 1):
            seen.append(jnp.dtype(dtype))
        return orig_asarray(x, dtype=dtype, *args, **kwargs)

    monkeypatch.setattr(mod.jnp, "asarray", _spy_asarray)
    out = _simulate_param_dict_candidate_batch_arrays(
        izh, sim, ("drive_gain",), {"drive_gain": [1.0, 1.1]}, [0, 1]
    )
    assert out is not None
    assert seen == [jnp.dtype(sim.resolved_runtime.jnp_compute_dtype)]


# --- M9: simulate_adex_seed_batch refuses unconsumed Simulation fields & checks backend ---


def test_m9_adex_seed_batch_refuses_axial_source_mode():
    model = _adex_model()
    sim = jtfne.Simulation(
        duration_ms=5.0,
        dt_ms=0.1,
        seed=0,
        runtime=jtfne.RuntimeConfig(recurrent_backend="edge_list"),
        axial_source_mode="i_ax_solved",
    )
    with pytest.raises(ValueError, match="axial_source_mode"):
        simulate_adex_seed_batch(model, sim, [1, 2])


def test_m9_adex_seed_batch_allows_record_flags_false_and_omits_outputs():
    model = _adex_model()
    sim = jtfne.Simulation(
        duration_ms=5.0,
        dt_ms=0.1,
        seed=0,
        runtime=jtfne.RuntimeConfig(recurrent_backend="edge_list"),
        record_fields=False,
        record_sources=False,
    )
    out = simulate_adex_seed_batch(model, sim, [1, 2])
    assert "field" not in out
    assert "sources" not in out
    assert set(out.keys()) == {"spikes", "V_m", "final", "metadata"}


def test_m9_adex_seed_batch_calls_require_backend_available(monkeypatch):
    import jaxfne._model_simulate as mod

    seen: list[str] = []
    orig = mod._require_backend_available

    def _spy(backend):
        seen.append(str(backend))
        return orig(backend)

    monkeypatch.setattr(mod, "_require_backend_available", _spy)
    model = _adex_model()
    sim = jtfne.Simulation(
        duration_ms=5.0,
        dt_ms=0.1,
        seed=0,
        runtime=jtfne.RuntimeConfig(recurrent_backend="edge_list", dtype="bfloat16"),
    )
    out = simulate_adex_seed_batch(model, sim, [1, 2])
    assert seen, "simulate_adex_seed_batch must call _require_backend_available"
    assert out["V_m"].dtype == jnp.bfloat16


# --- M10: _forced_key dtype and simulate_batch emitter_labels in shared_key ---


def test_m10_shared_keys_include_forced_dtype_and_emitter_labels():
    _clear_shared_compiled_cache()
    izh = _izh_model(n=12, duration_ms=10.0)
    rt_batch = jtfne.RuntimeConfig(jit=True, vmap=True, recurrent_backend="edge_list")
    sim_batch = jtfne.Simulation(duration_ms=10.0, dt_ms=0.5, seed=0, runtime=rt_batch)
    izh.simulate_batch(sim_batch, n_seeds=2)
    batch_keys = [k for k in _SHARED_COMPILED_CACHE if isinstance(k, tuple) and k and k[0] == "simulate_batch"]
    assert batch_keys
    assert any(
        isinstance(item, tuple) and len(item) == 2 and item[0] == "emitter_labels"
        for item in batch_keys[0]
    )

    _clear_shared_compiled_cache()
    rt_hdp = jtfne.RuntimeConfig(
        jit=True,
        recurrent_backend="edge_list",
        enable_hdp=True,
        hdp_params={"hdp_rule": "synthetic_presyn_gain"},
    )
    sti = jtfne.SpikeTrainInput(
        spike_times={0: [1.0], 1: [2.0]},
        n_neurons=12,
    )
    sim_hdp = jtfne.Simulation(duration_ms=10.0, dt_ms=0.5, seed=0, runtime=rt_hdp)
    izh.simulate(sim_hdp, paradigm=sti)
    hdp_keys = [k for k in _SHARED_COMPILED_CACHE if isinstance(k, tuple) and k and k[0] == "simulate_hdp"]
    assert hdp_keys
    forced_entry = [
        item for item in hdp_keys[0]
        if isinstance(item, tuple) and item and item[0] == "forced_spikes"
    ]
    assert forced_entry and len(forced_entry[0]) == 3


# --- M11: rate device scope, direct poisson array, and target receipt ---


def test_m11_rate_device_scope_direct_poisson_and_target_receipt(monkeypatch):
    import contextlib
    import jaxfne._model_simulate as mod
    import jaxfne.emitters_rate as er

    scopes: list[str] = []
    seen_poisson: list[np.ndarray | None] = []
    orig_kernel = er.simulate_rate_edge

    @contextlib.contextmanager
    def _spy_scope(backend):
        scopes.append(str(backend))
        yield

    def _spy_kernel(*args, **kwargs):
        seen_poisson.append(kwargs.get("poisson"))
        return orig_kernel(*args, **kwargs)

    monkeypatch.setattr(mod, "_device_scope", _spy_scope)
    monkeypatch.setattr(er, "simulate_rate_edge", _spy_kernel)

    model = _rate_model()
    sim = jtfne.Simulation(
        duration_ms=10.0,
        dt_ms=0.5,
        seed=0,
        poisson_drive={"rate_hz": 50.0, "amplitude": 0.3, "target": "all", "seed": 7},
    )
    sig = model.simulate(sim)
    assert scopes == ["auto"]
    assert seen_poisson and seen_poisson[0] is not None
    assert seen_poisson[0].dtype == np.float64
    assert sig.metadata["poisson_drive"]["target"] == "all"

    sim_no_target = jtfne.Simulation(
        duration_ms=10.0,
        dt_ms=0.5,
        seed=0,
        poisson_drive={"rate_hz": 50.0, "amplitude": 0.3, "seed": 7},
    )
    sig_no_target = model.simulate(sim_no_target)
    assert "target" not in sig_no_target.metadata["poisson_drive"]

    sim_plain = jtfne.Simulation(duration_ms=10.0, dt_ms=0.5, seed=0)
    sig_plain = model.simulate(sim_plain)
    assert seen_poisson[-1] is None
    assert "poisson_drive" not in sig_plain.metadata


# --- LOW guards ---


def test_low_simulate_lif_validates_continuation_before_poisson_drive(monkeypatch):
    import jaxfne._model_simulate as mod

    lif = _lif_model()
    sim = jtfne.Simulation(
        duration_ms=5.0,
        dt_ms=0.5,
        seed=0,
        poisson_drive={"rate_hz": 50.0, "amplitude": 1.0},
    )
    _, state = lif.simulate(sim, return_state=True)
    bad_state = state._replace(dt_ms=99.0)
    called: list[bool] = []
    orig = mod._lif_poisson_drive

    def _spy(*args, **kwargs):
        called.append(True)
        return orig(*args, **kwargs)

    monkeypatch.setattr(mod, "_lif_poisson_drive", _spy)
    with pytest.raises(ValueError, match="dt_ms"):
        lif.simulate(sim, continuation=bad_state)
    assert not called


@pytest.mark.parametrize("bad_n", [0, -2, True, False, 1.5])
def test_low_simulate_batch_validates_n_seeds(bad_n):
    model = _izh_model()
    sim = jtfne.Simulation(duration_ms=5.0, dt_ms=0.5, seed=0)
    with pytest.raises(ValueError, match="n_seeds"):
        model.simulate_batch(sim, n_seeds=bad_n)


def test_low_shuffled_timing_mentions_background_noise():
    model = _izh_model()
    sim = jtfne.Simulation(duration_ms=5.0, dt_ms=0.5, seed=0, ablation="shuffled_timing")
    with pytest.raises(ValueError, match="background_noise"):
        model.simulate(sim)


@pytest.mark.parametrize(
    "key",
    ["tau_r_s", "tau_H_E_s", "tau_H_I_s", "K_H", "g_H", "k_L", "k_H", "beta_softplus", "r_L", "r_H"],
)
def test_low_hdp_kernel_kwargs_rejects_bool_floats(key):
    with pytest.raises(ValueError, match=key):
        _hdp_kernel_kwargs({key: True})
    with pytest.raises(ValueError, match=key):
        _hdp_kernel_kwargs({key: np.bool_(False)})
