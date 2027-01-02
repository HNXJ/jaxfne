"""Tests of model guards, merged from 6 files; each part starts with its old file name."""
from __future__ import annotations

import json
from dataclasses import replace
from fractions import Fraction
from types import MappingProxyType

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jtfne
import jaxfne.multiscale as jms
from jaxfne import _pipeline, streaming
from jaxfne import neuronal_tensor as nt
from jaxfne._model import EdgeParameterSpec, Model, edge_parameter, stimulus_schedule
from jaxfne._model_simulate import (
    _SHARED_COMPILED_CACHE,
    _clear_shared_compiled_cache,
    _hdp_kernel_kwargs,
    _simulate_param_dict_candidate_batch_arrays,
    simulate_adex_seed_batch,
    simulate_lif_seed_batch,
)
from jaxfne._noise_blocks import NoiseChain, chain_noise
from jaxfne.emitters import EdgeList
from jaxfne.hdp_rule import (
    _REGISTRY,
    HDPRuleDescriptor,
    HDPRuleUpdate,
    register_hdp_rule,
)
from jaxfne.inputs import (
    XSource,
    baseline_drive_entries,
    compile_poisson_sources,
    compile_poisson_sources_from_signals_metadata,
    xsource_to_dict,
)
from jaxfne.neuronal_tensor import BackgroundNoise, make_minimal_ei_tensor

# --- model_guards ---
# Regression tests for guards and edge cases in ``jaxfne._model``.


def _small_model(n: int = 4) -> Model:
    cfg = (
        jtfne.configuration()
        .network(n=n, cell_types={"E": 0.5, "PV": 0.5})
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann")
        .probe(name="probe", modes=["spikes", "V_m"])
    )
    return jtfne.construct(cfg)


# ---------------------------------------------------------------------------
# EdgeParameterSpec / edge_parameter validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad_bounds",
    [
        "12",
        b"12",
        bytearray(b"12"),
        5,
        (1.0,),
        (1.0, 2.0, 3.0),
        (1.0, 10**400),
        (10**400, 10**400 + 1),
        (True, 2.0),
        (1.0, False),
        (np.bool_(True), 2.0),
        (np.array(True), 2.0),
        (jnp.bool_(True), 2.0),
        [True, 2.0],
        ([True, 1.0], 2.0),
        (1 + 2j, 2.0),
        (np.array(1 + 2j), 2.0),
        (b"12", 2.0),
        (bytearray(b"12"), 2.0),
        ("1", 2.0),
        (np.array([1.0]), 2.0),
        (np.str_("1.0"), 2.0),
        (np.array("1.0"), 2.0),
        (np.bytes_(b"1.0"), 2.0),
        (np.array(b"1.0"), 2.0),
        (np.array(True, dtype=object), 2.0),
        (np.array("1.0", dtype=object), 2.0),
    ],
)
def test_edge_parameter_spec_rejects_bad_bounds(bad_bounds):
    with pytest.raises(ValueError, match="EdgeParameterSpec.bounds"):
        EdgeParameterSpec(edge_indices=(0,), bounds=bad_bounds)  # type: ignore[arg-type]


@pytest.mark.parametrize("field_name", ["edge_indices", "receptor_indices"])
@pytest.mark.parametrize(
    "bad_indices",
    [
        "12",
        b"12",
        bytearray(b"12"),
        [10**400],
        [True],
        [np.bool_(True)],
        [np.array(True)],
        [jnp.bool_(True)],
        [True, 1.0],
        [True, 1],
        [1 + 2j],
        [np.array(1 + 2j)],
        [b"12"],
        [bytearray(b"12")],
        ["1"],
        [-1],
        [1.5],
        [1.0],
        [np.array([1])],
        np.array(True),
        jnp.bool_(True),
    ],
)
def test_edge_parameter_spec_and_helper_reject_bad_indices(field_name, bad_indices):
    kwargs = {field_name: bad_indices, "bounds": (0.1, 2.0)}
    with pytest.raises(ValueError, match=f"EdgeParameterSpec.{field_name}"):
        EdgeParameterSpec(**kwargs)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=f"EdgeParameterSpec.{field_name}"):
        edge_parameter(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"edge_indices": ()},
        {"receptor_indices": ()},
        {"edge_indices": (), "receptor_indices": ()},
    ],
)
def test_edge_parameter_spec_rejects_empty_only_indices(kwargs):
    with pytest.raises(ValueError, match="requires a pre/post selector"):
        EdgeParameterSpec(**kwargs)


def test_edge_parameter_spec_accepts_valid_generators_and_int_scalars():
    spec = EdgeParameterSpec(
        edge_indices=(np.int32(0), jnp.int32(1)),
        bounds=(x for x in (0.5, 2.0)),  # type: ignore[arg-type]
    )
    assert spec.edge_indices == (0, 1)
    assert spec.bounds == (0.5, 2.0)


# ---------------------------------------------------------------------------
# stimulus_schedule layer_labels validation
# ---------------------------------------------------------------------------
def test_stimulus_schedule_rejects_mismatched_layer_labels():
    ev = jtfne.ParadigmEvent(
        label="pulse",
        onset_ms=5.0,
        duration_ms=10.0,
        stimulus="flash",
        metadata={"target_layer": "L4"},
    )
    with pytest.raises(ValueError, match="layer_labels"):
        stimulus_schedule([ev], n_neurons=4, layer_labels=["L2/3", "L4"])
    with pytest.raises(ValueError, match="layer_labels"):
        stimulus_schedule([], n_neurons=4, layer_labels=["L2/3", "L4"])


def test_stimulus_schedule_materializes_generator_layer_labels():
    events = [
        jtfne.ParadigmEvent(
            label="p1",
            onset_ms=5.0,
            duration_ms=10.0,
            stimulus="flash",
            metadata={"target_layer": "L4"},
        ),
        jtfne.ParadigmEvent(
            label="p2",
            onset_ms=20.0,
            duration_ms=10.0,
            stimulus="flash",
            metadata={"target_layer": "L2/3"},
        ),
    ]
    sched = stimulus_schedule(
        events, n_neurons=4, layer_labels=(lab for lab in ["L2/3", "L4", "L4", "L5"])
    )
    assert sched.events[0]["target_indices"] == [1, 2]
    assert sched.events[1]["target_indices"] == [0]


# ---------------------------------------------------------------------------
# connectivity_summary / compile_connections guards
# ---------------------------------------------------------------------------
def test_connectivity_summary_and_compile_connections_allow_explicit_none():
    base = _small_model(4)
    cfg = replace(base.cfg, metadata={**base.cfg.metadata, "circuit": {"connections": None, "mechanisms": None}})
    model = replace(base, cfg=cfg)
    summary = model.connectivity_summary()
    assert summary["rules"] == []
    compiled = model.compile_connections(seed=0)
    assert int(compiled.edge_pre.shape[0]) == 0


def test_connectivity_summary_rejects_negative_post():
    base = _small_model(4)
    el = base.params["edge_list"]
    bad_el = replace(
        el,
        pre=jnp.asarray([0, 1], dtype=jnp.int32),
        post=jnp.asarray([-1, 0], dtype=jnp.int32),
        weight=jnp.asarray([0.1, 0.1], dtype=jnp.float32),
        receptor_index=jnp.asarray([0, 0], dtype=jnp.int32),
        tau_ms=jnp.asarray([5.0, 5.0], dtype=jnp.float32),
        delay_steps=jnp.asarray([0, 0], dtype=jnp.int32),
        tau_storage="per_edge",
        delay_storage="per_edge",
        receptor_index_storage="per_edge_int32",
        weight_storage="per_edge",
        weight_magnitude=None,
        mechanism_weight_magnitude_table=None,
    )
    bad_model = replace(base, params={**base.params, "edge_list": bad_el})
    with pytest.raises(ValueError, match="EdgeList.post contains negative"):
        bad_model.connectivity_summary()


# ---------------------------------------------------------------------------
# checkpoint / restore guards
# ---------------------------------------------------------------------------
def test_checkpoint_json_failure_leaves_no_orphan_npz(tmp_path, monkeypatch):
    import jaxfne._model as model_mod

    model = _small_model(4)
    monkeypatch.setattr(model_mod, "json_safe", lambda x: x)
    bad_model = replace(model, static={**model.static, "bad": float("nan")})
    path = tmp_path / "orphan_check"
    with pytest.raises(ValueError):
        bad_model.checkpoint(str(path))
    assert not path.with_suffix(".npz").exists()
    assert not path.with_suffix(".json").exists()


def test_restore_json_fallback_preserves_len1_weight_magnitude_shape(tmp_path):
    base = _small_model(4)
    el = replace(
        base.params["edge_list"],
        weight_magnitude=jnp.asarray([0.04], dtype=jnp.float32),
    )
    model = replace(base, params={**base.params, "edge_list": el})
    path = tmp_path / "ck_len1_fallback"
    model.checkpoint(str(path))

    npz_path = path.with_suffix(".npz")
    with np.load(str(npz_path)) as z:
        keep = {k: z[k] for k in z.files if k != "edge_weight_magnitude"}
    np.savez(str(npz_path), **keep)

    fresh_cfg = replace(base.cfg, metadata={})
    restored = Model.restore(str(path), fresh_cfg)
    assert restored.params["edge_list"].weight_magnitude.shape == (1,)
    assert fresh_cfg.metadata == {}
    assert "not mutated" in (Model.restore.__doc__ or "")
    assert "dataclasses.replace" in (Model.restore.__doc__ or "")
    assert "overwritten in place" not in (Model.restore.__doc__ or "")

    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert isinstance(meta["edge_weight_magnitude"], float)


# ---------------------------------------------------------------------------
# Model.x_sources guards
# ---------------------------------------------------------------------------
def test_x_sources_handles_scalar_drive_and_single_use_metadata_iter():
    base = _small_model(4)
    scalar_em = replace(
        base.params["emitter"],
        drive=jnp.asarray(2.5, dtype=jnp.float32),
        labels=("E",),
        layer_labels=("L4",),
    )
    m_drive = replace(
        base,
        params={**base.params, "emitter": scalar_em},
        static={
            k: v
            for k, v in base.static.items()
            if k not in ("neuron_metadata", "adex", "adex2comp")
        },
    )
    srcs = m_drive.x_sources
    assert len(srcs) == 1
    assert srcs[0].value == pytest.approx(2.5)
    assert srcs[0].unit == "native_current"

    m_adex = replace(
        base,
        static={
            **base.static,
            "adex": {"triple_drive_pA": np.asarray(12.0, dtype=float)},
            "neuron_metadata": iter(
                [{"area": "V1", "layer": "L4", "cell_type": "E"}]
            ),
        },
    )
    adex_srcs = m_adex.x_sources
    assert len(adex_srcs) == 1
    assert adex_srcs[0].targets == ("V1", "L4", "E")
    assert adex_srcs[0].value == pytest.approx(12.0)
    assert adex_srcs[0].unit == "pA"


# --- model_simulate_guards ---
# Regression guards for Model.simulate, batch, and candidate-batch dispatch.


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


# --- multiscale_guards ---
# Guard and numerical-stability tests for ``jaxfne.multiscale``.


def test_hdp_rule_to_subsystem_node_per_neuron_aux_shape_and_slicing():
    """Per-neuron multi-coord rules allocate expected_aux_shape and slice aux[..., idx]."""
    from jaxfne.hdp_rule import expected_aux_shape, get_hdp_rule

    rule_name = jms.register_ion_nernst_hdp_rule().name
    desc, _ = get_hdp_rule(rule_name)
    n_neurons = 3
    node = jms.hdp_rule_to_subsystem_node("ion_k", rule_name, dt_ms=1.0, n_neurons=n_neurons)

    want_shape = expected_aux_shape(desc, n_neurons=n_neurons, n_edges=1)
    assert node.init_state["aux"].shape == want_shape == (n_neurons, 2)

    spikes = jnp.array([[1.0, 0.0, 0.0]], dtype=node.init_state["H"].dtype)
    st_end, hist = jms.simulate_coupled_system(
        [node],
        [],
        {"ion_k": {"delta_k_mM": 0.25, "gain_bias_per_mV": 0.1}},
        {"ion_k": {"spikes": spikes}},
        1,
        1.0,
        strict_units=False,
    )
    assert hist["ion_k"]["k_out_mM"].shape == (1, n_neurons)
    assert hist["ion_k"]["prev_bias"].shape == (1, n_neurons)
    np.testing.assert_allclose(hist["ion_k"]["k_out_mM"][0], st_end["ion_k"]["aux"][:, 0])
    np.testing.assert_allclose(hist["ion_k"]["prev_bias"][0], st_end["ion_k"]["aux"][:, 1])
    assert float(hist["ion_k"]["k_out_mM"][0, 0]) > float(hist["ion_k"]["k_out_mM"][0, 1])


def test_hdp_rule_to_subsystem_node_single_coord_per_neuron_aux():
    """Single-coord per-neuron rules expose the full (n_neurons,) aux array instead of aux[0]."""
    from jaxfne.hdp_rule import (
        HDPRuleContext,
        HDPRuleDescriptor,
        HDPRuleUpdate,
        is_registered_hdp_rule,
        register_hdp_rule,
    )

    name = "test_single_coord_per_neuron_aux"
    if not is_registered_hdp_rule(name):
        def _step(ctx: HDPRuleContext) -> HDPRuleUpdate:
            return HDPRuleUpdate(dH=jnp.zeros_like(ctx.H), j_aux=ctx.spikes)

        register_hdp_rule(
            HDPRuleDescriptor(
                name=name,
                h_coords=("H",),
                theta_targets=(),
                aux_coords=("trace",),
                aux_layout="per_neuron",
                scope="node",
                b_bounds=(-float("inf"), float("inf")),
                default_params={},
            ),
            _step,
        )

    n_neurons = 4
    node = jms.hdp_rule_to_subsystem_node("single_aux", name, dt_ms=1.0, n_neurons=n_neurons)
    assert node.init_state["aux"].shape == (n_neurons,)

    spikes = jnp.array([[0.0, 2.0, 0.0, 5.0]], dtype=node.init_state["H"].dtype)
    _, hist = jms.simulate_coupled_system(
        [node], [], {}, {"single_aux": {"spikes": spikes}}, 1, 1.0, strict_units=False
    )
    assert hist["single_aux"]["trace"].shape == (1, n_neurons)
    np.testing.assert_allclose(hist["single_aux"]["trace"][0], spikes[0])


def test_simulate_coupled_system_zero_steps_and_missing_coupled_ext_key():
    """n_macro_steps=0 returns empty history without OOB indexing; coupled dst_key probes cleanly."""
    src = jms.SubsystemNode(
        "src",
        lambda s, inp, dt, p: (s + inp["u"], {"o": s + inp["u"]}),
        dt_ms=1.0,
        init_state=jnp.array(0.0, dtype=jnp.float32),
        output_units={"o": "arb"},
        input_units={"u": "arb"},
    )
    dst = jms.SubsystemNode(
        "dst",
        lambda s, inp, dt, p: (s + inp["in"], {"y": inp["in"]}),
        dt_ms=1.0,
        init_state=jnp.array(0.0, dtype=jnp.float32),
        output_units={"y": "arb"},
        input_units={"in": "arb"},
    )
    edge = jms.CouplingEdge("src", "dst", "o", "in", lambda x, p: x, delay_steps=0, units_src="arb", units_dst="arb")

    # Zero-step simulation with zero-length external input
    st0, h0 = jms.simulate_coupled_system(
        [src, dst], [edge], {}, {"src": {"u": jnp.zeros((0,), dtype=jnp.float32)}}, 0, 1.0
    )
    assert h0["src"]["o"].shape == (0,)
    assert h0["dst"]["y"].shape == (0,)
    assert float(st0["src"]) == 0.0

    # Non-zero simulation where dst's coupled key "in" is absent from external_inputs
    u = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32)
    _, h = jms.simulate_coupled_system([src, dst], [edge], {}, {"src": {"u": u}}, 3, 1.0)
    np.testing.assert_allclose(h["dst"]["y"], jnp.array([1.0, 3.0, 6.0], dtype=jnp.float32))


def test_hill_regularized_extreme_concentration_over_eps_no_nan():
    """Regularized Hill value and derivatives stay finite when c_e / c_eps overflows float32."""
    c_e = jnp.asarray(1e30, dtype=jnp.float32)
    ec50 = jnp.asarray(1.0, dtype=jnp.float32)
    hill_n = jnp.asarray(2.0, dtype=jnp.float32)
    e_max = jnp.asarray(1.0, dtype=jnp.float32)

    val = jms.hill_occupancy(c_e, ec50, hill_n, e_max, grad_mode="regularized", c_eps=1e-12)
    assert jnp.isfinite(val)
    np.testing.assert_allclose(float(val), 1.0, rtol=1e-6)

    grads = jax.grad(
        lambda c, ec, n, em: jms.hill_occupancy(c, ec, n, em, grad_mode="regularized", c_eps=1e-12),
        argnums=(0, 1, 2, 3),
    )(c_e, ec50, hill_n, e_max)
    assert all(bool(jnp.isfinite(g)) for g in grads)


def test_hill_occupancy_rejects_bool_and_float32_overflow_after_cast():
    """Reject bool inputs and parameters that overflow/underflow or become non-finite in target dtype."""
    c32 = jnp.asarray(1.0, dtype=jnp.float32)
    with pytest.raises(ValueError, match="bool"):
        jms.hill_occupancy(c32, True, 1.0, 1.0)
    with pytest.raises(ValueError, match="bool"):
        jms.hill_occupancy(c32, 1.0, np.bool_(True), 1.0)
    with pytest.raises(ValueError, match="bool"):
        jms.hill_occupancy(c32, 1.0, 1.0, True)
    with pytest.raises(ValueError, match="bool"):
        jms.hill_occupancy(jnp.asarray(True), 1.0, 1.0, 1.0)

    # Finite in float64, overflows to inf in float32
    with pytest.raises(ValueError, match="ec50"):
        jms.hill_occupancy(c32, 1e40, 1.0, 1.0)
    with pytest.raises(ValueError, match="hill_n"):
        jms.hill_occupancy(c32, 1.0, 1e40, 1.0)
    with pytest.raises(ValueError, match="e_max"):
        jms.hill_occupancy(c32, 1.0, 1.0, 1e40)
    with pytest.raises(ValueError, match="e_max"):
        jms.hill_occupancy(c32, 1.0, 1.0, float("nan"))


def test_hill_occupancy_traced_list_and_mixed_bool_under_jit():
    """Traced elements inside Python lists/tuples work under jax.jit; mixed bool lists are rejected."""
    c32 = jnp.asarray([1.0, 2.0], dtype=jnp.float32)

    out = jax.jit(lambda ec: jms.hill_occupancy(c32, [ec, 1.0], 1.0, 1.0))(jnp.asarray(1.0, dtype=jnp.float32))
    np.testing.assert_allclose(out, jnp.asarray([0.5, 2.0 / 3.0], dtype=jnp.float32), rtol=1e-6)

    with pytest.raises(ValueError, match="bool"):
        jms.hill_occupancy(c32, [True, 1.0], 1.0, 1.0)
    with pytest.raises(ValueError, match="bool"):
        jax.jit(lambda ec: jms.hill_occupancy(c32, [ec, True], 1.0, 1.0))(jnp.asarray(1.0, dtype=jnp.float32))


def test_mechanisms_and_observation_promote_integer_inputs_to_float():
    """Non-floating inputs promote to default float dtype instead of truncating constants to int."""
    # nernst_potential_mV
    e_int = jms.nernst_potential_mV(140, 4, valence=1, temperature_K=310.15)
    e_flt = jms.nernst_potential_mV(140.0, 4.0, valence=1, temperature_K=310.15)
    assert jnp.issubdtype(e_int.dtype, jnp.floating)
    np.testing.assert_allclose(float(e_int), float(e_flt), rtol=1e-6)

    # step_ion_concentration
    pool = jms.IonPoolSpec(
        ion_name="K+", valence=1, c_rest_mM=3.5, c_other_mM=140.0, is_extracellular=True,
        tau_clear_ms=100.0, flux_scale_mM_per_uA_cm2_ms=0.05,
    )
    c_int, e_pool_int = jms.step_ion_concentration(jnp.asarray(4), jnp.asarray(10), 0.5, pool)
    c_flt, e_pool_flt = jms.step_ion_concentration(jnp.asarray(4.0), jnp.asarray(10.0), 0.5, pool)
    assert jnp.issubdtype(c_int.dtype, jnp.floating)
    np.testing.assert_allclose(float(c_int), float(c_flt), rtol=1e-6)
    np.testing.assert_allclose(float(e_pool_int), float(e_pool_flt), rtol=1e-6)

    # step_neurotransmitter_pool
    nt_int, r_int = jms.step_neurotransmitter_pool(jnp.asarray(0), jnp.asarray(0), jnp.asarray(1), 0.5)
    nt_flt, r_flt = jms.step_neurotransmitter_pool(jnp.asarray(0.0), jnp.asarray(0.0), jnp.asarray(1.0), 0.5)
    assert jnp.issubdtype(nt_int.dtype, jnp.floating)
    np.testing.assert_allclose(float(nt_int), float(nt_flt), rtol=1e-6)
    np.testing.assert_allclose(float(r_int), float(r_flt), rtol=1e-6)

    # simulate_voltage_clamp
    vc_int = jms.simulate_voltage_clamp([], jnp.asarray([-65, -45, -45]), 0.1)
    vc_flt = jms.simulate_voltage_clamp([], jnp.asarray([-65.0, -45.0, -45.0]), 0.1)
    assert jnp.issubdtype(vc_int["i_clamp_nA"].dtype, jnp.floating)
    assert bool(jnp.all(jnp.isfinite(vc_int["i_clamp_nA"])))
    np.testing.assert_allclose(vc_int["i_clamp_nA"], vc_flt["i_clamp_nA"], rtol=1e-6)

    # build_conductance_cell_step
    init_fn, step_fn = jms.build_conductance_cell_step((), g_axial_mS_cm2=0.5)
    st_int = init_fn(jnp.asarray(-65), {})
    assert jnp.issubdtype(st_int["v_soma_mV"].dtype, jnp.floating)
    assert jnp.issubdtype(st_int["v_dend_mV"].dtype, jnp.floating)
    st_next, obs_next = step_fn({"v_soma_mV": jnp.asarray(-65), "v_dend_mV": jnp.asarray(-60), "gates": {}}, {}, 0.1, {})
    assert jnp.issubdtype(st_next["v_soma_mV"].dtype, jnp.floating)
    assert jnp.issubdtype(obs_next["i_axial_nA"].dtype, jnp.floating)

    # conserved_dipole_sources
    dip_int = jms.conserved_dipole_sources(jnp.asarray([1, 2, 3]), 0.0005, 0.0012)
    dip_flt = jms.conserved_dipole_sources(jnp.asarray([1.0, 2.0, 3.0]), 0.0005, 0.0012)
    assert jnp.issubdtype(dip_int["dipole_Am"].dtype, jnp.floating)
    np.testing.assert_allclose(dip_int["dipole_Am"], dip_flt["dipole_Am"], rtol=1e-6)

    # laminar_csd_from_dipole
    phi_int, _, _ = jms.laminar_csd_from_dipole(
        jnp.asarray([1, 2]), dz_bin_m=1e-4, n_bins=10, idx_soma=2, idx_dend=7, column_area_m2=1e-6
    )
    phi_flt, _, _ = jms.laminar_csd_from_dipole(
        jnp.asarray([1.0, 2.0]), dz_bin_m=1e-4, n_bins=10, idx_soma=2, idx_dend=7, column_area_m2=1e-6
    )
    assert jnp.issubdtype(phi_int.dtype, jnp.floating)
    np.testing.assert_allclose(phi_int, phi_flt, rtol=1e-6)

    # population_dipole_from_psp
    pop_int = jms.population_dipole_from_psp(jnp.asarray([1, 2, 3]), 1e-9, jnp.asarray([0, 0, 1]))
    pop_flt = jms.population_dipole_from_psp(jnp.asarray([1.0, 2.0, 3.0]), 1e-9, jnp.asarray([0.0, 0.0, 1.0]))
    assert jnp.issubdtype(pop_int["dipole_Am"].dtype, jnp.floating)
    np.testing.assert_allclose(pop_int["dipole_Am"], pop_flt["dipole_Am"], rtol=1e-6)


def test_combine_multiscale_eeg_validates_shapes_and_nonempty():
    """combine_multiscale_eeg rejects empty dipoles, mismatched pos/ori counts, and bad dipole shapes."""
    pos = jnp.array([[0.0, 0.0, 0.07], [0.03, 0.0, 0.07]])
    ori = jnp.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    sens = jnp.array([[0.0, 0.0, 0.09], [0.05, 0.0, 0.075]])
    d = jnp.ones((5,))

    with pytest.raises(ValueError, match="non-empty"):
        jms.combine_multiscale_eeg([], pos[:0], ori[:0], sens, [])

    with pytest.raises(ValueError, match="positions_m"):
        jms.combine_multiscale_eeg([d, d], pos[:1], ori, sens, ["physical_dipolar", "neural_mass_dipole_proxy"])

    with pytest.raises(ValueError, match="orientations"):
        jms.combine_multiscale_eeg([d, d], pos, ori[:1], sens, ["physical_dipolar", "neural_mass_dipole_proxy"])

    with pytest.raises(ValueError, match="1-D"):
        jms.combine_multiscale_eeg([jnp.ones((5, 2))], pos[:1], ori[:1], sens, ["physical_dipolar"])

    with pytest.raises(ValueError, match="matching 1-D"):
        jms.combine_multiscale_eeg([d, jnp.ones((4,))], pos, ori, sens, ["physical_dipolar", "neural_mass_dipole_proxy"])


def test_onesided_psd_and_bandpower_rejects_non_1d():
    """onesided_psd_and_bandpower rejects 0-D and 2-D arrays."""
    with pytest.raises(ValueError, match="1-D"):
        jms.onesided_psd_and_bandpower(jnp.asarray(1.0), dt_s=0.01, f_lo_hz=1.0, f_hi_hz=10.0)
    with pytest.raises(ValueError, match="1-D"):
        jms.onesided_psd_and_bandpower(jnp.ones((10, 2)), dt_s=0.01, f_lo_hz=1.0, f_hi_hz=10.0)


def test_laminar_csd_from_dipole_validates_shape_and_dz():
    """laminar_csd_from_dipole rejects bad ndim, empty time axis, and non-positive/non-finite dz_bin_m."""
    with pytest.raises(ValueError, match="1-D or 2-D"):
        jms.laminar_csd_from_dipole(jnp.asarray(1.0), dz_bin_m=1e-4, n_bins=10, idx_soma=2, idx_dend=7)
    with pytest.raises(ValueError, match="1-D or 2-D"):
        jms.laminar_csd_from_dipole(jnp.ones((2, 3, 4)), dz_bin_m=1e-4, n_bins=10, idx_soma=2, idx_dend=7)
    with pytest.raises(ValueError, match="at least 1"):
        jms.laminar_csd_from_dipole(jnp.zeros((0,)), dz_bin_m=1e-4, n_bins=10, idx_soma=2, idx_dend=7)
    for bad_dz in (0.0, -1e-4, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="dz_bin_m"):
            jms.laminar_csd_from_dipole(
                jnp.ones((4,)), dz_bin_m=bad_dz, n_bins=10, idx_soma=2, idx_dend=7, column_area_m2=1e-6
            )


def test_laminar_csd_field_matches_negative_potential_gradient():
    """laminar_csd_from_dipole returns E = -dphi/dz (V/m), not the Poisson residual."""
    dz = 1e-4
    area = 1e-6
    sigma = 0.3
    i_ax = jnp.ones((3,), dtype=jnp.float32) * 2.0
    phi_v, field_vm, info = jms.laminar_csd_from_dipole(
        i_ax, dz_bin_m=dz, n_bins=21, idx_soma=5, idx_dend=15, sigma_S_m=sigma, column_area_m2=area
    )
    assert info["field_units"] == "V/m"
    assert field_vm.shape == phi_v.shape
    expected_e = -(2.0 * 1e-9) / (sigma * area)
    np.testing.assert_allclose(field_vm[:, 6:15], expected_e, rtol=1e-5)
    np.testing.assert_allclose(field_vm, -np.gradient(np.asarray(phi_v), dz, axis=-1), rtol=1e-5, atol=1e-9)


def test_laminar_csd_forwards_float64_and_rejects_nonfinite_earlier_step():
    """Forward float64 precision to Poisson solver and reject NaN/Inf before the last time step."""
    for bad_val in (float("nan"), float("inf")):
        i_ax = jnp.array([bad_val, 1.0], dtype=jnp.float32)
        with pytest.raises(ValueError, match="finite"):
            jms.laminar_csd_from_dipole(i_ax, dz_bin_m=1e-4, n_bins=10, idx_soma=2, idx_dend=7, column_area_m2=1e-6)

    if jax.config.read("jax_enable_x64"):
        i_ax64 = jnp.array([1.0, 2.0], dtype=jnp.float64)
        phi64, field64, info64 = jms.laminar_csd_from_dipole(
            i_ax64, dz_bin_m=1e-4, n_bins=10, idx_soma=2, idx_dend=7, column_area_m2=1e-6
        )
        assert info64["precision"] == "float64"
        assert phi64.dtype == jnp.float64
        assert field64.dtype == jnp.float64


def test_laminar_csd_guards_area_bool_indices_and_volume_overflow():
    """Reject non-finite/non-positive/bool column_area_m2, bool indices, and volume overflow/underflow."""
    i_ax = jnp.ones((4,), dtype=jnp.float32)
    for bad_area in (0.0, -1e-6, float("nan"), float("inf"), True, np.bool_(True)):
        with pytest.raises(ValueError, match="column_area_m2"):
            jms.laminar_csd_from_dipole(i_ax, dz_bin_m=1e-4, n_bins=10, idx_soma=2, idx_dend=7, column_area_m2=bad_area)

    with pytest.raises(ValueError, match="dz_bin_m"):
        jms.laminar_csd_from_dipole(i_ax, dz_bin_m=True, n_bins=10, idx_soma=2, idx_dend=7)
    with pytest.raises(ValueError, match="bool"):
        jms.laminar_csd_from_dipole(i_ax, dz_bin_m=1e-4, n_bins=10, idx_soma=False, idx_dend=7)
    with pytest.raises(ValueError, match="bool"):
        jms.laminar_csd_from_dipole(i_ax, dz_bin_m=1e-4, n_bins=10, idx_soma=2, idx_dend=True)
    with pytest.raises(ValueError, match="bool"):
        jms.laminar_csd_from_dipole(i_ax, dz_bin_m=1e-4, n_bins=10, idx_soma=2, idx_dend=np.bool_(True))

    # Overflow/underflow of column_area_m2 * dz_bin_m in float32 target dtype
    for bad_area, bad_dz in ((1e-25, 1e-25), (1e20, 1e20), (1e200, 1e200)):
        with pytest.raises(ValueError, match="column_area_m2 \\* dz_bin_m|CSD scale"):
            jms.laminar_csd_from_dipole(
                i_ax, dz_bin_m=bad_dz, n_bins=10, idx_soma=2, idx_dend=7, column_area_m2=bad_area
            )


def test_onesided_psd_guards_dt_bands_and_complex_signal():
    """Reject non-finite/non-positive/bool dt_s, invalid bands, and complex signals."""
    sig = jnp.ones((8,), dtype=jnp.float32)
    for bad_dt in (0.0, -0.01, float("nan"), float("inf"), True, np.bool_(True)):
        with pytest.raises(ValueError, match="dt_s"):
            jms.onesided_psd_and_bandpower(sig, dt_s=bad_dt, f_lo_hz=1.0, f_hi_hz=10.0)
    for lo, hi in (
        (float("nan"), 10.0),
        (1.0, float("nan")),
        (float("inf"), float("inf")),
        (-float("inf"), 10.0),
        (10.0, 5.0),
        (False, 10.0),
        (1.0, True),
    ):
        with pytest.raises(ValueError, match="f_lo_hz|f_hi_hz"):
            jms.onesided_psd_and_bandpower(sig, dt_s=0.01, f_lo_hz=lo, f_hi_hz=hi)
    with pytest.raises(ValueError, match="complex|real"):
        jms.onesided_psd_and_bandpower(np.array([1.0 + 2.0j, 3.0 - 1.0j, 0.0, 1.0]), dt_s=0.01, f_lo_hz=1.0, f_hi_hz=10.0)
    with pytest.raises(ValueError, match="complex|real"):
        jms.onesided_psd_and_bandpower(jnp.array([1.0 + 1.0j, 2.0, 3.0, 4.0]), dt_s=0.01, f_lo_hz=1.0, f_hi_hz=10.0)


def test_population_dipole_from_psp_guards_bool_and_shapes():
    """Reject bool scale/orientation, non-scalar scale, and non-1D orientation_vec."""
    psp = jnp.ones((4,), dtype=jnp.float32)
    ori = jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32)
    for bad_scale in (True, np.bool_(True), jnp.asarray(True)):
        with pytest.raises(ValueError, match="bool"):
            jms.population_dipole_from_psp(psp, bad_scale, ori)
    with pytest.raises(ValueError, match="scalar"):
        jms.population_dipole_from_psp(psp, jnp.array([1.0, 2.0], dtype=jnp.float32), ori)
    for bad_ori in (np.array([True, False, False]), [True, 0.0, 0.0]):
        with pytest.raises(ValueError, match="bool"):
            jms.population_dipole_from_psp(psp, 1e-9, bad_ori)
    for bad_ori in (1.0, np.ones((2, 3), dtype=np.float32)):
        with pytest.raises(ValueError, match="1-D"):
            jms.population_dipole_from_psp(psp, 1e-9, bad_ori)


def test_conserved_dipole_sources_guards_bool_and_nonfinite_depths():
    """Reject non-finite and bool depths, both eagerly and with traced current under jax.jit."""
    i_ax = jnp.ones((4,), dtype=jnp.float32)
    for bad_z in (float("nan"), float("inf"), -float("inf"), True, np.bool_(True), jnp.asarray(False)):
        with pytest.raises(ValueError, match="finite|bool"):
            jms.conserved_dipole_sources(i_ax, bad_z, 1e-4)
        with pytest.raises(ValueError, match="finite|bool"):
            jms.conserved_dipole_sources(i_ax, 0.0, bad_z)
    with pytest.raises(ValueError, match="finite"):
        jms.conserved_dipole_sources(i_ax, float("inf"), float("inf"))
    with pytest.raises(ValueError, match="finite"):
        jax.jit(lambda x: jms.conserved_dipole_sources(x, float("nan"), 1e-4)["dipole_Am"])(i_ax)


@pytest.mark.parametrize("param", ["dz_bin_m", "column_area_m2", "dt_s", "f_lo_hz", "f_hi_hz"])
def test_observation_scalars_reject_huge_int_as_value_error(param: str):
    """Huge Python ints (e.g. 10**400) raise ValueError, not OverflowError, on scalar float parameters."""
    huge = 10**400
    if param in ("dz_bin_m", "column_area_m2"):
        kw = dict(dz_bin_m=1e-4, n_bins=10, idx_soma=2, idx_dend=7, column_area_m2=1e-6)
        kw[param] = huge
        with pytest.raises(ValueError, match=param):
            jms.laminar_csd_from_dipole(jnp.ones((4,), dtype=jnp.float32), **kw)
    else:
        kw = dict(dt_s=0.01, f_lo_hz=1.0, f_hi_hz=10.0)
        kw[param] = huge
        with pytest.raises(ValueError, match=param):
            jms.onesided_psd_and_bandpower(jnp.ones((8,), dtype=jnp.float32), **kw)


def _dummy_channel(name: str = "ch") -> jms.ChannelSpec:
    return jms.ChannelSpec(
        name=name,
        n_gates=1,
        e_rev_mV=0.0,
        init_gates=lambda v, p: jnp.zeros(v.shape + (1,), dtype=v.dtype),
        step_gates=lambda g, v, dt, p: g,
        conductance=lambda g, v, p: jnp.zeros_like(v),
    )


def test_step_kinetic_synapse_promotes_ints_and_validates_params():
    """step_kinetic_synapse handles Python scalars/ints without truncation and validates params."""
    out_py = jms.step_kinetic_synapse(0, 0, 1, 1.5, 0.25, v_half_mV=-0.5, slope_mV=2.5)
    out_flt = jms.step_kinetic_synapse(jnp.asarray(0.0), jnp.asarray(0.0), 1.0, 1.5, 0.25, v_half_mV=-0.5, slope_mV=2.5)
    assert jnp.issubdtype(out_py.dtype, jnp.floating)
    np.testing.assert_allclose(float(out_py), float(out_flt), rtol=1e-6)

    # Negative finite slope_mV is valid (inverted activation curve)
    out_neg_slope = jms.step_kinetic_synapse(0.0, 0.0, 1.0, 1.5, 0.25, v_half_mV=-0.5, slope_mV=-2.5)
    assert bool(jnp.isfinite(out_neg_slope))

    # Zero/non-finite/bool slope and negative/non-finite/bool rates and dt
    for bad in (0.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="slope_mV|boolean"):
            jms.step_kinetic_synapse(0.1, 0.0, 0.1, 1.0, 0.2, slope_mV=bad)
    for bad in (-0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="alpha_per_ms|boolean"):
            jms.step_kinetic_synapse(0.1, 0.0, 0.1, bad, 0.2)
        with pytest.raises(ValueError, match="beta_per_ms|boolean"):
            jms.step_kinetic_synapse(0.1, 0.0, 0.1, 1.0, bad)
        with pytest.raises(ValueError, match="dt_ms|boolean"):
            jms.step_kinetic_synapse(0.1, 0.0, bad, 1.0, 0.2)

    # Fixed invalid params are rejected inside jax.jit too
    with pytest.raises(ValueError, match="slope_mV"):
        jax.jit(lambda s: jms.step_kinetic_synapse(s, 0.0, 0.1, 1.0, 0.2, slope_mV=0.0))(jnp.asarray(0.1))

    # Traced parameters work cleanly under jax.jit
    traced = jax.jit(lambda s, dt, a, b, sl: jms.step_kinetic_synapse(s, 0.0, dt, a, b, slope_mV=sl))(
        jnp.asarray(0.1), jnp.asarray(0.5), jnp.asarray(1.0), jnp.asarray(0.25), jnp.asarray(5.0)
    )
    assert bool(jnp.isfinite(traced))


def test_nernst_and_ion_pool_validation_and_jit_safety():
    """nernst_potential_mV and IonPoolSpec reject bool/non-finite/bad valence and stay JIT/tracer-safe."""
    # Fixed negative/zero/non-finite concentrations must raise under jax.jit (all-fixed and mixed)
    for bad in (-1.0, 0.0, float("nan"), float("inf"), 1e40):
        with pytest.raises(ValueError, match="c_out_mM"):
            jax.jit(lambda: jms.nernst_potential_mV(bad, 140.0, valence=1))()
        with pytest.raises(ValueError, match="c_in_mM"):
            jax.jit(lambda x: jms.nernst_potential_mV(x, bad, valence=1))(jnp.asarray(3.5))

    # Bool concentrations and temperature
    with pytest.raises(ValueError, match="bool"):
        jms.nernst_potential_mV(True, 140.0)
    with pytest.raises(ValueError, match="bool"):
        jms.nernst_potential_mV(3.5, 140.0, temperature_K=True)

    # Bad valence: bool, float, zero
    for bad_z in (True, False, np.bool_(True), 1.0, 1.5, 0):
        with pytest.raises(ValueError, match="valence"):
            jms.nernst_potential_mV(3.5, 140.0, valence=bad_z)  # type: ignore[arg-type]

    # Bad temperature_K eagerly and under jit
    for bad_t in (0.0, -10.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="temperature_K"):
            jms.nernst_potential_mV(3.5, 140.0, temperature_K=bad_t)
        with pytest.raises(ValueError, match="temperature_K"):
            jax.jit(lambda: jms.nernst_potential_mV(3.5, 140.0, temperature_K=bad_t))()

    # Traced temperature_K works under jit and grad
    t0 = jnp.asarray(310.15)
    e_jit = jax.jit(lambda t: jms.nernst_potential_mV(3.5, 140.0, temperature_K=t))(t0)
    e_eager = jms.nernst_potential_mV(3.5, 140.0, temperature_K=310.15)
    np.testing.assert_allclose(e_jit, e_eager, rtol=1e-6)
    g_t = jax.grad(lambda t: jms.nernst_potential_mV(145.0, 15.0, temperature_K=t))(t0)
    assert bool(jnp.isfinite(g_t)) and float(g_t) > 0.0

    # IonPoolSpec validation
    base = dict(
        ion_name="K+",
        valence=1,
        c_rest_mM=3.5,
        c_other_mM=140.0,
        is_extracellular=True,
        tau_clear_ms=100.0,
        flux_scale_mM_per_uA_cm2_ms=-0.05,  # negative finite flux scale is valid
    )
    assert jms.IonPoolSpec(**base).flux_scale_mM_per_uA_cm2_ms == -0.05

    for bad_z in (True, False, np.bool_(True), 1.0, 2.5, 0):
        with pytest.raises(ValueError, match="valence"):
            jms.IonPoolSpec(**{**base, "valence": bad_z})  # type: ignore[arg-type]
    for field_name in ("c_rest_mM", "c_other_mM", "c_min_mM", "tau_clear_ms", "temperature_K"):
        for bad_v in (0.0, -1.0, float("nan"), float("inf"), True):
            with pytest.raises(ValueError, match=field_name):
                jms.IonPoolSpec(**{**base, field_name: bad_v})  # type: ignore[arg-type]
    for bad_f in (float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="flux_scale"):
            jms.IonPoolSpec(**{**base, "flux_scale_mM_per_uA_cm2_ms": bad_f})  # type: ignore[arg-type]


def test_build_conductance_cell_step_validates_params_channels_and_dt():
    """build_conductance_cell_step validates scalar params, unique channel names, and step dt_ms."""
    for kw in ("c_m_uF_cm2", "c_m_d_uF_cm2", "area_cm2", "surrogate_beta"):
        for bad in (0.0, -1.0, float("nan"), float("inf"), True):
            with pytest.raises(ValueError, match=kw):
                jms.build_conductance_cell_step((), **{kw: bad})  # type: ignore[arg-type]
    for kw in ("g_leak_mS_cm2", "g_leak_d_mS_cm2", "g_axial_mS_cm2"):
        for bad in (-0.1, float("nan"), float("inf"), True):
            with pytest.raises(ValueError, match=kw):
                jms.build_conductance_cell_step((), **{kw: bad})  # type: ignore[arg-type]
    for kw in ("e_leak_mV", "e_leak_d_mV", "spike_thresh_mV"):
        for bad in (float("nan"), float("inf"), True):
            with pytest.raises(ValueError, match=kw):
                jms.build_conductance_cell_step((), **{kw: bad})  # type: ignore[arg-type]

    # Duplicate channel names rejected
    ch = _dummy_channel("dup")
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        jms.build_conductance_cell_step((ch, ch))

    # dt_ms <= 0 / non-finite / bool rejected in step_fn (eagerly and fixed under jit)
    for integrator in ("semi_implicit", "exponential_midpoint"):
        for g_ax in (0.0, 0.5):
            init_fn, step_fn = jms.build_conductance_cell_step((), g_axial_mS_cm2=g_ax, integrator=integrator)
            st = init_fn(jnp.asarray(-65.0), {})
            for bad_dt in (0.0, -0.1, float("nan"), float("inf"), True):
                with pytest.raises(ValueError, match="dt_ms"):
                    step_fn(st, {}, bad_dt, {})  # type: ignore[arg-type]
            with pytest.raises(ValueError, match="dt_ms"):
                jax.jit(lambda s: step_fn(s, {}, 0.0, {}))(st)
            st_n, obs_n = jax.jit(lambda s, dt: step_fn(s, {}, dt, {}))(st, jnp.asarray(0.1))
            assert bool(jnp.isfinite(st_n["v_soma_mV"]))
            assert bool(jnp.isfinite(obs_n["spike_rate_hz"]))


def test_simulate_voltage_clamp_validates_params_channels_and_g_clamp():
    """simulate_voltage_clamp validates scalar params, unique channels, and finite g_clamp/r_s."""
    v_cmd = jnp.asarray([-65.0, -45.0])
    for kw in ("c_m_uF_cm2", "area_cm2"):
        for bad in (0.0, -1.0, float("nan"), float("inf"), True):
            with pytest.raises(ValueError, match=kw):
                jms.simulate_voltage_clamp([], v_cmd, 0.1, **{kw: bad})  # type: ignore[arg-type]
    for bad in (0.0, -0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="dt_ms"):
            jms.simulate_voltage_clamp([], v_cmd, bad)  # type: ignore[arg-type]
    for kw in ("r_series_mohm", "g_leak_mS_cm2"):
        for bad in (-0.1, float("nan"), float("inf"), True):
            with pytest.raises(ValueError, match=kw):
                jms.simulate_voltage_clamp([], v_cmd, 0.1, **{kw: bad})  # type: ignore[arg-type]
    for bad in (float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="e_leak_mV"):
            jms.simulate_voltage_clamp([], v_cmd, 0.1, e_leak_mV=bad)  # type: ignore[arg-type]

    ch = _dummy_channel("dup_vc")
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        jms.simulate_voltage_clamp([ch, ch], v_cmd, 0.1)

    if not jax.config.read("jax_enable_x64"):
        # g_clamp overflows to inf in float32
        with pytest.raises(ValueError, match="g_clamp"):
            jms.simulate_voltage_clamp([], v_cmd, 0.1, r_series_mohm=1e-38, area_cm2=1e-4)
        # r_s underflows to 0.0 in float32 when not ideal
        with pytest.raises(ValueError, match="g_clamp|r_series_mohm"):
            jms.simulate_voltage_clamp([], v_cmd, 0.1, r_series_mohm=1e-46, area_cm2=1e-4)
        # r_s overflows to inf in float32
        with pytest.raises(ValueError, match="g_clamp|r_series_mohm"):
            jms.simulate_voltage_clamp([], v_cmd, 0.1, r_series_mohm=1e40, area_cm2=1e-4)


def test_register_ion_nernst_hdp_rule_collision_tracer_temp_and_tau_guard():
    """register_ion_nernst_hdp_rule rejects collisions, keeps temperature_K tracer-safe, and guards tau_k_ms."""
    from jaxfne.hdp_rule import (
        HDPRuleContext,
        HDPRuleDescriptor,
        HDPRuleUpdate,
        get_hdp_rule,
        is_registered_hdp_rule,
        register_hdp_rule,
    )

    desc = jms.register_ion_nernst_hdp_rule()
    # Idempotent when registering the same ion-nernst rule again
    assert jms.register_ion_nernst_hdp_rule() == desc

    # Collision with an unrelated rule name must raise
    with pytest.raises(ValueError, match="already registered"):
        jms.register_ion_nernst_hdp_rule("trace_stdp")

    # Collision with a different step_fn carrying an identical descriptor must raise
    collide_name = "test_ion_nernst_collide_same_desc"
    if not is_registered_hdp_rule(collide_name):
        fake_desc = HDPRuleDescriptor(
            name=collide_name,
            h_coords=desc.h_coords,
            theta_targets=desc.theta_targets,
            aux_coords=desc.aux_coords,
            aux_layout=desc.aux_layout,
            scope=desc.scope,
            b_bounds=desc.b_bounds,
            default_params=dict(desc.default_params),
        )
        register_hdp_rule(fake_desc, lambda ctx: HDPRuleUpdate(dH=jnp.zeros_like(ctx.H)))
    with pytest.raises(ValueError, match="already registered"):
        jms.register_ion_nernst_hdp_rule(collide_name)

    reg_desc, step_fn = get_hdp_rule(desc.name)

    def _run(temp_k, tau_k):
        n = 2
        ctx = HDPRuleContext(
            H=jnp.ones((n,)),
            aux=jnp.stack([jnp.full((n,), 3.5), jnp.zeros((n,))], axis=-1),
            v=jnp.full((n,), -65.0),
            u=jnp.zeros((n,)),
            spikes=jnp.array([1.0, 0.0]),
            prev_spikes=jnp.zeros((n,)),
            syn_state=jnp.zeros((n,)),
            w=jnp.ones((1,)),
            pre=jnp.array([0], dtype=jnp.int32),
            post=jnp.array([1], dtype=jnp.int32),
            exc_mask=jnp.array([True]),
            dt=jnp.asarray(0.5),
            n_neurons=n,
            rule_params={
                **reg_desc.default_params,
                "gain_bias_per_mV": 1.0,
                "temperature_K": temp_k,
                "tau_k_ms": tau_k,
            },
            key=jax.random.PRNGKey(0),
        )
        return step_fn(ctx).j_theta["drive_bias"][0]

    # Traced temperature_K works under jit and grad
    val = jax.jit(lambda t: _run(t, 500.0))(jnp.asarray(310.15))
    grad_t = jax.grad(lambda t: _run(t, 500.0))(jnp.asarray(310.15))
    assert bool(jnp.isfinite(val)) and float(val) > 0.0
    assert bool(jnp.isfinite(grad_t)) and float(grad_t) > 0.0

    # tau_k_ms <= 0 / non-finite / bool rejected eagerly and under jit
    for bad_tau in (0.0, -5.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="tau_k_ms"):
            _run(310.15, bad_tau)
        with pytest.raises(ValueError, match="tau_k_ms"):
            jax.jit(lambda: _run(310.15, bad_tau))()


def test_mechanisms_reject_overflow_ints_complex_and_denom_underflow():
    """Guard against huge ints (10**400), complex values, and rs*area underflow to zero."""
    huge_int = 10**400
    base = dict(
        ion_name="K+",
        valence=1,
        c_rest_mM=3.5,
        c_other_mM=140.0,
        is_extracellular=True,
        tau_clear_ms=100.0,
        flux_scale_mM_per_uA_cm2_ms=0.05,
    )

    # 1. _require_finite_scalar: huge int and complex array
    with pytest.raises(ValueError, match="c_rest_mM"):
        jms.IonPoolSpec(**{**base, "c_rest_mM": huge_int})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="c_rest_mM"):
        jms.IonPoolSpec(**{**base, "c_rest_mM": np.asarray(3.5 + 1j)})  # type: ignore[arg-type]

    # 2. _require_valence: huge int (OverflowError or non-finite z * F)
    with pytest.raises(ValueError, match="valence"):
        jms.IonPoolSpec(**{**base, "valence": huge_int})
    with pytest.raises(ValueError, match="valence"):
        jms.nernst_potential_mV(3.5, 140.0, valence=huge_int)

    # 3. _check_fixed_array & nernst_potential_mV: complex and huge int
    with pytest.raises(ValueError, match="temperature_K"):
        jms.nernst_potential_mV(3.5, 140.0, temperature_K=310.15 + 10j)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="c_out_mM"):
        jms.nernst_potential_mV(3.5 + 1j, 140.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="c_in_mM"):
        jms.nernst_potential_mV(3.5, 140.0 + 1j)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="c_out_mM"):
        jms.nernst_potential_mV(huge_int, 140.0)
    with pytest.raises(ValueError, match="slope_mV"):
        jms.step_kinetic_synapse(0.1, 0.0, 0.1, 1.0, 0.2, slope_mV=5.0 + 1j)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="alpha_per_ms"):
        jms.step_kinetic_synapse(0.1, 0.0, 0.1, huge_int, 0.2)

    # 4. simulate_voltage_clamp: rs_val * area_val underflows to 0.0 in float64
    v_cmd = jnp.asarray([-65.0, -45.0])
    with pytest.raises(ValueError, match="g_clamp|r_series_mohm"):
        jms.simulate_voltage_clamp([], v_cmd, 0.1, r_series_mohm=1e-200, area_cm2=1e-200)


def test_hdp_rule_to_subsystem_node_preserves_inhibitory_sign_and_clips_bounds():
    """Inhibitory edges stay strictly negative and obey w_bounds/h_bounds/b_bounds and theta_targets."""
    import jaxfne.hdp_rules_pkpd  # noqa: F401
    from jaxfne.hdp_rule import (
        HDPRuleContext,
        HDPRuleDescriptor,
        HDPRuleUpdate,
        get_hdp_rule,
        is_registered_hdp_rule,
        register_hdp_rule,
    )

    desc, _ = get_hdp_rule("pkpd_modulation")
    node_hi = jms.hdp_rule_to_subsystem_node(
        "pk_hi",
        "pkpd_modulation",
        dt_ms=2.0,
        init_w=jnp.array([-3.0], dtype=jnp.float32),
        exc_mask=jnp.array([False]),
    )
    inf_hi = jnp.full((20,), 50.0, dtype=jnp.float32)
    _, hist_hi = jms.simulate_coupled_system(
        [node_hi],
        [],
        {"pk_hi": {"k_e0_per_s": 20.0, "ec50": 0.01, "gain_w": 100.0}},
        {"pk_hi": {"infusion_rate": inf_hi}},
        20,
        2.0,
        strict_units=False,
    )
    w_hi = np.asarray(hist_hi["pk_hi"]["w_mean"])
    assert np.all(w_hi < 0.0)
    np.testing.assert_allclose(w_hi[-1], -desc.w_bounds[1], rtol=1e-6)

    node_lo = jms.hdp_rule_to_subsystem_node(
        "pk_lo",
        "pkpd_modulation",
        dt_ms=2.0,
        init_w=jnp.array([-1e-6], dtype=jnp.float32),
        exc_mask=jnp.array([False]),
    )
    _, hist_lo = jms.simulate_coupled_system(
        [node_lo],
        [],
        {"pk_lo": {"k_e0_per_s": 20.0, "ec50": 0.01, "gain_w": 1.0}},
        {"pk_lo": {"infusion_rate": inf_hi[:5]}},
        5,
        2.0,
        strict_units=False,
    )
    w_lo = np.asarray(hist_lo["pk_lo"]["w_mean"])
    assert np.all(w_lo < 0.0)
    np.testing.assert_allclose(w_lo[-1], -desc.w_bounds[0], rtol=1e-6)

    # Verify h_bounds and b_bounds clipping
    clip_name = "test_coupling_clip_bounds_rule"
    if not is_registered_hdp_rule(clip_name):
        def _clip_step(ctx: HDPRuleContext) -> HDPRuleUpdate:
            return HDPRuleUpdate(
                dH=jnp.zeros_like(ctx.H),
                jH=jnp.full_like(ctx.H, 100.0),
                j_theta={"drive_bias": jnp.full((ctx.n_neurons,), 100.0, dtype=ctx.H.dtype)},
            )

        register_hdp_rule(
            HDPRuleDescriptor(
                name=clip_name,
                h_coords=("H",),
                theta_targets=("drive_bias",),
                h_bounds=(0.5, 2.5),
                b_bounds=(-1.0, 3.0),
                default_params={},
            ),
            _clip_step,
        )
    clip_node = jms.hdp_rule_to_subsystem_node("clip", clip_name, dt_ms=1.0, n_neurons=2)
    _, h_clip = jms.simulate_coupled_system([clip_node], [], {}, {}, 1, 1.0, strict_units=False)
    np.testing.assert_allclose(float(h_clip["clip"]["H_mean"][0]), 2.5, rtol=1e-6)
    np.testing.assert_allclose(float(h_clip["clip"]["drive_bias_mean"][0]), 3.0, rtol=1e-6)

    # Verify undeclared theta_targets rejected
    bad_name = "test_coupling_undeclared_theta_rule"
    if not is_registered_hdp_rule(bad_name):
        def _bad_step(ctx: HDPRuleContext) -> HDPRuleUpdate:
            return HDPRuleUpdate(
                dH=jnp.zeros_like(ctx.H),
                j_theta={"drive_bias": jnp.ones((ctx.n_neurons,), dtype=ctx.H.dtype)},
            )

        register_hdp_rule(
            HDPRuleDescriptor(
                name=bad_name,
                h_coords=("H",),
                theta_targets=("edge_weight",),
                default_params={},
            ),
            _bad_step,
        )
    bad_node = jms.hdp_rule_to_subsystem_node("bad", bad_name, dt_ms=1.0, n_neurons=1)
    with pytest.raises(ValueError, match="undeclared theta_targets"):
        jms.simulate_coupled_system([bad_node], [], {}, {}, 1, 1.0, strict_units=False)


def test_simulate_coupled_system_external_inputs_and_reverse_delayed_probe():
    """Validate external_inputs keys/ndim/length and probe delayed edges regardless of topo order."""
    n_a = jms.SubsystemNode(
        "a",
        lambda s, inp, dt, p: (s + inp["from_b"], {"y": inp["from_b"]}),
        dt_ms=1.0,
        init_state=jnp.array(0.0, dtype=jnp.float32),
        output_units={"y": "arb"},
        input_units={"from_b": "arb"},
    )
    n_b = jms.SubsystemNode(
        "b",
        lambda s, inp, dt, p: (inp["u"], {"z": inp["u"]}),
        dt_ms=1.0,
        init_state=jnp.array(0.0, dtype=jnp.float32),
        output_units={"z": "arb"},
        input_units={"u": "arb"},
    )
    edge_ba = jms.CouplingEdge("b", "a", "z", "from_b", lambda x, p: x, delay_steps=1, units_src="arb", units_dst="arb")

    # Unknown node key
    with pytest.raises(ValueError, match="unknown"):
        jms.simulate_coupled_system([n_b], [], {}, {"ghost": {"u": jnp.ones((3,), dtype=jnp.float32)}}, 3, 1.0)
    # 0-D array
    with pytest.raises(ValueError, match="ndim|1-D"):
        jms.simulate_coupled_system([n_b], [], {}, {"b": {"u": jnp.array(1.0, dtype=jnp.float32)}}, 3, 1.0)
    # Short array (would silently clamp to arr[-1] under JAX indexing)
    with pytest.raises(ValueError, match="n_macro_steps"):
        jms.simulate_coupled_system([n_b], [], {}, {"b": {"u": jnp.ones((2,), dtype=jnp.float32)}}, 4, 1.0)
    # Long array
    with pytest.raises(ValueError, match="n_macro_steps"):
        jms.simulate_coupled_system([n_b], [], {}, {"b": {"u": jnp.ones((5,), dtype=jnp.float32)}}, 3, 1.0)

    # Delayed edge where src ("b") follows dst ("a") in node_list, and "a" indexes inp["from_b"] directly
    u = jnp.array([2.0, 5.0, 7.0], dtype=jnp.float32)
    _, hist = jms.simulate_coupled_system([n_a, n_b], [edge_ba], {}, {"b": {"u": u}}, 3, 1.0)
    np.testing.assert_allclose(hist["a"]["y"], jnp.array([0.0, 2.0, 5.0], dtype=jnp.float32))

    # Mutual delayed cycle where both nodes index incoming edge keys directly
    c1 = jms.SubsystemNode(
        "c1",
        lambda s, inp, dt, p: (s + inp["in2"], {"o1": inp["in2"] + 1.0}),
        dt_ms=1.0,
        init_state=jnp.array(0.0, dtype=jnp.float32),
    )
    c2 = jms.SubsystemNode(
        "c2",
        lambda s, inp, dt, p: (s + inp["in1"], {"o2": inp["in1"] + 2.0}),
        dt_ms=1.0,
        init_state=jnp.array(0.0, dtype=jnp.float32),
    )
    cyc_edges = [
        jms.CouplingEdge("c2", "c1", "o2", "in2", lambda x, p: x, delay_steps=1),
        jms.CouplingEdge("c1", "c2", "o1", "in1", lambda x, p: x, delay_steps=1),
    ]
    _, cyc_hist = jms.simulate_coupled_system([c1, c2], cyc_edges, {}, {}, 3, 1.0, strict_units=False)
    np.testing.assert_allclose(cyc_hist["c1"]["o1"], jnp.array([1.0, 3.0, 4.0], dtype=jnp.float32))
    np.testing.assert_allclose(cyc_hist["c2"]["o2"], jnp.array([2.0, 3.0, 5.0], dtype=jnp.float32))


def test_coupling_scalar_and_int_domain_guards():
    """Reject overflow ints, bool arrays, complex, bytes, and non-integer counts on coupling boundaries."""
    noop = lambda s, inp, dt, p: (s, {"y": s})  # noqa: E731
    bad_floats = (
        10**400,
        True,
        np.array(True),
        jnp.bool_(True),
        1 + 2j,
        b"12",
        bytearray(b"12"),
        np.array(b"12"),
        0.0,
        -1.0,
        float("nan"),
        float("inf"),
    )
    for bad in bad_floats:
        with pytest.raises(ValueError, match="dt_ms"):
            jms.SubsystemNode("n", noop, dt_ms=bad, init_state=jnp.array(0.0, dtype=jnp.float32))  # type: ignore[arg-type]

    node = jms.SubsystemNode("n", noop, dt_ms=1.0, init_state=jnp.array(0.0, dtype=jnp.float32))
    for bad in bad_floats:
        with pytest.raises(ValueError, match="dt_macro_ms"):
            jms.simulate_coupled_system([node], [], {}, {}, 1, bad, strict_units=False)  # type: ignore[arg-type]

    bad_ints = (
        -1,
        True,
        np.array(True),
        jnp.bool_(True),
        1.0,
        1.5,
        1 + 2j,
        b"12",
        bytearray(b"12"),
        np.array(b"12"),
    )
    for bad in bad_ints:
        with pytest.raises(ValueError, match="delay_steps"):
            jms.CouplingEdge("n", "n", "y", "y", lambda x, p: x, delay_steps=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="n_macro_steps"):
            jms.simulate_coupled_system([node], [], {}, {}, bad, 1.0, strict_units=False)  # type: ignore[arg-type]


def test_hdp_rule_to_subsystem_node_param_and_shape_guards():
    """Validate rule_params keys via check_hdp_rule_params and input/state array shapes."""
    import jaxfne.hdp_rules_pkpd  # noqa: F401

    # Typo'd rule parameter key must fail closed
    node = jms.hdp_rule_to_subsystem_node("pk", "pkpd_modulation", dt_ms=1.0, init_w=jnp.array([-1.0]))
    with pytest.raises(ValueError, match="unrecognized keys"):
        jms.simulate_coupled_system([node], [], {"pk": {"ec5": 1.0}}, {}, 1, 1.0, strict_units=False)

    # Mismatched static array shapes
    with pytest.raises(ValueError, match="init_aux"):
        jms.hdp_rule_to_subsystem_node("pk", "pkpd_modulation", dt_ms=1.0, init_aux=jnp.zeros((2,)))
    with pytest.raises(ValueError, match="init_w"):
        jms.hdp_rule_to_subsystem_node("pk", "pkpd_modulation", dt_ms=1.0, n_edges=2, init_w=jnp.ones((1,)))
    with pytest.raises(ValueError, match="init_H"):
        jms.hdp_rule_to_subsystem_node("pk", "pkpd_modulation", dt_ms=1.0, n_neurons=2, init_H=jnp.ones((1,)))
    with pytest.raises(ValueError, match="exc_mask"):
        jms.hdp_rule_to_subsystem_node("pk", "pkpd_modulation", dt_ms=1.0, n_edges=2, exc_mask=jnp.zeros((1,), dtype=bool))
    with pytest.raises(ValueError, match="pre"):
        jms.hdp_rule_to_subsystem_node("pk", "pkpd_modulation", dt_ms=1.0, n_edges=2, pre=jnp.zeros((1,), dtype=jnp.int32))
    with pytest.raises(ValueError, match="post"):
        jms.hdp_rule_to_subsystem_node("pk", "pkpd_modulation", dt_ms=1.0, n_edges=2, post=jnp.zeros((1,), dtype=jnp.int32))

    # Mismatched runtime inp["spikes"] / inp["v_mV"] shapes
    node2 = jms.hdp_rule_to_subsystem_node("pk2", "pkpd_modulation", dt_ms=1.0, n_neurons=2)
    with pytest.raises(ValueError, match="spikes"):
        jms.simulate_coupled_system([node2], [], {}, {"pk2": {"spikes": jnp.zeros((1, 3))}}, 1, 1.0, strict_units=False)
    with pytest.raises(ValueError, match="v_mV"):
        jms.simulate_coupled_system([node2], [], {}, {"pk2": {"v_mV": jnp.zeros((1, 1))}}, 1, 1.0, strict_units=False)


def test_simulate_coupled_system_zero_delay_with_delayed_feedback_probe():
    """Probe defers zero-delay consumers behind delayed-feedback sources in 2- and 3-node loops."""
    # 2-node loop: A -> B (d=0, B strict-indexes inp["from_a"]), B -> A (d=1, A uses .get())
    a2 = jms.SubsystemNode(
        "a",
        lambda s, inp, dt, p: (s + inp.get("from_b", jnp.array(0.0, dtype=jnp.float32)), {"oa": inp.get("from_b", jnp.array(0.0, dtype=jnp.float32)) + 1.0}),
        dt_ms=1.0,
        init_state=jnp.array(0.0, dtype=jnp.float32),
    )
    b2 = jms.SubsystemNode(
        "b",
        lambda s, inp, dt, p: (s + inp["from_a"], {"ob": inp["from_a"] * 2.0}),
        dt_ms=1.0,
        init_state=jnp.array(0.0, dtype=jnp.float32),
    )
    e2 = [
        jms.CouplingEdge("a", "b", "oa", "from_a", lambda x, p: x, delay_steps=0),
        jms.CouplingEdge("b", "a", "ob", "from_b", lambda x, p: x, delay_steps=1),
    ]
    _, h2 = jms.simulate_coupled_system([a2, b2], e2, {}, {}, 3, 1.0, strict_units=False)
    np.testing.assert_allclose(h2["a"]["oa"], jnp.array([1.0, 3.0, 7.0], dtype=jnp.float32))
    np.testing.assert_allclose(h2["b"]["ob"], jnp.array([2.0, 6.0, 14.0], dtype=jnp.float32))

    # 3-node loop: A -> B (d=0), B -> C (d=1), C -> A (d=1)
    a3 = jms.SubsystemNode(
        "a",
        lambda s, inp, dt, p: (s, {"oa": inp.get("from_c", jnp.array(0.0, dtype=jnp.float32)) + 1.0}),
        dt_ms=1.0,
        init_state=jnp.array(0.0, dtype=jnp.float32),
    )
    b3 = jms.SubsystemNode(
        "b",
        lambda s, inp, dt, p: (s, {"ob": inp["from_a"] * 2.0}),
        dt_ms=1.0,
        init_state=jnp.array(0.0, dtype=jnp.float32),
    )
    c3 = jms.SubsystemNode(
        "c",
        lambda s, inp, dt, p: (s, {"oc": inp["from_b"] + 3.0}),
        dt_ms=1.0,
        init_state=jnp.array(0.0, dtype=jnp.float32),
    )
    e3 = [
        jms.CouplingEdge("a", "b", "oa", "from_a", lambda x, p: x, delay_steps=0),
        jms.CouplingEdge("b", "c", "ob", "from_b", lambda x, p: x, delay_steps=1),
        jms.CouplingEdge("c", "a", "oc", "from_c", lambda x, p: x, delay_steps=1),
    ]
    _, h3 = jms.simulate_coupled_system([a3, b3, c3], e3, {}, {}, 4, 1.0, strict_units=False)
    np.testing.assert_allclose(h3["a"]["oa"], jnp.array([1.0, 4.0, 6.0, 12.0], dtype=jnp.float32))
    np.testing.assert_allclose(h3["b"]["ob"], jnp.array([2.0, 8.0, 12.0, 24.0], dtype=jnp.float32))
    np.testing.assert_allclose(h3["c"]["oc"], jnp.array([3.0, 5.0, 11.0, 15.0], dtype=jnp.float32))

    # Strict-indexing 2-node loop: A -> B (d=0), B -> A (d=1), both index inp[...] directly
    a2_strict = jms.SubsystemNode(
        "a",
        lambda s, inp, dt, p: (s, {"oa": inp["from_b"] + 1.0}),
        dt_ms=1.0,
        init_state=jnp.array(0.0, dtype=jnp.float32),
    )
    _, h2s = jms.simulate_coupled_system([a2_strict, b2], e2, {}, {}, 3, 1.0, strict_units=False)
    np.testing.assert_allclose(h2s["a"]["oa"], jnp.array([1.0, 3.0, 7.0], dtype=jnp.float32))
    np.testing.assert_allclose(h2s["b"]["ob"], jnp.array([2.0, 6.0, 14.0], dtype=jnp.float32))

    # Reprobe propagation: when delayed source A is reprobed, zero-delay descendant B is reprobed too.
    b_probe_shapes: list[tuple[int, ...]] = []

    def _a_shape_shift(s, inp, dt, p):
        out = inp["from_b"] if "from_b" in inp else jnp.zeros((1,), dtype=jnp.float32)
        return s, {"oa": out}

    def _b_track(s, inp, dt, p):
        if not isinstance(inp["from_a"], jax.core.Tracer):
            b_probe_shapes.append(tuple(inp["from_a"].shape))
        return s, {"ob": jnp.zeros((2,), dtype=jnp.float32)}

    ap = jms.SubsystemNode("a", _a_shape_shift, dt_ms=1.0, init_state=jnp.array(0.0, dtype=jnp.float32))
    bp = jms.SubsystemNode("b", _b_track, dt_ms=1.0, init_state=jnp.array(0.0, dtype=jnp.float32))
    _, hp = jms.simulate_coupled_system([ap, bp], e2, {}, {}, 1, 1.0, strict_units=False)
    assert b_probe_shapes == [(1,), (2,)]
    assert hp["a"]["oa"].shape == (1, 2)
    assert hp["b"]["ob"].shape == (1, 2)


# --- pipeline_guards ---
# Regression guards for jaxfne._pipeline continuation, preflight, and checkpointing.


def _edge_model(n: int = 6, *, delays: int = 0) -> Model:
    cfg = jtfne.suite2_net1_config(seed=1, n=n, duration_ms=10.0, dt_ms=0.5)
    model = jtfne.construct(cfg)
    if delays != 0:
        edges = model.params["edge_list"]
        ds = jnp.full((edges.n_edges,), delays, dtype=jnp.int32)
        model = replace(
            model,
            params={
                **model.params,
                "edge_list": replace(edges, delay_steps=ds, delay_storage="per_edge"),
            },
        )
    return model


def _dense_only_model(n: int = 6) -> Model:
    cfg = (
        jtfne.Configuration()
        .network(n=n, cell_types={"E": 0.5, "PV": 0.5})
        .emitter(family="izhikevich")
        .field()
        .probe(name="p")
        .runtime(seed=1, dt_ms=0.5, duration_ms=10.0, recurrent_backend="dense")
    )
    model = jtfne.construct(cfg)
    params = {k: v for k, v in model.params.items() if k != "edge_list"}
    model = Model(cfg=model.cfg, params=params, static=dict(model.static))
    assert model.params.get("edge_list") is None
    return model


def _compact_edge_model(n: int = 6) -> Model:
    model = _edge_model(n=n)
    emitter = model.params["emitter"]
    sign = np.asarray(emitter.sign, dtype=np.float32)
    pre = np.arange(n, dtype=np.int32)
    post = (pre + 1) % n
    ri = np.where(sign[pre] > 0, 0, 1).astype(np.uint8)
    edges = EdgeList(
        pre=jnp.asarray(pre, dtype=jnp.int32),
        post=jnp.asarray(post, dtype=jnp.int32),
        weight=jnp.zeros((0,), dtype=jnp.float32),
        receptor_index=jnp.asarray(ri, dtype=jnp.uint8),
        tau_ms=jnp.zeros((0,), dtype=jnp.float32),
        delay_steps=jnp.zeros((0,), dtype=jnp.int32),
        tau_storage="sign_from_receptor",
        delay_storage="uniform_zero",
        uniform_delay_steps=0,
        receptor_index_storage="per_edge_uint8",
        weight_storage="magnitude_times_presynaptic_sign",
        weight_magnitude=jnp.asarray(0.05, dtype=jnp.float32),
        mechanism_weight_magnitude_table=None,
    )
    params = dict(model.params)
    params["emitter"] = replace(emitter, W=jnp.zeros((0, 0), dtype=jnp.float32))
    params["edge_list"] = edges
    return Model(cfg=model.cfg, params=params, static=dict(model.static))


# --- run_continuation_strided with NoiseChain --------------------------------
def test_run_continuation_strided_accepts_noise_chain(monkeypatch):
    total = 12
    n_neurons = 4
    chain = chain_noise(jax.random.PRNGKey(7), total, n_neurons, jnp.float32, 0, None)
    assert isinstance(chain, NoiseChain)
    seen_types: list[type] = []

    def fake_step(state, xs_t):
        sched_t, _key_t, _t_idx, noise_t = xs_t
        return state, (sched_t + noise_t,)

    real_run = _pipeline.run_continuation

    def spy_run(step_fn, state, drive_schedule, noise_rows=None, *, unroll=1):
        seen_types.append(type(noise_rows))
        return real_run(step_fn, state, drive_schedule, noise_rows, unroll=unroll)

    monkeypatch.setattr(_pipeline, "run_continuation", spy_run)

    dyn = _pipeline.DynamicState(
        v=jnp.zeros((n_neurons,), dtype=jnp.float32),
        u=jnp.zeros((n_neurons,), dtype=jnp.float32),
        prev_spikes=jnp.zeros((n_neurons,), dtype=jnp.float32),
        syn_state=jnp.zeros((0,), dtype=jnp.float32),
        H=jnp.ones((n_neurons,), dtype=jnp.float32),
        w=jnp.zeros((0,), dtype=jnp.float32),
        theta_S=jnp.zeros((0,), dtype=jnp.float32),
        aux=jnp.zeros((0,), dtype=jnp.float32),
        b=jnp.zeros((n_neurons,), dtype=jnp.float32),
    )
    init = _pipeline.ContinuationState(dynamic=dyn, prng_key=jax.random.PRNGKey(0))
    sched = jnp.arange(total * n_neurons, dtype=jnp.float32).reshape(total, n_neurons)

    end_chain, kept_chain, idx_chain = _pipeline.run_continuation_strided(
        fake_step, init, sched, stride=5, noise_rows=chain
    )
    end_dense, kept_dense, idx_dense = _pipeline.run_continuation_strided(
        fake_step, init, sched, stride=5, noise_rows=chain.dense()
    )

    assert seen_types[:3] == [NoiseChain, NoiseChain, NoiseChain]
    assert np.array_equal(np.asarray(idx_chain), np.asarray(idx_dense))
    assert np.allclose(np.asarray(kept_chain[0]), np.asarray(kept_dense[0]))
    assert end_chain.step_index == end_dense.step_index == total
    assert end_chain.chunk_index == end_dense.chunk_index == 1


# --- compile_step_fn rejects unwired recording flags -------------------------
@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"kernel": "hdp", "record_current_trace": True}, "record_current_trace"),
        ({"kernel": "hdp", "record_u_trace": True}, "record_u_trace"),
        (
            {
                "kernel": "hdp",
                "hdp_rule": "synthetic_presyn_gain",
                "hdp_rule_params": {"k_h": 0.05, "k_w": 0.04, "gamma": 0.0},
                "record_edge_current": True,
            },
            "record_edge_current",
        ),
        (
            {
                "kernel": "hdp",
                "hdp_rule": "synthetic_presyn_gain",
                "hdp_rule_params": {"k_h": 0.05, "k_w": 0.04, "gamma": 0.0},
                "record_current_trace": True,
            },
            "record_current_trace",
        ),
        (
            {
                "kernel": "hdp",
                "hdp_rule": "synthetic_presyn_gain",
                "hdp_rule_params": {"k_h": 0.05, "k_w": 0.04, "gamma": 0.0},
                "record_u_trace": True,
            },
            "record_u_trace",
        ),
        ({"kernel": "baseline", "record_stride": 2}, "record_stride"),
        ({"kernel": "baseline", "record_stride": True}, "record_stride"),
        ({"kernel": "baseline", "record_h_subset": jnp.array([0])}, "record_h_subset"),
        ({"kernel": "baseline", "record_w_subset": jnp.array([0])}, "record_w_subset"),
        ({"kernel": "baseline", "record_dH_components": True}, "record_dH_components"),
    ],
)
def test_compile_step_fn_rejects_unwired_recording_flags(kwargs, match):
    model = _edge_model()
    with pytest.raises(ValueError, match=match):
        _pipeline.compile_step_fn(model, dt_ms=0.5, **kwargs)


# --- memory_report without dynamic_state_from_model or H assumption ----------
def test_memory_report_supports_dense_only_model():
    model = _dense_only_model(n=6)
    sim = jtfne.simulation(
        duration_ms=10.0,
        dt_ms=0.5,
        seed=1,
        runtime=jtfne.RuntimeConfig(recurrent_backend="dense"),
    )
    rep = _pipeline.memory_report(model, sim)
    assert rep["n_neurons"] == 6
    assert rep["n_edges"] == 0
    assert rep["components"]["delay"] == 0
    # v, u, prev_spikes, H, b (5 arrays of length 6, float32)
    assert rep["components"]["dynamic"] == 5 * 6 * 4


def test_memory_report_compact_model_does_not_materialize_edge_weights(monkeypatch):
    from jaxfne import emitters

    model = _compact_edge_model(n=6)
    n_edges = int(model.params["edge_list"].n_edges)
    assert n_edges == 6
    assert model.params["edge_list"].weight.size == 0

    def forbid(*_args, **_kwargs):
        raise AssertionError("memory_report must not materialize edge weights")

    monkeypatch.setattr(_pipeline, "dynamic_state_from_model", forbid)
    monkeypatch.setattr(emitters, "_resolved_edge_weight", forbid)

    sim = jtfne.simulation(
        duration_ms=10.0,
        dt_ms=0.5,
        seed=1,
        runtime=jtfne.RuntimeConfig(recurrent_backend="edge_list"),
    )
    rep = _pipeline.memory_report(model, sim)
    assert rep["n_edges"] == n_edges
    # v, u, prev_spikes, H, b (5*6) + syn_state, w (2*6) = 42 float32 elements
    assert rep["components"]["dynamic"] == 42 * 4


def test_memory_report_h_trace_matches_population_and_registered_shapes():
    n = 6
    model = _edge_model(n=n)
    pop_sim = jtfne.simulation(
        duration_ms=10.0,
        dt_ms=0.5,
        seed=1,
        runtime=jtfne.RuntimeConfig(
            recurrent_backend="edge_list",
            enable_hdp=True,
            hdp_params={"h_state_locality": "population", "h_state_dim": 2},
        ),
    )
    pop_rep = _pipeline.memory_report(model, pop_sim)
    # 20 steps, population H_shape=(2,), float32
    assert pop_rep["components"]["recording.H_trace"] == 20 * 2 * 4

    reg_sim = jtfne.simulation(
        duration_ms=10.0,
        dt_ms=0.5,
        seed=1,
        runtime=jtfne.RuntimeConfig(
            recurrent_backend="edge_list",
            enable_hdp=True,
            hdp_params={"hdp_rule": "trace_stdp"},
        ),
    )
    reg_rep = _pipeline.memory_report(model, reg_sim)
    # trace_stdp has h_shape=(2,) -> (n_neurons, 2)
    assert reg_rep["components"]["recording.H_trace"] == 20 * n * 2 * 4


# --- restore_state guards ----------------------------------------------------
def test_restore_state_refuses_float64_without_x64(tmp_path):
    if bool(jax.config.read("jax_enable_x64")):
        pytest.skip("requires jax_enable_x64=False")
    ckpt = tmp_path / "f64_ckpt"
    np.savez(ckpt.with_suffix(".npz"), **{"0": np.array([1.0, 2.0], dtype=np.float64)})
    ckpt.with_suffix(".json").write_text(
        json.dumps(
            {
                "schema": "checkpoint_v1",
                "n_leaves": 1,
                "leaf_dtypes": ["float64"],
                "static": {},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="float64"):
        _pipeline.restore_state(ckpt)


def test_restore_state_rejects_mismatched_leaf_dtypes_length(tmp_path):
    ckpt = tmp_path / "bad_len"
    np.savez(
        ckpt.with_suffix(".npz"),
        **{"0": np.array([1.0], dtype=np.float32), "1": np.array([2.0], dtype=np.float32)},
    )
    ckpt.with_suffix(".json").write_text(
        json.dumps(
            {
                "schema": "checkpoint_v1",
                "n_leaves": 2,
                "leaf_dtypes": ["float32"],
                "static": {},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="leaf_dtypes"):
        _pipeline.restore_state(ckpt)


def test_restore_state_rejects_non_jax_dtype(tmp_path):
    ckpt = tmp_path / "bad_dt"
    np.savez(ckpt.with_suffix(".npz"), **{"0": np.array(["a", "b"])})
    ckpt.with_suffix(".json").write_text(
        json.dumps(
            {
                "schema": "checkpoint_v1",
                "n_leaves": 1,
                "leaf_dtypes": ["<U1"],
                "static": {},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unsupported JAX dtype"):
        _pipeline.restore_state(ckpt)


# --- Safe LOW guards ---------------------------------------------------------
def test_dynamic_state_explicit_locality_not_overridden_by_hdp_params():
    model = _edge_model(n=6)
    dyn = _pipeline.dynamic_state_from_model(
        model,
        h_state_dim=2,
        h_state_locality="node",
        hdp_params={"h_state_locality": "population", "h_state_dim": 5},
    )
    assert dyn.H.shape == (6, 2)


def test_compile_step_fn_rejects_bool_h_state_dim():
    model = _edge_model(n=6)
    with pytest.raises(ValueError, match="h_state_dim"):
        _pipeline.compile_step_fn(model, dt_ms=0.5, h_state_dim=True)


def test_validate_continuation_delay_state_does_not_call_np_asarray():
    class _ShapeOnlyDelayState:
        def __init__(self, shape: tuple[int, int]):
            self.shape = shape

        def __array__(self, *_args, **_kwargs):
            raise AssertionError("validate_continuation_delay_state must inspect .shape directly")

    model = _edge_model(n=6, delays=2)
    state = _pipeline.continuation_state_from_model(model, seed=0)
    ok_state = state._replace(delay_state=_ShapeOnlyDelayState(tuple(state.delay_state.shape)))
    _pipeline.validate_continuation_delay_state(model, ok_state, continuing=True)

    bad_state = state._replace(delay_state=_ShapeOnlyDelayState((1, 6)))
    with pytest.raises(ValueError, match="delay_state must have shape"):
        _pipeline.validate_continuation_delay_state(model, bad_state, continuing=True)


def test_delay_buffer_shape_rejects_negative_delay():
    model = _edge_model(n=6, delays=-1)
    with pytest.raises(ValueError, match="non-negative"):
        _pipeline._delay_buffer_shape(model)


def test_scan_network_legacy_empty_schedule_raises_value_error():
    model = _edge_model(n=6)
    dyn = _pipeline.dynamic_state_from_model(model)
    sched = jnp.zeros((0, 6), dtype=jnp.float32)
    keys = jnp.zeros((0, 2), dtype=jnp.uint32)

    def noop_step(state, xs_t):
        return state, ()

    with pytest.raises(ValueError, match="n_steps > 0"):
        _pipeline.scan_network(noop_step, dyn, sched, keys)


# --- inputs_guards ---
# Guard tests for jaxfne.inputs: XSource invariants and Poisson compilation.


def _adex_drive(**overrides):
    drive = {
        "n_sources": 8,
        "rate_hz": 4.0,
        "weight_nS": 2.5,
        "mechanism": "ampa",
        "target_cell_types": ["E", "PV"],
        "delay_ms": 2.0,
        "seed": 7,
    }
    drive.update(overrides)
    return drive


def _adex_grouped_drive(**overrides):
    return _adex_drive(rate_hz=[4.0, 12.0], **overrides)


def _adex_schedule(**overrides):
    items = {
        "n_sources": 8,
        "weight_nS": 2.5,
        "mechanism": "ampa",
        "delay_ms": 2.0,
    }
    items.update(overrides)
    return tuple(items.items())


def _schedule_summary(n_steps=20, min_hz=1.0, max_hz=9.0, mean_hz=5.0):
    return {"n_steps": n_steps, "min": min_hz, "max": max_hz, "mean": mean_hz}


# --- Receipt compilation: entries, rate_schedule_hz, same_step, target_compartment ---
def test_metadata_entries_adex_scalar_round_trip():
    metadata = {
        "poisson_drive": {
            "entries": [
                {
                    **_adex_drive(target_cell_types=["E"], rate_hz=4.0, seed=1),
                    "ext_lambda": 0.0032,
                },
                {
                    **_adex_drive(target_cell_types=["PV"], rate_hz=8.0, seed=2),
                    "ext_lambda": 0.0064,
                    "t_start_ms": 5.0,
                    "t_stop_ms": 25.0,
                    "target_layers": ["L4"],
                },
            ],
            "status": "stochastic_drive_applied",
        }
    }
    entries = compile_poisson_sources_from_signals_metadata(metadata)
    assert len(entries) == 2
    assert entries[0].targets == ("E",)
    assert entries[0].value == 4.0
    assert entries[0].seed == 1
    assert entries[0].schedule == (
        ("n_sources", 8),
        ("weight_nS", 2.5),
        ("mechanism", "ampa"),
        ("delay_ms", 2.0),
    )
    assert entries[1].targets == ("PV",)
    assert entries[1].value == 8.0
    assert entries[1].seed == 2
    assert dict(entries[1].schedule)["t_start_ms"] == 5.0
    assert dict(entries[1].schedule)["t_stop_ms"] == 25.0
    assert dict(entries[1].schedule)["target_layers"] == ("L4",)


def test_metadata_entries_with_rate_schedule_summary():
    summary = _schedule_summary(n_steps=40, min_hz=0.0, max_hz=6.0, mean_hz=3.0)
    entry_sched = _adex_drive(target_cell_types=["E"], seed=3)
    del entry_sched["rate_hz"]
    entry_sched["rate_schedule_hz"] = summary
    entry_sched["ext_lambda_mean"] = 0.0024

    entry_scalar = {
        **_adex_drive(target_cell_types=["SOM"], rate_hz=2.0, seed=4),
        "ext_lambda": 0.0016,
    }
    metadata = {
        "poisson_drive": {
            "entries": [entry_sched, entry_scalar],
            "status": "stochastic_drive_applied",
        }
    }
    entries = compile_poisson_sources_from_signals_metadata(metadata)
    assert [e.targets for e in entries] == [("E",), ("SOM",)]
    assert entries[0].value == 3.0
    assert entries[1].value == 2.0
    row = xsource_to_dict(entries[0])
    assert row["schedule"]["rate_schedule_hz"] == summary
    assert hash(entries[0]) == hash(entries[0])


def test_metadata_single_rate_schedule_summary():
    summary = _schedule_summary(n_steps=50, min_hz=1.0, max_hz=7.0, mean_hz=4.0)
    drive = _adex_drive()
    del drive["rate_hz"]
    drive["rate_schedule_hz"] = summary
    drive["ext_lambda_mean"] = 0.0032
    drive["status"] = "stochastic_drive_applied"
    (entry,) = compile_poisson_sources_from_signals_metadata({"poisson_drive": drive})
    assert entry.value == 4.0
    assert xsource_to_dict(entry)["schedule"]["rate_schedule_hz"] == summary


def test_metadata_preserves_same_step_and_target_compartment():
    same_step_meta = {
        "poisson_drive": {
            **_adex_drive(delay_ms=0.05),
            "same_step": True,
            "ext_lambda": 0.0032,
            "status": "stochastic_drive_applied",
        }
    }
    (same_entry,) = compile_poisson_sources_from_signals_metadata(same_step_meta)
    assert dict(same_entry.schedule)["same_step"] is True
    assert xsource_to_dict(same_entry)["schedule"]["same_step"] is True

    comp_meta = {
        "poisson_drive": {
            **_adex_drive(),
            "target_compartment": "dendrite",
            "ext_lambda": 0.0032,
            "status": "stochastic_drive_applied",
        }
    }
    (comp_entry,) = compile_poisson_sources_from_signals_metadata(comp_meta)
    assert dict(comp_entry.schedule)["target_compartment"] == "dendrite"
    assert xsource_to_dict(comp_entry)["schedule"]["target_compartment"] == "dendrite"


def test_compile_raw_rate_schedule_1d_and_2d():
    drive_1d = _adex_drive()
    del drive_1d["rate_hz"]
    drive_1d["rate_schedule_hz"] = np.array([2.0, 4.0, 6.0])
    (entry_1d,) = compile_poisson_sources(drive_1d, route="adex")
    assert entry_1d.value == pytest.approx(4.0)
    assert xsource_to_dict(entry_1d)["schedule"]["rate_schedule_hz"] == {
        "n_steps": 3,
        "min": 2.0,
        "max": 6.0,
        "mean": 4.0,
    }

    drive_2d = _adex_drive()
    del drive_2d["rate_hz"]
    drive_2d["rate_schedule_hz"] = np.array([[0.0, 4.0], [4.0, 8.0]])
    (entry_2d,) = compile_poisson_sources(drive_2d, route="adex")
    assert entry_2d.value == pytest.approx(4.0)
    assert xsource_to_dict(entry_2d)["schedule"]["rate_schedule_hz"]["n_steps"] == 2


@pytest.mark.parametrize(
    "bad_sched",
    [
        [],
        np.array([-1.0, 2.0]),
        np.array([1.0, float("nan")]),
        np.array([1.0, float("inf")]),
        np.array([True, False]),
        [1.0, 2.0, True],
        [1.0, 2.0, np.bool_(False)],
        [[1.0, 2.0], [3.0, True]],
        (1.0, True),
        [np.array([1.0]), np.array([True])],
        np.zeros((2, 2, 1)),
        "not_a_schedule",
        {"min": 1.0, "max": 2.0},
        {"n_steps": 0, "min": 1.0, "max": 2.0, "mean": 1.5},
        {"n_steps": True, "min": 1.0, "max": 2.0, "mean": 1.5},
        {"n_steps": 2, "min": 3.0, "max": 1.0, "mean": 2.0},
        {"n_steps": 2, "min": 2.0, "max": 4.0, "mean": 1.5},
        {"n_steps": 2, "min": 2.0, "max": 4.0, "mean": 4.5},
        {"min": 2.0, "mean": 1.0},
        {"max": 4.0, "mean": 5.0},
        {"n_steps": 2, "min": 1.0, "max": 2.0, "mean": float("nan")},
        {"n_steps": 2, "min": -1.0, "max": 2.0, "mean": 1.0},
        {"n_steps": 2, "min": 1.0, "max": 2.0, "mean": 1.5, "extra": 0},
    ],
)
def test_compile_bad_rate_schedule_refused(bad_sched):
    drive = _adex_drive()
    del drive["rate_hz"]
    drive["rate_schedule_hz"] = bad_sched
    with pytest.raises(ValueError, match="rate_schedule_hz"):
        compile_poisson_sources(drive, route="adex")


def test_compile_rate_hz_and_rate_schedule_together_refused():
    drive = _adex_drive(rate_schedule_hz=[1.0, 2.0])
    with pytest.raises(ValueError, match="in place of rate_hz"):
        compile_poisson_sources(drive, route="adex")


@pytest.mark.parametrize(
    "bad_recorded",
    [
        {"entries": [], "status": "stochastic_drive_applied"},
        {"entries": "not-a-list", "status": "stochastic_drive_applied"},
        {"entries": [123], "status": "stochastic_drive_applied"},
        {"entries": [_adex_drive()], "unexpected": 1},
    ],
)
def test_metadata_invalid_entries_refused(bad_recorded):
    with pytest.raises(ValueError):
        compile_poisson_sources_from_signals_metadata({"poisson_drive": bad_recorded})


# --- AdEx scalar raw-type validation ---
@pytest.mark.parametrize(
    "field,value",
    [
        ("n_sources", True),
        ("n_sources", False),
        ("n_sources", 3.0),
        ("n_sources", 3.7),
        ("n_sources", float("nan")),
        ("n_sources", float("inf")),
        ("n_sources", "4"),
        ("n_sources", 0),
        ("n_sources", -2),
        ("n_sources", None),
        ("rate_hz", True),
        ("rate_hz", False),
        ("rate_hz", "4.0"),
        ("rate_hz", None),
        ("rate_hz", float("nan")),
        ("rate_hz", float("inf")),
        ("rate_hz", -1.0),
        ("weight_nS", True),
        ("weight_nS", False),
        ("weight_nS", "1.0"),
        ("weight_nS", None),
        ("weight_nS", float("nan")),
        ("weight_nS", float("inf")),
        ("weight_nS", -0.1),
        ("mechanism", None),
        ("mechanism", ""),
        ("mechanism", "   "),
        ("mechanism", 123),
        ("delay_ms", True),
        ("delay_ms", False),
        ("delay_ms", "1.0"),
        ("delay_ms", None),
        ("delay_ms", float("nan")),
        ("delay_ms", float("inf")),
        ("delay_ms", -0.5),
        ("seed", True),
        ("seed", False),
        ("seed", 1.0),
        ("seed", 1.5),
        ("seed", "0"),
        ("seed", None),
        ("target_cell_types", [""]),
        ("target_cell_types", ["   "]),
        ("target_cell_types", [123]),
        ("target_cell_types", [None]),
        ("same_step", False),
        ("same_step", 1),
        ("same_step", "true"),
        ("target_compartment", ""),
        ("target_compartment", "   "),
        ("target_compartment", None),
        ("target_compartment", 1),
    ],
)
def test_compile_adex_scalar_bad_raw_types_refused(field, value):
    with pytest.raises(ValueError):
        compile_poisson_sources(_adex_drive(**{field: value}), route="adex")


def test_compile_adex_scalar_zero_boundary_values_allowed():
    (entry,) = compile_poisson_sources(
        _adex_drive(rate_hz=0.0, weight_nS=0.0, delay_ms=0.0), route="adex"
    )
    assert entry.value == 0.0
    assert dict(entry.schedule)["weight_nS"] == 0.0
    assert dict(entry.schedule)["delay_ms"] == 0.0


# --- Window-bound validation ---
@pytest.mark.parametrize(
    "start,stop",
    [
        (None, 10.0),
        (5.0, None),
        ("5.0", 10.0),
        (5.0, "10.0"),
        (True, 10.0),
        (float("nan"), 10.0),
        (5.0, float("inf")),
        (-1.0, 10.0),
        (10.0, 5.0),
        (5.0, 5.0),
    ],
)
def test_xsource_bad_window_bounds_raise_value_error(start, stop):
    sched = _adex_schedule(t_start_ms=start, t_stop_ms=stop)
    with pytest.raises(ValueError):
        XSource(kind="poisson", targets=("E",), value=4.0, unit="Hz", schedule=sched, seed=0)


@pytest.mark.parametrize(
    "extra",
    [
        {"t_start_ms": 5.0},
        {"t_stop_ms": 10.0},
        {"t_start_ms": None},
        {"t_stop_ms": None},
        {"t_start_ms": 5.0, "t_stop_ms": None},
        {"t_start_ms": None, "t_stop_ms": 10.0},
        {"t_start_ms": "5.0", "t_stop_ms": 10.0},
        {"t_start_ms": True, "t_stop_ms": 10.0},
        {"t_start_ms": float("nan"), "t_stop_ms": 10.0},
        {"t_start_ms": -1.0, "t_stop_ms": 10.0},
        {"t_start_ms": 10.0, "t_stop_ms": 5.0},
    ],
)
@pytest.mark.parametrize("grouped", [False, True])
def test_compile_adex_bad_window_bounds_raise_value_error(extra, grouped):
    drive = _adex_grouped_drive(**extra) if grouped else _adex_drive(**extra)
    with pytest.raises(ValueError):
        compile_poisson_sources(drive, route="adex")


def test_compile_adex_both_window_bounds_none_omitted():
    (entry,) = compile_poisson_sources(
        _adex_drive(t_start_ms=None, t_stop_ms=None), route="adex"
    )
    assert "t_start_ms" not in dict(entry.schedule)
    assert "t_stop_ms" not in dict(entry.schedule)


# --- n_sources validation across XSource and grouped AdEx ---
@pytest.mark.parametrize(
    "bad_n",
    [True, False, 3.0, 3.7, float("nan"), float("inf"), "4", 0, -1, None],
)
def test_xsource_and_grouped_n_sources_require_non_bool_int(bad_n):
    with pytest.raises(ValueError, match="n_sources"):
        XSource(
            kind="poisson",
            targets=("E",),
            value=4.0,
            unit="Hz",
            schedule=_adex_schedule(n_sources=bad_n),
            seed=0,
        )
    with pytest.raises(ValueError, match="n_sources"):
        compile_poisson_sources(_adex_grouped_drive(n_sources=bad_n), route="adex")


@pytest.mark.parametrize(
    "field,value",
    [
        ("weight_nS", "2.0"),
        ("weight_nS", True),
        ("mechanism", None),
        ("mechanism", "  "),
        ("delay_ms", -1.0),
        ("delay_ms", "2.0"),
    ],
)
def test_grouped_adex_bad_raw_tail_types_refused(field, value):
    with pytest.raises(ValueError):
        compile_poisson_sources(_adex_grouped_drive(**{field: value}), route="adex")


# --- XSource.__post_init__ invariants ---
def test_xsource_duplicate_schedule_keys_refused():
    with pytest.raises(ValueError, match="duplicate"):
        XSource(
            kind="poisson",
            targets=("all",),
            value=2.0,
            unit="Hz",
            schedule=(("amplitude", 1.0), ("amplitude", 2.0)),
            seed=0,
        )
    with pytest.raises(ValueError, match="duplicate"):
        XSource(
            kind="poisson",
            targets=("E",),
            value=4.0,
            unit="Hz",
            schedule=(*_adex_schedule(), ("delay_ms", 1.0)),
            seed=0,
        )


def test_xsource_empty_schedule_refused_while_none_allowed():
    ok = XSource(kind="poisson", targets=("all",), value=2.0, unit="Hz", schedule=None, seed=0)
    assert ok.schedule is None
    with pytest.raises(ValueError, match="empty"):
        XSource(kind="poisson", targets=("all",), value=2.0, unit="Hz", schedule=(), seed=0)


def test_xsource_negative_delay_refused_while_zero_allowed():
    ok = XSource(
        kind="poisson",
        targets=("E",),
        value=4.0,
        unit="Hz",
        schedule=_adex_schedule(delay_ms=0.0),
        seed=0,
    )
    assert dict(ok.schedule)["delay_ms"] == 0.0
    with pytest.raises(ValueError, match="delay_ms"):
        XSource(
            kind="poisson",
            targets=("E",),
            value=4.0,
            unit="Hz",
            schedule=_adex_schedule(delay_ms=-0.1),
            seed=0,
        )


@pytest.mark.parametrize(
    "bad_layers",
    [[], ["L4"], (), ("",), ("   ",), (1,), "L4", None],
)
def test_xsource_target_layers_validated(bad_layers):
    with pytest.raises(ValueError, match="target_layers"):
        XSource(
            kind="poisson",
            targets=("E",),
            value=4.0,
            unit="Hz",
            schedule=_adex_schedule(target_layers=bad_layers),
            seed=0,
        )


def test_xsource_target_layers_valid_tuple_allowed():
    src = XSource(
        kind="poisson",
        targets=("E",),
        value=4.0,
        unit="Hz",
        schedule=_adex_schedule(target_layers=("L2/3", "L4")),
        seed=0,
    )
    assert dict(src.schedule)["target_layers"] == ("L2/3", "L4")


@pytest.mark.parametrize("bad_same_step", [False, 1, "true", None])
def test_xsource_same_step_requires_true(bad_same_step):
    with pytest.raises(ValueError, match="same_step"):
        XSource(
            kind="poisson",
            targets=("E",),
            value=4.0,
            unit="Hz",
            schedule=_adex_schedule(same_step=bad_same_step),
            seed=0,
        )


@pytest.mark.parametrize("bad_comp", ["", "   ", None, 1])
def test_xsource_target_compartment_requires_non_empty_str(bad_comp):
    with pytest.raises(ValueError, match="target_compartment"):
        XSource(
            kind="poisson",
            targets=("E",),
            value=4.0,
            unit="Hz",
            schedule=_adex_schedule(target_compartment=bad_comp),
            seed=0,
        )


def test_xsource_opt_keys_require_adex_keys():
    with pytest.raises(ValueError, match="require"):
        XSource(
            kind="poisson",
            targets=("E",),
            value=4.0,
            unit="Hz",
            schedule=(("target_layers", ("L4",)),),
            seed=0,
        )


@pytest.mark.parametrize(
    "bad_summary",
    [
        (("n_steps", 2), ("min", 2.0), ("max", 4.0), ("mean", 1.5)),
        (("n_steps", 2), ("min", 2.0), ("max", 4.0), ("mean", 4.5)),
        (("min", 2.0), ("mean", 1.0)),
        (("max", 4.0), ("mean", 5.0)),
    ],
)
def test_xsource_rate_schedule_mean_within_bounds(bad_summary):
    with pytest.raises(ValueError, match="rate_schedule_hz"):
        XSource(
            kind="poisson",
            targets=("E",),
            value=2.0,
            unit="Hz",
            schedule=_adex_schedule(rate_schedule_hz=bad_summary),
            seed=0,
        )


@pytest.mark.parametrize(
    "bad_schedule",
    [
        (("counts", 2),),
        (*_adex_schedule(), ("counts", 2)),
        (("t_start_ms", 1.0), ("t_stop_ms", 5.0)),
        (("t_start_ms", 1.0),),
        (("counts", 2), ("t_start_ms", 1.0), ("t_stop_ms", 5.0)),
    ],
)
def test_xsource_route_exclusivity_gaps_refused(bad_schedule):
    with pytest.raises(ValueError, match="require"):
        XSource(
            kind="poisson",
            targets=("E",),
            value=4.0,
            unit="Hz",
            schedule=bad_schedule,
            seed=0,
        )


def test_xsource_to_dict_preserves_fraction_and_integral_types():
    src = XSource(
        kind="poisson",
        targets=("all",),
        value=2.0,
        unit="Hz",
        schedule=(("amplitude", Fraction(1, 2)), ("counts", np.int64(3))),
        seed=np.int64(7),
        n_neurons=np.int64(4),
    )
    row = xsource_to_dict(src)
    assert row["schedule"]["amplitude"] == 0.5
    assert type(row["schedule"]["amplitude"]) is float
    assert row["schedule"]["counts"] == 3
    assert type(row["schedule"]["counts"]) is int
    assert row["seed"] == 7
    assert type(row["seed"]) is int
    assert row["n_neurons"] == 4
    assert type(row["n_neurons"]) is int


def test_baseline_drive_entries_accepts_general_mapping():
    meta = MappingProxyType(
        {"drive": MappingProxyType({"baseline_drive_by_cell_type": {"E": 4.5}})}
    )
    entries = baseline_drive_entries(meta)
    assert [(e.targets, e.value) for e in entries] == [(("E",), 4.5)]


def test_baseline_drive_entries_refuses_colliding_stringified_keys():
    with pytest.raises(ValueError, match="colliding"):
        baseline_drive_entries({"drive": {"baseline_drive_by_cell_type": {1: 5.0, "1": 6.0}}})


@pytest.mark.parametrize("bad_recorded", ["none", 123, True, False])
def test_metadata_non_mapping_non_sequence_poisson_drive_refused(bad_recorded):
    with pytest.raises(ValueError, match="poisson_drive"):
        compile_poisson_sources_from_signals_metadata({"poisson_drive": bad_recorded})


@pytest.mark.parametrize("bad_val", [np.bool_(True), np.bool_(False)])
def test_xsource_rejects_numpy_bool_for_n_neurons_and_seed(bad_val):
    with pytest.raises(ValueError, match="n_neurons"):
        XSource(
            kind="constant",
            targets=("E",),
            value=1.0,
            unit="native_current",
            n_neurons=bad_val,
        )
    with pytest.raises(ValueError, match="seed"):
        XSource(
            kind="poisson",
            targets=("all",),
            value=1.0,
            unit="Hz",
            schedule=(("amplitude", 1.0),),
            seed=bad_val,
        )


@pytest.mark.parametrize("constant_hz", [0.1, 0.3, 0.7])
def test_compile_constant_rate_schedule_round_trips_without_ulp_overflow(constant_hz):
    drive = _adex_drive()
    del drive["rate_hz"]
    drive["rate_schedule_hz"] = np.full(3, constant_hz)
    (entry,) = compile_poisson_sources(drive, route="adex")
    sched = dict(entry.schedule)["rate_schedule_hz"]
    summary = dict(sched)
    assert summary["min"] <= summary["mean"] <= summary["max"]
    assert entry.value == summary["mean"]
    # Re-validating the emitted summary tuple must succeed.
    rebuilt = XSource(
        kind="poisson",
        targets=entry.targets,
        value=entry.value,
        unit=entry.unit,
        schedule=entry.schedule,
        seed=entry.seed,
    )
    assert dict(rebuilt.schedule)["rate_schedule_hz"] == sched


# --- streaming_guards ---
# Validation, phase-alignment, finiteness, and dtype guard tests for jaxfne.streaming.


def _build_inputs(n_neurons: int = 8, n_steps: int = 23, dt_ms: float = 0.5, seed: int = 11):
    _, exc_mask, inh_mask, W = jtfne.make_ei_cloud_network(n_neurons, seed=seed)
    rng = np.random.RandomState(seed)
    stim = jnp.asarray(rng.uniform(0.0, 6.0, size=(n_steps, n_neurons)), dtype=jnp.float32)
    noise = jnp.zeros((n_steps, n_neurons), dtype=jnp.float32)
    zeros = jnp.zeros(n_neurons, dtype=jnp.float32)
    return dict(
        v_init=jnp.full(n_neurons, -65.0, dtype=jnp.float32),
        u_init=zeros,
        s_init=zeros,
        stdp_state=jtfne.STDPState(W=jnp.asarray(W, dtype=jnp.float32), trace_pre=zeros, trace_post=zeros),
        stim_drive=stim,
        noise=noise,
        solver_config=jtfne.SolverConfig(method="euler", dt=dt_ms),
        plasticity_config=jtfne.STDPPlasticityConfig(A_plus=0.01, A_minus=0.012),
        plasticity_scale=0.1,
        exc_mask=exc_mask,
        inh_mask=inh_mask,
        a=jnp.full(n_neurons, 0.02, dtype=jnp.float32),
        b=jnp.full(n_neurons, 0.2, dtype=jnp.float32),
        c=jnp.full(n_neurons, -65.0, dtype=jnp.float32),
        d=jnp.full(n_neurons, 8.0, dtype=jnp.float32),
    )


@pytest.mark.parametrize("bad_factor", [0, -1, -4, 1.5, True, False, "2", None])
def test_run_stdp_stream_rejects_invalid_downsample_factor(bad_factor):
    inp = _build_inputs(n_steps=10)
    with pytest.raises(ValueError, match="downsample_factor"):
        jtfne.run_stdp_stream(**inp, chunk_size_ms=5.0, downsample_factor=bad_factor)


@pytest.mark.parametrize(
    "n_steps, chunk_size_ms, downsample_factor",
    [
        (23, 2.5, 4),          # chunk_steps=5, 5 % 4 != 0
        (17, 1.5, 5),          # chunk_steps=3, 3 % 5 != 0
        (11, 0.5, 4),          # chunk_steps=1, chunks without any sampled step
        (20, 3.5, np.int64(3)),  # numpy integer accepted, chunk_steps=7
    ],
)
def test_run_stdp_stream_downsample_matches_unchunked_phase(n_steps, chunk_size_ms, downsample_factor):
    inp_ref = _build_inputs(n_steps=n_steps, dt_ms=0.5)
    inp_chunked = _build_inputs(n_steps=n_steps, dt_ms=0.5)

    _, traj_ref = jtfne.run_stdp_stream(
        **inp_ref,
        chunk_size_ms=n_steps * 0.5,
        downsample_factor=1,
    )
    _, traj_chunked = jtfne.run_stdp_stream(
        **inp_chunked,
        chunk_size_ms=chunk_size_ms,
        downsample_factor=downsample_factor,
    )

    step = int(downsample_factor)
    np.testing.assert_allclose(traj_chunked["vm"], traj_ref["vm"][::step], atol=1e-4)
    np.testing.assert_array_equal(traj_chunked["spk"], traj_ref["spk"][::step])


@pytest.mark.parametrize("bad_dt", [0.0, -0.5, float("nan"), float("inf"), float("-inf")])
def test_run_stdp_stream_rejects_nonpositive_or_nonfinite_dt(bad_dt):
    inp = _build_inputs(n_steps=10)
    inp["solver_config"] = jtfne.SolverConfig(method="euler", dt=bad_dt)
    with pytest.raises(ValueError, match="dt_ms"):
        jtfne.run_stdp_stream(**inp, chunk_size_ms=5.0, downsample_factor=1)


@pytest.mark.parametrize("bad_chunk_ms", [0.0, -5.0, float("nan"), float("inf"), float("-inf"), 1e-9])
def test_run_stdp_stream_rejects_invalid_chunk_size_ms(bad_chunk_ms):
    inp = _build_inputs(n_steps=10, dt_ms=0.5)
    with pytest.raises(ValueError, match="chunk_size_ms"):
        jtfne.run_stdp_stream(**inp, chunk_size_ms=bad_chunk_ms, downsample_factor=1)


@pytest.mark.parametrize("tau_name", ["tau_plus", "tau_minus"])
@pytest.mark.parametrize("bad_tau", [0.0, -1.0, float("nan"), float("inf"), float("-inf")])
def test_run_stdp_stream_rejects_invalid_stdp_taus(tau_name, bad_tau):
    inp = _build_inputs(n_steps=10, dt_ms=0.5)
    cfg = jtfne.STDPPlasticityConfig(A_plus=0.01, A_minus=0.012)
    setattr(cfg, tau_name, bad_tau)
    inp["plasticity_config"] = cfg
    with pytest.raises(ValueError, match=tau_name):
        jtfne.run_stdp_stream(**inp, chunk_size_ms=5.0, downsample_factor=1)


def test_run_stdp_stream_rejects_empty_stim_drive():
    inp = _build_inputs(n_steps=0, dt_ms=0.5)
    with pytest.raises(ValueError, match="at least 1 time step"):
        jtfne.run_stdp_stream(**inp, chunk_size_ms=5.0, downsample_factor=1)


@pytest.mark.parametrize("bad_noise_shape", [(5, 8), (15, 8), (10, 7)])
def test_run_stdp_stream_rejects_mismatched_noise_shape(bad_noise_shape):
    inp = _build_inputs(n_steps=10, dt_ms=0.5)
    inp["noise"] = jnp.zeros(bad_noise_shape, dtype=jnp.float32)
    with pytest.raises(ValueError, match="noise shape"):
        jtfne.run_stdp_stream(**inp, chunk_size_ms=5.0, downsample_factor=1)


@pytest.mark.parametrize("field, bad_val", [
    ("v_init", float("nan")),
    ("u_init", float("inf")),
    ("s_init", float("nan")),
])
def test_run_stdp_stream_finite_status_detects_nonfinite_state(field, bad_val):
    inp = _build_inputs(n_steps=6, dt_ms=0.5)
    inp["stim_drive"] = jnp.zeros_like(inp["stim_drive"])
    inp[field] = inp[field].at[0].set(bad_val)

    (_, _, _, final_state), traj = jtfne.run_stdp_stream(**inp, chunk_size_ms=3.0, downsample_factor=1)
    assert bool(jnp.all(jnp.isfinite(final_state.W))), "fixture requires finite W"
    assert traj["chunk_summaries"][0]["finite_status"] is False


@pytest.mark.parametrize(
    "state_idx, bad_val, std_active",
    [
        (3, float("nan"), False),  # trace_pre
        (4, float("inf"), False),  # trace_post
        (6, float("nan"), True),   # std x
    ],
)
def test_run_stdp_stream_finite_status_detects_nonfinite_traces_and_std_x(
    monkeypatch, state_idx, bad_val, std_active
):
    def _corrupt_step(state, *args, **kwargs):
        corrupted = list(state)
        corrupted[state_idx] = corrupted[state_idx].at[0].set(bad_val)
        return tuple(corrupted), (state[0], jnp.zeros_like(state[0], dtype=bool))

    monkeypatch.setattr(streaming, "simulate_stdp_euler_step", _corrupt_step)
    inp = _build_inputs(n_steps=4, dt_ms=0.5)
    inp["stim_drive"] = jnp.zeros_like(inp["stim_drive"])
    extra = dict(std_u_dep=0.2, std_tau_rec_ms=200.0) if std_active else {}
    (_, _, _, final_state), traj = jtfne.run_stdp_stream(
        **inp, chunk_size_ms=2.0, downsample_factor=1, **extra
    )
    assert bool(jnp.all(jnp.isfinite(final_state.W))), "fixture requires finite W"
    assert traj["chunk_summaries"][0]["finite_status"] is False


def test_run_stdp_stream_a_plus_a_minus_match_v_init_dtype(monkeypatch):
    seen_dtypes = []

    def _recording_step(state, inputs, *args, **kwargs):
        _, _, a_plus, a_minus = inputs
        seen_dtypes.append((a_plus.dtype, a_minus.dtype))
        return state, (state[0], jnp.zeros_like(state[0], dtype=bool))

    monkeypatch.setattr(streaming, "simulate_stdp_euler_step", _recording_step)
    inp = _build_inputs(n_steps=4, dt_ms=0.5)
    with jax.enable_x64():
        jtfne.run_stdp_stream(**inp, chunk_size_ms=2.0, downsample_factor=1)

    assert seen_dtypes, "expected step to be traced"
    for dt_plus, dt_minus in seen_dtypes:
        assert dt_plus == jnp.float32
        assert dt_minus == jnp.float32
