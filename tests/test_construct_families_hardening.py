"""Regression tests for validation, dtype, sharing-group, and aliasing fixes across construct families."""

from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jf
from jaxfne._construct_adex2comp import (
    _build_adex2comp_params_from_neuron_dicts,
    _refuse_adex2comp_cell_params,
    _split_somatic_and_compartment_fields,
    adex2comp_kernel_args,
    construct_adex2comp_model,
    refuse_adex2comp_simulation,
)
from jaxfne._construct_hh import (
    _hh_population,
    _hh_rules,
    construct_hh_model,
    hh_kernel_args,
)
from jaxfne._construct_jansen_rit import (
    _column_count,
    construct_jansen_rit_model,
    jansen_rit_drive_array,
    refuse_jansen_rit_simulation,
)
from jaxfne._construct_lif import (
    _position_group_of_neuron,
    apply_lif_triple_param_overrides,
    construct_lif_tensor_model,
    lif_edge_arrays,
)
from jaxfne.emitters_hh import HHMorphology
from jaxfne.emitters_lif import LIFNetworkParams, make_lif_params
from jaxfne.emitters_rate import _checked_rate_scalar, check_rate_params
from jaxfne.neuronal_tensor import Area, InterConnection, Layer, NeuronalTensor, NeuronType, StaticParams

BAD_SCALARS = (
    True,
    False,
    np.bool_(True),
    jnp.bool_(True),
    np.array(True),
    np.array([1.0]),
    [1.0, True],
    np.str_("12"),
    np.bytes_(b"12"),
    np.array("12"),
    np.array(b"12"),
    np.array(1.0, dtype=object),
    10**400,
    1 + 2j,
    b"12",
    bytearray(b"12"),
)


def _make_lif_params_and_rows(cell_type: str = "simple") -> tuple[LIFNetworkParams, list[dict]]:
    base = make_lif_params([cell_type])
    params = LIFNetworkParams(
        tau_m_ms=jnp.asarray(base.tau_m_ms, dtype=jnp.float32),
        v_thresh_mV=jnp.asarray(base.v_thresh_mV, dtype=jnp.float32),
        v_reset_mV=jnp.asarray(base.v_reset_mV, dtype=jnp.float32),
        v_min_mV=jnp.asarray(base.v_min_mV, dtype=jnp.float32),
        eta_rp_mV=jnp.asarray(base.eta_rp_mV, dtype=jnp.float32),
        tau_rp_ms=jnp.asarray(base.tau_rp_ms, dtype=jnp.float32),
        tau_sra_ms=jnp.asarray(base.tau_sra_ms, dtype=jnp.float32),
        delta_sra_mV=jnp.asarray(base.delta_sra_mV, dtype=jnp.float32),
        t_ref_ms=jnp.asarray(base.t_ref_ms, dtype=jnp.float32),
        tau_syn_ms=jnp.asarray(base.tau_syn_ms, dtype=jnp.float32),
        drive=jnp.asarray([0.0], dtype=jnp.float32),
        sign=jnp.asarray([1.0], dtype=jnp.float32),
        W=jnp.zeros((0, 0), dtype=jnp.float32),
        labels=(cell_type,),
        layer_labels=("L4",),
    )
    rows = [{"area": "V1", "layer": "L4", "cell_type": cell_type}]
    return params, rows


def _make_adex2comp_cfg(*, comp: dict | None = None, dtype: str = "float32", with_edge: bool = True):
    cfg = (
        jf.Configuration()
        .network(name="net", n=4, cell_types={"E": 0.5, "PV": 0.5})
        .emitter(family="adex2comp", adex_decay="exp")
        .runtime(seed=0, dtype=dtype)
        .mechanisms(name="AMPA", kind="receptor", params={"tau_ms": 5.0, "reversal_mV": 0.0})
    )
    cparams = comp if comp is not None else {"alpha_soma": 0.5, "g_c_nS": 10.0}
    for ct in ("E", "PV"):
        cfg = cfg.cell_params({"cell_type": ct}, dict(cparams))
    if with_edge:
        cfg = cfg.connections(
            name="ee",
            source={"cell_type": "E"},
            target={"cell_type": "E"},
            mechanism="AMPA",
            weight=0.5,
            probability=1.0,
            delay_ms=1.0,
        )
    return cfg


def _make_hh_cfg(*, n=2, weight=1.0, dtype: str = "float32"):
    return (
        jf.Configuration()
        .network(name="hhnet", n=n, cell_types={"E": 1.0})
        .emitter(family="hh")
        .runtime(seed=0, dtype=dtype)
        .mechanisms(name="ampa", kind="receptor", params={"tau_ms": 2.0, "reversal_mV": 0.0})
        .connections(
            name="ee",
            source={"cell_type": "E"},
            target={"cell_type": "E"},
            probability=None,
            weight=weight,
            mechanism="ampa",
        )
    )


def _make_lif_tensor(*, local_inhibition: dict | None = None) -> NeuronalTensor:
    conn = InterConnection(
        source_layer="L4",
        source_neuron_type="E",
        target_layer="L4",
        target_neuron_type="E",
        mechanism="AMPA",
        static=StaticParams(dT_ms=5.0),
    )
    if local_inhibition is not None:
        # Bypass dataclass validation to exercise _construct_lif.py directly.
        object.__setattr__(conn, "local_inhibition", local_inhibition)
    return NeuronalTensor(
        name="lif_t",
        areas=[
            Area(
                name="V1",
                layers=[
                    Layer(
                        name="L4",
                        n_neurons=4,
                        neuron_types=[NeuronType.make("E"), NeuronType.make("PV")],
                    )
                ],
                inter_connections=[conn],
            )
        ],
    )


# ---- LIF ----


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("-inf")])
def test_lif_param_overrides_refuse_nonpositive_tau_sra_ms(bad):
    params, rows = _make_lif_params_and_rows("complex")
    with pytest.raises(ValueError, match="tau_sra_ms"):
        apply_lif_triple_param_overrides(params, rows, {("V1", "L4", "complex"): {"tau_sra_ms": bad}})


def test_lif_param_overrides_allow_inf_tau_sra_ms_for_complex():
    params, rows = _make_lif_params_and_rows("complex")
    out = apply_lif_triple_param_overrides(params, rows, {("V1", "L4", "complex"): {"tau_sra_ms": math.inf}})
    assert math.isinf(float(out.tau_sra_ms[0])) and float(out.tau_sra_ms[0]) > 0.0


@pytest.mark.parametrize("bad", [-0.1, float("nan"), float("inf")])
def test_lif_param_overrides_refuse_bad_tau_rp_ms(bad):
    params, rows = _make_lif_params_and_rows("simple")
    with pytest.raises(ValueError, match="tau_rp_ms"):
        apply_lif_triple_param_overrides(params, rows, {("V1", "L4", "simple"): {"tau_rp_ms": bad}})


@pytest.mark.parametrize("bad", BAD_SCALARS)
def test_lif_param_overrides_scalar_guard_matrix(bad):
    params, rows = _make_lif_params_and_rows("simple")
    with pytest.raises(ValueError):
        apply_lif_triple_param_overrides(params, rows, {("V1", "L4", "simple"): {"tau_m_ms": bad}})


def test_lif_param_overrides_post_cast_underflow_and_overflow():
    params, rows = _make_lif_params_and_rows("simple")
    with pytest.raises(ValueError):
        apply_lif_triple_param_overrides(params, rows, {("V1", "L4", "simple"): {"tau_m_ms": 1e-50}})
    with pytest.raises(ValueError):
        apply_lif_triple_param_overrides(params, rows, {("V1", "L4", "simple"): {"tau_m_ms": 1e40}})


@pytest.mark.parametrize("bad", BAD_SCALARS)
def test_lif_position_group_refuses_bad_scalars(bad):
    with pytest.raises(ValueError):
        _position_group_of_neuron([{"x": bad, "y": 0.0}], label="local_inhibition")
    with pytest.raises(ValueError):
        _position_group_of_neuron([{"x": 0.0, "y": bad}], label="local_inhibition")


@pytest.mark.parametrize("bad_rounds", [True, False, np.bool_(True), 1.5, "2"])
def test_lif_local_inhibition_refuses_non_int_rounds(bad_rounds):
    tensor = _make_lif_tensor(local_inhibition={"order": "ascending", "rounds": bad_rounds})
    with pytest.raises(ValueError, match="rounds"):
        construct_lif_tensor_model(tensor)


def test_lif_edge_arrays_numpy_groups_and_sparse_large_ids():
    edges = SimpleNamespace(
        n_edges=3,
        pre=np.array([0, 1, 0], dtype=np.int64),
        post=np.array([1, 0, 1], dtype=np.int64),
        weight=np.array([1.0, 3.0, 5.0], dtype=np.float64),
        weight_storage="per_edge",
        delay_steps=np.array([1, 1, 1], dtype=np.int64),
        delay_storage="per_edge",
        delay_uniform_steps=None,
        mechanism=None,
    )
    model = SimpleNamespace(
        params={"edge_list": edges, "emitter": SimpleNamespace(sign=np.array([1.0, 1.0]))},
        static={"lif": {"sharing_group_of_edge": np.array([10**12, 10**12, 10**12 + 7], dtype=np.int64)}},
    )
    out = lif_edge_arrays(model)
    assert out["weight_sharing"] is True
    np.testing.assert_allclose(out["weight"], [2.0, 2.0, 5.0])


def test_lif_sharing_group_negative_id_refused(monkeypatch):
    tensor = _make_lif_tensor()
    import jaxfne.core as core_mod

    orig_construct = core_mod.construct

    def _patched_construct(cfg):
        model = orig_construct(cfg)
        meta = dict(model.cfg.metadata)
        circuit = dict(meta.get("circuit") or {})
        conns = [dict(c) for c in circuit.get("connections", [])]
        if conns:
            n_e = int(conns[0].get("compiled_n_edges", 0) or 0)
            conns[0]["weight_sharing"] = "shared"
            conns[0]["sharing_group_of_edge"] = [-1] * n_e
            circuit["connections"] = conns
            meta["circuit"] = circuit
            model = replace(model, cfg=replace(model.cfg, metadata=meta))
        return model

    monkeypatch.setattr(core_mod, "construct", _patched_construct)
    with pytest.raises(ValueError, match="sharing_group_of_edge|>= 0|negative"):
        construct_lif_tensor_model(tensor)


# ---- AdEx2Comp ----


def test_adex2comp_explicit_els_override_rechecks_vpeak():
    with pytest.raises(ValueError, match="Vpeak_mV"):
        _build_adex2comp_params_from_neuron_dicts(
            ("E",),
            [{"Vpeak_mV": -10.0}],
            [{"Cs_pF": 100.0, "Cd_pF": 50.0, "gLs_nS": 5.0, "gLd_nS": 2.0, "gc_nS": 10.0, "ELs_mV": -5.0}],
            jnp.float32,
        )


def test_adex2comp_matched_alpha_one_requires_zero_gc():
    with pytest.raises(ValueError, match="g_c_nS"):
        _build_adex2comp_params_from_neuron_dicts(
            ("E",),
            [{}],
            [{"alpha_soma": 1.0, "g_c_nS": 10.0}],
            jnp.float32,
        )


@pytest.mark.parametrize("bad", BAD_SCALARS)
def test_adex2comp_scalar_guard_matrix(bad):
    # Bypass Configuration.cell_params JSON check to exercise _refuse_adex2comp_cell_params directly.
    cfg = SimpleNamespace(
        networks=[{"n": 2, "cell_types": {"E": 1.0}}],
        metadata={"circuit": {"cell_params": [{"selector": {"cell_type": "E"}, "params": {"C_pF": bad}}]}},
    )
    with pytest.raises(ValueError):
        _refuse_adex2comp_cell_params(cfg)
    with pytest.raises(ValueError):
        _split_somatic_and_compartment_fields({"C_pF": bad}, where="test")


def test_adex2comp_refuse_sim_checks_dt_and_seed():
    cfg = _make_adex2comp_cfg()
    bad_dt_cfg = replace(cfg, metadata={**cfg.metadata, "dt_ms": 10**400})
    with pytest.raises(ValueError):
        refuse_adex2comp_simulation(jf.Simulation(duration_ms=5.0, dt_ms=0.1), bad_dt_cfg)
    with pytest.raises(ValueError, match="seed"):
        refuse_adex2comp_simulation(jf.Simulation(duration_ms=5.0, dt_ms=0.1, seed=True), cfg)


def test_adex2comp_positions_target_compartment_dtype_and_copy():
    if not jax.config.read("jax_enable_x64"):
        with pytest.raises(ValueError, match="jax_enable_x64"):
            construct_adex2comp_model(_make_adex2comp_cfg(dtype="float64"))

    cfg = _make_adex2comp_cfg()
    rows = [
        {"neuron_id": i, "area": "V1", "layer": "L4", "cell_type": ct}
        for i, ct in enumerate(("E", "E", "PV", "PV"))
    ]
    good_pos = np.zeros((4, 3), dtype=np.float64)
    model = construct_adex2comp_model(cfg, neuron_rows=rows, positions=good_pos)
    assert model.params["positions"].dtype == jnp.float32

    with pytest.raises(ValueError):
        construct_adex2comp_model(cfg, neuron_rows=rows, positions=np.full((4, 3), np.nan))
    with pytest.raises(ValueError):
        construct_adex2comp_model(cfg, neuron_rows=rows, positions=np.zeros((4, 3), dtype=bool))
    with pytest.raises(ValueError):
        construct_adex2comp_model(cfg, neuron_rows=rows, positions=np.zeros((4, 3), dtype=np.complex128))
    with pytest.raises(ValueError):
        construct_adex2comp_model(
            cfg,
            neuron_rows=rows,
            positions=[[1.0, True, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        )

    # Bypass Configuration.connections validation to exercise _construct_adex2comp.py directly.
    base_meta = dict(cfg.metadata)
    base_circuit = dict(base_meta["circuit"])
    bad_conns = [dict(c) for c in base_circuit["connections"]]
    bad_conns[0]["target_compartment"] = "axon"
    base_circuit["connections"] = bad_conns
    base_meta["circuit"] = base_circuit
    bad_tc_cfg = replace(cfg, metadata=base_meta)
    with pytest.raises(ValueError, match="target_compartment"):
        construct_adex2comp_model(bad_tc_cfg)

    with pytest.raises(ValueError):
        adex2comp_kernel_args(construct_adex2comp_model(_make_adex2comp_cfg(with_edge=False)), dt_ms=True)

    kw = adex2comp_kernel_args(model, dt_ms=0.1)
    assert kw["edge_pre"].size > 0
    orig = kw["edge_pre"].copy()
    kw["edge_pre"][0] = 999
    assert np.array_equal(model.static["adex2comp"]["pre"], orig)


def test_adex2comp_post_cast_underflow_and_overflow():
    with pytest.raises(ValueError):
        _build_adex2comp_params_from_neuron_dicts(
            ("E",),
            [{}],
            [{"Cs_pF": 1e-50, "Cd_pF": 0.0, "gLs_nS": 5.0, "gLd_nS": 0.0, "gc_nS": 0.0}],
            jnp.float32,
        )
    with pytest.raises(ValueError):
        _build_adex2comp_params_from_neuron_dicts(
            ("E",),
            [{"EL_mV": 1e40}],
            [{"alpha_soma": 1.0, "g_c_nS": 0.0}],
            jnp.float32,
        )


# ---- HH ----


@pytest.mark.parametrize("bad_n", [True, False, np.bool_(True), 3.9, "5", 0, -2])
def test_hh_population_refuses_bad_n(bad_n):
    cfg = SimpleNamespace(networks=[{"n": bad_n, "cell_types": {"E": 1.0}}])
    with pytest.raises(ValueError):
        _hh_population(cfg)


@pytest.mark.parametrize("bad_w", BAD_SCALARS)
def test_hh_rules_scalar_guard_matrix_on_weight(bad_w):
    cfg = SimpleNamespace(
        metadata={
            "circuit": {
                "connections": [{"name": "ee", "mechanism": "ampa", "weight": bad_w}]
            }
        }
    )
    with pytest.raises(ValueError):
        _hh_rules(cfg, ["ampa"])


def _cfg_with_hh_weight(weight):
    base = _make_hh_cfg(weight=1.0)
    meta = dict(base.metadata)
    circuit = dict(meta["circuit"])
    conns = [dict(c) for c in circuit["connections"]]
    conns[0]["weight"] = weight
    circuit["connections"] = conns
    meta["circuit"] = circuit
    return replace(base, metadata=meta)


def test_hh_rules_handles_dict_weight_spec():
    cfg = _cfg_with_hh_weight({"mode": "scalar", "value": 1.5})
    rules = _hh_rules(cfg, ["ampa"])
    assert len(rules) == 1
    model = construct_hh_model(cfg)
    np.testing.assert_allclose(model.static["hh"]["weight"], 1.5)

    neg_cfg = _cfg_with_hh_weight({"mode": "scalar", "value": -1.0})
    with pytest.raises(ValueError, match="weight"):
        construct_hh_model(neg_cfg)


@pytest.mark.parametrize("bad", BAD_SCALARS)
def test_hh_gate_init_and_dt_ms_scalar_guard_matrix(bad):
    cfg = _make_hh_cfg()
    with pytest.raises(ValueError):
        construct_hh_model(cfg, gate_init=bad)
    model = construct_hh_model(cfg)
    with pytest.raises(ValueError):
        hh_kernel_args(model, dt_ms=bad)


def test_hh_dtype_guard_and_kernel_args_copy():
    if not jax.config.read("jax_enable_x64"):
        with pytest.raises(ValueError, match="jax_enable_x64"):
            construct_hh_model(_make_hh_cfg(dtype="float64"))

    morph = HHMorphology(parents=(-1, 0), length_um=(20.0, 40.0), radius_um=(5.0, 2.0), ra_ohmcm=100.0)
    model = construct_hh_model(_make_hh_cfg(), morphology=morph)
    kw = hh_kernel_args(model, dt_ms=0.1)
    for k, sk in (
        ("edge_pre", "pre"),
        ("edge_post", "post"),
        ("edge_receptor", "receptor"),
        ("edge_weight", "weight"),
        ("edge_pre_comp", "edge_pre_comp"),
        ("edge_post_comp", "edge_post_comp"),
        ("stim_comp", "stim_comp"),
        ("record_comp", "record_comp"),
    ):
        arr = kw[k]
        if arr.size:
            orig = arr.copy()
            arr[0] = arr[0] + 1
            assert np.array_equal(model.static["hh"][sk], orig)


# ---- Jansen-Rit ----


@pytest.mark.parametrize("bad", BAD_SCALARS + (0.0, -0.1, float("nan"), float("inf")))
def test_jr_drive_array_refuses_bad_dt_and_hold(bad):
    with pytest.raises(ValueError):
        jansen_rit_drive_array({"low": 100.0, "high": 200.0, "hold_ms": 2.0}, seed=0, column=0, n_steps=10, dt_ms=bad)
    with pytest.raises(ValueError):
        jansen_rit_drive_array({"low": 100.0, "high": 200.0, "hold_ms": bad}, seed=0, column=0, n_steps=10, dt_ms=0.1)


@pytest.mark.parametrize("bad_steps", [True, False, np.bool_(True), 1.5, "5", 0, -1])
def test_jr_drive_array_refuses_bad_n_steps(bad_steps):
    with pytest.raises(ValueError):
        jansen_rit_drive_array({"low": 100.0, "high": 200.0, "hold_ms": 2.0}, seed=0, column=0, n_steps=bad_steps, dt_ms=0.1)


@pytest.mark.parametrize("bad_seed", [True, False, np.bool_(True), 1.5, "0"])
def test_jr_drive_array_refuses_bad_seed(bad_seed):
    with pytest.raises(ValueError):
        jansen_rit_drive_array({"low": 100.0, "high": 200.0, "hold_ms": 2.0}, seed=bad_seed, column=0, n_steps=10, dt_ms=0.1)


def test_jr_column_count_refuses_bool_cell_type_value():
    cfg_bool = SimpleNamespace(networks=[{"n": 2, "cell_types": {"column": True}}])
    with pytest.raises(ValueError, match="cell_types"):
        _column_count(cfg_bool)
    cfg_ok = SimpleNamespace(networks=[{"n": 2, "cell_types": {"column": np.float64(1.0)}}])
    assert _column_count(cfg_ok) == 2


def test_jr_refuse_sim_and_dtype_guard():
    cfg = jf.configuration().network(name="JR", kind="population", n=1).emitter(family="jansen_rit")
    bad_cfg = replace(cfg, metadata={**cfg.metadata, "dt_ms": 10**400})
    with pytest.raises(ValueError):
        refuse_jansen_rit_simulation(jf.Simulation(duration_ms=10.0, dt_ms=0.1), bad_cfg)
    if not jax.config.read("jax_enable_x64"):
        with pytest.raises(ValueError, match="jax_enable_x64"):
            construct_jansen_rit_model(replace(cfg, metadata={**cfg.metadata, "dtype": "float64"}))


# ---- Rate ----


@pytest.mark.parametrize("bad", BAD_SCALARS)
def test_rate_checked_scalar_guard_matrix(bad):
    with pytest.raises(ValueError):
        _checked_rate_scalar("tau_ms", bad)
    with pytest.raises(ValueError):
        check_rate_params({"tau_ms": bad})


@pytest.mark.parametrize("good", [np.float32(2.5), np.float64(2.5), np.int64(2), np.int32(2)])
def test_rate_checked_scalar_accepts_numpy_reals(good):
    assert _checked_rate_scalar("tau_ms", good) == float(good)
