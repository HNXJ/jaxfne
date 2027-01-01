"""Regression tests for B50-J: LIF synaptic_gain, EdgeList optional dtypes, and non-Izhikevich util helpers."""

from __future__ import annotations

import json
import warnings
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne import neuronal_tensor as nt
from jaxfne._model_tune import _model_with_scalar_parameter
from jaxfne.emitters import EdgeList, resolve_edge_weight
from jaxfne.emitters_adex import AdExParams
from jaxfne.emitters_adex2comp import AdEx2CompParams
from jaxfne.emitters_hh import HHParams
from jaxfne.emitters_lif import LIFNetworkParams


def _izhi_model(n: int = 8):
    cfg = (
        jtfne.Configuration()
        .runtime(seed=1, dtype="float32", duration_ms=10.0, dt_ms=0.5, recurrent_backend="edge_list")
        .column(name="c", layers=["L4"], n=n)
        .cell_types({"E": 1.0})
        .set_emitter("izhikevich", "cortical_eig")
        .probes(["spikes"])
    )
    return jtfne.construct(cfg)


def _lif_model(n: int = 6):
    conn = nt.InterConnection(
        source_layer="L4",
        source_neuron_type="E",
        target_layer="L4",
        target_neuron_type="E",
        mechanism="AMPA",
        static=nt.StaticParams(dT_ms=5.0),
        delay_ms=1.0,
    )
    tensor = nt.NeuronalTensor(
        name="lif-b50",
        areas=[
            nt.Area(
                name="V1",
                layers=[
                    nt.Layer(
                        name="L4",
                        n_neurons=n,
                        neuron_types=[nt.NeuronType.make("E"), nt.NeuronType.make("PV")],
                    )
                ],
                inter_connections=[conn],
            )
        ],
    )
    return jtfne.construct(
        tensor,
        nt.RuntimeConfiguration(seed=0, dt_ms=0.5, duration_ms=1.0, emitter="lif"),
    )


def _adex_model(n: int = 6):
    cfg = (
        jtfne.Configuration()
        .network(name="adex", n=n, cell_types={"E": 0.5, "PV": 0.5})
        .emitter(family="adex", adex_decay="exp")
    )
    return jtfne.construct(cfg)


def _adex2comp_model(n: int = 6):
    cfg = (
        jtfne.Configuration()
        .network(name="V1", n=n, cell_types={"E": 0.5, "PV": 0.5})
        .emitter(family="adex2comp", adex_decay="exp")
        .cell_params({"cell_type": "E"}, {"alpha_soma": 0.5, "g_c_nS": 10.0})
        .cell_params({"cell_type": "PV"}, {"alpha_soma": 1.0, "g_c_nS": 0.0})
        .runtime(seed=0)
    )
    return jtfne.construct(cfg)


def _hh_model(n: int = 4):
    cfg = (
        jtfne.configuration()
        .network(n=n, cell_types={"E": 0.5, "Ig": 0.25, "Il": 0.25})
        .emitter(family="hh")
        .mechanisms(
            name="ampa",
            kind="receptor",
            params={
                "tau_ms": 2.0,
                "reversal_mV": 0.0,
                "tau_r_ms": 0.2,
                "slope_mV": 5.0,
                "v_th_mV": -20.0,
                "s0": 0.1,
            },
        )
        .connections(
            name="e_all",
            source={"cell_type": "E"},
            target={},
            probability=None,
            weight=2.5,
            mechanism="ampa",
            sign="excitatory",
        )
        .connectivity(edge_seed=0)
    )
    return jtfne.construct(cfg)


def _jansen_rit_model(n: int = 4):
    return jtfne.construct(jtfne.configuration().network(n=n).emitter(family="jansen_rit"))


def test_synaptic_gain_on_lif_network_params():
    model = _lif_model(n=6)
    assert isinstance(model.params["emitter"], LIFNetworkParams)
    base_edges = model.params["edge_list"]
    assert base_edges.n_edges > 0
    base_w = np.asarray(
        resolve_edge_weight(
            base_edges,
            base_edges.weight.dtype,
            presynaptic_sign=model.params["emitter"].sign,
        ),
        dtype=np.float64,
    )

    scaled = _model_with_scalar_parameter(model, "synaptic_gain", 2.0)
    scaled_edges = scaled.params["edge_list"]
    scaled_w = np.asarray(
        resolve_edge_weight(
            scaled_edges,
            scaled_edges.weight.dtype,
            presynaptic_sign=scaled.params["emitter"].sign,
        ),
        dtype=np.float64,
    )
    np.testing.assert_allclose(scaled_w, base_w * 2.0, rtol=1e-6, atol=1e-6)


def test_synaptic_gain_refuses_emitter_without_v0_or_drive():
    model = _adex_model(n=6)
    with pytest.raises(ValueError, match="synaptic_gain"):
        _model_with_scalar_parameter(model, "synaptic_gain", 1.5)


def test_edge_list_optional_array_dtypes_roundtrip_x64():
    prev_x64 = bool(jax.config.read("jax_enable_x64"))
    try:
        jax.config.update("jax_enable_x64", True)
        edges = EdgeList(
            pre=jnp.asarray([0, 1], dtype=jnp.int32),
            post=jnp.asarray([1, 0], dtype=jnp.int32),
            weight=jnp.asarray([], dtype=jnp.float64),
            receptor_index=jnp.asarray([0, 1], dtype=jnp.int32),
            tau_ms=jnp.asarray([], dtype=jnp.float64),
            delay_steps=jnp.asarray([], dtype=jnp.int32),
            tau_storage="from_mechanism_table",
            delay_storage="uniform_zero",
            mechanism_tau_table=jnp.asarray([2.123456789012345, 5.987654321098765], dtype=jnp.float64),
            weight_storage="magnitude_times_presynaptic_sign",
            weight_magnitude=jnp.asarray(0.1234567890123456, dtype=jnp.float64),
            mechanism_weight_magnitude_table=jnp.asarray(
                [0.3333333333333333, 0.7777777777777778], dtype=jnp.float64
            ),
        )
        payload = json.loads(json.dumps(edges.to_dict()))
        dtypes = payload["array_dtypes"]
        assert dtypes["mechanism_tau_table"] == "float64"
        assert dtypes["weight_magnitude"] == "float64"
        assert dtypes["mechanism_weight_magnitude_table"] == "float64"

        rebuilt = EdgeList.from_dict(payload)
        assert rebuilt.mechanism_tau_table is not None
        assert rebuilt.weight_magnitude is not None
        assert rebuilt.mechanism_weight_magnitude_table is not None
        assert rebuilt.mechanism_tau_table.dtype == jnp.float64
        assert rebuilt.weight_magnitude.dtype == jnp.float64
        assert rebuilt.mechanism_weight_magnitude_table.dtype == jnp.float64
        np.testing.assert_array_equal(
            np.asarray(rebuilt.mechanism_tau_table),
            np.asarray(edges.mechanism_tau_table),
        )
        np.testing.assert_array_equal(
            np.asarray(rebuilt.weight_magnitude),
            np.asarray(edges.weight_magnitude),
        )
        np.testing.assert_array_equal(
            np.asarray(rebuilt.mechanism_weight_magnitude_table),
            np.asarray(edges.mechanism_weight_magnitude_table),
        )
    finally:
        jax.config.update("jax_enable_x64", prev_x64)


def test_edge_list_optional_array_dtypes_x32_no_warning_and_backward_compat():
    prev_x64 = bool(jax.config.read("jax_enable_x64"))
    try:
        jax.config.update("jax_enable_x64", False)
        edges = EdgeList(
            pre=jnp.asarray([0, 1], dtype=jnp.int32),
            post=jnp.asarray([1, 0], dtype=jnp.int32),
            weight=jnp.asarray([], dtype=jnp.float32),
            receptor_index=jnp.asarray([0, 1], dtype=jnp.int32),
            tau_ms=jnp.asarray([], dtype=jnp.float32),
            delay_steps=jnp.asarray([], dtype=jnp.int32),
            tau_storage="from_mechanism_table",
            delay_storage="uniform_zero",
            mechanism_tau_table=np.asarray([2.0, 5.0], dtype=np.float64),
            weight_storage="magnitude_times_presynaptic_sign",
            weight_magnitude=np.asarray(0.25, dtype=np.float64),
            mechanism_weight_magnitude_table=np.asarray([0.25, 0.5], dtype=np.float64),
        )
        payload = json.loads(json.dumps(edges.to_dict()))
        assert payload["array_dtypes"]["mechanism_tau_table"] == "float64"
        assert payload["array_dtypes"]["weight_magnitude"] == "float64"
        assert payload["array_dtypes"]["mechanism_weight_magnitude_table"] == "float64"

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rebuilt = EdgeList.from_dict(payload)
        assert not any("float64" in str(w.message) for w in caught)
        assert rebuilt.mechanism_tau_table is not None
        assert rebuilt.weight_magnitude is not None
        assert rebuilt.mechanism_weight_magnitude_table is not None
        assert rebuilt.mechanism_tau_table.dtype == jnp.float32
        assert rebuilt.weight_magnitude.dtype == jnp.float32
        assert rebuilt.mechanism_weight_magnitude_table.dtype == jnp.float32

        # Backward compatibility: old dicts lacking optional keys in array_dtypes still load.
        legacy_payload = dict(payload)
        legacy_dtypes = dict(payload["array_dtypes"])
        for k in (
            "mechanism_tau_table",
            "weight_magnitude",
            "mechanism_weight_magnitude_table",
        ):
            legacy_dtypes.pop(k)
        legacy_payload["array_dtypes"] = legacy_dtypes
        legacy_rebuilt = EdgeList.from_dict(legacy_payload)
        assert legacy_rebuilt.mechanism_tau_table is not None
        assert legacy_rebuilt.weight_magnitude is not None
        assert legacy_rebuilt.mechanism_weight_magnitude_table is not None

        # None optional fields are omitted from array_dtypes.
        plain = EdgeList(
            pre=jnp.asarray([0], dtype=jnp.int32),
            post=jnp.asarray([0], dtype=jnp.int32),
            weight=jnp.asarray([1.0], dtype=jnp.float32),
            receptor_index=jnp.asarray([0], dtype=jnp.int32),
            tau_ms=jnp.asarray([2.0], dtype=jnp.float32),
        )
        plain_dtypes = plain.to_dict()["array_dtypes"]
        for k in (
            "mechanism_tau_table",
            "weight_magnitude",
            "mechanism_weight_magnitude_table",
        ):
            assert k not in plain_dtypes
    finally:
        jax.config.update("jax_enable_x64", prev_x64)


def test_validate_model_accepts_default_non_izhi_models():
    adex = _adex_model(n=6)
    assert isinstance(adex.params["emitter"], AdExParams)
    assert bool(jnp.all(jnp.isnan(adex.params["emitter"].Vpeak_mV)))
    assert jtfne.validate_model(adex) == []

    adex2 = _adex2comp_model(n=6)
    assert isinstance(adex2.params["emitter"], AdEx2CompParams)
    assert jtfne.validate_model(adex2) == []

    lif = _lif_model(n=6)
    assert isinstance(lif.params["emitter"], LIFNetworkParams)
    assert jtfne.validate_model(lif) == []

    hh = _hh_model(n=4)
    assert isinstance(hh.params["emitter"], HHParams)
    assert jtfne.validate_model(hh) == []

    jr = _jansen_rit_model(n=4)
    assert jtfne.validate_model(jr) == []


def test_validate_model_catches_oob_edge_indices_on_lif():
    lif = _lif_model(n=6)
    edges = lif.params["edge_list"]
    n_units = lif.params["emitter"].n_neurons

    bad_pre = edges.pre.at[0].set(n_units + 5)
    bad_post = edges.post.at[0].set(-1)
    bad_model = replace(
        lif,
        params={**lif.params, "edge_list": replace(edges, pre=bad_pre, post=bad_post)},
    )
    warns = jtfne.validate_model(bad_model)
    assert any("edge_list.pre" in w and "out of bounds" in w for w in warns)
    assert any("edge_list.post" in w and "out of bounds" in w for w in warns)


def test_validate_model_catches_nonfinite_primary_param_on_non_izhi():
    lif = _lif_model(n=6)
    bad_lif = replace(
        lif,
        params={
            **lif.params,
            "emitter": replace(lif.params["emitter"], drive=lif.params["emitter"].drive.at[0].set(jnp.nan)),
        },
    )
    assert any("drive" in w and "non-finite" in w for w in jtfne.validate_model(bad_lif))

    adex = _adex_model(n=6)
    bad_adex = replace(
        adex,
        params={
            **adex.params,
            "emitter": adex.params["emitter"]._replace(C_pF=adex.params["emitter"].C_pF.at[0].set(jnp.nan)),
        },
    )
    assert any("C_pF" in w and "non-finite" in w for w in jtfne.validate_model(bad_adex))

    adex2 = _adex2comp_model(n=6)
    bad_adex2 = replace(
        adex2,
        params={
            **adex2.params,
            "emitter": adex2.params["emitter"]._replace(Cs_pF=adex2.params["emitter"].Cs_pF.at[0].set(jnp.inf)),
        },
    )
    assert any("Cs_pF" in w and "non-finite" in w for w in jtfne.validate_model(bad_adex2))

    hh = _hh_model(n=4)
    bad_hh = replace(
        hh,
        params={
            **hh.params,
            "emitter": hh.params["emitter"]._replace(
                gNa_mS_cm2=hh.params["emitter"].gNa_mS_cm2.at[0].set(jnp.nan)
            ),
        },
    )
    assert any("gNa_mS_cm2" in w and "non-finite" in w for w in jtfne.validate_model(bad_hh))


@pytest.mark.parametrize(
    ("builder", "small_kw", "large_kw"),
    [
        (_izhi_model, {"n": 4}, {"n": 8}),
        (_adex_model, {"n": 4}, {"n": 6}),
        (_adex2comp_model, {"n": 4}, {"n": 6}),
        (_lif_model, {"n": 4}, {"n": 8}),
        (_hh_model, {"n": 4}, {"n": 8}),
    ],
    ids=["IzhikevichParams", "AdExParams", "AdEx2CompParams", "LIFNetworkParams", "HHParams"],
)
def test_model_diff_reports_n_units_for_all_five_families(builder, small_kw, large_kw):
    a = builder(**small_kw)
    b = builder(**large_kw)
    diff = jtfne.model_diff(a, b)
    assert "n_units" in diff
    na, nb = diff["n_units"]
    assert na < nb
