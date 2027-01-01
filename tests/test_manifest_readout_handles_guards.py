"""Regression tests for manifest, readout, and parameter-handle guards."""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne._model_manifest import manifest as _manifest_impl
from jaxfne._param_handles import list_parameters
from jaxfne._signals import Signals


def _izh_model(n: int = 8):
    cfg = (
        jtfne.configuration()
        .network(name="V1", kind="cortical_column", n=n, cell_types={"E": 1.0})
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(
            domain="laminar_column",
            conductivity="proxy",
            boundary="mean_zero_neumann",
            gauge="mean_zero",
        )
        .probe(name="laminar_probe", modes=["spikes", "V_m", "CSD", "LFP"])
    )
    return jtfne.construct(cfg)


def _adex_model():
    cfg = (
        jtfne.Configuration()
        .network(name="adex8", n=8, cell_types={"E": 0.75, "PV": 0.25})
        .emitter(family="adex", adex_decay="exp")
        .mechanisms(name="ampa", kind="receptor", params={"tau_ms": 2.0, "reversal_mV": 0.0})
        .mechanisms(name="gaba", kind="receptor", params={"tau_ms": 8.0, "reversal_mV": -80.0})
        .connections(
            name="e_e",
            source={"cell_type": "E"},
            target={"cell_type": "E"},
            probability=0.5,
            weight=0.5,
            mechanism="ampa",
            delay_ms=2.0,
            sampling="bernoulli",
        )
        .connections(
            name="e_pv",
            source={"cell_type": "E"},
            target={"cell_type": "PV"},
            probability=0.5,
            weight=1.0,
            mechanism="ampa",
            delay_ms=1.0,
            sampling="bernoulli",
        )
        .connectivity(edge_seed=11)
    )
    return jtfne.construct(cfg)


def _adex2comp_model():
    cfg = (
        jtfne.Configuration()
        .network(name="adex2c", n=8, cell_types={"E": 0.5, "PV": 0.5})
        .emitter(family="adex2comp", adex_decay="exp")
        .runtime(seed=0)
        .cell_params({"cell_type": "E"}, {"alpha_soma": 0.5, "g_c_nS": 10.0})
        .cell_params({"cell_type": "PV"}, {"alpha_soma": 0.5, "g_c_nS": 10.0})
        .mechanisms(name="AMPA", kind="receptor", params={"tau_ms": 5.0, "reversal_mV": 0.0})
        .connections(
            name="ee",
            source={"cell_type": "E"},
            target={"cell_type": "E"},
            mechanism="AMPA",
            weight=0.4,
            probability=1.0,
            delay_ms=1.0,
        )
    )
    return jtfne.construct(cfg)


def _hh_model():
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


def _jansen_rit_model():
    cfg = (
        jtfne.configuration()
        .network(name="JR", kind="population", n=1)
        .emitter(family="jansen_rit", jansen_rit_params={"C": 135.0})
    )
    return jtfne.construct(cfg)


def _edge_list_izh_model(n: int = 8):
    model = _izh_model(n)
    emitter = replace(model.params["emitter"], W=jnp.zeros((0, 0), dtype=model.params["emitter"].W.dtype))
    params = dict(model.params)
    params["emitter"] = emitter
    return jtfne.Model(cfg=model.cfg, params=params, static=dict(model.static))


# ---------------------------------------------------------------------------
# _model_manifest.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "builder,public_allowed",
    [
        (_hh_model, True),
        (_jansen_rit_model, False),
        (_adex_model, False),
        (_adex2comp_model, False),
    ],
    ids=["hh", "jansen_rit", "adex", "adex2comp"],
)
def test_manifest_succeeds_when_edge_list_is_none(builder, public_allowed):
    model = builder()
    assert "edge_list" in model.params and model.params["edge_list"] is None
    if public_allowed:
        mf = model.manifest()
    else:
        with pytest.raises(NotImplementedError):
            model.manifest()
        mf = _manifest_impl(model)
    bm = mf["backend_metadata"]
    assert bm["available_edge_list"] is False
    assert bm["used_recurrent_backend"] == "dense"
    assert "edge_count" not in bm
    assert "executed_delay" not in mf


def test_manifest_source_geometry_returns_copy():
    geom = jtfne.laminar_source_geometry(
        [
            jtfne.LaminarPopulation(
                name="E",
                cell_type="excitatory",
                layer="L4",
                depth_min=0.4,
                depth_max=0.6,
                n_units=4,
            ),
            jtfne.LaminarPopulation(
                name="I",
                cell_type="inhibitory",
                layer="L4",
                depth_min=0.4,
                depth_max=0.6,
                n_units=4,
            ),
        ]
    )
    cfg = (
        jtfne.configuration()
        .network(name="V1", kind="cortical_column", n=8)
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann")
        .probe(name="laminar_probe", n_contacts=16)
    )
    model = jtfne.construct(cfg, geometry=geom)
    mf = model.manifest()
    mf["source_geometry"]["n_units_total"] = -999
    if "area_labels" in mf["source_geometry"] and isinstance(mf["source_geometry"]["area_labels"], list):
        mf["source_geometry"]["area_labels"].append("mutated")
    assert model.static["geometry"]["n_units_total"] == 8
    if "area_labels" in model.static["geometry"]:
        assert "mutated" not in model.static["geometry"]["area_labels"]


def test_manifest_nonfinite_delay_reported_as_unknown(monkeypatch):
    model = _izh_model()
    edge_list = model.params["edge_list"]
    monkeypatch.setattr(
        "jaxfne.emitters.resolve_edge_delay_steps",
        lambda edges: jnp.full((edge_list.n_edges,), jnp.nan, dtype=jnp.float32),
    )
    mf = model.manifest()
    assert "unknown" in mf["executed_delay"]
    assert "non-finite" in mf["executed_delay"]["unknown"].lower()


# ---------------------------------------------------------------------------
# _model_readout.py
# ---------------------------------------------------------------------------


def test_run_receipt_guards_none_runtime_and_none_seed():
    model = _izh_model()
    sim = jtfne.simulation(duration_ms=5.0, dt_ms=0.5, seed=0)
    sig = model.simulate(sim)
    sig_none_rt = replace(sig, metadata={**sig.metadata, "runtime": None, "seed": 7})
    assert model.run_receipt(sig_none_rt).simulation["seed"] == 7

    sig_none_seed = replace(sig, metadata={**sig.metadata, "runtime": {"seed": None}, "seed": None})
    assert model.run_receipt(sig_none_seed).simulation["seed"] == 0


@pytest.mark.parametrize(
    "metric,expected_status",
    [
        ("csd_abs_mean", "empty_contact_slice"),
        ("lfp_abs_mean", "empty_contact_slice"),
    ],
)
def test_compute_readout_empty_contact_slice_returns_none(metric, expected_status):
    model = _izh_model()
    sim = jtfne.simulation(duration_ms=10.0, dt_ms=0.5, seed=0)
    sig = model.simulate(sim)
    spec = jtfne.readout_spec("empty_c", metric, n_contacts_slice=(2, 2))
    res = model.compute_readout(sig, [spec])[0]
    assert res.value is None
    assert res.status == expected_status


@pytest.mark.parametrize("metric", ["spike_rate_hz", "spike_count", "mean_V_m", "source_abs_mean"])
def test_compute_readout_empty_array_returns_empty_data(metric):
    model = _izh_model()
    empty_sig = Signals(
        time_ms=jnp.zeros((0,), dtype=jnp.float32),
        V_m=jnp.zeros((0, 8), dtype=jnp.float32),
        spikes=jnp.zeros((0, 8), dtype=jnp.float32),
        sources=jnp.zeros((0, 8), dtype=jnp.float32),
        field=None,
        metadata={"dt_ms": 0.5},
    )
    res = model.compute_readout(empty_sig, [jtfne.readout_spec("e", metric)])[0]
    assert res.value is None
    assert res.status == "empty_data"


def test_compute_readout_single_step_uses_metadata_dt_ms():
    model = _izh_model()
    sig = Signals(
        time_ms=jnp.asarray([0.0], dtype=jnp.float32),
        V_m=jnp.zeros((1, 4), dtype=jnp.float32),
        spikes=jnp.ones((1, 4), dtype=jnp.float32),
        sources=None,
        field=None,
        metadata={"dt_ms": 0.5},
    )
    res = model.compute_readout(sig, [jtfne.readout_spec("r", "spike_rate_hz")])[0]
    assert res.status == "computed"
    assert res.value == pytest.approx(2000.0)


@pytest.mark.parametrize(
    "time_ms,meta_dt",
    [
        ([0.0, 0.0], 0.5),
        ([1.0, 0.5], 0.5),
        ([0.0, float("nan")], 0.5),
        ([0.0, float("inf")], 0.5),
        ([0.0], 0.0),
        ([0.0], -1.0),
        ([0.0], float("nan")),
        ([0.0], float("inf")),
    ],
)
def test_compute_readout_rejects_invalid_dt_ms(time_ms, meta_dt):
    model = _izh_model()
    sig = Signals(
        time_ms=jnp.asarray(time_ms, dtype=jnp.float32),
        V_m=jnp.zeros((len(time_ms), 4), dtype=jnp.float32),
        spikes=jnp.zeros((len(time_ms), 4), dtype=jnp.float32),
        sources=None,
        field=None,
        metadata={"dt_ms": meta_dt},
    )
    with pytest.raises(ValueError, match="dt_ms"):
        model.compute_readout(sig, [jtfne.readout_spec("r", "spike_rate_hz")])


# ---------------------------------------------------------------------------
# _param_handles.py
# ---------------------------------------------------------------------------


def test_edge_store_handles_edge_list_none_with_placeholder_w():
    model = _izh_model()
    emitter = replace(model.params["emitter"], W=jnp.zeros((0, 0), dtype=model.params["emitter"].W.dtype))
    params = dict(model.params)
    params["emitter"] = emitter
    params["edge_list"] = None
    m = jtfne.Model(cfg=model.cfg, params=params, static=dict(model.static))
    got = jtfne.get_parameter(m, "edges.weight[all]")
    assert got.shape == (0, 0)


_BAD_SCALAR_VALUES = [
    True,
    np.bool_(True),
    jnp.bool_(True),
    np.array(True),
    np.array([1.0]),
    10**400,
    1 + 2j,
    b"12",
    bytearray(b"12"),
]

_BAD_NON_ARRAY_VALUES = [v for v in _BAD_SCALAR_VALUES if not isinstance(v, np.ndarray) or v.ndim == 0]


@pytest.mark.parametrize("bad", _BAD_SCALAR_VALUES)
def test_set_parameter_rejects_bad_scalar_values_on_scalar_cell(bad):
    model = _izh_model()
    with pytest.raises(ValueError):
        jtfne.set_parameter(model, "cells.izhikevich.source_scale[all]", bad)


@pytest.mark.parametrize("bad", _BAD_NON_ARRAY_VALUES)
def test_set_parameter_rejects_bad_values_on_vector_cell_drive_and_dense_w(bad):
    model = _izh_model()
    for path in ("cells.izhikevich.a[all]", "drive.E.rate", "edges.weight[all]"):
        with pytest.raises(ValueError):
            jtfne.set_parameter(model, path, bad)


@pytest.mark.parametrize("bad", _BAD_NON_ARRAY_VALUES)
def test_set_parameter_rejects_bad_values_on_edge_list_and_adex_edges(bad):
    for builder in (_edge_list_izh_model, _adex_model):
        model = builder()
        with pytest.raises(ValueError):
            jtfne.set_parameter(model, "edges.weight[all]", bad)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), -0.5])
def test_set_edge_parameter_rejects_nonfinite_and_negative_magnitude(bad):
    for builder in (_edge_list_izh_model, _adex_model):
        model = builder()
        with pytest.raises(ValueError):
            jtfne.set_parameter(model, "edges.weight[all]", bad)


def test_set_edge_parameter_rejects_nonfinite_vector_and_negative_adex_vector():
    el_model = _edge_list_izh_model()
    n_el = jtfne.get_parameter(el_model, "edges.weight[all]").shape[0]
    bad_vec = np.ones(n_el, dtype=float)
    bad_vec[0] = np.nan
    with pytest.raises(ValueError):
        jtfne.set_parameter(el_model, "edges.weight[all]", bad_vec)

    adex_model = _adex_model()
    n_adex = jtfne.get_parameter(adex_model, "edges.weight[all]").shape[0]
    neg_vec = np.ones(n_adex, dtype=float)
    neg_vec[0] = -1.0
    with pytest.raises(ValueError):
        jtfne.set_parameter(adex_model, "edges.weight[all]", neg_vec)
    bad_adex_vec = np.ones(n_adex, dtype=float)
    bad_adex_vec[0] = np.inf
    with pytest.raises(ValueError):
        jtfne.set_parameter(adex_model, "edges.weight[all]", bad_adex_vec)


def test_set_parameter_cell_drive_and_dense_w_reject_nonfinite():
    model = _izh_model()
    for path in (
        "cells.izhikevich.source_scale[all]",
        "cells.izhikevich.a[all]",
        "drive.E.rate",
        "edges.weight[all]",
    ):
        for bad in (float("nan"), float("inf")):
            with pytest.raises(ValueError):
                jtfne.set_parameter(model, path, bad)


def test_set_parameter_preserves_jax_grad_tracers():
    model = _izh_model()

    def loss_scalar(s):
        updated = jtfne.set_parameter(model, "cells.izhikevich.source_scale[all]", s)
        return jnp.sum(updated.params["emitter"].source_scale ** 2)

    assert float(jax.grad(loss_scalar)(jnp.asarray(2.0))) == pytest.approx(4.0)

    def loss_vec(a):
        updated = jtfne.set_parameter(model, "cells.izhikevich.a[0:2]", a)
        return jnp.sum(updated.params["emitter"].a[:2] ** 2)

    g = jax.grad(loss_vec)(jnp.asarray([1.0, 2.0]))
    np.testing.assert_allclose(np.asarray(g), [2.0, 4.0])

    def loss_dense(gain):
        updated = jtfne.set_parameter(model, "edges.weight[all]", gain)
        return jnp.sum(updated.params["emitter"].W)

    assert np.isfinite(float(jax.grad(loss_dense)(jnp.asarray(1.5))))


def test_empty_slices_rejected_on_cells_and_edges():
    izh = _izh_model()
    with pytest.raises(ValueError, match="empty"):
        jtfne.get_parameter(izh, "cells.izhikevich.a[2:2]")
    with pytest.raises(ValueError, match="empty"):
        jtfne.set_parameter(izh, "cells.izhikevich.a[0:0]", 0.02)

    adex = _adex_model()
    with pytest.raises(ValueError, match="empty"):
        jtfne.get_parameter(adex, "edges.weight[1:1]")


def test_list_parameters_guards_negative_receptor_index():
    model = _adex_model()
    static = dict(model.static)
    adex = dict(static["adex"])
    rec = np.asarray(adex["receptor"], dtype=np.int64).copy()
    rec[0] = -1
    adex["receptor"] = rec
    adex["receptor_names"] = ("ampa", "gaba")
    static["adex"] = adex
    m = jtfne.Model(cfg=model.cfg, params=dict(model.params), static=static)
    paths = [e["path"] for e in list_parameters(m)]
    assert "edges.weight[receptor=-1]" in paths
    assert "edges.weight[receptor=gaba]" not in paths


@pytest.mark.parametrize(
    "meta_dt",
    [
        True,
        False,
        np.bool_(True),
        jnp.bool_(True),
        np.array(True),
        np.array([0.5]),
        "0.5",
        b"0.5",
        bytearray(b"0.5"),
        1 + 2j,
        10**400,
    ],
)
def test_compute_readout_rejects_bad_metadata_dt_ms_scalar_matrix(meta_dt):
    model = _izh_model()
    sig = Signals(
        time_ms=jnp.asarray([0.0], dtype=jnp.float32),
        V_m=jnp.zeros((1, 4), dtype=jnp.float32),
        spikes=jnp.zeros((1, 4), dtype=jnp.float32),
        sources=None,
        field=None,
        metadata={"dt_ms": meta_dt},
    )
    with pytest.raises(ValueError, match="dt_ms"):
        model.compute_readout(sig, [jtfne.readout_spec("r", "spike_rate_hz")])


@pytest.mark.parametrize(
    "bad",
    [
        [1.0, True],
        (1.0, False),
        [[1.0, True]],
        [1.0, np.bool_(True)],
        [1.0, jnp.bool_(True)],
        [1.0, np.array(True)],
        [1.0, "2.0"],
        [1.0, b"2.0"],
        [1.0, bytearray(b"2.0")],
        [1.0, memoryview(b"12")],
        [1.0, 1 + 2j],
        memoryview(b"12"),
        np.array([np.datetime64("2020-01-01")]),
        np.array([np.timedelta64(1, "ms")]),
    ],
)
def test_set_parameter_rejects_bad_sequences_memoryview_and_temporal_dtypes(bad):
    model = _izh_model()
    with pytest.raises(ValueError):
        jtfne.set_parameter(model, "cells.izhikevich.a[0:2]", bad)
    el_model = _edge_list_izh_model()
    with pytest.raises(ValueError):
        jtfne.set_parameter(el_model, "edges.weight[0:2]", bad)
