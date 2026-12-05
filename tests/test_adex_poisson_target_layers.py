"""Tests for optional ``target_layers`` on AdEx ``Simulation(poisson_drive=...)`` (A02)."""

from __future__ import annotations

import numpy as np
import pytest

import jaxfne as jf
from jaxfne import neuronal_tensor as nt


def _multilayer_adex_model(*, v1_layers=("L2/3", "L4", "L5", "L6"), with_v2: bool = False):
    types = [nt.NeuronType.make(name, emitter="adex") for name in ("E", "PV", "SOM")]
    ampa = nt.StaticParams(dT_ms=5.0, reversal_potentials_mV={"AMPA": 0.0})
    layers_v1 = [
        nt.Layer(name=lyr, n_neurons=10, neuron_types=types) for lyr in v1_layers
    ]
    conn_v1 = [
        nt.InterConnection(
            source_layer=v1_layers[0],
            source_neuron_type="E",
            target_layer=v1_layers[0],
            target_neuron_type="E",
            mechanism="AMPA",
            static=ampa,
            delay_ms=1.0,
        )
    ]
    areas = [nt.Area(name="V1", layers=layers_v1, inter_connections=conn_v1)]
    if with_v2:
        layers_v2 = [
            nt.Layer(name=lyr, n_neurons=10, neuron_types=types)
            for lyr in ("L2", "L3", "L4")
        ]
        conn_v2 = [
            nt.InterConnection(
                source_layer="L2",
                source_neuron_type="E",
                target_layer="L2",
                target_neuron_type="E",
                mechanism="AMPA",
                static=ampa,
                delay_ms=1.0,
            )
        ]
        areas.append(nt.Area(name="V2", layers=layers_v2, inter_connections=conn_v2))
    tensor = nt.NeuronalTensor(name="a02_test", areas=areas)
    runtime = nt.RuntimeConfiguration(
        seed=0, duration_ms=100.0, dt_ms=0.1, emitter="adex", adex_decay="exp"
    )
    return jf.construct(tensor, runtime)


def _base_drive(model, **overrides):
    drive = {
        "n_sources": 200,
        "rate_hz": 12.0,
        "weight_nS": 4.0,
        "mechanism": model.static["adex"]["receptor_names"][0],
        "target_cell_types": ["E"],
        "delay_ms": 1.0,
        "seed": 7,
    }
    drive.update(overrides)
    return drive


def test_single_layer_target_drives_only_l4_and_records_metadata():
    model = _multilayer_adex_model()
    rows = model.static["neuron_metadata"]
    l4_e = [i for i, r in enumerate(rows) if r["layer"] == "L4" and r["cell_type"] == "E"]
    non_l4 = [i for i, r in enumerate(rows) if r["layer"] != "L4"]

    sim = jf.Simulation(
        duration_ms=100.0,
        dt_ms=0.1,
        poisson_drive=_base_drive(model, target_layers=["L4"]),
    )
    sig = model.simulate(sim)
    spk = np.asarray(sig.spikes)
    assert spk[:, l4_e].sum() > 0
    assert spk[:, non_l4].sum() == 0
    assert sig.metadata["poisson_drive"]["target_layers"] == ["L4"]
    xsrc = jf.inputs.compile_poisson_sources(_base_drive(model, target_layers=["L4"]))
    assert dict(xsrc[0].schedule)["target_layers"] == ("L4",)
    rt = jf.inputs.compile_poisson_sources_from_signals_metadata(sig.metadata)
    assert dict(rt[0].schedule)["target_layers"] == ("L4",)


def test_list_drive_disjoint_layers_same_cell_type():
    model = _multilayer_adex_model()
    rows = model.static["neuron_metadata"]
    l4_e = [i for i, r in enumerate(rows) if r["layer"] == "L4" and r["cell_type"] == "E"]
    l23_e = [i for i, r in enumerate(rows) if r["layer"] == "L2/3" and r["cell_type"] == "E"]
    l56 = [i for i, r in enumerate(rows) if r["layer"] in ("L5", "L6")]

    sim = jf.Simulation(
        duration_ms=100.0,
        dt_ms=0.1,
        poisson_drive=[
            _base_drive(model, target_layers=["L4"], rate_hz=15.0, seed=1),
            _base_drive(model, target_layers=["L2/3"], rate_hz=10.0, seed=2),
        ],
    )
    sig = model.simulate(sim)
    spk = np.asarray(sig.spikes)
    assert spk[:, l4_e].sum() > 0
    assert spk[:, l23_e].sum() > 0
    assert spk[:, l56].sum() == 0
    entries = sig.metadata["poisson_drive"]["entries"]
    assert [e["target_layers"] for e in entries] == [["L4"], ["L2/3"]]


def test_list_drive_overlapping_layers_refused():
    model = _multilayer_adex_model()
    sim = jf.Simulation(
        duration_ms=100.0,
        dt_ms=0.1,
        poisson_drive=[
            _base_drive(model, target_layers=["L4"], seed=1),
            _base_drive(model, target_layers=["L4", "L5"], seed=2),
        ],
    )
    with pytest.raises(ValueError, match="poisson_drive"):
        model.simulate(sim)


def test_superficial_area_local_layer_resolution():
    model = _multilayer_adex_model(with_v2=True)
    rows = model.static["neuron_metadata"]
    sup_e = [
        i
        for i, r in enumerate(rows)
        if r["layer"] in ("L2/3", "L2", "L3") and r["cell_type"] == "E"
    ]
    deep = [i for i, r in enumerate(rows) if r["layer"] not in ("L2/3", "L2", "L3")]

    sim = jf.Simulation(
        duration_ms=100.0,
        dt_ms=0.1,
        poisson_drive=_base_drive(model, target_layers=["L2/3"]),
    )
    sig = model.simulate(sim)
    spk = np.asarray(sig.spikes)
    assert spk[:, sup_e].sum() > 0
    assert spk[:, deep].sum() == 0


@pytest.mark.parametrize(
    "bad_layers",
    ["L4", [], [123], [""], ["   "], ["L9"], ["L4", "L9_typo"]],
)
def test_invalid_or_empty_target_layers_refused(bad_layers):
    model = _multilayer_adex_model()
    sim = jf.Simulation(
        duration_ms=100.0,
        dt_ms=0.1,
        poisson_drive=_base_drive(model, target_layers=bad_layers),
    )
    with pytest.raises(ValueError, match="poisson_drive"):
        model.simulate(sim)


def test_omitted_vs_none_target_layers_bit_identical():
    model = _multilayer_adex_model()
    sig_omitted = model.simulate(
        jf.Simulation(duration_ms=100.0, dt_ms=0.1, poisson_drive=_base_drive(model))
    )
    sig_none = model.simulate(
        jf.Simulation(
            duration_ms=100.0,
            dt_ms=0.1,
            poisson_drive=_base_drive(model, target_layers=None),
        )
    )
    np.testing.assert_array_equal(np.asarray(sig_omitted.spikes), np.asarray(sig_none.spikes))
    np.testing.assert_array_equal(np.asarray(sig_omitted.V_m), np.asarray(sig_none.V_m))
    assert "target_layers" not in sig_omitted.metadata["poisson_drive"]
    assert "target_layers" not in sig_none.metadata["poisson_drive"]


def test_none_layer_metadata_does_not_match_string_none():
    model = _multilayer_adex_model()
    for row in model.static["neuron_metadata"]:
        if row["layer"] == "L4":
            row["layer"] = None
    sim = jf.Simulation(
        duration_ms=100.0,
        dt_ms=0.1,
        poisson_drive=_base_drive(model, target_layers=["None"]),
    )
    with pytest.raises(ValueError, match="poisson_drive"):
        model.simulate(sim)


def test_current_route_refuses_target_layers():
    cfg = (
        jf.Configuration()
        .network(n=10, cell_types={"E": 1.0})
        .emitter(family="izhikevich")
        .field(kind="laminar_proxy")
        .probes(["lfp"], n_contacts=2)
    )
    model = jf.construct(cfg)
    sim = jf.Simulation(
        duration_ms=20.0,
        dt_ms=0.5,
        poisson_drive={
            "rate_hz": 10.0,
            "amplitude": 1.0,
            "target": "all",
            "seed": 0,
            "target_layers": ["L4"],
        },
    )
    with pytest.raises(ValueError, match="poisson_drive"):
        model.simulate(sim)
