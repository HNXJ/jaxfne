"""Regression tests for 4-class AdEx VIP defaults and P-056 matched controls (A03)."""

from __future__ import annotations

import numpy as np

import jaxfne as jf
from jaxfne._construct_adex import (
    adex_external_drive_kwargs,
    adex_kernel_args,
    construct_adex_model,
)
from jaxfne.emitters_adex import (
    ADEX_CELL_TYPE_DEFAULTS,
    make_adex_params,
    simulate_adex_hdp_registered,
)
from jaxfne.fields.hagen2016_cells import SOURCE_BOUNDS_UM, hagen2016_cell
from jaxfne.fields.kernel_lfp import synapse_kernel, synapse_weights_in_depth_range
from jaxfne.fields.proxy import filtered_spike_source


def test_adex_four_class_vip_defaults_and_backward_compat():
    assert set(ADEX_CELL_TYPE_DEFAULTS) == {"E", "PV", "SOM", "VIP"}
    # Tahvili, Vinck & di Volo (2026) E/PV/SOM defaults preserved bit-identically.
    assert ADEX_CELL_TYPE_DEFAULTS["E"]["C_pF"] == 200.0
    assert ADEX_CELL_TYPE_DEFAULTS["PV"]["Delta_mV"] == 0.5
    assert ADEX_CELL_TYPE_DEFAULTS["SOM"]["b_pA"] == 80.0
    # Pronneke et al. (2015) Table 1 L2/3 VIP passive + threshold defaults.
    vip = ADEX_CELL_TYPE_DEFAULTS["VIP"]
    assert vip["C_pF"] == 52.9
    assert vip["gL_nS"] == 2.47
    assert vip["EL_mV"] == -66.3
    assert vip["VT_mV"] == -38.2
    p = make_adex_params(("E", "PV", "SOM", "VIP"))
    assert p.labels == ("E", "PV", "SOM", "VIP")


def test_filtered_spike_source_signs_vip_inhibitory():
    spikes = np.zeros((10, 4), dtype=np.float32)
    spikes[2, :] = 1.0
    neurons = {"cell_type": ["E", "PV", "SOM", "VIP"]}
    src, _ = filtered_spike_source(spikes, neurons=neurons, tau_ms=5.0, dt_ms=0.1)
    arr = np.asarray(src)
    assert float(arr[2, 0]) > 0.0
    assert float(arr[2, 1]) < 0.0
    assert float(arr[2, 2]) < 0.0
    assert float(arr[2, 3]) < 0.0


def test_hagen_apical_placement_avoids_whole_cell_cancellation_all_layers():
    tb = np.asarray(SOURCE_BOUNDS_UM)
    contacts = 0.5 * (tb[:-1] + tb[1:])
    kwargs = dict(
        tau_syn_ms=2.0,
        dt_ms=0.2,
        n_steps=100,
        cm_uF_cm2=1.0,
        rm_ohm_cm2=20000.0,
        ra_ohm_cm=150.0,
        radii_um=np.array([20.0, 60.0, 120.0]),
        sigma_S_m=0.3,
        min_distance_um=1.0,
    )
    for pop in ("L23E", "L4E", "L5E", "L6E"):
        cell = hagen2016_cell(pop, tb, merge=3)
        soma = float(cell.mid[0])
        w_apical = synapse_weights_in_depth_range(cell, float(tb[0]), soma - 20.0)
        k_apical = np.asarray(synapse_kernel(cell, w_apical, contacts, **kwargs))
        assert float(np.abs(k_apical).max(1).min()) > 1e-7, f"{pop} apical hit cancellation floor"

    # Negative control: whole-cell placement on L23E cancels to near-zero (< 1e-12 mV).
    l23 = hagen2016_cell("L23E", tb, merge=3)
    w_whole = synapse_weights_in_depth_range(l23, float(tb[0]), float(tb[-1]))
    k_whole = np.asarray(synapse_kernel(l23, w_whole, contacts, **kwargs))
    assert float(np.abs(k_whole).max()) < 1e-12


def test_p056_explicit_l1_four_class_engagement_and_istdp_eta_zero():
    rows = (
        [{"neuron_id": i, "area": "C", "layer": "L1", "cell_type": "VIP"} for i in range(10)]
        + [{"neuron_id": 10 + i, "area": "C", "layer": "L23", "cell_type": "E"} for i in range(30)]
        + [{"neuron_id": 40 + i, "area": "C", "layer": "L23", "cell_type": "PV"} for i in range(10)]
        + [{"neuron_id": 50 + i, "area": "C", "layer": "L23", "cell_type": "SOM"} for i in range(10)]
    )
    cfg = (
        jf.Configuration()
        .network(name="p056_unit", n=60, cell_types={"E": 0.5, "PV": 1 / 6, "SOM": 1 / 6, "VIP": 1 / 6})
        .emitter(family="adex", adex_decay="euler", adex_step_order="default")
        .mechanisms(name="ampa", kind="receptor", params={"tau_ms": 2.0, "reversal_mV": 0.0})
        .mechanisms(name="gaba", kind="receptor", params={"tau_ms": 5.0, "reversal_mV": -80.0})
        .connections(
            name="l1_vip_to_som",
            source={"cell_type": "VIP", "layer": "L1"},
            target={"cell_type": "SOM", "layer": "L23"},
            probability=0.5,
            weight=2.0,
            mechanism="gaba",
            delay_ms=1.0,
            sampling="bernoulli",
        )
        .connections(
            name="pv_to_e",
            source={"cell_type": "PV", "layer": "L23"},
            target={"cell_type": "E", "layer": "L23"},
            probability=0.5,
            weight=2.0,
            mechanism="gaba",
            delay_ms=1.0,
            sampling="bernoulli",
        )
        .connectivity(edge_seed=0)
    )
    model = construct_adex_model(cfg, neuron_rows=rows, positions=np.zeros((60, 3)))
    sim = jf.Simulation(
        duration_ms=50.0,
        dt_ms=0.1,
        poisson_drive={
            "n_sources": 100,
            "rate_hz": 20.0,
            "weight_nS": 3.0,
            "mechanism": "ampa",
            "target_cell_types": ["VIP"],
            "target_layers": ["L1"],
            "delay_ms": 1.0,
            "seed": 1,
        },
    )
    kk = adex_kernel_args(model, sim.dt_ms)
    dk = adex_external_drive_kwargs(model, sim)
    w_init = np.asarray(kk["edge_weight_nS"]).copy()
    out_off = simulate_adex_hdp_registered(
        **kk,
        **dk,
        n_steps=sim.n_steps,
        dt_ms=sim.dt_ms,
        record_v=False,
        hdp_rule="istdp_vogels2011",
        hdp_rule_params={"eta": 0.0},
        plasticity_mask=np.ones_like(w_init, dtype=np.float32),
        seed=0,
        record_w_trace=False,
    )
    np.testing.assert_allclose(np.asarray(out_off["w_final_nS"]), w_init, rtol=1e-6, atol=1e-6)
    assert int(np.asarray(out_off["spikes"])[:, :10].sum()) > 0
