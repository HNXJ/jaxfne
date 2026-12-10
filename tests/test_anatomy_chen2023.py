"""Tests for Chen et al. (2023) macaque cortical composition constraints."""

from __future__ import annotations

import math

import jaxfne as jtfne
from jaxfne.anatomy_chen2023 import (
    PROVENANCE,
    chen2023_area_composition,
    chen2023_smd_sst_pv_ratios,
    list_chen2023_areas,
)


def test_provenance_non_inference_flags() -> None:
    assert PROVENANCE["doi"] == "10.1016/j.cell.2023.06.009"
    assert PROVENANCE["license"] == "CC BY 4.0"
    assert PROVENANCE["constrains_synaptic_weights"] is False
    assert PROVENANCE["constrains_compartment_targeting"] is False
    assert PROVENANCE["constrains_dipole_geometry"] is False


def test_area_compositions_simplex_and_chc_shift() -> None:
    areas = list_chen2023_areas()
    assert len(areas) == 18
    for area in areas:
        for schema in ("full", "e_pv_sst_vip_other", "e_pv_sst"):
            comp = chen2023_area_composition(area, schema=schema)
            assert math.isclose(sum(comp.values()), 1.0, abs_tol=1e-12)
        base = chen2023_area_composition(area, schema="e_pv_sst_vip_other", include_chc_in_pv=False)
        plus = chen2023_area_composition(area, schema="e_pv_sst_vip_other", include_chc_in_pv=True)
        assert plus["PV"] > base["PV"]
        assert plus["Other_I"] < base["Other_I"]


def test_agranular_m_missing_and_config_integration() -> None:
    assert chen2023_smd_sst_pv_ratios("F2")["M"] is None
    assert chen2023_smd_sst_pv_ratios("F7")["M"] is None
    assert chen2023_smd_sst_pv_ratios("V1")["M"] < chen2023_smd_sst_pv_ratios("V1")["S"]

    v1 = chen2023_area_composition("V1", schema="e_pv_sst")
    cfg = jtfne.Configuration().network(name="v1_chen2023", n=1000, cell_types=v1)
    assert math.isclose(sum(cfg.networks[0]["cell_types"].values()), 1.0, abs_tol=1e-12)


def test_macaque_6l_laminar_column_granular_and_agranular() -> None:
    import collections
    from jaxfne.anatomy_chen2023 import (
        CHEN2023_LAYER_PROPORTIONS_6L,
        build_macaque_laminar_column,
        chen2023_layer_cell_types,
        chen2023_present_layers,
    )

    assert len(CHEN2023_LAYER_PROPORTIONS_6L) == 18
    assert chen2023_present_layers("F2") == ["L1", "L2", "L3", "L5", "L6"]
    assert chen2023_present_layers("V1") == ["L1", "L2", "L3", "L4", "L5", "L6"]

    for area in ("V1", "8Ad", "46d", "F2", "F7"):
        lct = chen2023_layer_cell_types(area, four_class=True)
        for layer, frac in lct.items():
            assert math.isclose(sum(frac.values()), 1.0, abs_tol=1e-12)
        cfg = (
            build_macaque_laminar_column(area, n=120)
            .set_emitter("izhikevich", "cortical_eig")
            .probes(["spikes"], n_contacts=8)
            .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann")
        )
        tbl = jtfne.construct(cfg).neuron_table()
        by_layer = collections.defaultdict(collections.Counter)
        for row in tbl:
            by_layer[row["layer"]][row["cell_type"]] += 1
        assert set(by_layer) <= set(chen2023_present_layers(area))
        if area in ("F2", "F7"):
            assert "L4" not in by_layer
            assert cfg.metadata["anatomy_preset"]["agranular"] is True
        else:
            assert cfg.metadata["anatomy_preset"]["agranular"] is False
        assert by_layer["L1"]["E"] == 0
        assert "dipole_geometry" in cfg.metadata["anatomy_preset"]["unconstrained_by_anatomy"]


def test_macaque_multi_area_columns_and_generic_default_invariance() -> None:
    import collections
    from jaxfne._construct_population import _SUITE2_LAYER_CELL_TYPES_V1
    from jaxfne.anatomy_chen2023 import build_macaque_multi_area_columns
    from jaxfne.builders import CANONICAL_LAYER_CELL_TYPE_FRACTIONS, build_laminar_column

    cfg_occ_pfc = (
        build_macaque_multi_area_columns(("V1", "V4", "LIPd", "8Ad", "46d"), n_per_area=120)
        .set_emitter("izhikevich", "cortical_eig")
        .probes(["spikes"], n_contacts=8)
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann")
    )
    tbl = jtfne.construct(cfg_occ_pfc).neuron_table()
    assert len(tbl) == 600
    assert cfg_occ_pfc.metadata["anatomy_preset"]["areas"] == ["V1", "V4", "LIPd", "8Ad", "46d"]
    assert "synaptic_weights" in cfg_occ_pfc.metadata["anatomy_preset"]["unconstrained_by_anatomy"]

    cfg_mixed = (
        build_macaque_multi_area_columns(("V1", "F2"), n_per_area=100)
        .set_emitter("izhikevich", "cortical_eig")
        .probes(["spikes"], n_contacts=8)
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann")
    )
    tbl_mixed = jtfne.construct(cfg_mixed).neuron_table()
    by_area_layer = collections.defaultdict(set)
    for row in tbl_mixed:
        by_area_layer[row["area"]].add(row["layer"])
    assert "L4" in by_area_layer["V1"]
    assert "L4" not in by_area_layer["F2"]
    assert cfg_mixed.metadata["anatomy_preset"]["per_area_agranular"] == {"V1": False, "F2": True}

    # Generic defaults remain strictly unchanged.
    assert CANONICAL_LAYER_CELL_TYPE_FRACTIONS["L6"]["PV"] == 0.0
    assert _SUITE2_LAYER_CELL_TYPES_V1["L6"]["VIP"] == 0.50
    cfg_gen = (
        build_laminar_column(n=100, ei_profile="canonical")
        .set_emitter("izhikevich", "cortical_eig")
        .probes(["spikes"], n_contacts=8)
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann")
    )
    tbl_gen = jtfne.construct(cfg_gen).neuron_table()
    assert all(r["cell_type"] != "PV" for r in tbl_gen if r["layer"] == "L6")


def test_root_reachability_conflict_7a_guard_and_v4_coverage() -> None:
    import pytest
    from jaxfne.anatomy_chen2023 import (
        CHEN2023_UNCERTAINTY_METADATA,
        build_macaque_laminar_column,
        chen2023_area_composition,
    )

    assert hasattr(jtfne, "anatomy_chen2023")
    assert "anatomy_chen2023" not in jtfne.__all__
    with pytest.raises(ValueError, match="CONFLICT_7A"):
        chen2023_area_composition("Opt")
    with pytest.raises(ValueError, match="CONFLICT_7A"):
        build_macaque_laminar_column("PF")
    v4_cfg = build_macaque_laminar_column("V4", n=100)
    assert math.isclose(v4_cfg.metadata["anatomy_preset"]["coverage_ratio"], 0.40677429087371764, abs_tol=1e-12)
    assert v4_cfg.metadata["anatomy_preset"]["between_animal_status"] == "UNKNOWN_OPEN84"
    assert CHEN2023_UNCERTAINTY_METADATA["between_animal_status"] == "UNKNOWN_OPEN84"


def test_chen2023_presets_macaque_configuration_and_end_to_end_workflow() -> None:
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jaxfne.anatomy_chen2023 import (
        CHEN2023_AGRANULAR_AREAS,
        CHEN2023_PRESET_HIERARCHIES,
        chen2023_hierarchy_specs,
        chen2023_macaque_configuration,
        chen2023_population_spec,
    )
    from jaxfne.analysis.spectral import aperiodic_spectral_peak, bandpower_jax, spectrolaminar_psd_jax
    from jaxfne.emitters_adex import make_adex_params
    from jaxfne.emitters_adex2comp import adex2comp_step, make_adex2comp_matched_params
    from jaxfne.fields.head import line_source_lfp, meg_sphere_leadfield, signals_dipole, sphere_sensor_cap
    from jaxfne.jnwb_view import jnwb_series_units, to_jnwb

    assert {"F1", "F2", "F7"} == CHEN2023_AGRANULAR_AREAS
    spec = chen2023_population_spec("V1", 200)
    assert sum(spec["counts"].values()) == 200
    assert spec["is_agranular"] is False

    for name in CHEN2023_PRESET_HIERARCHIES:
        hspecs = chen2023_hierarchy_specs(name, total_neurons_per_area=100)
        assert all(sum(s["counts"].values()) == 100 for s in hspecs)

    # End-to-end scientific workflow: Chen 2023 V1 AdEx2Comp -> simulate -> LFP/dipole/MEG -> spectral -> to_jnwb
    cfg = chen2023_macaque_configuration("V1", total_neurons=40, emitter="adex2comp", alpha_soma=0.5, g_c_nS=10.0)
    model = jtfne.construct(cfg)
    sig = model.simulate(jtfne.Simulation(duration_ms=40.0, dt_ms=0.5, axial_source_mode="i_ax_solved"))
    assert sig.sources is not None

    pos = jnp.asarray(model.params["positions"], dtype=jnp.float32)
    depths = jnp.linspace(-0.5, 0.5, 6, dtype=jnp.float32)
    lfp = line_source_lfp(sig.sources, pos, depths, dendrite_length=0.2, min_distance=0.05)
    assert lfp.shape == (80, 6) and bool(jnp.all(jnp.isfinite(lfp)))

    dip = signals_dipole(sig, model, dendrite_length=0.2)
    sens, nrm = sphere_sensor_cap(4, 0.12)
    meg = meg_sphere_leadfield(sens, nrm, jnp.asarray([[0.0, 0.0, 0.07]]), jnp.asarray([[1.0, 0.0, 0.0]]))
    assert dip.shape == (80,) and meg.shape == (4, 1)

    freqs = jnp.linspace(10.0, 120.0, 32, dtype=jnp.float32)
    psd = spectrolaminar_psd_jax(lfp[None, :, :], fs=2000.0, freqs=freqs)
    bp = bandpower_jax(psd, freqs, jnp.asarray([20.0, 60.0], dtype=jnp.float32))
    assert psd.shape == (32, 6) and bp.shape == (6,)
    pk = aperiodic_spectral_peak(np.asarray(freqs), np.asarray(psd[:, 0]) + 1.0, fit_lo_hz=10.0, fit_hi_hz=120.0, band_lo_hz=20.0, band_hi_hz=80.0)
    assert np.isfinite(pk["peak_excess"])

    view = to_jnwb(sig)
    assert jnwb_series_units(view)["sources"] == "pA"

    # End-to-end subthreshold AD check: adex2comp_step -> line_source_lfp -> spectrolaminar_psd_jax -> bandpower_jax
    base = make_adex_params(["E", "PV"])
    p2 = make_adex2comp_matched_params(base, alpha_soma=0.5, g_c_nS=10.0)
    st0 = (jnp.asarray([-64.0, -64.0]), jnp.asarray([-64.0, -64.0]), jnp.asarray([0.0, 0.0]), jnp.asarray([0, 0], dtype=jnp.int32))
    pos2 = jnp.asarray([[0.0, 0.0, 0.2], [0.05, 0.0, 0.6]], dtype=jnp.float32)
    depths2 = jnp.asarray([0.1, 0.4, 0.8], dtype=jnp.float32)
    freqs2 = jnp.asarray([20.0, 40.0, 60.0], dtype=jnp.float32)

    def _e2e_loss(i_ext):
        def _body(st, idx):
            st_n, _, diag = adex2comp_step(st, jnp.zeros((2, 1)), jnp.asarray([0.0]), jnp.asarray([False]), i_ext, jnp.zeros(2), p2, dt_ms=0.5)
            return st_n, diag["I_ax_solved"]
        _, iax = jax.lax.scan(_body, st0, jnp.arange(16))
        lfp2 = line_source_lfp(iax, pos2, depths2, dendrite_length=0.15, min_distance=0.05)
        psd2 = spectrolaminar_psd_jax(lfp2[None, :, :], fs=2000.0, freqs=freqs2)
        return jnp.sum(bandpower_jax(psd2, freqs2, jnp.asarray([15.0, 45.0])) ** 2)

    i0 = jnp.asarray([15.0, 5.0], dtype=jnp.float32)
    g_ad = np.asarray(jax.grad(_e2e_loss)(i0))
    eps = 1e-2
    fd = np.zeros(2)
    for idx in range(2):
        e = np.zeros(2, dtype=np.float32)
        e[idx] = eps
        fd[idx] = (float(_e2e_loss(i0 + e)) - float(_e2e_loss(i0 - e))) / (2.0 * eps)
    assert np.all(np.isfinite(g_ad)) and np.max(np.abs(g_ad)) > 0.0
    np.testing.assert_allclose(g_ad, fd, rtol=2e-2, atol=1e-4)

    # Cycle 3: anatomy_preset provenance, include_chc_in_pv, and hierarchy schema passthrough
    cfg_v4 = chen2023_macaque_configuration("V4", total_neurons=40, include_chc_in_pv=True)
    ap = cfg_v4.metadata["anatomy_preset"]
    assert ap["area"] == "V4" and ap["agranular"] is False and ap["include_chc_in_pv"] is True
    assert 0.35 < ap["coverage_ratio"] < 0.45 and ap["between_animal_status"] == "UNKNOWN_OPEN84"
    jtfne.construct(cfg_v4).simulate(jtfne.Simulation(duration_ms=2.0, dt_ms=0.5))

    cfg_f1 = chen2023_macaque_configuration("F1", total_neurons=20, emitter="adex")
    assert cfg_f1.metadata["anatomy_preset"]["agranular"] is True
    hspecs_chc = chen2023_hierarchy_specs(["V1", "V4"], total_neurons_per_area=50, include_chc_in_pv=True)
    assert len(hspecs_chc) == 2 and all(s["include_chc_in_pv"] is True for s in hspecs_chc)
