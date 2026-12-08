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
