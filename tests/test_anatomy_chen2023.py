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
