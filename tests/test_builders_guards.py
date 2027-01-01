"""Regression guards for jaxfne.builders validation, geometry, and summary tables."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne.builders import Configuration, _layer_thickness_mm


class _StubModel:
    """Minimal Model-like object for table helpers without running construct()."""

    def __init__(self, rows: list[dict], metadata: dict):
        self._rows = rows
        self.metadata = metadata

    def neuron_table(self) -> list[dict]:
        return [dict(r) for r in self._rows]


def _make_laminar_cfg(
    *,
    areas: list[str],
    layers: list[str],
    n_per_area: int = 120,
    layer_fractions: dict[str, tuple[float, float]] | None = None,
    radius_mm: float | None = None,
    height_mm: float | None = None,
) -> Configuration:
    cfg = Configuration().runtime(seed=0, duration_ms=1.0, dt_ms=0.5)
    for area in areas:
        cfg = cfg.column(area, layers=layers, n=n_per_area)
    cfg = cfg.cell_types({"E": 0.8, "PV": 0.2})
    if layer_fractions is not None:
        cfg = cfg.layer_fractions(layer_fractions)
    if radius_mm is not None:
        cfg = cfg.update_metadata(column_radius_mm=radius_mm)
    if height_mm is not None:
        cfg = cfg.update_metadata(column_height_mm=height_mm)
    return (
        cfg.set_emitter("izhikevich", "cortical_eig")
        .probes(["spikes"], n_contacts=8)
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann")
    )


class TestBuildLaminarColumnGuards:
    """Input validation for build_laminar_column geometry and dimensions."""

    @pytest.mark.parametrize("param", ["radius_mm", "height_mm"])
    @pytest.mark.parametrize(
        "bad_value",
        [True, False, np.bool_(True), float("nan"), float("inf"), float("-inf"), 0.0, -0.5, "0.25"],
    )
    def test_rejects_invalid_dimensions(self, param: str, bad_value):
        with pytest.raises(ValueError, match="positive"):
            jtfne.build_laminar_column("V1", 20, geometry="laminar", **{param: bad_value})

    @pytest.mark.parametrize("bad_geometry", ["cylinder", "flat", "laminarr", "", None, 123])
    def test_rejects_unrecognized_geometry(self, bad_geometry):
        with pytest.raises(ValueError, match="geometry"):
            jtfne.build_laminar_column("V1", 20, geometry=bad_geometry)


class TestColumnDensityTable:
    """Density accounting across multi-area columns and constructed z-bands."""

    def test_multi_area_density_matches_single_area_density(self):
        layers = ["L1", "L2/3", "L4", "L5", "L6"]
        one = jtfne.column_density_table(
            _make_laminar_cfg(areas=["V1"], layers=layers, n_per_area=200)
        )
        three = jtfne.column_density_table(
            _make_laminar_cfg(areas=["V1", "V4", "PFC"], layers=layers, n_per_area=200)
        )
        assert set(one) == set(three)
        for layer in layers:
            assert math.isclose(three[layer], one[layer], rel_tol=1e-9), (
                f"layer {layer}: multi-area density {three[layer]} != single-area {one[layer]}"
            )

    def test_unset_layer_fractions_reuses_constructed_suite2_bands(self):
        layers = ["L1", "L2", "L3", "L4", "L5", "L6"]
        height_mm = 1.6
        radius_mm = 0.25
        cfg = _make_laminar_cfg(
            areas=["V1"], layers=layers, n_per_area=100, height_mm=height_mm, radius_mm=radius_mm
        )
        assert "layer_fractions" not in cfg.metadata

        # _SUITE2_LAYER_FRACTIONS gives L4 width 0.10 and L5 width 0.30 (not equal 1/6).
        assert math.isclose(_layer_thickness_mm("L4", cfg.metadata), 0.10 * height_mm, rel_tol=1e-12)
        assert math.isclose(_layer_thickness_mm("L5", cfg.metadata), 0.30 * height_mm, rel_tol=1e-12)

        model = jtfne.construct(cfg)
        counts = jtfne.layer_celltype_count_table(model)
        density = jtfne.column_density_table(model)
        n_l4 = sum(counts["L4"].values())
        n_l5 = sum(counts["L5"].values())
        expected_l4 = n_l4 / (math.pi * radius_mm**2 * 0.10 * height_mm)
        expected_l5 = n_l5 / (math.pi * radius_mm**2 * 0.30 * height_mm)
        assert math.isclose(density["L4"], expected_l4, rel_tol=1e-9)
        assert math.isclose(density["L5"], expected_l5, rel_tol=1e-9)

    def test_heterogeneous_columns_count_only_columns_with_layer(self):
        cfg = jtfne.default_complete_configuration(
            "V1", "thalamus", n_column=100, n_nucleus=60, seed=0
        )
        density = jtfne.column_density_table(cfg)
        radius_mm = float(cfg.metadata.get("column_radius_mm", 0.25))
        height_mm = float(cfg.metadata.get("column_height_mm", 1.60))
        expected_core = 60 / (math.pi * radius_mm**2 * height_mm)
        assert math.isclose(density["core"], expected_core, rel_tol=1e-9)
        # V1 has 5 layers of equal width (L2/3 absent from _SUITE2_LAYER_FRACTIONS -> uniform 1/5).
        expected_l4 = 20 / (math.pi * radius_mm**2 * (height_mm / 5.0))
        assert math.isclose(density["L4"], expected_l4, rel_tol=1e-9)

    def test_rows_only_multi_area_model_uses_distinct_area_count(self):
        radius_mm = 0.25
        height_mm = 1.6
        rows = [
            {"area": "V1", "layer": "L4", "cell_type": "E"},
            {"area": "V1", "layer": "L4", "cell_type": "E"},
            {"area": "V4", "layer": "L4", "cell_type": "E"},
            {"area": "V4", "layer": "L4", "cell_type": "E"},
        ]
        model = _StubModel(
            rows,
            {"column_radius_mm": radius_mm, "column_height_mm": height_mm, "layer_fractions": {"L4": [0.0, 0.5]}},
        )
        density = jtfne.column_density_table(model)
        expected = 4 / (2 * math.pi * radius_mm**2 * (0.5 * height_mm))
        assert math.isclose(density["L4"], expected, rel_tol=1e-9)


class TestConfigurationTableProbes:
    """configuration_table must not silently overwrite unnamed or duplicate probes."""

    def test_multiple_unnamed_probes_preserved(self):
        cfg = jtfne.default_cortical_column_config(n=16, seed=0)
        p1 = {"modes": ["spikes"]}
        p2 = {"modes": ["LFP"]}
        p3 = {"name": "", "modes": ["CSD"]}
        cfg = replace(cfg, probes=[p1, p2, p3])

        table = jtfne.configuration_table(cfg)
        probes = table["probes"]
        assert len(probes) == 3
        assert list(probes.values()) == [p1, p2, p3]
        assert len(set(probes)) == 3

    def test_single_unnamed_probe_keeps_unnamed_key(self):
        cfg = jtfne.default_cortical_column_config(n=16, seed=0)
        p1 = {"modes": ["spikes"]}
        cfg = replace(cfg, probes=[p1])
        assert jtfne.configuration_table(cfg)["probes"] == {"unnamed": p1}

    def test_named_and_duplicate_probes_preserved(self):
        cfg = jtfne.default_cortical_column_config(n=16, seed=0)
        p1 = {"name": "laminar", "modes": ["spikes"]}
        p2 = {"name": "laminar", "modes": ["LFP"]}
        cfg = replace(cfg, probes=[p1, p2])
        probes = jtfne.configuration_table(cfg)["probes"]
        assert len(probes) == 2
        assert probes["laminar"] == p1
        assert list(probes.values()) == [p1, p2]


class TestValidateConfigurationTruthGates:
    """validate_configuration enforces claim_level and field_solver_status."""

    def _valid_cfg(self) -> Configuration:
        return (
            Configuration()
            .column("V1", layers=["L1"], n=10)
            .cell_types({"E": 1.0})
            .set_emitter("izhikevich", "cortical_eig")
            .probes(["spikes"])
            .field(domain="laminar_column")
        )

    def test_valid_config_passes_strict(self):
        result = jtfne.validate_configuration(self._valid_cfg(), strict=True)
        assert result["status"] == "PASS"
        assert result["issues"] == []

    @pytest.mark.parametrize(
        "status",
        ["linear_solver", "not_computed", "experimental_pde_solver", "pde_solver"],
    )
    def test_allowed_field_solver_status_passes(self, status: str):
        cfg = self._valid_cfg()
        md = dict(cfg.metadata, field_solver_status=status)
        cfg = replace(cfg, metadata=md)
        result = jtfne.validate_configuration(cfg, strict=True)
        assert result["status"] == "PASS"
        assert result["truth_gates"]["field_solver_status"] == status

    @pytest.mark.parametrize("bad_claim", ["validated_biophysical", "", None, ["bad"]])
    def test_invalid_claim_level_fails_strict(self, bad_claim):
        cfg = self._valid_cfg()
        md = dict(cfg.metadata, claim_level=bad_claim)
        cfg = replace(cfg, metadata=md)
        result = jtfne.validate_configuration(cfg, strict=True)
        assert result["status"] == "FAIL"
        assert "invalid_claim_level" in result["issues"]

    @pytest.mark.parametrize("bad_status", ["exact_pde", "", None, {"bad": 1}])
    def test_invalid_field_solver_status_fails_strict(self, bad_status):
        cfg = self._valid_cfg()
        md = dict(cfg.metadata, field_solver_status=bad_status)
        cfg = replace(cfg, metadata=md)
        result = jtfne.validate_configuration(cfg, strict=True)
        assert result["status"] == "FAIL"
        assert "invalid_field_solver_status" in result["issues"]


class TestLaminarCortexConfigGuards:
    """laminar_cortex_config rejects empty areas."""

    def test_empty_areas_raises(self):
        with pytest.raises(ValueError, match="areas must not be empty"):
            jtfne.laminar_cortex_config(areas=[], n=32)
