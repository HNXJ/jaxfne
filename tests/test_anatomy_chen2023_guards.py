"""Guard tests for defects in jaxfne.anatomy_chen2023."""

from __future__ import annotations

import math

import pytest

from jaxfne.anatomy_chen2023 import (
    _largest_remainder_counts,
    build_macaque_multi_area_columns,
    chen2023_area_composition,
    chen2023_hierarchy_specs,
    chen2023_layer_cell_types,
    chen2023_population_spec,
)


def test_h1_multi_area_connectivity_directions_do_not_leak() -> None:
    cfg = build_macaque_multi_area_columns(
        ("V1", "V4", "46d"),
        n_per_area=60,
        p_feedforward=0.35,
        p_feedback=0.15,
    )
    specs = cfg.metadata["inter_column_connectivity"]
    by_pair = {(s["source_area"], s["target_area"]): s for s in specs}
    assert set(by_pair) == {("V1", "V4"), ("V4", "V1"), ("V4", "46d"), ("46d", "V4")}
    for lo, hi in (("V1", "V4"), ("V4", "46d")):
        assert by_pair[(lo, hi)]["p_feedforward"] == 0.35
        assert by_pair[(lo, hi)]["p_feedback"] == 0.0
        assert by_pair[(hi, lo)]["p_feedforward"] == 0.0
        assert by_pair[(hi, lo)]["p_feedback"] == 0.15


def test_m4_full_schema_include_chc_in_pv_folds_chc() -> None:
    base = chen2023_area_composition("V1", schema="full", include_chc_in_pv=False)
    folded = chen2023_area_composition("V1", schema="full", include_chc_in_pv=True)
    assert set(folded) == set(base)
    assert base["CHC"] > 0.0
    assert folded["CHC"] == 0.0
    assert math.isclose(folded["PV"], base["PV"] + base["CHC"], abs_tol=1e-15)
    assert math.isclose(sum(folded.values()), 1.0, abs_tol=1e-12)

    spec = chen2023_population_spec("V1", 500, schema="full", include_chc_in_pv=True)
    assert spec["counts"]["CHC"] == 0
    assert sum(spec["counts"].values()) == 500


def test_m5_multi_area_records_z_band_source_and_documents_limit() -> None:
    cfg_gran = build_macaque_multi_area_columns(("V1", "V4"), n_per_area=60)
    assert cfg_gran.metadata["anatomy_preset"]["z_band_source"] == "V1"

    cfg_mixed = build_macaque_multi_area_columns(("V1", "F2"), n_per_area=60)
    assert cfg_mixed.metadata["anatomy_preset"]["z_band_source"] == "CANONICAL_Z_BANDS"

    doc = build_macaque_multi_area_columns.__doc__ or ""
    assert "layer_fractions" in doc


def test_m6_multi_area_rejects_duplicate_areas() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        build_macaque_multi_area_columns(("V1", "V1"), n_per_area=40)
    with pytest.raises(ValueError, match="duplicate"):
        build_macaque_multi_area_columns(("V1", "V4", "V1"), n_per_area=40)


def test_low_layer_cell_types_docstring_notes_four_class_folding() -> None:
    doc = chen2023_layer_cell_types.__doc__ or ""
    assert "four_class" in doc
    assert "LAMP5" in doc and "RELN" in doc and "VIP" in doc


def test_low_hierarchy_specs_rejects_bytes_and_keeps_preset_str() -> None:
    with pytest.raises(TypeError, match="bytes"):
        chen2023_hierarchy_specs(b"V1")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="bytes"):
        chen2023_hierarchy_specs(bytearray(b"V1"))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="str"):
        chen2023_hierarchy_specs([b"V1"])  # type: ignore[list-item]
    with pytest.raises(KeyError, match="Unknown preset hierarchy"):
        chen2023_hierarchy_specs("not_a_preset")
    specs = chen2023_hierarchy_specs("visual_ventral_2area", total_neurons_per_area=50)
    assert [s["area"] for s in specs] == ["V1", "V4"]


def test_low_largest_remainder_validates_inputs() -> None:
    assert _largest_remainder_counts({"A": 0.5, "B": 0.5}, 0) == {"A": 0, "B": 0}
    assert sum(_largest_remainder_counts({"A": 0.25, "B": 0.75}, 10).values()) == 10

    with pytest.raises(ValueError, match="empty"):
        _largest_remainder_counts({}, 10)
    with pytest.raises(ValueError, match="non-negative"):
        _largest_remainder_counts({"A": -0.2, "B": 1.2}, 10)
    with pytest.raises(ValueError, match="finite"):
        _largest_remainder_counts({"A": math.nan, "B": 1.0}, 10)
    with pytest.raises(ValueError, match="finite"):
        _largest_remainder_counts({"A": math.inf, "B": 0.0}, 10)
    with pytest.raises(ValueError, match="1.0"):
        _largest_remainder_counts({"A": 0.2, "B": 0.3}, 10)
    with pytest.raises(ValueError, match="total"):
        _largest_remainder_counts({"A": 0.5, "B": 0.5}, -1)
    with pytest.raises(ValueError, match="total"):
        _largest_remainder_counts({"A": 0.5, "B": 0.5}, True)


def test_largest_remainder_rejects_bad_fraction_scalars_and_handles_huge_total() -> None:
    import jax.numpy as jnp
    import numpy as np

    bad_vals = [
        True,
        False,
        np.bool_(True),
        jnp.bool_(True),
        np.array(True),
        np.array([1.0]),
        10**400,
        1 + 2j,
        "0.5",
        b"12",
        bytearray(b"12"),
        np.array("0.5"),
        np.array(b"0.5"),
        np.array(0.5, dtype=object),
    ]
    for bad in bad_vals:
        with pytest.raises(ValueError):
            _largest_remainder_counts({"A": bad, "B": 0.5}, 10)

    huge_total = 10**400
    counts = _largest_remainder_counts({"A": 1.0 / 3.0, "B": 2.0 / 3.0}, huge_total)
    assert sum(counts.values()) == huge_total
    assert all(isinstance(v, int) and v >= 0 for v in counts.values())

    # Sum slightly off 1.0 within abs_tol=1e-9 still sums to total exactly.
    near_total = 10**20
    counts2 = _largest_remainder_counts({"A": 0.5, "B": 0.5 + 1e-10}, near_total)
    assert sum(counts2.values()) == near_total

    # Below 2**53 too, sum slightly off 1.0 within abs_tol=1e-9 sums to total exactly.
    mid_total = 10**11
    counts3 = _largest_remainder_counts({"A": 0.5, "B": 0.5 + 1e-10}, mid_total)
    assert sum(counts3.values()) == mid_total


def test_build_macaque_multi_area_columns_rejects_str_bytes_bytearray() -> None:
    for bad in ("V1", b"V1", bytearray(b"V1")):
        with pytest.raises(TypeError):
            build_macaque_multi_area_columns(bad)  # type: ignore[arg-type]
