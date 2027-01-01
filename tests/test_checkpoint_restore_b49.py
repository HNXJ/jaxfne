"""Regression tests for Model.checkpoint()/Model.restore() fidelity (B49)."""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne._model import Model
from jaxfne.fields.proxy import project_laminar_sources


def _column_cfg(*, dtype: str = "float32", height_mm: float | None = None):
    layers = ["uniform_3d"] if height_mm is not None else ["L2/3", "L4", "L5"]
    cfg = (
        jtfne.Configuration()
        .runtime(seed=1, dtype=dtype, duration_ms=10.0, dt_ms=0.5)
        .column(name="c", layers=layers, n=60)
        .cell_types({"E": 0.8, "PV": 0.2})
        .connectivity(p_connect=0.0)
        .set_emitter("izhikevich", "cortical_eig")
        .probes(["spikes", "V_m", "sources", "fields"])
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann")
        .mechanisms(name="ampa", kind="exponential", params={"tau_ms": 2.0, "receptor": "AMPA"})
        .connections(
            name="rec",
            source={},
            target={},
            mechanism="ampa",
            weight=0.03,
            max_in_degree=8,
            spatial_sigma=0.1,
        )
    )
    if height_mm is not None:
        cfg = cfg.uniform3d(height_mm=height_mm)
    return cfg


def _strict_json_loads(text: str):
    def _reject_constant(val: str):
        raise ValueError(f"Non-RFC-8259 JSON constant: {val}")

    return json.loads(text, parse_constant=_reject_constant)


@pytest.mark.x64
def test_x64_compact_tables_preserve_float64_precision(tmp_path):
    cfg = _column_cfg(dtype="float64")
    model = jtfne.construct(cfg)
    el = model.params["edge_list"]
    tau_tbl = jnp.asarray([2.0 + 1e-12, 5.0 - 2e-12], dtype=jnp.float64)
    w_mag = jnp.asarray(0.03 + 1e-12, dtype=jnp.float64)
    w_tbl = jnp.asarray([0.03 + 3e-12, 0.05 - 4e-12], dtype=jnp.float64)
    el_f64 = replace(
        el,
        mechanism_tau_table=tau_tbl,
        weight_magnitude=w_mag,
        mechanism_weight_magnitude_table=w_tbl,
    )
    model = replace(model, params={**model.params, "edge_list": el_f64})

    path = tmp_path / "ck_f64"
    model.checkpoint(str(path))
    restored = Model.restore(str(path), _column_cfg(dtype="float64"))
    rel = restored.params["edge_list"]

    assert rel.mechanism_tau_table.dtype == jnp.float64
    assert rel.weight_magnitude.dtype == jnp.float64
    assert rel.mechanism_weight_magnitude_table.dtype == jnp.float64
    np.testing.assert_array_equal(np.asarray(rel.mechanism_tau_table), np.asarray(tau_tbl))
    np.testing.assert_array_equal(np.asarray(rel.weight_magnitude), np.asarray(w_mag))
    np.testing.assert_array_equal(
        np.asarray(rel.mechanism_weight_magnitude_table), np.asarray(w_tbl)
    )


@pytest.mark.x64
def test_x64_legacy_json_only_v2_compact_tables_preserve_float64(tmp_path):
    cfg = _column_cfg(dtype="float64")
    model = jtfne.construct(cfg)
    path = tmp_path / "ck_legacy_f64"
    model.checkpoint(str(path))

    tau_vals = [2.0 + 1e-12, 5.0 - 2e-12]
    w_mag_val = 0.03 + 1e-12
    w_tbl_vals = [0.03 + 3e-12, 0.05 - 4e-12]

    meta_path = path.with_suffix(".json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["edge_mechanism_tau_table"] = tau_vals
    meta["edge_weight_magnitude"] = w_mag_val
    meta["edge_mechanism_weight_magnitude_table"] = w_tbl_vals
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    # Strip any npz compact table arrays so restore exercises the JSON fallback.
    npz_path = path.with_suffix(".npz")
    strip = {
        "edge_mechanism_tau_table",
        "edge_weight_magnitude",
        "edge_mechanism_weight_magnitude_table",
    }
    with np.load(str(npz_path)) as z:
        keep = {k: z[k] for k in z.files if k not in strip}
    np.savez(str(npz_path), **keep)

    assert jax.config.read("jax_enable_x64")
    restored = Model.restore(str(path), _column_cfg(dtype="float64"))
    rel = restored.params["edge_list"]

    assert rel.mechanism_tau_table.dtype == jnp.float64
    assert rel.weight_magnitude.dtype == jnp.float64
    assert rel.mechanism_weight_magnitude_table.dtype == jnp.float64
    np.testing.assert_array_equal(
        np.asarray(rel.mechanism_tau_table), np.asarray(tau_vals, dtype=np.float64)
    )
    np.testing.assert_array_equal(
        np.asarray(rel.weight_magnitude), np.asarray(w_mag_val, dtype=np.float64)
    )
    np.testing.assert_array_equal(
        np.asarray(rel.mechanism_weight_magnitude_table),
        np.asarray(w_tbl_vals, dtype=np.float64),
    )


def test_multi_element_weight_magnitude_roundtrips(tmp_path):
    cfg = _column_cfg()
    model = jtfne.construct(cfg)
    el = model.params["edge_list"]
    w_mag = jnp.asarray([0.01, 0.02, 0.03], dtype=jnp.float32)
    model = replace(model, params={**model.params, "edge_list": replace(el, weight_magnitude=w_mag)})

    path = tmp_path / "ck_multi_wm"
    model.checkpoint(str(path))
    meta = _strict_json_loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert isinstance(meta["edge_weight_magnitude"], list)
    assert len(meta["edge_weight_magnitude"]) == 3

    restored = Model.restore(str(path), _column_cfg())
    got = restored.params["edge_list"].weight_magnitude
    assert got.shape == (3,)
    assert got.dtype == jnp.float32
    np.testing.assert_array_equal(np.asarray(got), np.asarray(w_mag))


def test_nonfinite_weight_magnitude_is_strict_json_safe(tmp_path):
    cfg = _column_cfg()
    model = jtfne.construct(cfg)
    el = model.params["edge_list"]
    w_mag = jnp.asarray([0.01, float("nan"), float("inf")], dtype=jnp.float32)
    model = replace(model, params={**model.params, "edge_list": replace(el, weight_magnitude=w_mag)})

    path = tmp_path / "ck_nonfinite_wm"
    with pytest.warns(UserWarning, match="non-finite"):
        model.checkpoint(str(path))
    meta = _strict_json_loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["edge_weight_magnitude"] == [pytest.approx(0.01), None, None]

    restored = Model.restore(str(path), _column_cfg())
    got = np.asarray(restored.params["edge_list"].weight_magnitude)
    assert got.shape == (3,)
    assert math.isnan(float(got[1]))
    assert math.isinf(float(got[2])) and float(got[2]) > 0.0


def test_scalar_and_len1_weight_magnitude_shapes_preserved(tmp_path):
    cfg = _column_cfg()
    base = jtfne.construct(cfg)
    for shape in ((), (1,)):
        w_mag = jnp.full(shape, 0.04, dtype=jnp.float32)
        el = replace(base.params["edge_list"], weight_magnitude=w_mag)
        model = replace(base, params={**base.params, "edge_list": el})
        path = tmp_path / f"ck_wm_{len(shape)}d"
        model.checkpoint(str(path))
        meta = _strict_json_loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        assert isinstance(meta["edge_weight_magnitude"], float)
        restored = Model.restore(str(path), _column_cfg())
        got = restored.params["edge_list"].weight_magnitude
        assert got.shape == shape
        np.testing.assert_array_equal(np.asarray(got), np.asarray(w_mag))


@pytest.mark.parametrize("height_mm", [None, 2.4])
def test_column_height_mm_preserved_and_field_matches(tmp_path, height_mm):
    cfg = _column_cfg(height_mm=height_mm)
    model = jtfne.construct(cfg)
    assert "column_height_mm" in model.params
    expected_height = float(model.params["column_height_mm"])

    sim = jtfne.simulation(duration_ms=10.0, dt_ms=0.5, seed=0)
    sig_before = model.simulate(sim)
    field_proj_before = project_laminar_sources(
        sources=sig_before.sources,
        positions=model.params["positions"],
        n_contacts=int(model.static.get("n_contacts", 16)),
        column_height_mm=model.params.get("column_height_mm"),
    )

    path = tmp_path / f"ck_h_{height_mm}"
    model.checkpoint(str(path))
    restored = Model.restore(str(path), _column_cfg(height_mm=height_mm))

    assert "column_height_mm" in restored.params
    assert restored.params["column_height_mm"] == expected_height

    sig_after = restored.simulate(sim)
    field_proj_after = project_laminar_sources(
        sources=sig_after.sources,
        positions=restored.params["positions"],
        n_contacts=int(restored.static.get("n_contacts", 16)),
        column_height_mm=restored.params.get("column_height_mm"),
    )
    for attr in ("source_proxy", "phi_e_proxy", "csd_proxy", "lfp_proxy", "kernel"):
        np.testing.assert_array_equal(
            np.asarray(getattr(sig_before.field, attr)),
            np.asarray(getattr(sig_after.field, attr)),
        )
        np.testing.assert_array_equal(
            np.asarray(getattr(field_proj_before, attr)),
            np.asarray(getattr(field_proj_after, attr)),
        )

    # Non-vacuous check: dropping column_height_mm alters the projected field.
    field_proj_dropped = project_laminar_sources(
        sources=sig_before.sources,
        positions=model.params["positions"],
        n_contacts=int(model.static.get("n_contacts", 16)),
        column_height_mm=None,
    )
    assert not np.allclose(
        np.asarray(field_proj_before.source_proxy),
        np.asarray(field_proj_dropped.source_proxy),
    )


def test_hdp_initial_state_preserved_bit_identically(tmp_path):
    cfg = _column_cfg()
    model = jtfne.construct(cfg)
    n_neurons = model.params["emitter"].n_neurons
    n_edges = model.params["edge_list"].n_edges
    h0 = jnp.linspace(0.5, 1.5, n_neurons, dtype=jnp.float32)
    w0 = jnp.linspace(0.01, 0.05, n_edges, dtype=jnp.float32)
    model = model.with_hdp_initial_state(H0=h0, w0=w0)

    path = tmp_path / "ck_hdp_both"
    model.checkpoint(str(path))
    restored = Model.restore(str(path), _column_cfg())

    assert "hdp_initial_H" in restored.params
    assert "hdp_initial_w" in restored.params
    assert restored.params["hdp_initial_H"].dtype == jnp.float32
    assert restored.params["hdp_initial_w"].dtype == jnp.float32
    np.testing.assert_array_equal(np.asarray(restored.params["hdp_initial_H"]), np.asarray(h0))
    np.testing.assert_array_equal(np.asarray(restored.params["hdp_initial_w"]), np.asarray(w0))

    # H0-only does not inject a spurious hdp_initial_w key.
    model_h_only = jtfne.construct(cfg).with_hdp_initial_state(H0=h0)
    path_h = tmp_path / "ck_hdp_h"
    model_h_only.checkpoint(str(path_h))
    restored_h = Model.restore(str(path_h), _column_cfg())
    assert "hdp_initial_H" in restored_h.params
    assert "hdp_initial_w" not in restored_h.params
    np.testing.assert_array_equal(np.asarray(restored_h.params["hdp_initial_H"]), np.asarray(h0))


@pytest.mark.x64
def test_x64_hdp_initial_state_preserved_float64(tmp_path):
    cfg = _column_cfg(dtype="float64")
    model = jtfne.construct(cfg)
    n_neurons = model.params["emitter"].n_neurons
    n_edges = model.params["edge_list"].n_edges
    h0 = jnp.linspace(0.5, 1.5, n_neurons, dtype=jnp.float64) + 1e-12
    w0 = jnp.linspace(0.01, 0.05, n_edges, dtype=jnp.float64) + 2e-12
    model = model.with_hdp_initial_state(H0=h0, w0=w0)

    path = tmp_path / "ck_hdp_f64"
    model.checkpoint(str(path))
    restored = Model.restore(str(path), _column_cfg(dtype="float64"))

    assert restored.params["hdp_initial_H"].dtype == jnp.float64
    assert restored.params["hdp_initial_w"].dtype == jnp.float64
    np.testing.assert_array_equal(np.asarray(restored.params["hdp_initial_H"]), np.asarray(h0))
    np.testing.assert_array_equal(np.asarray(restored.params["hdp_initial_w"]), np.asarray(w0))


def test_old_v2_checkpoint_without_optional_keys_restores(tmp_path):
    cfg = _column_cfg()
    model = jtfne.construct(cfg)
    path = tmp_path / "ck_old_v2"
    model.checkpoint(str(path))

    meta_path = path.with_suffix(".json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.pop("column_height_mm", None)
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    npz_path = path.with_suffix(".npz")
    strip = {
        "hdp_initial_H",
        "hdp_initial_w",
        "edge_mechanism_tau_table",
        "edge_weight_magnitude",
        "edge_mechanism_weight_magnitude_table",
    }
    with np.load(str(npz_path)) as z:
        keep = {k: z[k] for k in z.files if k not in strip}
    np.savez(str(npz_path), **keep)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        restored = Model.restore(str(path), _column_cfg())

    assert "column_height_mm" not in restored.params
    assert "hdp_initial_H" not in restored.params
    assert "hdp_initial_w" not in restored.params
