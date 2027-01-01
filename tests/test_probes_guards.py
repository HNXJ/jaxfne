"""Regression tests for jaxfne.fields.probes guard and precision fixes."""

from __future__ import annotations

from types import MappingProxyType

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne.fields import (
    CalibrationTransform,
    CanonicalSource,
    EPISTEMIC_CALIBRATED,
    EpistemicRefusal,
    ProbeReadout,
    apply_calibration,
    emm_proxy_transform,
    sample_phi_at_probe_depths,
)


# ─── _declared_number via CalibrationTransform ────────────────────────────────


@pytest.mark.parametrize(
    "bad_value",
    [
        True,
        False,
        np.bool_(True),
        np.bool_(False),
        1 + 0j,
        1 + 2j,
        np.complex64(1.0),
        float("nan"),
        float("inf"),
        float("-inf"),
        -1.0,
        [],
        {},
        (),
        set(),
        object(),
        np.array(0.33),
        jnp.array(0.33),
        "",
        "   ",
    ],
)
def test_calibration_transform_rejects_invalid_conductivity_and_distance(bad_value):
    with pytest.raises(EpistemicRefusal):
        CalibrationTransform(units="uV", conductivity=bad_value, distance=1.0)
    with pytest.raises(EpistemicRefusal):
        CalibrationTransform(units="uV", conductivity=0.33, distance=bad_value)


def test_calibration_transform_rejects_zero_conductivity_accepts_zero_distance():
    with pytest.raises(EpistemicRefusal):
        CalibrationTransform(units="uV", conductivity=0.0, distance=1.0)
    tx = CalibrationTransform(units="uV", conductivity=0.33, distance=0.0)
    assert tx.distance == 0.0


def test_calibration_transform_accepts_non_empty_string_tags():
    tx = CalibrationTransform(
        units="uV",
        conductivity="homogeneous_isotropic",
        distance="declared_contact_geometry",
    )
    assert tx.conductivity == "homogeneous_isotropic"
    assert tx.distance == "declared_contact_geometry"


# ─── emm_proxy_transform: weight normalization & spike_rate shape ──────────────


@pytest.mark.parametrize(
    "scale",
    [1e40, 1e-40, 1e-46, 1e-300, 1e300],
)
def test_emm_proxy_transform_extreme_equal_weights_avoid_nan(scale):
    spk = jnp.full((4,), 2.0, dtype=jnp.float32)
    src = jnp.full((4, 3), 1.0, dtype=jnp.float32)
    phi = jnp.full((4, 2), 2.0, dtype=jnp.float32)
    # (2 + 3*1 + 2*4) / 3 = 13 / 3
    out = emm_proxy_transform(
        spk, src, phi, lambda_spk=scale, lambda_src=scale, lambda_field=scale
    )
    assert bool(jnp.all(jnp.isfinite(out)))
    np.testing.assert_allclose(
        np.asarray(out), np.full((4, 1), 13.0 / 3.0), rtol=1e-6, atol=1e-6
    )


@pytest.mark.parametrize("shape", [(4, 0), (4, 2), (4, 5)])
def test_emm_proxy_transform_rejects_spike_rate_m_not_one(shape):
    spk = jnp.ones(shape, dtype=jnp.float32)
    src = jnp.ones((4, 3), dtype=jnp.float32)
    phi = jnp.ones((4, 2), dtype=jnp.float32)
    with pytest.raises(ValueError, match="spike_rate"):
        emm_proxy_transform(spk, src, phi)


def test_emm_proxy_transform_accepts_spike_rate_t_by_1():
    spk = jnp.full((4, 1), 2.0, dtype=jnp.float32)
    src = jnp.full((4, 3), 1.0, dtype=jnp.float32)
    phi = jnp.full((4, 2), 2.0, dtype=jnp.float32)
    out = emm_proxy_transform(spk, src, phi)
    assert out.shape == (4, 1)
    np.testing.assert_allclose(
        np.asarray(out), np.full((4, 1), 13.0 / 3.0), rtol=1e-6, atol=1e-6
    )


# ─── sample_phi_at_probe_depths: float64 depth precision under x64 ────────────


def test_sample_phi_preserves_float64_depths_under_x64():
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        phi = jnp.array([[0.0, 1.0]], dtype=jnp.float32)
        # Spacing of 1e-7 around 1.0 collapses to equal values in float32.
        field_z = jnp.array([1.0, 1.0 + 1e-7], dtype=jnp.float64)
        probe_z = jnp.array([1.0 + 2.5e-8, 1.0 + 7.5e-8], dtype=jnp.float64)
        out = sample_phi_at_probe_depths(phi, field_z, probe_z)
        assert out.dtype == jnp.float64
        np.testing.assert_allclose(np.asarray(out), [[0.25, 0.75]], rtol=1e-6, atol=1e-6)
    finally:
        jax.config.update("jax_enable_x64", prev)


# ─── apply_calibration: data=None with declared scale/offset ──────────────────


@pytest.mark.parametrize("scale_kw", [{"scale": 2.0}, {"offset": 1.0}])
def test_apply_calibration_refuses_probe_readout_data_none_with_transform(scale_kw):
    ro = ProbeReadout(name="empty", kind="custom", data=None, report={})
    tx = CalibrationTransform(units="uV", conductivity=0.33, distance=100.0, **scale_kw)
    with pytest.raises(EpistemicRefusal, match="no scalable field"):
        apply_calibration(ro, tx)


def test_apply_calibration_allows_probe_readout_data_none_without_transform():
    ro = ProbeReadout(name="empty", kind="custom", data=None, report={})
    tx = CalibrationTransform(units="uV", conductivity=0.33, distance=100.0)
    cal = apply_calibration(ro, tx)
    assert cal.epistemic_level == EPISTEMIC_CALIBRATED
    assert cal.data is None


# ─── quantity_units validation & CanonicalSource.provenance copy ──────────────


@pytest.mark.parametrize(
    "bad_qu",
    [
        {"lfp_proxy": None},
        {None: "uV"},
        {"lfp_proxy": 123},
        {1: "uV"},
        {"lfp_proxy": "  "},
        {"": "uV"},
        42,
        True,
        "uV",
        b"uV",
        ["ab"],
        [("lfp_proxy",)],
        [("lfp_proxy", "uV", "extra")],
        [("lfp_proxy", None)],
    ],
)
def test_calibration_transform_rejects_invalid_quantity_units(bad_qu):
    with pytest.raises(EpistemicRefusal):
        CalibrationTransform(
            units="uV",
            conductivity=0.33,
            distance=100.0,
            quantity_units=bad_qu,
        )


def test_calibration_transform_accepts_mapping_proxy_and_pairs():
    tx_mp = CalibrationTransform(
        units="uV",
        conductivity=0.33,
        distance=100.0,
        quantity_units=MappingProxyType({"lfp_proxy": "uV", "csd_proxy": "uA/mm^3"}),
    )
    assert tx_mp.quantity_units == (("csd_proxy", "uA/mm^3"), ("lfp_proxy", "uV"))
    tx_pairs = CalibrationTransform(
        units="uV",
        conductivity=0.33,
        distance=100.0,
        quantity_units=tx_mp.quantity_units,
    )
    assert tx_pairs.quantity_units == tx_mp.quantity_units


def test_canonical_source_copies_provenance_dict():
    prov = {"origin": "test", "version": 1}
    q = CanonicalSource(data=jnp.zeros((2, 3), dtype=jnp.float32), provenance=prov)
    prov["origin"] = "mutated"
    prov["extra"] = True
    assert q.provenance == {"origin": "test", "version": 1}
