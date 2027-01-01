"""Regression tests for jaxfne.fields.probes validation and dtype fixes."""

from __future__ import annotations

from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne.fields import (
    CalibrationTransform,
    EPISTEMIC_CALIBRATED,
    EpistemicRefusal,
    FieldOutput,
    ProbeReadout,
    apply_calibration,
    eeg_proxy_probe,
    emm_proxy_transform,
    lfp_proxy_probe,
    meg_proxy_probe,
    sample_phi_at_probe_depths,
)


def _sample_field_output() -> FieldOutput:
    phi = jnp.arange(12, dtype=jnp.float32).reshape(4, 3)
    return FieldOutput(
        source_proxy=phi,
        phi_e_proxy=phi,
        csd_proxy=phi + 10.0,
        lfp_proxy=phi + 1.0,
        kernel=jnp.zeros((3, 2), dtype=jnp.float32),
        contact_depths=jnp.array([0.0, 0.5, 1.0], dtype=jnp.float32),
        diagnostics={},
    )


# ─── sample_phi_at_probe_depths ───────────────────────────────────────────────


@pytest.mark.parametrize(
    ("field_z", "probe_z", "match"),
    [
        (jnp.array(0.5), jnp.array([0.5]), "1D"),
        (jnp.array([[0.0, 0.5, 1.0]]), jnp.array([0.5]), "1D"),
        (jnp.array([0.0, 0.5, 1.0]), jnp.array(0.5), "1D"),
        (jnp.array([0.0, 0.5, 1.0]), jnp.array([[0.5]]), "1D"),
        (jnp.array([], dtype=jnp.float32), jnp.array([0.5]), "non-empty"),
        (jnp.array([0.0, 0.5, 1.0]), jnp.array([], dtype=jnp.float32), "non-empty"),
        (jnp.array([0.0, float("nan"), 1.0]), jnp.array([0.5]), "finite"),
        (jnp.array([0.0, 0.5, float("inf")]), jnp.array([0.5]), "finite"),
        (jnp.array([0.0, 0.5, 1.0]), jnp.array([float("nan")]), "finite"),
        (jnp.array([0.0, 0.5, 1.0]), jnp.array([float("-inf")]), "finite"),
        (jnp.array([1.0, 0.5, 0.0]), jnp.array([0.5]), "strictly increasing"),
        (jnp.array([0.0, 1.0, 0.5]), jnp.array([0.5]), "strictly increasing"),
        (jnp.array([0.0, 0.5, 0.5]), jnp.array([0.25]), "strictly increasing"),
    ],
)
def test_sample_phi_validates_depths(field_z, probe_z, match):
    phi = jnp.ones((2, 3), dtype=jnp.float32)
    with pytest.raises(ValueError, match=match):
        sample_phi_at_probe_depths(phi, field_z, probe_z)


def test_sample_phi_integer_input_preserves_fractional_depths():
    phi = jnp.array([[0, 10]], dtype=jnp.int32)
    field_z = jnp.array([0.0, 1.0], dtype=jnp.float32)
    probe_z = jnp.array([0.25, 0.5, 0.75], dtype=jnp.float32)
    out = sample_phi_at_probe_depths(phi, field_z, probe_z)
    np.testing.assert_allclose(np.asarray(out), [[2.5, 5.0, 7.5]], rtol=1e-6, atol=1e-6)


def test_sample_phi_jit_compatible():
    @jax.jit
    def _fn(phi, fz, pz):
        return sample_phi_at_probe_depths(phi, fz, pz)

    phi = jnp.array([[0.0, 2.0, 4.0]], dtype=jnp.float32)
    out = _fn(phi, jnp.array([0.0, 0.5, 1.0]), jnp.array([0.25, 0.75]))
    np.testing.assert_allclose(np.asarray(out), [[1.0, 3.0]], rtol=1e-6, atol=1e-6)


# ─── emm_proxy_transform ──────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "weights",
    [
        (-1.0, 1.0, 1.0),
        (1.0, -0.5, 1.0),
        (1.0, 1.0, -2.0),
        (0.0, 0.0, 0.0),
        (float("nan"), 1.0, 1.0),
        (1.0, float("inf"), 1.0),
        (1.0, 1.0, float("-inf")),
        (True, 1.0, 1.0),
        (1.0, False, 1.0),
        (1.0, 1.0, np.bool_(True)),
        ("1.0", 1.0, 1.0),
        (1.0, 1 + 0j, 1.0),
        (1e308, 1e308, 0.0),
    ],
)
def test_emm_proxy_transform_rejects_invalid_weights(weights):
    spk = jnp.ones((4,), dtype=jnp.float32)
    src = jnp.ones((4, 2), dtype=jnp.float32)
    phi = jnp.ones((4, 3), dtype=jnp.float32)
    with pytest.raises(ValueError):
        emm_proxy_transform(spk, src, phi, *weights)


def test_emm_proxy_transform_allows_zero_subset_with_positive_sum():
    spk = jnp.full((3,), 5.0, dtype=jnp.float32)
    src = jnp.full((3, 2), 3.0, dtype=jnp.float32)
    phi = jnp.full((3, 4), 7.0, dtype=jnp.float32)
    out = emm_proxy_transform(spk, src, phi, lambda_spk=0.0, lambda_src=2.0, lambda_field=0.0)
    np.testing.assert_allclose(np.asarray(out), np.full((3, 1), 6.0), rtol=1e-6, atol=1e-6)


# ─── CalibrationTransform & apply_calibration ─────────────────────────────────


@pytest.mark.parametrize(
    "kw",
    [
        {"conductivity": np.float32(-1.0)},
        {"conductivity": np.float32(0.0)},
        {"conductivity": np.float32(np.nan)},
        {"conductivity": np.float64(np.inf)},
        {"distance": np.float32(-0.5)},
        {"distance": np.float32(np.nan)},
        {"distance": np.float64(np.inf)},
        {"scale": np.float32(0.0)},
        {"scale": np.float32(np.nan)},
        {"scale": np.float32(np.inf)},
        {"scale": np.bool_(True)},
        {"offset": np.float32(np.nan)},
        {"offset": np.float32(-np.inf)},
        {"offset": np.bool_(False)},
    ],
)
def test_calibration_transform_validates_numpy_reals(kw):
    base = {"units": "uV", "conductivity": 0.33, "distance": 100.0}
    base.update(kw)
    with pytest.raises(EpistemicRefusal):
        CalibrationTransform(**base)


def test_calibration_transform_accepts_valid_real_scalars():
    tx = CalibrationTransform(
        units="uV",
        conductivity=np.float32(0.33),
        distance=np.int32(50),
        scale=np.float32(2.5),
        offset=Fraction(1, 2),
    )
    assert isinstance(tx.scale, float) and tx.scale == pytest.approx(2.5)
    assert isinstance(tx.offset, float) and tx.offset == pytest.approx(0.5)


def test_apply_calibration_dict_probe_data_raises_epistemic_refusal():
    ro = ProbeReadout(name="dict_probe", kind="custom", data={"a": 1}, report={})
    tx = CalibrationTransform(units="uV", conductivity=0.33, distance=100.0, scale=2.0)
    with pytest.raises(EpistemicRefusal):
        apply_calibration(ro, tx)


@pytest.mark.parametrize("scale_kw", [{"scale": 2.0}, {"offset": 1.0}])
def test_apply_calibration_refuses_unmatched_field_units_with_transform(scale_kw):
    fld = _sample_field_output()
    tx = CalibrationTransform(units="T", conductivity=0.33, distance=100.0, **scale_kw)
    with pytest.raises(EpistemicRefusal):
        apply_calibration(fld, tx)


def test_apply_calibration_selective_scaling_preserved():
    fld = _sample_field_output()
    tx_uv = CalibrationTransform(units="uV", conductivity=0.33, distance=100.0, scale=10.0)
    cal = apply_calibration(fld, tx_uv)
    assert cal.epistemic_level == EPISTEMIC_CALIBRATED
    np.testing.assert_allclose(np.asarray(cal.lfp_proxy), np.asarray(fld.lfp_proxy) * 10.0)
    np.testing.assert_allclose(np.asarray(cal.phi_e_proxy), np.asarray(fld.phi_e_proxy) * 10.0)
    np.testing.assert_array_equal(np.asarray(cal.csd_proxy), np.asarray(fld.csd_proxy))


def test_apply_calibration_csd_unit_scales_csd_only():
    fld = _sample_field_output()
    tx_csd = CalibrationTransform(units="uA/mm^3", conductivity=0.33, distance=100.0, scale=3.0)
    cal = apply_calibration(fld, tx_csd)
    assert cal.epistemic_level == EPISTEMIC_CALIBRATED
    np.testing.assert_allclose(np.asarray(cal.csd_proxy), np.asarray(fld.csd_proxy) * 3.0)
    np.testing.assert_array_equal(np.asarray(cal.lfp_proxy), np.asarray(fld.lfp_proxy))


def test_apply_calibration_unmatched_unit_without_scale_or_offset_still_seals():
    fld = _sample_field_output()
    tx = CalibrationTransform(units="T", conductivity=0.33, distance=100.0)
    cal = apply_calibration(fld, tx)
    assert cal.epistemic_level == EPISTEMIC_CALIBRATED


# ─── lfp_proxy_probe, eeg_proxy_probe, meg_proxy_probe ────────────────────────


def test_lfp_proxy_probe_synthesized_contacts_with_integer_phi():
    phi = jnp.array([[0, 10, 20]], dtype=jnp.int32)
    out = lfp_proxy_probe(
        phi,
        contact_depths=jnp.array([0.25, 0.75], dtype=jnp.float32),
        allow_synthesized_field_contacts=True,
    )
    np.testing.assert_allclose(np.asarray(out.data), [[5.0, 15.0]], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    "phi",
    [
        jnp.array(1.0),
        jnp.ones((4,), dtype=jnp.float32),
        jnp.ones((2, 3, 4), dtype=jnp.float32),
    ],
)
def test_lfp_proxy_probe_rejects_non_2d_without_contact_depths(phi):
    with pytest.raises(ValueError, match="2D"):
        lfp_proxy_probe(phi)


def test_lfp_proxy_probe_rejects_0d_with_synthesized_contacts():
    with pytest.raises(ValueError, match="2D"):
        lfp_proxy_probe(
            jnp.array(1.0),
            contact_depths=jnp.array([0.5]),
            allow_synthesized_field_contacts=True,
        )


@pytest.mark.parametrize("probe_fn", [eeg_proxy_probe, meg_proxy_probe])
def test_eeg_meg_proxy_probe_validates_shape_and_n_sensors(probe_fn):
    with pytest.raises(ValueError):
        probe_fn(jnp.array(1.0))
    with pytest.raises(ValueError, match="n_sensors"):
        probe_fn(jnp.ones((5, 4), dtype=jnp.float32), n_sensors=8)
    with pytest.raises(ValueError, match="n_sensors"):
        probe_fn(jnp.ones((5, 4), dtype=jnp.float32), n_sensors=True)
    ok = probe_fn(jnp.ones((5, 4), dtype=jnp.float32), n_sensors=4)
    assert ok.report["observation"]["operator_chain"]["probe"]["n_sensors"] == 4
