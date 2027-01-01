"""Regression tests for scalar, shape, dtype, warning, overflow, and tracer-primal guards."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne.hdp_rules_pkpd  # noqa: F401
from jaxfne.emitters_hh import make_hh_params, reference_4comp_morphology, simulate_hh
from jaxfne.fields.ephaptic import disc_averaged_potential_v, kirchhoff_planar_source_matrix
from jaxfne.fields.kernel_lfp import ElectrodeProbe, make_dbc_probe, make_neuropixels_probe
from jaxfne.fields.proxy import (
    cable_filter_sources,
    cross_area_coherence,
    exponential_synaptic_trace,
    population_rate,
    spectrolaminar_psd,
    validate_source_field_status,
)
from jaxfne.hdp_rule import HDPRuleContext, get_hdp_rule
from jaxfne.multiscale.pkpd import CompartmentPKParams, step_compartment_pk

BAD_SCALARS = (
    True,
    False,
    np.bool_(True),
    np.array(True),
    jnp.bool_(True),
    10**400,
    1 + 2j,
    "12",
    b"12",
    bytearray(b"12"),
    np.str_("12"),
    np.bytes_(b"12"),
    np.array("12"),
    np.array(b"12"),
    np.array(1.0, dtype=object),
    np.array([1.0]),
)


def _pkpd_ctx(rule_params: dict) -> HDPRuleContext:
    desc, _ = get_hdp_rule("pkpd_modulation")
    zero_n = jnp.zeros((1,), dtype=jnp.float32)
    return HDPRuleContext(
        H=zero_n,
        aux=jnp.zeros((len(desc.aux_coords),), dtype=jnp.float32),
        v=zero_n,
        u=zero_n,
        spikes=zero_n,
        prev_spikes=zero_n,
        syn_state=zero_n,
        w=jnp.array([-1.0], dtype=jnp.float32),
        pre=jnp.zeros((1,), dtype=jnp.int32),
        post=jnp.zeros((1,), dtype=jnp.int32),
        exc_mask=jnp.zeros((1,), dtype=bool),
        dt=jnp.asarray(50.0, dtype=jnp.float32),
        n_neurons=1,
        rule_params=rule_params,
        key=jax.random.PRNGKey(0),
        dt_ms=50.0,
    )


# ---------------------------------------------------------------------------
# 1. hdp_rules_pkpd: min_w_scale scalar guard & raw PK array validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad", BAD_SCALARS)
def test_pkpd_min_w_scale_rejects_bad_scalars(bad) -> None:
    desc, rule_fn = get_hdp_rule("pkpd_modulation")
    params = {**desc.default_params, "min_w_scale": bad}
    with pytest.raises(ValueError, match="min_w_scale"):
        rule_fn(_pkpd_ctx(params))


@pytest.mark.parametrize(
    ("key", "bad_val"),
    [
        ("volumes_L", [1.0, True]),
        ("rate_matrix_per_s", [[-0.5, True], [0.0, -0.5]]),
        ("volumes_L", np.array([1.0], dtype=object)),
        ("volumes_L", np.array(["1.0"])),
        ("rate_matrix_per_s", np.array([[-0.5]], dtype=object)),
        ("rate_matrix_per_s", np.array([["-0.5"]])),
        ("volumes_L", [10**400]),
        ("rate_matrix_per_s", [[10**400]]),
    ],
)
def test_pkpd_validates_raw_pk_arrays_before_casting(key: str, bad_val) -> None:
    desc, rule_fn = get_hdp_rule("pkpd_modulation")
    other_key = "rate_matrix_per_s" if key == "volumes_L" else "volumes_L"
    if isinstance(bad_val, np.ndarray) and bad_val.shape == (2,):
        other_val = [[-0.5, 0.0], [0.0, -0.5]]
    elif isinstance(bad_val, list) and len(bad_val) == 2:
        other_val = [[-0.5, 0.0], [0.0, -0.5]] if key == "volumes_L" else [1.0, 1.0]
    else:
        other_val = [[-0.5]] if key == "volumes_L" else [1.0]
    params = {**desc.default_params, key: bad_val, other_key: other_val}
    with pytest.raises(ValueError):
        rule_fn(_pkpd_ctx(params))


# ---------------------------------------------------------------------------
# 2. step_compartment_pk: volumes_L shape validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("integrator", ["rk4", "exp"])
@pytest.mark.parametrize(
    "bad_vols",
    [
        jnp.array([], dtype=jnp.float32),
        jnp.array([1.0, 2.0], dtype=jnp.float32),
        jnp.array([[1.0]], dtype=jnp.float32),
        jnp.array(1.0, dtype=jnp.float32),
    ],
)
def test_step_compartment_pk_validates_volumes_shape(integrator: str, bad_vols) -> None:
    pk = CompartmentPKParams(
        rate_matrix_per_s=jnp.array([[-0.5]], dtype=jnp.float32),
        input_scale=1.0,
        k_e0_per_s=0.5,
        volumes_L=bad_vols,
    )
    with pytest.raises(ValueError, match="volumes_L"):
        step_compartment_pk(
            jnp.zeros((2,), dtype=jnp.float32),
            jnp.asarray(1.0, dtype=jnp.float32),
            0.1,
            pk,
            integrator=integrator,
        )


# ---------------------------------------------------------------------------
# 3. ephaptic: kirchhoff tol & object overflow, disc_averaged_potential_v scale
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_tol", BAD_SCALARS)
def test_kirchhoff_rejects_bad_tol_scalars(bad_tol) -> None:
    w = np.array([[1.0, -1.0]], dtype=np.float64)
    with pytest.raises(ValueError, match="tol"):
        kirchhoff_planar_source_matrix(w, tol=bad_tol)


def test_kirchhoff_rejects_object_overflow_plane_weights() -> None:
    w = np.array([[10**400, -10**400]], dtype=object)
    with pytest.raises(ValueError, match="plane_weights"):
        kirchhoff_planar_source_matrix(w)


def test_disc_averaged_potential_huge_d_over_tiny_r_float32() -> None:
    phi = disc_averaged_potential_v(
        jnp.float32(1e30),
        jnp.float32(1e-12),
        jnp.float32(1e-12),
        jnp.float32(1.0),
        jnp.float32(0.3),
    )
    want = 1e-12 / (4.0 * math.pi * 0.3 * 1e24)
    assert math.isfinite(float(phi)) and float(phi) > 0.0
    np.testing.assert_allclose(float(phi), want, rtol=1e-4)


# ---------------------------------------------------------------------------
# 4. proxy: validate_source_field_status warning & dt_ms scalar guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("status", ["not_calibrated", "non_calibrated", "uncalibrated_proxy"])
def test_validate_source_field_status_warns_when_not_calibrated(status: str) -> None:
    res = validate_source_field_status(cfg_metadata={"source_calibration_status": status})
    assert "uncalibrated_reduced_emitter_source" in res["warnings"]


def test_validate_source_field_status_no_warning_when_calibrated() -> None:
    res = validate_source_field_status(cfg_metadata={"source_calibration_status": "calibrated"})
    assert "uncalibrated_reduced_emitter_source" not in res["warnings"]


@pytest.mark.parametrize("bad_dt", BAD_SCALARS)
def test_proxy_dt_ms_rejects_bad_scalars(bad_dt) -> None:
    spikes2d = jnp.ones((8, 2), dtype=jnp.float32)
    tau_s = jnp.full((2,), 0.002, dtype=jnp.float32)
    x = np.linspace(0.0, 1.0, 300, dtype=np.float32)
    y = np.linspace(0.0, 1.0, 300, dtype=np.float32)

    with pytest.raises(ValueError, match="dt_ms"):
        exponential_synaptic_trace(spikes2d, tau_ms=5.0, dt_ms=bad_dt)
    with pytest.raises(ValueError, match="dt_ms"):
        spectrolaminar_psd(spikes2d, dt_ms=bad_dt)
    with pytest.raises(ValueError, match="dt_ms"):
        population_rate(spikes2d, dt_ms=bad_dt)
    with pytest.raises(ValueError, match="dt_ms"):
        cross_area_coherence(x, y, dt_ms=bad_dt)
    with pytest.raises(ValueError, match="dt_ms"):
        cable_filter_sources(spikes2d, tau_s, dt_ms=bad_dt)


# ---------------------------------------------------------------------------
# 5. kernel_lfp: ElectrodeProbe, make_dbc_probe, make_neuropixels_probe guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad", BAD_SCALARS)
def test_kernel_lfp_probe_scalars_reject_bad_values(bad) -> None:
    pos = np.zeros((2, 3), dtype=np.float64)
    with pytest.raises(ValueError):
        ElectrodeProbe(name="p", positions_um=pos, contact_impedance_mohm=bad)
    with pytest.raises(ValueError):
        ElectrodeProbe(name="p", positions_um=pos, angle_deg=bad)
    with pytest.raises(ValueError):
        ElectrodeProbe(name="p", positions_um=pos, azimuth_deg=bad)
    with pytest.raises(ValueError):
        ElectrodeProbe(name="p", positions_um=pos, tip_um=(bad, 0.0, 0.0))
    with pytest.raises(ValueError):
        make_dbc_probe(contact_impedance_mohm=bad)
    with pytest.raises(ValueError):
        make_dbc_probe(angle_deg=bad)
    with pytest.raises(ValueError):
        make_dbc_probe(azimuth_deg=bad)
    with pytest.raises(ValueError):
        make_dbc_probe(x_um=bad)
    with pytest.raises(ValueError):
        make_neuropixels_probe(stagger_um=bad)
    with pytest.raises(ValueError):
        make_neuropixels_probe(angle_deg=bad)
    with pytest.raises(ValueError):
        make_neuropixels_probe(azimuth_deg=bad)
    with pytest.raises(ValueError):
        make_neuropixels_probe(contact_impedance_mohm=bad)
    with pytest.raises(ValueError):
        make_neuropixels_probe(tip_z_um=bad)


@pytest.mark.parametrize(
    "bad_pos",
    [
        np.array([[True, False, False]]),
        np.array([["1.0", "2.0", "3.0"]]),
        np.array([[b"1", b"2", b"3"]]),
        np.array([[1 + 2j, 0.0, 0.0]]),
        np.array([[1.0, 2.0, 3.0]], dtype=object),
        np.array([[10**400, 0.0, 0.0]]),
        [[1.0, True, 0.0]],
    ],
)
def test_electrode_probe_rejects_bad_positions_dtype(bad_pos) -> None:
    with pytest.raises(ValueError, match="positions_um"):
        ElectrodeProbe(name="p", positions_um=bad_pos)


# ---------------------------------------------------------------------------
# 6. gsdr: object dtype scalar & non-0d loss
# ---------------------------------------------------------------------------


def test_gsdr_rejects_object_scalar_and_non_scalar_loss() -> None:
    optax = pytest.importorskip("optax")
    from jaxfne.optim.gsdr import _is_disallowed_scalar, gsdr_mcdp_transform

    assert _is_disallowed_scalar(np.array(1.0, dtype=object))
    assert _is_disallowed_scalar(np.array(10**400))

    tx = gsdr_mcdp_transform(inner_optimizer=optax.sgd(0.1))
    params = jnp.array([1.0, 2.0], dtype=jnp.float32)
    st = tx.init(params)
    grads = jnp.zeros_like(params)
    key = jax.random.PRNGKey(0)
    ones = jnp.ones_like(params)

    for bad_loss in (
        np.array([1.0], dtype=np.float32),
        jnp.array([1.0, 2.0], dtype=jnp.float32),
        np.array(1.0, dtype=object),
        10**400,
    ):
        with pytest.raises(ValueError, match="loss"):
            tx.update(grads, st, params, loss=bad_loss, key=key, mcdp=ones)


# ---------------------------------------------------------------------------
# 7. agsdr: post-cast alpha_ema_decay rounding to 1.0
# ---------------------------------------------------------------------------


def test_agsdr_rejects_alpha_ema_decay_rounding_to_one() -> None:
    optax = pytest.importorskip("optax")
    from jaxfne.optim.agsdr import agsdr_optax_transform

    tx = agsdr_optax_transform(optax.sgd(0.1), mode="AGSDR-H", alpha_ema_decay=1.0 - 1e-8)
    with pytest.raises(ValueError, match="alpha_ema_decay"):
        tx.init(jnp.array([1.0, 2.0], dtype=jnp.float32))


# ---------------------------------------------------------------------------
# 8. emitters_hh: multi-comp eager jax.jvp validates concrete primal ou_sigma/ou_tau
# ---------------------------------------------------------------------------


def test_hh_multi_jvp_rejects_bad_concrete_primal_ou_sigma_and_ou_tau() -> None:
    base = dict(
        params=make_hh_params(["E", "Ig"]),
        n_steps=5,
        dt_ms=0.025,
        morphology=reference_4comp_morphology(),
        stim_comp=2,
        record_comp=0,
        receptor_e_rev=(0.0,),
        receptor_tau_r=(0.2,),
        receptor_tau_d=(2.0,),
        receptor_slope=(5.0,),
        receptor_vth=(-20.0,),
        I_ext=np.asarray([8.0, 0.0], dtype=np.float32),
        ou_key=jax.random.PRNGKey(0),
    )
    good_sig = jnp.asarray([0.02, 0.01], dtype=jnp.float32)
    good_tau = jnp.asarray([15.0, 25.0], dtype=jnp.float32)
    ones = jnp.ones((2,), dtype=jnp.float32)

    for bad_sig in (
        jnp.asarray([float("nan"), 0.01], dtype=jnp.float32),
        jnp.asarray([float("inf"), 0.01], dtype=jnp.float32),
    ):
        with pytest.raises(ValueError, match="ou_sigma"):
            jax.jvp(
                lambda s: simulate_hh(**base, ou_sigma=s, ou_tau=good_tau)["V_mV"],
                (bad_sig,),
                (ones,),
            )

    for bad_tau in (
        jnp.asarray([0.0, 25.0], dtype=jnp.float32),
        jnp.asarray([-5.0, 25.0], dtype=jnp.float32),
        jnp.asarray([float("nan"), 25.0], dtype=jnp.float32),
        jnp.asarray([float("inf"), 25.0], dtype=jnp.float32),
    ):
        with pytest.raises(ValueError, match="ou_tau"):
            jax.jvp(
                lambda t: simulate_hh(**base, ou_sigma=good_sig, ou_tau=t)["V_mV"],
                (bad_tau,),
                (ones,),
            )
