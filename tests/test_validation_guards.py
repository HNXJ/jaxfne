"""Tests of validation guards, merged from 4 files; each part starts with its old file name."""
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

# --- validation_edge_guards ---
# Regression tests for scalar, shape, dtype, warning, overflow, and tracer-primal guards.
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


# --- validation_guards ---
# Focused regression tests for validation guardrails and numerical checks.
import warnings

from jaxfne.fields.solvers import experimental_poisson_1d
from jaxfne.validation import (
    CalibrationSpec,
    build_poisson_admissibility_report,
    compilation_registry,
    is_valid_signal,
    make_gauge_diagnostic,
    make_manufactured_residual_diagnostic,
    make_recompilation_guard,
    make_source_balance_diagnostic,
    validate_diagonal_conductivity,
    validate_full_spd_conductivity,
    validate_poisson_gauge_condition,
    validate_poisson_source_conservation,
    validate_poisson_spd_conductivity,
    validate_scalar_conductivity,
)


class TestPoissonToleranceAndSPDGuards:
    @pytest.mark.parametrize("bad_tol", [True, np.bool_(True), float("nan"), float("inf"), -1e-6])
    def test_poisson_spd_rejects_invalid_tolerance(self, bad_tol):
        with pytest.raises((ValueError, TypeError)):
            validate_poisson_spd_conductivity(np.eye(2), tolerance=bad_tol)

    @pytest.mark.parametrize("bad_tol", [True, np.bool_(False), float("nan"), float("inf"), -1e-6])
    def test_poisson_source_conservation_rejects_invalid_tolerance(self, bad_tol):
        with pytest.raises((ValueError, TypeError)):
            validate_poisson_source_conservation(1.0, -1.0, tolerance=bad_tol)

    @pytest.mark.parametrize("bad_tol", [True, np.bool_(True), float("nan"), float("inf"), -1e-6])
    def test_poisson_gauge_rejects_invalid_tolerance(self, bad_tol):
        with pytest.raises((ValueError, TypeError)):
            validate_poisson_gauge_condition(0.0, tolerance=bad_tol)

    @pytest.mark.parametrize(
        "sigma",
        [
            np.diag([1.0, 0.0]),
            np.diag([1.0, -1e-9]),
        ],
    )
    def test_poisson_spd_rejects_zero_and_tiny_negative_eigenvalues(self, sigma):
        ok, msg = validate_poisson_spd_conductivity(sigma, tolerance=1e-8)
        assert ok is False
        assert "positive definite" in msg

    def test_poisson_spd_accepts_strictly_positive_tiny_eigenvalue(self):
        ok, _ = validate_poisson_spd_conductivity(np.eye(2) * 1e-10, tolerance=1e-9)
        assert ok is True

    def test_poisson_spd_handles_3d_batched_tensors(self):
        valid_batch = np.array(
            [
                [[2.0, 0.5], [0.5, 1.0]],
                [[3.0, 0.1], [0.1, 2.0]],
            ],
            dtype=np.float64,
        )
        ok, msg = validate_poisson_spd_conductivity(valid_batch)
        assert ok is True, msg

        asym_batch = np.array(
            [
                [[100.0, 0.0], [0.0, 100.0]],
                [[1.0, 0.5], [0.0, 1.0]],
            ],
            dtype=np.float64,
        )
        ok_bad, msg_bad = validate_poisson_spd_conductivity(asym_batch)
        assert ok_bad is False
        assert "not symmetric" in msg_bad

    @pytest.mark.parametrize(
        "sigma",
        [
            np.empty((0, 0), dtype=np.float64),
            np.eye(2, dtype=bool),
            np.eye(2, dtype=np.complex128),
            np.array([[1.0, 0.0], [0.0, np.nan]]),
        ],
    )
    def test_poisson_spd_rejects_empty_bool_complex_nonfinite(self, sigma):
        ok, _ = validate_poisson_spd_conductivity(sigma)
        assert ok is False


class TestRecompilationGuardModeRestoration:
    def test_make_recompilation_guard_restores_global_mode(self):
        compilation_registry.reset()
        compilation_registry.set_mode("warning")

        fn_off = jax.jit(
            make_recompilation_guard(
                lambda x: x + 1.0,
                name="restore_off_test",
                recompilation_guard="off",
                B=1,
                Z=1,
                C=1,
                T=1,
            )
        )
        _ = fn_off(1.0)
        assert compilation_registry.mode == "warning"

        fn_exc = jax.jit(
            make_recompilation_guard(
                lambda x: x + 2.0,
                name="restore_exc_test",
                recompilation_guard="exception",
                B=1,
                Z=1,
                C=1,
                T=1,
            )
        )
        _ = fn_exc(1.0)
        assert compilation_registry.mode == "warning"

    def test_make_recompilation_guard_restores_mode_on_exception(self):
        compilation_registry.reset()
        compilation_registry.set_mode("warning")

        fn = jax.jit(
            make_recompilation_guard(
                lambda x: x + 1.0,
                name="restore_on_err",
                recompilation_guard="exception",
                B=1,
                Z=1,
                C=1,
                T=1,
            )
        )
        _ = fn(1.0)
        assert compilation_registry.mode == "warning"

        # Force duplicate trace under exception mode and verify mode still restored
        raw = make_recompilation_guard(
            lambda x: x + 1.0,
            name="restore_on_err",
            recompilation_guard="exception",
            B=1,
            Z=1,
            C=1,
            T=1,
        )
        with pytest.raises(ValueError, match="compiled 2 times"):
            raw(1.0)
        assert compilation_registry.mode == "warning"


class TestConductivityValidatorGuards:
    @pytest.mark.parametrize("bad_tol", [True, np.bool_(True), float("nan"), float("inf"), -1e-6])
    @pytest.mark.parametrize(
        "fn",
        [validate_scalar_conductivity, validate_diagonal_conductivity, validate_full_spd_conductivity],
    )
    def test_conductivity_validators_reject_invalid_tolerance(self, fn, bad_tol):
        arg = 1.0 if fn is validate_scalar_conductivity else np.eye(2)
        with pytest.raises((ValueError, TypeError)):
            fn(arg, tolerance=bad_tol)

    @pytest.mark.parametrize("val", [True, False, np.bool_(True)])
    def test_scalar_conductivity_rejects_bool(self, val):
        res = validate_scalar_conductivity(val)
        assert res["is_valid"] is False
        assert res["status"] == "not_numeric"

    @pytest.mark.parametrize(
        "sigma",
        [
            np.empty((0, 0), dtype=np.float64),
            np.eye(2, dtype=bool),
            np.eye(2, dtype=np.complex128),
        ],
    )
    @pytest.mark.parametrize("fn", [validate_diagonal_conductivity, validate_full_spd_conductivity])
    def test_matrix_conductivity_rejects_empty_bool_complex(self, fn, sigma):
        res = fn(sigma)
        assert res["is_valid"] is False
        assert res["is_spd"] is False

    def test_diagonal_off_diag_nan_classified_as_non_finite(self):
        sigma = np.array([[1.0, np.nan], [0.0, 2.0]])
        res = validate_diagonal_conductivity(sigma)
        assert res["is_valid"] is False
        assert res["is_finite"] is False
        assert res["status"] == "non_finite_elements"

    def test_diagonal_zero_tolerance_accepts_exact_diagonal(self):
        res = validate_diagonal_conductivity(np.diag([1.0, 2.0]), tolerance=0.0)
        assert res["is_valid"] is True

    def test_full_spd_zero_tolerance_accepts_exact_symmetric(self):
        res = validate_full_spd_conductivity(np.array([[2.0, 0.5], [0.5, 1.0]]), tolerance=0.0)
        assert res["is_valid"] is True

    def test_full_spd_condition_number_unbiased_for_small_min_eig(self):
        sigma = np.diag([1.0, 1e-15])
        res = validate_full_spd_conductivity(sigma, tolerance=0.0)
        assert res["is_valid"] is True
        assert res["condition_number"] == pytest.approx(1e15, rel=1e-6)


class TestSignalAndGaugePrecisionGuards:
    def test_gauge_diagnostic_preserves_float64_precision(self):
        arr = np.array([1e8, 1.0, -1e8], dtype=np.float64)
        diag = make_gauge_diagnostic(field_array=arr, operator_path="physical_candidate")
        assert diag["status"] == "checked"
        assert math.isclose(diag["residual"], 1.0 / 3.0, rel_tol=1e-12)

    def test_is_valid_signal_preserves_numpy_float64_range(self):
        # 1e100 is finite in float64 but overflows to inf in float32.
        sig = {
            "V_m": np.array([1e100, -1e100], dtype=np.float64),
            "spikes": np.array([0.0, 1.0], dtype=np.float64),
        }
        assert is_valid_signal(sig) is True

    def test_is_valid_signal_does_not_swallow_concretization_error(self):
        def f(x):
            return is_valid_signal({"V_m": x, "spikes": jnp.zeros_like(x)})

        with pytest.raises(jax.errors.ConcretizationTypeError):
            jax.jit(f)(jnp.array([1.0, 2.0]))

    def test_is_valid_signal_concretization_error_even_if_first_array_invalid(self):
        def f(x):
            return is_valid_signal({"V_m": np.array([np.nan]), "spikes": x})

        with pytest.raises(jax.errors.ConcretizationTypeError):
            jax.jit(f)(jnp.array([1.0]))


class TestPoissonReportManifestOverrideAndLowGuards:
    def test_source_incompatible_manifest_cannot_be_masked_by_caller_integrals(self):
        phi, _, manifest = experimental_poisson_1d(jnp.ones(41), jnp.ones(40), 0.1)
        assert manifest["source_compatible"] is False
        report = build_poisson_admissibility_report(
            conductivity=jnp.eye(3),
            integrated_source=1.0,
            integrated_boundary_flux=-1.0,
            mean_potential=0.0,
            phi_e=phi,
            J_e=jnp.zeros((4, 4, 3)),
            CSD=jnp.zeros((4, 4)),
            boundary_condition="mean_zero_neumann",
            solver_manifest=manifest,
            converged=False,
        )
        assert report["gates"]["source_conservation"]["verdict"] == "FAIL"
        assert report["admissibility_status"] == "not_admissible"

    @pytest.mark.parametrize("bad_res", [True, np.bool_(False), float("nan"), float("inf"), -1e-4])
    def test_report_rejects_invalid_solver_residual_l2(self, bad_res):
        phi, _, manifest = experimental_poisson_1d(jnp.array([1.0, -1.0, 0.0, 0.0, 0.0]), 1.0, 0.1)
        with pytest.raises((ValueError, TypeError)):
            build_poisson_admissibility_report(
                phi_e=phi,
                solver_residual_l2=bad_res,
                boundary_condition="mean_zero_neumann",
                solver_manifest=manifest,
                converged=True,
            )

    @pytest.mark.parametrize("bad_n", [True, np.bool_(True), -1, 1.5, "10"])
    def test_report_rejects_invalid_n_iterations(self, bad_n):
        phi, _, manifest = experimental_poisson_1d(jnp.array([1.0, -1.0, 0.0, 0.0, 0.0]), 1.0, 0.1)
        with pytest.raises((ValueError, TypeError)):
            build_poisson_admissibility_report(
                phi_e=phi,
                n_iterations=bad_n,
                boundary_condition="mean_zero_neumann",
                solver_manifest=manifest,
                converged=True,
            )

    def test_report_preserves_unknown_provenance_as_incomplete(self):
        phi, _, manifest = experimental_poisson_1d(jnp.array([1.0, -1.0, 0.0, 0.0, 0.0]), 1.0, 0.1)
        hand = {k: v for k, v in manifest.items() if k != "receipt"}
        report = build_poisson_admissibility_report(
            conductivity=jnp.eye(3),
            integrated_source=1.0,
            integrated_boundary_flux=-1.0,
            mean_potential=0.0,
            phi_e=phi,
            J_e=jnp.zeros((4, 4, 3)),
            CSD=jnp.zeros((4, 4)),
            boundary_condition="mean_zero_neumann",
            solver_manifest=hand,
            converged=True,
        )
        assert report["solver_metadata"]["solver_provenance"] == "UNKNOWN"
        assert report["gates"]["solver_provenance"]["verdict"] == "NOT_EVALUATED"
        assert report["admissibility_status"] == "incomplete"


class TestBoolAndNonFiniteLowGuards:
    @pytest.mark.parametrize("bad_scale", [True, np.bool_(True), float("nan"), float("inf"), 0.0, -2.0])
    def test_calibration_spec_rejects_invalid_scale(self, bad_scale):
        with pytest.raises((ValueError, TypeError)):
            CalibrationSpec(name="ok", target="field", scale=bad_scale)

    @pytest.mark.parametrize("bad_target", ["", "   ", "\t\n"])
    def test_calibration_spec_rejects_whitespace_target(self, bad_target):
        with pytest.raises(ValueError):
            CalibrationSpec(name="ok", target=bad_target)

    @pytest.mark.parametrize("bad_name", [None, "", "   "])
    def test_calibration_spec_rejects_none_or_blank_name(self, bad_name):
        with pytest.raises((ValueError, TypeError)):
            CalibrationSpec(name=bad_name, target="field")

    @pytest.mark.parametrize("bad_val", [True, np.bool_(False), float("nan"), float("inf")])
    def test_source_balance_rejects_bool_and_nonfinite_residual(self, bad_val):
        with pytest.raises((ValueError, TypeError)):
            make_source_balance_diagnostic(operator_path="physical_candidate", residual=bad_val)

    @pytest.mark.parametrize("bad_val", [True, np.bool_(True), float("nan"), float("inf"), -0.1])
    def test_manufactured_residual_rejects_bool_nonfinite_negative(self, bad_val):
        with pytest.raises((ValueError, TypeError)):
            make_manufactured_residual_diagnostic(
                operator_path="physical_candidate", residual_l2_relative=bad_val
            )

    @pytest.mark.parametrize(
        "arr",
        [
            np.array([], dtype=np.float64),
            np.array([1.0, np.nan]),
            np.array([1.0, np.inf]),
            np.array([True, False]),
            np.array([1.0 + 1.0j]),
            np.array([1e308, 1e308], dtype=np.float64),
        ],
    )
    def test_gauge_diagnostic_rejects_empty_bool_complex_nonfinite(self, arr):
        with pytest.raises((ValueError, TypeError)):
            make_gauge_diagnostic(field_array=arr, operator_path="physical_candidate")

    @pytest.mark.parametrize("args", [(True, -1.0), (1.0, False), (np.bool_(True), -1.0)])
    def test_poisson_source_conservation_rejects_bool_integrals(self, args):
        ok, _, residual = validate_poisson_source_conservation(*args)
        assert ok is False
        assert residual is None

    @pytest.mark.parametrize("val", [True, False, np.bool_(False)])
    def test_poisson_gauge_rejects_bool_mean(self, val):
        ok, _ = validate_poisson_gauge_condition(val)
        assert ok is False

    def test_no_unwanted_warning_leakage_from_import_check(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert is_valid_signal({"V_m": np.array([1.0]), "spikes": np.array([0.0])}) is True


# --- validation_polish_guards ---
# Regression tests for validation and edge-case guards across fields, optim, vis, and helpers.
import importlib

from jaxfne import connectivity as conn_mod
from jaxfne import neuronal_tensor as nt
from jaxfne.fields import ephaptic, proxy
from jaxfne.tutorial_utils import (
    build_laminar_column,
    make_laminar_column_config,
    make_stimulus,
    simulate_laminar_trials,
)
from jaxfne.vis import exporters, spectra, traces

kernel_lfp = importlib.import_module("jaxfne.fields.kernel_lfp")


# ---------------------------------------------------------------------------
# 2. kernel_lfp: _positive routes through _finite_real; ElectrodeProbe.tip_um
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad", [True, np.bool_(True), "2.0", 1 + 0j, np.array([1.0]), 10**400, 0.0, -1.0, float("nan"), float("inf")])
def test_kernel_lfp_positive_rejects_bad_scalars(bad) -> None:
    with pytest.raises(ValueError):
        kernel_lfp._positive("x", bad)


@pytest.mark.parametrize("bad_tip", [np.array(1.0), np.ones((3, 1))])
def test_electrode_probe_rejects_non_1d_tip_um(bad_tip) -> None:
    pos = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    with pytest.raises(ValueError, match="tip_um"):
        kernel_lfp.ElectrodeProbe(name="p", positions_um=pos, tip_um=bad_tip)


# ---------------------------------------------------------------------------
# 3. ephaptic: plane_weights rejects string/object/bool/complex array dtypes
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad_weights",
    [
        np.array([["1.0", "-1.0"]]),
        np.array([[b"1.0", b"-1.0"]]),
        np.array([[1.0, -1.0]], dtype=object),
        np.array([[True, False]]),
        np.array([[1.0 + 0j, -1.0 + 0j]]),
    ],
)
def test_kirchhoff_rejects_disallowed_plane_weights_dtypes(bad_weights) -> None:
    with pytest.raises(ValueError, match="plane_weights"):
        ephaptic.kirchhoff_planar_source_matrix(bad_weights)


# ---------------------------------------------------------------------------
# 4. proxy: exponential_synaptic_trace tau_ms and teaching_control dt_ms
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_tau", [True, np.bool_(True), "1.0", 1 + 0j, np.array([1.0]), 10**400, 0.0, -1.0, float("nan"), float("inf")])
def test_exponential_synaptic_trace_rejects_bad_tau_ms(bad_tau) -> None:
    spikes = jnp.zeros((4, 2), dtype=jnp.float32)
    with pytest.raises(ValueError, match="tau_ms"):
        proxy.exponential_synaptic_trace(spikes, tau_ms=bad_tau, dt_ms=0.5)


@pytest.mark.parametrize("bad_dt", [True, np.bool_(True), "0.5", 1 + 0j, np.array([0.5]), 10**400, 0.0, -0.5, float("nan"), float("inf")])
def test_teaching_control_resonance_source_rejects_bad_dt_ms(bad_dt) -> None:
    neurons = {"area": ["V1", "V1"], "layer": ["L23", "L5"]}
    with pytest.raises(ValueError, match="dt_ms"):
        proxy.teaching_control_spectrolaminar_resonance_source(neurons, n_steps=4, dt_ms=bad_dt)


# ---------------------------------------------------------------------------
# 5. optax_loops: overflow-safe midpoint 0.5 * lows + 0.5 * highs
# ---------------------------------------------------------------------------
def test_optax_loops_midpoint_formula_is_overflow_safe() -> None:
    lows = jnp.asarray([2e38], dtype=jnp.float32)
    highs = jnp.asarray([3e38], dtype=jnp.float32)
    naive = 0.5 * (lows + highs)
    safe = 0.5 * lows + 0.5 * highs
    assert not math.isfinite(float(naive[0]))
    assert math.isfinite(float(safe[0]))
    assert float(safe[0]) == pytest.approx(2.5e38, rel=1e-5)

    # Opposite-sign extremes overflow highs - lows, while 0.5 * lows + 0.5 * highs stays finite.
    neg_low = jnp.asarray([-3e38], dtype=jnp.float32)
    pos_high = jnp.asarray([3e38], dtype=jnp.float32)
    diff_form = neg_low + 0.5 * (pos_high - neg_low)
    split_form = 0.5 * neg_low + 0.5 * pos_high
    assert not math.isfinite(float(diff_form[0]))
    assert math.isfinite(float(split_form[0]))
    assert float(split_form[0]) == 0.0

    # Guard that optax_loops.py uses the overflow-safe split midpoint formula.
    import inspect

    from jaxfne.optim import optax_loops

    src = inspect.getsource(optax_loops)
    assert "0.5 * (lows + highs)" not in src
    assert "0.5 * lows + 0.5 * highs" in src


# ---------------------------------------------------------------------------
# 6. connectivity: _validate_multinomial_in_degree OverflowError -> ValueError
# ---------------------------------------------------------------------------
def test_validate_multinomial_in_degree_overflow_raises_value_error() -> None:
    with pytest.raises(ValueError, match="in_degree"):
        conn_mod._validate_multinomial_in_degree("conn", 10**400)


# ---------------------------------------------------------------------------
# 7. neuronal_tensor: _wire_connection rejects non-finite reversal_mV
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_rev", [float("nan"), float("inf"), float("-inf")])
def test_wire_connection_rejects_non_finite_reversal_mV(bad_rev) -> None:
    import jaxfne as jtfne

    conn = nt.AreaConnection(
        source_area="V1",
        target_area="V1",
        source_layer="L4",
        target_layer="L4",
        source_neuron_type="E",
        target_neuron_type="E",
        mechanism="AMPA",
        probability=0.5,
        static=nt.StaticParams(
            dT_ms=5.0,
            reversal_potentials_mV={"AMPA": bad_rev},
        ),
        plastic=nt.PlasticParams(w_mech=0.1),
    )
    cfg = jtfne.configuration().network(n=4)
    with pytest.raises(ValueError, match="non-finite reversal potential"):
        nt._wire_connection(
            cfg,
            conn,
            rule_name="r0",
            source_area="V1",
            target_area="V1",
            total_n=4,
            declared_mechanisms={},
        )


# ---------------------------------------------------------------------------
# 8. vis.traces.summary: invalid dt_ms must not leak an open figure
# ---------------------------------------------------------------------------
def test_traces_summary_invalid_dt_ms_does_not_leak_figure() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.close("all")
    before = len(plt.get_fignums())
    with pytest.raises(ValueError, match="dt_ms"):
        traces.summary(np.zeros((10, 2)), dt_ms=-1.0)
    assert len(plt.get_fignums()) == before


# ---------------------------------------------------------------------------
# 9. vis.spectra.spectrogram: 2-D array with 0 columns raises ValueError
# ---------------------------------------------------------------------------
def test_spectrogram_rejects_zero_column_2d_array() -> None:
    import matplotlib

    matplotlib.use("Agg")
    with pytest.raises(ValueError, match="non-empty"):
        spectra.spectrogram(np.zeros((10, 0), dtype=np.float64))


# ---------------------------------------------------------------------------
# 10. tutorial_utils: make_stimulus OverflowError; simulate_laminar_trials empty target_cells
# ---------------------------------------------------------------------------
def test_make_stimulus_pulses_overflow_raises_value_error() -> None:
    with pytest.raises(ValueError, match="overflows"):
        make_stimulus(
            duration_ms=10.0,
            dt_ms=0.5,
            kind="pulses",
            pulse_period_ms=1e308,
            pulse_width_ms=1.0,
        )


def test_simulate_laminar_trials_validates_empty_target_cells_dtype_and_shape() -> None:
    cfg = make_laminar_column_config(
        areas=("V1",),
        cell_types=("E", "PV"),
        n_neuron_per_column=12,
        duration_ms=5.0,
        dt_ms=0.5,
        n_trials=1,
        n_contacts=4,
        freq_count=8,
    )
    model = build_laminar_column(cfg)
    stim = np.ones(10, dtype=np.float32)
    with pytest.raises(ValueError, match="dtype"):
        simulate_laminar_trials(
            model, cfg, stimulus=stim, target_cells=np.array([], dtype=np.float64), n_trials=1
        )
    with pytest.raises(ValueError, match="shape"):
        simulate_laminar_trials(
            model, cfg, stimulus=stim, target_cells=np.array([], dtype=bool), n_trials=1
        )


# ---------------------------------------------------------------------------
# 11. vis.exporters: dead plotly branch removed; invalid format still refused
# ---------------------------------------------------------------------------
def test_export_figure_rejects_unsupported_format(tmp_path) -> None:
    with pytest.raises(ValueError, match="unsupported export format"):
        exporters.export_figure(object(), tmp_path / "fig", formats=("bmp",))


# --- failopen_logic_guards ---
# Red-first regression tests for fail-closed script guards and output hygiene.
import json
import pathlib
import subprocess
import sys
import types
from types import SimpleNamespace

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"


def _load_script(name: str, filename: str) -> types.ModuleType:
    path = SCRIPTS_DIR / filename
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_optimize_import_guard(tmp_path: pathlib.Path, script_name: str) -> subprocess.CompletedProcess[str]:
    fake_pkg = tmp_path / "site-packages" / "jaxfne"
    fake_pkg.mkdir(parents=True)
    (fake_pkg / "__init__.py").write_text("__all__ = []\n__version__ = '0.0.0'\n", encoding="utf-8")

    driver = tmp_path / f"check_{script_name}"
    script_path = SCRIPTS_DIR / script_name
    driver.write_text(
        "\n".join([
            "import importlib.util",
            "import pathlib",
            "import sys",
            f"fake_init = pathlib.Path({str(fake_pkg / '__init__.py')!r})",
            "spec = importlib.util.spec_from_file_location('jaxfne', fake_init)",
            "mod = importlib.util.module_from_spec(spec)",
            "sys.modules['jaxfne'] = mod",
            "spec.loader.exec_module(mod)",
            f"script = pathlib.Path({str(script_path)!r})",
            "s_spec = importlib.util.spec_from_file_location('target_script', script)",
            "s_mod = importlib.util.module_from_spec(s_spec)",
            "s_spec.loader.exec_module(s_mod)",
        ]) + "\n",
        encoding="utf-8",
    )
    return subprocess.run(
        [sys.executable, "-O", str(driver)],
        capture_output=True,
        text=True,
        cwd=str(tmp_path),
    )


class _BrokenArray:
    def __array__(self, dtype=None):
        raise RuntimeError("boom array conversion")


class _BrokenField:
    @property
    def lfp_proxy(self):
        raise RuntimeError("boom lfp")

    @property
    def csd_proxy(self):
        raise RuntimeError("boom csd")

    @property
    def phi_e_proxy(self):
        raise RuntimeError("boom phi_e")

    @property
    def source_proxy(self):
        raise RuntimeError("boom source_proxy")

    @property
    def contact_depths(self):
        raise RuntimeError("boom contact_depths")


class _BrokenManifest:
    def get(self, key, default=None):
        raise RuntimeError(f"boom manifest {key}")


# ---------------------------------------------------------------------------
# generate_tutorial_figures.py
# ---------------------------------------------------------------------------
def test_tutorial_figures_repo_import_guard_survives_optimize(tmp_path):
    proc = _run_optimize_import_guard(tmp_path, "generate_tutorial_figures.py")
    assert proc.returncode != 0
    assert "RuntimeError" in proc.stderr
    assert "P-025" in proc.stderr


def test_tutorial_figures_safe_to_numpy_fails_loudly():
    mod = _load_script("gtf_safe_np", "generate_tutorial_figures.py")
    with pytest.raises(RuntimeError, match="boom array conversion"):
        mod.safe_to_numpy(_BrokenArray())


@pytest.mark.parametrize(
    ("fn_name", "use_manifest"),
    [
        ("gen_lfp_proxy_trace", False),
        ("gen_csd_proxy_heatmap", False),
        ("gen_phi_e_proxy_heatmap", False),
        ("gen_source_proxy_spatial", False),
        ("gen_conservation_diagnostics", True),
        ("gen_contact_depths_profile", False),
    ],
)
def test_tutorial_figures_generators_fail_loudly(tmp_path, fn_name, use_manifest):
    mod = _load_script(f"gtf_{fn_name}", "generate_tutorial_figures.py")
    fn = getattr(mod, fn_name)
    if use_manifest:
        with pytest.raises(RuntimeError, match="boom manifest"):
            fn(_BrokenManifest(), tmp_path)
    else:
        signals = SimpleNamespace(field=_BrokenField())
        with pytest.raises(RuntimeError, match="boom"):
            fn(signals, tmp_path)


def test_tutorial_figures_main_does_not_swallow_generator_errors(monkeypatch, tmp_path):
    mod = _load_script("gtf_main_err", "generate_tutorial_figures.py")
    monkeypatch.setattr(mod, "simulate", lambda: (SimpleNamespace(), {}))

    def _boom(_arg, _out):
        raise RuntimeError("generator exploded")

    monkeypatch.setattr(mod, "gen_spike_raster", _boom)
    monkeypatch.setattr(sys, "argv", ["generate_tutorial_figures.py", "--output-dir", str(tmp_path / "figs")])
    with pytest.raises(RuntimeError, match="generator exploded"):
        mod.main()


def test_tutorial_figures_exit_code_1_and_relative_manifest_path(monkeypatch, tmp_path):
    mod = _load_script("gtf_exit_code", "generate_tutorial_figures.py")
    out_dir = tmp_path / "custom_figs"

    monkeypatch.setattr(mod, "simulate", lambda: (SimpleNamespace(), {}))

    def _make_one(_arg, out):
        p = out / "01_spike_raster.png"
        p.write_bytes(b"png")
        return {"filename": "01_spike_raster.png", "title": "Spike Raster", "type": "behavioral", "uses_real_data": True}

    def _skip(_arg, _out):
        return None

    for name in (
        "gen_voltage_traces",
        "gen_source_proxy_heatmap",
        "gen_lfp_proxy_trace",
        "gen_csd_proxy_heatmap",
        "gen_phi_e_proxy_heatmap",
        "gen_source_proxy_spatial",
        "gen_conservation_diagnostics",
        "gen_contact_depths_profile",
        "gen_firing_rate_raster",
        "gen_status_summary",
        "gen_spectral_summary",
    ):
        monkeypatch.setattr(mod, name, _skip)
    monkeypatch.setattr(mod, "gen_spike_raster", _make_one)
    monkeypatch.setattr(sys, "argv", ["generate_tutorial_figures.py", "--output-dir", str(out_dir)])

    rc = mod.main()
    assert rc == 1

    manifest = json.loads((out_dir / "figure_manifest.json").read_text(encoding="utf-8"))
    assert manifest["figures"][0]["path"] == "01_spike_raster.png"
    assert not list(out_dir.glob("*.tmp"))

    repo_rel = mod._manifest_figure_path(mod.ROOT_DIR / "docs" / "_static" / "tutorial_figures", "01_spike_raster.png")
    assert repo_rel == "docs/_static/tutorial_figures/01_spike_raster.png"


def test_tutorial_figures_manifest_rejects_nan_and_symlink(monkeypatch, tmp_path):
    mod = _load_script("gtf_atomic", "generate_tutorial_figures.py")
    out_dir = tmp_path / "figs"
    out_dir.mkdir()
    target = tmp_path / "real.json"
    target.write_text('{"ok": true}\n', encoding="utf-8")
    link = out_dir / "figure_manifest.json"
    link.symlink_to(target)

    monkeypatch.setattr(mod, "simulate", lambda: (SimpleNamespace(spikes=np.array([])), {"run_status": float("nan")}))
    for name in (
        "gen_spike_raster",
        "gen_voltage_traces",
        "gen_source_proxy_heatmap",
        "gen_lfp_proxy_trace",
        "gen_csd_proxy_heatmap",
        "gen_phi_e_proxy_heatmap",
        "gen_source_proxy_spatial",
        "gen_conservation_diagnostics",
        "gen_contact_depths_profile",
        "gen_firing_rate_raster",
        "gen_status_summary",
        "gen_spectral_summary",
    ):
        monkeypatch.setattr(mod, name, lambda _arg, _out: None)

    monkeypatch.setattr(sys, "argv", ["generate_tutorial_figures.py", "--output-dir", str(out_dir)])
    with pytest.raises((ValueError, OSError)):
        mod.main()
    assert target.read_text(encoding="utf-8") == '{"ok": true}\n'

    link.unlink()
    link.write_text('{"sentinel": 1}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        mod.main()
    assert link.read_text(encoding="utf-8") == '{"sentinel": 1}\n'
    assert not list(out_dir.glob("*.tmp"))


# ---------------------------------------------------------------------------
# generate_operator_inventory.py
# ---------------------------------------------------------------------------
def test_operator_inventory_repo_import_guard_survives_optimize(tmp_path):
    proc = _run_optimize_import_guard(tmp_path, "generate_operator_inventory.py")
    assert proc.returncode != 0
    assert "RuntimeError" in proc.stderr
    assert "P-025" in proc.stderr


def test_operator_inventory_contract_loader_fails_closed(monkeypatch, tmp_path):
    inv = _load_script("inv_strict", "generate_operator_inventory.py")
    contract = tmp_path / "contract.json"
    monkeypatch.setattr(inv, "CONTRACT_PATH", contract)

    with pytest.raises(FileNotFoundError):
        inv._load_public_tiers()

    for bad_text in (
        "{not json",
        '{"public_exports": ["A"], "compatibility_deprecations": {}, "x": NaN}',
        '{"public_exports": ["A"], "compatibility_deprecations": {}, "x": Infinity}',
        '{"public_exports": ["A"], "compatibility_deprecations": {}, "x": -Infinity}',
        '{"public_exports": ["A"], "public_exports": ["B"], "compatibility_deprecations": {}}',
        '["not", "an", "object"]',
        '{"public_exports": "not-a-list", "compatibility_deprecations": {}}',
        '{"public_exports": ["A"], "compatibility_deprecations": ["not-a-dict"]}',
    ):
        contract.write_text(bad_text, encoding="utf-8")
        with pytest.raises(ValueError):
            inv._load_public_tiers()

    contract.write_text(
        json.dumps({"public_exports": ["Foo"], "compatibility_deprecations": {"Bar": "legacy"}}),
        encoding="utf-8",
    )
    assert inv._load_public_tiers() == ({"Foo"}, {"Bar"})


def test_operator_inventory_atomic_write_refuses_symlink(monkeypatch, tmp_path):
    inv = _load_script("inv_symlink", "generate_operator_inventory.py")
    target = tmp_path / "real.md"
    target.write_bytes(b"keep\r\n")
    link = tmp_path / "operator_inventory.md"
    link.symlink_to(target)
    monkeypatch.setattr(inv, "OUTPUT_PATH", link)
    monkeypatch.setattr(inv, "ROOT_DIR", tmp_path)

    with pytest.raises(OSError, match="symlink"):
        inv.main()
    assert target.read_bytes() == b"keep\r\n"
    assert not list(tmp_path.glob("*.tmp"))


# ---------------------------------------------------------------------------
# benchmark_protocol_v1.py
# ---------------------------------------------------------------------------
def test_benchmark_device_summary_auto_uses_default_devices(monkeypatch):
    mod = _load_script("bench_dev", "benchmark_protocol_v1.py")
    calls: list[tuple] = []

    def _fake_devices(backend=None):
        calls.append((backend,))
        if backend == "auto":
            raise RuntimeError("Unknown backend: 'auto'")
        return [SimpleNamespace(platform="cpu", id=0)]

    monkeypatch.setattr(mod.jax, "devices", _fake_devices)
    assert mod._device_summary("auto")["devices"] == ["cpu:0"]
    assert mod._device_summary(None)["devices"] == ["cpu:0"]
    assert mod._device_summary("cpu")["devices"] == ["cpu:0"]
    assert calls == [(None,), (None,), ("cpu",)]


def test_benchmark_write_report_creates_parent_atomic_and_rejects_nan(tmp_path):
    mod = _load_script("bench_write", "benchmark_protocol_v1.py")
    out = tmp_path / "nested" / "dir" / "report.json"
    mod._write_report({"status": "ok"}, str(out))
    assert json.loads(out.read_text(encoding="utf-8")) == {"status": "ok"}
    assert not list(out.parent.glob("*.tmp"))

    with pytest.raises(ValueError):
        mod._write_report({"bad": float("nan")}, str(out))
    assert json.loads(out.read_text(encoding="utf-8")) == {"status": "ok"}

    link = tmp_path / "link.json"
    link.symlink_to(out)
    with pytest.raises(OSError, match="symlink"):
        mod._write_report({"status": "nope"}, str(link))
    assert json.loads(out.read_text(encoding="utf-8")) == {"status": "ok"}


# ---------------------------------------------------------------------------
# audit_vocabulary.py
# ---------------------------------------------------------------------------
def test_audit_vocabulary_tracks_unreadable_files_and_fails_closed(monkeypatch, tmp_path, capsys):
    mod = _load_script("audit_vocab_guard", "audit_vocabulary.py")
    (tmp_path / "README.md").write_text("Clean prose.\n", encoding="utf-8")
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "bad.md").write_bytes(b"\xff\xfe\x00invalid utf8")
    monkeypatch.setattr(mod, "ROOT", tmp_path)

    data = mod.scan(docs_only=True)
    assert data["unreadable_file_count"] == 1
    assert data["unreadable_files"][0]["path"] == "docs/bad.md"
    assert "unreadable" in capsys.readouterr().err.lower()

    assert mod.main(["--check"]) == 1
    out_check = capsys.readouterr().out
    assert "docs/bad.md" in out_check

    assert mod.main([]) == 1
    out_json = json.loads(capsys.readouterr().out)
    assert out_json["unreadable_file_count"] == 1
    assert out_json["unreadable_files"][0]["path"] == "docs/bad.md"
