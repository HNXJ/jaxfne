"""Focused regression tests for validation guardrails and numerical checks."""

from __future__ import annotations

import math
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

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
            warnings.simplefilter("always")
            assert is_valid_signal({"V_m": np.array([1.0]), "spikes": np.array([0.0])}) is True
