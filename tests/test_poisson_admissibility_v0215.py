"""Tests for Poisson admissibility specification (v0.2.15)."""

from __future__ import annotations

import json

import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne.fields.solvers import experimental_poisson_1d
from jaxfne.validation import (
    build_poisson_admissibility_report,
    validate_poisson_field_arrays,
    validate_poisson_gauge_condition,
    validate_poisson_source_conservation,
    validate_poisson_spd_conductivity,
)


# P-077 (Hamm 2026-11-29): the report needs the declared boundary condition and the manifest of the solve it
# describes; these tests report on a real experimental_poisson_1d solve. A report is admissible only with that
# solve's potential as phi_e (provenance gate).
_SOLVER_PHI, _, _SOLVER_MANIFEST = experimental_poisson_1d(jnp.array([1.0, -1.0, 0.0, 0.0, 0.0]), 1.0, 0.1)
assert _SOLVER_MANIFEST["convergence_status"] == "converged", "fixture: the solve must converge"


def _report(**kw):
    kw.setdefault("boundary_condition", "mean_zero_neumann")
    kw.setdefault("solver_manifest", _SOLVER_MANIFEST)
    kw.setdefault("converged", True)
    return build_poisson_admissibility_report(**kw)


class TestPoissonSPDConductivity:
    """Gate 1: Conductivity Symmetric Positive Definite (SPD)."""

    def test_spd_identity_matrix(self):
        """Identity matrix is SPD."""
        sigma = jnp.eye(3)
        is_spd, msg = validate_poisson_spd_conductivity(sigma)
        assert is_spd
        assert "SPD verified" in msg

    def test_spd_diagonal_positive(self):
        """Diagonal matrix with positive entries is SPD."""
        sigma = jnp.diag(jnp.array([1.0, 2.0, 0.5]))
        is_spd, msg = validate_poisson_spd_conductivity(sigma)
        assert is_spd
        assert "min eigenvalue" in msg

    def test_spd_symmetric_positive(self):
        """General symmetric positive definite matrix."""
        # Create SPD matrix: A^T @ A
        A = jnp.array([[2.0, 1.0], [1.0, 3.0]])
        is_spd, msg = validate_poisson_spd_conductivity(A)
        assert is_spd

    def test_not_spd_has_negative_eigenvalue(self):
        """Matrix with negative eigenvalue fails SPD test."""
        sigma = jnp.array([[1.0, 0.0, 0.0], [0.0, -0.1, 0.0], [0.0, 0.0, 1.0]])
        is_spd, msg = validate_poisson_spd_conductivity(sigma)
        assert not is_spd
        assert "not positive definite" in msg or "min eigenvalue" in msg

    def test_not_spd_not_symmetric(self):
        """Non-symmetric matrix fails SPD test."""
        sigma = jnp.array([[1.0, 2.0], [0.5, 1.0]])  # Not symmetric
        is_spd, msg = validate_poisson_spd_conductivity(sigma)
        assert not is_spd
        assert "not symmetric" in msg or "not positive definite" in msg

    def test_scalar_input(self):
        """Scalar input is rejected."""
        is_spd, msg = validate_poisson_spd_conductivity(1.5)
        assert not is_spd
        assert "scalar" in msg

    def test_spd_tolerance(self):
        """SPD test respects tolerance for near-zero eigenvalues."""
        # Create matrix with tiny negative eigenvalue
        sigma = jnp.array([[1.0, 0.0], [0.0, 1e-10]])
        is_spd, msg = validate_poisson_spd_conductivity(sigma, tolerance=1e-9)
        assert is_spd  # Passes with larger tolerance


class TestPoissonSourceConservation:
    """Gate 2: Source conservation."""

    def test_conservation_perfect(self):
        """Perfect conservation: source = -flux."""
        src = 1.0
        flux = -1.0
        is_conserved, msg, residual = validate_poisson_source_conservation(src, flux)
        assert is_conserved
        assert residual < 1e-10
        assert "conserved" in msg

    def test_conservation_within_tolerance(self):
        """Conservation within tolerance passes."""
        src = 1.0
        flux = -1.0 + 1e-7  # Small error
        is_conserved, msg, residual = validate_poisson_source_conservation(
            src, flux, tolerance=1e-6
        )
        assert is_conserved
        assert residual < 1e-6

    def test_conservation_fails_large_residual(self):
        """Large residual fails conservation."""
        src = 1.0
        flux = -0.5  # Big mismatch
        is_conserved, msg, residual = validate_poisson_source_conservation(src, flux)
        assert not is_conserved
        assert residual > 0.4
        assert "not conserved" in msg

    def test_conservation_none_source(self):
        """Missing source data is not evaluated (P-071; before 2026-11-29 it passed)."""
        is_conserved, msg, residual = validate_poisson_source_conservation(None, -1.0)
        assert is_conserved is None
        assert residual is None
        assert "not evaluated" in msg

    def test_conservation_none_flux(self):
        """Missing flux data is not evaluated (P-071; before 2026-11-29 it passed)."""
        is_conserved, msg, residual = validate_poisson_source_conservation(1.0, None)
        assert is_conserved is None
        assert "not evaluated" in msg

    def test_conservation_zero_source(self):
        """Zero source and zero flux conserves."""
        is_conserved, msg, residual = validate_poisson_source_conservation(0.0, -0.0)
        assert is_conserved

    def test_conservation_both_none(self):
        """Both integrals missing is not evaluated (P-071; before 2026-11-29 it passed)."""
        is_conserved, msg, residual = validate_poisson_source_conservation(None, None)
        assert is_conserved is None
        assert residual is None


class TestPoissonGaugeCondition:
    """Gate 3: Gauge condition (mean-zero)."""

    def test_gauge_mean_zero_satisfied(self):
        """Mean potential ≈ 0 satisfies mean-zero gauge."""
        mean_phi = 0.0
        is_satisfied, msg = validate_poisson_gauge_condition(
            mean_phi, gauge="mean_zero"
        )
        assert is_satisfied
        assert "satisfied" in msg

    def test_gauge_mean_zero_near_zero(self):
        """Mean potential slightly > 0 still satisfies gauge within tolerance."""
        mean_phi = 1e-8
        is_satisfied, msg = validate_poisson_gauge_condition(
            mean_phi, gauge="mean_zero", tolerance=1e-6
        )
        assert is_satisfied

    def test_gauge_mean_zero_violated(self):
        """Large mean violates gauge."""
        mean_phi = 0.1
        is_satisfied, msg = validate_poisson_gauge_condition(
            mean_phi, gauge="mean_zero", tolerance=1e-6
        )
        assert not is_satisfied
        assert "violated" in msg

    def test_gauge_none_data(self):
        """Missing mean potential is not evaluated (P-071; before 2026-11-29 it passed)."""
        is_satisfied, msg = validate_poisson_gauge_condition(None)
        assert is_satisfied is None
        assert "not evaluated" in msg

    def test_gauge_missing_mean_is_told_apart_from_a_satisfied_gauge(self):
        """D5: the message separates missing evidence from a verified zero mean."""
        _, msg_missing = validate_poisson_gauge_condition(None)
        _, msg_zero = validate_poisson_gauge_condition(0.0)
        assert "not evaluated" in msg_missing and "satisfied" not in msg_missing
        assert "satisfied" in msg_zero and "not evaluated" not in msg_zero

    def test_gauge_gate_flag_differs_for_missing_and_satisfied_mean(self):
        """P-071 D5 regression: missing evidence is NOT_EVALUATED, a zero mean is PASS."""
        missing = _report(mean_potential=None)["gates"]["gauge_condition"]
        zero = _report(mean_potential=0.0)["gates"]["gauge_condition"]
        assert zero["passed"] is True and zero["verdict"] == "PASS", "fixture: a zero mean must satisfy the gauge"
        assert missing["passed"] is None and missing["evaluated"] is False
        assert missing["verdict"] == "NOT_EVALUATED"

    def test_report_without_solution_evidence_is_not_admissible(self):
        """P-071 regression: a conductivity alone reads incomplete, not admissible."""
        full = _report(
            conductivity=jnp.eye(3), integrated_source=1.0, integrated_boundary_flux=-1.0, mean_potential=0.0,
            phi_e=_SOLVER_PHI, J_e=jnp.zeros((4, 4, 3)), CSD=jnp.zeros((4, 4)),
        )
        assert full["admissibility_status"] == "admissible", "fixture: full evidence must be admissible"
        bare = _report(conductivity=jnp.eye(3))
        assert bare["gates"]["conductivity_spd"]["passed"] is True, "fixture: the conductivity must be SPD"
        assert bare["admissibility_status"] == "incomplete"

    def test_report_failure_wins_over_missing_evidence(self):
        """P-071: a demonstrated violation reads not_admissible even with other gates not evaluated."""
        report = _report(conductivity=jnp.eye(3), mean_potential=0.5)
        gates = report["gates"]
        assert gates["gauge_condition"]["verdict"] == "FAIL"
        assert gates["source_conservation"]["verdict"] == "NOT_EVALUATED"
        assert report["admissibility_status"] == "not_admissible"

    def test_report_without_any_evidence_is_incomplete(self):
        """P-071: no conductivity is NOT_EVALUATED (before 2026-11-29 it failed the SPD gate)."""
        report = _report()
        assert report["gates"]["conductivity_spd"]["verdict"] == "NOT_EVALUATED"
        assert report["admissibility_status"] == "incomplete"

    def test_gauge_other_type(self):
        """Unsupported gauge types raise until an implementation exists."""
        with pytest.raises(NotImplementedError):
            validate_poisson_gauge_condition(0.5, gauge="other_gauge")


class TestPoissonFieldArrays:
    """Gate 4: Field array finiteness."""

    def test_field_all_finite(self):
        """All finite arrays pass."""
        phi = jnp.ones((10, 20))
        J = jnp.ones((10, 20, 3))
        CSD = jnp.ones((10, 20))
        results = validate_poisson_field_arrays(phi_e=phi, J_e=J, CSD=CSD)
        assert all(results.values())

    def test_field_phi_e_nan(self):
        """NaN in phi_e fails."""
        phi = jnp.array([1.0, jnp.nan, 3.0])
        results = validate_poisson_field_arrays(phi_e=phi)
        assert not results["finite_phi_e"]

    def test_field_J_e_inf(self):
        """Inf in J_e fails."""
        J = jnp.array([1.0, jnp.inf, 3.0])
        results = validate_poisson_field_arrays(J_e=J)
        assert not results["finite_J_e"]

    def test_field_CSD_mixed_nan_inf(self):
        """Both NaN and Inf fail."""
        CSD = jnp.array([jnp.nan, jnp.inf, 3.0])
        results = validate_poisson_field_arrays(CSD=CSD)
        assert not results["finite_CSD"]

    def test_field_none_arrays(self):
        """Arrays not given are not evaluated (P-071; before 2026-11-29 they passed)."""
        results = validate_poisson_field_arrays(phi_e=None, J_e=None, CSD=None)
        assert all(v is None for v in results.values())

    def test_field_sparse_arrays(self):
        """Test with different array types (numpy, jax)."""
        phi_np = np.ones((5, 10))
        J_jax = jnp.ones((5, 10, 3))
        results = validate_poisson_field_arrays(phi_e=phi_np, J_e=J_jax)
        assert results["finite_phi_e"]
        assert results["finite_J_e"]


class TestPoissonAdmissibilityReport:
    """Full admissibility report building and structure."""

    def test_report_all_gates_pass(self):
        """All gates pass → admissible, but v0.2.15 never allows physical amplitude claims."""
        sigma = jnp.eye(3)
        report = _report(
            conductivity=sigma,
            integrated_source=1.0,
            integrated_boundary_flux=-1.0,
            mean_potential=0.0,
            phi_e=_SOLVER_PHI,
            J_e=jnp.ones((10, 10, 3)),
            CSD=jnp.ones((10, 10)),
            solver_residual_l2=1e-7,
            n_iterations=100,
            converged=True,
        )
        assert report["admissibility_status"] == "admissible"
        # v0.2.15 invariant: physical_amplitude_calibrated is ALWAYS false (specification-only)
        assert report["physical_amplitude_calibrated"] is False
        # Verify the v0215_note explains specification-only status
        assert "specification-only" in report.get("v0215_note", "").lower()

    def test_report_one_gate_fails(self):
        """One gate fails → not admissible."""
        sigma_bad = jnp.array([[1.0, 0.0], [0.0, -0.1]])
        report = _report(
            conductivity=sigma_bad,
            integrated_source=1.0,
            integrated_boundary_flux=-1.0,
            mean_potential=0.0,
            phi_e=jnp.ones((10, 10)),
        )
        assert report["admissibility_status"] == "not_admissible"
        assert report["physical_amplitude_calibrated"] is False

    def test_report_json_safe(self):
        """Report is JSON-serializable."""
        report = _report(
            conductivity=jnp.eye(3),
            integrated_source=1.0,
            integrated_boundary_flux=-1.0,
        )
        # Should not raise
        json_str = json.dumps(report, allow_nan=False)
        assert isinstance(json_str, str)

    def test_report_required_fields(self):
        """Report has all required fields."""
        report = _report()
        assert "diagnostic_kind" in report
        assert "admissibility_status" in report
        assert "gates" in report
        assert "solver_metadata" in report
        assert "physical_amplitude_calibrated" in report
        assert report["diagnostic_kind"] == "poisson_admissibility"

    def test_report_gates_subfields(self):
        """Each gate has required subfields."""
        report = _report(
            conductivity=jnp.eye(3),
            integrated_source=1.0,
            integrated_boundary_flux=-1.0,
            mean_potential=0.0,
            phi_e=jnp.ones((5, 5)),
        )
        gates = report["gates"]
        assert "conductivity_spd" in gates
        assert "source_conservation" in gates
        assert "gauge_condition" in gates
        assert "field_finiteness" in gates

    def test_report_metadata_fields(self):
        """Solver metadata is complete."""
        report = _report(
            solver_residual_l2=1e-7,
            n_iterations=200,
            converged=True,
            boundary_condition="mean_zero_neumann",  # was "dirichlet": now refused (P-077)
            gauge="mean_zero",
            csd_sign_convention="positive_equals_extracellular_source",
        )
        meta = report["solver_metadata"]
        assert "solver_residual_l2_relative" in meta
        assert "n_iterations" in meta
        assert "converged" in meta
        assert "boundary_condition" in meta
        assert "gauge" in meta
        assert "csd_sign_convention" in meta

    def test_report_v0215_note(self):
        """Report includes v0.2.15 note about specification."""
        report = _report()
        assert "v0215_note" in report
        assert "specification" in report["v0215_note"]

    def test_report_physical_amplitude_always_false_v0215(self):
        """v0.2.15 INVARIANT: physical_amplitude_calibrated is ALWAYS false.

        v0.2.15 is specification-only (no solver implemented). Even if all gates
        pass synthetically, physical amplitude claims must remain false.
        Only v0.2.16+ (with actual solver + calibration) may allow this.
        """
        # Even with perfect gates, still false
        report_perfect = _report(
            conductivity=jnp.eye(2),
            integrated_source=1.0,
            integrated_boundary_flux=-1.0,
            mean_potential=0.0,
            phi_e=_SOLVER_PHI,
            J_e=jnp.ones((5, 5, 2)),
            CSD=jnp.ones((5, 5)),
            converged=True,
        )
        assert report_perfect["admissibility_status"] == "admissible"
        assert not report_perfect["physical_amplitude_calibrated"], \
            "v0.2.15: must never allow physical amplitude claims (no solver yet)"

        # With failed gates, also false
        report_failed = _report(
            conductivity=jnp.array([[1.0, 0.0], [0.0, -0.1]]),
        )
        assert report_failed["admissibility_status"] == "not_admissible"
        assert not report_failed["physical_amplitude_calibrated"]

        # v0215_note must reference specification-only status
        assert "v0.2.15" in report_perfect["v0215_note"]
        assert "specification-only" in report_perfect["v0215_note"]


class TestPoissonIntegration:
    """Integration tests: realistic workflows."""

    def test_full_workflow_admissible_solution(self):
        """Full workflow: build conductivity, solve (mock), validate."""
        # Mock conductivity
        sigma = jnp.eye(3) * 0.3

        # The solver's potential (min-norm, mean-zero gauge)
        phi_e = _SOLVER_PHI
        J_e = jnp.ones((10, 20, 3)) * -0.1
        CSD = jnp.ones((10, 20)) * 0.5

        # Mock integrals
        src_integral = 0.5
        flux_integral = -0.5

        report = _report(
            conductivity=sigma,
            integrated_source=src_integral,
            integrated_boundary_flux=flux_integral,
            mean_potential=phi_e.mean(),
            phi_e=phi_e,
            J_e=J_e,
            CSD=CSD,
            solver_residual_l2=3e-7,
            n_iterations=150,
            converged=True,
        )

        # Verify
        assert report["admissibility_status"] == "admissible"
        assert all(v["passed"] for v in report["gates"].values())

    def test_workflow_spd_check_first(self):
        """SPD is checked first before other gates."""
        sigma_bad = jnp.array([[1.0, 0.0], [0.0, -0.5]])
        is_spd, _ = validate_poisson_spd_conductivity(sigma_bad)
        assert not is_spd
        # Then don't proceed to solver

    def test_workflow_catch_nan_early(self):
        """NaN in field triggers finiteness gate."""
        phi_nan = jnp.array([1.0, jnp.nan, 3.0])
        results = validate_poisson_field_arrays(phi_e=phi_nan)
        assert not results["finite_phi_e"]
        # Report reflects this
        report = _report(phi_e=phi_nan)
        assert not report["gates"]["field_finiteness"]["passed"]


class TestPoissonEdgeCases:
    """Edge cases and boundary conditions."""

    def test_empty_arrays(self):
        """An empty array carries no evidence: not evaluated (P-071; before 2026-11-29 it passed vacuously)."""
        phi_empty = jnp.array([])
        results = validate_poisson_field_arrays(phi_e=phi_empty)
        assert results["finite_phi_e"] is None

    @pytest.mark.parametrize("kw,gate", [
        (dict(conductivity=np.array([[1.0, 0.0], [0.0, np.nan]])), "conductivity_spd"),
        (dict(integrated_source=np.nan, integrated_boundary_flux=-1.0), "source_conservation"),
        (dict(integrated_source=1.0, integrated_boundary_flux=np.inf), "source_conservation"),
        (dict(mean_potential=np.nan), "gauge_condition"),
    ])
    def test_nonfinite_evidence_fails_its_gate(self, kw, gate):
        """P-071 review: a nonfinite value is an evaluated failure, never a pass (NaN comparisons are False)."""
        report = _report(**kw)
        assert report["gates"][gate]["verdict"] == "FAIL"
        assert report["admissibility_status"] == "not_admissible"

    def test_nan_and_empty_evidence_is_not_admissible(self):
        """The review's probe: NaN source and mean with empty arrays read admissible before the fix."""
        report = _report(
            conductivity=jnp.eye(3), integrated_source=np.nan, integrated_boundary_flux=-1.0,
            mean_potential=np.nan, phi_e=jnp.array([]), J_e=jnp.array([]), CSD=jnp.array([]),
        )
        assert report["admissibility_status"] == "not_admissible"
        assert report["gates"]["field_finiteness"]["verdict"] == "NOT_EVALUATED"

    def test_very_small_conductivity(self):
        """Very small but positive conductivity is still SPD."""
        sigma = jnp.eye(2) * 1e-10
        is_spd, msg = validate_poisson_spd_conductivity(sigma)
        assert is_spd
        assert "e-10" in msg  # Format: 1.00e-10

    def test_large_dimension_conductivity(self):
        """SPD check works for larger tensors."""
        sigma = jnp.eye(10)
        is_spd, msg = validate_poisson_spd_conductivity(sigma)
        assert is_spd

    def test_near_singular_conductivity(self):
        """Near-singular (but SPD) conductivity."""
        # Create nearly singular matrix: small random perturbation on identity
        rng = np.random.RandomState(42)
        A = np.eye(3) + 1e-6 * rng.randn(3, 3)
        A = (A + A.T) / 2  # Make symmetric
        # Add enough to make eigenvalues positive
        A = A + np.eye(3) * 0.1
        sigma = jnp.array(A)
        is_spd, msg = validate_poisson_spd_conductivity(sigma)
        assert is_spd

    def test_asymmetric_tolerance(self):
        """Conservation checks abs(src + flux), not abs(src - flux)."""
        # Test: src + flux should be ~ 0 for conservation
        src = 1.0
        flux = -1.0  # src + flux = 0, conserved
        is_conserved, msg, residual = validate_poisson_source_conservation(src, flux)
        assert is_conserved
        assert residual < 1e-10

        # Test: src + flux != 0 fails conservation
        src = 1e6
        flux = -1e6 + 1.0  # src + flux = 1.0, not conserved
        is_conserved, msg, residual = validate_poisson_source_conservation(src, flux)
        assert not is_conserved
        assert residual > 0.99


class TestPoissonReportBoundaryCondition:
    """P-077 (Hamm 2026-11-29): the report states the boundary condition the solver implemented, checked
    against the solver's manifest; it never defaults one."""

    def test_declared_boundary_matching_the_solver_is_recorded(self):
        report = build_poisson_admissibility_report(boundary_condition="mean_zero_neumann",
                                                    solver_manifest=_SOLVER_MANIFEST, converged=True)
        assert report["solver_metadata"]["boundary_condition"] == "mean_zero_neumann"

    @pytest.mark.parametrize("missing", ["boundary_condition", "solver_manifest"])
    def test_missing_declaration_or_manifest_is_refused(self, missing):
        kw = {"boundary_condition": "mean_zero_neumann", "solver_manifest": _SOLVER_MANIFEST, "converged": True}
        del kw[missing]
        with pytest.raises(TypeError, match=missing):
            build_poisson_admissibility_report(**kw)

    @pytest.mark.parametrize("bc", ["dirichlet", "neumann", "", "MEAN_ZERO_NEUMANN"])
    def test_unimplemented_or_unknown_boundary_is_refused(self, bc):
        with pytest.raises(ValueError, match="boundary_condition"):
            build_poisson_admissibility_report(boundary_condition=bc, solver_manifest=_SOLVER_MANIFEST,
                                               converged=True)

    def test_declaration_disagreeing_with_the_solver_is_refused(self):
        other = {**_SOLVER_MANIFEST, "boundary_condition": "dirichlet"}
        with pytest.raises(ValueError, match="disagrees"):
            build_poisson_admissibility_report(boundary_condition="mean_zero_neumann", solver_manifest=other,
                                               converged=True)

    @pytest.mark.parametrize("manifest", [
        {}, {"boundary_condition": "mean_zero_neumann"}, "mean_zero_neumann", None,
        {"field_solver_status": "declared_metadata_only", "boundary_condition": "mean_zero_neumann"},
    ])
    def test_manifest_not_from_the_solver_is_refused(self, manifest):
        with pytest.raises(ValueError, match="solver_manifest"):
            build_poisson_admissibility_report(boundary_condition="mean_zero_neumann", solver_manifest=manifest,
                                               converged=True)


def _full_evidence(**kw):
    """Every numerical gate passes; only the provenance gate varies."""
    base = dict(conductivity=jnp.eye(3), integrated_source=1.0, integrated_boundary_flux=-1.0,
                mean_potential=0.0, phi_e=_SOLVER_PHI, J_e=jnp.zeros((4, 4, 3)), CSD=jnp.zeros((4, 4)))
    return _report(**{**base, **kw})


class TestPoissonReportSolverEvidence:
    """P-077 integrity checks (Hamm 2026-11-29): declared gauge and convergence must equal the solver's manifest;
    the manifest must carry the solver's producer-bound receipt and bind phi_e, else provenance is UNKNOWN and
    the report is not admissible."""

    def test_converged_is_required(self):
        with pytest.raises(TypeError, match="converged"):
            build_poisson_admissibility_report(boundary_condition="mean_zero_neumann",
                                               solver_manifest=_SOLVER_MANIFEST)

    def test_gauge_disagreeing_with_the_solver_is_refused(self):
        with pytest.raises(ValueError, match="gauge"):
            _report(gauge="other")

    @pytest.mark.parametrize("declared,status", [(True, "failed"), (False, "converged")])
    def test_convergence_disagreeing_with_the_solver_is_refused(self, declared, status):
        manifest = {**_SOLVER_MANIFEST, "convergence_status": status}
        with pytest.raises(ValueError, match="converged"):
            _report(converged=declared, solver_manifest=manifest)

    def test_failed_solve_is_not_admissible(self):
        """Gate 5 (solver convergence, docs/guides/internal/poisson_admissibility.md): a verified failed
        unbalanced-monopole solve fails convergence and source conservation even if caller integrals balance."""
        phi, _, manifest = experimental_poisson_1d(jnp.ones(41), jnp.ones(40), 0.1)
        assert manifest["convergence_status"] == "failed", "fixture: unbalanced monopole must fail"
        assert manifest["source_compatible"] is False, "fixture: unbalanced monopole is source-incompatible"
        report = _full_evidence(phi_e=phi, solver_manifest=manifest, converged=False)
        assert report["solver_metadata"]["converged"] is False
        assert report["solver_metadata"]["solver_provenance"] == "VERIFIED"
        assert report["gates"]["solver_convergence"]["verdict"] == "FAIL"
        assert report["gates"]["source_conservation"]["verdict"] == "FAIL"
        assert all(
            g["passed"]
            for k, g in report["gates"].items()
            if k not in {"solver_convergence", "source_conservation"}
        ), "fixture: every other gate must pass"
        assert report["admissibility_status"] == "not_admissible"

    def test_converged_solve_passes_the_convergence_gate(self):
        assert _full_evidence()["gates"]["solver_convergence"]["verdict"] == "PASS"

    def test_solver_output_with_its_manifest_is_verified_and_admissible(self):
        report = _full_evidence()
        assert report["gates"]["solver_provenance"]["verdict"] == "PASS"
        assert report["solver_metadata"]["solver_provenance"] == "VERIFIED"
        assert report["admissibility_status"] == "admissible"

    def test_float64_copy_of_the_solver_output_verifies(self):
        report = _full_evidence(phi_e=np.asarray(_SOLVER_PHI, dtype=np.float64))
        assert report["solver_metadata"]["solver_provenance"] == "VERIFIED"

    def test_hand_written_manifest_is_unknown(self):
        hand = {k: v for k, v in _SOLVER_MANIFEST.items() if k != "receipt"}
        assert hand["boundary_condition"] == "mean_zero_neumann", "fixture: schema-valid copy"
        report = _full_evidence(solver_manifest=hand)
        assert report["solver_metadata"]["solver_provenance"] == "UNKNOWN"
        assert report["gates"]["solver_provenance"]["verdict"] == "NOT_EVALUATED"
        assert report["admissibility_status"] == "incomplete"

    @pytest.mark.parametrize("field,value", [("residual_norm", 1e-3), ("precision", "float64"),
                                             ("phi_sha256", "0" * 64), ("producer", "hand")])
    def test_manifest_edited_after_the_solve_is_unknown(self, field, value):
        assert _SOLVER_MANIFEST[field] != value, "fixture: the edit must change the field"
        report = _full_evidence(solver_manifest={**_SOLVER_MANIFEST, field: value})
        assert report["solver_metadata"]["solver_provenance"] == "UNKNOWN"
        assert report["admissibility_status"] == "incomplete"

    def test_receipt_signing_too_few_fields_is_unknown(self):
        from jaxfne.fields.solvers import _receipt_digest
        keys = ["phi_sha256", "producer"]
        partial = {**_SOLVER_MANIFEST, "receipt": {**_SOLVER_MANIFEST["receipt"], "signed_keys": keys,
                                                   "digest": _receipt_digest(_SOLVER_MANIFEST, keys)}}
        assert _full_evidence(solver_manifest=partial)["solver_metadata"]["solver_provenance"] == "UNKNOWN"

    def test_forged_receipt_is_unknown(self):
        forged = {**_SOLVER_MANIFEST, "receipt": {**_SOLVER_MANIFEST["receipt"], "digest": "0" * 64}}
        assert _full_evidence(solver_manifest=forged)["solver_metadata"]["solver_provenance"] == "UNKNOWN"

    @pytest.mark.parametrize("phi", [None, _SOLVER_PHI + 1e-3, _SOLVER_PHI[:-1], jnp.ones((10, 10))])
    def test_phi_e_not_bound_to_the_manifest_is_unknown(self, phi):
        report = _full_evidence(phi_e=phi)
        assert report["solver_metadata"]["solver_provenance"] == "UNKNOWN"
        assert report["admissibility_status"] == "incomplete"

    def test_manifest_from_another_solve_is_unknown(self):
        _, _, other = experimental_poisson_1d(jnp.array([0.0, 1.0, -1.0, 0.0, 0.0]), 1.0, 0.1)
        assert other["convergence_status"] == "converged"
        report = _full_evidence(solver_manifest=other)
        assert report["solver_metadata"]["solver_provenance"] == "UNKNOWN"

    def test_receipt_binds_producer_configuration_and_outputs(self):
        m = _SOLVER_MANIFEST
        signed = set(m["receipt"]["signed_keys"])
        assert {"producer", "producer_version", "dx", "n_nodes", "sources_sha256", "conductivity_sha256",
                "phi_sha256", "residual_sha256", "boundary_condition", "gauge_choice", "convergence_status",
                "residual_norm", "precision"} <= signed
        assert m["producer"] == "jaxfne.fields.solvers.experimental_poisson_1d"
        json.dumps(m, allow_nan=False)

    def test_neuron_table_bridge_manifest_verifies(self):
        from jaxfne.fields.solvers import experimental_poisson_1d_from_neuron_table
        table = [{"z": z} for z in (0.0, 0.3, 0.6, 0.9)]
        phi, _, manifest = experimental_poisson_1d_from_neuron_table(
            table, jnp.array([1.0, -1.0, 0.5, -0.5]), 1.0, n_bins=5)
        assert "bin_edges" in manifest and "bin_edges" not in manifest["receipt"]["signed_keys"]
        report = _full_evidence(phi_e=phi, solver_manifest=manifest,
                                converged=manifest["convergence_status"] == "converged")
        assert report["solver_metadata"]["solver_provenance"] == "VERIFIED"
