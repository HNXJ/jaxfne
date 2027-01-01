"""The v0.4 physical field solver placeholder must fail loudly, never silently.

Guards the truth-gate boundary: the stable field path is the laminar proxy
(`linear_solver`). The pre-0.4 physical-solver contract exists only to fix
the API shape and must raise until a validated solver lands.
"""

import jax.numpy as jnp
import pytest

from jaxfne.experimental_hpc import PhysicalFieldSolverSpec, solve_physical_field


def test_spec_construction_is_inert_and_makes_no_physical_claim():
    spec = PhysicalFieldSolverSpec()
    # Constructing the spec must not assert any physical claim.
    assert spec.physical_amplitude_calibrated is False
    assert spec.field_solver_status == "physical_solver_not_implemented_v040"


def test_validate_fails_loudly():
    with pytest.raises(NotImplementedError, match=">TBI-not-ready: v0.4 physical field solver"):
        PhysicalFieldSolverSpec().validate()


def test_solve_fails_loudly():
    with pytest.raises(NotImplementedError, match=">TBI-not-ready: v0.4 physical field solver"):
        solve_physical_field(PhysicalFieldSolverSpec(), jnp.zeros((4, 3)))


def test_spec_rejects_status_and_calibration_overrides():
    with pytest.raises(ValueError, match="field_solver_status"):
        PhysicalFieldSolverSpec(field_solver_status="linear_solver")
    with pytest.raises(ValueError, match="physical_amplitude_calibrated"):
        PhysicalFieldSolverSpec(physical_amplitude_calibrated=True)
    with pytest.raises(ValueError, match="physical_amplitude_calibrated"):
        PhysicalFieldSolverSpec(physical_amplitude_calibrated=0)  # type: ignore[arg-type]


def test_spec_wraps_mappings_read_only_and_copies_caller_dicts():
    cond = {"sigma": 0.3}
    geom = {"depth_mm": 1.5}
    spec = PhysicalFieldSolverSpec(conductivity=cond, geometry=geom)
    cond["sigma"] = 9.9
    geom["depth_mm"] = 99.0
    assert spec.conductivity == {"sigma": 0.3}
    assert spec.geometry == {"depth_mm": 1.5}
    with pytest.raises(TypeError):
        spec.conductivity["sigma"] = 1.0  # type: ignore[index]
    with pytest.raises(TypeError):
        spec.geometry["depth_mm"] = 2.0  # type: ignore[index]
    with pytest.raises(TypeError):
        PhysicalFieldSolverSpec().geometry["x"] = 1.0  # type: ignore[index]

