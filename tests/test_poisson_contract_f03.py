"""Red-first contract tests for F-03, F-03a, and F-03b on experimental_poisson_1d."""
from __future__ import annotations

import json
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne.fields.solvers import (
    experimental_poisson_1d,
    experimental_poisson_1d_from_neuron_table,
    poisson_manifest_provenance,
)
from jaxfne.validation import build_poisson_admissibility_report


@pytest.mark.parametrize("c", [1e-8, 1e-4, 1e-3])
def test_f03_incompatible_constant_source_fails_closed_f32(c: float):
    """Incompatible constant source must fail with source_compatible=False even at tiny amplitude."""
    src = jnp.full((4,), c, dtype=jnp.float32)
    phi, residual, man = experimental_poisson_1d(src, 1.0, 1.0, precision="float32")
    assert man["source_compatibility_error"] == pytest.approx(1.0, rel=1e-6)
    assert man["source_compatible"] is False
    assert man["numerical_converged"] is True
    assert man["convergence_status"] == "failed"
    assert man["failure_reason"] == "incompatible_source"
    assert poisson_manifest_provenance(man, phi) == "VERIFIED"
    json.dumps(man, allow_nan=False)


def test_f03_incompatible_source_f64_subprocess():
    """In float64, c=1e-4 constant source still fails closed with source_compatible=False."""
    code = (
        "import json, jax; jax.config.update('jax_enable_x64', True); "
        "import jax.numpy as jnp; "
        "from jaxfne.fields.solvers import experimental_poisson_1d, poisson_manifest_provenance; "
        "src = jnp.full((4,), 1e-4, dtype=jnp.float64); "
        "phi, res, man = experimental_poisson_1d(src, 1.0, 1.0, precision='float64'); "
        "assert abs(man['source_compatibility_error'] - 1.0) < 1e-12; "
        "assert man['source_compatible'] is False; "
        "assert man['numerical_converged'] is True; "
        "assert man['convergence_status'] == 'failed'; "
        "assert man['failure_reason'] == 'incompatible_source'; "
        "assert poisson_manifest_provenance(man, phi) == 'VERIFIED'; "
        "json.dumps(man, allow_nan=False)"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"


def test_f03_neuron_table_bridge_propagates_incompatible_failure():
    """Neuron-table bridge must propagate source_compatible=False and convergence_status='failed'."""
    rows = [{"z": float(i)} for i in range(4)]
    src = jnp.full((4,), 1e-4, dtype=jnp.float32)
    phi, _, man = experimental_poisson_1d_from_neuron_table(rows, src, 1.0, n_bins=4)
    assert man["source_compatible"] is False
    assert man["convergence_status"] == "failed"
    assert man["failure_reason"] == "incompatible_source"
    assert poisson_manifest_provenance(man, phi) == "VERIFIED"


@pytest.mark.parametrize("n_nodes", [256, 321])
def test_f03_balanced_large_f32_converges_via_backward_error(n_nodes: int):
    """Well-solved large float32 balanced problem must converge under normalized backward error."""
    z = np.linspace(0.0, 1.0, n_nodes)
    s = np.sin(2.0 * np.pi * z)
    s = (s - s.mean()).astype(np.float32)
    dx = float(1.0 / (n_nodes - 1))
    phi, _, man = experimental_poisson_1d(jnp.asarray(s), 1.0, dx, precision="float32")
    assert man["source_compatible"] is True
    assert man["numerical_converged"] is True
    assert man["numerical_backward_error"] < 1e-4
    assert man["convergence_status"] == "converged"
    assert man["failure_reason"] is None
    assert np.all(np.isfinite(np.asarray(phi)))


def test_f03_admissibility_report_fails_closed_on_incompatible_manifest():
    """Omitting integrated_source/flux must still FAIL source_conservation when manifest says incompatible."""
    src = jnp.full((4,), 1e-4, dtype=jnp.float32)
    phi, _, man = experimental_poisson_1d(src, 1.0, 1.0, precision="float32")
    assert man["convergence_status"] == "failed"
    rep = build_poisson_admissibility_report(
        conductivity=jnp.eye(3),
        mean_potential=0.0,
        phi_e=phi,
        boundary_condition="mean_zero_neumann",
        solver_manifest=man,
        converged=False,
    )
    assert rep["gates"]["solver_convergence"]["verdict"] == "FAIL"
    assert rep["gates"]["solver_convergence"]["passed"] is False
    assert rep["gates"]["source_conservation"]["verdict"] == "FAIL"
    assert rep["gates"]["source_conservation"]["passed"] is False
    assert rep["admissibility_status"] == "not_admissible"


def test_f03_zero_denominator_handling():
    """Zero source yields 0.0 backward error and 0.0 compatibility error and converges."""
    phi, _, man = experimental_poisson_1d(jnp.zeros((4,), dtype=jnp.float32), 1.0, 1.0, precision="float32")
    assert man["numerical_backward_error"] == 0.0
    assert man["source_compatibility_error"] == 0.0
    assert man["numerical_converged"] is True
    assert man["source_compatible"] is True
    assert man["convergence_status"] == "converged"
    assert man["failure_reason"] is None
    assert np.all(np.asarray(phi) == 0.0)


@pytest.mark.parametrize(
    "cond",
    [
        0.0,
        -1.0,
        np.array([0.0, 2.0], dtype=np.float32),
        np.array([-1.0, 2.0], dtype=np.float32),
        np.nan,
        np.inf,
    ],
)
def test_f03a_eager_nonpositive_or_nonfinite_conductivity_raises(cond):
    """Eager nonpositive or nonfinite face conductivity must raise ValueError."""
    src = jnp.array([1.0, 0.0, -1.0], dtype=jnp.float32)
    with pytest.raises(ValueError):
        experimental_poisson_1d(src, cond, 1.0, precision="float32")


@pytest.mark.parametrize("dx", [0.0, -0.1, np.nan, np.inf])
def test_f03a_eager_nonpositive_or_nonfinite_dx_raises(dx: float):
    """Eager nonpositive or nonfinite dx must raise ValueError."""
    src = jnp.array([1.0, 0.0, -1.0], dtype=jnp.float32)
    with pytest.raises(ValueError):
        experimental_poisson_1d(src, 1.0, dx, precision="float32")


def test_f03a_jit_nonpositive_conductivity_fails_closed_with_nan():
    """Under jax.jit, nonpositive face conductivity must fail closed with NaN phi."""
    src = jnp.array([1.0, 0.0, -1.0], dtype=jnp.float32)

    @jax.jit
    def solve_jitted(sigma):
        phi, _, _ = experimental_poisson_1d(src, sigma, 1.0, precision="float32")
        return phi

    for bad_sigma in (jnp.asarray(0.0, jnp.float32), jnp.asarray(-1.0, jnp.float32)):
        phi = solve_jitted(bad_sigma)
        assert bool(jnp.all(jnp.isnan(phi)))


def test_f03_hmac_receipt_binds_new_contract_fields():
    """All new contract diagnostics must be bound by the HMAC receipt."""
    src = jnp.array([1.0, 0.0, -1.0], dtype=jnp.float32)
    phi, _, man = experimental_poisson_1d(src, 1.0, 1.0, precision="float32")
    signed = set(man["receipt"]["signed_keys"])
    required = {
        "projected_residual_norm",
        "numerical_backward_error",
        "source_compatibility_error",
        "numerical_converged",
        "source_compatible",
        "failure_reason",
    }
    assert required <= signed
    assert poisson_manifest_provenance(man, phi) == "VERIFIED"
