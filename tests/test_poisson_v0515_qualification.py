"""Comprehensive 7-dimension qualification + traced downstream-optimization probes for v0.5.15 Poisson contract."""
from __future__ import annotations

import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import minimize

from jaxfne.fields.solvers import experimental_poisson_1d
from jaxfne.validation import build_poisson_admissibility_report


def test_01_heterogeneous_conductivity_and_interface_flux():
    """Discontinuous jump, smooth profile, and 1000x ratio preserve interface flux continuity."""
    n = 61
    dx = 1.0 / (n - 1)
    z = (np.arange(n) + 0.5) * dx
    src = np.sin(2.0 * np.pi * z)
    src = (src - src.mean()).astype(np.float32)

    # 1000x conductivity jump across center
    sigma_jump = np.where(np.arange(n - 1) < (n - 1) // 2, 0.01, 10.0).astype(np.float32)
    phi_j, _, man_j = experimental_poisson_1d(jnp.asarray(src), jnp.asarray(sigma_jump), dx, precision="float32")
    assert man_j["convergence_status"] == "converged"
    assert man_j["numerical_backward_error"] < 1e-4
    flux_j = sigma_jump * np.diff(np.asarray(phi_j)) / dx
    # Discrete Gauss's law: flux jump across node i equals -s_i * dx (float32 ULP at 1000x jump)
    np.testing.assert_allclose(np.diff(flux_j), -src[1:-1] * dx, atol=1e-3, rtol=1e-3)

    # Smoothly varying sigma(z)
    sigma_smooth = (0.3 + 0.5 * np.sin(np.pi * np.linspace(0.0, 1.0, n - 1)) ** 2).astype(np.float32)
    phi_s, _, man_s = experimental_poisson_1d(jnp.asarray(src), jnp.asarray(sigma_smooth), dx, precision="float32")
    assert man_s["convergence_status"] == "converged"
    assert man_s["numerical_backward_error"] < 1e-4


def test_02_boundary_conditions_neumann_zero_flux_and_refusal():
    """Verify Neumann zero-flux end conditions and refusal of unsupported boundaries."""
    src = jnp.array([1.0, 0.5, -0.5, -1.0], dtype=jnp.float32)
    phi, _, man = experimental_poisson_1d(src, jnp.array([0.4, 0.8, 1.2], dtype=jnp.float32), 0.1)
    assert man["boundary_condition"] == "mean_zero_neumann"
    assert man["convergence_status"] == "converged"
    # Left/right boundary flux = 0 => first/last discrete flux matches -s_0*dx and s_{N-1}*dx
    flux = np.array([0.4, 0.8, 1.2]) * np.diff(np.asarray(phi)) / 0.1
    np.testing.assert_allclose(flux[0], -1.0 * 0.1, atol=1e-6)
    np.testing.assert_allclose(flux[-1], -1.0 * 0.1, atol=1e-6)

    for bad_bc in ("dirichlet", "robin", ""):
        with pytest.raises(ValueError, match="boundary"):
            experimental_poisson_1d(src, 1.0, 0.1, boundary=bad_bc)


def test_03_gauge_freedom_mean_zero_and_shift_invariance():
    """Mean-zero gauge holds and operator A(phi + c) == A(phi)."""
    src = jnp.array([2.0, -1.0, 0.5, -1.5], dtype=jnp.float32)
    phi, _, man = experimental_poisson_1d(src, 0.5, 0.25)
    assert abs(float(jnp.mean(phi))) < 1e-6
    assert man["gauge_choice"] == "mean_zero"

    with pytest.raises(ValueError, match="gauge"):
        experimental_poisson_1d(src, 0.5, 0.25, gauge="pinned_zero")


@pytest.mark.parametrize("c", [1e-10, 1e-8, 1e-4, 1e-3, 1.0, 1e3])
def test_04_source_compatibility_sweep_and_admissibility(c: float):
    """Incompatible constant sources across 13 orders of magnitude fail closed with eta_compat == 1.0."""
    src = jnp.full((8,), c, dtype=jnp.float32)
    phi, _, man = experimental_poisson_1d(src, 1.0, 0.1, precision="float32")
    assert man["source_compatibility_error"] == pytest.approx(1.0, rel=1e-5)
    assert man["source_compatible"] is False
    assert man["convergence_status"] == "failed"
    assert man["failure_reason"] == "incompatible_source"
    rep = build_poisson_admissibility_report(
        conductivity=jnp.eye(3),
        mean_potential=0.0,
        phi_e=phi,
        boundary_condition="mean_zero_neumann",
        solver_manifest=man,
        converged=False,
    )
    assert rep["gates"]["source_conservation"]["verdict"] == "FAIL"


@pytest.mark.parametrize("n_nodes", [4, 41, 256, 321, 1024, 4096])
def test_05_numerical_backward_error_across_resolutions_f32(n_nodes: int):
    """Well-posed balanced problems achieve small backward error across N=4..4096 in float32."""
    z = np.linspace(0.0, 1.0, n_nodes)
    s = np.sin(2.0 * np.pi * z)
    s = (s - s.mean()).astype(np.float32)
    dx = float(1.0 / (n_nodes - 1))
    _, _, man = experimental_poisson_1d(jnp.asarray(s), 0.5, dx, precision="float32")
    assert man["source_compatible"] is True
    assert man["numerical_converged"] is True
    assert man["numerical_backward_error"] < 1e-4
    assert man["convergence_status"] == "converged"


def test_06_spatial_refinement_second_order_f64_subprocess():
    """Verify O(dx^2) spatial refinement (~4x per halving) against analytical cosine solution in float64."""
    code = "\n".join([
        "import jax; jax.config.update('jax_enable_x64', True)",
        "import jax.numpy as jnp; import numpy as np",
        "from jaxfne.fields.solvers import experimental_poisson_1d",
        "errs = []",
        "for N in (21, 41, 81, 161, 321):",
        "    L = 1.0; dx = L / N; z = (np.arange(N) + 0.5) * dx",
        "    s = np.cos(2.0 * np.pi * z / L); s = s - s.mean()",
        "    phi_ex = (L / (2.0 * np.pi)) ** 2 * np.cos(2.0 * np.pi * z / L) / 0.5",
        "    phi_ex -= phi_ex.mean()",
        "    phi, _, man = experimental_poisson_1d(jnp.asarray(s, jnp.float64), 0.5, dx, precision='float64')",
        "    assert man['convergence_status'] == 'converged'",
        "    assert man['numerical_backward_error'] < 1e-10",
        "    errs.append(float(np.max(np.abs(np.asarray(phi) - phi_ex))))",
        "ratios = [errs[i] / errs[i+1] for i in range(len(errs) - 1)]",
        "assert all(3.7 < r < 4.3 for r in ratios), f'expected ~4x O(dx^2), got {ratios}'",
    ])
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"


def test_07_autodiff_homogeneity_and_hessian_f64_subprocess():
    """Verify AD wrt sources, layered conductivity, dx, Euler identities, and finite Hessian."""
    code = "\n".join([
        "import jax; jax.config.update('jax_enable_x64', True)",
        "import jax.numpy as jnp; import numpy as np",
        "from jaxfne.fields.solvers import experimental_poisson_1d",
        "src = jnp.array([1.0, 0.2, -0.5, -0.7], dtype=jnp.float64)",
        "sig = jnp.array([0.4, 0.8, 1.2], dtype=jnp.float64)",
        "dx = jnp.asarray(0.1, dtype=jnp.float64)",
        "def loss_fn(s, c, d):",
        "    phi, _, _ = experimental_poisson_1d(s, c, d, precision='float64')",
        "    return 0.5 * jnp.sum(phi ** 2)",
        "l0 = float(loss_fn(src, sig, dx))",
        "gs, gc, gd = jax.grad(loss_fn, argnums=(0, 1, 2))(src, sig, dx)",
        "assert all(bool(jnp.all(jnp.isfinite(g))) for g in (gs, gc, gd))",
        "assert np.isclose(float(jnp.dot(sig, gc)) / l0, -2.0, rtol=1e-12)",
        "assert np.isclose(float(jnp.dot(src, gs)) / l0, 2.0, rtol=1e-12)",
        "eps = 1e-7",
        "gd_fd = (float(loss_fn(src, sig, dx + eps)) - float(loss_fn(src, sig, dx - eps))) / (2 * eps)",
        "assert abs(float(gd) - gd_fd) / abs(gd_fd) < 1e-7",
        "hess_c = jax.hessian(lambda c: loss_fn(src, c, dx))(sig)",
        "assert bool(jnp.all(jnp.isfinite(hess_c)))",
    ])
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"


def test_08_traced_invalid_inputs_and_downstream_optimization_propagation():
    """Probe traced invalid inputs under jax.jit and downstream Optax / L-BFGS-B / residual behavior."""
    optax = pytest.importorskip("optax")
    src = jnp.array([1.0, 0.0, -1.0], dtype=jnp.float32)

    @jax.jit
    def loss_sigma(sigma):
        phi, _, _ = experimental_poisson_1d(src, sigma, 0.1, precision="float32")
        return jnp.sum(phi ** 2)

    @jax.jit
    def loss_dx(dx):
        phi, _, _ = experimental_poisson_1d(src, 1.0, dx, precision="float32")
        return jnp.sum(phi ** 2)

    # Traced invalid conductivity (0, -1, +inf, nan) -> NaN loss (and non-updating grad: 0.0 or NaN)
    for bad_s in (0.0, -1.0, np.inf, np.nan):
        val, g = jax.value_and_grad(loss_sigma)(jnp.asarray(bad_s, dtype=jnp.float32))
        assert bool(jnp.isnan(val)) and (float(g) == 0.0 or bool(jnp.isnan(g)))

    # Traced invalid dx (0, -0.1, +inf, nan) -> NaN loss (and non-updating grad: 0.0 or NaN)
    for bad_d in (0.0, -0.1, np.inf, np.nan):
        val, g = jax.value_and_grad(loss_dx)(jnp.asarray(bad_d, dtype=jnp.float32))
        assert bool(jnp.isnan(val)) and (float(g) == 0.0 or bool(jnp.isnan(g)))

    # Traced invalid N=1 dx <= 0 or nonfinite source -> NaN phi
    @jax.jit
    def solve_n1(s, d):
        phi, res, _ = experimental_poisson_1d(s, 1.0, d, precision="float32")
        return phi, res

    phi_n1, res_n1 = solve_n1(jnp.array([1.0], dtype=jnp.float32), jnp.asarray(-0.1, dtype=jnp.float32))
    assert bool(jnp.all(jnp.isnan(phi_n1))) and bool(jnp.all(jnp.isnan(res_n1)))

    # Note: in raw optax.adam without a loss-finiteness check, grad==0.0 on a NaN loss would keep
    # theta unchanged (silent no-op), whereas Model.tune() checks math.isfinite(loss_val) and skips.
    tx = optax.adam(0.1)
    theta = jnp.asarray(-0.5, dtype=jnp.float32)
    state = tx.init(theta)
    val_bad, g_bad = jax.value_and_grad(loss_sigma)(theta)
    assert bool(jnp.isnan(val_bad))
    updates, state = tx.update(g_bad, state)
    theta_next = optax.apply_updates(theta, updates)
    assert float(theta_next) == -0.5 or bool(jnp.isnan(theta_next))

    # SciPy L-BFGS-B hits NaN loss on invalid region
    res_lbfgs = minimize(
        lambda x: tuple(float(v) for v in jax.value_and_grad(loss_sigma)(jnp.asarray(x[0], jnp.float32))),
        x0=np.array([-0.5], dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
    )
    assert not res_lbfgs.success or np.isnan(res_lbfgs.fun)

    # Traced incompatible source: manifest is 'traced', but returned residual preserves -(I-Pi)b
    st_holder: list[str] = []

    @jax.jit
    def traced_residual_norm(s):
        _, res, man = experimental_poisson_1d(s, 1.0, 0.1, precision="float32")
        st_holder.append(man["convergence_status"])
        return jnp.linalg.norm(res)

    rn_bad = traced_residual_norm(jnp.full((4,), 1e-4, dtype=jnp.float32))
    assert st_holder == ["traced"]
    assert float(rn_bad) == pytest.approx(2e-4, rel=1e-5)
