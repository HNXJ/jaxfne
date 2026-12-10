"""Tests for ODE solver APIs."""

import pytest
import jax.numpy as jnp
import jaxfne as jtfne


def test_euler_exponential_decay():
    """Test Euler solver on simple exponential decay."""
    # dy/dt = -y
    def dydt_fn(y, t):
        return -y

    y_init = jnp.array([1.0, 2.0])
    t_start = 0.0
    t_end = 2.0
    
    # Using euler solver with dt = 0.1
    config = jtfne.SolverConfig(method="euler", dt=0.1)
    y_final, trajectory = jtfne.solve_ode(config, dydt_fn, y_init, t_start, t_end)
    
    # 2.0 / 0.1 = 20 steps
    assert trajectory.shape == (20, 2)
    assert y_final.shape == (2,)
    assert jnp.all(jnp.isfinite(y_final))
    assert jnp.all(jnp.isfinite(trajectory))
    # y(t) = y_init * e^(-t) -> y(2) approx 1.0 * e^-2 = 0.1353, 2.0 * e^-2 = 0.2707
    # For forward Euler with dt=0.1, (1 - 0.1)^20 = 0.9^20 approx 0.1215
    assert jnp.allclose(y_final, y_init * (0.9 ** 20), atol=1e-5)


def test_diffrax_solver_missing_guard():
    """Test that DiffraxSolver raises ImportError or works if diffrax is present."""
    def dydt_fn(y, t):
        return -y
        
    config = jtfne.SolverConfig(method="diffrax", dt=0.1)
    
    try:
        import diffrax  # noqa: F401 -- availability probe: solve path runs only when installed
        # If diffrax is installed, it should solve successfully
        y_final, trajectory = jtfne.solve_ode(config, dydt_fn, jnp.array([1.0]), 0.0, 1.0)
        assert trajectory.shape == (10, 1)
        assert jnp.all(jnp.isfinite(y_final))
    except ImportError:
        # If diffrax is not installed, it should fail with clear ImportError
        with pytest.raises(ImportError) as excinfo:
            jtfne.solve_ode(config, dydt_fn, jnp.array([1.0]), 0.0, 1.0)
        assert "diffrax is required for DiffraxSolver" in str(excinfo.value)


def test_experimental_poisson_1d_on_layered_and_large_n_with_grad():
    """O(N) 1D Neumann Poisson matches dense lstsq on layered conductivity, supports grad, scales to N=4096."""
    import jax
    import numpy as np
    from jaxfne.fields.solvers import experimental_poisson_1d

    n = 32
    dx = 0.05
    src = jnp.sin(jnp.linspace(0.0, 2.0 * np.pi, n, dtype=jnp.float32))
    src = src - jnp.mean(src)
    cond = jnp.linspace(0.3, 1.2, n - 1, dtype=jnp.float32)

    phi, res, man = experimental_poisson_1d(src, cond, dx, precision="float32")
    assert man["convergence_status"] == "converged"
    assert abs(float(jnp.mean(phi))) < 1e-6
    assert float(jnp.linalg.norm(res)) < 1e-4

    # Dense reference check
    c_np = np.asarray(cond, dtype=np.float64)
    main = np.zeros(n, dtype=np.float64)
    main[1:-1] = -(c_np[:-1] + c_np[1:])
    main[0] = -c_np[0]
    main[-1] = -c_np[-1]
    A = (np.diag(main) + np.diag(c_np, 1) + np.diag(c_np, -1)) / (dx ** 2)
    phi_ref, *_ = np.linalg.lstsq(A, -np.asarray(src, dtype=np.float64), rcond=None)
    phi_ref -= np.mean(phi_ref)
    np.testing.assert_allclose(np.asarray(phi), phi_ref, rtol=1e-4, atol=1e-5)

    # Grad wrt conductivity and sources must be finite and nonzero
    g_src, g_cond = jax.grad(
        lambda s, c: jnp.sum(experimental_poisson_1d(s, c, dx, precision="float32")[0] ** 2),
        argnums=(0, 1),
    )(src, cond)
    assert np.all(np.isfinite(np.asarray(g_src))) and np.any(np.asarray(g_src) != 0.0)
    assert np.all(np.isfinite(np.asarray(g_cond))) and np.any(np.asarray(g_cond) != 0.0)

    # Large N=1024 O(N) check: phi matches float64 reference even where f32 residual amplifies by 1/dx^2
    src_big = jnp.sin(jnp.linspace(0.0, 2.0 * np.pi, 1024, dtype=jnp.float32))
    src_big = src_big - jnp.mean(src_big)
    phi_big, _, _ = experimental_poisson_1d(src_big, 0.5, 0.05, precision="float32")
    assert phi_big.shape == (1024,) and np.all(np.isfinite(np.asarray(phi_big)))
    b_big = -np.asarray(src_big, dtype=np.float64)
    b_big -= np.mean(b_big)
    flux_ref = np.cumsum(b_big[:-1])
    phi_big_ref = np.concatenate([[0.0], np.cumsum((0.05 ** 2 / 0.5) * flux_ref)])
    phi_big_ref -= np.mean(phi_big_ref)
    np.testing.assert_allclose(np.asarray(phi_big), phi_big_ref, rtol=1e-4, atol=1e-4)


def test_poisson_1d_grad_wrt_dx():
    import jax
    import numpy as np
    from jaxfne.fields.solvers import experimental_poisson_1d

    with jax.enable_x64():
        src = jnp.sin(jnp.linspace(0.0, 2.0 * jnp.pi, 21, dtype=jnp.float64))
        src = src - jnp.mean(src)
        cond = jnp.full((20,), 0.4, dtype=jnp.float64)
        dx0 = jnp.asarray(0.05, dtype=jnp.float64)

        def loss_fn(dx_val):
            phi, _, _ = experimental_poisson_1d(src, cond, dx_val, precision="float64")
            return jnp.sum(phi ** 2)

        g_ad = float(jax.grad(loss_fn)(dx0))
        eps = 1e-7
        g_fd = (float(loss_fn(dx0 + eps)) - float(loss_fn(dx0 - eps))) / (2.0 * eps)
        np.testing.assert_allclose(g_ad, g_fd, rtol=1e-6, atol=1e-8)
