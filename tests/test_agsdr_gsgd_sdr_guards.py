"""Regression tests for agsdr.py, gsgd.py, and sdr.py guards and numerics."""

from __future__ import annotations

import inspect
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

optax = pytest.importorskip("optax")

from jaxfne.optim.agsdr import (  # noqa: E402
    _alpha_mse_opt_jax,
    _alpha_var_opt_jax,
    _tree_dot,
    _tree_l2_norm,
    agsdr_optax_transform,
    step_agsdr_transform,
)
from jaxfne.optim.gsgd import step_gsgd_transform  # noqa: E402
from jaxfne.optim.sdr import step_sdr_transform  # noqa: E402


def _passthrough_inner(scale: float = 1.0):
    """Minimal Optax-like inner optimizer preserving non-float leaves."""

    class _Tx:
        @staticmethod
        def init(params):
            return None

        @staticmethod
        def update(grads, state, params=None):
            upd = jax.tree_util.tree_map(
                lambda g: -scale * g
                if hasattr(g, "dtype") and jnp.issubdtype(g.dtype, jnp.floating)
                else g,
                grads,
            )
            return upd, state

    return _Tx()


# --- 1. Preserve cached_alpha on aux_updates=None in non-supervised modes ---


@pytest.mark.parametrize(
    ("mode", "kwargs", "expected_initial"),
    [
        ("static_gsdr", {"static_alpha": 0.3}, 0.3),
        ("unsupervised", {}, 0.0),
        ("AGSDR-H", {"static_alpha": 0.4}, 0.4),
        ("AGSDR-V", {"static_alpha": 0.25}, 0.25),
    ],
)
def test_agsdr_optax_aux_none_preserves_cached_alpha_non_supervised(
    mode: str, kwargs: dict, expected_initial: float
) -> None:
    p = jnp.array([1.0, -2.0], dtype=jnp.float32)
    g = jnp.array([0.2, 0.3], dtype=jnp.float32)
    tx = agsdr_optax_transform(optax.sgd(0.1), mode=mode, **kwargs)
    st0 = tx.init(p)
    assert float(st0.cached_alpha) == pytest.approx(expected_initial)

    _, st1 = tx.update(g, st0, p, aux_updates=None)
    assert float(st1.cached_alpha) == pytest.approx(expected_initial)

    # Also verify preservation after a real aux update changes cached_alpha.
    st_mid = st1._replace(cached_alpha=jnp.asarray(0.2, dtype=st1.cached_alpha.dtype))
    _, st2 = tx.update(g, st_mid, p, aux_updates=None)
    assert float(st2.cached_alpha) == pytest.approx(0.2)


def test_agsdr_optax_aux_none_supervised_keeps_alpha_one() -> None:
    p = jnp.array([1.0, -2.0], dtype=jnp.float32)
    g = jnp.array([0.2, 0.3], dtype=jnp.float32)
    tx = agsdr_optax_transform(optax.sgd(0.1), mode="supervised")
    st0 = tx.init(p)
    st_perturbed = st0._replace(cached_alpha=jnp.asarray(0.2, dtype=st0.cached_alpha.dtype))
    _, st1 = tx.update(g, st_perturbed, p, aux_updates=None)
    assert float(st1.cached_alpha) == 1.0


# --- 2. Overflow-safe bias_sq and cos_align on large opposite gradients ---


@pytest.mark.parametrize("mode", ["AGSDR-MV", "AGSDR-B", "AGSDR-H", "AGSDR-W", "AGSDR-X"])
def test_agsdr_optax_large_opposite_grads_step0_alpha_is_one(mode: str) -> None:
    p = jnp.zeros((2,), dtype=jnp.float32)
    s = jnp.array([1e20, -1e20], dtype=jnp.float32)
    r = jnp.array([-1e20, 1e20], dtype=jnp.float32)
    tx = agsdr_optax_transform(optax.sgd(1.0), mode=mode, ema_decay=0.9)
    _, st1 = tx.update(s, tx.init(p), p, aux_updates=r)
    assert math.isfinite(float(st1.cached_alpha))
    assert float(st1.cached_alpha) == pytest.approx(1.0)


def test_agsdr_c_anti_alignment_guard_fires_on_large_opposite_grads() -> None:
    p = jnp.zeros((2,), dtype=jnp.float32)
    s = jnp.array([1e20, -1e20], dtype=jnp.float32)
    r = jnp.array([-1e20, 1e20], dtype=jnp.float32)
    tx = agsdr_optax_transform(optax.sgd(1.0), mode="AGSDR-C", ema_decay=0.9)
    st0 = tx.init(p)
    _, st1 = tx.update(s, st0, p, aux_updates=r)
    assert float(st1.cached_alpha) == pytest.approx(1.0)

    # Force v_s > v_r while keeping ds == dr == 0 so update_stats is True and
    # a_var evaluates to 0.0; only the anti-alignment guard (cos_align < 0)
    # pushes alpha back to 1.0.
    st_biased = st1._replace(
        v_s_raw=jnp.asarray(10.0, dtype=st1.v_s_raw.dtype),
        v_r_raw=jnp.asarray(0.0, dtype=st1.v_r_raw.dtype),
        c_sr_raw=jnp.asarray(0.0, dtype=st1.c_sr_raw.dtype),
        ema_step=jnp.asarray(1, dtype=jnp.int32),
    )
    _, st2 = tx.update(s, st_biased, p, aux_updates=r)
    assert float(st2.v_s) > float(st2.v_r)
    assert float(st2.cached_alpha) == pytest.approx(1.0)


def test_alpha_mse_opt_posinf_bias_returns_one_for_finite_stats() -> None:
    out = _alpha_mse_opt_jax(
        jnp.array(1.0, dtype=jnp.float32),
        jnp.array(2.0, dtype=jnp.float32),
        jnp.array(float("inf"), dtype=jnp.float32),
        jnp.array(0.5, dtype=jnp.float32),
    )
    assert float(out) == pytest.approx(1.0)


def test_alpha_mse_posinf_and_huge_bias_ad_grads_are_finite() -> None:
    g_vs, g_vr, g_bsq, g_csr = jax.grad(_alpha_mse_opt_jax, argnums=(0, 1, 2, 3))(
        jnp.array(1.0, dtype=jnp.float32),
        jnp.array(2.0, dtype=jnp.float32),
        jnp.array(float("inf"), dtype=jnp.float32),
        jnp.array(0.5, dtype=jnp.float32),
    )
    for g in (g_vs, g_vr, g_bsq, g_csr):
        assert bool(jnp.isfinite(g)), f"non-finite grad from _alpha_mse_opt_jax: {g}"

    p = jnp.zeros((2,), dtype=jnp.float32)
    s = jnp.array([1e20, -1e20], dtype=jnp.float32)
    r = jnp.array([-1e20, 1e20], dtype=jnp.float32)
    tx = agsdr_optax_transform(optax.sgd(1.0), mode="AGSDR-B", ema_decay=0.9)
    st0 = tx.init(p)

    def _alpha_fn(gs, gr):
        _, st1 = tx.update(gs, st0, p, aux_updates=gr)
        return st1.cached_alpha

    grad_s, grad_r = jax.grad(_alpha_fn, argnums=(0, 1))(s, r)
    assert bool(jnp.all(jnp.isfinite(grad_s))), f"non-finite grad_s: {grad_s}"
    assert bool(jnp.all(jnp.isfinite(grad_r))), f"non-finite grad_r: {grad_r}"


# --- 3. Validation in step_{agsdr,gsgd,sdr}_transform ---


@pytest.mark.parametrize("kernel", [step_agsdr_transform, step_gsgd_transform, step_sdr_transform])
@pytest.mark.parametrize(
    "bad_eta",
    [
        10**400,
        True,
        False,
        np.bool_(True),
        np.array(True),
        jnp.bool_(True),
        1 + 2j,
        np.complex64(1 + 2j),
        jnp.complex64(1 + 0j),
        "0.1",
        b"12",
        np.array("0.1"),
        np.array(b"12"),
        np.array([0.1, 0.2]),
        -0.01,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_step_transforms_reject_invalid_eta(kernel, bad_eta) -> None:
    u_t = jnp.array([1.0, 2.0], dtype=jnp.float32)
    grad_l = jnp.array([0.5, -1.0], dtype=jnp.float32)
    with pytest.raises(ValueError):
        kernel(u_t, grad_l, None, {"eta": bad_eta})


@pytest.mark.parametrize("kernel", [step_agsdr_transform, step_gsgd_transform, step_sdr_transform])
def test_step_transforms_reject_shape_mismatch_and_non_floating_dtype(kernel) -> None:
    with pytest.raises(ValueError, match="shape"):
        kernel(
            jnp.array([1.0, 2.0], dtype=jnp.float32),
            jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32),
            None,
            {"eta": 0.1},
        )
    for bad_dtype in (jnp.int32, jnp.bool_, jnp.complex64):
        u_bad = jnp.array([1, 2], dtype=bad_dtype)
        g_bad = jnp.array([1, 2], dtype=bad_dtype)
        with pytest.raises(ValueError, match="floating"):
            kernel(u_bad, g_bad, None, {"eta": 0.1})


@pytest.mark.parametrize("kernel", [step_agsdr_transform, step_gsgd_transform, step_sdr_transform])
def test_step_transforms_accept_zero_and_traced_eta(kernel) -> None:
    u_t = jnp.array([1.0, 2.0], dtype=jnp.float32)
    grad_l = jnp.array([0.5, -1.0], dtype=jnp.float32)
    out0, _ = kernel(u_t, grad_l, None, {"eta": 0.0})
    np.testing.assert_allclose(np.asarray(out0), np.asarray(u_t))

    out_jit, _ = jax.jit(lambda eta: kernel(u_t, grad_l, None, {"eta": eta}))(
        jnp.array(0.1, dtype=jnp.float32)
    )
    np.testing.assert_allclose(np.asarray(out_jit), np.asarray(u_t - 0.1 * grad_l))


# --- 4. float16 promotion and safe epsilon floors ---


def test_agsdr_float16_accumulates_stats_in_float32_and_ad_is_finite() -> None:
    p = jnp.array([1.0, -2.0], dtype=jnp.float16)
    g = jnp.array([0.5, -0.5], dtype=jnp.float16)
    r = jnp.array([0.25, 0.25], dtype=jnp.float16)
    tx = agsdr_optax_transform(optax.sgd(0.1), mode="AGSDR-H", adaptive_kr=True)
    st0 = tx.init(p)
    assert st0.cached_alpha.dtype == jnp.float32
    assert st0.v_s.dtype == jnp.float32
    assert st0.v_r.dtype == jnp.float32
    assert st0.c_sr.dtype == jnp.float32

    u1, st1 = tx.update(g, st0, p, aux_updates=r)
    assert u1.dtype == jnp.float16
    assert bool(jnp.all(jnp.isfinite(u1)))
    assert math.isfinite(float(st1.cached_alpha))

    # Reverse-mode AD with zero float16 variance inputs must remain finite.
    g_var = jax.grad(
        lambda v: _alpha_var_opt_jax(
            v, jnp.asarray(0.0, dtype=jnp.float16), jnp.asarray(0.0, dtype=jnp.float16)
        )
    )(jnp.asarray(0.0, dtype=jnp.float16))
    g_mse = jax.grad(
        lambda v: _alpha_mse_opt_jax(
            v,
            jnp.asarray(0.0, dtype=jnp.float16),
            jnp.asarray(0.0, dtype=jnp.float16),
            jnp.asarray(0.0, dtype=jnp.float16),
        )
    )(jnp.asarray(0.0, dtype=jnp.float16))
    assert bool(jnp.isfinite(g_var))
    assert bool(jnp.isfinite(g_mse))


def test_agsdr_float16_ema_leaf_uses_sdtype_decay_without_freezing() -> None:
    p = jnp.zeros((2,), dtype=jnp.float16)
    s0 = jnp.array([1.0, 0.0], dtype=jnp.float16)
    r0 = jnp.array([0.0, 1.0], dtype=jnp.float16)
    s1 = jnp.array([100.0, 100.0], dtype=jnp.float16)
    r1 = jnp.array([100.0, 100.0], dtype=jnp.float16)
    tx = agsdr_optax_transform(optax.sgd(0.1), mode="AGSDR-H", ema_decay=0.9999)
    _, st1 = tx.update(s0, tx.init(p), p, aux_updates=r0)
    _, st2 = tx.update(s1, st1, p, aux_updates=r1)
    assert st2.mu_s.dtype == jnp.float16
    assert st2.mu_r.dtype == jnp.float16
    assert not bool(jnp.array_equal(st2.mu_s, st1.mu_s))
    assert not bool(jnp.array_equal(st2.mu_r, st1.mu_r))
    np.testing.assert_allclose(np.asarray(st2.mu_s, dtype=np.float32), [1.01, 0.01], atol=1e-3)
    np.testing.assert_allclose(np.asarray(st2.mu_r, dtype=np.float32), [0.01, 1.01], atol=1e-3)


# --- 5. Hermitian _tree_dot and _tree_l2_norm for complex leaves ---


def test_tree_dot_and_l2_norm_complex_hermitian_and_scale_safe() -> None:
    z1 = jnp.array([1.0 + 2.0j, 3.0 - 4.0j], dtype=jnp.complex64)
    z2 = jnp.array([2.0 - 1.0j, -1.0 + 2.0j], dtype=jnp.complex64)
    self_dot = _tree_dot(z1, z1)
    assert jnp.issubdtype(self_dot.dtype, jnp.floating)
    assert float(self_dot) == pytest.approx(30.0)

    cross_dot = _tree_dot(z1, z2)
    expected_cross = float(np.real(np.sum(np.conj(np.asarray(z1)) * np.asarray(z2))))
    assert jnp.issubdtype(cross_dot.dtype, jnp.floating)
    assert float(cross_dot) == pytest.approx(expected_cross)

    norm = _tree_l2_norm(z1)
    assert jnp.issubdtype(norm.dtype, jnp.floating)
    assert float(norm) == pytest.approx(math.sqrt(30.0), rel=1e-6)

    # Overflow/underflow safety and AD safety at zero.
    huge = jnp.array([1e20, -1e20], dtype=jnp.float32)
    assert float(_tree_l2_norm(huge)) == pytest.approx(math.sqrt(2.0) * 1e20, rel=1e-5)
    tiny = jnp.array([1e-20, -1e-20], dtype=jnp.float32)
    assert float(_tree_l2_norm(tiny)) == pytest.approx(math.sqrt(2.0) * 1e-20, rel=1e-5)
    g_zero = jax.grad(lambda x: _tree_l2_norm(x))(jnp.zeros((2,), dtype=jnp.float32))
    assert bool(jnp.all(jnp.isfinite(g_zero)))

    # Complex pytree runs through agsdr_optax_transform cleanly.
    tx = agsdr_optax_transform(optax.sgd(0.1), mode="AGSDR-H")
    st0 = tx.init(z1)
    assert st0.cached_alpha.dtype == jnp.float32
    u1, st1 = tx.update(z1, st0, z1, aux_updates=z2)
    _, st2 = tx.update(z2, st1, z1, aux_updates=z1)
    assert bool(jnp.all(jnp.isfinite(u1)))
    assert math.isfinite(float(st2.v_s))
    assert math.isfinite(float(st2.cached_alpha))


# --- 6. ema_decay rounding to 1.0 in float32 ---


def test_agsdr_optax_ema_decay_rounding_to_one_rejected_in_float32() -> None:
    p = jnp.array([1.0, 2.0], dtype=jnp.float32)
    tx = agsdr_optax_transform(optax.sgd(1.0), mode="AGSDR-V", ema_decay=1.0 - 1e-8)
    with pytest.raises(ValueError, match="ema_decay"):
        tx.init(p)


def test_agsdr_optax_ema_decay_close_to_one_no_variance_spike() -> None:
    p = jnp.zeros((2,), dtype=jnp.float32)
    s0 = jnp.array([1.0, 0.0], dtype=jnp.float32)
    s1 = jnp.array([2.0, 0.0], dtype=jnp.float32)
    r0 = jnp.array([0.0, 1.0], dtype=jnp.float32)
    r1 = jnp.array([0.0, 2.0], dtype=jnp.float32)

    tx = agsdr_optax_transform(optax.sgd(1.0), mode="AGSDR-V", ema_decay=1.0 - 1e-6)
    _, st1 = tx.update(s0, tx.init(p), p, aux_updates=r0)
    _, st2 = tx.update(s1, st1, p, aux_updates=r1)
    assert float(st2.v_s) == pytest.approx(1.0, rel=1e-3)
    assert float(st2.v_r) == pytest.approx(1.0, rel=1e-3)


@pytest.mark.x64
def test_agsdr_optax_ema_decay_high_precision_in_float64() -> None:
    with jax.enable_x64():
        p = jnp.zeros((2,), dtype=jnp.float64)
        s0 = jnp.array([1.0, 0.0], dtype=jnp.float64)
        s1 = jnp.array([2.0, 0.0], dtype=jnp.float64)
        r0 = jnp.array([0.0, 1.0], dtype=jnp.float64)
        r1 = jnp.array([0.0, 2.0], dtype=jnp.float64)
        tx = agsdr_optax_transform(optax.sgd(1.0), mode="AGSDR-V", ema_decay=1.0 - 1e-8)
        _, st1 = tx.update(s0, tx.init(p), p, aux_updates=r0)
        _, st2 = tx.update(s1, st1, p, aux_updates=r1)
        assert float(st2.v_s) == pytest.approx(1.0, rel=1e-5)


# --- 7. _mix_leaf preserves non-floating/non-complex (int32) leaves ---


def test_agsdr_optax_preserves_int32_leaves_in_mix_and_scan() -> None:
    params = {"w": jnp.array([1.0, 2.0], dtype=jnp.float32), "count": jnp.array([7, 9], dtype=jnp.int32)}
    grads = {"w": jnp.array([2.0, 4.0], dtype=jnp.float32), "count": jnp.array([7, 9], dtype=jnp.int32)}
    aux = {"w": jnp.array([10.0, 20.0], dtype=jnp.float32), "count": jnp.array([100, 200], dtype=jnp.int32)}

    tx = agsdr_optax_transform(_passthrough_inner(1.0), mode="static_gsdr", static_alpha=0.5)
    st0 = tx.init(params)
    upd, st1 = tx.update(grads, st0, params, aux_updates=aux)
    assert upd["count"].dtype == jnp.int32
    np.testing.assert_array_equal(np.asarray(upd["count"]), np.array([7, 9], dtype=np.int32))
    np.testing.assert_allclose(np.asarray(upd["w"]), np.array([-6.0, -12.0], dtype=np.float32))
    assert st1.mu_s["count"].dtype == jnp.int32

    def _body(st, _):
        u, st_n = tx.update(grads, st, params, aux_updates=aux)
        return st_n, u["count"]

    st_f, counts = jax.lax.scan(_body, st0, jnp.arange(3))
    assert st_f.mu_s["count"].dtype == jnp.int32
    assert counts.dtype == jnp.int32
    np.testing.assert_array_equal(np.asarray(counts), np.tile(np.array([7, 9], dtype=np.int32), (3, 1)))


# --- 8. step_sdr_transform docstring reflects current _resolve_optimizer ---


def test_step_sdr_transform_docstring_matches_resolve_optimizer() -> None:
    doc = inspect.getdoc(step_sdr_transform) or ""
    assert "has no branch for a raw" not in doc
    assert "ValueError" in doc
    assert "optax_custom" in doc
    assert "_reject_unwired_agsdr_transform" in doc
