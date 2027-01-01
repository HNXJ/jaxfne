"""Regression guards for plasticity, Vogels 2011 iSTDP, and triangular_drive."""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne.hdp_rule import HDPRuleContext, get_hdp_rule
from jaxfne.istdp_vogels2011 import (
    ISTDP_RULE_NAME,
    istdp_plasticity_mask,
    resolve_istdp_params,
)
from jaxfne.plasticity import STDPPlasticityConfig, stdp_weight_update
from jaxfne.stimulus import triangular_drive


def _istdp_ctx(*, rule_params, aux=None, H_dtype=jnp.float32):
    n = 2
    return HDPRuleContext(
        H=jnp.ones((n,), dtype=H_dtype),
        aux=jnp.zeros((1, 2), dtype=H_dtype) if aux is None else jnp.asarray(aux, dtype=H_dtype),
        v=jnp.zeros((n,), dtype=H_dtype),
        u=jnp.zeros((n,), dtype=H_dtype),
        spikes=jnp.asarray([0.0, 1.0], dtype=H_dtype),
        prev_spikes=jnp.zeros((n,), dtype=H_dtype),
        syn_state=jnp.zeros((1,), dtype=H_dtype),
        w=jnp.asarray([3.0], dtype=H_dtype),
        pre=jnp.asarray([1]),
        post=jnp.asarray([0]),
        exc_mask=jnp.asarray([True]),
        dt=jnp.asarray(0.1, dtype=H_dtype),
        n_neurons=n,
        rule_params=dict(rule_params),
        key=jax.random.PRNGKey(0),
        pre_sp=jnp.asarray([1.0], dtype=H_dtype),
    )


def _istdp_step(ctx):
    _, rule_fn = get_hdp_rule(ISTDP_RULE_NAME)
    return rule_fn(ctx)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float16, jnp.bfloat16])
def test_stdp_weight_update_preserves_dtype_under_x64(dtype):
    """Diagonal zeroing must not promote float32/float16/bfloat16 W to float64."""
    previous = bool(jax.config.read("jax_enable_x64"))
    jax.config.update("jax_enable_x64", True)
    try:
        W = jnp.array([[1.0, 0.2], [0.3, 1.0]], dtype=dtype)
        trace_pre = jnp.array([0.1, 0.2], dtype=dtype)
        trace_post = jnp.array([0.2, 0.1], dtype=dtype)
        spiked = jnp.array([True, False])
        exc_mask = jnp.array([True, True])
        out = stdp_weight_update(
            W, trace_pre, trace_post, spiked, exc_mask,
            A_plus=0.01, A_minus=0.012, plasticity_scale=1.0,
            w_min=0.0, w_max=1.5,
        )
        assert out.dtype == dtype
        assert float(out[0, 0]) == 0.0
        assert float(out[1, 1]) == 0.0
    finally:
        jax.config.update("jax_enable_x64", previous)


@pytest.mark.parametrize("bad_diag", [float("nan"), float("inf"), float("-inf")])
def test_stdp_weight_update_zeros_nonfinite_diagonal(bad_diag):
    """jnp.where diagonal masking zeros NaN/inf instead of producing NaN."""
    W = jnp.array([[bad_diag, 0.5], [0.25, bad_diag]], dtype=jnp.float32)
    out = stdp_weight_update(
        W,
        trace_pre=jnp.zeros(2, dtype=jnp.float32),
        trace_post=jnp.zeros(2, dtype=jnp.float32),
        spiked=jnp.array([False, False]),
        exc_mask=jnp.array([False, False]),
        A_plus=0.01, A_minus=0.012, plasticity_scale=1.0,
        w_min=0.0, w_max=1.5,
    )
    assert out.dtype == jnp.float32
    assert bool(jnp.isfinite(out[0, 0])) and float(out[0, 0]) == 0.0
    assert bool(jnp.isfinite(out[1, 1])) and float(out[1, 1]) == 0.0
    assert float(out[0, 1]) == pytest.approx(0.5)
    assert float(out[1, 0]) == pytest.approx(0.25)


@pytest.mark.parametrize(
    "field, bad_value",
    [
        ("A_plus", float("nan")),
        ("A_minus", float("inf")),
        ("A_plus", True),
        ("A_minus", np.bool_(False)),
        ("tau_plus", 0.0),
        ("tau_plus", -1.0),
        ("tau_minus", 0.0),
        ("tau_minus", float("nan")),
        ("tau_plus", True),
        ("w_min", float("-inf")),
        ("w_max", "1.5"),
    ],
)
def test_stdp_config_rejects_invalid_fields(field, bad_value):
    with pytest.raises(ValueError):
        STDPPlasticityConfig(**{field: bad_value})


def test_stdp_config_rejects_inverted_bounds():
    with pytest.raises(ValueError, match="w_min <= w_max"):
        STDPPlasticityConfig(w_min=2.0, w_max=1.0)


@pytest.mark.parametrize("bad_shape", [(2, 3), (4,), (1, 2, 2)])
def test_stdp_weight_update_rejects_non_square_or_non_2d_W(bad_shape):
    W = jnp.zeros(bad_shape, dtype=jnp.float32)
    with pytest.raises(ValueError, match="square 2-D"):
        stdp_weight_update(
            W,
            trace_pre=jnp.zeros(2, dtype=jnp.float32),
            trace_post=jnp.zeros(2, dtype=jnp.float32),
            spiked=jnp.zeros(2, dtype=bool),
            exc_mask=jnp.ones(2, dtype=bool),
            A_plus=0.01, A_minus=0.012, plasticity_scale=1.0,
            w_min=0.0, w_max=1.5,
        )


def test_stdp_weight_update_rejects_inverted_bounds():
    with pytest.raises(ValueError, match="w_min <= w_max"):
        stdp_weight_update(
            jnp.zeros((2, 2), dtype=jnp.float32),
            trace_pre=jnp.zeros(2, dtype=jnp.float32),
            trace_post=jnp.zeros(2, dtype=jnp.float32),
            spiked=jnp.zeros(2, dtype=bool),
            exc_mask=jnp.ones(2, dtype=bool),
            A_plus=0.01, A_minus=0.012, plasticity_scale=1.0,
            w_min=2.0, w_max=1.0,
        )


def test_istdp_step_supports_traced_eta_and_grad():
    """Traced rule_params inside jax.grad must not trigger host float()/isfinite()."""
    def loss(eta):
        upd = _istdp_step(_istdp_ctx(rule_params={"eta": eta}))
        return jnp.sum(upd.d_theta["edge_weight"])

    grad_eta = jax.grad(loss)(jnp.asarray(1e-2, dtype=jnp.float32))
    expected = (0.0 - 2.0 * 3.0 * (20.0 / 1000.0)) / 0.1
    np.testing.assert_allclose(float(grad_eta), expected, rtol=1e-5)


def test_istdp_step_supports_traced_tau_and_rho0():
    """Traced tau_stdp_ms and rho0_hz differentiate cleanly through alpha."""
    def loss(tau_ms, rho0_hz):
        upd = _istdp_step(
            _istdp_ctx(rule_params={"eta": 1e-2, "tau_stdp_ms": tau_ms, "rho0_hz": rho0_hz})
        )
        return jnp.sum(upd.d_theta["edge_weight"])

    g_tau, g_rho0 = jax.grad(loss, argnums=(0, 1))(
        jnp.asarray(20.0, dtype=jnp.float32),
        jnp.asarray(3.0, dtype=jnp.float32),
    )
    # dw = eta * (-2 * rho0 * tau / 1000) / dt
    np.testing.assert_allclose(float(g_tau), 1e-2 * (-2.0 * 3.0 / 1000.0) / 0.1, rtol=1e-5)
    np.testing.assert_allclose(float(g_rho0), 1e-2 * (-2.0 * 20.0 / 1000.0) / 0.1, rtol=1e-5)


@pytest.mark.parametrize(
    "pre, post",
    [
        (["False", "False"], [True, True]),
        ([True, True], ["False", "False"]),
        ([np.nan, 0.0], [True, True]),
        ([True, True], [np.nan, 0.0]),
        ([1, 0], [True, True]),
    ],
)
def test_istdp_plasticity_mask_rejects_non_boolean_inputs(pre, post):
    with pytest.raises(ValueError, match="boolean"):
        istdp_plasticity_mask(pre, post)


@pytest.mark.parametrize("key", ["eta", "tau_stdp_ms", "rho0_hz"])
@pytest.mark.parametrize("bad_val", [True, False, np.bool_(True), np.bool_(False), "0.5", "1"])
def test_resolve_istdp_params_rejects_bool_and_string(key, bad_val):
    with pytest.raises(ValueError):
        resolve_istdp_params({key: bad_val})


def test_resolve_istdp_params_rejects_nonfinite_derived_alpha():
    with pytest.raises(ValueError, match="alpha"):
        resolve_istdp_params({"rho0_hz": 1e308, "tau_stdp_ms": 1e6})


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(duration_ms=0.0, dt_ms=0.5),
        dict(duration_ms=-10.0, dt_ms=0.5),
        dict(duration_ms=10.0, dt_ms=0.0),
        dict(duration_ms=10.0, dt_ms=-0.5),
        dict(duration_ms=10.0, dt_ms=0.5, freq_hz=0.0),
        dict(duration_ms=10.0, dt_ms=0.5, freq_hz=-6.0),
        dict(duration_ms=float("nan"), dt_ms=0.5),
        dict(duration_ms=10.0, dt_ms=float("inf")),
        dict(duration_ms=10.0, dt_ms=0.5, freq_hz=float("nan")),
        dict(duration_ms=10.0, dt_ms=0.5, amplitude=float("inf")),
        dict(duration_ms=True, dt_ms=0.5),
        dict(duration_ms=10.0, dt_ms=np.bool_(True)),
        dict(duration_ms=10.0, dt_ms=0.5, freq_hz=True),
        dict(duration_ms=10.0, dt_ms=0.5, amplitude=False),
        dict(duration_ms="10", dt_ms=0.5),
        dict(duration_ms=1e-12, dt_ms=1.0),
    ],
)
def test_triangular_drive_rejects_invalid_args(kwargs):
    with pytest.raises(ValueError):
        triangular_drive(**kwargs)


def test_triangular_drive_allows_zero_amplitude():
    drive = triangular_drive(duration_ms=10.0, dt_ms=0.5, freq_hz=6.0, amplitude=0.0)
    assert drive.shape == (20,)
    assert float(jnp.max(jnp.abs(drive))) == 0.0
