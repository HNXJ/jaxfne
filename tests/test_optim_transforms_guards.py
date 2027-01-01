"""Guard, validation, and numerical-edge tests for SDR/GSDR/AGSDR optimizer transforms."""

from contextlib import contextmanager
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

optax = pytest.importorskip("optax")

from jaxfne.optim.agsdr import (  # noqa: E402
    _alpha_mse_opt_jax,
    _alpha_var_opt_jax,
    agsdr_optax_transform,
)
from jaxfne.optim.gsdr import (  # noqa: E402
    gsdr_mcdp_transform,
    mcdp_factors,
    step_gsdr_transform,
)
from jaxfne.optim.transforms import agsdr_transform, gsdr_transform, sdr_transform  # noqa: E402


@contextmanager
def _x64_mode(enabled: bool):
    prev = bool(jax.config.jax_enable_x64)
    jax.config.update("jax_enable_x64", enabled)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", prev)


# --- H3: agsdr_optax_transform first-aux initialization after aux_updates=None ---


def test_agsdr_optax_aux_none_on_step0_does_not_corrupt_ema_or_drift():
    p0 = jnp.array([10.0, -5.0], dtype=jnp.float32)
    p1 = jnp.array([10.0, -5.0], dtype=jnp.float32)
    g1 = jnp.array([1.0, 2.0], dtype=jnp.float32)
    r1 = jnp.array([-3.0, 4.0], dtype=jnp.float32)

    tx = agsdr_optax_transform(
        optax.sgd(0.0), mode="AGSDR-H", ema_decay=0.9, k_alpha=2, k_aux=2
    )
    st0 = tx.init(p0)
    # Step 0 has no aux_updates (plain inner update).
    _, st1 = tx.update(jnp.array([0.5, 0.5], dtype=jnp.float32), st0, p0, aux_updates=None)
    assert bool(st1.has_cached_r) is False

    # Step 1 is the first call with aux_updates (note state.step == 1 is odd for k_alpha=2).
    _, st2 = tx.update(g1, st1, p1, aux_updates=r1)
    assert bool(st2.has_cached_r) is True
    np.testing.assert_allclose(np.asarray(st2.mu_s), np.asarray(g1))
    np.testing.assert_allclose(np.asarray(st2.mu_r), np.asarray(r1))
    assert float(st2.accum_w_drift) == 0.0
    assert float(st2.v_s) == 0.0
    assert float(st2.v_r) == 0.0
    assert int(st2.ema_step) == 0


# --- H4: agsdr_transform guards, validation, EMA poisoning, convex mix 0 * inf ---


def test_agsdr_transform_empty_leaf_variance_is_finite():
    tx = agsdr_transform(inner_optimizer=optax.sgd(0.1), stochastic_scale=0.1)
    params = {"empty": jnp.zeros((0,), dtype=jnp.float32)}
    grads = {"empty": jnp.zeros((0,), dtype=jnp.float32)}
    st = tx.init(params)
    _, st1 = tx.update(grads, st, params=params, key=jax.random.PRNGKey(0), loss=1.0)
    assert math.isfinite(st1[0].var_sup_ema)
    assert math.isfinite(st1[0].var_unsup_ema)
    assert math.isfinite(st1[0].alpha_adaptive)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"epsilon": 0.0},
        {"epsilon": -1e-6},
        {"epsilon": float("nan")},
        {"epsilon": float("inf")},
        {"stochastic_scale": -0.1},
        {"stochastic_scale": float("nan")},
        {"stochastic_scale": float("inf")},
        {"global_scale": float("nan")},
        {"global_scale": float("inf")},
        {"alpha_min": -0.1},
        {"alpha_max": 1.1},
        {"alpha_min": 0.8, "alpha_max": 0.2},
        {"alpha_min": float("nan")},
        {"alpha_max": float("inf")},
        {"deselection_threshold": 0},
        {"deselection_threshold": True},
        {"deselection_threshold": 1.5},
    ],
)
def test_agsdr_transform_rejects_invalid_hyperparams(kwargs):
    with pytest.raises(ValueError):
        agsdr_transform(**kwargs)


def test_agsdr_transform_nonfinite_grads_do_not_poison_ema_or_alpha():
    tx = agsdr_transform(inner_optimizer=optax.sgd(0.1), stochastic_scale=0.1)
    p = jnp.array([1.0, 2.0], dtype=jnp.float32)
    g_ok = jnp.array([0.5, -0.5], dtype=jnp.float32)
    g_nan = jnp.array([float("nan"), 0.1], dtype=jnp.float32)
    key = jax.random.PRNGKey(1)

    st = tx.init(p)
    _, st1 = tx.update(g_ok, st, params=p, key=key, loss=2.0)
    _, st2 = tx.update(g_nan, st1, params=p, key=key, loss=1.5)
    assert math.isfinite(st2[0].var_sup_ema)
    assert math.isfinite(st2[0].var_unsup_ema)
    assert math.isfinite(st2[0].alpha_adaptive)
    assert st2[0].var_sup_ema == st1[0].var_sup_ema
    assert st2[0].var_unsup_ema == st1[0].var_unsup_ema
    assert st2[0].alpha_adaptive == st1[0].alpha_adaptive


def test_agsdr_transform_zero_alpha_weight_does_not_poison_with_inf():
    tx = agsdr_transform(
        inner_optimizer=optax.sgd(1.0),
        stochastic_scale=0.0,
        alpha_min=1.0,
        alpha_max=1.0,
    )
    p = jnp.array([1.0, 2.0], dtype=jnp.float32)
    g_inf = jnp.array([float("inf"), float("nan")], dtype=jnp.float32)
    st = tx.init(p)
    assert st[0].alpha_adaptive == 1.0
    upd, _ = tx.update(g_inf, st, params=p, key=jax.random.PRNGKey(0), loss=1.0)
    assert bool(jnp.all(jnp.isfinite(upd)))
    np.testing.assert_array_equal(np.asarray(upd), np.zeros(2, dtype=np.float32))


# --- H5: finite hyperparam checks, stats nonfinite guard, convex mix 0 * inf ---


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ema_decay": 1.0},
        {"ema_decay": -0.1},
        {"ema_decay": float("nan")},
        {"ema_decay": float("inf")},
        {"alpha_ema_decay": 1.0},
        {"alpha_ema_decay": float("nan")},
        {"static_alpha": -0.1},
        {"static_alpha": 1.1},
        {"static_alpha": float("nan")},
        {"static_alpha": float("inf")},
        {"weight_scale": -1.0},
        {"weight_scale": float("nan")},
        {"weight_scale": float("inf")},
        {"activity_scale": -1.0},
        {"activity_scale": float("nan")},
        {"activity_scale": float("inf")},
        {"eps_budget": float("nan")},
        {"drift_scale": float("inf")},
        {"transition_thresh": float("nan")},
        {"k_aux": True},
        {"k_alpha": 1.5},
        {"k_min": True},
        {"k_max": 1.5},
        {"k_aux": np.bool_(True)},
    ],
)
def test_agsdr_optax_rejects_invalid_hyperparams(kwargs):
    with pytest.raises(ValueError):
        agsdr_optax_transform(**kwargs)


def test_alpha_helpers_validate_eps_and_handle_nonfinite_inputs():
    with pytest.raises(ValueError):
        _alpha_var_opt_jax(jnp.array(1.0), jnp.array(1.0), jnp.array(0.0), eps=float("nan"))
    with pytest.raises(ValueError):
        _alpha_mse_opt_jax(
            jnp.array(1.0), jnp.array(1.0), jnp.array(0.0), jnp.array(0.0), eps=0.0
        )
    a_var = _alpha_var_opt_jax(jnp.array(float("nan")), jnp.array(1.0), jnp.array(0.0))
    a_mse = _alpha_mse_opt_jax(
        jnp.array(float("inf")), jnp.array(float("inf")), jnp.array(0.0), jnp.array(0.0)
    )
    assert bool(jnp.isfinite(a_var))
    assert bool(jnp.isfinite(a_mse))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"deselection_threshold": float("nan")},
        {"deselection_threshold": float("inf")},
        {"lambda_d": float("nan")},
        {"lambda_d": float("inf")},
        {"stochastic_scale": float("nan")},
        {"stochastic_scale": float("inf")},
        {"w_max": float("nan")},
        {"w_max": float("inf")},
        {"lambda_tau": float("nan")},
        {"lambda_tau": float("inf")},
        {"a_init": float("nan")},
        {"a_step": float("nan")},
        {"checkpoint_n": True},
        {"checkpoint_n": np.bool_(True)},
    ],
)
def test_gsdr_mcdp_rejects_nonfinite_hyperparams(kwargs):
    with pytest.raises(ValueError):
        gsdr_mcdp_transform(**kwargs)


def test_agsdr_optax_nonfinite_updates_hold_stats_and_zero_weight_guards_inf():
    p = jnp.array([1.0, 2.0], dtype=jnp.float32)
    g1 = jnp.array([0.2, -0.4], dtype=jnp.float32)
    r1 = jnp.array([0.1, 0.3], dtype=jnp.float32)
    g2 = jnp.array([0.5, -0.1], dtype=jnp.float32)
    r2 = jnp.array([-0.2, 0.6], dtype=jnp.float32)
    g_nan = jnp.array([float("nan"), 0.1], dtype=jnp.float32)
    r_inf = jnp.array([float("inf"), -0.1], dtype=jnp.float32)

    tx = agsdr_optax_transform(optax.sgd(1.0), mode="AGSDR-H", ema_decay=0.9)
    st = tx.init(p)
    _, st1 = tx.update(g1, st, p, aux_updates=r1)
    _, st2 = tx.update(g2, st1, p, aux_updates=r2)
    u3, st3 = tx.update(g_nan, st2, p, aux_updates=r2)
    u4, st4 = tx.update(g2, st3, p, aux_updates=r_inf)

    assert bool(jnp.all(jnp.isfinite(u4)))
    for leaf in jax.tree_util.tree_leaves(st4.inner_state):
        if hasattr(leaf, "dtype"):
            assert bool(jnp.all(jnp.isfinite(leaf)))
    assert bool(jnp.all(jnp.isfinite(st3.mu_s)))
    for prev, curr in ((st2, st3), (st2, st4)):
        np.testing.assert_allclose(np.asarray(curr.mu_s), np.asarray(prev.mu_s))
        np.testing.assert_allclose(np.asarray(curr.mu_r), np.asarray(prev.mu_r))
        assert float(curr.v_s) == float(prev.v_s)
        assert float(curr.v_r) == float(prev.v_r)
        assert float(curr.c_sr) == float(prev.c_sr)
        assert float(curr.cached_alpha) == float(prev.cached_alpha)
        assert int(curr.ema_step) == int(prev.ema_step)
        assert bool(jnp.all(jnp.isfinite(curr.cached_r)))

    # Overflowing finite updates (1e20 float32) and non-finite params must hold stats/drift.
    g_huge = jnp.array([1e20, -1e20], dtype=jnp.float32)
    p_nan = jnp.array([float("nan"), 2.0], dtype=jnp.float32)
    _, st_ov = tx.update(g_huge, st2, p_nan, aux_updates=r2)
    assert math.isfinite(float(st_ov.v_s))
    assert math.isfinite(float(st_ov.v_r))
    assert math.isfinite(float(st_ov.c_sr))
    assert math.isfinite(float(st_ov.accum_w_drift))
    assert float(st_ov.v_s) == float(st2.v_s)
    assert float(st_ov.v_r) == float(st2.v_r)
    assert float(st_ov.c_sr) == float(st2.c_sr)
    assert int(st_ov.ema_step) == int(st2.ema_step)
    assert float(st_ov.accum_w_drift) == float(st2.accum_w_drift)
    assert bool(jnp.all(jnp.isfinite(st_ov.w_prev)))

    # Non-finite aux on step 0 must not leave has_cached_r=True with uninitialized stats.
    u_bad0, st_bad0 = tx.update(g1, tx.init(p), p, aux_updates=r_inf)
    assert bool(jnp.all(jnp.isfinite(u_bad0)))
    assert bool(st_bad0.has_cached_r) is False
    _, st_good1 = tx.update(g1, st_bad0, p, aux_updates=r1)
    assert bool(st_good1.has_cached_r) is True
    np.testing.assert_allclose(np.asarray(st_good1.mu_s), np.asarray(g1))
    np.testing.assert_allclose(np.asarray(st_good1.mu_r), np.asarray(r1))

    # Zero mixing weight prevents 0 * inf / 0 * NaN poisoning in forward AND reverse-mode AD.
    tx_s = agsdr_optax_transform(optax.sgd(1.0), mode="static_gsdr", static_alpha=1.0)
    u_s, _ = tx_s.update(g1, tx_s.init(p), p, aux_updates=r_inf)
    assert bool(jnp.all(jnp.isfinite(u_s)))
    np.testing.assert_array_equal(np.asarray(u_s), -np.asarray(g1))
    g_s_ad = jax.grad(lambda r: jnp.sum(tx_s.update(g1, tx_s.init(p), p, aux_updates=r)[0]))(r_inf)
    assert bool(jnp.all(jnp.isfinite(g_s_ad)))

    tx_u = agsdr_optax_transform(optax.sgd(1.0), mode="unsupervised")
    u_u, _ = tx_u.update(g_nan, tx_u.init(p), p, aux_updates=r1)
    assert bool(jnp.all(jnp.isfinite(u_u)))
    np.testing.assert_allclose(np.asarray(u_u), -np.asarray(r1))
    g_u_ad = jax.grad(lambda s: jnp.sum(tx_u.update(s, tx_u.init(p), p, aux_updates=r1)[0]))(g_nan)
    assert bool(jnp.all(jnp.isfinite(g_u_ad)))


def _passthrough_inner(scale: float = 0.1):
    """Minimal Optax-like inner optimizer that passes non-array leaves through."""

    class _Tx:
        @staticmethod
        def init(params):
            return None

        @staticmethod
        def update(grads, state, params=None):
            upd = jax.tree_util.tree_map(
                lambda g: -scale * g if hasattr(g, "dtype") else g, grads
            )
            return upd, state

    return _Tx()


def test_gsdr_mcdp_zero_mixing_weight_guards_inf_and_reset_keeps_nonarray_leaf():
    tx_inner_only = gsdr_mcdp_transform(a_init=0.0, a_dynamic=False)
    p = jnp.array([1.0, 2.0], dtype=jnp.float32)
    g = jnp.array([0.2, -0.3], dtype=jnp.float32)
    upd, _ = tx_inner_only.update(
        g, tx_inner_only.init(p), params=p, loss=1.0, key=jax.random.PRNGKey(0),
        mcdp=jnp.array([float("inf"), float("nan")], dtype=jnp.float32),
    )
    assert bool(jnp.all(jnp.isfinite(upd)))

    tx_delta_only = gsdr_mcdp_transform(a_init=1.0, a_dynamic=False)
    upd_d, _ = tx_delta_only.update(
        jnp.array([float("inf"), float("nan")], dtype=jnp.float32),
        tx_delta_only.init(p), params=p, loss=1.0, key=jax.random.PRNGKey(0),
        mcdp=jnp.ones(2, dtype=jnp.float32),
    )
    assert bool(jnp.all(jnp.isfinite(upd_d)))

    tx_reset = gsdr_mcdp_transform(
        inner_optimizer=_passthrough_inner(0.1), checkpoint_n=1, deselection_threshold=2.0
    )
    ptree = {"w": jnp.array([1.0, 2.0], dtype=jnp.float32), "tag": "meta"}
    gtree = {"w": jnp.array([0.1, 0.2], dtype=jnp.float32), "tag": "meta"}
    st = tx_reset.init(ptree)
    _, st1 = tx_reset.update(gtree, st, params=ptree, loss=1.0, key=jax.random.PRNGKey(0), mcdp=1.0)
    upd_r, _ = tx_reset.update(gtree, st1, params=ptree, loss=10.0, key=jax.random.PRNGKey(1), mcdp=1.0)
    assert upd_r["tag"] == "meta"
    assert bool(jnp.all(jnp.isfinite(upd_r["w"])))


# --- M5: agsdr_transform initial alpha_adaptive clamped to [alpha_min, alpha_max] ---


def test_agsdr_transform_initial_alpha_clamped():
    p = jnp.array([1.0], dtype=jnp.float32)
    st_hi, _ = agsdr_transform(alpha_min=0.8, alpha_max=1.0).init(p)
    assert st_hi.alpha_adaptive == 0.8
    st_lo, _ = agsdr_transform(alpha_min=0.0, alpha_max=0.3).init(p)
    assert st_lo.alpha_adaptive == 0.3


# --- M6: best_loss retains float64 precision even when x64 is disabled ---


@pytest.mark.parametrize("factory", [sdr_transform, gsdr_transform, agsdr_transform])
def test_transforms_best_loss_preserves_float64_precision(factory):
    with _x64_mode(False):
        tx = factory(stochastic_scale=0.0)
        p = jnp.array([1.0], dtype=jnp.float32)
        g = jnp.array([0.1], dtype=jnp.float32)
        key = jax.random.PRNGKey(0)
        exact_loss = 1.0 + 1e-10
        st = tx.init(p)
        _, st1 = tx.update(g, st, params=p, key=key, loss=exact_loss)
        assert isinstance(st1[0].best_loss, float)
        assert st1[0].best_loss == exact_loss


# --- M7: non-array / empty leaves and hyperparam validation in sdr/gsdr/agsdr ---


@pytest.mark.parametrize("factory", [sdr_transform, gsdr_transform, agsdr_transform])
def test_transforms_handle_nonarray_and_empty_leaves_on_reset(factory):
    kwargs = {"inner_optimizer": _passthrough_inner(0.1), "stochastic_scale": 0.0}
    if factory is sdr_transform:
        kwargs["checkpoint_n_steps"] = 2
    else:
        kwargs["deselection_threshold"] = 2
    tx = factory(**kwargs)
    ptree = {
        "w": jnp.array([1.0, 2.0], dtype=jnp.float32),
        "empty": jnp.zeros((0,), dtype=jnp.float32),
        "tag": "meta",
    }
    gtree = {
        "w": jnp.array([0.1, -0.2], dtype=jnp.float32),
        "empty": jnp.zeros((0,), dtype=jnp.float32),
        "tag": "meta",
    }
    key = jax.random.PRNGKey(0)
    st = tx.init(ptree)
    _, st1 = tx.update(gtree, st, params=ptree, key=key, loss=1.0)
    upd2, st2 = tx.update(gtree, st1, params=ptree, key=key, loss=2.0)
    upd3, st3 = tx.update(gtree, st2, params=ptree, key=key, loss=3.0)
    assert upd2["tag"] == "meta"
    assert upd3["tag"] == "meta"
    assert math.isfinite(st3[0].var_sup_ema)
    assert math.isfinite(st3[0].var_unsup_ema)
    assert bool(jnp.all(jnp.isfinite(upd3["w"])))


@pytest.mark.parametrize(
    ("factory", "kwargs"),
    [
        (sdr_transform, {"checkpoint_n_steps": 0}),
        (sdr_transform, {"checkpoint_n_steps": True}),
        (sdr_transform, {"checkpoint_n_steps": 1.5}),
        (sdr_transform, {"stochastic_scale": -0.1}),
        (sdr_transform, {"stochastic_scale": float("nan")}),
        (gsdr_transform, {"deselection_threshold": 0}),
        (gsdr_transform, {"deselection_threshold": True}),
        (gsdr_transform, {"deselection_threshold": 2.5}),
        (gsdr_transform, {"stochastic_scale": -0.1}),
        (gsdr_transform, {"stochastic_scale": float("inf")}),
    ],
)
def test_sdr_gsdr_transform_reject_invalid_hyperparams(factory, kwargs):
    with pytest.raises(ValueError):
        factory(**kwargs)


# --- M8: mcdp_factors input validation and non-finite v_traces handling ---


def test_mcdp_factors_rejects_bad_indices_and_shift():
    v = np.random.default_rng(0).standard_normal((20, 4)).astype(np.float32)
    with pytest.raises(ValueError):
        mcdp_factors(v, np.asarray([[0, 1]]), np.asarray([[1, 2]]), 2)
    with pytest.raises(ValueError):
        mcdp_factors(v, np.asarray(0), np.asarray(1), 2)
    with pytest.raises(ValueError):
        mcdp_factors(v, np.asarray([0.0, 1.0]), np.asarray([1.0, 2.0]), 2)
    with pytest.raises(ValueError):
        mcdp_factors(v, np.asarray([True, False]), np.asarray([False, True]), 2)
    with pytest.raises(ValueError):
        mcdp_factors(v, np.asarray([0, 1]), np.asarray([1, 2]), True)
    with pytest.raises(ValueError):
        mcdp_factors(v, np.asarray([0, 1]), np.asarray([1, 2]), 2.5)
    with pytest.raises(ValueError):
        mcdp_factors(v, np.asarray([0, 1]), np.asarray([1, 2]), float("nan"))
    with pytest.raises(ValueError):
        mcdp_factors(v, np.asarray([0, 1]), np.asarray([1, 2]), np.bool_(True))


def test_mcdp_factors_overflow_float32_traces_ad_safe():
    rng = np.random.default_rng(13)
    v = rng.standard_normal((30, 4)).astype(np.float32)
    v[:, 3] *= np.float32(1e25)
    pre = np.asarray([0, 1, 0])
    post = np.asarray([1, 2, 3])
    z = np.asarray(mcdp_factors(v, pre, post, 3))
    assert np.all(np.isfinite(z))
    assert z[2] == pytest.approx(1.0)
    g = jax.grad(lambda x: jnp.sum(mcdp_factors(x, pre, post, 3)))(jnp.asarray(v))
    assert np.all(np.isfinite(np.asarray(g)))


def test_mcdp_factors_masks_nonfinite_v_traces_without_poisoning():
    rng = np.random.default_rng(5)
    v = rng.standard_normal((30, 4)).astype(np.float32)
    v[5, 3] = float("nan")
    v[10, 3] = float("inf")

    # Finite edges (0->1, 1->2) must match the result computed without edge 0->3.
    z_clean = np.asarray(mcdp_factors(v, np.asarray([0, 1]), np.asarray([1, 2]), 3))
    z_with_bad = np.asarray(mcdp_factors(v, np.asarray([0, 1, 0]), np.asarray([1, 2, 3]), 3))
    assert np.all(np.isfinite(z_with_bad))
    assert z_with_bad[2] == pytest.approx(1.0)
    np.testing.assert_allclose(z_with_bad[:2], z_clean, rtol=1e-5, atol=1e-6)

    # Smoothing must also stay finite when an edge is non-finite.
    z_smooth = np.asarray(
        mcdp_factors(v, np.asarray([0, 1, 0]), np.asarray([1, 2, 3]), 3, smooth_k=1)
    )
    assert np.all(np.isfinite(z_smooth))
    assert z_smooth[2] == pytest.approx(1.0)

    # AD gradient wrt v stays finite on non-finite edge positions.
    g = jax.grad(
        lambda x: jnp.sum(mcdp_factors(x, np.asarray([0, 1, 0]), np.asarray([1, 2, 3]), 3))
    )(jnp.asarray(v))
    assert np.all(np.isfinite(np.asarray(g)))


# --- Additional gsdr.py guards, tracer safety, and numerical edges ---


_BAD_FLOAT_SCALARS = [
    True,
    np.bool_(True),
    np.array(True),
    jnp.bool_(True),
    "12",
    b"12",
    bytearray(b"12"),
    1 + 2j,
    10**400,
    float("nan"),
    float("inf"),
]


@pytest.mark.parametrize(
    "param",
    [
        "a_init",
        "deselection_threshold",
        "lambda_d",
        "stochastic_scale",
        "a_step",
        "w_max",
        "lambda_tau",
    ],
)
@pytest.mark.parametrize("bad", _BAD_FLOAT_SCALARS + [None])
def test_gsdr_mcdp_rejects_bad_scalar_hyperparams(param, bad):
    if param == "w_max" and bad is None:
        assert gsdr_mcdp_transform(w_max=None) is not None
        return
    with pytest.raises(ValueError):
        gsdr_mcdp_transform(**{param: bad})


@pytest.mark.parametrize(
    "bad",
    [
        True,
        np.bool_(True),
        np.array(True),
        jnp.bool_(True),
        "2",
        b"12",
        bytearray(b"12"),
        1 + 2j,
        float("nan"),
        float("inf"),
        0,
        -1,
        1.5,
        None,
    ],
)
def test_gsdr_mcdp_rejects_bad_checkpoint_n(bad):
    with pytest.raises(ValueError):
        gsdr_mcdp_transform(checkpoint_n=bad)


def test_mcdp_factors_rejects_zero_cells_oob_indices_and_bad_v_dtype():
    v = np.random.default_rng(0).standard_normal((20, 4)).astype(np.float32)
    with pytest.raises(ValueError):
        mcdp_factors(np.zeros((20, 0), dtype=np.float32), np.asarray([0]), np.asarray([0]), 2)
    with pytest.raises(ValueError):
        mcdp_factors(np.zeros((2, 20, 0), dtype=np.float32), np.asarray([0]), np.asarray([0]), 2)
    with pytest.raises(ValueError):
        mcdp_factors(v, np.asarray([-1, 0]), np.asarray([1, 2]), 2)
    with pytest.raises(ValueError):
        mcdp_factors(v, np.asarray([0, 1]), np.asarray([1, 4]), 2)
    with pytest.raises(ValueError):
        mcdp_factors(v.astype(np.complex64), np.asarray([0, 1]), np.asarray([1, 2]), 2)
    with pytest.raises(ValueError):
        mcdp_factors(v > 0.0, np.asarray([0, 1]), np.asarray([1, 2]), 2)

    # Traced indices skip concrete host bounds checks under jit.
    fn = jax.jit(lambda x, pre, post: mcdp_factors(x, pre, post, 2))
    out = fn(jnp.asarray(v), jnp.asarray([0, 1]), jnp.asarray([1, 2]))
    assert bool(jnp.all(jnp.isfinite(out)))


@pytest.mark.parametrize(
    "bad",
    [
        True,
        np.bool_(True),
        np.array(True),
        jnp.bool_(True),
        "2",
        b"12",
        bytearray(b"12"),
        1 + 2j,
        float("nan"),
        float("inf"),
        0,
        -1,
        1.5,
    ],
)
def test_mcdp_factors_rejects_bad_smooth_k(bad):
    v = np.random.default_rng(0).standard_normal((20, 4)).astype(np.float32)
    with pytest.raises(ValueError, match="smooth_k"):
        mcdp_factors(v, np.asarray([0, 1]), np.asarray([1, 2]), 2, smooth_k=bad)


def test_mcdp_factors_float16_smooth_all_invalid_has_finite_grad():
    # All-constant traces force den_c == 0.0 during smoothing; float16(1e-12) == 0.0
    # would cause 0/0 NaN reverse-mode gradients without a dtype-safe floor.
    v = jnp.full((20, 3), 2.0, dtype=jnp.float16)
    pre = jnp.asarray([0, 1])
    post = jnp.asarray([1, 2])
    out = mcdp_factors(v, pre, post, 2, smooth_k=1)
    assert bool(jnp.all(jnp.isfinite(out)))
    np.testing.assert_allclose(np.asarray(out), np.ones(2, dtype=np.float16))
    g = jax.grad(lambda x: jnp.sum(mcdp_factors(x, pre, post, 2, smooth_k=1)))(v)
    assert bool(jnp.all(jnp.isfinite(g)))


@pytest.mark.parametrize("bad_eta", _BAD_FLOAT_SCALARS + [-0.1, None])
def test_step_gsdr_transform_rejects_bad_eta(bad_eta):
    u = jnp.array([1.0, 2.0], dtype=jnp.float32)
    g = jnp.array([0.5, -0.5], dtype=jnp.float32)
    with pytest.raises(ValueError):
        step_gsdr_transform(u, g, None, {"eta": bad_eta})


def test_step_gsdr_transform_checks_shape_dtype_and_allows_traced_eta():
    u = jnp.array([1.0, 2.0], dtype=jnp.float32)
    g = jnp.array([0.5, -0.5], dtype=jnp.float32)
    with pytest.raises(ValueError):
        step_gsdr_transform(u, g[:1], None, {"eta": 0.1})
    with pytest.raises(ValueError):
        step_gsdr_transform(jnp.array([1, 2], dtype=jnp.int32), jnp.array([1, 1], dtype=jnp.int32), None, {"eta": 0.1})
    with pytest.raises(ValueError):
        step_gsdr_transform(jnp.array([True, False]), jnp.array([True, False]), None, {"eta": 0.1})
    with pytest.raises(ValueError):
        step_gsdr_transform(jnp.array([1 + 0j, 2 + 0j]), jnp.array([1 + 0j, 1 + 0j]), None, {"eta": 0.1})

    fn = jax.jit(lambda u_, g_, eta_: step_gsdr_transform(u_, g_, None, {"eta": eta_})[0])
    out = fn(u, g, jnp.asarray(0.2, dtype=jnp.float32))
    np.testing.assert_allclose(np.asarray(out), np.asarray(u - 0.2 * g))


def test_gsdr_mcdp_none_preserves_nonarray_leaves():
    tx = gsdr_mcdp_transform(inner_optimizer=_passthrough_inner(0.1))
    ptree = {"w": jnp.array([1.0, 2.0], dtype=jnp.float32), "tag": "meta"}
    gtree = {"w": jnp.array([0.1, 0.2], dtype=jnp.float32), "tag": "meta"}
    st = tx.init(ptree)
    upd, st2 = tx.update(gtree, st, params=ptree, loss=1.0, key=jax.random.PRNGKey(0), mcdp=None)
    assert upd["tag"] == "meta"
    np.testing.assert_array_equal(np.asarray(upd["w"]), np.zeros(2, dtype=np.float32))
    assert st2[0].step == st[0].step


@pytest.mark.parametrize("a_rule", ["legacy", "authors"])
@pytest.mark.parametrize("bad_loss", [float("nan"), float("inf")])
def test_gsdr_mcdp_nonfinite_loss_does_not_advance_or_accept_a(a_rule, bad_loss):
    tx = gsdr_mcdp_transform(a_rule=a_rule, a_init=0.4, a_dynamic=True, a_step=0.2)
    p = jnp.array([1.0, 2.0], dtype=jnp.float32)
    g = jnp.zeros(2, dtype=jnp.float32)
    key = jax.random.PRNGKey(7)
    _, s1 = tx.update(g, tx.init(p), params=p, loss=5.0, key=key, mcdp=jnp.ones(2))
    _, s2 = tx.update(
        g, s1, params=p, loss=bad_loss, key=jax.random.fold_in(key, 1), mcdp=jnp.ones(2)
    )
    assert s2[0].a == s1[0].a
    if a_rule == "legacy":
        assert s2[0].a_proposed == s1[0].a_proposed
    else:
        assert s2[0].a_proposed == s1[0].a
    assert s2[0].reset_counter == s1[0].reset_counter + 1


def test_gsdr_mcdp_authors_lambda_expm1_accuracy_and_overflow_guard():
    p = jnp.array([1.0, 2.0], dtype=jnp.float32)
    zero = jnp.zeros(2, dtype=jnp.float32)
    ones = jnp.ones(2, dtype=jnp.float32)
    key = jax.random.PRNGKey(11)

    tx_ref = gsdr_mcdp_transform(a_init=1.0, a_dynamic=False)
    delta = np.asarray(
        tx_ref.update(zero, tx_ref.init(p), params=p, loss=5.0, key=key, mcdp=ones)[0]
    )

    tau = 1e16
    tx = gsdr_mcdp_transform(
        a_init=1.0, a_dynamic=False, lambda_schedule="authors", lambda_tau=tau
    )
    _, s1 = tx.update(zero, tx.init(p), params=p, loss=5.0, key=key, mcdp=ones)
    upd, _ = tx.update(zero, s1, params=p, loss=6.0, key=key, mcdp=ones)
    want = 1.0 * (-math.expm1(-1.0 / tau)) * delta
    np.testing.assert_allclose(np.asarray(upd), want, rtol=1e-5)
    assert bool(np.any(np.asarray(upd) != 0.0))

    tx_ov = gsdr_mcdp_transform(
        a_init=1.0, a_dynamic=False, lambda_schedule="authors", lambda_d=1e308, lambda_tau=1.0
    )
    _, s1_ov = tx_ov.update(zero, tx_ov.init(p), params=p, loss=5.0, key=key, mcdp=ones)
    _, s2_ov = tx_ov.update(zero, s1_ov, params=p, loss=6.0, key=key, mcdp=ones)
    with pytest.raises(ValueError, match="overflow"):
        tx_ov.update(zero, s2_ov, params=p, loss=6.0, key=key, mcdp=ones)


def test_gsdr_mcdp_best_loss_times_thresh_overflow_safe_and_zero_stochastic_scale():
    p = jnp.array([1.0, 2.0], dtype=jnp.float32)
    zero = jnp.zeros(2, dtype=jnp.float32)
    key = jax.random.PRNGKey(3)

    tx = gsdr_mcdp_transform(deselection_threshold=3.0, checkpoint_n=5)
    _, s1 = tx.update(zero, tx.init(p), params=p, loss=1e308, key=key, mcdp=jnp.ones(2))
    _, s2 = tx.update(
        zero, s1, params=p, loss=1.5e308, key=jax.random.fold_in(key, 1), mcdp=jnp.ones(2)
    )
    assert s2[0].reset_counter == 0
    _, s3 = tx.update(
        zero, s2, params=p, loss=float("inf"), key=jax.random.fold_in(key, 2), mcdp=jnp.ones(2)
    )
    assert s3[0].reset_counter == 1

    tx_zero = gsdr_mcdp_transform(a_init=1.0, a_dynamic=False, stochastic_scale=0.0)
    upd_z, _ = tx_zero.update(
        zero,
        tx_zero.init(p),
        params=p,
        loss=1.0,
        key=key,
        mcdp=jnp.array([float("inf"), float("nan")], dtype=jnp.float32),
    )
    assert bool(jnp.all(jnp.isfinite(upd_z)))
    np.testing.assert_array_equal(np.asarray(upd_z), np.zeros(2, dtype=np.float32))


# --- transforms.py scalar-guard matrix, overflow, EMA, loss, reset, defaults ---


_TRANSFORM_BAD_FLOAT_SCALARS = [
    True,
    False,
    np.bool_(True),
    np.array(True),
    jnp.bool_(True),
    [1.0, True],
    np.array([1.0, 2.0]),
    "12",
    b"12",
    bytearray(b"12"),
    np.array("12", dtype=np.str_),
    np.array(b"12", dtype=np.bytes_),
    np.array(1.0, dtype=np.object_),
    1 + 2j,
    10**400,
    float("nan"),
    float("inf"),
    None,
]

_TRANSFORM_BAD_POS_INTS = [
    True,
    False,
    np.bool_(True),
    np.array(True),
    jnp.bool_(True),
    [1.0, True],
    np.array([1, 2]),
    1.0,
    2.5,
    "2",
    b"12",
    bytearray(b"12"),
    np.array("2", dtype=np.str_),
    np.array(b"2", dtype=np.bytes_),
    np.array(2, dtype=np.object_),
    1 + 2j,
    float("nan"),
    float("inf"),
    0,
    -1,
    None,
]


@pytest.mark.parametrize(
    ("factory", "param"),
    [
        (sdr_transform, "stochastic_scale"),
        (gsdr_transform, "stochastic_scale"),
        (agsdr_transform, "stochastic_scale"),
        (agsdr_transform, "global_scale"),
        (agsdr_transform, "epsilon"),
        (agsdr_transform, "alpha_min"),
        (agsdr_transform, "alpha_max"),
    ],
)
@pytest.mark.parametrize("bad", _TRANSFORM_BAD_FLOAT_SCALARS)
def test_transforms_reject_bad_float_scalar_matrix(factory, param, bad):
    with pytest.raises(ValueError):
        factory(**{param: bad})


@pytest.mark.parametrize(
    ("factory", "param"),
    [
        (sdr_transform, "checkpoint_n_steps"),
        (gsdr_transform, "deselection_threshold"),
        (agsdr_transform, "deselection_threshold"),
    ],
)
@pytest.mark.parametrize("bad", _TRANSFORM_BAD_POS_INTS)
def test_transforms_reject_bad_pos_int_matrix(factory, param, bad):
    with pytest.raises(ValueError):
        factory(**{param: bad})


@pytest.mark.parametrize(
    ("factory", "kwargs"),
    [
        (sdr_transform, {"alpha_min": False}),
        (sdr_transform, {"alpha_min": np.bool_(False)}),
        (sdr_transform, {"alpha_min": jnp.bool_(False)}),
        (sdr_transform, {"alpha_min": np.array(False)}),
        (sdr_transform, {"alpha_max": True}),
        (sdr_transform, {"alpha_max": np.bool_(True)}),
        (sdr_transform, {"alpha_max": jnp.bool_(True)}),
        (sdr_transform, {"alpha_max": np.array(True)}),
        (sdr_transform, {"alpha_min": np.array([0.0, 0.0])}),
        (gsdr_transform, {"checkpoint_n_steps": 50.0}),
        (agsdr_transform, {"checkpoint_n_steps": 50.0}),
        (gsdr_transform, {"checkpoint_n_steps": np.array([50, 50])}),
        (agsdr_transform, {"checkpoint_n_steps": np.array([50, 50])}),
    ],
)
def test_transforms_unused_default_guards_reject_bool_and_non_scalar(factory, kwargs):
    with pytest.raises(ValueError):
        factory(**kwargs)


@pytest.mark.parametrize("factory", [sdr_transform, gsdr_transform, agsdr_transform])
def test_transforms_reject_bad_loss_scalar_matrix(factory):
    tx = factory(inner_optimizer=optax.sgd(0.1), stochastic_scale=0.0)
    p = jnp.array([1.0, 2.0], dtype=jnp.float32)
    g = jnp.array([0.1, -0.1], dtype=jnp.float32)
    st = tx.init(p)
    key = jax.random.PRNGKey(0)
    bad_losses = [
        True,
        np.bool_(True),
        np.array(True),
        jnp.bool_(True),
        [1.0, True],
        np.array([1.0, 2.0]),
        "12",
        b"12",
        bytearray(b"12"),
        np.array("12", dtype=np.str_),
        np.array(b"12", dtype=np.bytes_),
        np.array(1.0, dtype=np.object_),
        1 + 2j,
        10**400,
    ]
    for bad in bad_losses:
        with pytest.raises(ValueError):
            tx.update(g, st, params=p, key=key, loss=bad)


@pytest.mark.parametrize("factory", [sdr_transform, gsdr_transform, agsdr_transform])
def test_transforms_reject_traced_loss_clearly(factory):
    tx = factory(inner_optimizer=optax.sgd(0.1), stochastic_scale=0.0)
    p = jnp.array([1.0, 2.0], dtype=jnp.float32)
    g = jnp.array([0.1, -0.1], dtype=jnp.float32)
    st = tx.init(p)
    key = jax.random.PRNGKey(0)

    def fn(loss_val):
        return tx.update(g, st, params=p, key=key, loss=loss_val)

    with pytest.raises(TypeError, match="traced|concrete"):
        jax.jit(fn)(jnp.asarray(1.0, dtype=jnp.float32))


@pytest.mark.parametrize("factory", [sdr_transform, gsdr_transform])
def test_sdr_gsdr_nonfinite_update_does_not_poison_ema(factory):
    tx = factory(inner_optimizer=optax.sgd(0.1), stochastic_scale=0.1)
    p = jnp.array([1.0, 2.0], dtype=jnp.float32)
    g_ok = jnp.array([0.5, -0.5], dtype=jnp.float32)
    g_nan = jnp.array([float("nan"), 0.1], dtype=jnp.float32)
    g_inf = jnp.array([float("inf"), 0.1], dtype=jnp.float32)
    key = jax.random.PRNGKey(2)

    st = tx.init(p)
    _, st1 = tx.update(g_ok, st, params=p, key=key, loss=2.0)
    _, st2 = tx.update(g_nan, st1, params=p, key=key, loss=1.5)
    _, st3 = tx.update(g_inf, st2, params=p, key=key, loss=1.0)
    for st_bad in (st2, st3):
        assert math.isfinite(st_bad[0].var_sup_ema)
        assert math.isfinite(st_bad[0].var_unsup_ema)
        assert st_bad[0].var_sup_ema == st1[0].var_sup_ema
        assert st_bad[0].var_unsup_ema == st1[0].var_unsup_ema


def test_agsdr_huge_stochastic_scale_does_not_overflow_or_poison_ema():
    p = jnp.array([1.0, 2.0], dtype=jnp.float32)
    g = jnp.array([0.1, -0.2], dtype=jnp.float32)
    key = jax.random.PRNGKey(4)
    tx = agsdr_transform(inner_optimizer=optax.sgd(0.1), stochastic_scale=1e200)
    st = tx.init(p)
    _, st1 = tx.update(g, st, params=p, key=key, loss=1.0)
    assert math.isfinite(st1[0].var_sup_ema)
    assert math.isfinite(st1[0].var_unsup_ema)
    assert math.isfinite(st1[0].alpha_adaptive)


@pytest.mark.parametrize("factory", [sdr_transform, gsdr_transform, agsdr_transform])
def test_transforms_float16_and_float32_scale_overflow_no_nan(factory):
    key = jax.random.PRNGKey(5)
    # float16: 1e5 overflows float16 directly, but 1e5 * 0.0 must be 0.0 (no NaN)
    # and 1e5 * 1e-4 must stay accurate when representable in float16.
    p16 = jnp.array([1.0, 2.0], dtype=jnp.float16)
    g16 = jnp.array([0.0, 0.0], dtype=jnp.float16)
    tx16 = factory(inner_optimizer=optax.sgd(0.1), stochastic_scale=1e5)
    upd16, st16 = tx16.update(g16, tx16.init(p16), params=p16, key=key, loss=1.0)
    assert not bool(jnp.any(jnp.isnan(upd16)))
    assert math.isfinite(st16[0].var_sup_ema)
    assert math.isfinite(st16[0].var_unsup_ema)

    # float32: 1e50 overflows float32; must not produce NaN.
    p32 = jnp.array([1.0, 2.0], dtype=jnp.float32)
    g32 = jnp.array([0.0, 0.0], dtype=jnp.float32)
    tx32 = factory(inner_optimizer=optax.sgd(0.1), stochastic_scale=1e50)
    upd32, st32 = tx32.update(g32, tx32.init(p32), params=p32, key=key, loss=1.0)
    assert not bool(jnp.any(jnp.isnan(upd32)))
    assert math.isfinite(st32[0].var_sup_ema)
    assert math.isfinite(st32[0].var_unsup_ema)


def test_agsdr_global_scale_overflow_with_zero_total_no_nan():
    key = jax.random.PRNGKey(6)
    for dtype, bad_scale in ((jnp.float16, 1e5), (jnp.float32, 1e50)):
        p = jnp.array([1.0, 2.0], dtype=dtype)
        g = jnp.array([0.0, 0.0], dtype=dtype)
        tx = agsdr_transform(
            inner_optimizer=optax.sgd(0.1), stochastic_scale=0.0, global_scale=bad_scale
        )
        upd, st = tx.update(g, tx.init(p), params=p, key=key, loss=1.0)
        assert bool(jnp.all(upd == 0.0))
        assert math.isfinite(st[0].var_sup_ema)
        assert math.isfinite(st[0].var_unsup_ema)


def test_transforms_safe_scale_leaf_preserves_float16_representable_product():
    from jaxfne.optim.transforms import _safe_scale_leaf

    x = jnp.array([0.0, 1e-4], dtype=jnp.float16)
    out = _safe_scale_leaf(1e5, x)
    assert out.dtype == jnp.float16
    assert bool(jnp.all(jnp.isfinite(out)))
    assert float(out[0]) == 0.0
    np.testing.assert_allclose(np.asarray(out[1], dtype=np.float32), 10.0, rtol=1e-2)


@pytest.mark.parametrize("factory", [sdr_transform, gsdr_transform])
def test_sdr_gsdr_nonfloat_leaves_ignored_by_scale_and_ema(factory):
    class _FloatOnlyInner:
        @staticmethod
        def init(params):
            return None

        @staticmethod
        def update(grads, state, params=None):
            upd = jax.tree_util.tree_map(
                lambda g: -0.1 * g
                if (hasattr(g, "dtype") and jnp.issubdtype(g.dtype, jnp.floating))
                else g,
                grads,
            )
            return upd, state

    tx = factory(
        inner_optimizer=_FloatOnlyInner(),
        stochastic_scale=1e50,
    )
    ptree = {
        "w": jnp.array([1.0, 2.0], dtype=jnp.float32),
        "idx": jnp.array([1, 2], dtype=jnp.int32),
        "mask": jnp.array([True, False]),
        "tag": "meta",
    }
    gtree = {
        "w": jnp.array([0.0, 0.0], dtype=jnp.float32),
        "idx": jnp.array([3, 4], dtype=jnp.int32),
        "mask": jnp.array([True, True]),
        "tag": "meta",
    }
    st = tx.init(ptree)
    upd, st1 = tx.update(gtree, st, params=ptree, key=jax.random.PRNGKey(0), loss=1.0)
    assert upd["tag"] == "meta"
    assert upd["idx"].dtype == jnp.int32
    assert upd["mask"].dtype == jnp.bool_
    np.testing.assert_array_equal(np.asarray(upd["idx"]), np.asarray(gtree["idx"]))
    np.testing.assert_array_equal(np.asarray(upd["mask"]), np.asarray(gtree["mask"]))
    assert math.isfinite(st1[0].var_sup_ema)
    assert math.isfinite(st1[0].var_unsup_ema)

    # With only non-floating leaves, var_unsup_ema must stay 0.0 (not polluted by int/bool).
    p_nonf = {
        "idx": jnp.array([10, 20], dtype=jnp.int32),
        "mask": jnp.array([True, False]),
    }
    g_nonf = {
        "idx": jnp.array([10, 20], dtype=jnp.int32),
        "mask": jnp.array([True, False]),
    }
    st_nonf = tx.init(p_nonf)
    _, st_nonf1 = tx.update(g_nonf, st_nonf, params=p_nonf, key=jax.random.PRNGKey(0), loss=1.0)
    assert st_nonf1[0].var_sup_ema == 0.0
    assert st_nonf1[0].var_unsup_ema == 0.0


def test_safe_scale_leaf_reverse_ad_zero_times_overflow_scale_is_finite_zero():
    from jaxfne.optim.transforms import _safe_scale_leaf

    grad_val = jax.grad(lambda z: _safe_scale_leaf(1e50, z))(jnp.asarray(0.0, dtype=jnp.float32))
    assert bool(jnp.isfinite(grad_val))
    assert float(grad_val) == 0.0

    # Array case mixing 0.0 and non-zero (only check derivative wrt the zero entry stays 0.0).
    grad_arr = jax.grad(lambda z: jnp.sum(_safe_scale_leaf(1e50, z)))(
        jnp.asarray([0.0, 0.0], dtype=jnp.float32)
    )
    assert bool(jnp.all(jnp.isfinite(grad_arr)))
    np.testing.assert_array_equal(np.asarray(grad_arr), np.zeros(2, dtype=np.float32))



@pytest.mark.parametrize("factory", [sdr_transform, gsdr_transform, agsdr_transform])
def test_transforms_reset_does_not_double_numeric_python_scalar_leaf(factory):
    kwargs = {"inner_optimizer": _passthrough_inner(0.1), "stochastic_scale": 0.0}
    if factory is sdr_transform:
        kwargs["checkpoint_n_steps"] = 2
    else:
        kwargs["deselection_threshold"] = 2
    tx = factory(**kwargs)
    ptree = {
        "w": jnp.array([1.0, 2.0], dtype=jnp.float32),
        "scalar": 3.0,
        "tag": "meta",
    }
    gtree = {
        "w": jnp.array([0.1, -0.2], dtype=jnp.float32),
        "scalar": 0.5,
        "tag": "meta",
    }
    key = jax.random.PRNGKey(0)
    st = tx.init(ptree)
    _, st1 = tx.update(gtree, st, params=ptree, key=key, loss=1.0)
    _, st2 = tx.update(gtree, st1, params=ptree, key=key, loss=2.0)
    upd3, _ = tx.update(gtree, st2, params=ptree, key=key, loss=3.0)
    assert upd3["tag"] == "meta"
    assert upd3["scalar"] == 0.0

