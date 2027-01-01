"""Regression tests for PK/PD and Hill occupancy numerical and validation guards."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne.hdp_rules_pkpd  # noqa: F401  (registers pkpd_modulation)
from jaxfne.hdp_rule import (
    HDPRuleContext,
    apply_registered_rule_update,
    check_hdp_rule_params,
    get_hdp_rule,
)
from jaxfne.multiscale.pkpd import (
    CompartmentPKParams,
    hill_occupancy,
    step_compartment_pk,
    validate_pk_params,
)


def _pkpd_ctx(
    *,
    rule_params: dict,
    aux: jax.Array | None = None,
    w: jax.Array | None = None,
    exc_mask: jax.Array | None = None,
    dt_ms: float = 50.0,
) -> HDPRuleContext:
    desc, _ = get_hdp_rule("pkpd_modulation")
    if w is None:
        w = jnp.array([-1.0], dtype=jnp.float32)
    n_e = int(w.shape[0])
    if exc_mask is None:
        exc_mask = jnp.zeros((n_e,), dtype=bool)
    if aux is None:
        aux = jnp.zeros((len(desc.aux_coords),), dtype=jnp.float32)
    zero_n = jnp.zeros((1,), dtype=jnp.float32)
    return HDPRuleContext(
        H=zero_n,
        aux=aux,
        v=zero_n,
        u=zero_n,
        spikes=zero_n,
        prev_spikes=zero_n,
        syn_state=zero_n,
        w=w,
        pre=jnp.zeros((n_e,), dtype=jnp.int32),
        post=jnp.zeros((n_e,), dtype=jnp.int32),
        exc_mask=exc_mask,
        dt=jnp.asarray(dt_ms, dtype=jnp.float32),
        n_neurons=1,
        rule_params=rule_params,
        key=jax.random.PRNGKey(0),
        dt_ms=dt_ms,
    )


def test_hill_occupancy_log_odds_overflow_and_underflow_float32() -> None:
    """Extreme c_e^n / ec50^n stay finite and exact in float32 via log-odds sigmoid."""
    for grad_mode, c_eps in (("exact", 0.0), ("surrogate_zero", 0.0)):
        hi = hill_occupancy(
            jnp.asarray(100.0, dtype=jnp.float32),
            jnp.asarray(1.0, dtype=jnp.float32),
            jnp.asarray(20.0, dtype=jnp.float32),
            grad_mode=grad_mode,
            c_eps=c_eps,
        )
        assert math.isfinite(float(hi))
        assert abs(float(hi) - 1.0) < 1e-6

        mid = hill_occupancy(
            jnp.asarray(1e-5, dtype=jnp.float32),
            jnp.asarray(1e-5, dtype=jnp.float32),
            jnp.asarray(10.0, dtype=jnp.float32),
            grad_mode=grad_mode,
            c_eps=c_eps,
        )
        assert math.isfinite(float(mid))
        assert abs(float(mid) - 0.5) < 1e-6

        # Forward-mode JVP at large c^n must stay finite without squaring overflowing denom.
        y, y_dot = jax.jvp(
            lambda c, ec, n, em: hill_occupancy(c, ec, n, em, grad_mode=grad_mode, c_eps=c_eps),
            (
                jnp.asarray(100.0, dtype=jnp.float32),
                jnp.asarray(1.0, dtype=jnp.float32),
                jnp.asarray(20.0, dtype=jnp.float32),
                jnp.asarray(1.0, dtype=jnp.float32),
            ),
            (
                jnp.asarray(1.0, dtype=jnp.float32),
                jnp.asarray(1.0, dtype=jnp.float32),
                jnp.asarray(1.0, dtype=jnp.float32),
                jnp.asarray(1.0, dtype=jnp.float32),
            ),
        )
        assert math.isfinite(float(y)) and abs(float(y) - 1.0) < 1e-6
        assert math.isfinite(float(y_dot))

        # Reverse-mode grad at small equal c == ec with high n stays finite and matches analytic slope.
        gc, gec, gn = jax.grad(
            lambda c, ec, n: hill_occupancy(c, ec, n, 1.0, grad_mode=grad_mode, c_eps=c_eps),
            argnums=(0, 1, 2),
        )(
            jnp.asarray(1e-5, dtype=jnp.float32),
            jnp.asarray(1e-5, dtype=jnp.float32),
            jnp.asarray(10.0, dtype=jnp.float32),
        )
        assert math.isfinite(float(gc)) and math.isfinite(float(gec)) and math.isfinite(float(gn))
        assert math.isclose(float(gc), 2.5e5, rel_tol=1e-4)
        assert math.isclose(float(gec), -2.5e5, rel_tol=1e-4)
        assert abs(float(gn)) < 1e-4

    # Regularized mode stays finite under the same extreme exponent regime.
    reg_hi, reg_hi_dot = jax.jvp(
        lambda c: hill_occupancy(c, 1.0, 20.0, grad_mode="regularized", c_eps=1e-4),
        (jnp.asarray(100.0, dtype=jnp.float32),),
        (jnp.asarray(1.0, dtype=jnp.float32),),
    )
    assert math.isfinite(float(reg_hi)) and abs(float(reg_hi) - 1.0) < 1e-6
    assert math.isfinite(float(reg_hi_dot))


@pytest.mark.parametrize("bad_ec50", [0.0, -1.0, float("nan"), float("inf")])
def test_hill_occupancy_rejects_invalid_ec50(bad_ec50: float) -> None:
    with pytest.raises(ValueError, match="ec50"):
        hill_occupancy(jnp.asarray(1.0, dtype=jnp.float32), bad_ec50, 1.0)


@pytest.mark.parametrize("bad_n", [0.0, -1.0, float("nan"), float("inf")])
def test_hill_occupancy_rejects_invalid_hill_n(bad_n: float) -> None:
    with pytest.raises(ValueError, match="hill_n"):
        hill_occupancy(jnp.asarray(1.0, dtype=jnp.float32), 1.0, bad_n)


def test_hill_occupancy_validation_is_jit_tracer_safe() -> None:
    fn = jax.jit(lambda c, ec, n: hill_occupancy(c, ec, n))
    val = fn(
        jnp.asarray(2.0, dtype=jnp.float32),
        jnp.asarray(2.0, dtype=jnp.float32),
        jnp.asarray(2.0, dtype=jnp.float32),
    )
    assert abs(float(val) - 0.5) < 1e-6
    # Concrete tracers under grad/jvp still reject invalid ec50 / hill_n.
    with pytest.raises(ValueError, match="ec50"):
        jax.grad(lambda ec: hill_occupancy(jnp.asarray(1.0, dtype=jnp.float32), ec, 1.0))(
            jnp.asarray(-1.0, dtype=jnp.float32)
        )
    with pytest.raises(ValueError, match="hill_n"):
        jax.grad(lambda n: hill_occupancy(jnp.asarray(1.0, dtype=jnp.float32), 1.0, n))(
            jnp.asarray(0.0, dtype=jnp.float32)
        )


def test_pkpd_rule_validates_pk_params_and_min_w_scale() -> None:
    desc, rule_fn = get_hdp_rule("pkpd_modulation")
    base = dict(desc.default_params)

    for bad_scale in (0.0, -1e-4, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="min_w_scale"):
            rule_fn(_pkpd_ctx(rule_params={**base, "min_w_scale": bad_scale}))

    # Bad PK parameters are rejected inside _step (including non-finite rate matrix & negative volume).
    with pytest.raises(ValueError, match="rate_matrix_per_s"):
        rule_fn(
            _pkpd_ctx(
                rule_params={
                    **base,
                    "rate_matrix_per_s": [[float("nan")]],
                    "volumes_L": [1.0],
                }
            )
        )
    with pytest.raises(ValueError, match="volumes_L"):
        rule_fn(
            _pkpd_ctx(
                rule_params={
                    **base,
                    "rate_matrix_per_s": [[-0.5]],
                    "volumes_L": [-1.0],
                }
            )
        )
    with pytest.raises(ValueError, match="k_e0_per_s"):
        rule_fn(_pkpd_ctx(rule_params={**base, "k_e0_per_s": -0.1}))

    # Fixed invalid PK params still fail inside jax.jit; traced valid params pass.
    with pytest.raises(ValueError, match="volumes_L"):
        jax.jit(
            lambda inf: rule_fn(
                _pkpd_ctx(
                    rule_params={
                        **base,
                        "infusion_rate": inf,
                        "rate_matrix_per_s": [[-0.5]],
                        "volumes_L": [0.0],
                    }
                )
            ).j_aux
        )(jnp.asarray(1.0, dtype=jnp.float32))

    # Traced min_w_scale inside jax.jit must not raise ConcretizationTypeError.
    j_aux = jax.jit(
        lambda ms: rule_fn(_pkpd_ctx(rule_params={**base, "min_w_scale": ms})).j_aux
    )(jnp.asarray(1e-4, dtype=jnp.float32))
    assert bool(jnp.all(jnp.isfinite(j_aux)))


def test_pkpd_rule_supports_1_2_3_compartments_and_rejects_gt3() -> None:
    desc, rule_fn = get_hdp_rule("pkpd_modulation")
    base = dict(desc.default_params)
    cases = [
        ([[-0.5]], [2.0]),
        ([[-0.5, 0.1], [0.2, -0.3]], [2.0, 3.0]),
        ([[-0.5, 0.1, 0.0], [0.2, -0.3, 0.05], [0.0, 0.1, -0.2]], [2.0, 3.0, 4.0]),
    ]
    for rate_mat, vols in cases:
        params = {
            **base,
            "rate_matrix_per_s": rate_mat,
            "volumes_L": vols,
            "infusion_rate": 2.0,
            "k_e0_per_s": 1.0,
            "ec50": 0.5,
            "gain_w": 1.0,
        }
        upd = rule_fn(_pkpd_ctx(rule_params=params, dt_ms=50.0))
        assert bool(jnp.all(jnp.isfinite(upd.j_aux)))
        k = len(vols)
        pk_ref = CompartmentPKParams(
            rate_matrix_per_s=jnp.asarray(rate_mat, dtype=jnp.float32),
            input_scale=1.0,
            k_e0_per_s=1.0,
            volumes_L=jnp.asarray(vols, dtype=jnp.float32),
        )
        pk_next_ref, ce_ref = step_compartment_pk(
            jnp.zeros((k + 1,), dtype=jnp.float32),
            jnp.asarray(2.0, dtype=jnp.float32),
            0.05,
            pk_ref,
        )
        np.testing.assert_allclose(np.asarray(upd.j_aux[:k]), np.asarray(pk_next_ref[:k]), rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(float(upd.j_aux[3]), float(ce_ref), rtol=1e-6, atol=1e-7)
        if k < 3:
            np.testing.assert_array_equal(np.asarray(upd.j_aux[k:3]), np.zeros((3 - k,), dtype=np.float32))

    # K > 3 is rejected clearly.
    with pytest.raises(ValueError, match="1\\.\\.3"):
        rule_fn(
            _pkpd_ctx(
                rule_params={
                    **base,
                    "rate_matrix_per_s": np.eye(4, dtype=np.float32) * -0.5,
                    "volumes_L": [1.0, 1.0, 1.0, 1.0],
                }
            )
        )


def test_pkpd_rule_exposes_pk_integrator_and_exp_is_stiff_stable() -> None:
    desc, rule_fn = get_hdp_rule("pkpd_modulation")
    assert desc.default_params.get("pk_integrator") == "rk4"
    merged_exp = check_hdp_rule_params("pkpd_modulation", {"pk_integrator": "exp"})
    assert merged_exp["pk_integrator"] == "exp"

    stiff = {
        **desc.default_params,
        "rate_matrix_per_s": [[-2.0]],
        "volumes_L": [1.0],
        "k_e0_per_s": 2.0,
        "infusion_rate": 2.0,
    }
    upd_rk4 = rule_fn(_pkpd_ctx(rule_params={**stiff, "pk_integrator": "rk4"}, dt_ms=5000.0))
    upd_exp = rule_fn(_pkpd_ctx(rule_params={**stiff, "pk_integrator": "exp"}, dt_ms=5000.0))
    assert bool(jnp.all(jnp.isfinite(upd_exp.j_aux)))
    assert abs(float(upd_exp.j_aux[0]) - 1.0) < 1e-3
    assert abs(float(upd_rk4.j_aux[0]) - float(upd_exp.j_aux[0])) > 1.0

    with pytest.raises(ValueError, match="integrator"):
        rule_fn(_pkpd_ctx(rule_params={**stiff, "pk_integrator": "euler"}))


def test_pkpd_rule_no_washout_hysteresis_at_upper_and_lower_w_bounds() -> None:
    """Clipping at w_bounds must store effective scale so washout restores w_base."""
    desc, rule_fn = get_hdp_rule("pkpd_modulation")
    for w_base, gain_w in ((10.0, 10.0), (0.001, -0.99)):
        w = jnp.array([-w_base], dtype=jnp.float32)
        aux = jnp.zeros((len(desc.aux_coords),), dtype=jnp.float32)
        H = jnp.zeros((1,), dtype=jnp.float32)
        bias = jnp.zeros((1,), dtype=jnp.float32)
        exc_mask = jnp.array([False])
        load_p = {
            **desc.default_params,
            "rate_matrix_per_s": [[-1.0]],
            "volumes_L": [1.0],
            "k_e0_per_s": 5.0,
            "ec50": 0.1,
            "gain_w": gain_w,
            "infusion_rate": 50.0,
            "pk_integrator": "exp",
        }
        wash_p = {**load_p, "infusion_rate": 0.0}

        clipped = False
        for step_idx in range(40):
            p = load_p if step_idx < 10 else wash_p
            H, w, aux, bias = apply_registered_rule_update(
                descriptor=desc,
                rule_step=rule_fn,
                H=H,
                aux=aux,
                bias=bias,
                v=jnp.zeros((1,), dtype=jnp.float32),
                u=jnp.zeros((1,), dtype=jnp.float32),
                spikes=jnp.zeros((1,), dtype=jnp.float32),
                prev_spikes=jnp.zeros((1,), dtype=jnp.float32),
                syn_state=jnp.zeros((1,), dtype=jnp.float32),
                w=w,
                pre=jnp.array([0], dtype=jnp.int32),
                post=jnp.array([0], dtype=jnp.int32),
                exc_mask=exc_mask,
                dt=jnp.float32(1000.0),
                n_neurons=1,
                rule_params=p,
                key=jax.random.PRNGKey(0),
                pre_sp=None,
                rule_name="pkpd_modulation",
                dt_ms=1000.0,
            )
            mag = float(jnp.abs(w[0]))
            if step_idx < 10 and (mag >= desc.w_bounds[1] - 1e-4 or mag <= desc.w_bounds[0] + 1e-7):
                clipped = True

        assert clipped, f"Expected test fixture (w_base={w_base}, gain_w={gain_w}) to hit w_bounds"
        assert math.isclose(float(jnp.abs(w[0])), w_base, rel_tol=1e-3, abs_tol=1e-6), (
            f"Washout hysteresis corrupted w_base={w_base}: recovered {float(jnp.abs(w[0]))}"
        )


def test_hill_occupancy_rejects_bool_and_out_of_range_c_eps() -> None:
    c32 = jnp.asarray(1.0, dtype=jnp.float32)
    for bad_bool in (True, np.bool_(True), jnp.asarray(False)):
        with pytest.raises(ValueError, match="bool"):
            hill_occupancy(c32, 1.0, 1.0, 1.0, grad_mode="regularized", c_eps=bad_bool)
        with pytest.raises(ValueError, match="bool"):
            hill_occupancy(c32, 1.0, 1.0, 1.0, grad_mode="exact", c_eps=bad_bool)

    # Complex c_eps and huge ints that overflow Python float() must raise ValueError in all modes.
    for bad_eps in (1 + 2j, 10**400):
        with pytest.raises(ValueError, match="c_eps"):
            hill_occupancy(c32, 1.0, 1.0, 1.0, grad_mode="regularized", c_eps=bad_eps)
        with pytest.raises(ValueError, match="c_eps"):
            hill_occupancy(c32, 1.0, 1.0, 1.0, grad_mode="exact", c_eps=bad_eps)

    # Underflows to 0.0 in float32 (0/0 = NaN) and overflows to inf in float32 (NaN).
    for bad_eps in (1e-46, 1e40):
        with pytest.raises(ValueError, match="c_eps"):
            hill_occupancy(c32, 1.0, 1.0, 1.0, grad_mode="regularized", c_eps=bad_eps)

    ok = hill_occupancy(c32, 1.0, 1.0, 1.0, grad_mode="regularized", c_eps=1e-4)
    assert math.isfinite(float(ok))


def test_hill_occupancy_exact_jvp_cusp_sign_and_inf_concentration() -> None:
    c0 = jnp.asarray(0.0, dtype=jnp.float32)
    ec = jnp.asarray(1.0, dtype=jnp.float32)
    n_cusp = jnp.asarray(0.5, dtype=jnp.float32)

    _, neg_dot = jax.jvp(
        lambda c: hill_occupancy(c, ec, n_cusp, -2.0, grad_mode="exact"),
        (c0,),
        (jnp.asarray(1.0, dtype=jnp.float32),),
    )
    assert math.isinf(float(neg_dot)) and float(neg_dot) < 0.0

    _, zero_dot = jax.jvp(
        lambda c: hill_occupancy(c, ec, n_cusp, 0.0, grad_mode="exact"),
        (c0,),
        (jnp.asarray(1.0, dtype=jnp.float32),),
    )
    assert float(zero_dot) == 0.0

    _, pos_dot = jax.jvp(
        lambda c: hill_occupancy(c, ec, n_cusp, 2.0, grad_mode="exact"),
        (c0,),
        (jnp.asarray(1.0, dtype=jnp.float32),),
    )
    assert math.isinf(float(pos_dot)) and float(pos_dot) > 0.0

    # c_e == +inf must not produce 0.0 * inf = NaN in df/dn.
    c_inf = jnp.asarray(jnp.inf, dtype=jnp.float32)
    y_inf, dn_inf = jax.jvp(
        lambda n: hill_occupancy(c_inf, ec, n, 1.0, grad_mode="exact"),
        (jnp.asarray(2.0, dtype=jnp.float32),),
        (jnp.asarray(1.0, dtype=jnp.float32),),
    )
    assert float(y_inf) == 1.0
    assert float(dn_inf) == 0.0

    gc, gec, gn, gem = jax.grad(
        lambda c, e, n, em: hill_occupancy(c, e, n, em, grad_mode="exact"),
        argnums=(0, 1, 2, 3),
    )(c_inf, ec, jnp.asarray(2.0, dtype=jnp.float32), jnp.asarray(1.0, dtype=jnp.float32))
    assert all(math.isfinite(float(g)) for g in (gc, gec, gn, gem))
    assert float(gc) == 0.0 and float(gec) == 0.0 and float(gn) == 0.0 and float(gem) == 1.0


@pytest.mark.parametrize("integrator", ["rk4", "exp"])
def test_step_compartment_pk_promotes_int_state_and_validates_shape(integrator: str) -> None:
    pk = CompartmentPKParams(
        rate_matrix_per_s=jnp.asarray([[-0.5]], dtype=jnp.float32),
        input_scale=1.0,
        k_e0_per_s=0.8,
        volumes_L=jnp.asarray([0.5], dtype=jnp.float32),
    )
    st_int = jnp.array([0, 0], dtype=jnp.int32)
    st_flt = jnp.array([0.0, 0.0], dtype=jnp.float32)
    inf = jnp.asarray(1.5, dtype=jnp.float32)

    ns_int, ce_int = step_compartment_pk(st_int, inf, 0.1, pk, integrator=integrator)
    ns_flt, ce_flt = step_compartment_pk(st_flt, inf, 0.1, pk, integrator=integrator)
    assert jnp.issubdtype(ns_int.dtype, jnp.floating)
    assert jnp.issubdtype(ce_int.dtype, jnp.floating)
    np.testing.assert_allclose(np.asarray(ns_int), np.asarray(ns_flt), rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(float(ce_int), float(ce_flt), rtol=1e-6, atol=1e-7)

    # Short, long, and wrong-rank states must raise ValueError instead of silently clamping.
    for bad_state in (
        jnp.zeros((1,), dtype=jnp.float32),
        jnp.zeros((3,), dtype=jnp.float32),
        jnp.zeros((1, 2), dtype=jnp.float32),
    ):
        with pytest.raises(ValueError, match="state"):
            step_compartment_pk(bad_state, inf, 0.1, pk, integrator=integrator)


def test_validate_pk_params_rejects_bool_complex_and_nonscalar() -> None:
    good_A = jnp.asarray([[-0.5]], dtype=jnp.float32)
    good_V = jnp.asarray([1.0], dtype=jnp.float32)

    for bad_scalar in (
        True,
        np.bool_(False),
        jnp.asarray(True),
        1 + 2j,
        np.complex64(1 + 0j),
        jnp.asarray(1 + 0j),
        [1.0, 2.0],
        jnp.asarray([1.0]),
        10**400,
    ):
        with pytest.raises(ValueError, match="input_scale"):
            validate_pk_params(CompartmentPKParams(good_A, bad_scalar, 0.5, good_V))
        with pytest.raises(ValueError, match="k_e0_per_s"):
            validate_pk_params(CompartmentPKParams(good_A, 1.0, bad_scalar, good_V))

    for bad_A in (
        [[True]],
        [[True, 0.0], [0.0, -1.0]],
        [[1 + 2j]],
    ):
        vols = jnp.ones((len(bad_A),), dtype=jnp.float32)
        with pytest.raises(ValueError, match="rate_matrix_per_s"):
            validate_pk_params(CompartmentPKParams(bad_A, 1.0, 0.5, vols))

    for bad_V in ([True], [True, 1.0], [1 + 2j]):
        A = jnp.eye(len(bad_V), dtype=jnp.float32) * -0.5
        with pytest.raises(ValueError, match="volumes_L"):
            validate_pk_params(CompartmentPKParams(A, 1.0, 0.5, bad_V))

    # Traced bool, complex, and non-scalar parameters under jax.jit still raise ValueError.
    for bad_traced in (jnp.asarray(True), jnp.asarray(1.0 + 0j), jnp.asarray([1.0, 2.0])):
        with pytest.raises(ValueError, match="input_scale"):
            jax.jit(lambda x: validate_pk_params(CompartmentPKParams(good_A, x, 0.5, good_V)))(bad_traced)
