"""Regression guards for the registered-rule HDP edge-list kernel."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne._hdp_registrable_kernel import (
    simulate_edge_recurrent_izhikevich_hdp_registered as sim,
)
from jaxfne.emitters import EdgeList, IzhikevichParams
from jaxfne.hdp_rule import (
    HDPRuleDescriptor,
    HDPRuleUpdate,
    list_registered_hdp_rules,
    register_hdp_rule,
)

_RULE = "test_reg_kernel_guards_null"
if _RULE not in list_registered_hdp_rules():
    register_hdp_rule(
        HDPRuleDescriptor(name=_RULE, w_bounds=(0.0, 1e6)),
        lambda ctx: HDPRuleUpdate(dH=jnp.zeros_like(ctx.H)),
    )


def _make_net(delay: int = 0, n_neurons: int = 2):
    def f(x):
        return jnp.full((n_neurons,), x, dtype=jnp.float32)

    params = IzhikevichParams(
        a=f(0.02),
        b=f(0.2),
        c=f(-65.0),
        d=f(8.0),
        drive=f(0.0),
        sign=f(1.0),
        W=jnp.zeros((n_neurons, n_neurons), dtype=jnp.float32),
        v0=f(-65.0),
        u0=f(-13.0),
        source_scale=f(1.0),
        labels=tuple("E" for _ in range(n_neurons)),
        source_calibration_status="x",
    )
    edges = EdgeList(
        pre=jnp.array([0], dtype=jnp.int32),
        post=jnp.array([1], dtype=jnp.int32),
        weight=jnp.array([1.0], dtype=jnp.float32),
        receptor_index=jnp.array([0], dtype=jnp.int32),
        tau_ms=jnp.array([2.0], dtype=jnp.float32),
        source_calibration_status="x",
        delay_steps=jnp.array([delay], dtype=jnp.int32),
    )
    return params, edges


def _full_init_state(n_neurons: int = 2, n_edges: int = 1, bufsize: int = 3, offset: int = 7):
    return {
        "v": jnp.full((n_neurons,), -65.0, dtype=jnp.float32),
        "u": jnp.full((n_neurons,), -13.0, dtype=jnp.float32),
        "prev_spikes": jnp.zeros((n_neurons,), dtype=jnp.float32),
        "syn_state": jnp.zeros((n_edges,), dtype=jnp.float32),
        "H_final": jnp.ones((n_neurons,), dtype=jnp.float32),
        "w_final": jnp.ones((n_edges,), dtype=jnp.float32),
        "delay_state": jnp.zeros((bufsize, n_neurons), dtype=jnp.float32),
        "continuation_step_offset": jnp.asarray(offset, dtype=jnp.int32),
    }


@pytest.mark.parametrize("delay", [0, 2])
def test_init_state_missing_v_raises(delay):
    params, edges = _make_net(delay=delay)
    partial = {
        "H_final": jnp.full((2,), 2.0, dtype=jnp.float32),
        "w_final": jnp.full((1,), 3.0, dtype=jnp.float32),
    }
    with pytest.raises(ValueError, match="init_state missing required key 'v'"):
        sim(params, edges, 4, 0.5, jax.random.PRNGKey(0), hdp_rule=_RULE, init_state=partial)


@pytest.mark.parametrize("delay", [0, 2])
def test_zero_steps_preserves_continuation_step_offset(delay):
    params, edges = _make_net(delay=delay)
    init = _full_init_state(bufsize=delay + 1, offset=7)
    if delay == 0:
        init.pop("delay_state")
    _, _, _, diag = sim(
        params, edges, 0, 0.5, jax.random.PRNGKey(0), hdp_rule=_RULE, init_state=init
    )
    assert "continuation_step_offset" in diag
    assert int(diag["continuation_step_offset"]) == 7


@pytest.mark.parametrize("delay", [0, 2])
def test_continuation_step_offset_advances_after_nonzero_steps(delay):
    params, edges = _make_net(delay=delay)
    init = _full_init_state(bufsize=delay + 1, offset=7)
    if delay == 0:
        init.pop("delay_state")
    _, _, _, diag = sim(
        params, edges, 5, 0.5, jax.random.PRNGKey(0), hdp_rule=_RULE, init_state=init
    )
    assert "continuation_step_offset" in diag
    assert int(diag["continuation_step_offset"]) == 12


@pytest.mark.parametrize("delay", [0, 2])
def test_zero_steps_with_no_init_state_offset_is_zero(delay):
    params, edges = _make_net(delay=delay)
    _, _, _, diag = sim(params, edges, 0, 0.5, jax.random.PRNGKey(0), hdp_rule=_RULE)
    assert int(diag["continuation_step_offset"]) == 0


@pytest.mark.parametrize("bad_floor", [float("nan"), float("inf"), -float("inf")])
def test_v_floor_rejects_non_finite_concrete_scalar(bad_floor):
    params, edges = _make_net(delay=0)
    with pytest.raises(ValueError, match="v_floor must be finite"):
        sim(params, edges, 4, 0.5, jax.random.PRNGKey(0), hdp_rule=_RULE, v_floor=bad_floor)


def test_v_floor_rejects_non_finite_concrete_array():
    params, edges = _make_net(delay=2)
    bad = jnp.array([-80.0, jnp.nan], dtype=jnp.float32)
    with pytest.raises(ValueError, match="v_floor must be finite"):
        sim(params, edges, 4, 0.5, jax.random.PRNGKey(0), hdp_rule=_RULE, v_floor=bad)


def test_v_floor_accepts_traced_value_under_jit():
    params, edges = _make_net(delay=0)

    def run(vf):
        return sim(params, edges, 4, 0.5, jax.random.PRNGKey(0), hdp_rule=_RULE, v_floor=vf)[0]

    out = jax.jit(run)(jnp.asarray(-85.0, dtype=jnp.float32))
    assert out.shape == (4, 2)
    assert np.all(np.isfinite(np.asarray(out)))


@pytest.mark.parametrize("delay", [0, 2])
def test_plasticity_mask_traced_under_jit(delay):
    params, edges = _make_net(delay=delay)

    def run(mask):
        return sim(
            params, edges, 4, 0.5, jax.random.PRNGKey(0), hdp_rule=_RULE, plasticity_mask=mask
        )[0]

    out = jax.jit(run)(jnp.array([1.0], dtype=jnp.float32))
    assert out.shape == (4, 2)
    assert np.all(np.isfinite(np.asarray(out)))

    with pytest.raises(ValueError, match="plasticity_mask must have shape"):
        jax.jit(run)(jnp.array([[1.0]], dtype=jnp.float32))


@pytest.mark.parametrize("bad_mask", [jnp.ones((2, 1)), jnp.ones((3,)), jnp.asarray(1.0)])
def test_silence_mask_rejects_bad_shape(bad_mask):
    params, edges = _make_net(delay=0)
    with pytest.raises(ValueError, match="silence_mask must have shape"):
        sim(params, edges, 4, 0.5, jax.random.PRNGKey(0), hdp_rule=_RULE, silence_mask=bad_mask)


@pytest.mark.parametrize("delay", [0, 2])
def test_w_final_rejects_bad_shape(delay):
    params, edges = _make_net(delay=delay)
    init = _full_init_state(bufsize=delay + 1, offset=0)
    if delay == 0:
        init.pop("delay_state")
    init["w_final"] = jnp.ones((3,), dtype=jnp.float32)
    with pytest.raises(ValueError, match="w_final must have shape"):
        sim(params, edges, 4, 0.5, jax.random.PRNGKey(0), hdp_rule=_RULE, init_state=init)


@pytest.mark.parametrize("delay", [0, 2])
@pytest.mark.parametrize("bad_idx", [jnp.zeros((2, 2), dtype=jnp.int32), jnp.asarray(0, dtype=jnp.int32)])
def test_step_indices_rejects_non_1d(delay, bad_idx):
    params, edges = _make_net(delay=delay)
    n_steps = 4 if bad_idx.ndim == 2 else 1
    with pytest.raises(ValueError, match="step_indices must have shape"):
        sim(params, edges, n_steps, 0.5, jax.random.PRNGKey(0), hdp_rule=_RULE, step_indices=bad_idx)


@pytest.mark.parametrize("bad_dt", [0.0, -0.5, float("nan"), float("inf"), True, False, np.bool_(True)])
def test_dt_ms_rejects_invalid_values(bad_dt):
    params, edges = _make_net(delay=0)
    with pytest.raises(ValueError, match="dt_ms must be"):
        sim(params, edges, 4, bad_dt, jax.random.PRNGKey(0), hdp_rule=_RULE)


def test_dt_ms_accepts_traced_value_under_jit():
    params, edges = _make_net(delay=0)

    def run(dt):
        return sim(params, edges, 4, dt, jax.random.PRNGKey(0), hdp_rule=_RULE)[0]

    out = jax.jit(run)(jnp.asarray(0.5, dtype=jnp.float32))
    assert out.shape == (4, 2)
    assert np.all(np.isfinite(np.asarray(out)))
