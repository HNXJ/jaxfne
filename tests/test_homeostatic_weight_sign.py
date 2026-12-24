"""Homeostatic synaptic plasticity keeps each edge's baseline sign.

``simulate_edge_recurrent_izhikevich_homeostatic(..., eta != 0)`` previously clipped
weights to the shared interval ``[w_min, w_max]``, allowing positive weights to cross
zero into inhibition (and negative weights to cross zero into excitation).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne.builders import default_cortical_column_config
from jaxfne.emitters import (
    EdgeList,
    IzhikevichParams,
    simulate_edge_recurrent_izhikevich_homeostatic as hk,
)


def _assert_same_run(actual, expected):
    """Bitwise on the CPU. A GPU sums scattered inputs in varying order, so identical calls differ by rounding."""
    atol = 0 if jax.default_backend() == "cpu" else 1e-3
    np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), rtol=0, atol=atol)


def _toy_network(weights, receptor_index, *, drive=25.0):
    n = 4
    params = IzhikevichParams(
        a=jnp.full((n,), 0.02),
        b=jnp.full((n,), 0.2),
        c=jnp.full((n,), -65.0),
        d=jnp.full((n,), 8.0),
        drive=jnp.full((n,), drive),
        sign=jnp.ones((n,)),
        W=jnp.zeros((n, n)),
        v0=jnp.full((n,), -65.0),
        u0=jnp.full((n,), -13.0),
        source_scale=jnp.ones((n,)),
        labels=("E",) * n,
        layer_labels=("L4",) * n,
        source_calibration_status="test",
    )
    pre = jnp.arange(len(weights), dtype=jnp.int32) % n
    post = (jnp.arange(len(weights), dtype=jnp.int32) + 1) % n
    edges = EdgeList(
        pre=pre,
        post=post,
        weight=jnp.asarray(weights, dtype=jnp.float32),
        receptor_index=jnp.asarray(receptor_index, dtype=jnp.int32),
        tau_ms=jnp.full((len(weights),), 5.0, dtype=jnp.float32),
    )
    return params, edges


def test_default_cortical_column_preserves_weight_signs():
    cfg = default_cortical_column_config(n=60, seed=2)
    model = jtfne.construct(cfg)
    params = model.params["emitter"]
    edges = model.params["edge_list"]
    w0 = np.asarray(edges.weight)
    pos0 = w0 > 0
    neg0 = w0 < 0
    assert pos0.any() and neg0.any()

    _, _, _, diag = hk(
        params, edges, 2000, 0.5, jax.random.PRNGKey(0),
        eta=0.5, r_star=0.2, record_weight_trace=True,
    )
    w_trace = np.asarray(diag["w_trace"])
    w_final = w_trace[-1]
    assert np.all(w_trace[:, pos0] >= 0.0)
    assert np.all(w_trace[:, neg0] <= 0.0)
    assert np.all(w_final[pos0] >= 0.0)
    assert np.all(w_final[neg0] <= 0.0)


def test_silent_targets_do_not_push_negative_weights_past_zero():
    # Cells 0 and 2 fire, cells 1 and 3 are silent. The resumed rate trace starts at 0, below r_star,
    # so dw > 0 on the edges a silent cell receives from an active one: edges 0 and 2, with w < 0.
    params, edges = _toy_network(
        weights=[-0.5, 0.5, -0.05, 0.5],
        receptor_index=[1, 0, 1, 0],
        drive=jnp.asarray([25.0, 0.0, 25.0, 0.0]),
    )
    start = {
        "v": params.v0, "u": params.u0, "prev_spikes": jnp.zeros(4), "syn_state": jnp.zeros(4),
        "r_final": jnp.zeros(4),
    }
    _, spikes, _, diag = hk(
        params, edges, 2000, 0.5, jax.random.PRNGKey(1), init_state=start,
        eta=1.0, r_star=0.95, noise_scale=0.0, record_weight_trace=True,
    )
    fired = np.asarray(spikes).sum(axis=0) > 0
    assert fired.tolist() == [True, False, True, False]
    w_trace = np.asarray(diag["w_trace"])
    assert np.all(w_trace[:, [0, 2]] <= 0.0)
    assert np.all(w_trace[-1, [0, 2]] == 0.0)


@pytest.mark.parametrize(
    "w_min,w_max,exc_range,inh_range",
    [
        (0.1, 5.0, (0.1, 5.0), (0.0, 0.0)),
        (-5.0, -0.1, (0.0, 0.0), (-5.0, -0.1)),
        (-2.0, 3.0, (0.0, 3.0), (-2.0, 0.0)),
    ],
)
def test_custom_bounds_respect_sign_interval(w_min, w_max, exc_range, inh_range):
    params, edges = _toy_network(
        weights=[1.0, -1.0],
        receptor_index=[0, 1],
        drive=25.0,
    )
    _, _, _, diag = hk(
        params, edges, 200, 0.5, jax.random.PRNGKey(0),
        eta=0.5, r_star=0.05, w_min=w_min, w_max=w_max, record_weight_trace=True,
    )
    w_final = np.asarray(diag["w_trace"][-1])
    assert exc_range[0] <= w_final[0] <= exc_range[1]
    assert inh_range[0] <= w_final[1] <= inh_range[1]


def test_inverted_bounds_raise_value_error():
    params, edges = _toy_network(weights=[1.0, -1.0], receptor_index=[0, 1])
    with pytest.raises(ValueError, match="w_min"):
        hk(params, edges, 10, 0.5, jax.random.PRNGKey(0), eta=0.5, w_min=2.0, w_max=1.0)


def test_inverted_per_edge_bounds_raise_value_error():
    params, edges = _toy_network(weights=[1.0, -1.0], receptor_index=[0, 1])
    with pytest.raises(ValueError, match="w_min"):
        hk(
            params, edges, 10, 0.5, jax.random.PRNGKey(0),
            eta=0.5, w_min=jnp.asarray([-1.0, 2.0]), w_max=1.0,
        )


def test_per_edge_bounds_apply_to_their_own_edge():
    params, edges = _toy_network(weights=[1.0, 1.0], receptor_index=[0, 0])
    _, _, _, diag = hk(
        params, edges, 200, 0.5, jax.random.PRNGKey(0),
        eta=0.5, r_star=0.05, w_min=jnp.asarray([0.25, 0.5]), w_max=jnp.asarray([2.0, 3.0]),
        record_weight_trace=True,
    )
    np.testing.assert_array_equal(np.asarray(diag["w_trace"][-1]), [0.25, 0.5])


def _final_weight_sum(w_min, w_max):
    # Every edge has dw < 0, so the positive weight ends at w_min and the negative one at w_min too.
    params, edges = _toy_network(weights=[1.0, -1.0], receptor_index=[0, 1])
    _, _, _, diag = hk(
        params, edges, 200, 0.5, jax.random.PRNGKey(0),
        eta=0.5, r_star=0.05, w_min=w_min, w_max=w_max, record_weight_trace=True,
    )
    return diag["w_trace"][-1].sum()


def test_weight_bounds_can_be_traced():
    lows = jnp.asarray([-1.5, -1.25])
    expected = np.asarray([_final_weight_sum(float(lo), 5.0) for lo in lows])
    np.testing.assert_array_equal(expected, np.asarray(lows))
    np.testing.assert_array_equal(jax.vmap(lambda lo: _final_weight_sum(lo, 5.0))(lows), expected)
    assert float(jax.jit(_final_weight_sum)(lows[0], 5.0)) == expected[0]
    assert float(jax.jit(lambda hi: _final_weight_sum(-1.5, hi))(5.0)) == expected[0]
    assert float(jax.grad(_final_weight_sum)(-1.5, 5.0)) == 1.0


def test_concrete_inverted_bounds_raise_inside_jit():
    params, edges = _toy_network(weights=[1.0, -1.0], receptor_index=[0, 1])

    w_max = jnp.asarray(1.0)

    @jax.jit
    def run(key):
        return hk(params, edges, 10, 0.5, key, eta=0.5, w_min=2.0, w_max=w_max)[0]

    with pytest.raises(ValueError, match="w_min"):
        run(jax.random.PRNGKey(0))


def test_receptor_index_independence_and_zero_weight_rule():
    # Edge 0: positive weight, receptor_index=1 (must stay >= 0).
    # Edge 1: negative weight, receptor_index=0 (must stay <= 0).
    # Edge 2: zero weight, receptor_index=0 (excitatory -> stays >= 0).
    # Edge 3: zero weight, receptor_index=1 (inhibitory -> stays <= 0).
    params, edges = _toy_network(
        weights=[0.5, -0.5, 0.0, 0.0],
        receptor_index=[1, 0, 0, 1],
        drive=25.0,
    )
    _, _, _, diag = hk(
        params, edges, 300, 0.5, jax.random.PRNGKey(0),
        eta=1.0, r_star=0.01, w_min=-10.0, w_max=10.0, record_weight_trace=True,
    )
    w_trace = np.asarray(diag["w_trace"])
    assert np.all(w_trace[:, 0] >= 0.0)
    assert np.all(w_trace[:, 1] <= 0.0)
    assert np.all(w_trace[:, 2] >= 0.0)
    assert np.all(w_trace[:, 3] <= 0.0)


def test_init_state_resume_exact_with_eta_nonzero():
    cfg = default_cortical_column_config(n=20, seed=0)
    model = jtfne.construct(cfg)
    params = model.params["emitter"]
    edges = model.params["edge_list"]
    key = jax.random.PRNGKey(3)
    _, noise_key = jax.random.split(key)
    noise = jax.random.normal(noise_key, shape=(200, params.v0.shape[0]), dtype=jnp.float32)

    v_full, s_full, _, d_full = hk(
        params, edges, 200, 0.5, key,
        noise_schedule=noise, eta=0.5, r_star=0.05, record_weight_trace=True,
    )
    v1, s1, _, d1 = hk(
        params, edges, 100, 0.5, key,
        noise_schedule=noise[:100], eta=0.5, r_star=0.05, record_weight_trace=True,
    )
    v2, s2, _, d2 = hk(
        params, edges, 100, 0.5, key,
        noise_schedule=noise[100:], init_state=d1,
        eta=0.5, r_star=0.05, record_weight_trace=True,
    )
    _assert_same_run(v_full, np.concatenate([v1, v2], axis=0))
    np.testing.assert_array_equal(np.asarray(s_full), np.concatenate([s1, s2], axis=0))
    _assert_same_run(d_full["w_trace"], np.concatenate([d1["w_trace"], d2["w_trace"]], axis=0))


def test_eta_zero_ignores_weight_bounds_and_runs_unchanged():
    cfg = default_cortical_column_config(n=20, seed=0)
    model = jtfne.construct(cfg)
    params = model.params["emitter"]
    edges = model.params["edge_list"]
    default = hk(params, edges, 200, 0.5, jax.random.PRNGKey(0), eta=0.0)
    bounded = hk(params, edges, 200, 0.5, jax.random.PRNGKey(0), eta=0.0, w_min=2.0, w_max=1.0)
    assert "w_trace" not in bounded[3]
    assert np.asarray(default[1]).sum() > 0
    np.testing.assert_array_equal(np.asarray(default[1]), np.asarray(bounded[1]))
    _assert_same_run(bounded[0], default[0])
    _assert_same_run(bounded[2], default[2])
