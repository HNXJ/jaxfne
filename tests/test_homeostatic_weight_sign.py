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


def test_silent_low_activity_regime_keeps_negative_weights_nonpositive():
    # High r_star with no firing drives dw > 0; negative weights must stop at 0.
    params, edges = _toy_network(
        weights=[0.5, -0.5, -0.05],
        receptor_index=[0, 1, 1],
        drive=25.0,
    )
    w0 = np.asarray(edges.weight)
    neg0 = w0 < 0
    _, _, _, diag = hk(
        params, edges, 400, 0.5, jax.random.PRNGKey(1),
        eta=1.0, r_star=0.95, w_min=-10.0, w_max=10.0, record_weight_trace=True,
    )
    w_trace = np.asarray(diag["w_trace"])
    assert np.all(w_trace[:, neg0] <= 0.0)
    assert np.all(w_trace[-1, neg0] <= 0.0)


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
    np.testing.assert_array_equal(np.asarray(v_full), np.concatenate([v1, v2], axis=0))
    np.testing.assert_array_equal(np.asarray(s_full), np.concatenate([s1, s2], axis=0))
    np.testing.assert_array_equal(
        np.asarray(d_full["w_trace"]),
        np.concatenate([d1["w_trace"], d2["w_trace"]], axis=0),
    )


def test_eta_zero_ignores_weight_bounds_and_runs_unchanged():
    cfg = default_cortical_column_config(n=20, seed=0)
    model = jtfne.construct(cfg)
    params = model.params["emitter"]
    edges = model.params["edge_list"]
    v, s, _, diag = hk(params, edges, 50, 0.5, jax.random.PRNGKey(0), eta=0.0)
    assert "w_trace" not in diag
    assert bool(np.isfinite(np.asarray(v)).all())
    assert s.shape == (50, 20)
