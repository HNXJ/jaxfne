"""Guard tests for connectivity compilation and intervention verification."""

from __future__ import annotations

import numpy as np
import pytest
import jax
import jax.numpy as jnp

from jaxfne.connectivity import (
    ConnectionCompileResult,
    _candidate_pairs_localized,
    compile_connection_rules,
    compile_connection_rules_jax,
)
from jaxfne.intervene import (
    Intervention,
    _observe,
    _verdict,
    intervention_from_manifest,
    network_spec_digest,
)


# --- compile_connection_rules_jax (padding, empties, validation) ---


def test_compile_connection_rules_jax_pads_when_total_lt_max_edges():
    pre = jnp.array([0, 1], dtype=jnp.int32)
    post = jnp.array([2, 3], dtype=jnp.int32)
    key = jax.random.PRNGKey(0)
    max_edges = 10

    ep, eq, ew = compile_connection_rules_jax(pre, post, 1.0, key, max_edges, weight_val=2.5)
    assert ep.shape == (max_edges,)
    assert eq.shape == (max_edges,)
    assert ew.shape == (max_edges,)
    valid = ep != -1
    assert int(jnp.sum(valid)) == 4
    assert int(jnp.sum(eq != -1)) == 4
    assert int(jnp.sum(ew == 2.5)) == 4
    assert bool(jnp.all(eq[~valid] == -1))
    assert bool(jnp.all(ew[~valid] == 0.0))


def test_compile_connection_rules_jax_handles_empty_and_zero_max_edges():
    key = jax.random.PRNGKey(1)
    empty = jnp.array([], dtype=jnp.int32)
    nonempty = jnp.array([0, 1], dtype=jnp.int32)

    ep, eq, ew = compile_connection_rules_jax(empty, nonempty, 0.5, key, 4, weight_val=1.0)
    assert ep.shape == (4,)
    assert eq.shape == (4,)
    assert ew.shape == (4,)
    assert bool(jnp.all(ep == -1))
    assert bool(jnp.all(eq == -1))
    assert bool(jnp.all(ew == 0.0))

    ep0, eq0, ew0 = compile_connection_rules_jax(nonempty, nonempty, 0.5, key, 0, weight_val=1.0)
    assert ep0.shape == (0,)
    assert eq0.shape == (0,)
    assert ew0.shape == (0,)


@pytest.mark.parametrize("bad_prob", [-0.1, 1.1, float("nan"), float("inf"), float("-inf"), True, np.bool_(False)])
def test_compile_connection_rules_jax_rejects_bad_probability(bad_prob):
    pre = jnp.array([0, 1], dtype=jnp.int32)
    post = jnp.array([2, 3], dtype=jnp.int32)
    with pytest.raises(ValueError, match="probability"):
        compile_connection_rules_jax(pre, post, bad_prob, jax.random.PRNGKey(0), 4)


@pytest.mark.parametrize("bad_max_edges", [-1, True, False, np.bool_(True), 2.5, "4"])
def test_compile_connection_rules_jax_rejects_bad_max_edges(bad_max_edges):
    pre = jnp.array([0, 1], dtype=jnp.int32)
    post = jnp.array([2, 3], dtype=jnp.int32)
    with pytest.raises(ValueError, match="max_edges"):
        compile_connection_rules_jax(pre, post, 0.5, jax.random.PRNGKey(0), bad_max_edges)


# --- spatial_sigma validation ---


def _simple_neurons():
    return [
        {"neuron_id": 0, "x": 0.0, "y": 0.0, "z": 0.0},
        {"neuron_id": 1, "x": 0.1, "y": 0.0, "z": 0.0},
    ]


@pytest.mark.parametrize(
    "bad_sigma",
    [0.0, -0.1, float("nan"), float("inf"), float("-inf"), True, False, np.bool_(True), "0.1"],
)
def test_compile_connection_rules_rejects_bad_spatial_sigma(bad_sigma):
    neurons = _simple_neurons()
    rules = [
        {
            "name": "loc",
            "source": {},
            "target": {},
            "max_in_degree": 1,
            "spatial_sigma": bad_sigma,
            "weight": 1.0,
            "mechanism": "ampa",
        }
    ]
    mechs = [{"name": "ampa", "tau_ms": 2.0}]
    with pytest.raises(ValueError, match="spatial_sigma"):
        compile_connection_rules(neurons, rules, mechs, seed=0)


@pytest.mark.parametrize(
    "bad_sigma",
    [0.0, -0.1, float("nan"), float("inf"), float("-inf"), True, False, np.bool_(True), "0.1"],
)
def test_candidate_pairs_localized_rejects_bad_spatial_sigma(bad_sigma):
    positions = {
        0: np.array([0.0, 0.0, 0.0]),
        1: np.array([0.1, 0.0, 0.0]),
    }
    with pytest.raises(ValueError, match="spatial_sigma"):
        _candidate_pairs_localized(
            [0],
            [1],
            positions,
            max_in_degree=1,
            spatial_sigma=bad_sigma,
            allow_self=True,
            key=jax.random.PRNGKey(0),
        )


# --- localized sampling underflow ---


def test_candidate_pairs_localized_handles_gaussian_underflow():
    positions = {
        0: np.array([0.0, 0.0, 0.0]),
        1: np.array([1.0, 0.0, 0.0]),  # far enough for exp(-d^2/(2*sigma^2)) to underflow to 0.0
        2: np.array([0.0, 0.0, 0.0]),
    }
    pairs = _candidate_pairs_localized(
        [0, 1],
        [2],
        positions,
        max_in_degree=2,
        spatial_sigma=0.01,
        spatial_radius=2.0,
        allow_self=True,
        key=jax.random.PRNGKey(0),
    )
    # Only candidate 0 has non-zero probability mass; must not crash.
    assert pairs == [(0, 2)]


# --- ConnectionCompileResult.to_edge_list dt_ms validation ---


@pytest.mark.parametrize("bad_dt", [0.0, -1.0, float("nan"), float("inf"), float("-inf"), True, False, np.bool_(True), "0.5"])
def test_to_edge_list_rejects_bad_dt_ms_even_when_empty_or_spread_only(bad_dt):
    empty_res = ConnectionCompileResult(
        edge_pre=np.zeros((0,), dtype=np.int32),
        edge_post=np.zeros((0,), dtype=np.int32),
        edge_weight=np.zeros((0,), dtype=np.float32),
        edge_mechanism=np.zeros((0,), dtype=np.int32),
        edge_rule_id=np.zeros((0,), dtype=np.int32),
        mechanism_table=[{"name": "ampa", "tau_ms": 2.0}],
        connection_table=[],
        edge_delay_ms=jnp.zeros((0,), dtype=jnp.float32),
    )
    with pytest.raises(ValueError, match="dt_ms"):
        empty_res.to_edge_list(dt_ms=bad_dt)

    spread_res = ConnectionCompileResult(
        edge_pre=jnp.array([0], dtype=jnp.int32),
        edge_post=jnp.array([1], dtype=jnp.int32),
        edge_weight=jnp.array([1.0], dtype=jnp.float32),
        edge_mechanism=jnp.array([0], dtype=jnp.int32),
        edge_rule_id=jnp.array([0], dtype=jnp.int32),
        mechanism_table=[{"name": "ampa", "tau_ms": 2.0}],
        connection_table=[{"name": "r", "delay_std_ms": 0.5}],
        edge_delay_ms=jnp.array([1.0], dtype=jnp.float32),
    )
    with pytest.raises(ValueError, match="dt_ms"):
        spread_res.to_edge_list(dt_ms=bad_dt)


# --- intervention manifest digest and observation/verdict checks ---


def _sample_iv(subset: str = "all", expect: str = "different", mask=None, tolerance=None):
    return Intervention(
        name="iv-guard",
        network={
            "builder": "suite2_net1",
            "build": {"seed": 1, "n": 4},
            "run": {"duration_ms": 2.0, "dt_ms": 0.5, "seed": 2},
            "hdp_params": {},
        },
        control={
            "mechanism": "plasticity",
            "mode": "clamp" if mask is not None else "disable",
            "mask": mask,
            "value": 0.5 if mask is not None else None,
        },
        observation={
            "signal": "w_final",
            "subset": subset,
            "expect": expect,
            "tolerance": tolerance,
        },
    )


def test_intervention_from_manifest_verifies_spec_digest():
    iv = _sample_iv()
    m = iv.to_manifest()
    assert intervention_from_manifest(m) == iv
    assert m["network"]["spec_digest"] == network_spec_digest(iv)

    tampered = iv.to_manifest()
    tampered["network"]["spec_digest"] = "0" * 64
    with pytest.raises(ValueError, match="spec_digest"):
        intervention_from_manifest(tampered)

    no_digest = iv.to_manifest()
    del no_digest["network"]["spec_digest"]
    assert intervention_from_manifest(no_digest) == iv


def test_observe_rejects_empty_subset():
    class _DummyModel:
        def last_hdp_diagnostics(self):
            return {"w_final": np.array([1.0, 2.0])}

    iv = _sample_iv(subset="clamped", mask=[1.0, 1.0])
    with pytest.raises(ValueError, match="empty"):
        _observe(iv, None, _DummyModel())


@pytest.mark.parametrize("expect,tol", [("different", None), ("equal", None), ("within", 0.5), ("exceeds", 0.5)])
def test_verdict_rejects_nonfinite_values(expect, tol):
    iv = _sample_iv(expect=expect, tolerance=tol)
    with pytest.raises(ValueError, match="finite"):
        _verdict(iv, {"values": [float("nan")]}, {"values": [float("nan")]})
    with pytest.raises(ValueError, match="finite"):
        _verdict(iv, {"values": [float("inf")]}, {"values": [0.0]})


def test_verdict_rejects_empty_values():
    iv = _sample_iv(expect="different")
    with pytest.raises(ValueError, match="empty"):
        _verdict(iv, {"values": []}, {"values": []})
