"""A compiled function kept for reuse never reads the caller's own containers.

A cached function is keyed by the values of its settings, but it is traced again whenever JAX drops
its compiled code (``jax.clear_caches()``) or a trace context changes. If it closed over the caller's
dict or NumPy array, an in-place edit by the caller would be read by that retrace, and a later call
with the original values would hit the old key and run with the edited ones.
"""

from __future__ import annotations

import jax
import numpy as np
import pytest

import jaxfne as jt
from jaxfne._model_simulate import _clear_shared_compiled_cache, _private_copy

N = 20
RULE = {"k_h": 0.01, "k_w": 0.02, "gamma": 0.0}


@pytest.fixture(autouse=True)
def _fresh_cache():
    _clear_shared_compiled_cache()
    yield
    _clear_shared_compiled_cache()


def _model():
    return jt.construct(jt.suite2_net1_config(seed=11, n=N, duration_ms=50.0, dt_ms=0.5))


def _runtime(rule_params, noise_scale):
    return jt.RuntimeConfig(
        recurrent_backend="edge_list",
        enable_hdp=True,
        hdp_params={
            "hdp_rule": "synthetic_presyn_gain",
            "hdp_rule_params": rule_params,
            "noise_scale": noise_scale,
        },
    )


def _plain_runtime(noise_scale):
    return jt.RuntimeConfig(
        recurrent_backend="edge_list", hdp_params={"noise_scale": noise_scale}, jit=True
    )


def _final(model, kind, runtime):
    if kind == "step":
        s, st = jt.simulate(
            model, duration_ms=40.0, dt_ms=0.5, seed=3, runtime=runtime, record_fields=False,
            return_state=True,
        )
    else:
        sim = jt.simulation(duration_ms=40.0, dt_ms=0.5, seed=5, runtime=runtime)
        s, st = jt.simulate(model, sim, jt.SpikeTrainInput({0: [3.0]}, n_neurons=N), return_state=True)
    return np.concatenate(
        [np.asarray(s.V_m).ravel(), np.asarray(st.dynamic.w).ravel(), np.asarray(st.dynamic.H).ravel()]
    )


def _rule_case():
    rule = dict(RULE)
    return _runtime(rule, 0.2), rule, lambda rule: rule.update(k_w=5.0, k_h=0.5)


def _noise_case():
    noise = np.full((N,), 0.2, np.float32)
    return _runtime(dict(RULE), noise), noise, lambda noise: noise.__setitem__(slice(None), 0.9)


@pytest.mark.parametrize("kind", ["step", "forced"])
@pytest.mark.parametrize("make", [_rule_case, _noise_case], ids=["rule_params", "noise_scale_array"])
def test_a_retraced_segment_does_not_read_an_edited_container(kind, make):
    model = _model()
    reference = _final(model, kind, make()[0])
    _clear_shared_compiled_cache()
    runtime, container, edit = make()
    first = _final(model, kind, runtime)
    edit(container)
    edited = _final(model, kind, runtime)
    assert not np.array_equal(first, edited)  # the edit is a real change (a negative control)
    jax.clear_caches()  # the cached functions are traced again on their next call
    again = _final(model, kind, make()[0])  # original values, new container: hits the first key
    np.testing.assert_array_equal(again, reference)


def test_a_retraced_plain_entry_does_not_read_an_edited_noise_scale():
    model = _model()

    def run(runtime):
        return np.asarray(
            jt.simulate(model, duration_ms=40.0, dt_ms=0.5, seed=3, runtime=runtime, record_fields=False).V_m
        )

    reference = run(_plain_runtime(np.full((N,), 0.2, np.float32)))
    _clear_shared_compiled_cache()
    noise = np.full((N,), 0.2, np.float32)
    runtime = _plain_runtime(noise)
    first = run(runtime)
    noise[:] = 0.9
    assert not np.array_equal(first, run(runtime))
    jax.clear_caches()
    np.testing.assert_array_equal(run(_plain_runtime(np.full((N,), 0.2, np.float32))), reference)


def test_private_copy_separates_dicts_lists_and_arrays_and_keeps_the_rest():
    arr = np.arange(3)
    tree = {"a": [arr, (1, 2.0)], "b": {"c": arr}, "s": "x", "n": None}
    out = _private_copy(tree)
    assert out["a"][0] is not arr and out["b"]["c"] is not arr
    arr[0] = 99
    assert out["a"][0][0] == 0 and out["b"]["c"][0] == 0
    assert out["a"][1] == (1, 2.0) and out["s"] == "x" and out["n"] is None
