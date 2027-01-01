"""Regression tests for overflow, scalar shape, bool, and receipt digest guards in solvers.py."""

from __future__ import annotations

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne.fields.solvers import (
    experimental_poisson_1d,
    experimental_poisson_1d_from_neuron_table,
    poisson_manifest_provenance,
)


def test_poisson_1d_nonfinite_a_frob_denom_fails_closed():
    """Overflow of a_frob (and hence denom_num) to inf must not report numerical_converged=True."""
    sources = jnp.array([1.0, 0.0, -1.0], dtype=jnp.float32)
    _, _, man = experimental_poisson_1d(sources, 1e20, 1.0, precision="float32")
    assert man["numerical_backward_error"] is None
    assert man["numerical_converged"] is False
    assert man["convergence_status"] == "failed"


def test_poisson_1d_nonfinite_b_norm_fails_closed():
    """Overflow of b_norm to inf in float32 must not report source_compatible=True."""
    # [2.5e38, 2.5e38, 0.0] has L2 norm > float32 max (~3.4e38) so b_norm is inf,
    # while b - b_perp is constant ~1.67e38 with finite float32 L2 norm (~2.89e38).
    sources = jnp.array([2.5e38, 2.5e38, 0.0], dtype=jnp.float32)
    _, _, man = experimental_poisson_1d(sources, 1.0, 1.0, precision="float32")
    assert man["source_compatibility_error"] is None
    assert man["source_compatible"] is False
    assert man["relative_residual_norm"] is None
    assert man["convergence_status"] == "failed"


@pytest.mark.parametrize("bad_dx", [np.array([0.1]), np.array([0.1, 0.2]), np.ones((2, 1))])
def test_poisson_1d_rejects_non_scalar_dx_eager(bad_dx):
    """Non-scalar dx must raise ValueError eagerly."""
    sources = jnp.array([1.0, 0.0, -1.0], dtype=jnp.float32)
    with pytest.raises(ValueError, match="scalar"):
        experimental_poisson_1d(sources, 1.0, bad_dx)


def test_poisson_1d_rejects_non_scalar_dx_traced():
    """Non-scalar dx must raise ValueError under jax.jit."""
    sources = jnp.array([1.0, 0.0, -1.0], dtype=jnp.float32)
    fn = jax.jit(lambda dx: experimental_poisson_1d(sources, 1.0, dx)[0])
    with pytest.raises(ValueError, match="scalar"):
        fn(jnp.array([0.1, 0.2], dtype=jnp.float32))


@pytest.mark.parametrize(
    "bad_bool",
    [True, False, np.bool_(True), np.bool_(False), np.array(True), jnp.array(True)],
)
def test_poisson_1d_rejects_bool_dx_and_conductivity(bad_bool):
    """Boolean scalars and 0-d bool arrays must be rejected for dx and conductivity."""
    sources = jnp.array([1.0, 0.0, -1.0], dtype=jnp.float32)
    with pytest.raises(ValueError):
        experimental_poisson_1d(sources, 1.0, bad_bool)
    with pytest.raises(ValueError):
        experimental_poisson_1d(sources, bad_bool, 0.1)


def test_poisson_1d_rejects_bool_array_conductivity():
    """1-d bool array conductivity must be rejected."""
    sources = jnp.array([1.0, 0.0, -1.0], dtype=jnp.float32)
    with pytest.raises(ValueError):
        experimental_poisson_1d(sources, np.array([True, True]), 0.1)
    with pytest.raises(ValueError):
        experimental_poisson_1d(sources, jnp.array([True, True]), 0.1)


def test_poisson_1d_rejects_traced_bool_dx_and_conductivity():
    """Traced 0-d bool inputs must be rejected under jax.jit."""
    sources = jnp.array([1.0, 0.0, -1.0], dtype=jnp.float32)
    fn_dx = jax.jit(lambda d: experimental_poisson_1d(sources, 1.0, d)[0])
    fn_c = jax.jit(lambda c: experimental_poisson_1d(sources, c, 0.1)[0])
    with pytest.raises(ValueError):
        fn_dx(jnp.array(True))
    with pytest.raises(ValueError):
        fn_c(jnp.array(True))


@pytest.mark.parametrize(
    "bad_z",
    [True, False, np.bool_(True), np.array(True)],
)
def test_neuron_table_bridge_rejects_bool_z(bad_z):
    """Boolean z values in neuron_table must raise ValueError."""
    rows = [{"z": bad_z}, {"z": 2.0}]
    with pytest.raises(ValueError):
        experimental_poisson_1d_from_neuron_table(rows, np.array([1.0, -1.0]), 1.0, 4)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"z_min": False},
        {"z_min": np.bool_(False)},
        {"z_min": np.array(False)},
        {"z_max": True},
        {"z_max": np.bool_(True)},
        {"z_max": np.array(True)},
    ],
)
def test_neuron_table_bridge_rejects_bool_z_bounds(kwargs):
    """Boolean z_min or z_max must raise ValueError."""
    rows = [{"z": 0.2}, {"z": 0.8}]
    with pytest.raises(ValueError):
        experimental_poisson_1d_from_neuron_table(rows, np.array([1.0, -1.0]), 1.0, 4, **kwargs)


@pytest.mark.parametrize("bad_digest", ["caf\u00e9", "\u03b1\u03b2\u03b3", "0" * 63 + "\u2603", None, 123])
def test_poisson_manifest_provenance_handles_non_ascii_digest(bad_digest):
    """Non-ASCII or non-string receipt digests must return UNKNOWN without raising TypeError."""
    sources = jnp.array([1.0, 0.0, -1.0], dtype=jnp.float32)
    phi, _, man = experimental_poisson_1d(sources, 1.0, 1.0, precision="float32")
    tampered = dict(man)
    tampered["receipt"] = dict(man["receipt"], digest=bad_digest)
    assert poisson_manifest_provenance(tampered, phi) == "UNKNOWN"


def test_poisson_1d_jit_accepts_list_of_float_tracers_conductivity():
    """jax.jit must trace conductivity passed as a list of scalar float tracers without device_get failure."""
    sources = jnp.array([1.0, 0.0, -1.0], dtype=jnp.float32)
    fn = jax.jit(lambda c0, c1: experimental_poisson_1d(sources, [c0, c1], 0.5)[:2])
    phi, residual = fn(jnp.asarray(1.0, dtype=jnp.float32), jnp.asarray(2.0, dtype=jnp.float32))
    assert jnp.all(jnp.isfinite(phi))
    assert jnp.all(jnp.isfinite(residual))


def test_poisson_1d_jit_rejects_list_with_bool_tracer_conductivity():
    """jax.jit must reject conductivity list containing a bool tracer leaf."""
    sources = jnp.array([1.0, 0.0, -1.0], dtype=jnp.float32)
    fn = jax.jit(lambda c0, c1: experimental_poisson_1d(sources, [c0, c1], 0.5)[0])
    with pytest.raises(ValueError, match="boolean"):
        fn(jnp.asarray(1.0, dtype=jnp.float32), jnp.asarray(True))


@pytest.mark.parametrize(
    "bad_cond",
    [
        [1.0, True],
        (1.0, False),
        [jnp.array(True), jnp.array(1.0)],
        np.array([1.0, True], dtype=object),
        np.array(True, dtype=object),
    ],
)
def test_poisson_1d_rejects_mixed_or_object_bool_conductivity(bad_cond):
    """Mixed bool/float sequences and object-dtype bool arrays must be rejected for conductivity."""
    sources = jnp.array([1.0, 0.0, -1.0], dtype=jnp.float32)
    with pytest.raises(ValueError, match="boolean"):
        experimental_poisson_1d(sources, bad_cond, 0.1)


@pytest.mark.parametrize(
    "bad_dx",
    [
        np.array(True, dtype=object),
        np.array(False, dtype=object),
    ],
)
def test_poisson_1d_rejects_object_bool_dx(bad_dx):
    """Object-dtype 0-d bool arrays must be rejected for dx."""
    sources = jnp.array([1.0, 0.0, -1.0], dtype=jnp.float32)
    with pytest.raises(ValueError, match="boolean"):
        experimental_poisson_1d(sources, 1.0, bad_dx)


@pytest.mark.parametrize(
    "bad_z",
    [
        np.array(True, dtype=object),
        np.array(False, dtype=object),
    ],
)
def test_neuron_table_bridge_rejects_object_bool_z(bad_z):
    """Object-dtype bool arrays in neuron_table z must raise ValueError."""
    rows = [{"z": bad_z}, {"z": 2.0}]
    with pytest.raises(ValueError, match="boolean"):
        experimental_poisson_1d_from_neuron_table(rows, np.array([1.0, -1.0]), 1.0, 4)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"z_min": np.array(False, dtype=object)},
        {"z_max": np.array(True, dtype=object)},
    ],
)
def test_neuron_table_bridge_rejects_object_bool_z_bounds(kwargs):
    """Object-dtype bool arrays for z_min/z_max must raise ValueError."""
    rows = [{"z": 0.2}, {"z": 0.8}]
    with pytest.raises(ValueError, match="boolean"):
        experimental_poisson_1d_from_neuron_table(rows, np.array([1.0, -1.0]), 1.0, 4, **kwargs)


def test_poisson_1d_sanitizes_nonfinite_relative_metrics_when_b_norm_finite(monkeypatch):
    """Finite b_norm with overflowed residual must sanitize non-finite relative metrics to None for JSON safety."""
    orig_norm = jnp.linalg.norm
    sources = jnp.array([1.0, 0.0, -1.0], dtype=jnp.float32)

    def _fake_norm(x, *args, **kwargs):
        arr = jnp.asarray(x)
        # Force residual (first norm call) and b - b_perp (last norm call) to overflow while b_norm stays finite.
        if _fake_norm.calls in (0, 4):
            _fake_norm.calls += 1
            return jnp.asarray(jnp.inf, dtype=arr.dtype)
        _fake_norm.calls += 1
        return orig_norm(x, *args, **kwargs)

    _fake_norm.calls = 0
    monkeypatch.setattr(jnp.linalg, "norm", _fake_norm)
    _, _, man = experimental_poisson_1d(sources, 1.0, 1.0, precision="float32")
    assert man["relative_residual_norm"] is None
    assert man["source_compatibility_error"] is None
    assert man["source_compatible"] is False
    assert man["convergence_status"] == "failed"
    json.dumps(
        {
            "relative_residual_norm": man["relative_residual_norm"],
            "source_compatibility_error": man["source_compatibility_error"],
            "numerical_backward_error": man["numerical_backward_error"],
        },
        allow_nan=False,
    )
