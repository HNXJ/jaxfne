"""Regression guards for exponential integrators, HPC contracts, edge storage, and noise blocks."""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import expm

from jaxfne import _noise_blocks as nb
from jaxfne._edge_class_storage import (
    audit_edge_list_storage,
    build_declared_mechanism_tau_table,
    build_declared_mechanism_weight_magnitude_table,
    build_declared_scalar_weight_magnitude,
    tau_ms_matches_declared_mechanism_table,
    try_compact_edge_list_class_storage,
    weight_matches_presynaptic_sign_magnitude,
    weight_matches_sign_receptor_magnitude,
)
from jaxfne._exp_integrators import expm_2x2_step, phi1, phi2
from jaxfne.emitters import EdgeList
from jaxfne.experimental_hpc.contracts import FlatNet, RuntimeStatic, SelectorSpec


# ---------------------------------------------------------------------------
# 1. jaxfne/_exp_integrators.py
# ---------------------------------------------------------------------------


def test_expm_2x2_step_stiff_real_distinct_no_overflow_or_nan():
    # m = -101, s = 99 in float32 overflows cosh(99) without shifted exp formulation.
    A = np.array([[-100.0, 0.0], [0.0, -1.0]], dtype=np.float64)
    b = np.array([1.0, 2.0], dtype=np.float64)
    x0 = np.array([3.0, -4.0], dtype=np.float64)
    dt = 2.0
    M = np.zeros((3, 3), dtype=np.float64)
    M[:2, :2] = A
    M[:2, 2] = b
    expected = (expm(M * dt) @ np.array([x0[0], x0[1], 1.0]))[:2]

    y1, y2 = expm_2x2_step(
        jnp.asarray(A[0, 0], dtype=jnp.float32),
        jnp.asarray(A[0, 1], dtype=jnp.float32),
        jnp.asarray(A[1, 0], dtype=jnp.float32),
        jnp.asarray(A[1, 1], dtype=jnp.float32),
        jnp.asarray(b[0], dtype=jnp.float32),
        jnp.asarray(b[1], dtype=jnp.float32),
        jnp.asarray(x0[0], dtype=jnp.float32),
        jnp.asarray(x0[1], dtype=jnp.float32),
        dt,
    )
    assert np.isfinite(float(y1)) and np.isfinite(float(y2))
    assert abs(float(y1) - expected[0]) < 1e-5
    assert abs(float(y2) - expected[1]) < 1e-5


def test_expm_2x2_step_grad_disc_1e9_float32_accurate():
    # At disc ~ 1e-9 in float32, the naive 1e-10 threshold enters sinh(sqrt(d))/sqrt(d)
    # and loses ~2-3 orders of magnitude in reverse-AD wrt a11.
    eps = np.float32(np.sqrt(1e-9))
    a11_val = np.float32(-0.5) + eps
    a22_val = np.float32(-0.5) - eps

    def f(a11):
        y1, y2 = expm_2x2_step(
            a11,
            jnp.asarray(1.0, dtype=jnp.float32),
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp.asarray(a22_val, dtype=jnp.float32),
            jnp.asarray(1.0, dtype=jnp.float32),
            jnp.asarray(-0.5, dtype=jnp.float32),
            jnp.asarray(2.0, dtype=jnp.float32),
            jnp.asarray(-1.0, dtype=jnp.float32),
            1.0,
        )
        return y1 + 0.3 * y2

    g = float(jax.grad(f)(jnp.asarray(a11_val, dtype=jnp.float32)))

    # Reference central difference in float64 using scipy.linalg.expm
    def f_ref(a11_d):
        M = np.array(
            [
                [a11_d, 1.0, 1.0],
                [0.0, float(a22_val), -0.5],
                [0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        y = (expm(M) @ np.array([2.0, -1.0, 1.0]))[:2]
        return float(y[0] + 0.3 * y[1])

    h = 1e-6
    g_ref = (f_ref(float(a11_val) + h) - f_ref(float(a11_val) - h)) / (2.0 * h)
    assert np.isfinite(g)
    assert abs(g - g_ref) < 1e-4, f"got grad={g}, ref={g_ref}"

    # Double-where AD safety: large m with complex-conjugate eigenvalues (neg_large branch)
    # must not produce NaN from the unused pos_large exp(m + safe_pos) branch.
    def f_neg_large(a11):
        y1, y2 = expm_2x2_step(
            a11,
            jnp.asarray(-1.0, dtype=jnp.float32),
            jnp.asarray(1.0, dtype=jnp.float32),
            jnp.asarray(88.0, dtype=jnp.float32),
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp.asarray(1.0, dtype=jnp.float32),
            jnp.asarray(1.0, dtype=jnp.float32),
            1.0,
        )
        return y1 + y2

    g_neg = float(jax.grad(f_neg_large)(jnp.asarray(88.0, dtype=jnp.float32)))
    assert np.isfinite(g_neg)


@pytest.mark.parametrize("fn", [phi1, phi2])
def test_phi_rejects_complex_inputs(fn):
    with pytest.raises(TypeError, match="real"):
        fn(jnp.asarray(1.0 + 2.0j))


# ---------------------------------------------------------------------------
# 2. jaxfne/experimental_hpc/contracts.py
# ---------------------------------------------------------------------------


def _make_flatnet(static):
    return FlatNet(
        neuron_params=jnp.ones((2, 4), dtype=jnp.float32),
        positions=jnp.zeros((2, 3), dtype=jnp.float32),
        area_id=jnp.zeros((2,), dtype=jnp.int32),
        layer_id=jnp.zeros((2,), dtype=jnp.int32),
        cell_type_id=jnp.zeros((2,), dtype=jnp.int32),
        edge_pre=jnp.zeros((0,), dtype=jnp.int32),
        edge_post=jnp.zeros((0,), dtype=jnp.int32),
        edge_weight=jnp.zeros((0,), dtype=jnp.float32),
        edge_mechanism=jnp.zeros((0,), dtype=jnp.int32),
        probe_positions=jnp.zeros((4, 3), dtype=jnp.float32),
        static=static,
    )


def test_flatnet_jit_with_flat_and_nested_static():
    flat = _make_flatnet({"schema_version": "test", "b": 2, "a": 1})
    _, aux = flat.tree_flatten()
    assert isinstance(aux, tuple)
    assert hash(aux) is not None
    assert aux == (("a", 1), ("b", 2), ("schema_version", "test"))

    @jax.jit
    def double_params(net: FlatNet) -> FlatNet:
        return replace(net, neuron_params=net.neuron_params * 2.0)

    out = double_params(flat)
    np.testing.assert_allclose(np.asarray(out.neuron_params), 2.0)
    assert out.static == {"schema_version": "test", "b": 2, "a": 1}

    nested_static = {"meta": {"tags": ["x", "y"], "flags": {"a", "b"}}, "pair": (1, {"k": 2})}
    nested_flat = _make_flatnet(nested_static)
    _, nested_aux = nested_flat.tree_flatten()
    assert isinstance(nested_aux, tuple)
    assert hash(nested_aux) is not None
    nested_out = double_params(nested_flat)
    assert nested_out.static == nested_static
    assert isinstance(nested_out.static["meta"], dict)
    assert isinstance(nested_out.static["meta"]["tags"], list)
    assert isinstance(nested_out.static["meta"]["flags"], set)
    assert isinstance(nested_out.static["pair"], tuple)
    assert isinstance(nested_out.static["pair"][1], dict)


@pytest.mark.parametrize("bad_steps", [True, False, np.bool_(True), 10.0, np.array([10]), "10", 0, -3])
def test_runtime_static_rejects_invalid_n_steps(bad_steps):
    with pytest.raises(ValueError):
        RuntimeStatic(n_steps=bad_steps, dt_ms=0.1).validate()


@pytest.mark.parametrize(
    "bad_dt",
    [
        True,
        False,
        np.bool_(True),
        jnp.bool_(True),
        float("nan"),
        float("inf"),
        -0.5,
        0.0,
        10**400,
        1.0 + 0.0j,
        "0.1",
        np.array([0.1]),
    ],
)
def test_runtime_static_rejects_invalid_dt_ms(bad_dt):
    with pytest.raises(ValueError):
        RuntimeStatic(n_steps=10, dt_ms=bad_dt).validate()


def test_selector_spec_rejects_bool_in_ids():
    table = [
        {"neuron_id": 0, "area": "V1", "layer": "L4", "cell_type": "E"},
        {"neuron_id": 1, "area": "V1", "layer": "L4", "cell_type": "PV"},
    ]
    with pytest.raises(ValueError, match="boolean"):
        SelectorSpec(ids=(True,)).resolve(table)
    with pytest.raises(ValueError, match="boolean"):
        SelectorSpec(ids=(np.bool_(False),)).resolve(table)
    with pytest.raises(ValueError, match="matched no neurons"):
        SelectorSpec(ids=(1,)).resolve([{"neuron_id": True}])


# ---------------------------------------------------------------------------
# 3. jaxfne/_edge_class_storage.py
# ---------------------------------------------------------------------------


def _compact_edges_sfr(mag=0.05, dtype=jnp.float32):
    return EdgeList(
        pre=jnp.asarray([0, 1], dtype=jnp.int32),
        post=jnp.asarray([1, 0], dtype=jnp.int32),
        weight=jnp.zeros((0,), dtype=dtype),
        receptor_index=jnp.asarray([0, 1], dtype=jnp.uint8),
        tau_ms=jnp.zeros((0,), dtype=dtype),
        delay_steps=jnp.zeros((0,), dtype=jnp.int32),
        tau_storage="sign_from_receptor",
        delay_storage="uniform_zero",
        receptor_index_storage="per_edge_uint8",
        weight_storage="sign_from_receptor",
        weight_magnitude=jnp.asarray(mag, dtype=dtype),
    )


def test_weight_matches_sign_receptor_magnitude_checks_caller_arg():
    sfr = _compact_edges_sfr(0.05)
    assert weight_matches_sign_receptor_magnitude(sfr, 0.05) is True
    assert weight_matches_sign_receptor_magnitude(sfr, 0.99) is False
    assert weight_matches_sign_receptor_magnitude(sfr, float("nan")) is False


def test_weight_matches_presynaptic_sign_magnitude_checks_caller_args_and_ri_bounds():
    sign = np.asarray([1.0, -1.0], dtype=np.float64)
    tbl_edges = EdgeList(
        pre=jnp.asarray([0, 1], dtype=jnp.int32),
        post=jnp.asarray([1, 0], dtype=jnp.int32),
        weight=jnp.zeros((0,), dtype=jnp.float32),
        receptor_index=jnp.asarray([0, 1], dtype=jnp.uint8),
        tau_ms=jnp.zeros((0,), dtype=jnp.float32),
        delay_steps=jnp.zeros((0,), dtype=jnp.int32),
        weight_storage="magnitude_times_presynaptic_sign",
        mechanism_weight_magnitude_table=jnp.asarray([0.04, 0.06], dtype=jnp.float32),
    )
    assert weight_matches_presynaptic_sign_magnitude(
        tbl_edges, sign, mechanism_weight_magnitude_table=np.asarray([0.04, 0.06])
    ) is True
    assert weight_matches_presynaptic_sign_magnitude(
        tbl_edges, sign, mechanism_weight_magnitude_table=np.asarray([0.04, 0.99])
    ) is False
    assert weight_matches_presynaptic_sign_magnitude(
        tbl_edges, sign, mechanism_weight_magnitude_table=np.asarray([0.04])
    ) is False
    assert weight_matches_presynaptic_sign_magnitude(tbl_edges, sign, magnitude=0.04) is False
    oob = replace(tbl_edges, receptor_index=jnp.asarray([0, 2], dtype=jnp.uint8))
    assert weight_matches_presynaptic_sign_magnitude(oob, sign) is False

    scalar_edges = replace(
        tbl_edges,
        mechanism_weight_magnitude_table=None,
        weight_magnitude=jnp.asarray(0.05, dtype=jnp.float32),
    )
    assert weight_matches_presynaptic_sign_magnitude(scalar_edges, sign, magnitude=0.05) is True
    assert weight_matches_presynaptic_sign_magnitude(scalar_edges, sign, magnitude=0.09) is False
    assert weight_matches_presynaptic_sign_magnitude(
        scalar_edges, sign, mechanism_weight_magnitude_table=np.asarray([0.05, 0.05])
    ) is True
    assert weight_matches_presynaptic_sign_magnitude(
        scalar_edges, sign, mechanism_weight_magnitude_table=np.asarray([0.05, 0.06])
    ) is False


def test_weight_matches_presynaptic_sign_magnitude_handles_zero_sign():
    sign = np.asarray([0.0, 1.0, -1.0], dtype=np.float64)
    edges_ok = EdgeList(
        pre=jnp.asarray([0, 1, 2], dtype=jnp.int32),
        post=jnp.asarray([1, 2, 0], dtype=jnp.int32),
        weight=jnp.asarray([0.0, 0.5, -0.5], dtype=jnp.float32),
        receptor_index=jnp.asarray([0, 0, 1], dtype=jnp.int32),
        tau_ms=jnp.asarray([2.0, 2.0, 5.0], dtype=jnp.float32),
    )
    assert weight_matches_presynaptic_sign_magnitude(edges_ok, sign) is True
    edges_bad = replace(edges_ok, weight=jnp.asarray([0.2, 0.5, -0.5], dtype=jnp.float32))
    assert weight_matches_presynaptic_sign_magnitude(edges_bad, sign) is False


@pytest.mark.parametrize(
    "bad_val",
    [
        True,
        np.bool_(True),
        jnp.bool_(True),
        1.0 + 2.0j,
        "0.5",
        b"0.5",
        bytearray(b"0.5"),
        np.array(0.5, dtype=object),
        np.array([0.5]),
        10**400,
    ],
)
def test_build_declared_helpers_reject_non_real_scalars_and_overflow(bad_val):
    meta_w = {
        "circuit": {
            "mechanisms": [{"name": "ampa", "params": {"tau_ms": 2.0}}],
            "connections": [{"mechanism": "ampa", "weight": bad_val}],
        }
    }
    meta_t = {
        "circuit": {
            "mechanisms": [{"name": "ampa", "params": {"tau_ms": bad_val}}],
            "connections": [],
        }
    }
    with pytest.raises(ValueError):
        build_declared_mechanism_weight_magnitude_table(meta_w)
    with pytest.raises(ValueError):
        build_declared_scalar_weight_magnitude(meta_w)
    with pytest.raises(ValueError):
        build_declared_mechanism_tau_table(meta_t)


def test_compact_casts_mechanism_tau_table_to_tau_dtype_and_audit_lows():
    # Mixed dtypes: float32 weight, float64 tau_ms (requires x64 or checks dtype explicitly).
    edges = EdgeList(
        pre=jnp.asarray([0, 1], dtype=jnp.int32),
        post=jnp.asarray([1, 0], dtype=jnp.int32),
        weight=jnp.asarray([0.1, 0.2], dtype=jnp.float32),
        receptor_index=jnp.asarray([0, 1], dtype=jnp.int32),
        tau_ms=jnp.asarray([3.0, 7.0], dtype=jnp.float16),
    )
    compacted = try_compact_edge_list_class_storage(
        edges, declared_mechanism_tau_table=np.asarray([3.0, 7.0], dtype=np.float64)
    )
    assert compacted.tau_storage == "from_mechanism_table"
    assert compacted.mechanism_tau_table.dtype == edges.tau_ms.dtype

    # Python list passed as mechanism_tau_table works via np.asarray before .size
    assert tau_ms_matches_declared_mechanism_table(edges, [3.0, 7.0]) is True

    # audit_edge_list_storage returns None for unresolved compact weight cardinality and uses .item()
    unresolved = EdgeList(
        pre=jnp.asarray([0, 1], dtype=jnp.int32),
        post=jnp.asarray([1, 0], dtype=jnp.int32),
        weight=jnp.zeros((0,), dtype=jnp.float32),
        receptor_index=jnp.asarray([0, 1], dtype=jnp.uint8),
        tau_ms=jnp.zeros((0,), dtype=jnp.float32),
        delay_steps=jnp.zeros((0,), dtype=jnp.int32),
        tau_storage="sign_from_receptor",
        delay_storage="uniform_zero",
        weight_storage="magnitude_times_presynaptic_sign",
        weight_magnitude=jnp.asarray([0.05], dtype=jnp.float32),
    )
    audit = audit_edge_list_storage(unresolved, presynaptic_sign=None)
    assert audit["redundancy"]["weight"] is None
    assert audit["weight_magnitude"] == pytest.approx(0.05)


# ---------------------------------------------------------------------------
# 4. jaxfne/_noise_blocks.py
# ---------------------------------------------------------------------------


def test_member_noise_keys_and_window_reject_out_of_range():
    key = jax.random.PRNGKey(0)
    # 100 buckets to 1024 internally, so (90, 50) must still be rejected before bucketing.
    with pytest.raises(ValueError, match="out of bounds"):
        nb._member_noise_keys(key, 100, window=(90, 50))
    with pytest.raises(ValueError, match=">= 0|out of bounds"):
        nb._member_noise_keys(key, 100, window=(-1, 10))
    with pytest.raises(ValueError, match=">= 0|out of bounds"):
        nb._member_noise_keys(key, 100, window=(0, -5))

    chain = nb.chain_noise(key, 30, 4, jnp.float32)
    with pytest.raises(ValueError, match="out of bounds"):
        chain.window(25, 10)
    with pytest.raises(ValueError, match=">= 0|out of bounds"):
        chain.window(-1, 5)


def test_noise_blocks_strict_validation_lows():
    key = jax.random.PRNGKey(0)
    with pytest.raises(ValueError):
        nb.noise_block_plan(True)
    with pytest.raises(ValueError):
        nb.draws_in_blocks(10, False)
    with pytest.raises(ValueError):
        nb.chain_noise(key, 20, 4, jnp.float32, 0, [5, -1])

    chain = nb.chain_noise(key, 20, 4, jnp.float32, 0, [2, 2])
    with pytest.raises(ValueError, match="keys_block"):
        chain.rows([chain.keys[0]])

    big_chain = nb.chain_noise(key, 120, 4, jnp.float32)
    with pytest.raises(ValueError, match="ndim >= 1"):
        nb.scan_with_noise(
            lambda c, xs: (c, c),
            jnp.zeros(4),
            (big_chain, jnp.asarray(1.0)),
        )
