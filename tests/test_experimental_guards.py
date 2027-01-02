"""Tests of experimental guards, merged from 6 files; each part starts with its old file name."""
from __future__ import annotations

import json
import math
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import expm

import jaxfne as jtfne
import jaxfne.h3_decodability as h3_mod
from jaxfne import _noise_blocks as nb
from jaxfne import export as export_mod
from jaxfne import neuronal_tensor as nt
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
from jaxfne.anatomy_chen2023 import (
    _largest_remainder_counts,
    build_macaque_multi_area_columns,
    chen2023_area_composition,
    chen2023_hierarchy_specs,
    chen2023_layer_cell_types,
    chen2023_population_spec,
)
from jaxfne.connectivity import delay_steps_from_ms
from jaxfne.emitters import (
    EdgeList,
    IzhikevichParams,
    resolve_edge_tau_ms,
    simulate_edge_recurrent_izhikevich_rbd,
)
from jaxfne.emitters_lif import _SCAN_STATE_DTYPE, EVENT_SCAN_STATE_FIELDS
from jaxfne.experimental_hpc.contracts import FlatNet, RuntimeStatic, SelectorSpec
from jaxfne.h3_decodability import (
    H3ProtocolConfig,
    _fit_ridge_ovr,
    build_trial_dataset,
    chance_accuracy,
    linear_decode_accuracy,
    run_localized_rbs_trial,
    trial_drive_schedule,
)
from jaxfne.h4_matrix import (
    H4ProtocolConfig,
    build_ring_params_edges,
    build_ring_params_edges_km,
    detect_curve_peaks,
    factorial_design_matrix,
    ring_delay_pattern,
)
from jaxfne.pcl_topology import (
    EVENT_SCAN_RESET_THRESHOLD,
    EventScanBoundary,
    EventScanDrive,
    accumulate_shared_update,
    apply_event_scan_boundary,
    check_event_scan_boundary,
    check_event_scan_w_update,
    dvs_feed_arrays,
    dvs_feed_ranks,
    event_scan_events,
    event_scan_tables,
    inhibition_visit_order,
    local_inhibition_blocks,
    pcl_event_scan_boundary,
    pcl_grid_origins,
    resolve_local_inhibition,
    scan_inhibition_triplets,
    validate_footprint,
)
from jaxfne.tfne import (
    Cross,
    Ordered,
    Project,
    TFNEAmbiguousExpansion,
    TFNEError,
    TFNEInvalidProportion,
    TFNEMissingPolicy,
    TFNEProjectionRedundant,
    _allocate_counts,
    _validate_geometry_body,
    compose_delay_metadata,
    normalize,
    parse,
    realize,
    resolve,
    to_configuration,
    to_neuronal_tensor,
)

# --- exp_contracts_storage_noise_guards ---
# Regression guards for exponential integrators, HPC contracts, edge storage, and noise blocks.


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


# --- neuronal_tensor_guards ---
# Guard tests for NeuronalTensor validation, ownership, dtype, pose, and JSON roundtrip.


def _ampa_static(reversal: float = 0.0) -> nt.StaticParams:
    return nt.StaticParams(dT_ms=5.0, reversal_potentials_mV={"AMPA": reversal})


def _nmda_static(reversal: float = 0.0) -> nt.StaticParams:
    return nt.StaticParams(dT_ms=40.0, reversal_potentials_mV={"NMDA": reversal})


def _two_area_parallel_velocity_tensor(emitter: str) -> nt.NeuronalTensor:
    """Two areas with parallel AMPA (velocity) and NMDA (constant delay) edges."""
    kw = {"emitter": "adex"} if emitter == "adex" else {}
    areas = [
        nt.Area(
            name="V1",
            layers=[nt.Layer(name="L4", n_neurons=3, neuron_types=[nt.NeuronType.make("E", **kw)])],
            pose=nt.Pose3D(translation=(0.0, 0.0, 0.0)),
        ),
        nt.Area(
            name="V4",
            layers=[nt.Layer(name="L4", n_neurons=3, neuron_types=[nt.NeuronType.make("E", **kw)])],
            pose=nt.Pose3D(translation=(10.0, 0.0, 0.0)),
        ),
    ]
    conns = [
        nt.AreaConnection(
            source_area="V1", source_layer="L4", source_neuron_type="E",
            target_area="V4", target_layer="L4", target_neuron_type="E",
            mechanism="AMPA", static=_ampa_static(),
            conduction_velocity_m_per_s=1.0,
        ),
        nt.AreaConnection(
            source_area="V1", source_layer="L4", source_neuron_type="E",
            target_area="V4", target_layer="L4", target_neuron_type="E",
            mechanism="NMDA", static=_nmda_static(),
            delay_ms=2.5,
        ),
    ]
    return nt.NeuronalTensor(areas=areas, area_connections=conns, name="parallel_vel")


def test_velocity_delay_does_not_clobber_parallel_constant_edge_izhi():
    """A velocity rule must only overwrite delays of its own rule's edges (current route)."""
    dt_ms = 0.5
    tensor = _two_area_parallel_velocity_tensor("izhikevich")
    model = jtfne.construct(
        tensor,
        nt.RuntimeConfiguration(seed=0, duration_ms=5.0, dt_ms=dt_ms, emitter="izhikevich"),
    )
    edges = model.params["edge_list"]
    pre = np.asarray(edges.pre)
    post = np.asarray(edges.post)
    steps = np.asarray(edges.delay_steps)
    tau = np.asarray(resolve_edge_tau_ms(edges, jnp.float32))
    pos = np.asarray(model.params["positions"], dtype=np.float64)

    nmda_mask = np.isclose(tau, 40.0)
    ampa_mask = np.isclose(tau, 5.0)
    assert np.any(nmda_mask) and np.any(ampa_mask)
    # Parallel NMDA constant-delay edges must keep 2.5 ms -> 5 steps.
    assert np.all(steps[nmda_mask] == delay_steps_from_ms(2.5, dt_ms))
    expected_ampa = [
        delay_steps_from_ms(float(np.linalg.norm(pos[a] - pos[b])) / 1.0, dt_ms)
        for a, b in zip(pre[ampa_mask].tolist(), post[ampa_mask].tolist())
    ]
    assert steps[ampa_mask].tolist() == expected_ampa


def test_velocity_delay_does_not_clobber_parallel_constant_edge_adex():
    """A velocity rule must only overwrite delays of its own rule's edges (adex route)."""
    tensor = _two_area_parallel_velocity_tensor("adex")
    model = jtfne.construct(
        tensor,
        nt.RuntimeConfiguration(seed=0, duration_ms=5.0, dt_ms=0.5, emitter="adex"),
    )
    st = model.static["adex"]
    rec = np.asarray(st["receptor"])
    rec_names = list(st["receptor_names"])
    ampa_id = next(i for i, name in enumerate(rec_names) if name.startswith("AMPA"))
    nmda_id = next(i for i, name in enumerate(rec_names) if name.startswith("NMDA"))
    delays = np.asarray(st["delay_ms"], dtype=np.float64)
    pos = np.asarray(model.params["positions"], dtype=np.float64)
    pre = np.asarray(st["pre"])
    post = np.asarray(st["post"])

    nmda_mask = rec == nmda_id
    ampa_mask = rec == ampa_id
    assert np.any(nmda_mask) and np.any(ampa_mask)
    np.testing.assert_allclose(delays[nmda_mask], 2.5, rtol=0.0, atol=1e-12)
    expected_ampa = np.linalg.norm(pos[pre[ampa_mask]] - pos[post[ampa_mask]], axis=1)
    np.testing.assert_allclose(delays[ampa_mask], expected_ampa, rtol=1e-12, atol=1e-12)


def test_velocity_delay_two_parallel_velocity_rules_keep_distinct_velocities():
    """Two velocity rules on distinct mechanisms sharing endpoints each use their own velocity."""
    dt_ms = 0.5
    areas = [
        nt.Area(
            name="V1",
            layers=[nt.Layer(name="L4", n_neurons=3, neuron_types=[nt.NeuronType.make("E")])],
            pose=nt.Pose3D(translation=(0.0, 0.0, 0.0)),
        ),
        nt.Area(
            name="V4",
            layers=[nt.Layer(name="L4", n_neurons=3, neuron_types=[nt.NeuronType.make("E")])],
            pose=nt.Pose3D(translation=(10.0, 0.0, 0.0)),
        ),
    ]
    conns = [
        nt.AreaConnection(
            source_area="V1", source_layer="L4", source_neuron_type="E",
            target_area="V4", target_layer="L4", target_neuron_type="E",
            mechanism="AMPA", static=_ampa_static(),
            conduction_velocity_m_per_s=1.0,
        ),
        nt.AreaConnection(
            source_area="V1", source_layer="L4", source_neuron_type="E",
            target_area="V4", target_layer="L4", target_neuron_type="E",
            mechanism="NMDA", static=_nmda_static(),
            conduction_velocity_m_per_s=2.0,
        ),
    ]
    tensor = nt.NeuronalTensor(areas=areas, area_connections=conns, name="two_vel")
    model = jtfne.construct(
        tensor,
        nt.RuntimeConfiguration(seed=0, duration_ms=5.0, dt_ms=dt_ms, emitter="izhikevich"),
    )
    edges = model.params["edge_list"]
    pre = np.asarray(edges.pre)
    post = np.asarray(edges.post)
    steps = np.asarray(edges.delay_steps)
    tau = np.asarray(resolve_edge_tau_ms(edges, jnp.float32))
    pos = np.asarray(model.params["positions"], dtype=np.float64)

    ampa_mask = np.isclose(tau, 5.0)
    nmda_mask = np.isclose(tau, 40.0)
    assert np.any(ampa_mask) and np.any(nmda_mask)
    exp_ampa = [
        delay_steps_from_ms(float(np.linalg.norm(pos[a] - pos[b])) / 1.0, dt_ms)
        for a, b in zip(pre[ampa_mask].tolist(), post[ampa_mask].tolist())
    ]
    exp_nmda = [
        delay_steps_from_ms(float(np.linalg.norm(pos[a] - pos[b])) / 2.0, dt_ms)
        for a, b in zip(pre[nmda_mask].tolist(), post[nmda_mask].tolist())
    ]
    assert steps[ampa_mask].tolist() == exp_ampa
    assert steps[nmda_mask].tolist() == exp_nmda


def test_x64_model_preserves_float64_in_h0_and_native_edge_signs():
    """With x64 enabled and dtype='float64', H0 and _native_edge_signs keep float64 precision."""
    prev_x64 = bool(jax.config.read("jax_enable_x64"))
    try:
        jax.config.update("jax_enable_x64", True)
        h_exact = 1.0 + 1e-12
        tensor = nt.make_minimal_ei_tensor(n=6, h=h_exact)
        model = jtfne.construct(
            tensor,
            nt.RuntimeConfiguration(seed=0, duration_ms=2.0, dt_ms=0.5, dtype="float64"),
        )
        assert model.params["emitter"].v0.dtype == jnp.float64
        h0 = model.params["hdp_initial_H"]
        assert h0.dtype == jnp.float64
        assert float(h0[0]) == h_exact

        # Sub-float32-normal magnitude must survive _native_edge_signs in float64.
        tiny_w = jnp.asarray([1e-50], dtype=jnp.float64)
        edges = EdgeList(
            pre=jnp.asarray([0], dtype=jnp.int32),
            post=jnp.asarray([1], dtype=jnp.int32),
            weight=tiny_w,
            receptor_index=jnp.asarray([0], dtype=jnp.int32),
            tau_ms=jnp.asarray([5.0], dtype=jnp.float64),
        )
        emitter = SimpleNamespace(
            v0=jnp.asarray([0.0, 0.0], dtype=jnp.float64),
            sign=jnp.asarray([1.0, -1.0], dtype=jnp.float64),
        )
        resolved = nt._native_edge_signs(edges, emitter)
        assert resolved.dtype == np.float64
        assert float(resolved[0]) == pytest.approx(1e-50, rel=1e-12, abs=0.0)
    finally:
        jax.config.update("jax_enable_x64", prev_x64)


def test_neuron_type_fraction_rejects_partial_negative_nonfinite_zero_sum_and_duplicates():
    """Bridge must refuse malformed NeuronType.fraction and duplicate NeuronType names."""
    # Partial declaration (some None, some set).
    partial = nt.NeuronalTensor(areas=[nt.Area(name="V1", layers=[nt.Layer(
        name="L4", n_neurons=10,
        neuron_types=[nt.NeuronType.make("E", fraction=0.8), nt.NeuronType.make("PV")],
    )])])
    with pytest.raises(ValueError, match="partial"):
        nt.neuronal_tensor_to_configuration(partial)

    # Duplicate NeuronType names within one layer.
    dup = nt.NeuronalTensor(areas=[nt.Area(name="V1", layers=[nt.Layer(
        name="L4", n_neurons=10,
        neuron_types=[nt.NeuronType.make("E", fraction=0.5), nt.NeuronType.make("E", fraction=0.5)],
    )])])
    with pytest.raises(ValueError, match="duplicate"):
        nt.neuronal_tensor_to_configuration(dup)

    # Negative, NaN, inf, bool, np.bool_, str.
    for bad in (-0.2, math.nan, math.inf, -math.inf, True, np.bool_(True), "0.5"):
        t = nt.NeuronalTensor(areas=[nt.Area(name="V1", layers=[nt.Layer(
            name="L4", n_neurons=10,
            neuron_types=[nt.NeuronType.make("E", fraction=bad)],  # type: ignore[arg-type]
        )])])
        with pytest.raises(ValueError, match="fraction"):
            nt.neuronal_tensor_to_configuration(t)

    # Zero-sum across a layer (individual 0.0 allowed when sum > 0).
    zero_sum = nt.NeuronalTensor(areas=[nt.Area(name="V1", layers=[nt.Layer(
        name="L4", n_neurons=10,
        neuron_types=[nt.NeuronType.make("E", fraction=0.0), nt.NeuronType.make("PV", fraction=0.0)],
    )])])
    with pytest.raises(ValueError, match="positive"):
        nt.neuronal_tensor_to_configuration(zero_sum)


def test_merge_refuses_baseline_drive_and_background_noise():
    """merge_neuronal_tensors must refuse tensors carrying baseline_drive or background_noise."""
    base = nt.make_minimal_ei_tensor(n=4, area_name="V1")
    with_drive = nt.NeuronalTensor(
        areas=[nt.Area(name="V2", layers=[nt.Layer(
            name="L1", n_neurons=4, neuron_types=[nt.NeuronType.make("E")]
        )])],
        baseline_drive={"E": 1.5},
        name="driven",
    )
    with pytest.raises(ValueError, match="baseline_drive"):
        nt.merge_neuronal_tensors([with_drive, base])

    with_noise = nt.NeuronalTensor(
        areas=[nt.Area(name="V2", layers=[nt.Layer(
            name="L1", n_neurons=4, neuron_types=[nt.NeuronType.make("E")]
        )])],
        background_noise=nt.BackgroundNoise(rate_hz=10.0, amplitude=1.0, seed=0),
        name="noisy",
    )
    with pytest.raises(ValueError, match="background_noise"):
        nt.merge_neuronal_tensors([base, with_noise])


@pytest.mark.parametrize("bad", [True, False, np.bool_(True), "1.0"])
def test_connection_numeric_validators_reject_bool_and_str(bad):
    """Numeric validators reject bool, np.bool_, and str rather than coercing them."""
    with pytest.raises(ValueError):
        nt.InterConnection(
            source_layer="L4", source_neuron_type="E",
            target_layer="L4", target_neuron_type="E",
            mechanism="AMPA", static=_ampa_static(),
            conduction_velocity_m_per_s=bad,
        )
    with pytest.raises(ValueError):
        nt.InterConnection(
            source_layer="L4", source_neuron_type="E",
            target_layer="L4", target_neuron_type="E",
            mechanism="AMPA", static=_ampa_static(),
            probability=bad,
        )
    with pytest.raises(ValueError):
        nt.InterConnection(
            source_layer="L4", source_neuron_type="E",
            target_layer="L4", target_neuron_type="E",
            mechanism="AMPA", static=_ampa_static(),
            delay_ms=bad,
        )
    with pytest.raises(ValueError):
        nt.AreaConnection(
            source_area="V1", source_layer="L4", source_neuron_type="E",
            target_area="V2", target_layer="L4", target_neuron_type="E",
            mechanism="AMPA", static=_ampa_static(),
            delay_ms=bad,
        )
    # AdEx reversal potential validator.
    bad_conn = nt.InterConnection(
        source_layer="L4", source_neuron_type="E",
        target_layer="L4", target_neuron_type="E",
        mechanism="AMPA",
        static=nt.StaticParams(dT_ms=5.0, reversal_potentials_mV={"AMPA": bad}),
        delay_ms=1.0,
    )
    adex_tensor = nt.NeuronalTensor(areas=[nt.Area(
        name="V1",
        layers=[nt.Layer(name="L4", n_neurons=4, neuron_types=[nt.NeuronType.make("E", emitter="adex")])],
        inter_connections=[bad_conn],
    )])
    with pytest.raises(ValueError, match="reversal"):
        nt.neuronal_tensor_to_adex_configuration(adex_tensor)


@pytest.mark.parametrize("bad_n", [True, False, np.bool_(True), 1.5, "4", 0, -2])
def test_layer_n_neurons_rejects_non_positive_non_integral_bool_str(bad_n):
    """Bridge refuses bool, np.bool_, float, str, and non-positive Layer.n_neurons."""
    tensor = nt.NeuronalTensor(areas=[nt.Area(name="V1", layers=[nt.Layer(
        name="L4", n_neurons=bad_n, neuron_types=[nt.NeuronType.make("E")],  # type: ignore[arg-type]
    )])])
    with pytest.raises(ValueError, match="n_neurons"):
        nt.neuronal_tensor_to_configuration(tensor)


def test_geometry_pose_plastic_and_duplicate_area_guards():
    """Validate Geometry3D, Pose3D, PlasticParams, edge weight helper, and duplicate Area names."""
    # Geometry3D: valid point range (0.0, 0.0) stays accepted; bad shapes/bounds refused.
    assert nt.Geometry3D(z_range=(0.0, 0.0)).z_range == (0.0, 0.0)
    for bad_range in (
        [0.0, 1.0],
        (0.0,),
        (0.0, 0.5, 1.0),
        (0.8, 0.2),
        (math.nan, 1.0),
        (0.0, math.inf),
        (False, 1.0),
        (0.0, np.bool_(True)),
        ("0.0", "1.0"),
    ):
        with pytest.raises(ValueError):
            nt.Geometry3D(x_range=bad_range)  # type: ignore[arg-type]

    # Pose3D: invalid plane, rotation_deg, translation.
    with pytest.raises(ValueError):
        nt.Pose3D(plane="zx")  # type: ignore[arg-type]
    for bad_rot in (math.nan, math.inf, True, np.bool_(True), "45"):
        with pytest.raises(ValueError):
            nt.Pose3D(rotation_deg=bad_rot)  # type: ignore[arg-type]
    for bad_tr in ([0.0, 0.0, 0.0], (0.0, 0.0), (0.0, math.nan, 0.0), (True, 0.0, 0.0), (0.0, "1", 0.0)):
        with pytest.raises(ValueError):
            nt.Pose3D(translation=bad_tr)  # type: ignore[arg-type]

    # PlasticParams: non-finite / bool / str w_mech and H.
    for bad_val in (math.nan, math.inf, True, np.bool_(True), "1.0"):
        with pytest.raises(ValueError):
            nt.PlasticParams(w_mech=bad_val)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            nt.PlasticParams(H=bad_val)  # type: ignore[arg-type]

    # _connection_edge_weight: catches bad static.g_mech and mutated plastic.w_mech.
    for bad_g in (math.nan, math.inf, True, np.bool_(True), "2.0"):
        conn = nt.InterConnection(
            source_layer="L4", source_neuron_type="E",
            target_layer="L4", target_neuron_type="E",
            mechanism="AMPA",
            static=nt.StaticParams(dT_ms=5.0, g_mech={"AMPA": bad_g}),
        )
        with pytest.raises(ValueError):
            nt._connection_edge_weight(conn, 4)

    # Duplicate Area.name refused at bridge time.
    dup_area = nt.NeuronalTensor(areas=[
        nt.Area(name="V1", layers=[nt.Layer(name="L4", n_neurons=4, neuron_types=[nt.NeuronType.make("E")])]),
        nt.Area(name="V1", layers=[nt.Layer(name="L4", n_neurons=4, neuron_types=[nt.NeuronType.make("E")])]),
    ])
    with pytest.raises(ValueError, match="duplicate"):
        nt.neuronal_tensor_to_configuration(dup_area)


def test_pose_identity_ignores_value_tag():
    """Pose3D(value_tag='calibrated') is geometrically identity and emits no tensor_pose."""
    pose_cal = nt.Pose3D(value_tag="calibrated")
    tensor = nt.NeuronalTensor(areas=[nt.Area(
        name="V1",
        layers=[nt.Layer(name="L4", n_neurons=4, neuron_types=[nt.NeuronType.make("E")])],
        pose=pose_cal,
    )])
    assert nt._tensor_pose_spec(tensor) is None
    cfg = nt.neuronal_tensor_to_configuration(tensor)
    assert "tensor_pose" not in cfg.metadata

    # Unpickled/restored Area without _pose_specified treats calibrated identity as unspecified.
    area = nt.Area(
        name="V1",
        layers=[nt.Layer(name="L4", n_neurons=4, neuron_types=[nt.NeuronType.make("E")])],
        inter_connections=(),
    )
    area.__dict__.pop("_pose_specified", None)
    object.__setattr__(area, "pose", pose_cal)
    area.__dict__.pop("_pose_specified", None)
    area.__post_init__()
    assert area._pose_specified is False


def test_json_roundtrip_geometry_tuples_and_explicit_empty_w0(tmp_path):
    """load() returns tuple Geometry3D ranges and refuses explicit empty trained_w0 dict."""
    tensor = nt.NeuronalTensor(areas=[nt.Area(
        name="V1",
        layers=[nt.Layer(
            name="L4", n_neurons=4,
            neuron_types=[nt.NeuronType.make("E")],
            geometry=nt.Geometry3D(x_range=(0.1, 0.9), y_range=(0.2, 0.8), z_range=(0.3, 0.7)),
        )],
    )])
    path = tmp_path / "geo.json"
    nt.save_neuronal_tensor(tensor, path)
    loaded = nt.load(path)
    geo = loaded.areas[0].layers[0].geometry
    assert isinstance(geo.x_range, tuple) and geo.x_range == (0.1, 0.9)
    assert isinstance(geo.y_range, tuple) and geo.y_range == (0.2, 0.8)
    assert isinstance(geo.z_range, tuple) and geo.z_range == (0.3, 0.7)

    # Explicit empty trained_w0 dict must raise, not silently collapse to None.
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["trained_w0"] = {}
    bad_path = tmp_path / "empty_w0.json"
    bad_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises((ValueError, TypeError)):
        nt.load(bad_path)

    # Explicit non-mapping w0_provenance must raise, not silently fall back.
    raw2 = json.loads(path.read_text(encoding="utf-8"))
    raw2["w0_provenance"] = []
    bad_path2 = tmp_path / "bad_prov.json"
    bad_path2.write_text(json.dumps(raw2), encoding="utf-8")
    with pytest.raises((ValueError, TypeError)):
        nt.load(bad_path2)
_SCALAR_GUARD_MATRIX = (
    True,
    False,
    np.bool_(True),
    np.array(True),
    jnp.bool_(True),
    10**400,
    1 + 2j,
    np.array(1 + 2j),
    b"12",
    bytearray(b"12"),
    np.str_("1.0"),
    np.array("1.0"),
    np.bytes_(b"1.0"),
    np.array(b"1.0"),
    np.array(True, dtype=object),
    np.array("1.0", dtype=object),
    np.array([1.0]),
    np.array([True]),
    np.array(["1.0"]),
    np.array([b"1.0"]),
)


@pytest.mark.parametrize("bad", _SCALAR_GUARD_MATRIX)
def test_connection_and_bridge_scalar_guards_reject_matrix(bad):
    """_is_bool_or_str callers and spread/sigma helpers reject the full scalar matrix."""
    with pytest.raises(ValueError):
        nt.InterConnection(
            source_layer="L4", source_neuron_type="E",
            target_layer="L4", target_neuron_type="E",
            mechanism="AMPA", static=_ampa_static(),
            conduction_velocity_m_per_s=bad,
        )
    with pytest.raises(ValueError):
        nt.InterConnection(
            source_layer="L4", source_neuron_type="E",
            target_layer="L4", target_neuron_type="E",
            mechanism="AMPA", static=_ampa_static(),
            probability=bad,
        )
    with pytest.raises(ValueError):
        nt.InterConnection(
            source_layer="L4", source_neuron_type="E",
            target_layer="L4", target_neuron_type="E",
            mechanism="AMPA", static=_ampa_static(),
            delay_ms=bad,
        )
    with pytest.raises(ValueError):
        nt.AreaConnection(
            source_area="V1", source_layer="L4", source_neuron_type="E",
            target_area="V2", target_layer="L4", target_neuron_type="E",
            mechanism="AMPA", static=_ampa_static(),
            delay_ms=bad,
        )
    with pytest.raises(ValueError):
        nt._check_connection_spatial_sigma(bad, label="InterConnection")
    with pytest.raises(ValueError):
        nt._check_connection_spatial_radius(bad, label="InterConnection")
    with pytest.raises(ValueError):
        nt._check_spread_std(bad, label="AreaConnection", key="delay_std_ms")
    with pytest.raises(ValueError):
        nt._check_finite_real(bad, label="Geometry3D", name="x_range[0]")

    bad_conn = nt.InterConnection(
        source_layer="L4", source_neuron_type="E",
        target_layer="L4", target_neuron_type="E",
        mechanism="AMPA",
        static=nt.StaticParams(dT_ms=5.0, reversal_potentials_mV={"AMPA": bad}),
        delay_ms=1.0,
    )
    izhi_tensor = nt.NeuronalTensor(areas=[nt.Area(
        name="V1",
        layers=[nt.Layer(name="L4", n_neurons=4, neuron_types=[nt.NeuronType.make("E")])],
        inter_connections=[bad_conn],
    )])
    with pytest.raises(ValueError, match="reversal"):
        nt.neuronal_tensor_to_configuration(izhi_tensor)

    adex_tensor = nt.NeuronalTensor(areas=[nt.Area(
        name="V1",
        layers=[nt.Layer(name="L4", n_neurons=4, neuron_types=[nt.NeuronType.make("E", emitter="adex")])],
        inter_connections=[bad_conn],
    )])
    with pytest.raises(ValueError, match="reversal"):
        nt.neuronal_tensor_to_adex_configuration(adex_tensor)

    n_tensor = nt.NeuronalTensor(areas=[nt.Area(name="V1", layers=[nt.Layer(
        name="L4", n_neurons=bad, neuron_types=[nt.NeuronType.make("E")],  # type: ignore[arg-type]
    )])])
    # A positive Python int above float range passes integral validation and is
    # refused downstream when computing the layer's finite neuron share.
    expected_match = "neuron share" if isinstance(bad, int) and not isinstance(bad, bool) and bad > 0 else "n_neurons"
    with pytest.raises(ValueError, match=expected_match):
        nt.neuronal_tensor_to_configuration(n_tensor)


# --- pcl_topology_guards ---
# Red-first guard tests for jaxfne.pcl_topology validation and edge cases.


def _base_feed_kw(dt_ms: float = 0.5, n_steps: int = 2) -> dict:
    return dict(
        dt_ms=dt_ms,
        n_steps=n_steps,
        origins_x=[0],
        origins_y=[0],
        size=(2, 2),
        weights=np.ones((1, 2, 2, 2), dtype=np.float64),
        nx=1,
        ny=1,
        nd=1,
        t0_us=0,
    )


def _base_scan_tables_kw(**overrides) -> dict:
    kw = dict(
        nx=2,
        ny=1,
        nd=1,
        cx=1,
        cy=1,
        cd=1,
        origins_x=[0, 1],
        origins_y=[0],
        size=(1, 1),
        weights=np.zeros((1, 2, 1, 1), dtype=np.float64),
        c_cover={(0, 0): [(0, 0)], (1, 0): [(0, 0)]},
        c_ox=[0],
        c_oy=[0],
        c_size=(2, 1),
        c_weights=np.zeros((1, 2, 1, 1), dtype=np.float64),
        vw=2,
        vh=1,
        inhib_range=(0, 0),
    )
    kw.update(overrides)
    return kw


def _base_li_kw(**overrides) -> dict:
    kw = dict(
        v=np.array([0.0, 0.0]),
        adapt=np.array([0.0, 0.0]),
        t_last=np.array([0.0, 0.0]),
        t_spike=np.array([0.0, 0.0]),
        t_now=1.0,
        thr=1.0,
        inputs=np.array([[0.0, 0.0]]),
        inhib=np.zeros((2, 2)),
        tau_m=10.0,
        tau_adapt=10.0,
        delta_adapt=0.0,
        delta_rp=0.0,
        tau_rp=5.0,
        v_reset=0.0,
        neg_limit=-5.0,
        adaptive=False,
        rounds=1,
    )
    kw.update(overrides)
    return kw


def _make_state(n: int = 2) -> dict[str, np.ndarray]:
    state: dict[str, np.ndarray] = {}
    for field in EVENT_SCAN_STATE_FIELDS:
        dtype = _SCAN_STATE_DTYPE[field]
        state[field] = np.zeros((n,), dtype=dtype)
    return state


# H1: whole-microsecond dt_ms rounding (mirroring emitters_lif)
@pytest.mark.parametrize("dt_ms", [1.001, 1.003, 1.005, 1.007, 2.002])
def test_h1_whole_us_rounding_accepts_float_representable_values(dt_ms: float) -> None:
    assert dt_ms * 1000.0 != math.floor(dt_ms * 1000.0)
    t = np.array([0], dtype=np.int64)
    z = np.array([0], dtype=np.int64)
    cur, arr = dvs_feed_arrays(t, z, z, z, **_base_feed_kw(dt_ms=dt_ms, n_steps=2))
    assert cur.shape == (2, 1) and arr.shape == (2, 1)
    ev = event_scan_events(t, z, z, z, dt_ms=dt_ms, n_steps=2, vw=2, vh=2)
    assert ev.shape == (1, 4)


@pytest.mark.parametrize("dt_ms", [0.5005, 1e306, 10**400, float("inf"), float("nan")])
def test_h1_whole_us_rounding_rejects_bad_dt(dt_ms: float | int) -> None:
    t = np.array([0], dtype=np.int64)
    z = np.array([0], dtype=np.int64)
    with pytest.raises(ValueError, match="dt_ms"):
        dvs_feed_arrays(t, z, z, z, **_base_feed_kw(dt_ms=dt_ms, n_steps=2))
    with pytest.raises(ValueError, match="dt_ms"):
        event_scan_events(t, z, z, z, dt_ms=dt_ms, n_steps=2, vw=2, vh=2)


# H2: inhibition_visit_order sort key handles non-integer ranks and large integer ties
def test_h2_inhibition_visit_order_non_integer_and_large_int_ranks() -> None:
    blocks = {
        "members": np.array([[0, 1]], dtype=np.int64),
        "member_mask": np.array([[True, True]], dtype=bool),
        "cell_group": np.array([0, 0], dtype=np.int64),
    }
    ranks_frac = np.array([[0.4, 0.0]], dtype=np.float64)
    order_frac = inhibition_visit_order(ranks_frac, blocks)
    assert order_frac.tolist() == [[[1, 0]]]

    big = 10**18
    ranks_big = np.array([[big + 1, big]], dtype=np.int64)
    order_big = inhibition_visit_order(ranks_big, blocks)
    assert order_big.tolist() == [[[1, 0]]]

    ranks_tie = np.array([[big, big]], dtype=np.int64)
    order_tie = inhibition_visit_order(ranks_tie, blocks)
    assert order_tie.tolist() == [[[0, 1]]]


# H3: inhibition_visit_order validates member_mask bool dtype and members int dtype
def test_h3_inhibition_visit_order_validates_dtypes() -> None:
    ranks = np.array([[0.0, 1.0]], dtype=np.float64)
    bad_mask = {
        "members": np.array([[0, 1]], dtype=np.int64),
        "member_mask": np.array([[1, 1]], dtype=np.int64),
        "cell_group": np.array([0, 0], dtype=np.int64),
    }
    with pytest.raises(ValueError, match="member_mask"):
        inhibition_visit_order(ranks, bad_mask)

    bad_members = {
        "members": np.array([[0.0, 1.0]], dtype=np.float64),
        "member_mask": np.array([[True, True]], dtype=bool),
        "cell_group": np.array([0, 0], dtype=np.int64),
    }
    with pytest.raises(ValueError, match="members"):
        inhibition_visit_order(ranks, bad_members)

    bool_members = {
        "members": np.array([[False, True]], dtype=bool),
        "member_mask": np.array([[True, True]], dtype=bool),
        "cell_group": np.array([0, 0], dtype=np.int64),
    }
    with pytest.raises(ValueError, match="members"):
        inhibition_visit_order(ranks, bool_members)

    u64_members = {
        "members": np.array([[0, 2**63]], dtype=np.uint64),
        "member_mask": np.array([[True, True]], dtype=bool),
        "cell_group": np.array([0, 0], dtype=np.int64),
    }
    with pytest.raises(ValueError, match="member"):
        inhibition_visit_order(ranks, u64_members)


# H4: accumulate_shared_update validates shape[1], int non-bool groups, range, and non-empty
def test_h4_accumulate_shared_update_guards() -> None:
    shared = np.zeros((2, 3), dtype=np.float64)
    with pytest.raises(ValueError, match="disagree"):
        accumulate_shared_update(shared, [0, 1], np.zeros((2, 2)))
    with pytest.raises(ValueError, match="group_of_edge"):
        accumulate_shared_update(shared, np.array([0.0, 1.9]), np.zeros((2, 3)))
    with pytest.raises(ValueError, match="group_of_edge"):
        accumulate_shared_update(shared, np.array([False, True]), np.zeros((2, 3)))
    with pytest.raises(ValueError, match="group_of_edge"):
        accumulate_shared_update(shared, [0, 2], np.zeros((2, 3)))
    with pytest.raises(ValueError, match="group_of_edge"):
        accumulate_shared_update(shared, [-1, 0], np.zeros((2, 3)))
    with pytest.raises(ValueError, match="group_of_edge"):
        accumulate_shared_update(shared, [], np.zeros((0, 3)))
    with pytest.raises(ValueError, match="group_of_edge"):
        accumulate_shared_update(shared, np.array([0, 2**63], dtype=np.uint64), np.zeros((2, 3)))


# H5: resolve_local_inhibition checks dte < 0, t_now < spk, is_real_scalar, and finiteness
def test_h5_resolve_local_inhibition_guards() -> None:
    # dte < 0: cell 0 spikes and tries to inhibit cell 1 whose t_last is in the future
    with pytest.raises(ValueError, match="t_last"):
        resolve_local_inhibition(
            **_base_li_kw(
                t_last=np.array([0.0, 5.0]),
                inputs=np.array([[2.0, 0.0]]),
                t_now=1.0,
            )
        )
    # t_now < t_spike (when t_spike != 0)
    with pytest.raises(ValueError, match="t_spike"):
        resolve_local_inhibition(
            **_base_li_kw(
                t_spike=np.array([5.0, 0.0]),
                t_now=1.0,
            )
        )
    # Non-finite array and scalar checks
    with pytest.raises(ValueError, match="v"):
        resolve_local_inhibition(**_base_li_kw(v=np.array([np.nan, 0.0])))
    with pytest.raises(ValueError, match="inputs"):
        resolve_local_inhibition(**_base_li_kw(inputs=np.array([[np.inf, 0.0]])))
    with pytest.raises(ValueError, match="inhib"):
        resolve_local_inhibition(
            **_base_li_kw(inhib=np.array([[0.0, np.nan], [0.0, 0.0]]))
        )
    with pytest.raises(ValueError, match="delta_rp"):
        resolve_local_inhibition(**_base_li_kw(delta_rp=True))
    with pytest.raises(ValueError, match="thr"):
        resolve_local_inhibition(**_base_li_kw(thr=True))
    with pytest.raises(ValueError, match="v_reset"):
        resolve_local_inhibition(**_base_li_kw(v_reset=float("nan")))
    with pytest.raises(ValueError, match="neg_limit"):
        resolve_local_inhibition(**_base_li_kw(neg_limit=float("-inf")))
    with pytest.raises(ValueError, match="t_now"):
        resolve_local_inhibition(**_base_li_kw(t_now=float("nan")))
    with pytest.raises(ValueError, match="tau_adapt"):
        resolve_local_inhibition(**_base_li_kw(adaptive=True, tau_adapt=True))
    with pytest.raises(ValueError, match="delta_adapt"):
        resolve_local_inhibition(**_base_li_kw(adaptive=True, delta_adapt=float("inf")))


def test_h5_resolve_local_inhibition_preserves_zero_weight_ref_sub() -> None:
    # Pinned oracle quirk: subtracting refe + ada[e] during inhibition even at zero weight.
    res = resolve_local_inhibition(
        **_base_li_kw(
            v=np.array([0.0, 0.5]),
            t_last=np.array([1.0, 1.0]),
            t_spike=np.array([0.0, 1.0]),
            t_now=1.0,
            inputs=np.array([[2.0, 0.0]]),
            inhib=np.zeros((2, 2)),
            delta_rp=0.25,
            tau_rp=5.0,
        )
    )
    assert res["winners"].tolist() == [True, False]
    # Cell 1 was visited (0.5 - 0.25 = 0.25) AND inhibited at weight 0 (0.25 - 0.25 = 0.0).
    assert np.isclose(res["v_next"][1], 0.0)


# H6: _checked_feed_inputs (dvs_feed_arrays & dvs_feed_ranks)
def test_h6_feed_inputs_validate_ndim_dtype_and_origins() -> None:
    z = np.array([0], dtype=np.int64)
    kw = _base_feed_kw()
    with pytest.raises(ValueError, match="1-D"):
        dvs_feed_arrays(np.array([[0]], dtype=np.int64), z, z, z, **kw)
    with pytest.raises(ValueError, match="integers"):
        dvs_feed_arrays(np.array([0.0]), z, z, z, **kw)
    with pytest.raises(ValueError, match="integers"):
        dvs_feed_arrays(z, np.array([False]), z, z, **kw)
    with pytest.raises(ValueError, match="uint64"):
        dvs_feed_ranks(np.array([2**63], dtype=np.uint64), z, z, z, **kw)
    with pytest.raises(ValueError, match="origins_x"):
        dvs_feed_arrays(z, z, z, z, **{**kw, "origins_x": [0.5]})
    with pytest.raises(ValueError, match="origins_y"):
        dvs_feed_ranks(z, z, z, z, **{**kw, "origins_y": [True]})
    with pytest.raises(ValueError, match="origins_x"):
        dvs_feed_arrays(z, z, z, z, **{**kw, "origins_x": [float("nan")]})


def test_h6_dvs_feed_ranks_preserves_unfed_zero() -> None:
    # Pinned oracle quirk: unfed cells map to 0.0.
    ranks = dvs_feed_ranks(
        np.array([100], dtype=np.int64),
        np.array([0], dtype=np.int64),
        np.array([0], dtype=np.int64),
        np.array([0], dtype=np.int64),
        **_base_feed_kw(dt_ms=0.5, n_steps=2),
    )
    assert ranks.tolist() == [[100.0], [0.0]]


# M9: local_inhibition_blocks enforces 1-D integer non-bool arrays and non-bool weights
def test_m9_local_inhibition_blocks_guards() -> None:
    g = np.array([0, 0], dtype=np.int64)
    z = np.array([0], dtype=np.int64)
    o = np.array([1], dtype=np.int64)
    w = np.array([1.0], dtype=np.float64)
    with pytest.raises(ValueError, match="1-D"):
        local_inhibition_blocks(g, np.array([[0]], dtype=np.int64), o, w)
    with pytest.raises(ValueError, match="integers"):
        local_inhibition_blocks(g, np.array([0.0]), o, w)
    with pytest.raises(ValueError, match="integers"):
        local_inhibition_blocks(np.array([False, True]), z, o, w)
    with pytest.raises(ValueError, match="uint64"):
        local_inhibition_blocks(g, np.array([2**63], dtype=np.uint64), o, w)
    with pytest.raises(ValueError, match="real"):
        local_inhibition_blocks(g, z, o, np.array([True]))


# M10: uint64 -> int64 wraparound & bin subtraction overflow
def test_m10_uint64_and_bin_overflow_guards() -> None:
    big_u = np.array([2**63], dtype=np.uint64)
    z = np.array([0], dtype=np.int64)
    with pytest.raises(ValueError, match="uint64"):
        event_scan_events(big_u, z, z, z, dt_ms=0.5, n_steps=2, vw=2, vh=2)
    # Bin subtraction overflow: t_max=INT64_MAX, t0_us=0, n_steps=2, dt_ms=1.0
    max_i = np.array([np.iinfo(np.int64).max], dtype=np.int64)
    with pytest.raises(ValueError):
        dvs_feed_arrays(max_i, z, z, z, **_base_feed_kw(dt_ms=1.0, n_steps=2))
    with pytest.raises(ValueError):
        event_scan_events(max_i, z, z, z, dt_ms=1.0, n_steps=2, vw=2, vh=2)
    # Huge t0_us that would overflow int64 subtraction
    with pytest.raises(ValueError):
        event_scan_events(
            np.array([0], dtype=np.int64),
            z,
            z,
            z,
            dt_ms=1.0,
            n_steps=2,
            vw=2,
            vh=2,
            t0_us=10**25,
        )
    # EventScanDrive uint64 overflow in events and groups
    tables = event_scan_tables(**_base_scan_tables_kw())
    groups = np.array([0, 1, 2], dtype=np.int64)
    empty = np.zeros(0, dtype=np.int64)
    blocks = local_inhibition_blocks(groups, empty, empty, np.zeros(0))
    ev_u = np.array([[2**63, 0, 0, 0]], dtype=np.uint64)
    with pytest.raises(ValueError, match="uint64"):
        EventScanDrive(ev_u, tables, blocks, groups, dt_ms=0.5, n_steps=2)
    grp_u = np.array([0, 1, 2**63], dtype=np.uint64)
    ev_ok = np.array([[0, 0, 0, 0]], dtype=np.int64)
    with pytest.raises(ValueError, match="uint64"):
        EventScanDrive(ev_ok, tables, blocks, grp_u, dt_ms=0.5, n_steps=2)


# M11: c_cover requires 2-element non-str/bytes sequences of non-bool Integral, no duplicates
def test_m11_c_cover_guards() -> None:
    bad_covers = [
        {(0, 0): [(0, 0)], (1, 0): ["00"]},
        {(0, 0): [(0, 0)], (1, 0): [(0, 0, 0)]},
        {(0, 0): [(0, 0)], (1, 0): [(True, 0)]},
        {(0, 0): [(0, 0)], (1, 0): [(0.0, 0)]},
        {(0, 0): [(0, 0), (0, 0)], (1, 0): [(0, 0)]},
        {"00": [(0, 0)], (1, 0): [(0, 0)]},
        {(0, 0, 0): [(0, 0)], (1, 0): [(0, 0)]},
        {(False, 0): [(0, 0)], (1, 0): [(0, 0)]},
    ]
    for cov in bad_covers:
        with pytest.raises(ValueError, match="c_cover"):
            event_scan_tables(**_base_scan_tables_kw(c_cover=cov))


# M12: masked-out lateral_weights / topdown_weights are ignored (required by F4 regression test)
def test_m12_ignores_nonzero_out_of_window_weights() -> None:
    lat_self = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float64)
    tables_self = event_scan_tables(
        **_base_scan_tables_kw(
            inhib_range=(1, 0), lateral_on=True, lateral_weights=lat_self
        )
    )
    assert tables_self["lat_w"] is None
    lat_far = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
    tables_far = event_scan_tables(
        **_base_scan_tables_kw(
            inhib_range=(0, 0), lateral_on=True, lateral_weights=lat_far
        )
    )
    assert tables_far["lat_w"] is None
    td_out = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
    tables_td = event_scan_tables(
        **_base_scan_tables_kw(
            cx=2,
            c_ox=[0, 1],
            c_oy=[0],
            c_size=(1, 1),
            c_weights=np.zeros((1, 1, 1, 1), dtype=np.float64),
            c_cover={(0, 0): [(0, 0)], (1, 0): [(1, 0)]},
            topdown_on=True,
            topdown_weights=td_out,
        )
    )
    assert tables_td["td_w"] is None


# M13: scan_inhibition_triplets ignores diagonal entries (oracle initializes dense wi_s/wi_c)
def test_m13_scan_inhibition_triplets_skips_nonzero_diag() -> None:
    pre, post, mag = scan_inhibition_triplets(
        1, 1, 2, 1, 1, 2, 2,
        np.array([[0.5, 1.0], [2.0, 0.7]]),
        np.array([[0.3, 4.0], [5.0, 0.9]]),
    )
    assert bool((pre != post).all())
    assert mag.tolist() == [2.0, 1.0, 5.0, 4.0]


# M14: check_event_scan_boundary / apply_event_scan_boundary validate name str & field dtype
def test_m14_event_scan_boundary_type_guards() -> None:
    base = pcl_event_scan_boundary()
    # Pinned quirk: bool and np.bool_ allowed for flag field "CKH"
    for flag in (False, True, np.bool_(False)):
        reset = tuple((k, flag if k == "CKH" else v) for k, v in base.reset)
        check_event_scan_boundary(EventScanBoundary(base.carry, reset), label="t")

    # Non-string field name
    with pytest.raises(ValueError):
        check_event_scan_boundary(
            EventScanBoundary((123,) + base.carry[1:], base.reset), label="t"
        )
    # Bool for float field
    reset_bool_v = tuple((k, False if k == "V" else v) for k, v in base.reset)
    with pytest.raises(ValueError, match="V"):
        check_event_scan_boundary(EventScanBoundary(base.carry, reset_bool_v), label="t")
    # Bool for int field
    reset_bool_cnt = tuple((k, True if k == "CNT" else v) for k, v in base.reset)
    with pytest.raises(ValueError, match="CNT"):
        check_event_scan_boundary(EventScanBoundary(base.carry, reset_bool_cnt), label="t")
    # Float for int field
    reset_flt_cnt = tuple((k, 1.5 if k == "CNT" else v) for k, v in base.reset)
    with pytest.raises(ValueError, match="CNT"):
        check_event_scan_boundary(EventScanBoundary(base.carry, reset_flt_cnt), label="t")
    # Float/int for bool flag field "CKH"
    reset_int_ckh = tuple((k, 0 if k == "CKH" else v) for k, v in base.reset)
    with pytest.raises(ValueError, match="CKH"):
        check_event_scan_boundary(EventScanBoundary(base.carry, reset_int_ckh), label="t")
    # Int out of int32 range for CNT
    reset_oob_cnt = tuple((k, 2**32 if k == "CNT" else v) for k, v in base.reset)
    with pytest.raises(ValueError, match="CNT"):
        check_event_scan_boundary(EventScanBoundary(base.carry, reset_oob_cnt), label="t")
    # Valid apply works; mismatched state dtype kind fails
    state = _make_state(2)
    applied = apply_event_scan_boundary(
        state, base, v_thresh_pad=np.array([1.0, 1.0], dtype=np.float64)
    )
    assert applied["CKH"].dtype == np.bool_
    bad_state = dict(state, CNT=np.zeros((2,), dtype=np.float64))
    with pytest.raises(ValueError, match="CNT"):
        apply_event_scan_boundary(
            bad_state, base, v_thresh_pad=np.array([1.0, 1.0], dtype=np.float64)
        )
    # Narrower integer ref_dtype overflows on reset value that fits _SCAN_STATE_DTYPE
    reset_lup_big = tuple((k, 2**32 if k == "LUP" else v) for k, v in base.reset)
    narrow_state = dict(state, LUP=np.zeros((2,), dtype=np.int32))
    with pytest.raises(ValueError, match="LUP"):
        apply_event_scan_boundary(
            narrow_state,
            EventScanBoundary(base.carry, reset_lup_big),
            v_thresh_pad=np.array([1.0, 1.0], dtype=np.float64),
        )
    # Sanity check EVENT_SCAN_RESET_THRESHOLD only allowed on TH
    reset_bad_th = tuple(
        (k, EVENT_SCAN_RESET_THRESHOLD if k == "V" else v) for k, v in base.reset
    )
    with pytest.raises(ValueError, match="TH"):
        check_event_scan_boundary(EventScanBoundary(base.carry, reset_bad_th), label="t")


# M15: Sequence checks exclude (str, bytes, bytearray)
def test_m15_sequence_checks_exclude_bytes_and_bytearray() -> None:
    with pytest.raises(ValueError, match="size"):
        validate_footprint({"size": b"12"}, label="t")
    with pytest.raises(ValueError, match="size"):
        validate_footprint({"size": bytearray(b"12")}, label="t")
    with pytest.raises(ValueError, match="origins_x"):
        event_scan_tables(**_base_scan_tables_kw(nx=2, origins_x=b"01"))
    with pytest.raises(ValueError, match="origins_y"):
        event_scan_tables(**_base_scan_tables_kw(origins_y=bytearray(b"0")))
    with pytest.raises(ValueError, match="size"):
        event_scan_tables(**_base_scan_tables_kw(size=b"11"))
    with pytest.raises(ValueError, match="c_ox"):
        event_scan_tables(**_base_scan_tables_kw(c_ox=b"0"))
    with pytest.raises(ValueError, match="c_oy"):
        event_scan_tables(**_base_scan_tables_kw(c_oy=bytearray(b"0")))
    with pytest.raises(ValueError, match="c_size"):
        event_scan_tables(**_base_scan_tables_kw(c_size=b"21"))
    with pytest.raises(ValueError, match="inhib_range"):
        event_scan_tables(**_base_scan_tables_kw(inhib_range=b"00"))


# M16: EventScanDrive uses _scan_whole for ns/nc and wraps missing tables keys
def test_m16_event_scan_drive_tables_guards() -> None:
    tables = event_scan_tables(**_base_scan_tables_kw())
    groups = np.array([0, 1, 2], dtype=np.int64)
    empty = np.zeros(0, dtype=np.int64)
    blocks = local_inhibition_blocks(groups, empty, empty, np.zeros(0))
    ev = np.array([[0, 0, 0, 0]], dtype=np.int64)

    for bad_val in (True, 2.5, "2"):
        bad_t = dict(tables, ns=bad_val)
        with pytest.raises(ValueError, match="EventScanDrive"):
            EventScanDrive(ev, bad_t, blocks, groups, dt_ms=0.5, n_steps=2)

    pop = dict(
        mode="off",
        eLTP=0.0,
        eLTD=0.0,
        iLTP=0.0,
        iLTD=0.0,
        tau_ltp_us=10.0,
        tau_ltd_us=10.0,
        norm_factor=1.0,
        eta_inh=0.0,
    )
    w_upd = dict(
        rule="pcl_buffer_stdp",
        buffer_capacity=4,
        wi_s=np.zeros((1, 1)),
        wi_c=np.zeros((1, 1)),
        decay=np.zeros((3,)),
        simple=pop,
        complex=pop,
    )
    for missing_key in ("nd", "cd", "lat_on", "td_on"):
        bad_t = {k: v for k, v in tables.items() if k != missing_key}
        with pytest.raises(ValueError, match="EventScanDrive"):
            EventScanDrive(
                ev, bad_t, blocks, groups, dt_ms=0.5, n_steps=2, w_update=w_upd
            )
    with pytest.raises(ValueError, match="lat_on"):
        EventScanDrive(
            ev, dict(tables, lat_on=1), blocks, groups, dt_ms=0.5, n_steps=2, w_update=w_upd
        )


# Safe LOW guards
def test_low_guards_grid_origins_and_w_update_mode() -> None:
    for bad_n in (True, False, 2.5, -1):
        with pytest.raises(ValueError, match="pcl_grid_origins"):
            pcl_grid_origins(0, 4, 1, bad_n)  # type: ignore[arg-type]

    class _FakeMode:
        def __eq__(self, other: object) -> bool:
            return other == "off"

    pop = dict(
        mode=_FakeMode(),
        eLTP=0.0,
        eLTD=0.0,
        iLTP=0.0,
        iLTD=0.0,
        tau_ltp_us=10.0,
        tau_ltd_us=10.0,
        norm_factor=1.0,
        eta_inh=0.0,
    )
    w_upd = dict(
        rule="pcl_buffer_stdp",
        buffer_capacity=4,
        wi_s=np.zeros((1, 1)),
        wi_c=np.zeros((1, 1)),
        decay=np.zeros((2,)),
        simple=pop,
        complex=dict(pop, mode="off"),
    )
    with pytest.raises(ValueError, match="mode"):
        check_event_scan_w_update(
            w_upd, 2, nd=1, cd=1, lateral_on=False, topdown_on=False, label="t"
        )


# --- tfne_guards ---
# Focused guard tests for TFNE lexing, normalization, resolution, and bridges.


# --------------------------------------------------------------------------- #
# H1: implicit leaves and N-less objects must not raise UnboundLocalError
# --------------------------------------------------------------------------- #
def test_h1_implicit_and_nless_objects_resolve_without_unbound_local():
    prog = parse("A := [C = {E}];\nx : A O B : y\n")
    explicit = resolve(prog)
    assert explicit.nodes["A"].counts == {"E": 1}
    assert explicit.nodes["A"].proportions == {"E": 1.0}
    assert explicit.nodes["B"].counts == {"cell": 1}
    assert explicit.nodes["B"].proportions == {"cell": 1.0}


# --------------------------------------------------------------------------- #
# H2: scientific notation lexing and normalize -> parse round-trip
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "lit, expected",
    [
        ("1e-5", 1e-5),
        ("1E-5", 1e-5),
        ("1e+6", 1e6),
        ("2.5e-3", 2.5e-3),
        ("-3.5e-4", -3.5e-4),
        ("4e2", 400.0),
    ],
)
def test_h2_scientific_notation_lexes_and_round_trips(lit, expected):
    src = (
        f"O[k] := [direction = >; mechanism = AMPA; weight = {lit}];\n"
        "A := [C = {E}; N = 1];\nB := [C = {E}; N = 1];\n"
        "x : A O[k] B : y\n"
    )
    prog = parse(src)
    assert prog.rules["k"].params["weight"] == pytest.approx(expected)
    nf = normalize(prog)
    replayed = parse(nf)
    assert replayed.rules["k"].params["weight"] == pytest.approx(expected)
    assert normalize(replayed) == nf


@pytest.mark.parametrize("bad", ["1e", "1e+", "1e-", "1E", "-2e", "-2e+", "-2e-"])
def test_h2_malformed_exponent_rejected(bad):
    src = f"O[k] := [direction = >; weight = {bad}];\nx : A : y\n"
    with pytest.raises(TFNEError):
        parse(src)


# --------------------------------------------------------------------------- #
# H3: _emit_expr preserves precedence and associativity on normalize -> parse
# --------------------------------------------------------------------------- #
def test_h3_emit_expr_preserves_right_nested_ordered_and_project():
    p_ord = parse(
        "O[k] := [direction = >; mechanism = AMPA];\n"
        "O[j] := [direction = >; mechanism = AMPA];\n"
        "A := [C = {E}; N = 1];\nB := [C = {E}; N = 1];\nC := [C = {E}; N = 1];\n"
        "x : A O[k] (B O[j] C) : y\n"
    )
    assert isinstance(p_ord.system.body, Ordered)
    assert isinstance(p_ord.system.body.right, Ordered)
    nf_ord = normalize(p_ord)
    re_ord = parse(nf_ord)
    assert isinstance(re_ord.system.body, Ordered)
    assert isinstance(re_ord.system.body.right, Ordered)
    assert re_ord.system.body.rule == "k"
    assert re_ord.system.body.right.rule == "j"
    assert normalize(re_ord) == nf_ord

    p_proj = parse(
        "A := [C = {E}; N = 1];\nB := [C = {E}; N = 1];\nC := [C = {E}; N = 1];\n"
        "x : (A O B) > C : y\n"
    )
    assert isinstance(p_proj.system.body, Project)
    assert isinstance(p_proj.system.body.left, Ordered)
    nf_proj = normalize(p_proj)
    re_proj = parse(nf_proj)
    assert isinstance(re_proj.system.body, Project)
    assert isinstance(re_proj.system.body.left, Ordered)
    assert normalize(re_proj) == nf_proj

    p_proj_r = parse(
        "A := [C = {E}; N = 1];\nB := [C = {E}; N = 1];\nC := [C = {E}; N = 1];\n"
        "x : A > (B X C) : y\n"
    )
    assert isinstance(p_proj_r.system.body, Project)
    assert isinstance(p_proj_r.system.body.right, Cross)
    nf_proj_r = normalize(p_proj_r)
    re_proj_r = parse(nf_proj_r)
    assert isinstance(re_proj_r.system.body, Project)
    assert isinstance(re_proj_r.system.body.right, Cross)
    assert normalize(re_proj_r) == nf_proj_r


def test_h3_cross_parens_still_refused_by_s11():
    src = (
        "X[k] := [direction = <>; mechanism = AMPA];\n"
        "A := [C = {E}; N = 1];\nB := [C = {E}; N = 1];\nC := [C = {E}; N = 1];\n"
        "x : A X[k] (B X[k] C) : y\n"
    )
    p = parse(src)
    assert isinstance(p.system.body, Cross)
    assert isinstance(p.system.body.right, Cross)
    nf = normalize(p)
    re_p = parse(nf)
    assert isinstance(re_p.system.body, Cross)
    assert isinstance(re_p.system.body.right, Cross)
    with pytest.raises(TFNEAmbiguousExpansion, match="E_AMBIGUOUS_EXPANSION"):
        resolve(re_p)


# --------------------------------------------------------------------------- #
# H4: to_configuration separates distinct (mechanism, tau_ms) pairs
# --------------------------------------------------------------------------- #
def test_h4_to_configuration_distinguishes_custom_mechanism_tau_ms():
    src = (
        "O[r1] := [direction = >; mechanism = CUSTOM; tau_ms = 2.0; weight = 0.5];\n"
        "O[r2] := [direction = >; mechanism = CUSTOM; tau_ms = 8.0; weight = 0.5];\n"
        "A := [C = {E}; N = 1];\nB := [C = {E}; N = 1];\nC := [C = {E}; N = 1];\n"
        "x : A O[r1] B O[r2] C : y\n"
    )
    prog = parse(src)
    exp = resolve(prog)
    real = realize(exp, prog, seed=0)
    cfg = to_configuration(real, duration_ms=10.0, dt_ms=0.1)
    mechs = {m["name"]: m["params"]["tau_ms"] for m in cfg.metadata["circuit"]["mechanisms"]}
    conns = cfg.metadata["circuit"]["connections"]
    assert len(mechs) == 2
    assert set(mechs.values()) == {2.0, 8.0}
    conn_taus = {mechs[c["mechanism"]] for c in conns}
    assert conn_taus == {2.0, 8.0}


# --------------------------------------------------------------------------- #
# M1: _allocate_counts / _object_props validation
# --------------------------------------------------------------------------- #
def test_m1_duplicate_c_members_rejected():
    with pytest.raises(TFNEInvalidProportion, match="duplicate"):
        resolve(parse("A := [C = {E, E}; N = 2];\nx : A : y\n"))


def test_m1_negative_and_zero_map_counts_rejected():
    with pytest.raises(TFNEInvalidProportion):
        resolve(parse("A := [C = {E, PV}; N = {E: -1, PV: 2}];\nx : A : y\n"))
    with pytest.raises(TFNEInvalidProportion):
        resolve(parse("A := [C = {E, PV}; N = {E: 0, PV: 0}];\nx : A : y\n"))


def test_m1_missing_proportion_member_raises_typed_error():
    with pytest.raises((TFNEInvalidProportion, TFNEMissingPolicy)):
        _allocate_counts(["E", "PV"], {"E": 1.0}, 4, "A")
    with pytest.raises((TFNEInvalidProportion, TFNEMissingPolicy)):
        _allocate_counts(["E", "PV"], {"E": 1.0}, {"E": 2, "PV": 2}, "A")


@pytest.mark.parametrize("bad_n", [True, False, 1.5, float("inf"), float("nan")])
def test_m1_bad_scalar_and_map_n_rejected(bad_n):
    with pytest.raises(TFNEInvalidProportion):
        _allocate_counts(["E"], None, bad_n, "A")
    with pytest.raises(TFNEInvalidProportion):
        _allocate_counts(["E"], None, {"E": bad_n}, "A")


def test_m1_object_props_rejects_non_integral_n():
    with pytest.raises(TFNEInvalidProportion):
        resolve(parse("A := [C = {E}; N = 2.5];\nx : A : y\n"))
    with pytest.raises(TFNEInvalidProportion):
        resolve(parse("A := [C = {E}; N = {E: 2.5}];\nx : A : y\n"))


# --------------------------------------------------------------------------- #
# M2: to_neuronal_tensor handles x_range tuple, surfaces errors, checks conflict
# --------------------------------------------------------------------------- #
def test_m2_to_neuronal_tensor_preserves_range_and_checks_conflicts():
    # Build an ExplicitModel with a tuple x_range directly (matching _tfne_geometry_domains).
    base = resolve(parse("L1 := [C = {E}; N = 2];\nV1 := L1;\nx : V1 : y\n"))
    base.nodes["V1.L1"].geometry = {"x_range": (0.1, 0.9), "z0": 0.2, "z1": 0.6}
    tensor = to_neuronal_tensor(base)
    geo = tensor.areas[0].layers[0].geometry
    assert geo.x_range == (0.1, 0.9)
    assert geo.z_range == (0.2, 0.6)

    # Invalid geometry must raise TFNEError instead of silently falling back.
    bad = resolve(parse("L1 := [C = {E}; N = 2];\nV1 := L1;\nx : V1 : y\n"))
    bad.nodes["V1.L1"].geometry = {"x_range": ("bad", "val")}
    with pytest.raises(TFNEError):
        to_neuronal_tensor(bad)

    # Conflicting geometry across leaves in the same layer must raise TFNEError.
    conflict = resolve(
        parse(
            "L1 := [C = {E}; N = 1; G = [x0 = 0.0; x1 = 0.5]];\n"
            "L2 := [C = {E}; N = 1; G = [x0 = 0.5; x1 = 1.0]];\n"
            "V1 := {L1; L2};\nx : V1 : y\n"
        )
    )
    with pytest.raises(TFNEError, match="E_GEOMETRY_AMBIGUOUS"):
        to_neuronal_tensor(conflict)

    # Conflicting distribution across leaves in the same layer must raise TFNEError.
    dist_conflict = resolve(
        parse(
            "L1 := [C = {E}; N = 1; G = [distribution = uniform_random]];\n"
            "L2 := [C = {E}; N = 1; G = [distribution = grid]];\n"
            "V1 := {L1; L2};\nx : V1 : y\n"
        )
    )
    with pytest.raises(TFNEError, match="E_GEOMETRY_AMBIGUOUS"):
        to_neuronal_tensor(dist_conflict)


# --------------------------------------------------------------------------- #
# M3: to_neuronal_tensor restricts member-path scopes to selected cell type
# --------------------------------------------------------------------------- #
def test_m3_to_neuronal_tensor_member_path_restricts_cell_type():
    src = (
        "A := [C = {E, PV}; P = {E: 0.5, PV: 0.5}; N = 4];\n"
        "B := [C = {E, PV}; P = {E: 0.5, PV: 0.5}; N = 4];\n"
        "x : A[E] > B[PV] : y\n"
    )
    tensor = to_neuronal_tensor(resolve(parse(src)))
    conns = list(tensor.area_connections)
    assert len(conns) == 1
    assert conns[0].source_neuron_type == "E"
    assert conns[0].target_neuron_type == "PV"


# Note: M4 (refusing ruledef.kind != kind) is deferred because existing
# tests/test_tfne_algebra.py:1112-1123 invokes O[k] in X[k] position.


# --------------------------------------------------------------------------- #
# M5: _replicate_instance shares guards and PrefixApply preserves frontiers
# --------------------------------------------------------------------------- #
def test_m5_replicate_special_missing_base_raises_tfne_error():
    src = "S := MISSING[k];\nV := S^2;\nx : V : y\n"
    with pytest.raises(TFNEError, match="undefined"):
        resolve(parse(src))


def test_m5_prefix_apply_preserves_composite_frontiers():
    src = (
        "O[k] := [direction = >; mechanism = AMPA; weight = 0.5];\n"
        "A := [C = {E}; N = 1];\nB := [C = {E}; N = 1];\n"
        "SEG := A O B;\n"
        "V := O[k](SEG^2);\n"
        "x : V : y\n"
    )
    exp = resolve(parse(src))
    assert len(exp.relations) == 1
    rel = exp.relations[0]
    assert rel.pre_scopes == ("V.SEG.1.B",)
    assert rel.post_scopes == ("V.SEG.2.A",)


# --------------------------------------------------------------------------- #
# M6: projection redundancy catches member-path selections
# --------------------------------------------------------------------------- #
def test_m6_redundant_member_selection_projection_caught():
    src = (
        "O[k] := [direction = >];\n"
        "A := [C = {E, PV}; P = {E: 0.5, PV: 0.5}; N = 2];\n"
        "B := [C = {E, PV}; P = {E: 0.5, PV: 0.5}; N = 2];\n"
        "V := {A O[k] B; A[E] > B[E]};\n"
        "x : V : y\n"
    )
    with pytest.raises(TFNEProjectionRedundant, match="E_PROJECTION_REDUNDANT"):
        resolve(parse(src))

    # Same member route generated by rule and bare projection must be refused.
    same_member = (
        "O[k] := [direction = >];\n"
        "A := [C = {E, PV}; P = {E: 0.5, PV: 0.5}; N = 2];\n"
        "B := [C = {E, PV}; P = {E: 0.5, PV: 0.5}; N = 2];\n"
        "V := {A; B; A[E] O[k] B[E]; A[E] > B[E]};\n"
        "x : V : y\n"
    )
    with pytest.raises(TFNEProjectionRedundant, match="E_PROJECTION_REDUNDANT"):
        resolve(parse(same_member))

    # Member rule with coarser whole-leaf bare projection still overlaps.
    coarser = (
        "O[k] := [direction = >];\n"
        "A := [C = {E, PV}; P = {E: 0.5, PV: 0.5}; N = 2];\n"
        "B := [C = {E, PV}; P = {E: 0.5, PV: 0.5}; N = 2];\n"
        "V := {A; B; A[E] O[k] B[E]; A > B};\n"
        "x : V : y\n"
    )
    with pytest.raises(TFNEProjectionRedundant, match="E_PROJECTION_REDUNDANT"):
        resolve(parse(coarser))


def test_m6_disjoint_member_selection_projection_allowed():
    src = (
        "O[k] := [direction = >];\n"
        "A := [C = {E, PV}; P = {E: 0.5, PV: 0.5}; N = 2];\n"
        "B := [C = {E, PV}; P = {E: 0.5, PV: 0.5}; N = 2];\n"
        "V := {A; B; A[E] O[k] B[E]; A[PV] > B[PV]};\n"
        "x : V : y\n"
    )
    exp = resolve(parse(src))
    assert len(exp.relations) == 2


def test_m1_programmatic_bool_or_nonreal_proportion_rejected():
    from jaxfne.tfne import ObjDef, Program, System

    for bad_p in (True, False, "0.5"):
        prog = Program(
            defs={"A": ObjDef(name="A", kind="props", body={"C": {"set": ["E"]}, "P": {"map": {"E": bad_p}}, "N": 2})},
            rules={},
            system=System(x=None, x_type=None, body=parse("x : A : y").system.body, y=None, y_type=None),
        )
        with pytest.raises(TFNEInvalidProportion):
            resolve(prog)


# --------------------------------------------------------------------------- #
# M7: cyclic object definitions raise TFNEError instead of RecursionError
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "src",
    [
        "A := B;\nB := A;\nx : A : y\n",
        "A := A;\nx : A : y\n",
        "A := A^2;\nx : A : y\n",
    ],
)
def test_m7_cyclic_object_definitions_raise_tfne_error(src):
    with pytest.raises(TFNEError, match="[Cc]yclic"):
        resolve(parse(src))


# --------------------------------------------------------------------------- #
# Safe LOW checks
# --------------------------------------------------------------------------- #
def test_low_delay_bool_rejected():
    from jaxfne.tfne import _validate_tfne_delay_ms

    with pytest.raises(TFNEError, match="E_DELAY_OUT_OF_RANGE"):
        _validate_tfne_delay_ms("k", True)
    with pytest.raises(TFNEError, match="E_DELAY_OUT_OF_RANGE"):
        _validate_tfne_delay_ms("k", False)


@pytest.mark.parametrize("bad_prob", [True, False, {"a": 1}, "bad"])
def test_low_rule_connection_params_probability_rejected(bad_prob):
    from jaxfne.tfne import _rule_connection_params

    with pytest.raises(TFNEError):
        _rule_connection_params({"probability": bad_prob}, "k")


@pytest.mark.parametrize(
    "geo",
    [
        {"x_range": "01"},
        {"x_range": (0.1, 0.5, 0.9)},
        {"x_range": (0.1,)},
        {"x_range": (False, True)},
        {"x0": False, "x1": 1.0},
        {"x0": 0.0, "x1": True},
    ],
)
def test_low_validate_geometry_body_rejects_bad_types(geo):
    with pytest.raises(TFNEInvalidProportion):
        _validate_geometry_body("L1", geo)


def test_low_compose_delay_metadata_validates_keys_and_numbers():
    # Mismatched keys
    with pytest.raises(TFNEError):
        compose_delay_metadata([{"declared_ms": {"r0": 1.0}, "realized_steps": {}, "dt_ms": 0.1}])
    # Non-positive / non-finite / bool dt_ms
    for bad_dt in (0.0, -0.1, math.nan, math.inf, True):
        with pytest.raises(TFNEError):
            compose_delay_metadata([{"declared_ms": {}, "realized_steps": {}, "dt_ms": bad_dt}])
    # Negative / non-finite / bool ms
    for bad_ms in (-1.0, math.nan, math.inf, True):
        with pytest.raises(TFNEError):
            compose_delay_metadata(
                [{"declared_ms": {"r0": bad_ms}, "realized_steps": {"r0": 1}, "dt_ms": 0.1}]
            )


# --- h3_h4_export_guards ---
# Regression guards for Protocol H3/H4 validation, continuation, and export helpers.


def _ring3_params_edges(*, delay_steps: int = 0) -> tuple[IzhikevichParams, EdgeList]:
    jdtype = jnp.float32
    n = 3
    params = IzhikevichParams(
        v0=jnp.full((n,), -65.0, dtype=jdtype),
        u0=jnp.zeros((n,), dtype=jdtype),
        a=jnp.full((n,), 0.02, dtype=jdtype),
        b=jnp.full((n,), 0.2, dtype=jdtype),
        c=jnp.full((n,), -65.0, dtype=jdtype),
        d=jnp.full((n,), 8.0, dtype=jdtype),
        drive=jnp.zeros((n,), dtype=jdtype),
        sign=jnp.ones((n,), dtype=jdtype),
        W=jnp.zeros((n, n), dtype=jdtype),
        source_scale=jnp.ones((n,), dtype=jdtype),
        labels=("E", "E", "E"),
        layer_labels=("L4", "L4", "L4"),
        source_calibration_status="uncalibrated_izhikevich_native_current",
    )
    ds = jnp.full((n,), delay_steps, dtype=jnp.int32)
    edges = EdgeList(
        pre=jnp.asarray([0, 1, 2], dtype=jnp.int32),
        post=jnp.asarray([1, 2, 0], dtype=jnp.int32),
        weight=jnp.asarray([6.0, 6.0, 6.0], dtype=jdtype),
        receptor_index=jnp.asarray([0, 0, 0], dtype=jnp.int32),
        tau_ms=jnp.asarray([3.0, 3.0, 3.0], dtype=jdtype),
        delay_steps=ds,
    )
    return params, edges


# ---------------------------------------------------------------------------
# H3: localized RBS continuation at t0 > 0
# ---------------------------------------------------------------------------
def test_continuation_preserves_baseline_h_and_adds_delta_h():
    params, edges = _ring3_params_edges(delay_steps=0)
    n_steps = 40
    t0 = 15
    delta_h = 0.25
    k = 1
    drive = jnp.full((n_steps, 3), 25.0, dtype=jnp.float32)

    cfg_zero = H3ProtocolConfig(
        delta_h=0.0,
        perturbation_step=t0,
        kappa_h=0.4,
        beta_h=0.5,
        lag_steps=(2, 5),
        train_seeds=(1,),
        test_seeds=(2,),
    )
    cfg_pert = H3ProtocolConfig(
        delta_h=delta_h,
        perturbation_step=t0,
        kappa_h=0.4,
        beta_h=0.5,
        lag_steps=(2, 5),
        train_seeds=(1,),
        test_seeds=(2,),
    )

    tr_base = run_localized_rbs_trial(
        params, edges, n_steps=n_steps, perturbed_index=k, seed=7, cfg=cfg_zero, drive_schedule=drive
    )
    tr_pert = run_localized_rbs_trial(
        params, edges, n_steps=n_steps, perturbed_index=k, seed=7, cfg=cfg_pert, drive_schedule=drive
    )

    # Confirm the baseline H actually drifted away from 1.0 before t0.
    h_pre = np.asarray(tr_base["state"]["H_trace"][t0 - 1], dtype=np.float32)
    assert np.any(np.abs(h_pre - 1.0) > 1e-4)

    # Unperturbed coordinates at step t0 must match the unperturbed continuation,
    # not be wiped back to 1.0.
    h_base_t0 = np.asarray(tr_base["state"]["H_trace"][t0], dtype=np.float32)
    h_pert_t0 = np.asarray(tr_pert["state"]["H_trace"][t0], dtype=np.float32)
    for j in range(3):
        if j != k:
            assert h_pert_t0[j] == pytest.approx(h_base_t0[j], abs=1e-5)

    # And the perturbed coordinate must be shifted by delta_h relative to baseline.
    _, _, _, st0 = simulate_edge_recurrent_izhikevich_rbd(
        params,
        edges,
        t0,
        cfg_pert.dt_ms,
        __import__("jax").random.PRNGKey(7),
        drive_schedule=drive[:t0],
        init_state={"H": jnp.ones((3,), dtype=jnp.float32)},
        rbd_family=cfg_pert.rbd_family,
        beta_h=cfg_pert.beta_h,
        kappa_h=cfg_pert.kappa_h,
        tau_h_ms=cfg_pert.tau_h_ms,
        dtype="float32",
        noise_scale=0.0,
    )
    h0_end = np.asarray(st0["H_final"], dtype=np.float32)
    assert not np.allclose(h0_end, 1.0, atol=1e-4)
    # Check that post-t0 segment received H_final = h0_end + delta_h * e_k via monkeypatch.
    seen_inits: list[dict] = []

    def _spy(p, e, ns, dt, key, **kw):
        seen_inits.append(dict(kw.get("init_state") or {}))
        return simulate_edge_recurrent_izhikevich_rbd(p, e, ns, dt, key, **kw)

    old = h3_mod.simulate_edge_recurrent_izhikevich_rbd
    h3_mod.simulate_edge_recurrent_izhikevich_rbd = _spy
    try:
        run_localized_rbs_trial(
            params, edges, n_steps=n_steps, perturbed_index=k, seed=7, cfg=cfg_pert, drive_schedule=drive
        )
    finally:
        h3_mod.simulate_edge_recurrent_izhikevich_rbd = old

    expected = h0_end.copy()
    expected[k] += delta_h
    assert np.allclose(np.asarray(seen_inits[1]["H"]), expected, atol=1e-6)
    assert np.allclose(np.asarray(seen_inits[1]["H_final"]), expected, atol=1e-6)


def test_continuation_rejects_bad_h_shape(monkeypatch):
    params, edges = _ring3_params_edges(delay_steps=0)
    cfg = H3ProtocolConfig(
        delta_h=0.2,
        perturbation_step=5,
        lag_steps=(1,),
        train_seeds=(1,),
        test_seeds=(2,),
    )

    def _bad_sim(p, e, ns, dt, key, **kw):
        return (
            jnp.zeros((ns, 3), dtype=jnp.float32),
            jnp.zeros((ns, 3), dtype=jnp.float32),
            jnp.zeros((ns, 3), dtype=jnp.float32),
            {"H_final": jnp.ones((2,), dtype=jnp.float32), "H_trace": jnp.ones((ns, 3), dtype=jnp.float32)},
        )

    monkeypatch.setattr(h3_mod, "simulate_edge_recurrent_izhikevich_rbd", _bad_sim)
    with pytest.raises(ValueError, match="shape"):
        run_localized_rbs_trial(params, edges, n_steps=10, perturbed_index=0, seed=1, cfg=cfg)


def test_continuation_rejects_missing_h_state(monkeypatch):
    params, edges = _ring3_params_edges(delay_steps=0)
    cfg = H3ProtocolConfig(
        delta_h=0.2,
        perturbation_step=5,
        lag_steps=(1,),
        train_seeds=(1,),
        test_seeds=(2,),
    )

    def _missing_sim(p, e, ns, dt, key, **kw):
        return (
            jnp.zeros((ns, 3), dtype=jnp.float32),
            jnp.zeros((ns, 3), dtype=jnp.float32),
            jnp.zeros((ns, 3), dtype=jnp.float32),
            {"H_trace": jnp.ones((ns, 3), dtype=jnp.float32)},
        )

    monkeypatch.setattr(h3_mod, "simulate_edge_recurrent_izhikevich_rbd", _missing_sim)
    with pytest.raises(ValueError, match="H_final|H"):
        run_localized_rbs_trial(params, edges, n_steps=10, perturbed_index=0, seed=1, cfg=cfg)


# ---------------------------------------------------------------------------
# H3: decoder validation and intercept
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_n", [0, -2, True, False, 2.5])
def test_chance_accuracy_rejects_invalid_n_classes(bad_n):
    with pytest.raises(ValueError):
        chance_accuracy(bad_n)


@pytest.mark.parametrize("bad_lam", [0.0, -0.5, float("nan"), float("inf"), True])
def test_fit_ridge_ovr_rejects_invalid_lambda(bad_lam):
    X = np.eye(3, dtype=np.float64)
    y = np.array([0, 1, 2], dtype=np.int64)
    with pytest.raises(ValueError):
        _fit_ridge_ovr(X, y, 3, ridge_lambda=bad_lam)


def test_fit_ridge_ovr_rejects_nonfinite_and_invalid_classes():
    X_nan = np.array([[1.0, np.nan], [0.0, 1.0]])
    y = np.array([0, 1], dtype=np.int64)
    with pytest.raises(ValueError):
        _fit_ridge_ovr(X_nan, y, 2, ridge_lambda=1.0)
    with pytest.raises(ValueError):
        _fit_ridge_ovr(np.eye(2), y, 0, ridge_lambda=1.0)


def test_fit_ridge_ovr_includes_intercept_for_imbalanced_priors():
    X = np.zeros((10, 2), dtype=np.float64)
    y = np.array([1] * 8 + [0] * 2, dtype=np.int64)
    W, b = _fit_ridge_ovr(X, y, 2, ridge_lambda=1.0)
    assert b[1] > b[0]
    assert linear_decode_accuracy(X, y, X, y, n_classes=2, ridge_lambda=1.0) == pytest.approx(0.8)


def test_linear_decode_accuracy_rejects_nonfinite_inputs():
    X_ok = np.array([[0.0, 1.0], [1.0, 0.0]])
    X_bad = np.array([[0.0, np.inf], [1.0, 0.0]])
    y = np.array([0, 1], dtype=np.int64)
    with pytest.raises(ValueError):
        linear_decode_accuracy(X_bad, y, X_ok, y, n_classes=2, ridge_lambda=1.0)
    with pytest.raises(ValueError):
        linear_decode_accuracy(X_ok, y, X_bad, y, n_classes=2, ridge_lambda=1.0)
    with pytest.raises(ValueError):
        linear_decode_accuracy(X_ok, y, X_ok, y, n_classes=0, ridge_lambda=1.0)
    with pytest.raises(ValueError):
        linear_decode_accuracy(X_ok, y, X_ok, y, n_classes=2, ridge_lambda=0.0)


# ---------------------------------------------------------------------------
# H3: config, n_steps, drive schedule, and seed derivation guards
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "kwargs",
    [
        dict(delta_h=float("nan")),
        dict(delta_h=float("inf")),
        dict(delta_h=True),
        dict(ridge_lambda=0.0),
        dict(ridge_lambda=-1.0),
        dict(ridge_lambda=float("nan")),
        dict(n_shuffle=0),
        dict(n_shuffle=True),
        dict(dt_ms=0.0),
        dict(dt_ms=-1.0),
        dict(tau_h_ms=0.0),
        dict(tau_h_ms=float("inf")),
        dict(perturbation_step=-1),
        dict(perturbation_step=True),
        dict(lag_steps=()),
        dict(lag_steps=(-1, 2)),
        dict(lag_steps=(True,)),
        dict(train_seeds=()),
        dict(test_seeds=()),
        dict(train_seeds=(1, 1)),
        dict(test_seeds=(2, 2)),
        dict(train_seeds=(1, 2), test_seeds=(2, 3)),
        dict(train_seeds=(True,)),
    ],
)
def test_h3_protocol_config_validation(kwargs):
    base = dict(train_seeds=(1, 2), test_seeds=(3, 4), lag_steps=(1, 2))
    base.update(kwargs)
    with pytest.raises(ValueError):
        H3ProtocolConfig(**base)


def test_run_localized_rbs_trial_rejects_short_n_steps():
    params, edges = _ring3_params_edges(delay_steps=0)
    cfg = H3ProtocolConfig(perturbation_step=10, lag_steps=(2, 15), train_seeds=(1,), test_seeds=(2,))
    # n_steps must be strictly greater than t0 + max(lag_steps) == 25
    with pytest.raises(ValueError, match="n_steps"):
        run_localized_rbs_trial(params, edges, n_steps=25, perturbed_index=0, seed=1, cfg=cfg)


@pytest.mark.parametrize(
    "args",
    [
        (3, 2, 0),
        (0, 2, 0),
        (True, 2, 0),
        (10, 0, 0),
        (10, True, 0),
        (10, 2, -7920),
        (10, 2, True),
    ],
)
def test_trial_drive_schedule_validation(args):
    with pytest.raises(ValueError):
        trial_drive_schedule(*args)


def test_build_trial_dataset_seeds_do_not_collide_for_large_n(monkeypatch):
    captured_seeds: list[int] = []

    def _fake_trial(params, edges, *, n_steps, perturbed_index, seed, cfg, drive_schedule=None):
        captured_seeds.append(int(seed))
        return {"seed": int(seed), "perturbed_index": int(perturbed_index), "label": int(perturbed_index)}

    monkeypatch.setattr(h3_mod, "run_localized_rbs_trial", _fake_trial)
    n = 1001
    params = IzhikevichParams(
        v0=jnp.full((n,), -65.0, dtype=jnp.float32),
        u0=jnp.zeros((n,), dtype=jnp.float32),
        a=jnp.full((n,), 0.02, dtype=jnp.float32),
        b=jnp.full((n,), 0.2, dtype=jnp.float32),
        c=jnp.full((n,), -65.0, dtype=jnp.float32),
        d=jnp.full((n,), 8.0, dtype=jnp.float32),
        drive=jnp.zeros((n,), dtype=jnp.float32),
        sign=jnp.ones((n,), dtype=jnp.float32),
        W=jnp.zeros((n, n), dtype=jnp.float32),
        source_scale=jnp.ones((n,), dtype=jnp.float32),
        labels=tuple("E" for _ in range(n)),
        layer_labels=tuple("E" for _ in range(n)),
        source_calibration_status="uncalibrated_izhikevich_native_current",
    )
    edges = EdgeList(
        pre=jnp.arange(n, dtype=jnp.int32),
        post=jnp.roll(jnp.arange(n, dtype=jnp.int32), -1),
        weight=jnp.ones((n,), dtype=jnp.float32),
        receptor_index=jnp.zeros((n,), dtype=jnp.int32),
        tau_ms=jnp.full((n,), 3.0, dtype=jnp.float32),
        delay_steps=jnp.zeros((n,), dtype=jnp.int32),
    )
    cfg = H3ProtocolConfig(lag_steps=(1,), train_seeds=(0, 1), test_seeds=(2,))
    build_trial_dataset(params, edges, n_steps=10, seeds=(0, 1), cfg=cfg)
    assert len(captured_seeds) == 2 * n
    assert len(set(captured_seeds)) == len(captured_seeds)


# ---------------------------------------------------------------------------
# H4: ring builders, delay pattern, peak detection, factorial docstring
# ---------------------------------------------------------------------------
def test_build_ring_params_edges_accepts_np_integer():
    _, edges = build_ring_params_edges(3, delay_steps=np.int64(4))
    assert np.asarray(edges.delay_steps).tolist() == [4, 4, 4]


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(n_neurons=3, delay_steps=True),
        dict(n_neurons=3, delay_steps=False),
        dict(n_neurons=3, delay_steps=-1),
        dict(n_neurons=3, delay_steps=np.array([1, -2, 3])),
        dict(n_neurons=3, delay_steps=np.array([1.5, 2.0, 3.0])),
        dict(n_neurons=3, delay_steps=np.array([True, False, True])),
        dict(n_neurons=3, delay_steps=2, tau_ms=0.0),
        dict(n_neurons=3, delay_steps=2, tau_ms=float("nan")),
        dict(n_neurons=3, delay_steps=2, weight=float("inf")),
        dict(n_neurons=True, delay_steps=2),
    ],
)
def test_build_ring_params_edges_validation(kwargs):
    with pytest.raises(ValueError):
        build_ring_params_edges(**kwargs)


@pytest.mark.parametrize(
    "args,kwargs",
    [
        ((4, True), dict(arc_delay_steps=np.array([1]))),
        ((4, 0), dict(arc_delay_steps=np.array([]))),
        ((4, 2), dict(arc_delay_steps=np.array([1, -1]))),
        ((4, 2), dict(arc_delay_steps=np.array([1.5, 2.0]))),
        ((4, 2), dict(arc_delay_steps=np.array([True, False]))),
        ((4, 2), dict(arc_delay_steps=np.array([1, 2]), tau_ms=0.0)),
        ((4, 2), dict(arc_delay_steps=np.array([1, 2]), weight=float("nan"))),
    ],
)
def test_build_ring_params_edges_km_validation(args, kwargs):
    with pytest.raises(ValueError):
        build_ring_params_edges_km(*args, **kwargs)


def test_ring_delay_pattern_rejects_unknown_class():
    with pytest.raises(ValueError):
        ring_delay_pattern(3, delay_class="bogus", cfg=H4ProtocolConfig())  # type: ignore[arg-type]


def test_detect_curve_peaks_ignores_flat_plateaus():
    shuf = {k: 0.0 for k in range(1, 6)}
    plateau = {1: 0.0, 2: 0.5, 3: 0.5, 4: 0.5, 5: 0.0}
    assert detect_curve_peaks(plateau, shuf, min_excess=0.05) == []
    all_flat = {1: 0.5, 2: 0.5, 3: 0.5}
    assert detect_curve_peaks(all_flat, shuf, min_excess=0.05) == []
    strict_peak = {1: 0.0, 2: 0.5, 3: 0.0}
    assert detect_curve_peaks(strict_peak, shuf, min_excess=0.05) == [
        {"lag_steps": 2.0, "excess_mx": 0.5}
    ]


def test_factorial_design_docstring_matches_dummy_coding():
    X, _ = factorial_design_matrix()
    expected = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
        ]
    )
    assert np.array_equal(X, expected)
    doc = (factorial_design_matrix.__doc__ or "").lower()
    assert "effect-coded" not in doc
    assert "treatment" in doc or "dummy" in doc


# ---------------------------------------------------------------------------
# export.py: bbox_inches forwarding and atomic safe JSON writing
# ---------------------------------------------------------------------------
def test_save_figure_forwards_bbox_inches(tmp_path: Path):
    fig = MagicMock()
    out = tmp_path / "plot.png"
    with pytest.warns(DeprecationWarning):
        written = export_mod.save_figure(fig, out, dpi=200, bbox_inches=None)
    assert written == str(out)
    fig.savefig.assert_called_once_with(str(out), dpi=200, bbox_inches=None)


def test_safe_json_write_numpy_types_and_nonfinite(tmp_path: Path):
    out = tmp_path / "payload.json"
    payload = {
        np.int64(1): np.int64(7),
        "flag": np.bool_(True),
        "nan_np": np.float32(np.nan),
        "inf_np": np.float64(np.inf),
        "nan_py": float("nan"),
        "arr": np.array([1.0, np.nan, np.inf]),
        "np_str": np.str_("ok"),
        "np_bytes": np.bytes_(b"hi"),
    }
    export_mod._safe_json_write(payload, out)
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded == {
        "1": 7,
        "flag": True,
        "nan_np": None,
        "inf_np": None,
        "nan_py": None,
        "arr": [1.0, None, None],
        "np_str": "ok",
        "np_bytes": "hi",
    }
    assert isinstance(loaded["1"], int) and not isinstance(loaded["1"], bool)
    assert isinstance(loaded["flag"], bool)


def test_safe_json_write_is_atomic_on_error(tmp_path: Path, monkeypatch):
    out = tmp_path / "existing.json"
    out.write_text('{"keep": true}', encoding="utf-8")

    # Serialization failure leaves original file intact and no stray temp files.
    with pytest.raises(TypeError):
        export_mod._safe_json_write({"bad": object()}, out)
    assert out.read_text(encoding="utf-8") == '{"keep": true}'
    assert [p.name for p in tmp_path.iterdir()] == ["existing.json"]

    # os.replace failure also preserves original file and cleans up temp file.
    def _boom(src, dst):
        raise OSError("simulated replace failure")

    monkeypatch.setattr(os, "replace", _boom)
    with pytest.raises(OSError, match="simulated replace failure"):
        export_mod._safe_json_write({"new": 1}, out)
    assert out.read_text(encoding="utf-8") == '{"keep": true}'
    assert [p.name for p in tmp_path.iterdir()] == ["existing.json"]


# --- anatomy_chen2023_guards ---
# Guard tests for defects in jaxfne.anatomy_chen2023.


def test_h1_multi_area_connectivity_directions_do_not_leak() -> None:
    cfg = build_macaque_multi_area_columns(
        ("V1", "V4", "46d"),
        n_per_area=60,
        p_feedforward=0.35,
        p_feedback=0.15,
    )
    specs = cfg.metadata["inter_column_connectivity"]
    by_pair = {(s["source_area"], s["target_area"]): s for s in specs}
    assert set(by_pair) == {("V1", "V4"), ("V4", "V1"), ("V4", "46d"), ("46d", "V4")}
    for lo, hi in (("V1", "V4"), ("V4", "46d")):
        assert by_pair[(lo, hi)]["p_feedforward"] == 0.35
        assert by_pair[(lo, hi)]["p_feedback"] == 0.0
        assert by_pair[(hi, lo)]["p_feedforward"] == 0.0
        assert by_pair[(hi, lo)]["p_feedback"] == 0.15


def test_m4_full_schema_include_chc_in_pv_folds_chc() -> None:
    base = chen2023_area_composition("V1", schema="full", include_chc_in_pv=False)
    folded = chen2023_area_composition("V1", schema="full", include_chc_in_pv=True)
    assert set(folded) == set(base)
    assert base["CHC"] > 0.0
    assert folded["CHC"] == 0.0
    assert math.isclose(folded["PV"], base["PV"] + base["CHC"], abs_tol=1e-15)
    assert math.isclose(sum(folded.values()), 1.0, abs_tol=1e-12)

    spec = chen2023_population_spec("V1", 500, schema="full", include_chc_in_pv=True)
    assert spec["counts"]["CHC"] == 0
    assert sum(spec["counts"].values()) == 500


def test_m5_multi_area_records_z_band_source_and_documents_limit() -> None:
    cfg_gran = build_macaque_multi_area_columns(("V1", "V4"), n_per_area=60)
    assert cfg_gran.metadata["anatomy_preset"]["z_band_source"] == "V1"

    cfg_mixed = build_macaque_multi_area_columns(("V1", "F2"), n_per_area=60)
    assert cfg_mixed.metadata["anatomy_preset"]["z_band_source"] == "CANONICAL_Z_BANDS"

    doc = build_macaque_multi_area_columns.__doc__ or ""
    assert "layer_fractions" in doc


def test_m6_multi_area_rejects_duplicate_areas() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        build_macaque_multi_area_columns(("V1", "V1"), n_per_area=40)
    with pytest.raises(ValueError, match="duplicate"):
        build_macaque_multi_area_columns(("V1", "V4", "V1"), n_per_area=40)


def test_low_layer_cell_types_docstring_notes_four_class_folding() -> None:
    doc = chen2023_layer_cell_types.__doc__ or ""
    assert "four_class" in doc
    assert "LAMP5" in doc and "RELN" in doc and "VIP" in doc


def test_low_hierarchy_specs_rejects_bytes_and_keeps_preset_str() -> None:
    with pytest.raises(TypeError, match="bytes"):
        chen2023_hierarchy_specs(b"V1")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="bytes"):
        chen2023_hierarchy_specs(bytearray(b"V1"))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="str"):
        chen2023_hierarchy_specs([b"V1"])  # type: ignore[list-item]
    with pytest.raises(KeyError, match="Unknown preset hierarchy"):
        chen2023_hierarchy_specs("not_a_preset")
    specs = chen2023_hierarchy_specs("visual_ventral_2area", total_neurons_per_area=50)
    assert [s["area"] for s in specs] == ["V1", "V4"]


def test_low_largest_remainder_validates_inputs() -> None:
    assert _largest_remainder_counts({"A": 0.5, "B": 0.5}, 0) == {"A": 0, "B": 0}
    assert sum(_largest_remainder_counts({"A": 0.25, "B": 0.75}, 10).values()) == 10

    with pytest.raises(ValueError, match="empty"):
        _largest_remainder_counts({}, 10)
    with pytest.raises(ValueError, match="non-negative"):
        _largest_remainder_counts({"A": -0.2, "B": 1.2}, 10)
    with pytest.raises(ValueError, match="finite"):
        _largest_remainder_counts({"A": math.nan, "B": 1.0}, 10)
    with pytest.raises(ValueError, match="finite"):
        _largest_remainder_counts({"A": math.inf, "B": 0.0}, 10)
    with pytest.raises(ValueError, match="1.0"):
        _largest_remainder_counts({"A": 0.2, "B": 0.3}, 10)
    with pytest.raises(ValueError, match="total"):
        _largest_remainder_counts({"A": 0.5, "B": 0.5}, -1)
    with pytest.raises(ValueError, match="total"):
        _largest_remainder_counts({"A": 0.5, "B": 0.5}, True)


def test_largest_remainder_rejects_bad_fraction_scalars_and_handles_huge_total() -> None:
    import jax.numpy as jnp
    import numpy as np

    bad_vals = [
        True,
        False,
        np.bool_(True),
        jnp.bool_(True),
        np.array(True),
        np.array([1.0]),
        10**400,
        1 + 2j,
        "0.5",
        b"12",
        bytearray(b"12"),
        np.array("0.5"),
        np.array(b"0.5"),
        np.array(0.5, dtype=object),
    ]
    for bad in bad_vals:
        with pytest.raises(ValueError):
            _largest_remainder_counts({"A": bad, "B": 0.5}, 10)

    huge_total = 10**400
    counts = _largest_remainder_counts({"A": 1.0 / 3.0, "B": 2.0 / 3.0}, huge_total)
    assert sum(counts.values()) == huge_total
    assert all(isinstance(v, int) and v >= 0 for v in counts.values())

    # Sum slightly off 1.0 within abs_tol=1e-9 still sums to total exactly.
    near_total = 10**20
    counts2 = _largest_remainder_counts({"A": 0.5, "B": 0.5 + 1e-10}, near_total)
    assert sum(counts2.values()) == near_total

    # Below 2**53 too, sum slightly off 1.0 within abs_tol=1e-9 sums to total exactly.
    mid_total = 10**11
    counts3 = _largest_remainder_counts({"A": 0.5, "B": 0.5 + 1e-10}, mid_total)
    assert sum(counts3.values()) == mid_total


def test_build_macaque_multi_area_columns_rejects_str_bytes_bytearray() -> None:
    for bad in ("V1", b"V1", bytearray(b"V1")):
        with pytest.raises(TypeError):
            build_macaque_multi_area_columns(bad)  # type: ignore[arg-type]
