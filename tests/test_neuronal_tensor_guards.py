"""Guard tests for NeuronalTensor validation, ownership, dtype, pose, and JSON roundtrip."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne import neuronal_tensor as nt
from jaxfne.connectivity import delay_steps_from_ms
from jaxfne.emitters import EdgeList, resolve_edge_tau_ms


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
