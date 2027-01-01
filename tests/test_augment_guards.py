"""Focused guard tests for jaxfne.augment (isolation, validation, refusals)."""

import math

import numpy as np
import pytest

from jaxfne import neuronal_tensor as nt
from jaxfne.augment import (
    H0,
    W0,
    AugmentationSpec,
    GeometryTransform,
    PoseEdit,
    RangeEdit,
    ScaleN,
    ThetaC,
    ThetaX,
    augment,
)


def _tensor_with_delay_and_prob(n=10):
    def _layer(name):
        return nt.Layer(
            name=name,
            n_neurons=n,
            neuron_types=[nt.NeuronType.make("E"), nt.NeuronType.make("PV")],
        )

    def _conn(layer):
        return nt.InterConnection(
            source_layer=layer,
            source_neuron_type="E",
            target_layer=layer,
            target_neuron_type="PV",
            mechanism="AMPA",
            static=nt.StaticParams(g_mech={"AMPA": 1.0}, dT_ms=2.0),
            plastic=nt.PlasticParams(w_mech=2.0, H=1.0),
            delay_ms=1.0,
            probability=0.5,
        )

    a0 = nt.Area(
        name="A0",
        layers=[_layer("L4")],
        inter_connections=[_conn("L4")],
    )
    return nt.NeuronalTensor(areas=[a0], name="aug_guards")


def _single_layer_tensor(neuron_types, n=10):
    layer = nt.Layer(name="L4", n_neurons=n, neuron_types=neuron_types)
    area = nt.Area(name="V1", layers=[layer])
    return nt.NeuronalTensor(areas=[area], name="aug_nt_guards")


def _duplicate_area_tensor():
    def _area():
        layer = nt.Layer(
            name="L4",
            n_neurons=10,
            neuron_types=[nt.NeuronType.make("E"), nt.NeuronType.make("PV")],
        )
        conn = nt.InterConnection(
            source_layer="L4",
            source_neuron_type="E",
            target_layer="L4",
            target_neuron_type="PV",
            mechanism="AMPA",
            static=nt.StaticParams(g_mech={"AMPA": 1.0}, dT_ms=2.0),
            plastic=nt.PlasticParams(w_mech=2.0, H=1.0),
            delay_ms=1.0,
            probability=0.5,
        )
        return nt.Area(name="V1", layers=[layer], inter_connections=[conn])

    return nt.NeuronalTensor(areas=[_area(), _area()], name="dup_area")


def test_thetax_g_only_ignores_untouched_invalid_dt():
    tensor = _tensor_with_delay_and_prob()
    tensor.areas[0].inter_connections[0].static.dT_ms = -1.0
    out, record = augment(tensor, AugmentationSpec(transforms=[ThetaX(g_factor=2.0)]))
    assert out.areas[0].inter_connections[0].static.g_mech["AMPA"] == pytest.approx(2.0)
    assert out.areas[0].inter_connections[0].static.dT_ms == -1.0
    assert [e.address for e in record.changes] == ["A0/inter/0.static.g_mech.AMPA"]


def test_thetac_delay_only_ignores_untouched_invalid_probability():
    tensor = _tensor_with_delay_and_prob()
    tensor.areas[0].inter_connections[0].probability = 1.5
    out, record = augment(tensor, AugmentationSpec(transforms=[ThetaC(delay_factor=2.0)]))
    assert out.areas[0].inter_connections[0].delay_ms == pytest.approx(2.0)
    assert out.areas[0].inter_connections[0].probability == 1.5
    assert [e.address for e in record.changes] == ["A0/inter/0.delay_ms"]


def test_thetac_probability_only_ignores_untouched_invalid_delay():
    tensor = _tensor_with_delay_and_prob()
    tensor.areas[0].inter_connections[0].delay_ms = -1.0
    out, record = augment(
        tensor, AugmentationSpec(transforms=[ThetaC(probability_factor=0.5)])
    )
    assert out.areas[0].inter_connections[0].probability == pytest.approx(0.25)
    assert out.areas[0].inter_connections[0].delay_ms == -1.0
    assert [e.address for e in record.changes] == ["A0/inter/0.probability"]


def test_thetax_and_thetac_still_refuse_invalid_requested_fields():
    tensor = _tensor_with_delay_and_prob()
    tensor.areas[0].inter_connections[0].static.dT_ms = -1.0
    with pytest.raises(ValueError, match="A0/inter/0.static.dT_ms"):
        augment(tensor, AugmentationSpec(transforms=[ThetaX(tau_factor=2.0)]))

    tensor = _tensor_with_delay_and_prob()
    tensor.areas[0].inter_connections[0].delay_ms = -1.0
    with pytest.raises(ValueError, match="A0/inter/0.delay_ms"):
        augment(tensor, AugmentationSpec(transforms=[ThetaC(delay_factor=2.0)]))

    tensor = _tensor_with_delay_and_prob()
    tensor.areas[0].inter_connections[0].probability = 1.5
    with pytest.raises(ValueError, match="A0/inter/0.probability"):
        augment(tensor, AugmentationSpec(transforms=[ThetaC(probability_factor=0.5)]))


def test_scale_n_refuses_duplicate_neuron_types():
    tensor = _single_layer_tensor(
        [nt.NeuronType.make("E", fraction=0.5), nt.NeuronType.make("E", fraction=0.5)]
    )
    with pytest.raises(ValueError, match="duplicate NeuronType"):
        augment(tensor, AugmentationSpec(transforms=[ScaleN(factor=2)]))


def test_scale_n_refuses_partial_neuron_type_fractions():
    tensor = _single_layer_tensor(
        [nt.NeuronType.make("E", fraction=0.7), nt.NeuronType.make("PV")]
    )
    with pytest.raises(ValueError, match="partial NeuronType.fraction"):
        augment(tensor, AugmentationSpec(transforms=[ScaleN(factor=2)]))


def test_geometry_refuses_nonfinite_resulting_pose():
    tensor = _tensor_with_delay_and_prob()
    tensor.areas[0].pose.translation = (1e308, 0.0, 0.0)
    with pytest.raises(ValueError, match="not finite"):
        augment(
            tensor,
            AugmentationSpec(
                transforms=[
                    GeometryTransform(
                        pose_edits=[PoseEdit(area="A0", translation_scale=10.0)]
                    )
                ]
            ),
        )

    tensor = _tensor_with_delay_and_prob()
    tensor.areas[0].pose.rotation_deg = 1e308
    with pytest.raises(ValueError, match="not finite"):
        augment(
            tensor,
            AugmentationSpec(
                transforms=[
                    GeometryTransform(
                        pose_edits=[PoseEdit(area="A0", rotation_deg=1e308)]
                    )
                ]
            ),
        )

    tensor = _tensor_with_delay_and_prob()
    tensor.areas[0].pose.translation = (1e308, 0.0, 0.0)
    with pytest.raises(ValueError, match="not finite"):
        augment(
            tensor,
            AugmentationSpec(
                transforms=[
                    GeometryTransform(
                        pose_edits=[PoseEdit(area="A0", translation=(1e308, 0.0, 0.0))]
                    )
                ]
            ),
        )


@pytest.mark.parametrize("bad_kv", [-1, -100, True, False, np.bool_(True), 1.5, "1"])
def test_augmentation_spec_refuses_bad_kv(bad_kv):
    with pytest.raises(ValueError, match="k_v"):
        AugmentationSpec(k_v=bad_kv)


def test_augmentation_spec_accepts_zero_and_numpy_int_kv():
    assert AugmentationSpec(k_v=0).k_v == 0
    assert AugmentationSpec(k_v=np.int64(7)).k_v == 7


def test_augmentation_spec_digest_normalizes_negative_zero():
    assert (
        AugmentationSpec(transforms=[H0(offset=-0.0)]).digest()
        == AugmentationSpec(transforms=[H0(offset=0.0)]).digest()
    )
    assert (
        AugmentationSpec(transforms=[H0(jitter=-0.0)]).digest()
        == AugmentationSpec(transforms=[H0(jitter=0.0)]).digest()
    )
    assert (
        AugmentationSpec(transforms=[ThetaC(delay_jitter=-0.0)]).digest()
        == AugmentationSpec(transforms=[ThetaC(delay_jitter=0.0)]).digest()
    )
    assert (
        AugmentationSpec(transforms=[ThetaX(g_jitter=-0.0)]).digest()
        == AugmentationSpec(transforms=[ThetaX(g_jitter=0.0)]).digest()
    )
    assert (
        AugmentationSpec(transforms=[W0(jitter=-0.0)]).digest()
        == AugmentationSpec(transforms=[W0(jitter=0.0)]).digest()
    )
    neg_geom = GeometryTransform(
        pose_edits=[PoseEdit(area="A0", translation=(-0.0, 0.0, -0.0), rotation_deg=-0.0)],
        range_edits=[RangeEdit(area="A0", layer="L4", x_range=(-0.0, 1.0))],
    )
    pos_geom = GeometryTransform(
        pose_edits=[PoseEdit(area="A0", translation=(0.0, 0.0, 0.0), rotation_deg=0.0)],
        range_edits=[RangeEdit(area="A0", layer="L4", x_range=(0.0, 1.0))],
    )
    assert (
        AugmentationSpec(transforms=[neg_geom]).digest()
        == AugmentationSpec(transforms=[pos_geom]).digest()
    )


def test_thetac_positive_delay_underflow_to_zero_refused():
    tensor = _tensor_with_delay_and_prob()
    tensor.areas[0].inter_connections[0].delay_ms = 1e-320
    with pytest.raises(ValueError, match="A0/inter/0.delay_ms"):
        augment(tensor, AugmentationSpec(transforms=[ThetaC(delay_factor=1e-10)]))


def test_thetac_zero_delay_remains_zero():
    tensor = _tensor_with_delay_and_prob()
    tensor.areas[0].inter_connections[0].delay_ms = 0.0
    out, record = augment(tensor, AugmentationSpec(transforms=[ThetaC(delay_factor=2.0)]))
    assert out.areas[0].inter_connections[0].delay_ms == 0.0
    assert math.isfinite(out.areas[0].inter_connections[0].delay_ms)
    assert record.changes == ()


@pytest.mark.parametrize("bad_bool", [True, False, np.bool_(True), np.bool_(False)])
def test_stored_bool_values_refused_across_axes(bad_bool):
    tensor = _tensor_with_delay_and_prob()
    tensor.areas[0].inter_connections[0].plastic.w_mech = bad_bool
    with pytest.raises(ValueError, match="w_mech"):
        augment(tensor, AugmentationSpec(transforms=[W0(factor=2.0)]))

    tensor = _tensor_with_delay_and_prob()
    tensor.areas[0].inter_connections[0].static.g_mech["AMPA"] = bad_bool
    with pytest.raises(ValueError, match="g_mech"):
        augment(tensor, AugmentationSpec(transforms=[ThetaX(g_factor=2.0)]))

    tensor = _tensor_with_delay_and_prob()
    tensor.areas[0].inter_connections[0].static.dT_ms = bad_bool
    with pytest.raises(ValueError, match="dT_ms"):
        augment(tensor, AugmentationSpec(transforms=[ThetaX(tau_factor=2.0)]))

    tensor = _tensor_with_delay_and_prob()
    tensor.areas[0].inter_connections[0].delay_ms = bad_bool
    with pytest.raises(ValueError, match="delay_ms"):
        augment(tensor, AugmentationSpec(transforms=[ThetaC(delay_factor=2.0)]))

    tensor = _tensor_with_delay_and_prob()
    tensor.areas[0].inter_connections[0].probability = bad_bool
    with pytest.raises(ValueError, match="probability"):
        augment(tensor, AugmentationSpec(transforms=[ThetaC(probability_factor=0.5)]))

    tensor = _tensor_with_delay_and_prob()
    tensor.areas[0].inter_connections[0].plastic.H = bad_bool
    with pytest.raises(ValueError, match="stored H"):
        augment(tensor, AugmentationSpec(transforms=[H0(offset=0.5)]))


def test_duplicate_area_names_refused_in_geometry_and_connection_axes():
    tensor = _duplicate_area_tensor()
    specs = [
        AugmentationSpec(
            transforms=[GeometryTransform(pose_edits=[PoseEdit(area="V1", translation=(1.0, 0.0, 0.0))])]
        ),
        AugmentationSpec(transforms=[W0(factor=2.0)]),
        AugmentationSpec(transforms=[ThetaX(g_factor=2.0)]),
        AugmentationSpec(transforms=[ThetaC(delay_factor=2.0)]),
        AugmentationSpec(transforms=[H0(offset=0.5)]),
    ]
    for spec in specs:
        with pytest.raises(ValueError, match="duplicate Area name"):
            augment(tensor, spec)


def test_huge_int_raises_value_error_not_overflow():
    huge = 10**400
    for maker in (
        lambda: ScaleN(factor=huge),
        lambda: PoseEdit(area="A0", rotation_deg=huge),
        lambda: PoseEdit(area="A0", translation_scale=huge),
        lambda: PoseEdit(area="A0", translation=(huge, 0.0, 0.0)),
        lambda: RangeEdit(area="A0", layer="L4", x_range=(0.0, huge)),
        lambda: ThetaC(delay_factor=huge),
        lambda: ThetaC(delay_jitter=huge),
        lambda: ThetaX(g_factor=huge),
        lambda: ThetaX(tau_jitter=huge),
        lambda: W0(factor=huge),
        lambda: W0(jitter=huge),
        lambda: H0(offset=huge),
        lambda: H0(jitter=huge),
    ):
        with pytest.raises(ValueError):
            maker()

    tensor = _tensor_with_delay_and_prob()
    tensor.areas[0].inter_connections[0].plastic.w_mech = huge
    with pytest.raises(ValueError, match="w_mech"):
        augment(tensor, AugmentationSpec(transforms=[W0(factor=2.0)]))

    tensor = _tensor_with_delay_and_prob()
    tensor.areas[0].inter_connections[0].probability = huge
    with pytest.raises(ValueError, match="probability"):
        augment(tensor, AugmentationSpec(transforms=[ThetaC(probability_factor=0.5)]))

    tensor = _tensor_with_delay_and_prob()
    tensor.areas[0].inter_connections[0].plastic.H = huge
    with pytest.raises(ValueError, match="stored H"):
        augment(tensor, AugmentationSpec(transforms=[H0(offset=0.5)]))
