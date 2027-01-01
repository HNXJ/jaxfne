"""Regression tests for guards and edge cases in ``jaxfne._model``."""

from __future__ import annotations

import json
from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne._model import EdgeParameterSpec, Model, edge_parameter, stimulus_schedule


def _small_model(n: int = 4) -> Model:
    cfg = (
        jtfne.configuration()
        .network(n=n, cell_types={"E": 0.5, "PV": 0.5})
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann")
        .probe(name="probe", modes=["spikes", "V_m"])
    )
    return jtfne.construct(cfg)


# ---------------------------------------------------------------------------
# EdgeParameterSpec / edge_parameter validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_bounds",
    [
        "12",
        b"12",
        bytearray(b"12"),
        5,
        (1.0,),
        (1.0, 2.0, 3.0),
        (1.0, 10**400),
        (10**400, 10**400 + 1),
        (True, 2.0),
        (1.0, False),
        (np.bool_(True), 2.0),
        (np.array(True), 2.0),
        (jnp.bool_(True), 2.0),
        [True, 2.0],
        ([True, 1.0], 2.0),
        (1 + 2j, 2.0),
        (np.array(1 + 2j), 2.0),
        (b"12", 2.0),
        (bytearray(b"12"), 2.0),
        ("1", 2.0),
        (np.array([1.0]), 2.0),
        (np.str_("1.0"), 2.0),
        (np.array("1.0"), 2.0),
        (np.bytes_(b"1.0"), 2.0),
        (np.array(b"1.0"), 2.0),
        (np.array(True, dtype=object), 2.0),
        (np.array("1.0", dtype=object), 2.0),
    ],
)
def test_edge_parameter_spec_rejects_bad_bounds(bad_bounds):
    with pytest.raises(ValueError, match="EdgeParameterSpec.bounds"):
        EdgeParameterSpec(edge_indices=(0,), bounds=bad_bounds)  # type: ignore[arg-type]


@pytest.mark.parametrize("field_name", ["edge_indices", "receptor_indices"])
@pytest.mark.parametrize(
    "bad_indices",
    [
        "12",
        b"12",
        bytearray(b"12"),
        [10**400],
        [True],
        [np.bool_(True)],
        [np.array(True)],
        [jnp.bool_(True)],
        [True, 1.0],
        [True, 1],
        [1 + 2j],
        [np.array(1 + 2j)],
        [b"12"],
        [bytearray(b"12")],
        ["1"],
        [-1],
        [1.5],
        [1.0],
        [np.array([1])],
        np.array(True),
        jnp.bool_(True),
    ],
)
def test_edge_parameter_spec_and_helper_reject_bad_indices(field_name, bad_indices):
    kwargs = {field_name: bad_indices, "bounds": (0.1, 2.0)}
    with pytest.raises(ValueError, match=f"EdgeParameterSpec.{field_name}"):
        EdgeParameterSpec(**kwargs)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=f"EdgeParameterSpec.{field_name}"):
        edge_parameter(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"edge_indices": ()},
        {"receptor_indices": ()},
        {"edge_indices": (), "receptor_indices": ()},
    ],
)
def test_edge_parameter_spec_rejects_empty_only_indices(kwargs):
    with pytest.raises(ValueError, match="requires a pre/post selector"):
        EdgeParameterSpec(**kwargs)


def test_edge_parameter_spec_accepts_valid_generators_and_int_scalars():
    spec = EdgeParameterSpec(
        edge_indices=(np.int32(0), jnp.int32(1)),
        bounds=(x for x in (0.5, 2.0)),  # type: ignore[arg-type]
    )
    assert spec.edge_indices == (0, 1)
    assert spec.bounds == (0.5, 2.0)


# ---------------------------------------------------------------------------
# stimulus_schedule layer_labels validation
# ---------------------------------------------------------------------------


def test_stimulus_schedule_rejects_mismatched_layer_labels():
    ev = jtfne.ParadigmEvent(
        label="pulse",
        onset_ms=5.0,
        duration_ms=10.0,
        stimulus="flash",
        metadata={"target_layer": "L4"},
    )
    with pytest.raises(ValueError, match="layer_labels"):
        stimulus_schedule([ev], n_neurons=4, layer_labels=["L2/3", "L4"])
    with pytest.raises(ValueError, match="layer_labels"):
        stimulus_schedule([], n_neurons=4, layer_labels=["L2/3", "L4"])


def test_stimulus_schedule_materializes_generator_layer_labels():
    events = [
        jtfne.ParadigmEvent(
            label="p1",
            onset_ms=5.0,
            duration_ms=10.0,
            stimulus="flash",
            metadata={"target_layer": "L4"},
        ),
        jtfne.ParadigmEvent(
            label="p2",
            onset_ms=20.0,
            duration_ms=10.0,
            stimulus="flash",
            metadata={"target_layer": "L2/3"},
        ),
    ]
    sched = stimulus_schedule(
        events, n_neurons=4, layer_labels=(lab for lab in ["L2/3", "L4", "L4", "L5"])
    )
    assert sched.events[0]["target_indices"] == [1, 2]
    assert sched.events[1]["target_indices"] == [0]


# ---------------------------------------------------------------------------
# connectivity_summary / compile_connections guards
# ---------------------------------------------------------------------------


def test_connectivity_summary_and_compile_connections_allow_explicit_none():
    base = _small_model(4)
    cfg = replace(base.cfg, metadata={**base.cfg.metadata, "circuit": {"connections": None, "mechanisms": None}})
    model = replace(base, cfg=cfg)
    summary = model.connectivity_summary()
    assert summary["rules"] == []
    compiled = model.compile_connections(seed=0)
    assert int(compiled.edge_pre.shape[0]) == 0


def test_connectivity_summary_rejects_negative_post():
    base = _small_model(4)
    el = base.params["edge_list"]
    bad_el = replace(
        el,
        pre=jnp.asarray([0, 1], dtype=jnp.int32),
        post=jnp.asarray([-1, 0], dtype=jnp.int32),
        weight=jnp.asarray([0.1, 0.1], dtype=jnp.float32),
        receptor_index=jnp.asarray([0, 0], dtype=jnp.int32),
        tau_ms=jnp.asarray([5.0, 5.0], dtype=jnp.float32),
        delay_steps=jnp.asarray([0, 0], dtype=jnp.int32),
        tau_storage="per_edge",
        delay_storage="per_edge",
        receptor_index_storage="per_edge_int32",
        weight_storage="per_edge",
        weight_magnitude=None,
        mechanism_weight_magnitude_table=None,
    )
    bad_model = replace(base, params={**base.params, "edge_list": bad_el})
    with pytest.raises(ValueError, match="EdgeList.post contains negative"):
        bad_model.connectivity_summary()


# ---------------------------------------------------------------------------
# checkpoint / restore guards
# ---------------------------------------------------------------------------


def test_checkpoint_json_failure_leaves_no_orphan_npz(tmp_path, monkeypatch):
    import jaxfne._model as model_mod

    model = _small_model(4)
    monkeypatch.setattr(model_mod, "json_safe", lambda x: x)
    bad_model = replace(model, static={**model.static, "bad": float("nan")})
    path = tmp_path / "orphan_check"
    with pytest.raises(ValueError):
        bad_model.checkpoint(str(path))
    assert not path.with_suffix(".npz").exists()
    assert not path.with_suffix(".json").exists()


def test_restore_json_fallback_preserves_len1_weight_magnitude_shape(tmp_path):
    base = _small_model(4)
    el = replace(
        base.params["edge_list"],
        weight_magnitude=jnp.asarray([0.04], dtype=jnp.float32),
    )
    model = replace(base, params={**base.params, "edge_list": el})
    path = tmp_path / "ck_len1_fallback"
    model.checkpoint(str(path))

    npz_path = path.with_suffix(".npz")
    with np.load(str(npz_path)) as z:
        keep = {k: z[k] for k in z.files if k != "edge_weight_magnitude"}
    np.savez(str(npz_path), **keep)

    fresh_cfg = replace(base.cfg, metadata={})
    restored = Model.restore(str(path), fresh_cfg)
    assert restored.params["edge_list"].weight_magnitude.shape == (1,)
    assert fresh_cfg.metadata == {}
    assert "not mutated" in (Model.restore.__doc__ or "")
    assert "dataclasses.replace" in (Model.restore.__doc__ or "")
    assert "overwritten in place" not in (Model.restore.__doc__ or "")

    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert isinstance(meta["edge_weight_magnitude"], float)


# ---------------------------------------------------------------------------
# Model.x_sources guards
# ---------------------------------------------------------------------------


def test_x_sources_handles_scalar_drive_and_single_use_metadata_iter():
    base = _small_model(4)
    scalar_em = replace(
        base.params["emitter"],
        drive=jnp.asarray(2.5, dtype=jnp.float32),
        labels=("E",),
        layer_labels=("L4",),
    )
    m_drive = replace(
        base,
        params={**base.params, "emitter": scalar_em},
        static={
            k: v
            for k, v in base.static.items()
            if k not in ("neuron_metadata", "adex", "adex2comp")
        },
    )
    srcs = m_drive.x_sources
    assert len(srcs) == 1
    assert srcs[0].value == pytest.approx(2.5)
    assert srcs[0].unit == "native_current"

    m_adex = replace(
        base,
        static={
            **base.static,
            "adex": {"triple_drive_pA": np.asarray(12.0, dtype=float)},
            "neuron_metadata": iter(
                [{"area": "V1", "layer": "L4", "cell_type": "E"}]
            ),
        },
    )
    adex_srcs = m_adex.x_sources
    assert len(adex_srcs) == 1
    assert adex_srcs[0].targets == ("V1", "L4", "E")
    assert adex_srcs[0].value == pytest.approx(12.0)
    assert adex_srcs[0].unit == "pA"
