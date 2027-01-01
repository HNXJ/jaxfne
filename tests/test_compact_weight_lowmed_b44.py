"""Regression tests for compact weight_storage low/medium sibling sites."""

from __future__ import annotations

from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne import w2_parameter_expression as w2
from jaxfne._model import MatrixParameterSpec, Model
from jaxfne._model_tune import _model_with_matrix_parameter
from jaxfne.emitters import EdgeList, resolve_edge_weight
from jaxfne.intervene import _realized_weights
from jaxfne.vis.visualize import _edge_info

_COMPACT_MODES = (
    "magnitude_times_presynaptic_sign_table",
    "magnitude_times_presynaptic_sign_scalar",
    "sign_from_receptor",
)


def _compact_edge_model(
    *,
    weight_storage: str,
    n: int = 8,
    seed: int = 1,
    magnitude: float = 0.05,
    table: tuple[float, ...] = (0.04, 0.06),
) -> Model:
    cfg = (
        jtfne.Configuration()
        .runtime(seed=seed, dtype="float32", duration_ms=10.0, dt_ms=0.5, recurrent_backend="edge_list")
        .column(name="c", layers=["L4"], n=n)
        .cell_types({"E": 0.5, "PV": 0.5})
        .set_emitter("izhikevich", "cortical_eig")
        .probes(["spikes", "V_m"])
    )
    model = jtfne.construct(cfg)
    emitter = model.params["emitter"]
    sign = np.asarray(emitter.sign, dtype=np.float32)

    pre = np.array([i for i in range(n)], dtype=np.int32)
    post = np.array([(i + 1) % n for i in range(n)], dtype=np.int32)
    ri = np.where(sign[pre] > 0, 0, 1).astype(np.uint8)
    base_edges = EdgeList(
        pre=jnp.asarray(pre, dtype=jnp.int32),
        post=jnp.asarray(post, dtype=jnp.int32),
        weight=jnp.zeros((0,), dtype=jnp.float32),
        receptor_index=jnp.asarray(ri, dtype=jnp.uint8),
        tau_ms=jnp.zeros((0,), dtype=jnp.float32),
        delay_steps=jnp.zeros((0,), dtype=jnp.int32),
        tau_storage="sign_from_receptor",
        delay_storage="uniform_zero",
        uniform_delay_steps=0,
        receptor_index_storage="per_edge_uint8",
    )
    if weight_storage == "magnitude_times_presynaptic_sign_table":
        edges = replace(
            base_edges,
            weight_storage="magnitude_times_presynaptic_sign",
            weight_magnitude=None,
            mechanism_weight_magnitude_table=jnp.asarray(table, dtype=jnp.float32),
        )
    elif weight_storage == "magnitude_times_presynaptic_sign_scalar":
        edges = replace(
            base_edges,
            weight_storage="magnitude_times_presynaptic_sign",
            weight_magnitude=jnp.asarray(magnitude, dtype=jnp.float32),
            mechanism_weight_magnitude_table=None,
        )
    elif weight_storage == "sign_from_receptor":
        edges = replace(
            base_edges,
            weight_storage="sign_from_receptor",
            weight_magnitude=jnp.asarray(magnitude, dtype=jnp.float32),
            mechanism_weight_magnitude_table=None,
        )
    else:
        raise ValueError(f"Unknown weight_storage: {weight_storage!r}")

    emitter_ph = replace(emitter, W=jnp.zeros((0, 0), dtype=jnp.float32))
    params = dict(model.params)
    params["emitter"] = emitter_ph
    params["edge_list"] = edges
    return Model(cfg=model.cfg, params=params, static=dict(model.static))


def _expected_weights(model: Model) -> np.ndarray:
    edges = model.params["edge_list"]
    emitter = model.params["emitter"]
    return np.asarray(
        resolve_edge_weight(edges, edges.weight.dtype, presynaptic_sign=emitter.sign),
        dtype=np.float32,
    )


# ---------------------------------------------------------------------------
# 1. jaxfne/intervene.py: _realized_weights resolves compact edge_list weights
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("weight_storage", _COMPACT_MODES)
def test_intervene_realized_weights_resolves_compact_modes(weight_storage):
    model = _compact_edge_model(weight_storage=weight_storage)
    expected = _expected_weights(model)
    actual = _realized_weights(model)
    assert actual.shape == expected.shape
    np.testing.assert_array_equal(actual, expected)


# ---------------------------------------------------------------------------
# 2. jaxfne/vis/visualize.py: _edge_info resolves compact edge_list weights
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("weight_storage", _COMPACT_MODES)
def test_visualize_edge_info_resolves_compact_modes(weight_storage):
    model = _compact_edge_model(weight_storage=weight_storage)
    expected = _expected_weights(model)
    info = _edge_info(model)
    assert info is not None
    assert info["n_edges"] == expected.shape[0]
    assert info["weight"].shape == expected.shape
    np.testing.assert_array_equal(info["weight"], expected)


# ---------------------------------------------------------------------------
# 3. jaxfne/w2_parameter_expression.py: run_w2_expression resolves compact weights
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("weight_storage", _COMPACT_MODES)
def test_w2_expression_resolves_compact_weights(monkeypatch, weight_storage):
    orig_build = w2.build_w2_circuit

    def _compact_build(omega, **kwargs):
        params, edges = orig_build(omega, **kwargs)
        mag = float(abs(omega.coupling_ab(kwargs.get("sign_ab", 1))))
        if weight_storage == "magnitude_times_presynaptic_sign_table":
            compact_edges = replace(
                edges,
                weight=jnp.zeros((0,), dtype=edges.weight.dtype),
                weight_storage="magnitude_times_presynaptic_sign",
                weight_magnitude=None,
                mechanism_weight_magnitude_table=jnp.asarray([mag, mag * 0.5], dtype=edges.weight.dtype),
                receptor_index=jnp.asarray([0, 1], dtype=jnp.uint8),
                receptor_index_storage="per_edge_uint8",
            )
            params = replace(params, sign=jnp.asarray([1.0, -1.0], dtype=jnp.float32))
        elif weight_storage == "magnitude_times_presynaptic_sign_scalar":
            compact_edges = replace(
                edges,
                weight=jnp.zeros((0,), dtype=edges.weight.dtype),
                weight_storage="magnitude_times_presynaptic_sign",
                weight_magnitude=jnp.asarray(mag, dtype=edges.weight.dtype),
                mechanism_weight_magnitude_table=None,
                receptor_index=jnp.asarray([0, 1], dtype=jnp.uint8),
                receptor_index_storage="per_edge_uint8",
            )
            params = replace(params, sign=jnp.asarray([1.0, -1.0], dtype=jnp.float32))
        else:
            compact_edges = replace(
                edges,
                weight=jnp.zeros((0,), dtype=edges.weight.dtype),
                weight_storage="sign_from_receptor",
                weight_magnitude=jnp.asarray(mag, dtype=edges.weight.dtype),
                mechanism_weight_magnitude_table=None,
                receptor_index=jnp.asarray([0, 1], dtype=jnp.uint8),
                receptor_index_storage="per_edge_uint8",
            )
        return params, compact_edges

    monkeypatch.setattr(w2, "build_w2_circuit", _compact_build)
    omega = w2.W2FrozenOmegaState(omega_ab=0.1, omega_ba=0.0, w0_ab=6.0, w0_ba=6.0)
    cfg = w2.W2ProtocolConfig(n_steps=8, pulse_step=2, response_start=2, response_end=6)
    out = w2.run_w2_expression(omega, cfg=cfg, seed=0, sign_ab=1, sign_ba=-1, isolate_ab=False)

    expected_params, expected_edges = _compact_build(
        omega,
        sign_ab=1,
        sign_ba=-1,
        isolate_ab=False,
        syn_tau_ms=cfg.syn_tau_ms,
        delay_steps=cfg.delay_steps,
    )
    expected_w = np.asarray(
        resolve_edge_weight(
            expected_edges,
            expected_edges.weight.dtype,
            presynaptic_sign=expected_params.sign,
        ),
        dtype=np.float32,
    )
    assert out["effective_weight_ab"] == pytest.approx(float(expected_w[0]))
    assert out["effective_weight_ba"] == pytest.approx(float(expected_w[1]))


# ---------------------------------------------------------------------------
# 4. jaxfne/_model_tune.py: _model_with_matrix_parameter preserves unrelated compact fields
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("weight_storage", _COMPACT_MODES)
def test_model_with_matrix_parameter_preserves_unrelated_compact_fields(weight_storage):
    model = _compact_edge_model(weight_storage=weight_storage)
    orig_edges = model.params["edge_list"]
    expected_init = _expected_weights(model)
    emitter = model.params["emitter"]
    sign = np.asarray(emitter.sign, dtype=np.float32)
    pre = np.asarray(orig_edges.pre, dtype=int)
    post = np.asarray(orig_edges.post, dtype=int)

    scale = 1.5
    spec = MatrixParameterSpec(mask="E_to_I", bounds=(0.1, 5.0))
    updated = _model_with_matrix_parameter(model, "w_e_to_i", spec, scale)
    out_edges = updated.params["edge_list"]

    assert out_edges.weight_storage == "per_edge"
    assert out_edges.weight_magnitude is None
    assert out_edges.mechanism_weight_magnitude_table is None

    # Unrelated compact attributes must stay compact.
    assert out_edges.tau_storage == "sign_from_receptor"
    assert int(out_edges.tau_ms.size) == 0
    assert out_edges.delay_storage == "uniform_zero"
    assert int(out_edges.delay_steps.size) == 0
    assert out_edges.receptor_index_storage == "per_edge_uint8"

    # Only E->I edges should be scaled by ``scale``.
    expected_scaled = expected_init.copy()
    is_e_to_i = (sign[pre] > 0) & (sign[post] < 0)
    assert np.any(is_e_to_i), "fixture should include at least one E->I edge"
    expected_scaled[is_e_to_i] = expected_scaled[is_e_to_i] * scale
    np.testing.assert_allclose(np.asarray(out_edges.weight), expected_scaled, rtol=1e-6, atol=1e-7)
