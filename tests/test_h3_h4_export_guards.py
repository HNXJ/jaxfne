"""Regression guards for Protocol H3/H4 validation, continuation, and export helpers."""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import MagicMock

import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne import export as export_mod
from jaxfne.emitters import EdgeList, IzhikevichParams, simulate_edge_recurrent_izhikevich_rbd
import jaxfne.h3_decodability as h3_mod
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
