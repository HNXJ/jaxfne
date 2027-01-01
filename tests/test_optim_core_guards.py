"""Regression guards for jaxfne.optim.core and jaxfne.optim.bounds."""
from __future__ import annotations

import json
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne.optim import (
    OptimizerSpec,
    _agsdr_candidates_from_noise,
    _resolve_optimizer,
    _run_agsdr_optimization_loop,
    agsdr,
    apply_parameter_constraints,
    enforce_parameter_bounds,
    gsdr,
    gsgd,
    optax_adam,
    optax_sgd,
    propose_blackbox_candidates,
    random_search,
)


def _sphere(candidate: dict[str, float]) -> float:
    return sum(v * v for v in candidate.values())


# ---------------------------------------------------------------------------
# agsdr() multi-param vs single-param defaults
# ---------------------------------------------------------------------------


class TestAgsdrDefaults:
    def test_multiparam_uses_multiparam_defaults_when_omitted(self):
        spec = agsdr(parameters={"x": (0.0, 1.0)})
        assert spec.alpha == 0.65
        assert spec.exploration == 0.18

    def test_multiparam_preserves_explicit_legacy_default_values(self):
        spec = agsdr(parameters={"x": (0.0, 1.0)}, alpha=0.7, exploration=0.05)
        assert spec.alpha == 0.7
        assert spec.exploration == 0.05

    def test_multiparam_preserves_single_explicit_override(self):
        spec_a = agsdr(parameters={"x": (0.0, 1.0)}, alpha=0.7)
        assert spec_a.alpha == 0.7
        assert spec_a.exploration == 0.18

        spec_e = agsdr(parameters={"x": (0.0, 1.0)}, exploration=0.05)
        assert spec_e.alpha == 0.65
        assert spec_e.exploration == 0.05

    def test_single_param_defaults_and_explicit_overrides(self):
        spec = agsdr()
        assert spec.alpha == 0.7
        assert spec.exploration == 0.05

        spec_override = agsdr(alpha=0.65, exploration=0.18)
        assert spec_override.alpha == 0.65
        assert spec_override.exploration == 0.18


# ---------------------------------------------------------------------------
# _run_agsdr_optimization_loop() float64 bounds precision & clamping
# ---------------------------------------------------------------------------


class TestAgsdrBoundsPrecision:
    def test_narrow_bounds_refused_when_collapsed_in_float32(self):
        orig_x64 = jax.config.read("jax_enable_x64")
        try:
            jax.config.update("jax_enable_x64", False)
            with pytest.raises(ValueError, match="collapse|zero span"):
                _run_agsdr_optimization_loop(
                    evaluate_fn=_sphere,
                    parameter_bounds={"x": (100.0, 100.000001)},
                    n_generations=2,
                    n_population=4,
                    seed=0,
                )
        finally:
            jax.config.update("jax_enable_x64", orig_x64)

    def test_narrow_bounds_run_in_float64_when_x64_enabled(self):
        orig_x64 = jax.config.read("jax_enable_x64")
        try:
            jax.config.update("jax_enable_x64", True)
            if not jax.config.read("jax_enable_x64"):
                pytest.skip("Environment does not support JAX x64 mode.")
            lo, hi = 100.0, 100.000001
            result = _run_agsdr_optimization_loop(
                evaluate_fn=_sphere,
                parameter_bounds={"x": (lo, hi)},
                n_generations=2,
                n_population=6,
                seed=0,
            )
            vals = [c["x"] for c in result["all_candidates"]]
            assert all(lo <= v <= hi for v in vals)
            assert max(vals) > min(vals)
        finally:
            jax.config.update("jax_enable_x64", orig_x64)

    def test_log_bounds_candidates_clamped_to_exact_float64_bounds(self):
        orig_x64 = jax.config.read("jax_enable_x64")
        try:
            jax.config.update("jax_enable_x64", False)
            lo, hi = 0.01, 100.0
            result = _run_agsdr_optimization_loop(
                evaluate_fn=_sphere,
                parameter_bounds={"x": (lo, hi, "log")},
                n_generations=2,
                n_population=64,
                exploration=10.0,
                seed=0,
            )
            vals = [c["x"] for c in result["all_candidates"]]
            assert all(lo <= v <= hi for v in vals), (
                f"out of [{lo}, {hi}]: min={min(vals)!r}, max={max(vals)!r}"
            )
            assert any(v == lo for v in vals)
            assert any(v == hi for v in vals)
        finally:
            jax.config.update("jax_enable_x64", orig_x64)


# ---------------------------------------------------------------------------
# _run_agsdr_optimization_loop() hyperparameter & initial value validation
# ---------------------------------------------------------------------------


class TestAgsdrInputValidation:
    @pytest.mark.parametrize(
        "bad_alpha",
        [float("nan"), float("inf"), float("-inf"), -0.01, 1.01],
    )
    def test_invalid_alpha_raises(self, bad_alpha):
        with pytest.raises(ValueError, match="alpha"):
            _run_agsdr_optimization_loop(
                evaluate_fn=_sphere,
                parameter_bounds={"x": (0.0, 1.0)},
                n_generations=1,
                n_population=2,
                alpha=bad_alpha,
            )

    @pytest.mark.parametrize("good_alpha", [0.0, 1.0])
    def test_boundary_alpha_allowed(self, good_alpha):
        res = _run_agsdr_optimization_loop(
            evaluate_fn=_sphere,
            parameter_bounds={"x": (0.0, 1.0)},
            n_generations=1,
            n_population=2,
            alpha=good_alpha,
        )
        assert math.isfinite(res["best_score"])

    @pytest.mark.parametrize(
        "bad_exploration",
        [float("nan"), float("inf"), float("-inf"), -0.01],
    )
    def test_invalid_exploration_raises(self, bad_exploration):
        with pytest.raises(ValueError, match="exploration"):
            _run_agsdr_optimization_loop(
                evaluate_fn=_sphere,
                parameter_bounds={"x": (0.0, 1.0)},
                n_generations=1,
                n_population=2,
                exploration=bad_exploration,
            )

    def test_zero_exploration_allowed(self):
        res = _run_agsdr_optimization_loop(
            evaluate_fn=_sphere,
            parameter_bounds={"x": (0.0, 1.0)},
            n_generations=1,
            n_population=3,
            exploration=0.0,
        )
        assert all(c["x"] == pytest.approx(0.5) for c in res["all_candidates"])

    @pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
    def test_nonfinite_linear_initial_parameter_raises(self, bad_val):
        with pytest.raises(ValueError, match="finite"):
            _run_agsdr_optimization_loop(
                evaluate_fn=_sphere,
                parameter_bounds={"x": (0.0, 1.0)},
                n_generations=1,
                n_population=2,
                initial_parameters={"x": bad_val},
            )

    @pytest.mark.parametrize(
        "bad_val",
        [float("nan"), float("inf"), float("-inf"), 0.0, -1.0],
    )
    def test_invalid_log_initial_parameter_raises(self, bad_val):
        with pytest.raises(ValueError):
            _run_agsdr_optimization_loop(
                evaluate_fn=_sphere,
                parameter_bounds={"x": (0.1, 10.0, "log")},
                n_generations=1,
                n_population=2,
                initial_parameters={"x": bad_val},
            )


# ---------------------------------------------------------------------------
# _resolve_optimizer() rejects unwired inner_optimizer on AGSDROptimizerSpec
# ---------------------------------------------------------------------------


class TestResolveOptimizerInnerGuard:
    def test_unwired_agsdr_transform_as_inner_optimizer_rejected(self):
        optax = pytest.importorskip("optax")
        from jaxfne.optim.agsdr import agsdr_optax_transform

        tx = agsdr_optax_transform(optax.adam(1e-2), mode="AGSDR-H")
        spec = jtfne.agsdr(
            parameters={"gAMPA_w": jtfne.matrix_parameter(mask="all", bounds=(0.1, 2.0))},
            inner_optimizer=tx,
            inner_steps=2,
        )
        with pytest.raises(ValueError, match="aux_updates"):
            _resolve_optimizer(spec)

    def test_supervised_agsdr_transform_as_inner_optimizer_allowed(self):
        optax = pytest.importorskip("optax")
        from jaxfne.optim.agsdr import agsdr_optax_transform

        tx = agsdr_optax_transform(optax.adam(1e-2), mode="supervised")
        spec = jtfne.agsdr(
            parameters={"gAMPA_w": jtfne.matrix_parameter(mask="all", bounds=(0.1, 2.0))},
            inner_optimizer=tx,
            inner_steps=2,
        )
        resolved = _resolve_optimizer(spec)
        assert resolved.optimizer == "AGSDR"

    def test_plain_optax_adam_as_inner_optimizer_allowed(self):
        optax = pytest.importorskip("optax")

        spec = jtfne.agsdr(
            parameters={"gAMPA_w": jtfne.matrix_parameter(mask="all", bounds=(0.1, 2.0))},
            inner_optimizer=optax.adam(1e-2),
            inner_steps=2,
        )
        resolved = _resolve_optimizer(spec)
        assert resolved.optimizer == "AGSDR"


# ---------------------------------------------------------------------------
# enforce_parameter_bounds() shape preservation & concrete validation
# ---------------------------------------------------------------------------


class TestEnforceParameterBounds:
    def test_1d_proposals_preserve_1d_shape(self):
        proposals = jnp.array([-1.0, 0.5, 3.0], dtype=jnp.float32)
        lows = jnp.array([0.0, 0.0, 0.0], dtype=jnp.float32)
        highs = jnp.array([1.0, 1.0, 2.0], dtype=jnp.float32)

        out = enforce_parameter_bounds(proposals, lows, highs)
        assert out.shape == (3,)
        assert jnp.allclose(out, jnp.array([0.0, 0.5, 2.0]))

        alias_out = apply_parameter_constraints(proposals, lows, highs)
        assert alias_out.shape == (3,)

    def test_2d_proposals_with_1d_bounds_broadcast_rows(self):
        proposals = jnp.array([[-1.0, 0.5], [2.0, -0.5]], dtype=jnp.float32)
        lows = jnp.array([0.0, 0.0], dtype=jnp.float32)
        highs = jnp.array([1.0, 1.0], dtype=jnp.float32)

        out = enforce_parameter_bounds(proposals, lows, highs)
        assert out.shape == (2, 2)
        assert jnp.allclose(out, jnp.array([[0.0, 0.5], [1.0, 0.0]]))

    def test_2d_proposals_with_2d_bounds(self):
        proposals = jnp.array([[-1.0, 5.0], [2.0, -0.5]], dtype=jnp.float32)
        lows = jnp.array([[0.0, 1.0], [0.5, 0.0]], dtype=jnp.float32)
        highs = jnp.array([[1.0, 4.0], [1.5, 2.0]], dtype=jnp.float32)

        out = enforce_parameter_bounds(proposals, lows, highs)
        assert out.shape == (2, 2)
        assert jnp.allclose(out, jnp.array([[0.0, 4.0], [1.5, 0.0]]))

    def test_inverted_concrete_bounds_raise(self):
        proposals = jnp.array([0.5, 0.5], dtype=jnp.float32)
        lows = jnp.array([2.0, 0.0], dtype=jnp.float32)
        highs = jnp.array([1.0, 1.0], dtype=jnp.float32)
        with pytest.raises(ValueError, match="lows <= highs"):
            enforce_parameter_bounds(proposals, lows, highs)

    def test_nan_concrete_bounds_raise(self):
        proposals = jnp.array([0.5, 0.5], dtype=jnp.float32)
        lows = jnp.array([float("nan"), 0.0], dtype=jnp.float32)
        highs = jnp.array([1.0, 1.0], dtype=jnp.float32)
        with pytest.raises(ValueError, match="NaN"):
            enforce_parameter_bounds(proposals, lows, highs)

    def test_jitted_call_works_for_1d_and_2d(self):
        fn = jax.jit(enforce_parameter_bounds)
        lows = jnp.array([0.0, -1.0], dtype=jnp.float32)
        highs = jnp.array([1.0, 1.0], dtype=jnp.float32)

        out_1d = fn(jnp.array([-2.0, 2.0], dtype=jnp.float32), lows, highs)
        assert out_1d.shape == (2,)
        assert jnp.allclose(out_1d, jnp.array([0.0, 1.0]))

        out_2d = fn(jnp.array([[-2.0, 2.0], [0.5, -0.5]], dtype=jnp.float32), lows, highs)
        assert out_2d.shape == (2, 2)
        assert jnp.allclose(out_2d, jnp.array([[0.0, 1.0], [0.5, -0.5]]))


# ---------------------------------------------------------------------------
# propose_blackbox_candidates() finite bounds & exploration guards
# ---------------------------------------------------------------------------


class TestProposeBlackboxCandidatesGuards:
    @pytest.mark.parametrize(
        "bounds",
        [
            (float("nan"), 1.0),
            (0.0, float("nan")),
            (float("-inf"), 1.0),
            (0.0, float("inf")),
        ],
    )
    def test_nonfinite_bounds_raise(self, bounds):
        with pytest.raises(ValueError, match="finite"):
            propose_blackbox_candidates(agsdr(), n_steps=4, seed=0, bounds=bounds)

    @pytest.mark.parametrize(
        "bad_exploration",
        [float("nan"), float("inf"), float("-inf"), -0.1],
    )
    def test_invalid_exploration_raises(self, bad_exploration):
        spec = OptimizerSpec(
            optimizer="AGSDR",
            optimizer_class="blackbox",
            differentiability_status="non_differentiable",
            surrogate_status="not_applicable",
            exploration=bad_exploration,
        )
        with pytest.raises(ValueError, match="exploration"):
            propose_blackbox_candidates(spec, n_steps=4, seed=0, bounds=(0.0, 1.0))

    @pytest.mark.parametrize(
        "bad_alpha",
        [float("nan"), float("inf"), float("-inf"), True, False, np.bool_(True)],
    )
    def test_invalid_alpha_raises(self, bad_alpha):
        spec = OptimizerSpec(
            optimizer="AGSDR",
            optimizer_class="blackbox",
            differentiability_status="non_differentiable",
            surrogate_status="not_applicable",
            alpha=bad_alpha,
        )
        with pytest.raises(ValueError, match="alpha"):
            propose_blackbox_candidates(spec, n_steps=6, seed=0, bounds=(0.0, 1.0))

    @pytest.mark.parametrize(
        "bad_deselect",
        [float("nan"), float("inf"), float("-inf"), True, False, np.bool_(True)],
    )
    @pytest.mark.parametrize("n_steps", [1, 6])
    def test_invalid_deselect_factor_raises(self, bad_deselect, n_steps):
        spec = OptimizerSpec(
            optimizer="AGSDR",
            optimizer_class="blackbox",
            differentiability_status="non_differentiable",
            surrogate_status="not_applicable",
            deselect_factor=bad_deselect,
        )
        with pytest.raises(ValueError, match="deselect_factor"):
            propose_blackbox_candidates(spec, n_steps=n_steps, seed=0, bounds=(0.0, 1.0))

    @pytest.mark.parametrize("factory", [agsdr, random_search, gsdr])
    def test_overflowing_bounds_span_raises(self, factory):
        with pytest.raises(ValueError, match="finite"):
            propose_blackbox_candidates(factory(), n_steps=6, seed=0, bounds=(-1e308, 1e308))

    @pytest.mark.parametrize("factory", [agsdr, random_search, gsdr])
    @pytest.mark.parametrize("n_steps", [1, 6])
    def test_large_same_sign_finite_span_stays_finite(self, factory, n_steps):
        lo, hi = 1e308, 1.5e308
        cands = propose_blackbox_candidates(factory(), n_steps=n_steps, seed=0, bounds=(lo, hi))
        assert len(cands) == n_steps
        assert all(math.isfinite(c) and lo <= c <= hi for c in cands)

    def test_agsdr_large_zero_based_span_no_uniform_overflow(self):
        lo, hi = 0.0, 1e308
        cands = propose_blackbox_candidates(agsdr(), n_steps=8, seed=0, bounds=(lo, hi))
        assert len(cands) == 8
        assert all(math.isfinite(c) and lo <= c <= hi for c in cands)
        # Phase-2 proposals must stay interior instead of collapsing via -inf + inf * rand.
        assert any(lo < c < hi for c in cands[5:])


# ---------------------------------------------------------------------------
# _run_agsdr_optimization_loop() span overflow in working dtype
# ---------------------------------------------------------------------------


class TestAgsdrBoundsSpanOverflow:
    def test_overflowing_span_float32_raises(self):
        orig_x64 = jax.config.read("jax_enable_x64")
        try:
            jax.config.update("jax_enable_x64", False)
            with pytest.raises(ValueError, match="overflow|span|collapse"):
                _run_agsdr_optimization_loop(
                    evaluate_fn=_sphere,
                    parameter_bounds={"x": (-2e38, 2e38)},
                    n_generations=2,
                    n_population=4,
                    exploration=0.0,
                    seed=0,
                )
        finally:
            jax.config.update("jax_enable_x64", orig_x64)

    def test_overflowing_span_float64_raises(self):
        orig_x64 = jax.config.read("jax_enable_x64")
        try:
            jax.config.update("jax_enable_x64", True)
            if not jax.config.read("jax_enable_x64"):
                pytest.skip("Environment does not support JAX x64 mode.")
            with pytest.raises(ValueError, match="overflow|span|collapse"):
                _run_agsdr_optimization_loop(
                    evaluate_fn=_sphere,
                    parameter_bounds={"x": (-1e308, 1e308)},
                    n_generations=2,
                    n_population=4,
                    exploration=0.0,
                    seed=0,
                )
        finally:
            jax.config.update("jax_enable_x64", orig_x64)

    def test_large_same_sign_bounds_float32_center_stays_finite(self):
        orig_x64 = jax.config.read("jax_enable_x64")
        try:
            jax.config.update("jax_enable_x64", False)
            lo, hi = 2e38, 3e38
            result = _run_agsdr_optimization_loop(
                evaluate_fn=lambda c: 0.0,
                parameter_bounds={"x": (lo, hi)},
                n_generations=1,
                n_population=3,
                exploration=0.0,
                seed=0,
            )
            vals = [c["x"] for c in result["all_candidates"]]
            assert all(math.isfinite(v) and lo < v < hi for v in vals)
        finally:
            jax.config.update("jax_enable_x64", orig_x64)

    @pytest.mark.parametrize("exploration", [0.0, 0.18])
    def test_candidates_from_noise_opposite_sign_extremes_avoid_nan(self, exploration):
        orig_x64 = jax.config.read("jax_enable_x64")
        try:
            jax.config.update("jax_enable_x64", False)
            center = jnp.asarray([0.0], dtype=jnp.float32)
            lows = jnp.asarray([-3e38], dtype=jnp.float32)
            highs = jnp.asarray([3e38], dtype=jnp.float32)
            noise = jnp.asarray([[0.0], [1.0], [-1.0], [0.0]], dtype=jnp.float32)

            out = _agsdr_candidates_from_noise(center, lows, highs, exploration, noise)
            assert out.dtype == jnp.float32
            assert bool(jnp.all(jnp.isfinite(out)))
            assert bool(jnp.all((out >= lows) & (out <= highs)))
            assert float(out[3, 0]) == 0.0
            if exploration == 0.0:
                assert bool(jnp.all(out == 0.0))
            else:
                assert float(out[0, 0]) == 0.0
                assert float(out[1, 0]) == pytest.approx(1.08e38, rel=1e-5)
                assert float(out[2, 0]) == pytest.approx(-1.08e38, rel=1e-5)
        finally:
            jax.config.update("jax_enable_x64", orig_x64)


# ---------------------------------------------------------------------------
# n_generations / n_population / generations / population_size validation
# ---------------------------------------------------------------------------


_BAD_POS_INTS = [True, False, np.bool_(True), 1.5, 2.7, float("nan"), float("inf"), 0, -1]


class TestAgsdrCountValidation:
    @pytest.mark.parametrize("bad", _BAD_POS_INTS)
    def test_loop_rejects_bad_n_generations(self, bad):
        with pytest.raises(ValueError, match="n_generations"):
            _run_agsdr_optimization_loop(
                evaluate_fn=_sphere,
                parameter_bounds={"x": (0.0, 1.0)},
                n_generations=bad,
                n_population=2,
            )

    @pytest.mark.parametrize("bad", _BAD_POS_INTS)
    def test_loop_rejects_bad_n_population(self, bad):
        with pytest.raises(ValueError, match="n_population"):
            _run_agsdr_optimization_loop(
                evaluate_fn=_sphere,
                parameter_bounds={"x": (0.0, 1.0)},
                n_generations=2,
                n_population=bad,
            )

    @pytest.mark.parametrize("bad", _BAD_POS_INTS)
    def test_agsdr_factory_rejects_bad_generations(self, bad):
        with pytest.raises(ValueError, match="generations"):
            agsdr(parameters={"x": (0.0, 1.0)}, generations=bad)

    @pytest.mark.parametrize("bad", _BAD_POS_INTS)
    def test_agsdr_factory_rejects_bad_population_size(self, bad):
        with pytest.raises(ValueError, match="population_size"):
            agsdr(parameters={"x": (0.0, 1.0)}, population_size=bad)


# ---------------------------------------------------------------------------
# _resolve_optimizer() metadata preservation & mask stringification
# ---------------------------------------------------------------------------


class _MaskStub:
    def __init__(self, mask, bounds):
        self.mask = mask
        self.bounds = bounds


class TestResolveOptimizerMetadata:
    def test_preserves_inner_fields_and_stringifies_mask(self):
        optax = pytest.importorskip("optax")
        mask_arr = np.array([[True, False], [False, True]])
        spec = jtfne.agsdr(
            parameters={"W": _MaskStub(mask=mask_arr, bounds=(0.1, 2.0))},
            inner_optimizer=optax.adam(1e-2),
            inner_steps=4,
            inner_objective="soft_rate_mse",
        )
        resolved = _resolve_optimizer(spec)
        assert resolved.metadata["inner_optimizer"] == "optax_optimizer_object_not_serialized"
        assert resolved.metadata["inner_steps"] == 4
        assert resolved.metadata["inner_objective"] == "soft_rate_mse"
        assert resolved.metadata["parameters"]["W"]["mask"] == str(mask_arr)
        dumped = json.dumps(resolved.to_dict(), allow_nan=False)
        assert isinstance(dumped, str)

    def test_preserves_none_inner_fields_when_unset(self):
        spec = jtfne.agsdr(parameters={"x": (0.1, 2.0)})
        resolved = _resolve_optimizer(spec)
        assert resolved.metadata["inner_optimizer"] is None
        assert resolved.metadata["inner_steps"] == 0
        assert resolved.metadata["inner_objective"] is None


# ---------------------------------------------------------------------------
# OptimizerSpec factories copy caller metadata dict
# ---------------------------------------------------------------------------


class TestFactoryMetadataCopy:
    @pytest.mark.parametrize(
        "factory",
        [gsdr, agsdr, random_search, optax_adam, optax_sgd, gsgd],
    )
    def test_caller_metadata_mutation_does_not_leak(self, factory):
        meta = {"note": "initial"}
        spec = factory(metadata=meta)
        meta["note"] = "mutated"
        meta["extra"] = 123
        assert spec.metadata == {"note": "initial"}

    @pytest.mark.parametrize(
        "factory",
        [gsdr, agsdr, random_search, optax_adam, optax_sgd, gsgd],
    )
    def test_empty_caller_metadata_dict_is_copied(self, factory):
        meta: dict = {}
        spec = factory(metadata=meta)
        meta["injected"] = True
        assert spec.metadata == {}
