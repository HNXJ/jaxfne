"""Regression guards for jaxfne.optim.handles, manifests, and bounds."""
from __future__ import annotations

import dataclasses
import json
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne.optim.bounds import enforce_parameter_bounds
from jaxfne.optim.handles import (
    _evaluate_handle_candidate,
    _handle_initial_midpoint,
    _normalize_handle_bounds,
    _rate_targets_groups,
    _tune_handles_soft_rate_optax,
)
from jaxfne.optim.manifests import serialize_optimization_manifest


_BAD_REAL_SCALARS = [
    True,
    False,
    np.bool_(True),
    jnp.bool_(True),
    np.array(True),
    jnp.array(True),
    10**400,
    1 + 2j,
    np.complex64(1 + 2j),
    "12",
    b"12",
    bytearray(b"12"),
    np.str_("12"),
    np.bytes_(b"12"),
    np.object_(object()),
    np.array("12"),
    np.array(b"12"),
    np.array(1.0, dtype=object),
]

_BAD_STRICT_INTS = [
    True,
    False,
    np.bool_(True),
    jnp.bool_(True),
    np.array(True),
    jnp.array(True),
    1.5,
    1.0,
    np.float64(1.0),
    1 + 2j,
    "1",
    b"12",
    bytearray(b"12"),
    np.str_("1"),
    np.bytes_(b"1"),
    np.object_(object()),
    np.array(1, dtype=object),
    np.array([1]),
]


def _izh_model(n: int = 8):
    cfg = (
        jtfne.configuration()
        .network(n=n, cell_types={"E": 1.0})
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann")
        .probe(name="probe", modes=["spikes", "V_m"])
    )
    return jtfne.construct(cfg)


def _izh_sim():
    return jtfne.simulation(duration_ms=40.0, dt_ms=0.5, seed=0)


def _rate_obj(n: int = 8, target_hz: float = 10.0):
    return jtfne.rate_targets(
        groups={"all": list(range(n))}, targets_hz={"all": float(target_hz)}
    )


# ---------------------------------------------------------------------------
# handles.py
# ---------------------------------------------------------------------------


class TestHandleBoundsNormalization:
    @pytest.mark.parametrize(
        "bounds",
        [
            "ab",
            b"ab",
            bytearray(b"ab"),
            {0.1, 0.2},
            {0.1: 0.2},
        ],
    )
    def test_rejects_non_sequence_containers(self, bounds):
        with pytest.raises(ValueError, match="cells.izhikevich.a\\[all\\]"):
            _normalize_handle_bounds({"cells.izhikevich.a[all]": bounds})

    @pytest.mark.parametrize("bad", _BAD_REAL_SCALARS)
    def test_rejects_invalid_bound_scalars_linear(self, bad):
        with pytest.raises(ValueError):
            _normalize_handle_bounds({"cells.izhikevich.a[all]": (bad, 2.0)})
        with pytest.raises(ValueError):
            _normalize_handle_bounds({"cells.izhikevich.a[all]": (0.0, bad)})

    @pytest.mark.parametrize("bad", _BAD_REAL_SCALARS)
    def test_rejects_invalid_bound_scalars_log(self, bad):
        with pytest.raises(ValueError):
            _normalize_handle_bounds({"cells.izhikevich.a[all]": (bad, 2.0, "log")})
        with pytest.raises(ValueError):
            _normalize_handle_bounds({"cells.izhikevich.a[all]": (0.5, bad, "log")})

    def test_rejects_reversed_linear_bounds(self):
        with pytest.raises(ValueError, match="lo < hi"):
            _normalize_handle_bounds({"cells.izhikevich.a[all]": (2.0, 1.0)})


class TestHandleMidpointAndEvaluation:
    def test_log_midpoint_avoids_underflow_and_overflow(self):
        assert math.isclose(
            _handle_initial_midpoint((1e-300, 1e-200, "log")),
            1e-250,
            rel_tol=1e-12,
        )
        assert math.isclose(
            _handle_initial_midpoint((1e200, 1e300, "log")),
            1e250,
            rel_tol=1e-12,
        )

    def test_linear_midpoint_avoids_overflow(self):
        mid = _handle_initial_midpoint((1e308, 1.5e308))
        assert math.isfinite(mid)
        assert math.isclose(mid, 1.25e308, rel_tol=1e-12)

        sym = _handle_initial_midpoint((-1e308, 1e308))
        assert math.isfinite(sym)
        assert sym == 0.0

    def test_evaluate_candidate_forces_inf_when_gates_fail(self, monkeypatch):
        model = _izh_model()
        sim = _izh_sim()
        obj = _rate_obj()

        def fake_evaluate(self, signals, objective, strict=False):
            return {
                "total_score": 0.123,
                "total_loss": 0.123,
                "all_gates_pass": False,
                "score_status": "finite",
            }

        monkeypatch.setattr(type(model), "evaluate", fake_evaluate)
        score, report, _ = _evaluate_handle_candidate(
            model, {"cells.izhikevich.a[all]": 0.02}, obj, sim, strict=False
        )
        assert score == float("inf")
        assert report["score_status"] == "positive_infinity"
        assert "failed_objective_gates" in report["rejection_reasons"]
        assert "non_finite_loss" not in report["rejection_reasons"]


class TestHandleSoftRateAndDispatchGuards:
    def test_rate_targets_groups_copies_inner_sequences(self):
        raw_indices = [0, 1, 2]

        class _Obj:
            gates = [{"metadata": {"groups": {"g": raw_indices}, "targets_hz": {"g": 5.0}}}]

        groups, targets = _rate_targets_groups(_Obj())
        groups["g"].append(99)
        assert raw_indices == [0, 1, 2]
        assert targets == {"g": 5.0}

    def test_soft_rate_rejects_float32_overflow_and_collapse(self):
        model = _izh_model()
        sim = _izh_sim()
        obj = _rate_obj()
        opt = jtfne.optax_adam(learning_rate=0.05, differentiability_status="declared_surrogate")
        with pytest.raises(ValueError, match="float32"):
            jtfne.tune_handles(
                model,
                objectives=obj,
                parameters={"drive.E.rate": (1e40, 2e40)},
                optimizer=opt,
                simulation=sim,
                steps=1,
                seed=0,
                surrogate="soft_rate",
            )
        with pytest.raises(ValueError, match="float32"):
            jtfne.tune_handles(
                model,
                objectives=obj,
                parameters={"drive.E.rate": (100.0, 100.000001)},
                optimizer=opt,
                simulation=sim,
                steps=1,
                seed=0,
                surrogate="soft_rate",
            )

    def test_soft_rate_nonfinite_best_keeps_input_model(self, monkeypatch):
        import jaxfne.optim.core as core_mod

        model = _izh_model()
        sim = _izh_sim()
        obj = _rate_obj()
        spec = jtfne.optax_adam(learning_rate=0.05, differentiability_status="declared_surrogate")

        def fake_loop(**kwargs):
            return [99.0], float("inf"), [], 1

        monkeypatch.setattr(core_mod, "_run_optax_clipped_loop", fake_loop)
        result = _tune_handles_soft_rate_optax(
            model=model,
            simulation=sim,
            objective=obj,
            spec=spec,
            bounds={"drive.E.rate": (1.0, 10.0)},
            n_steps=1,
            seed=0,
            base_report={"same_model_unchanged": True},
        )
        assert result.model is model
        assert result.best_parameters == {}
        assert result.best_score == float("inf")
        assert result.summary["same_model_unchanged"] is True
        assert result.summary["acceptance_decision"] == "REVISE"

    def test_tune_handles_blackbox_all_rejected_keeps_model_unchanged(self, monkeypatch):
        import jaxfne.optim.handles as handles_mod

        model = _izh_model()
        sim = _izh_sim()
        obj = _rate_obj()

        def fake_agsdr(**kwargs):
            return {
                "best_parameters": {},
                "best_score": float("inf"),
                "generation_records": [],
                "all_scores": [float("inf")],
                "all_candidates": [],
            }

        monkeypatch.setattr(handles_mod, "_run_agsdr_optimization_loop", fake_agsdr)
        result = jtfne.tune_handles(
            model,
            objectives=obj,
            parameters={"cells.izhikevich.a[all]": (0.01, 0.05)},
            optimizer=jtfne.agsdr(),
            simulation=sim,
            generations=1,
            population_size=1,
            seed=0,
        )
        assert result.model is model
        assert result.summary["same_model_unchanged"] is True
        assert result.summary["acceptance_decision"] == "REVISE"

    def test_tune_handles_refuses_both_objective_and_objectives(self):
        model = _izh_model()
        obj = _rate_obj()
        with pytest.raises(ValueError, match="not both"):
            jtfne.tune_handles(
                model,
                objective=obj,
                objectives=obj,
                parameters={"cells.izhikevich.a[all]": (0.01, 0.05)},
                simulation=_izh_sim(),
            )

    def test_tune_handles_uses_falsy_simulation_without_replacing(self):
        class _FalsySim:
            def __bool__(self):
                return False

            duration_ms = 10.0
            dt_ms = 0.5
            seed = 0

            @property
            def resolved_runtime(self):
                raise RuntimeError("falsy simulation was actually used")

        model = _izh_model()
        with pytest.raises(RuntimeError, match="falsy simulation was actually used"):
            jtfne.tune_handles(
                model,
                objectives=_rate_obj(),
                parameters={"cells.izhikevich.a[all]": (0.01, 0.05)},
                simulation=_FalsySim(),
            )

    @pytest.mark.parametrize("bad", _BAD_STRICT_INTS + [-1])
    def test_tune_handles_rejects_invalid_steps(self, bad):
        model = _izh_model()
        with pytest.raises(ValueError, match="steps"):
            jtfne.tune_handles(
                model,
                objectives=_rate_obj(),
                parameters={"drive.E.rate": (1.0, 10.0)},
                optimizer=jtfne.optax_adam(
                    learning_rate=0.05, differentiability_status="declared_surrogate"
                ),
                simulation=_izh_sim(),
                steps=bad,
                surrogate="soft_rate",
            )

    @pytest.mark.parametrize("bad", _BAD_STRICT_INTS + [0, -1])
    def test_tune_handles_rejects_invalid_generations_and_population_size(self, bad):
        model = _izh_model()
        with pytest.raises(ValueError, match="generations"):
            jtfne.tune_handles(
                model,
                objectives=_rate_obj(),
                parameters={"cells.izhikevich.a[all]": (0.01, 0.05)},
                simulation=_izh_sim(),
                generations=bad,
            )
        with pytest.raises(ValueError, match="population_size"):
            jtfne.tune_handles(
                model,
                objectives=_rate_obj(),
                parameters={"cells.izhikevich.a[all]": (0.01, 0.05)},
                simulation=_izh_sim(),
                population_size=bad,
            )

    @pytest.mark.parametrize("bad", _BAD_STRICT_INTS)
    def test_tune_handles_rejects_invalid_seed(self, bad):
        model = _izh_model()
        with pytest.raises(ValueError, match="seed"):
            jtfne.tune_handles(
                model,
                objectives=_rate_obj(),
                parameters={"cells.izhikevich.a[all]": (0.01, 0.05)},
                simulation=_izh_sim(),
                seed=bad,
            )

    def test_tune_handles_refuses_implicit_surrogate_fallback_for_source_scale(self):
        model = _izh_model()
        sim = _izh_sim()
        obj = _rate_obj()
        path = "cells.izhikevich.source_scale[all]"
        with pytest.raises(ValueError, match=r"cells\.izhikevich\.source_scale\[all\].*soft_rate"):
            jtfne.tune_handles(
                model,
                objectives=obj,
                parameters={path: (0.5, 2.0)},
                optimizer=jtfne.optax_adam(
                    learning_rate=0.05, differentiability_status="declared_surrogate"
                ),
                simulation=sim,
                steps=1,
                seed=0,
            )


# ---------------------------------------------------------------------------
# manifests.py
# ---------------------------------------------------------------------------


class TestSerializeOptimizationManifestGuards:
    def test_preserves_bool_and_handles_huge_int_and_arrays(self):
        nested_list = [1, True, np.int64(2), jnp.asarray(0.5)]
        hyperparams = {
            "flag": True,
            "np_flag": np.bool_(False),
            "huge": 10**400,
            "arr": jnp.asarray([1.0, 2.0]),
            "np_arr": np.array([3, 4]),
            "np_scalar": np.float32(1.25),
            "nested": nested_list,
            "fn": lambda x: x,
        }
        manifest = serialize_optimization_manifest(None, hyperparams)
        hp = manifest["hyperparams"]
        assert hp["flag"] is True
        assert hp["np_flag"] is False
        assert hp["huge"] == 10**400
        assert hp["arr"] == [1.0, 2.0]
        assert hp["np_arr"] == [3, 4]
        assert hp["np_scalar"] == pytest.approx(1.25)
        assert hp["nested"][1] is True
        assert "fn" not in hp
        # Mutating original container must not affect manifest
        nested_list.append(999)
        assert len(hp["nested"]) == 4
        json.dumps(manifest, allow_nan=False)

    def test_supports_slots_dataclass_and_json_safe_nonfinite_and_complex(self):
        @dataclasses.dataclass(slots=True)
        class _SlottedState:
            step: int
            flag: bool
            arr: np.ndarray
            scalar: np.float32
            inf_val: float
            nan_val: float
            z: complex
            raw_bytes: bytes

        state = _SlottedState(
            step=4,
            flag=True,
            arr=np.array([1.0, float("inf")]),
            scalar=np.float32(2.5),
            inf_val=float("inf"),
            nan_val=float("nan"),
            z=1 + 2j,
            raw_bytes=b"12",
        )
        manifest = serialize_optimization_manifest(
            state,
            {"inf_hp": float("inf"), "nan_hp": float("nan"), "z_hp": 1 + 2j},
        )
        st = manifest["state"]
        assert st["step"] == 4
        assert st["flag"] is True
        assert st["arr"] == [1.0, None]
        assert st["scalar"] == pytest.approx(2.5)
        assert st["inf_val"] is None
        assert st["nan_val"] is None
        assert st["z"] == "(1+2j)"
        assert st["raw_bytes"] == "b'12'"
        assert manifest["hyperparams"]["inf_hp"] is None
        assert manifest["hyperparams"]["nan_hp"] is None
        assert manifest["hyperparams"]["z_hp"] == "(1+2j)"
        json.dumps(manifest, allow_nan=False)

    def test_colliding_keys_raise_at_top_level_and_inside_object_array(self):
        with pytest.raises(ValueError, match="colliding dict key"):
            serialize_optimization_manifest(None, {1: "a", "1": "b"})

        class _BadState:
            def __init__(self):
                self.__dict__.update({1: "a", "1": "b"})

        with pytest.raises(ValueError, match="colliding dict key"):
            serialize_optimization_manifest(_BadState(), {})

        obj_arr = np.array([{1: "a", "1": "b"}], dtype=object)
        with pytest.raises(ValueError, match="colliding dict key"):
            serialize_optimization_manifest(None, {"arr": obj_arr})

    def test_jax_inf_array_serializes_to_none_list(self):
        manifest = serialize_optimization_manifest(None, {"arr": jnp.array([float("inf")])})
        assert manifest["hyperparams"]["arr"] == [None]
        json.dumps(manifest, allow_nan=False)

    def test_callable_filtered_before_top_level_key_collision_check(self):
        manifest = serialize_optimization_manifest(None, {1: lambda x: x, "1": "ok"})
        assert manifest["hyperparams"] == {"1": "ok"}


# ---------------------------------------------------------------------------
# bounds.py
# ---------------------------------------------------------------------------


class TestEnforceParameterBoundsHardening:
    @pytest.mark.parametrize("bad", _BAD_REAL_SCALARS + [[1.0, True], [1.0, 1 + 2j]])
    def test_rejects_non_real_bounds_and_proposals(self, bad):
        proposals = jnp.array([0.5, 0.5], dtype=jnp.float32)
        with pytest.raises(ValueError):
            enforce_parameter_bounds(proposals, bad, [2.0, 2.0])
        with pytest.raises(ValueError):
            enforce_parameter_bounds(proposals, [0.0, 0.0], bad)
        with pytest.raises(ValueError):
            enforce_parameter_bounds(bad, [0.0, 0.0], [2.0, 2.0])

    def test_rejects_float32_overflow_bounds_post_cast(self):
        proposals = jnp.array([0.0, 1.0], dtype=jnp.float32)
        with pytest.raises(ValueError, match="overflow"):
            enforce_parameter_bounds(proposals, [1e40, 0.0], [2e40, 1.0])
        with pytest.raises(ValueError, match="overflow"):
            enforce_parameter_bounds(proposals, [0.0, -2e40], [1.0, -1e40])

    def test_rejects_2d_bounds_promoting_1d_proposals(self):
        proposals = jnp.array([0.5, 0.5], dtype=jnp.float32)
        lows = jnp.array([[0.0, 0.0]], dtype=jnp.float32)
        highs = jnp.array([[1.0, 1.0]], dtype=jnp.float32)
        with pytest.raises(ValueError, match="1-D"):
            enforce_parameter_bounds(proposals, lows, highs)
