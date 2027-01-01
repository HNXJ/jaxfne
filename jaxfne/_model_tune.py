"""Model.tune() -- AGSDR/GSDR/Optax parameter optimization, plus
``with_emitter_parameters()``/``with_hdp_initial_state()``/
``with_recurrent_coupling()`` and the free-function parameter-editing
helpers (``_model_with_scalar_parameter``, ``_mask_for_parameter``,
``_model_with_matrix_parameter``, ``_model_with_parameters``).

Split out of ``jaxfne/_model.py`` (Phase 2 defragmentation, 2026-07-20, part
of the 0.4.8-0.4.48 roadmap's Defragmentation wave 1).
"""

from __future__ import annotations

import hashlib
import math
import numbers
import warnings as _warnings
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Optional

import jax
import jax.numpy as jnp
import numpy as np

if TYPE_CHECKING:
    from .optim import OptimizerSpec
    from ._model import Model

from .emitters import (
    is_placeholder_dense_W,
    materialize_dense_W_from_edge_list,
    resolve_edge_weight,
    resolve_receptor_index,
)
from .io import json_safe
from ._param_handles import is_handle_path, set_parameter
from ._runtime_config import _serialize_bound
from ._signals import Objective, Simulation, _finite_or_none
from ._model import EdgeParameterSpec, MatrixParameterSpec, TuneResult


def _dense_recurrent_weight_host(model: "Model", target: str = "W") -> np.ndarray:
    """Host-side dense recurrent matrix for mask construction and matrix tuning."""
    emitter = model.params["emitter"]
    if target != "W":
        return np.asarray(getattr(emitter, target), dtype=float)
    if not is_placeholder_dense_W(emitter.W, emitter.n_neurons):
        return np.asarray(emitter.W, dtype=float)
    edge_list = model.params.get("edge_list")
    if edge_list is None or edge_list.n_edges == 0:
        return np.zeros((emitter.n_neurons, emitter.n_neurons), dtype=float)
    dtype_ref = getattr(emitter, "v0", None)
    if dtype_ref is None:
        dtype_ref = getattr(emitter, "drive", None)
    w_dtype = (
        dtype_ref.dtype
        if dtype_ref is not None and hasattr(dtype_ref, "dtype")
        else edge_list.weight.dtype
    )
    return np.asarray(
        materialize_dense_W_from_edge_list(
            edge_list,
            emitter.n_neurons,
            dtype=w_dtype,
            presynaptic_sign=emitter.sign,
        ),
        dtype=float,
    )


def _scale_edge_list_weights(
    model: "Model",
    scale_fn,
    *,
    resolve_signed: bool = False,
) -> "Model":
    """Apply ``scale_fn(weight_array)`` to authoritative edge_list weights.

    When ``resolve_signed=True`` (required for sign-dependent transforms such as
    ``gAMPA``), compact unsigned-magnitude storage is resolved to signed
    per-edge weights via :func:`resolve_edge_weight` before applying
    ``scale_fn``, preserving unrelated compact attributes (tau, delay,
    receptor_index). Sign-invariant transforms (``synaptic_gain``) may keep
    compact weight storage.
    """
    from ._model import Model

    emitter = model.params["emitter"]
    edges = model.params["edge_list"]
    if not resolve_signed and edges.weight_storage == "magnitude_times_presynaptic_sign":
        if edges.mechanism_weight_magnitude_table is not None:
            table = scale_fn(np.asarray(edges.mechanism_weight_magnitude_table, dtype=float))
            edges = replace(
                edges,
                mechanism_weight_magnitude_table=jnp.asarray(table, dtype=edges.weight.dtype),
            )
        elif edges.weight_magnitude is not None:
            mag = scale_fn(np.asarray([float(np.asarray(edges.weight_magnitude))], dtype=float))
            edges = replace(
                edges,
                weight_magnitude=jnp.asarray(mag[0], dtype=edges.weight.dtype),
            )
        else:
            raise ValueError("compact edge_list weight has no magnitude metadata")
    elif not resolve_signed and edges.weight_storage == "sign_from_receptor":
        if edges.weight_magnitude is None:
            raise ValueError(
                "edge_list.weight_storage='sign_from_receptor' requires weight_magnitude"
            )
        mag = scale_fn(np.asarray([float(np.asarray(edges.weight_magnitude))], dtype=float))
        edges = replace(
            edges,
            weight_magnitude=jnp.asarray(mag[0], dtype=edges.weight.dtype),
        )
    else:
        resolved = resolve_edge_weight(
            edges, edges.weight.dtype, presynaptic_sign=emitter.sign
        )
        weights = scale_fn(np.asarray(resolved, dtype=float))
        edges = replace(
            edges,
            weight=jnp.asarray(weights, dtype=edges.weight.dtype),
            weight_storage="per_edge",
            weight_magnitude=None,
            mechanism_weight_magnitude_table=None,
        )
    params = dict(model.params)
    params["edge_list"] = edges
    return Model(
        cfg=model.cfg,
        params=params,
        static=dict(model.static),
    )


def _parameter_spec_to_dict(value: Any) -> Any:
    """Return the compact JSON-safe declaration used in tuning reports."""
    if isinstance(value, EdgeParameterSpec):
        return value.to_dict()
    if isinstance(value, MatrixParameterSpec):
        return {
            "type": "MatrixParameterSpec",
            "mask": value.mask,
            "bounds": _serialize_bound(value.bounds),
            "init": value.init,
            "trainable": value.trainable,
            "target": value.target,
        }
    return _serialize_bound(value)


def _array_evidence(value: Any) -> dict[str, Any] | None:
    """Summarize an array for tuning evidence without embedding trajectories."""
    if value is None:
        return None
    arr = np.asarray(value)
    raw = np.ascontiguousarray(arr).tobytes()
    finite = bool(np.all(np.isfinite(arr)))
    return {
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "finite": finite,
        "min": float(np.min(arr)) if arr.size else None,
        "max": float(np.max(arr)) if arr.size else None,
        "mean": float(np.mean(arr)) if arr.size else None,
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _candidate_state_evidence(model: "Model", state_diagnostics: Any) -> dict[str, Any]:
    """Return compact W0/Wfinal/H evidence for one candidate evaluation."""
    evidence: dict[str, Any] = {}
    if "edge_list" in model.params:
        edges = model.params["edge_list"]
        emitter = model.params.get("emitter")
        resolved_w = resolve_edge_weight(
            edges,
            edges.weight.dtype,
            presynaptic_sign=getattr(emitter, "sign", None) if emitter is not None else None,
        )
        evidence["W0"] = _array_evidence(resolved_w)
    if state_diagnostics:
        evidence["W_final"] = _array_evidence(state_diagnostics.get("w_final"))
        evidence["H_final"] = _array_evidence(state_diagnostics.get("H_final"))
        evidence["H_trace"] = _array_evidence(state_diagnostics.get("H_trace"))
    return evidence


CANDIDATE_BATCH_STATUS = (
    "opt_in_vmap_scalar: scalar black-box sweeps on eligible fixed-topology dense "
    "and zero-delay edge_list Izhikevich routes (source_scale, drive_gain, "
    "synaptic_gain, gAMPA; compact-weight gAMPA falls back to serial) support "
    "batch_candidates=True via jax.vmap; default stays serial, ineligible routes "
    "(delayed or non-Izhikevich edge_list, external drives, ablations) fall back "
    "to serial, and the generational AGSDR loop is adaptive across generations so "
    "it stays serial."
)


def tune(
    self: "Model",
    objective: Optional["Objective"] = None,
    optimizer: Any = None,
    steps: int = 0,
    seed: int = 0,
    scope: Optional[str] = None,
    strict: bool = False,
    simulation: Optional[Simulation] = None,
    parameter: Optional[str] = None,
    bounds: Optional[tuple[float, float]] = None,
    # Multi-parameter optimization path
    parameters: Optional[dict[str, Any]] = None,
    generations: Optional[int] = None,
    population_size: Optional[int] = None,
    # New plural form for public API
    objectives: Optional["Objective"] = None,
    batch_candidates: bool = False,
    common_random_numbers: bool = False,
    reevaluate_winner: bool = False,
    reevaluate_seeds: int = 1,
) -> "TuneResult":
    """Run black-box tuning loop (single or multi-parameter).

    Public API: tune(objectives=objectives, optimizer=optimizer, simulation=simulation)
    Returns TuneResult with best_parameters, best_score, history, and summary.

    Each ``parameters`` entry is ``(lo, hi)`` for a linear-scale parameter or
    ``(lo, hi, "log")`` for a log-scale one, which the AGSDR engine optimizes in
    ``u = ln(theta)`` while reporting theta units. The single-parameter
    ``bounds=`` takes a ``(lo, hi)`` pair only; a three-element bound there is
    refused.

    Legacy API: tune(objective=objective, parameter=..., bounds=...) for backward compatibility.
    Also returns TuneResult (not tuple).

    This is a computational scaffold: no biological calibration, no field-solver upgrade,
    and no optimizer-selected mechanism claim are made.

    In the ``parameter=`` scan, candidate simulation seeds come from SeedSequence
    over (seed, 0, candidate index), the optimizer's ``_candidate_sim_seed``
    scheme, so scans with adjacent seeds share no simulation seed. The
    multi-parameter path seeds each candidate from SeedSequence over the
    optimizer seed and (generation, row) through the same scheme.
    """
    from .optim import _resolve_optimizer, propose_blackbox_candidates, require_optax
    from .optim.core import _candidate_sim_seed

    # Normalize objectives vs objective
    if objectives is not None:
        objective = objectives
    elif objective is None:
        raise ValueError("Either 'objective' (legacy) or 'objectives' (public) must be provided")

    cfg_meta = self.cfg.metadata
    spec = _resolve_optimizer(optimizer)
    sim = simulation or Simulation(duration_ms=10.0, dt_ms=0.1, seed=seed)

    if (
        isinstance(reevaluate_seeds, bool)
        or not isinstance(reevaluate_seeds, numbers.Integral)
        or reevaluate_seeds < 1
    ):
        raise ValueError(f"tune() reevaluate_seeds must be an integer >= 1, got {reevaluate_seeds!r}")

    seed_options = [
        name
        for name, is_set in (
            ("common_random_numbers", bool(common_random_numbers)),
            ("reevaluate_winner", bool(reevaluate_winner)),
            ("reevaluate_seeds", reevaluate_seeds != 1),
        )
        if is_set
    ]

    def refuse_seed_options(names: list[str], reason: str) -> None:
        if names:
            raise ValueError(
                f"tune() option(s) {', '.join(names)} not used with optimizer "
                f"{spec.optimizer!r}: {reason}"
            )

    if not reevaluate_winner:
        refuse_seed_options(
            [n for n in seed_options if n == "reevaluate_seeds"],
            "reevaluate_seeds needs reevaluate_winner=True",
        )

    # Detect multi-parameter path: either explicit parameters dict, or AGSDROptimizerSpec
    # If optimizer is an AGSDROptimizerSpec, extract parameters from it
    if parameters is None and hasattr(optimizer, "parameters"):
        # optimizer is likely an AGSDROptimizerSpec
        parameters = optimizer.parameters
        if generations is None and hasattr(optimizer, "generations"):
            generations = optimizer.generations
        if population_size is None and hasattr(optimizer, "population_size"):
            population_size = optimizer.population_size

    # Detect multi-parameter path
    if parameters is not None:
        dropped = [
            name
            for name, value in (
                ("parameter", parameter),
                ("bounds", bounds),
                ("steps", steps if steps else None),
                ("scope", scope),
            )
            if value is not None
        ]
        if dropped:
            _warnings.warn(
                "tune(): multi-parameter path selected via `parameters`; "
                f"single-parameter arguments ignored: {', '.join(dropped)}.",
                UserWarning,
                stacklevel=2,
            )
        # Extract seed from optimizer if not explicitly overridden via model.tune(..., seed=nonzero)
        opt_seed = getattr(optimizer, "seed", 0)
        actual_seed = seed if seed != 0 else opt_seed
        resolved_generations = 8 if generations is None else int(generations)
        if resolved_generations < 1:
            raise ValueError(
                f"generations must be >= 1, got {generations!r}"
            )
        resolved_population_size = 6 if population_size is None else int(population_size)
        if resolved_population_size < 1:
            raise ValueError(
                f"population_size must be >= 1, got {population_size!r}"
            )
        return self._tune_multiparameter(
            objective=objective,
            optimizer=optimizer,
            spec=spec,
            parameters=parameters,
            generations=resolved_generations,
            population_size=resolved_population_size,
            seed=int(actual_seed),
            strict=strict,
            simulation=sim,
            batch_candidates=bool(batch_candidates),
            common_random_numbers=bool(common_random_numbers),
            reevaluate_winner=bool(reevaluate_winner),
            reevaluate_seeds=int(reevaluate_seeds),
        )

    # Single-parameter path (backward compat)
    dropped_multi = [
        name
        for name, value in (("generations", generations), ("population_size", population_size))
        if value is not None
    ]
    if dropped_multi:
        _warnings.warn(
            "tune(): single-parameter path selected; "
            f"multi-parameter arguments ignored: {', '.join(dropped_multi)}. "
            "Pass `parameters={...}` to use them.",
            UserWarning,
            stacklevel=2,
        )
    if parameter is None:
        parameter = "source_scale"
    if bounds is None:
        bounds = (0.25, 4.0)
    if isinstance(bounds, (tuple, list)) and len(bounds) != 2:
        raise ValueError(
            f"tune() bounds for parameter {parameter!r} must be a (lo, hi) pair; "
            f"got {bounds!r}"
        )

    n_steps = max(0, int(steps))
    base_report: dict[str, Any] = {
        "same_model_unchanged": True,
        "steps_requested": n_steps,
        "seed": int(seed),
        "scope": scope or spec.optimizer,
        "parameter": parameter,
        "bounds": [float(bounds[0]), float(bounds[1])],
        "optimizer": spec.to_dict(),
        "objective_name": getattr(objective, "name", "spectrolaminar_objective")
        if not isinstance(objective, str)
        else objective,
        "losses_declared": len(getattr(objective, "losses", []))
        if not isinstance(objective, str)
        else 0,
        "regularizers_declared": len(getattr(objective, "regularizers", []))
        if not isinstance(objective, str)
        else 0,
        "gates_declared": len(getattr(objective, "gates", []))
        if not isinstance(objective, str)
        else 0,
        "claim_level": cfg_meta.get("claim_level", "computational_scaffold"),
        "source_calibration_status": cfg_meta.get(
            "source_calibration_status", "uncalibrated_izhikevich_native_current"
        ),
        "source_projection_mode": cfg_meta.get("source_projection_mode", "proxy_no_field_solve"),
        "field_solver_status": cfg_meta.get("field_solver_status", "linear_solver"),
        "field_claim_level": "proxy_readout",
        "physical_amplitude_calibrated": False,
        "empirical_validation_status": "not_empirically_validated",
        "mechanism_claim_status": "not_claimed",
        "biological_learning_claim": False,
        "amplitude_claim_allowed": False,
        "surrogate_status": spec.surrogate_status,
        "final_evaluation_basis": "total_loss",
    }

    if spec.is_differentiable_path():
        refuse_seed_options(seed_options, "the gradient path has no candidate or re-evaluation seeds")
        if not spec.gradient_path_safe():
            report = {
                **base_report,
                "tuning_status": "blocked_non_differentiable_path",
                "acceptance_decision": "REVISE",
                "warnings": [
                    "optax_requires_differentiable_or_declared_surrogate",
                    "spiking_reset_not_differentiable_without_surrogate",
                ],
            }
            return TuneResult(
                best_parameters={},
                best_score=float("inf"),
                history=[],
                summary=json_safe(report),
                model=self,
            )
        try:
            require_optax()
            optax_status = "available"
        except ImportError:
            if strict:
                raise
            optax_status = "unavailable"

        # Narrow real gradient path: source_scale is a linear post-processing
        # rescale of already-simulated arrays (source_proxy = source_scale *
        # (current_native + GAIN * spikes)) -- never crosses the spike/reset
        # boundary, so this specific case is genuinely differentiable without
        # any surrogate. Only wired for a single loss on a metric linear in
        # source_scale; anything else falls through to the honest stub below.
        from .optim.core import _tune_source_scale_optax, _SOURCE_SCALE_LINEAR_METRICS

        single_loss = getattr(objective, "losses", [])
        obj_regularizers = getattr(objective, "regularizers", [])
        obj_gates = getattr(objective, "gates", [])
        eligible = (
            optax_status == "available"
            and (parameter is None or parameter == "source_scale")
            and n_steps > 0
            and len(single_loss) == 1
            and not obj_regularizers
            and not obj_gates
            and single_loss[0].get("metric") in _SOURCE_SCALE_LINEAR_METRICS
            and single_loss[0].get("target") is not None
        )
        if eligible:
            return _tune_source_scale_optax(
                model=self,
                simulation=sim,
                objective=objective,
                spec=spec,
                bounds=bounds,
                n_steps=n_steps,
                seed=seed,
                base_report=base_report,
            )

        # Second narrow real gradient path: drive_gain/synaptic_gain/gAMPA
        # DO cross the spike/reset boundary, but JAX already differentiates
        # through Model.simulate()'s hard jnp.where-based reset without any
        # kernel change -- verified empirically (real nonzero gradient at
        # emitters.py's existing, unmodified step dynamics). The soft-rate
        # surrogate lives only at the loss level (_evaluate_soft_rate_targets,
        # already used and tested in the AGSDR two-level inner loop), reused
        # here rather than reinvented. Only wired for a jtfne.rate_targets(...)
        # -style objective; anything else falls through to the stub below.
        from .optim.core import _tune_scalar_soft_rate_optax, _SCALAR_SOFT_RATE_PARAMETERS

        def _is_rate_targets_gate(g: Any) -> bool:
            return (
                isinstance(g, dict)
                and "groups" in g.get("metadata", {})
                and "targets_hz" in g.get("metadata", {})
            )

        has_rate_targets_gate = any(_is_rate_targets_gate(g) for g in obj_gates)
        all_gates_are_rate_targets = all(_is_rate_targets_gate(g) for g in obj_gates)
        eligible_soft_rate = (
            optax_status == "available"
            and parameter in _SCALAR_SOFT_RATE_PARAMETERS
            and n_steps > 0
            and has_rate_targets_gate
            and all_gates_are_rate_targets
            and not single_loss
            and not obj_regularizers
        )
        if eligible_soft_rate:
            return _tune_scalar_soft_rate_optax(
                model=self,
                simulation=sim,
                objective=objective,
                spec=spec,
                parameter=parameter,
                bounds=bounds,
                n_steps=n_steps,
                seed=seed,
                base_report=base_report,
            )

        # Lane 8 handles: a single named parameter path shares the gradient
        # entry point when optax is available; legacy names and the
        # optax-missing case fall through to the guard below unchanged.
        # (A non-differentiable handle raises naming the path -- Model.tune
        # takes no surrogate= argument.)
        if optax_status == "available" and is_handle_path(parameter):
            from .optim.handles import _tune_single_handle_optax

            handled = _tune_single_handle_optax(
                model=self,
                simulation=sim,
                objective=objective,
                spec=spec,
                parameter=parameter,
                bounds=bounds,
                n_steps=n_steps,
                seed=seed,
                base_report=base_report,
            )
            if handled is not None:
                return handled

        report = {
            **base_report,
            "tuning_status": "optax_guarded_path_no_loop_v0.0.8",
            "acceptance_decision": "REVISE",
            "optax_status": optax_status,
            "same_model_unchanged": True,
            "warnings": [
                "optax_not_installed_gradient_loop_not_run"
                if optax_status == "unavailable"
                else "differentiable_loop_not_enabled_for_spiking_reset_without_explicit_surrogate_kernel"
            ],
        }
        return TuneResult(
            best_parameters={},
            best_score=float("inf"),
            history=[],
            summary=json_safe(report),
            model=self,
        )

    if n_steps <= 0:
        refuse_seed_options(seed_options, "steps=0 runs no candidate")
        report = {
            **base_report,
            "tuning_status": "metadata_only_no_steps_requested",
            "acceptance_decision": "REVISE",
            "candidate_history": [],
            "warnings": ["no_blackbox_steps_requested"],
        }
        return TuneResult(
            best_parameters={},
            best_score=float("inf"),
            history=[],
            summary=json_safe(report),
            model=self,
        )

    candidates = propose_blackbox_candidates(
        optimizer=spec,
        n_steps=n_steps,
        seed=int(seed),
        bounds=(float(bounds[0]), float(bounds[1])),
    )
    opt_sim_seeds: list[int] = []
    batched_signals = None
    batched_metrics: list[dict[str, Optional[float]]] | None = None
    batched_group_results: list[tuple[Optional[float], bool]] | None = None
    batched_eval_obj: Objective | None = None
    candidate_batch_mode = "serial"
    if batch_candidates:
        from ._model_evaluate import evaluate as _default_evaluate
        from ._model_simulate import (
            _simulate_scalar_candidate_batch,
            _simulate_scalar_candidate_batch_arrays,
        )
        from ._signals import (
            _compute_group_rates_batch,
            _compute_metrics_batch,
            _evaluate_gate_spec,
            _evaluate_loss_spec,
            _evaluate_regularizer_spec,
            _grid_step_index,
            _objective_referenced_metrics,
            _parse_group_rate_targets_spec,
        )

        candidate_seeds = [
            _candidate_sim_seed(int(seed), 0, 0 if common_random_numbers else idx)
            for idx in range(len(candidates))
        ]
        opt_sim_seeds.extend(int(s) for s in candidate_seeds)
        obj_norm = Objective(name=objective) if isinstance(objective, str) else objective
        is_default_eval = getattr(self.evaluate, "__func__", None) is _default_evaluate
        is_group_rate_obj = getattr(obj_norm, "kind", "generic") == "group_rate_targets"
        group_rate_spec = (
            _parse_group_rate_targets_spec(obj_norm)
            if (is_default_eval and is_group_rate_obj)
            else None
        )
        if group_rate_spec is not None:
            n_neurons_hint = getattr(self.params.get("emitter"), "n_neurons", None)
            if n_neurons_hint is not None:
                n_neurons_i = int(n_neurons_hint)
                if any(
                    i < 0 or i >= n_neurons_i
                    for idx_list in group_rate_spec["groups"].values()
                    for i in idx_list
                ):
                    group_rate_spec = None
        use_fast_batch_eval = is_default_eval and (
            not is_group_rate_obj or group_rate_spec is not None
        )
        if use_fast_batch_eval:
            if group_rate_spec is not None:
                needed_metrics = None
                # Serial _evaluate_group_rate_targets checks V_m, spikes, and
                # sources (when sim.record_sources is True) for non-finiteness.
                req_record_v = True
                req_record_sources = bool(sim.record_sources)
            else:
                needed_metrics = _objective_referenced_metrics(obj_norm)
                req_record_v = "mean_V_m" in needed_metrics
                # Generic _compute_metrics_batch never reads sources_b; field
                # metrics use field_b.source_proxy computed internally when
                # sim.record_fields=True.
                req_record_sources = False
            packed = _simulate_scalar_candidate_batch_arrays(
                self,
                sim,
                parameter,
                [float(c) for c in candidates],
                candidate_seeds,
                record_v=req_record_v,
                record_sources=req_record_sources,
            )
            if packed is not None:
                time_ms_b, voltages_b, spikes_b, sources_b, field_b, _rt_rep = packed
                if group_rate_spec is not None:
                    n_steps_b = int(spikes_b.shape[1])
                    dt_ms_b = float(sim.dt_ms)
                    start_idx = _grid_step_index(group_rate_spec["burn_in_ms"], dt_ms_b)
                    window_end_ms = group_rate_spec["window_end_ms"]
                    end_idx = (
                        n_steps_b
                        if window_end_ms is None
                        else min(n_steps_b, _grid_step_index(window_end_ms, dt_ms_b))
                    )
                    if start_idx < 0 or start_idx >= n_steps_b or end_idx <= start_idx:
                        batched_group_results = [(None, False) for _ in range(len(candidates))]
                    else:
                        groups_map = group_rate_spec["groups"]
                        targets_map = group_rate_spec["targets_hz"]
                        weights_map = group_rate_spec["weights"]
                        eps = group_rate_spec["epsilon"]
                        has_empty_group = any(not idx_list for idx_list in groups_map.values())
                        rates_b, finite_b = _compute_group_rates_batch(
                            spikes_b,
                            dt_ms_b,
                            (start_idx, end_idx),
                            groups_map,
                            voltages_b=voltages_b,
                            sources_b=sources_b if sim.record_sources else None,
                        )
                        batched_group_results = []
                        for idx in range(len(candidates)):
                            if not finite_b[idx]:
                                batched_group_results.append((None, False))
                                continue
                            total_loss = 0.0
                            all_pass = not has_empty_group
                            has_loss_value = True
                            for gname, idx_list in groups_map.items():
                                if not idx_list:
                                    continue
                                rate_hz = rates_b[idx].get(gname)
                                if rate_hz is None:
                                    has_loss_value = False
                                    all_pass = False
                                    break
                                target_hz = targets_map[gname]
                                raw_loss = (
                                    (rate_hz - target_hz) / max(abs(target_hz), eps)
                                ) ** 2
                                total_loss += weights_map[gname] * raw_loss
                            score_val = _finite_or_none(total_loss) if has_loss_value else None
                            if score_val is None:
                                all_pass = False
                            batched_group_results.append((score_val, all_pass))
                    batched_eval_obj = obj_norm
                else:
                    assert needed_metrics is not None
                    batched_metrics = _compute_metrics_batch(
                        time_ms_b,
                        voltages_b,
                        spikes_b,
                        field_b,
                        needed_metrics,
                        no_spikes=False,
                    )
                    batched_eval_obj = obj_norm
                candidate_batch_mode = _rt_rep.get("candidate_batch_mode", "jax_vmap")
            else:
                candidate_batch_mode = "serial_fallback_ineligible"
        else:
            batched_signals = _simulate_scalar_candidate_batch(
                self,
                sim,
                parameter,
                [float(c) for c in candidates],
                candidate_seeds,
            )
            candidate_batch_mode = (
                batched_signals[0].metadata.get("batch_candidate_mode", "jax_vmap")
                if batched_signals is not None
                else "serial_fallback_ineligible"
            )
    best_model: Model = self
    best_loss: Optional[float] = None
    best_value: Optional[float] = None
    history: list[dict[str, Any]] = []
    warnings: list[str] = []
    for idx, candidate_value in enumerate(candidates):
        if batched_group_results is not None:
            score, gates_pass = batched_group_results[idx]
            eval_status = "objective_evaluate_group_rate_targets_v0.0.1"
            candidate_model = None
        elif batched_metrics is not None and batched_eval_obj is not None:
            computed_metrics = batched_metrics[idx]
            cand_warnings: list[str] = []
            total_loss = 0.0
            has_loss_value = False
            for loss_spec in getattr(batched_eval_obj, "losses", []):
                r = _evaluate_loss_spec(loss_spec, computed_metrics, cand_warnings, strict)
                if r.get("weighted_value") is not None:
                    total_loss += r["weighted_value"]
                    has_loss_value = True
            for reg_spec in getattr(batched_eval_obj, "regularizers", []):
                r = _evaluate_regularizer_spec(reg_spec, computed_metrics, cand_warnings, strict)
                if r.get("weighted_value") is not None:
                    total_loss += r["weighted_value"]
                    has_loss_value = True
            gates_pass = True
            for gate_spec in getattr(batched_eval_obj, "gates", []):
                r = _evaluate_gate_spec(
                    gate_spec,
                    computed_metrics,
                    cand_warnings,
                    strict,
                    cfg_meta=self.cfg.metadata,
                )
                if not r.get("pass", True):
                    gates_pass = False
            score = _finite_or_none(total_loss) if has_loss_value else None
            eval_status = "objective_evaluate_v0.0.5"
            candidate_model = None
        else:
            candidate_model = _model_with_scalar_parameter(self, parameter, float(candidate_value))
            if batched_signals is not None:
                candidate_signals = batched_signals[idx]
            else:
                cand_row = 0 if common_random_numbers else idx
                cand_sim_seed = _candidate_sim_seed(int(seed), 0, cand_row)
                opt_sim_seeds.append(int(cand_sim_seed))
                candidate_signals = candidate_model.simulate(sim.with_seed(cand_sim_seed))
            candidate_report = candidate_model.evaluate(candidate_signals, objective, strict=strict)
            score = candidate_report.get("total_loss")
            gates_pass = bool(candidate_report.get("all_gates_pass", False))
            eval_status = candidate_report.get("evaluation_status")
        if score is None:
            score = 0.0 if gates_pass else float("inf")
        score = float(score)
        accepted = gates_pass and math.isfinite(score) and (best_loss is None or score < best_loss)
        if accepted:
            best_loss = score
            best_value = float(candidate_value)
            if candidate_model is not None:
                best_model = candidate_model

        reasons = []
        if not gates_pass:
            reasons.append("failed_objective_gates")
        if not math.isfinite(score):
            reasons.append("non_finite_loss")

        history.append(
            {
                "step": idx,
                "candidate_value": float(candidate_value),
                "score": _finite_or_none(score),
                "all_gates_pass": gates_pass,
                "accepted_as_best": bool(accepted),
                "evaluation_status": eval_status,
                "rejection_reasons": reasons,
            }
        )
    if best_loss is None:
        warnings.append("no_finite_candidate_score")
        best_model = self
    elif (batched_metrics is not None or batched_group_results is not None) and best_value is not None:
        best_model = _model_with_scalar_parameter(self, parameter, best_value)

    # Compute candidate statistics for enhanced report
    candidate_values = [float(h["candidate_value"]) for h in history]
    candidate_scores = [h.get("score") for h in history]
    finite_scores = [s for s in candidate_scores if s is not None and math.isfinite(s)]

    score_variance = 0.0
    n_unique_scores = 0
    if len(finite_scores) > 1:
        score_variance = float(jnp.var(jnp.asarray(finite_scores)))
        n_unique_scores = len(set(finite_scores))

    reeval_fields: dict[str, Any] = {}
    if common_random_numbers or reevaluate_winner:
        reeval_fields["common_random_numbers"] = bool(common_random_numbers)
    if reevaluate_winner and best_loss is not None and math.isfinite(best_loss):
        n_re = int(reevaluate_seeds)
        opt_seed_set = frozenset(opt_sim_seeds)
        seen_re_seeds: set[int] = set()
        reeval_seed_list: list[int] = []
        reeval_scores: list[float] = []
        re_gen = 1_000_000
        while len(reeval_seed_list) < n_re:
            re_seed = int(_candidate_sim_seed(int(seed), re_gen, 0))
            re_gen += 1
            if re_seed in opt_seed_set or re_seed in seen_re_seeds:
                continue
            seen_re_seeds.add(re_seed)
            reeval_seed_list.append(re_seed)
            re_sigs = best_model.simulate(sim.with_seed(re_seed))
            re_rep = best_model.evaluate(re_sigs, objective, strict=strict)
            re_val = re_rep.get("total_score")
            if re_val is None:
                re_val = re_rep.get("total_loss")
            re_gates_pass = bool(re_rep.get("all_gates_pass", False))
            if re_val is None:
                re_val = 0.0 if re_gates_pass else float("inf")
            re_val_f = float(re_val)
            if not (re_gates_pass and math.isfinite(re_val_f)):
                re_val_f = float("inf")
            reeval_scores.append(re_val_f)
        assert set(reeval_seed_list).isdisjoint(opt_seed_set)
        failed_re = sum(1 for s in reeval_scores if not math.isfinite(s))
        all_finite_re = failed_re == 0 and bool(reeval_scores)
        mean_re = float(sum(reeval_scores) / len(reeval_scores)) if all_finite_re else float("inf")
        reeval_fields.update({
            "reevaluated_scores": [_finite_or_none(s) for s in reeval_scores],
            "reevaluated_best_score": _finite_or_none(mean_re),
            "selection_optimism_gap": _finite_or_none(mean_re - float(best_loss)) if math.isfinite(mean_re) else None,
            "reevaluation_sim_count": int(n_re),
            "reevaluation_failed_count": int(failed_re),
            "reevaluation_seeds_disjoint": True,
        })
    elif reevaluate_winner:  # no finite score, so no winner to score again
        reeval_fields.update({
            "reevaluated_best_score": None,
            "selection_optimism_gap": None,
            "reevaluation_sim_count": 0,
        })

    report = {
        **base_report,
        **reeval_fields,
        "same_model_unchanged": best_model is self,
        "tuning_status": "blackbox_loop_v0.0.6",
        "acceptance_decision": "ACCEPT_CANDIDATE" if best_loss is not None else "REVISE",
        "best_parameter_value": best_value,
        "best_score": _finite_or_none(best_loss) if best_loss is not None else None,
        "candidate_values": candidate_values,
        "candidate_scores": candidate_scores,
        "score_variance": score_variance,
        "n_unique_scores": n_unique_scores,
        "tuning_path": "scalar_black_box",
        "candidate_batch_mode": candidate_batch_mode,
        "candidate_history": history,
        "warnings": warnings
        + [
            "blackbox_loop_is_computational_scaffold_only",
            "optimizer_selected_candidate_is_not_biological_truth",
        ],
    }
    # Return TuneResult (new public API)
    # Note: model not included in summary (would not be JSON-safe)
    # Access tuned model separately: model_result = model.tune(...); print(model_result.summary)
    return TuneResult(
        best_parameters={"best_value": best_value} if best_value is not None else {},
        best_score=float(best_loss) if best_loss is not None else float("inf"),
        history=history,
        summary=json_safe(report),
        model=best_model,
    )


def _tune_multiparameter(
    self,
    objective: "Objective",
    optimizer: Any,
    spec: "OptimizerSpec",
    parameters: Any,
    generations: int,
    population_size: int,
    seed: int,
    strict: bool,
    simulation: "Simulation",
    batch_candidates: bool = False,
    common_random_numbers: bool = False,
    reevaluate_winner: bool = False,
    reevaluate_seeds: int = 1,
) -> "TuneResult":
    """Run multi-parameter AGSDR optimization loop.

    This is an internal helper called by tune() when the multi-parameter
    path is requested (parameters dict provided).

    If any parameter values are :class: objects and the
    optimizer has an inner_optimizer, routes to the two-level AGSDR+Adam path.
    Otherwise uses the scalar AGSDR black-box path.
    """
    from .optim import (
        _run_agsdr_optimization_loop,
        _tune_matrix_agsdr_optax,
    )
    from .optim.core import _candidate_sim_seed

    cfg_meta = self.cfg.metadata

    base_report: dict[str, Any] = {
        "same_model_unchanged": True,
        "seed": int(seed),
        "scope": "agsdr_multiparameter",
        "parameters": {k: _parameter_spec_to_dict(v) for k, v in parameters.items()},
        "generations": int(generations),
        "population_size": int(population_size),
        "simulation_seed": int(simulation.seed),
        "optimizer_seed": int(seed),
        "runtime": simulation.resolved_runtime.runtime_report(),
        "initial_weight_evidence": _candidate_state_evidence(self, None).get("W0"),
        "optimizer": spec.to_dict(),
        "objective_name": getattr(objective, "name", "spectrolaminar_objective")
        if not isinstance(objective, str)
        else objective,
        "losses_declared": len(getattr(objective, "losses", []))
        if not isinstance(objective, str)
        else 0,
        "regularizers_declared": len(getattr(objective, "regularizers", []))
        if not isinstance(objective, str)
        else 0,
        "gates_declared": len(getattr(objective, "gates", []))
        if not isinstance(objective, str)
        else 0,
        "claim_level": cfg_meta.get("claim_level", "computational_scaffold"),
        "source_calibration_status": cfg_meta.get(
            "source_calibration_status", "uncalibrated_izhikevich_native_current"
        ),
        "source_projection_mode": cfg_meta.get("source_projection_mode", "proxy_no_field_solve"),
        "field_solver_status": cfg_meta.get("field_solver_status", "linear_solver"),
        "field_claim_level": "proxy_readout",
        "physical_amplitude_calibrated": False,
        "empirical_validation_status": "not_empirically_validated",
        "mechanism_claim_status": "not_claimed",
        "biological_learning_claim": False,
        "amplitude_claim_allowed": False,
        "surrogate_status": spec.surrogate_status,
        "final_evaluation_basis": "total_loss",
    }

    # Separate scalar bounds from MatrixParameterSpec entries
    param_specs: dict[str, Any] = {}
    scalar_bounds: dict[str, tuple] = {}
    for k, v in parameters.items():
        if isinstance(v, (MatrixParameterSpec, EdgeParameterSpec)):
            param_specs[k] = v
            scalar_bounds[k] = v.bounds
        else:
            scalar_bounds[k] = tuple(v)

    # Two-level dispatch: matrix + inner_optimizer => AGSDR+Adam path
    inner_optimizer = getattr(optimizer, "inner_optimizer", None)
    inner_steps = getattr(optimizer, "inner_steps", 0)
    inner_objective = getattr(optimizer, "inner_objective", None)
    _validate_parameter_specs(self, param_specs, simulation)
    theta_0 = _initial_parameter_values(self, param_specs, scalar_bounds)
    base_report["theta_0"] = theta_0
    has_matrix = any(isinstance(value, MatrixParameterSpec) for value in param_specs.values())
    if (
        any(isinstance(value, EdgeParameterSpec) for value in param_specs.values())
        and inner_optimizer is not None
    ):
        raise ValueError(
            "EdgeParameterSpec currently uses the black-box AGSDR path; "
            "inner gradient refinement is not wired to EdgeList.weight"
        )

    if has_matrix and inner_optimizer is not None:
        log_scales = sorted(
            name for name, spec_bounds in scalar_bounds.items() if len(spec_bounds) > 2
        )
        if log_scales:
            raise ValueError(
                f"Matrix inner-gradient refinement of parameter(s) {log_scales!r} "
                "is linear-only; log-scale (lo, hi, \"log\") bounds need the "
                "black-box AGSDR path (no inner_optimizer)"
            )
        unused = [
            name
            for name, is_set in (
                ("common_random_numbers", common_random_numbers),
                ("reevaluate_winner", reevaluate_winner),
                ("reevaluate_seeds", reevaluate_seeds != 1),
            )
            if is_set
        ]
        if unused:
            raise ValueError(
                f"tune() option(s) {', '.join(unused)} not used with optimizer "
                f"{spec.optimizer!r}: the matrix inner-gradient path (inner_optimizer) "
                "has no candidate or re-evaluation seed options"
            )
        return _tune_matrix_agsdr_optax(
            model=self,
            objective=objective,
            parameters=parameters,
            param_specs=param_specs,
            scalar_bounds=scalar_bounds,
            inner_optimizer=inner_optimizer,
            inner_steps=inner_steps,
            inner_objective=inner_objective,
            spec=spec,
            generations=generations,
            population_size=population_size,
            seed=seed,
            strict=strict,
            simulation=simulation,
            base_report=base_report,
        )

    rejections_map = []
    candidate_evaluations: list[dict[str, Any]] = []

    # Call counter mapping evaluate_fn calls to (generation, row) in the order
    # _run_agsdr_optimization_loop calls them (row-major over the population).
    _candidate_calls = [0]
    _opt_sim_seeds: list[int] = []

    # Define scoring function for AGSDR loop
    def evaluate_fn(candidate_params: dict[str, float]) -> float:
        """Evaluate a candidate parameter dict and return loss."""
        gen, row = divmod(_candidate_calls[0], int(population_size))
        _candidate_calls[0] += 1
        reasons = []
        candidate_model = None
        candidate_report: dict[str, Any]
        state_diagnostics = None
        try:
            candidate_model = _model_with_parameters(
                self,
                candidate_params,
                param_specs if param_specs else None,
            )
            cand_row = 0 if common_random_numbers else row
            cand_sim_seed = int(_candidate_sim_seed(int(seed), gen, cand_row))
            _opt_sim_seeds.append(cand_sim_seed)
            candidate_signals = candidate_model.simulate(
                simulation.with_seed(cand_sim_seed)
            )
            state_diagnostics = candidate_model.last_hdp_diagnostics()
            if state_diagnostics is None:
                candidate_report = candidate_model.evaluate(
                    candidate_signals,
                    objective,
                    strict=strict,
                )
            else:
                try:
                    candidate_report = candidate_model.evaluate(
                        candidate_signals,
                        objective,
                        strict=strict,
                        state_diagnostics=state_diagnostics,
                    )
                except TypeError as exc:
                    # Preserve compatibility with user-supplied evaluators
                    # implementing the pre-HDP Model.evaluate signature.
                    if "state_diagnostics" not in str(exc):
                        raise
                    candidate_report = candidate_model.evaluate(
                        candidate_signals,
                        objective,
                        strict=strict,
                    )
        except (ValueError, FloatingPointError, OverflowError) as exc:
            candidate_report = {
                "evaluation_status": "candidate_evaluation_rejected",
                "total_loss": None,
                "total_score": None,
                "all_gates_pass": False,
                "invalid_status": f"{type(exc).__name__}: {exc}",
                "score_status": "positive_infinity",
                "warnings": ["expected_candidate_evaluation_failure"],
            }
            reasons.append(candidate_report["invalid_status"])

        score = candidate_report.get("total_score")
        if score is None:
            score = candidate_report.get("total_loss")
        gates_pass = bool(candidate_report.get("all_gates_pass", False))
        if score is None:
            score = 0.0 if gates_pass else float("inf")
        score = float(score)

        if not gates_pass:
            reasons.append("failed_objective_gates")
        if not math.isfinite(score):
            reasons.append("non_finite_loss")
        if not (gates_pass and math.isfinite(score)):
            candidate_report = {
                **candidate_report,
                "score_status": "positive_infinity",
            }

        rejections_map.append(reasons)
        candidate_evaluations.append(
            {
                "parameters": {key: float(value) for key, value in candidate_params.items()},
                "score": _finite_or_none(score),
                "score_status": (
                    "finite" if gates_pass and math.isfinite(score) else "positive_infinity"
                ),
                "accepted": bool(gates_pass and math.isfinite(score)),
                "rejection_reasons": reasons,
                "objective": candidate_report,
                "state_evidence": (
                    _candidate_state_evidence(candidate_model, state_diagnostics)
                    if candidate_model is not None
                    else {}
                ),
            }
        )

        return float(score) if (gates_pass and math.isfinite(score)) else float("inf")

    # Run AGSDR optimization (scalar_bounds only, not MatrixParameterSpec objects)
    candidate_batch_mode = ["serial"]
    evaluate_batch_fn = None
    if batch_candidates:
        from ._model_evaluate import evaluate as _default_evaluate
        from ._model_simulate import (
            _VMAP_SCALAR_TUNE_PARAMS,
            _simulate_param_dict_candidate_batch_arrays,
        )
        from ._signals import (
            _compute_group_rates_batch,
            _compute_metrics_batch,
            _evaluate_gate_spec,
            _evaluate_loss_spec,
            _evaluate_regularizer_spec,
            _grid_step_index,
            _objective_referenced_metrics,
            _parse_group_rate_targets_spec,
        )

        sorted_param_names = tuple(sorted(scalar_bounds.keys()))
        obj_norm = Objective(name=objective) if isinstance(objective, str) else objective
        is_default_eval = getattr(self.evaluate, "__func__", None) is _default_evaluate
        is_group_rate_obj = getattr(obj_norm, "kind", "generic") == "group_rate_targets"
        group_rate_spec = (
            _parse_group_rate_targets_spec(obj_norm)
            if (is_default_eval and is_group_rate_obj)
            else None
        )
        if group_rate_spec is not None:
            n_neurons_hint = getattr(self.params.get("emitter"), "n_neurons", None)
            if n_neurons_hint is not None:
                n_neurons_i = int(n_neurons_hint)
                if any(
                    i < 0 or i >= n_neurons_i
                    for idx_list in group_rate_spec["groups"].values()
                    for i in idx_list
                ):
                    group_rate_spec = None
        use_fast_batch_eval = is_default_eval and (
            not is_group_rate_obj or group_rate_spec is not None
        )
        all_params_eligible = (
            not param_specs
            and inner_optimizer is None
            and bool(sorted_param_names)
            and all(name in _VMAP_SCALAR_TUNE_PARAMS for name in sorted_param_names)
        )
        if all_params_eligible and use_fast_batch_eval:
            if group_rate_spec is not None:
                needed_metrics = None
                req_record_v = True
                req_record_sources = bool(simulation.record_sources)
            else:
                needed_metrics = _objective_referenced_metrics(obj_norm)
                req_record_v = "mean_V_m" in needed_metrics
                req_record_sources = False

            def _evaluate_batch_fn(candidates: list[dict[str, float]]) -> list[float]:
                if not candidates:
                    return []
                start_call = _candidate_calls[0]
                cand_sim_seeds: list[int] = []
                for offset in range(len(candidates)):
                    gen, row = divmod(start_call + offset, int(population_size))
                    cand_row = 0 if common_random_numbers else row
                    cand_sim_seeds.append(int(_candidate_sim_seed(int(seed), gen, cand_row)))
                values_b = {
                    name: [float(c[name]) for c in candidates] for name in sorted_param_names
                }
                try:
                    packed = _simulate_param_dict_candidate_batch_arrays(
                        self,
                        simulation,
                        sorted_param_names,
                        values_b,
                        cand_sim_seeds,
                        record_v=req_record_v,
                        record_sources=req_record_sources,
                    )
                except (ValueError, FloatingPointError, OverflowError):
                    candidate_batch_mode[0] = "serial_fallback_ineligible"
                    return [evaluate_fn(c) for c in candidates]
                if packed is None:
                    candidate_batch_mode[0] = "serial_fallback_ineligible"
                    return [evaluate_fn(c) for c in candidates]

                _candidate_calls[0] += len(candidates)
                _opt_sim_seeds.extend(cand_sim_seeds)
                time_ms_b, voltages_b, spikes_b, sources_b, field_b, _rt_rep = packed
                candidate_batch_mode[0] = _rt_rep.get("candidate_batch_mode", "jax_vmap")

                batched_group_results: list[tuple[Optional[float], bool]] | None = None
                batched_metrics: list[dict[str, Optional[float]]] | None = None
                if group_rate_spec is not None:
                    n_steps_b = int(spikes_b.shape[1])
                    dt_ms_b = float(simulation.dt_ms)
                    start_idx = _grid_step_index(group_rate_spec["burn_in_ms"], dt_ms_b)
                    window_end_ms = group_rate_spec["window_end_ms"]
                    end_idx = (
                        n_steps_b
                        if window_end_ms is None
                        else min(n_steps_b, _grid_step_index(window_end_ms, dt_ms_b))
                    )
                    if start_idx < 0 or start_idx >= n_steps_b or end_idx <= start_idx:
                        batched_group_results = [(None, False) for _ in range(len(candidates))]
                    else:
                        groups_map = group_rate_spec["groups"]
                        targets_map = group_rate_spec["targets_hz"]
                        weights_map = group_rate_spec["weights"]
                        eps = group_rate_spec["epsilon"]
                        has_empty_group = any(not idx_list for idx_list in groups_map.values())
                        rates_b, finite_b = _compute_group_rates_batch(
                            spikes_b,
                            dt_ms_b,
                            (start_idx, end_idx),
                            groups_map,
                            voltages_b=voltages_b,
                            sources_b=sources_b if simulation.record_sources else None,
                        )
                        batched_group_results = []
                        for idx in range(len(candidates)):
                            if not finite_b[idx]:
                                batched_group_results.append((None, False))
                                continue
                            total_loss = 0.0
                            all_pass = not has_empty_group
                            has_loss_value = True
                            for gname, idx_list in groups_map.items():
                                if not idx_list:
                                    continue
                                rate_hz = rates_b[idx].get(gname)
                                if rate_hz is None:
                                    has_loss_value = False
                                    all_pass = False
                                    break
                                target_hz = targets_map[gname]
                                raw_loss = (
                                    (rate_hz - target_hz) / max(abs(target_hz), eps)
                                ) ** 2
                                total_loss += weights_map[gname] * raw_loss
                            score_val = _finite_or_none(total_loss) if has_loss_value else None
                            if score_val is None:
                                all_pass = False
                            batched_group_results.append((score_val, all_pass))
                else:
                    assert needed_metrics is not None
                    batched_metrics = _compute_metrics_batch(
                        time_ms_b,
                        voltages_b,
                        spikes_b,
                        field_b,
                        needed_metrics,
                        no_spikes=False,
                    )

                out_scores: list[float] = []
                for idx, candidate_params in enumerate(candidates):
                    cand_warnings: list[str] = []
                    if batched_group_results is not None:
                        score_raw, gates_pass = batched_group_results[idx]
                        eval_status = "objective_evaluate_group_rate_targets_v0.0.1"
                    else:
                        assert batched_metrics is not None
                        computed_metrics = batched_metrics[idx]
                        total_loss = 0.0
                        has_loss_value = False
                        for loss_spec in getattr(obj_norm, "losses", []):
                            r = _evaluate_loss_spec(loss_spec, computed_metrics, cand_warnings, strict)
                            if r.get("weighted_value") is not None:
                                total_loss += r["weighted_value"]
                                has_loss_value = True
                        for reg_spec in getattr(obj_norm, "regularizers", []):
                            r = _evaluate_regularizer_spec(
                                reg_spec, computed_metrics, cand_warnings, strict
                            )
                            if r.get("weighted_value") is not None:
                                total_loss += r["weighted_value"]
                                has_loss_value = True
                        gates_pass = True
                        for gate_spec in getattr(obj_norm, "gates", []):
                            r = _evaluate_gate_spec(
                                gate_spec,
                                computed_metrics,
                                cand_warnings,
                                strict,
                                cfg_meta=self.cfg.metadata,
                            )
                            if not r.get("pass", True):
                                gates_pass = False
                        score_raw = _finite_or_none(total_loss) if has_loss_value else None
                        eval_status = "objective_evaluate_v0.0.5"

                    score = score_raw
                    if score is None:
                        score = 0.0 if gates_pass else float("inf")
                    score = float(score)
                    reasons: list[str] = []
                    if not gates_pass:
                        reasons.append("failed_objective_gates")
                    if not math.isfinite(score):
                        reasons.append("non_finite_loss")
                    score_status = (
                        "finite" if gates_pass and math.isfinite(score) else "positive_infinity"
                    )
                    candidate_report = {
                        "evaluation_status": eval_status,
                        "total_loss": score_raw,
                        "total_score": score_raw,
                        "all_gates_pass": gates_pass,
                        "score_status": score_status,
                        "warnings": cand_warnings,
                    }
                    rejections_map.append(reasons)
                    candidate_evaluations.append(
                        {
                            "parameters": {
                                key: float(value) for key, value in candidate_params.items()
                            },
                            "score": _finite_or_none(score),
                            "score_status": score_status,
                            "accepted": bool(gates_pass and math.isfinite(score)),
                            "rejection_reasons": reasons,
                            "objective": candidate_report,
                            "state_evidence": {},
                        }
                    )
                    out_scores.append(
                        float(score) if (gates_pass and math.isfinite(score)) else float("inf")
                    )
                return out_scores

            evaluate_batch_fn = _evaluate_batch_fn
        else:
            candidate_batch_mode[0] = "serial_fallback_ineligible"

    try:
        agsdr_result = _run_agsdr_optimization_loop(
            evaluate_fn=evaluate_fn,
            parameter_bounds=scalar_bounds,
            n_generations=int(generations),
            n_population=int(population_size),
            alpha=float(spec.alpha),
            exploration=float(spec.exploration),
            seed=int(seed),
            rejections_map=rejections_map,
            initial_parameters=theta_0,
            evaluate_batch_fn=evaluate_batch_fn,
        )

        best_parameters = agsdr_result["best_parameters"]
        best_score = agsdr_result["best_score"]
        generation_records = agsdr_result["generation_records"]
        best_evaluation = next(
            (
                item
                for item in reversed(candidate_evaluations)
                if item["parameters"]
                == {key: float(value) for key, value in best_parameters.items()}
            ),
            None,
        )

        # Apply best parameters only when AGSDR found an accepted candidate.
        # An all-rejected population has no parameter vector to apply.
        best_model = (
            _model_with_parameters(
                self,
                best_parameters,
                param_specs if param_specs else None,
            )
            if best_parameters
            else self
        )

        reeval_fields: dict[str, Any] = {}
        if common_random_numbers or reevaluate_winner:
            reeval_fields["common_random_numbers"] = bool(common_random_numbers)
        if reevaluate_winner and best_parameters and math.isfinite(best_score):
            n_re = int(reevaluate_seeds)
            opt_seed_set = frozenset(_opt_sim_seeds)
            seen_re_seeds: set[int] = set()
            reeval_seed_list: list[int] = []
            reeval_scores: list[float] = []
            re_gen = max(1_000_000, int(generations) + 1)
            while len(reeval_seed_list) < n_re:
                re_seed = int(_candidate_sim_seed(int(seed), re_gen, 0))
                re_gen += 1
                if re_seed in opt_seed_set or re_seed in seen_re_seeds:
                    continue
                seen_re_seeds.add(re_seed)
                reeval_seed_list.append(re_seed)
                re_sigs = best_model.simulate(simulation.with_seed(re_seed))
                re_diag = best_model.last_hdp_diagnostics()
                if re_diag is None:
                    re_rep = best_model.evaluate(re_sigs, objective, strict=strict)
                else:
                    re_rep = best_model.evaluate(re_sigs, objective, strict=strict, state_diagnostics=re_diag)
                re_val = re_rep.get("total_score")
                if re_val is None:
                    re_val = re_rep.get("total_loss")
                re_gates_pass = bool(re_rep.get("all_gates_pass", False))
                if re_val is None:
                    re_val = 0.0 if re_gates_pass else float("inf")
                re_val_f = float(re_val)
                if not (re_gates_pass and math.isfinite(re_val_f)):
                    re_val_f = float("inf")
                reeval_scores.append(re_val_f)
            assert set(reeval_seed_list).isdisjoint(opt_seed_set)
            failed_re = sum(1 for s in reeval_scores if not math.isfinite(s))
            all_finite_re = failed_re == 0 and bool(reeval_scores)
            mean_re = float(sum(reeval_scores) / len(reeval_scores)) if all_finite_re else float("inf")
            reeval_fields.update({
                "reevaluated_scores": [_finite_or_none(s) for s in reeval_scores],
                "reevaluated_best_score": _finite_or_none(mean_re),
                "selection_optimism_gap": _finite_or_none(mean_re - float(best_score)) if math.isfinite(mean_re) else None,
                "reevaluation_sim_count": int(n_re),
                "reevaluation_failed_count": int(failed_re),
                "reevaluation_seeds_disjoint": True,
            })
        elif reevaluate_winner:  # no finite score, so no winner to score again
            reeval_fields.update({
                "reevaluated_best_score": None,
                "selection_optimism_gap": None,
                "reevaluation_sim_count": 0,
            })

        # Build detailed report
        report = {
            **base_report,
            **reeval_fields,
            "same_model_unchanged": best_model is self,
            "tuning_status": "multiparameter_agsdr_v0.0.7",
            "acceptance_decision": "ACCEPT_CANDIDATE" if math.isfinite(best_score) else "REVISE",
            "best_parameters": best_parameters,
            "theta_best": best_parameters,
            "best_score": _finite_or_none(best_score),
            "generation_records": generation_records,
            "all_scores": agsdr_result["all_scores"],
            "n_candidates_evaluated": len(agsdr_result["all_scores"]),
            "candidate_evaluations": candidate_evaluations,
            "candidate_rejection_count": sum(
                1 for item in candidate_evaluations if item["rejection_reasons"]
            ),
            "best_evaluation": best_evaluation,
            "tuning_path": "multiparameter_black_box",
            "candidate_batch_mode": candidate_batch_mode[0],
            "warnings": [
                "blackbox_loop_is_computational_scaffold_only",
                "optimizer_selected_candidate_is_not_biological_truth",
            ],
        }

        return TuneResult(
            best_parameters=best_parameters,
            best_score=float(best_score) if math.isfinite(best_score) else float("inf"),
            history=generation_records,
            summary=json_safe(report),
            model=best_model,
        )

    except Exception as e:
        report = {
            **base_report,
            "tuning_status": "multiparameter_agsdr_error",
            "acceptance_decision": "REVISE",
            "error": str(e),
            "warnings": ["multiparameter_optimization_failed"],
        }
        return TuneResult(
            best_parameters={},
            best_score=float("inf"),
            history=[],
            summary=json_safe(report),
            model=self,
        )


def with_emitter_parameters(
    self,
    *,
    a: "float | None" = None,
    b: "float | None" = None,
    c: "float | None" = None,
    d: "float | None" = None,
    drive_scale: "float | None" = None,
    # New per-neuron overrides (v0.3.3)
    a_per_neuron: "jax.Array | None" = None,
    b_per_neuron: "jax.Array | None" = None,
    c_per_neuron: "jax.Array | None" = None,
    d_per_neuron: "jax.Array | None" = None,
    drive_per_neuron: "jax.Array | None" = None,
) -> "Model":
    """Return a new Model with Izhikevich parameter overrides.

    Supports both scalar (uniform) and per-neuron (array) overrides.
    Per-neuron arrays take priority over scalar values.
    Explicit None checks are used to handle zero-valued arrays correctly.

    Args:
        a: Scalar recovery time scale override (uniform to all neurons).
        b: Scalar voltage-sensitivity override (uniform).
        c: Scalar post-spike reset override (uniform).
        d: Scalar post-spike increment override (uniform).
        drive_scale: Multiplicative gain on native drive.
        a_per_neuron: Per-neuron recovery time scale (shape: [n_neurons]).
        b_per_neuron: Per-neuron voltage sensitivity (shape: [n_neurons]).
        c_per_neuron: Per-neuron reset voltage (shape: [n_neurons]).
        d_per_neuron: Per-neuron recovery increment (shape: [n_neurons]).
        drive_per_neuron: Per-neuron absolute drive (shape: [n_neurons]).
            Overrides both scalar drive_scale and emitter.drive.

    Returns:
        New Model; original is not mutated.
    """
    emitter = self._require_izhikevich_emitter("with_emitter_parameters")
    updates: dict[str, Any] = {}

    # a: per-neuron takes priority over scalar
    if a_per_neuron is not None:
        updates["a"] = jnp.asarray(a_per_neuron, dtype=emitter.a.dtype)
    elif a is not None:
        updates["a"] = jnp.ones_like(emitter.a) * float(a)

    # b: per-neuron takes priority over scalar
    if b_per_neuron is not None:
        updates["b"] = jnp.asarray(b_per_neuron, dtype=emitter.b.dtype)
    elif b is not None:
        updates["b"] = jnp.ones_like(emitter.b) * float(b)

    # c: per-neuron takes priority over scalar
    if c_per_neuron is not None:
        updates["c"] = jnp.asarray(c_per_neuron, dtype=emitter.c.dtype)
    elif c is not None:
        updates["c"] = jnp.ones_like(emitter.c) * float(c)

    # d: per-neuron takes priority over scalar
    if d_per_neuron is not None:
        updates["d"] = jnp.asarray(d_per_neuron, dtype=emitter.d.dtype)
    elif d is not None:
        updates["d"] = jnp.ones_like(emitter.d) * float(d)

    # drive: per-neuron absolute takes priority; scalar applies multiplicative scale
    if drive_per_neuron is not None:
        updates["drive"] = jnp.asarray(drive_per_neuron, dtype=emitter.drive.dtype)
    elif drive_scale is not None:
        updates["drive"] = emitter.drive * float(drive_scale)

    new_emitter = replace(emitter, **updates)
    if {"a", "b", "c", "d"} & set(updates):
        from .emitters import refresh_v_coefs

        new_emitter = refresh_v_coefs(new_emitter)  # P-054: the v equation follows a, b, c, d
    new_params = dict(self.params)
    new_params["emitter"] = new_emitter
    return replace(self, params=new_params)


def with_hdp_initial_state(
    self,
    *,
    H0: "jax.Array | None" = None,
    w0: "jax.Array | None" = None,
) -> "Model":
    """Return a new Model with a custom initial HDP controller state.

    Only takes effect when HDP is separately enabled via
    ``Configuration.hdp(...)`` (``RuntimeConfig.enable_hdp=True``); stored
    but inert otherwise, mirroring :meth:`with_emitter_parameters`'s
    additive-override pattern.

    Args:
        H0: Per-neuron initial H-state. Scalar HDP uses shape
            ``[n_neurons]``; vector-H uses ``[n_neurons, h_state_dim]``.
            Defaults to the HDP kernel's own equilibrium value (1.0 for
            every coordinate) when not provided.
        w0: Per-edge initial weight (shape: [n_edges], aligned to
            ``self.params["edge_list"]``). Defaults to the edge list's
            native ``weight`` when not provided.

    Returns:
        New Model; original is not mutated.
    """
    # Local import: _runtime_config_from_metadata stays in core.py (used by
    # both Model and the module-level simulate() function); deferring the
    # import here avoids a circular import with core.py's own
    # `from ._model import Model`.
    from .core import _runtime_config_from_metadata

    jdtype = _runtime_config_from_metadata(self.cfg.metadata).jnp_compute_dtype
    new_params = dict(self.params)
    if H0 is not None:
        new_params["hdp_initial_H"] = jnp.asarray(H0, dtype=jdtype)
    if w0 is not None:
        new_params["hdp_initial_w"] = jnp.asarray(w0, dtype=jdtype)
    return replace(self, params=new_params)


def with_recurrent_coupling(
    self,
    *,
    g_ei: float = 5.0,
    g_ie: float = 3.0,
    tau_syn_e_ms: float = 5.0,
    tau_syn_i_ms: float = 10.0,
) -> "Model":
    """Return a new Model with recurrent E/I coupling parameters stored.

    Stores coupling parameters in model.static["recurrent_coupling"] for
    use with simulate_dynamic_ei_coupling(). The original model is not mutated
    (frozen dataclass contract is preserved via replace()).

    Coupling is stored as metadata; it does not modify the emitter's W matrix.
    Use with simulate_dynamic_ei_coupling() to apply dynamic coupling at runtime.

    Args:
        g_ei: E→I excitatory coupling conductance (model units).
        g_ie: I→E inhibitory coupling magnitude (model units).
        tau_syn_e_ms: Excitatory synaptic time constant (ms).
        tau_syn_i_ms: Inhibitory synaptic time constant (ms).

    Returns:
        New Model with coupling parameters in static["recurrent_coupling"].
        Original model is not mutated.
    """
    coupling_params = {
        "g_ei": float(g_ei),
        "g_ie": float(g_ie),
        "tau_syn_e_ms": float(tau_syn_e_ms),
        "tau_syn_i_ms": float(tau_syn_i_ms),
        "source_calibration_status": "uncalibrated_izhikevich_native_current",
        "physical_amplitude_calibrated": False,
        "claim_level": "computational_scaffold",
    }
    return replace(self, static={**self.static, "recurrent_coupling": coupling_params})


def _model_with_scalar_parameter(model: Model, parameter: str, value: float) -> Model:
    """Return a Model copy with one safe scalar emitter parameter changed.

    Supported parameters:
    - source_scale: multiplicative gain on all source signals
    - drive_gain: multiplicative gain on all drive signals
    - synaptic_gain: multiplicative gain on all synaptic weights
    - drive_scale_a: multiplicative gain on first-half neuron drive signals
    - drive_scale_b: multiplicative gain on second-half neuron drive signals
    - gAMPA: multiplicative gain on all excitatory (positive) synaptic weights
    - Lane 8 handle paths (``edges.weight[...]``,
      ``cells.<family>.<field>[...]``, ``drive.<name>.rate``): applied via
      :func:`jaxfne._param_handles.set_parameter` (one scalar knob).
    """
    if is_handle_path(parameter):
        return set_parameter(model, parameter, value)
    emitter = model.params["emitter"]

    # source_scale/drive_gain/synaptic_gain/gAMPA are pure jnp elementwise ops --
    # `value` is passed straight into jnp.asarray without a premature float()
    # concretization, so a jax.grad tracer flows through unchanged (needed for
    # the differentiable-tune path; a bare `float(value)` here would silently
    # break jax.grad's tape exactly like the _compute_all_metrics footgun).
    # drive_scale_a/drive_scale_b remain numpy-based (data-dependent array
    # construction, not part of the differentiable-tune surface) and still
    # concretize `value` locally within that branch only.
    if parameter == "source_scale":
        if not hasattr(emitter, "source_scale"):
            raise ValueError(
                f"source_scale is unsupported for emitter {type(emitter).__name__!r}"
            )
        new_emitter = replace(
            emitter, source_scale=jnp.asarray(value, dtype=emitter.source_scale.dtype)
        )
    elif parameter == "drive_gain":
        new_emitter = replace(
            emitter, drive=emitter.drive * jnp.asarray(value, dtype=emitter.drive.dtype)
        )
    elif parameter == "synaptic_gain":
        dtype_ref = getattr(emitter, "v0", getattr(emitter, "drive", None))
        if dtype_ref is None or not hasattr(dtype_ref, "dtype"):
            raise ValueError(
                f"synaptic_gain is unsupported for emitter {type(emitter).__name__!r}"
            )
        scale = jnp.asarray(value, dtype=dtype_ref.dtype)
        if is_placeholder_dense_W(emitter.W, emitter.n_neurons) and "edge_list" in model.params:
            return _scale_edge_list_weights(model, lambda w: w * np.asarray(scale, dtype=float))
        new_emitter = replace(emitter, W=emitter.W * scale)
    elif parameter in ("drive_scale_a", "drive_scale_b"):
        import numpy as _np_dsa

        value = float(value)
        base_drive = _np_dsa.asarray(emitter.drive, dtype=float).reshape(-1)
        n_units = base_drive.shape[0]
        split = n_units // 2
        drive_scale = _np_dsa.ones(n_units, dtype=float)
        if parameter == "drive_scale_a":
            drive_scale[:split] = value
        else:
            drive_scale[split:] = value
        drive_per_neuron = base_drive * drive_scale
        new_emitter = replace(
            emitter, drive=jnp.asarray(drive_per_neuron, dtype=emitter.drive.dtype)
        )
    elif parameter == "gAMPA":
        # jnp.where (not numpy boolean-indexed assignment) -- keeps this branch
        # jax-traceable/differentiable too; bit-identical result for concrete
        # inputs (verified: scales only W > 0 entries, leaves the rest untouched).
        if is_placeholder_dense_W(emitter.W, emitter.n_neurons) and "edge_list" in model.params:
            scale = float(value)  # host-side edge list: concrete values only
            return _scale_edge_list_weights(
                model,
                lambda w: np.where(w > 0, w * scale, w),
                resolve_signed=True,
            )
        W = emitter.W
        scale_arr = jnp.asarray(value, dtype=W.dtype)
        new_W = jnp.where(W > 0, W * scale_arr, W)
        new_emitter = replace(emitter, W=new_W)
    else:
        supported = [
            "source_scale",
            "drive_gain",
            "synaptic_gain",
            "drive_scale_a",
            "drive_scale_b",
            "gAMPA",
        ]
        raise ValueError(
            f"Unsupported tunable parameter: {parameter!r}. Supported parameters: {supported}"
        )
    params = dict(model.params)
    params["emitter"] = new_emitter
    from ._model import Model  # deferred: Model is defined after this module is imported

    return Model(
        cfg=model.cfg,
        params=params,
        static=dict(model.static),
    )


def _mask_for_parameter(
    model: "Model", parameter_name: str, mask_type: str, target: str = "W"
) -> "jax.Array":
    """Return a boolean mask over the target matrix for the given mask type.

    Parameters
    ----------
    model : Model
        Model whose target matrix determines the mask shape.
    parameter_name : str
        Name of the parameter (used only for error messages).
    mask_type : str
        One of: "E_to_E", "E_to_I", "I_to_E", "excitatory_to_all", "all". The
        matrix is ``[post, pre]``: ``E_to_I`` selects rows of I targets and
        columns of E sources; ``excitatory_to_all`` selects every column whose
        source is excitatory.
    target : str
        Name of the emitter dataclass field the mask applies to (default
        "W"; e.g. "G" for the homeostatic_ei emitter's conductance matrix).

    Returns
    -------
    jax.Array
        Boolean mask of shape (n, n) where True marks entries to scale.
    """
    import numpy as _np_mask

    emitter = model.params["emitter"]
    if target == "W":
        W = _dense_recurrent_weight_host(model, target=target)
        n = emitter.n_neurons
    else:
        W = _np_mask.asarray(getattr(emitter, target), dtype=float)
        n = W.shape[0]

    if mask_type not in ("E_to_E", "E_to_I", "I_to_E", "excitatory_to_all", "all"):
        raise ValueError(
            f"Unknown mask type for parameter {parameter_name!r}: {mask_type!r}. "
            "Supported: E_to_E, E_to_I, I_to_E, excitatory_to_all, all"
        )

    if mask_type == "all":
        return jnp.ones((n, n), dtype=bool)

    # Require a non-empty cell label for every neuron across all label-based
    # masks so missing labels never silently fall into inhibitory or weight-sign
    # heuristics.
    labels = getattr(emitter, "labels", None)
    if labels is None or len(labels) < n:
        got = 0 if labels is None else len(labels)
        raise ValueError(
            f"Mask {mask_type!r} for parameter {parameter_name!r} requires a "
            f"non-empty cell label for every neuron (n={n}, got {got} labels)"
        )
    # Identify E vs I neurons consistently across E_to_E, E_to_I, I_to_E, and
    # excitatory_to_all (W[post, pre]: rows are targets, columns are sources).
    e_mask = _np_mask.zeros(n, dtype=bool)
    i_mask = _np_mask.zeros(n, dtype=bool)
    for idx in range(n):
        label = labels[idx]
        if not isinstance(label, str) or not label.strip():
            raise ValueError(
                f"Mask {mask_type!r} for parameter {parameter_name!r} requires a "
                f"non-empty cell label at neuron index {idx}; got {label!r}"
            )
        if label.startswith("E"):
            e_mask[idx] = True
        else:
            i_mask[idx] = True

    if mask_type == "excitatory_to_all":
        return jnp.asarray(_np_mask.outer(_np_mask.ones(n, dtype=bool), e_mask), dtype=bool)

    # outer(target rows, source columns)
    if mask_type == "E_to_E":
        return jnp.asarray(_np_mask.outer(e_mask, e_mask), dtype=bool)
    if mask_type == "E_to_I":
        return jnp.asarray(_np_mask.outer(i_mask, e_mask), dtype=bool)
    return jnp.asarray(_np_mask.outer(e_mask, i_mask), dtype=bool)


def _edge_parameter_mask(
    model: "Model", parameter_name: str, spec: EdgeParameterSpec
) -> np.ndarray:
    """Resolve an edge parameter declaration to an executable edge mask."""
    if "edge_list" not in model.params:
        raise ValueError(f"Edge parameter {parameter_name!r} requires a model with an EdgeList")
    edges = model.params["edge_list"]
    n_edges = int(edges.n_edges)
    mask = np.ones(n_edges, dtype=bool)
    constrained = False

    if spec.edge_indices is not None:
        constrained = True
        explicit = np.asarray(spec.edge_indices, dtype=int)
        if np.any(explicit < 0) or np.any(explicit >= n_edges):
            raise ValueError(
                f"Edge parameter {parameter_name!r} contains an out-of-range edge index"
            )
        explicit_mask = np.zeros(n_edges, dtype=bool)
        explicit_mask[explicit] = True
        mask &= explicit_mask

    table = model.neuron_table()
    if spec.pre is not None:
        constrained = True
        pre_ids = np.asarray(spec.pre.resolve(table), dtype=int)
        mask &= np.isin(np.asarray(edges.pre), pre_ids)
    if spec.post is not None:
        constrained = True
        post_ids = np.asarray(spec.post.resolve(table), dtype=int)
        mask &= np.isin(np.asarray(edges.post), post_ids)
    if spec.receptor_indices is not None:
        constrained = True
        mask &= np.isin(
            np.asarray(resolve_receptor_index(edges)),
            np.asarray(spec.receptor_indices, dtype=int),
        )

    if not constrained or not np.any(mask):
        raise ValueError(f"Edge parameter {parameter_name!r} matched no executable edges")
    return mask


def _validate_parameter_specs(
    model: "Model",
    param_specs: dict[str, Any],
    simulation: Simulation,
) -> None:
    """Reject parameter declarations that cannot affect the selected backend."""
    from ._model_simulate import resolved_recurrent_backend

    backend = resolved_recurrent_backend(model, simulation.resolved_runtime)
    edge_specs = {
        name: spec for name, spec in param_specs.items() if isinstance(spec, EdgeParameterSpec)
    }
    if edge_specs and backend != "edge_list":
        raise ValueError(
            "EdgeParameterSpec requires simulation.runtime.recurrent_backend='edge_list'"
        )
    if backend == "edge_list":
        inactive_matrix = [
            name
            for name, spec in param_specs.items()
            if isinstance(spec, MatrixParameterSpec) and spec.target == "W"
        ]
        if inactive_matrix:
            raise ValueError(
                "MatrixParameterSpec(target='W') addresses emitter.W, while the "
                "selected edge_list backend consumes edge_list.weight; use "
                f"EdgeParameterSpec for {inactive_matrix!r}"
            )

    if edge_specs:
        if "edge_list" not in model.params or model.params["edge_list"] is None:
            raise ValueError(
                f"EdgeParameterSpec requires a model with an EdgeList: {sorted(edge_specs)!r}"
            )
        seen = np.zeros(int(model.params["edge_list"].n_edges), dtype=bool)
    else:
        seen = None
    if seen is not None:
        for name, spec in edge_specs.items():
            mask = _edge_parameter_mask(model, name, spec)
            if np.any(seen & mask):
                raise ValueError(f"Edge parameter {name!r} overlaps another grouped edge parameter")
            seen |= mask


def _resolved_edge_weights_host(model: "Model") -> "np.ndarray":
    """Per-edge signed weights for selection/transforms under any storage.

    Selection masks index executable edges (``pre``/``post`` are always
    full-length), but compact ``weight_storage`` modes keep ``edges.weight``
    as a size-0 placeholder. Resolve through the canonical kernel helper so
    tune reads match executed weights exactly.
    """
    from .emitters import resolve_edge_weight

    emitter = model.params["emitter"]
    edges = model.params["edge_list"]
    return np.asarray(
        resolve_edge_weight(edges, edges.weight.dtype, presynaptic_sign=emitter.sign),
        dtype=float,
    )


def _initial_parameter_values(
    model: "Model",
    param_specs: dict[str, Any],
    scalar_bounds: dict[str, tuple[float, float]],
) -> dict[str, float]:
    """Recover theta_0 from current executable parameters where defined."""
    initial: dict[str, float] = {}
    for name, bounds in scalar_bounds.items():
        lo, hi = float(bounds[0]), float(bounds[1])
        scale = bounds[2] if len(bounds) > 2 else "linear"
        if scale == "log":
            value = math.sqrt(lo * hi)
        else:
            value = 0.5 * (lo + hi)
        spec = param_specs.get(name)
        if isinstance(spec, EdgeParameterSpec):
            mask = _edge_parameter_mask(model, name, spec)
            weights = _resolved_edge_weights_host(model)
            value = float(np.mean(np.abs(weights[mask])))
        initial[name] = float(np.clip(value, lo, hi))
    return initial


def _model_with_edge_parameter(
    model: "Model",
    parameter_name: str,
    spec: EdgeParameterSpec,
    value: float,
) -> "Model":
    """Apply one positive magnitude to the selected executable edge weights.

    Tuned magnitudes are in general not derivable from compact magnitude
    metadata (one scalar cannot hold per-class values), so the write
    materializes ``weight_storage="per_edge"``. Unrelated compact fields
    (tau/delay) are preserved untouched.
    """
    mask = _edge_parameter_mask(model, parameter_name, spec)
    edges = model.params["edge_list"]
    weights = _resolved_edge_weights_host(model)
    selected = weights[mask]
    if not np.all(np.isfinite(selected)) or np.any(selected == 0.0):
        raise ValueError(
            f"Edge parameter {parameter_name!r} requires finite nonzero signed "
            "weights to preserve edge identity"
        )
    magnitude = float(value)
    if not (math.isfinite(magnitude) and spec.bounds[0] <= magnitude <= spec.bounds[1]):
        raise ValueError(
            f"Edge parameter {parameter_name!r} value {value!r} is outside "
            f"declared bounds {spec.bounds!r}"
        )
    weights[mask] = np.sign(selected) * magnitude
    params = dict(model.params)
    params["edge_list"] = replace(
        edges,
        weight=jnp.asarray(weights, dtype=edges.weight.dtype),
        weight_storage="per_edge",
        weight_magnitude=None,
        mechanism_weight_magnitude_table=None,
    )
    from ._model import Model

    return Model(
        cfg=model.cfg,
        params=params,
        static=dict(model.static),
    )


def _model_with_matrix_parameter(
    model: "Model",
    parameter_name: str,
    spec: "MatrixParameterSpec",
    value: float,
) -> "Model":
    """Return a Model copy with a matrix parameter scaled by value.

    The value is treated as a multiplicative scale factor applied to
    the subset of W entries selected by spec.mask.  The result is then
    clipped to spec.bounds.

    Parameters
    ----------
    model : Model
        Original model (not mutated).
    parameter_name : str
        Name of the parameter (for diagnostics).
    spec : MatrixParameterSpec
        Matrix parameter specification.
    value : float
        Multiplicative scale factor (clipped to spec.bounds).

    Returns
    -------
    Model
        New model with scaled matrix entries.
    """
    import numpy as _np_matrix

    lo_raw, hi_raw = spec.bounds[0], spec.bounds[1]
    if isinstance(lo_raw, (bool, np.bool_)) or isinstance(hi_raw, (bool, np.bool_)):
        raise ValueError(
            f"Matrix parameter {parameter_name!r} bounds must be finite real numbers, "
            f"not bool; got {spec.bounds!r}"
        )
    lo, hi = float(lo_raw), float(hi_raw)
    if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
        raise ValueError(
            f"Matrix parameter {parameter_name!r} bounds must be finite with lo <= hi; "
            f"got {spec.bounds!r}"
        )
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(
            f"Matrix parameter {parameter_name!r} value must be a finite real number, "
            f"not bool; got {value!r}"
        )
    value_f = float(value)
    if not math.isfinite(value_f):
        raise ValueError(
            f"Matrix parameter {parameter_name!r} value must be finite; got {value!r}"
        )
    value = float(_np_matrix.clip(value_f, lo, hi))

    target = getattr(spec, "target", "W")
    emitter = model.params["emitter"]
    if target == "W" and is_placeholder_dense_W(emitter.W, emitter.n_neurons):
        if "edge_list" not in model.params:
            raise ValueError(
                f"Matrix parameter {parameter_name!r} targets emitter.W but the model "
                "has placeholder W and no edge_list to apply the scale to"
            )
        W = _dense_recurrent_weight_host(model, target=target)
        mask = _np_matrix.asarray(
            _mask_for_parameter(model, parameter_name, spec.mask, target), dtype=bool
        )
        edges = model.params["edge_list"]
        pre = _np_matrix.asarray(edges.pre, dtype=int)
        post = _np_matrix.asarray(edges.post, dtype=int)
        weights = _resolved_edge_weights_host(model).copy()
        edge_mask = mask[post, pre]
        weights[edge_mask] = weights[edge_mask] * value
        params = dict(model.params)
        params["edge_list"] = replace(
            edges,
            weight=jnp.asarray(weights, dtype=edges.weight.dtype),
            weight_storage="per_edge",
            weight_magnitude=None,
            mechanism_weight_magnitude_table=None,
        )
        from ._model import Model

        return Model(
        cfg=model.cfg,
        params=params,
        static=dict(model.static),
    )

    current = getattr(emitter, target)
    W = _np_matrix.asarray(current, dtype=float)
    mask = _np_matrix.asarray(
        _mask_for_parameter(model, parameter_name, spec.mask, target), dtype=bool
    )

    new_W = W.copy()
    new_W[mask] = W[mask] * value
    new_emitter = replace(emitter, **{target: jnp.asarray(new_W, dtype=current.dtype)})
    params = dict(model.params)
    params["emitter"] = new_emitter
    from ._model import Model  # deferred: Model is defined after this module is imported

    return Model(
        cfg=model.cfg,
        params=params,
        static=dict(model.static),
    )


def _model_with_parameters(
    model: "Model",
    parameters: Any,
    param_specs: Optional[Any] = None,
) -> "Model":
    """Return a Model copy with multiple emitter parameters changed.

    Dispatches each parameter to the scalar or matrix path depending on
    whether param_specs contains a :class: for that name. Lane 8 handle
    paths (``edges.weight[...]``, ``cells.<family>.<field>[...]``,
    ``drive.<name>.rate``) without a spec entry apply as scalar knobs via
    :func:`jaxfne._param_handles.set_parameter`.

    Parameters
    ----------
    model : Model
        Original model (not mutated).
    parameters : dict[str, float]
        Mapping from parameter names to float values.
    param_specs : dict[str, Any], optional
        Mapping from parameter names to spec objects (e.g. MatrixParameterSpec).
        When None, all parameters are treated as scalars.

    Returns
    -------
    Model
        New model with all parameters updated.
    """
    result = model
    for param_name, param_value in parameters.items():
        if param_specs is not None and param_name in param_specs:
            spec = param_specs[param_name]
            if isinstance(spec, EdgeParameterSpec):
                result = _model_with_edge_parameter(result, param_name, spec, float(param_value))
                continue
            if isinstance(spec, MatrixParameterSpec):
                result = _model_with_matrix_parameter(result, param_name, spec, float(param_value))
                continue
        if is_handle_path(param_name):
            # Lane 8 handles: named core-model degrees of freedom share the
            # multi-parameter call path as scalar knobs.
            result = set_parameter(result, param_name, float(param_value))
            continue
        result = _model_with_scalar_parameter(result, param_name, float(param_value))
    return result
