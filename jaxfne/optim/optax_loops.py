"""Optax-backed matrix and scalar optimization loops for :mod:`jaxfne.optim`."""

from __future__ import annotations

import math as _math
from dataclasses import replace as _replace
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np

if TYPE_CHECKING:
    from .core import OptimizerSpec


def _as_finite_real(value: Any, name: str) -> float:
    """Convert value to a finite float, rejecting booleans."""
    if (
        isinstance(value, (bool, np.bool_))
        or (isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.bool_))
        or (isinstance(value, jax.Array) and jnp.issubdtype(value.dtype, jnp.bool_))
    ):
        raise ValueError(f"{name} must be a finite real number, not bool; got {value!r}")
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite real number; got {value!r}") from exc
    if not _math.isfinite(out):
        raise ValueError(f"{name} must be finite; got {value!r}")
    return out


def _as_finite_bounds(bounds: Any, name: str = "bounds") -> tuple[float, float]:
    """Validate a (lower, upper) pair of finite non-bool reals with lower <= upper."""
    if isinstance(bounds, (str, bytes, bytearray)):
        raise ValueError(f"{name} must be a (lower, upper) pair; got {bounds!r}")
    try:
        lo_raw, hi_raw = bounds
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a (lower, upper) pair; got {bounds!r}") from exc
    lo = _as_finite_real(lo_raw, f"{name}[0]")
    hi = _as_finite_real(hi_raw, f"{name}[1]")
    if not (lo <= hi):
        raise ValueError(f"{name} must satisfy lower <= upper; got {name}={bounds!r}")
    return lo, hi


def _fallback_key(base_key: jax.Array, gen: int, row: int, inner_step: int) -> jax.Array:
    """Key of the flat-gradient fallback at one inner step (nested fold_in: no index packing)."""
    return jax.random.fold_in(
        jax.random.fold_in(jax.random.fold_in(base_key, int(gen)), int(row)), int(inner_step)
    )


def _candidate_sim_seed(seed: int, gen: int, row: int) -> int:
    """Simulation seed of one AGSDR candidate, from SeedSequence over (run seed, generation, row).

    A negative run seed is taken modulo 2**64, since SeedSequence takes only
    non-negative entropy.
    """
    entropy = [int(seed) % (1 << 64), int(gen), int(row)]
    return int(np.random.SeedSequence(entropy).generate_state(1)[0])


def _tune_matrix_agsdr_optax(
    model: Any,
    objective: Any,
    parameters: Any,
    param_specs: Any,
    scalar_bounds: Any,
    inner_optimizer: Any,
    inner_steps: int,
    inner_objective: Any,
    spec: Any,
    generations: int,
    population_size: int,
    seed: int,
    strict: bool,
    simulation: Any,
    base_report: Any,
) -> Any:
    """Two-level matrix AGSDR + optax.adam optimization (proxy-scale calibration scaffold).

    Scope: Simulated/proxy readouts for a computational optimization scaffold.
    The inner-loop surrogate gradients use differentiable sigmoid approximations and
    do NOT represent biological learning mechanisms. Final scoring uses the real
    declared objective for selection.

    OUTER LOOP: AGSDR proposes candidate scale values (one per matrix parameter).
    INNER LOOP: Adam refines each candidate on a soft-rate surrogate loss using
                jax.value_and_grad (differentiable sigmoid spike approximation).
                NOTE: Hard spike resets in simulate() create zero-gradient artifacts;
                fallback stochastic steps are injected when gradients flatten.
    FINAL SCORING: Real objective (group_rate_targets) evaluates the refined candidate.
    BEST-STATE MEMORY: Tracks best parameters and loss across all generations.

    Parameters
    ----------
    model : Model
        Starting model.
    objective : Objective
        Real scoring objective (used for final selection).
    parameters : dict
        Full parameters dict (may contain MatrixParameterSpec values).
    param_specs : dict
        Only the MatrixParameterSpec entries.
    scalar_bounds : dict
        Bounds dict for AGSDR proposal (extracted from param_specs).
    inner_optimizer : Any
        Optax optimizer instance (e.g. optax.adam(1e-2)).
    inner_steps : int
        Gradient steps per candidate in the inner loop.
    inner_objective : str or None
        Inner surrogate objective name; None = soft_rate_mse.
    spec : OptimizerSpec
        Resolved AGSDR spec (for alpha/exploration).
    generations, population_size, seed, strict, simulation : ...
        Standard AGSDR parameters.
    base_report : dict
        Pre-built base report dict for the TuneResult summary.

    Returns
    -------
    TuneResult
    """
    from .._model_evaluate import _InvalidRateWindowError
    from .core import _CANDIDATE_FAILURES, _agsdr_candidates_from_noise, require_optax

    # Guard: require Optax for inner loop
    optax = require_optax()

    try:
        from jaxfne.core import (
            TuneResult,
            MatrixParameterSpec,
            _evaluate_soft_rate_targets,
            _model_with_parameters,
        )
        from jaxfne.io import json_safe
    except ImportError:
        # Fallback: lazy import from current package context
        import importlib
        _core = importlib.import_module("jaxfne.core")
        TuneResult = _core.TuneResult
        MatrixParameterSpec = _core.MatrixParameterSpec
        _evaluate_soft_rate_targets = _core._evaluate_soft_rate_targets
        _model_with_parameters = _core._model_with_parameters
        _io = importlib.import_module("jaxfne.io")
        json_safe = _io.json_safe

    from jaxfne._model_evaluate import _soft_rate_options
    from jaxfne.emitters import is_placeholder_dense_W, resolve_edge_weight

    emitter0 = model.params["emitter"]
    if is_placeholder_dense_W(emitter0.W, emitter0.n_neurons) and "edge_list" in model.params:
        raise ValueError(
            "matrix tune with an inner optimizer refuses a placeholder emitter.W "
            "(recurrent_backend='edge_list'): the refined matrix would be reported as []"
        )
    # MatrixParameterSpec.bounds scale the masked entries of the base W, so the inner loop keeps each
    # masked entry within [lo, hi] times its base value (sign kept) and leaves unmasked entries fixed.
    from jaxfne._model_tune import _mask_for_parameter

    W0 = np.asarray(emitter0.W, dtype=float)
    w_lo = np.full(W0.shape, -np.inf)
    w_hi = np.full(W0.shape, np.inf)
    w_free = np.zeros(W0.shape, dtype=bool)
    for _name, _spec in param_specs.items():
        if not isinstance(_spec, MatrixParameterSpec):
            continue
        _target = getattr(_spec, "target", "W")
        if _target != "W":
            raise ValueError(
                f"matrix tune with an inner optimizer only supports target='W'; "
                f"parameter {_name!r} declares target={_target!r}"
            )
        _lo_s, _hi_s = _as_finite_bounds(_spec.bounds, name=f"bounds for {_name!r}")
        _mask = np.asarray(_mask_for_parameter(model, _name, _spec.mask), dtype=bool)
        _a, _b = _lo_s * W0, _hi_s * W0
        w_lo[_mask] = np.maximum(w_lo[_mask], np.minimum(_a, _b)[_mask])
        w_hi[_mask] = np.minimum(w_hi[_mask], np.maximum(_a, _b)[_mask])
        w_free |= _mask
    if (w_free & (~np.isfinite(w_lo) | ~np.isfinite(w_hi))).any():
        raise ValueError(
            "declared matrix parameter bounds yield non-finite entry limits; "
            "the refined W cannot honour them"
        )
    if (w_free & (w_lo > w_hi)).any():
        raise ValueError(
            "declared matrix parameters overlap on entries whose scale bounds have no common value; "
            "the refined W cannot honour every declared pair"
        )
    w_free_flat = jnp.asarray(w_free.reshape(-1))
    w_lo_flat = jnp.asarray(np.where(w_free, w_lo, 0.0).reshape(-1))
    w_hi_flat = jnp.asarray(np.where(w_free, w_hi, 0.0).reshape(-1))

    # Extract group rate targets for inner soft-rate surrogate
    # Try to parse groups and target rates from the objective
    groups_for_inner: dict = {}
    targets_hz_for_inner: dict = {}
    if hasattr(objective, "gates"):
        for gate_spec in objective.gates:
            if isinstance(gate_spec, dict) and "metadata" in gate_spec:
                meta = gate_spec["metadata"]
                if "groups" in meta:
                    groups_for_inner = dict(meta.get("groups", {}))
                    targets_hz_for_inner = dict(meta.get("targets_hz", {}))
                    break

    rate_options = _soft_rate_options(objective)

    def _inner_loss_fn(W_flat: jax.Array, candidate_model: Any) -> jax.Array:
        """Differentiable inner-loop loss using soft rate surrogate.

        Runs a forward pass by extracting V_m from the emitter and computing
        soft-spike approximation.  We approximate V_m by running the model
        and reading the V_m output.
        """
        # We cannot JIT over the full simulation easily, so use V_m from
        # a fast forward pass (no JIT, no spike reset in loss path).
        try:
            # 50 ms of measured time: a declared burn-in comes on top of it.
            fast_ms = rate_options.get("burn_in_ms", 0.0) + 50.0
            fast_sim = _replace(simulation, duration_ms=min(float(simulation.duration_ms), fast_ms))
            sigs = candidate_model.simulate(fast_sim)
            if groups_for_inner and targets_hz_for_inner:
                loss = _evaluate_soft_rate_targets(
                    V_m=sigs.V_m,
                    groups=groups_for_inner,
                    targets_hz=targets_hz_for_inner,
                    duration_ms=float(fast_sim.duration_ms),
                    dt_ms=float(fast_sim.dt_ms),
                    **rate_options,
                )
            else:
                # Fallback: mean V_m should be near threshold
                loss = jnp.mean(jnp.abs(sigs.V_m - (-45.0)))
        except _InvalidRateWindowError:
            raise
        except _CANDIDATE_FAILURES:
            loss = jnp.asarray(float("inf"), dtype=_wdtype_outer)
        return loss

    # AGSDR outer loop setup
    param_names = sorted(scalar_bounds.keys())
    bounds_list = [
        _as_finite_bounds(scalar_bounds[n], name=f"bounds for {n!r}")
        for n in param_names
    ]

    # v0.3.17: derive working dtype from bounds to avoid silent float32 downcast.
    _raw_outer = [b[0] for b in bounds_list] + [b[1] for b in bounds_list]
    _inf_outer = jnp.result_type(*_raw_outer) if _raw_outer else jnp.float32
    _wdtype_outer = _inf_outer if jnp.issubdtype(_inf_outer, jnp.floating) else jnp.float32

    lows = jnp.asarray([b[0] for b in bounds_list], dtype=_wdtype_outer)
    highs = jnp.asarray([b[1] for b in bounds_list], dtype=_wdtype_outer)
    if not bool(jnp.all(jnp.isfinite(lows) & jnp.isfinite(highs))):
        raise ValueError(
            f"scalar bounds overflow to non-finite values in {_wdtype_outer}; "
            "narrow the bounds or enable jax_enable_x64"
        )
    center_arr = jnp.where(lows == highs, lows, 0.5 * lows + 0.5 * highs)

    best_score = float("inf")
    best_parameters: dict = {}
    best_model = model
    generation_records = []
    all_scores = []
    fallback_counts = {
        "inner_loop_step_failed": 0,
        "candidate_refinement_failed": 0,
        "final_scoring_failed": 0,
        "matrix_extraction_failed": 0,
        "diagnostics_failed": 0,
    }

    base_key = jax.random.PRNGKey(int(seed))

    # Pre-generate noise for all generations in one vectorized JAX call
    all_noise = jax.random.normal(
        base_key,
        shape=(int(generations), int(population_size), len(param_names)),
        dtype=_wdtype_outer,
    )

    for gen in range(int(generations)):
        gen_best_score = float("inf")
        gen_best_params: dict = {}

        # Propose AGSDR candidates
        noise = all_noise[gen]
        candidate_matrix = _agsdr_candidates_from_noise(
            center_arr,
            lows,
            highs,
            float(spec.exploration),
            noise,
        )

        for row in range(int(population_size)):
            raw_values = candidate_matrix[row]
            candidate_scalars = {
                name: float(raw_values[idx])
                for idx, name in enumerate(param_names)
            }

            # Build candidate model (outer AGSDR scale)
            candidate_model = _model_with_parameters(model, candidate_scalars, param_specs)

            # INNER LOOP: Optax refinement on soft-rate surrogate (JIT lax.scan)
            if inner_steps > 0 and groups_for_inner and targets_hz_for_inner:
                try:
                    emitter = candidate_model.params["emitter"]
                    edges = candidate_model.params.get("edge_list")
                    _placeholder_w = (
                        is_placeholder_dense_W(emitter.W, emitter.n_neurons)
                        and edges is not None
                    )
                    if _placeholder_w:
                        w_dtype = edges.weight.dtype if hasattr(edges.weight, "dtype") else _wdtype_outer
                        resolved_w = resolve_edge_weight(
                            edges,
                            w_dtype,
                            presynaptic_sign=getattr(emitter, "sign", None),
                        )
                        W_init = jnp.asarray(resolved_w, dtype=w_dtype).reshape(-1)
                        w_shape = resolved_w.shape
                    else:
                        W_init = jnp.asarray(
                            emitter.W,
                            dtype=emitter.W.dtype if hasattr(emitter.W, "dtype") else _wdtype_outer,
                        ).reshape(-1)
                        w_shape = emitter.W.shape

                    opt_state = inner_optimizer.init(W_init)
                    current_W = W_init

                    def inner_loss_only(W_flat: jax.Array) -> jax.Array:
                        """Differentiable inner-loop objective over flattened weights."""
                        if _placeholder_w:
                            new_weight = W_flat.reshape(w_shape)
                            new_edges = _replace(
                                edges,
                                weight=new_weight,
                                weight_storage="per_edge",
                                weight_magnitude=None,
                                mechanism_weight_magnitude_table=None,
                            )
                            new_params = dict(candidate_model.params)
                            new_params["edge_list"] = new_edges
                        else:
                            new_W = W_flat.reshape(w_shape)
                            new_emitter = _replace(emitter, W=new_W)
                            new_params = dict(candidate_model.params)
                            new_params["emitter"] = new_emitter
                        updated_model = _replace(candidate_model, params=new_params)
                        return _inner_loss_fn(W_flat, updated_model)

                    val_and_grad = jax.value_and_grad(inner_loss_only)
                    fallback_keys = jnp.stack(
                        [_fallback_key(base_key, gen, row, s) for s in range(int(inner_steps))]
                    )
                    w_lo_cast = w_lo_flat.astype(current_W.dtype)
                    w_hi_cast = w_hi_flat.astype(current_W.dtype)

                    @jax.jit
                    def _run_inner_scan(
                        init_W: jax.Array,
                        init_opt_state: Any,
                        keys: jax.Array,
                    ) -> tuple[jax.Array, Any, jax.Array]:
                        def _inner_body(
                            carry: tuple[jax.Array, Any, jax.Array],
                            key_fallback: jax.Array,
                        ) -> tuple[tuple[jax.Array, Any, jax.Array], None]:
                            w_cur, opt_s, fb_count = carry
                            loss_val, grads = val_and_grad(w_cur)

                            # GRADIENT FLATLINE HARDENING: Detect and mitigate zero-gradient artifacts
                            # from hard spike resets that block differentiable path.
                            grads_flat = jnp.ravel(grads)
                            is_invalid = (~jnp.isfinite(loss_val)) | (
                                ~jnp.all(jnp.isfinite(grads_flat))
                            )
                            is_flatline = (~is_invalid) & jnp.all(jnp.abs(grads_flat) < 1e-7)

                            # Adaptive fallback: inject stochastic step when gradient is flat;
                            # zero gradients on invalid steps so NaN/Inf never enters opt_state.
                            fallback_grads = jax.tree_util.tree_map(
                                lambda g: jnp.where(
                                    is_invalid,
                                    jnp.zeros_like(g),
                                    jnp.where(
                                        is_flatline,
                                        jax.random.uniform(
                                            key_fallback, g.shape, minval=-0.01, maxval=0.01, dtype=g.dtype
                                        ),
                                        g,
                                    ),
                                ) if hasattr(g, "shape") else g,
                                grads,
                            )

                            updates, opt_s_cand = inner_optimizer.update(
                                fallback_grads, opt_s, params=w_cur
                            )
                            w_cand = optax.apply_updates(w_cur, updates)
                            # Masked entries stay within their declared scale of the base W;
                            # unmasked entries keep the candidate's value.
                            w_cand = jnp.where(
                                w_free_flat,
                                jnp.clip(w_cand, w_lo_cast, w_hi_cast),
                                W_init,
                            )
                            w_next = jnp.where(is_invalid, w_cur, w_cand)
                            opt_s_next = jax.tree_util.tree_map(
                                lambda c, o: jnp.where(is_invalid, o, c)
                                if hasattr(c, "shape") and hasattr(o, "shape")
                                else o,
                                opt_s_cand,
                                opt_s,
                            )
                            fb_count_next = fb_count + jnp.where(is_invalid, 1, 0).astype(jnp.int32)
                            return (w_next, opt_s_next, fb_count_next), None

                        (w_final, opt_s_final, fb_count), _ = jax.lax.scan(
                            _inner_body,
                            (init_W, init_opt_state, jnp.asarray(0, dtype=jnp.int32)),
                            keys,
                        )
                        return w_final, opt_s_final, fb_count

                    try:
                        current_W, opt_state, inner_failed_count = _run_inner_scan(
                            current_W, opt_state, fallback_keys
                        )
                        fallback_counts["inner_loop_step_failed"] += int(inner_failed_count)
                    except _InvalidRateWindowError:
                        raise
                    except _CANDIDATE_FAILURES:
                        fallback_counts["inner_loop_step_failed"] += 1

                    # Apply refined weights without restoring permanent dense W storage.
                    refined = current_W.reshape(w_shape)
                    if _placeholder_w:
                        new_params = dict(candidate_model.params)
                        new_params["edge_list"] = _replace(
                            edges,
                            weight=refined,
                            weight_storage="per_edge",
                            weight_magnitude=None,
                            mechanism_weight_magnitude_table=None,
                        )
                        candidate_model = _replace(candidate_model, params=new_params)
                    else:
                        new_emitter = _replace(emitter, W=refined)
                        new_params = dict(candidate_model.params)
                        new_params["emitter"] = new_emitter
                        candidate_model = _replace(candidate_model, params=new_params)
                except _InvalidRateWindowError:
                    raise
                except _CANDIDATE_FAILURES:
                    fallback_counts["candidate_refinement_failed"] += 1  # Fall back to unrefined AGSDR candidate

            # FINAL SCORING: real objective
            try:
                candidate_signals = candidate_model.simulate(
                    simulation.with_seed(_candidate_sim_seed(seed, gen, row))
                )
                candidate_report = candidate_model.evaluate(candidate_signals, objective, strict=strict)
                score = candidate_report.get("total_loss")
                gates_pass = bool(candidate_report.get("all_gates_pass", False))
                if score is None:
                    score = 0.0 if gates_pass else float("inf")
                score = float(score)
            except _CANDIDATE_FAILURES:
                fallback_counts["final_scoring_failed"] += 1
                score = float("inf")

            all_scores.append(score)

            if score < gen_best_score:
                gen_best_score = score
                gen_best_params = dict(candidate_scalars)

            if score < best_score:
                best_score = score
                # Preserve both scalar proposal values AND matrix parameters
                best_parameters = dict(candidate_scalars)
                # Extract tuned matrices from the refined model for ALL matrix parameters
                for matrix_name in param_specs:
                    param_spec = param_specs[matrix_name]
                    if isinstance(param_spec, MatrixParameterSpec):
                        try:
                            target_attr = getattr(param_spec, "target", "W")
                            tuned_W = np.asarray(getattr(candidate_model.params["emitter"], target_attr))
                            # Convert to JSON-safe nested list
                            best_parameters[matrix_name] = tuned_W.tolist()
                        except (KeyError, AttributeError):
                            # No dense emitter matrix (edge-list placeholder): keep scalar as placeholder
                            fallback_counts["matrix_extraction_failed"] += 1
                best_model = candidate_model

        # Delta-rule center update
        if gen_best_params:
            gen_best_arr = jnp.asarray(
                [gen_best_params[n] for n in param_names],
                dtype=_wdtype_outer,
            )
            center_arr = jnp.clip(
                center_arr + float(spec.alpha) * (gen_best_arr - center_arr),
                lows,
                highs,
            )

        generation_records.append({
            "generation": int(gen),
            "generation_best_score": gen_best_score if _math.isfinite(gen_best_score) else None,
            "generation_best_parameters": dict(gen_best_params),
            "best_score": best_score if _math.isfinite(best_score) else None,
            "best_parameters": dict(best_parameters),
        })

    inner_meta = "optax_optimizer_object_not_serialized" if inner_optimizer is not None else None

    # Build matrix parameters metadata (compact, no huge arrays in summary)
    matrix_parameters_meta = {}
    for matrix_name in param_specs:
        param_spec = param_specs[matrix_name]
        if isinstance(param_spec, MatrixParameterSpec) and matrix_name in best_parameters:
            try:
                W_values = best_parameters[matrix_name]
                W_array = np.asarray(W_values)
                all_finite = bool(np.isfinite(W_array).all())
                has_finite_values = W_array.size > 0 and all_finite
                matrix_parameters_meta[matrix_name] = {
                    "shape": list(W_array.shape),
                    "mask": param_specs[matrix_name].mask,
                    "bounds": list(param_specs[matrix_name].bounds),
                    "finite": all_finite,
                    "min": float(np.min(W_array)) if has_finite_values else None,
                    "max": float(np.max(W_array)) if has_finite_values else None,
                    "mean": float(np.mean(W_array)) if has_finite_values else None,
                    "nonzero": int(np.count_nonzero(W_array)),
                }
            except (AttributeError, KeyError, TypeError, ValueError):
                fallback_counts["diagnostics_failed"] += 1

    _fallback_warnings = [
        f"{count}x {name} (silently degraded to a fallback path, not a raised error)"
        for name, count in fallback_counts.items() if count > 0
    ]

    report = {
        **base_report,
        "same_model_unchanged": False,
        "tuning_status": "matrix_agsdr_optax_v0.0.1",
        "acceptance_decision": "ACCEPT_CANDIDATE" if _math.isfinite(best_score) else "REVISE",
        "best_score": best_score if _math.isfinite(best_score) else None,
        "generation_records": generation_records,
        "all_scores": all_scores,
        "n_candidates_evaluated": len(all_scores),
        "tuning_path": "matrix_two_level_agsdr_adam",
        "inner_optimizer": inner_meta,
        "inner_steps": int(inner_steps),
        "matrix_parameters": matrix_parameters_meta,
        "fallback_counts": dict(fallback_counts),
        "warnings": [
            "two_level_agsdr_adam_is_computational_scaffold_only",
            "inner_soft_rate_surrogate_is_not_biological_truth",
            *_fallback_warnings,
        ],
    }

    return TuneResult(
        best_parameters=best_parameters,
        best_score=float(best_score) if _math.isfinite(best_score) else float("inf"),
        history=generation_records,
        summary=json_safe(report),
        model=best_model,
    )


_SOURCE_SCALE_LINEAR_METRICS = frozenset({"source_proxy_abs_mean"})


def _tune_learning_rate(spec: OptimizerSpec) -> float:
    """Optax step size for a tune loop: the declared learning_rate, else 1e-2.

    Only None takes the default; 0.0 is a declared value. Zero is refused: a
    zero step returns the initial value as tuned, and a negative step ascends
    the loss.
    """
    if spec.learning_rate is None:
        return 1e-2
    lr = float(spec.learning_rate)
    if not _math.isfinite(lr) or lr <= 0.0:
        raise ValueError(
            f"learning_rate must be finite and > 0; got {spec.learning_rate!r}: a zero step "
            "returns the initial value as tuned and a negative step ascends the loss"
        )
    return lr


def _resolve_optax_tx(spec: OptimizerSpec) -> Any:
    """Resolve an OptimizerSpec to an Optax GradientTransformation."""
    from .core import _reject_unwired_agsdr_transform, require_optax

    optax = require_optax()
    tx = getattr(spec, "optax_transform", None)
    if tx is not None:
        _reject_unwired_agsdr_transform(tx)
        return tx
    lr = _tune_learning_rate(spec)
    if spec.optimizer == "optax_adam":
        return optax.adam(lr)
    if spec.optimizer == "optax_adamw":
        wd_raw = (spec.metadata or {}).get("weight_decay", 1e-4)
        wd = _as_finite_real(wd_raw, "weight_decay")
        if wd < 0.0:
            raise ValueError(f"weight_decay must be finite and >= 0; got {wd_raw!r}")
        return optax.adamw(lr, weight_decay=wd)
    return optax.sgd(lr)


def _tune_source_scale_optax(
    model: Any,
    simulation: Any,
    objective: Any,
    spec: Any,
    bounds: tuple,
    n_steps: int,
    seed: int,
    base_report: dict,
) -> Any:
    """Real jax.grad-based tuning loop for the single-scalar source_scale
    parameter (proxy-scale calibration scaffold).

    Scope: source_proxy = source_scale * (current_native + GAIN * spikes) is a
    linear post-processing rescale of already-simulated, frozen arrays -- it
    never crosses the spike/reset boundary, so this loop is genuinely
    differentiable end to end without any surrogate gradient. This is
    deliberately narrower than a general differentiable-tune path: only a
    single loss on a metric that is linear in source_scale (currently just
    source_proxy_abs_mean) is supported. Anything else falls back to the
    existing metadata-only guard in Model.tune() -- this function must only
    be called when that narrow condition is already confirmed by the caller.
    """
    from .core import require_optax

    if int(seed) not in (0, int(simulation.seed)):
        raise ValueError(
            f"source_scale gradient loop reads no seed of its own: seed={seed!r} applies only to the "
            f"default simulation, and this simulation has seed={int(simulation.seed)!r}. Pass seed=0, "
            "or build the simulation with that seed"
        )
    base_report = {**base_report, "seed": int(simulation.seed)}

    optax = require_optax()

    from jaxfne.core import TuneResult, json_safe, _model_with_scalar_parameter

    lo_f, hi_f = _as_finite_bounds(bounds, name="bounds")
    loss_spec = objective.losses[0]
    target = _as_finite_real(loss_spec["target"], "target")
    weight_raw = loss_spec.get("weight", 1.0)
    weight = _as_finite_real(weight_raw, "weight")
    if weight < 0.0:
        raise ValueError(f"weight must be finite and >= 0; got {weight_raw!r}")

    signals = model.simulate(simulation)
    if signals.field is None or signals.field.source_proxy is None:
        report = {
            **base_report,
            "tuning_status": "differentiable_source_scale_unavailable",
            "acceptance_decision": "REVISE",
            "warnings": ["no_field_output_to_differentiate_through"],
        }
        return TuneResult(best_parameters={}, best_score=float("inf"), history=[], summary=json_safe(report), model=model)

    old_scale = float(jnp.asarray(model.params["emitter"].source_scale))
    if not _math.isfinite(old_scale) or old_scale == 0.0:
        warning = (
            "source_scale_zero_cannot_recover_raw_proxy"
            if old_scale == 0.0
            else "source_scale_nonfinite_cannot_recover_raw_proxy"
        )
        report = {
            **base_report,
            "tuning_status": "differentiable_source_scale_unavailable",
            "acceptance_decision": "REVISE",
            "warnings": [warning],
        }
        return TuneResult(best_parameters={}, best_score=float("inf"), history=[], summary=json_safe(report), model=model)

    raw = jax.lax.stop_gradient(signals.field.source_proxy) / old_scale

    def loss_fn(scale: jax.Array) -> jax.Array:
        proxy = scale * raw
        value = jnp.mean(jnp.abs(proxy))
        return weight * (value - target) ** 2

    lo = jnp.asarray(lo_f, dtype=raw.dtype)
    hi = jnp.asarray(hi_f, dtype=raw.dtype)
    scale = jnp.clip(jnp.asarray(old_scale, dtype=raw.dtype), lo, hi)
    tx = _resolve_optax_tx(spec)
    opt_state = tx.init(scale)

    n_steps_int = int(n_steps)
    val_and_grad = jax.value_and_grad(loss_fn)

    @jax.jit
    def _run_scan(
        init_scale: jax.Array,
        init_opt_state: Any,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        init_loss = loss_fn(init_scale)
        init_best_l = jnp.where(
            jnp.isfinite(init_loss),
            init_loss,
            jnp.asarray(jnp.inf, dtype=init_loss.dtype),
        )

        def _body(carry: Any, _: Any) -> tuple[Any, tuple[jax.Array, jax.Array, jax.Array]]:
            scale_cur, opt_state_cur, best_s, best_l = carry
            loss_val, grad = val_and_grad(scale_cur)
            valid = jnp.isfinite(grad)
            safe_grad = jnp.where(valid, grad, jnp.zeros_like(grad))
            updates, opt_state_cand = tx.update(safe_grad, opt_state_cur, params=scale_cur)
            scale_cand = jnp.clip(optax.apply_updates(scale_cur, updates), lo, hi)
            scale_next = jnp.where(valid, scale_cand, scale_cur)
            opt_state_next = jax.tree_util.tree_map(
                lambda c, o: jnp.where(valid, c, o)
                if hasattr(c, "shape") and hasattr(o, "shape")
                else o,
                opt_state_cand,
                opt_state_cur,
            )
            improved = jnp.isfinite(loss_val) & (loss_val < best_l)
            best_l_next = jnp.where(improved, loss_val, best_l)
            best_s_next = jnp.where(improved, scale_cur, best_s)
            return (scale_next, opt_state_next, best_s_next, best_l_next), (scale_cur, loss_val, grad)

        (final_scale, _, best_s, best_l), (scales_h, losses_h, grads_h) = jax.lax.scan(
            _body,
            (init_scale, init_opt_state, init_scale, init_best_l),
            xs=None,
            length=n_steps_int,
        )
        final_loss = loss_fn(final_scale)
        improved_final = jnp.isfinite(final_loss) & (final_loss < best_l)
        best_l = jnp.where(improved_final, final_loss, best_l)
        best_s = jnp.where(improved_final, final_scale, best_s)
        return best_s, best_l, scales_h, losses_h, grads_h

    best_s_arr, best_l_arr, scales_h, losses_h, grads_h = _run_scan(scale, opt_state)
    best_scale = float(best_s_arr)
    best_loss = float(best_l_arr)
    scales_np = np.asarray(scales_h)
    losses_np = np.asarray(losses_h)
    grads_np = np.asarray(grads_h)
    history = [
        {
            "step": step,
            "source_scale": float(scales_np[step]),
            "loss": _math.nan if not _math.isfinite(float(losses_np[step])) else float(losses_np[step]),
            "gradient": float(grads_np[step]),
        }
        for step in range(n_steps_int)
    ]

    best_model = _model_with_scalar_parameter(model, "source_scale", best_scale)

    report = {
        **base_report,
        "same_model_unchanged": False,
        "tuning_status": "differentiable_source_scale_loop_v0.1",
        "acceptance_decision": "ACCEPT_CANDIDATE" if _math.isfinite(best_loss) else "REVISE",
        "best_parameter_value": best_scale,
        "best_score": best_loss if _math.isfinite(best_loss) else None,
        "tuning_path": "scalar_differentiable_postprocessing_only",
        "gradient_history": history,
        "warnings": [
            "differentiable_source_scale_is_computational_scaffold_only",
            "gradient_flows_only_through_the_linear_postprocessing_rescale_not_the_spiking_dynamics",
        ],
    }

    return TuneResult(
        best_parameters={"source_scale": best_scale},
        best_score=best_loss,
        history=history,
        summary=json_safe(report),
        model=best_model,
    )


_SCALAR_SOFT_RATE_PARAMETERS = frozenset({"drive_gain", "synaptic_gain", "gAMPA"})


def _run_optax_clipped_loop(
    *,
    loss_fn: Any,
    init_theta: jax.Array,
    lo: Any,
    hi: Any,
    tx: Any,
    n_steps: int,
    scalar: bool = False,
) -> tuple[Any, float, list[dict[str, Any]], int]:
    """Shared clipped Optax value_and_grad loop for scalar and handle soft-rate tuning."""
    from .._model_evaluate import _InvalidRateWindowError
    from .core import _CANDIDATE_FAILURES, require_optax

    optax = require_optax()
    theta = init_theta
    opt_state = tx.init(theta)
    n_steps_int = int(n_steps)
    lo_arr = jnp.asarray(lo, dtype=theta.dtype)
    hi_arr = jnp.asarray(hi, dtype=theta.dtype)
    val_and_grad = jax.value_and_grad(loss_fn)

    @jax.jit
    def _run_scan(
        init_t: jax.Array,
        init_opt_state: Any,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        init_loss = jnp.asarray(loss_fn(init_t), dtype=init_t.dtype)
        init_best_l = jnp.where(
            jnp.isfinite(init_loss),
            init_loss,
            jnp.asarray(jnp.inf, dtype=init_loss.dtype),
        )

        def _body(carry: Any, _: Any) -> tuple[Any, tuple[jax.Array, jax.Array, jax.Array]]:
            theta_cur, opt_state_cur, best_t, best_l, fb_count = carry
            loss_val, grad = val_and_grad(theta_cur)
            loss_val = jnp.asarray(loss_val, dtype=theta_cur.dtype)
            if scalar:
                grad_in = jnp.asarray(grad, dtype=theta_cur.dtype)
                grad_norm = grad_in
            else:
                grad_in = jnp.asarray(grad, dtype=theta_cur.dtype)
                grad_norm = jnp.sum(jnp.abs(grad_in))
            valid = (grad_norm != 0) & jnp.isfinite(grad_norm) & jnp.all(jnp.isfinite(grad_in))
            safe_grad = jnp.where(valid, grad_in, jnp.zeros_like(grad_in))
            fb_count_next = fb_count + jnp.where(valid, 0, 1).astype(jnp.int32)
            updates, opt_state_cand = tx.update(safe_grad, opt_state_cur, params=theta_cur)
            theta_cand = jnp.clip(optax.apply_updates(theta_cur, updates), lo_arr, hi_arr)
            theta_next = jax.tree_util.tree_map(
                lambda c, o: jnp.where(valid, c, o), theta_cand, theta_cur
            )
            opt_state_next = jax.tree_util.tree_map(
                lambda c, o: jnp.where(valid, c, o)
                if hasattr(c, "shape") and hasattr(o, "shape")
                else o,
                opt_state_cand,
                opt_state_cur,
            )
            improved = jnp.isfinite(loss_val) & (loss_val < best_l)
            best_l_next = jnp.where(improved, loss_val, best_l)
            best_t_next = jnp.where(improved, theta_cur, best_t)
            return (
                (theta_next, opt_state_next, best_t_next, best_l_next, fb_count_next),
                (theta_cur, loss_val, grad_norm),
            )

        (final_theta, _, best_t, best_l, fb_count), (thetas_h, losses_h, gnorms_h) = jax.lax.scan(
            _body,
            (init_t, init_opt_state, init_t, init_best_l, jnp.asarray(0, dtype=jnp.int32)),
            xs=None,
            length=n_steps_int,
        )
        final_loss = jnp.asarray(loss_fn(final_theta), dtype=final_theta.dtype)
        improved_final = jnp.isfinite(final_loss) & (final_loss < best_l)
        best_l = jnp.where(improved_final, final_loss, best_l)
        best_t = jnp.where(improved_final, final_theta, best_t)
        return best_t, best_l, fb_count, thetas_h, losses_h, gnorms_h

    try:
        best_t_arr, best_l_arr, fb_arr, thetas_h, losses_h, gnorms_h = _run_scan(theta, opt_state)
        best_theta: Any = (
            float(best_t_arr)
            if scalar
            else [float(v) for v in np.asarray(best_t_arr).reshape(-1)]
        )
        best_loss = float(best_l_arr)
        fallback_count = int(fb_arr)
        thetas_np = np.asarray(thetas_h)
        losses_np = np.asarray(losses_h)
        gnorms_np = np.asarray(gnorms_h)
        history: list[dict[str, Any]] = [
            {
                "step": step,
                "theta": (
                    float(thetas_np[step])
                    if scalar
                    else [float(v) for v in thetas_np[step].reshape(-1)]
                ),
                "loss": float(losses_np[step]),
                "grad_norm": float(gnorms_np[step]),
            }
            for step in range(n_steps_int)
        ]
        return best_theta, best_loss, history, fallback_count
    except _InvalidRateWindowError:
        raise
    except (
        TypeError,
        jax.errors.JAXTypeError,
        jax.errors.ConcretizationTypeError,
        jax.errors.TracerArrayConversionError,
        *_CANDIDATE_FAILURES,
    ):
        pass

    # Eager fallback path for non-traceable loss_fn or runtime candidate failures.
    history = []
    best_theta = float(theta) if scalar else [float(v) for v in np.asarray(theta).reshape(-1)]
    try:
        init_loss_f = float(loss_fn(theta))
    except _InvalidRateWindowError:
        raise
    except _CANDIDATE_FAILURES:
        init_loss_f = _math.inf
    best_loss = init_loss_f if _math.isfinite(init_loss_f) else _math.inf
    fallback_count = 0
    for step in range(n_steps_int):
        theta_cur = theta
        try:
            loss_val, grad = val_and_grad(theta_cur)
            loss_val_f = float(loss_val)
            if scalar:
                grad_val: Any = float(grad)
                grad_norm = grad_val
            else:
                grad_val = jnp.asarray(grad, dtype=theta_cur.dtype)
                grad_norm = float(jnp.sum(jnp.abs(grad_val)))
        except _InvalidRateWindowError:
            raise
        except _CANDIDATE_FAILURES:
            fallback_count += 1
            loss_val_f = float("nan")
            grad_val = None if not scalar else 0.0
            grad_norm = 0.0
        else:
            if grad_val is None or grad_norm == 0.0 or not _math.isfinite(grad_norm):
                fallback_count += 1
            else:
                grad_in = jnp.asarray(grad_val, dtype=theta_cur.dtype) if scalar else grad_val
                updates, opt_state = tx.update(grad_in, opt_state, params=theta_cur)
                theta = optax.apply_updates(theta_cur, updates)
                theta = jnp.clip(theta, lo_arr, hi_arr)
        if _math.isfinite(loss_val_f) and loss_val_f < best_loss:
            best_loss = loss_val_f
            best_theta = (
                float(theta_cur)
                if scalar
                else [float(v) for v in jnp.asarray(theta_cur).reshape(-1)]
            )
        history.append(
            {
                "step": step,
                "theta": float(theta_cur) if scalar else [float(v) for v in jnp.asarray(theta_cur).reshape(-1)],
                "loss": loss_val_f,
                "grad_norm": float(grad_norm),
            }
        )
    try:
        final_loss = float(loss_fn(theta))
        if _math.isfinite(final_loss) and final_loss < best_loss:
            best_loss = final_loss
            best_theta = (
                float(theta)
                if scalar
                else [float(v) for v in jnp.asarray(theta).reshape(-1)]
            )
    except _InvalidRateWindowError:
        raise
    except _CANDIDATE_FAILURES:
        pass
    return best_theta, best_loss, history, fallback_count


def _tune_scalar_soft_rate_optax(
    model: Any,
    simulation: Any,
    objective: Any,
    spec: Any,
    parameter: str,
    bounds: tuple,
    n_steps: int,
    seed: int,
    base_report: dict,
) -> Any:
    """Real jax.grad-based tuning loop for a scalar emitter parameter that
    DOES cross the spike/reset boundary (drive_gain, synaptic_gain, gAMPA),
    unlike _tune_source_scale_optax's pure post-processing case.

    Scope: JAX already differentiates through Model.simulate()'s hard
    jnp.where-based spike-reset dynamics without any custom surrogate
    gradient on the kernel itself (verified empirically: a real nonzero
    gradient flows end-to-end for drive_gain/synaptic_gain/gAMPA). The
    "surrogate" needed is only at the LOSS level -- comparing a continuous
    proxy (V_m via a sigmoid soft-spike approximation, _evaluate_soft_rate_targets,
    already used and tested in _tune_matrix_agsdr_optax's inner loop) rather
    than the discrete spike count, which is what makes the loss landscape
    smooth enough for gradient descent to be useful. No change to
    jaxfne/emitters.py's step kernels was needed or made.

    Only supports a jtfne.rate_targets(...)-built Objective (kind
    "group_rate_targets", groups/targets_hz in objective.gates[0].metadata) --
    anything else falls back to the existing metadata-only stub in Model.tune().
    """
    from .core import require_optax

    if int(seed) not in (0, int(simulation.seed)):
        raise ValueError(
            f"scalar soft-rate gradient loop reads no seed of its own: seed={seed!r} applies only to the "
            f"default simulation, and this simulation has seed={int(simulation.seed)!r}. Pass seed=0, "
            "or build the simulation with that seed"
        )
    base_report = {**base_report, "seed": int(simulation.seed)}

    require_optax()

    from jaxfne.core import TuneResult, json_safe, _model_with_scalar_parameter, _evaluate_soft_rate_targets
    from jaxfne._model_evaluate import _soft_rate_options

    # Edge-list-authoritative models (placeholder emitter.W, topology in
    # params["edge_list"]) scale through host-side numpy in
    # _model_with_scalar_parameter's synaptic_gain/gAMPA branches, which is
    # concrete-only: under jax.value_and_grad it raises a raw
    # ConcretizationTypeError. Refuse explicitly before the gradient loop.
    if parameter in ("synaptic_gain", "gAMPA"):
        from jaxfne.emitters import is_placeholder_dense_W

        emitter = model.params["emitter"]
        if is_placeholder_dense_W(emitter.W, emitter.n_neurons) and "edge_list" in model.params:
            raise ValueError(
                f"Differentiable tuning of {parameter!r} is not supported for "
                "edge_list-authoritative models (placeholder emitter.W): the "
                "edge_list scaling path is concrete-only; use the black-box "
                "tune path instead"
            )

    groups: dict = {}
    targets_hz: dict = {}
    for gate_spec in getattr(objective, "gates", []):
        meta = gate_spec.get("metadata", {}) if isinstance(gate_spec, dict) else {}
        if "groups" in meta and "targets_hz" in meta:
            groups = dict(meta["groups"])
            targets_hz = {k: float(v) for k, v in meta["targets_hz"].items()}
            break

    if not groups or not targets_hz:
        report = {
            **base_report,
            "tuning_status": "differentiable_scalar_soft_rate_unavailable",
            "acceptance_decision": "REVISE",
            "warnings": ["objective_is_not_a_rate_targets_style_group_rate_targets_spec"],
        }
        return TuneResult(best_parameters={}, best_score=float("inf"), history=[], summary=json_safe(report), model=model)

    rate_options = _soft_rate_options(objective)

    def loss_fn(value: jax.Array) -> jax.Array:
        candidate = _model_with_scalar_parameter(model, parameter, value)
        signals = candidate.simulate(simulation)
        return _evaluate_soft_rate_targets(
            V_m=signals.V_m,
            groups=groups,
            targets_hz=targets_hz,
            duration_ms=float(simulation.duration_ms),
            dt_ms=float(simulation.dt_ms),
            **rate_options,
        )

    lo, hi = _as_finite_bounds(bounds, name="bounds")
    # The start is 1.0 clipped to the declared bounds (it is returned when no step improves).
    init_value = min(max(1.0, lo), hi)
    value = jnp.asarray(init_value, dtype=jnp.float32)
    tx = _resolve_optax_tx(spec)
    best_value, best_loss, raw_history, fallback_count = _run_optax_clipped_loop(
        loss_fn=loss_fn,
        init_theta=value,
        lo=lo,
        hi=hi,
        tx=tx,
        n_steps=int(n_steps),
        scalar=True,
    )
    history = [
        {
            "step": item["step"],
            "value": item["theta"],
            "loss": item["loss"],
            "gradient": item["grad_norm"],
        }
        for item in raw_history
    ]

    best_model = _model_with_scalar_parameter(model, parameter, best_value)

    report = {
        **base_report,
        "same_model_unchanged": False,
        "tuning_status": "differentiable_scalar_soft_rate_loop_v0.1",
        "acceptance_decision": "ACCEPT_CANDIDATE" if _math.isfinite(best_loss) else "REVISE",
        "best_parameter_value": best_value,
        "best_score": best_loss if _math.isfinite(best_loss) else None,
        "tuning_path": "scalar_differentiable_soft_rate_surrogate",
        "gradient_history": history,
        "fallback_step_count": fallback_count,
        "warnings": [
            "differentiable_scalar_soft_rate_is_computational_scaffold_only",
            "loss_uses_a_soft_rate_surrogate_from_V_m_not_the_real_declared_objective_metric",
            "inner_soft_rate_surrogate_is_not_biological_truth",
        ],
    }

    return TuneResult(
        best_parameters={parameter: best_value},
        best_score=best_loss if _math.isfinite(best_loss) else float("inf"),
        history=history,
        summary=json_safe(report),
        model=best_model,
    )
