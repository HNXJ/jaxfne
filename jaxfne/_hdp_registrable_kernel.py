"""Registered-rule HDP edge-list kernel (zero-delay + finite-delay paths).

23-DELAY-01 owns the finite-delay path: per-edge ``delay_steps`` select a
Protocol D spike ring ``delay_state`` (``(D_max+1, N)``), and registered
rules observe delayed arrivals as per-edge ``pre_sp`` so the qualified
chain holds::

    event_{t-d} -> H_t -> P -> Theta_t -> I_t

Zero-delay behavior is unchanged and bit-exact with HDP-01 qualification.
No history compaction is claimed here: the dense ring matches the legacy
HDP delayed kernel's layout so chunked continuation stays bit-exact.
"""

from __future__ import annotations

from typing import Any, Mapping

import jax
import jax.numpy as jnp
import numpy as np

from .emitters import (
    EdgeList,
    IzhikevichParams,
    _delayed_presynaptic_spikes,
    _dtype_from_policy,
    _edge_delays_any_positive,
    _edge_max_delay_steps,
    _izhikevich_dv_du,
    _noise_coef,
    _rbd_continuation_step_offset_array,
    _rbd_delay_state_from_init,
    _segment_sum,
    _source_proxy_from_components,
    _v_coefs,
    _validate_delayed_init_state,
    _validate_edge_delays_nonnegative_eager,
    _validate_recording_budget,
    _scan_hw_strided,
    resolve_edge_delay_steps,
    resolve_edge_tau_ms,
    resolve_receptor_index,
)
from .emitters import _excitatory_edges, _resolved_edge_weight
from ._noise_blocks import as_noise_input
from .hdp_rule import (
    HDPRuleContext,
    check_hdp_rule_params,
    expected_aux_shape,
    get_hdp_rule,
)


def simulate_edge_recurrent_izhikevich_hdp_registered(
    params: IzhikevichParams,
    edges: EdgeList,
    n_steps: int,
    dt_ms: float,
    key: jax.Array,
    *,
    dtype: str = "float32",
    drive_schedule: jax.Array | None = None,
    silence_mask: jax.Array | None = None,
    noise_scale: jax.Array | float | None = None,
    noise_schedule: jax.Array | None = None,
    init_state: dict | None = None,
    hdp_rule: str,
    hdp_rule_params: Mapping[str, Any] | None = None,
    record_weight_trace: bool = True,
    record_stride: int = 1,
    record_h_subset: jax.Array | None = None,
    record_w_subset: jax.Array | None = None,
    step_indices: jax.Array | None = None,
    plasticity_mask: jax.Array | None = None,
    v_floor: jax.Array | float | None = None,
    forced_spikes: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, dict[str, jax.Array]]:
    """Edge-list Izhikevich simulation with a registered HDP rule.

    ``v_floor`` (scalar or per-neuron, mV) optionally clamps the membrane
    potential from below after each Euler step, as in models with a minimum
    potential (e.g. PCL's V_min); without it, strong inhibition can drive v
    so low that the quadratic term fires the neuron. ``None`` (default)
    leaves the update untouched, bit-exact.

    ``record_stride`` / ``record_h_subset`` / ``record_w_subset`` are the
    0.5.3 item 2 declared H/W recording budgets (defaults = full
    recording); kept frames equal full-trace frames exactly.
    ``forced_spikes`` (optional ``(n_steps, n_neurons)`` boolean mask) ORs an
    explicit spike clamp into the threshold test: masked entries spike with
    the membrane held at reset ``c``, downstream-identical to a natural
    spike. ``None`` (default) keeps the exact prior trajectory bit-for-bit.
    ``noise_schedule`` optionally supplies the exact per-step unit-noise
    draws; the Model plain path passes the continuation-chain schedule so
    chunked == continuous (membrane and per-rule streams), while ``None``
    keeps the legacy bulk draw bit-identical for direct kernel callers.
    ``noise_scale`` is defined at the reference step 0.5 ms (``DT_REF_MS``);
    the realized coefficient is scaled by ``sqrt(0.5 / dt_ms)``.
    """
    _validate_edge_delays_nonnegative_eager(edges)
    has_delay = _edge_delays_any_positive(edges)

    descriptor, rule_step = get_hdp_rule(hdp_rule)
    # 0.5.3 item 7b: unknown rule-param keys fail closed (typo'd gains must
    # never simulate as defaults); identical merge for valid inputs.
    rule_params = check_hdp_rule_params(hdp_rule, hdp_rule_params)
    # 0.5.3 item 5: per-projection gate; None selects the bit-exact path.
    if plasticity_mask is not None:
        try:
            _mask_raw = np.asarray(plasticity_mask)
        except (jax.errors.TracerArrayConversionError, jax.errors.ConcretizationTypeError):
            _mask_raw = None
        if _mask_raw is None:
            # A tracer under jit: static shape check only; value checks need concrete values.
            _mask_traced = jnp.asarray(plasticity_mask)
            if _mask_traced.ndim != 1 or int(_mask_traced.shape[0]) != int(edges.n_edges):
                raise ValueError(
                    "plasticity_mask must have shape "
                    f"({int(edges.n_edges)},), got {_mask_traced.shape}"
                )
            plastic_edge = _mask_traced > 0.5
        else:
            if _mask_raw.ndim != 1 or _mask_raw.shape[0] != int(edges.n_edges):
                raise ValueError(
                    "plasticity_mask must have shape "
                    f"({int(edges.n_edges)},), got {_mask_raw.shape}"
                )
            if not bool(np.all(np.isfinite(_mask_raw))):
                raise ValueError("plasticity_mask must be finite (got NaN/inf)")
            plastic_edge = jnp.asarray(_mask_raw > 0.5)
    else:
        plastic_edge = None
    if forced_spikes is not None:
        _n_neurons = int(params.v0.shape[0])
        try:
            _force_raw = np.asarray(forced_spikes)
        except Exception:
            _force_raw = None
        if _force_raw is None:
            # A tracer under jit (a concrete JAX array always converts):
            # static shape check only; value checks need concrete values.
            _force_traced = jnp.asarray(forced_spikes)
            if tuple(int(d) for d in _force_traced.shape) != (int(n_steps), _n_neurons):
                raise ValueError(
                    "forced_spikes must have shape "
                    f"({int(n_steps)}, {_n_neurons}), got {_force_traced.shape}"
                )
            forced_rows = _force_traced > 0.5
        else:
            if _force_raw.shape != (int(n_steps), _n_neurons):
                raise ValueError(
                    "forced_spikes must have shape "
                    f"({int(n_steps)}, {_n_neurons}), got {_force_raw.shape}"
                )
            if not bool(np.all(np.isfinite(_force_raw))):
                raise ValueError("forced_spikes must be finite (got NaN/inf)")
            forced_rows = jnp.asarray(_force_raw > 0.5)
    else:
        forced_rows = None
    h_min, h_max = descriptor.h_bounds
    w_floor, w_ceiling = descriptor.w_bounds
    b_min, b_max = descriptor.b_bounds
    use_b = "drive_bias" in descriptor.theta_targets

    jdtype = _dtype_from_policy(dtype)
    a = params.a.astype(jdtype)
    b = params.b.astype(jdtype)
    vq = _v_coefs(params, jdtype)
    c = params.c.astype(jdtype)
    d = params.d.astype(jdtype)
    drive = params.drive.astype(jdtype)
    source_scale = params.source_scale.astype(jdtype)
    if isinstance(dt_ms, (bool, np.bool_)):
        raise ValueError(f"dt_ms must be numeric and positive, got bool {dt_ms!r}")
    try:
        _dt_raw = np.asarray(dt_ms)
    except (jax.errors.TracerArrayConversionError, jax.errors.ConcretizationTypeError):
        _dt_raw = None
    if _dt_raw is not None:
        if _dt_raw.dtype == np.bool_:
            raise ValueError(f"dt_ms must be numeric and positive, got bool {dt_ms!r}")
        if _dt_raw.ndim != 0 or not bool(np.isfinite(_dt_raw)) or float(_dt_raw) <= 0.0:
            raise ValueError(f"dt_ms must be finite and positive, got {dt_ms!r}")
    dt = jnp.asarray(dt_ms, dtype=jdtype)
    noise_coef = _noise_coef(noise_scale, dt_ms, jdtype)
    pre = edges.pre.astype(jnp.int32)
    post = edges.post.astype(jnp.int32)
    w_baseline = _resolved_edge_weight(edges, jdtype, params)
    exc_mask = _excitatory_edges(w_baseline, resolve_receptor_index(edges))
    tau_ms = jnp.maximum(resolve_edge_tau_ms(edges, jdtype), jnp.asarray(1e-6, dtype=jdtype))
    decay = jnp.exp(-dt / tau_ms)
    n_neurons = int(params.v0.shape[0])
    h_shape = (int(n_neurons),) + tuple(int(d) for d in descriptor.h_shape)
    if v_floor is None:
        v_floor_arr = None
    else:
        try:
            _v_floor_raw = np.asarray(v_floor)
        except (jax.errors.TracerArrayConversionError, jax.errors.ConcretizationTypeError):
            _v_floor_raw = None
        if _v_floor_raw is not None and not bool(np.all(np.isfinite(_v_floor_raw))):
            raise ValueError("v_floor must be finite (got NaN/inf)")
        v_floor_arr = jnp.broadcast_to(jnp.asarray(v_floor, dtype=jdtype), (n_neurons,))

    # 0.5.3 item 2: declared H/W recording budgets (fail closed; defaults
    # keep full recording).
    record_stride_n, record_h_idx, record_w_idx = _validate_recording_budget(
        record_stride, record_h_subset, record_w_subset,
        n_neurons=n_neurons, n_edges=int(edges.n_edges),
        record_weight_trace=record_weight_trace,
    )
    record_h_idx_j = jnp.asarray(record_h_idx) if record_h_idx is not None else None
    record_w_idx_j = jnp.asarray(record_w_idx) if record_w_idx is not None else None
    hw_indices = (3, 4) if record_weight_trace else (3,)

    if silence_mask is not None:
        s_mask = jnp.asarray(silence_mask, dtype=jdtype)
        if tuple(int(d) for d in s_mask.shape) != (n_neurons,):
            raise ValueError(
                f"silence_mask must have shape ({n_neurons},), got {tuple(s_mask.shape)}"
            )
    else:
        s_mask = jnp.ones((n_neurons,), dtype=jdtype)

    if noise_schedule is None:
        key, noise_key = jax.random.split(key)
        # split[0] is otherwise unused: it seeds the rule-noise stream, leaving
        # the membrane-noise stream (split[1]) bit-identical to previous builds.
        rule_base_key = key
        bulk_noise = jax.random.normal(
            noise_key, shape=(int(n_steps), n_neurons), dtype=jdtype
        )
        rule_bases = None
    else:
        # 0.5.3 item 3 (P-010): chain-consistent draws: the same per-step
        # membrane keys as the continuation path, so chunked == continuous.
        from ._pipeline import _advance_prng_key  # lazy: _pipeline owns the chain

        bulk_noise = as_noise_input(noise_schedule, jdtype)
        if bulk_noise.shape != (int(n_steps), int(n_neurons)):
            raise ValueError(
                "noise_schedule must have shape "
                f"({int(n_steps)}, {int(n_neurons)}), got {bulk_noise.shape}"
            )
        _, _step_keys = _advance_prng_key(key, int(n_steps))
        rule_base_key = key
        rule_bases = jax.vmap(lambda step_key: jax.random.split(step_key)[0])(_step_keys)
    sched = (
        jnp.zeros((int(n_steps), n_neurons), dtype=jdtype)
        if drive_schedule is None
        else drive_schedule.astype(jdtype)
    )

    h_min_arr = jnp.asarray(h_min, dtype=jdtype)
    h_max_arr = jnp.asarray(h_max, dtype=jdtype)
    w_floor_arr = jnp.asarray(w_floor, dtype=jdtype)
    w_ceiling_arr = jnp.asarray(w_ceiling, dtype=jdtype)

    def _apply_rule(H, aux, bias, v, u, spikes, prev_spikes, syn_state, w, pre_sp, rkey):
        ctx = HDPRuleContext(
            H=H,
            aux=aux,
            v=v,
            u=u,
            spikes=spikes,
            prev_spikes=prev_spikes,
            syn_state=syn_state,
            w=w,
            pre=pre,
            post=post,
            exc_mask=exc_mask,
            dt=dt,
            n_neurons=n_neurons,
            rule_params=rule_params,
            key=rkey,
            pre_sp=pre_sp,
            dt_ms=dt_ms,
        )
        upd = rule_step(ctx)
        undeclared = [
            k for k in (*(upd.d_theta or {}), *(upd.j_theta or {}))
            if k not in descriptor.theta_targets
        ]
        if undeclared:
            raise ValueError(
                f"hdp_rule {hdp_rule!r} returned undeclared theta_targets "
                f"{undeclared!r}; declared: {list(descriptor.theta_targets)}"
            )
        H_drift = H + dt * upd.dH
        if upd.jH is not None:
            H_drift = H_drift + upd.jH
        H_next = jnp.clip(H_drift, h_min_arr, h_max_arr)
        aux_next = aux
        if upd.d_aux is not None:
            aux_next = aux_next + dt * upd.d_aux
        if upd.j_aux is not None:
            aux_next = aux_next + upd.j_aux
        dw = (upd.d_theta or {}).get("edge_weight")
        jw = (upd.j_theta or {}).get("edge_weight")
        if dw is not None or jw is not None:
            wmag = jnp.abs(w)
            if dw is not None:
                wmag = wmag + dt * dw
            if jw is not None:
                wmag = wmag + jw
            wmag_next = jnp.clip(wmag, w_floor_arr, w_ceiling_arr)
            w_next = jnp.where(exc_mask, wmag_next, -wmag_next)
            if plastic_edge is not None:
                w_next = jnp.where(plastic_edge, w_next, w)
        else:
            w_next = w
        if use_b:
            db = (upd.d_theta or {}).get("drive_bias")
            jb = (upd.j_theta or {}).get("drive_bias")
            if db is None and jb is None:
                b_next = bias
            else:
                b_drift = bias if db is None else bias + dt * db
                if jb is not None:
                    b_drift = b_drift + jb
                b_next = jnp.clip(
                    b_drift,
                    jnp.asarray(b_min, dtype=jdtype),
                    jnp.asarray(b_max, dtype=jdtype),
                )
        else:
            b_next = bias
        return H_next, w_next, aux_next, b_next

    aux_shape = expected_aux_shape(
        descriptor, n_neurons=n_neurons, n_edges=int(edges.n_edges)
    )

    def _checked_h0(from_init: bool) -> jax.Array:
        default = jnp.ones(h_shape, dtype=jdtype)
        if not from_init:
            return default
        got = jnp.asarray(init_state["H_final"], dtype=jdtype)  # type: ignore[index]
        if tuple(got.shape) != tuple(default.shape):
            raise ValueError(
                f"H_final must have shape {tuple(default.shape)} for "
                f"hdp_rule {hdp_rule!r}, got {tuple(got.shape)}"
            )
        return got

    def _checked_w0(from_init: bool) -> jax.Array:
        if not from_init:
            return w_baseline
        got = jnp.asarray(init_state["w_final"], dtype=jdtype)  # type: ignore[index]
        if tuple(got.shape) != tuple(w_baseline.shape):
            raise ValueError(
                f"w_final must have shape {tuple(w_baseline.shape)} for "
                f"hdp_rule {hdp_rule!r}, got {tuple(got.shape)}"
            )
        return got

    def _checked_aux0(from_init: bool) -> jax.Array:
        default = jnp.zeros(aux_shape, dtype=jdtype)
        if not from_init:
            return default
        got = jnp.asarray(init_state["aux_final"], dtype=jdtype)  # type: ignore[index]
        if tuple(got.shape) != tuple(default.shape):
            raise ValueError(
                f"aux_final must have shape {tuple(default.shape)} for "
                f"hdp_rule {hdp_rule!r}, got {tuple(got.shape)}"
            )
        return got

    def _checked_b0(from_init: bool) -> jax.Array:
        default = jnp.zeros((n_neurons,), dtype=jdtype)
        if not from_init:
            return default
        got = jnp.asarray(init_state["b_final"], dtype=jdtype)  # type: ignore[index]
        if tuple(got.shape) != tuple(default.shape):
            raise ValueError(
                f"b_final must have shape {tuple(default.shape)} for "
                f"hdp_rule {hdp_rule!r}, got {tuple(got.shape)}"
            )
        return got

    if not has_delay:
        if init_state is not None:
            if "v" not in init_state:
                raise ValueError("init_state missing required key 'v'")
            H0 = _checked_h0("H_final" in init_state)
            w0 = _checked_w0("w_final" in init_state)
            aux0 = _checked_aux0("aux_final" in init_state)
            b0 = _checked_b0("b_final" in init_state)
            init = (
                jnp.asarray(init_state["v"], dtype=jdtype),
                jnp.asarray(init_state["u"], dtype=jdtype),
                jnp.asarray(init_state["prev_spikes"], dtype=jdtype),
                jnp.asarray(init_state["syn_state"], dtype=jdtype),
                H0,
                w0,
                aux0,
                b0,
            )
        else:
            init = (
                params.v0.astype(jdtype),
                params.u0.astype(jdtype),
                jnp.zeros((n_neurons,), dtype=jdtype),
                jnp.zeros((edges.n_edges,), dtype=jdtype),
                _checked_h0(False),
                w_baseline,
                jnp.zeros(aux_shape, dtype=jdtype),
                jnp.zeros((n_neurons,), dtype=jdtype),
            )

        # The drive-bias coordinate rides the carry uniformly (zeros when the
        # rule declares no "drive_bias" target); the current expression is
        # branched statically so undeclared paths stay bit-exact.
        time_step_offset = _rbd_continuation_step_offset_array(init_state)
        if step_indices is not None:
            step_ids = jnp.asarray(step_indices, dtype=jnp.int32)
            if step_ids.ndim != 1 or int(step_ids.shape[0]) != int(n_steps):
                raise ValueError(
                    "step_indices must have shape (n_steps,) when provided; got "
                    f"{step_ids.shape} for n_steps={n_steps}"
                )
        else:
            off = time_step_offset
            if isinstance(off, int):
                step_ids = jnp.arange(off, off + int(n_steps), dtype=jnp.int32)
            else:
                step_ids = off + jnp.arange(int(n_steps), dtype=jnp.int32)

        def step(carry, xs):
            (sched_t, noise_t, _, rkey_t) = xs
            v, u, prev_spikes, syn_state, H, w, aux, bias = carry
            edge_current = w * syn_state
            syn = _segment_sum(edge_current, post, n_neurons)
            if use_b:
                current_native = (drive + sched_t + bias + syn
                                  + noise_coef * noise_t)
            else:
                current_native = drive + sched_t + syn + noise_coef * noise_t
            dv, du = _izhikevich_dv_du(v, u, current_native, a, b, vq=vq)
            v_next = v + dt * dv
            u_next = u + dt * du
            if v_floor_arr is not None:
                v_next = jnp.maximum(v_next, v_floor_arr)
            v_next = jnp.where(s_mask > 0.5, v_next, c)
            spikes_bool = (v_next >= 30.0) & (s_mask > 0.5)
            spikes = spikes_bool.astype(jdtype)
            v_reset = jnp.where(spikes_bool, c, v_next)
            u_reset = jnp.where(spikes_bool, u_next + d, u_next)
            H_next, w_next, aux_next, b_next = _apply_rule(
                H, aux, bias, v_reset, u_reset, spikes, prev_spikes, syn_state, w, None, rkey_t
            )
            syn_next = syn_state * decay + spikes[pre]
            source_proxy = _source_proxy_from_components(
                current_native, spikes, source_scale, dtype=jdtype
            )
            carry_out = (v_reset, u_reset, spikes, syn_next, H_next, w_next, aux_next, b_next)
            H_rec = H_next if record_h_idx_j is None else jnp.take(H_next, record_h_idx_j, axis=0)
            if record_weight_trace:
                w_rec = w_next if record_w_idx_j is None else jnp.take(w_next, record_w_idx_j, axis=0)
                outputs = (v_reset, spikes, source_proxy, H_rec, w_rec, aux_next, b_next)
            else:
                outputs = (v_reset, spikes, source_proxy, H_rec, aux_next, b_next)
            return carry_out, outputs

        def step_forced(carry, xs):
            # Forced-spike twin of step: identical except the threshold test
            # ORs the per-step clamp mask in. The silence gate still applies
            # (a silenced neuron stays silent), and the reset path, HDP rule
            # inputs and synaptic fan-out see the forced spike exactly as a
            # natural one.
            (sched_t, noise_t, _, rkey_t, forced_t) = xs
            v, u, prev_spikes, syn_state, H, w, aux, bias = carry
            edge_current = w * syn_state
            syn = _segment_sum(edge_current, post, n_neurons)
            if use_b:
                current_native = (drive + sched_t + bias + syn
                                  + noise_coef * noise_t)
            else:
                current_native = drive + sched_t + syn + noise_coef * noise_t
            dv, du = _izhikevich_dv_du(v, u, current_native, a, b, vq=vq)
            v_next = v + dt * dv
            u_next = u + dt * du
            if v_floor_arr is not None:
                v_next = jnp.maximum(v_next, v_floor_arr)
            v_next = jnp.where(s_mask > 0.5, v_next, c)
            spikes_bool = ((v_next >= 30.0) | forced_t) & (s_mask > 0.5)
            spikes = spikes_bool.astype(jdtype)
            v_reset = jnp.where(spikes_bool, c, v_next)
            u_reset = jnp.where(spikes_bool, u_next + d, u_next)
            H_next, w_next, aux_next, b_next = _apply_rule(
                H, aux, bias, v_reset, u_reset, spikes, prev_spikes, syn_state, w, None, rkey_t
            )
            syn_next = syn_state * decay + spikes[pre]
            source_proxy = _source_proxy_from_components(
                current_native, spikes, source_scale, dtype=jdtype
            )
            carry_out = (v_reset, u_reset, spikes, syn_next, H_next, w_next, aux_next, b_next)
            H_rec = H_next if record_h_idx_j is None else jnp.take(H_next, record_h_idx_j, axis=0)
            if record_weight_trace:
                w_rec = w_next if record_w_idx_j is None else jnp.take(w_next, record_w_idx_j, axis=0)
                outputs = (v_reset, spikes, source_proxy, H_rec, w_rec, aux_next, b_next)
            else:
                outputs = (v_reset, spikes, source_proxy, H_rec, aux_next, b_next)
            return carry_out, outputs

        if rule_bases is None:
            rule_step_keys = jax.vmap(lambda t: jax.random.fold_in(rule_base_key, t))(step_ids)
        else:
            rule_step_keys = jax.vmap(lambda rb, t: jax.random.fold_in(rb, t))(rule_bases, step_ids)

        if forced_rows is None:
            final, scan_outputs = _scan_hw_strided(
                step, init, (sched, bulk_noise, step_ids, rule_step_keys),
                n_steps, int(record_stride_n), hw_indices,
            )
        else:
            final, scan_outputs = _scan_hw_strided(
                step_forced, init, (sched, bulk_noise, step_ids, rule_step_keys, forced_rows),
                n_steps, int(record_stride_n), hw_indices,
            )
        if record_weight_trace:
            voltages, spikes, sources, H_trace, w_trace, aux_trace, b_trace = scan_outputs
        else:
            voltages, spikes, sources, H_trace, aux_trace, b_trace = scan_outputs
            w_trace = None

        diagnostics = {
            "v": final[0],
            "u": final[1],
            "prev_spikes": final[2],
            "syn_state": final[3],
            "H_final": final[4],
            "w_final": final[5],
            "aux_final": final[6],
            "continuation_step_offset": (
                jnp.asarray(time_step_offset, dtype=jnp.int32)
                if int(n_steps) == 0
                else step_ids[-1] + jnp.asarray(1, dtype=jnp.int32)
            ),
            "H_trace": H_trace,
            "w_trace": w_trace,
            "aux_trace": aux_trace,
            "hdp_rule": hdp_rule,
            "hdp_rule_registered": True,
        }
        if use_b:
            diagnostics["b_final"] = final[7]
            diagnostics["b_trace"] = b_trace
        return voltages, spikes, sources, diagnostics

    # Finite-delay path (Protocol D ring, same layout as legacy HDP kernel).
    delay_steps_arr = resolve_edge_delay_steps(edges)
    max_delay = _edge_max_delay_steps(edges)
    bufsize = max_delay + 1
    time_step_offset = _rbd_continuation_step_offset_array(init_state)
    if init_state is not None:
        if "v" not in init_state:
            raise ValueError("init_state missing required key 'v'")
        if "delay_state" in init_state or "spike_history" in init_state:
            _validate_delayed_init_state(
                init_state, bufsize=bufsize, n_neurons=n_neurons, n_edges=edges.n_edges
            )
        spike_hist0 = _rbd_delay_state_from_init(
            init_state, bufsize=bufsize, n_neurons=n_neurons, jdtype=jdtype
        )
    else:
        spike_hist0 = _rbd_delay_state_from_init(
            None, bufsize=bufsize, n_neurons=n_neurons, jdtype=jdtype
        )
    if step_indices is not None:
        step_indices_arr = jnp.asarray(step_indices, dtype=jnp.int32)
        if step_indices_arr.ndim != 1 or int(step_indices_arr.shape[0]) != int(n_steps):
            raise ValueError(
                "step_indices must have shape (n_steps,) when provided; got "
                f"{step_indices_arr.shape} for n_steps={n_steps}"
            )
    else:
        off = time_step_offset
        if isinstance(off, int):
            step_indices_arr = jnp.arange(off, off + int(n_steps), dtype=jnp.int32)
        else:
            # off may be traced under jit: shift a concrete-length range.
            step_indices_arr = jnp.asarray(off, dtype=jnp.int32) + jnp.arange(
                int(n_steps), dtype=jnp.int32
            )

    if init_state is not None:
        H0 = _checked_h0("H_final" in init_state)
        w0 = _checked_w0("w_final" in init_state)
        aux0 = _checked_aux0("aux_final" in init_state)
        b0 = _checked_b0("b_final" in init_state)
        init = (
            jnp.asarray(init_state["v"], dtype=jdtype),
            jnp.asarray(init_state["u"], dtype=jdtype),
            jnp.asarray(init_state["prev_spikes"], dtype=jdtype),
            jnp.asarray(init_state["syn_state"], dtype=jdtype),
            H0,
            w0,
            aux0,
            b0,
            spike_hist0,
        )
    else:
        init = (
            params.v0.astype(jdtype),
            params.u0.astype(jdtype),
            jnp.zeros((n_neurons,), dtype=jdtype),
            jnp.zeros((edges.n_edges,), dtype=jdtype),
            _checked_h0(False),
            w_baseline,
            jnp.zeros(aux_shape, dtype=jdtype),
            jnp.zeros((n_neurons,), dtype=jdtype),
            spike_hist0,
        )

    def step_delayed(carry, xs_t):
        t_idx, sched_t, noise_t, rkey_t = xs_t
        v, u, prev_spikes, syn_state, H, w, aux, bias, spike_hist = carry
        edge_current = w * syn_state
        syn = _segment_sum(edge_current, post, n_neurons)
        if use_b:
            current_native = (drive + sched_t + bias + syn
                              + noise_coef * noise_t)
        else:
            current_native = drive + sched_t + syn + noise_coef * noise_t
        dv, du = _izhikevich_dv_du(v, u, current_native, a, b, vq=vq)
        v_next = v + dt * dv
        u_next = u + dt * du
        if v_floor_arr is not None:
            v_next = jnp.maximum(v_next, v_floor_arr)
        v_next = jnp.where(s_mask > 0.5, v_next, c)
        spikes_bool = (v_next >= 30.0) & (s_mask > 0.5)
        spikes = spikes_bool.astype(jdtype)
        presyn = _delayed_presynaptic_spikes(spikes, spike_hist, t_idx, pre, delay_steps_arr)
        v_reset = jnp.where(spikes_bool, c, v_next)
        u_reset = jnp.where(spikes_bool, u_next + d, u_next)
        H_next, w_next, aux_next, b_next = _apply_rule(
            H, aux, bias, v_reset, u_reset, spikes, prev_spikes, syn_state, w, presyn, rkey_t
        )
        syn_next = syn_state * decay + presyn
        slot = jnp.mod(t_idx, bufsize)
        spike_hist_next = spike_hist.at[slot].set(spikes)
        source_proxy = _source_proxy_from_components(
            current_native, spikes, source_scale, dtype=jdtype
        )
        carry_out = (v_reset, u_reset, spikes, syn_next, H_next, w_next, aux_next, b_next, spike_hist_next)
        H_rec = H_next if record_h_idx_j is None else jnp.take(H_next, record_h_idx_j, axis=0)
        if record_weight_trace:
            w_rec = w_next if record_w_idx_j is None else jnp.take(w_next, record_w_idx_j, axis=0)
            outputs = (v_reset, spikes, source_proxy, H_rec, w_rec, aux_next, b_next)
        else:
            outputs = (v_reset, spikes, source_proxy, H_rec, aux_next, b_next)
        return carry_out, outputs

    def step_delayed_forced(carry, xs_t):
        # Forced-spike twin of step_delayed: identical except the threshold
        # test ORs the per-step clamp mask in. The forced spike enters the
        # delay ring through the same write path as a natural spike, so
        # downstream arrival is delay-shifted exactly as usual.
        t_idx, sched_t, noise_t, rkey_t, forced_t = xs_t
        v, u, prev_spikes, syn_state, H, w, aux, bias, spike_hist = carry
        edge_current = w * syn_state
        syn = _segment_sum(edge_current, post, n_neurons)
        if use_b:
            current_native = (drive + sched_t + bias + syn
                              + noise_coef * noise_t)
        else:
            current_native = drive + sched_t + syn + noise_coef * noise_t
        dv, du = _izhikevich_dv_du(v, u, current_native, a, b, vq=vq)
        v_next = v + dt * dv
        u_next = u + dt * du
        if v_floor_arr is not None:
            v_next = jnp.maximum(v_next, v_floor_arr)
        v_next = jnp.where(s_mask > 0.5, v_next, c)
        spikes_bool = ((v_next >= 30.0) | forced_t) & (s_mask > 0.5)
        spikes = spikes_bool.astype(jdtype)
        presyn = _delayed_presynaptic_spikes(spikes, spike_hist, t_idx, pre, delay_steps_arr)
        v_reset = jnp.where(spikes_bool, c, v_next)
        u_reset = jnp.where(spikes_bool, u_next + d, u_next)
        H_next, w_next, aux_next, b_next = _apply_rule(
            H, aux, bias, v_reset, u_reset, spikes, prev_spikes, syn_state, w, presyn, rkey_t
        )
        syn_next = syn_state * decay + presyn
        slot = jnp.mod(t_idx, bufsize)
        spike_hist_next = spike_hist.at[slot].set(spikes)
        source_proxy = _source_proxy_from_components(
            current_native, spikes, source_scale, dtype=jdtype
        )
        carry_out = (v_reset, u_reset, spikes, syn_next, H_next, w_next, aux_next, b_next, spike_hist_next)
        H_rec = H_next if record_h_idx_j is None else jnp.take(H_next, record_h_idx_j, axis=0)
        if record_weight_trace:
            w_rec = w_next if record_w_idx_j is None else jnp.take(w_next, record_w_idx_j, axis=0)
            outputs = (v_reset, spikes, source_proxy, H_rec, w_rec, aux_next, b_next)
        else:
            outputs = (v_reset, spikes, source_proxy, H_rec, aux_next, b_next)
        return carry_out, outputs

    if rule_bases is None:
        rule_step_keys = jax.vmap(lambda t: jax.random.fold_in(rule_base_key, t))(step_indices_arr)
    else:
        rule_step_keys = jax.vmap(lambda rb, t: jax.random.fold_in(rb, t))(
            rule_bases, step_indices_arr
        )

    if forced_rows is None:
        final, scan_outputs = _scan_hw_strided(
            step_delayed, init, (step_indices_arr, sched, bulk_noise, rule_step_keys),
            n_steps, int(record_stride_n), hw_indices,
        )
    else:
        final, scan_outputs = _scan_hw_strided(
            step_delayed_forced, init,
            (step_indices_arr, sched, bulk_noise, rule_step_keys, forced_rows),
            n_steps, int(record_stride_n), hw_indices,
        )
    if record_weight_trace:
        voltages, spikes, sources, H_trace, w_trace, aux_trace, b_trace = scan_outputs
    else:
        voltages, spikes, sources, H_trace, aux_trace, b_trace = scan_outputs
        w_trace = None

    diagnostics = {
        "v": final[0],
        "u": final[1],
        "prev_spikes": final[2],
        "syn_state": final[3],
        "H_final": final[4],
        "w_final": final[5],
        "aux_final": final[6],
        "delay_state": final[8],
        "spike_history": final[8],
        "delay_steps_max": jnp.asarray(max_delay, dtype=jnp.int32),
        "continuation_step_offset": (
            jnp.asarray(time_step_offset, dtype=jnp.int32)
            if int(n_steps) == 0
            else step_indices_arr[-1] + jnp.asarray(1, dtype=jnp.int32)
        ),
        "H_trace": H_trace,
        "w_trace": w_trace,
        "aux_trace": aux_trace,
        "hdp_rule": hdp_rule,
        "hdp_rule_registered": True,
    }
    if use_b:
        diagnostics["b_final"] = final[7]
        diagnostics["b_trace"] = b_trace
    return voltages, spikes, sources, diagnostics
