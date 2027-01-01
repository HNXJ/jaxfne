"""General bidirectional multirate coupling engine for heterogeneous dynamical systems."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np

from jaxfne.hdp_rule import (
    apply_registered_rule_update,
    check_hdp_rule_params,
    expected_aux_shape,
    get_hdp_rule,
)

from .mechanisms import _has_bool_leaf, _has_complex_leaf

_VALID_REDUCERS = frozenset({"mean", "sum", "last"})


def _require_positive_finite_float(value: Any, name: str) -> float:
    if _has_bool_leaf(value):
        raise ValueError(f"{name} must not be boolean, got {value!r}")
    if _has_complex_leaf(value):
        raise ValueError(f"{name} must be a real scalar, got {value!r}")
    if isinstance(value, (bytes, bytearray, memoryview, str)):
        raise ValueError(f"{name} must be a finite real scalar > 0, got {value!r}")
    if isinstance(value, jax.core.Tracer):
        raise ValueError(f"{name} must be a concrete scalar, got tracer")
    if hasattr(value, "dtype"):
        ndim = getattr(value, "ndim", 0)
        if ndim is not None and ndim != 0:
            raise ValueError(f"{name} must be a scalar, got shape {value.shape}")
        if np.dtype(value.dtype).kind not in {"i", "u", "f"}:
            raise ValueError(f"{name} must be a finite real scalar > 0, got {value!r}")
    try:
        val = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite real scalar > 0, got {value!r}") from exc
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return val


def _require_non_negative_int(value: Any, name: str) -> int:
    if _has_bool_leaf(value):
        raise ValueError(f"{name} must be an integer >= 0, not boolean {value!r}")
    if isinstance(value, jax.core.Tracer):
        raise ValueError(f"{name} must be a concrete integer >= 0, got tracer")
    if isinstance(value, (int, np.integer)):
        out = int(value)
    elif (
        hasattr(value, "ndim")
        and getattr(value, "ndim", None) == 0
        and hasattr(value, "dtype")
        and np.dtype(value.dtype).kind in {"i", "u"}
    ):
        out = int(value)
    else:
        raise ValueError(f"{name} must be an exact integer >= 0, got {value!r}")
    if out < 0:
        raise ValueError(f"{name} must be >= 0, got {out}")
    return out


@dataclass(frozen=True)
class SubsystemNode:
    """A dynamical subsystem advancing on its own time step ``dt_ms``."""

    name: str
    step_fn: Callable[[Any, dict[str, jax.Array], float, dict[str, Any]], tuple[Any, dict[str, jax.Array]]]
    dt_ms: float
    init_state: Any
    output_units: dict[str, str] = field(default_factory=dict)
    input_units: dict[str, str] = field(default_factory=dict)
    output_reducers: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("SubsystemNode.name must be non-empty")
        _require_positive_finite_float(self.dt_ms, f"SubsystemNode {self.name!r} dt_ms")
        for k, red in self.output_reducers.items():
            if red not in _VALID_REDUCERS:
                raise ValueError(
                    f"SubsystemNode {self.name!r} output_reducers[{k!r}]={red!r} must be one of {sorted(_VALID_REDUCERS)}"
                )


@dataclass(frozen=True)
class CouplingEdge:
    """Directed (optionally delayed) coupling edge between two ``SubsystemNode`` instances."""

    src: str
    dst: str
    src_key: str
    dst_key: str
    transform_fn: Callable[[jax.Array, dict[str, Any]], jax.Array]
    delay_steps: int = 0
    units_src: str = ""
    units_dst: str = ""

    def __post_init__(self) -> None:
        _require_non_negative_int(self.delay_steps, "CouplingEdge delay_steps")


def _validate_graph(
    nodes: list[SubsystemNode] | tuple[SubsystemNode, ...],
    edges: list[CouplingEdge] | tuple[CouplingEdge, ...],
    dt_macro_ms: float,
    strict_units: bool,
) -> dict[str, int]:
    dt_macro = _require_positive_finite_float(dt_macro_ms, "dt_macro_ms")
    node_map: dict[str, SubsystemNode] = {}
    substeps: dict[str, int] = {}
    for n in nodes:
        if n.name in node_map:
            raise ValueError(f"Duplicate SubsystemNode name {n.name!r}")
        dt_n = _require_positive_finite_float(n.dt_ms, f"SubsystemNode {n.name!r} dt_ms")
        ratio = dt_macro / dt_n
        if not math.isfinite(ratio):
            raise ValueError(
                f"Node {n.name!r} dt_ms={n.dt_ms} does not divide dt_macro_ms={dt_macro_ms} cleanly (ratio={ratio})"
            )
        n_sub = int(round(ratio))
        if n_sub < 1 or abs(ratio - n_sub) > 1e-6:
            raise ValueError(
                f"Node {n.name!r} dt_ms={n.dt_ms} does not divide dt_macro_ms={dt_macro_ms} cleanly (ratio={ratio})"
            )
        node_map[n.name] = n
        substeps[n.name] = n_sub

    for e in edges:
        if e.src not in node_map:
            raise ValueError(f"CouplingEdge references unknown src node {e.src!r}")
        if e.dst not in node_map:
            raise ValueError(f"CouplingEdge references unknown dst node {e.dst!r}")
        if strict_units:
            if not e.units_src or not e.units_dst:
                raise ValueError(
                    f"strict_units=True requires non-empty units_src and units_dst on edge {e.src}->{e.dst}"
                )
            src_node = node_map[e.src]
            dst_node = node_map[e.dst]
            if e.src_key in src_node.output_units and src_node.output_units[e.src_key] != e.units_src:
                raise ValueError(
                    f"Edge {e.src}.{e.src_key} units_src={e.units_src!r} disagrees with "
                    f"node output_units={src_node.output_units[e.src_key]!r}"
                )
            if e.dst_key in dst_node.input_units and dst_node.input_units[e.dst_key] != e.units_dst:
                raise ValueError(
                    f"Edge {e.dst}.{e.dst_key} units_dst={e.units_dst!r} disagrees with "
                    f"node input_units={dst_node.input_units[e.dst_key]!r}"
                )
            if e.units_src != e.units_dst:
                raise ValueError(
                    f"Unit mismatch on edge {e.src}.{e.src_key} ({e.units_src!r}) -> "
                    f"{e.dst}.{e.dst_key} ({e.units_dst!r}); apply explicit unit conversion"
                )
    return substeps


def _toposort_zero_delay_nodes(
    node_list: list[SubsystemNode],
    edge_list: list[CouplingEdge],
) -> list[SubsystemNode]:
    """Order nodes topologically along ``delay_steps == 0`` edges; reject zero-delay cycles."""
    node_map = {n.name: n for n in node_list}
    in_deg = {n.name: 0 for n in node_list}
    adj: dict[str, list[str]] = {n.name: [] for n in node_list}
    for e in edge_list:
        if e.delay_steps == 0:
            if e.src == e.dst:
                raise ValueError(f"Zero-delay self-loop on node {e.src!r} is algebraically ill-posed; use delay_steps >= 1")
            adj[e.src].append(e.dst)
            in_deg[e.dst] += 1
    queue = [n.name for n in node_list if in_deg[n.name] == 0]
    order: list[SubsystemNode] = []
    while queue:
        cur = queue.pop(0)
        order.append(node_map[cur])
        for nxt in adj[cur]:
            in_deg[nxt] -= 1
            if in_deg[nxt] == 0:
                queue.append(nxt)
    if len(order) != len(node_list):
        raise ValueError("Zero-delay coupling cycle detected; at least one edge in every cycle must have delay_steps >= 1")
    return order


def simulate_coupled_system(
    nodes: list[SubsystemNode] | tuple[SubsystemNode, ...],
    edges: list[CouplingEdge] | tuple[CouplingEdge, ...],
    params: dict[str, Any],
    external_inputs: dict[str, dict[str, jax.Array]],
    n_macro_steps: int,
    dt_macro_ms: float,
    *,
    strict_units: bool = True,
    coupling_order: int = 1,
) -> tuple[dict[str, Any], dict[str, dict[str, jax.Array]]]:
    """Simulate a heterogeneous multirate coupled system in one differentiable ``jax.lax.scan``.

    At each macro step ``t``, delayed edges (``delay_steps >= 1``) supply outputs from
    ``t - delay_steps`` (exact ``delay_steps * dt_macro_ms`` lag), nodes advance in
    topological order of ``delay_steps == 0`` edges (which pass current-step outputs
    with exact ``0.0 ms`` lag), and multi-substep observables are aggregated via each
    node's ``output_reducers`` (default ``"mean"`` across substeps).

    ``coupling_order=1`` (default) uses sequential macro-step coupling.
    ``coupling_order=2`` uses symmetric Strang half-step splitting (forward sweep
    over nodes by ``dt/2``, then reverse sweep by ``dt/2``).
    """
    if coupling_order not in (1, 2):
        raise ValueError(f"coupling_order must be 1 or 2, got {coupling_order!r}")
    n_macro_steps = _require_non_negative_int(n_macro_steps, "n_macro_steps")
    substeps = _validate_graph(nodes, edges, dt_macro_ms, strict_units)
    node_list = _toposort_zero_delay_nodes(list(nodes), list(edges))
    node_map = {n.name: n for n in node_list}
    edge_list = list(edges)
    edge_params = params.get("edges", {})

    ext_arrs: dict[str, dict[str, jax.Array]] = {}
    for node_name, inp_dict in external_inputs.items():
        if node_name not in node_map:
            raise ValueError(f"external_inputs references unknown node {node_name!r}")
        validated_dict: dict[str, jax.Array] = {}
        for k, v in inp_dict.items():
            arr = jnp.asarray(v)
            if arr.ndim < 1:
                raise ValueError(
                    f"external_inputs[{node_name!r}][{k!r}] must have ndim >= 1, got shape {arr.shape}"
                )
            if arr.shape[0] != n_macro_steps:
                raise ValueError(
                    f"external_inputs[{node_name!r}][{k!r}] leading dimension must equal "
                    f"n_macro_steps={n_macro_steps}, got {arr.shape[0]}"
                )
            validated_dict[k] = arr
        ext_arrs[node_name] = validated_dict

    edges_to: dict[str, list[tuple[int, CouplingEdge]]] = {n.name: [] for n in node_list}
    for idx, e in enumerate(edge_list):
        edges_to[e.dst].append((idx, e))

    # Probe initial observables at t=0 via a dry single-substep shape inference
    init_states = {n.name: n.init_state for n in node_list}
    default_dtype = jnp.float64 if jax.config.read("jax_enable_x64") else jnp.float32
    probe_obs: dict[str, dict[str, jax.Array]] = {}
    probe_obs_vals: dict[str, dict[str, jax.Array]] = {}

    def _build_probe_inputs(
        n: SubsystemNode, *, fill_missing_delayed: bool
    ) -> tuple[dict[str, jax.Array], set[str], set[str]]:
        ext_n = {
            k: v[0] if n_macro_steps > 0 else jnp.zeros(v.shape[1:], dtype=v.dtype)
            for k, v in ext_arrs.get(n.name, {}).items()
        }
        missing_delayed: set[str] = set()
        missing_zero_delay: set[str] = set()
        for _, e in edges_to[n.name]:
            if e.dst_key in ext_n:
                continue
            if e.src in probe_obs and e.src_key in probe_obs[e.src]:
                ep = edge_params.get(f"{e.src}->{e.dst}:{e.src_key}->{e.dst_key}", params)
                # Use the actual t=0 source output for zero-delay edges so dry shape
                # inference does not feed an unphysical 0.0 (e.g. multiplicative scale).
                src_val = (
                    probe_obs_vals[e.src][e.src_key]
                    if (e.delay_steps == 0 and coupling_order == 1)
                    else probe_obs[e.src][e.src_key]
                )
                ext_n[e.dst_key] = jnp.zeros_like(e.transform_fn(src_val, ep)) if e.delay_steps >= 1 else e.transform_fn(src_val, ep)
            elif e.src in probe_obs:
                raise KeyError(
                    f"CouplingEdge {e.src}->{e.dst} references missing src_key {e.src_key!r} "
                    f"(available: {sorted(probe_obs[e.src])})"
                )
            elif e.delay_steps >= 1:
                missing_delayed.add(e.dst_key)
                if fill_missing_delayed:
                    ext_n[e.dst_key] = jnp.zeros((), dtype=default_dtype)
            else:
                missing_zero_delay.add(e.dst_key)
        return ext_n, missing_delayed, missing_zero_delay

    pending = list(node_list)
    needs_reprobe: set[str] = set()
    while pending:
        # 1. Probe nodes whose incoming edge sources are already known.
        ready_next: list[SubsystemNode] = []
        progressed = False
        for n in pending:
            ext_n, missing_delayed, missing_zero_delay = _build_probe_inputs(n, fill_missing_delayed=False)
            if missing_delayed or missing_zero_delay:
                ready_next.append(n)
                continue
            _, obs0 = n.step_fn(n.init_state, ext_n, n.dt_ms, params.get(n.name, {}))
            probe_obs_vals[n.name] = obs0
            probe_obs[n.name] = {k: jnp.zeros_like(val) for k, val in obs0.items()}
            progressed = True
        if progressed:
            pending = ready_next
            continue
        # 2. Try zero-delay-ready nodes with unprobed delayed edges without placeholders (supports inp.get()).
        still_pending: list[SubsystemNode] = []
        for n in ready_next:
            ext_n, missing_delayed, missing_zero_delay = _build_probe_inputs(n, fill_missing_delayed=False)
            if missing_zero_delay:
                still_pending.append(n)
                continue
            try:
                _, obs0 = n.step_fn(n.init_state, ext_n, n.dt_ms, params.get(n.name, {}))
            except KeyError as exc:
                if exc.args and exc.args[0] in missing_delayed:
                    still_pending.append(n)
                    continue
                raise
            probe_obs_vals[n.name] = obs0
            probe_obs[n.name] = {k: jnp.zeros_like(val) for k, val in obs0.items()}
            needs_reprobe.add(n.name)
            progressed = True
        if progressed:
            pending = still_pending
            continue
        # 3. Break mutual delayed cycles by probing zero-delay-ready nodes with placeholders,
        #    then loop back to pass 1 so their zero-delay consumers receive real outputs.
        next_pending: list[SubsystemNode] = []
        for n in still_pending:
            ext_n, _, missing_zero_delay = _build_probe_inputs(n, fill_missing_delayed=True)
            if missing_zero_delay:
                next_pending.append(n)
                continue
            _, obs0 = n.step_fn(n.init_state, ext_n, n.dt_ms, params.get(n.name, {}))
            probe_obs_vals[n.name] = obs0
            probe_obs[n.name] = {k: jnp.zeros_like(val) for k, val in obs0.items()}
            needs_reprobe.add(n.name)
        pending = next_pending

    if needs_reprobe:
        for n in node_list:
            if n.name not in needs_reprobe and any(
                e.delay_steps == 0 and e.src in needs_reprobe for _, e in edges_to[n.name]
            ):
                needs_reprobe.add(n.name)
            if n.name in needs_reprobe:
                ext_n, _, _ = _build_probe_inputs(n, fill_missing_delayed=False)
                _, obs0 = n.step_fn(n.init_state, ext_n, n.dt_ms, params.get(n.name, {}))
                probe_obs_vals[n.name] = obs0
                probe_obs[n.name] = {k: jnp.zeros_like(val) for k, val in obs0.items()}

    if n_macro_steps == 0:
        empty_hist = {
            n.name: {k: jnp.zeros((0, *val.shape), dtype=val.dtype) for k, val in probe_obs[n.name].items()}
            for n in node_list
        }
        return init_states, empty_hist

    # Previous-step macro outputs for symmetric Strang midpoint coupling (coupling_order=2)
    prev_obs0 = {n.name: dict(probe_obs[n.name]) for n in node_list}
    # Ring buffers for delayed edges (delay_steps >= 1): shape (delay_steps, *obs_shape)
    ring_buffers = [
        jnp.zeros((max(1, e.delay_steps), *probe_obs[e.src][e.src_key].shape), dtype=probe_obs[e.src][e.src_key].dtype)
        for e in edge_list
    ]
    step_idx0 = jnp.asarray(0, dtype=jnp.int32)

    def _macro_step(carry: tuple[dict[str, Any], list[jax.Array], jax.Array, dict[str, dict[str, jax.Array]]], t_idx: jax.Array):
        states, rings, step_idx, prev_obs = carry
        edge_params = params.get("edges", {})

        next_states: dict[str, Any] = {}
        macro_obs: dict[str, dict[str, jax.Array]] = {}
        def _advance_node(n, n_inp, st, dt_step):
            n_sub = substeps[n.name]
            n_params = params.get(n.name, {})
            if n_sub == 1:
                return n.step_fn(st, n_inp, dt_step, n_params)

            def _sub_body(s_carry, _):
                s_next, o_next = n.step_fn(s_carry, n_inp, dt_step, n_params)
                return s_next, o_next

            st_out, obs_stack = jax.lax.scan(_sub_body, st, None, length=n_sub)
            obs_out = {}
            for k, arr in obs_stack.items():
                red = n.output_reducers.get(k, "mean")
                if red == "mean":
                    obs_out[k] = jnp.mean(arr, axis=0)
                elif red == "sum":
                    obs_out[k] = jnp.sum(arr, axis=0)
                else:
                    obs_out[k] = arr[-1]
            return st_out, obs_out

        def _gather_inputs(n, obs_map):
            n_inp: dict[str, jax.Array] = {}
            for k, arr in ext_arrs.get(n.name, {}).items():
                n_inp[k] = arr[t_idx]
            for idx, e in edges_to[n.name]:
                if e.delay_steps == 0:
                    raw_val = obs_map[e.src][e.src_key]
                else:
                    read_slot = step_idx % e.delay_steps
                    raw_val = rings[idx][read_slot]
                ep = edge_params.get(f"{e.src}->{e.dst}:{e.src_key}->{e.dst_key}", params)
                val = e.transform_fn(raw_val, ep)
                if e.dst_key in n_inp:
                    n_inp[e.dst_key] = n_inp[e.dst_key] + val
                else:
                    n_inp[e.dst_key] = val
            return n_inp

        if coupling_order == 2:
            # Symmetric Strang splitting: half-step forward (using midpoint/prev obs), then half-step backward
            cur_states = dict(states)
            cur_obs = {n.name: dict(prev_obs[n.name]) for n in node_list}
            obs_first: dict[str, dict[str, jax.Array]] = {}
            # First half-step in forward topological order
            for n in node_list:
                n_inp = _gather_inputs(n, cur_obs)
                st_half, obs_half = _advance_node(n, n_inp, cur_states[n.name], 0.5 * n.dt_ms)
                cur_states[n.name] = st_half
                cur_obs[n.name] = obs_half
                obs_first[n.name] = obs_half
            # Second half-step in reverse topological order (reads updated midpoint obs)
            next_prev_obs: dict[str, dict[str, jax.Array]] = {}
            for n in reversed(node_list):
                n_inp = _gather_inputs(n, cur_obs)
                st_full, obs_full = _advance_node(n, n_inp, cur_states[n.name], 0.5 * n.dt_ms)
                next_states[n.name] = st_full
                next_prev_obs[n.name] = obs_full
                combined_obs: dict[str, jax.Array] = {}
                half_obs = obs_first[n.name]
                for k, val_full in obs_full.items():
                    red = n.output_reducers.get(k, "mean")
                    if red == "sum":
                        # Conserve extensive quantities across both half-steps
                        combined_obs[k] = half_obs[k] + val_full
                    elif red == "mean":
                        combined_obs[k] = 0.5 * (half_obs[k] + val_full)
                    else:
                        combined_obs[k] = val_full
                macro_obs[n.name] = combined_obs
        else:
            for n in node_list:
                n_inp = _gather_inputs(n, macro_obs)
                st, obs = _advance_node(n, n_inp, states[n.name], n.dt_ms)
                next_states[n.name] = st
                macro_obs[n.name] = obs
            next_prev_obs = macro_obs

        # Write current macro outputs into delayed ring buffers at step_idx % delay_steps
        next_rings: list[jax.Array] = []
        for idx, e in enumerate(edge_list):
            if e.delay_steps == 0:
                next_rings.append(rings[idx])
            else:
                write_slot = step_idx % e.delay_steps
                next_rings.append(rings[idx].at[write_slot].set(macro_obs[e.src][e.src_key]))

        return (next_states, next_rings, step_idx + 1, next_prev_obs), macro_obs

    (final_states, _, _, _), history = jax.lax.scan(
        _macro_step,
        (init_states, ring_buffers, step_idx0, prev_obs0),
        jnp.arange(n_macro_steps, dtype=jnp.int32),
    )
    return final_states, history


def hdp_rule_to_subsystem_node(
    name: str,
    rule_name: str,
    *,
    dt_ms: float,
    n_neurons: int = 1,
    n_edges: int = 1,
    pre: jax.Array | None = None,
    post: jax.Array | None = None,
    init_aux: jax.Array | None = None,
    init_w: jax.Array | None = None,
    init_H: jax.Array | None = None,
    exc_mask: jax.Array | None = None,
    output_units: dict[str, str] | None = None,
    input_units: dict[str, str] | None = None,
    seed: int = 0,
    dtype: Any = None,
) -> SubsystemNode:
    """Lift a registered H-State rule (``HDPRuleDescriptor``) into a ``SubsystemNode``.

    Carries ``H``, ``aux``, ``w``, ``drive_bias``, ``prev_spikes``, and a split PRNG
    ``key`` in state, and exposes ``H_mean``, ``w_mean``, ``drive_bias_mean``, and all
    declared ``aux_coords`` as observables. Inputs match ``desc.default_params`` keys
    plus ``spikes`` and ``v_mV``.
    """
    if dtype is None:
        dtype = jnp.float64 if jax.config.read("jax_enable_x64") else jnp.float32
    desc, rule_step = get_hdp_rule(rule_name)
    aux_shape = expected_aux_shape(desc, n_neurons=n_neurons, n_edges=n_edges)
    h_shape = (n_neurons, *desc.h_shape)
    edge_shape = (n_edges,)
    neuron_shape = (n_neurons,)
    aux0 = jnp.zeros(aux_shape, dtype=dtype) if init_aux is None else jnp.asarray(init_aux, dtype=dtype)
    if aux0.shape != aux_shape:
        raise ValueError(f"init_aux must have shape {aux_shape}, got {aux0.shape}")
    w0 = jnp.ones(edge_shape, dtype=dtype) if init_w is None else jnp.asarray(init_w, dtype=dtype)
    if w0.shape != edge_shape:
        raise ValueError(f"init_w must have shape {edge_shape}, got {w0.shape}")
    h0 = jnp.ones(h_shape, dtype=dtype) if init_H is None else jnp.asarray(init_H, dtype=dtype)
    if h0.shape != h_shape:
        raise ValueError(f"init_H must have shape {h_shape}, got {h0.shape}")
    exc = jnp.zeros(edge_shape, dtype=bool) if exc_mask is None else jnp.asarray(exc_mask, dtype=bool)
    if exc.shape != edge_shape:
        raise ValueError(f"exc_mask must have shape {edge_shape}, got {exc.shape}")
    pre_idx = jnp.zeros(edge_shape, dtype=jnp.int32) if pre is None else jnp.asarray(pre, dtype=jnp.int32)
    if pre_idx.shape != edge_shape:
        raise ValueError(f"pre must have shape {edge_shape}, got {pre_idx.shape}")
    post_idx = jnp.zeros(edge_shape, dtype=jnp.int32) if post is None else jnp.asarray(post, dtype=jnp.int32)
    if post_idx.shape != edge_shape:
        raise ValueError(f"post must have shape {edge_shape}, got {post_idx.shape}")

    init_state = {
        "H": h0,
        "aux": aux0,
        "w": w0,
        "drive_bias": jnp.zeros(neuron_shape, dtype=dtype),
        "prev_spikes": jnp.zeros(neuron_shape, dtype=dtype),
        "key": jax.random.PRNGKey(seed),
    }

    def _step(st: dict[str, jax.Array], inp: dict[str, jax.Array], step_dt_ms: float, p: dict[str, Any]):
        merged_p = check_hdp_rule_params(rule_name, p if p is not None else {})
        for k, v in inp.items():
            if k in desc.default_params:
                merged_p[k] = v
        spikes = jnp.asarray(inp.get("spikes", jnp.zeros(neuron_shape, dtype=dtype)), dtype=dtype)
        if spikes.shape != neuron_shape:
            raise ValueError(f"inp['spikes'] must have shape {neuron_shape}, got {spikes.shape}")
        v_arr = jnp.asarray(inp.get("v_mV", jnp.zeros(neuron_shape, dtype=dtype)), dtype=dtype)
        if v_arr.shape != neuron_shape:
            raise ValueError(f"inp['v_mV'] must have shape {neuron_shape}, got {v_arr.shape}")
        key_next, subkey = jax.random.split(st["key"])
        h_n, w_n, aux_n, b_n = apply_registered_rule_update(
            descriptor=desc,
            rule_step=rule_step,
            H=st["H"],
            aux=st["aux"],
            bias=st["drive_bias"],
            v=v_arr,
            u=jnp.zeros(neuron_shape, dtype=dtype),
            spikes=spikes,
            prev_spikes=st["prev_spikes"],
            syn_state=jnp.zeros(neuron_shape, dtype=dtype),
            w=st["w"],
            pre=pre_idx,
            post=post_idx,
            exc_mask=exc,
            dt=jnp.asarray(step_dt_ms, dtype=dtype),
            n_neurons=n_neurons,
            rule_params=merged_p,
            key=subkey,
            pre_sp=None,
            rule_name=rule_name,
            dt_ms=step_dt_ms,
        )

        next_st = {
            "H": h_n,
            "aux": aux_n,
            "w": w_n,
            "drive_bias": b_n,
            "prev_spikes": spikes,
            "key": key_next,
        }
        obs: dict[str, jax.Array] = {
            "H_mean": jnp.mean(h_n),
            "w_mean": jnp.mean(w_n),
            "drive_bias_mean": jnp.mean(b_n),
        }
        if len(desc.aux_coords) == 1:
            obs[desc.aux_coords[0]] = aux_n
        else:
            for idx, coord in enumerate(desc.aux_coords):
                obs[coord] = aux_n[..., idx]
        return next_st, obs

    return SubsystemNode(
        name=name,
        step_fn=_step,
        dt_ms=dt_ms,
        init_state=init_state,
        output_units=output_units or {},
        input_units=input_units or {},
    )
