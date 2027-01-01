"""General bidirectional multirate coupling engine for heterogeneous dynamical systems."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import jax
import jax.numpy as jnp

from jaxfne.hdp_rule import HDPRuleContext, expected_aux_shape, get_hdp_rule

_VALID_REDUCERS = frozenset({"mean", "sum", "last"})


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
        if self.dt_ms <= 0.0:
            raise ValueError(f"SubsystemNode {self.name!r} dt_ms must be > 0, got {self.dt_ms}")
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
        if self.delay_steps < 0:
            raise ValueError(f"CouplingEdge delay_steps must be >= 0, got {self.delay_steps}")


def _validate_graph(
    nodes: list[SubsystemNode] | tuple[SubsystemNode, ...],
    edges: list[CouplingEdge] | tuple[CouplingEdge, ...],
    dt_macro_ms: float,
    strict_units: bool,
) -> dict[str, int]:
    if dt_macro_ms <= 0.0:
        raise ValueError(f"dt_macro_ms must be > 0, got {dt_macro_ms}")
    node_map: dict[str, SubsystemNode] = {}
    substeps: dict[str, int] = {}
    for n in nodes:
        if n.name in node_map:
            raise ValueError(f"Duplicate SubsystemNode name {n.name!r}")
        ratio = dt_macro_ms / n.dt_ms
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
    if n_macro_steps < 0:
        raise ValueError(f"n_macro_steps must be >= 0, got {n_macro_steps}")
    substeps = _validate_graph(nodes, edges, dt_macro_ms, strict_units)
    node_list = _toposort_zero_delay_nodes(list(nodes), list(edges))
    edge_list = list(edges)
    edge_params = params.get("edges", {})

    edges_to: dict[str, list[tuple[int, CouplingEdge]]] = {n.name: [] for n in node_list}
    for idx, e in enumerate(edge_list):
        edges_to[e.dst].append((idx, e))

    # Probe initial observables at t=0 via a dry single-substep shape inference
    init_states = {n.name: n.init_state for n in node_list}
    probe_obs: dict[str, dict[str, jax.Array]] = {}
    for n in node_list:
        ext_n = {
            k: v[0] if (n_macro_steps > 0 and v.shape[0] > 0) else jnp.zeros(v.shape[1:], dtype=v.dtype)
            for k, v in external_inputs.get(n.name, {}).items()
        }
        for _, e in edges_to[n.name]:
            if e.dst_key not in ext_n and e.src in probe_obs and e.src_key in probe_obs[e.src]:
                ep = edge_params.get(f"{e.src}->{e.dst}:{e.src_key}->{e.dst_key}", params)
                ext_n[e.dst_key] = jnp.zeros_like(e.transform_fn(probe_obs[e.src][e.src_key], ep))
        _, obs0 = n.step_fn(n.init_state, ext_n, n.dt_ms, params.get(n.name, {}))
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
            for k, arr in external_inputs.get(n.name, {}).items():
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
    aux0 = jnp.zeros(aux_shape, dtype=dtype) if init_aux is None else jnp.asarray(init_aux, dtype=dtype)
    w0 = jnp.ones((n_edges,), dtype=dtype) if init_w is None else jnp.asarray(init_w, dtype=dtype)
    h0 = jnp.ones((n_neurons, *desc.h_shape), dtype=dtype) if init_H is None else jnp.asarray(init_H, dtype=dtype)
    exc = jnp.zeros((n_edges,), dtype=bool) if exc_mask is None else jnp.asarray(exc_mask, dtype=bool)
    pre_idx = jnp.zeros((n_edges,), dtype=jnp.int32) if pre is None else jnp.asarray(pre, dtype=jnp.int32)
    post_idx = jnp.zeros((n_edges,), dtype=jnp.int32) if post is None else jnp.asarray(post, dtype=jnp.int32)

    init_state = {
        "H": h0,
        "aux": aux0,
        "w": w0,
        "drive_bias": jnp.zeros((n_neurons,), dtype=dtype),
        "prev_spikes": jnp.zeros((n_neurons,), dtype=dtype),
        "key": jax.random.PRNGKey(seed),
    }

    def _step(st: dict[str, jax.Array], inp: dict[str, jax.Array], step_dt_ms: float, p: dict[str, Any]):
        merged_p = dict(desc.default_params)
        merged_p.update(p)
        for k, v in inp.items():
            if k in desc.default_params:
                merged_p[k] = v
        spikes = jnp.asarray(inp.get("spikes", jnp.zeros((n_neurons,), dtype=dtype)), dtype=dtype)
        v_arr = jnp.asarray(inp.get("v_mV", jnp.zeros((n_neurons,), dtype=dtype)), dtype=dtype)
        key_next, subkey = jax.random.split(st["key"])
        ctx = HDPRuleContext(
            H=st["H"],
            aux=st["aux"],
            v=v_arr,
            u=jnp.zeros((n_neurons,), dtype=dtype),
            spikes=spikes,
            prev_spikes=st["prev_spikes"],
            syn_state=jnp.zeros((n_neurons,), dtype=dtype),
            w=st["w"],
            pre=pre_idx,
            post=post_idx,
            exc_mask=exc,
            dt=jnp.asarray(step_dt_ms, dtype=dtype),
            n_neurons=n_neurons,
            rule_params=merged_p,
            key=subkey,
            dt_ms=step_dt_ms,
        )
        upd = rule_step(ctx)
        dt_arr = jnp.asarray(step_dt_ms, dtype=dtype)
        h_n = st["H"] + dt_arr * upd.dH + (upd.jH if upd.jH is not None else 0.0)
        aux_n = st["aux"] + (dt_arr * upd.d_aux if upd.d_aux is not None else 0.0) + (upd.j_aux if upd.j_aux is not None else 0.0)
        w_n = st["w"]
        b_n = st["drive_bias"]
        if upd.d_theta:
            if "edge_weight" in upd.d_theta:
                w_n = w_n + dt_arr * upd.d_theta["edge_weight"]
            if "drive_bias" in upd.d_theta:
                b_n = b_n + dt_arr * upd.d_theta["drive_bias"]
        if upd.j_theta:
            if "edge_weight" in upd.j_theta:
                w_n = w_n + upd.j_theta["edge_weight"]
            if "drive_bias" in upd.j_theta:
                b_n = b_n + upd.j_theta["drive_bias"]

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
