"""General bidirectional multirate coupling engine for heterogeneous dynamical systems."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class SubsystemNode:
    """A dynamical subsystem advancing on its own time step ``dt_ms``."""

    name: str
    step_fn: Callable[[Any, dict[str, jax.Array], float, dict[str, Any]], tuple[Any, dict[str, jax.Array]]]
    dt_ms: float
    init_state: Any
    output_units: dict[str, str] = field(default_factory=dict)
    input_units: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("SubsystemNode.name must be non-empty")
        if self.dt_ms <= 0.0:
            raise ValueError(f"SubsystemNode {self.name!r} dt_ms must be > 0, got {self.dt_ms}")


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


def simulate_coupled_system(
    nodes: list[SubsystemNode] | tuple[SubsystemNode, ...],
    edges: list[CouplingEdge] | tuple[CouplingEdge, ...],
    params: dict[str, Any],
    external_inputs: dict[str, dict[str, jax.Array]],
    n_macro_steps: int,
    dt_macro_ms: float,
    *,
    strict_units: bool = True,
) -> tuple[dict[str, Any], dict[str, dict[str, jax.Array]]]:
    """Simulate a heterogeneous multirate coupled system in one differentiable ``jax.lax.scan``.

    At each macro step ``t``, delayed edge buffers provide ZOH inputs to every node,
    each node advances ``n_sub = dt_macro_ms / node.dt_ms`` internal substeps, and
    macro-step outputs are pushed into edge ring buffers for subsequent macro steps.
    """
    substeps = _validate_graph(nodes, edges, dt_macro_ms, strict_units)
    node_list = list(nodes)
    edge_list = list(edges)

    # Probe initial observables at t=0 via a dry single-substep shape inference
    init_states = {n.name: n.init_state for n in node_list}
    probe_obs: dict[str, dict[str, jax.Array]] = {}
    for n in node_list:
        ext_n = {k: v[0] for k, v in external_inputs.get(n.name, {}).items()}
        _, obs0 = n.step_fn(n.init_state, ext_n, n.dt_ms, params.get(n.name, {}))
        probe_obs[n.name] = {k: jnp.zeros_like(val) for k, val in obs0.items()}

    # Initialize ring buffers: shape (delay_steps + 1, *obs_shape) per edge
    ring_buffers = [
        jnp.zeros((e.delay_steps + 1, *probe_obs[e.src][e.src_key].shape), dtype=probe_obs[e.src][e.src_key].dtype)
        for e in edge_list
    ]
    step_idx0 = jnp.asarray(0, dtype=jnp.int32)

    def _macro_step(carry: tuple[dict[str, Any], list[jax.Array], jax.Array], t_idx: jax.Array):
        states, rings, step_idx = carry

        # Gather ZOH coupled inputs for each destination node from ring buffers
        # Before pushing new macro outputs, buffer slot for delay d is (step_idx - d) % (d + 1)
        # Note: for delay_steps == 0, the edge uses the previous macro step's output (1-step ZOH causality).
        dst_inputs: dict[str, dict[str, jax.Array]] = {n.name: {} for n in node_list}
        for n in node_list:
            for k, arr in external_inputs.get(n.name, {}).items():
                dst_inputs[n.name][k] = arr[t_idx]

        edge_params = params.get("edges", {})
        for idx, e in enumerate(edge_list):
            buf_len = e.delay_steps + 1
            read_slot = (step_idx - e.delay_steps) % buf_len
            raw_val = rings[idx][read_slot]
            ep = edge_params.get(f"{e.src}->{e.dst}:{e.src_key}->{e.dst_key}", params)
            val = e.transform_fn(raw_val, ep)
            if e.dst_key in dst_inputs[e.dst]:
                dst_inputs[e.dst][e.dst_key] = dst_inputs[e.dst][e.dst_key] + val
            else:
                dst_inputs[e.dst][e.dst_key] = val

        # Advance each subsystem by its integer substep count
        next_states: dict[str, Any] = {}
        macro_obs: dict[str, dict[str, jax.Array]] = {}
        for n in node_list:
            n_sub = substeps[n.name]
            n_params = params.get(n.name, {})
            n_inp = dst_inputs[n.name]
            st = states[n.name]
            if n_sub == 1:
                st, obs = n.step_fn(st, n_inp, n.dt_ms, n_params)
            else:
                def _sub_body(s_carry, _):
                    s_next, o_next = n.step_fn(s_carry[0], n_inp, n.dt_ms, n_params)
                    return (s_next, o_next), None

                (st, obs), _ = jax.lax.scan(_sub_body, (st, probe_obs[n.name]), None, length=n_sub)
            next_states[n.name] = st
            macro_obs[n.name] = obs

        # Write current macro outputs into ring buffers at (step_idx + 1) % buf_len
        next_rings: list[jax.Array] = []
        next_step = step_idx + 1
        for idx, e in enumerate(edge_list):
            buf_len = e.delay_steps + 1
            write_slot = next_step % buf_len
            next_rings.append(rings[idx].at[write_slot].set(macro_obs[e.src][e.src_key]))

        return (next_states, next_rings, next_step), macro_obs

    (final_states, _, _), history = jax.lax.scan(
        _macro_step,
        (init_states, ring_buffers, step_idx0),
        jnp.arange(n_macro_steps, dtype=jnp.int32),
    )
    return final_states, history
