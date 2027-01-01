"""Model.simulate() and its supporting kernel-dispatch, stimulus-schedule
resolution, batch/trial/condition wrappers, and HDP diagnostics accessors.

Split out of ``jaxfne/_model.py`` (Phase 2 defragmentation, 2026-07-20, part
of the 0.4.8-0.4.48 roadmap's Defragmentation wave 1). Every function here
takes the ``Model`` instance as an explicit first argument named ``self``
(matching the original method signatures exactly, since these were methods
before the split) -- ``jaxfne/_model.py``'s ``Model`` class delegates to
these as thin wrapper methods. Import from ``jaxfne.core`` or
``jaxfne._model``, not this module, unless working on the split itself.
"""

from __future__ import annotations

import numbers
import threading
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence

import jax
import jax.numpy as jnp
import numpy as _np_host

if TYPE_CHECKING:
    from ._model import Model

from .emitters import (
    EdgeList,
    IzhikevichParams,
    IZHIKEVICH_UPDATE_ORDERS,
    _require_net_m_zero_noise,
    simulate_edge_recurrent_izhikevich,
    simulate_edge_recurrent_izhikevich_homeostatic,
    simulate_edge_recurrent_izhikevich_hdp,
    simulate_eig_izhikevich,
    simulate_receptor_exponential_izhikevich,
)
from .emitters_homeostatic_ei import HomeostaticEIParams, simulate_homeostatic_ei
from .emitters_adex import AdExParams, simulate_adex
from .emitters_adex2comp import AdEx2CompParams, simulate_adex2comp, simulate_adex2comp_hdp_registered
from .emitters_hh import HHParams
from .emitters_lif import LIFNetworkParams
from .emitters_rate import RateNetworkParams
from .fields import project_laminar_sources
from .io import config_hash, json_safe
from ._noise_blocks import scan_with_noise
from .validation import _holds_tracer
from ._runtime_config import RuntimeConfig, _device_scope, _require_backend_available
from ._signals import (
    Signals,
    Simulation,
    SpikeTrainInput,
    StimulusSchedule,
    TrialBatch,
    TrialResult,
    TrialBatchResult,
    ParadigmCondition,
    Paradigm,
    _make_poisson_drive,
    resolve_poisson_drive_target,
    poisson_chunk_seed,
)
from .inputs import check_current_route_poisson_drive, refuse_poisson_drive_list
from ._model import _SOURCE_PROXY_METADATA, stimulus_schedule


def _edge_only_controller(model, runtime_cfg: RuntimeConfig, *, batch: bool = False) -> Optional[str]:
    """Name the controller that runs the edge-list kernel whatever ``recurrent_backend``
    says, or None (ISSUE_LOG P-062). Same gates as the dispatch: homeostasis always; HDP in
    ``simulate`` when a rule is engaged (``_simulate_arrays``), in ``simulate_batch`` always."""
    if getattr(runtime_cfg, "enable_homeostasis", False):
        return "homeostasis"
    if getattr(runtime_cfg, "enable_hdp", False):
        if batch:
            return "HDP"
        from .hdp_rule import hdp_is_engaged

        if hdp_is_engaged(dict(runtime_cfg.hdp_params or {}), model.params, enable_hdp=True):
            return "an engaged HDP rule"
    return None


def _has_placeholder_w(model) -> bool:
    """Edges live only in ``params["edge_list"]``; ``emitter.W`` is a placeholder."""
    emitter = model.params.get("emitter")
    return (
        emitter is not None
        and hasattr(emitter, "W")
        and hasattr(emitter, "v0")
        and emitter.W.shape[0] != emitter.v0.shape[0]
        and "edge_list" in model.params
    )


def _n_rule_edges(model) -> int:
    metadata = getattr(getattr(model, "cfg", None), "metadata", None) or {}
    rules = (metadata.get("circuit", {}) or {}).get("connections", []) or []
    return sum(int(rule.get("compiled_n_edges", 0) or 0) for rule in rules if isinstance(rule, Mapping))


def _has_finite_delays(model) -> bool:
    edges = model.params.get("edge_list")
    if edges is None:
        return False
    from .emitters import _edge_delay_steps_numpy

    host = _edge_delay_steps_numpy(edges)
    return host is not None and bool(host.size) and int(host.sum()) != 0


def _refuse_homeostasis_delays(model) -> None:
    """P-065: the homeostasis kernel has no delay path; refuse instead of dropping delays."""
    if _has_finite_delays(model):
        raise ValueError(
            "enable_homeostasis has no finite-delay path; edge delay_steps must be all zero "
            "(the homeostasis kernel would ignore the delays)"
        )


def _refuse_off_axis_laminar_depth(model) -> None:
    """P-067: the laminar proxy reads depth from global z; refuse areas posed with depth on another axis."""
    poses = ((getattr(model.cfg, "metadata", None) or {}).get("tensor_pose") or {}).get("poses") or {}
    off = {name: p["plane"] for name, p in poses.items() if p.get("plane", "xy") != "xy"}
    if off:
        raise ValueError(
            f"record_fields: the laminar field proxy reads depth from global z, but area pose(s) {off} "
            "put the area's depth on another axis; pose them plane='xy' or simulate with record_fields=False"
        )


def _resolve_recurrent_backend(
    model, runtime_cfg: RuntimeConfig, controller: Optional[str], *, continuation: bool = False,
) -> RuntimeConfig:
    """Return ``runtime_cfg`` with a concrete backend (ISSUE_LOG P-062 step 2).

    ``auto`` selects edge_list when the run needs the edge-list kernel (an edge-only
    controller, a placeholder W, the receptor kernel, rule edges, finite delays,
    full-state continuation) and dense otherwise. A ``dense`` request under an
    edge-only controller or a placeholder W is refused: the RuntimeConfig's own, or, when
    that is ``auto``, the model-level ``cfg.metadata`` one (which never selects a backend
    for an ``auto`` RuntimeConfig, as before step 2). The other edge-only conditions keep
    their own refusals downstream. ``edge_list`` passes through.
    """
    requested = runtime_cfg.recurrent_backend
    dense_request = requested if requested != "auto" else model.cfg.metadata.get("recurrent_backend")
    if dense_request == "dense":
        if controller is not None:
            _refuse_contradicted_dense_backend(dense_request, f"{controller} runs only on the edge-list kernel")
        if _has_placeholder_w(model):
            _refuse_contradicted_dense_backend(
                dense_request,
                "this model carries a placeholder dense W and its edges live only in params['edge_list']",
            )
    if requested == "auto":
        needs_edge = (
            controller is not None
            or _has_placeholder_w(model)
            or runtime_cfg.synaptic_kernel == "receptor_exponential"
            or _n_rule_edges(model) > 0
            or _has_finite_delays(model)
            or continuation
        )
        requested = "edge_list" if needs_edge else "dense"
    return replace(runtime_cfg, recurrent_backend=requested)


def resolved_recurrent_backend(model, runtime_cfg: RuntimeConfig) -> str:
    """The backend a plain ``simulate(model)`` call with ``runtime_cfg`` runs (or raises)."""
    return _resolve_recurrent_backend(model, runtime_cfg, _edge_only_controller(model, runtime_cfg)).recurrent_backend


def _refuse_contradicted_dense_backend(requested: Optional[str], reason: str) -> None:
    """Raise if the caller explicitly asked for a backend this model cannot run.

    Mirrors ``_construct_core._require_edge_list_backend`` on the simulate side.
    An absent or ``auto`` request is resolved; an explicit incompatible one is a
    contradiction, not a preference.
    """
    if requested not in (None, "auto", "edge_list"):
        raise ValueError(
            f"recurrent_backend={requested!r} cannot be realized: {reason}. Drop the "
            "explicit recurrent_backend (auto then selects edge_list), or set "
            "recurrent_backend='edge_list'."
        )


def _refuse_dense_receptor_kernel(runtime_cfg: RuntimeConfig) -> None:
    """The dense kernel has no receptor path; refuse instead of ignoring the kernel."""
    if (
        runtime_cfg.recurrent_backend != "edge_list"
        and runtime_cfg.synaptic_kernel == "receptor_exponential"
    ):
        raise ValueError(
            "synaptic_kernel='receptor_exponential' runs only on "
            "recurrent_backend='edge_list'; the dense backend would ignore it"
        )


def _refuse_surrogate(runtime_cfg: RuntimeConfig, route: str) -> None:
    """P-052: the surrogate is realized on the dense Izhikevich default-order route only."""
    if getattr(runtime_cfg, "surrogate", None) is not None:
        raise ValueError(
            f"RuntimeConfig(surrogate=...) is realized on the dense Izhikevich default-order "
            f"route only; this run takes {route}. Drop the surrogate or use that route"
        )


def _refuse_event_delivery(runtime_cfg: RuntimeConfig, route: str) -> None:
    """``edge_delivery='event'`` is realized on the serial AdEx and the plain Izhikevich edge-list routes."""
    if runtime_cfg.edge_delivery != "all_edges":
        raise ValueError(
            f"RuntimeConfig(edge_delivery={runtime_cfg.edge_delivery!r}) is realized on the serial "
            "AdEx simulate route and the plain Izhikevich edge-list simulate route (exponential "
            f"kernel, no plasticity, no continuation) only; this run takes {route}. Drop "
            "edge_delivery or run Model.simulate on one of those routes"
        )


def _refuse_dense_connection_rules(model: Any, runtime_cfg: RuntimeConfig) -> None:
    """Refuse a dense run when compiled ``connections()`` rules exist.

    Rule edges are appended to ``params["edge_list"]`` at construct time; the
    dense kernel runs on ``emitter.W`` only, so it would silently drop them.
    Base-graph declarations (``within_gain``, ``p_connect`` mask, ``edge_seed``
    for the base sampling, ``feedforward_gain``/``feedback_gain``) are baked
    into ``emitter.W`` and stay accepted -- only materialized rule edges
    (``compiled_n_edges > 0``) trigger. A rule that matched no edges drops
    nothing, so it does not trigger either.
    """
    if runtime_cfg.recurrent_backend == "edge_list":
        return
    n_rule_edges = _n_rule_edges(model)
    if n_rule_edges > 0:
        raise ValueError(
            f"{n_rule_edges} edge(s) compiled from connections() rules are not "
            "carried by the dense backend (it runs on emitter.W, which the "
            "rules never touch); use recurrent_backend='edge_list' to run the "
            "declared connectivity"
        )


def _hdp_kernel_kwargs(hp: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve one shared HDP parameter contract for every execution path."""
    from ._hdp_adaptive import normalize_hdp_params_boundary

    hp = normalize_hdp_params_boundary(hp)

    def _hdp_float(key: str, default: float) -> float:
        val = hp.get(key, default)
        if isinstance(val, (bool, _np_host.bool_)):
            raise ValueError(
                f"hdp_params[{key!r}] must be a numeric float, not bool ({val!r})"
            )
        return float(val)

    return {
        "H_min": hp.get("H_min", 0.1),
        "H_max": hp.get("H_max", 10.0),
        "tau_0_ms": hp.get("tau_0_ms", 100.0),
        "alpha": hp.get("alpha", 0.0),
        "beta": hp.get("beta", 0.0),
        "gamma": hp.get("gamma", 0.0),
        "delta": hp.get("delta", 0.0),
        "C_spike": hp.get("C_spike", 0.0),
        "K_HDP": hp.get("K_HDP", 1.0),
        "K_ctrl": hp.get("K_ctrl", 0.0),
        "K_w_ctrl": hp.get("K_w_ctrl", 0.0),
        "rho_passive": hp.get("rho_passive", 0.0),
        "barrier_c": hp.get("barrier_c", 0.0),
        "barrier_d": hp.get("barrier_d", 0.0),
        "barrier_eps": hp.get("barrier_eps", 1.0e-3),
        "w_floor": hp.get("w_floor", 1.0e-3),
        "w_ceiling": hp.get("w_ceiling", 50.0),
        "v_floor": hp.get("v_floor", -150.0),
        "v_ceiling": hp.get("v_ceiling", 100.0),
        "u_abs_max": hp.get("u_abs_max", 2000.0),
        "syn_abs_max": hp.get("syn_abs_max", 1.0e4),
        "H_boost_gain": hp.get("H_boost_gain", 0.0),
        "size_scale_by_cell_type": hp.get("size_scale_by_cell_type"),
        "size_scale_override": hp.get("size_scale_override"),
        "noise_scale": hp.get("noise_scale"),
        "hdp_rule": hp.get("hdp_rule", "signed_linear"),
        "h_state_dim": hp.get("h_state_dim", 1),
        "h_state_locality": hp.get("h_state_locality"),
        "h_state_readout": hp.get("h_state_readout"),
        "h_state_coupling": hp.get("h_state_coupling"),
        "controller_B": hp.get("controller_B"),
        "controller_lambda": hp.get("controller_lambda", 0.45),
        "controller_tau_H_s": hp.get("controller_tau_H_s", 0.2),
        "controller_tau_theta_s": hp.get("controller_tau_theta_s", 2.0),
        "controller_rate_setpoint_E_hz": hp.get("controller_rate_setpoint_E_hz"),
        "controller_rate_setpoint_I_hz": hp.get("controller_rate_setpoint_I_hz"),
        "controller_theta_S_init": hp.get("controller_theta_S_init"),
        "m_ei_edge_mask": hp.get("m_ei_edge_mask"),
        "e_neuron_mask": hp.get("e_neuron_mask"),
        "theta_m_EI_bounds": hp.get("theta_m_EI_bounds", (0.1, 5.0)),
        "theta_eta_a_bounds": hp.get("theta_eta_a_bounds", (0.25, 4.0)),
        "record_dH_components": bool(hp.get("record_dH_components", False)),
        "record_edge_current": bool(hp.get("record_edge_current", False)),
        "record_weight_trace": bool(hp.get("record_weight_trace", True)),
        "record_stride": hp.get("record_stride", 1),
        "record_h_subset": hp.get("record_h_subset", None),
        "record_w_subset": hp.get("record_w_subset", None),
        "enable_boundary_stabilization": bool(hp.get("enable_boundary_stabilization", False)),
        "tau_r_s": _hdp_float("tau_r_s", 0.3),
        "tau_H_E_s": _hdp_float("tau_H_E_s", 4.0),
        "tau_H_I_s": _hdp_float("tau_H_I_s", 1.0),
        "K_H": _hdp_float("K_H", 0.1),
        "g_H": _hdp_float("g_H", 0.22),
        "k_L": _hdp_float("k_L", 1.0),
        "k_H": _hdp_float("k_H", 1.0),
        "beta_softplus": _hdp_float("beta_softplus", 25.0),
        "r_L": _hdp_float("r_L", 0.5),
        "r_H": _hdp_float("r_H", 20.0),
        "r_bar_init": hp.get("r_bar_init", 8.0),
        "record_boundary_components": bool(hp.get("record_boundary_components", False)),
        "plasticity_mask": hp.get("plasticity_mask"),
    }


def _storage(arr, runtime_cfg: RuntimeConfig):
    """Cast a recorded float array to the storage dtype (bfloat16 is storage only).

    The dynamics integrate at ``compute_dtype``; only a bfloat16 run changes here, and
    only its float arrays. Integer and bool arrays, and every other dtype, pass through.
    """
    if runtime_cfg.actual_dtype != "bfloat16":
        return arr
    if not jnp.issubdtype(jnp.asarray(arr).dtype, jnp.floating):
        return arr
    return jnp.asarray(arr).astype(runtime_cfg.jnp_dtype)


def _store_field(field, runtime_cfg: RuntimeConfig):
    """Cast the proxy readouts of a FieldOutput to the storage dtype; kernel and geometry stay."""
    if field is None or runtime_cfg.actual_dtype != "bfloat16":
        return field
    return replace(
        field,
        source_proxy=_storage(field.source_proxy, runtime_cfg),
        phi_e_proxy=_storage(field.phi_e_proxy, runtime_cfg),
        csd_proxy=_storage(field.csd_proxy, runtime_cfg),
        lfp_proxy=_storage(field.lfp_proxy, runtime_cfg),
    )


def _chain_noise_schedule(key, n_steps, n_neurons, jnp_dtype, base_seed=None, member_counts=None):
    """Chain-consistent unit-noise schedule, ensemble-aware (0.5.4 item 1).

    Non-ensemble (``member_counts`` None): the 0.5.3 chain schedule from
    ``key``, bit-identical to prior behavior. Ensemble
    (``metadata["ensemble"]["model_sizes"]``): member ``m``'s block is the
    schedule of ``PRNGKey(ensemble_member_seed(base_seed, m, n))``, so
    member ``m``'s slice of an ensemble run equals a solo run of that
    member with the derived seed, exactly. Size mismatch fails closed.

    Large runs of at least two noise blocks return a ``NoiseChain`` (per-step keys only; the kernels
    draw each block of rows inside their time scan, bit-identical to the dense rows); shorter runs
    and small ones (``draws_in_blocks``) return the dense ``(n_steps, n_neurons)`` array.
    """
    from ._noise_blocks import chain_noise, draws_in_blocks

    chain = chain_noise(key, n_steps, n_neurons, jnp_dtype, base_seed, member_counts)
    return chain if draws_in_blocks(n_steps, n_neurons) else chain.dense()


def _ensemble_member_counts(model) -> "list[int] | None":
    """Return ``metadata["ensemble"]["model_sizes"]`` or None (plain model)."""
    from ._pipeline import _ensemble_counts_of_model

    return _ensemble_counts_of_model(model)


def _refuse_gaussian_drive_family(self: "Model", sim: Simulation) -> None:
    """Refuse ``gaussian_drive`` on every emitter family but Izhikevich, naming it."""
    if getattr(sim, "gaussian_drive", None) is None:
        return
    emitter = self.params["emitter"]
    if isinstance(emitter, IzhikevichParams):
        return
    route = {
        AdExParams: "adex",
        AdEx2CompParams: "adex2comp",
        HHParams: "hh",
        LIFNetworkParams: "lif",
        RateNetworkParams: "rate",
        HomeostaticEIParams: "homeostatic_ei",
    }.get(type(emitter), "jansen_rit" if type(emitter).__name__ == "JansenRitColumnParams" else type(emitter).__name__)
    raise ValueError(
        "Simulation.gaussian_drive is realized only on the Izhikevich construct routes; "
        f"emitter route {route!r} takes no noise_scale -- drop gaussian_drive or use the "
        "izhikevich family"
    )


def _refuse_background_noise_family(self: "Model", sim: Simulation) -> None:
    """Refuse ``background_noise`` (caller or preset) on every emitter family but Izhikevich."""
    declared = (
        "Simulation.background_noise"
        if getattr(sim, "background_noise", None) is not None
        else "the preset's background_noise"
        if (getattr(self.cfg, "metadata", None) or {}).get("background_noise") is not None
        else None
    )
    if declared is None or isinstance(self.params["emitter"], IzhikevichParams):
        return
    raise ValueError(
        f"{declared} is realized only on the Izhikevich construct routes; emitter "
        f"{type(self.params['emitter']).__name__} takes no event-current drive"
    )


def _gaussian_noise_for_route(
    self: "Model", sim: Simulation, runtime_cfg: RuntimeConfig
) -> "Optional[_np_host.ndarray]":
    """Per-cell ``noise_scale`` that realizes ``sim.gaussian_drive``, or None.

    Raises every refusal the declaration needs on the Izhikevich routes: no
    other ``noise_scale`` may be declared on the run, and the mapping must name
    exactly the model's cell types.
    """
    decl = getattr(sim, "gaussian_drive", None)
    if decl is None:
        return None
    if runtime_cfg.hdp_params and "noise_scale" in runtime_cfg.hdp_params:
        raise ValueError(
            "Simulation.gaussian_drive is refused together with "
            "hdp_params['noise_scale']: both set the stochastic-current coefficient; "
            "declare one"
        )
    if getattr(runtime_cfg, "enable_homeostasis", False) and "noise_scale" in dict(
        runtime_cfg.homeostasis_params or {}
    ):
        raise ValueError(
            "Simulation.gaussian_drive is refused together with "
            "homeostasis_params['noise_scale']: both set the stochastic-current "
            "coefficient; declare one"
        )
    emitter = self.params["emitter"]
    labels = tuple(str(lbl) for lbl in emitter.labels)
    model_types = sorted(set(labels))
    stds = decl["std_by_cell_type"]
    missing = [t for t in model_types if t not in stds]
    unknown = sorted(str(k) for k in stds if k not in model_types)
    if missing:
        raise ValueError(
            f"Simulation.gaussian_drive std_by_cell_type misses model cell type(s) "
            f"{missing}; the model's cell types are {model_types}"
        )
    if unknown:
        raise ValueError(
            f"Simulation.gaussian_drive std_by_cell_type names unknown cell type(s) "
            f"{unknown}; the model's cell types are {model_types}"
        )
    return _np_host.asarray([float(stds[lbl]) for lbl in labels], dtype=_np_host.float64)


def _gaussian_cache_suffix(gauss) -> tuple:
    """Compile-cache key part for a per-cell gaussian ``noise_scale`` (empty if undeclared)."""
    if gauss is None:
        return ()
    return (("gaussian_drive", tuple(float(x) for x in gauss)),)


def _drive_cache_suffix(sched) -> tuple:
    """Compile-cache key part for the drive argument of a compiled closure.

    The closures take the drive schedule as an argument: ``None``, a float32 array and a float64
    array are separate traces of one jitted function, so each is its own cache entry (the
    recompilation guard counts per key).
    """
    if sched is None:
        return (("drive", None),)
    return (("drive", tuple(int(d) for d in sched.shape), str(sched.dtype)),)


class _CompiledCache(dict):
    """A Model's compile cache; it also holds how often each guarded key was traced in it.

    The recompilation guard counts traces per key here, not in the process-wide registry, so the
    count is freed with the Model and a new Model's cache starts at zero. Not a pytree leaf, not
    hashed; a shallow copy that shares the cache shares the counts, a deep copy copies them.
    """

    __slots__ = ("compile_counts",)

    def __init__(self) -> None:
        super().__init__()
        self.compile_counts: dict[tuple, int] = {}


_SHARED_COMPILED_CACHE: dict[tuple, Any] = {}


def _clear_shared_compiled_cache() -> None:
    """Clear the module-level structural JIT cache (used by CompilationRegistry.reset)."""
    _SHARED_COMPILED_CACHE.clear()


def _pytree_structural_sig(tree) -> tuple:
    """Structural cache signature for a traced pytree (treedef + leaf shapes/dtypes)."""
    leaves, treedef = jax.tree_util.tree_flatten(tree)
    leaf_sig = tuple(
        (
            tuple(int(d) for d in x.shape) if hasattr(x, "shape") else None,
            str(x.dtype) if hasattr(x, "dtype") else type(x).__name__,
        )
        for x in leaves
    )
    return (str(treedef), leaf_sig)


def _tree_fingerprint(tree) -> tuple:
    """Hashable content fingerprint of a pytree: its structure plus each leaf by value."""
    leaves, treedef = jax.tree_util.tree_flatten(tree)
    out: list[Any] = [str(treedef)]
    for v in leaves:
        if isinstance(v, float) and v != v:
            out.append(("float", "nan"))  # NaN never equals itself; keep the key equal to itself
            continue
        if isinstance(v, (bool, int, float, str)) or v is None:
            out.append((type(v).__name__, v))  # typed: 1, True and 1.0 are different keys
            continue
        arr = _np_host.asarray(v)
        if arr.dtype == object:
            out.append(("object", type(v).__qualname__, repr(v)))
        else:
            out.append(("array", arr.shape, str(arr.dtype), hash(arr.tobytes())))
    return tuple(out)


def _private_copy(tree):
    """A copy of the mutable containers in ``tree`` (dicts, lists, tuples, NumPy arrays).

    A compiled function kept for reuse reads the values it closed over each time JAX traces it
    again. It must not close over the caller's own containers: an in-place edit by the caller would
    reach an entry that was keyed by the old values.
    """
    if isinstance(tree, dict):
        return {k: _private_copy(v) for k, v in tree.items()}
    if isinstance(tree, list):
        return [_private_copy(v) for v in tree]
    if isinstance(tree, tuple):
        copied = [_private_copy(v) for v in tree]
        return type(tree)(*copied) if hasattr(tree, "_fields") else tuple(copied)
    if isinstance(tree, _np_host.ndarray):
        return tree.copy()
    return tree


_HOST_ONLY_SIM_FIELDS = frozenset({"runtime", "record_sources", "record_fields"})
_HOST_ONLY_RUNTIME_FIELDS = frozenset({"recompilation_guard", "jit"})


def _call_cache_suffix(sim, runtime_cfg, member_base_seed=None) -> tuple:
    """Compile-cache key part for the per-call values a compiled closure reads untraced.

    The closures capture ``Simulation`` and ``RuntimeConfig`` fields (``dt_ms``, drives, hdp and
    homeostasis parameters, plasticity masks) and, for ensemble models, the member base seed; a key
    without them replays a closure built for other values. Every ``seed`` entry is left out, at any
    depth (``Simulation.seed``, a ``poisson_drive`` or ``background_noise`` seed): seeds reach the
    kernels through the traced PRNG key or through host-built drive arrays passed as traced
    arguments, so calls that differ only by seeds compile once. Host-only flags (``record_sources``,
    ``record_fields``, ``recompilation_guard``, ``jit``) are also omitted because they are consumed
    outside the compiled closure. ``hdp_rule_params`` is keyed whole:
    its keys belong to the registered rule, the closure captures every one of them, and a rule
    parameter named ``seed`` is a value like any other.
    """
    sim_values = {k: v for k, v in _without_seeds(sim).items() if k not in _HOST_ONLY_SIM_FIELDS}
    runtime_values = {
        k: v for k, v in _without_seeds(runtime_cfg).items() if k not in _HOST_ONLY_RUNTIME_FIELDS
    }
    return (("call", _tree_fingerprint(sim_values), _tree_fingerprint(runtime_values),
             member_base_seed),)


def _without_seeds(value):
    """``value`` with every ``seed`` key or dataclass field removed, recursively (dataclasses become dicts).

    The value under ``hdp_rule_params`` is kept as given (see :func:`_call_cache_suffix`).
    """
    from dataclasses import fields as _fields, is_dataclass

    if is_dataclass(value) and not isinstance(value, type):
        value = {f.name: getattr(value, f.name) for f in _fields(value)}
    if isinstance(value, Mapping):
        return {k: (v if k == "hdp_rule_params" else _without_seeds(v))
                for k, v in value.items() if k != "seed"}
    if isinstance(value, (list, tuple)) and not hasattr(value, "_fields"):
        return type(value)(_without_seeds(v) for v in value)
    return value


def _matches_hdp_default(value, default) -> bool:
    """True when an ``hdp_params`` value equals RuntimeConfig's inert default for that key."""
    if default is None:
        return value is None
    try:
        return _np_host.ndim(value) == 0 and float(value) == float(default)
    except (TypeError, ValueError):
        return False


def _refuse_unrealized_hdp_params(runtime_cfg, *, consumed: tuple, route: str) -> None:
    """P-069 (O-P069 ruled 2026-11-28: refuse): with enable_hdp off, refuse hdp_params keys
    the route does not realize. RuntimeConfig fills hdp_params with an inert default block,
    so only keys outside it, or default keys set to another value, were given by the caller.
    ``consumed`` names the keys the route reads with the flag off."""
    hp = dict(runtime_cfg.hdp_params or {})
    if getattr(runtime_cfg, "enable_hdp", False) or not hp:
        return
    default_hp = RuntimeConfig.__dataclass_fields__["hdp_params"].default_factory()
    unrealized = sorted(
        k for k, v in hp.items()
        if k not in consumed
        and not (k in default_hp and _matches_hdp_default(v, default_hp[k]))
    )
    if unrealized:
        raise ValueError(
            f"hdp_params keys {unrealized} given without enable_hdp=True are not realized "
            f"on the {route} route: they would be silently ignored; pass "
            "RuntimeConfig(enable_hdp=True) or drop them"
        )


def _noise_scale_cache_suffix(hdp_params) -> tuple:
    """Compile-cache key part for ``hdp_params['noise_scale']`` on the plain routes (empty if undeclared)."""
    if not hdp_params or "noise_scale" not in hdp_params:
        return ()
    # Local import: see _simulate_arrays' matching comment below.
    from .core import _homeostasis_params_cache_fingerprint

    return _homeostasis_params_cache_fingerprint({"noise_scale": hdp_params["noise_scale"]})


def _simulate_izhikevich_event(
    self: "Model",
    sim: Simulation,
    key: jax.Array,
    runtime_cfg: RuntimeConfig,
    edges: EdgeList,
    silence_mask: Any,
    gauss: Any,
    sched: Optional[jax.Array],
    ablation_mode: Optional[str],
    member_base_seed: Optional[int],
    member_counts: "list[int] | None",
    guard_mode: str,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """The plain Izhikevich edge-list route with ``edge_delivery='event'``.

    The delivery tables are built on the host from the concrete edges (and kept on the Model for
    the next call). Under JIT, the compiled entry lives in ``_SHARED_COMPILED_CACHE`` keyed by
    static delivery metadata and array signatures, with ``emitter`` and the delivery arrays passed
    as traced arguments. The tables' shape record goes to ``self._last_event_delivery`` for the run
    metadata.
    """
    import time

    from .emitters import (
        _izhikevich_event_plan,
        _simulate_edge_recurrent_izhikevich_event_from_plan,
    )
    from .validation import make_recompilation_guard

    emitter: IzhikevichParams = self.params["emitter"]
    if not hasattr(self, "_event_plans"):
        object.__setattr__(self, "_event_plans", {})
    plan = _izhikevich_event_plan(
        emitter, edges, runtime_cfg.compute_dtype, sim.dt_ms, cache=self._event_plans
    )
    object.__setattr__(self, "_last_event_delivery", dict(plan.info))
    # The compiled function kept in _SHARED_COMPILED_CACHE reads private copies of static inputs,
    # not the caller's containers, which the caller may edit in place.
    _entry_has_noise_scale = gauss is not None or bool(
        runtime_cfg.hdp_params and "noise_scale" in runtime_cfg.hdp_params
    )
    _entry_noise_scale = _private_copy(
        gauss
        if gauss is not None
        else runtime_cfg.hdp_params["noise_scale"]
        if _entry_has_noise_scale
        else None
    )
    _entry_member_counts = _private_copy(member_counts)
    _n_steps = int(sim.n_steps)
    _dt_ms = float(sim.dt_ms)
    _compute_dtype = runtime_cfg.compute_dtype
    _jnp_compute_dtype = runtime_cfg.jnp_compute_dtype
    _scan_unroll = runtime_cfg.scan_unroll
    _plan_n_tau = plan.n_tau
    _plan_bufsize = plan.bufsize
    _plan_delivery_spec = plan.delivery_spec

    def run(em, k, s, sm, deliv_arrs, src_pre_in, src_lag_in, decay_in):
        extra_kw: dict[str, Any] = {}
        if _entry_has_noise_scale:
            extra_kw["noise_scale"] = _entry_noise_scale
        return _simulate_edge_recurrent_izhikevich_event_from_plan(
            em,
            _n_steps,
            _dt_ms,
            k,
            dtype=_compute_dtype,
            drive_schedule=s,
            silence_mask=sm,
            noise_schedule=_chain_noise_schedule(
                k,
                _n_steps,
                em.n_neurons,
                _jnp_compute_dtype,
                member_base_seed,
                _entry_member_counts,
            ),
            n_tau=_plan_n_tau,
            bufsize=_plan_bufsize,
            src_pre=src_pre_in,
            src_lag=src_lag_in,
            decay=decay_in,
            delivery_arrays=deliv_arrs,
            delivery_spec=_plan_delivery_spec,
            unroll=_scan_unroll,
            **extra_kw,
        )[:3]

    if not runtime_cfg.resolve_jit(sim.n_steps, emitter.n_neurons):
        with _device_scope(runtime_cfg.selected_backend):
            return run(
                emitter,
                key,
                sched,
                silence_mask,
                plan.delivery_arrays,
                plan.src_pre,
                plan.src_lag,
                plan.decay,
            )
    if not hasattr(self, "_compiled_cache"):
        object.__setattr__(self, "_compiled_cache", _CompiledCache())
    Z = int(self.static.get("n_contacts", 16))
    C = int(emitter.n_neurons)
    T = int(sim.n_steps)
    silence_sig = (
        (tuple(int(d) for d in jnp.shape(silence_mask)), str(jnp.asarray(silence_mask).dtype))
        if silence_mask is not None
        else None
    )
    _mc_sig = (
        tuple(int(c) for c in _entry_member_counts)
        if _entry_member_counts is not None
        else None
    )
    _suffix = (
        _gaussian_cache_suffix(gauss)
        + _noise_scale_cache_suffix(runtime_cfg.hdp_params)
        + _call_cache_suffix(sim, runtime_cfg, member_base_seed)
        + _drive_cache_suffix(sched)
    )
    cache_key = (
        "simulate_recurrent_event",
        1,
        Z,
        C,
        T,
        runtime_cfg.actual_dtype,
        ablation_mode,
        runtime_cfg.selected_backend,
        plan.fingerprint,
        ("emitter_sig", _pytree_structural_sig(emitter)),
        ("silence_sig", silence_sig),
        ("member_counts", _mc_sig),
    ) + _suffix
    shared_key = (
        "simulate_recurrent_event",
        1,
        Z,
        C,
        T,
        runtime_cfg.actual_dtype,
        ablation_mode,
        runtime_cfg.selected_backend,
        plan.n_tau,
        plan.bufsize,
        plan.delivery_spec,
        ("emitter_sig", _pytree_structural_sig(emitter)),
        ("silence_sig", silence_sig),
        ("delivery_sig", _pytree_structural_sig(plan.delivery_arrays)),
        ("src_pre_sig", _pytree_structural_sig(plan.src_pre)),
        ("src_lag_sig", _pytree_structural_sig(plan.src_lag)),
        ("decay_sig", _pytree_structural_sig(plan.decay)),
        ("member_counts", _mc_sig),
    ) + _suffix

    def _wrap_event(
        _fn,
        _da=plan.delivery_arrays,
        _sp=plan.src_pre,
        _sl=plan.src_lag,
        _dc=plan.decay,
    ):
        return lambda em, k, s, sm: _fn(em, k, s, sm, _da, _sp, _sl, _dc)

    with _device_scope(runtime_cfg.selected_backend):
        if shared_key not in _SHARED_COMPILED_CACHE:
            guarded = make_recompilation_guard(
                run,
                name="simulate",
                recompilation_guard=guard_mode,
                B=1,
                Z=Z,
                C=C,
                T=T,
                cache_key=shared_key,
            )
            shared_fn = jax.jit(guarded)
            _SHARED_COMPILED_CACHE[shared_key] = shared_fn
            self._compiled_cache[cache_key] = _wrap_event(shared_fn)
            t0 = time.perf_counter()
            res = shared_fn(
                emitter,
                key,
                sched,
                silence_mask,
                plan.delivery_arrays,
                plan.src_pre,
                plan.src_lag,
                plan.decay,
            )
            t1 = time.perf_counter()
            if not hasattr(self, "_warmup_times"):
                object.__setattr__(self, "_warmup_times", [])
            self._warmup_times.append(t1 - t0)
            return res
        shared_fn = _SHARED_COMPILED_CACHE[shared_key]
        if cache_key not in self._compiled_cache:
            self._compiled_cache[cache_key] = _wrap_event(shared_fn)
        return shared_fn(
            emitter,
            key,
            sched,
            silence_mask,
            plan.delivery_arrays,
            plan.src_pre,
            plan.src_lag,
            plan.decay,
        )


def _simulate_arrays(
    self: "Model",
    sim: Simulation,
    key: jax.Array,
    runtime_cfg: RuntimeConfig,
    drive_schedule: Optional[jax.Array] = None,
    forced_spikes: Optional[jax.Array] = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compile and execute the underlying simulation kernel.

    This method resolves the ablation mode masks, updates parameters, and
    dispatches to either the sparse/edge-list or dense JAX simulation kernels
    with compile-time caching.

    Parameters
    ----------
    sim : Simulation
        Simulation configuration.
    key : jax.Array
        JAX PRNG key.
    runtime_cfg : RuntimeConfig
        Resolved runtime config.
    drive_schedule : jax.Array, optional
        Input drive schedule array, by default None.
    forced_spikes : jax.Array, optional
        Explicit per-neuron spike clamp from ``SpikeTrainInput``; realized
        only by the registered-rule HDP kernel, refused on every other
        route, by default None.

    Returns
    -------
    tuple[jax.Array, jax.Array, jax.Array]
        Voltages, spikes, and source currents.
    """
    from .emitters import _dtype_from_policy

    guard_mode = getattr(runtime_cfg, "recompilation_guard", "warning")

    # Local import: _resolve_homeostasis_k_gain/_homeostasis_params_cache_fingerprint
    # stay in core.py (group-6 construct-pipeline territory); Model is their only
    # caller, so deferring the import here (rather than at module top) avoids a
    # circular import with core.py's own `from ._model import Model`.
    from .core import _resolve_homeostasis_k_gain, _homeostasis_params_cache_fingerprint

    emitter: IzhikevichParams = self.params["emitter"]
    sched = drive_schedule  # None or (n_steps, n_neurons) array

    # 0.5.4 item 1: ensemble member RNG domains (None for plain models, so
    # non-ensemble behavior is untouched).
    _member_counts = _ensemble_member_counts(self)
    _member_base_seed = sim.seed if _member_counts else None

    # Build silence_mask if E_silence or I_silence is requested
    n_neurons = emitter.v0.shape[0]
    jdtype = _dtype_from_policy(runtime_cfg.compute_dtype)
    ablation_mode = getattr(sim, "ablation", None)
    # Per-cell gaussian noise_scale (None when gaussian_drive is undeclared).
    gauss = _gaussian_noise_for_route(self, sim, runtime_cfg)

    # simulate() resolved the backend (_resolve_recurrent_backend): a placeholder dense W
    # (edges only in params["edge_list"]) already runs edge_list or was refused.
    if runtime_cfg.recurrent_backend == "edge_list":
        _refuse_surrogate(runtime_cfg, "the edge_list backend")
    if runtime_cfg.enable_homeostasis or runtime_cfg.enable_hdp:
        _refuse_surrogate(runtime_cfg, "the homeostasis or HDP kernel")
    if forced_spikes is not None:
        _refuse_surrogate(runtime_cfg, "the SpikeTrainInput clamp")

    if "edge_list" in self.params:
        from .emitters import _edge_delay_steps_numpy

        _delay_host = _edge_delay_steps_numpy(self.params["edge_list"])
        if _delay_host is not None:
            if _delay_host.size and int(_delay_host.min()) < 0:
                raise ValueError("edge delay_steps must be >= 0")
            if (
                runtime_cfg.recurrent_backend != "edge_list"
                and _delay_host.size
                and int(_delay_host.sum()) != 0
            ):
                raise ValueError(
                    "recurrent_backend='dense' has no finite-delay path; "
                    "edge delay_steps must be all zero (use "
                    "recurrent_backend='edge_list' for delayed runs)"
                )

    if not hasattr(self, "_silence_masks"):
        object.__setattr__(self, "_silence_masks", {})

    # The Model keeps the masks for later calls. They are built from constants, which are tracers
    # under an outer jit unless evaluated eagerly; a kept tracer fails every later plain call.
    with jax.ensure_compile_time_eval():
        _labels_key = tuple(emitter.labels)
        _dtype_key = str(jdtype)
        if ablation_mode == "E_silence":
            _mask_key = ("E_silence", _dtype_key, _labels_key)
            if _mask_key not in self._silence_masks:
                mask_list = [0.0 if lbl.startswith("E") else 1.0 for lbl in emitter.labels]
                self._silence_masks[_mask_key] = jnp.array(mask_list, dtype=jdtype)
            silence_mask = self._silence_masks[_mask_key]
        elif ablation_mode == "I_silence":
            _mask_key = ("I_silence", _dtype_key, _labels_key)
            if _mask_key not in self._silence_masks:
                mask_list = [1.0 if lbl.startswith("E") else 0.0 for lbl in emitter.labels]
                self._silence_masks[_mask_key] = jnp.array(mask_list, dtype=jdtype)
            silence_mask = self._silence_masks[_mask_key]
        else:
            _mask_key = ("default", _dtype_key, _labels_key)
            if _mask_key not in self._silence_masks:
                self._silence_masks[_mask_key] = jnp.ones((n_neurons,), dtype=jdtype)
            silence_mask = self._silence_masks[_mask_key]

    if ablation_mode == "disconnected_null":
        if runtime_cfg.recurrent_backend == "edge_list":
            edges: EdgeList = self.params["edge_list"]
            from .emitters import edge_list_per_edge_zeros

            edges = edge_list_per_edge_zeros(edges, jdtype)
        else:
            emitter = replace(emitter, W=jnp.zeros_like(emitter.W))

    # Reset per-call homeostasis/HDP diagnostics (populated only when enabled).
    object.__setattr__(self, "_last_homeostasis_diag", None)
    object.__setattr__(self, "_last_hdp_diag", None)

    if forced_spikes is not None:
        # The clamp is scoped to the one kernel that realizes it; every
        # other route (homeostasis, legacy HDP, plain recurrent, dense)
        # refuses it here, naming the only realizing path.
        from .hdp_rule import hdp_is_engaged, is_registered_hdp_rule

        _forced_hp = dict(runtime_cfg.hdp_params or {})
        if not (
            bool(getattr(runtime_cfg, "enable_hdp", False))
            and hdp_is_engaged(_forced_hp, self.params, enable_hdp=True)
            and is_registered_hdp_rule(_forced_hp.get("hdp_rule"))
        ):
            raise ValueError(
                "SpikeTrainInput is realized only by the Izhikevich edge-list "
                "registered-rule HDP kernel (RuntimeConfig(enable_hdp=True, "
                "hdp_params={'hdp_rule': <registered rule>}); this run does "
                "not take that path"
            )

    _homeo = bool(getattr(runtime_cfg, "enable_homeostasis", False))
    # The homeostasis kernel reads no hdp_params key (its noise_scale is homeostasis_params');
    # the plain izhikevich route reads noise_scale.
    _refuse_unrealized_hdp_params(
        runtime_cfg,
        consumed=() if _homeo else ("noise_scale",),
        route="homeostasis" if _homeo else "izhikevich",
    )
    if _homeo:
        _refuse_event_delivery(runtime_cfg, "the homeostasis kernel")
        if runtime_cfg.synaptic_kernel == "receptor_exponential":
            raise ValueError(
                "enable_homeostasis is not supported with "
                "synaptic_kernel='receptor_exponential'; use the default "
                "exponential synaptic kernel."
            )
        _refuse_homeostasis_delays(self)
        # Homeostasis is sparse-edge based; edge_list always exists from construct().
        edges: EdgeList = self.params["edge_list"]
        # The compiled function below reads ``hp`` each time it is traced: a private copy, since the
        # caller may edit its own arrays and dicts in place.
        hp = _private_copy(dict(runtime_cfg.homeostasis_params or {}))
        _plastic_active = float(hp.get("eta", 0.0) or 0.0) != 0.0
        _record_w_trace = hp.get("record_weight_trace", True)
        if not isinstance(_record_w_trace, bool):
            raise TypeError(
                f"homeostasis_params['record_weight_trace'] must be bool, got {type(_record_w_trace).__name__}"
            )

        _member_counts = _ensemble_member_counts(self)
        _member_base_seed = sim.seed if _member_counts else None
        _entry_hp = _private_copy(hp)
        _entry_gauss = _private_copy(gauss)
        _entry_member_counts = _private_copy(_member_counts)
        _k_gain = _resolve_homeostasis_k_gain(hp, emitter)
        _n_steps = int(sim.n_steps)
        _dt_ms = float(sim.dt_ms)
        _compute_dtype = runtime_cfg.compute_dtype
        _jnp_compute_dtype = runtime_cfg.jnp_compute_dtype
        _scan_unroll = runtime_cfg.scan_unroll

        def _homeo_packed(em, ed, k, s, sm, k_gain_in):
            """Return (V, spikes, sources, g_bias, r_trace[, w_final, w_trace])."""
            local_edges = ed
            if ablation_mode == "disconnected_null":
                from .emitters import edge_list_per_edge_zeros

                local_edges = edge_list_per_edge_zeros(ed, jdtype)
            V, S, src, diag = simulate_edge_recurrent_izhikevich_homeostatic(
                em,
                local_edges,
                _n_steps,
                _dt_ms,
                k,
                dtype=_compute_dtype,
                drive_schedule=s,
                silence_mask=sm,
                noise_scale=_entry_gauss if _entry_gauss is not None else _entry_hp.get("noise_scale", None),
                noise_schedule=_chain_noise_schedule(
                    k,
                    _n_steps,
                    em.n_neurons,
                    _jnp_compute_dtype,
                    _member_base_seed,
                    _entry_member_counts,
                ),
                unroll=_scan_unroll,
                r_star=_entry_hp.get("r_star", 0.05),
                tau_r_ms=_entry_hp.get("tau_r_ms", 300.0),
                alpha=_entry_hp.get("alpha", 1.0),
                k_gain=k_gain_in,
                g_min=_entry_hp.get("g_min", -12.0),
                g_max=_entry_hp.get("g_max", 8.0),
                r_max=_entry_hp.get("r_max", 1.0),
                eta=_entry_hp.get("eta", 0.0),
                tau_x_ms=_entry_hp.get("tau_x_ms", 100.0),
                w_min=_entry_hp.get("w_min", -10.0),
                w_max=_entry_hp.get("w_max", 10.0),
                v_floor=_entry_hp.get("v_floor", -150.0),
                v_ceiling=_entry_hp.get("v_ceiling", 100.0),
                u_abs_max=_entry_hp.get("u_abs_max", 2000.0),
                syn_abs_max=_entry_hp.get("syn_abs_max", 1.0e4),
                record_weight_trace=_record_w_trace,
            )
            if _plastic_active:
                if _record_w_trace:
                    return V, S, src, diag["g_bias"], diag["r_trace"], diag["w_final"], diag["w_trace"]
                return V, S, src, diag["g_bias"], diag["r_trace"], diag["w_final"]
            return V, S, src, diag["g_bias"], diag["r_trace"]

        effective_jit = runtime_cfg.resolve_jit(sim.n_steps, emitter.n_neurons)
        if effective_jit:
            if not hasattr(self, "_compiled_cache"):
                object.__setattr__(self, "_compiled_cache", _CompiledCache())
            from .validation import make_recompilation_guard

            B = 1
            Z = int(self.static.get("n_contacts", 16))
            C = int(emitter.n_neurons)
            T = int(sim.n_steps)
            _silence_sig = (
                (tuple(int(d) for d in jnp.shape(silence_mask)), str(jnp.asarray(silence_mask).dtype))
                if silence_mask is not None
                else None
            )
            _mc_sig = (
                tuple(int(c) for c in _entry_member_counts)
                if _entry_member_counts is not None
                else None
            )
            cache_key = (
                "simulate_homeostatic",
                B,
                Z,
                C,
                T,
                runtime_cfg.actual_dtype,
                ablation_mode,
                runtime_cfg.selected_backend,
                _plastic_active,
                _homeostasis_params_cache_fingerprint(hp),
            ) + _gaussian_cache_suffix(gauss) + _call_cache_suffix(sim, runtime_cfg, _member_base_seed) + _drive_cache_suffix(sched)
            shared_key = cache_key + (
                ("emitter_sig", _pytree_structural_sig(emitter)),
                ("edges_sig", _pytree_structural_sig(edges)),
                ("silence_sig", _silence_sig),
                ("k_gain_sig", _pytree_structural_sig(_k_gain)),
                ("member_counts", _mc_sig),
            )
            with _device_scope(runtime_cfg.selected_backend):
                if shared_key not in _SHARED_COMPILED_CACHE:
                    import time

                    guard_name = (
                        "simulate_homeostatic_plastic"
                        if _plastic_active
                        else "simulate_homeostatic"
                    )
                    target_fn = make_recompilation_guard(
                        _homeo_packed,
                        name=guard_name,
                        recompilation_guard=guard_mode,
                        B=B,
                        Z=Z,
                        C=C,
                        T=T,
                        cache_key=shared_key,
                    )
                    shared_fn = jax.jit(target_fn)
                    _SHARED_COMPILED_CACHE[shared_key] = shared_fn
                    self._compiled_cache[cache_key] = (
                        lambda k, s, _em=emitter, _ed=edges, _sm=silence_mask, _kg=_k_gain, _fn=shared_fn: _fn(
                            _em, _ed, k, s, _sm, _kg
                        )
                    )
                    t0 = time.perf_counter()
                    result = shared_fn(emitter, edges, key, sched, silence_mask, _k_gain)
                    t1 = time.perf_counter()
                    if not hasattr(self, "_warmup_times"):
                        object.__setattr__(self, "_warmup_times", [])
                    self._warmup_times.append(t1 - t0)
                else:
                    shared_fn = _SHARED_COMPILED_CACHE[shared_key]
                    if cache_key not in self._compiled_cache:
                        self._compiled_cache[cache_key] = (
                            lambda k, s, _em=emitter, _ed=edges, _sm=silence_mask, _kg=_k_gain, _fn=shared_fn: _fn(
                                _em, _ed, k, s, _sm, _kg
                            )
                        )
                    result = shared_fn(emitter, edges, key, sched, silence_mask, _k_gain)
        else:
            with _device_scope(runtime_cfg.selected_backend):
                result = _homeo_packed(emitter, edges, key, sched, silence_mask, _k_gain)
        if _plastic_active:
            if _record_w_trace:
                V, S, src, g_bias, r_trace, w_final, w_trace = result
                _diag_payload = {
                    "g_bias": g_bias,
                    "r_trace": r_trace,
                    "w_final": w_final,
                    "w_trace": w_trace,
                }
            else:
                V, S, src, g_bias, r_trace, w_final = result
                _diag_payload = {"g_bias": g_bias, "r_trace": r_trace, "w_final": w_final}
            object.__setattr__(self, "_last_homeostasis_diag", _diag_payload)
        else:
            V, S, src, g_bias, r_trace = result
            object.__setattr__(
                self, "_last_homeostasis_diag", {"g_bias": g_bias, "r_trace": r_trace}
            )
        return V, S, src

    hp_for_gate = dict(runtime_cfg.hdp_params or {})
    enable_hdp_flag = bool(getattr(runtime_cfg, "enable_hdp", False))
    if enable_hdp_flag and runtime_cfg.synaptic_kernel == "receptor_exponential":
        raise ValueError(
            "enable_hdp is not supported with "
            "synaptic_kernel='receptor_exponential'; use the default "
            "exponential synaptic kernel."
        )
    use_hdp = enable_hdp_flag
    if use_hdp:
        from .hdp_rule import hdp_is_engaged

        use_hdp = hdp_is_engaged(hp_for_gate, self.params, enable_hdp=enable_hdp_flag)

    if use_hdp:
        _refuse_event_delivery(runtime_cfg, "the HDP kernel")
        # HDP is sparse-edge based; edge_list always exists from construct().
        edges: EdgeList = self.params["edge_list"]
        # The compiled function below reads ``hp`` each time it is traced: a private copy, since the
        # caller may edit its own nested dicts and arrays in place.
        hp = _private_copy(hp_for_gate)
        if hp.get("enable_boundary_stabilization", False):
            hp.setdefault("K_HDP", 0.0)
            hp.setdefault("K_w_ctrl", 0.0)

        from .hdp_rule import is_registered_hdp_rule

        # Optional caller-supplied initial HDP state (Model.with_hdp_initial_state).
        # Absent by default -> init_state=None, the exact prior behavior
        # (kernel's own equilibrium H=1.0, native edge weight).
        _hdp_H0 = self.params.get("hdp_initial_H")
        _hdp_w0 = self.params.get("hdp_initial_w")
        _entry_hp = _private_copy(hp)
        _entry_gauss = _private_copy(gauss)
        _entry_member_counts = _private_copy(_member_counts)
        _has_hetero_delay = (
            getattr(edges, "delay_steps", None) is not None
            and getattr(edges, "delay_storage", None) not in ("uniform", "uniform_zero")
        )
        _hetero_delay_val = edges.delay_steps if _has_hetero_delay else None
        _entry_delay_val = _private_copy(_hetero_delay_val)
        _n_steps = int(sim.n_steps)
        _dt_ms = float(sim.dt_ms)
        _compute_dtype = runtime_cfg.compute_dtype
        _jnp_compute_dtype = runtime_cfg.jnp_compute_dtype
        _scan_unroll = runtime_cfg.scan_unroll

        def _hdp_packed(em, ed, k, s, f, sm, h0_in, w0_in):
            """Return (V, spikes, sources, H_final, H_trace, w_final, w_trace).

            ``f`` is the forced-spike raster (or None): it rides a traced
            argument so repeated trials share one compilation; only its
            shape and presence sit in the static cache key.
            """
            local_edges = ed
            if _entry_delay_val is not None:
                local_edges = replace(local_edges, delay_steps=_entry_delay_val)
            if ablation_mode == "disconnected_null":
                from .emitters import edge_list_per_edge_zeros

                local_edges = edge_list_per_edge_zeros(local_edges, jdtype)
            init_state = None
            if h0_in is not None or w0_in is not None:
                _idt = _compute_dtype
                init_state = {
                    "v": em.v0.astype(_idt),
                    "u": em.u0.astype(_idt),
                    "prev_spikes": jnp.zeros_like(em.v0, dtype=_idt),
                    "syn_state": jnp.zeros((local_edges.n_edges,), dtype=_idt),
                }
                if h0_in is not None:
                    init_state["H_final"] = jnp.asarray(h0_in, dtype=_idt)
                if w0_in is not None:
                    init_state["w_final"] = jnp.asarray(w0_in, dtype=_idt)
            if is_registered_hdp_rule(_entry_hp.get("hdp_rule")):
                from ._hdp_registrable_kernel import (
                    simulate_edge_recurrent_izhikevich_hdp_registered,
                )

                V, S, src, diag = simulate_edge_recurrent_izhikevich_hdp_registered(
                    em,
                    local_edges,
                    _n_steps,
                    _dt_ms,
                    k,
                    dtype=_compute_dtype,
                    drive_schedule=s,
                    silence_mask=sm,
                    init_state=init_state,
                    hdp_rule=str(_entry_hp["hdp_rule"]),
                    hdp_rule_params=_entry_hp.get("hdp_rule_params", {}),
                    record_weight_trace=bool(_entry_hp.get("record_weight_trace", True)),
                    noise_scale=_entry_gauss if _entry_gauss is not None else _entry_hp.get("noise_scale", None),
                    noise_schedule=_chain_noise_schedule(
                        k,
                        _n_steps,
                        em.n_neurons,
                        _jnp_compute_dtype,
                        _member_base_seed,
                        _entry_member_counts,
                    ),
                    record_stride=_entry_hp.get("record_stride", 1),
                    record_h_subset=_entry_hp.get("record_h_subset", None),
                    record_w_subset=_entry_hp.get("record_w_subset", None),
                    plasticity_mask=_entry_hp.get("plasticity_mask"),
                    forced_spikes=f,
                )
            else:
                kernel_kwargs = _hdp_kernel_kwargs(_entry_hp)
                if _entry_gauss is not None:
                    kernel_kwargs["noise_scale"] = _entry_gauss
                V, S, src, diag = simulate_edge_recurrent_izhikevich_hdp(
                    em,
                    local_edges,
                    _n_steps,
                    _dt_ms,
                    k,
                    dtype=_compute_dtype,
                    drive_schedule=s,
                    silence_mask=sm,
                    init_state=init_state,
                    noise_schedule=_chain_noise_schedule(
                        k,
                        _n_steps,
                        em.n_neurons,
                        _jnp_compute_dtype,
                        _member_base_seed,
                        _entry_member_counts,
                    ),
                    unroll=_scan_unroll,
                    **kernel_kwargs,
                )
            theta_trace = diag.get("theta_S_trace")
            theta_final = diag.get("theta_S_final")
            r_bar_final = diag.get("r_bar_final")
            r_bar_trace = diag.get("r_bar_trace")
            I_H_final = diag.get("I_H_final")
            I_H_trace = diag.get("I_H_trace")
            aux_final = diag.get("aux_final")
            aux_trace = diag.get("aux_trace")
            b_final = diag.get("b_final")
            b_trace = diag.get("b_trace")
            return (
                V,
                S,
                src,
                diag["H_final"],
                diag["H_trace"],
                diag["w_final"],
                diag["w_trace"],
                theta_final,
                theta_trace,
                r_bar_final,
                r_bar_trace,
                I_H_final,
                I_H_trace,
                aux_final,
                aux_trace,
                b_final,
                b_trace,
            )

        effective_jit = runtime_cfg.resolve_jit(sim.n_steps, emitter.n_neurons)
        if effective_jit:
            if not hasattr(self, "_compiled_cache"):
                object.__setattr__(self, "_compiled_cache", _CompiledCache())
            from .validation import make_recompilation_guard

            B = 1
            Z = int(self.static.get("n_contacts", 16))
            C = int(emitter.n_neurons)
            T = int(sim.n_steps)
            if forced_spikes is None:
                _forced_key = None
            else:
                _forced_key = (
                    "forced_spikes",
                    tuple(int(d) for d in jnp.shape(forced_spikes)),
                    str(jnp.asarray(forced_spikes).dtype),
                )
            _silence_sig = (
                (tuple(int(d) for d in jnp.shape(silence_mask)), str(jnp.asarray(silence_mask).dtype))
                if silence_mask is not None
                else None
            )
            _mc_sig = (
                tuple(int(c) for c in _entry_member_counts)
                if _entry_member_counts is not None
                else None
            )
            cache_key = (
                "simulate_hdp",
                B,
                Z,
                C,
                T,
                runtime_cfg.actual_dtype,
                ablation_mode,
                runtime_cfg.selected_backend,
                _homeostasis_params_cache_fingerprint(hp),
                _forced_key,
            ) + _gaussian_cache_suffix(gauss) + _call_cache_suffix(sim, runtime_cfg, _member_base_seed) + _drive_cache_suffix(sched)
            shared_key = cache_key + (
                ("emitter_sig", _pytree_structural_sig(emitter)),
                ("emitter_labels", tuple(emitter.labels) if emitter.labels is not None else None),
                ("edges_sig", _pytree_structural_sig(edges)),
                ("silence_sig", _silence_sig),
                ("hdp_init_sig", _pytree_structural_sig((_hdp_H0, _hdp_w0))),
                ("member_counts", _mc_sig),
                ("hetero_delay", _tree_fingerprint(_hetero_delay_val) if _has_hetero_delay else None),
                ("rule_id", _registered_rule_identity(_entry_hp.get("hdp_rule"))),
            )
            with _device_scope(runtime_cfg.selected_backend):
                if shared_key not in _SHARED_COMPILED_CACHE:
                    import time

                    target_fn = make_recompilation_guard(
                        _hdp_packed,
                        name="simulate_hdp",
                        recompilation_guard=guard_mode,
                        B=B,
                        Z=Z,
                        C=C,
                        T=T,
                        cache_key=shared_key,
                    )
                    shared_fn = jax.jit(target_fn)
                    _SHARED_COMPILED_CACHE[shared_key] = shared_fn
                    self._compiled_cache[cache_key] = (
                        lambda k, s, f, _em=emitter, _ed=edges, _sm=silence_mask, _h0=_hdp_H0, _w0=_hdp_w0, _fn=shared_fn: _fn(
                            _em, _ed, k, s, f, _sm, _h0, _w0
                        )
                    )
                    t0 = time.perf_counter()
                    result = shared_fn(emitter, edges, key, sched, forced_spikes, silence_mask, _hdp_H0, _hdp_w0)
                    t1 = time.perf_counter()
                    if not hasattr(self, "_warmup_times"):
                        object.__setattr__(self, "_warmup_times", [])
                    self._warmup_times.append(t1 - t0)
                else:
                    shared_fn = _SHARED_COMPILED_CACHE[shared_key]
                    if cache_key not in self._compiled_cache:
                        self._compiled_cache[cache_key] = (
                            lambda k, s, f, _em=emitter, _ed=edges, _sm=silence_mask, _h0=_hdp_H0, _w0=_hdp_w0, _fn=shared_fn: _fn(
                                _em, _ed, k, s, f, _sm, _h0, _w0
                            )
                        )
                    result = shared_fn(emitter, edges, key, sched, forced_spikes, silence_mask, _hdp_H0, _hdp_w0)
        else:
            with _device_scope(runtime_cfg.selected_backend):
                result = _hdp_packed(emitter, edges, key, sched, forced_spikes, silence_mask, _hdp_H0, _hdp_w0)
        (
            V,
            S,
            src,
            H_final,
            H_trace,
            w_final,
            w_trace,
            theta_final,
            theta_trace,
            r_bar_final,
            r_bar_trace,
            I_H_final,
            I_H_trace,
            aux_final,
            aux_trace,
            b_final,
            b_trace,
        ) = result
        diag_store = {
            "H_final": H_final,
            "H_trace": H_trace,
            "w_final": w_final,
            "w_trace": w_trace,
        }
        if theta_final is not None:
            diag_store["theta_S_final"] = theta_final
        if theta_trace is not None:
            diag_store["theta_S_trace"] = theta_trace
        if r_bar_final is not None:
            diag_store["r_bar_final"] = r_bar_final
        if r_bar_trace is not None:
            diag_store["r_bar_trace"] = r_bar_trace
        if I_H_final is not None:
            diag_store["I_H_final"] = I_H_final
        if I_H_trace is not None:
            diag_store["I_H_trace"] = I_H_trace
        if aux_final is not None:
            diag_store["aux_final"] = aux_final
        if aux_trace is not None:
            diag_store["aux_trace"] = aux_trace
        if b_final is not None:
            diag_store["b_final"] = b_final
        if b_trace is not None:
            diag_store["b_trace"] = b_trace
        object.__setattr__(self, "_last_hdp_diag", diag_store)
        return V, S, src

    _refuse_dense_receptor_kernel(runtime_cfg)
    _refuse_dense_connection_rules(self, runtime_cfg)
    if runtime_cfg.recurrent_backend != "edge_list":
        _refuse_event_delivery(
            runtime_cfg,
            "the dense Izhikevich backend (set RuntimeConfig(recurrent_backend='edge_list'))",
        )
    _decls = getattr(self.cfg, "emitters", None) or []
    update_order = (_decls[0].get("izhikevich_update_order", "default")
                    if _decls else "default") or "default"
    if update_order not in IZHIKEVICH_UPDATE_ORDERS:
        raise ValueError(
            f"izhikevich_update_order must be one of {list(IZHIKEVICH_UPDATE_ORDERS)}; "
            f"got {update_order!r}"
        )
    if runtime_cfg.recurrent_backend == "edge_list":
        edges: EdgeList = self.params["edge_list"]
        if update_order != "default":
            raise ValueError(
                f"izhikevich_update_order={update_order!r} is realized on the dense "
                "backend only (it couples emitter.W); this model runs on edge_list"
            )
        if ablation_mode == "disconnected_null":
            from .emitters import edge_list_per_edge_zeros

            edges = edge_list_per_edge_zeros(edges, jdtype)
        if runtime_cfg.edge_delivery == "event":
            if runtime_cfg.synaptic_kernel == "receptor_exponential":
                _refuse_event_delivery(runtime_cfg, "the receptor_exponential synaptic kernel")
            return _simulate_izhikevich_event(
                self, sim, key, runtime_cfg, edges, silence_mask, gauss, sched,
                ablation_mode, _member_base_seed, _member_counts, guard_mode,
            )
        kernel_fn = (
            simulate_receptor_exponential_izhikevich
            if runtime_cfg.synaptic_kernel == "receptor_exponential"
            else simulate_edge_recurrent_izhikevich
        )
        effective_jit = runtime_cfg.resolve_jit(sim.n_steps, emitter.n_neurons)
        if effective_jit:
            if not hasattr(self, "_compiled_cache"):
                object.__setattr__(self, "_compiled_cache", _CompiledCache())
            from .validation import make_recompilation_guard

            B = 1
            Z = int(self.static.get("n_contacts", 16))
            C = int(emitter.n_neurons)
            T = int(sim.n_steps)
            cache_key = (
                "simulate_recurrent",
                B,
                Z,
                C,
                T,
                runtime_cfg.actual_dtype,
                runtime_cfg.synaptic_kernel,
                ablation_mode,
                runtime_cfg.selected_backend,
            ) + _gaussian_cache_suffix(gauss) + _noise_scale_cache_suffix(runtime_cfg.hdp_params) + _call_cache_suffix(sim, runtime_cfg, _member_base_seed) + _drive_cache_suffix(sched)
            _silence_sig = (
                (tuple(int(d) for d in jnp.shape(silence_mask)), str(jnp.asarray(silence_mask).dtype))
                if silence_mask is not None
                else None
            )
            _mc_sig = tuple(int(c) for c in _member_counts) if _member_counts is not None else None
            _has_hetero_delay = (
                getattr(edges, "delay_steps", None) is not None
                and getattr(edges, "delay_storage", None) not in ("uniform", "uniform_zero")
            )
            _hetero_delay_val = edges.delay_steps if _has_hetero_delay else None
            shared_key = cache_key + (
                ("emitter_sig", _pytree_structural_sig(emitter)),
                ("edges_sig", _pytree_structural_sig(edges)),
                ("silence_sig", _silence_sig),
                ("member_counts", _mc_sig),
                ("hetero_delay", _tree_fingerprint(_hetero_delay_val) if _has_hetero_delay else None),
            )
            with _device_scope(runtime_cfg.selected_backend):
                if shared_key not in _SHARED_COMPILED_CACHE:
                    import time

                    # The entry is shared by later calls: it keeps private copies of the caller's
                    # containers, which the caller may edit in place.
                    _entry_has_noise_scale = gauss is not None or bool(
                        runtime_cfg.hdp_params and "noise_scale" in runtime_cfg.hdp_params
                    )
                    _entry_noise_scale = _private_copy(
                        gauss if gauss is not None
                        else runtime_cfg.hdp_params["noise_scale"] if _entry_has_noise_scale
                        else None
                    )
                    _entry_delay_val = _private_copy(_hetero_delay_val)

                    def target_fn(em, ed, k, s, sm):
                        if _entry_delay_val is not None:
                            ed = replace(ed, delay_steps=_entry_delay_val)
                        extra_kw: dict[str, Any] = {}
                        if kernel_fn is simulate_edge_recurrent_izhikevich:
                            # 0.5.3 item 3 (P-010): chain-consistent draws on
                            # the Model plain path; receptor_exponential and
                            # dense have no continuation path and keep bulk.
                            # 0.5.4 item 1: ensemble member domains.
                            extra_kw["noise_schedule"] = _chain_noise_schedule(
                                k,
                                sim.n_steps,
                                em.n_neurons,
                                runtime_cfg.jnp_compute_dtype,
                                _member_base_seed,
                                _member_counts,
                            )
                            extra_kw["unroll"] = runtime_cfg.scan_unroll
                        # P-045: both edge kernels take noise_scale (receptor_exponential too).
                        if _entry_has_noise_scale:
                            extra_kw["noise_scale"] = _entry_noise_scale
                        return kernel_fn(
                            em,
                            ed,
                            sim.n_steps,
                            sim.dt_ms,
                            k,
                            dtype=runtime_cfg.compute_dtype,
                            drive_schedule=s,
                            silence_mask=sm,
                            **extra_kw,
                        )[:3]

                    target_fn = make_recompilation_guard(
                        target_fn,
                        name="simulate",
                        recompilation_guard=guard_mode,
                        B=B,
                        Z=Z,
                        C=C,
                        T=T,
                        cache_key=shared_key,
                    )
                    shared_fn = jax.jit(target_fn)
                    _SHARED_COMPILED_CACHE[shared_key] = shared_fn
                    self._compiled_cache[cache_key] = (
                        lambda k, s, _em=emitter, _ed=edges, _sm=silence_mask, _fn=shared_fn: _fn(
                            _em, _ed, k, s, _sm
                        )
                    )
                    t0 = time.perf_counter()
                    res = shared_fn(emitter, edges, key, sched, silence_mask)
                    t1 = time.perf_counter()
                    if not hasattr(self, "_warmup_times"):
                        object.__setattr__(self, "_warmup_times", [])
                    self._warmup_times.append(t1 - t0)
                    return res
                shared_fn = _SHARED_COMPILED_CACHE[shared_key]
                if cache_key not in self._compiled_cache:
                    self._compiled_cache[cache_key] = (
                        lambda k, s, _em=emitter, _ed=edges, _sm=silence_mask, _fn=shared_fn: _fn(
                            _em, _ed, k, s, _sm
                        )
                    )
                return shared_fn(emitter, edges, key, sched, silence_mask)
        with _device_scope(runtime_cfg.selected_backend):
            extra_kw: dict[str, Any] = {}
            if kernel_fn is simulate_edge_recurrent_izhikevich:
                extra_kw["noise_schedule"] = _chain_noise_schedule(
                    key,
                    sim.n_steps,
                    emitter.n_neurons,
                    runtime_cfg.jnp_compute_dtype,
                    _member_base_seed,
                    _member_counts,
                )
                extra_kw["unroll"] = runtime_cfg.scan_unroll
            # P-045: both edge kernels take noise_scale (receptor_exponential too).
            if gauss is not None:
                extra_kw["noise_scale"] = gauss
            elif runtime_cfg.hdp_params and "noise_scale" in runtime_cfg.hdp_params:
                extra_kw["noise_scale"] = runtime_cfg.hdp_params["noise_scale"]
            return kernel_fn(
                emitter,
                edges,
                sim.n_steps,
                sim.dt_ms,
                key,
                dtype=runtime_cfg.compute_dtype,
                drive_schedule=sched,
                silence_mask=silence_mask,
                **extra_kw,
            )[:3]
    dense_kw: dict[str, Any] = {"update_order": update_order, "unroll": runtime_cfg.scan_unroll}
    if update_order == "net_m":
        # Fail closed before the compile cache: nonzero noise never reaches it.
        if runtime_cfg.hdp_params and "noise_scale" in runtime_cfg.hdp_params:
            _require_net_m_zero_noise(runtime_cfg.hdp_params["noise_scale"])
            dense_kw["noise_scale"] = runtime_cfg.hdp_params["noise_scale"]
    elif runtime_cfg.hdp_params and "noise_scale" in runtime_cfg.hdp_params:
        # P-045: default order realizes the declared coefficient (gauss below wins).
        dense_kw["noise_scale"] = runtime_cfg.hdp_params["noise_scale"]
    if gauss is not None:
        # The dense kernel takes the per-cell coefficient in default order; net_m
        # realizes no noise, so it admits only an all-zero declaration.
        if update_order == "net_m":
            _require_net_m_zero_noise(gauss)
        dense_kw["noise_scale"] = gauss
    surrogate_beta = (
        float(runtime_cfg.surrogate.beta)
        if runtime_cfg.surrogate is not None and runtime_cfg.surrogate.method == "sigmoid_beta"
        else None
    )
    if surrogate_beta is not None:
        dense_kw["surrogate_beta"] = surrogate_beta
    effective_jit = runtime_cfg.resolve_jit(sim.n_steps, emitter.n_neurons)
    if effective_jit:
        if not hasattr(self, "_compiled_cache"):
            object.__setattr__(self, "_compiled_cache", _CompiledCache())
        from .validation import make_recompilation_guard

        B = 1
        Z = int(self.static.get("n_contacts", 16))
        C = int(emitter.n_neurons)
        T = int(sim.n_steps)
        cache_key = (
            "simulate_dense",
            B,
            Z,
            C,
            T,
            runtime_cfg.actual_dtype,
            ablation_mode,
            runtime_cfg.selected_backend,
            update_order,
            surrogate_beta,
        ) + _gaussian_cache_suffix(gauss) + _noise_scale_cache_suffix(runtime_cfg.hdp_params) + _call_cache_suffix(sim, runtime_cfg, _member_base_seed) + _drive_cache_suffix(sched)
        _silence_sig = (
            (tuple(int(d) for d in jnp.shape(silence_mask)), str(jnp.asarray(silence_mask).dtype))
            if silence_mask is not None
            else None
        )
        shared_key = cache_key + (
            ("emitter_sig", _pytree_structural_sig(emitter)),
            ("silence_sig", _silence_sig),
            ("dense_kw", _tree_fingerprint(dense_kw)),
        )
        with _device_scope(runtime_cfg.selected_backend):
            if shared_key not in _SHARED_COMPILED_CACHE:
                import time

                _entry_dense_kw = _private_copy(dense_kw)  # the entry is shared: no caller containers

                def target_fn(em, k, s, sm):
                    return simulate_eig_izhikevich(
                        em,
                        sim.n_steps,
                        sim.dt_ms,
                        k,
                        dtype=runtime_cfg.compute_dtype,
                        drive_schedule=s,
                        silence_mask=sm,
                        **_entry_dense_kw,
                    )

                target_fn = make_recompilation_guard(
                    target_fn, name="simulate", recompilation_guard=guard_mode, B=B, Z=Z, C=C, T=T,
                    cache_key=shared_key,
                )
                shared_fn = jax.jit(target_fn)
                _SHARED_COMPILED_CACHE[shared_key] = shared_fn
                self._compiled_cache[cache_key] = (
                    lambda k, s, _em=emitter, _sm=silence_mask, _fn=shared_fn: _fn(_em, k, s, _sm)
                )
                t0 = time.perf_counter()
                res = shared_fn(emitter, key, sched, silence_mask)
                t1 = time.perf_counter()
                if not hasattr(self, "_warmup_times"):
                    object.__setattr__(self, "_warmup_times", [])
                self._warmup_times.append(t1 - t0)
                return res
            shared_fn = _SHARED_COMPILED_CACHE[shared_key]
            if cache_key not in self._compiled_cache:
                self._compiled_cache[cache_key] = (
                    lambda k, s, _em=emitter, _sm=silence_mask, _fn=shared_fn: _fn(_em, k, s, _sm)
                )
            return shared_fn(emitter, key, sched, silence_mask)
    with _device_scope(runtime_cfg.selected_backend):
        return simulate_eig_izhikevich(
            emitter,
            sim.n_steps,
            sim.dt_ms,
            key,
            dtype=runtime_cfg.compute_dtype,
            drive_schedule=sched,
            silence_mask=silence_mask,
            **dense_kw,
        )


def _resolve_stimulus_schedule(
    self,
    paradigm: Any,
    sim: Simulation,
    runtime_cfg: RuntimeConfig,
) -> Optional["StimulusSchedule"]:
    """Return a StimulusSchedule from paradigm arg, or None."""
    if isinstance(paradigm, SpikeTrainInput):
        raise ValueError(
            "SpikeTrainInput is not a StimulusSchedule and cannot be resolved "
            "to a drive array here; pass it as simulate(sim, SpikeTrainInput(...)) "
            "on the Izhikevich edge-list registered-rule HDP path"
        )
    if paradigm is None:
        return None
    if isinstance(paradigm, StimulusSchedule):
        return paradigm
    if isinstance(paradigm, ParadigmCondition):
        return stimulus_schedule(
            paradigm.events,
            n_neurons=self.params["emitter"].n_neurons,
            layer_labels=[row.get("layer") for row in self.neuron_table()],
        )
    if isinstance(paradigm, Paradigm):
        if len(paradigm.conditions) == 1:
            return stimulus_schedule(
                paradigm.conditions[0].events,
                n_neurons=self.params["emitter"].n_neurons,
                layer_labels=[row.get("layer") for row in self.neuron_table()],
            )
        raise ValueError(
            f"paradigm {paradigm.name!r} has {len(paradigm.conditions)} conditions "
            f"({', '.join(c.name for c in paradigm.conditions)}); pass one "
            "ParadigmCondition instead."
        )
    raise TypeError(
        "paradigm must be None, StimulusSchedule, ParadigmCondition, or a "
        f"single-condition Paradigm; got {type(paradigm).__name__}."
    )


def _maybe_poisson_final_step(self: "Model", sources: Any) -> "Optional[dict[str, Any]]":
    """Opt-in real 1D Poisson solve on the FINAL timestep's sources.

    Returns ``None`` unless the caller explicitly opted in via
    ``Configuration.field(solver="experimental_poisson_1d")``. This is
    ADDITIVE: ``signals.field`` remains the unchanged proxy projection over
    every timestep. The solver is single-timestep by construction (it takes a
    ``(n_neurons,)`` source vector, not the ``(n_steps, n_neurons)`` series),
    so wiring it as a drop-in replacement for ``project_laminar_sources``
    would require a per-step dense solve and a different output shape --
    deliberately not attempted here.

    Any solver failure is captured as an ``error`` entry rather than raised:
    this is an opt-in diagnostic accessory, and it must not be able to break
    an otherwise-valid ``simulate()`` call.
    """
    declared = [f for f in (self.cfg.fields or []) if f.get("solver") == "experimental_poisson_1d"]
    if not declared:
        return None

    from .fields import experimental_poisson_1d_from_neuron_table

    spec = declared[0]
    try:
        table = self.neuron_table()
        final = jnp.asarray(sources)[-1]
        _phi, _residual, manifest = experimental_poisson_1d_from_neuron_table(
            neuron_table=table,
            sources=final,
            conductivity=float(spec.get("conductivity", 1.0)),
            n_bins=int(spec.get("n_bins", self.static.get("n_contacts", 16))),
        )
        return {"applied_to": "final_timestep_only", "manifest": manifest}
    except Exception as exc:  # noqa: BLE001 - opt-in accessory must not break simulate()
        return {"applied_to": "final_timestep_only", "error": f"{type(exc).__name__}: {exc}"}


class _ModelView:
    """The two parameters and the config that a continuation step reads, with the arrays as arguments."""

    __slots__ = ("params", "cfg")

    def __init__(self, params, cfg) -> None:
        self.params = params
        self.cfg = cfg


def _delay_values_to_close_over(edges):
    """Per-edge delay steps that a compiled segment keeps as concrete values (None when compact)."""
    if getattr(edges, "delay_steps", None) is None:
        return None
    if getattr(edges, "delay_storage", None) in ("uniform", "uniform_zero"):
        return None
    return edges.delay_steps


class _ByIdentity:
    """Hash and compare an object by identity, and keep it alive so that its id is not reused."""

    __slots__ = ("obj",)

    def __init__(self, obj) -> None:
        self.obj = obj

    def __hash__(self) -> int:
        return id(self.obj)

    def __eq__(self, other) -> bool:
        return isinstance(other, _ByIdentity) and other.obj is self.obj


def _registered_rule_identity(name) -> "tuple | None":
    """The registry entry behind a rule name, by identity.

    A rule registered again under the same name through the private registry is a different rule,
    so it must be a different key.
    """
    from .hdp_rule import _REGISTRY, is_registered_hdp_rule

    if not isinstance(name, str) or not is_registered_hdp_rule(name):
        return None
    return tuple(_ByIdentity(x) for x in _REGISTRY[name])


# Compiled continuation segments kept for reuse. Each distinct setting adds one; the least recently
# used beyond this many are dropped.
_SEGMENT_CACHE_MAX = 32


_SEGMENT_CACHE_LOCK = threading.Lock()


def _segment_cache_get(key):
    with _SEGMENT_CACHE_LOCK:
        fn = _SHARED_COMPILED_CACHE.pop(key, None)
        if fn is not None:
            _SHARED_COMPILED_CACHE[key] = fn  # the most recently used goes last
    return fn


def _segment_cache_put(key, fn) -> None:
    with _SEGMENT_CACHE_LOCK:
        _SHARED_COMPILED_CACHE[key] = fn
        # The other entries of the dict are added without this lock: take a snapshot of the keys.
        segment_keys = [k for k in list(_SHARED_COMPILED_CACHE) if k[0] == "continuation_segment"]
        for old in segment_keys[: max(0, len(segment_keys) - _SEGMENT_CACHE_MAX)]:
            _SHARED_COMPILED_CACHE.pop(old, None)


def _segment_cache_key(self: "Model", kind: str, args, statics, rule=None) -> tuple:
    """Key of a compiled continuation segment: every value the compiled function reads untraced.

    The emitter, edges, state, drive and noise enter as arguments (structure in the key); the step
    settings and per-edge delays are baked in, so they are in the key by value, and a registered
    HDP rule by the identity of its registry entry.
    """
    from ._pipeline import _ensemble_counts_of_model

    edges = self.params["edge_list"]
    delays = _delay_values_to_close_over(edges)
    counts = _ensemble_counts_of_model(self)
    return (
        "continuation_segment",
        kind,
        _tree_fingerprint(statics),
        _registered_rule_identity(rule),
        _tree_fingerprint(delays) if delays is not None else None,
        tuple(counts) if counts is not None else None,
        _pytree_structural_sig(
            (
                self.params["emitter"],
                edges,
                self.params.get("hdp_initial_H"),
                self.params.get("hdp_initial_w"),
            )
        ),
        _pytree_structural_sig(args),
    )


def _segment_tail(state, start, n_steps: int, final, next_key):
    """The state after one segment: next key, step offset and chunk count (as run_continuation)."""
    if isinstance(start, int):
        next_index = start + int(n_steps)
    else:
        next_index = int(_np_host.asarray(jax.device_get(start))) + int(n_steps)
    next_chunk = int(getattr(state, "chunk_index", 0) or 0) + 1
    return final._replace(prng_key=next_key, step_index=next_index, chunk_index=next_chunk)


def _run_cached_segment(
    self: "Model", state, schedule, noise_rows, *, dt_ms, kernel: str, step_kwargs: dict
):
    """One continuation segment through a compiled function that later segments reuse.

    ``compile_step_fn`` returns a new ``jax.jit`` each call, so every segment compiled again. Here
    the function is built once per (settings, structure) and takes the model arrays, state, drive and
    noise as arguments, so a changed weight, drive or setting reaches it as a value or as a new key.
    """
    from ._pipeline import _advance_prng_key, compile_step_fn, run_continuation, scan_network

    edges = self.params["edge_list"]
    if _holds_tracer(dt_ms, step_kwargs, _delay_values_to_close_over(edges)):
        # A setting under grad, vmap or jit has no value to key on and must not be kept: a cached
        # function would hold the tracer. Build the step function for this call alone.
        step_fn, _ = compile_step_fn(self, dt_ms=dt_ms, kernel=kernel, **step_kwargs)
        return run_continuation(step_fn, state, schedule, noise_rows)
    schedule = jnp.asarray(schedule)
    if schedule.ndim != 2:
        raise ValueError("drive_schedule must have shape (n_steps, n_neurons)")
    hdp_h0 = self.params.get("hdp_initial_H")
    hdp_w0 = self.params.get("hdp_initial_w")
    key = _segment_cache_key(
        self,
        "step",
        (state, schedule, noise_rows),
        (dt_ms, kernel, step_kwargs),
        rule=step_kwargs.get("hdp_rule"),
    )
    fn = _segment_cache_get(key)
    if fn is None:
        # The checks of compile_step_fn (unknown kwargs, rule parameters, ensemble sizes) run here,
        # on the real model, before a function is cached.
        compile_step_fn(self, dt_ms=dt_ms, kernel=kernel, **step_kwargs)
        delays = _private_copy(_delay_values_to_close_over(edges))
        cfg = self.cfg
        step_kwargs = _private_copy(step_kwargs)  # the entry must not read the caller's containers

        def run(emitter_a, edges_a, h0_a, w0_a, state_a, sched_a, rows_a):
            if delays is not None:
                edges_a = replace(edges_a, delay_steps=delays)
            view = _ModelView(
                {
                    "emitter": emitter_a,
                    "edge_list": edges_a,
                    "hdp_initial_H": h0_a,
                    "hdp_initial_w": w0_a,
                },
                cfg,
            )
            step_fn, _ = compile_step_fn(view, dt_ms=dt_ms, kernel=kernel, **step_kwargs)
            next_key, keys = _advance_prng_key(state_a.prng_key, sched_a.shape[0])
            final, outputs = scan_network(step_fn, state_a, sched_a, keys, rows_a)
            return final, outputs, next_key

        fn = jax.jit(run)
        _segment_cache_put(key, fn)
    final, outputs, next_key = fn(
        self.params["emitter"], edges, hdp_h0, hdp_w0, state, schedule, noise_rows
    )
    return _segment_tail(state, state.step_index, schedule.shape[0], final, next_key), outputs


def _simulate_continuation_arrays(
    self: "Model",
    sim: Simulation,
    runtime_cfg: RuntimeConfig,
    drive_schedule: Optional[jax.Array],
    continuation: "Any | None",
    forced_spikes: "jax.Array | None" = None,
):
    """Run one segment through the explicit full-state continuation path."""
    from ._pipeline import (
        ContinuationState,
        DynamicState,
        _advance_prng_key,
        _continuation_init_dict_from_state,
        continuation_state_from_model,
        model_requires_delay_state,
        validate_continuation_delay_state,
        _ensemble_segment_schedule,
    )

    _refuse_event_delivery(runtime_cfg, "the continuation path")
    if runtime_cfg.enable_homeostasis:
        raise ValueError(
            "full-state continuation currently supports recurrent and HDP "
            "edge-list kernels, not the homeostasis dispatch"
        )
    _refuse_unrealized_hdp_params(runtime_cfg, consumed=("noise_scale",), route="continuation")
    ablation_mode = getattr(sim, "ablation", None)
    if ablation_mode is not None:
        raise ValueError(
            "full-state continuation temporarily does not support "
            f"ablation={ablation_mode!r}; the continuation kernel does not "
            "propagate ablation semantics"
        )
    if runtime_cfg.recurrent_backend != "edge_list":
        raise ValueError("full-state continuation requires recurrent_backend='edge_list'")
    if runtime_cfg.synaptic_kernel != "exponential":
        raise ValueError(
            "full-state continuation temporarily supports only "
            "synaptic_kernel='exponential'; requested "
            f"{runtime_cfg.synaptic_kernel!r}"
        )
    # Per-cell gaussian noise_scale; every continuation kernel takes it (below).
    gauss = _gaussian_noise_for_route(self, sim, runtime_cfg)
    # Poisson background is generated per segment in simulate() (each
    # continuation chunk from its own chunk seed), so no refusal here: HDP
    # state (H, w), delays in flight and the PRNG chain all ride the
    # continuation state as before.
    emitter: IzhikevichParams = self.params["emitter"]
    n_neurons = emitter.n_neurons
    if drive_schedule is None:
        schedule = jnp.zeros((sim.n_steps, n_neurons), dtype=runtime_cfg.jnp_compute_dtype)
    else:
        schedule = jnp.asarray(drive_schedule, dtype=runtime_cfg.jnp_compute_dtype)
        if schedule.shape != (sim.n_steps, n_neurons):
            raise ValueError(
                f"drive schedule shape must be ({sim.n_steps}, {n_neurons}), got {schedule.shape}"
            )

    hp = dict(runtime_cfg.hdp_params or {}) if runtime_cfg.enable_hdp else {}
    if hp.get("enable_boundary_stabilization", False):
        hp.setdefault("K_HDP", 0.0)
        hp.setdefault("K_w_ctrl", 0.0)
    baseline_kw = {}
    if not runtime_cfg.enable_hdp and runtime_cfg.hdp_params:
        if "noise_scale" in runtime_cfg.hdp_params:
            baseline_kw["noise_scale"] = runtime_cfg.hdp_params["noise_scale"]
    if continuation is None:
        state = continuation_state_from_model(
            self,
            seed=sim.seed,
            h_state_dim=int(hp.get("h_state_dim", 1)),
            hdp_params=hp,
            h_state_locality=hp.get("h_state_locality"),
        )
    elif isinstance(continuation, ContinuationState):
        state = continuation
        validate_continuation_delay_state(self, state, continuing=True)
    else:
        raise TypeError(
            "continuation must be a jaxfne.ContinuationState returned by "
            "simulate(..., return_state=True)"
        )

    from .hdp_rule import hdp_is_engaged, is_registered_hdp_rule

    use_hdp_cont = hdp_is_engaged(hp, self.params, enable_hdp=bool(runtime_cfg.enable_hdp))
    _forced_rows = None
    if forced_spikes is not None:
        # The clamp rides the registered-rule kernel only; every other
        # continuation route refuses it, naming the realizing path.
        if not (use_hdp_cont and is_registered_hdp_rule(hp.get("hdp_rule"))):
            raise ValueError(
                "SpikeTrainInput is realized only by the Izhikevich edge-list "
                "registered-rule HDP kernel (RuntimeConfig(enable_hdp=True, "
                "hdp_params={'hdp_rule': <registered rule>}); this run does "
                "not take that path"
            )
        _forced_rows = jnp.asarray(forced_spikes)
        if tuple(int(d) for d in _forced_rows.shape) != (int(sim.n_steps), int(n_neurons)):
            raise ValueError(
                "forced_spikes must have shape "
                f"({int(sim.n_steps)}, {int(n_neurons)}), got {_forced_rows.shape}"
            )
    if use_hdp_cont:
        if is_registered_hdp_rule(hp.get("hdp_rule")):
            hdp_kwargs = {
                "hdp_rule": hp["hdp_rule"],
                "hdp_rule_params": hp.get("hdp_rule_params", {}),
                "record_weight_trace": bool(hp.get("record_weight_trace", True)),
                "noise_scale": hp.get("noise_scale", None),
                "record_stride": hp.get("record_stride", 1),
                "record_h_subset": hp.get("record_h_subset", None),
                "record_w_subset": hp.get("record_w_subset", None),
                "plasticity_mask": hp.get("plasticity_mask"),
            }
        else:
            hdp_kwargs = _hdp_kernel_kwargs(hp)
        if gauss is not None:
            hdp_kwargs["noise_scale"] = gauss
        _seg_kernel, _seg_kw = "hdp", hdp_kwargs
    else:
        if gauss is not None:
            baseline_kw["noise_scale"] = gauss
        _seg_kernel, _seg_kw = "baseline", baseline_kw

    # 0.5.4 item 1: ensemble segments draw the continuous member streams,
    # so chunked continuation reproduces continuous ensemble runs (and,
    # transitively, the members' solo trajectories). Plain models pass
    # None and keep the exact prior key-driven behavior.
    _cont_noise_rows = None
    _cont_counts = _ensemble_member_counts(self)
    if _cont_counts is not None:
        _cont_start = 0 if continuation is None else int(state.step_index)
        _cont_noise_rows = _ensemble_segment_schedule(
            _cont_counts, sim.seed, _cont_start, sim.n_steps, runtime_cfg.jnp_compute_dtype
        )

    if _forced_rows is None:
        next_state, outputs = _run_cached_segment(
            self, state, schedule, _cont_noise_rows, dt_ms=sim.dt_ms, kernel=_seg_kernel, step_kwargs=_seg_kw
        )
    else:
        # Forced-spike continuation: the shared step_fn has no clamp slot,
        # so a forced twin scans here directly (same per-step key chain as
        # run_continuation, same output tail below). Each segment's spike
        # times stay relative to that segment's start.
        from ._hdp_registrable_kernel import (
            simulate_edge_recurrent_izhikevich_hdp_registered as _forced_hdp_kernel,
        )

        _delays_f = _private_copy(_delay_values_to_close_over(self.params["edge_list"]))
        _use_delays_f = model_requires_delay_state(self)
        _f_dt = sim.dt_ms
        _f_has_rows = _cont_noise_rows is not None
        _f_rule = str(hp["hdp_rule"])
        # Private copies: the compiled segment is kept for reuse, so it must not read the caller's
        # containers, which the caller may edit in place later.
        _f_rule_params = _private_copy(hp.get("hdp_rule_params", {}))
        _f_mask = _private_copy(hdp_kwargs.get("plasticity_mask"))
        _f_rwt = bool(hdp_kwargs.get("record_weight_trace", True))
        _f_ns = _private_copy(hdp_kwargs.get("noise_scale", None))
        _f_stride = hdp_kwargs.get("record_stride", 1)
        _f_h_sub = _private_copy(hdp_kwargs.get("record_h_subset", None))
        _f_w_sub = _private_copy(hdp_kwargs.get("record_w_subset", None))

        def _forced_segment(emitter_a, edges_a, state_a, sched_a, forced_a, rows_a):
            """One forced segment; the emitter, edges, state and inputs are arguments, not closure."""
            _f_silence = jnp.ones((n_neurons,), dtype=emitter_a.v0.dtype)
            if _delays_f is not None:
                edges_a = replace(edges_a, delay_steps=_delays_f)

            def _forced_cont_step_fn(state_in, xs_t):
                if not _f_has_rows:
                    _sched_t, _key_t, _t_idx, _forced_t = xs_t
                    _step_noise_kw: dict = {}
                else:
                    _sched_t, _key_t, _t_idx, _forced_t, _noise_t = xs_t
                    _step_noise_kw = {"noise_schedule": _noise_t[None, :]}
                _init_d = _continuation_init_dict_from_state(
                    state_in, include_step_offset=not _use_delays_f
                )
                _merged = {
                    **_init_d,
                    "H_final": state_in.dynamic.H,
                    "w_final": state_in.dynamic.w,
                    "b_final": state_in.dynamic.b,
                }
                _, _, _src1, _dg1 = _forced_hdp_kernel(
                    emitter_a,
                    edges_a,
                    1,
                    _f_dt,
                    _key_t,
                    dtype=str(emitter_a.v0.dtype),
                    drive_schedule=_sched_t[None, :],
                    silence_mask=_f_silence,
                    init_state=_merged,
                    hdp_rule=_f_rule,
                    hdp_rule_params=_f_rule_params,
                    record_weight_trace=_f_rwt,
                    noise_scale=_f_ns,
                    record_stride=_f_stride,
                    record_h_subset=_f_h_sub,
                    record_w_subset=_f_w_sub,
                    step_indices=jnp.reshape(_t_idx, (1,)),
                    plasticity_mask=_f_mask,
                    forced_spikes=_forced_t[None, :],
                    **_step_noise_kw,
                )
                _new_dynamic = DynamicState(
                    v=_dg1["v"],
                    u=_dg1["u"],
                    prev_spikes=_dg1["prev_spikes"],
                    syn_state=_dg1["syn_state"],
                    H=_dg1.get("H_final", state_in.dynamic.H),
                    w=_dg1.get("w_final", state_in.dynamic.w),
                    theta_S=_dg1.get("theta_S_final", state_in.dynamic.theta_S),
                    aux=_dg1.get("aux_final", state_in.dynamic.aux),
                    b=_dg1.get("b_final", state_in.dynamic.b),
                )
                _delay_out = state_in.delay_state
                if _use_delays_f:
                    _delay_out = _dg1.get("delay_state", _dg1.get("spike_history"))
                _step_off = state_in.step_index + 1
                if _use_delays_f and "continuation_step_offset" in _dg1:
                    _step_off = _dg1["continuation_step_offset"]
                _new_state = state_in._replace(
                    dynamic=_new_dynamic,
                    step_index=_step_off,
                    delay_state=_delay_out,
                )
                _h_t = _dg1["H_trace"][0]
                _w_t = _dg1["w_trace"][0] if _f_rwt else state_in.dynamic.w
                if _f_rwt:
                    _outs = (_dg1["v"], _dg1["prev_spikes"], _src1[0], _h_t, _w_t)
                else:
                    _outs = (_dg1["v"], _dg1["prev_spikes"], _src1[0], _h_t)
                return _new_state, _outs

            _fkey_next, _fkeys = _advance_prng_key(state_a.prng_key, sched_a.shape[0])
            _f_tidx = jnp.arange(sched_a.shape[0], dtype=jnp.int32) + jnp.asarray(
                state_a.step_index, dtype=jnp.int32
            )
            if not _f_has_rows:
                _fxs = (sched_a, _fkeys, _f_tidx, forced_a)
            else:
                _fxs = (sched_a, _fkeys, _f_tidx, forced_a, rows_a)
            _fin, _fouts = scan_with_noise(jax.jit(_forced_cont_step_fn), state_a, _fxs)
            return _fin, _fouts, _fkey_next

        _forced_statics = (
            _f_dt, _f_rule, _f_rule_params, _f_mask, _f_rwt, _f_ns, _f_stride, _f_h_sub, _f_w_sub
        )
        if _holds_tracer(_forced_statics, _delays_f):
            _forced_fn = _forced_segment  # a setting under grad, vmap or jit: run it uncached
        else:
            _forced_key = _segment_cache_key(
                self,
                "forced",
                (state, schedule, _forced_rows, _cont_noise_rows),
                _forced_statics,
                rule=_f_rule,
            )
            _forced_fn = _segment_cache_get(_forced_key)
            if _forced_fn is None:
                _forced_fn = jax.jit(_forced_segment)
                _segment_cache_put(_forced_key, _forced_fn)
        _fin, _fouts, _fkey_next = _forced_fn(
            emitter, self.params["edge_list"], state, schedule, _forced_rows, _cont_noise_rows
        )
        next_state = _segment_tail(state, state.step_index, int(sim.n_steps), _fin, _fkey_next)
        outputs = _fouts
    voltages, spikes, sources = outputs[:3]
    if use_hdp_cont:
        # 0.5.3 item 2: the per-step continuation kernels apply subset
        # selection every step; stride is applied here over the stacked
        # H/W outputs (V/spikes/sources stay full). Defaults keep full
        # recording bit-identical.
        from .emitters import _decimate_hw_traces, _validate_recording_budget

        _stride, _h_idx, _w_idx = _validate_recording_budget(
            hp.get("record_stride", 1),
            hp.get("record_h_subset", None),
            hp.get("record_w_subset", None),
            n_neurons=n_neurons,
            n_edges=int(self.params["edge_list"].n_edges),
            record_weight_trace=bool(hp.get("record_weight_trace", True)),
        )
        _H_trace, _w_trace = _decimate_hw_traces(
            outputs[3],
            outputs[4]
            if (len(outputs) > 4 and bool(hp.get("record_weight_trace", True)))
            else None,
            _stride,
            None,
            None,
        )
        object.__setattr__(
            self,
            "_last_hdp_diag",
            {
                "H_final": next_state.dynamic.H,
                "H_trace": _H_trace,
                "w_final": next_state.dynamic.w,
                "w_trace": _w_trace,
                "theta_S_final": next_state.dynamic.theta_S,
                "aux_final": next_state.dynamic.aux,
                "b_final": next_state.dynamic.b,
                "record_stride": int(_stride),
                "record_h_subset": None if _h_idx is None else [int(i) for i in _h_idx],
                "record_w_subset": None if _w_idx is None else [int(i) for i in _w_idx],
            },
        )
    return voltages, spikes, sources, next_state


def simulate(
    self: "Model",
    sim: Simulation,
    paradigm: "Optional[Any]" = None,
    *,
    continuation: "Any | None" = None,
    return_state: bool = False,
) -> "Signals | tuple[Signals, Any]":
    """Run the default EIG/Izhikevich vertical slice.

    When ``paradigm`` is None, behavior is identical to v0.0.11.
    When ``paradigm`` is a :class:`StimulusSchedule`, its drive array is
    injected as native (uncalibrated) current at each timestep.
    When ``paradigm`` is a :class:`ParadigmCondition` (or a single-condition
    :class:`Paradigm`, which resolves to its condition), its events are
    converted to a ``StimulusSchedule`` and injected. A multi-condition
    ``Paradigm`` is refused: pass one ``ParadigmCondition`` instead.
    Any other paradigm type raises ``TypeError``.

    JIT defaults to ``"auto"`` (compile iff ``n_steps * n_units > 50000``);
    override through ``Simulation(runtime=RuntimeConfig(jit=...))``.
    The compiled path preserves the same proxy-field
    truth status as the eager path. No calibrated amplitude, PDE, or empirical
    claim is introduced by stimulus injection.

    ``return_state=True`` opts into the additive full-state continuation path.
    It returns ``(Signals, ContinuationState)``; pass that state back through
    ``continuation=`` for the next segment. ``with_hdp_initial_state`` remains
    a partial H/W initializer and is not changed by this contract.

    ``poisson_drive`` composes with continuation: chunk 0 draws the declared
    Poisson seed (bit-identical to a plain single call with the same
    Simulation), and each later chunk derives its own seed deterministically
    from ``(poisson_seed, chunk_index)``; same process, independent
    realization per chunk. HDP state (H, w), delays in flight and the PRNG
    chain continue across chunks as before. Explicit ``paradigm`` schedules
    carry no cursor: pass each segment only its own time window.
    ``SpikeTrainInput`` composes with continuation on the registered-rule
    HDP path: each segment's spike times are relative to that segment's
    start, and chunked forced runs reproduce the continuous forced run.
    """
    # Local import: _simulate_homeostasis_metadata/_simulate_hdp_metadata stay
    # in core.py (group-6 construct-pipeline territory); Model is their only
    # caller, so deferring the import here avoids a circular import with
    # core.py's own `from ._model import Model`.
    from .core import _simulate_homeostasis_metadata, _simulate_hdp_metadata

    runtime_cfg = sim.resolved_runtime
    key = jax.random.PRNGKey(sim.seed)
    # Diagnostics belong to the current evaluation. Clear prior adaptive-state
    # receipts so an HDP-off control cannot inherit W/H evidence from a prior
    # HDP-on candidate on the same immutable model instance.
    object.__setattr__(self, "_last_hdp_diag", None)
    object.__setattr__(self, "_last_homeostasis_diag", None)
    object.__setattr__(self, "_last_event_delivery", None)
    _refuse_gaussian_drive_family(self, sim)
    _refuse_background_noise_family(self, sim)
    _refuse_silence_family(self, sim)
    _refuse_replace_family(self, sim)
    _refuse_edge_gain_family(self, sim)
    _refuse_source_feedback_family(self, sim)
    if type(self.params["emitter"]) is not IzhikevichParams:
        _refuse_surrogate(runtime_cfg, f"emitter family {type(self.params['emitter']).__name__}")
    if continuation is not None or return_state:
        _refuse_surrogate(runtime_cfg, "the continuation path")

    if getattr(sim, "axial_source_mode", None) is not None and not isinstance(
        self.params["emitter"], AdEx2CompParams
    ):
        raise ValueError(
            "Simulation.axial_source_mode is realized only on emitter family 'adex2comp'; "
            f"got {type(self.params['emitter']).__name__}"
        )
    if isinstance(self.params["emitter"], AdExParams):
        _refuse_adex_inputs(self, sim, paradigm, continuation, return_state)
        return _simulate_adex(self, sim, runtime_cfg)
    if isinstance(self.params["emitter"], AdEx2CompParams):
        _refuse_adex2comp_inputs(self, sim, paradigm, continuation, return_state)
        return _simulate_adex2comp(self, sim, runtime_cfg)
    if type(self.params["emitter"]) is not IzhikevichParams:
        _refuse_event_delivery(runtime_cfg, f"emitter family {type(self.params['emitter']).__name__}")

    from ._construct_jansen_rit import JansenRitColumnParams

    if isinstance(self.params["emitter"], JansenRitColumnParams):
        if continuation is not None:
            raise ValueError(
                "simulate(continuation=...) is not realized for emitter family 'jansen_rit': "
                "the route has no full-state continuation"
            )
        if return_state:
            raise ValueError(
                "simulate(return_state=True) is not realized for emitter family 'jansen_rit': "
                "the route has no full-state continuation"
            )
        if paradigm is not None:
            raise ValueError(
                "simulate(paradigm=...) is not realized for emitter family 'jansen_rit': the "
                "declared input is emitter(jansen_rit_drive=...)"
            )
        return _simulate_jansen_rit(self, sim, runtime_cfg)

    if isinstance(self.params["emitter"], HHParams):
        if continuation is not None or return_state:
            raise ValueError(
                "simulate(continuation=..., return_state=...) is not realized for emitter family "
                "'hh': the route has no full-state continuation"
            )
        refuse_poisson_drive_list(sim.poisson_drive, "simulate (emitter family 'hh')")
        if (
            paradigm is not None
            or sim.poisson_drive is not None
            or getattr(sim, "ablation", None) is not None
        ):
            raise ValueError(
                "paradigm/poisson_drive/ablation is not realized for emitter family 'hh': "
                "drive it via jaxfne.emitters_hh.simulate_hh's I_ext on the kernel directly"
            )
        _refuse_unconsumed_fixed_route_runtime(
            runtime_cfg, route="hh", allowed_backends=("auto", "edge_list")
        )
        _require_backend_available(runtime_cfg.selected_backend)
        return _simulate_hh(self, sim, runtime_cfg)

    if isinstance(self.params["emitter"], LIFNetworkParams):
        _refuse_lif_inputs(self, sim, paradigm, continuation, return_state)
        # The lif route consumes backend placement (runs under _device_scope),
        # so an absent gpu/tpu fails here; the adex branch above already
        # refuses every non-default backend by name, so it needs no check.
        _require_backend_available(runtime_cfg.selected_backend)
        return _simulate_lif(self, sim, runtime_cfg, paradigm,
                               continuation=continuation, return_state=return_state)

    if isinstance(self.params["emitter"], RateNetworkParams):
        _refuse_rate_inputs(self, sim, paradigm, continuation, return_state)
        _require_backend_available(runtime_cfg.selected_backend)
        return _simulate_rate(self, sim, runtime_cfg)

    # The two routes left (homeostatic_ei, izhikevich) project the laminar field; the ones above record none.
    if sim.record_fields:
        _refuse_off_axis_laminar_depth(self)
    # An absent gpu/tpu device fails fast instead of silently downgrading.
    _require_backend_available(runtime_cfg.selected_backend)
    for _row in (self.cfg.metadata.get("circuit", {}) or {}).get("connections", []):
        if isinstance(_row, dict) and _row.get("weight_sharing") is not None:
            raise ValueError(
                f"connection rule {_row.get('name')!r} declares "
                f"weight_sharing={_row.get('weight_sharing')!r}; the shared weights execute "
                "on the lif route only (only None is admitted here) — build the lif route, "
                "or drop weight_sharing"
            )
        if isinstance(_row, dict) and _row.get("local_inhibition") is not None:
            raise ValueError(
                f"connection rule {_row.get('name')!r} declares "
                f"local_inhibition={_row.get('local_inhibition')!r}; local inhibition executes "
                "on the lif route only (only None is admitted here) — build the lif route, "
                "or drop local_inhibition"
            )

    if isinstance(self.params["emitter"], HomeostaticEIParams):
        if continuation is not None or return_state:
            raise ValueError("full-state continuation is not available for homeostatic_ei")
        refuse_poisson_drive_list(sim.poisson_drive, "simulate (emitter family 'homeostatic_ei')")
        if (
            paradigm is not None
            or sim.poisson_drive is not None
            or getattr(sim, "ablation", None) is not None
        ):
            raise ValueError(
                "homeostatic_ei does not consume paradigm/poisson_drive/ablation; "
                "drive it via the emitter's own schedule or use the Izhikevich path"
            )
        if runtime_cfg.enable_hdp:
            raise ValueError(
                "RuntimeConfig(enable_hdp=True) is not realized on the homeostatic_ei route: "
                "enable_hdp would be silently ignored; plasticity is intrinsic to the circuit, "
                "not a RuntimeConfig kernel"
            )
        _refuse_unconsumed_fixed_route_runtime(
            runtime_cfg, route="homeostatic_ei", allowed_backends=("auto", "dense")
        )
        return self._simulate_homeostatic_ei(sim, key, runtime_cfg)

    refuse_poisson_drive_list(sim.poisson_drive, "simulate (emitter family 'izhikevich')")
    schedule = None
    forced_spikes = None
    spike_train_input = paradigm if isinstance(paradigm, SpikeTrainInput) else None
    if spike_train_input is not None:
        if sim.poisson_drive is not None:
            raise ValueError(
                "SpikeTrainInput cannot be combined with sim.poisson_drive; "
                "pass one declared input"
            )
        if getattr(sim, "ablation", None) is not None:
            raise ValueError(
                f"SpikeTrainInput cannot be combined with ablation="
                f"{getattr(sim, 'ablation', None)!r}; the clamp rides the "
                "registered-rule kernel, which takes no ablation mask"
            )
        # Segment-relative times: each continuation segment passes only its
        # own window, like explicit paradigm schedules.
        _spike_emitter = self.params["emitter"]
        if int(spike_train_input.n_neurons) != int(_spike_emitter.n_neurons):
            raise ValueError(
                f"SpikeTrainInput n_neurons={int(spike_train_input.n_neurons)} "
                f"does not match the model's {int(_spike_emitter.n_neurons)} "
                "neurons"
            )
        forced_spikes = spike_train_input.to_array(sim.n_steps, sim.dt_ms)
    else:
        schedule = self._resolve_stimulus_schedule(paradigm, sim, runtime_cfg)
    drive_array: Optional[Any] = None
    if schedule is not None:
        drive_array = schedule.to_array(sim.n_steps, sim.dt_ms, dtype=runtime_cfg.compute_dtype)
    if sim.poisson_drive is not None:
        _emitter: IzhikevichParams = self.params["emitter"]
        _pd = sim.poisson_drive
        from .inputs import check_current_route_poisson_drive

        check_current_route_poisson_drive(_pd)
        _base_seed = int(_pd.get("seed", sim.seed + 7919))
        if continuation is None:
            _chunk = 0
        else:
            # Missing/legacy states predate chunk_index and read as chunk 0.
            _chunk = int(getattr(continuation, "chunk_index", 0) or 0)
        _poisson_arr = _make_poisson_drive(
            n_steps=sim.n_steps,
            n_neurons=_emitter.n_neurons,
            rate_hz=float(_pd.get("rate_hz", 2.0)),
            amplitude=float(_pd.get("amplitude", 0.5)),
            dt_ms=sim.dt_ms,
            seed=poisson_chunk_seed(_base_seed, _chunk),
            target=str(_pd.get("target", "all")),
            counts=int(_pd.get("counts", 1)),
        )
        drive_array = _poisson_arr if drive_array is None else drive_array + _poisson_arr

    # P-BALANCED background noise: Poisson event current. A caller's
    # Simulation.background_noise or poisson_drive replaces the preset's
    # cfg.metadata["background_noise"]; the two caller declarations together are refused.
    effective_noise = sim.background_noise
    if effective_noise is not None and sim.poisson_drive is not None:
        raise ValueError(
            "Simulation.background_noise cannot be combined with sim.poisson_drive; "
            "pass one declared noise drive"
        )
    if effective_noise is None and sim.poisson_drive is None:
        from .neuronal_tensor import preset_background_noise

        effective_noise = preset_background_noise(self.cfg)
    if effective_noise is not None:
        if spike_train_input is not None:
            raise ValueError(
                "SpikeTrainInput cannot be combined with background_noise; "
                "pass one declared input"
            )
        if continuation is not None or return_state:
            raise ValueError(
                "full-state continuation does not support background_noise: its draws "
                "are not chunk-seeded; use poisson_drive, which continues by chunk seed"
            )
        _noise_emitter: IzhikevichParams = self.params["emitter"]
        _noise_arr = _make_poisson_drive(
            n_steps=sim.n_steps,
            n_neurons=_noise_emitter.n_neurons,
            rate_hz=float(effective_noise.rate_hz),
            amplitude=float(effective_noise.amplitude),
            dt_ms=sim.dt_ms,
            seed=int(effective_noise.seed),
            target=str(effective_noise.target),
        )
        drive_array = _noise_arr if drive_array is None else drive_array + _noise_arr

    # shuffled_timing ablation: shuffle drive_array along time axis (axis 0) independently for each neuron
    ablation_mode = getattr(sim, "ablation", None)
    if ablation_mode == "shuffled_timing" and drive_array is None:
        raise ValueError(
            "ablation='shuffled_timing' shuffles a time-varying drive; this run has "
            "none (pass a paradigm, poisson_drive, or background_noise)"
        )
    if ablation_mode == "shuffled_timing":
        shuffle_key = jax.random.PRNGKey(sim.seed + 12345)
        n_neurons = drive_array.shape[1]
        keys = jax.random.split(shuffle_key, n_neurons)
        # Use vmap to shuffle each neuron's temporal drive independently
        shuffled = jax.vmap(lambda arr, k: jax.random.permutation(k, arr))(drive_array.T, keys)
        drive_array = shuffled.T

    # P-062: metadata records the backend that ran; the runtime report keeps the request.
    requested_backend = runtime_cfg.recurrent_backend
    runtime_cfg = _resolve_recurrent_backend(
        self, runtime_cfg, _edge_only_controller(self, runtime_cfg),
        continuation=continuation is not None or return_state,
    )
    executed_backend = runtime_cfg.recurrent_backend
    if continuation is not None or return_state:
        voltages, spikes, sources, continuation_out = _simulate_continuation_arrays(
            self,
            sim,
            runtime_cfg,
            drive_array,
            continuation,
            forced_spikes=forced_spikes,
        )
    else:
        voltages, spikes, sources = self._simulate_arrays(
            sim, key, runtime_cfg, drive_schedule=drive_array,
            forced_spikes=forced_spikes,
        )
        continuation_out = None
    time_ms = jnp.arange(sim.n_steps, dtype=runtime_cfg.jnp_compute_dtype) * jnp.asarray(
        sim.dt_ms, dtype=runtime_cfg.jnp_compute_dtype
    )
    positions = jnp.asarray(self.params["positions"], dtype=runtime_cfg.jnp_compute_dtype)
    field_output = None
    poisson_final_step = None
    if sim.record_fields:
        # The proxy admits only float32/float64 (it refuses bfloat16 by name,
        # like the sibling poisson solver). bfloat16 is storage only, so the
        # projection runs at the compute dtype.
        field_output = project_laminar_sources(
            sources=sources,
            positions=positions,
            n_contacts=self.static.get("n_contacts", 16),
            dtype=runtime_cfg.compute_dtype,
            column_height_mm=self.params.get("column_height_mm"),
        )
        poisson_final_step = _maybe_poisson_final_step(self, sources)

    paradigm_meta: Optional[dict[str, Any]] = None
    if isinstance(paradigm, Mapping):
        paradigm_meta = dict(paradigm)
    elif hasattr(paradigm, "to_dict"):
        paradigm_meta = paradigm.to_dict()

    # Continuation segments always compile (the cached segment function and the forced twin
    # are jitted); the single call takes the _simulate_arrays decision, same arguments.
    segment_jit = (
        True
        if (continuation is not None or return_state)
        else runtime_cfg.resolve_jit(sim.n_steps, self.params["emitter"].n_neurons)
    )
    metadata: dict[str, Any] = {
        "config_hash": config_hash(self.cfg),
        "source_calibration_status": self.cfg.metadata.get("source_calibration_status"),
        "representation": "relative",
        "field_claim_level": "proxy_readout",
        "paradigm": paradigm_meta,
        "duration_ms": float(sim.duration_ms),
        "dt_ms": float(sim.dt_ms),
        "n_steps": int(sim.n_steps),
        "record_sources": bool(sim.record_sources),
        "record_fields": bool(sim.record_fields),
        "plasticity_gain": sim.plasticity,
        "runtime": {**runtime_cfg.runtime_report(effective_jit=segment_jit),
                    "recurrent_backend": requested_backend},
        "recurrent_backend": executed_backend,
        "synaptic_kernel": runtime_cfg.synaptic_kernel,
        "source_model": _SOURCE_PROXY_METADATA,
        "neuron_metadata": self.static.get("neuron_metadata"),
        "neuron_metadata_summary": self.static.get("neuron_metadata_summary"),
        "ablation": ablation_mode,
    }
    # v0.2.0: Add source bookkeeping metadata for theoretical validation.
    metadata["source_bookkeeping"] = {
        "source_mode": _SOURCE_PROXY_METADATA.get("source_mode"),
        "source_mode_class": _SOURCE_PROXY_METADATA.get("source_mode_class"),
        "source_contract": _SOURCE_PROXY_METADATA.get("source_contract"),
        "source_projection_mode": self.cfg.metadata.get(
            "source_projection_mode", "proxy_no_field_solve"
        ),
        "source_decomposition": self.cfg.metadata.get(
            "source_decomposition", "proxy_reduced_emitter"
        ),
        "source_calibration_status": _SOURCE_PROXY_METADATA.get("source_calibration_status"),
        "representation": _SOURCE_PROXY_METADATA["source_contract"]["representation"],
        "calibration_transform": _SOURCE_PROXY_METADATA["source_contract"]["calibration"],
        "synaptic_current_counting": _SOURCE_PROXY_METADATA.get(
            "double_count_synaptic_current_guard"
        ),
        "source_mode_exclusive": True,
        "physical_amplitude_calibrated": _SOURCE_PROXY_METADATA.get(
            "physical_amplitude_calibrated", False
        ),
        "double_count_guard": "passed",
        "double_count_evidence": _SOURCE_PROXY_METADATA.get("double_count_evidence"),
    }
    if poisson_final_step is not None:
        metadata["poisson_field_final_step"] = poisson_final_step
    if sim.gaussian_drive is not None:
        # Recorded only when declared so default receipts stay unchanged.
        metadata["gaussian_drive"] = {
            "std_by_cell_type": {
                str(k): float(v)
                for k, v in sorted(sim.gaussian_drive["std_by_cell_type"].items())
            }
        }
    if schedule is not None:
        metadata["stimulus_injection_status"] = "native_drive_schedule_v0.0.12"
        metadata["stimulus_schedule"] = schedule.to_dict()
        if isinstance(paradigm, ParadigmCondition):
            metadata["condition_name"] = paradigm.name
            metadata["has_omission"] = paradigm.has_omission()
    if effective_noise is not None:
        metadata["realized_noise"] = {
            "rate_hz": float(effective_noise.rate_hz),
            "amplitude": float(effective_noise.amplitude),
            "seed": int(effective_noise.seed),
            "target": str(effective_noise.target),
        }
    _drive_spec = (self.cfg.metadata or {}).get("drive")
    if isinstance(_drive_spec, dict) and "baseline_drive_by_cell_type" in _drive_spec:
        metadata["realized_drive"] = dict(_drive_spec["baseline_drive_by_cell_type"])
    if sim.poisson_drive is not None:
        _poisson_receipt: dict[str, object] = {
            "rate_hz": float(sim.poisson_drive.get("rate_hz", 2.0)),
            "amplitude": float(sim.poisson_drive.get("amplitude", 0.5)),
            "target": str(sim.poisson_drive.get("target", "all")),
            "seed": int(sim.poisson_drive.get("seed", sim.seed + 7919)),
            "status": "stochastic_drive_applied",
            "chunk_index": int(_chunk),
            "chunk_seed": int(poisson_chunk_seed(
                int(sim.poisson_drive.get("seed", sim.seed + 7919)), int(_chunk))),
        }
        if "counts" in sim.poisson_drive:
            # Recorded only when declared so default receipts stay unchanged.
            _poisson_receipt["counts"] = int(sim.poisson_drive["counts"])
        metadata["poisson_drive"] = _poisson_receipt
    if runtime_cfg.edge_delivery == "event":
        metadata["edge_delivery"] = {"mode": "event", **self._last_event_delivery}
    if getattr(runtime_cfg, "enable_homeostasis", False):
        diag = getattr(self, "_last_homeostasis_diag", None)
        metadata["homeostasis"] = _simulate_homeostasis_metadata(runtime_cfg, diag)
    if getattr(runtime_cfg, "enable_hdp", False):
        diag = getattr(self, "_last_hdp_diag", None)
        metadata["hdp"] = _simulate_hdp_metadata(runtime_cfg, diag)
    signals = Signals(
        time_ms=time_ms,
        V_m=voltages.astype(runtime_cfg.jnp_dtype),
        spikes=spikes,
        sources=sources.astype(runtime_cfg.jnp_dtype) if sim.record_sources else None,
        field=_store_field(field_output, runtime_cfg),
        metadata=metadata,
    )
    if return_state:
        return signals, continuation_out
    return signals


def _simulate_homeostatic_ei(
    self: "Model",
    sim: Simulation,
    key: jax.Array,
    runtime_cfg: RuntimeConfig,
) -> Signals:
    """The homeostatic_ei emitter family's ``simulate()`` path -- the
    second canonical HDP sanity circuit (see
    ``jaxfne/emitters_homeostatic_ei.py``). Duplicates only the
    family-agnostic parts of :meth:`simulate` (time axis, field
    projection, metadata scaffold, ``Signals`` construction); does not
    call ``_simulate_homeostasis_metadata``/``_simulate_hdp_metadata``
    (those assume the edge-list HDP kernel's diagnostic shape) -- HDP
    metadata here is built directly from ``G_history``/``H_history``.
    """
    emitter: HomeostaticEIParams = self.params["emitter"]
    with _device_scope(runtime_cfg.selected_backend):
        voltages, spikes, sources, G_history, H_history, diag = simulate_homeostatic_ei(
            emitter,
            n_steps=sim.n_steps,
            dt_ms=sim.dt_ms,
            key=key,
            activation_rule=emitter.activation_rule_name,
            conductance_rule=emitter.conductance_rule_name,
            homeostasis_rule=emitter.homeostasis_rule_name,
            dtype=runtime_cfg.compute_dtype,
            bound_mode=emitter.bound_mode,
        )
    time_ms = jnp.arange(sim.n_steps, dtype=runtime_cfg.jnp_compute_dtype) * jnp.asarray(
        sim.dt_ms, dtype=runtime_cfg.jnp_compute_dtype
    )
    source_mode = "homeostatic_ei_activity_proxy"
    source_mode_class = "specialized"
    source_decomposition = "homeostatic_ei_activity_trace"
    source_contract = {
        "native_current": "homeostatic_ei_activity_trace",
        "spike_term": "none",
        "gain_owner": "HomeostaticEIParams.source_scale",
        "sign_convention": "activity trace sign follows emitter state",
        "support": "time_by_neuron",
        "normalization": "per_neuron_source_scale",
        "representation": "relative",
        "calibration": "explicit_boundary_transform",
    }
    field_output = None
    if sim.record_fields:
        positions = jnp.asarray(self.params["positions"], dtype=runtime_cfg.jnp_compute_dtype)
        # bfloat16 is storage only: the projection runs at the compute dtype. The
        # proxy refuses bfloat16 by name (see _resolve_proxy_dtype).
        field_output = project_laminar_sources(
            sources=sources,
            positions=positions,
            n_contacts=self.static.get("n_contacts", 16),
            dtype=runtime_cfg.compute_dtype,
            column_height_mm=self.params.get("column_height_mm"),
        )
        field_output = replace(
            field_output,
            diagnostics={
                **field_output.diagnostics,
                "source_calibration_status": emitter.source_calibration_status,
                "source_mode": source_mode,
                "source_mode_class": source_mode_class,
                "source_decomposition": source_decomposition,
                "source_contract": source_contract,
            },
        )
    metadata: dict[str, Any] = {
        "config_hash": config_hash(self.cfg),
        "emitter_family": "homeostatic_ei",
        "source_mode": source_mode,
        "source_mode_class": source_mode_class,
        "source_decomposition": source_decomposition,
        "source_contract": source_contract,
        "representation": "relative",
        "source_calibration_status": emitter.source_calibration_status,
        "calibration_transform": "explicit_boundary_transform",
        "physical_amplitude_calibrated": False,
        "field_claim_level": "proxy_readout",
        "duration_ms": float(sim.duration_ms),
        "dt_ms": float(sim.dt_ms),
        "n_steps": int(sim.n_steps),
        # simulate_homeostatic_ei is jax.jit-decorated: the kernel always compiles.
        "runtime": runtime_cfg.runtime_report(effective_jit=True),
        "hdp": {
            "enabled": True,
            "rules": {
                "activation_rule": emitter.activation_rule_name,
                "conductance_rule": emitter.conductance_rule_name,
                "homeostasis_rule": emitter.homeostasis_rule_name,
                "bound_mode": emitter.bound_mode,
            },
            "H_trace": _storage(H_history, runtime_cfg),
            "G_trace": _storage(G_history, runtime_cfg),
            "error": bool(diag["error"]),
        },
    }
    return Signals(
        time_ms=time_ms,
        V_m=voltages.astype(runtime_cfg.jnp_dtype),
        spikes=spikes,
        sources=sources.astype(runtime_cfg.jnp_dtype) if sim.record_sources else None,
        field=_store_field(field_output, runtime_cfg),
        metadata=metadata,
    )


def _non_adex_family_name(emitter: Any) -> str:
    """Human-readable emitter family name for non-``AdExParams`` refusal messages."""
    from .emitters_adex2comp import AdEx2CompParams

    if isinstance(emitter, IzhikevichParams):
        return "izhikevich"
    if isinstance(emitter, HHParams):
        return "hh"
    if type(emitter).__name__ == "JansenRitColumnParams":
        return "jansen_rit"
    if isinstance(emitter, LIFNetworkParams):
        return "lif"
    if isinstance(emitter, RateNetworkParams):
        return "rate"
    if isinstance(emitter, HomeostaticEIParams):
        return "homeostatic_ei"
    if isinstance(emitter, AdEx2CompParams):
        return "adex2comp"
    return type(emitter).__name__


def _refuse_unsupported_sim_field(model: "Model", field_name: str, val: Any, detail: str) -> None:
    if val is None:
        return
    emitter = model.params["emitter"]
    if isinstance(emitter, AdExParams):
        return
    family = _non_adex_family_name(emitter)
    raise ValueError(
        f"Simulation({field_name}=...) is not realized for emitter family '{family}': {detail}; "
        f"the '{family}' route has no {field_name} path"
    )


def _refuse_silence_family(model: "Model", sim: Simulation) -> None:
    """Refuse ``Simulation(silence=...)`` outside the adex route, naming the family."""
    _refuse_unsupported_sim_field(
        model, "silence", sim.silence, "silence masks emitted AdEx spikes from an onset step"
    )


def _refuse_replace_family(model: "Model", sim: Simulation) -> None:
    """Refuse ``Simulation(replace=...)`` outside the adex route, naming the family."""
    _refuse_unsupported_sim_field(
        model, "replace", sim.replace, "replace swaps emitted AdEx spikes for Poisson draws"
    )


def _refuse_edge_gain_family(model: "Model", sim: Simulation) -> None:
    """Refuse ``Simulation(edge_gain=...)`` outside the adex route, naming the family."""
    _refuse_unsupported_sim_field(
        model, "edge_gain", sim.edge_gain, "edge_gain scales masked AdEx E->E arrivals per step"
    )


def _refuse_source_feedback_family(model: "Model", sim: Simulation) -> None:
    """Refuse ``Simulation(source_feedback=...)`` outside the adex route, naming the family."""
    _refuse_unsupported_sim_field(
        model, "source_feedback", sim.source_feedback, "source_feedback records or feeds back source currents on the AdEx route"
    )


def _schedule_summary(entry) -> dict:
    """``{n_steps, min, max, mean}`` of a declared ``rate_schedule_hz`` in Hz."""
    arr = _np_host.asarray(entry["rate_schedule_hz"], dtype=_np_host.float64)
    return {
        "n_steps": int(arr.shape[0]),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
    }


def _refuse_adex_inputs(
    model: "Model", sim: Simulation, paradigm: Any, continuation: Any, return_state: bool
) -> None:
    """Refuse the simulate() inputs the adex route does not consume, naming each.

    The argument refusals come first; every Simulation and RuntimeConfig field is then checked
    against the allowlist (``_construct_adex.ADEX_CONSUMED``).
    """
    from ._construct_adex import refuse_adex_simulation

    if continuation is not None or return_state:
        raise ValueError(
            "simulate(continuation=..., return_state=...) is not realized for emitter family "
            "'adex': the route has no full-state continuation"
        )
    if paradigm is not None:
        raise ValueError(
            "simulate(paradigm=...) is not realized for emitter family 'adex': the route has no "
            "input current, so a paradigm would not drive the cells"
        )
    refuse_adex_simulation(sim, model.cfg)


def _adex_drive_fingerprint(drive_kwargs: Mapping[str, Any]) -> tuple:
    """Hashable static fingerprint of ``adex`` / ``adex2comp`` drive kwargs excluding RNG ``key``."""
    import hashlib

    items: list[tuple[Any, ...]] = []
    for k in sorted(k for k in drive_kwargs if k != "key"):
        v = drive_kwargs[k]
        if hasattr(v, "shape"):
            arr = _np_host.asarray(v)
            items.append((k, tuple(arr.shape), str(arr.dtype), hashlib.sha256(arr.tobytes()).hexdigest()))
        else:
            items.append((k, repr(v)))
    return tuple(items)


def _run_cached_adex_sim(
    self: "Model",
    cache_key: tuple,
    shared_key: tuple,
    guard_name: str,
    target_fn: Any,
    shared_args: tuple[Any, ...],
    *,
    n_neurons: int,
    n_edges: int,
    n_steps: int,
    runtime_cfg: RuntimeConfig,
    wrap_model_cache: Any,
) -> dict[str, Any]:
    """Run ``target_fn`` under ``_SHARED_COMPILED_CACHE`` + ``make_recompilation_guard``."""
    import time
    from .validation import make_recompilation_guard

    if not hasattr(self, "_compiled_cache"):
        object.__setattr__(self, "_compiled_cache", _CompiledCache())
    if not hasattr(self, "_warmup_times"):
        object.__setattr__(self, "_warmup_times", [])

    with _device_scope(runtime_cfg.selected_backend):
        if shared_key not in _SHARED_COMPILED_CACHE:
            guarded = make_recompilation_guard(
                target_fn,
                name=guard_name,
                recompilation_guard=runtime_cfg.recompilation_guard,
                B=1,
                Z=int(n_edges),
                C=int(n_neurons),
                T=int(n_steps),
                cache_key=shared_key,
            )
            shared_fn = jax.jit(guarded)
            _SHARED_COMPILED_CACHE[shared_key] = shared_fn
            self._compiled_cache[cache_key] = wrap_model_cache(shared_fn)
            t0 = time.perf_counter()
            out = shared_fn(*shared_args)
            t1 = time.perf_counter()
            self._warmup_times.append(t1 - t0)
            return out
        shared_fn = _SHARED_COMPILED_CACHE[shared_key]
        if cache_key not in self._compiled_cache:
            self._compiled_cache[cache_key] = wrap_model_cache(shared_fn)
        return shared_fn(*shared_args)


def _simulate_adex(self: "Model", sim: Simulation, runtime_cfg: RuntimeConfig) -> Signals:
    """The adex emitter family's ``simulate()`` path (``jaxfne/emitters_adex.py``).

    Runs the conductance kernel on the compiled edges (``_construct_adex.adex_kernel_args``
    supplies its arguments). ``Simulation(poisson_drive=...)`` adds the CAMINOS external
    drive (``_construct_adex.adex_external_drive_kwargs`` supplies the kernel's ``ext_*``
    arguments, including a per-step ``rate_schedule_hz`` in place of ``rate_hz``);
    without it the cells start at rest and run with no drive. ``Simulation(silence=...)``
    masks the emitted spikes of a per-type subset from an onset step
    (``_construct_adex.adex_silence_kwargs``; each cell's own state keeps evolving).
    ``Simulation(replace=...)`` swaps the emitted spikes of a per-type subset for
    independent per-step Poisson draws at each type's ``rate_hz``
    (``_construct_adex.adex_replace_kwargs``; silence still wins on overlap).
    ``Simulation(edge_gain=...)`` scales the ``|w|`` of masked E->E arrivals
    per step (``_construct_adex.adex_edge_gain_kwargs``).
    No field is built (``field`` is None).
    """
    from ._construct_adex import (
        adex_edge_gain_kwargs,
        adex_external_drive_kwargs,
        adex_kernel_args,
        adex_replace_kwargs,
        adex_silence_kwargs,
        adex_source_feedback_kwargs,
    )

    dtype = runtime_cfg.jnp_compute_dtype
    kwargs = adex_kernel_args(self, sim.dt_ms, dtype=runtime_cfg.compute_dtype)
    drive_kwargs = adex_external_drive_kwargs(self, sim)
    silence_mask, silence_onset, silence_record = adex_silence_kwargs(self, sim)
    replace_mask, replace_lam, replace_key, replace_record = adex_replace_kwargs(self, sim)
    gain_mask, gain_sched, gain0_mask, gain_record = adex_edge_gain_kwargs(self, sim)
    sf_arg, sf_record = adex_source_feedback_kwargs(self, sim)
    gain_call: dict[str, Any] = {}
    if gain_mask is not None:
        gain_call["edge_gain_mask"] = gain_mask
        gain_call["edge_gain_schedule"] = gain_sched
        if "edge0_pre" in kwargs:
            gain_call["edge0_gain_mask"] = gain0_mask

    hdp_on = bool(getattr(runtime_cfg, "enable_hdp", False))
    hp = dict(runtime_cfg.hdp_params or {})
    hdp_rule_name: str | None = None
    n_neurons = int(kwargs["params"].C_pF.shape[0])
    effective_jit = runtime_cfg.resolve_jit(sim.n_steps, n_neurons)
    used_jit = False
    if not hdp_on:
        _refuse_unrealized_hdp_params(runtime_cfg, consumed=(), route="adex")
        can_jit = (
            effective_jit
            and ("edge0_pre" not in kwargs)
            and (sf_arg is None)
            and ("extm_targets" not in drive_kwargs)
            and ("ext_target_groups" not in drive_kwargs)
        )
        if can_jit:
            from .emitters_adex import AdExParams

            dyn_key = drive_kwargs.get("key")
            static_drive = {k: v for k, v in drive_kwargs.items() if k != "key"}
            _params_obj = kwargs["params"]
            _entry_labels = tuple(_params_obj.labels)
            _param_arrays = tuple(_params_obj[:-1])
            _edge_weight = kwargs.get("edge_weight_nS")
            _has_i_ext = "I_ext_pA" in kwargs
            _i_ext = kwargs.get("I_ext_pA")
            _static_kwargs = {
                k: v for k, v in kwargs.items() if k not in ("params", "edge_weight_nS", "I_ext_pA")
            }
            _n_edges = int(_edge_weight.shape[0]) if _edge_weight is not None else 0
            manip_fp = _adex_drive_fingerprint(
                {
                    "silence_mask": silence_mask,
                    "silence_onset": int(silence_onset),
                    "replace_mask": replace_mask,
                    "replace_lam": replace_lam,
                    "has_replace_key": replace_key is not None,
                    **gain_call,
                }
            )
            cache_key = (
                "simulate_adex",
                int(sim.n_steps),
                float(sim.dt_ms),
                str(runtime_cfg.compute_dtype),
                str(runtime_cfg.selected_backend),
                str(runtime_cfg.edge_delivery),
                dyn_key is not None,
                _adex_drive_fingerprint(drive_kwargs),
                manip_fp,
            )
            shared_key = cache_key + (
                ("adex_labels", _entry_labels),
                ("param_arrays_sig", _pytree_structural_sig(_param_arrays)),
                ("edge_weight_sig", _pytree_structural_sig(_edge_weight)),
                ("has_i_ext", _has_i_ext),
                ("i_ext_sig", _pytree_structural_sig(_i_ext)),
                ("dyn_key_sig", _pytree_structural_sig(dyn_key)),
                ("replace_key_sig", _pytree_structural_sig(replace_key)),
                ("static_kwargs", _tree_fingerprint(_static_kwargs)),
            )
            # The compiled function kept in _SHARED_COMPILED_CACHE is traced again when JAX drops
            # its code: it reads private copies, since these arrays may be the caller's own.
            _entry_static_kwargs = _private_copy(_static_kwargs)
            _entry_static_drive = _private_copy(static_drive)
            _entry_gain_call = _private_copy(gain_call)
            _entry_silence_mask = _private_copy(silence_mask)
            _entry_replace_mask = _private_copy(replace_mask)
            _entry_replace_lam = _private_copy(replace_lam)
            _entry_onset = int(silence_onset)
            _has_dyn_key = dyn_key is not None
            _n_steps_i = int(sim.n_steps)
            _dt_f = float(sim.dt_ms)
            _edge_delivery = runtime_cfg.edge_delivery

            def _run_adex(param_arrays_in, ew_in, i_ext_in, dk_in, rk_in):
                p_run = AdExParams(*param_arrays_in, labels=_entry_labels)
                kw_run = dict(_entry_static_kwargs)
                if ew_in is not None:
                    kw_run["edge_weight_nS"] = ew_in
                if _has_i_ext:
                    kw_run["I_ext_pA"] = i_ext_in
                dk = {"key": dk_in} if _has_dyn_key else {}
                return simulate_adex(
                    params=p_run,
                    **kw_run,
                    **_entry_static_drive,
                    **dk,
                    n_steps=_n_steps_i,
                    dt_ms=_dt_f,
                    record_v=True,
                    spike_out_mask=_entry_silence_mask,
                    spike_out_onset_step=_entry_onset,
                    spike_replace_mask=_entry_replace_mask,
                    spike_replace_lam=_entry_replace_lam,
                    spike_replace_key=rk_in,
                    edge_delivery=_edge_delivery,
                    **_entry_gain_call,
                )

            _has_rep_key = replace_key is not None

            def _wrap_adex(
                shared_fn,
                _pa=_param_arrays,
                _ew=_edge_weight,
                _ie=_i_ext,
                _has_dk=_has_dyn_key,
                _has_rk=_has_rep_key,
            ):
                def _entry(*args):
                    idx = 0
                    dk_arg = None
                    if _has_dk:
                        dk_arg = args[idx]
                        idx += 1
                    rk_arg = args[idx] if _has_rk else None
                    return shared_fn(_pa, _ew, _ie, dk_arg, rk_arg)

                return _entry

            out = _run_cached_adex_sim(
                self,
                cache_key,
                shared_key,
                "simulate_adex",
                _run_adex,
                (_param_arrays, _edge_weight, _i_ext, dyn_key, replace_key),
                n_neurons=n_neurons,
                n_edges=_n_edges,
                n_steps=sim.n_steps,
                runtime_cfg=runtime_cfg,
                wrap_model_cache=_wrap_adex,
            )
            used_jit = True
        else:
            out = simulate_adex(
                **kwargs, **drive_kwargs, n_steps=sim.n_steps, dt_ms=sim.dt_ms, record_v=True,
                spike_out_mask=silence_mask, spike_out_onset_step=int(silence_onset),
                spike_replace_mask=replace_mask, spike_replace_lam=replace_lam,
                spike_replace_key=replace_key,
                edge_delivery=runtime_cfg.edge_delivery,
                source_feedback=sf_arg,
                **gain_call,
            )
    else:
        from .emitters_adex import simulate_adex_hdp_registered
        from .hdp_rule import is_registered_hdp_rule, list_registered_hdp_rules

        if str(getattr(runtime_cfg, "edge_delivery", "ring")) == "event":
            raise ValueError(
                "RuntimeConfig(enable_hdp=True) on emitter family 'adex' does not realize "
                "edge_delivery='event'"
            )
        if "edge0_pre" in kwargs:
            raise ValueError(
                "RuntimeConfig(enable_hdp=True) on emitter family 'adex' does not realize "
                "delay-0 edges / intra_step_rounds"
            )
        if "extm_targets" in drive_kwargs:
            raise ValueError(
                "RuntimeConfig(enable_hdp=True) on emitter family 'adex' does not realize "
                "multi-entry poisson_drive lists"
            )
        if "ext_target_groups" in drive_kwargs:
            raise ValueError(
                "RuntimeConfig(enable_hdp=True) on emitter family 'adex' does not realize "
                "grouped poisson_drive rate_hz lists"
            )
        if "ext_delay_steps" in drive_kwargs and int(drive_kwargs["ext_delay_steps"]) == 0:
            raise ValueError(
                "RuntimeConfig(enable_hdp=True) on emitter family 'adex' does not realize "
                "same-step poisson_drive (ext_delay_steps=0 / same_step=True)"
            )
        if (
            sim.silence is not None
            or sim.replace is not None
            or sim.edge_gain is not None
        ):
            raise ValueError(
                "RuntimeConfig(enable_hdp=True) on emitter family 'adex' does not realize "
                "Simulation(silence=..., replace=..., edge_gain=...)"
            )
        if sim.source_feedback is not None:
            raise ValueError(
                "RuntimeConfig(enable_hdp=True) on emitter family 'adex' does not realize "
                "Simulation(source_feedback=...)"
            )
        if any(k in self.params for k in ("hdp_initial_H", "hdp_initial_w")) or any(
            k in hp for k in ("with_hdp_initial_state", "hdp_initial_H", "hdp_initial_w")
        ):
            raise ValueError(
                "RuntimeConfig(enable_hdp=True) on emitter family 'adex' does not realize "
                "with_hdp_initial_state / hdp_initial_*"
            )
        refused_hp = sorted(set(hp) - _ADEX_HDP_CONSUMED_KEYS, key=repr)
        if refused_hp:
            raise ValueError(
                f"hdp_params keys {refused_hp} are not consumed on emitter family 'adex' "
                f"(consumed: {sorted(_ADEX_HDP_CONSUMED_KEYS)}); leave them unset"
            )
        raw_rule = hp.get("hdp_rule")
        if not is_registered_hdp_rule(raw_rule):
            raise ValueError(
                "RuntimeConfig(enable_hdp=True) on emitter family 'adex' needs a "
                f"registered hdp_rule; got hdp_rule={raw_rule!r} (registered: "
                f"{list(list_registered_hdp_rules())})"
            )
        hdp_rule_name = str(raw_rule)
        out = simulate_adex_hdp_registered(
            **kwargs,
            **drive_kwargs,
            n_steps=sim.n_steps,
            dt_ms=sim.dt_ms,
            record_v=True,
            hdp_rule=hdp_rule_name,
            hdp_rule_params=hp.get("hdp_rule_params", {}),
            plasticity_mask=hp.get("plasticity_mask"),
        )
    time_ms = jnp.arange(sim.n_steps, dtype=dtype) * jnp.asarray(sim.dt_ms, dtype=dtype)
    static = self.static["adex"]
    metadata: dict[str, Any] = {
        "config_hash": config_hash(self.cfg),
        "emitter_family": "adex",
        "step_order": kwargs["step_order"],
        "decay": kwargs["decay"],
        "n_edges": int(static["pre"].shape[0]),
        "edge_seed": int(static["edge_seed"]),
        "duration_ms": float(sim.duration_ms),
        "dt_ms": float(sim.dt_ms),
        "n_steps": int(sim.n_steps),
        "runtime": runtime_cfg.runtime_report(effective_jit=used_jit),
        "recurrent_backend": "edge_list",  # the route's only kernel (P-062)
        "physical_amplitude_calibrated": False,
        "network": static["network"],
        "receptors": list(static["receptor_names"]),
        "rules": [name for name, _ in static["rules"]],
        "neuron_metadata": self.static.get("neuron_metadata"),
        "neuron_metadata_summary": self.static.get("neuron_metadata_summary"),
        "V_m_unit": "mV",
        # The route records no sources and no field; the record flags change nothing here.
        "not_recorded": ["sources", "field"],
    }
    if "event_delivery" in out:
        ev = out["event_delivery"]
        metadata["edge_delivery"] = {
            "mode": "event",
            **{
                k: (
                    bool(v)
                    if k == "order_exact"
                    else [int(x) for x in v]
                    if isinstance(v, (list, tuple))
                    else int(v)
                    if isinstance(v, (bool, int, _np_host.integer, jax.Array))
                    else v
                )
                for k, v in ev.items()
            },
        }
    if "edge0_pre" in kwargs:
        import numpy as _np_fp

        _unres = _np_fp.asarray(
            out["fixed_point_unresolved"], dtype=_np_fp.int64
        ).reshape(-1)
        _n_unres = int(_unres.sum())
        if _n_unres:
            raise ValueError(
                "intra-step fixed point reached its cap intra_step_rounds="
                f"{int(kwargs['intra_step_rounds'])} "
                f"with {_n_unres} undelivered same-step spikes, "
                f"first at step {int(_np_fp.argmax(_unres > 0))}; raise intra_step_rounds"
            )
        metadata["intra_step_fixed_point"] = {
            "rounds": int(kwargs["intra_step_rounds"]),
            "n_delay0_edges": int(kwargs["edge0_pre"].shape[0]),
            "rule": "or-monotone re-step from pre-step state until quiescence, rounds capped",
            "n_unresolved_spikes": 0,
            "max_rounds_used": int(
                _np_fp.asarray(out["fixed_point_rounds"], dtype=_np_fp.int64)
                .reshape(-1)
                .max()
            ),
        }
    if sim.poisson_drive is not None:
        if isinstance(sim.poisson_drive, (list, tuple)):
            from ._construct_adex import _entry_zero_rate

            solo_drive = (
                sim.poisson_drive[0]
                if len(sim.poisson_drive) == 1
                and not _entry_zero_rate(sim.poisson_drive[0])
                else None
            )
            if solo_drive is not None:
                metadata["poisson_drive"] = {
                    "n_sources": int(solo_drive["n_sources"]),
                    "weight_nS": float(solo_drive["weight_nS"]),
                    "mechanism": str(solo_drive["mechanism"]),
                    "target_cell_types": list(solo_drive["target_cell_types"]),
                    "delay_ms": float(solo_drive["delay_ms"]),
                    "seed": int(solo_drive["seed"]),
                    "status": "stochastic_drive_applied",
                }
                if solo_drive.get("target_layers") is not None:
                    metadata["poisson_drive"]["target_layers"] = list(solo_drive["target_layers"])
                if "rate_schedule_hz" in solo_drive:
                    metadata["poisson_drive"]["rate_schedule_hz"] = _schedule_summary(
                        solo_drive
                    )
                    metadata["poisson_drive"]["ext_lambda_mean"] = float(
                        _np_host.asarray(drive_kwargs["ext_lambda"]).mean()
                    )
                else:
                    metadata["poisson_drive"]["rate_hz"] = float(solo_drive["rate_hz"])
                    metadata["poisson_drive"]["ext_lambda"] = float(
                        drive_kwargs["ext_lambda"]
                    )
            else:
                recorded_entries = []
                for entry in sim.poisson_drive:
                    recorded = {
                        "n_sources": int(entry["n_sources"]),
                        "weight_nS": float(entry["weight_nS"]),
                        "mechanism": str(entry["mechanism"]),
                        "target_cell_types": list(entry["target_cell_types"]),
                        "delay_ms": float(entry["delay_ms"]),
                        "seed": int(entry["seed"]),
                    }
                    if "rate_schedule_hz" in entry:
                        summary = _schedule_summary(entry)
                        recorded["rate_schedule_hz"] = summary
                        recorded["ext_lambda_mean"] = float(
                            int(entry["n_sources"])
                            * summary["mean"]
                            * float(sim.dt_ms)
                            / 1000.0
                        )
                    else:
                        recorded["rate_hz"] = float(entry["rate_hz"])
                        recorded["ext_lambda"] = float(
                            int(entry["n_sources"]) * float(entry["rate_hz"])
                            * float(sim.dt_ms) / 1000.0
                        )
                    for bound in ("t_start_ms", "t_stop_ms"):
                        if bound in entry:
                            recorded[bound] = float(entry[bound])
                    if entry.get("target_layers") is not None:
                        recorded["target_layers"] = list(entry["target_layers"])
                    recorded_entries.append(recorded)
                metadata["poisson_drive"] = {
                    "entries": recorded_entries,
                    "status": "stochastic_drive_applied",
                }
        elif isinstance(sim.poisson_drive.get("rate_hz"), (list, tuple)):
            rates = [float(r) for r in sim.poisson_drive["rate_hz"]]
            per_group = [float(v) for v in _np_host.asarray(drive_kwargs["ext_lambda"])[0]]
            sizes = _np_host.asarray(drive_kwargs["ext_target_groups"])
            metadata["poisson_drive"] = {
                "n_sources": int(sim.poisson_drive["n_sources"]),
                "rate_hz": rates,
                "weight_nS": float(sim.poisson_drive["weight_nS"]),
                "mechanism": str(sim.poisson_drive["mechanism"]),
                "target_cell_types": list(sim.poisson_drive["target_cell_types"]),
                "delay_ms": float(sim.poisson_drive["delay_ms"]),
                "seed": int(sim.poisson_drive["seed"]),
                "ext_lambda": float(sum(per_group)),
                "ext_lambda_per_group": per_group,
                "ext_target_group_sizes": [int(_np_host.sum(sizes == g)) for g in range(len(rates))],
                "key_derivation": "per-group keys fold_in(fold_in(key, g), t)",
                "status": "stochastic_drive_applied",
            }
        elif "rate_schedule_hz" in sim.poisson_drive:
            metadata["poisson_drive"] = {
                "n_sources": int(sim.poisson_drive["n_sources"]),
                "rate_schedule_hz": _schedule_summary(sim.poisson_drive),
                "weight_nS": float(sim.poisson_drive["weight_nS"]),
                "mechanism": str(sim.poisson_drive["mechanism"]),
                "target_cell_types": list(sim.poisson_drive["target_cell_types"]),
                "delay_ms": float(sim.poisson_drive["delay_ms"]),
                "seed": int(sim.poisson_drive["seed"]),
                "ext_lambda_mean": float(
                    _np_host.asarray(drive_kwargs["ext_lambda"]).mean()
                ),
                "status": "stochastic_drive_applied",
            }
        else:
            metadata["poisson_drive"] = {
                "n_sources": int(sim.poisson_drive["n_sources"]),
                "rate_hz": float(sim.poisson_drive["rate_hz"]),
                "weight_nS": float(sim.poisson_drive["weight_nS"]),
                "mechanism": str(sim.poisson_drive["mechanism"]),
                "target_cell_types": list(sim.poisson_drive["target_cell_types"]),
                "delay_ms": float(sim.poisson_drive["delay_ms"]),
                "seed": int(sim.poisson_drive["seed"]),
                "ext_lambda": float(drive_kwargs["ext_lambda"]),
                "status": "stochastic_drive_applied",
            }
        if not isinstance(sim.poisson_drive, (list, tuple)):
            if sim.poisson_drive.get("same_step", False) is True:
                metadata["poisson_drive"]["same_step"] = True
            if sim.poisson_drive.get("target_layers") is not None:
                metadata["poisson_drive"]["target_layers"] = list(sim.poisson_drive["target_layers"])
    if silence_record is not None:
        metadata["silence"] = silence_record
    if replace_record is not None:
        metadata["replace"] = replace_record
    if gain_record is not None:
        metadata["edge_gain"] = gain_record
    if sf_record is not None:
        metadata["source_feedback"] = sf_record
    if hdp_rule_name is not None:
        metadata["hdp_rule"] = hdp_rule_name
        metadata["hdp_rule_registered"] = True
        import numpy as _np_adex

        object.__setattr__(
            self,
            "_last_hdp_diag",
            {
                "H_final": _np_adex.asarray(out["H_final"], dtype=float),
                "w_final": _np_adex.asarray(out["w_final_nS"], dtype=float),
                "aux_final": _np_adex.asarray(out["aux_final"], dtype=float),
                "b_final": _np_adex.asarray(out["b_final"], dtype=float),
                "H_trace": out.get("H_trace"),
                "w_trace": out.get("w_trace_nS"),
            },
        )
    return Signals(
        time_ms=time_ms,
        V_m=out["V_mV"].astype(runtime_cfg.jnp_dtype),
        spikes=out["spikes"],
        sources=None,
        field=None,
        metadata=metadata,
        q=out.get("q"),
    )


def _refuse_adex2comp_inputs(
    self: "Model",
    sim: Simulation,
    paradigm: Any,
    continuation: Any,
    return_state: bool,
) -> None:
    """Refuse simulation inputs not realized on the ``adex2comp`` route."""
    from ._construct_adex2comp import refuse_adex2comp_simulation

    refuse_adex2comp_simulation(sim, self.cfg)
    if paradigm is not None:
        raise ValueError("Simulation(paradigm=...) is not realized on emitter family 'adex2comp'")
    if continuation is not None or return_state:
        raise ValueError("simulate(continuation=..., return_state=...) is not realized on emitter family 'adex2comp'")
    if getattr(sim, "ablation", None) is not None:
        raise ValueError("Simulation.ablation is not realized on emitter family 'adex2comp'")


def _simulate_adex2comp(self: "Model", sim: Simulation, runtime_cfg: RuntimeConfig) -> Signals:
    """The ``adex2comp`` emitter family's ``simulate()`` path."""
    from ._construct_adex2comp import adex2comp_external_drive_kwargs, adex2comp_kernel_args
    from .hdp_rule import is_registered_hdp_rule, list_registered_hdp_rules

    dtype = runtime_cfg.jnp_compute_dtype
    kwargs = adex2comp_kernel_args(self, sim.dt_ms, dtype=runtime_cfg.compute_dtype)
    drive_kwargs = adex2comp_external_drive_kwargs(self, sim)
    if "ext_target_groups" in drive_kwargs:
        raise ValueError(
            "Simulation.poisson_drive grouped poisson_drive rate_hz lists are not realized on "
            "emitter family 'adex2comp'"
        )
    if "ext_t_start_steps" in drive_kwargs or "ext_t_stop_steps" in drive_kwargs:
        raise ValueError(
            "Simulation.poisson_drive t_start_ms / t_stop_ms windows are not realized on "
            "emitter family 'adex2comp'"
        )
    if isinstance(sim.poisson_drive, (list, tuple)) or "extm_targets" in drive_kwargs:
        raise ValueError(
            "Simulation.poisson_drive list form is not realized on emitter family 'adex2comp'"
        )

    hdp_on = bool(getattr(runtime_cfg, "enable_hdp", False))
    hp = dict(runtime_cfg.hdp_params or {})
    hdp_rule_name: str | None = None
    edge_delivery = (
        "event" if str(getattr(runtime_cfg, "edge_delivery", "all_edges")) == "event" else "all_edges"
    )
    n_neurons = int(kwargs["params"].Cs_pF.shape[0])
    effective_jit = runtime_cfg.resolve_jit(sim.n_steps, n_neurons)
    used_jit = False
    if not hdp_on:
        _refuse_unrealized_hdp_params(runtime_cfg, consumed=(), route="adex2comp")
        if effective_jit:
            from .emitters_adex2comp import AdEx2CompParams

            dyn_key = drive_kwargs.get("key")
            static_drive = {k: v for k, v in drive_kwargs.items() if k != "key"}
            _params_obj = kwargs["params"]
            _entry_labels = tuple(_params_obj.labels)
            _entry_mode = _params_obj.parameterization_mode
            _param_arrays = tuple(_params_obj[:-2])
            _edge_weight = kwargs.get("edge_weight_nS")
            _has_is = "I_ext_s_pA" in kwargs
            _is_ext = kwargs.get("I_ext_s_pA")
            _has_id = "I_ext_d_pA" in kwargs
            _id_ext = kwargs.get("I_ext_d_pA")
            _static_kwargs = {
                k: v
                for k, v in kwargs.items()
                if k not in ("params", "edge_weight_nS", "I_ext_s_pA", "I_ext_d_pA")
            }
            _n_edges = int(_edge_weight.shape[0]) if _edge_weight is not None else 0
            _scan_unroll = int(runtime_cfg.scan_unroll)
            cache_key = (
                "simulate_adex2comp",
                int(sim.n_steps),
                float(sim.dt_ms),
                str(runtime_cfg.compute_dtype),
                str(runtime_cfg.selected_backend),
                edge_delivery,
                dyn_key is not None,
                _adex_drive_fingerprint(drive_kwargs),
            )
            shared_key = cache_key + (
                ("scan_unroll", _scan_unroll),
                ("adex2comp_labels", _entry_labels),
                ("adex2comp_mode", _entry_mode),
                ("param_arrays_sig", _pytree_structural_sig(_param_arrays)),
                ("edge_weight_sig", _pytree_structural_sig(_edge_weight)),
                ("has_i_ext_s", _has_is),
                ("i_ext_s_sig", _pytree_structural_sig(_is_ext)),
                ("has_i_ext_d", _has_id),
                ("i_ext_d_sig", _pytree_structural_sig(_id_ext)),
                ("dyn_key_sig", _pytree_structural_sig(dyn_key)),
                ("static_kwargs", _tree_fingerprint(_static_kwargs)),
            )

            # The compiled function kept in _SHARED_COMPILED_CACHE reads private copies of static inputs.
            _entry_static_kwargs = _private_copy(_static_kwargs)
            _entry_static_drive = _private_copy(static_drive)
            _has_dyn_key = dyn_key is not None
            _n_steps_i = int(sim.n_steps)
            _dt_f = float(sim.dt_ms)

            def _run_adex2comp(param_arrays_in, ew_in, is_in, id_in, dk_in):
                p_run = AdEx2CompParams(
                    *param_arrays_in, labels=_entry_labels, parameterization_mode=_entry_mode
                )
                kw_run = dict(_entry_static_kwargs)
                if ew_in is not None:
                    kw_run["edge_weight_nS"] = ew_in
                if _has_is:
                    kw_run["I_ext_s_pA"] = is_in
                if _has_id:
                    kw_run["I_ext_d_pA"] = id_in
                dk = {"key": dk_in} if _has_dyn_key else {}
                return simulate_adex2comp(
                    params=p_run,
                    **kw_run,
                    **_entry_static_drive,
                    **dk,
                    n_steps=_n_steps_i,
                    dt_ms=_dt_f,
                    record_v=True,
                    edge_delivery=edge_delivery,
                    unroll=_scan_unroll,
                )

            def _wrap_adex2comp(
                shared_fn,
                _pa=_param_arrays,
                _ew=_edge_weight,
                _is=_is_ext,
                _id=_id_ext,
                _has_dk=_has_dyn_key,
            ):
                def _entry(*args):
                    dk_arg = args[0] if (_has_dk and args) else None
                    return shared_fn(_pa, _ew, _is, _id, dk_arg)

                return _entry

            out = _run_cached_adex_sim(
                self,
                cache_key,
                shared_key,
                "simulate_adex2comp",
                _run_adex2comp,
                (_param_arrays, _edge_weight, _is_ext, _id_ext, dyn_key),
                n_neurons=n_neurons,
                n_edges=_n_edges,
                n_steps=sim.n_steps,
                runtime_cfg=runtime_cfg,
                wrap_model_cache=_wrap_adex2comp,
            )
            used_jit = True
        else:
            out = simulate_adex2comp(
                **kwargs,
                **drive_kwargs,
                n_steps=sim.n_steps,
                dt_ms=sim.dt_ms,
                record_v=True,
                edge_delivery=edge_delivery,
                unroll=runtime_cfg.scan_unroll,
            )
    else:
        if str(getattr(runtime_cfg, "edge_delivery", "ring")) == "event":
            raise ValueError(
                "RuntimeConfig(enable_hdp=True) on emitter family 'adex2comp' does not realize "
                "edge_delivery='event'"
            )
        if "ext_delay_steps" in drive_kwargs and int(drive_kwargs["ext_delay_steps"]) == 0:
            raise ValueError(
                "RuntimeConfig(enable_hdp=True) on emitter family 'adex2comp' does not realize "
                "same-step poisson_drive (ext_delay_steps=0 / same_step=True)"
            )
        if any(k in self.params for k in ("hdp_initial_H", "hdp_initial_w")) or any(
            k in hp for k in ("with_hdp_initial_state", "hdp_initial_H", "hdp_initial_w")
        ):
            raise ValueError(
                "RuntimeConfig(enable_hdp=True) on emitter family 'adex2comp' does not realize "
                "with_hdp_initial_state / hdp_initial_*"
            )
        refused_hp = sorted(set(hp) - _ADEX_HDP_CONSUMED_KEYS, key=repr)
        if refused_hp:
            raise ValueError(
                f"hdp_params keys {refused_hp} are not consumed on emitter family 'adex2comp' "
                f"(consumed: {sorted(_ADEX_HDP_CONSUMED_KEYS)}); leave them unset"
            )
        raw_rule = hp.get("hdp_rule")
        if not is_registered_hdp_rule(raw_rule):
            raise ValueError(
                "RuntimeConfig(enable_hdp=True) on emitter family 'adex2comp' needs a "
                f"registered hdp_rule; got hdp_rule={raw_rule!r} (registered: "
                f"{list(list_registered_hdp_rules())})"
            )
        hdp_rule_name = str(raw_rule)
        out = simulate_adex2comp_hdp_registered(
            **kwargs,
            **drive_kwargs,
            n_steps=sim.n_steps,
            dt_ms=sim.dt_ms,
            record_v=True,
            hdp_rule=hdp_rule_name,
            hdp_rule_params=hp.get("hdp_rule_params", {}),
            plasticity_mask=hp.get("plasticity_mask"),
            seed=sim.seed,
            unroll=runtime_cfg.scan_unroll,
        )

    time_ms = jnp.arange(sim.n_steps, dtype=dtype) * jnp.asarray(sim.dt_ms, dtype=dtype)
    static = self.static["adex2comp"]
    axial_mode = getattr(sim, "axial_source_mode", None)
    sources = None
    if axial_mode == "i_ax_solved":
        sources = out["I_ax_solved_pA"].astype(runtime_cfg.jnp_dtype)
    elif axial_mode == "i_ax_active":
        sources = out["I_ax_active_pA"].astype(runtime_cfg.jnp_dtype)

    metadata: dict[str, Any] = {
        "config_hash": config_hash(self.cfg),
        "emitter_family": "adex2comp",
        "step_order": kwargs["step_order"],
        "decay": kwargs["decay"],
        "n_edges": int(static["pre"].shape[0]),
        "edge_seed": int(static["edge_seed"]),
        "duration_ms": float(sim.duration_ms),
        "dt_ms": float(sim.dt_ms),
        "n_steps": int(sim.n_steps),
        "runtime": runtime_cfg.runtime_report(effective_jit=used_jit),
        "recurrent_backend": "edge_list",
        "physical_amplitude_calibrated": False,
        "network": static["network"],
        "receptors": list(static["receptor_names"]),
        "rules": [name for name, _, _ in static["rules"]],
        "neuron_metadata": self.static.get("neuron_metadata"),
        "neuron_metadata_summary": self.static.get("neuron_metadata_summary"),
        "V_m_unit": "mV",
        "V_d_unit": "mV",
        "I_ax_solved_unit": "pA",
        "I_ax_raw_unit": "pA",
        "I_ax_active_unit": "pA",
        "I_reset_unit": "pA",
        "not_recorded": ["field"] if sources is not None else ["sources", "field"],
    }
    if axial_mode is not None:
        metadata["sources_unit"] = "pA"
        metadata["source_contract"] = {
            "mode": axial_mode,
            "units": "pA",
            "sign": "positive_dendrite_to_soma",
        }
    if sim.poisson_drive is not None and isinstance(sim.poisson_drive, Mapping):
        solo_drive = sim.poisson_drive
        metadata["poisson_drive"] = {
            "n_sources": int(solo_drive["n_sources"]),
            "weight_nS": float(solo_drive["weight_nS"]),
            "mechanism": str(solo_drive["mechanism"]),
            "target_cell_types": list(solo_drive["target_cell_types"]),
            "delay_ms": float(solo_drive["delay_ms"]),
            "seed": int(solo_drive["seed"]),
            "target_compartment": str(solo_drive.get("target_compartment", "soma")),
            "status": "stochastic_drive_applied",
        }
        if solo_drive.get("target_layers") is not None:
            metadata["poisson_drive"]["target_layers"] = list(solo_drive["target_layers"])
        if "rate_schedule_hz" in solo_drive:
            metadata["poisson_drive"]["rate_schedule_hz"] = _schedule_summary(solo_drive)
            metadata["poisson_drive"]["ext_lambda_mean"] = float(
                _np_host.asarray(drive_kwargs["ext_lambda"]).mean()
            )
        else:
            metadata["poisson_drive"]["rate_hz"] = float(solo_drive["rate_hz"])
            metadata["poisson_drive"]["ext_lambda"] = float(drive_kwargs["ext_lambda"])
    if hdp_rule_name is not None:
        metadata["hdp_rule"] = hdp_rule_name
        metadata["hdp_rule_registered"] = True
        object.__setattr__(
            self,
            "_last_hdp_diag",
            {
                "H_final": _np_host.asarray(out["H_final"], dtype=float),
                "w_final": _np_host.asarray(out["w_final_nS"], dtype=float),
                "aux_final": _np_host.asarray(out["aux_final"], dtype=float),
                "b_final": _np_host.asarray(out["b_final"], dtype=float),
                "H_trace": out.get("H_trace"),
                "w_trace": out.get("w_trace_nS"),
            },
        )
    return Signals(
        time_ms=time_ms,
        V_m=out["V_s_mV"].astype(runtime_cfg.jnp_dtype),
        spikes=out["spikes"],
        sources=sources,
        field=None,
        metadata=metadata,
        V_d=out["V_d_mV"].astype(runtime_cfg.jnp_dtype),
        I_ax_solved=out["I_ax_solved_pA"].astype(runtime_cfg.jnp_dtype),
        I_ax_raw=out["I_ax_raw_pA"].astype(runtime_cfg.jnp_dtype),
        I_ax_active=out["I_ax_active_pA"].astype(runtime_cfg.jnp_dtype),
        I_reset=out["I_reset_pA"].astype(runtime_cfg.jnp_dtype),
    )


def _refuse_unconsumed_fixed_route_runtime(
    runtime_cfg: RuntimeConfig, *, route: str, allowed_backends: tuple[str, ...]
) -> None:
    """Refuse RuntimeConfig fields not realized on fixed-kernel emitter routes."""
    _refuse_unrealized_hdp_params(runtime_cfg, consumed=(), route=route)
    if bool(getattr(runtime_cfg, "enable_homeostasis", False)):
        raise ValueError(
            f"RuntimeConfig(enable_homeostasis=True) is not realized on emitter family '{route}'"
        )
    if runtime_cfg.synaptic_kernel != "exponential":
        raise ValueError(
            f"RuntimeConfig(synaptic_kernel={runtime_cfg.synaptic_kernel!r}) is not realized "
            f"on emitter family '{route}'"
        )
    if str(getattr(runtime_cfg, "vmap", False)).lower() not in {"false", "0"}:
        raise ValueError(
            f"RuntimeConfig(vmap={runtime_cfg.vmap!r}) is not realized on emitter family '{route}'"
        )
    if runtime_cfg.recurrent_backend not in allowed_backends:
        raise ValueError(
            f"RuntimeConfig(recurrent_backend={runtime_cfg.recurrent_backend!r}) is not realized "
            f"on emitter family '{route}' (allowed: {list(allowed_backends)})"
        )


def _simulate_hh(
    self: "Model",
    sim: Simulation,
    runtime_cfg: RuntimeConfig,
) -> Signals:
    """The hh emitter family's ``simulate()`` path (``jaxfne/emitters_hh.py``).

    Runs the single-compartment graded-synapse kernel on the compiled edges
    (``_construct_hh.hh_kernel_args`` supplies its arguments) with no drive
    and silent noise: cells start at rest and run only on recurrent input.
    A driven or multi-compartment run stays a direct ``simulate_hh`` call
    with explicit ``I_ext``/morphology arguments. No field is built
    (``field`` is None).
    """
    from ._construct_hh import hh_kernel_args
    from .emitters_hh import simulate_hh

    static = self.static["hh"]
    if "morphology" in static:
        raise ValueError(
            "simulate() is not realized for a multi-compartment hh model: "
            "run jaxfne.emitters_hh.simulate_hh with hh_kernel_args(model, dt_ms) directly"
        )
    if runtime_cfg.enable_hdp:
        raise ValueError(
            "simulate() is not realized for plasticity on the hh family: "
            "enable_hdp would be silently ignored; run "
            "jaxfne.emitters_hh.simulate_hh with an hh-rule runtime directly"
        )
    if int(sim.seed) != 0:
        raise ValueError(
            "simulate() does not consume Simulation.seed on the hh family: the "
            "run key derives from the declared connectivity edge seed "
            f"(edge_seed={int(static['edge_seed'])}); leave seed at 0 here"
        )
    dtype = runtime_cfg.jnp_compute_dtype
    kwargs = hh_kernel_args(self, sim.dt_ms)
    with _device_scope(runtime_cfg.selected_backend):
        out = simulate_hh(
            **kwargs, n_steps=sim.n_steps, dt_ms=sim.dt_ms, record_v=True
        )
    time_ms = jnp.arange(sim.n_steps, dtype=dtype) * jnp.asarray(sim.dt_ms, dtype=dtype)
    hh_metadata: dict[str, Any] = {
        "config_hash": config_hash(self.cfg),
        "emitter_family": "hh",
        "n_edges": int(static["pre"].shape[0]),
        "edge_seed": int(static["edge_seed"]),
        "duration_ms": float(sim.duration_ms),
        "dt_ms": float(sim.dt_ms),
        "n_steps": int(sim.n_steps),
        "runtime": runtime_cfg.runtime_report(effective_jit=False),
        "physical_amplitude_calibrated": False,
        "network": static["network"],
        "receptors": list(static["receptor_names"]),
        "neuron_metadata": self.static.get("neuron_metadata"),
        "neuron_metadata_summary": self.static.get("neuron_metadata_summary"),
        "V_m_unit": "mV",
        # The route records no sources and no field; the record flags change nothing here.
        "not_recorded": ["sources", "field"],
    }
    return Signals(
        time_ms=time_ms,
        V_m=out["V_mV"].astype(runtime_cfg.jnp_dtype),
        spikes=out["spikes"],
        sources=None,
        field=None,
        metadata=hh_metadata,
    )


def _refuse_rate_inputs(
    model: "Model", sim: Simulation, paradigm: Any, continuation: Any, return_state: bool
) -> None:
    """Refuse the simulate() inputs the rate route does not consume, naming each.

    Continuation and the Simulation/RuntimeConfig fields named in
    ``_construct_rate.refuse_rate_simulation`` have no rate consumer. A
    paradigm is refused as well: the route's declared input is
    ``Simulation(poisson_drive=...)`` added to the drive channel (see
    ``_simulate_rate``).
    """
    from ._construct_rate import refuse_rate_simulation

    if continuation is not None or return_state:
        raise ValueError(
            "simulate(continuation=..., return_state=...) is not realized for emitter family "
            "'rate': the route has no full-state continuation"
        )
    if paradigm is not None:
        raise ValueError(
            "simulate(paradigm=...) is not realized for emitter family 'rate': the route's "
            "declared input is Simulation(poisson_drive=...) on the drive channel; "
            "pass the drive there instead"
        )
    refuse_rate_simulation(sim, sim.resolved_runtime)


def _simulate_rate(
    self: "Model",
    sim: Simulation,
    runtime_cfg: RuntimeConfig,
) -> Signals:
    """The rate emitter family's ``simulate()`` path (``jaxfne.emitters_rate``).

    Runs the Wilson-Cowan-type rate kernel on the compiled edges
    (``_construct_rate.rate_edge_arrays`` supplies its arguments, flooring
    zero-step edges to 1 step with a metadata receipt). The step input is the
    emitter's constant drive channel plus ``Simulation(poisson_drive=...)``
    (same seed rule as the current-based route: ``poisson_drive["seed"]``,
    else ``sim.seed + 7919``), all in native current units. No field is
    built (``field`` is None) and no sources are recorded; the route emits
    no spikes, so ``spikes`` is an all-False array and the rate traces ride
    ``V_m`` (``(n_steps, N)`` float).
    """
    from ._construct_rate import rate_edge_arrays
    from .emitters_rate import simulate_rate_edge

    dtype = runtime_cfg.jnp_compute_dtype
    emitter: RateNetworkParams = self.params["emitter"]
    edges = rate_edge_arrays(self)
    n_neurons = emitter.n_neurons

    drive = _np_host.asarray(emitter.drive, dtype=_np_host.float64).ravel()
    refuse_poisson_drive_list(sim.poisson_drive, "simulate (emitter family 'rate')")
    if sim.poisson_drive is not None:
        _pd = sim.poisson_drive
        from .inputs import check_current_route_poisson_drive

        check_current_route_poisson_drive(_pd)
        _poisson_arr = _make_poisson_drive(
            n_steps=sim.n_steps,
            n_neurons=n_neurons,
            rate_hz=float(_pd.get("rate_hz", 2.0)),
            amplitude=float(_pd.get("amplitude", 0.5)),
            dt_ms=sim.dt_ms,
            seed=poisson_chunk_seed(int(_pd.get("seed", sim.seed + 7919)), 0),
            target=str(_pd.get("target", "all")),
            counts=int(_pd.get("counts", 1)),
        )
        _poisson_input: Any = _np_host.asarray(_poisson_arr, dtype=_np_host.float64)
    else:
        _poisson_input = None

    with _device_scope(runtime_cfg.selected_backend):
        out = simulate_rate_edge(
            emitter,
            n_steps=sim.n_steps,
            dt_ms=sim.dt_ms,
            edge_pre=edges["pre"],
            edge_post=edges["post"],
            edge_weight=edges["weight"],
            edge_delay_steps=edges["delay_steps"],
            drive=drive,
            poisson=_poisson_input,
            seed=int(sim.seed),
        )
    time_ms = jnp.arange(sim.n_steps, dtype=dtype) * jnp.asarray(sim.dt_ms, dtype=dtype)
    metadata: dict[str, Any] = {
        "config_hash": config_hash(self.cfg),
        "emitter_family": "rate",
        "n_edges": int(edges["pre"].shape[0]),
        "n_floored_to_one_step": int(edges["n_floored_to_one_step"]),
        "duration_ms": float(sim.duration_ms),
        "dt_ms": float(sim.dt_ms),
        "n_steps": int(sim.n_steps),
        "runtime": runtime_cfg.runtime_report(effective_jit=False),
        "recurrent_backend": "edge_list",  # the route's only kernel (P-062)
        "physical_amplitude_calibrated": False,
        # The route emits no spikes: the rate traces ride V_m and the spikes
        # array is all-False. No sources and no field are recorded either.
        "spikes": "empty (rate route emits no spikes; rates ride V_m)",
        "not_recorded": ["sources", "field"],
    }
    if sim.poisson_drive is not None:
        metadata["poisson_drive"] = {
            "rate_hz": float(sim.poisson_drive.get("rate_hz", 2.0)),
            "amplitude": float(sim.poisson_drive.get("amplitude", 0.5)),
            "seed": int(sim.poisson_drive.get("seed", sim.seed + 7919)),
            "status": "stochastic_drive_applied",
        }
        if "target" in sim.poisson_drive:
            metadata["poisson_drive"]["target"] = str(sim.poisson_drive["target"])
        if "counts" in sim.poisson_drive:
            # Recorded only when declared, as on the current-based routes.
            metadata["poisson_drive"]["counts"] = int(sim.poisson_drive["counts"])
    n_steps, n_units = out["rates"].shape
    return Signals(
        time_ms=time_ms,
        V_m=jnp.asarray(out["rates"], dtype=runtime_cfg.jnp_dtype),
        spikes=jnp.zeros((n_steps, n_units), dtype=bool),
        sources=None,
        field=None,
        metadata=metadata,
    )


def _simulate_jansen_rit(
    self: "Model",
    sim: Simulation,
    runtime_cfg: RuntimeConfig,
) -> Signals:
    """The jansen_rit emitter family's ``simulate()`` path (``jaxfne.emitters_jansen_rit``).

    Runs :func:`jaxfne.emitters_jansen_rit.simulate_jansen_rit` once per column with the
    column's p(t) (``_construct_jansen_rit.jansen_rit_drive_array``, seeded by
    ``Simulation.seed``). ``V_m`` is ``y1 - y2`` per column, ``(n_steps, n_columns)`` in mV;
    the route has no neurons, so ``spikes`` is an all-False array and no sources or field
    are recorded. The kernel integrates in float64 when ``jax_enable_x64`` is on and float32
    otherwise (the function-level rule); ``V_m`` is stored in the runtime dtype.
    """
    import jax

    from ._construct_jansen_rit import (
        FAMILY,
        jansen_rit_drive_array,
        refuse_jansen_rit_simulation,
    )
    from .emitters_jansen_rit import simulate_jansen_rit

    refuse_jansen_rit_simulation(sim, self.cfg)
    if bool(getattr(runtime_cfg, "enable_hdp", False)):
        raise ValueError("RuntimeConfig(enable_hdp=True) is not realized for emitter family 'jansen_rit'")
    if bool(getattr(runtime_cfg, "enable_homeostasis", False)):
        raise ValueError("RuntimeConfig(enable_homeostasis=True) is not realized for emitter family 'jansen_rit'")
    if bool(runtime_cfg.resolve_vmap(1)):
        raise ValueError(
            f"RuntimeConfig(vmap={runtime_cfg.vmap!r}) is not realized for emitter family 'jansen_rit': "
            "columns run in sequence"
        )
    static = self.static[FAMILY]
    p = static["params"]
    drive = static["drive"]
    n_cols = int(static["n_columns"])
    dt_s = float(sim.dt_ms) / 1000.0
    eeg = []
    for col in range(n_cols):
        out = simulate_jansen_rit(
            p["A"], p["B"], p["a"], p["b"], p["C1"], p["C2"], p["C3"], p["C4"],
            p["e0"], p["v0"], p["r"], dt_s, sim.n_steps,
            jansen_rit_drive_array(drive, seed=int(sim.seed), column=col, n_steps=sim.n_steps, dt_ms=sim.dt_ms),
        )
        eeg.append(out["eeg"])
    eeg_arr = _np_host.stack(eeg, axis=1)
    time_ms = jnp.arange(sim.n_steps, dtype=runtime_cfg.jnp_compute_dtype) * jnp.asarray(
        sim.dt_ms, dtype=runtime_cfg.jnp_compute_dtype
    )
    metadata: dict[str, Any] = {
        "config_hash": config_hash(self.cfg),
        "emitter_family": FAMILY,
        "network": static["network"],
        "network_kind": static["network_kind"],
        "n_columns": n_cols,
        "source_calibration_status": "not_applicable_neural_mass_no_sources",
        "V_m_storage_dtype": runtime_cfg.actual_dtype,
        "jansen_rit_params": dict(p),
        "jansen_rit_drive": dict(drive),
        "duration_ms": float(sim.duration_ms),
        "dt_ms": float(sim.dt_ms),
        "n_steps": int(sim.n_steps),
        "seed": int(sim.seed),
        "runtime": runtime_cfg.runtime_report(effective_jit=True),
        "kernel_dtype": "float64" if jax.config.jax_enable_x64 else "float32",
        "physical_amplitude_calibrated": False,
        "V_m_unit": "mV",
        "V_m_readout": "y1 - y2 of the Jansen-Rit column (EEG-like proxy; not a calibrated scalp potential)",
        "spikes": "empty (a neural mass emits no spikes)",
        "not_recorded": ["sources", "field", "y"],
    }
    return Signals(
        time_ms=time_ms,
        V_m=jnp.asarray(eeg_arr, dtype=runtime_cfg.jnp_dtype),
        spikes=jnp.zeros(eeg_arr.shape, dtype=bool),
        sources=None,
        field=None,
        metadata=metadata,
    )


def _refuse_lif_inputs(
    model: "Model", sim: Simulation, paradigm: Any, continuation: Any, return_state: bool
) -> None:
    """Refuse the simulate() inputs the lif route does not consume, naming each.

    Continuation rides ``LIFContinuationState`` (returned by
    ``simulate(..., return_state=True)``); any other continuation value is
    refused by name. The Simulation/RuntimeConfig fields named in
    ``_construct_lif.refuse_lif_simulation`` have no lif consumer. A
    paradigm resolves to a StimulusSchedule and rides the route as input
    current (see ``_simulate_lif``); an unresolvable paradigm type fails
    closed in ``_resolve_stimulus_schedule``, naming itself.
    """
    from ._construct_lif import refuse_lif_simulation
    from ._pipeline import LIFContinuationState

    if continuation is not None and not isinstance(continuation, LIFContinuationState):
        raise ValueError(
            "simulate(continuation=...) on emitter family 'lif' takes a "
            f"jaxfne._pipeline.LIFContinuationState returned by simulate(..., "
            f"return_state=True); got {type(continuation).__name__}"
        )
    declared = model.static.get("lif", {}).get("local_inhibition")
    if declared:
        # Executed: the kernel runs the intra-step cap (rounds and order from
        # A, grouped per retinotopic position) inside the step; the declaration
        # is validated here so a bad spec fails closed naming itself. Several
        # distinct specs on one generic tensor are refused: the grouped cap
        # realizes one spec.
        from .pcl_topology import validate_local_inhibition

        specs = set()
        for entry in declared:
            spec = validate_local_inhibition(
                {"order": entry.get("order"),
                 **({"rounds": entry["rounds"]}
                    if entry.get("rounds") is not None else {}),
                 **({"resolution": entry["resolution"]}
                    if "resolution" in entry else {})},
                label="local_inhibition",
            )
            specs.add((spec.get("rounds"), str(spec["order"]),
                       str(spec.get("resolution", "whole_step"))))
        if len(specs) > 1:
            raise ValueError(
                f"local_inhibition={declared!r} declares several distinct "
                "(rounds, order, resolution) specs on one tensor; the lif route's "
                "grouped cap realizes one spec — declare one"
            )
        if continuation is not None or return_state:
            resolutions = {
                str(spec[2])
                for spec in specs
            } if declared else {"whole_step"}
            if "event_scan" in resolutions:
                raise ValueError(
                    "simulate(continuation=..., return_state=...) is not realized "
                    "with local_inhibition resolution 'event_scan': the replay "
                    "carries its own event_scan_state — continue through serial "
                    "simulate_lif_edge event_scan_state"
                )
            if "event_order" in resolutions:
                raise ValueError(
                    "simulate(continuation=..., return_state=...) is not realized "
                    "with local_inhibition resolution 'event_order': the cascade "
                    "needs the per-step visit order of the whole run — run the "
                    "whole grid in one simulate call"
                )
    refuse_lif_simulation(sim, sim.resolved_runtime)


#: ``hdp_params`` keys the lif route consumes when HDP runs (a registered
#: rule only): the rule name, its params, and the per-edge plasticity gate.
#: Every other key, including the legacy current-based gain vocabulary the
#: default ``RuntimeConfig`` carries, is refused by name: those gains drive
#: the Izhikevich HDP kernel, which the LIF equations cannot run.
_LIF_HDP_CONSUMED_KEYS = frozenset({"hdp_rule", "hdp_rule_params", "plasticity_mask"})
_ADEX_HDP_CONSUMED_KEYS = frozenset({"hdp_rule", "hdp_rule_params", "plasticity_mask"})


def _poisson_entries(poisson: Any) -> list:
    """A declared ``poisson_drive`` as its entries: a mapping is one entry, a list is its entries."""
    return [poisson] if isinstance(poisson, Mapping) else list(poisson)


def _lif_poisson_plan(
    model: "Model", poisson: Any, *, seed_is_member: bool = False
) -> list[tuple[Any, Any, Any]]:
    """Validate each Poisson entry once and resolve its target: ``(entry, target, indices)``.

    ``seed_is_member`` marks the seed batch, whose members carry the seed, so an entry
    pinning ``seed`` is refused. A list of two or more entries needs an
    ``(area, layer, cell_type)`` triple on every entry (``"all"`` names every neuron, so
    it cannot share a list) and pairwise disjoint neurons: entries sharing a seed would
    draw the same realization on shared neurons.
    """
    plan: list[tuple[Any, Any, Any]] = []
    for entry in _poisson_entries(poisson):
        check_current_route_poisson_drive(entry)
        if seed_is_member and "seed" in entry:
            raise ValueError(
                "simulate_lif_seed_batch refuses a template pinning poisson_drive['seed'] "
                f"({entry['seed']!r}): per-member keying needs the seed to ride the seeds argument"
            )
        target = entry.get("target", "all")
        if isinstance(target, (tuple, list)):
            plan.append((entry, tuple(target), resolve_poisson_drive_target(model, target)))
        else:
            plan.append((entry, str(target), None))
    if len(plan) > 1:
        for position, (_entry, target, indices) in enumerate(plan):
            if indices is None:
                raise ValueError(
                    f"Simulation(poisson_drive=[...]) entry {position} has target {target!r}: "
                    f"a list of {len(plan)} entries needs an (area, layer, cell_type) triple "
                    "on every entry, since 'all' names every neuron and cannot share a list"
                )
        for i in range(len(plan)):
            for j in range(i + 1, len(plan)):
                shared = set(plan[i][2]) & set(plan[j][2])
                if shared:
                    raise ValueError(
                        f"Simulation(poisson_drive=[...]) entries {i} and {j} target "
                        f"overlapping neurons: {plan[i][1]!r} and {plan[j][1]!r} share "
                        f"{len(shared)} neuron(s); list entries must target disjoint "
                        "populations, because entries sharing a seed would draw the same "
                        "realization on shared neurons"
                    )
    return plan


def _lif_poisson_drive(
    plan: list[tuple[Any, Any, Any]],
    *,
    n_steps: int,
    n_neurons: int,
    dt_ms: float,
    default_seed: int,
    chunk_index: int = 0,
) -> Any:
    """Sum over entries of the array ``_make_poisson_drive`` builds for each entry alone.

    An entry draws from its own ``seed`` or ``default_seed`` (``sim.seed + 7919`` on the
    serial route, the member's ``seed + 7919`` on the seed batch). Disjoint entries own
    disjoint columns, so the sum is each population's own draw; a single entry returns
    its array unchanged. Continued segments derive each entry's seed from
    ``poisson_chunk_seed(seed, chunk_index)`` (chunk 0 is the declared seed,
    bit-identical to a plain call).
    """
    total = None
    for entry, target, indices in plan:
        arr = _make_poisson_drive(
            n_steps=n_steps,
            n_neurons=n_neurons,
            rate_hz=float(entry.get("rate_hz", 2.0)),
            amplitude=float(entry.get("amplitude", 0.5)),
            dt_ms=dt_ms,
            seed=poisson_chunk_seed(int(entry.get("seed", default_seed)), int(chunk_index)),
            target=target,
            counts=int(entry.get("counts", 1)),
            target_indices=indices,
        )
        total = arr if total is None else total + arr
    return total


def _lif_poisson_receipt(
    entry: Mapping[str, Any], default_seed: int,
    *, chunk_index: int | None = None, chunk_seed: int | None = None,
) -> dict[str, Any]:
    """Run receipt for one declared entry; ``counts`` and ``target`` ride only when declared."""
    receipt: dict[str, Any] = {
        "rate_hz": float(entry.get("rate_hz", 2.0)),
        "amplitude": float(entry.get("amplitude", 0.5)),
        "seed": int(entry.get("seed", default_seed)),
        "status": "stochastic_drive_applied",
    }
    if chunk_index is not None:
        # Recorded only on continuation calls so plain-call receipts stay unchanged.
        receipt["chunk_index"] = int(chunk_index)
        receipt["chunk_seed"] = int(chunk_seed)
    if "counts" in entry:
        # Recorded only when declared so default receipts stay unchanged.
        receipt["counts"] = int(entry["counts"])
    if "target" in entry:
        # Recorded only when declared: an undeclared target reads as every neuron.
        target = entry["target"]
        receipt["target"] = list(target) if isinstance(target, (tuple, list)) else str(target)
    return receipt


def _validate_lif_continuation(
    state: "Any", *, n_neurons: int, n_edges: int, delay_L: int,
    dt_ms: float, hdp_rule_name: Any,
) -> None:
    """Check a carried lif state against the current model and grid, naming each gap."""
    from ._pipeline import LIFContinuationState

    if not isinstance(state, LIFContinuationState):
        raise ValueError(
            "simulate(continuation=...) on emitter family 'lif' takes a "
            "jaxfne._pipeline.LIFContinuationState returned by simulate(..., "
            f"return_state=True); got {type(state).__name__}"
        )
    if float(dt_ms) != float(state.dt_ms):
        raise ValueError(
            f"continuation dt_ms={float(state.dt_ms)} disagrees with the "
            f"Simulation grid ({float(dt_ms)} ms); continued segments share one grid"
        )
    for _k, _shape in (("V", (n_neurons,)), ("A", (n_neurons,)),
                       ("t_last", (n_neurons,)), ("w", (n_edges,)),
                       ("ring", (delay_L, n_neurons)),
                       ("prev_spikes", (n_neurons,)), ("g", (n_neurons,))):
        _arr = getattr(state, _k, None)
        if _arr is None:
            raise ValueError(
                f"continuation is missing {_k!r}; pass the "
                "LIFContinuationState simulate(..., return_state=True) returned"
            )
        if tuple(jnp.asarray(_arr).shape) != tuple(_shape):
            raise ValueError(
                f"continuation {_k!r} has shape {tuple(jnp.asarray(_arr).shape)} "
                f"but the model needs {_shape}; the state continues its own model"
            )
    if hdp_rule_name is None:
        for _k in ("H", "aux", "bias"):
            if getattr(state, _k, None) is not None:
                raise ValueError(
                    f"continuation {_k!r} is set but no HDP rule runs; "
                    "the rule-free carry holds no rule state"
                )
    else:
        if state.H is None:
            raise ValueError(
                "continuation 'H' is None but an HDP rule runs; pass the "
                "LIFContinuationState simulate(..., return_state=True) returned"
            )
        if tuple(jnp.asarray(state.H).shape) != (n_neurons,):
            raise ValueError(
                f"continuation 'H' has shape {tuple(jnp.asarray(state.H).shape)} "
                f"but the model needs ({n_neurons},)"
            )
        # The rule carry rides the same fresh shapes the kernel builds
        # (aux from the rule's expected_aux_shape, bias per drive_bias),
        # so a state from another rule or a dropped field fails here by name.
        from .hdp_rule import expected_aux_shape, get_hdp_rule

        descriptor, _ = get_hdp_rule(str(hdp_rule_name))
        _aux_shape = tuple(expected_aux_shape(
            descriptor, n_neurons=n_neurons, n_edges=n_edges))
        _ax = state.aux
        if _ax is None or tuple(jnp.asarray(_ax).shape) != _aux_shape:
            raise ValueError(
                "continuation 'aux' must have shape "
                f"{_aux_shape}; got "
                f"{None if _ax is None else tuple(jnp.asarray(_ax).shape)}"
            )
        if "drive_bias" in descriptor.theta_targets:
            _bb = state.bias
            if _bb is None or tuple(jnp.asarray(_bb).shape) != (n_neurons,):
                raise ValueError(
                    "continuation 'bias' must have shape "
                    f"({n_neurons},); got "
                    f"{None if _bb is None else tuple(jnp.asarray(_bb).shape)}"
                )
        elif state.bias is not None:
            raise ValueError(
                "continuation 'bias' is set but the rule declares no "
                "drive_bias target"
            )


def _simulate_lif(
    self: "Model",
    sim: Simulation,
    runtime_cfg: RuntimeConfig,
    paradigm: Any = None,
    continuation: Any = None,
    return_state: bool = False,
) -> "Signals | tuple[Signals, Any]":
    """The lif emitter family's ``simulate()`` path (``jaxfne/emitters_lif``).

    Runs the PCL LIF edge kernel on the compiled edges
    (``_construct_lif.lif_edge_arrays`` supplies its arguments, flooring
    zero-step edges to 1 step with a metadata receipt). The step input is the
    emitter's constant drive channel plus ``Simulation(poisson_drive=...)``
    (same seed rule as the current-based route: ``poisson_drive["seed"]``,
    else ``sim.seed + 7919``), plus a ``paradigm`` resolved to a
    ``StimulusSchedule`` and materialized as native mV per step (input drive
    is part of x), all as native mV. No field is built
    (``field`` is None) and no sources are recorded.

    HDP runs a registered rule only (``RuntimeConfig(enable_hdp=True,
    hdp_params={"hdp_rule": ..., "hdp_rule_params": ...})``); ``pcl_stdp``
    is ensured registered here. The seeded ``hdp_initial_H`` carry rides
    the rule; ``hdp_initial_w`` is refused under a rule (edge weights come
    from the edge list) and the seeded H stays inert without one.

    ``return_state=True`` returns ``(Signals, LIFContinuationState)`` and
    ``continuation=`` starts the next segment from that state (global times
    and the rule-noise stream continue, so split runs reproduce the whole
    run bit-exactly; ``time_ms`` stays segment-local, starting at 0 each
    call, as on the current-based continuation route). Continued Poisson
    segments derive each entry's seed from ``poisson_chunk_seed(seed,
    chunk_index)``; plain calls keep the baseline receipt exactly (chunk
    fields ride every ``return_state=True`` or ``continuation=`` call). A
    continued segment takes its rule-noise key from the state, so
    ``sim.seed`` sets only the Poisson base seed there.
    """
    from ._construct_lif import lif_edge_arrays
    from .emitters_lif import simulate_lif_edge

    dtype = runtime_cfg.jnp_compute_dtype
    emitter: LIFNetworkParams = self.params["emitter"]
    edges = lif_edge_arrays(self)
    n_neurons = emitter.n_neurons

    lif_params = emitter.to_lif_params()
    inhibition_spec: dict[str, Any] | None = None
    for entry in (self.static.get("lif", {}) or {}).get("local_inhibition", []):
        inhibition_spec = {
            "order": str(entry["order"]),
            **({"rounds": int(entry["rounds"])}
               if entry.get("rounds") is not None else {}),
            **({"resolution": str(entry["resolution"])}
               if "resolution" in entry else {}),
        }
    if inhibition_spec is not None and inhibition_spec.get(
            "resolution", "whole_step") == "event_order":
        raise ValueError(
            f"local_inhibition resolution {inhibition_spec.get('resolution', 'whole_step')!r} "
            "is not realized on the "
            "tensor simulate path: the cascade needs the per-step visit order "
            "and per-position blocks of the DVS feed — run simulate_lif_edge "
            "with local_inhibition_blocks/visit_order built by "
            "jaxfne.pcl_topology.inhibition_visit_order/local_inhibition_blocks"
        )
    if inhibition_spec is not None and inhibition_spec.get(
            "resolution", "whole_step") == "event_scan":
        # The scan replays the paradigm's declared event stream instead of
        # any drive channel, so it dispatches before schedule resolution
        # (which would refuse the EventScanDrive object by name).
        return _simulate_lif_scan(
            self, sim, runtime_cfg, paradigm, emitter, edges,
            inhibition_spec)

    hdp_kwargs: dict[str, Any] = {}
    hdp_rule_name: Any = None
    if bool(getattr(runtime_cfg, "enable_hdp", False)):
        from .hdp_rule import is_registered_hdp_rule

        # The compiled kernel below reads the rule parameters and mask each time it is traced: a
        # private copy, since the caller may edit its own dicts and arrays in place.
        hp = _private_copy(dict(runtime_cfg.hdp_params or {}))
        hdp_rule_name = hp.get("hdp_rule")
        if not is_registered_hdp_rule(hdp_rule_name):
            from .hdp_rule import list_registered_hdp_rules

            raise ValueError(
                "RuntimeConfig(enable_hdp=True) on emitter family 'lif' needs a "
                f"registered hdp_rule; got hdp_rule={hdp_rule_name!r} with "
                f"hdp_params keys {sorted(hp, key=repr)} (registered: "
                f"{list(list_registered_hdp_rules())}). The lif route runs no "
                "legacy gain kernel: pass hdp_params={'hdp_rule': ..., "
                "'hdp_rule_params': {...}}"
            )
        refused = sorted(set(hp) - _LIF_HDP_CONSUMED_KEYS, key=repr)
        if refused:
            raise ValueError(
                f"hdp_params keys {refused} are not consumed on emitter family 'lif' "
                f"(consumed: {sorted(_LIF_HDP_CONSUMED_KEYS)}); leave them unset"
            )
        from .hdp_rule import get_hdp_rule

        from ._hdp_family_kernel import check_rule_family_support
        from .hdp_rules_pcl import register as _ensure_pcl_stdp_registered

        _ensure_pcl_stdp_registered()
        descriptor, _ = get_hdp_rule(str(hdp_rule_name))
        check_rule_family_support(
            descriptor, family="lif", rule_name=str(hdp_rule_name)
        )
        if self.params.get("hdp_initial_w") is not None:
            raise ValueError(
                "hdp_initial_w is not realized for emitter family 'lif' under a "
                "registered rule: edge weights come from params['edge_list']; "
                "seed per-neuron state with with_hdp_initial_state(H0=...) only"
            )
        hdp_kwargs = {
            "hdp_rule": str(hdp_rule_name),
            "hdp_rule_params": hp.get("hdp_rule_params"),
            "plasticity_mask": hp.get("plasticity_mask"),
            "H0": _private_copy(self.params.get("hdp_initial_H")),
            "key": jax.random.PRNGKey(sim.seed),
        }

    is_cont = continuation is not None or return_state
    _lif_init_state: dict[str, Any] | None = None
    _lif_base_key = hdp_kwargs.get("key")
    _chunk_index = 0
    if continuation is not None:
        from ._pipeline import LIFContinuationState as _LCS2

        _delay_vals = jnp.asarray(edges["delay_steps"])
        _delay_L = int(_delay_vals.max()) if int(edges["pre"].shape[0]) else 1
        _validate_lif_continuation(
            continuation, n_neurons=n_neurons,
            n_edges=int(edges["pre"].shape[0]), delay_L=_delay_L,
            dt_ms=sim.dt_ms, hdp_rule_name=hdp_rule_name,
        )
        assert isinstance(continuation, _LCS2)
        _chunk_index = int(continuation.chunk_index)
        _lif_init_state = {
            "V": continuation.V, "A": continuation.A,
            "t_last": continuation.t_last, "w": continuation.w,
            "H": continuation.H, "aux": continuation.aux,
            "bias": continuation.bias, "ring": continuation.ring,
            "prev_spikes": continuation.prev_spikes, "g": continuation.g,
            "step_index": int(continuation.step_index),
        }
        # The rule-noise stream folds the global step into one base key, so a
        # continued segment reuses the first segment's key, not sim.seed.
        _lif_base_key = continuation.prng_key
        if "key" in hdp_kwargs:
            hdp_kwargs = {**hdp_kwargs, "key": _lif_base_key}

    drive = jnp.asarray(emitter.drive, dtype=dtype)
    schedule = self._resolve_stimulus_schedule(paradigm, sim, runtime_cfg)
    paradigm_arr: Any = None
    if schedule is not None:
        if int(schedule.n_neurons) != int(n_neurons):
            raise ValueError(
                f"paradigm StimulusSchedule has n_neurons={int(schedule.n_neurons)} "
                f"but the lif model has {int(n_neurons)} neurons; pass a schedule "
                "built for this population"
            )
        paradigm_arr = schedule.to_array(
            sim.n_steps, sim.dt_ms, dtype=runtime_cfg.compute_dtype)
        drive_2d_base = jnp.broadcast_to(drive, (sim.n_steps, n_neurons))
        drive_2d_sched = drive_2d_base + jnp.asarray(paradigm_arr, dtype=dtype)
    else:
        drive_2d_sched = jnp.broadcast_to(drive, (sim.n_steps, n_neurons))
    if sim.poisson_drive is not None:
        _poisson_arr = _lif_poisson_drive(
            _lif_poisson_plan(self, sim.poisson_drive),
            n_steps=sim.n_steps,
            n_neurons=n_neurons,
            dt_ms=sim.dt_ms,
            default_seed=sim.seed + 7919,
            chunk_index=_chunk_index,
        )
        drive_2d = drive_2d_sched + jnp.asarray(
            _poisson_arr, dtype=dtype
        )
    else:
        drive_2d = drive_2d_sched

    edge_pre = edges["pre"]
    edge_post = edges["post"]
    edge_weight = edges["weight"]
    edge_delay_steps = edges["delay_steps"]
    edge_group = edges.get("group")
    inhibition_groups = None
    if inhibition_spec is not None:
        inhibition_groups = jnp.asarray(
            self.static["lif"]["local_inhibition_group_of_neuron"], dtype=jnp.int32)
        if int(inhibition_groups.shape[0]) != int(n_neurons):
            raise ValueError(
                "local_inhibition groups "
                f"({int(inhibition_groups.shape[0])}) disagree with the lif "
                f"population ({int(n_neurons)})"
            )
    n_steps = sim.n_steps
    dt_ms = sim.dt_ms

    def _run_lif_kernel(drive_in, key_in):
        kw = dict(hdp_kwargs)
        if "key" in kw:
            kw["key"] = key_in
        if _lif_init_state is not None:
            kw["init_state"] = _lif_init_state
            # The state carries the rule carry; the construct-seeded H0 would
            # double-declare it (the kernel refuses H0 with init_state by name).
            kw.pop("H0", None)
        if return_state:
            kw["return_state"] = True
        return simulate_lif_edge(
            lif_params,
            n_steps=n_steps,
            dt_ms=dt_ms,
            edge_pre=edge_pre,
            edge_post=edge_post,
            edge_weight=edge_weight,
            edge_delay_steps=edge_delay_steps,
            edge_group=edge_group,
            I_ext_pA=drive_in,
            record_v=True,
            local_inhibition_rounds=(
                None if inhibition_spec is None else inhibition_spec.get("rounds")),
            local_inhibition_order=(
                "ascending" if inhibition_spec is None else inhibition_spec["order"]),
            local_inhibition_groups=inhibition_groups,
            **kw,
        )

    # The route honours the shared execution policy: requested backends run
    # inside _device_scope and an effective jit compiles the kernel (same
    # resolve_jit/_device_scope pattern as the izhikevich edge route).
    # Continued segments run the kernel eager (the jit-vs-eager bit-identity
    # is already pinned): the carry, not the cache key, is the contract.
    effective_jit = runtime_cfg.resolve_jit(sim.n_steps, n_neurons)
    if is_cont:
        # Continued segments run the kernel eager (see above); the receipt
        # reports that eager decision, not the policy's.
        effective_jit = False
        with _device_scope(runtime_cfg.selected_backend):
            out = _run_lif_kernel(drive_2d, _lif_base_key)
    elif effective_jit:
        if not hasattr(self, "_compiled_cache"):
            object.__setattr__(self, "_compiled_cache", _CompiledCache())
        from .emitters_lif import LIFParams
        from .validation import make_recompilation_guard

        n_edges = int(edge_pre.shape[0])
        guard_mode = getattr(runtime_cfg, "recompilation_guard", "warning")
        hdp_key = hdp_kwargs.get("key")
        _has_hdp = hdp_rule_name is not None
        _hdp_rule_params = hdp_kwargs.get("hdp_rule_params")
        _plasticity_mask = hdp_kwargs.get("plasticity_mask")
        _h0_in = hdp_kwargs.get("H0")
        _inhib_rounds = None if inhibition_spec is None else inhibition_spec.get("rounds")
        _inhib_order = "ascending" if inhibition_spec is None else inhibition_spec["order"]
        _inhib_key = None if inhibition_spec is None else (_inhib_rounds, _inhib_order)
        # LIFParams.labels is static non-array metadata and tau_syn_ms is checked
        # concretely in simulate_lif_edge; the remaining 9 parameter arrays flow
        # as explicit traced args so parameter sweeps reuse one compiled kernel.
        _entry_labels = tuple(lif_params.labels)
        lif_param_arrays = tuple(lif_params[:-2])
        _tau_syn_ms = lif_params.tau_syn_ms
        cache_key = (
            "simulate_lif",
            int(n_neurons),
            int(sim.n_steps),
            n_edges,
            runtime_cfg.actual_dtype,
            runtime_cfg.selected_backend,
            hdp_rule_name,
            ("hdp_key", hdp_key is not None),
        ) + _call_cache_suffix(sim, runtime_cfg) + _drive_cache_suffix(drive_2d)
        shared_key = cache_key + (
            ("dt_ms", float(dt_ms)),
            ("inhibition_key", _inhib_key),
            ("lif_labels", _entry_labels),
            ("lif_param_arrays_sig", _pytree_structural_sig(lif_param_arrays)),
            ("tau_syn_ms", _tree_fingerprint(_tau_syn_ms)),
            ("edge_pre", _tree_fingerprint(edge_pre)),
            ("edge_post", _tree_fingerprint(edge_post)),
            ("edge_delay_steps", _tree_fingerprint(edge_delay_steps)),
            ("edge_group", _tree_fingerprint(edge_group)),
            ("edge_weight_sig", _pytree_structural_sig(edge_weight)),
            ("inhibition_groups_sig", _pytree_structural_sig(inhibition_groups)),
            ("h0_sig", _pytree_structural_sig(_h0_in)),
            ("hdp_rule_params", _tree_fingerprint(_hdp_rule_params)),
            ("plasticity_mask", _tree_fingerprint(_plasticity_mask)),
            ("rule_id", _registered_rule_identity(hdp_rule_name)),
        )
        with _device_scope(runtime_cfg.selected_backend):
            if shared_key not in _SHARED_COMPILED_CACHE:
                _entry_tau_syn_ms = _private_copy(_tau_syn_ms)
                _entry_edge_pre = _private_copy(edge_pre)
                _entry_edge_post = _private_copy(edge_post)
                _entry_edge_delay_steps = _private_copy(edge_delay_steps)
                _entry_edge_group = _private_copy(edge_group)
                _entry_hdp_rule_params = _private_copy(_hdp_rule_params)
                _entry_plasticity_mask = _private_copy(_plasticity_mask)

                def target_fn(lp_arrays, ew_in, ig_in, drive_in, key_in, h0_in):
                    lp_run = LIFParams(*lp_arrays, _entry_tau_syn_ms, _entry_labels)
                    kw: dict[str, Any] = {}
                    if _has_hdp:
                        kw["hdp_rule"] = str(hdp_rule_name)
                        kw["hdp_rule_params"] = _entry_hdp_rule_params
                        kw["plasticity_mask"] = _entry_plasticity_mask
                        kw["H0"] = h0_in
                        kw["key"] = key_in
                    return simulate_lif_edge(
                        lp_run,
                        n_steps=n_steps,
                        dt_ms=dt_ms,
                        edge_pre=_entry_edge_pre,
                        edge_post=_entry_edge_post,
                        edge_weight=ew_in,
                        edge_delay_steps=_entry_edge_delay_steps,
                        edge_group=_entry_edge_group,
                        I_ext_pA=drive_in,
                        record_v=True,
                        local_inhibition_rounds=_inhib_rounds,
                        local_inhibition_order=_inhib_order,
                        local_inhibition_groups=ig_in,
                        **kw,
                    )

                target_fn = make_recompilation_guard(
                    target_fn,
                    name="simulate_lif",
                    recompilation_guard=guard_mode,
                    B=1,
                    Z=n_edges,
                    C=int(n_neurons),
                    T=int(sim.n_steps),
                    cache_key=shared_key,
                )
                shared_fn = jax.jit(target_fn)
                _SHARED_COMPILED_CACHE[shared_key] = shared_fn
                self._compiled_cache[cache_key] = (
                    lambda drive_in, key_in,
                    _lp=lif_param_arrays,
                    _ew=edge_weight,
                    _ig=inhibition_groups,
                    _h0=_h0_in,
                    _fn=shared_fn: _fn(_lp, _ew, _ig, drive_in, key_in, _h0)
                )
                import time as _time

                t0 = _time.perf_counter()
                out = shared_fn(
                    lif_param_arrays, edge_weight, inhibition_groups, drive_2d, hdp_key, _h0_in
                )
                t1 = _time.perf_counter()
                if not hasattr(self, "_warmup_times"):
                    object.__setattr__(self, "_warmup_times", [])
                self._warmup_times.append(t1 - t0)
            else:
                shared_fn = _SHARED_COMPILED_CACHE[shared_key]
                if cache_key not in self._compiled_cache:
                    self._compiled_cache[cache_key] = (
                        lambda drive_in, key_in,
                        _lp=lif_param_arrays,
                        _ew=edge_weight,
                        _ig=inhibition_groups,
                        _h0=_h0_in,
                        _fn=shared_fn: _fn(_lp, _ew, _ig, drive_in, key_in, _h0)
                    )
                out = shared_fn(
                    lif_param_arrays, edge_weight, inhibition_groups, drive_2d, hdp_key, _h0_in
                )
    else:
        with _device_scope(runtime_cfg.selected_backend):
            out = _run_lif_kernel(drive_2d, hdp_kwargs.get("key"))
    time_ms = jnp.arange(sim.n_steps, dtype=dtype) * jnp.asarray(sim.dt_ms, dtype=dtype)
    paradigm_meta: Optional[dict[str, Any]] = None
    if isinstance(paradigm, Mapping):
        paradigm_meta = dict(paradigm)
    elif hasattr(paradigm, "to_dict"):
        paradigm_meta = paradigm.to_dict()
    metadata: dict[str, Any] = {
        "config_hash": config_hash(self.cfg),
        "emitter_family": "lif",
        "n_edges": int(edges["pre"].shape[0]),
        "n_floored_to_one_step": int(edges["n_floored_to_one_step"]),
        "duration_ms": float(sim.duration_ms),
        "dt_ms": float(sim.dt_ms),
        "n_steps": int(sim.n_steps),
        "paradigm": paradigm_meta,
        "runtime": runtime_cfg.runtime_report(effective_jit=effective_jit),
        "recurrent_backend": "edge_list",  # the route's only kernel (P-062)
        "physical_amplitude_calibrated": False,
        "neuron_metadata": self.static.get("neuron_metadata"),
        "neuron_metadata_summary": self.static.get("neuron_metadata_summary"),
        "V_m_unit": "mV",
        # The route records no sources and no field; the record flags change nothing here.
        "not_recorded": ["sources", "field"],
    }
    if sim.poisson_drive is not None:
        _poisson_receipts = []
        for entry in _poisson_entries(sim.poisson_drive):
            if is_cont:
                _poisson_receipts.append(_lif_poisson_receipt(
                    entry, sim.seed + 7919, chunk_index=_chunk_index,
                    chunk_seed=int(poisson_chunk_seed(
                        int(entry.get("seed", sim.seed + 7919)), _chunk_index)),
                ))
            else:
                _poisson_receipts.append(_lif_poisson_receipt(entry, sim.seed + 7919))
        metadata["poisson_drive"] = (
            _poisson_receipts[0] if isinstance(sim.poisson_drive, Mapping) else _poisson_receipts
        )
    if hdp_rule_name is not None:
        metadata["hdp_rule"] = str(hdp_rule_name)
        metadata["hdp_rule_registered"] = True
        import numpy as _np

        object.__setattr__(self, "_last_hdp_diag", {
            "w_final": _np.asarray(out["w_final"], dtype=float),
            "H_final": _np.asarray(out["H_final"], dtype=float),
            **({"aux_final": _np.asarray(out["aux_final"], dtype=float)} if "aux_final" in out else {}),
            **({"b_final": _np.asarray(out["b_final"], dtype=float)} if "b_final" in out else {}),
            "w_trace": None,
            "H_trace": None,
        })
    if bool(edges.get("weight_sharing", False)) and int(edges["pre"].shape[0]) > 0:
        import numpy as _np_sh

        metadata["weight_sharing"] = "patch"
        metadata["n_sharing_groups"] = int(_np_sh.asarray(edge_group).max() + 1)
    if inhibition_spec is not None:
        metadata["local_inhibition"] = dict(inhibition_spec)
    signals = Signals(
        time_ms=time_ms,
        V_m=out["V_mV"].astype(runtime_cfg.jnp_dtype),
        spikes=out["spikes"],
        sources=None,
        field=None,
        metadata=metadata,
    )
    if not return_state:
        return signals
    from ._pipeline import LIFContinuationState

    _ls = out["lif_state"]
    _key_out = _lif_base_key if _lif_base_key is not None else jax.random.PRNGKey(sim.seed)
    return signals, LIFContinuationState(
        V=_ls["V"], A=_ls["A"], t_last=_ls["t_last"], w=_ls["w"],
        ring=_ls["ring"], prev_spikes=_ls["prev_spikes"], g=_ls["g"],
        prng_key=_key_out, H=_ls["H"], aux=_ls["aux"], bias=_ls["bias"],
        step_index=int(_ls["step_index"]), chunk_index=_chunk_index + 1,
        dt_ms=float(sim.dt_ms),
    )


def _simulate_lif_scan(
    self: "Model",
    sim: Simulation,
    runtime_cfg: RuntimeConfig,
    paradigm: Any,
    emitter: Any,
    edges: dict,
    inhibition_spec: dict,
) -> Signals:
    """The lif route's event-scan replay (``resolution="event_scan"``).

    The scan replays the timestamped stream carried by the paradigm
    :class:`jaxfne.pcl_topology.EventScanDrive` event by event through
    ``simulate_lif_edge``: each event excites its covered cells with
    exact inter-event decay, and each spike inhibits, lateralizes and
    forwards immediately. The replay resolves every event (no rounds
    cap), so every other simulate input that would change nothing is
    refused by name: non-scan paradigms (including schedules),
    ``poisson_drive``, HDP, and compiled edges (the scan tensor's replay
    connection compiles none; anything else has no scan expression).

    The scan returns finals only: ``V_m`` is all-NaN with per-cell
    counts, first-spike times and the spike log (every spike's time and
    cell, in emission order) in the metadata receipt, plus the periodic
    update's thresholds, rates, interval counts and last-update time
    (``scan_threshold_mV``, ``scan_rate_hz``, ``scan_interval_count``,
    ``scan_last_update_us``); without an ``h_update`` the thresholds stay
    at the params' values. ``scan_weights_final`` holds the final float64
    weights (``w_s``, ``w_c``, ``lat_w``, ``td_w``, ``blocks_w``; plus
    ``wi_s`` and ``wi_c`` under a declared ``w_update``).
    """
    from .emitters_lif import simulate_lif_edge
    from .pcl_topology import EventScanDrive

    import numpy as _np

    if not isinstance(paradigm, EventScanDrive):
        raise ValueError(
            "local_inhibition resolution 'event_scan' replays a declared "
            "event stream, but paradigm is "
            f"{type(paradigm).__name__}; pass "
            "paradigm=EventScanDrive(events, tables, blocks, groups, "
            "dt_ms=..., n_steps=...) from jaxfne.pcl_topology"
        )
    refuse_poisson_drive_list(
        sim.poisson_drive, "simulate (lif local_inhibition resolution 'event_scan')")
    if sim.poisson_drive is not None:
        raise ValueError(
            "Simulation(poisson_drive=...) is not realized with "
            "local_inhibition resolution 'event_scan': the replay feeds "
            "from the declared EventScanDrive stream, not a poisson "
            "channel — leave poisson_drive None"
        )
    if bool(getattr(runtime_cfg, "enable_hdp", False)):
        raise ValueError(
            "RuntimeConfig(enable_hdp=True) is not realized with "
            "local_inhibition resolution 'event_scan': the replay runs "
            "frozen weights — leave enable_hdp False"
        )
    n_edges = int(edges["pre"].shape[0])
    if n_edges:
        raise ValueError(
            "local_inhibition resolution 'event_scan' replays the event "
            f"stream, but the tensor compiled {n_edges} edges; compiled "
            "edges have no scan expression and would silently change "
            "nothing — the scan tensor declares the replay connection only"
        )
    drive = paradigm
    if int(sim.n_steps) != int(drive.n_steps):
        raise ValueError(
            f"EventScanDrive n_steps={int(drive.n_steps)} disagrees with "
            f"the Simulation grid ({int(sim.n_steps)} steps); build the "
            "drive for the simulated grid"
        )
    if float(sim.dt_ms) != float(drive.dt_ms):
        raise ValueError(
            f"EventScanDrive dt_ms={float(drive.dt_ms)} disagrees with the "
            f"Simulation dt_ms={float(sim.dt_ms)}; the replay indexes the "
            "stream on the simulated grid"
        )
    n_neurons = emitter.n_neurons
    if int(_np.asarray(drive.groups).shape[0]) != int(n_neurons):
        raise ValueError(
            f"EventScanDrive groups cover "
            f"{int(_np.asarray(drive.groups).shape[0])} cells but the lif "
            f"model has {int(n_neurons)} neurons; build the drive for "
            "this population"
        )
    dtype = runtime_cfg.jnp_compute_dtype
    with _device_scope(runtime_cfg.selected_backend):
        out = simulate_lif_edge(
            emitter.to_lif_params(),
            n_steps=int(sim.n_steps),
            dt_ms=float(sim.dt_ms),
            local_inhibition_groups=jnp.asarray(drive.groups),
            local_inhibition_resolution="event_scan",
            local_inhibition_blocks=drive.blocks,
            event_scan_events=_np.asarray(drive.events),
            event_scan_tables=drive.tables,
            event_scan_h_update=drive.h_update,
            event_scan_w_update=drive.w_update,
            event_scan_state=drive.state,
            event_scan_boundary=drive.boundary,
            event_scan_return_state=drive.return_state,
        )
    time_ms = jnp.arange(sim.n_steps, dtype=dtype) * jnp.asarray(sim.dt_ms, dtype=dtype)
    metadata: dict = {
        "config_hash": config_hash(self.cfg),
        "emitter_family": "lif",
        "n_edges": 0,
        "n_floored_to_one_step": int(edges["n_floored_to_one_step"]),
        "duration_ms": float(sim.duration_ms),
        "dt_ms": float(sim.dt_ms),
        "n_steps": int(sim.n_steps),
        "paradigm": drive.to_dict(),
        # The event-scan replay compiles _JIT_EVENT_SCAN unconditionally.
        "runtime": runtime_cfg.runtime_report(effective_jit=True),
        "recurrent_backend": "edge_list",  # the route's only kernel (P-062)
        "physical_amplitude_calibrated": False,
        "neuron_metadata": self.static.get("neuron_metadata"),
        "neuron_metadata_summary": self.static.get("neuron_metadata_summary"),
        "V_m_unit": "mV",
        # The replay returns finals only; the record flags change nothing here.
        "not_recorded": ["sources", "field"],
        "local_inhibition": dict(inhibition_spec),
        "scan_resolution": "event_scan",
        "scan_counts": _np.asarray(out["counts"], dtype=_np.int64),
        "scan_first_spike_us": _np.asarray(out["first_spike_us"]),
        "scan_spike_times_us": _np.asarray(out["spike_times_us"], dtype=_np.int64),
        "scan_spike_cells": _np.asarray(out["spike_cells"], dtype=_np.int64),
        "scan_threshold_mV": _np.asarray(out["threshold_mV"]),
        "scan_rate_hz": _np.asarray(out["rate_hz"]),
        "scan_interval_count": _np.asarray(out["interval_count"], dtype=_np.int64),
        "scan_last_update_us": int(out["last_update_us"]),
        "scan_weights_final": {
            key: _np.asarray(val, dtype=_np.float64)
            for key, val in out["weights_final"].items()},
    }
    if drive.return_state:
        # The persisted scan state, for a later pass (EventScanDrive(state=...)); absent otherwise.
        metadata["scan_state"] = {
            key: _np.asarray(val) for key, val in out["event_scan_state"].items()}
    return Signals(
        time_ms=time_ms,
        V_m=jnp.full(
            (int(sim.n_steps), int(n_neurons)), jnp.nan, dtype=runtime_cfg.jnp_dtype),
        spikes=out["spikes"],
        sources=None,
        field=None,
        metadata=metadata,
    )


def last_homeostasis_diagnostics(self) -> "Optional[dict[str, Any]]":
    """Return the full per-step homeostasis diagnostics from the most recent
    ``simulate(...)`` call with ``enable_homeostasis=True``.

    Returns a dict with arrays ``g_bias`` and ``r_trace`` of shape
    ``(n_steps, n_neurons)``, or ``None`` if homeostasis was not enabled on
    the last run. When ``homeostasis_params["eta"] != 0`` (homeostatic
    synaptic plasticity active), the dict also carries ``w_final``
    ``(n_edges,)`` and ``w_trace`` ``(n_steps, n_edges)``: the plastic
    edge-weight trajectory. These are computational-control diagnostics
    (proxy), not a biological-mechanism claim.
    """
    return getattr(self, "_last_homeostasis_diag", None)


def last_hdp_diagnostics(self) -> "Optional[dict[str, Any]]":
    """Return the full per-step HDP diagnostics from the most recent
    ``simulate(...)`` call with ``enable_hdp=True``.

    Returns a dict with ``H_final``/``H_trace`` shaped
    ``(n_steps, n_neurons)`` for scalar H or
    ``(n_steps, n_neurons, h_state_dim)`` for vector H, plus
    ``w_final``/``w_trace`` ``(n_steps, n_edges)``, or ``None`` if HDP
    was not enabled on the last run. If ``hdp_params["record_weight_trace"]``
    was explicitly set to ``False`` (recommended when n_steps * n_edges
    would exceed device memory -- e.g. 10,000 steps x 2,000,000 edges x
    4 bytes = 80GB, a real reproduced OOM), ``w_trace`` is ``None`` while
    ``w_final`` remains the correct terminal weight state either way; the
    default (``True``) matches this method's documented contract exactly.
    See ``jaxfne.emitters.simulate_edge_recurrent_izhikevich_hdp`` for the
    underlying kernel and ``jaxfne.hdp_network.DEFAULT_HDP`` /
    ``DEFAULT_HDP_DESYNC`` for tuned presets. Computational-control
    diagnostics (proxy), not a biological-mechanism claim.
    """
    return getattr(self, "_last_hdp_diag", None)


def simulate_condition(
    self,
    sim: Simulation,
    condition: "ParadigmCondition",
    *,
    drive_amplitude: float = 5.0,
    event_duration_ms: float = 50.0,
) -> Signals:
    """Convenience wrapper: simulate one trial condition with event-aligned drive injection.

    Equivalent to ``simulate(sim, paradigm=condition)`` but allows per-call
    override of ``drive_amplitude`` and ``event_duration_ms``.
    No calibrated amplitude, PDE, or empirical claim is introduced.
    """
    if isinstance(self.params["emitter"], AdExParams):
        raise ValueError(
            "simulate_condition(condition=...) is not realized for emitter family 'adex': it "
            "drives a paradigm, and the adex route consumes no input current"
        )
    if self.static.get("jansen_rit") is not None:
        raise ValueError(
            "simulate_condition(condition=...) is not realized for emitter family 'jansen_rit': "
            "it drives a paradigm, and the declared input is emitter(jansen_rit_drive=...)"
        )
    if isinstance(self.params["emitter"], LIFNetworkParams):
        raise ValueError(
            "simulate_condition(condition=...) is not realized for emitter family 'lif': "
            "pass an explicit StimulusSchedule as simulate(paradigm=...) instead"
        )
    schedule = stimulus_schedule(
        condition.events,
        n_neurons=self.params["emitter"].n_neurons,
        drive_amplitude=drive_amplitude,
        event_duration_ms=event_duration_ms,
        layer_labels=[row.get("layer") for row in self.neuron_table()],
    )
    signals = self.simulate(sim, paradigm=schedule)
    signals.metadata["condition_name"] = condition.name
    signals.metadata["has_omission"] = condition.has_omission()
    return signals


def simulate_batch(
    self, sim: Simulation, n_seeds: int = 4, seed: int | None = None
) -> dict[str, Any]:
    """Run a vectorized seed batch and return JSON-safe metadata plus arrays.

    This is a trial-replicate utility for notebook statistics.  It uses
    ``jax.vmap`` over PRNG keys and returns proxy arrays without changing the
    field-solver or calibration status.

    Member ``i`` is keyed ``jax.random.split(PRNGKey(base_seed), n_seeds)[i]``,
    with ``base_seed`` the ``seed`` argument or ``sim.seed``. With noise on, member
    ``i`` therefore differs from ``simulate`` at ``seed=i`` and at ``seed=base_seed``.
    """
    # Local import: see _simulate_arrays' matching comment above.
    from .core import _resolve_homeostasis_k_gain, _homeostasis_params_cache_fingerprint

    if (
        isinstance(n_seeds, (bool, _np_host.bool_))
        or not isinstance(n_seeds, numbers.Integral)
        or int(n_seeds) < 1
    ):
        raise ValueError(
            f"simulate_batch requires n_seeds >= 1 (int, not bool); got {n_seeds!r}"
        )
    runtime_cfg = sim.resolved_runtime
    base_seed = sim.seed if seed is None else int(seed)
    keys = jax.random.split(jax.random.PRNGKey(base_seed), int(n_seeds))
    emitter = self._require_izhikevich_emitter("simulate_batch")
    _refuse_event_delivery(runtime_cfg, "simulate_batch (Izhikevich)")
    _require_backend_available(runtime_cfg.selected_backend)

    # P-062: metadata records the backend that runs; the runtime report keeps the request.
    requested_backend = runtime_cfg.recurrent_backend
    runtime_cfg = _resolve_recurrent_backend(
        self, runtime_cfg, _edge_only_controller(self, runtime_cfg, batch=True),
    )
    # P-063: the dense batch kernel has no delay path either; refuse instead of dropping delays.
    if runtime_cfg.recurrent_backend != "edge_list" and _has_finite_delays(self):
        raise ValueError(
            "recurrent_backend='dense' has no finite-delay path; edge delay_steps must be all "
            "zero (use recurrent_backend='edge_list' for delayed runs)"
        )
    batch_executed_backend = runtime_cfg.recurrent_backend
    # The batch kernel draws no Poisson drive, applies no ablation, always
    # returns sources and never builds a field.
    refuse_poisson_drive_list(sim.poisson_drive, "simulate_batch")
    for _name in (
        "poisson_drive",
        "background_noise",
        "ablation",
        "gaussian_drive",
        "silence",
        "replace",
        "edge_gain",
        "source_feedback",
        "axial_source_mode",
    ):
        if getattr(sim, _name) is not None:
            raise ValueError(
                f"simulate_batch does not consume Simulation.{_name}; use simulate() "
                "per seed or run_trials()"
            )
    from .neuronal_tensor import preset_background_noise

    if preset_background_noise(self.cfg) is not None:
        raise ValueError(
            "simulate_batch does not consume preset background_noise; use simulate() "
            "per seed or run_trials()"
        )
    if not sim.record_sources:
        raise ValueError(
            "simulate_batch does not consume Simulation.record_sources=False; it "
            "always returns sources"
        )

    homeo_on = bool(getattr(runtime_cfg, "enable_homeostasis", False))
    hdp_on = bool(getattr(runtime_cfg, "enable_hdp", False))
    if homeo_on and runtime_cfg.synaptic_kernel == "receptor_exponential":
        raise ValueError(
            "enable_homeostasis is not supported with synaptic_kernel='receptor_exponential'."
        )
    if homeo_on:
        _refuse_homeostasis_delays(self)
    # Batch homeostasis reads no hdp_params key; the plain kernels read noise_scale (P-069).
    _refuse_unrealized_hdp_params(
        runtime_cfg,
        consumed=() if homeo_on else ("noise_scale",),
        route="simulate_batch homeostasis" if homeo_on else "simulate_batch",
    )
    if hdp_on and runtime_cfg.synaptic_kernel == "receptor_exponential":
        raise ValueError(
            "enable_hdp is not supported with "
            "synaptic_kernel='receptor_exponential'; use the default "
            "exponential synaptic kernel."
        )
    if hdp_on:
        for _init_key in ("hdp_initial_H", "hdp_initial_w"):
            if self.params.get(_init_key) is not None:
                raise ValueError(
                    f"simulate_batch does not consume params[{_init_key!r}] when "
                    "enable_hdp=True; use simulate() per seed or clear the initial HDP state"
                )
    _refuse_dense_receptor_kernel(runtime_cfg)
    # P-052: the dense default-order kernel in ``one`` realizes the surrogate;
    # the HDP, homeostasis and edge_list routes refuse it by name.
    if hdp_on:
        _refuse_surrogate(runtime_cfg, "the HDP kernel")
    if homeo_on:
        _refuse_surrogate(runtime_cfg, "the homeostasis kernel")
    if runtime_cfg.recurrent_backend == "edge_list":
        _refuse_surrogate(runtime_cfg, "the edge_list backend")
    _batch_surrogate_beta = (
        float(runtime_cfg.surrogate.beta)
        if runtime_cfg.surrogate is not None and runtime_cfg.surrogate.method == "sigmoid_beta"
        else None
    )
    _decls = getattr(self.cfg, "emitters", None) or []
    _order = (_decls[0].get("izhikevich_update_order", "default") if _decls else "default") or "default"
    if _order != "default":
        raise ValueError(
            f"simulate_batch runs the default Izhikevich update order; "
            f"izhikevich_update_order={_order!r} is realized by simulate() per seed"
        )
    if not hdp_on and not homeo_on:
        # HDP/homeostasis paths always use the sparse-edge kernel; only the
        # plain backend dispatch below can hand the dense kernel rule edges.
        _refuse_dense_connection_rules(self, runtime_cfg)
    edge_kernel_fn = (
        simulate_receptor_exponential_izhikevich
        if runtime_cfg.synaptic_kernel == "receptor_exponential"
        else simulate_edge_recurrent_izhikevich
    )
    _hp = _private_copy(dict(runtime_cfg.homeostasis_params or {}))
    _hdp = _private_copy(dict(runtime_cfg.hdp_params or {}))
    if _hdp.get("enable_boundary_stabilization", False):
        _hdp.setdefault("K_HDP", 0.0)
        _hdp.setdefault("K_w_ctrl", 0.0)

    use_edges = bool(hdp_on or homeo_on or runtime_cfg.recurrent_backend == "edge_list")
    edges = self.params["edge_list"] if use_edges else None
    _k_gain = _resolve_homeostasis_k_gain(_hp, emitter) if homeo_on else None
    _n_steps = int(sim.n_steps)
    _dt_ms = float(sim.dt_ms)
    _compute_dtype = runtime_cfg.compute_dtype
    _jnp_compute_dtype = runtime_cfg.jnp_compute_dtype
    _scan_unroll = runtime_cfg.scan_unroll
    _recurrent_backend = runtime_cfg.recurrent_backend

    def _one_batch_member(em_in, ed_in, k_gain_in, hp_in, hdp_in, k):
        """Run one batch member without closing over ``self`` or mutable caller state."""
        if hdp_on:
            # HDP engages the sparse-edge HDP kernel; per-step H_trace/w_trace
            # diagnostics are dropped here (batch is a seed-replicate statistics
            # utility -- use simulate() for full diagnostics passthrough).
            from .hdp_rule import is_registered_hdp_rule

            if is_registered_hdp_rule(hdp_in.get("hdp_rule")):
                from ._hdp_registrable_kernel import (
                    simulate_edge_recurrent_izhikevich_hdp_registered,
                )

                return simulate_edge_recurrent_izhikevich_hdp_registered(
                    em_in,
                    ed_in,
                    _n_steps,
                    _dt_ms,
                    k,
                    dtype=_compute_dtype,
                    hdp_rule=str(hdp_in["hdp_rule"]),
                    # P-064: read from the runtime params, as simulate() does;
                    # _hdp_kernel_kwargs never carries this key.
                    hdp_rule_params=hdp_in.get("hdp_rule_params", {}),
                    plasticity_mask=hdp_in.get("plasticity_mask"),
                    record_weight_trace=False,
                    noise_scale=hdp_in.get("noise_scale"),
                )[:3]
            kernel_kwargs = _hdp_kernel_kwargs(hdp_in)
            kernel_kwargs["record_weight_trace"] = False
            return simulate_edge_recurrent_izhikevich_hdp(
                em_in,
                ed_in,
                _n_steps,
                _dt_ms,
                k,
                dtype=_compute_dtype,
                noise_schedule=_chain_noise_schedule(
                    k, _n_steps, em_in.n_neurons, _jnp_compute_dtype
                ),
                unroll=_scan_unroll,
                **kernel_kwargs,
            )[:3]
        if homeo_on:
            # Homeostasis engages the sparse-edge homeostatic kernel; per-step
            # g_bias/r_trace diagnostics are dropped here (batch is a seed-replicate
            # statistics utility: use simulate() for full diagnostics passthrough).
            return simulate_edge_recurrent_izhikevich_homeostatic(
                em_in,
                ed_in,
                _n_steps,
                _dt_ms,
                k,
                dtype=_compute_dtype,
                r_star=hp_in.get("r_star", 0.05),
                tau_r_ms=hp_in.get("tau_r_ms", 300.0),
                alpha=hp_in.get("alpha", 1.0),
                k_gain=k_gain_in,
                g_min=hp_in.get("g_min", -12.0),
                g_max=hp_in.get("g_max", 8.0),
                r_max=hp_in.get("r_max", 1.0),
                eta=hp_in.get("eta", 0.0),
                tau_x_ms=hp_in.get("tau_x_ms", 100.0),
                w_min=hp_in.get("w_min", -10.0),
                w_max=hp_in.get("w_max", 10.0),
                v_floor=hp_in.get("v_floor", -150.0),
                v_ceiling=hp_in.get("v_ceiling", 100.0),
                u_abs_max=hp_in.get("u_abs_max", 2000.0),
                syn_abs_max=hp_in.get("syn_abs_max", 1.0e4),
                noise_scale=hp_in.get("noise_scale"),
                unroll=_scan_unroll,
            )[:3]
        if _recurrent_backend == "edge_list":
            _ek = {"noise_scale": hdp_in.get("noise_scale")}
            if edge_kernel_fn is simulate_edge_recurrent_izhikevich:
                _ek["unroll"] = _scan_unroll
            return edge_kernel_fn(
                em_in,
                ed_in,
                _n_steps,
                _dt_ms,
                k,
                dtype=_compute_dtype,
                **_ek,
            )[:3]
        return simulate_eig_izhikevich(
            em_in,
            _n_steps,
            _dt_ms,
            k,
            dtype=_compute_dtype,
            noise_scale=hdp_in.get("noise_scale"),
            surrogate_beta=_batch_surrogate_beta,
            unroll=_scan_unroll,
        )

    def one(k):
        """Documented public function `one`."""
        return _one_batch_member(emitter, edges, _k_gain, _hp, _hdp, k)

    # v0.0.21: honor runtime.vmap flag behaviorally.
    # vmap=True  → jax.vmap over keys (one compiled call, vectorized over batch).
    # vmap=False → Python-loop + jnp.stack (each key runs independently, no vmap).
    effective_vmap = runtime_cfg.resolve_vmap(int(n_seeds))
    if effective_vmap:
        if not hasattr(self, "_compiled_cache"):
            object.__setattr__(self, "_compiled_cache", _CompiledCache())
        B = int(n_seeds)
        Z = int(self.static.get("n_contacts", 16))
        C = int(emitter.n_neurons)
        T = _n_steps
        cache_key = (
            "simulate_batch",
            B,
            Z,
            C,
            T,
            runtime_cfg.actual_dtype,
            runtime_cfg.synaptic_kernel,
            runtime_cfg.recurrent_backend,
            homeo_on,
            hdp_on,
            runtime_cfg.selected_backend,
            _homeostasis_params_cache_fingerprint(_hp) if homeo_on else (),
            _homeostasis_params_cache_fingerprint(_hdp) if hdp_on else (),
            _batch_surrogate_beta,
        ) + _noise_scale_cache_suffix(_hdp) + _call_cache_suffix(sim, runtime_cfg)
        with _device_scope(runtime_cfg.selected_backend):
            effective_jit = runtime_cfg.resolve_jit(sim.n_steps, emitter.n_neurons, batch=B)
            if effective_jit:
                _entry_hp = _private_copy(_hp) if homeo_on else {}
                _entry_hdp = _private_copy(_hdp)
                # Heterogeneous delay_steps must stay concrete for _edge_max_delay_steps under jit.
                _has_hetero_delay = (
                    edges is not None
                    and getattr(edges, "delay_steps", None) is not None
                    and getattr(edges, "delay_storage", None) not in ("uniform", "uniform_zero")
                )
                _entry_delay_val = (
                    _private_copy(edges.delay_steps) if _has_hetero_delay else None
                )
                shared_key = cache_key + (
                    ("emitter_sig", _pytree_structural_sig(emitter)),
                    ("emitter_labels", tuple(emitter.labels) if emitter.labels is not None else None),
                    ("edges_sig", _pytree_structural_sig(edges)),
                    ("k_gain_sig", _pytree_structural_sig(_k_gain)),
                    ("hp_fp", _tree_fingerprint(_entry_hp) if homeo_on else ()),
                    ("hdp_fp", _tree_fingerprint(_entry_hdp)),
                    ("rule_id", _registered_rule_identity(_entry_hdp.get("hdp_rule")) if hdp_on else None),
                    (
                        "hetero_delay_fp",
                        _tree_fingerprint(_entry_delay_val)
                        if _entry_delay_val is not None
                        else None,
                    ),
                )
                if shared_key not in _SHARED_COMPILED_CACHE:
                    import time
                    from .validation import make_recompilation_guard

                    guard_mode = getattr(runtime_cfg, "recompilation_guard", "warning")

                    def run_mapped(em_in, ed_in, kg_in, keys_in):
                        ed_run = (
                            replace(ed_in, delay_steps=_entry_delay_val)
                            if (ed_in is not None and _entry_delay_val is not None)
                            else ed_in
                        )
                        return jax.vmap(
                            lambda k: _one_batch_member(
                                em_in, ed_run, kg_in, _entry_hp, _entry_hdp, k
                            )
                        )(keys_in)

                    run_mapped = make_recompilation_guard(
                        run_mapped,
                        name="simulate_batch",
                        recompilation_guard=guard_mode,
                        B=B,
                        Z=Z,
                        C=C,
                        T=T,
                        cache_key=shared_key,
                    )
                    shared_fn = jax.jit(run_mapped)
                    _SHARED_COMPILED_CACHE[shared_key] = shared_fn
                    self._compiled_cache[cache_key] = (
                        lambda k, _em=emitter, _ed=edges, _kg=_k_gain, _fn=shared_fn: _fn(
                            _em, _ed, _kg, k
                        )
                    )
                    t0 = time.perf_counter()
                    results = shared_fn(emitter, edges, _k_gain, keys)
                    t1 = time.perf_counter()
                    if not hasattr(self, "_warmup_times"):
                        object.__setattr__(self, "_warmup_times", [])
                    self._warmup_times.append(t1 - t0)
                    voltages, spikes, sources = results
                else:
                    shared_fn = _SHARED_COMPILED_CACHE[shared_key]
                    if cache_key not in self._compiled_cache:
                        self._compiled_cache[cache_key] = (
                            lambda k, _em=emitter, _ed=edges, _kg=_k_gain, _fn=shared_fn: _fn(
                                _em, _ed, _kg, k
                            )
                        )
                    voltages, spikes, sources = shared_fn(emitter, edges, _k_gain, keys)
            else:
                run = jax.vmap(one)
                voltages, spikes, sources = run(keys)
        batch_execution_mode = "jax_vmap"
    else:
        per_key = [one(k) for k in keys]
        voltages = jnp.stack([t[0] for t in per_key], axis=0)
        spikes = jnp.stack([t[1] for t in per_key], axis=0)
        sources = jnp.stack([t[2] for t in per_key], axis=0)
        batch_execution_mode = "python_loop_stack"

    if runtime_cfg.recurrent_backend == "edge_list":
        batch_status = (
            "vmap_seed_batch_v0.0.11"
            if runtime_cfg.synaptic_kernel == "receptor_exponential"
            else "vmap_seed_batch_v0.0.9"
        )
    else:
        batch_status = "vmap_seed_batch_v0.0.8"
    # Only the vmap branch consults resolve_jit (at the compile decision above);
    # the python loop runs the kernels without a jit wrapper.
    batch_jit = (
        runtime_cfg.resolve_jit(sim.n_steps, emitter.n_neurons, batch=int(n_seeds))
        if effective_vmap
        else False
    )
    return {
        "V_m": voltages.astype(runtime_cfg.jnp_dtype),
        "spikes": spikes,
        "sources": sources.astype(runtime_cfg.jnp_dtype),
        "metadata": json_safe(
            {
                "batch_status": batch_status,
                "batch_execution_mode": batch_execution_mode,
                "n_seeds": int(n_seeds),
                "seed": base_seed,
                "runtime": {**runtime_cfg.runtime_report(effective_jit=batch_jit),
                            "recurrent_backend": requested_backend},
                "field_claim_level": "proxy_readout",
                "physical_amplitude_calibrated": False,
                "recurrent_backend": batch_executed_backend,
                "synaptic_kernel": runtime_cfg.synaptic_kernel,
                "enable_homeostasis": homeo_on,
                "homeostasis_params": _hp if homeo_on else None,
                "enable_hdp": hdp_on,
                "hdp_params": _hdp if hdp_on else None,
                "source_model": _SOURCE_PROXY_METADATA,
            }
        ),
    }


def _checked_batch_seeds(seeds: Any) -> list[int]:
    """Validate a batch seed list: non-empty ints; bools refused by name."""
    try:
        raw = list(seeds)
    except TypeError:
        raise ValueError(f"seeds must be a non-empty sequence of int seeds; got {seeds!r}")
    if not raw or any(isinstance(s, bool) or not isinstance(s, (int, _np_host.integer)) for s in raw):
        raise ValueError(f"seeds must be a non-empty sequence of int seeds; got {raw!r}")
    return [int(s) for s in raw]


def _refuse_seed_batch_runtime(runtime_cfg: RuntimeConfig, route: str) -> None:
    """Refuse RuntimeConfig fields not realized on the seed-batch routes, while preserving bfloat16/seed/hdp contracts."""
    requested_backend = getattr(runtime_cfg, "recurrent_backend", None)
    if requested_backend not in (None, "auto", "edge_list"):
        raise ValueError(
            f"RuntimeConfig(recurrent_backend={requested_backend!r}) is not realized on {route}: "
            "seed-batch routes execute edge_list kernels only"
        )
    if bool(getattr(runtime_cfg, "enable_homeostasis", False)):
        raise ValueError(
            f"RuntimeConfig(enable_homeostasis=True) is not realized on {route}: leave enable_homeostasis False"
        )
    default_hom = RuntimeConfig.__dataclass_fields__["homeostasis_params"].default_factory()
    if dict(getattr(runtime_cfg, "homeostasis_params", None) or {}) != default_hom:
        raise ValueError(
            f"RuntimeConfig(homeostasis_params=...) is not realized on {route}: leave homeostasis_params at its default"
        )
    syn_kernel = str(getattr(runtime_cfg, "synaptic_kernel", "exponential"))
    if syn_kernel != "exponential":
        raise ValueError(
            f"RuntimeConfig(synaptic_kernel={syn_kernel!r}) is not realized on {route}: leave synaptic_kernel='exponential'"
        )
    vmap_val = getattr(runtime_cfg, "vmap", False)
    if str(vmap_val).lower() not in {"false", "0"}:
        raise ValueError(
            f"RuntimeConfig(vmap={vmap_val!r}) is not realized on {route}: seed-batch routes compile one lax.map batch directly; leave vmap=False"
        )
    jit_val = getattr(runtime_cfg, "jit", "auto")
    if str(jit_val).lower() in {"false", "0"}:
        raise ValueError(
            f"RuntimeConfig(jit=False) is not realized on {route}: seed-batch routes execute compiled jax.jit(lax.map); leave jit='auto' or True"
        )
    _refuse_unrealized_hdp_params(runtime_cfg, consumed=(), route=route)


def _prepare_seed_batch_common(
    self: "Model",
    sim: Simulation,
    seeds: Any,
    *,
    route: str,
    allow_hdp: bool = False,
) -> tuple[list[int], RuntimeConfig]:
    """Shared seed, drive, and runtime validation for compiled lax.map seed-batch routes."""
    seed_list = _checked_batch_seeds(seeds)
    _refuse_gaussian_drive_family(self, sim)
    _refuse_background_noise_family(self, sim)
    if int(sim.seed) != 0:
        detail = (
            "per-member seeds ride poisson_drive['seed'], so leave Simulation.seed at 0"
            if not allow_hdp
            else "per-member seeds are the seeds argument, so leave Simulation.seed at 0"
        )
        raise ValueError(
            f"{route} does not consume Simulation.seed (got {int(sim.seed)}); {detail}"
        )
    runtime_cfg = sim.resolved_runtime
    if not allow_hdp and bool(getattr(runtime_cfg, "enable_hdp", False)):
        raise ValueError(
            f"RuntimeConfig(enable_hdp=True) is not realized on {route}: leave enable_hdp False"
        )
    _refuse_surrogate(runtime_cfg, route)
    _refuse_event_delivery(runtime_cfg, route)
    if not allow_hdp:
        for _unconsumed_field in ("silence", "replace", "edge_gain", "source_feedback", "ablation"):
            if getattr(sim, _unconsumed_field) is not None:
                raise ValueError(
                    f"{route} does not realize Simulation.{_unconsumed_field}; "
                    "run serial simulate() instead"
                )
        _refuse_seed_batch_runtime(runtime_cfg, route)
    else:
        _refuse_silence_family(self, sim)
        _refuse_replace_family(self, sim)
        _refuse_edge_gain_family(self, sim)
        _refuse_source_feedback_family(self, sim)
        _refuse_seed_batch_runtime(runtime_cfg, route)
    return seed_list, runtime_cfg


def _run_cached_lax_map(
    self: "Model",
    cache_key: tuple[Any, ...],
    one_fn: Any,
    batch_arg: Any,
    *,
    backend: str,
    shared_key: tuple[Any, ...] | None = None,
    shared_static_args: tuple[Any, ...] = (),
    guard_name: str | None = None,
    recompilation_guard: str = "warning",
    guard_dims: tuple[int, int, int, int] | None = None,
) -> Any:
    """Compile once and execute ``jax.jit(jax.lax.map(...))`` under ``_device_scope``.

    When ``shared_key`` is supplied, the compiled executable lives in
    ``_SHARED_COMPILED_CACHE`` guarded by :func:`make_recompilation_guard` without
    ``compile_cache=``, and ``self._compiled_cache[cache_key]`` holds a thin wrapper
    bound to this model's ``shared_static_args``.
    """
    if not hasattr(self, "_compiled_cache"):
        object.__setattr__(self, "_compiled_cache", _CompiledCache())
    with _device_scope(backend):
        if shared_key is not None:
            if shared_key not in _SHARED_COMPILED_CACHE:
                import time
                from .validation import make_recompilation_guard

                B, Z, C, T = guard_dims if guard_dims is not None else (1, 0, 0, 0)

                def _mapped_shared(static_in, xs):
                    return jax.lax.map(lambda x: one_fn(static_in, x), xs)

                guarded = make_recompilation_guard(
                    _mapped_shared,
                    name=guard_name or str(cache_key[0]),
                    recompilation_guard=recompilation_guard,
                    B=int(B),
                    Z=int(Z),
                    C=int(C),
                    T=int(T),
                    cache_key=shared_key,
                )
                shared_fn = jax.jit(guarded)
                _SHARED_COMPILED_CACHE[shared_key] = shared_fn
                self._compiled_cache[cache_key] = (
                    lambda xs, _sa=shared_static_args, _fn=shared_fn: _fn(_sa, xs)
                )
                t0 = time.perf_counter()
                out = shared_fn(shared_static_args, batch_arg)
                t1 = time.perf_counter()
                if not hasattr(self, "_warmup_times"):
                    object.__setattr__(self, "_warmup_times", [])
                self._warmup_times.append(t1 - t0)
                return out
            shared_fn = _SHARED_COMPILED_CACHE[shared_key]
            if cache_key not in self._compiled_cache:
                self._compiled_cache[cache_key] = (
                    lambda xs, _sa=shared_static_args, _fn=shared_fn: _fn(_sa, xs)
                )
            return shared_fn(shared_static_args, batch_arg)
        if cache_key not in self._compiled_cache:
            self._compiled_cache[cache_key] = jax.jit(lambda xs: jax.lax.map(one_fn, xs))
        return self._compiled_cache[cache_key](batch_arg)


def simulate_adex_seed_batch(self: "Model", sim: Simulation, seeds: Any) -> dict[str, Any]:
    """Run one compiled AdEx seed batch; member i is keyed PRNGKey(seeds[i]).

    Matches N serial ``simulate`` runs whose ``poisson_drive["seed"]`` is ``seeds[i]``:
    spikes and random draws exactly, ``V_m`` within 1e-4 mV away from spikes, and a time shift
    below 1e-4 ms on the spike upstroke (on jax 0.11.2, 11 of 192 seeds exceeded 1e-4 mV just
    before a spike, with a largest voltage gap of 2.3e-4 mV, while spikes stayed identical).
    The template's own drive seed is replaced per member; ``sim.seed`` must stay 0 (the route
    consumes no Simulation seed, so a non-default value is refused, never ignored).
    Duplicate seeds are allowed and give identical members; without a drive every member
    repeats the serial run. Members run sequentially inside one compiled program
    (``jax.lax.map``, not ``vmap``: batch-dim vectorization changes float32 codegen by
    ~1 ulp, and sequential mapping keeps the gap small). Steady-state is one
    dispatch and beats N serial dispatches (3-member probe on this box: 0.002s vs
    1.29s warm serial); the first call pays the one jit compile. continuation is
    not realized here (no chunk cursor, no
    delay-in-flight carry): continue segments through serial ``simulate``.
    """
    from ._construct_adex import adex_external_drive_kwargs, adex_kernel_args

    if not isinstance(self.params["emitter"], AdExParams):
        raise ValueError(
            "simulate_adex_seed_batch is only realized for emitter family 'adex'; got "
            f"{type(self.params['emitter']).__name__}"
        )
    seed_list, runtime_cfg = _prepare_seed_batch_common(
        self, sim, seeds, route="simulate_adex_seed_batch", allow_hdp=False
    )
    if getattr(sim, "axial_source_mode", None) is not None:
        raise ValueError(
            "simulate_adex_seed_batch does not consume Simulation.axial_source_mode; "
            "run serial simulate() on an adex2comp model instead"
        )
    if not sim.record_fields:
        raise ValueError(
            "simulate_adex_seed_batch does not consume Simulation.record_fields=False; "
            "the route never builds a field"
        )
    if not sim.record_sources:
        raise ValueError(
            "simulate_adex_seed_batch does not consume Simulation.record_sources=False; "
            "the route records no sources"
        )
    _require_backend_available(runtime_cfg.selected_backend)
    for _meta_key, _want in (("dt_ms", sim.dt_ms), ("duration_ms", sim.duration_ms)):
        _have = self.cfg.metadata.get(_meta_key)
        if _have is not None and float(_have) != float(_want):
            raise ValueError(
                f"runtime({_meta_key}={_have!r}) conflicts with Simulation({_meta_key}={_want!r}): "
                f"set {_meta_key} on Simulation only"
            )
    kernel_kwargs = adex_kernel_args(self, sim.dt_ms, dtype=runtime_cfg.compute_dtype)
    refuse_poisson_drive_list(sim.poisson_drive, "simulate_adex_seed_batch (emitter family 'adex')")
    has_drive = sim.poisson_drive is not None
    drive_template: dict[str, Any] = {}
    drive_fp = ""
    if has_drive:
        per_drive = [
            adex_external_drive_kwargs(self, replace(sim, poisson_drive={**sim.poisson_drive, "seed": s}))
            for s in seed_list
        ]
        drive_template = {k: v for k, v in per_drive[0].items() if k != "key"}
        per_keys = [d["key"] for d in per_drive]
        drive_fp = repr(
            {k: (v if isinstance(v, (str, int, float, bool)) or v is None else _np_host.asarray(v).tolist())
             for k, v in per_drive[0].items() if k != "key"}
        )
    else:
        per_keys = [jax.random.PRNGKey(s) for s in seed_list]
    keys = jnp.stack([jnp.asarray(k) for k in per_keys])

    _params_obj = kernel_kwargs["params"]
    _entry_labels = tuple(_params_obj.labels)
    _param_arrays = tuple(_params_obj[:-1])
    _ew_in = kernel_kwargs.get("edge_weight_nS")
    _has_i_ext = "I_ext_pA" in kernel_kwargs
    _i_ext_in = kernel_kwargs.get("I_ext_pA")
    _has_ew0 = "edge0_weight_nS" in kernel_kwargs
    _ew0_in = kernel_kwargs.get("edge0_weight_nS")
    _static_kwargs = {
        k: v
        for k, v in kernel_kwargs.items()
        if k not in ("params", "edge_weight_nS", "I_ext_pA", "edge0_weight_nS")
    }
    _entry_static_kwargs = _private_copy(_static_kwargs)
    _entry_drive_template = _private_copy(drive_template)
    _n_steps_i = int(sim.n_steps)
    _dt_f = float(sim.dt_ms)

    def one(static_in, key):
        """Batched AdEx member: serial kernel under one member key."""
        pa_in, ew_in, ie_in, ew0_in = static_in
        kw_run = dict(_entry_static_kwargs)
        kw_run["params"] = AdExParams(*pa_in, labels=_entry_labels)
        if ew_in is not None:
            kw_run["edge_weight_nS"] = ew_in
        if _has_i_ext:
            kw_run["I_ext_pA"] = ie_in
        if _has_ew0:
            kw_run["edge0_weight_nS"] = ew0_in
        if not has_drive:
            return simulate_adex(**kw_run, n_steps=_n_steps_i, dt_ms=_dt_f, record_v=True)
        return simulate_adex(
            **kw_run,
            **{**_entry_drive_template, "key": key},
            n_steps=_n_steps_i,
            dt_ms=_dt_f,
            record_v=True,
        )

    cache_key = (
        "simulate_adex_seed_batch", len(seed_list), _n_steps_i,
        runtime_cfg.actual_dtype, kernel_kwargs["decay"], kernel_kwargs["step_order"],
        runtime_cfg.selected_backend, drive_fp,
    ) + _call_cache_suffix(sim, runtime_cfg)
    shared_key = cache_key + (
        ("adex_labels", _entry_labels),
        ("param_arrays_sig", _pytree_structural_sig(_param_arrays)),
        ("edge_weight_sig", _pytree_structural_sig(_ew_in)),
        ("has_i_ext", _has_i_ext),
        ("i_ext_sig", _pytree_structural_sig(_i_ext_in)),
        ("has_ew0", _has_ew0),
        ("ew0_sig", _pytree_structural_sig(_ew0_in)),
        ("static_kwargs", _tree_fingerprint(_entry_static_kwargs)),
        ("drive_template", _tree_fingerprint(_entry_drive_template)),
    )
    _n_edges = int(_ew_in.shape[0]) if _ew_in is not None else 0
    _n_neurons = int(_params_obj.C_pF.shape[0])
    batched = _run_cached_lax_map(
        self,
        cache_key,
        one,
        keys,
        backend=runtime_cfg.selected_backend,
        shared_key=shared_key,
        shared_static_args=(_param_arrays, _ew_in, _i_ext_in, _ew0_in),
        guard_name="simulate_adex_seed_batch",
        recompilation_guard=getattr(runtime_cfg, "recompilation_guard", "warning"),
        guard_dims=(len(seed_list), _n_edges, _n_neurons, _n_steps_i),
    )
    if "edge0_pre" in kernel_kwargs:
        _unres = _np_host.asarray(
            batched["fixed_point_unresolved"], dtype=_np_host.int64
        )
        _n_unres = int(_unres.sum())
        if _n_unres:
            _first_step = int(_np_host.argmax(_unres.sum(axis=0) > 0))
            raise ValueError(
                "intra-step fixed point reached its cap intra_step_rounds="
                f"{int(kernel_kwargs['intra_step_rounds'])} "
                f"with {_n_unres} undelivered same-step spikes, "
                f"first at step {_first_step}; raise intra_step_rounds"
            )
    return {
        "spikes": batched["spikes"],
        "V_m": _storage(batched["V_mV"], runtime_cfg),
        "final": {k: _storage(batched[k], runtime_cfg) for k in ("V", "w", "ref", "g")},
        "metadata": json_safe(
            {
                "emitter_family": "adex",
                "seeds": list(seed_list),
                "key_derivation": "per-member PRNGKey(seed_i), serial-identical",
                "n_steps": int(sim.n_steps),
                "continuation": "not_realized_use_serial_simulate",
                # The batch is one jax.jit-compiled lax.map (cache miss builds it).
                "runtime": runtime_cfg.runtime_report(effective_jit=True),
                "recurrent_backend": "edge_list",  # the route's only kernel (P-062)
                "physical_amplitude_calibrated": False,
            }
        ),
    }


def simulate_lif_seed_batch(self: "Model", sim: Simulation, seeds: Any) -> dict[str, Any]:
    """Run one compiled LIF seed batch; member i rides serial seed seeds[i].

    Matches N serial ``simulate`` runs with ``Simulation(seed=seeds[i])``: spikes and
    random draws exactly, ``V_m`` within the declared contract of 1e-4 mV. The
    Poisson drive is rebuilt per member with ``poisson_chunk_seed(seeds[i] + 7919, 0)``
    and the HDP key is ``PRNGKey(seeds[i])``, exactly as the serial path. The template's
    ``sim.seed`` must stay 0; a template pinning ``poisson_drive["seed"]`` is refused
    (per-member keying needs the seed to ride the seeds argument). Duplicate seeds are
    allowed and give identical members. Members run sequentially inside one compiled
    program (``jax.lax.map``, not ``vmap``: batch-dim vectorization changes float32
    codegen, and sequential mapping keeps the gap small). ``local_inhibition``
    resolutions other than ``whole_step`` are not realized here (event replay stays
    serial), and model HDP diagnostics are untouched: per-member ``H_final``/``w_final``
    ride this output. Continue through serial ``simulate``: no continuation here.
    """
    from ._construct_lif import lif_edge_arrays, refuse_lif_simulation
    from .emitters_lif import simulate_lif_edge

    if not isinstance(self.params["emitter"], LIFNetworkParams):
        raise ValueError(
            "simulate_lif_seed_batch is only realized for emitter family 'lif'; got "
            f"{type(self.params['emitter']).__name__}"
        )
    seed_list, runtime_cfg = _prepare_seed_batch_common(
        self, sim, seeds, route="simulate_lif_seed_batch", allow_hdp=True
    )
    refuse_lif_simulation(sim, runtime_cfg)
    dtype = runtime_cfg.jnp_compute_dtype
    emitter: LIFNetworkParams = self.params["emitter"]
    edges = lif_edge_arrays(self)
    n_neurons = emitter.n_neurons
    lif_params = emitter.to_lif_params()
    inhibition_spec: dict[str, Any] | None = None
    for entry in (self.static.get("lif", {}) or {}).get("local_inhibition", []):
        if str(entry.get("resolution", "whole_step")) != "whole_step":
            raise ValueError(
                "simulate_lif_seed_batch is not realized for local_inhibition resolution "
                f"{entry.get('resolution')!r}; run event replay through serial simulate"
            )
        inhibition_spec = {
            "order": str(entry["order"]),
            **({"rounds": int(entry["rounds"])} if entry.get("rounds") is not None else {}),
        }
    inhibition_groups = None
    if inhibition_spec is not None:
        inhibition_groups = jnp.asarray(
            self.static["lif"]["local_inhibition_group_of_neuron"], dtype=jnp.int32)
    drive = jnp.asarray(emitter.drive, dtype=dtype)
    drive_2d = jnp.broadcast_to(drive, (sim.n_steps, n_neurons))
    has_poisson = sim.poisson_drive is not None
    if has_poisson:
        plan = _lif_poisson_plan(self, sim.poisson_drive, seed_is_member=True)
        drive_batch = jnp.stack([
            drive_2d + jnp.asarray(_lif_poisson_drive(
                plan, n_steps=sim.n_steps, n_neurons=n_neurons, dt_ms=sim.dt_ms,
                default_seed=s + 7919), dtype=dtype)
            for s in seed_list
        ])
    else:
        drive_batch = None
    hdp_static: dict[str, Any] = {}
    hdp_rule_name = None
    if bool(getattr(runtime_cfg, "enable_hdp", False)):
        from .hdp_rule import get_hdp_rule, is_registered_hdp_rule

        from ._hdp_family_kernel import check_rule_family_support
        from .hdp_rules_pcl import register as _ensure_pcl_stdp_registered

        hp = _private_copy(dict(runtime_cfg.hdp_params or {}))
        hdp_rule_name = hp.get("hdp_rule")
        if not is_registered_hdp_rule(hdp_rule_name):
            raise ValueError(
                "simulate_lif_seed_batch needs a registered hdp_rule; got "
                f"hdp_rule={hdp_rule_name!r}"
            )
        refused = sorted(set(hp) - _LIF_HDP_CONSUMED_KEYS, key=repr)
        if refused:
            raise ValueError(
                f"hdp_params keys {refused} are not consumed on emitter family 'lif' "
                f"(consumed: {sorted(_LIF_HDP_CONSUMED_KEYS)}); leave them unset"
            )
        _ensure_pcl_stdp_registered()
        descriptor, _ = get_hdp_rule(str(hdp_rule_name))
        check_rule_family_support(descriptor, family="lif", rule_name=str(hdp_rule_name))
        if self.params.get("hdp_initial_w") is not None:
            raise ValueError(
                "hdp_initial_w is not realized for emitter family 'lif' under a registered "
                "rule: edge weights come from params['edge_list']"
            )
        hdp_static = {
            "hdp_rule": str(hdp_rule_name),
            "hdp_rule_params": hp.get("hdp_rule_params"),
            "plasticity_mask": hp.get("plasticity_mask"),
            "H0": _private_copy(self.params.get("hdp_initial_H")),
            "key": None,
        }
    from .emitters_lif import LIFParams

    edge_pre, edge_post = edges["pre"], edges["post"]
    edge_weight, edge_delay = edges["weight"], edges["delay_steps"]
    edge_group = edges.get("group")
    n_steps, dt_ms = int(sim.n_steps), float(sim.dt_ms)
    # LIFParams.labels is static non-array metadata and tau_syn_ms is checked
    # concretely in simulate_lif_edge; the remaining 9 parameter arrays flow
    # as explicit traced args so distinct Models reuse one compiled program.
    _entry_labels = tuple(lif_params.labels)
    _lif_param_arrays = tuple(lif_params[:-2])
    _entry_tau_syn_ms = _private_copy(lif_params.tau_syn_ms)
    _entry_edge_pre = _private_copy(edge_pre)
    _entry_edge_post = _private_copy(edge_post)
    _entry_edge_delay = _private_copy(edge_delay)
    _entry_edge_group = _private_copy(edge_group)
    _has_hdp = hdp_rule_name is not None
    _h0_in = self.params.get("hdp_initial_H") if _has_hdp else None
    _entry_hdp_rule_params = _private_copy(hdp_static.get("hdp_rule_params")) if _has_hdp else None
    _entry_plasticity_mask = _private_copy(hdp_static.get("plasticity_mask")) if _has_hdp else None
    _inhib_rounds = None if inhibition_spec is None else inhibition_spec.get("rounds")
    _inhib_order = "ascending" if inhibition_spec is None else inhibition_spec["order"]
    _drive_static = None if has_poisson else drive_2d

    def one(static_in, xs):
        """Batched LIF member: serial kernel under one drive row and key."""
        lp_arrays, ew_in, ig_in, h0_in, drive_static_in = static_in
        if has_poisson:
            drive_row, key = xs
        else:
            drive_row, key = drive_static_in, xs
        lp_run = LIFParams(*lp_arrays, _entry_tau_syn_ms, _entry_labels)
        kw: dict[str, Any] = {}
        if _has_hdp:
            kw["hdp_rule"] = str(hdp_rule_name)
            kw["hdp_rule_params"] = _entry_hdp_rule_params
            kw["plasticity_mask"] = _entry_plasticity_mask
            kw["H0"] = h0_in
            kw["key"] = key
        return simulate_lif_edge(
            lp_run,
            n_steps=n_steps,
            dt_ms=dt_ms,
            edge_pre=_entry_edge_pre,
            edge_post=_entry_edge_post,
            edge_weight=ew_in,
            edge_delay_steps=_entry_edge_delay,
            edge_group=_entry_edge_group,
            I_ext_pA=drive_row,
            record_v=True,
            local_inhibition_rounds=_inhib_rounds,
            local_inhibition_order=_inhib_order,
            local_inhibition_groups=ig_in,
            **kw,
        )

    keys = jnp.stack([jax.random.PRNGKey(s) for s in seed_list])
    cache_key = (
        "simulate_lif_seed_batch", len(seed_list), int(n_neurons), int(n_steps),
        int(edge_pre.shape[0]), runtime_cfg.actual_dtype, runtime_cfg.selected_backend,
        hdp_rule_name, ("poisson_drive", has_poisson),
        None if inhibition_spec is None else (_inhib_rounds, _inhib_order),
    ) + _call_cache_suffix(sim, runtime_cfg)
    shared_key = cache_key + (
        ("dt_ms", dt_ms),
        ("lif_labels", _entry_labels),
        ("lif_param_arrays_sig", _pytree_structural_sig(_lif_param_arrays)),
        ("tau_syn_ms", _tree_fingerprint(_entry_tau_syn_ms)),
        ("edge_pre", _tree_fingerprint(_entry_edge_pre)),
        ("edge_post", _tree_fingerprint(_entry_edge_post)),
        ("edge_delay_steps", _tree_fingerprint(_entry_edge_delay)),
        ("edge_group", _tree_fingerprint(_entry_edge_group)),
        ("edge_weight_sig", _pytree_structural_sig(edge_weight)),
        ("inhibition_groups_sig", _pytree_structural_sig(inhibition_groups)),
        ("h0_sig", _pytree_structural_sig(_h0_in)),
        ("drive_static_sig", _pytree_structural_sig(_drive_static)),
        ("hdp_rule_params", _tree_fingerprint(_entry_hdp_rule_params)),
        ("plasticity_mask", _tree_fingerprint(_entry_plasticity_mask)),
        ("rule_id", _registered_rule_identity(hdp_rule_name)),
    )
    map_xs = (drive_batch, keys) if has_poisson else keys
    batched = _run_cached_lax_map(
        self,
        cache_key,
        one,
        map_xs,
        backend=runtime_cfg.selected_backend,
        shared_key=shared_key,
        shared_static_args=(
            _lif_param_arrays,
            edge_weight,
            inhibition_groups,
            _h0_in,
            _drive_static,
        ),
        guard_name="simulate_lif_seed_batch",
        recompilation_guard=getattr(runtime_cfg, "recompilation_guard", "warning"),
        guard_dims=(len(seed_list), int(edge_pre.shape[0]), int(n_neurons), n_steps),
    )
    out: dict[str, Any] = {
        "spikes": batched["spikes"],
        "V_m": _storage(batched["V_mV"], runtime_cfg),
        "w_final": _storage(batched["w_final"], runtime_cfg),
        "metadata": json_safe(
            {
                "emitter_family": "lif",
                "seeds": list(seed_list),
                "key_derivation": "poisson_chunk_seed(seed_i + 7919, 0) + PRNGKey(seed_i), serial-identical",
                "n_steps": int(sim.n_steps),
                "continuation": "not_realized_use_serial_simulate",
                # The batch is one jax.jit-compiled lax.map (cache miss builds it).
                "runtime": runtime_cfg.runtime_report(effective_jit=True),
                "recurrent_backend": "edge_list",  # the route's only kernel (P-062)
                "physical_amplitude_calibrated": False,
            }
        ),
    }
    if "H_final" in batched:
        out["H_final"] = _storage(batched["H_final"], runtime_cfg)
    return out


def run_trials(
    self, batch: TrialBatch, sim: Simulation, collect_errors: bool = False
) -> TrialBatchResult:
    """Execute a batch of trials sequentially.

    For each trial in the batch, this method:
    1. Replaces sim.seed with trial.seed.
    2. Calls self.simulate(sim_trial, paradigm=trial.condition).
    3. If collect_errors=False (default): raises immediately on failure.
       If collect_errors=True: records exception in TrialResult and continues.

    Returns a TrialBatchResult containing all individual TrialResults (or raises on first failure).
    """
    results: list[TrialResult] = []
    for trial in batch.trials:
        sim_trial = sim.with_seed(trial.seed)
        try:
            signals = self.simulate(sim_trial, paradigm=trial.condition)
            results.append(
                TrialResult(
                    trial_id=trial.trial_id,
                    condition_label=trial.condition.name if trial.condition else None,
                    signals=signals,
                    success=True,
                    metadata=trial.metadata,
                )
            )
        except Exception as e:
            if not collect_errors:
                raise
            results.append(
                TrialResult(
                    trial_id=trial.trial_id,
                    condition_label=trial.condition.name if trial.condition else None,
                    signals=None,
                    success=False,
                    error_message=str(e),
                    metadata=trial.metadata,
                )
            )
    return TrialBatchResult(
        batch_id=batch.batch_id, results=tuple(results), metadata=batch.metadata
    )


_VMAP_SCALAR_TUNE_PARAMS = frozenset({"source_scale", "drive_gain", "synaptic_gain", "gAMPA"})
_LIF_BATCH_SCALAR_TUNE_PARAMS = frozenset({"drive_gain", "synaptic_gain", "gAMPA"})


def _validate_candidate_batch_seeds(seeds: Sequence[int]) -> jax.Array:
    """Validate candidate seed integers in ``[0, 2**32)`` and return a uint32 array."""
    validated_seeds: list[int] = []
    for idx, s in enumerate(seeds):
        if isinstance(s, (bool, _np_host.bool_)) or not isinstance(s, numbers.Integral):
            raise ValueError(
                f"seeds[{idx}] must be an integer in [0, 2**32); got {s!r} ({type(s).__name__})"
            )
        s_int = int(s)
        if s_int < 0 or s_int >= 2**32:
            raise ValueError(f"seeds[{idx}] must be in [0, 2**32); got {s_int}")
        validated_seeds.append(s_int)
    return jnp.asarray(_np_host.asarray(validated_seeds, dtype=_np_host.uint32))


def _simulate_lif_param_dict_candidate_batch_arrays(
    self: "Model",
    sim: Simulation,
    param_names: tuple[str, ...],
    col_lists: list[list[float]],
    seeds: list[int],
    *,
    record_v: bool = True,
) -> tuple[jax.Array, jax.Array | None, jax.Array, None, None, dict[str, Any]] | None:
    """Run a LIF scalar candidate batch via one compiled ``jax.lax.map`` call.

    Reuses :func:`lif_edge_arrays`, :func:`simulate_lif_edge`, and
    :func:`_run_cached_lax_map` so float32 trajectories match serial
    ``Model.simulate`` runs without ``jax.vmap`` codegen drift. Returns ``None``
    when the parameter set, model, or simulation uses an ineligible route.
    """
    from ._construct_lif import lif_edge_arrays, refuse_lif_simulation
    from .emitters_lif import simulate_lif_edge

    if any(p not in _LIF_BATCH_SCALAR_TUNE_PARAMS for p in param_names):
        return None
    if self.params.get("edge_list") is None:
        return None
    runtime_cfg = sim.resolved_runtime
    try:
        refuse_lif_simulation(sim, runtime_cfg)
    except ValueError:
        return None
    if (
        runtime_cfg.edge_delivery != "all_edges"
        or runtime_cfg.surrogate is not None
        or sim.poisson_drive is not None
        or sim.gaussian_drive is not None
        or sim.background_noise is not None
        or sim.ablation is not None
        or sim.silence is not None
        or sim.replace is not None
        or sim.edge_gain is not None
        or sim.source_feedback is not None
        or getattr(runtime_cfg, "enable_homeostasis", False)
        or getattr(runtime_cfg, "enable_hdp", False)
        or _ensemble_member_counts(self) is not None
    ):
        return None

    emitter: LIFNetworkParams = self.params["emitter"]
    n_neurons = int(emitter.n_neurons)
    inhibition_spec: dict[str, Any] | None = None
    for entry in (self.static.get("lif", {}) or {}).get("local_inhibition", []):
        if str(entry.get("resolution", "whole_step")) != "whole_step":
            return None
        inhibition_spec = {
            "order": str(entry["order"]),
            **({"rounds": int(entry["rounds"])} if entry.get("rounds") is not None else {}),
        }
    inhibition_groups = None
    if inhibition_spec is not None:
        raw_groups = (self.static.get("lif", {}) or {}).get("local_inhibition_group_of_neuron")
        if raw_groups is None:
            return None
        inhibition_groups = jnp.asarray(raw_groups, dtype=jnp.int32)
        if int(inhibition_groups.shape[0]) != n_neurons:
            return None

    if any(isinstance(v, (bool, _np_host.bool_)) for col in col_lists for v in col):
        return None
    dtype = runtime_cfg.jnp_compute_dtype
    val_np_dtype = _np_host.float64 if dtype == jnp.float64 else _np_host.float32
    vals_np = _np_host.stack(
        [_np_host.asarray(col, dtype=val_np_dtype) for col in col_lists],
        axis=1,
    )
    if not bool(_np_host.all(_np_host.isfinite(vals_np))):
        return None
    vals = jnp.asarray(vals_np, dtype=dtype)
    seed_arr = _validate_candidate_batch_seeds(seeds)
    batch_size = len(col_lists[0])

    edges = lif_edge_arrays(self)
    edge_pre = edges["pre"]
    edge_post = edges["post"]
    edge_delay = edges["delay_steps"]
    edge_group = edges.get("group")
    edge_weight_base = jnp.asarray(edges["weight"], dtype=dtype)
    drive_base = jnp.asarray(emitter.drive, dtype=dtype)
    lif_params = emitter.to_lif_params()
    n_steps = int(sim.n_steps)
    dt_ms = float(sim.dt_ms)
    cast_storage = runtime_cfg.jnp_compute_dtype != runtime_cfg.jnp_dtype

    from .emitters_lif import LIFParams

    _entry_labels = tuple(lif_params.labels)
    _lif_param_arrays = tuple(lif_params[:-2])
    _entry_tau_syn_ms = _private_copy(lif_params.tau_syn_ms)
    _entry_edge_pre = _private_copy(edge_pre)
    _entry_edge_post = _private_copy(edge_post)
    _entry_edge_delay = _private_copy(edge_delay)
    _entry_edge_group = _private_copy(edge_group)
    _inhib_rounds = None if inhibition_spec is None else inhibition_spec.get("rounds")
    _inhib_order = "ascending" if inhibition_spec is None else inhibition_spec["order"]
    _storage_dtype = runtime_cfg.jnp_dtype

    def one_candidate(static_in, xs: tuple[jax.Array, jax.Array]):
        lp_arrays, edge_w_in, drive_in, ig_in = static_in
        vals_row, _seed_u32 = xs
        drive_vec = drive_in
        edge_w = edge_w_in
        for idx, parameter in enumerate(param_names):
            val = vals_row[idx]
            if parameter == "drive_gain":
                drive_vec = drive_vec * jnp.asarray(val, dtype=drive_vec.dtype)
            elif parameter == "synaptic_gain":
                edge_w = edge_w * jnp.asarray(val, dtype=edge_w.dtype)
            else:  # gAMPA
                s = jnp.asarray(val, dtype=edge_w.dtype)
                edge_w = jnp.where(edge_w > 0, edge_w * s, edge_w)
        drive_2d = jnp.broadcast_to(drive_vec, (n_steps, n_neurons))
        lp_run = LIFParams(*lp_arrays, _entry_tau_syn_ms, _entry_labels)
        out = simulate_lif_edge(
            lp_run,
            n_steps=n_steps,
            dt_ms=dt_ms,
            edge_pre=_entry_edge_pre,
            edge_post=_entry_edge_post,
            edge_weight=edge_w,
            edge_delay_steps=_entry_edge_delay,
            edge_group=_entry_edge_group,
            I_ext_pA=drive_2d,
            record_v=record_v,
            local_inhibition_rounds=_inhib_rounds,
            local_inhibition_order=_inhib_order,
            local_inhibition_groups=ig_in,
        )
        if record_v:
            v_i = out["V_mV"].astype(_storage_dtype) if cast_storage else out["V_mV"]
            return v_i, out["spikes"]
        return out["spikes"]

    inhibition_key = None if inhibition_spec is None else (_inhib_rounds, _inhib_order)
    cache_key = (
        "simulate_lif_param_dict_candidate_batch",
        batch_size,
        n_neurons,
        n_steps,
        int(edge_pre.shape[0]),
        param_names,
        runtime_cfg.actual_dtype,
        runtime_cfg.selected_backend,
        record_v,
        inhibition_key,
    ) + _call_cache_suffix(sim, runtime_cfg)
    shared_key = cache_key + (
        ("dt_ms", dt_ms),
        ("cast_storage", cast_storage),
        ("storage_dtype", str(_storage_dtype)),
        ("lif_labels", _entry_labels),
        ("lif_param_arrays_sig", _pytree_structural_sig(_lif_param_arrays)),
        ("tau_syn_ms", _tree_fingerprint(_entry_tau_syn_ms)),
        ("edge_pre", _tree_fingerprint(_entry_edge_pre)),
        ("edge_post", _tree_fingerprint(_entry_edge_post)),
        ("edge_delay_steps", _tree_fingerprint(_entry_edge_delay)),
        ("edge_group", _tree_fingerprint(_entry_edge_group)),
        ("edge_weight_sig", _pytree_structural_sig(edge_weight_base)),
        ("drive_base_sig", _pytree_structural_sig(drive_base)),
        ("inhibition_groups_sig", _pytree_structural_sig(inhibition_groups)),
    )
    batched = _run_cached_lax_map(
        self,
        cache_key,
        one_candidate,
        (vals, seed_arr),
        backend=runtime_cfg.selected_backend,
        shared_key=shared_key,
        shared_static_args=(_lif_param_arrays, edge_weight_base, drive_base, inhibition_groups),
        guard_name="simulate_lif_param_dict_candidate_batch",
        recompilation_guard=getattr(runtime_cfg, "recompilation_guard", "warning"),
        guard_dims=(batch_size, int(edge_pre.shape[0]), n_neurons, n_steps),
    )
    if record_v:
        voltages_b, spikes_b = batched
    else:
        voltages_b, spikes_b = None, batched
    time_ms = jnp.arange(n_steps, dtype=dtype) * jnp.asarray(dt_ms, dtype=dtype)
    runtime_report = replace(runtime_cfg, recurrent_backend="edge_list").runtime_report(
        effective_jit=True
    )
    runtime_report["candidate_batch_mode"] = "jax_lax_map"
    return time_ms, voltages_b, spikes_b, None, None, runtime_report


def _simulate_param_dict_candidate_batch_arrays(
    self: "Model",
    sim: Simulation,
    param_names: tuple[str, ...],
    values_b: Mapping[str, Sequence[float]],
    seeds: list[int],
    *,
    record_v: bool = True,
    record_sources: bool = True,
) -> tuple[jax.Array, jax.Array | None, jax.Array, jax.Array | None, Any, dict[str, Any]] | None:
    """Run a multi-parameter scalar candidate batch in one compiled program.

    Applies all distinct ``param_names`` (each in ``_VMAP_SCALAR_TUNE_PARAMS``) in
    tuple order inside a single ``jax.vmap`` call on either dense Izhikevich models
    or zero-delay placeholder-``W`` ``edge_list`` Izhikevich models
    (``edge_delivery="all_edges"``, ``synaptic_kernel="exponential"``), or inside a
    single ``jax.lax.map`` call on ``LIFNetworkParams`` models (for
    ``_LIF_BATCH_SCALAR_TUNE_PARAMS``). Returns
    ``(time_ms, voltages_b, spikes_b, sources_b, field_b, runtime_report)`` with
    leading batch axis ``B``, or ``None`` when ineligible for batching.
    """
    if not isinstance(record_v, bool):
        raise TypeError(f"record_v must be a bool, got {type(record_v).__name__}")
    if not isinstance(record_sources, bool):
        raise TypeError(f"record_sources must be a bool, got {type(record_sources).__name__}")
    param_names = tuple(param_names)
    if not param_names or len(set(param_names)) != len(param_names):
        return None
    if any(p not in _VMAP_SCALAR_TUNE_PARAMS for p in param_names):
        return None
    if any(p not in values_b for p in param_names):
        return None
    col_lists = [list(values_b[p]) for p in param_names]
    batch_size = len(col_lists[0])
    if batch_size == 0 or any(len(col) != batch_size for col in col_lists):
        return None
    if len(seeds) != batch_size:
        raise ValueError(
            f"seeds length ({len(seeds)}) must match candidate batch size ({batch_size})"
        )
    emitter = self.params.get("emitter")
    if isinstance(emitter, LIFNetworkParams):
        return _simulate_lif_param_dict_candidate_batch_arrays(
            self,
            sim,
            param_names,
            col_lists,
            seeds,
            record_v=record_v,
        )
    if not isinstance(emitter, IzhikevichParams):
        return None
    from .emitters import (
        _edge_delay_steps_numpy,
        _edge_delays_all_zero,
        is_placeholder_dense_W,
    )

    is_placeholder = is_placeholder_dense_W(emitter.W, emitter.n_neurons)
    has_edges = "edge_list" in self.params
    use_edge_list = bool(is_placeholder and has_edges)
    runtime_cfg = sim.resolved_runtime
    if use_edge_list:
        if runtime_cfg.recurrent_backend not in ("auto", "edge_list"):
            return None
    else:
        if is_placeholder or runtime_cfg.recurrent_backend not in ("auto", "dense"):
            return None
    if (
        runtime_cfg.edge_delivery != "all_edges"  # the serial route refuses it on dense; event is ineligible here
        or runtime_cfg.synaptic_kernel != "exponential"
        or (runtime_cfg.hdp_params and "noise_scale" in runtime_cfg.hdp_params)
        or sim.poisson_drive is not None
        or sim.gaussian_drive is not None
        or sim.background_noise is not None
        or sim.ablation is not None
        or sim.silence is not None
        or sim.replace is not None
        or sim.edge_gain is not None
        or sim.source_feedback is not None
        or getattr(runtime_cfg, "enable_homeostasis", False)
        or getattr(runtime_cfg, "enable_hdp", False)
        or _ensemble_member_counts(self) is not None
    ):
        return None
    _decls = getattr(self.cfg, "emitters", None) or []
    update_order = (
        (_decls[0].get("izhikevich_update_order", "default") if _decls else "default")
        or "default"
    )
    if update_order != "default":
        return None
    if not use_edge_list and _n_rule_edges(self) > 0:
        return None
    if "edge_list" in self.params:
        _delay_host = _edge_delay_steps_numpy(self.params["edge_list"])
        if _delay_host is not None and _delay_host.size and int(_delay_host.min()) < 0:
            return None
        if not _edge_delays_all_zero(self.params["edge_list"]):
            return None
    if sim.record_fields and self.params.get("positions") is not None:
        _poses = (
            (getattr(self.cfg, "metadata", None) or {}).get("tensor_pose") or {}
        ).get("poses") or {}
        if any(p.get("plane", "xy") != "xy" for p in _poses.values()):
            return None

    edges: EdgeList | None = None
    if use_edge_list:
        edges = self.params["edge_list"]
        if runtime_cfg.surrogate is not None:
            return None
        if "synaptic_gain" in param_names:
            if edges.weight_storage == "magnitude_times_presynaptic_sign":
                if (
                    edges.mechanism_weight_magnitude_table is None
                    and edges.weight_magnitude is None
                ):
                    return None
            elif edges.weight_storage == "sign_from_receptor":
                if edges.weight_magnitude is None:
                    return None
            elif edges.weight_storage != "per_edge":
                return None
        if "gAMPA" in param_names and edges.weight_storage != "per_edge":
            # Compact gAMPA resolves signed per-edge weights on serial path; batch falls back cleanly.
            return None

    beta = (
        float(runtime_cfg.surrogate.beta)
        if runtime_cfg.surrogate is not None and runtime_cfg.surrogate.method == "sigmoid_beta"
        else None
    )
    compute_dtype = runtime_cfg.compute_dtype
    n_steps = int(sim.n_steps)
    dt_ms = float(sim.dt_ms)
    positions = self.params.get("positions")
    do_fields = bool(sim.record_fields and positions is not None)
    record_sources_kernel = bool(record_sources or do_fields)
    n_contacts = int(self.static.get("n_contacts", 16))
    col_h = self.params.get("column_height_mm")
    col_h_key = None if col_h is None else float(col_h)
    cast_storage = runtime_cfg.jnp_compute_dtype != runtime_cfg.jnp_dtype
    scan_unroll = int(runtime_cfg.scan_unroll)

    _positions_arg = positions if do_fields else None
    _col_h_entry = None if col_h is None else float(col_h)
    _jnp_compute_dtype = runtime_cfg.jnp_compute_dtype
    _storage_dtype = runtime_cfg.jnp_dtype
    _actual_dtype = runtime_cfg.actual_dtype
    _guard_mode = getattr(runtime_cfg, "recompilation_guard", "warning")
    # Per-edge delay_steps must stay concrete inside jax.jit so _edge_max_delay_steps succeeds.
    _has_hetero_delay = (
        use_edge_list
        and edges is not None
        and getattr(edges, "delay_steps", None) is not None
        and getattr(edges, "delay_storage", None) not in ("uniform", "uniform_zero")
    )
    _entry_delay_val = _private_copy(edges.delay_steps) if _has_hetero_delay else None

    def one_candidate(em_in, ed_in, vals_row: jax.Array, seed_u32: jax.Array):
        k = jax.random.PRNGKey(seed_u32)
        if use_edge_list:
            em = em_in
            ed = (
                replace(ed_in, delay_steps=_entry_delay_val)
                if _entry_delay_val is not None
                else ed_in
            )
            for idx, parameter in enumerate(param_names):
                val = vals_row[idx]
                if parameter == "source_scale":
                    em = replace(
                        em, source_scale=jnp.asarray(val, dtype=em.source_scale.dtype)
                    )
                elif parameter == "drive_gain":
                    em = replace(
                        em, drive=em.drive * jnp.asarray(val, dtype=em.drive.dtype)
                    )
                elif parameter == "synaptic_gain":
                    if ed.weight_storage == "magnitude_times_presynaptic_sign":
                        if ed.mechanism_weight_magnitude_table is not None:
                            tbl = ed.mechanism_weight_magnitude_table
                            s = jnp.asarray(val, dtype=tbl.dtype)
                            ed = replace(ed, mechanism_weight_magnitude_table=tbl * s)
                        else:
                            mag = ed.weight_magnitude
                            assert mag is not None
                            s = jnp.asarray(val, dtype=mag.dtype)
                            ed = replace(ed, weight_magnitude=mag * s)
                    elif ed.weight_storage == "sign_from_receptor":
                        mag = ed.weight_magnitude
                        assert mag is not None
                        s = jnp.asarray(val, dtype=mag.dtype)
                        ed = replace(ed, weight_magnitude=mag * s)
                    else:  # per_edge
                        w = ed.weight
                        s = jnp.asarray(val, dtype=w.dtype)
                        ed = replace(ed, weight=w * s)
                else:  # gAMPA (per_edge only; guarded above)
                    w = ed.weight
                    s = jnp.asarray(val, dtype=w.dtype)
                    ed = replace(ed, weight=jnp.where(w > 0, w * s, w))
            noise_sched = _chain_noise_schedule(
                k,
                n_steps,
                em.n_neurons,
                _jnp_compute_dtype,
            )
            return simulate_edge_recurrent_izhikevich(
                em,
                ed,
                n_steps,
                dt_ms,
                k,
                dtype=compute_dtype,
                noise_schedule=noise_sched,
                record_v=record_v,
                record_sources=record_sources_kernel,
                unroll=scan_unroll,
            )[:3]

        em = em_in
        for idx, parameter in enumerate(param_names):
            val = vals_row[idx]
            if parameter == "source_scale":
                em = replace(em, source_scale=jnp.asarray(val, dtype=em.source_scale.dtype))
            elif parameter == "drive_gain":
                em = replace(em, drive=em.drive * jnp.asarray(val, dtype=em.drive.dtype))
            elif parameter == "synaptic_gain":
                em = replace(em, W=em.W * jnp.asarray(val, dtype=em.v0.dtype))
            else:  # gAMPA
                w = em.W
                s = jnp.asarray(val, dtype=w.dtype)
                em = replace(em, W=jnp.where(w > 0, w * s, w))
        return simulate_eig_izhikevich(
            em,
            n_steps,
            dt_ms,
            k,
            dtype=compute_dtype,
            surrogate_beta=beta,
        )

    def batched_candidates(em_in, ed_in, pos_in, vals_arr: jax.Array, seed_arr: jax.Array):
        v_b, spk_b, src_b = jax.vmap(
            lambda vr, su: one_candidate(em_in, ed_in, vr, su),
            in_axes=(0, 0),
        )(vals_arr, seed_arr)
        field_out_b = None
        if do_fields:
            field_out_b = jax.vmap(
                lambda src_i: project_laminar_sources(
                    sources=src_i,
                    positions=pos_in,
                    n_contacts=n_contacts,
                    dtype=compute_dtype,
                    column_height_mm=_col_h_entry,
                )
            )(src_b)
            if _actual_dtype == "bfloat16":
                field_out_b = replace(
                    field_out_b,
                    source_proxy=field_out_b.source_proxy.astype(_storage_dtype),
                    phi_e_proxy=field_out_b.phi_e_proxy.astype(_storage_dtype),
                    csd_proxy=field_out_b.csd_proxy.astype(_storage_dtype),
                    lfp_proxy=field_out_b.lfp_proxy.astype(_storage_dtype),
                )
        v_out = (
            (v_b.astype(_storage_dtype) if cast_storage else v_b)
            if (record_v and v_b is not None)
            else None
        )
        src_out = (
            (src_b.astype(_storage_dtype) if cast_storage else src_b)
            if (record_sources and src_b is not None)
            else None
        )
        return v_out, spk_b, src_out, field_out_b

    if any(isinstance(v, (bool, _np_host.bool_)) for col in col_lists for v in col):
        return None
    _val_np_dtype = (
        _np_host.float64 if _jnp_compute_dtype == jnp.float64 else _np_host.float32
    )
    vals_np = _np_host.stack(
        [_np_host.asarray(col, dtype=_val_np_dtype) for col in col_lists],
        axis=1,
    )
    if not bool(_np_host.all(_np_host.isfinite(vals_np))):
        return None
    vals = jnp.asarray(vals_np, dtype=_jnp_compute_dtype)
    seed_arr = _validate_candidate_batch_seeds(seeds)
    if not hasattr(self, "_compiled_cache"):
        object.__setattr__(self, "_compiled_cache", _CompiledCache())
    cache_key = (
        "simulate_param_dict_candidate_batch",
        "edge_list" if use_edge_list else "dense",
        batch_size,
        n_steps,
        dt_ms,
        param_names,
        _actual_dtype,
        runtime_cfg.selected_backend,
        beta,
        do_fields,
        n_contacts if do_fields else 0,
        col_h_key if do_fields else None,
        record_v,
        record_sources,
        scan_unroll if use_edge_list else 1,
        _pytree_structural_sig(edges) if use_edge_list else None,
    )
    shared_key = cache_key + (
        ("cast_storage", cast_storage),
        ("jnp_dtype", str(_storage_dtype)),
        ("jnp_compute_dtype", str(_jnp_compute_dtype)),
        ("emitter_sig", _pytree_structural_sig(emitter)),
        ("positions_sig", _pytree_structural_sig(_positions_arg)),
        (
            "hetero_delay_fp",
            _tree_fingerprint(_entry_delay_val) if _entry_delay_val is not None else None,
        ),
    )
    with _device_scope(runtime_cfg.selected_backend):
        if shared_key not in _SHARED_COMPILED_CACHE:
            import time
            from .validation import make_recompilation_guard

            guarded = make_recompilation_guard(
                batched_candidates,
                name="simulate_param_dict_candidate_batch",
                recompilation_guard=_guard_mode,
                B=batch_size,
                Z=n_contacts if do_fields else 0,
                C=int(emitter.n_neurons),
                T=n_steps,
                cache_key=shared_key,
            )
            shared_fn = jax.jit(guarded)
            _SHARED_COMPILED_CACHE[shared_key] = shared_fn
            self._compiled_cache[cache_key] = (
                lambda v, s, _em=emitter, _ed=edges, _pos=_positions_arg, _fn=shared_fn: _fn(
                    _em, _ed, _pos, v, s
                )
            )
            t0 = time.perf_counter()
            voltages_b, spikes_b, sources_b, field_b = shared_fn(
                emitter, edges, _positions_arg, vals, seed_arr
            )
            t1 = time.perf_counter()
            if not hasattr(self, "_warmup_times"):
                object.__setattr__(self, "_warmup_times", [])
            self._warmup_times.append(t1 - t0)
        else:
            shared_fn = _SHARED_COMPILED_CACHE[shared_key]
            if cache_key not in self._compiled_cache:
                self._compiled_cache[cache_key] = (
                    lambda v, s, _em=emitter, _ed=edges, _pos=_positions_arg, _fn=shared_fn: _fn(
                        _em, _ed, _pos, v, s
                    )
                )
            voltages_b, spikes_b, sources_b, field_b = shared_fn(
                emitter, edges, _positions_arg, vals, seed_arr
            )

    time_ms = jnp.arange(n_steps, dtype=runtime_cfg.jnp_compute_dtype) * jnp.asarray(
        dt_ms, dtype=runtime_cfg.jnp_compute_dtype
    )
    runtime_cfg_eff = replace(runtime_cfg, recurrent_backend="edge_list") if use_edge_list else runtime_cfg
    runtime_report = runtime_cfg_eff.runtime_report(effective_jit=True)
    return time_ms, voltages_b, spikes_b, sources_b, field_b, runtime_report


def _simulate_scalar_candidate_batch_arrays(
    self: "Model",
    sim: Simulation,
    parameter: str,
    candidates: list[float],
    seeds: list[int],
    *,
    record_v: bool = True,
    record_sources: bool = True,
) -> tuple[jax.Array, jax.Array | None, jax.Array, jax.Array | None, Any, dict[str, Any]] | None:
    """Run a scalar black-box candidate sweep in one compiled jax.vmap call.

    Supports both dense Izhikevich models and zero-delay placeholder-``W``
    ``edge_list`` Izhikevich models (``edge_delivery="all_edges"``,
    ``synaptic_kernel="exponential"``). Returns
    ``(time_ms, voltages_b, spikes_b, sources_b, field_b, runtime_report)``
    with batched leading axis ``B = len(candidates)`` and storage-dtype casting,
    PRNG key construction, and optional laminar field projection fused inside the
    compiled executable. When ``record_v=False`` or ``record_sources=False``, the
    corresponding returned array is ``None`` (sources are still computed internally
    when ``sim.record_fields`` requires laminar projection). Returns ``None`` when
    the route is ineligible for vmap.
    """
    if not isinstance(record_v, bool):
        raise TypeError(f"record_v must be a bool, got {type(record_v).__name__}")
    if not isinstance(record_sources, bool):
        raise TypeError(f"record_sources must be a bool, got {type(record_sources).__name__}")
    if parameter not in _VMAP_SCALAR_TUNE_PARAMS or not candidates:
        return None
    return _simulate_param_dict_candidate_batch_arrays(
        self,
        sim,
        (parameter,),
        {parameter: candidates},
        seeds,
        record_v=record_v,
        record_sources=record_sources,
    )


def _simulate_scalar_candidate_batch(
    self: "Model",
    sim: Simulation,
    parameter: str,
    candidates: list[float],
    seeds: list[int],
) -> list[Signals] | None:
    """Evaluate a scalar black-box candidate sweep in one compiled jax.vmap call.

    Returns ``None`` when the model, parameter, or simulation uses an ineligible
    route (delayed/event/receptor edge_list, non-placeholder dense edge_list,
    non-Izhikevich emitter, drives, ablations, HDP/homeostasis, or ensemble
    streams), so ``Model.tune`` falls back cleanly to serial.
    """
    packed = _simulate_scalar_candidate_batch_arrays(self, sim, parameter, candidates, seeds)
    if packed is None:
        return None
    time_ms, voltages_b, spikes_b, sources_b, field_b, runtime_report = packed
    dt_ms = float(sim.dt_ms)
    n_steps = int(sim.n_steps)
    base_metadata = {
        "batch_candidate_mode": runtime_report.get("candidate_batch_mode", "jax_vmap"),
        "duration_ms": float(sim.duration_ms),
        "dt_ms": dt_ms,
        "n_steps": n_steps,
        "record_sources": bool(sim.record_sources),
        "record_fields": bool(sim.record_fields),
        "runtime": runtime_report,
    }
    record_sources = bool(sim.record_sources)
    out: list[Signals] = []
    for idx in range(len(candidates)):
        field_i = None
        if field_b is not None:
            field_i = replace(
                field_b,
                source_proxy=field_b.source_proxy[idx],
                phi_e_proxy=field_b.phi_e_proxy[idx],
                csd_proxy=field_b.csd_proxy[idx],
                lfp_proxy=field_b.lfp_proxy[idx],
                kernel=field_b.kernel[idx],
                contact_depths=field_b.contact_depths[idx],
                diagnostics={},  # traced batch path omits host-side diagnostics dict
            )
        out.append(
            Signals(
                time_ms=time_ms,
                V_m=voltages_b[idx],
                spikes=spikes_b[idx],
                sources=sources_b[idx] if (record_sources and sources_b is not None) else None,
                field=field_i,
                metadata=dict(base_metadata),
            )
        )
    return out
