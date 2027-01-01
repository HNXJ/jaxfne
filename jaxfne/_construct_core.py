"""``construct()``/``simulate()``/``compute_fields()`` hub: builds a ``Model``
from a ``Configuration``, resolves homeostasis/HDP metadata, and applies
canonical biophysics.

Split out of ``jaxfne/_construct.py`` (Phase 2 defragmentation, 2026-07-20,
part of the 0.4.8-0.4.48 roadmap's Defragmentation wave 1). ``jaxfne/_construct.py``
re-exports every symbol here for backward compatibility. Depends on
``_construct_connectivity`` and ``_construct_population`` (one direction only
-- neither of those depends back on this module), which is what keeps this
split acyclic.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Mapping, Optional

import jax
import jax.numpy as jnp

from .emitters import (
    EdgeList,
    EIGNetwork,
    is_placeholder_dense_W,
    make_edge_list_from_dense,
    make_eig_network,
    resolve_receptor_index,
)
from .emitters_adex import AdExParams
from .emitters_adex2comp import AdEx2CompParams
from .emitters_hh import HHParams
from .emitters_homeostatic_ei import (
    ACTIVATION_RULES,
    CONDUCTANCE_RULES,
    HOMEOSTASIS_RULES,
    HomeostaticEIParams,
)
from .fields import FieldOutput
from .io import config_hash
from ._config import (
    RUNTIME_METADATA_KEYS,
    Configuration,
    _check_cell_type_fractions,
    _check_field_kwargs,
    _check_probe_kwargs,
    check_emitter_conflict,
    check_n_contacts,
    edge_seed_from_metadata,
    poisson_signature,
)
from ._runtime_config import (
    RuntimeConfig,
    _require_backend_available,
    is_finite_real_scalar,
    is_real_scalar,
)
from ._signals import Simulation, Signals, LaminarSourceGeometry
from ._model import Model
from ._construct_connectivity import (
    _all_connection_rules_declare_resolvable_mechanism,
    _compile_connection_rules,
    _compile_mechanism_aware_connection_rules,
    _concat_edge_lists,
    _mark_connections_compiled,
    _empty_edge_list,
)
from ._construct_population import (
    _DENSE_CONNECTIVITY_WARN_N,
    _apply_baseline_drive,
    _apply_cell_params,
    _apply_default_u0,
    _declared_cell_types,
    _neuron_population_from_config,
)
from ._construct_extras import operator_status
from ._construct_adex import construct_adex_model
from ._construct_hh import construct_hh_model


def _runtime_config_from_metadata(metadata: Mapping[str, Any]) -> RuntimeConfig:
    """Build a :class:`RuntimeConfig` from ``Configuration.runtime(...)`` metadata.

    ``Configuration.runtime(**kwargs)`` stores its keys in ``cfg.metadata`` rather
    than compiling a runtime object. This maps the runtime-relevant keys back onto
    a ``RuntimeConfig`` so that ``.runtime(dtype=..., recurrent_backend=..., jit=...)``
    set on a Configuration is actually honored by the high-level ``simulate`` path.
    Only non-None known keys are applied, so a config without explicit runtime
    knobs yields the default RuntimeConfig (float32, dense, eager); unchanged
    behavior. ``dtype="float64"`` raises unless JAX x64 is enabled before array
    construction (see ``RuntimeConfig.actual_dtype``).
    """
    kw: dict[str, Any] = {}
    for k in RUNTIME_METADATA_KEYS:
        v = metadata.get(k)
        if v is not None:
            kw[k] = v
    return RuntimeConfig(**kw)


def _require_metadata_backend_available(metadata: Mapping[str, Any]) -> None:
    """Fail fast when ``Configuration.runtime(backend=...)`` names an absent gpu/tpu.

    Mirrors :attr:`RuntimeConfig.selected_backend` (``device_type`` aliases
    ``backend``). The adex route is not covered here: it refuses every
    non-default backend by name itself, so its ``ValueError`` keeps priority.
    """
    _require_backend_available(
        metadata.get("device_type") or metadata.get("backend") or "auto"
    )


def simulate(
    model: Model,
    sim: Optional[Simulation] = None,
    paradigm: Optional[Any] = None,
    *,
    continuation: Any = None,
    return_state: bool = False,
    **kwargs: Any,
) -> "Signals | tuple[Signals, Any]":
    """Run a simulation with the given model.

    Allows passing either an explicit :class:`Simulation` object, or passing
    simulation parameters (such as ``duration_ms``, ``dt_ms``, ``seed``,
    ``record_sources``, ``record_fields``, ``runtime``, ``dtype``) as direct
    keyword arguments.

    When no explicit ``runtime``/``Simulation`` is given, the runtime declared on
    the model's :class:`Configuration` via ``.runtime(...)`` (``dtype``,
    ``recurrent_backend``, ``jit``, ``backend``, ``synaptic_kernel``) is
    inherited, so ``cfg.runtime(dtype="float64")`` / ``recurrent_backend="edge_list"``
    actually take effect. A ``dtype=`` keyword overrides the inherited dtype.
    The Configuration ``seed`` is inherited too, except on ``adex``, ``adex2comp``
    and ``hh``, where it sets the edges at construction and the run takes none.
    """
    if sim is None:
        cfg_meta = getattr(getattr(model, "cfg", None), "metadata", None) or {}
        if kwargs.get("runtime") is None:
            kwargs.pop("runtime", None)
            override_dtype = kwargs.pop("dtype", None)
            runtime_cfg = _runtime_config_from_metadata(cfg_meta)
            if override_dtype is not None:
                runtime_cfg = replace(runtime_cfg, dtype=str(override_dtype), dtype_primary=None)
            kwargs["runtime"] = runtime_cfg
            # These routes refuse a run seed (adex2comp takes one with a plasticity runtime= only).
            no_run_seed = isinstance(
                model.params["emitter"], (AdExParams, AdEx2CompParams, HHParams))
            if "seed" not in kwargs and cfg_meta.get("seed") is not None and not no_run_seed:
                kwargs["seed"] = cfg_meta["seed"]
        elif "dtype" in kwargs:
            raise ValueError(
                "Specify dtype via runtime=RuntimeConfig(dtype=...), not both runtime= and dtype=."
            )
        else:
            if "seed" not in kwargs and kwargs["runtime"].seed != 0:
                kwargs["seed"] = kwargs["runtime"].seed
        # Inherit the tensor/Configuration-declared duration and dt when omitted.
        if "duration_ms" not in kwargs and cfg_meta.get("duration_ms") is not None:
            kwargs["duration_ms"] = cfg_meta["duration_ms"]
        if "dt_ms" not in kwargs and cfg_meta.get("dt_ms") is not None:
            kwargs["dt_ms"] = cfg_meta["dt_ms"]
        sim = Simulation(**kwargs)
    elif kwargs:
        raise ValueError(
            "Cannot specify both a Simulation object and individual simulation parameters as keyword arguments."
        )
    return model.simulate(
        sim,
        paradigm=paradigm,
        continuation=continuation,
        return_state=return_state,
    )


def compute_fields(model: "Model", signals: "Signals") -> "FieldOutput":
    """Canonical field-stage entry point: ``fields = jtfne.compute_fields(model, signals)``.

    This is a thin accessor, not a new computation -- ``simulate()`` already
    builds ``signals.field`` internally (via :func:`project_laminar_sources`)
    whenever the Simulation records fields (``record_fields=True``, the
    default); declared probe modes do not gate it. ``compute_fields``
    validates presence and returns that existing :class:`FieldOutput` rather
    than fabricating one; it raises if no field was computed, instead of
    silently returning ``None`` or synthesizing a placeholder.

    ``model`` must be the model that produced ``signals``: signals whose
    ``metadata["config_hash"]`` differs from ``model``'s configuration hash
    are refused.
    """
    produced_by = (signals.metadata or {}).get("config_hash")
    if produced_by is not None and produced_by != config_hash(model.cfg):
        raise ValueError(
            "compute_fields(): signals were produced by a different model "
            f"(config_hash {produced_by} != {config_hash(model.cfg)})."
        )
    if signals.field is None:
        raise ValueError(
            "signals.field is None -- the Simulation ran with record_fields=False. "
            "compute_fields() is a thin accessor over the field already "
            "computed inside simulate(); it does not synthesize a new one."
        )
    return signals.field


def _canonical_biophysics_depth_gating(emitter, positions):
    """Shared gating precondition for the two canonical-column laminar effects
    (deep-E grading and PV<->E strengthening): both require cell-type labels,
    layer labels, and a non-degenerate depth (Z) axis.

    Returns ``None`` if the precondition fails (caller should no-op), else
    ``(lab, Z, zd, isE, n)`` -- the shared label/depth arrays both effects read.
    """
    import numpy as _np

    cts = emitter.labels
    if cts is None or emitter.layer_labels is None:
        return None
    n = int(emitter.v0.shape[0])
    lab = _np.asarray([str(x) for x in cts])
    Z = _np.asarray(positions)[:, 2]
    if Z.shape[0] != n or float(_np.ptp(Z)) == 0.0:
        return None
    zd = (Z - Z.min()) / (float(_np.ptp(Z)) + 1e-9)
    isE = lab == "E"
    return lab, Z, zd, isE, n


def _apply_canonical_dynamics_init(emitter, positions, cfg):
    """DYNAMICS-INIT half of canonical biophysics: random ``v0`` + deep-E grading.

    * **Random ``v0``** ~ Uniform(-70, 0) mV per neuron; ALWAYS applied (keyed off
      ``cfg.metadata["seed"]``). Identical initial potentials cause a synchronized
      t=0 onset volley (raster banding); randomizing removes that onset-response
      synchrony bias. Disable with ``cfg.runtime(random_v0=False)``.
    * **Deep-E "larger" grading** (laminar columns only, gated on
      ``cfg.metadata["canonical_biophysics"]``): excitatory neurons get a depth
      gradient: ``source_scale`` 1.0->1.8 (bigger dipole), ``a`` 0.020->0.015
      (slower recovery), ``d`` 8->10 (wider/stronger).

    Touches only the emitter (v0/a/d/source_scale) -- never edge_list. Returns
    the (possibly replaced) ``emitter``. Proxy/scaffold truth status unchanged.
    """
    import numpy as _np

    jdtype = emitter.v0.dtype
    n = int(emitter.v0.shape[0])
    seed = int(cfg.metadata.get("seed", 0) or 0)

    if cfg.metadata.get("random_v0", True):
        vkey = jax.random.PRNGKey((seed * 1_000_003 + 11) % (2**31 - 1))
        v0 = jax.random.uniform(vkey, (n,), dtype=jdtype, minval=-70.0, maxval=0.0)
        emitter = replace(emitter, v0=v0)

    if not cfg.metadata.get("canonical_biophysics", False):
        return emitter

    gating = _canonical_biophysics_depth_gating(emitter, positions)
    if gating is None:
        return emitter
    _lab, _Z, zd, isE, _n = gating

    if isE.any():
        a = _np.asarray(emitter.a, dtype=float).copy()
        d = _np.asarray(emitter.d, dtype=float).copy()
        ss = _np.asarray(emitter.source_scale)
        ss = (_np.full(n, float(ss)) if ss.ndim == 0 else _np.asarray(ss, dtype=float)).copy()
        a[isE] = 0.020 - 0.005 * zd[isE]
        d[isE] = 8.0 + 2.0 * zd[isE]
        ss[isE] = 1.0 + 0.8 * zd[isE]
        emitter = replace(
            emitter,
            a=jnp.asarray(a, dtype=jdtype),
            d=jnp.asarray(d, dtype=jdtype),
            source_scale=jnp.asarray(ss, dtype=jdtype),
        )

    return emitter


def _apply_canonical_edge_strengthening(emitter, positions, edge_list, cfg):
    """GRAPH-EDIT half of canonical biophysics: PV<->E local connectivity x3
    (laminar columns only, gated on ``cfg.metadata["canonical_biophysics"]``).

    The fast feedback-inhibition (PING) loop is strengthened, distance-gated by
    laminar depth. Reads ``emitter.labels``/``positions`` (post deep-E grading or
    not -- labels/positions are unaffected by dynamics-init) but touches only
    ``edge_list.weight`` -- never the emitter. Returns the (possibly replaced)
    ``edge_list``. Proxy/scaffold truth status unchanged.
    """
    import numpy as _np

    if not cfg.metadata.get("canonical_biophysics", False):
        return edge_list

    gating = _canonical_biophysics_depth_gating(emitter, positions)
    if gating is None:
        return edge_list
    lab, Z, _zd, _isE, _n = gating
    jdtype = emitter.v0.dtype

    pre = _np.asarray(edge_list.pre)
    post = _np.asarray(edge_list.post)
    pc = lab[pre]
    qc = lab[post]
    pv_e = ((pc == "PV") & (qc == "E")) | ((pc == "E") & (qc == "PV"))
    if pv_e.any():
        w = _np.asarray(edge_list.weight, dtype=float).copy()
        # The 0.15 width is in relative depth. Layered z is mm since P-066, so divide by the
        # height; uniform_3d z was already mm before P-066 and keeps its pre-change units.
        Zg = Z
        if not all(str(x) == "uniform_3d" for x in emitter.layer_labels):
            Zg = Z / float(cfg.metadata.get("column_height_mm", 1.60))
        gate = _np.exp(-((_np.abs(Zg[pre] - Zg[post]) / 0.15) ** 2))
        w[pv_e] = w[pv_e] * (1.0 + 2.0 * gate[pv_e])
        edge_list = replace(edge_list, weight=jnp.asarray(w, dtype=jdtype))

    return edge_list


def _apply_canonical_biophysics(emitter, positions, edge_list, cfg):
    """Apply canonical cortical-column biophysics at construct time.

    Backward-compatible wrapper: dispatches to the DYNAMICS-INIT half
    (:func:`_apply_canonical_dynamics_init` -- random v0 + deep-E grading) and
    the GRAPH-EDIT half (:func:`_apply_canonical_edge_strengthening` -- PV<->E
    local strengthening) in sequence, in this order because the edge-strengthening
    gate reads ``emitter.labels`` (unaffected by dynamics-init) but not any
    dynamics-init output, so ordering does not change the result. Split out
    2026-07-24 so a future ``tensor_to_graph()`` can call the graph-edit half
    alone without touching emitter dynamics state. Returns ``(emitter,
    edge_list)``, identical to the pre-split behavior. Proxy/scaffold truth
    status unchanged.
    """
    emitter = _apply_canonical_dynamics_init(emitter, positions, cfg)
    edge_list = _apply_canonical_edge_strengthening(emitter, positions, edge_list, cfg)
    return emitter, edge_list


def _np_isscalar_param(v: Any) -> bool:
    """True if a homeostasis param is a JSON-safe scalar (not a per-neuron array)."""
    return isinstance(v, (int, float, bool, str)) or v is None


def _metadata_param_value(v: Any) -> Any:
    """JSON-safe scalar or compact array marker for public metadata."""
    return v if _np_isscalar_param(v) else "node_level_array"


def _public_hdp_param_groups(hp_meta: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Partition ``hdp_params`` for public evidence (H-state | dynamics | Θ)."""
    from jaxfne.public_surface import INTERNAL_HDP_RULE_IDS, classify_hdp_params

    grouped = classify_hdp_params(hp_meta)
    public: dict[str, dict[str, Any]] = {}
    for group_name in ("h_state", "h_dynamics", "theta_adaptation"):
        block: dict[str, Any] = {}
        for key, value in grouped[group_name].items():
            if key == "hdp_rule" and value in INTERNAL_HDP_RULE_IDS:
                continue
            block[key] = _metadata_param_value(value)
        if block:
            public[group_name] = block
    if grouped["unclassified"]:
        public["unclassified"] = {
            k: _metadata_param_value(v) for k, v in grouped["unclassified"].items()
        }
    return public


def _simulate_homeostasis_metadata(
    runtime_cfg: "RuntimeConfig", diag: "dict[str, Any] | None"
) -> dict[str, Any]:
    """``Model.simulate()`` helper: the homeostasis metadata sub-block.

    Called only when ``runtime_cfg.enable_homeostasis`` is True. Framing: a
    minimal homeostatic resource/adaptation controller (intrinsic
    excitability bias + optional homeostatic synaptic scaling) -- a
    COMPUTATIONAL method, NOT a biological mechanism. Mechanism support
    requires nulls/ablations/repeated seeds and empirical comparison;
    objective success alone does not imply it.
    """
    _hp_meta = dict(runtime_cfg.homeostasis_params or {})
    _plastic_on = float(_hp_meta.get("eta", 0.0) or 0.0) != 0.0
    homeo_meta: dict[str, Any] = {
        "enabled": True,
        "params": {k: _metadata_param_value(v) for k, v in _hp_meta.items()},
        "method": "minimal_homeostatic_resource_adaptation_controller",
        "claim_status": "computational_control_proxy_not_biological_mechanism",
        "synaptic_plasticity_enabled": bool(_plastic_on),
        "biological_learning_claim": False,
        "mechanism_claim_status": "not_claimed",
        "diagnostics_passthrough": "Signals.metadata['homeostasis'] summary; "
        "full per-step g_bias/r_trace (and, when "
        "synaptic_plasticity_enabled, w_final/w_trace) via "
        "Model.last_homeostasis_diagnostics()",
    }
    if diag is not None:
        g = diag["g_bias"]
        r = diag["r_trace"]
        homeo_meta["g_bias_summary"] = {
            "min": float(jnp.min(g)),
            "max": float(jnp.max(g)),
            "mean": float(jnp.mean(g)),
            "shape": list(g.shape),
        }
        homeo_meta["r_trace_summary"] = {
            "min": float(jnp.min(r)),
            "max": float(jnp.max(r)),
            "mean": float(jnp.mean(r)),
            "shape": list(r.shape),
        }
        if "w_final" in diag:
            wf = diag["w_final"]
            homeo_meta["w_final_summary"] = {
                "min": float(jnp.min(wf)),
                "max": float(jnp.max(wf)),
                "mean": float(jnp.mean(wf)),
                "shape": list(wf.shape),
            }
    return homeo_meta


def _simulate_hdp_metadata(
    runtime_cfg: "RuntimeConfig", diag: "dict[str, Any] | None"
) -> dict[str, Any]:
    """``Model.simulate()`` helper: the HDP metadata sub-block.

    Called only when ``runtime_cfg.enable_hdp`` is True. Framing: a
    finite-dimensional per-neuron RBS plasticity controller (``h_state`` API) -- a
    COMPUTATIONAL method, NOT a biological mechanism, matching the
    homeostasis controller's claim discipline.
    """
    _hp_meta = dict(runtime_cfg.hdp_params or {})
    param_groups = _public_hdp_param_groups(_hp_meta)
    hdp_meta: dict[str, Any] = {
        "enabled": True,
        "param_groups": param_groups,
        "params": {k: v for group in param_groups.values() for k, v in group.items()},
        "formulation": {
            "h_state_is_latent_representation": True,
            "hdp_is_adaptive_dynamics_family": True,
            "theta_are_adaptive_coordinates": True,
            "theta_distinct_from_synaptic_storage_W": True,
        },
        "method": "homeostasis_dependent_plasticity_master_state_controller",
        "family": "hdp",  # migrated terminology: Hidden-state Dependent Plasticity
        "claim_status": "computational_control_proxy_not_biological_mechanism",
        "biological_learning_claim": False,
        "mechanism_claim_status": "not_claimed",
        "diagnostics_passthrough": "Signals.metadata['hdp'] summary; full "
        "per-step H_trace/w_trace via "
        "Model.last_hdp_diagnostics()",
    }
    h_state_dim = int(_hp_meta.get("h_state_dim", 1))
    readout = _hp_meta.get("h_state_readout")
    coupling = _hp_meta.get("h_state_coupling")
    h_state_locality = _hp_meta.get("h_state_locality")
    from ._hdp_adaptive import resolve_h_state_locality

    try:
        resolved_locality = resolve_h_state_locality(_hp_meta)
    except ValueError:
        resolved_locality = "node"
    if h_state_locality is None:
        h_state_locality = resolved_locality
    elif h_state_locality == "per_neuron":
        h_state_locality = "node"
    hdp_meta["h_state"] = {
        "h_state_dim": h_state_dim,
        "h_state_locality": h_state_locality,
        "readout": {
            "kind": "linear",
            "shape": [h_state_dim],
            "configured": readout is not None,
        },
        "coupling": {
            "enabled": coupling is not None,
            "shape": [h_state_dim, h_state_dim],
        },
    }
    if diag is not None:
        H = diag["H_trace"]
        wf = diag["w_final"]
        hdp_meta["H_trace_summary"] = {
            "min": float(jnp.min(H)),
            "max": float(jnp.max(H)),
            "mean": float(jnp.mean(H)),
            "std": float(jnp.std(H)),
            "shape": list(H.shape),
        }
        hdp_meta["w_final_summary"] = {
            "min": float(jnp.min(wf)),
            "max": float(jnp.max(wf)),
            "mean": float(jnp.mean(wf)),
            "shape": list(wf.shape),
        }
    return hdp_meta


def _resolve_homeostasis_k_gain(hp: Mapping[str, Any], emitter) -> Any:
    """Resolve the homeostatic ``k_gain`` to a scalar or per-neuron array.

    If ``homeostasis_params["k_gain_size_scaled"]`` is true, return a per-neuron
    array ``k_gain_base / size`` where size is the emitter ``source_scale`` (so
    larger/deep-E neurons are taxed less aggressively, per the canonical
    size-aware homeostasis). Otherwise return the scalar base ``k_gain``.
    A directly-supplied array ``k_gain`` is passed through unchanged.
    """
    base = hp.get("k_gain", 1.0)
    if not hp.get("k_gain_size_scaled", False):
        return base
    import numpy as _np

    n = int(emitter.v0.shape[0])
    ss = _np.asarray(emitter.source_scale)
    ss = _np.full(n, float(ss)) if ss.ndim == 0 else _np.asarray(ss, dtype=float)
    return jnp.asarray(float(base) / _np.clip(ss, 1e-3, None), dtype=emitter.v0.dtype)


def _homeostasis_params_cache_fingerprint(hp: Mapping[str, Any]) -> tuple:
    """Build a hashable fingerprint of ``homeostasis_params`` for a JIT
    cache key, so a reused ``Model`` that varies any homeostasis parameter
    (``r_star``, ``k_gain``, ``eta``, ...) at identical shapes never replays a
    stale compiled closure built for different parameter values. Scalars are
    keyed with their type (NaN with a fixed token); array-valued params (e.g. a
    directly-supplied per-neuron ``k_gain``) are reduced to (shape, dtype,
    content-hash) since arrays aren't hashable.
    """
    import numpy as _np

    items: list[tuple] = []
    for k in sorted(hp.keys()):
        v = hp[k]
        if isinstance(v, float) and v != v:
            items.append((k, ("float", "nan")))  # NaN never equals itself; keep the key equal to itself
        elif isinstance(v, (bool, int, float, str)) or v is None:
            items.append((k, (type(v).__name__, v)))  # typed: 1, True and 1.0 are different keys
        elif isinstance(v, Mapping):
            items.append((k, _homeostasis_params_cache_fingerprint(v)))
        else:
            arr = _np.asarray(v)
            items.append((k, "array", arr.shape, str(arr.dtype), hash(arr.tobytes())))
    return tuple(items)


_SUPPORTED_EMITTER_FAMILIES = frozenset({"izhikevich", "homeostatic_ei", "adex", "adex2comp", "hh", "jansen_rit"})


def _construct_validate_config(cfg: "Configuration") -> None:
    """``construct()`` stage: validate config + fail loudly on unsupported emitter family."""
    issues = cfg.validate()["issues"]
    if cfg.emitters and cfg.emitters[0].get("family") in ("adex", "adex2comp", "hh", "jansen_rit"):
        # The adex, adex2comp, hh, and jansen_rit routes refuse field() and probe() at construct, so the generic
        # requirement that one be declared does not apply to them.
        issues = [i for i in issues if i not in ("no_field_declared", "no_probes_declared")]
    if issues:
        raise ValueError(f"Invalid jaxfne configuration: {issues}")
    # Fail loudly on explicitly declared unsupported emitter families. The
    # construct/simulate path only implements the Izhikevich kernel; any other
    # explicitly named family (e.g. "lif", "glif") must raise rather than
    # silently running Izhikevich. A config that omits "family" (or sets it to
    # None) uses the documented default Izhikevich kernel by design.
    for _emitter in cfg.emitters:
        _family = _emitter.get("family")
        if _family is not None and _family not in _SUPPORTED_EMITTER_FAMILIES:
            _supported = ", ".join(sorted(_SUPPORTED_EMITTER_FAMILIES))
            raise ValueError(
                f"Unsupported emitter family {_family!r} for construct/simulate. "
                f"Supported families: {_supported}. "
                "An explicitly declared unsupported family does not silently "
                "fall back to another emitter."
            )
    # Only emitters[0] is built; covers configs assembled without Configuration.emitter().
    for _later in cfg.emitters[1:]:
        check_emitter_conflict(cfg.emitters[0], _later)
    for _later in cfg.networks[1:]:
        if _later != cfg.networks[0]:
            raise ValueError(
                f"network({_later!r}) is not realized: construct builds the first network "
                f"{cfg.networks[0]!r} only"
            )
    # network(cell_types=) stores its map unchecked; both routes read it.
    if cfg.networks and cfg.networks[0].get("cell_types") is not None:
        _check_cell_type_fractions(cfg.networks[0]["cell_types"])
    # field()/probe() check their keys; a configuration built directly skips them.
    for _field in cfg.fields:
        _check_field_kwargs(_field)
    for _probe in cfg.probes:
        _check_probe_kwargs(_probe)
    if cfg.metadata.get("vmap") not in (None, False):
        raise ValueError(
            f"runtime(vmap={cfg.metadata['vmap']!r}) is not realized: the configuration's runtime "
            "serves simulate(model), which runs one trial, and simulate_batch takes its runtime "
            "from the Simulation. Use Simulation(runtime=RuntimeConfig(vmap=...)) with simulate_batch."
        )
    declared_areas = cfg.metadata.get("areas")
    realized_areas = list(cfg.metadata.get("column_names", []))
    if declared_areas is not None and sorted(declared_areas) != sorted(realized_areas):
        raise ValueError(
            f"areas({list(declared_areas)!r}) is not realized: construct builds the areas declared "
            f"with column()/population(), {realized_areas!r}"
        )


def _construct_build_network(
    cfg: "Configuration", net: Mapping[str, Any], dtype_name_cfg: str
) -> "tuple[EIGNetwork, jax.Array, dict[str, Any] | None, int, EdgeList | None]":
    """``construct()`` stage: build the EIGNetwork (suite2-style or plain) ->
    ``(network, positions, geometry_meta, n, prebuilt_edges)``."""
    n = int(net.get("n", 100))
    _prebuilt_edges = None
    _p_meta = (cfg.metadata.get("connectivity") or {}).get("p_connect")
    _p_declared = (("connectivity", _p_meta), ("network", net.get("p_connect")))
    for _src, _p in _p_declared:
        # A value outside [0, 1] builds dense connectivity on either route.
        if _p is not None and (not is_real_scalar(_p) or not 0.0 <= _p <= 1.0):
            raise ValueError(f"{_src}(p_connect={_p!r}) is not realized: it takes a probability in [0, 1]")
    if (
        cfg.metadata.get("columns")
        or cfg.metadata.get("layer_cell_types")
        or cfg.metadata.get("uniform_3d")
    ):
        # This route reads connectivity(p_connect=) and the layers of column()/layer_fractions().
        if net.get("p_connect") is not None and float(net["p_connect"]) != float(1.0 if _p_meta is None else _p_meta):
            raise ValueError(
                f"network(p_connect={net['p_connect']!r}) is not realized on this construction route: "
                f"it reads connectivity(p_connect=...), here {_p_meta!r}"
            )
        if net.get("layers") and net.get("kind") != "multi_column":
            raise ValueError(
                f"network(layers={net['layers']!r}) is not realized on this construction route: "
                "layers come from column()"
            )
        params, positions, geometry_meta, _prebuilt_edges = _neuron_population_from_config(
            cfg, dtype=dtype_name_cfg
        )
        network = EIGNetwork(
            params=params,
            positions=positions,
            metadata={
                "emitter_family": "izhikevich",
                "source_calibration_status": params.source_calibration_status,
                "position_units": geometry_meta.get("position_units", "mm_declared_metadata"),
            },
        )
        n = int(params.n_neurons)
    else:
        # This branch's builder (make_eig_network -> _default_eig_connectivity)
        # unconditionally materializes a dense (n,n) all-to-all weight matrix --
        # it has no sparse-direct escape, unlike _neuron_population_from_config's
        # _apply_connectivity above. A Configuration.connectivity(p_connect=...)
        # call has NO effect here: p_connect is only read from cfg.metadata by
        # _apply_connectivity, which this branch never reaches (routing above
        # requires columns/layer_cell_types/uniform_3d in cfg.metadata -- a plain
        # .network(kind=..., layers=[...]) call, without one of those three keys
        # also set, silently falls through to here regardless of `layers`).
        # Confirmed 2026-07-21: a 100,000-neuron .network(layers=[...]) config
        # with .connectivity(p_connect=0.0005) still built a dense (n,n) matrix
        # (~40GB) and ran ~370s -- p_connect was silently inert.
        # Realize the request or refuse it -- never silently ignore it. This branch
        # cannot honour p_connect at all, so accepting one and returning dense
        # all-to-all is a wrong answer, not a slow one.
        # make_eig_network builds deterministic connectivity; only connections()
        # rules sample edges on this branch, so edge_seed without them is dropped.
        _edge_seed = (cfg.metadata.get("connectivity", {}) or {}).get("edge_seed", None)
        if _edge_seed is not None and not (cfg.metadata.get("circuit") or {}).get("connections"):
            raise ValueError(
                f"connectivity(edge_seed={_edge_seed!r}) is not realized on this construction "
                "route: the configuration set none of columns/layer_cell_types/uniform_3d and "
                "declares no connections(), so no edges are sampled."
            )
        # Both spellings: .connectivity(p_connect=...) reads from metadata, while
        # .network(p_connect=...) is stored in the network spec and likewise never
        # consumed on this route.
        for _src, _p in _p_declared:
            if _p is not None and float(_p) < 1.0:
                raise ValueError(
                    f"{_src}(p_connect={_p}) cannot be honoured by this construction "
                    "route: the configuration set none of columns/layer_cell_types/uniform_3d, "
                    "so it routes to the non-sparse-aware network builder, which materializes "
                    "dense all-to-all connectivity. Previously the request was silently "
                    "ignored. Use build_laminar_column/laminar_cortex_config (or set one of "
                    "those metadata keys) to reach the sparse-aware population builder, or "
                    "drop p_connect to request dense connectivity explicitly."
                )
        if net.get("layers"):
            raise ValueError(
                f"network(layers={net['layers']!r}) is not realized on this construction route: "
                "it builds one unlayered population. Declare layers with column(...) or "
                "layer_fractions(...) to reach the laminar population builder."
            )
        cell_types = net.get("cell_types", {"E": 0.8, "PV": 0.1, "SST": 0.1})
        if n >= _DENSE_CONNECTIVITY_WARN_N:
            import warnings as _warnings

            _mb = (n * n * 4) / 1e6
            _warnings.warn(
                f"dense all-to-all connectivity at N={n} materializes an "
                f"({n}x{n}) weight matrix (~{_mb:.0f} MB) -- this Configuration "
                f"did not set columns/layer_cell_types/uniform_3d metadata, so it "
                f"routed to the non-sparse-aware network builder. Any "
                f"connectivity(p_connect=...) call has NO effect on this path. "
                f"Use build_laminar_column/laminar_cortex_config (or set one of "
                f"those metadata keys directly) to reach the sparse-aware "
                f"population builder at this scale.",
                RuntimeWarning,
                stacklevel=2,
            )
        network = make_eig_network(n=n, cell_type_fractions=cell_types)
        if cfg.metadata.get("connectivity_mode") == "explicit":
            # Explicit topology is authoritative, as in _apply_connectivity: the default
            # all-to-all W is dropped (never converted to edges) and construct() appends
            # only the declared rules onto an empty prebuilt graph (P-046).
            network = replace(
                network,
                params=replace(network.params, W=jnp.zeros((0, 0), dtype=network.params.W.dtype)),
            )
            _prebuilt_edges = _empty_edge_list(network.params.v0.dtype)
        # drive() and cell_params() reach the emitter as on the population route (P-018).
        params = _apply_baseline_drive(network.params, cfg.metadata, _declared_cell_types(cfg))
        params = _apply_cell_params(
            params, params.labels, None, cfg.metadata, params.a.dtype, _declared_cell_types(cfg)
        )
        network = replace(network, params=params)
        positions = network.positions
        geometry_meta = None
    return network, positions, geometry_meta, n, _prebuilt_edges


def _require_edge_list_backend(cfg: "Configuration", reason: str) -> "Configuration":
    """Move to the edge_list backend, refusing an explicit ``dense`` request.

    The dense kernel runs on ``emitter.W``, which does not carry these edges, so
    running dense would silently drop them -- the substitution is necessary. What
    is not necessary is doing it behind the caller's back: ``.runtime(
    recurrent_backend=...)`` writes the key into ``cfg.metadata`` and an unset
    backend leaves it absent, so a *contradicted* request is distinguishable from
    an *absent* one. Unset resolves automatically; explicit and incompatible
    raises. Never silently reinterpreted.
    """
    requested = cfg.metadata.get("recurrent_backend")
    if requested not in (None, "auto", "edge_list"):
        raise ValueError(
            f"recurrent_backend={requested!r} cannot be realized: {reason}. The "
            "dense kernel runs on emitter.W, which does not carry these edges, so "
            "a dense run would silently drop them. Either drop the explicit "
            "recurrent_backend (it is then resolved automatically) or set "
            "recurrent_backend='edge_list'."
        )
    return cfg.runtime(recurrent_backend="edge_list")


def _construct_resolve_edge_list(
    cfg: "Configuration", network: "EIGNetwork", prebuilt_edges: "EdgeList | None"
) -> "tuple[Configuration, EdgeList]":
    """``construct()`` stage: prebuilt sparse edges OR dense-W conversion ->
    ``(cfg, edge_list)``. Avoids materializing/scanning the (n, n) dense matrix
    on the sparse-direct path; otherwise converts the dense ``network.params.W``.
    """
    if prebuilt_edges is not None:
        edge_list = prebuilt_edges
        # The dense W is a placeholder; this model must run on the edge_list backend.
        cfg = _require_edge_list_backend(
            cfg,
            "this model was built on the sparse-direct path, whose dense W is "
            "a placeholder and whose edges live only in params['edge_list']",
        )
    else:
        edge_list = make_edge_list_from_dense(network.params.W, dtype=network.params.v0.dtype.name)
    return cfg, edge_list


def _construct_apply_geometry_override(
    geometry: "LaminarSourceGeometry | None",
    network: "EIGNetwork",
    positions: "jax.Array",
    geometry_meta: "dict[str, Any] | None",
    n: int,
) -> "tuple[jax.Array, dict[str, Any] | None]":
    """``construct()`` stage: optional explicit geometry override -> ``(positions, geometry_meta)``."""
    if geometry is not None:
        if geometry.n_units_total != n:
            raise ValueError(
                f"geometry_n_units_total_mismatch: "
                f"geometry.n_units_total={geometry.n_units_total} but cfg network n={n}"
            )
        positions = geometry.positions_array(dtype=network.params.v0.dtype.name)
        geometry_meta = geometry.to_dict()
    return positions, geometry_meta


def _record_connectivity_compilation(
    cfg: "Configuration",
    *,
    mode: str,
    default_edge_count: int,
    declared_edge_count: int,
    total_edge_count: int,
) -> "Configuration":
    """Attach mechanically derived tensor connectivity counts to the config."""
    metadata = dict(cfg.metadata)
    metadata["connectivity_compilation"] = {
        "connectivity_mode": mode,
        "default_edge_count": int(default_edge_count),
        "declared_rule_edge_count": int(declared_edge_count),
        "total_compiled_edge_count": int(total_edge_count),
    }
    return replace(cfg, metadata=metadata)


def _packed_identities_are_unique(columns) -> bool:
    """True when no row of the int64 ``columns`` repeats, decided from one packed key.

    Each column is shifted to start at zero and the columns are combined as
    mixed-radix digits into one int64 key; one sort then exposes repeats. When
    the combined span does not fit in int64 the key could overflow, so this
    returns False and the caller runs the general path. False also means "has a
    repeat", which the caller examines itself.
    """
    import numpy as _np

    lows = [int(c.min()) for c in columns]
    spans = [int(c.max()) - lo + 1 for c, lo in zip(columns, lows)]
    total = 1
    for span in spans:
        total *= span
    if total > _np.iinfo(_np.int64).max:
        return False
    key = columns[0] - lows[0]
    for col, lo, span in zip(columns[1:], lows[1:], spans[1:]):
        key = key * span + (col - lo)
    key.sort()
    return not bool((key[1:] == key[:-1]).any())


def _reject_duplicate_explicit_edges(edge_list: "EdgeList", *, exempt_ranges=None) -> None:
    """Reject accidental duplicate explicit synaptic identities.

    Distinct receptor/mechanism indices are valid parallel edges. The identity
    rejected here is exactly ``(pre, post, receptor_index)``. ``exempt_ranges``
    lists the edge blocks compiled from ``sampling="multinomial"`` rules: an
    identity repeated entirely inside ONE declared block is the declared
    with-replacement outcome, while an identity repeating across two blocks or
    spanning an exempt and a non-exempt source is still an accident and raises.
    """
    import numpy as _np

    if edge_list.n_edges < 2:
        return
    columns = (
        _np.asarray(edge_list.pre, dtype=_np.int64),
        _np.asarray(edge_list.post, dtype=_np.int64),
        _np.asarray(resolve_receptor_index(edge_list), dtype=_np.int64),
    )
    if _packed_identities_are_unique(columns):
        return
    identities = _np.stack(columns, axis=1)
    n = identities.shape[0]
    block = _np.full(n, -1, dtype=_np.int64)
    if exempt_ranges:
        for bid, (lo, hi) in enumerate(exempt_ranges):
            block[lo:hi] = bid
    _uniq, inverse = _np.unique(identities, axis=0, return_inverse=True)
    inverse = _np.asarray(inverse).reshape(-1)
    # One stable sort groups the edges by identity; a per-identity rescan of the full
    # edge array was quadratic (P-050). A repeated identity is declared
    # only when every occurrence lies in ONE exempt block (block >= 0, min == max).
    order = _np.argsort(inverse, kind="stable")
    sorted_ids = inverse[order]
    starts = _np.flatnonzero(_np.r_[True, sorted_ids[1:] != sorted_ids[:-1]])
    sizes = _np.diff(_np.r_[starts, n])
    repeated = sizes > 1
    if not bool(repeated.any()):
        return
    sorted_block = block[order]
    bmin = _np.minimum.reduceat(sorted_block, starts)
    bmax = _np.maximum.reduceat(sorted_block, starts)
    if exempt_ranges:
        declared = (bmin == bmax) & (bmin >= 0)
    else:
        declared = _np.zeros(starts.shape, dtype=bool)
    if bool(_np.any(repeated & ~declared)):
        raise ValueError(
            "explicit NeuronalTensor connectivity produced duplicate "
            "executable synaptic identities; identity is "
            "(pre, post, receptor_index)"
        )


def _construct_compile_connections(
    cfg: "Configuration",
    network: "EIGNetwork",
    n: int,
    geometry_meta: "dict[str, Any] | None",
    net: Mapping[str, Any],
    edge_list: "EdgeList",
    positions: "jax.Array | None" = None,
) -> "tuple[Configuration, EdgeList]":
    """``construct()`` stage: compile declarative ``.connections()`` rules into
    real edges -> ``(cfg, edge_list)``. Explicit tensor mode starts from an
    empty prebuilt graph; unspecified mode retains the configured graph.
    Because the dense backend runs on ``emitter.W`` (which does not carry
    declared rules), force the edge_list backend whenever a rule materializes.
    Rule statuses flip declared->compiled.
    """
    connectivity_mode = cfg.metadata.get("connectivity_mode")
    if connectivity_mode not in (None, "unspecified", "explicit"):
        raise ValueError(f"unsupported connectivity_mode for construction: {connectivity_mode!r}")
    default_edge_count = int(edge_list.n_edges)
    declared_edge_count = 0
    _conn_rules = (cfg.metadata.get("circuit", {}) or {}).get("connections", [])
    _conn_mechanisms = (cfg.metadata.get("circuit", {}) or {}).get("mechanisms", [])
    if _conn_rules:
        import numpy as _np

        _ep = network.params
        _cell_labels = list(_ep.labels)
        _layer_labels = list(getattr(_ep, "layer_labels", None) or [""] * n)
        if geometry_meta and geometry_meta.get("area_labels"):
            _area_labels = list(geometry_meta["area_labels"])
        else:
            _area_labels = [str(net.get("name", "V1"))] * n
        # Mechanism-aware path only when EVERY rule fully opts in via a
        # resolvable .mechanisms() declaration; otherwise the sign-only
        # compiler runs unchanged (see _all_connection_rules_declare_resolvable_mechanism).
        # Delay realization (0.5.2 decision 0b) needs the construction
        # timestep: the configuration's own dt_ms, so declared ms and
        # executed steps agree. A declared delay with no known dt fails
        # closed inside the compilers rather than zeroing.
        _construct_dt_ms = cfg.metadata.get("dt_ms")
        if _all_connection_rules_declare_resolvable_mechanism(_conn_rules, _conn_mechanisms):
            _needs_positions = any(
                r.get("max_in_degree") is not None or r.get("footprint") is not None
                for r in _conn_rules
            )
            if _needs_positions and positions is None:
                raise ValueError(
                    "connection rule(s) declare max_in_degree (spatially-localized sampling) "
                    "or footprint (retinotopic pairs) "
                    "but no neuron positions are available at this construct() stage"
                )
            # Tensor-posed wiring: the tensor bridge records each area's
            # Pose3D as metadata["tensor_pose"]; the localized sampler reads
            # a posed copy, while the stored positions are posed by the same
            # rule after construction; one geometry. Absent (plain configs
            # and all-default poses) the historical array passes through
            # untouched.
            _pose_spec = (cfg.metadata or {}).get("tensor_pose")
            if _needs_positions and _pose_spec is not None:
                from .neuronal_tensor import _posed_wiring_positions

                _positions_np = _np.asarray(
                    _posed_wiring_positions(positions, _area_labels, _pose_spec)
                )
            else:
                _positions_np = _np.asarray(positions) if _needs_positions else None
            _conn_edges, _counts, _sharing = _compile_mechanism_aware_connection_rules(
                _conn_rules,
                _conn_mechanisms,
                _area_labels,
                _layer_labels,
                _cell_labels,
                _np.asarray(_ep.sign),
                n,
                edge_list.weight.dtype,
                int(edge_seed_from_metadata(cfg.metadata)),
                positions=_positions_np,
                dt_ms=_construct_dt_ms,
            )
        else:
            # The sign-only fallback compiler cannot honour max_in_degree. Refusing is
            # the only honest option: silently dropping the cap previously doubled the
            # network (a 10x sparsity request yielding a 2x denser result).
            # A declared spatial_radius is refused before the cap so the
            # radius -- which only parametrizes localized sampling -- names
            # itself on this path.
            _radius = [r.get("name") for r in _conn_rules if r.get("spatial_radius") is not None]
            if _radius:
                raise ValueError(
                    f"connection rule(s) {_radius} declare spatial_radius, which only "
                    "parametrizes max_in_degree sampling on the mechanism-aware compiler; "
                    "spatial_radius needs max_in_degree. Declare mechanisms and the "
                    "localized keys, or neither."
                )
            _capped = [r.get("name") for r in _conn_rules if r.get("max_in_degree") is not None]
            if _capped:
                raise ValueError(
                    f"connection rule(s) {_capped} declare max_in_degree, which is only "
                    "honoured by the mechanism-aware compiler. That compiler runs only when "
                    "every declared rule carries a mechanism= reference resolvable against a "
                    ".mechanisms() declaration. Declare mechanisms for all rules, or drop "
                    "max_in_degree -- the cap cannot be applied on the sign-only path."
                )
            _fixed = [r.get("name") for r in _conn_rules if r.get("in_degree") is not None]
            if _fixed:
                raise ValueError(
                    f"connection rule(s) {_fixed} declare in_degree, which is only "
                    "honoured by the mechanism-aware compiler. That compiler runs only when "
                    "every declared rule carries a mechanism= reference resolvable against a "
                    ".mechanisms() declaration. Declare mechanisms for all rules, or drop "
                    "in_degree -- the exact count cannot be applied on the sign-only path."
                )
            _multi = [r.get("name") for r in _conn_rules
                      if r.get("sampling") == "multinomial"]
            if _multi:
                raise ValueError(
                    f"connection rule(s) {_multi} declare sampling='multinomial', "
                    "which is only honoured by the mechanism-aware compiler. That "
                    "compiler runs only when every declared rule carries a mechanism= "
                    "reference resolvable against a .mechanisms() declaration. Declare "
                    "mechanisms for all rules, or drop sampling='multinomial' -- "
                    "with-replacement draws cannot be applied on the sign-only path."
                )
            _uncompilable = {}
            for r in _conn_rules:
                _keys = [
                    k for k in ("footprint", "weight_sharing", "local_inhibition")
                    if r.get(k) is not None
                ]
                if _keys:
                    _uncompilable[r.get("name")] = _keys
            if _uncompilable:
                raise ValueError(
                    f"connection rule(s) {sorted(_uncompilable)} declare "
                    f"{_uncompilable}, which the sign-only path cannot compile. The "
                    "mechanism-aware compiler runs only when every declared rule "
                    "carries a mechanism= reference resolvable against a "
                    ".mechanisms() declaration; weight_sharing and "
                    "local_inhibition execute on the lif route only. Declare "
                    "mechanisms for all rules (and build the lif route for the "
                    "lif-only keys), or drop them."
                )
            _sigma = [r.get("name") for r in _conn_rules if r.get("spatial_sigma") is not None]
            if _sigma:
                raise ValueError(
                    f"connection rule(s) {_sigma} declare spatial_sigma, which only "
                    "parametrizes max_in_degree sampling on the mechanism-aware compiler; "
                    "spatial_sigma needs max_in_degree. Declare mechanisms and both keys, "
                    "or neither."
                )
            _conn_edges, _counts = _compile_connection_rules(
                _conn_rules,
                _area_labels,
                _layer_labels,
                _cell_labels,
                _np.asarray(_ep.sign),
                n,
                edge_list.weight.dtype,
                int(edge_seed_from_metadata(cfg.metadata)),
                dt_ms=_construct_dt_ms,
            )
            # The sign-only compiler selects no footprint pairs, so it emits
            # no sharing groups (rules carrying those keys were refused
            # above); the echo stays None on this path.
            _sharing = None
        declared_edge_count = sum(int(count) for count in _counts)
        if connectivity_mode == "explicit" and _conn_edges is not None:
            _exempt_ranges = None
            if any(r.get("sampling") == "multinomial" for r in _conn_rules):
                # Rule-order edge blocks align with _counts: the blocks compiled
                # from with-replacement rules carry declared duplicates, scoped
                # per block (cross-block repeats stay accidental and raise).
                _exempt_ranges = []
                _lo = 0
                for _rule, _cnt in zip(_conn_rules, _counts):
                    if _rule.get("sampling") == "multinomial":
                        _exempt_ranges.append((_lo, _lo + int(_cnt)))
                    _lo += int(_cnt)
            _reject_duplicate_explicit_edges(_conn_edges, exempt_ranges=_exempt_ranges)
        if _conn_edges is not None and _conn_edges.n_edges > 0:
            edge_list = _concat_edge_lists(
                edge_list, _conn_edges, presynaptic_sign=_np.asarray(_ep.sign)
            )
            cfg = _require_edge_list_backend(
                cfg,
                f"{_conn_edges.n_edges} edge(s) were materialized from "
                ".connections() rules, which the dense W does not carry",
            )
        cfg = _mark_connections_compiled(cfg, _counts, _sharing)
    if connectivity_mode is not None:
        cfg = _record_connectivity_compilation(
            cfg,
            mode=connectivity_mode,
            default_edge_count=default_edge_count,
            declared_edge_count=declared_edge_count,
            total_edge_count=int(edge_list.n_edges),
        )
    return cfg, edge_list


def _construct_build_static(
    cfg: "Configuration", geometry_meta: "dict[str, Any] | None"
) -> "dict[str, Any]":
    """``construct()`` stage: resolve ``n_contacts`` + assemble the model's static dict."""
    n_contacts: int = 16
    if cfg.probes:
        n_contacts = check_n_contacts(cfg.probes[0].get("n_contacts", 16), "first probe")
        # One laminar readout serves every probe; a disagreeing later probe would be
        # ignored. A later probe without the key inherits the first probe's count.
        for i, probe in enumerate(cfg.probes[1:], start=1):
            if "n_contacts" in probe and probe["n_contacts"] != n_contacts:
                raise ValueError(
                    f"probe {i} declares n_contacts={probe['n_contacts']!r} but the field "
                    f"readout uses the first probe's n_contacts={n_contacts}"
                )
    # simulate solves the first Poisson declaration only; n_bins defaults to n_contacts.
    poisson = [f for f in cfg.fields if f.get("solver") is not None]
    for later in poisson[1:]:
        if poisson_signature(later, n_contacts) != poisson_signature(poisson[0], n_contacts):
            raise ValueError(
                f"field({later!r}) is not realized: simulate runs the first Poisson declaration "
                f"{poisson[0]!r} only (n_bins defaults to n_contacts={n_contacts})"
            )
    static: dict[str, Any] = {"n_contacts": n_contacts, "operator_status": operator_status()}
    if geometry_meta is not None:
        static["geometry"] = geometry_meta
        if "neuron_rows" in geometry_meta:
            static["neuron_metadata"] = list(geometry_meta["neuron_rows"])
            static["neuron_metadata_summary"] = {
                "n_rows": len(geometry_meta["neuron_rows"]),
                "areas": sorted(set(geometry_meta.get("area_labels", []))),
                "layers": sorted(set(geometry_meta.get("layer_labels", []))),
                "cell_types": sorted(set(geometry_meta.get("cell_type_labels", []))),
            }
    return static


def construct(
    cfg: "Configuration | Any",
    runtime: "Any | None" = None,
    *,
    geometry: "LaminarSourceGeometry | None" = None,
) -> Model:
    """Construct a runnable :class:`Model`. Two call forms:

    - ``construct(cfg)`` / ``construct(cfg, geometry=...)`` -- the
      :class:`Configuration`-based path (unchanged; this is the original
      signature and remains fully backward compatible).
    - ``construct(tensor, runtime)`` -- the canonical NeuronalTensor path
      (0.4.7+): ``tensor`` is a :class:`jaxfne.neuronal_tensor.NeuronalTensor`,
      ``runtime`` a :class:`jaxfne.neuronal_tensor.RuntimeConfiguration`
      (defaults to ``RuntimeConfiguration()`` if omitted). This is the same
      construction logic as the compatibility wrapper
      :func:`jaxfne.neuronal_tensor.construct_neuronal_tensor` -- both reach
      the same internal implementation.

    The returned model is a computational scaffold; its field/probe outputs
    are proxy readouts, not calibrated physical signals.
    """
    from .neuronal_tensor import (
        NeuronalTensor,
        RuntimeConfiguration,
        _construct_neuronal_tensor_impl,
    )

    if isinstance(cfg, NeuronalTensor):
        if runtime is None:
            runtime = RuntimeConfiguration()
        elif not isinstance(runtime, RuntimeConfiguration):
            raise TypeError(
                "construct(tensor, runtime) requires a RuntimeConfiguration "
                f"for the second argument when the first is a NeuronalTensor; "
                f"got {type(runtime).__name__}"
            )
        # Fail fast on an absent gpu/tpu device instead of building a model
        # that can only fail later at simulate() time.
        _require_backend_available(runtime.device or "auto")
        if geometry is not None:
            raise ValueError(
                "geometry= is not supported on the NeuronalTensor path -- "
                "geometry comes from each Layer's declared Geometry3D + "
                "Area.pose instead."
            )
        return _construct_neuronal_tensor_impl(
            cfg,
            seed=runtime.seed,
            duration_ms=runtime.duration_ms,
            dt_ms=runtime.dt_ms,
            emitter=runtime.emitter,
            dtype=runtime.dtype,
            backend=runtime.device,
            jit=runtime.jit,
            vmap=runtime.vmap,
            n_contacts=runtime.n_contacts,
            adex_decay=runtime.adex_decay,
            adex_step_order=runtime.adex_step_order,
        )

    if runtime is not None:
        raise ValueError(
            "construct(cfg, runtime=...) is not supported for a Configuration "
            "-- a Configuration already carries its own runtime via "
            ".runtime(...). runtime= is only used with a NeuronalTensor "
            "first argument."
        )
    return _construct_from_configuration(cfg, geometry=geometry)


# Canonical, empirically-verified-stable defaults for the homeostatic_ei
# circuit (see tests/test_homeostatic_ei_*.py for the receipts: "linear"
# activation is stable at fixed G but diverges once G-adaptation is enabled;
# "cubic" activation's self-damping is required for that regime). These
# numeric constants are fixed for this pass -- only the three rule names and
# the network size (n_neurons, via Configuration.network(n=...)) are
# configurable via the grammar; exposing per-neuron overrides is deferred.
_HOMEOSTATIC_EI_CANONICAL_DEFAULTS: dict[str, Any] = {
    "x0_value": 0.1,
    "G0_e_value": 0.5,
    "G0_i_value": -0.5,
    "H0_value": 0.3,
    "drive_e_value": 0.5,
    "drive_i_value": 0.3,
    "tau_x_ms": 5.0,
    "tau_G_ms": 200.0,
    "tau_H_ms": 1000.0,
    "G_min": -5.0,
    "G_max": 5.0,
    "H_min": 0.1,
    "H_max": 10.0,
    "x_min": -10.0,
    "x_max": 10.0,
    "source_scale_value": 1.0,
    "activation_rule": "cubic",
    "conductance_rule": "hebbian",
    "homeostasis_rule": "linear",
}


def _homeostatic_ei_cell_type_split(n: int) -> "tuple[str, ...]":
    """E/I label split for the homeostatic_ei canonical circuit: 1E/1I at
    n=2 (the original 2-neuron circuit, kept bit-identical), else a 75/25
    E/I split (matching ``scripts/major_sanity_test.py``'s 6E/2I convention
    at n=8) with at least 1 I neuron. E neurons come first, I neurons last.
    """
    if n <= 2:
        n_e = max(1, n - 1)
    else:
        n_e = max(1, min(n - 1, round(n * 0.75)))
    n_i = n - n_e
    return tuple(["E"] * n_e + ["I"] * n_i)


def _refuse_homeostatic_ei_dropped_declarations(cfg: Configuration) -> None:
    """Refuse every declaration the homeostatic_ei route drops.

    The builder below reads only ``networks[0]["n"]``, the emitter's
    ``homeostatic_ei_rules``/``homeostatic_ei_bound_mode``/``homeostatic_ei_x_min``/
    ``homeostatic_ei_x_max``, ``metadata["dtype"]``,
    and the fields/probes consumed by ``_construct_build_static``. A value that
    equals what the route builds anyway (``p_connect=1.0``, ``random_v0=False``,
    disabled kernels) and label-only keys (network name/kind, connectivity
    feedforward/feedback/mode) stay accepted. ``_construct_validate_config``, which
    runs first, covers field/probe kwargs, later emitters/networks, ``vmap`` and
    ``areas()``; ``_construct_from_configuration`` refuses ``geometry=``.
    """
    meta = cfg.metadata
    net = cfg.networks[0] if cfg.networks else {}
    conn = meta.get("connectivity") or {}
    # p_connect lives in two spellings; both are dropped here (the dense-G
    # circuit has no thinning stage), so both get the [0, 1] range check the
    # other routes run, then anything but the neutral dense value is refused.
    for _src, _p in (("connectivity", conn.get("p_connect")), ("network", net.get("p_connect"))):
        if _p is not None and (
            not is_real_scalar(_p) or not 0.0 <= _p <= 1.0
        ):
            raise ValueError(f"{_src}(p_connect={_p!r}) is not realized: it takes a probability in [0, 1]")
        if _p is not None and float(_p) != 1.0:
            raise ValueError(
                f"{_src}(p_connect={_p!r}) is not realized on the homeostatic_ei route: "
                "it builds a dense conductance matrix with no thinning stage"
            )
    # Population structure: labels come from _homeostatic_ei_cell_type_split,
    # positions from the canonical layout; nothing laminar is read.
    if net.get("cell_types") is not None:
        raise ValueError(
            f"network(cell_types={net['cell_types']!r}) is not realized on the homeostatic_ei route: "
            "E/I labels come from the canonical split, not this map"
        )
    if "cell_types" in meta:
        raise ValueError(
            f"cell_types({meta['cell_types']!r}) is not realized on the homeostatic_ei route: "
            "E/I labels come from the canonical split, not this map"
        )
    if net.get("layers"):
        raise ValueError(
            f"network(layers={net['layers']!r}) is not realized on the homeostatic_ei route: "
            "it builds one unlayered population"
        )
    if meta.get("columns"):
        _first = meta["columns"][0].get("name", "?")
        raise ValueError(
            f"column({_first!r}, ...) is not realized on the homeostatic_ei route: "
            "it builds one population of networks[0]['n'] neurons, not these columns"
        )
    if meta.get("area_layer_count_frac") or meta.get("layer_count_frac"):
        raise ValueError(
            "population(...) is not realized on the homeostatic_ei route: "
            "it builds one population of networks[0]['n'] neurons, not these per-layer budgets"
        )
    if meta.get("areas") is not None:
        raise ValueError(
            f"areas({list(meta['areas'])!r}) is not realized on the homeostatic_ei route: "
            "it builds one population, not these areas"
        )
    if meta.get("uniform_3d"):
        raise ValueError(
            "uniform3d(...) is not realized on the homeostatic_ei route: "
            "positions come from the canonical E/I layout"
        )
    if meta.get("layer_fractions") is not None or meta.get("layer_cell_types") is not None:
        raise ValueError(
            "layer_fractions(...) is not realized on the homeostatic_ei route: "
            "it builds one unlayered population"
        )
    if meta.get("area_layer_cell_types"):
        raise ValueError(
            "area_layer_cell_types(...) is not realized on the homeostatic_ei route: "
            "it builds one unlayered population"
        )
    # Connectivity: the consumed keys (read by _construct_population on the
    # Izhikevich route) are refused; route labels (feedforward/feedback/mode)
    # and the neutral within_area/recurrent values stay accepted.
    for _key in ("within_gain", "feedforward_gain", "feedback_gain"):
        if _key in conn:
            raise ValueError(
                f"connectivity({_key}={conn[_key]!r}) is not realized on the homeostatic_ei route: "
                "it builds a fixed conductance matrix, not this gain"
            )
    if conn.get("edge_seed") is not None:
        raise ValueError(
            f"connectivity(edge_seed={conn['edge_seed']!r}) is not realized on the homeostatic_ei "
            "route: it builds fixed canonical conductances and samples no edges"
        )
    if conn.get("tcm_v1_6pop") or meta.get("tcm_v1_6pop"):
        raise ValueError(
            "connectivity(tcm_v1_6pop=...) is not realized on the homeostatic_ei route: "
            "it builds a fixed conductance matrix, not this motif"
        )
    if conn.get("within_area", "all_to_all_uniform_random") != "all_to_all_uniform_random":
        raise ValueError(
            f"connectivity(within_area={conn['within_area']!r}) is not realized on the homeostatic_ei route: "
            "it builds a fixed conductance matrix"
        )
    if conn.get("recurrent", True) is not True:
        raise ValueError(
            f"connectivity(recurrent={conn['recurrent']!r}) is not realized on the homeostatic_ei route: "
            "it builds a fixed conductance matrix"
        )
    if meta.get("connectivity_mode") not in (None, "unspecified"):
        raise ValueError(
            f"connectivity_mode={meta['connectivity_mode']!r} is not realized on the homeostatic_ei route: "
            "it compiles no connection rules"
        )
    if meta.get("suite2_interarea"):
        raise ValueError(
            "suite2_interarea(...) is not realized on the homeostatic_ei route: "
            "it builds one population, not a V1/V4 pair"
        )
    if meta.get("inter_column_connectivity"):
        raise ValueError(
            "inter_column_connectivity(...) is not realized on the homeostatic_ei route: "
            "it builds one population with no inter-area edges"
        )
    # Drive and per-neuron overrides: the circuit's drive is fixed
    # (drive_e/drive_i canonical defaults); nothing per-cell is applied.
    if meta.get("drive") is not None:
        raise ValueError(
            "drive(...) is not realized on the homeostatic_ei route: "
            "the canonical circuit fixes its drive"
        )
    _circuit = meta.get("circuit", {}) or {}
    if _circuit.get("connections"):
        _name = _circuit["connections"][0].get("name", "?")
        raise ValueError(
            f"connections(name={_name!r}) is not realized on the homeostatic_ei route: "
            "it compiles no connection rules"
        )
    if _circuit.get("cell_params"):
        raise ValueError(
            "cell_params(...) is not realized on the homeostatic_ei route: "
            "per-neuron overrides are never applied here"
        )
    if _circuit.get("mechanisms"):
        _mech0 = _circuit["mechanisms"][0]
        _mname = _mech0.get("name", "?") if isinstance(_mech0, Mapping) else "?"
        raise ValueError(
            f"mechanisms(name={_mname!r}) is not realized on the homeostatic_ei route: "
            "it runs fixed conductance rules, not declared receptor mechanisms"
        )
    if meta.get("tensor_triple_drive"):
        raise ValueError(
            "tensor_triple_drive metadata is not realized on the homeostatic_ei route: "
            "the canonical circuit fixes its drive"
        )
    # Emitter preset selects no parameters on any route, and this route
    # realizes no preset at all; the rules/bound_mode/x-bounds it does read stay.
    _emitter = cfg.emitters[0] if cfg.emitters else {}
    if _emitter.get("preset") is not None:
        raise ValueError(
            f"emitter(preset={_emitter['preset']!r}) is not realized on the homeostatic_ei route: "
            "only homeostatic_ei_rules/homeostatic_ei_bound_mode/homeostatic_ei_x_min/homeostatic_ei_x_max are read"
        )
    # Runtime keys read on the Izhikevich route only: construct-time
    # biophysics (canonical_biophysics/random_v0), kernel selection
    # (recurrent_backend/synaptic_kernel), and the adaptive kernels
    # (enable_homeostasis/homeostasis_params/enable_hdp/hdp_params). dtype,
    # seed, duration_ms/dt_ms are consumed (construct/simulate) and jit,
    # backend, device_type are numerics-invariant policy, so those stay.
    if meta.get("canonical_biophysics"):
        raise ValueError(
            "runtime(canonical_biophysics=True) is not realized on the homeostatic_ei route: "
            "no canonical-biophysics stage runs here"
        )
    if meta.get("random_v0"):
        raise ValueError(
            "runtime(random_v0=True) is not realized on the homeostatic_ei route: "
            "initial states are fixed by the canonical circuit"
        )
    if meta.get("recurrent_backend") not in (None, "auto"):
        raise ValueError(
            f"runtime(recurrent_backend={meta['recurrent_backend']!r}) is not realized on the "
            "homeostatic_ei route: it runs its own kernel, not the dense/edge_list choice"
        )
    if meta.get("synaptic_kernel") is not None:
        raise ValueError(
            f"runtime(synaptic_kernel={meta['synaptic_kernel']!r}) is not realized on the "
            "homeostatic_ei route: it runs its own kernel"
        )
    if meta.get("enable_homeostasis"):
        raise ValueError(
            "runtime(enable_homeostasis=True) is not realized on the homeostatic_ei route: "
            "homeostasis is intrinsic to the circuit, not a RuntimeConfig kernel"
        )
    if meta.get("homeostasis_params") is not None:
        raise ValueError(
            "runtime(homeostasis_params=...) is not realized on the homeostatic_ei route: "
            "no homeostasis kernel reads them here"
        )
    if meta.get("enable_hdp"):
        raise ValueError(
            "runtime(enable_hdp=True) is not realized on the homeostatic_ei route: "
            "plasticity is intrinsic to the circuit, not a RuntimeConfig kernel"
        )
    if meta.get("hdp_params") is not None:
        raise ValueError(
            "runtime(hdp_params=...) is not realized on the homeostatic_ei route: "
            "no HDP kernel reads them here"
        )
    # Fields: n_contacts and the first-Poisson rule are consumed by
    # _construct_build_static; the Poisson diagnostic itself never runs here.
    for _field in cfg.fields:
        if _field.get("solver") is not None:
            raise ValueError(
                f"field(solver={_field['solver']!r}) is not realized on the homeostatic_ei route: "
                "simulate runs no Poisson diagnostic here"
            )


def _construct_homeostatic_ei_model(cfg: Configuration) -> Model:
    """Build a :class:`Model` for the ``homeostatic_ei`` emitter family --
    the second canonical HDP sanity circuit (a minimal E/I circuit with an
    explicit differentiable conductance matrix and HDP state; see
    ``jaxfne/emitters_homeostatic_ei.py``'s module docstring). Network size
    comes from ``cfg.networks[0]["n"]`` (default 2, the original minimal
    circuit); at ``n=2`` every value below reduces exactly to the original
    hardcoded 2-neuron defaults (verified bit-identical).

    This is a separate, self-contained build path -- it does not run
    ``_construct_build_network``/``_construct_resolve_edge_list``/
    ``_apply_canonical_biophysics`` (those are Izhikevich/edge-list/laminar-
    geometry specific and would build the wrong thing for a dense-``G``
    E/I circuit). ``model.params["edge_list"]`` is populated with a real
    empty :class:`EdgeList` (via :func:`_empty_edge_list`), not ``None`` --
    several other ``Model`` methods (e.g. ``neuron_table``, ``checkpoint``)
    unconditionally type-annotate and unpack ``params["edge_list"]`` and are
    not yet generalized for this family (see the ``NotImplementedError``
    guards added to those methods in ``jaxfne/_model.py``).
    """
    _refuse_homeostatic_ei_dropped_declarations(cfg)
    rules =dict((cfg.emitters[0].get("homeostatic_ei_rules") if cfg.emitters else None) or {})
    activation_rule = str(
        rules.get("activation_rule", _HOMEOSTATIC_EI_CANONICAL_DEFAULTS["activation_rule"])
    )
    conductance_rule = str(
        rules.get("conductance_rule", _HOMEOSTATIC_EI_CANONICAL_DEFAULTS["conductance_rule"])
    )
    homeostasis_rule = str(
        rules.get("homeostasis_rule", _HOMEOSTATIC_EI_CANONICAL_DEFAULTS["homeostasis_rule"])
    )
    bound_mode = str(
        (cfg.emitters[0].get("homeostatic_ei_bound_mode") if cfg.emitters else None) or "minimal"
    )
    if bound_mode not in ("minimal", "stable"):
        raise ValueError(
            f"unknown bound_mode {bound_mode!r} for homeostatic_ei; expected 'minimal' or 'stable'"
        )
    for name, registry, kind in (
        (activation_rule, ACTIVATION_RULES, "activation"),
        (conductance_rule, CONDUCTANCE_RULES, "conductance"),
        (homeostasis_rule, HOMEOSTASIS_RULES, "homeostasis"),
    ):
        if name not in registry:
            raise ValueError(
                f"unknown {kind}_rule {name!r} for homeostatic_ei; expected one of {sorted(registry)}"
            )

    dtype_name_cfg = str(cfg.metadata.get("dtype", "float32"))
    jdtype = jnp.dtype(dtype_name_cfg)
    d = _HOMEOSTATIC_EI_CANONICAL_DEFAULTS

    n = int(cfg.networks[0].get("n", 2)) if cfg.networks else 2
    if n < 2:
        raise ValueError(f"homeostatic_ei requires at least 2 neurons; got n={n}")
    labels = _homeostatic_ei_cell_type_split(n)
    is_e = jnp.asarray([label == "E" for label in labels])
    n_e = int(is_e.sum())
    n_i = n - n_e

    x0 = jnp.full((n,), d["x0_value"], dtype=jdtype)
    H0 = jnp.full((n,), d["H0_value"], dtype=jdtype)
    source_scale = jnp.full((n,), d["source_scale_value"], dtype=jdtype)
    drive = jnp.where(
        is_e,
        jnp.asarray(d["drive_e_value"], dtype=jdtype),
        jnp.asarray(d["drive_i_value"], dtype=jdtype),
    )
    # G0[i, j] = (per-type value) / (count of that type) for every row i --
    # normalizes total incoming drive so it matches the original 2-neuron
    # circuit's magnitude regardless of population size (1 E + 1 I there).
    col_value = jnp.where(
        is_e,
        jnp.asarray(d["G0_e_value"], dtype=jdtype) / max(n_e, 1),
        jnp.asarray(d["G0_i_value"], dtype=jdtype) / max(n_i, 1),
    )
    G0 = jnp.broadcast_to(col_value[None, :], (n, n))
    # x soft-bound range: inert under bound_mode="minimal" (x stays unbounded
    # there), active under "stable". An explicit declaration wins, else the
    # canonical default (matching make_minimal_ei_params' x_min/x_max).
    _x_min_raw = cfg.emitters[0].get("homeostatic_ei_x_min") if cfg.emitters else None
    _x_max_raw = cfg.emitters[0].get("homeostatic_ei_x_max") if cfg.emitters else None
    if bound_mode == "minimal" and (_x_min_raw is not None or _x_max_raw is not None):
        raise ValueError(
            "homeostatic_ei x_min/x_max are read only under bound_mode='stable'; "
            "bound_mode='minimal' leaves x unbounded, so the declared bounds would be dropped"
        )
    for _label, _raw in (("x_min", _x_min_raw), ("x_max", _x_max_raw)):
        if _raw is not None and not is_finite_real_scalar(_raw):
            raise ValueError(
                f"homeostatic_ei {_label} must be a finite real scalar; got {_raw!r}"
            )
    x_min = float(_x_min_raw) if _x_min_raw is not None else float(d["x_min"])
    x_max = float(_x_max_raw) if _x_max_raw is not None else float(d["x_max"])
    if not x_min < x_max:
        raise ValueError(f"homeostatic_ei needs x_min < x_max; got x_min={x_min}, x_max={x_max}")

    emitter_params = HomeostaticEIParams(
        x0=x0,
        G0=G0,
        H0=H0,
        drive=drive,
        tau_x_ms=jnp.asarray(d["tau_x_ms"], dtype=jdtype),
        tau_G_ms=jnp.asarray(d["tau_G_ms"], dtype=jdtype),
        tau_H_ms=jnp.asarray(d["tau_H_ms"], dtype=jdtype),
        G_min=jnp.asarray(d["G_min"], dtype=jdtype),
        G_max=jnp.asarray(d["G_max"], dtype=jdtype),
        H_min=jnp.asarray(d["H_min"], dtype=jdtype),
        H_max=jnp.asarray(d["H_max"], dtype=jdtype),
        source_scale=source_scale,
        x_min=jnp.asarray(x_min, dtype=jdtype),
        x_max=jnp.asarray(x_max, dtype=jdtype),
        labels=labels,
        activation_rule_name=activation_rule,
        conductance_rule_name=conductance_rule,
        homeostasis_rule_name=homeostasis_rule,
        bound_mode=bound_mode,
    )
    z = jnp.linspace(0.0, 1.0, n, dtype=jdtype) if n > 1 else jnp.zeros((1,), dtype=jdtype)
    positions = jnp.stack([jnp.zeros_like(z), jnp.zeros_like(z), z], axis=1)
    edge_list = _empty_edge_list(jdtype)
    static = _construct_build_static(cfg, geometry_meta=None)
    return Model(
        cfg=cfg,
        params={"emitter": emitter_params, "positions": positions, "edge_list": edge_list},
        static=static,
    )


def _construct_from_configuration(
    cfg: Configuration, *, geometry: "LaminarSourceGeometry | None" = None
) -> Model:
    """Validate a :class:`Configuration` and build a runnable :class:`Model`.

    Raises ``ValueError`` if the configuration is invalid or names an
    unsupported emitter family (only the Izhikevich, homeostatic_ei, adex and
    hh kernels are implemented; an explicitly declared family such as
    ``"lif"``/``"glif"`` fails loudly rather than silently substituting
    Izhikevich). An optional :class:`LaminarSourceGeometry` overrides
    geometry derived from the config. The returned model is a computational
    scaffold; its field/probe outputs are proxy readouts, not calibrated
    physical signals.
    """
    _construct_validate_config(cfg)
    if not (cfg.emitters and cfg.emitters[0].get("family") in ("adex", "hh")):
        for rule in (cfg.metadata.get("circuit") or {}).get("connections", []):
            if isinstance(rule, Mapping) and rule.get("intra_step_rounds") is not None:
                raise ValueError(
                    f"connections(name={rule.get('name')!r}) declares "
                    f"intra_step_rounds={rule.get('intra_step_rounds')!r}: the intra-step "
                    "fixed point is realized on the 'adex' and 'hh' routes only (emitter family "
                    "in ('adex', 'hh')); omit it on this route"
                )
    if not (cfg.emitters and cfg.emitters[0].get("family") == "adex2comp"):
        for rule in (cfg.metadata.get("circuit") or {}).get("connections", []):
            if isinstance(rule, Mapping) and rule.get("target_compartment") is not None:
                raise ValueError(
                    f"connections(name={rule.get('name')!r}) declares "
                    f"target_compartment={rule.get('target_compartment')!r}: compartmental "
                    "routing is realized on emitter family 'adex2comp' only; omit it on this route"
                )
    if cfg.emitters and cfg.emitters[0].get("family") == "homeostatic_ei":
        if geometry is not None:
            raise ValueError(
                f"construct(geometry={geometry!r}) is not realized on the homeostatic_ei route: "
                "positions come from the canonical E/I layout"
            )
        _require_metadata_backend_available(cfg.metadata)
        return _construct_homeostatic_ei_model(cfg)
    if cfg.emitters and cfg.emitters[0].get("family") == "adex":
        if geometry is not None:
            raise ValueError(
                f"construct(geometry={geometry!r}) is not realized on the adex route: "
                "its cells sit at zero positions and no geometry is read"
            )
        return construct_adex_model(cfg)
    if cfg.emitters and cfg.emitters[0].get("family") == "adex2comp":
        if geometry is not None:
            raise ValueError(
                f"construct(geometry={geometry!r}) is not realized on the adex2comp route: "
                "its cells sit at zero positions and no geometry is read"
            )
        from ._construct_adex2comp import construct_adex2comp_model

        return construct_adex2comp_model(cfg)
    if cfg.emitters and cfg.emitters[0].get("family") == "hh":
        if geometry is not None:
            raise ValueError(
                f"construct(geometry={geometry!r}) is not realized on the hh route: "
                "its cells sit at zero positions and no geometry is read"
            )
        return construct_hh_model(cfg)
    if cfg.emitters and cfg.emitters[0].get("family") == "jansen_rit":
        if geometry is not None:
            raise ValueError(
                f"construct(geometry={geometry!r}) is not realized on the jansen_rit route: "
                "its columns sit at zero positions and no geometry is read"
            )
        from ._construct_jansen_rit import construct_jansen_rit_model

        return construct_jansen_rit_model(cfg)
    # An absent gpu/tpu device fails here, not later at simulate() time.
    _require_metadata_backend_available(cfg.metadata)
    net = cfg.networks[0]
    dtype_name_cfg = str(cfg.metadata.get("dtype", "float32"))

    network, positions, geometry_meta, n, _prebuilt_edges = _construct_build_network(
        cfg, net, dtype_name_cfg
    )
    cfg, edge_list = _construct_resolve_edge_list(cfg, network, _prebuilt_edges)
    positions, geometry_meta = _construct_apply_geometry_override(
        geometry, network, positions, geometry_meta, n
    )

    # Canonical-column biophysics: random v0 (always) + deep-E grading and PV<->E
    # local strengthening (laminar columns). Reproducible from cfg seed.
    emitter_params, edge_list = _apply_canonical_biophysics(
        network.params, positions, edge_list, cfg
    )
    if cfg.metadata.get("canonical_biophysics"):
        # cell_params() overrides the deep-E grading of a and d, which ran after it.
        # The plain route builds one unlayered population (geometry_meta None).
        emitter_params = _apply_cell_params(
            emitter_params, emitter_params.labels, (geometry_meta or {}).get("layer_labels"),
            cfg.metadata, emitter_params.a.dtype, _declared_cell_types(cfg),
        )
    # P-048: u0 = b * v0 per cell, once b (cell_params) and v0 (random draw) are realized.
    emitter_params = _apply_default_u0(
        emitter_params, emitter_params.labels, (geometry_meta or {}).get("layer_labels"), cfg.metadata
    )
    network = replace(network, params=emitter_params)

    cfg, edge_list = _construct_compile_connections(
        cfg, network, n, geometry_meta, net, edge_list, positions=positions
    )
    from ._edge_class_storage import (
        audit_edge_list_storage,
        build_declared_mechanism_tau_table,
        build_declared_mechanism_weight_magnitude_table,
        build_declared_scalar_weight_magnitude,
        try_compact_edge_list_class_storage,
    )

    import numpy as _np_sign

    _declared_mech_tau = build_declared_mechanism_tau_table(cfg.metadata)
    _declared_mech_weight = build_declared_mechanism_weight_magnitude_table(cfg.metadata)
    _declared_scalar_weight = build_declared_scalar_weight_magnitude(cfg.metadata)
    _presynaptic_sign = _np_sign.asarray(network.params.sign, dtype=_np_sign.float64)
    edge_list = try_compact_edge_list_class_storage(
        edge_list,
        declared_mechanism_tau_table=_declared_mech_tau,
        presynaptic_sign=_presynaptic_sign,
        declared_mechanism_weight_magnitude_table=_declared_mech_weight,
        declared_scalar_weight_magnitude=_declared_scalar_weight,
    )
    static = _construct_build_static(cfg, geometry_meta)
    static["edge_storage_audit"] = audit_edge_list_storage(
        edge_list, presynaptic_sign=_presynaptic_sign
    )
    _placeholder_w = is_placeholder_dense_W(network.params.W, network.params.n_neurons)
    static["representation"] = {
        "topology_authoritative": "edge_list" if _placeholder_w else "emitter_W",
        "emitter_W_storage": "placeholder" if _placeholder_w else "materialized",
        "dense_W_role": (
            "execution_layout_on_demand" if _placeholder_w else "execution_layout_materialized"
        ),
        "edge_list_role": ("authoritative" if _placeholder_w else "execution_layout_derived"),
    }

    model_params = {"emitter": network.params, "positions": positions, "edge_list": edge_list}
    if geometry_meta is not None and geometry is None:
        # P-066: population z is in mm (fraction * column_height_mm); the model carries the
        # height so project_model_sources can read depth in the same unit.
        model_params["column_height_mm"] = float(cfg.metadata.get("column_height_mm", 1.60))
    return Model(cfg=cfg, params=model_params, static=static)
