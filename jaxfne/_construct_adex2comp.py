"""``construct()`` for the ``adex2comp`` emitter family and kernel-arg helpers.

Mirrors :mod:`jaxfne._construct_adex` additively while enforcing explicit
compartment parameters (Modified D3, Qualification C) and per-rule
``target_compartment`` routing (``"soma"`` or ``"dendrite"``).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ._config import Configuration, _counts_from_fractions, edge_seed_from_metadata
from ._construct_adex import (
    ADEX_CONSUMED,
    ADEX_UNSET_IS_DEFAULT,
    _BUILDER_FLAGS,
    _adex_mechanisms,
    _adex_population,
    _adex_rules,
    _adex_triple_drive_pA,
    _auto_as_edge_list,
    _delay_steps_from_ms_array,
    _matches,
    _runtime_defaults,
    _unconsumed,
    adex_external_drive_kwargs,
)
from ._model import Model
from ._runtime_config import is_real_scalar
from .connectivity import compile_connection_rules
from .emitters_adex import _PARAM_FIELDS as _ADEX_PARAM_FIELDS
from .emitters_adex import make_adex_params
from .emitters_adex2comp import (
    _ADEX2COMP_COMPARTMENT_FIELDS,
    _ADEX2COMP_EXPLICIT_KEYS,
    _ADEX2COMP_MATCHED_KEYS,
    _ADEX2COMP_OPTIONAL_COMPARTMENT_KEYS,
    _ADEX2COMP_PARAM_FIELDS,
    AdEx2CompParams,
    make_adex2comp_explicit_params,
    make_adex2comp_matched_params,
)

ADEX2COMP_CONSUMED = ADEX_CONSUMED + (
    ("Simulation", "axial_source_mode"),
    ("Configuration", "metadata", "circuit", "connections", "*", "target_compartment"),
)


def _refuse_adex2comp_cell_params(cfg: Configuration) -> None:
    """Validate ``cell_params()`` entries for the ``adex2comp`` route."""
    allowed = set(_ADEX2COMP_PARAM_FIELDS)
    for entry in (cfg.metadata.get("circuit") or {}).get("cell_params", []):
        if not isinstance(entry, Mapping):
            raise ValueError(f"cell_params entry must be a mapping; got {entry!r}")
        sel = entry.get("selector")
        if not isinstance(sel, Mapping) or set(sel) != {"cell_type"}:
            raise ValueError(
                "emitter(family='adex2comp') cell_params supports selector={'cell_type': ...} "
                f"only; got selector={sel!r}"
            )
        ctype = sel.get("cell_type")
        if not isinstance(ctype, str) or not ctype:
            raise ValueError(f"cell_params cell_type must be a non-empty string; got {ctype!r}")
        params = entry.get("params")
        if not isinstance(params, Mapping):
            raise ValueError(f"cell_params params must be a mapping; got {params!r}")
        bad_keys = sorted(set(params) - allowed)
        if bad_keys:
            raise ValueError(
                f"emitter(family='adex2comp') cell_params for {ctype!r} has unconsumed keys "
                f"{bad_keys}; supported: {sorted(allowed)}"
            )
        for field, val in params.items():
            if not is_real_scalar(val):
                raise ValueError(
                    f"cell_params({ctype!r}) {field}={val!r} must be a finite real scalar"
                )


def refuse_adex2comp_configuration(cfg: Configuration) -> None:
    """Refuse any ``Configuration`` field not consumed by ``adex2comp``."""
    _refuse_adex2comp_cell_params(cfg)
    raw = dataclasses.asdict(cfg)
    for flag, want in _BUILDER_FLAGS:
        val = (raw.get("metadata") or {}).get(flag)
        if val is not None and val is not want:
            raise ValueError(
                f"Configuration.metadata[{flag!r}]={val!r} is not realized on emitter "
                f"family 'adex2comp' (expected {want!r})"
            )
    defaults = Configuration()
    metadata_default = {**_runtime_defaults(), **defaults.metadata}
    found: list[tuple[tuple, Any]] = []
    for f in dataclasses.fields(Configuration):
        default = metadata_default if f.name == "metadata" else getattr(defaults, f.name)
        value = _auto_as_edge_list(cfg.metadata) if f.name == "metadata" else getattr(cfg, f.name)
        _unconsumed(value, default, ("Configuration", f.name), found)
    # Check against ADEX2COMP_CONSUMED (reuse _matches from _construct_adex)
    unconsumed = [
        (p, v)
        for p, v in found
        if not any(_matches(pat, p) for pat in ADEX2COMP_CONSUMED)
        and not (v is None and any(_matches(pat, p) for pat in ADEX_UNSET_IS_DEFAULT))
    ]
    if unconsumed:
        p, v = unconsumed[0]
        path_str = ".".join(str(x) for x in p)
        raise ValueError(
            f"{path_str}={v!r} is not realized on emitter family 'adex2comp'; leave it at its default"
        )
    # Refuse delay-0 / intra_step_rounds in Phase B (deferred unless requested)
    for rule in (cfg.metadata.get("circuit") or {}).get("connections", []):
        if isinstance(rule, Mapping) and rule.get("intra_step_rounds") is not None:
            raise ValueError(
                f"connections(name={rule.get('name')!r}) intra_step_rounds is not realized "
                "on emitter family 'adex2comp'; use delay_ms > 0"
            )


def refuse_adex2comp_simulation(sim: Any, cfg: Configuration) -> None:
    """Refuse any ``Simulation`` / ``RuntimeConfig`` field not consumed by ``adex2comp``."""
    if getattr(sim, "silence", None) is not None:
        raise ValueError("Simulation.silence is not realized on emitter family 'adex2comp'")
    if getattr(sim, "replace", None) is not None:
        raise ValueError("Simulation.replace is not realized on emitter family 'adex2comp'")
    if getattr(sim, "edge_gain", None) is not None:
        raise ValueError("Simulation.edge_gain is not realized on emitter family 'adex2comp'")
    if getattr(sim, "source_feedback", None) is not None:
        raise ValueError("Simulation.source_feedback is not realized on emitter family 'adex2comp'")
    rt = sim.resolved_runtime
    if str(getattr(rt, "recurrent_backend", "auto")) not in ("auto", "edge_list"):
        raise ValueError(
            f"RuntimeConfig.recurrent_backend={rt.recurrent_backend!r} is not realized on "
            "emitter family 'adex2comp'; use 'auto' or 'edge_list'"
        )
    if str(getattr(rt, "edge_delivery", "ring")) not in ("ring", "all_edges", "event"):
        raise ValueError(
            f"RuntimeConfig.edge_delivery={rt.edge_delivery!r} is not realized on 'adex2comp'"
        )
    if isinstance(sim.poisson_drive, (list, tuple)):
        if len(sim.poisson_drive) != 1:
            raise ValueError(
                "Simulation.poisson_drive multi-entry lists are not realized on 'adex2comp'; "
                "pass a single drive mapping"
            )
    if getattr(sim, "axial_source_mode", None) is not None and not bool(sim.record_sources):
        raise ValueError(
            "Simulation(axial_source_mode=...) requires record_sources=True"
        )


def _split_somatic_and_compartment_fields(
    mapping: Mapping[str, Any], where: str
) -> tuple[dict[str, float], dict[str, float]]:
    """Split a param dict into somatic AdEx fields and compartment fields."""
    soma: dict[str, float] = {}
    comp: dict[str, float] = {}
    comp_set = set(_ADEX2COMP_COMPARTMENT_FIELDS)
    soma_set = set(_ADEX_PARAM_FIELDS)
    for k, v in mapping.items():
        if not is_real_scalar(v):
            raise ValueError(f"{where}: {k}={v!r} must be a finite real scalar")
        if k in comp_set:
            comp[k] = float(v)
        elif k in soma_set:
            soma[k] = float(v)
        else:
            raise ValueError(f"{where}: unknown parameter {k!r}")
    return soma, comp


def _build_adex2comp_params_from_neuron_dicts(
    labels: tuple[str, ...],
    soma_overrides: Mapping[str, Mapping[str, float]],
    per_neuron_comp: Sequence[dict[str, float]],
    dtype: Any,
) -> AdEx2CompParams:
    """Build per-neuron :class:`AdEx2CompParams` requiring explicit compartment params."""
    base = make_adex_params(labels, overrides=soma_overrides)
    n = len(labels)
    cs = np.empty(n, dtype=np.float64)
    cd = np.empty(n, dtype=np.float64)
    gls = np.empty(n, dtype=np.float64)
    gld = np.empty(n, dtype=np.float64)
    els = np.empty(n, dtype=np.float64)
    eld = np.empty(n, dtype=np.float64)
    gc = np.empty(n, dtype=np.float64)
    glexp = np.empty(n, dtype=np.float64)

    matched_set = set(_ADEX2COMP_MATCHED_KEYS)
    explicit_set = set(_ADEX2COMP_EXPLICIT_KEYS)
    optional_set = set(_ADEX2COMP_OPTIONAL_COMPARTMENT_KEYS)

    modes_seen: set[str] = set()
    for i in range(n):
        cdict = per_neuron_comp[i]
        keys = set(cdict)
        has_matched = bool(keys & matched_set)
        has_explicit = bool(keys & (explicit_set | optional_set))
        if has_matched and has_explicit:
            raise ValueError(
                f"neuron {i} ({labels[i]!r}) mixes matched-partition keys "
                f"{sorted(keys & matched_set)} with explicit compartment keys "
                f"{sorted(keys & (explicit_set | optional_set))}; declare one parameterization"
            )
        if has_matched:
            missing = sorted(matched_set - keys)
            if missing:
                raise ValueError(
                    f"neuron {i} ({labels[i]!r}) matched-partition parameterization requires "
                    f"explicit {sorted(matched_set)}; missing {missing}"
                )
            p_i = make_adex2comp_matched_params(
                make_adex_params([labels[i]], overrides={labels[i]: dict(soma_overrides.get(labels[i], {}))}),
                alpha_soma=cdict["alpha_soma"],
                g_c_nS=cdict["g_c_nS"],
            )
            modes_seen.add("matched_partition")
        elif has_explicit:
            missing = sorted(explicit_set - keys)
            if missing:
                raise ValueError(
                    f"neuron {i} ({labels[i]!r}) explicit compartment parameterization requires "
                    f"{sorted(explicit_set)}; missing {missing}"
                )
            p_i = make_adex2comp_explicit_params(
                [labels[i]],
                Cs_pF=cdict["Cs_pF"],
                Cd_pF=cdict["Cd_pF"],
                gLs_nS=cdict["gLs_nS"],
                gLd_nS=cdict["gLd_nS"],
                gc_nS=cdict["gc_nS"],
                ELs_mV=cdict.get("ELs_mV"),
                ELd_mV=cdict.get("ELd_mV"),
                gL_exp_nS=cdict.get("gL_exp_nS"),
                overrides={labels[i]: dict(soma_overrides.get(labels[i], {}))},
            )
            modes_seen.add("explicit_compartment")
        else:
            raise ValueError(
                f"neuron {i} ({labels[i]!r}) declares no compartment parameters; "
                "emitter family 'adex2comp' requires explicit compartment parameters "
                "(either alpha_soma + g_c_nS, or Cs_pF + Cd_pF + gLs_nS + gLd_nS + gc_nS)"
            )
        cs[i] = float(p_i.Cs_pF[0])
        cd[i] = float(p_i.Cd_pF[0])
        gls[i] = float(p_i.gLs_nS[0])
        gld[i] = float(p_i.gLd_nS[0])
        els[i] = float(p_i.ELs_mV[0])
        eld[i] = float(p_i.ELd_mV[0])
        gc[i] = float(p_i.gc_nS[0])
        glexp[i] = float(p_i.gL_exp_nS[0])

    mode = next(iter(modes_seen)) if len(modes_seen) == 1 else "explicit_compartment"
    return AdEx2CompParams(
        Cs_pF=jnp.asarray(cs, dtype),
        Cd_pF=jnp.asarray(cd, dtype),
        gLs_nS=jnp.asarray(gls, dtype),
        gLd_nS=jnp.asarray(gld, dtype),
        ELs_mV=jnp.asarray(els, dtype),
        ELd_mV=jnp.asarray(eld, dtype),
        gc_nS=jnp.asarray(gc, dtype),
        gL_exp_nS=jnp.asarray(glexp, dtype),
        VT_mV=jnp.asarray(base.VT_mV, dtype),
        Delta_mV=jnp.asarray(base.Delta_mV, dtype),
        Vreset_mV=jnp.asarray(base.Vreset_mV, dtype),
        tauw_ms=jnp.asarray(base.tauw_ms, dtype),
        a_nS=jnp.asarray(base.a_nS, dtype),
        b_pA=jnp.asarray(base.b_pA, dtype),
        Tref_ms=jnp.asarray(base.Tref_ms, dtype),
        Vpeak_mV=jnp.asarray(base.Vpeak_mV, dtype),
        labels=labels,
        parameterization_mode=mode,
    )


def construct_adex2comp_model(
    cfg: Configuration,
    *,
    neuron_rows: "Sequence[dict] | None" = None,
    positions: Any = None,
    param_overrides: "Mapping[tuple[str, str, str], Mapping[str, float]] | None" = None,
) -> Model:
    """Build a :class:`Model` for the ``adex2comp`` family."""
    from ._construct_core import _construct_build_static

    refuse_adex2comp_configuration(cfg)
    if (neuron_rows is None) != (positions is None):
        raise ValueError(
            "neuron_rows and positions come as a harvested pair; pass both or neither"
        )
    if param_overrides is not None and neuron_rows is None:
        raise ValueError(
            "param_overrides needs the harvested neuron_rows it overrides; pass both or neither"
        )
    emitter = cfg.emitters[0]
    decay = emitter.get("adex_decay")
    if decay is None:
        raise ValueError(
            "emitter(family='adex2comp') needs adex_decay ('exp' or 'euler'): the kernel has no default"
        )
    step_order = emitter.get("adex_step_order")
    step_order = "default" if step_order is None else step_order

    n, labels = _adex_population(cfg)
    dtype_name = str(cfg.metadata.get("dtype", "float32"))
    jdtype = jnp.dtype(dtype_name)
    mechanisms = list((cfg.metadata.get("circuit") or {}).get("mechanisms", []))
    receptor_names, receptor_tau, receptor_reversal = _adex_mechanisms(cfg)
    rules = _adex_rules(cfg, receptor_names)
    network_name = cfg.networks[0].get("name") if cfg.networks else None

    # Harvest per-cell-type cell_params overrides
    type_soma_overrides: dict[str, dict[str, float]] = {}
    type_comp_overrides: dict[str, dict[str, float]] = {}
    for entry in (cfg.metadata.get("circuit") or {}).get("cell_params", []):
        ctype = str(entry["selector"]["cell_type"])
        soma_d, comp_d = _split_somatic_and_compartment_fields(
            entry["params"], where=f"cell_params({ctype!r})"
        )
        if soma_d:
            type_soma_overrides.setdefault(ctype, {}).update(soma_d)
        if comp_d:
            type_comp_overrides.setdefault(ctype, {}).update(comp_d)

    if neuron_rows is None:
        rows = [
            {"neuron_id": i, "area": "adex2comp", "layer": "adex2comp", "cell_type": labels[i]}
            for i in range(n)
        ]
        area_names = ["adex2comp"]
        layer_names = ["adex2comp"]
        model_positions = jnp.zeros((n, 3), dtype=jdtype)
        per_neuron_comp = [dict(type_comp_overrides.get(labels[i], {})) for i in range(n)]
    else:
        rows = [dict(row) for row in neuron_rows]
        if len(rows) != n:
            raise ValueError(
                f"neuron_rows holds {len(rows)} rows but network(n={n}); pass the harvested pair unchanged"
            )
        labels = tuple(str(row["cell_type"]) for row in rows)
        net = cfg.networks[0] if cfg.networks else {}
        want = _counts_from_fractions(n, dict(net.get("cell_types") or {}))
        from collections import Counter as _Counter

        want_labels = [lab for lab, count in want.items() for _ in range(count)]
        if _Counter(labels) != _Counter(want_labels):
            raise ValueError(
                "neuron_rows cell types disagree with network(cell_types=...): "
                f"{sorted(set(labels))} vs {sorted(set(want))}"
            )
        area_names = sorted({str(row["area"]) for row in rows})
        layer_names = sorted({str(row["layer"]) for row in rows})
        model_positions = jnp.asarray(np.asarray(positions, dtype=np.float64).reshape(n, 3))
        per_neuron_comp = [dict(type_comp_overrides.get(labels[i], {})) for i in range(n)]
        if param_overrides:
            for i, row in enumerate(rows):
                triple = (str(row["area"]), str(row["layer"]), str(row["cell_type"]))
                if triple in param_overrides:
                    soma_d, comp_d = _split_somatic_and_compartment_fields(
                        param_overrides[triple], where=f"emitter_params{triple}"
                    )
                    if soma_d:
                        type_soma_overrides.setdefault(str(row["cell_type"]), {}).update(soma_d)
                    if comp_d:
                        per_neuron_comp[i].update(comp_d)

    params = _build_adex2comp_params_from_neuron_dicts(
        labels, type_soma_overrides, per_neuron_comp, jdtype
    )

    edge_seed = edge_seed_from_metadata(cfg.metadata)
    triple_drive = _adex_triple_drive_pA(
        cfg.metadata, rows, tuple(sorted(set(labels)))
    )
    result = compile_connection_rules(
        rows, rules, mechanisms, seed=edge_seed, dtype=dtype_name,
        allow_intra_step_rounds=False,
    )
    rule_comp = np.array(
        [1 if r.get("target_compartment") == "dendrite" else 0 for r in rules],
        dtype=np.int32,
    )
    rule_ids = np.asarray(result.edge_rule_id, dtype=np.int64)
    edge_compartment = rule_comp[rule_ids] if rule_ids.size else np.zeros((0,), dtype=np.int32)

    static = _construct_build_static(cfg, geometry_meta=None)
    static["neuron_metadata"] = rows
    static["neuron_metadata_summary"] = {
        "n_rows": n,
        "areas": area_names,
        "layers": layer_names,
        "cell_types": sorted(set(labels)),
    }
    is_x64 = dtype_name == "float64" and bool(jax.config.read("jax_enable_x64"))
    edge_float_dtype = np.float64 if is_x64 else np.float32
    idx_dtype = np.int32 if n < 2_147_483_648 else np.int64
    static["adex2comp"] = {
        "pre": np.asarray(result.edge_pre, dtype=idx_dtype),
        "post": np.asarray(result.edge_post, dtype=idx_dtype),
        "weight_nS": np.asarray(result.edge_weight, dtype=edge_float_dtype),
        "receptor": np.asarray(result.edge_mechanism, dtype=idx_dtype),
        "edge_compartment": edge_compartment,
        "delay_ms": np.asarray(result.edge_delay_ms, dtype=np.float64),
        "rules": [(str(r.get("name")), float(r["delay_ms"]), r.get("target_compartment") or "soma") for r in rules],
        "rule_id": np.asarray(result.edge_rule_id, dtype=idx_dtype),
        "network": None if network_name is None else str(network_name),
        "receptor_names": tuple(receptor_names),
        "receptor_reversal_mV": receptor_reversal,
        "receptor_tau_ms": receptor_tau,
        "decay": str(decay),
        "step_order": str(step_order),
        "edge_seed": int(edge_seed),
        "triple_drive_pA": (
            None if triple_drive is None
            else np.asarray(triple_drive, dtype=np.float64)
        ),
    }
    return Model(
        cfg=cfg,
        params={
            "emitter": params,
            "positions": model_positions,
            "edge_list": None,
        },
        static=static,
    )


def adex2comp_kernel_args(model: Model, dt_ms: float, dtype: str | None = None) -> dict[str, Any]:
    """Assemble keyword arguments for :func:`simulate_adex2comp` from ``model``."""
    static = model.static["adex2comp"]
    params = model.params["emitter"]
    if dtype is not None:
        jdtype = jnp.dtype(dtype)
        params = AdEx2CompParams(*(
            jnp.asarray(v, jdtype) if isinstance(v, jax.Array) else v
            for v in params
        ))
    delay_ms = np.asarray(static["delay_ms"], dtype=np.float64)
    delay_steps = (
        _delay_steps_from_ms_array(delay_ms, float(dt_ms))
        if delay_ms.size
        else np.zeros((0,), dtype=np.int32)
    )
    kwargs: dict[str, Any] = {
        "params": params,
        "edge_pre": static["pre"],
        "edge_post": static["post"],
        "edge_weight_nS": static["weight_nS"],
        "edge_receptor": static["receptor"],
        "edge_compartment": static["edge_compartment"],
        "edge_delay_steps": delay_steps,
        "receptor_reversal_mV": static["receptor_reversal_mV"],
        "receptor_tau_ms": static["receptor_tau_ms"],
        "decay": static["decay"],
        "step_order": static["step_order"],
    }
    if static.get("triple_drive_pA") is not None:
        td = np.asarray(static["triple_drive_pA"], dtype=np.float64)
        kwargs["I_ext_s_pA"] = jnp.asarray(td, jnp.asarray(params.Cs_pF).dtype)
    return kwargs


def adex2comp_external_drive_kwargs(model: Model, sim: Any) -> dict[str, Any]:
    """Build external drive kwargs for :func:`simulate_adex2comp`, supporting ``target_compartment``."""
    if sim.poisson_drive is None:
        return {}
    raw_drive = sim.poisson_drive
    ext_comp = 0
    if isinstance(raw_drive, Mapping) and "target_compartment" in raw_drive:
        tc = raw_drive["target_compartment"]
        if tc not in ("soma", "dendrite"):
            raise ValueError(
                f"poisson_drive['target_compartment'] must be 'soma' or 'dendrite'; got {tc!r}"
            )
        ext_comp = 1 if tc == "dendrite" else 0
        cleaned = {k: v for k, v in raw_drive.items() if k != "target_compartment"}
        sim_proxy = dataclasses.replace(sim, poisson_drive=cleaned)
    elif isinstance(raw_drive, (list, tuple)):
        if len(raw_drive) == 1 and isinstance(raw_drive[0], Mapping) and "target_compartment" in raw_drive[0]:
            tc = raw_drive[0]["target_compartment"]
            if tc not in ("soma", "dendrite"):
                raise ValueError(
                    f"poisson_drive['target_compartment'] must be 'soma' or 'dendrite'; got {tc!r}"
                )
            ext_comp = 1 if tc == "dendrite" else 0
            cleaned = {k: v for k, v in raw_drive[0].items() if k != "target_compartment"}
            sim_proxy = dataclasses.replace(sim, poisson_drive=[cleaned])
        else:
            sim_proxy = sim
    else:
        sim_proxy = sim

    # Temporarily view static["adex2comp"] under "adex" for shared drive helper
    model_proxy = dataclasses.replace(model, static={**model.static, "adex": model.static["adex2comp"]})
    kw = adex_external_drive_kwargs(model_proxy, sim_proxy)
    if kw:
        kw["ext_comp"] = ext_comp
    return kw
