"""``construct()`` for the ``adex2comp`` emitter family and kernel-arg helpers.

Mirrors :mod:`jaxfne._construct_adex` additively while enforcing explicit
compartment parameters (Modified D3, Qualification C) and per-rule
``target_compartment`` routing (``"soma"`` or ``"dendrite"``).
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ._config import Configuration, _counts_from_fractions, edge_seed_from_metadata
from ._construct_adex import (
    _BUILDER_FLAGS,
    ADEX_CONSUMED,
    _adex_mechanisms,
    _adex_population,
    _adex_rules,
    _adex_triple_drive_pA,
    _auto_as_edge_list,
    _delay_steps_from_ms_array,
    _refuse,
    _runtime_defaults,
    _unconsumed,
    adex_external_drive_kwargs,
)
from ._model import Model
from ._runtime_config import is_finite_real_scalar, refuse_float64_without_x64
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
)
from .paradigm import _contains_bool_leaf, _require_non_bool_int

_ADEX2COMP_UNSUPPORTED = frozenset({
    ("Simulation", "silence"),
    ("Simulation", "replace"),
    ("Simulation", "edge_gain"),
    ("Simulation", "source_feedback"),
    ("Configuration", "metadata", "circuit", "connections", "*", "intra_step_rounds"),
})

ADEX2COMP_CONSUMED = tuple(
    p for p in ADEX_CONSUMED if p not in _ADEX2COMP_UNSUPPORTED
) + (
    ("Simulation", "axial_source_mode"),
    ("Simulation", "record_sources"),
    ("Simulation", "seed"),
    ("RuntimeConfig", "dtype"),
    ("Configuration", "metadata", "dtype"),
    ("Configuration", "metadata", "circuit", "connections", "*", "target_compartment"),
)


# Shared walker/refusal helpers imported from _construct_adex.py.


def _refuse_adex2comp_cell_params(cfg: Configuration) -> None:
    """Validate ``cell_params()`` entries for the ``adex2comp`` route."""
    allowed = set(_ADEX2COMP_PARAM_FIELDS)
    net = cfg.networks[0] if cfg.networks else {}
    declared_types = set((net.get("cell_types") or {}).keys())
    seen: set[tuple[str, str]] = set()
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
        if declared_types and ctype not in declared_types:
            raise ValueError(
                f"cell_params names cell type {ctype!r}, which network(cell_types=...) "
                "does not declare"
            )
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
            if not is_finite_real_scalar(val):
                raise ValueError(
                    f"cell_params({ctype!r}) {field}={val!r} must be a finite real scalar"
                )
            fval = float(val)
            if field in ("C_pF", "gL_nS", "tauw_ms", "Cs_pF", "gLs_nS") and not fval > 0.0:
                raise ValueError(f"cell_params({ctype!r}) {field}={val!r} must be > 0")
            if field in ("Tref_ms", "Delta_mV", "Cd_pF", "gLd_nS", "gc_nS", "g_c_nS", "gL_exp_nS") and not fval >= 0.0:
                raise ValueError(f"cell_params({ctype!r}) {field}={val!r} must be >= 0")
            if field == "alpha_soma" and not (0.0 < fval <= 1.0):
                raise ValueError(f"cell_params({ctype!r}) alpha_soma={val!r} must be in (0, 1]")
            if (ctype, str(field)) in seen:
                raise ValueError(
                    f"cell_params repeats {field!r} for cell type {ctype!r}: "
                    "one cell_params entry per (cell_type, field)"
                )
            seen.add((ctype, str(field)))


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
        _unconsumed(value, default, ("Configuration", f.name), found, consumed=ADEX2COMP_CONSUMED)
    if found:
        _refuse(*found[0], family="adex2comp")


def refuse_adex2comp_simulation(sim: Any, cfg: Configuration) -> None:
    """Refuse any ``Simulation`` / ``RuntimeConfig`` field not consumed by ``adex2comp``."""
    from ._runtime_config import RuntimeConfig
    from ._signals import Simulation

    defaults = Simulation()
    found: list[tuple[tuple, Any]] = []
    for f in dataclasses.fields(Simulation):
        _unconsumed(
            getattr(sim, f.name),
            getattr(defaults, f.name),
            ("Simulation", f.name),
            found,
            consumed=ADEX2COMP_CONSUMED,
        )
    if sim.runtime is not None:
        runtime_defaults = _runtime_defaults()
        runtime_values = _auto_as_edge_list(
            {f.name: getattr(sim.runtime, f.name) for f in dataclasses.fields(RuntimeConfig)}
        )
        for f in dataclasses.fields(RuntimeConfig):
            _unconsumed(
                runtime_values[f.name],
                runtime_defaults[f.name],
                ("RuntimeConfig", f.name),
                found,
                consumed=ADEX2COMP_CONSUMED,
            )
    if found:
        _refuse(*found[0], family="adex2comp")
    for key, want in (("dt_ms", sim.dt_ms), ("duration_ms", sim.duration_ms)):
        have = cfg.metadata.get(key)
        if have is not None:
            if not is_finite_real_scalar(have):
                raise ValueError(
                    f"runtime({key}={have!r}) must be a finite real scalar"
                )
            if float(have) != float(want):
                raise ValueError(
                    f"runtime({key}={have!r}) conflicts with Simulation({key}={want!r}): "
                    f"set {key} on Simulation only"
                )
    rt = sim.resolved_runtime
    sim_seed = _require_non_bool_int(sim.seed, "Simulation.seed")
    if sim_seed != 0 and not bool(getattr(rt, "enable_hdp", False)):
        raise ValueError(
            "Simulation.seed is not consumed on emitter family 'adex2comp' when enable_hdp=False; "
            "set poisson_drive['seed'] for drive RNG or enable_hdp=True"
        )
    cfg_dtype = str(cfg.metadata.get("dtype", "float32"))
    rt_dtype = str(getattr(rt, "dtype", "float32"))
    if sim.runtime is not None and rt_dtype != cfg_dtype:
        raise ValueError(
            f"RuntimeConfig(dtype={rt_dtype!r}) conflicts with Configuration dtype={cfg_dtype!r}; "
            "set dtype at Configuration/RuntimeConfiguration construction time"
        )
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
        raise ValueError(
            "Simulation.poisson_drive lists are not realized on 'adex2comp'; "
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
        if not is_finite_real_scalar(v):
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
    per_neuron_soma: Sequence[Mapping[str, float]],
    per_neuron_comp: Sequence[Mapping[str, float]],
    dtype: Any,
) -> AdEx2CompParams:
    """Build per-neuron :class:`AdEx2CompParams` in vectorized NumPy arrays, requiring explicit compartment params."""
    base = make_adex_params(labels)
    n = len(labels)
    soma_cols: dict[str, np.ndarray] = {
        field: np.asarray(getattr(base, field), dtype=np.float64).copy()
        for field in _ADEX_PARAM_FIELDS
    }
    for i, sdict in enumerate(per_neuron_soma):
        for field, val in sdict.items():
            fval = float(val)
            if not math.isfinite(fval):
                raise ValueError(f"neuron {i} ({labels[i]!r}) {field}={val!r} must be finite")
            if field in ("C_pF", "gL_nS", "tauw_ms") and not fval > 0.0:
                raise ValueError(f"neuron {i} ({labels[i]!r}) {field}={val!r} must be > 0")
            if field in ("Tref_ms", "Delta_mV") and not fval >= 0.0:
                raise ValueError(f"neuron {i} ({labels[i]!r}) {field}={val!r} must be >= 0")
            soma_cols[field][i] = fval

    # Validate Vpeak_mV > EL_mV where Vpeak_mV is finite
    el_arr = soma_cols["EL_mV"]
    vp_arr = soma_cols["Vpeak_mV"]
    bad_vp = np.flatnonzero(np.isfinite(vp_arr) & (vp_arr <= el_arr))
    if bad_vp.size:
        idx = int(bad_vp[0])
        raise ValueError(
            f"neuron {idx} ({labels[idx]!r}) Vpeak_mV={float(vp_arr[idx])} must be > EL_mV={float(el_arr[idx])}"
        )

    c_tot = soma_cols["C_pF"]
    gl_tot = soma_cols["gL_nS"]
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
            alpha = float(cdict["alpha_soma"])
            gc_val = float(cdict["g_c_nS"])
            if not math.isfinite(alpha) or alpha <= 0.0 or alpha > 1.0:
                raise ValueError(f"neuron {i} ({labels[i]!r}) alpha_soma={alpha!r} must be in (0, 1]")
            if not math.isfinite(gc_val) or gc_val < 0.0:
                raise ValueError(f"neuron {i} ({labels[i]!r}) g_c_nS={gc_val!r} must be >= 0")
            if alpha >= 1.0:
                if gc_val != 0.0:
                    raise ValueError(
                        f"neuron {i} ({labels[i]!r}) alpha_soma == 1.0 requires g_c_nS == 0.0; "
                        f"got g_c_nS={gc_val!r}"
                    )
                cs[i] = c_tot[i]
                cd[i] = 0.0
                gls[i] = gl_tot[i]
                gld[i] = 0.0
                gc[i] = 0.0
            else:
                cs[i] = alpha * c_tot[i]
                cd[i] = (1.0 - alpha) * c_tot[i]
                gls[i] = alpha * gl_tot[i]
                gld[i] = (1.0 - alpha) * gl_tot[i]
                gc[i] = gc_val
            els[i] = el_arr[i]
            eld[i] = el_arr[i]
            glexp[i] = gl_tot[i]
            modes_seen.add("matched_partition")
        elif has_explicit:
            missing = sorted(explicit_set - keys)
            if missing:
                raise ValueError(
                    f"neuron {i} ({labels[i]!r}) explicit compartment parameterization requires "
                    f"{sorted(explicit_set)}; missing {missing}"
                )
            cs_i = float(cdict["Cs_pF"])
            cd_i = float(cdict["Cd_pF"])
            gls_i = float(cdict["gLs_nS"])
            gld_i = float(cdict["gLd_nS"])
            gc_i = float(cdict["gc_nS"])
            els_i = el_arr[i] if cdict.get("ELs_mV") is None else float(cdict["ELs_mV"])
            eld_i = el_arr[i] if cdict.get("ELd_mV") is None else float(cdict["ELd_mV"])
            glexp_i = (gls_i + gld_i) if cdict.get("gL_exp_nS") is None else float(cdict["gL_exp_nS"])
            if not math.isfinite(cs_i) or cs_i <= 0.0:
                raise ValueError(f"neuron {i} ({labels[i]!r}) Cs_pF={cs_i!r} must be > 0")
            if not math.isfinite(cd_i) or cd_i < 0.0:
                raise ValueError(f"neuron {i} ({labels[i]!r}) Cd_pF={cd_i!r} must be >= 0")
            if not math.isfinite(gls_i) or gls_i <= 0.0:
                raise ValueError(f"neuron {i} ({labels[i]!r}) gLs_nS={gls_i!r} must be > 0")
            if not math.isfinite(gld_i) or gld_i < 0.0:
                raise ValueError(f"neuron {i} ({labels[i]!r}) gLd_nS={gld_i!r} must be >= 0")
            if not math.isfinite(els_i):
                raise ValueError(f"neuron {i} ({labels[i]!r}) ELs_mV={els_i!r} must be finite")
            if np.isfinite(vp_arr[i]) and vp_arr[i] <= els_i:
                raise ValueError(
                    f"neuron {i} ({labels[i]!r}) Vpeak_mV={float(vp_arr[i])} must be > ELs_mV={els_i}"
                )
            if not math.isfinite(eld_i):
                raise ValueError(f"neuron {i} ({labels[i]!r}) ELd_mV={eld_i!r} must be finite")
            if not math.isfinite(gc_i) or gc_i < 0.0:
                raise ValueError(f"neuron {i} ({labels[i]!r}) gc_nS={gc_i!r} must be >= 0")
            if not math.isfinite(glexp_i) or glexp_i < 0.0:
                raise ValueError(f"neuron {i} ({labels[i]!r}) gL_exp_nS={glexp_i!r} must be >= 0")
            if cd_i == 0.0 and (gld_i != 0.0 or gc_i != 0.0):
                raise ValueError(
                    f"neuron {i} ({labels[i]!r}) Cd_pF == 0.0 requires gLd_nS == 0.0 and gc_nS == 0.0"
                )
            cs[i] = cs_i
            cd[i] = cd_i
            gls[i] = gls_i
            gld[i] = gld_i
            els[i] = els_i
            eld[i] = eld_i
            gc[i] = gc_i
            glexp[i] = glexp_i
            modes_seen.add("explicit_compartment")
        else:
            raise ValueError(
                f"neuron {i} ({labels[i]!r}) declares no compartment parameters; "
                "emitter family 'adex2comp' requires explicit compartment parameters "
                "(either alpha_soma + g_c_nS, or Cs_pF + Cd_pF + gLs_nS + gLd_nS + gc_nS)"
            )

    def _checked_cast(name: str, arr: np.ndarray, *, pos: bool = False, nonneg: bool = False, allow_nan: bool = False) -> jax.Array:
        out = jnp.asarray(arr, dtype)
        out_np = np.asarray(out, dtype=np.float64)
        if allow_nan:
            if bool(np.any(np.isinf(out_np))) or bool(np.any(np.isfinite(arr) & ~np.isfinite(out_np))):
                raise ValueError(f"{name} becomes non-finite after cast to {dtype}")
        elif not bool(np.all(np.isfinite(out_np))):
            raise ValueError(f"{name} becomes non-finite after cast to {dtype}")
        if pos and bool(np.any(out_np <= 0.0)):
            raise ValueError(f"{name} becomes <= 0 after cast to {dtype}")
        if nonneg and bool(np.any(out_np < 0.0)):
            raise ValueError(f"{name} becomes < 0 after cast to {dtype}")
        return out

    mode = next(iter(modes_seen)) if len(modes_seen) == 1 else "explicit_compartment"
    return AdEx2CompParams(
        Cs_pF=_checked_cast("Cs_pF", cs, pos=True),
        Cd_pF=_checked_cast("Cd_pF", cd, nonneg=True),
        gLs_nS=_checked_cast("gLs_nS", gls, pos=True),
        gLd_nS=_checked_cast("gLd_nS", gld, nonneg=True),
        ELs_mV=_checked_cast("ELs_mV", els),
        ELd_mV=_checked_cast("ELd_mV", eld),
        gc_nS=_checked_cast("gc_nS", gc, nonneg=True),
        gL_exp_nS=_checked_cast("gL_exp_nS", glexp, nonneg=True),
        VT_mV=_checked_cast("VT_mV", soma_cols["VT_mV"]),
        Delta_mV=_checked_cast("Delta_mV", soma_cols["Delta_mV"], nonneg=True),
        Vreset_mV=_checked_cast("Vreset_mV", soma_cols["Vreset_mV"]),
        tauw_ms=_checked_cast("tauw_ms", soma_cols["tauw_ms"], pos=True),
        a_nS=_checked_cast("a_nS", soma_cols["a_nS"]),
        b_pA=_checked_cast("b_pA", soma_cols["b_pA"]),
        Tref_ms=_checked_cast("Tref_ms", soma_cols["Tref_ms"], nonneg=True),
        Vpeak_mV=_checked_cast("Vpeak_mV", soma_cols["Vpeak_mV"], allow_nan=True),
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
    refuse_float64_without_x64(dtype_name)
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
        per_neuron_soma = [dict(type_soma_overrides.get(labels[i], {})) for i in range(n)]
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
        if _contains_bool_leaf(positions):
            raise ValueError("positions must contain finite real numbers, not booleans")
        pos_raw = np.asarray(positions)
        if (
            pos_raw.dtype == np.bool_
            or not np.issubdtype(pos_raw.dtype, np.number)
            or np.issubdtype(pos_raw.dtype, np.complexfloating)
        ):
            raise ValueError(f"positions must contain finite real numbers; got dtype {pos_raw.dtype}")
        pos_f64 = np.asarray(pos_raw, dtype=np.float64)
        if not bool(np.all(np.isfinite(pos_f64))):
            raise ValueError("positions must contain finite real numbers")
        model_positions = jnp.asarray(pos_f64.reshape(n, 3), dtype=jdtype)
        if not bool(jnp.all(jnp.isfinite(model_positions))):
            raise ValueError(f"positions become non-finite after cast to {jdtype}")
        per_neuron_soma = [dict(type_soma_overrides.get(labels[i], {})) for i in range(n)]
        per_neuron_comp = [dict(type_comp_overrides.get(labels[i], {})) for i in range(n)]
        if param_overrides is not None:
            if not isinstance(param_overrides, Mapping):
                raise ValueError(
                    f"param_overrides {param_overrides!r} is not realized: it takes "
                    "a mapping of (area, layer, cell_type) triple to {field: value}"
                )
            triple_index: dict[tuple[str, str, str], list[int]] = {}
            for i, row in enumerate(rows):
                triple = (str(row["area"]), str(row["layer"]), str(row["cell_type"]))
                triple_index.setdefault(triple, []).append(i)
            for key, fields in param_overrides.items():
                triple_k: tuple[str, str, str] | None = None
                if isinstance(key, (tuple, list)) and len(key) == 3:
                    try:
                        triple_k = (str(key[0]), str(key[1]), str(key[2]))
                    except (TypeError, ValueError):
                        triple_k = None
                if triple_k is None:
                    raise ValueError(
                        f"param_overrides key {key!r} is not realized: it takes an "
                        "(area, layer, cell_type) triple"
                    )
                if not isinstance(fields, Mapping):
                    raise ValueError(
                        f"param_overrides[{key!r}] {fields!r} is not realized: it takes "
                        "a mapping of AdEx2Comp field name to value"
                    )
                matched = triple_index.get(triple_k, [])
                if not matched:
                    raise ValueError(
                        f"param_overrides[{key!r}] is not realized: it matches no neuron "
                        "of the harvested population"
                    )
                soma_d, comp_d = _split_somatic_and_compartment_fields(
                    fields, where=f"emitter_params{triple_k}"
                )
                for idx in matched:
                    if soma_d:
                        per_neuron_soma[idx].update(soma_d)
                    if comp_d:
                        per_neuron_comp[idx].update(comp_d)

    params = _build_adex2comp_params_from_neuron_dicts(
        labels, per_neuron_soma, per_neuron_comp, jdtype
    )

    edge_seed = edge_seed_from_metadata(cfg.metadata)
    triple_drive = _adex_triple_drive_pA(
        cfg.metadata, rows, tuple(sorted(set(labels)))
    )
    result = compile_connection_rules(
        rows, rules, mechanisms, seed=edge_seed, dtype=dtype_name,
        allow_intra_step_rounds=False,
    )
    for r in rules:
        tc = r.get("target_compartment")
        if tc not in (None, "soma", "dendrite"):
            raise ValueError(
                f"connections(name={r.get('name')!r}) target_compartment must be "
                f"'soma', 'dendrite', or None; got {tc!r}"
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
    if not is_finite_real_scalar(dt_ms) or float(dt_ms) <= 0.0:
        raise ValueError(f"dt_ms must be finite and > 0; got {dt_ms!r}")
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
        "edge_pre": static["pre"].copy(),
        "edge_post": static["post"].copy(),
        "edge_weight_nS": static["weight_nS"].copy(),
        "edge_receptor": static["receptor"].copy(),
        "edge_compartment": static["edge_compartment"].copy(),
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
    else:
        sim_proxy = sim

    # Temporarily view static["adex2comp"] under "adex" for shared drive helper
    model_proxy = dataclasses.replace(model, static={**model.static, "adex": model.static["adex2comp"]})
    kw = adex_external_drive_kwargs(model_proxy, sim_proxy)
    if kw:
        kw["ext_comp"] = ext_comp
    return kw
