"""``construct()`` for the ``adex`` emitter family and the kernel-argument helper it shares
with ``simulate()`` (jaxfne G-2 F2-F4, part B).

``Configuration.emitter(family="adex")`` builds conductance-based AdEx cells
(``jaxfne/emitters_adex.py``) wired by the ``connections()`` rules: the population is
``network(n=, cell_types=)``, the receptors are the ``mechanisms()`` in declaration order, and
the edges are compiled by :func:`jaxfne.connectivity.compile_connection_rules`.

The route is an allowlist. Every field of ``Configuration``, ``RuntimeConfig`` and ``Simulation``
must equal its default unless ``ADEX_CONSUMED`` lists it; construct and simulate refuse the rest
by name (:func:`refuse_adex_configuration`, :func:`refuse_adex_simulation`).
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
from ._model import Model
from ._runtime_config import is_finite_real_scalar as _finite_real, is_real_scalar
from .connectivity import compile_connection_rules, delay_steps_from_ms
from .emitters_adex import AdExParams, _validate_source_feedback, make_adex_params
from .emitters_adex import _PARAM_FIELDS as _ADEX_PARAM_FIELDS

# The allowlist. A path starts at its root (Configuration, Simulation or RuntimeConfig). "*"
# matches one list index or dict key; "**" matches the whole subtree below it. A field that is
# not listed here must equal its default.
ADEX_CONSUMED = (
    # Simulation: duration and step set n_steps and the kernel's step; runtime is checked field by
    # field below.
    ("Simulation", "duration_ms"),
    ("Simulation", "dt_ms"),
    ("Simulation", "runtime"),
    ("Simulation", "poisson_drive"),
    ("Simulation", "silence"),
    ("Simulation", "replace"),
    ("Simulation", "edge_gain"),
    ("Simulation", "source_feedback"),
    # RuntimeConfig seed and n_steps are owned by Simulation (resolved_runtime replaces them, and
    # Simulation.__post_init__ refuses a conflicting value).
    ("RuntimeConfig", "seed"),
    ("RuntimeConfig", "n_steps"),
    # edge_delivery selects the kernel's delayed-edge sum (simulate_adex(edge_delivery=)).
    ("RuntimeConfig", "edge_delivery"),
    ("RuntimeConfig", "jit"),
    ("RuntimeConfig", "recompilation_guard"),
    ("Configuration", "metadata", "jit"),
    ("Configuration", "metadata", "recompilation_guard"),
    ("RuntimeConfig", "enable_hdp"),
    ("RuntimeConfig", "hdp_params", "**"),
    # network(): name labels the run (signals.metadata["network"]); n and cell_types set the
    # population; connectivity(edge_seed=) is copied onto the first network.
    ("Configuration", "networks", "*", "name"),
    ("Configuration", "networks", "*", "n"),
    ("Configuration", "networks", "*", "cell_types", "**"),
    ("Configuration", "networks", "*", "connectivity", "edge_seed"),
    # emitter(): family selects the route; the adex keys set the kernel.
    ("Configuration", "emitters", "*", "family"),
    ("Configuration", "emitters", "*", "adex_decay"),
    ("Configuration", "emitters", "*", "adex_step_order"),
    # mechanisms(): kind must be "receptor" (checked in _adex_mechanisms); tau_ms and reversal_mV
    # set the receptor; status is written by the builder.
    ("Configuration", "metadata", "circuit", "mechanisms", "*", "name"),
    ("Configuration", "metadata", "circuit", "mechanisms", "*", "kind"),
    ("Configuration", "metadata", "circuit", "mechanisms", "*", "params", "tau_ms"),
    ("Configuration", "metadata", "circuit", "mechanisms", "*", "params", "reversal_mV"),
    ("Configuration", "metadata", "circuit", "mechanisms", "*", "status"),
    # cell_params(): per-type AdEx overrides (selector {"cell_type": ...}, scalar AdEx
    # fields); the explicit pre-gate in refuse_adex_configuration refuses every other
    # selector and key, so the allowlist admits the subtree whole.
    ("Configuration", "metadata", "circuit", "cell_params", "**"),
    # connections(): the rule fields the compiler reads for this route; status is the builder's.
    ("Configuration", "metadata", "circuit", "connections", "*", "name"),
    ("Configuration", "metadata", "circuit", "connections", "*", "source", "**"),
    ("Configuration", "metadata", "circuit", "connections", "*", "target", "**"),
    ("Configuration", "metadata", "circuit", "connections", "*", "probability"),
    ("Configuration", "metadata", "circuit", "connections", "*", "weight"),
    ("Configuration", "metadata", "circuit", "connections", "*", "mechanism"),
    ("Configuration", "metadata", "circuit", "connections", "*", "delay_ms"),
    ("Configuration", "metadata", "circuit", "connections", "*", "intra_step_rounds"),
    ("Configuration", "metadata", "circuit", "connections", "*", "allow_self_connections"),
    ("Configuration", "metadata", "circuit", "connections", "*", "sampling"),
    ("Configuration", "metadata", "circuit", "connections", "*", "stream"),
    ("Configuration", "metadata", "circuit", "connections", "*", "status"),
    # Builder bookkeeping: mechanisms() and connections() write these; _BUILDER_FLAGS checks the value.
    ("Configuration", "metadata", "circuit_declared"),
    ("Configuration", "metadata", "circuit_compiled"),
    # Edge seed: connectivity(edge_seed=), else the runtime seed (edge_seed_from_metadata).
    ("Configuration", "metadata", "connectivity", "edge_seed"),
    ("Configuration", "metadata", "seed"),
    # Per-(area, layer, type) drive declarations bridged as tensor_triple_drive
    # (neuronal_tensor_to_adex_configuration records them; construct_adex_model
    # realizes them as constant external current).
    ("Configuration", "metadata", "tensor_triple_drive", "**"),
    # runtime(dt_ms=, duration_ms=) are checked against the Simulation's values (one source).
    ("Configuration", "metadata", "dt_ms"),
    ("Configuration", "metadata", "duration_ms"),
    # Passive anatomical preset provenance attached by anatomy_chen2023 helpers.
    ("Configuration", "metadata", "anatomy_preset", "**"),
)

# connections() writes these rule fields as None when the user leaves them unset. None is the
# compiler's default for each, so the builder's placeholder is accepted; any other value is refused
# like any other field the route does not consume.
ADEX_UNSET_IS_DEFAULT = (
    ("Configuration", "metadata", "circuit", "connections", "*", "sign"),
    ("Configuration", "metadata", "circuit", "connections", "*", "plasticity"),
    ("Configuration", "metadata", "circuit", "connections", "*", "control_key"),
    ("Configuration", "metadata", "circuit", "connections", "*", "max_in_degree"),
    ("Configuration", "metadata", "circuit", "connections", "*", "spatial_sigma"),
    ("Configuration", "metadata", "circuit", "connections", "*", "spatial_radius"),
)

# The flags _append_circuit writes: True once a circuit is declared, False until it is compiled.
# A user cannot set them by hand, so refuse any other value (see refuse_adex_configuration).
_BUILDER_FLAGS = (("circuit_declared", True), ("circuit_compiled", False))

# Route defaults that differ from RuntimeConfig's. The adex route runs an edge-list kernel, so
# recurrent_backend is "edge_list" here; "auto" (RuntimeConfig's default) selects it (P-062), and
# "dense" is refused as a run the route does not make.
ADEX_DEFAULT_OVERRIDES = {"recurrent_backend": "edge_list"}


def _auto_as_edge_list(values: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(values)
    if out.get("recurrent_backend") == "auto":
        out["recurrent_backend"] = "edge_list"
    return out

_ABSENT = object()  # the default of a field that the default configuration does not carry
_MAX_SHOWN = 120


def _matches(pattern: tuple, path: tuple) -> bool:
    for i, want in enumerate(pattern):
        if want == "**":
            return True
        if i >= len(path):
            return False
        if want != "*" and want != path[i]:
            return False
    return len(pattern) == len(path)


def _show(path: tuple) -> str:
    out = str(path[0])
    for part in path[1:]:
        out += f"[{part!r}]" if isinstance(part, str) else f"[{part}]"
    return out


def _refuse(path: tuple, value: Any, *, family: str = "adex") -> None:
    shown = repr(value)
    if len(shown) > _MAX_SHOWN:
        shown = shown[: _MAX_SHOWN - 3] + "..."
    raise ValueError(
        f"{_show(path)} = {shown} is set away from its default, and emitter family {family!r} does not "
        "consume it; remove it or leave it at its default"
    )


def _unconsumed(
    value: Any,
    default: Any,
    path: tuple,
    found: list,
    declared: bool = False,
    *,
    consumed: tuple = ADEX_CONSUMED,
) -> None:
    """Collect ``(path, value)`` for each leaf set away from its default and not consumed.

    ``declared`` marks a list entry that the default does not carry: an empty container there is
    still a declaration (``field()`` with no arguments stores ``{}``), so it is collected too.
    """
    if default is not _ABSENT and value == default:
        return
    if any(_matches(pattern, path) for pattern in consumed):
        return
    if isinstance(value, Mapping):
        if declared and not value:
            found.append((path, value))
            return
        for key, sub in value.items():
            child = default.get(key, _ABSENT) if isinstance(default, Mapping) else _ABSENT
            _unconsumed(sub, child, path + (str(key),), found, consumed=consumed)
        return
    if isinstance(value, (list, tuple)):
        if declared and not value:
            found.append((path, value))
            return
        seq = default if isinstance(default, (list, tuple)) else ()
        for i, sub in enumerate(value):
            is_declared = i >= len(seq)
            _unconsumed(
                sub,
                _ABSENT if is_declared else seq[i],
                path + (i,),
                found,
                is_declared,
                consumed=consumed,
            )
        return
    unset_ok = any(_matches(pattern, path) for pattern in ADEX_UNSET_IS_DEFAULT)
    if default is _ABSENT and value is None and unset_ok:
        return
    found.append((path, value))


def _runtime_defaults() -> dict[str, Any]:
    """RuntimeConfig's default for each field, with the adex route's overrides applied."""
    from ._runtime_config import RuntimeConfig

    base = RuntimeConfig()
    return {
        f.name: ADEX_DEFAULT_OVERRIDES[f.name] if f.name in ADEX_DEFAULT_OVERRIDES else getattr(base, f.name)
        for f in dataclasses.fields(RuntimeConfig)
    }


def refuse_adex_configuration(cfg: Configuration) -> None:
    """Refuse the first Configuration field the adex route does not consume (see ADEX_CONSUMED)."""
    circuit = "circuit" in cfg.metadata
    for key, written in _BUILDER_FLAGS:
        if key in cfg.metadata and not (circuit and cfg.metadata[key] is written):
            _refuse(("Configuration", "metadata", key), cfg.metadata[key])
    _refuse_adex_cell_params(cfg)
    defaults = Configuration()
    metadata_default = {**_runtime_defaults(), **defaults.metadata}
    found: list[tuple[tuple, Any]] = []
    for f in dataclasses.fields(Configuration):
        default = metadata_default if f.name == "metadata" else getattr(defaults, f.name)
        value = _auto_as_edge_list(cfg.metadata) if f.name == "metadata" else getattr(cfg, f.name)
        _unconsumed(value, default, ("Configuration", f.name), found)
    if found:
        _refuse(*found[0])


# Izhikevich-only cell_params keys: declared for the union in Configuration.cell_params,
# refused below -- the AdEx kernel has no such fields.
_IZHIKEVICH_CELL_PARAMS_KEYS = frozenset({"a", "b", "c", "d", "drive", "v0", "u0"})


def _refuse_adex_cell_params(cfg: Configuration) -> None:
    """Refuse the cell_params entries the adex route does not realize, naming each key.

    Realized: one entry per cell type with selector exactly ``{"cell_type": <type>}``
    (a declared AdEx type present in ``network(cell_types=...)``) and params holding
    scalar finite AdEx fields (``_ADEX_PARAM_FIELDS``) inside the kernel's physical
    range (``C_pF``, ``gL_nS``, ``tauw_ms`` above 0; ``Tref_ms``, ``Delta_mV`` at or
    above 0; an ``EL_mV`` above ``VT_mV`` is a valid tonically firing regime),
    ``Vpeak_mV`` above the entry's
    ``EL_mV``. Anything else -- another selector, an unknown or Izhikevich-only key,
    a non-scalar value, an unphysical value, an undeclared type, a repeated
    (type, field) pair -- raises ``ValueError`` naming the entry and the key.
    """
    from .emitters_adex import ADEX_CELL_TYPE_DEFAULTS

    entries = (cfg.metadata.get("circuit") or {}).get("cell_params") or []
    if not entries:
        return
    net = cfg.networks[0] if cfg.networks else {}
    declared_types = set((net.get("cell_types") or {}))
    seen: set[tuple[str, str]] = set()
    merged: dict[str, dict[str, float]] = {}
    for pos, entry in enumerate(entries):
        where = f"cell_params entry {pos}"
        selector = dict(entry.get("selector") or {})
        if set(selector) != {"cell_type"}:
            raise ValueError(
                f"{where} selector {selector!r} is not realized for emitter family 'adex': "
                "the adex route realizes per-type overrides with selector {'cell_type': <type>}"
            )
        ctype = selector["cell_type"]
        if ctype not in ADEX_CELL_TYPE_DEFAULTS:
            raise ValueError(
                f"{where} names unknown AdEx cell type {ctype!r}; "
                f"expected one of {sorted(ADEX_CELL_TYPE_DEFAULTS)}"
            )
        if ctype not in declared_types:
            raise ValueError(
                f"{where} names cell type {ctype!r}, which network(cell_types=...) "
                "does not declare"
            )
        params = dict(entry.get("params") or {})
        bad = sorted(set(params) - set(_ADEX_PARAM_FIELDS))
        if bad:
            izh = sorted(set(bad) & _IZHIKEVICH_CELL_PARAMS_KEYS)
            hint = (
                f"; Izhikevich-only keys {izh} run on the Izhikevich route" if izh else ""
            )
            raise ValueError(
                f"{where} names parameter keys {bad} the adex route does not realize "
                f"(expected a subset of {list(_ADEX_PARAM_FIELDS)}{hint})"
            )
        ctype_merged = merged.setdefault(str(ctype), {})
        for field, value in params.items():
            if (
                not is_real_scalar(value)
                or not math.isfinite(value)
            ):
                raise ValueError(
                    f"{where} {field}={value!r} is not realized for emitter family 'adex': "
                    "it takes one finite real scalar per cell type"
                )
            _refuse_unphysical_cell_param(where, field, float(value))
            if (str(ctype), str(field)) in seen:
                raise ValueError(
                    f"{where} repeats {field!r} for cell type {ctype!r}: "
                    "one cell_params entry per (cell type, field)"
                )
            seen.add((str(ctype), str(field)))
            ctype_merged[str(field)] = float(value)
    for ctype, ctype_params in merged.items():
        vpeak = ctype_params.get("Vpeak_mV")
        if vpeak is not None:
            el = ctype_params.get("EL_mV", ADEX_CELL_TYPE_DEFAULTS[ctype]["EL_mV"])
            if not float(vpeak) > float(el):
                raise ValueError(
                    f"cell_params for cell type {ctype!r}: "
                    f"Vpeak_mV={vpeak!r} must be above EL_mV={el!r}"
                )


def _refuse_unphysical_cell_param(where: str, field: str, value: float) -> None:
    """Refuse a ``cell_params`` value the kernel cannot integrate, naming the entry.

    ``C_pF``, ``gL_nS`` and ``tauw_ms`` take values above 0; ``Tref_ms`` and
    ``Delta_mV`` take values at or above 0 (``Delta_mV`` 0 runs the
    conductance-LIF limit). An ``EL_mV`` above ``VT_mV`` is a valid
    tonically firing regime and is realized.
    """
    positive = {"C_pF", "gL_nS", "tauw_ms"}
    nonnegative = {"Tref_ms", "Delta_mV"}
    if field in positive and not value > 0:
        raise ValueError(
            f"{where} {field}={value!r} is not realized for emitter family 'adex': "
            f"it takes {field} above 0 for the kernel to integrate it"
        )
    if field in nonnegative and not value >= 0:
        raise ValueError(
            f"{where} {field}={value!r} is not realized for emitter family 'adex': "
            f"it takes {field} at or above 0 for the kernel to integrate it"
        )


def _adex_cell_param_overrides(cfg: Configuration) -> dict[str, dict[str, float]]:
    """Per-type AdEx overrides from the cell_params entries, for make_adex_params.

    ``refuse_adex_configuration`` validates the entries first, so this only reshapes
    them into the ``{cell type: {field: value}}`` mapping the kernel builder takes.
    """
    out: dict[str, dict[str, float]] = {}
    entries = (cfg.metadata.get("circuit") or {}).get("cell_params") or []
    for entry in entries:
        ctype = str(entry["selector"]["cell_type"])
        fields = out.setdefault(ctype, {})
        for field, value in dict(entry.get("params") or {}).items():
            fields[str(field)] = float(value)
    return out





def _checked_drive_list_entries(drive: Any) -> list[dict[str, Any]] | None:
    """Validate a list-form adex drive; None for the mapping path.

    A list entry carries exactly the mapping keys in ``_DRIVE_KEYS`` plus the
    optional window, with scalar ``rate_hz`` and no ``same_step`` flag: the
    multi-target kernel path realizes one delay per target, so a same-step
    entry and a grouped-rate entry are refused. Entries naming
    ``target_cell_types`` are adex entries; any other entry falls back to the
    lif-list refusal (``refuse_poisson_drive_list``), which names the route.
    Targets across entries must be pairwise disjoint; the shared window, when
    declared, must match on every entry.
    """
    if drive is None or isinstance(drive, Mapping):
        return None
    if not isinstance(drive, (list, tuple)):
        return None
    from .inputs import refuse_poisson_drive_list

    entries = [dict(e) if isinstance(e, Mapping) else e for e in drive]
    for entry in entries:
        if not isinstance(entry, Mapping) or "target_cell_types" not in entry:
            refuse_poisson_drive_list(drive, "the adex route (emitter family 'adex')")
    out: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            refuse_poisson_drive_list(drive, "the adex route (emitter family 'adex')")
        assert isinstance(entry, Mapping)
        unknown = [
            k
            for k in entry
            if k not in _DRIVE_KEYS and k not in _DRIVE_WINDOW_KEYS
            and k not in _DRIVE_SCHEDULE_KEYS and k != "target_layers"
        ]
        if unknown or "same_step" in entry:
            raise _drive_error(f"{dict(entry)!r} carries keys the list form cannot realize")
        has_schedule = "rate_schedule_hz" in entry
        if has_schedule and "rate_hz" in entry:
            raise _drive_error(
                f"{dict(entry)!r} declares rate_schedule_hz in place of rate_hz: "
                "pass one or the other, never both"
            )
        missing = [
            k for k in _DRIVE_KEYS
            if k not in entry and (k != "rate_hz" or not has_schedule)
        ]
        if missing:
            raise _drive_error(f"{dict(entry)!r} is missing keys {missing}")
        if isinstance(entry.get("rate_hz"), (list, tuple)):
            raise _drive_error(
                f"rate_hz={entry['rate_hz']!r} in a list entry is not realized: "
                "the list form takes one scalar rate per entry"
            )
        out.append(dict(entry))
    return out


def _entry_zero_rate(entry: Mapping[str, Any]) -> bool:
    """Whether a list entry declares ``rate_hz`` 0: that target draws no counts.

    A zero rate silences the entry while keeping it declared (targets stay
    disjoint, the entry keeps its own seed stream); the mapping path still
    refuses 0, so the probe below validates the entry at a nonzero rate and
    the caller overrides its lambda to 0.
    """
    rate = entry.get("rate_hz")
    return _finite_real(rate) and float(rate) == 0.0


def _adex_list_drive_kwargs(
    model: Model, sim: Any, entries: list[dict[str, Any]]
) -> dict[str, Any]:
    """Keyword arguments for a multi-entry adex drive list (the ``extm_*`` path).

    Each entry repeats the mapping schema with a scalar rate (0 allowed: that
    target draws no counts) or a per-step schedule, and no same-step flag
    (checked in ``_checked_drive_list_entries``); every remaining field
    is validated entry by entry through the mapping path's own checks, so a
    bad weight, mechanism, delay, seed or schedule names ``poisson_drive`` and the key.
    Entry targets (cells whose type the entry lists, in index order) must be
    pairwise disjoint, and a declared window must match on every entry: the
    kernel carries one shared window. ``extm_lambda`` holds the per-target
    mean count (``n_sources * rate_hz * dt_ms / 1000``) as a vector, or -- when
    any entry declares a schedule -- the full ``[n_steps, M]`` per-step matrix
    (scalar entries contribute constant columns); the key holds one row
    per entry (``jax.random.PRNGKey`` of that entry's seed, in entry order),
    and ``extm_entry_sizes`` holds one target count per entry, so each entry
    draws its own segment under its own stream.
    """
    import dataclasses as _dc

    if len(entries) == 1 and not _entry_zero_rate(entries[0]):
        return adex_external_drive_kwargs(model, _dc.replace(sim, poisson_drive=entries[0]))
    per_targets: list[Any] = []
    lam: list[float] = []
    weight: list[float] = []
    receptor: list[int] = []
    delay: list[int] = []
    seeds: list[int] = []
    windows: list[tuple[int, int] | None] = []
    sched_mats: list[Any] = []
    sched_flags: list[bool] = []
    scalar_vals: list[float] = []
    for entry in entries:
        zeroed = _entry_zero_rate(entry)
        probe_entry = dict(entry) if not zeroed else {**entry, "rate_hz": 1.0}
        probe = _dc.replace(sim, poisson_drive=probe_entry)
        kw = adex_external_drive_kwargs(model, probe)
        targets = np.asarray(kw["ext_targets"], dtype=np.int64)
        per_targets.append(targets)
        if "rate_schedule_hz" in entry:
            arr = np.asarray(kw["ext_lambda"], dtype=np.float64)
            if arr.ndim == 1:
                arr = np.tile(arr[:, None], (1, int(targets.size)))
            sched_mats.append(np.asarray(arr, dtype=np.float64))
            sched_flags.append(True)
            scalar_vals.append(0.0)
            lam.extend([0.0] * int(targets.size))
        else:
            sched_mats.append(None)
            sched_flags.append(False)
            scalar_vals.append(0.0 if zeroed else float(kw["ext_lambda"]))
            lam.extend([0.0 if zeroed else float(kw["ext_lambda"])] * int(targets.size))
        weight.extend([float(kw["ext_weight_nS"])] * int(targets.size))
        receptor.extend([int(kw["ext_receptor"])] * int(targets.size))
        delay.extend([int(kw["ext_delay_steps"])] * int(targets.size))
        seeds.append(int(entry["seed"]))
        w0 = entry.get("t_start_ms")
        w1 = entry.get("t_stop_ms")
        if (w0 is None) != (w1 is None):
            raise _drive_error(
                f"{dict(entry)!r} declares one window bound without the other"
            )
        windows.append(
            (int(kw["ext_t_start_steps"]), int(kw["ext_t_stop_steps"]))
            if w0 is not None
            else None
        )
    flat = np.concatenate(per_targets) if per_targets else np.zeros((0,), np.int64)
    if np.unique(flat).size != flat.size:
        pairs = []
        for i in range(len(per_targets)):
            for j in range(i + 1, len(per_targets)):
                if set(np.asarray(per_targets[i]).tolist()) & set(
                    np.asarray(per_targets[j]).tolist()
                ):
                    pairs.append(f"entries {i} and {j}")
        raise _drive_error(
            f"drive list targets overlap ({', '.join(pairs)}): "
            "entries must name pairwise disjoint cell types"
        )
    declared_windows = [w for w in windows if w is not None]
    if declared_windows and (
        len(declared_windows) != len(windows) or len(set(declared_windows)) != 1
    ):
        raise _drive_error(
            "drive list windows differ across entries: declare one shared "
            "t_start_ms/t_stop_ms pair on every entry, or on none"
        )
    key = jnp.stack([jax.random.PRNGKey(int(seed)) for seed in seeds])
    n_steps = int(sim.n_steps)
    if any(sched_flags):
        cols: list[Any] = []
        for is_sched, mat, val, t in zip(sched_flags, sched_mats, scalar_vals, per_targets):
            if is_sched:
                assert mat is not None
                cols.append(np.asarray(mat, dtype=np.float64))
            else:
                cols.append(
                    np.tile(
                        np.asarray([float(val)], dtype=np.float64)[None, :],
                        (n_steps, int(t.size)),
                    )
                )
        extm_lambda: Any = np.concatenate(cols, axis=1)
    else:
        extm_lambda = np.asarray(lam, dtype=np.float64)
    out: dict[str, Any] = {
        "extm_targets": np.concatenate(per_targets),
        "extm_lambda": extm_lambda,
        "extm_weight_nS": np.asarray(weight, dtype=np.float64),
        "extm_receptor": np.asarray(receptor, dtype=np.int64),
        "extm_delay_steps": np.asarray(delay, dtype=np.int64),
        "extm_entry_sizes": np.asarray([int(t.size) for t in per_targets], dtype=np.int64),
        "key": key,
    }
    if declared_windows:
        out["ext_t_start_steps"], out["ext_t_stop_steps"] = declared_windows[0]
    return out


def refuse_adex_simulation(sim: Any, cfg: Configuration) -> None:
    """Refuse the first Simulation or RuntimeConfig field the adex route does not consume, and a
    ``runtime(dt_ms=, duration_ms=)`` that conflicts with the Simulation's own values."""
    from ._runtime_config import RuntimeConfig
    from ._signals import Simulation

    defaults = Simulation()
    found: list[tuple[tuple, Any]] = []
    for f in dataclasses.fields(Simulation):
        _unconsumed(getattr(sim, f.name), getattr(defaults, f.name), ("Simulation", f.name), found)
    if sim.runtime is not None:
        runtime_defaults = _runtime_defaults()
        runtime_values = _auto_as_edge_list({f.name: getattr(sim.runtime, f.name) for f in dataclasses.fields(RuntimeConfig)})
        for f in dataclasses.fields(RuntimeConfig):
            _unconsumed(runtime_values[f.name], runtime_defaults[f.name], ("RuntimeConfig", f.name), found)
    if found:
        _refuse(*found[0])
    for key, want in (("dt_ms", sim.dt_ms), ("duration_ms", sim.duration_ms)):
        have = cfg.metadata.get(key)
        if have is not None and float(have) != float(want):
            raise ValueError(
                f"runtime({key}={have!r}) conflicts with Simulation({key}={want!r}): "
                f"set {key} on Simulation only"
            )


def _adex_population(cfg: Configuration) -> tuple[int, tuple[str, ...]]:
    """``(n, labels)``: labels in the cell_types dict's order, counts from the plain route's rule."""
    net = cfg.networks[0] if cfg.networks else {}
    if net.get("n") is None:
        raise ValueError("network(n=...) is required for family 'adex': it sets the population size")
    if net.get("cell_types") is None:
        raise ValueError(
            "network(cell_types=...) is required for family 'adex': it maps each cell type to "
            "its fraction (types: E, PV, SOM)"
        )
    n = int(net["n"])
    fractions = dict(net["cell_types"])
    counts = _counts_from_fractions(n, fractions)
    if sum(counts.values()) != n:
        raise ValueError(
            f"network(cell_types={fractions!r}) gives counts {counts} that do not sum to n={n}"
        )
    labels = tuple(label for label, count in counts.items() for _ in range(count))
    return n, labels


def _adex_mechanisms(cfg: Configuration) -> tuple[list[str], tuple[float, ...], tuple[float, ...]]:
    """Receptor names, tau (ms) and reversal (mV) per declared mechanism, in declaration order."""
    names: list[str] = []
    tau: list[float] = []
    reversal: list[float] = []
    for mech in (cfg.metadata.get("circuit") or {}).get("mechanisms", []):
        name = mech.get("name")
        if mech.get("kind") != "receptor":
            raise ValueError(
                f"mechanism {name!r} has kind={mech.get('kind')!r}; the adex route realizes "
                "kind 'receptor' only"
            )
        params = dict(mech.get("params") or {})
        tau_ms = params.get("tau_ms")
        rev_mV = params.get("reversal_mV")
        if not (_finite_real(tau_ms) and tau_ms > 0) or not _finite_real(rev_mV):
            raise ValueError(
                f"mechanism {name!r} is not realized on the adex route: it needs params "
                f"tau_ms > 0 and a finite reversal_mV; got {params!r}"
            )
        names.append(str(name))
        tau.append(float(tau_ms))
        reversal.append(float(rev_mV))
    return names, tuple(tau), tuple(reversal)


def _adex_rules(cfg: Configuration, receptor_names: list[str]) -> list[dict[str, Any]]:
    """The connections() rules, each checked for the fields the adex compiler needs."""
    rules = list((cfg.metadata.get("circuit") or {}).get("connections", []))
    for rule in rules:
        rname = rule.get("name")
        if rule.get("mechanism") is None:
            raise ValueError(
                f"connections(name={rname!r}) has no mechanism: the adex route needs mechanism=... "
                "naming a declared mechanism"
            )
        if rule["mechanism"] not in receptor_names:
            raise ValueError(
                f"connections(name={rname!r}, mechanism={rule['mechanism']!r}) names an undeclared "
                f"mechanism; declared: {receptor_names}"
            )
        if rule.get("weight") is None:
            raise ValueError(f"connections(name={rname!r}) needs weight (nS) on the adex route")
        if rule.get("delay_ms") is None:
            raise ValueError(f"connections(name={rname!r}) needs delay_ms on the adex route")
    return rules


def _adex_triple_drive_pA(
    metadata: Mapping[str, Any], rows: "Sequence[dict]", labels: "tuple[str, ...]"
) -> "np.ndarray | None":
    """Per-neuron constant current (pA) from bridged ``tensor_triple_drive``.

    One declared drive unit reads as one pA on every neuron of exactly the
    declared (area, layer, type) triple; undeclared triples carry none.
    Absent metadata (every tensor without a declared drive, and every
    non-tensor config) returns None, so the kernel path stays unchanged.
    An entry naming no built neuron is refused unless its cell type is in
    the built composition (declared but rounded away: accepted, applies to
    no neuron); a non-finite drive (metadata surgery bypassing the bridge)
    fails as ValueError. Mirrors ``_apply_tensor_triple_drive`` in
    ``jaxfne/_construct_population.py`` (current-based route).
    """
    from .inputs import triple_drive_entries

    entries = (metadata or {}).get("tensor_triple_drive")
    if not entries:
        return None
    if not isinstance(entries, (list, tuple)):
        raise ValueError(
            f"tensor_triple_drive {entries!r} is not realized: it takes "
            "a list of {area, layer, cell_type, drive}"
        )
    # Values and order come from the compiled triple entries (metadata
    # order); membership refusal below keeps this route's exact behavior.
    compiled = triple_drive_entries(metadata, unit="pA")
    drive = np.zeros(len(rows), dtype=np.float64)
    declared = set(labels)
    for compiled_entry in compiled:
        area, layer, cell_type = compiled_entry.targets
        value: float = float(compiled_entry.value)
        matched = [
            i
            for i, row in enumerate(rows)
            if str(row.get("area")) == area
            and str(row.get("layer")) == layer
            and str(row.get("cell_type")) == cell_type
        ]
        if not matched:
            if cell_type in declared:
                continue
            raise ValueError(
                f"tensor_triple_drive(area={area!r}, layer={layer!r}, "
                f"cell_type={cell_type!r}) is not realized: it matches no neuron "
                "of the built population"
            )
        for i in matched:
            drive[i] = float(value)
    return drive


def _cast_params(params: AdExParams, dtype) -> AdExParams:
    fields = {f: jnp.asarray(getattr(params, f), dtype=dtype) for f in params._fields if f != "labels"}
    return params._replace(**fields)


def _apply_triple_param_overrides(
    params: AdExParams,
    rows: "Sequence[dict]",
    param_overrides: "Mapping[tuple[str, str, str], Mapping[str, float]]",
    dtype=None,
) -> AdExParams:
    """Apply per-(area, layer, type) param overrides onto per-neuron columns.

    ``param_overrides`` maps an ``(area, layer, cell_type)`` triple to a
    ``{field: value}`` mapping (the shape
    :func:`jaxfne.neuronal_tensor._resolve_tensor_emitter_family` returns):
    each entry overrides the named AdEx fields on every harvested neuron of
    exactly that triple, matching drive semantics; two triples sharing a
    cell type may carry different values. Unknown fields, non-finite
    values (bools refused, never coerced), values outside the kernel's
    physical range (``C_pF``, ``gL_nS``, ``tauw_ms`` above 0; ``Tref_ms``,
    ``Delta_mV`` at or above 0) and entries matching no harvested
    neuron are refused. A ``Vpeak_mV`` override must lie above that neuron's
    (post-override) ``EL_mV`` (an ``EL_mV`` above ``VT_mV`` is a valid
    tonically firing regime): absence is omitting the key (NaN), never an
    explicit value at or below rest. Returns the params with the overridden columns
    replaced at ``dtype`` (the caller's compute dtype; the single cast path).
    """
    if not isinstance(param_overrides, Mapping):
        raise ValueError(
            f"param_overrides {param_overrides!r} is not realized: it takes "
            "a mapping of (area, layer, cell_type) triple to {field: value}"
        )
    columns: dict[str, Any] = {}
    for key, fields in param_overrides.items():
        triple: "tuple[str, str, str] | None" = None
        if isinstance(key, (tuple, list)) and len(key) == 3:
            try:
                triple = (str(key[0]), str(key[1]), str(key[2]))
            except (TypeError, ValueError):
                triple = None
        if triple is None:
            raise ValueError(
                f"param_overrides key {key!r} is not realized: it takes an "
                "(area, layer, cell_type) triple"
            )
        if not isinstance(fields, Mapping):
            raise ValueError(
                f"param_overrides[{key!r}] {fields!r} is not realized: it takes "
                "a mapping of AdEx field name to value"
            )
        for field, value in fields.items():
            if field not in _ADEX_PARAM_FIELDS:
                raise ValueError(
                    f"param_overrides[{key!r}] names unknown AdEx parameter field "
                    f"{field!r}; expected one of {list(_ADEX_PARAM_FIELDS)}"
                )
            if (
                not is_real_scalar(value)
                or not math.isfinite(value)
            ):
                raise ValueError(
                    f"param_overrides[{key!r}][{field!r}]={value!r} is not "
                    "realized: it takes a finite real number"
                )
            if field in ("C_pF", "gL_nS", "tauw_ms") and not float(value) > 0:
                raise ValueError(
                    f"param_overrides[{key!r}][{field!r}]={value!r} is not "
                    f"realized: it takes {field} above 0"
                )
            if field in ("Tref_ms", "Delta_mV") and not float(value) >= 0:
                raise ValueError(
                    f"param_overrides[{key!r}][{field!r}]={value!r} is not "
                    f"realized: it takes {field} at or above 0"
                )
        matched = [
            i
            for i, row in enumerate(rows)
            if (str(row.get("area")), str(row.get("layer")), str(row.get("cell_type")))
            == triple
        ]
        if not matched:
            raise ValueError(
                f"param_overrides[{key!r}] is not realized: it matches no neuron "
                "of the harvested population"
            )
        for field, value in fields.items():
            column = columns.get(field)
            if column is None:
                column = np.asarray(getattr(params, field), dtype=np.float64).copy()
                columns[field] = column
            column[matched] = float(value)
    if "Vpeak_mV" in columns:
        el_column = columns.get("EL_mV")
        el_arr = np.asarray(
            el_column if el_column is not None else getattr(params, "EL_mV"),
            dtype=np.float64,
        )
        vp_arr = np.asarray(columns["Vpeak_mV"], dtype=np.float64)
        bad = [
            i
            for i in range(vp_arr.shape[0])
            if math.isfinite(float(vp_arr[i])) and not float(vp_arr[i]) > float(el_arr[i])
        ]
        if bad:
            first = bad[0]
            raise ValueError(
                f"param_overrides leaves Vpeak_mV={float(vp_arr[first])} at or below "
                f"EL_mV={float(el_arr[first])} on neuron {first}; Vpeak_mV must be "
                "above EL (absent = the key omitted = the reference VT + 5*Delta)"
            )
    if not columns:
        return params
    target = jnp.dtype(dtype) if dtype is not None else jnp.asarray(params.C_pF).dtype
    return params._replace(
        **{field: jnp.asarray(column, dtype=target) for field, column in columns.items()}
    )


def construct_adex_model(
    cfg: Configuration,
    *,
    neuron_rows: "Sequence[dict] | None" = None,
    positions: Any = None,
    param_overrides: "Mapping[tuple[str, str, str], Mapping[str, float]] | None" = None,
) -> Model:
    """Build a :class:`Model` for the ``adex`` family (see the module docstring).

    The edges live in ``static["adex"]`` (``params["edge_list"]`` is None: the adex route runs
    its own kernel). ``static["adex"]`` keeps the declared per-rule delays; the delay in steps
    is realized at simulate time, when dt is known (:func:`adex_kernel_args`).

    The tensor path passes its harvested ``neuron_rows`` (real area/layer/cell
    types, so the selector rules compile against them), the posed
    ``positions``, and per-triple ``param_overrides`` (one
    ``{field: value}`` mapping per ``(area, layer, cell_type)`` triple,
    applied onto the per-neuron param columns by
    :func:`_apply_triple_param_overrides`); the pair comes together or
    not at all. Without them the model keeps the historical behavior
    (fraction-ordered labels, ``"adex"`` rows, zero positions).
    """
    # Local import: _construct_core imports this module at load time.
    from ._construct_core import _construct_build_static

    refuse_adex_configuration(cfg)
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
            "emitter(family='adex') needs adex_decay ('exp' or 'euler'): the kernel has no default"
        )
    step_order = emitter.get("adex_step_order")
    step_order = "default" if step_order is None else step_order

    n, labels = _adex_population(cfg)
    dtype_name = str(cfg.metadata.get("dtype", "float32"))
    mechanisms = list((cfg.metadata.get("circuit") or {}).get("mechanisms", []))
    receptor_names, receptor_tau, receptor_reversal = _adex_mechanisms(cfg)
    rules = _adex_rules(cfg, receptor_names)
    network_name = cfg.networks[0].get("name") if cfg.networks else None

    if neuron_rows is None:
        params = _cast_params(
            make_adex_params(labels, _adex_cell_param_overrides(cfg)),
            jnp.dtype(dtype_name),
        )
        rows = [
            {"neuron_id": i, "area": "adex", "layer": "adex", "cell_type": labels[i]} for i in range(n)
        ]
        area_names = ["adex"]
        layer_names = ["adex"]
        model_positions = jnp.zeros((n, 3), dtype=jnp.dtype(dtype_name))
    else:
        rows = [dict(row) for row in neuron_rows]
        if len(rows) != n:
            raise ValueError(
                f"neuron_rows holds {len(rows)} rows but network(n={n}); pass the harvested pair unchanged"
            )
        # Row order (construction order), not the fraction-grouped order of
        # _adex_population: the kernel indexes params by neuron, so params
        # follow the rows. The multiset must still match the declared
        # fractions exactly.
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
        params = _cast_params(
            _apply_triple_param_overrides(
                make_adex_params(labels, _adex_cell_param_overrides(cfg)),
                rows,
                {} if param_overrides is None else param_overrides,
                jnp.dtype(dtype_name),
            ),
            jnp.dtype(dtype_name),
        )
        area_names = sorted({str(row["area"]) for row in rows})
        layer_names = sorted({str(row["layer"]) for row in rows})
        model_positions = jnp.asarray(
            np.asarray(positions, dtype=np.float64).reshape(n, 3),
            dtype=jnp.dtype(dtype_name),
        )
    # The edge seed is the plain route's: connectivity(edge_seed=) or else the runtime seed.
    edge_seed = edge_seed_from_metadata(cfg.metadata)
    # Per-(area, layer, type) drive declarations (tensor_triple_drive metadata):
    # one unit reads as one pA of constant external current on every neuron
    # of the declaring triple; undeclared triples carry none, and absent
    # metadata (every tensor without a declared drive, every non-tensor
    # config) keeps the historical path (None: no I_ext_pA downstream).
    triple_drive = _adex_triple_drive_pA(
        cfg.metadata, rows, tuple(sorted(set(labels)))
    )
    result = compile_connection_rules(
        rows, rules, mechanisms, seed=edge_seed, dtype=dtype_name,
        allow_intra_step_rounds=True,
    )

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
    static["adex"] = {
        "pre": np.asarray(result.edge_pre, dtype=idx_dtype),
        "post": np.asarray(result.edge_post, dtype=idx_dtype),
        "weight_nS": np.asarray(result.edge_weight, dtype=edge_float_dtype),
        "receptor": np.asarray(result.edge_mechanism, dtype=idx_dtype),
        # Keep delay_ms in float64 so half-grid rounding (delay_steps_from_ms)
        # stays bit-identical to legacy float64 regardless of compute dtype.
        "delay_ms": np.asarray(result.edge_delay_ms, dtype=np.float64),
        "rules": [(str(r.get("name")), float(r["delay_ms"])) for r in rules],
        "rule_id": np.asarray(result.edge_rule_id, dtype=idx_dtype),
        "intra_step_rounds": {
            str(r.get("name")): int(r["intra_step_rounds"])
            for r in rules
            if r.get("intra_step_rounds") is not None
        },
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


def _rule_delay_steps(name: str, delay_ms: float, dt_ms: float) -> int:
    """``round(delay_ms / dt_ms)`` (the plain route's rule); zero-delay refused.

    The kernel reads each edge's spikes from a ring of past steps, so a rule
    realizing to 0 steps has no slot to read from: anything below one step is
    refused rather than run undelayed.
    """
    try:
        steps = delay_steps_from_ms(delay_ms, dt_ms)
    except ValueError as exc:
        raise ValueError(
            f"connections(name={name!r}) delay_ms={delay_ms} at dt_ms={dt_ms} rounds to 0 steps; "
            "zero-delay edges are refused on the adex route (it needs >= 1 step)"
        ) from exc
    if steps < 1:
        raise ValueError(
            f"connections(name={name!r}) delay_ms={delay_ms} at dt_ms={dt_ms} is {steps} steps; "
            "zero-delay edges are refused on the adex route (it needs >= 1 step)"
        )
    return steps


def _rule_delay_steps_allow_zero(name: str, delay_ms: float, dt_ms: float) -> int:
    """``round(delay_ms / dt_ms)`` admitting 0 steps (the intra-step fixed point's rule).

    Same realization as :func:`_rule_delay_steps`, except a delay rounding to
    0 steps returns 0 instead of raising; negative and non-finite delays still
    raise. The caller admits 0 only on a rule declaring ``intra_step_rounds``.
    """
    try:
        return int(delay_steps_from_ms(delay_ms, dt_ms, allow_zero=True))
    except ValueError as exc:
        raise ValueError(
            f"connections(name={name!r}) delay_ms={delay_ms} is not realized: "
            "it takes a finite number in ms >= 0"
        ) from exc


def _delay_steps_from_ms_array(delay_ms: Any, dt_ms: float) -> "np.ndarray":
    """Vectorized equivalent of ``[delay_steps_from_ms(float(ms), dt_ms) for ms in delay_ms]``."""
    if delay_ms is None:
        raise TypeError("delay_ms must be a 1-D sequence of numbers, not None")
    arr = np.asarray(delay_ms, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"delay_ms must be 1-D; got shape {arr.shape}")
    if arr.size == 0:
        return np.zeros((0,), dtype=np.int32)
    try:
        dt = float(dt_ms)
    except (TypeError, ValueError):
        raise ValueError(f"dt_ms must be a positive number; got {dt_ms!r}")
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"dt_ms must be finite and positive; got {dt_ms!r}")
    bad_nonfinite_or_neg = (~np.isfinite(arr)) | (arr < 0.0)
    steps_f = np.floor(np.where(bad_nonfinite_or_neg, 0.0, arr) / dt + 0.5)
    bad_zero = (~bad_nonfinite_or_neg) & (arr > 0.0) & (steps_f <= 0.0)
    bad = bad_nonfinite_or_neg | bad_zero
    if np.any(bad):
        idx = int(np.flatnonzero(bad)[0])
        delay_steps_from_ms(float(arr[idx]), dt)
    if np.any(~np.isfinite(steps_f)) or float(steps_f.max()) >= 9_223_372_036_854_775_808.0:
        raise OverflowError("delay_ms / dt_ms overflows integer step representation")
    max_step = float(steps_f.max())
    out_dtype = np.int32 if max_step < 2_147_483_648.0 else np.int64
    return steps_f.astype(out_dtype)


def _adex_edge_step_split(
    st: Mapping[str, Any], dt: float
) -> tuple["np.ndarray", int | None, "np.ndarray"]:
    """Per-edge delay-0 split shared by ``adex_kernel_args`` and ``adex_edge_gain_kwargs``.

    Returns ``(zero, fixed, steps)``: ``zero`` is the bool mask over the static
    edges realizing to 0 steps, ``fixed`` is the declared ``intra_step_rounds``
    (None when no rule declares one), and ``steps`` holds the per-edge delays
    in static order. All delay validation lives here, so both callers split
    the same edges.
    """
    declared_rounds = dict(st.get("intra_step_rounds") or {})
    if not declared_rounds:
        for name, delay_ms in st["rules"]:
            _rule_delay_steps(name, delay_ms, dt)
        steps = _delay_steps_from_ms_array(st["delay_ms"], dt)
        return np.zeros((len(steps),), dtype=bool), None, steps
    rule_names = [name for name, _ in st["rules"]]
    rule_steps: dict[str, int] = {}
    fixed_values: list[int] = []
    for name, delay_ms in st["rules"]:
        declared = declared_rounds.get(name)
        if declared is None:
            _rule_delay_steps(name, delay_ms, dt)
            rule_steps[name] = int(delay_steps_from_ms(float(delay_ms), dt))
        else:
            realized = _rule_delay_steps_allow_zero(name, delay_ms, dt)
            if realized >= 1:
                raise ValueError(
                    f"connections(name={name!r}) declares intra_step_rounds={declared} but "
                    f"delay_ms={delay_ms} at dt_ms={dt} realizes to {realized} steps (>= 1); "
                    "intra_step_rounds admits only a delay rounding to 0 steps on that "
                    "connection -- omit it or set a sub-step delay"
                )
            rule_steps[name] = 0
            fixed_values.append(int(declared))
    if len(set(fixed_values)) > 1:
        raise ValueError(
            f"connections declare distinct intra_step_rounds={sorted(set(fixed_values))}; "
            "the adex route's intra-step fixed point realizes one R -- declare one"
        )
    edge_rule = np.asarray(st["rule_id"])
    step_vals = [rule_steps[name] for name in rule_names]
    lut_dtype = np.int32 if (not step_vals or max(step_vals) < 2_147_483_648) else np.int64
    rule_step_lut = np.asarray(step_vals, dtype=lut_dtype)
    steps = rule_step_lut[edge_rule] if edge_rule.size else np.zeros((0,), dtype=lut_dtype)
    zero = steps == 0
    if fixed_values and not int(zero.sum()):
        raise ValueError(
            f"connections declare intra_step_rounds={fixed_values[0]} but realize no "
            f"delay-0 edge at dt_ms={dt}; a declared R with nothing to resolve is refused "
            "rather than silently unconsumed"
        )
    return zero, int(fixed_values[0]), steps


def adex_kernel_args(model: Model, dt_ms: float, dtype: str | None = None) -> dict[str, Any]:
    """Keyword arguments for :func:`jaxfne.emitters_adex.simulate_adex` on ``model``.

    Returns ``params``, the five ``edge_*`` arrays (delays in steps at ``dt_ms``), the
    receptor reversal/tau tuples, ``decay`` and ``step_order``. The caller adds ``n_steps``,
    ``dt_ms``, ``record_v`` and optionally ``V0_mV``. ``I_ext_pA`` is included exactly
    when the model was built with a declared per-triple drive (``static["adex"]``
    ``["triple_drive_pA"]``); models built without one take the historical path
    (no key: the kernel runs undriven). ``dtype`` casts the cell
    parameters (and so the kernel's dtype); None keeps them as built.

    A rule declaring ``intra_step_rounds`` admits a delay realizing to 0 steps
    on that rule only: its edges ride the kernel's ``edge0_*`` set with
    ``intra_step_rounds`` (recorded in the manifest); without it a delay
    rounding to 0 steps is refused as before. A declared R with a delay
    realizing to >= 1 step, distinct R values across rules, or a declared R
    realizing no delay-0 edge is refused rather than silently unconsumed.
    Without any delay-0 edge the returned dict is unchanged.
    """
    emitter = model.params["emitter"]
    if dtype is not None:
        emitter = _cast_params(emitter, jnp.dtype(dtype))
    st = model.static["adex"]
    dt = float(dt_ms)
    zero, fixed, steps = _adex_edge_step_split(st, dt)
    if fixed is None:
        out: dict[str, Any] = {
            "params": emitter,
            "edge_pre": st["pre"],
            "edge_post": st["post"],
            "edge_weight_nS": st["weight_nS"],
            "edge_receptor": st["receptor"],
            "edge_delay_steps": steps,
            "receptor_reversal_mV": st["receptor_reversal_mV"],
            "receptor_tau_ms": st["receptor_tau_ms"],
            "decay": st["decay"],
            "step_order": st["step_order"],
        }
        if st.get("triple_drive_pA", None) is not None:
            out["I_ext_pA"] = st["triple_drive_pA"]
        return out
    out = {
        "params": emitter,
        "edge_pre": np.asarray(st["pre"])[~zero],
        "edge_post": np.asarray(st["post"])[~zero],
        "edge_weight_nS": np.asarray(st["weight_nS"])[~zero],
        "edge_receptor": np.asarray(st["receptor"])[~zero],
        "edge_delay_steps": steps[~zero],
        "receptor_reversal_mV": st["receptor_reversal_mV"],
        "receptor_tau_ms": st["receptor_tau_ms"],
        "decay": st["decay"],
        "step_order": st["step_order"],
        "edge0_pre": np.asarray(st["pre"])[zero],
        "edge0_post": np.asarray(st["post"])[zero],
        "edge0_weight_nS": np.asarray(st["weight_nS"])[zero],
        "edge0_receptor": np.asarray(st["receptor"])[zero],
        "intra_step_rounds": int(fixed),
    }
    if st.get("triple_drive_pA", None) is not None:
        out["I_ext_pA"] = st["triple_drive_pA"]
    return out


# ``Simulation(poisson_drive=...)`` on the adex route: the CAMINOS external drive, one Poisson
# count stream per target cell added to one receptor's conductance after a delay.
_DRIVE_KEYS = (
    "n_sources", "rate_hz", "weight_nS", "mechanism", "target_cell_types", "delay_ms", "seed",
)
# Optional drive-window bounds in ms (both declared or neither): the drive runs on steps
# [t_start, t_stop) only, realized with the plain route's rule at the run's dt.
_DRIVE_WINDOW_KEYS = ("t_start_ms", "t_stop_ms")
# Optional same-step flag and layer filter:
# ``"same_step": True`` admits a delay rounding to 0 steps, so the count drawn for step t
# acts at step t (external drive has no same-step feedback, so no fixed point is needed).
# ``"target_layers"`` restricts targets to the listed layers (area-locally via
# ``_filter_positions_by_area_layers``).
_DRIVE_OPT_KEYS = ("same_step", "target_layers")
# Optional per-step rate schedule key: ``rate_schedule_hz`` takes the place of
# ``rate_hz`` in a mapping entry or a list entry (never beside it). It rides
# the kernel's existing per-step schedule path as
# ``n_sources * rate_schedule_hz * dt_ms / 1000``.
_DRIVE_SCHEDULE_KEYS = ("rate_schedule_hz",)


def _drive_error(detail: str) -> ValueError:
    return ValueError(
        f"Simulation(poisson_drive={detail}) is not realized for emitter family 'adex': "
        "the drive needs exactly the keys "
        f"{list(_DRIVE_KEYS)} (n_sources: int >= 1, rate_hz > 0, weight_nS >= 0, "
        "mechanism: a declared mechanism name, target_cell_types: a non-empty list of "
        "declared cell types, delay_ms, seed: int), plus optionally "
        f"{list(_DRIVE_WINDOW_KEYS)} (t_start_ms/t_stop_ms in ms, both or neither, "
        "with t_start_ms < t_stop_ms), 'same_step' (same_step=True admits a delay "
        "rounding to 0 steps, so the count drawn for step t acts at step t), and "
        "'target_layers' (optional non-empty list of layer names)"
    )


def _adex_drive_targets(
    model: Model,
    labels: tuple[str, ...],
    wanted: Sequence[str],
    drive: Mapping[str, Any],
) -> "np.ndarray":
    wanted_set = set(wanted)
    candidate_positions = [i for i, lab in enumerate(labels) if lab in wanted_set]
    raw_layers = drive.get("target_layers")
    if raw_layers is None:
        return np.asarray(candidate_positions, dtype=np.int64)
    if (
        isinstance(raw_layers, (str, bytes))
        or not isinstance(raw_layers, (list, tuple))
        or not raw_layers
        or any(not isinstance(x, str) or not x.strip() for x in raw_layers)
    ):
        raise _drive_error(
            f"target_layers={raw_layers!r} must be a non-empty list of non-empty layer names"
        )
    rows = model.static.get("neuron_metadata") or []
    if len(rows) != len(labels):
        raise _drive_error(
            "target_layers requires neuron_metadata matching population size"
        )
    from .connectivity import _SUPERFICIAL_LAYER_NAMES, _filter_positions_by_area_layers

    requested_layers = [str(x) for x in raw_layers]
    cand_areas = [
        (rows[p].get("model"), str(rows[p].get("area"))) for p in candidate_positions
    ]
    cand_layers = [
        "" if rows[p].get("layer") is None else str(rows[p]["layer"])
        for p in candidate_positions
    ]
    present_cand_layers = set(cand_layers)
    unknown_layers = [
        lyr
        for lyr in requested_layers
        if lyr not in present_cand_layers
        and not (
            lyr in _SUPERFICIAL_LAYER_NAMES
            and (_SUPERFICIAL_LAYER_NAMES & present_cand_layers)
        )
    ]
    if unknown_layers:
        raise _drive_error(
            f"target_layers={requested_layers!r} names layer(s) {unknown_layers} absent for "
            f"target_cell_types={list(wanted)!r} (present layers: {sorted(present_cand_layers)})"
        )
    filtered = _filter_positions_by_area_layers(
        candidate_positions, requested_layers, cand_areas, cand_layers
    )
    if not filtered:
        present_layers = sorted({str(row.get("layer")) for row in rows})
        raise _drive_error(
            f"target_layers={requested_layers!r} with target_cell_types={list(wanted)!r} "
            f"matched zero neurons (present layers: {present_layers})"
        )
    return np.asarray(filtered, dtype=np.int64)


def _checked_rate_schedule(drive: Mapping[str, Any], sim: Any, n_targets: int) -> Any:
    """Validate ``rate_schedule_hz``: finite values >= 0, length n_steps.

    Accepts a 1-D ``[n_steps]`` array (one rate per step, shared by every
    target) or a 2-D ``[n_steps, M]`` matrix (one schedule per target cell,
    in the entry's target order); bools are refused, never coerced. Returns
    the schedule as a float64 ``np`` array in its declared form.
    """
    raw = np.asarray(drive["rate_schedule_hz"])
    if raw.dtype == np.bool_:
        raise _drive_error("rate_schedule_hz must hold finite values >= 0 in Hz, not bools")
    try:
        sched = np.asarray(drive["rate_schedule_hz"], dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise _drive_error(
            "rate_schedule_hz must be a 1-D [n_steps] or 2-D [n_steps, M] "
            f"array of finite values >= 0 in Hz; got {drive['rate_schedule_hz']!r}"
        ) from exc
    if sched.ndim == 1:
        if sched.shape[0] != int(sim.n_steps):
            raise _drive_error(
                f"rate_schedule_hz length {sched.shape[0]} != n_steps {int(sim.n_steps)}"
            )
    elif sched.ndim == 2:
        if sched.shape != (int(sim.n_steps), int(n_targets)):
            raise _drive_error(
                "rate_schedule_hz with per-target rates must have shape "
                f"({int(sim.n_steps)}, {int(n_targets)}); got {sched.shape}"
            )
    else:
        raise _drive_error(
            "rate_schedule_hz must be a 1-D [n_steps] or 2-D [n_steps, M] array; "
            f"got shape {sched.shape}"
        )
    if not np.all(np.isfinite(sched)) or np.any(sched < 0.0):
        raise _drive_error("rate_schedule_hz must hold finite values >= 0 in Hz")
    return sched


def _checked_grouped_rates(drive: Mapping[str, Any]) -> list[float]:
    """Validate a listed ``rate_hz``: non-empty, finite, >= 0, distinct."""
    rates = list(drive["rate_hz"])
    if not rates:
        raise _drive_error(f"rate_hz={rates!r} must name at least one rate")
    seen: set[float] = set()
    for rate in rates:
        if not (_finite_real(rate) and float(rate) >= 0):
            raise _drive_error(f"rate_hz={rates!r} must hold rates >= 0")
        if float(rate) in seen:
            raise _drive_error(f"rate_hz={rates!r} must hold distinct rates")
        seen.add(float(rate))
    return [float(rate) for rate in rates]


def _grouped_drive_specs(
    drive: Mapping[str, Any],
    rates: list[float],
    targets: Any,
    dt: float,
    sim: Any,
) -> dict[str, Any]:
    """Grouped drive specs: per-group lambdas, a 2-d schedule and target groups.

    The declared ``n_sources`` channels split evenly across the groups; the
    target cells split evenly into contiguous subsets, one per group in the
    declared order. ``ext_lambda`` is the ``[n_steps, G]`` per-group schedule
    (``share * rate_g * dt_ms / 1000``) and ``ext_target_groups`` maps each
    target to its group column, so the kernel draws one stream per group.
    """
    total = int(drive["n_sources"])
    n_groups = len(rates)
    if total % n_groups:
        raise _drive_error(
            f"n_sources={total!r} must split evenly across {n_groups} rates"
        )
    n_targets = int(np.asarray(targets).size)
    if n_groups > n_targets:
        raise _drive_error(
            f"rate_hz={rates!r} names {n_groups} rates for {n_targets} target "
            "cells: each group needs at least one cell, so a group would hold "
            "an empty target subset -- declare at most one rate per target cell"
        )
    if n_targets % n_groups:
        raise _drive_error(
            f"{n_targets} target cells must split evenly across {n_groups} rates"
        )
    share = total // n_groups
    per_group = [float(share * rate * dt / 1000.0) for rate in rates]
    n_steps = int(sim.n_steps)
    return {
        "ext_targets": targets,
        "ext_lambda": np.tile(np.asarray(per_group)[None, :], (n_steps, 1)),
        "ext_target_groups": np.repeat(np.arange(n_groups), n_targets // n_groups),
    }


def adex_external_drive_kwargs(model: Model, sim: Any) -> dict[str, Any]:
    """Keyword arguments for the kernel's external drive on ``model`` (``ext_*`` plus ``key``).

    Empty when ``sim.poisson_drive`` is None. ``ext_lambda`` is
    ``n_sources * rate_hz * dt_ms / 1000`` (ms to s); a listed ``rate_hz``
    splits the channels evenly across the groups and rides a 2-d
    ``[n_steps, G]`` per-group schedule with ``ext_target_groups`` mapping
    each target to its group column (see ``_grouped_drive_specs``); the key is
    ``jax.random.PRNGKey(seed)``; targets are the cells whose type is listed in
    ``target_cell_types``, in index order; the receptor is the mechanism's declaration
    index; the delay is realized by the plain route's rule, except a delay rounding
    to 0 steps, which is admitted only with ``"same_step": True`` in the drive dict
    (the kernel's ``ext_delay_steps=0``: the count drawn for step t acts at step t;
    refused under ``step_order="brian2"``, which reads every arrival one step later).
    The optional
    ``t_start_ms``/``t_stop_ms`` window rides as the kernel's
    ``ext_t_start_steps``/``ext_t_stop_steps`` (realized by the same rule at
    the run's ``dt_ms``, refused unless ``0 <= t_start < t_stop <= n_steps``);
    undeclared, neither key is passed and the drive runs every step. A
    ``rate_schedule_hz`` entry takes the place of ``rate_hz`` (never beside
    it, never beside a grouped ``rate_hz`` list): a 1-D ``[n_steps]`` array
    (one rate per step, shared by every target) or a 2-D ``[n_steps, M]``
    matrix rides the kernel's native per-step schedule path as
    ``n_sources * rate_schedule_hz * dt_ms / 1000`` under the same
    one-split-per-step key stream, so a constant schedule reproduces the
    scalar-rate run. A list of
    mapping entries (each with scalar ``rate_hz`` or a schedule, and no
    ``same_step`` flag)
    over pairwise disjoint targets returns the multi-target ``extm_*`` path
    (see ``_adex_list_drive_kwargs``); a list of one delegates to the mapping
    path. Every refusal names ``poisson_drive`` and the offending key.
    """
    drive = sim.poisson_drive
    if drive is None:
        return {}
    listed = _checked_drive_list_entries(drive)
    if listed is not None:
        if not listed:
            raise _drive_error(
                "[] is empty: the adex route takes a non-empty list of one "
                "mapping per entry over pairwise disjoint cell-type targets"
            )
        return _adex_list_drive_kwargs(model, sim, listed)
    from .inputs import refuse_poisson_drive_list

    refuse_poisson_drive_list(drive, "the adex route (emitter family 'adex')")
    if not isinstance(drive, Mapping):
        raise _drive_error(repr(drive))
    unknown = [
        k
        for k in drive
        if k not in _DRIVE_KEYS and k not in _DRIVE_WINDOW_KEYS and k not in _DRIVE_OPT_KEYS
        and k not in _DRIVE_SCHEDULE_KEYS
    ]
    if unknown:
        raise _drive_error(f"{dict(drive)!r} has unknown keys {unknown}")
    has_schedule = "rate_schedule_hz" in drive
    if has_schedule and "rate_hz" in drive:
        raise _drive_error(
            f"{dict(drive)!r} declares rate_schedule_hz in place of rate_hz: "
            "pass one or the other, never both"
        )
    missing = [k for k in _DRIVE_KEYS if k not in drive and (k != "rate_hz" or not has_schedule)]
    if missing:
        raise _drive_error(f"{dict(drive)!r} is missing keys {missing}")
    st = model.static["adex"]
    receptor_names = list(st["receptor_names"])
    labels = tuple(model.params["emitter"].labels)
    n_sources = drive["n_sources"]
    if isinstance(n_sources, bool) or not isinstance(n_sources, (int, np.integer)):
        raise _drive_error(f"n_sources={n_sources!r} must be an int >= 1")
    if int(n_sources) < 1:
        raise _drive_error(f"n_sources={n_sources!r} must be an int >= 1")
    rate_hz = drive.get("rate_hz")
    grouped_rates: list[float] | None = None
    schedule_hz: Any = None
    if has_schedule:
        grouped_rates = None
    elif isinstance(rate_hz, (list, tuple)):
        grouped_rates = _checked_grouped_rates(drive)
    elif not (_finite_real(rate_hz) and float(rate_hz) > 0):
        raise _drive_error(f"rate_hz={rate_hz!r} must be > 0")
    weight_nS = drive["weight_nS"]
    if not (_finite_real(weight_nS) and float(weight_nS) >= 0):
        raise _drive_error(f"weight_nS={weight_nS!r} must be >= 0")
    mechanism = drive["mechanism"]
    if mechanism not in receptor_names:
        raise _drive_error(
            f"mechanism={mechanism!r} names an undeclared mechanism; declared: {receptor_names}"
        )
    wanted = drive["target_cell_types"]
    if (
        not isinstance(wanted, (list, tuple))
        or not wanted
        or any(not isinstance(t, str) for t in wanted)
        or any(t not in set(labels) for t in wanted)
    ):
        raise _drive_error(
            f"target_cell_types={wanted!r} must be a non-empty list of declared cell types "
            f"{sorted(set(labels))}"
        )
    delay_ms = drive["delay_ms"]
    if not _finite_real(delay_ms):
        raise _drive_error(f"delay_ms={delay_ms!r} must be a number")
    dt = float(sim.dt_ms)
    same_step = drive.get("same_step", False) is True
    if "same_step" in drive and not same_step:
        raise _drive_error(
            f"same_step={drive['same_step']!r} is not realized: admit a 0-step drive "
            "delay with same_step=True, or omit same_step"
        )
    if same_step and str(st.get("step_order", "default")) == "brian2":
        raise _drive_error(
            "same_step=True with step_order='brian2' is not realized: brian2 reads "
            "every arrival one step later, so a count drawn for step t cannot act at step t"
        )
    try:
        delay_steps = delay_steps_from_ms(float(delay_ms), dt)
    except ValueError as exc:
        if same_step and _finite_real(delay_ms) and float(delay_ms) >= 0.0:
            delay_steps = 0
        elif float(delay_ms) < 0.0:
            raise _drive_error(
                f"delay_ms={delay_ms!r} at dt_ms={dt} is negative; the drive needs delay_ms >= 0"
            ) from exc
        else:
            raise _drive_error(
                f"delay_ms={delay_ms!r} at dt_ms={dt} rounds to 0 steps; the drive needs >= 1"
            ) from exc
    if delay_steps < 1:
        if not same_step:
            raise _drive_error(
                f"delay_ms={delay_ms!r} at dt_ms={dt} is {delay_steps} steps; the drive needs >= 1"
            )
        delay_steps = 0
    elif same_step:
        raise _drive_error(
            f"same_step=True with delay_ms={delay_ms!r} at dt_ms={dt} realizes to "
            f"{delay_steps} steps (>= 1); same_step admits only a delay rounding to "
            "0 steps -- omit same_step or set a sub-step delay"
        )
    seed = drive["seed"]
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise _drive_error(f"seed={seed!r} must be an int")
    targets = _adex_drive_targets(model, labels, wanted, drive)
    if grouped_rates is not None:
        out = _grouped_drive_specs(drive, grouped_rates, targets, dt, sim)
    elif has_schedule:
        schedule_hz = _checked_rate_schedule(drive, sim, int(targets.size))
        lam_sched = np.asarray(
            float(int(n_sources)) * np.asarray(schedule_hz, dtype=np.float64) * dt / 1000.0,
            dtype=np.float64,
        )
        out = {
            "ext_targets": targets,
            "ext_lambda": lam_sched if lam_sched.ndim == 2 else lam_sched.reshape(-1),
        }
    else:
        out = {
            "ext_targets": targets,
            "ext_lambda": float(int(n_sources) * float(rate_hz) * dt / 1000.0),
        }
    out.update(
        {
            "ext_weight_nS": float(weight_nS),
            "ext_receptor": int(receptor_names.index(mechanism)),
            "ext_delay_steps": int(delay_steps),
            "key": jax.random.PRNGKey(int(seed)),
        }
    )
    t_start_ms = drive.get("t_start_ms")
    t_stop_ms = drive.get("t_stop_ms")
    if (t_start_ms is None) != (t_stop_ms is None):
        missing = "t_stop_ms" if t_start_ms is not None else "t_start_ms"
        raise _drive_error(
            f"{dict(drive)!r} declares one window bound without the other; "
            f"declare t_start_ms and t_stop_ms together ({missing} is missing)"
        )
    if t_start_ms is not None:
        for key_name, bound in (("t_start_ms", t_start_ms), ("t_stop_ms", t_stop_ms)):
            if not (_finite_real(bound) and float(bound) >= 0.0):
                raise _drive_error(f"{key_name}={bound!r} must be a finite number >= 0 in ms")
        if not float(t_start_ms) < float(t_stop_ms):
            raise _drive_error(
                f"t_start_ms={t_start_ms!r} must be below t_stop_ms={t_stop_ms!r}"
            )
        n_steps = int(sim.n_steps)
        try:
            t0 = int(delay_steps_from_ms(float(t_start_ms), dt))
            t1 = int(delay_steps_from_ms(float(t_stop_ms), dt))
        except ValueError as exc:
            raise _drive_error(
                f"t_start_ms={t_start_ms!r} and t_stop_ms={t_stop_ms!r} at dt_ms={dt}: "
                f"{exc}"
            ) from exc
        if not (0 <= t0 < t1 <= n_steps):
            raise _drive_error(
                f"t_start_ms={t_start_ms!r} and t_stop_ms={t_stop_ms!r} realize to steps "
                f"{t0} and {t1} at dt_ms={dt}, which must satisfy "
                f"0 <= t_start < t_stop <= n_steps ({n_steps})"
            )
        out["ext_t_start_steps"] = t0
        out["ext_t_stop_steps"] = t1
    return out


# The CAMINOS silencing tags: the subset draw folds the silence seed through
# these, one per opt-in, never through the network or drive streams, so the
# default draws are untouched.
_SILENCE_TAG = 911
# The CAMINOS replacement tag (caminos_jax.py line 427): the replaced subset
# and its per-step Poisson draws fold the replace seed through this, never
# through the network or drive streams, so the default draws are untouched.
_REPLACE_TAG = 417


def adex_silence_kwargs(
    model: Model, sim: Any
) -> tuple[Any | None, int, dict[str, Any] | None]:
    """Mask, onset step and metadata record for ``Simulation(silence=...)``.

    Returns ``(mask, onset_step, record)``; ``(None, 0, None)`` when
    ``sim.silence`` is None (the kernel's historical path). The mask selects a
    ``round(fraction * N_type)`` subset per named type: per-type cell positions
    in neuron-index order, the subset drawn as the first entries of a
    permutation seeded from ``fold_in(fold_in(PRNGKey(seed), 911), j + 1)``
    over the sorted unique labels -- the CAMINOS ``manip_mask`` rule
    (``artifacts/etudes/papers/caminos/caminos_jax.py`` lines 432-467),
    generalized from PV/SOM to any declared cell type. The onset step realizes
    ``onset_ms`` by the route's time-grid rule (``delay_steps_from_ms``), so a
    positive sub-step onset is refused rather than silently rounded to 0.
    Unknown type names are refused here, where the model is known.
    """
    silence = sim.silence
    if silence is None:
        return None, 0, None
    labels = tuple(model.params["emitter"].labels)
    known = sorted(set(labels))
    fractions = dict(silence["fractions"])
    unknown = sorted(t for t in fractions if t not in known)
    if unknown:
        raise ValueError(
            f"Simulation(silence=...) names unknown cell type(s) {unknown}; "
            f"the model declares {known}"
        )
    seed = int(silence["seed"])
    onset_ms = float(silence.get("onset_ms", 0.0))
    try:
        onset_step = int(delay_steps_from_ms(onset_ms, float(sim.dt_ms)))
    except ValueError as exc:
        raise ValueError(
            f"Simulation(silence=...) onset_ms={onset_ms!r} at dt_ms={sim.dt_ms}: {exc}"
        ) from exc
    n = len(labels)
    mask = np.zeros((n,), dtype=bool)
    n_silenced: dict[str, int] = {}
    key0 = jax.random.fold_in(jax.random.PRNGKey(seed), _SILENCE_TAG)
    for j, cell_type in enumerate(known):
        frac = float(fractions.get(cell_type, 0.0))
        positions = np.asarray(
            [i for i, lab in enumerate(labels) if lab == cell_type], dtype=np.int64
        )
        n_sel = int(round(frac * int(positions.size)))
        n_silenced[cell_type] = n_sel
        if n_sel > 0:
            order = np.asarray(
                jax.random.permutation(jax.random.fold_in(key0, j + 1), int(positions.size))
            )
            mask[positions[np.asarray(order[:n_sel])]] = True
    record = {
        "fractions": {t: float(fractions[t]) for t in sorted(fractions)},
        "onset_ms": float(onset_ms),
        "onset_step": int(onset_step),
        "seed": int(seed),
        "n_silenced_per_type": {t: int(n_silenced[t]) for t in sorted(fractions)},
    }
    return mask, onset_step, record


def adex_replace_kwargs(
    model: Model, sim: Any
) -> tuple[Any | None, Any | None, Any | None, dict[str, Any] | None]:
    """Mask, per-cell Poisson means, draw key and metadata for ``Simulation(replace=...)``.

    Returns ``(mask, lam_vec, rep_key, record)``; ``(None, None, None, None)``
    when ``sim.replace`` is None (the kernel's historical path). The mask selects a
    ``round(fraction * N_type)`` subset per named type: per-type cell positions
    in neuron-index order, the subset drawn as the first entries of a
    permutation seeded from ``fold_in(fold_in(PRNGKey(seed), 417), j + 1)``
    over the sorted unique labels -- the CAMINOS ``manip_mask`` replace rule
    (``artifacts/etudes/papers/caminos/caminos_jax.py`` lines 432-467),
    generalized from PV/SOM to any declared cell type. ``lam_vec`` is a float
    ``[N]`` array holding ``rate_hz[type] * dt_ms / 1000`` on replaced cells
    and 0 elsewhere, after the CAMINOS per-type ``lam_rep``
    (``caminos_jax.py`` lines 708-720). The draw key is the distinct branch
    ``fold_in(fold_in(PRNGKey(seed), 417), 0)`` -- never a permutation key,
    since types are indexed ``j + 1`` -- folded per step in the kernel, so the
    drive key stream is untouched. Unknown type names are refused here, where
    the model is known.
    """
    replace = sim.replace
    if replace is None:
        return None, None, None, None
    labels = tuple(model.params["emitter"].labels)
    known = sorted(set(labels))
    fractions = dict(replace["fractions"])
    unknown = sorted(t for t in fractions if t not in known)
    if unknown:
        raise ValueError(
            f"Simulation(replace=...) names unknown cell type(s) {unknown}; "
            f"the model declares {known}"
        )
    rates = dict(replace["rate_hz"])
    seed = int(replace["seed"])
    dt_ms = float(sim.dt_ms)
    n = len(labels)
    mask = np.zeros((n,), dtype=bool)
    lam_vec = np.zeros((n,), dtype=np.float64)
    n_replaced: dict[str, int] = {}
    key0 = jax.random.fold_in(jax.random.PRNGKey(seed), _REPLACE_TAG)
    for j, cell_type in enumerate(known):
        frac = float(fractions.get(cell_type, 0.0))
        positions = np.asarray(
            [i for i, lab in enumerate(labels) if lab == cell_type], dtype=np.int64
        )
        n_sel = int(round(frac * int(positions.size)))
        n_replaced[cell_type] = n_sel
        if n_sel > 0:
            order = np.asarray(
                jax.random.permutation(jax.random.fold_in(key0, j + 1), int(positions.size))
            )
            chosen = positions[np.asarray(order[:n_sel])]
            mask[chosen] = True
            if cell_type not in rates:
                raise ValueError(
                    f"Simulation(replace=...) rate_hz lacks a rate for replaced "
                    f"type {cell_type!r}"
                )
            lam_vec[chosen] = float(rates[cell_type]) * dt_ms / 1000.0
    rep_key = jax.random.fold_in(key0, 0)
    record = {
        "fractions": {t: float(fractions[t]) for t in sorted(fractions)},
        "rate_hz": {t: float(rates[t]) for t in sorted(rates)},
        "seed": int(seed),
        "n_replaced_per_type": {t: int(n_replaced[t]) for t in sorted(fractions)},
    }
    return mask, lam_vec, rep_key, record


def adex_edge_gain_kwargs(
    model: Model, sim: Any
) -> tuple[Any | None, Any | None, Any | None, dict[str, Any] | None]:
    """Masks, schedule and metadata record for ``Simulation(edge_gain=...)``.

    Returns ``(mask, schedule, mask0, record)``; ``(None, None, None, None)``
    when ``sim.edge_gain`` is None (the kernel's historical path). The masks
    select every edge from a ``pre``-type cell to a ``post``-type cell, split
    into the delayed set (``mask``) and the delay-0 set (``mask0``) with the
    same zero-split :func:`adex_kernel_args` uses
    (:func:`_adex_edge_step_split`). Unknown type names are refused here,
    where the model is known.
    """
    gain = sim.edge_gain
    if gain is None:
        return None, None, None, None
    labels = tuple(model.params["emitter"].labels)
    known = sorted(set(labels))
    pre = gain["pre"]
    post = gain["post"]
    unknown = sorted(t for t in (pre, post) if t not in known)
    if unknown:
        raise ValueError(
            f"Simulation(edge_gain=...) names unknown cell type(s) {unknown}; "
            f"the model declares {known}"
        )
    st = model.static["adex"]
    lab = np.asarray(labels)
    pre_arr = np.asarray(st["pre"], dtype=np.int64)
    post_arr = np.asarray(st["post"], dtype=np.int64)
    full = (lab[pre_arr] == pre) & (lab[post_arr] == post)
    if not full.any():
        raise ValueError(
            f"Simulation(edge_gain=...) names cell-type pair '{pre}' -> '{post}' "
            "with no edges in the model; gain needs at least one edge"
        )
    sched = np.asarray(gain["schedule"], dtype=np.float64)
    if sched.shape != (int(sim.n_steps),):
        raise ValueError(
            f"Simulation(edge_gain=...) schedule length {sched.shape} != n_steps "
            f"{int(sim.n_steps)}"
        )
    zero, _, _ = _adex_edge_step_split(st, float(sim.dt_ms))
    mask = np.asarray(full[~zero], dtype=bool)
    mask0 = np.asarray(full[zero], dtype=bool)
    record = {
        "pre": str(pre),
        "post": str(post),
        "n_edges": int(full.sum()),
        "n_delay0_edges": int(mask0.sum()),
        "schedule": {
            "n_steps": int(sim.n_steps),
            "min": float(sched.min()),
            "max": float(sched.max()),
            "mean": float(sched.mean()),
        },
    }
    return mask, sched, mask0, record


def adex_source_feedback_kwargs(
    model: Model, sim: Any
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Kernel dict and JSON-safe metadata record for ``Simulation(source_feedback=...)``.

    Returns ``(None, None)`` when ``sim.source_feedback`` is None. Preserves JAX
    tracers (e.g. dynamic ``C`` inside ``jax.jit``) while validating mode and
    shapes against ``(N, n_r, sim.n_steps)``.
    """
    sf = sim.source_feedback
    if sf is None:
        return None, None
    N = int(jnp.shape(model.params["emitter"].C_pF)[0])
    n_r = len(model.static["adex"]["receptor_tau_ms"])
    validated = _validate_source_feedback(
        sf, N=N, n_r=n_r, n_steps=int(sim.n_steps), dtype=None
    )
    sf_arg: dict[str, Any] = {"lag_steps": int(validated["lag_steps"])}
    for key in ("R", "C", "q_replay"):
        if validated[key] is not None:
            sf_arg[key] = validated[key]
    record = {
        "mode": str(validated["mode"]),
        "m_sources": int(validated["M"]),
        "lag_steps": int(validated["lag_steps"]),
    }
    return sf_arg, record
