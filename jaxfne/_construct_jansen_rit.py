"""``construct()``/``simulate()`` support for the ``jansen_rit`` emitter family.

``Configuration.emitter(family="jansen_rit", jansen_rit_params=..., jansen_rit_drive=...)``
builds ``n`` independent Jansen-Rit columns (Jansen and Rit 1995; kernel
:func:`jaxfne.emitters_jansen_rit.simulate_jansen_rit`). One network unit is one
column: a neural mass of three populations with six per-synapse PSP states, so
the route has no neurons, no edges and no spikes. ``network(name=, n=)`` sets the
column count (``cell_types`` is optional and must be ``{"column": 1.0}``).

``jansen_rit_params`` takes ``A, B, a, b, e0, v0, r`` and ``C``; ``C1..C4``
default to the paper's ``C, 0.8 C, 0.25 C, 0.25 C`` and any of them may be given
explicitly. Omitted keys run the paper's standard set (:data:`JR_STANDARD`).

``jansen_rit_drive`` is the stationary input p(t) in pulses/s:
``{"kind": "uniform", "low": 120, "high": 320, "hold_ms": 2.0}`` draws one value
uniformly in ``[low, high]`` per ``hold_ms`` and holds it. The draw is seeded by
``Simulation.seed`` through ``numpy.random.default_rng(seed)`` for column 0 and
``default_rng([seed, column])`` for the others, so column 0 reproduces a
function-level run with the same drive bit for bit. Every Configuration,
Simulation and RuntimeConfig field outside :data:`JR_CONSUMED` must stay at its
default (named refusal).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp
import numpy as np

from ._config import Configuration
from ._construct_adex import _refuse, _unconsumed
from ._model import Model
from ._runtime_config import is_finite_real_scalar as _finite_real
from ._runtime_config import refuse_float64_without_x64
from .emitters_jansen_rit import _check_jansen_rit_scalars
from .paradigm import _require_non_bool_int

FAMILY = "jansen_rit"
COLUMN_TYPE = "column"

# The paper's standard set (Jansen and Rit 1995, Table 1; C = 135).
JR_STANDARD: dict[str, float] = {
    "A": 3.25, "B": 22.0, "a": 100.0, "b": 50.0, "C": 135.0, "e0": 2.5, "v0": 6.0, "r": 0.56,
}
# C1..C4 as multiples of C when not given explicitly.
JR_C_RATIOS: dict[str, float] = {"C1": 1.0, "C2": 0.8, "C3": 0.25, "C4": 0.25}
_PARAM_KEYS = ("A", "B", "a", "b", "C", "C1", "C2", "C3", "C4", "e0", "v0", "r")
_DRIVE_KEYS = ("kind", "low", "high", "hold_ms")
JR_DRIVE_DEFAULT: dict[str, Any] = {"kind": "uniform", "low": 120.0, "high": 320.0, "hold_ms": 2.0}

# Allowlist, same grammar as ``_construct_adex.ADEX_CONSUMED``: a field not listed must equal its default.
JR_CONSUMED = (
    ("Simulation", "duration_ms"),
    ("Simulation", "dt_ms"),
    ("Simulation", "seed"),
    ("Simulation", "runtime"),
    ("RuntimeConfig", "seed"),
    ("RuntimeConfig", "n_steps"),
    ("RuntimeConfig", "dtype"),
    ("Configuration", "networks", "*", "name"),
    ("Configuration", "networks", "*", "n"),
    ("Configuration", "networks", "*", "kind"),
    ("Configuration", "networks", "*", "cell_types", "**"),
    ("Configuration", "emitters", "*", "family"),
    ("Configuration", "emitters", "*", "jansen_rit_params", "**"),
    ("Configuration", "emitters", "*", "jansen_rit_drive", "**"),
    ("Configuration", "metadata", "dtype"),
    ("Configuration", "metadata", "dt_ms"),
    ("Configuration", "metadata", "duration_ms"),
)

_READOUT = "y1 - y2 of the Jansen-Rit column (EEG-like proxy, mV; not a calibrated scalp potential)"


@dataclass(frozen=True)
class JansenRitColumnParams:
    """Realized column constants of one ``jansen_rit`` model (shared by every column)."""

    A: float
    B: float
    a: float
    b: float
    C1: float
    C2: float
    C3: float
    C4: float
    e0: float
    v0: float
    r: float

    def as_dict(self) -> dict[str, float]:
        return {f.name: float(getattr(self, f.name)) for f in dataclasses.fields(self)}


def _emitter(cfg: Any) -> dict[str, Any]:
    emitters = list(getattr(cfg, "emitters", None) or [])
    if not emitters:
        raise ValueError("the jansen_rit route needs emitter(family='jansen_rit')")
    return dict(emitters[0])


def jansen_rit_params_from_config(cfg: Any) -> JansenRitColumnParams:
    """Resolve ``jansen_rit_params`` (paper defaults, ``C`` expanded by the paper's ratios) and check it."""
    declared = _emitter(cfg).get("jansen_rit_params")
    if declared is None:
        declared = {}
    if not isinstance(declared, Mapping):
        raise ValueError(
            f"emitter(jansen_rit_params={declared!r}) is not realized: it takes a mapping of "
            f"{list(_PARAM_KEYS)} to numbers"
        )
    unknown = sorted(str(k) for k in set(declared) - set(_PARAM_KEYS))
    if unknown:
        raise ValueError(
            f"jansen_rit_params key {unknown[0]!r} has no consumer; supported keys: {list(_PARAM_KEYS)}"
        )
    values = {**JR_STANDARD, **dict(declared)}
    for key in ("C", *JR_C_RATIOS):
        if key in declared and (isinstance(declared[key], bool) or not _finite_real(declared[key])):
            raise ValueError(f"jansen_rit_params {key}={declared[key]!r} is not realized: it takes a finite number")
    c = values["C"]
    explicit = {k: values[k] for k in JR_C_RATIOS if k in declared}
    if explicit and "C" not in declared and len(explicit) < len(JR_C_RATIOS):
        missing = sorted(set(JR_C_RATIOS) - set(explicit))
        raise ValueError(
            f"jansen_rit_params declares {sorted(explicit)} without C and without {missing}: give C (the others "
            "follow its ratios) or all of C1..C4, so no coupling silently comes from the default C"
        )
    try:
        expanded = {k: ratio * c for k, ratio in JR_C_RATIOS.items()}
    except TypeError:
        raise ValueError(f"jansen_rit_params C={c!r} is not realized: it takes a finite number") from None
    cs = {**expanded, **explicit}
    scalars = {k: values[k] for k in ("A", "B", "a", "b", "e0", "v0", "r")}
    # dt and n_steps are simulate-time; valid placeholders keep the shared scalar checks (type, finite, range).
    _check_jansen_rit_scalars(
        scalars["A"], scalars["B"], scalars["a"], scalars["b"],
        cs["C1"], cs["C2"], cs["C3"], cs["C4"],
        scalars["e0"], scalars["v0"], scalars["r"], 1.0e-4, 1,
    )
    return JansenRitColumnParams(**{k: float(v) for k, v in scalars.items()}, **{k: float(v) for k, v in cs.items()})


def jansen_rit_drive_from_config(cfg: Any) -> dict[str, Any]:
    """Resolve ``jansen_rit_drive`` (default: uniform 120-320 pulses/s held 2 ms) and check it."""
    declared = _emitter(cfg).get("jansen_rit_drive")
    if declared is None:
        return dict(JR_DRIVE_DEFAULT)
    if not isinstance(declared, Mapping):
        raise ValueError(
            f"emitter(jansen_rit_drive={declared!r}) is not realized: it takes a mapping "
            f"{{'kind': 'uniform', 'low', 'high', 'hold_ms'}}"
        )
    unknown = sorted(str(k) for k in set(declared) - set(_DRIVE_KEYS))
    if unknown:
        raise ValueError(f"jansen_rit_drive key {unknown[0]!r} has no consumer; supported keys: {list(_DRIVE_KEYS)}")
    drive = {**JR_DRIVE_DEFAULT, **dict(declared)}
    if drive["kind"] != "uniform":
        raise ValueError(
            f"jansen_rit_drive kind={drive['kind']!r} is not realized: the route draws 'uniform' p(t) only"
        )
    for key in ("low", "high", "hold_ms"):
        v = drive[key]
        if isinstance(v, bool) or not _finite_real(v):
            raise ValueError(f"jansen_rit_drive {key}={v!r} is not realized: it takes a finite number")
    if not float(drive["low"]) < float(drive["high"]):
        raise ValueError(
            f"jansen_rit_drive low={drive['low']!r} must be below high={drive['high']!r}"
        )
    if not float(drive["hold_ms"]) > 0.0:
        raise ValueError(f"jansen_rit_drive hold_ms={drive['hold_ms']!r} must be > 0")
    return {"kind": "uniform", "low": float(drive["low"]), "high": float(drive["high"]),
            "hold_ms": float(drive["hold_ms"])}


def jansen_rit_drive_array(drive: Mapping[str, Any], *, seed: int, column: int, n_steps: int, dt_ms: float) -> np.ndarray:
    """p(t) for one column: one uniform draw per ``hold_ms``, held; ``(n_steps,)`` float64."""
    if not _finite_real(dt_ms) or float(dt_ms) <= 0.0:
        raise ValueError(f"jansen_rit_drive_array dt_ms={dt_ms!r} must be a finite real number > 0")
    hold_raw = drive.get("hold_ms") if isinstance(drive, Mapping) else None
    if not _finite_real(hold_raw) or float(hold_raw) <= 0.0:
        raise ValueError(f"jansen_rit_drive hold_ms={hold_raw!r} must be a finite real number > 0")
    n_steps_i = _require_non_bool_int(n_steps, "n_steps", min_value=1)
    seed_i = _require_non_bool_int(seed, "seed")
    column_i = _require_non_bool_int(column, "column", min_value=0)
    dt_s = float(dt_ms) / 1000.0
    hold_s = float(hold_raw) / 1000.0
    # A hold longer than the run is one draw: cap it so the repeat never allocates beyond n_steps.
    per = min(max(1, int(round(hold_s / dt_s))), n_steps_i)
    n_draw = -(-n_steps_i // per)
    rng = np.random.default_rng(seed_i) if column_i == 0 else np.random.default_rng([seed_i, column_i])
    return np.repeat(rng.uniform(float(drive["low"]), float(drive["high"]), n_draw), per)[:n_steps_i]


def _column_count(cfg: Any) -> int:
    net = cfg.networks[0] if cfg.networks else {}
    if net.get("n") is None:
        raise ValueError("network(n=...) is required for the jansen_rit route: it sets the column count")
    n = net["n"]
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or int(n) < 1:
        raise ValueError(f"network(n={n!r}) is not realized for the jansen_rit route: it takes an integer >= 1")
    cell_types = net.get("cell_types")
    if cell_types is not None and not (
        isinstance(cell_types, Mapping)
        and set(cell_types) == {COLUMN_TYPE}
        and _finite_real(cell_types[COLUMN_TYPE])
        and float(cell_types[COLUMN_TYPE]) == 1.0
    ):
        raise ValueError(
            f"network(cell_types={cell_types!r}) is not realized for the jansen_rit route: one unit is one "
            f"column, so cell_types is omitted or {{'{COLUMN_TYPE}': 1.0}}"
        )
    return int(n)


def _runtime_defaults() -> dict[str, Any]:
    """RuntimeConfig's own default for each field (the route overrides none)."""
    from ._runtime_config import RuntimeConfig

    base = RuntimeConfig()
    return {f.name: getattr(base, f.name) for f in dataclasses.fields(RuntimeConfig)}


def refuse_jansen_rit_configuration(cfg: Configuration) -> None:
    """Refuse the first Configuration field the jansen_rit route does not consume (see ``JR_CONSUMED``)."""
    defaults = Configuration()
    metadata_default = {**_runtime_defaults(), **defaults.metadata}
    found: list[tuple[tuple, Any]] = []
    for f in dataclasses.fields(Configuration):
        default = metadata_default if f.name == "metadata" else getattr(defaults, f.name)
        value = getattr(cfg, f.name)
        _unconsumed(value, default, ("Configuration", f.name), found, consumed=JR_CONSUMED)
    if found:
        _refuse(*found[0], family=FAMILY)


def refuse_jansen_rit_simulation(sim: Any, cfg: Configuration) -> None:
    """Refuse the first Simulation or RuntimeConfig field the route does not consume, and a
    ``runtime(dt_ms=, duration_ms=)`` that conflicts with the Simulation's own values."""
    from ._runtime_config import RuntimeConfig
    from ._signals import Simulation

    defaults = Simulation()
    found: list[tuple[tuple, Any]] = []
    for f in dataclasses.fields(Simulation):
        _unconsumed(getattr(sim, f.name), getattr(defaults, f.name), ("Simulation", f.name), found, consumed=JR_CONSUMED)
    if sim.runtime is not None:
        runtime_defaults = _runtime_defaults()
        for f in dataclasses.fields(RuntimeConfig):
            _unconsumed(
                getattr(sim.runtime, f.name), runtime_defaults[f.name], ("RuntimeConfig", f.name), found,
                consumed=JR_CONSUMED,
            )
    if found:
        _refuse(*found[0], family=FAMILY)
    for key, want in (("dt_ms", sim.dt_ms), ("duration_ms", sim.duration_ms)):
        have = cfg.metadata.get(key)
        if have is not None:
            if not _finite_real(have):
                raise ValueError(f"runtime({key}={have!r}) must be a finite real number")
            if float(have) != float(want):
                raise ValueError(
                    f"runtime({key}={have!r}) conflicts with Simulation({key}={want!r}): set {key} on Simulation only"
                )


def construct_jansen_rit_model(cfg: Configuration) -> Model:
    """Build a :class:`Model` of ``n`` independent Jansen-Rit columns (see module docstring)."""
    from ._construct_core import _construct_build_static

    refuse_jansen_rit_configuration(cfg)
    n = _column_count(cfg)
    params = jansen_rit_params_from_config(cfg)
    drive = jansen_rit_drive_from_config(cfg)
    static = _construct_build_static(cfg, geometry_meta=None)
    rows = [{"neuron_id": i, "area": FAMILY, "layer": FAMILY, "cell_type": COLUMN_TYPE} for i in range(n)]
    static["neuron_metadata"] = rows
    static["neuron_metadata_summary"] = {
        "n_rows": n, "areas": [FAMILY], "layers": [FAMILY], "cell_types": [COLUMN_TYPE],
    }
    static[FAMILY] = {
        "n_columns": n,
        "params": params.as_dict(),
        "drive": drive,
        "network": cfg.networks[0].get("name") if cfg.networks else None,
        "network_kind": cfg.networks[0].get("kind") if cfg.networks else None,
    }
    dtype_name = str(cfg.metadata.get("dtype", "float32"))
    refuse_float64_without_x64(dtype_name)
    dtype = jnp.dtype(dtype_name)
    return Model(
        cfg=cfg,
        params={"emitter": params, "positions": jnp.zeros((n, 3), dtype=dtype), "edge_list": None},
        static=static,
    )
