"""Signals/Objective schema, trial specs, and paradigm-adjacent readout types.

Split out of ``jaxfne/core.py`` (second slice of the core.py monolith split,
see ``docs/v047_refactor_audit.md``). ``jaxfne/core.py`` re-exports every
symbol here for backward compatibility -- import from ``jaxfne.core``, not
this module, unless you are working on core.py itself.

One-directional dependency: this module is consumed by ``Model``/``construct``
(still in core.py) via the metric/objective-evaluation helpers below; nothing
here calls back into ``Model`` or ``Configuration``.
"""

from __future__ import annotations

import hashlib
import math
import numbers
import warnings
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Mapping, Optional, Sequence, Union

import jax
import jax.numpy as jnp

from .fields import FieldOutput
from .io import config_hash, json_safe
from .experimental_hpc.contracts import SelectorSpec
from ._runtime_config import RuntimeConfig, is_finite_real_scalar, is_real_scalar, refuse_float64_without_x64
from .paradigm import (
    ParadigmEvent,
    ParadigmCondition,
    Paradigm,
    paradigm,
    evoked_l4_drive_paradigm,
    omission_oddball_paradigm,
    coop_omission_oddball_paradigm,
    coop_omission_oddball_for_model,
    coop_omission_oddball_for_neuronal_tensor,
    paradigm_target_indices_from_model,
    general_sequential_oddball_paradigm,
    general_delayed_match_to_sample_paradigm,
)


# Ablation modes the simulate kernels consume (``_model_simulate``); any other
# label would be stored and never executed.
_ABLATION_MODES = frozenset({"E_silence", "I_silence", "disconnected_null", "shuffled_timing"})


def _n_steps_from_grid(duration_ms: float, dt_ms: float, *, owner: str) -> int:
    """Step count for a user-supplied duration on a fixed timestep grid.

    ``duration_ms / dt_ms`` must be an integer within 1e-9 relative tolerance
    (mirroring ``edge_delay_steps_from_ms``); off-grid durations raise rather
    than round.
    """
    quotient = float(duration_ms) / float(dt_ms)
    nearest = round(quotient)
    if abs(quotient - nearest) > 1e-9 * max(1.0, abs(quotient)):
        raise ValueError(
            f"{owner} duration_ms must be grid-aligned to dt_ms "
            f"(duration_ms/dt_ms not integer within tolerance; "
            f"duration_ms={duration_ms}, dt_ms={dt_ms})"
        )
    return int(nearest)


def _grid_step_index(t_ms: float, dt_ms: float) -> int:
    """First grid step at or after ``t_ms`` on the grid ``k * dt_ms``.

    An on-grid time (within 1e-6 relative) maps to its own step, so float error in
    ``t_ms / dt_ms`` (``int(0.7 / 0.1) == 6``; a float32 ``dt_ms`` of 0.1 makes
    ``100 / dt_ms`` 999.99998) never drops a step; an off-grid time maps to the next
    step. A half-open window ``[t0, t1)`` covers steps ``[_grid_step_index(t0),
    _grid_step_index(t1))``.
    """
    quotient = float(t_ms) / float(dt_ms)
    nearest = round(quotient)
    if abs(quotient - nearest) <= min(1e-6 * max(1.0, abs(quotient)), 1e-3):
        return int(nearest)
    return int(math.ceil(quotient))


def _validate_gaussian_drive(value: Any) -> None:
    """Refuse a malformed ``Simulation.gaussian_drive`` declaration.

    The only accepted form is ``{"std_by_cell_type": {cell_type: std}}`` with
    every std a finite real >= 0 (bools and strings refused, never coerced).
    Whether the mapping covers the model's cell types is checked at simulate
    time, where the model is known.
    """
    if not isinstance(value, Mapping):
        raise ValueError(
            "Simulation.gaussian_drive must be a mapping "
            f"{{'std_by_cell_type': {{cell_type: std}}}}; got {value!r}"
        )
    extra = sorted(str(k) for k in value if k != "std_by_cell_type")
    if extra:
        raise ValueError(
            f"Simulation.gaussian_drive key(s) {extra} are not recognised; the only "
            "key is 'std_by_cell_type'"
        )
    if "std_by_cell_type" not in value:
        raise ValueError("Simulation.gaussian_drive requires the key 'std_by_cell_type'")
    stds = value["std_by_cell_type"]
    if not isinstance(stds, Mapping) or not stds:
        raise ValueError(
            "Simulation.gaussian_drive['std_by_cell_type'] must be a non-empty mapping "
            f"from cell type to std; got {stds!r}"
        )
    for cell_type, std in stds.items():
        if (
            not is_real_scalar(std)
            or not math.isfinite(float(std))
            or float(std) < 0.0
        ):
            raise ValueError(
                f"Simulation.gaussian_drive std_by_cell_type[{cell_type!r}] must be a "
                f"finite number >= 0; got {std!r}"
            )


def _validate_poisson_drive_container(poisson: Any) -> None:
    """Refuse a ``poisson_drive`` whose container is neither a mapping nor a non-empty list.

    Each entry is validated where it is realized (``check_current_route_poisson_drive``).
    """
    if isinstance(poisson, Mapping):
        return
    if isinstance(poisson, (list, tuple)) and poisson and all(
            isinstance(entry, Mapping) for entry in poisson):
        return
    raise ValueError(
        "Simulation.poisson_drive must be None, a mapping, or a non-empty list of mappings "
        f"(one per population); got {poisson!r}"
    )


_SILENCE_KEYS = ("fractions", "onset_ms", "seed")

_REPLACE_KEYS = ("fractions", "rate_hz", "seed")

_EDGE_GAIN_KEYS = ("pre", "post", "schedule")


def _validate_edge_gain(value: Any, n_steps: int) -> None:
    """Refuse a malformed ``Simulation.edge_gain`` declaration.

    The accepted form is ``{"pre": cell_type, "post": cell_type, "schedule":
    [n_steps]}``: ``pre``/``post`` are non-empty cell-type name strings (whether
    the model declares them is checked at simulate time, where the model is
    known) and ``schedule`` is a 1-d array of ``n_steps`` finite entries >= 0
    (bools refused, never coerced).
    """
    if not isinstance(value, Mapping):
        raise ValueError(
            "Simulation.edge_gain must be None or a mapping "
            "{'pre': cell_type, 'post': cell_type, 'schedule': [n_steps]}; "
            f"got {value!r}"
        )
    unknown = sorted(str(k) for k in value if k not in _EDGE_GAIN_KEYS)
    if unknown:
        raise ValueError(
            f"Simulation.edge_gain has unknown key(s) {unknown}; "
            f"the only keys are {list(_EDGE_GAIN_KEYS)}"
        )
    for key in ("pre", "post", "schedule"):
        if key not in value:
            raise ValueError(f"Simulation.edge_gain requires the key {key!r}")
    for key in ("pre", "post"):
        name = value[key]
        if isinstance(name, bool) or not isinstance(name, str) or not name:
            raise ValueError(
                f"Simulation.edge_gain {key} must be a non-empty cell-type name "
                f"string; got {name!r}"
            )
    import numpy as _np_gain

    raw = value["schedule"]
    if isinstance(raw, (bool, _np_gain.bool_)):
        raise ValueError(
            "Simulation.edge_gain schedule must be a 1-d array of n_steps "
            f"finite entries >= 0, not bools; got {raw!r}"
        )
    if isinstance(raw, (list, tuple)) and any(
        isinstance(x, (bool, _np_gain.bool_)) for x in raw
    ):
        raise ValueError(
            "Simulation.edge_gain schedule must hold finite entries >= 0, "
            "not bools"
        )
    try:
        raw_arr = _np_gain.asarray(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Simulation.edge_gain schedule must be a 1-d array of n_steps "
            f"finite entries >= 0; got {raw!r}"
        ) from exc
    if raw_arr.dtype == _np_gain.bool_ or (
        raw_arr.dtype == object
        and any(isinstance(x, (bool, _np_gain.bool_)) for x in raw_arr.flat)
    ):
        raise ValueError(
            "Simulation.edge_gain schedule must hold finite entries >= 0, "
            "not bools"
        )
    if _np_gain.iscomplexobj(raw_arr) or (
        raw_arr.dtype == object and any(isinstance(x, complex) for x in raw_arr.flat)
    ):
        raise ValueError(
            "Simulation.edge_gain schedule must hold real finite entries >= 0, "
            f"not complex values; got {raw!r}"
        )
    try:
        sched = _np_gain.asarray(raw, dtype=_np_gain.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Simulation.edge_gain schedule must be a 1-d array of n_steps "
            f"finite entries >= 0; got {raw!r}"
        ) from exc
    if sched.ndim != 1 or sched.shape[0] != int(n_steps):
        raise ValueError(
            f"Simulation.edge_gain schedule length {sched.shape} != n_steps "
            f"{int(n_steps)}"
        )
    if not _np_gain.all(_np_gain.isfinite(sched)):
        raise ValueError(
            "Simulation.edge_gain schedule must hold finite entries"
        )
    if _np_gain.any(sched < 0.0):
        raise ValueError(
            "Simulation.edge_gain schedule must hold entries >= 0; "
            f"got min {float(sched.min())}"
        )


def _validate_silence(value: Any) -> None:
    """Refuse a malformed ``Simulation.silence`` declaration.

    The accepted form is ``{"fractions": {cell_type: fraction}, "seed": int}``
    with an optional ``"onset_ms"`` (finite, >= 0, default 0): every fraction
    in [0, 1] (bools refused, never coerced) and ``seed`` an int. Whether the
    named types exist in the model is checked at simulate time, where the
    model is known.
    """
    if not isinstance(value, Mapping):
        raise ValueError(
            "Simulation.silence must be None or a mapping "
            f"{{'fractions': {{cell_type: fraction}}, 'seed': int}}; got {value!r}"
        )
    unknown = sorted(str(k) for k in value if k not in _SILENCE_KEYS)
    if unknown:
        raise ValueError(
            f"Simulation.silence has unknown key(s) {unknown}; "
            f"the only keys are {list(_SILENCE_KEYS)}"
        )
    if "fractions" not in value:
        raise ValueError("Simulation.silence requires the key 'fractions'")
    fractions = value["fractions"]
    if not isinstance(fractions, Mapping) or not fractions:
        raise ValueError(
            "Simulation.silence['fractions'] must be a non-empty mapping "
            f"from cell type to fraction; got {fractions!r}"
        )
    for cell_type, fraction in fractions.items():
        if (
            not is_real_scalar(fraction)
            or not math.isfinite(float(fraction))
            or not 0.0 <= float(fraction) <= 1.0
        ):
            raise ValueError(
                f"Simulation.silence fractions[{cell_type!r}] must be a "
                f"finite number in [0, 1]; got {fraction!r}"
            )
    if "seed" not in value:
        raise ValueError("Simulation.silence requires the key 'seed'")
    seed = value["seed"]
    if isinstance(seed, bool) or not isinstance(seed, numbers.Integral):
        raise ValueError(f"Simulation.silence seed must be an int; got {seed!r}")
    onset_ms = value.get("onset_ms", 0.0)
    if (
        not is_real_scalar(onset_ms)
        or not math.isfinite(float(onset_ms))
        or float(onset_ms) < 0.0
    ):
        raise ValueError(
            f"Simulation.silence onset_ms must be a finite number >= 0 in ms; "
            f"got {onset_ms!r}"
        )


def _validate_replace(value: Any) -> None:
    """Refuse a malformed ``Simulation.replace`` declaration.

    The accepted form is ``{"fractions": {cell_type: fraction}, "rate_hz":
    {cell_type: float}, "seed": int}``: every fraction in [0, 1] (bools
    refused, never coerced); ``rate_hz`` a non-empty mapping from cell type
    to a finite number >= 0, with a rate for every replaced type (fraction
    > 0) and no rate for a type absent from ``fractions``; ``seed`` an int.
    Whether the named types exist in the model is checked at simulate time,
    where the model is known.
    """
    if not isinstance(value, Mapping):
        raise ValueError(
            "Simulation.replace must be None or a mapping "
            f"{{'fractions': {{cell_type: fraction}}, 'rate_hz': float, 'seed': int}}; "
            f"got {value!r}"
        )
    unknown = sorted(str(k) for k in value if k not in _REPLACE_KEYS)
    if unknown:
        raise ValueError(
            f"Simulation.replace has unknown key(s) {unknown}; "
            f"the only keys are {list(_REPLACE_KEYS)}"
        )
    if "fractions" not in value:
        raise ValueError("Simulation.replace requires the key 'fractions'")
    fractions = value["fractions"]
    if not isinstance(fractions, Mapping) or not fractions:
        raise ValueError(
            "Simulation.replace['fractions'] must be a non-empty mapping "
            f"from cell type to fraction; got {fractions!r}"
        )
    for cell_type, fraction in fractions.items():
        if (
            not is_real_scalar(fraction)
            or not math.isfinite(float(fraction))
            or not 0.0 <= float(fraction) <= 1.0
        ):
            raise ValueError(
                f"Simulation.replace fractions[{cell_type!r}] must be a "
                f"finite number in [0, 1]; got {fraction!r}"
            )
    if "rate_hz" not in value:
        raise ValueError("Simulation.replace requires the key 'rate_hz'")
    rate_hz = value["rate_hz"]
    if not isinstance(rate_hz, Mapping) or not rate_hz:
        raise ValueError(
            "Simulation.replace rate_hz must be a non-empty mapping "
            f"from cell type to rate in Hz; got {rate_hz!r}"
        )
    for cell_type, rate in rate_hz.items():
        if cell_type not in fractions:
            raise ValueError(
                f"Simulation.replace rate_hz[{cell_type!r}] names a type absent "
                f"from fractions {sorted(fractions)}"
            )
        if (
            not is_real_scalar(rate)
            or not math.isfinite(float(rate))
            or float(rate) < 0.0
        ):
            raise ValueError(
                f"Simulation.replace rate_hz[{cell_type!r}] must be a "
                f"finite number >= 0 in Hz; got {rate!r}"
            )
    missing = sorted(
        t for t, frac in fractions.items() if float(frac) > 0.0 and t not in rate_hz
    )
    if missing:
        raise ValueError(
            f"Simulation.replace rate_hz lacks a rate for replaced type(s) {missing}"
        )
    if "seed" not in value:
        raise ValueError("Simulation.replace requires the key 'seed'")
    seed = value["seed"]
    if isinstance(seed, bool) or not isinstance(seed, numbers.Integral):
        raise ValueError(f"Simulation.replace seed must be an int; got {seed!r}")


@dataclass(frozen=True)
class Simulation:
    """Immutable specification of one simulation run.

    Fields: ``duration_ms`` and ``dt_ms`` (milliseconds; both must be positive
    and finite), ``seed`` (PRNG seed), ``plasticity`` (must be ``0.0``: a
    non-zero gain label is refused at construction because no kernel reads
    it -- only ``metadata["plasticity_gain"]`` records the admitted zero.
    Engage real plasticity via ``RuntimeConfig(enable_hdp=...)`` /
    homeostasis params, i.e. ``jaxfne.hdp_network.enable_plasticity`` or
    ``jaxfne.plasticity.STDPPlasticityConfig``),
    ``record_sources``/``record_fields`` (recording toggles), ``poisson_drive``
    (optional drive spec: one mapping, or a non-empty list of mappings with
    pairwise disjoint ``(area, layer, cell_type)`` targets, realized on the lif
    route only; the list sums one drive per population), ``runtime``
    (:class:`RuntimeConfig` override), and
    ``ablation`` (None or one of ``E_silence``, ``I_silence``,
    ``disconnected_null``, ``shuffled_timing``). ``n_steps`` is
    ``duration_ms / dt_ms``, which must be an integer within 1e-9 relative
    tolerance (off-grid durations raise) and must be > 0. Seed and n_steps belong to
    the Simulation: a ``runtime`` carrying different non-zero values is refused.

    ``gaussian_drive`` (None = undeclared) is ``{"std_by_cell_type": {cell_type:
    std}}``. It sets each cell's stochastic-current coefficient: the ``noise_scale``
    that the Izhikevich kernels take, defined at the 0.5 ms reference step and
    scaled by ``sqrt(0.5/dt_ms)`` exactly as the existing current is, so the
    existing seed stream drives it and no new noise key is added. It is realized
    on the Izhikevich routes (edge undelayed and delayed, ``receptor_exponential``,
    dense in default and ``net_m`` order, homeostatic, HDP, and continuation). It is
    refused on the other emitter families, in ``simulate_batch`` (which does not
    consume it), together with ``hdp_params['noise_scale']``, and, on ``net_m``, unless
    every std is zero. The mapping must cover every model cell type and name no
    other; that is checked at simulate time.

    ``silence`` (None = undeclared) is ``{"fractions": {cell_type: fraction},
    "onset_ms": float, "seed": int}``. It masks the emitted spikes of a
    ``round(fraction * N_type)`` per-type subset from an onset step while each
    cell's own state keeps evolving, after CAMINOS ``manip_mask``
    (``artifacts/etudes/papers/caminos/caminos_jax.py`` lines 432-467) and the
    step-loop mask (lines 812, 840-846). It is realized on the AdEx route only;
    every other emitter family refuses a non-None value.

    ``replace`` (None = undeclared) is ``{"fractions": {cell_type: fraction},
    "rate_hz": {cell_type: float}, "seed": int}``. It replaces the emitted spikes of a
    ``round(fraction * N_type)`` per-type subset by an independent per-step
    Poisson draw at that type's ``rate_hz``, after CAMINOS ``manip_mask``
    (``artifacts/etudes/papers/caminos/caminos_jax.py`` lines 432-467) and the
    step-loop replacement (lines 833-839), which the emitted spike still
    enters the delay ring through. It is realized on the AdEx route only;
    every other emitter family refuses a non-None value.

    ``edge_gain`` (None = undeclared) is ``{"pre": cell_type, "post": cell_type,
    "schedule": [n_steps]}``. It scales the conductance weight ``|w|`` of every
    edge from a ``pre``-type cell to a ``post``-type cell by the per-step factor
    ``schedule[t]`` (finite, >= 0). It is realized on the AdEx route only;
    every other emitter family refuses a non-None value.

    ``source_feedback`` (None = undeclared) is a mapping selecting one of three
    source-current feedback modes on the AdEx route only: ``record_only``
    (``{"R": [M, N, n_r]}``), ``closed_loop`` (``{"R": [M, N, n_r], "C": [N, M]}``),
    or ``replay`` (``{"C": [N, M], "q_replay": [n_steps, M]}``), with optional
    ``lag_steps >= 1`` (default 1). Records ``Signals.q`` of shape ``(n_steps, M)``
    and feeds causal delayed source feedback into step 4 (subtracting self-coupling
    in ``closed_loop``; omitted in ``replay``). Refused on all other families.
    """

    duration_ms: float = 1000.0
    dt_ms: float = 0.05
    # ``plasticity`` admits only ``0.0``: the gain label was never wired into
    # any kernel (it only reached ``metadata["plasticity_gain"]``), so a
    # non-zero value is refused instead of silently doing nothing. Engage
    # real plasticity through ``jaxfne.hdp_network.enable_plasticity`` or
    # ``jaxfne.plasticity.STDPPlasticityConfig``.
    plasticity: float = 0.0
    seed: int = 0
    record_sources: bool = True
    record_fields: bool = True
    poisson_drive: Optional[Union[dict, list]] = None
    background_noise: Optional[Any] = None
    runtime: RuntimeConfig | None = None
    ablation: Optional[str] = None
    gaussian_drive: Optional[dict] = None
    silence: Optional[dict] = None
    replace: Optional[dict] = None
    edge_gain: Optional[dict] = None
    source_feedback: Optional[dict] = None
    axial_source_mode: Optional[str] = None

    def __post_init__(self) -> None:
        if self.background_noise is not None:
            from .neuronal_tensor import BackgroundNoise

            if isinstance(self.background_noise, dict):
                object.__setattr__(
                    self, "background_noise", BackgroundNoise(**self.background_noise)
                )
            elif not isinstance(self.background_noise, BackgroundNoise):
                raise TypeError(
                    f"Simulation.background_noise must be a BackgroundNoise or dict; got {type(self.background_noise).__name__}"
                )
        if not (math.isfinite(self.duration_ms) and self.duration_ms > 0):
            raise ValueError(
                f"Simulation.duration_ms must be positive and finite; got {self.duration_ms!r}"
            )
        if not (math.isfinite(self.dt_ms) and self.dt_ms > 0):
            raise ValueError(
                f"Simulation.dt_ms must be positive and finite; got {self.dt_ms!r}"
            )
        n = _n_steps_from_grid(self.duration_ms, self.dt_ms, owner="Simulation")
        if n <= 0:
            raise ValueError(
                f"Simulation produces n_steps={n} <= 0 for "
                f"duration_ms={self.duration_ms}, dt_ms={self.dt_ms}"
            )
        if self.ablation is not None and self.ablation not in _ABLATION_MODES:
            raise ValueError(
                f"Simulation.ablation must be None or one of {sorted(_ABLATION_MODES)}; "
                f"got {self.ablation!r}"
            )
        if self.gaussian_drive is not None:
            _validate_gaussian_drive(self.gaussian_drive)
        if self.silence is not None:
            _validate_silence(self.silence)
        if self.replace is not None:
            _validate_replace(self.replace)
        if self.edge_gain is not None:
            _validate_edge_gain(self.edge_gain, n)
        if self.source_feedback is not None:
            from .emitters_adex import _validate_source_feedback

            _validate_source_feedback(self.source_feedback, n_steps=n)
        if self.axial_source_mode is not None and self.axial_source_mode not in ("i_ax_solved", "i_ax_active"):
            raise ValueError(
                "Simulation.axial_source_mode must be None, 'i_ax_solved', or 'i_ax_active'; "
                f"got {self.axial_source_mode!r}"
            )
        if self.poisson_drive is not None:
            _validate_poisson_drive_container(self.poisson_drive)
        if self.plasticity != 0:
            raise ValueError(
                f"Simulation.plasticity={self.plasticity!r} is refused: the gain "
                "label is not read by any kernel (only the admitted zero "
                "reaches metadata['plasticity_gain']), so a non-zero value "
                "would silently do nothing. Engage real plasticity through "
                "jaxfne.hdp_network.enable_plasticity or "
                "jaxfne.plasticity.STDPPlasticityConfig, or leave plasticity=0.0"
            )
        # Simulation owns seed and n_steps (resolved_runtime overrides the
        # runtime's); a runtime carrying different non-default values is refused
        # instead of silently overridden.
        if self.runtime is not None:
            if self.runtime.seed not in (0, self.seed):
                raise ValueError(
                    f"runtime.seed={self.runtime.seed} conflicts with Simulation.seed="
                    f"{self.seed}; set the seed on Simulation only"
                )
            if self.runtime.n_steps not in (0, n):
                raise ValueError(
                    f"runtime.n_steps={self.runtime.n_steps} conflicts with the "
                    f"Simulation's n_steps={n}; set duration_ms/dt_ms on Simulation only"
                )

    @property
    def n_steps(self) -> int:
        return _n_steps_from_grid(self.duration_ms, self.dt_ms, owner="Simulation")

    @property
    def resolved_runtime(self) -> RuntimeConfig:
        base = self.runtime or RuntimeConfig(seed=self.seed, n_steps=self.n_steps)
        return replace(base, seed=self.seed, n_steps=self.n_steps)

    def with_seed(self, seed: int) -> "Simulation":
        """Reseed the run; a nested runtime's non-zero seed follows."""
        runtime = self.runtime
        if runtime is not None and runtime.seed != 0:
            runtime = replace(runtime, seed=int(seed))
        return replace(self, seed=int(seed), runtime=runtime)

    def with_plasticity(self, gain: float) -> "Simulation":
        return replace(self, plasticity=float(gain))


@dataclass(frozen=True)
class Probe:
    """Immutable declaration of a readout probe.

    ``name`` identifies the probe; ``modes`` is the sequence of requested
    readout keys (e.g. ``"spikes"``, ``"V_m"``, ``"lfp_proxy"``,
    ``"csd_proxy"``); ``metadata`` carries optional JSON-safe annotations. All
    field-derived modes are proxy readouts, not physical measurements.
    """

    name: str
    modes: Sequence[str]
    metadata: dict[str, Any] = field(default_factory=dict)


# v0.3.29 signal-access key aliases. Maps user-facing keys to the real
# underlying attribute. Only real, present readouts are listed: the core proxy
# field carries lfp/csd/phi_e/source proxies; there is NO eeg/meg/emm readout.
_SIGNALS_GET_KEY_ALIASES: dict[str, str] = {
    "vm": "V_m", "v_m": "V_m", "voltage": "V_m", "V_m": "V_m",
    "spk": "spikes", "spike": "spikes", "spikes": "spikes", "raster": "spikes",
    "src": "sources", "source": "sources", "sources": "sources",
    "lfp": "lfp_proxy", "lfp_proxy": "lfp_proxy",
    "csd": "csd_proxy", "csd_proxy": "csd_proxy",
    "phi_e": "phi_e_proxy", "phi": "phi_e_proxy", "phi_e_proxy": "phi_e_proxy",
    "field_source": "source_proxy", "source_proxy": "source_proxy",
    # Probe-only readouts (not on FieldOutput); aliases normalize config vocabulary.
    # `*_like` names are fully retired (no aliases): use `*_proxy` only.
    "eeg": "eeg_proxy", "eeg_proxy": "eeg_proxy",
    "meg": "meg_proxy", "meg_proxy": "meg_proxy",
    "emm": "emm_proxy", "emm_proxy": "emm_proxy",
    "q": "q",
    "vd": "V_d", "v_d": "V_d", "V_d": "V_d",
    "i_ax_solved": "I_ax_solved", "I_ax_solved": "I_ax_solved",
    "i_ax_raw": "I_ax_raw", "I_ax_raw": "I_ax_raw",
    "i_ax_active": "I_ax_active", "I_ax_active": "I_ax_active",
    "i_reset": "I_reset", "I_reset": "I_reset",
}
# Signals whose neuron axis is the trailing axis (length == n_units).
_SIGNALS_GET_NEURON_AXIS_KEYS = frozenset({
    "V_m", "V_d", "spikes", "sources", "I_ax_solved", "I_ax_raw", "I_ax_active", "I_reset",
})
# Field readouts are laminar/contact-indexed, not neuron-indexed.
_SIGNALS_GET_FIELD_KEYS = frozenset({"lfp_proxy", "csd_proxy", "phi_e_proxy", "source_proxy"})


def emits_no_spikes(signals: "Signals") -> bool:
    """True for a route whose ``spikes`` array is an all-False placeholder (a neural mass, no neurons)."""
    return signals.metadata.get("emitter_family") == "jansen_rit"


@dataclass(frozen=True)
class Signals:
    """Simulation output container holding multiple arrays."""

    time_ms: jax.Array
    V_m: jax.Array
    spikes: jax.Array
    sources: Optional[jax.Array]
    field: Optional[FieldOutput]
    metadata: dict[str, Any]
    q: Optional[jax.Array] = None
    V_d: Optional[jax.Array] = None
    I_ax_solved: Optional[jax.Array] = None
    I_ax_raw: Optional[jax.Array] = None
    I_ax_active: Optional[jax.Array] = None
    I_reset: Optional[jax.Array] = None

    def summary(self) -> dict[str, Any]:
        """Return compact JSON-safe signal diagnostics for notebooks."""
        from .io import json_safe
        dt_ms = float(self.time_ms[1] - self.time_ms[0]) if self.time_ms.shape[0] > 1 else None
        spiking = not emits_no_spikes(self)
        return json_safe({
            "n_steps": int(self.time_ms.shape[0]),
            "n_units": int(self.V_m.shape[1]) if self.V_m.ndim == 2 else None,
            "dt_ms": dt_ms,
            "spike_count_total": float(jnp.sum(self.spikes)) if spiking else None,
            "spike_rate_hz_mean": (
                float(jnp.mean(self.spikes) * (1000.0 / dt_ms)) if dt_ms and spiking else None
            ),
            "V_m_mean": float(jnp.mean(self.V_m)),
            "field_status": "present" if self.field is not None else "absent",
            "field_claim_level": self.metadata.get("field_claim_level", "proxy_readout"),
        })

    def get(
        self,
        key: str,
        *,
        selector: "Optional[SelectorSpec]" = None,
        area: Optional[Any] = None,
        layer: Optional[Any] = None,
        cell_type: Optional[Any] = None,
        ids: Optional[Sequence[int]] = None,
        trial: Optional[int] = None,
        as_numpy: bool = False,
    ) -> Any:
        """Return a named signal array, optionally filtered to selected neurons.

        Key aliases (case-sensitive): ``vm``/``V_m``/``voltage`` -> V_m;
        ``spk``/``spikes``/``raster`` -> spikes; ``src``/``sources`` -> sources;
        ``lfp``/``csd``/``phi_e`` -> the corresponding laminar proxy readout;
        ``field_source`` -> field source proxy. Unknown keys raise ``KeyError``
        listing the available ones.

        A selector (either a ``SelectorSpec`` or the ``area``/``layer``/
        ``cell_type``/``ids`` fields, not both) filters neuron-indexed signals
        (V_m, spikes, sources) along their trailing axis. Selectors on laminar
        field readouts raise ``ValueError`` (no declared neuron axis). Selection
        requires ``metadata['neuron_metadata']``; if absent it raises
        ``ValueError`` rather than guessing.

        ``trial`` is not supported: core ``Signals`` has no declared trial axis,
        so any ``trial`` argument raises ``NotImplementedError``.
        """
        if trial is not None:
            raise NotImplementedError(
                "Signals.get(..., trial=...) is not supported: core Signals has no "
                "declared trial axis (V_m is (n_steps, n_units)). Use "
                "jtfne.run_trials(...)/Model.run_trials(...) or "
                "tutorial_utils.simulate_laminar_trials(...) for multi-trial data, "
                "or index the array directly once trial semantics are explicit."
            )

        field_args = (area, layer, cell_type, ids)
        if selector is not None and any(x is not None for x in field_args):
            raise ValueError(
                "Pass either selector=SelectorSpec(...) or the area/layer/cell_type/ids "
                "fields, not both."
            )
        if selector is None and any(x is not None for x in field_args):
            selector = SelectorSpec(
                area=area,
                layer=layer,
                cell_type=cell_type,
                ids=tuple(ids) if ids is not None else None,
            )

        if key not in _SIGNALS_GET_KEY_ALIASES:
            available = ", ".join(sorted(_SIGNALS_GET_KEY_ALIASES))
            raise KeyError(f"Unknown signal key {key!r}. Available: {available}")
        attr = _SIGNALS_GET_KEY_ALIASES[key]

        if attr == "V_m":
            arr = self.V_m
        elif attr == "spikes":
            arr = self.spikes
        elif attr == "sources":
            if self.sources is None:
                raise ValueError("sources not recorded (run with record_sources=True)")
            arr = self.sources
        elif attr == "q":
            if self.q is None:
                raise ValueError("q not recorded (run with Simulation(source_feedback=...))")
            arr = self.q
        elif attr in ("V_d", "I_ax_solved", "I_ax_raw", "I_ax_active", "I_reset"):
            arr = getattr(self, attr, None)
            if arr is None:
                raise ValueError(f"{attr} not recorded (run with emitter family 'adex2comp')")
        elif attr in _SIGNALS_GET_FIELD_KEYS:
            if self.field is None:
                raise ValueError(f"field not recorded; {attr!r} unavailable (record_fields=True)")
            arr = getattr(self.field, attr, None)
            if arr is None:
                raise ValueError(f"field output has no attribute {attr!r}")
        else:  # pragma: no cover - alias map and branches kept in sync
            raise KeyError(f"Signal {attr!r} not available")

        if selector is not None:
            if attr not in _SIGNALS_GET_NEURON_AXIS_KEYS:
                raise ValueError(
                    f"Selector cannot be applied to signal {key!r}: {attr!r} is a laminar "
                    f"field readout with no declared neuron axis. Slice it directly instead."
                )
            if getattr(arr, "ndim", 0) < 2:
                raise ValueError(
                    f"Cannot apply selector to {attr!r}: expected a neuron axis "
                    f"(ndim >= 2), got shape {getattr(arr, 'shape', None)}"
                )
            n_units = int(self.V_m.shape[-1]) if self.V_m.ndim >= 2 else None
            if n_units is not None and int(arr.shape[-1]) != n_units:
                raise ValueError(
                    f"Cannot apply selector to {attr!r}: trailing axis {arr.shape[-1]} "
                    f"does not match neuron count {n_units}; no declared neuron axis."
                )
            table = self.metadata.get("neuron_metadata")
            if table is None:
                raise ValueError(
                    "Selector requested but this run has no neuron identity table "
                    "(metadata['neuron_metadata'] is None). Build the model with geometry "
                    "that provides neuron rows, or index by integer position directly."
                )
            indices = selector.resolve(table)
            arr = arr[..., indices]

        if as_numpy:
            import numpy as _np
            arr = _np.asarray(arr)
        return arr


# Backwards-compatible alias.
Signal = Signals


def _require_finite_objective_scalar(value: Any, *, field_name: str, owner: str) -> float:
    """Validate an Objective loss/regularizer scalar is a finite real number."""
    if isinstance(value, (bool, str, bytes, bytearray)):
        raise ValueError(f"{owner} {field_name} must be a finite real number; got {value!r}")
    if isinstance(value, numbers.Complex) and not isinstance(value, numbers.Real):
        raise ValueError(f"{owner} {field_name} must be a finite real number; got {value!r}")
    dtype = getattr(value, "dtype", None)
    if dtype is not None:
        import numpy as _np

        if getattr(value, "ndim", None) != 0:
            raise ValueError(f"{owner} {field_name} must be a finite real scalar; got {value!r}")
        try:
            if _np.dtype(dtype).kind in ("b", "U", "S", "O", "c"):
                raise ValueError(
                    f"{owner} {field_name} must be a finite real number; got {value!r}"
                )
        except TypeError:
            pass
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"{owner} {field_name} must be a finite real number; got {value!r}"
        ) from exc
    if not math.isfinite(out):
        raise ValueError(f"{owner} {field_name} must be finite; got {value!r}")
    return out


@dataclass(frozen=True)
class Objective:
    """Declarative objective specification: losses, regularizers, and diagnostic gates.

    All specs are stored as plain dicts (no callables) so the objective is always
    JSON-serializable.  Gate pass/fail is a computational diagnostic only; it does
    not imply empirical validation or biological calibration.
    """

    name: str = "anonymous"
    kind: str = "generic"  # "generic", "group_rate_targets", or custom
    losses: list[dict[str, Any]] = field(default_factory=list)
    regularizers: list[dict[str, Any]] = field(default_factory=list)
    gates: list[dict[str, Any]] = field(default_factory=list)

    def loss(
        self,
        name: str,
        target: Optional[float] = None,
        weight: float = 1.0,
        metric: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> "Objective":
        """Documented public function `loss`."""
        spec: dict[str, Any] = {
            "name": name,
            "weight": _require_finite_objective_scalar(
                weight, field_name="weight", owner="Objective.loss"
            ),
        }
        if target is not None:
            spec["target"] = _require_finite_objective_scalar(
                target, field_name="target", owner="Objective.loss"
            )
        if metric is not None:
            spec["metric"] = str(metric)
        if metadata:
            spec["metadata"] = dict(metadata)
        return replace(self, losses=[*self.losses, spec])

    def regularizer(
        self,
        name: str,
        target: float = 0.0,
        weight: float = 1.0,
        metric: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> "Objective":
        """Documented public function `regularizer`."""
        spec: dict[str, Any] = {
            "name": name,
            "target": _require_finite_objective_scalar(
                target, field_name="target", owner="Objective.regularizer"
            ),
            "weight": _require_finite_objective_scalar(
                weight, field_name="weight", owner="Objective.regularizer"
            ),
        }
        if metric is not None:
            spec["metric"] = str(metric)
        if metadata:
            spec["metadata"] = dict(metadata)
        return replace(self, regularizers=[*self.regularizers, spec])

    def gate(
        self,
        name: str,
        threshold: Any,
        criterion: Optional[str] = None,
        metric: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> "Objective":
        """Documented public function `gate`."""
        if criterion is None:
            criterion = "exact" if metric in _KNOWN_CONFIG_GATE_METRICS else "below"
        spec: dict[str, Any] = {"name": name, "threshold": threshold, "criterion": str(criterion)}
        if metric is not None:
            spec["metric"] = str(metric)
        if metadata:
            spec["metadata"] = dict(metadata)
        return replace(self, gates=[*self.gates, spec])

    def compose(self, *others: "Objective") -> "Objective":
        """Merge other Objective specs into this one, concatenating all specs."""
        all_losses = list(self.losses)
        all_regularizers = list(self.regularizers)
        all_gates = list(self.gates)
        for other in others:
            all_losses.extend(other.losses)
            all_regularizers.extend(other.regularizers)
            all_gates.extend(other.gates)
        return replace(self, losses=all_losses, regularizers=all_regularizers, gates=all_gates)


@dataclass(frozen=True)
class DatasetSpec:
    """Manifest-safe dataset/comparison declaration for observed data.

    DatasetSpec is a schema object, not a loader.  It records how an external
    dataset is aligned and interpreted so objectives can reference data without
    hard-coding paths or claiming empirical validation.
    """

    name: str = "unnamed_dataset"
    modality: str = "unspecified"
    source_format: str = "unspecified"
    comparison_label: str = "p1"
    comparison_code: int = 101
    sampling_rate_hz: Optional[float] = None
    units: str = "unspecified"
    trial_filter: dict[str, Any] = field(default_factory=dict)
    condition_map: dict[str, list[int]] = field(default_factory=dict)
    quality_gates: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def with_condition_map(self, condition_map: Mapping[str, Sequence[int]]) -> "DatasetSpec":
        """Documented public function `with_condition_map`."""
        mapped = {str(k): [int(x) for x in v] for k, v in condition_map.items()}
        return replace(self, condition_map=mapped)

    def with_quality_gate(self, name: str, value: Any) -> "DatasetSpec":
        """Documented public function `with_quality_gate`."""
        gates = dict(self.quality_gates)
        gates[str(name)] = value
        return replace(self, quality_gates=gates)


    def validate(self) -> dict[str, Any]:
        """Documented public function `validate`."""
        issues: list[str] = []
        if not self.name:
            issues.append("dataset_name_missing")
        if self.comparison_code is None:
            issues.append("comparison_code_missing")
        if self.sampling_rate_hz is not None and (
            not is_finite_real_scalar(self.sampling_rate_hz)
            or float(self.sampling_rate_hz) <= 0.0
        ):
            issues.append("sampling_rate_hz_must_be_positive")
        return {
            "valid": not issues,
            "issues": issues,
            "dataset_status": "schema_only_no_data_loaded",
            "empirical_validation_status": "not_empirically_validated",
        }

    def to_dict(self) -> dict[str, Any]:
        """Documented public function `to_dict`."""
        from .io import json_safe
        return json_safe({
            "name": self.name,
            "modality": self.modality,
            "source_format": self.source_format,
            "comparison_label": self.comparison_label,
            "comparison_code": self.comparison_code,
            "sampling_rate_hz": self.sampling_rate_hz,
            "units": self.units,
            "trial_filter": self.trial_filter,
            "condition_map": self.condition_map,
            "quality_gates": self.quality_gates,
            "metadata": self.metadata,
            "dataset_status": "schema_only_no_data_loaded",
            "empirical_validation_status": "not_empirically_validated",
        })


@dataclass(frozen=True)
class TrialSpec:
    """Specification for a single simulation trial."""

    trial_id: str
    condition: Optional[ParadigmCondition] = None
    seed: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Documented public function `to_dict`."""
        from .io import json_safe
        return json_safe({
            "trial_id": self.trial_id,
            "condition": self.condition.to_dict() if self.condition else None,
            "seed": self.seed,
            "metadata": self.metadata,
        })


@dataclass(frozen=True)
class TrialBatch:
    """A collection of trial specifications to be run."""

    trials: tuple[TrialSpec, ...]
    batch_id: str = "anonymous_batch"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Documented public function `to_dict`."""
        from .io import json_safe
        return json_safe({
            "batch_id": self.batch_id,
            "n_trials": len(self.trials),
            "trials": [t.to_dict() for t in self.trials],
            "metadata": self.metadata,
        })


@dataclass(frozen=True)
class TrialResult:
    """Result of a single simulation trial."""

    trial_id: str
    condition_label: Optional[str] = None
    signals: Optional[Signals] = None
    success: bool = True
    error_message: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-safe dictionary representation, excluding large JAX arrays."""
        from .io import json_safe
        return json_safe({
            "trial_id": self.trial_id,
            "condition_label": self.condition_label,
            "success": self.success,
            "error_message": self.error_message,
            "signals": self.signals.summary() if self.signals else None,
            "metadata": self.metadata,
        })


@dataclass(frozen=True)
class TrialBatchResult:
    """Results from a batch of trials."""

    batch_id: str
    results: tuple[TrialResult, ...]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Documented public function `to_dict`."""
        from .io import json_safe
        return json_safe({
            "batch_id": self.batch_id,
            "n_results": len(self.results),
            "n_success": sum(1 for r in self.results if r.success),
            "results": [r.to_dict() for r in self.results],
            "metadata": self.metadata,
        })




@dataclass(frozen=True)
class ReadoutSpec:
    """Declarative specification for extracting a scalar feature from Signals.

    Defines a single named metric to compute from a simulation's Signals
    object.  All fields are JSON-safe.  No physical-amplitude or calibration
    claim is made; all values are proxy or native-current units unless
    explicitly stated otherwise.

    Supported metrics (``_KNOWN_READOUT_METRICS``):
        spike_rate_hz, spike_count, mean_V_m,
        csd_abs_mean, lfp_abs_mean, source_abs_mean.

    Optional filters:
        time_window_ms: (start_ms, end_ms) tuple for temporal slice.
        n_contacts_slice: (start, end) tuple for contact-depth slice on field modes.
    """

    name: str
    metric: str
    time_window_ms: Optional[tuple[float, float]] = None
    n_contacts_slice: Optional[tuple[int, int]] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Documented public function `to_dict`."""
        from .io import json_safe
        return json_safe({
            "name": self.name,
            "metric": self.metric,
            "time_window_ms": list(self.time_window_ms) if self.time_window_ms else None,
            "n_contacts_slice": list(self.n_contacts_slice) if self.n_contacts_slice else None,
            "metadata": self.metadata,
        })


@dataclass(frozen=True)
class ReadoutResult:
    """Result of applying a ReadoutSpec to Signals.

    All scalar values are floats or None (when computation is not applicable).
    JSON-safe via to_dict().

    Status values:
        "computed": value was computed successfully.
        "no_field": metric requires field output but signals has no field.
        "no_spikes": spike metric on a route with no neurons (a neural mass); ``value`` is None.
        "unknown_metric": metric not in _KNOWN_READOUT_METRICS.
    """

    spec_name: str
    metric: str
    value: Optional[float]
    status: str = "computed"
    claim_level: str = "computational_scaffold"
    physical_amplitude_calibrated: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Documented public function `to_dict`."""
        from .io import json_safe
        return json_safe({
            "spec_name": self.spec_name,
            "metric": self.metric,
            "value": self.value,
            "status": self.status,
            "claim_level": self.claim_level,
            "physical_amplitude_calibrated": self.physical_amplitude_calibrated,
            "metadata": self.metadata,
        })

    @property
    def name(self) -> str:
        """Compatibility alias for spec_name used by public examples.

        Allows usage like:
            for result in results:
                print(result.name, result.metric, result.value, result.status)
        """
        return self.spec_name



@dataclass(frozen=True)
class ObjectiveReport:
    """Structured, immutable result of evaluating an Objective against Signals.

    Wraps the dict returned by :meth:`Model.evaluate` into a frozen dataclass
    that is always JSON-safe and carries explicit truth gates.

    Gate pass/fail is a computational diagnostic only.  It does not imply
    empirical validation, biological calibration, or mechanism proof.

    ``readout_results`` is populated when ReadoutSpecs are passed to
    :meth:`Model.evaluate_report`.  It is an empty tuple otherwise.
    """

    objective_name: str
    evaluation_status: str
    total_loss: Optional[float]
    all_gates_pass: bool
    losses: tuple[dict[str, Any], ...]
    regularizers: tuple[dict[str, Any], ...]
    gates: tuple[dict[str, Any], ...]
    readout_results: tuple["ReadoutResult", ...] = field(default_factory=tuple)
    truth: dict[str, Any] = field(default_factory=dict)
    warnings: tuple[str, ...] = field(default_factory=tuple)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Documented public function `to_dict`."""
        from .io import json_safe
        return json_safe({
            "objective_name": self.objective_name,
            "evaluation_status": self.evaluation_status,
            "total_loss": self.total_loss,
            "all_gates_pass": self.all_gates_pass,
            "losses": list(self.losses),
            "regularizers": list(self.regularizers),
            "gates": list(self.gates),
            "readout_results": [r.to_dict() for r in self.readout_results],
            "truth": self.truth,
            "warnings": list(self.warnings),
            "metadata": self.metadata,
        })


@dataclass(frozen=True)
class RunReceipt:
    """Complete, JSON-safe record of a single simulation run.

    Captures config fingerprint, simulation parameters, signal summary,
    and truth gates in one immutable object.  ``receipt_id`` is deterministic:
    same configuration + seed + version always yields the same ID.

    Truth status: all gates are frozen at conservative defaults and cannot be
    escalated.  No physical-amplitude, empirical-validation, or mechanism
    claim is introduced by this receipt.
    """

    receipt_id: str
    jaxfne_version: str
    config_hash: str
    simulation: dict[str, Any]
    signals_summary: dict[str, Any]
    truth: dict[str, Any]
    claim_labels: dict[str, Any]
    backend: dict[str, Any]
    tags: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Documented public function `to_dict`."""
        from .io import json_safe
        return json_safe({
            "receipt_id": self.receipt_id,
            "jaxfne_version": self.jaxfne_version,
            "config_hash": self.config_hash,
            "simulation": self.simulation,
            "signals_summary": self.signals_summary,
            "truth": self.truth,
            "claim_labels": self.claim_labels,
            "backend": self.backend,
            "tags": self.tags,
        })

import numpy as _np  # used only in StimulusSchedule.to_array; no JAX tracing


def resolve_poisson_drive_target(model, target) -> Optional[list[int]]:
    """Resolve a current-route ``poisson_drive`` target to neuron indices.

    ``"all"`` returns None (every neuron; the draw runs unmasked). An
    ``(area, layer, cell_type)`` triple of strings resolves through
    :func:`paradigm_target_indices_from_model` (``Model.select`` rows), so
    targeted drive and paradigm drive name populations one way. A triple
    that resolves to zero neurons is refused with a message naming the
    parts; any other non-``"all"`` target is refused exactly as
    :func:`_make_poisson_drive` refuses it.
    """
    if isinstance(target, str):
        if target == "all":
            return None
        raise ValueError(
            f"poisson_drive target {target!r} is not implemented; only 'all' "
            "(every neuron) is supported"
        )
    if isinstance(target, (tuple, list)):
        parts = tuple(target)
        if len(parts) != 3 or not all(isinstance(p, str) for p in parts):
            raise ValueError(
                f"poisson_drive target {target!r} must be 'all' or an "
                "(area, layer, cell_type) triple of strings"
            )
        try:
            idx = paradigm_target_indices_from_model(
                model, area=parts[0], layer=parts[1], cell_type=parts[2])
        except ValueError as exc:
            raise ValueError(
                f"poisson_drive target {target!r} resolves to no neurons "
                f"(area={parts[0]!r}, layer={parts[1]!r}, "
                f"cell_type={parts[2]!r}); refusing a targeted drive that "
                "would reach nothing"
            ) from exc
        if len(idx) == 0:
            raise ValueError(
                f"poisson_drive target {target!r} resolves to no neurons "
                f"(area={parts[0]!r}, layer={parts[1]!r}, "
                f"cell_type={parts[2]!r}); refusing a targeted drive that "
                "would reach nothing"
            )
        return [int(i) for i in idx]
    raise ValueError(
        f"poisson_drive target {target!r} is not implemented; only 'all' "
        "(every neuron) is supported"
    )


def _poisson_drive_core(
    key: jax.Array,
    amplitude: Any,
    *,
    n_steps: int,
    n_neurons: int,
    counts: int,
    prob: float,
) -> jax.Array:
    """Draw Bernoulli/Binomial Poisson drive and scale to float32 current."""
    if counts == 1:
        events = jax.random.bernoulli(key, p=prob, shape=(n_steps, n_neurons))
    else:
        events = jax.random.binomial(key, n=counts, p=prob, shape=(n_steps, n_neurons))
    return jnp.asarray(events, dtype=jnp.float32) * amplitude


def _poisson_drive_masked_core(
    key: jax.Array,
    amplitude: Any,
    idx: jax.Array,
    *,
    n_steps: int,
    n_neurons: int,
    counts: int,
    prob: float,
) -> jax.Array:
    """Draw Poisson drive and zero columns outside ``idx``."""
    full = _poisson_drive_core(
        key,
        amplitude,
        n_steps=n_steps,
        n_neurons=n_neurons,
        counts=counts,
        prob=prob,
    )
    keep = jnp.zeros((n_neurons,), dtype=jnp.float32).at[idx].set(1.0)
    return full * keep[None, :]


# Keep prob and counts static so JAX's inline _binomial constant-folds its
# inversion-vs-BTRS branch selection instead of evaluating both branches.
_poisson_drive_jit = jax.jit(
    _poisson_drive_core,
    static_argnames=("n_steps", "n_neurons", "counts", "prob"),
)
_poisson_drive_masked_jit = jax.jit(
    _poisson_drive_masked_core,
    static_argnames=("n_steps", "n_neurons", "counts", "prob"),
)


def _validate_poisson_target_indices(target_indices: Any, n_neurons: int) -> list[int]:
    """Validate and normalize integer neuron indices for targeted Poisson drive."""
    try:
        entries = list(target_indices)
    except TypeError:
        raise ValueError(
            f"poisson_drive target_indices={target_indices!r} must be a "
            "sequence of integer neuron indices"
        ) from None
    idx: list[int] = []
    for entry in entries:
        if isinstance(entry, (bool, _np.bool_)) or not isinstance(entry, numbers.Integral):
            raise ValueError(
                f"poisson_drive target_indices holds {entry!r}: entries must "
                "be integer neuron indices"
            )
        as_int = int(entry)
        if as_int < 0 or as_int >= n_neurons:
            raise ValueError(
                f"poisson_drive target_indices holds {entry!r}: index out of "
                f"range for n_neurons={n_neurons}"
            )
        idx.append(as_int)
    if not idx:
        raise ValueError(
            "poisson_drive target_indices is empty; refusing a targeted "
            "drive that would reach no neuron"
        )
    return idx


def _make_poisson_drive(
    n_steps: int,
    n_neurons: int,
    rate_hz: float,
    amplitude: float,
    dt_ms: float,
    seed: int,
    target: "str | Sequence[str]" = "all",
    counts: int = 1,
    *,
    target_indices=None,
) -> jax.Array:
    """Generate a Poisson stochastic drive array.

    Returns (n_steps, n_neurons) float32 array. Each timestep, each neuron
    sums ``counts`` independent Poisson events of probability rate_hz *
    dt_ms / 1000, each injecting ``amplitude`` native current units.
    ``counts=1`` (default) is one Bernoulli trial per step per cell, exactly
    the historical drive bit for bit; ``counts=C`` sums C independent trains
    (Brunel 2000: Cext external trains per cell), drawn as a single
    ``binomial(C, p)`` per step per cell: the exact sum distribution of C
    Bernoulli trials. Output is finite and bounded.
    ``target`` is ``"all"`` (every neuron) or an ``(area, layer, cell_type)``
    triple of strings naming one population. A triple draws the same
    per-neuron realization as ``"all"`` and then zeroes every column outside
    ``target_indices`` (resolved from a model with
    ``resolve_poisson_drive_target``), so the counts/amplitude/rate_hz
    contract per neuron is unchanged. A triple without ``target_indices``
    is refused, never run as all-drive; any other non-``"all"`` target
    raises ``ValueError`` rather than driving every neuron under another
    name. ``counts`` must be a positive integer (bools, non-integral numbers
    and values < 1 are refused, never coerced).
    """
    if isinstance(target, (tuple, list)):
        parts = tuple(target)
        if len(parts) != 3 or not all(isinstance(p, str) for p in parts):
            raise ValueError(
                f"poisson_drive target {target!r} must be 'all' or an "
                "(area, layer, cell_type) triple of strings"
            )
        if target_indices is None:
            raise ValueError(
                f"poisson_drive target {target!r} is an (area, layer, "
                "cell_type) triple: pass target_indices resolved from a "
                "model (resolve_poisson_drive_target), never a bare triple"
            )
    elif target != "all":
        raise ValueError(
            f"poisson_drive target {target!r} is not implemented; only 'all' "
            "(every neuron) is supported"
        )
    if isinstance(counts, bool) or not isinstance(counts, numbers.Integral):
        raise ValueError(
            f"poisson_drive counts={counts!r} must be a positive integer"
        )
    counts = int(counts)
    if counts < 1:
        raise ValueError(
            f"poisson_drive counts={counts!r} must be a positive integer"
        )
    if not is_finite_real_scalar(dt_ms) or float(dt_ms) <= 0.0:
        raise ValueError(
            f"poisson_drive dt_ms={dt_ms!r} must be a finite real scalar > 0"
        )
    if not is_finite_real_scalar(rate_hz) or float(rate_hz) < 0.0:
        raise ValueError(
            f"poisson_drive rate_hz={rate_hz!r} must be >= 0 (expected a finite real scalar)"
        )
    if not is_finite_real_scalar(amplitude):
        raise ValueError(
            f"poisson_drive amplitude={amplitude!r} must be a finite real scalar"
        )
    prob = float(rate_hz) * float(dt_ms) / 1000.0
    if not math.isfinite(prob) or prob < 0.0 or prob > 1.0:
        raise ValueError(
            "poisson_drive rate_hz * dt_ms / 1000 must be finite and in [0, 1]; "
            f"got {prob!r}"
        )
    n_steps_i = int(n_steps)
    n_neurons_i = int(n_neurons)
    prob_s = 0.0 if prob == 0.0 else prob
    idx = (
        None
        if target_indices is None
        else _validate_poisson_target_indices(target_indices, n_neurons_i)
    )
    key = jax.random.PRNGKey(int(seed))
    amp_f = float(amplitude)
    if idx is None:
        return _poisson_drive_jit(
            key,
            amp_f,
            n_steps=n_steps_i,
            n_neurons=n_neurons_i,
            counts=counts,
            prob=prob_s,
        )
    return _poisson_drive_masked_jit(
        key,
        amp_f,
        jnp.asarray(idx, dtype=jnp.int32),
        n_steps=n_steps_i,
        n_neurons=n_neurons_i,
        counts=counts,
        prob=prob_s,
    )


def poisson_chunk_seed(poisson_seed: int, chunk_index: int) -> int:
    """Per-segment Poisson seed for continued runs.

    Chunk 0 returns ``poisson_seed`` unchanged, so the first segment of a
    continued run draws bit-identical noise to a plain single call with the
    same Simulation. Later chunks derive deterministically from
    ``(poisson_seed, chunk_index)`` via the same sha256 domain-tag idiom as
    ``ensemble_member_seed``: same process, independent realization per
    chunk. Chunk boundaries therefore define noise realizations; re-splitting
    a chunk changes its noise.
    """
    if int(chunk_index) <= 0:
        return int(poisson_seed)
    tag = f"jaxfne-poisson-chunk-v1:{int(poisson_seed)}:{int(chunk_index)}".encode("utf-8")
    return int(hashlib.sha256(tag).hexdigest()[:8], 16) % 2_147_483_647


@dataclass(frozen=True)
class StimulusSchedule:
    """Explicit drive schedule for event-aligned stimulus injection.

    Contains an ordered sequence of drive events as JSON-safe dicts with keys:
    ``onset_ms``, ``duration_ms``, ``amplitude``, ``label``, ``is_drive_event``.
    When ``is_drive_event`` is False or ``amplitude`` is 0, the event injects
    zero drive. No physical-amplitude or calibration claim is made; amplitude
    values are native Izhikevich current units.

    An event may optionally carry ``frequency_hz``: when present, the flat
    ``amplitude`` plateau is replaced by ``amplitude * sin(2*pi*frequency_hz*t)``
    with ``t`` measured in seconds since the event's own onset (so every event
    restarts the sinusoid at phase 0). Absent ``frequency_hz`` reproduces the
    original flat-amplitude behavior exactly (backward compatible).
    """

    events: tuple[dict[str, Any], ...]
    n_neurons: int
    source_calibration_status: str = "uncalibrated_izhikevich_native_current"
    physical_amplitude_calibrated: bool = False
    claim_level: str = "computational_scaffold"

    def to_array(self, n_steps: int, dt_ms: float, dtype: str = "float32") -> "jax.Array":
        """Materialize a ``(n_steps, n_neurons)`` drive schedule array.

        Supports optional target_indices in event to apply amplitude only to selected neurons.
        """
        if dtype not in ("float32", "float64"):
            raise ValueError(
                f"StimulusSchedule.to_array dtype must be 'float32' or 'float64'; got {dtype!r}"
            )
        refuse_float64_without_x64(dtype)
        np_dtype = _np.float64 if dtype == "float64" else _np.float32
        schedule = _np.zeros((int(n_steps), int(self.n_neurons)), dtype=np_dtype)
        for ev in self.events:
            if not ev.get("is_drive_event", True):
                continue
            amp = float(ev.get("amplitude", 0.0))
            if amp == 0.0:
                continue
            onset_ms = float(ev.get("onset_ms", 0.0))
            dur_ms = float(ev.get("duration_ms", 50.0))
            start = int(round(onset_ms / dt_ms))
            end = int(round((onset_ms + dur_ms) / dt_ms))
            start = max(0, min(start, int(n_steps)))
            end = max(0, min(end, int(n_steps)))
            if start < end:
                frequency_hz = ev.get("frequency_hz", None)
                if frequency_hz is not None:
                    if not is_finite_real_scalar(frequency_hz) or float(frequency_hz) < 0.0:
                        raise ValueError(
                            "StimulusSchedule event frequency_hz must be a finite "
                            f"real scalar >= 0; got {frequency_hz!r}"
                        )
                    t_rel_s = (_np.arange(start, end, dtype=_np.float64) - start) * (dt_ms / 1000.0)
                    values = amp * _np.sin(2.0 * _np.pi * float(frequency_hz) * t_rel_s)
                else:
                    values = None
                # Check if this event has target_indices
                target_indices = ev.get("target_indices", None)
                if target_indices is not None:
                    # Apply amplitude only to selected indices
                    idx_array = _np.asarray(target_indices, dtype=int)
                    # Validate bounds
                    if len(idx_array) > 0:
                        if idx_array.min() < 0 or idx_array.max() >= self.n_neurons:
                            raise ValueError(
                                f"target_indices out of bounds: "
                                f"min={idx_array.min()}, max={idx_array.max()}, "
                                f"n_neurons={self.n_neurons}"
                            )
                        if values is not None:
                            schedule[start:end, idx_array] += values[:, None]
                        else:
                            schedule[start:end, idx_array] += amp
                else:
                    if values is not None:
                        schedule[start:end, :] += values[:, None]
                    else:
                        # Apply amplitude to all neurons
                        schedule[start:end, :] += amp
        return jnp.asarray(schedule, dtype=np_dtype)

    def to_array_jax(self, n_steps: int, dt_ms: float, dtype: str = "float32") -> jax.Array:
        """Materialize a ``(n_steps, n_neurons)`` drive schedule array using JAX.

        Supports target_indices in event to apply amplitude only to selected neurons.
        Uses time masking and outer products for JIT/vmap compatibility.

        Note: unlike :meth:`to_array`, this path does not yet support the
        optional ``frequency_hz`` sinusoidal-drive key (flat amplitude only).
        ``Model.simulate`` calls :meth:`to_array`, not this method.
        """
        refuse_float64_without_x64(dtype)
        jdtype = jnp.float64 if (dtype == "float64" and bool(jax.config.read("jax_enable_x64"))) else jnp.float32
        time_ms = jnp.arange(n_steps, dtype=jdtype) * dt_ms
        
        schedule = jnp.zeros((n_steps, self.n_neurons), dtype=jdtype)
        
        for ev in self.events:
            if not ev.get("is_drive_event", True):
                continue
            amp = float(ev.get("amplitude", 0.0))
            if amp == 0.0:
                continue
            onset_ms = float(ev.get("onset_ms", 0.0))
            dur_ms = float(ev.get("duration_ms", 50.0))
            
            event_mask = (time_ms >= onset_ms) & (time_ms < onset_ms + dur_ms)
            
            target_indices = ev.get("target_indices", None)
            if target_indices is not None:
                idx_array = jnp.asarray(target_indices, dtype=jnp.int32)
                neuron_mask = jnp.zeros((self.n_neurons,), dtype=jdtype)
                neuron_mask = neuron_mask.at[idx_array].set(1.0)
                schedule = schedule + (event_mask[:, None] * neuron_mask[None, :]) * amp
            else:
                schedule = schedule + event_mask[:, None] * amp
                
        return schedule

    def to_dict(self) -> dict[str, Any]:
        from .io import json_safe
        # Count targeted vs non-targeted events
        n_targeted = sum(1 for ev in self.events if ev.get("target_indices") is not None)
        return json_safe({
            "stimulus_injection_status": "native_drive_schedule_v0.0.12",
            "n_drive_events": len(self.events),
            "n_targeted_events": n_targeted,
            "n_neurons": self.n_neurons,
            "events": list(self.events),
            "source_calibration_status": self.source_calibration_status,
            "physical_amplitude_calibrated": self.physical_amplitude_calibrated,
            "claim_level": self.claim_level,
        })


_KNOWN_LAYERS = frozenset({"L1", "L2/3", "L4", "L5", "L6", "unspecified"})


@dataclass(frozen=True)
class SpikeTrainInput:
    """Explicit per-neuron forced-spike clamp for reader experiments.

    Maps neuron indices to the spike times (ms) forced on them: every listed
    ``(neuron, time)`` pair is realized as a spike (``spikes=1``) with the
    membrane held at reset ``c``, indistinguishable downstream from a
    natural spike. Only the Izhikevich edge-list registered-rule kernel
    realizes it (``Model.simulate(sim, SpikeTrainInput(...))``); every other
    route refuses it, as do ``poisson_drive`` and ablations. Continuation
    composes with it on that kernel: each segment's times are relative to
    the segment's start, and chunked forced runs reproduce the continuous
    forced run.
    No calibrated-current claim is made: this is a spike clamp, not a drive.
    """

    spike_times: Mapping[int, Sequence[float]]
    n_neurons: int
    claim_level: str = "computational_scaffold"

    def __post_init__(self) -> None:
        if isinstance(self.n_neurons, bool) or not isinstance(self.n_neurons, numbers.Integral):
            raise ValueError(
                f"SpikeTrainInput n_neurons={self.n_neurons!r} must be a positive integer"
            )
        if int(self.n_neurons) <= 0:
            raise ValueError(
                f"SpikeTrainInput n_neurons={self.n_neurons!r} must be a positive integer"
            )
        if not isinstance(self.spike_times, Mapping):
            raise ValueError(
                "SpikeTrainInput spike_times must be a mapping of "
                f"neuron index -> sequence of times in ms; got {type(self.spike_times).__name__}"
            )
        for neuron, times in self.spike_times.items():
            if isinstance(neuron, bool) or not isinstance(neuron, numbers.Integral):
                raise ValueError(
                    f"SpikeTrainInput neuron {neuron!r} is not an integer neuron index "
                    f"(n_neurons={int(self.n_neurons)})"
                )
            if int(neuron) < 0 or int(neuron) >= int(self.n_neurons):
                raise ValueError(
                    f"SpikeTrainInput neuron {int(neuron)} out of range "
                    f"for n_neurons={int(self.n_neurons)}"
                )
            if isinstance(times, (str, bytes)) or not isinstance(times, Iterable):
                raise ValueError(
                    f"SpikeTrainInput neuron {int(neuron)} times must be a sequence "
                    f"of spike times in ms; got {type(times).__name__}"
                )
            for t in times:
                if not is_real_scalar(t):
                    raise ValueError(
                        f"SpikeTrainInput neuron {int(neuron)} has non-numeric "
                        f"spike time {t!r}; times must be finite ms values"
                    )
                if not math.isfinite(float(t)):
                    raise ValueError(
                        f"SpikeTrainInput neuron {int(neuron)} has non-finite "
                        f"spike time {t!r}; times must be finite ms values"
                    )
                if float(t) < 0.0:
                    raise ValueError(
                        f"SpikeTrainInput neuron {int(neuron)} has negative "
                        f"spike time {float(t)}; times must be >= 0 ms"
                    )

    def to_array(self, n_steps: int, dt_ms: float) -> "jax.Array":
        """Materialize an ``(n_steps, n_neurons)`` boolean forced-spike mask.

        Each time maps to ``floor(time_ms / dt_ms + 1e-9)``: bin
        ``[n*dt, (n+1)*dt)``. The 1e-9-step epsilon absorbs float-division
        dust (2.35/0.05 reads 46.999... in float64); sub-epsilon differences
        (femtosecond scale at ms dt) join the upper bin. A time at or past
        the run duration (step >= n_steps) or two times sharing one neuron
        bin raise ``ValueError`` naming the neuron.
        """
        import numpy as _np

        mask = _np.zeros((int(n_steps), int(self.n_neurons)), dtype=bool)
        for neuron, times in self.spike_times.items():
            seen: set[int] = set()
            for t in times:
                step = int(math.floor(float(t) / float(dt_ms) + 1e-9))
                if step >= int(n_steps):
                    raise ValueError(
                        f"SpikeTrainInput neuron {int(neuron)} spike time "
                        f"{float(t)} ms maps to step {step}, beyond "
                        f"n_steps={int(n_steps)} (dt_ms={float(dt_ms)})"
                    )
                if step in seen:
                    raise ValueError(
                        f"SpikeTrainInput neuron {int(neuron)} has two spike times "
                        f"in step bin {step} (dt_ms={float(dt_ms)}); one spike per bin"
                    )
                seen.add(step)
                mask[step, int(neuron)] = True
        return jnp.asarray(mask)

    def to_dict(self) -> dict[str, Any]:
        from .io import json_safe
        return json_safe({
            "type": "spike_train_input",
            "n_neurons": int(self.n_neurons),
            "n_spikes": sum(len(v) for v in self.spike_times.values()),
            "spike_times": {str(int(k)): [float(t) for t in v] for k, v in self.spike_times.items()},
            "claim_level": self.claim_level,
        })


@dataclass(frozen=True)
class LaminarPopulation:
    """Metadata descriptor for one named laminar cell population.

    Depth values are normalized proxy coordinates in [0, 1]; not physical
    microns.  Overlapping depth ranges are allowed; co-located cell types
    (e.g. E and PV in the same layer) are anatomically expected.
    No physical-amplitude or calibration claim is made.
    """

    name: str
    cell_type: str
    layer: str
    depth_min: float
    depth_max: float
    n_units: int
    source_calibration_status: str = "uncalibrated_izhikevich_native_current"
    physical_amplitude_calibrated: bool = False
    claim_level: str = "computational_scaffold"


    def validate(self) -> dict[str, Any]:
        """Documented public function `validate`."""
        issues: list[str] = []
        if not self.name:
            issues.append("name_empty")
        if not self.cell_type:
            issues.append("cell_type_empty")
        if not self.layer:
            issues.append("layer_empty")
        if not (0.0 <= self.depth_min < self.depth_max <= 1.0):
            issues.append("depth_range_invalid")
        if self.n_units <= 0:
            issues.append("n_units_must_be_positive")
        if self.physical_amplitude_calibrated is not False:
            issues.append("physical_amplitude_claim_must_be_false")
        if self.claim_level != "computational_scaffold":
            issues.append("claim_level_must_be_computational_scaffold")
        warnings: list[str] = []
        if self.layer not in _KNOWN_LAYERS:
            warnings.append(f"unrecognized_layer:{self.layer}")
        return {"valid": not issues, "issues": issues, "warnings": warnings}

    def to_dict(self) -> dict[str, Any]:
        """Documented public function `to_dict`."""
        from .io import json_safe
        return json_safe({
            "name": self.name,
            "cell_type": self.cell_type,
            "layer": self.layer,
            "depth_min": float(self.depth_min),
            "depth_max": float(self.depth_max),
            "n_units": int(self.n_units),
            "source_calibration_status": self.source_calibration_status,
            "physical_amplitude_calibrated": self.physical_amplitude_calibrated,
            "claim_level": self.claim_level,
        })


@dataclass(frozen=True)
class LaminarSourceGeometry:
    """Metadata descriptor for the full laminar source geometry.

    Groups named :class:`LaminarPopulation` descriptors and can materialize
    a deterministic ``(n_units_total, 3)`` positions array for use in field
    projection.  Depths are proxy-normalized coordinates, not physical
    microns.  No physical-amplitude, PDE, or calibration claim is made.
    """

    populations: tuple[LaminarPopulation, ...]
    n_units_total: int
    position_units: str = "relative_laminar_depth_proxy"
    source_calibration_status: str = "uncalibrated_izhikevich_native_current"
    physical_amplitude_calibrated: bool = False
    claim_level: str = "computational_scaffold"


    def validate(self) -> dict[str, Any]:
        """Documented public function `validate`."""
        issues: list[str] = []
        if not self.populations:
            issues.append("populations_empty")
        pop_sum = sum(p.n_units for p in self.populations)
        if pop_sum != self.n_units_total:
            issues.append(f"n_units_total_mismatch:sum={pop_sum},declared={self.n_units_total}")
        if self.physical_amplitude_calibrated is not False:
            issues.append("physical_amplitude_claim_must_be_false")
        pop_issues: list[str] = []
        for p in self.populations:
            v = p.validate()
            pop_issues.extend([f"{p.name}:{i}" for i in v["issues"]])
        issues.extend(pop_issues)
        return {"valid": not issues, "issues": issues, "n_populations": len(self.populations)}

    def to_dict(self) -> dict[str, Any]:
        """Documented public function `to_dict`."""
        from .io import json_safe
        return json_safe({
            "type": "laminar_source_geometry",
            "n_units_total": self.n_units_total,
            "n_populations": len(self.populations),
            "position_units": self.position_units,
            "source_calibration_status": self.source_calibration_status,
            "physical_amplitude_calibrated": self.physical_amplitude_calibrated,
            "claim_level": self.claim_level,
            "populations": [p.to_dict() for p in self.populations],
        })

    def population_slices(self) -> dict[str, slice]:
        """Map population names to neuron index slices.

        Returns:
            dict mapping population name → slice object spanning neuron indices.

        Example:
            >>> geom = LaminarSourceGeometry(...)
            >>> slices = geom.population_slices()
            >>> V_m_L4 = signals.V_m[slices["L4_E"], :]
        """
        result = {}
        start = 0
        for pop in self.populations:
            end = start + pop.n_units
            result[pop.name] = slice(start, end)
            start = end
        return result

    def positions_array(self, dtype: str = "float32") -> "jax.Array":
        """Return a deterministic ``(n_units_total, 3)`` positions array.

        x = 0, y = 0, z linearly spaced within each population's depth range.
        Population order is preserved.  No random sampling.
        """
        if dtype not in ("float32", "float64"):
            raise ValueError(
                f"LaminarSourceGeometry.positions_array dtype must be 'float32' or 'float64'; got {dtype!r}"
            )
        refuse_float64_without_x64(dtype)
        np_dtype = _np.float64 if dtype == "float64" else _np.float32
        rows: list[_np.ndarray] = []
        for pop in self.populations:
            n = int(pop.n_units)
            z = _np.linspace(float(pop.depth_min), float(pop.depth_max), n, dtype=np_dtype)
            xyz = _np.stack([_np.zeros(n, dtype=np_dtype), _np.zeros(n, dtype=np_dtype), z], axis=1)
            rows.append(xyz)
        arr = _np.concatenate(rows, axis=0) if rows else _np.zeros((0, 3), dtype=np_dtype)
        return jnp.asarray(arr)


_KNOWN_METRICS = frozenset({
    "spike_rate_hz_mean",
    "spike_count_total",
    "mean_V_m",
    "source_proxy_abs_mean",
    "csd_proxy_abs_mean",
    "lfp_proxy_abs_mean",
    "kappa_synchrony",
})

#: Config-metadata gate metrics: string-valued flags compared against
#: ``cfg.metadata`` rather than computed readout metrics.  These let an
#: Objective declare truth/scope gates (e.g. claim_level) that
#: are evaluated against the configuration, not the signals.
_KNOWN_CONFIG_GATE_METRICS = frozenset({
    "claim_level",
    "field_solver_status",
    "field_claim_level",
    "source_calibration_status",
    "source_projection_mode",
    "empirical_validation_status",
    "mechanism_claim_status",
})


def _finite_or_none(value: float) -> Optional[float]:
    return value if math.isfinite(value) else None


def _compute_kappa_synchrony_metric(spikes: Any) -> Optional[float]:
    """Vectorized mean pairwise spike-train correlation (kappa synchrony).

    Matches :func:`jaxfne.tutorial_utils.kappa_synchrony` semantics: mean
    Pearson correlation over neuron pairs with non-zero temporal variance;
    but computed as a single correlation matrix multiply for speed in the
    per-candidate tuning loop.  Proxy diagnostic; not a biological invariant.
    Expects ``spikes`` shaped ``[n_timesteps, n_neurons]``. Returns NaN where
    the correlation is undefined (malformed input, fewer than 2 neurons, or
    fewer than 2 neurons with non-zero variance); a defined 0.0 stays 0.0.
    """
    import numpy as _np

    x = _np.asarray(spikes, dtype=float)
    if x.ndim != 2:
        return float("nan")
    n_timesteps, n_neurons = x.shape
    if n_neurons < 2 or n_timesteps < 1:
        return float("nan")
    std = x.std(axis=0)
    valid = std > 0
    n_valid = int(valid.sum())
    if n_valid < 2:
        return float("nan")
    xv = x[:, valid]
    z = (xv - xv.mean(axis=0)) / xv.std(axis=0)
    corr = (z.T @ z) / n_timesteps
    off_diagonal_sum = float(corr.sum() - _np.trace(corr))
    mean_pairwise = off_diagonal_sum / (n_valid * (n_valid - 1))
    return _finite_or_none(float(mean_pairwise))


def _objective_referenced_metrics(objective: "Objective") -> frozenset[str]:
    """Return the set of metric names referenced by an objective's specs."""
    names: set[str] = set()
    for group in (
        getattr(objective, "losses", ()),
        getattr(objective, "regularizers", ()),
        getattr(objective, "gates", ()),
    ):
        for spec in group:
            if isinstance(spec, dict):
                metric = spec.get("metric")
                if isinstance(metric, str):
                    names.add(metric)
    return frozenset(names)


def _compute_metrics_batch(
    time_ms: jax.Array,
    voltages_b: Optional[jax.Array],
    spikes_b: jax.Array,
    field_b: Optional[FieldOutput],
    needed_metrics: "frozenset[str]",
    *,
    no_spikes: bool = False,
) -> list[dict[str, Optional[float]]]:
    """Compute only ``needed_metrics`` across a batch ``[B, ...]`` with one host sync.

    Preserves ``_compute_all_metrics`` dtype and NaN/None semantics for each
    candidate while avoiding per-candidate device-to-host synchronizations and
    unused reductions (notably ``kappa_synchrony``).
    """
    import numpy as _np

    batch_size = int(spikes_b.shape[0])
    if batch_size == 0 or not needed_metrics:
        return [{} for _ in range(batch_size)]

    need_rate = "spike_rate_hz_mean" in needed_metrics and not no_spikes
    need_count = "spike_count_total" in needed_metrics and not no_spikes
    need_vm = "mean_V_m" in needed_metrics
    if need_vm and voltages_b is None:
        raise ValueError("voltages_b is required when 'mean_V_m' is requested")
    need_kappa = "kappa_synchrony" in needed_metrics and not no_spikes
    need_src = "source_proxy_abs_mean" in needed_metrics and field_b is not None
    need_csd = "csd_proxy_abs_mean" in needed_metrics and field_b is not None
    need_lfp = "lfp_proxy_abs_mean" in needed_metrics and field_b is not None

    to_fetch: dict[str, Any] = {}
    if need_rate and time_ms.shape[0] > 1:
        dt_ms = float(time_ms[1] - time_ms[0])
        if math.isfinite(dt_ms) and dt_ms > 0.0:
            to_fetch["spike_rate_hz_mean"] = jnp.mean(spikes_b, axis=(1, 2)) * (1000.0 / dt_ms)
    if need_count:
        to_fetch["spike_count_total"] = jnp.sum(spikes_b, axis=(1, 2))
    if need_vm:
        to_fetch["mean_V_m"] = jnp.mean(voltages_b, axis=(1, 2))
    if need_src:
        to_fetch["source_proxy_abs_mean"] = jnp.mean(jnp.abs(field_b.source_proxy), axis=(1, 2))
    if need_csd:
        to_fetch["csd_proxy_abs_mean"] = jnp.mean(jnp.abs(field_b.csd_proxy), axis=(1, 2))
    if need_lfp:
        to_fetch["lfp_proxy_abs_mean"] = jnp.mean(jnp.abs(field_b.lfp_proxy), axis=(1, 2))
    if need_kappa:
        to_fetch["spikes_b"] = spikes_b

    host = jax.device_get(to_fetch) if to_fetch else {}
    host_arrays = {
        key: _np.asarray(val, dtype=float)
        for key, val in host.items()
        if key != "spikes_b"
    }
    spikes_host = _np.asarray(host["spikes_b"]) if need_kappa else None

    out: list[dict[str, Optional[float]]] = []
    for idx in range(batch_size):
        m: dict[str, Optional[float]] = {}
        for key in _KNOWN_METRICS:
            if key not in needed_metrics:
                continue
            if key == "kappa_synchrony":
                m[key] = None if no_spikes else _compute_kappa_synchrony_metric(spikes_host[idx])
            elif key in host_arrays:
                m[key] = _finite_or_none(float(host_arrays[key][idx]))
            else:
                m[key] = None
        out.append(m)
    return out


def _parse_group_rate_targets_spec(objective: "Objective") -> Optional[dict[str, Any]]:
    """Parse a ``group_rate_targets`` Objective for vectorized batch evaluation.

    Returns ``None`` if the objective uses missing/malformed metadata, attached
    regularizers, or non-integer/non-finite fields so ``Model.tune`` falls back
    cleanly to the serial ``evaluate()`` path.
    """
    import numpy as _np

    if getattr(objective, "regularizers", ()):
        return None

    rate_meta: Optional[Mapping[str, Any]] = None
    for gate_spec in getattr(objective, "gates", ()):
        if isinstance(gate_spec, Mapping):
            meta = gate_spec.get("metadata")
            if isinstance(meta, Mapping) and "groups" in meta:
                rate_meta = meta
                break
    if rate_meta is None:
        return None

    groups_dict = rate_meta.get("groups")
    targets_hz_dict = rate_meta.get("targets_hz", {})
    weights_raw = rate_meta.get("weights", {})
    if not isinstance(groups_dict, Mapping) or not isinstance(targets_hz_dict, Mapping):
        return None
    if weights_raw is None:
        weights_dict: Mapping[str, Any] = {name: 1.0 for name in groups_dict}
    elif isinstance(weights_raw, Mapping):
        weights_dict = weights_raw
    else:
        return None

    burn_in_raw = rate_meta.get("burn_in_ms", 0.0)
    window_end_raw = rate_meta.get("window_end_ms")
    epsilon_raw = rate_meta.get("epsilon", 1e-6)
    if (
        isinstance(burn_in_raw, (bool, _np.bool_))
        or isinstance(epsilon_raw, (bool, _np.bool_))
        or isinstance(window_end_raw, (bool, _np.bool_))
    ):
        return None
    try:
        burn_in_ms = float(burn_in_raw)
        window_end_ms = None if window_end_raw is None else float(window_end_raw)
        epsilon = float(epsilon_raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(burn_in_ms) or not math.isfinite(epsilon) or epsilon < 0.0:
        return None
    if window_end_ms is not None and not math.isfinite(window_end_ms):
        return None

    parsed_groups: dict[str, list[int]] = {}
    parsed_targets: dict[str, float] = {}
    parsed_weights: dict[str, float] = {}
    for group_name in sorted(groups_dict.keys()):
        if not isinstance(group_name, str):
            return None
        raw_indices = groups_dict[group_name]
        if isinstance(raw_indices, (str, bytes, Mapping)) or not isinstance(raw_indices, Iterable):
            return None
        idx_list: list[int] = []
        for item in raw_indices:
            if isinstance(item, (bool, _np.bool_)) or not isinstance(item, numbers.Integral):
                return None
            idx_list.append(int(item))
        target_raw = targets_hz_dict.get(group_name, 10.0)
        weight_raw = weights_dict.get(group_name, 1.0)
        if isinstance(target_raw, (bool, _np.bool_)) or isinstance(weight_raw, (bool, _np.bool_)):
            return None
        try:
            target_hz = float(target_raw)
            weight = float(weight_raw)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(target_hz) or not math.isfinite(weight):
            return None
        if idx_list and max(abs(target_hz), epsilon) <= 0.0:
            return None
        parsed_groups[group_name] = idx_list
        parsed_targets[group_name] = target_hz
        parsed_weights[group_name] = weight

    return {
        "groups": parsed_groups,
        "targets_hz": parsed_targets,
        "weights": parsed_weights,
        "burn_in_ms": burn_in_ms,
        "window_end_ms": window_end_ms,
        "epsilon": epsilon,
    }


def _compute_group_rates_batch(
    spikes_b: jax.Array,
    dt_ms: float,
    window_slices: Mapping[str, tuple[int, int]] | tuple[int, int],
    group_indices: Mapping[str, Sequence[int]],
    *,
    voltages_b: Optional[jax.Array] = None,
    sources_b: Optional[jax.Array] = None,
) -> tuple[list[dict[str, Optional[float]]], list[bool]]:
    """Compute per-group mean firing rates (Hz) across ``[B, T, N]`` in one host sync.

    ``window_slices`` is either a shared ``(start_idx, end_idx)`` half-open step
    window or a mapping from group name to its own ``(start_idx, end_idx)`` pair.
    Window bounds are clamped to ``[0, n_steps]``. Empty groups and empty windows
    map to ``None``. Finiteness of ``spikes_b`` (and optional ``voltages_b`` /
    ``sources_b``) is fetched in the same single ``jax.device_get`` call to match
    ``_state_validity_report``.

    Returns ``(group_rates_per_candidate, state_finite_per_candidate)``.
    """
    import numpy as _np

    dt_ms_f = float(dt_ms)
    if not math.isfinite(dt_ms_f) or dt_ms_f <= 0.0:
        raise ValueError(f"dt_ms must be finite and positive; got {dt_ms!r}")

    batch_size = int(spikes_b.shape[0])
    n_steps = int(spikes_b.shape[1])
    n_neurons = int(spikes_b.shape[2])
    if batch_size == 0:
        return [], []

    rate_scale = 1000.0 / dt_ms_f
    per_group_windows = isinstance(window_slices, Mapping)
    to_fetch: dict[str, Any] = {}
    for group_name, raw_indices in group_indices.items():
        idx_list = [int(i) for i in raw_indices]
        if not idx_list:
            continue
        for i in idx_list:
            if i < 0 or i >= n_neurons:
                raise ValueError(
                    f"group_indices[{group_name!r}] index {i} out of bounds "
                    f"for n_neurons={n_neurons}"
                )
        start_idx, end_idx = window_slices[group_name] if per_group_windows else window_slices
        start_c = max(0, min(int(start_idx), n_steps))
        end_c = max(0, min(int(end_idx), n_steps))
        if end_c <= start_c:
            continue
        idx_arr = jnp.asarray(idx_list, dtype=jnp.int32)
        to_fetch[f"rate::{group_name}"] = (
            jnp.mean(spikes_b[:, start_c:end_c, idx_arr], axis=(1, 2)) * rate_scale
        )

    finite_b = jnp.all(jnp.isfinite(spikes_b), axis=tuple(range(1, spikes_b.ndim)))
    if voltages_b is not None:
        finite_b = finite_b & jnp.all(
            jnp.isfinite(voltages_b), axis=tuple(range(1, voltages_b.ndim))
        )
    if sources_b is not None:
        finite_b = finite_b & jnp.all(
            jnp.isfinite(sources_b), axis=tuple(range(1, sources_b.ndim))
        )
    to_fetch["__finite__"] = finite_b

    host = jax.device_get(to_fetch)
    state_finite = [bool(v) for v in _np.asarray(host["__finite__"], dtype=bool).tolist()]
    host_rates = {
        key: _np.asarray(val, dtype=float)
        for key, val in host.items()
        if key != "__finite__"
    }

    out_rates: list[dict[str, Optional[float]]] = []
    for idx in range(batch_size):
        row: dict[str, Optional[float]] = {}
        for group_name in group_indices:
            key = f"rate::{group_name}"
            if key in host_rates:
                row[group_name] = _finite_or_none(float(host_rates[key][idx]))
            else:
                row[group_name] = None
        out_rates.append(row)
    return out_rates, state_finite


def _compute_all_metrics(signals: "Signals", readout: Optional[dict[str, Any]] = None) -> dict[str, Optional[float]]:
    """Compute all known scalar metrics from signals."""
    m: dict[str, Optional[float]] = {}
    if emits_no_spikes(signals):
        # The all-False spikes array is a placeholder, not a measurement: no spike metric exists.
        m["spike_rate_hz_mean"] = None
        m["spike_count_total"] = None
    else:
        if signals.time_ms.shape[0] > 1:
            dt_ms = float(signals.time_ms[1] - signals.time_ms[0])
            if math.isfinite(dt_ms) and dt_ms > 0.0:
                m["spike_rate_hz_mean"] = _finite_or_none(
                    float(jnp.mean(signals.spikes) * (1000.0 / dt_ms))
                )
            else:
                m["spike_rate_hz_mean"] = None
        else:
            m["spike_rate_hz_mean"] = None
        m["spike_count_total"] = _finite_or_none(float(jnp.sum(signals.spikes)))
    m["mean_V_m"] = _finite_or_none(float(jnp.mean(signals.V_m)))
    m["kappa_synchrony"] = (
        None if emits_no_spikes(signals) else _compute_kappa_synchrony_metric(signals.spikes)
    )
    if signals.field is not None:
        m["source_proxy_abs_mean"] = _finite_or_none(float(jnp.mean(jnp.abs(signals.field.source_proxy))))
        m["csd_proxy_abs_mean"] = _finite_or_none(float(jnp.mean(jnp.abs(signals.field.csd_proxy))))
        m["lfp_proxy_abs_mean"] = _finite_or_none(float(jnp.mean(jnp.abs(signals.field.lfp_proxy))))
    else:
        m["source_proxy_abs_mean"] = None
        m["csd_proxy_abs_mean"] = None
        m["lfp_proxy_abs_mean"] = None
    return m


def _check_gate_criterion(value: float, threshold: Any, criterion: str) -> bool:
    """Return True if the gate passes for the given criterion."""
    if criterion == "below":
        return float(value) < float(threshold)
    if criterion == "above":
        return float(value) > float(threshold)
    if criterion == "equal":
        return abs(float(value) - float(threshold)) < 1e-6
    if criterion == "in_range":
        if (
            isinstance(threshold, (str, bytes))
            or not isinstance(threshold, Sequence)
            or len(threshold) != 2
        ):
            raise ValueError(
                f"in_range threshold must be a 2-element sequence (lo, hi); got {threshold!r}"
            )
        lo, hi = float(threshold[0]), float(threshold[1])
        if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
            raise ValueError(
                f"in_range threshold bounds must be finite with lo <= hi; got {threshold!r}"
            )
        return lo <= float(value) <= hi
    raise ValueError(
        f"unknown gate criterion {criterion!r}; expected one of "
        "('below', 'above', 'equal', 'in_range')"
    )


def _evaluate_loss_spec(
    spec: dict[str, Any],
    metrics: dict[str, Optional[float]],
    warnings: list[str],
    strict: bool,
) -> dict[str, Any]:
    """Evaluate one loss spec against computed metrics."""
    result: dict[str, Any] = {"name": spec["name"], "weight": spec.get("weight", 1.0)}
    metric = spec.get("metric")
    target = spec.get("target")
    if metric is None:
        result["value"] = None
        result["weighted_value"] = None
        result["status"] = "no_metric_specified"
        if "metadata" in spec:
            result["metadata"] = spec["metadata"]
        return result
    if metric not in _KNOWN_METRICS:
        msg = f"unknown_metric:{metric}"
        if strict:
            result["status"] = msg
            result["value"] = None
            result["weighted_value"] = None
            warnings.append(msg)
            if "metadata" in spec:
                result["metadata"] = spec["metadata"]
            return result
        warnings.append(msg)
        result["value"] = None
        result["weighted_value"] = None
        result["status"] = msg
        if "metadata" in spec:
            result["metadata"] = spec["metadata"]
        return result
    value = metrics.get(metric)
    result["metric"] = metric
    if value is None or not math.isfinite(float(value)):
        result["value"] = None
        result["weighted_value"] = None
        result["status"] = "metric_unavailable"
        if "metadata" in spec:
            result["metadata"] = spec["metadata"]
        return result
    result["value"] = value
    if target is not None:
        raw = (value - float(target)) ** 2
    else:
        raw = value
    weighted = float(spec.get("weight", 1.0)) * raw
    result["target"] = target
    result["raw_loss"] = _finite_or_none(raw)
    result["weighted_value"] = _finite_or_none(weighted)
    result["status"] = "ok"
    if "metadata" in spec:
        result["metadata"] = spec["metadata"]
    return result


def _evaluate_regularizer_spec(
    spec: dict[str, Any],
    metrics: dict[str, Optional[float]],
    warnings: list[str],
    strict: bool,
) -> dict[str, Any]:
    """Evaluate one regularizer spec."""
    result: dict[str, Any] = {
        "name": spec["name"],
        "target": spec.get("target", 0.0),
        "weight": spec.get("weight", 1.0),
    }
    metric = spec.get("metric")
    if metric is None:
        result["value"] = None
        result["weighted_value"] = None
        result["status"] = "no_metric_specified"
        if "metadata" in spec:
            result["metadata"] = spec["metadata"]
        return result
    if metric not in _KNOWN_METRICS:
        msg = f"unknown_metric:{metric}"
        warnings.append(msg)
        result["value"] = None
        result["weighted_value"] = None
        result["status"] = msg
        if "metadata" in spec:
            result["metadata"] = spec["metadata"]
        return result
    value = metrics.get(metric)
    result["metric"] = metric
    if value is None or not math.isfinite(float(value)):
        result["value"] = None
        result["weighted_value"] = None
        result["status"] = "metric_unavailable"
        if "metadata" in spec:
            result["metadata"] = spec["metadata"]
        return result
    result["value"] = value
    target = float(spec.get("target", 0.0))
    raw = (value - target) ** 2
    weighted = float(spec.get("weight", 1.0)) * raw
    result["raw_regularizer"] = _finite_or_none(raw)
    result["weighted_value"] = _finite_or_none(weighted)
    result["status"] = "ok"
    if "metadata" in spec:
        result["metadata"] = spec["metadata"]
    return result


_CONSERVATIVE_TRUTH_DEFAULTS = {
    "physical_amplitude_calibrated": False,
    "claim_level": "computational_scaffold",
    "field_claim_level": "proxy_readout",
    "source_calibration_status": "uncalibrated_izhikevich_native_current",
    "field_solver_status": "linear_solver",
    "empirical_validation_status": "not_empirically_validated",
    "mechanism_claim_status": "not_claimed",
}


def _evaluate_gate_spec(
    spec: dict[str, Any],
    metrics: dict[str, Optional[float]],
    warnings: list[str],
    strict: bool,
    cfg_meta: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Evaluate one gate spec; returns pass/fail.

    Numeric gates are checked against computed readout ``metrics``.  Gates
    whose metric is a configuration flag (see ``_KNOWN_CONFIG_GATE_METRICS``)
    are checked against ``cfg_meta`` via exact string comparison; this lets
    an Objective assert truth/scope gates (claim_level, …) that
    describe the configuration rather than the signals.
    """
    result: dict[str, Any] = {
        "name": spec["name"],
        "threshold": spec.get("threshold"),
        "criterion": spec.get("criterion", "below"),
    }
    metric = spec.get("metric")
    if metric is None:
        result["value"] = None
        result["pass"] = False
        result["status"] = "no_metric_specified"
        return result
    # Config-metadata gates: exact-match a configuration flag.
    if metric in _KNOWN_CONFIG_GATE_METRICS:
        cfg_meta = cfg_meta or {}
        value = cfg_meta.get(metric, _CONSERVATIVE_TRUTH_DEFAULTS.get(metric))
        result["metric"] = metric
        result["value"] = value
        threshold = spec.get("threshold")
        criterion = spec.get("criterion", "exact")
        result["criterion"] = criterion
        if criterion == "exact":
            passes = value == threshold
            result["pass"] = bool(passes)
            result["status"] = "pass" if passes else "fail"
            return result
        if criterion in ("below", "above", "in_range", "equal"):
            if not is_finite_real_scalar(value):
                msg = f"unsupported_criterion_for_config_metric:{criterion}"
                warnings.append(msg)
                result["pass"] = False
                result["status"] = msg
                return result
            passes = _check_gate_criterion(value, threshold, criterion)
            result["pass"] = bool(passes)
            result["status"] = "pass" if passes else "fail"
            return result
        msg = f"unknown_criterion:{criterion}"
        warnings.append(msg)
        result["pass"] = False
        result["status"] = msg
        return result
    if metric not in _KNOWN_METRICS:
        msg = f"unknown_metric:{metric}"
        warnings.append(msg)
        result["metric"] = metric
        result["value"] = None
        result["pass"] = False
        result["status"] = msg
        return result
    value = metrics.get(metric)
    result["metric"] = metric
    if value is None or not math.isfinite(float(value)):
        result["value"] = None
        result["pass"] = False
        result["status"] = "metric_unavailable"
        return result
    result["value"] = value
    passes = _check_gate_criterion(value, spec.get("threshold"), spec.get("criterion", "below"))
    result["pass"] = passes
    result["status"] = "pass" if passes else "fail"
    return result


# ──────────────────────────────────────────────────────────────
# v0.2.26 computation-basis contracts
# ──────────────────────────────────────────────────────────────

#: Allowed values for AxisSpec.status
_AXIS_STATUS_VALUES: frozenset[str] = frozenset({"active", "collapsed", "indexed"})

#: Allowed values for BasisSpec.space_basis
_SPACE_BASIS_VALUES: frozenset[str] = frozenset(
    {"collapsed", "xy", "xyz", "laminar_depth", "graph"}
)

#: Allowed values for BasisSpec.time_basis
_TIME_BASIS_VALUES: frozenset[str] = frozenset(
    {"continuous_ms", "discrete_steps", "slow_proxy"}
)

#: Allowed values for BasisSpec.field_regime
_FIELD_REGIME_VALUES: frozenset[str] = frozenset(
    {
        "laminar_proxy",
        "quasi_static_resistive",
        "solved_poisson",
        "future_admittive",
        "future_maxwell",
    }
)

#: Regimes that are declared future; never claim implemented=True for these
_FUTURE_FIELD_REGIMES: frozenset[str] = frozenset({"future_admittive", "future_maxwell"})

#: Allowed values for BasisSpec.source_mode
_SOURCE_MODE_BASIS_VALUES: frozenset[str] = frozenset(
    {"total_membrane_current", "decomposed_cap_ion_syn", "proxy_no_field_solve"}
)

_SOURCE_MODE_BASIS_STATUS: dict[str, dict[str, Any]] = {
    "proxy_no_field_solve": {
        "status": "active",
        "executable": True,
        "operator_type": "linear_projection",
    },
    "total_membrane_current": {
        "status": "reserved",
        "executable": False,
        "operator_type": "direct_readout",
    },
    "decomposed_cap_ion_syn": {
        "status": "reserved",
        "executable": False,
        "operator_type": "direct_readout",
    },
}

#: Allowed values for BasisSpec.probe_basis
_PROBE_BASIS_VALUES: frozenset[str] = frozenset(
    {
        "none",
        "spike_only",
        "field_proxy",
        "multimodal_proxy",
        "physical_forward_model",
    }
)


@dataclass(frozen=True)
class AxisSpec:
    """Typed descriptor for one tensor axis in the TFNE scaffold.

    Describes whether a spatial/feature dimension is actively computed
    (``active``), collapsed to a scalar or removed (``collapsed``), or
    indexed by an explicit label set (``indexed``).

    These are documentation/contract objects; they do not affect JAX
    execution. They appear in manifest output to make axis semantics
    explicit and auditable.

    Attributes
    ----------
    name : str
        Canonical dimension name (e.g. ``"x"``, ``"y"``, ``"z"``, ``"t"``).
    status : str
        One of ``"active"``, ``"collapsed"``, ``"indexed"``.
    size : int or None
        Known static size, if any. ``None`` if dynamic or not applicable.
    units_or_status : str
        Physical units (``"mm"``, ``"ms"``) or proxy status
        (``"declared"``, ``"proxy"``). Default ``"declared"``.
    """

    name: str
    status: str = "active"
    size: Optional[int] = None
    units_or_status: str = "declared"


    def validate(self) -> dict[str, Any]:
        """Return a JSON-safe validation dict."""
        issues: list[str] = []
        if not self.name:
            issues.append("name_empty")
        if self.status not in _AXIS_STATUS_VALUES:
            issues.append(f"invalid_status:{self.status!r}")
        if self.size is not None and self.size <= 0:
            issues.append(f"size_must_be_positive_got:{self.size}")
        return {
            "valid": not issues,
            "issues": issues,
            "name": self.name,
            "status": self.status,
            "size": self.size,
            "units_or_status": self.units_or_status,
        }

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-safe dict representation."""
        return {
            "name": self.name,
            "status": self.status,
            "size": self.size,
            "units_or_status": self.units_or_status,
        }


@dataclass(frozen=True)
class BasisSpec:
    """Typed descriptor for the computation basis of a TFNE run.

    Declares the spatial, temporal, and field regime without claiming
    physical amplitude or biological validity. Future electrodynamic
    regimes (``future_maxwell``, ``future_admittive``) are recorded as
    declared-future modules: ``implemented=False``,
    ``claim_allowed=False``.

    The default matches the current v0.2.27 laminar-proxy scaffold.

    Attributes
    ----------
    space_basis : str
        Spatial computation domain. Default ``"laminar_depth"``.
    time_basis : str
        Temporal basis. Default ``"continuous_ms"``.
    field_regime : str
        Field computation regime. Default ``"laminar_proxy"``.
    source_mode : str
        Source model. Default ``"proxy_no_field_solve"``.
    probe_basis : str
        Probe operator class. Default ``"multimodal_proxy"``.
    axes : tuple of AxisSpec
        Explicit axis descriptors. Default: x/y collapsed, z active.
    """

    space_basis: str = "laminar_depth"
    time_basis: str = "continuous_ms"
    field_regime: str = "laminar_proxy"
    source_mode: str = "proxy_no_field_solve"
    probe_basis: str = "multimodal_proxy"
    axes: tuple[Any, ...] = field(
        default_factory=lambda: (
            AxisSpec(name="x", status="collapsed"),
            AxisSpec(name="y", status="collapsed"),
            AxisSpec(name="z", status="active", units_or_status="proxy"),
        )
    )

    @property
    def implemented(self) -> bool:
        """True if this regime has a runtime implementation in the current package."""
        # Future regimes are always unimplemented by doctrine
        if self.field_regime in _FUTURE_FIELD_REGIMES:
            return False
        # solved_poisson is specified but not solved as of v0.5.x
        if self.field_regime == "solved_poisson":
            return False
        return True

    @property
    def claim_allowed(self) -> bool:
        """Physical amplitude claims are always False in proxy/scaffold regimes."""
        # Claims require solved field with calibrated conductivity; not as of v0.5.x
        return False

    @property
    def source_mode_status(self) -> dict[str, Any]:
        """Return the execution status of the declared source mode."""
        return dict(
            _SOURCE_MODE_BASIS_STATUS.get(
                self.source_mode,
                {
                    "status": "invalid",
                    "executable": False,
                    "operator_type": "unresolved",
                },
            )
        )


    def validate(self) -> dict[str, Any]:
        """Return a JSON-safe validation dict. Raises ValueError on invalid enum."""
        issues: list[str] = []
        if self.space_basis not in _SPACE_BASIS_VALUES:
            issues.append(f"invalid_space_basis:{self.space_basis!r}")
        if self.time_basis not in _TIME_BASIS_VALUES:
            issues.append(f"invalid_time_basis:{self.time_basis!r}")
        if self.field_regime not in _FIELD_REGIME_VALUES:
            issues.append(f"invalid_field_regime:{self.field_regime!r}")
        if self.source_mode not in _SOURCE_MODE_BASIS_VALUES:
            issues.append(f"invalid_source_mode:{self.source_mode!r}")
        if self.probe_basis not in _PROBE_BASIS_VALUES:
            issues.append(f"invalid_probe_basis:{self.probe_basis!r}")
        # Axis-space consistency checks
        active_axes = {a.name for a in self.axes if a.status == "active"}
        for ax in self.axes:
            v = ax.validate()
            if not v["valid"]:
                issues.extend([f"axis_{ax.name}:{i}" for i in v["issues"]])
        if self.space_basis == "collapsed" and active_axes:
            issues.append(f"collapsed_basis_must_not_have_active_axes:{sorted(active_axes)}")
        if self.space_basis == "xy" and "z" in active_axes:
            issues.append("xy_basis:z_must_not_be_active_unless_indexed")
        if self.space_basis == "xyz":
            missing = {"x", "y", "z"} - active_axes - {
                a.name for a in self.axes if a.status in ("active", "indexed")
            }
            if missing:
                issues.append(f"xyz_basis:missing_active_or_indexed_axes:{sorted(missing)}")
        if self.space_basis == "laminar_depth":
            z_ok = any(
                a.name == "z" and a.status in ("active", "indexed") for a in self.axes
            )
            if not z_ok:
                issues.append("laminar_depth_basis:z_must_be_active_or_indexed")
        return {
            "valid": not issues,
            "issues": issues,
            "space_basis": self.space_basis,
            "time_basis": self.time_basis,
            "field_regime": self.field_regime,
            "source_mode": self.source_mode,
            "source_mode_status": self.source_mode_status["status"],
            "source_mode_executable": self.source_mode_status["executable"],
            "probe_basis": self.probe_basis,
            "implemented": self.implemented,
            "future_regime": self.field_regime in _FUTURE_FIELD_REGIMES,
            "claim_allowed": self.claim_allowed,
        }

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dict including axis dimension_status."""
        dim_status = {a.name: a.status for a in self.axes}
        return {
            "space_basis": self.space_basis,
            "time_basis": self.time_basis,
            "field_regime": self.field_regime,
            "source_mode": self.source_mode,
            "source_mode_status": self.source_mode_status["status"],
            "source_mode_executable": self.source_mode_status["executable"],
            "probe_basis": self.probe_basis,
            "dimension_status": dim_status,
            "implemented": self.implemented,
            "future_regime": self.field_regime in _FUTURE_FIELD_REGIMES,
            "claim_allowed": self.claim_allowed,
        }


def default_basis_spec() -> BasisSpec:
    """Return the default BasisSpec matching the current laminar-proxy scaffold."""
    return BasisSpec()


def _default_basis_dict() -> dict[str, Any]:
    """Return JSON-safe basis metadata dict for manifest embedding."""
    return default_basis_spec().to_dict()


# ──────────────────────────────────────────────────────────────
def _normalize_manifest_readout(
    readout: Any,
) -> Optional[dict[str, Any]]:
    """Normalize any supported readout argument shape for :meth:`Model.manifest`.

    Accepted input forms:

    * ``None``                    → returns ``None``
    * ``dict``                    → returned unchanged (legacy shape)
    * :class:`ReadoutResult`      → wrapped in list, then converted
    * ``list/tuple`` of :class:`ReadoutResult` → converted to summary dict
    * ``list/tuple`` of ``dict``  → converted to summary dict

    The returned dict (when non-None) always contains:

    * ``readout_results``    – list of JSON-safe readout result dicts
    * ``requested_metrics``  – list of metric name strings
    * ``n_results``          – integer count
    * ``physical_amplitude_calibrated`` – always False
    """
    if readout is None:
        return None
    if isinstance(readout, dict):
        return readout
    # Normalize single ReadoutResult to a one-element list.
    if isinstance(readout, ReadoutResult):
        readout = [readout]
    if isinstance(readout, (list, tuple)):
        items: list[dict[str, Any]] = []
        metrics: list[str] = []
        for item in readout:
            if isinstance(item, ReadoutResult):
                items.append(item.to_dict())
                metrics.append(item.metric)
            elif isinstance(item, dict):
                items.append(json_safe(item))
                metrics.append(str(item.get("metric", "unknown")))
            else:
                items.append(json_safe({"raw": str(item)}))
                metrics.append("unknown")
        return {
            "readout_results": items,
            "requested_metrics": metrics,
            "n_results": len(items),
            "physical_amplitude_calibrated": False,
        }
    # Fallback: stringify unknown types rather than crash.
    return {"readout_results": [json_safe({"raw": str(readout)})], "n_results": 1,
            "physical_amplitude_calibrated": False}

