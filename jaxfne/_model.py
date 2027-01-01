"""Model: the immutable, runnable model built from a validated Configuration.

Split out of ``jaxfne/core.py`` (slice 4 of the core.py monolith split, see
``docs/v047_refactor_audit.md``). ``jaxfne/core.py`` re-exports every symbol
here for backward compatibility -- import from ``jaxfne.core``, not this
module, unless you are working on core.py itself.

This is the biggest single integration surface in the split: Model reaches
into RuntimeConfig (jaxfne/_runtime_config.py) and Signals/Objective/metric
helpers (jaxfne/_signals.py) pervasively, and is itself the target of
``construct()`` (still in core.py, the genuine hub that pulls Configuration
+ Model together -- extracted last, after this module exists). A handful of
manifest/schema constants (``_JAXFNE_VERSION``, ``_RECEIPT_SCHEMA_VERSION``,
``_MANIFEST_SCHEMA_VERSION``, ``_SOURCE_PROXY_METADATA``,
``_KNOWN_READOUT_METRICS``) moved here too since Model is their heaviest
consumer; core.py imports them back for its own manifest()-area usage --
one-directional (core.py -> _model.py), not a cycle.
"""

from __future__ import annotations

import functools
import json
import math
import operator
import warnings
from dataclasses import asdict, dataclass, field, replace
from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional, Sequence

import jax
import jax.numpy as jnp
import numpy as np

if TYPE_CHECKING:
    from pathlib import Path
    from .optim import OptimizerSpec

from .emitters import (
    EdgeList,
    IzhikevichParams,
    is_placeholder_dense_W,
    materialize_dense_W_from_edge_list,
    make_edge_list_from_dense,
    simulate_edge_recurrent_izhikevich,
    simulate_edge_recurrent_izhikevich_homeostatic,
    simulate_edge_recurrent_izhikevich_hdp,
    simulate_eig_izhikevich,
    simulate_receptor_exponential_izhikevich,
)
from .emitters_homeostatic_ei import HomeostaticEIParams, simulate_homeostatic_ei
from .fields import probe_laminar_modes, project_laminar_sources
from .io import config_hash, json_safe, manifest as build_manifest
from .presets import DEFAULT_SPIKE_IMPULSE_GAIN
from .experimental_hpc.contracts import SelectorSpec
from ._runtime_config import RuntimeConfig, _device_scope
from ._config import Configuration
from ._signals import (
    Signals,
    Objective,
    Simulation,
    StimulusSchedule,
    ReadoutSpec,
    ReadoutResult,
    ObjectiveReport,
    RunReceipt,
    TrialBatch,
    TrialResult,
    TrialBatchResult,
    ParadigmEvent,
    ParadigmCondition,
    _compute_all_metrics,
    _evaluate_gate_spec,
    _evaluate_loss_spec,
    _evaluate_regularizer_spec,
    _finite_or_none,
    _make_poisson_drive,
    _normalize_manifest_readout,
    _default_basis_dict,
)


@dataclass(frozen=True)
class MatrixParameterSpec:
    """Declarative specification for a tunable weight matrix parameter.

    Used in multi-parameter optimization to specify that a named parameter
    maps to a matrix (e.g., the synaptic weight matrix W) rather than a scalar.
    The mask field selects which matrix entries are subject to scaling:
    E_to_E, E_to_I, I_to_E, excitatory_to_all, or all. The matrix is
    ``[post, pre]``, so ``E_to_I`` selects entries from an E source to an I
    target and ``excitatory_to_all`` every entry with an excitatory source.

    The name is always the dict key in the parameters argument to
    :func:; do **not** add a name field here.

    Attributes
    ----------
    mask : str
        Which matrix entries to scale: "E_to_E", "E_to_I", "I_to_E",
        "excitatory_to_all", or "all" (source to target).
    bounds : tuple[float, float]
        (lower, upper) multiplicative scaling bounds.
    init : str
        Initialization scope; "current" means start from the
        model's existing weight values.
    trainable : bool
        Whether this parameter participates in optimization.
    target : str
        Name of the emitter dataclass field to read/write, e.g. "W" (the
        default, the Izhikevich edge-weight matrix) or "G" (the
        homeostatic_ei emitter's conductance matrix). Backward compatible
        default keeps every existing caller's behavior unchanged.
    """

    mask: str
    bounds: tuple
    init: str = "current"
    trainable: bool = True
    target: str = "W"


def matrix_parameter(
    *,
    mask: str,
    bounds: tuple,
    init: str = "current",
    trainable: bool = True,
    target: str = "W",
) -> MatrixParameterSpec:
    """Create a matrix parameter specification for tuning weight matrices.

    Parameters
    ----------
    mask : str
        Which matrix entries to scale: "E_to_E", "E_to_I", "I_to_E",
        "excitatory_to_all", or "all" (source to target; the matrix is
        ``[post, pre]``).
    bounds : tuple[float, float]
        (lower, upper) multiplicative scaling bounds.
    init : str
        Initialization; "current" uses existing weight values.
    trainable : bool
        Whether this parameter participates in optimization.
    target : str
        Name of the emitter dataclass field to read/write (default "W";
        e.g. "G0" for the homeostatic_ei emitter's conductance matrix).

    Returns
    -------
    MatrixParameterSpec
        Frozen specification object.

    Examples
    --------
    >>> import jaxfne as jtfne
    >>> spec = jtfne.matrix_parameter(mask="E_to_E", bounds=(0.1, 5.0))
    >>> g_spec = jtfne.matrix_parameter(mask="all", bounds=(0.1, 5.0), target="G0")
    """
    return MatrixParameterSpec(
        mask=mask, bounds=bounds, init=init, trainable=trainable, target=target
    )


_MAX_EDGE_INDEX = np.iinfo(np.int64).max


def _coerce_edge_bound(value: Any, raw_bounds: Any) -> float:
    if isinstance(value, (bool, np.bool_, str, bytes, bytearray, complex, np.complexfloating)):
        raise ValueError(
            "EdgeParameterSpec.bounds must be finite positive "
            f"(lower, upper), got {raw_bounds!r}"
        )
    dtype = getattr(value, "dtype", None)
    if dtype is not None:
        try:
            np_dtype = np.dtype(dtype)
        except TypeError:
            np_dtype = None
        if np_dtype is not None and (
            np.issubdtype(np_dtype, np.bool_) or np.issubdtype(np_dtype, np.complexfloating)
        ):
            raise ValueError(
                "EdgeParameterSpec.bounds must be finite positive "
                f"(lower, upper), got {raw_bounds!r}"
            )
        if getattr(value, "ndim", 0) != 0:
            raise ValueError(
                "EdgeParameterSpec.bounds must be finite positive "
                f"(lower, upper), got {raw_bounds!r}"
            )
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "EdgeParameterSpec.bounds must be finite positive "
            f"(lower, upper), got {raw_bounds!r}"
        ) from exc


def _coerce_nonneg_index(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_, str, bytes, bytearray, complex, np.complexfloating)):
        raise ValueError(
            f"EdgeParameterSpec.{name} entries must be non-negative integers, got {value!r}"
        )
    dtype = getattr(value, "dtype", None)
    if dtype is not None:
        try:
            np_dtype = np.dtype(dtype)
        except TypeError:
            np_dtype = None
        if np_dtype is not None and (
            np.issubdtype(np_dtype, np.bool_) or not np.issubdtype(np_dtype, np.integer)
        ):
            raise ValueError(
                f"EdgeParameterSpec.{name} entries must be non-negative integers, got {value!r}"
            )
        if getattr(value, "ndim", 0) != 0:
            raise ValueError(
                f"EdgeParameterSpec.{name} entries must be non-negative integer scalars, got {value!r}"
            )
    try:
        idx = operator.index(value)
    except TypeError as exc:
        raise ValueError(
            f"EdgeParameterSpec.{name} entries must be non-negative integers, got {value!r}"
        ) from exc
    if idx < 0 or idx > _MAX_EDGE_INDEX:
        raise ValueError(
            f"EdgeParameterSpec.{name} entries must be integers in [0, {_MAX_EDGE_INDEX}], got {value!r}"
        )
    return int(idx)


@dataclass(frozen=True)
class EdgeParameterSpec:
    """Declarative grouped parameter over executable ``EdgeList.weight`` entries.

    ``pre`` and ``post`` reuse the package's canonical :class:`SelectorSpec`
    grammar.  ``receptor_indices`` and ``edge_indices`` add optional mechanism
    and explicit-edge constraints.  The parameter value is a positive edge
    magnitude; each selected edge keeps the sign already carried by its
    executable weight.
    ``bounds`` is a ``(lower, upper)`` pair of finite positives with
    ``0 < lower <= upper``; any other length (including a three-element
    log-scale bound) is refused.
    """

    pre: Optional[SelectorSpec | Mapping[str, Any]] = None
    post: Optional[SelectorSpec | Mapping[str, Any]] = None
    receptor_indices: Optional[tuple[int, ...]] = None
    edge_indices: Optional[tuple[int, ...]] = None
    bounds: tuple[float, float] = (0.1, 5.0)
    init: str = "current"
    trainable: bool = True

    def __post_init__(self) -> None:
        for name in ("pre", "post"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, SelectorSpec):
                if isinstance(value, Mapping):
                    value = SelectorSpec(**dict(value))
                else:
                    raise TypeError(f"EdgeParameterSpec.{name} must be a SelectorSpec or mapping")
                object.__setattr__(self, name, value)
        for name in ("receptor_indices", "edge_indices"):
            value = getattr(self, name)
            if value is not None:
                if isinstance(value, (str, bytes, bytearray)):
                    raise ValueError(
                        f"EdgeParameterSpec.{name} must be a sequence of non-negative integers, "
                        f"got {value!r}"
                    )
                try:
                    items = tuple(value)
                except TypeError as exc:
                    raise ValueError(
                        f"EdgeParameterSpec.{name} must be a sequence of non-negative integers, "
                        f"got {value!r}"
                    ) from exc
                object.__setattr__(
                    self, name, tuple(_coerce_nonneg_index(x, name) for x in items)
                )
        if isinstance(self.bounds, (str, bytes, bytearray)):
            raise ValueError(
                "EdgeParameterSpec.bounds must be a (lower, upper) pair; "
                f"got {self.bounds!r}"
            )
        try:
            bounds_t = tuple(self.bounds)
        except TypeError as exc:
            raise ValueError(
                "EdgeParameterSpec.bounds must be a (lower, upper) pair; "
                f"got {self.bounds!r}"
            ) from exc
        if len(bounds_t) != 2:
            raise ValueError(
                "EdgeParameterSpec.bounds must be a (lower, upper) pair; "
                f"got {self.bounds!r}"
            )
        lo = _coerce_edge_bound(bounds_t[0], self.bounds)
        hi = _coerce_edge_bound(bounds_t[1], self.bounds)
        if not (math.isfinite(lo) and math.isfinite(hi) and 0.0 < lo <= hi):
            raise ValueError(
                "EdgeParameterSpec.bounds must be finite positive "
                f"(lower, upper), got {self.bounds!r}"
            )
        object.__setattr__(self, "bounds", (lo, hi))
        if (
            self.pre is None
            and self.post is None
            and not self.receptor_indices
            and not self.edge_indices
        ):
            raise ValueError(
                "EdgeParameterSpec requires a pre/post selector, receptor_indices, "
                "or explicit edge_indices"
            )

    def to_dict(self) -> dict[str, Any]:
        """Return a compact JSON-safe selector and bounds declaration."""
        return {
            "type": "EdgeParameterSpec",
            "pre": asdict(self.pre) if self.pre is not None else None,
            "post": asdict(self.post) if self.post is not None else None,
            "receptor_indices": list(self.receptor_indices)
            if self.receptor_indices is not None
            else None,
            "edge_indices": list(self.edge_indices) if self.edge_indices is not None else None,
            "bounds": list(self.bounds),
            "init": self.init,
            "trainable": self.trainable,
            "parameterization": "positive_magnitude_fixed_edge_sign",
        }


def edge_parameter(
    *,
    pre: Optional[SelectorSpec | Mapping[str, Any]] = None,
    post: Optional[SelectorSpec | Mapping[str, Any]] = None,
    receptor_indices: Optional[Sequence[int]] = None,
    edge_indices: Optional[Sequence[int]] = None,
    bounds: tuple[float, float] = (0.1, 5.0),
    init: str = "current",
    trainable: bool = True,
) -> EdgeParameterSpec:
    """Declare a positive grouped magnitude over executable recurrent edges."""
    return EdgeParameterSpec(
        pre=pre,
        post=post,
        receptor_indices=receptor_indices,
        edge_indices=edge_indices,
        bounds=bounds,
        init=init,
        trainable=trainable,
    )


@dataclass
class TuneResult:
    """Result object returned by Model.tune() with multi-parameter optimization.

    This is a typed container for tuning results, with JSON-safe serialization
    via to_dict() method for reporting and logging.

    Attributes
    ----------
    best_parameters : dict[str, float]
        Optimized parameter values.
    best_score : float
        Best (lowest) objective score achieved.
    history : list[dict[str, Any]]
        Per-generation records with scores and parameter values.
    summary : dict[str, Any]
        High-level tuning summary (targets vs achieved, initial vs final scores, etc).
    model : Optional[Any]
        The model object (if returned by tuning; may be None for metadata-only runs).
    """

    best_parameters: dict[str, float]
    best_score: float
    history: list[dict[str, Any]]
    summary: dict[str, Any]
    model: Any = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to JSON-safe dictionary for serialization."""

        return json_safe(
            {
                "best_parameters": self.best_parameters,
                "best_score": self.best_score,
                "history": self.history,
                "summary": self.summary,
            }
        )

    def __iter__(self):
        """Support legacy tuple unpacking: ``model, report = tune(...)``.

        New code should use ``result.model`` and ``result.summary``.  The iterator
        remains to preserve existing notebooks and tests while surfacing a
        deprecation warning.
        """
        warnings.warn(
            "Tuple-unpacking TuneResult is deprecated; use result.model and result.summary.",
            DeprecationWarning,
            stacklevel=2,
        )
        yield self.model
        yield self.summary


_JAXFNE_VERSION = "0.5.20"
_RECEIPT_SCHEMA_VERSION = "run_receipt_v0.0.21"
_MANIFEST_SCHEMA_VERSION = "manifest.v0.0.21"


# v0.0.21: explicit source proxy metadata.
# Documents what the current Izhikevich scaffold computes as the "source" field.
# Reading the edge/dense kernels: source_proxy = source_scale * (current_native
# + DEFAULT_SPIKE_IMPULSE_GAIN * spikes), where current_native = drive +
# recurrent_syn + noise. The gain constant lives in presets.py and is shared by
# every kernel variant in emitters.py (simulate_edge_recurrent_izhikevich and
# the dense variants) -- they must stay in sync or the double-count guard
# below breaks. No physical-amplitude claim is made; this remains an
# uncalibrated proxy. The double-count guard records that synaptic current
# enters the source only via the single proxy expression, not as a separate
# additive term.
_SOURCE_PROXY_METADATA: dict[str, Any] = {
    "source_model": "izhikevich_native_current_plus_spike_impulse_proxy",
    "source_mode": "native_current_plus_spike_impulse_proxy",
    "source_mode_class": "canonical",
    "includes_native_current": True,
    "includes_drive_current": True,
    "includes_recurrent_synaptic_current": True,
    "includes_noise_current": True,
    "includes_spike_impulse": True,
    "spike_impulse_gain": DEFAULT_SPIKE_IMPULSE_GAIN,
    "source_contract": {
        "native_current": "drive + recurrent_synaptic + noise",
        "spike_term": "DEFAULT_SPIKE_IMPULSE_GAIN * spikes",
        "gain_owner": "jaxfne.presets.DEFAULT_SPIKE_IMPULSE_GAIN",
        "sign_convention": "positive additive spike impulse; recurrent weights carry signs",
        "support": "time_by_neuron",
        "normalization": "per_neuron_source_scale",
        "representation": "relative",
        "calibration": "explicit_boundary_transform",
    },
    "source_calibration_status": "uncalibrated_izhikevich_native_current",
    "physical_amplitude_calibrated": False,
    "double_count_synaptic_current_guard": ("single_proxy_expression_no_extra_synaptic_source"),
    "double_count_evidence": {
        "status": "helper_backed",
        "composition": "source_scale * (current_native + spike_gain * spikes)",
        "synaptic_term_location": "current_native",
        "separate_synaptic_source": False,
        "implementation": "emitters._source_proxy_from_components",
    },
}

_KNOWN_READOUT_METRICS = frozenset(
    {
        "spike_rate_hz",
        "spike_count",
        "mean_V_m",
        "csd_abs_mean",
        "lfp_abs_mean",
        "source_abs_mean",
    }
)


def stimulus_schedule(
    events: Sequence[Any],
    n_neurons: int,
    *,
    drive_amplitude: float = 5.0,
    event_duration_ms: float = 50.0,
    layer_labels: Optional[Sequence[str]] = None,
) -> StimulusSchedule:
    """Build a :class:`StimulusSchedule` from a sequence of events.

    Each event may be a :class:`ParadigmEvent` or a dict-like with at least
    ``onset_ms``. Dict events are unchanged by the P-017 contract: missing
    ``amplitude``/``duration_ms``/``is_drive_event`` fall back to
    ``drive_amplitude``/``event_duration_ms``/``onset is not None and amplitude
    != 0``.

    A :class:`ParadigmEvent` injects drive only when it carries a stimulus
    (``stimulus`` is neither None nor empty), is not an omission, and has an
    onset. Every other event keeps its dict with ``amplitude`` 0.0 and
    ``is_drive_event`` False, as omissions do. For an injecting event:
    duration is the event's own ``duration_ms`` when set, else
    ``metadata["event_duration_ms"]``, else the ``event_duration_ms``
    argument; amplitude is ``metadata["drive_amplitude"]``, else the
    ``drive_amplitude`` argument; targets are ``metadata["target_indices"]``
    as before, or ``metadata["target_layer"]`` resolved to the indices of the
    neurons whose entry of ``layer_labels`` (one label per neuron) equals it.
    A ``target_layer`` with ``layer_labels`` None, matching no neuron, or
    combined with ``target_indices`` raises ``ValueError``.

    No calibrated-current or physical-amplitude claim is made.
    """
    n_neurons_int = int(n_neurons)
    if layer_labels is not None:
        layer_labels = tuple(layer_labels)
        if len(layer_labels) != n_neurons_int:
            raise ValueError(
                f"layer_labels must have one label per neuron (expected {n_neurons_int}, "
                f"got {len(layer_labels)})."
            )
    ev_dicts: list[dict[str, Any]] = []
    for e in events:
        if isinstance(e, ParadigmEvent):
            dur = (
                float(e.duration_ms)
                if e.duration_ms is not None
                else float(e.metadata.get("event_duration_ms", event_duration_ms))
            )
            amp = float(e.metadata.get("drive_amplitude", drive_amplitude))
            has_indices = "target_indices" in e.metadata
            has_layer = "target_layer" in e.metadata
            if has_indices and has_layer:
                raise ValueError(
                    f"ParadigmEvent {e.label!r} sets both 'target_layer' and "
                    "'target_indices' in metadata; pass only one."
                )
            target_indices = None
            if has_layer:
                want = e.metadata["target_layer"]
                if layer_labels is None:
                    raise ValueError(
                        f"ParadigmEvent {e.label!r} sets "
                        f"metadata['target_layer']={want!r} but no layer_labels "
                        "were provided; pass layer_labels (one label per neuron)."
                    )
                target_indices = [
                    i for i, lab in enumerate(layer_labels) if lab == want
                ]
                if not target_indices:
                    raise ValueError(
                        f"ParadigmEvent {e.label!r} sets "
                        f"metadata['target_layer']={want!r} but no neuron has "
                        "that layer label."
                    )
            elif has_indices:
                target_indices = e.metadata["target_indices"]
            has_stimulus = e.stimulus is not None and e.stimulus != ""
            is_drive = has_stimulus and not e.is_omission and e.onset_ms is not None
            ev_dict = {
                "label": e.label,
                "onset_ms": float(e.onset_ms) if e.onset_ms is not None else 0.0,
                "duration_ms": dur,
                "amplitude": amp if is_drive else 0.0,
                "is_drive_event": is_drive,
            }
            if target_indices is not None:
                ev_dict["target_indices"] = target_indices
            ev_dicts.append(ev_dict)
        else:
            d = dict(e)
            if "amplitude" not in d:
                d["amplitude"] = drive_amplitude
            if "duration_ms" not in d:
                d["duration_ms"] = event_duration_ms
            if "is_drive_event" not in d:
                d["is_drive_event"] = d.get("onset_ms") is not None and d["amplitude"] != 0.0
            ev_dicts.append(d)
    return StimulusSchedule(
        events=tuple(ev_dicts),
        n_neurons=n_neurons_int,
    )


# --- Method implementations, split out (Phase 2 defragmentation, 2026-07-20)
# into sibling modules -- must be imported after the shared constants/classes
# above, since each submodule does `from ._model import ...` at ITS OWN
# module level for these names. Model class below delegates to these.
from ._model_simulate import (
    _simulate_arrays as _simulate_arrays_impl,
    _resolve_stimulus_schedule as _resolve_stimulus_schedule_impl,
    simulate as _simulate_impl,
    _simulate_homeostatic_ei as _simulate_homeostatic_ei_impl,
    last_homeostasis_diagnostics as _last_homeostasis_diagnostics_impl,
    last_hdp_diagnostics as _last_hdp_diagnostics_impl,
    simulate_condition as _simulate_condition_impl,
    simulate_batch as _simulate_batch_impl,
    run_trials as _run_trials_impl,
)
from ._model_readout import (
    run_receipt as _run_receipt_impl,
    compute_readout as _compute_readout_impl,
    probe as _probe_impl,
    record as _record_impl,
)
from ._model_evaluate import (
    evaluate as _evaluate_impl,
    evaluate_report as _evaluate_report_impl,
    _evaluate_group_rate_targets as _evaluate_group_rate_targets_impl,
    _evaluate_soft_rate_targets,
)
from ._model_tune import (
    tune as _tune_impl,
    _tune_multiparameter as _tune_multiparameter_impl,
    with_emitter_parameters as _with_emitter_parameters_method_impl,
    with_hdp_initial_state as _with_hdp_initial_state_impl,
    with_recurrent_coupling as _with_recurrent_coupling_impl,
    _model_with_scalar_parameter,
    _mask_for_parameter,
    _model_with_matrix_parameter,
    _model_with_parameters,
)
from ._model_manifest import manifest as _manifest_impl


_CHECKPOINT_SCHEMAS = frozenset({"model_checkpoint_v1", "model_checkpoint_v2"})


def _restored_delay_steps(archive) -> "jnp.ndarray":
    """Delays from the checkpoint, or the legacy zero assumption for v1, said out loud.

    v1 checkpoints did not persist ``delay_steps`` at all. Zero is the only value
    recoverable from them -- but a missing field is **not** evidence that the
    original model had zero delays, and restoring silently would repeat the defect
    in a quieter form. Warn so the assumption is visible at the call site.
    """
    if "edge_delay_steps" in archive.files:
        return jnp.array(archive["edge_delay_steps"])
    import warnings as _warnings

    _warnings.warn(
        "checkpoint predates delay persistence (schema model_checkpoint_v1): it "
        "carries no edge delay_steps, so delays are being reconstructed as zero. "
        "This is a legacy compatibility assumption, NOT evidence that the original "
        "model had zero delays -- if it had finite delays they were lost when the "
        "checkpoint was written and cannot be recovered. Re-checkpoint from the "
        "originating configuration to obtain a faithful model_checkpoint_v2 file.",
        UserWarning,
        stacklevel=3,
    )
    return jnp.zeros(archive["edge_pre"].shape[0], dtype=jnp.int32)


def _adex_refused(reason: str, *, jansen_rit_reason: "str | None" = None):
    """Wrap a Model method so an adex model refuses it by name before the method runs.

    ``reason`` says what the method reads that the adex route does not have. The wrapper keeps
    the wrapped function's signature and docstring (``functools.wraps``).
    """

    def wrap(fn):
        @functools.wraps(fn)
        def refused(self, *args, **kwargs):
            if jansen_rit_reason is not None and self.static.get("jansen_rit") is not None:
                raise NotImplementedError(
                    f"Model.{fn.__name__}() is not realized for emitter family 'jansen_rit': {jansen_rit_reason}"
                )
            family = (
                "adex"
                if self.static.get("adex") is not None
                else ("adex2comp" if self.static.get("adex2comp") is not None else None)
            )
            if family is not None:
                raise NotImplementedError(
                    f"Model.{fn.__name__}() is not realized for emitter family '{family}': {reason}"
                )
            return fn(self, *args, **kwargs)

        return refused

    return wrap


@dataclass(frozen=True)
class Model:
    """Immutable, runnable model built from a validated :class:`Configuration`.

    Holds the source ``cfg``, the dynamic ``params`` pytree (arrays that may be
    tuned/traced), and ``static`` metadata (JIT-static, non-array). Construct via
    :func:`construct`; run via :func:`simulate` / :meth:`simulate`. Also exported
    as the alias ``Net``. The model is a computational scaffold; its field and
    probe outputs are proxy readouts, not calibrated physical signals.
    """

    cfg: Configuration
    params: dict[str, Any]
    static: dict[str, Any]

    def __getstate__(self) -> dict[str, Any]:
        """Pickle and copy without the event delivery tables, which hold local closures.

        ``simulate`` with ``edge_delivery="event"`` keeps them on the Model; the next run rebuilds
        them from the edges.
        """
        state = dict(self.__dict__)
        state.pop("_event_plans", None)
        return state

    @property
    def x_sources(self) -> tuple[Any, ...]:
        """Realized constant input sources, derived at access from executed state.

        One frozen :class:`XSource` per realized ``(area, layer, cell_type)``
        group (one entry per distinct drive value within a group, in
        first-appearance order): the per-neuron drive channel ``simulate``
        reads: ``params["emitter"].drive``, or ``static["adex"]``'s
        ``triple_drive_pA`` on the AdEx route, grouped by the population's
        own final area/layer/cell-type labels. Each entry carries
        ``n_neurons``, the count of neurons with exactly that target and
        value, so the per-neuron drive reconstructs as each value repeated
        ``n_neurons`` times. The unit follows the emitter family
        (``"native_current"``, ``"pA"`` on AdEx). Nothing is stored,
        so ``set_parameter``/tune rebuilds, ``connect()`` merges (drive
        concatenates with the emitter; areas are namespaced in the merged
        neuron table) and the LIF restore (final labels) are always
        reflected. The frozen dataclass rejects assignment
        (``FrozenInstanceError``, an ``AttributeError``).

        Excludes everything that is not the constant drive channel:
        Simulation-level Poisson streams (they ride the run manifest from
        ``signals.metadata``), additive ``paradigm``/``StimulusSchedule``
        inputs and per-step ``drive_schedule`` arrays (time-varying, not
        constant sources), and routes without a constant drive channel at
        all; the HH route (``HHParams`` carries no ``drive``) and the AdEx
        route without a declared triple drive (``triple_drive_pA`` None)
        both report ``()``.
        """
        from .inputs import XSource

        import numpy as _np

        static = self.static or {}
        params = self.params or {}
        adex = static.get("adex") or static.get("adex2comp")
        if adex is not None:
            triple = adex.get("triple_drive_pA", None)
            if triple is None:
                return ()
            unit = "pA"
            values = [
                float(v) for v in _np.atleast_1d(_np.asarray(triple, dtype=float)).tolist()
            ]
        else:
            drive = getattr(params.get("emitter"), "drive", None)
            if drive is None:
                return ()
            unit = "native_current"
            values = [
                float(v) for v in _np.atleast_1d(_np.asarray(drive, dtype=float)).tolist()
            ]
        raw_rows = static.get("neuron_metadata")
        rows = list(raw_rows) if raw_rows is not None else None
        if rows is None or len(rows) != len(values):
            emitter = params.get("emitter")
            labels = tuple(getattr(emitter, "labels", ()) or ())
            if len(labels) != len(values):
                # Degenerate: no label basis matches the drive channel;
                # report nothing rather than invented targets.
                return ()
            layer_labels = getattr(emitter, "layer_labels", None) or tuple(
                "unspecified" for _ in labels
            )
            rows = [
                {
                    "area": "network",
                    "layer": str(layer_labels[i]),
                    "cell_type": str(labels[i]),
                }
                for i in range(len(values))
            ]
        grouped: dict[tuple[str, str, str], dict[Any, list[float]]] = {}
        for row, value in zip(rows, values):
            key = (
                str(row.get("area")),
                str(row.get("layer")),
                str(row.get("cell_type")),
            )
            bucket = grouped.setdefault(key, {})
            marker = value if value == value else "nan"
            bucket.setdefault(marker, []).append(value)
        return tuple(
            XSource(
                kind="constant",
                targets=key,
                value=float(members[0]),
                unit=unit,
                n_neurons=len(members),
            )
            for key, bucket in grouped.items()
            for members in bucket.values()
        )

    def _require_izhikevich_emitter(self, method_name: str) -> "IzhikevichParams":
        """Guard for `Model` methods not yet generalized beyond the Izhikevich
        emitter family. Raises a clear, actionable error instead of an
        AttributeError from a missing Izhikevich-only field (e.g. `v0`/`W`)
        on a different emitter family's params dataclass (e.g.
        `HomeostaticEIParams`, which has no `v0`/`layer_labels`/`a`-`d`)."""
        emitter = self.params["emitter"]
        if not isinstance(emitter, IzhikevichParams):
            raise NotImplementedError(
                f"Model.{method_name}() is not yet supported for the "
                f"{type(emitter).__name__} emitter family: it reads Izhikevich "
                "parameters (v0, W, a-d), which this family does not have."
            )
        return emitter

    def summary(self) -> dict[str, Any]:
        """Return compact JSON-safe model metadata for notebook display."""
        emitter = self._require_izhikevich_emitter("summary")
        return json_safe(
            {
                "config_hash": config_hash(self.cfg),
                "n_units": int(emitter.v0.shape[0]),
                "n_contacts": int(self.static.get("n_contacts", 16)),
                "claim_level": self.cfg.metadata.get("claim_level", "computational_scaffold"),
                "source_calibration_status": self.cfg.metadata.get(
                    "source_calibration_status", "uncalibrated_izhikevich_native_current"
                ),
                "field_solver_status": self.cfg.metadata.get(
                    "field_solver_status", "linear_solver"
                ),
                "field_claim_level": "proxy_readout",
                "physical_amplitude_calibrated": False,
                "connectivity": self.connectivity_summary(),
            }
        )

    _CONNECTIVITY_EXACT_STATS_MAX_EDGES = 5_000_000

    @_adex_refused(
        "the edges live in static['adex'] and this report reads params['edge_list'], and the "
        "per-rule counts are not kept on this route"
    )
    def connectivity_summary(self) -> dict[str, Any]:
        """Report realized connectivity and how it was composed.

        Connectivity composes as a multiset union::

            E_realized = E_baseline  U  E_rule_1  U  ...  U  E_rule_k

        unless the baseline is explicitly suppressed with ``connectivity(p_connect=0.0)``.
        Duplicate ``(pre, post)`` pairs are **not** merged: they are retained as parallel
        edges, and their currents sum at the postsynaptic segment reduction, so the
        effective coupling for such a pair is the sum of the parallel weights. This
        method exists to make that composition unmistakable rather than implicit.
        """
        import numpy as _np

        edge_list = self.params.get("edge_list")
        n_edges = int(edge_list.n_edges) if edge_list is not None else 0
        rules = [
            {
                "name": r.get("name"),
                "status": r.get("status"),
                "compiled_n_edges": r.get("compiled_n_edges"),
            }
            for r in (self.cfg.metadata.get("circuit", {}) or {}).get("connections") or []
        ]
        rule_edges = sum(int(r["compiled_n_edges"] or 0) for r in rules)
        out: dict[str, Any] = {
            "n_edges": n_edges,
            "composition": "multiset_union",
            "parallel_edges_merged": False,
            "parallel_edge_reduction": "segment_sum over post; parallel weights add",
            "baseline_edges": n_edges - rule_edges,
            "rule_edges": rule_edges,
            "rules": rules,
            "baseline_suppressed": (self.cfg.metadata.get("connectivity") or {}).get("p_connect")
            == 0.0,
        }
        # Exact duplicate/degree statistics are O(E log E); skip them rather than
        # making an inspection helper the most expensive call in a large session.
        if 0 < n_edges <= self._CONNECTIVITY_EXACT_STATS_MAX_EDGES:
            pre = _np.asarray(edge_list.pre).astype(_np.int64)
            post = _np.asarray(edge_list.post).astype(_np.int64)
            if _np.any(post < 0):
                raise ValueError(
                    "EdgeList.post contains negative neuron indices; "
                    f"got min={int(post.min())}"
                )
            unique_pairs = int(_np.unique(pre * (int(post.max()) + 1) + post).size)
            out.update(
                {
                    "unique_pre_post_pairs": unique_pairs,
                    "parallel_edges": n_edges - unique_pairs,
                    "realized_max_in_degree": int(_np.bincount(post).max()),
                    "exact_stats": True,
                }
            )
        else:
            out["exact_stats"] = False
        return json_safe(out)

    def neuron_table(self) -> list[dict[str, Any]]:
        """Return declared neuron metadata rows for area/layer/cell-type grouping."""
        rows = self.static.get("neuron_metadata")
        if rows is not None:
            return [dict(row) for row in rows]
        emitter = self._require_izhikevich_emitter("neuron_table")
        layers = emitter.layer_labels or tuple("unspecified" for _ in emitter.labels)
        positions = self.params.get("positions")
        rows_out: list[dict[str, Any]] = []
        for idx, label in enumerate(emitter.labels):
            z_value = None
            try:
                z_value = float(positions[idx, 2]) if positions is not None else None
            except (IndexError, TypeError, ValueError):  # P-030: narrow; real bugs raise
                z_value = None
            rows_out.append(
                {
                    "neuron_id": int(idx),
                    "area": "network",
                    "layer": str(layers[idx]),
                    "cell_type": str(label),
                    "z": z_value,
                }
            )
        return rows_out

    def edge_table(self) -> list[dict[str, Any]]:
        """Return realized edge metadata rows for connectivity inspection.

        Reports actual realized edges from ``params['edge_list']`` (or converted
        from realized ``emitter.W`` when dense). Exposes authoritative pre/post
        neuron indices, weight, receptor_index, receptor_type (if resolvable from
        declared mechanism/specs, else None), tau_ms, and delay_steps.
        Includes pre/post neuron identifiers and area/layer/cell_type metadata
        consistent with :meth:`neuron_table`.
        """
        adex_family = (
            "adex"
            if self.static.get("adex") is not None
            else ("adex2comp" if self.static.get("adex2comp") is not None else None)
        )
        if adex_family is not None:
            raise NotImplementedError(
                f"Model.edge_table() is not realized for emitter family '{adex_family}': its edges live in "
                f"static['{adex_family}'] and params['edge_list'] is None"
            )
        el = self.params.get("edge_list")
        if el is None:
            emitter = self.params.get("emitter")
            if isinstance(emitter, IzhikevichParams) and emitter.W.shape[0] > 0:
                el = make_edge_list_from_dense(emitter.W)
        if el is None or el.n_edges == 0:
            return []

        # Build neuron lookup for fast join
        nt = self.neuron_table()
        neuron_lookup: dict[int, dict[str, Any]] = {row["neuron_id"]: row for row in nt}

        # Resolve receptor index -> receptor type mapping if declared
        receptor_name_map: dict[int, str] = {}
        circuit_meta = self.cfg.metadata.get("circuit")
        if isinstance(circuit_meta, dict) and "mechanisms" in circuit_meta:
            for idx, m in enumerate(circuit_meta["mechanisms"]):
                if isinstance(m, dict) and "name" in m:
                    receptor_name_map[idx] = str(m["name"])
        elif isinstance(self.static.get("connection_compile_result"), dict):
            ccr = self.static["connection_compile_result"]
            for idx, m in enumerate(ccr.get("mechanism_table", [])):
                if isinstance(m, dict) and "name" in m:
                    receptor_name_map[idx] = str(m["name"])

        # Fallback to standard receptor specs if mapping is standard 0..3
        if not receptor_name_map:
            from .emitters import standard_receptor_specs

            specs = standard_receptor_specs()
            for s in specs.values():
                receptor_name_map[int(s.receptor_index)] = s.name

        pre_arr = [int(x) for x in np.asarray(el.pre)]
        post_arr = [int(x) for x in np.asarray(el.post)]
        from .emitters import (
            resolve_edge_delay_steps,
            resolve_edge_tau_ms,
            resolve_edge_weight,
            resolve_receptor_index,
        )

        emitter = self.params.get("emitter")
        presynaptic_sign = (
            emitter.sign if emitter is not None and hasattr(emitter, "sign") else None
        )
        w_arr = [
            float(x)
            for x in np.asarray(
                resolve_edge_weight(el, el.weight.dtype, presynaptic_sign=presynaptic_sign)
            )
        ]
        rec_arr = [int(x) for x in np.asarray(resolve_receptor_index(el))]

        tau_arr = [float(x) for x in np.asarray(resolve_edge_tau_ms(el, el.weight.dtype))]
        delay_arr = [int(x) for x in np.asarray(resolve_edge_delay_steps(el))]

        rows_out: list[dict[str, Any]] = []
        for edge_id, (pre_id, post_id, w, rec_idx, tau, delay) in enumerate(
            zip(pre_arr, post_arr, w_arr, rec_arr, tau_arr, delay_arr)
        ):
            pre_n = neuron_lookup.get(pre_id, {})
            post_n = neuron_lookup.get(post_id, {})
            rec_type = receptor_name_map.get(rec_idx)

            rows_out.append(
                {
                    "edge_id": edge_id,
                    "pre": pre_id,
                    "post": post_id,
                    "weight": w,
                    "receptor_index": rec_idx,
                    "receptor_type": rec_type,
                    "tau_ms": tau,
                    "delay_steps": delay,
                    "pre_area": pre_n.get("area"),
                    "pre_layer": pre_n.get("layer"),
                    "pre_cell_type": pre_n.get("cell_type"),
                    "post_area": post_n.get("area"),
                    "post_layer": post_n.get("layer"),
                    "post_cell_type": post_n.get("cell_type"),
                }
            )
        return rows_out

    def dense_recurrent_weights(self) -> jax.Array:
        """Return a dense ``(n, n)`` recurrent matrix without persisting it on the model.

        When ``emitter.W`` is a placeholder, the matrix is built lazily from
        ``params['edge_list']`` for inspect/tune/optim compatibility. The
        returned array is not written back to ``emitter.W``.
        """
        emitter = self._require_izhikevich_emitter("dense_recurrent_weights")
        if not is_placeholder_dense_W(emitter.W, emitter.n_neurons):
            return emitter.W
        edge_list = self.params.get("edge_list")
        if edge_list is None:
            jdtype = emitter.v0.dtype
            return jnp.zeros((emitter.n_neurons, emitter.n_neurons), dtype=jdtype)
        return materialize_dense_W_from_edge_list(
            edge_list,
            emitter.n_neurons,
            dtype=emitter.v0.dtype,
            presynaptic_sign=emitter.sign,
        )

    def checkpoint(self, path: str) -> "Path":
        """Persist the expensive construct() output (emitter/edge_list/positions
        arrays + their aux fields + static + cfg.metadata) for reload via
        :meth:`restore`, avoiding a second construct() call.

        Uses direct dataclass reconstruction (not JAX treedef unflatten) --
        the same verified-safe pattern as
        ``scripts/cortical_column_localized_workflow.py::save_column``/
        ``load_column`` (see ``skills/jaxfne-neural-tensor/SKILL.md``'s
        "Construct-once / checkpoint / reload" section for the two landmines
        this specifically avoids: a differently-sized dummy treedef silently
        producing a structurally-mismatched model, and reusing a pre-construct
        ``cfg.metadata`` that construct() has since mutated in place).
        """
        from pathlib import Path
        import json as _json
        import numpy as _np

        p = Path(path)
        emitter = self._require_izhikevich_emitter("checkpoint")
        edge_list: EdgeList = self.params["edge_list"]
        positions = self.params["positions"]
        wm_np = (
            _np.asarray(edge_list.weight_magnitude)
            if edge_list.weight_magnitude is not None
            else None
        )
        npz_payload: dict[str, Any] = {
            **{
                f"emitter_{f}": _np.asarray(getattr(emitter, f))
                for f in ("a", "b", "c", "d", "drive", "sign", "W", "v0", "u0", "source_scale")
            },
            # v equation (P-054); an empty array stands for None (the standard 5 and 140).
            **{
                f"emitter_{f}": _np.asarray(getattr(emitter, f))
                if getattr(emitter, f) is not None else _np.zeros((0,))
                for f in ("v_lin", "v_const")
            },
            # delay_steps is dynamics-consuming on the edge_list backend (perturbing
            # it moves V_m by ~92 mV), and omitting it silently restored every model
            # with zero delays. Every array field of EdgeList must be persisted.
            **{
                f"edge_{f}": _np.asarray(getattr(edge_list, f))
                for f in ("pre", "post", "weight", "receptor_index", "tau_ms", "delay_steps")
            },
            "positions": _np.asarray(positions),
        }
        if edge_list.mechanism_tau_table is not None:
            npz_payload["edge_mechanism_tau_table"] = _np.asarray(
                edge_list.mechanism_tau_table
            )
        if wm_np is not None and wm_np.size:
            npz_payload["edge_weight_magnitude"] = wm_np
        if edge_list.mechanism_weight_magnitude_table is not None:
            npz_payload["edge_mechanism_weight_magnitude_table"] = _np.asarray(
                edge_list.mechanism_weight_magnitude_table
            )
        for _k in ("hdp_initial_H", "hdp_initial_w"):
            if self.params.get(_k) is not None:
                npz_payload[_k] = _np.asarray(self.params[_k])
        _placeholder_w = is_placeholder_dense_W(emitter.W, emitter.n_neurons)
        meta = {
            "schema": "model_checkpoint_v2",
            "emitter_labels": list(emitter.labels),
            "emitter_layer_labels": list(emitter.layer_labels)
            if emitter.layer_labels is not None
            else None,
            "emitter_source_calibration_status": emitter.source_calibration_status,
            "edge_source_calibration_status": edge_list.source_calibration_status,
            "topology_authoritative": "edge_list" if _placeholder_w else "emitter_W",
            "emitter_W_storage": "placeholder" if _placeholder_w else "materialized",
            "edge_tau_storage": edge_list.tau_storage,
            "edge_delay_storage": edge_list.delay_storage,
            "edge_uniform_delay_steps": int(edge_list.uniform_delay_steps),
            "edge_receptor_index_storage": edge_list.receptor_index_storage,
            "edge_mechanism_tau_table": (
                json_safe(_np.asarray(edge_list.mechanism_tau_table).tolist())
                if edge_list.mechanism_tau_table is not None
                else None
            ),
            "edge_weight_storage": edge_list.weight_storage,
            "edge_weight_magnitude": (
                json_safe(float(wm_np.item()))
                if wm_np is not None and wm_np.size == 1
                else (json_safe(wm_np.tolist()) if wm_np is not None and wm_np.size else None)
            ),
            "edge_mechanism_weight_magnitude_table": (
                json_safe(_np.asarray(edge_list.mechanism_weight_magnitude_table).tolist())
                if edge_list.mechanism_weight_magnitude_table is not None
                else None
            ),
            "static": json_safe(self.static),
            "cfg_metadata": json_safe(self.cfg.metadata),
        }
        if (
            wm_np is not None
            and wm_np.size == 1
            and wm_np.ndim > 0
            and meta["edge_weight_magnitude"] is not None
        ):
            meta["edge_weight_magnitude_shape"] = list(wm_np.shape)
        if self.params.get("column_height_mm") is not None:
            meta["column_height_mm"] = json_safe(float(self.params["column_height_mm"]))
        meta_json = _json.dumps(meta, indent=2, allow_nan=False)
        _np.savez(p.with_suffix(".npz"), **npz_payload)
        p.with_suffix(".json").write_text(meta_json)
        return p

    @classmethod
    def restore(cls, path: str, cfg: Configuration) -> "Model":
        """Inverse of :meth:`checkpoint`.

        ``cfg`` must be a fresh, cheap (no ``construct()`` call) ``Configuration``
        built with the same kwargs used to build the checkpointed model. The
        caller's ``cfg`` is not mutated; the restored model receives a copy
        created via ``dataclasses.replace(cfg, metadata=...)`` carrying the
        saved post-construct metadata (construct() mutates metadata; the
        checkpoint captured that mutated state, not the pre-construct
        declaration).
        """
        import dataclasses
        import json as _json
        import numpy as _np
        from pathlib import Path

        p = Path(path)
        meta = _json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
        if meta["schema"] not in _CHECKPOINT_SCHEMAS:
            raise ValueError(
                f"Unknown checkpoint schema: {meta['schema']!r} "
                f"(supported: {sorted(_CHECKPOINT_SCHEMAS)})"
            )
        with _np.load(p.with_suffix(".npz")) as z:
            def _restore_compact_table(key: str):
                if key in z.files:
                    return jnp.array(z[key])
                if meta.get(key) is not None:
                    arr = jnp.asarray(meta[key])
                    shape = meta.get(f"{key}_shape")
                    if shape is not None:
                        arr = arr.reshape(tuple(int(d) for d in shape))
                    return arr
                return None

            emitter = IzhikevichParams(
                a=jnp.array(z["emitter_a"]),
                b=jnp.array(z["emitter_b"]),
                c=jnp.array(z["emitter_c"]),
                d=jnp.array(z["emitter_d"]),
                drive=jnp.array(z["emitter_drive"]),
                sign=jnp.array(z["emitter_sign"]),
                W=jnp.array(z["emitter_W"]),
                v0=jnp.array(z["emitter_v0"]),
                u0=jnp.array(z["emitter_u0"]),
                source_scale=jnp.array(z["emitter_source_scale"]),
                labels=tuple(meta["emitter_labels"]),
                layer_labels=tuple(meta["emitter_layer_labels"])
                if meta["emitter_layer_labels"] is not None
                else None,
                source_calibration_status=meta["emitter_source_calibration_status"],
                # A checkpoint written before P-054 has no v keys: it restores its own
                # (standard-equation) realization.
                **{
                    f: jnp.array(z[f"emitter_{f}"])
                    for f in ("v_lin", "v_const")
                    if f"emitter_{f}" in z.files and z[f"emitter_{f}"].size
                },
            )
            edge_list = EdgeList(
                pre=jnp.array(z["edge_pre"]),
                post=jnp.array(z["edge_post"]),
                weight=jnp.array(z["edge_weight"]),
                receptor_index=jnp.array(z["edge_receptor_index"]),
                tau_ms=jnp.array(z["edge_tau_ms"]),
                delay_steps=_restored_delay_steps(z),
                source_calibration_status=meta["edge_source_calibration_status"],
                tau_storage=meta.get("edge_tau_storage", "per_edge"),
                delay_storage=meta.get("edge_delay_storage", "per_edge"),
                uniform_delay_steps=int(meta.get("edge_uniform_delay_steps", 0)),
                receptor_index_storage=meta.get("edge_receptor_index_storage", "per_edge_int32"),
                mechanism_tau_table=_restore_compact_table("edge_mechanism_tau_table"),
                weight_storage=meta.get("edge_weight_storage", "per_edge"),
                weight_magnitude=_restore_compact_table("edge_weight_magnitude"),
                mechanism_weight_magnitude_table=_restore_compact_table(
                    "edge_mechanism_weight_magnitude_table"
                ),
            )
            positions = jnp.array(z["positions"])
            params = {"emitter": emitter, "positions": positions, "edge_list": edge_list}
            for _k in ("hdp_initial_H", "hdp_initial_w"):
                if _k in z.files:
                    params[_k] = jnp.array(z[_k])
        if meta.get("column_height_mm") is not None:
            params["column_height_mm"] = float(meta["column_height_mm"])
        restored_cfg = dataclasses.replace(cfg, metadata=meta["cfg_metadata"])
        return cls(cfg=restored_cfg, params=params, static=meta["static"])

    def compile_connections(self, *, seed: int = 0, **kwargs: Any):
        """Compile this model's declared connection rules into sparse edges.

        Thin wrapper over :func:`jaxfne.compile_connection_rules`: resolves the
        rule selectors against this model's :meth:`neuron_table` and the
        ``metadata["circuit"]`` declarations. Declaration-only inputs in →
        finite sparse edge arrays out; no simulation numerics change.
        """
        from .connectivity import compile_connection_rules

        adex_family = (
            "adex"
            if self.static.get("adex") is not None
            else ("adex2comp" if self.static.get("adex2comp") is not None else None)
        )
        if adex_family is not None:
            raise NotImplementedError(
                f"Model.compile_connections() is not realized for emitter family '{adex_family}': the route "
                f"compiles its edges once with connectivity(edge_seed=), read them from static['{adex_family}']"
            )
        circuit = dict(self.cfg.metadata.get("circuit", {}))
        return compile_connection_rules(
            self.neuron_table(),
            circuit.get("connections") or [],
            circuit.get("mechanisms", []),
            seed=seed,
            **kwargs,
        )

    def select(
        self,
        *,
        area: Optional[Any] = None,
        area_id: Optional[Any] = None,
        layer: Optional[Any] = None,
        cell_type: Optional[Any] = None,
        ids: Optional[Sequence[int]] = None,
        allow_empty: bool = False,
    ) -> jax.Array:
        """Resolve semantic selectors to neuron row indices (does not mutate).

        Thin, non-mutating wrapper around :class:`SelectorSpec` over this model's
        :meth:`neuron_table`. Returns an int32 JAX array of row positions suitable
        for indexing the trailing (neuron) axis of V_m/spikes/sources. Empty
        matches raise ``ValueError`` unless ``allow_empty=True``. A requested
        field absent from the neuron table raises ``KeyError``.
        """
        spec = SelectorSpec(
            area=area,
            area_id=area_id,
            layer=layer,
            cell_type=cell_type,
            ids=tuple(ids) if ids is not None else None,
        )
        return spec.resolve(self.neuron_table(), allow_empty=allow_empty)

    # Method bodies live in the sibling modules imported above; binding them here
    # keeps one definition per method (the forwarding wrappers added nothing).
    _simulate_arrays = _simulate_arrays_impl
    _resolve_stimulus_schedule = _resolve_stimulus_schedule_impl
    simulate = _simulate_impl
    _simulate_homeostatic_ei = _simulate_homeostatic_ei_impl
    last_homeostasis_diagnostics = _last_homeostasis_diagnostics_impl
    last_hdp_diagnostics = _last_hdp_diagnostics_impl
    simulate_condition = _simulate_condition_impl
    simulate_batch = _simulate_batch_impl
    run_trials = _run_trials_impl
    run_receipt = _adex_refused(
        "it reads params['edge_list'] and the recurrent backend, which this route does not have; "
        "Signals.metadata records the run"
    )(_run_receipt_impl)
    compute_readout = _compute_readout_impl
    probe = _probe_impl
    record = _record_impl
    evaluate = _evaluate_impl
    evaluate_report = _evaluate_report_impl
    _evaluate_group_rate_targets = _evaluate_group_rate_targets_impl
    tune = _adex_refused(
        "tune() sets Izhikevich scalar parameters (source_scale, drive_gain, synaptic_gain, gAMPA), "
        "and this route has none",
        jansen_rit_reason="tune() sets Izhikevich scalar parameters, and the Jansen-Rit columns have none",
    )(_tune_impl)
    _tune_multiparameter = _tune_multiparameter_impl
    with_emitter_parameters = _with_emitter_parameters_method_impl
    with_hdp_initial_state = _adex_refused(
        "the adex Model.simulate() route does not realize with_hdp_initial_state / hdp_initial_*",
        jansen_rit_reason="the route has no HDP state, so the initial state would never be applied",
    )(_with_hdp_initial_state_impl)
    with_recurrent_coupling = _adex_refused(
        "the route does not read static['recurrent_coupling'], so the coupling would never be applied",
        jansen_rit_reason="columns are independent and the route reads no recurrent coupling, so it would never be applied",
    )(_with_recurrent_coupling_impl)
    manifest = _adex_refused(
        "it reads params['edge_list'] and the recurrent backend, which this route does not have; "
        "Signals.metadata records the run",
        jansen_rit_reason="it reads params['edge_list'] and the recurrent backend, which this route does not have; "
        "Signals.metadata records the run",
    )(_manifest_impl)


def with_emitter_parameters(
    model: Model,
    *,
    a: "float | None" = None,
    b: "float | None" = None,
    c: "float | None" = None,
    d: "float | None" = None,
    drive_scale: "float | None" = None,
    a_per_neuron: "jax.Array | None" = None,
    b_per_neuron: "jax.Array | None" = None,
    c_per_neuron: "jax.Array | None" = None,
    d_per_neuron: "jax.Array | None" = None,
    drive_per_neuron: "jax.Array | None" = None,
) -> Model:
    """Functional wrapper for :meth:`Model.with_emitter_parameters`.

    Supports both scalar (uniform) and per-neuron (array) overrides.
    Per-neuron arrays take priority over scalars.
    Explicit None checks used; zero-valued JAX arrays handled correctly.
    """
    return model.with_emitter_parameters(
        a=a,
        b=b,
        c=c,
        d=d,
        drive_scale=drive_scale,
        a_per_neuron=a_per_neuron,
        b_per_neuron=b_per_neuron,
        c_per_neuron=c_per_neuron,
        d_per_neuron=d_per_neuron,
        drive_per_neuron=drive_per_neuron,
    )
