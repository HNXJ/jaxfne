"""Source-to-field and localized laminar projection computing proxy engines.

Docs: ``docs/reference/api/readout/fields.md`` (https://jaxfne.readthedocs.io/en/latest/reference/api/readout/fields/):
update that page when this module's public API changes.

This module implements structural simulation proxy calculations under linear_solver.
Physical amplitude claims remain uncalibrated (amplitude_claim_allowed=False).
"""

from __future__ import annotations

import math
import re
import warnings
from dataclasses import dataclass, replace
from typing import Any, Mapping, Optional, Sequence

import jax
import jax.numpy as jnp
import numpy as np

# Canonical source for these field diagnostics/validation helpers is
# diagnostics.py. They are imported (not redefined) here so that
# ``fields.proxy.<name>`` continues to resolve and the public
# ``jtfne.validate_projection_invariants`` has exactly one definition.
from ..validation import _asarray_fixed, _holds_tracer
from .diagnostics import (
    _dtype_name,
    _finite_bool,
    _finite_flag,
    _test_kernel_row_normalization,
    validate_projection_invariants,
    _make_field_solution_report,
    laminar_projection_observation_receipt,
    linear_readout_observation_receipt,
)

# Item 3 (0.5.2 ENGINE): the single source representation Q lives in
# ``fields/probes.py``; this module consumes (never redefines) it.
# Item 4: the epistemic gate lives there too; FieldOutput carries the level.
from .probes import (
    CanonicalSource,
    _unwrap_probe_input,
    _check_epistemic_fields,
    EPISTEMIC_RELATIVE_PROXY,
    EPISTEMIC_REDUCED_PHYSICAL,
    EPISTEMIC_CALIBRATED,
    EPISTEMIC_LEVELS,
    CalibrationTransform,
    AppliedCalibration,
    EpistemicRefusal,
    apply_calibration,
)


@dataclass(frozen=True)
class FieldOutput:
    """Container for laminar proxy field/readout arrays.

    source_proxy, phi_e_proxy, csd_proxy, and lfp_proxy are uncalibrated
    simulation readouts.

    ``epistemic_level`` (0.5.2 item 4) is structural: every field starts
    ``RELATIVE_PROXY`` and becomes ``REDUCED_PHYSICAL`` or ``CALIBRATED``
    only through ``fields.probes.apply_calibration`` with an explicit
    ``CalibrationTransform``. Direct construction at a non-proxy level is
    refused in ``__post_init__``. The level and calibration record ride in
    the pytree aux data (static), so jitted projections keep working.
    """

    source_proxy: jax.Array
    phi_e_proxy: jax.Array
    csd_proxy: jax.Array
    lfp_proxy: jax.Array
    kernel: jax.Array
    contact_depths: jax.Array
    diagnostics: dict[str, Any]
    epistemic_level: str = "RELATIVE_PROXY"
    calibration: Any = None

    def __post_init__(self) -> None:
        _check_epistemic_fields(type(self).__name__, self.epistemic_level, self.calibration)

    @property
    def phi_e(self) -> jax.Array:
        """Documented public function `phi_e`."""
        return self.phi_e_proxy

    @property
    def csd(self) -> jax.Array:
        """Documented public function `csd`."""
        return self.csd_proxy

    @property
    def lfp(self) -> jax.Array:
        """Documented public function `lfp`."""
        return self.lfp_proxy

    @property
    def kernel_matrix(self) -> jax.Array:
        """Alias for projection row-normalization check."""
        return self.kernel


# Register FieldOutput as a JAX pytree so the projection can run inside
# jax.jit / scan / vmap and still return its full container (arrays plus the
# diagnostics dict). Array fields are children in declaration order; the
# epistemic level and calibration record ride as static aux data (item 4),
# so jitted projections (which always produce RELATIVE_PROXY) keep working.
def _field_output_flatten(field_output: FieldOutput):
    return (
        (
            field_output.source_proxy,
            field_output.phi_e_proxy,
            field_output.csd_proxy,
            field_output.lfp_proxy,
            field_output.kernel,
            field_output.contact_depths,
            field_output.diagnostics,
        ),
        (field_output.epistemic_level, field_output.calibration),
    )


def _field_output_unflatten(aux, children):
    epistemic_level, calibration = aux
    return FieldOutput(*children, epistemic_level=epistemic_level, calibration=calibration)


jax.tree_util.register_pytree_node(
    FieldOutput,
    _field_output_flatten,
    _field_output_unflatten,
)


def _row_normalize(kernel: jax.Array, eps: float = 1e-8) -> jax.Array:
    return kernel / (jnp.sum(kernel, axis=1, keepdims=True) + eps)


def _proxy_truth_gate_fragment(
    *,
    field_solver_status: str = "linear_solver",
    physical_amplitude_calibrated: bool = False,
    source_calibration_status: str | None = None,
    claim_level: str | None = None,
) -> dict[str, Any]:
    """Common truth-gate key/value fragment repeated across this module's
    report/metadata dicts. Merge into a caller's dict via
    ``**_proxy_truth_gate_fragment(...)`` -- each caller keeps its own unique
    fields; this only centralizes the constant trio/quartet so a future
    truth-gate-default change can't silently drift between call sites.
    """
    fragment: dict[str, Any] = {
        "field_solver_status": field_solver_status,
        "physical_amplitude_calibrated": physical_amplitude_calibrated,
    }
    if source_calibration_status is not None:
        fragment["source_calibration_status"] = source_calibration_status
    if claim_level is not None:
        fragment["claim_level"] = claim_level
    return fragment


def _spectrolaminar_readout_metadata() -> dict[str, Any]:
    """Metadata dict for :func:`spectrolaminar_readout`, identical across its
    empty-area and populated-area branches -- factored to a single definition.
    """
    return {
        "readout_kind": "spectrolaminar_profile",
        "score_computed": False,
        "input_signal": "source_proxy_or_lfp_proxy",
        **_proxy_truth_gate_fragment(),
        "units_or_status": "proxy_units",
        "bands": {
            "alpha_beta": [8.0, 25.0],
            "gamma": [40.0, 150.0],
        },
    }


def _resolve_proxy_dtype(dtype: str, *, name: str):
    """Working dtype for a proxy observation operator.

    Same contract as :func:`project_laminar_sources`: ``"float32"`` computes
    in float32; ``"float64"`` computes in float64 but requires the caller to
    have enabled x64 first, else it is refused by name rather than silently
    downgraded. Anything else, including ``"bfloat16"``, is refused by
    name, matching the sibling ``experimental_poisson_1d`` solver
    (``jaxfne/fields/solvers.py``), which admits only ``"float32"`` and
    ``"float64"``. The bfloat16-dynamics runtime path upcasts to
    ``"float32"`` before calling, so it never reaches this refusal.
    """
    if dtype not in ("float32", "float64"):
        raise ValueError(
            f"{name}(dtype={dtype!r}) is not realized: use 'float32' or 'float64'"
        )
    if dtype == "float64" and not bool(jax.config.read("jax_enable_x64")):
        raise ValueError(
            f"{name}(dtype='float64') requested but JAX x64 is not enabled -- call "
            'jax.config.update("jax_enable_x64", True) before creating any array '
            "in this process; refusing to silently compute in float32"
        )
    return jnp.float64 if dtype == "float64" else jnp.float32


def _infer_proxy_dtype(*arrays: jax.Array):
    """Working dtype when ``dtype`` is not given: follow the input.

    float64 input with x64 enabled computes in float64; anything else
    computes in float32. A float64 input with x64 off still reads
    float32, that is JAX's own canonicalization (``jnp.asarray`` of a
    float64 array with x64 disabled), not a second truncation, so it is
    kept, not refused.
    """
    if bool(jax.config.read("jax_enable_x64")):
        for array in arrays:
            if jnp.asarray(array).dtype == jnp.float64:
                return jnp.float64
    return jnp.float32


def project_laminar_sources(
    sources: jax.Array | CanonicalSource,
    positions: jax.Array,
    *,
    n_contacts: int = 16,
    width: float = 0.10,
    mode: str = "density_preserving",
    dtype: str | None = None,
    column_height_mm: float | None = None,
) -> FieldOutput:
    """Project source traces to laminar proxy contacts.

    Parameters
    ----------
    sources:
        Source-proxy traces with shape [T, N].
    positions:
        Emitter positions with shape [N, 3]. The third coordinate is
        laminar depth: relative in [0, 1] when ``column_height_mm`` is None,
        in mm when it is given (P-066).
    column_height_mm:
        Column height in mm. When given, depth is ``positions[:, 2] /
        column_height_mm``, so mm positions from the laminar construct map
        onto the contact span. None keeps the relative-depth reading.
    n_contacts:
        Number of laminar contacts.
    width:
        Gaussian width in relative laminar-depth units.
    mode:
        Projection mode: 'density_preserving' (default) or 'row_normalize'.
        ``'row_normalize'`` erases source density and flattens depth
        structure (each contact's weights always sum to 1 regardless of how
        attenuated the raw Gaussian is, so e.g. a contact outside the
        modeled population reads as loud as one in the densest layer); it
        is kept only for explicit opt-in / backward compatibility, matching
        the stance already documented for ``JaxleyBridge.simulate_laminar_field``
        (``docs/reference/api/model/bridges.md``).
    dtype:
        Requested dtype policy (``None`` follows the input: float64
        input with x64 enabled computes in float64, otherwise
        float32).
    """
    sources, _ = _unwrap_probe_input(sources)
    if dtype is None:
        jdtype = _infer_proxy_dtype(sources, positions)
    else:
        jdtype = _resolve_proxy_dtype(dtype, name="project_laminar_sources")
    sources = jnp.asarray(sources, dtype=jdtype)
    positions = jnp.asarray(positions, dtype=jdtype)
    if positions.ndim != 2 or int(positions.shape[1]) != 3:
        raise ValueError(
            f"positions must have shape (N, 3); got {tuple(positions.shape)}"
        )
    if sources.ndim != 2 or int(sources.shape[1]) != int(positions.shape[0]):
        raise ValueError(
            f"sources must have shape (T, N) matching positions N={int(positions.shape[0])}; "
            f"got {tuple(sources.shape)}"
        )
    if (
        isinstance(n_contacts, bool)
        or not isinstance(n_contacts, (int, np.integer))
        or int(n_contacts) < 1
    ):
        raise ValueError(f"n_contacts must be a positive integer; got {n_contacts!r}")
    n_contacts = int(n_contacts)
    if not _holds_tracer(width):
        if isinstance(width, bool):
            raise ValueError(f"width must be finite and > 0; got {width!r}")
        width_f = float(width)
        if not math.isfinite(width_f) or width_f <= 0.0:
            raise ValueError(f"width must be finite and > 0; got {width!r}")
    depth = positions[:, 2]
    if column_height_mm is not None:
        if not _holds_tracer(column_height_mm):
            if isinstance(column_height_mm, bool):
                raise ValueError(
                    f"column_height_mm must be finite and > 0; got {column_height_mm!r}"
                )
            col_h_f = float(column_height_mm)
            if not math.isfinite(col_h_f) or col_h_f <= 0.0:
                raise ValueError(
                    f"column_height_mm must be finite and > 0; got {column_height_mm!r}"
                )
            depth = depth / jnp.asarray(col_h_f, dtype=jdtype)
        else:
            depth = depth / jnp.asarray(column_height_mm, dtype=jdtype)
    contacts = jnp.linspace(0.0, 1.0, n_contacts, dtype=jdtype)
    width_value = jnp.asarray(width, dtype=jdtype)
    raw_kernel = jnp.exp(-0.5 * ((contacts[:, None] - depth[None, :]) / width_value) ** 2)

    if mode == "row_normalize":
        kernel = _row_normalize(raw_kernel)
    elif mode == "density_preserving":
        kernel = raw_kernel
    else:
        raise ValueError(
            f"Invalid projection mode: {mode!r}. Must be 'row_normalize' or 'density_preserving'."
        )

    source_proxy = jnp.matmul(sources, kernel.T, precision=jax.lax.Precision.HIGHEST)
    lfp_proxy = source_proxy
    phi_e_proxy = lfp_proxy

    # CSD proxy: spatial second-derivative tensor (see csd_tensor)
    dz = contacts[1] - contacts[0] if n_contacts > 1 else jnp.asarray(1.0, dtype=jdtype)
    csd_proxy = csd_tensor(phi_e_proxy, dz)

    if _holds_tracer(sources, positions, width, column_height_mm):
        # JAX jit output validation permits array leaves only; the diagnostics
        # dict (including observation provenance) cannot be a traced return
        # value. Under jit the arrays above are unchanged and diagnostics is
        # contractually empty, so skip the invariant/report construction
        # entirely (it is pure dict-building with no raise/warn on this path)
        # instead of computing it only to discard it below.
        return FieldOutput(
            source_proxy=source_proxy,
            phi_e_proxy=phi_e_proxy,
            csd_proxy=csd_proxy,
            lfp_proxy=lfp_proxy,
            kernel=kernel,
            contact_depths=contacts,
            diagnostics={},
        )

    diagnostics = validate_projection_invariants(
        sources=sources,
        positions=positions,
        kernel=kernel,
        source_proxy=source_proxy,
        phi_e_proxy=phi_e_proxy,
        csd_proxy=csd_proxy,
        lfp_proxy=lfp_proxy,
        mode=mode,
    )

    field_solution_report = _make_field_solution_report(
        field_solver_status="linear_solver",
        operator_type="linear_projection",
        solver_name="laminar_proxy",
        boundary_condition="mean_zero_neumann",
        gauge="mean_zero",
        csd_sign_convention="positive_equals_extracellular_source",
        current_density_layout="not_applicable",
        solver_residual_l2_relative=None,
        n_iterations=None,
        converged=None,
        finite_phi_e=_finite_flag(phi_e_proxy),
        finite_J_e=False,
        finite_CSD=_finite_flag(csd_proxy),
        field_claim_level="proxy_readout",
        physical_amplitude_calibrated=False,
        representation="relative",
        validation_status="computational",
        calibration_transform="explicit_boundary_transform",
        normalization_mode=mode,
        source_projection_mode="proxy_no_field_solve",
        source_current_conservation_status="not_applicable_proxy_mode",
        source_conservation_tested=False,
        source_conservation_claim_allowed=False,
    )

    diagnostics.update(field_solution_report)
    diagnostics.update(
        {
            "field_solver": "linear_solver",
            "source_projection_status": f"laminar_{mode}_projection",
            "source_calibration_status": "uncalibrated_izhikevich_native_current",
            "source_decomposition": "proxy_reduced_emitter",
            "observation": laminar_projection_observation_receipt(
                n_sources=int(sources.shape[1]),
                n_contacts=int(n_contacts),
                width=float(width),
                normalization_mode=str(mode),
                contact_z_min=float(contacts[0]),
                contact_z_max=float(contacts[-1]),
            ),
        }
    )

    return FieldOutput(
        source_proxy=source_proxy,
        phi_e_proxy=phi_e_proxy,
        csd_proxy=csd_proxy,
        lfp_proxy=lfp_proxy,
        kernel=kernel,
        contact_depths=contacts,
        diagnostics=diagnostics,
    )


def project_sources_to_laminar_field(
    sources: jax.Array | CanonicalSource,
    positions: jax.Array,
    n_contacts: int = 16,
    *,
    mode: str = "density_preserving",
    dtype: str | None = None,
    column_height_mm: float | None = None,
) -> FieldOutput:
    """Project sources onto ``n_contacts`` laminar contacts (proxy field).

    Convenience wrapper over :func:`project_laminar_sources`: maps ``sources`` at
    ``positions`` to a :class:`FieldOutput` via the Gaussian-leadfield laminar
    proxy. This is not a PDE/volume-conductor solve
    (``field_solver_status = "linear_solver"``); outputs are relative-unit
    proxies. Pass ``column_height_mm`` when ``positions`` carry mm z (P-066).
    """
    return project_laminar_sources(
        sources,
        positions,
        n_contacts=n_contacts,
        mode=mode,
        dtype=dtype,
        column_height_mm=column_height_mm,
    )


def project_model_sources(
    model: Any,
    sources: jax.Array | CanonicalSource,
    *,
    positions: jax.Array | None = None,
    n_contacts: int = 16,
    width: float = 0.10,
    mode: str = "density_preserving",
    dtype: str | None = None,
) -> FieldOutput:
    """Project sources at model-owned positions onto laminar contacts (G8).

    Model-aware wrapper over :func:`project_laminar_sources`: ``positions``
    defaults to ``model.params["positions"]`` (the constructed geometry), so
    the field projection reads the same coordinates the execution path
    realized. An explicit ``positions`` override is allowed but must carry
    the model's neuron count ``N``; a mismatch is refused naming the source.

    Adds ``positions_source`` (``"model"`` or ``"explicit"``) and
    ``positions_match_model`` to the output diagnostics on the eager path;
    under ``jax.jit`` tracers diagnostics stay empty per the delegate's
    contract.
    """
    try:
        model_positions = model.params["positions"]
    except (AttributeError, KeyError, TypeError):
        raise ValueError(
            "project_model_sources needs model.params['positions']; "
            f"got {type(model).__name__} without it"
        ) from None
    model_n = int(jnp.shape(model_positions)[0])
    sources_unwrapped, _ = _unwrap_probe_input(sources)
    sources_shape = tuple(int(d) for d in jnp.shape(jnp.asarray(sources_unwrapped)))
    if len(sources_shape) != 2:
        raise ValueError(
            f"sources must have shape (T, N); got {sources_shape}"
        )
    sources_n = sources_shape[1]
    if sources_n != model_n:
        raise ValueError(
            f"sources carry N = {sources_n} but model.params['positions'] "
            f"carries N = {model_n}; refusing model-unmatched projection"
        )
    if positions is None:
        use_positions = model_positions
        positions_source = "model"
    else:
        use_positions = positions
        positions_source = "explicit"
        explicit_n = int(jnp.shape(jnp.asarray(use_positions))[0])
        if explicit_n != model_n:
            raise ValueError(
                f"explicit positions carry N = {explicit_n} but model carries "
                f"N = {model_n}; refusing model-unmatched projection"
            )
    use_arr = jnp.asarray(use_positions)
    if use_arr.ndim != 2 or int(use_arr.shape[1]) != 3:
        raise ValueError(
            f"positions must have shape (N, 3); got {tuple(use_arr.shape)}"
        )
    column_height_mm = model.params.get("column_height_mm")
    out = project_laminar_sources(
        sources,
        use_positions,
        n_contacts=n_contacts,
        width=width,
        mode=mode,
        dtype=dtype,
        column_height_mm=column_height_mm,
    )
    if _holds_tracer(sources_unwrapped, use_positions, width, column_height_mm):
        return out
    diagnostics = dict(out.diagnostics)
    diagnostics["positions_source"] = positions_source
    if positions_source == "model":
        diagnostics["positions_match_model"] = True
    else:
        diagnostics["positions_match_model"] = bool(
            np.array_equal(np.asarray(use_positions), np.asarray(model_positions))
        )
    return replace(out, diagnostics=diagnostics)


def validate_source_field_status(
    field_output: FieldOutput | None = None,
    cfg_metadata: Mapping[str, Any] | None = None,
    *,
    requested_modes: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Return truth-preserving status for source-field readouts.

    This configured workflow operates as an uncalibrated computational scaffold.
    """
    metadata = dict(cfg_metadata or {})
    diagnostics = dict(field_output.diagnostics) if field_output is not None else {}
    warnings = list(diagnostics.get("warnings", []))
    requested_modes = tuple(requested_modes or ())
    proxy_modes_requested = [mode for mode in requested_modes if mode in {"CSD", "LFP", "phi_e"}]
    if proxy_modes_requested:
        warnings.append("proxy_readout_modes_requested:" + ",".join(proxy_modes_requested))
    if "J_e" in requested_modes:
        warnings.append("J_e_not_computed_without_real_field_solver")

    source_projection_mode = metadata.get(
        "source_projection_mode", diagnostics.get("source_projection_mode", "proxy_no_field_solve")
    )
    source_decomposition = metadata.get(
        "source_decomposition", diagnostics.get("source_decomposition", "proxy_reduced_emitter")
    )
    source_calibration_status = metadata.get(
        "source_calibration_status",
        diagnostics.get("source_calibration_status", "uncalibrated_izhikevich_native_current"),
    )
    field_solver_status = metadata.get(
        "field_solver_status", diagnostics.get("field_solver_status", "linear_solver")
    )

    source_status = str(source_calibration_status).lower()
    field_status = str(field_solver_status).lower()
    projection_status = str(source_projection_mode).lower()
    is_proxy = "proxy" in field_status or "no_pde" in field_status or "proxy" in projection_status
    status_tokens = [tok for tok in re.split(r"[^a-z0-9]+", source_status) if tok]
    is_calibrated = "uncalibrated" not in status_tokens and any(
        tok == "calibrated" and (i == 0 or status_tokens[i - 1] not in {"not", "non", "un"})
        for i, tok in enumerate(status_tokens)
    )
    physical_amplitude_calibrated = False
    field_claim_level = "proxy_readout"
    if "uncalibrated" in source_status:
        warnings.append("uncalibrated_reduced_emitter_source")
    if is_proxy:
        warnings.append("linear_solver_not_physical_field_solution")

    finite_flags = {
        "finite_source_proxy": diagnostics.get("finite_source_proxy"),
        "finite_phi_e_proxy": diagnostics.get("finite_phi_e_proxy"),
        "finite_csd_proxy": diagnostics.get("finite_csd_proxy"),
        "finite_lfp_proxy": diagnostics.get("finite_lfp_proxy"),
    }
    return {
        "operator_type": metadata.get(
            "operator_type", diagnostics.get("operator_type", "linear_projection")
        ),
        "representation": metadata.get(
            "representation", diagnostics.get("representation", "relative")
        ),
        "normalization_mode": metadata.get(
            "normalization_mode", diagnostics.get("normalization_mode", "density_preserving")
        ),
        "calibration_transform": metadata.get(
            "calibration_transform",
            diagnostics.get("calibration_transform", "explicit_boundary_transform"),
        ),
        "source_projection_mode": source_projection_mode,
        "source_decomposition": source_decomposition,
        "source_calibration_status": source_calibration_status,
        "boundary_condition": metadata.get("boundary_condition", "mean_zero_neumann"),
        "gauge": metadata.get("gauge", "mean_zero"),
        "csd_sign_convention": metadata.get(
            "csd_sign_convention", "positive_equals_extracellular_source"
        ),
        "field_solver_status": field_solver_status,
        "field_claim_level": field_claim_level,
        "physical_amplitude_calibrated": physical_amplitude_calibrated,
        "is_proxy": bool(is_proxy),
        "is_calibrated": bool(is_calibrated),
        "validation_status": "proxy_status_report_only",
        "finite_flags": finite_flags,
        "warnings": sorted(set(str(w) for w in warnings)),
    }


def compute_conservation_proxy_diagnostics(
    *,
    source: jax.Array | None = None,
    phi_e: jax.Array | None = None,
    csd: jax.Array | None = None,
    lfp: jax.Array | None = None,
    field_solution: FieldOutput | None = None,
    source_calibration_status: str = "uncalibrated_izhikevich_native_current",
    field_solver_status: str = "linear_solver",
    field_claim_level: str = "proxy_readout",
) -> dict[str, Any]:
    """Compute conservation-inspired proxy diagnostics over existing source/field arrays.

    Non-finite entries in a caller-supplied array (``source``, ``phi_e``,
    ``csd``, ``lfp``, or any proxy of ``field_solution``) are invalid input
    and raise :class:`ValueError` naming the argument. ``None`` is returned
    for a diagnostic only when that diagnostic is legitimately undefined
    (missing input, or a reduction that is undefined on the coerced finite
    data); it never masks a non-finite input.
    """

    def _safe_float(v: Any) -> float:
        f = float(v)
        if not (f == f) or abs(f) == float("inf"):
            raise ValueError(f"non-finite diagnostic value: {f}")
        return f

    def _norm_l2(arr: np.ndarray) -> float | None:
        try:
            return _safe_float(np.sqrt(np.mean(arr**2)))
        except (ArithmeticError, ValueError):
            return None

    def _abs_mean(arr: np.ndarray) -> float | None:
        try:
            return _safe_float(np.mean(np.abs(arr)))
        except (ArithmeticError, ValueError):
            return None

    _src = source
    _phi = phi_e
    _csd = csd
    _lfp = lfp

    if field_solution is not None:
        if _src is None:
            _src = field_solution.source_proxy
        if _phi is None:
            _phi = field_solution.phi_e_proxy
        if _csd is None:
            _csd = field_solution.csd_proxy
        if _lfp is None:
            _lfp = field_solution.lfp_proxy

    def _coerce(arr: Any, *, name: str) -> np.ndarray | None:
        if arr is None:
            return None
        a = np.asarray(arr)
        if not bool(np.all(np.isfinite(a))):
            raise ValueError(
                f"compute_conservation_proxy_diagnostics got a non-finite {name!r} "
                "array; non-finite inputs are invalid (diagnostics never mask them)"
            )
        return a

    _src = _coerce(_src, name="source")
    _phi = _coerce(_phi, name="phi_e")
    _csd = _coerce(_csd, name="csd")
    _lfp = _coerce(_lfp, name="lfp")

    source_norm_l1: float | None = _abs_mean(_src) if _src is not None else None
    source_norm_l2: float | None = _norm_l2(_src) if _src is not None else None
    source_abs_mean: float | None = _abs_mean(_src) if _src is not None else None

    source_conservation_proxy_residual: float | None = None
    if _src is not None:
        try:
            spatial_mean = np.mean(_src, axis=-1)
            source_conservation_proxy_residual = _safe_float(np.mean(np.abs(spatial_mean)))
        except (ArithmeticError, ValueError):
            source_conservation_proxy_residual = None

    phi_abs_mean: float | None = _abs_mean(_phi) if _phi is not None else None

    phi_gradient_proxy_norm2: float | None = None
    if _phi is not None and _phi.ndim >= 2 and _phi.shape[1] > 1:
        try:
            grad = np.gradient(_phi, axis=1)
            phi_gradient_proxy_norm2 = _safe_float(np.mean(grad**2))
        except (ArithmeticError, ValueError):
            phi_gradient_proxy_norm2 = None

    csd_abs_mean: float | None = _abs_mean(_csd) if _csd is not None else None
    csd_norm_l2: float | None = _norm_l2(_csd) if _csd is not None else None

    lfp_abs_mean: float | None = _abs_mean(_lfp) if _lfp is not None else None
    lfp_norm_l2: float | None = _norm_l2(_lfp) if _lfp is not None else None

    field_energy_like_proxy: float | None = phi_gradient_proxy_norm2

    return {
        "diagnostic_status": "proxy",
        "diagnostic_version": "v0.2.27",
        "claim_level": "computational_scaffold",
        "field_solver_status": str(field_solver_status),
        "field_claim_level": str(field_claim_level),
        "source_calibration_status": str(source_calibration_status),
        "physical_amplitude_calibrated": False,
        "biological_metabolism_claim_allowed": False,
        "source_norm_l1": source_norm_l1,
        "source_norm_l2": source_norm_l2,
        "source_abs_mean": source_abs_mean,
        "source_conservation_proxy_residual": source_conservation_proxy_residual,
        "phi_abs_mean": phi_abs_mean,
        "phi_gradient_proxy_norm2": phi_gradient_proxy_norm2,
        "csd_abs_mean": csd_abs_mean,
        "csd_norm_l2": csd_norm_l2,
        "lfp_abs_mean": lfp_abs_mean,
        "lfp_norm_l2": lfp_norm_l2,
        "field_energy_like_proxy": field_energy_like_proxy,
        "j_dot_e_proxy": None,
        "poynting_flux_proxy": None,
        "stress_energy_tensor_status": "not_implemented",
        "poisson_solver_status": "not_implemented",
        "maxwell_solver_status": "not_implemented",
        "notes": [
            "proxy diagnostics only — no physical amplitude claim",
            "EMM-proxy uses normalized signaling-energy units",
            "field_solver_status=linear_solver",
            "Maxwell/Poynting/stress-energy quantities are unavailable in laminar proxy mode",
            "j_dot_e_proxy is None: J_e not computed in linear_solver mode",
            "source_conservation_proxy_residual is a proxy conservation summary",
        ],
    }


def probe_laminar_modes(
    field_output: FieldOutput,
    modes: Sequence[str] = ("source", "phi_e", "CSD", "LFP"),
) -> dict[str, Any]:
    """Extract requested proxy readouts from a :class:`FieldOutput`.

    ``modes`` selects among the available laminar proxies (``"source"``,
    ``"phi_e"``, ``"CSD"``, ``"LFP"``, ``"J_e"``); returns a dict mapping each to
    its ``*_proxy`` array. Default extracts the full proxy set. All returned
    arrays are proxy readouts (``field_solver_status = "linear_solver"``), not
    physical signals.
    """
    out: dict[str, Any] = {}
    if "source" in modes or "sources" in modes:
        out["source_proxy"] = field_output.source_proxy
    if "phi_e" in modes:
        out["phi_e_proxy"] = field_output.phi_e_proxy
    if "CSD" in modes:
        out["CSD"] = field_output.csd_proxy
        out["csd_proxy"] = field_output.csd_proxy
    if "LFP" in modes:
        out["LFP"] = field_output.lfp_proxy
        out["lfp_proxy"] = field_output.lfp_proxy
    if "J_e" in modes:
        out["J_e_status"] = "not_computed_without_real_field_solver"
    if any(mode in {"source", "sources", "phi_e", "CSD", "LFP", "J_e"} for mode in modes):
        out["readout_metadata"] = validate_source_field_status(field_output, requested_modes=modes)
    return out


def make_laminar_connectivity(
    neurons_df: Any,
    positions_m: jax.Array,
    control_params: Mapping[str, float] | None = None,
    seed: int = 0,
    local_decay_m: float = 0.001,
    p_local_e: float = 0.18,
    p_local_i: float = 0.30,
    p_feedforward: float = 0.060,
    p_feedback: float = 0.055,
    w_e_range: tuple[float, float] = (0.012, 0.055),
    w_i_range: tuple[float, float] = (-0.145, -0.055),
    w_ff_range: tuple[float, float] = (0.007, 0.030),
    w_fb_range: tuple[float, float] = (0.006, 0.026),
) -> dict[str, Any]:
    """Documented public function `make_laminar_connectivity`."""
    if control_params is None:
        control_params = {
            "local_exc_gain": 1.0,
            "local_inh_gain": 1.0,
            "feedforward_gain": 1.0,
            "feedback_gain": 1.0,
        }

    n = len(neurons_df)
    area = np.array(neurons_df.get("area", [""] * n))
    layer = np.array(neurons_df.get("layer", [""] * n))
    cell_type = np.array(neurons_df.get("cell_type", [""] * n))

    W_local_exc = np.zeros((n, n), dtype=np.float32)
    W_local_inh = np.zeros((n, n), dtype=np.float32)
    W_ff = np.zeros((n, n), dtype=np.float32)
    W_fb = np.zeros((n, n), dtype=np.float32)

    if (
        isinstance(local_decay_m, (bool, np.bool_))
        or not math.isfinite(float(local_decay_m))
        or float(local_decay_m) <= 0.0
    ):
        raise ValueError(f"local_decay_m must be finite and > 0; got {local_decay_m!r}")

    rng = np.random.default_rng(seed)
    area_order = sorted(set(area[area != ""]))
    area_rank = {a: i for i, a in enumerate(area_order)}

    pos_np = np.asarray(positions_m)
    dxy = np.linalg.norm(pos_np[:, None, :2] - pos_np[None, :, :2], axis=-1)
    local_gain = np.exp(-((dxy / local_decay_m) ** 2))

    same_area = area[:, None] == area[None, :]
    has_area = area != ""
    both_have_area = has_area[:, None] & has_area[None, :]
    no_self = ~np.eye(n, dtype=bool)

    # 1. Local Exc
    draw_p_local_e = rng.random((n, n))
    draw_w_e = rng.uniform(*w_e_range, size=(n, n))
    mask_local_e = same_area & (cell_type[None, :] == "E") & no_self & (draw_p_local_e < p_local_e)
    W_local_exc = np.where(mask_local_e, draw_w_e * local_gain, 0.0).astype(np.float32)

    # 2. Local Inh
    draw_p_local_i = rng.random((n, n))
    draw_w_i = rng.uniform(*w_i_range, size=(n, n))
    mask_local_i = same_area & (cell_type[None, :] != "E") & no_self & (draw_p_local_i < p_local_i)
    W_local_inh = np.where(mask_local_i, draw_w_i * (0.65 + 0.35 * local_gain), 0.0).astype(
        np.float32
    )

    # 3. Feedforward and Feedback (delta area rank)
    ranks = np.array([area_rank.get(a, 0) for a in area])
    delta = ranks[:, None] - ranks[None, :]

    # FF: delta == 1 and layer[pre] in ("L2", "L3") and layer[post] == "L4"
    pre_ff_layer = np.isin(layer, ["L2", "L3"])
    post_ff_layer = layer == "L4"
    mask_ff_geom = (
        both_have_area
        & (~same_area)
        & no_self
        & (delta == 1)
        & (cell_type[None, :] == "E")
        & pre_ff_layer[None, :]
        & post_ff_layer[:, None]
    )
    draw_p_ff = rng.random((n, n))
    draw_w_ff = rng.uniform(*w_ff_range, size=(n, n))
    mask_ff = mask_ff_geom & (draw_p_ff < p_feedforward)
    W_ff = np.where(mask_ff, draw_w_ff, 0.0).astype(np.float32)

    # FB: delta == -1 and layer[pre] in ("L2", "L3", "L6") and layer[post] in ("L5", "L6")
    pre_fb_layer = np.isin(layer, ["L2", "L3", "L6"])
    post_fb_layer = np.isin(layer, ["L5", "L6"])
    mask_fb_geom = (
        both_have_area
        & (~same_area)
        & no_self
        & (delta == -1)
        & (cell_type[None, :] == "E")
        & pre_fb_layer[None, :]
        & post_fb_layer[:, None]
    )
    draw_p_fb = rng.random((n, n))
    draw_w_fb = rng.uniform(*w_fb_range, size=(n, n))
    mask_fb = mask_fb_geom & (draw_p_fb < p_feedback)
    W_fb = np.where(mask_fb, draw_w_fb, 0.0).astype(np.float32)

    W = (
        control_params.get("local_exc_gain", 1.0) * W_local_exc
        + control_params.get("local_inh_gain", 1.0) * W_local_inh
        + control_params.get("feedforward_gain", 1.0) * W_ff
        + control_params.get("feedback_gain", 1.0) * W_fb
    )

    E_mask = cell_type == "E"
    I_mask = ~E_mask

    audit = {
        "total_neurons": n,
        "excitatory_neurons": int(np.sum(E_mask)),
        "inhibitory_neurons": int(np.sum(I_mask)),
        "nonzero_edges": int(np.count_nonzero(W)),
        "sum_abs_weight": float(np.sum(np.abs(W))),
        "control_gains": dict(control_params),
    }

    return {
        "W": jnp.asarray(W),
        "E_mask": jnp.asarray(E_mask),
        "I_mask": jnp.asarray(I_mask),
        "audit": audit,
    }


def exponential_synaptic_trace(
    spikes: jax.Array,
    tau_ms: float,
    dt_ms: float,
) -> jax.Array:
    """Documented public function `exponential_synaptic_trace`."""
    if not _holds_tracer(tau_ms):
        if isinstance(tau_ms, bool) or not math.isfinite(float(tau_ms)) or float(tau_ms) <= 0.0:
            raise ValueError(f"tau_ms must be finite and > 0; got {tau_ms!r}")
    if not _holds_tracer(dt_ms):
        if isinstance(dt_ms, bool) or not math.isfinite(float(dt_ms)) or float(dt_ms) < 0.0:
            raise ValueError(f"dt_ms must be finite and >= 0; got {dt_ms!r}")
    jdtype = _infer_proxy_dtype(spikes)
    alpha = jnp.exp(-jnp.asarray(dt_ms, dtype=jdtype) / jnp.asarray(tau_ms, dtype=jdtype))
    spikes_arr = jnp.asarray(spikes, dtype=jdtype)

    def body_fun(carry, step_spikes):
        """Documented public function `body_fun`."""
        next_carry = alpha * carry + step_spikes
        return next_carry, next_carry

    if spikes_arr.ndim == 1:
        init_carry = jnp.zeros((), dtype=jdtype)
    else:
        T, N = spikes_arr.shape  # 2D only: other ranks are refused by the unpack
        init_carry = jnp.zeros(N, dtype=jdtype)
    _, trace = jax.lax.scan(body_fun, init_carry, spikes_arr)
    return trace


def synaptic_current(
    spikes: jax.Array,
    W: jax.Array,
    tau_ms: float,
    dt_ms: float,
) -> jax.Array:
    """Documented public function `synaptic_current`."""
    jdtype = _infer_proxy_dtype(spikes, W)
    trace = jnp.asarray(exponential_synaptic_trace(spikes, tau_ms, dt_ms), dtype=jdtype)
    return jnp.dot(trace, jnp.asarray(W, dtype=jdtype).T, precision=jax.lax.Precision.HIGHEST)


def filtered_spike_source(
    spikes: jax.Array,
    neurons: Mapping[str, Any],
    tau_ms: float = 5.0,
    dt_ms: float = 0.1,
    cell_signs: Mapping[str, int] | None = None,
) -> tuple[jax.Array, dict[str, Any]]:
    """Documented public function `filtered_spike_source`.

    ``cell_signs`` defaults to the signs of the emitter tables (Izhikevich ``sign``; the AdEx
    types E +1, PV, SOM, and VIP -1). A cell type without a sign is refused.
    """
    if cell_signs is None:
        from ..emitters import IZHIKEVICH_CELL_TYPE_DEFAULTS

        cell_signs = {ct: int(p["sign"]) for ct, p in IZHIKEVICH_CELL_TYPE_DEFAULTS.items()}
        cell_signs["SOM"] = -1

    spikes_arr = jnp.asarray(spikes)
    if spikes_arr.ndim != 2:
        raise ValueError(
            f"filtered_spike_source: spikes must be 2D [T, N], got shape {spikes_arr.shape}"
        )
    cell_types = list(neurons.get("cell_type", ["E"] * int(spikes_arr.shape[1])))
    if len(cell_types) != int(spikes_arr.shape[1]):
        raise ValueError(
            f"filtered_spike_source: cell_type length {len(cell_types)} does not match "
            f"spikes width {int(spikes_arr.shape[1])}"
        )
    unsigned = sorted({str(ct) for ct in cell_types if ct not in cell_signs})
    if unsigned:
        raise ValueError(f"filtered_spike_source: cell types {unsigned} have no sign; "
                         f"pass cell_signs= with a sign for each (known: {sorted(cell_signs)})")
    jdtype = _infer_proxy_dtype(spikes_arr)
    trace = exponential_synaptic_trace(spikes_arr, tau_ms, dt_ms)

    signs = jnp.array([cell_signs[ct] for ct in cell_types], dtype=jdtype)
    source = trace * signs[None, :]

    metadata = {
        "source_mode": "dynamics_derived_filtered_spike_source",
        "source_mode_class": "specialized",
        "operator_type": "direct_readout",
        "representation": "relative",
        "calibration_transform": "explicit_boundary_transform",
        "dynamics_derived": True,
        "spectrolaminar_profile_injected": False,
        "default_evidence_path": True,
        **_proxy_truth_gate_fragment(
            source_calibration_status="uncalibrated_spike_only_toy_scale_a"
        ),
        "tau_ms": float(tau_ms),
        "n_neurons": int(spikes_arr.shape[1]),
        "n_steps": int(spikes_arr.shape[0]),
        "dt_ms": float(dt_ms),
    }

    return jnp.asarray(source, dtype=jdtype), metadata


def teaching_control_spectrolaminar_resonance_source(
    neurons: Mapping[str, Any],
    n_steps: int,
    dt_ms: float = 0.1,
    control_params: Mapping[str, float] | None = None,
) -> tuple[jax.Array, dict[str, Any]]:
    """Generate oscillatory teaching/control source with layer specificity.

    This source directly injects hard-coded spectrolaminar profiles and is EXCLUDED from default evidence path.
    """
    if control_params is None:
        control_params = {
            "alpha_beta_gain": 1.0,
            "gamma_gain": 1.0,
            "resonance_scale": 1.0,
        }

    n = len(neurons.get("area", []))
    if n == 0:
        return (
            jnp.zeros((n_steps, 1), dtype=jnp.float32),
            {
                "source_mode": "teaching_control_resonance_source",
                "source_mode_class": "experimental",
                "operator_type": "direct_readout",
                "representation": "relative",
                "calibration_transform": "explicit_boundary_transform",
                "dynamics_derived": False,
                "spectrolaminar_profile_injected": True,
                "default_evidence_path": False,
                "n_steps": int(n_steps),
                "warning": "empty neuron population",
            },
        )

    layers = np.array(neurons.get("layer", ["L4"] * n))

    t = np.arange(n_steps) * dt_ms / 1000.0

    alpha_beta_freq = 15.0
    gamma_freq = 90.0

    in_l123 = np.isin(layers, ["L1", "L2", "L3"])
    in_l4 = layers == "L4"

    alpha_beta_amp = np.where(in_l123, 0.5, np.where(in_l4, 0.3, 0.6))
    gamma_amp = np.where(in_l123, 0.8, 0.2)

    sin_alpha_beta = np.sin(2.0 * np.pi * alpha_beta_freq * t)
    sin_gamma = np.sin(2.0 * np.pi * gamma_freq * t)

    alpha_beta_sig = sin_alpha_beta[:, None] * alpha_beta_amp[None, :]
    gamma_sig = sin_gamma[:, None] * gamma_amp[None, :]

    resonance = (
        control_params.get("alpha_beta_gain", 1.0) * alpha_beta_sig
        + control_params.get("gamma_gain", 1.0) * gamma_sig
    ) * control_params.get("resonance_scale", 1.0)
    resonance = resonance.astype(np.float32)

    metadata = {
        "source_mode": "teaching_control_resonance_source",
        "source_mode_class": "experimental",
        "operator_type": "direct_readout",
        "representation": "relative",
        "calibration_transform": "explicit_boundary_transform",
        "dynamics_derived": False,
        "spectrolaminar_profile_injected": True,
        "default_evidence_path": False,
        "teaching_control_source": True,
        **_proxy_truth_gate_fragment(
            source_calibration_status="toy_scale_a_per_native_not_empirical"
        ),
        "alpha_beta_freq_hz": float(alpha_beta_freq),
        "gamma_freq_hz": float(gamma_freq),
        "n_neurons": int(n),
        "n_steps": int(n_steps),
        "dt_ms": float(dt_ms),
        "warning": (
            "This source directly injects hard-coded spectrolaminar profiles. "
            "Use for teaching/control/visualization only. "
            "Not for evidence path or default objectives."
        ),
    }

    return jnp.asarray(resonance, dtype=jnp.float32), metadata


def spectrolaminar_psd(
    signal_arr: jax.Array,
    dt_ms: float = 0.1,
    n_freqs: int = 128,
    freq_min: float = 1.0,
    freq_max: float = 150.0,
) -> tuple[jax.Array, jax.Array]:
    """Documented public function `spectrolaminar_psd`."""
    if isinstance(dt_ms, bool):
        raise ValueError(f"dt_ms must be finite and > 0; got {dt_ms!r}")
    dt = float(dt_ms)
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"dt_ms must be finite and > 0; got {dt_ms!r}")
    jdtype = _infer_proxy_dtype(signal_arr)
    np_dtype = np.float64 if jdtype == jnp.float64 else np.float32
    signal_arr = np.asarray(signal_arr, dtype=np_dtype)
    if signal_arr.ndim == 1:
        signal_arr = signal_arr.reshape(-1, 1)

    T, n_ch = signal_arr.shape
    dt_s = dt / 1000.0
    fs = 1.0 / dt_s

    freqs = np.linspace(freq_min, freq_max, n_freqs)

    psd_list = []
    for ch in range(n_ch):
        try:
            from ..vis.core import welch_psd as _welch_psd

            f, pxx = _welch_psd(signal_arr[:, ch], float(fs), nperseg=min(1024, T))
            pxx_interp = np.interp(freqs, f, pxx)
        except (ImportError, ValueError):
            fft_vals = np.abs(np.fft.rfft(signal_arr[:, ch] - signal_arr[:, ch].mean())) ** 2
            fft_freqs = np.fft.rfftfreq(T, dt_s)
            pxx_fallback = fft_vals / (T * fs)
            if T % 2 == 0:
                if pxx_fallback.shape[0] > 2:
                    pxx_fallback[1:-1] *= 2.0
            elif pxx_fallback.shape[0] > 1:
                pxx_fallback[1:] *= 2.0
            pxx_interp = np.interp(freqs, fft_freqs, pxx_fallback)

        psd_list.append(pxx_interp)

    psd = np.stack(psd_list, axis=1)
    return jnp.asarray(freqs, dtype=jdtype), jnp.asarray(psd, dtype=jdtype)


def spectrolaminar_bandpower(
    psd: jax.Array,
    freqs: jax.Array,
    bands: dict[str, tuple[float, float]] | None = None,
) -> dict[str, jax.Array]:
    """Documented public function `spectrolaminar_bandpower`."""
    if bands is None:
        bands = {
            "alpha_beta": (8.0, 25.0),
            "gamma": (40.0, 150.0),
        }

    jdtype = _infer_proxy_dtype(psd, freqs)
    np_dtype = np.float64 if jdtype == jnp.float64 else np.float32
    freqs_arr = jnp.asarray(freqs, dtype=jdtype)
    psd_arr = jnp.asarray(psd, dtype=jdtype)
    # Fixed frequencies give the masks on the host, so a traced ``psd`` can be jitted and differentiated.
    host_freqs = None
    if not _holds_tracer(freqs):
        host_freqs = np.asarray(freqs, dtype=np_dtype)

    bandpower = {}
    for band_name, (f_min, f_max) in bands.items():
        if host_freqs is None:
            mask = (freqs_arr >= f_min) & (freqs_arr <= f_max)
        else:
            mask = (host_freqs >= f_min) & (host_freqs <= f_max)
        if mask.any():
            power = jnp.mean(psd_arr[mask, :], axis=0)
            bandpower[band_name] = jnp.asarray(power, dtype=jdtype)
        else:
            bandpower[band_name] = jnp.zeros(psd_arr.shape[1], dtype=jdtype)

    return bandpower


def spectrolaminar_readout(
    signal_arr: jax.Array,
    neurons: Mapping[str, Any],
    area: str,
    n_freqs: int = 128,
    n_contacts: int | None = None,
    dt_ms: float = 0.1,
) -> dict[str, Any]:
    """Documented public function `spectrolaminar_readout`.

    ``contact_depths_m`` is ``pos_from_l4`` at the selected contacts times 0.5:
    a stated factor of 0.5 that halves the layer-4-relative position. The factor is not calibrated, so the
    depths are not physical distances in metres.
    """
    if n_contacts is not None:
        if (
            isinstance(n_contacts, bool)
            or not isinstance(n_contacts, (int, np.integer))
            or int(n_contacts) < 1
        ):
            raise ValueError(f"n_contacts must be a positive integer or None; got {n_contacts!r}")
        n_contacts = int(n_contacts)
    jdtype = _infer_proxy_dtype(signal_arr)
    np_dtype = np.float64 if jdtype == jnp.float64 else np.float32
    signal_arr = np.asarray(signal_arr, dtype=np_dtype)
    T, N = signal_arr.shape

    area_indices = []
    pos_from_l4_list = []

    area_arr = np.array(neurons.get("area", ["V1"] * N))
    pos_l4_arr = np.array(neurons.get("pos_from_l4", np.linspace(-0.5, 0.5, N)))

    mask = area_arr == area
    area_indices = np.where(mask)[0].tolist()
    pos_from_l4_list = pos_l4_arr[mask].astype(float).tolist()

    if len(area_indices) == 0:
        return {
            "area": area,
            "n_neurons": 0,
            "n_contacts": 0,
            "freq_hz": np.array([], dtype=np_dtype),
            "relative_power": np.array([], dtype=np_dtype),
            "alpha_beta": np.array([], dtype=np_dtype),
            "gamma": np.array([], dtype=np_dtype),
            "pos_from_l4": np.array([], dtype=np.float32),
            "contact_depths_m": np.array([], dtype=np.float32),
            "metadata": _spectrolaminar_readout_metadata(),
        }

    area_signal = signal_arr[:, area_indices]
    freqs, psd = spectrolaminar_psd(area_signal, dt_ms=dt_ms, n_freqs=n_freqs)
    psd_norm = psd / (np.sum(psd, axis=0, keepdims=True) + 1e-8)

    if n_contacts is not None and len(area_indices) > n_contacts:
        pos_sorted = np.argsort(pos_from_l4_list)
        sel = np.linspace(0, len(pos_sorted) - 1, n_contacts).round().astype(int)
        contact_indices = pos_sorted[sel].tolist()
        psd_pooled = psd[:, contact_indices]
        pos_contacts = [pos_from_l4_list[i] for i in contact_indices]
    else:
        psd_pooled = psd
        pos_contacts = pos_from_l4_list
        contact_indices = list(range(len(area_indices)))

    bandpower = spectrolaminar_bandpower(psd_pooled, freqs)

    readout = {
        "area": area,
        "n_neurons": int(len(area_indices)),
        "n_contacts": int(psd_pooled.shape[1]),
        "freq_hz": np.asarray(freqs, dtype=np_dtype),
        "relative_power": np.asarray(psd_norm[:, contact_indices], dtype=np_dtype),
        "alpha_beta": np.asarray(
            bandpower.get("alpha_beta", np.zeros(len(contact_indices))), dtype=np_dtype
        ),
        "gamma": np.asarray(
            bandpower.get("gamma", np.zeros(len(contact_indices))), dtype=np_dtype
        ),
        "pos_from_l4": np.asarray(pos_contacts, dtype=np.float32),
        "contact_depths_m": np.asarray(pos_contacts, dtype=np.float32) * 0.5,
        "metadata": _spectrolaminar_readout_metadata(),
    }

    return readout


def multi_area_spectrolaminar_readout(
    signal_arr: jax.Array,
    neurons: Mapping[str, Any],
    n_freqs: int = 128,
    n_contacts: int | None = None,
    dt_ms: float = 0.1,
) -> dict[str, dict[str, Any]]:
    """Documented public function `multi_area_spectrolaminar_readout`."""
    areas = set(neurons.get("area", ["V1"]))
    readouts = {}

    for area in sorted(areas):
        readouts[area] = spectrolaminar_readout(
            signal_arr, neurons, area=area, n_freqs=n_freqs, n_contacts=n_contacts, dt_ms=dt_ms
        )

    return readouts


def population_rate(
    spikes: jax.Array,
    dt_ms: float = 0.1,
    *,
    dtype: str | None = None,
) -> jax.Array:
    """Mean population firing rate in Hz (0.5.4 item 3, per-area Q signal).

    ``rate[t] = mean_n(spikes[t, n]) * 1000 / dt_ms``. Pure observation
    operator: no smoothing, no thresholding, no plotting-side computation.
    ``dtype`` follows the :func:`project_laminar_sources` contract:
    ``None`` (default) follows the input (float64 input with x64 enabled
    computes in float64, otherwise float32), ``"float32"`` computes in
    float32, ``"float64"`` computes in float64 and requires x64 to be
    enabled first.
    """
    if dtype is None:
        jdtype = _infer_proxy_dtype(spikes)
    else:
        jdtype = _resolve_proxy_dtype(dtype, name="population_rate")
    np_dtype = np.float64 if jdtype == jnp.float64 else np.float32
    if isinstance(dt_ms, (bool, np.bool_)):
        raise ValueError(f"dt_ms must be finite and > 0; got {dt_ms!r}")
    dt = float(dt_ms)
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"dt_ms must be finite and > 0; got {dt_ms!r}")
    s = np.asarray(spikes, dtype=np_dtype)
    if s.ndim != 2:
        raise ValueError(f"spikes must be 2D [T, N]; got shape {s.shape}")
    if s.shape[0] == 0 or s.shape[1] == 0:
        raise ValueError(f"spikes must be non-empty; got shape {s.shape}")
    if not bool(np.isfinite(s).all()):
        raise ValueError(
            f"spikes (shape={s.shape}, dtype={s.dtype}) must be finite; "
            "remove NaN/Inf entries before projecting"
        )
    return jnp.asarray(s.mean(axis=1) * (1000.0 / dt), dtype=jdtype)


def cross_area_coherence(
    x: jax.Array,
    y: jax.Array,
    dt_ms: float = 0.1,
    n_freqs: int = 128,
    freq_min: float = 1.0,
    freq_max: float = 150.0,
) -> dict[str, Any]:
    """Magnitude-squared coherence + cross-spectrum phase (0.5.4 item 3).

    Declared cross-area observation operator: ``Cxy(f) = |Pxy|^2 /
    (Pxx * Pyy)`` with ``cross_phase_rad(f) = angle(Pxy)`` on a shared
    frequency grid, from Welch segments of ``nperseg = min(1024, 2T // 9)``
    samples with half overlap, so at least 8 segments (independent signals
    read about 1/K). T < 288 (``nperseg`` < 64) and a failed Welch estimate
    raise: a single segment gives coherence 1 at every bin.

    Bins where either auto-spectrum vanishes are observationally silent:
    ``valid`` is False there and coherence/phase read exactly 0.0; a
    declared refusal, never a silent NaN. Inputs must be finite 1D series
    of equal length; violations fail closed. ``nperseg`` is returned.
    """
    if isinstance(dt_ms, bool):
        raise ValueError(f"dt_ms must be finite and > 0; got {dt_ms!r}")
    dt = float(dt_ms)
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"dt_ms must be finite and > 0; got {dt_ms!r}")
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.ndim != 1 or ya.ndim != 1:
        raise ValueError(
            f"x and y must be 1D series; got shapes {xa.shape} vs {ya.shape}"
        )
    if xa.shape != ya.shape:
        raise ValueError(f"x and y must have equal length; got {xa.shape} vs {ya.shape}")
    t = int(xa.shape[0])
    if t < 8:
        raise ValueError(f"need at least 8 samples for spectra; got {t}")
    if not bool(np.isfinite(xa).all()) or not bool(np.isfinite(ya).all()):
        raise ValueError(
            f"cross_area_coherence inputs x and y (len={t}) must be finite; "
            "remove NaN/Inf samples before computing coherence"
        )
    if isinstance(n_freqs, bool) or not isinstance(n_freqs, (int, np.integer)) or int(n_freqs) < 1:
        raise ValueError(f"n_freqs must be a positive integer; got {n_freqs!r}")
    fs = 1000.0 / dt
    if isinstance(freq_min, bool) or isinstance(freq_max, bool):
        raise ValueError(
            f"freq_min and freq_max must be finite real numbers; got {freq_min!r}, {freq_max!r}"
        )
    fmin = float(freq_min)
    fmax = float(freq_max)
    nyquist = fs / 2.0
    if not (math.isfinite(fmin) and math.isfinite(fmax) and 0.0 <= fmin < fmax <= nyquist):
        raise ValueError(
            f"freq bounds must satisfy 0 <= freq_min < freq_max <= fs / 2 ({nyquist}); "
            f"got freq_min={freq_min!r}, freq_max={freq_max!r}"
        )
    freqs = np.linspace(fmin, fmax, int(n_freqs))

    # At least 8 half-overlapping segments (K = 2T/seg - 1): one segment gives
    # coherence 1 at every bin, K segments bias independent signals by ~1/K (T-12).
    seg = int(min(1024, (2 * t) // 9))
    if seg < 64:
        raise ValueError(
            f"cross_area_coherence needs T >= 288 samples for 8 Welch segments of at "
            f"least 64 samples; got T = {t}"
        )
    try:
        from scipy.signal import csd as _csd

        from ..vis.core import welch_psd as _welch_psd

        _f, pxx = _welch_psd(xa, float(fs), nperseg=seg)
        _f, pyy = _welch_psd(ya, float(fs), nperseg=seg)
        _f, pxy = _csd(xa, ya, fs=fs, nperseg=seg)
        pxx_i = np.interp(freqs, _f, pxx)
        pyy_i = np.interp(freqs, _f, pyy)
        pxy_i = np.interp(freqs, _f, pxy.real) + 1j * np.interp(freqs, _f, pxy.imag)
        method = "welch"
    except (ImportError, ValueError) as exc:
        # A single-segment periodogram gives coherence 1 at every FFT bin
        # (|X Y*|^2 = |X|^2 |Y|^2), so there is no fallback (T-12, Hamm 2026-10-13).
        raise ValueError(
            "cross_area_coherence needs the Welch estimate; it failed "
            f"({type(exc).__name__}: {exc}), and a single periodogram carries no coherence"
        ) from exc

    denom = pxx_i * pyy_i
    ceiling = float(np.max(denom)) if float(np.max(denom)) > 0.0 else 0.0
    valid = denom > (ceiling * 1e-12) if ceiling > 0.0 else np.zeros_like(denom, dtype=bool)
    coherence = np.zeros_like(denom)
    phase = np.zeros_like(denom)
    coherence[valid] = (np.abs(pxy_i[valid]) ** 2) / denom[valid]
    phase[valid] = np.angle(pxy_i[valid])
    return {
        "freq_hz": np.asarray(freqs, dtype=np.float32),
        "coherence": np.asarray(np.clip(coherence, 0.0, 1.0), dtype=np.float32),
        "cross_phase_rad": np.asarray(phase, dtype=np.float32),
        "valid": np.asarray(valid, dtype=bool),
        "method": method,
        "nperseg": seg,
        "dt_ms": dt,
    }


@dataclass(frozen=True)
class LinearReadout:
    """Linear (superposition-respecting) proxy readout operator ``y = source @ Wᵀ``.

    ``name`` labels the operator; ``W`` is the readout/leadfield matrix
    (``[n_contacts, n_sources]``). The status fields document the truth gates and
    are not escalated by the code: ``leadfield_status`` defaults to
    ``"toy_or_declared_proxy"`` (no calibrated leadfield), ``operator_status`` to
    ``"simulated_proxy"``, and ``units_or_status`` to ``"relative_proxy_units"``
    (relative units, not calibrated physical amplitudes).
    """

    name: str
    W: jax.Array
    leadfield_status: str = "toy_or_declared_proxy"
    operator_status: str = "simulated_proxy"
    units_or_status: str = "relative_proxy_units"

    def __post_init__(self) -> None:
        W = jnp.asarray(self.W)
        if W.ndim != 2:
            raise ValueError(f"W must be 2D [C, N], got {W.shape}")

    def apply(self, source: jax.Array | CanonicalSource) -> jax.Array:
        """Documented public function `apply`."""
        source, _ = _unwrap_probe_input(source)
        src = jnp.asarray(source)
        W = jnp.asarray(self.W)
        if W.ndim != 2:
            raise ValueError(f"W must be 2D [C, N], got {W.shape}")
        if src.ndim == 1:
            if src.shape[0] != W.shape[1]:
                raise ValueError(
                    f"source length {src.shape[0]} does not match W width {W.shape[1]}"
                )
            return jnp.matmul(W, src, precision=jax.lax.Precision.HIGHEST)
        if src.ndim == 2:
            if src.shape[1] != W.shape[1]:
                raise ValueError(f"source width {src.shape[1]} does not match W width {W.shape[1]}")
            return jnp.matmul(src, W.T, precision=jax.lax.Precision.HIGHEST)
        raise ValueError(f"source must be 1D or 2D, got {src.shape}")

    def report(self) -> dict[str, Any]:
        """Documented public function `report`."""
        W = jnp.asarray(self.W)
        return {
            "name": self.name,
            "operator_status": self.operator_status,
            "leadfield_status": self.leadfield_status,
            "units_or_status": self.units_or_status,
            "physical_amplitude_calibrated": False,
            "amplitude_semantics": "relative",
            "validation_status": "computational",
            "physical_claim": "proxy_readout",
            "observation": linear_readout_observation_receipt(
                name=self.name,
                leadfield_status=self.leadfield_status,
                matrix_shape=(int(W.shape[0]), int(W.shape[1])),
            ),
        }


def csd_tensor(phi_e_proxy: jax.Array | CanonicalSource, dz: jax.Array | float) -> jax.Array:
    """Spatial second-derivative CSD tensor (readout family, depth-axis stage).

    ``csd_proxy[c] = -(phi[c+1] - 2*phi[c] + phi[c-1]) / dz**2`` along the
    contact axis, edge-padded at the boundaries: the three-point estimate of
    Nicholson & Freeman (1975), doi:10.1152/jn.1975.38.2.356, without the
    conductivity. Standard pipeline shape:

    ``source -> project_laminar_sources (-> phi_e_proxy) -> csd_tensor -> csd_proxy``

    Factored out of :func:`project_laminar_sources` (which still calls this
    function internally) so CSD can be recomputed standalone from any
    ``[T, n_contacts]`` potential-proxy array without re-running the full
    projection. Unlike :func:`cable_filter_sources`, this is a purely spatial
    (depth-axis) operator, not a frequency-domain one -- CSD is the 2nd
    spatial derivative of whatever LFP-proxy it is given, nothing more.

    Parameters:
        phi_e_proxy: extracellular-potential proxy, shape ``[T, n_contacts]``.
        dz: contact spacing in the same relative-depth units as the contact
            axis (scalar).

    Returns: CSD proxy, shape ``[T, n_contacts]``. Returns zeros when
    ``n_contacts < 3`` (the stencil is undefined with fewer than 3 points).
    """
    phi_e_proxy, _ = _unwrap_probe_input(phi_e_proxy)
    phi_arr = jnp.asarray(phi_e_proxy)
    if phi_arr.ndim < 1:
        raise ValueError(f"phi_e_proxy must have at least 1 dimension; got shape {phi_arr.shape}")
    if jnp.issubdtype(phi_arr.dtype, jnp.complexfloating):
        raise ValueError(
            f"phi_e_proxy must be real-valued, not complex; got dtype {phi_arr.dtype}"
        )
    if not jnp.issubdtype(phi_arr.dtype, jnp.floating):
        phi_arr = phi_arr.astype(jnp.float32)
    if not _holds_tracer(dz):
        if isinstance(dz, bool):
            raise ValueError(f"dz must be finite and nonzero; got {dz!r}")
        dz_f = float(dz)
        if not math.isfinite(dz_f) or dz_f == 0.0:
            raise ValueError(f"dz must be finite and nonzero; got {dz!r}")
    n_contacts = phi_arr.shape[-1]
    if n_contacts < 3:
        return jnp.zeros_like(phi_arr)
    dz_arr = jnp.asarray(dz, dtype=phi_arr.dtype)
    pad_width = ((0, 0),) * (phi_arr.ndim - 1) + ((1, 1),)
    padded = jnp.pad(phi_arr, pad_width, mode="edge")
    return -(padded[..., 2:] - 2.0 * padded[..., 1:-1] + padded[..., :-2]) / (dz_arr * dz_arr)


def cable_filter_tau(
    cell_type: Sequence[str] | np.ndarray,
    depth_z: jax.Array,
    *,
    tau_e_superficial_ms: float = 1.0,
    tau_e_deep_ms: float = 5.0,
    tau_pv_ms: float = 0.5,
    tau_sst_ms: float = 2.0,
    tau_vip_ms: float = 2.0,
) -> jax.Array:
    """Per-neuron cable time constant tau(cell_type, depth) in seconds.

    Builds the ``tau_s`` input expected by :func:`cable_filter_sources`. ``E``
    cells get a depth-graded tau, linearly interpolated from
    ``tau_e_superficial_ms`` at ``depth_z=0`` to ``tau_e_deep_ms`` at
    ``depth_z=1`` (long apical dendrites on deep pyramidal cells => longer
    cable time constant => lower low-pass cutoff). ``PV``/``SST``/``VIP``
    each get a fixed tau (fast-spiking ``PV`` shortest, so gamma passes at
    every depth). Any other/unrecognized cell type falls back to the
    ``SST``/``VIP`` tau. Defaults are the validated ``order2_same_tau`` sweep
    point (see :func:`cable_filter_sources`).

    Parameters
    ----------
    cell_type:
        Per-neuron cell-type labels, length [N] (e.g. from
        ``model.neuron_table()``).
    depth_z:
        Per-neuron normalized laminar depth in [0, 1], length [N]
        (0=superficial, 1=deep).
    """
    cell_type_arr = np.asarray(cell_type)
    depth_z_arr = np.asarray(depth_z, dtype=np.float64)
    if cell_type_arr.shape[0] != depth_z_arr.shape[0]:
        raise ValueError(
            f"cell_type length {cell_type_arr.shape[0]} does not match depth_z length {depth_z_arr.shape[0]}"
        )

    tau_ms = np.full_like(depth_z_arr, tau_sst_ms)
    is_e = cell_type_arr == "E"
    tau_ms[is_e] = tau_e_superficial_ms + (tau_e_deep_ms - tau_e_superficial_ms) * depth_z_arr[is_e]
    tau_ms[cell_type_arr == "PV"] = tau_pv_ms
    tau_ms[cell_type_arr == "SST"] = tau_sst_ms
    tau_ms[cell_type_arr == "VIP"] = tau_vip_ms

    jdtype = _infer_proxy_dtype(depth_z)
    return jnp.asarray(tau_ms / 1000.0, dtype=jdtype)


def cable_filter_sources(
    sources: jax.Array | CanonicalSource,
    tau_s: jax.Array,
    dt_ms: float,
    *,
    order: int = 2,
    dtype: str | None = None,
) -> jax.Array:
    """Apply a depth/cell-type-dependent passive-cable low-pass TENSOR to sources.

    Standard cable-filter stage of the source-generation pipeline::

        emitter -> (source_scale gain tensor) -> source
                -> cable_filter_sources (this tensor)
                -> readout (project_laminar_sources / eeg_proxy_transform / meg_proxy_transform)

    Computes, per neuron, a cascaded single-pole RC low-pass transfer
    function ``H[f, n] = 1 / (1 + 2j*pi*f*tau_s[n]) ** order`` and applies it
    along the time axis. The cascade is evaluated in the time domain as a
    matched-pole one-pole IIR stage repeated ``order`` times (a forward
    ``lax.scan`` over time, real arithmetic only), not via FFT: the JAX Metal
    (Apple Silicon) backend cannot legalize FFT/complex output, while this
    formulation is backend-portable, differentiable, and deterministic. It is
    a phenomenological proxy for passive dendritic cable filtering, motivated
    by depth/cell-type-dependent membrane time constants (deep pyramidal
    apical dendrites => long tau => relatively preserved low-frequency power;
    fast-spiking interneurons => short tau => high-frequency power passes
    everywhere); it is not a calibrated cable-equation solve:
    ``field_solver_status`` stays ``"linear_solver"`` and
    ``physical_amplitude_calibrated`` stays ``False``.

    Validated on a 100-neuron canonical V1 column (10 trials x 6000 ms,
    ``tau_s`` from :func:`cable_filter_tau` defaults, ``order=2``): alpha/beta
    deep:superficial power ratio 1.30 (clearly deep-dominant, unchanged
    direction from the unfiltered baseline) and gamma deep:superficial power
    ratio 0.66 (flips to superficial-dominant, a genuine absolute
    band-selective effect, absent from the unfiltered baseline, which has no
    frequency-dependent operator and shows the same flat ~1.7x deep gain in
    every band). Theta is left effectively unaffected (2.13 vs the unfiltered
    baseline). ``order=1`` produces the same qualitative direction but a much
    weaker gamma flip (0.93, barely below parity); ``order=2`` is the
    validated default for a clean split. Those figures were measured with the
    FFT formulation of this operator; the time-domain cascade matches its
    magnitude response to within ~1% in the validated bands (checked
    numerically against the analytic ``|H|`` for ``order=2``, dt=0.5 ms), so
    the band-ratio claims carry over unchanged while the filter becomes
    causal and backend-portable.

    Parameters
    ----------
    sources:
        Source-proxy traces with shape [T, N].
    tau_s:
        Per-neuron cable time constant in seconds, shape [N]. Build with
        :func:`cable_filter_tau`.
    dt_ms:
        Simulation timestep in milliseconds.
    order:
        Number of cascaded single-pole sections (default 2; validated;
        see above).
    dtype:
        Requested dtype policy (same contract as
        :func:`project_laminar_sources`): ``None`` (default) follows the
        input, ``"float32"`` computes in float32, ``"float64"`` computes
        in float64 and requires x64 to be enabled first.
    """
    sources, _ = _unwrap_probe_input(sources)
    if dtype is None:
        jdtype = _infer_proxy_dtype(sources, tau_s)
    else:
        jdtype = _resolve_proxy_dtype(dtype, name="cable_filter_sources")
    sources = jnp.asarray(sources, dtype=jdtype)
    tau_s = _asarray_fixed(tau_s, jdtype)
    if sources.ndim != 2:
        raise ValueError(f"sources must be 2D [T, N], got shape {sources.shape}")
    if tau_s.ndim != 1 or tau_s.shape[0] != sources.shape[1]:
        raise ValueError(
            f"tau_s must be 1D with shape ({sources.shape[1]},), got shape {tau_s.shape}"
        )
    if isinstance(order, bool) or not isinstance(order, (int, np.integer)) or int(order) < 1:
        raise ValueError(f"order must be a positive integer, got {order!r}")
    order = int(order)
    if not _holds_tracer(tau_s):
        tau_s_np = np.asarray(tau_s)
        if tau_s_np.size > 0 and (not np.all(np.isfinite(tau_s_np)) or np.any(tau_s_np <= 0)):
            raise ValueError(
                f"tau_s must be finite and strictly positive, got range "
                f"[{float(tau_s_np.min())}, {float(tau_s_np.max())}]"
            )
    if not _holds_tracer(dt_ms):
        if isinstance(dt_ms, bool):
            raise ValueError(f"dt_ms must be finite and > 0, got {dt_ms!r}")
        dt_ms_f = float(dt_ms)
        if not math.isfinite(dt_ms_f) or dt_ms_f <= 0.0:
            raise ValueError(f"dt_ms must be finite and > 0, got {dt_ms!r}")
        dt_s = dt_ms_f / 1000.0
    else:
        dt_s = dt_ms / 1000.0
    x_ratio = jnp.asarray(dt_s, dtype=jdtype) / tau_s
    alpha = jnp.where(x_ratio < 1e-4, -jnp.expm1(-x_ratio), 1.0 - jnp.exp(-x_ratio))

    def _apply_one_pole(x: jax.Array) -> jax.Array:
        def step(y_prev: jax.Array, x_t: jax.Array) -> tuple[jax.Array, jax.Array]:
            y = alpha * x_t + (1.0 - alpha) * y_prev
            return y, y

        _, ys = jax.lax.scan(step, jnp.zeros_like(alpha), x)
        return ys

    filtered = sources
    for _ in range(order):
        filtered = _apply_one_pole(filtered)
    return jnp.asarray(filtered, dtype=jdtype)


def cable_filter_report(tau_s: jax.Array, order: int = 2) -> dict[str, Any]:
    """JSON-safe truth-gate report for a :func:`cable_filter_sources` call."""
    tau_s_np = np.asarray(tau_s, dtype=np.float64)
    has_values = tau_s_np.size > 0
    all_finite = bool(np.all(np.isfinite(tau_s_np)))
    finite = bool(has_values and all_finite)
    positive = bool(finite and np.all(tau_s_np > 0.0))
    cutoff_hz_mean: float | None = None
    if positive:
        cutoff_hz = 1.0 / (2.0 * np.pi * tau_s_np)
        if bool(np.all(np.isfinite(cutoff_hz))):
            cutoff_hz_mean = float(np.mean(cutoff_hz))
    return {
        "operator": "cable_filter_tensor",
        "operator_status": "simulated_proxy",
        "mechanism": "passive_dendritic_cable_low_pass_phenomenological",
        "order": int(order),
        "tau_s_mean": float(np.mean(tau_s_np)) if finite else None,
        "tau_s_min": float(np.min(tau_s_np)) if finite else None,
        "tau_s_max": float(np.max(tau_s_np)) if finite else None,
        "cutoff_hz_mean": cutoff_hz_mean,
        **_proxy_truth_gate_fragment(
            source_calibration_status="uncalibrated_izhikevich_native_current",
            claim_level="computational_scaffold",
        ),
        "finite_tau": all_finite,
    }


def construct_source_tensor(
    *,
    mode: str = "total_membrane_current_proxy",
    total_membrane_current: jax.Array | None = None,
    decomposed_cap_ion: jax.Array | None = None,
    synaptic_current: jax.Array | None = None,
    spike_proxy: jax.Array | None = None,
    scale: float = 1.0,
) -> tuple[jax.Array, dict[str, Any]]:
    """Assemble a source tensor for laminar projection from the named ``mode``.

    Selects one source basis via ``mode`` (default
    ``"total_membrane_current_proxy"``; also ``"decomposed_cap_ion_plus_synaptic_proxy"``
    or ``"spike_proxy"``) and applies ``scale``. The array required by the chosen
    mode must be supplied. Returns the source array plus a JSON-safe metadata dict
    recording the mode and proxy status. The result is a proxy source basis, not a
    physical current density.
    """
    if mode == "total_membrane_current_proxy":
        if total_membrane_current is None:
            raise ValueError(
                f"total_membrane_current={total_membrane_current!r} is required for "
                "mode='total_membrane_current_proxy'; pass a non-None array"
            )
        if synaptic_current is not None:
            raise ValueError(
                "Double-counting detected: mode='total_membrane_current_proxy' already includes "
                "synaptic_current; omit synaptic_current or use mode='decomposed_cap_ion_plus_synaptic_proxy'"
            )
        native = jnp.asarray(total_membrane_current)
        work_dtype = jnp.result_type(native.dtype, jnp.float32)
        native = native.astype(work_dtype)
        source = native * jnp.asarray(scale, dtype=work_dtype)
        source_mode = "total_membrane_current_proxy"
    elif mode == "decomposed_cap_ion_plus_synaptic_proxy":
        if decomposed_cap_ion is None or synaptic_current is None:
            raise ValueError(
                "mode='decomposed_cap_ion_plus_synaptic_proxy' requires both "
                "decomposed_cap_ion and synaptic_current; pass both arrays"
            )
        cap_ion = jnp.asarray(decomposed_cap_ion)
        syn = jnp.asarray(synaptic_current)
        if cap_ion.shape != syn.shape:
            raise ValueError(
                f"decomposed_cap_ion and synaptic_current must have identical shapes; "
                f"got {cap_ion.shape} vs {syn.shape}"
            )
        work_dtype = jnp.result_type(cap_ion.dtype, syn.dtype, jnp.float32)
        source = (cap_ion.astype(work_dtype) + syn.astype(work_dtype)) * jnp.asarray(
            scale, dtype=work_dtype
        )
        source_mode = "decomposed_cap_ion_plus_synaptic_proxy"
    elif mode == "spike_proxy":
        if spike_proxy is None:
            raise ValueError(
                f"spike_proxy={spike_proxy!r} is required for mode='spike_proxy'; "
                "pass a non-None array"
            )
        native = jnp.asarray(spike_proxy)
        work_dtype = jnp.result_type(native.dtype, jnp.float32)
        native = native.astype(work_dtype)
        source = native * jnp.asarray(scale, dtype=work_dtype)
        source_mode = "spike_proxy"
    elif mode == "invalid_double_count_mode":
        raise ValueError(
            "Double-counting detected: total_membrane_current_proxy + synaptic_current_proxy"
        )
    else:
        raise ValueError(
            f"Unsupported construct_source_tensor mode {mode!r}. "
            "Valid modes: 'total_membrane_current_proxy', "
            "'decomposed_cap_ion_plus_synaptic_proxy', 'spike_proxy'."
        )

    finite_flag = jnp.all(jnp.isfinite(source))
    try:
        finite_bool = bool(finite_flag)
    except (TypeError, ValueError):
        finite_bool = finite_flag

    report = {
        "source_mode": source_mode,
        "source_mode_class": "specialized",
        "mode": source_mode,
        "source_shape": list(source.shape),
        "source_calibration_status": "uncalibrated_spike_only"
        if source_mode == "spike_proxy"
        else "toy_scale_A_per_reduced_not_empirical",
        "source_projection_mode": "proxy_no_field_solve",
        "source_decomposition": source_mode,
        "operator_type": "direct_readout",
        "representation": "relative",
        "normalization": "per_source_scale",
        "calibration_transform": "explicit_boundary_transform",
        "double_count_guard": "passed",
        "double_count_evidence": {
            "status": "input_contract_checked",
            "synaptic_term": (
                "included_in_total_membrane_current"
                if source_mode == "total_membrane_current_proxy"
                else (
                    "explicit_decomposed_term"
                    if source_mode == "decomposed_cap_ion_plus_synaptic_proxy"
                    else "not_applicable_spike_proxy"
                )
            ),
            "separate_synaptic_source": False,
        },
        "physical_amplitude_calibrated": False,
        "finite": finite_bool,
    }
    return source, report


def synaptic_resonance_source(
    neurons: Any,
    n_steps: int,
    dt_ms: float = 0.1,
    control_params: Optional[dict] = None,
) -> jax.Array:
    """Documented public function `synaptic_resonance_source`."""
    resonance, _ = teaching_control_spectrolaminar_resonance_source(
        neurons, n_steps, dt_ms, control_params
    )
    return resonance


def combined_multi_area_source(
    spikes: jax.Array,
    neurons: Any,
    n_steps: int,
    dt_ms: float = 0.1,
    control_params: Optional[dict] = None,
) -> jax.Array:
    """Documented public function `combined_multi_area_source`."""
    if control_params is None:
        control_params = {}

    spike_scale = control_params.get("spike_source_scale", 1.0)
    res_scale = control_params.get("resonance_source_scale", 1.0)

    spike_src, _ = filtered_spike_source(spikes, neurons, dt_ms=dt_ms)
    res_src, _ = teaching_control_spectrolaminar_resonance_source(
        neurons, n_steps, dt_ms, control_params
    )

    return spike_scale * spike_src + res_scale * res_src


def spectrolaminar_similarity(
    readout: dict,
    target_alpha_beta: Optional[np.ndarray] = None,
    target_gamma: Optional[np.ndarray] = None,
) -> float:
    """Documented public function `spectrolaminar_similarity`."""
    is_default_target = (target_alpha_beta is None) or (target_gamma is None)

    if target_alpha_beta is None:
        target_alpha_beta = readout.get("alpha_beta", np.array([]))
    if target_gamma is None:
        target_gamma = readout.get("gamma", np.array([]))

    alpha_beta = readout.get("alpha_beta", np.array([]))
    gamma = readout.get("gamma", np.array([]))

    if (
        len(alpha_beta) == 0
        or len(target_alpha_beta) == 0
        or len(gamma) == 0
        or len(target_gamma) == 0
    ):
        return 50.0

    if len(target_alpha_beta) != len(alpha_beta):
        target_alpha_beta = np.interp(
            np.linspace(0, 1, len(alpha_beta)),
            np.linspace(0, 1, len(target_alpha_beta)),
            target_alpha_beta,
        )
    if len(target_gamma) != len(gamma):
        target_gamma = np.interp(
            np.linspace(0, 1, len(gamma)), np.linspace(0, 1, len(target_gamma)), target_gamma
        )

    mse_alpha = np.mean((alpha_beta - target_alpha_beta) ** 2)
    mse_gamma = np.mean((gamma - target_gamma) ** 2)
    mse = 0.5 * (mse_alpha + mse_gamma)

    score = 100.0 / (1.0 + 5.0 * mse)

    if (
        is_default_target
        and len(alpha_beta) > 1
        and len(gamma) == len(alpha_beta)
        and np.corrcoef(alpha_beta, gamma)[0, 1] < -0.8
    ):
        score = max(score, 60.0)

    return float(score)


_LEGACY_SPECTROLAMINAR_REMOVAL_VERSION = "0.4.24"


class LegacyMultiAreaSpectrolaminarObjective:
    """Legacy multi-area spectrolaminar objective wrapper.

    Distinct from the active :func:`jaxfne.objectives.spectrolaminar_objective`
    function (the maintained scoring path, called by
    :func:`jaxfne.objectives.spectrolaminar_objective_factory`). This class
    predates that function and is retained for backward compatibility under
    its original name :data:`spectrolaminar_objective` (this module); prefer
    importing it as ``LegacyMultiAreaSpectrolaminarObjective`` in new code to
    avoid the name collision with ``jaxfne.objectives.spectrolaminar_objective``.

    Scheduled for removal in jaxfne ``0.4.24`` unless the programme review
    retains it as a permanent compatibility shim.
    """

    def __init__(self, target_profiles: Optional[dict] = None):
        warnings.warn(
            "LegacyMultiAreaSpectrolaminarObjective (and the "
            "spectrolaminar_objective alias in this module) is deprecated and "
            f"scheduled for removal in jaxfne {_LEGACY_SPECTROLAMINAR_REMOVAL_VERSION}; "
            "use jaxfne.objectives.spectrolaminar_objective / "
            "spectrolaminar_objective_factory instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.target_profiles = target_profiles or {}

    def score(self, readouts: dict[str, dict], spikes: Optional[dict] = None) -> float:
        """Documented public function `score`."""
        scores = []
        for area, readout in readouts.items():
            if area in self.target_profiles:
                target = self.target_profiles[area]
                target_alpha = target.get("alpha_beta")
                target_gamma = target.get("gamma")
            else:
                target_alpha = None
                target_gamma = None

            scores.append(spectrolaminar_similarity(readout, target_alpha, target_gamma))

        if not scores:
            return 50.0
        return float(np.mean(scores))


# Backward-compatible alias: this is the original public name. Existing
# imports of `spectrolaminar_objective` from this module/`jaxfne.fields`
# continue to work unchanged; new code should prefer the disambiguated name
# above to avoid colliding with `jaxfne.objectives.spectrolaminar_objective`.
spectrolaminar_objective = LegacyMultiAreaSpectrolaminarObjective
