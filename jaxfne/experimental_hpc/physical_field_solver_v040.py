"""Pre-0.4.0 placeholder contract for a *physical* field solver.

This module declares, but does NOT implement, the interface a future v0.4.0
physical (PDE / volume-conductor) field solver would expose. It exists only to
fix the API boundary and to **fail loudly** so the proxy → physical transition
can never happen silently.

Truth gate (non-negotiable): the stable jaxfne field path is the laminar Gaussian
proxy (``field_solver_status = "linear_solver"``,
``physical_amplitude_calibrated = False``). Nothing here is validated. Until a
real, validated solver lands, every entry point raises
``NotImplementedError(">TBI-not-ready: v0.4 physical field solver")``. Importing
or constructing the spec must not, on its own, imply that physical-amplitude or
PDE-solve claims are allowed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping, Optional

import jax

_TBI_V040 = ">TBI-not-ready: v0.4 physical field solver"
_PLACEHOLDER_STATUS = "physical_solver_not_implemented_v040"


def _tbi_v040() -> None:
    """Raise the v0.4 not-implemented sentinel so callers cannot silently proceed."""
    raise NotImplementedError(_TBI_V040)


@dataclass(frozen=True)
class PhysicalFieldSolverSpec:
    """Declarative spec for a future physical (PDE) field solve: NOT implemented.

    Records the inputs a calibrated volume-conductor solve would require:
    ``conductivity`` (S/m, tissue conductivity model), ``boundary`` (boundary
    condition kind), ``gauge`` (potential gauge), and ``geometry`` (electrode /
    domain geometry metadata). Constructing the spec is inert and asserts no
    physical claim; :meth:`validate` and the solver entry points fail loudly.

    ``field_solver_status`` is fixed to ``"physical_solver_not_implemented_v040"``
    to make explicit that no PDE solve exists yet; it must never be read as a
    completed physical solve.
    """

    conductivity: Optional[Mapping[str, Any]] = None
    boundary: str = "unset"
    gauge: str = "unset"
    geometry: Mapping[str, Any] = field(default_factory=dict)
    field_solver_status: str = _PLACEHOLDER_STATUS
    physical_amplitude_calibrated: bool = False

    def __post_init__(self) -> None:
        if self.field_solver_status != _PLACEHOLDER_STATUS:
            raise ValueError(
                f"PhysicalFieldSolverSpec field_solver_status must be {_PLACEHOLDER_STATUS!r}; "
                f"got {self.field_solver_status!r}"
            )
        if type(self.physical_amplitude_calibrated) is not bool or self.physical_amplitude_calibrated:
            raise ValueError(
                "PhysicalFieldSolverSpec physical_amplitude_calibrated must be False; "
                f"got {self.physical_amplitude_calibrated!r}"
            )
        if self.conductivity is not None:
            if not isinstance(self.conductivity, Mapping):
                raise ValueError(
                    "PhysicalFieldSolverSpec conductivity must be a mapping or None; "
                    f"got {type(self.conductivity).__name__}"
                )
            object.__setattr__(self, "conductivity", MappingProxyType(dict(self.conductivity)))
        if not isinstance(self.geometry, Mapping):
            raise ValueError(
                "PhysicalFieldSolverSpec geometry must be a mapping; "
                f"got {type(self.geometry).__name__}"
            )
        object.__setattr__(self, "geometry", MappingProxyType(dict(self.geometry)))

    def validate(self) -> dict[str, Any]:
        """Fail loudly: physical-solver validation is not implemented as of v0.5.x."""
        _tbi_v040()


def solve_physical_field(spec: PhysicalFieldSolverSpec, sources: jax.Array) -> Any:
    """Placeholder for a future physical field solve: fails loudly.

    Until a validated v0.4.0 solver exists this raises
    ``NotImplementedError(">TBI-not-ready: v0.4 physical field solver")``. Use the
    stable laminar proxy (``jaxfne.project_sources_to_laminar_field``) instead; its
    outputs are relative-unit proxies, not physical amplitudes.
    """
    _tbi_v040()
