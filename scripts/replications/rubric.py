"""Noncompensatory 100/100 replication rubric engine for JaxFNE."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any


def check_canonical_api(name: str, *objs: Any, criterion: str = "") -> "RubricCheck":
    """Verify at runtime that every operator/class originates from ``jaxfne.*``."""
    mods = [getattr(o, "__module__", "") for o in objs]
    ok = bool(objs) and all(isinstance(m, str) and m.startswith("jaxfne.") for m in mods)
    return RubricCheck(
        name=name,
        passed=ok,
        measured=mods,
        criterion=criterion or "all operators under jaxfne.*",
    )


def _all_finite(val: Any) -> bool:
    if isinstance(val, (bool, str)):
        return True
    if isinstance(val, (int, float)):
        return math.isfinite(float(val))
    if isinstance(val, dict):
        return all(_all_finite(v) for v in val.values())
    if isinstance(val, (list, tuple)):
        return all(_all_finite(v) for v in val)
    return True


def check_verification_integrity(metrics: dict[str, Any], test_node_id: str) -> "RubricCheck":
    """Verify that reported metrics are non-empty, finite, and bound to a test node."""
    ok = (
        bool(metrics)
        and _all_finite(metrics)
        and test_node_id.startswith("tests/test_foundational_replications.py::")
    )
    return RubricCheck(
        name="scorecard_integrity",
        passed=ok,
        measured={"n_metrics": len(metrics), "finite": _all_finite(metrics)},
        criterion="non-empty finite metrics & test node bound",
    )


WEIGHTS: dict[str, int] = {
    "source_fidelity": 20,
    "numerical_convergence": 20,
    "target_reproduction": 25,
    "controls": 15,
    "provenance": 10,
    "verification": 10,
}

REQUIRED_CONTROL_KINDS = ("positive", "negative", "boundary")


@dataclass(frozen=True)
class RubricCheck:
    """Single falsifiable quantitative or structural check."""

    name: str
    passed: bool
    measured: Any
    criterion: str
    unit: str = ""
    kind: str = ""  # used for controls: positive | negative | boundary


@dataclass
class ReplicationResult:
    """Complete scored replication record for one foundational paper."""

    paper_id: str
    title: str
    citation: str
    question: str
    equations: str
    parameters: dict[str, Any]
    units: dict[str, str]
    jaxfne_operators: list[str]
    test_node_id: str
    git_sha: str
    backend: str
    dtype: str
    seeds: list[int]
    wall_s: float
    source_checks: list[RubricCheck] = field(default_factory=list)
    convergence_checks: list[RubricCheck] = field(default_factory=list)
    target_checks: list[RubricCheck] = field(default_factory=list)
    control_checks: list[RubricCheck] = field(default_factory=list)
    provenance_checks: list[RubricCheck] = field(default_factory=list)
    verification_checks: list[RubricCheck] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    def category_breakdown(self) -> dict[str, dict[str, Any]]:
        """Evaluate all 6 noncompensatory categories."""
        has_metadata = bool(
            self.citation
            and self.equations
            and self.parameters
            and self.units
            and self.jaxfne_operators
        )
        src_ok = has_metadata and len(self.source_checks) >= 1 and all(
            c.passed for c in self.source_checks
        )
        conv_ok = len(self.convergence_checks) >= 1 and all(
            c.passed for c in self.convergence_checks
        )
        tgt_ok = len(self.target_checks) >= 1 and all(
            c.passed for c in self.target_checks
        )
        ctrl_kinds = {c.kind for c in self.control_checks}
        ctrl_ok = (
            all(k in ctrl_kinds for k in REQUIRED_CONTROL_KINDS)
            and all(c.passed for c in self.control_checks)
        )
        prov_meta_ok = bool(self.git_sha and self.backend and self.dtype and self.seeds)
        prov_ok = prov_meta_ok and len(self.provenance_checks) >= 1 and all(
            c.passed for c in self.provenance_checks
        )
        ver_ok = bool(self.test_node_id) and len(self.verification_checks) >= 1 and all(
            c.passed for c in self.verification_checks
        )

        cat_flags = {
            "source_fidelity": src_ok,
            "numerical_convergence": conv_ok,
            "target_reproduction": tgt_ok,
            "controls": ctrl_ok,
            "provenance": prov_ok,
            "verification": ver_ok,
        }
        cat_checks = {
            "source_fidelity": self.source_checks,
            "numerical_convergence": self.convergence_checks,
            "target_reproduction": self.target_checks,
            "controls": self.control_checks,
            "provenance": self.provenance_checks,
            "verification": self.verification_checks,
        }
        out: dict[str, dict[str, Any]] = {}
        for cat, weight in WEIGHTS.items():
            ok = bool(cat_flags[cat])
            checks = cat_checks[cat]
            out[cat] = {
                "weight": weight,
                "score": weight if ok else 0,
                "passed": ok,
                "n_checks": len(checks),
                "n_passed": sum(1 for c in checks if bool(c.passed)),
                "checks": [
                    {**asdict(c), "passed": bool(c.passed)}
                    for c in checks
                ],
            }
        return out

    def score_and_status(self) -> tuple[int, str, dict[str, dict[str, Any]]]:
        """Compute noncompensatory score (100 iff every category passes)."""
        bd = self.category_breakdown()
        all_passed = all(v["passed"] for v in bd.values())
        total = sum(v["score"] for v in bd.values())
        status = "CONFIRMED_STABLE" if (all_passed and total == 100) else "FAIL"
        return total, status, bd

    def to_dict(self) -> dict[str, Any]:
        """Serialize full scorecard entry."""
        total, status, bd = self.score_and_status()
        return {
            "paper_id": self.paper_id,
            "title": self.title,
            "citation": self.citation,
            "question": self.question,
            "equations": self.equations,
            "parameters": self.parameters,
            "units": self.units,
            "jaxfne_operators": self.jaxfne_operators,
            "test_node_id": self.test_node_id,
            "git_sha": self.git_sha,
            "backend": self.backend,
            "dtype": self.dtype,
            "seeds": self.seeds,
            "wall_s": round(float(self.wall_s), 4),
            "score": total,
            "status": status,
            "categories": bd,
            "metrics": self.metrics,
        }
