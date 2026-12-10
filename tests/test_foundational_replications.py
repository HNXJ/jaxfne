"""Tests for the 13-paper foundational source-to-field replication suite."""

from __future__ import annotations

import os
from dataclasses import replace

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import pytest

from scripts.replications.rubric import RubricCheck
from scripts.replications.run_foundational_suite import REGISTRY, run_papers


@pytest.mark.parametrize("paper_id", sorted(REGISTRY))
def test_foundational_replication(paper_id: str):
    """Every foundational paper must achieve 100/100 CONFIRMED_STABLE through canonical APIs."""
    rows = run_papers([paper_id], trace_dir=None)
    assert len(rows) == 1
    row = rows[0]
    assert row["score"] == 100, (
        f"{paper_id} scored {row['score']}/100: "
        + ", ".join(f"{k}={v['passed']}" for k, v in row["categories"].items() if not v["passed"])
    )
    assert row["status"] == "CONFIRMED_STABLE"


def test_rubric_is_noncompensatory_on_planted_defect():
    """A single failing target check must fail the entire replication (score < 100, status FAIL)."""
    from scripts.replications.papers_cellular import run_r01_hodgkin_huxley_1952

    res = run_r01_hodgkin_huxley_1952("test_sha", trace_dir=None)
    broken = replace(
        res,
        target_checks=[
            *res.target_checks[:-1],
            RubricCheck("planted_failure", False, 0.0, "> 1.0"),
        ],
    )
    score, status, bd = broken.score_and_status()
    assert score == 75
    assert status == "FAIL"
    assert bd["target_reproduction"]["passed"] is False
