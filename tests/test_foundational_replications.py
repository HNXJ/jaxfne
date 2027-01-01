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


def test_rubric_all_finite_handles_none_complex_numpy_and_jax():
    import math

    import jax.numpy as jnp
    import numpy as np

    from scripts.replications.rubric import _all_finite

    assert _all_finite(True) is True
    assert _all_finite(np.bool_(True)) is True
    assert _all_finite("ok") is True
    assert _all_finite(3) is True
    assert _all_finite(np.int64(3)) is True
    assert _all_finite(np.float32(1.5)) is True
    assert _all_finite(complex(1.0, 2.0)) is True
    assert _all_finite(np.complex128(1.0 + 2.0j)) is True
    assert _all_finite(np.array([1.0, 2.0])) is True
    assert _all_finite(np.array([1.0 + 0.0j, 2.0 - 1.0j])) is True
    assert _all_finite(jnp.array([1.0, 2.0])) is True

    assert _all_finite(None) is False
    assert _all_finite({"a": 1.0, "b": None}) is False
    assert _all_finite(object()) is False
    assert _all_finite(10**400) is False
    assert _all_finite(complex(1.0, math.nan)) is False
    assert _all_finite(complex(math.inf, 0.0)) is False
    assert _all_finite(np.float32(np.nan)) is False
    assert _all_finite(np.float64(np.inf)) is False
    assert _all_finite(np.complex128(1.0 + np.nan * 1j)) is False
    assert _all_finite(np.array([1.0, np.nan])) is False
    assert _all_finite(np.array([1.0, np.inf])) is False
    assert _all_finite(np.array([1.0 + 0.0j, np.nan + 0.0j])) is False
    assert _all_finite(jnp.array([1.0, float("nan")])) is False
    assert _all_finite({"nested": [np.array([1.0, np.nan])]}) is False


def test_rubric_finite_spread_and_min_reject_nan_and_empty():
    import numpy as np

    from scripts.replications.rubric import finite_min_above, finite_spread_below

    assert finite_spread_below([10.0, 12.0, 14.0], 5.0) is True
    assert finite_spread_below([10.0, 16.0], 5.0) is False
    assert finite_spread_below([10.0, float("nan")], 5.0) is False
    assert finite_spread_below([float("nan"), 10.0], 5.0) is False
    assert finite_spread_below([10.0, float("inf")], 5.0) is False
    assert finite_spread_below([], 5.0) is False
    assert finite_spread_below([True, False], 5.0) is False
    assert finite_spread_below([np.bool_(True), np.bool_(False)], 5.0) is False
    assert finite_spread_below(["a", "b"], 5.0) is False
    assert finite_spread_below([complex(1, 0), complex(2, 0)], 5.0) is False
    assert finite_spread_below([[1.0], [2.0]], 5.0) is False
    assert finite_spread_below([1.0, 2.0], True) is False
    assert finite_spread_below([1.0, 2.0], float("nan")) is False
    res_spread = finite_spread_below([np.float32(10.0), np.float32(12.0)], 5.0)
    assert type(res_spread) is bool and res_spread is True

    assert finite_min_above([3.0, 4.0], 2.5) is True
    assert finite_min_above([2.0, 4.0], 2.5) is False
    assert finite_min_above([3.0, float("nan")], 2.5) is False
    assert finite_min_above([float("nan"), 3.0], 2.5) is False
    assert finite_min_above([3.0, float("inf")], 2.5) is False
    assert finite_min_above([], 2.5) is False
    assert finite_min_above([True], 0.5) is False
    assert finite_min_above([np.bool_(True)], 0.5) is False
    assert finite_min_above(["a", "b"], 0.5) is False
    assert finite_min_above([complex(1, 0)], 0.5) is False
    assert finite_min_above([[1.0]], 0.5) is False
    assert finite_min_above([3.0, 4.0], True) is False
    assert finite_min_above([3.0, 4.0], float("inf")) is False
    res_min = finite_min_above([np.float32(3.0), np.float32(4.0)], 2.5)
    assert type(res_min) is bool and res_min is True


def test_json_safe_handles_multielement_arrays():
    import jax.numpy as jnp
    import numpy as np

    from scripts.replications.run_foundational_suite import _json_safe

    out = _json_safe(
        {
            "scalar": np.float32(1.5),
            "zerod": np.array(2.0),
            "one_d_single": np.array([3.0]),
            "one_d_multi": np.array([1.0, 2.0, 3.0]),
            "two_d": np.array([[1, 2], [3, 4]]),
            "empty": np.array([]),
            "jax_arr": jnp.array([4.0, 5.0]),
        }
    )
    assert out["scalar"] == 1.5 and isinstance(out["scalar"], float)
    assert out["zerod"] == 2.0 and isinstance(out["zerod"], float)
    assert out["one_d_single"] == [3.0]
    assert out["one_d_multi"] == [1.0, 2.0, 3.0]
    assert out["two_d"] == [[1, 2], [3, 4]]
    assert out["empty"] == []
    assert out["jax_arr"] == [4.0, 5.0]
