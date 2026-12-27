"""The P3 v2 float64 control must run in float64 and refuse an array that is not."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import pytest

from artifacts.etudes.papers.mejias2016.p3_v2 import run_p3_v2 as R


def _row(dtype, mean):
    return {"dtype": dtype, "v1_l23_mean": mean}


def test_float64_check_refuses_a_float32_control():
    """The receipt's control ran in float32 and recorded a difference of 0.0; that must be refused."""
    with pytest.raises(ValueError, match="float64"):
        R.float64_rel_diff(_row("float32", 1.5), _row("float32", 1.5))


def test_float64_check_refuses_a_float32_reference_for_the_baseline():
    with pytest.raises(ValueError, match="float32"):
        R.float64_rel_diff(_row("float64", 1.5), _row("float64", 1.5))


def test_float64_check_value_on_true_float64_rows():
    got = R.float64_rel_diff(_row("float32", 1.5250061613821984), _row("float64", 1.5250061563832749))
    assert got == pytest.approx(3.2779693881521653e-09, rel=1e-6)


def test_float64_control_really_runs_in_float64():
    """A short run asked for float64 under enable_x64 realizes float64; the default stays float32."""
    kw = dict(t_total_s=3.0, burn_s=1.0)
    with jax.enable_x64():
        f64 = R._run_seed(20, dtype="float64", **kw)
    f32 = R._run_seed(20, **kw)
    assert f64["dtype"] == "float64"
    assert f32["dtype"] == "float32"
    assert R.float64_rel_diff(f32, f64) < 1e-3
