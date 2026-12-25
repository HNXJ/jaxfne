"""Known answers for the Fig. 2 RZ step-plus-pulse runner (rz_step/PREREG_RZ_step.md)."""

import math
import pathlib

import pytest
from _shared_fixtures import load_module

RUNNER = (pathlib.Path(__file__).resolve().parent.parent / "artifacts" / "etudes" / "papers"
          / "izhikevich2003" / "rz_step" / "run_rz_step.py")
DT = 0.1


@pytest.fixture(scope="module")
def rz():
    return load_module("run_rz_step", RUNNER)


def test_hopf_current_and_rest_state(rz):
    assert rz.V_HOPF == pytest.approx(-61.25)
    assert rz.I_HOPF == pytest.approx(0.2625)
    v, period = rz.rest_state(0.0)
    assert 0.04 * v * v + (5.0 - 0.26) * v + 140.0 == pytest.approx(0.0, abs=1e-9)
    assert v < rz.V_HOPF
    tr = 0.08 * v + 5.0 - 0.1
    det = 0.1 * (0.26 - 0.08 * v - 5.0)
    assert period == pytest.approx(2.0 * math.pi / math.sqrt(det - tr * tr / 4.0))


def test_schedule_is_baseline_step_pulse_step(rz):
    s = rz.schedule(2000, DT, 0.2, [(500, 1.0)])
    onset = rz.row(rz.LEAD_MS, DT)
    assert onset == 187 and rz.row(rz.PULSE_MS, DT) == 51
    assert set(s[:onset]) == {0.0}
    assert s[onset] == pytest.approx(0.2) and s[499] == pytest.approx(0.2)
    assert s[500] == pytest.approx(1.2) and s[550] == pytest.approx(1.2)
    assert s[551] == pytest.approx(0.2) and s[-1] == pytest.approx(0.2)


@pytest.mark.parametrize("rows, code", [
    ([], "N"),
    ([900, 6000, 7000, 11000], "P"),       # a spike before the pulse onset (row 1297)
    ([1400, 1700, 11000], "S"),            # three spikes, one in the last 200 ms
    ([1400, 1700, 2000], "T"),             # stops early
    ([1400, 11000], "T"),                  # too few
])
def test_first_pulse_classes(rz, rows, code):
    assert rz.classify(rows, 1297, 12000, DT) == code


@pytest.mark.parametrize("status, dirty", [
    ("", False),
    ("?? notes.txt", False),
    (" M scripts/record_hashes.json", True),
    ("?? artifacts/etudes/papers/izhikevich2003/rz_step/run_rz_step.py", True),
    ("?? jaxfne/extra.py", True),
])
def test_run_is_refused_on_a_dirty_tree(rz, status, dirty):
    assert rz.tree_is_dirty(status) is dirty


def test_off_needs_silence_from_200_ms_after_the_second_onset(rz):
    assert rz.is_off([100, 5000, 7000], 5000, DT)
    assert not rz.is_off([100, 7001], 5000, DT)


def test_verdicts_require_the_same_class_at_both_steps(rz):
    cells = {"0.5": {"1": "S".ljust(16, "N")}}
    other = {"0.5": {"1": "N" * 16}}
    quiet = {"0.5": True}
    assert rz.on_verdicts(cells, cells, quiet, quiet) == (True, True)
    assert rz.on_verdicts(cells, other, quiet, quiet) == (False, False)
    assert rz.on_verdicts(cells, cells, quiet, {"0.5": False}) == (False, True)


def test_kernel_plumbing_known_positive_and_negative(rz):
    """No current gives no spike; the caption's I = 10 spikes (no rest state exists there)."""
    n = 3000
    spikes, v = rz.simulate([rz.schedule(n, DT, 0.0, []), rz.schedule(n, DT, 10.0, [])], DT)
    assert spikes[0] == [] and len(spikes[1]) >= 3
    assert v.shape == (n, 2)
    assert spikes[1][0] > rz.row(rz.LEAD_MS, DT)
