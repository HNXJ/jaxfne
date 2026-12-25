"""Destexhe (2009) Fig. 7B runner: arms, measures and scoring rules."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

FOLDER = Path(__file__).resolve().parents[1] / "artifacts/etudes/papers/destexhe2009/fig7b"
_spec = importlib.util.spec_from_file_location("destexhe_fig7b", FOLDER / "run_fig7b.py")
F = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F)


def _rows(lts=5000.0, none=900.0, b0=1000.0, cv=2.0, cc=0.03):
    values = {"lts": lts, "none": none, "b0": b0}
    return [{"seed": s, "arm": arm, "dt_ms": dt, "survival_ms": values[arm], "alive": values[arm] >= 4800.0,
             "cv": cv, "cc": cc} for s in F.SEEDS for arm, dt in F.RUNS]


def _set(rows, arm, count, value):
    for r in [r for r in rows if r["arm"] == arm and r["dt_ms"] == 0.1][:count]:
        r["survival_ms"], r["alive"] = value, value >= 4800.0
    return rows


@pytest.mark.parametrize("rows, lesson", [
    (_rows(), "holds"),
    (_rows(cv=2.4), "holds with a condition"),
    (_rows(cc=0.2), "holds with a condition"),
    (_set(_rows(), "lts", 3, 2000.0), "holds with a condition"),
    (_rows(b0=5000.0), "partly"),
    (_rows(none=5000.0), "fails"),
    (_set(_rows(), "none", 1, 5000.0), "holds"),
    (_set(_rows(), "none", 2, 5000.0), "fails"),
])
def test_lesson_follows_the_registered_rules(rows, lesson):
    assert F.score(rows)["lesson"] == lesson


def test_score_refuses_a_missing_seed():
    with pytest.raises(ValueError, match="every registered seed"):
        F.score([r for r in _rows() if r["seed"] != F.SEEDS[0]])


def test_measure_reads_the_last_spike_and_the_end_state():
    spikes = np.zeros((50000, F.N_E + F.N_I), dtype=bool)
    spikes[1000:20000:100, 3] = True
    row = F.measure(spikes, 0.1, 1)
    assert row["survival_ms"] == pytest.approx(1990.1)
    assert row["alive"] is False
    spikes[49000, 7] = True
    assert F.measure(spikes, 0.1, 1)["alive"] is True


def test_arms_change_only_the_marked_cells():
    base = F.D.build_spec(n_rs=F.N_E, n_fs=F.N_I, seed=901, probability=F.PROBABILITY)
    marked = F.marked_cells(901)
    assert 0 < marked.size < 60
    st = base.static["adex"]
    post, from_e = np.asarray(st["post"]), np.asarray(st["pre"]) < F.N_E
    assert np.bincount(post[from_e]).max() == 32 and np.bincount(post[~from_e]).max() == 8
    before = base.params["emitter"]
    for arm, (a, b) in F.ARMS.items():
        after = F.with_arm(base, arm, 901).params["emitter"]
        rest = np.setdiff1d(np.arange(F.N_E + F.N_I), marked)
        for name, value in (("a_nS", a), ("b_pA", b)):
            got, old = np.asarray(getattr(after, name)), np.asarray(getattr(before, name))
            assert np.all(got[marked] == value) and np.array_equal(got[rest], old[rest])
        for name in set(before._fields) - {"labels", "a_nS", "b_pA"}:
            assert np.array_equal(np.asarray(getattr(after, name)), np.asarray(getattr(before, name)), equal_nan=True)


def test_kick_reaches_the_first_cells_and_stops():
    base = F.D.build_spec(n_rs=F.N_E, n_fs=F.N_I, seed=901, probability=0.0)
    spikes = F.simulate(base, 901, 0.1, 200.0)
    assert spikes[:, :F.N_KICKED].any()
    assert not spikes[:, F.N_KICKED:].any()
    assert not spikes[1000:].any()


@pytest.mark.parametrize("name", sorted(F.DESIGNS))
def test_stored_score_follows_from_the_stored_rows(name):
    design = F.DESIGNS[name]
    path = FOLDER / design["file"]
    if not path.exists():
        pytest.skip("this run is not recorded yet")
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert design["score"](stored["rows"]) == stored["score"]


def _followup(good, cv=2.0):
    """Rows where the first good[arm, step] seeds keep irregular activity; the rest end regular."""
    return [{"seed": s, "arm": arm, "dt_ms": dt, "alive": True, "late_cv": 2.0 if i < good[arm, dt] else 0.2,
             "late_cc": 0.03, "cv": cv, "cc": 0.03} for i, s in enumerate(F.FOLLOWUP_SEEDS) for arm, dt in F.RUNS]


GOOD = {("lts", 0.1): 30, ("lts", 0.05): 30, ("none", 0.1): 5, ("none", 0.05): 5, ("b0", 0.1): 8}


@pytest.mark.parametrize("change, cv, lesson", [
    ({}, 2.0, "holds"),
    ({}, 2.4, "holds with a condition"),
    ({("lts", 0.1): 20}, 2.0, "holds with a condition"),
    ({("b0", 0.1): 28}, 2.0, "partly"),
    ({("none", 0.05): 28}, 2.0, "partly"),
    ({("none", 0.1): 28}, 2.0, "fails"),
    ({("none", 0.1): 40}, 2.0, "fails"),
])
def test_followup_lesson_follows_its_rules(change, cv, lesson):
    assert F.score_followup(_followup({**GOOD, **change}, cv))["lesson"] == lesson


@pytest.mark.parametrize("change, expected", [
    ({}, True), ({"alive": False}, False), ({"late_cv": 0.2}, False), ({"late_cc": 0.2}, False), ({"late_cv": None}, False),
])
def test_regular_synchronous_or_silent_ends_are_not_sustained(change, expected):
    assert F.sustained({"alive": True, "late_cv": 1.5, "late_cc": 0.05, **change}) is expected


def test_scored_seeds_are_refused_in_a_smoke_run(tmp_path):
    for seed in (F.SEEDS[0], F.FOLLOWUP_SEEDS[0]):
        with pytest.raises(SystemExit):
            F.main(["--out", str(tmp_path), "--seeds", str(seed)])
