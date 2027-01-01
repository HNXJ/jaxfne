"""Guard tests for jaxfne.inputs: XSource invariants and Poisson compilation."""

from __future__ import annotations

import numpy as np
import pytest

from jaxfne.inputs import (
    XSource,
    compile_poisson_sources,
    compile_poisson_sources_from_signals_metadata,
    xsource_to_dict,
)


def _adex_drive(**overrides):
    drive = {
        "n_sources": 8,
        "rate_hz": 4.0,
        "weight_nS": 2.5,
        "mechanism": "ampa",
        "target_cell_types": ["E", "PV"],
        "delay_ms": 2.0,
        "seed": 7,
    }
    drive.update(overrides)
    return drive


def _adex_grouped_drive(**overrides):
    return _adex_drive(rate_hz=[4.0, 12.0], **overrides)


def _adex_schedule(**overrides):
    items = {
        "n_sources": 8,
        "weight_nS": 2.5,
        "mechanism": "ampa",
        "delay_ms": 2.0,
    }
    items.update(overrides)
    return tuple(items.items())


def _schedule_summary(n_steps=20, min_hz=1.0, max_hz=9.0, mean_hz=5.0):
    return {"n_steps": n_steps, "min": min_hz, "max": max_hz, "mean": mean_hz}


# --- Receipt compilation: entries, rate_schedule_hz, same_step, target_compartment ---


def test_metadata_entries_adex_scalar_round_trip():
    metadata = {
        "poisson_drive": {
            "entries": [
                {
                    **_adex_drive(target_cell_types=["E"], rate_hz=4.0, seed=1),
                    "ext_lambda": 0.0032,
                },
                {
                    **_adex_drive(target_cell_types=["PV"], rate_hz=8.0, seed=2),
                    "ext_lambda": 0.0064,
                    "t_start_ms": 5.0,
                    "t_stop_ms": 25.0,
                    "target_layers": ["L4"],
                },
            ],
            "status": "stochastic_drive_applied",
        }
    }
    entries = compile_poisson_sources_from_signals_metadata(metadata)
    assert len(entries) == 2
    assert entries[0].targets == ("E",)
    assert entries[0].value == 4.0
    assert entries[0].seed == 1
    assert entries[0].schedule == (
        ("n_sources", 8),
        ("weight_nS", 2.5),
        ("mechanism", "ampa"),
        ("delay_ms", 2.0),
    )
    assert entries[1].targets == ("PV",)
    assert entries[1].value == 8.0
    assert entries[1].seed == 2
    assert dict(entries[1].schedule)["t_start_ms"] == 5.0
    assert dict(entries[1].schedule)["t_stop_ms"] == 25.0
    assert dict(entries[1].schedule)["target_layers"] == ("L4",)


def test_metadata_entries_with_rate_schedule_summary():
    summary = _schedule_summary(n_steps=40, min_hz=0.0, max_hz=6.0, mean_hz=3.0)
    entry_sched = _adex_drive(target_cell_types=["E"], seed=3)
    del entry_sched["rate_hz"]
    entry_sched["rate_schedule_hz"] = summary
    entry_sched["ext_lambda_mean"] = 0.0024

    entry_scalar = {
        **_adex_drive(target_cell_types=["SOM"], rate_hz=2.0, seed=4),
        "ext_lambda": 0.0016,
    }
    metadata = {
        "poisson_drive": {
            "entries": [entry_sched, entry_scalar],
            "status": "stochastic_drive_applied",
        }
    }
    entries = compile_poisson_sources_from_signals_metadata(metadata)
    assert [e.targets for e in entries] == [("E",), ("SOM",)]
    assert entries[0].value == 3.0
    assert entries[1].value == 2.0
    row = xsource_to_dict(entries[0])
    assert row["schedule"]["rate_schedule_hz"] == summary
    assert hash(entries[0]) == hash(entries[0])


def test_metadata_single_rate_schedule_summary():
    summary = _schedule_summary(n_steps=50, min_hz=1.0, max_hz=7.0, mean_hz=4.0)
    drive = _adex_drive()
    del drive["rate_hz"]
    drive["rate_schedule_hz"] = summary
    drive["ext_lambda_mean"] = 0.0032
    drive["status"] = "stochastic_drive_applied"
    (entry,) = compile_poisson_sources_from_signals_metadata({"poisson_drive": drive})
    assert entry.value == 4.0
    assert xsource_to_dict(entry)["schedule"]["rate_schedule_hz"] == summary


def test_metadata_preserves_same_step_and_target_compartment():
    same_step_meta = {
        "poisson_drive": {
            **_adex_drive(delay_ms=0.05),
            "same_step": True,
            "ext_lambda": 0.0032,
            "status": "stochastic_drive_applied",
        }
    }
    (same_entry,) = compile_poisson_sources_from_signals_metadata(same_step_meta)
    assert dict(same_entry.schedule)["same_step"] is True
    assert xsource_to_dict(same_entry)["schedule"]["same_step"] is True

    comp_meta = {
        "poisson_drive": {
            **_adex_drive(),
            "target_compartment": "dendrite",
            "ext_lambda": 0.0032,
            "status": "stochastic_drive_applied",
        }
    }
    (comp_entry,) = compile_poisson_sources_from_signals_metadata(comp_meta)
    assert dict(comp_entry.schedule)["target_compartment"] == "dendrite"
    assert xsource_to_dict(comp_entry)["schedule"]["target_compartment"] == "dendrite"


def test_compile_raw_rate_schedule_1d_and_2d():
    drive_1d = _adex_drive()
    del drive_1d["rate_hz"]
    drive_1d["rate_schedule_hz"] = np.array([2.0, 4.0, 6.0])
    (entry_1d,) = compile_poisson_sources(drive_1d, route="adex")
    assert entry_1d.value == pytest.approx(4.0)
    assert xsource_to_dict(entry_1d)["schedule"]["rate_schedule_hz"] == {
        "n_steps": 3,
        "min": 2.0,
        "max": 6.0,
        "mean": 4.0,
    }

    drive_2d = _adex_drive()
    del drive_2d["rate_hz"]
    drive_2d["rate_schedule_hz"] = np.array([[0.0, 4.0], [4.0, 8.0]])
    (entry_2d,) = compile_poisson_sources(drive_2d, route="adex")
    assert entry_2d.value == pytest.approx(4.0)
    assert xsource_to_dict(entry_2d)["schedule"]["rate_schedule_hz"]["n_steps"] == 2


@pytest.mark.parametrize(
    "bad_sched",
    [
        [],
        np.array([-1.0, 2.0]),
        np.array([1.0, float("nan")]),
        np.array([1.0, float("inf")]),
        np.array([True, False]),
        np.zeros((2, 2, 1)),
        "not_a_schedule",
        {"min": 1.0, "max": 2.0},
        {"n_steps": 0, "min": 1.0, "max": 2.0, "mean": 1.5},
        {"n_steps": True, "min": 1.0, "max": 2.0, "mean": 1.5},
        {"n_steps": 2, "min": 3.0, "max": 1.0, "mean": 2.0},
        {"n_steps": 2, "min": 1.0, "max": 2.0, "mean": float("nan")},
        {"n_steps": 2, "min": -1.0, "max": 2.0, "mean": 1.0},
        {"n_steps": 2, "min": 1.0, "max": 2.0, "mean": 1.5, "extra": 0},
    ],
)
def test_compile_bad_rate_schedule_refused(bad_sched):
    drive = _adex_drive()
    del drive["rate_hz"]
    drive["rate_schedule_hz"] = bad_sched
    with pytest.raises(ValueError, match="rate_schedule_hz"):
        compile_poisson_sources(drive, route="adex")


def test_compile_rate_hz_and_rate_schedule_together_refused():
    drive = _adex_drive(rate_schedule_hz=[1.0, 2.0])
    with pytest.raises(ValueError, match="in place of rate_hz"):
        compile_poisson_sources(drive, route="adex")


@pytest.mark.parametrize(
    "bad_recorded",
    [
        {"entries": [], "status": "stochastic_drive_applied"},
        {"entries": "not-a-list", "status": "stochastic_drive_applied"},
        {"entries": [123], "status": "stochastic_drive_applied"},
        {"entries": [_adex_drive()], "unexpected": 1},
    ],
)
def test_metadata_invalid_entries_refused(bad_recorded):
    with pytest.raises(ValueError):
        compile_poisson_sources_from_signals_metadata({"poisson_drive": bad_recorded})


# --- AdEx scalar raw-type validation ---


@pytest.mark.parametrize(
    "field,value",
    [
        ("n_sources", True),
        ("n_sources", False),
        ("n_sources", 3.0),
        ("n_sources", 3.7),
        ("n_sources", float("nan")),
        ("n_sources", float("inf")),
        ("n_sources", "4"),
        ("n_sources", 0),
        ("n_sources", -2),
        ("n_sources", None),
        ("rate_hz", True),
        ("rate_hz", False),
        ("rate_hz", "4.0"),
        ("rate_hz", None),
        ("rate_hz", float("nan")),
        ("rate_hz", float("inf")),
        ("rate_hz", -1.0),
        ("weight_nS", True),
        ("weight_nS", False),
        ("weight_nS", "1.0"),
        ("weight_nS", None),
        ("weight_nS", float("nan")),
        ("weight_nS", float("inf")),
        ("weight_nS", -0.1),
        ("mechanism", None),
        ("mechanism", ""),
        ("mechanism", "   "),
        ("mechanism", 123),
        ("delay_ms", True),
        ("delay_ms", False),
        ("delay_ms", "1.0"),
        ("delay_ms", None),
        ("delay_ms", float("nan")),
        ("delay_ms", float("inf")),
        ("delay_ms", -0.5),
        ("seed", True),
        ("seed", False),
        ("seed", 1.0),
        ("seed", 1.5),
        ("seed", "0"),
        ("seed", None),
        ("target_cell_types", [""]),
        ("target_cell_types", ["   "]),
        ("target_cell_types", [123]),
        ("target_cell_types", [None]),
        ("same_step", False),
        ("same_step", 1),
        ("same_step", "true"),
        ("target_compartment", ""),
        ("target_compartment", "   "),
        ("target_compartment", None),
        ("target_compartment", 1),
    ],
)
def test_compile_adex_scalar_bad_raw_types_refused(field, value):
    with pytest.raises(ValueError):
        compile_poisson_sources(_adex_drive(**{field: value}), route="adex")


def test_compile_adex_scalar_zero_boundary_values_allowed():
    (entry,) = compile_poisson_sources(
        _adex_drive(rate_hz=0.0, weight_nS=0.0, delay_ms=0.0), route="adex"
    )
    assert entry.value == 0.0
    assert dict(entry.schedule)["weight_nS"] == 0.0
    assert dict(entry.schedule)["delay_ms"] == 0.0


# --- Window-bound validation ---


@pytest.mark.parametrize(
    "start,stop",
    [
        (None, 10.0),
        (5.0, None),
        ("5.0", 10.0),
        (5.0, "10.0"),
        (True, 10.0),
        (float("nan"), 10.0),
        (5.0, float("inf")),
        (-1.0, 10.0),
        (10.0, 5.0),
        (5.0, 5.0),
    ],
)
def test_xsource_bad_window_bounds_raise_value_error(start, stop):
    sched = _adex_schedule(t_start_ms=start, t_stop_ms=stop)
    with pytest.raises(ValueError):
        XSource(kind="poisson", targets=("E",), value=4.0, unit="Hz", schedule=sched, seed=0)


@pytest.mark.parametrize(
    "extra",
    [
        {"t_start_ms": 5.0},
        {"t_stop_ms": 10.0},
        {"t_start_ms": None},
        {"t_stop_ms": None},
        {"t_start_ms": 5.0, "t_stop_ms": None},
        {"t_start_ms": None, "t_stop_ms": 10.0},
        {"t_start_ms": "5.0", "t_stop_ms": 10.0},
        {"t_start_ms": True, "t_stop_ms": 10.0},
        {"t_start_ms": float("nan"), "t_stop_ms": 10.0},
        {"t_start_ms": -1.0, "t_stop_ms": 10.0},
        {"t_start_ms": 10.0, "t_stop_ms": 5.0},
    ],
)
@pytest.mark.parametrize("grouped", [False, True])
def test_compile_adex_bad_window_bounds_raise_value_error(extra, grouped):
    drive = _adex_grouped_drive(**extra) if grouped else _adex_drive(**extra)
    with pytest.raises(ValueError):
        compile_poisson_sources(drive, route="adex")


def test_compile_adex_both_window_bounds_none_omitted():
    (entry,) = compile_poisson_sources(
        _adex_drive(t_start_ms=None, t_stop_ms=None), route="adex"
    )
    assert "t_start_ms" not in dict(entry.schedule)
    assert "t_stop_ms" not in dict(entry.schedule)


# --- n_sources validation across XSource and grouped AdEx ---


@pytest.mark.parametrize(
    "bad_n",
    [True, False, 3.0, 3.7, float("nan"), float("inf"), "4", 0, -1, None],
)
def test_xsource_and_grouped_n_sources_require_non_bool_int(bad_n):
    with pytest.raises(ValueError, match="n_sources"):
        XSource(
            kind="poisson",
            targets=("E",),
            value=4.0,
            unit="Hz",
            schedule=_adex_schedule(n_sources=bad_n),
            seed=0,
        )
    with pytest.raises(ValueError, match="n_sources"):
        compile_poisson_sources(_adex_grouped_drive(n_sources=bad_n), route="adex")


@pytest.mark.parametrize(
    "field,value",
    [
        ("weight_nS", "2.0"),
        ("weight_nS", True),
        ("mechanism", None),
        ("mechanism", "  "),
        ("delay_ms", -1.0),
        ("delay_ms", "2.0"),
    ],
)
def test_grouped_adex_bad_raw_tail_types_refused(field, value):
    with pytest.raises(ValueError):
        compile_poisson_sources(_adex_grouped_drive(**{field: value}), route="adex")


# --- XSource.__post_init__ invariants ---


def test_xsource_duplicate_schedule_keys_refused():
    with pytest.raises(ValueError, match="duplicate"):
        XSource(
            kind="poisson",
            targets=("all",),
            value=2.0,
            unit="Hz",
            schedule=(("amplitude", 1.0), ("amplitude", 2.0)),
            seed=0,
        )
    with pytest.raises(ValueError, match="duplicate"):
        XSource(
            kind="poisson",
            targets=("E",),
            value=4.0,
            unit="Hz",
            schedule=(*_adex_schedule(), ("delay_ms", 1.0)),
            seed=0,
        )


def test_xsource_empty_schedule_refused_while_none_allowed():
    ok = XSource(kind="poisson", targets=("all",), value=2.0, unit="Hz", schedule=None, seed=0)
    assert ok.schedule is None
    with pytest.raises(ValueError, match="empty"):
        XSource(kind="poisson", targets=("all",), value=2.0, unit="Hz", schedule=(), seed=0)


def test_xsource_negative_delay_refused_while_zero_allowed():
    ok = XSource(
        kind="poisson",
        targets=("E",),
        value=4.0,
        unit="Hz",
        schedule=_adex_schedule(delay_ms=0.0),
        seed=0,
    )
    assert dict(ok.schedule)["delay_ms"] == 0.0
    with pytest.raises(ValueError, match="delay_ms"):
        XSource(
            kind="poisson",
            targets=("E",),
            value=4.0,
            unit="Hz",
            schedule=_adex_schedule(delay_ms=-0.1),
            seed=0,
        )


@pytest.mark.parametrize(
    "bad_layers",
    [[], ["L4"], (), ("",), ("   ",), (1,), "L4", None],
)
def test_xsource_target_layers_validated(bad_layers):
    with pytest.raises(ValueError, match="target_layers"):
        XSource(
            kind="poisson",
            targets=("E",),
            value=4.0,
            unit="Hz",
            schedule=_adex_schedule(target_layers=bad_layers),
            seed=0,
        )


def test_xsource_target_layers_valid_tuple_allowed():
    src = XSource(
        kind="poisson",
        targets=("E",),
        value=4.0,
        unit="Hz",
        schedule=_adex_schedule(target_layers=("L2/3", "L4")),
        seed=0,
    )
    assert dict(src.schedule)["target_layers"] == ("L2/3", "L4")


@pytest.mark.parametrize("bad_same_step", [False, 1, "true", None])
def test_xsource_same_step_requires_true(bad_same_step):
    with pytest.raises(ValueError, match="same_step"):
        XSource(
            kind="poisson",
            targets=("E",),
            value=4.0,
            unit="Hz",
            schedule=_adex_schedule(same_step=bad_same_step),
            seed=0,
        )


@pytest.mark.parametrize("bad_comp", ["", "   ", None, 1])
def test_xsource_target_compartment_requires_non_empty_str(bad_comp):
    with pytest.raises(ValueError, match="target_compartment"):
        XSource(
            kind="poisson",
            targets=("E",),
            value=4.0,
            unit="Hz",
            schedule=_adex_schedule(target_compartment=bad_comp),
            seed=0,
        )


def test_xsource_opt_keys_require_adex_keys():
    with pytest.raises(ValueError, match="require"):
        XSource(
            kind="poisson",
            targets=("E",),
            value=4.0,
            unit="Hz",
            schedule=(("target_layers", ("L4",)),),
            seed=0,
        )
