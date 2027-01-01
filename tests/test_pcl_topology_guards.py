"""Red-first guard tests for jaxfne.pcl_topology validation and edge cases."""

from __future__ import annotations

import math

import numpy as np
import pytest

from jaxfne.emitters_lif import EVENT_SCAN_STATE_FIELDS, _SCAN_STATE_DTYPE
from jaxfne.pcl_topology import (
    EVENT_SCAN_RESET_THRESHOLD,
    EventScanBoundary,
    EventScanDrive,
    accumulate_shared_update,
    apply_event_scan_boundary,
    check_event_scan_boundary,
    check_event_scan_w_update,
    dvs_feed_arrays,
    dvs_feed_ranks,
    event_scan_events,
    event_scan_tables,
    inhibition_visit_order,
    local_inhibition_blocks,
    pcl_event_scan_boundary,
    pcl_grid_origins,
    resolve_local_inhibition,
    scan_inhibition_triplets,
    validate_footprint,
)


def _base_feed_kw(dt_ms: float = 0.5, n_steps: int = 2) -> dict:
    return dict(
        dt_ms=dt_ms,
        n_steps=n_steps,
        origins_x=[0],
        origins_y=[0],
        size=(2, 2),
        weights=np.ones((1, 2, 2, 2), dtype=np.float64),
        nx=1,
        ny=1,
        nd=1,
        t0_us=0,
    )


def _base_scan_tables_kw(**overrides) -> dict:
    kw = dict(
        nx=2,
        ny=1,
        nd=1,
        cx=1,
        cy=1,
        cd=1,
        origins_x=[0, 1],
        origins_y=[0],
        size=(1, 1),
        weights=np.zeros((1, 2, 1, 1), dtype=np.float64),
        c_cover={(0, 0): [(0, 0)], (1, 0): [(0, 0)]},
        c_ox=[0],
        c_oy=[0],
        c_size=(2, 1),
        c_weights=np.zeros((1, 2, 1, 1), dtype=np.float64),
        vw=2,
        vh=1,
        inhib_range=(0, 0),
    )
    kw.update(overrides)
    return kw


def _base_li_kw(**overrides) -> dict:
    kw = dict(
        v=np.array([0.0, 0.0]),
        adapt=np.array([0.0, 0.0]),
        t_last=np.array([0.0, 0.0]),
        t_spike=np.array([0.0, 0.0]),
        t_now=1.0,
        thr=1.0,
        inputs=np.array([[0.0, 0.0]]),
        inhib=np.zeros((2, 2)),
        tau_m=10.0,
        tau_adapt=10.0,
        delta_adapt=0.0,
        delta_rp=0.0,
        tau_rp=5.0,
        v_reset=0.0,
        neg_limit=-5.0,
        adaptive=False,
        rounds=1,
    )
    kw.update(overrides)
    return kw


def _make_state(n: int = 2) -> dict[str, np.ndarray]:
    state: dict[str, np.ndarray] = {}
    for field in EVENT_SCAN_STATE_FIELDS:
        dtype = _SCAN_STATE_DTYPE[field]
        state[field] = np.zeros((n,), dtype=dtype)
    return state


# H1: whole-microsecond dt_ms rounding (mirroring emitters_lif)
@pytest.mark.parametrize("dt_ms", [1.001, 1.003, 1.005, 1.007, 2.002])
def test_h1_whole_us_rounding_accepts_float_representable_values(dt_ms: float) -> None:
    assert dt_ms * 1000.0 != math.floor(dt_ms * 1000.0)
    t = np.array([0], dtype=np.int64)
    z = np.array([0], dtype=np.int64)
    cur, arr = dvs_feed_arrays(t, z, z, z, **_base_feed_kw(dt_ms=dt_ms, n_steps=2))
    assert cur.shape == (2, 1) and arr.shape == (2, 1)
    ev = event_scan_events(t, z, z, z, dt_ms=dt_ms, n_steps=2, vw=2, vh=2)
    assert ev.shape == (1, 4)


@pytest.mark.parametrize("dt_ms", [0.5005, 1e306, 10**400, float("inf"), float("nan")])
def test_h1_whole_us_rounding_rejects_bad_dt(dt_ms: float | int) -> None:
    t = np.array([0], dtype=np.int64)
    z = np.array([0], dtype=np.int64)
    with pytest.raises(ValueError, match="dt_ms"):
        dvs_feed_arrays(t, z, z, z, **_base_feed_kw(dt_ms=dt_ms, n_steps=2))
    with pytest.raises(ValueError, match="dt_ms"):
        event_scan_events(t, z, z, z, dt_ms=dt_ms, n_steps=2, vw=2, vh=2)


# H2: inhibition_visit_order sort key handles non-integer ranks and large integer ties
def test_h2_inhibition_visit_order_non_integer_and_large_int_ranks() -> None:
    blocks = {
        "members": np.array([[0, 1]], dtype=np.int64),
        "member_mask": np.array([[True, True]], dtype=bool),
        "cell_group": np.array([0, 0], dtype=np.int64),
    }
    ranks_frac = np.array([[0.4, 0.0]], dtype=np.float64)
    order_frac = inhibition_visit_order(ranks_frac, blocks)
    assert order_frac.tolist() == [[[1, 0]]]

    big = 10**18
    ranks_big = np.array([[big + 1, big]], dtype=np.int64)
    order_big = inhibition_visit_order(ranks_big, blocks)
    assert order_big.tolist() == [[[1, 0]]]

    ranks_tie = np.array([[big, big]], dtype=np.int64)
    order_tie = inhibition_visit_order(ranks_tie, blocks)
    assert order_tie.tolist() == [[[0, 1]]]


# H3: inhibition_visit_order validates member_mask bool dtype and members int dtype
def test_h3_inhibition_visit_order_validates_dtypes() -> None:
    ranks = np.array([[0.0, 1.0]], dtype=np.float64)
    bad_mask = {
        "members": np.array([[0, 1]], dtype=np.int64),
        "member_mask": np.array([[1, 1]], dtype=np.int64),
        "cell_group": np.array([0, 0], dtype=np.int64),
    }
    with pytest.raises(ValueError, match="member_mask"):
        inhibition_visit_order(ranks, bad_mask)

    bad_members = {
        "members": np.array([[0.0, 1.0]], dtype=np.float64),
        "member_mask": np.array([[True, True]], dtype=bool),
        "cell_group": np.array([0, 0], dtype=np.int64),
    }
    with pytest.raises(ValueError, match="members"):
        inhibition_visit_order(ranks, bad_members)

    bool_members = {
        "members": np.array([[False, True]], dtype=bool),
        "member_mask": np.array([[True, True]], dtype=bool),
        "cell_group": np.array([0, 0], dtype=np.int64),
    }
    with pytest.raises(ValueError, match="members"):
        inhibition_visit_order(ranks, bool_members)

    u64_members = {
        "members": np.array([[0, 2**63]], dtype=np.uint64),
        "member_mask": np.array([[True, True]], dtype=bool),
        "cell_group": np.array([0, 0], dtype=np.int64),
    }
    with pytest.raises(ValueError, match="member"):
        inhibition_visit_order(ranks, u64_members)


# H4: accumulate_shared_update validates shape[1], int non-bool groups, range, and non-empty
def test_h4_accumulate_shared_update_guards() -> None:
    shared = np.zeros((2, 3), dtype=np.float64)
    with pytest.raises(ValueError, match="disagree"):
        accumulate_shared_update(shared, [0, 1], np.zeros((2, 2)))
    with pytest.raises(ValueError, match="group_of_edge"):
        accumulate_shared_update(shared, np.array([0.0, 1.9]), np.zeros((2, 3)))
    with pytest.raises(ValueError, match="group_of_edge"):
        accumulate_shared_update(shared, np.array([False, True]), np.zeros((2, 3)))
    with pytest.raises(ValueError, match="group_of_edge"):
        accumulate_shared_update(shared, [0, 2], np.zeros((2, 3)))
    with pytest.raises(ValueError, match="group_of_edge"):
        accumulate_shared_update(shared, [-1, 0], np.zeros((2, 3)))
    with pytest.raises(ValueError, match="group_of_edge"):
        accumulate_shared_update(shared, [], np.zeros((0, 3)))
    with pytest.raises(ValueError, match="group_of_edge"):
        accumulate_shared_update(shared, np.array([0, 2**63], dtype=np.uint64), np.zeros((2, 3)))


# H5: resolve_local_inhibition checks dte < 0, t_now < spk, is_real_scalar, and finiteness
def test_h5_resolve_local_inhibition_guards() -> None:
    # dte < 0: cell 0 spikes and tries to inhibit cell 1 whose t_last is in the future
    with pytest.raises(ValueError, match="t_last"):
        resolve_local_inhibition(
            **_base_li_kw(
                t_last=np.array([0.0, 5.0]),
                inputs=np.array([[2.0, 0.0]]),
                t_now=1.0,
            )
        )
    # t_now < t_spike (when t_spike != 0)
    with pytest.raises(ValueError, match="t_spike"):
        resolve_local_inhibition(
            **_base_li_kw(
                t_spike=np.array([5.0, 0.0]),
                t_now=1.0,
            )
        )
    # Non-finite array and scalar checks
    with pytest.raises(ValueError, match="v"):
        resolve_local_inhibition(**_base_li_kw(v=np.array([np.nan, 0.0])))
    with pytest.raises(ValueError, match="inputs"):
        resolve_local_inhibition(**_base_li_kw(inputs=np.array([[np.inf, 0.0]])))
    with pytest.raises(ValueError, match="inhib"):
        resolve_local_inhibition(
            **_base_li_kw(inhib=np.array([[0.0, np.nan], [0.0, 0.0]]))
        )
    with pytest.raises(ValueError, match="delta_rp"):
        resolve_local_inhibition(**_base_li_kw(delta_rp=True))
    with pytest.raises(ValueError, match="thr"):
        resolve_local_inhibition(**_base_li_kw(thr=True))
    with pytest.raises(ValueError, match="v_reset"):
        resolve_local_inhibition(**_base_li_kw(v_reset=float("nan")))
    with pytest.raises(ValueError, match="neg_limit"):
        resolve_local_inhibition(**_base_li_kw(neg_limit=float("-inf")))
    with pytest.raises(ValueError, match="t_now"):
        resolve_local_inhibition(**_base_li_kw(t_now=float("nan")))
    with pytest.raises(ValueError, match="tau_adapt"):
        resolve_local_inhibition(**_base_li_kw(adaptive=True, tau_adapt=True))
    with pytest.raises(ValueError, match="delta_adapt"):
        resolve_local_inhibition(**_base_li_kw(adaptive=True, delta_adapt=float("inf")))


def test_h5_resolve_local_inhibition_preserves_zero_weight_ref_sub() -> None:
    # Pinned oracle quirk: subtracting refe + ada[e] during inhibition even at zero weight.
    res = resolve_local_inhibition(
        **_base_li_kw(
            v=np.array([0.0, 0.5]),
            t_last=np.array([1.0, 1.0]),
            t_spike=np.array([0.0, 1.0]),
            t_now=1.0,
            inputs=np.array([[2.0, 0.0]]),
            inhib=np.zeros((2, 2)),
            delta_rp=0.25,
            tau_rp=5.0,
        )
    )
    assert res["winners"].tolist() == [True, False]
    # Cell 1 was visited (0.5 - 0.25 = 0.25) AND inhibited at weight 0 (0.25 - 0.25 = 0.0).
    assert np.isclose(res["v_next"][1], 0.0)


# H6: _checked_feed_inputs (dvs_feed_arrays & dvs_feed_ranks)
def test_h6_feed_inputs_validate_ndim_dtype_and_origins() -> None:
    z = np.array([0], dtype=np.int64)
    kw = _base_feed_kw()
    with pytest.raises(ValueError, match="1-D"):
        dvs_feed_arrays(np.array([[0]], dtype=np.int64), z, z, z, **kw)
    with pytest.raises(ValueError, match="integers"):
        dvs_feed_arrays(np.array([0.0]), z, z, z, **kw)
    with pytest.raises(ValueError, match="integers"):
        dvs_feed_arrays(z, np.array([False]), z, z, **kw)
    with pytest.raises(ValueError, match="uint64"):
        dvs_feed_ranks(np.array([2**63], dtype=np.uint64), z, z, z, **kw)
    with pytest.raises(ValueError, match="origins_x"):
        dvs_feed_arrays(z, z, z, z, **{**kw, "origins_x": [0.5]})
    with pytest.raises(ValueError, match="origins_y"):
        dvs_feed_ranks(z, z, z, z, **{**kw, "origins_y": [True]})
    with pytest.raises(ValueError, match="origins_x"):
        dvs_feed_arrays(z, z, z, z, **{**kw, "origins_x": [float("nan")]})


def test_h6_dvs_feed_ranks_preserves_unfed_zero() -> None:
    # Pinned oracle quirk: unfed cells map to 0.0.
    ranks = dvs_feed_ranks(
        np.array([100], dtype=np.int64),
        np.array([0], dtype=np.int64),
        np.array([0], dtype=np.int64),
        np.array([0], dtype=np.int64),
        **_base_feed_kw(dt_ms=0.5, n_steps=2),
    )
    assert ranks.tolist() == [[100.0], [0.0]]


# M9: local_inhibition_blocks enforces 1-D integer non-bool arrays and non-bool weights
def test_m9_local_inhibition_blocks_guards() -> None:
    g = np.array([0, 0], dtype=np.int64)
    z = np.array([0], dtype=np.int64)
    o = np.array([1], dtype=np.int64)
    w = np.array([1.0], dtype=np.float64)
    with pytest.raises(ValueError, match="1-D"):
        local_inhibition_blocks(g, np.array([[0]], dtype=np.int64), o, w)
    with pytest.raises(ValueError, match="integers"):
        local_inhibition_blocks(g, np.array([0.0]), o, w)
    with pytest.raises(ValueError, match="integers"):
        local_inhibition_blocks(np.array([False, True]), z, o, w)
    with pytest.raises(ValueError, match="uint64"):
        local_inhibition_blocks(g, np.array([2**63], dtype=np.uint64), o, w)
    with pytest.raises(ValueError, match="real"):
        local_inhibition_blocks(g, z, o, np.array([True]))


# M10: uint64 -> int64 wraparound & bin subtraction overflow
def test_m10_uint64_and_bin_overflow_guards() -> None:
    big_u = np.array([2**63], dtype=np.uint64)
    z = np.array([0], dtype=np.int64)
    with pytest.raises(ValueError, match="uint64"):
        event_scan_events(big_u, z, z, z, dt_ms=0.5, n_steps=2, vw=2, vh=2)
    # Bin subtraction overflow: t_max=INT64_MAX, t0_us=0, n_steps=2, dt_ms=1.0
    max_i = np.array([np.iinfo(np.int64).max], dtype=np.int64)
    with pytest.raises(ValueError):
        dvs_feed_arrays(max_i, z, z, z, **_base_feed_kw(dt_ms=1.0, n_steps=2))
    with pytest.raises(ValueError):
        event_scan_events(max_i, z, z, z, dt_ms=1.0, n_steps=2, vw=2, vh=2)
    # Huge t0_us that would overflow int64 subtraction
    with pytest.raises(ValueError):
        event_scan_events(
            np.array([0], dtype=np.int64),
            z,
            z,
            z,
            dt_ms=1.0,
            n_steps=2,
            vw=2,
            vh=2,
            t0_us=10**25,
        )
    # EventScanDrive uint64 overflow in events and groups
    tables = event_scan_tables(**_base_scan_tables_kw())
    groups = np.array([0, 1, 2], dtype=np.int64)
    empty = np.zeros(0, dtype=np.int64)
    blocks = local_inhibition_blocks(groups, empty, empty, np.zeros(0))
    ev_u = np.array([[2**63, 0, 0, 0]], dtype=np.uint64)
    with pytest.raises(ValueError, match="uint64"):
        EventScanDrive(ev_u, tables, blocks, groups, dt_ms=0.5, n_steps=2)
    grp_u = np.array([0, 1, 2**63], dtype=np.uint64)
    ev_ok = np.array([[0, 0, 0, 0]], dtype=np.int64)
    with pytest.raises(ValueError, match="uint64"):
        EventScanDrive(ev_ok, tables, blocks, grp_u, dt_ms=0.5, n_steps=2)


# M11: c_cover requires 2-element non-str/bytes sequences of non-bool Integral, no duplicates
def test_m11_c_cover_guards() -> None:
    bad_covers = [
        {(0, 0): [(0, 0)], (1, 0): ["00"]},
        {(0, 0): [(0, 0)], (1, 0): [(0, 0, 0)]},
        {(0, 0): [(0, 0)], (1, 0): [(True, 0)]},
        {(0, 0): [(0, 0)], (1, 0): [(0.0, 0)]},
        {(0, 0): [(0, 0), (0, 0)], (1, 0): [(0, 0)]},
        {"00": [(0, 0)], (1, 0): [(0, 0)]},
        {(0, 0, 0): [(0, 0)], (1, 0): [(0, 0)]},
        {(False, 0): [(0, 0)], (1, 0): [(0, 0)]},
    ]
    for cov in bad_covers:
        with pytest.raises(ValueError, match="c_cover"):
            event_scan_tables(**_base_scan_tables_kw(c_cover=cov))


# M12: masked-out lateral_weights / topdown_weights are ignored (required by F4 regression test)
def test_m12_ignores_nonzero_out_of_window_weights() -> None:
    lat_self = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float64)
    tables_self = event_scan_tables(
        **_base_scan_tables_kw(
            inhib_range=(1, 0), lateral_on=True, lateral_weights=lat_self
        )
    )
    assert tables_self["lat_w"] is None
    lat_far = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
    tables_far = event_scan_tables(
        **_base_scan_tables_kw(
            inhib_range=(0, 0), lateral_on=True, lateral_weights=lat_far
        )
    )
    assert tables_far["lat_w"] is None
    td_out = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
    tables_td = event_scan_tables(
        **_base_scan_tables_kw(
            cx=2,
            c_ox=[0, 1],
            c_oy=[0],
            c_size=(1, 1),
            c_weights=np.zeros((1, 1, 1, 1), dtype=np.float64),
            c_cover={(0, 0): [(0, 0)], (1, 0): [(1, 0)]},
            topdown_on=True,
            topdown_weights=td_out,
        )
    )
    assert tables_td["td_w"] is None


# M13: scan_inhibition_triplets ignores diagonal entries (oracle initializes dense wi_s/wi_c)
def test_m13_scan_inhibition_triplets_skips_nonzero_diag() -> None:
    pre, post, mag = scan_inhibition_triplets(
        1, 1, 2, 1, 1, 2, 2,
        np.array([[0.5, 1.0], [2.0, 0.7]]),
        np.array([[0.3, 4.0], [5.0, 0.9]]),
    )
    assert bool((pre != post).all())
    assert mag.tolist() == [2.0, 1.0, 5.0, 4.0]


# M14: check_event_scan_boundary / apply_event_scan_boundary validate name str & field dtype
def test_m14_event_scan_boundary_type_guards() -> None:
    base = pcl_event_scan_boundary()
    # Pinned quirk: bool and np.bool_ allowed for flag field "CKH"
    for flag in (False, True, np.bool_(False)):
        reset = tuple((k, flag if k == "CKH" else v) for k, v in base.reset)
        check_event_scan_boundary(EventScanBoundary(base.carry, reset), label="t")

    # Non-string field name
    with pytest.raises(ValueError):
        check_event_scan_boundary(
            EventScanBoundary((123,) + base.carry[1:], base.reset), label="t"
        )
    # Bool for float field
    reset_bool_v = tuple((k, False if k == "V" else v) for k, v in base.reset)
    with pytest.raises(ValueError, match="V"):
        check_event_scan_boundary(EventScanBoundary(base.carry, reset_bool_v), label="t")
    # Bool for int field
    reset_bool_cnt = tuple((k, True if k == "CNT" else v) for k, v in base.reset)
    with pytest.raises(ValueError, match="CNT"):
        check_event_scan_boundary(EventScanBoundary(base.carry, reset_bool_cnt), label="t")
    # Float for int field
    reset_flt_cnt = tuple((k, 1.5 if k == "CNT" else v) for k, v in base.reset)
    with pytest.raises(ValueError, match="CNT"):
        check_event_scan_boundary(EventScanBoundary(base.carry, reset_flt_cnt), label="t")
    # Float/int for bool flag field "CKH"
    reset_int_ckh = tuple((k, 0 if k == "CKH" else v) for k, v in base.reset)
    with pytest.raises(ValueError, match="CKH"):
        check_event_scan_boundary(EventScanBoundary(base.carry, reset_int_ckh), label="t")
    # Int out of int32 range for CNT
    reset_oob_cnt = tuple((k, 2**32 if k == "CNT" else v) for k, v in base.reset)
    with pytest.raises(ValueError, match="CNT"):
        check_event_scan_boundary(EventScanBoundary(base.carry, reset_oob_cnt), label="t")
    # Valid apply works; mismatched state dtype kind fails
    state = _make_state(2)
    applied = apply_event_scan_boundary(
        state, base, v_thresh_pad=np.array([1.0, 1.0], dtype=np.float64)
    )
    assert applied["CKH"].dtype == np.bool_
    bad_state = dict(state, CNT=np.zeros((2,), dtype=np.float64))
    with pytest.raises(ValueError, match="CNT"):
        apply_event_scan_boundary(
            bad_state, base, v_thresh_pad=np.array([1.0, 1.0], dtype=np.float64)
        )
    # Narrower integer ref_dtype overflows on reset value that fits _SCAN_STATE_DTYPE
    reset_lup_big = tuple((k, 2**32 if k == "LUP" else v) for k, v in base.reset)
    narrow_state = dict(state, LUP=np.zeros((2,), dtype=np.int32))
    with pytest.raises(ValueError, match="LUP"):
        apply_event_scan_boundary(
            narrow_state,
            EventScanBoundary(base.carry, reset_lup_big),
            v_thresh_pad=np.array([1.0, 1.0], dtype=np.float64),
        )
    # Sanity check EVENT_SCAN_RESET_THRESHOLD only allowed on TH
    reset_bad_th = tuple(
        (k, EVENT_SCAN_RESET_THRESHOLD if k == "V" else v) for k, v in base.reset
    )
    with pytest.raises(ValueError, match="TH"):
        check_event_scan_boundary(EventScanBoundary(base.carry, reset_bad_th), label="t")


# M15: Sequence checks exclude (str, bytes, bytearray)
def test_m15_sequence_checks_exclude_bytes_and_bytearray() -> None:
    with pytest.raises(ValueError, match="size"):
        validate_footprint({"size": b"12"}, label="t")
    with pytest.raises(ValueError, match="size"):
        validate_footprint({"size": bytearray(b"12")}, label="t")
    with pytest.raises(ValueError, match="origins_x"):
        event_scan_tables(**_base_scan_tables_kw(nx=2, origins_x=b"01"))
    with pytest.raises(ValueError, match="origins_y"):
        event_scan_tables(**_base_scan_tables_kw(origins_y=bytearray(b"0")))
    with pytest.raises(ValueError, match="size"):
        event_scan_tables(**_base_scan_tables_kw(size=b"11"))
    with pytest.raises(ValueError, match="c_ox"):
        event_scan_tables(**_base_scan_tables_kw(c_ox=b"0"))
    with pytest.raises(ValueError, match="c_oy"):
        event_scan_tables(**_base_scan_tables_kw(c_oy=bytearray(b"0")))
    with pytest.raises(ValueError, match="c_size"):
        event_scan_tables(**_base_scan_tables_kw(c_size=b"21"))
    with pytest.raises(ValueError, match="inhib_range"):
        event_scan_tables(**_base_scan_tables_kw(inhib_range=b"00"))


# M16: EventScanDrive uses _scan_whole for ns/nc and wraps missing tables keys
def test_m16_event_scan_drive_tables_guards() -> None:
    tables = event_scan_tables(**_base_scan_tables_kw())
    groups = np.array([0, 1, 2], dtype=np.int64)
    empty = np.zeros(0, dtype=np.int64)
    blocks = local_inhibition_blocks(groups, empty, empty, np.zeros(0))
    ev = np.array([[0, 0, 0, 0]], dtype=np.int64)

    for bad_val in (True, 2.5, "2"):
        bad_t = dict(tables, ns=bad_val)
        with pytest.raises(ValueError, match="EventScanDrive"):
            EventScanDrive(ev, bad_t, blocks, groups, dt_ms=0.5, n_steps=2)

    pop = dict(
        mode="off",
        eLTP=0.0,
        eLTD=0.0,
        iLTP=0.0,
        iLTD=0.0,
        tau_ltp_us=10.0,
        tau_ltd_us=10.0,
        norm_factor=1.0,
        eta_inh=0.0,
    )
    w_upd = dict(
        rule="pcl_buffer_stdp",
        buffer_capacity=4,
        wi_s=np.zeros((1, 1)),
        wi_c=np.zeros((1, 1)),
        decay=np.zeros((3,)),
        simple=pop,
        complex=pop,
    )
    for missing_key in ("nd", "cd", "lat_on", "td_on"):
        bad_t = {k: v for k, v in tables.items() if k != missing_key}
        with pytest.raises(ValueError, match="EventScanDrive"):
            EventScanDrive(
                ev, bad_t, blocks, groups, dt_ms=0.5, n_steps=2, w_update=w_upd
            )
    with pytest.raises(ValueError, match="lat_on"):
        EventScanDrive(
            ev, dict(tables, lat_on=1), blocks, groups, dt_ms=0.5, n_steps=2, w_update=w_upd
        )


# Safe LOW guards
def test_low_guards_grid_origins_and_w_update_mode() -> None:
    for bad_n in (True, False, 2.5, -1):
        with pytest.raises(ValueError, match="pcl_grid_origins"):
            pcl_grid_origins(0, 4, 1, bad_n)  # type: ignore[arg-type]

    class _FakeMode:
        def __eq__(self, other: object) -> bool:
            return other == "off"

    pop = dict(
        mode=_FakeMode(),
        eLTP=0.0,
        eLTD=0.0,
        iLTP=0.0,
        iLTD=0.0,
        tau_ltp_us=10.0,
        tau_ltd_us=10.0,
        norm_factor=1.0,
        eta_inh=0.0,
    )
    w_upd = dict(
        rule="pcl_buffer_stdp",
        buffer_capacity=4,
        wi_s=np.zeros((1, 1)),
        wi_c=np.zeros((1, 1)),
        decay=np.zeros((2,)),
        simple=pop,
        complex=dict(pop, mode="off"),
    )
    with pytest.raises(ValueError, match="mode"):
        check_event_scan_w_update(
            w_upd, 2, nd=1, cd=1, lateral_on=False, topdown_on=False, label="t"
        )
