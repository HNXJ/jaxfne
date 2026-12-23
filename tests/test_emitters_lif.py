"""PCL LIF core kernel (jaxfne/emitters_lif.py): single-cell trajectory, floor, refractory, hook, refusals."""

from __future__ import annotations

import math

import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne.emitters_lif import (
    LIF_CELL_TYPE_DEFAULTS,
    lif_step,
    make_lif_params,
    simulate_lif_edge,
)


_LIF_FLOAT_FIELDS = (
    "tau_m_ms", "v_thresh_mV", "v_reset_mV", "v_min_mV", "eta_rp_mV",
    "tau_rp_ms", "tau_sra_ms", "delta_sra_mV", "tau_syn_ms",
)


def _as_f32(params):
    """Cast every float column of a LIFParams to float32 (labels untouched)."""
    return params._replace(
        **{f: jnp.asarray(getattr(params, f), jnp.float32) for f in _LIF_FLOAT_FIELDS}
    )


def _simple_f32():
    return _as_f32(make_lif_params(("simple",)))


def test_defaults_match_port_spec():
    d = LIF_CELL_TYPE_DEFAULTS["simple"]
    assert (d["tau_m_ms"], d["v_thresh_mV"], d["v_reset_mV"], d["v_min_mV"]) == (18.0, 10.0, -10.0, -20.0)
    assert (d["eta_rp_mV"], d["tau_rp_ms"]) == (10.0, 5.0)
    d = LIF_CELL_TYPE_DEFAULTS["complex"]
    assert (d["tau_m_ms"], d["v_thresh_mV"], d["v_reset_mV"], d["v_min_mV"]) == (50.0, 3.0, -10.0, -20.0)
    assert d["delta_sra_mV"] == 0.0


def test_make_lif_params_refusals():
    try:
        make_lif_params(("pyramidal",))
    except ValueError:
        pass
    else:
        raise AssertionError("unknown cell type must raise")
    try:
        make_lif_params(("simple",), {"simple": {"no_such_field": 1.0}})
    except ValueError:
        pass
    else:
        raise AssertionError("unknown field must raise")
    try:
        make_lif_params(("simple",), {"complex": {"tau_m_ms": 9.0}})
    except ValueError:
        pass
    else:
        raise AssertionError("override for absent type must raise")


def test_tau_syn_default_zero_means_unfiltered():
    """Absent tau_syn_ms defaults to 0 (the delta-summing path, unchanged)."""
    assert float(LIF_CELL_TYPE_DEFAULTS["simple"]["tau_syn_ms"]) == 0.0
    assert float(LIF_CELL_TYPE_DEFAULTS["complex"]["tau_syn_ms"]) == 0.0
    p = _simple_f32()
    assert bool((np.asarray(p.tau_syn_ms) == 0.0).all())


def _tau_drive_3x2():
    I_ext = np.zeros((3, 2), np.float32)
    I_ext[0, 0] = 30.0
    I_ext[1, 0] = 30.0
    return I_ext


def _tau_edge_kw(weight):
    return dict(
        n_steps=3, dt_ms=0.5,
        edge_pre=np.array([0]), edge_post=np.array([1]),
        edge_weight=np.array([weight]), edge_delay_steps=np.array([1]),
        I_ext_pA=jnp.asarray(_tau_drive_3x2()),
    )


def _simple_f32_two():
    return _as_f32(make_lif_params(("simple", "simple")))


def test_tau_syn_filter_decay_form():
    """G-TAUSYN decay form: a delta arrival sums fully, then decays as exp(-dt/tau_syn).

    Weight-4 arrivals at steps 1, 2 (cell 0 spikes steps 0, 1; delay 1):
    g_1 = 4.0, g_2 = 4.0*exp(-1) + 4.0, V_2 = V_1*exp(-dt/tau_m) + g_2.
    """
    p = _as_f32(make_lif_params(("simple", "simple"),
                                {"simple": {"tau_syn_ms": 0.5}}))
    out = simulate_lif_edge(p, **_tau_edge_kw(4.0), record_v=True)
    spk = np.asarray(out["spikes"])
    assert spk[:, 0].tolist() == [True, True, False]
    assert not bool(spk[:, 1].any())
    assert abs(float(out["V_mV"][1, 1]) - 4.0) < 1e-6
    want = (4.0 * math.exp(-0.5 / 18.0) + 4.0 * math.exp(-1.0) + 4.0)
    assert abs(float(out["V_mV"][2, 1]) - want) < 1e-5, (float(out["V_mV"][2, 1]), want)


def test_tau_syn_changes_spikes_at_fixed_seed():
    """The filter is consumed by the kernel: same seed, spikes differ."""
    kw = _tau_edge_kw(5.0)
    base = simulate_lif_edge(_simple_f32_two(), **kw)
    filt = simulate_lif_edge(
        _as_f32(make_lif_params(("simple", "simple"),
                                {"simple": {"tau_syn_ms": 0.5}})), **kw)
    assert not bool(np.asarray(base["spikes"])[:, 1].any()), "delta path stays silent"
    assert bool(np.asarray(filt["spikes"])[2, 1]), "filtered path spikes step 2"
    assert bool((np.asarray(base["spikes"]) != np.asarray(filt["spikes"])).any())


def test_tau_syn_refusals_name_the_field():
    """Declared tau_syn_ms must be a finite number > 0 in ms (fail-closed)."""
    for bad in (0.0, -1.0, float("nan"), float("inf"), "0.5", True, None):
        try:
            make_lif_params(("simple",), {"simple": {"tau_syn_ms": bad}})
        except ValueError as exc:
            assert "finite number > 0" in str(exc), str(exc)
        else:
            raise AssertionError(f"tau_syn_ms={bad!r} must raise")


def test_tau_syn_tensor_override_constructs_and_refuses():
    """Tensor-route plumbing carries tau_syn_ms per triple, fail-closed."""
    from jaxfne.emitters_lif import lif_network_params_from_labels

    p = lif_network_params_from_labels(
        ("E",), lif_overrides={"E": {"tau_syn_ms": 0.5}})
    assert abs(float(np.asarray(p.tau_syn_ms)[0]) - 0.5) < 1e-12
    for bad in (0.0, -2.0, float("nan"), float("inf")):
        try:
            lif_network_params_from_labels(
                ("E",), lif_overrides={"E": {"tau_syn_ms": bad}})
        except ValueError as exc:
            assert "finite number > 0" in str(exc), str(exc)
        else:
            raise AssertionError(f"tau_syn_ms={bad!r} must raise")


def test_membrane_decay_closed_form():
    p = _simple_f32()
    out = simulate_lif_edge(p, n_steps=10, dt_ms=0.5, V0_mV=jnp.array([5.0], jnp.float32))
    got = float(out["V"][0])
    want = 5.0 * math.exp(-5.0 / 18.0)
    assert abs(got - want) < 1e-5, (got, want)
    assert not bool(out["spikes"].any())


def test_input_adds_weight_and_floor():
    p = _simple_f32()
    out = simulate_lif_edge(
        p, n_steps=1, dt_ms=0.5,
        I_ext_pA=jnp.array([[7.0]], jnp.float32),
    )
    assert abs(float(out["V"][0]) - 7.0) < 1e-6
    out = simulate_lif_edge(
        p, n_steps=1, dt_ms=0.5,
        I_ext_pA=jnp.array([[-50.0]], jnp.float32),
    )
    assert float(out["V"][0]) == -20.0  # v_min floor, Neuron.cpp:26
    assert not bool(out["spikes"].any())


def test_refractory_subtraction_per_arrival():
    p = _simple_f32()
    V = jnp.array([-10.0], jnp.float32)  # just spiked and reset
    A = jnp.array([0.0], jnp.float32)
    t_last = jnp.array([0.0], jnp.float32)
    (V1, A1, t1), spk = lif_step((V, A, t_last), jnp.array([0.0]), jnp.array([1.0]),
                                 0.5, p, 0.5)
    want = float(-10.0 * math.exp(-0.5 / 18.0) - 10.0 * math.exp(-0.5 / 5.0))
    assert abs(float(V1[0]) - want) < 1e-5, (float(V1[0]), want)
    assert not bool(spk[0])
    # No arrival: decay only, no refractory subtraction (event-driven C++ does nothing).
    (V2, _, _), _ = lif_step((V, A, t_last), jnp.array([0.0]), jnp.array([0.0]),
                             0.5, p, 0.5)
    assert abs(float(V2[0]) - float(-10.0 * math.exp(-0.5 / 18.0))) < 1e-6


def test_threshold_reset_and_adaptation_increment():
    p = _as_f32(make_lif_params(("simple",), {"simple": {"delta_sra_mV": 2.0}}))
    V = jnp.array([9.0], jnp.float32)
    A = jnp.array([0.0], jnp.float32)
    t_last = jnp.array([-1.0e30], jnp.float32)
    (V1, A1, t1), spk = lif_step((V, A, t_last), jnp.array([2.0]), jnp.array([1.0]),
                                 0.5, p, 0.5)
    assert bool(spk[0])
    assert float(V1[0]) == -10.0  # reset
    assert abs(float(A1[0]) - 2.0) < 1e-6  # spike-rate adaptation increment
    assert float(t1[0]) == 0.5


def test_delayed_drive_spikes_postsynaptic_cell():
    p = _as_f32(make_lif_params(("simple", "simple")))
    I_ext = np.zeros((3, 2), np.float32)
    I_ext[0, 0] = 30.0
    out = simulate_lif_edge(
        p, n_steps=3, dt_ms=0.5,
        edge_pre=np.array([0]), edge_post=np.array([1]),
        edge_weight=np.array([12.0]), edge_delay_steps=np.array([1]),
        I_ext_pA=jnp.asarray(I_ext),
    )
    spk = np.asarray(out["spikes"])
    assert spk[0, 0] and not spk[0, 1]
    assert spk[1, 1], spk  # 12 mV arrival crosses threshold 10
    assert not spk[1, 0]


def test_rule_hook_context_and_static_weights():
    from jaxfne.hdp_rule import (
        HDPRuleDescriptor,
        HDPRuleUpdate,
        list_registered_hdp_rules,
        register_hdp_rule,
    )

    seen = []

    def _probe(ctx):
        # Shapes and pre_sp presence are static (visible at trace time); the
        # per-step invocation itself is proven numerically via H_final below
        # (lax.scan traces body once, so a call counter would read 1).
        seen.append((int(ctx.n_neurons), float(ctx.dt), tuple(ctx.pre.shape),
                     tuple(ctx.post.shape), tuple(ctx.spikes.shape),
                     ctx.pre_sp is not None))
        return HDPRuleUpdate(dH=jnp.full_like(ctx.H, 0.4),
                             d_theta={"edge_weight": jnp.zeros_like(ctx.w)})

    name = "test_lif_probe_hook"
    if name not in list_registered_hdp_rules():
        register_hdp_rule(
            HDPRuleDescriptor(name=name, h_coords=("H",), theta_targets=("edge_weight",),
                              scope="node", default_params={}),
            _probe,
        )
    p = _simple_f32()
    w0 = np.array([5.0])
    out = simulate_lif_edge(
        p, n_steps=3, dt_ms=0.5,
        edge_pre=np.array([0]), edge_post=np.array([0]),
        edge_weight=w0, edge_delay_steps=np.array([1]),
        hdp_rule=name,
    )
    assert len(seen) == 1, seen
    n, dt, pre_sh, post_sh, spk_sh, has_pre_sp = seen[0]
    assert (n, pre_sh, post_sh, spk_sh, has_pre_sp) == (1, (1,), (1,), (1,), True)
    assert abs(dt - 0.5) < 1e-12
    assert float(np.asarray(out["w_final"])[0]) == 5.0  # zero drive: weights static
    # dH = 0.4/ms integrated every step: H = 1 + 3 * 0.5 * 0.4 proves the rule
    # observed all three steps.
    assert abs(float(np.asarray(out["H_final"])[0]) - 1.6) < 1e-6


def test_kernel_refusals():
    p = _simple_f32()
    bad = [
        dict(n_steps=0, dt_ms=0.5),
        dict(n_steps=3, dt_ms=0.0),
        dict(n_steps=3, dt_ms=-0.5),
    ]
    for kw in bad:
        try:
            simulate_lif_edge(p, **kw)
        except ValueError:
            pass
        else:
            raise AssertionError(f"must refuse {kw}")
    try:
        simulate_lif_edge(p, n_steps=2, dt_ms=0.5, edge_pre=np.array([0, 0]),
                          edge_post=np.array([0]), edge_weight=np.array([1.0]),
                          edge_delay_steps=np.array([1]))
    except ValueError:
        pass
    else:
        raise AssertionError("ragged edge arrays must raise")
    try:
        simulate_lif_edge(p, n_steps=2, dt_ms=0.5, edge_pre=np.array([0]),
                          edge_post=np.array([0]), edge_weight=np.array([1.0]),
                          edge_delay_steps=np.array([0]))
    except ValueError:
        pass
    else:
        raise AssertionError("delay < 1 must raise")
    try:
        simulate_lif_edge(p, n_steps=2, dt_ms=0.5, hdp_rule="no_such_rule")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown hdp_rule must raise")
    try:
        simulate_lif_edge(p, n_steps=2, dt_ms=0.5, hdp_rule_params={"eta": 1.0})
    except ValueError:
        pass
    else:
        raise AssertionError("rule params without a rule must raise")


def test_grouped_cap_resolves_winners_per_position():
    """Fail-first for Gap 2: the same-step cap competes per position group.

    Four cells at two retinotopic positions, all above threshold: rounds=1
    keeps the first crosser of each group in the declared visit order
    (oracle SpikingNetwork.cpp:671-681 ascending depth visit).
    """
    p = _simple_f32()
    state = (jnp.zeros(4, jnp.float32), jnp.zeros(4, jnp.float32),
             jnp.full(4, -1.0e30, jnp.float32))
    drive = jnp.full(4, 60.0, jnp.float32)
    no_arr = jnp.zeros(4, jnp.float32)
    groups = jnp.array([0, 0, 1, 1])
    _, asc = lif_step(state, drive, no_arr, 0.5, p, 0.5,
                      cap_rounds=1, cap_groups=groups)
    assert [bool(s) for s in asc] == [True, False, True, False]
    _, desc = lif_step(state, drive, no_arr, 0.5, p, 0.5,
                       cap_rounds=1, cap_order="descending",
                       cap_groups=groups)
    assert [bool(s) for s in desc] == [False, True, False, True]
    _, two = lif_step(state, drive, no_arr, 0.5, p, 0.5,
                      cap_rounds=2, cap_groups=jnp.array([0, 0, 0, 1]))
    assert [bool(s) for s in two] == [True, True, False, True]
    # No groups: the whole-population cap (one winner total), unchanged.
    _, whole = lif_step(state, drive, no_arr, 0.5, p, 0.5, cap_rounds=1)
    assert [bool(s) for s in whole] == [True, False, False, False]


def test_feed_current_and_arrivals_carry_oracle_refractory_term():
    """Fail-first for Gap 3 feed: the DVS cover-table feed is part of x.

    ``feed_current``/``feed_arrivals`` are the per-step summed weights and
    event counts of the binned DVS feed. Each fed event subtracts one R + A,
    exactly like an edge arrival (oracle ``excite_simple``,
    ``pcl_event_ref.py:226-238``); the sustained ``I_ext`` channel stays
    bare current (no arrivals), so Gap-1 drive numerics are untouched.
    """
    p = _simple_f32()
    # Step 0 forces a spike (V -> reset, t_last stamped); step 1 probes
    # the feed with the refractory transient active.
    drive = jnp.array([[30.0], [0.0]], jnp.float32)
    feed_i = jnp.array([[0.0], [6.0]], jnp.float32)
    feed_n = jnp.array([[0.0], [1.0]], jnp.float32)
    fed = simulate_lif_edge(
        p, n_steps=2, dt_ms=0.5, I_ext_pA=drive,
        feed_current=feed_i, feed_arrivals=feed_n, record_v=True,
    )
    assert [bool(s) for s in fed["spikes"][:, 0]] == [True, False]
    r_half_ms = 10.0 * math.exp(-0.5 / 5.0)
    decayed_reset = -10.0 * math.exp(-0.5 / 18.0)
    assert abs(float(fed["V_mV"][1, 0]) - (decayed_reset + 6.0 - r_half_ms)) < 1e-4
    # Same current with no arrivals: bare current, no R + A subtraction.
    bare = simulate_lif_edge(
        p, n_steps=2, dt_ms=0.5, I_ext_pA=drive,
        feed_current=feed_i, feed_arrivals=jnp.zeros_like(feed_n),
        record_v=True,
    )
    assert abs(float(bare["V_mV"][1, 0]) - (decayed_reset + 6.0)) < 1e-6
    # And the historical I_ext-only path matches the zero-arrival feed path.
    hist = simulate_lif_edge(p, n_steps=2, dt_ms=0.5, I_ext_pA=drive + feed_i)
    assert bool((hist["spikes"] == bare["spikes"]).all())
    assert abs(float(hist["V"][0]) - float(bare["V"][0])) < 1e-6


def test_event_order_cascade_matches_oracle_per_event_winners():
    """Fail-first for the event-order intra-step fixed point.

    Two same-bin events at one position, each crossing on its own: the
    earlier event feeds cell 1, the later feeds cell 0, and mutual local
    inhibition (8 mV) suppresses the later candidate. The oracle resolves
    per event in ascending index (``pcl_event_ref.py:663-697``), so cell 1
    spikes and inhibits cell 0 before its event resolves; the whole-step
    cap instead keeps the ascending cell. The cascade must match the
    oracle's winner, not the cap's.
    """
    from jaxfne.pcl_topology import local_inhibition_blocks

    p = _as_f32(make_lif_params(("simple", "simple")))
    groups = np.array([0, 0], dtype=np.int64)
    blocks = local_inhibition_blocks(
        groups,
        li_pre=np.array([1, 0]), li_post=np.array([0, 1]),
        li_weight=np.array([8.0, 8.0]),
    )
    feed_i = jnp.array([[12.0, 12.0]], jnp.float32)
    feed_n = jnp.array([[1.0, 1.0]], jnp.float32)
    # Cell 1's event is earlier (100 us), cell 0's later (300 us).
    visit = np.zeros((1, 1, 2), dtype=np.int32)
    visit[0, 0, :] = [1, 0]
    out = simulate_lif_edge(
        p, n_steps=1, dt_ms=0.5,
        feed_current=feed_i, feed_arrivals=feed_n,
        local_inhibition_rounds=1,
        local_inhibition_groups=jnp.asarray(groups),
        local_inhibition_resolution="event_order",
        local_inhibition_blocks=blocks,
        local_inhibition_visit_order=jnp.asarray(visit),
    )
    assert [bool(s) for s in out["spikes"][0]] == [False, True]
    assert abs(float(out["V"][0]) - 4.0) < 1e-4
    assert abs(float(out["V"][1]) - (-10.0)) < 1e-6
    # The whole-step cap on the same input keeps the ascending cell.
    capped = simulate_lif_edge(
        p, n_steps=1, dt_ms=0.5,
        feed_current=feed_i, feed_arrivals=feed_n,
        local_inhibition_rounds=1,
        local_inhibition_groups=jnp.asarray(groups),
    )
    assert [bool(s) for s in capped["spikes"][0]] == [True, False]
    # The oracle primitives in event order pick the same winner: cell 1's
    # event resolves first and its inhibition holds cell 0 down.
    pytest.importorskip("h5py", reason="the PCL oracle reads HDF5 event files")
    from artifacts.etudes.papers.pcl.port import pcl_event_ref as oracle

    ref = oracle.PCLEventRef(directory=None, learning=False)
    c0, c1 = oracle.Cell(thr=10.0), oracle.Cell(thr=10.0)
    assert oracle.excite_simple(c1, ref.scfg, 100, 12.0) is True
    oracle.inhibit_simple(c0, ref.scfg, 100, 8.0)
    assert oracle.excite_simple(c0, ref.scfg, 300, 12.0) is False


def test_event_order_refusals_name_the_channel():
    """Every event-order parameter changes the realized object or is refused."""
    from jaxfne.pcl_topology import local_inhibition_blocks

    p = _as_f32(make_lif_params(("simple", "simple")))
    groups = jnp.asarray(np.array([0, 0]))
    blocks = local_inhibition_blocks(
        np.array([0, 0]),
        li_pre=np.array([1]), li_post=np.array([0]),
        li_weight=np.array([8.0]),
    )
    visit = jnp.asarray(np.array([[[1, 0]]], dtype=np.int32))
    good = dict(
        n_steps=1, dt_ms=0.5,
        feed_current=jnp.zeros((1, 2), jnp.float32),
        feed_arrivals=jnp.zeros((1, 2), jnp.float32),
        local_inhibition_rounds=1, local_inhibition_groups=groups,
        local_inhibition_resolution="event_order",
        local_inhibition_blocks=blocks,
        local_inhibition_visit_order=visit,
    )
    simulate_lif_edge(p, **good)  # must not raise
    bads = [
        {"local_inhibition_resolution": "per_event"},
        {"local_inhibition_resolution": "whole_step",
         "local_inhibition_blocks": blocks},
        {"local_inhibition_resolution": "whole_step",
         "local_inhibition_visit_order": visit},
        {"local_inhibition_resolution": "event_order",
         "local_inhibition_rounds": None},
        {"local_inhibition_resolution": "event_order",
         "local_inhibition_groups": None},
        {"local_inhibition_resolution": "event_order",
         "local_inhibition_blocks": None},
        {"local_inhibition_resolution": "event_order",
         "local_inhibition_visit_order": None},
        {"local_inhibition_resolution": "event_order",
         "local_inhibition_order": "descending"},
        {"local_inhibition_resolution": "event_order",
         "local_inhibition_visit_order": jnp.zeros((1, 1, 2), np.int32)},
    ]
    for kw in bads:
        cfg = dict(good)
        cfg.update(kw)
        try:
            simulate_lif_edge(p, **cfg)
        except (ValueError, TypeError):
            pass
        else:
            raise AssertionError(f"{sorted(kw)} must raise")
    neg = dict(blocks)
    neg["weights"] = -np.asarray(blocks["weights"])
    cfg = dict(good, local_inhibition_blocks=neg)
    try:
        simulate_lif_edge(p, **cfg)
    except ValueError:
        pass
    else:
        raise AssertionError("negative block magnitudes must raise")
    # Explicit whole-step spells the default: identical spikes.
    a = simulate_lif_edge(
        p, n_steps=1, dt_ms=0.5,
        feed_current=jnp.full((1, 2), 12.0, jnp.float32),
        feed_arrivals=jnp.ones((1, 2), jnp.float32),
        local_inhibition_rounds=1, local_inhibition_groups=groups)
    b = simulate_lif_edge(
        p, n_steps=1, dt_ms=0.5,
        feed_current=jnp.full((1, 2), 12.0, jnp.float32),
        feed_arrivals=jnp.ones((1, 2), jnp.float32),
        local_inhibition_rounds=1, local_inhibition_groups=groups,
        local_inhibition_resolution="whole_step")
    assert bool((np.asarray(a["spikes"]) == np.asarray(b["spikes"])).all())


def test_event_scan_matches_oracle_event_for_event():
    """Fail-first for the event-scan intra-step fixed point.

    Three same-bin events at one two-cell position: e1 (100 us, polarity 0)
    feeds cell 1 over threshold, e2 (200 us, polarity 1) feeds cell 0 while
    still suppressed, e3 (300 us, polarity 1) feeds cell 0 over threshold.
    Mutual local inhibition is 8 mV. The oracle resolves per event in
    ascending index (``pcl_event_ref.py:663-697``): cell 1 spikes at 100 us
    and holds cell 0 down through e2, then cell 0 spikes at 300 us. The
    event-order rounds cascade instead keeps only the ascending winner, so
    the scan must match the oracle's two spikes, not the cascade's one.
    """
    from jaxfne.pcl_topology import (
        event_scan_events,
        event_scan_tables,
        local_inhibition_blocks,
    )

    w_s = np.zeros((2, 2, 1, 1), dtype=np.float64)
    w_s[1, 0, 0, 0] = 12.0
    w_s[0, 1, 0, 0] = 12.0
    tables = event_scan_tables(
        nx=1, ny=1, nd=2, cx=1, cy=1, cd=1,
        origins_x=[2.0], origins_y=[2.0], size=(1, 1), weights=w_s,
        c_cover={(0, 0): [(0, 0)]}, c_ox=[0], c_oy=[0], c_size=(1, 1),
        c_weights=np.zeros((1, 1, 1, 2), dtype=np.float64),
        vw=4, vh=4, inhib_range=(0, 0),
    )
    events = event_scan_events(
        np.array([100, 200, 300]), np.array([2, 2, 2]),
        np.array([2, 2, 2]), np.array([0, 1, 1]),
        dt_ms=0.5, n_steps=1, vw=4, vh=4,
    )
    p = _as_f32(make_lif_params(("simple", "simple", "complex")))
    groups = np.array([0, 0, 1], dtype=np.int64)
    blocks = local_inhibition_blocks(
        groups,
        li_pre=np.array([1, 0]), li_post=np.array([0, 1]),
        li_weight=np.array([8.0, 8.0]),
    )
    out = simulate_lif_edge(
        p, n_steps=1, dt_ms=0.5,
        local_inhibition_groups=jnp.asarray(groups),
        local_inhibition_resolution="event_scan",
        local_inhibition_blocks=blocks,
        event_scan_events=events,
        event_scan_tables=tables,
    )
    assert [bool(s) for s in out["spikes"][0]] == [True, True, False]
    assert [int(round(float(t) * 1000)) for t in out["t_last"][:2]] == [300, 100]
    # The oracle primitives in event order pick the same spikes: cell 1 at
    # 100 us (holding cell 0 down), then cell 0 at 300 us.
    pytest.importorskip("h5py", reason="the PCL oracle reads HDF5 event files")
    from artifacts.etudes.papers.pcl.port import pcl_event_ref as oracle

    ref = oracle.PCLEventRef(directory=None, learning=False)
    c0, c1 = oracle.Cell(thr=10.0), oracle.Cell(thr=10.0)
    assert oracle.excite_simple(c0, ref.scfg, 100, 0.0) is False
    assert oracle.excite_simple(c1, ref.scfg, 100, 12.0) is True
    oracle.inhibit_simple(c0, ref.scfg, 100, 8.0)
    assert oracle.excite_simple(c0, ref.scfg, 200, 12.0) is False
    assert oracle.excite_simple(c1, ref.scfg, 200, 0.0) is False
    assert oracle.excite_simple(c0, ref.scfg, 300, 12.0) is True
    oracle.inhibit_simple(c1, ref.scfg, 300, 8.0)
    assert oracle.excite_simple(c1, ref.scfg, 300, 0.0) is False
    assert [c0.spikes, c1.spikes] == [[300], [100]]
    for got, want in zip(
        [float(out["V"][0]), float(out["V"][1])], [c0.V, c1.V]
    ):
        assert got == pytest.approx(want, rel=1e-9)
    # The event-order cascade on the same binned input keeps only the
    # ascending winner: one spike, not the oracle's two.
    visit = np.zeros((1, 2, 2), dtype=np.int32)
    visit[0, 0, :] = [0, 1]
    visit[0, 1, :] = [0, -1]
    capped = simulate_lif_edge(
        p, n_steps=1, dt_ms=0.5,
        feed_current=jnp.array([[24.0, 12.0, 0.0]], jnp.float32),
        feed_arrivals=jnp.array([[3.0, 3.0, 0.0]], jnp.float32),
        local_inhibition_rounds=1,
        local_inhibition_groups=jnp.asarray(groups),
        local_inhibition_resolution="event_order",
        local_inhibition_blocks=blocks,
        local_inhibition_visit_order=jnp.asarray(visit),
    )
    assert [bool(s) for s in capped["spikes"][0]] == [True, False, False]


def _spike_chain_fixture():
    """One simple cell driven by four same-pixel events, each forwarded to one complex cell.

    Simple weight 40 mV is far above the 10 mV simple threshold, so every event
    spikes the simple cell (reset to -10 mV; refractory 10 mV at tau_rp 5 ms
    moves the next crossing by well under a millivolt). Forward weight 40 mV is
    far above the 3 mV complex threshold, so each simple spike spikes the
    complex cell at the same event time.
    """
    from jaxfne.pcl_topology import (
        event_scan_events,
        event_scan_tables,
        local_inhibition_blocks,
    )

    w_s = np.zeros((1, 2, 1, 1), dtype=np.float64)
    w_s[0, 0, 0, 0] = 40.0
    tables = event_scan_tables(
        nx=1, ny=1, nd=1, cx=1, cy=1, cd=1,
        origins_x=[0], origins_y=[0], size=(1, 1), weights=w_s,
        c_cover={(0, 0): [(0, 0)]}, c_ox=[0], c_oy=[0], c_size=(1, 1),
        c_weights=np.full((1, 1, 1, 1), 40.0, dtype=np.float64),
        vw=1, vh=1, inhib_range=(0, 0),
    )
    zeros = np.zeros(4, dtype=np.int64)
    events = event_scan_events(
        np.array([100, 200, 300, 400]), zeros, zeros, zeros,
        dt_ms=0.5, n_steps=1, vw=1, vh=1,
    )
    p = _as_f32(make_lif_params(("simple", "complex")))
    groups = np.array([0, 1], dtype=np.int64)
    blocks = local_inhibition_blocks(
        groups,
        li_pre=np.zeros(0, dtype=np.int64), li_post=np.zeros(0, dtype=np.int64),
        li_weight=np.zeros(0, dtype=np.float64),
    )
    kw = dict(
        n_steps=1, dt_ms=0.5,
        local_inhibition_groups=jnp.asarray(groups),
        local_inhibition_resolution="event_scan",
        local_inhibition_blocks=blocks,
        event_scan_events=events,
        event_scan_tables=tables,
    )
    return p, kw


def test_event_scan_logs_every_spike_in_emission_order():
    """The event scan returns every spike's time and cell, in emission order.

    By hand: events at 100, 200, 300 and 400 us each spike the simple cell
    (cell 0), and each simple spike forwards to the complex cell (cell 1) at
    the same time. Emission order is simple then the complex it forwards.
    """
    p, kw = _spike_chain_fixture()
    out = simulate_lif_edge(p, **kw)
    counts = np.asarray(out["counts"])
    first = np.asarray(out["first_spike_us"])
    log_t = np.asarray(out["spike_times_us"])
    log_c = np.asarray(out["spike_cells"])
    assert counts.max() >= 2, "fixture must spike the simple cell twice"
    assert counts[1] >= 1, "fixture must forward a spike to the complex cell"
    assert log_t.shape == log_c.shape == (int(counts.sum()),)
    assert [int(t) for t in log_t] == [100, 100, 200, 200, 300, 300, 400, 400]
    assert [int(c) for c in log_c] == [0, 1, 0, 1, 0, 1, 0, 1]
    assert bool(np.all(np.diff(log_t) >= 0))
    for cell in range(counts.shape[0]):
        mine = log_t[log_c == cell]
        assert mine.shape[0] == int(counts[cell])
        assert int(mine[0]) == int(first[cell])


def test_event_scan_spike_log_reruns_past_capacity(monkeypatch):
    """A log that overflows its first capacity is rerun at the logged size, unchanged."""
    import jaxfne.emitters_lif as lif

    p, kw = _spike_chain_fixture()
    base = simulate_lif_edge(p, **kw)
    assert int(np.asarray(base["counts"]).sum()) >= 3, "fixture must hold at least 3 spikes"
    calls = []

    def _tiny_capacity(n_events):
        calls.append(n_events)
        return 1

    monkeypatch.setattr(lif, "_spike_log_capacity", _tiny_capacity)
    rerun = simulate_lif_edge(p, **kw)
    assert calls == [4], "the patched capacity must drive the first pass (4 events)"
    for key in ("spike_times_us", "spike_cells", "counts", "first_spike_us"):
        assert np.array_equal(np.asarray(rerun[key]), np.asarray(base[key])), key


# Outputs of the baseline kernel (commit 894c4401) on the two fixtures of the
# test below, recorded by running that tree's _spike_chain_fixture and the
# three-event fixture of test_event_scan_matches_oracle_event_for_event.
_BASELINE_SPIKE_CHAIN = {
    "spikes": [[True, True]],
    "counts": [4, 4],
    "first_spike_us": [100, 100],
    "spike_times_us": [100, 100, 200, 200, 300, 300, 400, 400],
    "spike_cells": [0, 1, 0, 1, 0, 1, 0, 1],
    "V": [-10.0, -10.0],
    "A": [0.0, 0.0],
    "t_last": [0.4, 0.4],
    "threshold_mV": [10.0, 3.0],
    "rate_hz": [0.0, 0.0],
    "interval_count": [4, 4],
    "last_update_us": 0,
}
_BASELINE_THREE_EVENT = {
    "spikes": [[True, True, False]],
    "counts": [1, 1, 0],
    "first_spike_us": [300, 100, -1],
    "spike_times_us": [100, 300],
    "spike_cells": [1, 0],
    "V": [-10.0, -20.0, 0.0],
    "A": [0.0, 0.0, 0.0],
    "t_last": [0.3, 0.1, -1e30],
    "threshold_mV": [10.0, 10.0, 3.0],
    "rate_hz": [0.0, 0.0, 0.0],
    "interval_count": [1, 1, 0],
    "last_update_us": 0,
}


def test_event_scan_returns_unchanged_weights_without_plasticity():
    """The scan returns the weights it carried, unchanged, with the baseline outputs.

    Without plasticity each final weight equals its input table bit for bit
    (``weights_final``). A None lateral or top-down table is the zero map the
    kernel reads, so its final weight is zeros of the table's shape. The
    outputs equal the values the baseline kernel (commit 894c4401) gave on
    the same two fixtures: the spike-chain fixture and the three-event oracle
    fixture.
    """
    from jaxfne.pcl_topology import (
        event_scan_events,
        event_scan_tables,
        local_inhibition_blocks,
    )

    p, kw = _spike_chain_fixture()
    tables = kw["event_scan_tables"]
    blocks = kw["local_inhibition_blocks"]
    assert float(np.abs(tables["w_s"]).sum()) > 0.0, "fixture must carry simple weights"
    out = simulate_lif_edge(p, **kw)
    wf = out["weights_final"]
    assert np.array_equal(np.asarray(wf["w_s"]), tables["w_s"])
    assert np.array_equal(np.asarray(wf["w_c"]), tables["w_c"])
    assert np.array_equal(np.asarray(wf["blocks_w"]), blocks["weights"])
    assert tables["lat_w"] is None and tables["td_w"] is None
    assert np.array_equal(np.asarray(wf["lat_w"]), np.zeros(tables["lat_idx"].shape))
    assert np.array_equal(np.asarray(wf["td_w"]), np.zeros(tables["td_idx"].shape))
    for key, want in _BASELINE_SPIKE_CHAIN.items():
        assert np.array_equal(np.asarray(out[key]), np.asarray(want)), key

    w_s = np.zeros((2, 2, 1, 1), dtype=np.float64)
    w_s[1, 0, 0, 0] = 12.0
    w_s[0, 1, 0, 0] = 12.0
    tables = event_scan_tables(
        nx=1, ny=1, nd=2, cx=1, cy=1, cd=1,
        origins_x=[2.0], origins_y=[2.0], size=(1, 1), weights=w_s,
        c_cover={(0, 0): [(0, 0)]}, c_ox=[0], c_oy=[0], c_size=(1, 1),
        c_weights=np.zeros((1, 1, 1, 2), dtype=np.float64),
        vw=4, vh=4, inhib_range=(0, 0),
    )
    events = event_scan_events(
        np.array([100, 200, 300]), np.array([2, 2, 2]),
        np.array([2, 2, 2]), np.array([0, 1, 1]),
        dt_ms=0.5, n_steps=1, vw=4, vh=4,
    )
    p = _as_f32(make_lif_params(("simple", "simple", "complex")))
    groups = np.array([0, 0, 1], dtype=np.int64)
    blocks = local_inhibition_blocks(
        groups,
        li_pre=np.array([1, 0]), li_post=np.array([0, 1]),
        li_weight=np.array([8.0, 8.0]),
    )
    out = simulate_lif_edge(
        p, n_steps=1, dt_ms=0.5,
        local_inhibition_groups=jnp.asarray(groups),
        local_inhibition_resolution="event_scan",
        local_inhibition_blocks=blocks,
        event_scan_events=events,
        event_scan_tables=tables,
    )
    wf = out["weights_final"]
    assert np.array_equal(np.asarray(wf["w_s"]), w_s)
    assert np.array_equal(np.asarray(wf["w_c"]), tables["w_c"])
    assert np.array_equal(np.asarray(wf["blocks_w"]), blocks["weights"])
    assert np.array_equal(np.asarray(wf["lat_w"]), np.zeros(tables["lat_idx"].shape))
    assert np.array_equal(np.asarray(wf["td_w"]), np.zeros(tables["td_idx"].shape))
    for key, want in _BASELINE_THREE_EVENT.items():
        assert np.array_equal(np.asarray(out[key]), np.asarray(want)), key


def _interval_fixture():
    """One simple cell (12 mV per event, 10 mV threshold) and a silent complex cell, one pixel.

    Events at 500, 1500 and 60000 us. eta_rp is zero so the refractory term
    never moves a crossing; delta_sra is zero so no adaptation term either.
    """
    from jaxfne.pcl_topology import (
        event_scan_events,
        event_scan_tables,
        local_inhibition_blocks,
    )

    w_s = np.zeros((1, 2, 1, 1), dtype=np.float64)
    w_s[0, 0, 0, 0] = 12.0
    tables = event_scan_tables(
        nx=1, ny=1, nd=1, cx=1, cy=1, cd=1,
        origins_x=[0], origins_y=[0], size=(1, 1), weights=w_s,
        c_cover={(0, 0): [(0, 0)]}, c_ox=[0], c_oy=[0], c_size=(1, 1),
        c_weights=np.zeros((1, 1, 1, 1), dtype=np.float64),
        vw=1, vh=1, inhib_range=(0, 0),
    )
    zeros = np.zeros(3, dtype=np.int64)
    events = event_scan_events(
        np.array([500, 1500, 60000]), zeros, zeros, zeros,
        dt_ms=0.5, n_steps=130, vw=1, vh=1,
    )
    p = _as_f32(make_lif_params(("simple", "complex")))
    p = p._replace(eta_rp_mV=jnp.zeros((2,), jnp.float32))
    groups = np.array([0, 1], dtype=np.int64)
    blocks = local_inhibition_blocks(
        groups,
        li_pre=np.zeros(0, dtype=np.int64), li_post=np.zeros(0, dtype=np.int64),
        li_weight=np.zeros(0, dtype=np.float64),
    )
    kw = dict(
        n_steps=130, dt_ms=0.5,
        local_inhibition_groups=jnp.asarray(groups),
        local_inhibition_resolution="event_scan",
        local_inhibition_blocks=blocks,
        event_scan_events=events,
        event_scan_tables=tables,
    )
    return p, kw


def _interval_h():
    """The fixture's H update: 1 ms interval, alpha 0.6, 4 mV steps toward 0.75 Hz."""
    return dict(
        measurement_interval_us=1000.0, rate_alpha=0.6,
        target_rate_hz=np.array([0.75, 0.0]),
        threshold_eta_mV=np.array([4.0, 0.0]),
        threshold_min_mV=np.array([4.0, 0.0]),
        last_update_us=0,
    )


def _h_update_bad_cases():
    """Each bad H update, paired with the key its refusal must name."""
    base = _interval_h()
    return [
        ("rate_gain", dict(base, rate_gain=1.0)),
        ("rate_alpha", {k: v for k, v in base.items() if k != "rate_alpha"}),
        ("measurement_interval_us", dict(base, measurement_interval_us=0.0)),
        ("rate_alpha", dict(base, rate_alpha=0.0)),
        ("rate_alpha", dict(base, rate_alpha=1.5)),
        ("rate_alpha", dict(base, rate_alpha=float("nan"))),
        ("last_update_us", dict(base, last_update_us=1.5)),
        ("last_update_us", dict(base, last_update_us=True)),
        ("target_rate_hz", dict(base, target_rate_hz=np.zeros(3))),
        ("threshold_eta_mV", dict(base, threshold_eta_mV=np.array([np.nan, 0.0]))),
        ("threshold_min_mV", dict(base, threshold_min_mV=np.zeros((1, 2)))),
        ("rate0_hz", dict(base, rate0_hz=np.zeros(3))),
        ("threshold0_mV", dict(base, threshold0_mV=np.array([np.inf, 3.0]))),
        ("h_update", [0.0, 1.0]),
    ]


def test_event_scan_interval_update_moves_threshold():
    """The periodic update raises a threshold, and a later crossing of the old one stops spiking.

    Plain-Python rule (pcl_event_ref.py:746-762): the 500 us spike is the one
    spike of the first interval. The 1500 us event is the first past the
    1000 us interval from 0, so the update runs after its cascade: the rate
    0.6 * 1e6 / 1500 Hz passes the 0.75 Hz target and the 10 mV threshold rises
    by 4 mV. The 60000 us event then carries 12 mV onto the decayed membrane,
    crossing the old 10 mV but not the raised threshold; its own update sees
    no spike and lowers the rate toward zero, still above target.
    """
    p, kw = _interval_fixture()
    alpha, eta, tgt, tau_m_us = 0.6, 4.0, 0.75, 18000.0
    out = simulate_lif_edge(p, event_scan_h_update=_interval_h(), **kw)

    v2 = -10.0 * math.exp(-1000.0 / tau_m_us) + 12.0
    rate2 = alpha * (1e6 / 1500.0) + (1.0 - alpha) * 0.0
    th2 = 10.0 + eta * (1.0 - math.exp(tgt - rate2))
    v3_pre = v2 * math.exp(-58500.0 / tau_m_us)
    rate3 = alpha * 0.0 + (1.0 - alpha) * rate2
    th3 = th2 + eta * (1.0 - math.exp(tgt - rate3))
    assert v2 < 10.0, "fixture: 1500 us must not spike"
    assert rate2 > tgt, "fixture: the first update must pass the target"
    assert v3_pre + 12.0 > 10.0, "fixture: 60000 us must cross the old 10 mV"
    assert v3_pre + 12.0 < th2, "fixture: 60000 us must stay under the raised threshold"
    assert rate3 > tgt, "fixture: the second update stays above target"

    assert [int(t) for t in np.asarray(out["spike_times_us"])] == [500]
    assert np.asarray(out["counts"]).tolist() == [1, 0]
    assert float(out["threshold_mV"][0]) == pytest.approx(th3, rel=1e-12)
    assert float(out["threshold_mV"][1]) == 3.0
    assert float(out["rate_hz"][0]) == pytest.approx(rate3, rel=1e-12)
    assert np.asarray(out["interval_count"]).tolist() == [0, 0]
    assert int(out["last_update_us"]) == 60000


def test_event_scan_without_h_update_is_unchanged():
    """With h_update None the thresholds stay at the params' 10 mV and the spikes follow the fixed rule.

    By hand: 500 us spikes from rest; 1500 us leaves the membrane at 2.54 mV,
    under 10 mV; the 60000 us event reaches 12.10 mV, spikes and resets to
    -10 mV with no adaptation.
    """
    p, kw = _interval_fixture()
    out = simulate_lif_edge(p, **kw)

    v2 = -10.0 * math.exp(-1000.0 / 18000.0) + 12.0
    assert v2 < 10.0
    assert v2 * math.exp(-58500.0 / 18000.0) + 12.0 > 10.0
    assert [int(t) for t in np.asarray(out["spike_times_us"])] == [500, 60000]
    assert [int(c) for c in np.asarray(out["spike_cells"])] == [0, 0]
    assert np.asarray(out["counts"]).tolist() == [2, 0]
    assert np.asarray(out["first_spike_us"]).tolist() == [500, -1]
    spikes = np.asarray(out["spikes"])
    assert int(spikes.sum()) == 2 and bool(spikes[1, 0]) and bool(spikes[120, 0])
    assert float(out["V"][0]) == pytest.approx(-10.0, rel=1e-12)
    assert float(out["A"][0]) == 0.0
    assert np.asarray(out["threshold_mV"]).tolist() == [10.0, 3.0]
    assert float(out["rate_hz"][0]) == 0.0
    assert int(out["last_update_us"]) == 0


def test_event_scan_h_update_refusals_name_the_key():
    """Each bad H update is refused by name, and an H update off the event scan is refused too."""
    p, kw = _interval_fixture()
    for key, bad in _h_update_bad_cases():
        with pytest.raises(ValueError, match=key):
            simulate_lif_edge(p, event_scan_h_update=bad, **kw)
    whole_step = dict(kw, local_inhibition_resolution="whole_step")
    with pytest.raises(ValueError, match="event_scan_h_update"):
        simulate_lif_edge(p, event_scan_h_update=_interval_h(), **whole_step)


def test_event_scan_drive_h_update_refusals_name_the_drive():
    """EventScanDrive validates h_update itself, naming the drive and the key."""
    from jaxfne.pcl_topology import EventScanDrive

    _, kw = _interval_fixture()
    args = (kw["event_scan_events"], kw["event_scan_tables"],
            kw["local_inhibition_blocks"], np.array([0, 1]))
    drive = EventScanDrive(*args, dt_ms=0.5, n_steps=130, h_update=_interval_h())
    assert drive.to_dict()["h_update"] is True
    assert EventScanDrive(*args, dt_ms=0.5, n_steps=130).to_dict()["h_update"] is False
    for key, bad in _h_update_bad_cases():
        with pytest.raises(ValueError, match="EventScanDrive") as exc:
            EventScanDrive(*args, dt_ms=0.5, n_steps=130, h_update=bad)
        assert key in str(exc.value), key


def test_event_scan_refusals_name_the_channel():
    """Every event-scan parameter changes the realized object or is refused."""
    from jaxfne.pcl_topology import (
        event_scan_events,
        event_scan_tables,
        local_inhibition_blocks,
    )

    w_s = np.zeros((2, 2, 1, 1), dtype=np.float64)
    w_s[1, 0, 0, 0] = 12.0
    w_s[0, 1, 0, 0] = 12.0
    tables = event_scan_tables(
        nx=1, ny=1, nd=2, cx=1, cy=1, cd=1,
        origins_x=[2.0], origins_y=[2.0], size=(1, 1), weights=w_s,
        c_cover={(0, 0): [(0, 0)]}, c_ox=[0], c_oy=[0], c_size=(1, 1),
        c_weights=np.zeros((1, 1, 1, 2), dtype=np.float64),
        vw=4, vh=4, inhib_range=(0, 0),
    )
    events = event_scan_events(
        np.array([100, 200]), np.array([2, 2]),
        np.array([2, 2]), np.array([0, 1]),
        dt_ms=0.5, n_steps=1, vw=4, vh=4,
    )
    p = _as_f32(make_lif_params(("simple", "simple", "complex")))
    groups = jnp.asarray(np.array([0, 0, 1]))
    blocks = local_inhibition_blocks(
        np.array([0, 0, 1]),
        li_pre=np.array([1]), li_post=np.array([0]),
        li_weight=np.array([8.0]),
    )
    good = dict(
        n_steps=1, dt_ms=0.5,
        local_inhibition_groups=groups,
        local_inhibition_resolution="event_scan",
        local_inhibition_blocks=blocks,
        event_scan_events=events,
        event_scan_tables=tables,
    )
    simulate_lif_edge(p, **good)  # must not raise
    bads = [
        {"local_inhibition_resolution": "per_scan"},
        {"local_inhibition_resolution": "event_scan",
         "local_inhibition_rounds": 1},
        {"local_inhibition_resolution": "event_scan",
         "local_inhibition_order": "descending"},
        {"local_inhibition_resolution": "event_scan",
         "local_inhibition_visit_order": jnp.zeros((1, 1, 2), np.int32)},
        {"local_inhibition_resolution": "event_scan",
         "local_inhibition_groups": None},
        {"local_inhibition_resolution": "event_scan",
         "local_inhibition_blocks": None},
        {"local_inhibition_resolution": "event_scan",
         "event_scan_events": None},
        {"local_inhibition_resolution": "event_scan",
         "event_scan_tables": None},
        {"local_inhibition_resolution": "event_scan",
         "feed_current": jnp.zeros((1, 3), jnp.float32)},
        {"local_inhibition_resolution": "event_scan",
         "feed_arrivals": jnp.zeros((1, 3), jnp.float32)},
        {"local_inhibition_resolution": "event_scan",
         "edge_pre": np.zeros((1,), np.int64),
         "edge_post": np.zeros((1,), np.int64),
         "edge_weight": np.zeros((1,), np.float64),
         "edge_delay_steps": np.ones((1,), np.int64)},
        {"local_inhibition_resolution": "event_scan",
         "I_ext_pA": jnp.zeros((3,), jnp.float32)},
        {"local_inhibition_resolution": "event_scan", "record_v": True},
        {"local_inhibition_resolution": "event_scan",
         "event_scan_events": events[::-1]},
        {"local_inhibition_resolution": "whole_step",
         "event_scan_events": events},
        {"local_inhibition_resolution": "whole_step",
         "event_scan_tables": tables},
    ]
    for kw in bads:
        cfg = dict(good)
        cfg.update(kw)
        try:
            simulate_lif_edge(p, **cfg)
        except (ValueError, TypeError):
            pass
        else:
            raise AssertionError(f"{sorted(kw)} must raise")


def test_feed_channel_refusals_name_the_channel():
    """Every feed parameter changes the realized object or is refused by name."""
    p = _simple_f32()
    for kw in (
        {"feed_current": jnp.zeros((3, 2), jnp.float32)},
        {"feed_arrivals": jnp.zeros((2, 3), jnp.float32)},
        {"feed_current": jnp.full((2, 1), float("nan"), jnp.float32)},
        {"feed_arrivals": jnp.full((2, 1), -1.0, jnp.float32)},
        {"feed_arrivals": jnp.full((2, 1), 0.5, jnp.float32)},
    ):
        try:
            simulate_lif_edge(p, n_steps=2, dt_ms=0.5, **kw)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{sorted(kw)} must raise")


def test_event_order_differs_from_event_scan_on_order_sensitive_drive():
    """Negative control: the resolution key names a realized policy, not a label.

    Two same-bin events at one two-cell position (cell 1 fed 12 mV at
    100 us, cell 0 fed 20 mV at 400 us, mutual 8 mV inhibition): the exact
    ``event_scan`` replay spikes both cells (one immediate subtraction
    each), while the per-step ``event_order`` cascade with one round keeps
    only the first-visited winner. Same physical drive, different spike
    outcomes on the default seed.
    """
    from jaxfne.pcl_topology import (
        event_scan_events,
        event_scan_tables,
        local_inhibition_blocks,
    )

    w_s = np.zeros((2, 2, 1, 1), dtype=np.float64)
    w_s[1, 0, 0, 0] = 12.0
    w_s[0, 1, 0, 0] = 20.0
    tables = event_scan_tables(
        nx=1, ny=1, nd=2, cx=1, cy=1, cd=1,
        origins_x=[2.0], origins_y=[2.0], size=(1, 1), weights=w_s,
        c_cover={(0, 0): [(0, 0)]}, c_ox=[0], c_oy=[0], c_size=(1, 1),
        c_weights=np.zeros((1, 1, 1, 2), dtype=np.float64),
        vw=4, vh=4, inhib_range=(0, 0),
    )
    events = event_scan_events(
        np.array([100, 400]), np.array([2, 2]),
        np.array([2, 2]), np.array([0, 1]),
        dt_ms=0.5, n_steps=1, vw=4, vh=4,
    )
    p = _as_f32(make_lif_params(("simple", "simple", "complex")))
    groups = np.array([0, 0, 1], dtype=np.int64)
    blocks = local_inhibition_blocks(
        groups,
        li_pre=np.array([1, 0]), li_post=np.array([0, 1]),
        li_weight=np.array([8.0, 8.0]),
    )
    scan = simulate_lif_edge(
        p, n_steps=1, dt_ms=0.5,
        local_inhibition_groups=jnp.asarray(groups),
        local_inhibition_resolution="event_scan",
        local_inhibition_blocks=blocks,
        event_scan_events=events,
        event_scan_tables=tables,
    )
    assert [bool(s) for s in scan["spikes"][0]] == [True, True, False]
    # The same two events binned: cell 1 fed 12 mV, cell 0 fed 20 mV.
    visit = np.zeros((1, 2, 2), dtype=np.int32)
    visit[0, 0, :] = [1, 0]
    visit[0, 1, :] = [0, -1]
    order = simulate_lif_edge(
        p, n_steps=1, dt_ms=0.5,
        feed_current=jnp.array([[12.0, 20.0, 0.0]], jnp.float32),
        feed_arrivals=jnp.array([[1.0, 1.0, 0.0]], jnp.float32),
        local_inhibition_rounds=1,
        local_inhibition_groups=jnp.asarray(groups),
        local_inhibition_resolution="event_order",
        local_inhibition_blocks=blocks,
        local_inhibition_visit_order=jnp.asarray(visit),
    )
    assert [bool(s) for s in order["spikes"][0]] == [False, True, False]
    assert (
        np.asarray(scan["spikes"]) != np.asarray(order["spikes"])
    ).any(), "order-sensitive drive must separate the policies"


def test_resolution_refusals_list_the_supported_policies():
    """Unknown resolutions are refused with the supported list, never mapped."""
    from jaxfne.pcl_topology import LOCAL_INHIBITION_RESOLUTIONS

    p = _simple_f32()
    for bad in ("per_event", "PER_EVENT", "event-scan", ""):
        try:
            simulate_lif_edge(
                p, n_steps=1, dt_ms=0.5,
                feed_current=jnp.zeros((1, 1), jnp.float32),
                feed_arrivals=jnp.zeros((1, 1), jnp.float32),
                local_inhibition_rounds=1,
                local_inhibition_resolution=bad,
            )
        except ValueError as exc:
            for name in LOCAL_INHIBITION_RESOLUTIONS:
                assert name in str(exc), f"{bad!r} refusal must list {name}"
        else:
            raise AssertionError(f"{bad!r} must raise")


def test_policies_are_deterministic_per_seed_without_continuation():
    """Pin what exists: each policy repeats bit-identically on a fixed seed.

    The LIF edge route exposes no continuation (state enters only via
    ``V0_mV``; adaptation ``A`` and ``t_last`` always start fresh), so a
    chunked resume is not constructible here; continuation equality
    lives on the construct/simulate path (``jaxfne._pipeline``). What the
    route does guarantee is exact repeat determinism under every
    supported policy, pinned here on one fixed two-step drive.
    """
    from jaxfne.pcl_topology import local_inhibition_blocks

    p = _as_f32(make_lif_params(("simple", "simple")))
    groups = np.array([0, 0], dtype=np.int64)
    blocks = local_inhibition_blocks(
        groups,
        li_pre=np.array([1, 0]), li_post=np.array([0, 1]),
        li_weight=np.array([8.0, 8.0]),
    )
    visit = jnp.asarray(np.array([[[1, 0]], [[0, 1]]], dtype=np.int32))
    feed_i = jnp.array([[12.0, 12.0], [12.0, 0.0]], jnp.float32)
    feed_n = jnp.array([[1.0, 1.0], [1.0, 0.0]], jnp.float32)
    cfgs = [
        dict(local_inhibition_rounds=1,
             local_inhibition_groups=jnp.asarray(groups)),
        dict(local_inhibition_rounds=1,
             local_inhibition_groups=jnp.asarray(groups),
             local_inhibition_resolution="whole_step"),
        dict(local_inhibition_rounds=1,
             local_inhibition_groups=jnp.asarray(groups),
             local_inhibition_resolution="event_order",
             local_inhibition_blocks=blocks,
             local_inhibition_visit_order=visit),
    ]
    for cfg in cfgs:
        first = simulate_lif_edge(
            p, n_steps=2, dt_ms=0.5, feed_current=feed_i,
            feed_arrivals=feed_n, record_v=True, **cfg)
        second = simulate_lif_edge(
            p, n_steps=2, dt_ms=0.5, feed_current=feed_i,
            feed_arrivals=feed_n, record_v=True, **cfg)
        assert bool((np.asarray(first["spikes"])
                     == np.asarray(second["spikes"])).all())
        assert bool((np.asarray(first["V_mV"])
                     == np.asarray(second["V_mV"])).all())


#: Lateral and top-down constants of a PCL-L3d declaration (the products of the oracle's
#: ETA_ILTP/ETA_ILTD with its normalisation factors, declared directly).
_INH_LAT = {"pliLTP": 0.5, "pliLTD": 0.25, "lateral_norm_factor": 40.0}
_INH_TD = {"ptiLTP": 0.5, "ptiLTD": 0.25, "topdown_norm_factor": 40.0}


def _w_update(*, nd=1, cd=1, simple_mode="excitatory", complex_mode="off",
              cap=8, wi_s=None, lateral=False, topdown=False):
    """A PCL buffer-STDP declaration with constants that a hand check can carry.

    ``lateral``/``topdown`` add the PCL-L3d keys to the simple mapping.
    """

    def population(mode):
        return {
            "mode": mode, "eLTP": 2.0, "eLTD": 1.0, "iLTP": 0.5, "iLTD": 0.5,
            "tau_ltp_us": 40000.0, "tau_ltd_us": 40000.0,
            "norm_factor": 50.0, "eta_inh": 1500.0,
        }

    simple = population(simple_mode)
    if lateral:
        simple.update(_INH_LAT)
    if topdown:
        simple.update(_INH_TD)
    return {
        "rule": "pcl_buffer_stdp", "buffer_capacity": cap,
        "wi_s": np.zeros((nd, nd)) if wi_s is None else np.asarray(wi_s),
        "wi_c": np.zeros((cd, cd)),
        "decay": np.ones((nd + cd,)),
        "simple": simple, "complex": population(complex_mode),
    }


def _stdp_chain_fixture(*, lateral_on=False):
    """One simple cell (one depth, one pixel) and one complex cell; two polarity-0 events.

    The simple weight table holds 40 at polarity 0 and 4 at polarity 1, so
    the L1 normalisation moves both entries and the hand check tests both.
    Each event spikes the simple cell (40 mV against the 10 mV threshold),
    and each simple spike forwards to the complex cell.
    """
    from jaxfne.pcl_topology import (
        event_scan_events,
        event_scan_tables,
        local_inhibition_blocks,
    )

    w_s = np.zeros((1, 2, 1, 1), dtype=np.float64)
    w_s[0, 0, 0, 0] = 40.0
    w_s[0, 1, 0, 0] = 4.0
    tables = event_scan_tables(
        nx=1, ny=1, nd=1, cx=1, cy=1, cd=1,
        origins_x=[0], origins_y=[0], size=(1, 1), weights=w_s,
        c_cover={(0, 0): [(0, 0)]}, c_ox=[0], c_oy=[0], c_size=(1, 1),
        c_weights=np.full((1, 1, 1, 1), 40.0, dtype=np.float64),
        vw=1, vh=1, inhib_range=(0, 0), lateral_on=lateral_on,
    )
    zeros = np.zeros(2, dtype=np.int64)
    events = event_scan_events(
        np.array([100, 200]), zeros, zeros, zeros,
        dt_ms=0.5, n_steps=1, vw=1, vh=1,
    )
    p = _as_f32(make_lif_params(("simple", "complex")))
    groups = np.array([0, 1], dtype=np.int64)
    blocks = local_inhibition_blocks(
        groups,
        li_pre=np.zeros(0, dtype=np.int64), li_post=np.zeros(0, dtype=np.int64),
        li_weight=np.zeros(0, dtype=np.float64),
    )
    kw = dict(
        n_steps=1, dt_ms=0.5,
        local_inhibition_groups=jnp.asarray(groups),
        local_inhibition_resolution="event_scan",
        local_inhibition_blocks=blocks,
        event_scan_events=events,
        event_scan_tables=tables,
    )
    return p, kw


def _pcl_rule_one_cell(w, spikes, events, *, eLTP, eLTD, tau_ltp, tau_ltd, norm,
                       decay=1.0):
    """The simple excitatory update for one cell, written from the rule (no JAX).

    ``w`` holds the two polarity entries of the one pixel. Every event enters
    the buffer; at a spike, each buffered event runs LTP then LTD on the
    polarity-0 entry (LTD reads the value before LTP), the entries are clipped
    at 0 and L1-normalised to ``norm``, then the buffer clears. The last spike
    time starts at 0, the never-spiked sentinel.
    """
    w = list(w)
    buf = []
    t_last = 0
    for t in events:
        buf.append(t)
        if t not in spikes:
            continue
        for t_i in buf:
            wj = w[0]
            d_ltp = (3.0 - wj) * 0.33 * decay * eLTP * 1.0 * math.exp(-(t - t_i) / tau_ltp)
            w[0] = wj + d_ltp
            if t_last != 0:
                w[0] = w[0] + (wj * 0.33) * eLTD * 1.0 * math.exp(-(t_i - t_last) / tau_ltd)
            if w[0] < 0:
                w[0] = 0.0
        total = abs(w[0]) + abs(w[1])
        if total != 0:
            factor = norm / total
            w = [x * factor for x in w]
        buf = []
        t_last = t
    return w


def test_event_scan_stdp_two_spikes_match_the_rule():
    """The scan's simple weights after the second spike equal the rule, written out in the test.

    Before the declaration both entries carry the table values (40, 4). The
    first spike moves entry 0 by LTP only (no previous spike), then the
    L1 norm rescales both to 50. The second spike runs LTP and LTD on the
    buffered event, then normalises again. The test checks the spike count
    first, so the second spike is a real precondition.
    """
    p, kw = _stdp_chain_fixture()
    out = simulate_lif_edge(p, event_scan_w_update=_w_update(), **kw)
    counts = np.asarray(out["counts"])
    assert counts[0] == 2, "fixture must spike the simple cell twice"
    want = _pcl_rule_one_cell(
        [40.0, 4.0], spikes=(100, 200), events=(100, 200),
        eLTP=2.0, eLTD=1.0, tau_ltp=40000.0, tau_ltd=40000.0, norm=50.0,
    )
    got = np.asarray(out["weights_final"]["w_s"])[0, :, 0, 0]
    np.testing.assert_allclose(got, np.asarray(want), rtol=1e-12, atol=0)
    assert float(got[0]) != 40.0 and float(got[0]) != 50.0, "the rule must move the entry"


def test_event_scan_stdp_mode_off_changes_nothing():
    """A declaration whose simple mode is off replays the frozen run bit for bit.

    The buffers still fill and clear under the declaration, but no weight
    moves, so every output of the frozen run returns unchanged.
    """
    p, kw = _stdp_chain_fixture()
    frozen = simulate_lif_edge(p, **kw)
    declared = simulate_lif_edge(p, event_scan_w_update=_w_update(simple_mode="off"), **kw)
    for key in ("spikes", "counts", "first_spike_us", "spike_times_us",
                "spike_cells", "V", "A", "t_last"):
        assert np.array_equal(np.asarray(declared[key]), np.asarray(frozen[key])), key
    assert np.array_equal(np.asarray(declared["weights_final"]["w_s"]),
                          np.asarray(frozen["weights_final"]["w_s"]))
    assert float(np.abs(np.asarray(declared["weights_final"]["wi_s"])).sum()) == 0.0


def test_event_scan_stdp_refusals_name_the_channel():
    """Each refusal names the key it rejects and the later lane that lands it."""
    p, kw = _stdp_chain_fixture()
    for mode in ("excitatory", "all", "inhibitory"):
        simulate_lif_edge(p, event_scan_w_update=_w_update(complex_mode=mode), **kw)

    # PCL-L3d: a lateral simple inhibitory mode needs its three keys, named when missing;
    # the keys are refused by name when no mode in use consumes them.
    p, kw = _stdp_chain_fixture(lateral_on=True)
    missing = _w_update(simple_mode="all", lateral=True)
    del missing["simple"]["pliLTP"]
    with pytest.raises(ValueError, match="pliLTP"):
        simulate_lif_edge(p, event_scan_w_update=missing, **kw)
    stray = _w_update(simple_mode="excitatory", lateral=True)
    with pytest.raises(ValueError, match="pliLTP"):
        simulate_lif_edge(p, event_scan_w_update=stray, **kw)

    p, kw = _stdp_chain_fixture()
    with pytest.raises(ValueError, match="rule"):
        bad = _w_update()
        bad["rule"] = "pcl_lateral"
        simulate_lif_edge(p, event_scan_w_update=bad, **kw)
    with pytest.raises(ValueError, match="buffer_capacity"):
        simulate_lif_edge(p, event_scan_w_update=_w_update(cap=0), **kw)
    with pytest.raises(ValueError, match="event_scan_w_update"):
        simulate_lif_edge(p, n_steps=1, dt_ms=0.5,
                          event_scan_w_update=_w_update())


def _lateral_pair_fixture():
    """Two simple cells at neighbouring pixels, one lateral link each way; events at 100, 150, 200 us.

    Cell A (pixel 0) spikes at 100 and 200, cell B (pixel 1) at 150: A's spike at 100 is B's
    lateral source, B's spike at 150 is A's. The lateral weights are LAT[B, A] = 3 and
    LAT[A, B] = 2, so the rows hold one entry each (lat_count == 1). One complex cell covers
    both pixels; it never reaches the simple cells (top-down off).
    """
    from jaxfne.pcl_topology import (
        event_scan_events,
        event_scan_tables,
        local_inhibition_blocks,
    )

    w_s = np.zeros((1, 2, 1, 1), dtype=np.float64)
    w_s[0, 0, 0, 0] = 40.0
    w_s[0, 1, 0, 0] = 4.0
    lat_mat = np.array([[0.0, 2.0], [3.0, 0.0]])  # lat_mat[target, source]
    tables = event_scan_tables(
        nx=2, ny=1, nd=1, cx=1, cy=1, cd=1,
        origins_x=[0, 1], origins_y=[0], size=(1, 1), weights=w_s,
        c_cover={(0, 0): [(0, 0)], (1, 0): [(0, 0)]}, c_ox=[0], c_oy=[0], c_size=(2, 1),
        c_weights=np.full((1, 2, 1, 1), 40.0, dtype=np.float64),
        vw=2, vh=1, inhib_range=(1, 0), lateral_on=True, lateral_weights=lat_mat,
    )
    events = event_scan_events(
        np.array([100, 150, 200]), np.array([0, 1, 0]), np.zeros(3, dtype=np.int64),
        np.zeros(3, dtype=np.int64), dt_ms=0.5, n_steps=1, vw=2, vh=1,
    )
    p = _as_f32(make_lif_params(("simple", "simple", "complex")))
    groups = np.array([0, 1, 2], dtype=np.int64)
    blocks = local_inhibition_blocks(
        groups,
        li_pre=np.zeros(0, dtype=np.int64), li_post=np.zeros(0, dtype=np.int64),
        li_weight=np.zeros(0, dtype=np.float64),
    )
    kw = dict(
        n_steps=1, dt_ms=0.5,
        local_inhibition_groups=jnp.asarray(groups),
        local_inhibition_resolution="event_scan",
        local_inhibition_blocks=blocks,
        event_scan_events=events,
        event_scan_tables=tables,
    )
    return p, kw


def _lateral_rule(w0, *, t_i, t_now, t_last, ltp, ltd, tau=40000.0):
    """The oracle's lateral update for one weight (pcl_event_ref.py:589-602), written from the rule.

    LTP runs on the weight read before the update; LTD (only after a previous spike of the
    target) reads the same value. The entry is clipped at 0. The row is not normalised here
    because each row holds one entry (lat_count == 1, :601).
    """
    wj = w0
    w = wj + (50.0 - wj) * 0.02 * ltp * math.exp(-(t_now - t_i) / tau)
    if t_last != 0:
        w = w + (wj * 0.02) * ltd * math.exp(-(t_i - t_last) / tau)
    return max(w, 0.0)


def test_event_scan_lateral_two_spikes_match_the_rule():
    """The scan's lateral rows after the second spike equal the rule, written out in the test.

    B's spike at 150 moves LAT[B, A] (LTP only: B never spiked before, so no LTD); A's spike at
    200 moves LAT[A, B] by LTP and LTD on the entry B pushed at 150 (A last spiked at 100).
    Each row holds one entry, so neither row is normalised (lat_count == 1). The test checks
    the spike counts first, so the second spike of A is a real precondition.
    """
    p, kw = _lateral_pair_fixture()
    declared = _w_update(simple_mode="inhibitory", lateral=True)
    declared["decay"] = np.ones((3,))  # one entry per cell: two simple cells and one complex
    out = simulate_lif_edge(p, event_scan_w_update=declared, **kw)
    counts = np.asarray(out["counts"])
    assert counts[0] == 2 and counts[1] == 1, "fixture must spike A twice and B once"
    w_ba = _lateral_rule(3.0, t_i=100, t_now=150, t_last=0, ltp=0.5, ltd=0.25)
    w_ab = _lateral_rule(2.0, t_i=150, t_now=200, t_last=100, ltp=0.5, ltd=0.25)
    got = np.asarray(out["weights_final"]["lat_w"])
    np.testing.assert_allclose(got[0, 0], w_ba, rtol=1e-12, atol=0)
    np.testing.assert_allclose(got[1, 0], w_ab, rtol=1e-12, atol=0)
    assert float(got[0, 0]) != 3.0 and float(got[1, 0]) != 2.0, "the rule must move both rows"


def _complex_chain_fixture():
    """Two simple depths on one pixel and one complex cell; polarity-0 events at 100 and 200 us.

    Depth 0 holds 40 at polarity 0 and 4 at polarity 1 and spikes at each event, forwarding
    to the complex cell with weight 40 at depth entry 0. Depth 1 has zero weights, so it never
    spikes and never forwards. The complex row holds [40, 4] over the simple depth, so the L1
    normalisation of the row moves both entries and the hand check tests both.
    """
    from jaxfne.pcl_topology import (
        event_scan_events,
        event_scan_tables,
        local_inhibition_blocks,
    )

    w_s = np.zeros((2, 2, 1, 1), dtype=np.float64)
    w_s[0, 0, 0, 0] = 40.0
    w_s[0, 1, 0, 0] = 4.0
    tables = event_scan_tables(
        nx=1, ny=1, nd=2, cx=1, cy=1, cd=1,
        origins_x=[0], origins_y=[0], size=(1, 1), weights=w_s,
        c_cover={(0, 0): [(0, 0)]}, c_ox=[0], c_oy=[0], c_size=(1, 1),
        c_weights=np.array([[[[40.0, 4.0]]]], dtype=np.float64),
        vw=1, vh=1, inhib_range=(0, 0), lateral_on=False,
    )
    zeros = np.zeros(2, dtype=np.int64)
    events = event_scan_events(
        np.array([100, 200]), zeros, zeros, zeros,
        dt_ms=0.5, n_steps=1, vw=1, vh=1,
    )
    p = _as_f32(make_lif_params(("simple", "simple", "complex")))
    groups = np.array([0, 0, 1], dtype=np.int64)
    blocks = local_inhibition_blocks(
        groups,
        li_pre=np.zeros(0, dtype=np.int64), li_post=np.zeros(0, dtype=np.int64),
        li_weight=np.zeros(0, dtype=np.float64),
    )
    kw = dict(
        n_steps=1, dt_ms=0.5,
        local_inhibition_groups=jnp.asarray(groups),
        local_inhibition_resolution="event_scan",
        local_inhibition_blocks=blocks,
        event_scan_events=events,
        event_scan_tables=tables,
    )
    return p, kw


def _pcl_complex_rule(w, spikes, events, *, eLTP, eLTD, tau_ltp, tau_ltd, norm):
    """The complex excitatory update for one cell, written from the rule (no JAX).

    ``w`` holds the cell's row; every event is a buffered (time, entry 0) pair. At a complex
    spike the buffer runs over the vspikes list ``[kept spike (if any), this spike]``: a pair
    with spike time >= event time is LTP, otherwise LTD (the entry is re-read before each
    pair). Each buffered entry is clipped at 0 after its pairs, the row is L1-normalised to
    ``norm``, the buffer clears, and only this spike is kept.
    """
    w = list(w)
    buf = []
    kept = None
    for t in events:
        buf.append(t)
        if t not in spikes:
            continue
        vsp = ([kept] if kept is not None else []) + [t]
        for t_i in buf:
            for tp in vsp:
                wj = w[0]
                if tp >= t_i:
                    w[0] = wj + (4.0 - wj) * 0.25 * eLTP * math.exp(-abs(tp - t_i) / tau_ltp)
                else:
                    w[0] = wj + (wj * 0.25) * eLTD * math.exp(-abs(tp - t_i) / tau_ltd)
            if w[0] < 0:
                w[0] = 0.0
        total = abs(w[0]) + abs(w[1])
        if total != 0:
            factor = norm / total
            w = [x * factor for x in w]
        buf = []
        kept = t
    return w


def test_event_scan_stdp_complex_two_spikes_match_the_rule():
    """The complex row after the second complex spike equals the rule, written out in the test.

    The first complex spike runs the rule with one buffered event and no kept spike: one LTP
    pair, then the row is normalised. The second spike has the first spike kept, so its
    vspikes list holds two times: the buffered event (at the second spike's time) runs an LTD
    pair against the first spike and an LTP pair against the second. The test checks both
    complex spikes first, so the second spike is a real precondition.
    """
    p, kw = _complex_chain_fixture()
    out = simulate_lif_edge(p, event_scan_w_update=_w_update(nd=2, complex_mode="excitatory"), **kw)
    counts = np.asarray(out["counts"])
    assert counts[0] == 2, "fixture must spike the simple depth 0 twice"
    assert counts[2] == 2, "fixture must spike the complex cell twice"
    want = _pcl_complex_rule(
        [40.0, 4.0], spikes=(100, 200), events=(100, 200),
        eLTP=2.0, eLTD=1.0, tau_ltp=40000.0, tau_ltd=40000.0, norm=50.0,
    )
    got = np.asarray(out["weights_final"]["w_c"])[0, 0, 0, :]
    np.testing.assert_allclose(got, np.asarray(want), rtol=1e-12, atol=0)
    assert float(got[0]) != 40.0 and float(got[0]) != 50.0, "the rule must move the entry"


def test_event_scan_stdp_complex_inhibitory_changes_nothing():
    """Complex mode "inhibitory" (and no complex excitatory gate) leaves w_c and wi_c unchanged.

    The complex spikes still clear their buffers, but the oracle's complex update sits in
    its excitatory/all gate (pcl_event_ref.py:613-644), so the spikes match the frozen run,
    w_c stays at its table values and wi_c stays at zero. Complex mode "all" is the gate
    that moves w_c, so the same fixture under "all" must move it.
    """
    p, kw = _complex_chain_fixture()
    frozen = simulate_lif_edge(p, **kw)
    declared = simulate_lif_edge(
        p, event_scan_w_update=_w_update(nd=2, complex_mode="inhibitory"), **kw)
    assert int(np.asarray(declared["counts"])[2]) == 2, "fixture must spike the complex cell twice"
    for key in ("spikes", "counts", "first_spike_us", "spike_times_us",
                "spike_cells", "V", "A", "t_last"):
        assert np.array_equal(np.asarray(declared[key]), np.asarray(frozen[key])), key
    assert np.array_equal(np.asarray(declared["weights_final"]["w_c"]),
                          np.asarray(frozen["weights_final"]["w_c"]))
    assert float(np.abs(np.asarray(declared["weights_final"]["wi_c"])).sum()) == 0.0
    moved = simulate_lif_edge(p, event_scan_w_update=_w_update(nd=2, complex_mode="all"), **kw)
    assert not np.array_equal(np.asarray(moved["weights_final"]["w_c"]),
                              np.asarray(frozen["weights_final"]["w_c"]))


def test_event_scan_stdp_blocks_must_agree_with_wi_s():
    """Inhibition blocks that disagree with the declared wi_s are refused by name.

    Two depths in one position: the blocks carry 8 mV both ways, the declared
    wi_s[0, 1] says 7. The scan would otherwise run the learned matrix while
    the blocks held the old magnitude.
    """
    from jaxfne.pcl_topology import (
        event_scan_events,
        event_scan_tables,
        local_inhibition_blocks,
    )

    w_s = np.zeros((2, 2, 1, 1), dtype=np.float64)
    w_s[1, 0, 0, 0] = 12.0
    w_s[0, 1, 0, 0] = 12.0
    tables = event_scan_tables(
        nx=1, ny=1, nd=2, cx=1, cy=1, cd=1,
        origins_x=[2.0], origins_y=[2.0], size=(1, 1), weights=w_s,
        c_cover={(0, 0): [(0, 0)]}, c_ox=[0], c_oy=[0], c_size=(1, 1),
        c_weights=np.zeros((1, 1, 1, 2), dtype=np.float64),
        vw=4, vh=4, inhib_range=(0, 0),
    )
    events = event_scan_events(
        np.array([100]), np.array([2]), np.array([2]), np.array([0]),
        dt_ms=0.5, n_steps=1, vw=4, vh=4,
    )
    p = _as_f32(make_lif_params(("simple", "simple", "complex")))
    groups = np.array([0, 0, 1], dtype=np.int64)
    blocks = local_inhibition_blocks(
        groups,
        li_pre=np.array([1, 0]), li_post=np.array([0, 1]),
        li_weight=np.array([8.0, 8.0]),
    )
    kw = dict(
        n_steps=1, dt_ms=0.5,
        local_inhibition_groups=jnp.asarray(groups),
        local_inhibition_resolution="event_scan",
        local_inhibition_blocks=blocks,
        event_scan_events=events,
        event_scan_tables=tables,
    )
    consistent = _w_update(nd=2, cd=1, wi_s=np.array([[0.0, 8.0], [8.0, 0.0]]))
    simulate_lif_edge(p, event_scan_w_update=consistent, **kw)
    disagree = _w_update(nd=2, cd=1, wi_s=np.array([[0.0, 7.0], [8.0, 0.0]]))
    with pytest.raises(ValueError, match="wi_s"):
        simulate_lif_edge(p, event_scan_w_update=disagree, **kw)


_WI_2 = np.array([[4.0, 8.0], [8.0, 4.0]])


def _local_inhibition_pair():
    """Two depths in one position, both strong (40 against the 10 mV threshold).

    Each event at (2, 2) on the 4 x 4 plane spikes depth 0 and then depth 1, so
    depth 1's spike at 100 us lies between depth 0's spikes at 100 and 200 us. The
    block weights (8 mV both ways) agree with ``_WI_2`` off the diagonal. Returns the
    parameters, the simulate keywords without ``event_scan_w_update``, and the table
    ``w_s``.
    """
    from jaxfne.pcl_topology import (
        event_scan_events,
        event_scan_tables,
        local_inhibition_blocks,
    )

    w_s = np.zeros((2, 2, 1, 1), dtype=np.float64)
    w_s[:, 0, 0, 0] = 40.0
    tables = event_scan_tables(
        nx=1, ny=1, nd=2, cx=1, cy=1, cd=1,
        origins_x=[2.0], origins_y=[2.0], size=(1, 1), weights=w_s,
        c_cover={(0, 0): [(0, 0)]}, c_ox=[0], c_oy=[0], c_size=(1, 1),
        c_weights=np.zeros((1, 1, 1, 2), dtype=np.float64),
        vw=4, vh=4, inhib_range=(0, 0),
    )
    events = event_scan_events(
        np.array([100, 200]), np.array([2, 2]), np.array([2, 2]), np.array([0, 0]),
        dt_ms=0.5, n_steps=1, vw=4, vh=4,
    )
    p = _as_f32(make_lif_params(("simple", "simple", "complex")))
    groups = np.array([0, 0, 1], dtype=np.int64)
    blocks = local_inhibition_blocks(
        groups,
        li_pre=np.array([1, 0]), li_post=np.array([0, 1]),
        li_weight=np.array([8.0, 8.0]),
    )
    kw = dict(
        n_steps=1, dt_ms=0.5,
        local_inhibition_groups=jnp.asarray(groups),
        local_inhibition_resolution="event_scan",
        local_inhibition_blocks=blocks,
        event_scan_events=events,
        event_scan_tables=tables,
    )
    return p, kw, w_s


def _spike_log(out):
    return list(zip(np.asarray(out["spike_times_us"]).tolist(),
                    np.asarray(out["spike_cells"]).tolist()))


def test_event_scan_stdp_local_inhibition_learns_wi_s():
    """A group-mate's spike between two spikes of a cell moves that cell's wi_s row.

    Depth 1's spike at 100 us lies between depth 0's spikes at 100 and 200 us: it
    enters depth 0's loc buffer, and the second spike moves wi_s[0, 1] by the rule
    (LTP, then LTD on the value read before LTP, with the previous spike at 100 us),
    then L1-normalises the row to eta_inh. eta_inh is set to the declared row sum, so
    the first spike leaves the row unchanged and the 8 mV block weights stay valid
    until the update. The precondition is the spike-log order (100, 0), (100, 1),
    (200, 0): it asserts the loc entry exists.
    """
    p, kw, _ = _local_inhibition_pair()
    w_update = _w_update(nd=2, cd=1, wi_s=_WI_2)
    w_update["simple"]["eta_inh"] = 12.0
    out = simulate_lif_edge(p, event_scan_w_update=w_update, **kw)
    assert _spike_log(out)[:3] == [(100, 0), (100, 1), (200, 0)], (
        "fixture must put a group-mate spike between two spikes of cell 0")
    row = np.array([4.0, 8.0])
    tau = 40000.0
    wj = row[1]
    w1 = wj + (50.0 - wj) * 0.02 * 0.5 * math.exp(-(200 - 100) / tau)
    w1 = w1 + (wj * 0.02) * 0.5 * math.exp(-(100 - 100) / tau)
    row[1] = max(w1, 0.0)
    row = row * (12.0 / row.sum())
    got = np.asarray(out["weights_final"]["wi_s"])[0]
    np.testing.assert_allclose(got, row, rtol=1e-12, atol=0)
    assert float(got[1]) != 8.0, "the rule must move wi_s[0, 1]"


@pytest.mark.parametrize("simple_mode", ["off", "inhibitory"])
def test_event_scan_stdp_wi_s_frozen_unless_simple_mode_excites(simple_mode):
    """Simple mode "off" or "inhibitory" leaves w_s and wi_s at their declared values.

    The oracle's simple update runs only inside its excitatory/all gate
    (pcl_event_ref.py:548-574): the w_s row and the wi_s row, with its L1
    normalisation, both sit inside it. The spike sequence is the one above (a
    group-mate spike between two spikes of depth 0), so the buffers fill and clear
    while both matrices must come back exactly as declared.
    """
    p, kw, w_s = _local_inhibition_pair()
    w_update = _w_update(nd=2, cd=1, wi_s=_WI_2, simple_mode=simple_mode)
    w_update["simple"]["eta_inh"] = 12.0
    out = simulate_lif_edge(p, event_scan_w_update=w_update, **kw)
    assert _spike_log(out)[:3] == [(100, 0), (100, 1), (200, 0)], (
        "fixture must put a group-mate spike between two spikes of cell 0")
    assert np.array_equal(np.asarray(out["weights_final"]["w_s"]), w_s), simple_mode
    assert np.array_equal(np.asarray(out["weights_final"]["wi_s"]), _WI_2), simple_mode


def _two_event_cell(t_pair):
    """One simple cell: a 40 mV event (polarity 0), then a 15 mV event (polarity 1), at t_pair.

    The first event spikes the cell (threshold 10 mV). The second is sub-threshold, so its
    final potential carries the refractory term the first spike leaves (about 10 mV decayed
    over tau_rp 5 ms). The complex cell is wired with zero weight and never fires.
    """
    from jaxfne.pcl_topology import (
        event_scan_events,
        event_scan_tables,
        local_inhibition_blocks,
    )

    w_s = np.zeros((1, 2, 1, 1), dtype=np.float64)
    w_s[0, 0, 0, 0] = 40.0
    w_s[0, 1, 0, 0] = 15.0
    tables = event_scan_tables(
        nx=1, ny=1, nd=1, cx=1, cy=1, cd=1,
        origins_x=[0], origins_y=[0], size=(1, 1), weights=w_s,
        c_cover={(0, 0): [(0, 0)]}, c_ox=[0], c_oy=[0], c_size=(1, 1),
        c_weights=np.zeros((1, 1, 1, 1), dtype=np.float64),
        vw=1, vh=1, inhib_range=(0, 0),
    )
    zeros = np.zeros(2, dtype=np.int64)
    events = event_scan_events(
        np.asarray(t_pair, dtype=np.int64), zeros, zeros,
        np.array([0, 1], dtype=np.int64), dt_ms=0.5, n_steps=3, vw=1, vh=1,
    )
    p = _as_f32(make_lif_params(("simple", "complex")))
    groups = np.array([0, 1], dtype=np.int64)
    blocks = local_inhibition_blocks(
        groups,
        li_pre=np.zeros(0, dtype=np.int64), li_post=np.zeros(0, dtype=np.int64),
        li_weight=np.zeros(0, dtype=np.float64),
    )
    return simulate_lif_edge(
        p, n_steps=3, dt_ms=0.5,
        local_inhibition_groups=jnp.asarray(groups),
        local_inhibition_resolution="event_scan",
        local_inhibition_blocks=blocks,
        event_scan_events=events,
        event_scan_tables=tables,
    )


def test_event_scan_time_zero_spike_keeps_its_refractory_term():
    """A spike at rebased time 0 is a spike: the next event still feels its refractory term.

    The never-spiked gate used to be the time 0 (the C++ sentinel), so a spike at 0 left no
    refractory term behind. The run that spikes at 0 must equal the same run shifted to 1000 us
    (where the spike is not at 0), potential for potential. Fixture: the first event spikes
    the cell at 0 and the second, at 200 us, is sub-threshold.
    """
    at_zero = _two_event_cell((0, 200))
    shifted = _two_event_cell((1000, 1200))
    assert [int(t) for t in np.asarray(at_zero["spike_times_us"])] == [0], "fixture must spike at 0"
    assert int(np.asarray(at_zero["counts"])[0]) == 1, "the second event must not spike"
    assert int(np.asarray(shifted["counts"])[0]) == 1, "the shifted run must match"
    v_zero = float(np.asarray(at_zero["V"])[0])
    v_shift = float(np.asarray(shifted["V"])[0])
    assert v_shift < 10.0, "fixture: the second event must stay below threshold"
    assert v_zero == pytest.approx(v_shift, rel=1e-12, abs=0.0), (v_zero, v_shift)


def test_event_scan_state_round_trip_without_events_is_unchanged():
    """A second pass with no events, started from the returned state, returns that state unchanged."""
    from jaxfne.emitters_lif import EVENT_SCAN_STATE_FIELDS

    p, kw = _spike_chain_fixture()
    first = simulate_lif_edge(p, **dict(kw, event_scan_return_state=True))
    state = first["event_scan_state"]
    assert set(state) == set(EVENT_SCAN_STATE_FIELDS)
    assert int(np.asarray(state["CNT"])[0]) >= 1, "fixture must leave a spike count"
    empty = dict(
        kw, event_scan_events=np.zeros((0, 4), dtype=np.int64),
        event_scan_state=state, event_scan_return_state=True,
    )
    second = simulate_lif_edge(p, **empty)
    # counts are the cumulative spike counts the state carries, so they are unchanged too.
    assert np.array_equal(np.asarray(second["counts"]), np.asarray(first["counts"]))
    assert int(np.asarray(second["counts"]).sum()) >= 1, "the state must carry the spikes"
    for field in EVENT_SCAN_STATE_FIELDS:
        assert np.array_equal(
            np.asarray(second["event_scan_state"][field]), np.asarray(state[field])), field


def test_event_scan_boundary_refuses_unknown_and_missing_names():
    """A boundary map names every state field once; an unknown or undeclared name is refused by name."""
    from jaxfne.pcl_topology import (
        EventScanBoundary,
        check_event_scan_boundary,
        pcl_event_scan_boundary,
    )

    good = pcl_event_scan_boundary()
    check_event_scan_boundary(good, label="test")
    bad_name = EventScanBoundary(carry=good.carry + ("NOPE",), reset=good.reset)
    with pytest.raises(ValueError, match="NOPE"):
        check_event_scan_boundary(bad_name, label="test")
    missing = EventScanBoundary(carry=good.carry, reset=good.reset[:-1])
    with pytest.raises(ValueError, match="undeclared"):
        check_event_scan_boundary(missing, label="test")
    p, kw = _spike_chain_fixture()
    first = simulate_lif_edge(p, **dict(kw, event_scan_return_state=True))
    with pytest.raises(ValueError, match="NOPE"):
        simulate_lif_edge(
            p, **dict(kw, event_scan_state=first["event_scan_state"],
                      event_scan_boundary=bad_name))


def test_event_order_refuses_positive_t_ref_ms():
    """``event_order`` cascade does not read ``t_ref_ms``; positive values must be refused explicitly."""
    from jaxfne.pcl_topology import local_inhibition_blocks

    p_bad = _as_f32(make_lif_params(("simple", "simple"), {"simple": {"t_ref_ms": 2.0}}))
    p_bad = p_bad._replace(t_ref_ms=jnp.asarray(p_bad.t_ref_ms, jnp.float32))
    groups = jnp.asarray(np.array([0, 0]))
    blocks = local_inhibition_blocks(
        np.array([0, 0]),
        li_pre=np.array([1]), li_post=np.array([0]),
        li_weight=np.array([8.0]),
    )
    visit = jnp.asarray(np.array([[[1, 0]]], dtype=np.int32))
    with pytest.raises(ValueError, match="t_ref_ms") as excinfo:
        simulate_lif_edge(
            p_bad, n_steps=1, dt_ms=0.5,
            feed_current=jnp.zeros((1, 2), jnp.float32),
            feed_arrivals=jnp.zeros((1, 2), jnp.float32),
            local_inhibition_rounds=1, local_inhibition_groups=groups,
            local_inhibition_resolution="event_order",
            local_inhibition_blocks=blocks,
            local_inhibition_visit_order=visit,
        )
    assert "event_order" in str(excinfo.value)


def test_lif_key_none_matches_prng_key_zero(monkeypatch):
    """Docstring documents ``key=None -> PRNGKey(0)`` and behavior matches bitwise with active noise."""
    import jax

    from jaxfne import hdp_rule as hr

    assert "PRNGKey(0)" in simulate_lif_edge.__doc__
    rule_name = "_test_stochastic_key_rule"
    desc = hr.HDPRuleDescriptor(
        name=rule_name,
        h_bounds=(0.1, 10.0),
        w_bounds=(0.01, 20.0),
        aux_layout="none",
        theta_targets=("edge_weight",),
    )

    def _step(ctx):
        dw = 0.2 * jax.random.normal(ctx.key, ctx.w.shape, dtype=ctx.w.dtype)
        return hr.HDPRuleUpdate(dH=jnp.zeros_like(ctx.H), d_theta={"edge_weight": dw})

    monkeypatch.setitem(hr._REGISTRY, rule_name, (desc, _step))
    p = _as_f32(make_lif_params(("simple", "simple")))
    common = dict(
        n_steps=20, dt_ms=0.5,
        edge_pre=jnp.asarray([0], jnp.int32),
        edge_post=jnp.asarray([1], jnp.int32),
        edge_weight=jnp.asarray([2.0], jnp.float32),
        edge_delay_steps=jnp.asarray([1], jnp.int32),
        I_ext_pA=jnp.asarray([12.0, 12.0], jnp.float32),
        record_v=True,
        hdp_rule=rule_name,
    )
    out_none = simulate_lif_edge(p, key=None, **common)
    out_zero = simulate_lif_edge(p, key=jax.random.PRNGKey(0), **common)
    out_one = simulate_lif_edge(p, key=jax.random.PRNGKey(1), **common)
    assert np.array_equal(np.asarray(out_none["spikes"]), np.asarray(out_zero["spikes"]))
    assert np.array_equal(np.asarray(out_none["V_mV"]), np.asarray(out_zero["V_mV"]))
    assert np.array_equal(np.asarray(out_none["w_final"]), np.asarray(out_zero["w_final"]))
    assert not np.array_equal(np.asarray(out_none["w_final"]), np.asarray(out_one["w_final"]))


def _count_scan_primitive(jaxpr_obj, prim_name: str, *, in_scan: bool = False) -> int:
    jaxpr = getattr(jaxpr_obj, "jaxpr", jaxpr_obj)
    total = 0
    for eqn in jaxpr.eqns:
        now_in_scan = in_scan or eqn.primitive.name == "scan"
        if in_scan and eqn.primitive.name == prim_name:
            total += 1
        for val in eqn.params.values():
            if hasattr(val, "eqns") or hasattr(val, "jaxpr"):
                total += _count_scan_primitive(val, prim_name, in_scan=now_in_scan)
    return total


def test_unused_n_net_skips_second_segment_sum_and_preserves_semantics():
    """Skip n_net segment_sum inside lax.scan when cascade, eta_rp_mV, delta_sra_mV, and initial A are all inactive."""
    import jax

    from jaxfne.emitters_lif import lif_step

    n = 12
    n_steps = 60
    dt_ms = 0.1
    labels = ("simple",) * n
    p0 = _as_f32(
        make_lif_params(labels, {"simple": {"eta_rp_mV": 0.0, "delta_sra_mV": 0.0, "t_ref_ms": 2.0}})
    )
    rng = np.random.default_rng(7)
    pre = jnp.asarray(rng.integers(0, n, size=24, dtype=np.int32))
    post = jnp.asarray((np.asarray(pre) + 1 + rng.integers(0, n - 1, size=24)) % n, jnp.int32)
    w = jnp.asarray(np.where(rng.random(24) < 0.8, 1.5, -2.5), jnp.float32)
    delay = jnp.full((24,), 3, jnp.int32)
    I_ext = jnp.asarray(rng.uniform(3.0, 9.0, size=(n_steps, n)), jnp.float32)

    common = dict(
        n_steps=n_steps, dt_ms=dt_ms,
        edge_pre=pre, edge_post=post, edge_weight=w, edge_delay_steps=delay,
        record_v=True,
    )
    out0 = simulate_lif_edge(p0, I_ext_pA=I_ext, **common)
    assert int(np.asarray(out0["spikes"]).sum()) > 0, "fixture must spike"

    # Lowered scan body has exactly 1 scatter-add (I_net only; unused n_net segment_sum omitted).
    jaxpr0 = jax.make_jaxpr(lambda drive: simulate_lif_edge(p0, I_ext_pA=drive, **common))(I_ext)
    assert _count_scan_primitive(jaxpr0, "scatter-add") == 1

    # Positive controls: eta_rp_mV != 0, delta_sra_mV != 0, and nonzero init_state["A"] restore 2.
    p_eta = _as_f32(
        make_lif_params(labels, {"simple": {"eta_rp_mV": 5.0, "delta_sra_mV": 0.0, "t_ref_ms": 2.0}})
    )
    jaxpr_eta = jax.make_jaxpr(lambda drive: simulate_lif_edge(p_eta, I_ext_pA=drive, **common))(I_ext)
    assert _count_scan_primitive(jaxpr_eta, "scatter-add") == 2
    out_eta = simulate_lif_edge(p_eta, I_ext_pA=I_ext, **common)
    assert not np.array_equal(np.asarray(out_eta["V_mV"]), np.asarray(out0["V_mV"]))

    p_sra = _as_f32(
        make_lif_params(labels, {"simple": {"eta_rp_mV": 0.0, "delta_sra_mV": 2.0, "t_ref_ms": 2.0}})
    )
    jaxpr_sra = jax.make_jaxpr(lambda drive: simulate_lif_edge(p_sra, I_ext_pA=drive, **common))(I_ext)
    assert _count_scan_primitive(jaxpr_sra, "scatter-add") == 2
    out_sra = simulate_lif_edge(p_sra, I_ext_pA=I_ext, **common)
    assert not np.array_equal(np.asarray(out_sra["V_mV"]), np.asarray(out0["V_mV"]))

    st0 = simulate_lif_edge(p0, n_steps=1, dt_ms=dt_ms, edge_pre=pre, edge_post=post,
                            edge_weight=w, edge_delay_steps=delay, I_ext_pA=I_ext[:1],
                            return_state=True)["lif_state"]
    st_nonzero_A = {**st0, "A": jnp.ones((n,), jnp.float32) * 1.5}
    jaxpr_a = jax.make_jaxpr(
        lambda drive: simulate_lif_edge(
            p0, n_steps=n_steps - 1, dt_ms=dt_ms, edge_pre=pre, edge_post=post,
            edge_weight=w, edge_delay_steps=delay, I_ext_pA=drive, record_v=True,
            init_state=st_nonzero_A,
        )
    )(I_ext[1:])
    assert _count_scan_primitive(jaxpr_a, "scatter-add") == 2
    out_a = simulate_lif_edge(
        p0, n_steps=n_steps - 1, dt_ms=dt_ms, edge_pre=pre, edge_post=post,
        edge_weight=w, edge_delay_steps=delay, I_ext_pA=I_ext[1:], record_v=True,
        init_state=st_nonzero_A,
    )
    assert not np.array_equal(np.asarray(out_a["V_mV"]), np.asarray(out0["V_mV"])[1:])

    # Traced parameter fallback: traced eta_rp_mV forces _need_n_net = True (2 scatter-add ops).
    jaxpr_traced = jax.make_jaxpr(
        lambda eta, drive: simulate_lif_edge(p0._replace(eta_rp_mV=eta), I_ext_pA=drive, **common)
    )(p0.eta_rp_mV, I_ext)
    assert _count_scan_primitive(jaxpr_traced, "scatter-add") == 2

    # Chunked continuation parity with A == 0.
    half1 = simulate_lif_edge(
        p0, n_steps=30, dt_ms=dt_ms, edge_pre=pre, edge_post=post,
        edge_weight=w, edge_delay_steps=delay, I_ext_pA=I_ext[:30],
        record_v=True, return_state=True,
    )
    half2 = simulate_lif_edge(
        p0, n_steps=30, dt_ms=dt_ms, edge_pre=pre, edge_post=post,
        edge_weight=w, edge_delay_steps=delay, I_ext_pA=I_ext[30:],
        record_v=True, init_state=half1["lif_state"],
    )
    assert np.array_equal(
        np.concatenate([np.asarray(half1["spikes"]), np.asarray(half2["spikes"])], axis=0),
        np.asarray(out0["spikes"]),
    )
    assert np.array_equal(
        np.concatenate([np.asarray(half1["V_mV"]), np.asarray(half2["V_mV"])], axis=0),
        np.asarray(out0["V_mV"]),
    )
    for k in ("V", "A", "t_last", "w_final"):
        assert np.array_equal(np.asarray(half2[k]), np.asarray(out0[k]))

    # Compiled lax.scan oracle with full n_net _seg_sum (verifying bitwise match when eta_rp=delta_sra=A=0).
    from jaxfne.emitters_lif import NEVER, _seg_sum

    @jax.jit
    def _scan_with_nnet(drive):
        L = 3
        init_carry = (
            jnp.zeros((n,), jnp.float32),
            jnp.zeros((n,), jnp.float32),
            jnp.full((n,), NEVER, jnp.float32),
            jnp.zeros((L, n), bool),
            jnp.int32(0),
        )

        def _oracle_body(carry, i_t):
            v_c, a_c, t_c, ring_c, idx_c = carry
            arrived = ring_c[(idx_c - 3) % L, pre]
            i_net = _seg_sum(jnp.where(arrived, w, 0.0), post, n)
            n_net = _seg_sum(arrived.astype(jnp.float32), post, n)
            (v_n, a_n, t_n), spk = lif_step((v_c, a_c, t_c), i_t + i_net, n_net, idx_c * dt_ms, p0, dt_ms)
            ring_n = ring_c.at[idx_c % L].set(spk)
            return (v_n, a_n, t_n, ring_n, idx_c + 1), (spk, v_n)

        _, (spks_o, vms_o) = jax.lax.scan(_oracle_body, init_carry, drive)
        return spks_o, vms_o

    spks_ref, vms_ref = _scan_with_nnet(I_ext)
    assert np.array_equal(np.asarray(spks_ref), np.asarray(out0["spikes"]))
    if jax.default_backend() == "cpu":
        assert np.array_equal(np.asarray(vms_ref), np.asarray(out0["V_mV"]))
    else:
        np.testing.assert_allclose(np.asarray(vms_ref), np.asarray(out0["V_mV"]), rtol=1e-6, atol=1e-6)


def test_lif_step_tau_rp_zero_finite_and_grad_finite():
    """``tau_rp_ms=0`` and ``eta_rp_mV=0`` keep voltage and AD gradients finite."""
    from dataclasses import is_dataclass, replace
    import jax

    p = make_lif_params(["simple"], overrides={"simple": {"tau_rp_ms": 1.0, "eta_rp_mV": 0.0}})
    tau_zero = jnp.asarray([0.0], dtype=jnp.float32)
    p_zero_rp = replace(p, tau_rp_ms=tau_zero) if is_dataclass(p) else p._replace(tau_rp_ms=tau_zero)
    state = (
        jnp.asarray([0.5], dtype=jnp.float32),
        jnp.asarray([0.0], dtype=jnp.float32),
        jnp.asarray([1.0], dtype=jnp.float32),  # has spiked (t_last > HAS_SPIKED)
    )
    n_arr = jnp.asarray([0.0], dtype=jnp.float32)

    # Same-step t_ms == t_last with tau_rp_ms == 0 would give 0/0 -> NaN without guard.
    v_out, _ = lif_step(state, jnp.asarray([1.0], dtype=jnp.float32), n_arr, jnp.float32(1.0), p_zero_rp, jnp.float32(0.1))
    assert np.all(np.isfinite(np.asarray(v_out[0])))

    def _loss(tau_rp):
        p_t = replace(p, tau_rp_ms=tau_rp) if is_dataclass(p) else p._replace(tau_rp_ms=tau_rp)
        (v_next, _, _), _ = lif_step(state, jnp.asarray([1.0], dtype=jnp.float32), n_arr, jnp.float32(1.0), p_t, jnp.float32(0.1))
        return jnp.sum(v_next)

    g = jax.grad(_loss)(tau_zero)
    assert np.all(np.isfinite(np.asarray(g))), f"non-finite grad for tau_rp_ms=0: {g}"


def test_lif_refractory_trace_grad_wrt_eta_rp_at_zero():
    """``_refractory_trace`` preserves exact non-zero AD gradient wrt ``eta_rp_mV`` at 0."""
    import jax
    from jaxfne.emitters_lif import _refractory_trace

    has = jnp.asarray([True], dtype=bool)
    t_ms = jnp.asarray([3.0], dtype=jnp.float32)
    t_last = jnp.asarray([1.0], dtype=jnp.float32)
    tau_rp = jnp.asarray([5.0], dtype=jnp.float32)

    g = float(jax.grad(lambda eta: jnp.sum(_refractory_trace(has, t_ms, t_last, eta, tau_rp)))(jnp.asarray([0.0], dtype=jnp.float32))[0])
    expected = float(np.exp(-2.0 / 5.0))
    np.testing.assert_allclose(g, expected, rtol=1e-5)


def test_lif_zoh_tonic_drive_and_hard_refractory_dt_invariance():
    """ZOH-scaled tonic drive preserves steady-state V_inf across dt and t_ref_ms caps rate."""
    p = _as_f32(make_lif_params(("simple",), {"simple": {"tau_m_ms": 10.0, "v_thresh_mV": 18.0, "v_reset_mV": 0.0, "t_ref_ms": 2.0, "eta_rp_mV": 0.0, "delta_sra_mV": 0.0}}))
    # Subthreshold ZOH drive: continuous rate 1.0 mV/ms -> V_inf = 10.0 mV regardless of dt
    for dt_ms in (0.2, 0.1, 0.05):
        i_step = 1.0 * 10.0 * (1.0 - float(np.exp(-dt_ms / 10.0)))
        n_steps = int(round(100.0 / dt_ms))
        out = simulate_lif_edge(
            p, n_steps=n_steps, dt_ms=dt_ms,
            edge_pre=np.zeros((0,), dtype=np.int32), edge_post=np.zeros((0,), dtype=np.int32),
            edge_weight=np.zeros((0,), dtype=np.float32), edge_delay_steps=np.ones((0,), dtype=np.int32),
            I_ext_pA=jnp.full((1,), i_step, dtype=jnp.float32), record_v=True,
        )
        np.testing.assert_allclose(float(out["V"][0]), 10.0, atol=1e-3)

    # Suprathreshold with t_ref_ms=2.0 ms caps firing rate <= 500 Hz across dt
    for dt_ms in (0.2, 0.1, 0.05):
        i_step = 10.0 * 10.0 * (1.0 - float(np.exp(-dt_ms / 10.0)))
        n_steps = int(round(100.0 / dt_ms))
        out = simulate_lif_edge(
            p, n_steps=n_steps, dt_ms=dt_ms,
            edge_pre=np.zeros((0,), dtype=np.int32), edge_post=np.zeros((0,), dtype=np.int32),
            edge_weight=np.zeros((0,), dtype=np.float32), edge_delay_steps=np.ones((0,), dtype=np.int32),
            I_ext_pA=jnp.full((1,), i_step, dtype=jnp.float32),
        )
        rate_hz = float(np.asarray(out["spikes"]).sum()) / 0.1
        assert rate_hz <= 500.0 + 1e-6


def test_o_t4_lif_seed_batch_no_poisson_and_izhikevich_zero_noise_parity():
    """O-T4: bit-identical parity for no-Poisson LIF seed batch and zero-noise/zero-sched Izhikevich."""
    import jax
    import jaxfne as J
    from jaxfne import neuronal_tensor as nt
    from jaxfne.emitters import (
        EdgeList,
        IzhikevichParams,
        simulate_edge_recurrent_izhikevich,
        simulate_eig_izhikevich,
    )

    spec = nt.NeuronalTensor(
        areas=[
            nt.Area(
                name="V1",
                layers=[
                    nt.Layer(
                        name="L23",
                        n_neurons=4,
                        neuron_types=[
                            nt.NeuronType.make(
                                "E",
                                fraction=1.0,
                                emitter="lif",
                                emitter_params={
                                    "tau_m_ms": 20.0,
                                    "v_thresh_mV": 20.0,
                                    "v_reset_mV": 10.0,
                                    "t_ref_ms": 2.0,
                                },
                                drive=0.5,
                            )
                        ],
                    )
                ],
            )
        ]
    )
    model = J.construct(
        spec, nt.RuntimeConfiguration(seed=0, duration_ms=10.0, dt_ms=0.5, emitter="lif")
    )
    from jaxfne._model_simulate import simulate_lif_seed_batch

    sim = J.Simulation(duration_ms=10.0, dt_ms=0.5, seed=0, poisson_drive=None)
    batched = simulate_lif_seed_batch(model, sim, [0, 1])
    s0 = model.simulate(J.Simulation(duration_ms=10.0, dt_ms=0.5, seed=0, poisson_drive=None))
    np.testing.assert_array_equal(np.asarray(batched["spikes"][0]), np.asarray(s0.spikes))
    np.testing.assert_array_equal(np.asarray(batched["V_m"][0]), np.asarray(s0.V_m))

    iz = IzhikevichParams(
        a=jnp.full((3,), 0.02, jnp.float32),
        b=jnp.full((3,), 0.2, jnp.float32),
        c=jnp.full((3,), -65.0, jnp.float32),
        d=jnp.full((3,), 8.0, jnp.float32),
        drive=jnp.full((3,), 8.0, jnp.float32),
        sign=jnp.ones((3,), jnp.float32),
        W=jnp.zeros((3, 3), jnp.float32),
        v0=jnp.full((3,), -65.0, jnp.float32),
        u0=jnp.full((3,), -13.0, jnp.float32),
        source_scale=jnp.ones((3,), jnp.float32),
        labels=("E", "E", "E"),
    )
    key = jax.random.PRNGKey(0)
    zero_sched = jnp.zeros((10, 3), jnp.float32)
    v0, sp0, sr0 = simulate_eig_izhikevich(iz, 10, 0.5, key, noise_scale=0.0, drive_schedule=None)
    v1, sp1, sr1 = simulate_eig_izhikevich(iz, 10, 0.5, key, noise_scale=0.0, drive_schedule=zero_sched)
    np.testing.assert_array_equal(np.asarray(v0), np.asarray(v1))
    np.testing.assert_array_equal(np.asarray(sp0), np.asarray(sp1))
    np.testing.assert_array_equal(np.asarray(sr0), np.asarray(sr1))

    edges = EdgeList(
        pre=jnp.asarray([0, 1], jnp.int32),
        post=jnp.asarray([1, 2], jnp.int32),
        weight=jnp.asarray([0.2, 0.2], jnp.float32),
        tau_ms=jnp.asarray([2.0, 2.0], jnp.float32),
        delay_steps=jnp.asarray([0, 0], jnp.int32),
        receptor_index=jnp.asarray([0, 0], jnp.int32),
    )
    e0 = simulate_edge_recurrent_izhikevich(
        iz, edges, 10, 0.5, key, noise_scale=0.0, drive_schedule=None
    )
    e1 = simulate_edge_recurrent_izhikevich(
        iz, edges, 10, 0.5, key, noise_scale=0.0, drive_schedule=zero_sched
    )
    e2 = simulate_edge_recurrent_izhikevich(
        iz, edges, 10, 0.5, key, noise_scale=0.0, noise_schedule=zero_sched
    )
    np.testing.assert_array_equal(np.asarray(e0[0]), np.asarray(e1[0]))
    np.testing.assert_array_equal(np.asarray(e0[1]), np.asarray(e1[1]))
    np.testing.assert_array_equal(np.asarray(e0[2]), np.asarray(e1[2]))
    np.testing.assert_array_equal(np.asarray(e0[0]), np.asarray(e2[0]))
    jaxpr_str = str(
        jax.make_jaxpr(
            lambda: simulate_edge_recurrent_izhikevich(
                iz, edges, 10, 0.5, key, noise_scale=0.0
            )
        )()
    )
    assert "threefry" not in jaxpr_str and "rng_bit_generator" not in jaxpr_str


def test_zoh_lif_drive_step_and_phi_step_avg_analytical_dt_invariance():
    """zoh_lif_drive_step & phi_step_avg match exact continuous-time ODE across dt refinement."""
    import jax
    from jaxfne.emitters_lif import phi_step_avg, zoh_lif_drive_step

    tau_m = 20.0
    u = 1.5  # mV/ms
    t_total = 40.0
    v_exact = u * tau_m * (1.0 - float(np.exp(-t_total / tau_m)))

    for dt in (2.0, 1.0, 0.5, 0.25):
        n_steps = int(round(t_total / dt))
        decay = float(np.exp(-dt / tau_m))
        dv = float(zoh_lif_drive_step(u, dt, tau_m))
        v = 0.0
        for _ in range(n_steps):
            v = v * decay + dv
        assert np.isclose(v, v_exact, rtol=1e-5, atol=1e-5), f"dt={dt}: {v} vs {v_exact}"

    # phi_step_avg: exact analytical value and small-x Taylor continuity + JIT/grad
    assert np.isclose(float(phi_step_avg(2.0, 10.0)), (10.0 / 2.0) * (1.0 - np.exp(-0.2)), rtol=1e-6)
    assert np.isclose(float(phi_step_avg(1e-7, 10.0)), 1.0 - 0.5e-8, rtol=1e-6)
    jitted_phi = jax.jit(phi_step_avg)
    assert np.isclose(float(jitted_phi(0.5, 5.0)), float(phi_step_avg(0.5, 5.0)), rtol=1e-6)
    g_dt = float(jax.grad(lambda d: phi_step_avg(d, 5.0))(0.5))
    assert np.isfinite(g_dt) and g_dt < 0.0


def test_count_outgoing_synaptic_events_exact_fanout():
    """count_outgoing_synaptic_events counts exact outgoing nonzero fan-out under JIT."""
    import jax
    from jaxfne.emitters_lif import count_outgoing_synaptic_events

    # weights shape (N_post=4, N_pre=3): out-degrees are [2, 1, 3]
    weights = jnp.asarray(
        [
            [0.5, 0.0, -0.2],
            [0.0, 0.3, 0.1],
            [-0.4, 0.0, 0.8],
            [0.0, 0.0, 0.0],
        ],
        dtype=jnp.float32,
    )
    # spikes shape (T=2, N_pre=3): pre-0 spikes twice (2*2=4), pre-1 once (1*1=1), pre-2 once (1*3=3) -> 8
    spikes = jnp.asarray([[True, False, True], [True, True, False]])
    total = int(jax.jit(count_outgoing_synaptic_events)(spikes, weights))
    assert total == 8
    # With tol=0.25: out-degrees become [2, 1, 1] -> 2*2 + 1*1 + 1*1 = 6
    total_tol = int(count_outgoing_synaptic_events(spikes, weights, tol=0.25))
    assert total_tol == 6


def test_delay_ring_push_pop_and_poisson_bg_conductance_step():
    """delay_ring_push_pop enforces exact D-step delay; poisson_bg_conductance_step is dt-invariant in mean."""
    import jax
    from jaxfne.emitters_lif import delay_ring_push_pop, poisson_bg_conductance_step

    # Ring buffer with D=3, N=2
    ring = jnp.zeros((3, 2), dtype=jnp.float32)
    inp = [jnp.asarray([1.0, 0.0]), jnp.asarray([0.0, 2.0]), jnp.asarray([3.0, 4.0]), jnp.asarray([5.0, 6.0])]
    outs = []
    jit_ring = jax.jit(delay_ring_push_pop)
    for t, x in enumerate(inp):
        delayed, ring = jit_ring(ring, x, t)
        outs.append(np.asarray(delayed))
    np.testing.assert_array_equal(outs[0], [0.0, 0.0])
    np.testing.assert_array_equal(outs[1], [0.0, 0.0])
    np.testing.assert_array_equal(outs[2], [0.0, 0.0])
    np.testing.assert_array_equal(outs[3], [1.0, 0.0])

    # Poisson background conductance steady-state mean E[g] = rate_hz * 1e-3 * weight * tau_ms
    rate_hz, weight, tau_ms = 500.0, 0.2, 5.0
    expected_mean = rate_hz * 1e-3 * weight * tau_ms  # 0.5
    jit_bg = jax.jit(poisson_bg_conductance_step)
    for dt_ms in (1.0, 0.25):
        n_steps = int(round(40.0 / dt_ms))
        g = jnp.zeros((2048,), dtype=jnp.float32)
        key = jax.random.PRNGKey(7)
        for _ in range(n_steps):
            key, sub = jax.random.split(key)
            g, g_avg = jit_bg(sub, g, rate_hz, dt_ms, weight, tau_ms)
        assert abs(float(jnp.mean(g_avg)) - expected_mean) < 0.04, f"dt={dt_ms}: {float(jnp.mean(g_avg))}"


def test_poisson_bg_conductance_second_moments_autocov_and_prng():
    """Verify exact discrete variance, Campbell O((dt/tau)^2) boundary, lag-h autocov, and PRNG independence."""
    import jax
    from jaxfne.emitters_lif import phi_step_avg, poisson_bg_conductance_step

    rate_hz, weight, tau_ms = 500.0, 0.2, 5.0
    lam_ms = rate_hz * 1e-3  # 0.5 / ms
    mean_exact = lam_ms * weight * tau_ms  # 0.5
    var_campbell = 0.5 * lam_ms * (weight ** 2) * tau_ms  # 0.05
    jit_bg = jax.jit(poisson_bg_conductance_step)

    # 1. Variance vs analytical lumped-Poisson factor 2*tanh(x/2)/x and Campbell boundary
    n_ens = 16384
    for dt_ms in (0.25, 1.0, 5.0):
        x = dt_ms / tau_ms
        shrink = float(2.0 * np.tanh(0.5 * x) / x)
        var_discrete_exact = var_campbell * shrink
        phi = float(phi_step_avg(dt_ms, tau_ms))
        avg_imp = (1.0 - phi) / x
        var_avg_exact = (phi ** 2) * var_discrete_exact + lam_ms * dt_ms * (weight ** 2) * (avg_imp ** 2)

        n_burn = int(round(50.0 / dt_ms))
        key = jax.random.PRNGKey(101 + int(round(dt_ms * 100)))
        g0 = jnp.zeros((n_ens,), dtype=jnp.float32)

        def _scan_body(carry, _):
            k, g = carry
            k, sub = jax.random.split(k)
            g_next, g_avg = poisson_bg_conductance_step(sub, g, rate_hz, dt_ms, weight, tau_ms)
            return (k, g_next), g_avg

        (_, g_final), g_avgs = jax.lax.scan(_scan_body, (key, g0), None, length=n_burn)
        g_np = np.asarray(g_final, dtype=np.float64)
        g_avg_np = np.asarray(g_avgs[-1], dtype=np.float64)

        assert abs(g_np.mean() - mean_exact) < 0.015
        assert abs(g_avg_np.mean() - mean_exact) < 0.015
        assert np.isclose(g_np.var(ddof=1), var_discrete_exact, rtol=0.05), (
            f"dt={dt_ms}: emp var={g_np.var(ddof=1):.5f} vs exact={var_discrete_exact:.5f}"
        )
        assert np.isclose(g_avg_np.var(ddof=1), var_avg_exact, rtol=0.05), (
            f"dt={dt_ms}: emp avg var={g_avg_np.var(ddof=1):.5f} vs exact={var_avg_exact:.5f}"
        )
        if dt_ms == 5.0:
            # Disclosed x=1.0 lumped-Poisson shrinkage (~0.9242, i.e. -7.58% vs Campbell)
            ratio = g_np.var(ddof=1) / var_campbell
            assert 0.89 < ratio < 0.96, f"expected ~0.9242 Campbell shrinkage at x=1, got {ratio:.4f}"

    # 2. Lag-h autocovariance & cross-step / cross-unit PRNG independence
    dt_ms = 1.0
    x = dt_ms / tau_ms
    var_disc = var_campbell * float(2.0 * np.tanh(0.5 * x) / x)
    key = jax.random.PRNGKey(2025)
    g = jnp.zeros((8192,), dtype=jnp.float32)

    def _body_all(carry, _):
        k, g_cur = carry
        k, sub = jax.random.split(k)
        g_next, _ = poisson_bg_conductance_step(sub, g_cur, rate_hz, dt_ms, weight, tau_ms)
        return (k, g_next), g_next

    (_, _), traj = jax.lax.scan(_body_all, (key, g), None, length=58)
    tail = np.asarray(traj[-8:], dtype=np.float64)  # shape (8, 8192)
    g_t0 = tail[0] - tail[0].mean()
    for lag in (1, 2, 4):
        g_tl = tail[lag] - tail[lag].mean()
        cov_emp = float(np.mean(g_t0 * g_tl))
        cov_exact = var_disc * float(np.exp(-lag * dt_ms / tau_ms))
        assert np.isclose(cov_emp, cov_exact, rtol=0.06), (
            f"lag={lag}: emp cov={cov_emp:.5f} vs exact={cov_exact:.5f}"
        )

    # Cross-step increment independence: inc_t = g_{t+1} - exp(-dt/tau) * g_t
    decay = float(np.exp(-dt_ms / tau_ms))
    inc0 = tail[1] - decay * tail[0]
    inc1 = tail[2] - decay * tail[1]
    corr_inc = float(np.corrcoef(inc0, inc1)[0, 1])
    assert abs(corr_inc) < 0.04, f"unexpected serial increment correlation {corr_inc:.4f}"

    # Cross-unit independence across adjacent units in the same draw (500 independent draws)
    keys = jax.random.split(jax.random.PRNGKey(77), 500)
    g_zero = jnp.zeros((16,), dtype=jnp.float32)
    draws = jax.vmap(lambda k: jit_bg(k, g_zero, rate_hz, dt_ms, weight, tau_ms)[0])(keys)
    corr_mat = np.corrcoef(np.asarray(draws, dtype=np.float64), rowvar=False)
    off_diag = corr_mat[~np.eye(16, dtype=bool)]
    assert float(np.mean(np.abs(off_diag))) < 0.06, f"mean |off-diag corr|={np.mean(np.abs(off_diag)):.4f}"

    # Bitwise reproducibility on identical key vs distinct draws on split keys
    k_a = jax.random.PRNGKey(999)
    k_b, k_c = jax.random.split(k_a)
    out1 = jit_bg(k_b, g_zero, rate_hz, dt_ms, weight, tau_ms)
    out2 = jit_bg(k_b, g_zero, rate_hz, dt_ms, weight, tau_ms)
    out3 = jit_bg(k_c, g_zero, rate_hz, dt_ms, weight, tau_ms)
    np.testing.assert_array_equal(np.asarray(out1[0]), np.asarray(out2[0]))
    assert not np.array_equal(np.asarray(out1[0]), np.asarray(out3[0]))





def test_packet_c_lif_count_overflow_edgelist_and_zoh_grad() -> None:
    """Packet C: R-08 overflow guard + edgelist parity, R-14 shape errors & zoh_lif_drive_step jit/grad."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    import pytest
    from jaxfne.emitters_lif import (
        count_outgoing_synaptic_events,
        count_outgoing_synaptic_events_edgelist,
        zoh_lif_drive_step,
    )

    # Dense vs edgelist exact parity
    w = np.array([[0.0, 1.0, 0.0, 2.0], [3.0, 0.0, 0.0, 1.0], [0.0, 2.0, 0.0, 0.0]], dtype=np.float32)
    spk = np.array([[1, 0, 1, 1], [0, 1, 0, 1], [1, 1, 0, 0]], dtype=np.int32)
    nz_post, nz_pre = np.nonzero(w)
    c_dense = int(count_outgoing_synaptic_events(spk, w))
    c_edge = int(count_outgoing_synaptic_events_edgelist(spk, nz_pre, n_pre=4))
    assert c_dense == c_edge == 10

    # R-14: shape error checks
    with pytest.raises(ValueError, match="2D"):
        count_outgoing_synaptic_events(spk, np.zeros((4,), dtype=np.float32))
    with pytest.raises(ValueError, match="N_pre"):
        count_outgoing_synaptic_events(spk, np.zeros((3, 5), dtype=np.float32))
    with pytest.raises(ValueError, match="1D"):
        count_outgoing_synaptic_events_edgelist(spk, np.zeros((2, 2), dtype=np.int32), n_pre=4)

    # R-08: overflow guard under x64=False (50000 * 50000 = 2.5e9 > 2^31 - 1)
    if not jax.config.jax_enable_x64:
        big_spk = jnp.ones((50000, 1), dtype=jnp.int8)
        big_edge = jnp.zeros((50000,), dtype=jnp.int32)
        with pytest.raises(OverflowError, match="int32"):
            count_outgoing_synaptic_events_edgelist(big_spk, big_edge, n_pre=1)

    # R-14: zoh_lif_drive_step jit + grad vs exact analytical derivative
    dt, tau = 0.2, 20.0
    decay = np.exp(-dt / tau)
    expected_du = tau * (1.0 - decay)
    grad_fn = jax.jit(jax.grad(lambda u: zoh_lif_drive_step(u, dt, tau)))
    got_du = float(grad_fn(jnp.asarray(1.5)))
    assert abs(got_du - expected_du) < 1e-5
