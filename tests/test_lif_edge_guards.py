"""Guard and edge-case regression tests for ``jaxfne.emitters_lif``."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne.emitters_lif import (
    _grouped_first_r,
    delay_ring_push_pop,
    lif_network_params_from_labels,
    lif_step,
    make_lif_params,
    poisson_bg_conductance_step,
    simulate_lif_edge,
)
from jaxfne.hdp_rules_pcl import rule_params as pcl_rule_params
from jaxfne.pcl_topology import (
    event_scan_events,
    event_scan_tables,
    local_inhibition_blocks,
)


def _as_f32(params):
    return params._replace(
        **{f: jnp.asarray(getattr(params, f), jnp.float32) for f in params._fields[:-1]}
    )


def _event_scan_fixture(*, dt_ms: float = 0.5, t0_ms: float = 0.0, t_ref_ms: float = 0.0):
    w_s = np.zeros((2, 2, 1, 1), dtype=np.float64)
    w_s[1, 0, 0, 0] = 12.0
    w_s[0, 1, 0, 0] = 12.0
    tables = event_scan_tables(
        nx=1,
        ny=1,
        nd=2,
        cx=1,
        cy=1,
        cd=1,
        origins_x=[2.0],
        origins_y=[2.0],
        size=(1, 1),
        weights=w_s,
        c_cover={(0, 0): [(0, 0)]},
        c_ox=[0],
        c_oy=[0],
        c_size=(1, 1),
        c_weights=np.zeros((1, 1, 1, 2), dtype=np.float64),
        vw=4,
        vh=4,
        inhib_range=(0, 0),
    )
    t_base = int(round(t0_ms * 1000.0))
    dt_us = int(round(dt_ms * 1000.0))
    offsets = np.array([1, 2, 3], dtype=np.int64) * max(dt_us // 5, 1)
    if abs(dt_ms * 1000.0 - round(dt_ms * 1000.0)) > 1e-9 or (
        dt_ms * 1000.0 != math.floor(dt_ms * 1000.0)
    ):
        events = np.column_stack(
            [
                t_base + offsets,
                np.array([2, 2, 2], dtype=np.int64),
                np.array([2, 2, 2], dtype=np.int64),
                np.array([0, 1, 1], dtype=np.int64),
            ]
        )
    else:
        events = event_scan_events(
            t_base + offsets,
            np.array([2, 2, 2]),
            np.array([2, 2, 2]),
            np.array([0, 1, 1]),
            dt_ms=dt_ms,
            n_steps=1,
            t0_us=t_base,
            vw=4,
            vh=4,
        )
    ov = {"simple": {"t_ref_ms": t_ref_ms}} if t_ref_ms != 0.0 else None
    p = _as_f32(make_lif_params(("simple", "simple", "complex"), overrides=ov))
    groups = np.array([0, 0, 1], dtype=np.int64)
    blocks = local_inhibition_blocks(
        groups,
        li_pre=np.array([1, 0]),
        li_post=np.array([0, 1]),
        li_weight=np.array([8.0, 8.0]),
    )
    kw = dict(
        n_steps=1,
        dt_ms=dt_ms,
        t0_ms=t0_ms,
        local_inhibition_groups=jnp.asarray(groups),
        local_inhibition_resolution="event_scan",
        local_inhibition_blocks=blocks,
        event_scan_events=events,
        event_scan_tables=tables,
    )
    return p, kw


def test_mixed_plasticity_mask_within_edge_group_refused():
    """Weight sharing requires uniform plasticity_mask inside each edge_group."""
    p = _as_f32(make_lif_params(("simple", "simple", "simple")))
    eg = np.array([0, 0], dtype=np.int32)
    rp = pcl_rule_params(
        tau=np.full(2, 7.0),
        w_max=np.full(2, 3.0),
        eta=np.full(2, 0.0385),
        f=np.full(2, 0.33),
        lam=np.full(2, 10.0),
        norm=np.full(2, 1.0),
        group=eg,
        n_groups=1,
    )
    with pytest.raises(ValueError, match="plasticity_mask.*edge_group|edge_group.*plasticity_mask"):
        simulate_lif_edge(
            p,
            n_steps=2,
            dt_ms=0.5,
            edge_pre=np.array([0, 1], dtype=np.int32),
            edge_post=np.array([2, 2], dtype=np.int32),
            edge_weight=np.array([1.0, 1.0], dtype=np.float32),
            edge_delay_steps=np.array([1, 1], dtype=np.int32),
            edge_group=eg,
            plasticity_mask=np.array([1.0, 0.0], dtype=np.float32),
            hdp_rule="pcl_stdp",
            hdp_rule_params=rp,
        )


def test_uniform_plasticity_mask_per_edge_group_allowed():
    """Group 0 all-plastic and group 1 all-frozen is accepted and leaves group 1 fixed."""
    p = _as_f32(make_lif_params(("simple", "simple", "simple")))
    eg = np.array([0, 0, 1, 1], dtype=np.int32)
    rp = pcl_rule_params(
        tau=np.full(4, 7.0),
        w_max=np.full(4, 3.0),
        eta=np.full(4, 0.0385),
        f=np.full(4, 0.33),
        lam=np.full(4, 10.0),
        norm=np.full(4, 1.0),
        group=eg,
        n_groups=2,
    )
    out = simulate_lif_edge(
        p,
        n_steps=3,
        dt_ms=0.5,
        edge_pre=np.array([0, 1, 0, 1], dtype=np.int32),
        edge_post=np.array([2, 2, 1, 2], dtype=np.int32),
        edge_weight=np.array([1.0, 1.0, 0.75, 0.75], dtype=np.float32),
        edge_delay_steps=np.array([1, 1, 1, 1], dtype=np.int32),
        edge_group=eg,
        plasticity_mask=np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32),
        hdp_rule="pcl_stdp",
        hdp_rule_params=rp,
        I_ext_pA=jnp.full((3,), 15.0, dtype=jnp.float32),
    )
    w_fin = np.asarray(out["w_final"])
    assert w_fin[0] == pytest.approx(w_fin[1])
    assert w_fin[0] != pytest.approx(1.0)
    assert w_fin[2] == pytest.approx(0.75)
    assert w_fin[3] == pytest.approx(0.75)


def test_lif_step_refractory_cells_do_not_consume_cap_slots():
    """Hard-refractory cells must be excluded before cap_rounds selection."""
    p = _as_f32(
        make_lif_params(
            ("simple", "simple"),
            {
                "simple": {
                    "tau_m_ms": 20.0,
                    "v_thresh_mV": 10.0,
                    "v_reset_mV": 0.0,
                    "v_min_mV": -20.0,
                    "eta_rp_mV": 0.0,
                    "tau_rp_ms": 5.0,
                    "tau_sra_ms": 100.0,
                    "delta_sra_mV": 0.0,
                    "t_ref_ms": 2.0,
                }
            },
        )
    )
    # Cell 0 just spiked at t=0.0 (refractory at t=0.5); cell 1 never spiked.
    state = (
        jnp.zeros((2,), dtype=jnp.float32),
        jnp.zeros((2,), dtype=jnp.float32),
        jnp.asarray([0.0, -1.0e30], dtype=jnp.float32),
    )
    (_, spk) = lif_step(
        state,
        jnp.asarray([25.0, 25.0], dtype=jnp.float32),
        jnp.asarray([0, 0], dtype=jnp.int32),
        0.5,
        p,
        0.5,
        cap_rounds=1,
        cap_order="ascending",
    )
    assert [bool(x) for x in spk] == [False, True]

    # Grouped cap path must behave identically.
    (_, spk_g) = lif_step(
        state,
        jnp.asarray([25.0, 25.0], dtype=jnp.float32),
        jnp.asarray([0, 0], dtype=jnp.int32),
        0.5,
        p,
        0.5,
        cap_rounds=1,
        cap_order="ascending",
        cap_groups=jnp.asarray([0, 0], dtype=jnp.int32),
    )
    assert [bool(x) for x in spk_g] == [False, True]


def test_event_scan_refuses_positive_t_ref_ms():
    """event_scan does not implement hard refractory t_ref_ms > 0."""
    p, kw = _event_scan_fixture(t_ref_ms=2.0)
    with pytest.raises(ValueError, match="t_ref_ms"):
        simulate_lif_edge(p, **kw)


def test_event_scan_refuses_nonfinite_negative_bool_t_ref_ms():
    """event_scan rejects non-finite, negative, and bool t_ref_ms arrays."""
    p_ok, kw = _event_scan_fixture()
    for bad in (-1.0, math.nan, math.inf):
        p_bad = p_ok._replace(t_ref_ms=jnp.asarray([bad, 0.0, 0.0], dtype=jnp.float32))
        with pytest.raises(ValueError, match="t_ref_ms"):
            simulate_lif_edge(p_bad, **kw)
    p_bool = p_ok._replace(t_ref_ms=jnp.asarray([True, False, False], dtype=bool))
    with pytest.raises(ValueError, match="t_ref_ms"):
        simulate_lif_edge(p_bool, **kw)


def test_poisson_bg_exact_variance_grad_finite_at_zero_k_and_zero_psi():
    """Double-where guard keeps reverse-mode AD finite at k==0 and psi==0, and accurate when >0."""
    key = jax.random.PRNGKey(0)
    g0 = jnp.zeros((4,), dtype=jnp.float32)

    def loss(dt_ms, tau_ms, rate_hz):
        g_next, g_avg = poisson_bg_conductance_step(
            key, g0, rate_hz, dt_ms, 1.5, tau_ms, exact_variance=True
        )
        return jnp.sum(g_next) + jnp.sum(g_avg)

    # rate_hz == 0 forces k == 0 everywhere.
    k_zero = jax.random.poisson(jax.random.split(key)[0], jnp.float32(0.0), shape=g0.shape)
    assert bool(jnp.all(k_zero == 0))
    g_dt, g_tau = jax.grad(loss, argnums=(0, 1))(0.5, 5.0, 0.0)
    assert math.isfinite(float(g_dt))
    assert math.isfinite(float(g_tau))

    # dt/tau = 1e-24 underflows x^2 / 12 to exact 0.0 in float32 while lam=1.0 gives k > 0.
    dt_u, tau_u, rate_u = jnp.float32(1e-24), jnp.float32(1.0), jnp.float32(1e27)
    x_u = dt_u / tau_u
    psi_u = jnp.maximum(
        (x_u * x_u) / 12.0 - (x_u * x_u * x_u) / 12.0 + (17.0 * (x_u**4)) / 360.0,
        jnp.float32(0.0),
    )
    assert float(psi_u) == 0.0
    k_u = jax.random.poisson(
        jax.random.split(key)[0], rate_u * jnp.float32(1e-3) * dt_u, shape=g0.shape
    )
    assert bool(jnp.any(k_u > 0))
    g_dt_s, g_tau_s = jax.grad(loss, argnums=(0, 1))(dt_u, tau_u, rate_u)
    assert math.isfinite(float(g_dt_s))
    assert math.isfinite(float(g_tau_s))

    # Positive control: k > 0 and psi > 0 yields non-zero gradients matching central differences
    # (catches any broken guard that zeros out the variance correction).
    dt_p, tau_p, rate_p = 0.5, 5.0, 10_000.0
    lam_p = rate_p * 1e-3 * dt_p
    k_pois = jax.random.split(key)[0]
    k_mid = jax.random.poisson(k_pois, jnp.float32(lam_p), shape=g0.shape)
    assert bool(jnp.any(k_mid > 0))
    h_dt = 1e-3
    assert bool(
        jnp.array_equal(
            jax.random.poisson(k_pois, jnp.float32(rate_p * 1e-3 * (dt_p + h_dt)), shape=g0.shape),
            jax.random.poisson(k_pois, jnp.float32(rate_p * 1e-3 * (dt_p - h_dt)), shape=g0.shape),
        )
    )
    g_dt_p, g_tau_p = jax.grad(loss, argnums=(0, 1))(dt_p, tau_p, rate_p)
    assert math.isfinite(float(g_dt_p)) and abs(float(g_dt_p)) > 1e-3
    assert math.isfinite(float(g_tau_p)) and abs(float(g_tau_p)) > 1e-3
    fd_dt = (float(loss(dt_p + h_dt, tau_p, rate_p)) - float(loss(dt_p - h_dt, tau_p, rate_p))) / (
        2.0 * h_dt
    )
    h_tau = 1e-2
    fd_tau = (
        float(loss(dt_p, tau_p + h_tau, rate_p)) - float(loss(dt_p, tau_p - h_tau, rate_p))
    ) / (2.0 * h_tau)
    np.testing.assert_allclose(float(g_dt_p), fd_dt, rtol=1e-2, atol=1e-3)
    np.testing.assert_allclose(float(g_tau_p), fd_tau, rtol=1e-2, atol=1e-3)


def test_simulate_lif_edge_traced_tau_syn_and_t_ref_raise_value_error():
    """Traced static-branch params raise clear ValueError instead of TracerArrayConversionError."""
    p = _as_f32(make_lif_params(("simple", "simple")))

    with pytest.raises(ValueError, match="tau_syn_ms"):
        jax.jit(lambda ts: simulate_lif_edge(p._replace(tau_syn_ms=ts), n_steps=1, dt_ms=0.5))(
            p.tau_syn_ms
        )

    with pytest.raises(ValueError, match="plasticity_mask"):
        jax.jit(
            lambda pm: simulate_lif_edge(
                p,
                n_steps=1,
                dt_ms=0.5,
                edge_pre=np.array([0, 1], dtype=np.int32),
                edge_post=np.array([1, 0], dtype=np.int32),
                edge_weight=np.array([1.0, 1.0], dtype=np.float32),
                edge_delay_steps=np.array([1, 1], dtype=np.int32),
                edge_group=np.array([0, 0], dtype=np.int32),
                plasticity_mask=pm,
            )
        )(jnp.array([1.0, 1.0], dtype=jnp.float32))

    groups = jnp.asarray(np.array([0, 0]))
    blocks = local_inhibition_blocks(
        np.array([0, 0]),
        li_pre=np.array([1]),
        li_post=np.array([0]),
        li_weight=np.array([8.0]),
    )
    visit = jnp.asarray(np.array([[[1, 0]]], dtype=np.int32))
    with pytest.raises(ValueError, match="t_ref_ms"):
        jax.jit(
            lambda tr: simulate_lif_edge(
                p._replace(t_ref_ms=tr),
                n_steps=1,
                dt_ms=0.5,
                feed_current=jnp.zeros((1, 2), jnp.float32),
                feed_arrivals=jnp.zeros((1, 2), jnp.float32),
                local_inhibition_rounds=1,
                local_inhibition_groups=groups,
                local_inhibition_resolution="event_order",
                local_inhibition_blocks=blocks,
                local_inhibition_visit_order=visit,
            )
        )(p.t_ref_ms)


@pytest.mark.parametrize(
    "field,bad",
    [
        ("tau_rp_ms", -1.0),
        ("tau_rp_ms", math.inf),
        ("tau_rp_ms", math.nan),
        ("tau_rp_ms", True),
        ("tau_sra_ms", 0.0),
        ("tau_sra_ms", -5.0),
        ("tau_sra_ms", -math.inf),
        ("tau_sra_ms", math.nan),
        ("tau_sra_ms", False),
        ("v_thresh_mV", math.nan),
        ("v_thresh_mV", math.inf),
        ("v_thresh_mV", True),
        ("v_reset_mV", math.nan),
        ("v_reset_mV", False),
        ("v_min_mV", -math.inf),
        ("v_min_mV", True),
        ("eta_rp_mV", math.nan),
        ("eta_rp_mV", True),
        ("delta_sra_mV", math.inf),
        ("delta_sra_mV", False),
        ("tau_syn_ms", 0.0),
    ],
)
def test_lif_param_validators_reject_invalid_fields(field, bad):
    """Both make_lif_params and lif_network_params_from_labels validate all LIF fields."""
    with pytest.raises(ValueError, match=field):
        make_lif_params(("simple",), {"simple": {field: bad}})
    with pytest.raises(ValueError, match=field):
        lif_network_params_from_labels(("simple",), lif_overrides={"simple": {field: bad}})


def test_lif_param_validators_accept_boundary_values_and_reject_bool_drive():
    """tau_rp_ms=0.0 and tau_sra_ms=+inf stay valid; bool drive_overrides rejected."""
    p = make_lif_params(("simple",), {"simple": {"tau_rp_ms": 0.0, "tau_sra_ms": math.inf}})
    assert float(p.tau_rp_ms[0]) == 0.0
    assert math.isinf(float(p.tau_sra_ms[0])) and float(p.tau_sra_ms[0]) > 0.0

    # Unbuilt PCL type override stays allowed.
    net = lif_network_params_from_labels(("simple",), lif_overrides={"complex": {"tau_rp_ms": 0.0}})
    assert net.n_neurons == 1

    for bad_drive in (True, False, np.bool_(True), math.nan, math.inf):
        with pytest.raises(ValueError, match="drive_overrides"):
            lif_network_params_from_labels(("simple",), drive_overrides={"simple": bad_drive})


def test_event_scan_accepts_float_exact_us_and_refuses_sub_us():
    """Exact microsecond values with binary-float rounding (e.g. 0.29, 1.14) are accepted."""
    p, kw = _event_scan_fixture(dt_ms=0.29, t0_ms=1.14)
    out = simulate_lif_edge(p, **kw)
    assert out["spikes"].shape == (1, 3)

    p_bad, kw_bad = _event_scan_fixture(dt_ms=0.1234, t0_ms=0.0)
    with pytest.raises(ValueError, match="dt_ms"):
        simulate_lif_edge(p_bad, **kw_bad)


def test_grouped_first_r_empty_population():
    """Empty populations return an empty bool mask without broadcast errors."""
    raw = jnp.zeros((0,), dtype=bool)
    group_of = jnp.zeros((0,), dtype=jnp.int32)
    visit = jnp.zeros((0,), dtype=jnp.int32)
    out = _grouped_first_r(raw, group_of, visit, 1)
    assert out.shape == (0,)
    assert out.dtype == bool


def test_low_scalar_and_index_guards():
    """Reject bool n_steps/t0_ms/step_idx/step_index and invalid edge_group dtypes/dims."""
    p = _as_f32(make_lif_params(("simple", "simple")))

    with pytest.raises(ValueError, match="n_steps"):
        simulate_lif_edge(p, n_steps=True, dt_ms=0.5)

    with pytest.raises(ValueError, match="t0_ms"):
        simulate_lif_edge(p, n_steps=1, dt_ms=0.5, t0_ms=True)

    edges = dict(
        edge_pre=np.array([0, 1], dtype=np.int32),
        edge_post=np.array([1, 0], dtype=np.int32),
        edge_weight=np.array([1.0, 1.0], dtype=np.float32),
        edge_delay_steps=np.array([1, 1], dtype=np.int32),
    )
    for bad_eg in (
        np.array([[0, 1]], dtype=np.int32),
        np.array([True, False], dtype=bool),
        np.array([0.0, 1.5], dtype=np.float32),
        np.array([0.0, 1.0], dtype=np.float32),
    ):
        with pytest.raises(ValueError, match="edge_group"):
            simulate_lif_edge(p, n_steps=1, dt_ms=0.5, edge_group=bad_eg, **edges)

    base = simulate_lif_edge(p, n_steps=1, dt_ms=0.5, return_state=True)
    for bad_step in (True, False, 1.5, 1.0):
        st = dict(base["lif_state"])
        st["step_index"] = bad_step
        with pytest.raises(ValueError, match="step_index"):
            simulate_lif_edge(p, n_steps=1, dt_ms=0.5, init_state=st)

    ring = jnp.zeros((2, 3), dtype=jnp.float32)
    spk = jnp.ones((3,), dtype=jnp.float32)
    for bad_step_idx in (True, np.bool_(True), jnp.asarray(True), 0.5, 1.0, np.float32(0.5), jnp.asarray(0.5)):
        with pytest.raises(ValueError, match="step_idx"):
            delay_ring_push_pop(ring, spk, bad_step_idx)
    delayed, next_ring = jax.jit(delay_ring_push_pop)(ring, spk, jnp.int32(1))
    assert delayed.shape == (3,)
    assert next_ring.shape == (2, 3)

    # Passing a non-JAX uint32 array key still succeeds cleanly (converted with jnp.asarray).
    out = simulate_lif_edge(p, n_steps=1, dt_ms=0.5, key=np.array([0, 1], dtype=np.uint32))
    assert out["spikes"].shape == (1, 2)
