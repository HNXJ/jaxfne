"""Tests of lif izh hh, merged from 5 files; each part starts with its old file name."""
from __future__ import annotations

import inspect
import json
import math
import warnings
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne import compilation_registry, emitters_hh
from jaxfne import neuronal_tensor as nt
from jaxfne._model import Model
from jaxfne._model_simulate import _SHARED_COMPILED_CACHE
from jaxfne._model_tune import _dense_recurrent_weight_host, _model_with_scalar_parameter
from jaxfne.emitters import EdgeList, materialize_dense_W_from_edge_list, resolve_edge_weight
from jaxfne.emitters_adex import AdExParams
from jaxfne.emitters_adex2comp import AdEx2CompParams
from jaxfne.emitters_hh import (
    HHParams,
    _host_all,
    _prepare_hh_multi_scan,
    _prepare_hh_single_scan,
    _run_hh_multi_scan,
    _run_hh_scan,
    graded_syn_step,
    make_hh_params,
    ou_step,
    reference_4comp_morphology,
    simulate_hh,
    simulate_hh_batch,
)
from jaxfne.emitters_homeostatic_ei import (
    _homeostasis_cubic_penalty_coupled,
    _soft_bound,
    make_minimal_ei_params,
    simulate_homeostatic_ei,
)
from jaxfne.emitters_lif import (
    LIFNetworkParams,
    _grouped_first_r,
    delay_ring_push_pop,
    lif_network_params_from_labels,
    lif_step,
    make_lif_params,
    poisson_bg_conductance_step,
    simulate_lif_edge,
)
from jaxfne.emitters_rate import (
    check_relu_fixed_point_and_stability,
    make_rate_params,
    simulate_rate_edge,
)
from jaxfne.hdp_rules_pcl import rule_params as pcl_rule_params
from jaxfne.pcl_topology import (
    event_scan_events,
    event_scan_tables,
    local_inhibition_blocks,
)
from jaxfne.solvers import (
    DiffraxSolver,
    EulerSolver,
    SolverConfig,
    _checked_steps,
    euler_scan,
    solve_ode,
)

# --- lif_edge_guards ---
# Guard and edge-case regression tests for ``jaxfne.emitters_lif``.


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


# --- lif_shared_compile_cache_b54 ---
# Regression tests for shared LIF compile cache and LIF safety fixes.


def _lif_model(
    n_e: int = 8,
    n_i: int = 4,
    *,
    drive_mv: float = 2.5,
    local_inhibition: list[dict] | None = None,
) -> Model:
    """Build a spiking two-population E/I LIF model with recurrent edges."""
    n = n_e + n_i
    conns = [
        nt.InterConnection(
            source_layer="L4",
            source_neuron_type="E",
            target_layer="L4",
            target_neuron_type="E",
            mechanism="AMPA",
            static=nt.StaticParams(dT_ms=1.0),
            delay_ms=1.0,
        ),
        nt.InterConnection(
            source_layer="L4",
            source_neuron_type="E",
            target_layer="L4",
            target_neuron_type="PV",
            mechanism="AMPA",
            static=nt.StaticParams(dT_ms=1.0),
            delay_ms=1.0,
        ),
        nt.InterConnection(
            source_layer="L4",
            source_neuron_type="PV",
            target_layer="L4",
            target_neuron_type="E",
            mechanism="GABA_A",
            static=nt.StaticParams(dT_ms=1.0),
            delay_ms=1.0,
        ),
    ]
    tensor = nt.NeuronalTensor(
        name="lif-shared-cache-test",
        areas=[
            nt.Area(
                name="V1",
                layers=[
                    nt.Layer(
                        name="L4",
                        n_neurons=n,
                        neuron_types=[
                            nt.NeuronType.make("E"),
                            nt.NeuronType.make("PV"),
                        ],
                    )
                ],
                inter_connections=conns,
            )
        ],
    )
    model = jtfne.construct(
        tensor,
        nt.RuntimeConfiguration(seed=0, dt_ms=0.5, duration_ms=20.0, emitter="lif"),
    )
    emitter = model.params["emitter"]
    assert isinstance(emitter, LIFNetworkParams)
    # Heterogeneous supra-threshold drive avoids lockstep clipping at v_min_mV
    # so synaptic_gain changes both trajectories and population spike rates.
    drive_vec = jnp.linspace(float(drive_mv) - 0.8, float(drive_mv) + 0.5, n, dtype=emitter.drive.dtype)
    emitter = replace(emitter, drive=drive_vec)
    params = dict(model.params)
    params["emitter"] = emitter

    from jaxfne._edge_class_storage import materialize_edge_list_arrays

    edges = params["edge_list"]
    if edges.weight_storage != "per_edge":
        params["edge_list"] = materialize_edge_list_arrays(
            edges, presynaptic_sign=np.asarray(emitter.sign, dtype=float)
        )

    static = dict(model.static)
    if local_inhibition is not None:
        lif_static = dict(static.get("lif", {}))
        lif_static["local_inhibition"] = list(local_inhibition)
        lif_static["local_inhibition_group_of_neuron"] = [0] * n
        static["lif"] = lif_static

    return Model(cfg=model.cfg, params=params, static=static)


def _compiled_elsewhere_warnings(caught: list[warnings.WarningMessage]) -> list[warnings.WarningMessage]:
    return [
        w
        for w in caught
        if issubclass(w.category, UserWarning)
        and "was compiled again for another Model" in str(w.message)
    ]


@pytest.mark.parametrize("parameter", ["drive_gain", "synaptic_gain"])
def test_lif_serial_tune_uses_shared_compile_cache_zero_warnings_and_parity(parameter: str):
    model = _lif_model(n_e=8, n_i=4, drive_mv=2.5)
    assert int(model.params["edge_list"].n_edges) > 0
    rt = jtfne.RuntimeConfig(recurrent_backend="edge_list", jit=True, recompilation_guard="warning")
    sim = jtfne.Simulation(duration_ms=40.0, dt_ms=0.5, seed=3, runtime=rt)

    # Non-vacuous check: baseline model spikes.
    probe = model.simulate(sim)
    assert float(np.asarray(probe.spikes).sum()) > 0.0

    obj = jtfne.objective().loss("rate_loss", target=25.0, metric="spike_rate_hz_mean")
    bounds = (0.5, 2.5)

    compilation_registry.reset()
    compilation_registry.set_mode("warning")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_serial = model.tune(
            objective=obj,
            parameter=parameter,
            bounds=bounds,
            steps=6,
            seed=5,
            simulation=sim,
            batch_candidates=False,
        )

    again = _compiled_elsewhere_warnings(caught)
    assert len(again) == 0, (
        f"Expected 0 compiled_elsewhere warnings for serial {parameter} tune, "
        f"got {len(again)}: {[str(w.message) for w in again[:3]]}"
    )

    lif_shared = [k for k in _SHARED_COMPILED_CACHE if isinstance(k, tuple) and k and k[0] == "simulate_lif"]
    assert len(lif_shared) == 1, f"Expected 1 shared simulate_lif entry, got {len(lif_shared)}"

    scores_serial = [h["score"] for h in res_serial.summary["candidate_history"]]
    assert all(s is not None and np.isfinite(s) for s in scores_serial)
    assert len(set(round(float(s), 9) for s in scores_serial)) > 1, "Scores must vary across candidates"

    res_batch = model.tune(
        objective=obj,
        parameter=parameter,
        bounds=bounds,
        steps=6,
        seed=5,
        simulation=sim,
        batch_candidates=True,
    )
    scores_batch = [h["score"] for h in res_batch.summary["candidate_history"]]
    assert res_serial.summary["best_parameter_value"] == res_batch.summary["best_parameter_value"]
    assert scores_serial == scores_batch


def test_lif_shared_cache_no_stale_closure_across_weights_drive_and_params():
    base = _lif_model(n_e=8, n_i=4, drive_mv=2.5)
    edges_a = base.params["edge_list"]
    edges_b = replace(edges_a, weight=edges_a.weight * 2.5)
    em_a = base.params["emitter"]
    em_b = replace(em_a, drive=em_a.drive * 1.4, v_thresh_mV=em_a.v_thresh_mV + 0.5)

    model_a = Model(cfg=base.cfg, params={**base.params, "edge_list": edges_a, "emitter": em_a}, static=base.static)
    model_b = Model(cfg=base.cfg, params={**base.params, "edge_list": edges_b, "emitter": em_b}, static=base.static)
    model_w_only = Model(cfg=base.cfg, params={**base.params, "edge_list": edges_b, "emitter": em_a}, static=base.static)

    rt_jit = jtfne.RuntimeConfig(recurrent_backend="edge_list", jit=True, recompilation_guard="exception")
    rt_eager = jtfne.RuntimeConfig(recurrent_backend="edge_list", jit=False)
    sim_jit = jtfne.Simulation(duration_ms=40.0, dt_ms=0.5, seed=1, runtime=rt_jit)
    sim_eager = jtfne.Simulation(duration_ms=40.0, dt_ms=0.5, seed=1, runtime=rt_eager)

    compilation_registry.reset()
    compilation_registry.set_mode("exception")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out_a = model_a.simulate(sim_jit)
        out_w = model_w_only.simulate(sim_jit)
        out_b = model_b.simulate(sim_jit)

    assert _compiled_elsewhere_warnings(caught) == []

    ref_a = model_a.simulate(sim_eager)
    ref_w = model_w_only.simulate(sim_eager)
    ref_b = model_b.simulate(sim_eager)

    np.testing.assert_array_equal(np.asarray(out_a.V_m), np.asarray(ref_a.V_m))
    np.testing.assert_array_equal(np.asarray(out_a.spikes), np.asarray(ref_a.spikes))
    np.testing.assert_array_equal(np.asarray(out_w.V_m), np.asarray(ref_w.V_m))
    np.testing.assert_array_equal(np.asarray(out_w.spikes), np.asarray(ref_w.spikes))
    np.testing.assert_array_equal(np.asarray(out_b.V_m), np.asarray(ref_b.V_m))
    np.testing.assert_array_equal(np.asarray(out_b.spikes), np.asarray(ref_b.spikes))

    assert not np.array_equal(np.asarray(out_a.V_m), np.asarray(out_w.V_m))
    assert not np.array_equal(np.asarray(out_a.V_m), np.asarray(out_b.V_m))
    assert not np.array_equal(np.asarray(out_w.V_m), np.asarray(out_b.V_m))


def test_lif_inhibition_spec_without_rounds_does_not_keyerror():
    from jaxfne._model_simulate import (
        _simulate_lif,
        _simulate_lif_param_dict_candidate_batch_arrays,
    )

    model = _lif_model(
        n_e=8,
        n_i=4,
        drive_mv=2.5,
        local_inhibition=[{"order": "ascending"}],
    )
    rt = jtfne.RuntimeConfig(recurrent_backend="edge_list", jit=True)
    sim = jtfne.Simulation(duration_ms=20.0, dt_ms=0.5, seed=0, runtime=rt)

    with pytest.raises(ValueError, match="cap_groups is set but cap_rounds is None"):
        _simulate_lif(model, sim, rt)

    with pytest.raises(ValueError, match="cap_groups is set but cap_rounds is None"):
        _simulate_lif_param_dict_candidate_batch_arrays(
            model, sim, ("drive_gain",), [[0.8, 1.2]], [0, 0]
        )


def test_dense_recurrent_weight_host_supports_lif_network_params():
    model = _lif_model(n_e=6, n_i=2, drive_mv=2.5)
    emitter = model.params["emitter"]
    edges = model.params["edge_list"]
    assert isinstance(emitter, LIFNetworkParams)
    assert edges.n_edges > 0

    w_host = _dense_recurrent_weight_host(model)
    expected = np.asarray(
        materialize_dense_W_from_edge_list(
            edges,
            emitter.n_neurons,
            dtype=emitter.drive.dtype,
            presynaptic_sign=emitter.sign,
        ),
        dtype=float,
    )
    assert w_host.shape == (emitter.n_neurons, emitter.n_neurons)
    np.testing.assert_array_equal(w_host, expected)


# --- lif_tune_and_nonizhi_util_b50 ---
# Regression tests for B50-J: LIF synaptic_gain, EdgeList optional dtypes, and non-Izhikevich util helpers.


def _izhi_model(n: int = 8):
    cfg = (
        jtfne.Configuration()
        .runtime(seed=1, dtype="float32", duration_ms=10.0, dt_ms=0.5, recurrent_backend="edge_list")
        .column(name="c", layers=["L4"], n=n)
        .cell_types({"E": 1.0})
        .set_emitter("izhikevich", "cortical_eig")
        .probes(["spikes"])
    )
    return jtfne.construct(cfg)


def _lif_model_lif_tune_and_nonizhi_util_b50(n: int = 6):
    conn = nt.InterConnection(
        source_layer="L4",
        source_neuron_type="E",
        target_layer="L4",
        target_neuron_type="E",
        mechanism="AMPA",
        static=nt.StaticParams(dT_ms=5.0),
        delay_ms=1.0,
    )
    tensor = nt.NeuronalTensor(
        name="lif-b50",
        areas=[
            nt.Area(
                name="V1",
                layers=[
                    nt.Layer(
                        name="L4",
                        n_neurons=n,
                        neuron_types=[nt.NeuronType.make("E"), nt.NeuronType.make("PV")],
                    )
                ],
                inter_connections=[conn],
            )
        ],
    )
    return jtfne.construct(
        tensor,
        nt.RuntimeConfiguration(seed=0, dt_ms=0.5, duration_ms=1.0, emitter="lif"),
    )


def _adex_model(n: int = 6):
    cfg = (
        jtfne.Configuration()
        .network(name="adex", n=n, cell_types={"E": 0.5, "PV": 0.5})
        .emitter(family="adex", adex_decay="exp")
    )
    return jtfne.construct(cfg)


def _adex2comp_model(n: int = 6):
    cfg = (
        jtfne.Configuration()
        .network(name="V1", n=n, cell_types={"E": 0.5, "PV": 0.5})
        .emitter(family="adex2comp", adex_decay="exp")
        .cell_params({"cell_type": "E"}, {"alpha_soma": 0.5, "g_c_nS": 10.0})
        .cell_params({"cell_type": "PV"}, {"alpha_soma": 1.0, "g_c_nS": 0.0})
        .runtime(seed=0)
    )
    return jtfne.construct(cfg)


def _hh_model(n: int = 4):
    cfg = (
        jtfne.configuration()
        .network(n=n, cell_types={"E": 0.5, "Ig": 0.25, "Il": 0.25})
        .emitter(family="hh")
        .mechanisms(
            name="ampa",
            kind="receptor",
            params={
                "tau_ms": 2.0,
                "reversal_mV": 0.0,
                "tau_r_ms": 0.2,
                "slope_mV": 5.0,
                "v_th_mV": -20.0,
                "s0": 0.1,
            },
        )
        .connections(
            name="e_all",
            source={"cell_type": "E"},
            target={},
            probability=None,
            weight=2.5,
            mechanism="ampa",
            sign="excitatory",
        )
        .connectivity(edge_seed=0)
    )
    return jtfne.construct(cfg)


def _jansen_rit_model(n: int = 4):
    return jtfne.construct(jtfne.configuration().network(n=n).emitter(family="jansen_rit"))


def test_synaptic_gain_on_lif_network_params():
    model = _lif_model_lif_tune_and_nonizhi_util_b50(n=6)
    assert isinstance(model.params["emitter"], LIFNetworkParams)
    base_edges = model.params["edge_list"]
    assert base_edges.n_edges > 0
    base_w = np.asarray(
        resolve_edge_weight(
            base_edges,
            base_edges.weight.dtype,
            presynaptic_sign=model.params["emitter"].sign,
        ),
        dtype=np.float64,
    )

    scaled = _model_with_scalar_parameter(model, "synaptic_gain", 2.0)
    scaled_edges = scaled.params["edge_list"]
    scaled_w = np.asarray(
        resolve_edge_weight(
            scaled_edges,
            scaled_edges.weight.dtype,
            presynaptic_sign=scaled.params["emitter"].sign,
        ),
        dtype=np.float64,
    )
    np.testing.assert_allclose(scaled_w, base_w * 2.0, rtol=1e-6, atol=1e-6)


def test_synaptic_gain_refuses_emitter_without_v0_or_drive():
    model = _adex_model(n=6)
    with pytest.raises(ValueError, match="synaptic_gain"):
        _model_with_scalar_parameter(model, "synaptic_gain", 1.5)


def test_edge_list_optional_array_dtypes_roundtrip_x64():
    prev_x64 = bool(jax.config.read("jax_enable_x64"))
    try:
        jax.config.update("jax_enable_x64", True)
        edges = EdgeList(
            pre=jnp.asarray([0, 1], dtype=jnp.int32),
            post=jnp.asarray([1, 0], dtype=jnp.int32),
            weight=jnp.asarray([], dtype=jnp.float64),
            receptor_index=jnp.asarray([0, 1], dtype=jnp.int32),
            tau_ms=jnp.asarray([], dtype=jnp.float64),
            delay_steps=jnp.asarray([], dtype=jnp.int32),
            tau_storage="from_mechanism_table",
            delay_storage="uniform_zero",
            mechanism_tau_table=jnp.asarray([2.123456789012345, 5.987654321098765], dtype=jnp.float64),
            weight_storage="magnitude_times_presynaptic_sign",
            weight_magnitude=jnp.asarray(0.1234567890123456, dtype=jnp.float64),
            mechanism_weight_magnitude_table=jnp.asarray(
                [0.3333333333333333, 0.7777777777777778], dtype=jnp.float64
            ),
        )
        payload = json.loads(json.dumps(edges.to_dict()))
        dtypes = payload["array_dtypes"]
        assert dtypes["mechanism_tau_table"] == "float64"
        assert dtypes["weight_magnitude"] == "float64"
        assert dtypes["mechanism_weight_magnitude_table"] == "float64"

        rebuilt = EdgeList.from_dict(payload)
        assert rebuilt.mechanism_tau_table is not None
        assert rebuilt.weight_magnitude is not None
        assert rebuilt.mechanism_weight_magnitude_table is not None
        assert rebuilt.mechanism_tau_table.dtype == jnp.float64
        assert rebuilt.weight_magnitude.dtype == jnp.float64
        assert rebuilt.mechanism_weight_magnitude_table.dtype == jnp.float64
        np.testing.assert_array_equal(
            np.asarray(rebuilt.mechanism_tau_table),
            np.asarray(edges.mechanism_tau_table),
        )
        np.testing.assert_array_equal(
            np.asarray(rebuilt.weight_magnitude),
            np.asarray(edges.weight_magnitude),
        )
        np.testing.assert_array_equal(
            np.asarray(rebuilt.mechanism_weight_magnitude_table),
            np.asarray(edges.mechanism_weight_magnitude_table),
        )
    finally:
        jax.config.update("jax_enable_x64", prev_x64)


def test_edge_list_optional_array_dtypes_x32_no_warning_and_backward_compat():
    prev_x64 = bool(jax.config.read("jax_enable_x64"))
    try:
        jax.config.update("jax_enable_x64", False)
        edges = EdgeList(
            pre=jnp.asarray([0, 1], dtype=jnp.int32),
            post=jnp.asarray([1, 0], dtype=jnp.int32),
            weight=jnp.asarray([], dtype=jnp.float32),
            receptor_index=jnp.asarray([0, 1], dtype=jnp.int32),
            tau_ms=jnp.asarray([], dtype=jnp.float32),
            delay_steps=jnp.asarray([], dtype=jnp.int32),
            tau_storage="from_mechanism_table",
            delay_storage="uniform_zero",
            mechanism_tau_table=np.asarray([2.0, 5.0], dtype=np.float64),
            weight_storage="magnitude_times_presynaptic_sign",
            weight_magnitude=np.asarray(0.25, dtype=np.float64),
            mechanism_weight_magnitude_table=np.asarray([0.25, 0.5], dtype=np.float64),
        )
        payload = json.loads(json.dumps(edges.to_dict()))
        assert payload["array_dtypes"]["mechanism_tau_table"] == "float64"
        assert payload["array_dtypes"]["weight_magnitude"] == "float64"
        assert payload["array_dtypes"]["mechanism_weight_magnitude_table"] == "float64"

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rebuilt = EdgeList.from_dict(payload)
        assert not any("float64" in str(w.message) for w in caught)
        assert rebuilt.mechanism_tau_table is not None
        assert rebuilt.weight_magnitude is not None
        assert rebuilt.mechanism_weight_magnitude_table is not None
        assert rebuilt.mechanism_tau_table.dtype == jnp.float32
        assert rebuilt.weight_magnitude.dtype == jnp.float32
        assert rebuilt.mechanism_weight_magnitude_table.dtype == jnp.float32

        # Backward compatibility: old dicts lacking optional keys in array_dtypes still load.
        legacy_payload = dict(payload)
        legacy_dtypes = dict(payload["array_dtypes"])
        for k in (
            "mechanism_tau_table",
            "weight_magnitude",
            "mechanism_weight_magnitude_table",
        ):
            legacy_dtypes.pop(k)
        legacy_payload["array_dtypes"] = legacy_dtypes
        legacy_rebuilt = EdgeList.from_dict(legacy_payload)
        assert legacy_rebuilt.mechanism_tau_table is not None
        assert legacy_rebuilt.weight_magnitude is not None
        assert legacy_rebuilt.mechanism_weight_magnitude_table is not None

        # None optional fields are omitted from array_dtypes.
        plain = EdgeList(
            pre=jnp.asarray([0], dtype=jnp.int32),
            post=jnp.asarray([0], dtype=jnp.int32),
            weight=jnp.asarray([1.0], dtype=jnp.float32),
            receptor_index=jnp.asarray([0], dtype=jnp.int32),
            tau_ms=jnp.asarray([2.0], dtype=jnp.float32),
        )
        plain_dtypes = plain.to_dict()["array_dtypes"]
        for k in (
            "mechanism_tau_table",
            "weight_magnitude",
            "mechanism_weight_magnitude_table",
        ):
            assert k not in plain_dtypes
    finally:
        jax.config.update("jax_enable_x64", prev_x64)


def test_validate_model_accepts_default_non_izhi_models():
    adex = _adex_model(n=6)
    assert isinstance(adex.params["emitter"], AdExParams)
    assert bool(jnp.all(jnp.isnan(adex.params["emitter"].Vpeak_mV)))
    assert jtfne.validate_model(adex) == []

    adex2 = _adex2comp_model(n=6)
    assert isinstance(adex2.params["emitter"], AdEx2CompParams)
    assert jtfne.validate_model(adex2) == []

    lif = _lif_model_lif_tune_and_nonizhi_util_b50(n=6)
    assert isinstance(lif.params["emitter"], LIFNetworkParams)
    assert jtfne.validate_model(lif) == []

    hh = _hh_model(n=4)
    assert isinstance(hh.params["emitter"], HHParams)
    assert jtfne.validate_model(hh) == []

    jr = _jansen_rit_model(n=4)
    assert jtfne.validate_model(jr) == []


def test_validate_model_catches_oob_edge_indices_on_lif():
    lif = _lif_model_lif_tune_and_nonizhi_util_b50(n=6)
    edges = lif.params["edge_list"]
    n_units = lif.params["emitter"].n_neurons

    bad_pre = edges.pre.at[0].set(n_units + 5)
    bad_post = edges.post.at[0].set(-1)
    bad_model = replace(
        lif,
        params={**lif.params, "edge_list": replace(edges, pre=bad_pre, post=bad_post)},
    )
    warns = jtfne.validate_model(bad_model)
    assert any("edge_list.pre" in w and "out of bounds" in w for w in warns)
    assert any("edge_list.post" in w and "out of bounds" in w for w in warns)


def test_validate_model_catches_nonfinite_primary_param_on_non_izhi():
    lif = _lif_model_lif_tune_and_nonizhi_util_b50(n=6)
    bad_lif = replace(
        lif,
        params={
            **lif.params,
            "emitter": replace(lif.params["emitter"], drive=lif.params["emitter"].drive.at[0].set(jnp.nan)),
        },
    )
    assert any("drive" in w and "non-finite" in w for w in jtfne.validate_model(bad_lif))

    adex = _adex_model(n=6)
    bad_adex = replace(
        adex,
        params={
            **adex.params,
            "emitter": adex.params["emitter"]._replace(C_pF=adex.params["emitter"].C_pF.at[0].set(jnp.nan)),
        },
    )
    assert any("C_pF" in w and "non-finite" in w for w in jtfne.validate_model(bad_adex))

    adex2 = _adex2comp_model(n=6)
    bad_adex2 = replace(
        adex2,
        params={
            **adex2.params,
            "emitter": adex2.params["emitter"]._replace(Cs_pF=adex2.params["emitter"].Cs_pF.at[0].set(jnp.inf)),
        },
    )
    assert any("Cs_pF" in w and "non-finite" in w for w in jtfne.validate_model(bad_adex2))

    hh = _hh_model(n=4)
    bad_hh = replace(
        hh,
        params={
            **hh.params,
            "emitter": hh.params["emitter"]._replace(
                gNa_mS_cm2=hh.params["emitter"].gNa_mS_cm2.at[0].set(jnp.nan)
            ),
        },
    )
    assert any("gNa_mS_cm2" in w and "non-finite" in w for w in jtfne.validate_model(bad_hh))


@pytest.mark.parametrize(
    ("builder", "small_kw", "large_kw"),
    [
        (_izhi_model, {"n": 4}, {"n": 8}),
        (_adex_model, {"n": 4}, {"n": 6}),
        (_adex2comp_model, {"n": 4}, {"n": 6}),
        (_lif_model_lif_tune_and_nonizhi_util_b50, {"n": 4}, {"n": 8}),
        (_hh_model, {"n": 4}, {"n": 8}),
    ],
    ids=["IzhikevichParams", "AdExParams", "AdEx2CompParams", "LIFNetworkParams", "HHParams"],
)
def test_model_diff_reports_n_units_for_all_five_families(builder, small_kw, large_kw):
    a = builder(**small_kw)
    b = builder(**large_kw)
    diff = jtfne.model_diff(a, b)
    assert "n_units" in diff
    na, nb = diff["n_units"]
    assert na < nb


# --- homeo_solvers_rate_guards ---
# Regression tests for guards in homeostatic_ei, solvers, rate, and adex_destexhe.


def _decay(y, t):
    return -y


# ---------------------------------------------------------------------------
# H1: freeze_G / freeze_H bypass rule call and bounding
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bound_mode", ["minimal", "stable"])
def test_freeze_g_and_h_bypass_rules_and_bounds(bound_mode):
    base = make_minimal_ei_params(2, G_max=5.0, H_min=0.1, H_max=10.0)
    # Place G0 and H0 strictly off the midpoint (and even outside bounds).
    G_frozen = jnp.array([[7.5, -6.5], [0.2, 8.1]])
    H_frozen = jnp.array([12.5, -0.5])
    params = replace(base, G0=G_frozen, H0=H_frozen)

    def boom_cond(x, H, G, is_e):
        raise AssertionError("cond_fn must not be called when freeze_G=True")

    def boom_homeo(x, H, is_e):
        raise AssertionError("homeo_fn must not be called when freeze_H=True")

    _, _, _, G_hist, H_hist, diag = simulate_homeostatic_ei(
        params,
        n_steps=5,
        dt_ms=0.5,
        key=jax.random.PRNGKey(0),
        conductance_rule=boom_cond,
        homeostasis_rule=boom_homeo,
        freeze_G=True,
        freeze_H=True,
        bound_mode=bound_mode,
    )
    assert not bool(diag["error"])
    for t in range(5):
        np.testing.assert_array_equal(np.asarray(G_hist[t]), np.asarray(G_frozen))
        np.testing.assert_array_equal(np.asarray(H_hist[t]), np.asarray(H_frozen))


# ---------------------------------------------------------------------------
# H2: simulate_homeostatic_ei return annotation is a 6-tuple
# ---------------------------------------------------------------------------
def test_simulate_homeostatic_ei_return_annotation_is_6_tuple():
    ann = inspect.signature(simulate_homeostatic_ei).return_annotation
    if isinstance(ann, str):
        assert ann.count("jax.Array") == 5 and "dict[str, Any]" in ann, ann
    else:
        assert len(ann.__args__) == 6, ann


# ---------------------------------------------------------------------------
# M1: emitters_homeostatic_ei validation & empty-population cross guard
# ---------------------------------------------------------------------------
def test_soft_bound_refuses_invalid_or_overflowing_bounds():
    v = jnp.array(0.0)
    with pytest.raises(ValueError, match="lo < hi"):
        _soft_bound(v, jnp.array(1.0), jnp.array(1.0))
    with pytest.raises(ValueError, match="lo < hi"):
        _soft_bound(v, jnp.array(2.0), jnp.array(1.0))
    with pytest.raises(ValueError, match="finite"):
        _soft_bound(v, jnp.array(-1e38, dtype=jnp.float32), jnp.array(3e38, dtype=jnp.float32))
    with pytest.raises(ValueError, match="finite"):
        _soft_bound(v, jnp.array(float("nan")), jnp.array(1.0))


def test_cubic_penalty_coupled_zero_cross_when_population_empty():
    x = jnp.array([2.5, 3.0])
    H = jnp.array([1.0, 1.0])
    # All-E: no I population exists, so cross term must be zero.
    dH_all_e = _homeostasis_cubic_penalty_coupled(x, H, jnp.array([True, True]))
    expected_e = -(x - 1.0) * H
    np.testing.assert_allclose(np.asarray(dH_all_e), np.asarray(expected_e), atol=1e-6)
    # All-I: no E population exists, so cross term must be zero.
    dH_all_i = _homeostasis_cubic_penalty_coupled(x, H, jnp.array([False, False]))
    np.testing.assert_allclose(np.asarray(dH_all_i), np.asarray(expected_e), atol=1e-6)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dt_ms": 0.0},
        {"dt_ms": -0.5},
        {"dt_ms": float("nan")},
        {"dt_ms": float("inf")},
        {"dt_ms": True},
        {"n_steps": 0},
        {"n_steps": -2},
        {"n_steps": True},
    ],
)
def test_simulate_homeostatic_ei_refuses_bad_step_args(kwargs):
    params = make_minimal_ei_params(2)
    call_kwargs = dict(n_steps=4, dt_ms=0.5, key=jax.random.PRNGKey(0))
    call_kwargs.update(kwargs)
    with pytest.raises(ValueError):
        simulate_homeostatic_ei(params, **call_kwargs)


def test_simulate_homeostatic_ei_refuses_bad_params_and_schedule():
    base = make_minimal_ei_params(2)
    key = jax.random.PRNGKey(0)

    bad_params = [
        replace(base, tau_x_ms=jnp.array(0.0)),
        replace(base, tau_G_ms=jnp.array(-1.0)),
        replace(base, tau_H_ms=jnp.array(float("nan"))),
        replace(base, G_min=jnp.array(5.0), G_max=jnp.array(5.0)),
        replace(base, H_min=jnp.array(10.0), H_max=jnp.array(5.0)),
        replace(base, x_min=jnp.array(2.0), x_max=jnp.array(2.0)),
        replace(base, labels=("E",)),
    ]
    for p in bad_params:
        with pytest.raises(ValueError):
            simulate_homeostatic_ei(p, n_steps=4, dt_ms=0.5, key=key)

    with pytest.raises(ValueError):
        simulate_homeostatic_ei(
            replace(base, H_min=jnp.array(-0.5)),
            n_steps=4,
            dt_ms=0.5,
            key=key,
            activation_rule="cubic",
            homeostasis_rule="cubic_penalty",
        )

    with pytest.raises(ValueError):
        simulate_homeostatic_ei(
            base,
            n_steps=4,
            dt_ms=0.5,
            key=key,
            drive_schedule=jnp.zeros((3, 2)),
        )


# ---------------------------------------------------------------------------
# H3 & M7: solvers.py grid validation, euler_scan, and solver_type refusal
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "t_start,t_end,dt",
    [
        (0.0, 1.0, 0.0),
        (0.0, 1.0, -0.1),
        (0.0, 1.0, float("nan")),
        (0.0, 1.0, float("inf")),
        (float("nan"), 1.0, 0.1),
        (0.0, float("inf"), 0.1),
        (2.0, 1.0, 0.1),
    ],
)
def test_checked_steps_and_solvers_refuse_invalid_time_grid(t_start, t_end, dt):
    with pytest.raises(ValueError):
        _checked_steps(t_start, t_end, dt)
    with pytest.raises(ValueError):
        EulerSolver(dt=dt).solve(_decay, jnp.ones(2), t_start, t_end)
    with pytest.raises(ValueError):
        DiffraxSolver(dt=dt).solve(_decay, jnp.ones(2), t_start, t_end)


@pytest.mark.parametrize("bad_n", [-1, True, np.bool_(True), 1.5])
def test_euler_scan_refuses_bad_n_steps(bad_n):
    with pytest.raises(ValueError):
        euler_scan(jnp.ones(2), 0.0, 0.1, bad_n, _decay)


def test_solve_ode_euler_refuses_solver_type():
    cfg = SolverConfig(method="euler", dt=0.1, solver_type="dopri5")
    with pytest.raises(ValueError, match="solver_type"):
        solve_ode(cfg, _decay, jnp.ones(2), 0.0, 1.0)


# ---------------------------------------------------------------------------
# M2 & M3: emitters_rate validation and NaN rejection
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "n_steps,dt_ms",
    [
        (True, 0.5),
        (np.bool_(True), 0.5),
        (4, True),
        (4, np.bool_(True)),
        (4, "0.5"),
    ],
)
def test_simulate_rate_edge_refuses_bool_and_str_step_args(n_steps, dt_ms):
    params = make_rate_params(["E"])
    empty_i = np.zeros(0, dtype=np.int64)
    with pytest.raises(ValueError):
        simulate_rate_edge(
            params,
            n_steps=n_steps,
            dt_ms=dt_ms,
            edge_pre=empty_i,
            edge_post=empty_i,
            edge_weight=np.zeros(0),
            edge_delay_steps=empty_i,
            drive=np.zeros(1),
        )


@pytest.mark.parametrize(
    "field,val",
    [
        ("tau_ms", np.array([float("nan")])),
        ("gain", np.array([float("inf")])),
        ("sigma", np.array([float("nan")])),
        ("sigma", np.array([-0.1])),
        ("r0", np.array([-0.1])),
    ],
)
def test_simulate_rate_edge_refuses_nonfinite_and_negative_params(field, val):
    params = replace(make_rate_params(["E"]), **{field: val})
    empty_i = np.zeros(0, dtype=np.int64)
    with pytest.raises(ValueError):
        simulate_rate_edge(
            params,
            n_steps=4,
            dt_ms=0.5,
            edge_pre=empty_i,
            edge_post=empty_i,
            edge_weight=np.zeros(0),
            edge_delay_steps=empty_i,
            drive=np.zeros(1),
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"tau_ms": float("nan")},
        {"dt_ms": float("inf")},
        {"tol": float("nan")},
        {"W": np.array([[float("nan")]])},
        {"u": np.array([float("inf")])},
        {"r_sim": np.array([float("nan")])},
    ],
)
def test_check_relu_fixed_point_refuses_nonfinite_inputs(kwargs):
    base = dict(
        W=np.array([[0.2]], dtype=np.float64),
        u=np.array([1.0], dtype=np.float64),
        r_sim=np.array([1.25], dtype=np.float64),
        tau_ms=20.0,
        dt_ms=0.5,
        tol=1e-4,
    )
    base.update(kwargs)
    with pytest.raises(ValueError):
        check_relu_fixed_point_and_stability(**base)


# ---------------------------------------------------------------------------
# M8: subset_drive_kwargs refuses empty targets
# ---------------------------------------------------------------------------
def test_subset_drive_kwargs_refuses_empty_targets(monkeypatch):
    from types import SimpleNamespace

    import jaxfne._construct_adex as construct_adex
    from jaxfne.adex_destexhe import subset_drive_kwargs

    monkeypatch.setattr(
        construct_adex,
        "adex_external_drive_kwargs",
        lambda model, sim: {"ext_targets": np.zeros(0, dtype=np.int64)},
    )
    sim = SimpleNamespace(poisson_drive={"seed": 0})
    with pytest.raises(ValueError, match="ext_targets|target"):
        subset_drive_kwargs(object(), sim, 0.5)


# --- hh_guards ---
# Guard tests for tracer safety, dtype casts, validation, AD holds, and edges in ``emitters_hh``.
DT_MS = 0.1
REC = dict(
    receptor_e_rev=(0.0,),
    receptor_tau_r=(0.2,),
    receptor_tau_d=(2.0,),
    receptor_slope=(5.0,),
    receptor_vth=(-20.0,),
)


def _float32_params(labels=("E", "Ig")):
    p = make_hh_params(labels)
    return p._replace(
        **{f: jnp.asarray(getattr(p, f), dtype=jnp.float32) for f in p._fields}
    )


def _single_kwargs(**over):
    kw = dict(
        params=make_hh_params(["E", "Ig"]),
        n_steps=20,
        dt_ms=DT_MS,
        edge_pre=[0],
        edge_post=[1],
        edge_weight=[2.0],
        edge_receptor=[0],
        **REC,
        I_ext=np.asarray([8.0, 0.0], dtype=np.float32),
    )
    kw.update(over)
    return kw


def _multi_kwargs(**over):
    kw = dict(
        params=make_hh_params(["E", "Ig"]),
        n_steps=20,
        dt_ms=0.025,
        morphology=reference_4comp_morphology(),
        stim_comp=2,
        record_comp=0,
        **REC,
        I_ext=np.asarray([8.0, 0.0], dtype=np.float32),
    )
    kw.update(over)
    return kw


# --- Tracer-safe host checks ---
def test_host_all_skips_tracer():
    def f(x):
        return _host_all(x, jnp.float32, x, jnp.isfinite)

    assert bool(jax.jit(f)(jnp.asarray([1.0, 2.0], dtype=jnp.float32))) is True


def test_simulate_hh_single_jit_traced_ou_sigma_tau():
    key = jax.random.PRNGKey(0)
    base = _single_kwargs(params=_float32_params(), ou_key=key)

    def run(sig, tau):
        return simulate_hh(**base, ou_sigma=sig, ou_tau=tau)["V_mV"]

    sig = jnp.asarray([0.02, 0.01], dtype=jnp.float32)
    tau = jnp.asarray([15.0, 25.0], dtype=jnp.float32)
    got = jax.jit(run)(sig, tau)
    ref = run(sig, tau)
    np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=1e-6, atol=1e-6)


def test_simulate_hh_single_jit_traced_ou_sigma_conservative_guards():
    key = jax.random.PRNGKey(0)
    sig = jnp.asarray([0.0, 0.0], dtype=jnp.float32)

    with pytest.raises(ValueError, match="ou_tau"):
        jax.jit(lambda s: simulate_hh(**_single_kwargs(params=_float32_params(), ou_key=key, ou_sigma=s)))(sig)

    with pytest.raises(ValueError, match="ou_key"):
        jax.jit(
            lambda s: simulate_hh(
                **_single_kwargs(
                    params=_float32_params(),
                    ou_key=None,
                    ou_tau=jnp.asarray([20.0, 20.0], dtype=jnp.float32),
                    ou_sigma=s,
                )
            )
        )(sig)


def test_simulate_hh_multi_jit_traced_ou_sigma_tau():
    key = jax.random.PRNGKey(0)
    base = _multi_kwargs(params=_float32_params(), ou_key=key)

    def run(sig, tau):
        return simulate_hh(**base, ou_sigma=sig, ou_tau=tau)["V_mV"]

    sig = jnp.asarray([0.02, 0.01], dtype=jnp.float32)
    tau = jnp.asarray([15.0, 25.0], dtype=jnp.float32)
    got = jax.jit(run)(sig, tau)
    ref = run(sig, tau)
    np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=1e-6, atol=1e-6)


def test_simulate_hh_multi_jit_traced_ou_sigma_conservative_guards():
    key = jax.random.PRNGKey(0)
    sig = jnp.asarray([0.0, 0.0], dtype=jnp.float32)

    with pytest.raises(ValueError, match="ou_tau"):
        jax.jit(lambda s: simulate_hh(**_multi_kwargs(params=_float32_params(), ou_key=key, ou_sigma=s)))(sig)

    with pytest.raises(ValueError, match="ou_key"):
        jax.jit(
            lambda s: simulate_hh(
                **_multi_kwargs(
                    params=_float32_params(),
                    ou_key=None,
                    ou_tau=jnp.asarray([20.0, 20.0], dtype=jnp.float32),
                    ou_sigma=s,
                )
            )
        )(sig)


def test_simulate_hh_multi_grad_wrt_edge_weight_uS():
    base = _multi_kwargs(
        params=_float32_params(),
        edge_pre=[0],
        edge_post=[1],
        edge_receptor=[0],
        edge_post_comp=3,
    )

    def loss(w_us):
        return jnp.mean(simulate_hh(**base, edge_weight_uS=w_us)["V_mV"])

    w0 = jnp.asarray([0.05], dtype=jnp.float32)
    g = np.asarray(jax.grad(loss)(w0))
    assert g.shape == (1,) and np.all(np.isfinite(g)) and float(g[0]) != 0.0
    eps = jnp.float32(1e-3)
    fd = float(loss(w0 + eps) - loss(w0 - eps)) / float(2.0 * eps)
    np.testing.assert_allclose(float(g[0]), fd, rtol=5e-2, atol=1e-6)


def test_simulate_hh_multi_jit_traced_I_ext_in_list():
    base = _multi_kwargs(params=_float32_params())
    base.pop("I_ext")

    def run(i0):
        return simulate_hh(**base, I_ext=[i0, 0.0])["V_mV"]

    i0 = jnp.float32(8.0)
    got = jax.jit(run)(i0)
    ref = simulate_hh(**base, I_ext=[8.0, 0.0])["V_mV"]
    np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=1e-6, atol=1e-6)


def test_simulate_hh_multi_jit_traced_I_ext_nA_in_list():
    base = _multi_kwargs(params=_float32_params())
    base.pop("I_ext")

    def run(i0):
        return simulate_hh(**base, I_ext_nA=[i0, 0.0])["V_mV"]

    i0 = jnp.float32(0.02)
    got = jax.jit(run)(i0)
    ref = simulate_hh(**base, I_ext_nA=[0.02, 0.0])["V_mV"]
    np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=1e-5, atol=1e-5)


def test_simulate_hh_batch_grad_wrt_edge_weight():
    params = _float32_params()
    shared = dict(
        edge_pre=[0],
        edge_post=[1],
        edge_receptor=[0],
        I_ext=np.asarray([8.0, 0.0], dtype=np.float32),
        **REC,
    )

    def loss(w):
        return jnp.mean(
            simulate_hh_batch(
                params, n_steps=20, dt_ms=DT_MS, batch={"edge_weight": w}, **shared
            )["V_mV"]
        )

    w0 = jnp.asarray([[2.0], [4.0]], dtype=jnp.float32)
    g = np.asarray(jax.grad(loss)(w0))
    assert g.shape == (2, 1) and np.all(np.isfinite(g)) and np.any(g != 0.0)


def test_simulate_hh_batch_jit_traced_ou_sigma():
    params = _float32_params()
    keys = jax.random.split(jax.random.PRNGKey(1), 2)
    shared = dict(
        edge_pre=[0],
        edge_post=[1],
        edge_weight=[2.0],
        edge_receptor=[0],
        ou_tau=jnp.asarray([20.0, 20.0], dtype=jnp.float32),
        I_ext=np.asarray([6.0, 0.0], dtype=np.float32),
        **REC,
    )

    def run(sig):
        return simulate_hh_batch(
            params, n_steps=15, dt_ms=DT_MS, batch={"ou_key": keys}, ou_sigma=sig, **shared
        )["V_mV"]

    sig = jnp.asarray([0.02, 0.01], dtype=jnp.float32)
    got = jax.jit(run)(sig)
    ref = run(sig)
    np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=1e-6, atol=1e-6)


# --- noise_gain dtype cast under x64 ---
@pytest.mark.x64
def test_prepare_prevalidated_casts_noise_gain_dtype():
    params32 = _float32_params()
    gain64 = jnp.asarray(1.5, dtype=jnp.float64)
    _, consts_s, *_ = _prepare_hh_single_scan(
        params32,
        n_steps=10,
        dt_ms=DT_MS,
        ou_sigma=jnp.asarray([0.02, 0.02], dtype=jnp.float32),
        ou_tau=jnp.asarray([20.0, 20.0], dtype=jnp.float32),
        ou_key=jax.random.PRNGKey(0),
        noise_gain=gain64,
        _prevalidated=True,
        **REC,
    )
    assert consts_s.sig_j.dtype == jnp.float32

    _, consts_m, *_ = _prepare_hh_multi_scan(
        params32,
        n_steps=10,
        dt_ms=0.025,
        morphology=reference_4comp_morphology(),
        ou_sigma=jnp.asarray([0.02, 0.02], dtype=jnp.float32),
        ou_tau=jnp.asarray([20.0, 20.0], dtype=jnp.float32),
        ou_key=jax.random.PRNGKey(0),
        noise_gain=gain64,
        _prevalidated=True,
        **REC,
    )
    assert consts_m.sig_j.dtype == jnp.float32


@pytest.mark.x64
def test_simulate_hh_batch_x64_float32_params_float64_noise_gain():
    params32 = _float32_params()
    keys = jax.random.split(jax.random.PRNGKey(0), 2)
    gains64 = np.asarray([0.5, 1.5], dtype=np.float64)
    shared = dict(
        edge_pre=[0],
        edge_post=[1],
        edge_weight=[2.0],
        edge_receptor=[0],
        ou_sigma=np.asarray([0.02, 0.02], dtype=np.float32),
        ou_tau=np.asarray([20.0, 20.0], dtype=np.float32),
        I_ext=np.asarray([6.0, 0.0], dtype=np.float32),
        **REC,
    )
    out = simulate_hh_batch(
        params32,
        n_steps=20,
        dt_ms=DT_MS,
        batch={"ou_key": keys, "noise_gain": gains64},
        **shared,
    )
    assert out["V_mV"].dtype == jnp.float32
    assert out["ou"].dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(out["V_mV"])))


# --- HHParams, receptor, and input validation ---
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("Cm_uF_cm2", 0.0),
        ("Cm_uF_cm2", -1.0),
        ("Cm_uF_cm2", float("nan")),
        ("Cm_uF_cm2", float("inf")),
        ("Cm_uF_cm2", True),
        ("Cm_uF_cm2", np.bool_(True)),
        ("gNa_mS_cm2", -0.1),
        ("gK_mS_cm2", -0.1),
        ("gL_mS_cm2", -0.1),
        ("gNa_mS_cm2", float("nan")),
        ("gK_mS_cm2", float("inf")),
        ("gL_mS_cm2", True),
        ("gL_mS_cm2", np.bool_(False)),
        ("ENa_mV", float("nan")),
        ("EK_mV", float("inf")),
        ("EL_mV", False),
        ("ENa_mV", "50.0"),
    ],
)
def test_make_hh_params_refuses_bad_overrides(field, value):
    with pytest.raises(ValueError, match=field):
        make_hh_params(["E"], overrides={"E": {field: value}})


def test_make_hh_params_allows_zero_conductance():
    p = make_hh_params(
        ["E"], overrides={"E": {"gNa_mS_cm2": 0.0, "gK_mS_cm2": 0.0, "gL_mS_cm2": 0.0}}
    )
    assert float(p.gNa_mS_cm2[0]) == 0.0
    assert float(p.gK_mS_cm2[0]) == 0.0
    assert float(p.gL_mS_cm2[0]) == 0.0


@pytest.mark.parametrize("path", ["single", "multi"])
@pytest.mark.parametrize(
    "field",
    [
        "receptor_e_rev",
        "receptor_tau_r",
        "receptor_tau_d",
        "receptor_slope",
        "receptor_vth",
    ],
)
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_simulate_hh_refuses_nonfinite_receptors(path, field, bad):
    kw = _single_kwargs() if path == "single" else _multi_kwargs()
    kw[field] = (bad,)
    with pytest.raises(ValueError, match=field):
        simulate_hh(**kw)


@pytest.mark.parametrize("path", ["single", "multi"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_simulate_hh_refuses_nonfinite_I_ext_and_V0(path, bad):
    kw = _single_kwargs() if path == "single" else _multi_kwargs()
    with pytest.raises(ValueError, match="I_ext"):
        simulate_hh(**{**kw, "I_ext": np.asarray([bad, 0.0], dtype=np.float64)})
    with pytest.raises(ValueError, match="V0_mV"):
        simulate_hh(**{**kw, "V0_mV": np.asarray([bad, -70.0], dtype=np.float64)})


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_simulate_hh_multi_refuses_nonfinite_I_ext_nA(bad):
    kw = _multi_kwargs()
    kw.pop("I_ext")
    with pytest.raises(ValueError, match="I_ext_nA"):
        simulate_hh(**kw, I_ext_nA=np.asarray([bad, 0.0], dtype=np.float64))


@pytest.mark.parametrize("kind", ["I_ext", "I_ext_nA", "V0_mV"])
def test_simulate_hh_batch_refuses_nonfinite_later_element(kind):
    params = make_hh_params(["E", "Ig"])
    shared = dict(
        edge_pre=[0],
        edge_post=[1],
        edge_weight=[2.0],
        edge_receptor=[0],
        **REC,
    )
    if kind == "I_ext":
        arr = np.zeros((2, 2), dtype=np.float64)
        arr[1, 0] = np.nan
        with pytest.raises(ValueError, match="I_ext"):
            simulate_hh_batch(params, n_steps=10, dt_ms=DT_MS, batch={"I_ext": arr}, **shared)
    elif kind == "I_ext_nA":
        arr = np.zeros((2, 2), dtype=np.float64)
        arr[1, 0] = np.inf
        with pytest.raises(ValueError, match="I_ext_nA"):
            simulate_hh_batch(
                params,
                n_steps=10,
                dt_ms=0.025,
                batch={"I_ext_nA": arr},
                morphology=reference_4comp_morphology(),
                **shared,
            )
    else:
        arr = np.full((2, 2), -70.0, dtype=np.float64)
        arr[1, 0] = np.nan
        with pytest.raises(ValueError, match="V0_mV"):
            simulate_hh_batch(params, n_steps=10, dt_ms=DT_MS, batch={"V0_mV": arr}, **shared)


# --- AD-safe non-finite hold barrier ---
def test_graded_syn_step_grad_safe_paired_finite_and_nonfinite():
    s_fin = jnp.asarray([0.1], dtype=jnp.float32)
    v_fin = jnp.asarray([-18.0], dtype=jnp.float32)
    g_s_fin = jax.grad(lambda s: graded_syn_step(s, v_fin, 2.0, 0.2, dt=DT_MS).sum())(s_fin)
    g_v_fin = jax.grad(lambda v: graded_syn_step(s_fin, v, 2.0, 0.2, dt=DT_MS).sum())(v_fin)
    assert bool(jnp.all(jnp.isfinite(g_s_fin))) and float(g_s_fin[0]) != 0.0
    assert bool(jnp.all(jnp.isfinite(g_v_fin))) and float(g_v_fin[0]) != 0.0

    # s=NaN: hold returns s; gradient wrt s is 1 and wrt v_pre must be finite 0 (not NaN)
    s_nan = jnp.asarray([np.nan], dtype=jnp.float32)
    g_s_nan = jax.grad(lambda s: graded_syn_step(s, v_fin, 2.0, 0.2, dt=DT_MS).sum())(s_nan)
    g_v_nan = jax.grad(lambda v: graded_syn_step(s_nan, v, 2.0, 0.2, dt=DT_MS).sum())(v_fin)
    assert bool(jnp.all(g_s_nan == 1.0))
    assert bool(jnp.all(jnp.isfinite(g_v_nan))) and float(g_v_nan[0]) == 0.0

    # tau_r underflow to 0 in float32: hold returns s; grad wrt tau_r must be finite 0 (not NaN)
    tr_ovf = jnp.asarray(1e-45, dtype=jnp.float32)
    g_tr_ovf = jax.grad(lambda tr: graded_syn_step(s_fin, v_fin, 2.0, tr, dt=DT_MS).sum())(tr_ovf)
    assert np.isfinite(float(g_tr_ovf)) and float(g_tr_ovf) == 0.0

    # v_pre=NaN: hold returns s; grad wrt s is 1 and wrt v_pre is finite 0
    v_nan = jnp.asarray([np.nan], dtype=jnp.float32)
    g_v_vnan = jax.grad(lambda v: graded_syn_step(s_fin, v, 2.0, 0.2, dt=DT_MS).sum())(v_nan)
    assert bool(jnp.all(jnp.isfinite(g_v_vnan))) and float(g_v_vnan[0]) == 0.0


@pytest.mark.parametrize("exact", [False, True])
def test_ou_step_grad_safe_paired_finite_and_nonfinite(exact):
    key = jax.random.PRNGKey(0)
    n0 = jnp.asarray([0.0], dtype=jnp.float32)
    g_tau_fin = jax.grad(lambda t: ou_step(n0, key, 0.0, 0.05, t, DT_MS, exact=exact).sum())(
        jnp.asarray(20.0, dtype=jnp.float32)
    )
    assert np.isfinite(float(g_tau_fin)) and float(g_tau_fin) != 0.0

    # Non-finite candidate update: hold returns old n; all grads finite.
    # For Euler-Maruyama (exact=False), sigma=1e30/tau=1e-30 overflows raw to inf;
    # for exact OU, sigma=inf (or tau=NaN) produces a non-finite candidate.
    sig_ovf = jnp.asarray(np.inf if exact else 1e30, dtype=jnp.float32)
    tau_ovf = jnp.asarray(1e-30, dtype=jnp.float32)
    g_n = jax.grad(lambda n: ou_step(n, key, 0.0, sig_ovf, tau_ovf, DT_MS, exact=exact).sum())(n0)
    g_sig = jax.grad(lambda sg: ou_step(n0, key, 0.0, sg, tau_ovf, DT_MS, exact=exact).sum())(sig_ovf)
    g_tau = jax.grad(lambda t: ou_step(n0, key, 0.0, sig_ovf, t, DT_MS, exact=exact).sum())(tau_ovf)
    g_dt = jax.grad(lambda d: ou_step(n0, key, 0.0, sig_ovf, tau_ovf, d, exact=exact).sum())(
        jnp.asarray(DT_MS, dtype=jnp.float32)
    )
    assert bool(jnp.all(jnp.isfinite(g_n)))
    assert np.isfinite(float(g_sig))
    assert np.isfinite(float(g_tau))
    assert np.isfinite(float(g_dt))

    # Non-finite input state n=inf
    n_inf = jnp.asarray([np.inf], dtype=jnp.float32)
    g_sig_inf = jax.grad(lambda sg: ou_step(n_inf, key, 0.0, sg, 20.0, DT_MS, exact=exact).sum())(
        jnp.asarray(0.05, dtype=jnp.float32)
    )
    g_tau_inf = jax.grad(lambda t: ou_step(n_inf, key, 0.0, 0.05, t, DT_MS, exact=exact).sum())(
        jnp.asarray(20.0, dtype=jnp.float32)
    )
    assert np.isfinite(float(g_sig_inf))
    assert np.isfinite(float(g_tau_inf))


def test_scan_kernels_grad_safe_on_held_updates():
    params32 = _float32_params()
    cfg_s, consts_s, carry0_s, i_all_s, *_ = _prepare_hh_single_scan(
        params32,
        n_steps=20,
        dt_ms=DT_MS,
        edge_pre=[0],
        edge_post=[1],
        edge_weight=[2.0],
        edge_receptor=[0],
        receptor_e_rev=(0.0,),
        receptor_tau_r=(1e-320,),
        receptor_tau_d=(2.0,),
        receptor_slope=(5.0,),
        receptor_vth=(-20.0,),
        ou_sigma=[1e30, 0.0],
        ou_tau=[1e-30, 20.0],
        ou_key=jax.random.PRNGKey(0),
        I_ext=np.asarray([10.0, 0.0], dtype=np.float32),
    )

    def loss_s(taur, tau):
        c = consts_s._replace(taur_j=taur, tau_j=tau)
        (v, *_rest, n_hs, n_hou), _ = _run_hh_scan(cfg_s, c, carry0_s, i_all_s)
        return jnp.sum(v) + 0.0 * (n_hs + n_hou)

    gs_tr, gs_tau = jax.grad(loss_s, argnums=(0, 1))(consts_s.taur_j, consts_s.tau_j)
    assert bool(jnp.all(jnp.isfinite(gs_tr)))
    assert bool(jnp.all(jnp.isfinite(gs_tau)))

    cfg_m, consts_m, carry0_m, i_all_m, *_ = _prepare_hh_multi_scan(
        params32,
        n_steps=20,
        dt_ms=0.025,
        morphology=reference_4comp_morphology(),
        edge_pre=[0],
        edge_post=[1],
        edge_weight=[2.0],
        edge_receptor=[0],
        receptor_e_rev=(0.0,),
        receptor_tau_r=(1e-320,),
        receptor_tau_d=(2.0,),
        receptor_slope=(5.0,),
        receptor_vth=(-20.0,),
        ou_sigma=[1e30, 0.0],
        ou_tau=[1e-30, 20.0],
        ou_key=jax.random.PRNGKey(0),
        I_ext=np.asarray([10.0, 0.0], dtype=np.float32),
    )

    def loss_m(taur, tau):
        c = consts_m._replace(taur_j=taur, tau_j=tau)
        (v, *_rest, n_hs, n_hou), _ = _run_hh_multi_scan(cfg_m, c, carry0_m, i_all_m)
        return jnp.sum(v) + 0.0 * (n_hs + n_hou)

    gm_tr, gm_tau = jax.grad(loss_m, argnums=(0, 1))(consts_m.taur_j, consts_m.tau_j)
    assert bool(jnp.all(jnp.isfinite(gm_tr)))
    assert bool(jnp.all(jnp.isfinite(gm_tau)))


# --- edge_weight_uS ndim and empty-edge batch consistency ---
@pytest.mark.parametrize(
    "bad_uS",
    [
        0.5,
        np.asarray(0.5),
        np.zeros((0, 2), dtype=np.float64),
        np.ones((1, 1), dtype=np.float64),
    ],
)
def test_multi_edge_weight_uS_refuses_wrong_ndim(bad_uS):
    with pytest.raises(ValueError, match="one-dimensional"):
        simulate_hh(**_multi_kwargs(edge_weight_uS=bad_uS))


def test_multi_edge_weight_uS_empty_jax_array_matches_none():
    kw = _multi_kwargs()
    ref = simulate_hh(**kw)
    got = simulate_hh(**kw, edge_weight_uS=jnp.zeros((0,), dtype=jnp.float32))
    np.testing.assert_array_equal(np.asarray(got["V_mV"]), np.asarray(ref["V_mV"]))


def test_batch_empty_edge_weight_uS_matches_serial():
    kw = _multi_kwargs()
    params = kw.pop("params")
    n_steps = kw.pop("n_steps")
    dt_ms = kw.pop("dt_ms")
    ref = simulate_hh(params, n_steps=n_steps, dt_ms=dt_ms, edge_weight_uS=[], **kw)
    out = simulate_hh_batch(
        params,
        n_steps=n_steps,
        dt_ms=dt_ms,
        batch={"edge_weight_uS": np.zeros((2, 0), dtype=np.float64)},
        **kw,
    )
    assert np.asarray(out["V_mV"]).shape == (2, n_steps, 2, 4)
    for b in range(2):
        np.testing.assert_array_equal(np.asarray(out["V_mV"][b]), np.asarray(ref["V_mV"]))


def test_batch_empty_edge_weight_uS_still_refuses_partial_edges():
    kw = _multi_kwargs()
    params = kw.pop("params")
    n_steps = kw.pop("n_steps")
    dt_ms = kw.pop("dt_ms")
    with pytest.raises(ValueError, match="all given or all None"):
        simulate_hh_batch(
            params,
            n_steps=n_steps,
            dt_ms=dt_ms,
            batch={"edge_weight_uS": np.zeros((2, 0), dtype=np.float64)},
            edge_pre=[],
            **kw,
        )


def test_emitters_hh_serial_traced_gain_still_refuses():
    params = make_hh_params(["E", "Ig"])
    with pytest.raises(ValueError, match="noise_gain"):
        jax.jit(
            lambda g: emitters_hh.simulate_hh(
                params, n_steps=10, dt_ms=DT_MS, noise_gain=g, **REC
            )
        )(1.0)


# --- Finding 0: fixed and JVP-traced ou_sigma / ou_tau checks inside jit/jvp ---
def test_fixed_ou_sigma_and_tau_checked_inside_jit():
    base = _single_kwargs(params=_float32_params(), ou_key=jax.random.PRNGKey(0))
    drive = jnp.asarray([8.0, 0.0], dtype=jnp.float32)
    bad_sigma = jnp.asarray([jnp.nan, 0.0], dtype=jnp.float32)
    good_sigma = jnp.asarray([0.02, 0.02], dtype=jnp.float32)
    bad_tau = jnp.asarray([0.0, 20.0], dtype=jnp.float32)
    good_tau = jnp.asarray([20.0, 20.0], dtype=jnp.float32)

    with pytest.raises(ValueError, match="ou_sigma must be finite"):
        jax.jit(
            lambda i: simulate_hh(
                **{**base, "I_ext": i},
                ou_sigma=bad_sigma,
                ou_tau=good_tau,
            )["V_mV"]
        )(drive)

    with pytest.raises(ValueError, match="ou_tau must be finite and > 0"):
        jax.jit(
            lambda i: simulate_hh(
                **{**base, "I_ext": i},
                ou_sigma=good_sigma,
                ou_tau=bad_tau,
            )["V_mV"]
        )(drive)


def test_jvp_checks_concrete_primal_ou_sigma_and_tau():
    base = _single_kwargs(params=_float32_params(), ou_key=jax.random.PRNGKey(0))

    with pytest.raises(ValueError, match="ou_sigma must be finite"):
        jax.jvp(
            lambda s: jnp.sum(
                simulate_hh(
                    **base,
                    ou_sigma=s,
                    ou_tau=jnp.asarray([20.0, 20.0], dtype=jnp.float32),
                )["V_mV"]
            ),
            (jnp.asarray([np.nan, 0.0], dtype=jnp.float32),),
            (jnp.ones(2, dtype=jnp.float32),),
        )

    with pytest.raises(ValueError, match="ou_tau must be finite and > 0"):
        jax.jvp(
            lambda t: jnp.sum(
                simulate_hh(
                    **base,
                    ou_sigma=jnp.asarray([0.02, 0.02], dtype=jnp.float32),
                    ou_tau=t,
                )["V_mV"]
            ),
            (jnp.asarray([0.0, 20.0], dtype=jnp.float32),),
            (jnp.ones(2, dtype=jnp.float32),),
        )
# --- Finding 1: bool/string/bytes/complex/overflow scalar and array guards ---
_BAD_SCALARS_DT = [
    True,
    False,
    np.bool_(True),
    np.array(True),
    jnp.bool_(True),
    "0.1",
    b"0.1",
    bytearray(b"0.1"),
    1 + 2j,
    10**400,
]


@pytest.mark.parametrize("bad", [True, np.bool_(True), np.array(True), jnp.bool_(True)])
def test_n_steps_rejects_bool_like(bad):
    with pytest.raises(ValueError, match="n_steps"):
        simulate_hh(**_single_kwargs(n_steps=bad))
    with pytest.raises(ValueError, match="n_steps"):
        simulate_hh_batch(
            make_hh_params(["E", "Ig"]),
            n_steps=bad,
            dt_ms=DT_MS,
            batch={"I_ext": np.zeros((2, 2))},
            **REC,
        )


@pytest.mark.parametrize("bad", _BAD_SCALARS_DT)
def test_dt_ms_rejects_nonreal_and_overflow(bad):
    with pytest.raises((TypeError, ValueError), match="dt_ms"):
        simulate_hh(**_single_kwargs(dt_ms=bad))


@pytest.mark.parametrize("bad", _BAD_SCALARS_DT)
def test_gate_init_rejects_nonreal_and_overflow(bad):
    with pytest.raises(ValueError, match="gate_init"):
        simulate_hh(**_single_kwargs(gate_init=bad))


@pytest.mark.parametrize("bad", _BAD_SCALARS_DT)
def test_receptor_s0_rejects_nonreal_and_overflow(bad):
    with pytest.raises(ValueError, match="receptor_s0"):
        simulate_hh(**_single_kwargs(receptor_s0=bad))


@pytest.mark.parametrize(
    "bad_arr",
    [
        [True],
        [np.bool_(True)],
        np.array([True]),
        jnp.array([True]),
        [1.0, True],
        ["1.0"],
        [b"12"],
        [bytearray(b"12")],
        [1 + 2j],
        [10**400],
    ],
)
def test_receptors_reject_nonreal_dtypes_and_mixed_lists(bad_arr):
    with pytest.raises(ValueError, match="receptor_e_rev"):
        simulate_hh(**_single_kwargs(receptor_e_rev=bad_arr))


@pytest.mark.parametrize(
    "field",
    ["edge_pre", "edge_post", "edge_receptor", "edge_weight"],
)
@pytest.mark.parametrize(
    "bad_arr",
    [
        [True],
        np.array([True]),
        jnp.array([True]),
        [1.0, True],
        ["0"],
        [b"12"],
        [bytearray(b"12")],
        [1 + 2j],
        [10**400],
    ],
)
def test_edges_reject_nonreal_dtypes_and_mixed_lists(field, bad_arr):
    with pytest.raises(ValueError, match=field):
        simulate_hh(**_single_kwargs(**{field: bad_arr}))


@pytest.mark.parametrize(
    "bad_comp",
    [
        True,
        np.bool_(True),
        np.array(True),
        jnp.bool_(True),
        [0, True],
        "0",
        b"12",
        bytearray(b"12"),
        1 + 2j,
        10**400,
    ],
)
def test_comp_index_rejects_nonreal_dtypes_and_mixed_lists(bad_comp):
    with pytest.raises(ValueError, match="stim_comp"):
        simulate_hh(**_multi_kwargs(stim_comp=bad_comp))


# --- Finding 2: validate finiteness/positivity in params dtype (float32) ---
@pytest.mark.x64
def test_float32_params_reject_float64_only_overflow_and_underflow():
    p32 = _float32_params()
    key = jax.random.PRNGKey(0)

    # Single-compartment path
    with pytest.raises(ValueError, match="edge_weight must be finite"):
        simulate_hh(**_single_kwargs(params=p32, edge_weight=[1e40]))
    with pytest.raises(ValueError, match="I_ext must be finite"):
        simulate_hh(**_single_kwargs(params=p32, I_ext=np.asarray([1e40, 0.0], dtype=np.float64)))
    with pytest.raises(ValueError, match="V0_mV must be finite"):
        simulate_hh(**_single_kwargs(params=p32, V0_mV=np.asarray([1e40, -70.0], dtype=np.float64)))

    # Multi-compartment path
    with pytest.raises(ValueError, match="ou_sigma must be finite"):
        simulate_hh(
            **_multi_kwargs(
                params=p32,
                ou_key=key,
                ou_sigma=[1e40, 0.0],
                ou_tau=[20.0, 20.0],
            )
        )
    with pytest.raises(ValueError, match="ou_tau must be finite and > 0"):
        simulate_hh(
            **_multi_kwargs(
                params=p32,
                ou_key=key,
                ou_sigma=[0.02, 0.0],
                ou_tau=[1e-46, 20.0],
            )
        )
    with pytest.raises(ValueError, match="ou_tau must be finite and > 0"):
        simulate_hh(
            **_multi_kwargs(
                params=p32,
                ou_key=key,
                ou_sigma=[0.02, 0.0],
                ou_tau=[1e40, 20.0],
            )
        )
    with pytest.raises(ValueError, match="edge_weight_uS must be finite"):
        simulate_hh(
            **_multi_kwargs(
                params=p32,
                edge_pre=[0],
                edge_post=[1],
                edge_receptor=[0],
                edge_weight_uS=[1e40],
            )
        )
    with pytest.raises(ValueError, match="edge_weight must be finite"):
        simulate_hh(
            **_multi_kwargs(
                params=p32,
                edge_pre=[0],
                edge_post=[1],
                edge_receptor=[0],
                edge_weight=[1e40],
            )
        )
    kw_na = _multi_kwargs(params=p32)
    kw_na.pop("I_ext")
    with pytest.raises(ValueError, match="I_ext_nA must be finite"):
        simulate_hh(**kw_na, I_ext_nA=np.asarray([1e40, 0.0], dtype=np.float64))
    with pytest.raises(ValueError, match="I_ext must be finite"):
        simulate_hh(**_multi_kwargs(params=p32, I_ext=np.asarray([1e40, 0.0], dtype=np.float64)))
    with pytest.raises(ValueError, match="V0_mV must be finite"):
        simulate_hh(**_multi_kwargs(params=p32, V0_mV=np.asarray([1e40, -70.0], dtype=np.float64)))


# --- Finding 3: simulate_hh_batch shared edge_weight_uS ---
def test_batch_shared_traced_empty_edge_weight_uS_matches_serial():
    kw = _multi_kwargs(params=_float32_params())
    params = kw.pop("params")
    n_steps = kw.pop("n_steps")
    dt_ms = kw.pop("dt_ms")
    kw.pop("I_ext")
    i_ext_b = np.asarray([[8.0, 0.0], [4.0, 0.0]], dtype=np.float32)

    ref = simulate_hh_batch(
        params, n_steps=n_steps, dt_ms=dt_ms, batch={"I_ext": i_ext_b}, **kw
    )

    def run(w_us):
        return simulate_hh_batch(
            params,
            n_steps=n_steps,
            dt_ms=dt_ms,
            batch={"I_ext": i_ext_b},
            edge_weight_uS=w_us,
            **kw,
        )["V_mV"]

    got = jax.jit(run)(jnp.zeros((0,), dtype=jnp.float32))
    np.testing.assert_array_equal(np.asarray(got), np.asarray(ref["V_mV"]))


@pytest.mark.parametrize(
    ("bad_w", "match"),
    [
        ([np.nan], "edge_weight_uS must be finite"),
        ([np.inf], "edge_weight_uS must be finite"),
        ([-0.5], "edge_weight_uS must be >= 0"),
    ],
)
def test_batch_shared_edge_weight_uS_validated_before_conversion(bad_w, match):
    kw = _multi_kwargs(params=_float32_params())
    params = kw.pop("params")
    n_steps = kw.pop("n_steps")
    dt_ms = kw.pop("dt_ms")
    kw.pop("I_ext")
    with pytest.raises(ValueError, match=match):
        simulate_hh_batch(
            params,
            n_steps=n_steps,
            dt_ms=dt_ms,
            batch={"I_ext": np.zeros((2, 2), dtype=np.float32)},
            edge_pre=[0],
            edge_post=[1],
            edge_receptor=[0],
            edge_weight_uS=bad_w,
            **kw,
        )


# --- Finding 4: HHMorphology.__init__ exact int parents ---
@pytest.mark.parametrize(
    "bad_parent",
    [0.5, True, np.bool_(True), np.array(True), jnp.bool_(True), "0", b"0", bytearray(b"0"), 1 + 2j],
)
def test_hh_morphology_rejects_non_exact_int_parents(bad_parent):
    with pytest.raises(ValueError, match="parents"):
        emitters_hh.HHMorphology(
            parents=(-1, bad_parent),
            length_um=(10.0, 10.0),
            radius_um=(1.0, 1.0),
        )


# --- Finding 5: _ou_raw(..., exact=False) casts inputs to dtype ---
@pytest.mark.x64
def test_ou_raw_non_exact_respects_float32_dtype():
    n = jnp.zeros((2,), dtype=jnp.float32)
    xi = jnp.ones((2,), dtype=jnp.float32)
    out = emitters_hh._ou_raw(
        n,
        xi,
        np.float64(0.0),
        np.float64(0.05),
        np.float64(20.0),
        np.float64(0.1),
        jnp.float32,
        False,
    )
    assert out.dtype == jnp.float32


# --- Finding 6: simulate_hh_batch liveness dtype, noise_gain ndim, docstring ---
@pytest.mark.x64
def test_batch_liveness_judged_in_params_dtype():
    p32 = _float32_params()
    keys = jax.random.split(jax.random.PRNGKey(0), 2)
    # 1e-40 * 1e-10 = 1e-50: nonzero in float64, underflows to 0.0 in float32.
    out = simulate_hh_batch(
        p32,
        n_steps=10,
        dt_ms=DT_MS,
        batch={"ou_key": keys, "noise_gain": np.asarray([0.0, 1e-10], dtype=np.float64)},
        ou_sigma=np.asarray([1e-40, 1e-40], dtype=np.float64),
        **REC,
    )
    assert out["V_mV"].dtype == jnp.float32


def test_batch_noise_gain_rejects_wrong_ndim_and_bool():
    params = make_hh_params(["E", "Ig"])
    with pytest.raises(ValueError, match="noise_gain"):
        simulate_hh_batch(
            params,
            n_steps=10,
            dt_ms=DT_MS,
            batch={"noise_gain": np.ones((2, 2))},
            **REC,
        )
    with pytest.raises(ValueError, match="noise_gain"):
        simulate_hh_batch(
            params,
            n_steps=10,
            dt_ms=DT_MS,
            batch={"noise_gain": [1.0, True]},
            **REC,
        )


def test_simulate_hh_docstring_noise_gain_not_stale():
    doc = " ".join(simulate_hh.__doc__.split())
    assert "takes it as a traced value" not in doc
