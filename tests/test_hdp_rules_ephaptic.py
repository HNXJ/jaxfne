"""Endogenous ephaptic field rule ``ephaptic_field`` (jaxfne/hdp_rules_ephaptic.py)."""

from __future__ import annotations

from decimal import Decimal
from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import expm

import jaxfne  # noqa: F401  (registers the rule)
from jaxfne import neuronal_tensor as nt
from jaxfne._hdp_registrable_kernel import simulate_edge_recurrent_izhikevich_hdp_registered
from jaxfne._model_simulate import simulate_adex_seed_batch
from jaxfne._runtime_config import RuntimeConfig
from jaxfne.emitters import EdgeList, IzhikevichParams
from jaxfne.emitters_adex import AdExParams, make_adex_params, simulate_adex_hdp_registered
from jaxfne.emitters_adex2comp import simulate_adex2comp_hdp_registered
from jaxfne.emitters_hh import HHParams
from jaxfne.emitters_homeostatic_ei import HomeostaticEIParams
from jaxfne.emitters_lif import LIF_CELL_TYPE_DEFAULTS, make_lif_params, simulate_lif_edge
from jaxfne.emitters_rate import RateNetworkParams
from jaxfne.hdp_rule import check_hdp_rule_params
from jaxfne.io import config_hash
from jaxfne.hdp_rules_ephaptic import (
    EPHAPTIC_RULE_NAME,
    ephaptic_field,
    ephaptic_kernel,
    ephaptic_rule_params,
)
from jaxfne.pcl_topology import (
    EventScanDrive,
    build_s1_scan_tensor,
    event_scan_events,
    event_scan_tables,
    local_inhibition_blocks,
)

N = 40
N_STEPS = 400
DT = 0.1


def _assert_same_run(a, b):
    """Bit-identical on the CPU. On the GPU scatter sums run in any order and jit fuses operations."""
    if jax.default_backend() == "cpu":
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    else:
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-5, atol=1e-5)


def _dense(kernel, n):
    M = np.zeros((n, n))
    M[kernel["dst"], kernel["src"]] = kernel["weight"]
    return M


def test_kernel_geometry_and_normalization():
    pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    raw = _dense(ephaptic_kernel(pos, sigma=1.0, cutoff=2.5, normalize="none"), 3)
    expected = np.zeros((3, 3))
    expected[0, 1] = expected[1, 0] = np.exp(-0.5)  # d = 1
    expected[1, 2] = expected[2, 1] = np.exp(-2.0)  # d = 2; d(0,2) = 3 > cutoff
    np.testing.assert_allclose(raw, expected, rtol=1e-12)
    row = _dense(ephaptic_kernel(pos, sigma=1.0, cutoff=2.5), 3)
    np.testing.assert_allclose(row.sum(axis=1), [1.0, 1.0, 1.0], rtol=1e-12)
    np.testing.assert_allclose(row[1], expected[1] / expected[1].sum(), rtol=1e-12)
    assert np.all(np.diag(row) == 0.0)
    lone = _dense(ephaptic_kernel(pos, sigma=1.0, cutoff=0.5), 3)
    assert lone.sum() == 0.0  # no pair within cutoff: rows stay 0, no division by 0


def test_kernel_underflowed_row_stays_zero():
    # d / sigma = 40: the pair is inside the cutoff but exp(-800) underflows to 0 in float64.
    pos = np.array([[0.0, 0.0], [40.0, 0.0]])
    raw = ephaptic_kernel(pos, sigma=1.0, cutoff=50.0, normalize="none")
    assert raw["weight"].size == 2 and np.all(raw["weight"] == 0.0), "fixture must underflow"
    row = ephaptic_kernel(pos, sigma=1.0, cutoff=50.0)
    assert np.all(np.isfinite(row["weight"]))
    assert np.all(row["weight"] == 0.0)


def test_kernel_coincident_positions_give_no_pair():
    # Neurons 0 and 1 share a position (d = 0); both lie at d = 1 from neuron 2.
    pos = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0]])
    M = _dense(ephaptic_kernel(pos, sigma=1.0, cutoff=2.0, normalize="none"), 3)
    assert M[0, 1] == 0.0 and M[1, 0] == 0.0
    np.testing.assert_allclose(M[2], [np.exp(-0.5), np.exp(-0.5), 0.0], rtol=1e-12)
    np.testing.assert_allclose(M[:2, 2], [np.exp(-0.5), np.exp(-0.5)], rtol=1e-12)


def test_raw_kernel_is_symmetric():
    rng = np.random.default_rng(2)
    pos = rng.uniform(0.0, 100.0, size=(N, 3))
    M = _dense(ephaptic_kernel(pos, sigma=15.0, cutoff=40.0, normalize="none"), N)
    assert np.count_nonzero(M) > 2 * N, "fixture must have several pairs"
    np.testing.assert_allclose(M, M.T, rtol=1e-12)


def test_kernel_is_permutation_equivariant():
    rng = np.random.default_rng(3)
    pos = rng.uniform(0.0, 100.0, size=(N, 3))
    perm = rng.permutation(N)
    assert not np.array_equal(perm, np.arange(N)), "fixture must permute the positions"
    M = _dense(ephaptic_kernel(pos, sigma=15.0, cutoff=40.0), N)
    assert np.count_nonzero(M) > 2 * N, "fixture must have several pairs"
    Mp = _dense(ephaptic_kernel(pos[perm], sigma=15.0, cutoff=40.0), N)
    P = np.eye(N)[perm]  # row i selects old neuron perm[i]: (P x)_i = x[perm[i]]
    np.testing.assert_allclose(Mp, P @ M @ P.T, rtol=1e-12)


def test_row_normalized_kernel_is_asymmetric():
    # Positions 0, 1, 3 on a line, sigma 1, all pairs in cutoff. Raw row sums are
    # 0.6176 (dst 0) and 0.7418 (dst 1), so row normalization divides the two
    # symmetric pair weights by different sums.
    pos = np.array([[0.0, 0.0], [1.0, 0.0], [3.0, 0.0]])
    raw = _dense(ephaptic_kernel(pos, sigma=1.0, cutoff=5.0, normalize="none"), 3)
    np.testing.assert_allclose(raw, raw.T, rtol=1e-12)
    raw_rows = raw.sum(axis=1)
    assert not np.isclose(raw_rows[0], raw_rows[1]), "fixture rows must be uneven before normalization"
    M = _dense(ephaptic_kernel(pos, sigma=1.0, cutoff=5.0), 3)
    assert abs(M[0, 1] - M[1, 0]) > 0.1, "row normalization must break symmetry (known positive)"


def test_single_neuron_gives_empty_kernel():
    k = ephaptic_kernel(np.zeros((1, 3)), sigma=1.0, cutoff=1.0)
    assert k["src"].size == 0 and k["dst"].size == 0 and k["weight"].size == 0
    assert _dense(k, 1)[0, 0] == 0.0


def test_all_isolated_points_give_empty_kernel():
    # Five points 10 apart on a line; cutoff 2 admits no pair.
    pos = np.column_stack([np.arange(5) * 10.0, np.zeros(5)])
    D = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    assert D[~np.eye(5, dtype=bool)].min() > 2.0, "fixture must be isolated"
    for normalize in ("none", "row"):
        k = ephaptic_kernel(pos, sigma=1.0, cutoff=2.0, normalize=normalize)
        assert k["weight"].size == 0, f"normalize={normalize!r} kept a pair"
        assert np.all(_dense(k, 5) == 0.0)


def test_field_matches_dense_product():
    rng = np.random.default_rng(1)
    pos = rng.uniform(0.0, 100.0, size=(N, 3))
    k = ephaptic_kernel(pos, sigma=15.0, cutoff=40.0)
    assert 0 < len(k["src"]) < N * (N - 1), "fixture must be sparse and non-empty"
    v = rng.normal(-60.0, 5.0, size=N)
    phi = ephaptic_field(jnp.asarray(v), src=k["src"], dst=k["dst"], weight=k["weight"],
                         alpha=0.3, v_rest=-65.0)
    # float32 kernel: the sum over neighbours of (v_j + 65) cancels, so the bound is absolute.
    np.testing.assert_allclose(np.asarray(phi), 0.3 * _dense(k, N) @ (v + 65.0), rtol=1e-5, atol=1e-5)


def test_params_fail_closed():
    with pytest.raises(ValueError, match="unrecognized"):
        check_hdp_rule_params(EPHAPTIC_RULE_NAME, {"alpah": 1.0})
    with pytest.raises(ValueError, match="kernel lacks"):
        ephaptic_rule_params({"src": []}, alpha=1.0, v_rest=0.0)
    with pytest.raises(ValueError, match="v_rest"):
        _lif_run(EPHAPTIC_RULE_NAME, {"alpha": 0.1})


def _network():
    rng = np.random.default_rng(0)
    pos = rng.uniform(0.0, 100.0, size=(N, 3))
    pre, post = np.nonzero(rng.random((N, N)) < 0.1)
    keep = pre != post
    pre, post = pre[keep], post[keep]
    weight = np.where(rng.random(pre.size) < 0.8, 2.0, -4.0)
    I_ext = rng.uniform(0.0, 2.0, size=(N_STEPS, N)).astype(np.float64)
    return pos, pre, post, weight, I_ext


def _lif_run(rule, rule_params):
    _, pre, post, weight, I_ext = _network()
    return simulate_lif_edge(
        make_lif_params(("simple",) * N), n_steps=N_STEPS, dt_ms=DT,
        edge_pre=pre, edge_post=post, edge_weight=weight,
        edge_delay_steps=np.ones(pre.size, dtype=int), I_ext_pA=jnp.asarray(I_ext),
        record_v=True, hdp_rule=rule, hdp_rule_params=rule_params,
    )


def _lif_eph(alpha):
    pos = _network()[0]
    k = ephaptic_kernel(pos, sigma=15.0, cutoff=40.0)
    return _lif_run(EPHAPTIC_RULE_NAME, ephaptic_rule_params(k, alpha=alpha, v_rest=0.0)), k


def test_lif_zero_coupling_equals_no_rule():
    base = _lif_run(None, None)
    eph, _ = _lif_eph(0.0)
    assert np.asarray(base["spikes"]).sum() > 0, "fixture must spike"
    np.testing.assert_array_equal(np.asarray(eph["spikes"]), np.asarray(base["spikes"]))
    _assert_same_run(np.asarray(eph["V_mV"]), np.asarray(base["V_mV"]))
    assert np.all(np.asarray(eph["b_final"]) == 0.0)
    # Mutant: a nonzero alpha (0.05 moves V_m by about 30 mV in this fixture) must change V_m,
    # or the identity above cannot fail.
    mutant, _ = _lif_eph(0.05)
    assert not np.array_equal(np.asarray(mutant["V_mV"]), np.asarray(base["V_mV"])), (
        "mutant alpha left V_mV unchanged; the V_m identity cannot fail"
    )


def test_lif_field_is_generated_by_activity():
    eph, k = _lif_eph(0.05)
    base = _lif_run(None, None)
    V_last = np.asarray(eph["V_mV"])[-1]
    expected = 0.05 * _dense(k, N) @ V_last
    # The LIF kernel runs in float32.
    np.testing.assert_allclose(np.asarray(eph["aux_final"]), expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(np.asarray(eph["b_final"]), np.asarray(eph["aux_final"]))
    assert np.abs(expected).max() > 0, "fixture must produce a nonzero field"
    assert not np.array_equal(np.asarray(eph["spikes"]), np.asarray(base["spikes"])), (
        "a nonzero field must change the spikes in this fixture"
    )


@pytest.mark.parametrize("alpha", [-0.05, 0.02, 0.1])
def test_lif_coupling_sweep_finite_and_reproducible(alpha):
    a, _ = _lif_eph(alpha)
    b, _ = _lif_eph(alpha)
    assert np.all(np.isfinite(np.asarray(a["V_mV"])))
    _assert_same_run(a["V_mV"], b["V_mV"])


def _izh_params(n):
    return IzhikevichParams(
        a=jnp.full((n,), 0.02), b=jnp.full((n,), 0.2), c=jnp.full((n,), -65.0),
        d=jnp.full((n,), 8.0), drive=jnp.full((n,), 5.0), sign=jnp.ones((n,)),
        W=jnp.zeros((n, n)), v0=jnp.full((n,), -65.0), u0=jnp.full((n,), -13.0),
        source_scale=jnp.ones((n,)), labels=("E",) * n, layer_labels=("L4",) * n,
        source_calibration_status="x",
    )


def _izh_run(alpha):
    pos, pre, post, _, _ = _network()
    edges = EdgeList(
        pre=jnp.asarray(pre, jnp.int32), post=jnp.asarray(post, jnp.int32),
        weight=jnp.full((pre.size,), 0.5), receptor_index=jnp.zeros((pre.size,), jnp.int32),
        tau_ms=jnp.full((pre.size,), 2.0), source_calibration_status="x",
    )
    k = ephaptic_kernel(pos, sigma=15.0, cutoff=40.0)
    return simulate_edge_recurrent_izhikevich_hdp_registered(
        _izh_params(N), edges, N_STEPS, DT, jax.random.PRNGKey(0),
        hdp_rule=EPHAPTIC_RULE_NAME,
        hdp_rule_params=ephaptic_rule_params(k, alpha=alpha, v_rest=-65.0),
    )


def test_izhikevich_field_changes_activity_and_zero_is_inert():
    _, s0, _, d0 = _izh_run(0.0)
    _, s1, _, d1 = _izh_run(0.02)
    assert np.asarray(s0).sum() > 0, "fixture must spike"
    assert np.all(np.asarray(d0["aux_final"]) == 0.0)
    assert np.abs(np.asarray(d1["aux_final"])).max() > 0
    assert not np.array_equal(np.asarray(s0), np.asarray(s1))


# R14 (Solmind plan): what alpha means across dt on the LIF route.
LIF_ALPHA_REF_PER_MS = 0.1  # a: reference coupling rate, 1/ms, fixed across dt
LIF_T_FINAL_MS = 2.0
LIF_V0_MV = np.array([5.0, -3.0])  # v != v_rest (0 mV, the LIF leak target); zero drive
LIF_DT_MS = (0.1, 0.05, 0.025, 0.0125)
LIF_NEG_CONTROL_DT_MS = 0.1  # negative control holds alpha = a * 0.1 ms at every dt
LIF_TAU_MS = LIF_CELL_TYPE_DEFAULTS["simple"]["tau_m_ms"]
EPS32 = float(np.finfo(np.float32).eps)


def _lif_pair_run(dt, alpha, kernel):
    """Voltage trace (n_steps, 2) in mV and spike count of the N=2 LIF pair with the rule."""
    n_steps = int(round(LIF_T_FINAL_MS / dt))
    none = np.zeros(0, dtype=np.int64)
    out = simulate_lif_edge(
        make_lif_params(("simple",) * 2), n_steps=n_steps, dt_ms=dt,
        edge_pre=none, edge_post=none, edge_weight=np.zeros(0), edge_delay_steps=none,
        I_ext_pA=jnp.zeros((n_steps, 2)), V0_mV=jnp.asarray(LIF_V0_MV), record_v=True,
        hdp_rule=EPHAPTIC_RULE_NAME,
        hdp_rule_params=ephaptic_rule_params(kernel, alpha=alpha, v_rest=0.0),
    )
    return np.asarray(out["V_mV"], dtype=np.float64), int(np.asarray(out["spikes"]).sum())


def _lif_lag_map(dt, alpha, M):
    """The kernel's discrete ZOH map: exact leak c = exp(-dt/tau), ZOH coupling, no field at step 1."""
    c = np.exp(-dt / LIF_TAU_MS)
    zoh = -LIF_TAU_MS * np.expm1(-dt / LIF_TAU_MS)
    G = c * np.eye(2) + (zoh * alpha) * M
    x = c * LIF_V0_MV
    for _ in range(int(round(LIF_T_FINAL_MS / dt)) - 1):
        x = G @ x
    return x


def test_lif_alpha_is_per_step_coupling_across_dt():
    """One alpha (in 1/ms) under ZOH expm1 coupling across dt on LIF, with positive and negative controls."""
    assert LIF_ALPHA_REF_PER_MS * max(LIF_DT_MS) < 0.02 and max(LIF_DT_MS) / LIF_TAU_MS < 0.01, (
        "fixture must be in the small-step regime (a dt, dt/tau small)"
    )
    kernel = ephaptic_kernel(np.array([[0.0, 0.0], [1.0, 0.0]]), sigma=1.0, cutoff=2.0)
    M = _dense(kernel, 2)
    assert np.count_nonzero(M) == 2, "fixture must be a coupled pair"
    exact = expm(LIF_T_FINAL_MS * (-np.eye(2) / LIF_TAU_MS + LIF_ALPHA_REF_PER_MS * M)) @ LIF_V0_MV
    runs = {}
    for dt in LIF_DT_MS:
        arms = (("pos", LIF_ALPHA_REF_PER_MS),
                ("neg", LIF_ALPHA_REF_PER_MS * (LIF_NEG_CONTROL_DT_MS / dt)))
        for arm, alpha in arms:
            V, spikes = _lif_pair_run(dt, alpha, kernel)
            assert spikes == 0, f"fixture must not spike: {arm} arm, dt={dt}, {spikes} spikes"
            runs[arm, dt] = (alpha, V)
    v_scale = max(float(np.max(np.abs(V))) for _, V in runs.values())
    tol = 100 * EPS32 * v_scale  # float32 resolution scale of the kernel's voltages
    for (arm, dt), (alpha, V) in runs.items():
        np.testing.assert_allclose(V[-1], _lif_lag_map(dt, alpha, M), atol=tol,
                                   err_msg=f"{arm} arm, dt={dt}: kernel is not the ZOH lag map")
    err = {arm: [float(np.max(np.abs(runs[arm, dt][1][-1] - exact))) for dt in LIF_DT_MS]
           for arm in ("pos", "neg")}
    assert err["pos"][-1] > tol, (
        f"finest positive error {err['pos'][-1]:.3e} is not above float32 resolution {tol:.3e}"
    )
    ratio = {arm: [err[arm][i] / err[arm][i + 1] for i in (1, 2)] for arm in ("pos", "neg")}
    assert all(1.8 <= r <= 2.2 for r in ratio["pos"]), (
        f"positive-control ratios {ratio['pos']} (0.05/0.025, 0.025/0.0125) outside [1.8, 2.2]"
    )
    assert all(r < 1.0 for r in ratio["neg"]), (
        f"negative-control ratios {ratio['neg']} (0.05/0.025, 0.025/0.0125) not below 1"
    )


# R12 refusal half: the ephaptic request on each simulation route that does not realize HDP (P-069).


def _eph_request(n, alpha=0.02):
    """``hdp_params`` carrying the ephaptic rule for ``n`` neurons (fixed positions)."""
    pos = np.random.default_rng(0).uniform(0.0, 100.0, size=(n, 3))
    k = ephaptic_kernel(pos, sigma=15.0, cutoff=40.0)
    return {"hdp_rule": EPHAPTIC_RULE_NAME,
            "hdp_rule_params": ephaptic_rule_params(k, alpha=alpha, v_rest=-65.0)}


def _adex_model(n=20):
    model = jaxfne.construct(
        jaxfne.Configuration()
        .network(name="adex", n=n, cell_types={"E": 0.8, "PV": 0.2})
        .emitter(family="adex", adex_decay="exp")
        .mechanisms(name="ampa", kind="receptor", params={"tau_ms": 2.0, "reversal_mV": 0.0})
        .connections(name="e_e", source={"cell_type": "E"}, target={"cell_type": "E"},
                     probability=0.2, weight=0.5, mechanism="ampa", delay_ms=2.0,
                     sampling="bernoulli")
        .connectivity(edge_seed=11)
    )
    assert isinstance(model.params["emitter"], AdExParams), "fixture must be the adex family"
    return model


def _hh_model():
    model = jaxfne.construct(
        jaxfne.configuration()
        .network(n=10, cell_types={"E": 0.6, "Ig": 0.2, "Il": 0.2})
        .emitter(family="hh")
        .mechanisms(name="ampa", kind="receptor",
                    params={"tau_ms": 2.0, "reversal_mV": 0.0, "tau_r_ms": 0.2,
                            "slope_mV": 5.0, "v_th_mV": -20.0, "s0": 0.1})
        .connections(name="e_all", source={"cell_type": "E"}, target={},
                     probability=None, weight=2.5, mechanism="ampa", sign="excitatory")
        .connectivity(edge_seed=0)
    )
    assert isinstance(model.params["emitter"], HHParams), "fixture must be the hh family"
    assert "morphology" not in model.static["hh"], "fixture must be single-compartment"
    return model


def _rate_model(n=4):
    types = [nt.NeuronType.make("E", fraction=0.5, emitter="rate"),
             nt.NeuronType.make("I", fraction=0.5, emitter="rate")]
    conn = nt.InterConnection(
        source_layer="L4", source_neuron_type="E", target_layer="L4", target_neuron_type="I",
        mechanism="AMPA", static=nt.StaticParams(dT_ms=2.0), delay_ms=1.0)
    tensor = nt.NeuronalTensor(
        name="rate-test",
        areas=[nt.Area(name="V1",
                       layers=[nt.Layer(name="L4", n_neurons=n, neuron_types=types)],
                       inter_connections=[conn])])
    model = jaxfne.construct(tensor, nt.RuntimeConfiguration(
        seed=0, duration_ms=100.0, dt_ms=0.5, emitter="rate"))
    assert isinstance(model.params["emitter"], RateNetworkParams), "fixture must be the rate family"
    return model


def _hei_model():
    model = jaxfne.construct(
        jaxfne.configuration().network(n=4).emitter(family="homeostatic_ei").field()
        .probe(name="p"))
    assert isinstance(model.params["emitter"], HomeostaticEIParams), "fixture must be homeostatic_ei"
    return model


def _izh_model():
    model = jaxfne.construct(
        jaxfne.configuration()
        .network(name="V1", kind="cortical_column", n=6, cell_types={"E": 0.8, "PV": 0.1, "SST": 0.1})
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann",
               gauge="mean_zero")
        .probe(name="laminar_probe", modes=["spikes", "V_m", "CSD", "LFP"])
    )
    assert isinstance(model.params["emitter"], IzhikevichParams), "fixture must be izhikevich"
    return model


def _lif_scan_model():
    """Tensor LIF model with an event-scan local inhibition, and its EventScanDrive."""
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
        np.array([100, 200]), zeros, zeros, zeros, dt_ms=0.5, n_steps=1, vw=1, vh=1)
    groups = np.array([0, 0, 1], dtype=np.int64)
    blocks = local_inhibition_blocks(
        groups, li_pre=np.zeros(0, dtype=np.int64), li_post=np.zeros(0, dtype=np.int64),
        li_weight=np.zeros(0, dtype=np.float64))
    drive = EventScanDrive(events, tables, blocks, groups, dt_ms=0.5, n_steps=1)
    model = jaxfne.construct(
        build_s1_scan_tensor(ns=2, nc=1),
        nt.RuntimeConfiguration(seed=0, dt_ms=0.5, duration_ms=0.5, emitter="lif"))
    assert model.static["lif"]["local_inhibition"][0]["resolution"] == "event_scan", (
        "fixture must be the event-scan route")
    return model, drive


def test_lif_event_scan_refuses_ephaptic_request():
    model, drive = _lif_scan_model()
    assert isinstance(drive, EventScanDrive), "fixture must pass an EventScanDrive paradigm"
    sim = jaxfne.Simulation(duration_ms=0.5, dt_ms=0.5, seed=1, runtime=RuntimeConfig(
        recurrent_backend="edge_list", enable_hdp=True, hdp_params=_eph_request(3)))
    with pytest.raises(ValueError, match="not realized with local_inhibition resolution 'event_scan'"):
        model.simulate(sim, paradigm=drive)


def test_adex_model_refuses_ephaptic_request():
    """AdEx Model.simulate() executes registered ephaptic HDP and aligns _last_hdp_diag."""
    model = _adex_model()
    sim = jaxfne.Simulation(duration_ms=5.0, dt_ms=0.1, seed=0, runtime=RuntimeConfig(
        recurrent_backend="edge_list", enable_hdp=True, hdp_params=_eph_request(20)))
    sig = model.simulate(sim)
    assert sig.metadata["hdp_rule"] == EPHAPTIC_RULE_NAME
    assert sig.metadata["hdp_rule_registered"] is True
    assert "b_final" in model._last_hdp_diag and "aux_final" in model._last_hdp_diag


def test_adex_registered_kernel_refuses_drive_bias():
    """AdEx registered kernel executes drive_bias via C_pF * b and emits b_final."""
    n = 6
    params = make_adex_params(("E",) * n)
    assert isinstance(params, AdExParams), "fixture must be the adex family"
    request = _eph_request(n)
    out = simulate_adex_hdp_registered(
        params, n_steps=100, dt_ms=0.1,
        edge_pre=np.array([0, 1, 2]), edge_post=np.array([1, 2, 0]),
        edge_weight_nS=np.array([1.0, 1.0, 1.0]), edge_receptor=np.zeros(3, dtype=int),
        edge_delay_steps=np.ones(3, dtype=int),
        receptor_reversal_mV=(0.0,), receptor_tau_ms=(5.0,),
        decay="exp", I_ext_pA=np.full(n, 300.0),
        ext_targets=[0], ext_lambda=1.0, ext_weight_nS=1.0, ext_receptor=0,
        ext_delay_steps=1, key=jax.random.PRNGKey(0), record_v=True,
        hdp_rule=request["hdp_rule"], hdp_rule_params=request["hdp_rule_params"])
    assert np.isfinite(np.asarray(out["V_mV"])).all()
    assert np.isfinite(np.asarray(out["b_final"])).all()


def test_hh_model_refuses_ephaptic_request():
    model = _hh_model()
    sim = jaxfne.Simulation(duration_ms=5.0, dt_ms=0.1, seed=0, runtime=RuntimeConfig(
        enable_hdp=True, hdp_params=_eph_request(10)))
    with pytest.raises(ValueError, match="not realized for plasticity on the hh family"):
        model.simulate(sim)


def test_rate_model_refuses_ephaptic_request():
    model = _rate_model(4)
    sim = jaxfne.Simulation(duration_ms=100.0, dt_ms=0.5, seed=0, runtime=RuntimeConfig(
        recurrent_backend="edge_list", enable_hdp=True, hdp_params=_eph_request(4)))
    with pytest.raises(ValueError, match="not realized for emitter family 'rate'"):
        model.simulate(sim)


def test_adex_seed_batch_refuses_ephaptic_request():
    model = _adex_model()
    sim = jaxfne.Simulation(duration_ms=5.0, dt_ms=0.1, seed=0, runtime=RuntimeConfig(
        recurrent_backend="edge_list", enable_hdp=True, hdp_params=_eph_request(20)))
    with pytest.raises(ValueError, match="not realized on simulate_adex_seed_batch"):
        simulate_adex_seed_batch(model, sim, [0, 1])


def test_homeostatic_ei_refuses_ephaptic_request():
    model = _hei_model()
    sim = jaxfne.Simulation(duration_ms=10.0, dt_ms=0.1, seed=0, runtime=RuntimeConfig(
        enable_hdp=True, hdp_params=_eph_request(4)))
    with pytest.raises(ValueError, match="is not realized on the homeostatic_ei route"):
        model.simulate(sim)


def test_izhikevich_refuses_hdp_params_without_enable_hdp():
    # P-069 (O-P069 ruled 2026-11-28: refuse). A given rule with the flag off is a mistake.
    model = _izh_model()
    n = int(np.asarray(model.params["emitter"].a).shape[0])
    sim = jaxfne.Simulation(duration_ms=10.0, dt_ms=0.1, seed=0, runtime=RuntimeConfig(
        enable_hdp=False, hdp_params=_eph_request(n)))
    with pytest.raises(ValueError, match="without enable_hdp"):
        model.simulate(sim)


def test_izhikevich_noise_scale_without_enable_hdp_is_still_consumed():
    # noise_scale is the one hdp_params key the plain route realizes with the flag off (kept).
    model = _izh_model()
    sim = jaxfne.Simulation(duration_ms=10.0, dt_ms=0.1, seed=0, runtime=RuntimeConfig(
        enable_hdp=False, hdp_params={"noise_scale": 0.0}))
    out = model.simulate(sim)
    assert np.all(np.isfinite(np.asarray(out.V_m)))


def _run_route(route, hdp_params):
    """Run the izhikevich model on one simulate route with enable_hdp off."""
    model = _izh_model()
    kw = {"enable_hdp": False}
    if hdp_params is not None:
        kw["hdp_params"] = hdp_params
    if route == "homeostasis":
        kw["enable_homeostasis"] = True
    if route == "continuation":
        kw["recurrent_backend"] = "edge_list"
    sim = jaxfne.Simulation(duration_ms=5.0, dt_ms=0.1, seed=0, runtime=RuntimeConfig(**kw))
    if route == "continuation":
        return model.simulate(sim, return_state=True)
    if route == "batch":
        return model.simulate_batch(sim, n_seeds=2)
    return model.simulate(sim)


_DEFAULT_HDP = RuntimeConfig.__dataclass_fields__["hdp_params"].default_factory()


@pytest.mark.parametrize("route", ["homeostasis", "continuation", "batch"])
def test_sibling_routes_refuse_hdp_params_without_enable_hdp(route):
    # P-069 on every route that ignores hdp_params with the flag off (review of ee2fd058).
    _run_route(route, dict(_DEFAULT_HDP))  # precondition: the unchanged default block runs
    name = {"batch": "simulate_batch"}.get(route, route)
    with pytest.raises(ValueError, match=rf"without enable_hdp=True are not realized on the {name} route"):
        _run_route(route, {**_DEFAULT_HDP, "alpha": 0.1})


def test_homeostasis_route_refuses_hdp_noise_scale():
    # The homeostasis kernel takes noise_scale from homeostasis_params, never from hdp_params.
    with pytest.raises(ValueError, match=r"\['noise_scale'\]"):
        _run_route("homeostasis", {"noise_scale": 0.5})


# R14 (Solmind plan), Izhikevich half: what alpha means across dt on the registered-HDP route.
IZH_ALPHA_REF_PER_MS = 0.1  # a: reference coupling rate, 1/ms, fixed across dt (input enters dv/dt)
IZH_T_FINAL_MS = 2.0
IZH_V0_MV = np.array([-60.0, -70.0])  # v - v_rest = (+5, -5) mV; zero drive
IZH_V_REST_MV = -65.0  # the rule's v_rest; the Izhikevich rest for these parameters is -70 mV
IZH_DT_MS = (0.1, 0.05, 0.025, 0.0125)
IZH_NEG_CONTROL_DT_MS = 0.1  # negative control holds alpha = a * 0.1 ms / dt at every dt


def _izh_pair_params():
    n = 2
    return IzhikevichParams(
        a=jnp.full((n,), 0.02), b=jnp.full((n,), 0.2), c=jnp.full((n,), -65.0),
        d=jnp.full((n,), 8.0), drive=jnp.zeros((n,)), sign=jnp.ones((n,)),
        W=jnp.zeros((n, n)), v0=jnp.asarray(IZH_V0_MV), u0=0.2 * jnp.asarray(IZH_V0_MV),
        source_scale=jnp.ones((n,)), labels=("E",) * n, layer_labels=("L4",) * n,
        source_calibration_status="x",
    )


def _izh_pair_run(dt, alpha, kernel):
    """Voltage trace (n_steps, 2) in mV and spike count of the N=2 Izhikevich pair with the rule."""
    n_steps = int(round(IZH_T_FINAL_MS / dt))
    no_edges = EdgeList(
        pre=jnp.zeros((0,), jnp.int32), post=jnp.zeros((0,), jnp.int32),
        weight=jnp.zeros((0,)), receptor_index=jnp.zeros((0,), jnp.int32),
        tau_ms=jnp.zeros((0,)), source_calibration_status="x",
    )
    V, spikes, _, _ = simulate_edge_recurrent_izhikevich_hdp_registered(
        _izh_pair_params(), no_edges, n_steps, dt, jax.random.PRNGKey(0),
        dtype="float64", noise_scale=0.0,
        hdp_rule=EPHAPTIC_RULE_NAME,
        hdp_rule_params=ephaptic_rule_params(kernel, alpha=alpha, v_rest=IZH_V_REST_MV),
    )
    return np.asarray(V, dtype=np.float64), int(np.asarray(spikes).sum())


@pytest.mark.x64
def test_izhikevich_alpha_is_rate_coupling_across_dt():
    """One alpha, one coupling across dt on the Izhikevich registered-HDP route, with controls.

    Fixture: N=2 Izhikevich pair (a 0.02, b 0.2, c -65, d 8), zero drive, no synaptic edges,
    noise_scale 0 (None draws noise of scale 0.5 at 0.5 ms with shape (n_steps, N), so runs at
    different dt would not share a noise path). V(0) = (-60, -70) mV, u(0) = 0.2 V(0): v - v_rest
    = (+5, -5) mV at v_rest -65 mV. Two points at distance 1, cutoff 2, row-normalized:
    M = [[0, 1], [1, 0]]. T = 2 ms; float64 (x64 marker) keeps float32 rounding out of the ratio.

    Reference: the same kernel with alpha = a = 0.1 /ms at dt_ref = dt_finest / 8 (Richardson).
    The input enters dv/dt, so alpha is a rate: alpha = a at every dt is one coupling.
    Positive arm: alpha = a. Negative arm: alpha = a * 0.1 ms / dt, so the realized rate doubles
    per halving.

    Expansion. The integrator is forward Euler, v <- v + dt dv (_hdp_registrable_kernel.py lines
    389, 428, 567, 608), so it is first order. The field set from the voltages after step t
    reaches the current of step t + 1 (module docstring, Timing): a fixed number of steps, so the
    lag error is also O(dt). Against the reference, err(dt) = |C (dt - dt_ref)| + O(dt^2), and to
    leading order the ratio of the two finest halvings is (dt - dt_ref) / (dt/2 - dt_ref) = 2.07
    (0.05/0.025) and 2.14 (0.025/0.0125); the window [1.8, 2.2] holds both. Negative arm: the
    realized rate doubles per halving, the error against the a solution grows, and the ratio is
    below 1.

    Guards: a dt < 0.02 at the coarsest dt; no spike in any run; v - v_rest nonzero at t = 0; the
    finest positive error exceeds 100 eps32 max|V|.
    """
    assert IZH_ALPHA_REF_PER_MS * max(IZH_DT_MS) < 0.02, "fixture must be in the small-step regime"
    kernel = ephaptic_kernel(np.array([[0.0, 0.0], [1.0, 0.0]]), sigma=1.0, cutoff=2.0)
    M = _dense(kernel, 2)
    assert np.count_nonzero(M) == 2, "fixture must be a coupled pair"
    assert np.all(IZH_V0_MV != IZH_V_REST_MV), "fixture must put v - v_rest nonzero at t = 0"
    dt_ref = IZH_DT_MS[-1] / 8
    ref_V, ref_spikes = _izh_pair_run(dt_ref, IZH_ALPHA_REF_PER_MS, kernel)
    assert ref_spikes == 0, f"reference must not spike: {ref_spikes} spikes at dt={dt_ref}"
    runs = {}
    for dt in IZH_DT_MS:
        arms = (("pos", IZH_ALPHA_REF_PER_MS),
                ("neg", IZH_ALPHA_REF_PER_MS * IZH_NEG_CONTROL_DT_MS / dt))
        for arm, alpha in arms:
            V, spikes = _izh_pair_run(dt, alpha, kernel)
            assert spikes == 0, f"fixture must not spike: {arm} arm, dt={dt}, {spikes} spikes"
            runs[arm, dt] = (alpha, V)
    v_scale = max([float(np.max(np.abs(ref_V)))]
                  + [float(np.max(np.abs(V))) for _, V in runs.values()])
    tol = 100 * EPS32 * v_scale  # float32 resolution scale of the voltages
    err = {arm: [float(np.max(np.abs(runs[arm, dt][1][-1] - ref_V[-1]))) for dt in IZH_DT_MS]
           for arm in ("pos", "neg")}
    assert err["pos"][-1] > tol, (
        f"finest positive error {err['pos'][-1]:.3e} is not above float32 resolution {tol:.3e}"
    )
    ratio = {arm: [err[arm][i] / err[arm][i + 1] for i in (1, 2)] for arm in ("pos", "neg")}
    assert all(1.8 <= r <= 2.2 for r in ratio["pos"]), (
        f"positive-control ratios {ratio['pos']} (0.05/0.025, 0.025/0.0125) outside [1.8, 2.2]"
    )
    assert all(r < 1.0 for r in ratio["neg"]), (
        f"negative-control ratios {ratio['neg']} (0.05/0.025, 0.025/0.0125) not below 1"
    )


# R19: Exogenous-field replay and endogenous-vs-exogenous perturbation contrast.
R19_N = 12
R19_A = slice(0, 6)
R19_B = slice(6, 12)
R19_DT = 0.1
R19_N_STEPS = 200
R19_LIF_ALPHA = 0.4
R19_IZH_ALPHA = 0.02
R19_IZH_V_REST = -65.0
_R19_LIF_ZOH_SCALE = -LIF_TAU_MS * np.expm1(-R19_DT / LIF_TAU_MS)


def _r19_two_group_kernel(cutoff=30.0):
    """Two-group (A=[0..5], B=[6..11]) spatial kernel separated by x=20."""
    y = np.arange(6, dtype=np.float64) * 0.5
    pos = np.vstack([
        np.column_stack([np.zeros(6), y, np.zeros(6)]),
        np.column_stack([np.full(6, 20.0), y, np.zeros(6)]),
    ])
    return ephaptic_kernel(pos, sigma=15.0, cutoff=cutoff)


def _r19_lif_run(I_ext, *, hdp_rule=None, kernel=None, alpha=0.0):
    """Run the synaptically isolated 2-group LIF circuit."""
    none = np.zeros(0, dtype=np.int64)
    rule_params = None if hdp_rule is None else ephaptic_rule_params(kernel, alpha=alpha, v_rest=0.0)
    out = simulate_lif_edge(
        make_lif_params(("simple",) * R19_N), n_steps=R19_N_STEPS, dt_ms=R19_DT,
        edge_pre=none, edge_post=none, edge_weight=np.zeros(0), edge_delay_steps=none,
        I_ext_pA=jnp.asarray(I_ext), record_v=True,
        hdp_rule=hdp_rule, hdp_rule_params=rule_params,
    )
    return np.asarray(out["V_mV"], dtype=np.float64), np.asarray(out["spikes"])


def _r19_lif_field(V_endog, M, alpha, v_rest=0.0):
    """One-step-lag ZOH LIF ephaptic field Phi_lif[t] = zoh_scale * alpha * M @ (V[t-1] - v_rest)."""
    phi = np.zeros_like(V_endog)
    phi[1:] = (_R19_LIF_ZOH_SCALE * alpha) * (V_endog[:-1] - v_rest) @ M.T
    return phi


def _r19_izh_params(v0_val=-63.0):
    """Synaptically isolated Izhikevich parameters with zero static drive."""
    v0 = jnp.full((R19_N,), v0_val)
    return IzhikevichParams(
        a=jnp.full((R19_N,), 0.02), b=jnp.full((R19_N,), 0.2), c=jnp.full((R19_N,), -65.0),
        d=jnp.full((R19_N,), 8.0), drive=jnp.zeros((R19_N,)), sign=jnp.ones((R19_N,)),
        W=jnp.zeros((R19_N, R19_N)), v0=v0, u0=0.2 * v0,
        source_scale=jnp.ones((R19_N,)), labels=("E",) * R19_N, layer_labels=("L4",) * R19_N,
        source_calibration_status="x",
    )


def _r19_izh_run(drive_schedule, kernel, alpha, *, v0_val=-63.0):
    """Run the synaptically isolated 2-group Izhikevich circuit."""
    no_edges = EdgeList(
        pre=jnp.zeros((0,), jnp.int32), post=jnp.zeros((0,), jnp.int32),
        weight=jnp.zeros((0,)), receptor_index=jnp.zeros((0,), jnp.int32),
        tau_ms=jnp.zeros((0,)), source_calibration_status="x",
    )
    V, spikes, _, _ = simulate_edge_recurrent_izhikevich_hdp_registered(
        _r19_izh_params(v0_val=v0_val), no_edges, R19_N_STEPS, R19_DT, jax.random.PRNGKey(0),
        drive_schedule=jnp.asarray(drive_schedule), noise_scale=0.0,
        hdp_rule=EPHAPTIC_RULE_NAME,
        hdp_rule_params=ephaptic_rule_params(kernel, alpha=alpha, v_rest=R19_IZH_V_REST),
    )
    return np.asarray(V, dtype=np.float64), np.asarray(spikes)


def _r19_izh_field(V_endog, v0, M, alpha, v_rest=R19_IZH_V_REST):
    """Uniform one-step post-reset lag Izhikevich ephaptic field Phi[t] = alpha * M @ (V[t-1] - v_rest)."""
    phi = np.zeros_like(V_endog)
    phi[1:] = alpha * (V_endog[:-1] - v_rest) @ M.T
    return phi


def _assert_r19_perturbation_contrast(run_endog, run_exog, field_fn, I_base, I_pert, alpha):
    """Assert frozen-field exogenous isolation, +/- alpha endogenous contrast, and null controls."""
    kernel = _r19_two_group_kernel(cutoff=30.0)
    M = _dense(kernel, R19_N)
    assert np.all(M[R19_B, R19_A] > 0.0), "fixture must couple Group A to Group B"
    assert np.array_equal(I_pert[:, R19_B], I_base[:, R19_B]), "perturbation must target Group A only"

    V_base_pos, _ = run_endog(I_base, kernel, alpha)
    Phi_base = field_fn(V_base_pos, M, alpha).astype(np.float32)

    # Exogenous arm: Group A moves (> 1 mV), Group B stays bit-identical under frozen Phi_base.
    V_exog_base, _ = run_exog(I_base + Phi_base)
    V_exog_pert, _ = run_exog(I_pert + Phi_base)
    assert np.max(np.abs(V_exog_pert[:, R19_A] - V_exog_base[:, R19_A])) > 1.0
    assert float(np.max(np.abs(V_exog_pert[:, R19_B] - V_exog_base[:, R19_B]))) == 0.0

    # Endogenous arm: Group B shifts with opposite mean sign for +alpha vs -alpha.
    for sign, pred in ((+1.0, lambda x: x > 0.0), (-1.0, lambda x: x < 0.0)):
        V_base_s, _ = (V_base_pos, None) if sign > 0 else run_endog(I_base, kernel, sign * alpha)
        V_pert_s, spikes_pert_s = run_endog(I_pert, kernel, sign * alpha)
        assert np.max(np.abs(V_pert_s[:, R19_A] - V_base_s[:, R19_A])) > 1.0
        if sign > 0:
            assert spikes_pert_s[:, R19_A].sum() > 0, "perturbed Group A must respond cleanly"
        dV_B = V_pert_s[:, R19_B] - V_base_s[:, R19_B]
        assert np.max(np.abs(dV_B)) > 0.1
        assert pred(float(np.mean(dV_B)))

    # Null control (i): alpha = 0.0 leaves Group B bit-identical.
    V_base_zero, _ = run_endog(I_base, kernel, 0.0)
    V_pert_zero, _ = run_endog(I_pert, kernel, 0.0)
    assert float(np.max(np.abs(V_pert_zero[:, R19_B] - V_base_zero[:, R19_B]))) == 0.0

    # Null control (ii): cutoff < d(A, B) eliminates inter-group coupling (M[B, A] == 0).
    kernel_uncoupled = _r19_two_group_kernel(cutoff=5.0)
    M_uncoupled = _dense(kernel_uncoupled, R19_N)
    assert np.all(M_uncoupled[R19_B, R19_A] == 0.0) and np.count_nonzero(M_uncoupled) > 0
    V_base_cut, _ = run_endog(I_base, kernel_uncoupled, alpha)
    V_pert_cut, _ = run_endog(I_pert, kernel_uncoupled, alpha)
    assert float(np.max(np.abs(V_pert_cut[:, R19_B] - V_base_cut[:, R19_B]))) == 0.0


def test_r19_lif_exogenous_replay_matches_endogenous():
    kernel = _r19_two_group_kernel(cutoff=30.0)
    M = _dense(kernel, R19_N)
    assert np.all(M[R19_B, R19_A] > 0.0), "fixture must couple Group A to Group B"

    rng = np.random.default_rng(19)
    I_base = rng.uniform(0.12, 0.22, size=(R19_N_STEPS, R19_N)).astype(np.float32)

    V_endog, spikes_endog = _r19_lif_run(
        I_base, hdp_rule=EPHAPTIC_RULE_NAME, kernel=kernel, alpha=R19_LIF_ALPHA,
    )
    assert spikes_endog.sum() > 0, "fixture must produce spikes"
    Phi_lif = _r19_lif_field(V_endog, M, R19_LIF_ALPHA)
    assert np.abs(Phi_lif).max() > 0.0, "fixture must produce nonzero ephaptic field"

    V_exog, spikes_exog = _r19_lif_run(I_base + Phi_lif.astype(np.float32), hdp_rule=None)
    np.testing.assert_array_equal(spikes_exog, spikes_endog)
    np.testing.assert_allclose(V_exog, V_endog, rtol=1e-5, atol=1e-5)

    # Planted break: omitting Phi_lif or permuting its neuron columns breaks V > 0.5 mV.
    V_no_phi, _ = _r19_lif_run(I_base, hdp_rule=None)
    assert np.max(np.abs(V_no_phi - V_endog)) > 0.5
    perm = np.roll(np.arange(R19_N), 3)
    V_perm_phi, _ = _r19_lif_run(I_base + Phi_lif[:, perm].astype(np.float32), hdp_rule=None)
    assert np.max(np.abs(V_perm_phi - V_endog)) > 0.5


def test_r19_lif_endogenous_vs_exogenous_perturbation_contrast():
    I_base = np.full((R19_N_STEPS, R19_N), 0.04, dtype=np.float32)
    I_pert = I_base.copy()
    I_pert[:, R19_A] += 0.05
    _assert_r19_perturbation_contrast(
        lambda I_ext, kernel, alpha: _r19_lif_run(
            I_ext, hdp_rule=EPHAPTIC_RULE_NAME, kernel=kernel, alpha=alpha,
        ),
        lambda I_ext: _r19_lif_run(I_ext, hdp_rule=None),
        _r19_lif_field,
        I_base, I_pert, R19_LIF_ALPHA,
    )


def test_r19_izhikevich_exogenous_replay_and_perturbation_contrast():
    kernel = _r19_two_group_kernel(cutoff=30.0)
    M = _dense(kernel, R19_N)
    assert np.all(M[R19_B, R19_A] > 0.0), "fixture must couple Group A to Group B"

    v0_val = -63.0
    v0_vec = np.full(R19_N, v0_val, dtype=np.float64)

    # Part 1: Exogenous replay matches the endogenous field (voltages after step t-1, applied at step t).
    rng = np.random.default_rng(19)
    I_replay = rng.uniform(4.8, 5.8, size=(R19_N_STEPS, R19_N)).astype(np.float32)
    V_endog, spikes_endog = _r19_izh_run(I_replay, kernel, R19_IZH_ALPHA, v0_val=v0_val)
    assert spikes_endog.sum() > 0, "fixture must produce spikes"
    Phi_izh = _r19_izh_field(V_endog, v0_vec, M, R19_IZH_ALPHA)
    assert np.abs(Phi_izh).max() > 0.0 and np.abs(Phi_izh[1]).max() > 0.0

    V_exog, spikes_exog = _r19_izh_run(
        I_replay + Phi_izh.astype(np.float32), kernel, 0.0, v0_val=v0_val,
    )
    np.testing.assert_array_equal(spikes_exog, spikes_endog)
    np.testing.assert_allclose(V_exog, V_endog, rtol=1e-5, atol=1e-4)

    # Planted break: omitting Phi_izh breaks V > 0.5 mV.
    V_no_phi, _ = _r19_izh_run(I_replay, kernel, 0.0, v0_val=v0_val)
    assert np.max(np.abs(V_no_phi - V_endog)) > 0.5

    # Part 2: Local drive perturbation on Group A (exogenous frozen vs endogenous +/- alpha).
    I_base = np.full((R19_N_STEPS, R19_N), 3.0, dtype=np.float32)
    I_pert = I_base.copy()
    I_pert[:, R19_A] += 2.2
    _assert_r19_perturbation_contrast(
        lambda I_ext, kernel, alpha: _r19_izh_run(I_ext, kernel, alpha, v0_val=v0_val),
        lambda I_ext: _r19_izh_run(I_ext, kernel, 0.0, v0_val=v0_val),
        lambda V, M_mat, alpha: _r19_izh_field(V, v0_vec, M_mat, alpha),
        I_base, I_pert, R19_IZH_ALPHA,
    )


@pytest.mark.slow
def test_r20_r21_lif_shared_variability_and_decoding_controls():
    """A06 (T-94): R20 shared spike-count variability & R21 near-vs-far decoding controls."""
    pos = np.zeros((20, 3), dtype=np.float64)
    pos[:8, 0] = np.arange(8, dtype=np.float64) * 4.0
    pos[8:14, 0] = 32.0 + np.arange(6, dtype=np.float64) * 4.0
    pos[14:, 0] = 100.0 + np.arange(6, dtype=np.float64) * 4.0
    k_endog = ephaptic_kernel(pos, sigma=15.0, cutoff=35.0)
    k_cut = ephaptic_kernel(pos, sigma=15.0, cutoff=1.0)
    M = _dense(k_endog, 20)
    zoh_scale = -10.0 * float(np.expm1(-0.1 / 10.0))
    none = np.zeros(0, dtype=np.int64)
    burn_in = 100

    def run_lif(I_ext, kern, alpha):
        rp = None if kern is None else ephaptic_rule_params(kern, alpha=alpha, v_rest=0.0)
        out = simulate_lif_edge(
            make_lif_params(("simple",) * 20), n_steps=500, dt_ms=0.1,
            edge_pre=none, edge_post=none, edge_weight=np.zeros(0), edge_delay_steps=none,
            I_ext_pA=jnp.asarray(I_ext, dtype=jnp.float32), record_v=True,
            hdp_rule=None if kern is None else EPHAPTIC_RULE_NAME, hdp_rule_params=rp,
        )
        return np.asarray(out["V_mV"], dtype=np.float64), np.asarray(out["spikes"], dtype=np.float64)

    def offdiag_corr(X):
        valid = np.std(X, axis=0) > 1e-12
        C = np.corrcoef(X[:, valid], rowvar=False)
        return float(np.nanmean(C[np.triu_indices(C.shape[0], k=1)]))

    # R20: Trial-to-trial spike-count correlation after burn-in (endogenous > alpha=0/cutoff/exogenous)
    rng0 = np.random.default_rng(1000)
    I0 = 0.16 + rng0.normal(0.0, 0.12, size=(500, 20))
    I0[:burn_in, :] += rng0.normal(0.0, 0.24, size=(burn_in, 20))
    V0, _ = run_lif(I0, k_endog, 0.25)
    phi_frozen = np.zeros_like(V0)
    phi_frozen[1:] = (zoh_scale * 0.25) * V0[:-1] @ M.T

    sc_endog, sc_exog, sc_null = [], [], []
    for s in range(10):
        rng = np.random.default_rng(1000 + s)
        I_t = 0.16 + rng.normal(0.0, 0.12, size=(500, 20))
        I_t[:burn_in, :] += rng.normal(0.0, 0.24, size=(burn_in, 20))
        sc_endog.append(run_lif(I_t, k_endog, 0.25)[1][burn_in:].sum(axis=0))
        sc_exog.append(run_lif(I_t + phi_frozen, k_endog, 0.0)[1][burn_in:].sum(axis=0))
        sc_null.append(run_lif(I_t, k_endog, 0.0)[1][burn_in:].sum(axis=0))
    assert offdiag_corr(np.stack(sc_endog)) > 0.10
    assert offdiag_corr(np.stack(sc_exog)) < 0.05
    assert offdiag_corr(np.stack(sc_null)) < 0.05

    # R21: Decoding from near B (8..13) vs far C (14..19) across 20 seeds/class
    def loo_eval(kern, alpha, add_frozen=False):
        f_near, f_far, ys = [], [], []
        for cls in (0, 1):
            for s in range(20):
                I_t = 0.16 + np.random.default_rng(2000 + 100 * cls + s).normal(0.0, 0.048, size=(500, 20))
                I_t[:, :8] += 0.08 if cls == 1 else -0.08
                if add_frozen:
                    I_t = I_t + phi_frozen
                _, spk = run_lif(I_t, kern, alpha)
                f_near.append(spk[burn_in:, 8:14].sum(axis=0))
                f_far.append(spk[burn_in:, 14:].sum(axis=0))
                ys.append(cls)
        y = np.asarray(ys)

        def acc(X):
            preds = [
                1 if abs(X[i].mean() - X[(y == 1) & (np.arange(len(y)) != i)].mean())
                < abs(X[i].mean() - X[(y == 0) & (np.arange(len(y)) != i)].mean()) else 0
                for i in range(len(y))
            ]
            return float(np.mean(np.asarray(preds) == y))

        Xn, Xf = np.stack(f_near), np.stack(f_far)
        return acc(Xn), acc(Xf), Xn, y

    acc_near, acc_far, Xn, y = loo_eval(k_endog, 0.25)
    assert acc_near >= 0.85
    assert acc_far <= 0.55
    assert loo_eval(k_endog, 0.0, add_frozen=True)[0] <= 0.60
    assert loo_eval(k_endog, 0.0)[0] == 0.50
    assert loo_eval(k_cut, 0.25)[0] == 0.50
    # True trial-label permutation null sits near chance
    perm_rng = np.random.default_rng(42)
    perm_accs = [
        float(np.mean([
            (1 if abs(Xn[i].mean() - Xn[(yp == 1) & (np.arange(len(yp)) != i)].mean())
             < abs(Xn[i].mean() - Xn[(yp == 0) & (np.arange(len(yp)) != i)].mean()) else 0) == yp[i]
            for i in range(len(yp))
        ]))
        for yp in (perm_rng.permutation(y) for _ in range(40))
    ]
    assert float(np.mean(perm_accs)) < 0.60


def test_ephaptic_rule_params_preserves_float64_under_x64():
    prev = bool(jax.config.jax_enable_x64)
    jax.config.update("jax_enable_x64", True)
    try:
        pos = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], dtype=np.float64)
        kern = ephaptic_kernel(pos, sigma=15.0, cutoff=20.0)
        rp = ephaptic_rule_params(kern, alpha=0.1, v_rest=-65.0)
        assert rp["weight"].dtype == jnp.float64
    finally:
        jax.config.update("jax_enable_x64", prev)


def test_ephaptic_rule_params_tracer_ad_wrt_alpha_and_v_rest():
    pos = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], dtype=np.float32)
    kern = ephaptic_kernel(pos, sigma=15.0, cutoff=20.0)
    v = jnp.asarray([-60.0, -55.0], dtype=jnp.float32)

    def _loss(alpha, v_rest):
        rp = ephaptic_rule_params(kern, alpha=alpha, v_rest=v_rest)
        return jnp.sum(ephaptic_field(v, src=rp["src"], dst=rp["dst"], weight=rp["weight"], alpha=rp["alpha"], v_rest=rp["v_rest"]) ** 2)

    ga, gv = jax.grad(_loss, argnums=(0, 1))(jnp.asarray(0.1, dtype=jnp.float32), jnp.asarray(-65.0, dtype=jnp.float32))
    assert np.isfinite(float(ga)) and np.isfinite(float(gv)) and abs(float(ga)) > 0.0 and abs(float(gv)) > 0.0


# Input checks of the rule parameters and the kernel size against the model.


def _lif_model6():
    conn = nt.InterConnection(
        source_layer="L4", source_neuron_type="E", target_layer="L4", target_neuron_type="E",
        mechanism="AMPA", static=nt.StaticParams(dT_ms=5.0), delay_ms=1.0)
    tensor = nt.NeuronalTensor(
        name="lif-eph",
        areas=[nt.Area(name="V1", layers=[nt.Layer(
            name="L4", n_neurons=6,
            neuron_types=[nt.NeuronType.make("E"), nt.NeuronType.make("PV")])],
            inter_connections=[conn])])
    model = jaxfne.construct(tensor, nt.RuntimeConfiguration(
        seed=0, dt_ms=0.5, duration_ms=5.0, emitter="lif"))
    assert len(model.params["emitter"].labels) == 6, "fixture must have 6 cells"
    return model


def _adex2comp_model6():
    model = jaxfne.construct(
        jaxfne.Configuration()
        .network(name="V1", n=6, cell_types={"E": 0.5, "PV": 0.5})
        .emitter(family="adex2comp", adex_decay="exp")
        .cell_params({"cell_type": "E"}, {"alpha_soma": 0.5, "g_c_nS": 10.0})
        .cell_params({"cell_type": "PV"}, {"alpha_soma": 1.0, "g_c_nS": 0.0})
        .runtime(seed=0)
    )
    assert type(model.params["emitter"]).__name__ == "AdEx2CompParams", "fixture must be adex2comp"
    return model


_ROUTE_MODELS = {"adex": lambda: _adex_model(6), "adex2comp": _adex2comp_model6,
                 "izhikevich": _izh_model, "lif": _lif_model6}


def _six_cell_sim(rule_params):
    return jaxfne.Simulation(duration_ms=5.0, dt_ms=0.1, seed=0, runtime=RuntimeConfig(
        recurrent_backend="edge_list", enable_hdp=True,
        hdp_params={"hdp_rule": EPHAPTIC_RULE_NAME, "hdp_rule_params": rule_params}))


def _kernel_of(n, seed=0):
    pos = np.random.default_rng(seed).uniform(0.0, 100.0, size=(n, 3))
    return ephaptic_kernel(pos, sigma=40.0, cutoff=200.0)


def test_kernel_reports_its_number_of_positions():
    assert _kernel_of(7)["n"] == 7
    assert ephaptic_kernel(np.zeros((1, 3)), sigma=1.0, cutoff=1.0)["n"] == 1
    assert ephaptic_rule_params(_kernel_of(7), alpha=0.1, v_rest=-65.0)["n"] == 7


@pytest.mark.parametrize("route", sorted(_ROUTE_MODELS))
@pytest.mark.parametrize("n_pos", [3, 12])
def test_kernel_built_for_another_size_is_refused(route, n_pos):
    model = _ROUTE_MODELS[route]()
    rp = ephaptic_rule_params(_kernel_of(n_pos), alpha=0.02, v_rest=-65.0)
    with pytest.raises(ValueError, match=rf"{n_pos} positions.*6 neurons"):
        model.simulate(_six_cell_sim(rp))


@pytest.mark.parametrize("route", sorted(_ROUTE_MODELS))
def test_kernel_of_the_right_size_runs_and_n_does_not_change_the_voltages(route):
    kernel = _kernel_of(6)
    hand_built = {k: kernel[k] for k in ("src", "dst", "weight")}
    a = _ROUTE_MODELS[route]().simulate(_six_cell_sim(
        ephaptic_rule_params(kernel, alpha=0.02, v_rest=-65.0)))
    b = _ROUTE_MODELS[route]().simulate(_six_cell_sim(
        ephaptic_rule_params(hand_built, alpha=0.02, v_rest=-65.0)))
    assert np.all(np.isfinite(np.asarray(a.V_m)))
    _assert_same_run(np.asarray(a.V_m), np.asarray(b.V_m))


def test_hand_built_kernel_without_n_is_checked_by_id_range():
    ok = {"src": [0, 1, 5], "dst": [1, 2, 0], "weight": [0.5, 0.5, 1.0]}
    model = _adex_model(6)
    model.simulate(_six_cell_sim(ephaptic_rule_params(ok, alpha=0.02, v_rest=-65.0)))
    too_high = {"src": [0, 1, 6], "dst": [1, 2, 0], "weight": [0.5, 0.5, 1.0]}
    with pytest.raises(ValueError, match=r"6 neurons"):
        model.simulate(_six_cell_sim(ephaptic_rule_params(too_high, alpha=0.02, v_rest=-65.0)))


@pytest.mark.parametrize("bad, match", [
    ({"src": [0.0, 1.0], "dst": [1, 0], "weight": [1.0, 1.0]}, "src"),
    ({"src": [0, 1], "dst": np.array([1.0, 0.0]), "weight": [1.0, 1.0]}, "dst"),
    ({"src": [True, False], "dst": [1, 0], "weight": [1.0, 1.0]}, "src"),
    ({"src": [0, 1], "dst": [1, -1], "weight": [1.0, 1.0]}, "negative"),
    ({"src": [0, 1, 1], "dst": [1, 0], "weight": [1.0, 1.0]}, "length"),
    ({"src": [0, 1], "dst": [1, 0], "weight": [1.0]}, "length"),
    ({"src": [0, 1], "dst": [1, 0], "weight": [1.0, np.nan]}, "finite"),
    ({"src": [0, 1], "dst": [1, 0], "weight": [np.inf, 1.0]}, "finite"),
    ({"src": [0, 1], "dst": [1, 0], "weight": [1.0, 1.0], "n": 1.5}, "'n'"),
    ({"src": [0, 3], "dst": [1, 0], "weight": [1.0, 1.0], "n": 3}, "outside"),
])
def test_rule_params_refuse_malformed_kernels(bad, match):
    with pytest.raises(ValueError, match=match):
        ephaptic_rule_params(bad, alpha=0.1, v_rest=-65.0)


def test_rule_params_accept_integer_numpy_ids_and_an_empty_kernel():
    rp = ephaptic_rule_params(_kernel_of(5), alpha=0.1, v_rest=-65.0)
    assert rp["src"].dtype == jnp.int32 and rp["n"] == 5
    empty = ephaptic_rule_params({"src": [], "dst": [], "weight": []}, alpha=0.1, v_rest=-65.0)
    assert empty["src"].shape == (0,)


@pytest.mark.parametrize("name", ["alpha", "v_rest"])
@pytest.mark.parametrize("bad", [True, "0.1", None, float("nan"), float("inf"), -float("inf"),
                                 1j, np.array([0.1, 0.2])])
def test_rule_scalars_must_be_finite_real_numbers(name, bad):
    kw = {"alpha": 0.1, "v_rest": -65.0, name: bad}
    with pytest.raises(ValueError, match=name):
        ephaptic_rule_params(_kernel_of(4), **kw)


@pytest.mark.parametrize("name", ["alpha", "v_rest"])
def test_rule_scalars_set_directly_in_the_params_are_checked_at_run_time(name):
    rp = ephaptic_rule_params(_kernel_of(6), alpha=0.02, v_rest=-65.0)
    rp[name] = float("nan")
    with pytest.raises(ValueError, match=name):
        _adex_model(6).simulate(_six_cell_sim(rp))


def test_rule_scalars_accept_numpy_and_jax_numbers():
    for alpha, v_rest in [(np.float32(0.1), np.float64(-65.0)),
                          (jnp.asarray(0.1), jnp.asarray(-65.0)), (1, -65),
                          (jnp.asarray(0.1, jnp.bfloat16), jnp.asarray(-65.0, jnp.float16))]:
        rp = ephaptic_rule_params(_kernel_of(4), alpha=alpha, v_rest=v_rest)
        assert isinstance(rp["alpha"], float) and isinstance(rp["v_rest"], float)


def _timing_run_lif(alpha, v_rest):
    n = 3
    out = simulate_lif_edge(
        make_lif_params(("simple",) * 2), n_steps=n, dt_ms=2.0, edge_pre=np.zeros(0, int),
        edge_post=np.zeros(0, int), edge_weight=np.zeros(0), edge_delay_steps=np.zeros(0, int),
        I_ext_pA=np.zeros((n, 2)), V0_mV=np.array([4.0, 5.0]), record_v=True,
        hdp_rule=EPHAPTIC_RULE_NAME,
        hdp_rule_params=ephaptic_rule_params(_pair_kernel(), alpha=alpha, v_rest=v_rest))
    return np.asarray(out["V_mV"], np.float64), 0, np.array([4.0, 5.0])


def _timing_run_izh(alpha, v_rest):
    no_edges = EdgeList(
        pre=jnp.zeros((0,), jnp.int32), post=jnp.zeros((0,), jnp.int32), weight=jnp.zeros((0,)),
        receptor_index=jnp.zeros((0,), jnp.int32), tau_ms=jnp.zeros((0,)), source_calibration_status="x")
    V, _, _, _ = simulate_edge_recurrent_izhikevich_hdp_registered(
        _izh_pair_params(), no_edges, 3, 0.5, jax.random.PRNGKey(0), dtype="float64", noise_scale=0.0,
        hdp_rule=EPHAPTIC_RULE_NAME,
        hdp_rule_params=ephaptic_rule_params(_pair_kernel(), alpha=alpha, v_rest=v_rest))
    return np.asarray(V, np.float64), 1, np.asarray(IZH_V0_MV, np.float64)


def _timing_run_adex(alpha, v_rest):
    n, z = 3, np.zeros(0, dtype=np.int64)
    v0 = np.array([-60.0, -55.0])
    out = simulate_adex_hdp_registered(
        make_adex_params(("E", "E")), n_steps=n, dt_ms=1.0, edge_pre=z, edge_post=z,
        edge_weight_nS=np.zeros(0), edge_receptor=z, edge_delay_steps=z,
        receptor_reversal_mV=(0.0,), receptor_tau_ms=(5.0,), decay="exp",
        I_ext_pA=np.zeros((n, 2)), V0_mV=v0, record_v=True, hdp_rule=EPHAPTIC_RULE_NAME,
        hdp_rule_params=ephaptic_rule_params(_pair_kernel(), alpha=alpha, v_rest=v_rest))
    return np.asarray(out["V_mV"], np.float64), 0, v0


def _timing_run_adex2comp(alpha, v_rest):
    n, v0 = 3, np.array([-60.0, -55.0])
    out = simulate_adex2comp_hdp_registered(
        make_adex_params(("E", "E")), n_steps=n, dt_ms=1.0, decay="exp", alpha_soma=0.5, g_c_nS=10.0,
        I_ext_s_pA=np.zeros((n, 2)), V0_mV=v0, record_v=True, hdp_rule=EPHAPTIC_RULE_NAME,
        hdp_rule_params=ephaptic_rule_params(_pair_kernel(), alpha=alpha, v_rest=v_rest))
    return np.asarray(out["V_s_mV"], np.float64), 0, v0


def _pair_kernel():
    return ephaptic_kernel(np.array([[0.0, 0.0], [1.0, 0.0]]), sigma=1.0, cutoff=2.0)


@pytest.mark.x64
@pytest.mark.parametrize("run, v_rests", [(_timing_run_lif, (0.0, -10.0)),
                                          (_timing_run_izh, (-65.0, -90.0)),
                                          (_timing_run_adex, (-70.0, -90.0)),
                                          (_timing_run_adex2comp, (-70.0, -90.0))],
                         ids=["lif", "izhikevich", "adex", "adex2comp"])
def test_coupling_set_during_step_t_reads_the_voltages_after_step_t(run, v_rests):
    """The coupling of step 1 is model-free read off two v_rest values: delta = k (v_used - v_rest)."""
    a, b = v_rests
    V_free, target, v0 = run(0.0, a)
    neighbour = 1 - target
    d_a = run(0.02, a)[0][:, target] - V_free[:, target]
    d_b = run(0.02, b)[0][:, target] - V_free[:, target]
    assert d_a[0] == 0.0, "no coupling acts at step 0"
    k = (d_a[1] - d_b[1]) / (b - a)
    v_used = a + d_a[1] / k
    assert abs(V_free[0, neighbour] - v0[neighbour]) > 0.1, "fixture must move the neighbour in step 0"
    np.testing.assert_allclose(v_used, V_free[0, neighbour], atol=1e-3)


def test_rule_runs_under_jit_and_grad_with_traced_scalars():
    k = ephaptic_kernel(np.array([[0.0, 0.0], [1.0, 0.0]]), sigma=1.0, cutoff=2.0)
    n_steps = 20
    none = np.zeros(0, dtype=np.int64)
    lif_params = make_lif_params(("simple",) * 2)

    def v_end(alpha, v_rest):
        out = simulate_lif_edge(
            lif_params, n_steps=n_steps, dt_ms=0.1,
            edge_pre=none, edge_post=none, edge_weight=np.zeros(0), edge_delay_steps=none,
            I_ext_pA=np.zeros((n_steps, 2)), V0_mV=np.array([5.0, -3.0]), record_v=True,
            hdp_rule=EPHAPTIC_RULE_NAME,
            hdp_rule_params=ephaptic_rule_params(k, alpha=alpha, v_rest=v_rest))
        return jnp.sum(out["V_mV"][-1])

    ga, gv = jax.jit(jax.grad(v_end, argnums=(0, 1)))(jnp.asarray(0.1), jnp.asarray(0.0))
    assert np.isfinite(float(ga)) and abs(float(ga)) > 0.0
    assert np.isfinite(float(gv)) and abs(float(gv)) > 0.0
    _assert_same_run(jax.jit(v_end)(jnp.asarray(0.1), jnp.asarray(0.0)), v_end(0.1, 0.0))


# Whatever ran correctly keeps running: shapes of alpha, v_rest and n, and the numbers they may take.


def _pair_v(rule_params, n_steps=20, lif=None):
    """Two LIF cells coupled by the rule only; build ``lif`` outside a traced function."""
    none = np.zeros(0, dtype=np.int64)
    out = simulate_lif_edge(
        make_lif_params(("simple",) * 2) if lif is None else lif, n_steps=n_steps, dt_ms=0.1,
        edge_pre=none, edge_post=none, edge_weight=np.zeros(0), edge_delay_steps=none,
        I_ext_pA=np.zeros((n_steps, 2)), V0_mV=np.array([5.0, -3.0]), record_v=True,
        hdp_rule=EPHAPTIC_RULE_NAME, hdp_rule_params=rule_params)
    return out["V_mV"]


def _pair_params(**over):
    return {**ephaptic_rule_params(_pair_kernel(), alpha=0.1, v_rest=0.0), **over}


@pytest.mark.parametrize("alpha", [np.array([0.1, 0.1]), np.array([0.1]), jnp.asarray([0.1, 0.1]),
                                   jnp.asarray([0.1])])
def test_alpha_per_neuron_or_of_shape_one_runs_like_the_scalar(alpha):
    _assert_same_run(np.asarray(_pair_v(_pair_params(alpha=alpha))),
                     np.asarray(_pair_v(_pair_params())))


def test_alpha_per_neuron_acts_on_its_own_neuron():
    both = np.asarray(_pair_v(_pair_params()))
    free = np.asarray(_pair_v(_pair_params(alpha=0.0)))
    mixed = np.asarray(_pair_v(_pair_params(alpha=np.array([0.1, 0.0]))))
    _assert_same_run(mixed[:, 1], free[:, 1])  # no coupling reaches neuron 1
    assert np.abs(mixed[:, 0] - free[:, 0]).max() > 1e-6
    assert np.abs(mixed[:, 0] - both[:, 0]).max() > 1e-6


def test_v_rest_per_pair_runs_like_the_scalar():
    _assert_same_run(np.asarray(_pair_v(_pair_params(v_rest=np.zeros(2)))),
                     np.asarray(_pair_v(_pair_params())))
    shifted = np.asarray(_pair_v(_pair_params(v_rest=np.array([0.0, 4.0]))))
    assert np.abs(shifted - np.asarray(_pair_v(_pair_params()))).max() > 1e-6


@pytest.mark.parametrize("shape", [(2,), (1,)])
def test_grad_with_respect_to_a_vector_alpha(shape):
    g = jax.grad(lambda a: jnp.sum(_pair_v(_pair_params(alpha=a))[-1]))(jnp.full(shape, 0.1))
    assert g.shape == shape and np.all(np.isfinite(np.asarray(g))) and np.all(np.abs(np.asarray(g)) > 0.0)


@pytest.mark.parametrize("name", ["alpha", "v_rest"])
@pytest.mark.parametrize("bad", [np.array([0.1, np.nan]), np.array([np.inf, 0.1]),
                                 np.array([True, False]), np.array(["a", "b"]),
                                 np.array([0.1, 0.2], dtype=complex)])
def test_step_refuses_arrays_that_are_not_finite_and_real(name, bad):
    with pytest.raises(ValueError, match=name):
        _pair_v(_pair_params(**{name: bad}))


def test_step_refuses_a_complex_traced_value():
    lif = make_lif_params(("simple",) * 2)
    with pytest.raises(ValueError, match="alpha"):
        jax.jit(lambda a: jnp.sum(_pair_v(_pair_params(alpha=a), lif=lif)))(
            jnp.asarray([0.1, 0.1], jnp.complex64))


def test_scalars_that_convert_to_a_finite_float_are_accepted():
    rp = ephaptic_rule_params(_kernel_of(4), alpha=Fraction(1, 10), v_rest=Decimal("-65"))
    assert rp["alpha"] == 0.1 and rp["v_rest"] == -65.0
    assert isinstance(rp["alpha"], float) and isinstance(rp["v_rest"], float)
    by_hand = _pair_params(alpha=Fraction(1, 10), v_rest=Decimal("0"))
    _assert_same_run(np.asarray(_pair_v(by_hand)), np.asarray(_pair_v(_pair_params())))
    for bad in (Decimal("NaN"), Decimal("Infinity"), 1j, 10**400, np.array("0.1", dtype=object),
                np.array(True, dtype=object), np.array(None)):
        with pytest.raises(ValueError, match="alpha"):
            ephaptic_rule_params(_kernel_of(4), alpha=bad, v_rest=-65.0)
        with pytest.raises(ValueError, match="alpha"):
            _pair_v(_pair_params(alpha=bad))


_N_FORMS = {"int": int, "np.int32": np.int32, "np.int64": np.int64, "np.uint8": np.uint8,
            "numpy 0-d": np.asarray, "jax 0-d": jnp.asarray}


@pytest.mark.parametrize("form", sorted(_N_FORMS))
def test_kernel_n_may_be_any_integer_scalar(form):
    kernel = {**_kernel_of(5), "n": _N_FORMS[form](5)}
    rp = ephaptic_rule_params(kernel, alpha=0.1, v_rest=-65.0)
    assert rp["n"] == 5 and type(rp["n"]) is int
    with pytest.raises(ValueError, match="outside"):
        ephaptic_rule_params({**kernel, "n": _N_FORMS[form](2)}, alpha=0.1, v_rest=-65.0)


@pytest.mark.parametrize("bad", [True, np.True_, 5.0, np.float32(5), -1, np.array([5, 5]),
                                 jnp.asarray([5]), "5", np.array(True), jnp.asarray(5.0)])
def test_kernel_n_refuses_bool_float_negative_and_non_scalars(bad):
    with pytest.raises(ValueError, match="'n'"):
        ephaptic_rule_params({**_kernel_of(5), "n": bad}, alpha=0.1, v_rest=-65.0)


def test_kernel_through_tree_map_runs_like_the_kernel():
    kernel = _kernel_of(6)
    mapped = jax.tree_util.tree_map(jnp.asarray, kernel)
    a = _adex_model(6).simulate(_six_cell_sim(ephaptic_rule_params(kernel, alpha=0.02, v_rest=-65.0)))
    b = _adex_model(6).simulate(_six_cell_sim(ephaptic_rule_params(mapped, alpha=0.02, v_rest=-65.0)))
    _assert_same_run(np.asarray(a.V_m), np.asarray(b.V_m))
    with pytest.raises(ValueError, match=r"6 positions.*2 neurons"):
        _pair_v(ephaptic_rule_params(mapped, alpha=0.1, v_rest=0.0))


def test_kernel_with_a_traced_n_is_a_jit_argument_and_a_vmap_axis():
    lif = make_lif_params(("simple",) * 2)

    def v_of(kernel):
        return _pair_v(ephaptic_rule_params(kernel, alpha=0.1, v_rest=0.0), lif=lif)

    k1 = _pair_kernel()
    k2 = {**k1, "weight": k1["weight"] * 0.5}
    expect = [np.asarray(v_of(k)) for k in (k1, k2)]
    _assert_same_run(jax.jit(v_of)(k1), expect[0])
    stacked = jax.tree_util.tree_map(lambda *x: jnp.stack(x), k1, k2)
    assert stacked["n"].shape == (2,)
    _assert_same_run(jax.vmap(v_of)(stacked), np.stack(expect))
    for bad in (jnp.asarray(2.0), jnp.asarray([2, 2]), jnp.asarray(True)):
        with pytest.raises(ValueError, match="'n'"):
            jax.jit(lambda n: v_of({**k1, "n": n}))(bad)


def test_hand_built_kernel_gives_the_params_it_always_gave():
    hand = {"src": [0, 1, 5], "dst": [1, 2, 0], "weight": [0.5, 0.5, 1.0]}
    rp = ephaptic_rule_params(hand, alpha=0.1, v_rest=-65.0)
    assert sorted(rp) == ["alpha", "dst", "src", "v_rest", "weight"]
    always = {"alpha": 0.1, "v_rest": -65.0, "src": [0, 1, 5], "dst": [1, 2, 0], "weight": [0.5, 0.5, 1.0]}
    assert config_hash({k: np.asarray(v).tolist() for k, v in rp.items()}) == config_hash(always)


@pytest.mark.parametrize("weight", [np.array([1.0 + 1.0j, 1.0]), [1.0 + 1.0j, 1.0], [1j, 1j]])
def test_complex_weights_are_refused_by_name(weight):
    kernel = {"src": [0, 1], "dst": [1, 0], "weight": weight}
    with pytest.raises(ValueError, match="weight.*complex"):
        ephaptic_rule_params(kernel, alpha=0.1, v_rest=0.0)
    rp = _pair_params()
    rp["weight"] = np.asarray(weight)
    with pytest.raises(ValueError, match="weight.*complex"):
        _pair_v(rp)


def test_complex_traced_weights_are_refused_by_name():
    def build(w):
        return ephaptic_rule_params({"src": [0, 1], "dst": [1, 0], "weight": w}, alpha=0.1, v_rest=0.0)

    w = jnp.asarray([1.0, 1.0], jnp.complex64)
    with pytest.raises(ValueError, match="weight.*complex"):
        jax.jit(build)(w)
    lif = make_lif_params(("simple",) * 2)
    with pytest.raises(ValueError, match="weight.*complex"):
        jax.jit(lambda w: jnp.sum(_pair_v({**_pair_params(), "weight": w}, lif=lif)))(w)


@pytest.mark.parametrize("form", [list, np.array, jnp.asarray])
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_fixed_weights_are_checked_inside_jit_as_outside(form, bad):
    def build(weight, scale):
        kernel = {"src": np.array([0, 1]), "dst": np.array([1, 0]), "weight": weight}
        return scale * ephaptic_rule_params(kernel, alpha=0.1, v_rest=0.0)["weight"]

    good, wrong = form([0.5, 0.25]), form([0.5, bad])
    np.testing.assert_array_equal(np.asarray(jax.jit(lambda s: build(good, s))(1.0)), [0.5, 0.25])
    with pytest.raises(ValueError, match="weight must be finite"):
        build(wrong, 1.0)
    with pytest.raises(ValueError, match="weight must be finite"):
        jax.jit(lambda s: build(wrong, s))(1.0)


def test_a_kernel_of_another_size_says_how_to_use_a_block():
    block = {"src": [0, 1], "dst": [1, 0], "weight": [0.5, 0.5], "n": 2}
    model = _adex_model(6)
    with pytest.raises(ValueError, match=r"2 positions.*6 neurons.*n set to the model's neuron count"):
        model.simulate(_six_cell_sim(ephaptic_rule_params(block, alpha=0.02, v_rest=-65.0)))
    whole = ephaptic_rule_params({**block, "n": 6}, alpha=0.02, v_rest=-65.0)
    bare = ephaptic_rule_params({k: block[k] for k in ("src", "dst", "weight")}, alpha=0.02, v_rest=-65.0)
    _assert_same_run(np.asarray(model.simulate(_six_cell_sim(whole)).V_m),
                     np.asarray(model.simulate(_six_cell_sim(bare)).V_m))


def test_ids_are_range_checked_when_n_is_given_and_when_only_one_array_is_concrete():
    model = _adex_model(6)
    rp = ephaptic_rule_params(_kernel_of(6), alpha=0.02, v_rest=-65.0)
    rp["src"] = rp["src"].at[-1].set(9)
    with pytest.raises(ValueError, match="outside"):
        model.simulate(_six_cell_sim(rp))

    lif = make_lif_params(("simple",) * 2)

    def run(src):
        params = {"alpha": 0.1, "v_rest": 0.0, "src": src, "dst": np.array([1, 7], np.int32),
                  "weight": np.ones(2), "n": 2}
        return jnp.sum(_pair_v(params, lif=lif))

    with pytest.raises(ValueError, match="'dst'.*outside"):
        jax.jit(run)(jnp.asarray([0, 1], jnp.int32))


def test_ids_outside_the_given_n_say_what_n_means():
    kernel = {"src": [0, 3], "dst": [1, 0], "weight": [1.0, 1.0], "n": 3}
    with pytest.raises(ValueError, match=r"kernel's own number of positions.*neuron count"):
        ephaptic_rule_params(kernel, alpha=0.1, v_rest=0.0)
    rp = _pair_params(src=jnp.asarray([0, 5], jnp.int32), n=2)
    with pytest.raises(ValueError, match=r"kernel's own number of positions.*neuron count"):
        _pair_v(rp)


# A list may hold traced values, and a fixed array is judged inside jit as outside.


_TRANSFORMS = {"grad": jax.grad, "jit": jax.jit,
               "jvp": lambda f: lambda x: jax.jvp(f, (x,), (jnp.ones_like(x),))}


@pytest.mark.parametrize("transform", sorted(_TRANSFORMS))
@pytest.mark.parametrize("name", ["alpha", "v_rest", "weight", "kernel weight"])
def test_a_list_that_holds_a_traced_value_runs_like_the_array(name, transform):
    lif = make_lif_params(("simple",) * 2)

    def total(x, form):
        pair = form([x, 0.25])
        if name == "kernel weight":
            rp = ephaptic_rule_params({**_pair_kernel(), "weight": pair}, alpha=0.1, v_rest=0.0)
        else:
            rp = _pair_params(**{name: pair})
        return jnp.sum(_pair_v(rp, lif=lif))

    listed, array = (_TRANSFORMS[transform](lambda x: total(x, form))(jnp.asarray(0.5)) for form in (list, jnp.asarray))
    _assert_same_run(listed, array)
    assert np.all(np.isfinite(np.asarray(listed))) and np.all(np.asarray(listed) != 0.0)


def test_a_list_of_ids_may_hold_a_traced_value():
    lif = make_lif_params(("simple",) * 2)

    def run(i):
        kernel = {"src": [i, 1], "dst": [1, 0], "weight": [1.0, 1.0]}
        return _pair_v(ephaptic_rule_params(kernel, alpha=0.1, v_rest=0.0), lif=lif)

    _assert_same_run(jax.jit(run)(0), run(0))


def test_a_scalar_that_is_a_list_holding_a_traced_value_is_refused_by_name():
    with pytest.raises(ValueError, match="alpha must be a finite real scalar"):
        jax.jit(lambda a: ephaptic_rule_params(_pair_kernel(), alpha=[a], v_rest=0.0)["alpha"])(0.1)


@pytest.mark.parametrize("name", ["src", "dst"])
@pytest.mark.parametrize("form", [list, np.array, jnp.asarray])
def test_fixed_ids_are_checked_inside_jit_as_outside(form, name):
    lif = make_lif_params(("simple",) * 2)

    def run(ids, s):
        kernel = {"src": [0, 1], "dst": [1, 0], "weight": [1.0, 1.0], name: ids}
        return _pair_v(ephaptic_rule_params(kernel, alpha=0.1 * s, v_rest=0.0), lif=lif)

    good, bad = form([1, 0]), form([0, 5])
    _assert_same_run(jax.jit(lambda s: run(good, s))(1.0), run(good, 1.0))
    with pytest.raises(ValueError, match=f"{name!r} holds ids in .*2 neurons"):
        run(bad, 1.0)
    with pytest.raises(ValueError, match=f"{name!r} holds ids in .*2 neurons"):
        jax.jit(lambda s: run(bad, s))(1.0)


def test_a_negative_id_in_params_written_by_hand_is_refused():
    with pytest.raises(ValueError, match=r"'src' holds ids in \[-1, 0\]"):
        _pair_v(_pair_params(src=jnp.asarray([0, -1], jnp.int32)))


@pytest.mark.parametrize("form", [list, np.array, jnp.asarray])
def test_weights_that_are_not_finite_are_refused_in_params_written_by_hand(form):
    lif, bad = make_lif_params(("simple",) * 2), form([0.5, np.nan])
    with pytest.raises(ValueError, match="weight must be finite"):
        _pair_v(_pair_params(weight=bad), lif=lif)
    with pytest.raises(ValueError, match="weight must be finite"):
        jax.jit(lambda s: s * _pair_v(_pair_params(weight=bad), lif=lif))(1.0)


def test_a_weight_too_large_for_float32_is_refused_by_the_builder():
    kernel = {"src": [0, 1], "dst": [1, 0], "weight": np.array([1e300, 1.0])}

    def build(s):
        return s * ephaptic_rule_params(kernel, alpha=0.1, v_rest=0.0)["weight"]

    with jax.enable_x64(False), np.errstate(over="ignore"):
        with pytest.raises(ValueError, match="weight must be finite"):
            build(1.0)
        with pytest.raises(ValueError, match="weight must be finite"):
            jax.jit(build)(1.0)


@pytest.mark.parametrize("weight", [0.5, np.float32(0.5), jnp.asarray(0.5)])
def test_one_scalar_weight_serves_every_pair(weight):
    ids = {"src": [0, 1], "dst": [1, 0]}
    one, per_pair = (ephaptic_rule_params({**ids, "weight": w}, alpha=0.1, v_rest=0.0) for w in (weight, [0.5, 0.5]))
    _assert_same_run(np.asarray(_pair_v(one)), np.asarray(_pair_v(per_pair)))
    with pytest.raises(ValueError, match="weight must be finite"):
        ephaptic_rule_params({**ids, "weight": float("nan")}, alpha=0.1, v_rest=0.0)
