"""Tests for AdEx source feedback (record_only, closed_loop, replay)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne._construct_adex import adex_kernel_args
from jaxfne._model_simulate import simulate_adex_seed_batch, simulate_lif_seed_batch
from jaxfne._signals import Simulation
from jaxfne.emitters_adex import adex_step, make_adex_params, simulate_adex, simulate_adex_hdp_registered
from jaxfne.neuronal_tensor import Area, InterConnection, Layer, NeuronType, NeuronalTensor, RuntimeConfiguration, StaticParams


def _assert_bitwise_result_equal(a: dict, b: dict) -> None:
    """Assert exact IEEE-754 bit identity on all arrays in two simulate_adex dicts."""
    assert set(a.keys()) == set(b.keys())
    for k in a:
        if k == "event_delivery":
            assert a[k] == b[k]
            continue
        va = np.asarray(a[k])
        vb = np.asarray(b[k])
        assert va.shape == vb.shape and va.dtype == vb.dtype
        assert np.all(np.isfinite(va)), f"{k} not finite"
        if np.issubdtype(va.dtype, np.floating):
            assert np.array_equal(va.view(np.uint32), vb.view(np.uint32)), f"{k} bit mismatch"
        else:
            assert np.array_equal(va, vb), f"{k} mismatch"


def _base_network_args(*, n_steps=40, dt_ms=0.1, has_zero=False, ext_mode="none", edge_delivery="all_edges"):
    params = make_adex_params(["E", "PV", "E", "SOM"])
    rev = (0.0, -80.0)
    tau = (2.0, 6.0)
    kw = dict(
        n_steps=n_steps,
        dt_ms=dt_ms,
        edge_pre=np.array([0, 1, 2, 0], dtype=np.int32),
        edge_post=np.array([1, 2, 3, 2], dtype=np.int32),
        edge_weight_nS=np.array([2.5, -1.8, 1.2, 3.0], dtype=np.float32),
        edge_receptor=np.array([0, 1, 0, 0], dtype=np.int32),
        edge_delay_steps=np.array([1, 2, 1, 3], dtype=np.int32),
        receptor_reversal_mV=rev,
        receptor_tau_ms=tau,
        decay="exp",
        step_order="default",
        I_ext_pA=np.array([2500.0, 200.0, 2200.0, 100.0], dtype=np.float32),
        record_v=True,
        edge_delivery=edge_delivery,
    )
    if has_zero:
        kw.update(
            edge0_pre=np.array([0, 2], dtype=np.int32),
            edge0_post=np.array([2, 3], dtype=np.int32),
            edge0_weight_nS=np.array([4.0, 2.5], dtype=np.float32),
            edge0_receptor=np.array([0, 0], dtype=np.int32),
            intra_step_rounds=4,
        )
    if ext_mode == "delayed":
        kw.update(
            ext_targets=np.array([0, 2], dtype=np.int32),
            ext_lambda=0.4,
            ext_weight_nS=1.5,
            ext_receptor=0,
            ext_delay_steps=2,
            key=jax.random.PRNGKey(7),
        )
    elif ext_mode == "same_step":
        kw.update(
            ext_targets=np.array([0, 2], dtype=np.int32),
            ext_lambda=0.4,
            ext_weight_nS=1.5,
            ext_receptor=0,
            ext_delay_steps=0,
            key=jax.random.PRNGKey(7),
        )
    elif ext_mode == "multi":
        kw.update(
            extm_targets=np.array([0, 1, 3], dtype=np.int32),
            extm_lambda=np.array([0.4, 0.3, 0.2], dtype=np.float32),
            extm_weight_nS=np.array([1.2, 0.9, 1.5], dtype=np.float32),
            extm_receptor=np.array([0, 0, 0], dtype=np.int32),
            extm_delay_steps=np.array([1, 2, 1], dtype=np.int32),
            extm_entry_sizes=np.array([2, 1], dtype=np.int32),
            key=jax.random.split(jax.random.PRNGKey(11), 2),
        )
    return params, kw


def _model_cfg(*, with_zero=False):
    cfg = (
        jtfne.Configuration()
        .network(name="adex_sf", n=6, cell_types={"E": 0.5, "PV": 0.25, "SOM": 0.25})
        .emitter(family="adex", adex_decay="exp", adex_step_order="default")
        .mechanisms(name="ampa", kind="receptor", params={"tau_ms": 2.0, "reversal_mV": 0.0})
        .mechanisms(name="gaba", kind="receptor", params={"tau_ms": 8.0, "reversal_mV": -80.0})
        .connections(
            name="e_e", source={"cell_type": "E"}, target={"cell_type": "E"},
            probability=1.0, weight=2.0, mechanism="ampa", delay_ms=0.2, sampling="bernoulli",
        )
        .connections(
            name="e_pv", source={"cell_type": "E"}, target={"cell_type": "PV"},
            probability=1.0, weight=1.5, mechanism="ampa", delay_ms=0.1, sampling="bernoulli",
        )
        .connectivity(edge_seed=3)
    )
    if with_zero:
        cfg = cfg.connections(
            name="pv_som0", source={"cell_type": "PV"}, target={"cell_type": "SOM"},
            probability=1.0, weight=1.5, mechanism="ampa", delay_ms=0.0,
            intra_step_rounds=3, sampling="bernoulli",
        )
    return cfg


# --- 1. Absent-mode bitwise parity & signed-zero / nonfinite sanity ---


def test_bitwise_helper_distinguishes_signed_zero():
    pos = np.array([0.0], dtype=np.float32)
    neg = np.array([-0.0], dtype=np.float32)
    assert np.array_equal(pos, neg)
    assert not np.array_equal(pos.view(np.uint32), neg.view(np.uint32))


@pytest.mark.parametrize(
    "ext_mode,has_zero,edge_delivery",
    [
        ("none", False, "all_edges"),
        ("delayed", False, "all_edges"),
        ("same_step", False, "all_edges"),
        ("multi", False, "all_edges"),
        ("delayed", False, "event"),
        ("delayed", True, "all_edges"),
        ("same_step", True, "all_edges"),
        ("multi", True, "all_edges"),
    ],
)
def test_absent_source_feedback_bitwise_parity(ext_mode, has_zero, edge_delivery):
    params, kw = _base_network_args(ext_mode=ext_mode, has_zero=has_zero, edge_delivery=edge_delivery)
    base = simulate_adex(params, **kw)
    explicit_none = simulate_adex(params, **kw, source_feedback=None)
    assert "q" not in base
    assert "q" not in explicit_none
    _assert_bitwise_result_equal(base, explicit_none)


def test_absent_model_level_q_none_and_get_refuses():
    model = jtfne.construct(_model_cfg())
    drive = {"n_sources": 5, "rate_hz": 40.0, "weight_nS": 2.0, "mechanism": "ampa",
             "target_cell_types": ["E"], "delay_ms": 0.2, "seed": 1}
    sig = model.simulate(Simulation(duration_ms=5.0, dt_ms=0.1, poisson_drive=drive))
    assert sig.q is None
    with pytest.raises(ValueError, match="q not recorded"):
        sig.get("q")


# --- 2. Record-only mode: bitwise parity + step-4 pre-update V & post-arrival g oracle ---


def _independent_step4_oracle(params, kw, R_mat):
    """Step-by-step NumPy/JAX oracle recording exact step-4 pre-update V and post-arrival g."""
    n_steps = kw["n_steps"]
    dt_ms = kw["dt_ms"]
    N = int(params.C_pF.shape[0])
    n_r = len(kw["receptor_tau_ms"])
    dtype = params.C_pF.dtype
    rev = jnp.asarray(kw["receptor_reversal_mV"], dtype)
    tau = np.asarray(kw["receptor_tau_ms"], dtype=np.float64)
    decay = jnp.asarray(np.exp(-dt_ms / tau), dtype)
    pre = np.asarray(kw["edge_pre"], dtype=np.int32)
    post = np.asarray(kw["edge_post"], dtype=np.int32)
    absw = jnp.asarray(np.abs(kw["edge_weight_nS"]), dtype)
    rec = np.asarray(kw["edge_receptor"], dtype=np.int32)
    delay = np.asarray(kw["edge_delay_steps"], dtype=np.int32)
    L = int(max(delay.max(), kw.get("ext_delay_steps", 0),
                int(np.max(kw["extm_delay_steps"])) if "extm_delay_steps" in kw else 0, 1))
    V = jnp.asarray(params.EL_mV, dtype)
    w = jnp.zeros((N,), dtype)
    ref = jnp.zeros((N,), jnp.int32)
    g = jnp.zeros((N, n_r), dtype)
    ring = np.zeros((L, N), dtype=bool)
    I_ext = jnp.asarray(kw["I_ext_pA"], dtype)
    has_zero = "edge0_pre" in kw
    if has_zero:
        pre0 = np.asarray(kw["edge0_pre"], dtype=np.int32)
        post0 = np.asarray(kw["edge0_post"], dtype=np.int32)
        absw0 = np.abs(np.asarray(kw["edge0_weight_nS"], dtype=np.float32))
        rec0 = np.asarray(kw["edge0_receptor"], dtype=np.int32)

    q_oracle = []
    q_post_v = []
    q_pre_fp = []
    R_j = jnp.asarray(R_mat, dtype)
    # Use external arrivals from standalone absent run? Only test deterministic / no-ext or reconstruct ext
    for t in range(n_steps):
        add = np.zeros((N, n_r), dtype=np.float32)
        for e in range(len(pre)):
            if ring[(t - delay[e]) % L, pre[e]]:
                add[post[e], rec[e]] += float(absw[e])
        g = g * decay[None, :] + jnp.asarray(add, dtype)
        V_step4 = V
        if not has_zero:
            I_jr = g * (rev[None, :] - V_step4[:, None])
            I_tot = jnp.sum(I_jr, axis=1) + I_ext
            (V, w, ref), spk = adex_step((V, w, ref), I_tot, params, dt_ms, kw["step_order"])
            g_step4 = g
        else:
            I_tot = jnp.sum(g * (rev[None, :] - V_step4[:, None]), axis=1) + I_ext
            (V1, w1, ref1), spk0 = adex_step((V, w, ref), I_tot, params, dt_ms, kw["step_order"])
            q_pre_fp.append(np.asarray(jnp.einsum("mnr,nr->m", R_j, g * (rev[None, :] - V_step4[:, None]))))
            spk_acc = np.asarray(spk0, dtype=bool)
            prev_new = spk_acc.copy()
            Vc, wc, refc, gc = V1, w1, ref1, g
            for _ in range(kw["intra_step_rounds"]):
                if not any(prev_new[pre0]):
                    break
                add0 = np.zeros((N, n_r), dtype=np.float32)
                for e0 in range(len(pre0)):
                    if prev_new[pre0[e0]]:
                        add0[post0[e0], rec0[e0]] += float(absw0[e0])
                gc = gc + jnp.asarray(add0, dtype)
                I_2 = jnp.sum(gc * (rev[None, :] - V_step4[:, None]), axis=1) + I_ext
                (Vn, wn, refn), spkn = adex_step((V, w, ref), I_2, params, dt_ms, kw["step_order"])
                take = jnp.asarray(~spk_acc)
                Vc = jnp.where(take, Vn, Vc)
                wc = jnp.where(take, wn, wc)
                refc = jnp.where(take, refn, refc)
                spkn_b = np.asarray(spkn, dtype=bool)
                prev_new = spkn_b & ~spk_acc
                spk_acc = spk_acc | spkn_b
            V, w, ref, g = Vc, wc, refc, gc
            spk = jnp.asarray(spk_acc)
            g_step4 = g
            I_jr = g_step4 * (rev[None, :] - V_step4[:, None])
        q_oracle.append(np.asarray(jnp.einsum("mnr,nr->m", R_j, I_jr)))
        q_post_v.append(np.asarray(jnp.einsum("mnr,nr->m", R_j, g_step4 * (rev[None, :] - V[:, None]))))
        ring[t % L] = np.asarray(spk, dtype=bool)
    return np.stack(q_oracle), np.stack(q_post_v), (np.stack(q_pre_fp) if q_pre_fp else None)


@pytest.mark.parametrize("has_zero", [False, True])
def test_record_only_bitwise_parity_and_step4_oracle(has_zero):
    params, kw = _base_network_args(n_steps=45, ext_mode="none", has_zero=has_zero)
    N = int(params.C_pF.shape[0])
    n_r = len(kw["receptor_tau_ms"])
    M = 2
    rng = np.random.default_rng(42)
    R_mat = rng.normal(size=(M, N, n_r)).astype(np.float32)

    absent = simulate_adex(params, **kw)
    rec = simulate_adex(params, **kw, source_feedback={"R": R_mat})

    q_got = rec.pop("q")
    _assert_bitwise_result_equal(absent, rec)
    assert q_got.shape == (kw["n_steps"], M)
    assert q_got.dtype == params.C_pF.dtype

    q_oracle, q_post_v, q_pre_fp = _independent_step4_oracle(params, kw, R_mat)
    np.testing.assert_allclose(np.asarray(q_got), q_oracle, rtol=1e-6, atol=1e-5)
    # Prove step-4 pre-update V (NOT post-step V_mV) was used
    assert np.max(np.abs(np.asarray(q_got) - q_post_v)) > 1.0
    if has_zero:
        assert q_pre_fp is not None
        # Prove delay-0 fixed-point conductance entered q_t
        assert np.max(np.abs(np.asarray(q_got) - q_pre_fp)) > 1.0


@pytest.mark.parametrize("ext_mode,edge_delivery", [("delayed", "event"), ("same_step", "all_edges"), ("multi", "all_edges")])
def test_record_only_across_drive_and_delivery_paths(ext_mode, edge_delivery):
    params, kw = _base_network_args(n_steps=30, ext_mode=ext_mode, edge_delivery=edge_delivery)
    N = int(params.C_pF.shape[0])
    n_r = len(kw["receptor_tau_ms"])
    R_mat = np.ones((2, N, n_r), dtype=np.float32) * 0.25
    absent = simulate_adex(params, **kw)
    rec = simulate_adex(params, **kw, source_feedback={"R": R_mat})
    q = rec.pop("q")
    _assert_bitwise_result_equal(absent, rec)
    assert q.shape == (30, 2) and np.all(np.isfinite(np.asarray(q)))


# --- 3. Analytic 2-cell source->receiver, lone-cell self-cancellation, zero traced C ---


@pytest.mark.parametrize("lag_steps", [1, 3])
def test_closed_loop_analytic_two_cell_source_receiver(lag_steps):
    """Cell 0 triggers a self-edge spike at t=0 -> g at t=1 -> q[1] drives Cell 1 at t=1+lag."""
    params = make_adex_params(["E", "E"])
    dt_ms = 0.1
    n_steps = 12
    # Drive cell 0 hard at t=0 only so cell 0 spikes at t=0 and sends a delayed spike to itself at t=1
    I_ext = np.zeros((n_steps, 2), dtype=np.float32)
    I_ext[0, 0] = 60000.0
    w0 = 5.0
    c_gain = 0.4
    R_mat = np.zeros((1, 2, 1), dtype=np.float32)
    R_mat[0, 0, 0] = 1.0
    C_mat = np.zeros((2, 1), dtype=np.float32)
    C_mat[1, 0] = c_gain

    base_kw = dict(
        n_steps=n_steps,
        dt_ms=dt_ms,
        edge_pre=np.array([0], dtype=np.int32),
        edge_post=np.array([0], dtype=np.int32),
        edge_weight_nS=np.array([w0], dtype=np.float32),
        edge_receptor=np.array([0], dtype=np.int32),
        edge_delay_steps=np.array([1], dtype=np.int32),
        receptor_reversal_mV=(0.0,),
        receptor_tau_ms=(2.0,),
        decay="exp",
        I_ext_pA=I_ext,
        record_v=True,
    )
    absent = simulate_adex(params, **base_kw)
    cl = simulate_adex(params, **base_kw, source_feedback={"R": R_mat, "C": C_mat, "lag_steps": lag_steps})

    # Pre-lag steps (0 .. lag_steps) have zero feedback (q[0]=0, q[1] arrives at t=1+lag_steps)
    np.testing.assert_array_equal(np.asarray(cl["V_mV"])[: 1 + lag_steps, 1], np.asarray(absent["V_mV"])[: 1 + lag_steps, 1])

    # Analytic q[1]: g[1, 0] = w0, V_pre[0] = EL_mV[0] (-65) because cell 0 spiked & reset at t=0!
    v_pre0 = float(absent["V_mV"][0, 0])
    q1_analytic = w0 * (0.0 - v_pre0)
    np.testing.assert_allclose(float(cl["q"][1, 0]), q1_analytic, rtol=1e-6, atol=1e-5)

    # At step t_hit = 1 + lag_steps, Cell 1 receives analytic I_fb = c_gain * q1_analytic
    t_hit = 1 + lag_steps
    i_fb_hit = c_gain * q1_analytic
    v1_before = float(absent["V_mV"][t_hit - 1, 1])
    # Single Euler step on Cell 1 from v1_before (w=0, ref=0 since subthreshold)
    one_p = make_adex_params(["E"])
    (v1_next, _, _), _ = adex_step(
        (jnp.array([v1_before], jnp.float32), jnp.array([0.0], jnp.float32), jnp.array([0], jnp.int32)),
        jnp.array([i_fb_hit], jnp.float32),
        one_p,
        dt_ms,
        "default",
    )
    np.testing.assert_allclose(float(cl["V_mV"][t_hit, 1]), float(v1_next[0]), rtol=1e-6, atol=1e-5)
    assert abs(float(cl["V_mV"][t_hit, 1]) - float(absent["V_mV"][t_hit, 1])) > 0.05


def test_closed_loop_lone_cell_and_diagonal_self_cancellation():
    """Closed-loop self-term cancels C@q - D*I_jr in 1-cell and N-cell diagonal networks."""
    # 1-cell network with self-excitation so g > 0 and q is large
    p1 = make_adex_params(["E"], overrides={"E": {"Tref_ms": 0.5}})
    I1 = np.zeros((25, 1), dtype=np.float32)
    I1[0, 0] = 60000.0
    kw1 = dict(
        n_steps=25, dt_ms=0.1,
        edge_pre=np.array([0], np.int32), edge_post=np.array([0], np.int32),
        edge_weight_nS=np.array([4.0], np.float32), edge_receptor=np.array([0], np.int32),
        edge_delay_steps=np.array([1], np.int32),
        receptor_reversal_mV=(0.0,), receptor_tau_ms=(5.0,), decay="exp",
        I_ext_pA=I1, record_v=True,
    )
    R1 = np.array([[[1.0]]], dtype=np.float32)
    C1 = np.array([[5.0]], dtype=np.float32)
    absent1 = simulate_adex(p1, **kw1)
    cl1 = simulate_adex(p1, **kw1, source_feedback={"R": R1, "C": C1, "lag_steps": 1})
    assert float(np.max(np.abs(np.asarray(cl1["q"])))) > 100.0
    # Self-cancellation keeps V_mV within float32 rounding of absent mode
    np.testing.assert_allclose(np.asarray(cl1["V_mV"]), np.asarray(absent1["V_mV"]), rtol=1e-6, atol=1e-5)
    np.testing.assert_array_equal(np.asarray(cl1["spikes"]), np.asarray(absent1["spikes"]))
    # Replay of same q has NO self-subtraction, so it shifts V_mV strongly after Tref
    rep1 = simulate_adex(p1, **kw1, source_feedback={"C": C1, "q_replay": cl1["q"], "lag_steps": 1})
    assert float(np.max(np.abs(np.asarray(rep1["V_mV"]) - np.asarray(cl1["V_mV"])))) > 1.0

    # N-cell diagonal network (each cell projects only to its own source and reads only its own source)
    p3 = make_adex_params(["E", "E", "E"], overrides={"E": {"Tref_ms": 0.5}})
    I3 = np.zeros((25, 3), dtype=np.float32)
    I3[0, :] = 60000.0
    kw3 = dict(
        n_steps=25, dt_ms=0.1,
        edge_pre=np.array([0, 1, 2], np.int32), edge_post=np.array([0, 1, 2], np.int32),
        edge_weight_nS=np.array([3.0, 4.0, 5.0], np.float32), edge_receptor=np.array([0, 0, 0], np.int32),
        edge_delay_steps=np.array([1, 1, 1], np.int32),
        receptor_reversal_mV=(0.0,), receptor_tau_ms=(5.0,), decay="exp",
        I_ext_pA=I3, record_v=True,
    )
    R3 = np.zeros((3, 3, 1), dtype=np.float32)
    C3 = np.zeros((3, 3), dtype=np.float32)
    for i in range(3):
        R3[i, i, 0] = 1.0 + 0.5 * i
        C3[i, i] = 4.0 + i
    absent3 = simulate_adex(p3, **kw3)
    cl3 = simulate_adex(p3, **kw3, source_feedback={"R": R3, "C": C3, "lag_steps": 2})
    np.testing.assert_allclose(np.asarray(cl3["V_mV"]), np.asarray(absent3["V_mV"]), rtol=1e-6, atol=1e-5)
    rep3 = simulate_adex(p3, **kw3, source_feedback={"C": C3, "q_replay": cl3["q"], "lag_steps": 2})
    assert float(np.max(np.abs(np.asarray(rep3["V_mV"]) - np.asarray(cl3["V_mV"])))) > 1.0


# --- 4. Replay mode ---


def test_replay_mode_returns_q_replay_and_matches_zero_self_closed_loop():
    params, kw = _base_network_args(n_steps=30, ext_mode="none")
    N = int(params.C_pF.shape[0])
    n_r = len(kw["receptor_tau_ms"])
    # Source only on cell 2 (it has incoming edges, so q is not zero), feedback only onto
    # cells 1 and 3 -> diag(C R) == 0, the self term is identically zero
    R_mat = np.zeros((1, N, n_r), dtype=np.float32)
    R_mat[0, 2, :] = 1.0
    C_mat = np.zeros((N, 1), dtype=np.float32)
    C_mat[1, 0] = 0.5
    C_mat[3, 0] = -0.3

    cl = simulate_adex(params, **kw, source_feedback={"R": R_mat, "C": C_mat, "lag_steps": 2})
    rep = simulate_adex(params, **kw, source_feedback={"C": C_mat, "q_replay": np.asarray(cl["q"], dtype=np.float64), "lag_steps": 2})

    q_cl = np.asarray(cl["q"])
    assert np.abs(q_cl).max() > 0.0, "fixture must carry a nonzero source signal"
    absent_v = np.asarray(simulate_adex(params, **kw)["V_mV"])
    assert np.abs(np.asarray(cl["V_mV"]) - absent_v).max() > 1e-3, "feedback must act on the targets"

    assert rep["q"].dtype == params.C_pF.dtype
    assert rep["q"].shape == (30, 1)
    np.testing.assert_array_equal(np.asarray(rep["q"]), np.asarray(cl["q"]))
    np.testing.assert_allclose(np.asarray(rep["V_mV"]), np.asarray(cl["V_mV"]), rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(np.asarray(rep["spikes"]), np.asarray(cl["spikes"]))

    # t < lag_steps has zero feedback vs absent
    absent = simulate_adex(params, **kw)
    np.testing.assert_allclose(np.asarray(rep["V_mV"])[:2], np.asarray(absent["V_mV"])[:2], rtol=1e-6, atol=1e-6)


# --- 5. Smooth subthreshold O(dt) convergence vs independently refined zero-delay reference ---


def _continuous_zero_delay_reference(dt_ref: float, t_total_ms: float, t_onset_ms: float, w0: float, c_gain: float, tau_ms: float):
    """Integrate continuous zero-delay 2-cell subthreshold ODE with Euler at fine dt_ref (NO lag_steps=0)."""
    p = make_adex_params(["E", "E"])
    C_pF = np.asarray(p.C_pF, dtype=np.float64)
    gL = np.asarray(p.gL_nS, dtype=np.float64)
    EL = np.asarray(p.EL_mV, dtype=np.float64)
    VT = np.asarray(p.VT_mV, dtype=np.float64)
    Delta = np.asarray(p.Delta_mV, dtype=np.float64)
    tauw = np.asarray(p.tauw_ms, dtype=np.float64)
    a = np.asarray(p.a_nS, dtype=np.float64)

    n_ref = int(round(t_total_ms / dt_ref))
    onset_step = int(round(t_onset_ms / dt_ref))
    decay = np.exp(-dt_ref / tau_ms)

    V = EL.copy()
    w = np.zeros(2, dtype=np.float64)
    g0 = 0.0
    V_hist = np.zeros((n_ref, 2), dtype=np.float64)
    for t in range(n_ref):
        g0 = g0 * decay + (w0 if t == onset_step else 0.0)
        I_syn0 = g0 * (0.0 - V[0])
        I_fb1 = c_gain * I_syn0  # instantaneous zero-delay feedback
        I_tot = np.array([I_syn0, I_fb1], dtype=np.float64)
        exp_c = gL * Delta * np.exp(np.minimum((V - VT) / Delta, 20.0))
        dV = (gL * (EL - V) + exp_c - w + I_tot) / C_pF * dt_ref
        dw = (a * (V - EL) - w) / tauw * dt_ref
        V = V + dV
        w = w + dw
        V_hist[t] = V
    return V_hist


def test_subthreshold_first_order_convergence_vs_continuous_zero_delay_reference():
    """lag_steps=1 converges at O(dt) (halving ratio ~ 2) to fine zero-delay ODE reference."""
    t_total_ms = 10.0
    t_onset_ms = 1.0
    dt_ref = 0.003125
    w0 = 1.5
    c_gain = 1.2
    tau_ms = 2.0

    V_ref = _continuous_zero_delay_reference(dt_ref, t_total_ms, t_onset_ms, w0, c_gain, tau_ms)

    errors_linf = []
    dts = (0.1, 0.05, 0.025)
    for dt_ms in dts:
        n_steps = int(round(t_total_ms / dt_ms))
        delay_steps = int(round(t_onset_ms / dt_ms))
        stride = int(round(dt_ms / dt_ref))
        # Cell 2 spikes once at t=0 and drives subthreshold Cell 0 at t_onset_ms
        params3 = make_adex_params(["E", "E", "E"])
        R3 = np.zeros((1, 3, 1), dtype=np.float32)
        R3[0, 0, 0] = 1.0
        C3 = np.zeros((3, 1), dtype=np.float32)
        C3[1, 0] = c_gain
        I3 = np.zeros((n_steps, 3), dtype=np.float32)
        I3[0, 2] = 6000.0 / dt_ms
        res = simulate_adex(
            params3,
            n_steps=n_steps,
            dt_ms=dt_ms,
            edge_pre=np.array([2], np.int32),
            edge_post=np.array([0], np.int32),
            edge_weight_nS=np.array([w0], np.float32),
            edge_receptor=np.array([0], np.int32),
            edge_delay_steps=np.array([delay_steps], np.int32),
            receptor_reversal_mV=(0.0,),
            receptor_tau_ms=(tau_ms,),
            decay="exp",
            I_ext_pA=I3,
            record_v=True,
            source_feedback={"R": R3, "C": C3, "lag_steps": 1},
        )
        assert bool(res["spikes"][0, 2]) and not np.any(np.asarray(res["spikes"])[1:, 2])
        assert not np.any(np.asarray(res["spikes"])[:, :2]), "cells 0 and 1 must stay subthreshold"
        V_num_cell1 = np.asarray(res["V_mV"])[:, 1]
        # Sample V_ref at matching physical times (step k of coarse grid aligns with (k+1)*stride - 1 of fine grid)
        V_ref_sub = V_ref[stride - 1 :: stride, 1]
        assert V_num_cell1.shape == V_ref_sub.shape
        linf = float(np.max(np.abs(V_num_cell1 - V_ref_sub)))
        errors_linf.append(linf)

    # First-order O(dt) convergence: L_inf shrinks ~2x on each dt halving, and final error < 0.02 mV
    assert errors_linf[1] < errors_linf[0]
    assert errors_linf[2] < errors_linf[1]
    ratio_1 = errors_linf[0] / errors_linf[1]
    ratio_2 = errors_linf[1] / errors_linf[2]
    assert 1.6 <= ratio_1 <= 2.4, f"unexpected O(dt) ratio_1={ratio_1}, errors={errors_linf}"
    assert 1.6 <= ratio_2 <= 2.4, f"unexpected O(dt) ratio_2={ratio_2}, errors={errors_linf}"
    assert errors_linf[2] < 0.02, f"L_inf at dt=0.025 too large: {errors_linf}"


# --- 6. Traced C inside jax.jit (single compilation, dynamic C effect) ---


def test_traced_c_inside_jax_jit_no_recompilation():
    params, kw = _base_network_args(n_steps=40, ext_mode="none")
    params = make_adex_params(["E", "PV", "E", "SOM"], overrides={"E": {"Tref_ms": 0.5}, "PV": {"Tref_ms": 0.5}})
    N = int(params.C_pF.shape[0])
    n_r = len(kw["receptor_tau_ms"])
    M = 2
    R_mat = np.zeros((M, N, n_r), dtype=np.float32)
    R_mat[0, 1, 0] = 1.0
    R_mat[1, 2, 0] = 1.0

    traces = []  # one entry per trace; ``_cache_size()`` drops to 0 when other tests fill the shared cache

    @jax.jit
    def run_with_c(C_arr):
        traces.append(C_arr.shape)
        res = simulate_adex(params, **kw, source_feedback={"R": R_mat, "C": C_arr, "lag_steps": 1})
        return res["V_mV"], res["q"], res["spikes"]

    C_zero = jnp.zeros((N, M), dtype=jnp.float32)
    C_nonzero = jnp.array(
        [[0.2, 1.5], [1.5, -0.8], [-1.0, 0.3], [-0.5, 1.2]],
        dtype=jnp.float32,
    )

    V_z, q_z, spk_z = run_with_c(C_zero)
    V_nz, q_nz, _ = run_with_c(C_nonzero)
    assert len(traces) == 1  # single compile!

    # Zero traced C numerical parity vs absent mode
    absent = simulate_adex(params, **kw)
    np.testing.assert_allclose(np.asarray(V_z), np.asarray(absent["V_mV"]), rtol=1e-6, atol=1e-5)
    np.testing.assert_array_equal(np.asarray(spk_z), np.asarray(absent["spikes"]))
    # Nonzero C shifts V_mV and q
    assert float(np.max(np.abs(np.asarray(V_nz) - np.asarray(V_z)))) > 0.1
    assert float(np.max(np.abs(np.asarray(q_nz) - np.asarray(q_z)))) > 0.1


# --- 7. Model-level Simulation parity & exhaustive refusals ---


@pytest.mark.parametrize("mode", ["record_only", "closed_loop", "replay"])
def test_model_level_simulation_parity_and_signals_get(mode):
    model = jtfne.construct(_model_cfg())
    n_steps = 40
    dt_ms = 0.1
    N = int(model.params["emitter"].C_pF.shape[0])
    n_r = len(model.static["adex"]["receptor_tau_ms"])
    M = 2
    drive = {"n_sources": 8, "rate_hz": 120.0, "weight_nS": 3.0, "mechanism": "ampa",
             "target_cell_types": ["E"], "delay_ms": 0.2, "seed": 5}
    rng = np.random.default_rng(9)
    R_mat = rng.normal(scale=0.3, size=(M, N, n_r)).astype(np.float32)
    C_mat = rng.normal(scale=0.2, size=(N, M)).astype(np.float32)
    q_rep = rng.normal(scale=5.0, size=(n_steps, M)).astype(np.float32)

    if mode == "record_only":
        sf = {"R": R_mat}
    elif mode == "closed_loop":
        sf = {"R": R_mat, "C": C_mat, "lag_steps": 2}
    else:
        sf = {"C": C_mat, "q_replay": q_rep, "lag_steps": 2}

    sim = Simulation(duration_ms=n_steps * dt_ms, dt_ms=dt_ms, poisson_drive=drive, source_feedback=sf)
    sig = model.simulate(sim)

    from jaxfne._construct_adex import adex_external_drive_kwargs

    kw = adex_kernel_args(model, dt_ms, dtype="float32")
    dkw = adex_external_drive_kwargs(model, sim)
    kres = simulate_adex(**kw, **dkw, n_steps=n_steps, dt_ms=dt_ms, record_v=True, source_feedback=sf)

    np.testing.assert_array_equal(np.asarray(sig.spikes), np.asarray(kres["spikes"]))
    np.testing.assert_array_equal(np.asarray(sig.V_m), np.asarray(kres["V_mV"]))
    np.testing.assert_array_equal(np.asarray(sig.q), np.asarray(kres["q"]))
    assert sig.metadata["source_feedback"] == {
        "mode": mode,
        "m_sources": M,
        "lag_steps": 1 if mode == "record_only" else 2,
    }
    np.testing.assert_array_equal(np.asarray(sig.get("q")), np.asarray(sig.q))
    assert isinstance(sig.get("q", as_numpy=True), np.ndarray)
    with pytest.raises(ValueError, match="no declared neuron axis"):
        sig.get("q", cell_type="E")


def test_model_level_with_delay0_and_brian2_euler():
    model = jtfne.construct(_model_cfg(with_zero=True))
    n_steps = 40
    dt_ms = 0.1
    N = int(model.params["emitter"].C_pF.shape[0])
    n_r = len(model.static["adex"]["receptor_tau_ms"])
    drive = {"n_sources": 8, "rate_hz": 120.0, "weight_nS": 3.0, "mechanism": "ampa",
             "target_cell_types": ["E"], "delay_ms": 0.2, "seed": 5}
    rng = np.random.default_rng(17)
    R_mat = rng.normal(scale=0.3, size=(2, N, n_r)).astype(np.float32)
    C_mat = rng.normal(scale=0.2, size=(N, 2)).astype(np.float32)
    sim = Simulation(duration_ms=n_steps * dt_ms, dt_ms=dt_ms, poisson_drive=drive,
                     source_feedback={"R": R_mat, "C": C_mat, "lag_steps": 1})
    sig = model.simulate(sim)
    assert sig.q is not None and sig.q.shape == (n_steps, 2)
    assert np.all(np.isfinite(np.asarray(sig.q)))

    params, kw = _base_network_args(n_steps=25, ext_mode="delayed")
    kw["step_order"] = "brian2"
    kw["decay"] = "euler"
    R_k = np.ones((1, int(params.C_pF.shape[0]), len(kw["receptor_tau_ms"])), dtype=np.float32)
    absent = simulate_adex(params, **kw)
    rec = simulate_adex(params, **kw, source_feedback={"R": R_k})
    q = rec.pop("q")
    _assert_bitwise_result_equal(absent, rec)
    assert q.shape == (25, 1) and np.all(np.isfinite(np.asarray(q)))


def test_kernel_validation_refusals():
    params, kw = _base_network_args(n_steps=10, ext_mode="none")
    N = int(params.C_pF.shape[0])
    n_r = len(kw["receptor_tau_ms"])
    R_ok = np.ones((2, N, n_r), dtype=np.float32)
    C_ok = np.ones((N, 2), dtype=np.float32)
    q_ok = np.ones((10, 2), dtype=np.float32)

    bad_specs = [
        "not_a_mapping",
        [],
        {},
        {"R": R_ok, "unknown": 1},
        {"C": C_ok},  # C alone
        {"q_replay": q_ok},  # q_replay alone
        {"R": R_ok, "q_replay": q_ok},  # R + q_replay
        {"R": R_ok, "C": C_ok, "q_replay": q_ok},  # all three
        {"R": None},
        {"lag_steps": 1},
        {"R": R_ok, "lag_steps": 0},
        {"R": R_ok, "lag_steps": -2},
        {"R": R_ok, "lag_steps": True},
        {"R": R_ok, "lag_steps": False},
        {"R": R_ok, "lag_steps": 1.5},
        {"R": R_ok, "lag_steps": None},
        {"R": np.ones((N, n_r), dtype=np.float32)},  # 2D R
        {"R": np.ones((0, N, n_r), dtype=np.float32)},  # M=0
        {"R": np.ones((2, N + 1, n_r), dtype=np.float32)},  # wrong N
        {"R": np.ones((2, N, n_r + 1), dtype=np.float32)},  # wrong n_r
        {"R": np.ones((2, N, n_r), dtype=bool)},  # bool R
        {"R": np.full((2, N, n_r), np.nan, dtype=np.float32)},  # NaN R
        {"R": np.full((2, N, n_r), np.inf, dtype=np.float32)},  # Inf R
        {"R": R_ok, "C": np.ones((N,), dtype=np.float32)},  # 1D C
        {"R": R_ok, "C": np.ones((N + 1, 2), dtype=np.float32)},  # wrong C N
        {"R": R_ok, "C": np.ones((N, 3), dtype=np.float32)},  # C M != R M
        {"R": R_ok, "C": np.ones((N, 2), dtype=bool)},  # bool C
        {"R": R_ok, "C": np.full((N, 2), np.nan, dtype=np.float32)},  # NaN C
        {"C": C_ok, "q_replay": np.ones((9, 2), dtype=np.float32)},  # wrong n_steps
        {"C": C_ok, "q_replay": np.ones((10, 3), dtype=np.float32)},  # wrong M
        {"C": C_ok, "q_replay": np.ones((10, 2), dtype=bool)},  # bool q_replay
        {"C": C_ok, "q_replay": np.full((10, 2), -np.inf, dtype=np.float32)},  # -Inf q_replay
    ]
    for spec in bad_specs:
        with pytest.raises(ValueError):
            simulate_adex(params, **kw, source_feedback=spec)


@pytest.mark.parametrize("name", ["R", "C", "q_replay"])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_complex_arrays_are_refused_by_dtype(name, dtype):
    params, kw = _base_network_args(n_steps=10, ext_mode="none")
    N = int(params.C_pF.shape[0])
    n_r = len(kw["receptor_tau_ms"])
    good = {"R": np.ones((2, N, n_r), np.float32), "C": np.ones((N, 2), np.float32),
            "q_replay": np.ones((10, 2), np.float32)}
    spec = {"closed_loop": {"R": good["R"], "C": good["C"]},
            "replay": {"C": good["C"], "q_replay": good["q_replay"]}}[
        "replay" if name == "q_replay" else "closed_loop"]
    spec[name] = good[name].astype(dtype) * (1 + 0.5j)
    with pytest.raises(ValueError, match=rf"source_feedback\['{name}'\].*complex"):
        simulate_adex(params, **kw, source_feedback=spec)


def test_complex_traced_array_is_refused_by_dtype():
    params, kw = _base_network_args(n_steps=10, ext_mode="none")
    N = int(params.C_pF.shape[0])
    n_r = len(kw["receptor_tau_ms"])
    R = np.ones((2, N, n_r), np.float32)

    @jax.jit
    def run(c):
        return simulate_adex(params, **kw, source_feedback={"R": R, "C": c})["q"]

    with pytest.raises(ValueError, match=r"source_feedback\['C'\].*complex"):
        run(jnp.ones((N, 2), jnp.complex64))
    assert np.all(np.isfinite(np.asarray(run(jnp.ones((N, 2), jnp.float32)))))


def _jax_float16(x):
    return jnp.asarray(x, jnp.float16)


@pytest.mark.parametrize("name", ["R", "C", "q_replay"])
@pytest.mark.parametrize("form", [np.array, jnp.asarray, np.ndarray.tolist, np.float16, _jax_float16])
def test_fixed_arrays_are_checked_inside_jit_as_outside(form, name):
    params, kw = _base_network_args(n_steps=12)
    arrays = {"R": np.full((1, 4, 2), 1e-3), "C": np.full((4, 1), 0.5), "q_replay": np.ones((12, 1))}
    keys = {"R": ("R",), "C": ("R", "C"), "q_replay": ("C", "q_replay")}[name]
    good = {k: form(arrays[k]) for k in keys}
    arrays[name][0] = np.nan
    bad = {**good, name: form(arrays[name])}

    def run(feedback, s):
        return s * simulate_adex(params, **kw, source_feedback=feedback)["V_mV"]

    np.testing.assert_allclose(
        np.asarray(jax.jit(lambda s: run(good, s))(1.0)), np.asarray(run(good, 1.0)),
        rtol=0 if jax.default_backend() == "cpu" else 1e-6)
    with pytest.raises(ValueError, match=f"{name}.*finite"):
        run(bad, 1.0)
    with pytest.raises(ValueError, match=f"{name}.*finite"):
        jax.jit(lambda s: run(bad, s))(1.0)


def test_record_only_refuses_an_explicit_lag_other_than_the_default():
    params, kw = _base_network_args(n_steps=10, ext_mode="none")
    N = int(params.C_pF.shape[0])
    n_r = len(kw["receptor_tau_ms"])
    R = np.ones((2, N, n_r), np.float32)
    with pytest.raises(ValueError, match=r"lag_steps.*record_only"):
        simulate_adex(params, **kw, source_feedback={"R": R, "lag_steps": 3})
    a = simulate_adex(params, **kw, source_feedback={"R": R})
    b = simulate_adex(params, **kw, source_feedback={"R": R, "lag_steps": 1})
    np.testing.assert_array_equal(np.asarray(a["q"]), np.asarray(b["q"]))
    # a closed loop and a replay keep their lag
    C = np.ones((N, 2), np.float32)
    simulate_adex(params, **kw, source_feedback={"R": R, "C": C, "lag_steps": 3})


def test_hdp_registered_and_batch_and_non_adex_families_refuse_source_feedback():
    # 1. simulate_adex_hdp_registered refuses source_feedback
    model = jtfne.construct(_model_cfg())
    kw = adex_kernel_args(model, 0.1)
    N = int(model.params["emitter"].C_pF.shape[0])
    n_r = len(kw["receptor_tau_ms"])
    R_ok = np.ones((1, N, n_r), dtype=np.float32)
    hdp_kw = {k: kw[k] for k in (
        "edge_pre", "edge_post", "edge_weight_nS", "edge_receptor",
        "edge_delay_steps", "receptor_reversal_mV", "receptor_tau_ms",
        "decay", "step_order",
    )}
    with pytest.raises(ValueError, match="source_feedback"):
        simulate_adex_hdp_registered(
            kw["params"], **hdp_kw, n_steps=10, dt_ms=0.1,
            hdp_rule="signed_linear", source_feedback={"R": R_ok},
        )

    # 2. simulate_adex_seed_batch refuses source_feedback
    sim_adex_sf = Simulation(duration_ms=2.0, dt_ms=0.1, source_feedback={"R": R_ok})
    with pytest.raises(ValueError, match="source_feedback"):
        simulate_adex_seed_batch(model, sim_adex_sf, [0, 1])

    # 3. izhikevich simulate and simulate_batch refuse source_feedback
    izh = jtfne.construct(
        jtfne.configuration()
        .network(name="V1", kind="cortical_column", n=6, cell_types={"E": 0.8, "PV": 0.1, "SST": 0.1})
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann", gauge="mean_zero")
        .probe(name="laminar_probe", modes=["spikes", "V_m", "CSD", "LFP"])
    )
    sim_izh = Simulation(duration_ms=5.0, dt_ms=0.1, source_feedback={"R": np.ones((1, 6, 1), dtype=np.float32)})
    with pytest.raises(ValueError, match="izhikevich"):
        izh.simulate(sim_izh)
    with pytest.raises(ValueError, match="source_feedback"):
        izh.simulate_batch(sim_izh, n_seeds=2)

    # 4. hh refuses source_feedback
    hh = jtfne.construct(
        jtfne.configuration()
        .network(n=4, cell_types={"E": 0.5, "Ig": 0.25, "Il": 0.25})
        .emitter(family="hh")
        .mechanisms(name="ampa", kind="receptor",
                    params={"tau_ms": 2.0, "reversal_mV": 0.0, "tau_r_ms": 0.2,
                            "slope_mV": 5.0, "v_th_mV": -20.0, "s0": 0.1})
        .connections(name="e_all", source={"cell_type": "E"}, target={},
                     probability=None, weight=2.5, mechanism="ampa", sign="excitatory")
        .connectivity(edge_seed=0)
    )
    with pytest.raises(ValueError, match="hh"):
        hh.simulate(Simulation(duration_ms=5.0, dt_ms=0.1, source_feedback={"R": np.ones((1, 4, 1), dtype=np.float32)}))

    # 5. homeostatic_ei refuses source_feedback
    hei = jtfne.construct(
        jtfne.configuration().network(n=4).emitter(family="homeostatic_ei").field().probe(name="p")
    )
    with pytest.raises(ValueError, match="homeostatic_ei"):
        hei.simulate(Simulation(duration_ms=5.0, dt_ms=0.5, source_feedback={"R": np.ones((1, 4, 1), dtype=np.float32)}))

    # 6. lif and simulate_lif_seed_batch refuse source_feedback
    lif_tensor = NeuronalTensor(
        name="lif-sf-refuse",
        areas=[Area(
            name="V1",
            layers=[Layer(name="L4", n_neurons=4, neuron_types=[NeuronType.make("E"), NeuronType.make("PV")])],
            inter_connections=[InterConnection(
                source_layer="L4", source_neuron_type="E",
                target_layer="L4", target_neuron_type="E",
                mechanism="AMPA", static=StaticParams(dT_ms=5.0), delay_ms=1.0,
            )],
        )],
    )
    lif = jtfne.construct(lif_tensor, RuntimeConfiguration(seed=0, duration_ms=5.0, dt_ms=0.5, emitter="lif"))
    sim_lif = Simulation(duration_ms=5.0, dt_ms=0.5, source_feedback={"R": np.ones((1, 4, 1), dtype=np.float32)})
    with pytest.raises(ValueError, match="lif"):
        lif.simulate(sim_lif)
    with pytest.raises(ValueError, match="lif"):
        simulate_lif_seed_batch(lif, sim_lif, [0, 1])

    # 7. rate refuses source_feedback
    rate_tensor = NeuronalTensor(
        name="rate-sf-refuse",
        areas=[Area(
            name="V1",
            layers=[Layer(name="L4", n_neurons=4, neuron_types=[
                NeuronType.make("E", fraction=0.5, emitter="rate"),
                NeuronType.make("I", fraction=0.5, emitter="rate"),
            ])],
            inter_connections=[InterConnection(
                source_layer="L4", source_neuron_type="E",
                target_layer="L4", target_neuron_type="I",
                mechanism="AMPA", static=StaticParams(dT_ms=2.0), delay_ms=1.0,
            )],
        )],
    )
    rate = jtfne.construct(rate_tensor, RuntimeConfiguration(seed=0, duration_ms=5.0, dt_ms=0.5, emitter="rate"))
    with pytest.raises(ValueError, match="rate"):
        rate.simulate(Simulation(duration_ms=5.0, dt_ms=0.5, source_feedback={"R": np.ones((1, 4, 1), dtype=np.float32)}))
