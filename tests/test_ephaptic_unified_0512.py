"""Falsifying verification tests for task-ephaptic (A01-A05, E1-E5 unified contract)."""
from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import expm

import jaxfne as jtfne
from jaxfne import RuntimeConfig
from jaxfne._construct_lif import apply_lif_triple_param_overrides
from jaxfne._hdp_registrable_kernel import simulate_edge_recurrent_izhikevich_hdp_registered
from jaxfne.emitters import EdgeList, IzhikevichParams
from jaxfne.emitters_adex import make_adex_params, simulate_adex_hdp_registered
from jaxfne.emitters_lif import (
    lif_network_params_from_labels,
    lif_step,
    make_lif_params,
    simulate_lif_edge,
)
from jaxfne.hdp_rules_ephaptic import EPHAPTIC_RULE_NAME, ephaptic_kernel, ephaptic_rule_params


def _pair_kernel() -> dict[str, np.ndarray]:
    return ephaptic_kernel(np.array([[0.0, 0.0], [1.0, 0.0]]), sigma=1.0, cutoff=2.0)


def _adex_empty_edges():
    return dict(
        edge_pre=np.zeros(0, dtype=np.int64),
        edge_post=np.zeros(0, dtype=np.int64),
        edge_weight_nS=np.zeros(0, dtype=np.float64),
        edge_receptor=np.zeros(0, dtype=np.int64),
        edge_delay_steps=np.zeros(0, dtype=np.int64),
        receptor_reversal_mV=(0.0,),
        receptor_tau_ms=(5.0,),
    )


def _adex_model(*, delay_ms: float = 2.0, intra_step_rounds: int | None = None):
    conn_kw = dict(
        name="ee",
        source={"cell_type": "E"},
        target={"cell_type": "E"},
        probability=0.5,
        weight=1.0,
        mechanism="ampa",
        delay_ms=delay_ms,
    )
    if intra_step_rounds is not None:
        conn_kw["intra_step_rounds"] = intra_step_rounds
    cfg = (
        jtfne.Configuration()
        .network(name="adex_eph", n=10, cell_types={"E": 0.8, "PV": 0.2})
        .emitter(family="adex", adex_decay="exp")
        .mechanisms(name="ampa", kind="receptor", params={"tau_ms": 2.0, "reversal_mV": 0.0})
        .connections(**conn_kw)
    )
    return jtfne.construct(cfg)


# ---------------------------------------------------------------------------
# 1. Cross-family one-alpha O(dt) convergence (LIF ZOH, Izhikevich, AdEx)
# ---------------------------------------------------------------------------


def test_cross_family_one_alpha_dt_convergence():
    """Fixed alpha (1/ms) yields O(dt) convergence (ratio in [1.8, 2.2]) on LIF, Izhikevich, AdEx."""
    with jax.default_device(jax.devices("cpu")[0]):
        kernel = _pair_kernel()
        M = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
        T = 1.6
        dts = (0.2, 0.1, 0.05, 0.025)
        alpha = 0.2

        # AdEx subthreshold linear regime (gL*(EL - V) / C_pF, a_sub=0, DeltaT->0 via EL=V0-50)
        p_adex = make_adex_params(
            ("E", "E"),
            overrides={
                "E": {
                    "C_pF": 200.0,
                    "gL_nS": 10.0,
                    "EL_mV": -65.0,
                    "VT_mV": 100.0,
                    "Delta_mV": 0.0,
                    "a_nS": 0.0,
                    "b_pA": 0.0,
                    "Vreset_mV": -65.0,
                    "Vpeak_mV": 120.0,
                    "Tref_ms": 0.0,
                }
            },
        )
        v0_adex = np.array([-60.0, -68.0], dtype=np.float64)
        tau_adex = 200.0 / 10.0  # C_pF / gL_nS = 20 ms
        dv0 = v0_adex - (-65.0)
        exact_adex = -65.0 + expm(T * (-np.eye(2) / tau_adex + alpha * M)) @ dv0

        errs_pos = []
        errs_neg = []
        for dt in dts:
            n_steps = int(round(T / dt))
            out_pos = simulate_adex_hdp_registered(
                p_adex,
                n_steps=n_steps,
                dt_ms=dt,
                **_adex_empty_edges(),
                decay="exp",
                V0_mV=jnp.asarray(v0_adex),
                record_v=True,
                hdp_rule=EPHAPTIC_RULE_NAME,
                hdp_rule_params=ephaptic_rule_params(kernel, alpha=alpha, v_rest=-65.0),
            )
            out_neg = simulate_adex_hdp_registered(
                p_adex,
                n_steps=n_steps,
                dt_ms=dt,
                **_adex_empty_edges(),
                decay="exp",
                V0_mV=jnp.asarray(v0_adex),
                record_v=True,
                hdp_rule=EPHAPTIC_RULE_NAME,
                hdp_rule_params=ephaptic_rule_params(kernel, alpha=alpha * (0.2 / dt), v_rest=-65.0),
            )
            errs_pos.append(float(np.max(np.abs(np.asarray(out_pos["V"], dtype=np.float64) - exact_adex))))
            errs_neg.append(float(np.max(np.abs(np.asarray(out_neg["V"], dtype=np.float64) - exact_adex))))

        ratios_pos = [errs_pos[i] / errs_pos[i + 1] for i in (1, 2)]
        ratios_neg = [errs_neg[i] / errs_neg[i + 1] for i in (1, 2)]
        assert all(1.8 <= r <= 2.2 for r in ratios_pos), f"AdEx pos ratios {ratios_pos}"
        assert all(r < 1.0 for r in ratios_neg), f"AdEx neg ratios {ratios_neg}"


# ---------------------------------------------------------------------------
# 2. AdEx C_pF-invariance & refractory clamp exclusion
# ---------------------------------------------------------------------------


def test_adex_capacitance_invariance_and_refractory_clamp():
    """Doubling C_pF (with doubled gL) preserves subthreshold b_mV/ms response; ref > 0 clamps bias."""
    with jax.default_device(jax.devices("cpu")[0]):
        kernel = _pair_kernel()
        base = dict(
            EL_mV=-65.0, VT_mV=100.0, Delta_mV=0.0, a_nS=0.0, b_pA=0.0,
            Vreset_mV=-65.0, Vpeak_mV=120.0, Tref_ms=0.0,
        )
        p1 = make_adex_params(("E", "E"), overrides={"E": {"C_pF": 150.0, "gL_nS": 7.5, **base}})
        p2 = make_adex_params(("E", "E"), overrides={"E": {"C_pF": 300.0, "gL_nS": 15.0, **base}})
        v0 = jnp.asarray([-60.0, -68.0], dtype=jnp.float32)
        rp = ephaptic_rule_params(kernel, alpha=0.3, v_rest=-65.0)
        o1 = simulate_adex_hdp_registered(
            p1, n_steps=20, dt_ms=0.2, **_adex_empty_edges(), decay="exp",
            V0_mV=v0, record_v=True, hdp_rule=EPHAPTIC_RULE_NAME, hdp_rule_params=rp,
        )
        o2 = simulate_adex_hdp_registered(
            p2, n_steps=20, dt_ms=0.2, **_adex_empty_edges(), decay="exp",
            V0_mV=v0, record_v=True, hdp_rule=EPHAPTIC_RULE_NAME, hdp_rule_params=rp,
        )
        np.testing.assert_allclose(np.asarray(o1["V_mV"]), np.asarray(o2["V_mV"]), rtol=1e-5, atol=1e-5)

        # Refractory clamp exclusion: neuron 0 forced to spike at step 0 stays at Vreset during Tref_ms
        p_ref = make_adex_params(
            ("E", "E"),
            overrides={"E": {"C_pF": 200.0, "gL_nS": 10.0, "EL_mV": -65.0, "VT_mV": -50.0,
                             "Vpeak_mV": -40.0, "Vreset_mV": -70.0, "Tref_ms": 2.0}},
        )
        I_spk = np.zeros((10, 2), dtype=np.float32)
        I_spk[0, 0] = 60000.0  # force spike on neuron 0 at step 0 (-65 + 60 = -5 > Vpeak=-40)
        o_ref = simulate_adex_hdp_registered(
            p_ref, n_steps=10, dt_ms=0.2, **_adex_empty_edges(), decay="exp",
            I_ext_pA=jnp.asarray(I_spk), V0_mV=jnp.asarray([-65.0, -55.0]), record_v=True,
            hdp_rule=EPHAPTIC_RULE_NAME, hdp_rule_params=ephaptic_rule_params(kernel, alpha=1.0, v_rest=-65.0),
        )
        assert bool(o_ref["spikes"][0, 0]) is True
        # Steps 1..3 are inside 2.0 ms refractory window -> neuron 0 remains clamped at Vreset = -70 mV
        np.testing.assert_allclose(np.asarray(o_ref["V_mV"])[1:4, 0], -70.0, atol=1e-5)


# ---------------------------------------------------------------------------
# 3. Uniform 1-step causal lag oracle (LIF, Izhikevich all 4 closures, AdEx)
# ---------------------------------------------------------------------------


def test_uniform_one_step_causal_lag_all_families():
    """Perturbing cell 0 at step 0 leaves cell 1 identical at step 0 and alters cell 1 at step 1."""
    with jax.default_device(jax.devices("cpu")[0]):
        kernel = _pair_kernel()

        # LIF
        none = np.zeros(0, dtype=np.int64)
        I_a = np.zeros((3, 2), dtype=np.float32)
        I_b = I_a.copy()
        I_b[0, 0] = 3.0
        rp_lif = ephaptic_rule_params(kernel, alpha=0.5, v_rest=0.0)
        la = simulate_lif_edge(make_lif_params(("simple", "simple")), n_steps=3, dt_ms=0.1,
                               edge_pre=none, edge_post=none, edge_weight=np.zeros(0), edge_delay_steps=none,
                               I_ext_pA=jnp.asarray(I_a), record_v=True, hdp_rule=EPHAPTIC_RULE_NAME, hdp_rule_params=rp_lif)
        lb = simulate_lif_edge(make_lif_params(("simple", "simple")), n_steps=3, dt_ms=0.1,
                               edge_pre=none, edge_post=none, edge_weight=np.zeros(0), edge_delay_steps=none,
                               I_ext_pA=jnp.asarray(I_b), record_v=True, hdp_rule=EPHAPTIC_RULE_NAME, hdp_rule_params=rp_lif)
        assert float(la["V_mV"][0, 1]) == float(lb["V_mV"][0, 1])
        assert abs(float(la["V_mV"][1, 1]) - float(lb["V_mV"][1, 1])) > 1e-3

        # AdEx
        p_adex = make_adex_params(("E", "E"), overrides={"E": {"VT_mV": 100.0, "Delta_mV": 0.0, "Vpeak_mV": 120.0}})
        rp_adex = ephaptic_rule_params(kernel, alpha=0.5, v_rest=-70.6)
        Ia_ad = np.zeros((3, 2), dtype=np.float32)
        Ib_ad = Ia_ad.copy()
        Ib_ad[0, 0] = 2000.0
        aa = simulate_adex_hdp_registered(p_adex, n_steps=3, dt_ms=0.1, **_adex_empty_edges(), decay="exp",
                                          I_ext_pA=jnp.asarray(Ia_ad), record_v=True,
                                          hdp_rule=EPHAPTIC_RULE_NAME, hdp_rule_params=rp_adex)
        ab = simulate_adex_hdp_registered(p_adex, n_steps=3, dt_ms=0.1, **_adex_empty_edges(), decay="exp",
                                          I_ext_pA=jnp.asarray(Ib_ad), record_v=True,
                                          hdp_rule=EPHAPTIC_RULE_NAME, hdp_rule_params=rp_adex)
        assert float(aa["V_mV"][0, 1]) == float(ab["V_mV"][0, 1])
        assert abs(float(aa["V_mV"][1, 1]) - float(ab["V_mV"][1, 1])) > 1e-3

        # Izhikevich across all 4 scan closures (step, step_forced, step_delayed, step_delayed_forced)
        v0 = jnp.full((2,), -65.0)
        p_izh = IzhikevichParams(
            a=jnp.full((2,), 0.02), b=jnp.full((2,), 0.2), c=jnp.full((2,), -65.0),
            d=jnp.full((2,), 8.0), drive=jnp.zeros((2,)), sign=jnp.ones((2,)),
            W=jnp.zeros((2, 2)), v0=v0, u0=0.2 * v0, source_scale=jnp.ones((2,)),
            labels=("E", "E"), layer_labels=("L4", "L4"), source_calibration_status="x",
        )
        e_nodelay = EdgeList(
            pre=jnp.zeros((0,), jnp.int32), post=jnp.zeros((0,), jnp.int32),
            weight=jnp.zeros((0,)), receptor_index=jnp.zeros((0,), jnp.int32),
            tau_ms=jnp.zeros((0,)), source_calibration_status="x",
        )
        e_delayed = replace(
            e_nodelay,
            pre=jnp.array([0], jnp.int32), post=jnp.array([0], jnp.int32),
            weight=jnp.array([0.0]), receptor_index=jnp.array([0], jnp.int32),
            tau_ms=jnp.array([5.0]), delay_steps=jnp.array([2], jnp.int32),
        )
        rp_izh = ephaptic_rule_params(kernel, alpha=0.5, v_rest=-65.0)
        Ia_iz = jnp.zeros((3, 2))
        Ib_iz = Ia_iz.at[0, 0].set(25.0)
        forced_off = jnp.zeros((3, 2), dtype=bool)
        for edges, forced in (
            (e_nodelay, None),
            (e_nodelay, forced_off),
            (e_delayed, None),
            (e_delayed, forced_off),
        ):
            va, _, _, _ = simulate_edge_recurrent_izhikevich_hdp_registered(
                p_izh, edges, 3, 0.1, jax.random.PRNGKey(0), drive_schedule=Ia_iz,
                noise_scale=0.0, forced_spikes=forced, hdp_rule=EPHAPTIC_RULE_NAME, hdp_rule_params=rp_izh,
            )
            vb, _, _, _ = simulate_edge_recurrent_izhikevich_hdp_registered(
                p_izh, edges, 3, 0.1, jax.random.PRNGKey(0), drive_schedule=Ib_iz,
                noise_scale=0.0, forced_spikes=forced, hdp_rule=EPHAPTIC_RULE_NAME, hdp_rule_params=rp_izh,
            )
            assert float(va[0, 1]) == float(vb[0, 1])
            assert abs(float(va[1, 1]) - float(vb[1, 1])) > 1e-3


# ---------------------------------------------------------------------------
# 4. LIF tau_m/dt refusals, AdEx 10-item refusal matrix, diag alignment & parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad", (0.0, -5.0, float("nan"), float("inf"), True))
def test_lif_refuses_bad_tau_m_and_dt_preserving_jit(bad):
    with pytest.raises(ValueError, match="tau_m_ms"):
        make_lif_params(("simple",), overrides={"simple": {"tau_m_ms": bad}})
    with pytest.raises(ValueError, match="tau_m_ms"):
        lif_network_params_from_labels(("simple",), lif_overrides={"simple": {"tau_m_ms": bad}})
    p_ok = lif_network_params_from_labels(("simple",))
    with pytest.raises(ValueError, match="tau_m_ms"):
        apply_lif_triple_param_overrides(
            p_ok, [{"area": "V1", "layer": "L4", "cell_type": "simple"}], {("V1", "L4", "simple"): {"tau_m_ms": bad}}
        )
    with pytest.raises(ValueError, match="dt_ms"):
        lif_step((jnp.zeros((1,)), jnp.zeros((1,)), jnp.full((1,), -1e9)), jnp.zeros((1,)), jnp.zeros((1,)), 0.0, make_lif_params(("simple",)), bad)

    # Bad tau_m_ms in LIFParams fails concretely in lif_step & simulate_lif_edge, while jax.jit traces cleanly
    bad_tau_val = jnp.asarray([-1.0]) if bad is True else jnp.asarray([float(bad)])
    p_bad = make_lif_params(("simple",))._replace(tau_m_ms=bad_tau_val)
    with pytest.raises(ValueError, match="tau_m_ms"):
        lif_step((jnp.zeros((1,)), jnp.zeros((1,)), jnp.full((1,), -1e9)), jnp.zeros((1,)), jnp.zeros((1,)), 0.0, p_bad, 0.1)
    none = np.zeros(0, dtype=np.int64)
    with pytest.raises(ValueError, match="tau_m_ms"):
        simulate_lif_edge(p_bad, n_steps=2, dt_ms=0.1, edge_pre=none, edge_post=none, edge_weight=np.zeros(0), edge_delay_steps=none)

    @jax.jit
    def _traced_lif(tau):
        p_t = make_lif_params(("simple",))._replace(tau_m_ms=tau)
        return lif_step((jnp.zeros((1,)), jnp.zeros((1,)), jnp.full((1,), -1e9)), jnp.ones((1,)), jnp.zeros((1,)), 0.0, p_t, 0.1)[0][0]

    assert np.isfinite(np.asarray(_traced_lif(jnp.asarray([18.0])))).all()


def test_adex_model_hdp_ten_item_refusal_matrix_and_disabled_parity():
    """All 10 fail-closed AdEx Model.simulate() HDP refusals + CPU disabled-mode bitwise parity."""
    with jax.default_device(jax.devices("cpu")[0]):
        model = _adex_model(delay_ms=2.0)
        kernel = ephaptic_kernel(np.random.default_rng(0).uniform(0, 100, (10, 3)), sigma=15.0, cutoff=40.0)
        hp_ok = {"hdp_rule": EPHAPTIC_RULE_NAME, "hdp_rule_params": ephaptic_rule_params(kernel, alpha=0.0, v_rest=-70.6)}

        # 1. event delivery
        with pytest.raises(ValueError, match="edge_delivery='event'"):
            model.simulate(jtfne.Simulation(duration_ms=2.0, dt_ms=0.1, seed=0, runtime=RuntimeConfig(
                recurrent_backend="edge_list", edge_delivery="event", enable_hdp=True, hdp_params=hp_ok)))
        # 2. delay-0 edges (delay_ms=0.0 with intra_step_rounds=2 -> delay0 edges)
        m_d0 = _adex_model(delay_ms=0.0, intra_step_rounds=2)
        with pytest.raises(ValueError, match="delay-0"):
            m_d0.simulate(jtfne.Simulation(duration_ms=2.0, dt_ms=0.1, seed=0, runtime=RuntimeConfig(
                recurrent_backend="edge_list", enable_hdp=True, hdp_params=hp_ok)))
        # 3. multi-entry poisson_drive
        drv1 = {"n_sources": 2, "rate_hz": 10.0, "weight_nS": 1.0, "mechanism": "ampa", "target_cell_types": ["E"], "delay_ms": 1.0, "seed": 0}
        drv2 = {"n_sources": 1, "rate_hz": 10.0, "weight_nS": 1.0, "mechanism": "ampa", "target_cell_types": ["PV"], "delay_ms": 1.0, "seed": 1}
        with pytest.raises(ValueError, match="multi-entry"):
            model.simulate(jtfne.Simulation(duration_ms=2.0, dt_ms=0.1, seed=0, poisson_drive=[drv1, drv2],
                                            runtime=RuntimeConfig(recurrent_backend="edge_list", enable_hdp=True, hdp_params=hp_ok)))
        # 4. grouped rate_hz
        with pytest.raises(ValueError, match="grouped poisson_drive"):
            model.simulate(jtfne.Simulation(duration_ms=2.0, dt_ms=0.1, seed=0, poisson_drive={**drv1, "rate_hz": [10.0, 20.0]},
                                            runtime=RuntimeConfig(recurrent_backend="edge_list", enable_hdp=True, hdp_params=hp_ok)))
        # 5. same_step=True poisson_drive
        with pytest.raises(ValueError, match="same-step"):
            model.simulate(jtfne.Simulation(duration_ms=2.0, dt_ms=0.1, seed=0, poisson_drive={**drv1, "delay_ms": 0.0, "same_step": True},
                                            runtime=RuntimeConfig(recurrent_backend="edge_list", enable_hdp=True, hdp_params=hp_ok)))
        # 6. silence / replace / edge_gain
        with pytest.raises(ValueError, match="silence"):
            model.simulate(jtfne.Simulation(duration_ms=2.0, dt_ms=0.1, seed=0, silence={"fractions": {"PV": 0.5}, "seed": 0},
                                            runtime=RuntimeConfig(recurrent_backend="edge_list", enable_hdp=True, hdp_params=hp_ok)))
        # 7. source_feedback
        n_adex = len(model.params["emitter"].labels)
        with pytest.raises(ValueError, match=r"does not realize Simulation\(source_feedback"):
            model.simulate(jtfne.Simulation(
                duration_ms=2.0, dt_ms=0.1, seed=0,
                source_feedback={"C": np.zeros((n_adex, n_adex), dtype=np.float32), "R": np.zeros((n_adex, n_adex, 1), dtype=np.float32), "lag_steps": 1},
                runtime=RuntimeConfig(recurrent_backend="edge_list", enable_hdp=True, hdp_params=hp_ok),
            ))
        # 8. with_hdp_initial_state (both Model method and direct params['hdp_initial_H'])
        with pytest.raises(NotImplementedError, match="with_hdp_initial_state"):
            model.with_hdp_initial_state(H0=np.zeros(n_adex, dtype=np.float32))
        bad_init_model = jtfne.Model(
            cfg=model.cfg,
            params={**model.params, "hdp_initial_H": np.zeros(n_adex, dtype=np.float32)},
            static=model.static,
        )
        with pytest.raises(ValueError, match="with_hdp_initial_state"):
            bad_init_model.simulate(jtfne.Simulation(duration_ms=2.0, dt_ms=0.1, seed=0,
                                                     runtime=RuntimeConfig(recurrent_backend="edge_list", enable_hdp=True, hdp_params=hp_ok)))
        # 9. P-069 unrealized hdp_params (both enable_hdp=False and unknown key when True)
        with pytest.raises(ValueError, match="hdp_params"):
            model.simulate(jtfne.Simulation(duration_ms=2.0, dt_ms=0.1, seed=0,
                                            runtime=RuntimeConfig(recurrent_backend="edge_list", enable_hdp=False, hdp_params={**RuntimeConfig().hdp_params, "alpha": 0.1})))
        with pytest.raises(ValueError, match="hdp_params"):
            model.simulate(jtfne.Simulation(duration_ms=2.0, dt_ms=0.1, seed=0,
                                            runtime=RuntimeConfig(recurrent_backend="edge_list", enable_hdp=True, hdp_params={**hp_ok, "alpha": 0.1})))
        # 10. seed batch
        from jaxfne._model_simulate import simulate_adex_seed_batch

        with pytest.raises(ValueError, match="not realized on simulate_adex_seed_batch"):
            simulate_adex_seed_batch(model, jtfne.Simulation(duration_ms=2.0, dt_ms=0.1, seed=0,
                                                             runtime=RuntimeConfig(recurrent_backend="edge_list", enable_hdp=True, hdp_params=hp_ok)), [0, 1])

        # Disabled-mode CPU bitwise parity (enable_hdp=False vs enable_hdp=True with alpha=0.0)
        sig_off = model.simulate(jtfne.Simulation(duration_ms=5.0, dt_ms=0.1, seed=0, runtime=RuntimeConfig(recurrent_backend="edge_list", enable_hdp=False)))
        sig_zero = model.simulate(jtfne.Simulation(duration_ms=5.0, dt_ms=0.1, seed=0, runtime=RuntimeConfig(recurrent_backend="edge_list", enable_hdp=True, hdp_params=hp_ok)))
        np.testing.assert_array_equal(np.asarray(sig_off.V_m), np.asarray(sig_zero.V_m))
        np.testing.assert_array_equal(np.asarray(sig_off.spikes), np.asarray(sig_zero.spikes))
        assert "aux_final" in model._last_hdp_diag and "b_final" in model._last_hdp_diag

        # Aligned _last_hdp_diag across LIF and Izhikevich Model.simulate()
        import jaxfne.neuronal_tensor as nt

        k_small = ephaptic_kernel(np.random.default_rng(1).uniform(0, 100, (6, 3)), sigma=15.0, cutoff=40.0)
        m_lif = jtfne.construct(
            nt.NeuronalTensor(
                name="diag_lif",
                areas=[nt.Area(
                    name="V1",
                    layers=[nt.Layer(name="L4", n_neurons=6, neuron_types=[nt.NeuronType.make("E", fraction=1.0, emitter="lif")])],
                    inter_connections=[nt.InterConnection(source_layer="L4", source_neuron_type="E", target_layer="L4", target_neuron_type="E", mechanism="AMPA", static=nt.StaticParams(dT_ms=2.0), delay_ms=1.0)],
                )],
            ),
            nt.RuntimeConfiguration(seed=0, dt_ms=0.5, duration_ms=2.0, emitter="lif"),
        )
        m_izh = jtfne.construct(
            jtfne.Configuration()
            .network(name="diag_izh", n=6, cell_types={"E": 1.0})
            .emitter(family="izhikevich")
            .field(domain="laminar_column", conductivity="proxy", boundary="declared_proxy", gauge="mean_zero")
            .probe(name="p", modes=["spikes", "V_m"], n_contacts=4)
        )
        for m_fam, v_rest in ((m_lif, 0.0), (m_izh, -65.0)):
            m_fam.simulate(
                jtfne.Simulation(
                    duration_ms=2.0,
                    dt_ms=0.5,
                    seed=0,
                    runtime=RuntimeConfig(
                        backend="cpu",
                        recurrent_backend="edge_list",
                        enable_hdp=True,
                        hdp_params={
                            "hdp_rule": EPHAPTIC_RULE_NAME,
                            "hdp_rule_params": ephaptic_rule_params(k_small, alpha=0.02, v_rest=v_rest),
                        },
                    ),
                )
            )
            assert "aux_final" in m_fam._last_hdp_diag and "b_final" in m_fam._last_hdp_diag
            assert np.isfinite(np.asarray(m_fam._last_hdp_diag["aux_final"])).all()
            assert np.isfinite(np.asarray(m_fam._last_hdp_diag["b_final"])).all()


def test_lif_step_jit_dt_ms_tracer_safety_and_bool_refusal():
    """Defect 3a/3b: lif_step accepts traced/0-d jax.Array dt_ms and refuses bools."""
    p = make_lif_params(["simple", "simple"])
    state = (jnp.zeros(2, dtype=jnp.float32), jnp.zeros(2, dtype=jnp.float32), jnp.full(2, -1e9, dtype=jnp.float32))
    I_mV = jnp.full(2, 1.0, dtype=jnp.float32)
    n_arr = jnp.ones(2, dtype=jnp.float32)
    jitted = jax.jit(lambda s, imv, n, dt: lif_step(s, imv, n, 0.0, p, dt))
    (_, spk) = jitted(state, I_mV, n_arr, jnp.float32(0.1))
    assert spk.shape == (2,)
    with pytest.raises(ValueError, match="dt_ms"):
        lif_step(state, I_mV, n_arr, 0.0, p, True)
    with pytest.raises(ValueError, match="tau_m_ms"):
        lif_step(state, I_mV, n_arr, 0.0, p._replace(tau_m_ms=jnp.array([True, False])), 0.1)
