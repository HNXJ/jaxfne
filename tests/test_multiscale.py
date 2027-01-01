"""Quantitative mathematical, physical, and AD hazard tests for ``jaxfne.multiscale``."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne.multiscale as jms


def _make_hh_like_channels() -> tuple[jms.ChannelSpec, jms.ChannelSpec]:
    """Build two simple pure-JAX channels (Na-like fast inward, K-like outward)."""
    na = jms.ChannelSpec(
        name="na",
        n_gates=1,
        e_rev_mV=50.0,
        init_gates=lambda v, p: jnp.full(v.shape + (1,), 0.05, dtype=v.dtype),
        step_gates=lambda g, v, dt, p: g
        + dt * (jax.nn.sigmoid((v + 35.0) / 5.0)[..., None] - g) / 0.5,
        conductance=lambda g, v, p: p["g_bar"] * (g[..., 0] ** 2),
    )
    k = jms.ChannelSpec(
        name="k",
        n_gates=1,
        e_rev_mV=-77.0,
        init_gates=lambda v, p: jnp.full(v.shape + (1,), 0.3, dtype=v.dtype),
        step_gates=lambda g, v, dt, p: g
        + dt * (jax.nn.sigmoid((v + 40.0) / 8.0)[..., None] - g) / 2.5,
        conductance=lambda g, v, p: p["g_bar"] * (g[..., 0] ** 2),
    )
    return na, k


def test_hazard1_spiking_differentiation_and_continuous_pkpd_ad():
    """Verify exact AD on smooth trajectories, zero gradient on hard spikes, and biased surrogate."""
    jax.config.update("jax_enable_x64", True)
    na, k = _make_hh_like_channels()

    def _run_cell(spike_mode: str, i_amp: jax.Array) -> jax.Array:
        init_fn, step_fn = jms.build_conductance_cell_step(
            (na, k), g_axial_mS_cm2=0.5, spike_thresh_mV=-20.0, spike_mode=spike_mode, surrogate_beta=2.0
        )
        st0 = init_fn(jnp.array(-65.0, dtype=jnp.float64), {})
        p = {"na": {"g_bar": jnp.array(25.0)}, "k": {"g_bar": jnp.array(8.0)}}

        def body(st, _):
            st_n, obs = step_fn(st, {"i_ext_uA_cm2": i_amp}, 0.1, p)
            return st_n, (obs["v_soma_mV"], obs["spike"])

        _, (v_tr, spk_tr) = jax.lax.scan(body, st0, None, length=80)
        return jnp.mean(v_tr ** 2), jnp.sum(spk_tr)

    # 1a. Smooth subthreshold voltage objective: AD matches central FD to < 1e-5
    i0 = jnp.array(1.2, dtype=jnp.float64)
    g_ad = float(jax.grad(lambda x: _run_cell("hard", x)[0])(i0))
    eps = 1e-6
    g_fd = float((_run_cell("hard", i0 + eps)[0] - _run_cell("hard", i0 - eps)[0]) / (2 * eps))
    assert abs(g_ad - g_fd) / max(1e-12, abs(g_fd)) < 1e-5

    # 1b. Negative result: hard-threshold spike count has zero AD gradient despite positive FD step
    i_cross = jnp.array(12.0, dtype=jnp.float64)
    g_hard = float(jax.grad(lambda x: _run_cell("hard", x)[1])(i_cross))
    assert g_hard == 0.0
    fd_coarse = float((_run_cell("hard", i_cross + 2.0)[1] - _run_cell("hard", i_cross - 2.0)[1]) / 4.0)
    assert fd_coarse > 0.0

    # 1c. Surrogate gradient is finite and non-zero, yet biased vs smooth/hard objective
    g_surr = float(jax.grad(lambda x: _run_cell("smooth", x)[1])(i_cross))
    assert np.isfinite(g_surr) and g_surr > 0.0
    assert abs(g_surr - fd_coarse) > 1e-3

    # 1d. Continuous PK/PD -> linear population AD matches central FD to < 1e-5
    pk = jms.CompartmentPKParams(
        rate_matrix_per_s=jnp.array([[-0.5]]),
        input_scale=1.0,
        k_e0_per_s=1.0,
        volumes_L=jnp.array([1.0]),
    )
    pk_node = jms.make_pkpd_node(
        "pkpd",
        pk,
        {"g_mod": {"base": 1.0, "ec50_key": "ec50", "gain_key": "gain", "unit": "dimensionless"}},
        dt_ms=2.0,
    )
    pop_node = jms.SubsystemNode(
        name="pop",
        step_fn=lambda st, inp, dt, p: (
            st + (dt * 1e-3) * (-st + inp.get("drive", 0.0) / jnp.maximum(0.2, inp.get("g_mod", 1.0))),
            {"psp_mV": st},
        ),
        dt_ms=2.0,
        init_state=jnp.array(0.0, dtype=jnp.float64),
        output_units={"psp_mV": "mV"},
        input_units={"g_mod": "dimensionless", "drive": "mV"},
    )
    edge = jms.CouplingEdge(
        "pkpd", "pop", "g_mod", "g_mod", lambda x, p: x, delay_steps=0, units_src="dimensionless", units_dst="dimensionless"
    )
    ext = {
        "pkpd": {"infusion": jnp.ones((40,), dtype=jnp.float64)},
        "pop": {"drive": jnp.ones((40,), dtype=jnp.float64) * 5.0},
    }

    def _loss(ec50_val: jax.Array) -> jax.Array:
        _, hist = jms.simulate_coupled_system(
            [pk_node, pop_node], [edge], {"pkpd": {"ec50": ec50_val, "gain": 2.0}}, ext, 40, 2.0
        )
        return jnp.mean(hist["pop"]["psp_mV"] ** 2)

    ec0 = jnp.array(0.6, dtype=jnp.float64)
    ad_ec = float(jax.grad(_loss)(ec0))
    fd_ec = float((_loss(ec0 + 1e-6) - _loss(ec0 - 1e-6)) / 2e-6)
    assert abs(ad_ec - fd_ec) / max(1e-12, abs(fd_ec)) < 1e-5


def test_hazard2_multirate_refinement_and_ratio_rejection():
    """Verify monotonic ZOH error reduction as dt_macro refines and non-integer rejection."""
    jax.config.update("jax_enable_x64", True)

    def _run_at_macro(dt_macro_ms: float) -> float:
        total_ms = 20.0
        n_macro = int(round(total_ms / dt_macro_ms))
        fast = jms.SubsystemNode(
            "fast",
            lambda st, inp, dt, p: (
                st + (dt / 5.0) * (-st + 2.0 + 0.3 * inp.get("fb", 0.0)),
                {"x": st},
            ),
            dt_ms=0.1,
            init_state=jnp.array(0.0, dtype=jnp.float64),
            output_units={"x": "mV"},
            input_units={"fb": "mV"},
        )
        slow = jms.SubsystemNode(
            "slow",
            lambda st, inp, dt, p: (st + (dt / 8.0) * (-st + inp.get("ff", 0.0)), {"y": st}),
            dt_ms=dt_macro_ms,
            init_state=jnp.array(0.0, dtype=jnp.float64),
            output_units={"y": "mV"},
            input_units={"ff": "mV"},
        )
        edges = [
            jms.CouplingEdge("fast", "slow", "x", "ff", lambda x, p: x, delay_steps=1, units_src="mV", units_dst="mV"),
            jms.CouplingEdge("slow", "fast", "y", "fb", lambda x, p: x, delay_steps=1, units_src="mV", units_dst="mV"),
        ]
        st_end, _ = jms.simulate_coupled_system([fast, slow], edges, {}, {}, n_macro, dt_macro_ms)
        return float(st_end["fast"])

    ref = _run_at_macro(0.1)
    err_2 = abs(_run_at_macro(2.0) - ref)
    err_1 = abs(_run_at_macro(1.0) - ref)
    err_05 = abs(_run_at_macro(0.5) - ref)
    assert err_2 > err_1 > err_05

    # Non-integer ratio must raise ValueError
    bad_node = jms.SubsystemNode("bad", lambda s, i, d, p: (s, {"x": s}), dt_ms=0.3, init_state=jnp.array(0.0))
    with pytest.raises(ValueError, match="does not divide"):
        jms.simulate_coupled_system([bad_node], [], {}, {}, 10, 1.0, strict_units=False)


def test_hazard3_coupling_units_validation_and_rescaling_invariance():
    """Verify unit-mismatch refusal and invariance under consistent unit rescaling."""
    n1 = jms.SubsystemNode(
        "n1", lambda s, i, d, p: (s + 1.0, {"out": s}), dt_ms=1.0, init_state=jnp.array(0.0), output_units={"out": "nA"}
    )
    n2 = jms.SubsystemNode(
        "n2", lambda s, i, d, p: (s + i.get("in", 0.0), {"y": s}), dt_ms=1.0, init_state=jnp.array(0.0), input_units={"in": "pA"}
    )
    bad_edge = jms.CouplingEdge("n1", "n2", "out", "in", lambda x, p: x, units_src="nA", units_dst="pA")
    with pytest.raises(ValueError, match="Unit mismatch"):
        jms.simulate_coupled_system([n1, n2], [bad_edge], {}, {}, 5, 1.0, strict_units=True)

    # Consistent unit rescaling: nA -> pA via * 1e3 vs native pA
    good_edge = jms.CouplingEdge("n1", "n2", "out", "in", lambda x, p: 1e3 * x, units_src="pA", units_dst="pA")
    n1_untyped = jms.SubsystemNode("n1", n1.step_fn, dt_ms=1.0, init_state=jnp.array(0.0), output_units={"out": "pA"})
    st_a, _ = jms.simulate_coupled_system([n1_untyped, n2], [good_edge], {}, {}, 5, 1.0, strict_units=True)
    n1_pA = jms.SubsystemNode("n1", lambda s, i, d, p: (s + 1e3, {"out": s}), dt_ms=1.0, init_state=jnp.array(0.0), output_units={"out": "pA"})
    id_edge = jms.CouplingEdge("n1", "n2", "out", "in", lambda x, p: x, units_src="pA", units_dst="pA")
    st_b, _ = jms.simulate_coupled_system([n1_pA, n2], [id_edge], {}, {}, 5, 1.0, strict_units=True)
    np.testing.assert_allclose(float(st_a["n2"]), float(st_b["n2"]), rtol=1e-12)


def test_hazard4_conduction_delays_and_delayed_feedback_ad():
    """Verify exact impulse delay shifts and exact AD through a delayed bidirectional loop."""
    jax.config.update("jax_enable_x64", True)
    src = jms.SubsystemNode(
        "src",
        lambda s, i, d, p: (
            (i.get("u", jnp.array(0.0)) + 0.1 * i.get("fb", jnp.array(0.0))),
            {"o": i.get("u", jnp.array(0.0)) + 0.1 * i.get("fb", jnp.array(0.0))},
        ),
        dt_ms=1.0,
        init_state=jnp.array(0.0, dtype=jnp.float64),
        output_units={"o": "arb"},
        input_units={"u": "arb", "fb": "arb"},
    )
    dst = jms.SubsystemNode(
        "dst",
        lambda s, i, d, p: (
            0.5 * s + i.get("in", jnp.array(0.0)),
            {"y": 0.5 * s + i.get("in", jnp.array(0.0))},
        ),
        dt_ms=1.0,
        init_state=jnp.array(0.0, dtype=jnp.float64),
        output_units={"y": "arb"},
        input_units={"in": "arb"},
    )
    u_imp = jnp.zeros((25,), dtype=jnp.float64).at[1].set(1.0)

    peaks = []
    src_peaks = []
    for d_steps in (0, 1, 5, 12):
        e_ff = jms.CouplingEdge("src", "dst", "o", "in", lambda x, p: x, delay_steps=d_steps, units_src="arb", units_dst="arb")
        _, h = jms.simulate_coupled_system([src, dst], [e_ff], {}, {"src": {"u": u_imp}}, 25, 1.0)
        src_peaks.append(int(jnp.argmax(h["src"]["o"])))
        peaks.append(int(jnp.argmax(h["dst"]["y"])))
    for d_steps, sp, dp in zip((0, 1, 5, 12), src_peaks, peaks):
        assert dp - sp == d_steps, f"expected lag {d_steps}, got {dp - sp}"

    # Zero-delay cycle must raise ValueError loudly
    with pytest.raises(ValueError, match="Zero-delay coupling cycle"):
        jms.simulate_coupled_system(
            [src, dst],
            [
                jms.CouplingEdge("src", "dst", "o", "in", lambda x, p: x, delay_steps=0, units_src="arb", units_dst="arb"),
                jms.CouplingEdge("dst", "src", "y", "fb", lambda x, p: x, delay_steps=0, units_src="arb", units_dst="arb"),
            ],
            {},
            {"src": {"u": u_imp}},
            10,
            1.0,
        )

    # Bidirectional delayed loop AD vs central FD
    def _loss(w_fb: jax.Array) -> jax.Array:
        e_ff = jms.CouplingEdge("src", "dst", "o", "in", lambda x, p: x, delay_steps=3, units_src="arb", units_dst="arb")
        e_fb = jms.CouplingEdge("dst", "src", "y", "fb", lambda x, p: p["w"] * x, delay_steps=4, units_src="arb", units_dst="arb")
        _, h = jms.simulate_coupled_system(
            [src, dst], [e_ff, e_fb], {"w": w_fb}, {"src": {"u": u_imp}}, 25, 1.0
        )
        return jnp.sum(h["dst"]["y"] ** 2)

    w0 = jnp.array(0.35, dtype=jnp.float64)
    g_ad = float(jax.grad(_loss)(w0))
    g_fd = float((_loss(w0 + 1e-6) - _loss(w0 - 1e-6)) / 2e-6)
    assert abs(g_ad - g_fd) / max(1e-12, abs(g_fd)) < 1e-5


def test_hazard5_source_conservation_and_poisson_compatibility():
    """Verify Kirchhoff closure and zero Neumann source-compatibility defect."""
    jax.config.update("jax_enable_x64", True)
    i_ax = jnp.linspace(-2.5, 4.0, 20, dtype=jnp.float64)
    dip = jms.conserved_dipole_sources(i_ax, z_soma_m=0.0005, z_dend_m=0.0012)
    assert dip["source_class"] == "physical_dipolar"
    assert float(jnp.max(jnp.abs(dip["net_current_nA"]))) <= 1e-15

    _, _, info = jms.laminar_csd_from_dipole(i_ax, dz_bin_m=0.0001, n_bins=21, idx_soma=5, idx_dend=12, sigma_S_m=0.3)
    assert info["source_compatible"] is True
    assert float(info["source_compatibility_error"]) <= 1e-14


def test_hazard6_neural_mass_dipole_and_linear_eeg_superposition():
    """Verify linear EEG additivity, provenance separation, and loud refusal of invalid scale."""
    jax.config.update("jax_enable_x64", True)
    with pytest.raises(ValueError, match="finite and > 0"):
        jms.population_dipole_from_psp(jnp.ones((10,)), 0.0, jnp.array([0.0, 0.0, 1.0]))
    with pytest.raises(ValueError, match="finite and > 0"):
        jms.population_dipole_from_psp(jnp.ones((10,)), float("nan"), jnp.array([0.0, 0.0, 1.0]))

    phys_dip = jms.conserved_dipole_sources(jnp.ones((10,), dtype=jnp.float64) * 5.0, 0.0005, 0.0012)
    macro_dip = jms.population_dipole_from_psp(jnp.ones((10,), dtype=jnp.float64) * 3.0, 1e-9, jnp.array([0.0, 0.0, 1.0]))

    pos = jnp.array([[0.0, 0.0, 0.07], [0.03, 0.0, 0.07]], dtype=jnp.float64)
    ori = jnp.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=jnp.float64)
    sens = jnp.array([[0.0, 0.0, 0.09], [0.05, 0.0, 0.0748]], dtype=jnp.float64)

    eeg_both, prov = jms.combine_multiscale_eeg(
        [phys_dip["dipole_Am"], macro_dip["dipole_Am"]],
        pos,
        ori,
        sens,
        [phys_dip["source_class"], macro_dip["source_class"]],
    )
    eeg_phys, _ = jms.combine_multiscale_eeg([phys_dip["dipole_Am"]], pos[:1], ori[:1], sens, ["physical_dipolar"])
    eeg_macro, _ = jms.combine_multiscale_eeg([macro_dip["dipole_Am"]], pos[1:], ori[1:], sens, ["neural_mass_dipole_proxy"])

    np.testing.assert_allclose(eeg_both, eeg_phys + eeg_macro, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(prov["physical_dipolar_V"], eeg_phys, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(prov["neural_mass_dipole_proxy_V"], eeg_macro, rtol=1e-12, atol=1e-15)
    assert prov["n_physical_dipolar"] == 1 and prov["n_neural_mass_dipole_proxy"] == 1


def test_hstate_pkpd_and_macro_bridge_unification():
    """Verify emitter_registry channels, pkpd_modulation, and macro bridge inside AdEx2Comp H-State."""
    import jaxfne.hdp_rules_pkpd as _pkpd_rule  # registers pkpd_modulation
    from jaxfne.emitter_registry import (
        get_channel,
        is_registered_channel,
        list_registered_channels,
        register_channel,
    )
    from jaxfne.emitters_adex2comp import (
        make_adex2comp_explicit_params,
        simulate_adex2comp_hdp_registered,
    )
    from jaxfne.hdp_rules_multiscale import register_macro_bridge_rule

    assert _pkpd_rule.PKPD_RULE_NAME == "pkpd_modulation"
    na, _ = _make_hh_like_channels()
    ch_name = "test_na_unified_v0515"
    if not is_registered_channel(ch_name):
        register_channel(
            jms.ChannelSpec(
                name=ch_name,
                n_gates=na.n_gates,
                e_rev_mV=na.e_rev_mV,
                init_gates=na.init_gates,
                step_gates=na.step_gates,
                conductance=na.conductance,
            )
        )
    assert is_registered_channel(ch_name)
    assert get_channel(ch_name).name == ch_name
    assert ch_name in list_registered_channels()
    with pytest.raises(ValueError, match="already registered"):
        register_channel(get_channel(ch_name))

    # Build minimal 2-neuron AdEx2Comp network (0->1 excitatory, 1->0 inhibitory)
    p2 = make_adex2comp_explicit_params(
        ["E", "PV"],
        Cs_pF=np.array([150.0, 120.0]),
        Cd_pF=np.array([100.0, 80.0]),
        gLs_nS=np.array([10.0, 8.0]),
        gLd_nS=np.array([5.0, 4.0]),
        gc_nS=np.array([20.0, 15.0]),
        ELs_mV=np.array([-65.0, -65.0]),
        ELd_mV=np.array([-65.0, -65.0]),
    )
    n_steps = 120
    i_ext = jnp.full((n_steps, 2), 250.0, dtype=jnp.float32)
    edge_pre = np.array([0, 1], dtype=np.int32)
    edge_post = np.array([1, 0], dtype=np.int32)
    edge_w = np.array([2.0, 3.0], dtype=np.float32)
    edge_rec = np.array([0, 1], dtype=np.int32)
    edge_delay = np.array([1, 1], dtype=np.int32)

    # 1. PK/PD rule inside AdEx2Comp H-State: zero infusion vs positive infusion
    out_zero = simulate_adex2comp_hdp_registered(
        p2,
        n_steps=n_steps,
        dt_ms=0.25,
        decay="exp",
        edge_pre=edge_pre,
        edge_post=edge_post,
        edge_weight_nS=edge_w,
        edge_receptor=edge_rec,
        edge_delay_steps=edge_delay,
        receptor_reversal_mV=(0.0, -80.0),
        receptor_tau_ms=(2.0, 10.0),
        receptor_comp=(0, 0),
        I_ext_s_pA=i_ext,
        hdp_rule="pkpd_modulation",
        hdp_rule_params={
            "infusion_rate": 0.0,
            "gain_w": 2.0,
            "target_edge_mask": np.array([False, True]),
        },
        record_v=True,
        record_w_trace=True,
    )
    out_drug = simulate_adex2comp_hdp_registered(
        p2,
        n_steps=n_steps,
        dt_ms=0.25,
        decay="exp",
        edge_pre=edge_pre,
        edge_post=edge_post,
        edge_weight_nS=edge_w,
        edge_receptor=edge_rec,
        edge_delay_steps=edge_delay,
        receptor_reversal_mV=(0.0, -80.0),
        receptor_tau_ms=(2.0, 10.0),
        receptor_comp=(0, 0),
        I_ext_s_pA=i_ext,
        hdp_rule="pkpd_modulation",
        hdp_rule_params={
            "infusion_rate": 5.0,
            "ec50": 0.01,
            "gain_w": 2.0,
            "target_edge_mask": np.array([False, True]),
        },
        record_v=True,
        record_w_trace=True,
    )
    assert np.all(np.isfinite(out_drug["I_ax_solved_pA"]))
    # Zero infusion keeps inhibitory edge weight at baseline 3.0; drug potentiates it
    assert abs(float(out_zero["w_final_nS"][1]) - 3.0) < 1e-4
    assert float(out_drug["w_final_nS"][1]) > float(out_zero["w_final_nS"][1]) + 0.1

    # 2. Bidirectional macro bridge rule inside AdEx2Comp H-State (multirate stride=2, delay=2)
    def _macro_step(st, inp, dt_ms, p):
        st_n = st + (dt_ms * 1e-3) * (-st + 0.5 * inp["micro_rate_hz"])
        return st_n, {"feedback": st_n[0]}

    macro_spec = jms.CustomPopulationSpec(
        name="test_macro_1d",
        init_fn=lambda p: jnp.zeros((1,), dtype=jnp.float32),
        step_fn=_macro_step,
    )
    rule_name = "test_macro_bridge_v0515"
    from jaxfne.hdp_rule import is_registered_hdp_rule

    if not is_registered_hdp_rule(rule_name):
        register_macro_bridge_rule(
            rule_name, macro_spec, n_macro_state=1, delay_steps=2, macro_stride=2, output_key="feedback"
        )
    out_nofb = simulate_adex2comp_hdp_registered(
        p2,
        n_steps=n_steps,
        dt_ms=0.25,
        decay="exp",
        edge_pre=edge_pre,
        edge_post=edge_post,
        edge_weight_nS=edge_w,
        edge_receptor=edge_rec,
        edge_delay_steps=edge_delay,
        receptor_reversal_mV=(0.0, -80.0),
        receptor_tau_ms=(2.0, 10.0),
        receptor_comp=(0, 0),
        I_ext_s_pA=i_ext,
        hdp_rule=rule_name,
        hdp_rule_params={"w_fb": 0.0},
        record_v=True,
    )
    out_fb = simulate_adex2comp_hdp_registered(
        p2,
        n_steps=n_steps,
        dt_ms=0.25,
        decay="exp",
        edge_pre=edge_pre,
        edge_post=edge_post,
        edge_weight_nS=edge_w,
        edge_receptor=edge_rec,
        edge_delay_steps=edge_delay,
        receptor_reversal_mV=(0.0, -80.0),
        receptor_tau_ms=(2.0, 10.0),
        receptor_comp=(0, 0),
        I_ext_s_pA=i_ext,
        hdp_rule=rule_name,
        hdp_rule_params={"w_fb": 5.0},
        record_v=True,
    )
    assert np.all(np.isfinite(out_fb["V_s_mV"]))
    assert float(np.max(np.abs(out_fb["V_s_mV"] - out_nofb["V_s_mV"]))) > 1e-3


def test_exponential_midpoint_and_upward_spike_convergence():
    """Verify O(dt^2) exponential_midpoint, upward-crossing spike_event invariance, and kinetic synapse."""
    jax.config.update("jax_enable_x64", True)
    na, k = _make_hh_like_channels()

    # 1. Analytical passive RC relaxation oracle for 1-comp exponential_midpoint
    init_p, step_p = jms.build_conductance_cell_step(
        (), c_m_uF_cm2=1.0, g_leak_mS_cm2=0.2, e_leak_mV=-65.0, integrator="exponential_midpoint"
    )
    st0 = init_p(jnp.array(-50.0, dtype=jnp.float64), {})
    st_n, _ = step_p(st0, {"i_ext_uA_cm2": jnp.array(0.0, dtype=jnp.float64)}, 2.5, {})
    v_exact = -65.0 + (-50.0 + 65.0) * np.exp(-2.5 * 0.2 / 1.0)
    assert np.isclose(float(st_n["v_soma_mV"]), v_exact, rtol=1e-12, atol=1e-12)
    # 1b. Active-HH Richardson convergence order test (exp-Euler gates): error ratio over dt/2 must be >= 3.5 (2nd order)
    na_exp = jms.ChannelSpec(
        name="na_exp",
        n_gates=1,
        e_rev_mV=50.0,
        init_gates=lambda v, p: jnp.full(v.shape + (1,), 0.05, dtype=v.dtype),
        step_gates=lambda g, v, dt, p: (
            jax.nn.sigmoid((v + 35.0) / 5.0)[..., None]
            + (g - jax.nn.sigmoid((v + 35.0) / 5.0)[..., None]) * jnp.exp(-dt / 0.5)
        ),
        conductance=lambda g, v, p: p["g_bar"] * (g[..., 0] ** 2),
    )
    k_exp = jms.ChannelSpec(
        name="k_exp",
        n_gates=1,
        e_rev_mV=-77.0,
        init_gates=lambda v, p: jnp.full(v.shape + (1,), 0.3, dtype=v.dtype),
        step_gates=lambda g, v, dt, p: (
            jax.nn.sigmoid((v + 40.0) / 8.0)[..., None]
            + (g - jax.nn.sigmoid((v + 40.0) / 8.0)[..., None]) * jnp.exp(-dt / 2.5)
        ),
        conductance=lambda g, v, p: p["g_bar"] * (g[..., 0] ** 2),
    )
    init_hh, step_hh = jms.build_conductance_cell_step(
        (na_exp, k_exp), g_axial_mS_cm2=0.0, spike_thresh_mV=-20.0, integrator="exponential_midpoint"
    )
    p_hh = {"na_exp": {"g_bar": 30.0}, "k_exp": {"g_bar": 10.0}}

    def _run_hh_end(dt_val: float) -> float:
        n_steps = int(round(2.0 / dt_val))
        st = init_hh(jnp.array(-65.0, dtype=jnp.float64), p_hh)

        def _b(s, _):
            sn, _ = step_hh(s, {"i_ext_uA_cm2": jnp.array(12.0, dtype=jnp.float64)}, dt_val, p_hh)
            return sn, None

        st_f, _ = jax.lax.scan(_b, st, None, length=n_steps)
        return float(st_f["v_soma_mV"])

    v_ref = _run_hh_end(0.0015625)
    e1 = abs(_run_hh_end(0.1) - v_ref)
    e2 = abs(_run_hh_end(0.05) - v_ref)
    e3 = abs(_run_hh_end(0.025) - v_ref)
    assert e1 / e2 >= 3.5, f"expected >= 3.5 (2nd order) for 0.1->0.05 ms, got {e1 / e2:.3f} (e1={e1}, e2={e2})"
    assert e2 / e3 >= 3.5, f"expected >= 3.5 (2nd order) for 0.05->0.025 ms, got {e2 / e3:.3f} (e2={e2}, e3={e3})"

    # 2. Upward-crossing spike_event count converges (fires once per AP regardless of dt)
    init_sp, step_sp = jms.build_conductance_cell_step(
        (na, k), g_axial_mS_cm2=0.5, spike_thresh_mV=-20.0, spike_mode="hard", integrator="exponential_midpoint"
    )
    counts = []
    for dt in (0.2, 0.1, 0.05, 0.025):
        n_steps = int(round(100.0 / dt))
        st = init_sp(jnp.array(-65.0, dtype=jnp.float64), {})
        p = {"na": {"g_bar": 30.0}, "k": {"g_bar": 10.0}}

        def _body(s, _):
            sn, ob = step_sp(s, {"i_ext_uA_cm2": jnp.array(8.0, dtype=jnp.float64)}, dt, p)
            return sn, ob["spike_event"]

        _, evts = jax.lax.scan(_body, st, None, length=n_steps)
        counts.append(float(jnp.sum(evts)))
    assert all(c >= 1.0 for c in counts)
    assert max(counts[-3:]) - min(counts[-3:]) <= 1.0, f"spike counts drifted under refinement: {counts}"

    # 3. Analytical exponential-Euler kinetic synapse convergence
    s0 = jnp.array(0.0, dtype=jnp.float64)
    v_const = jnp.array(20.0, dtype=jnp.float64)
    alpha, beta, T_ms = 1.0, 0.25, 4.0
    t_rel = float(jax.nn.sigmoid((v_const - 0.0) / 5.0))
    rate = alpha * t_rel + beta
    s_exact = (alpha * t_rel / rate) * (1.0 - np.exp(-rate * T_ms))
    s_cur = s0
    for _ in range(int(round(T_ms / 0.1))):
        s_cur = jms.step_kinetic_synapse(s_cur, v_const, 0.1, alpha, beta)
    assert abs(float(s_cur) - s_exact) < 1e-13


def test_parseval_psd_and_volumetric_si_csd():
    """Verify exact Parseval identity, dt/N-invariance of bandpower, and SI Volts CSD."""
    jax.config.update("jax_enable_x64", True)
    amp = 2.5
    f0 = 10.0
    for dt_s, dur_s in ((0.002, 2.0), (0.001, 2.0), (0.002, 4.0)):
        n = int(round(dur_s / dt_s))
        t = np.arange(n, dtype=np.float64) * dt_s
        x = amp * np.cos(2.0 * np.pi * f0 * t)
        res = jms.onesided_psd_and_bandpower(x, dt_s=dt_s, f_lo_hz=8.0, f_hi_hz=14.0)
        assert float(res["parseval_rel_err"]) < 1e-13
        assert abs(float(res["total_power"]) - 0.5 * amp**2) < 1e-12
        assert abs(float(res["band_power"]) - 0.5 * amp**2) < 1e-12

    i_ax = jnp.ones((5,), dtype=jnp.float64) * 2.0
    phi_v, field_vm, info = jms.laminar_csd_from_dipole(
        i_ax, dz_bin_m=1e-4, n_bins=21, idx_soma=5, idx_dend=15, sigma_S_m=0.3, column_area_m2=1e-6
    )
    assert info["units"] == "V"
    assert info["field_units"] == "V/m"
    assert info["csd_units"] == "A/m^3"
    assert info["precision"] == "float64"
    assert phi_v.dtype == jnp.float64
    assert field_vm.dtype == jnp.float64
    assert field_vm.shape == phi_v.shape
    # Analytical 1D Neumann drop: dV = I * L / (sigma * A), E = -dphi/dz = -I / (sigma * A)
    expected_dv = (2.0 * 1e-9) * (10 * 1e-4) / (0.3 * 1e-6)
    actual_dv = float(phi_v[0, 15] - phi_v[0, 5])
    assert abs(actual_dv - expected_dv) / expected_dv < 1e-6
    expected_e = -(2.0 * 1e-9) / (0.3 * 1e-6)
    np.testing.assert_allclose(field_vm[0, 6:15], expected_e, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(field_vm, -np.gradient(np.asarray(phi_v), 1e-4, axis=-1), rtol=1e-12, atol=1e-15)


def test_hstate_to_subsystem_equivalence():
    """Verify hdp_rule_to_subsystem_node matches direct H-State pkpd_modulation step identically."""
    jax.config.update("jax_enable_x64", True)
    import jaxfne.hdp_rules_pkpd  # noqa: F401
    from jaxfne.hdp_rule import HDPRuleContext, get_hdp_rule

    node = jms.hdp_rule_to_subsystem_node(
        "pkpd_hstate",
        "pkpd_modulation",
        dt_ms=2.0,
        init_w=jnp.array([-3.0], dtype=jnp.float64),
        exc_mask=jnp.array([False]),
        output_units={"ce": "ug/mL", "occ": "dimensionless", "w_mean": "nS"},
        input_units={"infusion_rate": "mg/s"},
    )
    inf_arr = jnp.ones((25,), dtype=jnp.float64) * 3.0
    params = {"pkpd_hstate": {"k_e0_per_s": 0.5, "ec50": 1.0, "gain_w": 1.5}}
    st_end, hist = jms.simulate_coupled_system([node], [], params, {"pkpd_hstate": {"infusion_rate": inf_arr}}, 25, 2.0)

    desc, rule_step = get_hdp_rule("pkpd_modulation")
    aux = jnp.zeros((6,), dtype=jnp.float64)
    w = jnp.array([-3.0], dtype=jnp.float64)
    merged_p = dict(desc.default_params)
    merged_p.update({"k_e0_per_s": 0.5, "ec50": 1.0, "gain_w": 1.5, "infusion_rate": jnp.array(3.0, dtype=jnp.float64)})
    for _ in range(25):
        ctx = HDPRuleContext(
            H=jnp.ones((1,), dtype=jnp.float64),
            aux=aux,
            v=jnp.zeros((1,), dtype=jnp.float64),
            u=jnp.zeros((1,), dtype=jnp.float64),
            spikes=jnp.zeros((1,), dtype=jnp.float64),
            prev_spikes=jnp.zeros((1,), dtype=jnp.float64),
            syn_state=jnp.zeros((1,), dtype=jnp.float64),
            w=w,
            pre=jnp.array([0], dtype=jnp.int32),
            post=jnp.array([0], dtype=jnp.int32),
            exc_mask=jnp.array([False]),
            dt=jnp.array(2.0, dtype=jnp.float64),
            n_neurons=1,
            rule_params=merged_p,
            key=jax.random.PRNGKey(0),
            dt_ms=2.0,
        )
        upd = rule_step(ctx)
        aux = aux + upd.j_aux
        mag = jnp.clip(jnp.abs(w) + upd.j_theta["edge_weight"], desc.w_bounds[0], desc.w_bounds[1])
        w = -mag

    np.testing.assert_allclose(float(hist["pkpd_hstate"]["w_mean"][-1]), float(w[0]), rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(float(st_end["pkpd_hstate"]["aux"][3]), float(aux[3]), rtol=1e-13, atol=1e-15)

    # Also verify register_macro_bridge_rule lifted via hdp_rule_to_subsystem_node matches direct macro step & exact delay lag
    from jaxfne.hdp_rule import is_registered_hdp_rule
    from jaxfne.hdp_rules_multiscale import register_macro_bridge_rule

    bridge_name = "test_macro_bridge_equiv_v0515"
    if not is_registered_hdp_rule(bridge_name):
        spec_m = jms.CustomPopulationSpec(
            name="test_macro_equiv",
            init_fn=lambda p: jnp.zeros((1,), dtype=jnp.float64),
            step_fn=lambda st, inp, dt_ms, p: (
                0.5 * st + inp["micro_rate_hz"],
                {"feedback": 0.5 * st[0] + inp["micro_rate_hz"]},
            ),
        )
        register_macro_bridge_rule(
            bridge_name, spec_m, n_macro_state=1, delay_steps=2, macro_stride=1, output_key="feedback"
        )
    m_node = jms.hdp_rule_to_subsystem_node("mb", bridge_name, dt_ms=1.0, n_neurons=1)
    spk_imp = jnp.zeros((8, 1), dtype=jnp.float64).at[1, 0].set(1.0)
    _, h_mb = jms.simulate_coupled_system(
        [m_node], [], {"mb": {"w_fb": 1.0}}, {"mb": {"spikes": spk_imp}}, 8, 1.0, strict_units=False
    )
    # Impulse at step 1 -> stored in ring at macro_idx=1, read at macro_idx=1+2=3 -> drive_bias_mean peaks at step 3
    assert int(jnp.argmax(h_mb["mb"]["drive_bias_mean"])) == 3


def test_o_t1_no_float64_truncation_warnings_when_x64_disabled():
    """O-T1: edge resolution, psd_from_signal, and hdp_rule_to_subsystem_node respect x64=False."""
    import jax
    from jaxfne._edge_class_storage import tau_ms_matches_declared_mechanism_table
    from jaxfne.emitters import EdgeList, resolve_edge_tau_ms, resolve_edge_weight
    from jaxfne.multiscale.observation import onesided_psd_and_bandpower

    if jax.config.read("jax_enable_x64"):
        pytest.skip("requires jax_enable_x64=False")
    edges = EdgeList(
        pre=jnp.asarray([0, 1], dtype=jnp.int32),
        post=jnp.asarray([1, 0], dtype=jnp.int32),
        weight=jnp.asarray([0.1, -0.2], dtype=jnp.float32),
        tau_ms=jnp.asarray([2.3, 5.7], dtype=jnp.float32),
        delay_steps=jnp.asarray([1, 1], dtype=jnp.int32),
        receptor_index=jnp.asarray([0, 1], dtype=jnp.int32),
        tau_storage="per_edge",
        mechanism_tau_table=np.asarray([2.3, 5.7], dtype=np.float64),
    )
    assert resolve_edge_tau_ms(edges, np.float64).dtype == jnp.float32
    assert resolve_edge_weight(edges, np.float64).dtype == jnp.float32
    assert tau_ms_matches_declared_mechanism_table(edges, np.asarray([2.3, 5.7], dtype=np.float64))
    out_psd = onesided_psd_and_bandpower(np.sin(np.linspace(0.0, 4.0 * np.pi, 64)), dt_s=0.001, f_lo_hz=1.0, f_hi_hz=50.0)
    assert out_psd["psd_per_hz"].dtype == jnp.float32
    node = jms.hdp_rule_to_subsystem_node("stdp_test", "trace_stdp", dt_ms=0.5)
    assert node.init_state["H"].dtype == jnp.float32


# Forward values of the three modes coincide at hill_n == 1 (regularized is a shifted Hill
# curve for any other exponent, by design).
_PKPD_MODES = (("exact", 0.0), ("surrogate_zero", 0.0), ("regularized", 1e-3))


def _simulate_pkpd(**rule_params):
    import jaxfne as jtfne
    import jaxfne.hdp_rules_pkpd  # noqa: F401  (registers pkpd_modulation)

    cfg = (
        jtfne.build_laminar_column(n=40, ei_profile="canonical")
        .runtime(enable_hdp=True, hdp_params={"hdp_rule": "pkpd_modulation", "hdp_rule_params": rule_params})
        .set_emitter("izhikevich", "cortical_eig")
        .probes(["spikes", "V_m"], n_contacts=4)
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann")
    )
    return np.asarray(jtfne.simulate(jtfne.construct(cfg), duration_ms=100.0, dt_ms=0.5, seed=0).V_m)


def test_pkpd_rule_grad_modes_pass_validation_and_simulate_alike():
    from jaxfne.hdp_rule import check_hdp_rule_params

    base = {"infusion_rate": 50.0, "ec50": 0.01, "gain_w": 2.0, "k_e0_per_s": 50.0}
    traces = []
    for mode, c_eps in _PKPD_MODES:
        merged = check_hdp_rule_params("pkpd_modulation", {"grad_mode": mode, "c_eps": c_eps})
        assert (merged["grad_mode"], merged["c_eps"]) == (mode, c_eps)
        traces.append(_simulate_pkpd(**base, grad_mode=mode, c_eps=c_eps))
    # On the GPU two runs of one mode differ by up to 2.3e-5 mV as well: scatter sums run in any order.
    np.testing.assert_allclose(traces[1], traces[0], rtol=0, atol=0 if jax.default_backend() == "cpu" else 1e-3)
    np.testing.assert_allclose(traces[2], traces[0], atol=1e-2)
    assert not np.allclose(traces[0], _simulate_pkpd(**{**base, "infusion_rate": 0.0}), atol=1e-2)


def test_pkpd_rule_refuses_an_unknown_grad_mode_by_name():
    with pytest.raises(ValueError, match="grad_mode must be one of"):
        _simulate_pkpd(grad_mode="surogate_zero")


def test_pkpd_rule_grad_mode_changes_the_derivative_at_the_cusp():
    """At c_e == 0 with 0 < hill_n < 1: exact is unbounded, surrogate_zero 0, regularized finite."""
    from jaxfne.hdp_rule import HDPRuleContext, check_hdp_rule_params, get_hdp_rule
    import jaxfne.hdp_rules_pkpd  # noqa: F401

    desc, step = get_hdp_rule("pkpd_modulation")

    def occupancy_slope(mode, c_eps):
        params = check_hdp_rule_params(
            "pkpd_modulation", {"hill_n": 0.5, "grad_mode": mode, "c_eps": c_eps}
        )

        def occ(infusion):
            zero = jnp.zeros((1,), dtype=jnp.float32)
            ctx = HDPRuleContext(
                H=zero, aux=jnp.zeros((len(desc.aux_coords),), dtype=jnp.float32),
                v=zero, u=zero, spikes=zero, prev_spikes=zero, syn_state=zero,
                w=jnp.ones((1,), dtype=jnp.float32), pre=jnp.zeros((1,), dtype=jnp.int32),
                post=jnp.zeros((1,), dtype=jnp.int32), exc_mask=jnp.zeros((1,), dtype=bool),
                dt=jnp.float32(50.0), n_neurons=1,
                rule_params={**params, "infusion_rate": infusion}, key=jax.random.PRNGKey(0),
            )
            return step(ctx).j_aux[4]

        return float(jax.jit(jax.grad(occ))(jnp.float32(0.0)))

    assert occupancy_slope("surrogate_zero", 0.0) == 0.0
    assert not np.isfinite(occupancy_slope("exact", 0.0))
    regularized = occupancy_slope("regularized", 1e-3)
    assert np.isfinite(regularized) and regularized > 0.0


# --- JOSS v0.6.0 multiscale modules: 3D probes, Nernst/clamp/NT, JDNA compression ---


def _joss_sample_cell():
    from jaxfne.fields import profile_cell

    edges = np.linspace(1090.0, 290.0, 5)
    return profile_cell(
        soma_z_um=1100.0,
        soma_diam_um=20.0,
        soma_length_um=20.0,
        branches=[{"edges_um": edges, "area_um2": np.full(4, np.pi * 3.0 * 200.0), "diam_um": np.full(4, 3.0)}],
    )


def test_dbc_and_neuropixels_probe_geometry_and_validation():
    from jaxfne.fields import ElectrodeProbe, make_dbc_probe, make_neuropixels_probe

    dbc = make_dbc_probe(n_contacts=8, pitch_um=50.0, tip_z_um=1000.0, angle_deg=0.0)
    assert dbc.positions_um.shape == (8, 3)
    assert np.allclose(dbc.positions_um[:, 0], 0.0)
    assert np.allclose(dbc.positions_um[:, 1], 0.0)
    assert np.allclose(dbc.positions_um[:, 2], 1000.0 - 50.0 * np.arange(8))

    npx = make_neuropixels_probe(n_contacts=8, row_pitch_um=20.0, col_pitch_um=32.0, stagger_um=16.0, angle_deg=30.0)
    assert npx.positions_um.shape == (8, 3)
    assert np.max(np.abs(npx.positions_um[:, 0])) > 10.0

    with pytest.raises(ValueError, match="non-negative|>= 0"):
        ElectrodeProbe(name="bad", positions_um=np.zeros((2, 3)), contact_impedance_mohm=-1.0)
    with pytest.raises(ValueError, match="> 0"):
        ElectrodeProbe(name="bad", positions_um=np.zeros((2, 3)), input_impedance_mohm=0.0)


def test_line_source_matrix_3d_matches_1d_vertical_limit():
    from jaxfne.fields import line_source_matrix, line_source_matrix_3d, make_dbc_probe

    cell = _joss_sample_cell()
    radii = np.array([25.0, 60.0, 110.0])
    cell_xy = np.column_stack([radii, np.zeros_like(radii)])
    probe = make_dbc_probe(n_contacts=10, pitch_um=80.0, tip_z_um=1200.0, angle_deg=0.0)
    m1 = line_source_matrix(cell, probe.positions_um[:, 2], radii_um=radii, sigma_S_m=0.3, min_distance_um=10.0)
    m3 = line_source_matrix_3d(cell, probe, cell_xy_um=cell_xy, sigma_S_m=0.3, min_distance_um=10.0)
    assert np.allclose(m1, m3, rtol=1e-12, atol=1e-12)


def test_apply_probe_impedance_identity_dc_cutoff_and_grad():
    from jaxfne.fields import apply_probe_impedance

    dt_ms = 0.05
    t = jnp.arange(0.0, 200.0, dt_ms)
    sig = jnp.sin(2.0 * jnp.pi * 0.02 * t)

    y0 = apply_probe_impedance(sig, dt_ms, contact_impedance_mohm=0.0, shunt_capacitance_pf=0.0)
    assert np.allclose(np.asarray(y0), np.asarray(sig), atol=1e-7)

    r_e, c_in, r_in = 100.0, 100.0, 1000.0
    g_dc_expected = r_in / (r_e + r_in)
    step = jnp.ones((4000,))
    y_dc = apply_probe_impedance(step, dt_ms, contact_impedance_mohm=r_e, shunt_capacitance_pf=c_in, input_impedance_mohm=r_in)
    assert abs(float(y_dc[-1]) - g_dc_expected) < 1e-4

    tau_eff_s = (r_e * r_in / (r_e + r_in)) * c_in * 1e-6
    f_c_khz = (1.0 / (2.0 * np.pi * tau_eff_s)) * 1e-3
    tt = jnp.arange(0.0, 100.0, 0.01)
    sine_fc = jnp.sin(2.0 * jnp.pi * f_c_khz * tt)
    y_fc = apply_probe_impedance(sine_fc, 0.01, contact_impedance_mohm=r_e, shunt_capacitance_pf=c_in, input_impedance_mohm=r_in)
    amp_ratio = float(jnp.max(jnp.abs(y_fc[-2000:]))) / (g_dc_expected / np.sqrt(2.0))
    assert abs(amp_ratio - 1.0) < 0.03

    def _loss(re_val):
        y = apply_probe_impedance(sig, dt_ms, contact_impedance_mohm=re_val, shunt_capacitance_pf=50.0, input_impedance_mohm=1000.0)
        return jnp.mean(y**2)

    g = float(jax.grad(_loss)(jnp.asarray(10.0)))
    assert np.isfinite(g) and g < 0.0


def test_nernst_ion_pool_and_nt_pool():
    from jaxfne.multiscale import IonPoolSpec, nernst_potential_mV, step_ion_concentration, step_neurotransmitter_pool

    ek = float(nernst_potential_mV(3.5, 140.0, valence=1, temperature_K=310.15))
    ena = float(nernst_potential_mV(145.0, 15.0, valence=1, temperature_K=310.15))
    assert -100.0 < ek < -97.0
    assert 59.0 < ena < 62.0

    with pytest.raises(ValueError, match="non-zero"):
        nernst_potential_mV(3.5, 140.0, valence=0)
    with pytest.raises(ValueError, match="strictly positive"):
        nernst_potential_mV(-1.0, 140.0, valence=1)

    pool = IonPoolSpec(
        ion_name="K+", valence=1, c_rest_mM=3.5, c_other_mM=140.0, is_extracellular=True,
        tau_clear_ms=100.0, flux_scale_mM_per_uA_cm2_ms=0.05,
    )
    c_high, e_high = step_ion_concentration(jnp.asarray(3.5), jnp.asarray(10.0), 10.0, pool)
    c_rel, _ = step_ion_concentration(jnp.asarray(6.0), jnp.asarray(0.0), 10.0, pool)
    assert float(c_high) > 3.5 and float(e_high) > ek
    assert 3.5 < float(c_rel) < 6.0

    nt, r = step_neurotransmitter_pool(jnp.asarray(0.0), jnp.asarray(0.0), jnp.asarray(1.0), 0.5)
    assert float(nt) > 0.0 and 0.0 <= float(r) <= 1.0
    nt2, r2 = step_neurotransmitter_pool(nt, r, jnp.asarray(0.0), 50.0)
    assert float(nt2) < float(nt) and float(r2) < float(r)


def test_voltage_clamp_ohm_law_and_series_resistance_escape():
    from jaxfne.multiscale import ChannelSpec, simulate_voltage_clamp

    v_cmd = jnp.full((400,), -45.0)
    ideal = simulate_voltage_clamp([], v_cmd, 0.1, g_leak_mS_cm2=0.3, e_leak_mV=-65.0, area_cm2=1e-4, r_series_mohm=0.0)
    expected_nA = 0.3 * (-45.0 - (-65.0)) * 1e-4 * 1e3
    assert abs(float(ideal["i_clamp_nA"][-1]) - expected_nA) < 1e-4

    def _init(v, _p):
        return jnp.zeros_like(v)[..., None]

    def _step(g, v, dt, _p):
        inf = jax.nn.sigmoid((v + 30.0) / 6.0)
        return (inf + (g[..., 0] - inf) * jnp.exp(-dt / 1.0))[..., None]

    def _cond(g, _v, _p):
        return 20.0 * g[..., 0]

    ch = [ChannelSpec("Na_simple", 1, 50.0, _init, _step, _cond)]
    vc_step = jnp.where(jnp.arange(400) >= 50, 0.0, -70.0)
    res_ideal = simulate_voltage_clamp(ch, vc_step, 0.05, r_series_mohm=0.0)
    res_rs = simulate_voltage_clamp(ch, vc_step, 0.05, r_series_mohm=15.0)
    assert np.allclose(
        np.asarray(res_rs["i_clamp_nA"]),
        (np.asarray(vc_step) - np.asarray(res_rs["v_m_mV"])) / 15.0,
        atol=1e-4,
    )
    assert float(jnp.min(res_rs["i_channels_nA"]["Na_simple"])) > float(jnp.min(res_ideal["i_channels_nA"]["Na_simple"]))


def test_ion_nernst_hdp_rule_registration_and_zero_gain_reduction():
    from jaxfne.hdp_rule import HDPRuleContext, get_hdp_rule
    from jaxfne.multiscale import ION_NERNST_RULE_NAME, register_ion_nernst_hdp_rule

    desc = register_ion_nernst_hdp_rule()
    assert desc.name == ION_NERNST_RULE_NAME
    reg_desc, step_fn = get_hdp_rule(ION_NERNST_RULE_NAME)
    assert reg_desc.aux_layout == "per_neuron"
    assert reg_desc.theta_targets == ("drive_bias",)

    n = 4
    ctx_zero = HDPRuleContext(
        H=jnp.ones((n,)),
        aux=jnp.stack([jnp.full((n,), 3.5), jnp.zeros((n,))], axis=-1),
        v=jnp.full((n,), -65.0),
        u=jnp.zeros((n,)),
        spikes=jnp.array([1.0, 0.0, 1.0, 0.0]),
        prev_spikes=jnp.zeros((n,)),
        syn_state=jnp.zeros((n,)),
        w=jnp.ones((1,)),
        pre=jnp.array([0], dtype=jnp.int32),
        post=jnp.array([1], dtype=jnp.int32),
        exc_mask=jnp.array([True]),
        dt=jnp.asarray(0.5),
        n_neurons=n,
        rule_params={**reg_desc.default_params, "gain_bias_per_mV": 0.0},
        key=jax.random.PRNGKey(0),
    )
    upd_zero = step_fn(ctx_zero)
    assert np.allclose(np.asarray(upd_zero.j_theta["drive_bias"]), 0.0)
    assert float(upd_zero.j_aux[0, 0]) > 0.0


def test_jdna_compress_roundtrip_and_refusals():
    from jaxfne.jdna import compress_to_jdna, develop, jdna_compression_report, load_canonical_pseudogenome

    base = load_canonical_pseudogenome("canonical-v1-column-1000n")
    tensor = develop(base, seed=0)
    comp = compress_to_jdna(tensor, name="test_roundtrip")
    rep = jdna_compression_report(tensor, comp, dev_seed=0)
    assert rep["compression_kind"] == "structural_statistical_lossy"
    assert rep["total_neurons_match"] is True
    assert rep["max_layer_count_err"] == 0
    assert rep["max_cell_type_fraction_err"] == 0.0
    assert rep["max_prob_err"] == 0.0
    assert rep["max_weight_err"] == 0.0
    assert rep["genome_bytes"] > 0

    with pytest.raises(TypeError, match="NeuronalTensor"):
        compress_to_jdna({"not": "a tensor"})
    with pytest.raises(ValueError, match="fraction_tolerance_margin"):
        compress_to_jdna(tensor, fraction_tolerance_margin=1.5)


def test_joss_showcase_smoke():
    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "examples" / "joss_all_in_one_cortical_circuit.py"
    spec = importlib.util.spec_from_file_location("joss_showcase", script)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    out = mod.run_showcase()
    s = out["summary"]
    assert s["dipole_net_current_max_abs_nA"] == 0.0
    assert s["grad_recovery_rel_err"] < 1e-3
    assert s["jdna_roundtrip"]["max_layer_count_err"] == 0
    assert s["vc_peak_na_rs15_nA"] > s["vc_peak_na_ideal_nA"]
    ht = s["hstate_toggles"]
    assert ht["zero_gain_reduction_max_abs_mV"] < 1e-4
    assert ht["pkpd_w_on_nS"] > ht["pkpd_w_off_nS"] + 0.1
    assert ht["ion_vm_max_diff_mV"] > 1e-3
    assert ht["macro_vm_max_diff_mV"] > 1e-3
