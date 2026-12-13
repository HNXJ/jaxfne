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
            jms.CouplingEdge("fast", "slow", "x", "ff", lambda x, p: x, units_src="mV", units_dst="mV"),
            jms.CouplingEdge("slow", "fast", "y", "fb", lambda x, p: x, units_src="mV", units_dst="mV"),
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
        lambda s, i, d, p: (i.get("u", jnp.array(0.0)) + 0.1 * i.get("fb", jnp.array(0.0)), {"o": s}),
        dt_ms=1.0,
        init_state=jnp.array(0.0, dtype=jnp.float64),
        output_units={"o": "arb"},
        input_units={"u": "arb", "fb": "arb"},
    )
    dst = jms.SubsystemNode(
        "dst",
        lambda s, i, d, p: (0.5 * s + i.get("in", jnp.array(0.0)), {"y": s}),
        dt_ms=1.0,
        init_state=jnp.array(0.0, dtype=jnp.float64),
        output_units={"y": "arb"},
        input_units={"in": "arb"},
    )
    u_imp = jnp.zeros((25,), dtype=jnp.float64).at[1].set(1.0)

    peaks = []
    for d_steps in (0, 5, 12):
        e_ff = jms.CouplingEdge("src", "dst", "o", "in", lambda x, p: x, delay_steps=d_steps, units_src="arb", units_dst="arb")
        _, h = jms.simulate_coupled_system([src, dst], [e_ff], {}, {"src": {"u": u_imp}}, 25, 1.0)
        peaks.append(int(jnp.argmax(h["dst"]["y"])))
    assert peaks[1] - peaks[0] == 5
    assert peaks[2] - peaks[0] == 12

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
