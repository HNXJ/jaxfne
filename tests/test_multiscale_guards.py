"""Guard and numerical-stability tests for ``jaxfne.multiscale``."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne.multiscale as jms


def test_hdp_rule_to_subsystem_node_per_neuron_aux_shape_and_slicing():
    """Per-neuron multi-coord rules allocate expected_aux_shape and slice aux[..., idx]."""
    from jaxfne.hdp_rule import expected_aux_shape, get_hdp_rule

    rule_name = jms.register_ion_nernst_hdp_rule().name
    desc, _ = get_hdp_rule(rule_name)
    n_neurons = 3
    node = jms.hdp_rule_to_subsystem_node("ion_k", rule_name, dt_ms=1.0, n_neurons=n_neurons)

    want_shape = expected_aux_shape(desc, n_neurons=n_neurons, n_edges=1)
    assert node.init_state["aux"].shape == want_shape == (n_neurons, 2)

    spikes = jnp.array([[1.0, 0.0, 0.0]], dtype=node.init_state["H"].dtype)
    st_end, hist = jms.simulate_coupled_system(
        [node],
        [],
        {"ion_k": {"delta_k_mM": 0.25, "gain_bias_per_mV": 0.1}},
        {"ion_k": {"spikes": spikes}},
        1,
        1.0,
        strict_units=False,
    )
    assert hist["ion_k"]["k_out_mM"].shape == (1, n_neurons)
    assert hist["ion_k"]["prev_bias"].shape == (1, n_neurons)
    np.testing.assert_allclose(hist["ion_k"]["k_out_mM"][0], st_end["ion_k"]["aux"][:, 0])
    np.testing.assert_allclose(hist["ion_k"]["prev_bias"][0], st_end["ion_k"]["aux"][:, 1])
    assert float(hist["ion_k"]["k_out_mM"][0, 0]) > float(hist["ion_k"]["k_out_mM"][0, 1])


def test_hdp_rule_to_subsystem_node_single_coord_per_neuron_aux():
    """Single-coord per-neuron rules expose the full (n_neurons,) aux array instead of aux[0]."""
    from jaxfne.hdp_rule import HDPRuleContext, HDPRuleDescriptor, HDPRuleUpdate, is_registered_hdp_rule, register_hdp_rule

    name = "test_single_coord_per_neuron_aux"
    if not is_registered_hdp_rule(name):
        def _step(ctx: HDPRuleContext) -> HDPRuleUpdate:
            return HDPRuleUpdate(dH=jnp.zeros_like(ctx.H), j_aux=ctx.spikes)

        register_hdp_rule(
            HDPRuleDescriptor(
                name=name,
                h_coords=("H",),
                theta_targets=(),
                aux_coords=("trace",),
                aux_layout="per_neuron",
                scope="node",
                b_bounds=(-float("inf"), float("inf")),
                default_params={},
            ),
            _step,
        )

    n_neurons = 4
    node = jms.hdp_rule_to_subsystem_node("single_aux", name, dt_ms=1.0, n_neurons=n_neurons)
    assert node.init_state["aux"].shape == (n_neurons,)

    spikes = jnp.array([[0.0, 2.0, 0.0, 5.0]], dtype=node.init_state["H"].dtype)
    _, hist = jms.simulate_coupled_system(
        [node], [], {}, {"single_aux": {"spikes": spikes}}, 1, 1.0, strict_units=False
    )
    assert hist["single_aux"]["trace"].shape == (1, n_neurons)
    np.testing.assert_allclose(hist["single_aux"]["trace"][0], spikes[0])


def test_simulate_coupled_system_zero_steps_and_missing_coupled_ext_key():
    """n_macro_steps=0 returns empty history without OOB indexing; coupled dst_key probes cleanly."""
    src = jms.SubsystemNode(
        "src",
        lambda s, inp, dt, p: (s + inp["u"], {"o": s + inp["u"]}),
        dt_ms=1.0,
        init_state=jnp.array(0.0, dtype=jnp.float32),
        output_units={"o": "arb"},
        input_units={"u": "arb"},
    )
    dst = jms.SubsystemNode(
        "dst",
        lambda s, inp, dt, p: (s + inp["in"], {"y": inp["in"]}),
        dt_ms=1.0,
        init_state=jnp.array(0.0, dtype=jnp.float32),
        output_units={"y": "arb"},
        input_units={"in": "arb"},
    )
    edge = jms.CouplingEdge("src", "dst", "o", "in", lambda x, p: x, delay_steps=0, units_src="arb", units_dst="arb")

    # Zero-step simulation with zero-length external input
    st0, h0 = jms.simulate_coupled_system(
        [src, dst], [edge], {}, {"src": {"u": jnp.zeros((0,), dtype=jnp.float32)}}, 0, 1.0
    )
    assert h0["src"]["o"].shape == (0,)
    assert h0["dst"]["y"].shape == (0,)
    assert float(st0["src"]) == 0.0

    # Non-zero simulation where dst's coupled key "in" is absent from external_inputs
    u = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32)
    _, h = jms.simulate_coupled_system([src, dst], [edge], {}, {"src": {"u": u}}, 3, 1.0)
    np.testing.assert_allclose(h["dst"]["y"], jnp.array([1.0, 3.0, 6.0], dtype=jnp.float32))


def test_hill_regularized_extreme_concentration_over_eps_no_nan():
    """Regularized Hill value and derivatives stay finite when c_e / c_eps overflows float32."""
    c_e = jnp.asarray(1e30, dtype=jnp.float32)
    ec50 = jnp.asarray(1.0, dtype=jnp.float32)
    hill_n = jnp.asarray(2.0, dtype=jnp.float32)
    e_max = jnp.asarray(1.0, dtype=jnp.float32)

    val = jms.hill_occupancy(c_e, ec50, hill_n, e_max, grad_mode="regularized", c_eps=1e-12)
    assert jnp.isfinite(val)
    np.testing.assert_allclose(float(val), 1.0, rtol=1e-6)

    grads = jax.grad(
        lambda c, ec, n, em: jms.hill_occupancy(c, ec, n, em, grad_mode="regularized", c_eps=1e-12),
        argnums=(0, 1, 2, 3),
    )(c_e, ec50, hill_n, e_max)
    assert all(bool(jnp.isfinite(g)) for g in grads)


def test_hill_occupancy_rejects_bool_and_float32_overflow_after_cast():
    """Reject bool inputs and parameters that overflow/underflow or become non-finite in target dtype."""
    c32 = jnp.asarray(1.0, dtype=jnp.float32)
    with pytest.raises(ValueError, match="bool"):
        jms.hill_occupancy(c32, True, 1.0, 1.0)
    with pytest.raises(ValueError, match="bool"):
        jms.hill_occupancy(c32, 1.0, np.bool_(True), 1.0)
    with pytest.raises(ValueError, match="bool"):
        jms.hill_occupancy(c32, 1.0, 1.0, True)
    with pytest.raises(ValueError, match="bool"):
        jms.hill_occupancy(jnp.asarray(True), 1.0, 1.0, 1.0)

    # Finite in float64, overflows to inf in float32
    with pytest.raises(ValueError, match="ec50"):
        jms.hill_occupancy(c32, 1e40, 1.0, 1.0)
    with pytest.raises(ValueError, match="hill_n"):
        jms.hill_occupancy(c32, 1.0, 1e40, 1.0)
    with pytest.raises(ValueError, match="e_max"):
        jms.hill_occupancy(c32, 1.0, 1.0, 1e40)
    with pytest.raises(ValueError, match="e_max"):
        jms.hill_occupancy(c32, 1.0, 1.0, float("nan"))


def test_hill_occupancy_traced_list_and_mixed_bool_under_jit():
    """Traced elements inside Python lists/tuples work under jax.jit; mixed bool lists are rejected."""
    c32 = jnp.asarray([1.0, 2.0], dtype=jnp.float32)

    out = jax.jit(lambda ec: jms.hill_occupancy(c32, [ec, 1.0], 1.0, 1.0))(jnp.asarray(1.0, dtype=jnp.float32))
    np.testing.assert_allclose(out, jnp.asarray([0.5, 2.0 / 3.0], dtype=jnp.float32), rtol=1e-6)

    with pytest.raises(ValueError, match="bool"):
        jms.hill_occupancy(c32, [True, 1.0], 1.0, 1.0)
    with pytest.raises(ValueError, match="bool"):
        jax.jit(lambda ec: jms.hill_occupancy(c32, [ec, True], 1.0, 1.0))(jnp.asarray(1.0, dtype=jnp.float32))


def test_mechanisms_and_observation_promote_integer_inputs_to_float():
    """Non-floating inputs promote to default float dtype instead of truncating constants to int."""
    # nernst_potential_mV
    e_int = jms.nernst_potential_mV(140, 4, valence=1, temperature_K=310.15)
    e_flt = jms.nernst_potential_mV(140.0, 4.0, valence=1, temperature_K=310.15)
    assert jnp.issubdtype(e_int.dtype, jnp.floating)
    np.testing.assert_allclose(float(e_int), float(e_flt), rtol=1e-6)

    # step_ion_concentration
    pool = jms.IonPoolSpec(
        ion_name="K+", valence=1, c_rest_mM=3.5, c_other_mM=140.0, is_extracellular=True,
        tau_clear_ms=100.0, flux_scale_mM_per_uA_cm2_ms=0.05,
    )
    c_int, e_pool_int = jms.step_ion_concentration(jnp.asarray(4), jnp.asarray(10), 0.5, pool)
    c_flt, e_pool_flt = jms.step_ion_concentration(jnp.asarray(4.0), jnp.asarray(10.0), 0.5, pool)
    assert jnp.issubdtype(c_int.dtype, jnp.floating)
    np.testing.assert_allclose(float(c_int), float(c_flt), rtol=1e-6)
    np.testing.assert_allclose(float(e_pool_int), float(e_pool_flt), rtol=1e-6)

    # step_neurotransmitter_pool
    nt_int, r_int = jms.step_neurotransmitter_pool(jnp.asarray(0), jnp.asarray(0), jnp.asarray(1), 0.5)
    nt_flt, r_flt = jms.step_neurotransmitter_pool(jnp.asarray(0.0), jnp.asarray(0.0), jnp.asarray(1.0), 0.5)
    assert jnp.issubdtype(nt_int.dtype, jnp.floating)
    np.testing.assert_allclose(float(nt_int), float(nt_flt), rtol=1e-6)
    np.testing.assert_allclose(float(r_int), float(r_flt), rtol=1e-6)

    # simulate_voltage_clamp
    vc_int = jms.simulate_voltage_clamp([], jnp.asarray([-65, -45, -45]), 0.1)
    vc_flt = jms.simulate_voltage_clamp([], jnp.asarray([-65.0, -45.0, -45.0]), 0.1)
    assert jnp.issubdtype(vc_int["i_clamp_nA"].dtype, jnp.floating)
    assert bool(jnp.all(jnp.isfinite(vc_int["i_clamp_nA"])))
    np.testing.assert_allclose(vc_int["i_clamp_nA"], vc_flt["i_clamp_nA"], rtol=1e-6)

    # build_conductance_cell_step
    init_fn, step_fn = jms.build_conductance_cell_step((), g_axial_mS_cm2=0.5)
    st_int = init_fn(jnp.asarray(-65), {})
    assert jnp.issubdtype(st_int["v_soma_mV"].dtype, jnp.floating)
    assert jnp.issubdtype(st_int["v_dend_mV"].dtype, jnp.floating)
    st_next, obs_next = step_fn({"v_soma_mV": jnp.asarray(-65), "v_dend_mV": jnp.asarray(-60), "gates": {}}, {}, 0.1, {})
    assert jnp.issubdtype(st_next["v_soma_mV"].dtype, jnp.floating)
    assert jnp.issubdtype(obs_next["i_axial_nA"].dtype, jnp.floating)

    # conserved_dipole_sources
    dip_int = jms.conserved_dipole_sources(jnp.asarray([1, 2, 3]), 0.0005, 0.0012)
    dip_flt = jms.conserved_dipole_sources(jnp.asarray([1.0, 2.0, 3.0]), 0.0005, 0.0012)
    assert jnp.issubdtype(dip_int["dipole_Am"].dtype, jnp.floating)
    np.testing.assert_allclose(dip_int["dipole_Am"], dip_flt["dipole_Am"], rtol=1e-6)

    # laminar_csd_from_dipole
    phi_int, _, _ = jms.laminar_csd_from_dipole(
        jnp.asarray([1, 2]), dz_bin_m=1e-4, n_bins=10, idx_soma=2, idx_dend=7, column_area_m2=1e-6
    )
    phi_flt, _, _ = jms.laminar_csd_from_dipole(
        jnp.asarray([1.0, 2.0]), dz_bin_m=1e-4, n_bins=10, idx_soma=2, idx_dend=7, column_area_m2=1e-6
    )
    assert jnp.issubdtype(phi_int.dtype, jnp.floating)
    np.testing.assert_allclose(phi_int, phi_flt, rtol=1e-6)

    # population_dipole_from_psp
    pop_int = jms.population_dipole_from_psp(jnp.asarray([1, 2, 3]), 1e-9, jnp.asarray([0, 0, 1]))
    pop_flt = jms.population_dipole_from_psp(jnp.asarray([1.0, 2.0, 3.0]), 1e-9, jnp.asarray([0.0, 0.0, 1.0]))
    assert jnp.issubdtype(pop_int["dipole_Am"].dtype, jnp.floating)
    np.testing.assert_allclose(pop_int["dipole_Am"], pop_flt["dipole_Am"], rtol=1e-6)


def test_combine_multiscale_eeg_validates_shapes_and_nonempty():
    """combine_multiscale_eeg rejects empty dipoles, mismatched pos/ori counts, and bad dipole shapes."""
    pos = jnp.array([[0.0, 0.0, 0.07], [0.03, 0.0, 0.07]])
    ori = jnp.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    sens = jnp.array([[0.0, 0.0, 0.09], [0.05, 0.0, 0.075]])
    d = jnp.ones((5,))

    with pytest.raises(ValueError, match="non-empty"):
        jms.combine_multiscale_eeg([], pos[:0], ori[:0], sens, [])

    with pytest.raises(ValueError, match="positions_m"):
        jms.combine_multiscale_eeg([d, d], pos[:1], ori, sens, ["physical_dipolar", "neural_mass_dipole_proxy"])

    with pytest.raises(ValueError, match="orientations"):
        jms.combine_multiscale_eeg([d, d], pos, ori[:1], sens, ["physical_dipolar", "neural_mass_dipole_proxy"])

    with pytest.raises(ValueError, match="1-D"):
        jms.combine_multiscale_eeg([jnp.ones((5, 2))], pos[:1], ori[:1], sens, ["physical_dipolar"])

    with pytest.raises(ValueError, match="matching 1-D"):
        jms.combine_multiscale_eeg([d, jnp.ones((4,))], pos, ori, sens, ["physical_dipolar", "neural_mass_dipole_proxy"])


def test_onesided_psd_and_bandpower_rejects_non_1d():
    """onesided_psd_and_bandpower rejects 0-D and 2-D arrays."""
    with pytest.raises(ValueError, match="1-D"):
        jms.onesided_psd_and_bandpower(jnp.asarray(1.0), dt_s=0.01, f_lo_hz=1.0, f_hi_hz=10.0)
    with pytest.raises(ValueError, match="1-D"):
        jms.onesided_psd_and_bandpower(jnp.ones((10, 2)), dt_s=0.01, f_lo_hz=1.0, f_hi_hz=10.0)


def test_laminar_csd_from_dipole_validates_shape_and_dz():
    """laminar_csd_from_dipole rejects bad ndim, empty time axis, and non-positive/non-finite dz_bin_m."""
    with pytest.raises(ValueError, match="1-D or 2-D"):
        jms.laminar_csd_from_dipole(jnp.asarray(1.0), dz_bin_m=1e-4, n_bins=10, idx_soma=2, idx_dend=7)
    with pytest.raises(ValueError, match="1-D or 2-D"):
        jms.laminar_csd_from_dipole(jnp.ones((2, 3, 4)), dz_bin_m=1e-4, n_bins=10, idx_soma=2, idx_dend=7)
    with pytest.raises(ValueError, match="at least 1"):
        jms.laminar_csd_from_dipole(jnp.zeros((0,)), dz_bin_m=1e-4, n_bins=10, idx_soma=2, idx_dend=7)
    for bad_dz in (0.0, -1e-4, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="dz_bin_m"):
            jms.laminar_csd_from_dipole(
                jnp.ones((4,)), dz_bin_m=bad_dz, n_bins=10, idx_soma=2, idx_dend=7, column_area_m2=1e-6
            )
