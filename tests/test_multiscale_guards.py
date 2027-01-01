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


def test_laminar_csd_field_matches_negative_potential_gradient():
    """laminar_csd_from_dipole returns E = -dphi/dz (V/m), not the Poisson residual."""
    dz = 1e-4
    area = 1e-6
    sigma = 0.3
    i_ax = jnp.ones((3,), dtype=jnp.float32) * 2.0
    phi_v, field_vm, info = jms.laminar_csd_from_dipole(
        i_ax, dz_bin_m=dz, n_bins=21, idx_soma=5, idx_dend=15, sigma_S_m=sigma, column_area_m2=area
    )
    assert info["field_units"] == "V/m"
    assert field_vm.shape == phi_v.shape
    expected_e = -(2.0 * 1e-9) / (sigma * area)
    np.testing.assert_allclose(field_vm[:, 6:15], expected_e, rtol=1e-5)
    np.testing.assert_allclose(field_vm, -np.gradient(np.asarray(phi_v), dz, axis=-1), rtol=1e-5, atol=1e-9)


def test_laminar_csd_forwards_float64_and_rejects_nonfinite_earlier_step():
    """Forward float64 precision to Poisson solver and reject NaN/Inf before the last time step."""
    for bad_val in (float("nan"), float("inf")):
        i_ax = jnp.array([bad_val, 1.0], dtype=jnp.float32)
        with pytest.raises(ValueError, match="finite"):
            jms.laminar_csd_from_dipole(i_ax, dz_bin_m=1e-4, n_bins=10, idx_soma=2, idx_dend=7, column_area_m2=1e-6)

    if jax.config.read("jax_enable_x64"):
        i_ax64 = jnp.array([1.0, 2.0], dtype=jnp.float64)
        phi64, field64, info64 = jms.laminar_csd_from_dipole(
            i_ax64, dz_bin_m=1e-4, n_bins=10, idx_soma=2, idx_dend=7, column_area_m2=1e-6
        )
        assert info64["precision"] == "float64"
        assert phi64.dtype == jnp.float64
        assert field64.dtype == jnp.float64


def test_laminar_csd_guards_area_bool_indices_and_volume_overflow():
    """Reject non-finite/non-positive/bool column_area_m2, bool indices, and volume overflow/underflow."""
    i_ax = jnp.ones((4,), dtype=jnp.float32)
    for bad_area in (0.0, -1e-6, float("nan"), float("inf"), True, np.bool_(True)):
        with pytest.raises(ValueError, match="column_area_m2"):
            jms.laminar_csd_from_dipole(i_ax, dz_bin_m=1e-4, n_bins=10, idx_soma=2, idx_dend=7, column_area_m2=bad_area)

    with pytest.raises(ValueError, match="dz_bin_m"):
        jms.laminar_csd_from_dipole(i_ax, dz_bin_m=True, n_bins=10, idx_soma=2, idx_dend=7)
    with pytest.raises(ValueError, match="bool"):
        jms.laminar_csd_from_dipole(i_ax, dz_bin_m=1e-4, n_bins=10, idx_soma=False, idx_dend=7)
    with pytest.raises(ValueError, match="bool"):
        jms.laminar_csd_from_dipole(i_ax, dz_bin_m=1e-4, n_bins=10, idx_soma=2, idx_dend=True)
    with pytest.raises(ValueError, match="bool"):
        jms.laminar_csd_from_dipole(i_ax, dz_bin_m=1e-4, n_bins=10, idx_soma=2, idx_dend=np.bool_(True))

    # Overflow/underflow of column_area_m2 * dz_bin_m in float32 target dtype
    for bad_area, bad_dz in ((1e-25, 1e-25), (1e20, 1e20), (1e200, 1e200)):
        with pytest.raises(ValueError, match="column_area_m2 \\* dz_bin_m|CSD scale"):
            jms.laminar_csd_from_dipole(
                i_ax, dz_bin_m=bad_dz, n_bins=10, idx_soma=2, idx_dend=7, column_area_m2=bad_area
            )


def test_onesided_psd_guards_dt_bands_and_complex_signal():
    """Reject non-finite/non-positive/bool dt_s, invalid bands, and complex signals."""
    sig = jnp.ones((8,), dtype=jnp.float32)
    for bad_dt in (0.0, -0.01, float("nan"), float("inf"), True, np.bool_(True)):
        with pytest.raises(ValueError, match="dt_s"):
            jms.onesided_psd_and_bandpower(sig, dt_s=bad_dt, f_lo_hz=1.0, f_hi_hz=10.0)
    for lo, hi in (
        (float("nan"), 10.0),
        (1.0, float("nan")),
        (float("inf"), float("inf")),
        (-float("inf"), 10.0),
        (10.0, 5.0),
        (False, 10.0),
        (1.0, True),
    ):
        with pytest.raises(ValueError, match="f_lo_hz|f_hi_hz"):
            jms.onesided_psd_and_bandpower(sig, dt_s=0.01, f_lo_hz=lo, f_hi_hz=hi)
    with pytest.raises(ValueError, match="complex|real"):
        jms.onesided_psd_and_bandpower(np.array([1.0 + 2.0j, 3.0 - 1.0j, 0.0, 1.0]), dt_s=0.01, f_lo_hz=1.0, f_hi_hz=10.0)
    with pytest.raises(ValueError, match="complex|real"):
        jms.onesided_psd_and_bandpower(jnp.array([1.0 + 1.0j, 2.0, 3.0, 4.0]), dt_s=0.01, f_lo_hz=1.0, f_hi_hz=10.0)


def test_population_dipole_from_psp_guards_bool_and_shapes():
    """Reject bool scale/orientation, non-scalar scale, and non-1D orientation_vec."""
    psp = jnp.ones((4,), dtype=jnp.float32)
    ori = jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32)
    for bad_scale in (True, np.bool_(True), jnp.asarray(True)):
        with pytest.raises(ValueError, match="bool"):
            jms.population_dipole_from_psp(psp, bad_scale, ori)
    with pytest.raises(ValueError, match="scalar"):
        jms.population_dipole_from_psp(psp, jnp.array([1.0, 2.0], dtype=jnp.float32), ori)
    for bad_ori in (np.array([True, False, False]), [True, 0.0, 0.0]):
        with pytest.raises(ValueError, match="bool"):
            jms.population_dipole_from_psp(psp, 1e-9, bad_ori)
    for bad_ori in (1.0, np.ones((2, 3), dtype=np.float32)):
        with pytest.raises(ValueError, match="1-D"):
            jms.population_dipole_from_psp(psp, 1e-9, bad_ori)


def test_conserved_dipole_sources_guards_bool_and_nonfinite_depths():
    """Reject non-finite and bool depths, both eagerly and with traced current under jax.jit."""
    i_ax = jnp.ones((4,), dtype=jnp.float32)
    for bad_z in (float("nan"), float("inf"), -float("inf"), True, np.bool_(True), jnp.asarray(False)):
        with pytest.raises(ValueError, match="finite|bool"):
            jms.conserved_dipole_sources(i_ax, bad_z, 1e-4)
        with pytest.raises(ValueError, match="finite|bool"):
            jms.conserved_dipole_sources(i_ax, 0.0, bad_z)
    with pytest.raises(ValueError, match="finite"):
        jms.conserved_dipole_sources(i_ax, float("inf"), float("inf"))
    with pytest.raises(ValueError, match="finite"):
        jax.jit(lambda x: jms.conserved_dipole_sources(x, float("nan"), 1e-4)["dipole_Am"])(i_ax)


@pytest.mark.parametrize("param", ["dz_bin_m", "column_area_m2", "dt_s", "f_lo_hz", "f_hi_hz"])
def test_observation_scalars_reject_huge_int_as_value_error(param: str):
    """Huge Python ints (e.g. 10**400) raise ValueError, not OverflowError, on scalar float parameters."""
    huge = 10**400
    if param in ("dz_bin_m", "column_area_m2"):
        kw = dict(dz_bin_m=1e-4, n_bins=10, idx_soma=2, idx_dend=7, column_area_m2=1e-6)
        kw[param] = huge
        with pytest.raises(ValueError, match=param):
            jms.laminar_csd_from_dipole(jnp.ones((4,), dtype=jnp.float32), **kw)
    else:
        kw = dict(dt_s=0.01, f_lo_hz=1.0, f_hi_hz=10.0)
        kw[param] = huge
        with pytest.raises(ValueError, match=param):
            jms.onesided_psd_and_bandpower(jnp.ones((8,), dtype=jnp.float32), **kw)


def _dummy_channel(name: str = "ch") -> jms.ChannelSpec:
    return jms.ChannelSpec(
        name=name,
        n_gates=1,
        e_rev_mV=0.0,
        init_gates=lambda v, p: jnp.zeros(v.shape + (1,), dtype=v.dtype),
        step_gates=lambda g, v, dt, p: g,
        conductance=lambda g, v, p: jnp.zeros_like(v),
    )


def test_step_kinetic_synapse_promotes_ints_and_validates_params():
    """step_kinetic_synapse handles Python scalars/ints without truncation and validates params."""
    out_py = jms.step_kinetic_synapse(0, 0, 1, 1.5, 0.25, v_half_mV=-0.5, slope_mV=2.5)
    out_flt = jms.step_kinetic_synapse(jnp.asarray(0.0), jnp.asarray(0.0), 1.0, 1.5, 0.25, v_half_mV=-0.5, slope_mV=2.5)
    assert jnp.issubdtype(out_py.dtype, jnp.floating)
    np.testing.assert_allclose(float(out_py), float(out_flt), rtol=1e-6)

    # Negative finite slope_mV is valid (inverted activation curve)
    out_neg_slope = jms.step_kinetic_synapse(0.0, 0.0, 1.0, 1.5, 0.25, v_half_mV=-0.5, slope_mV=-2.5)
    assert bool(jnp.isfinite(out_neg_slope))

    # Zero/non-finite/bool slope and negative/non-finite/bool rates and dt
    for bad in (0.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="slope_mV|boolean"):
            jms.step_kinetic_synapse(0.1, 0.0, 0.1, 1.0, 0.2, slope_mV=bad)
    for bad in (-0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="alpha_per_ms|boolean"):
            jms.step_kinetic_synapse(0.1, 0.0, 0.1, bad, 0.2)
        with pytest.raises(ValueError, match="beta_per_ms|boolean"):
            jms.step_kinetic_synapse(0.1, 0.0, 0.1, 1.0, bad)
        with pytest.raises(ValueError, match="dt_ms|boolean"):
            jms.step_kinetic_synapse(0.1, 0.0, bad, 1.0, 0.2)

    # Fixed invalid params are rejected inside jax.jit too
    with pytest.raises(ValueError, match="slope_mV"):
        jax.jit(lambda s: jms.step_kinetic_synapse(s, 0.0, 0.1, 1.0, 0.2, slope_mV=0.0))(jnp.asarray(0.1))

    # Traced parameters work cleanly under jax.jit
    traced = jax.jit(lambda s, dt, a, b, sl: jms.step_kinetic_synapse(s, 0.0, dt, a, b, slope_mV=sl))(
        jnp.asarray(0.1), jnp.asarray(0.5), jnp.asarray(1.0), jnp.asarray(0.25), jnp.asarray(5.0)
    )
    assert bool(jnp.isfinite(traced))


def test_nernst_and_ion_pool_validation_and_jit_safety():
    """nernst_potential_mV and IonPoolSpec reject bool/non-finite/bad valence and stay JIT/tracer-safe."""
    # Fixed negative/zero/non-finite concentrations must raise under jax.jit (all-fixed and mixed)
    for bad in (-1.0, 0.0, float("nan"), float("inf"), 1e40):
        with pytest.raises(ValueError, match="c_out_mM"):
            jax.jit(lambda: jms.nernst_potential_mV(bad, 140.0, valence=1))()
        with pytest.raises(ValueError, match="c_in_mM"):
            jax.jit(lambda x: jms.nernst_potential_mV(x, bad, valence=1))(jnp.asarray(3.5))

    # Bool concentrations and temperature
    with pytest.raises(ValueError, match="bool"):
        jms.nernst_potential_mV(True, 140.0)
    with pytest.raises(ValueError, match="bool"):
        jms.nernst_potential_mV(3.5, 140.0, temperature_K=True)

    # Bad valence: bool, float, zero
    for bad_z in (True, False, np.bool_(True), 1.0, 1.5, 0):
        with pytest.raises(ValueError, match="valence"):
            jms.nernst_potential_mV(3.5, 140.0, valence=bad_z)  # type: ignore[arg-type]

    # Bad temperature_K eagerly and under jit
    for bad_t in (0.0, -10.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="temperature_K"):
            jms.nernst_potential_mV(3.5, 140.0, temperature_K=bad_t)
        with pytest.raises(ValueError, match="temperature_K"):
            jax.jit(lambda: jms.nernst_potential_mV(3.5, 140.0, temperature_K=bad_t))()

    # Traced temperature_K works under jit and grad
    t0 = jnp.asarray(310.15)
    e_jit = jax.jit(lambda t: jms.nernst_potential_mV(3.5, 140.0, temperature_K=t))(t0)
    e_eager = jms.nernst_potential_mV(3.5, 140.0, temperature_K=310.15)
    np.testing.assert_allclose(e_jit, e_eager, rtol=1e-6)
    g_t = jax.grad(lambda t: jms.nernst_potential_mV(145.0, 15.0, temperature_K=t))(t0)
    assert bool(jnp.isfinite(g_t)) and float(g_t) > 0.0

    # IonPoolSpec validation
    base = dict(
        ion_name="K+",
        valence=1,
        c_rest_mM=3.5,
        c_other_mM=140.0,
        is_extracellular=True,
        tau_clear_ms=100.0,
        flux_scale_mM_per_uA_cm2_ms=-0.05,  # negative finite flux scale is valid
    )
    assert jms.IonPoolSpec(**base).flux_scale_mM_per_uA_cm2_ms == -0.05

    for bad_z in (True, False, np.bool_(True), 1.0, 2.5, 0):
        with pytest.raises(ValueError, match="valence"):
            jms.IonPoolSpec(**{**base, "valence": bad_z})  # type: ignore[arg-type]
    for field_name in ("c_rest_mM", "c_other_mM", "c_min_mM", "tau_clear_ms", "temperature_K"):
        for bad_v in (0.0, -1.0, float("nan"), float("inf"), True):
            with pytest.raises(ValueError, match=field_name):
                jms.IonPoolSpec(**{**base, field_name: bad_v})  # type: ignore[arg-type]
    for bad_f in (float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="flux_scale"):
            jms.IonPoolSpec(**{**base, "flux_scale_mM_per_uA_cm2_ms": bad_f})  # type: ignore[arg-type]


def test_build_conductance_cell_step_validates_params_channels_and_dt():
    """build_conductance_cell_step validates scalar params, unique channel names, and step dt_ms."""
    for kw in ("c_m_uF_cm2", "c_m_d_uF_cm2", "area_cm2", "surrogate_beta"):
        for bad in (0.0, -1.0, float("nan"), float("inf"), True):
            with pytest.raises(ValueError, match=kw):
                jms.build_conductance_cell_step((), **{kw: bad})  # type: ignore[arg-type]
    for kw in ("g_leak_mS_cm2", "g_leak_d_mS_cm2", "g_axial_mS_cm2"):
        for bad in (-0.1, float("nan"), float("inf"), True):
            with pytest.raises(ValueError, match=kw):
                jms.build_conductance_cell_step((), **{kw: bad})  # type: ignore[arg-type]
    for kw in ("e_leak_mV", "e_leak_d_mV", "spike_thresh_mV"):
        for bad in (float("nan"), float("inf"), True):
            with pytest.raises(ValueError, match=kw):
                jms.build_conductance_cell_step((), **{kw: bad})  # type: ignore[arg-type]

    # Duplicate channel names rejected
    ch = _dummy_channel("dup")
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        jms.build_conductance_cell_step((ch, ch))

    # dt_ms <= 0 / non-finite / bool rejected in step_fn (eagerly and fixed under jit)
    for integrator in ("semi_implicit", "exponential_midpoint"):
        for g_ax in (0.0, 0.5):
            init_fn, step_fn = jms.build_conductance_cell_step((), g_axial_mS_cm2=g_ax, integrator=integrator)
            st = init_fn(jnp.asarray(-65.0), {})
            for bad_dt in (0.0, -0.1, float("nan"), float("inf"), True):
                with pytest.raises(ValueError, match="dt_ms"):
                    step_fn(st, {}, bad_dt, {})  # type: ignore[arg-type]
            with pytest.raises(ValueError, match="dt_ms"):
                jax.jit(lambda s: step_fn(s, {}, 0.0, {}))(st)
            st_n, obs_n = jax.jit(lambda s, dt: step_fn(s, {}, dt, {}))(st, jnp.asarray(0.1))
            assert bool(jnp.isfinite(st_n["v_soma_mV"]))
            assert bool(jnp.isfinite(obs_n["spike_rate_hz"]))


def test_simulate_voltage_clamp_validates_params_channels_and_g_clamp():
    """simulate_voltage_clamp validates scalar params, unique channels, and finite g_clamp/r_s."""
    v_cmd = jnp.asarray([-65.0, -45.0])
    for kw in ("c_m_uF_cm2", "area_cm2"):
        for bad in (0.0, -1.0, float("nan"), float("inf"), True):
            with pytest.raises(ValueError, match=kw):
                jms.simulate_voltage_clamp([], v_cmd, 0.1, **{kw: bad})  # type: ignore[arg-type]
    for bad in (0.0, -0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="dt_ms"):
            jms.simulate_voltage_clamp([], v_cmd, bad)  # type: ignore[arg-type]
    for kw in ("r_series_mohm", "g_leak_mS_cm2"):
        for bad in (-0.1, float("nan"), float("inf"), True):
            with pytest.raises(ValueError, match=kw):
                jms.simulate_voltage_clamp([], v_cmd, 0.1, **{kw: bad})  # type: ignore[arg-type]
    for bad in (float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="e_leak_mV"):
            jms.simulate_voltage_clamp([], v_cmd, 0.1, e_leak_mV=bad)  # type: ignore[arg-type]

    ch = _dummy_channel("dup_vc")
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        jms.simulate_voltage_clamp([ch, ch], v_cmd, 0.1)

    if not jax.config.read("jax_enable_x64"):
        # g_clamp overflows to inf in float32
        with pytest.raises(ValueError, match="g_clamp"):
            jms.simulate_voltage_clamp([], v_cmd, 0.1, r_series_mohm=1e-38, area_cm2=1e-4)
        # r_s underflows to 0.0 in float32 when not ideal
        with pytest.raises(ValueError, match="g_clamp|r_series_mohm"):
            jms.simulate_voltage_clamp([], v_cmd, 0.1, r_series_mohm=1e-46, area_cm2=1e-4)
        # r_s overflows to inf in float32
        with pytest.raises(ValueError, match="g_clamp|r_series_mohm"):
            jms.simulate_voltage_clamp([], v_cmd, 0.1, r_series_mohm=1e40, area_cm2=1e-4)


def test_register_ion_nernst_hdp_rule_collision_tracer_temp_and_tau_guard():
    """register_ion_nernst_hdp_rule rejects collisions, keeps temperature_K tracer-safe, and guards tau_k_ms."""
    from jaxfne.hdp_rule import (
        HDPRuleContext,
        HDPRuleDescriptor,
        HDPRuleUpdate,
        get_hdp_rule,
        is_registered_hdp_rule,
        register_hdp_rule,
    )

    desc = jms.register_ion_nernst_hdp_rule()
    # Idempotent when registering the same ion-nernst rule again
    assert jms.register_ion_nernst_hdp_rule() == desc

    # Collision with an unrelated rule name must raise
    with pytest.raises(ValueError, match="already registered"):
        jms.register_ion_nernst_hdp_rule("trace_stdp")

    # Collision with a different step_fn carrying an identical descriptor must raise
    collide_name = "test_ion_nernst_collide_same_desc"
    if not is_registered_hdp_rule(collide_name):
        fake_desc = HDPRuleDescriptor(
            name=collide_name,
            h_coords=desc.h_coords,
            theta_targets=desc.theta_targets,
            aux_coords=desc.aux_coords,
            aux_layout=desc.aux_layout,
            scope=desc.scope,
            b_bounds=desc.b_bounds,
            default_params=dict(desc.default_params),
        )
        register_hdp_rule(fake_desc, lambda ctx: HDPRuleUpdate(dH=jnp.zeros_like(ctx.H)))
    with pytest.raises(ValueError, match="already registered"):
        jms.register_ion_nernst_hdp_rule(collide_name)

    reg_desc, step_fn = get_hdp_rule(desc.name)

    def _run(temp_k, tau_k):
        n = 2
        ctx = HDPRuleContext(
            H=jnp.ones((n,)),
            aux=jnp.stack([jnp.full((n,), 3.5), jnp.zeros((n,))], axis=-1),
            v=jnp.full((n,), -65.0),
            u=jnp.zeros((n,)),
            spikes=jnp.array([1.0, 0.0]),
            prev_spikes=jnp.zeros((n,)),
            syn_state=jnp.zeros((n,)),
            w=jnp.ones((1,)),
            pre=jnp.array([0], dtype=jnp.int32),
            post=jnp.array([1], dtype=jnp.int32),
            exc_mask=jnp.array([True]),
            dt=jnp.asarray(0.5),
            n_neurons=n,
            rule_params={
                **reg_desc.default_params,
                "gain_bias_per_mV": 1.0,
                "temperature_K": temp_k,
                "tau_k_ms": tau_k,
            },
            key=jax.random.PRNGKey(0),
        )
        return step_fn(ctx).j_theta["drive_bias"][0]

    # Traced temperature_K works under jit and grad
    val = jax.jit(lambda t: _run(t, 500.0))(jnp.asarray(310.15))
    grad_t = jax.grad(lambda t: _run(t, 500.0))(jnp.asarray(310.15))
    assert bool(jnp.isfinite(val)) and float(val) > 0.0
    assert bool(jnp.isfinite(grad_t)) and float(grad_t) > 0.0

    # tau_k_ms <= 0 / non-finite / bool rejected eagerly and under jit
    for bad_tau in (0.0, -5.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="tau_k_ms"):
            _run(310.15, bad_tau)
        with pytest.raises(ValueError, match="tau_k_ms"):
            jax.jit(lambda: _run(310.15, bad_tau))()


def test_mechanisms_reject_overflow_ints_complex_and_denom_underflow():
    """Guard against huge ints (10**400), complex values, and rs*area underflow to zero."""
    huge_int = 10**400
    base = dict(
        ion_name="K+",
        valence=1,
        c_rest_mM=3.5,
        c_other_mM=140.0,
        is_extracellular=True,
        tau_clear_ms=100.0,
        flux_scale_mM_per_uA_cm2_ms=0.05,
    )

    # 1. _require_finite_scalar: huge int and complex array
    with pytest.raises(ValueError, match="c_rest_mM"):
        jms.IonPoolSpec(**{**base, "c_rest_mM": huge_int})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="c_rest_mM"):
        jms.IonPoolSpec(**{**base, "c_rest_mM": np.asarray(3.5 + 1j)})  # type: ignore[arg-type]

    # 2. _require_valence: huge int (OverflowError or non-finite z * F)
    with pytest.raises(ValueError, match="valence"):
        jms.IonPoolSpec(**{**base, "valence": huge_int})
    with pytest.raises(ValueError, match="valence"):
        jms.nernst_potential_mV(3.5, 140.0, valence=huge_int)

    # 3. _check_fixed_array & nernst_potential_mV: complex and huge int
    with pytest.raises(ValueError, match="temperature_K"):
        jms.nernst_potential_mV(3.5, 140.0, temperature_K=310.15 + 10j)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="c_out_mM"):
        jms.nernst_potential_mV(3.5 + 1j, 140.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="c_in_mM"):
        jms.nernst_potential_mV(3.5, 140.0 + 1j)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="c_out_mM"):
        jms.nernst_potential_mV(huge_int, 140.0)
    with pytest.raises(ValueError, match="slope_mV"):
        jms.step_kinetic_synapse(0.1, 0.0, 0.1, 1.0, 0.2, slope_mV=5.0 + 1j)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="alpha_per_ms"):
        jms.step_kinetic_synapse(0.1, 0.0, 0.1, huge_int, 0.2)

    # 4. simulate_voltage_clamp: rs_val * area_val underflows to 0.0 in float64
    v_cmd = jnp.asarray([-65.0, -45.0])
    with pytest.raises(ValueError, match="g_clamp|r_series_mohm"):
        jms.simulate_voltage_clamp([], v_cmd, 0.1, r_series_mohm=1e-200, area_cm2=1e-200)


def test_hdp_rule_to_subsystem_node_preserves_inhibitory_sign_and_clips_bounds():
    """Inhibitory edges stay strictly negative and obey w_bounds/h_bounds/b_bounds and theta_targets."""
    import jaxfne.hdp_rules_pkpd  # noqa: F401
    from jaxfne.hdp_rule import HDPRuleContext, HDPRuleDescriptor, HDPRuleUpdate, get_hdp_rule, is_registered_hdp_rule, register_hdp_rule

    desc, _ = get_hdp_rule("pkpd_modulation")
    node_hi = jms.hdp_rule_to_subsystem_node(
        "pk_hi",
        "pkpd_modulation",
        dt_ms=2.0,
        init_w=jnp.array([-3.0], dtype=jnp.float32),
        exc_mask=jnp.array([False]),
    )
    inf_hi = jnp.full((20,), 50.0, dtype=jnp.float32)
    _, hist_hi = jms.simulate_coupled_system(
        [node_hi],
        [],
        {"pk_hi": {"k_e0_per_s": 20.0, "ec50": 0.01, "gain_w": 100.0}},
        {"pk_hi": {"infusion_rate": inf_hi}},
        20,
        2.0,
        strict_units=False,
    )
    w_hi = np.asarray(hist_hi["pk_hi"]["w_mean"])
    assert np.all(w_hi < 0.0)
    np.testing.assert_allclose(w_hi[-1], -desc.w_bounds[1], rtol=1e-6)

    node_lo = jms.hdp_rule_to_subsystem_node(
        "pk_lo",
        "pkpd_modulation",
        dt_ms=2.0,
        init_w=jnp.array([-1e-6], dtype=jnp.float32),
        exc_mask=jnp.array([False]),
    )
    _, hist_lo = jms.simulate_coupled_system(
        [node_lo],
        [],
        {"pk_lo": {"k_e0_per_s": 20.0, "ec50": 0.01, "gain_w": 1.0}},
        {"pk_lo": {"infusion_rate": inf_hi[:5]}},
        5,
        2.0,
        strict_units=False,
    )
    w_lo = np.asarray(hist_lo["pk_lo"]["w_mean"])
    assert np.all(w_lo < 0.0)
    np.testing.assert_allclose(w_lo[-1], -desc.w_bounds[0], rtol=1e-6)

    # Verify h_bounds and b_bounds clipping
    clip_name = "test_coupling_clip_bounds_rule"
    if not is_registered_hdp_rule(clip_name):
        def _clip_step(ctx: HDPRuleContext) -> HDPRuleUpdate:
            return HDPRuleUpdate(
                dH=jnp.zeros_like(ctx.H),
                jH=jnp.full_like(ctx.H, 100.0),
                j_theta={"drive_bias": jnp.full((ctx.n_neurons,), 100.0, dtype=ctx.H.dtype)},
            )

        register_hdp_rule(
            HDPRuleDescriptor(
                name=clip_name,
                h_coords=("H",),
                theta_targets=("drive_bias",),
                h_bounds=(0.5, 2.5),
                b_bounds=(-1.0, 3.0),
                default_params={},
            ),
            _clip_step,
        )
    clip_node = jms.hdp_rule_to_subsystem_node("clip", clip_name, dt_ms=1.0, n_neurons=2)
    _, h_clip = jms.simulate_coupled_system([clip_node], [], {}, {}, 1, 1.0, strict_units=False)
    np.testing.assert_allclose(float(h_clip["clip"]["H_mean"][0]), 2.5, rtol=1e-6)
    np.testing.assert_allclose(float(h_clip["clip"]["drive_bias_mean"][0]), 3.0, rtol=1e-6)

    # Verify undeclared theta_targets rejected
    bad_name = "test_coupling_undeclared_theta_rule"
    if not is_registered_hdp_rule(bad_name):
        def _bad_step(ctx: HDPRuleContext) -> HDPRuleUpdate:
            return HDPRuleUpdate(
                dH=jnp.zeros_like(ctx.H),
                j_theta={"drive_bias": jnp.ones((ctx.n_neurons,), dtype=ctx.H.dtype)},
            )

        register_hdp_rule(
            HDPRuleDescriptor(
                name=bad_name,
                h_coords=("H",),
                theta_targets=("edge_weight",),
                default_params={},
            ),
            _bad_step,
        )
    bad_node = jms.hdp_rule_to_subsystem_node("bad", bad_name, dt_ms=1.0, n_neurons=1)
    with pytest.raises(ValueError, match="undeclared theta_targets"):
        jms.simulate_coupled_system([bad_node], [], {}, {}, 1, 1.0, strict_units=False)


def test_simulate_coupled_system_external_inputs_and_reverse_delayed_probe():
    """Validate external_inputs keys/ndim/length and probe delayed edges regardless of topo order."""
    n_a = jms.SubsystemNode(
        "a",
        lambda s, inp, dt, p: (s + inp["from_b"], {"y": inp["from_b"]}),
        dt_ms=1.0,
        init_state=jnp.array(0.0, dtype=jnp.float32),
        output_units={"y": "arb"},
        input_units={"from_b": "arb"},
    )
    n_b = jms.SubsystemNode(
        "b",
        lambda s, inp, dt, p: (inp["u"], {"z": inp["u"]}),
        dt_ms=1.0,
        init_state=jnp.array(0.0, dtype=jnp.float32),
        output_units={"z": "arb"},
        input_units={"u": "arb"},
    )
    edge_ba = jms.CouplingEdge("b", "a", "z", "from_b", lambda x, p: x, delay_steps=1, units_src="arb", units_dst="arb")

    # Unknown node key
    with pytest.raises(ValueError, match="unknown"):
        jms.simulate_coupled_system([n_b], [], {}, {"ghost": {"u": jnp.ones((3,), dtype=jnp.float32)}}, 3, 1.0)
    # 0-D array
    with pytest.raises(ValueError, match="ndim|1-D"):
        jms.simulate_coupled_system([n_b], [], {}, {"b": {"u": jnp.array(1.0, dtype=jnp.float32)}}, 3, 1.0)
    # Short array (would silently clamp to arr[-1] under JAX indexing)
    with pytest.raises(ValueError, match="n_macro_steps"):
        jms.simulate_coupled_system([n_b], [], {}, {"b": {"u": jnp.ones((2,), dtype=jnp.float32)}}, 4, 1.0)
    # Long array
    with pytest.raises(ValueError, match="n_macro_steps"):
        jms.simulate_coupled_system([n_b], [], {}, {"b": {"u": jnp.ones((5,), dtype=jnp.float32)}}, 3, 1.0)

    # Delayed edge where src ("b") follows dst ("a") in node_list, and "a" indexes inp["from_b"] directly
    u = jnp.array([2.0, 5.0, 7.0], dtype=jnp.float32)
    _, hist = jms.simulate_coupled_system([n_a, n_b], [edge_ba], {}, {"b": {"u": u}}, 3, 1.0)
    np.testing.assert_allclose(hist["a"]["y"], jnp.array([0.0, 2.0, 5.0], dtype=jnp.float32))

    # Mutual delayed cycle where both nodes index incoming edge keys directly
    c1 = jms.SubsystemNode(
        "c1",
        lambda s, inp, dt, p: (s + inp["in2"], {"o1": inp["in2"] + 1.0}),
        dt_ms=1.0,
        init_state=jnp.array(0.0, dtype=jnp.float32),
    )
    c2 = jms.SubsystemNode(
        "c2",
        lambda s, inp, dt, p: (s + inp["in1"], {"o2": inp["in1"] + 2.0}),
        dt_ms=1.0,
        init_state=jnp.array(0.0, dtype=jnp.float32),
    )
    cyc_edges = [
        jms.CouplingEdge("c2", "c1", "o2", "in2", lambda x, p: x, delay_steps=1),
        jms.CouplingEdge("c1", "c2", "o1", "in1", lambda x, p: x, delay_steps=1),
    ]
    _, cyc_hist = jms.simulate_coupled_system([c1, c2], cyc_edges, {}, {}, 3, 1.0, strict_units=False)
    np.testing.assert_allclose(cyc_hist["c1"]["o1"], jnp.array([1.0, 3.0, 4.0], dtype=jnp.float32))
    np.testing.assert_allclose(cyc_hist["c2"]["o2"], jnp.array([2.0, 3.0, 5.0], dtype=jnp.float32))


def test_coupling_scalar_and_int_domain_guards():
    """Reject overflow ints, bool arrays, complex, bytes, and non-integer counts on coupling boundaries."""
    noop = lambda s, inp, dt, p: (s, {"y": s})  # noqa: E731
    bad_floats = (
        10**400,
        True,
        np.array(True),
        jnp.bool_(True),
        1 + 2j,
        b"12",
        bytearray(b"12"),
        np.array(b"12"),
        0.0,
        -1.0,
        float("nan"),
        float("inf"),
    )
    for bad in bad_floats:
        with pytest.raises(ValueError, match="dt_ms"):
            jms.SubsystemNode("n", noop, dt_ms=bad, init_state=jnp.array(0.0, dtype=jnp.float32))  # type: ignore[arg-type]

    node = jms.SubsystemNode("n", noop, dt_ms=1.0, init_state=jnp.array(0.0, dtype=jnp.float32))
    for bad in bad_floats:
        with pytest.raises(ValueError, match="dt_macro_ms"):
            jms.simulate_coupled_system([node], [], {}, {}, 1, bad, strict_units=False)  # type: ignore[arg-type]

    bad_ints = (
        -1,
        True,
        np.array(True),
        jnp.bool_(True),
        1.0,
        1.5,
        1 + 2j,
        b"12",
        bytearray(b"12"),
        np.array(b"12"),
    )
    for bad in bad_ints:
        with pytest.raises(ValueError, match="delay_steps"):
            jms.CouplingEdge("n", "n", "y", "y", lambda x, p: x, delay_steps=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="n_macro_steps"):
            jms.simulate_coupled_system([node], [], {}, {}, bad, 1.0, strict_units=False)  # type: ignore[arg-type]


def test_hdp_rule_to_subsystem_node_param_and_shape_guards():
    """Validate rule_params keys via check_hdp_rule_params and input/state array shapes."""
    import jaxfne.hdp_rules_pkpd  # noqa: F401

    # Typo'd rule parameter key must fail closed
    node = jms.hdp_rule_to_subsystem_node("pk", "pkpd_modulation", dt_ms=1.0, init_w=jnp.array([-1.0]))
    with pytest.raises(ValueError, match="unrecognized keys"):
        jms.simulate_coupled_system([node], [], {"pk": {"ec5": 1.0}}, {}, 1, 1.0, strict_units=False)

    # Mismatched static array shapes
    with pytest.raises(ValueError, match="init_aux"):
        jms.hdp_rule_to_subsystem_node("pk", "pkpd_modulation", dt_ms=1.0, init_aux=jnp.zeros((2,)))
    with pytest.raises(ValueError, match="init_w"):
        jms.hdp_rule_to_subsystem_node("pk", "pkpd_modulation", dt_ms=1.0, n_edges=2, init_w=jnp.ones((1,)))
    with pytest.raises(ValueError, match="init_H"):
        jms.hdp_rule_to_subsystem_node("pk", "pkpd_modulation", dt_ms=1.0, n_neurons=2, init_H=jnp.ones((1,)))
    with pytest.raises(ValueError, match="exc_mask"):
        jms.hdp_rule_to_subsystem_node("pk", "pkpd_modulation", dt_ms=1.0, n_edges=2, exc_mask=jnp.zeros((1,), dtype=bool))
    with pytest.raises(ValueError, match="pre"):
        jms.hdp_rule_to_subsystem_node("pk", "pkpd_modulation", dt_ms=1.0, n_edges=2, pre=jnp.zeros((1,), dtype=jnp.int32))
    with pytest.raises(ValueError, match="post"):
        jms.hdp_rule_to_subsystem_node("pk", "pkpd_modulation", dt_ms=1.0, n_edges=2, post=jnp.zeros((1,), dtype=jnp.int32))

    # Mismatched runtime inp["spikes"] / inp["v_mV"] shapes
    node2 = jms.hdp_rule_to_subsystem_node("pk2", "pkpd_modulation", dt_ms=1.0, n_neurons=2)
    with pytest.raises(ValueError, match="spikes"):
        jms.simulate_coupled_system([node2], [], {}, {"pk2": {"spikes": jnp.zeros((1, 3))}}, 1, 1.0, strict_units=False)
    with pytest.raises(ValueError, match="v_mV"):
        jms.simulate_coupled_system([node2], [], {}, {"pk2": {"v_mV": jnp.zeros((1, 1))}}, 1, 1.0, strict_units=False)


def test_simulate_coupled_system_zero_delay_with_delayed_feedback_probe():
    """Probe defers zero-delay consumers behind delayed-feedback sources in 2- and 3-node loops."""
    # 2-node loop: A -> B (d=0, B strict-indexes inp["from_a"]), B -> A (d=1, A uses .get())
    a2 = jms.SubsystemNode(
        "a",
        lambda s, inp, dt, p: (s + inp.get("from_b", jnp.array(0.0, dtype=jnp.float32)), {"oa": inp.get("from_b", jnp.array(0.0, dtype=jnp.float32)) + 1.0}),
        dt_ms=1.0,
        init_state=jnp.array(0.0, dtype=jnp.float32),
    )
    b2 = jms.SubsystemNode(
        "b",
        lambda s, inp, dt, p: (s + inp["from_a"], {"ob": inp["from_a"] * 2.0}),
        dt_ms=1.0,
        init_state=jnp.array(0.0, dtype=jnp.float32),
    )
    e2 = [
        jms.CouplingEdge("a", "b", "oa", "from_a", lambda x, p: x, delay_steps=0),
        jms.CouplingEdge("b", "a", "ob", "from_b", lambda x, p: x, delay_steps=1),
    ]
    _, h2 = jms.simulate_coupled_system([a2, b2], e2, {}, {}, 3, 1.0, strict_units=False)
    np.testing.assert_allclose(h2["a"]["oa"], jnp.array([1.0, 3.0, 7.0], dtype=jnp.float32))
    np.testing.assert_allclose(h2["b"]["ob"], jnp.array([2.0, 6.0, 14.0], dtype=jnp.float32))

    # 3-node loop: A -> B (d=0), B -> C (d=1), C -> A (d=1)
    a3 = jms.SubsystemNode(
        "a",
        lambda s, inp, dt, p: (s, {"oa": inp.get("from_c", jnp.array(0.0, dtype=jnp.float32)) + 1.0}),
        dt_ms=1.0,
        init_state=jnp.array(0.0, dtype=jnp.float32),
    )
    b3 = jms.SubsystemNode(
        "b",
        lambda s, inp, dt, p: (s, {"ob": inp["from_a"] * 2.0}),
        dt_ms=1.0,
        init_state=jnp.array(0.0, dtype=jnp.float32),
    )
    c3 = jms.SubsystemNode(
        "c",
        lambda s, inp, dt, p: (s, {"oc": inp["from_b"] + 3.0}),
        dt_ms=1.0,
        init_state=jnp.array(0.0, dtype=jnp.float32),
    )
    e3 = [
        jms.CouplingEdge("a", "b", "oa", "from_a", lambda x, p: x, delay_steps=0),
        jms.CouplingEdge("b", "c", "ob", "from_b", lambda x, p: x, delay_steps=1),
        jms.CouplingEdge("c", "a", "oc", "from_c", lambda x, p: x, delay_steps=1),
    ]
    _, h3 = jms.simulate_coupled_system([a3, b3, c3], e3, {}, {}, 4, 1.0, strict_units=False)
    np.testing.assert_allclose(h3["a"]["oa"], jnp.array([1.0, 4.0, 6.0, 12.0], dtype=jnp.float32))
    np.testing.assert_allclose(h3["b"]["ob"], jnp.array([2.0, 8.0, 12.0, 24.0], dtype=jnp.float32))
    np.testing.assert_allclose(h3["c"]["oc"], jnp.array([3.0, 5.0, 11.0, 15.0], dtype=jnp.float32))

    # Strict-indexing 2-node loop: A -> B (d=0), B -> A (d=1), both index inp[...] directly
    a2_strict = jms.SubsystemNode(
        "a",
        lambda s, inp, dt, p: (s, {"oa": inp["from_b"] + 1.0}),
        dt_ms=1.0,
        init_state=jnp.array(0.0, dtype=jnp.float32),
    )
    _, h2s = jms.simulate_coupled_system([a2_strict, b2], e2, {}, {}, 3, 1.0, strict_units=False)
    np.testing.assert_allclose(h2s["a"]["oa"], jnp.array([1.0, 3.0, 7.0], dtype=jnp.float32))
    np.testing.assert_allclose(h2s["b"]["ob"], jnp.array([2.0, 6.0, 14.0], dtype=jnp.float32))

    # Reprobe propagation: when delayed source A is reprobed, zero-delay descendant B is reprobed too.
    b_probe_shapes: list[tuple[int, ...]] = []

    def _a_shape_shift(s, inp, dt, p):
        out = inp["from_b"] if "from_b" in inp else jnp.zeros((1,), dtype=jnp.float32)
        return s, {"oa": out}

    def _b_track(s, inp, dt, p):
        if not isinstance(inp["from_a"], jax.core.Tracer):
            b_probe_shapes.append(tuple(inp["from_a"].shape))
        return s, {"ob": jnp.zeros((2,), dtype=jnp.float32)}

    ap = jms.SubsystemNode("a", _a_shape_shift, dt_ms=1.0, init_state=jnp.array(0.0, dtype=jnp.float32))
    bp = jms.SubsystemNode("b", _b_track, dt_ms=1.0, init_state=jnp.array(0.0, dtype=jnp.float32))
    _, hp = jms.simulate_coupled_system([ap, bp], e2, {}, {}, 1, 1.0, strict_units=False)
    assert b_probe_shapes == [(1,), (2,)]
    assert hp["a"]["oa"].shape == (1, 2)
    assert hp["b"]["ob"].shape == (1, 2)
