# Pharmacology and multiscale API

```python
import jaxfne.multiscale as jms
```

Four groups of building blocks in pure JAX. Guides: [Drug effects](../../../guides/models/pharmacology.md)
and [Couple models across scales](../../../guides/models/coupled_systems.md).

## Drug concentration and effect

| Name | Purpose |
|---|---|
| `CompartmentPKParams(rate_matrix_per_s, input_scale, k_e0_per_s, volumes_L)` | Linear compartments plus an effect site. The matrix is `(K, K)` in 1/s, with the central compartment at index 0; `volumes_L` is `(K,)` |
| `validate_pk_params(params)` | Raises `ValueError` for a wrong shape, a non-finite value, a negative `input_scale` or `k_e0_per_s`, or a volume that is zero or below |
| `step_compartment_pk(state, infusion_rate, dt_s, params, *, integrator="rk4")` | Advances the `(K + 1,)` state and returns `(next_state, c_effect)`. `integrator` is `"rk4"` or `"exp"` (matrix exponential) |
| `hill_occupancy(c_e, ec50, hill_n=1.0, e_max=1.0, *, grad_mode="exact", c_eps=0.0)` | Receptor occupancy. `grad_mode` is `"exact"`, `"regularized"` (needs `c_eps > 0`) or `"surrogate_zero"` |
| `allosteric_modulation(base_value, occupancy, gain, *, mode="multiplicative")` | `base * (1 + gain * occupancy)`, or `base + gain * occupancy` with `mode="additive"` |
| `make_pkpd_node(name, pk_params, pd_targets, dt_ms)` | Wraps the three steps as a node. Outputs: `c_effect`, and per target its value and `<target>_occ`. Input: `infusion`, declared in the unit `conc_mass_per_s`. The node parameter `pk_integrator` selects `"rk4"` (default) or `"exp"` |

Each entry of `pd_targets` holds `base`, `ec50` (or `ec50_key`), `gain` (or `gain_key`), and optional
`hill_n`, `e_max`, `mode`, `grad_mode`, `c_eps` and `unit`. A `*_key` reads the value from the node's
parameters, which makes it available to a gradient.

### Rule `pkpd_modulation`

`import jaxfne.hdp_rules_pkpd` registers it. It runs up to three compartments inside a network simulation.

| Parameter | Default | Meaning |
|---|---|---|
| `rate_matrix_per_s`, `volumes_L` | elimination 0.5 1/s, 1 L | the `(3, 3)` rate matrix and three volumes |
| `input_scale`, `infusion_rate`, `k_e0_per_s` | 1, 0, 0.5 | input and effect-site rate |
| `ec50`, `hill_n` | 1, 1 | occupancy curve |
| `gain_w`, `target_edge_mask` | 0, synapses of negative weight | synaptic scaling and its targets |
| `gain_bias`, `target_neuron_mask` | 0, all neurons | drive shift and its targets |
| `min_w_scale` | `1e-4` | lower bound of the synaptic scale. The magnitude of every synapse is also clipped to `[1e-4, 50]` whenever the rule is on |
| `grad_mode`, `c_eps` | `"exact"`, 0 | as in `hill_occupancy` |

The `adex` and `adex2comp` families take the rule at run time through `RuntimeConfig`, and synaptic
scaling there needs a `target_edge_mask`: see [On AdEx cells](../../../guides/models/pharmacology.md#on-adex-cells).

## Coupled systems

| Name | Purpose |
|---|---|
| `SubsystemNode(name, step_fn, dt_ms, init_state, output_units={}, input_units={}, output_reducers={})` | A model with its own time step. `step_fn(state, inputs, dt_ms, params)` returns `(state, outputs)` |
| `CouplingEdge(src, dst, src_key, dst_key, transform_fn, delay_steps=0, units_src="", units_dst="")` | One directed connection. `transform_fn(value, params)` maps the output to the input |
| `simulate_coupled_system(nodes, edges, params, external_inputs, n_macro_steps, dt_macro_ms, *, strict_units=True, coupling_order=1)` | Runs all nodes and returns `(final_states, history)` |
| `hdp_rule_to_subsystem_node(name, rule_name, *, dt_ms, ...)` | Lifts a registered state rule into a node |

## Cells from ion channels

| Name | Purpose |
|---|---|
| `ChannelSpec(name, n_gates, e_rev_mV, init_gates, step_gates, conductance)` | One channel: its gates, reversal potential and conductance (mS/cm²) |
| `build_conductance_cell_step(channels, *, ..., integrator="semi_implicit")` | Returns `(init_fn, step_fn)` of a one-compartment cell, or of a two-compartment cell when `g_axial_mS_cm2 > 0`. `integrator="exponential_midpoint"` is second order |
| `step_kinetic_synapse(s, v_pre_mV, dt_ms, alpha_per_ms, beta_per_ms, v_half_mV=0.0, slope_mV=5.0)` | One step of a kinetic synapse, bounded in [0, 1] |
| `CustomPopulationSpec(name, init_fn, step_fn, output_units={}, input_units={})` | A population model for `jaxfne.hdp_rules_multiscale.register_macro_bridge_rule`, which couples it to a spiking circuit. `simulate_coupled_system` takes a `SubsystemNode` |

`spike_mode` is `"hard"`, `"ste"` or `"smooth"`; the last two give a gradient through a spike.

## Ions, neurotransmitters, and voltage clamp

| Name | Purpose |
|---|---|
| `IonPoolSpec(ion_name, valence, c_rest_mM, c_other_mM, is_extracellular, tau_clear_ms, flux_scale_mM_per_uA_cm2_ms, temperature_K=310.15, c_min_mM=1e-6)` | Single-compartment exponential ionic concentration pool with dynamic Nernst reversal |
| `nernst_potential_mV(c_out_mM, c_in_mM, *, valence=1, temperature_K=310.15)` | Exact Nernst equilibrium potential in mV (`(R * T / (z * F)) * ln(c_out / c_in) * 1e3`) |
| `step_ion_concentration(c_mM, i_ion_uA_cm2, dt_ms, spec)` | Exact exponential step for an ionic pool returning `(c_next_mM, e_rev_mV)` |
| `step_neurotransmitter_pool(nt_mM, r_occ, drive_release, dt_ms, *, tau_clear_ms=2.0, release_gain_mM=1.0, alpha_per_mM_ms=1.1, beta_per_ms=0.19)` | Exponential cleft neurotransmitter clearance coupled to two-state receptor occupancy bounded in `[0, 1]` |
| `simulate_voltage_clamp(channels, v_cmd_mV, dt_ms, *, c_m_uF_cm2=1.0, g_leak_mS_cm2=0.3, e_leak_mV=-65.0, area_cm2=1e-4, r_series_mohm=0.0, params=None)` | Pure-JAX patch/voltage-clamp protocol with ideal (`r_series_mohm=0`) or finite series resistance (`R_s` in MΩ) |
| `register_ion_nernst_hdp_rule(name=ION_NERNST_RULE_NAME)` | Idempotently registers the per-neuron extracellular `[K+]_o` Nernst-shift rule (`ION_NERNST_RULE_NAME` = `"ion_nernst_k_accumulation"`) on `jaxfne.hdp_rule` |

## Fields of coupled models

| Name | Purpose |
|---|---|
| `conserved_dipole_sources(i_axial_nA, z_soma_m, z_dend_m)` | Soma and dendrite currents that sum to zero, and their dipole (A·m) |
| `laminar_csd_from_dipole(i_axial_nA, dz_bin_m, n_bins, idx_soma, idx_dend, sigma_S_m=0.3, *, column_area_m2=None)` | Returns `(potential, electric field, info)` on a depth grid, solved from the current source density of the dipole. SI units (V, V/m) need `column_area_m2`; the default stays an unscaled proxy |
| `population_dipole_from_psp(psp_mV, dipole_moment_scale_Am_per_mV, orientation_vec)` | A dipole proxy from a neural-mass potential |
| `combine_multiscale_eeg(dipoles_Am, positions_m, orientations, sensor_positions_m, source_classes, *, sigma_S_m=0.33, average_reference=True)` | EEG of physical and proxy dipoles, with a subtotal for each class |
| `onesided_psd_and_bandpower(signal, dt_s, f_lo_hz, f_hi_hz)` | Spectrum whose bins sum to the variance, and the power in a band |

## See also

- [Emitters API](emitters.md)
- [Field spectral and ephaptic](../readout/field_spectral.md)
- [Ephaptic lateral voltage coupling](../../../guides/state/hdp.md#ephaptic-lateral-voltage-coupling-ephaptic_field)
