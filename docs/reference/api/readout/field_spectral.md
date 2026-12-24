# Field spectral and ephaptic operators

Spectral decompositions of the extracellular field power, and the thin-disc and planar ephaptic operators.

## Overview

Two modules hold these functions.

- `jaxfne.analysis.field_spectral` takes Fourier-domain field contributions or source spectra and returns power decompositions, ratios and closure errors. All six functions are in `jaxfne.analysis`.
- `jaxfne.fields.ephaptic` builds the on-axis disc potential, the slab-averaged axial field, and the matrices that couple cell currents to the field.

Shared conventions of `field_spectral`:

- Spectra are used as given. Tapers are averaged with equal weight, so the caller supplies the taper normalization. One-sided power needs the usual factor 2 from the caller, except at DC and at the Nyquist bin of an even-length transform.
- Integer input is promoted to floating point on entry.
- Dimensionless outputs (coherences, cosines, ratios) are computed from inputs divided by their peak magnitude. They do not depend on the units of the sources. Zero power gives 0, except for `M` of `cross_to_self_power_ratio`, which is NaN there.
- NaN input gives NaN in every output that depends on it. Fixed (non-traced) input is also checked for finite values and raises `ValueError`.
- A `max_*rel_closure_err` value is the largest absolute mismatch divided by the largest magnitude among the compared quantities. It is one number per call and is relative to the largest power in the call. A defect at a weak frequency gives a value near rounding level, so compare frequency by frequency when a weak band matters.

Shared conventions of `ephaptic`:

- Coordinates, radii and slab edges are in micrometers, conductivity in S/m, currents in pA, leak conductance in nS.
- The axis `z` increases toward the pia. The axial field is `E_axis = -E_z = +dPhi/dz`. Depths below the pia are passed as `z = -depth`.
- With a positive gain, a positive `E_axis` gives a depolarizing current at the soma of a cell whose apical dendrite points toward the pia. A negative `E_axis` gives a hyperpolarizing one.
- Floating inputs are computed in at least float32.
- Fixed arguments are checked on the host and raise `ValueError`, also inside `jax.jit`. For a traced argument an invalid entry gives NaN in the output.

---

## `jaxfne.analysis.field_spectral`

### `decompose_extracellular_power_4comp(phi_contrib) -> dict`

Splits the power of the summed field into four signed components.

**Input.** `phi_contrib`: complex array `(K, P, M, C, F, R)` of field contributions. Axes are tapers, populations, cells per population, channels, frequencies and field components. Units are those of the field.

**Equations.** With `Phi = sum_{p,m,r} phi`, and `<.>` the mean over tapers:

```text
P_total                  = <|Phi|^2>
P_within_cell_same_comp  = sum_{p,m,r} <|phi|^2>
P_within_cell_cross_comp = sum_{p,m} sum_{r != r'} <Re(phi_r conj(phi_r'))>
P_within_pop_coherence   = sum_p ( <|sum_{m,r} phi|^2> - sum_m <|sum_r phi|^2> )
P_cross_pop_coherence    = P_total - the other three
```

The four components add up to `P_total`. `P_within_cell_same_comp` is never negative; the other three can be.

**Returns.** A dict with these keys.

| key | shape | content |
|-----|-------|---------|
| `P_total` | `(C, F)` | power of the summed field |
| `P_within_cell_same_comp` | `(C, F)` | same cell, same component |
| `P_within_cell_cross_comp` | `(C, F)` | same cell, different components |
| `P_within_pop_coherence` | `(C, F)` | different cells of one population |
| `P_cross_pop_coherence` | `(C, F)` | different populations |
| `P_within_pop_rxr` | `(C, F, R, R)` | component-by-component form of the within-population term; the sum over the last two axes is `P_within_pop_coherence` |
| `P_cross_pop_rxr` | `(C, F, R, R)` | the same for `P_cross_pop_coherence` |
| `max_rel_closure_err` | scalar | the larger of two relative errors: `P_total` against the sum of the four components, and `P_within_pop_coherence` against its form computed from `phi_contrib` |

**Refuses.** `ValueError` when `phi_contrib` is not 6-D, has a zero-length axis, or holds a non-finite value.

**Limits.** The closure error is computed from the returned powers. It does not bound the relative error of `P_total` when the parts nearly cancel.

---

### `cross_to_self_power_ratio(phi_contrib, layer_masks, band_masks) -> dict`

Ratio of cross power to self power per layer and frequency band. `M` is the cross power over the self power, summed over the channels of a layer and the frequency bins of a band.

**Input.**

- `phi_contrib`: complex array `(K, P, M, C, F, R)`, as above.
- `layer_masks`: `(L, C)` non-negative weights, one row per layer. A mask selects channels. A boolean mask is accepted.
- `band_masks`: `(B, F)` non-negative weights, one row per band. A mask selects frequency bins. A boolean mask is accepted.

**Equations.** With `Phi_p = sum_{m,r} phi` the field of population `p`:

```text
P_self(c,f)  = <sum_p |Phi_p|^2>
P_cross(c,f) = <sum_{p != q} Re(Phi_p conj(Phi_q))>      (= P_total - P_self)
M_L(b)       = sum_{c in L, f in b} P_cross / sum_{c in L, f in b} P_self
```

The sums over channels and frequencies come first, then the ratio. A mask row weights its channels or bins. `P_cross` equals the sum of `P_cross_pop_coherence` of `decompose_extracellular_power_4comp`.

**Returns.** `M`, `P_self` and `P_cross`, each of shape `(L, B)`. `P_self` and `P_cross` are the weighted sums, in the units of the input squared.

For `n` populations `-1 <= M <= n - 1`. `M = 0` for one population, `n - 1` for `n` identical ones, and `-1` for two opposite ones. The mean over independent random phases is 0. `M` does not change under a common scale of the field or a relabelling of the populations. It is computed from the field divided by its peak at each channel and frequency, so it stays valid for fields whose squares leave the floating-point range and for a weak layer beside a strong one, as long as the field itself is a normal number of its dtype. `P_self` and `P_cross` then underflow to 0 or overflow to `inf` in the input dtype while `M` stays correct.

**Refuses.** `ValueError` naming the argument when `phi_contrib` is not 6-D, empty or non-finite, and when `layer_masks` or `band_masks` has the wrong shape, a negative or non-finite entry, no row, or a row of zero total weight. A fixed argument is checked the same way inside `jax.jit`.

**Limits.**

- Where `P_self = 0` the ratio is undefined and `M` is NaN. `P_cross` is then 0.
- The values of traced arguments are not checked. The bounds of `M` need non-negative weights.
- Contributions that cancel within one channel and frequency leave a rounding residue, and that residue counts as field. A sum below about 1e-19 (float32) of the largest contribution counts as 0.
- The gradient is finite wherever `M` is.

---

### `classify_pair_cancellation(p_tot, t_real, t_quad, proj_cos, src_cos) -> str`

Labels one signed pair term of `decompose_population_pair_cross_spectra`. The arguments are five scalars, for example `P_pair`, `T_real`, `T_quad`, `proj_cos` and `src_cos` at one channel, frequency and population pair. They are converted with `float`, so the function runs on the host.

**Returns.** One label, tested in this order:

1. `"positive"` when `p_tot >= 0`.
2. `"transfer_dispersion"` when `t_real + t_quad >= 0`. The pair term is negative while the coherent part is not.
3. `"quadrature_phase_interaction"` when `|t_quad| > |t_real|` and `t_quad < 0`.
4. `"opposite_projection_inphase_current"` when `proj_cos < 0` and `src_cos >= 0`.
5. `"same_projection_antiphase_current"` when `proj_cos >= 0` and `src_cos < 0`.
6. `"quadrature_phase_interaction"` for every remaining case.

**Refuses.** `ValueError` when any argument is NaN.

---

### `decompose_population_pair_cross_spectra(K_transfer, I_spectra, polarity=None) -> dict`

Population-pair cross-spectra of the field, split into a coherent part and a dispersion part.

**Input.**

- `K_transfer`: complex `(Q, M, C, F)` transfer from each source to each channel.
- `I_spectra`: complex `(K, Q, M, F)` source spectra.
- `polarity`: optional real `(Q,)`. Default is all ones.

**Equations.** With `Phi_q = sum_m K_q I_q`, `K_bar = mean_m K`, `I_sum = sum_m I`:

```text
P_total      = <|sum_q Phi_q|^2>
P_pair[q,p]  = <Re(Phi_q conj(Phi_p))>                 sums over (q, p) to P_total
H_pq         = K_bar_q conj(K_bar_p)
S_pq         = <I_sum_q conj(I_sum_p)>
T_real       = Re(H_pq) Re(S_pq)
T_quad       = -Im(H_pq) Im(S_pq)
P_coh        = T_real + T_quad
P_disp       = P_pair - P_coh
```

**Returns.**

| key | shape | content |
|-----|-------|---------|
| `P_total` | `(C, F)` | power of the summed field |
| `P_pair`, `P_coh`, `P_disp`, `T_real`, `T_quad` | `(C, F, Q, Q)` | terms above |
| `H_pq` | `(C, F, Q, Q)` | complex transfer product |
| `S_pq` | `(F, Q, Q)` | complex source cross-spectrum |
| `coherency` | `(F, Q, Q)` | `abs(S_pq) / sqrt(S_qq S_pp)`. With one taper it is 1 for two active populations and 0 with a silent one |
| `proj_cos` | `(C, F, Q, Q)` | cosine of the phase of `H_pq` |
| `src_cos` | `(F, Q, Q)` | cosine of the phase of `S_pq` |
| `src_cos_polarity_aligned` | `(F, Q, Q)` | `polarity_q * polarity_p * src_cos` |
| `max_pair_rel_closure_err` | scalar | `P_total` against the sum of `P_pair` |
| `max_coh_disp_rel_closure_err` | scalar | `P_disp` against the dispersion built from the fields as `coh res* + res coh* + res res*` |

`coherency`, the cosines and the polarity-aligned cosine are dimensionless. `coherency`, `src_cos` and the polarity-aligned cosine are 0 where the source power is 0, `proj_cos` where `K_bar` is 0. Each population's summed current is divided by its own peak over tapers, per frequency, before `coherency` and `src_cos` are formed. Each entry of `K_bar` is divided by its own magnitude before `proj_cos`. A weak population keeps its phase.

**Refuses.** `ValueError` when `K_transfer` or `I_spectra` is not 4-D, when `Q`, `M` or `F` differ between them, when any axis has length 0, when either holds a non-finite value, and when `polarity` is not of shape `(Q,)` or is non-finite.

---

### `endogenous_cross_covariance_metrics(I_spectra) -> dict`

Cross-covariance of the cells of one population against their magnitude-squared coherence.

**Input.** `I_spectra`: complex `(K, M, F)` source spectra with `M >= 2`.

**Equations.**

```text
P_sum   = <|sum_m I_m|^2>
P_auto  = sum_m <|I_m|^2>
P_cross = P_sum - P_auto
rho_endog        = P_cross / ((M - 1) P_auto)
cross_power_frac = P_cross / P_sum
msc              = mean over ordered cell pairs (m != n) of |C_mn|^2 / (C_mm C_nn),   C_mn = <I_m conj(I_n)>
```

**Returns.** `P_sum`, `P_auto`, `P_cross`, `rho_endog`, `msc`, `cross_power_frac`, each of shape `(F,)`, and the scalar `max_rel_closure_err`. The error compares `P_cross` with the sum of the off-diagonal real parts of `C_mn`.

`rho_endog`, `msc` and `cross_power_frac` are dimensionless and 0 for zero power. `rho_endog` and `cross_power_frac` use one scale per frequency. `msc` divides each cell by its own peak over tapers, so a weak cell keeps its coherence. With one taper every pair of active cells has coherence 1, so `msc` is the share of such pairs; a pair with a silent cell counts as 0. When `P_sum` is 0 and `P_auto` is not (complete cancellation), `cross_power_frac` is `-inf`.

**Refuses.** `ValueError` when `I_spectra` is not 3-D, when `K < 1`, `M < 2` or `F < 1`, and when it holds a non-finite value.

---

### `spectral_field_observation(G_sigma, B, S_I) -> dict`

Propagates a source cross-spectral density to the observation channels.

**Input.**

- `G_sigma`: `(C_obs, M_src)`, or `(C_obs, M_src, F)` for a transfer that depends on frequency.
- `B`: `(M_src, N_in)` current-deposition matrix.
- `S_I`: `(F, N_in, N_in)` source cross-spectral density.

**Equation.** `S_phi(f) = G_sigma B S_I(f) B^H G_sigma^H`. The output dtype is at least complex64.

**Returns.**

| key | shape | content |
|-----|-------|---------|
| `S_phi` | `(F, C_obs, C_obs)` | field cross-spectral density |
| `P_phi` | `(C_obs, F)` | real part of the diagonal of `S_phi` |
| `hermitian_rel_err` | scalar | `S_phi` against its conjugate transpose, relative to the largest magnitude |
| `min_eig` | `(F,)` | smallest eigenvalue of the Hermitian part of `S_phi` at each frequency |
| `min_eig_global` | scalar | smallest of those over all frequencies |
| `psd_violation` | scalar | `max(-min_eig_global, 0)`, in the units of `S_phi` |
| `psd_violation_rel` | scalar | maximum over frequencies of `max(-min_eig(f), 0) / max abs eig(f)`; 0 for a frequency whose eigenvalues are all 0 |

**Refuses.** `ValueError` when `G_sigma` is not 2-D or 3-D, `B` is not 2-D, `S_I` is not `(F, N, N)`, the shapes do not chain (`M_src` of `G_sigma` and `B`, `N_in` of `B` and `S_I`), the frequency axis of a 3-D `G_sigma` differs from that of `S_I`, or any input holds a non-finite value.

**Limits.** `S_I` is used as given. The function does not require it to be Hermitian or positive semidefinite. The last four keys report how far `S_phi` is from that.

---

### Example

```python
import jax.numpy as jnp
import numpy as np

from jaxfne.analysis import (
    classify_pair_cancellation,
    cross_to_self_power_ratio,
    decompose_extracellular_power_4comp,
)

rng = np.random.default_rng(0)
shape = (4, 2, 3, 5, 6, 2)  # tapers, populations, cells, channels, frequencies, components
phi = jnp.asarray(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))

parts = decompose_extracellular_power_4comp(phi)
print(sorted(parts))
print(parts["P_total"].shape, parts["P_within_pop_rxr"].shape)
print("closure error below 1e-5:", float(parts["max_rel_closure_err"]) < 1e-5)

layers = np.zeros((2, 5))  # two layers over five channels
layers[0, :2] = 1
layers[1, 2:] = 1
bands = np.zeros((2, 6))  # two bands over six frequency bins
bands[0, :3] = 1
bands[1, 3:] = 1
out = cross_to_self_power_ratio(phi, layers, bands)
print({k: v.shape for k, v in out.items()})
print("M", np.round(np.asarray(out["M"]), 3))

anti = phi.at[:, 1].set(-phi[:, 0])  # population 1 is the opposite of population 0
print("M antiphase", np.round(np.asarray(cross_to_self_power_ratio(anti, layers, bands)["M"]), 6))

print(classify_pair_cancellation(-1.0, 0.2, 0.3, 0.5, 0.5))
print(classify_pair_cancellation(-1.0, -0.5, -0.4, -0.5, 0.5))

try:
    cross_to_self_power_ratio(phi[0], layers, bands)
except ValueError as err:
    print("ValueError:", err)
```

Output:

```text
['P_cross_pop_coherence', 'P_cross_pop_rxr', 'P_total', 'P_within_cell_cross_comp', 'P_within_cell_same_comp', 'P_within_pop_coherence', 'P_within_pop_rxr', 'max_rel_closure_err']
(5, 6) (5, 6, 2, 2)
closure error below 1e-5: True
{'M': (2, 2), 'P_self': (2, 2), 'P_cross': (2, 2)}
M [[-0.003  0.178]
 [ 0.13  -0.16 ]]
M antiphase [[-1. -1.]
 [-1. -1.]]
transfer_dispersion
opposite_projection_inphase_current
ValueError: phi_contrib must have shape (K_tapers, P_pops, M_cells, C_channels, F_freqs, R_comps), got ndim=5
```

---

## `jaxfne.fields.ephaptic`

### `disc_on_axis_potential_v(delta_um, radius_um, current_pA=1.0, sigma_s_per_m=0.3) -> Array`

On-axis potential of a uniform thin disc source, in volts.

**Input.** `delta_um`: axial distance from the disc plane (um), signed. `radius_um`: disc radius (um). `current_pA`: disc current (pA). `sigma_s_per_m`: conductivity (S/m). The arguments broadcast against each other.

**Equation.**

```text
Phi(delta) = I / (2 pi sigma (sqrt(R^2 + delta^2) + |delta|))
```

This equals `I / (2 pi R^2 sigma) (sqrt(R^2 + delta^2) - |delta|)` without the cancellation of the difference form far from the disc. The potential is even in `delta`. The gradient at `delta_um = 0` is 0.

**Returns.** Potential in V, with the broadcast shape.

**Refuses.** `ValueError` for a non-finite `delta_um` or `current_pA`, and for a `radius_um` or `sigma_s_per_m` that is not finite and positive. For traced input an invalid radius or conductivity gives NaN.

---

### `slab_mean_axial_field_mv_per_mm(z_disc_um, radius_um, slab_lo_um, slab_hi_um, current_pA=1.0, sigma_s_per_m=0.3) -> Array`

Mean axial field `E_axis` over a slab, from one disc, in mV/mm (= V/m).

**Input.** `z_disc_um`: disc position (um). `slab_lo_um`, `slab_hi_um`: slab edges (um). The other arguments are as for `disc_on_axis_potential_v`.

**Equation.**

```text
E_axis = ( Phi(hi - z_disc) - Phi(lo - z_disc) ) / (hi - lo)
```

with `Phi` the disc potential above and the edges in meters in the denominator.

**Refuses.** `ValueError` for a non-finite `z_disc_um`, `slab_lo_um` or `slab_hi_um`, for `slab_hi_um <= slab_lo_um`, and for the radius and conductivity as above. For traced input an invalid slab gives NaN.

---

### `kirchhoff_planar_source_matrix(plane_weights, tol=1e-12) -> Array`

Checks that the rows of a source weight matrix conserve current, and returns the matrix.

**Input.** `plane_weights`: real `(n_sources, n_planes)`. `tol`: relative tolerance.

**Condition.** A row passes when

```text
|sum_p w| <= max(tol, min(4 n_planes eps, 0.01)) * sum_p |w|
```

with `eps` the machine epsilon of the input dtype (float64 for integer input). The test uses the values as given, before any cast to the JAX default dtype. The rounding allowance never exceeds one percent. An all-zero row passes.

**Returns.** The weights as a JAX array. `float64` input is cast to `float32` unless x64 is on; other dtypes are kept. For traced input a failing row becomes NaN. The sums are taken in at least float32.

**Refuses.** `ValueError` when `plane_weights` is not 2-D, is complex, empty or non-finite, or has a row that fails the condition. It also refuses a `tol` that is negative or not finite, whenever `tol` is not traced.

---

### `disc_potential_matrix(source_z_um, source_radius_um, obs_z_um, sigma_s_per_m=0.3) -> Array`

Potential at observation points from unit-current discs, in V/pA.

**Input.** `source_z_um`: `(M_src,)` disc positions (um). `source_radius_um`: scalar or `(M_src,)` radii (um). `obs_z_um`: `(K_obs,)` observation positions (um). `sigma_s_per_m`: conductivity (S/m).

**Equation.** `G[k, m] = Phi(obs_z[k] - source_z[m])` for a disc of radius `source_radius[m]` and current 1 pA.

**Returns.** `G_sigma` of shape `(K_obs, M_src)`.

**Refuses.** `ValueError` when `source_z_um` or `obs_z_um` is not 1-D and non-empty, when `source_radius_um` is an array of a shape other than `(M_src,)`, when a position is non-finite, and for the radius and conductivity as in `disc_on_axis_potential_v`.

---

### `planar_ephaptic_field_operator(source_z_um, source_radius_um, obs_slabs_um, sigma_s_per_m=0.3) -> Array`

Slab-averaged axial field per unit source current, in mV/mm per pA.

**Input.** `source_z_um` and `source_radius_um` as for `disc_potential_matrix`. `obs_slabs_um`: `(K_obs, 2)` slab edges `[lo, hi]` (um).

**Equation.**

```text
e[k, m] = ( G(hi_k, m) - G(lo_k, m) ) / (hi_k - lo_k)
```

with `G` from `disc_potential_matrix` and the edge distance in meters.

**Returns.** `e` of shape `(K_obs, M_src)`.

**Refuses.** `ValueError` when `obs_slabs_um` is not of shape `(K_obs, 2)` with `K_obs >= 1`, holds a non-finite value, or has an edge pair with `hi <= lo`. The source arguments are checked as in `disc_potential_matrix`. For traced input an invalid slab gives a NaN row.

---

### `planar_ephaptic_coupling_matrix(field_op, obs_index, gL_nS, k_eph_mm, alpha=1.0, local_mask=None) -> Array`

Feedback coupling from source currents to cell currents, dimensionless (pA/pA).

**Input.**

- `field_op`: `(K_obs, M_src)` field operator `e`, in mV/mm per pA.
- `obs_index`: integer array `(N_cells,)` in `[0, K_obs)`. It picks the row of `e` that each cell sees. Bool and float arrays are refused.
- `gL_nS`: `(N_cells,)` leak conductance (nS), `>= 0`.
- `k_eph_mm`: scalar or `(N_cells,)` coupling sensitivity (mm).
- `alpha`: scalar or `(N_cells,)` factor.
- `local_mask`: optional `(N_cells, M_src)` finite weights. A boolean mask is accepted.

**Equation.**

```text
C[i, m] = alpha_i gL_i k_i e[obs_index[i], m] local_mask[i, m]
```

**Returns.** `C` of shape `(N_cells, M_src)`, in a common floating dtype of the inputs.

**Refuses.** `ValueError` when `field_op` is not 2-D, `obs_index` is not an integer array or lies outside `[0, K_obs)`, `obs_index` and `gL_nS` are not 1-D of equal length, `k_eph_mm` or `alpha` has another shape, `gL_nS` is negative, `local_mask` has another shape than `C`, or any float input is non-finite. For traced input an index out of range, or a negative or NaN `gL_nS`, gives a NaN row. Other non-finite values propagate by ordinary arithmetic.

---

### `ephaptic_operator_diagnostics(field_op, coupling_matrix, *, potential_matrix=None, source_matrix=None) -> dict`

Reports properties of the operators as Python floats, computed with NumPy on the host.

**Input.** `field_op`: 2-D `e`. `coupling_matrix`: `C[N_cells, n_planes]`. `potential_matrix`: optional `G`. `source_matrix`: optional `B[n_sources, n_planes]`, as returned by `kirchhoff_planar_source_matrix`.

**Return operator.** With `source_matrix` the operator is `M = C B^T`, of shape `(N_cells, n_sources)`. Without it the operator is `C`. It must be square.

**Returns.**

| key | content |
|-----|---------|
| `kirchhoff_max_row_sum` | largest `|sum_p B|` over rows; `None` without `source_matrix` |
| `potential_reciprocity_rel_err` | `norm(G - G^T) / norm(G)` (Frobenius); `None` without a square `potential_matrix` |
| `field_symmetry_rel_err` | `norm(E - E^T) / norm(E)`: 2 for an antisymmetric field and 0 for a symmetric one; `None` for a non-square `field_op` |
| `static_operator_spectral_radius` | largest eigenvalue magnitude of the return operator |
| `l1_norm`, `linf_norm` | the induced 1-norm and infinity-norm of the return operator |
| `static_operator_contraction_margin` | `1 - spectral radius` |
| `stability_scope` | `"static_linear_operator_only"` |
| `guarantees_nonlinear_spiking_stability` | `False` |
| `stability_caveat` | text of the scope of the two stability keys |
| `units` | dict of the units of the four matrices |

**Refuses.** `ValueError` when `field_op` or `coupling_matrix` is not 2-D, `source_matrix` is not 2-D, the plane axes (axis 1) of `coupling_matrix` and `source_matrix` differ in length, or the return operator is not square. Non-finite entries are not checked: in `coupling_matrix` or `source_matrix` NumPy raises `LinAlgError`, in `field_op` or `potential_matrix` the error key that uses them is NaN.

**Limits.**

- Reciprocity is meaningful only when sources and observers sit at the same positions.
- The contraction margin is `1 - spectral radius`, and the two norms are returned beside it.
- The spectral radius and margin describe the isolated static linear map `x_{t+1} = M x_t + u`. They say nothing about the stability of nonlinear, delayed or spiking dynamics.

---

### `disc_averaged_potential_v(delta_um, source_radius_um, obs_radius_um, current_pA=1.0, sigma_s_per_m=0.3) -> Array`

Coaxial disc-averaged mutual extracellular potential (V) between a uniform thin source disc of radius `source_radius_um` and a coaxial receiving disc of radius `obs_radius_um` separated axially by `delta_um`. Strictly reciprocal for unequal radii: `G_avg(delta, R1, R2) == G_avg(-delta, R2, R1)`. Uses the exact circle-circle overlap integral evaluated with 64-point Gauss-Legendre quadrature on `(0, pi/2)`, normalized by `max(R1, R2)` to keep intermediates `O(1)` in float32 and float64. The gradient with respect to `delta_um` at `0` evaluates to `0`.

### `disc_averaged_potential_matrix(source_z_um, source_radius_um, obs_z_um, obs_radius_um, sigma_s_per_m=0.3) -> Array`

Builds the reciprocal `(K_obs, M_src)` matrix `G_avg` in `V / pA` from `disc_averaged_potential_v`. Unlike on-axis `disc_potential_matrix`, `G_avg` is symmetric when sources and observers share the same positions even with unequal disc radii.

### `density_conservation_scale(n_sim, n_bio, *, conserve, coherence_sim=0.0, coherence_bio=None) -> Array`

Per-cell current scaling factor `beta` conserving the declared population quantity (`coherence_bio=None` defaults to `coherence_sim`):

| `conserve` | `beta` | Conserved quantity |
|---|---|---|
| `"total_current"` / `"coherent_power"` | `n_sim / n_bio` | `N * beta` and coherent field power `N^2 * beta^2` |
| `"incoherent_power"` | `sqrt(n_sim / n_bio)` | incoherent field power `N * beta^2` |
| `"finite_coherence_power"` | `sqrt((n_sim * (1 + c_sim * (n_sim - 1))) / (n_bio * (1 + c_bio * (n_bio - 1))))` | expected field variance / power under pairwise coherence `c` in `[0, 1]` |
| `"per_cell_current"` | `1.0` | single-cell current amplitude |

### `finite_coherence_ephaptic_calibration(field_op, obs_index, gL_nS, k_eph_mm, *, n_sim, n_bio=None, coherence_sim=0.0, coherence_bio=None, cross_to_self_ratio=None, target_rms_mv_per_mm=None, model_rms_mv_per_mm=None, conserve="finite_coherence_power", local_mask=None) -> dict`

Calibrates `planar_ephaptic_coupling_matrix` with explicit separation between field power / variance (`coherence_acts_on = "field_variance_power"`) and RMS field amplitude (`sqrt`). When both `target_rms_mv_per_mm` and `model_rms_mv_per_mm` are supplied, `calibration_mode = "rms_field"` and `alpha_calibrated = target_rms_mv_per_mm / model_rms_mv_per_mm`. When neither is supplied, `calibration_mode = "variance_scaling"`, `power_factor = finite_coherence_power_ratio * density_scale^2`, and `alpha_calibrated = sqrt(power_factor)`, where `M_bio = cross_to_self_ratio` or `coherence_bio * (n_bio - 1)` (matching `cross_to_self_power_ratio`). Passing only one RMS argument, both `cross_to_self_ratio` and `coherence_bio`, or `cross_to_self_ratio > max(n_bio - 1, 0)` raises `ValueError`.

---

### Example

```python
import jax.numpy as jnp
import numpy as np

from jaxfne.fields.ephaptic import (
    disc_on_axis_potential_v,
    disc_potential_matrix,
    ephaptic_operator_diagnostics,
    kirchhoff_planar_source_matrix,
    planar_ephaptic_coupling_matrix,
    planar_ephaptic_field_operator,
    slab_mean_axial_field_mv_per_mm,
)

print("on-axis V at 20 um:", float(disc_on_axis_potential_v(20.0, 50.0)))
print("slab field mV/mm:", float(slab_mean_axial_field_mv_per_mm(-200.0, 50.0, -100.0, -60.0)))

source_z = jnp.array([-300.0, -200.0, -100.0])  # z = -depth, in um
radius = 50.0
slabs = jnp.array([[-320.0, -280.0], [-220.0, -180.0], [-120.0, -80.0]])  # one slab per cell

G = disc_potential_matrix(source_z, radius, jnp.array([-300.0, -200.0, -100.0]))
e = planar_ephaptic_field_operator(source_z, radius, slabs)
print("G", G.shape, "e", e.shape)

B = kirchhoff_planar_source_matrix(np.array([[1.0, -1.0], [0.5, -0.5], [2.0, -2.0]]))
obs_index = np.array([0, 1, 2])
gL = jnp.array([10.0, 12.0, 8.0])  # nS
C = planar_ephaptic_coupling_matrix(e, obs_index, gL, 0.05, alpha=1.0)
print("C", C.shape)

diag = ephaptic_operator_diagnostics(e, C, potential_matrix=G)
print({k: round(v, 6) for k, v in diag.items() if isinstance(v, float)})
print(diag["stability_scope"], diag["guarantees_nonlinear_spiking_stability"])

try:
    kirchhoff_planar_source_matrix(np.array([[1.0, 0.5]]))
except ValueError as err:
    print("ValueError:", err)
```

Output:

```text
on-axis V at 20 um: 7.183542205524418e-09
slab field mV/mm: -1.6672602214384824e-05
G (3, 3) e (3, 3)
C (3, 3)
{'potential_reciprocity_rel_err': 0.0, 'field_symmetry_rel_err': 2.0, 'static_operator_spectral_radius': 1.7e-05, 'l1_norm': 2.1e-05, 'linf_norm': 2.8e-05, 'static_operator_contraction_margin': 0.999983}
static_linear_operator_only False
ValueError: Kirchhoff conservation violated in plane_weights: max |row sum| / sum |w| = 1.000e+00 > 1.000e-12 (row 0)
```

---

## See also

- [Fields API](fields.md) for the source projection and laminar field outputs.
