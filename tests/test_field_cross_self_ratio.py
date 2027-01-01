"""Cross-to-self power ratio ``M_L(b)`` of the extracellular field (``field_spectral``).

Definition: ``P_self(c,f) = mean_k sum_p |sum_{m,r} phi|^2``, ``P_cross = P_total - P_self``,
``M_L(b) = sum_{c in L, f in b} P_cross / sum_{c in L, f in b} P_self`` (sums first, then the ratio).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne.analysis.field_spectral import cross_to_self_power_ratio


def _phi(rng, K=6, P=3, M=4, C=9, F=8, R=2, dtype=np.complex128):
    z = rng.standard_normal((K, P, M, C, F, R)) + 1j * rng.standard_normal((K, P, M, C, F, R))
    return z.astype(dtype)


LAYERS = np.zeros((3, 9))
LAYERS[0, :2] = 1
LAYERS[1, 2:5] = 1
LAYERS[2, 5:] = 1
BANDS = np.zeros((2, 8))
BANDS[0, :3] = 1
BANDS[1, 3:] = 1


def _reference(phi, layers, bands):
    """Independent loop over the definition."""
    phi = np.asarray(phi).astype(np.complex128)
    K, P, M, C, F, R = phi.shape
    p_self = np.zeros((C, F))
    p_total = np.zeros((C, F))
    for c in range(C):
        for f in range(F):
            for k in range(K):
                pop = [phi[k, p, :, c, f, :].sum() for p in range(P)]
                p_self[c, f] += sum(abs(x) ** 2 for x in pop) / K
                p_total[c, f] += abs(sum(pop)) ** 2 / K
    p_cross = p_total - p_self
    self_, cross = np.zeros((2, layers.shape[0], bands.shape[0]))
    for li in range(layers.shape[0]):
        for bi in range(bands.shape[0]):
            for c in range(C):
                for f in range(F):
                    w = layers[li, c] * bands[bi, f]
                    self_[li, bi] += w * p_self[c, f]
                    cross[li, bi] += w * p_cross[c, f]
    return {"M": cross / self_, "P_self": self_, "P_cross": cross}


def _m(phi, layers=LAYERS, bands=BANDS):
    return np.asarray(cross_to_self_power_ratio(jnp.asarray(phi), layers, bands)["M"])


def test_one_population_is_zero_identical_is_n_minus_one_opposite_is_minus_one():
    with jax.enable_x64():
        rng = np.random.default_rng(0)
        one = _phi(rng, P=1)
        np.testing.assert_allclose(_m(one), 0.0, atol=1e-14)
        for n in (2, 3, 5):
            base = _phi(rng, P=1)
            same = np.concatenate([base] * n, axis=1)
            np.testing.assert_allclose(_m(same), n - 1.0, rtol=1e-12)
        base = _phi(rng, P=1)
        opposite = np.concatenate([base, -base], axis=1)
        np.testing.assert_allclose(_m(opposite), -1.0, rtol=1e-12)


def test_bounds_over_200_random_inputs_and_at_each_bound():
    with jax.enable_x64():
        rng = np.random.default_rng(1)
        for i in range(200):
            P = int(rng.integers(1, 6))
            phi = _phi(rng, K=int(rng.integers(1, 5)), P=P, M=2, C=9, F=8, R=2)
            m = _m(phi)
            assert np.all(m >= -1.0 - 1e-9) and np.all(m <= P - 1.0 + 1e-9), (i, m)
        base = _phi(rng, P=1)
        np.testing.assert_allclose(_m(np.concatenate([base] * 4, axis=1)), 3.0, rtol=1e-12)
        np.testing.assert_allclose(_m(np.concatenate([base, -base], axis=1)), -1.0, rtol=1e-12)


@pytest.mark.parametrize("dtype,rtol,x64", [(np.complex64, 1e-5, False), (np.complex128, 1e-12, True)])
def test_matches_independent_numpy_loop_with_unequal_layers_and_two_bands(dtype, rtol, x64):
    rng = np.random.default_rng(2)

    def run():
        phi = _phi(rng, dtype=dtype)
        out = cross_to_self_power_ratio(jnp.asarray(phi), LAYERS, BANDS)
        assert out["M"].shape == (3, 2) and out["P_self"].shape == (3, 2) and out["P_cross"].shape == (3, 2)
        ref = _reference(phi, LAYERS, BANDS)
        np.testing.assert_allclose(np.asarray(out["M"]), ref["M"], rtol=rtol)
        # populations of very different strength (the strongest is not the first), overlapping fractional
        # weights: ratio and both powers
        phi = phi * np.array([1.0, 1e-3, 40.0], dtype=dtype).reshape(1, 3, 1, 1, 1, 1)
        layers = np.random.default_rng(20).uniform(0.1, 2.0, LAYERS.shape) * (LAYERS + 0.5)
        bands = np.random.default_rng(21).uniform(0.1, 2.0, BANDS.shape)
        out, ref = cross_to_self_power_ratio(jnp.asarray(phi), layers, bands), _reference(phi, layers, bands)
        binary = _reference(phi, np.ones_like(layers), np.ones_like(bands))
        assert np.max(np.abs(ref["M"] - binary["M"])) > 1e-3  # the weights matter here
        for key in ("M", "P_self", "P_cross"):
            np.testing.assert_allclose(np.asarray(out[key]), ref[key], rtol=10 * rtol, err_msg=key)

    if x64:
        with jax.enable_x64():
            run()
    else:
        run()


def test_scale_and_relabel_invariance_and_cell_move_control():
    rng = np.random.default_rng(3)
    phi = _phi(rng, dtype=np.complex64)
    ref = _m(phi)
    for s in (1e-9, 1e9):
        np.testing.assert_allclose(_m(phi * np.complex64(s)), ref, rtol=1e-5)
    np.testing.assert_allclose(_m(phi[:, [2, 0, 1]]), ref, rtol=1e-5)
    # Control: moving two cells from population 0 to population 1 changes the ratio.
    moved = phi.copy()
    moved[:, 1, :2] = phi[:, 0, :2]
    moved[:, 0, :2] = phi[:, 1, :2]
    assert np.max(np.abs(_m(moved) - ref)) > 1e-3


def test_ratio_survives_float32_scales_whose_square_leaves_the_range():
    rng = np.random.default_rng(7)
    phi = _phi(rng, dtype=np.complex64)
    ref = _m(phi)
    for s in (1e-25, 1e25):  # |phi|^2 is 1e-50 or 1e50: underflow or overflow in float32 without normalizing
        out = cross_to_self_power_ratio(jnp.asarray(phi) * np.complex64(s), LAYERS, BANDS)
        np.testing.assert_allclose(np.asarray(out["M"]), ref, rtol=1e-5)
        assert np.all(np.isfinite(np.asarray(out["M"])))
    # The peak is taken over all populations: one that is 1e25 times stronger leaves no interference.
    lopsided = phi * np.array([1.0, 1.0, 1e25], dtype=np.complex64).reshape(1, 3, 1, 1, 1, 1)
    np.testing.assert_allclose(_m(lopsided), 0.0, atol=1e-5)
    # Out of range, the powers are the float32 value of the true power: 0 below it, inf above it.
    low = cross_to_self_power_ratio(jnp.asarray(phi) * np.complex64(1e-25), LAYERS, BANDS)
    high = cross_to_self_power_ratio(jnp.asarray(phi) * np.complex64(1e25), LAYERS, BANDS)
    assert np.all(np.asarray(low["P_self"]) == 0.0) and np.all(np.asarray(low["P_cross"]) == 0.0)
    assert np.all(np.isinf(np.asarray(high["P_self"])))


@pytest.mark.parametrize("weak", [1e-10, 1e-18, 1e-19, 7e-20, 1e-24, 1e-33])
def test_a_weak_layer_beside_a_strong_one_keeps_its_ratio_in_float32(weak):
    """Scaling by the peak of the whole field made the ratio 71 % wrong at 1e-19, 0 at 7e-20 and NaN below."""
    rng = np.random.default_rng(11)
    phi = _phi(rng)
    ref = _reference(phi, LAYERS, BANDS)["M"]
    phi[:, :, :, 2:5] *= weak  # the second layer
    np.testing.assert_allclose(_m(phi.astype(np.complex64)), ref, rtol=2e-5, atol=2e-6)
    # the strong part 1e10 times stronger still: the weak layer itself stays a normal float32 number
    phi[:, :, :, [0, 1, 5, 6, 7, 8]] *= 1e10
    np.testing.assert_allclose(_m(phi.astype(np.complex64)), ref, rtol=2e-5, atol=2e-6)


def test_a_strong_channel_whose_cells_cancel_does_not_hide_a_weak_one():
    phi = np.zeros((1, 2, 2, 2, 1, 1), dtype=np.complex64)
    phi[0, :, 0, 0], phi[0, :, 1, 0] = 1.0, -1.0  # channel 0: the two cells of each population cancel exactly
    phi[0, :, :, 1] = 1e-24  # channel 1: two identical populations
    out = cross_to_self_power_ratio(jnp.asarray(phi), np.ones((1, 2)), np.ones((1, 1)))
    assert float(out["M"][0, 0]) == pytest.approx(1.0)


def test_powers_are_in_the_callers_units():
    rng = np.random.default_rng(8)
    phi = _phi(rng, dtype=np.complex64)
    base = cross_to_self_power_ratio(jnp.asarray(phi), LAYERS, BANDS)
    for s in (1e-9, 1e9, 3.7):
        out = cross_to_self_power_ratio(jnp.asarray(phi) * np.complex64(s), LAYERS, BANDS)
        for key in ("P_self", "P_cross"):
            np.testing.assert_allclose(np.asarray(out[key]), np.asarray(base[key]) * s**2, rtol=1e-5)


def test_independent_random_phases_average_zero_and_a_shared_phase_does_not():
    rng = np.random.default_rng(4)
    amp = rng.uniform(0.5, 2.0, size=(1, 3, 1, 1, 1, 1))
    layers, bands = np.ones((1, 1)), np.ones((1, 1))
    indep, shared = [], []
    for _ in range(400):
        ph = np.exp(1j * rng.uniform(0, 2 * np.pi, size=(1, 3, 1, 1, 1, 1)))
        indep.append(float(cross_to_self_power_ratio(jnp.asarray(amp * ph), layers, bands)["M"][0, 0]))
        sh = np.exp(1j * rng.uniform(0, 2 * np.pi)) * np.ones((1, 3, 1, 1, 1, 1))
        shared.append(float(cross_to_self_power_ratio(jnp.asarray(amp * sh), layers, bands)["M"][0, 0]))
    indep, shared = np.asarray(indep), np.asarray(shared)
    assert abs(indep.mean()) < 3 * indep.std(ddof=1) / np.sqrt(len(indep))
    assert shared.mean() > 0.5


def test_ratio_of_sums_not_mean_of_ratios_on_a_planted_example():
    # Channel 0: two identical populations (self 2, cross 2, ratio 1). Channel 1: one active population
    # of amplitude 10 (self 100, cross 0, ratio 0). Mean of ratios 0.5; ratio of sums 2 / 102.
    phi = np.zeros((1, 2, 1, 2, 1, 1), dtype=np.complex128)
    phi[0, :, 0, 0, 0, 0] = 1.0
    phi[0, 0, 0, 1, 0, 0] = 10.0
    with jax.enable_x64():
        out = cross_to_self_power_ratio(jnp.asarray(phi), np.ones((1, 2)), np.ones((1, 1)))
    assert float(out["P_self"][0, 0]) == pytest.approx(102.0)
    assert float(out["P_cross"][0, 0]) == pytest.approx(2.0)
    assert float(out["M"][0, 0]) == pytest.approx(2.0 / 102.0)
    assert abs(float(out["M"][0, 0]) - 0.5) > 0.4


def test_self_power_zero_gives_nan_and_gradient_is_finite_elsewhere():
    phi = np.zeros((1, 2, 1, 2, 1, 1), dtype=np.complex64)
    phi[0, :, 0, 0, 0, 0] = 1.0
    layers, bands = np.eye(2), np.ones((1, 1))
    m = np.asarray(cross_to_self_power_ratio(jnp.asarray(phi), layers, bands)["M"])
    assert np.isfinite(m[0, 0]) and np.isnan(m[1, 0])

    rng = np.random.default_rng(5)
    base = _phi(rng, dtype=np.complex64)
    re, im = jnp.asarray(base.real), jnp.asarray(base.imag)

    def loss(x):
        return jnp.sum(cross_to_self_power_ratio(x + 1j * im, LAYERS, BANDS)["M"])

    eager = loss(re)
    jitted = jax.jit(loss)(re)
    np.testing.assert_allclose(np.asarray(jitted), np.asarray(eager), rtol=1e-5)
    g = jax.grad(loss)(re)
    assert g.shape == re.shape and np.all(np.isfinite(np.asarray(g)))
    gj = jax.jit(jax.grad(loss))(re)
    np.testing.assert_allclose(np.asarray(gj), np.asarray(g), rtol=1e-4, atol=1e-6)


def test_bad_arguments_are_refused_by_name_also_inside_jit():
    rng = np.random.default_rng(6)
    phi = jnp.asarray(_phi(rng, dtype=np.complex64))
    ok_l, ok_b = LAYERS, BANDS
    one_negative = ok_l.copy()
    one_negative[2, 5] = -0.5  # the layer's total weight stays positive
    bad_cases = [
        ("phi_contrib", dict(phi_contrib=phi[0], layer_masks=ok_l, band_masks=ok_b)),
        ("layer_masks", dict(phi_contrib=phi, layer_masks=ok_l[:, :5], band_masks=ok_b)),
        ("band_masks", dict(phi_contrib=phi, layer_masks=ok_l, band_masks=ok_b[:, :5])),
        ("layer_masks", dict(phi_contrib=phi, layer_masks=ok_l[0], band_masks=ok_b)),
        ("layer_masks", dict(phi_contrib=phi, layer_masks=-ok_l, band_masks=ok_b)),
        ("layer_masks", dict(phi_contrib=phi, layer_masks=one_negative, band_masks=ok_b)),
        ("band_masks", dict(phi_contrib=phi, layer_masks=ok_l, band_masks=np.where(ok_b > 0, np.nan, 0.0))),
        ("band_masks", dict(phi_contrib=phi, layer_masks=ok_l, band_masks=np.where(ok_b > 0, np.inf, 0.0))),
        ("layer_masks", dict(phi_contrib=phi, layer_masks=np.zeros_like(ok_l), band_masks=ok_b)),
        ("band_masks", dict(phi_contrib=phi, layer_masks=ok_l, band_masks=np.zeros_like(ok_b))),
        ("layer_masks", dict(phi_contrib=phi, layer_masks=np.zeros((0, 9)), band_masks=ok_b)),
    ]
    for name, kw in bad_cases:
        with pytest.raises(ValueError, match=name):
            cross_to_self_power_ratio(**kw)
        # A fixed argument gets the same check under jit (closed over, not traced).
        with pytest.raises(ValueError, match=name):
            jax.jit(lambda p, kw=kw, name=name: cross_to_self_power_ratio(
                **{**kw, "phi_contrib": p[0] if name == "phi_contrib" else p})["M"])(phi)
    # Boolean masks are accepted and equal the float ones.
    np.testing.assert_allclose(
        np.asarray(cross_to_self_power_ratio(phi, ok_l > 0, ok_b > 0)["M"]),
        np.asarray(cross_to_self_power_ratio(phi, ok_l, ok_b)["M"]),
    )


def test_cross_to_self_power_ratio_is_exported_from_analysis():
    import jaxfne.analysis as analysis

    assert analysis.cross_to_self_power_ratio is cross_to_self_power_ratio
    assert "cross_to_self_power_ratio" in analysis.__all__


def test_every_public_function_of_the_module_is_in_its_all():
    import inspect

    from jaxfne.analysis import field_spectral as module

    public = {n for n, f in vars(module).items() if inspect.isfunction(f) and f.__module__ == module.__name__ and not n.startswith("_")}
    assert public == set(module.__all__)


def test_msc_with_one_taper_counts_only_pairs_of_active_cells():
    from jaxfne.analysis import endogenous_cross_covariance_metrics

    spectra = np.array([[[1.0 + 2.0j], [0.5 - 1.0j], [0.3 + 0.1j]]], dtype=np.complex64)
    np.testing.assert_allclose(np.asarray(endogenous_cross_covariance_metrics(spectra)["msc"]), 1.0, rtol=1e-6)
    spectra[0, 2] = 0.0  # one of three cells is silent: 2 of 6 ordered pairs remain
    np.testing.assert_allclose(np.asarray(endogenous_cross_covariance_metrics(spectra)["msc"]), 1.0 / 3.0, rtol=1e-6)


def test_a_traced_negative_weight_is_not_dropped():
    # out of contract, but the sum has to stay the sum
    phi = _phi(np.random.default_rng(5), dtype=np.complex64)
    layers = np.asarray(LAYERS, dtype=np.float32).copy()
    first = int(np.flatnonzero(layers[0])[0])
    layers[0, first] = -0.5
    got = jax.jit(cross_to_self_power_ratio)(phi, layers, np.asarray(BANDS, dtype=np.float32))["M"]
    np.testing.assert_allclose(np.asarray(got), _reference(phi, layers, BANDS)["M"], rtol=1e-4)


def test_complex_weights_are_rejected_before_casting():
    phi = jnp.asarray(_phi(np.random.default_rng(12), dtype=np.complex64))
    c_layers = LAYERS.astype(np.complex64) + 1j * 0.5
    c_bands = BANDS.astype(np.complex64) + 1j * 0.5
    for name, kw in (
        ("layer_masks", dict(phi_contrib=phi, layer_masks=c_layers, band_masks=BANDS)),
        ("band_masks", dict(phi_contrib=phi, layer_masks=LAYERS, band_masks=c_bands)),
    ):
        with pytest.raises(ValueError, match=name):
            cross_to_self_power_ratio(**kw)
        with pytest.raises(ValueError, match=name):
            jax.jit(lambda p, kw=kw: cross_to_self_power_ratio(**{**kw, "phi_contrib": p})["M"])(phi)
        with pytest.raises(ValueError, match=name):
            jax.jit(cross_to_self_power_ratio)(**kw)


def test_float64_weights_out_of_target_float32_range_are_rejected_under_x64():
    with jax.enable_x64():
        phi = jnp.asarray(_phi(np.random.default_rng(13), dtype=np.complex64))
        ok_l = LAYERS.astype(np.float64)
        ok_b = BANDS.astype(np.float64)

        overflow_l = ok_l.copy()
        overflow_l[0, 0] = 1e100
        underflow_empty_l = ok_l.copy()
        underflow_empty_l[0] = 0.0
        underflow_empty_l[0, 0] = 1e-50
        underflow_neg_l = ok_l.copy()
        underflow_neg_l[0, 0] = -1e-50

        overflow_b = ok_b.copy()
        overflow_b[0, 0] = 1e100
        underflow_empty_b = ok_b.copy()
        underflow_empty_b[0] = 0.0
        underflow_empty_b[0, 0] = 1e-50

        for name, l_mask, b_mask in (
            ("layer_masks", overflow_l, ok_b),
            ("layer_masks", underflow_empty_l, ok_b),
            ("layer_masks", underflow_neg_l, ok_b),
            ("band_masks", ok_l, overflow_b),
            ("band_masks", ok_l, underflow_empty_b),
        ):
            with pytest.raises(ValueError, match=name):
                cross_to_self_power_ratio(phi, l_mask, b_mask)
            with pytest.raises(ValueError, match=name):
                jax.jit(lambda p, lm=l_mask, bm=b_mask: cross_to_self_power_ratio(p, lm, bm)["M"])(phi)


def test_float64_tiny_negative_weight_rejected_under_x64_false():
    phi = jnp.asarray(_phi(np.random.default_rng(13), dtype=np.complex64))
    ok_l = LAYERS.astype(np.float64)
    ok_b = BANDS.astype(np.float64)
    underflow_neg_l = ok_l.copy()
    underflow_neg_l[0, 0] = -1e-50
    underflow_neg_b = ok_b.copy()
    underflow_neg_b[0, 0] = -1e-50
    with jax.enable_x64(False):
        for name, l_mask, b_mask in (
            ("layer_masks", underflow_neg_l, ok_b),
            ("band_masks", ok_l, underflow_neg_b),
        ):
            with pytest.raises(ValueError, match=name):
                cross_to_self_power_ratio(phi, l_mask, b_mask)
            with pytest.raises(ValueError, match=name):
                jax.jit(lambda p, lm=l_mask, bm=b_mask: cross_to_self_power_ratio(p, lm, bm)["M"])(phi)


def test_traced_nan_in_unselected_channel_or_frequency_does_not_poison_other_outputs():
    phi_base = jnp.asarray(_phi(np.random.default_rng(14), dtype=np.complex64))
    phi_bad_c = phi_base.at[:, :, :, 0, :, :].set(jnp.nan)
    ref = cross_to_self_power_ratio(phi_base, LAYERS, BANDS)
    got_c = jax.jit(cross_to_self_power_ratio)(phi_bad_c, LAYERS.astype(np.float32), BANDS.astype(np.float32))
    assert np.all(np.isnan(np.asarray(got_c["M"][0])))
    for key in ("M", "P_self", "P_cross"):
        np.testing.assert_allclose(np.asarray(got_c[key][1:]), np.asarray(ref[key][1:]), rtol=1e-5)

    phi_bad_f = phi_base.at[:, :, :, :, 0, :].set(jnp.nan)
    got_f = jax.jit(cross_to_self_power_ratio)(phi_bad_f, LAYERS.astype(np.float32), BANDS.astype(np.float32))
    assert np.all(np.isnan(np.asarray(got_f["M"][:, 0])))
    for key in ("M", "P_self", "P_cross"):
        np.testing.assert_allclose(np.asarray(got_f[key][:, 1:]), np.asarray(ref[key][:, 1:]), rtol=1e-5)

    def loss_layer1(re_part):
        out = cross_to_self_power_ratio(re_part + 1j * jnp.asarray(phi_base.imag), LAYERS, BANDS)
        return jnp.sum(out["M"][1:])

    g = jax.jit(jax.grad(loss_layer1))(jnp.asarray(phi_bad_c.real))
    # Channels 0 and 1 belong to layer 0 (which contains NaN); layers 1 and 2 are channels 2..8.
    assert np.all(np.isfinite(np.asarray(g[:, :, :, 2:])))
