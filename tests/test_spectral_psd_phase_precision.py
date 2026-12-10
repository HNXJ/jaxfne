"""spectrolaminar_psd_jax keeps its DFT phase exact in float32 over long recordings (T-55 item 11).

The phase of sample n at frequency f is f * n / fs cycles. Formed as (f / fs) * n in float32 it
lost ~log2(n) bits, and the rounding of f / fs shifted every frequency by ~6e-8 relative: on
broadband noise the PSD missed a float64 DFT at the same float32 frequencies by 2.4e-4 (10 s) to
2e-2 (1000 s) of its peak. The exact remainder reduction stays near 1e-6.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne.analysis.spectral import spectrolaminar_psd_jax

FS = 1000.0
FREQS = np.linspace(1.0, 150.0, 96, dtype=np.float32)  # the default band


def _float64_psd(x: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    n = x.shape[0]
    f64 = freqs.astype(np.float64)
    basis = np.exp(-1j * 2.0 * np.pi * (f64[:, None] / FS) * np.arange(n)[None, :])
    return np.abs(basis @ x.astype(np.float64)) / n


@pytest.mark.parametrize("duration_s", [10.0, 100.0])
def test_psd_matches_float64_dft_on_broadband_noise(duration_s):
    n = int(duration_s * FS)
    rng = np.random.default_rng(0)
    brown = np.cumsum(rng.standard_normal(n))
    x = np.stack([rng.standard_normal(n), (brown - brown.mean()) / brown.std()], axis=1)
    x = x.astype(np.float32)
    got = np.asarray(spectrolaminar_psd_jax(jnp.asarray(x[None]), FS, jnp.asarray(FREQS)), dtype=np.float64)
    ref = _float64_psd(x, FREQS)
    assert got.shape == ref.shape == (FREQS.size, 2)
    rel = np.abs(got - ref).max(axis=0) / ref.max(axis=0)
    assert rel.max() < 2e-5, rel


def test_psd_phase_reduction_keeps_dtype_and_short_inputs():
    out = spectrolaminar_psd_jax(jnp.ones((2, 64, 3), dtype=jnp.float32), FS, jnp.asarray(FREQS))
    assert out.dtype == jnp.float32 and out.shape == (FREQS.size, 3)
    one = spectrolaminar_psd_jax(jnp.ones((1, 1, 2), dtype=jnp.float32))
    assert one.shape == (96, 2)
    np.testing.assert_allclose(np.asarray(one), 1.0, rtol=1e-6)


def test_spectrolaminar_psd_zero_input_grad_and_aperiodic_dc_no_warning():
    """F2 & F11b: zero-input |z| AD returns finite 0.0 and DC freqs[0]=0.0 triggers no log10 warning."""
    import warnings
    import jax
    from jaxfne.analysis.spectral import aperiodic_spectral_peak

    zeros = jnp.zeros((1, 32, 4), dtype=jnp.float32)
    freqs = jnp.linspace(5.0, 50.0, 8, dtype=jnp.float32)
    g = jax.grad(lambda s: jnp.sum(spectrolaminar_psd_jax(s, 1000.0, freqs)))(zeros)
    assert np.all(np.isfinite(np.asarray(g))) and np.all(np.asarray(g) == 0.0)

    freqs_dc = np.linspace(0.0, 100.0, 101)
    pxx_dc = 1.0 / np.maximum(freqs_dc, 1.0) ** 2
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always", RuntimeWarning)
        out = aperiodic_spectral_peak(
            freqs_dc, pxx_dc, fit_lo_hz=2.0, fit_hi_hz=100.0, band_lo_hz=10.0, band_hi_hz=60.0
        )
    assert np.isfinite(out["peak_excess"])
    assert not any("divide by zero" in str(w.message) for w in rec)
