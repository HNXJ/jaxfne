"""Unit tests for the mazzoni2015 lane API (P2 + S-GT1 + B8 smoke)."""

import os
import sys
from pathlib import Path

_repo_root = Path(__file__).resolve().parents[4]
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import pytest

import jaxfne as jtfne
assert "site-packages" not in jtfne.__file__, (
    "P-025: expected the repo jaxfne on sys.path, not site-packages"
)
from jaxfne import neuronal_tensor as nt
from artifacts.etudes.papers.mazzoni2015 import mazzoni2015_api as M


def test_build_spec_connectivity_and_delays():
    """Network realizes p=0.2, E/I counts, AMPA/GABA mechanisms and 1 ms delay."""
    dt_ms = 0.5
    model = jtfne.construct(
        M.build_spec(n_e=40, n_i=10, seed=0),
        nt.RuntimeConfiguration(seed=0, duration_ms=50.0, dt_ms=dt_ms, emitter="lif"),
    )
    rows = model.neuron_table()
    assert len(rows) == 50
    assert sum(1 for r in rows if r["cell_type"] == "E") == 40
    assert sum(1 for r in rows if r["cell_type"] == "I") == 10
    el = model.params["edge_list"]
    delays = np.asarray(el.delay_steps)
    assert len(delays) > 0
    assert set(delays.tolist()) == {int(round(M.DELAY_MS / dt_ms))}


def test_rws_sign_convention_and_lag_shift():
    """RWS shifts AMPA by +6 ms and weights |GABA| by alpha=1.65."""
    dt_ms = 1.0
    T = 40
    spikes = np.zeros((T, 2), dtype=bool)
    spikes[5, 0] = True   # single E spike at t=5 ms
    spikes[20, 1] = True  # single I spike at t=20 ms
    cell_types = np.array(["E", "I"])
    proxies = M.compute_rws_proxies(spikes, cell_types, dt_ms)
    # AMPA trace starts at t=5; after 6 ms lag it appears at t=11.
    ampa = proxies["_ampa_mag"]
    gaba = proxies["_gaba_mag"]
    expected_rws = np.zeros(T)
    expected_rws[6:] = ampa[:-6]
    expected_rws += M.RWS_ALPHA * gaba
    expected_rws = (expected_rws - expected_rws.mean()) / expected_rws.std()
    assert np.allclose(proxies["RWS"], expected_rws, rtol=1e-12, atol=1e-12)
    # Peak from E spike in RWS occurs at t=11 (5 + 6 ms), not t=5.
    assert int(np.argmax(proxies["RWS"][:18])) == 11


def test_hagen_substitute_lfp_null_and_dipole_inversion():
    """Zero spikes give zero LFP (null); active spikes produce depth-inverting LFP (positive)."""
    dt_ms = 0.5
    T = 120
    cell_types = np.array(["E", "E", "I"])
    zeros = np.zeros((T, 3), dtype=bool)
    lfp_zero, depths = M.compute_hagen_substitute_lfp(zeros, cell_types, dt_ms)
    assert lfp_zero.shape == (T, len(depths))
    assert np.allclose(lfp_zero, 0.0)

    active = np.zeros((T, 3), dtype=bool)
    active[10, 0] = True
    active[25, 2] = True
    lfp_act, _ = M.compute_hagen_substitute_lfp(active, cell_types, dt_ms)
    assert bool(np.isfinite(lfp_act).all())
    assert float(np.max(np.abs(lfp_act))) > 0.0
    # Shallow apical contact (60 um) and deep somatic contact (500 um) must invert polarity.
    assert float(np.corrcoef(lfp_act[:, 0], lfp_act[:, -1])[0, 1]) < 0.0


def test_run_pilot_smoke_and_scored_refusal(tmp_path):
    """Unscored pilot runs end-to-end and refuses scored/ paths."""
    with pytest.raises(SystemExit):
        M.run_pilot(seed=0, tag="bad", out_dir=tmp_path / "scored", n_e=20, n_i=5, T_s=0.1)

    res = M.run_pilot(
        seed=0, tag="smoke", out_dir=tmp_path / "unscored",
        n_e=20, n_i=5, T_s=0.15, dt_ms=0.5, thalamic_rate_per_ms=1.5,
    )
    assert (tmp_path / "unscored" / "manifest.json").is_file()
    assert "RWS" in res["r2_summary"]
    assert 0.0 <= res["r2_summary"]["RWS"]["mean_r2"] <= 1.0


def test_nested_m1_beats_m0_on_delayed_receptor_truth():
    """On a purely delayed receptor sum, M1 strictly beats M0 on held-out R^2 and latency."""
    rng = np.random.default_rng(7)
    dt_ms = 0.5
    T = 800
    a_tr, g_tr = rng.standard_normal(T), rng.standard_normal(T)
    a_te, g_te = rng.standard_normal(T), rng.standard_normal(T)

    def _truth(a, g):
        return (2.0 * M._shift_causal(a, 8) - 1.5 * M._shift_causal(g, 2))[:, None]

    fitted = M.fit_nested_transfer_models(a_tr, g_tr, _truth(a_tr, g_tr), dt_ms)
    preds = M.predict_nested_transfer_models(fitted, a_te, g_te)
    y_te = _truth(a_te, g_te)
    m0 = M.evaluate_heldout_fidelity(y_te, preds["M0"], dt_ms)
    m1 = M.evaluate_heldout_fidelity(y_te, preds["M1"], dt_ms)
    assert m1["r2"] > 0.99 and m1["r2"] > m0["r2"] + 0.5
    assert m1["latency_err_ms"] <= m0["latency_err_ms"]


def test_nested_m2_beats_m0_and_m1_on_dispersive_filter_truth():
    """On a multi-tap frequency-dependent cable filter, M2 strictly beats M0 and M1."""
    rng = np.random.default_rng(11)
    dt_ms = 0.5
    T = 1000
    a_tr, g_tr = rng.standard_normal(T), rng.standard_normal(T)
    a_te, g_te = rng.standard_normal(T), rng.standard_normal(T)
    k_a = np.where(np.arange(16) >= 4, np.exp(-(np.arange(16) - 4) / 3.5), 0.0)
    k_g = -0.8 * np.where(np.arange(16) >= 2, np.exp(-(np.arange(16) - 2) / 5.0), 0.0)

    def _truth(a, g):
        ya = np.convolve(a, k_a)[:len(a)]
        yg = np.convolve(g, k_g)[:len(g)]
        return (ya + yg)[:, None]

    fitted = M.fit_nested_transfer_models(a_tr, g_tr, _truth(a_tr, g_tr), dt_ms, kernel_ms=12.0)
    preds = M.predict_nested_transfer_models(fitted, a_te, g_te)
    y_te = _truth(a_te, g_te)
    m0 = M.evaluate_heldout_fidelity(y_te, preds["M0"], dt_ms)
    m1 = M.evaluate_heldout_fidelity(y_te, preds["M1"], dt_ms)
    m2 = M.evaluate_heldout_fidelity(y_te, preds["M2"], dt_ms)
    assert m2["r2"] > 0.98
    assert m2["r2"] > m1["r2"] > m0["r2"]
    assert m2["phase_err_gamma_deg"] < m1["phase_err_gamma_deg"]
    assert m2["log10_psd_mae"] < m1["log10_psd_mae"]


def test_zero_input_null_produces_finite_fidelity():
    """Zero currents and zero LFP produce zero prediction and finite metrics without NaN."""
    dt_ms = 0.5
    z = np.zeros(200, dtype=np.float64)
    y = np.zeros((200, 2), dtype=np.float64)
    fitted = M.fit_nested_transfer_models(z, z, y, dt_ms)
    preds = M.predict_nested_transfer_models(fitted, z, z)
    for name, p in preds.items():
        assert np.allclose(p, 0.0)
        met = M.evaluate_heldout_fidelity(y, p, dt_ms)
        assert all(np.isfinite(v) for v in met.values()), name
