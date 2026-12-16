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


def test_cable_modal_decomposition_matches_direct_transfer():
    """Sum of R_k/(iw + mu_k) equals L_eff(G + iwC)^-1 B_syn; uniform mode has 0 residue."""
    ops = M.build_cable_operators()
    mod = M.cable_modal_decomposition(ops)
    assert mod["uniform_mode_residue_norm"] < 1e-12

    C, G, L_eff, B_syn = ops["C"], ops["G"], ops["L_eff"], ops["B_syn"]
    mu, R = mod["mu_ms_inv"], mod["residues"]
    for f_hz in (5.0, 25.0, 60.0, 120.0):
        w_ms = 2.0 * np.pi * f_hz / 1000.0
        H_direct = L_eff @ np.linalg.solve(G + 1j * w_ms * C, B_syn)
        H_modal = np.sum(R / (1j * w_ms + mu)[:, None, None], axis=0)
        assert np.allclose(H_modal, H_direct, rtol=1e-10, atol=1e-12)


def test_m3_reduced_order_transfer_on_cable_truth():
    """M3(K=2) achieves >0.99 held-out R^2 with 5 params/depth and K=3 >= K=1."""
    ops = M.build_cable_operators(ampa_max_um=120.0, cm_uF_cm2=2.0, ra_ohm_cm=600.0)
    mod = M.cable_modal_decomposition(ops)
    dt_ms = 0.2
    rng = np.random.default_rng(19)
    a_tr, g_tr = rng.standard_normal(1500), rng.standard_normal(1500)
    a_te, g_te = rng.standard_normal(1500), rng.standard_normal(1500)

    def _exact_cable_lfp(a, g):
        y = np.zeros((len(a), len(ops["depths"])), dtype=np.float64)
        for k in range(len(mod["mu_ms_inv"])):
            if mod["h2_energy"][k] <= 1e-12:
                continue
            za = M._filter_exponential_mode(a, float(mod["mu_ms_inv"][k]), dt_ms)
            zg = M._filter_exponential_mode(g, float(mod["mu_ms_inv"][k]), dt_ms)
            y += za[:, None] * mod["residues"][k, :, 0][None, :]
            y += zg[:, None] * mod["residues"][k, :, 1][None, :]
        return y

    y_tr, y_te = _exact_cable_lfp(a_tr, g_tr), _exact_cable_lfp(a_te, g_te)
    f1 = M.fit_m3_modal_transfer(a_tr, g_tr, y_tr, dt_ms, mod, n_modes=1)
    f2 = M.fit_m3_modal_transfer(a_tr, g_tr, y_tr, dt_ms, mod, n_modes=2)
    f3 = M.fit_m3_modal_transfer(a_tr, g_tr, y_tr, dt_ms, mod, n_modes=3)
    assert f2["n_params_per_depth"] == 5  # bias + 2*(AMPA, GABA)
    r2_1 = M.evaluate_heldout_fidelity(y_te, M.predict_m3_modal_transfer(f1, a_te, g_te), dt_ms)["r2"]
    r2_2 = M.evaluate_heldout_fidelity(y_te, M.predict_m3_modal_transfer(f2, a_te, g_te), dt_ms)["r2"]
    r2_3 = M.evaluate_heldout_fidelity(y_te, M.predict_m3_modal_transfer(f3, a_te, g_te), dt_ms)["r2"]
    assert r2_2 > 0.99
    assert r2_3 >= r2_1


def test_exact_h2_gram_matches_frequency_quadrature():
    """Analytical Gram-matrix H2 truncation error matches frequency quadrature to < 1%."""
    ops = M.build_cable_operators(ampa_max_um=120.0, cm_uF_cm2=2.0, ra_ohm_cm=600.0)
    mod = M.cable_modal_decomposition(ops)
    h2 = M.exact_h2_truncation_metrics(mod, k_list=(1, 2, 3))
    mu, R = mod["mu_ms_inv"], mod["residues"]
    nz = [int(i) for i in mod["ranked_indices"] if mod["h2_energy"][i] > 1e-12]

    # Log-spaced frequency grid up to 1e4 rad/ms (exact Parseval integral is 1/pi * int_0^inf ||H||^2 dw)
    ws = np.geomspace(1e-5, 1e4, 2500)
    H_full = np.sum(R[:, None, :, :] / (mu[:, None, None, None] + 1j * ws[None, :, None, None]), axis=0)
    norm_full_sq = float(np.trapezoid(np.sum(np.abs(H_full) ** 2, axis=(1, 2)), ws) / np.pi)
    assert np.isclose(h2["total_h2_sq"], norm_full_sq, rtol=0.01)

    for k in (1, 2, 3):
        sel = nz[:k]
        H_k = np.sum(R[sel, None, :, :] / (mu[sel, None, None, None] + 1j * ws[None, :, None, None]), axis=0)
        err_sq = float(np.trapezoid(np.sum(np.abs(H_full - H_k) ** 2, axis=(1, 2)), ws) / np.pi)
        quad_rel = float(np.sqrt(err_sq / norm_full_sq))
        assert np.isclose(h2["by_k"][k]["rel_h2_err"], quad_rel, rtol=0.01, atol=1e-4)
    assert h2["by_k"][3]["rel_h2_err"] <= h2["by_k"][2]["rel_h2_err"] <= h2["by_k"][1]["rel_h2_err"]


def test_mazzoni_table4_mgt1_and_complex_cross_spectra(tmp_path):
    from mazzoni2015_api import (
        compute_mazzoni_table4_cable_lfp,
        evaluate_complex_cross_spectral_agreement,
        evaluate_dryad_j5r51_reference,
    )

    rng = np.random.default_rng(7)
    spikes = rng.binomial(1, 0.02, size=(600, 20)).astype(np.float32)
    ctypes = np.array(["E"] * 16 + ["I"] * 4)
    lfp_mgt1, depths = compute_mazzoni_table4_cable_lfp(spikes, ctypes, 0.2)
    assert lfp_mgt1.shape == (600, 6)
    assert len(depths) == 6
    assert bool(np.isfinite(lfp_mgt1).all()) and float(np.std(lfp_mgt1)) > 0.0

    # Complex cross-spectral exact + known 30-degree phase shift check at 50 Hz
    dt_ms = 0.2
    t_ms = np.arange(2000) * dt_ms
    sig = np.sin(2.0 * np.pi * 50.0 * t_ms / 1000.0)
    sig_shift = np.sin(2.0 * np.pi * 50.0 * t_ms / 1000.0 - np.radians(30.0))
    phi_true = np.column_stack([sig, sig])
    phi_same = np.column_stack([sig, sig])
    phi_shift = np.column_stack([sig_shift, sig_shift])

    cs_same = evaluate_complex_cross_spectral_agreement(phi_true, phi_same, dt_ms)
    assert cs_same["coherence_gamma"] > 0.99
    assert cs_same["abs_phase_err_gamma_deg"] < 1.0
    assert cs_same["complex_corr_gamma"] > 0.99

    cs_shift = evaluate_complex_cross_spectral_agreement(phi_true, phi_shift, dt_ms)
    assert cs_shift["coherence_gamma"] > 0.99
    assert 27.0 <= cs_shift["abs_phase_err_gamma_deg"] <= 33.0
    assert cs_shift["phase_resultant_gamma"] > 0.99

    missing = evaluate_dryad_j5r51_reference(tmp_path / "missing_dryad")
    assert missing["available"] is False
    dryad_dir = tmp_path / "dryad"
    dryad_dir.mkdir()
    np.savetxt(dryad_dir / "electrode_LFP15.out", rng.standard_normal((20, 4)))
    present = evaluate_dryad_j5r51_reference(dryad_dir)
    assert present["available"] is True
    assert present["files"]["electrode_LFP15.out"]["n_channels"] == 4


def test_mazzoni_matched_grid_dt_sensitivity_and_window_ms():
    from mazzoni2015_api import (
        evaluate_complex_cross_spectral_agreement,
        evaluate_timestep_sensitivity_matched_grid,
    )

    # window_ms=204.8 preserves low-band coherence at dt=0.05 ms
    dt_fine = 0.05
    t_ms = np.arange(8000) * dt_fine
    sig = np.sin(2.0 * np.pi * 10.0 * t_ms / 1000.0) + 0.5 * np.sin(2.0 * np.pi * 50.0 * t_ms / 1000.0)
    phi = np.column_stack([sig, sig])
    cs = evaluate_complex_cross_spectral_agreement(phi, phi, dt_fine, window_ms=204.8)
    assert cs["coherence_low"] > 0.99
    assert cs["coherence_gamma"] > 0.99

    rng = np.random.default_rng(11)
    spk_fit = rng.binomial(1, 0.005, size=(4000, 20)).astype(np.float32)
    spk_test = rng.binomial(1, 0.005, size=(4000, 20)).astype(np.float32)
    ctypes = np.array(["E"] * 16 + ["I"] * 4)
    diag = evaluate_timestep_sensitivity_matched_grid(spk_fit, spk_test, ctypes)
    assert diag["input_spike_totals_equal"] is True
    assert diag["observation_grid_dt_ms"] == 0.2
    for key in ("dt_0p05ms", "dt_0p1ms", "dt_0p2ms"):
        assert key in diag["per_dt"]
        assert diag["per_dt"][key]["m3_k3_matched_grid"]["cross_spec"]["coherence_low"] > 0.0


def test_mazzoni_zoh_drive_and_refractory_dt_consistency():
    import jaxfne as J
    from jaxfne import neuronal_tensor as nt
    from mazzoni2015_api import build_sim, build_spec

    di_rate = 0.35 / (10.0 * (1.0 - float(np.exp(-0.2 / 10.0))))
    rates = []
    for dt_ms in (0.2, 0.1, 0.05):
        model = J.construct(
            build_spec(n_e=80, n_i=20, seed=100, drive_i_mV_per_ms=di_rate, dt_ms=dt_ms),
            nt.RuntimeConfiguration(seed=100, duration_ms=300.0, dt_ms=dt_ms, emitter="lif"),
        )
        sig = model.simulate(build_sim(1.5, T_s=0.3, dt_ms=dt_ms, seed=100))
        spk = np.asarray(sig.spikes, dtype=bool)
        burn = int(round(50.0 / dt_ms))
        rates.append(float(spk[burn:].sum() / (0.25 * spk.shape[1])))
    assert min(rates) > 1.0
    assert max(rates) / min(rates) <= 1.25
