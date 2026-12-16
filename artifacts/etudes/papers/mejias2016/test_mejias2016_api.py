"""Tests for the mejias2016 lane API (P2: PORT_SPEC rows, G1/G5 closed).

Passing tests pin exact port behaviour; the Wilson-Cowan rate pair (G1)
builds and runs through the core ``rate`` route and the Granger/DAI
estimators (G5) ship in ``jaxfne.analysis``.
"""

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
from artifacts.etudes.papers.mejias2016 import mejias2016_api as L

N_SMALL = 10
DT = 0.5
D_STEPS = int(round(1.0 / DT))


def _model(tensor, seed=0, T_s=0.2):
    from jaxfne import neuronal_tensor as nt

    return jtfne.construct(
        tensor, nt.RuntimeConfiguration(seed=seed, duration_ms=T_s * 1000.0,
                                        dt_ms=DT, emitter="lif"),
    )


def _edges(model):
    el = model.params["edge_list"]
    rows = model.neuron_table()
    area = np.array([r["area"] for r in rows])
    layer = np.array([r["layer"] for r in rows])
    lab = np.array([r["cell_type"] for r in rows])
    return (np.asarray(el.pre), np.asarray(el.post), np.asarray(el.weight),
            np.asarray(el.delay_steps), area, layer, lab)


def test_build_spec_smoke():
    """The lane spec builds (fixture must build)."""
    spec = L.build_spec(n=20, seed=0)
    assert spec is not None, "fixture must build the lane spec"


def test_wilson_rate_emitter():
    """A Wilson-Cowan rate pair builds and runs (gap G1 closed by the core route)."""
    from jaxfne import neuronal_tensor as nt

    tensor = nt.NeuronalTensor(
        name="mejias2016-g1",
        areas=[nt.Area(name="V1", layers=[nt.Layer(
            name="L23", n_neurons=2,
            neuron_types=[nt.NeuronType.make("E", fraction=0.5, emitter="rate"),
                          nt.NeuronType.make("I", fraction=0.5, emitter="rate")])])],
    )
    model = jtfne.construct(
        tensor, nt.RuntimeConfiguration(seed=0, duration_ms=20.0, dt_ms=DT,
                                        emitter="rate"))
    sim = jtfne.Simulation(duration_ms=20.0, dt_ms=DT, seed=0,
                           runtime=jtfne.RuntimeConfig(recurrent_backend="edge_list"))
    signals = model.simulate(sim)
    rates = np.asarray(signals.V_m)
    assert bool(np.isfinite(rates).all()), "rate state must stay finite"
    assert int(np.sum(np.asarray(signals.spikes))) == 0, "rate route emits no spikes"
    assert signals.metadata["emitter_family"] == "rate"


def test_interlaminar_motif_exact():
    """Fig. 3A motif: L23E->L56E and L56E->L23PV exist; nothing else crosses."""
    pre, post, _, _, _, layer, lab = _edges(_model(L.build_spec(n=N_SMALL)))
    is_e = lab == "E"
    xlay = layer[pre] != layer[post]
    assert int((xlay & is_e[pre]).sum()) > 0, "fixture must wire cross-layer E edges"
    # L23E may only target L56E across layers.
    m = xlay & is_e[pre] & (layer[pre] == "L23")
    assert bool(((layer[post][m] == "L56") & is_e[post][m]).all()), \
        "L23E crosses only to L56E"
    # L56E may only target L23PV across layers (net downward inhibition).
    m = xlay & is_e[pre] & (layer[pre] == "L56")
    assert int(m.sum()) > 0, "fixture must wire the downward L56E projection"
    assert bool(((layer[post][m] == "L23") & (lab[post][m] == "PV")).all()), \
        "L56E crosses only to L23PV"
    # No inhibitory source crosses layers.
    assert int((xlay & ~is_e[pre]).sum()) == 0, "no cross-layer inhibition"


def test_ff_fb_motif_exact():
    """FF onto L23E, FB onto all four pops infra-weighted (PORT_SPEC 5-6)."""
    pre, post, weight, _, area, layer, lab = _edges(
        _model(L.build_two_area(n=N_SMALL)))
    xarea = area[pre] != area[post]
    assert int(xarea.sum()) > 0, "fixture must wire cross-area edges"
    # FF: V1 L23E -> V4 L23E only.
    ff = xarea & (area[pre] == "V1")
    assert int(ff.sum()) > 0, "fixture must wire feedforward"
    assert bool(((layer[pre][ff] == "L23") & (lab[pre][ff] == "E")).all()), \
        "FF sources are V1 L23E"
    assert bool(((layer[post][ff] == "L23") & (lab[post][ff] == "E")).all()), \
        "FF targets are V4 L23E"
    # FB: V4 L56E -> all four V1 pops.
    fb = xarea & (area[pre] == "V4")
    assert bool(((layer[pre][fb] == "L56") & (lab[pre][fb] == "E")).all()), \
        "FB sources are V4 L56E"
    targets = {(str(a), str(b)) for a, b in
               zip(layer[post][fb].tolist(), lab[post][fb].tolist())}
    assert targets == {("L23", "E"), ("L23", "PV"), ("L56", "E"), ("L56", "PV")}, \
        "FB must reach all four V1 populations"
    w_infra = np.abs(weight[fb & (layer[post] == "L56")])
    w_supra = np.abs(weight[fb & (layer[post] == "L23")])
    assert float(w_infra.mean() / w_supra.mean()) == pytest.approx(2.0), \
        "FB infra:supra weight ratio is the declared 2:1"


def test_uniform_delay_steps():
    """Every edge realizes D=1.0 ms as exactly 2 steps (PORT_SPEC 10)."""
    _, _, _, delay, _, _, _ = _edges(_model(L.build_spec(n=N_SMALL)))
    assert len(delay) > 0, "fixture must wire edges"
    assert set(delay.tolist()) == {D_STEPS}, "uniform-D delays"


def test_density_exact_totals():
    """Density sampling realizes exactly round(p*n_pre*n_post) per rule."""
    pre, _, _, _, _, _, _ = _edges(_model(L.build_spec(n=N_SMALL)))
    # 8 intra-layer rules (2 layers x E/PV x E/PV) + 2 motif rules, each
    # exact at p=0.5 with ne=8 E and ni=2 PV per layer at n=10.
    ne, ni, p = 8, 2, 0.5
    intra = (round(p * ne * ne) + round(p * ne * ni)
             + round(p * ni * ne) + round(p * ni * ni))
    motif = round(p * ne * ne) + round(p * ne * ni)
    assert int(len(pre)) == 2 * intra + motif, \
        "wired edges must equal the exact per-rule density totals"


def test_dai_granger():
    """Spectral Granger causality / DAI ships in jaxfne.analysis (gap G5 closed)."""
    from jaxfne.analysis import directionality_index, granger_spectral

    rng = np.random.default_rng(0)
    n = 2000
    x = np.zeros(n)
    y = np.zeros(n)
    ex = rng.standard_normal(n)
    ey = rng.standard_normal(n)
    for t in range(1, n):
        x[t] = 0.5 * x[t - 1] + ex[t]
        y[t] = 0.5 * y[t - 1] + 0.6 * x[t - 1] + ey[t]
    out = granger_spectral(x, y, DT, 2, np.array([10.0, 40.0]))
    assert bool((out["gc_xy"] > out["gc_yx"]).all()), "x -> y must dominate"
    dai = directionality_index(out["gc_xy"], out["gc_yx"])
    assert bool((dai > 0.0).all()), "DAI must read x -> y as positive"


def test_score_keys():
    """The lane scorer returns the analysis estimands (checklist E3)."""
    regime = L.score(np.zeros((100, 10), dtype=bool), DT)
    assert set(regime) == {"rate_hz", "cv_isi", "kappa", "active_fraction",
                           "spectral_peak_excess", "label"}, "scorer keys"
    assert regime["label"] == "silent", "empty raster must read silent"


def test_stand_in_runs_end_to_end():
    """Small S1 module simulates: finite V, spikes present, estimators return."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = _model(L.build_spec(n=N_SMALL), T_s=0.2)
        sim = L.build_sim(T_s=0.2, seed=0)
        signals = model.simulate(sim)
    spikes = np.asarray(signals.spikes)
    assert spikes.shape == (sim.n_steps, 20), "raster must cover every neuron"
    assert int(spikes.sum()) > 0, "fixture must spike"
    assert bool(np.isfinite(np.asarray(signals.V_m)).all()), "V must stay finite"
    regime = L.score(spikes, DT)
    assert regime["label"] != "silent", "driven module must not read silent"
    assert np.isfinite(regime["spectral_peak_excess"]), "Welch peak must return"


def test_manifest_records_the_realized_backend(tmp_path, monkeypatch):
    """The manifest records jax.default_backend(); a fixed "cpu" label fails here."""
    import json

    import jax

    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    out = tmp_path / "plain"
    L.run(0, "plain", str(out), n=N_SMALL, T_s=0.2)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["backend"] == "gpu", "top-level backend is the realized one"
    assert manifest["runs"][0]["backend"] == "gpu", "per-run backend is the realized one"


def test_build_rate_spec_and_pilot_smoke(tmp_path):
    """Multi-layer rate-route spec constructs, fluctuates with sigma>0, and writes manifest."""
    from jaxfne import neuronal_tensor as nt

    model_quiet = jtfne.construct(
        L.build_rate_spec(two_area=False, sigma=0.0),
        nt.RuntimeConfiguration(seed=0, duration_ms=50.0, dt_ms=DT, emitter="rate"),
    )
    model_noisy = jtfne.construct(
        L.build_rate_spec(two_area=False, sigma=0.3),
        nt.RuntimeConfiguration(seed=0, duration_ms=50.0, dt_ms=DT, emitter="rate"),
    )
    sim = jtfne.Simulation(duration_ms=50.0, dt_ms=DT, seed=0,
                           runtime=jtfne.RuntimeConfig(recurrent_backend="edge_list"))
    r_q = np.asarray(model_quiet.simulate(sim).V_m)
    r_n = np.asarray(model_noisy.simulate(sim).V_m)
    assert bool(np.isfinite(r_n).all())
    assert float(np.std(r_n - r_q)) > 0.0, "sigma>0 must perturb rate trajectory"

    entry = L.run_rate_pilot(seed=0, tag="smoke", out_dir=tmp_path / "rate_unscored", T_s=0.3)
    assert (tmp_path / "rate_unscored" / "manifest.json").is_file()
    assert entry["engine"] == "core-rate-emitter"
    assert np.isfinite(entry["dai_10hz"]) and np.isfinite(entry["dai_40hz"])


def test_linearized_transfer_psd_matches_core_rate_simulator():
    """Analytical H(iw) PSD matches simulated jaxfne emitter='rate' Welch PSD in linear regime."""
    from jaxfne import neuronal_tensor as nt
    from jaxfne.analysis import rate_welch_psd

    tau_e, tau_i = 8.0, 12.0
    w_ee, w_ei, w_ie, w_ii = 0.4, 1.5, 1.5, 0.3
    sigma = 0.01  # small noise -> linear regime around r0=1.0
    tensor = nt.NeuronalTensor(
        name="mejias-lin-check",
        areas=[nt.Area(name="V1", layers=[nt.Layer(
            name="L23", n_neurons=2,
            neuron_types=[
                nt.NeuronType.make("E", fraction=0.5, emitter="rate",
                                   emitter_params={"tau_ms": tau_e, "transfer": "x_over_one_minus_exp",
                                                   "gain": 1.0, "sigma": sigma, "r0": 1.0}),
                nt.NeuronType.make("I", fraction=0.5, emitter="rate",
                                   emitter_params={"tau_ms": tau_i, "transfer": "x_over_one_minus_exp",
                                                   "gain": 1.0, "sigma": sigma, "r0": 1.0}),
            ],
        )])],
        area_connections=[
            nt.AreaConnection("V1", "L23", "E", "V1", "L23", "E", "AMPA",
                              nt.StaticParams(dT_ms=2.0), nt.PlasticParams(w_mech=w_ee), delay_ms=0.25, probability=1.0),
            nt.AreaConnection("V1", "L23", "E", "V1", "L23", "I", "AMPA",
                              nt.StaticParams(dT_ms=2.0), nt.PlasticParams(w_mech=w_ie), delay_ms=0.25, probability=1.0),
            nt.AreaConnection("V1", "L23", "I", "V1", "L23", "E", "GABA_A",
                              nt.StaticParams(dT_ms=2.0), nt.PlasticParams(w_mech=w_ei), delay_ms=0.25, probability=1.0),
            nt.AreaConnection("V1", "L23", "I", "V1", "L23", "I", "GABA_A",
                              nt.StaticParams(dT_ms=2.0), nt.PlasticParams(w_mech=w_ii), delay_ms=0.25, probability=1.0),
        ],
    )
    dt_ms = 0.25
    T_ms = 8000.0
    model = jtfne.construct(tensor, nt.RuntimeConfiguration(seed=0, duration_ms=T_ms, dt_ms=dt_ms, emitter="rate"))
    sim = jtfne.Simulation(duration_ms=T_ms, dt_ms=dt_ms, seed=0,
                           runtime=jtfne.RuntimeConfig(recurrent_backend="edge_list"))
    rates = np.asarray(model.simulate(sim).V_m, dtype=np.float64)[400:]  # drop initial transient
    f_sim, p_sim = rate_welch_psd(rates[:, 0], dt_ms / 1000.0, win_s=1.0)
    mask = (f_sim >= 2.0) & (f_sim <= 80.0)

    W = np.array([[w_ee, -w_ei], [w_ie, -w_ii]], dtype=np.float64)
    J_mat, B_mat = L.linearized_rate_system([tau_e, tau_i], W, gain_slope=0.5, sigma=sigma)
    p_ana = L.transfer_psd(J_mat, B_mat, f_sim[mask])[:, 0]
    corr = float(np.corrcoef(np.log10(p_sim[mask]), np.log10(p_ana))[0, 1])
    ratio = float(np.median(p_sim[mask] / p_ana))
    assert corr > 0.92, f"PSD shape corr too low: {corr}"
    assert 0.5 < ratio < 2.0, f"PSD scale ratio off: {ratio}"


def test_eigenmode_gamma_alpha_and_directional_asymmetry():
    """L23 gamma (~40 Hz) and L56 alpha (~10 Hz) modes exist and FF/FB swap reverses DAI."""
    sys_nom = L.build_mejias_linear_circuit(two_area=True)
    eig = L.eigenmode_analysis(sys_nom["J"], sys_nom["labels"])
    assert eig["stable"], "nominal linearized system must be stable"
    freqs = [m["freq_hz"] for m in eig["modes"] if m["freq_hz"] > 1.0]
    assert any(30.0 <= f <= 55.0 for f in freqs), f"expected L23 gamma mode, got {freqs}"
    assert any(6.0 <= f <= 15.0 for f in freqs), f"expected L56 alpha mode, got {freqs}"

    # Faster L23 tau raises gamma frequency monotonically
    sys_fast = L.build_mejias_linear_circuit(two_area=False, tau_l23_ms=(2.5, 3.0))
    f_fast = max(m["freq_hz"] for m in L.eigenmode_analysis(sys_fast["J"])["modes"])
    f_nom = max(m["freq_hz"] for m in eig["modes"])
    assert f_fast > f_nom

    # Directional asymmetry: FF-dominated vs FB-reversed
    f_eval = np.array([10.0, 40.0])
    d_nom = L.directional_asymmetry_spectrum(sys_nom["J"], sys_nom["B"], f_eval, [0, 1, 2, 3], [4, 5, 6, 7])
    sys_rev = L.build_mejias_linear_circuit(two_area=True, w_ff=0.05, w_fb_infra=0.9)
    d_rev = L.directional_asymmetry_spectrum(sys_rev["J"], sys_rev["B"], f_eval, [0, 1, 2, 3], [4, 5, 6, 7])
    assert d_nom[1] > 0.0 and d_rev[0] < 0.0
    assert d_nom[1] > d_rev[1]


def test_pole_residue_expansion_and_sensitivity_match():
    """Pole-residue expansion equals direct H(iw) and d(lam)/dW matches finite differences."""
    sys_nom = L.build_mejias_linear_circuit(two_area=True)
    J, B, W, taus = sys_nom["J"], sys_nom["B"], sys_nom["W"], sys_nom["taus_ms"]
    decomp = L.pole_residue_decomposition(J, B, labels=sys_nom["labels"])
    evals, R = decomp["evals"], decomp["residues"]
    eye_n = np.eye(J.shape[0], dtype=np.complex128)
    for f_hz in (5.0, 10.0, 30.0, 60.0):
        s = 1j * 2.0 * np.pi * f_hz
        H_dir = np.linalg.solve(s * eye_n - J, B)
        H_res = np.sum(R / (s - evals)[:, None, None], axis=0)
        assert np.allclose(H_res, H_dir, rtol=1e-11, atol=1e-12)

    # Analytical pole sensitivity vs central finite difference on W[0, 1] (L23I -> L23E)
    g_mode = max([m for m in decomp["modes"] if m["lambda"].imag > 0], key=lambda m: m["freq_hz"])
    a_mode = max([m for m in decomp["modes"] if m["lambda"].imag > 0 and m["freq_hz"] <= 15.0], key=lambda m: m["freq_hz"])
    assert 0.40 <= g_mode["quality_factor_Q"] < 0.50
    assert 0.40 <= a_mode["quality_factor_Q"] < 0.50
    sens = L.pole_weight_sensitivity(decomp, g_mode["index"], taus, gain_slope=0.5)
    eps = 1e-6
    W_p, W_m = W.copy(), W.copy()
    W_p[0, 1] += eps
    W_m[0, 1] -= eps
    Jp, _ = L.linearized_rate_system(taus, W_p, gain_slope=0.5, sigma=0.02)
    Jm, _ = L.linearized_rate_system(taus, W_m, gain_slope=0.5, sigma=0.02)
    ev_p = np.linalg.eigvals(Jp)
    ev_m = np.linalg.eigvals(Jm)
    lam0 = g_mode["lambda"]
    lp = ev_p[int(np.argmin(np.abs(ev_p - lam0)))]
    lm = ev_m[int(np.argmin(np.abs(ev_m - lam0)))]
    fd = (lp - lm) / (2.0 * eps)
    assert np.isclose(sens[0, 1], fd, rtol=1e-5, atol=1e-6)


def test_generation_vs_expression_residue_cancellation():
    """Orthogonal observation C_perp leaves poles identical while suppressing gamma residue >1e6x."""
    sys_nom = L.build_mejias_linear_circuit(two_area=True)
    res = L.generation_vs_expression_demo(sys_nom)
    assert res["std_gamma_residue_norm"] > 0.05
    assert res["perp_gamma_residue_norm"] < 1e-12
    assert res["std_gamma_residue_norm"] / max(res["perp_gamma_residue_norm"], 1e-24) > 1e6


def test_mejias_original_rate_spec_weight_parity_and_rhythm_separation():
    """Realized weights match OpenSourceBrain/MejiasEtAl2016 exact J & W, separating L2/3 gamma vs L5/6 alpha."""
    from jaxfne import neuronal_tensor as nt
    from jaxfne._construct_rate import rate_edge_arrays
    from jaxfne.analysis import rate_welch_psd

    model = jtfne.construct(
        L.build_mejias_original_rate_spec(two_area=True, s=0.05, gw=1.0, i_e=8.0, seed=0),
        nt.RuntimeConfiguration(seed=0, duration_ms=4000.0, dt_ms=0.2, emitter="rate"),
    )
    arr = rate_edge_arrays(model)
    rows = model.neuron_table()
    idx = {(str(r["area"]), str(r["layer"]), str(r["cell_type"])): i for i, r in enumerate(rows)}
    n = len(rows)
    w_mat = np.zeros((n, n), dtype=np.float64)
    for p, q, wt in zip(arr["pre"], arr["post"], arr["weight"], strict=True):
        w_mat[int(q), int(p)] += float(wt)

    # Exact local J in V1 L23: [[1.5, -3.25], [3.5, -2.5]]
    v1_e2, v1_i2 = idx[("V1", "L23", "E")], idx[("V1", "L23", "PV")]
    v1_e5, _v1_i5 = idx[("V1", "L56", "E")], idx[("V1", "L56", "PV")]
    v4_e2, v4_e5 = idx[("V4", "L23", "E")], idx[("V4", "L56", "E")]
    assert np.isclose(w_mat[v1_e2, v1_e2], 1.5, atol=1e-5)
    assert np.isclose(w_mat[v1_e2, v1_i2], -3.25, atol=1e-5)
    assert np.isclose(w_mat[v1_i2, v1_e2], 3.5, atol=1e-5)
    assert np.isclose(w_mat[v1_i2, v1_i2], -2.5, atol=1e-5)
    # Interlaminar + interareal FF/FB
    assert np.isclose(w_mat[v1_e5, v1_e2], 1.0, atol=1e-5)
    assert np.isclose(w_mat[v1_i2, v1_e5], 0.75, atol=1e-5)
    assert np.isclose(w_mat[v4_e2, v1_e2], 1.0, atol=1e-5)
    assert np.isclose(w_mat[v1_e2, v4_e5], 0.1, atol=1e-5)
    assert np.isclose(w_mat[v1_e5, v4_e5], 0.95, atol=1e-5)

    # Isolated layers (coupled_interlaminar=False) show fast L2/3 vs slow L5/6 peak separation
    iso_model = jtfne.construct(
        L.build_mejias_original_rate_spec(two_area=False, coupled_interlaminar=False, i_e=4.0, seed=0),
        nt.RuntimeConfiguration(seed=0, duration_ms=4000.0, dt_ms=0.2, emitter="rate"),
    )
    sig = iso_model.simulate(
        jtfne.Simulation(duration_ms=4000.0, dt_ms=0.2, seed=0, runtime=jtfne.RuntimeConfig(recurrent_backend="edge_list"))
    )
    rates = np.asarray(sig.V_m, dtype=np.float64)[5000:]  # discard 1 s transient
    i_rows = iso_model.neuron_table()
    e2 = [i for i, r in enumerate(i_rows) if r["layer"] == "L23" and r["cell_type"] == "E"][0]
    e5 = [i for i, r in enumerate(i_rows) if r["layer"] == "L56" and r["cell_type"] == "E"][0]
    f2, p2 = rate_welch_psd(rates[:, e2], 0.0002, win_s=1.0)
    f5, p5 = rate_welch_psd(rates[:, e5], 0.0002, win_s=1.0)
    pk2 = float(f2[int(np.argmax(p2[1:])) + 1])
    pk5 = float(f5[int(np.argmax(p5[1:])) + 1])
    assert pk2 > pk5 and 20.0 <= pk2 <= 60.0 and 4.0 <= pk5 <= 16.0


def test_mejias_var_stability_and_safe_band_dai():
    from mejias2016_api import (
        DAI_DENOM_EPS,
        FREQS_ALPHA_HZ,
        FREQS_GAMMA_HZ,
        safe_band_dai,
        var_companion_spectral_radius,
    )

    assert FREQS_ALPHA_HZ == (6.0, 9.0, 12.0, 15.0, 18.0)
    assert FREQS_GAMMA_HZ == (30.0, 40.0, 50.0, 60.0, 70.0)
    assert DAI_DENOM_EPS == 1e-12

    rng = np.random.default_rng(0)
    x_st = np.zeros(400)
    y_st = np.zeros(400)
    for t in range(1, 400):
        x_st[t] = 0.5 * x_st[t - 1] + 0.1 * rng.standard_normal()
        y_st[t] = 0.4 * y_st[t - 1] + 0.2 * x_st[t - 1] + 0.1 * rng.standard_normal()
    assert var_companion_spectral_radius(x_st, y_st, 2) < 1.0

    t_un = np.arange(50, dtype=float)
    x_un = 1.1 ** t_un
    y_un = 1.1 ** t_un + 1e-3 * rng.standard_normal(50)
    assert var_companion_spectral_radius(x_un, y_un, 1) > 1.0

    dai_ok = safe_band_dai([0.3, 1e-15], [0.1, 1e-15])
    assert dai_ok["n_valid_bins"] == 1
    assert dai_ok["n_near_zero_denom"] == 1
    assert np.isclose(dai_ok["mean_dai"], 0.5, atol=1e-12)

    dai_zero = safe_band_dai([1e-15, 0.0], [1e-15, 0.0])
    assert dai_zero["mean_dai"] is None
    assert dai_zero["n_valid_bins"] == 0
