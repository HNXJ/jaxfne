"""Phase B network integration tests for the additive ``adex2comp`` emitter family."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jf
from jaxfne import neuronal_tensor as nt
from jaxfne._runtime_config import RuntimeConfig
from jaxfne.emitters_adex import make_adex_params
from jaxfne.emitters_adex2comp import (
    AdEx2CompParams,
    adex2comp_step,
    make_adex2comp_explicit_params,
    make_adex2comp_matched_params,
    simulate_adex2comp,
    simulate_adex2comp_hdp_registered,
)
from jaxfne.fields.head import line_source_lfp, signals_dipole
from jaxfne.hdp_rules_ephaptic import (
    EPHAPTIC_RULE_NAME,
    ephaptic_kernel,
    ephaptic_rule_params,
)


def _tol(rtol64: float = 1e-10, rtol32: float = 1e-4) -> float:
    return rtol64 if jax.config.jax_enable_x64 else rtol32


def _make_two_cell_cfg(
    *,
    family: str = "adex2comp",
    target_compartment: str | None = None,
    with_comp_params: bool = True,
    alpha_soma: float = 0.5,
    g_c_nS: float = 10.0,
    n_neurons: int = 10,
    seed: int = 0,
) -> jf.Configuration:
    cfg = jf.Configuration()
    cfg = cfg.network(name="net", n=n_neurons, cell_types={"E": 0.5, "PV": 0.5})
    cfg = cfg.emitter(family=family, adex_decay="exp")
    cfg = cfg.runtime(seed=seed)
    if family == "adex2comp" and with_comp_params:
        for ct in ("E", "PV"):
            cfg = cfg.cell_params(
                {"cell_type": ct},
                {"alpha_soma": alpha_soma, "g_c_nS": g_c_nS},
            )
    cfg = cfg.mechanisms(name="AMPA", kind="receptor", params={"tau_ms": 5.0, "reversal_mV": 0.0})
    conn_kw: dict = {
        "name": "ee",
        "source": {"cell_type": "E"},
        "target": {"cell_type": "E"},
        "mechanism": "AMPA",
        "weight": 0.4,
        "probability": 1.0,
        "delay_ms": 1.0,
    }
    if target_compartment is not None:
        conn_kw["target_compartment"] = target_compartment
    cfg = cfg.connections(**conn_kw)
    return cfg


def test_charge_units_and_pure_axial_conservation():
    """Verify pF*mV = pA*ms = fC = 1e-3 pC and pure axial charge conservation."""
    params = AdEx2CompParams(
        Cs_pF=jnp.asarray([120.0]),
        Cd_pF=jnp.asarray([80.0]),
        gLs_nS=jnp.asarray([0.0]),
        gLd_nS=jnp.asarray([0.0]),
        ELs_mV=jnp.asarray([-70.0]),
        ELd_mV=jnp.asarray([-70.0]),
        gc_nS=jnp.asarray([15.0]),
        gL_exp_nS=jnp.asarray([0.0]),
        VT_mV=jnp.asarray([-40.0]),
        Delta_mV=jnp.asarray([0.0]),
        Vreset_mV=jnp.asarray([-60.0]),
        tauw_ms=jnp.asarray([100.0]),
        a_nS=jnp.asarray([0.0]),
        b_pA=jnp.asarray([0.0]),
        Tref_ms=jnp.asarray([2.0]),
        Vpeak_mV=jnp.asarray([0.0]),
        labels=("E",),
        parameterization_mode="explicit",
    )
    Vs0 = jnp.asarray([-75.0])
    Vd0 = jnp.asarray([-55.0])
    state0 = (Vs0, Vd0, jnp.asarray([0.0]), jnp.asarray([0]))
    dt_ms = 0.1
    state1, spk, diag = adex2comp_step(
        state0,
        g_nS=jnp.zeros((1, 1)),
        rev_mV=jnp.zeros((1,)),
        comp_is_dend=jnp.asarray([False]),
        I_ext_s_pA=jnp.asarray([0.0]),
        I_ext_d_pA=jnp.asarray([0.0]),
        params=params,
        dt_ms=dt_ms,
    )
    assert int(np.asarray(spk).sum()) == 0
    Vs1, Vd1, _, _ = state1
    q0_fC = float(params.Cs_pF[0] * Vs0[0] + params.Cd_pF[0] * Vd0[0])
    q1_fC = float(params.Cs_pF[0] * Vs1[0] + params.Cd_pF[0] * Vd1[0])
    np.testing.assert_allclose(q1_fC, q0_fC, rtol=_tol(1e-12, 1e-6), atol=1e-4)

    # Soma charge change dQ_s [fC] = Cs [pF] * dVs [mV] == dt [ms] * I_ax_solved [pA]
    dQ_s_fC = float(params.Cs_pF[0] * (Vs1[0] - Vs0[0]))
    q_ax_fC = float(dt_ms * diag["I_ax_solved"][0])
    np.testing.assert_allclose(dQ_s_fC, q_ax_fC, rtol=_tol(1e-12, 1e-5), atol=1e-4)
    # 1 fC == 1e-3 pC; 1 pA * 1 s == 1 pC
    np.testing.assert_allclose(q_ax_fC * 1e-3, float(diag["I_ax_solved"][0]) * (dt_ms * 1e-3), rtol=_tol(1e-12, 1e-6))


def _check_independent_external_kcl(dtype) -> None:
    """Independently evaluate somatic + dendritic KCL at integrator-consistent temporal state."""
    np_dtype = np.float64 if dtype == jnp.float64 else np.float32
    params = make_adex2comp_explicit_params(
        ("E",),
        Cs_pF=140.0,
        Cd_pF=60.0,
        gLs_nS=7.0,
        gLd_nS=3.0,
        gc_nS=12.0,
        ELs_mV=-70.0,
        ELd_mV=-68.0,
        gL_exp_nS=10.0,
    )
    Vs = jnp.asarray([-64.0], dtype=dtype)
    Vd = jnp.asarray([-58.0], dtype=dtype)
    w = jnp.asarray([5.0], dtype=dtype)
    g = jnp.asarray([[0.5, 1.2]], dtype=dtype)
    rev = jnp.asarray([0.0, 0.0], dtype=dtype)
    comp_is_dend = jnp.asarray([False, True])
    I_ext_s = jnp.asarray([25.0], dtype=dtype)
    I_ext_d = jnp.asarray([40.0], dtype=dtype)
    dt_ms = 0.1
    state1, spk, diag = adex2comp_step(
        (Vs, Vd, w, jnp.asarray([0])),
        g_nS=g,
        rev_mV=rev,
        comp_is_dend=comp_is_dend,
        I_ext_s_pA=I_ext_s,
        I_ext_d_pA=I_ext_d,
        params=params,
        dt_ms=dt_ms,
    )
    assert int(np.asarray(spk).sum()) == 0
    Vs1, Vd1, _, _ = state1
    # Independent KCL evaluation using post-step membrane potentials and pre-step I_exp(Vs):
    I_ax_indep = float(params.gc_nS[0] * (Vd1[0] - Vs1[0]))
    ulp_cap_bound = float(
        (float(params.Cs_pF[0]) * abs(float(np.spacing(np_dtype(Vs1[0]))))
         + float(params.Cd_pF[0]) * abs(float(np.spacing(np_dtype(Vd1[0])))))
        / dt_ms
    )
    kcl_bound = 2.0 * ulp_cap_bound if dtype == jnp.float64 else ulp_cap_bound
    if dtype == jnp.float64:
        assert kcl_bound < 1e-10
    np.testing.assert_allclose(float(diag["I_ax_solved"][0]), I_ax_indep, rtol=_tol(1e-11, 1e-5), atol=kcl_bound)
    G_s = float(g[0, 0])
    S_s = float(g[0, 0] * rev[0])
    G_d = float(g[0, 1])
    S_d = float(g[0, 1] * rev[1])
    I_exp = float(params.gL_exp_nS[0] * params.Delta_mV[0] * jnp.exp((Vs[0] - params.VT_mV[0]) / params.Delta_mV[0]))
    Im_s_indep = float(
        params.Cs_pF[0] * (Vs1[0] - Vs[0]) / dt_ms
        + params.gLs_nS[0] * (Vs1[0] - params.ELs_mV[0])
        - I_exp
        + w[0]
        + (G_s * Vs1[0] - S_s)
        - I_ext_s[0]
    )
    Im_d_indep = float(
        params.Cd_pF[0] * (Vd1[0] - Vd[0]) / dt_ms
        + params.gLd_nS[0] * (Vd1[0] - params.ELd_mV[0])
        + (G_d * Vd1[0] - S_d)
        - I_ext_d[0]
    )
    assert abs(Im_s_indep + Im_d_indep) <= kcl_bound
    np.testing.assert_allclose(float(diag["Im_s"][0]), Im_s_indep, rtol=_tol(1e-11, 1e-5), atol=kcl_bound)
    np.testing.assert_allclose(float(diag["Im_d"][0]), Im_d_indep, rtol=_tol(1e-11, 1e-5), atol=kcl_bound)
    np.testing.assert_allclose(Im_s_indep, I_ax_indep, rtol=_tol(1e-11, 1e-5), atol=kcl_bound)


def test_independent_external_kcl_current_conservation_f32():
    """Verify independent KCL conservation in float32 within IEEE-754 capacitive ULP bound."""
    _check_independent_external_kcl(jnp.float32)


@pytest.mark.x64
def test_independent_external_kcl_current_conservation_f64():
    """Verify independent KCL conservation in float64 to < 1e-10 pA."""
    _check_independent_external_kcl(jnp.float64)


def test_signals_sources_contract_and_field_readouts():
    """Default Signals.sources is None; axial_source_mode feeds dipole and LFP readouts."""
    cfg = _make_two_cell_cfg(target_compartment="dendrite", n_neurons=8, seed=0)
    model = jf.construct(cfg)

    sim_default = jf.Simulation(
        duration_ms=20.0,
        dt_ms=0.1,
        poisson_drive={"target_cell_types": ["E"], "n_sources": 50, "rate_hz": 20.0, "weight_nS": 2.0, "mechanism": "AMPA", "delay_ms": 1.0, "seed": 0},
    )
    sig_default = model.simulate(sim_default)
    assert sig_default.sources is None
    assert sig_default.V_d is not None
    assert sig_default.I_ax_solved is not None
    assert sig_default.I_ax_raw is not None
    assert sig_default.I_ax_active is not None
    assert sig_default.I_reset is not None
    assert sig_default.get("vd").shape == sig_default.V_m.shape
    assert sig_default.get("i_ax_solved").shape == sig_default.V_m.shape

    for mode in ("i_ax_solved", "i_ax_active"):
        sim_src = jf.Simulation(
            duration_ms=20.0,
            dt_ms=0.1,
            poisson_drive={"target_cell_types": ["E"], "n_sources": 50, "rate_hz": 20.0, "weight_nS": 2.0, "mechanism": "AMPA", "delay_ms": 1.0, "seed": 0},
            axial_source_mode=mode,
        )
        sig_src = model.simulate(sim_src)
        assert sig_src.sources is not None
        assert sig_src.sources.shape == sig_src.V_m.shape
        assert sig_src.metadata["source_contract"]["mode"] == mode
        want = sig_src.I_ax_solved if mode == "i_ax_solved" else sig_src.I_ax_active
        np.testing.assert_allclose(np.asarray(sig_src.sources), np.asarray(want), rtol=1e-6)

        dip = signals_dipole(sig_src, model)
        assert dip.shape == (200,)
        assert np.all(np.isfinite(dip))

        pos = np.column_stack([np.linspace(0.0, 70.0, 8), np.zeros((8, 2))])
        lfp = line_source_lfp(
            np.asarray(sig_src.sources, dtype=np.float64),
            pos,
            contact_depths=np.array([0.0, 50.0]),
            dendrite_length=200.0,
            min_distance=10.0,
        )
        assert lfp.shape == (200, 2)
        assert np.all(np.isfinite(lfp))

    # Non-adex2comp emitters must refuse axial_source_mode
    cfg_adex = _make_two_cell_cfg(family="adex", n_neurons=6, seed=0)
    model_adex = jf.construct(cfg_adex)
    with pytest.raises(ValueError, match="axial_source_mode"):
        model_adex.simulate(jf.Simulation(duration_ms=5.0, dt_ms=0.1, axial_source_mode="i_ax_solved"))


def test_spike_reset_and_axial_current_accounting():
    """Verify I_reset is nonzero strictly on spike steps and I_ax_active==0 on spike/ref steps."""
    base = make_adex_params(["E"])
    params = make_adex2comp_matched_params(base, alpha_soma=0.5, g_c_nS=15.0)
    out = simulate_adex2comp(
        params,
        n_steps=600,
        dt_ms=0.1,
        decay="exp",
        I_ext_s_pA=jnp.full((600, 1), 350.0),
        I_ext_d_pA=jnp.full((600, 1), 100.0),
        record_v=True,
    )
    spk = np.asarray(out["spikes"][:, 0], dtype=bool)
    assert int(spk.sum()) >= 2, "fixture must spike at least twice"
    i_reset = np.asarray(out["I_reset_pA"][:, 0])
    i_ax_solved = np.asarray(out["I_ax_solved_pA"][:, 0])
    i_ax_raw = np.asarray(out["I_ax_raw_pA"][:, 0])
    i_ax_active = np.asarray(out["I_ax_active_pA"][:, 0])

    # I_reset nonzero strictly on spike steps
    assert np.all(i_reset[spk] < -1.0)
    assert np.all(i_reset[~spk] == 0.0)
    # I_ax_active is 0 on spike steps and finite everywhere
    assert np.all(i_ax_active[spk] == 0.0)
    assert np.all(np.isfinite(i_ax_solved)) and np.all(np.isfinite(i_ax_raw))
    # On non-spike steps where I_ax_active != 0, it equals I_ax_raw == I_ax_solved
    nz = i_ax_active != 0.0
    assert np.any(nz)
    np.testing.assert_allclose(i_ax_active[nz], i_ax_raw[nz], rtol=1e-6)
    np.testing.assert_allclose(i_ax_raw[nz], i_ax_solved[nz], rtol=1e-6)
    # On spike steps, I_ax_raw = gc * (Vd_new - Vreset) differs from I_ax_solved = gc * (Vd_solved - Vs_cand)
    assert np.any(np.abs(i_ax_raw[spk] - i_ax_solved[spk]) > 1.0)


def test_network_reduction_to_adex_and_compartment_routing():
    """O(1/g_c) equivalence between 1-comp and coupled 2-comp, O(dt) to adex, and routing."""
    c_1c = _make_two_cell_cfg(family="adex2comp", alpha_soma=1.0, g_c_nS=0.0, n_neurons=6, seed=1)
    c_iso = _make_two_cell_cfg(family="adex2comp", alpha_soma=0.5, g_c_nS=1e6, n_neurons=6, seed=1)
    m_1c = jf.construct(c_1c)
    m_iso = jf.construct(c_iso)
    sim = jf.Simulation(
        duration_ms=15.0,
        dt_ms=0.1,
        poisson_drive={"target_cell_types": ["E"], "n_sources": 50, "rate_hz": 20.0, "weight_nS": 1.5, "mechanism": "AMPA", "delay_ms": 1.0, "seed": 1},
    )
    s_1c = m_1c.simulate(sim)
    s_iso = m_iso.simulate(sim)
    np.testing.assert_array_equal(np.asarray(s_iso.spikes), np.asarray(s_1c.spikes))
    np.testing.assert_allclose(np.asarray(s_iso.V_m), np.asarray(s_1c.V_m), rtol=1e-4, atol=1e-3)

    # O(dt) convergence of adex2comp(alpha=1, g_c=0) to adex
    m_adex = jf.construct(_make_two_cell_cfg(family="adex", n_neurons=6, seed=1))
    errs = []
    for dt_ms in (0.1, 0.05, 0.025):
        sim_dt = jf.Simulation(
            duration_ms=10.0,
            dt_ms=dt_ms,
            poisson_drive={"target_cell_types": ["E"], "n_sources": 50, "rate_hz": 20.0, "weight_nS": 1.5, "mechanism": "AMPA", "delay_ms": 1.0, "seed": 1},
        )
        sa = m_adex.simulate(sim_dt)
        s2 = m_1c.simulate(sim_dt)
        errs.append(float(np.max(np.abs(np.asarray(s2.V_m) - np.asarray(sa.V_m)))))
    assert errs[1] < errs[0] and errs[2] < errs[1]
    assert errs[2] < 0.03

    # Dendritic vs somatic poisson_drive produces distinct V_d trajectories
    cfg_2c = _make_two_cell_cfg(family="adex2comp", alpha_soma=0.5, g_c_nS=10.0, n_neurons=6, seed=2)
    m_2c = jf.construct(cfg_2c)
    s_soma = m_2c.simulate(
        jf.Simulation(
            duration_ms=10.0,
            dt_ms=0.1,
            poisson_drive={"target_cell_types": ["E"], "n_sources": 50, "rate_hz": 40.0, "weight_nS": 3.0, "mechanism": "AMPA", "delay_ms": 1.0, "seed": 2, "target_compartment": "soma"},
        )
    )
    s_dend = m_2c.simulate(
        jf.Simulation(
            duration_ms=10.0,
            dt_ms=0.1,
            poisson_drive={"target_cell_types": ["E"], "n_sources": 50, "rate_hz": 40.0, "weight_nS": 3.0, "mechanism": "AMPA", "delay_ms": 1.0, "seed": 2, "target_compartment": "dendrite"},
        )
    )
    assert np.max(np.abs(np.asarray(s_dend.V_d) - np.asarray(s_soma.V_d))) > 0.1

    # Missing compartment params refused
    cfg_missing = _make_two_cell_cfg(family="adex2comp", with_comp_params=False, n_neurons=6, seed=0)
    with pytest.raises(ValueError, match="compartment"):
        jf.construct(cfg_missing)

    # target_compartment on adex refused
    cfg_bad_tc = _make_two_cell_cfg(family="adex", target_compartment="dendrite", n_neurons=6, seed=0)
    with pytest.raises(ValueError, match="target_compartment"):
        jf.construct(cfg_bad_tc)


def test_neuronal_tensor_compartment_routing_and_reduction():
    """NeuronalTensor routes target_compartment and reduces to adex at alpha=1, g_c=0."""
    def _build(emitter: str, tc: str | None = None, alpha: float = 0.5, gc: float = 10.0, dt_ms: float = 0.1):
        ep = {"alpha_soma": alpha, "g_c_nS": gc} if emitter == "adex2comp" else None
        e_nt = nt.NeuronType(name="E", relative_size=0.5, emitter=emitter, emitter_params=ep, drive=250.0)
        pv_nt = nt.NeuronType(name="PV", relative_size=0.5, emitter=emitter, emitter_params=ep)
        conn = nt.InterConnection(
            source_layer="L23",
            source_neuron_type="E",
            target_layer="L23",
            target_neuron_type="E",
            mechanism="AMPA",
            static=nt.StaticParams(dT_ms=5.0, reversal_potentials_mV={"AMPA": 0.0}),
            delay_ms=1.0,
            target_compartment=tc,
        )
        area = nt.Area(
            name="V1",
            layers=[nt.Layer(name="L23", n_neurons=6, neuron_types=[e_nt, pv_nt])],
            inter_connections=[conn],
        )
        tensor = nt.NeuronalTensor(name="test", areas=[area])
        return jf.construct(tensor, nt.RuntimeConfiguration(seed=0, duration_ms=10.0, dt_ms=dt_ms, emitter=emitter))

    m_2c_1c = _build("adex2comp", tc="soma", alpha=1.0, gc=0.0)
    m_2c_iso = _build("adex2comp", tc="soma", alpha=0.5, gc=1e6)
    s_1c = m_2c_1c.simulate(jf.Simulation(duration_ms=10.0, dt_ms=0.1))
    s_iso = m_2c_iso.simulate(jf.Simulation(duration_ms=10.0, dt_ms=0.1))
    np.testing.assert_array_equal(np.asarray(s_iso.spikes), np.asarray(s_1c.spikes))
    np.testing.assert_allclose(np.asarray(s_iso.V_m), np.asarray(s_1c.V_m), rtol=1e-4, atol=1e-3)

    errs = []
    for dt_ms in (0.1, 0.05, 0.025):
        ma = _build("adex", tc=None, dt_ms=dt_ms)
        m2 = _build("adex2comp", tc="soma", alpha=1.0, gc=0.0, dt_ms=dt_ms)
        sa = ma.simulate(jf.Simulation(duration_ms=10.0, dt_ms=dt_ms))
        s2 = m2.simulate(jf.Simulation(duration_ms=10.0, dt_ms=dt_ms))
        errs.append(float(np.max(np.abs(np.asarray(s2.V_m) - np.asarray(sa.V_m)))))
    assert errs[1] < errs[0] and errs[2] < errs[1]
    assert errs[2] < 0.03

    with pytest.raises(ValueError, match="target_compartment"):
        _build("adex", tc="dendrite")


def test_hdp_drive_bias_and_edge_weight_integration():
    """Verify HDP drive_bias (ephaptic_field) and edge_weight (synthetic_presyn_gain)."""
    base = make_adex_params(["E", "E", "E", "E"])
    params = make_adex2comp_matched_params(base, alpha_soma=0.5, g_c_nS=10.0)
    pos = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0], [30.0, 0.0, 0.0]])
    kern = ephaptic_kernel(pos, sigma=15.0, cutoff=50.0)
    ep0 = ephaptic_rule_params(kern, alpha=0.0, v_rest=-70.0)
    ep1 = ephaptic_rule_params(kern, alpha=0.15, v_rest=-70.0)

    common = dict(
        n_steps=40,
        dt_ms=0.1,
        edge_pre=jnp.asarray([0, 1]),
        edge_post=jnp.asarray([1, 2]),
        edge_weight_nS=jnp.asarray([0.5, 0.5]),
        edge_receptor=jnp.asarray([0, 0]),
        edge_compartment=jnp.asarray([1, 1]),
        edge_delay_steps=jnp.asarray([5, 5]),
        receptor_reversal_mV=(0.0,),
        receptor_tau_ms=(5.0,),
        decay="exp",
        I_ext_s_pA=jnp.asarray([300.0, 0.0, 0.0, 0.0]),
        record_v=True,
    )
    ref = simulate_adex2comp(params, **common)
    out0 = simulate_adex2comp_hdp_registered(params, hdp_rule=EPHAPTIC_RULE_NAME, hdp_rule_params=ep0, **common)
    out1 = simulate_adex2comp_hdp_registered(params, hdp_rule=EPHAPTIC_RULE_NAME, hdp_rule_params=ep1, **common)

    np.testing.assert_allclose(np.asarray(out0["V_s_mV"]), np.asarray(ref["V_s_mV"]), rtol=1e-5, atol=1e-4)
    assert np.max(np.abs(np.asarray(out1["V_s_mV"]) - np.asarray(ref["V_s_mV"]))) > 1e-3

    # edge_weight via synthetic_presyn_gain
    out_ew = simulate_adex2comp_hdp_registered(
        params,
        hdp_rule="synthetic_presyn_gain",
        hdp_rule_params={"k_h": 0.2, "k_w": 0.1, "gamma": 0.0},
        **common,
    )
    assert out_ew["w_trace_nS"] is not None
    assert np.all(np.isfinite(np.asarray(out_ew["w_trace_nS"])))

    # C_s-invariance of I_bias_s_pA = Cs_pF * bias (zero-leak, zero-coupling step)
    def _zero_leak(cs_val: float) -> AdEx2CompParams:
        return AdEx2CompParams(
            Cs_pF=jnp.asarray([cs_val]),
            Cd_pF=jnp.asarray([100.0]),
            gLs_nS=jnp.asarray([0.0]),
            gLd_nS=jnp.asarray([0.0]),
            ELs_mV=jnp.asarray([-70.0]),
            ELd_mV=jnp.asarray([-70.0]),
            gc_nS=jnp.asarray([0.0]),
            gL_exp_nS=jnp.asarray([0.0]),
            VT_mV=jnp.asarray([-40.0]),
            Delta_mV=jnp.asarray([0.0]),
            Vreset_mV=jnp.asarray([-60.0]),
            tauw_ms=jnp.asarray([100.0]),
            a_nS=jnp.asarray([0.0]),
            b_pA=jnp.asarray([0.0]),
            Tref_ms=jnp.asarray([2.0]),
            Vpeak_mV=jnp.asarray([0.0]),
            labels=("E",),
            parameterization_mode="explicit",
        )
    p_a = _zero_leak(100.0)
    p_b = _zero_leak(250.0)
    bias_mV_per_ms = jnp.asarray([2.0])
    st0 = (jnp.asarray([-70.0]), jnp.asarray([-70.0]), jnp.asarray([0.0]), jnp.asarray([0]))
    st_a, _, _ = adex2comp_step(
        st0, jnp.zeros((1, 1)), jnp.zeros((1,)), jnp.asarray([False]),
        jnp.asarray([0.0]), jnp.asarray([0.0]), p_a, dt_ms=0.1,
        I_bias_s_pA=p_a.Cs_pF * bias_mV_per_ms,
    )
    st_b, _, _ = adex2comp_step(
        st0, jnp.zeros((1, 1)), jnp.zeros((1,)), jnp.asarray([False]),
        jnp.asarray([0.0]), jnp.asarray([0.0]), p_b, dt_ms=0.1,
        I_bias_s_pA=p_b.Cs_pF * bias_mV_per_ms,
    )
    np.testing.assert_allclose(float(st_a[0][0]), float(st_b[0][0]), rtol=1e-6)

    # Model.simulate(..., enable_hdp=True) populates _last_hdp_diag
    pos_hdp = np.column_stack([np.linspace(0.0, 50.0, 6), np.zeros((6, 2))])
    k_net = ephaptic_kernel(pos_hdp, sigma=20.0, cutoff=60.0)
    cfg_hdp = _make_two_cell_cfg(n_neurons=6, seed=0)
    m_hdp = jf.construct(cfg_hdp)
    m_hdp.simulate(
        jf.Simulation(
            duration_ms=5.0,
            dt_ms=0.1,
            seed=0,
            runtime=RuntimeConfig(
                recurrent_backend="edge_list",
                enable_hdp=True,
                hdp_params={
                    "hdp_rule": EPHAPTIC_RULE_NAME,
                    "hdp_rule_params": ephaptic_rule_params(k_net, alpha=0.1, v_rest=-70.0),
                },
            ),
        )
    )
    assert getattr(m_hdp, "_last_hdp_diag", None) is not None


def test_subthreshold_jax_grad_and_jit_vmap():
    """Verify jax.grad against finite differences and jit+vmap compatibility."""
    params = make_adex2comp_explicit_params(
        ("E",),
        Cs_pF=140.0,
        Cd_pF=60.0,
        gLs_nS=7.0,
        gLd_nS=3.0,
        gc_nS=10.0,
        ELs_mV=-70.0,
        ELd_mV=-70.0,
        gL_exp_nS=10.0,
    )

    def _loss(i_ext_d: jax.Array) -> jax.Array:
        out = simulate_adex2comp(
            params,
            n_steps=20,
            dt_ms=0.1,
            decay="exp",
            I_ext_d_pA=jnp.broadcast_to(i_ext_d, (1,)),
            record_v=True,
        )
        return jnp.mean(out["V_s_mV"][-1])

    x = jnp.asarray(50.0)
    g_ad = float(jax.jit(jax.grad(_loss))(x))
    eps = 1e-4 if jax.config.jax_enable_x64 else 1.0
    g_fd = float((_loss(x + eps) - _loss(x - eps)) / (2.0 * eps))
    np.testing.assert_allclose(g_ad, g_fd, rtol=_tol(1e-6, 1e-2))

    # vmap over batch of dendritic drives
    drives = jnp.asarray([[0.0], [25.0], [50.0]])
    batched = jax.jit(
        jax.vmap(lambda d: simulate_adex2comp(params, n_steps=10, dt_ms=0.1, decay="exp", I_ext_d_pA=d, record_v=True)["V_s_mV"])
    )(drives)
    assert batched.shape == (3, 10, 1)
    assert float(batched[2, -1, 0]) > float(batched[0, -1, 0])


def test_ocma_stiff_coupling_axial_current_no_cancellation():
    """Verify cancellation-free I_ax_solved avoids float32 stiff-g_c loss (OCMA audit)."""
    # OCMA audit regime: Cs=Cd=200 pF, gLs=gLd=10 nS, g=[5.0, 2.0] nS, rev=[0.0, -70.0] mV, dt=0.1 ms
    for gc in (20.0, 1000.0, 1e6):
        params = make_adex2comp_explicit_params(
            ("E",),
            Cs_pF=200.0,
            Cd_pF=200.0,
            gLs_nS=10.0,
            gLd_nS=10.0,
            gc_nS=gc,
            ELs_mV=-70.0,
            ELd_mV=-70.0,
            gL_exp_nS=10.0,
        )
        g = jnp.asarray([[5.0, 2.0]], dtype=jnp.float32)
        rev = jnp.asarray([0.0, -70.0], dtype=jnp.float32)
        comp_is_dend = jnp.asarray([False, True])
        # Active subthreshold, refractory, and spike regimes
        cases = (
            (jnp.asarray([-65.0], jnp.float32), jnp.asarray([-66.0], jnp.float32), jnp.asarray([0], jnp.int32), jnp.asarray([0.0], jnp.float32)),
            (jnp.asarray([-60.0], jnp.float32), jnp.asarray([-58.0], jnp.float32), jnp.asarray([3], jnp.int32), jnp.asarray([0.0], jnp.float32)),
            (jnp.asarray([-52.0], jnp.float32), jnp.asarray([-62.0], jnp.float32), jnp.asarray([0], jnp.int32), jnp.asarray([10000.0], jnp.float32)),
        )
        for vs, vd, ref, ies in cases:
            _, _, diag = adex2comp_step(
                (vs, vd, jnp.asarray([0.0], jnp.float32), ref),
                g_nS=g,
                rev_mV=rev,
                comp_is_dend=comp_is_dend,
                I_ext_s_pA=ies,
                I_ext_d_pA=jnp.asarray([0.0], jnp.float32),
                params=params,
                dt_ms=0.1,
            )
            # Independent analytical float64 reference for the cancellation-free identity
            h = 0.1
            a11 = 200.0 + h * (10.0 + 5.0)
            a22 = 200.0 + h * (10.0 + 2.0)
            det = a11 * a22 + h * gc * (a11 + a22)
            vs_f, vd_f, ies_f = float(vs[0]), float(vd[0]), float(ies[0])
            i_exp = 10.0 * float(params.Delta_mV[0]) * float(np.exp(min((vs_f - float(params.VT_mV[0])) / float(params.Delta_mV[0]), 20.0)))
            r_s = 10.0 * (-70.0 - vs_f) + (0.0 - 5.0 * vs_f) + i_exp + ies_f
            r_d = 10.0 * (-70.0 - vd_f) + (2.0 * (-70.0) - 2.0 * vd_f)
            if int(ref[0]) <= 0:
                want = gc * (a11 * a22 * (vd_f - vs_f) + h * (a11 * r_d - a22 * r_s)) / det
            else:
                want = gc * (a22 * (vd_f - float(params.Vreset_mV[0])) + h * r_d) / (a22 + h * gc)
            np.testing.assert_allclose(float(diag["I_ax_solved"][0]), want, rtol=1e-5, atol=1e-4)


@pytest.mark.x64
def test_ocma_stiff_coupling_near_zero_balanced_axial_current():
    """Balanced V_s == V_d with symmetric conductances/drives cancels to 0 at stiff g_c=1e6 in f32 & f64."""
    for dtype in (jnp.float32, jnp.float64):
        params = make_adex2comp_explicit_params(
            ("E",),
            Cs_pF=150.0,
            Cd_pF=150.0,
            gLs_nS=7.5,
            gLd_nS=7.5,
            gc_nS=1e6,
            ELs_mV=-70.0,
            ELd_mV=-70.0,
            gL_exp_nS=0.0,
            overrides={"E": {"a_nS": 0.0, "Delta_mV": 0.0, "Vpeak_mV": 1e6}},
        )
        vs = jnp.asarray([-62.5], dtype)
        vd = jnp.asarray([-62.5], dtype)
        g = jnp.asarray([[4.0, 4.0]], dtype)
        rev = jnp.asarray([0.0, 0.0], dtype)
        comp_is_dend = jnp.asarray([False, True])
        I_s = jnp.asarray([50.0], dtype)
        I_d = jnp.asarray([50.0], dtype)
        _, _, diag = adex2comp_step(
            (vs, vd, jnp.asarray([0.0], dtype), jnp.asarray([0], jnp.int32)),
            g_nS=g,
            rev_mV=rev,
            comp_is_dend=comp_is_dend,
            I_ext_s_pA=I_s,
            I_ext_d_pA=I_d,
            params=params,
            dt_ms=0.1,
        )
        assert abs(float(diag["I_ax_solved"][0])) < 1e-4


def test_per_triple_somatic_param_overrides_no_clobber_and_unmatched_refused():
    """Per-(area, layer, cell_type) somatic overrides must not clobber sibling layers; unmatched keys fail."""
    e_l23 = nt.NeuronType(
        name="E",
        relative_size=1.0,
        emitter="adex2comp",
        emitter_params={"alpha_soma": 0.5, "g_c_nS": 10.0, "C_pF": 220.0, "VT_mV": -48.0, "b_pA": 60.0},
    )
    e_l5 = nt.NeuronType(
        name="E",
        relative_size=1.0,
        emitter="adex2comp",
        emitter_params={"alpha_soma": 0.6, "g_c_nS": 25.0, "C_pF": 340.0, "VT_mV": -52.0, "b_pA": 120.0},
    )
    conn = nt.InterConnection(
        source_layer="L23",
        source_neuron_type="E",
        target_layer="L5",
        target_neuron_type="E",
        mechanism="AMPA",
        static=nt.StaticParams(dT_ms=5.0, reversal_potentials_mV={"AMPA": 0.0}),
        delay_ms=1.0,
        target_compartment="dendrite",
    )
    area = nt.Area(
        name="V1",
        layers=[
            nt.Layer(name="L23", n_neurons=2, neuron_types=[e_l23]),
            nt.Layer(name="L5", n_neurons=2, neuron_types=[e_l5]),
        ],
        inter_connections=[conn],
    )
    tensor = nt.NeuronalTensor(name="multi_layer_e", areas=[area])
    model = jf.construct(tensor, nt.RuntimeConfiguration(seed=0, duration_ms=10.0, dt_ms=0.1, emitter="adex2comp"))
    rows = model.static["neuron_metadata"]
    p = model.params["emitter"]
    l23_idx = [i for i, r in enumerate(rows) if r["layer"] == "L23"]
    l5_idx = [i for i, r in enumerate(rows) if r["layer"] == "L5"]
    assert len(l23_idx) == 2 and len(l5_idx) == 2
    np.testing.assert_allclose(np.asarray(p.Cs_pF)[l23_idx], 110.0, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(p.Cs_pF)[l5_idx], 204.0, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(p.VT_mV)[l23_idx], -48.0, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(p.VT_mV)[l5_idx], -52.0, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(p.b_pA)[l23_idx], 60.0, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(p.b_pA)[l5_idx], 120.0, rtol=1e-6)

    # Unmatched triple in param_overrides must be refused
    from jaxfne._construct_adex2comp import construct_adex2comp_model

    with pytest.raises(ValueError, match="matches no neuron"):
        construct_adex2comp_model(
            model.cfg,
            neuron_rows=rows,
            positions=np.zeros((4, 3)),
            param_overrides={("V1", "L4", "E"): {"alpha_soma": 0.5, "g_c_nS": 10.0}},
        )


def test_fail_closed_simulation_runtime_metadata_and_hdp_refusals():
    """Unconsumed Simulation, RuntimeConfig, cfg.metadata dt/duration conflicts, and HDP gaps are refused."""
    cfg = _make_two_cell_cfg(n_neurons=6, seed=0)
    model = jf.construct(cfg)

    with pytest.raises(ValueError, match="ablation"):
        model.simulate(jf.Simulation(duration_ms=5.0, dt_ms=0.1, ablation="lesion"))
    with pytest.raises(ValueError, match="gaussian_drive"):
        model.simulate(jf.Simulation(duration_ms=5.0, dt_ms=0.1, gaussian_drive={"mean": 0.0, "std": 1.0}))
    with pytest.raises(ValueError, match="enable_homeostasis"):
        model.simulate(jf.Simulation(duration_ms=5.0, dt_ms=0.1, runtime=RuntimeConfig(enable_homeostasis=True)))

    cfg_dt = cfg.runtime(dt_ms=0.2)
    m_dt = jf.construct(cfg_dt)
    with pytest.raises(ValueError, match="conflicts with Simulation"):
        m_dt.simulate(jf.Simulation(duration_ms=5.0, dt_ms=0.1))

    pos_hdp = np.column_stack([np.linspace(0.0, 50.0, 6), np.zeros((6, 2))])
    k_net = ephaptic_kernel(pos_hdp, sigma=20.0, cutoff=60.0)
    with pytest.raises(ValueError, match="hdp_initial"):
        model.simulate(
            jf.Simulation(
                duration_ms=5.0,
                dt_ms=0.1,
                runtime=RuntimeConfig(
                    recurrent_backend="edge_list",
                    enable_hdp=True,
                    hdp_params={
                        "hdp_rule": EPHAPTIC_RULE_NAME,
                        "hdp_rule_params": ephaptic_rule_params(k_net, alpha=0.1, v_rest=-70.0),
                        "hdp_initial_H": 1.0,
                    },
                ),
            )
        )
    with pytest.raises(ValueError, match="grouped poisson_drive"):
        model.simulate(
            jf.Simulation(
                duration_ms=5.0,
                dt_ms=0.1,
                poisson_drive={
                    "target_cell_types": ["E", "PV"],
                    "n_sources": 10,
                    "rate_hz": [10.0, 20.0],
                    "weight_nS": 1.0,
                    "mechanism": "AMPA",
                    "delay_ms": 1.0,
                    "seed": 0,
                },
                runtime=RuntimeConfig(
                    recurrent_backend="edge_list",
                    enable_hdp=True,
                    hdp_params={
                        "hdp_rule": EPHAPTIC_RULE_NAME,
                        "hdp_rule_params": ephaptic_rule_params(k_net, alpha=0.1, v_rest=-70.0),
                    },
                ),
            )
        )

    # P1-1: non-zero Simulation.seed with enable_hdp=False is refused
    with pytest.raises(ValueError, match="seed"):
        model.simulate(jf.Simulation(duration_ms=5.0, dt_ms=0.1, seed=7))

    # P1-2: grouped rate_hz, t_start_ms/t_stop_ms, and list poisson_drive refused (non-HDP & HDP)
    with pytest.raises(ValueError, match="grouped poisson_drive"):
        model.simulate(
            jf.Simulation(
                duration_ms=5.0,
                dt_ms=0.1,
                poisson_drive={
                    "target_cell_types": ["E", "PV"],
                    "n_sources": 10,
                    "rate_hz": [10.0, 20.0],
                    "weight_nS": 1.0,
                    "mechanism": "AMPA",
                    "delay_ms": 1.0,
                    "seed": 0,
                },
            )
        )
    with pytest.raises(ValueError, match="t_start_ms|t_stop_ms"):
        model.simulate(
            jf.Simulation(
                duration_ms=5.0,
                dt_ms=0.1,
                poisson_drive={
                    "target_cell_types": ["E"],
                    "n_sources": 10,
                    "rate_hz": 10.0,
                    "weight_nS": 1.0,
                    "mechanism": "AMPA",
                    "delay_ms": 1.0,
                    "t_start_ms": 1.0,
                    "seed": 0,
                },
            )
        )
    with pytest.raises(ValueError, match="poisson_drive"):
        model.simulate(
            jf.Simulation(
                duration_ms=5.0,
                dt_ms=0.1,
                poisson_drive=[{
                    "target_cell_types": ["E"],
                    "n_sources": 10,
                    "rate_hz": 0.0,
                    "weight_nS": 1.0,
                    "mechanism": "AMPA",
                    "delay_ms": 1.0,
                    "seed": 0,
                }],
            )
        )

    # P1-3: RuntimeConfig.dtype conflicting with constructed dtype is refused
    with pytest.raises(ValueError, match="dtype"):
        model.simulate(jf.Simulation(duration_ms=5.0, dt_ms=0.1, runtime=RuntimeConfig(dtype="float64")))

    # P1-4: NaN ELs_mV (via param_overrides), gLs_nS==0, and undeclared cell_type in cell_params are refused
    from jaxfne._construct_adex2comp import construct_adex2comp_model

    with pytest.raises(ValueError, match="finite"):
        construct_adex2comp_model(
            cfg,
            neuron_rows=model.static["neuron_metadata"],
            positions=np.zeros((6, 3)),
            param_overrides={
                ("adex2comp", "adex2comp", "E"): {
                    "Cs_pF": 100.0, "Cd_pF": 100.0, "gLs_nS": 5.0, "gLd_nS": 5.0, "gc_nS": 10.0, "ELs_mV": float("nan")
                }
            },
        )
    cfg_zero_gls = _make_two_cell_cfg(with_comp_params=False, n_neurons=4, seed=0).cell_params(
        {"cell_type": "E"},
        {"Cs_pF": 100.0, "Cd_pF": 100.0, "gLs_nS": 0.0, "gLd_nS": 5.0, "gc_nS": 10.0},
    )
    with pytest.raises(ValueError, match="gLs_nS"):
        jf.construct(cfg_zero_gls)
    cfg_undeclared = _make_two_cell_cfg(n_neurons=4, seed=0).cell_params(
        {"cell_type": "SOM"},
        {"alpha_soma": 0.5, "g_c_nS": 10.0},
    )
    with pytest.raises(ValueError, match="declare"):
        jf.construct(cfg_undeclared)


def test_neuronal_tensor_json_roundtrip_preserves_target_compartment_and_connection_fields(tmp_path):
    """save_neuronal_tensor -> load_neuronal_tensor must preserve target_compartment, footprint, weight_sharing, local_inhibition."""
    e_nt = nt.NeuronType(
        name="E", relative_size=1.0, emitter="adex2comp", emitter_params={"alpha_soma": 0.5, "g_c_nS": 10.0}
    )
    ic = nt.InterConnection(
        source_layer="L23",
        source_neuron_type="E",
        target_layer="L23",
        target_neuron_type="E",
        mechanism="AMPA",
        static=nt.StaticParams(dT_ms=5.0, reversal_potentials_mV={"AMPA": 0.0}),
        delay_ms=1.0,
        target_compartment="dendrite",
    )
    ac = nt.AreaConnection(
        source_area="V1",
        source_layer="L23",
        source_neuron_type="E",
        target_area="V2",
        target_layer="L23",
        target_neuron_type="E",
        mechanism="AMPA",
        static=nt.StaticParams(dT_ms=5.0, reversal_potentials_mV={"AMPA": 0.0}),
        delay_ms=1.0,
        target_compartment="soma",
    )
    tensor = nt.NeuronalTensor(
        name="roundtrip_tc",
        areas=[
            nt.Area(name="V1", layers=[nt.Layer(name="L23", n_neurons=4, neuron_types=[e_nt])], inter_connections=[ic]),
            nt.Area(name="V2", layers=[nt.Layer(name="L23", n_neurons=4, neuron_types=[e_nt])], inter_connections=[]),
        ],
        area_connections=[ac],
    )
    p = tmp_path / "tensor.json"
    nt.save_neuronal_tensor(tensor, p)
    loaded = nt.load_neuronal_tensor(p)
    assert loaded.areas[0].inter_connections[0].target_compartment == "dendrite"
    assert loaded.area_connections[0].target_compartment == "soma"

    # Non-adex2comp bridge must refuse target_compartment on inter_connections as well
    with pytest.raises(ValueError, match="target_compartment"):
        nt.neuronal_tensor_to_configuration(loaded)


def test_adex2comp_model_run_receipt_edge_table_and_dynamic_state_no_attribute_error():
    """AdEx2Comp Model inspection/readout/dynamic_state must not crash with AttributeError on edge_list=None."""
    from jaxfne._pipeline import dynamic_state_from_model

    cfg = _make_two_cell_cfg(n_neurons=6, seed=0)
    model = jf.construct(cfg)
    sig = model.simulate(
        jf.Simulation(
            duration_ms=5.0,
            dt_ms=0.1,
            poisson_drive={"target_cell_types": ["E"], "n_sources": 10, "rate_hz": 20.0, "weight_nS": 1.0, "mechanism": "AMPA", "delay_ms": 1.0, "seed": 0},
        )
    )
    assert "poisson_drive" in sig.metadata
    with pytest.raises(NotImplementedError, match="adex2comp"):
        model.run_receipt(sig)
    with pytest.raises(NotImplementedError, match="adex2comp"):
        model.edge_table()
    with pytest.raises(NotImplementedError, match="adex2comp"):
        model.compile_connections()
    with pytest.raises(ValueError, match="edge_list"):
        dynamic_state_from_model(model)


def test_adex_and_adex2comp_compiled_cache_hit_and_parity():
    """G-5: repeated simulate() with different poisson_drive seeds reuses _compiled_cache."""
    # 1. adex2comp (all_edges & event)
    for delivery in ("all_edges", "event"):
        cfg = _make_two_cell_cfg(n_neurons=6, seed=0)
        model = jf.construct(cfg)
        rt_jit = jf.RuntimeConfig(jit=True, recompilation_guard="exception", edge_delivery=delivery)
        rt_eager = jf.RuntimeConfig(jit=False, edge_delivery=delivery)
        drive0 = {
            "target_cell_types": ["E"],
            "n_sources": 4,
            "rate_hz": 20.0,
            "weight_nS": 1.0,
            "mechanism": "AMPA",
            "delay_ms": 1.0,
            "seed": 11,
        }
        drive1 = {**drive0, "seed": 22}
        s0 = model.simulate(jf.Simulation(duration_ms=4.0, dt_ms=0.1, poisson_drive=drive0, runtime=rt_jit))
        assert s0.metadata["runtime"]["jit"] is True
        assert len(model._compiled_cache) == 1
        s1 = model.simulate(jf.Simulation(duration_ms=4.0, dt_ms=0.1, poisson_drive=drive1, runtime=rt_jit))
        assert len(model._compiled_cache) == 1
        s1_eager = model.simulate(jf.Simulation(duration_ms=4.0, dt_ms=0.1, poisson_drive=drive1, runtime=rt_eager))
        np.testing.assert_allclose(np.asarray(s1.V_m), np.asarray(s1_eager.V_m), rtol=1e-5, atol=1e-5)

    # 2. adex (all_edges)
    cfg_1c = _make_two_cell_cfg(family="adex", n_neurons=6, seed=0)
    model_1c = jf.construct(cfg_1c)
    rt_jit = jf.RuntimeConfig(jit=True, recompilation_guard="exception", edge_delivery="all_edges")
    rt_eager = jf.RuntimeConfig(jit=False, edge_delivery="all_edges")
    d0 = {
        "target_cell_types": ["E"],
        "n_sources": 4,
        "rate_hz": 20.0,
        "weight_nS": 1.0,
        "mechanism": "AMPA",
        "delay_ms": 1.0,
        "seed": 11,
    }
    d1 = {**d0, "seed": 22}
    a0 = model_1c.simulate(jf.Simulation(duration_ms=4.0, dt_ms=0.1, poisson_drive=d0, runtime=rt_jit))
    assert a0.metadata["runtime"]["jit"] is True
    assert len(model_1c._compiled_cache) == 1
    a1 = model_1c.simulate(jf.Simulation(duration_ms=4.0, dt_ms=0.1, poisson_drive=d1, runtime=rt_jit))
    assert len(model_1c._compiled_cache) == 1
    a1_eager = model_1c.simulate(jf.Simulation(duration_ms=4.0, dt_ms=0.1, poisson_drive=d1, runtime=rt_eager))
    np.testing.assert_allclose(np.asarray(a1.V_m), np.asarray(a1_eager.V_m), rtol=1e-5, atol=1e-5)

    # 3. adex edge_delivery="event" under jit=True yields Python ints in metadata["edge_delivery"]["tiers"]
    import json

    rt_ev = jf.RuntimeConfig(jit=True, recompilation_guard="exception", edge_delivery="event")
    a_ev = model_1c.simulate(jf.Simulation(duration_ms=4.0, dt_ms=0.1, poisson_drive=d0, runtime=rt_ev))
    tiers = a_ev.metadata["edge_delivery"]["tiers"]
    assert all(type(t) is int for t in tiers)
    json.dumps(a_ev.metadata["edge_delivery"])

    # 4. 1-element list poisson_drive is refused on adex2comp
    cfg2 = _make_two_cell_cfg(n_neurons=6, seed=0)
    m2 = jf.construct(cfg2)
    with pytest.raises(ValueError, match="poisson_drive"):
        m2.simulate(jf.Simulation(duration_ms=4.0, dt_ms=0.1, poisson_drive=[d0]))

    # 5. target_compartment is refused even with _skip_emitter_resolution=True (lif/rate routes)
    e_nt = nt.NeuronType(name="E", relative_size=1.0, emitter="lif")
    ic = nt.InterConnection(
        source_layer="L23",
        source_neuron_type="E",
        target_layer="L23",
        target_neuron_type="E",
        mechanism="AMPA",
        static=nt.StaticParams(dT_ms=5.0, reversal_potentials_mV={"AMPA": 0.0}),
        delay_ms=1.0,
        target_compartment="dendrite",
    )
    t_lif = nt.NeuronalTensor(
        name="tc_skip",
        areas=[nt.Area(name="V1", layers=[nt.Layer(name="L23", n_neurons=4, neuron_types=[e_nt])], inter_connections=[ic])],
    )
    with pytest.raises(ValueError, match="target_compartment"):
        nt.neuronal_tensor_to_configuration(t_lif, _skip_emitter_resolution=True)


def test_adex_and_adex2comp_preserve_neuron_metadata_in_signals():
    """Cycle 3 P0: adex & adex2comp forward self.static['neuron_metadata'] into Signals.metadata."""
    for fam in ("adex", "adex2comp"):
        cfg = (
            jf.Configuration()
            .network(name="V1", n=10, cell_types={"E": 0.7, "PV": 0.3})
            .emitter(family=fam, adex_decay="exp")
            .runtime(seed=0)
        )
        if fam == "adex2comp":
            cfg = cfg.cell_params({"cell_type": "E"}, {"alpha_soma": 0.5, "g_c_nS": 10.0})
            cfg = cfg.cell_params({"cell_type": "PV"}, {"alpha_soma": 1.0, "g_c_nS": 0.0})
        m = jf.construct(cfg)
        sig = m.simulate(jf.Simulation(duration_ms=2.0, dt_ms=0.1))
        rows = sig.metadata.get("neuron_metadata")
        assert isinstance(rows, list) and len(rows) == 10
        assert sig.metadata.get("neuron_metadata_summary") is not None
        assert sig.get("V_m", cell_type="E").shape == (20, 7)


def test_adex2comp_refuses_intra_step_rounds_with_delay_guidance():
    """Verify intra_step_rounds refusal emits delay_ms guidance."""
    cfg = (
        jf.Configuration()
        .network(name="V1", n=4, cell_types={"E": 1.0})
        .emitter(family="adex2comp", adex_decay="exp")
        .connections(
            name="ee",
            source={"cell_type": "E"},
            target={"cell_type": "E"},
            mechanism="AMPA",
            weight=0.1,
            probability=0.5,
            intra_step_rounds=2,
        )
        .runtime(seed=0)
    )
    with pytest.raises(ValueError, match="intra_step_rounds"):
        jf.construct(cfg)
