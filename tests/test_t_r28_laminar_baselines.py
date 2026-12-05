"""T-R28 C6: geometry='laminar' scaling, Jaxley laminar field, and Brian2 LIF baseline."""

from __future__ import annotations

import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne.bridges import require_jaxley
from jaxfne.emitters_lif import make_lif_params, simulate_lif_edge
from jaxfne.fields import project_laminar_sources
from jaxfne.fields.proxy import project_model_sources


def test_laminar_geometry_height_scaling_and_contact_mapping():
    cfg = (
        jtfne.build_laminar_column("V1", 80, geometry="laminar", height_mm=3.2)
        .set_emitter("izhikevich", "cortical_eig")
        .probes(["spikes", "lfp_proxy"], n_contacts=8)
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann")
        .runtime(seed=3, duration_ms=10.0, dt_ms=0.5)
    )
    model = jtfne.construct(cfg)
    assert model.params["column_height_mm"] == 3.2
    pos = np.asarray(model.params["positions"], dtype=float)
    assert pos[:, 2].max() > 1.6 and pos[:, 2].max() <= 3.2

    sig = jtfne.simulate(model)
    assert sig.field is not None
    lfp = np.asarray(sig.get("lfp_proxy"))
    assert lfp.shape == (20, 8)
    assert np.all(np.isfinite(lfp))

    # Field proxy invariance between mm positions + column_height_mm and normalized depths
    pos_frac = pos.copy()
    pos_frac[:, 2] = pos[:, 2] / 3.2
    src = np.asarray(sig.sources)
    via_model = project_model_sources(model, src)
    via_frac = project_laminar_sources(src, pos_frac)
    np.testing.assert_allclose(np.asarray(via_model.phi_e_proxy), np.asarray(via_frac.phi_e_proxy), rtol=1e-5)


def test_laminar_jaxley_hh_baseline_produces_finite_field():
    jx = require_jaxley()
    from jaxley.channels import HH
    from jaxley.connect import connect
    from jaxley.synapses import IonotropicSynapse

    cells = [jx.Cell(jx.Branch(jx.Compartment(), ncomp=1), parents=[-1]) for _ in range(3)]
    net = jx.Network(cells)
    net.insert(HH())
    for idx, z_mm in enumerate((0.1, 0.8, 1.5)):
        net.cell(idx).branch(0).comp(0).set("z", z_mm)
    connect(net.cell(0).branch(0).comp(0), net.cell(1).branch(0).comp(0), IonotropicSynapse())
    connect(net.cell(1).branch(0).comp(0), net.cell(2).branch(0).comp(0), IonotropicSynapse())
    drive = jx.step_current(i_delay=2.0, i_dur=20.0, i_amp=0.12, delta_t=0.025, t_max=30.0)
    net.cell(0).branch(0).comp(0).stimulate(drive)

    sig = jtfne.JaxleyBridge(model=net).simulate_laminar_field(
        duration_ms=30.0, dt_ms=0.025, n_contacts=6
    )
    lfp = np.asarray(sig.get("lfp_proxy"))
    csd = np.asarray(sig.get("csd_proxy"))
    assert lfp.shape[1] == 6 and csd.shape[1] == 6
    assert np.all(np.isfinite(lfp)) and np.all(np.isfinite(csd))
    assert float(np.abs(lfp).max()) > 0.0


def test_laminar_lif_matches_brian2_population_rates():
    b2 = pytest.importorskip("brian2")
    import jax

    b2.prefs.codegen.target = "numpy"
    b2.start_scope()

    n_e, n_i = 80, 20
    tau_m_ms, v_th_mv, t_ref_ms, dt_ms, dur_ms = 20.0, 15.0, 2.0, 0.1, 500.0
    n_steps = int(round(dur_ms / dt_ms))
    drive_e, drive_i = 20.0, 22.0

    # Brian2 reference
    eqs = "dv/dt = (-v + I_ext) / tau_m : volt\nI_ext : volt"
    tau_m = tau_m_ms * b2.ms
    v_th = v_th_mv * b2.mV
    v_r = 0.0 * b2.mV
    ns = {"tau_m": tau_m, "v_th": v_th, "v_r": v_r}
    g_e = b2.NeuronGroup(n_e, eqs, threshold="v > v_th", reset="v = v_r", refractory=t_ref_ms * b2.ms, method="exact", dt=dt_ms * b2.ms, namespace=ns)
    g_i = b2.NeuronGroup(n_i, eqs, threshold="v > v_th", reset="v = v_r", refractory=t_ref_ms * b2.ms, method="exact", dt=dt_ms * b2.ms, namespace=ns)
    g_e.v = 0.0 * b2.mV
    g_i.v = 0.0 * b2.mV
    g_e.I_ext = drive_e * b2.mV
    g_i.I_ext = drive_i * b2.mV
    m_e, m_i = b2.SpikeMonitor(g_e), b2.SpikeMonitor(g_i)
    b2.Network(g_e, g_i, m_e, m_i).run(dur_ms * b2.ms)
    b2_rate_e = float(m_e.num_spikes) / (n_e * dur_ms / 1000.0)
    b2_rate_i = float(m_i.num_spikes) / (n_i * dur_ms / 1000.0)

    # JaxFNE LIF matched parameters
    labels = tuple(["E"] * n_e + ["PV"] * n_i)
    params = make_lif_params(
        labels,
        tau_m_ms=tau_m_ms,
        v_thresh_mV=v_th_mv,
        v_reset_mV=0.0,
        t_ref_ms=t_ref_ms,
        eta_rp_mV=0.0,
        delta_sra_mV=0.0,
    )
    # In lif_step, leak is V * exp(-dt/tau_m) + I_ext * (1 - exp(-dt/tau_m))?
    # Check: lif_step adds I_ext_mV directly, so I_ext_mV = V_ss * (1 - exp(-dt/tau_m))
    step_scale = 1.0 - float(np.exp(-dt_ms / tau_m_ms))
    i_ext = np.array([drive_e * step_scale] * n_e + [drive_i * step_scale] * n_i, dtype=np.float32)
    _, spk, _ = simulate_lif_edge(
        params,
        n_steps=n_steps,
        dt_ms=dt_ms,
        key=jax.random.PRNGKey(0),
        I_ext_mV=i_ext,
    )
    spk_np = np.asarray(spk)
    jf_rate_e = float(spk_np[:, :n_e].sum()) / (n_e * dur_ms / 1000.0)
    jf_rate_i = float(spk_np[:, n_e:].sum()) / (n_i * dur_ms / 1000.0)

    assert abs(jf_rate_e - b2_rate_e) / b2_rate_e < 0.05
    assert abs(jf_rate_i - b2_rate_i) / b2_rate_i < 0.05
