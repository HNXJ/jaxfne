"""Column tiling and spherical-head MEG/EEG forward models (jaxfne.fields.head)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import quad
from scipy.special import eval_legendre

from jaxfne.fields.head import (
    SphereForward,
    column_dipole,
    eeg_sphere_leadfield,
    folded_sphere_surface,
    line_source_lfp,
    meg_sphere_leadfield,
    signals_dipole,
    sphere_sensor_cap,
    tile_column_dipoles,
)

MU0 = 4e-7 * np.pi  # literal, independent of the implementation


def _dipoles(m=7, radius=0.07, seed=3):
    """Dipoles at radii in [0.3, 1.0] x radius; a fixed seed per call keeps tests order-independent."""
    rng = np.random.default_rng(seed)
    pos = rng.normal(size=(m, 3))
    pos = radius * rng.uniform(0.3, 1.0, size=(m, 1)) * pos / np.linalg.norm(pos, axis=1, keepdims=True)
    ori = rng.normal(size=(m, 3))
    return pos, ori / np.linalg.norm(ori, axis=1, keepdims=True)


def test_column_dipole_is_first_moment_about_mean_depth():
    q = np.array([[1.0, 1.0], [2.0, -1.0]])
    pos = np.array([[0, 0, 0.2], [0, 0, 0.8]])
    # z - mean = [-0.3, 0.3]: common mode cancels, difference survives.
    assert_allclose(np.asarray(column_dipole(q, pos)), [0.0, -0.9], atol=1e-6)
    with pytest.raises(ValueError):
        column_dipole(q, pos[:1])
    with pytest.raises(ValueError):
        column_dipole(q, pos, axis=3)


def test_meg_radial_component_equals_primary_current_field():
    # B·r̂ outside a sphere comes from the primary current alone (volume currents add nothing).
    pos, ori = _dipoles()
    sens, nrm = sphere_sensor_cap(40, 0.12)
    lead = np.asarray(meg_sphere_leadfield(sens, nrm, pos, ori))
    s, n = np.asarray(sens, float), np.asarray(nrm, float)
    ref = np.empty_like(lead)
    for m in range(pos.shape[0]):
        d = s - pos[m]
        b0 = MU0 / (4 * np.pi) * np.cross(ori[m], d) / np.linalg.norm(d, axis=1, keepdims=True) ** 3
        ref[:, m] = np.sum(b0 * n, axis=1)
    assert np.abs(ref).max() > 0, "fixture must produce a field"
    assert_allclose(lead, ref, rtol=2e-4, atol=1e-6 * np.abs(ref).max())


def _primary_b(p, r0, q):
    d = p - r0
    return MU0 / (4 * np.pi) * np.cross(q, d) / np.linalg.norm(d) ** 3


def _scalar_potential(p, r0, q):
    """U(r) = -∫_0^∞ ∂_t U(r + t r̂) dt = (1/μ0) ∫_0^∞ B_r(r + t r̂) dt, since B = -μ0 ∇U outside a spherical
    conductor and U vanishes at infinity; B_r there is the primary field alone."""
    e = p / np.linalg.norm(p)
    val, _ = quad(lambda t: e @ _primary_b(p + t * e, r0, q), 0.0, np.inf, epsabs=0.0, epsrel=1e-11, limit=200)
    return val / MU0


def test_meg_full_vector_matches_scalar_potential_quadrature():
    # Independent of the closed form: B = -μ0 ∇U with U from quadrature of the primary radial field.
    pos, ori = _dipoles(3, 0.07)
    sens, _ = sphere_sensor_cap(12, 0.12)
    s = np.asarray(sens, float)
    tilt = np.random.default_rng(5).normal(size=s.shape)
    tilt /= np.linalg.norm(tilt, axis=1, keepdims=True)              # arbitrary, mostly non-radial sensor axes
    lead = np.asarray(meg_sphere_leadfield(s, tilt, pos, ori))
    h = 1e-5
    for m in range(pos.shape[0]):
        ref = np.empty(len(s))
        for k, p in enumerate(s):
            grad = [(_scalar_potential(p + h * ax, pos[m], ori[m]) - _scalar_potential(p - h * ax, pos[m], ori[m])) / (2 * h)
                    for ax in np.eye(3)]
            ref[k] = -MU0 * np.dot(grad, tilt[k])
        radial_share = np.abs(np.sum(tilt * s / np.linalg.norm(s, axis=1, keepdims=True), axis=1))
        assert radial_share.min() < 0.5, "fixture must include non-radial sensor axes"
        assert_allclose(lead[:, m], ref, rtol=1e-3, atol=1e-4 * np.abs(ref).max())


def test_meg_radial_dipole_is_silent():
    pos, _ = _dipoles()
    sens, nrm = sphere_sensor_cap(30, 0.12)
    radial = pos / np.linalg.norm(pos, axis=1, keepdims=True)
    tang = np.cross(radial, [0.0, 0.0, 1.0])
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    silent = np.abs(np.asarray(meg_sphere_leadfield(sens, nrm, pos, radial))).max()
    loud = np.abs(np.asarray(meg_sphere_leadfield(sens, nrm, pos, tang))).max()
    assert loud > 1e-9 and silent < 1e-6 * loud


def _eeg_series(e, r0, q, sigma, n_max=400):
    """Neumann-series reference: q·∇_{r0} of Σ (2n+1)/n (b/R)^n P_n(cos γ) / (4πσR), by central differences."""
    big_r = np.linalg.norm(e[0])

    def phi(p):
        b = np.linalg.norm(p)
        cos_g = (e @ p) / (big_r * b)
        n = np.arange(1, n_max)
        terms = ((2 * n + 1) / n)[None, :] * (b / big_r) ** n[None, :] * eval_legendre(n[None, :], cos_g[:, None])
        return terms.sum(1) / (4 * np.pi * sigma * big_r)

    h = 1e-7
    return sum(q[k] * (phi(r0 + h * np.eye(3)[k]) - phi(r0 - h * np.eye(3)[k])) / (2 * h) for k in range(3))


def test_eeg_closed_form_matches_neumann_series():
    elec, _ = sphere_sensor_cap(25, 0.09, 150.0)
    pos, ori = _dipoles(4, 0.07)
    lead = np.asarray(eeg_sphere_leadfield(elec, pos, ori, conductivity_s_per_m=0.33, average_reference=False))
    e = np.asarray(elec, float)
    for m in range(4):
        ref = _eeg_series(e, pos[m], ori[m], 0.33)
        assert np.abs(ref).max() > 0
        assert_allclose(lead[:, m], ref, rtol=1e-3, atol=1e-4 * np.abs(ref).max())


@pytest.mark.optional_oracle
def test_eeg_matches_mne_single_shell():
    mne = pytest.importorskip("mne")
    mne.set_log_level("ERROR")
    elec, _ = sphere_sensor_cap(30, 0.09, 150.0)
    e = np.asarray(elec, float)
    pos, ori = _dipoles(5, 0.07)
    names = [f"E{i}" for i in range(len(e))]
    info = mne.create_info(names, 1000.0, "eeg")
    info.set_montage(mne.channels.make_dig_montage(ch_pos=dict(zip(names, e)), coord_frame="head"))
    sphere = mne.make_sphere_model(r0=(0.0, 0.0, 0.0), head_radius=0.09, relative_radii=(0.99, 1.0), sigmas=(0.33, 0.33))  # two equal shells = homogeneous
    dip = mne.Dipole(times=np.arange(5) * 1e-3, pos=pos, amplitude=np.ones(5), ori=ori, gof=np.ones(5))
    fwd, _ = mne.make_forward_dipole(dip, sphere, info)
    ref = fwd["sol"]["data"]
    ref = ref - ref.mean(0, keepdims=True)
    ours = np.asarray(eeg_sphere_leadfield(e, pos, ori, conductivity_s_per_m=0.33))
    assert_allclose(ours, ref, rtol=1e-3, atol=1e-4 * np.abs(ref).max())


def test_eeg_conductivity_scales_and_reference_is_consumed():
    elec, _ = sphere_sensor_cap(20, 0.09, 150.0)
    pos, ori = _dipoles(3, 0.06)
    a = np.asarray(eeg_sphere_leadfield(elec, pos, ori, conductivity_s_per_m=0.33))
    b = np.asarray(eeg_sphere_leadfield(elec, pos, ori, conductivity_s_per_m=0.66))
    assert_allclose(a, 2 * b, rtol=1e-5)
    raw = np.asarray(eeg_sphere_leadfield(elec, pos, ori, conductivity_s_per_m=0.33, average_reference=False))
    assert np.abs(raw.mean(0)).max() > 1e-3 * np.abs(raw).max()
    assert_allclose(a.mean(0), 0.0, atol=1e-6 * np.abs(a).max())


def test_forward_refusals():
    sens, nrm = sphere_sensor_cap(10, 0.12)
    pos, ori = _dipoles(3)
    with pytest.raises(ValueError):
        meg_sphere_leadfield(sens * 0.15, nrm, pos, ori)         # sensors at 18 mm, dipoles at >= 21 mm
    elec, _ = sphere_sensor_cap(10, 0.09)
    with pytest.raises(ValueError):
        eeg_sphere_leadfield(elec, pos, ori, conductivity_s_per_m=0.0)
    with pytest.raises(ValueError):
        eeg_sphere_leadfield(elec * np.linspace(1, 1.1, 10)[:, None], pos, ori, conductivity_s_per_m=0.33)
    with pytest.raises(ValueError):
        eeg_sphere_leadfield(elec * 0.2, pos, ori, conductivity_s_per_m=0.33)   # electrodes at 18 mm
    with pytest.raises(ValueError):
        SphereForward("ecog", jnp.zeros((2, 3)), "x", "y")


def test_folded_surface_normals_and_parameters():
    pos, nrm = folded_sphere_surface(400)
    pos, nrm = np.asarray(pos), np.asarray(nrm)
    assert_allclose(np.linalg.norm(nrm, axis=1), 1.0, rtol=1e-5)
    assert (np.sum(nrm * pos, axis=1) > 0).all(), "normals point outward"
    cos_r = np.abs(np.sum(nrm * pos / np.linalg.norm(pos, axis=1, keepdims=True), axis=1))
    assert cos_r.min() < 0.5 and cos_r.max() > 0.95, "folding must give tangential and radial columns"
    flat_pos, flat_n = folded_sphere_surface(400, fold_amplitude_m=0.0)
    assert_allclose(np.sum(np.asarray(flat_n) * np.asarray(flat_pos), 1), 0.068, rtol=1e-4)  # unfolded: radial
    for kw in (dict(radius_m=0.07), dict(fold_frequencies=(5, 7)), dict(max_polar_deg=60.0)):
        p2, n2 = folded_sphere_surface(400, **kw)
        assert np.abs(np.asarray(p2) - pos).max() > 1e-4, kw
    with pytest.raises(ValueError):
        folded_sphere_surface(0)
    with pytest.raises(ValueError):
        folded_sphere_surface(10, fold_amplitude_m=0.1)


def test_tiling_copies_realizations_with_shifts_and_in_phase_patch():
    t = np.arange(50, dtype=np.float32)
    real = np.stack([np.sin(0.3 * t), np.cos(0.17 * t), t / 50.0])
    mask = np.zeros(12, bool)
    mask[:4] = True
    dip, assign, shift = tile_column_dipoles(real, 12, jax.random.PRNGKey(0), in_phase=mask, in_phase_realization=1)
    dip, assign, shift = np.asarray(dip), np.asarray(assign), np.asarray(shift)
    assert dip.shape == (50, 12)
    for m in range(12):
        assert_allclose(dip[:, m], np.roll(real[assign[m]], shift[m]), rtol=1e-6)
    assert (assign[:4] == 1).all() and (shift[:4] == 0).all()
    other, _, _ = tile_column_dipoles(real, 12, jax.random.PRNGKey(1), in_phase=mask, in_phase_realization=1)
    assert np.abs(np.asarray(other)[:, 4:] - dip[:, 4:]).max() > 0, "the key must drive the copies"
    with pytest.raises(ValueError):
        tile_column_dipoles(real, 12, jax.random.PRNGKey(0), in_phase_realization=3)
    with pytest.raises(ValueError):
        tile_column_dipoles(real, 12, jax.random.PRNGKey(0), in_phase=mask[:5])
    with pytest.raises(ValueError):
        tile_column_dipoles(real, 12, jax.random.PRNGKey(0), in_phase_realization=1)  # no mask to consume it


def test_sphere_forward_applies_and_reports():
    sens, nrm = sphere_sensor_cap(16, 0.12)
    pos, ori = folded_sphere_surface(30)
    fwd = SphereForward("meg", meg_sphere_leadfield(sens, nrm, pos, ori), "sarvas_1987_sphere", "T/(A m)")
    p = jnp.asarray(np.random.default_rng(6).normal(size=(5, 30)) * 1e-9)
    want = np.asarray(p, np.float64) @ np.asarray(fwd.W, np.float64).T  # ``p @ W.T`` is low precision on the GPU
    assert_allclose(np.asarray(fwd.apply(p)), want, rtol=0, atol=1e-6 * np.abs(want).max())
    rep = fwd.report()
    assert rep["modality"] == "meg" and rep["physical_amplitude_calibrated"] is False
    with pytest.raises(ValueError):
        fwd.apply(p[:, :5])


def test_signals_dipole_bridges_a_simulation_to_the_head():
    import jaxfne as jtfne

    cfg = (
        jtfne.configuration()
        .network(name="V1", kind="cortical_column", n=24, cell_types={"E": 0.8, "PV": 0.1, "SST": 0.1})
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann", gauge="mean_zero")
        .probe(name="laminar_probe", modes=["spikes", "LFP"])
    )
    model = jtfne.construct(cfg)
    sig = model.simulate(jtfne.simulation(duration_ms=40.0, dt_ms=0.5, seed=1))
    q, pos = np.asarray(sig.sources, np.float64), np.asarray(model.params["positions"], np.float64)
    assert np.abs(q).max() > 0, "fixture must produce sources"
    z = pos[:, 2]
    p = np.asarray(signals_dipole(sig, model))
    assert p.shape == (q.shape[0],)
    assert_allclose(p, q @ (z - z.mean()), rtol=1e-5, atol=1e-6 * np.abs(q).max())
    p_x = np.asarray(signals_dipole(sig, model, axis=0))
    assert np.abs(p_x - p).max() > 0, "axis must be consumed"
    sens, nrm = sphere_sensor_cap(8, 0.12)
    cpos, cnrm = folded_sphere_surface(1)
    fwd = SphereForward("meg", meg_sphere_leadfield(sens, nrm, cpos, cnrm), "sarvas_1987_sphere", "T/(A m)")
    assert fwd.apply(jnp.asarray(p)[:, None] * 1e-9).shape == (q.shape[0], 8)
    no_src = model.simulate(jtfne.simulation(duration_ms=40.0, dt_ms=0.5, seed=1, record_sources=False))
    with pytest.raises(ValueError, match="record_sources"):
        signals_dipole(no_src, model)
    with pytest.raises(ValueError, match="positions"):
        signals_dipole(sig, object())


def _line_lfp_quadrature(q, pos, contacts, length, exy, sigma, rmin):
    """Soma point source +I and the return current -I spread evenly along the dendrite, by numerical quadrature."""
    out = np.zeros((q.shape[0], len(contacts)))
    for i in range(pos.shape[0]):
        rho = max(np.hypot(pos[i, 0] - exy[0], pos[i, 1] - exy[1]), rmin)
        for c, zc in enumerate(contacts):
            soma = 1.0 / np.hypot(rho, pos[i, 2] - zc)
            if length[i] == 0:
                k = 0.0
            else:
                seg = quad(lambda s: 1.0 / np.hypot(rho, pos[i, 2] + np.sign(length[i]) * s - zc), 0, abs(length[i]),
                           epsabs=1e-14, epsrel=1e-12)[0]
                k = soma - seg / abs(length[i])
            out[:, c] += q[:, i] * k / (4 * np.pi * sigma)
    return out


@pytest.mark.x64
def test_line_source_lfp_matches_quadrature():
    rng = np.random.default_rng(5)
    pos = np.column_stack([rng.uniform(-0.2, 0.2, 6), rng.uniform(-0.2, 0.2, 6), rng.uniform(0, 1, 6)])
    pos[0, :2] = [0.03, -0.01]  # on the electrode axis: the floor sets rho
    length = np.array([-0.3, 0.25, -0.1, 0.0, 0.4, -0.05])
    q = rng.normal(size=(4, 6))
    contacts = np.linspace(0, 1, 9)
    got = np.asarray(line_source_lfp(q, pos, contacts, length, electrode_xy=(0.03, -0.01), conductivity=0.7,
                                     min_distance=0.02))
    want = _line_lfp_quadrature(q, pos, contacts, length, (0.03, -0.01), 0.7, 0.02)
    assert np.abs(want).max() > 0, "fixture must give a field"
    assert_allclose(got, want, rtol=1e-9, atol=1e-12 * np.abs(want).max())


@pytest.mark.x64
def test_line_source_lfp_far_field_is_the_dipole():
    # +I at the soma, -I centred L/2 along the dendrite: p = -I L/2 along the axis.
    length, d = 0.001, 10.0
    pos = np.array([[0.0, 0.0, 0.5]])
    q = np.array([[1.0]])
    for zc in (0.5 + d, 0.5 - d):
        phi = float(np.asarray(line_source_lfp(q, pos, [zc], [length], min_distance=1e-9))[0, 0])
        centre = 0.5 + length / 4
        want = (-length / 2) * np.sign(zc - centre) / (4 * np.pi * (zc - centre) ** 2)
        assert_allclose(phi, want, rtol=1e-3)


def test_line_source_lfp_parameters_change_the_field_or_are_refused():
    pos = np.array([[0.0, 0.0, 0.3], [0.05, 0.0, 0.7]])
    q = np.array([[1.0, -0.5], [0.2, 0.8]])
    c = np.linspace(0, 1, 5)
    base = np.asarray(line_source_lfp(q, pos, c, [-0.2, 0.1], min_distance=0.02))
    assert np.abs(base).max() > 0
    assert np.all(np.asarray(line_source_lfp(q, pos, c, [0.0, 0.0], min_distance=0.02)) == 0)
    assert_allclose(np.asarray(line_source_lfp(q, pos, c, [-0.2, 0.1], min_distance=0.02, conductivity=2.0)),
                    base / 2, rtol=1e-6)
    for kw in ({"min_distance": 0.05}, {"electrode_xy": (0.3, 0.0), "min_distance": 0.02}):
        assert np.abs(np.asarray(line_source_lfp(q, pos, c, [-0.2, 0.1], **kw)) - base).max() > 1e-6, kw
    # the column axis is read from `axis`: the same geometry with depth in coordinate 0
    assert_allclose(np.asarray(line_source_lfp(q, pos[:, [2, 1, 0]], c, [-0.2, 0.1], axis=0, min_distance=0.02)),
                    base, rtol=1e-6)
    assert np.abs(np.asarray(line_source_lfp(q, pos, c, [-0.3, 0.1], min_distance=0.02)) - base).max() > 1e-6
    # electrode_xy defaults to the column centre
    assert_allclose(np.asarray(line_source_lfp(q, pos, c, [-0.2, 0.1], electrode_xy=(0.025, 0.0), min_distance=0.02)),
                    base, rtol=1e-6)
    for kw, msg in (({"conductivity": 0.0}, "conductivity"), ({"min_distance": 0.0}, "min_distance"),
                    ({"axis": 3}, "axis")):
        with pytest.raises(ValueError, match=msg):
            line_source_lfp(q, pos, c, [-0.2, 0.1], **{"min_distance": 0.02, **kw})
    with pytest.raises(ValueError, match="dendrite_length"):
        line_source_lfp(q, pos, c, [-0.2], min_distance=0.02)
    with pytest.raises(ValueError, match="dendrite_length"):
        line_source_lfp(q, pos, c, [np.nan, 0.1], min_distance=0.02)
    with pytest.raises(ValueError, match="source"):
        line_source_lfp(q[:, :1], pos, c, [-0.2, 0.1], min_distance=0.02)


def test_line_source_lfp_grad_finite_on_electrode_axis():
    pos = jnp.asarray([[0.03, -0.01, 0.3], [0.05, 0.0, 0.7]], dtype=jnp.float32)
    q = jnp.asarray([[1.0, -0.5], [0.2, 0.8]], dtype=jnp.float32)
    c = jnp.linspace(0.0, 1.0, 5, dtype=jnp.float32)
    length = jnp.asarray([-0.2, 0.1], dtype=jnp.float32)

    def _loss(p):
        return jnp.sum(line_source_lfp(q, p, c, length, electrode_xy=(0.03, -0.01), min_distance=0.02) ** 2)

    g = jax.grad(_loss)(pos)
    assert np.all(np.isfinite(np.asarray(g))), f"non-finite grad on electrode axis: {g}"


def test_sphere_leadfields_refuse_nan_inputs():
    pos, ori = _dipoles(2, 0.07)
    sens, nrm = sphere_sensor_cap(6, 0.12)
    re, _ = sphere_sensor_cap(6, 0.10)

    bad_pos = pos.copy()
    bad_pos[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        meg_sphere_leadfield(sens, nrm, bad_pos, ori)
    with pytest.raises(ValueError, match="finite"):
        eeg_sphere_leadfield(re, bad_pos, ori, conductivity_s_per_m=0.33)

    bad_sens = np.asarray(sens, dtype=np.float32).copy()
    bad_sens[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        meg_sphere_leadfield(bad_sens, nrm, pos, ori)

    bad_re = np.asarray(re, dtype=np.float32).copy()
    bad_re[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        eeg_sphere_leadfield(bad_re, pos, ori, conductivity_s_per_m=0.33)


def test_signals_dipole_with_dendrite_length_matches_two_compartment_moment():
    class _StubSignals:
        def __init__(self, sources):
            self.sources = sources

    class _StubModel:
        def __init__(self, positions):
            self.params = {"positions": positions}

    q = jnp.asarray([[1.0, -0.5], [0.2, 0.8]], dtype=jnp.float32)
    pos = jnp.asarray([[0.0, 0.0, 0.3], [0.05, 0.0, 0.7]], dtype=jnp.float32)
    sig = _StubSignals(q)
    model = _StubModel(pos)
    p = signals_dipole(sig, model, dendrite_length=[-0.2, 0.1])
    want = -0.5 * (q @ jnp.asarray([-0.2, 0.1], dtype=jnp.float32))
    assert_allclose(np.asarray(p), np.asarray(want), rtol=1e-6)
    with pytest.raises(ValueError, match="dendrite_length"):
        signals_dipole(sig, model, dendrite_length=[np.nan, 0.1])


def test_line_source_lfp_grad_wrt_dendrite_length_at_zero_and_small():
    pos = jnp.asarray([[0.03, -0.01, 0.3], [0.15, 0.05, 0.7]], dtype=jnp.float32)
    q = jnp.asarray([[1.0, -0.5]], dtype=jnp.float32)
    c = jnp.asarray([0.1, 0.5, 0.9], dtype=jnp.float32)
    sigma = 0.7
    min_d = 0.02

    def _loss(L):
        return jnp.sum(line_source_lfp(q, pos, c, L, electrode_xy=(0.03, -0.01), conductivity=sigma, min_distance=min_d))

    # Analytical d(kernel)/dL at L=0: (z - zc) / (2 * r0**3) / (4*pi*sigma)
    rho = np.maximum(np.hypot(np.asarray(pos[:, 0]) - 0.03, np.asarray(pos[:, 1]) + 0.01), min_d)
    dz = np.asarray(pos[:, 2])[None, :] - np.asarray(c)[:, None]
    r0 = np.hypot(rho[None, :], dz)
    dk_dL0 = (dz / (2.0 * r0 ** 3)) / (4.0 * np.pi * sigma)
    expected_g0 = np.asarray(q)[0] @ dk_dL0.sum(axis=0) * np.ones(1)  # per-neuron sum over c
    expected_g0 = np.asarray(q)[0] * dk_dL0.sum(axis=0)

    g0 = np.asarray(jax.grad(_loss)(jnp.asarray([0.0, 0.0], dtype=jnp.float32)))
    assert np.all(np.isfinite(g0))
    assert_allclose(g0, expected_g0, rtol=1e-5, atol=1e-6)

    L_small = jnp.asarray([1e-4, -2e-4], dtype=jnp.float32)
    g_small = np.asarray(jax.grad(_loss)(L_small))
    eps = 1e-4
    fd = np.zeros(2)
    for idx in range(2):
        e = np.zeros(2, dtype=np.float32)
        e[idx] = eps
        fd[idx] = (float(_loss(L_small + e)) - float(_loss(L_small - e))) / (2.0 * eps)
    assert_allclose(g_small, fd, rtol=5e-4, atol=1e-5)


def test_sphere_leadfields_jit_grad_and_empty_zero_radius_refusals():
    pos, ori = _dipoles(2, 0.07)
    sens, nrm = sphere_sensor_cap(6, 0.12)
    re, _ = sphere_sensor_cap(6, 0.10)

    @jax.jit
    def _meg_loss(dpos, dori):
        return jnp.sum(meg_sphere_leadfield(sens, nrm, dpos, dori) ** 2)

    @jax.jit
    def _eeg_loss(dpos, dori):
        return jnp.sum(eeg_sphere_leadfield(re, dpos, dori, conductivity_s_per_m=0.33) ** 2)

    g_meg = jax.grad(_meg_loss, argnums=(0, 1))(jnp.asarray(pos), jnp.asarray(ori))
    g_eeg = jax.grad(_eeg_loss, argnums=(0, 1))(jnp.asarray(pos), jnp.asarray(ori))
    assert all(np.all(np.isfinite(np.asarray(x))) for x in g_meg + g_eeg)
    assert any(np.abs(np.asarray(x)).max() > 0 for x in g_meg)
    assert any(np.abs(np.asarray(x)).max() > 0 for x in g_eeg)

    with pytest.raises(ValueError, match="non-empty"):
        meg_sphere_leadfield(np.zeros((0, 3)), np.zeros((0, 3)), pos, ori)
    with pytest.raises(ValueError, match="non-empty"):
        eeg_sphere_leadfield(np.zeros((0, 3)), pos, ori, conductivity_s_per_m=0.33)
    with pytest.raises(ValueError, match="radius"):
        eeg_sphere_leadfield(np.zeros((3, 3)), pos, ori, conductivity_s_per_m=0.33)


def test_cable_filter_sources_grad_and_small_dt_expm1():
    """F3: cable_filter_sources supports jax.grad and avoids 1-exp(-x) float32 cancellation."""
    from jaxfne.fields.proxy import cable_filter_sources

    src = jnp.ones((8, 2), dtype=jnp.float32)
    tau = jnp.asarray([0.05, 0.1], dtype=jnp.float32)
    g = jax.grad(lambda t: jnp.sum(cable_filter_sources(src, t, dt_ms=1.0)))(tau)
    assert np.all(np.isfinite(np.asarray(g))) and np.any(np.asarray(g) != 0.0)

    # dt_s / tau_s = 1e-7 / 2.0 = 5e-8 (< float32 eps): 1 - exp(-x) would cancel to 0.0
    out_small = cable_filter_sources(src, jnp.asarray([2.0, 2.0], dtype=jnp.float32), dt_ms=1e-4)
    assert np.all(np.asarray(out_small[-1]) > 0.0)
