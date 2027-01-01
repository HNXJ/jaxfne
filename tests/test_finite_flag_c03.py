"""Regression tests for C03 chunked _finite_flag nonfinite detection and jit/vmap behavior."""
from __future__ import annotations

import functools
import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne.bridges import _normalize_trace_layout
from jaxfne.emitters_hh import make_hh_params, simulate_hh
from jaxfne.emitters_lif import make_lif_params, simulate_lif_edge
from jaxfne.fields.diagnostics import _finite_flag
from jaxfne.fields.head import eeg_sphere_leadfield, line_source_lfp, meg_sphere_leadfield
from jaxfne.fields.proxy import spectrolaminar_bandpower
from jaxfne.multiscale.observation import conserved_dipole_sources, population_dipole_from_psp


def test_finite_flag_large_concrete_clean_and_remainder_rows():
    # > 4_000_000 elements with non-divisible leading dimension (40_003 x 101 = 4_040_303).
    arr = jnp.ones((40_003, 101), dtype=jnp.float32)
    res = _finite_flag(arr)
    assert type(res) is bool
    assert res is True


@pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("row_idx", [0, 20_001, 40_002])
def test_finite_flag_large_concrete_detects_nonfinite_at_any_chunk(bad_val: float, row_idx: int):
    host = np.ones((40_003, 101), dtype=np.float32)
    host[row_idx, 50] = bad_val
    arr = jnp.asarray(host)
    res = _finite_flag(arr)
    assert type(res) is bool
    assert res is False


def test_finite_flag_preserves_jit_and_vmap_traced_booleans():
    clean = jnp.ones((2, 128), dtype=jnp.float32)
    dirty = clean.at[1, 77].set(jnp.nan)

    jitted = jax.jit(_finite_flag)
    assert bool(jitted(clean)) is True
    assert bool(jitted(dirty)) is False

    vmapped = jax.vmap(_finite_flag)
    out = vmapped(dirty)
    assert out.shape == (2,)
    assert [bool(out[0]), bool(out[1])] == [True, False]


def test_checks_of_fixed_arrays_run_inside_jit():
    """A check of a fixed array inside a compiled function gives the eager answer.

    There a jnp operation is traced even when its operands are fixed, so forcing its result to a
    Python bool raised TracerBoolConversionError.
    """
    from jaxfne.fields.probes import CanonicalSource
    from jaxfne.multiscale.pkpd import CompartmentPKParams, validate_pk_params

    clean = jnp.ones((4, 2), dtype=jnp.float32)
    dirty = clean.at[2, 1].set(jnp.nan)
    big = jnp.ones((40_003, 101), dtype=jnp.float32)
    for arr, want in ((clean, True), (dirty, False), (big, True), (big.at[40_002, 3].set(jnp.nan), False)):
        assert float(jax.jit(lambda x, arr=arr: x * _finite_flag(arr))(1.0)) == float(want)

    got = jax.jit(lambda x: x * CanonicalSource(data=clean).data)(2.0)
    np.testing.assert_array_equal(np.asarray(got), 2.0 * np.ones((4, 2)))
    with pytest.raises(ValueError, match="finite"):
        jax.jit(lambda x: x * CanonicalSource(data=dirty).data)(2.0)

    A, V = jnp.array([[-0.1]]), jnp.array([5.0])

    def checked(x, **change):
        validate_pk_params(CompartmentPKParams(**{
            "rate_matrix_per_s": A, "input_scale": 1.0, "k_e0_per_s": 0.01, "volumes_L": V, **change}))
        return x

    assert float(jax.jit(checked)(3.0)) == 3.0
    bad = (
        ("rate_matrix_per_s", A * jnp.nan), ("volumes_L", -V), ("volumes_L", V * jnp.inf),
        ("input_scale", -1.0), ("input_scale", float("nan")), ("k_e0_per_s", -1.0), ("k_e0_per_s", float("inf")),
    )
    for field, value in bad:
        for call in (checked, jax.jit(lambda x, f=field, v=value: checked(x, **{f: v}))):
            with pytest.raises(ValueError, match=field):
                call(3.0) if call is not checked else checked(3.0, **{field: value})
    # A traced parameter is not checked, so a gradient with respect to it can be taken.
    assert float(jax.grad(lambda k: checked(2.0 * k, k_e0_per_s=k))(0.01)) == 2.0
    assert float(jax.jit(lambda s: checked(s, input_scale=s))(0.5)) == 0.5


def _pk_node(**change):
    from jaxfne.multiscale.pkpd import CompartmentPKParams, make_pkpd_node

    base = {"rate_matrix_per_s": [[-0.1]], "input_scale": 1.0, "k_e0_per_s": 0.01, "volumes_L": [5.0]}
    make_pkpd_node("pk", CompartmentPKParams(**{**base, **change}), {"g": {"base": 1.0, "ec50": 1.0, "gain": 1.0}}, 1.0)


def _source(data):
    from jaxfne.fields.probes import CanonicalSource

    return CanonicalSource(data=data)


def _source_helper(data):
    from jaxfne.fields.probes import canonical_source

    return canonical_source(data)


def _cable(tau_s):
    from jaxfne.fields.proxy import cable_filter_sources

    return cable_filter_sources(jnp.ones((4, 2)), tau_s, dt_ms=1.0)


@pytest.mark.parametrize("inside_jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("form", [np.asarray, np.ndarray.tolist, jnp.asarray], ids=["numpy", "list", "jax"])
@pytest.mark.parametrize("call, good, bad, match", [
    (_source, [[1.0, 1.0], [1.0, 1.0]], [[1.0, np.nan], [1.0, 1.0]], "finite"),
    (_source_helper, [[1.0, 1.0], [1.0, 1.0]], [[1.0, np.inf], [1.0, 1.0]], "finite"),
    (lambda v: _pk(rate_matrix_per_s=v), [[-0.1]], [[np.nan]], "rate_matrix_per_s"),
    (lambda v: _pk(volumes_L=v), [5.0], [0.0], "volumes_L"),
    (lambda v: _pk_node(rate_matrix_per_s=v), [[-0.1]], [[np.inf]], "rate_matrix_per_s"),
    (lambda v: _pk_node(volumes_L=v), [5.0], [np.nan], "volumes_L"),
    (_cable, [0.01, 0.01], [0.01, 0.0], "tau_s"),
], ids=["source", "source-helper", "pk-rates", "pk-volumes", "node-rates", "node-volumes", "cable-tau"])
def test_fixed_value_is_judged_whatever_its_type(call, good, bad, match, form, inside_jit):
    """jnp.asarray inside a compiled function traces a NumPy array or a list, which used to skip the check."""
    def run(value):
        value = form(np.asarray(value, np.float32))

        def body(x):
            call(value)
            return 2.0 * x

        return float((jax.jit(body) if inside_jit else body)(1.0))

    assert run(good) == 2.0
    with pytest.raises(ValueError, match=match):
        run(bad)


def test_traced_value_passes_the_fixed_value_checks():
    """A tracer, or a list that holds one, has no value to judge, so a bad one passes instead of raising."""
    cases = (
        lambda x: _source(jnp.full((2, 2), x)).data.sum(),
        lambda x: _source([[1.0, x], [1.0, 1.0]]).data.sum(),
        lambda x: (_pk(rate_matrix_per_s=[[x]], volumes_L=[x]), x)[1],
        lambda x: _cable([0.01, x]).sum(),
    )
    for fn in cases:
        assert np.isnan(float(jax.jit(fn)(jnp.nan)))
        assert np.isfinite(float(jax.jit(fn)(0.02)))
    assert float(jax.grad(cases[1])(3.0)) == 1.0


def _pk(**change):
    from jaxfne.multiscale.pkpd import CompartmentPKParams, validate_pk_params

    base = {"rate_matrix_per_s": jnp.array([[-0.1]]), "input_scale": 1.0, "k_e0_per_s": 0.01,
            "volumes_L": jnp.array([5.0])}
    validate_pk_params(CompartmentPKParams(**{**base, **change}))


@pytest.mark.parametrize("field", ["input_scale", "k_e0_per_s"])
@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf")])
def test_pk_scalar_refused_under_grad_and_jvp(field, bad):
    def probe(v):
        _pk(**{field: v})
        return 2.0 * v

    with pytest.raises(ValueError, match=field):
        jax.grad(probe)(bad)
    with pytest.raises(ValueError, match=field):
        jax.jvp(probe, (bad,), (1.0,))


@pytest.mark.parametrize("field", ["input_scale", "k_e0_per_s"])
def test_pk_scalar_traced_passes_and_fixed_inside_jit_matches_eager(field):
    def probe(v):
        _pk(**{field: v})
        return 2.0 * v

    assert float(jax.grad(probe)(0.5)) == 2.0
    assert float(jax.grad(probe)(0.0)) == 2.0  # zero is allowed
    assert float(jax.jit(probe)(0.5)) == 1.0
    _pk(**{field: 0})
    jax.jit(lambda x: (_pk(**{field: 0}), x)[1])(1.0)
    for bad in (float("inf"), float("nan"), -1.0):
        with pytest.raises(ValueError, match=field):
            _pk(**{field: bad})
        with pytest.raises(ValueError, match=field):
            jax.jit(lambda x, b=bad: (_pk(**{field: b}), x)[1])(1.0)
    for odd in ("a", None, [1.0]):
        with pytest.raises(ValueError, match=field):
            _pk(**{field: odd})


def _a(values):
    """A float32 array, whatever the x64 setting is when the module is imported."""
    return jnp.asarray(np.asarray(values, dtype=np.float32))


# Inputs the jitted functions below receive as fixed arrays are built here, outside any traced function.
_NAN = float("nan")
_HH_ARGS = dict(ou_tau=_a([20.0, 20.0]), ou_sigma=_a([0.03, 0.03]), ou_key=jax.random.PRNGKey(0))
_FEED = dict(feed_current=_a(np.full((12, 2), 30.0)), feed_arrivals=_a(np.ones((12, 2))))


@functools.cache
def _hh_params():
    return make_hh_params(["E", "Ig"])


@functools.cache
def _lif_params():
    return make_lif_params(["simple", "complex"])


def _hh_case(**over):
    kw = dict(
        params=_hh_params(), n_steps=30, dt_ms=0.05, edge_pre=[0], edge_post=[1],
        edge_weight=[4.0], edge_receptor=[0], receptor_e_rev=(0.0, -80.0), receptor_tau_r=(0.2, 0.5),
        receptor_tau_d=(2.0, 5.0), receptor_slope=(5.0, 5.0), receptor_vth=(-20.0, -20.0),
        I_ext=None, **_HH_ARGS,
    )
    kw.update(over)
    return lambda: simulate_hh(**kw)["V_mV"]


def _lif_case(**over):
    kw = dict(n_steps=12, dt_ms=0.5, **_FEED)
    kw.update(over)
    return lambda: simulate_lif_edge(_lif_params(), **kw)["spikes"]


_PSD, _FREQS = _a(np.arange(24.0).reshape(8, 3)), _a(np.linspace(0.0, 70.0, 8))
_TRACE, _I_AX, _PSP = _a(np.arange(6.0).reshape(3, 2)), _a(np.arange(4.0)), _a(np.arange(4.0))
_ORI = _a([0.0, 0.0, 2.0])
_CAP, _LINE = _a([[0.0, 0.0, 0.001], [0.0, 0.0, 0.002]]), _a([1e-4, 2e-4])
_ONES, _DEPTHS = _a(np.ones((3, 2))), _a([0.0, 0.003])


def _bandpower_case(**over):
    kw = dict(psd=_PSD, freqs=_FREQS, bands={"low": (5.0, 25.0), "gamma": (40.0, 150.0)})
    kw.update(over)
    return lambda: jnp.stack(list(spectrolaminar_bandpower(**kw).values()))


def _layout_case(**over):
    kw = dict(x=_TRACE, layout="unit_by_time")
    kw.update(over)
    return lambda: _normalize_trace_layout(**kw)


def _conserved_case(**over):
    kw = dict(i_axial_nA=_I_AX, z_soma_m=0.0, z_dend_m=1e-4)
    kw.update(over)
    return lambda: conserved_dipole_sources(**kw)["dipole_Am"]


def _psp_case(**over):
    kw = dict(psp_mV=_PSP, dipole_moment_scale_Am_per_mV=2.0, orientation_vec=_ORI)
    kw.update(over)
    return lambda: population_dipole_from_psp(**kw)["dipole_Am"]


_SENSORS = (_a([[0.0, 0.0, 0.1], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]]),)
_SENSOR_ORI = _a(np.asarray(_SENSORS[0]) / 0.1)
_DIP = (_a([[0.0, 0.0, 0.02], [0.01, 0.0, 0.0]]), _a([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))


def _meg_case(**over):
    kw = dict(sensor_pos=_SENSORS[0], sensor_ori=_SENSOR_ORI, dipole_pos=_DIP[0], dipole_ori=_DIP[1])
    kw.update(over)
    return lambda: meg_sphere_leadfield(**kw)


def _eeg_case(**over):
    kw = dict(electrode_pos=_SENSORS[0], dipole_pos=_DIP[0], dipole_ori=_DIP[1], conductivity_s_per_m=0.33)
    kw.update(over)
    return lambda: eeg_sphere_leadfield(**kw)


def _line_case(**over):
    kw = dict(source=_ONES, positions=_CAP, contact_depths=_DEPTHS,
              dendrite_length=_LINE, min_distance=1e-5)
    kw.update(over)
    return lambda: line_source_lfp(**kw)


_FIXED_CASES = [
    ("hh_sigma", _hh_case, {"ou_sigma": _a([_NAN, 0.0])}, "ou_sigma must be finite"),
    ("hh_tau", _hh_case, {"ou_tau": _a([0.0, 20.0])}, "ou_tau must be finite and > 0"),
    ("hh_tau_missing", _hh_case, {"ou_tau": None}, "ou_tau is required"),
    ("hh_key_missing", _hh_case, {"ou_key": None}, "ou_key is required"),
    ("lif_current", _lif_case, {"feed_current": _a(np.full((12, 2), _NAN))}, "feed_current must be finite"),
    ("lif_arrivals_nan", _lif_case, {"feed_arrivals": _a(np.full((12, 2), _NAN))}, "feed_arrivals must be finite"),
    ("lif_arrivals_neg", _lif_case, {"feed_arrivals": -_a(np.ones((12, 2)))}, "non-negative"),
    ("lif_arrivals_frac", _lif_case, {"feed_arrivals": _a(np.full((12, 2), 0.5))}, "whole event counts"),
    ("bandpower", _bandpower_case, None, None),
    ("layout", _layout_case, {"x": _a([[1.0, _NAN]])}, "non-finite"),
    ("conserved", _conserved_case, {"z_dend_m": 0.0}, "must be distinct"),
    ("psp_scale_zero", _psp_case, {"dipole_moment_scale_Am_per_mV": 0.0}, "dipole_moment_scale_Am_per_mV"),
    ("psp_scale_nan", _psp_case, {"dipole_moment_scale_Am_per_mV": _NAN}, "dipole_moment_scale_Am_per_mV"),
    ("psp_orientation", _psp_case, {"orientation_vec": _a(np.zeros(3))}, "orientation_vec"),
    ("meg_sensors", _meg_case, {"sensor_pos": _SENSORS[0].at[0, 0].set(_NAN)}, "sensor_pos and sensor_ori must be finite"),
    ("meg_dipoles", _meg_case, {"dipole_pos": _DIP[0].at[0, 0].set(_NAN)}, "dipole_pos and dipole_ori must be finite"),
    ("meg_enclosed", _meg_case, {"dipole_pos": 6.0 * _DIP[0]}, "farther from the centre"),
    ("eeg_electrodes", _eeg_case, {"electrode_pos": _SENSORS[0].at[0, 0].set(_NAN)}, "electrode_pos must be finite"),
    ("eeg_radius", _eeg_case, {"electrode_pos": 0.0 * _SENSORS[0]}, "radius must be > 0"),
    ("eeg_sphere", _eeg_case, {"electrode_pos": _SENSORS[0].at[0, 2].set(0.2)}, "one sphere"),
    ("eeg_inside", _eeg_case, {"dipole_pos": 6.0 * _DIP[0]}, "inside the electrode sphere"),
    ("line_dendrite", _line_case, {"dendrite_length": _a([_NAN, 1e-4])}, "dendrite_length"),
]


@pytest.mark.parametrize("name,make,over,message", _FIXED_CASES, ids=[c[0] for c in _FIXED_CASES])
def test_fixed_input_checks_inside_jit_match_eager(name, make, over, message):
    eager = np.asarray(make()())
    inside = np.asarray(jax.jit(lambda s: make()() * s)(1.0))
    np.testing.assert_allclose(inside, eager, rtol=1e-5)
    if over is None:
        return
    with pytest.raises(ValueError, match=message):
        make(**over)()
    with pytest.raises(ValueError, match=message):
        jax.jit(lambda s: make(**over)() * s)(1.0)


@pytest.mark.x64
def test_fixed_float32_inputs_of_float64_runs_are_checked_inside_jit():
    """The check judges the array the caller gave; its float64 conversion is traced inside jit."""
    hh_params, lif_params = make_hh_params(["E", "Ig"]), make_lif_params(["simple", "complex"])
    assert lif_params.tau_m_ms.dtype == jnp.float64
    hh_kw = dict(params=hh_params, n_steps=30, dt_ms=0.05, **_HH_ARGS)
    run = lambda **over: simulate_hh(**{**hh_kw, **over})["V_mV"]  # noqa: E731
    np.testing.assert_allclose(
        np.asarray(jax.jit(lambda s: run() * s)(1.0)), np.asarray(run()), rtol=1e-5)
    bad_sigma, bad_tau, half = _a([_NAN, 0.0]), _a([0.0, 20.0]), _a(np.full((12, 2), 0.5))
    with pytest.raises(ValueError, match="ou_sigma must be finite"):
        jax.jit(lambda s: run(ou_sigma=bad_sigma) * s)(1.0)
    with pytest.raises(ValueError, match="ou_tau must be finite and > 0"):
        jax.jit(lambda s: run(ou_tau=bad_tau) * s)(1.0)
    with pytest.raises(ValueError, match="ou_tau is required"):
        jax.jit(lambda s: run(ou_tau=None) * s)(1.0)
    lif_kw = dict(n_steps=12, dt_ms=0.5, **_FEED)
    spikes = lambda **over: simulate_lif_edge(lif_params, **{**lif_kw, **over})["spikes"]  # noqa: E731
    np.testing.assert_array_equal(np.asarray(jax.jit(lambda s: spikes() * s)(1)), np.asarray(spikes()))
    with pytest.raises(ValueError, match="whole event counts"):
        jax.jit(lambda s: spikes(feed_arrivals=half) * s)(1.0)


def test_bandpower_fixed_freqs_with_traced_psd_and_empty_band():
    psd = jnp.arange(24.0).reshape(8, 3)
    freqs = jnp.linspace(0.0, 70.0, 8)
    bands = {"low": (5.0, 25.0), "none": (1000.0, 2000.0)}
    eager = spectrolaminar_bandpower(psd, freqs, bands)
    assert eager["none"].dtype == jnp.float32 and not np.any(np.asarray(eager["none"]))
    jitted = jax.jit(lambda p: spectrolaminar_bandpower(p, freqs, bands))(psd)
    for key in eager:
        assert jitted[key].dtype == eager[key].dtype
        np.testing.assert_array_equal(np.asarray(jitted[key]), np.asarray(eager[key]))
    grad = jax.grad(lambda p: spectrolaminar_bandpower(p, freqs, bands)["low"].sum())(psd)
    assert float(grad.sum()) == pytest.approx(3.0)


def test_head_traced_dipoles_run_with_fixed_sensors_checked():
    sensor, sensor_ori = _SENSORS[0], _SENSOR_ORI
    eager = meg_sphere_leadfield(sensor, sensor_ori, *_DIP)
    traced = jax.jit(lambda p: meg_sphere_leadfield(sensor, sensor_ori, p, _DIP[1]))(_DIP[0])
    np.testing.assert_allclose(np.asarray(traced), np.asarray(eager), rtol=1e-5)
    bad = sensor.at[0, 0].set(_NAN)
    with pytest.raises(ValueError, match="sensor_pos and sensor_ori must be finite"):
        jax.jit(lambda p: meg_sphere_leadfield(bad, sensor_ori, p, _DIP[1]))(_DIP[0])
    with pytest.raises(ValueError, match="sensor_pos and sensor_ori must be finite"):
        jax.jit(lambda o: meg_sphere_leadfield(bad, o, *_DIP))(sensor_ori)


_HEAD_REFUSED_UNDER_AD = [
    ("meg_sensor_nan", _meg_case, "sensor_pos", _SENSORS[0].at[0, 0].set(_NAN), "sensor_pos and sensor_ori must be finite"),
    ("meg_dipole_nan", _meg_case, "dipole_pos", _DIP[0].at[0, 0].set(_NAN), "dipole_pos and dipole_ori must be finite"),
    ("meg_sensor_inside", _meg_case, "sensor_pos", 0.01 * _SENSORS[0], "farther from the centre"),
    ("meg_dipole_outside", _meg_case, "dipole_pos", 6.0 * _DIP[0], "farther from the centre"),
    ("eeg_electrode_nan", _eeg_case, "electrode_pos", _SENSORS[0].at[0, 0].set(_NAN), "electrode_pos must be finite"),
    ("eeg_electrode_off", _eeg_case, "electrode_pos", _SENSORS[0].at[0, 2].set(0.2), "one sphere"),
    ("eeg_dipole_outside", _eeg_case, "dipole_pos", 6.0 * _DIP[0], "inside the electrode sphere"),
    ("line_dendrite_nan", _line_case, "dendrite_length", _a([_NAN, 1e-4]), "dendrite_length"),
]


@pytest.mark.parametrize("name,make,argument,bad,message", _HEAD_REFUSED_UNDER_AD, ids=[c[0] for c in _HEAD_REFUSED_UNDER_AD])
def test_head_geometry_is_refused_under_grad_and_jvp(name, make, argument, bad, message):
    """A traced input that carries a concrete value is judged; the same input under jit passes unjudged."""

    def total(value):
        return jnp.sum(make(**{argument: value})())

    with pytest.raises(ValueError, match=message):
        jax.grad(total)(bad)
    with pytest.raises(ValueError, match=message):
        jax.jvp(total, (bad,), (jnp.ones_like(bad),))
    jax.jit(total)(bad)


@pytest.mark.parametrize("make,argument,value", [
    (_meg_case, "sensor_pos", _SENSORS[0]), (_meg_case, "dipole_pos", _DIP[0]),
    (_eeg_case, "electrode_pos", _SENSORS[0]), (_eeg_case, "dipole_pos", _DIP[0]),
    (_line_case, "dendrite_length", _LINE),
])
def test_head_gradients_of_valid_geometry_are_finite(make, argument, value):
    def total(v):
        return jnp.sum(make(**{argument: v})() ** 2)

    grad, jitted = jax.grad(total)(value), jax.jit(jax.grad(total))(value)
    assert np.all(np.isfinite(np.asarray(grad)))
    np.testing.assert_allclose(np.asarray(jitted), np.asarray(grad), rtol=1e-3, atol=1e-5 * float(jnp.abs(grad).max()))


_TWO_DEVICES = """
import jax, jax.numpy as jnp, numpy as np
from jaxfne.fields.head import eeg_sphere_leadfield, meg_sphere_leadfield
from jaxfne.multiscale.observation import conserved_dipole_sources

first, second = jax.devices("cpu")
on = lambda values, device: jax.device_put(jnp.asarray(values), device)
sensors = [[0.0, 0.0, 0.1], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]]
dipoles, moments = [[0.0, 0.0, 0.02], [0.01, 0.0, 0.0]], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
outside = [[0.0, 0.0, 0.2], [0.01, 0.0, 0.0]]
cases = {
    "meg": ((sensors, sensors), (dipoles, moments), outside, meg_sphere_leadfield, "farther from the centre"),
    "eeg": ((sensors,), (dipoles, moments), outside,
            lambda e, d, m: eeg_sphere_leadfield(e, d, m, conductivity_s_per_m=0.33), "inside the electrode sphere"),
    "depths": ((1e-4,), (0.0,), 1e-4, lambda zd, zs: conserved_dipole_sources(np.arange(4.0), zs, zd)["dipole_Am"],
               "must be distinct"),
}
for name, (left, right, bad, run, message) in cases.items():
    fixed = [on(v, first) for v in left]  # built outside the jitted function
    results = []
    for device in (second, first):
        other = [on(v, device) for v in right]
        results.append(np.asarray(jax.jit(lambda s: s * run(*fixed, *other))(1.0)))
    np.testing.assert_array_equal(*results, err_msg=name)
    refused = [on(bad, second), *(on(v, second) for v in right[1:])]
    try:
        jax.jit(lambda s: s * run(*fixed, *refused))(1.0)
    except ValueError as error:
        assert message in str(error), (name, error)
    else:
        raise AssertionError(name + " was accepted")
print("ok")
"""


def test_fixed_arrays_on_two_devices_are_judged_inside_jit():
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "XLA_FLAGS": "--xla_force_host_platform_device_count=2"}
    done = subprocess.run([sys.executable, "-c", _TWO_DEVICES], env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0 and done.stdout.strip() == "ok", done.stderr[-2000:]


def test_observation_traced_current_with_fixed_depths_is_checked():
    out = jax.jit(lambda i: conserved_dipole_sources(i, 0.0, 1e-4)["dipole_Am"])(jnp.arange(4.0))
    np.testing.assert_allclose(np.asarray(out), np.asarray(_conserved_case()()), rtol=1e-5)
    with pytest.raises(ValueError, match="must be distinct"):
        jax.jit(lambda i: conserved_dipole_sources(i, 1.0, 1.0)["dipole_Am"])(jnp.arange(4.0))


def test_traced_noise_and_feed_values_are_checked_as_before():
    def probe(make, name):
        def run(v):
            return jnp.sum(make(**{name: v})())

        return run

    with pytest.raises(ValueError, match="ou_sigma must be finite"):
        jax.jvp(probe(_hh_case, "ou_sigma"), (jnp.array([_NAN, 0.0]),), (jnp.ones(2),))
    with pytest.raises(ValueError, match="feed_current must be finite"):
        jax.jvp(probe(_lif_case, "feed_current"), (jnp.full((12, 2), _NAN),), (jnp.ones((12, 2)),))
    jax.jvp(probe(_hh_case, "ou_sigma"), (jnp.array([0.03, 0.03]),), (jnp.ones(2),))
    jax.jvp(probe(_lif_case, "feed_current"), (jnp.full((12, 2), 30.0),), (jnp.ones((12, 2)),))


def test_record_weight_trace_false_parity_and_refusal():
    import jaxfne as jtfne
    from jaxfne.emitters import simulate_edge_recurrent_izhikevich_homeostatic

    with jax.default_device(jax.devices("cpu")[0]):
        spec = (
            jtfne.configuration()
            .network(name="c03_test", kind="balanced_ei_population", n=20, cell_types={"E": 0.8, "PV": 0.2})
            .emitter(family="izhikevich", preset="cortical_eig")
            .field(domain="laminar_column", conductivity="proxy", boundary="declared_proxy", gauge="mean_zero")
            .probe(name="p", modes=["spikes", "V_m", "source"], n_contacts=4)
        )
        model = jtfne.construct(spec)
        emitter = model.params["emitter"]
        edges = model.params["edge_list"]
        key = jax.random.PRNGKey(0)
        kw = dict(n_steps=40, dt_ms=0.5, key=key, eta=0.01, k_gain=1.0)

        v1, s1, src1, d1 = simulate_edge_recurrent_izhikevich_homeostatic(
            emitter, edges, record_weight_trace=True, **kw
        )
        v2, s2, src2, d2 = simulate_edge_recurrent_izhikevich_homeostatic(
            emitter, edges, record_weight_trace=False, **kw
        )
        assert "w_trace" in d1
        assert "w_trace" not in d2
        np.testing.assert_array_equal(np.asarray(v1), np.asarray(v2))
        np.testing.assert_array_equal(np.asarray(s1), np.asarray(s2))
        np.testing.assert_array_equal(np.asarray(src1), np.asarray(src2))
        np.testing.assert_array_equal(np.asarray(d1["w_final"]), np.asarray(d2["w_final"]))
        np.testing.assert_array_equal(np.asarray(d1["r_trace"]), np.asarray(d2["r_trace"]))

        with pytest.raises(TypeError, match="record_weight_trace must be a bool"):
            simulate_edge_recurrent_izhikevich_homeostatic(
                emitter, edges, record_weight_trace=0, **kw  # type: ignore[arg-type]
            )

    base_hp = dict(eta=0.01, k_gain=1.0)
    sig_on = jtfne.simulate(
        model,
        jtfne.Simulation(
            duration_ms=20.0,
            dt_ms=0.5,
            seed=7,
            runtime=jtfne.RuntimeConfig(
                backend="cpu",
                recurrent_backend="edge_list",
                enable_homeostasis=True,
                homeostasis_params={**base_hp, "record_weight_trace": True},
            ),
        ),
    )
    diag_on = dict(model._last_homeostasis_diag)
    sig_off = jtfne.simulate(
        model,
        jtfne.Simulation(
            duration_ms=20.0,
            dt_ms=0.5,
            seed=7,
            runtime=jtfne.RuntimeConfig(
                backend="cpu",
                recurrent_backend="edge_list",
                enable_homeostasis=True,
                homeostasis_params={**base_hp, "record_weight_trace": False},
            ),
        ),
    )
    diag_off = dict(model._last_homeostasis_diag)
    assert "w_trace" in diag_on
    assert "w_trace" not in diag_off
    np.testing.assert_array_equal(np.asarray(sig_on.spikes), np.asarray(sig_off.spikes))
    np.testing.assert_array_equal(np.asarray(diag_on["w_final"]), np.asarray(diag_off["w_final"]))

    with pytest.raises(TypeError, match="record_weight_trace"):
        jtfne.simulate(
            model,
            jtfne.Simulation(
                duration_ms=20.0,
                dt_ms=0.5,
                seed=7,
                runtime=jtfne.RuntimeConfig(
                    backend="cpu",
                    recurrent_backend="edge_list",
                    enable_homeostasis=True,
                    homeostasis_params={**base_hp, "record_weight_trace": "no"},
                ),
            ),
        )
