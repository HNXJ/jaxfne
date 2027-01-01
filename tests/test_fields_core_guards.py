"""Guard and precision tests for fields core modules."""

from __future__ import annotations

import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne.fields.ephaptic import finite_coherence_ephaptic_calibration
from jaxfne.fields.head import line_source_lfp
from jaxfne.fields.kernel_lfp import apply_probe_impedance, cable_cell
from jaxfne.fields.solvers import (
    experimental_poisson_1d,
    experimental_poisson_1d_from_neuron_table,
)


def _run_x64(code: str) -> str:
    env = dict(os.environ, JAX_ENABLE_X64="1", PYTHONPATH=".")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    return proc.stdout.strip()


# ---------------------------------------------------------------------------
# cable_cell parent index validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sections",
    [
        [
            dict(z0=0.0, z1=10.0, diam=1.0, n=1, parent=-1),
            dict(z0=10.0, z1=20.0, diam=1.0, n=1, parent=-2),
        ],
        [
            dict(z0=0.0, z1=10.0, diam=1.0, n=1, parent=-1),
            dict(z0=10.0, z1=20.0, diam=1.0, n=1, parent=-1),
        ],
        [
            dict(z0=0.0, z1=10.0, diam=1.0, n=1, parent=-1),
            dict(z0=10.0, z1=20.0, diam=1.0, n=1, parent=1),
        ],
        [
            dict(z0=0.0, z1=10.0, diam=1.0, n=1, parent=-2),
        ],
    ],
)
def test_cable_cell_rejects_invalid_parent(sections):
    with pytest.raises(ValueError):
        cable_cell(sections)


def test_cable_cell_accepts_valid_chain():
    cell = cable_cell(
        [
            dict(z0=0.0, z1=10.0, diam=2.0, n=2, parent=-1),
            dict(z0=10.0, z1=20.0, diam=1.0, n=1, parent=0),
        ]
    )
    assert cell.n_comp == 3
    assert cell.parent == (-1, 0, 1)


# ---------------------------------------------------------------------------
# apply_probe_impedance dtype, domain validation, and precision
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("in_dtype", [jnp.int32, jnp.float16])
def test_apply_probe_impedance_promotes_to_float32(in_dtype):
    sig = jnp.array([1, 2, 3, 4], dtype=in_dtype)
    out = apply_probe_impedance(
        sig,
        dt_ms=0.1,
        contact_impedance_mohm=1.0,
        shunt_capacitance_pf=10.0,
        input_impedance_mohm=1000.0,
    )
    assert out.dtype == jnp.float32
    assert jnp.all(jnp.isfinite(out))


def test_apply_probe_impedance_rejects_empty_time_axis():
    sig = jnp.zeros((2, 0), dtype=jnp.float32)
    with pytest.raises(ValueError):
        apply_probe_impedance(
            sig,
            dt_ms=0.1,
            contact_impedance_mohm=1.0,
            shunt_capacitance_pf=10.0,
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(dt_ms=0.0, contact_impedance_mohm=1.0, shunt_capacitance_pf=10.0),
        dict(dt_ms=-0.1, contact_impedance_mohm=1.0, shunt_capacitance_pf=10.0),
        dict(dt_ms=float("nan"), contact_impedance_mohm=1.0, shunt_capacitance_pf=10.0),
        dict(dt_ms=float("inf"), contact_impedance_mohm=1.0, shunt_capacitance_pf=10.0),
        dict(dt_ms=0.1, contact_impedance_mohm=-1.0, shunt_capacitance_pf=10.0),
        dict(dt_ms=0.1, contact_impedance_mohm=float("nan"), shunt_capacitance_pf=10.0),
        dict(dt_ms=0.1, contact_impedance_mohm=float("inf"), shunt_capacitance_pf=10.0),
        dict(dt_ms=0.1, contact_impedance_mohm=1.0, shunt_capacitance_pf=-1.0),
        dict(dt_ms=0.1, contact_impedance_mohm=1.0, shunt_capacitance_pf=float("nan")),
        dict(dt_ms=0.1, contact_impedance_mohm=1.0, shunt_capacitance_pf=float("inf")),
        dict(dt_ms=0.1, contact_impedance_mohm=1.0, shunt_capacitance_pf=10.0, input_impedance_mohm=0.0),
        dict(dt_ms=0.1, contact_impedance_mohm=1.0, shunt_capacitance_pf=10.0, input_impedance_mohm=-10.0),
        dict(dt_ms=0.1, contact_impedance_mohm=1.0, shunt_capacitance_pf=10.0, input_impedance_mohm=float("nan")),
        dict(dt_ms=0.1, contact_impedance_mohm=1.0, shunt_capacitance_pf=10.0, input_impedance_mohm=float("inf")),
    ],
)
def test_apply_probe_impedance_rejects_invalid_eager_params(kwargs):
    sig = jnp.ones((5,), dtype=jnp.float32)
    with pytest.raises(ValueError):
        apply_probe_impedance(sig, **kwargs)


@pytest.mark.parametrize(
    "bad_arg,val",
    [
        ("dt_ms", -0.5),
        ("contact_impedance_mohm", -1.0),
        ("shunt_capacitance_pf", -5.0),
        ("input_impedance_mohm", 0.0),
    ],
)
def test_apply_probe_impedance_masks_traced_invalid_params_with_nan(bad_arg, val):
    fn = jax.jit(
        lambda x, v: apply_probe_impedance(
            x,
            dt_ms=v if bad_arg == "dt_ms" else 0.1,
            contact_impedance_mohm=v if bad_arg == "contact_impedance_mohm" else 1.0,
            shunt_capacitance_pf=v if bad_arg == "shunt_capacitance_pf" else 10.0,
            input_impedance_mohm=v if bad_arg == "input_impedance_mohm" else 1000.0,
        )
    )
    out = fn(jnp.ones((4,), dtype=jnp.float32), jnp.asarray(val, dtype=jnp.float32))
    assert jnp.all(jnp.isnan(out))


def test_apply_probe_impedance_small_dt_over_tau_precision():
    sig = jnp.array([0.0, 1.0], dtype=jnp.float32)
    r_e = 1.0
    c_in = 1000.0
    r_in = 1e9
    dt_ms = 1e-6
    out = apply_probe_impedance(
        sig,
        dt_ms=dt_ms,
        contact_impedance_mohm=r_e,
        shunt_capacitance_pf=c_in,
        input_impedance_mohm=r_in,
    )
    tau_ms = (r_e * r_in / (r_e + r_in)) * c_in * 1e-3
    g_dc = r_in / (r_e + r_in)
    expected = g_dc * (-np.expm1(-dt_ms / tau_ms))
    np.testing.assert_allclose(float(out[1]), expected, rtol=1e-5, atol=0.0)


@pytest.mark.parametrize(
    "r_e,r_in,c_in,dt_ms,expected_tau",
    [
        # r_e * r_in overflows float32 (~3.4e38) while r_e + r_in is finite.
        (1e20, 1e20, 1e-17, 0.5, 0.5),
        # Both r_e * r_in and r_e + r_in overflow float32.
        (3e38, 3e38, 1e-35, 1.0, 1.5),
    ],
)
def test_apply_probe_impedance_large_resistances_do_not_overflow(r_e, r_in, c_in, dt_ms, expected_tau):
    sig = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32)
    out = apply_probe_impedance(
        sig,
        dt_ms=jnp.float32(dt_ms),
        contact_impedance_mohm=jnp.float32(r_e),
        shunt_capacitance_pf=jnp.float32(c_in),
        input_impedance_mohm=jnp.float32(r_in),
    )
    assert out.dtype == jnp.float32
    assert jnp.all(jnp.isfinite(out))
    g_dc = 0.5
    a = np.exp(-dt_ms / expected_tau)
    one_minus_a = -np.expm1(-dt_ms / expected_tau)
    y0 = g_dc * 1.0
    y1 = a * y0 + g_dc * one_minus_a * 2.0
    y2 = a * y1 + g_dc * one_minus_a * 3.0
    np.testing.assert_allclose(np.asarray(out), [y0, y1, y2], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    "param",
    ["dt_ms", "contact_impedance_mohm", "shunt_capacitance_pf", "input_impedance_mohm"],
)
@pytest.mark.parametrize("bad_bool", [True, np.bool_(True), np.array(True)])
def test_apply_probe_impedance_rejects_boolean_scalars(param, bad_bool):
    sig = jnp.ones((4,), dtype=jnp.float32)
    kwargs = dict(
        dt_ms=0.1,
        contact_impedance_mohm=1.0,
        shunt_capacitance_pf=10.0,
        input_impedance_mohm=1000.0,
    )
    kwargs[param] = bad_bool
    with pytest.raises(ValueError):
        apply_probe_impedance(sig, **kwargs)


def test_apply_probe_impedance_rejects_complex_signal():
    sig = jnp.array([1.0 + 0.5j, 2.0 - 0.5j], dtype=jnp.complex64)
    with pytest.raises(ValueError, match="complex"):
        apply_probe_impedance(
            sig,
            dt_ms=0.1,
            contact_impedance_mohm=1.0,
            shunt_capacitance_pf=10.0,
        )


# ---------------------------------------------------------------------------
# finite_coherence_ephaptic_calibration coherence validation & RMS dtype
# ---------------------------------------------------------------------------


_CONSERVE_MODES = (
    "finite_coherence_power",
    "per_cell_current",
    "total_current",
    "coherent_power",
    "incoherent_power",
)


@pytest.mark.parametrize("conserve", _CONSERVE_MODES)
@pytest.mark.parametrize("bad_coh", [-0.2, 1.2, float("nan"), float("inf")])
def test_finite_coherence_calibration_rejects_invalid_coherence_sim_all_modes(conserve, bad_coh):
    field_op = jnp.ones((2, 2), dtype=jnp.float32)
    obs_idx = jnp.array([0, 1], dtype=jnp.int32)
    g_l = jnp.array([1.0, 1.0], dtype=jnp.float32)
    with pytest.raises(ValueError):
        finite_coherence_ephaptic_calibration(
            field_op,
            obs_idx,
            g_l,
            1.0,
            n_sim=10.0,
            n_bio=10.0,
            coherence_sim=bad_coh,
            coherence_bio=0.0,
            conserve=conserve,
        )


@pytest.mark.parametrize("conserve", ["per_cell_current", "total_current", "incoherent_power"])
@pytest.mark.parametrize("bad_coh", [-0.5, 1.5, float("nan")])
def test_finite_coherence_calibration_masks_traced_invalid_coherence_sim(conserve, bad_coh):
    field_op = jnp.ones((2, 2), dtype=jnp.float32)
    obs_idx = jnp.array([0, 1], dtype=jnp.int32)
    g_l = jnp.array([1.0, 1.0], dtype=jnp.float32)

    @jax.jit
    def _run(c_s):
        res = finite_coherence_ephaptic_calibration(
            field_op,
            obs_idx,
            g_l,
            1.0,
            n_sim=10.0,
            n_bio=10.0,
            coherence_sim=c_s,
            coherence_bio=0.0,
            conserve=conserve,
        )
        return (
            res["finite_coherence_power_ratio"],
            res["power_factor"],
            res["rms_amplitude_factor"],
            res["alpha_calibrated"],
        )

    fcpr, pf, rms, alpha = _run(jnp.asarray(bad_coh, dtype=jnp.float32))
    assert jnp.isnan(fcpr)
    assert jnp.isnan(pf)
    assert jnp.isnan(rms)
    assert jnp.isnan(alpha)


def test_finite_coherence_calibration_preserves_float64_rms():
    out = _run_x64(
        "import jax.numpy as jnp\n"
        "from jaxfne.fields.ephaptic import finite_coherence_ephaptic_calibration\n"
        "res = finite_coherence_ephaptic_calibration(\n"
        "    jnp.ones((2, 2), dtype=jnp.float32),\n"
        "    jnp.array([0, 1], dtype=jnp.int32),\n"
        "    jnp.array([1.0, 1.0], dtype=jnp.float32),\n"
        "    1.0,\n"
        "    n_sim=jnp.float32(10.0),\n"
        "    n_bio=jnp.float32(10.0),\n"
        "    target_rms_mv_per_mm=jnp.float64(1.0 + 1e-12),\n"
        "    model_rms_mv_per_mm=jnp.float64(1.0),\n"
        ")\n"
        "print(res['alpha_calibrated'].dtype, float(res['alpha_calibrated'] - 1.0))\n"
    )
    dtype_str, delta_str = out.split()
    assert dtype_str == "float64"
    assert abs(float(delta_str) - 1e-12) < 1e-14


# ---------------------------------------------------------------------------
# experimental_poisson_1d precision and input validation
# ---------------------------------------------------------------------------


def test_experimental_poisson_1d_respects_float32_with_float64_dx():
    out = _run_x64(
        "import numpy as np\n"
        "import jax.numpy as jnp\n"
        "from jaxfne.fields.solvers import experimental_poisson_1d\n"
        "s = jnp.array([1.0, -1.0, 0.5, -0.5], dtype=jnp.float32)\n"
        "phi, res, man = experimental_poisson_1d(s, 1.0, np.float64(0.1), precision='float32')\n"
        "print(phi.dtype, res.dtype, man['precision'])\n"
    )
    assert out == "float32 float32 float32"


@pytest.mark.parametrize(
    "bad_sources",
    [
        jnp.array(1.0, dtype=jnp.float32),
        jnp.zeros((4, 2), dtype=jnp.float32),
        jnp.zeros((0,), dtype=jnp.float32),
    ],
)
def test_experimental_poisson_1d_rejects_bad_source_shape(bad_sources):
    with pytest.raises(ValueError):
        experimental_poisson_1d(bad_sources, 1.0, 0.1)


@pytest.mark.parametrize(
    "bad_cond",
    [
        jnp.ones((3, 1), dtype=jnp.float32),
        jnp.ones((3, 2), dtype=jnp.float32),
    ],
)
def test_experimental_poisson_1d_rejects_bad_conductivity_ndim(bad_cond):
    sources = jnp.array([1.0, -1.0, 0.5, -0.5], dtype=jnp.float32)
    with pytest.raises(ValueError):
        experimental_poisson_1d(sources, bad_cond, 0.1)


@pytest.mark.parametrize("bad_cond", [0.0, -1.0, float("nan"), float("inf")])
def test_experimental_poisson_1d_n1_rejects_invalid_scalar_conductivity(bad_cond):
    sources = jnp.array([0.0], dtype=jnp.float32)
    with pytest.raises(ValueError):
        experimental_poisson_1d(sources, bad_cond, 0.1)


@pytest.mark.parametrize("bad_cond", [0.0, -1.0, float("nan")])
def test_experimental_poisson_1d_n1_masks_traced_invalid_conductivity(bad_cond):
    fn = jax.jit(
        lambda s, c: experimental_poisson_1d(s, c, 0.1)[:2]
    )
    phi, res = fn(jnp.array([0.0], dtype=jnp.float32), jnp.asarray(bad_cond, dtype=jnp.float32))
    assert jnp.all(jnp.isnan(phi))
    assert jnp.all(jnp.isnan(res))


# ---------------------------------------------------------------------------
# experimental_poisson_1d_from_neuron_table validation and float64
# ---------------------------------------------------------------------------


def test_neuron_table_bridge_rejects_empty_table():
    with pytest.raises(ValueError):
        experimental_poisson_1d_from_neuron_table([], np.zeros(0), 1.0, 4)


@pytest.mark.parametrize("bad_bins", [0, 1, -2, True])
def test_neuron_table_bridge_rejects_invalid_n_bins(bad_bins):
    rows = [{"z": 0.0}, {"z": 1.0}]
    with pytest.raises(ValueError):
        experimental_poisson_1d_from_neuron_table(rows, np.array([1.0, -1.0]), 1.0, bad_bins)


def test_neuron_table_bridge_rejects_non_1d_sources():
    rows = [{"z": 0.0}, {"z": 1.0}]
    with pytest.raises(ValueError):
        experimental_poisson_1d_from_neuron_table(rows, np.zeros((2, 1)), 1.0, 4)


def test_neuron_table_bridge_rejects_nonfinite_z():
    rows = [{"z": 0.0}, {"z": float("nan")}]
    with pytest.raises(ValueError):
        experimental_poisson_1d_from_neuron_table(rows, np.array([1.0, -1.0]), 1.0, 4)


def test_neuron_table_bridge_preserves_float64_under_x64():
    out = _run_x64(
        "import numpy as np\n"
        "from jaxfne.fields.solvers import experimental_poisson_1d_from_neuron_table\n"
        "rows = [{'z': 0.0}, {'z': 1.0}, {'z': 2.0}]\n"
        "src = np.array([1.0, -0.5, -0.5], dtype=np.float64)\n"
        "phi, res, man = experimental_poisson_1d_from_neuron_table(rows, src, 1.0, 5, precision='float64')\n"
        "print(phi.dtype, res.dtype, man['precision'])\n"
    )
    assert out == "float64 float64 float64"


# ---------------------------------------------------------------------------
# line_source_lfp validation
# ---------------------------------------------------------------------------


def _valid_line_source_args():
    q = jnp.ones((2, 2), dtype=jnp.float32)
    pos = jnp.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.2]], dtype=jnp.float32)
    depths = jnp.array([0.0, 0.1, 0.2], dtype=jnp.float32)
    return q, pos, depths


@pytest.mark.parametrize("bad_kw", [{"conductivity": float("inf")}, {"min_distance": float("inf")}])
def test_line_source_lfp_rejects_infinite_scalars(bad_kw):
    q, pos, depths = _valid_line_source_args()
    kw = dict(min_distance=0.02, conductivity=1.0)
    kw.update(bad_kw)
    with pytest.raises(ValueError):
        line_source_lfp(q, pos, depths, 0.1, **kw)


@pytest.mark.parametrize("bad_exy", [(0.0,), (0.0, 0.0, 0.0), (float("nan"), 0.0), (float("inf"), 0.0)])
def test_line_source_lfp_rejects_bad_electrode_xy(bad_exy):
    q, pos, depths = _valid_line_source_args()
    with pytest.raises(ValueError):
        line_source_lfp(q, pos, depths, 0.1, min_distance=0.02, electrode_xy=bad_exy)


@pytest.mark.parametrize(
    "bad_depths",
    [
        jnp.array([], dtype=jnp.float32),
        jnp.array([0.0, float("nan")], dtype=jnp.float32),
        jnp.array([0.0, float("inf")], dtype=jnp.float32),
        jnp.zeros((2, 2), dtype=jnp.float32),
    ],
)
def test_line_source_lfp_rejects_bad_contact_depths(bad_depths):
    q, pos, _ = _valid_line_source_args()
    with pytest.raises(ValueError):
        line_source_lfp(q, pos, bad_depths, 0.1, min_distance=0.02)


@pytest.mark.parametrize("bad_val", [float("nan"), float("inf")])
def test_line_source_lfp_rejects_nonfinite_positions(bad_val):
    q, pos, depths = _valid_line_source_args()
    bad_pos = pos.at[0, 0].set(bad_val)
    with pytest.raises(ValueError):
        line_source_lfp(q, bad_pos, depths, 0.1, min_distance=0.02)
