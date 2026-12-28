"""Permanent regression tests for P-055 (no-local singleton collision & oracle parity)
and P-053 (remaining 4-factor sparse-weight STDP discriminators).
"""
from __future__ import annotations

import copy
import sys
import types
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_PORT = _ROOT / "artifacts" / "etudes" / "papers" / "pcl" / "port"
for _p in (str(_PORT), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import numba  # noqa: F401
except ModuleNotFoundError:
    _nb = types.ModuleType("numba")
    _nb.njit = lambda *a, **k: (lambda fn: fn)
    sys.modules["numba"] = _nb

pytest.importorskip("h5py", reason="pcl_event_ref requires optional h5py")

import pcl_event_ref as ref  # noqa: E402
import run_tuning as rt  # noqa: E402
import test_p053_sparse_fixture as fxt  # noqa: E402


def _warehouse_roots(*suffix: str) -> Path:
    for base in (Path("F:/warehouse/pcl"), Path("/mnt/f/warehouse/pcl")):
        cand = base.joinpath(*suffix)
        if cand.exists():
            return cand
    return Path("/mnt/f/warehouse/pcl").joinpath(*suffix)


_NET_CSTDP3 = _warehouse_roots(
    "data", "PCL_datasets_and_networks", "add_simulations_cSTDP", "cSTDP3"
)
_NPZ_135 = _warehouse_roots(
    "data", "PCL_datasets_and_networks", "grating", "counterphase_gratingComplex",
    "test7", "135", "0", "0", "0.npz",
)


# ---------------------------------------------------------------------------
# P-055: _core_tables singleton disjointness & C++ oracle zero-weight parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ("full", "local-only", "no-local", "no-local-simple"))
def test_core_tables_disjoint_singletons_all_modes(mode: str):
    """Under no-local, simple and complex cells must receive disjoint singleton group IDs."""
    net = fxt._build(0, "V0")
    net.learning = False
    rt.apply_inhibition_mode(net, mode)
    ns, nc = int(net.NS), int(net.NC)
    _, blocks, groups = rt._core_tables(net, None, False)

    if mode == "no-local":
        assert int(np.unique(groups).size) == ns + nc, (
            f"no-local must give {ns + nc} disjoint singletons, got {np.unique(groups).size}"
        )
        assert tuple(blocks["members"].shape) == (ns + nc, 1)
    elif mode == "no-local-simple":
        # Simple cells are singletons disjoint from complex column groups.
        assert np.unique(groups[:ns]).size == ns
        assert set(groups[:ns].tolist()).isdisjoint(set(groups[ns:].tolist()))
    else:
        expected_cols = net.NX * net.NY + net.CX * net.CY
        assert int(np.unique(groups).size) == expected_cols


@pytest.mark.parametrize("mode", ("no-local", "local-only-zero-wi"))
def test_inhibit_vec_zero_weight_oracle_parity(mode: str):
    """Verify P-055 fix (no-local) and intended C++ oracle behavior (_inhibit_vec at w=0).

    When local_s/local_c are False (no-local), mm masks out all targets so zero spurious
    refractory subtraction occurs. When local_s/local_c are True with wi=0 (local-only-zero-wi),
    _inhibit_vec(wts=0.0) still decays V and subtracts R + Ad, matching PCLEventRef / C++.
    """
    net = fxt._build(0, "V0")
    net.learning = False
    if mode == "no-local":
        rt.apply_inhibition_mode(net, "no-local")
    else:
        rt.apply_inhibition_mode(net, "local-only")
        net.wi_s[:] = 0.0
        net.wi_c[:] = 0.0

    t, x, y, p = fxt._burst(fxt.N_EVENTS)
    oracle = copy.deepcopy(net)
    oracle.run(t, x, y, p)
    o = fxt._oracle_arrays(oracle)
    v_oracle = np.array(
        [c.V for c in oracle.s_cells] + [c.V for c in oracle.c_cells], dtype=np.float64
    )

    core = rt.run_core_events(net, t, x, y, p, learning=False, return_state=True)
    assert fxt._spikes_equal(o, core), f"spike mismatch under {mode}"
    assert int(core["simple_counts"].sum()) > 0, "fixture must produce simple spikes"
    np.testing.assert_allclose(
        np.asarray(core["state"]["V"], dtype=np.float64)[: int(net.NS) + int(net.NC)],
        v_oracle,
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.data_gated
@pytest.mark.skipif(
    not (_NET_CSTDP3 / "configs" / "network_config.json").is_file() or not _NPZ_135.is_file(),
    reason="cSTDP3 network or test7/135/0/0/0.npz warehouse files not present",
)
def test_p055_135_0_0_0_slice_matches_oracle():
    """Exact 160 ms replay on test7/135/0/0/0.npz (no-local, learning=False) including cell 797."""
    with np.load(_NPZ_135, allow_pickle=False) as z:
        t = z["arr_0"].astype(np.int64)
        x = z["arr_1"].astype(np.int64)
        y = z["arr_2"].astype(np.int64)
        p = z["arr_3"].astype(np.int64)
        c = z["arr_4"]
    keep = (c == 0) & (t <= 160000)
    t, x, y, p = t[keep], x[keep], y[keep], p[keep]

    net = ref.PCLEventRef(_NET_CSTDP3, learning=False)
    rt.apply_inhibition_mode(net, "no-local")

    oracle = copy.deepcopy(net)
    oracle.run(t, x, y, p)
    o = fxt._oracle_arrays(oracle)
    core = rt.run_core_events(net, t, x, y, p, learning=False)

    assert fxt._spikes_equal(o, core)
    assert int(core["simple_times_us"].size) == 138
    assert int(core["complex_times_us"].size) == 2537
    c797 = core["complex_times_us"][core["complex_times_cell"] == 797].tolist()
    assert c797 == [79021, 153986]


# ---------------------------------------------------------------------------
# P-053: Remaining 4 sparse-STDP discriminator factors + planted-defect ctrl
# ---------------------------------------------------------------------------


def _stream_for_factor(factor: str):
    t, x, y, p = fxt._burst(fxt.N_EVENTS)
    if factor == "F1_event_order_A":
        # Interleave two neighboring pixels in ascending coordinate order.
        x = np.where((np.arange(t.size) % 2) == 0, 170, 171).astype(np.int64)
        y = np.where((np.arange(t.size) % 2) == 0, 130, 131).astype(np.int64)
    elif factor == "F1_event_order_B":
        # Reverse the pixel-pair alternation order.
        x = np.where((np.arange(t.size) % 2) == 0, 171, 170).astype(np.int64)
        y = np.where((np.arange(t.size) % 2) == 0, 131, 130).astype(np.int64)
    elif factor == "F2_repeated_addresses":
        # Repeated hits at identical (x, y, p) across burst clusters.
        t = np.repeat(np.arange(1, 35, dtype=np.int64) * 100, 5)
        x = np.full(t.size, 170, dtype=np.int64)
        y = np.full(t.size, 130, dtype=np.int64)
        p = np.zeros(t.size, dtype=np.int64)
    elif factor == "F3_timestamp_ties":
        # Four distinct pixels sharing exact identical timestamps.
        n_groups = fxt.N_EVENTS // 4
        t = np.repeat(np.arange(1, n_groups + 1, dtype=np.int64) * 80, 4)
        xs = np.tile(np.array([170, 171, 170, 171], dtype=np.int64), n_groups)
        ys = np.tile(np.array([130, 130, 131, 131], dtype=np.int64), n_groups)
        x, y = xs, ys
        p = np.zeros(t.size, dtype=np.int64)
    elif factor == "F4_zero_vs_epsilon":
        pass
    else:
        raise ValueError(f"unknown factor {factor!r}")
    return t, x, y, p


@pytest.mark.parametrize(
    "factor",
    (
        "F1_event_order_A",
        "F1_event_order_B",
        "F2_repeated_addresses",
        "F3_timestamp_ties",
        "F4_zero_vs_epsilon",
    ),
)
@pytest.mark.parametrize("seed", (0, 1))
def test_p053_sparse_discriminators_and_planted_control(factor: str, seed: int):
    """All remaining P-053 sparse factors match PCLEventRef (rtol=1e-12) and catch +0.4% drift."""
    net = fxt._build(seed, "V2")
    if factor == "F4_zero_vs_epsilon":
        # Mix exact zeros with tiny 1e-12 entries in LAT/TD.
        for mat in (net.LAT, net.TD):
            zeros = np.flatnonzero(mat == 0.0)
            if zeros.size >= 4:
                mat.flat[zeros[: zeros.size // 4]] = 1e-12

    t, x, y, p = _stream_for_factor(factor)
    w_init = net.w_s.copy()
    oracle = copy.deepcopy(net)
    oracle.run(t, x, y, p)
    o = fxt._oracle_arrays(oracle)

    core = rt.run_core_events(net, t, x, y, p, learning=True)
    assert fxt._spikes_equal(o, core)
    assert int(core["simple_counts"].sum()) > 0
    assert int(core["complex_counts"].sum()) > 0
    assert not np.array_equal(core["w_s"], w_init), "fixture must engage STDP weights"

    for key, oval, cval in (
        ("w_s", oracle.w_s, core["w_s"]),
        ("wi_s", oracle.wi_s, core["wi_s"]),
        ("w_c", oracle.w_c, core["w_c"]),
    ):
        chk = fxt._rel(cval, oval)
        assert chk["within"], f"{factor} seed={seed} {key} exceeded rtol={fxt.RTOL}: {chk}"

    # Non-vacuousness: a +0.4% perturbation on an active w_s entry must be caught.
    nz = np.flatnonzero(core["w_s"])
    assert nz.size > 0
    perturbed = core["w_s"].copy()
    perturbed.flat[nz[0]] *= 1.004
    ctrl = fxt._rel(perturbed, oracle.w_s)
    assert not ctrl["within"] and ctrl["max_rel"] >= 1e-6
