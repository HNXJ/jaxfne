"""NWB files from simulation output (todo 0d): write_nwb round trip, read via jnwb."""

import json
import warnings

import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne import pynwb_compat
from jaxfne.jnwb_view import to_jnwb

pynwb = pytest.importorskip("pynwb")


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    model = jtfne.construct(jtfne.suite2_four_celltype_config(seed=0))
    sig = jtfne.simulate(model, duration_ms=50, dt_ms=0.1, seed=0)
    with pytest.warns(DeprecationWarning, match="0.5.13.*0.6.0.*jnwb_view"):
        path = pynwb_compat.write_nwb(
            sig, tmp_path_factory.mktemp("nwb") / "sim.nwb", identifier="jaxfne-test"
        )
    return to_jnwb(sig), path, sig


def test_round_trip_keeps_spikes_rate_and_proxy_status(written):
    view, path, _ = written
    assert sum(t.size for t in view.spike_times_s) > 0, "fixture must spike"
    with pynwb.NWBHDF5IO(str(path), "r") as io:
        nwb = io.read()
        units = nwb.units
        assert len(units) == len(view.spike_times_s)
        for u, times in enumerate(view.spike_times_s):
            np.testing.assert_array_equal(units["spike_times"][u], times)
        lfp = nwb.acquisition["lfp_proxy"]
        np.testing.assert_array_equal(lfp.data[:], view.lfp_proxy)
        assert lfp.rate == view.fs_hz and lfp.starting_time == view.t0_s
        assert lfp.unit == "RELATIVE_PROXY"
        assert not isinstance(lfp, pynwb.ecephys.ElectricalSeries)
        np.testing.assert_array_equal(nwb.acquisition["V_m"].data[:], view.V_m)
        assert json.loads(nwb.notes)["dt_ms"] == view.dt_ms


def test_jnwb_reads_the_written_spikes(written):
    jnwb = pytest.importorskip("jnwb")
    view, path, _ = written
    unit = int(np.argmax([t.size for t in view.spike_times_s]))
    np.testing.assert_array_equal(jnwb.unit_spike_times(str(path), unit), view.spike_times_s[unit])
    with pytest.warns(DeprecationWarning, match="0.5.13.*0.6.0.*jnwb_view"):
        assert pynwb_compat.read_nwb(path).identifier == "jaxfne-test"


def test_jnwb_view_migration_route_emits_no_deprecation_warning(written):
    expected_view, _, sig = written
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        migrated = to_jnwb(sig)
    dep_warnings = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert dep_warnings == []
    assert len(migrated.spike_times_s) == len(expected_view.spike_times_s)
    for got_t, exp_t in zip(migrated.spike_times_s, expected_view.spike_times_s):
        np.testing.assert_array_equal(got_t, exp_t)
    np.testing.assert_array_equal(migrated.V_m, expected_view.V_m)
    np.testing.assert_array_equal(migrated.lfp_proxy, expected_view.lfp_proxy)


def test_nwb_functions_stay_off_the_root_namespace():
    assert "write_nwb" not in jtfne.__all__ and not hasattr(jtfne, "write_nwb")
    assert "read_nwb" not in jtfne.__all__ and not hasattr(jtfne, "read_nwb")
