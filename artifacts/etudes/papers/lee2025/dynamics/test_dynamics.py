"""Tests of the full-size Lee et al. (2025) runs that need neither the authors' data nor a long run."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
sys.path.insert(0, str(HERE))

import cocopc_port as port  # noqa: E402
import jaxfne_route as route  # noqa: E402


def _small():
    rng = np.random.default_rng(3)
    W = rng.uniform(size=(5, 8)) * (rng.uniform(size=(5, 8)) < 0.6)
    return W, [rng.uniform(size=(2, 8)), rng.uniform(size=(2, 8))]


def _gap(dt_ms, **kw):
    W, seq = _small()
    kw = {**kw, "dt_ms": dt_ms, "isi_steps": round(10 / dt_ms), "stim_steps": round(60 / dt_ms)}
    a, b = port.simulate(W, seq, **kw), route.simulate(W, seq, **kw)
    return max(float(np.abs(a[k] - b[k]).max()) for k in ("rep", "ppe", "npe", "pred"))


@pytest.mark.parametrize("kw", [{}, {"silence": "pv"}, {"silence": "sst"}, {"silence": "vip"}, {"feedback": 0.0}])
def test_routes_converge_as_the_step_shrinks(kw):
    coarse, fine = _gap(0.5, **kw), _gap(0.125, **kw)
    assert fine < 0.35 * coarse


@pytest.mark.parametrize("drop", range(len(route.WITHIN)))
def test_every_fixed_connection_matters(monkeypatch, drop):
    """The routes stop converging when any one fixed connection is missing from one of them."""
    monkeypatch.setattr(route, "WITHIN", route.WITHIN[:drop] + route.WITHIN[drop + 1:])
    assert _gap(0.125) > 0.6 * _gap(0.5) > 0


@pytest.mark.parametrize("sim", (port, route))
def test_a_run_continues_exactly_from_its_state(sim):
    W, seq = _small()
    kw = {"isi_steps": 5, "stim_steps": 40}
    whole = sim.simulate(W, seq, **kw)
    first = sim.simulate(W, seq[:1], **kw)
    second = sim.simulate(W, seq[1:], state=first["state"], **kw)
    np.testing.assert_array_equal(np.concatenate([first["ppe"], second["ppe"]]), whole["ppe"])
    np.testing.assert_array_equal(second["pred"], whole["pred"])


def test_foreign_objects_and_wrong_files_are_refused(tmp_path):
    (tmp_path / "weights.pkl").write_bytes(b"not the file")
    with pytest.raises(ValueError, match="SHA-256"):
        port.load_authors_data(tmp_path)
    import io
    import pickle

    with pytest.raises(pickle.UnpicklingError, match="refused"):
        port._ArraysOnly(io.BytesIO(pickle.dumps(Path))).load()
