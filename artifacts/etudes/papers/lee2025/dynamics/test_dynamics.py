"""Tests of the full-size Lee et al. (2025) runs that need neither the authors' data nor a long run."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
sys.path.insert(0, str(HERE))

import cocopc_port as port  # noqa: E402
import jaxfne_route as route  # noqa: E402
import run_dynamics as run  # noqa: E402


def _small():
    rng = np.random.default_rng(3)
    W = rng.uniform(size=(5, 8)) * (rng.uniform(size=(5, 8)) < 0.6)
    return W, [rng.uniform(size=(2, 8)), rng.uniform(size=(2, 8))]


def _gap(dt_ms, **kw):
    W, seq = _small()
    kw = {**kw, "dt_ms": dt_ms, "isi_steps": round(10 / dt_ms), "stim_steps": round(60 / dt_ms)}
    a, b = port.simulate(W, seq, **kw), route.simulate(W, seq, **kw)
    return max(float(np.abs(a[k] - b[k]).max()) for k in ("rep", "ppe", "npe", "pred"))


@pytest.mark.parametrize("kw", [{}, {"silence": "pv"}, {"silence": "sst"}, {"silence": "vip"},
                                {"held": np.full((2, 8), 0.4)}, {"held": np.full((2, 8), 0.4), "silence": "sst"}])
def test_routes_converge_as_the_step_shrinks(kw):
    coarse, fine = _gap(0.5, **kw), _gap(0.125, **kw)
    assert fine < 0.35 * coarse


@pytest.mark.parametrize("drop", range(len(route.WITHIN)))
def test_every_fixed_connection_matters(monkeypatch, drop):
    """The routes stop converging when any one fixed connection is missing from one of them."""
    monkeypatch.setattr(route, "WITHIN", route.WITHIN[:drop] + route.WITHIN[drop + 1:])
    assert _gap(0.125) > 0.6 * _gap(0.5) > 0


def _cell(hz=6.2, height=0.5, swing=(0.10, 0.05), late=0.03, before=0.03, sd=0.02, peak=0.3):
    return {"side_peak": [hz, height], "swing": list(swing), "late_mean": late, "before_late_mean": before,
            "late_sd_detrended": sd, "peak": peak}


def _row(k, n=10):
    def cond(mse, **kw):
        return {"mse": mse, **{c: _cell(**kw) for c in run.CELLS}}

    peaks = dict.fromkeys(run.CELLS, 0.10)
    return {"standard_image": k, "deviant_image": (k + 1) % n, "control": cond(0.005),
            "pv": cond(0.013, late=20.0, before=18.0, sd=0.01, hz=0.0, height=0.0), "sst": cond(0.07, swing=(0.5, 0.5)),
            "vip": cond(0.22, late=1e-5), "held": cond(0.0, hz=0.0, height=0.0), "shuffled": cond(0.02),
            "standard": {p: dict(peaks) for p in "12345"},
            "deviant": {"2": dict.fromkeys(run.CELLS, 0.14), "4": dict.fromkeys(run.CELLS, 0.12), "6": dict.fromkeys(run.CELLS, 0.11)}}


PLANTED = {
    "RECON": lambda r: r["shuffled"].update(mse=0.004), "OSC": lambda r: r["control"]["rep"].update(side_peak=[10.0, 0.5]),
    "LOOP": lambda r: r["held"]["npe"].update(side_peak=[6.0, 0.5]), "PV-RAMP": lambda r: r["pv"]["ppe"].update(late_mean=17.0),
    "PV-RHYTHM": lambda r: r["pv"]["npe"].update(late_sd_detrended=0.03),
    "SST-PERSIST": lambda r: r["sst"]["ppe"].update(swing=[0.5, 0.4]), "VIP-SHUT": lambda r: r["vip"]["ppe"].update(late_mean=0.01),
    "ORDER": lambda r: r["sst"].update(mse=0.3), "PV-COST": lambda r: r["pv"].update(mse=0.004),
    "ODDBALL": lambda r: r["deviant"]["4"].update(npe=0.09), "EARLY": lambda r: r["deviant"]["6"].update(npe=0.15),
}


def test_the_scorer_passes_the_papers_pattern():
    got = run.score([_row(k) for k in range(10)])
    assert set(got["criteria"]) == set(PLANTED) and all(got["criteria"].values()) and all(got["lesson_tests"].values())


@pytest.mark.parametrize("name", PLANTED)
def test_each_criterion_fails_alone_when_two_of_ten_images_break_it(name):
    rows = [_row(k) for k in range(10)]
    PLANTED[name](rows[3])
    assert all(run.score(rows)["criteria"].values())
    PLANTED[name](rows[7])
    assert [k for k, v in run.score(rows)["criteria"].items() if not v] == [name]


def test_a_collapsed_network_does_not_pass_the_loop_control():
    rows = [_row(k) for k in range(10)]
    for r in rows:
        for c in run.PE:
            r["held"][c]["late_mean"] = 0.0
    assert not run.score(rows)["criteria"]["LOOP"]


def test_features_read_a_planted_damped_rhythm():
    t = np.arange(2000) / 1000.0
    x = 0.5 + 0.3 * np.exp(-1.5 * t) * np.cos(2 * np.pi * 6.0 * t)
    f = run.features({**dict.fromkeys(run.CELLS, x), "pred": np.zeros(4)}, np.full(4, 0.1))
    assert f["mse"] == pytest.approx(0.01)
    assert f["ppe"]["side_peak"][0] == pytest.approx(6.0, abs=0.3) and f["ppe"]["swing"][1] < 0.5 * f["ppe"]["swing"][0]
    assert run.side_peak(np.ones(2000)) == [0.0, 0.0]


def test_images_are_one_per_class_and_never_from_the_pilot():
    labels = np.repeat(np.arange(10), 6)
    got = run.pick_images(labels)
    assert [int(labels[k]) for k in got] == list(range(10)) and min(got) >= run.PILOT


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


@pytest.mark.parametrize("name", ("authors", "jaxfne"))
def test_stored_scores_follow_from_the_stored_rows(name):
    stored = json.loads((HERE / "run" / f"score_{name}.json").read_text(encoding="utf-8"))
    assert stored["images"] == [r["standard_image"] for r in stored["rows"]] and stored["n_images"] == 10
    for key, value in run.score(stored["rows"]).items():
        assert stored[key] == value, key
