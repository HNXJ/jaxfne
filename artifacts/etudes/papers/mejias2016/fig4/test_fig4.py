"""The Fig. 4 circuit equals the authors' tables, and the scorer can fail."""

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "checks"))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import authors_port as AP  # noqa: E402
import mean_input as M  # noqa: E402
import run_fig4 as F  # noqa: E402


def _matrix(coupled):
    """Realized weights as an 8 x 8 (post, pre) matrix in the authors' unit order, V1 then V4."""
    import jaxfne as J
    from jaxfne import neuronal_tensor as nt
    from jaxfne._construct_rate import rate_edge_arrays

    model = J.construct(F.fig4_spec(F.currents("FF", "stim"), coupled),
                        nt.RuntimeConfiguration(seed=0, duration_ms=10.0, dt_ms=F.DT_MS, emitter="rate"))
    order = [(a, lay, t) for a in ("V1", "V4") for lay in ("L23", "L56") for t in ("E", "PV")]
    idx = [order.index((r["area"], r["layer"], r["cell_type"])) for r in model.neuron_table()]
    e = rate_edge_arrays(model)
    m = np.zeros((8, 8))
    for pre, post, w in zip(np.asarray(e["pre"]), np.asarray(e["post"]), np.asarray(e["weight"])):
        m[idx[int(post)], idx[int(pre)]] += float(w)
    return m


@pytest.mark.parametrize("coupled", (True, False))
def test_realized_weights_equal_the_authors_tables(coupled):
    want = np.zeros((8, 8))
    want[:4, :4] = want[4:, 4:] = AP.J
    if coupled:
        want[:4, 6] = AP.FB  # V4 L5/6 E onto V1
        want[4:, 0] = AP.FF  # V1 L2/3 E onto V4
    np.testing.assert_allclose(_matrix(coupled), want, atol=1e-6)


def test_currents_are_the_captions_values():
    assert F.currents("FF", "rest").tolist() == [[2, 4], [2, 4]]
    assert F.currents("FF", "stim").tolist() == [[17, 19], [2, 4]]
    assert F.currents("FB", "stim").tolist() == [[1, 1], [16, 16]]


def test_peak_power_finds_the_line_above_the_floor_frequency():
    t = np.arange(0, 10, F.DT_MS / 1000.0)
    x = 3.0 * np.sin(2 * np.pi * 10 * t) + np.sin(2 * np.pi * 45 * t)
    assert F.peak_power(x, 30.0)[1] == pytest.approx(45.0, abs=0.2)
    assert F.peak_power(x, 3.0)[1] == pytest.approx(10.0, abs=0.2)


@pytest.mark.parametrize("route", ("jaxfne", "authors"))
def test_the_stored_scores_follow_from_the_stored_trials(route):
    data = json.loads((HERE / "run" / f"trials_{route}.json").read_text())
    stored = json.loads((HERE / "run" / f"score_{route}.json").read_text())
    again = F.score(data)
    assert again["criteria"] == stored["criteria"] and again["lesson_test_holds"] is stored["lesson_test_holds"]
    for k, c in stored["contrasts"]["coupled"].items():
        assert again["contrasts"]["coupled"][k]["ratio"] == pytest.approx(c["ratio"], rel=1e-12)


def _planted(gamma_up, null_effect=False):
    rng = np.random.default_rng(1)
    data = {}
    for p in F.PROTOCOLS:
        for c in ("rest", "stim"):
            for k in ("coupled", "uncoupled"):
                rows = []
                for _ in range(30):
                    r = {u: [float(v), 40.0, 5.0] for u, v in zip(("00", "01", "10", "11"), rng.gamma(20, 0.05, 4))}
                    if c == "stim" and (k == "coupled" or null_effect):
                        if p == "FF":
                            r["10"][0] *= 3.0 if gamma_up else 1 / 3.0
                        else:
                            r["00"][0] /= 3.0
                            r["01"][0] *= 3.0
                    rows.append(r)
                data[f"{p}/{c}/{k}"] = rows
    return data


def test_the_scorer_passes_the_papers_pattern_and_refuses_its_opposite_and_an_uncoupled_effect():
    assert F.score(_planted(True))["lesson_test_holds"]
    wrong = F.score(_planted(False))
    assert not wrong["criteria"]["FF-GAMMA"] and not wrong["lesson_test_holds"]
    leak = F.score(_planted(True, null_effect=True))
    assert not leak["criteria"]["NULL"] and not leak["lesson_test_holds"]


def test_the_constant_input_is_the_mean_the_other_area_sends_and_reaches_every_unit():
    trials = json.loads((HERE / "run" / "trials_authors.json").read_text())
    extra = M.mean_input(trials, "FB")
    deep = np.mean([r["11"][2] for r in trials["FB/stim/coupled"]])
    np.testing.assert_allclose(extra[0], np.array([0.1, 0.5, 0.9, 0.5]) * deep)
    spec = M.constant_spec("FB", extra)
    assert all(r.source_area == r.target_area for r in spec.area_connections)
    got = [[t.drive for layer in area.layers for t in layer.neuron_types] for area in spec.areas]
    base = np.zeros((2, 4))
    base[:, [0, 2]] = F.currents("FB", "stim")
    np.testing.assert_allclose(got, base + extra)


def test_the_mean_input_scorer_fails_when_the_constant_input_does_nothing():
    trials = _planted(True)
    same = {p: trials[f"{p}/rest/coupled"] for p in F.PROTOCOLS}
    none = M.score(trials, same)["criteria"]
    assert not none["GAMMA-MEAN"] and not none["ALPHA-MEAN"] and none["GAMMA-SYNC"]
    all_mean = M.score(trials, {p: trials[f"{p}/stim/coupled"] for p in F.PROTOCOLS})["criteria"]
    assert not all_mean["GAMMA-SYNC"]


@pytest.mark.parametrize("route", ("jaxfne", "authors"))
def test_the_stored_mean_input_score_follows_from_the_stored_trials(route):
    stored = json.loads((HERE / "checks" / "run" / f"mean_input_{route}.json").read_text())
    trials = json.loads((HERE / "run" / f"trials_{route}.json").read_text())
    again = M.score(trials, stored["const_trials"])
    assert again["criteria"] == stored["criteria"]
    for k, c in stored["contrasts"].items():
        assert again["contrasts"][k]["share_of_constant_input"] == pytest.approx(c["share_of_constant_input"], rel=1e-12)
