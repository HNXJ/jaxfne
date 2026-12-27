"""The Fig. 3 circuit equals the authors' tables, and the coupling index and the scorer can fail."""

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import run_fig3 as G  # noqa: E402


@pytest.mark.parametrize("coupled", (True, False))
def test_realized_weights_and_drives_equal_the_authors_tables(coupled):
    import jaxfne as J
    from jaxfne import neuronal_tensor as nt
    from jaxfne._construct_rate import rate_edge_arrays

    spec = G.area_spec(10.0, coupled)
    assert [[t.drive for t in layer.neuron_types] for layer in spec.areas[0].layers] == [[6.0, 0.0], [10.0, 0.0]]
    model = J.construct(spec, nt.RuntimeConfiguration(seed=0, duration_ms=10.0, dt_ms=G.F.DT_MS, emitter="rate"))
    order = [(lay, t) for lay in ("L23", "L56") for t in ("E", "PV")]
    idx = [order.index((r["layer"], r["cell_type"])) for r in model.neuron_table()]
    e, m = rate_edge_arrays(model), np.zeros((4, 4))
    for pre, post, w in zip(np.asarray(e["pre"]), np.asarray(e["post"]), np.asarray(e["weight"])):
        m[idx[int(post)], idx[int(pre)]] += float(w)
    # fig3/parameters.m: J(3,1) = 1 (L2/3E to L5/6E), J(2,3) = 0.75 (L5/6E to L2/3I)
    want = np.array([[1.5, -3.25, 0, 0], [3.5, -2.5, 0.75 * coupled, 0], [1.0 * coupled, 0, 1.5, -3.25], [0, 0, 3.5, -2.5]])
    np.testing.assert_allclose(m, want, atol=1e-6)


def _pair(depth, seed=0):
    rng, t = np.random.default_rng(seed), np.arange(0, 35, G.F.DT_MS / 1000.0)
    phase = 2 * np.pi * 9.5 * t + np.cumsum(rng.normal(0, 0.02, t.size))
    deep = np.cos(phase) + 0.2 * rng.normal(size=t.size)
    sup = (1 + depth * np.cos(phase)) * np.cos(2 * np.pi * 42 * t) + 0.5 * rng.normal(size=t.size)
    return sup, deep


def test_the_coupling_index_sees_planted_coupling_and_its_phase_and_nothing_without_it():
    mi, null, phase = G.coupling(*_pair(0.5), seed=1)
    assert mi > 20 * null and abs(phase) < 0.2
    mi, null, _ = G.coupling(*_pair(0.0), seed=1)
    assert mi < 5 * null


def _planted(effect=True, leak=False, reverse=False):
    rng, data = np.random.default_rng(2), {}
    for cond in G.DEEP:
        for arm in ("coupled", "uncoupled"):
            strong = "low" if reverse else "high"
            on = (effect and arm == "coupled") or (leak and arm == "uncoupled")
            g, r, a = (0.4, 0.8, 2.0) if on and cond == strong else (1.0, 1.0, 1.0)
            data[f"{cond}/{arm}"] = [
                {"seed": k, "gamma": [g * rng.gamma(20, 0.05), 40.0], "alpha": [a * rng.gamma(20, 0.05), 9.0],
                 "rate": [r * rng.normal(5, 0.1), 5.0],
                 "pac": [1e-3 * (rng.gamma(20, 0.05) + 4 * on), 1e-3 * rng.gamma(20, 0.05), 3.0]} for k in range(30)]
    return data


def test_the_scorer_passes_the_papers_pattern_and_refuses_no_effect_and_a_leak():
    assert G.score(_planted())["lesson_test_holds"]
    none = G.score(_planted(effect=False))["criteria"]
    assert not any(none[k] for k in ("DEEP-GAMMA", "DEEP-RATE", "DEEP-ALPHA", "PAC")) and none["NULL"]
    wrong = G.score(_planted(reverse=True))["criteria"]
    assert not any(wrong[k] for k in ("DEEP-GAMMA", "DEEP-RATE", "DEEP-ALPHA"))
    leak = G.score(_planted(leak=True))
    assert not leak["criteria"]["NULL"] and not leak["lesson_test_holds"]


@pytest.mark.parametrize("folder", ("run", "run_followup"))
@pytest.mark.parametrize("route", ("jaxfne", "authors"))
def test_the_stored_scores_follow_from_the_stored_trials(route, folder):
    path = HERE / folder / f"trials_{route}.json"
    if not path.exists():
        pytest.skip("not run yet")
    stored = json.loads((HERE / folder / f"score_{route}.json").read_text())
    again = G.score(json.loads(path.read_text()))
    assert again["criteria"] == stored["criteria"]
    for k, c in stored["contrasts"]["coupled"].items():
        assert again["contrasts"]["coupled"][k]["ratio"] == pytest.approx(c["ratio"], rel=1e-12)
