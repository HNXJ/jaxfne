"""The live docs widgets (docs/_static/live) against jaxfne.

``models.js`` runs in headless Chromium; each reference number is computed by jaxfne in float64
during the test, so a change of the Python kernels fails here too. Jaxfne and Chromium are rarely
installed in one environment: the references are written by this process, read in the browser by
``tests/live_browser_runner.py`` under ``JAXFNE_BROWSER_PYTHON``, and compared back here.

Without a browser Python the browser tests skip with the reason; ``JAXFNE_REQUIRE_BROWSER=1`` turns
that skip into a failure. The static tests need no browser.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
LIVE = REPO / "docs" / "_static" / "live"
MODELS_JS = LIVE / "models.js"
RUNNER = REPO / "tests" / "live_browser_runner.py"

PAGES = {
    "neuron": "docs/guides/models/neuron_models.md",
    "jansen_rit": "docs/guides/models/coupled_systems.md",
    "dipole": "docs/guides/readout/meg_eeg_from_one_column.md",
}

PRESETS = {  # Izhikevich (2003) Fig. 2 parameter sets: a, b, c, d
    "RS": (0.02, 0.2, -65.0, 8.0),
    "IB": (0.02, 0.2, -55.0, 4.0),
    "CH": (0.02, 0.2, -50.0, 2.0),
    "FS": (0.1, 0.2, -65.0, 2.0),
    "LTS": (0.02, 0.25, -65.0, 2.0),
    "RZ": (0.1, 0.26, -65.0, 2.0),
}
CURRENTS = (0.0, 2.5, 6.0, 10.0, 14.0, 20.0, 35.0)
STEP_SIZES_MS = (0.1, 0.25, 0.5, 1.0)
DURATION_MS = 200.0

V_TOL_MV = 1e-9
REL_TOL = 1e-9
ABS_FLOOR = 1e-12  # of the largest magnitude in the array, for entries near zero

# Planted defects: (file text before, after). Each must change models.js and then fail its check.
MUTATIONS = {
    "izh_threshold_on_old_v": ("izh", "if (vn >= 30)", "if (v >= 30)"),
    "izh_reset_uses_old_u": ("izh", "u = un + d;", "u = u + d;"),
    "izh_coefficient": ("izh", "0.04 * v * v", "0.0401 * v * v"),
    "jr_coefficient": ("jr", "A * a * (p + C2 * se)", "A * a * (p + C1 * se)"),
    "eeg_coefficient": ("eeg", "2 * dv[k] / d3", "2.1 * dv[k] / d3"),
}

STATS: dict[str, float] = {}


# ---------------------------------------------------------------------------- static checks


def test_live_files_stay_small_and_offline():
    names = ("models.js", "live.js", "live.css")
    total = 0
    for name in names:
        path = LIVE / name
        assert path.is_file(), f"{path} is missing"
        text = path.read_text(encoding="utf-8")
        total += len(text.encode("utf-8"))
        stripped = text.replace("http://www.w3.org/2000/svg", "")
        assert "http://" not in stripped and "https://" not in stripped, f"{name} names a network address"
    assert total <= 36_000, f"live files are {total} bytes; the budget is about 35 KB"


def test_each_page_holds_its_widget_and_the_site_loads_the_files():
    for kind, page in PAGES.items():
        text = (REPO / page).read_text(encoding="utf-8")
        assert f'data-live="{kind}"' in text, f"{page} has no {kind} widget"
    mkdocs = (REPO / "mkdocs.yml").read_text(encoding="utf-8")
    for entry in ("_static/live/models.js", "_static/live/live.js", "_static/live/live.css"):
        assert entry in mkdocs, f"mkdocs.yml does not load {entry}"
    quickstart = (REPO / "docs/start/quickstart.md").read_text(encoding="utf-8")
    assert "guides/models/neuron_models.md" in quickstart, "the quickstart does not link the neuron page"


def test_unreachable_explorer_is_gone():
    assert not (REPO / "docs/assets/interactive/izhikevich_single_emitter_explorer.html").exists()


def test_mutations_are_live_edits_of_models_js():
    text = MODELS_JS.read_text(encoding="utf-8")
    for name, (_, old, new) in MUTATIONS.items():
        assert text.count(old) == 1, f"{name}: {old!r} must occur once in models.js"
        assert new != old


# ---------------------------------------------------------------------------- references


def _izh_reference():
    """Single-neuron runs of ``simulate_eig_izhikevich``: one population per dt, no coupling."""
    import jax
    import jax.numpy as jnp

    from jaxfne.emitters import IzhikevichParams, simulate_eig_izhikevich

    rng = np.random.default_rng(20261224)
    cases = []
    for dt in STEP_SIZES_MS:
        rows = [(a, b, c, d, i, name) for name, (a, b, c, d) in PRESETS.items() for i in CURRENTS]
        for _ in range(12):
            rows.append((rng.uniform(0.01, 0.12), rng.uniform(0.1, 0.3), rng.uniform(-70, -45),
                         rng.uniform(0, 10), rng.uniform(0, 40), "random"))
        steps = int(round(DURATION_MS / dt))
        a, b, c, d, drive = (np.array([r[k] for r in rows], dtype=np.float64) for k in range(5))
        n = len(rows)
        params = IzhikevichParams(
            a=jnp.asarray(a), b=jnp.asarray(b), c=jnp.asarray(c), d=jnp.asarray(d),
            drive=jnp.asarray(drive), sign=jnp.ones(n), W=jnp.zeros((n, n)),
            v0=jnp.full((n,), -65.0), u0=jnp.asarray(b) * jnp.asarray(-65.0),
            source_scale=jnp.asarray(1.0), labels=tuple("E" for _ in range(n)),
        )
        volt, spk, _ = simulate_eig_izhikevich(
            params, steps, dt, jax.random.PRNGKey(0), dtype="float64", noise_scale=0.0
        )
        volt, spk = np.asarray(volt), np.asarray(spk)
        assert volt.dtype == np.float64
        for j, row in enumerate(rows):
            case = {"a": float(row[0]), "b": float(row[1]), "c": float(row[2]), "d": float(row[3]),
                    "I": float(row[4]), "dt": dt, "steps": steps}
            cases.append({
                "input": case, "v": volt[:, j], "spikes": np.flatnonzero(spk[:, j] > 0.5), "name": row[5],
                "floor": _rounding_floor_mv(case),
            })
    return cases


def _rounding_floor_mv(case, seeds=4):
    """How far v moves when every Euler update is perturbed by one unit in the last place.

    A spike upstroke grows an error by orders of magnitude, so near some presets (RZ at I = 6, FS at
    dt = 0.1) two correct float64 implementations differ by far more than 1e-9 mV in a few samples
    (the jaxfne run differs from a plain Python loop of the same formulas as much as that loop moves
    under this perturbation). The floor is the largest change over ``seeds`` perturbed runs; ``inf``
    when a perturbation moves a spike step.
    """
    import random

    def run(rng):
        v, u = -65.0, case["b"] * -65.0
        out, spikes = [], []
        for i in range(case["steps"]):
            dv = 0.04 * v * v + 5.0 * v + 140.0 - u + case["I"]
            du = case["a"] * (case["b"] * v - u)
            vn, un = v + case["dt"] * dv, u + case["dt"] * du
            if rng is not None:
                vn *= 1.0 + 2.0**-52 * rng.uniform(-1, 1)
                un *= 1.0 + 2.0**-52 * rng.uniform(-1, 1)
            if vn >= 30:
                spikes.append(i)
                v, u = case["c"], un + case["d"]
            else:
                v, u = vn, un
            out.append(v)
        return np.array(out), spikes

    base, base_spikes = run(None)
    floor = 0.0
    for seed in range(seeds):
        noisy, spikes = run(random.Random(seed))
        if spikes != base_spikes:
            return float("inf")
        floor = max(floor, float(np.max(np.abs(noisy - base))))
    return floor


JR_SETS = [  # C, A (mV), B (mV), p (pulses/s)
    (135.0, 3.25, 22.0, 220.0), (68.0, 3.25, 22.0, 220.0), (270.0, 3.25, 22.0, 150.0),
    (135.0, 5.5, 22.0, 120.0), (135.0, 3.25, 40.0, 300.0), (135.0, 3.25, 22.0, 50.0),
]


def _jr_params(c, a_gain, b_gain):
    return {"A": a_gain, "B": b_gain, "a": 100.0, "b": 50.0, "C1": c, "C2": 0.8 * c,
            "C3": 0.25 * c, "C4": 0.25 * c, "e0": 2.5, "v0": 6.0, "r": 0.56}


def _jr_reference():
    from jaxfne.emitters_jansen_rit import simulate_jansen_rit

    dt, n = 0.001, 2000
    t = np.arange(n) * dt
    cases = []
    for c, a_gain, b_gain, p in JR_SETS:
        drive = p + 0.1 * p * np.sin(2 * np.pi * 7.0 * t)  # deterministic, so both sides see the same input
        params = _jr_params(c, a_gain, b_gain)
        out = simulate_jansen_rit(**params, dt=dt, n_steps=n, drive=drive)
        cases.append({"params": params, "dt": dt, "n": n, "drive": drive, "y": out["y"], "eeg": out["eeg"]})
    return cases


def _eeg_reference():
    import jax.numpy as jnp

    from jaxfne.fields.head import eeg_sphere_leadfield, sphere_sensor_cap

    rng = np.random.default_rng(1224)
    cases = []
    for k in range(60):
        radius = rng.uniform(0.07, 0.11)
        if k % 2:
            elec = np.asarray(sphere_sensor_cap(int(rng.integers(16, 80)), radius)[0])
        else:
            raw = rng.normal(size=(int(rng.integers(8, 60)), 3))
            elec = radius * raw / np.linalg.norm(raw, axis=1, keepdims=True)
        m = int(rng.integers(1, 4))
        raw = rng.normal(size=(m, 3))
        pos = raw / np.linalg.norm(raw, axis=1, keepdims=True) * radius * rng.uniform(0.0, 0.95, (m, 1))
        ori = rng.normal(size=(m, 3)) * 1e-9
        sigma = float(rng.uniform(0.1, 0.5))
        avg = bool(k % 3 != 0)
        lead = eeg_sphere_leadfield(
            jnp.asarray(elec), jnp.asarray(pos), jnp.asarray(ori),
            conductivity_s_per_m=sigma, average_reference=avg,
        )
        cases.append({"electrodes": elec, "pos": pos, "ori": ori, "sigma": sigma, "avg": avg,
                      "v": np.asarray(lead).sum(axis=1)})
    return cases


def _plain(obj):
    """JSON text of the case inputs, numpy arrays as lists."""
    return json.loads(json.dumps(obj, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)))


# ---------------------------------------------------------------------------- browser run


def _missing(reason):
    if os.environ.get("JAXFNE_REQUIRE_BROWSER") == "1":
        pytest.fail("JAXFNE_REQUIRE_BROWSER=1 and no browser is available: " + reason)
    pytest.skip(reason)


def _browser_python():
    named = os.environ.get("JAXFNE_BROWSER_PYTHON")
    if named:
        if not Path(named).is_file():
            _missing(f"JAXFNE_BROWSER_PYTHON={named} is not a file")
        return named
    if importlib.util.find_spec("playwright") is not None:
        return sys.executable
    _missing("Playwright is not importable here and JAXFNE_BROWSER_PYTHON is not set; point it at a Python "
             "that has Playwright and Chromium, for example the jnwb environment")


PAGE = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<link rel="stylesheet" href="{css}"></head><body data-md-color-scheme="default">
<main style="max-width:48rem;margin:0 auto;padding:0.5rem">
<div data-live="neuron">The neuron model needs JavaScript.</div>
<div data-live="jansen_rit">The column model needs JavaScript.</div>
<div data-live="dipole">The dipole model needs JavaScript.</div></main>
<script src="{models}"></script><script src="{live}"></script></body></html>"""


def _run_browser(tmp, spec):
    """Run the browser side on ``spec``; returns its output, or skips/fails when there is no browser."""
    python = _browser_python()
    (tmp / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    out_path = tmp / "out.json"
    done = subprocess.run([python, str(RUNNER), str(tmp / "spec.json"), str(out_path)],
                          capture_output=True, text=True, timeout=900)
    out = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    if done.returncode == 3 and "missing" in out:
        _missing(out["missing"])
    assert done.returncode == 0, f"browser runner failed:\n{done.stdout}\n{done.stderr}"
    return out


@pytest.fixture(scope="module")
def browser_run(tmp_path_factory):
    import jax

    _browser_python()  # skip before the slow reference runs when there is no browser
    tmp = tmp_path_factory.mktemp("live_models")
    with jax.enable_x64():
        izh, jr, eeg = _izh_reference(), _jr_reference(), _eeg_reference()
        from jaxfne.fields.head import sphere_sensor_cap

        cap = np.asarray(sphere_sensor_cap(64, 0.09)[0])
    assert cap.dtype == np.float64

    source = MODELS_JS.read_text(encoding="utf-8")
    variants = {"base": str(MODELS_JS)}
    for name, (_, old, new) in MUTATIONS.items():
        mutated = tmp / f"{name}.js"
        mutated.write_text(source.replace(old, new), encoding="utf-8")
        variants[name] = str(mutated)
    spec = {
        "variants": variants,
        "cases": _plain({
            "izh": [c["input"] for c in izh],
            "jr": [{k: c[k] for k in ("params", "dt", "n", "drive")} for c in jr],
            "eeg": [{k: c[k] for k in ("electrodes", "pos", "ori", "sigma", "avg")} for c in eeg],
            "cap": {"n": 64, "radius": 0.09, "maxPolarDeg": 98.6},
        }),
    }
    return {"out": _run_browser(tmp, spec), "izh": izh, "jr": jr, "eeg": eeg, "cap": cap}


@pytest.fixture(scope="module")
def ui_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("live_ui")
    page = tmp / "page.html"
    page.write_text(PAGE.format(css=(LIVE / "live.css").as_uri(), models=MODELS_JS.as_uri(),
                                live=(LIVE / "live.js").as_uri()), encoding="utf-8")
    return _run_browser(tmp, {"variants": {}, "cases": {}, "ui": page.as_uri()})["ui"]


# ---------------------------------------------------------------------------- comparisons


def _izh_error(run, got):
    """Spike-step mismatches and v errors. A case is within tolerance when |dv| <= max(1e-9, 10 floor),
    where the rounding floor (``_rounding_floor_mv``) is nonzero only where one-ulp noise moves v.

    Returns a dict: wrong_spikes, violations (cases over tolerance), strict (cases with a floor under
    1e-10 mV, so the tolerance is 1e-9), strict_worst (their largest |dv|), amplified (the other
    cases) and amplified_worst (their largest |dv| over the floor).
    """
    out = {"wrong_spikes": 0, "violations": 0, "strict": 0, "strict_worst": 0.0,
           "amplified": 0, "amplified_worst": 0.0}
    for ref, res in zip(run["izh"], got):
        if list(res["spikes"]) != [int(s) for s in ref["spikes"]]:
            out["wrong_spikes"] += 1
        v = np.asarray(res["v"], dtype=np.float64)
        err = float(np.max(np.abs(v - ref["v"]))) if v.shape == ref["v"].shape else np.inf
        if not err <= max(V_TOL_MV, 10 * ref["floor"]):
            out["violations"] += 1
        if 10 * ref["floor"] <= V_TOL_MV:
            out["strict"] += 1
            out["strict_worst"] = max(out["strict_worst"], err)
        else:
            out["amplified"] += 1
            out["amplified_worst"] = max(out["amplified_worst"], err / ref["floor"])
    return out


def _scaled_error(got, ref):
    """Largest |got - ref| over rtol*|ref| + floor, with the floor ABS_FLOOR of the array's peak."""
    got, ref = np.asarray(got, dtype=np.float64), np.asarray(ref, dtype=np.float64)
    if got.shape != ref.shape or not np.all(np.isfinite(got)):
        return np.inf, np.inf
    peak = max(float(np.max(np.abs(ref))), 1e-300)
    allowed = REL_TOL * np.abs(ref) + ABS_FLOOR * peak
    return float(np.max(np.abs(got - ref) / allowed)), float(np.max(np.abs(got - ref)) / peak)


def _jr_error(run, got):
    worst_ratio, worst_rel = 0.0, 0.0
    for ref, res in zip(run["jr"], got):
        y = np.asarray(res["y"], dtype=np.float64)
        for col in range(6):
            ratio, rel = _scaled_error(y[:, col] if y.ndim == 2 else y, ref["y"][:, col])
            worst_ratio, worst_rel = max(worst_ratio, ratio), max(worst_rel, rel)
        ratio, rel = _scaled_error(res["eeg"], ref["eeg"])
        worst_ratio, worst_rel = max(worst_ratio, ratio), max(worst_rel, rel)
    return worst_ratio, worst_rel


def _eeg_error(run, got):
    worst_ratio, worst_rel = 0.0, 0.0
    for ref, res in zip(run["eeg"], got):
        ratio, rel = _scaled_error(res, ref["v"])
        worst_ratio, worst_rel = max(worst_ratio, ratio), max(worst_rel, rel)
    return worst_ratio, worst_rel


def _variant(run, name):
    entry = run["out"]["variants"][name]
    assert entry["errors"] == [], f"{name}: page errors {entry['errors']}"
    return entry["result"]


def test_izhikevich_matches_jaxfne_float64(browser_run):
    got = _variant(browser_run, "base")["izh"]
    err = _izh_error(browser_run, got)
    n_spikes = sum(len(c["spikes"]) for c in browser_run["izh"])
    STATS["izhikevich"] = (
        f"{len(got)} cases, {n_spikes} spikes, {err['wrong_spikes']} cases with different spike steps; "
        f"{err['strict']} cases with largest |dv| {err['strict_worst']:.3e} mV (limit 1e-9); "
        f"{err['amplified']} cases where rounding noise alone moves v by over 1e-10 mV, "
        f"largest |dv| {err['amplified_worst']:.3g} of that noise (limit 10)")
    print("\nLIVE izhikevich:", STATS["izhikevich"])
    assert n_spikes > 1000, "the grid must contain spikes for the spike-step check to mean anything"
    assert any(c["name"] == "RS" and len(c["spikes"]) == 0 for c in browser_run["izh"]), "grid needs a silent case"
    assert err["strict"] >= 150, "most of the grid must be held to 1e-9 mV"
    assert err["wrong_spikes"] == 0
    assert err["violations"] == 0
    assert err["strict_worst"] <= V_TOL_MV


def test_jansen_rit_matches_jaxfne_float64(browser_run):
    got = _variant(browser_run, "base")["jr"]
    ratio, rel = _jr_error(browser_run, got)
    peak = max(float(np.max(np.abs(c["y"]))) for c in browser_run["jr"])
    STATS["jansen_rit"] = (f"{len(got)} runs x 2000 steps x 6 states, largest error {rel:.3e} of the state peak, "
                           f"{ratio:.3e} of the allowed (rel 1e-9 + 1e-12 of peak); peak state {peak:.3g}")
    print("\nLIVE jansen-rit:", STATS["jansen_rit"])
    assert peak > 1.0, "the runs must swing, or the comparison is trivial"
    assert ratio <= 1.0


def test_dipole_potential_matches_jaxfne_float64(browser_run):
    got = _variant(browser_run, "base")["eeg"]
    ratio, rel = _eeg_error(browser_run, got)
    STATS["dipole"] = (f"{len(got)} cases (average reference on {sum(c['avg'] for c in browser_run['eeg'])}, "
                       f"off {sum(not c['avg'] for c in browser_run['eeg'])}), largest error {rel:.3e} of the "
                       f"case peak, {ratio:.3e} of the allowed (rel 1e-9 + 1e-12 of peak)")
    print("\nLIVE dipole:", STATS["dipole"])
    assert ratio <= 1.0


def test_electrode_cap_matches_sphere_sensor_cap(browser_run):
    got = np.asarray(_variant(browser_run, "base")["cap"], dtype=np.float64)
    assert got.shape == browser_run["cap"].shape
    assert np.max(np.abs(got - browser_run["cap"])) <= 1e-12


@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_planted_defect_fails(browser_run, name):
    family = MUTATIONS[name][0]
    got = _variant(browser_run, name)
    if family == "izh":
        err = _izh_error(browser_run, got["izh"])
        failed = err["wrong_spikes"] > 0 or err["violations"] > 0
        seen = f"{err['wrong_spikes']} cases with other spike steps, {err['violations']} cases over tolerance"
    elif family == "jr":
        ratio, _ = _jr_error(browser_run, got["jr"])
        failed, seen = ratio > 1.0, f"{ratio:.3e} of the allowed error"
    else:
        ratio, _ = _eeg_error(browser_run, got["eeg"])
        failed, seen = ratio > 1.0, f"{ratio:.3e} of the allowed error"
    print(f"\nLIVE planted defect {name}: {seen}")
    assert failed, f"planted defect {name} passed the comparison"


# ---------------------------------------------------------------------------- the widgets


def test_every_control_changes_the_plot_and_the_page_is_plain(ui_run):
    ui = ui_run
    assert ui["errors"] == [] and ui["console"] == [], (ui["errors"], ui["console"])
    assert ui["requests"] and all(url.startswith("file:") for url in ui["requests"]), ui["requests"]
    counts = {"neuron": 5, "jansen_rit": 4, "dipole": 3}
    for key in ("1280_light", "1280_dark", "390_light", "390_dark"):
        widgets = {w["kind"]: w for w in ui[key]["widgets"]}
        assert set(widgets) == set(counts), key
        assert ui[key]["scroll_width"] <= int(key.split("_")[0]), f"{key}: the page scrolls sideways"
        for kind, want in counts.items():
            w = widgets[kind]
            assert w["steady"], f"{key} {kind}: the plot changes without input"
            assert len(w["controls"]) == want, (key, kind, [c["label"] for c in w["controls"]])
            for control in w["controls"]:
                assert control["changed"], f"{key} {kind}: {control['label']} does not change the plot"
                assert control["restored"], f"{key} {kind}: {control['label']} does not restore the plot"
                if control["type"] == "range":
                    assert control["shown"], f"{key} {kind}: {control['label']} shows no value"
            assert "not replication evidence" in (w["note"] or ""), (key, kind, w["note"])
            assert w["width"] <= int(key.split("_")[0]), f"{key} {kind} is wider than the screen"
    neuron_text = " ".join(next(w for w in ui["1280_light"]["widgets"] if w["kind"] == "neuron")["labels"])
    assert "mV" in neuron_text and "ms" in neuron_text and "Hz" in neuron_text, neuron_text
    assert "uncalibrated" in next(w for w in ui["1280_light"]["widgets"] if w["kind"] == "neuron")["note"]


def test_theme_keyboard_and_reduced_motion(ui_run):
    ui = ui_run
    light = [w["stroke"] for w in ui["1280_light"]["widgets"]]
    dark = [w["stroke"] for w in ui["1280_dark"]["widgets"]]
    assert all(a and b and a != b for a, b in zip(light, dark)), (light, dark)
    assert ui["keyboard"]["before"] != ui["keyboard"]["after"], "ArrowRight does not move a slider"
    assert ui["transition"] in ("0s", "0s, 0s"), ui["transition"]
