"""
Test suite for v0.3.3 Two-Neuron E/I Multimodal Tutorial.

26 tests organized across 5 groups:
  Group 0: Existing 7 tests (tutorial import, run, manifest, JSON, figures, claims, metrics, network)
  Group A: Dynamic coupling function tests (5 new tests)
  Group B: Tutorial output validation tests (6 new tests)
  Group C: Claim gate immutability tests (3 new tests)
  Group D: Asset integrity tests (3 new tests)
  Group E: 8-figure completeness tests (2 new tests)
"""

import json
import os
import pathlib
import subprocess
import sys

import pytest
import numpy as np

try:
    import matplotlib

    matplotlib.use("Agg")  # headless backend; never depend on the box Tk install
except ImportError:
    matplotlib = None  # noqa: F401 — tests skip via importorskip below


# ============================================================================
# Module-scoped producer: run the tutorial once into a temp dir so reader
# tests never depend on repo-tree outputs (a fresh clone would skip; a reused
# tree would read stale files from some earlier run).
# ============================================================================

@pytest.fixture(scope="module")
def v033_produced(tmp_path_factory):
    """Run the v0.3.3 tutorial producer once; yield its temp dirs and result."""
    # Skip the reader set if matplotlib is not available (optional [viz] extra).
    pytest.importorskip("matplotlib")

    workdir = tmp_path_factory.mktemp("v033_two_neuron_ei")
    out_dir = workdir / "outputs" / "v030_03_two_neuron_ei_multimodal"
    static_dir = workdir / "static_figs"

    examples_path = str(pathlib.Path(__file__).parent.parent / "examples")
    sys.path.insert(0, examples_path)
    try:
        import v033_two_neuron_ei_multimodal as tutorial
    finally:
        sys.path.remove(examples_path)

    # Point the producer at the temp dir explicitly: OUT/STATIC_FIGS resolve
    # at import time, so the env var alone would not redirect an
    # already-imported module. Same env var as the per-test runs below.
    prev_out, prev_static = tutorial.OUT, tutorial.STATIC_FIGS
    prev_env = os.environ.get("JAXFNE_TUTORIAL_STATIC_DIR")
    os.environ["JAXFNE_TUTORIAL_STATIC_DIR"] = str(static_dir)
    tutorial.OUT = out_dir
    tutorial.STATIC_FIGS = static_dir
    try:
        result = tutorial.main()
    finally:
        tutorial.OUT = prev_out
        tutorial.STATIC_FIGS = prev_static
        if prev_env is None:
            os.environ.pop("JAXFNE_TUTORIAL_STATIC_DIR", None)
        else:
            os.environ["JAXFNE_TUTORIAL_STATIC_DIR"] = prev_env

    assert out_dir.is_dir(), f"producer did not create {out_dir}"
    return {
        "workdir": workdir,
        "out_dir": out_dir,
        "static_dir": static_dir,
        "result": result,
    }


# ============================================================================
# Group 0: Existing tests (7 tests, preserved)
# ============================================================================

def test_v033_tutorial_import(tmp_path, monkeypatch):
    """Test that the v0.3.3 tutorial script can be imported."""
    # Module-level STATIC_FIGS resolves at import time; keep the resolution
    # away from the tracked documentation tree even on the bare-import path.
    monkeypatch.setenv("JAXFNE_TUTORIAL_STATIC_DIR", str(tmp_path / "static_figs"))
    examples_path = pathlib.Path(__file__).parent.parent / "examples"
    sys.path.insert(0, str(examples_path))
    try:
        import v033_two_neuron_ei_multimodal  # noqa: F401
    finally:
        sys.path.pop(0)


def test_v033_tutorial_runs(tmp_path, monkeypatch):
    """Test that the v0.3.3 tutorial runs without exceptions."""
    # Skip if matplotlib is not available (optional for [viz] extra)
    pytest.importorskip("matplotlib")

    # Regenerated figures must not mutate the tracked documentation tree;
    # route them to a temp directory for the duration of the run.
    monkeypatch.setenv("JAXFNE_TUTORIAL_STATIC_DIR", str(tmp_path / "static_figs"))
    # The producer writes to a relative OUT dir; run it under tmp_path so this
    # test leaves nothing behind in the repo tree.
    monkeypatch.chdir(tmp_path)

    examples_path = pathlib.Path(__file__).parent.parent / "examples"
    sys.path.insert(0, str(examples_path))
    try:
        from v033_two_neuron_ei_multimodal import main

        result = main()

        assert isinstance(result, dict)
        assert "atlas_manifest" in result
        assert "manifest_path" in result
        assert "e_firing_rate_hz" in result
        assert "i_firing_rate_hz" in result
        assert "e_firing_rate_gate_pass" in result
        assert "i_firing_rate_gate_pass" in result
        assert "figures" in result

    finally:
        sys.path.pop(0)


def test_v033_manifest_json_valid(tmp_path, monkeypatch):
    """Test that the generated manifest.json is valid and complete."""
    # The producer writes to a relative OUT dir; run it under tmp_path so this
    # test produces what it reads instead of skipping on a clean checkout.
    pytest.importorskip("matplotlib")
    monkeypatch.setenv("JAXFNE_TUTORIAL_STATIC_DIR", str(tmp_path / "static_figs"))
    monkeypatch.chdir(tmp_path)
    examples_path = pathlib.Path(__file__).parent.parent / "examples"
    sys.path.insert(0, str(examples_path))
    try:
        from v033_two_neuron_ei_multimodal import main

        result = main()
    finally:
        sys.path.pop(0)
    manifest_path = tmp_path / result["manifest_path"]

    with open(manifest_path) as f:
        manifest = json.load(f)

    required_keys = [
        "run_id",
        "tutorial_id",
        "jaxfne_version",
        "schema_version",
        "basis",
        "probe_report",
        "validation_report",
        "conservation_proxy_diagnostics",
    ]
    for key in required_keys:
        assert key in manifest, f"Missing required key: {key}"

    basis = manifest["basis"]
    # Support both legacy key names and updated v0.3.22+ schema key names
    assert basis.get("model_status", basis.get("claim_level")) == "computational_scaffold"
    assert basis.get("field_model_status", basis.get("field_claim_level")) == "proxy_readout"
    assert basis.get("amplitude_status", basis.get("physical_amplitude_calibrated")) is False
    assert basis["field_solver_status"] == "linear_solver"

    probe_keys = set(manifest["probe_report"].keys())
    required_probes = {"spikes", "V_m", "source", "lfp_proxy", "csd_proxy", "eeg_proxy", "meg_proxy", "emm_proxy"}
    assert probe_keys == required_probes, f"Probe keys mismatch: {probe_keys} vs {required_probes}"

    val_report = manifest["validation_report"]
    assert "e_firing_rate_gate_2_25_hz" in val_report
    assert "i_firing_rate_gate_2_25_hz" in val_report
    assert "e_voltage_finite" in val_report
    assert "i_voltage_finite" in val_report
    assert "status" in val_report


def test_v033_json_files_allow_nan_false(v033_produced):
    """Test that all JSON files are strict (no NaN/Inf)."""
    out_dir = v033_produced["out_dir"]
    json_files = [
        out_dir / "manifest.json",
        out_dir / "probe_report.json",
        out_dir / "validation_report.json",
        out_dir / "metrics.json",
        out_dir / "asset_hashes.json",
    ]

    for fpath in json_files:
        assert fpath.exists(), f"Producer fixture did not generate {fpath.name}"

        with open(fpath) as f:
            data = json.load(f)

        strict_json = json.dumps(data, allow_nan=False)
        assert isinstance(strict_json, str)


def test_v033_figures_exist(v033_produced):
    """Test that expected figure files exist."""
    figures_dir = v033_produced["static_dir"]

    required_figures = [
        "v0303_two_neuron_ei_voltage.png",
        "v0303_two_neuron_ei_raster.png",
    ]

    for fig_name in required_figures:
        fig_path = figures_dir / fig_name
        assert fig_path.exists(), f"Producer fixture did not generate {fig_name}"

        assert fig_path.stat().st_size > 0, f"Figure {fig_name} is empty"


def test_v033_no_forbidden_claims(v033_produced):
    """Test that the manifest does not contain forbidden claim phrases."""
    manifest_path = v033_produced["out_dir"] / "manifest.json"

    assert manifest_path.exists(), "Producer fixture did not generate manifest.json"

    with open(manifest_path) as f:
        manifest = json.load(f)

    forbidden_phrases = [
        "real EEG",
        "real MEG",
        "biological validation",
        "empirically validated",
        "proven mechanism",
        "biophysical accuracy",
        "solved PDE",
        "measured neuroscience",
    ]

    basis_str = json.dumps(manifest.get("basis", {}))
    for phrase in forbidden_phrases:
        assert phrase.lower() not in basis_str.lower(), f"Forbidden phrase '{phrase}' in basis claims"


def test_v033_metrics_are_finite(v033_produced):
    """Test that all numerical metrics are finite (no NaN/Inf)."""
    metrics_path = v033_produced["out_dir"] / "metrics.json"

    assert metrics_path.exists(), "Producer fixture did not generate metrics.json"

    with open(metrics_path) as f:
        metrics = json.load(f)

    for key, value in metrics.items():
        if isinstance(value, (int, float)):
            assert np.isfinite(value), f"Metric {key} is not finite: {value}"


def test_v033_network_configuration(v033_produced):
    """Test that network configuration is correctly reflected in manifest."""
    manifest_path = v033_produced["out_dir"] / "manifest.json"

    assert manifest_path.exists(), "Producer fixture did not generate manifest.json"

    with open(manifest_path) as f:
        manifest = json.load(f)

    network = manifest.get("network", {})
    assert network.get("n_neurons") == 2
    assert network.get("e_fraction") == 0.5
    assert network.get("i_fraction") == 0.5
    assert network.get("e_index") == 0
    assert network.get("i_index") == 1

    assert "e_neuron" in manifest
    assert "i_neuron" in manifest

    e_neuron = manifest["e_neuron"]
    assert e_neuron["cell_type"] == "excitatory"
    assert e_neuron["index"] == 0

    i_neuron = manifest["i_neuron"]
    assert "inhibitory" in i_neuron["cell_type"]
    assert i_neuron["index"] == 1


# ============================================================================
# Group A: Dynamic coupling function tests (5 new tests)
# ============================================================================

def test_simulate_dynamic_ei_coupling_returns_four_arrays():
    """simulate_dynamic_ei_coupling returns a 4-tuple."""
    import jax
    from jaxfne.emitters import simulate_dynamic_ei_coupling, izhikevich_eig_params

    params = izhikevich_eig_params(2, {"E": 0.5, "PV": 0.5})
    key = jax.random.PRNGKey(0)
    result = simulate_dynamic_ei_coupling(params, n_steps=100, dt_ms=0.1, key=key)
    assert len(result) == 4, f"Expected 4-tuple, got {len(result)}"


def test_simulate_dynamic_ei_coupling_shapes():
    """Output shapes are (n_steps, 2) for all four arrays."""
    import jax
    from jaxfne.emitters import simulate_dynamic_ei_coupling, izhikevich_eig_params

    params = izhikevich_eig_params(2, {"E": 0.5, "PV": 0.5})
    key = jax.random.PRNGKey(1)
    n_steps = 200
    v, s, c, src = simulate_dynamic_ei_coupling(params, n_steps=n_steps, dt_ms=0.1, key=key)
    assert v.shape == (n_steps, 2)
    assert s.shape == (n_steps, 2)
    assert c.shape == (n_steps, 2)
    assert src.shape == (n_steps, 2)


def test_simulate_dynamic_ei_coupling_voltages_finite():
    """Voltages must be finite."""
    import jax
    import jax.numpy as jnp
    from jaxfne.emitters import simulate_dynamic_ei_coupling, izhikevich_eig_params

    params = izhikevich_eig_params(2, {"E": 0.5, "PV": 0.5})
    key = jax.random.PRNGKey(2)
    v, _, _, _ = simulate_dynamic_ei_coupling(params, n_steps=500, dt_ms=0.1, key=key)
    assert bool(jnp.all(jnp.isfinite(v))), "Voltages contain NaN/Inf"


def test_simulate_dynamic_ei_coupling_syn_currents_nonzero_with_spikes():
    """Synaptic currents become nonzero after E spikes (carry state is active)."""
    import jax
    import jax.numpy as jnp
    from jaxfne.emitters import simulate_dynamic_ei_coupling, izhikevich_eig_params

    params = izhikevich_eig_params(2, {"E": 0.5, "PV": 0.5})
    key = jax.random.PRNGKey(3)
    v, spikes, syn_c, src = simulate_dynamic_ei_coupling(
        params, n_steps=2000, dt_ms=0.1, key=key, g_ei=10.0, g_ie=3.0
    )
    assert float(jnp.max(jnp.abs(syn_c))) > 0.0, \
        "syn_currents all zero — likely carry state bug (syn_traces not in carry)"


def test_simulate_dynamic_ei_coupling_deterministic():
    """Same PRNG key produces identical outputs."""
    import jax
    import jax.numpy as jnp
    from jaxfne.emitters import simulate_dynamic_ei_coupling, izhikevich_eig_params

    params = izhikevich_eig_params(2, {"E": 0.5, "PV": 0.5})
    key = jax.random.PRNGKey(42)
    v1, s1, c1, src1 = simulate_dynamic_ei_coupling(params, n_steps=100, dt_ms=0.1, key=key)
    v2, s2, c2, src2 = simulate_dynamic_ei_coupling(params, n_steps=100, dt_ms=0.1, key=key)
    assert jnp.allclose(v1, v2), "Outputs not deterministic for same key"
    assert jnp.allclose(s1, s2), "Spikes not deterministic for same key"


# ============================================================================
# Group B: Tutorial output validation tests (6 new tests)
# ============================================================================

def test_v033_manifest_coupling_is_dynamic(v033_produced):
    """manifest.json must declare coupling as dynamic injection, not post-hoc."""
    manifest_path = v033_produced["out_dir"] / "manifest.json"
    assert manifest_path.exists(), "Producer fixture did not generate manifest.json"
    with open(manifest_path) as f:
        manifest = json.load(f)
    coupling = manifest.get("coupling", {})
    impl = coupling.get("implementation_method", "")
    assert "dynamic" in impl.lower(), \
        f"Expected dynamic coupling implementation, got: '{impl}'"


def test_v033_i_neuron_fires(v033_produced):
    """I/PV neuron must have nonzero firing rate in metrics."""
    metrics_path = v033_produced["out_dir"] / "metrics.json"
    assert metrics_path.exists(), "Producer fixture did not generate metrics.json"
    with open(metrics_path) as f:
        metrics = json.load(f)
    i_rate = metrics.get("i_firing_rate_hz", 0.0)
    assert i_rate > 0.0, f"I/PV neuron is silent: {i_rate} Hz"


def test_v033_i_neuron_rate_in_gate(v033_produced):
    """I/PV neuron firing rate must be in 2-25 Hz range."""
    metrics_path = v033_produced["out_dir"] / "metrics.json"
    assert metrics_path.exists(), "Producer fixture did not generate metrics.json"
    with open(metrics_path) as f:
        metrics = json.load(f)
    i_rate = metrics.get("i_firing_rate_hz", 0.0)
    assert 2.0 <= i_rate <= 25.0, f"I firing rate {i_rate} Hz out of 2-25 Hz range"


def test_v033_e_neuron_rate_in_gate(v033_produced):
    """E neuron firing rate must be in 2-25 Hz range."""
    metrics_path = v033_produced["out_dir"] / "metrics.json"
    assert metrics_path.exists(), "Producer fixture did not generate metrics.json"
    with open(metrics_path) as f:
        metrics = json.load(f)
    e_rate = metrics.get("e_firing_rate_hz", 0.0)
    assert 2.0 <= e_rate <= 25.0, f"E firing rate {e_rate} Hz out of 2-25 Hz range"


def test_v033_coupling_currents_figure_exists(v033_produced):
    """Coupling currents figure must exist (generated from dynamic synaptic currents)."""
    fig_path = (
        v033_produced["static_dir"] / "v0303_two_neuron_ei_coupling_currents.png"
    )
    assert fig_path.exists(), "Producer fixture did not generate coupling currents figure"
    assert fig_path.stat().st_size > 0, "Coupling currents figure is empty"


def test_v033_validation_report_i_gate_passes(v033_produced):
    """validation_report must show i_firing_rate_gate_2_25_hz as True."""
    val_path = v033_produced["out_dir"] / "validation_report.json"
    assert val_path.exists(), "Producer fixture did not generate validation_report.json"
    with open(val_path) as f:
        report = json.load(f)
    assert report.get("i_firing_rate_gate_2_25_hz") is True, \
        f"I/PV neuron firing rate gate failed; got: {report.get('i_firing_rate_gate_2_25_hz')}"


# ============================================================================
# Group C: Claim gate immutability tests (3 new tests)
# ============================================================================

def test_v033_basis_physical_amplitude_claim_false(v033_produced):
    """basis amplitude_status (or legacy physical_amplitude_calibrated) must be False."""
    manifest_path = v033_produced["out_dir"] / "manifest.json"
    assert manifest_path.exists(), "Producer fixture did not generate manifest.json"
    with open(manifest_path) as f:
        manifest = json.load(f)
    basis = manifest["basis"]
    val = basis.get("amplitude_status", basis.get("physical_amplitude_calibrated"))
    assert val is False, f"amplitude gate must be False, got: {val}"


def test_v033_basis_claim_level_computational_scaffold(v033_produced):
    """basis model_status (or legacy claim_level) must be 'computational_scaffold'."""
    manifest_path = v033_produced["out_dir"] / "manifest.json"
    assert manifest_path.exists(), "Producer fixture did not generate manifest.json"
    with open(manifest_path) as f:
        manifest = json.load(f)
    basis = manifest["basis"]
    val = basis.get("model_status", basis.get("claim_level"))
    assert val == "computational_scaffold", f"model_status must be 'computational_scaffold', got: {val}"

# ============================================================================
# Group D: Asset integrity tests (3 new tests)
# ============================================================================

def test_v033_asset_hashes_json_exists_and_nonempty(v033_produced):
    """asset_hashes.json must exist and contain hash entries."""
    hash_path = v033_produced["out_dir"] / "asset_hashes.json"
    assert hash_path.exists(), "Producer fixture did not generate asset_hashes.json"
    with open(hash_path) as f:
        hashes = json.load(f)
    assert isinstance(hashes, dict), "asset_hashes.json must be a dict"
    assert len(hashes) > 0, "asset_hashes.json must have at least one entry"


def test_v033_all_json_files_parseable(v033_produced):
    """All JSON files in outputs must parse without error as dicts."""
    out_dir = v033_produced["out_dir"]
    assert out_dir.is_dir(), "Producer fixture did not create the output directory"
    json_files = list(out_dir.glob("*.json"))
    assert len(json_files) > 0, "Producer fixture generated no JSON outputs"
    for jf in json_files:
        with open(jf) as f:
            data = json.load(f)
        assert isinstance(data, dict), f"{jf.name} did not parse as dict"


def test_v033_syntax_check(tmp_path):
    """Tutorial script must pass py_compile (no syntax errors)."""
    import py_compile

    script_path = str(
        pathlib.Path(__file__).parent.parent / "examples" / "v033_two_neuron_ei_multimodal.py"
    )
    # cfile under tmp_path: py_compile writes a .pyc even with PYTHONDONTWRITEBYTECODE set.
    try:
        py_compile.compile(script_path, cfile=str(tmp_path / "v033.pyc"), doraise=True)
    except py_compile.PyCompileError as exc:
        pytest.fail(f"py_compile failed:\n{exc.msg}")


# ============================================================================
# Group E: 8-figure completeness tests (2 new tests)
# ============================================================================

def test_v033_all_8_figures_exist_in_static(v033_produced):
    """All 8 required figures must exist in docs-stable _static/figures."""
    figures_dir = v033_produced["static_dir"]
    required_figures = [
        "v0303_two_neuron_ei_voltage.png",
        "v0303_two_neuron_ei_raster.png",
        "v0303_two_neuron_ei_coupling_currents.png",
        "v0303_two_neuron_ei_source.png",
        "v0303_two_neuron_ei_lfp_proxy.png",
        "v0303_two_neuron_ei_csd_proxy.png",
        "v0303_two_neuron_ei_coupled_vs_uncoupled.png",
        "v0303_two_neuron_ei_circuit_schematic.png",
    ]
    for fig_name in required_figures:
        fig_path = figures_dir / fig_name
        assert fig_path.exists(), f"Producer fixture did not generate {fig_name}"
        assert fig_path.stat().st_size > 0, f"Figure is empty: {fig_name}"


@pytest.mark.parametrize("script", [
    "v031_single_izhikevich_neuron.py",
    "v032_single_neuron_parameter_sweep.py",
    "v033_two_neuron_ei_multimodal.py",
])
def test_tutorial_script_runs_with_default_settings(script, tmp_path):
    """With no static directory set, figures already sit at their destination."""
    pytest.importorskip("matplotlib")
    env = {k: v for k, v in os.environ.items() if k != "JAXFNE_TUTORIAL_STATIC_DIR"}
    env["MPLBACKEND"] = "Agg"
    path = pathlib.Path(__file__).parent.parent / "examples" / script
    run = subprocess.run([sys.executable, str(path)], cwd=tmp_path, env=env,
                         capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stderr[-2000:]


def test_v033_manifest_has_8_figure_entries(v033_produced):
    """atlas_manifest figures dict must contain all 8 figure keys."""
    manifest_path = v033_produced["out_dir"] / "manifest.json"
    assert manifest_path.exists(), "Producer fixture did not generate manifest.json"
    with open(manifest_path) as f:
        manifest = json.load(f)
    figures = manifest.get("figures", {})
    required_keys = {
        "voltage_traces", "spike_raster", "coupling_currents", "source_aggregation",
        "lfp_proxy", "csd_proxy", "coupled_vs_uncoupled", "circuit_schematic",
    }
    missing = required_keys - set(figures.keys())
    assert not missing, f"Missing figure keys in manifest: {missing}"


def test_v033_without_matplotlib_writes_its_manifest(tmp_path, monkeypatch):
    """Without matplotlib the tutorial still writes and returns its manifest (it raised NameError)."""
    monkeypatch.setenv("JAXFNE_TUTORIAL_STATIC_DIR", str(tmp_path / "static_figs"))
    examples_path = str(pathlib.Path(__file__).parent.parent / "examples")
    sys.path.insert(0, examples_path)
    try:
        import v033_two_neuron_ei_multimodal as tutorial
    finally:
        sys.path.remove(examples_path)

    def _no_mpl():
        raise ImportError("matplotlib hidden by the test")

    monkeypatch.setattr(tutorial.jtfne.vis, "require_matplotlib", _no_mpl)
    monkeypatch.setattr(tutorial, "OUT", tmp_path / "out")
    with pytest.raises(ImportError):  # fixture: the figure branch is off
        tutorial.jtfne.vis.require_matplotlib()
    result = tutorial.main()
    manifest_path = pathlib.Path(result["manifest_path"])
    assert manifest_path.is_file()
    assert json.loads(manifest_path.read_text(encoding="utf-8"))["figures"] == {}


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
