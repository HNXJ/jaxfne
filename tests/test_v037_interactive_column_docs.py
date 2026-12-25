"""
Test suite for v0.3.7 interactive 3D source/field/probe column visualization.

Validates:
- Readout panels HTML (the 3-D figure is built in memory and writes no file)
- Equation annotations presence
- Metadata manifest completeness
- Documentation integration (iframe, links)
- JSON safety of manifest
"""

import json
import sys
import pytest
pytest.importorskip("plotly")
from pathlib import Path


@pytest.fixture(scope="module")
def column_figure():
    """The 3-D column figure as the figure site builds it (simulates the 48-cell column, about 6 s)."""
    scripts = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import build_v037_source_column_3d as v037

    return v037.build_column_figure()


@pytest.fixture(scope="module")
def built_outputs(tmp_path_factory):
    """Run the builder into a tmp dir (module scope, so tmp_path_factory); return (html, manifest) paths."""
    scripts = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import build_v037_source_column_3d as v037

    out_dir = tmp_path_factory.mktemp("v037_interactive")
    v037.main(output_dir=out_dir)
    return out_dir / "v037_readout_panels.html", out_dir / "v037_source_column_manifest.json"


class TestColumnFigure:
    """The 3-D column figure: one scatter3d of 48 neurons, layer hover text, equation annotations."""

    def test_neurons_are_one_scatter3d_of_48_points(self, column_figure):
        assert [t.type for t in column_figure.data] == ["scatter3d"]
        assert len(column_figure.data[0].x) == 48, "4 layers x 12 neurons"

    def test_hover_text_names_every_layer(self, column_figure):
        hover = " ".join(str(t.hovertext or t.text or "") for t in column_figure.data)
        for layer in ("L2/3", "L4", "L5", "L6"):
            assert layer in hover, f"hover text lacks {layer}"
        assert "Cell type" in hover

    def test_annotations_state_source_field_and_probe(self, column_figure):
        text = " ".join(a.text for a in column_figure.layout.annotations or [])
        assert "S(t)" in text and "Y(t)" in text, "source bookkeeping and field handoff"
        assert "Probe" in text, "probe readout"


class TestInteractiveHTMLGeneration:
    """Validate readout panels HTML built into tmp_path (the 3-D figure is built in memory)."""

    PANEL_TITLES = (
        "Readout Panels: Source / Field / Probe",
        "Source Summary",
        "Population Firing Rate",
        "LFP-Proxy (sample contact)",
        "Mean Voltage by Layer",
    )
    TRACE_NAMES = ("Source mean", "Population rate", "LFP-proxy", "L2/3", "L4", "L5", "L6")

    def test_readout_panels_html_exists(self, built_outputs):
        """Assert readout panels HTML is written to the output dir."""
        html_path, _ = built_outputs
        assert html_path.is_file(), f"Expected {html_path}"

    def test_readout_panels_contain_traces(self, built_outputs):
        """Assert the built page carries the four panel titles and the trace names."""
        html_path, _ = built_outputs
        # Plotly's JSON writes "/" as /; decode it so the literal panel strings match.
        content = html_path.read_text(encoding='utf-8').replace("\\u002f", "/")

        for title in self.PANEL_TITLES:
            assert title in content, f"Missing panel title: {title}"
        for name in self.TRACE_NAMES:
            assert f'"{name}"' in content, f"Missing trace name: {name}"


class TestInteractiveManifest:
    """Validate generated manifest JSON."""

    def test_manifest_file_exists(self, built_outputs):
        """Assert manifest JSON is written to the output dir."""
        _, manifest_path = built_outputs
        assert manifest_path.is_file(), f"Expected {manifest_path}"

    def test_manifest_valid_json(self, built_outputs):
        """Assert manifest is valid JSON."""
        _, manifest_path = built_outputs
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        assert isinstance(manifest, dict), "Manifest is not a dict"

    def test_manifest_json_serializable_no_nan(self, built_outputs):
        """Assert manifest can be serialized with allow_nan=False."""
        _, manifest_path = built_outputs
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))

        # Re-serialize with allow_nan=False (should not raise)
        try:
            json.dumps(manifest, allow_nan=False)
        except ValueError as e:
            pytest.fail(f"Manifest contains NaN/Inf: {e}")

    def test_manifest_required_keys(self, built_outputs):
        """Assert manifest has required scope/metadata keys."""
        _, manifest_path = built_outputs
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))

        required_keys = [
            "scope_status",
            "readout_status",
            "field_mode",
            "physical_amplitude_calibrated",
            "n_neurons",
            "layers",
            "mean_population_rate_hz",
            "all_outputs_finite",
        ]

        for key in required_keys:
            assert key in manifest, f"Missing required manifest key: {key}"

    def test_manifest_scope_values(self, built_outputs):
        """Assert manifest scope values are as expected."""
        _, manifest_path = built_outputs
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))

        assert manifest["scope_status"] == "computational_scaffold", \
            "scope_status should be 'computational_scaffold'"
        assert manifest["readout_status"] == "simulated_proxy", \
            "readout_status should be 'simulated_proxy'"
        assert "proxy" in manifest["field_mode"].lower(), \
            "field_mode should indicate proxy-based computation"
        assert manifest["physical_amplitude_calibrated"] is False, \
            "physical_amplitude_calibrated must be False"

    def test_manifest_equations_present(self, built_outputs):
        """Assert equation annotations are in manifest."""
        _, manifest_path = built_outputs
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))

        assert "equations" in manifest, "Missing equations dict in manifest"
        equations = manifest["equations"]

        assert "source_bookkeeping" in equations, "Missing source_bookkeeping equation"
        assert "field_handoff" in equations, "Missing field_handoff equation"
        assert "probe_readout" in equations, "Missing probe_readout equation"

        # Check equation content
        assert "S(t)" in equations["source_bookkeeping"], "Malformed source_bookkeeping equation"
        assert "Y(t)" in equations["field_handoff"] and "P" in equations["field_handoff"], \
            "Malformed field_handoff equation"
        assert "Q" in equations["probe_readout"], "Malformed probe_readout equation"


# ============================================================================
# Integration Tests
# ============================================================================

class TestEndToEndIntegration:
    """Validate complete v0.3.7 interactive component."""

    def test_builder_script_executable(self):
        """Assert builder script exists and is executable."""
        import platform
        import stat as _stat

        if platform.system() == "Windows":
            pytest.skip("POSIX executable bit is not representable on Windows; enforced on POSIX CI")
        script_path = Path("scripts/build_v037_source_column_3d.py")
        assert script_path.exists(), f"Expected {script_path}"
        assert script_path.stat().st_mode & _stat.S_IXUSR, "Script not executable"

    def test_all_artifacts_exist(self, built_outputs):
        """Assert the builder exists and writes both outputs."""
        html_path, manifest_path = built_outputs
        artifacts = [
            html_path,
            manifest_path,
            Path("scripts/build_v037_source_column_3d.py"),
        ]

        for artifact in artifacts:
            assert artifact.exists(), f"Missing artifact: {artifact}"
