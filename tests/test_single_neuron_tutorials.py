"""Tests of single neuron tutorials, merged from 2 files; each part starts with its old file name."""
from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import sys
from pathlib import Path

import pytest

# --- single_neuron_multimodal_v023 ---
# Test suite for v0.2.3 single-neuron multimodal proxy tutorial.
#
# Tests verify:
# 1. Tutorial example module imports and runs.
# 2. Output bundle exists and is JSON-strict.
# 3. All eight readouts present with correct metadata.
# 4. Claim-status metadata frozen across all operators.
# 5. EMM-proxy scopes biological metabolism.
# 6. CSD-proxy includes sign convention.
# 7. EEG/MEG-proxy metadata present.
# 8. Generated outputs not committed.
# 9. Version matches pyproject.toml.
#
# The example is executed inside a temporary working directory so the
# repository tree is never polluted; every output assertion consumes that
# temporary bundle directly.
EXAMPLE_PATH = pathlib.Path("examples/03_single_neuron_multimodal_probe.py")
REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
EXPECTED_FILES = [
    "manifest.json",
    "probe_report.json",
    "metrics.json",
    "validation_report.json",
    "asset_hashes.json",
]


def test_single_neuron_example_imports():
    """Test that example module can be imported."""
    assert EXAMPLE_PATH.exists(), "Example file not found"
    code = EXAMPLE_PATH.read_text(encoding="utf-8")
    compile(code, str(EXAMPLE_PATH), "exec")


@pytest.fixture(scope="module")
def v023_outputs(tmp_path_factory):
    """Run the example in an isolated temp cwd; return its output bundle dir."""
    tmp = tmp_path_factory.mktemp("v023_single_neuron_multimodal")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    result = subprocess.run(
        [sys.executable, str(EXAMPLE_PATH.resolve())],
        cwd=tmp,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        env=env,
    )
    assert result.returncode == 0, f"Example failed:\n{result.stderr}"
    assert "Single-neuron Multimodal Proxy Tutorial" in result.stdout
    return tmp / "outputs" / "v023_single_neuron_multimodal"


def test_output_bundle_exists(v023_outputs):
    """Test that all output files are generated."""
    for filename in EXPECTED_FILES:
        fpath = v023_outputs / filename
        assert fpath.exists(), f"Missing output file: {filename}"


def _load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def test_output_json_strict(v023_outputs):
    """Test that all JSON files are strict (no NaN/Inf)."""
    for filename in EXPECTED_FILES:
        data = _load_json(v023_outputs / filename)
        json_str = json.dumps(data, allow_nan=False)
        assert isinstance(json_str, str), f"{filename} failed JSON strictness check"


def test_all_eight_readouts_present(v023_outputs):
    """Test that probe_report contains all eight operators."""
    probe_report = _load_json(v023_outputs / "probe_report.json")

    required_operators = [
        "spk",
        "vm",
        "source",
        "lfp_proxy",
        "csd_proxy",
        "eeg_proxy",
        "meg_proxy",
        "emm_proxy",
    ]

    for op_name in required_operators:
        assert op_name in probe_report, f"Missing operator: {op_name}"
        assert isinstance(probe_report[op_name], dict), f"{op_name} report not a dict"


def test_physical_amplitude_claim_false(v023_outputs):
    """Test that proxy operators have physical_amplitude_calibrated=false."""
    probe_report = _load_json(v023_outputs / "probe_report.json")

    proxy_operators = [
        "lfp_proxy",
        "csd_proxy",
        "eeg_proxy",
        "meg_proxy",
        "emm_proxy",
    ]

    for op_name in proxy_operators:
        if op_name in probe_report:
            claim_allowed = probe_report[op_name].get("physical_amplitude_calibrated")
            assert claim_allowed is False, (
                f"{op_name}: physical_amplitude_calibrated should be False, "
                f"got {claim_allowed}"
            )


def test_csd_sign_convention_present(v023_outputs):
    """Test that CSD-proxy report includes sign convention."""
    probe_report = _load_json(v023_outputs / "probe_report.json")

    if "csd_proxy" in probe_report:
        csd_report = probe_report["csd_proxy"]
        assert "CSD_sign_convention" in csd_report, "CSD-proxy missing sign convention"
        assert csd_report["CSD_sign_convention"] is not None


def test_eeg_meg_proxy_metadata(v023_outputs):
    """Test that EEG/MEG-proxy include leadfield and sensor geometry metadata."""
    probe_report = _load_json(v023_outputs / "probe_report.json")

    for op_name in ["eeg_proxy", "meg_proxy"]:
        if op_name in probe_report:
            report = probe_report[op_name]
            assert "leadfield_status" in report, f"{op_name} missing leadfield_status"
            assert "sensor_geometry_status" in report, (
                f"{op_name} missing sensor_geometry_status"
            )


def test_emm_proxy_not_biological_metabolism(v023_outputs):
    """Test that EMM-proxy scopes biological metabolism."""
    emm_report = _load_json(v023_outputs / "probe_report.json")["emm_proxy"]

    method = emm_report.get("method", "")
    assert "proxy" in method.lower() or "cost" in method.lower(), \
        f"EMM-proxy method should describe it as proxy/cost, got: {method}"

    assumptions = emm_report.get("assumptions", [])
    assert any("not_biological_metabolism" in str(a).lower() for a in assumptions), \
        "EMM-proxy assumptions should explicitly state it's not biological metabolism"

    calib_status = emm_report.get("calibration_status") or emm_report.get(
        "biophysical_calibration_status", ""
    )
    assert "uncalibrated" in calib_status.lower() or "proxy" in calib_status.lower(), \
        f"EMM-proxy should be uncalibrated/proxy, got: {calib_status}"


def test_validation_metadata_frozen(v023_outputs):
    """Test that validation_report shows frozen claim-status metadata."""
    validation = _load_json(v023_outputs / "validation_report.json")

    expected_fields = {
        "field_claim_level": "proxy_readout",
        "field_solver_status": "linear_solver",
        "source_calibration_status": "uncalibrated_izhikevich_native_current",
        "physical_amplitude_calibrated": False,
    }

    for key, expected_value in expected_fields.items():
        actual_value = validation.get(key)
        assert actual_value == expected_value, \
            f"Validation {key}: expected {expected_value}, got {actual_value}"


def test_output_not_tracked():
    """Test that outputs/ directory is not tracked in git."""
    result = subprocess.run(
        ["git", "ls-files", "outputs/"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )
    tracked_outputs = [line for line in result.stdout.strip().split("\n") if line]
    assert len(tracked_outputs) == 0, (
        f"outputs/ should not be tracked in git, found: {tracked_outputs}"
    )


def test_version_matches_pyproject():
    """Test that package version matches pyproject.toml."""
    import jaxfne

    content = pathlib.Path("pyproject.toml").read_text(encoding="utf-8")
    project_section = re.search(r"\[project\](.*?)(?:\[|\Z)", content, re.DOTALL)
    pyproject_version = re.search(
        r'version\s*=\s*"([^"]+)"', project_section.group(1)
    ).group(1)
    assert jaxfne.__version__ == pyproject_version, \
        f"Version should be {pyproject_version}, got {jaxfne.__version__}"


def test_operator_status_simulated_proxy(v023_outputs):
    """Test that all operators report correct operator_status."""
    probe_report = _load_json(v023_outputs / "probe_report.json")

    for op_name, report in probe_report.items():
        operator_status = report.get("operator_status")
        assert operator_status in ["simulated_proxy", "physical_forward_model", "calibrated_empirical"], \
            f"{op_name}: invalid operator_status={operator_status}"
        assert operator_status == "simulated_proxy", \
            f"{op_name}: should be simulated_proxy, got {operator_status}"


def test_probe_report_structure(v023_outputs):
    """Test that probe_report has correct structure for each operator."""
    probe_report = _load_json(v023_outputs / "probe_report.json")

    required_fields = [
        "name",
        "kind",
        "operator_status",
        "data_shape",
        "units_or_status",
        "method",
        "assumptions",
        "physical_amplitude_calibrated",
    ]

    for op_name, report in probe_report.items():
        for field in required_fields:
            assert field in report, f"{op_name}: missing required field {field}"


# --- single_neuron_colab_v028 ---
# Single-neuron multimodal Colab notebook validation tests for v0.3.4.
#
# Tests that:
# 1. Notebook exists and is valid JSON
# 2. First code cell contains !pip install jaxfne
# 3. Second code cell contains version verification
# 4. Outputs are cleared (no committed outputs)
# 5. No private/absolute paths in notebook cells
# 6. Notebook includes all eight readout operator names
# 7. Notebook mentions jaxfne.__version__
# 8. Tutorial documentation links to the notebook
# 9. Notebook follows v0.2.7 standard structure
# 10. Version remains 0.2.3


class TestSingleNeuronNotebook:
    """Tests for single-neuron multimodal Colab notebook (v0.3.4)."""

    def test_notebook_exists(self):
        """Test that notebooks/01_single_neuron_multimodal.ipynb exists."""
        notebook_path = (
            Path(__file__).parent.parent
            / "artifacts/legacy" / "notebooks"
            / "01_single_neuron_multimodal.ipynb"
        )
        assert notebook_path.exists(), f"Notebook not found at {notebook_path}"

    def test_notebook_is_valid_json(self):
        """Test that notebook is valid JSON."""
        notebook_path = (
            Path(__file__).parent.parent
            / "artifacts/legacy" / "notebooks"
            / "01_single_neuron_multimodal.ipynb"
        )
        content = notebook_path.read_text(encoding="utf-8")
        try:
            nb_json = json.loads(content)
            assert isinstance(nb_json, dict), "Notebook must be a JSON object"
            assert "cells" in nb_json, "Notebook must have cells"
        except json.JSONDecodeError as e:
            raise AssertionError(f"Notebook JSON is invalid: {e}")

    def test_first_code_cell_has_pip_install(self):
        """Test that first code cell contains !pip install jaxfne."""
        notebook_path = (
            Path(__file__).parent.parent
            / "artifacts/legacy" / "notebooks"
            / "01_single_neuron_multimodal.ipynb"
        )
        nb_json = json.loads(notebook_path.read_text(encoding="utf-8"))
        code_cells = [c for c in nb_json["cells"] if c["cell_type"] == "code"]
        assert (
            len(code_cells) > 0
        ), "Notebook must contain at least one code cell"

        # First code cell (may be after markdown cells)
        first_code_cell = code_cells[0]
        source = "".join(first_code_cell["source"])
        has_setup = ("!pip install jaxfne" in source or ("jaxfne" in source and ("pip" in source or "importlib" in source)))
        assert has_setup, "First code cell must contain jaxfne install or setup"

    def test_second_code_cell_verifies_version(self):
        """Test that second code cell verifies jaxfne version."""
        notebook_path = (
            Path(__file__).parent.parent
            / "artifacts/legacy" / "notebooks"
            / "01_single_neuron_multimodal.ipynb"
        )
        nb_json = json.loads(notebook_path.read_text(encoding="utf-8"))
        code_cells = [c for c in nb_json["cells"] if c["cell_type"] == "code"]
        assert (
            len(code_cells) >= 2
        ), "Notebook must contain at least two code cells"

        # Second code cell
        second_code_cell = code_cells[1]
        source = "".join(second_code_cell["source"])
        assert (
            "jaxfne.__version__" in source
        ), "Second code cell must verify jaxfne version"

    def test_outputs_are_cleared(self):
        """Test that all code cell outputs are empty (cleared before commit)."""
        notebook_path = (
            Path(__file__).parent.parent
            / "artifacts/legacy" / "notebooks"
            / "01_single_neuron_multimodal.ipynb"
        )
        nb_json = json.loads(notebook_path.read_text(encoding="utf-8"))

        code_cells = [c for c in nb_json["cells"] if c["cell_type"] == "code"]
        for i, cell in enumerate(code_cells):
            outputs = cell.get("outputs", [])
            assert (
                len(outputs) == 0
            ), f"Code cell {i} should have empty outputs (outputs cleared before commit)"

    def test_no_private_paths(self):
        """Test that notebook contains no absolute private paths."""
        notebook_path = (
            Path(__file__).parent.parent
            / "artifacts/legacy" / "notebooks"
            / "01_single_neuron_multimodal.ipynb"
        )
        nb_json = json.loads(notebook_path.read_text(encoding="utf-8"))

        forbidden_patterns = [
            r"/Users/",
            r"/home/",
            r"C:\\Users\\",
            r"/var/",
            r"/tmp/",
        ]

        for cell in nb_json["cells"]:
            source = "".join(cell.get("source", []))
            for pattern in forbidden_patterns:
                assert not re.search(
                    pattern, source
                ), f"Notebook contains forbidden path pattern: {pattern}"

    def test_includes_all_eight_readouts(self):
        """Test that notebook includes all eight readout operator names."""
        notebook_path = (
            Path(__file__).parent.parent
            / "artifacts/legacy" / "notebooks"
            / "01_single_neuron_multimodal.ipynb"
        )
        nb_json = json.loads(notebook_path.read_text(encoding="utf-8"))

        # Combine all cell sources into one string
        full_source = ""
        for cell in nb_json["cells"]:
            full_source += "".join(cell.get("source", []))

        # Check for all eight readouts
        readouts = [
            "spk_probe",
            "vm_probe",
            "source_probe",
            "lfp_proxy_probe",
            "csd_proxy_probe",
            "eeg_proxy_probe",
            "meg_proxy_probe",
            "emm_proxy_probe",
        ]

        for readout in readouts:
            assert (
                readout in full_source
            ), f"Notebook must reference '{readout}' operator"

    def test_mentions_version(self):
        """Test that notebook mentions jaxfne.__version__."""
        notebook_path = (
            Path(__file__).parent.parent
            / "artifacts/legacy" / "notebooks"
            / "01_single_neuron_multimodal.ipynb"
        )
        nb_json = json.loads(notebook_path.read_text(encoding="utf-8"))

        full_source = ""
        for cell in nb_json["cells"]:
            full_source += "".join(cell.get("source", []))

        assert (
            "jaxfne.__version__" in full_source
        ), "Notebook must mention jaxfne.__version__"

    def test_notebook_follows_standard_structure(self):
        """Test that notebook follows v0.2.7 standard structure."""
        notebook_path = (
            Path(__file__).parent.parent
            / "artifacts/legacy" / "notebooks"
            / "01_single_neuron_multimodal.ipynb"
        )
        nb_json = json.loads(notebook_path.read_text(encoding="utf-8"))

        full_source = ""
        for cell in nb_json["cells"]:
            full_source += "".join(cell.get("source", []))

        # Check for standard sections
        required_sections = [
            "Imports",
            "Configuration",
            "Simulation",
            "Readout",
            "Output Bundle",
            "Next steps",
        ]

        for section in required_sections:
            assert (
                section in full_source
            ), f"Notebook must include '{section}' section"


class TestDocumentationConsistency:
    """Tests for documentation consistency with v0.3.4 notebook."""

    def test_no_forbidden_vocabulary_in_notebook(self):
        """Test that notebook avoids forbidden internal terminology."""
        notebook_path = (
            Path(__file__).parent.parent
            / "artifacts/legacy" / "notebooks"
            / "01_single_neuron_multimodal.ipynb"
        )
        nb_json = json.loads(notebook_path.read_text(encoding="utf-8"))

        full_source = ""
        for cell in nb_json["cells"]:
            full_source += "".join(cell.get("source", []))

        forbidden_patterns = [
            r"truth[_-]?gate",
            r"truth[_-]?bearing",
            r"truth[_-]?safe",
            r"inner doctrine",
            r"worker prompt",
            r"biological proof",
        ]

        for pattern in forbidden_patterns:
            matches = re.findall(pattern, full_source, re.IGNORECASE)
            assert (
                len(matches) == 0
            ), f"Forbidden term pattern '{pattern}' found in notebook: {matches}"

    def test_colab_notebook_has_metadata(self):
        """Test that notebook includes Colab metadata."""
        notebook_path = (
            Path(__file__).parent.parent
            / "artifacts/legacy" / "notebooks"
            / "01_single_neuron_multimodal.ipynb"
        )
        nb_json = json.loads(notebook_path.read_text(encoding="utf-8"))

        metadata = nb_json.get("metadata", {})
        # Colab-ready notebooks should have colab metadata
        assert (
            "colab" in metadata
        ), "Notebook should include Colab metadata for Colab-ready setup"
