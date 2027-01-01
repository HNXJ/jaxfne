"""
v0.2.21: Interactive tutorial artifacts tests.

Core import without Plotly, the runner and validator interactive flags, and the
conservative claim gates on a constructed model's manifest.

Truth status: computational scaffold, not empirically validated.
"""

import os
import pathlib
import pytest
from pathlib import Path
_SCRIPT_REPO_ROOT = Path(__file__).resolve().parents[1]


class TestCoreImportNoPlotyRequired:
    """Core jaxfne import must work without Plotly."""

    def test_core_import_no_plotly_required(self):
        """jaxfne imports successfully without Plotly."""
        try:
            import jaxfne
            assert hasattr(jaxfne, 'configuration')
            assert hasattr(jaxfne, 'construct')
        except ImportError as e:
            pytest.fail(f"jaxfne import failed: {e}")


class TestInteractiveFlags:
    """Runner and validator expose the interactive flags."""

    def test_runner_write_interactive_flag_exists(self):
        """Runner script recognizes --write-interactive flag."""
        import subprocess
        import sys

        result = subprocess.run(
            [sys.executable, "scripts/run_all_tutorials.py", "--help"],
            env={**os.environ, "PYTHONPATH": str(_SCRIPT_REPO_ROOT), "PYTHONIOENCODING": "utf-8"},
        cwd=pathlib.Path(__file__).parent.parent,
            capture_output=True,
            text=True,
        encoding="utf-8",
        )
        assert result.returncode == 0
        assert "--write-interactive" in result.stdout

    def test_validator_require_interactive_flag_exists(self):
        """Validator script recognizes --require-interactive flag."""
        import subprocess
        import sys

        result = subprocess.run(
            [sys.executable, "scripts/validate_tutorial_outputs.py", "--help"],
            env={**os.environ, "PYTHONPATH": str(_SCRIPT_REPO_ROOT), "PYTHONIOENCODING": "utf-8"},
        cwd=pathlib.Path(__file__).parent.parent,
            capture_output=True,
            text=True,
        encoding="utf-8",
        )
        assert result.returncode == 0
        assert "--require-interactive" in result.stdout


class TestClaimGates:
    """Claim gates remain conservative on real Model manifests."""

    def test_constructed_model_manifest_truth_gates(self):
        """manifest() from a real construct() carries conservative defaults."""
        import jaxfne as jtfne

        cfg = jtfne.suite2_four_celltype_config(seed=0, duration_ms=10.0, dt_ms=0.1)
        model = jtfne.construct(cfg)
        manifest = model.manifest()

        assert manifest["claim_level"] == "computational_scaffold"
        assert manifest["physical_amplitude_calibrated"] is False
        assert manifest["field_solver_status"] == "linear_solver"
        assert manifest["field_claim_level"] == "proxy_readout"


def _write_minimal_tutorial_tree(tmp_path: pathlib.Path, *, use_legacy_amp: bool = False):
    import hashlib
    import json

    out_dir = tmp_path / "tut"
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True)
    png = fig_dir / "raster.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    sha = hashlib.sha256(png.read_bytes()).hexdigest()

    amp_kv = {"amplitude_status": False} if use_legacy_amp else {"physical_amplitude_calibrated": False}
    (out_dir / "manifest.json").write_text(
        json.dumps({"claim_level": "computational_scaffold", "field_claim_level": "proxy_readout", **amp_kv}),
        encoding="utf-8",
    )
    (out_dir / "validation_report.json").write_text(
        json.dumps({"claim_level": "computational_scaffold", **amp_kv}),
        encoding="utf-8",
    )
    (out_dir / "metrics.json").write_text(json.dumps({"mean_spike_rate": 1.5, "note": "NaN handling"}), encoding="utf-8")
    (out_dir / "probe_report.json").write_text(json.dumps({"spk": {"operator_status": "active"}}), encoding="utf-8")
    (out_dir / "asset_hashes.json").write_text(json.dumps({"raster.png": sha}), encoding="utf-8")
    (fig_dir / "source_data.json").write_text(
        json.dumps(
            {
                "claim_level": "computational_scaffold",
                "source_data_kind": "spike_events",
                "time_ms": [1.0, 2.0],
                "unit_id": [0, 1],
                **amp_kv,
            }
        ),
        encoding="utf-8",
    )
    return out_dir, {"name": "test_tut", "expected_figures": ["raster.png"]}


class TestValidatorFailClosed:
    def test_accepts_literal_nan_text_in_string_and_modern_or_legacy_amp_key(self, tmp_path):
        from scripts.validate_tutorial_outputs import validate_tutorial_output

        out_dir, info = _write_minimal_tutorial_tree(tmp_path / "modern", use_legacy_amp=False)
        res = validate_tutorial_output(out_dir, "k", info)
        assert res["status"] == "valid"

        out_legacy, info_legacy = _write_minimal_tutorial_tree(tmp_path / "legacy", use_legacy_amp=True)
        res_legacy = validate_tutorial_output(out_legacy, "k", info_legacy)
        assert res_legacy["status"] == "valid"

    @pytest.mark.parametrize("bad_json", [
        '{"claim_level": "computational_scaffold", "x": NaN}',
        '{"claim_level": "computational_scaffold", "x": Infinity}',
        '{"claim_level": "computational_scaffold", "claim_level": "computational_scaffold"}',
        '[]',
    ])
    def test_rejects_bad_json_constants_duplicates_and_non_objects(self, tmp_path, bad_json):
        from scripts.validate_tutorial_outputs import validate_tutorial_output

        out_dir, info = _write_minimal_tutorial_tree(tmp_path)
        (out_dir / "metrics.json").write_text(bad_json, encoding="utf-8")
        with pytest.raises(ValueError):
            validate_tutorial_output(out_dir, "k", info)

    def test_rejects_calibrated_true(self, tmp_path):
        import json
        from scripts.validate_tutorial_outputs import validate_tutorial_output

        out_dir, info = _write_minimal_tutorial_tree(tmp_path)
        (out_dir / "manifest.json").write_text(
            json.dumps({"claim_level": "computational_scaffold", "physical_amplitude_calibrated": True}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="physical_amplitude_calibrated"):
            validate_tutorial_output(out_dir, "k", info)

    def test_rejects_bool_and_overflow_in_numeric_fields(self, tmp_path):
        import json
        from scripts.validate_tutorial_outputs import validate_tutorial_output

        out_dir, info = _write_minimal_tutorial_tree(tmp_path)
        (out_dir / "figures" / "source_data.json").write_text(
            json.dumps(
                {
                    "claim_level": "computational_scaffold",
                    "physical_amplitude_calibrated": False,
                    "source_data_kind": "spike_events",
                    "time_ms": [True],
                    "unit_id": [0],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="time_ms"):
            validate_tutorial_output(out_dir, "k", info)

        (out_dir / "figures" / "source_data.json").write_text(
            json.dumps(
                {
                    "claim_level": "computational_scaffold",
                    "physical_amplitude_calibrated": False,
                    "source_data_kind": "spike_events",
                    "time_ms": [10**400],
                    "unit_id": [0],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="time_ms"):
            validate_tutorial_output(out_dir, "k", info)

    def test_rejects_symlink_escape_and_directory_contract_file(self, tmp_path):
        from scripts.validate_tutorial_outputs import validate_tutorial_output

        outside = tmp_path / "outside.png"
        outside.write_bytes(b"secret")
        out_dir, info = _write_minimal_tutorial_tree(tmp_path / "case1")
        png = out_dir / "figures" / "raster.png"
        png.unlink()
        png.symlink_to(outside)
        with pytest.raises(ValueError, match="escapes"):
            validate_tutorial_output(out_dir, "k", info)

        out_dir2, info2 = _write_minimal_tutorial_tree(tmp_path / "case2")
        mf = out_dir2 / "manifest.json"
        mf.unlink()
        mf.mkdir()
        with pytest.raises(ValueError):
            validate_tutorial_output(out_dir2, "k", info2)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
