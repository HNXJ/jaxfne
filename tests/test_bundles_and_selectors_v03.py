"""Tests of bundles and selectors v03, merged from 5 files; each part starts with its old file name."""

import json
import subprocess
import tempfile
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne import SelectorSpec
from jaxfne.fields import (
    eeg_proxy_probe,
    emm_proxy_probe,
    meg_proxy_probe,
)

# --- v0310_eeg_meg_emm_proxy_bundle_tutorial ---
# Targeted unit tests for the v0.3.10 EEG/MEG/EMM proxy operators.
#
# Validates that:
# - Distinct readout operators are accessible under the public API.
# - Operators generate separate, distinct output signals and reports.
# - Reports conform to the required JSON contracts.
# - Strictly adheres to the non-negotiable scientific scope boundary.


def test_v0310_meg_refuses_other_orientation_convention():
    """Only the default orientation_convention="declared" is accepted; others are refused."""
    lfp_dummy = jnp.ones((10, 2))
    with pytest.raises(ValueError, match="orientation_convention"):
        meg_proxy_probe(lfp_dummy, orientation_convention="current")


def test_v0310_operator_separation():
    """Verify that EEG, MEG, and EMM-proxy are distinct operators producing separate outputs."""
    T = 100
    n_sensors = 4
    
    # Declare dummy LFP field signals [T, space]
    lfp_dummy = jnp.arange(T * n_sensors, dtype=jnp.float32).reshape(T, n_sensors)
    
    # 1. EEG-proxy
    eeg_readout = eeg_proxy_probe(lfp_dummy, leadfield_status="toy_or_declared_proxy", n_sensors=n_sensors)
    assert eeg_readout.name == "eeg_proxy"
    assert eeg_readout.kind == "eeg_proxy"
    assert eeg_readout.data.shape == (T, n_sensors)
    
    # 2. MEG-proxy
    meg_readout = meg_proxy_probe(lfp_dummy, leadfield_status="toy_or_declared_proxy", orientation_convention="declared", n_sensors=n_sensors)
    assert meg_readout.name == "meg_proxy"
    assert meg_readout.kind == "meg_proxy"
    assert meg_readout.data.shape == (T, n_sensors)
    
    # 3. EMM-proxy
    # Typically EMM is computed as a 1D timeline of metabolic activity costs
    emm_dummy = jnp.mean(jnp.abs(lfp_dummy), axis=1)
    emm_readout = emm_proxy_probe(emm_dummy, method="normalized_activity_field_source_cost_proxy")
    assert emm_readout.name == "emm_proxy"
    assert emm_readout.kind == "emm_proxy"
    assert emm_readout.data.shape == (T,)

    # Verify distinctness: reports have different structures and assumptions
    assert eeg_readout.report["kind"] == "eeg_proxy"
    assert meg_readout.report["kind"] == "meg_proxy"
    assert emm_readout.report["kind"] == "emm_proxy"
    
    assert "linear_leadfield" in eeg_readout.report["method"]
    assert meg_readout.report["method"] == "relative_linear_map_proxy"
    assert meg_readout.report["orientation_convention"] == "none"
    assert "activity_field" in emm_readout.report["method"]


def test_v0310_non_negotiable_boundaries():
    """Verify that all three operators strictly honor the non-negotiable scope limits."""
    lfp_dummy = jnp.ones((50, 2))
    emm_dummy = jnp.ones((50,))
    
    readouts = [
        eeg_proxy_probe(lfp_dummy),
        meg_proxy_probe(lfp_dummy),
        emm_proxy_probe(emm_dummy),
    ]
    
    for r in readouts:
        report = r.report
        
        # 1. No physical amplitude claims are allowed
        assert report["physical_amplitude_calibrated"] is False
        
        # 2. Field solver is laminar proxy (no PDE)
        assert report["field_solver_status"] == "linear_solver"
        
        # 3. Explicit uncalibrated/proxy status in assumptions
        assumptions = report["assumptions"]
        assert any("not_empirically_calibrated" in a or "uncalibrated_proxy" in a or "not_biological_metabolism" in a for a in assumptions)


# --- v0331_laminar_config ---
# v0.3.31 laminar cortex configuration tests.
#
# Tests for the generalized laminar_cortex_config builder that supports
# multi-area, multi-layer circuits with user-controlled cell types and geometry.


class TestLaminarCortexConfig:
    """Test laminar_cortex_config builder function."""

    def test_basic_creation(self):
        """Basic laminar config creation with defaults."""
        cfg = jtfne.laminar_cortex_config(seed=0, n=32)
        assert isinstance(cfg, jtfne.Configuration)
        assert cfg.metadata['claim_level'] == 'computational_scaffold'

    def test_cell_types_sum_validation(self):
        """Cell types must sum to ~1.0."""
        # Valid: sums to 1.0
        valid = {"E": 0.7, "PV": 0.3}
        cfg = jtfne.laminar_cortex_config(cell_types=valid, n=16)
        assert isinstance(cfg, jtfne.Configuration)
        assert cfg.metadata["cell_types"] == valid

        # Invalid: sums to 0.5
        invalid = {"E": 0.3, "PV": 0.2}
        with pytest.raises(ValueError, match="cell_types fractions must sum"):
            jtfne.laminar_cortex_config(cell_types=invalid, n=16)

    def test_default_parameters(self):
        """Test default parameter behavior."""
        cfg = jtfne.laminar_cortex_config()
        assert isinstance(cfg, jtfne.Configuration)
        # Defaults: seed=0, duration_ms=1000.0, dt_ms=0.1, areas=["V1"], layers=6, n=128
        assert cfg.metadata["seed"] == 0
        assert cfg.metadata["duration_ms"] == 1000.0
        assert cfg.metadata["dt_ms"] == 0.1
        assert cfg.metadata["column_count"] == 1

    def test_custom_emitter_lif(self):
        """LIF emitter selection (construction will fail if unsupported)."""
        # Note: LIF may not be supported in construct(); this test just verifies
        # that the config wrapper accepts the emitter parameter.
        cfg = jtfne.laminar_cortex_config(emitter="lif", n=8, seed=0)
        assert isinstance(cfg, jtfne.Configuration)
        # Construction may fail if LIF is not supported in core.construct()
        # which is a separate implementation detail, not a laminar_cortex_config issue.

    def test_invalid_emitter(self):
        """Invalid emitter raises error."""
        with pytest.raises(ValueError, match="Unknown emitter"):
            jtfne.laminar_cortex_config(emitter="invalid_emitter", n=8)

    def test_metadata_preservation(self):
        """Truth gates are preserved in metadata."""
        cfg = jtfne.laminar_cortex_config(n=8, seed=0)
        m = cfg.metadata
        assert m['claim_level'] == 'computational_scaffold'
        assert m['field_solver_status'] == 'linear_solver'
        assert m['physical_amplitude_calibrated'] is False


# --- v0331_output_bundles ---
# v0.3.31 output bundle helper tests.
#
# Tests for JSON-safe output bundle creation functions.


class TestOutputBundles:
    """Test output bundle helper functions."""

    def test_validation_report_basic(self):
        """Create a basic validation report."""
        report = jtfne.validation_report(config_valid=True)
        assert isinstance(report, dict)
        assert report["valid"] is True
        assert isinstance(report["issues"], list)

    def test_validation_report_with_issues(self):
        """Validation report with issues."""
        issues = ["Config missing 'emitters'", "Invalid schema version"]
        report = jtfne.validation_report(
            config_valid=False,
            issues=issues,
        )
        assert report["valid"] is False
        assert report["issues"] == issues

    def test_validation_report_json_safe(self):
        """Validation report should be JSON-safe."""
        report = jtfne.validation_report(
            config_valid=True,
            metadata={"test": 1.0, "nested": {"key": "value"}},
        )
        json_str = json.dumps(report, allow_nan=False)
        assert isinstance(json_str, str)
        parsed = json.loads(json_str)
        assert parsed["valid"] is True

    def test_probe_report_basic(self):
        """Create a basic probe report."""
        report = jtfne.probe_report(n_probes=5)
        assert isinstance(report, dict)
        assert report["n_probes"] == 5
        assert isinstance(report["probe_types"], dict)

    def test_probe_report_with_types(self):
        """Probe report with type breakdown."""
        probe_types = {"V_m": 10, "spikes": 5, "field": 1}
        report = jtfne.probe_report(
            n_probes=16,
            probe_types=probe_types,
        )
        assert report["n_probes"] == 16
        assert report["probe_types"] == probe_types

    def test_probe_report_json_safe(self):
        """Probe report should be JSON-safe."""
        report = jtfne.probe_report(
            n_probes=10,
            probe_types={"V_m": 10},
            metadata={"description": "test probes"},
        )
        json_str = json.dumps(report, allow_nan=False)
        assert isinstance(json_str, str)

    def test_asset_hashes_basic(self):
        """Create asset hashes for files."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create test files
            f1 = Path(tmpdir) / "file1.txt"
            f2 = Path(tmpdir) / "file2.txt"
            f1.write_text("content1")
            f2.write_text("content2")

            hashes = jtfne.asset_hashes({"file1": f1, "file2": f2})

            assert isinstance(hashes, dict)
            assert "file1" in hashes
            assert "file2" in hashes
            # SHA256 hashes are 64-char hex strings
            assert len(hashes["file1"]) == 64
            assert len(hashes["file2"]) == 64
            # Different content should have different hashes
            assert hashes["file1"] != hashes["file2"]

    def test_asset_hashes_json_safe(self):
        """Asset hashes should be JSON-safe."""
        with tempfile.TemporaryDirectory() as tmpdir:
            f1 = Path(tmpdir) / "test.txt"
            f1.write_text("test")
            hashes = jtfne.asset_hashes({"test": f1})
            json_str = json.dumps(hashes, allow_nan=False)
            assert isinstance(json_str, str)

    def test_output_bundles_in_api(self):
        """All output bundle functions should be in public API."""
        assert hasattr(jtfne, "validation_report")
        assert hasattr(jtfne, "probe_report")
        assert hasattr(jtfne, "asset_hashes")

    def test_validation_report_metadata(self):
        """Validation report metadata preservation."""
        meta = {
            "claim_level": "computational_scaffold",
        }
        report = jtfne.validation_report(
            config_valid=True,
            metadata=meta,
        )
        assert report["metadata"] == meta

    def test_probe_report_metadata(self):
        """Probe report metadata preservation."""
        meta = {"operator": "simulated_proxy", "status": "ok"}
        report = jtfne.probe_report(
            n_probes=5,
            metadata=meta,
        )
        assert report["metadata"] == meta

    def test_manifest_is_json_safe(self):
        """Existing manifest() function returns JSON-safe output."""
        cfg = jtfne.suite2_single_neuron_config(duration_ms=10, dt_ms=0.1)
        m = jtfne.manifest(cfg)
        json_str = json.dumps(m, allow_nan=False)
        assert isinstance(json_str, str)

    def test_manifest_contains_truth_gates(self):
        """Manifest should include truth gates from config."""
        cfg = jtfne.suite2_single_neuron_config()
        m = jtfne.manifest(cfg)
        assert "claim_level" in m
        assert "physical_amplitude_calibrated" in m
        assert m["physical_amplitude_calibrated"] is False


# --- selectors_v0329 ---
# v0.3.29 SelectorSpec.resolve() and Model.select() tests.
#
# SelectorSpec.resolve() uses strict AND semantics over neuron_table rows, strict
# key access (missing required field -> KeyError, never silent), preserves input
# order, returns int32 indices, and fails on empty match unless allow_empty=True.
# Model.select() is a thin non-mutating wrapper over the model's neuron_table.


def _table():
    """Minimal neuron table with two areas, two layers, mixed cell types."""
    return [
        {"neuron_id": 0, "area": "V1", "layer": "L4", "cell_type": "E"},
        {"neuron_id": 1, "area": "V1", "layer": "L4", "cell_type": "PV"},
        {"neuron_id": 2, "area": "V1", "layer": "L5", "cell_type": "E"},
        {"neuron_id": 3, "area": "V4", "layer": "L4", "cell_type": "E"},
    ]


def test_resolve_returns_int32_array():
    idx = SelectorSpec(area="V1").resolve(_table())
    assert idx.dtype == jnp.int32
    assert np.asarray(idx).tolist() == [0, 1, 2]


def test_resolve_and_semantics():
    """All specified fields must match (intersection, not union)."""
    idx = SelectorSpec(area="V1", layer="L4", cell_type="E").resolve(_table())
    assert np.asarray(idx).tolist() == [0]


def test_resolve_preserves_order():
    idx = SelectorSpec(cell_type="E").resolve(_table())
    assert np.asarray(idx).tolist() == [0, 2, 3]


def test_resolve_membership_sequence():
    """A sequence value matches by membership."""
    idx = SelectorSpec(cell_type=["E", "PV"]).resolve(_table())
    assert np.asarray(idx).tolist() == [0, 1, 2, 3]


def test_resolve_by_ids_matches_neuron_id():
    """ids select by neuron_id value, not row position."""
    idx = SelectorSpec(ids=(2, 3)).resolve(_table())
    assert np.asarray(idx).tolist() == [2, 3]


def test_resolve_empty_strict_raises():
    with pytest.raises(ValueError, match="matched no neurons"):
        SelectorSpec(cell_type="NOPE").resolve(_table())


def test_resolve_empty_allowed_returns_empty():
    idx = SelectorSpec(cell_type="NOPE").resolve(_table(), allow_empty=True)
    assert idx.dtype == jnp.int32
    assert int(idx.shape[0]) == 0


def test_resolve_missing_field_raises_keyerror():
    """A requested field absent from a row raises KeyError (never silent)."""
    rows = [{"neuron_id": 0, "area": "V1", "layer": "L4"}]  # no cell_type
    with pytest.raises(KeyError, match="cell_type"):
        SelectorSpec(cell_type="E").resolve(rows)


def test_model_select_wrapper():
    cfg = jtfne.suite2_four_celltype_config(seed=0)
    model = jtfne.construct(cfg)
    idx = model.select(cell_type="E")
    assert idx.dtype == jnp.int32
    table = model.neuron_table()
    for i in np.asarray(idx).tolist():
        assert table[i]["cell_type"] == "E"


def test_model_select_empty_strict_and_allow_empty():
    cfg = jtfne.suite2_four_celltype_config(seed=0)
    model = jtfne.construct(cfg)
    with pytest.raises(ValueError, match="matched no neurons"):
        model.select(cell_type="NOTACELL")
    empty = model.select(cell_type="NOTACELL", allow_empty=True)
    assert int(empty.shape[0]) == 0


def test_model_select_does_not_mutate():
    cfg = jtfne.suite2_four_celltype_config(seed=0)
    model = jtfne.construct(cfg)
    before = model.neuron_table()
    _ = model.select(cell_type="E")
    after = model.neuron_table()
    assert before == after


# --- schema_migration_v0342 ---
# v0.3.42 truth-gate schema migration + guard tests.
#
# Canonical schema:
#   claim_level: computational_scaffold
#   field_solver_status: linear_solver | pde_solver
#   field_claim_level: proxy_readout
#   physical_amplitude_calibrated: bool
#
# This is the designated *migration test*: it is the one place permitted to name the
# retired, pre-v0.4.x wording, checking that it never leaks into public docs/notebooks
# or a fresh manifest. Named as plain literals, not string concatenation -- this file
# only greps *other* files (docs/, artifacts/tutorials/) for these terms, never itself, so there
# is no reason to hide the literal here.
# Retired, pre-v0.4.x wording -- checked for absence in public docs/notebooks/manifests.
_OLD_AMP_KEY = "physical_amplitude_claim_allowed"
_OLD_SOLVER = "laminar_proxy_no_pde"
_OLD_CLAIM = "proxy_readout_only"
_OLD_TRUTH_MODE = "truth_mode"
_OLD_TRUTH_VALUE = "truth_safe_unverified"
RETIRED = (_OLD_AMP_KEY, _OLD_SOLVER, _OLD_CLAIM, _OLD_TRUTH_MODE, _OLD_TRUTH_VALUE)
REPO = Path(__file__).resolve().parent.parent


def test_migrate_schema_upgrades_legacy_keys():
    legacy = {
        _OLD_TRUTH_MODE: _OLD_TRUTH_VALUE,
        _OLD_AMP_KEY: False,
        "field_solver_status": _OLD_SOLVER,
        "field_claim_level": _OLD_CLAIM,
        "claim_level": "computational_scaffold",
    }
    new = jtfne.migrate_schema(legacy)
    assert _OLD_TRUTH_MODE not in new
    assert new["physical_amplitude_calibrated"] is False
    assert new["field_solver_status"] == "linear_solver"
    assert new["field_claim_level"] == "proxy_readout"
    assert new["claim_level"] == "computational_scaffold"


def test_migrate_schema_forces_amplitude_false():
    """Legacy True amplitude flags are clamped; scaffold never escalates."""
    assert jtfne.migrate_schema({_OLD_AMP_KEY: True})["physical_amplitude_calibrated"] is False
    assert jtfne.migrate_schema({_OLD_AMP_KEY: False})["physical_amplitude_calibrated"] is False


def test_fresh_manifest_uses_new_schema_and_no_retired_terms():
    cfg = jtfne.suite2_single_neuron_config(seed=0, duration_ms=40.0, dt_ms=0.1)
    model = jtfne.construct(cfg)
    manifest = model.manifest()
    blob = json.dumps(manifest)
    for term in RETIRED:
        assert term not in blob, f"retired term {term!r} leaked into manifest"
    truth = manifest.get("truth_boundary", manifest)
    assert truth.get("claim_level") == "computational_scaffold"
    assert truth.get("field_solver_status") in ("linear_solver", "pde_solver")
    assert truth.get("field_claim_level") == "proxy_readout"
    assert truth.get("physical_amplitude_calibrated") is False


def _tracked(patterns):
    """Tracked (committed) files matching git pathspecs; excludes generated/ignored output."""
    out = subprocess.check_output(
        ["git", "ls-files", *patterns], cwd=REPO, text=True
    ).splitlines()
    return [REPO / rel for rel in out if "docs/assets/" not in rel]


@pytest.mark.parametrize("term", RETIRED)
def test_no_retired_terms_in_public_docs(term):
    offenders = [str(p) for p in _tracked(["docs/**/*.md", "docs/*.md"]) if term in p.read_text(encoding="utf-8")]
    assert not offenders, f"retired term {term!r} present in docs: {offenders}"


@pytest.mark.parametrize("term", RETIRED)
def test_no_retired_terms_in_notebooks(term):
    offenders = [str(p) for p in _tracked(["artifacts/tutorials/**/*.ipynb"]) if term in p.read_text(encoding="utf-8")]
    assert not offenders, f"retired term {term!r} present in notebooks: {offenders}"
