"""Figures 1–7 cross-figure audit tests."""

from __future__ import annotations

import subprocess
import os
import sys
from pathlib import Path

from scripts.internal.publication.cross_figure_audit import (
    load_cross_figure_audit,
    run_cross_figure_audit,
    validate_cross_figure_audit,
)

_SCRIPT_REPO_ROOT = Path(__file__).resolve().parents[1]

ROOT = Path(__file__).resolve().parents[1]
GENERATOR = ROOT / "scripts" / "publication_figures" / "figures_1_7_cross_audit.py"


def test_cross_audit_logic_passes():
    audit = run_cross_figure_audit()
    assert audit["status"] == "PASSED"
    assert audit["frozen_scientific_boundaries"]["W3b_unresolved_not_negative"] is True
    assert audit["checks"]["main_figure_evidence_set_complete"] is True


def test_cross_audit_generator():
    result = subprocess.run(
        [sys.executable, str(GENERATOR)],
        env={**os.environ, "PYTHONPATH": str(_SCRIPT_REPO_ROOT), "PYTHONIOENCODING": "utf-8"},
        cwd=GENERATOR.parent,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert result.returncode == 0, result.stderr or result.stdout
    validate_cross_figure_audit()
    audit = load_cross_figure_audit()
    assert audit["next_checkpoint"] == "publication_reconstruction"
    assert len(audit["figure_provenance"]) == 7


def test_run_polish_write_json_strict_refuses_frozen_drift(tmp_path, monkeypatch):
    import importlib.util
    import json

    import numpy as np
    import pytest

    pub_dir = ROOT / "scripts" / "publication_figures"
    polish_dir = pub_dir / "polish"
    for d in (pub_dir, polish_dir):
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))
    import _pub_figure_common as pfc

    spec = importlib.util.spec_from_file_location(
        "run_polish_under_test", pub_dir / "polish" / "run_polish.py"
    )
    run_polish = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(run_polish)

    monkeypatch.setattr(pfc, "_REPO_ROOT", tmp_path)
    monkeypatch.setattr(pfc, "_frozen_path_set", lambda: frozenset({"frozen.json"}))

    frozen = tmp_path / "frozen.json"
    frozen.write_text(json.dumps({"metric": 1.0}, indent=2) + "\n", encoding="utf-8")

    # 1. Drift on a frozen path must raise RuntimeError and preserve existing bytes.
    with pytest.raises(RuntimeError, match="frozen artifact drift"):
        run_polish.write_json_strict(frozen, {"metric": 2.0})
    assert json.loads(frozen.read_text(encoding="utf-8")) == {"metric": 1.0}

    # 2. Identical value expressed with a numpy scalar must pass silently.
    run_polish.write_json_strict(frozen, {"metric": np.float64(1.0)})
    assert json.loads(frozen.read_text(encoding="utf-8")) == {"metric": 1.0}

    # 3. Unfrozen path serializes numpy arrays and sets via _json_default.
    unfrozen = tmp_path / "unfrozen.json"
    run_polish.write_json_strict(unfrozen, {"arr": np.array([1, 2]), "s": {2, 1}})
    assert json.loads(unfrozen.read_text(encoding="utf-8")) == {"arr": [1, 2], "s": [1, 2]}
