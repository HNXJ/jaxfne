from __future__ import annotations

from pathlib import Path
from jaxfne import _hdp_adaptive, _hdp_family_kernel, hdp_rule
import jaxfne
import jaxfne.emitters as emitters
import jaxfne.presets as presets
from jaxfne.presets import CELL_TYPE_PRESETS
from jaxfne.tutorial_utils import make_cell_type_catalog
import json

def test_net_alias_points_to_model():
    import pytest

    import jaxfne as jtfne
    assert hasattr(jtfne, "Model")
    with pytest.warns(DeprecationWarning, match="Use Model instead"):
        assert hasattr(jtfne, "Net")
        assert jtfne.Net is jtfne.Model

def test_optimizer_not_root_alias_until_facade_exists():
    import jaxfne as jtfne
    assert not hasattr(jtfne, "Optimizer")
    assert "Optimizer" not in getattr(jtfne, "__all__", [])


def test_signature_defaults_objective_field_helpers():
    """Override-worthy knobs in objective/field helpers are now defaulted."""
    import jax.numpy as jnp
    import jaxfne as jtfne

    # rate_synchrony_targets: canonical balanced/async defaults (10 Hz, kappa 0).
    obj = jtfne.rate_synchrony_targets()
    assert obj.name == "rate_synchrony_targets"

    # construct_source_tensor: default mode is the standard membrane-current proxy.
    src, meta = jtfne.construct_source_tensor(total_membrane_current=jnp.ones((6, 4)))
    assert meta["mode"] == "total_membrane_current_proxy"
    assert src.shape == (6, 4)

    # probe_laminar_modes: default extracts the full proxy set.
    positions = jnp.linspace(0.0, 1.0, 8)[:, None] * jnp.ones((8, 3))
    fo = jtfne.project_laminar_sources(jnp.ones((12, 8)), positions)
    out = jtfne.probe_laminar_modes(fo)
    proxy_keys = {k for k in out if k.endswith("_proxy")}
    assert {"source_proxy", "phi_e_proxy", "csd_proxy", "lfp_proxy"} <= proxy_keys


def test_net_config_deprecation_wording_unscheduled():
    import warnings
    import jaxfne as jtfne
    from jaxfne.public_surface import COMPATIBILITY_DEPRECATIONS

    expected = "deprecated compatibility alias (retained; removal unscheduled)"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        _ = getattr(jtfne, "Net")

    dep_messages = [str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)]
    assert any(expected in msg for msg in dep_messages), f"Expected '{expected}' in {dep_messages}"
    assert all("0.4.14" not in msg and "0.6.0" not in msg for msg in dep_messages)

    for key in ("Net", "Config"):
        msg = COMPATIBILITY_DEPRECATIONS[key]
        assert expected in msg
        assert "0.4.14" not in msg and "0.6.0" not in msg
        assert key in jtfne.__all__

    for fn in (jtfne.load_neuronal_tensor, jtfne.construct_neuronal_tensor):
        doc = fn.__doc__ or ""
        assert "retained; removal unscheduled" in doc
        assert "0.4.14" not in doc and "0.6.0" not in doc


# --- Consolidated from tests/test_py_typed_marker.py ---



def test_py_typed_marker_present() -> None:
    root = Path(__file__).resolve().parents[1]
    assert (root / "jaxfne" / "py.typed").is_file()


# --- Consolidated from tests/test_workflow_route.py ---



def test_task_router_routes_end_to_end_science_to_workflow_skill():
    context = Path("artifacts/context.md").read_text(encoding="utf-8")

    assert "## Task router (canonical)" in context
    router_section = context.split("## Task router (canonical)", 1)[1]
    assert "artifacts/control/skills/jaxfne-workflow/SKILL.md" in router_section, (
        "Task router must send end-to-end scientific tasks to jaxfne-workflow"
    )


# --- Consolidated from tests/test_hdp_rule_public_names.py ---



def test_bind_theta_to_plant_is_public_alias():
    assert callable(hdp_rule.bind_theta_to_plant)
    assert hdp_rule.bind_theta_to_plant is _hdp_adaptive.bind_theta_to_plant


def test_apply_registered_rule_update_is_public_alias():
    assert callable(hdp_rule.apply_registered_rule_update)
    assert hdp_rule.apply_registered_rule_update is _hdp_family_kernel.apply_registered_rule_update


# --- Consolidated from tests/test_package_version_alignment.py ---




def _read_pyproject_version() -> str:
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    text = pyproject.read_text(encoding="utf-8")
    in_project = False
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("[") and line.endswith("]"):
            in_project = (line == "[project]")
            continue
        if in_project and line.startswith("version"):
            _, _, rhs = line.partition("=")
            return rhs.strip().strip('"').strip("'")
    raise AssertionError("project.version not found in pyproject.toml")


def test_pyproject_version_matches_runtime_version():
    assert _read_pyproject_version() == jaxfne.__version__


# --- Consolidated from tests/test_cell_type_sign_catalogs.py ---



def test_emitters_name_is_the_presets_table():
    assert emitters.CELL_TYPE_SIGN is presets.CELL_TYPE_SIGN


def test_presets_signs_equal_table():
    assert CELL_TYPE_PRESETS, "fixture must build entries"
    for name, preset in CELL_TYPE_PRESETS.items():
        assert preset["sign"] == presets.CELL_TYPE_SIGN[preset["label"]], name


def test_tutorial_catalog_signs_equal_table():
    catalog = make_cell_type_catalog()
    assert catalog, "fixture must build entries"
    for label, preset in catalog.items():
        assert preset.sign == presets.CELL_TYPE_SIGN[label], label


def test_flipped_table_entry_changes_tutorial_catalog(monkeypatch):
    before = make_cell_type_catalog()["E"].sign
    monkeypatch.setitem(presets.CELL_TYPE_SIGN, "E", -1.0)
    after = make_cell_type_catalog()["E"].sign
    assert before == 1.0
    assert after == -1.0


# --- Consolidated from tests/test_v0417_a_capability_audit.py ---


AUDIT = Path("artifacts/audit/v0417_a_capability_audit.json")
BASELINE_SHA = "15f32b3a885dae0d84cb0163bc47c153302898c4"


def test_frozen_capability_audit_baseline_and_status():
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    assert audit["status"] == "FROZEN"
    assert audit["baseline"]["commit"] == BASELINE_SHA
    assert audit["baseline"]["version"] == "0.4.16"


def test_frozen_capability_audit_panel_counts():
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    totals = audit["panel_readiness_map"]["totals"]
    assert sum(totals.values()) == len(audit["panels"])
    assert totals["BLOCKED"] >= 4
    assert audit["figure_6_frozen_ladder"]["closed_HDP_loop"] == "unresolved"


def test_frozen_capability_audit_figure4_eeg_meg_not_ready():
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    fig4 = [p for p in audit["panels"] if p["figure"] == 4]
    eeg = next(p for p in fig4 if p["panel"] == "4C")
    meg = next(p for p in fig4 if p["panel"] == "4D")
    assert eeg["status"] == "ANALYSIS_ONLY"
    assert meg["status"] == "ANALYSIS_ONLY"
    calibrated = [p for p in fig4 if p["status"] == "NEEDS_NEW_SCIENCE"]
    assert any(p["panel"] in ("4G", "4H") for p in calibrated)


def test_minimal_delta_excludes_w3_closed_loop():
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    excluded = audit["explicitly_not_in_minimal_delta"]
    assert any("W3 closed-loop" in x for x in excluded)
    assert any("W3c" in x for x in excluded)
