"""Guard for the curated agent API catalog.

`internal_docs/JAXFNE_AGENT_API_CATALOG.md` is a curated lookup table that exists
to stop agents from rediscovering / hand-rolling package-native jaxfne functions
(especially the spectrolaminar pipeline). These checks keep it small, honest,
and free of the wording pitfalls it is meant to prevent.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CATALOG = REPO_ROOT / "internal_docs" / "JAXFNE_AGENT_API_CATALOG.md"

pytestmark = pytest.mark.data_gated

SPECTRO_REQUIRED = [
    "make_laminar_column_config",
    "build_laminar_column",
    "simulate_laminar_trials",
    "spectrolaminar_from_trials",
    "summarize_spectrolaminar_similarity",
    "spectrolaminar_suite_3panel",
]

FORBIDDEN_LIKE = ["lfp_like", "csd_like", "eeg_like", "meg_like"]


@pytest.fixture(scope="module")
def text() -> str:
    # internal_docs/ is gitignored (internal-only artifact), so the catalog is
    # absent in clean checkouts / CI. Skip rather than fail when it is not present.
    # The catalog is hand-curated; no repo script generates it.
    if not CATALOG.exists():
        pytest.skip(f"internal catalog not present (gitignored, hand-curated, no repo generator): {CATALOG}")
    return CATALOG.read_text(encoding="utf-8")


def _api_rows(text: str) -> list[str]:
    # An API row is a markdown table row whose first cell is a `code` token.
    return [ln for ln in text.splitlines() if re.match(r"^\|\s*`", ln)]


def test_catalog_exists(text):
    assert text.strip()


def test_at_most_100_api_rows(text):
    rows = _api_rows(text)
    assert 0 < len(rows) <= 100, f"expected 1..100 API rows, got {len(rows)}"


def test_contains_spectrolaminar_pipeline(text):
    for fn in SPECTRO_REQUIRED:
        assert fn in text, f"spectrolaminar pipeline fn {fn!r} missing from catalog"


def test_canonical_import_present(text):
    assert "import jaxfne as jtfne" in text


def test_no_like_labels(text):
    lowered = text.lower()
    hits = [tok for tok in FORBIDDEN_LIKE if tok in lowered]
    assert not hits, f"forbidden *_like labels present: {hits}"


def test_no_hardcoded_local_path(text):
    for needle in ("/Users/hamednejat", "/workspace/main"):
        assert needle not in text, f"hardcoded local path {needle!r} present in catalog"


def test_runtime_capability_catalog_reproducible():
    """Clean-checkout / installed-wheel capability discovery requires no gitignored catalog."""
    from jaxfne.public_surface import (
        PUBLIC_EXPORTS,
        capability_catalog_diagnostics,
        discover_capabilities,
        render_capability_catalog_markdown,
    )

    diag = capability_catalog_diagnostics(include_advanced=True)
    cat = diag["entries"]
    viz_available = bool(diag["availability"]["viz_available"])
    root_names = {r["name"] for r in cat if r["root_export"]}
    assert root_names == set(PUBLIC_EXPORTS)
    assert len(PUBLIC_EXPORTS) == 210
    assert len(cat) == 407

    for fn in SPECTRO_REQUIRED:
        hits = discover_capabilities(fn)
        assert any(h["name"] == fn for h in hits), f"missing {fn} from runtime discovery"
        if fn == "spectrolaminar_suite_3panel":
            match = next(h for h in hits if h["name"] == fn)
            assert match["available"] is viz_available

    md = render_capability_catalog_markdown(include_advanced=False)
    lowered = md.lower()
    assert not any(tok in lowered for tok in FORBIDDEN_LIKE)
    assert "discover_capabilities" not in md  # helper is on public_surface, not root __all__


def test_capability_catalog_excludes_imported_external_callables(monkeypatch):
    """Only symbols owned by jaxfne/jaxfne.* belong in capability_catalog()."""
    import importlib
    import math
    import pathlib

    import jaxfne.tutorial_utils as tu
    from jaxfne.public_surface import _is_jaxfne_owned, capability_catalog

    cat = capability_catalog(include_advanced=True)
    for row in cat:
        if not row.get("available", True):
            continue
        mod = importlib.import_module(row["module"]) if row["module"] else importlib.import_module("jaxfne")
        obj = getattr(mod, row["name"], None)
        if obj is not None and not row["root_export"]:
            assert _is_jaxfne_owned(obj), f"leaked external symbol {row['name']!r} from {row['module']!r}"

    monkeypatch.setattr(tu, "_test_external_sin", math.sin, raising=False)
    monkeypatch.setattr(tu, "Path", pathlib.Path, raising=False)
    if hasattr(tu, "__all__"):
        monkeypatch.setattr(tu, "__all__", [*tu.__all__, "Path", "_test_external_sin"])
    names = {r["name"] for r in capability_catalog(include_advanced=True)}
    assert "Path" not in names and "_test_external_sin" not in names


def test_capability_catalog_optional_vs_required_module_errors(monkeypatch):
    """Optional extras report ImportError skips; non-ImportError and required module errors fail loudly."""
    import importlib

    from jaxfne.public_surface import capability_catalog, capability_catalog_diagnostics

    real_import = importlib.import_module

    def opt_missing(name, package=None):
        if name == "jaxfne.vis.tutorial_panels":
            raise ImportError("matplotlib not installed")
        return real_import(name, package=package)

    monkeypatch.setattr(importlib, "import_module", opt_missing)
    diag = capability_catalog_diagnostics(include_advanced=True)
    assert diag["entries"]
    assert diag["skipped_optional_modules"] == [
        {
            "module": "jaxfne.vis.tutorial_panels",
            "extra": "viz",
            "error": "matplotlib not installed",
        }
    ]

    def opt_runtime_err(name, package=None):
        if name == "jaxfne.vis.tutorial_panels":
            raise RuntimeError("unexpected bug in optional module")
        return real_import(name, package=package)

    monkeypatch.setattr(importlib, "import_module", opt_runtime_err)
    with pytest.raises(RuntimeError, match="unexpected bug"):
        capability_catalog_diagnostics(include_advanced=True)

    def req_missing(name, package=None):
        if name == "jaxfne.multiscale":
            raise ImportError("broken core submodule")
        return real_import(name, package=package)

    monkeypatch.setattr(importlib, "import_module", req_missing)
    with pytest.raises(ImportError, match="broken core submodule"):
        capability_catalog(include_advanced=True)


def test_capability_catalog_optional_viz_root_exports_without_matplotlib(monkeypatch):
    """Base installs without [viz] keep 210 PUBLIC_EXPORTS and report explicit diagnostics."""
    import importlib

    import jaxfne as jtfne
    from jaxfne.public_surface import PUBLIC_EXPORTS, capability_catalog_diagnostics

    for attr in ("vis", "visualize", "plot_raster", "plot_stdp_adaptation_suite", "plot_spectrolaminar_suite"):
        if attr in jtfne.__dict__:
            monkeypatch.delitem(jtfne.__dict__, attr, raising=False)

    real_import = importlib.import_module

    def missing_matplotlib(name, package=None):
        if name in (".vis", ".vis.visualize", "jaxfne.vis", "jaxfne.vis.visualize", "jaxfne.vis.tutorial_panels"):
            raise ModuleNotFoundError("No module named 'matplotlib'")
        return real_import(name, package=package)

    monkeypatch.setattr(importlib, "import_module", missing_matplotlib)
    diag = capability_catalog_diagnostics(include_advanced=True)
    entries = diag["entries"]
    root_names = {r["name"] for r in entries if r["root_export"]}
    assert root_names == set(PUBLIC_EXPORTS)
    assert len(PUBLIC_EXPORTS) == 210

    expected_unavail = {
        "plot_raster",
        "plot_spectrolaminar_suite",
        "plot_stdp_adaptation_suite",
        "vis",
        "activity_trace_suite",
        "spectrolaminar_suite_3panel",
        "visualize_laminar_column_3d",
    }
    assert {x["name"] for x in diag["unavailable_optional_exports"]} == expected_unavail
    assert all(x["extra"] == "viz" for x in diag["unavailable_optional_exports"])
    assert diag["skipped_optional_modules"] == [
        {
            "module": "jaxfne.vis.tutorial_panels",
            "extra": "viz",
            "error": "No module named 'matplotlib'",
        }
    ]
    assert diag["availability"]["base_ready"] is True
    assert diag["availability"]["viz_available"] is False
    assert diag["availability"]["unavailable_count"] == len(expected_unavail)

    for row in entries:
        if row["name"] in expected_unavail:
            assert row["available"] is False
            assert row["optional_extra"] == "viz"
        else:
            assert row["available"] is True

    def runtime_err_on_viz(name, package=None):
        if name in (".vis", "jaxfne.vis"):
            raise RuntimeError("broken viz implementation")
        return real_import(name, package=package)

    monkeypatch.setattr(importlib, "import_module", runtime_err_on_viz)
    with pytest.raises(RuntimeError, match="broken viz implementation"):
        capability_catalog_diagnostics(include_advanced=True)


def test_capability_catalog_excludes_internal_and_deprecated_helpers():
    """Capability discovery never advertises private, deprecated, or internal tutorial helpers."""
    from jaxfne.public_surface import (
        PUBLIC_EXPORTS,
        _EXPERIMENTAL_INTERNAL,
        capability_catalog_diagnostics,
    )

    diag = capability_catalog_diagnostics(include_advanced=True)
    cat = diag["entries"]
    viz_available = bool(diag["availability"]["viz_available"])
    names = {r["name"] for r in cat}
    by_name = {r["name"]: r for r in cat}
    assert all(not n.startswith("_") for n in names), [n for n in names if n.startswith("_")]
    assert names.isdisjoint(_EXPERIMENTAL_INTERNAL), sorted(names & _EXPERIMENTAL_INTERNAL)
    forbidden = {
        "_make_field_solution_report",
        "save_png",
        "hh_reference_trace_jaxley",
        "make_izhikevich_control_panel",
        "collect_izhikevich_control",
        "display_run_summary",
        "LegacyMultiAreaSpectrolaminarObjective",
        "teaching_control_spectrolaminar_resonance_source",
    }
    leaked = sorted(forbidden & names)
    assert not leaked, f"internal/deprecated helpers leaked into capability_catalog: {leaked}"
    assert set(PUBLIC_EXPORTS).issubset(names)
    for fn in SPECTRO_REQUIRED:
        assert fn in names
        if fn == "spectrolaminar_suite_3panel":
            assert by_name[fn]["available"] is viz_available
