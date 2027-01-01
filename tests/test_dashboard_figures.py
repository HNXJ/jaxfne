"""scripts/build_dashboard_figures.py: light and dark copies of each chart, drawn independently."""

import importlib.util
import json
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "build_dashboard_figures.py"
DATA = REPO / "dashboard" / "data" / "replications.json"


def load_script():
    spec = importlib.util.spec_from_file_location("build_dashboard_figures_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def first_chart():
    doc = json.loads(DATA.read_text(encoding="utf-8"))
    charts = [c for p in doc["papers"] for c in p.get("charts", [])]
    assert charts, "fixture must have a chart"
    return charts[0]


def test_every_chart_has_a_light_and_a_dark_name():
    mod = load_script()
    doc = json.loads(DATA.read_text(encoding="utf-8"))
    names = [(name, dark) for name, _, dark in mod.charts(doc)]
    assert names, "fixture must have charts"
    light = {n[: -len(".png")] for n, d in names if not d}
    dark = {n[: -len(".dark.png")] for n, d in names if d}
    assert light == dark


def test_chart_hash_ignores_receipt_digests_and_follows_drawn_values():
    mod = load_script()
    chart = first_chart()
    base = mod.chart_hash(chart)
    with_digest = json.loads(json.dumps(chart))
    assert "test_receipt" not in with_digest, "fixture key must be new"
    with_digest["test_receipt"] = [{"path": "x.json", "sha256": "0" * 64}]
    without_digest = json.loads(json.dumps(with_digest))
    del without_digest["test_receipt"][0]["sha256"]
    assert mod.chart_hash(with_digest) == mod.chart_hash(without_digest)
    assert mod.chart_hash(without_digest) != base, "fixture must change a drawn value"


def test_a_dark_draw_does_not_restyle_the_next_light_draw(tmp_path):
    mod = load_script()
    chart = first_chart()
    mod.draw(chart, tmp_path / "light_first.png")
    mod.draw(chart, tmp_path / "dark.png", dark=True)
    mod.draw(chart, tmp_path / "light_after.png")
    first = (tmp_path / "light_first.png").read_bytes()
    assert first != (tmp_path / "dark.png").read_bytes(), "fixture must draw a different dark figure"
    assert (tmp_path / "light_after.png").read_bytes() == first


_PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16


def _sample_doc(paper_id="p1", chart_id="c1", kind="lines", refs=None):
    chart = {
        "id": chart_id,
        "title": "Sample",
        "kind": kind,
        "x": {"label": "x"},
        "y": {"label": "y"},
        "traces": [{"name": "t", "x": [0, 1], "y": [1, 2]}],
        "refs": refs or [],
    }
    if kind == "bars":
        chart["categories"] = ["a", "b"]
    return {"papers": [{"id": paper_id, "charts": [chart]}]}


def _setup_check_env(mod, monkeypatch, tmp_path, doc=None, write_pngs=True, manifest=None):
    doc = _sample_doc() if doc is None else doc
    data_path = tmp_path / "replications.json"
    figures_dir = tmp_path / "figures"
    figures_dir.mkdir(exist_ok=True)
    manifest_path = figures_dir / "manifest.json"
    data_path.write_text(json.dumps(doc), encoding="utf-8")
    want = {name: mod.chart_hash(chart) for name, chart, _ in mod.charts(doc)}
    if write_pngs:
        for name in want:
            (figures_dir / name).write_bytes(_PNG_BYTES)
    manifest_obj = want if manifest is None else manifest
    manifest_path.write_text(json.dumps(manifest_obj), encoding="utf-8")
    monkeypatch.setattr(mod, "DATA", data_path)
    monkeypatch.setattr(mod, "FIGURES", figures_dir)
    monkeypatch.setattr(mod, "MANIFEST", manifest_path)
    return data_path, figures_dir, manifest_path, doc, want


@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
def test_chart_hash_rejects_nan_and_infinity(bad_val):
    mod = load_script()
    with pytest.raises(ValueError):
        mod.chart_hash({"id": "c1", "traces": [{"y": [bad_val]}]})


@pytest.mark.parametrize("bad_id", ["", ".", "..", "a/b", "a\\b", "a\x00b"])
def test_charts_rejects_path_traversal_ids(bad_id):
    mod = load_script()
    with pytest.raises(ValueError):
        list(mod.charts(_sample_doc(paper_id=bad_id)))
    with pytest.raises(ValueError):
        list(mod.charts(_sample_doc(chart_id=bad_id)))


def test_charts_rejects_duplicate_output_stems():
    mod = load_script()
    doc = {
        "papers": [
            {"id": "a", "charts": [{"id": "b-c"}, {"id": "b-c"}]},
        ]
    }
    with pytest.raises(ValueError, match="duplicate"):
        list(mod.charts(doc))


def test_draw_rejects_unknown_chart_kind_and_unknown_ref_kind(tmp_path):
    mod = load_script()
    bad_chart = _sample_doc(kind="scatter")["papers"][0]["charts"][0]
    with pytest.raises(ValueError, match="chart kind"):
        mod.draw(bad_chart, tmp_path / "out.png")
    bad_ref_chart = _sample_doc(refs=[{"kind": "vline", "x": 0.5}])["papers"][0]["charts"][0]
    with pytest.raises(ValueError, match="ref kind"):
        mod.draw(bad_ref_chart, tmp_path / "out.png")


def test_check_accepts_fresh_valid_png_fixture(monkeypatch, tmp_path):
    mod = load_script()
    _, _, _, doc, _ = _setup_check_env(mod, monkeypatch, tmp_path)
    assert mod.check(doc) == 0


@pytest.mark.parametrize(
    ("raw_bytes", "msg"),
    [
        (b"\xff\xfe", "cannot read"),
        (b"{bad", "cannot read"),
        (b'{"p1-c1.png": NaN}', "invalid JSON constant"),
        (b'{"p1-c1.png": Infinity}', "invalid JSON constant"),
        (b'{"p1-c1.png": "a", "p1-c1.png": "b"}', "duplicate JSON key"),
        (b"[]", "must be a JSON object"),
        (b"null", "must be a JSON object"),
    ],
)
def test_check_rejects_malformed_manifest(monkeypatch, tmp_path, capsys, raw_bytes, msg):
    mod = load_script()
    _, _, manifest_path, doc, _ = _setup_check_env(mod, monkeypatch, tmp_path)
    manifest_path.write_bytes(raw_bytes)
    assert mod.check(doc) == 1
    assert msg in capsys.readouterr().err


@pytest.mark.parametrize(
    "raw_bytes",
    [
        b"\xff\xfe",
        b"{bad",
        b'{"papers": NaN}',
        b'{"papers": [], "papers": []}',
        b"[]",
        b'{"papers": {}}',
    ],
)
def test_main_check_rejects_malformed_data(monkeypatch, tmp_path, raw_bytes):
    mod = load_script()
    data_path, _, _, _, _ = _setup_check_env(mod, monkeypatch, tmp_path)
    data_path.write_bytes(raw_bytes)
    assert mod.main(["--check"]) == 1


def test_check_rejects_rogue_null_and_empty_chart_set(monkeypatch, tmp_path):
    mod = load_script()
    _, _, manifest_path, doc, want = _setup_check_env(mod, monkeypatch, tmp_path)
    rogue = dict(want)
    rogue["rogue.png"] = None
    manifest_path.write_text(json.dumps(rogue), encoding="utf-8")
    assert mod.check(doc) == 1

    null_hash = dict(want)
    first_name = next(iter(null_hash))
    null_hash[first_name] = None
    manifest_path.write_text(json.dumps(null_hash), encoding="utf-8")
    assert mod.check(doc) == 1

    manifest_path.write_text("{}", encoding="utf-8")
    assert mod.check({"papers": []}) == 1


def test_check_rejects_corrupt_empty_symlink_and_extra_pngs(monkeypatch, tmp_path):
    mod = load_script()
    _, figures_dir, _, doc, want = _setup_check_env(mod, monkeypatch, tmp_path)
    target = figures_dir / next(iter(want))

    # Empty PNG
    target.write_bytes(b"")
    assert mod.check(doc) == 1

    # Signature only (truncated)
    target.write_bytes(b"\x89PNG\r\n\x1a\n")
    assert mod.check(doc) == 1

    # Non-PNG bytes
    target.write_bytes(b"not a png at all!!")
    assert mod.check(doc) == 1

    # Symlink PNG
    real_png = tmp_path / "real.png"
    real_png.write_bytes(_PNG_BYTES)
    target.unlink()
    target.symlink_to(real_png)
    assert mod.check(doc) == 1

    # Restore valid PNG, add unrecorded extra PNG
    target.unlink()
    target.write_bytes(_PNG_BYTES)
    (figures_dir / "extra.png").write_bytes(_PNG_BYTES)
    assert mod.check(doc) == 1
    (figures_dir / "extra.png").unlink()

    # Broken symlink PNG
    (figures_dir / "broken.png").symlink_to(tmp_path / "missing.png")
    assert mod.check(doc) == 1


def test_main_writes_manifest_with_ensure_ascii_false(monkeypatch, tmp_path):
    mod = load_script()
    doc = _sample_doc(paper_id="caf\u00e9", chart_id="c1")
    data_path = tmp_path / "replications.json"
    figures_dir = tmp_path / "figures"
    manifest_path = figures_dir / "manifest.json"
    data_path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(mod, "DATA", data_path)
    monkeypatch.setattr(mod, "FIGURES", figures_dir)
    monkeypatch.setattr(mod, "MANIFEST", manifest_path)
    assert mod.main([]) == 0
    raw = manifest_path.read_text(encoding="utf-8")
    assert "caf\u00e9-c1.png" in raw
    assert "\\u00e9" not in raw
