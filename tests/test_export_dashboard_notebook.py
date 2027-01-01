"""scripts/export_dashboard_notebook.py: figures re-encoded as WebP, code hidden, error outputs refused."""

import base64
import io
import json

import nbformat
import pytest
from PIL import Image

from scripts import export_dashboard_notebook as exp


def _png_b64():
    buf = io.BytesIO()
    Image.new("RGB", (40, 30), (200, 30, 30)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _notebook(tmp_path, error=False, figure=True):
    nb = nbformat.v4.new_notebook()
    nb.cells.append(nbformat.v4.new_markdown_cell("# Suite title\nmore"))
    cell = nbformat.v4.new_code_cell("secret_code_line = 1")
    if figure:
        cell.outputs.append(nbformat.v4.new_output("display_data", data={"image/png": _png_b64()}))
    if error:
        cell.outputs.append(nbformat.v4.new_output("error", ename="NameError", evalue="plt", traceback=[]))
    nb.cells.append(cell)
    path = tmp_path / "nb.ipynb"
    nbformat.write(nb, path)
    return path


def test_export_shows_code_and_reencodes_figures(tmp_path):
    html, n = exp.export(_notebook(tmp_path))
    assert n == 1, "fixture: one figure"
    assert "data:image/webp;base64," in html
    assert "data:image/png" not in html
    assert "secret_code_line" in html
    assert "<title>Suite title</title>" in html


def test_export_hide_code_keeps_outputs_only(tmp_path):
    html, n = exp.export(_notebook(tmp_path), show_code=False)
    assert n == 1, "fixture: one figure"
    assert "secret_code_line" not in html


@pytest.mark.parametrize("kw", [{"error": True}, {"figure": False}])
def test_export_refuses_error_or_empty_notebook(tmp_path, kw):
    with pytest.raises(SystemExit):
        exp.export(_notebook(tmp_path, **kw))


def test_main_upserts_one_sorted_row(tmp_path, monkeypatch):
    monkeypatch.setattr(exp, "OUT", tmp_path / "out")
    nb = _notebook(tmp_path)
    common = ["--title", "T", "--paper", "P", "--data", "D"]
    assert exp.main([str(nb), "--slug", "zeta", *common]) == 0
    assert exp.main([str(nb), "--slug", "alpha", *common]) == 0
    assert exp.main([str(nb), "--slug", "zeta", *common]) == 0
    rows = json.loads((tmp_path / "out" / "index.json").read_text(encoding="utf-8"))["notebooks"]
    assert [r["slug"] for r in rows] == ["alpha", "zeta"]
    assert rows[0]["panels"] == 1 and rows[0]["html"] == "alpha.html"
    assert exp.main([str(_notebook(tmp_path, error=True)), "--slug", "bad", *common]) == 1
    assert not (tmp_path / "out" / "bad.html").exists()


def test_exported_dashboard_notebooks_contain_no_local_home_paths():
    nb_dir = exp.OUT
    if not nb_dir.exists():
        pytest.skip("dashboard/notebooks not present")
    leaks = []
    for html_path in sorted(nb_dir.glob("*.html")):
        text = html_path.read_text(encoding="utf-8", errors="replace")
        if "/home/hamm" in text or "/Users/hamednejat" in text:
            leaks.append(html_path.name)
    assert not leaks, f"Local home path leaked into exported dashboard HTML: {leaks}"


def test_export_sanitizes_local_home_paths_while_preserving_warnings(tmp_path):
    nb = nbformat.v4.new_notebook()
    nb.cells.append(nbformat.v4.new_markdown_cell("# Warning sanitization\n"))
    cell = nbformat.v4.new_code_cell("x = 1")
    cell.outputs.append(
        nbformat.v4.new_output(
            "stream",
            name="stderr",
            text="/home/alice/.venvs/py315/lib/python3.15/site-packages/jax/_src/numpy/array_methods.py:125: "
            "UserWarning: Explicitly requested dtype float64 requested in astype is not available.\n",
        )
    )
    cell.outputs.append(nbformat.v4.new_output("display_data", data={"image/png": _png_b64()}))
    nb.cells.append(cell)
    path = tmp_path / "warn_nb.ipynb"
    nbformat.write(nb, path)

    html, n = exp.export(path)
    assert n == 1
    assert "/home/alice" not in html
    assert "&lt;venv&gt;/site-packages/jax/_src/numpy/array_methods.py" in html or "<venv>/site-packages/jax/_src/numpy/array_methods.py" in html
    assert "UserWarning: Explicitly requested dtype float64" in html


def test_export_escapes_html_title_and_handles_empty_markdown(tmp_path):
    nb = nbformat.v4.new_notebook()
    nb.cells.append(nbformat.v4.new_markdown_cell(""))
    nb.cells.append(nbformat.v4.new_markdown_cell("# A <script>x</script> & B\n"))
    cell = nbformat.v4.new_code_cell("x = 1")
    cell.outputs.append(nbformat.v4.new_output("display_data", data={"image/png": _png_b64()}))
    nb.cells.append(cell)
    path = tmp_path / "esc.ipynb"
    nbformat.write(nb, path)

    out_html, n = exp.export(path)
    assert n == 1
    assert "<title>A &lt;script&gt;x&lt;/script&gt; &amp; B</title>" in out_html
    assert "<title>A <script>" not in out_html


@pytest.mark.parametrize(
    "raw",
    [
        '{"notebooks": [], "bad": NaN}',
        '{"notebooks": [], "notebooks": []}',
        "[]",
    ],
)
def test_main_rejects_bad_index_json(tmp_path, monkeypatch, raw):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "index.json").write_text(raw, encoding="utf-8")
    monkeypatch.setattr(exp, "OUT", out_dir)
    nb = _notebook(tmp_path)
    with pytest.raises(ValueError):
        exp.main([str(nb), "--slug", "s", "--title", "T", "--paper", "P", "--data", "D"])
