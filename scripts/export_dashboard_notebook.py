"""Export one executed replication notebook to the dashboard's Notebooks tab.

Writes ``dashboard/notebooks/<slug>.html`` (code and outputs; ``--hide-code`` keeps outputs only) and
upserts the notebook's row in ``dashboard/notebooks/index.json``. Embedded PNG
figures are re-encoded as WebP (quality 82) to keep the page small. Rows are
sorted by slug and carry no timestamp, so the same inputs give the same bytes.

    python scripts/export_dashboard_notebook.py EXECUTED.ipynb --slug caminos-plos-2026 \
        --title "..." --paper "..." --data "F:/warehouse/caminos (figP_out, plosr_7f7a660e)"

Exit codes: 0 written, 1 the notebook holds an error output or no figure, 2 usage.
"""

from __future__ import annotations

import argparse
import base64
import html as _html
import io
import json
import pathlib
import re
import subprocess
import sys

import nbformat
from nbconvert import HTMLExporter
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "dashboard" / "notebooks"
PNG_URI = re.compile(r'src="data:image/png;base64,([A-Za-z0-9+/=\s]+)"')
WEBP_QUALITY = 82
_VENV_SITE_RE = re.compile(r"/(?:home|Users)/[^/\s\"'<>]+/\.venvs/[^/\s\"'<>]+/lib/python[^/\s\"'<>]+/site-packages/")
_REPO_PREFIX_RE = re.compile(r"/(?:home|Users)/[^/\s\"'<>]+/(?:\.cache/claude-tmp/_wt/[^/\s\"'<>]+|workspace/[^/\s\"'<>]+)/")
_HOME_PREFIX_RE = re.compile(r"/(?:home|Users)/[^/\s\"'<>]+/")
# The basic template carries no page shell or CSS; this shell keeps the page light and readable.
PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
body {{ margin: 0 auto; max-width: 1100px; padding: 16px; background: #fff; color: #1b1f24;
  font: 15px/1.5 system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }}
img {{ max-width: 100%; height: auto; }}
pre {{ white-space: pre-wrap; font-size: 13px; color: #5b6573; }}
.highlight pre {{ color: #1b1f24; background: #f6f7f9; border: 1px solid #dde1e6; border-radius: 6px; padding: 10px;
  overflow-x: auto; white-space: pre; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }}
.highlight .k, .highlight .kn, .highlight .ow {{ color: #8250df; }} .highlight .s1, .highlight .s2 {{ color: #0a3069; }}
.highlight .c1 {{ color: #6e7781; font-style: italic; }} .highlight .mf, .highlight .mi {{ color: #0550ae; }}
table {{ border-collapse: collapse; }} td, th {{ border: 1px solid #dde1e6; padding: 2px 6px; }}
</style></head>
<body>
{body}
</body></html>
"""


def _sanitize_local_paths(html: str) -> str:
    """Strip machine-local home/venv/worktree paths while preserving warning text."""
    html = _VENV_SITE_RE.sub("<venv>/site-packages/", html)
    html = _REPO_PREFIX_RE.sub("<repo>/", html)
    html = _HOME_PREFIX_RE.sub("<home>/", html)
    return html


def _reject_constant(value: str):
    raise ValueError(f"non-finite JSON constant not allowed: {value}")


def _no_duplicate_keys(pairs):
    out = {}
    for key, val in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key: {key!r}")
        out[key] = val
    return out


def _load_index_strict(path: pathlib.Path) -> dict:
    data = json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=_reject_constant,
        object_pairs_hook=_no_duplicate_keys,
    )
    if not isinstance(data, dict) or not isinstance(data.get("notebooks"), list):
        raise ValueError(f"{path}: expected JSON object with list 'notebooks'")
    return data


def _webp(match: re.Match) -> str:
    with Image.open(io.BytesIO(base64.b64decode(match.group(1)))) as img:
        buf = io.BytesIO()
        img.save(buf, format="WEBP", quality=WEBP_QUALITY, method=6)
    return 'src="data:image/webp;base64,' + base64.b64encode(buf.getvalue()).decode("ascii") + '"'


def export(nb_path: pathlib.Path, show_code: bool = True) -> tuple[str, int]:
    """Return (html, figure count); refuse a notebook with an error output or no figure."""
    nb = nbformat.read(nb_path, as_version=4)
    errors = [o for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if o.output_type == "error"]
    if errors:
        raise SystemExit(f"error output in {nb_path}: {errors[0].get('ename')}: {errors[0].get('evalue', '')[:200]}")
    nb.metadata.pop("widgets", None)
    exporter = HTMLExporter(template_name="basic")
    exporter.exclude_input = not show_code
    exporter.exclude_input_prompt = True
    exporter.exclude_output_prompt = True
    body, _ = exporter.from_notebook_node(nb)
    body, n = PNG_URI.subn(_webp, body)
    title = nb_path.stem
    for c in nb.cells:
        if c.cell_type == "markdown":
            lines = c.source.splitlines()
            if lines:
                title = lines[0].lstrip("# ")
                break
    html = _sanitize_local_paths(PAGE.format(title=_html.escape(title), body=body))
    if n == 0:
        raise SystemExit(f"no figure in {nb_path}")
    return html, n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("notebook", type=pathlib.Path)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--paper", required=True)
    ap.add_argument("--data", required=True, help="where the runs the notebook reads live")
    ap.add_argument("--hide-code", action="store_true", help="outputs only")
    args = ap.parse_args(argv)
    if not re.fullmatch(r"[a-z0-9-]+", args.slug):
        ap.error("slug must be lowercase kebab-case")
    try:
        html, n = export(args.notebook, show_code=not args.hide_code)
    except SystemExit as exc:
        print(exc, file=sys.stderr)
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{args.slug}.html").write_bytes(html.encode("utf-8"))
    sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                         encoding="utf-8", check=True).stdout.strip()
    index_path = OUT / "index.json"
    index = _load_index_strict(index_path) if index_path.is_file() else {"notebooks": []}
    rows = [r for r in index["notebooks"] if r["slug"] != args.slug]
    rows.append({"slug": args.slug, "title": args.title, "paper": args.paper, "html": f"{args.slug}.html",
                 "panels": n, "build_sha": sha, "data": args.data})
    index["notebooks"] = sorted(rows, key=lambda r: r["slug"])
    index_path.write_bytes((json.dumps(index, indent=1, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
    print(f"wrote {args.slug}.html ({len(html.encode('utf-8'))} bytes, {n} figures)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
