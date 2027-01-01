"""mkdocs hook: a redirect page at each moved page's old URL.

The map is `extra.redirect_maps` in mkdocs.yml (old page -> new page, both relative to docs/), kept
since the 2026-10-16 docs reorganization so published Read the Docs links keep resolving. Each old
URL gets a small HTML page that forwards to the new one; an old URL that a real page now occupies
is refused.
"""

from __future__ import annotations

import contextlib
import html
import json
import os
import posixpath
import tempfile
from pathlib import Path

from mkdocs.exceptions import PluginError

PAGE = (
    "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
    "<title>Moved</title><link rel=\"canonical\" href=\"{html_href}\">"
    "<meta http-equiv=\"refresh\" content=\"0; url={html_href}\">"
    "<script>location.replace({js_href} + location.hash)</script></head>"
    "<body><p>This page moved to <a href=\"{html_href}\">{html_href}</a>.</p></body></html>\n"
)


def _atomic_write_text(path: Path, payload: str) -> None:
    if path.is_symlink():
        raise OSError(f"refusing to write symlink: {path}")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise


def page_url(src: str, use_directory_urls: bool) -> str:
    """Site-relative URL of a markdown page, as mkdocs builds it."""
    if not src.endswith(".md"):
        raise ValueError(f"expected a .md page path, got {src!r}")
    stem = src[:-3]
    if not use_directory_urls:
        return stem + ".html"
    if stem == "index" or stem.endswith("/index"):
        return stem[: -len("index")]
    return stem + "/"


def on_post_build(config, **kwargs):
    maps = (config.get("extra") or {}).get("redirect_maps") or {}
    site = Path(config["site_dir"])
    docs = Path(config["docs_dir"])
    use_dirs = config["use_directory_urls"]
    for old, new in maps.items():
        if (docs / old).exists():
            raise PluginError(f"redirect from {old}: a page exists there")
        if not (docs / new).exists():
            raise PluginError(f"redirect to {new}: no such page")
        old_url, new_url = page_url(old, use_dirs), page_url(new, use_dirs)
        out = site / (old_url + "index.html" if old_url.endswith("/") or not old_url else old_url)
        base = old_url if old_url.endswith("/") else posixpath.dirname(old_url)
        href = posixpath.relpath(new_url or ".", base or ".")
        if new_url.endswith("/") and not href.endswith("/"):
            href += "/"
        out.parent.mkdir(parents=True, exist_ok=True)
        html_href = html.escape(href, quote=True)
        js_href = json.dumps(href).replace("<", "\\u003c")
        _atomic_write_text(out, PAGE.format(html_href=html_href, js_href=js_href))
