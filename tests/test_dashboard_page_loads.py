"""Replication dashboard page: dashboard/index.html with app.js, style.css and data/replications.json loads in
headless Chromium and renders from the committed data.

No network: the page is served from a local http.server thread, and every request to another host is answered
locally (JS stubs for the three CDN scripts, an empty stylesheet) or aborted. The test copy drops the CDN
integrity attributes, because a subresource-integrity check rejects any stub body. Skips when Playwright or its
Chromium is not installed (per test, so every leg records the same JUnit nodes; ``optional_oracle`` lets the
comparator classify the skip); any other failure fails the test.
"""
import base64
import http.server
import json
import re
import shutil
import threading
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from urllib.parse import urlsplit

import pytest

pytestmark = pytest.mark.optional_oracle

REPO = Path(__file__).resolve().parents[1]
DASH = REPO / "dashboard"
DATA = DASH / "data" / "replications.json"

# Only what app.js calls: Plotly.newPlot and Plotly.purge, marked.parse, katex.renderToString.
STUBS = {
    "plotly.min.js": "window.Plotly = {newPlot: function () {}, purge: function () {}};",
    "marked.min.js": "window.marked = {parse: function (text) { return text; }};",
    "katex.min.js": "window.katex = {renderToString: function (tex) { return tex; }};",
}
CDN_STYLESHEETS = {"katex.min.css"}

PNG_1PX = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


def _figure(slug, panel, status="available"):
    stem = f"{slug}/{panel}"
    shown = status == "available"
    return {"slug": slug, "panel": panel, "title": f"{slug} title", "status": status, "docs_pages": [],
            "html": f"{stem}.html" if shown else None, "png": f"{stem}.png" if shown else None,
            "png_dark": f"{stem}.dark.png" if shown else None}


# Two groups: alpha with two stills and one omitted panel, beta with one still.
FIGURES = [_figure("alpha", "raster"), _figure("alpha", "rates"), _figure("alpha", "field", status="omitted"),
           _figure("beta", "spectrum")]

HEADING_IS = "label => { const h = document.querySelector('#view h2'); return h !== null && h.textContent === label; }"


def _answer(route, request):
    parts = urlsplit(request.url)
    if parts.hostname == "127.0.0.1":
        route.continue_()
        return
    name = parts.path.rsplit("/", 1)[-1]
    cors = {"Access-Control-Allow-Origin": "*"}
    if parts.hostname == "cdn.jsdelivr.net" and name in STUBS:
        route.fulfill(status=200, content_type="application/javascript", headers=cors, body=STUBS[name])
    elif parts.hostname == "cdn.jsdelivr.net" and name in CDN_STYLESHEETS:
        route.fulfill(status=200, content_type="text/css", headers=cors, body="")
    else:
        route.abort()


class _Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_GET(self):
        if urlsplit(self.path).path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        super().do_GET()


def _serve(root):
    handler = partial(_Quiet, directory=str(root))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def _build_site(base, broken=False):
    """Copy dashboard/ to base/site/dashboard. The Figures tab fetches ../figures/manifest.json, so the
    copy gets a small manifest with 1-px stills beside it; the repository has none (CI builds it into gh-pages)."""
    site = base / "site"
    shutil.copytree(DASH, site / "dashboard")
    index = site / "dashboard" / "index.html"
    index.write_text(re.sub(r' integrity="[^"]*"', "", index.read_text(encoding="utf-8")), encoding="utf-8")
    manifest = site / "figures" / "manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({"build_sha": "0" * 40, "figures": FIGURES}), encoding="utf-8")
    for fig in FIGURES:
        for name in filter(None, (fig["png"], fig["png_dark"])):
            still = manifest.parent / name
            still.parent.mkdir(exist_ok=True)
            still.write_bytes(PNG_1PX)
    if broken:
        app = site / "dashboard" / "app.js"
        app.write_bytes(app.read_bytes() + b"\nthis is not valid javascript (((\n")
    return site


@contextmanager
def _session(browser, site):
    server, base = _serve(site)
    context = browser.new_context()
    try:
        page = context.new_page()
        errors = []
        page.on("pageerror", lambda exc: errors.append(f"pageerror: {exc}"))
        page.on("console", lambda msg: errors.append(f"console error: {msg.text}") if msg.type == "error" else None)
        page.route("**/*", _answer)
        page.goto(f"{base}/dashboard/index.html")
        yield page, errors
    finally:
        context.close()
        server.shutdown()
        server.server_close()


@pytest.fixture(scope="module")
def browser():
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as pw:
        try:
            chromium = pw.chromium.launch(headless=True)
        except sync_api.Error as exc:
            text = str(exc)
            if "Executable doesn't exist" in text or "playwright install" in text:
                pytest.skip("Playwright Chromium is not installed: " + text.splitlines()[0])
            raise
        yield chromium
        chromium.close()


def test_page_renders_from_committed_data_without_errors(browser, tmp_path):
    data = json.loads(DATA.read_text(encoding="utf-8"))
    assert len(data["papers"]) >= 2, "fixture: replications.json must hold at least two papers"
    site = _build_site(tmp_path)
    with _session(browser, site) as (page, errors):
        page.wait_for_function(HEADING_IS, arg="Overview", timeout=15000)
        page.wait_for_load_state("networkidle")
        assert errors == [], f"during load: {errors}"

        # Check 2: the header is filled from replications.json, not left at its template text.
        generated = page.text_content("#generated")
        assert generated != "Loading…", "the generated stamp was never filled"
        assert generated.startswith("Generated "), generated
        dev_sha = data["generated"]["dev_sha"]
        assert page.text_content("#devsha") == "build dev@" + dev_sha[:7]
        assert page.get_attribute("#devsha", "href") == "https://github.com/hnxj/jaxfne/commit/" + dev_sha

        # The two overview matrices copy every criterion once, with its own verdict mark: paper
        # replications in the first, core-method checks (not preregistered) in the second.
        marks = {"pass": "✓", "fail": "✗", "pending": "…", "incomplete": "◌"}
        for label, core in (("Criteria at a glance", False), ("Core-method checks", True)):
            expected = sorted(marks[c["verdict"]] for p in data["papers"] for c in p.get("criteria") or []
                              if (p["class"] == "core method") == core)
            assert expected, f"fixture: replications.json must hold criteria for {label!r}"
            cells = page.locator(f'table.matrix[aria-label="{label}"] .matrix-cell')
            assert sorted(cells.all_text_contents()) == expected, label
            caption = page.locator("#view h3", has_text=label).locator("xpath=following-sibling::p[1]").text_content()
            for verdict, mark in marks.items():
                assert f"{mark} {verdict}" in caption, f"{label}: the caption must name {verdict}"

        # Check 1: every tab, clicked in turn, renders with no page error and no console error.
        tabs = page.eval_on_selector_all("#tabs a", "els => els.map(e => e.dataset.tab)")
        assert tabs == ["overview", "models", "validation", "figures", "notebooks", "roadmap", "method"], tabs
        for tab in tabs:
            page.click(f'#tabs a[data-tab="{tab}"]')
            page.wait_for_function(HEADING_IS, arg=tab.capitalize(), timeout=15000)
            page.wait_for_load_state("networkidle")
            assert errors == [], f"after the {tab} tab: {errors}"

        # Check 3: the models view holds one card per paper in replications.json.
        page.click('#tabs a[data-tab="models"]')
        page.wait_for_function(HEADING_IS, arg="Models", timeout=15000)
        hrefs = page.eval_on_selector_all("#view a.card", "els => els.map(e => e.getAttribute('href'))")
        assert hrefs == ["#model/" + p["id"] for p in data["papers"]], hrefs
        assert errors == [], f"on the models view: {errors}"


def test_figures_index_opens_filters_and_follows_the_theme(browser, tmp_path):
    site = _build_site(tmp_path)
    with _session(browser, site) as (page, errors):
        page.click('#tabs a[data-tab="figures"]')
        page.wait_for_function(HEADING_IS, arg="Figures", timeout=15000)
        groups = page.locator("details.fig-group")
        cards = page.locator(".fig-card")

        # Groups render collapsed, with no cards built, and the summary counts the omitted panels.
        assert groups.locator("summary strong").all_text_contents() == ["alpha", "beta"]
        assert page.locator("details.fig-group[open]").count() == 0
        assert cards.count() == 0, "a closed group builds no cards"
        assert groups.locator(".fig-count").all_text_contents() == ["2 figures · 1 omitted", "1 figure"]

        # Opening a group builds its cards and only its cards.
        groups.nth(0).locator("summary").click()
        cards.first.wait_for(timeout=15000)
        assert cards.locator("h4").all_text_contents() == ["raster", "rates"]
        assert groups.nth(1).locator(".fig-card").count() == 0

        # The theme toggle swaps every still, covers and cards, between its light and dark source.
        def sources():
            return page.eval_on_selector_all("details.fig-group img", "els => els.map(e => e.getAttribute('src'))")

        stems = ["alpha/raster", "alpha/raster", "alpha/rates", "beta/spectrum"]
        light = [f"../figures/{stem}.png" for stem in stems]
        dark = [f"../figures/{stem}.dark.png" for stem in stems]
        seen = {}
        for _ in range(3):  # the toggle cycles system, light and dark
            page.click("#theme-toggle")
            seen[page.get_attribute("html", "data-theme")] = sources()
        assert seen == {"system": light, "light": light, "dark": dark}  # the context's system scheme is light

        # The filter narrows the groups and opens the ones it keeps.
        page.fill('input[type="search"]', "SPECTRUM")
        assert groups.locator("summary strong").all_text_contents() == ["beta"]
        assert page.locator("details.fig-group[open]").count() == 1
        assert cards.locator("h4").all_text_contents() == ["spectrum"]
        page.wait_for_load_state("networkidle")
        assert errors == [], f"on the figures tab: {errors}"


def test_collector_reports_a_broken_app_js(browser, tmp_path):
    site = _build_site(tmp_path, broken=True)
    assert b"valid javascript" in (site / "dashboard" / "app.js").read_bytes(), "fixture: the copy must be broken"
    with _session(browser, site) as (page, errors):
        page.wait_for_load_state("networkidle")
        page_errors = [e for e in errors if e.startswith("pageerror")]
        assert page_errors, f"the collector missed the syntax error: {errors}"
