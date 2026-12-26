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


# ---- main lesson: chip colors, the lesson box, the overview filter ----

CSS = DASH / "style.css"


def _block(css, selector):
    start = css.index(selector + " {")
    return css[start:css.index("}", start)]


def _tokens(block):
    return dict(re.findall(r"(--[\w-]+):\s*(#[0-9a-fA-F]{6})", block))


def _luminance(hex6):
    def lin(c):
        c /= 255
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (int(hex6[i:i + 2], 16) for i in (1, 3, 5))
    return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)


def _contrast(a, b):
    hi, lo = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def test_every_chip_reaches_4_5_to_1_in_light_and_dark():
    css = CSS.read_text(encoding="utf-8")
    light = _tokens(_block(css, ":root"))
    dark = _tokens(_block(css, ':root[data-theme="dark"]'))
    media = css[css.index("@media (prefers-color-scheme: dark)"):css.index(':root[data-theme="dark"]')]
    system_dark = _tokens(media)
    assert dark and system_dark
    for scheme, tokens in (("light", light), ("dark", dark), ("system dark", {**light, **system_dark})):
        pairs = [(f"chip-{name}", tokens[f"--chip-{name}-bg"], tokens[f"--chip-{name}-fg"])
                 for name in ("pass", "conditional", "partial", "fail", "accent")]
        pairs.append(("chip-incomplete", tokens["--surface"], tokens["--muted"]))
        pairs.append(("chip-recovery-open", tokens["--surface"], tokens["--text"]))
        pairs.append(("tag", tokens["--accent-soft"], tokens["--accent"]))
        for name, bg, fg in pairs:
            assert _contrast(bg, fg) >= 4.5, f"{name} in {scheme}: {_contrast(bg, fg):.2f}:1"
    # The check can fail: the old warn color with white text sat under 4.5:1.
    assert _contrast("#c26d00", "#ffffff") < 4.5


LESSON_CHIP_TEXT = {"holds": "✓ holds", "holds with a condition": "◐ holds with a condition", "partly": "◑ partly",
                    "fails": "✗ fails", "not tested": "◌ not tested", "shown": "✓ shown",
                    "shown with conditions": "◐ shown with conditions", "partly shown": "◑ partly shown",
                    "not shown": "✗ not shown"}


def test_every_chip_class_the_script_names_is_styled():
    css = CSS.read_text(encoding="utf-8")
    js = (DASH / "app.js").read_text(encoding="utf-8")
    for cls in set(re.findall(r'"(chip-[a-z]+)"', js)):
        assert "." + cls in css, cls
    assert "chip-conditional" in js


@pytest.mark.parametrize("width", (1280, 390))
def test_no_chip_runs_out_of_its_card(browser, tmp_path, width):
    site = _build_site(tmp_path)
    with _session(browser, site) as (page, _errors):
        page.set_viewport_size({"width": width, "height": 900})
        page.wait_for_function(HEADING_IS, arg="Overview", timeout=15000)
        n_chips, over = page.evaluate("""() => {
            const chips = [...document.querySelectorAll('#view a.card .chip')];
            const past = chips.filter(c => c.getBoundingClientRect().right
                > c.closest('a.card').getBoundingClientRect().right);
            return [chips.length, past.map(c => c.closest('a.card').getAttribute('href') + ' ' + c.textContent)];
        }""")
        assert n_chips > 0, "no chip on any card: the check would be empty"
        assert over == [], f"at {width} px: {over}"


def test_lesson_chips_on_cards_and_paper_pages_equal_the_data_and_the_filter_works(browser, tmp_path):
    data = json.loads(DATA.read_text(encoding="utf-8"))
    papers = {p["id"]: p for p in data["papers"]}
    site = _build_site(tmp_path)
    with _session(browser, site) as (page, errors):
        page.wait_for_function(HEADING_IS, arg="Overview", timeout=15000)
        for pid, paper in papers.items():
            card = page.locator(f'#view a.card[href="#model/{pid}"]')
            if paper["class"] == "core method":
                assert card.locator(".card-lesson").count() == 0, pid
                continue
            want = LESSON_CHIP_TEXT[paper["lesson"]["state"]] if paper.get("lesson") else "○ main lesson not stated yet"
            assert card.locator(".card-lesson .chip").text_content() == want, pid

        # The filter keeps exactly the cards of one state and hides the class headings left empty.
        state = "partly shown"
        page.select_option("#lesson-filter", state)
        kept = page.eval_on_selector_all("#view a.card:not([hidden])", "els => els.map(e => e.getAttribute('href'))")
        assert sorted(kept) == sorted("#model/" + pid for pid, p in papers.items()
                                      if p.get("lesson") and p["lesson"]["state"] == state)
        headings = page.eval_on_selector_all("#view h3:not([hidden])", "els => els.map(e => e.textContent)")
        assert "Core method checks" not in headings and "Not started" not in headings
        assert "Showing " in page.text_content('#view [role="status"]')
        page.select_option("#lesson-filter", "")
        assert page.locator("#view a.card[hidden]").count() == 0

        # The count line equals the data.
        for s in ("shown", "partly shown", "not shown"):
            n = sum(1 for p in papers.values() if p.get("lesson") and p["lesson"]["state"] == s
                    and p["class"] != "core method")
            assert page.locator(".lesson-counts .chip", has_text=f"{LESSON_CHIP_TEXT[s]} {n}").count() >= 1, s

        # A paper page: the lesson box right after the title, state chip and test chips as in the data.
        base = page.url.split("#")[0]
        for pid in ("brunel2000", "gsdr2026", "pcl-fig2"):
            page.goto(base + "#model/" + pid)
            page.wait_for_selector(".lesson-box", timeout=15000)
            lesson = papers[pid]["lesson"]
            box = page.locator(".lesson-box")
            assert box.locator(".lesson-state .chip").text_content() == LESSON_CHIP_TEXT[lesson["state"]], pid
            rows = box.locator("table.lesson-tests tbody tr")
            assert rows.count() == len(lesson["tests"]), pid
            for i, t in enumerate(lesson["tests"]):
                assert rows.nth(i).locator(".chip").text_content() == LESSON_CHIP_TEXT[t["state"]], (pid, t["id"])
                # The flag says what the field means; it never claims the test cannot fail.
                flag = rows.nth(i).locator("td").first.locator(".extra.small")
                assert flag.count() == (0 if t["discriminating"] else 1), (pid, t["id"])
                if not t["discriminating"]:
                    assert flag.text_content() == ("Would pass even if the lesson were false, or follows from "
                                                   "the parameters: does not count toward shown."), (pid, t["id"])
            assert box.locator(".lesson-conditions li").count() == len(lesson["conditions"]), pid
            assert page.locator("#view .detail-card > *").nth(2).get_attribute("class") == "lesson-box"

        # A paper without a lesson says so; a paper without charts says so in one plain sentence.
        none_id = next(pid for pid, p in papers.items() if p["class"] != "core method" and not p.get("lesson"))
        page.goto(base + "#model/" + none_id)
        page.wait_for_selector(".lesson-box", timeout=15000)
        assert page.locator(".lesson-box .lesson-state .chip").text_content() == "○ main lesson not stated yet"
        assert page.locator("#view p.empty", has_text="No charts for this paper yet.").count() == 1
        page.wait_for_load_state("networkidle")
        assert errors == [], errors


def test_panel_states_render_with_recovery_conditions_missing_and_legend(browser, tmp_path):
    """The committed data holds no recovery pass, conditional pass or missing panel, so one of each is planted
    in the served copy of the data and the page must show the chip, the extra lines and the legend."""
    site = _build_site(tmp_path)
    served = site / "dashboard" / "data" / "replications.json"
    data = json.loads(served.read_text(encoding="utf-8"))
    paper = next(p for p in data["papers"] if len((p.get("replica") or {}).get("items") or []) >= 4)
    items = paper["replica"]["items"]
    items[0].update(state="recovery pass (considerable)", status="fail", recovery={
        "adjustment": "PLANT-ADJ", "size": "considerable", "mechanism_kept": "PLANT-KEPT",
        "mechanism_check": "PLANT-CHECK", "evidence": "PLANT/evidence.md"})
    items[1].update(state="conditional pass", status="pass", conditions=["PLANT-COND-1", "PLANT-COND-2"])
    items[2].update(state="missing", status="not run", missing="PLANT-MISSING")
    items[3].update(state="recovery open", status="fail")
    paper["replica"]["open"] = {"paper": "PLANT-PAPER", "code": "PLANT-CODE", "evidence": "PLANT/source.md"}
    served.write_text(json.dumps(data), encoding="utf-8")
    with _session(browser, site) as (page, errors):
        page.goto(page.url.split("#")[0] + "#model/" + paper["id"])
        page.wait_for_selector("#view details", timeout=15000)
        page.locator("#view details > summary", has_text="Result panels").click()
        rows = page.locator("#view details ul > li", has=page.locator(".chip"))
        text = [rows.nth(i).text_content() for i in range(4)]
        assert "recovery pass (considerable)" in text[0] and "↻" in text[0], text[0]
        for needle in ("Adjustment (considerable): PLANT-ADJ", "Mechanism kept: PLANT-KEPT",
                       "PLANT-CHECK", "Evidence: PLANT/evidence.md"):
            assert needle in text[0], (needle, text[0])
        assert "conditional pass" in text[1] and "Condition: PLANT-COND-1" in text[1] \
            and "Condition: PLANT-COND-2" in text[1], text[1]
        assert "missing" in text[2] and "Not available: PLANT-MISSING" in text[2], text[2]
        assert "recovery open" in text[3] and "↺" in text[3], text[3]
        assert page.locator("#view p.small", has_text="Open paper: PLANT-PAPER. Code: PLANT-CODE.").count() == 1
        assert "PLANT/source.md" in page.locator("#view p.small", has_text="Open paper:").text_content()
        page.locator("#view summary", has_text="What the states mean").click()
        legend_text = page.locator("#view details details").first.text_content()
        for state in ("conditional pass", "recovery pass", "recovery open", "fail", "missing", "not run"):
            assert state + ": " in legend_text, state
        assert "may still be open" in legend_text
        assert "without any adjustment" in legend_text
        page.wait_for_load_state("networkidle")
        assert errors == [], errors
