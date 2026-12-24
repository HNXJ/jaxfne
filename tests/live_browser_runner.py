"""Browser side of tests/test_live_models.py.

Run with a Python that has Playwright and Chromium (the jaxfne environment has
neither): ``python tests/live_browser_runner.py spec.json out.json``. It imports
only the standard library and Playwright, so it never needs jaxfne.

``spec`` holds ``variants`` (name -> path of a models.js text), ``cases`` (the
inputs written by the test) and, optionally, ``ui`` (a page that carries the
widgets). ``out`` gets the numbers each variant computed and the UI facts.
Exit code 3 means that Playwright or Chromium is missing; the reason is in
``out`` under ``missing``.
"""

from __future__ import annotations

import json
import sys

EVALUATE = """
(cases) => {
  const M = window.JaxfneLive.models;
  const out = {izh: [], jr: [], eeg: [], cap: null};
  for (const c of cases.izh || []) {
    const r = M.izhTrace(c);
    out.izh.push({v: Array.from(r.v), u: Array.from(r.u), spikes: Array.from(r.spikes)});
  }
  for (const c of cases.jr || []) {
    const r = M.jrSimulate(c.params, c.dt, c.n, c.drive);
    out.jr.push({y: r.y.map((row) => Array.from(row)), eeg: Array.from(r.eeg)});
  }
  for (const c of cases.eeg || []) {
    out.eeg.push(Array.from(M.eegSphere(c.electrodes, c.pos, c.ori, c.sigma, c.avg)));
  }
  if (cases.cap) out.cap = M.fibonacciCap(cases.cap.n, cases.cap.radius, cases.cap.maxPolarDeg);
  return out;
}
"""

SIGNATURE = """
(root) => {
  const parts = [];
  root.querySelectorAll('svg path, svg polyline, svg circle').forEach((e) => {
    parts.push(e.getAttribute('d') || e.getAttribute('points') || e.getAttribute('cx') + ',' + e.getAttribute('cy'));
  });
  root.querySelectorAll('canvas').forEach((c) => parts.push(c.toDataURL()));
  return parts.join('|');
}
"""

UI = """
async (scheme) => {
  document.body.setAttribute('data-md-color-scheme', scheme);
  const wait = () => new Promise((res) => requestAnimationFrame(() => requestAnimationFrame(() => setTimeout(res, 30))));
  const sig = %(sig)s;
  const result = [];
  for (const root of document.querySelectorAll('[data-live]')) {
    await wait();
    const kind = root.getAttribute('data-live');
    const before = sig(root);
    await wait();
    const steady = sig(root) === before;
    const controls = [];
    for (const el of root.querySelectorAll('input[type=range], input[type=checkbox]')) {
      const label = el.getAttribute('aria-label') || (el.labels && el.labels[0] && el.labels[0].textContent) || el.id;
      const first = sig(root);
      let old;
      if (el.type === 'checkbox') { old = el.checked; el.checked = !old; }
      else {
        old = el.value;
        const lo = Number(el.min), hi = Number(el.max);
        el.value = String(Number(old) - lo < (hi - lo) / 2 ? lo + 0.8 * (hi - lo) : lo + 0.2 * (hi - lo));
      }
      el.dispatchEvent(new Event('input', {bubbles: true})); el.dispatchEvent(new Event('change', {bubbles: true}));
      await wait();
      const changed = sig(root) !== first;
      const shown = el.type === 'range' ? (root.querySelector('output[for="' + el.id + '"]') || {}).textContent : null;
      if (el.type === 'checkbox') el.checked = old; else el.value = old;
      el.dispatchEvent(new Event('input', {bubbles: true})); el.dispatchEvent(new Event('change', {bubbles: true}));
      await wait();
      controls.push({label, type: el.type, changed, shown, restored: sig(root) === first});
    }
    const svg = root.querySelector('svg');
    const stroke = svg ? getComputedStyle(svg.querySelector('path[data-series]') || svg.querySelector('path')).stroke : null;
    const note = root.querySelector('.live-note');
    result.push({kind, steady, controls, stroke, note: note ? note.textContent : null,
                 labels: Array.from(root.querySelectorAll('svg text')).map((t) => t.textContent),
                 width: root.getBoundingClientRect().width});
  }
  return result;
}
""" % {"sig": SIGNATURE.strip()}


def main(spec_path: str, out_path: str) -> int:
    with open(spec_path, encoding="utf-8") as fh:
        spec = json.load(fh)
    try:
        from playwright.sync_api import Error as PlaywrightError
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        _write(out_path, {"missing": f"Playwright is not importable: {exc}"})
        return 3
    out: dict = {"variants": {}}
    with sync_playwright() as pw:
        try:
            browser = pw.chromium.launch(headless=True)
        except PlaywrightError as exc:
            _write(out_path, {"missing": "Chromium cannot start: " + str(exc).splitlines()[0]})
            return 3
        try:
            for name, path in spec["variants"].items():
                page = browser.new_page()
                errors: list[str] = []
                page.on("pageerror", lambda e, errors=errors: errors.append(str(e)))
                page.set_content("<!doctype html><title>t</title>")
                with open(path, encoding="utf-8") as fh:
                    page.add_script_tag(content=fh.read())
                out["variants"][name] = {"result": page.evaluate(EVALUATE, spec["cases"]), "errors": errors}
                page.close()
            if spec.get("ui"):
                out["ui"] = _ui(browser, spec["ui"])
        finally:
            browser.close()
    _write(out_path, out)
    return 0


def _ui(browser, page_url: str) -> dict:
    result: dict = {"requests": [], "errors": [], "console": []}
    for width in (1280, 390):
        for scheme in ("light", "dark"):
            page = browser.new_page(viewport={"width": width, "height": 900}, reduced_motion="reduce")
            page.on("pageerror", lambda e: result["errors"].append(str(e)))
            page.on("console", lambda m: result["console"].append(m.text) if m.type == "error" else None)
            page.on("request", lambda r: result["requests"].append(r.url))
            page.goto(page_url)
            page.wait_for_selector("[data-live] svg")
            key = f"{width}_{scheme}"
            result[key] = {
                "widgets": page.evaluate(UI, "slate" if scheme == "dark" else "default"),
                "scroll_width": page.evaluate("document.documentElement.scrollWidth"),
            }
            if width == 1280 and scheme == "light":
                slider = page.locator("[data-live=neuron] input[type=range]").first
                slider.focus()
                before = slider.input_value()
                page.keyboard.press("ArrowRight")
                result["keyboard"] = {"before": before, "after": slider.input_value()}
                result["transition"] = page.evaluate(
                    "getComputedStyle(document.querySelector('[data-live] button, [data-live] input')).transitionDuration"
                )
            page.close()
    return result


def _write(path: str, obj: object) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
