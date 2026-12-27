"""Browser side of tests/test_live_models.py.

Run with a Python that has Playwright and Chromium (the jaxfne environment has
neither): ``python tests/live_browser_runner.py spec.json out.json``. It imports
only the standard library and Playwright, so it never needs jaxfne.

``spec`` holds ``variants`` (name -> path of a models.js text), ``cases`` (the
inputs written by the test), optionally ``families`` (variant -> the model
families to run; default all) and optionally ``ui`` (a page that carries the
widgets). ``out`` gets the numbers each variant computed and the UI facts.
Exit code 3 means that Playwright or Chromium is missing; the reason is in
``out`` under ``missing``.
"""

from __future__ import annotations

import json
import sys

ALL_FAMILIES = ["izh", "jr", "eeg", "cap", "geom", "rhythm"]

# The page returns one JSON string: Playwright converts millions of returned numbers slowly.
EVALUATE = """
([casesText, families]) => {
  const M = window.JaxfneLive.models;
  const cases = JSON.parse(casesText);
  const want = (name) => families.includes(name);
  const out = {izh: [], izh1: [], jr: [], eeg: [], cap: null, geom: [], rhythm: []};
  if (want('izh')) for (const c of cases.izh || []) {
    const r = M.izhTrace(c);
    out.izh.push({v: Array.from(r.v), spikes: Array.from(r.spikes)});
  }
  // One step from the reference state at every step: v after the step and whether it spiked.
  if (want('izh')) for (const c of cases.izh1 || []) {
    const v = [], sp = [];
    for (let i = 0; i < c.vprev.length; i++) {
      const r = M.izhTrace({a: c.a, b: c.b, c: c.c, d: c.d, I: c.I, dt: c.dt, steps: 1, v0: c.vprev[i], u0: c.uprev[i]});
      v.push(r.v[0]); sp.push(r.spikes.length);
    }
    out.izh1.push({v, sp});
  }
  if (want('jr')) for (const c of cases.jr || []) {
    const r = M.jrSimulate(c.params, c.dt, c.n, c.drive);
    out.jr.push({y: r.y.map((row) => Array.from(row)), eeg: Array.from(r.eeg)});
  }
  if (want('eeg')) for (const c of cases.eeg || []) {
    out.eeg.push(Array.from(M.eegSphere(c.electrodes, c.pos, c.ori, c.sigma, c.avg)));
  }
  if (want('cap') && cases.cap) out.cap = M.fibonacciCap(cases.cap.n, cases.cap.radius, cases.cap.maxPolarDeg);
  if (want('geom')) for (const c of cases.geom || []) out.geom.push(M.dipoleSetup(...c));
  if (want('rhythm')) for (const c of cases.rhythm || []) out.rhythm.push(M.rhythm(Float64Array.from(c.x), c.dt));
  return JSON.stringify(out);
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


JR_PROBE = """
async () => {
  const root = document.querySelector('[data-live=jansen_rit]');
  const frames = () => new Promise((res) => requestAnimationFrame(() => requestAnimationFrame(res)));
  const sliders = {};
  for (const el of root.querySelectorAll('input[type=range]')) sliders[el.labels[0].childNodes[0].textContent.trim()] = el;
  const out = [];
  const sets = [{p: 400}, {p: 115}, {p: 220}, {C: 200, p: 110}];
  for (const s of sets) {
    const old = {};
    for (const k of Object.keys(s)) { old[k] = sliders[k].value; sliders[k].value = s[k]; }
    const t0 = performance.now();
    for (const k of Object.keys(s)) sliders[k].dispatchEvent(new Event('input', {bubbles: true}));
    await frames();
    const ms = performance.now() - t0;
    out.push({set: s, ms, text: root.querySelector('.live-read').textContent});
    for (const k of Object.keys(s)) { sliders[k].value = old[k]; sliders[k].dispatchEvent(new Event('input', {bubbles: true})); }
    await frames();
  }
  return out;
}
"""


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
    cases_text = json.dumps(spec["cases"])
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
                families = spec.get("families", {}).get(name, ALL_FAMILIES)
                result = json.loads(page.evaluate(EVALUATE, [cases_text, families]))
                out["variants"][name] = {"result": result, "errors": errors}
                page.close()
            if spec.get("ui"):
                out["ui"] = _ui(browser, spec["ui"])
        finally:
            browser.close()
    _write(out_path, out)
    return 0


# Centres (mm) of the arrows drawn in the side view at the default depth, with one dipole and with two.
DIPOLE_PROBE = """
async () => {
  const root = document.querySelector('[data-live=dipole]');
  const frames = () => new Promise((res) => requestAnimationFrame(() => requestAnimationFrame(res)));
  const centres = () => Array.from(root.querySelectorAll('svg line.s2, svg line.s3')).map((l) =>
    [0, 1].map((k) => (Number(l.getAttribute('xy'[k] + '1')) + Number(l.getAttribute('xy'[k] + '2'))) / 2));
  const depth = Number(root.querySelector('input[type=range]').value), box = root.querySelector('input[type=checkbox]');
  const one = centres();
  box.checked = true; box.dispatchEvent(new Event('change', {bubbles: true})); await frames();
  const two = centres();
  box.checked = false; box.dispatchEvent(new Event('change', {bubbles: true})); await frames();
  return {depth, one, two};
}
"""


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
                result["jr_probe"] = page.evaluate(JR_PROBE)
                result["dipole_probe"] = page.evaluate(DIPOLE_PROBE)
                result["keyboard"] ={"before": before, "after": slider.input_value()}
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
