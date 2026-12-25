/* Live model widgets for the docs: starts only where <div data-live="neuron|jansen_rit|dipole">
   exists. Uses models.js (loaded first); no network, no dependencies. */
(function () {
  "use strict";
  var M = window.JaxfneLive && window.JaxfneLive.models;
  if (!M) return;
  var NS_NOTE = "This page solves the model equations in your browser. It is not replication evidence.";
  var uid = 0, redraws = [];

  function h(tag, cls, text, parent) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }

  function esc(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;");
  }

  function fmt(v, step) {
    var s = String(step), k = s.indexOf(".") < 0 ? 0 : s.length - s.indexOf(".") - 1;
    return Number(v).toFixed(k);
  }

  function slider(box, o, onChange) {
    var id = "live-" + (++uid), row = h("div", "live-ctl", undefined, box);
    var lab = h("label", "", o.label, row);
    lab.htmlFor = id;
    if (o.unit) h("span", "live-unit", " (" + o.unit + ")", lab);
    var out = h("output", "", "", row), inp = h("input", "", undefined, row);
    out.setAttribute("for", id);
    inp.type = "range"; inp.id = id;
    inp.min = o.min; inp.max = o.max; inp.step = o.step; inp.value = o.value;
    function show() { out.textContent = fmt(inp.value, o.step); }
    inp.addEventListener("input", function () { show(); onChange(); });
    show();
    return {
      get: function () { return Number(inp.value); },
      set: function (v) { inp.value = v; show(); }
    };
  }

  function ticks(lo, hi, n) {
    var raw = (hi - lo) / n, mag = Math.pow(10, Math.floor(Math.log10(raw))), f = raw / mag;
    var step = (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * mag, out = [];
    for (var t = Math.ceil(lo / step - 1e-9) * step; t <= hi + 1e-9 * (hi - lo); t += step) out.push(+t.toFixed(10));
    return out;
  }

  /* One line plot in an <svg>: o = {title, xlabel, ylabel, x:[lo,hi], y:[lo,hi], series:[{x, y, cls,
     dash}], marks:[{x, y, cls}], rug:[x], legend:[{cls, text}]}. Axes carry labels with units. */
  function newPlot(parent) {
    var svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", "0 0 360 230");
    svg.setAttribute("role", "img");
    svg.id = "live-p" + (++uid);
    parent.appendChild(svg);
    return svg;
  }

  function plot(svg, o) {
    var W = 360, H = 230, L = 46, T = o.legend ? 24 : 8, Rm = 10, B = 38, pw = W - L - Rm, ph = H - T - B, i;
    function X(x) { return (L + (x - o.x[0]) / (o.x[1] - o.x[0]) * pw).toFixed(1); }
    function Y(y) { return (T + ph - (y - o.y[0]) / (o.y[1] - o.y[0]) * ph).toFixed(1); }
    var s = '<clipPath id="' + svg.id + 'c"><rect x="' + L + '" y="' + T + '" width="' + pw + '" height="' + ph + '"/></clipPath>';
    ticks(o.x[0], o.x[1], 5).forEach(function (t) {
      s += '<line class="grid" x1="' + X(t) + '" x2="' + X(t) + '" y1="' + T + '" y2="' + (T + ph) + '"/>' +
        '<text x="' + X(t) + '" y="' + (T + ph + 13) + '" text-anchor="middle">' + t + "</text>";
    });
    ticks(o.y[0], o.y[1], 4).forEach(function (t) {
      s += '<line class="grid" x1="' + L + '" x2="' + (L + pw) + '" y1="' + Y(t) + '" y2="' + Y(t) + '"/>' +
        '<text x="' + (L - 5) + '" y="' + Y(t) + '" dy="0.35em" text-anchor="end">' + t + "</text>";
    });
    s += '<rect class="box" x="' + L + '" y="' + T + '" width="' + pw + '" height="' + ph + '"/>';
    s += '<text x="' + (L + pw / 2) + '" y="' + (H - 4) + '" text-anchor="middle">' + esc(o.xlabel) + "</text>";
    s += '<text transform="translate(11 ' + (T + ph / 2) + ') rotate(-90)" text-anchor="middle">' + esc(o.ylabel) + "</text>";
    (o.series || []).forEach(function (sr) {
      var d = "", gap = {};
      (sr.gaps || []).forEach(function (k) { gap[k] = 1; });
      for (i = 0; i < sr.x.length; i++) d += (i && !gap[i] ? "L" : "M") + X(sr.x[i]) + " " + Y(sr.y[i]);
      s += '<path data-series="1" class="' + sr.cls + (sr.dash ? " dash" : "") + '" clip-path="url(#' + svg.id + 'c)" d="' + d + '"/>';
    });
    (o.rug || []).forEach(function (x) {
      s += '<line class="rug" x1="' + X(x) + '" x2="' + X(x) + '" y1="' + T + '" y2="' + (T + 6) + '"/>';
    });
    (o.marks || []).forEach(function (m) {
      s += '<circle class="' + m.cls + '" cx="' + X(m.x) + '" cy="' + Y(m.y) + '" r="3.5"/>';
    });
    var lx = L;
    (o.legend || []).forEach(function (g) {
      s += '<line class="' + g.cls + (g.dash ? " dash" : "") + '" stroke-width="1.5" x1="' + lx + '" x2="' + (lx + 14) +
        '" y1="12" y2="12"/><text class="' + g.cls + '" x="' + (lx + 18) + '" y="12" dy="0.35em">' + esc(g.text) + "</text>";
      lx += 26 + g.text.length * 6.3;
    });
    svg.innerHTML = s;
    svg.setAttribute("aria-label", o.title);
  }

  function span(lo, hi, minSpan) {
    var pad = Math.max(hi - lo, minSpan) * 0.08, mid = (lo + hi) / 2, half = Math.max(hi - lo, minSpan) / 2;
    return [mid - half - pad, mid + half + pad];
  }

  function frame(root, note) {
    var controls = h("div", "live-controls", undefined, root);
    var plots = h("div", "live-plots", undefined, root);
    var read = h("p", "live-read", "", root);
    read.setAttribute("aria-live", "polite");
    h("p", "live-note", note, root);
    return { controls: controls, plots: plots, read: read };
  }

  var pending = [];
  function scheduler(draw) {
    redraws.push(draw);
    return function () {
      if (pending.indexOf(draw) >= 0) return;
      pending.push(draw);
      requestAnimationFrame(function () {
        pending.splice(pending.indexOf(draw), 1);
        draw();
      });
    };
  }

  /* ---- neuron: Izhikevich, simultaneous Euler step of 0.25 ms, threshold 30 mV --------------- */
  function neuron(root) {
    var DT = 0.25, STEPS = 800, t = new Float64Array(STEPS), i;
    for (i = 0; i < STEPS; i++) t[i] = (i + 1) * DT;
    var f = frame(root, NS_NOTE + " It uses the Euler step of 0.25 ms and the threshold of 30 mV of the jaxfne kernel. " +
      "A tick on the voltage trace marks a step that crossed 30 mV and was reset to c. " +
      "I is in the model's own units (uncalibrated).");
    var go = scheduler(draw), box = f.controls;
    var bar = h("div", "live-presets", undefined, box), buttons = {};
    h("span", "", "Preset:", bar);
    Object.keys(M.izhPresets).forEach(function (name) {
      var b = h("button", "", name, bar);
      b.type = "button";
      b.addEventListener("click", function () {
        var p = M.izhPresets[name];
        S.a.set(p.a); S.b.set(p.b); S.c.set(p.c); S.d.set(p.d);
        go();
      });
      buttons[name] = b;
    });
    var S = {
      a: slider(box, { label: "a", unit: "1/ms", min: 0.01, max: 0.12, step: 0.001, value: 0.02 }, go),
      b: slider(box, { label: "b", unit: "1/ms", min: 0.1, max: 0.3, step: 0.005, value: 0.2 }, go),
      c: slider(box, { label: "c", unit: "mV", min: -70, max: -40, step: 1, value: -65 }, go),
      d: slider(box, { label: "d", unit: "model units", min: 0, max: 10, step: 0.5, value: 8 }, go),
      I: slider(box, { label: "I", unit: "model units", min: 0, max: 40, step: 0.5, value: 10 }, go)
    };
    var svgV = newPlot(f.plots), svgP = newPlot(f.plots), svgF = newPlot(f.plots);

    function draw() {
      var p = { a: S.a.get(), b: S.b.get(), c: S.c.get(), d: S.d.get(), I: S.I.get(), dt: DT, steps: STEPS };
      var r = M.izhTrace(p), k, name, any = false;
      for (name in buttons) {
        var q = M.izhPresets[name], on = q.a === p.a && q.b === p.b && q.c === p.c && q.d === p.d;
        buttons[name].setAttribute("aria-pressed", on ? "true" : "false");
        any = any || on;
      }
      var ts = r.spikes.map(function (s) { return t[s]; });
      var vlo = Math.min.apply(null, r.v), vhi = Math.max.apply(null, r.v);
      plot(svgV, { title: "Membrane potential against time", xlabel: "time (ms)", ylabel: "v (mV)",
        x: [0, STEPS * DT], y: span(Math.min(vlo, -70), Math.max(vhi, 35), 20), rug: ts,
        series: [{ x: t, y: r.v, cls: "s1" }] });
      var vs = [], vn = [], un = [], ulo = Infinity, uhi = -Infinity;
      for (k = -90; k <= 35; k += 1) { vs.push(k); un.push(p.b * k); }
      for (k = -90; k <= 35; k += 1) vn.push(0.04 * k * k + 5 * k + 140 + p.I);
      for (k = 0; k < STEPS; k++) { ulo = Math.min(ulo, r.u[k]); uhi = Math.max(uhi, r.u[k]); }
      ulo = Math.min(ulo, p.b * -90, p.I - 22); uhi = Math.max(uhi, p.b * 35, p.I - 6);
      plot(svgP, { title: "Phase plane: recovery variable u against v, with both nullclines", xlabel: "v (mV)",
        ylabel: "u (model units)", x: [-90, 35], y: span(ulo, uhi, 10),
        series: [{ x: vs, y: vn, cls: "s2" }, { x: vs, y: un, cls: "s3", dash: true },
          { x: r.v, y: r.u, cls: "s1", gaps: r.spikes }],
        legend: [{ cls: "s1", text: "path" }, { cls: "s2", text: "v-nullcline" }, { cls: "s3", text: "u-nullcline", dash: true }] });
      var Is = [], rates = [], now = M.izhRate(p, p.I);
      for (k = 0; k <= 40; k += 2) { Is.push(k); rates.push(M.izhRate(p, k)); }
      plot(svgF, { title: "Firing rate against input current", xlabel: "I (model units)", ylabel: "rate (Hz)",
        x: [0, 40], y: [0, Math.max.apply(null, rates.concat([now, 20])) * 1.08],
        series: [{ x: Is, y: rates, cls: "s1" }], marks: [{ x: p.I, y: now, cls: "mk s2" }] });
      f.read.textContent = r.spikes.length + " spikes in " + STEPS * DT + " ms; rate " + now.toFixed(1) +
        " Hz after the first 200 ms" + (any ? "." : " (custom parameters).");
    }
    draw();
  }

  /* ---- Jansen-Rit column: RK4 with a constant drive p, from rest ------------------------------ */
  function jansenRit(root) {
    var DT = 0.001, N = 20000, NFFT = 8192, SHOW = 2000, i;
    var t = new Float64Array(SHOW);
    for (i = 0; i < SHOW; i++) t[i] = (N - SHOW + i + 1) * DT;
    var f = frame(root, NS_NOTE + " The other constants are a = 100/s, b = 50/s, e0 = 2.5/s, v0 = 6 mV, r = 0.56/mV, " +
      "and C1..C4 = C, 0.8 C, 0.25 C, 0.25 C. The run starts from rest with a constant input p and lasts 20 s; " +
      "the plots and the readout use only the last 8.2 s, after most of the start-up transient has gone.");
    var go = scheduler(draw), box = f.controls;
    var S = {
      C: slider(box, { label: "C", unit: "connectivity", min: 50, max: 300, step: 1, value: 135 }, go),
      A: slider(box, { label: "A", unit: "mV", min: 2, max: 6, step: 0.05, value: 3.25 }, go),
      B: slider(box, { label: "B", unit: "mV", min: 10, max: 40, step: 0.5, value: 22 }, go),
      p: slider(box, { label: "p", unit: "pulses/s", min: 50, max: 400, step: 1, value: 220 }, go)
    };
    var svgT = newPlot(f.plots), svgS = newPlot(f.plots);

    function draw() {
      var P = M.jrParams({ C: S.C.get(), A: S.A.get(), B: S.B.get() });
      var r = M.jrSimulate(P, DT, N, S.p.get());
      var tail = r.eeg.subarray(N - NFFT), rh = M.rhythm(tail, DT), shown = r.eeg.subarray(N - SHOW);
      var sp = M.ampSpectrum(r.eeg, DT, NFFT), fs = [], am = [], k, top = 0, near = -1;
      for (k = 0; k < sp.f.length && sp.f[k] <= 50; k++) {
        fs.push(sp.f[k]); am.push(sp.amp[k]);
        if (sp.amp[k] > top) top = sp.amp[k];
        if (rh.freq > 0 && (near < 0 || Math.abs(sp.f[k] - rh.freq) < Math.abs(sp.f[near] - rh.freq))) near = k;
      }
      var live = rh.swing > 0.05, lo = Math.min.apply(null, shown), hi = Math.max.apply(null, shown);
      plot(svgT, { title: "Model EEG, y1 minus y2, against time", xlabel: "time into the run (s)", ylabel: "y1 - y2 (mV)",
        x: [(N - SHOW) * DT, N * DT], y: span(lo, hi, 0.5), series: [{ x: t, y: shown, cls: "s1" }] });
      plot(svgS, { title: "Amplitude spectrum of the last 8.2 seconds", xlabel: "frequency (Hz)", ylabel: "amplitude (mV)",
        x: [0, 50], y: [0, Math.max(top * 1.1, 0.1)], series: [{ x: fs, y: am, cls: "s1" }],
        marks: live && near >= 0 ? [{ x: fs[near], y: am[near], cls: "mk s2" }] : [] });
      f.read.textContent = !live ? "No rhythm: the column settles to a steady level."
        : "Rhythm at " + rh.freq.toFixed(1) + " Hz, peak-to-peak swing " + rh.swing.toFixed(1) + " mV" +
          (rh.trend < 0.8 ? "; it is still dying out." : ".");
    }
    draw();
  }

  /* ---- dipole: potential of one or two current dipoles in a homogeneous sphere ---------------- */
  var STOPS = [[33, 102, 172], [103, 169, 207], [247, 247, 247], [239, 138, 98], [178, 24, 43]];
  function color(v) {
    var x = (Math.max(-1, Math.min(1, v)) + 1) * 2, i = Math.min(3, Math.floor(x)), g = x - i, a = STOPS[i], b = STOPS[i + 1];
    return [0, 1, 2].map(function (k) { return Math.round(a[k] + g * (b[k] - a[k])); });
  }

  function dipole(root) {
    var RAD = 0.09, SIGMA = 0.33, N = 192, TMAX = 98.6, MOM = 1e-9, SEP = 0.012;
    var f = frame(root, NS_NOTE + " One homogeneous sphere of radius 90 mm and 0.33 S/m, 64 electrodes, average reference, " +
      "a moment of 1 nA m per dipole. Tilt 0 is along the local radius and 90 is tangential to the sphere. One dipole sits on the " +
      "axis below the top of the head. With the second dipole on, the pair sits 24 mm apart on the same depth shell, centred on the axis, with opposite signs.");
    var go = scheduler(draw), box = f.controls;
    var S = {
      depth: slider(box, { label: "Depth below the scalp", unit: "mm", min: 10, max: 60, step: 1, value: 20 }, go),
      tilt: slider(box, { label: "Tilt from radial", unit: "degrees", min: 0, max: 90, step: 1, value: 45 }, go)
    };
    var row = h("div", "live-check", undefined, box), chk = h("input", "", undefined, row);
    chk.type = "checkbox"; chk.id = "live-" + (++uid);
    h("label", "", " Second dipole", row).htmlFor = chk.id;
    chk.addEventListener("change", go);
    var side = newPlot(f.plots);
    side.setAttribute("viewBox", "-100 -106 200 122");
    var mapBox = h("div", "", undefined, f.plots), cv = h("canvas", "", undefined, mapBox);
    cv.width = cv.height = N;
    cv.setAttribute("role", "img");
    cv.setAttribute("aria-label", "Scalp potential map, top view, nose up");
    var bar = h("div", "live-bar", undefined, mapBox), lab = h("div", "live-barlab", undefined, mapBox);
    bar.style.background = "linear-gradient(90deg," + STOPS.map(function (c) { return "rgb(" + c.join(",") + ")"; }).join(",") + ")";
    var labs = [h("span", "", "", lab), h("span", "", "0 \u00b5V", lab), h("span", "", "", lab)];
    var elec = M.fibonacciCap(64, RAD, TMAX), pts = [], idx = [], px, py, PAD = 1.05, MAPR = N / 2 / PAD;
    for (py = 0; py < N; py++) for (px = 0; px < N; px++) {
      var X = ((px + 0.5) / N * 2 - 1) * PAD, Y = (1 - (py + 0.5) / N * 2) * PAD, rho = Math.sqrt(X * X + Y * Y);
      if (rho > 1) continue;
      var th = rho * TMAX * Math.PI / 180, ph = Math.atan2(Y, X);
      pts.push([RAD * Math.sin(th) * Math.cos(ph), RAD * Math.sin(th) * Math.sin(ph), RAD * Math.cos(th)]);
      idx.push(py * N + px);
    }

    function draw() {
      var two = chk.checked, g = M.dipoleSetup(RAD, S.depth.get() / 1000, S.tilt.get(), two, 2 * SEP, MOM);
      var pos = g.pos, ori = g.ori;
      var mean = 0, k;
      var vp = M.eegSphere(pts, pos, ori, SIGMA, false), ve0 = M.eegSphere(elec, pos, ori, SIGMA, false);
      for (k = 0; k < ve0.length; k++) mean += ve0[k] / ve0.length;
      var peak = 0;
      for (k = 0; k < vp.length; k++) { vp[k] -= mean; peak = Math.max(peak, Math.abs(vp[k])); }
      var ctx = cv.getContext("2d"), img = ctx.createImageData(N, N), c;
      for (k = 0; k < idx.length; k++) {
        c = color(vp[k] / (peak || 1));
        img.data[idx[k] * 4] = c[0]; img.data[idx[k] * 4 + 1] = c[1]; img.data[idx[k] * 4 + 2] = c[2]; img.data[idx[k] * 4 + 3] = 255;
      }
      ctx.clearRect(0, 0, N, N);
      ctx.putImageData(img, 0, 0);
      var st = getComputedStyle(root), ink = st.getPropertyValue("--live-mut").trim() || "#666";
      ctx.strokeStyle = ink; ctx.fillStyle = ink; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(N / 2, N / 2, MAPR, 0, 2 * Math.PI); ctx.stroke();
      elec.forEach(function (e) {
        var pol = Math.acos(e[2] / RAD) * 180 / Math.PI / TMAX * MAPR, az = Math.atan2(e[1], e[0]);
        ctx.fillRect(N / 2 + pol * Math.cos(az) - 1, N / 2 - pol * Math.sin(az) - 1, 2, 2);
      });
      ctx.beginPath(); ctx.moveTo(N / 2 - 8, N / 2 - MAPR + 1); ctx.lineTo(N / 2, N / 2 - MAPR - 4); ctx.lineTo(N / 2 + 8, N / 2 - MAPR + 1); ctx.stroke();
      var pk = (peak * 1e6).toPrecision(2);
      labs[0].textContent = "\u2212" + pk; labs[2].textContent = "+" + pk + " \u00b5V";
      var s = '<path class="axis" d="M-90 0A90 90 0 0 1 90 0"/>' +
        '<text style="font-size:8px" x="0" y="-97" text-anchor="middle">scalp, side view</text>' +
        '<line class="axis" x1="-90" x2="-70" y1="10" y2="10"/><text style="font-size:8px" x="-66" y="10" dy="0.35em">20 mm</text>';
      pos.forEach(function (p, n) {
        var x = p[0] * 1000, y = -p[2] * 1000, d = [ori[n][0], -ori[n][2]], m = Math.hypot(d[0], d[1]) || 1;
        d = [d[0] / m, d[1] / m];
        var cls = n ? "s3" : "s2", tx = x + 11 * d[0], ty = y + 11 * d[1];
        s += '<line class="' + cls + '" stroke-width="2.5" x1="' + (x - 11 * d[0]) + '" y1="' + (y - 11 * d[1]) + '" x2="' + tx + '" y2="' + ty + '"/>' +
          '<polygon class="' + cls + '" points="' + tx + "," + ty + " " + (tx - 6 * d[0] + 3 * d[1]) + "," + (ty - 6 * d[1] - 3 * d[0]) +
          " " + (tx - 6 * d[0] - 3 * d[1]) + "," + (ty - 6 * d[1] + 3 * d[0]) + '"/>';
      });
      side.innerHTML = s;
      side.setAttribute("aria-label", "Side view of the head with the dipole position and direction");
      f.read.textContent = "Largest |V| on the scalp " + pk + " \u00b5V" + (two ? " (both dipoles)" : "") + "; blue is negative, red positive.";
    }
    draw();
  }

  var WIDGETS = { neuron: neuron, jansen_rit: jansenRit, dipole: dipole };
  function start() {
    var nodes = document.querySelectorAll("[data-live]");
    for (var i = 0; i < nodes.length; i++) {
      var node = nodes[i], make = WIDGETS[node.getAttribute("data-live")];
      if (!make || node.getAttribute("data-live-started")) continue;
      node.setAttribute("data-live-started", "1");
      node.textContent = "";
      node.className += " live";
      make(node);
    }
    if (nodes.length && document.body && !start.watching) {
      start.watching = true;
      new MutationObserver(function () { redraws.forEach(function (d) { d(); }); })
        .observe(document.body, { attributes: true, attributeFilter: ["data-md-color-scheme"] });
    }
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
  if (window.document$) window.document$.subscribe(start);
})();
