/* Model equations of the live docs widgets: pure functions, no dependencies.
   Each follows its jaxfne kernel in the same order of operations, so the browser and the library
   agree to rounding (tests/test_live_models.py compares them in float64):
     izhTrace    simulate_eig_izhikevich, update_order "default", noise 0, no coupling (emitters.py)
     jrSimulate  simulate_jansen_rit, RK4 with p held over each step (emitters_jansen_rit.py)
     eegSphere   eeg_sphere_leadfield (fields/head.py)
   Units: Izhikevich in mV and ms with the current in the model's own units; Jansen-Rit in mV and
   seconds; EEG in V for dipole moments in A m, positions in m. */
(function (root) {
  "use strict";

  var IZH_PRESETS = {
    RS: { a: 0.02, b: 0.2, c: -65, d: 8 },
    IB: { a: 0.02, b: 0.2, c: -55, d: 4 },
    CH: { a: 0.02, b: 0.2, c: -50, d: 2 },
    FS: { a: 0.1, b: 0.2, c: -65, d: 2 },
    LTS: { a: 0.02, b: 0.25, c: -65, d: 2 },
    RZ: { a: 0.1, b: 0.26, c: -65, d: 2 }
  };

  /* One neuron: p = {a, b, c, d, I, dt, steps}. Each step is a simultaneous Euler step of v and u,
     then the test v >= 30 and the reset; the stored v is the value after the reset, as in jaxfne.
     spikes holds the step indices. */
  function izhTrace(p) {
    var n = p.steps, dt = p.dt, a = p.a, b = p.b, c = p.c, d = p.d, I = p.I;
    var v = p.v0 === undefined ? -65 : p.v0;
    var u = p.u0 === undefined ? b * v : p.u0;
    var vs = new Float64Array(n), us = new Float64Array(n), spikes = [];
    for (var i = 0; i < n; i++) {
      var dv = 0.04 * v * v + 5 * v + 140 - u + I;
      var du = a * (b * v - u);
      var vn = v + dt * dv;
      var un = u + dt * du;
      if (vn >= 30) { spikes.push(i); v = c; u = un + d; } else { v = vn; u = un; }
      vs[i] = v;
      us[i] = u;
    }
    return { v: vs, u: us, spikes: spikes };
  }

  /* Firing rate in Hz over 800 ms after a 200 ms settling time. */
  function izhRate(p, I) {
    var q = { a: p.a, b: p.b, c: p.c, d: p.d, I: I, dt: p.dt, steps: Math.round(1000 / p.dt) };
    var s = izhTrace(q).spikes, from = 200 / p.dt, k = 0;
    for (var i = 0; i < s.length; i++) if (s[i] >= from) k++;
    return k / 0.8;
  }

  function jrParams(o) {
    var C = o.C === undefined ? 135 : o.C;
    return {
      A: o.A === undefined ? 3.25 : o.A, B: o.B === undefined ? 22 : o.B, a: 100, b: 50,
      C1: C, C2: 0.8 * C, C3: 0.25 * C, C4: 0.25 * C, e0: 2.5, v0: 6, r: 0.56
    };
  }

  function sigmoid(v, e0, v0, r) {
    return 2 * e0 * (1 / (1 + Math.exp(r * (v0 - v))));
  }

  /* Right-hand side of the six states [y0, y1, y2, d0, d1, d2] at input level p. */
  function jrRhs(s, p, P) {
    var A = P.A, B = P.B, a = P.a, b = P.b, C1 = P.C1, C2 = P.C2, C3 = P.C3, C4 = P.C4;
    var y0 = s[0], y1 = s[1], y2 = s[2], d0 = s[3], d1 = s[4], d2 = s[5];
    var sp = sigmoid(y1 - y2, P.e0, P.v0, P.r);
    var se = sigmoid(C1 * y0, P.e0, P.v0, P.r);
    var si = sigmoid(C3 * y0, P.e0, P.v0, P.r);
    return [
      d0, d1, d2,
      A * a * sp - 2 * a * d0 - a * a * y0,
      A * a * (p + C2 * se) - 2 * a * d1 - a * a * y1,
      B * b * C4 * si - 2 * b * d2 - b * b * y2
    ];
  }

  /* n RK4 steps of dt seconds from rest; drive is a number or an array of p per step.
     Returns the six states after each step and eeg = y1 - y2 (mV). */
  function jrSimulate(P, dt, n, drive) {
    var s = [0, 0, 0, 0, 0, 0], y = [], eeg = new Float64Array(n), j;
    function axpy(x, h, k) {
      var o = [];
      for (j = 0; j < 6; j++) o.push(x[j] + h * k[j]);
      return o;
    }
    for (var i = 0; i < n; i++) {
      var p = typeof drive === "number" ? drive : drive[i];
      var k1 = jrRhs(s, p, P);
      var k2 = jrRhs(axpy(s, 0.5 * dt, k1), p, P);
      var k3 = jrRhs(axpy(s, 0.5 * dt, k2), p, P);
      var k4 = jrRhs(axpy(s, dt, k3), p, P);
      var nx = [];
      for (j = 0; j < 6; j++) nx.push(s[j] + (dt / 6) * (k1[j] + 2 * k2[j] + 2 * k3[j] + k4[j]));
      s = nx;
      y.push(s);
      eeg[i] = s[1] - s[2];
    }
    return { y: y, eeg: eeg };
  }

  /* In-place radix-2 FFT of re, im (length a power of two). */
  function fft(re, im) {
    var n = re.length, i, j = 0, k, t;
    for (i = 1; i < n; i++) {
      var bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) { t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
    }
    for (var len = 2; len <= n; len <<= 1) {
      var ang = -2 * Math.PI / len;
      for (i = 0; i < n; i += len) {
        for (k = 0; k < len / 2; k++) {
          var wr = Math.cos(ang * k), wi = Math.sin(ang * k);
          var xr = re[i + k + len / 2] * wr - im[i + k + len / 2] * wi;
          var xi = re[i + k + len / 2] * wi + im[i + k + len / 2] * wr;
          re[i + k + len / 2] = re[i + k] - xr; im[i + k + len / 2] = im[i + k] - xi;
          re[i + k] += xr; im[i + k] += xi;
        }
      }
    }
  }

  /* Amplitude spectrum of the last nfft samples of x (Hann window, mean removed), in the units of
     x, for frequencies 0 .. Nyquist. dt in seconds gives f in Hz. */
  function ampSpectrum(x, dt, nfft) {
    var re = new Float64Array(nfft), im = new Float64Array(nfft), i, mean = 0, wsum = 0;
    var off = x.length - nfft;
    for (i = 0; i < nfft; i++) mean += x[off + i] / nfft;
    for (i = 0; i < nfft; i++) {
      var w = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / nfft);
      re[i] = (x[off + i] - mean) * w;
      wsum += w;
    }
    fft(re, im);
    var f = [], amp = [];
    for (i = 0; i <= nfft / 2; i++) {
      f.push(i / (nfft * dt));
      amp.push(2 * Math.sqrt(re[i] * re[i] + im[i] * im[i]) / wsum);
    }
    return { f: f, amp: amp };
  }

  /* Swing, trend and frequency of x (samples dt seconds apart): swing is max - min; trend is the swing
     of the second half over that of the first (below 1 while the oscillation dies out); freq counts
     upward crossings of the mid level through a band of 10% of the swing (0 with under three). */
  function rhythm(x, dt) {
    var n = x.length, lo = Infinity, hi = -Infinity, i, a, b;
    function half(from, to) {
      var l = Infinity, h = -Infinity;
      for (var k = from; k < to; k++) { if (x[k] < l) l = x[k]; if (x[k] > h) h = x[k]; }
      return h - l;
    }
    for (i = 0; i < n; i++) { if (x[i] < lo) lo = x[i]; if (x[i] > hi) hi = x[i]; }
    var mid = (lo + hi) / 2, band = 0.1 * (hi - lo), up = x[0] > mid, first = -1, last = -1, count = 0;
    for (i = 1; i < n; i++) {
      if (!up && x[i] > mid + band) { up = true; count++; if (first < 0) first = i; last = i; }
      else if (up && x[i] < mid - band) up = false;
    }
    a = half(0, n >> 1); b = half(n >> 1, n);
    return { swing: hi - lo, trend: b / Math.max(a, 1e-12), freq: count > 2 ? (count - 1) / ((last - first) * dt) : 0 };
  }

  /* n points on a Fibonacci cap of the given radius, up to maxPolarDeg from the +z axis. */
  function fibonacciCap(n, radius, maxPolarDeg) {
    var out = [], cosMax = Math.cos(maxPolarDeg * Math.PI / 180);
    for (var i = 0; i < n; i++) {
      var j = i + 0.5, th = Math.acos(1 - j / n * (1 - cosMax)), ph = Math.PI * (1 + Math.sqrt(5)) * j;
      out.push([radius * Math.sin(th) * Math.cos(ph), radius * Math.sin(th) * Math.sin(ph), radius * Math.cos(th)]);
    }
    return out;
  }

  /* Potential (V) at the electrodes of a homogeneous sphere centred at the origin from current
     dipoles at pos (m) with moments ori (A m), conductivity sigma (S/m). Frank (1952) closed form;
     the electrodes lie on one sphere that encloses the dipoles. avg subtracts the electrode mean. */
  function eegSphere(elec, pos, ori, sigma, avg) {
    var E = elec.length, R = 0, i, m, k, V = new Float64Array(E), den4 = 4 * Math.PI * sigma;
    for (i = 0; i < E; i++) R += Math.sqrt(elec[i][0] * elec[i][0] + elec[i][1] * elec[i][1] + elec[i][2] * elec[i][2]);
    R /= E;
    for (i = 0; i < E; i++) {
      var e = elec[i], acc = 0;
      for (m = 0; m < pos.length; m++) {
        var r0 = pos[m], q = ori[m], dv = [e[0] - r0[0], e[1] - r0[1], e[2] - r0[2]];
        var d = Math.sqrt(dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]), d3 = d * d * d;
        var dot = e[0] * r0[0] + e[1] * r0[1] + e[2] * r0[2];
        var den = R * (R * R - dot + R * d), s = 0;
        for (k = 0; k < 3; k++) s += (2 * dv[k] / d3 + (e[k] + R * dv[k] / d) / den) * q[k];
        acc += s / den4;
      }
      V[i] = acc;
    }
    if (avg) {
      var mean = 0;
      for (i = 0; i < E; i++) mean += V[i] / E;
      for (i = 0; i < E; i++) V[i] -= mean;
    }
    return V;
  }

  /* Dipoles of the dipole widget in a sphere of radius rad: one dipole on the z axis at the given depth
     below the surface, or (two) a pair on the sphere of radius rad - depth at polar angles -+delta, a
     chord sep apart. The moment is mom times (cos tilt) the local radial plus (sin tilt) the local
     tangential unit vector, with its sign flipped for the second dipole. Lengths in m. */
  function dipoleSetup(rad, depth, tiltDeg, two, sep, mom) {
    var r0 = rad - depth, tilt = tiltDeg * Math.PI / 180, ang = two ? [-Math.asin(sep / 2 / r0), Math.asin(sep / 2 / r0)] : [0];
    var pos = [], ori = [];
    ang.forEach(function (th, n) {
      var sgn = n ? -1 : 1, er = [Math.sin(th), 0, Math.cos(th)], et = [Math.cos(th), 0, -Math.sin(th)];
      pos.push([r0 * er[0], 0, r0 * er[2]]);
      ori.push([0, 1, 2].map(function (k) { return sgn * mom * (Math.cos(tilt) * er[k] + Math.sin(tilt) * et[k]); }));
    });
    return { pos: pos, ori: ori };
  }

  var models = {
    dipoleSetup: dipoleSetup,
    izhPresets: IZH_PRESETS, izhTrace: izhTrace, izhRate: izhRate,
    jrParams: jrParams, jrRhs: jrRhs, jrSimulate: jrSimulate, ampSpectrum: ampSpectrum,
    rhythm: rhythm, fibonacciCap: fibonacciCap, eegSphere: eegSphere
  };
  root.JaxfneLive = root.JaxfneLive || {};
  root.JaxfneLive.models = models;
  if (typeof module !== "undefined" && module.exports) module.exports = models;
})(typeof window !== "undefined" ? window : globalThis);
