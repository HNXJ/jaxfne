"use strict";

var THEME_KEY = "jaxfne-dashboard-theme";
var THEMES = ["system", "light", "dark"];
var theme = "system";
var figureImages = [];
var systemDark = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;

var PALETTE = ["#1565c0", "#ff9800", "#00acc1", "#e53935", "#4caf50", "#8e24aa"];
var DASHES = ["solid", "dash", "dot", "dashdot"];
var GOLD = "#cfb87c";
var STAGES = ["P0", "P1", "P2", "P3", "P4", "P5", "P6", "P7"];

function el(tag, text) {
  var node = document.createElement(tag);
  if (text !== undefined && text !== null) node.textContent = text;
  return node;
}

function link(href, text, cls) {
  var a = el("a", text);
  a.href = href;
  if (cls) a.className = cls;
  return a;
}

// The Paper column: the paper's value, or for a core-method check its analytic reference.
function paperText(c) {
  return c.paper_value || (c.reference ? String(c.reference) : "");
}

function shortSha(sha) {
  return sha ? String(sha).slice(0, 7) : "";
}

/* Verdict chips: text plus symbol, never color alone. */
function chipClass(verdict) {
  if (verdict === "pass" || verdict === "reproduced") return "chip-pass";
  if (verdict === "fail" || verdict === "not reproduced") return "chip-fail";
  if (verdict === "pending") return "chip-pending";
  if (verdict === "reproduced (conditional)") return "chip-conditional";
  if (verdict === "mixed") return "chip-partial";
  return "chip-incomplete";
}

function chipSymbol(verdict) {
  if (verdict === "pass" || verdict === "reproduced") return "✓";
  if (verdict === "fail" || verdict === "not reproduced") return "✗";
  if (verdict === "pending") return "…";
  if (verdict === "reproduced (conditional)") return "◐";
  if (verdict === "mixed") return "◑";
  return "◌";
}

/* Main-lesson states, for one test and for the whole paper: symbol plus text, never color alone. */
var LESSON_CHIPS = {
  "holds": ["✓", "chip-pass"],
  "holds with a condition": ["◐", "chip-conditional"],
  "partly": ["◑", "chip-partial"],
  "fails": ["✗", "chip-fail"],
  "not tested": ["◌", "chip-incomplete"],
  "shown": ["✓", "chip-pass"],
  "shown with conditions": ["◐", "chip-conditional"],
  "partly shown": ["◑", "chip-partial"],
  "not shown": ["✗", "chip-fail"]
};
var LESSON_NONE = "main lesson not stated yet";

function lessonChip(state) {
  var hit = state ? LESSON_CHIPS[state] : null;
  var span = el("span", (hit ? hit[0] : "○") + " " + (state || LESSON_NONE));
  span.className = "chip " + (hit ? hit[1] : "chip-incomplete");
  return span;
}

function lessonKey(paper) {
  return paper.lesson ? paper.lesson.state : "none";
}

function verdictChip(verdict) {
  var span = el("span", chipSymbol(verdict) + " " + verdict);
  span.className = "chip " + chipClass(verdict);
  return span;
}

function statusChip(status) {
  var symbol = "?";
  if (status === "agrees") symbol = "✓";
  else if (status === "differs") symbol = "✗";
  else if (status === "invalid") symbol = "∅";
  else if (status === "pending") symbol = "…";
  var span = el("span", symbol + " " + status);
  var cls = status === "agrees" ? "chip-pass" : status === "pending" ? "chip-pending"
    : status === "differs" ? "chip-fail" : "chip-incomplete";
  span.className = "chip " + cls;
  return span;
}

function passCount(paper) {
  var criteria = paper.criteria || [];
  var k = criteria.filter(function (c) { return c.verdict === "pass"; }).length;
  return k + " of " + criteria.length + " criteria pass";
}

function stageTrack(stage) {
  var current = STAGES.indexOf(stage);
  var list = el("ol");
  list.className = "stage-track";
  list.setAttribute("aria-label", "Stage " + stage + " of P0 to P7");
  STAGES.forEach(function (name, i) {
    var item = el("li", name);
    item.className = i <= current ? "stage-fill" : "stage-empty";
    item.setAttribute("aria-hidden", "true");
    if (i === current) item.title = name + " (current)";
    list.appendChild(item);
  });
  return list;
}

// Files behind each finished stage, at the paper's lane commit.
function stageArtifacts(paper) {
  var list = el("ul");
  list.className = "stage-artifacts small";
  (paper.stage_artifacts || []).forEach(function (s) {
    var item = el("li");
    item.appendChild(el("span", s.stage + ": "));
    s.items.forEach(function (a, i) {
      if (i) item.appendChild(el("span", " · "));
      item.appendChild(link(a.url, a.label));
    });
    list.appendChild(item);
  });
  return list;
}

// Plotly places annotations on a log axis in log10 units; shapes take data units.
function annotY(chart, v) {
  return chart.y && chart.y.log ? Math.log10(v) : v;
}

function axisTitle(axis) {
  var label = (axis && axis.label) || "";
  var unit = (axis && axis.unit) || "";
  return unit ? label + " (" + unit + ")" : label;
}

function groupColors(items) {
  var map = {};
  var next = 0;
  items.forEach(function (item) {
    var g = item.group === undefined || item.group === null ? item.name : item.group;
    if (!(g in map)) map[g] = PALETTE[next++ % PALETTE.length];
  });
  return map;
}

function plotColors() {
  var style = window.getComputedStyle(document.documentElement);
  var fg = style.getPropertyValue("--text").trim();
  var grid = style.getPropertyValue("--plot-grid").trim();
  return {
    fg: fg || "#1b1f24",
    grid: grid || "rgba(0, 0, 0, 0.15)"
  };
}

function storedTheme() {
  try {
    var value = window.localStorage.getItem(THEME_KEY);
    return THEMES.indexOf(value) === -1 ? "system" : value;
  } catch (err) {
    return "system";
  }
}

function storeTheme(choice) {
  try {
    window.localStorage.setItem(THEME_KEY, choice);
  } catch (err) {
    // Storage refused: the choice still holds for this page view.
  }
}

function effectiveTheme() {
  if (theme === "dark") return "dark";
  if (theme === "light") return "light";
  return systemDark && systemDark.matches ? "dark" : "light";
}

function applyTheme(choice) {
  theme = choice;
  document.documentElement.setAttribute("data-theme", choice);
  var toggle = document.getElementById("theme-toggle");
  if (toggle) toggle.title = "Theme: " + choice;
  var effective = effectiveTheme();
  figureImages.forEach(function (img) {
    img.setAttribute("src", effective === "dark" ? img.dataset.dark : img.dataset.light);
  });
  repaintPlots();
}

function setupTheme() {
  var toggle = document.getElementById("theme-toggle");
  if (!toggle) return;
  toggle.addEventListener("click", function () {
    var next = THEMES[(THEMES.indexOf(theme) + 1) % THEMES.length];
    storeTheme(next);
    applyTheme(next);
  });
  if (systemDark) {
    var onSystemChange = function () {
      if (theme === "system") applyTheme("system");
    };
    if (systemDark.addEventListener) systemDark.addEventListener("change", onSystemChange);
    else if (systemDark.addListener) systemDark.addListener(onSystemChange);
  }
}

function repaintPlots() {
  if (!window.__data) return;
  var view = document.getElementById("view");
  purgePlots(view);
  var r = route();
  var paper = null;
  (window.__data.papers || []).forEach(function (p) { if (p.id === r.id) paper = p; });
  if (paper) drawCharts(paper);
}

function renderLinesChart(div, chart) {
  var colors = groupColors(chart.traces || []);
  var seen = {};
  var data = (chart.traces || []).map(function (t) {
    var g = t.group;
    var n = seen[g] === undefined ? 0 : seen[g] + 1;
    seen[g] = n;
    var color = colors[g];
    return {
      x: t.x, y: t.y, name: t.name,
      mode: t.markers_only ? "markers" : "lines+markers",
      marker: { color: color },
      line: { color: color, dash: DASHES[n % DASHES.length] }
    };
  });
  var shapes = [];
  var annotations = [];
  (chart.refs || []).forEach(function (ref) {
    if (ref.kind === "hline") {
      shapes.push({
        type: "line", xref: "paper", x0: 0, x1: 1, yref: "y", y0: ref.y, y1: ref.y,
        line: { color: GOLD, dash: "dash", width: 2 }
      });
      annotations.push({ xref: "paper", x: 1, xanchor: "right", yref: "y", y: annotY(chart, ref.y), text: ref.label, showarrow: false });
    } else if (ref.kind === "band") {
      shapes.push({
        type: "rect", xref: "paper", x0: 0, x1: 1, yref: "y", y0: ref.y0, y1: ref.y1,
        fillcolor: "rgba(207, 184, 124, 0.3)", line: { width: 0 }
      });
      annotations.push({ xref: "paper", x: 1, xanchor: "right", yref: "y", y: annotY(chart, ref.y1), text: ref.label, showarrow: false });
    }
  });
  var palette = plotColors();
  var w = div.clientWidth || 640;
  var layout = {
    title: { text: chart.title },
    autosize: true,
    height: Math.max(320, Math.round(w * 0.75)) + 100,
    xaxis: { title: { text: axisTitle(chart.x) }, mirror: false, showline: true, zeroline: false, gridcolor: palette.grid },
    yaxis: {
      title: { text: axisTitle(chart.y) }, mirror: false, showline: true, zeroline: false,
      gridcolor: palette.grid, type: chart.y && chart.y.log ? "log" : "linear",
      dtick: chart.y && chart.y.log ? "D2" : undefined
    },
    legend: { bgcolor: "rgba(0,0,0,0)", borderwidth: 0, orientation: "h", x: 0, xanchor: "left", y: -0.28, yanchor: "top" },
    shapes: shapes,
    annotations: annotations,
    font: { color: palette.fg },
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    margin: { t: 40, r: 12, b: 150, l: 60 }
  };
  window.Plotly.newPlot(div, data, layout, { responsive: true, displaylogo: false });
}

function renderBarsChart(div, chart) {
  var colors = groupColors(chart.traces || []);
  var data = (chart.traces || []).map(function (t, i) {
    return {
      x: chart.categories, y: t.y, name: t.name, type: "bar",
      marker: { color: colors[t.group === undefined ? t.name : t.group] || PALETTE[i % PALETTE.length] }
    };
  });
  var shapes = [];
  var annotations = [];
  (chart.refs || []).forEach(function (ref) {
    if (ref.kind === "hline") {
      shapes.push({
        type: "line", xref: "paper", x0: 0, x1: 1, yref: "y", y0: ref.y, y1: ref.y,
        line: { color: GOLD, dash: "dash", width: 2 }
      });
      annotations.push({ xref: "paper", x: 1, xanchor: "right", yref: "y", y: annotY(chart, ref.y), text: ref.label, showarrow: false });
    } else if (ref.kind === "band") {
      shapes.push({
        type: "rect", xref: "paper", x0: 0, x1: 1, yref: "y", y0: ref.y0, y1: ref.y1,
        fillcolor: "rgba(207, 184, 124, 0.3)", line: { width: 0 }
      });
      annotations.push({ xref: "paper", x: 1, xanchor: "right", yref: "y", y: annotY(chart, ref.y1), text: ref.label, showarrow: false });
    }
  });
  var palette = plotColors();
  var w = div.clientWidth || 640;
  var layout = {
    title: { text: chart.title },
    autosize: true,
    height: Math.max(320, Math.round(w * 0.75)) + 100,
    barmode: "group",
    xaxis: { title: { text: axisTitle(chart.x) }, mirror: false, showline: true, zeroline: false, gridcolor: palette.grid },
    yaxis: {
      title: { text: axisTitle(chart.y) }, mirror: false, showline: true, zeroline: false,
      gridcolor: palette.grid, type: chart.y && chart.y.log ? "log" : "linear",
      dtick: chart.y && chart.y.log ? "D2" : undefined
    },
    legend: { bgcolor: "rgba(0,0,0,0)", borderwidth: 0, orientation: "h", x: 0, xanchor: "left", y: -0.28, yanchor: "top" },
    shapes: shapes,
    annotations: annotations,
    font: { color: palette.fg },
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    margin: { t: 40, r: 12, b: 150, l: 60 }
  };
  window.Plotly.newPlot(div, data, layout, { responsive: true, displaylogo: false });
}

function evidenceNode(evidence) {
  if (!evidence) return null;
  var path = evidence.path || "";
  if (evidence.url) return link(evidence.url, path, "ev-link");
  return el("span", path);
}

function valueCell(criterion) {
  var cell = document.createElement("td");
  var label = el("div", (criterion.value_label || "") + (criterion.unit ? " [" + criterion.unit + "]" : ""));
  label.className = "small";
  cell.appendChild(label);
  var valueText = criterion.value_text !== undefined && criterion.value_text !== null
    ? String(criterion.value_text) : "—";
  var ev = criterion.evidence || {};
  if (ev.url) cell.appendChild(link(ev.url, valueText, "ev-link"));
  else cell.appendChild(el("span", valueText));
  (criterion.extra || []).forEach(function (x) {
    var line = el("span", (x.label || "") + ": " + (x.value_text !== undefined && x.value_text !== null ? x.value_text : "—"));
    line.className = "extra small";
    cell.appendChild(line);
  });
  return cell;
}

function criteriaTable(paper) {
  var criteria = paper.criteria || [];
  if (!criteria.length) return el("p", "No criteria scored yet.");
  var wrap = document.createElement("div");
  var table = document.createElement("table");
  table.className = "criteria";
  var head = document.createElement("thead");
  var headRow = document.createElement("tr");
  var labels = ["ID", "Claim", "Criterion", "Paper", "Ours", "Verdict", "Reason"];
  labels.forEach(function (h) {
    headRow.appendChild(el("th", h));
  });
  head.appendChild(headRow);
  table.appendChild(head);
  var body = document.createElement("tbody");
  var lastGroup = null;
  criteria.forEach(function (c) {
    var group = c.group === undefined || c.group === null ? "" : String(c.group);
    if (group && group !== lastGroup) {
      var grow = document.createElement("tr");
      grow.className = "group-row";
      var gth = el("th", group);
      gth.colSpan = 7;
      grow.appendChild(gth);
      body.appendChild(grow);
      lastGroup = group;
    }
    var row = document.createElement("tr");
    var idCell = document.createElement("td");
    idCell.appendChild(el("span", c.id || ""));
    row.appendChild(idCell);
    var claimCell = document.createElement("td");
    claimCell.appendChild(el("div", c.claim || ""));
    var est = el("div", "Estimand: " + (c.estimand || ""));
    est.className = "small";
    claimCell.appendChild(est);
    if (c.prereg) {
      var pre = el("div", "Prereg: " + c.prereg);
      pre.className = "small";
      claimCell.appendChild(pre);
    }
    row.appendChild(claimCell);
    var critCell = document.createElement("td");
    critCell.appendChild(el("span", c.criterion || ""));
    row.appendChild(critCell);
    row.appendChild(el("td", paperText(c) || "—"));
    var valCell = valueCell(c);
    row.appendChild(valCell);
    var verdictCell = document.createElement("td");
    verdictCell.appendChild(verdictChip(c.verdict));
    row.appendChild(verdictCell);
    var reasonCell = document.createElement("td");
    reasonCell.appendChild(el("span", c.reason || ""));
    if (!c.reason) reasonCell.classList.add("empty-cell");
    row.appendChild(reasonCell);
    Array.prototype.forEach.call(row.children, function (td, i) {
      var lab = el("span", labels[i] + ": ");
      lab.className = "cell-label";
      td.insertBefore(lab, td.firstChild);
    });
    body.appendChild(row);
  });
  table.appendChild(body);
  wrap.appendChild(table);
  return wrap;
}

/* Main lesson: what the paper set out to show, whether our checks show it, and what departs from the paper. */
function lessonResultLink(paper) {
  var found = null;
  (paper.stage_artifacts || []).forEach(function (s) {
    (s.items || []).forEach(function (a) {
      if (String(a.label).indexOf("result") === 0) found = a;
    });
  });
  return found;
}

function lessonEvidence(t) {
  var cell = document.createElement("td");
  if (t.note) cell.appendChild(el("span", t.note));
  if (t.criteria && t.criteria.length) {
    var ids = el("span", "Criteria " + t.criteria.join(", ") + " of the table below.");
    ids.className = "extra small";
    cell.appendChild(ids);
  }
  if (t.record_url) {
    var rec = el("span");
    rec.className = "extra";
    rec.appendChild(link(t.record_url, t.record, "ev-link"));
    cell.appendChild(rec);
  }
  return cell;
}

function lessonTests(lesson) {
  var wrap = el("div");
  wrap.className = "table-wrap";
  wrap.tabIndex = 0;
  wrap.setAttribute("role", "region");
  wrap.setAttribute("aria-label", "Lesson tests");
  var table = el("table");
  table.className = "criteria lesson-tests";
  var labels = ["Test", "State", "Our evidence"];
  var headRow = el("tr");
  labels.forEach(function (h) { headRow.appendChild(el("th", h)); });
  var head = el("thead");
  head.appendChild(headRow);
  table.appendChild(head);
  var body = el("tbody");
  lesson.tests.forEach(function (t) {
    var row = el("tr");
    var text = document.createElement("td");
    text.appendChild(el("span", t.text));
    if (!t.discriminating) {
      var flag = el("span", "Would pass even if the lesson were false, or follows from the parameters: does not count toward shown.");
      flag.className = "extra small";
      text.appendChild(flag);
    }
    row.appendChild(text);
    var state = document.createElement("td");
    state.appendChild(lessonChip(t.state));
    row.appendChild(state);
    row.appendChild(lessonEvidence(t));
    Array.prototype.forEach.call(row.children, function (td, i) {
      var lab = el("span", labels[i] + ": ");
      lab.className = "cell-label";
      td.insertBefore(lab, td.firstChild);
    });
    body.appendChild(row);
  });
  table.appendChild(body);
  wrap.appendChild(table);
  return wrap;
}

function lessonBox(paper) {
  var lesson = paper.lesson;
  var box = el("section");
  box.className = "lesson-box";
  box.setAttribute("aria-label", "Main lesson");
  box.appendChild(el("h3", "Main lesson"));
  if (paper.question) {
    var q = el("p");
    q.appendChild(el("strong", "Question: "));
    q.appendChild(el("span", paper.question));
    box.appendChild(q);
  }
  var state = el("p");
  state.className = "lesson-state";
  state.appendChild(lessonChip(lesson ? lesson.state : null));
  if (lesson) state.appendChild(el("span", " Lesson fixed " + lesson.chosen + " from the paper's own claims."));
  box.appendChild(state);
  if (lesson) {
    var claim = el("p", lesson.claim);
    claim.className = "lesson-claim";
    box.appendChild(claim);
    box.appendChild(el("p", "Source of the lesson: " + lesson.source)).className = "small";
    box.appendChild(lessonTests(lesson));
    box.appendChild(el("h4", "Conditions"));
    if (lesson.conditions.length) {
      var list = el("ul");
      list.className = "lesson-conditions";
      lesson.conditions.forEach(function (c) {
        var item = el("li");
        item.appendChild(el("span", c.kind)).className = "tag";
        item.appendChild(el("span", " " + c.text));
        list.appendChild(item);
      });
      box.appendChild(list);
    } else {
      box.appendChild(el("p", "No conditions listed.")).className = "empty";
    }
  }
  var strict = el("p");
  strict.className = "lesson-strict";
  strict.appendChild(el("strong", "Strict result: "));
  strict.appendChild(classChip(paper["class"]));
  if (paper.verdict && paper.verdict !== paper["class"]) {
    strict.appendChild(el("span", " "));
    strict.appendChild(verdictChip(paper.verdict));
  }
  var scoreLine = (paper.criteria || []).length ? passCount(paper)
    : paper.replica ? replicaText(paper.replica) : "no criteria scored yet";
  strict.appendChild(el("span", " " + scoreLine + "."));
  box.appendChild(strict);
  var links = el("p");
  links.className = "lesson-links small";
  if (paper.notebook) links.appendChild(link(paper.notebook, "Notebook", "ev-link"));
  var res = lessonResultLink(paper);
  if (res) {
    if (links.firstChild) links.appendChild(el("span", " · "));
    links.appendChild(link(res.url, "Result file", "ev-link"));
  }
  if (links.firstChild) box.appendChild(links);
  return box;
}

/* Static PNG rendered from the same data by scripts/build_dashboard_figures.py.
 * Each figure ships as name.png plus name.dark.png; the src follows the theme. */
function staticFigure(paper, chart) {
  var box = el("details");
  box.className = "static-fig";
  box.appendChild(el("summary", "Static figure"));
  var img = el("img");
  img.dataset.light = "figures/" + paper.id + "-" + chart.id + ".png";
  img.dataset.dark = "figures/" + paper.id + "-" + chart.id + ".dark.png";
  img.src = effectiveTheme() === "dark" ? img.dataset.dark : img.dataset.light;
  img.alt = chart.title + " (static)";
  img.loading = "lazy";
  img.addEventListener("error", function () { box.hidden = true; });
  box.appendChild(img);
  figureImages.push(img);
  return box;
}

function dataTable(chart) {
  var box = el("details");
  box.appendChild(el("summary", "Data table"));
  var table = el("table");
  table.className = "data-table";
  var hr = el("tr");
  ["Series", chart.kind === "bars" ? "Category" : axisTitle(chart.x), axisTitle(chart.y) || "value"].forEach(function (h) {
    hr.appendChild(el("th", h));
  });
  table.appendChild(hr);
  (chart.traces || []).forEach(function (t) {
    var xs = chart.kind === "bars" ? chart.categories : t.x;
    (t.y || []).forEach(function (y, i) {
      var row = el("tr");
      row.appendChild(el("td", t.name));
      row.appendChild(el("td", xs && xs[i] !== undefined ? String(xs[i]) : ""));
      row.appendChild(el("td", y === null || y === undefined ? "—" : String(y)));
      table.appendChild(row);
    });
  });
  box.appendChild(table);
  return box;
}

function chartsSection(paper) {
  var charts = paper.charts || [];
  var section = document.createElement("div");
  if (!charts.length) {
    section.appendChild(el("p", "No charts."));
    return section;
  }
  var grid = el("div");
  grid.className = "chart-grid";
  charts.forEach(function (chart) {
    var fig = el("figure");
    fig.className = "chart-fig";
    var div = el("div");
    div.className = "chart-div";
    div.id = "chart-" + paper.id + "-" + chart.id;
    fig.appendChild(div);
    var caption = el("figcaption", (chart.caption || ""));
    fig.appendChild(caption);
    fig.appendChild(staticFigure(paper, chart));
    fig.appendChild(dataTable(chart));
    var ev = evidenceNode(chart.evidence);
    if (ev) {
      var evLine = el("div");
      evLine.className = "small";
      evLine.appendChild(el("span", "Evidence: "));
      evLine.appendChild(ev);
      fig.appendChild(evLine);
    }
    grid.appendChild(fig);
  });
  section.appendChild(grid);
  return section;
}

function sensScale(values) {
  var nums = values.filter(function (v) { return typeof v === "number" && isFinite(v); });
  if (!nums.length) return null;
  var lo = Math.min.apply(null, nums);
  var hi = Math.max.apply(null, nums);
  if (lo === hi) { lo -= 1; hi += 1; }
  var pad = (hi - lo) * 0.08;
  return { lo: lo - pad, hi: hi + pad };
}

function sensRowViz(run, row) {
  var wrap = el("div");
  wrap.className = "sens-metric";
  var head = el("div", (row.metric || "") + (row.unit ? " [" + row.unit + "]" : ""));
  wrap.appendChild(head);
  var refRange = row.ref_range || null;
  var scale = sensScale([row.value, row.ref].concat(refRange || []));
  if (row.value === null || row.value === undefined || scale === null) {
    wrap.appendChild(el("div", "value: —"));
    var nums0 = el("div", "ref " + String(row.ref) +
      (refRange ? ", range " + refRange[0] + "–" + refRange[1] : ""));
    nums0.className = "sens-nums";
    wrap.appendChild(nums0);
    return wrap;
  }
  var pos = function (v) {
    return String(Math.max(0, Math.min(100, (v - scale.lo) / (scale.hi - scale.lo) * 100))) + "%";
  };
  var track = el("div");
  track.className = "sens-track";
  track.setAttribute("role", "img");
  track.setAttribute("aria-label", (row.metric || "") + ": value " + row.value +
    ", ref " + row.ref + (refRange ? ", range " + refRange[0] + " to " + refRange[1] : ""));
  if (refRange) {
    var band = el("div");
    band.className = "sens-band";
    band.style.left = pos(Math.min(refRange[0], refRange[1]));
    band.style.width = "calc(" + pos(Math.max(refRange[0], refRange[1])) + " - " + pos(Math.min(refRange[0], refRange[1])) + ")";
    track.appendChild(band);
  }
  if (typeof row.ref === "number" && isFinite(row.ref)) {
    var tick = el("div");
    tick.className = "sens-tick";
    tick.style.left = pos(row.ref);
    track.appendChild(tick);
  }
  var dot = el("div");
  dot.className = "sens-dot";
  dot.style.left = pos(row.value);
  track.appendChild(dot);
  wrap.appendChild(track);
  var nums = el("div", "value " + row.value + "; ref " + row.ref +
    (refRange ? "; range " + refRange[0] + "–" + refRange[1] : ""));
  nums.className = "sens-nums";
  wrap.appendChild(nums);
  return wrap;
}

function sensitivitySection(paper) {
  var runs = paper.sensitivity || [];
  var section = document.createElement("div");
  if (!runs.length) {
    section.appendChild(el("p", "No sensitivity runs."));
    return section;
  }
  runs.forEach(function (run) {
    var box = el("div");
    box.className = "sens-run";
    var head = el("div");
    var title = el("strong", (run.id || "") + ": " + (run.label || ""));
    head.appendChild(title);
    head.appendChild(el("span", " "));
    head.appendChild(statusChip(run.status));
    box.appendChild(head);
    if (run.note) {
      var note = el("div", run.note);
      note.className = "small";
      box.appendChild(note);
    }
    (run.rows || []).forEach(function (row) {
      box.appendChild(sensRowViz(run, row));
    });
    section.appendChild(box);
  });
  return section;
}

function preregsSection(paper) {
  var preregs = paper.preregs || [];
  if (!preregs.length) return el("p", "No preregistrations yet.");
  var list = el("ul");
  list.className = "preregs";
  preregs.forEach(function (p) {
    var item = document.createElement("li");
    item.appendChild(el("span", (p.id || "") + " — signed " + (p.signed || "") + (p.retrospective ? " (after the runs)" : "") + " — "));
    if (p.url) item.appendChild(link(p.url, p.path || p.url, "ev-link"));
    else item.appendChild(el("span", p.path || ""));
    list.appendChild(item);
  });
  return list;
}

function openSection(paper) {
  var open = paper.open || [];
  if (!open.length) return el("p", "None.");
  var list = el("ul");
  list.className = "open-list";
  open.forEach(function (text) {
    list.appendChild(el("li", text));
  });
  return list;
}

/* ---- v2: classes, tabs, model pages ---- */

var CLASSES = [
  { id: "reproduced", label: "Reproduced", chip: "chip-pass", symbol: "✓",
    def: "Every primary criterion of a signed preregistration passes." },
  { id: "reproduced (conditional)", label: "Reproduced (conditional)", chip: "chip-conditional", symbol: "◐",
    def: "A signed preregistration passes under a stated condition, shown beside the class." },
  { id: "mixed", label: "Mixed", chip: "chip-partial", symbol: "◑",
    def: "A signed preregistration scored with some primary criteria reproduced and others missed, named beside the class." },
  { id: "pending", label: "Pending", chip: "chip-incomplete", symbol: "◔",
    def: "A signed preregistration scored without a pass. The paper stays open until a failure is proven; failed criteria and panels are shown." },
  { id: "in progress", label: "In progress", chip: "chip-incomplete", symbol: "…",
    def: "On the replication pipeline (P0–P7) with no signed preregistration scored yet; the stage track shows how far it is." },
  { id: "not started", label: "Not started", chip: "chip-incomplete", symbol: "○",
    def: "Planned for a release; no work on the pipeline yet." },
  { id: "core method", label: "Core method checks", chip: "chip-accent", symbol: "◈",
    def: "Analytic checks of a core method against independent references (closed forms, hand values, other simulators), scored by a script; not a paper replication." }
];
var SCORED_CLASSES = ["reproduced", "reproduced (conditional)", "mixed", "pending"];
var TABS = ["overview", "models", "validation", "figures", "notebooks", "roadmap", "method"];

function classInfo(id) {
  var hit = null;
  CLASSES.forEach(function (c) { if (c.id === id) hit = c; });
  return hit || { id: id, label: String(id), chip: "chip-incomplete", symbol: "?", def: "" };
}

function classChip(id) {
  var info = classInfo(id);
  var span = el("span", info.symbol + " " + info.label);
  span.className = "chip chip-class " + info.chip;
  span.title = info.def;
  return span;
}

function clear(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
}

function scored(papers) {
  return papers.filter(function (p) { return SCORED_CLASSES.indexOf(p["class"]) >= 0; });
}

function countVerdicts(papers) {
  var n = { pass: 0, fail: 0, pending: 0 };
  papers.forEach(function (p) {
    (p.criteria || []).forEach(function (c) { if (c.verdict in n) n[c.verdict] += 1; });
  });
  return n;
}

function kpi(value, label) {
  var box = el("div");
  box.className = "kpi";
  box.appendChild(el("div", String(value))).className = "kpi-value";
  box.appendChild(el("div", label)).className = "kpi-label";
  return box;
}

/* Markdown with TeX: math is cut out before marked runs and rendered by KaTeX afterwards. */
function renderMarkdown(text) {
  var box = el("div");
  box.className = "model-md";
  if (!window.marked) {
    var pre = el("pre", text);
    box.appendChild(pre);
    return box;
  }
  var math = [];
  var cut = text.replace(/\$\$([\s\S]+?)\$\$/g, function (_, tex) {
    math.push({ tex: tex, display: true });
    return "@@MATH" + (math.length - 1) + "@@";
  }).replace(/\$([^$\n]+?)\$/g, function (_, tex) {
    math.push({ tex: tex, display: false });
    return "@@MATH" + (math.length - 1) + "@@";
  });
  var html = window.marked.parse(cut);
  html = html.replace(/@@MATH(\d+)@@/g, function (_, i) {
    var m = math[Number(i)];
    if (window.katex) {
      return window.katex.renderToString(m.tex, { displayMode: m.display, throwOnError: false });
    }
    var esc = m.tex.replace(/&/g, "&amp;").replace(/</g, "&lt;");
    return m.display ? "<pre>" + esc + "</pre>" : "<code>" + esc + "</code>";
  });
  box.innerHTML = html; // committed, reviewed files from this repository only
  return box;
}

/* The lesson claim on a card: its first sentence, cut at a word boundary. */
function claimLine(claim) {
  var first = String(claim).split(/\.\s+(?=[A-Z])/)[0];
  if (first.length <= 200) return first + (first.length < claim.length ? "." : "");
  return first.slice(0, 200).replace(/\s+\S*$/, "") + "…";
}

function paperCard(paper) {
  var card = el("a");
  card.className = "card";
  card.href = "#model/" + paper.id;
  card.dataset.lesson = paper["class"] === "core method" ? "core" : lessonKey(paper);
  card.appendChild(el("h3", paper.title));
  card.appendChild(el("p", (paper.citation || "") + " · release " + (paper.release || ""))).className = "small";
  var chips = el("p");
  chips.appendChild(classChip(paper["class"]));
  if (paper.verdict && paper.verdict !== paper["class"]) {
    chips.appendChild(el("span", " "));
    chips.appendChild(verdictChip(paper.verdict));
    if (paper.verdict_note) chips.appendChild(el("span", " " + paper.verdict_note));
  }
  var summary = paper.verdict_summary || null;
  if (summary && summary.library) {
    chips.appendChild(el("span", " "));
    var lib = el("span", "Library " + summary.library.stage + ": ");
    lib.appendChild(verdictChip(summary.library.verdict));
    chips.appendChild(lib);
  }
  if (summary && summary.kind === "core_method" && summary.methods) {
    chips.appendChild(el("span", " "));
    var meth = el("span", "Methods: ");
    meth.appendChild(verdictChip(summary.methods));
    chips.appendChild(meth);
  }
  card.appendChild(chips);
  if (paper["class"] !== "core method") {
    var lessonRow = el("p");
    lessonRow.className = "card-lesson";
    lessonRow.appendChild(lessonChip(paper.lesson ? paper.lesson.state : null));
    card.appendChild(lessonRow);
    if (paper.lesson) card.appendChild(el("p", claimLine(paper.lesson.claim))).className = "lesson-claim small";
  }
  if (paper.replica && paper["class"] !== "core method") card.appendChild(el("p", replicaText(paper.replica))).className = "small";
  if (paper.question) card.appendChild(el("p", paper.question));
  if ((paper.criteria || []).length) card.appendChild(el("p", passCount(paper))).className = "pass-count";
  return card;
}

/* Replica score: share of the paper's result panels reproduced (pass 1, partial 0.5); 100 is a full replica. */
function replicaText(r) {
  if (r.score === null || r.score === undefined) return "Replica score: not scored (no panel inventory)";
  var c = r.counts || {};
  return "Replica score " + r.score + "/100 over " + r.panels + " result panels (" +
    (c.pass || 0) + " pass, " + (c.partial || 0) + " partial, " + (c.fail || 0) + " fail, " +
    (c["not run"] || 0) + " not run)" + (r.same_as ? "; inventory of " + r.same_as : "") + stateText(r);
}

/* Panel states (verdict scale): the strict status stays; the state says what a failed or conditional panel means.
   Symbol plus text, never color alone. */
var STATE_CHIPS = {
  "pass": ["✓", "chip-pass"],
  "conditional pass": ["◐", "chip-conditional"],
  "recovery pass (minimal)": ["↻", "chip-accent"],
  "recovery pass (considerable)": ["↻", "chip-accent"],
  "partial": ["◑", "chip-partial"],
  "recovery open": ["↺", "chip-recovery-open"],
  "fail": ["✗", "chip-fail"],
  "missing": ["∅", "chip-incomplete"],
  "not run": ["◌", "chip-incomplete"]
};
var STATE_LEGEND = [
  ["pass", "the criteria close as written."],
  ["conditional pass", "the main lesson holds, with the listed conditions."],
  ["recovery pass", "the strict result failed; a stated adjustment (minimal or considerable) recovers the result, " +
    "the paper's mechanism is kept and a check shows that removing it breaks the result."],
  ["partial", "some criteria close, some do not."],
  ["recovery open", "the strict result failed, a free paper and public code of the panel's model are recorded, and no working recovery " +
    "exists yet. A pass with the authors' code form is stated in the note only; it is not a recovery of this run."],
  ["fail", "the strict result failed, and a free full text with public code of the panel's model is not recorded here; " +
    "the paper may still be open."],
  ["missing", "data or settings needed for a run are not available."],
  ["not run", "no run yet."]
];

function stateChip(state) {
  var hit = STATE_CHIPS[state] || ["?", "chip-incomplete"];
  var span = el("span", hit[0] + " " + state);
  span.className = "chip " + hit[1];
  return span;
}

/* Count line for the states that differ from the strict status; empty when none does. */
function stateText(r) {
  var s = r.states || {};
  var extra = ["conditional pass", "recovery pass (minimal)", "recovery pass (considerable)", "recovery open", "missing"]
    .filter(function (k) { return s[k]; })
    .map(function (k) { return s[k] + " " + k; });
  return extra.length ? "; states: " + extra.join(", ") : "";
}

function stateLegend() {
  var box = el("details");
  box.appendChild(el("summary", "What the states mean"));
  var list = el("ul");
  STATE_LEGEND.forEach(function (row) { list.appendChild(el("li", row[0] + ": " + row[1])); });
  box.appendChild(list);
  box.appendChild(el("p", "The strict result is the verdict under the written criteria, without any adjustment; " +
    "it stays readable beside the state and is the only thing the replica score counts."));
  return box;
}

function replicaPanels(r) {
  var box = el("details");
  box.appendChild(el("summary", "Result panels"));
  if (r.open) {
    var open = el("p", "Open paper: " + r.open.paper + ". Code: " + r.open.code + ". Evidence: " + r.open.evidence + "." +
      (r.open.no_public_code ? " No public code found for: " + r.open.no_public_code.join(", ") + "." : ""));
    open.className = "small";
    box.appendChild(open);
  }
  box.appendChild(stateLegend());
  var list = el("ul");
  (r.items || []).forEach(function (it) {
    var li = el("li");
    li.appendChild(el("strong", it.id + " "));
    li.appendChild(stateChip(it.state || it.status));
    li.appendChild(el("span", " strict result: " + it.status + (it.note ? " (" + it.note + ")" : "")));
    var rec = it.recovery;
    if (rec) {
      var sub = el("ul");
      sub.appendChild(el("li", "Adjustment (" + rec.size + "): " + rec.adjustment));
      sub.appendChild(el("li", "Mechanism kept: " + rec.mechanism_kept));
      sub.appendChild(el("li", "Check that removing it breaks the result: " + rec.mechanism_check));
      sub.appendChild(el("li", "Evidence: " + rec.evidence));
      li.appendChild(sub);
    }
    if ((it.conditions || []).length) {
      var cond = el("ul");
      it.conditions.forEach(function (c) { cond.appendChild(el("li", "Condition: " + c)); });
      li.appendChild(cond);
    }
    if (it.missing) li.appendChild(el("div", "Not available: " + it.missing));
    list.appendChild(li);
  });
  box.appendChild(list);
  return box;
}

/* One row per entry, one cell per criterion; verdicts are copied, never computed. */
var MATRIX_MARKS = ["pass", "fail", "pending", "incomplete"].map(function (v) {
  return chipSymbol(v) + " " + v;
}).join(", ");

function criteriaMatrix(papers, label) {
  var table = el("table");
  table.className = "matrix";
  table.setAttribute("aria-label", label);
  var body = el("tbody");
  CLASSES.forEach(function (c) {
    papers.forEach(function (p) {
      if (p["class"] !== c.id || !(p.criteria || []).length) return;
      var row = el("tr");
      var head = el("th");
      head.scope = "row";
      head.appendChild(link("#model/" + p.id, p.title));
      row.appendChild(head);
      var kind = el("td");
      kind.appendChild(classChip(p["class"]));
      row.appendChild(kind);
      var holder = el("td");
      var cells = el("div");
      cells.className = "matrix-cells";
      p.criteria.forEach(function (k) {
        var cell = link("#model/" + p.id, chipSymbol(k.verdict), "matrix-cell " + chipClass(k.verdict));
        var text = k.id + " " + k.verdict + (k.claim ? ": " + k.claim : "");
        cell.title = text;
        cell.setAttribute("aria-label", text);
        cells.appendChild(cell);
      });
      holder.appendChild(cells);
      row.appendChild(holder);
      body.appendChild(row);
    });
  });
  table.appendChild(body);
  return table;
}

function appendMatrix(view, papers, title, caption) {
  view.appendChild(el("h3", title));
  view.appendChild(el("p", caption)).className = "small";
  var wrap = el("div");
  wrap.className = "table-wrap";
  wrap.appendChild(criteriaMatrix(papers, title));
  view.appendChild(wrap);
}

function renderOverview(view, data) {
  var papers = data.papers || [];
  view.appendChild(el("h2", "Overview"));
  // Paper denominators exclude core-method rows; core checks are counted apart.
  if (data.overview) {
    var o = data.overview;
    var core = o.core_methods || { rows: 0, criteria: { pass: 0, fail: 0, pending: 0 } };
    view.appendChild(el("p", o.papers + " paper replications · criteria pass " +
      o.criteria.pass + " / fail " + o.criteria.fail + " / pending " + o.criteria.pending +
      " · " + core.rows + " core-method rows (" +
      core.criteria.pass + " / " + core.criteria.fail + " / " + core.criteria.pending + ")")).className = "small";
  }
  var kpis = el("div");
  kpis.className = "kpis";
  var planned = data.roadmap || [];
  function extra(c) { return c.id === "not started" ? planned.length : 0; }
  CLASSES.forEach(function (c) {
    var n = papers.filter(function (p) { return p["class"] === c.id; }).length + extra(c);
    kpis.appendChild(kpi(n, c.label));
  });
  var v = countVerdicts(scored(papers));
  kpis.appendChild(kpi(v.pass + " / " + v.fail + " / " + v.pending, "preregistered criteria pass / fail / pending"));
  view.appendChild(kpis);
  function isCore(p) { return p["class"] === "core method"; }
  var lessonGroups = [];
  lessonSummary(view, papers.filter(function (p) { return !isCore(p); }), lessonGroups);
  appendMatrix(view, papers.filter(function (p) { return !isCore(p); }), "Criteria at a glance",
    "Each square is one criterion of a paper replication: " + MATRIX_MARKS + ". The criteria are preregistered, " +
    "except in rows marked In progress: those have no signed preregistration scored yet and are not in the " +
    "preregistered count above. Replications without criteria are listed below.");
  appendMatrix(view, papers.filter(isCore), "Core-method checks",
    "Each square is one check of a core method against a reference: " + MATRIX_MARKS +
    ". These are not paper replications and are not preregistered.");
  CLASSES.forEach(function (c) {
    var group = papers.filter(function (p) { return p["class"] === c.id; });
    if (!group.length && !extra(c)) return;
    var h = el("h3", c.label);
    view.appendChild(h);
    var def = el("p", c.def);
    def.className = "small";
    view.appendChild(def);
    var cards = el("div");
    cards.className = "cards";
    group.forEach(function (p) { cards.appendChild(paperCard(p)); });
    if (extra(c)) planned.forEach(function (r) { cards.appendChild(plannedCard(r)); });
    view.appendChild(cards);
    lessonGroups.push({ heading: h, def: def, cards: cards });
  });
}

/* One line of state counts and a filter; the filter hides cards and any class heading left empty. */
var LESSON_FILTER_STATES = ["shown", "shown with conditions", "partly shown", "not shown", "not tested", "none"];

function lessonSummary(view, papers, groups) {
  var counts = {};
  LESSON_FILTER_STATES.forEach(function (s) { counts[s] = 0; });
  papers.forEach(function (p) { counts[lessonKey(p)] += 1; });
  view.appendChild(el("h3", "Main lesson"));
  view.appendChild(el("p", "Each paper's main lesson, stated from the paper, is shown or not by checks that could have failed. " +
    "Departures from the paper are listed as conditions; the strict result stays beside it.")).className = "small";
  var line = el("p");
  line.className = "lesson-counts";
  line.setAttribute("aria-label", "Main lesson states over " + papers.length + " paper replications");
  LESSON_FILTER_STATES.forEach(function (s) {
    var chip = lessonChip(s === "none" ? null : s);
    chip.appendChild(el("span", " " + counts[s]));
    line.appendChild(chip);
    line.appendChild(el("span", " "));
  });
  view.appendChild(line);
  var label = el("label", "Filter by main lesson: ");
  var select = el("select");
  select.id = "lesson-filter";
  var all = el("option", "All papers (" + papers.length + ")");
  all.value = "";
  select.appendChild(all);
  LESSON_FILTER_STATES.forEach(function (s) {
    var o = el("option", (s === "none" ? LESSON_NONE : s) + " (" + counts[s] + ")");
    o.value = s;
    select.appendChild(o);
  });
  label.appendChild(select);
  var verifiedBtn = el("button", "Verified & Promoted");
  verifiedBtn.id = "verified-promoted-toggle";
  verifiedBtn.type = "button";
  verifiedBtn.setAttribute("aria-pressed", "false");
  verifiedBtn.title = "Show only passed, conditionally passed, and core-method replications (default shows all, including failures).";
  var toolbar = el("div");
  toolbar.className = "toolbar";
  toolbar.appendChild(label);
  toolbar.appendChild(verifiedBtn);
  var shown = el("span");
  shown.className = "small";
  shown.setAttribute("role", "status");
  toolbar.appendChild(shown);
  view.appendChild(toolbar);
  var VERIFIED_STATES = { "shown": true, "shown with conditions": true, "core": true };
  var verifiedOnly = false;
  function applyFilter() {
    var want = select.value;
    var visible = 0;
    var totalShown = 0;
    groups.forEach(function (g) {
      var any = 0;
      Array.prototype.forEach.call(g.cards.children, function (card) {
        var lesson = card.dataset.lesson;
        var hide = verifiedOnly ? !VERIFIED_STATES[lesson] : (want !== "" && lesson !== want);
        card.hidden = hide;
        if (!hide) {
          any += 1;
          totalShown += 1;
          if (lesson !== "planned" && lesson !== "core") visible += 1;
        }
      });
      g.heading.hidden = g.def.hidden = g.cards.hidden = any === 0;
    });
    if (verifiedOnly) {
      shown.textContent = "Showing " + totalShown + " verified & promoted cards (failures remain visible when toggled off).";
    } else {
      shown.textContent = want === "" ? "" : "Showing " + visible + " of " + papers.length + " papers.";
    }
  }
  select.addEventListener("change", function () {
    if (verifiedOnly) {
      verifiedOnly = false;
      verifiedBtn.setAttribute("aria-pressed", "false");
    }
    applyFilter();
  });
  verifiedBtn.addEventListener("click", function () {
    verifiedOnly = !verifiedOnly;
    verifiedBtn.setAttribute("aria-pressed", verifiedOnly ? "true" : "false");
    if (verifiedOnly) select.value = "";
    applyFilter();
  });
}

function plannedCard(r) {
  var card = el("a");
  card.className = "card";
  card.dataset.lesson = "planned";
  card.href = "#roadmap";
  card.appendChild(el("h3", r.model || ""));
  card.appendChild(el("p", "release " + (r.release || ""))).className = "small";
  var chips = el("p");
  chips.appendChild(classChip("not started"));
  card.appendChild(chips);
  if (r.needs) card.appendChild(el("p", "Needs: " + r.needs));
  return card;
}

function renderModels(view, data) {
  view.appendChild(el("h2", "Models"));
  var cards = el("div");
  cards.className = "cards";
  (data.papers || []).forEach(function (p) { cards.appendChild(paperCard(p)); });
  view.appendChild(cards);
}

function renderModel(view, data, paper) {
  var card = el("article");
  card.className = "detail-card";
  card.appendChild(el("h2", paper.title));
  var sub = el("p", (paper.citation || "") + " · release " + (paper.release || "") + " · " + (paper.tier || "") +
    (paper.stage ? " · stage " + paper.stage : ""));
  sub.className = "sub";
  card.appendChild(sub);
  if (paper["class"] !== "core method") card.appendChild(lessonBox(paper));
  var chips = el("p");
  chips.appendChild(classChip(paper["class"]));
  if (paper.verdict) {
    chips.appendChild(el("span", " Preregistered verdict: "));
    chips.appendChild(verdictChip(paper.verdict));
    if (paper.verdict_note) chips.appendChild(el("span", " " + paper.verdict_note));
  }
  card.appendChild(chips);
  if (paper.replica && paper["class"] !== "core method") {
    card.appendChild(el("p", replicaText(paper.replica))).className = "small";
    if ((paper.replica.items || []).length) card.appendChild(replicaPanels(paper.replica));
  }
  var summary = paper.verdict_summary || null;
  if (summary && summary.library) {
    var libLine = el("p");
    libLine.className = "small";
    libLine.appendChild(el("span", "Library path (" + summary.library.stage + "): "));
    libLine.appendChild(verdictChip(summary.library.verdict));
    var libEv = summary.library.evidence || {};
    if (libEv.url) {
      libLine.appendChild(el("span", " — "));
      libLine.appendChild(link(libEv.url, libEv.path || "", "ev-link"));
    }
    card.appendChild(libLine);
  }
  if (paper.stage) card.appendChild(stageTrack(paper.stage));
  if ((paper.stage_artifacts || []).length) card.appendChild(stageArtifacts(paper));
  var lane = paper.lane || {};
  var laneLine = el("p");
  laneLine.className = "small";
  laneLine.appendChild(el("span", "Code and results at " + (lane.branch || "") + " @ "));
  if (lane.sha) laneLine.appendChild(link("https://github.com/hnxj/jaxfne/tree/" + lane.sha, shortSha(lane.sha)));
  card.appendChild(laneLine);
  card.appendChild(el("p", paper.summary || ""));

  var md = el("div");
  md.className = "model-page";
  card.appendChild(md);
  if (paper.page) {
    md.appendChild(el("p", "Loading the model page…"));
    fetch(paper.page).then(function (r) {
      if (!r.ok) throw new Error("missing");
      return r.text();
    }).then(function (text) {
      clear(md);
      md.appendChild(renderMarkdown(text));
    }).catch(function () {
      clear(md);
      md.appendChild(el("p", "The model page did not load."));
    });
  }

  var unscoredClass = SCORED_CLASSES.indexOf(paper["class"]) < 0;
  card.appendChild(el("h3", unscoredClass ? "Declared checks" : "Original and replicated"));
  card.appendChild(criteriaTable(paper));
  card.appendChild(el("h3", "Figures"));
  if ((paper.charts || []).length) card.appendChild(chartsSection(paper));
  else card.appendChild(el("p", "No charts for this paper yet.")).className = "empty";
  if ((paper.sensitivity || []).length) {
    card.appendChild(el("h3", "Sensitivity"));
    card.appendChild(sensitivitySection(paper));
  }
  card.appendChild(el("h3", "Preregistrations"));
  card.appendChild(preregsSection(paper));
  card.appendChild(el("h3", "Open items"));
  card.appendChild(openSection(paper));
  view.appendChild(card);
  drawCharts(paper);
}

function drawCharts(paper) {
  (paper.charts || []).forEach(function (chart) {
    var div = document.getElementById("chart-" + paper.id + "-" + chart.id);
    if (!div) return;
    if (!window.Plotly) {
      div.appendChild(el("p", "The chart library did not load; the static figure and the data table below hold the same values."));
      return;
    }
    try {
      if (chart.kind === "bars") renderBarsChart(div, chart);
      else renderLinesChart(div, chart);
    } catch (e) {
      div.appendChild(el("p", "Chart failed to render; see the data table below."));
    }
  });
}

function renderValidation(view, data) {
  view.appendChild(el("h2", "Validation"));
  view.appendChild(el("p", "Every scored criterion across models. Values are copied from the scorer files at the commits shown; the page computes no verdict.")).className = "small";
  var label = el("label", "Show ");
  var select = el("select");
  ["all", "pass", "fail", "pending"].forEach(function (v) {
    var o = el("option", v);
    o.value = v;
    select.appendChild(o);
  });
  label.appendChild(select);
  view.appendChild(label);
  var table = el("table");
  table.className = "validation";
  var head = el("thead");
  var hr = el("tr");
  table.appendChild(head);
  var body = el("tbody");
  table.appendChild(body);
  view.appendChild(table);
  // Header-click sort, as in the jnwb dashboard: missing values sort last either way.
  var sortIndex = -1;
  var direction = 1;
  var labels = ["Model", "Class", "ID", "Claim", "Paper", "Ours", "Verdict"];
  function rowValues(p, c) {
    return [
      p.title || "",
      classInfo(p["class"]).label,
      c.id + (c.group ? " (" + c.group + ")" : ""),
      c.claim || "",
      paperText(c),
      c.value_text === undefined || c.value_text === null ? "" : String(c.value_text),
      c.verdict || ""
    ];
  }
  function collect() {
    var rows = [];
    (data.papers || []).forEach(function (p) {
      if (p["class"] === "core method") return;
      (p.criteria || []).forEach(function (c) {
        if (select.value !== "all" && c.verdict !== select.value) return;
        rows.push({ p: p, c: c });
      });
    });
    if (sortIndex !== -1) {
      rows.sort(function (a, b) {
        var x = rowValues(a.p, a.c)[sortIndex];
        var y = rowValues(b.p, b.c)[sortIndex];
        if (!x || !y) return !x === !y ? 0 : (!x ? 1 : -1);
        return direction * String(x).localeCompare(String(y));
      });
    }
    return rows;
  }
  function paintHead() {
    clear(hr);
    labels.forEach(function (h, i) {
      var th = el("th", h + (i === sortIndex ? (direction > 0 ? " ▲" : " ▼") : ""));
      th.className = "sortable";
      th.tabIndex = 0;
      th.setAttribute("aria-sort", i !== sortIndex ? "none" : (direction > 0 ? "ascending" : "descending"));
      var choose = function () {
        if (sortIndex === i) direction = -direction;
        else { sortIndex = i; direction = 1; }
        fill();
      };
      th.addEventListener("click", choose);
      th.addEventListener("keydown", function (event) {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          choose();
        }
      });
      hr.appendChild(th);
    });
    head.appendChild(hr);
  }
  function paintRow(p, c, tbody) {
    var row = el("tr");
    var m = el("td");
    m.appendChild(link("#model/" + p.id, p.title));
    row.appendChild(m);
    row.appendChild(el("td", classInfo(p["class"]).label));
    row.appendChild(el("td", c.id + (c.group ? " (" + c.group + ")" : "")));
    row.appendChild(el("td", c.claim || ""));
    row.appendChild(el("td", paperText(c) || "—"));
    row.appendChild(valueCell(c));
    var vc = el("td");
    vc.appendChild(verdictChip(c.verdict));
    row.appendChild(vc);
    Array.prototype.forEach.call(row.children, function (td, i) {
      var lab = el("span", labels[i] + ": ");
      lab.className = "cell-label";
      td.insertBefore(lab, td.firstChild);
    });
    tbody.appendChild(row);
  }
  function fill() {
    paintHead();
    clear(body);
    collect().forEach(function (entry) {
      paintRow(entry.p, entry.c, body);
    });
    fillCore();
  }
  select.addEventListener("change", fill);
  view.appendChild(el("h3", "Core method checks"));
  view.appendChild(el("p", "Checks of core methods against independent references (closed forms, hand values, finite differences, other libraries), grouped by the grammar stage they support. Values are copied from the scorer files at the commits shown; the page computes no verdict.")).className = "small";
  var coreRows = [];
  (data.papers || []).forEach(function (p) {
    if (p["class"] !== "core method") return;
    (p.criteria || []).forEach(function (c) { coreRows.push({ p: p, c: c }); });
  });
  // Rows sort by the first grammar stage of their method, in grammar order.
  var GRAMMAR = ["Emitter", "Source", "Field", "Probe", "Objective", "Optimizer", "RBD/HDP", "Numerics"];
  function grammarRank(p) {
    var g = (p.grammar || [])[0];
    var i = GRAMMAR.indexOf(g);
    return i < 0 ? GRAMMAR.length : i;
  }
  coreRows.sort(function (a, b) { return grammarRank(a.p) - grammarRank(b.p); });
  var coverage = GRAMMAR.map(function (g) {
    var n = coreRows.filter(function (r) { return (r.p.grammar || []).indexOf(g) >= 0; }).length;
    return g + " " + n;
  });
  view.appendChild(el("p", "Checks per stage: " + coverage.join(" · "))).className = "small";
  var coreTable = el("table");
  coreTable.className = "validation";
  var coreHead = el("thead");
  var coreHr = el("tr");
  ["Stage"].concat(labels).forEach(function (h) { coreHr.appendChild(el("th", h)); });
  coreHead.appendChild(coreHr);
  coreTable.appendChild(coreHead);
  var coreBody = el("tbody");
  coreTable.appendChild(coreBody);
  view.appendChild(coreTable);
  function fillCore() {
    clear(coreBody);
    coreRows.forEach(function (r) {
      if (select.value !== "all" && r.c.verdict !== select.value) return;
      paintRow(r.p, r.c, coreBody);
      var row = coreBody.lastChild;
      var td = el("td", (r.p.grammar || []).join(", ") || "—");
      var lab = el("span", "Stage: ");
      lab.className = "cell-label";
      td.insertBefore(lab, td.firstChild);
      row.insertBefore(td, row.firstChild);
    });
  }
  fill();
}

function renderRoadmap(view, data) {
  view.appendChild(el("h2", "Roadmap"));
  view.appendChild(el("p", "Planned models by release; none has a scored run yet. Released results are under " +
    "Models and Validation; unscheduled rows wait for a named target figure or a release slot.")).className = "small";
  var table = el("table");
  table.className = "criteria";
  var hr = el("tr");
  ["Release", "Model", "Needs"].forEach(function (h) { hr.appendChild(el("th", h)); });
  var head = el("thead");
  head.appendChild(hr);
  table.appendChild(head);
  var body = el("tbody");
  (data.roadmap || []).forEach(function (r) {
    var row = el("tr");
    row.appendChild(el("td", r.release || ""));
    row.appendChild(el("td", r.model || ""));
    row.appendChild(el("td", r.needs || ""));
    body.appendChild(row);
  });
  table.appendChild(body);
  view.appendChild(table);
  view.appendChild(el("h3", "Study list"));
  var studies = data.studies || [];
  var statuses = [];
  studies.forEach(function (s) { if (statuses.indexOf(s.status) < 0) statuses.push(s.status); });
  var label = el("label", "Show ");
  var select = el("select");
  ["all"].concat(statuses).forEach(function (v) {
    var o = el("option", v);
    o.value = v;
    select.appendChild(o);
  });
  label.appendChild(select);
  view.appendChild(label);
  var studyTable = el("table");
  studyTable.className = "criteria";
  var studyHead = el("thead");
  var sr = el("tr");
  var studyLabels = ["Status", "Reference", "Result compared"];
  studyLabels.forEach(function (h) { sr.appendChild(el("th", h)); });
  studyHead.appendChild(sr);
  studyTable.appendChild(studyHead);
  var studyBody = el("tbody");
  studyTable.appendChild(studyBody);
  view.appendChild(studyTable);
  function fillStudies() {
    clear(studyBody);
    studies.forEach(function (s) {
      if (select.value !== "all" && s.status !== select.value) return;
      var row = el("tr");
      row.appendChild(el("td", s.status_note ? s.status + " · " + s.status_note : s.status));
      var refCell = el("td");
      // The references page marks italics with asterisks; the dashboard shows plain text.
      var text = (s.reference || "").replace(/\*/g, "");
      if (s.doi) refCell.appendChild(link("https://doi.org/" + s.doi, text));
      else refCell.textContent = text;
      row.appendChild(refCell);
      row.appendChild(el("td", s.result || ""));
      Array.prototype.forEach.call(row.children, function (td, i) {
        var lab = el("span", studyLabels[i] + ": ");
        lab.className = "cell-label";
        td.insertBefore(lab, td.firstChild);
      });
      studyBody.appendChild(row);
    });
  }
  select.addEventListener("change", fillStudies);
  fillStudies();
  if (data.audit) renderAudit(view, data.audit);
}

/* Reference audit (OCMA-J24.1): each audited reference with its three factor scores, -1 to +1. */
function scoreText(v) {
  return v === null || v === undefined ? "–" : Number(v).toFixed(2);
}

function renderAudit(view, audit) {
  var rows = audit.rows || [];
  var agree = audit.agreement || {};
  view.appendChild(el("h3", "Reference audit (OCMA)"));
  var pairs = ["H1", "H2", "H3"].map(function (g) {
    var a = agree[g] || {};
    return g + " " + scoreText(a.alpha) + " (" + scoreText(a.shuffle_p95) + ")";
  });
  view.appendChild(el("p", "H1 mechanism realized in the core, H2 reproduction evidence, H3 dashboard readiness; " +
    "each is scored -1 to +1 by a three-model council, and round-1 agreement (alpha, with the shuffled-baseline " +
    "p95 in brackets) is " + pairs.join(", ") + ".")).className = "small";
  var label = el("label", "Show ");
  var select = el("select");
  var actions = [];
  rows.forEach(function (r) { if (actions.indexOf(r.action) < 0) actions.push(r.action); });
  ["all"].concat(actions).forEach(function (v) {
    var o = el("option", v);
    o.value = v;
    select.appendChild(o);
  });
  label.appendChild(select);
  view.appendChild(label);
  var table = el("table");
  table.className = "criteria";
  var head = el("thead");
  var hr = el("tr");
  var auditLabels = ["Reference", "Section", "H1", "H2", "H3", "Action"];
  auditLabels.forEach(function (h) { hr.appendChild(el("th", h)); });
  head.appendChild(hr);
  table.appendChild(head);
  var body = el("tbody");
  table.appendChild(body);
  view.appendChild(table);
  function fillAudit() {
    clear(body);
    rows.forEach(function (r) {
      if (select.value !== "all" && r.action !== select.value) return;
      var row = el("tr");
      row.appendChild(el("td", r.reference || ""));
      row.appendChild(el("td", r.section || ""));
      row.appendChild(el("td", scoreText(r.H1)));
      row.appendChild(el("td", scoreText(r.H2)));
      row.appendChild(el("td", scoreText(r.H3)));
      row.appendChild(el("td", r.action || ""));
      Array.prototype.forEach.call(row.children, function (td, i) {
        var lab = el("span", auditLabels[i] + ": ");
        lab.className = "cell-label";
        td.insertBefore(lab, td.firstChild);
      });
      body.appendChild(row);
    });
  }
  select.addEventListener("change", fillAudit);
  fillAudit();
}

function renderMethod(view) {
  view.appendChild(el("h2", "Method"));
  var dl = el("dl");
  dl.className = "classes";
  CLASSES.forEach(function (c) {
    var dt = el("dt");
    dt.appendChild(classChip(c.id));
    dl.appendChild(dt);
    dl.appendChild(el("dd", c.def));
  });
  view.appendChild(dl);
  var rules = el("ul");
  [
    "Preregistered criteria and their pass or fail stay visible under every class.",
    "The page computes no verdict: values and verdicts are copied by scripts/build_dashboard_data.py from scorer files at pinned commits, and its --check runs in CI.",
    "Failures carry the same prominence as passes.",
    "Agreement with a paper is claimed only where a paper value sits beside ours in the table.",
    "A replication counts as done with jaxfne only when it runs through the library (B1); a standalone port is labelled as one."
  ].forEach(function (t) { rules.appendChild(el("li", t)); });
  view.appendChild(rules);
}

/* ---- Figures tab: the standalone figure site's manifest, one fetch per page view ---- */

var FIG_MANIFEST_URL = "../figures/manifest.json";
// Read the Docs base, as stated in README.md and pyproject.toml.
var RTD_BASE = "https://jaxfne.readthedocs.io/en/latest/";

// docs/<path>.md -> the RTD page URL; docs/<dir>/index.md -> the folder URL.
function docsUrl(page) {
  var rest = String(page).replace(/^docs\//, "").replace(/\.md$/, "");
  if (rest === "index") return RTD_BASE;
  if (rest.slice(-"/index".length) === "/index") rest = rest.slice(0, -"/index".length);
  return RTD_BASE + rest + "/";
}

function figMatches(fig, query) {
  var hay = ((fig.slug || "") + " " + (fig.title || "") + " " + (fig.panel || "")).toLowerCase();
  return hay.indexOf(query) >= 0;
}

/* A still that follows the theme: the manifest names a light and a dark PNG. */
function figImage(fig, alt) {
  var img = document.createElement("img");
  img.dataset.light = "../figures/" + fig.png;
  img.dataset.dark = "../figures/" + (fig.png_dark || fig.png);
  img.setAttribute("src", effectiveTheme() === "dark" ? img.dataset.dark : img.dataset.light);
  img.alt = alt;
  img.loading = "lazy";
  figureImages.push(img);
  return img;
}

function figCard(fig) {
  var card = el("article");
  card.className = "fig-card";
  var full = link("../figures/" + fig.html, null);
  full.appendChild(figImage(fig, fig.title || ((fig.slug || "") + " " + (fig.panel || ""))));
  card.appendChild(full);
  card.appendChild(el("h4", fig.panel || ""));
  var inter = el("p");
  inter.appendChild(link("../figures/" + fig.html, "Interactive"));
  card.appendChild(inter);
  (fig.docs_pages || []).forEach(function (page) {
    var line = el("p");
    line.className = "small";
    line.appendChild(link(docsUrl(page), page));
    card.appendChild(line);
  });
  if (fig.note) {
    var note = el("p", fig.note);
    note.className = "small";
    card.appendChild(note);
  }
  return card;
}

function paintFigList(box, manifest, query) {
  clear(box);
  figureImages = [];
  var seen = {};
  var slugs = [];
  (manifest.figures || []).forEach(function (fig) {
    if (!figMatches(fig, query)) return;
    if (!seen[fig.slug]) { seen[fig.slug] = []; slugs.push(fig.slug); }
    seen[fig.slug].push(fig);
  });
  slugs.sort();
  if (!slugs.length) {
    box.appendChild(el("p", "No figures match the filter."));
    return;
  }
  slugs.forEach(function (slug) {
    var group = seen[slug];
    var shown = group.filter(function (fig) { return fig.status === "available" && fig.png; });
    var first = shown[0] || group[0];
    var section = el("details");
    section.className = "fig-group";
    var summary = el("summary");
    if (shown.length) summary.appendChild(figImage(shown[0], ""));
    var name = el("span");
    name.appendChild(el("strong", slug));
    name.appendChild(el("span", " — " + (first.title || first.panel || "")));
    var omitted = group.filter(function (fig) { return fig.status !== "available" || !fig.png; })
      .map(function (fig) { return fig.panel; });
    var count = el("span", shown.length + (shown.length === 1 ? " figure" : " figures") +
      (omitted.length ? " · " + omitted.length + " omitted" : ""));
    count.className = "small fig-count";
    name.appendChild(count);
    summary.appendChild(name);
    section.appendChild(summary);
    var grid = el("div");
    grid.className = "fig-grid";
    section.appendChild(grid);
    // Cards are built on first open, so a closed group loads only its cover still.
    function fill() {
      if (!section.open || grid.firstChild) return;
      shown.forEach(function (fig) { grid.appendChild(figCard(fig)); });
    }
    section.addEventListener("toggle", fill);
    if (omitted.length) {
      var line = el("p", "Omitted: " + omitted.join(", "));
      line.className = "small";
      section.appendChild(line);
    }
    if (query) { section.open = true; fill(); }
    box.appendChild(section);
  });
}

function renderFigTab(view, manifest) {
  view.appendChild(el("h2", "Figures"));
  var head = el("p", "build " + String(manifest.build_sha || "unknown").slice(0, 12) +
    " · " + (manifest.figures || []).length + " figures");
  head.className = "small";
  view.appendChild(head);
  var bar = el("div");
  bar.className = "toolbar";
  var label = el("label", "Filter ");
  var input = document.createElement("input");
  input.type = "search";
  input.placeholder = "slug, title or panel";
  input.setAttribute("aria-label", "Filter figures by slug, title or panel");
  label.appendChild(input);
  bar.appendChild(label);
  view.appendChild(bar);
  var box = el("div");
  view.appendChild(box);
  paintFigList(box, manifest, "");
  input.addEventListener("input", function () {
    paintFigList(box, manifest, String(input.value).toLowerCase());
  });
}

function renderFigures(view) {
  if (window.__figsite) {
    renderFigTab(view, window.__figsite);
    return;
  }
  view.appendChild(el("p", "Loading the figure manifest…"));
  fetch(FIG_MANIFEST_URL).then(function (r) {
    if (!r.ok) throw new Error("HTTP " + r.status);
    return r.json();
  }).then(function (manifest) {
    window.__figsite = manifest;
    if (route().tab !== "figures") return;
    var fresh = document.getElementById("view");
    clear(fresh);
    renderFigTab(fresh, manifest);
  }).catch(function (err) {
    if (route().tab !== "figures") return;
    var fresh = document.getElementById("view");
    clear(fresh);
    fresh.appendChild(el("p", "Could not load the figure manifest from " +
      FIG_MANIFEST_URL + ": " + (err && err.message ? err.message : err)));
  });
}

/* ---- Notebooks tab: one executed notebook per paper replication, remaking the paper's figures ---- */

var NB_INDEX_URL = "notebooks/index.json";

function nbCard(nb) {
  var card = el("article");
  card.className = "card nb-card";
  card.appendChild(el("h3", nb.title));
  if (nb.paper) card.appendChild(el("p", nb.paper));
  var meta = el("p", (nb.panels != null ? nb.panels + " panels · " : "") +
    "build " + String(nb.build_sha || "unknown").slice(0, 12));
  meta.className = "sub";
  card.appendChild(meta);
  if (nb.data) {
    var data = el("p", "Data: " + nb.data);
    data.className = "sub";
    card.appendChild(data);
  }
  var open = el("p");
  open.appendChild(link("notebooks/" + nb.html, "Open the full notebook"));
  card.appendChild(open);
  var box = document.createElement("details");
  box.appendChild(el("summary", "Show inline"));
  box.addEventListener("toggle", function () {
    if (!box.open || box.querySelector("iframe")) return;
    var frame = document.createElement("iframe");
    frame.src = "notebooks/" + nb.html;
    frame.title = nb.title;
    frame.loading = "lazy";
    frame.className = "nb-frame";
    box.appendChild(frame);
  });
  card.appendChild(box);
  return card;
}

function renderNbTab(view, index) {
  view.appendChild(el("h2", "Notebooks"));
  var lead = el("p", "Each paper replication as one notebook that remakes the paper's figures from the replication runs. " +
    "Scores and receipts are under Models and Validation.");
  lead.className = "small";
  view.appendChild(lead);
  var list = index.notebooks || [];
  if (!list.length) view.appendChild(el("p", "No notebooks published yet."));
  list.forEach(function (nb) { view.appendChild(nbCard(nb)); });
}

function renderNotebooks(view) {
  if (window.__nbindex) {
    renderNbTab(view, window.__nbindex);
    return;
  }
  view.appendChild(el("p", "Loading the notebook index…"));
  fetch(NB_INDEX_URL).then(function (r) {
    if (!r.ok) throw new Error("HTTP " + r.status);
    return r.json();
  }).then(function (index) {
    window.__nbindex = index;
    if (route().tab !== "notebooks") return;
    var fresh = document.getElementById("view");
    clear(fresh);
    renderNbTab(fresh, index);
  }).catch(function (err) {
    if (route().tab !== "notebooks") return;
    var fresh = document.getElementById("view");
    clear(fresh);
    fresh.appendChild(el("h2", "Notebooks"));
    fresh.appendChild(el("p", "Could not load " + NB_INDEX_URL + ": " + (err && err.message ? err.message : err)));
  });
}

function route() {
  var h = location.hash ? decodeURIComponent(location.hash.slice(1)) : "overview";
  if (h.indexOf("model/") === 0) return { tab: "models", id: h.slice(6) };
  if (TABS.indexOf(h) >= 0) return { tab: h, id: null };
  return { tab: "models", id: h }; // v1 links: #<paper id>
}

function render(data) {
  var view = document.getElementById("view");
  purgePlots(view);
  clear(view);
  figureImages = [];
  var r = route();
  Array.prototype.forEach.call(document.querySelectorAll("#tabs a"), function (a) {
    var on = a.getAttribute("data-tab") === r.tab;
    a.setAttribute("aria-selected", on ? "true" : "false");
    if (on) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  });
  var papers = data.papers || [];
  if (r.tab === "models" && r.id) {
    var paper = null;
    papers.forEach(function (p) { if (p.id === r.id) paper = p; });
    if (paper) renderModel(view, data, paper);
    else view.appendChild(el("p", "No model with id " + r.id + "."));
  } else if (r.tab === "models") renderModels(view, data);
  else if (r.tab === "validation") renderValidation(view, data);
  else if (r.tab === "figures") renderFigures(view);
  else if (r.tab === "notebooks") renderNotebooks(view);
  else if (r.tab === "roadmap") renderRoadmap(view, data);
  else if (r.tab === "method") renderMethod(view);
  else renderOverview(view, data);
  // A new route opens at the top; focus without scrolling keeps the tabs out from under the sticky header.
  window.scrollTo(0, 0);
  view.focus({ preventScroll: true });
}

function purgePlots(root) {
  if (!window.Plotly) return;
  Array.prototype.forEach.call(root.querySelectorAll(".chart-div"), function (d) {
    try { window.Plotly.purge(d); } catch (e) { /* already empty */ }
  });
}

function renderHeader(data) {
  var generated = document.getElementById("generated");
  clear(generated);
  generated.appendChild(el("span", "Generated " + ((data.generated && data.generated.utc) || "unknown")));
  var rev = data.generated && data.generated.data_revision;
  if (rev) generated.appendChild(el("span", " · data " + String(rev).slice(0, 12)));
  var sha = (data.generated && data.generated.dev_sha) || "";
  var devLink = document.getElementById("devsha");
  clear(devLink);
  devLink.appendChild(el("span", "build dev@" + shortSha(sha)));
  devLink.href = "https://github.com/hnxj/jaxfne/commit/" + sha;
  var doc = document.getElementById("replications-doc");
  doc.href = "https://github.com/hnxj/jaxfne/blob/dev/artifacts/etudes/meta/REPLICATIONS.md";
  document.getElementById("banner").hidden = !data.sample;
  var staleBanner = document.getElementById("stale-banner");
  if (staleBanner) {
    var warning = staleWarning(data.generated);
    if (warning) {
      staleBanner.textContent = warning;
      staleBanner.hidden = false;
    } else {
      staleBanner.hidden = true;
    }
  }
}

/* Freshness: the generated stamp is older than STALE_AFTER_DAYS, or unreadable,
// so the page warns instead of reading green. Mirrors stale_warning in
// scripts/build_dashboard_data.py. */
var STALE_AFTER_DAYS = 14;

function staleWarning(generated) {
  var utc = generated && generated.utc;
  var seen = utc ? Date.parse(utc) : NaN;
  if (isNaN(seen)) return "Generated timestamp is unreadable; treat this data file as stale.";
  var days = Math.floor((Date.now() - seen) / 86400000);
  if (days >= STALE_AFTER_DAYS) {
    return "Stale data: generated " + utc + " (" + days + " days ago); regenerate before citing.";
  }
  return null;
}

function loadData() {
  return fetch("data/replications.json").then(function (r) {
    if (!r.ok) throw new Error("primary missing");
    return r.json();
  }).catch(function () {
    return fetch("data/replications.sample.json").then(function (r) {
      if (!r.ok) throw new Error("no data file");
      return r.json();
    });
  });
}

window.addEventListener("hashchange", function () {
  if (window.__data) render(window.__data);
});

loadData().then(function (data) {
  window.__data = data;
  setupTheme();
  applyTheme(storedTheme());
  renderHeader(data);
  render(data);
}).catch(function () {
  document.getElementById("view").appendChild(el("p", "Could not load replication data."));
});
