// TFM Observation Console O1. Read-only. Fetches only same-origin /api/panel/<id>.
// No CDN, no external fetch. All text is inserted with textContent.
"use strict";
const SVGNS = "http://www.w3.org/2000/svg"; // XML namespace name, never fetched
// Series colours are CSS variables defined per theme in style.css (s142a).
const COLOUR_WORD = {"series-1": "blue", "series-2": "orange", "series-3": "green", "series-base": "grey"};

// s145a: heat-map palette. Perceptually ordered, colour-blind-safe (viridis stops): dark blue-purple
// (lowest) to bright yellow (highest). The stops are CSS variables --heat-0 .. --heat-9 (style.css).
const HEAT_STOPS = Array.from({length: 10}, (_, i) => "--heat-" + i);
function heatRgb() {
  const cs = getComputedStyle(document.documentElement);
  return HEAT_STOPS.map(v => {
    const h = cs.getPropertyValue(v).trim();
    return [1, 3, 5].map(o => parseInt(h.substr(o, 2), 16) || 0);
  });
}
function heatColour(t, rgb) {
  const x = Math.min(1, Math.max(0, isFinite(t) ? t : 0)) * (rgb.length - 1);
  const i = Math.min(rgb.length - 2, Math.floor(x)), f = x - i;
  const mix = j => Math.round(rgb[i][j] + (rgb[i + 1][j] - rgb[i][j]) * f);
  return "rgb(" + mix(0) + "," + mix(1) + "," + mix(2) + ")";
}
// s145a: outcome-state colour key. The state is always written in words beside its colour.
const OUTCOME_KEY = [["graded: hit", "outcome-hit", "hit: the pool held the draw"],
                     ["graded: miss", "outcome-miss", "miss: the pool did not hold the draw"],
                     ["sealed, awaiting draw", "outcome-sealed", "sealed: pool fixed, draw not yet made"],
                     ["pending", "outcome-pending", "pending: pool not yet sealed"]];
function outcomeClass(state) {
  const k = OUTCOME_KEY.find(o => o[0] === state);
  return k ? k[1] : "outcome-unknown";
}
function outcomeBadge(state) {
  const b = el("span", "outcome " + outcomeClass(state));
  b.appendChild(el("span", "outcome-dot"));
  b.appendChild(document.createTextNode(state === undefined || state === null ? "not available" : state));
  return b;
}
function outcomeLegend() {
  const k = el("div", "outcome-key");
  k.appendChild(el("span", "legend-title", "Outcome state colours: "));
  OUTCOME_KEY.forEach(o => {
    const item = el("span", "outcome " + o[1]);
    item.appendChild(el("span", "outcome-dot"));
    item.appendChild(document.createTextNode(o[2]));
    k.appendChild(item);
  });
  return k;
}

// A value the server did not send (withheld or null) reads "not available".
function na(v) { return v === undefined || v === null ? "not available" : v; }

// s150a: one section of a panel that fails to draw reads "<section>: unreadable"; the rest still draws.
function part(node, extra, what, fn) {
  try { fn(); } catch (e) {
    node.appendChild(el("span", "state state-warn", what + ": unreadable"));
    extra.push(what + ": unreadable");
  }
}

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined && text !== null) e.textContent = String(text);
  return e;
}

function table(headers, rows) {
  const t = el("table");
  const hr = el("tr");
  headers.forEach(h => hr.appendChild(el("th", null, h)));
  t.appendChild(hr);
  rows.forEach(r => {
    const tr = el("tr");
    r.forEach(c => tr.appendChild(el("td", null, c === null || c === undefined ? "not available" : c)));
    t.appendChild(tr);
  });
  return t;
}

// Simple line chart. series: [{name, values, colour}]
function lineChart(series, w, h, title) {
  const box = el("div");
  box.appendChild(el("h3", null, title));
  const svg = document.createElementNS(SVGNS, "svg");
  svg.setAttribute("width", w); svg.setAttribute("height", h);
  const all = series.flatMap(s => s.values.filter(v => typeof v === "number"));
  if (!all.length) { box.appendChild(el("p", "note", "not available")); return box; }
  const lo = Math.min(...all), hi = Math.max(...all), span = (hi - lo) || 1;
  const n = Math.max(...series.map(s => s.values.length));
  series.forEach(s => {
    // A value that is not a number is left out of the line (s150a), never drawn.
    const pts = s.values.map((v, i) => typeof v !== "number" ? null :
      [(i / Math.max(1, n - 1)) * (w - 20) + 10, h - 10 - ((v - lo) / span) * (h - 20)]).filter(Boolean);
    const p = document.createElementNS(SVGNS, "polyline");
    p.setAttribute("points", pts.map(q => q.join(",")).join(" "));
    p.setAttribute("fill", "none"); p.style.stroke = "var(--" + s.colour + ")"; p.setAttribute("stroke-width", "1.5");
    svg.appendChild(p);
  });
  box.appendChild(svg);
  const legend = el("div", "note");
  series.forEach(s => {
    const sw = el("span", "swatch");
    sw.style.background = "var(--" + s.colour + ")";
    legend.appendChild(sw);
    legend.appendChild(document.createTextNode(s.name + " (" + (COLOUR_WORD[s.colour] || s.colour) + ")"));
  });
  legend.appendChild(document.createTextNode("   range " + lo.toFixed(4) + " - " + hi.toFixed(4)));
  box.appendChild(legend);
  return box;
}

function header(node, env) {
  node.appendChild(el("h2", null, env.title));
  node.appendChild(el("div", "synthetic", env.synthetic_label));
  const states = el("div");
  (env.states || []).forEach(s =>
    states.appendChild(el("span", "state " + (s === "ok" ? "state-ok" : "state-warn"), s)));
  node.appendChild(states);
  const prov = el("div", "prov");
  prov.appendChild(el("div", null, "source file: " + env.source_file));
  prov.appendChild(el("div", null, "sha256: " + env.sha256));
  prov.appendChild(el("div", null, "sha256 at copy: " + env.sha256_at_copy));
  prov.appendChild(el("div", null, "copy time: " + env.copy_time + "   file mtime: " + env.file_mtime));
  node.appendChild(prov);
  if (env.error) node.appendChild(el("div", "note", "error: " + env.error));
}

// s144a: the number never appears without its calibration label beside it.
function probFigure(cls, view) {
  const f = el("span", "prob-figure " + cls);
  f.appendChild(el("span", "prob-pct", view.pool_hit_probability_pct || "not available"));
  const cal = view.calibration_label || "UNCALIBRATED estimate";
  f.appendChild(el("span", "prob-calib" + (cal.startsWith("calibrated on ") ? " prob-calibrated" : ""), cal));
  return f;
}

function probTile(p) {
  const t = el("div", "prob-tile");
  const title = el("div", "prob-title", na(p.pool_id) + "  (pool of " + na(p.pool_size_k) + ", " + na(p.arm) + ") ");
  title.appendChild(outcomeBadge(p.outcome_state));
  t.appendChild(title);
  t.appendChild(el("div", "prob-what", "chance this pool holds the next draw"));
  t.appendChild(probFigure("prob-main", p));
  t.appendChild(el("div", "prob-luck", "luck figure k/1000 for this size: " + p.luck_pct +
    "   difference: " + p.difference_vs_luck_text));
  const trail = el("div", "prob-trail");
  trail.appendChild(el("div", "prob-step-name", "how it changed as work proceeded:"));
  (p.probability_steps || []).forEach(s => {
    const step = el("div", "prob-step");
    step.appendChild(el("span", "prob-step-name", s.step + ": "));
    step.appendChild(probFigure("prob-small", s));
    trail.appendChild(step);
  });
  t.appendChild(trail);
  return t;
}

function setQ1Headline(d) {
  const h = document.getElementById("q1-headline");
  if (!h) return;
  h.textContent = "";
  const n = d.newest_pool;
  if (!n) { h.appendChild(el("span", null, "newest pool: not available")); return; }
  h.appendChild(el("span", null, "newest " + n.pool_id + ": "));
  h.appendChild(probFigure("prob-head", n));
  h.appendChild(el("span", null, " (luck " + n.luck_pct + ", " + n.difference_vs_luck_text + ")"));
}

// History line: what the percentage said each time (series-1), the luck line (series-base),
// and a mark per graded draw: filled = hit, open = miss.
function historyChart(h, w, ht) {
  const box = el("div");
  box.appendChild(el("h3", null, "What the pool-hit percentage said vs whether the pool hit (pool of " + h.pool_size_k + ")"));
  box.appendChild(el("div", "prob-calib", h.calibration_label));
  const ent = h.entries || [];
  // s150a (attack s148x A6): only values the server marked valid (0-1) are drawn.
  const said = ent.filter(e => e.said_valid === true && typeof e.said === "number").map(e => e.said);
  if (!said.length) { box.appendChild(el("p", "note", "not available")); return box; }
  const hi = Math.max(...said, h.luck_probability || 0) * 1.15, n = ent.length;
  const x = i => (i / Math.max(1, n - 1)) * (w - 20) + 10, y = v => ht - 14 - (v / hi) * (ht - 24);
  const svg = document.createElementNS(SVGNS, "svg");
  svg.setAttribute("width", w); svg.setAttribute("height", ht);
  const line = (pts, colour, dash) => {
    const p = document.createElementNS(SVGNS, "polyline");
    p.setAttribute("points", pts.map(q => q.join(",")).join(" "));
    p.setAttribute("fill", "none"); p.style.stroke = "var(--" + colour + ")"; p.setAttribute("stroke-width", "1.5");
    if (dash) p.setAttribute("stroke-dasharray", "4 3");
    svg.appendChild(p);
  };
  // A draw with no estimate is left out of the line, never drawn as 0%.
  line(ent.map((e, i) => e.said_valid === true && typeof e.said === "number" ? [x(i), y(e.said)] : null).filter(Boolean), "series-1");
  if (typeof h.luck_probability === "number") line([[x(0), y(h.luck_probability)], [x(n - 1), y(h.luck_probability)]], "series-base", true);
  ent.forEach((e, i) => {
    if (e.outcome === "not graded") return;
    const c = document.createElementNS(SVGNS, "circle");
    c.setAttribute("cx", x(i)); c.setAttribute("cy", ht - 6); c.setAttribute("r", 3);
    c.style.stroke = "var(--series-2)";
    c.style.fill = e.outcome === "hit" ? "var(--series-2)" : "none";
    svg.appendChild(c);
  });
  box.appendChild(svg);
  const legend = el("div", "note");
  [["series-1", "said (pool-hit percentage)"], ["series-base", "luck k/1000 = " + h.luck_pct + " (dashed)"],
   ["series-2", "graded draw: filled = hit, open = miss"]].forEach(([c, t]) => {
    const sw = el("span", "swatch"); sw.style.background = "var(--" + c + ")";
    legend.appendChild(sw); legend.appendChild(document.createTextNode(t + " (" + COLOUR_WORD[c] + ")"));
  });
  box.appendChild(legend);
  const missing = ent.map((e, i) => e.said_valid === true ? null : na(e.draw_id === undefined ? "draw " + (i + 1) : e.draw_id)).filter(v => v !== null);
  box.appendChild(el("div", "note hist-na", missing.length ? "not available (left out of the line): " + missing.join(", ") : "every draw has a valid estimate"));
  box.appendChild(el("div", "note", "graded draws " + h.graded_draws + ", hits " + h.hits + " (" + h.observed_hit_rate_pct +
    "); mean said " + h.mean_said_pct + "; luck " + h.luck_pct + ". " + h.calibration_label + "."));
  return box;
}

// s145a: 000-999 heat map with row and column labels, a tap/hover readout and a colour legend.
function heatMap(L) {
  const lg = L.legend || {};
  // Colour by rank: position of the value among all values, 0 (lowest) .. 1 (highest).
  const srt = L.values.filter(v => typeof v === "number").sort((a, b) => a - b), last = Math.max(1, srt.length - 1);
  const rankOf = v => {
    let a = 0, b = srt.length;
    while (a < b) { const m = (a + b) >> 1; if (srt[m] < v) a = m + 1; else b = m; }
    let e = a;
    while (e + 1 < srt.length && srt[e + 1] === v) e++;
    return ((a + e) / 2) / last;
  };
  const cols = lg.columns || 50;
  const members = new Set(L.practice_pool_members || []);
  const rgb = heatRgb();
  const wrap = el("div", "heat-wrap");
  const left = el("div", "heat-left");
  const readout = el("div", "heat-readout", "Point at or tap a cell to read its number and value.");
  const g = el("div", "heat");
  g.style.gridTemplateColumns = "26px repeat(" + cols + ", 8px)";
  g.appendChild(el("div", "heat-corner"));
  for (let c = 0; c < cols; c++) g.appendChild(el("div", "heat-col", c % 10 === 0 ? "+" + c : ""));
  readout.setAttribute("aria-live", "polite");
  const show = (i, v) => {
    readout.textContent = "number " + String(i).padStart(3, "0") + ": " + (typeof v === "number" ? v + " " + (lg.unit || "") : "not available") +
      (members.has(i) ? "; in the SYNTHETIC practice pool (outlined)" : "");
  };
  // s150a (attack s148x A13): keyboard. One cell is in the tab order; arrow keys move the focus
  // (left/right one number, up/down one row, Home/End to 000/999) and the readout follows the focus.
  const cells = [];
  const move = (from, to) => {
    if (to < 0 || to >= cells.length || to === from) return;
    cells[from].tabIndex = -1;
    cells[to].tabIndex = 0;
    cells[to].focus();
  };
  const STEP = {ArrowLeft: -1, ArrowRight: 1, ArrowUp: -cols, ArrowDown: cols};
  L.values.forEach((v, i) => {
    if (i % cols === 0) g.appendChild(el("div", "heat-row", String(i).padStart(3, "0")));
    const c = el("div", "heat-cell" + (members.has(i) ? " pool-member" : ""));
    if (typeof v !== "number") c.classList.add("heat-na");   // drawn blank (style.css), "not available"
    c.style.background = heatColour(rankOf(v), rgb);
    c.title = String(i).padStart(3, "0") + ": " + (typeof v === "number" ? v : "not available");
    c.tabIndex = i === 0 ? 0 : -1;
    c.setAttribute("role", "button");
    c.setAttribute("aria-label", "number " + String(i).padStart(3, "0"));
    c.addEventListener("mouseover", () => show(i, v));
    c.addEventListener("click", () => show(i, v));
    c.addEventListener("focus", () => show(i, v));
    c.addEventListener("keydown", ev => {
      const to = ev.key in STEP ? i + STEP[ev.key] : ev.key === "Home" ? 0 : ev.key === "End" ? cells.length - 1 : null;
      if (to === null) return;
      ev.preventDefault();
      move(i, to);
    });
    cells.push(c);
    g.appendChild(c);
  });
  g.setAttribute("aria-label", "000-999 landscape: Tab to the map, then arrow keys move between numbers");
  left.appendChild(g);
  left.appendChild(readout);
  wrap.appendChild(left);
  wrap.appendChild(heatLegend(lg));
  const out = el("div");
  out.appendChild(wrap);
  out.appendChild(heatLegendText(lg));
  return out;
}

// The colour bar with its numbered ticks, beside the map.
function heatLegend(lg) {
  const box = el("div", "heat-legend");
  box.appendChild(el("div", "legend-title", "Colour key"));
  box.appendChild(el("div", "legend-unit", "Unit: " + (lg.unit || "not available")));
  const bar = el("div", "colour-bar");
  bar.style.background = "linear-gradient(to top, " + HEAT_STOPS.map(v => "var(" + v + ")").join(", ") + ")";
  const ticks = el("div", "colour-ticks");
  (lg.ticks || []).slice().reverse().forEach((t, i, a) => {
    const tk = el("div", "colour-tick", (i === 0 ? "highest " : i === a.length - 1 ? "lowest " : "") + t);
    ticks.appendChild(tk);
  });
  const row = el("div", "colour-bar-row");
  row.appendChild(bar);
  row.appendChild(ticks);
  box.appendChild(row);
  return box;
}

// What one cell is, how the cells are laid out, how colour is assigned, what the outline means.
function heatLegendText(lg) {
  const box = el("div", "heat-legend-text");
  box.appendChild(el("div", "legend-text", lg.cell || "not available"));
  box.appendChild(el("div", "legend-text", lg.scale || "not available"));
  box.appendChild(el("div", "legend-text", lg.layout || "not available"));
  box.appendChild(el("div", "legend-text", "Keyboard: Tab to the map, then the arrow keys move between numbers and the readout follows."));
  if (lg.ties) box.appendChild(el("div", "legend-text legend-ties", lg.ties));
  if (lg.not_available_text) box.appendChild(el("div", "legend-text", lg.not_available_text));
  const pm = el("div", "legend-text");
  pm.appendChild(el("span", "pool-member-sample"));
  pm.appendChild(document.createTextNode(lg.pool_marker || "not available"));
  box.appendChild(pm);
  return box;
}

const RENDER = {
  q1_candidate_landscape(node, d, extra) {
    part(node, extra, "newest pool", () => {
    setQ1Headline(d);
    });
    if (!Array.isArray(d.pools)) d.pools = [];
    node.appendChild(el("h3", null, "Chance each pool holds the next draw (SYNTHETIC figures; the label under each number says how tested it is)"));
    const tiles = el("div", "prob-tiles");
    d.pools.forEach(p => part(tiles, extra, "pool " + na(p.pool_id), () => tiles.appendChild(probTile(p))));
    node.appendChild(tiles);
    part(node, extra, "pool table", () => {
      node.appendChild(el("h3", null, "Pools (aggregate only: size, arm, identity, outcome state; no pool contents, no draw values)"));
      node.appendChild(outcomeLegend());
      const pt = table(["pool", "arm", "size k", "run", "experiment", "outcome state"],
        d.pools.map(p => [p.pool_id, p.arm, p.pool_size_k, (p.identity || {}).run_id, (p.identity || {}).experiment, ""]));
      pt.querySelectorAll("tr").forEach((tr, r) => {
        if (r > 0) tr.lastChild.appendChild(outcomeBadge(d.pools[r - 1].outcome_state));
      });
      node.appendChild(pt);
    });
    const L = d.synthetic_practice_landscape;
    if (!L) { node.appendChild(el("div", "note", "Synthetic practice landscape: not available")); return; }
    part(node, extra, "landscape", () => {
      node.appendChild(el("h3", null, "Synthetic practice landscape, " + na(L.domain) + " (" + na(L.quantity) + ")"));
      node.appendChild(el("div", "synthetic", na(L.label) + (L.label_note ? " - " + L.label_note : "")));
      node.appendChild(heatMap(L));
    });
  },
  q2_model_diagnostics(node, d) {
    d.models.forEach(m => {
      node.appendChild(el("h3", null, m.model_family + "  checkpoint " + m.checkpoint_id + "  run " + m.run_id +
        "  duration " + m.training_duration_s + " s  why-report: " + (m.why_report || "not available")));
      node.appendChild(lineChart([{name: "train loss", values: m.train_loss, colour: "series-1"},
                                  {name: "validation loss", values: m.val_loss, colour: "series-2"}], 360, 110, "Loss"));
      [["grad_norm", "Gradient norm"], ["learning_rate", "Learning rate"], ["dead_neuron_fraction", "Dead neuron fraction"]]
        .forEach(([k, t]) => {
          if (m[k]) node.appendChild(lineChart([{name: t, values: m[k], colour: "series-3"}], 360, 70, t));
          else node.appendChild(el("div", "note", t + ": not provided by this model family (not manufactured)"));
        });
      const c = m.config || {};
      node.appendChild(el("div", "note", "config recommended / approved / effective: " +
        ["recommended", "approved", "effective"].map(k => c[k] ? JSON.stringify(c[k]) : "not available").join(" / ")));
    });
  },
  q3_selfplay_activity(node, d) {
    node.appendChild(table(["episode", "mode", "state", "progress %", "challenger", "config under test", "parent", "failure reason"],
      d.episodes.map(e => [e.episode_id, e.mode, e.state, e.progress_pct, e.challenger_state,
                           JSON.stringify(e.config_under_test), e.parent_episode || "none", e.failure_reason || ""])));
    node.appendChild(el("div", "note", "Synthetic practice results are evidence about the method under controlled conditions, not about an external generator."));
  },
  q4_learning_curves(node, d, extra) {
    node.appendChild(el("div", "note", "incumbent " + d.incumbent + " vs challenger " + d.challenger +
      "; random baseline " + d.random_baseline + "; decision: " + d.decision +
      " (the console shows existing decisions; it is not a promotion gate)"));
    node.appendChild(lineChart([
      {name: "incumbent hit rate", values: d.origins.map(o => o.incumbent_rate), colour: "series-1"},
      {name: "challenger hit rate", values: d.origins.map(o => o.challenger_rate), colour: "series-2"},
      {name: "baseline k/1000", values: d.origins.map(() => d.baseline_rate), colour: "series-base"}], 360, 120, "Hit rate by walk-forward origin"));
    node.appendChild(table(["origin", "n", "incumbent hits", "95% interval", "challenger hits", "95% interval"],
      d.origins.map(o => [o.origin, o.n_draws, o.incumbent_hits, JSON.stringify(o.incumbent_wilson95),
                          o.challenger_hits, JSON.stringify(o.challenger_wilson95)])));
    if (d.probability_history) part(node, extra, "history", () => {
      node.appendChild(historyChart(d.probability_history, 360, 120));
    });
  },
  fleet_strip(node, d) {
    node.appendChild(el("div", "note", "source format: " + d.source_format));
    node.appendChild(table(["host", "state", "last sample", "age at copy s", "cards", "mean busy %", "max junction C", "total power W", "missing fields"],
      d.hosts.map(h => [h.host, h.state, h.last_sample, h.age_at_copy_s, h.cards, h.mean_busy_pct,
                        h.max_temp_junction_c, h.total_power_w, h.missing_fields])));
  },
  event_timeline(node, d) {
    node.appendChild(table(["time (UTC)", "kind", "event"],
      d.map(e => [new Date(e.ts * 1000).toISOString().replace(".000", ""), e.kind, e.text])));
  },
};

// Resolves to the panel's state words, so the card header can show them (s142a).
async function load(node) {
  const id = node.dataset.panel;
  let text, env;
  try {
    const r = await fetch("/api/panel/" + encodeURIComponent(id), {cache: "no-store"});
    text = await r.text();
  } catch (e) {
    node.appendChild(el("h2", null, id));
    node.appendChild(el("span", "state state-warn", "not available"));
    return ["not available"];
  }
  // s150a (attack s148x A1): a reply that does not parse is this panel's "unreadable", not the card's.
  try { env = JSON.parse(text); } catch (e) { env = null; }
  if (!env || typeof env !== "object") {
    node.appendChild(el("h2", null, id));
    node.appendChild(el("span", "state state-warn", "unreadable"));
    return ["unreadable"];
  }
  header(node, env);
  const states = (env.states && env.states.length) ? env.states.slice() : ["not available"];
  if (env.data !== null && env.data !== undefined && RENDER[id]) {
    const extra = [];
    try { RENDER[id](node, env.data, extra); }
    catch (e) { node.appendChild(el("span", "state state-warn", "unreadable")); states.push("unreadable"); }
    states.push(...extra);
  }
  return states;
}

// Per-browser settings: localStorage only, always inside try/catch; no cookies, no server state.
const THEME_KEY = "tfm_console_theme", COLLAPSED_KEY = "tfm_console_collapsed";
function getPref(key) { try { return window.localStorage.getItem(key); } catch (e) { return null; } }
function setPref(key, value) { try { window.localStorage.setItem(key, value); } catch (e) { /* not remembered */ } }

function applyTheme(theme) {
  const t = theme === "light" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", t);
  const sel = document.getElementById("theme-select");
  if (sel) sel.value = t;
  return t;
}

function collapsedSet() {
  try {
    const v = JSON.parse(getPref(COLLAPSED_KEY) || "[]");
    return new Set(Array.isArray(v) ? v.map(String) : []);
  } catch (e) { return new Set(); }
}

function setCollapsed(card, collapsed) {
  const btn = card.querySelector(".card-toggle");
  const body = card.querySelector(".card-body");
  btn.setAttribute("aria-expanded", collapsed ? "false" : "true");
  body.hidden = collapsed;
}

function saveCollapsed() {
  const ids = [];
  document.querySelectorAll(".card").forEach(c => {
    if (c.querySelector(".card-toggle").getAttribute("aria-expanded") === "false") ids.push(c.dataset.card);
  });
  setPref(COLLAPSED_KEY, JSON.stringify(ids));
}

// Card header state: "ok" only when every panel in the card is ok; otherwise every distinct non-ok word.
function cardState(card, lists) {
  const all = [].concat(...lists);
  const bad = [...new Set(all.filter(s => s !== "ok"))];
  const span = card.querySelector(".card-state");
  const ok = all.length > 0 && bad.length === 0;
  span.textContent = ok ? "ok" : (bad.length ? bad.join("; ") : "not available");
  span.className = "state card-state " + (ok ? "state-ok" : "state-warn");
}

applyTheme(getPref(THEME_KEY));
const themeSel = document.getElementById("theme-select");
if (themeSel) themeSel.addEventListener("change", () => setPref(THEME_KEY, applyTheme(themeSel.value)));

const remembered = collapsedSet();
document.querySelectorAll(".card").forEach(card => {
  setCollapsed(card, remembered.has(card.dataset.card));
  card.querySelector(".card-toggle").addEventListener("click", ev => {
    setCollapsed(card, ev.currentTarget.getAttribute("aria-expanded") === "true");
    saveCollapsed();
  });
  const panels = [...card.querySelectorAll(".panel")];
  Promise.all(panels.map(load)).then(lists => cardState(card, lists));
});
[["collapse-all", true], ["expand-all", false]].forEach(([id, collapsed]) => {
  const b = document.getElementById(id);
  if (b) b.addEventListener("click", () => {
    document.querySelectorAll(".card").forEach(c => setCollapsed(c, collapsed));
    saveCollapsed();
  });
});
