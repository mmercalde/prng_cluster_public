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
  const real = h.real_grades === true;     // l191a: real grades hold no estimate; only the marks and chance are drawn
  box.appendChild(el("h3", null, real ? "Each graded draw and the reference rate (pool of " + h.pool_size_k + ", synthetic practice draws)" :
    "What the pool-hit percentage said vs whether the pool hit (pool of " + h.pool_size_k + ")"));
  if (!real) box.appendChild(el("div", "prob-calib", h.calibration_label));
  const ent = h.entries || [];
  // s150a (attack s148x A6): only values the server marked valid (0-1) are drawn.
  const said = ent.filter(e => e.said_valid === true && typeof e.said === "number").map(e => e.said);
  if (!said.length && !(real && ent.length)) { box.appendChild(el("p", "note", "not available")); return box; }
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
    if (real) {                              // up to 300 draws in one row: a hit is a tall bar, a miss a small dot below it
      const m = document.createElementNS(SVGNS, "rect"), hit = e.outcome === "hit", wide = hit ? Math.min(3, Math.max(1, (w - 20) / n * 0.7)) : 1;
      m.setAttribute("x", x(i) - wide / 2); m.setAttribute("width", wide);
      m.setAttribute("y", hit ? ht - 16 : ht - 3); m.setAttribute("height", hit ? 11 : 1);
      m.style.fill = hit ? "var(--series-2)" : "var(--muted)";
      svg.appendChild(m);
      return;
    }
    const c = document.createElementNS(SVGNS, "circle");
    c.setAttribute("cx", x(i)); c.setAttribute("cy", ht - 6); c.setAttribute("r", 3);
    c.style.stroke = "var(--series-2)";
    c.style.fill = e.outcome === "hit" ? "var(--series-2)" : "none";
    svg.appendChild(c);
  });
  box.appendChild(svg);
  const legend = el("div", "note");
  [["series-1", "said (pool-hit percentage)"], ["series-base", (real ? "reference rate = " : "luck k/1000 = ") + h.luck_pct + " (dashed)"],
   ["series-2", real ? "graded draw: small grey dot below = miss; tall bar = hit" : "graded draw: filled = hit, open = miss"]].slice(real ? 1 : 0).forEach(([c, t]) => {
    const sw = el("span", "swatch"); sw.style.background = "var(--" + c + ")";
    legend.appendChild(sw); legend.appendChild(document.createTextNode(t + " (" + COLOUR_WORD[c] + ")"));
  });
  box.appendChild(legend);
  if (real) return box;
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
      node.appendChild(el("div", "note", "Demonstration with invented numbers. The draws of the practice runs have their own map on /training."));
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

const remembered = collapsedSet(), cardLoads = [];
document.querySelectorAll(".card").forEach(card => {
  setCollapsed(card, remembered.has(card.dataset.card));
  card.querySelector(".card-toggle").addEventListener("click", ev => {
    setCollapsed(card, ev.currentTarget.getAttribute("aria-expanded") === "true");
    saveCollapsed();
  });
  const panels = [...card.querySelectorAll(".panel")];
  cardLoads.push(Promise.all(panels.map(load)).then(lists => { cardState(card, lists); return [card, panels, lists]; }));
});
[["collapse-all", true], ["expand-all", false]].forEach(([id, collapsed]) => {
  const b = document.getElementById(id);
  if (b) b.addEventListener("click", () => {
    document.querySelectorAll(".card").forEach(c => setCollapsed(c, collapsed));
    saveCollapsed();
  });
});

// ============================================================================================
// O2 Q2 real-data view (V1) and Effective Neural Architecture snapshot (V2, figure 01).
// Fetches only same-origin /api/o2/index and /api/o2/record/<exp>/<fam>; never draws Optuna choice as built.
// ============================================================================================
const O2_STATUSES = new Set(["recorded", "not_recorded", "not_applicable", "invalid", "unverified"]);
// Contract schema version: docs/research/console/O2_OBSERVATION_CONTRACT_v1.md:18 ("schema_version": "o2.v1").
const O2_SCHEMA_VERSION = "o2.v1";
const O2_MANIFEST_SHA256 = "29f2c7e26268789159e531b4ef05bf3ee59531ca15ee901c30b025cd865b27f7";
const O2_VALID_TOPO_EVIDENCE = new Set(["checkpoint_tensor_shapes"]);
const O2_MAX_ARCH_LAYERS = 24;
const O2_MAX_TABLE_ROWS = 500;
const O2_MAX_POINT_CIRCLES = 500;
const O2_CONTRACT_HIST_BINS = 32;
// The one contract version this page accepts (observation_console/o2_validate.py CONTRACT_VERSION).
const O2_CONTRACT_VERSION = "o2.v1.3";
// Histogram captions come from the saved file's type and from checked numbers, never from a record's text:
// Step 5 writes best_model.pth after restoring the best epoch.
const O2_SAVED_STATE_LABELS = {"best_model.pth": "saved state only (restored best epoch)"};

function o2SavedStateLabel(rec) {
  const f = o2IsPlainObject(rec) && o2IsPlainObject(rec.source_identity) ? rec.source_identity.checkpoint_file : "";
  return Object.prototype.hasOwnProperty.call(O2_SAVED_STATE_LABELS, f) ? O2_SAVED_STATE_LABELS[f] : "saved state only";
}

function o2IsPlainObject(v) {
  return Boolean(v && typeof v === "object" && !Array.isArray(v));
}

function o2IsHex64(s) {
  return typeof s === "string" && /^[0-9a-f]{64}$/i.test(s);
}

function o2MinMax(arr) {
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < arr.length; i++) {
    const v = arr[i];
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  return [lo, hi];
}

// ---- Plain language first, technical detail on request (owner ruling 2026-12-08,
// logs/e2e_session/OWNER_RULING_console_plain_language_20261208.txt). Each O2 state, banner,
// warning and table heading opens with one plain sentence (.o2-plain); the technical text that
// was there before is kept behind a "technical details" toggle (.o2-tech). Wording only:
// no trust rule, state or colour class is decided here (o2Trust and o2Tone decide those).
const O2_TECH_SUMMARY = "technical details";
// Plain labels for the contract status vocabulary (owner: "'never saved' for not_recorded").
const O2_PLAIN_STATUS = {
  recorded: "saved",
  not_recorded: "never saved",
  not_applicable: "does not apply",
  invalid: "bad value",
  unverified: "not checked",
  absent: "not in the record",
  malformed: "damaged entry",
};
// Plain wording for each failed check name. Unknown names fall back to a generic phrase.
const O2_PLAIN_FAILED_CHECK = {
  reply_form: "the server's reply was not in the exact form this page accepts",
  unverified_status: "part of the record is marked as not checked against its source",
  contract: "the record does not follow the agreed record layout, or parts of it disagree with each other",
  older_version: "Older record, not verified",
  record_version: "Record version could not be verified",
  verdict_mismatch: "the list and the record do not come from the same checked copy (reload the page to try again)",
  original_verified: "the original training files could not be matched to their recorded fingerprints",
  cache_verified: "the record's copy on this machine could not be shown to be exactly what was read out of the training files",
  identity_mismatch: "the server sent a different record from the one asked for",
  classification_mismatch: "the record's label differs from the label on the list",
  identity_consistent: "the record's own identity details disagree with each other",
  identity_checks: "one of the record's own identity checks failed",
  malformed_catalog_entry: "the list entry for this record is damaged",
  server_excluded: "the server itself set this record aside",
  server_trusted_false: "the server said this record cannot be relied on",
  server_refused_403: "the server refused to send it",
  classification: "its label (finished run, sample or live) is missing, conflicting or not one this page shows",
  server_state: "the server reported a problem with this record",
  server_failed_checks: "the server reported a failed check in a form this page cannot read",
  not_loaded: "the record could not be loaded, so it was never checked",
  index_untrusted: "the list of records itself reported a problem with the cache or its manifest",
  listed_as_excluded: "the list names this record as left out",
};
// The one sentence shown for each reason code of the server (observation_console/o2_validate.py REASONS; a test keeps
// the two equal). The "reason given" column is made from this table only, never from text in a reply or a record.
const O2_PLAIN_REASON = {
  older_version: "Older record, not verified",
  record_version: "Record version could not be verified",
  cache_manifest: "The list of fingerprints for this copy failed its own check, so nothing in the copy can be relied on",
  cache_path: "The list of files names something that is not a record",
  cache_listed_twice: "The record is on the list of files more than once",
  cache_not_listed: "The file is here but is not on the list of files",
  cache_unreadable: "The record's file is missing here or could not be read",
  cache_changed: "The record's file here does not match its recorded fingerprint",
  contract_manifest: "The list of files does not follow the agreed layout",
  contract_json: "The record's file is damaged or cannot be read in only one way",
  contract_layout: "The record does not follow the agreed layout, or parts of it contradict each other",
  contract_rule5: "The record holds a name or a statement that is not on this console's list of allowed settings and measurements (that list keeps untested probabilities and seed lists out)",
  contract_class: "The record is not marked as a finished run",
  contract_builder: "The record was read out by a different program version than the list of files says",
  self_check: "One of the record's own checks failed, so what was built may not be what the run says it built",
  uncheckable: "The record could not be checked",
  original_manifest: "The copy does not name the agreed list of original fingerprints",
  original_files: "An original training file could not be matched to its recorded fingerprint",
  original_unverified: "Part of the record is marked as not checked against its source",
  identity_missing: "The record does not say whether its own files belong together",
  identity_failed: "The record's files do not all belong to the same run",
};
// The fixed heading of each measurement a record may hold (o2_validate.py MEASUREMENTS; a test keeps the names equal).
// The record's own name for it is technical detail.
const O2_MEASUREMENT_LABELS = {
  train_loss: "Training error, step by step",
  val_loss: "Validation error, step by step",
  learning_rate: "Learning rate, step by step",
  final_train_loss: "Training error at the end",
  final_val_loss: "Validation error at the end",
  best_val_loss: "Lowest validation error",
  best_val_round: "Step with the lowest validation error (as counted in the file)",
  best_val_round_number: "Step with the lowest validation error",
  best_iteration: "Best step the model file names",
  rounds_captured: "Steps saved",
  rounds_run: "Steps run",
  used_rounds: "Steps kept in the model",
  used_round_number: "Last step kept in the model",
  overfit_gap: "Validation error minus training error",
  early_stopping_triggered: "Stopped early?",
  unused_feature_pct: "Inputs the model did not use (percent)",
  "gradient_health.vanishing": "Are the learning signals fading away?",
  "gradient_health.exploding": "Are the learning signals blowing up?",
  "gradient_health.dead_neuron_pct": "Units that gave no signal (percent)",
  "gradient_health.gradient_spread_ratio": "Largest learning signal against the smallest",
  "layer_health.gradient_norm": "Learning signal in one layer",
  "layer_health.dead_pct": "Units that gave no signal in one layer (percent)",
  "sidecar.r2": "Fit score (R squared)",
  "sidecar.val_mae": "Average miss on validation data",
  "sidecar.train_mae": "Average miss on training data",
  "sidecar.test_mae": "Average miss on test data",
  feature_attribution_top_10: "Inputs the network reacted to most",
  feature_importance_top_10: "Inputs the trees used most",
  feature_column_classes: "Kinds of input columns",
  chapter14_diagnosis: "Training health check",
};
const O2_UNKNOWN_MEASUREMENT = "A number this page does not know";
// The extractor's cautions: the measurement each belongs to, its words, and what it means. Any other caution, or one
// of these beside another number, gets the general sentence. The record's words are quoted under technical details.
const O2_PLAIN_CAUTION = {
  "layer_health.dead_pct": ["linear pre-activation zeros are not proof of permanently dead units",
    "Caution: a unit that gave no signal here may still work. This does not prove that it is dead for good."],
  "feature_attribution_top_10": ["attribution is not a causal performance guarantee",
    "Caution: the network reacted to these inputs. That is no promise that they make its predictions better."],
  "feature_importance_top_10": ["importance is not a causal performance guarantee",
    "Caution: the trees used these inputs. That is no promise that they make the predictions better."],
};
const O2_OTHER_CAUTION = "Caution: the record adds a warning about this number. It is quoted under technical details.";
function o2CautionWords(m) {
  const known = m.status === "recorded" ? o2Own(O2_PLAIN_CAUTION, m.name) : undefined;
  return known && known[0] === m.caution ? known[1] : O2_OTHER_CAUTION;
}
const O2_PLAIN_SEVERITY = {
  ok: "The health check found no problem.",
  warning: "The health check gave a warning.",
  critical: "The health check found a serious problem.",
  absent: "The health check gave no answer.",
};
// The health check's word and its list can disagree: a listed problem always wins over "found no problem".
function o2SeverityWords(v) {
  if (!o2IsPlainObject(v)) return undefined;
  const listed = Array.isArray(v.issues) ? v.issues.length : 0;
  if (v.severity === "ok" && listed) {
    return "The health check listed " + (listed === 1 ? "a problem" : listed + " problems") + ", although its overall answer was \"ok\".";
  }
  return o2Own(O2_PLAIN_SEVERITY, v.severity);
}
// Plain names for the things the extractor lists as missing. Any other name is technical detail.
const O2_PLAIN_MISSING = {
  full_round_history: "the full step-by-step history",
  optuna_intermediate_values: "the values inside each search trial",
  split_indices: "which rows went into each part of the data split",
  per_trial_split_npz: "the data split of each search trial",
  gradient_history: "the history of learning signals",
  activation_history: "the history of unit outputs",
  weight_snapshots: "weights saved during training",
  effective_training_config: "the settings the trainer really used",
  chosen_vs_built_record: "the comparison of chosen and built settings",
  chapter14_health_check_history: "the history of training health checks",
};
const O2_CODE_LABELS = ["PRE", "POST", "unknown"];
// Setting names this page shows as they are: the trainers' own names, as the extractor reads them.
const O2_SETTING_NAMES = new Set(["activation", "bagging_fraction", "bagging_freq", "base_score", "batch_size",
  "best_epoch", "best_iteration_in_model", "booster", "boosting", "bootstrap_type", "border_count", "colsample_bytree",
  "depth", "device_type", "dropout", "early_stopping_patience", "early_stopping_round", "epochs", "feature_count",
  "feature_fraction", "full_batch", "grow_policy", "hidden_layers", "input_dim", "input_features", "iterations",
  "l2_leaf_reg", "lambda_l1", "lambda_l2", "layer_0", "layer_1", "layer_2", "layer_3", "layers", "learning_rate",
  "loss_function", "max_depth", "min_data_in_leaf", "n_estimators", "n_layers", "normalize_features", "num_feature",
  "num_iterations", "num_leaves", "num_parallel_tree", "num_trees", "objective", "optimizer", "output_dim",
  "output_width", "patience", "random_seed", "seed", "subsample", "subsample_freq", "task_type", "tree_count",
  "trees_in_model_file", "use_best_model", "use_leaky_relu", "weight_decay", "xgboost_version"]);
const O2_IN_TECH = "text, see technical details";
// The same two tables as SAME_SETTING and KEPT_TREES in o2_validate.py (a test compares them): the name the model
// file uses for a trainer's setting, and the kept stage's name for the number of trees.
const O2_SAME_SETTING = {"lightgbm": {"n_estimators": "num_iterations", "subsample": "bagging_fraction",
  "subsample_freq": "bagging_freq", "colsample_bytree": "feature_fraction"}};
const O2_KEPT_TREES = {"catboost": "tree_count", "lightgbm": "trees_in_model_file", "xgboost": "num_trees"};

function o2Own(map, k) {
  return typeof k === "string" && Object.prototype.hasOwnProperty.call(map, k) ? map[k] : undefined;
}

// Values that cannot carry a claim: numbers, yes/no, and lists of numbers. Text from a record is shown only where a
// closed list or a strict pattern says what it can be; everything else goes to technical details.
function o2ShowsAsValue(v) {
  return typeof v === "boolean" || (typeof v === "number" && Number.isFinite(v)) ||
    (Array.isArray(v) && v.length > 0 && v.every(x => typeof x === "number" && Number.isFinite(x)));
}

// One plain sentence per host state key. Only "verified" may say the record checks out.
const O2_PLAIN_STATE = {
  verified: "This record checks out: the original training files match their recorded fingerprints, and so does this record, which was read out of them.",
  shown_with_warnings: "Do not rely on this record: parts of it are missing or badly formed. It is shown with the problems marked below.",
  sample: "This is made-up sample data for testing the page, so nothing in it can be relied on.",
  excluded: "This record is left out and its contents are not shown, because the check on where it came from, or on the copy here, did not come back clean.",
  excluded_403: "The server refused to send this record, so it is left out and its contents are not shown.",
  refused: "This record is not shown because its label (finished run, sample or live) is missing, conflicting or not one this page shows.",
  loading: "Loading the record. Nothing is shown until its checks are complete.",
  not_active: "The service that supplies these records is not running on this server, so there is nothing to show here.",
  unavailable: "The record could not be fetched, so nothing about it is shown.",
  unreadable: "This record could not be read, either on the server or in the server's reply, so nothing about it is shown.",
  index_unreadable: "The list of records could not be read, so nothing is shown.",
  index_problem: "The list of records is missing, damaged or reported a problem, so no record on it is shown.",
  excluded_only: "Every record on the list was left out, so there is nothing to show; the left-out records and the reasons are listed below.",
  no_records: "There are no records to show yet.",
};

// One plain sentence per contract status, for any place that shows a status with technical detail.
const O2_PLAIN_STATUS_SENTENCE = {
  recorded: "This was saved.",
  not_recorded: "This was never saved, so it cannot be shown.",
  not_applicable: "This does not apply here.",
  invalid: "A value was saved but it is broken or impossible, so it is not used.",
  unverified: "This has not been checked against its source, so it is not used.",
  absent: "The record has no entry for this.",
  malformed: "This entry is damaged, so it is not used.",
};

// What the page banner says about the records section, per page state: [plain sentence, technical text].
// Keyed by the same state key as O2_PLAIN_STATE, or by the kind of record when one is shown.
const O2_PLAIN_BANNER = {
  historical: ["The section below shows a saved record of a finished training run.",
    "shows HISTORICAL observation records from local cache (immutable completed artifacts; freshness applies only to live channels)"],
  historical_warn: ["The section below shows a saved record of a finished training run with missing or badly formed parts, so do not rely on it.",
    "shows a HISTORICAL observation record that is not trusted (schema warnings)"],
  synthetic: ["The section below shows made-up sample data for testing the page, not a real training run.",
    "shows SYNTHETIC SAMPLE records (classification: synthetic, sample: true)"],
  synthetic_warn: ["The section below shows made-up sample data with missing or badly formed parts; it is not a real training run.",
    "shows a SYNTHETIC SAMPLE record that is not trusted (schema warnings)"],
  excluded: ["The section below holds records that were left out or could not be loaded, so none of their contents are shown.",
    "holds excluded or unavailable O2 records"],
  loading: ["The section below is still loading. Nothing in it has been checked yet.", "is loading"],
  not_active: ["The section below is empty, because the service that supplies its records is not running on this server.",
    "is not active (no /api/o2/index endpoint)"],
  index: ["The section below shows no record, because the list of records is missing, damaged or reported a problem.",
    "shows no record: the O2 index is missing, unreadable or not in order"],
  no_records: ["The section below has no records to show yet.", "lists no O2 records"],
};

// Plain row headings for the fixed identity fields; the field name stays in the toggle.
const O2_PLAIN_FIELD = {
  experiment_id: "experiment",
  family: "model type",
  classification: "kind of record",
  run: "run",
  code_label: "code version name",
  code_commit: "code version (commit)",
  checkpoint_file: "saved model file",
  fit: "training fit",
  trial: "search trial",
  split_seed: "data split seed",
  n_features: "number of inputs",
  split: "data split",
  survivor_file_sha256: "input data fingerprint",
  measured_at: "measured at",
  artifact_completed_at: "run finished at",
  extracted_at: "read out at",
  copied_at: "record copied here at",
};

function o2TechDetails(tech) {
  const d = el("details", "o2-tech");
  d.appendChild(el("summary", null, O2_TECH_SUMMARY));
  d.appendChild(el("div", "o2-tech-body", tech));
  return d;
}

// A block whose first child is the plain sentence and whose second is the technical toggle.
function o2PlainTech(tag, cls, plain, tech) {
  const box = el(tag, cls);
  box.appendChild(el(tag === "span" ? "span" : "p", "o2-plain", plain));
  if (tech !== undefined && tech !== null && String(tech) !== "") box.appendChild(o2TechDetails(String(tech)));
  return box;
}

// A status that is not a plain saved value: the plain sentence first, the technical words in the toggle.
function o2PlainStatus(status, tech, cls) {
  const plain = O2_PLAIN_STATUS_SENTENCE[status] || O2_PLAIN_STATUS_SENTENCE.malformed;
  return o2PlainTech("div", cls || "note", plain, tech);
}

function o2PlainFailedChecks(failedChecks) {
  const out = [];
  (failedChecks || []).forEach(fc => {
    const p = O2_PLAIN_FAILED_CHECK[fc] || "another check did not come back clean";
    if (!out.includes(p)) out.push(p);
  });
  return out.length ? out.join("; ") : "a check did not come back clean";
}

// Plain column headings first; the technical column names stay in a toggle under the table.
function o2PlainTable(plainHeaders, techHeaders, rows) {
  const box = el("div", "o2-plain-table");
  box.appendChild(table(plainHeaders, rows));
  box.appendChild(o2TechDetails("column names: " +
    plainHeaders.map((p, i) => p + " = " + techHeaders[i]).join("; ")));
  return box;
}

function o2StatusBadge(status) {
  if (typeof status === "string" && O2_STATUSES.has(status)) {
    const b = el("span", "o2-status o2-status-" + status, O2_PLAIN_STATUS[status]);
    b.setAttribute("title", "technical status: " + status);
    b.setAttribute("data-o2-tech", status);
    return b;
  }
  if (status === "absent") {
    const b = el("span", "o2-status o2-status-absent", O2_PLAIN_STATUS.absent);
    b.setAttribute("title", "technical status: absent");
    b.setAttribute("data-o2-tech", "absent");
    return b;
  }
  const desc = status === "malformed" ? "malformed" : ("malformed status (" + (status === "" ? '""' : String(status)) + ")");
  const b = el("span", "o2-status o2-status-malformed", O2_PLAIN_STATUS.malformed);
  b.setAttribute("title", "technical status: " + desc);
  b.setAttribute("data-o2-tech", desc);
  return b;
}

// Glossary behind "?" (owner ruling 2026-12-08): plain label -> contract status name.
function o2Glossary() {
  const d = el("details", "o2-tech o2-glossary");
  d.id = "o2-glossary";
  d.appendChild(el("summary", null, "? what the labels mean"));
  const rows = [
    ["saved", "recorded", "The value was saved when the run finished."],
    ["never saved", "not_recorded", "The run did not save this value, so it cannot be shown."],
    ["does not apply", "not_applicable", "This kind of model has no such value."],
    ["bad value", "invalid", "A value was saved but it is impossible or broken, so it is not used."],
    ["not checked", "unverified", "The value has not been checked against its source, so it is not used."],
    ["not in the record", "absent", "The record has no entry for this."],
    ["damaged entry", "malformed", "The entry is broken (wrong shape or empty where a value is needed)."],
  ];
  d.appendChild(table(["label", "technical name", "meaning"], rows));
  return d;
}

function o2FormatVal(v) {
  if (v === undefined) return "malformed (absent)";
  if (v === null) return "malformed (bare null)";
  if (typeof v === "number" && !Number.isFinite(v)) return "malformed (non-finite number)";
  if (Array.isArray(v) || typeof v === "object") return JSON.stringify(v);
  return String(v);
}

function o2ReadStatusBlock(blk, fieldLabel, problems) {
  if (blk === undefined) {
    if (problems && fieldLabel) problems.push("missing key: " + fieldLabel);
    return {status: "malformed", valueText: "malformed (absent key)", detail: "required field absent from record", rawValue: null, malformed: true};
  }
  if (blk === null) {
    if (problems && fieldLabel) problems.push("bare null at: " + fieldLabel);
    return {status: "malformed", valueText: "malformed (bare null)", detail: "bare null violates contract v1.1 null rule", rawValue: null, malformed: true};
  }
  if (o2IsPlainObject(blk) && "status" in blk) {
    const rawSt = blk.status;
    if (typeof rawSt !== "string" || !O2_STATUSES.has(rawSt)) {
      const desc = "malformed status (" + (rawSt === "" ? '""' : String(rawSt)) + ")";
      if (problems && fieldLabel) problems.push(desc + " at: " + fieldLabel);
      return {
        status: "malformed",
        valueText: desc,
        detail: blk.reason ? ("reason: " + String(blk.reason)) : "status outside contract vocabulary",
        rawValue: null,
        malformed: true,
      };
    }
    if (rawSt === "recorded") {
      if (blk.value === null || blk.value === undefined) {
        if (problems && fieldLabel) problems.push("recorded status with null/absent value at: " + fieldLabel);
        return {status: "malformed", valueText: "malformed (recorded without value)", detail: "value is null or absent", rawValue: null, malformed: true};
      }
      if (typeof blk.value === "number" && !Number.isFinite(blk.value)) {
        if (problems && fieldLabel) problems.push("non-finite number at: " + fieldLabel);
        return {status: "invalid", valueText: "malformed (non-finite number)", detail: "non-finite value", rawValue: null, malformed: true};
      }
      return {
        status: "recorded",
        valueText: o2FormatVal(blk.value),
        detail: blk.source ? ("source: " + blk.source) : "",
        rawValue: blk.value,
        malformed: false,
      };
    }
    const hasReason = typeof blk.reason === "string" && blk.reason.trim().length > 0;
    if (!hasReason && problems && fieldLabel) problems.push("missing non-empty reason for status=" + rawSt + " at: " + fieldLabel);
    return {
      status: hasReason ? rawSt : "malformed",
      valueText: hasReason ? rawSt : ("malformed (" + rawSt + " without reason)"),
      detail: hasReason ? ("reason: " + blk.reason) : "malformed: missing reason",
      rawValue: null,
      malformed: !hasReason,
    };
  }
  if (typeof blk === "number" && !Number.isFinite(blk)) {
    if (problems && fieldLabel) problems.push("non-finite number at: " + fieldLabel);
    return {status: "invalid", valueText: "malformed (non-finite number)", detail: "non-finite number", rawValue: null, malformed: true};
  }
  return {status: "recorded", valueText: o2FormatVal(blk), detail: "", rawValue: blk, malformed: false};
}

function o2KvTable(rows, problems, prefix) {
  const tbl = el("table", "o2-kv");
  const limit = Math.min(rows.length, O2_MAX_TABLE_ROWS);
  const renamed = [];
  const techRows = [];
  for (let i = 0; i < limit; i++) {
    const [label, val, required, shows] = rows[i];
    const visible = (v) => o2ShowsAsValue(v) || (typeof shows === "function" && shows(v) === true);
    const tr = el("tr");
    const plainLabel = o2Own(O2_PLAIN_FIELD, label) || (O2_SETTING_NAMES.has(label) ? label : "another setting #" + (i + 1));
    const th = el("th", null, plainLabel);
    if (plainLabel !== label) {
      th.setAttribute("title", "field: " + label);
      renamed.push(plainLabel + " = " + label);
    }
    tr.appendChild(th);
    const td = el("td");
    const fieldName = prefix ? (prefix + "." + label) : label;
    if (val === undefined) {
      if (required && problems) problems.push("missing key: " + fieldName);
      td.appendChild(o2StatusBadge("malformed"));
      techRows.push(label + ": malformed (absent key)");
    } else if (val === null) {
      if (problems) problems.push("bare null at: " + fieldName);
      td.appendChild(o2StatusBadge("malformed"));
      techRows.push(label + ": malformed (bare null)");
    } else if (o2IsPlainObject(val) && "status" in val) {
      const info = o2ReadStatusBlock(val, fieldName, problems);
      const shown = info.status === "recorded" && visible(info.rawValue);
      if (info.status === "recorded") td.appendChild(document.createTextNode((shown ? info.valueText : O2_IN_TECH) + " "));
      td.appendChild(o2StatusBadge(info.status));
      const words = [shown ? "" : info.valueText, info.detail].filter(Boolean).join(" — ");
      if (words) techRows.push(label + ": " + words);
    } else {
      const shown = visible(val);
      td.appendChild(document.createTextNode(shown ? o2FormatVal(val) : O2_IN_TECH));
      if (!shown) techRows.push(label + ": " + o2FormatVal(val));
    }
    tr.appendChild(td);
    tbl.appendChild(tr);
  }
  if (rows.length > O2_MAX_TABLE_ROWS) {
    const tr = el("tr");
    const td = el("td", "note", "Showing the first " + O2_MAX_TABLE_ROWS + " of " + rows.length + " rows.");
    td.colSpan = 2;
    tr.appendChild(td);
    tbl.appendChild(tr);
  }
  const tech = [];
  if (renamed.length) tech.push("field names: " + renamed.join("; "));
  if (techRows.length) tech.push("sources and reasons: " + techRows.join("; "));
  if (tech.length) {
    const tr = el("tr", "o2-tech-row");
    const td = el("td");
    td.colSpan = 2;
    td.appendChild(o2TechDetails(tech.join(" | ")));
    tr.appendChild(td);
    tbl.appendChild(tr);
  }
  return tbl;
}

function o2JoinReasons(item) {
  const out = [];
  if (typeof item.reason === "string" && item.reason.trim()) out.push(item.reason.trim());
  if (Array.isArray(item.reasons)) {
    item.reasons.forEach(r => {
      if (typeof r === "string" && r.trim() && !out.includes(r.trim())) out.push(r.trim());
    });
  }
  return out.join("; ");
}

// Words for one row of the left-out table. Display only: it decides nothing about trust.
// Checks that stop a record before its own two file checks count are said to be "not checked", so a
// row never shows "yes" or an unrelated reason beside a record that was not checked at all.
const O2_NOT_CHECKED_WHY = {
  not_loaded: "could not be loaded",
  index_untrusted: "the list itself is not in order",
};
function o2EvalCatalogItem(item, idx) {
  if (!o2IsPlainObject(item)) {
    return {
      experiment_id: "damaged entry #" + idx,
      label: "damaged entry #" + idx,
      family: "unknown",
      origStatusText: "malformed",
      cacheStatusText: "malformed",
      failedChecks: ["malformed_catalog_entry"],
      reason: "The list entry is damaged",
      detail: "catalog entry is null or not an object",
    };
  }
  const said = o2ExplainReply(item);
  // Lane T sends original_verified false with "not evaluated: ..." when it could not read the record at
  // all; that check did not fail, it was never made.
  const notEvaluated = o2Is.text(item.original_check) && /^not evaluated/.test(item.original_check) &&
    !(Array.isArray(item.failed_checks) && item.failed_checks.includes("original_verified"));
  const failedChecks = said.failedChecks.filter(fc =>
    (fc !== "server_trusted_false" || said.failedChecks.length === 1) && !(notEvaluated && fc === "original_verified"));
  const hasId = o2Is.text(item.experiment_id) && o2Is.text(item.family);
  const hasPath = o2Is.text(item.path);
  if (!hasId && !hasPath && !failedChecks.includes("malformed_catalog_entry")) failedChecks.push("malformed_catalog_entry");

  const skipped = Object.keys(O2_NOT_CHECKED_WHY).find(k => failedChecks.includes(k));
  const statusText = (v, raw, fc) => {
    if (skipped) return "not checked: " + O2_NOT_CHECKED_WHY[skipped];
    if (fc === "original_verified" && notEvaluated) return "not checked: " + item.original_check;
    if (v === true && !failedChecks.includes(fc)) return "VERIFIED (true)";
    if (v === false) return "FAILED (" + JSON.stringify(raw === undefined ? false : raw) + ")";
    return failedChecks.includes(fc) ? "FAILED (false)" : "not reported by the server";
  };
  // The reason column: fixed sentences by reason code, else by failed check. Every text in the item (its reason, its
  // detail, its path) is technical evidence and goes into the toggle under the table.
  const codes = Array.isArray(item.reason_codes) ? item.reason_codes : [];
  const known = codes.map(c => o2Own(O2_PLAIN_REASON, c)).filter(Boolean);
  const reason = known.length && known.length === codes.length ? known.join("; ") : o2PlainFailedChecks(failedChecks);
  const detail = [o2Is.text(item.detail) ? item.detail : "", o2JoinReasons(item)].concat(said.reasons.filter(r =>
    r !== O2_DEFAULT_EXCLUDED_REASON)).filter((r, i, all) => r && all.indexOf(r) === i).join("; ");
  const plainId = hasId && O2_NAME_RE.test(item.experiment_id);
  return {
    experiment_id: plainId ? item.experiment_id : (hasId || hasPath ? "unnamed file #" : "damaged entry #") + idx,
    label: hasId ? item.experiment_id : (hasPath ? item.path : "damaged entry #" + idx),
    family: hasId && O2_FAMILIES.includes(item.family) ? item.family : "unknown",
    origStatusText: statusText(said.origVerified, said.origRaw, "original_verified"),
    cacheStatusText: statusText(said.cacheVerified, said.cacheRaw, "cache_verified"),
    failedChecks,
    reason,
    detail,
  };
}

// F-1/F-2 (s165c), s170c, s173c: EXPLAINS a server reply, an index item, a nested "excluded" block or
// an HTTP 403 body in words: which checks the server says failed and why. It decides nothing about
// trust (o2Trust does, by allow list); it only picks the wording of a refusal.
// Shapes read (any one is enough):
//   failed_checks   non-empty array (any entries), non-empty string, or any other non-null value
//   excluded        true, plain object, non-empty array, non-empty string, or any value that is not
//                   false / null / 0 / "" / []
//   states, state, status, verdict   (string or array, case-insensitive): any word other than
//                   ok / verified / trusted. Exclusion-like words (excluded, unverified, rejected,
//                   failed, ...) exclude; other words (unreadable, not available, ...) mark the record
//                   not loaded.
//   trusted, ok, verified           present and not exactly true (false, null, "false", 0, ...)
//   original_verified, cache_verified   present and not exactly true
const O2_GOOD_STATE_WORDS = ["ok", "verified", "trusted"];
const O2_EXCLUSION_WORD_RE = /exclu|unverif|untrust|not[ _-]?(?:trusted|verified|ok)|reject|refus|fail|invalid|tamper|mismatch|denied|forbidden|bad/;
const O2_DEFAULT_EXCLUDED_REASON = "the server marked this record as not trusted";

function o2StateWords(v) {
  if (v === undefined) return [];
  const arr = Array.isArray(v) ? v : [v];
  return arr.map(x => (x !== null && typeof x === "object") ? JSON.stringify(x) : String(x))
    .map(s => s.trim().toLowerCase());
}

function o2ExplainReply(payload) {
  const out = {
    excluded: false, notOk: false, failedChecks: [], reasons: [],
    origVerified: null, cacheVerified: null, origRaw: undefined, cacheRaw: undefined, states: [],
    keys: [],
  };
  if (!o2IsPlainObject(payload)) return out;
  const failedChecks = out.failedChecks;
  const reasons = out.reasons;
  const addFc = (fc) => { if (typeof fc === "string" && fc.trim() && !failedChecks.includes(fc.trim())) failedChecks.push(fc.trim()); };
  const addReason = (r) => { if (r && !reasons.includes(r)) reasons.push(r); };

  const exRaw = payload.excluded;
  const exBlock = o2IsPlainObject(exRaw) ? exRaw : null;
  let saysExcluded = exBlock !== null;
  if (!exBlock && exRaw !== undefined && exRaw !== null && exRaw !== false && exRaw !== 0 && exRaw !== "" &&
      !(Array.isArray(exRaw) && exRaw.length === 0)) {
    saysExcluded = true;
    if (Array.isArray(exRaw)) exRaw.forEach(addFc);
    else addReason("server excluded: " + o2FormatVal(exRaw));
  }
  const srcs = exBlock ? [payload, exBlock] : [payload];
  const words = [];
  const flagsNotTrue = [];
  const origVals = [];
  const cacheVals = [];
  let otherFc = false;
  srcs.forEach(src => {
    const fcRaw = src.failed_checks;
    if (Array.isArray(fcRaw)) {
      if (fcRaw.length) {
        const before = failedChecks.length;
        fcRaw.forEach(addFc);
        if (failedChecks.length === before && !fcRaw.some(x => typeof x === "string" && x.trim())) otherFc = true;
      }
    } else if (typeof fcRaw === "string") {
      if (fcRaw.trim()) addFc(fcRaw);
    } else if (fcRaw !== undefined && fcRaw !== null && fcRaw !== false) {
      otherFc = true;
    }
    addReason(o2JoinReasons(src));
    ["states", "state", "status", "verdict"].forEach(k => {
      if (k === "verdict" && o2IsPlainObject(src[k])) return;   // read by o2Trust, field by field
      o2StateWords(src[k]).forEach(w => { if (!words.includes(w)) words.push(w); });
      if (Array.isArray(src[k])) src[k].forEach(s => out.states.push(String(s)));
      else if (src[k] !== undefined && src[k] !== null) out.states.push(String(src[k]));
    });
    ["trusted", "ok", "verified"].forEach(k => {
      if (src[k] !== undefined && src[k] !== true && !flagsNotTrue.includes(k)) flagsNotTrue.push(k);
    });
    if (src.original_verified !== undefined) origVals.push(src.original_verified);
    if (src.cache_verified !== undefined) cacheVals.push(src.cache_verified);
  });
  out.states = Array.from(new Set(out.states));
  const fold = (vals) => vals.length ? vals.every(v => v === true) : null;
  out.origVerified = fold(origVals);
  out.cacheVerified = fold(cacheVals);
  out.origRaw = origVals.find(v => v !== true);
  out.cacheRaw = cacheVals.find(v => v !== true);
  if (out.origVerified === false) {
    addFc("original_verified");
    if (out.origRaw !== false) addReason("original_verified is " + JSON.stringify(out.origRaw) + ", not true");
  }
  if (out.cacheVerified === false) {
    addFc("cache_verified");
    if (out.cacheRaw !== false) addReason("cache_verified is " + JSON.stringify(out.cacheRaw) + ", not true");
  }

  const badWords = words.filter(w => !O2_GOOD_STATE_WORDS.includes(w));
  const exclWords = badWords.filter(w => O2_EXCLUSION_WORD_RE.test(w));
  const otherWords = badWords.filter(w => !O2_EXCLUSION_WORD_RE.test(w));
  if (exclWords.length) {
    saysExcluded = true;
    if (!(exclWords.length === 1 && exclWords[0] === "excluded")) addReason("server state: " + exclWords.join(", "));
  }
  if (otherWords.length) out.notOk = true;
  if (otherFc) addFc("server_failed_checks");

  out.excluded = saysExcluded || failedChecks.length > 0 || flagsNotTrue.length > 0 ||
    out.origVerified === false || out.cacheVerified === false;
  if (out.excluded) {
    if (saysExcluded) addFc("server_excluded");
    if (flagsNotTrue.length) {
      addFc("server_trusted_false");
      flagsNotTrue.forEach(k => {
        const v = srcs.map(s => s[k]).find(x => x !== undefined && x !== true);
        if (v !== false) addReason(k + " is " + JSON.stringify(v) + ", not true");
      });
    }
    if (!reasons.length) reasons.push(O2_DEFAULT_EXCLUDED_REASON);
  } else if (out.notOk) {
    addReason("server state: " + otherWords.join(", "));
  }
  // The fields this explanation already covers, so o2Trust does not describe them a second time.
  out.keys = ["states", "state", "status", "verdict", "failed_checks", "excluded", "reason", "reasons"];
  return out;
}

// ============================================================================================
// s173c: DENY BY DEFAULT. o2Trust() below is the ONE place where trust is decided, for the index, for
// an index item and for a record reply. It returns trusted === true only when the reply has exactly
// the form the contract and lane T define; anything else (an unknown word, an unknown field, a
// missing field, a null, an error text, a check that throws) is not trusted. The forms are allow
// lists: nothing has to be recognised as bad to be refused.
// Every render path reads only its result. o2Tone() is the only code that can return the green class.
// Sources of the forms: O2_OBSERVATION_CONTRACT_v1.md v1.1-v1.3; observation_console/serve.py
// o2_index(), o2_record(), o2_verdict(); the closed key table KEYS in observation_console/o2_validate.py.
// ============================================================================================
const O2_FAMILIES = ["neural_net", "catboost", "lightgbm", "xgboost"];
const O2_NAME_RE = /^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$/;
const O2_SHOWN_CLASSES = ["historical", "synthetic"];
// Lane T serves historical records only. A made-up sample can be shown, but it is never trusted.
const O2_TRUSTED_CLASS = "historical";
const O2_FRESHNESS = "historical - an immutable completed record; freshness applies only to live channels";
const O2_PHASES = ["final_fit", "optuna_trial", "cv_fold"];
const O2_CHECKPOINT_STATES = ["terminal_epoch", "restored_best", "intermediate"];
const O2_STEP_KINDS = ["epoch", "round"];
const O2_GOOD_STATE = "ok";

const o2Is = {
  yes: v => v === true,
  bool: v => typeof v === "boolean",
  str: v => typeof v === "string",
  text: v => typeof v === "string" && v.trim().length > 0,
  empty: v => v === "",
  list: v => Array.isArray(v),
  count: v => Number.isInteger(v) && v >= 0,
  hex64: v => o2IsHex64(v),
  hex64OrBlock: v => o2IsHex64(v) || o2Is.block(v),
  countOrBlock: v => o2Is.count(v) || o2Is.block(v),
  textOrBlock: v => o2Is.text(v) || o2Is.block(v),
  name: v => typeof v === "string" && O2_NAME_RE.test(v),
  family: v => O2_FAMILIES.includes(v),
  copyTime: v => o2Is.block(v) && (v.status !== "recorded" || (typeof v.value === "string" && O2_ISO_TIME_RE.test(v.value))),
  shownClass: v => O2_SHOWN_CLASSES.includes(v),
  okStates: v => Array.isArray(v) && v.length === 1 && v[0] === O2_GOOD_STATE,
  block: v => o2IsPlainObject(v) && typeof v.status === "string" && O2_STATUSES.has(v.status) &&
    (v.status === "recorded" ? (v.value !== undefined && v.value !== null) : o2Is.text(v.reason)),
};

// Reply forms. need: field must be there with that value. may: field may be there, and then needs that
// value. Any other field is an unknown field and refuses the reply.
const O2_REPLY_FORM = {
  index: {
    need: {states: o2Is.okStates, error: o2Is.empty, classification: v => v === O2_TRUSTED_CLASS,
      cache_manifest: o2IsPlainObject, records: o2Is.list, excluded: o2Is.list},
    may: {schema_version: v => v === O2_SCHEMA_VERSION, freshness: v => v === O2_FRESHNESS,
      copied_at: o2Is.copyTime, read_at: o2Is.text, trust_rule: o2Is.text},
  },
  manifest: {
    need: {sha256: o2Is.hex64, verified: o2Is.yes, problem: o2Is.empty, source_manifest_verified: o2Is.yes,
      source_manifest_sha256: v => v === O2_MANIFEST_SHA256},
    may: {contract_version: o2Is.str, built_at: o2Is.str, builder: o2Is.str, records_listed: o2Is.count, cache_bytes: o2Is.count},
  },
  item: {
    need: {experiment_id: o2Is.name, family: o2Is.family, classification: o2Is.shownClass,
      trusted: o2Is.yes, cache_verified: o2Is.yes, original_verified: o2Is.yes, verdict: o2IsPlainObject},
    may: {path: o2Is.text, code_label: o2Is.str, run: o2Is.str, sample: o2Is.bool},
  },
  record: {
    need: {states: o2Is.okStates, classification: o2Is.shownClass, trusted: o2Is.yes,
      cache_verified: o2Is.yes, original_verified: o2Is.yes, verdict: o2IsPlainObject,
      record: o2IsPlainObject},
    may: {freshness: v => v === O2_FRESHNESS, copied_at: o2Is.copyTime, read_at: o2Is.text},
  },
  // The server's decision on one record. The list and the record reply must carry the same one.
  verdict: {
    need: {trusted: o2Is.yes, contract_version: v => v === O2_CONTRACT_VERSION, experiment_id: o2Is.name,
      family: o2Is.family, cache_generation: o2Is.hex64, record_sha256: o2Is.hex64, checks: o2IsPlainObject},
    may: {},
  },
  checks: {
    need: {record_version: o2Is.yes, cache_verified: o2Is.yes, contract: o2Is.yes, original_verified: o2Is.yes,
      identity_consistent: o2Is.yes},
    may: {},
  },
};

function o2Show(v) {
  const s = v === undefined ? "missing" : JSON.stringify(v);
  return s.length > 160 ? s.slice(0, 160) + "..." : s;
}

// Every way `doc` differs from the form, as {key, text}. Empty list = exactly the form.
function o2FormBreaks(form, doc, prefix) {
  const at = prefix || "";
  const f = O2_REPLY_FORM[form];
  if (!o2IsPlainObject(doc)) return [{key: form, text: at + form + " is not an object"}];
  const has = (o, k) => Object.prototype.hasOwnProperty.call(o, k);
  const out = [];
  Object.keys(f.need).forEach(k => {
    if (!has(doc, k)) out.push({key: k, missing: true, text: "missing field " + at + k});
    else if (f.need[k](doc[k]) !== true) out.push({key: k, text: at + k + " is " + o2Show(doc[k])});
  });
  Object.keys(doc).forEach(k => {
    if (has(f.need, k)) return;
    if (!has(f.may, k)) out.push({key: k, unknown: true, text: "unknown field " + at + k + ": " + o2Show(doc[k])});
    else if (f.may[k](doc[k]) !== true) out.push({key: k, text: at + k + " is " + o2Show(doc[k])});
  });
  return out;
}

const O2_VERDICT_FIELDS = ["contract_version", "experiment_id", "family", "cache_generation", "record_sha256"];

// THE trust decision. kind: "index" | "item" | "record".
// ctx for an item: {index: <trust of the index>}. ctx for a record: {item: <trust of its index item>,
// expectedItem: <the index item>}.
//   trusted  the only flag that can turn anything green
//   show     the contents may be shown. A record whose checks are clean but which holds parts this page
//            cannot read or draw is shown, marked as not trusted (amber)
//   verdict  the server's verdict, once it has exactly the form above (an item or a record)
//   outcome  "shown" | "excluded" | "refused" | "not_loaded": wording only, for a record that is not shown
function o2Trust(kind, doc, ctx) {
  const c = ctx || {};
  const t = {
    kind, trusted: false, show: false, outcome: "excluded", failedChecks: [], reasons: [], problems: [],
    verdict: null, copiedAt: null, generation: "", origVerified: null, cacheVerified: null, states: [], clsCheck: null, rec: null,
    error: "",
  };
  const fail = (fc, why) => {
    if (!t.failedChecks.includes(fc)) t.failedChecks.push(fc);
    if (why && !t.reasons.includes(why)) t.reasons.push(why);
  };
  try {
    let breaks = o2FormBreaks(kind, doc);
    if (kind === "index" && o2IsPlainObject(doc) && o2IsPlainObject(doc.cache_manifest)) {
      breaks = breaks.concat(o2FormBreaks("manifest", doc.cache_manifest, "cache_manifest."));
      t.generation = doc.cache_manifest.sha256;
    }
    if (kind !== "index" && o2IsPlainObject(doc) && o2IsPlainObject(doc.verdict)) {
      const v = doc.verdict;
      const bad = o2FormBreaks("verdict", v, "verdict.")
        .concat(o2IsPlainObject(v.checks) ? o2FormBreaks("checks", v.checks, "verdict.checks.") : []);
      breaks = breaks.concat(bad);
      if (!bad.length) t.verdict = v;
    }
    // On the index, "excluded" is the list of left-out records, not a word about the index itself.
    const said = o2ExplainReply(kind === "index" && o2IsPlainObject(doc) && Array.isArray(doc.excluded)
      ? Object.assign({}, doc, {excluded: undefined}) : doc);
    t.origVerified = said.origVerified;
    t.cacheVerified = said.cacheVerified;
    t.states = said.states;

    if (kind === "record") {
      if (o2IsPlainObject(doc) && o2Is.copyTime(doc.copied_at)) t.copiedAt = doc.copied_at;
      const read = o2ReadRecordReply(doc, c, breaks, said, t, fail);
      breaks = read.breaks;
    } else if (kind === "item" && !(c.index && c.index.kind === "index" && c.index.trusted === true)) {
      fail("index_untrusted", c.index ? c.index.reasons.join("; ") : "no index decision");
    } else if (kind === "item" && t.verdict) {
      [["experiment_id", doc.experiment_id], ["family", doc.family], ["cache_generation", c.index.generation]].forEach(([k, want]) => {
        if (t.verdict[k] !== want) fail("verdict_mismatch", "verdict " + k + " " + o2Show(t.verdict[k]) + " != " + o2Show(want));
      });
    }

    // Name the failed checks the server named itself; a break nobody named is a reply-form failure.
    if (said.excluded || said.notOk) {
      said.failedChecks.forEach(fc => fail(fc));
      if (!said.failedChecks.length) fail("server_state");
      said.reasons.forEach(r => fail(t.failedChecks[0], r));
    }
    if (t.outcome !== "not_loaded") {
      breaks.forEach(b => {
        if (kind === "item" && (b.key === "experiment_id" || b.key === "family" || b.key === "item")) {
          fail("malformed_catalog_entry", b.text);
        } else if (!said.excluded && !(said.notOk && said.keys.includes(b.key))) {
          fail("reply_form", b.text);
        }
      });
    }

    t.show = breaks.length === 0 && t.failedChecks.length === 0;
    if (t.show && kind === "record") t.problems = o2RecordProblems(t.rec);
    if (t.show) t.outcome = "shown";
    t.trusted = t.show === true && t.problems.length === 0 && doc.classification === O2_TRUSTED_CLASS &&
      (kind === "index" || t.verdict !== null);
  } catch (e) {
    t.trusted = false;
    t.show = false;
    if (t.outcome === "shown") t.outcome = "excluded";
    fail("reply_form", "the check itself failed: " + String(e && e.message ? e.message : e));
  }
  return Object.freeze(t);
}

// The only way to a green state class.
function o2Tone(trust) {
  return "state " + (trust && trust.trusted === true ? "state-ok" : "state-warn");
}

// Record part of o2Trust: is there a record, is it the one asked for, is its origin chain complete.
// It can only add failed checks.
function o2ReadRecordReply(payload, c, breaks, said, t, fail) {
  const expectedItem = c.expectedItem;
  const rec = o2IsPlainObject(payload) ? payload.record : undefined;
  if (!o2IsPlainObject(rec)) {
    if (o2IsPlainObject(payload) && !("record" in payload) && "schema_version" in payload) {
      fail("cache_verified", "bare record returned without server wrapper; a record cannot certify its own cache_verified trust");
    } else if (!said.excluded) {
      // No record and no exclusion: not loaded. A state word such as "ok" sent without a record is
      // never echoed as the state.
      t.outcome = "not_loaded";
      const bad = said.states.filter(s => s.trim().toLowerCase() !== O2_GOOD_STATE && !/^(?:verified|trusted)$/i.test(s.trim()));
      const noObject = !o2IsPlainObject(payload) || (payload.record !== null && payload.record !== undefined);
      t.states = noObject ? ["unreadable"] : (bad.length ? bad : ["not available"]);
      t.error = !o2IsPlainObject(payload) ? "server reply is not a JSON object"
        : (noObject ? "payload.record is not an object"
          : (o2JoinReasons(payload) || (o2Is.text(payload.error) ? payload.error : "no record object returned")));
      fail("not_loaded", t.error);
    }
    return {breaks};
  }
  t.rec = rec;

  if (!(c.item && c.item.kind === "item" && c.item.show === true)) {
    fail("index_untrusted", "the index does not offer this record");
  }
  if (!expectedItem || rec.experiment_id !== expectedItem.experiment_id || rec.family !== expectedItem.family) {
    fail("identity_mismatch", "requested " + (expectedItem ? expectedItem.experiment_id + "/" + expectedItem.family : "(nothing)") +
      ", server returned " + o2FormatVal(rec.experiment_id) + "/" + o2FormatVal(rec.family));
  }
  if (t.verdict) {
    const listed = c.item && c.item.verdict;
    O2_VERDICT_FIELDS.forEach(k => {
      if (!listed || t.verdict[k] !== listed[k]) {
        fail("verdict_mismatch", "record verdict " + k + " " + o2Show(t.verdict[k]) + " != list " + o2Show(listed ? listed[k] : undefined));
      }
    });
    const ext = o2IsPlainObject(rec.provenance) && o2IsPlainObject(rec.provenance.extractor) ? rec.provenance.extractor : {};
    [["experiment_id", rec.experiment_id], ["family", rec.family], ["contract_version", ext.contract_version]].forEach(([k, own]) => {
      if (t.verdict[k] !== own) fail("verdict_mismatch", "verdict " + k + " " + o2Show(t.verdict[k]) + " != record " + o2Show(own));
    });
  }
  o2OriginFailures(rec).forEach(f => fail(f[0], f[1]));
  if (t.failedChecks.includes("original_verified")) t.origVerified = false;

  t.clsCheck = o2CheckClassification(rec);
  if (!t.clsCheck.ok) {
    const rest = breaks.filter(b => b.key !== "classification");
    if (!t.failedChecks.length && !rest.length && !said.excluded && !said.notOk) t.outcome = "refused";
    fail("classification", t.clsCheck.msg);
    return {breaks: rest.length ? rest : breaks};
  }
  [["index", expectedItem && expectedItem.classification], ["reply", payload.classification]].forEach(([who, cls]) => {
    if (cls !== rec.classification) {
      fail("classification_mismatch", who + " classification " + o2FormatVal(cls) + " != record " + o2FormatVal(rec.classification));
    }
  });
  return {breaks};
}

// Contract trust chain 1 plus the record's own identity checks, as [failed check, reason] pairs.
function o2OriginFailures(rec) {
  const out = [];
  const orig = (why) => out.push(["original_verified", why]);
  const prov = o2IsPlainObject(rec.provenance) ? rec.provenance : null;
  // Lane T and the extractor write these two inside provenance; a copy at the top level is read too.
  [rec, prov || {}].forEach(src => {
    if ("identity_consistent" in src && src.identity_consistent !== true) {
      out.push(["identity_consistent", "identity_consistent is not true"]);
    }
    if ("identity_checks" in src && !(Array.isArray(src.identity_checks) && src.identity_checks.length &&
        src.identity_checks.every(x => o2IsPlainObject(x) && x.ok === true))) {
      out.push(["identity_checks", "one or more identity_checks failed"]);
    }
  });
  const unv = [];
  (function walk(node, at) {
    if (Array.isArray(node)) node.forEach((v, i) => walk(v, at + "[" + i + "]"));
    else if (o2IsPlainObject(node)) {
      if (node.status === "unverified") unv.push(at);
      Object.keys(node).forEach(k => walk(node[k], at + "." + k));
    }
  })(rec, "record");
  if (unv.length) out.push(["unverified_status", "status 'unverified' at " + unv.slice(0, 5).join(", ")]);

  if (!prov) { orig("missing provenance object"); return out; }
  if (prov.original_verified !== true) orig("provenance.original_verified is not true");
  if (!Array.isArray(prov.original_artifacts) || !prov.original_artifacts.length) {
    orig("provenance.original_artifacts is missing or empty");
    return out;
  }
  prov.original_artifacts.forEach((a, idx) => {
    const at = "original_artifacts[" + idx + "]";
    if (!o2IsPlainObject(a)) { orig(at + " is not an object"); return; }
    const ta = o2IsPlainObject(a.trust_anchor) ? a.trust_anchor : null;
    if (!ta) { orig(at + " missing trust_anchor"); return; }
    if (ta.match !== true) orig(at + " trust_anchor.match is not true");
    if (!o2IsHex64(a.sha256) || !o2IsHex64(ta.listed_sha256) ||
        a.sha256.toLowerCase() !== ta.listed_sha256.toLowerCase()) orig(at + " sha256 != listed_sha256");
    if (ta.manifest_sha256 !== O2_MANIFEST_SHA256) orig(at + " manifest_sha256 does not match contract manifest");
  });
  return out;
}

// ---- What a record may hold (allow lists). Path -> [fields it must hold, further fields it may hold].
// "[]" stands for any list position. An object with a status and no entry here is a plain status block.
// The server's validator (o2_validate.py) is the full contract; these lists are this page's own second look.
const O2_BLOCK_KEYS = [["status"], ["value", "source", "reason", "reference", "null_keys_dropped"]];
const O2_TENSOR_KEYS = [["status"], ["value", "source", "reason", "reference", "null_keys_dropped", "tensor_key", "shape",
  "count", "mean", "std", "min", "max", "l2_norm", "bins", "counts", "scope", "dtype", "stats_dtype",
  "nonfinite_count", "std_kind", "bins_note"]];
const o2StageKeys = (extra) => [O2_BLOCK_KEYS[0], O2_BLOCK_KEYS[1].concat(extra)];
const O2_RECORD_KEYS = {
  "": [["schema_version", "classification", "experiment_id", "family", "source_identity", "data_identity", "time",
    "provenance", "configuration", "topology", "measurements", "missing"], ["sample", "available_not_ingested"]],
  "source_identity": [["run", "code_commit", "code_label", "checkpoint_file", "fit", "trial", "split_seed"],
    ["experiment_folder", "code_commit_full", "code_label_source", "checkpoint_sha256", "step5_run_id", "model_id"]],
  "data_identity": [["survivor_file_sha256", "n_features", "split"], ["n_survivors", "training_window", "holdout_window"]],
  "time": [["measured_at", "artifact_completed_at", "extracted_at", "copied_at"], ["training_started_at_local"]],
  "provenance": [["original_artifacts", "original_verified", "extractor", "identity_checks", "identity_consistent"], []],
  "provenance.original_artifacts[]": [["role", "source_path", "sha256", "trust_anchor"], ["bytes"]],
  "provenance.original_artifacts[].trust_anchor": [["manifest", "manifest_sha256", "listed_sha256", "match"], ["reason"]],
  "provenance.extractor": [["script", "git_commit", "script_sha256", "contract_version"], ["script_state", "source_root",
    "manifest_path", "manifest_sha256", "config_path", "config_sha256"]],
  "provenance.identity_checks[]": [["check", "ok"], []],
  "configuration": [["selected", "configured", "effective", "retained"], []],
  "configuration.selected": o2StageKeys(["optuna_best_trial"]),
  "configuration.configured": o2StageKeys(["overrides"]),
  "configuration.effective": o2StageKeys(["absent_from_artifact", "cross_check", "checks", "precision_note"]),
  "configuration.retained": o2StageKeys([]),
  "configuration.effective.absent_from_artifact": [["keys", "reason"], []],
  "configuration.effective.cross_check": [["source", "built_with", "match_recorded_by_step5"], []],
  "configuration.effective.checks[]": [["check", "ok"], []],
  "topology": [["status", "layers"], ["evidence", "source", "reason", "weights"]],
  // weights and bias may be absent on the input layer only; o2TensorStatsInspectorRow checks that.
  "topology.layers[]": [["name", "width"], ["weights", "bias", "in_width", "state_dict_index", "linear_params_incl_bias",
    "evidence", "activation", "normalization", "normalization_params", "dropout"]],
  "topology.layers[].weights": O2_TENSOR_KEYS,
  "topology.layers[].bias": O2_TENSOR_KEYS,
  "measurements[]": [["name", "unit", "scope", "series_identity", "points", "status"], ["kind", "value", "source", "reason",
    "layer", "definition", "caution", "by_class", "recorded_value"]],
  "measurements[].series_identity": [["phase", "trial", "fold", "fit_id", "checkpoint_state"], []],
  "measurements[].points[]": [["step", "step_kind", "value", "valid"], ["status", "reason"]],
  "missing[]": [["name", "status", "reason"], ["reference"]],
  "available_not_ingested[]": [["name", "path", "reason"], []],
};
const O2_FIELD_RULE = {
  "schema_version": v => v === O2_SCHEMA_VERSION,
  "experiment_id": o2Is.name,
  "family": o2Is.family,
  "source_identity.run": o2Is.text,
  "source_identity.code_commit": o2Is.text,
  "source_identity.code_label": o2Is.text,
  "source_identity.checkpoint_file": o2Is.text,
  "source_identity.fit": o2Is.block,
  "source_identity.trial": o2Is.block,
  "source_identity.split_seed": o2Is.block,
  "data_identity.survivor_file_sha256": o2Is.hex64OrBlock,
  "data_identity.n_features": o2Is.countOrBlock,
  "data_identity.split": o2Is.textOrBlock,
  "time.measured_at": o2Is.block,
  "time.artifact_completed_at": o2Is.block,
  "time.extracted_at": o2Is.block,
  "time.copied_at": o2Is.block,
  "provenance.extractor": o2IsPlainObject,
  "provenance.extractor.script": o2Is.text,
  "provenance.extractor.git_commit": o2Is.text,
  "provenance.extractor.script_sha256": o2Is.hex64,
  "provenance.extractor.contract_version": v => v === O2_CONTRACT_VERSION,
  "provenance.original_artifacts[].role": o2Is.text,
  "provenance.original_artifacts[].source_path": o2Is.text,
  "provenance.original_artifacts[].trust_anchor.manifest": o2Is.text,
  "configuration.selected": o2Is.block,
  "configuration.configured": o2Is.block,
  "configuration.effective": o2Is.block,
  "configuration.retained": o2Is.block,
  "configuration.selected.value": v => v === null || o2IsPlainObject(v),
  "configuration.configured.value": v => v === null || o2IsPlainObject(v),
  "configuration.effective.value": v => v === null || o2IsPlainObject(v),
  "configuration.retained.value": v => v === null || o2IsPlainObject(v),
  "configuration.effective.checks[].ok": o2Is.yes,
  "configuration.effective.cross_check.match_recorded_by_step5": v => v === true || v === "absent",
  "configuration.effective.cross_check.source": o2Is.text,
  "configuration.effective.cross_check.built_with": o2IsPlainObject,
  "configuration.effective.absent_from_artifact": o2IsPlainObject,
  "configuration.effective.absent_from_artifact.keys": v => o2Is.list(v) && v.every(o2Is.text),
  "configuration.effective.absent_from_artifact.reason": o2Is.text,
  "configuration.effective.precision_note": o2Is.text,
  "configuration.configured.overrides": o2IsPlainObject,
  "topology.layers": o2Is.list,
  "topology.layers[].name": o2Is.text,
  "topology.layers[].activation": o2Is.block,
  "topology.layers[].normalization": o2Is.block,
  "topology.layers[].dropout": o2Is.block,
  "topology.layers[].linear_params_incl_bias": o2Is.countOrBlock,
  "topology.weights": o2Is.block,
  "measurements": o2Is.list,
  "measurements[].name": v => o2Own(O2_MEASUREMENT_LABELS, v) !== undefined,
  "measurements[].unit": o2Is.text,
  "measurements[].scope": o2Is.text,
  "measurements[].series_identity": o2IsPlainObject,
  "measurements[].series_identity.phase": v => O2_PHASES.includes(v),
  "measurements[].series_identity.trial": o2Is.block,
  "measurements[].series_identity.fold": o2Is.block,
  "measurements[].series_identity.fit_id": o2Is.text,
  "measurements[].series_identity.checkpoint_state": v => O2_CHECKPOINT_STATES.includes(v) ||
    (o2Is.block(v) && (v.status !== "recorded" || O2_CHECKPOINT_STATES.includes(v.value))),
  "measurements[].caution": o2Is.text,
  "measurements[].definition": o2Is.text,
  "measurements[].recorded_value": v => typeof v === "number" && Number.isFinite(v),
  "measurements[].points": o2Is.list,
  "measurements[].points[].step": v => Number.isInteger(v),
  "measurements[].points[].step_kind": v => O2_STEP_KINDS.includes(v),
  "measurements[].points[].valid": o2Is.bool,
  "missing": o2Is.list,
  "missing[].name": o2Is.text,
  "missing[].status": v => O2_STATUSES.has(v) && v !== "recorded",
  "missing[].reason": o2Is.text,
  "available_not_ingested": o2Is.list,
  "available_not_ingested[].name": o2Is.text,
  "available_not_ingested[].path": o2Is.text,
  "available_not_ingested[].reason": o2Is.text,
};
// Objects these lists may hold must be objects: a null or a bare word in them is a broken entry.
const O2_OBJECT_LISTS = ["provenance.original_artifacts[]", "provenance.identity_checks[]", "topology.layers[]",
  "measurements[]", "measurements[].points[]", "missing[]", "available_not_ingested[]", "configuration.effective.checks[]"];

function o2RecordFormProblems(rec) {
  const out = [];
  const has = (o, k) => Object.prototype.hasOwnProperty.call(o, k);
  (function walk(node, path, at) {
    if (has(O2_FIELD_RULE, path) && node !== null && O2_FIELD_RULE[path](node) !== true) {
      out.push("unexpected value at: " + at + " (" + o2Show(node) + ")");
    }
    if (O2_OBJECT_LISTS.includes(path) && !o2IsPlainObject(node)) out.push(at + " is null or not an object");
    if (Array.isArray(node)) {
      node.forEach((v, i) => {
        if (v === null && !O2_OBJECT_LISTS.includes(path + "[]")) out.push("bare null at: " + at + "[" + i + "]");
        walk(v, path + "[]", at + "[" + i + "]");
      });
      return;
    }
    if (typeof node === "number" && !Number.isFinite(node)) out.push("non-finite number at: " + at);
    if (!o2IsPlainObject(node)) return;
    const isBlock = has(node, "status");
    const keys = has(O2_RECORD_KEYS, path) ? O2_RECORD_KEYS[path] : (isBlock ? O2_BLOCK_KEYS : null);
    if (keys) {
      keys[0].forEach(k => {
        if (!has(node, k)) out.push(path === "" ? "missing top-level key: " + k : "missing key: " + at + "." + k);
      });
      Object.keys(node).forEach(k => {
        if (!keys[0].includes(k) && !keys[1].includes(k)) out.push("unknown field: " + (at ? at + "." : "") + k);
      });
    }
    if (isBlock) {
      if (typeof node.status !== "string" || !O2_STATUSES.has(node.status)) {
        out.push("malformed status (" + (node.status === "" ? '""' : o2FormatVal(node.status)) + ") at: " + at);
      } else if (node.status !== "recorded" && !o2Is.text(node.reason)) {
        out.push("missing non-empty reason for status=" + node.status + " at: " + at);
      }
    }
    Object.keys(node).forEach(k => {
      const sub = at ? at + "." + k : k;
      if (node[k] === null) {
        if (!(k === "value" && isBlock && node.status !== "recorded")) out.push("bare null at: " + sub);
        return;
      }
      walk(node[k], path ? path + "." + k : k, sub);
    });
  })(rec, "", "");

  (Array.isArray(rec.measurements) ? rec.measurements : []).forEach((m, i) => {
    if (!o2IsPlainObject(m)) return;
    const at = "measurements[" + i + "]";
    const pts = Array.isArray(m.points) ? m.points : [];
    if (m.status === "recorded") {
      if (!pts.length && (m.value === undefined || m.value === null)) out.push(at + " is recorded without points or a value");
      if (!o2Is.text(m.source)) out.push(at + " is recorded without a source");
    }
    const steps = new Set();
    pts.forEach((p, j) => {
      if (!o2IsPlainObject(p)) return;
      if (steps.has(p.step)) out.push(at + " holds step " + o2Show(p.step) + " more than once");
      steps.add(p.step);
      const good = p.valid === true
        ? (typeof p.value === "number" && Number.isFinite(p.value) && (p.status === undefined || p.status === "recorded"))
        : (p.value === null && O2_STATUSES.has(p.status) && p.status !== "recorded");
      if (!good) out.push(at + ".points[" + j + "] does not say one thing: value " + o2Show(p.value) + ", valid " +
        o2Show(p.valid) + ", status " + o2Show(p.status));
    });
  });
  return out;
}

// Everything wrong inside a record. Besides the allow lists, the sections are drawn once into a
// detached node: whatever a section itself calls malformed, refuses to draw or fails on is a problem,
// so the page can never mark a part as broken and still call the record trusted.
function o2RecordProblems(rec) {
  const problems = o2CollectSchemaProblems(rec).concat(o2RecordFormProblems(rec));
  o2RenderSections(el("div"), rec, null, problems);
  return Array.from(new Set(problems));
}

function o2CheckClassification(rec) {
  const cls = rec.classification;
  if (cls === "synthetic") {
    if (rec.sample !== true) {
      return {ok: false, msg: "INCOMPLETE SAMPLE CLASSIFICATION (synthetic without sample: true) — refused (O2-C)."};
    }
    return {
      ok: true,
      cls: "synthetic",
      bannerCls: "o2-banner-synthetic",
      plain: "This is made-up sample data for testing the page. It does not come from a real experiment.",
      bannerText: "SYNTHETIC SAMPLE (classification: synthetic, sample: true) — schema " +
        o2FormatVal(rec.schema_version) + "; not real experiment or production data.",
    };
  }
  if (cls === "historical") {
    if (rec.sample === true) {
      return {ok: false, msg: "CONFLICTING CLASSIFICATION (historical with sample: true) — refused (O2-C)."};
    }
    if ("sample" in rec && rec.sample !== false) {
      return {ok: false, msg: "MALFORMED SAMPLE FLAG on historical record — refused (O2-C)."};
    }
    return {
      ok: true,
      cls: "historical",
      bannerCls: "o2-banner-historical",
      plain: "This is a saved record of a finished training run. It never changes, so its age does not matter.",
      bannerText: "HISTORICAL RECORD (classification: historical) — schema " + o2FormatVal(rec.schema_version) +
        "; immutable completed artifact (freshness applies only to live channels).",
    };
  }
  if (cls === "live") {
    return {ok: false, msg: "UNSUPPORTED CLASSIFICATION IN O2 (live — live observation is O3, not O2) — refused."};
  }
  return {ok: false, msg: "UNSUPPORTED CLASSIFICATION (" + o2FormatVal(cls) + ") — refused."};
}

function o2CollectSchemaProblems(rec) {
  const problems = [];
  ["schema_version", "classification", "experiment_id", "family", "source_identity",
   "data_identity", "time", "provenance", "configuration", "topology", "measurements", "missing"]
    .forEach(k => {
      if (!(k in rec)) problems.push("missing top-level key: " + k);
      else if (rec[k] === null) problems.push("bare null at top-level key: " + k);
    });
  // F-3 (s165c): the value is checked, not only its presence.
  if ("schema_version" in rec && rec.schema_version !== null && rec.schema_version !== O2_SCHEMA_VERSION) {
    problems.push("schema_version is " + o2FormatVal(rec.schema_version) + ", this view reads only " + O2_SCHEMA_VERSION);
  }
  if ("source_identity" in rec && !o2IsPlainObject(rec.source_identity)) problems.push("source_identity is not an object");
  if ("data_identity" in rec && !o2IsPlainObject(rec.data_identity)) problems.push("data_identity is not an object");
  if ("time" in rec && !o2IsPlainObject(rec.time)) problems.push("time is not an object");
  if ("configuration" in rec && !o2IsPlainObject(rec.configuration)) problems.push("configuration is not an object");
  if ("topology" in rec && !o2IsPlainObject(rec.topology)) problems.push("topology is not an object");
  if ("measurements" in rec && !Array.isArray(rec.measurements)) problems.push("measurements is not an array");
  if ("missing" in rec && !Array.isArray(rec.missing)) problems.push("missing is not an array");
  return problems;
}

function o2RenderExcluded(host, excludedList, indexTrust) {
  host.textContent = "";
  const box = el("div", "o2-excluded");
  box.id = "o2-excluded";
  box.appendChild(el("h3", null, "Records left out"));
  box.appendChild(o2PlainTech("div", "o2-plain-block",
    "None of the records listed here are used in the views above. Each row says what went wrong: a check on the original training files or on the copy here did not come back clean, the record breaks the agreed layout, holds something that is not allowed here or failed its own check, it could not be loaded, or the list of records has a problem.",
    "Excluded records (unverified provenance or cache copy, refused form, not loaded, or index not in order — never shown in trusted views)"));
  if (!excludedList.length) {
    box.appendChild(indexTrust && indexTrust.trusted === true
      ? o2PlainTech("div", "note", "No records were left out.",
        "None: the index names no excluded record, and no record opened on this page so far was left out.")
      : o2PlainTech("div", "note", "It is not known which records were left out, because the list of records has a problem.",
        "The index is not in order, so its excluded list cannot be relied on."));
    host.appendChild(box);
    return;
  }
  const plainCheck = (t) => t.startsWith("VERIFIED") ? "yes"
    : (t.startsWith("FAILED") ? "no" : (t.startsWith("not checked") ? "not checked" : "not reported"));
  const evidence = [];
  const rows = excludedList.slice(0, O2_MAX_TABLE_ROWS).map((raw, i) => {
    const ev = o2EvalCatalogItem(raw, i);
    evidence.push(ev.label + " / " + ev.family + ": " + (ev.detail || "no detail given") +
      " [original_verified: " + ev.origStatusText + "; cache_verified: " + ev.cacheStatusText + "; failed checks: " +
      (ev.failedChecks.join(", ") || "none named") + "]");
    return [
      ev.experiment_id,
      ev.family,
      plainCheck(ev.origStatusText),
      plainCheck(ev.cacheStatusText),
      o2PlainFailedChecks(ev.failedChecks),
      ev.reason,
    ];
  });
  box.appendChild(o2PlainTable(
    ["record", "model type", "original files match?", "copy of the record exact?", "what went wrong", "reason given"],
    ["experiment", "family", "original_verified", "cache_verified", "failed checks", "reason"],
    rows
  ));
  const ul = el("details", "o2-tech");
  ul.appendChild(el("summary", null, O2_TECH_SUMMARY));
  evidence.forEach(t => ul.appendChild(el("div", "o2-tech-body", t)));
  box.appendChild(ul);
  if (excludedList.length > O2_MAX_TABLE_ROWS) {
    box.appendChild(el("div", "note", "Showing the first " + O2_MAX_TABLE_ROWS + " of " + excludedList.length + " records left out."));
  }
  host.appendChild(box);
}

const O2_ISO_TIME_RE = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})$/;
const O2_HEX_RE = /^(?:[0-9a-f]{7,64}|unknown)$/;

// trust.copiedAt is the server's answer, read from the receipt of the copy. The record itself was finished before it was
// copied, so its own entry can only say that the copy had not happened yet; that entry is technical detail.
function o2RenderIdentity(host, rec, trust, problems) {
  const sec = el("div", "o2-section");
  sec.id = "o2-identity";
  sec.appendChild(el("h3", null, "Which run this is"));
  sec.appendChild(o2PlainTech("div", "o2-plain-block",
    "Which experiment, model, code and data this record describes, and when it was made, so records can be told apart.",
    "Identity and timing"));
  const src = o2IsPlainObject(rec.source_identity) ? rec.source_identity : {};
  const data = o2IsPlainObject(rec.data_identity) ? rec.data_identity : {};
  const tm = o2IsPlainObject(rec.time) ? rec.time : {};
  const grid = el("div", "o2-identity-grid");

  const c1 = el("div", "o2-subcard");
  c1.appendChild(el("h4", null, "Run and model"));
  c1.appendChild(o2TechDetails("Source identity"));
  c1.appendChild(o2KvTable([
    ["experiment_id", rec.experiment_id, true, o2Is.name],
    ["family", rec.family, true, o2Is.family],
    ["classification", o2FormatVal(rec.classification) + (rec.sample === true ? " (sample: true)" : ""), true,
      () => O2_SHOWN_CLASSES.includes(rec.classification)],
    ["run", src.run, true],
    ["code_label", src.code_label, true, v => O2_CODE_LABELS.includes(v)],
    ["code_commit", src.code_commit, true, v => O2_HEX_RE.test(v)],
    ["checkpoint_file", src.checkpoint_file, true, v => /^best_model\.(?:pth|cbm|txt|json)$/.test(v)],
    ["fit", src.fit, true, v => O2_PHASES.includes(v)],
    ["trial", src.trial, true],
    ["split_seed", src.split_seed, true],
  ], problems, "source_identity"));
  grid.appendChild(c1);

  const c2 = el("div", "o2-subcard");
  c2.appendChild(el("h4", null, "Data used"));
  c2.appendChild(o2TechDetails("Data identity"));
  c2.appendChild(o2KvTable([
    ["n_features", data.n_features, true],
    ["split", data.split, true],
    ["survivor_file_sha256", data.survivor_file_sha256, true, o2IsHex64],
  ], problems, "data_identity"));
  grid.appendChild(c2);

  const c3 = el("div", "o2-subcard");
  c3.appendChild(el("h4", null, "When"));
  const isTime = v => O2_ISO_TIME_RE.test(v);
  const copied = trust && trust.copiedAt ? trust.copiedAt
    : {value: null, status: "not_recorded", reason: "the server's reply gives no copy time"};
  c3.appendChild(o2TechDetails("Timestamps (immutable historical artifact)"));
  c3.appendChild(o2KvTable([
    ["measured_at", tm.measured_at, true, isTime],
    ["artifact_completed_at", tm.artifact_completed_at, true, isTime],
    ["extracted_at", tm.extracted_at, true, isTime],
    ["copied_at", copied, true, isTime],
  ], problems, "time"));
  c3.appendChild(o2TechDetails("copied_at is the server's answer, from the copy receipt. The record's own entry was written " +
    "before the copy: " + (o2IsPlainObject(tm.copied_at) ? o2FormatVal(tm.copied_at.status) + " (" +
    o2FormatVal(tm.copied_at.reason) + ")" : o2FormatVal(tm.copied_at))));
  grid.appendChild(c3);

  sec.appendChild(grid);
  host.appendChild(sec);
}

const O2_PLAIN_ROLE = {
  checkpoint: "the saved model",
  archived_checkpoint: "the archived copy of the saved model",
  chapter14_report: "the training health report",
  stage_identity: "the run's identity file",
  sidecar: "the model's settings file",
  run_log: "the run log",
};

function o2RenderProvenance(host, rec, trust, problems) {
  const sec = el("div", "o2-section");
  sec.id = "o2-provenance";
  sec.appendChild(el("h3", null, "Where this record came from"));
  sec.appendChild(o2PlainTech("div", "o2-plain-block",
    "Two separate checks: are the original training files the ones on record, and is the record shown here exactly the one that was read out of them? The training files themselves are not here. Each check is shown on its own.",
    "Provenance line (two separate trust checks)"));
  const prov = o2IsPlainObject(rec.provenance) ? rec.provenance : {};
  // Both answers come from the trust decision; the colour is green only if the whole record is trusted.
  const origOk = Boolean(trust && trust.show === true);
  const cacheOk = Boolean(trust && trust.show === true);
  const copySha = trust && trust.verdict ? trust.verdict.record_sha256 : "";

  const checks = el("div", "o2-provenance-checks");
  const p1 = el("div", "o2-trust-pill");
  p1.appendChild(el("strong", null, "Original training files match their fingerprints: "));
  p1.appendChild(el("span", o2Tone(trust), origOk ? "yes" : "no"));
  p1.appendChild(o2TechDetails("Original-artifact trust (original_verified): " + (origOk ? "VERIFIED (true)" : "FAILED (false)")));
  checks.appendChild(p1);

  const p2 = el("div", "o2-trust-pill");
  p2.appendChild(el("strong", null, "This copy of the record is exactly what was read out: "));
  p2.appendChild(el("span", o2Tone(trust), cacheOk ? "yes" : "no"));
  p2.appendChild(o2TechDetails("Cache-copy trust (cache_verified), the extracted record against cache_manifest.json: " + (cacheOk ? "VERIFIED (true)" : "FAILED (false)") +
    (copySha ? " sha256: " + copySha : "")));
  checks.appendChild(p2);
  sec.appendChild(checks);

  sec.appendChild(o2PlainTech("div", "note", "Both must say yes; one never stands in for the other.",
    "Both checks are independent and required; one never stands in for the other."));

  const ext = o2IsPlainObject(prov.extractor) ? prov.extractor : null;
  if (!ext) {
    if (problems) problems.push("missing provenance.extractor");
    sec.appendChild(o2PlainTech("div", "prov", "The record does not say which program read it out of the training files.",
      "extractor: malformed (absent)"));
  } else {
    const named = ["script", "git_commit", "script_sha256"].every(k => o2Is.text(ext[k]));
    if (!named && problems) problems.push("provenance.extractor does not name its script, git_commit and script_sha256");
    sec.appendChild(o2PlainTech("div", "prov", named
      ? "Read out of the training files by the program named under technical details."
      : "The record does not fully say which program read it out of the training files.",
      "extractor: " + o2FormatVal(ext.script) + " | git_commit: " + o2FormatVal(ext.git_commit) +
      " | script_sha256: " + o2FormatVal(ext.script_sha256)));
  }

  const arts = Array.isArray(prov.original_artifacts) ? prov.original_artifacts : [];
  const hash = v => o2IsHex64(v) ? v : "not a fingerprint";
  if (arts.length) {
    sec.appendChild(o2PlainTable(
      ["what file", "its fingerprint", "fingerprint of the list it was checked against", "fingerprint on that list", "same?"],
      ["role", "sha256", "trust_anchor manifest_sha256", "listed_sha256", "match"],
      arts.slice(0, O2_MAX_TABLE_ROWS).map((a, idx) => {
        if (!o2IsPlainObject(a)) {
          if (problems) problems.push("original_artifacts[" + idx + "] is null/non-object");
          return ["malformed", "item #" + idx, "-", "-", "MALFORMED"];
        }
        const ta = o2IsPlainObject(a.trust_anchor) ? a.trust_anchor : {};
        return [
          o2Own(O2_PLAIN_ROLE, a.role) || "another file",
          hash(a.sha256),
          hash(ta.manifest_sha256),
          hash(ta.listed_sha256),
          ta.match === true ? "yes [VERIFIED MATCH]" : "no [MISMATCH (false)]",
        ];
      })
    ));
    sec.appendChild(o2TechDetails("where each file was: " + arts.slice(0, O2_MAX_TABLE_ROWS).map(a => o2IsPlainObject(a)
      ? o2FormatVal(a.role) + " = " + o2FormatVal(a.source_path) + " (list: " +
        o2FormatVal(o2IsPlainObject(a.trust_anchor) ? a.trust_anchor.manifest : undefined) + ")" : "malformed").join("; ")));
  } else {
    if (problems) problems.push("provenance.original_artifacts empty or absent");
    sec.appendChild(o2PlainTech("div", "note", "The record lists no original training files to check.",
      "original_artifacts: malformed (absent or empty)"));
  }
  host.appendChild(sec);
}

function o2StageMismatches(cfg) {
  const names = ["selected", "configured", "effective", "retained"];
  const vals = {};
  const keys = new Set();
  names.forEach(n => {
    const blk = o2ReadStatusBlock(cfg[n]);
    if (blk.status === "recorded" && o2IsPlainObject(blk.rawValue)) {
      vals[n] = blk.rawValue;
      Object.keys(blk.rawValue).forEach(k => keys.add(k));
    }
  });
  const notes = [];
  keys.forEach(k => {
    const seen = [];
    names.forEach(n => {
      if (vals[n] && k in vals[n]) seen.push([n, JSON.stringify(vals[n][k])]);
    });
    if (seen.length > 1 && new Set(seen.map(x => x[1])).size > 1) {
      notes.push(k + ": " + seen.map(([n, v]) => n + "=" + v).join(", "));
    }
  });
  if (vals.effective && vals.retained && typeof vals.effective.iterations === "number" &&
      typeof vals.retained.tree_count === "number" && vals.retained.tree_count !== vals.effective.iterations) {
    notes.push("tree trimming: effective.iterations=" + vals.effective.iterations +
      ", retained.tree_count=" + vals.retained.tree_count);
  }
  return notes;
}

// The "built with" settings the model file holds nothing to compare with: the ones self_check_problems in
// o2_validate.py passes over.
function o2UncheckedSettings(rec, cfg) {
  const eff = o2IsPlainObject(cfg.effective) ? cfg.effective : {};
  if (!o2IsPlainObject(eff.cross_check) || !o2IsPlainObject(eff.cross_check.built_with)) return [];
  const values = (stage) => {
    const blk = o2ReadStatusBlock(stage);
    return blk.status === "recorded" && o2IsPlainObject(blk.rawValue) ? blk.rawValue : {};
  };
  const built = values(cfg.effective);
  const kept = values(cfg.retained);
  const same = o2Own(O2_SAME_SETTING, rec.family) || {};
  return Object.keys(eff.cross_check.built_with).filter(k => {
    const have = k === "tree_count" ? o2Own(kept, o2Own(O2_KEPT_TREES, rec.family)) : o2Own(built, o2Own(same, k) || k);
    return have === undefined || have === null;
  });
}

// What a stage says about itself beside its settings, under the stage's own table.
function o2RenderStageNotes(card, key, rec, cfg) {
  const stage = o2IsPlainObject(cfg[key]) ? cfg[key] : {};
  const note = (plain, tech) => card.appendChild(o2PlainTech("div", "note", plain, tech));
  if (key === "selected" && stage.optuna_best_trial !== undefined) {
    card.appendChild(o2TechDetails("optuna_best_trial: " + o2FormatVal(stage.optuna_best_trial)));
  }
  if (key === "configured" && o2IsPlainObject(stage.overrides) && Object.keys(stage.overrides).length) {
    // "Command line" only when every entry's source is exactly "cli --" and that setting's own name, as the trainer
    // writes it ("cli --dropout" for dropout). Any other text, also one that only starts that way, claims nothing.
    const cli = Object.entries(stage.overrides).every(([k, o]) => o2IsPlainObject(o) && o.source === "cli --" + k.replace(/_/g, "-"));
    note(cli ? "Some settings were given on the command line, in place of what the search chose. They are listed under technical details."
      : "The record also lists changes to some settings, without saying clearly where they came from. They are listed under technical details.",
      "overrides: " + o2FormatVal(stage.overrides));
  }
  if (key !== "effective") return;
  const unchecked = o2UncheckedSettings(rec, cfg);
  if (unchecked.length) {
    note("These settings could not be checked against the model file. They are only what the training run reported: " +
      unchecked.map(k => O2_SETTING_NAMES.has(k) ? k : "another setting").join(", ") + ".",
    "not compared: " + unchecked.map(k => k + " = " + o2FormatVal(stage.cross_check.built_with[k])).join("; ") +
      " | source: " + o2FormatVal(stage.cross_check.source));
  }
  const absent = stage.absent_from_artifact;
  if (o2IsPlainObject(absent)) {
    note("The model file does not store every training setting. The ones it leaves out are listed under technical details.",
      "absent_from_artifact: " + (Array.isArray(absent.keys) ? absent.keys.join(", ") : o2FormatVal(absent.keys)) +
      " | reason: " + o2FormatVal(absent.reason));
  }
  if (stage.precision_note !== undefined) card.appendChild(o2TechDetails("precision_note: " + o2FormatVal(stage.precision_note)));
}

function o2RenderConfigStages(host, rec, problems) {
  const sec = el("div", "o2-section");
  sec.id = "o2-config-stages";
  sec.appendChild(el("h3", null, "Model settings, stage by stage"));
  sec.appendChild(o2PlainTech("div", "o2-plain-block",
    "The model settings at four stages: what the search planned, what was handed to training, what was actually built, and what was kept at the end. Each stage is read on its own, never guessed from another.",
    "Configuration stages (selected / configured / effective / retained). No stage is inferred from another."));
  const cfg = o2IsPlainObject(rec.configuration) ? rec.configuration : {};
  const notes = o2StageMismatches(cfg);
  if (notes.length) {
    sec.appendChild(o2PlainTech("div", "o2-callout",
      "The stages differ: what was built or kept is not the same as what was planned. The differences are listed under technical details.",
      "Stage mismatch / trimming observed: " + notes.join(" | ")));
  }

  const stages = [
    ["selected", "Planned", "Selected: Optuna choice"],
    ["configured", "Passed on", "Configured: Passed to trainer"],
    ["effective", "Actually built", "Effective: As built (from model artifact)"],
    ["retained", "Kept", "Retained: After best-model trimming"],
  ];
  const grid = el("div", "o2-stages-grid");
  stages.forEach(([key, title, sub]) => {
    const card = el("div", "o2-stage-card");
    card.dataset.stage = key;
    const blk = o2ReadStatusBlock(cfg[key], "configuration." + key, problems);
    const head = el("div", "o2-stage-head");
    head.appendChild(el("span", "o2-stage-title", title));
    head.appendChild(o2StatusBadge(blk.status));
    card.appendChild(head);
    card.appendChild(o2TechDetails(sub));
    if (blk.status === "recorded" && o2IsPlainObject(blk.rawValue)) {
      const entries = Object.entries(blk.rawValue).map(([k, v]) => [k, v, false]);
      card.appendChild(entries.length ? o2KvTable(entries, problems, "configuration." + key)
        : o2PlainTech("div", "note", "This stage holds no settings.", "empty object"));
    } else if (blk.status === "recorded") {
      if (problems) problems.push("configuration." + key + " is not a set of settings");
      card.appendChild(o2PlainStatus("malformed", "value is not an object: " + blk.valueText));
    } else {
      card.appendChild(o2PlainStatus(blk.status, blk.valueText + (blk.detail ? " — " + blk.detail : "")));
    }
    if (blk.detail && blk.status === "recorded") {
      card.appendChild(o2TechDetails(blk.detail));
    }
    o2RenderStageNotes(card, key, rec, cfg);
    grid.appendChild(card);
  });
  sec.appendChild(grid);
  host.appendChild(sec);
}

function o2LayerLabel(name, idx, total) {
  if (!name) {
    if (idx === 0) return "Input";
    if (idx === total - 1) return "Output";
    return "Hidden " + idx;
  }
  const lower = String(name).toLowerCase();
  if (lower === "input") return "Input";
  if (lower === "output") return "Output";
  const m = /^hidden_(\d+)$/.exec(lower);
  if (m) return "Hidden " + m[1];
  return String(name).replace(/_/g, " ");
}

function o2FormatNum(x) {
  if (typeof x !== "number" || !Number.isFinite(x)) return o2FormatVal(x);
  if (x === 0) return "0";
  const ax = Math.abs(x);
  if (ax < 1e-3 || ax >= 1e5) return x.toExponential(3);
  return x.toPrecision(4);
}

function o2ValidateTensorStatsBlock(blk, fieldLabel, problems) {
  if (blk === null) {
    if (problems && fieldLabel) problems.push("bare null at: " + fieldLabel);
    return {
      kind: "status", status: "malformed", valueText: "malformed (bare null)",
      detail: "bare null violates contract v1.1 null rule", raw: null, malformed: true,
    };
  }
  if (!o2IsPlainObject(blk)) {
    if (problems && fieldLabel) problems.push("non-object block at: " + fieldLabel);
    return {
      kind: "status", status: "malformed", valueText: "malformed (" + o2FormatVal(blk) + ")",
      detail: "expected status object for tensor histogram/stats", raw: null, malformed: true,
    };
  }
  const rawSt = blk.status;
  if (typeof rawSt !== "string" || !O2_STATUSES.has(rawSt)) {
    const desc = "malformed status (" + (rawSt === "" ? '""' : String(rawSt)) + ")";
    if (problems && fieldLabel) problems.push(desc + " at: " + fieldLabel);
    return {
      kind: "status", status: "malformed", valueText: desc,
      detail: blk.reason ? ("reason: " + String(blk.reason)) : "status outside contract vocabulary",
      raw: null, malformed: true,
    };
  }
  if (rawSt !== "recorded") {
    const hasReason = typeof blk.reason === "string" && blk.reason.trim().length > 0;
    if (!hasReason && problems && fieldLabel) {
      problems.push("missing non-empty reason for status=" + rawSt + " at: " + fieldLabel);
    }
    return {
      kind: "status",
      status: hasReason ? rawSt : "malformed",
      valueText: hasReason ? rawSt : ("malformed (" + rawSt + " without reason)"),
      detail: hasReason ? ("reason: " + blk.reason) : "malformed: missing reason",
      raw: null,
      malformed: !hasReason,
    };
  }

  const errs = [];
  if ("tensor_key" in blk && blk.tensor_key === null) errs.push("tensor_key is bare null");
  else if (typeof blk.tensor_key !== "string" || !blk.tensor_key.trim()) {
    errs.push("tensor_key must be a non-empty string");
  }
  if ("source" in blk && blk.source === null) errs.push("source is bare null");
  if ("scope" in blk && blk.scope === null) errs.push("scope is bare null");
  if ("bins_note" in blk && blk.bins_note === null) errs.push("bins_note is bare null");

  const countValid = typeof blk.count === "number" && Number.isFinite(blk.count) &&
    Number.isInteger(blk.count) && blk.count > 0;
  if (!countValid) errs.push("count must be a finite positive integer");

  ["mean", "std", "min", "max", "l2_norm"].forEach(k => {
    if (typeof blk[k] !== "number" || !Number.isFinite(blk[k])) {
      errs.push(k + " must be a finite number");
    }
  });
  if (typeof blk.std === "number" && Number.isFinite(blk.std) && blk.std < 0) errs.push("std must be >= 0");
  if (typeof blk.l2_norm === "number" && Number.isFinite(blk.l2_norm) && blk.l2_norm < 0) {
    errs.push("l2_norm must be >= 0");
  }
  if (countValid && typeof blk.std === "number" && Number.isFinite(blk.std) && blk.std >= 0) {
    if (blk.count === 1 && blk.std > 1e-9) {
      errs.push("std must be 0 when count is 1");
    }
    if (typeof blk.min === "number" && typeof blk.max === "number" &&
        Number.isFinite(blk.min) && Number.isFinite(blk.max) && blk.min === blk.max &&
        blk.std > 1e-7 * Math.max(1, Math.abs(blk.min))) {
      errs.push("std must be 0 when min == max");
    }
  }
  if (countValid && ["mean", "std", "l2_norm"].every(k => typeof blk[k] === "number" && Number.isFinite(blk[k])) &&
      blk.std >= 0 && blk.l2_norm >= 0) {
    const expectedL2 = Math.sqrt(blk.count * (blk.std * blk.std + blk.mean * blk.mean));
    const l2Tol = 1e-3 * Math.max(expectedL2, blk.l2_norm) + 1e-7;
    if (Math.abs(blk.l2_norm - expectedL2) > l2Tol) {
      errs.push("l2_norm inconsistent with count, mean, and std");
    }
  }
  if (typeof blk.min === "number" && typeof blk.max === "number" &&
      Number.isFinite(blk.min) && Number.isFinite(blk.max)) {
    if (blk.min > blk.max) {
      errs.push("min > max");
    } else if (typeof blk.mean === "number" && Number.isFinite(blk.mean)) {
      const tol = 1e-6 * Math.max(Math.abs(blk.min), Math.abs(blk.max)) + 1e-7;
      if (blk.mean < blk.min - tol || blk.mean > blk.max + tol) {
        errs.push("mean outside [min, max]");
      }
    }
  }

  const hasBins = Array.isArray(blk.bins);
  const hasCounts = Array.isArray(blk.counts);
  if (!hasBins) errs.push("bins array absent");
  if (!hasCounts) errs.push("counts array absent");
  if (hasBins && hasCounts) {
    if (blk.counts.length !== O2_CONTRACT_HIST_BINS) {
      errs.push("counts length (" + blk.counts.length + ") != " + O2_CONTRACT_HIST_BINS + " (contract specifies 32)");
    }
    if (blk.bins.length !== blk.counts.length + 1) {
      errs.push("bins length (" + blk.bins.length + ") != counts.length + 1 (" + (blk.counts.length + 1) + ")");
    }
    let edgesOk = true;
    for (let i = 0; i < blk.bins.length; i++) {
      const e = blk.bins[i];
      if (typeof e !== "number" || !Number.isFinite(e)) {
        errs.push("non-finite bin edge at [" + i + "]");
        edgesOk = false;
        break;
      }
      if (i > 0 && e <= blk.bins[i - 1]) {
        errs.push("bin edges are not strictly increasing at [" + i + "]");
        edgesOk = false;
        break;
      }
    }
    if (edgesOk && blk.counts.length === O2_CONTRACT_HIST_BINS &&
        blk.bins.length === O2_CONTRACT_HIST_BINS + 1) {
      const span = blk.bins[blk.bins.length - 1] - blk.bins[0];
      const expectedW = span / O2_CONTRACT_HIST_BINS;
      const widthTol = 1e-4 * Math.max(1e-12, span);
      for (let i = 0; i < blk.counts.length; i++) {
        const wd = blk.bins[i + 1] - blk.bins[i];
        if (Math.abs(wd - expectedW) > widthTol) {
          errs.push("bin widths are not equal at [" + i + "]");
          break;
        }
      }
    }
    let countSum = 0;
    let countsOk = true;
    for (let i = 0; i < blk.counts.length; i++) {
      const c = blk.counts[i];
      if (typeof c !== "number" || !Number.isFinite(c) || !Number.isInteger(c) || c < 0) {
        errs.push("invalid bin count at [" + i + "]");
        countsOk = false;
        break;
      }
      countSum += c;
    }
    if (edgesOk && countsOk && blk.counts.length > 0) {
      if (countSum <= 0) errs.push("histogram counts sum to 0");
      else if (countValid && countSum !== blk.count) {
        errs.push("histogram counts sum (" + countSum + ") != count (" + blk.count + ")");
      }
      if (typeof blk.min === "number" && typeof blk.max === "number" &&
          Number.isFinite(blk.min) && Number.isFinite(blk.max)) {
        const bTol = 1e-6 * Math.max(Math.abs(blk.min), Math.abs(blk.max)) + 1e-7;
        if (blk.bins[0] > blk.min + bTol || blk.bins[blk.bins.length - 1] < blk.max - bTol) {
          errs.push("bin edges do not bracket [min, max]");
        }
      }
    }
  }

  if (errs.length) {
    if (problems && fieldLabel) problems.push(fieldLabel + ": " + errs.join("; "));
    return {
      kind: "status",
      status: "invalid",
      valueText: "invalid (" + errs[0] + ")",
      detail: errs.join("; "),
      raw: null,
      malformed: true,
    };
  }

  const degenerate = blk.bins[blk.bins.length - 1] <= blk.bins[0];
  const source = typeof blk.source === "string" && blk.source.trim() ? blk.source : "";
  const tensorKey = typeof blk.tensor_key === "string" && blk.tensor_key.trim() ? blk.tensor_key : "";
  const binsNote = typeof blk.bins_note === "string" && blk.bins_note.trim() ? blk.bins_note.trim() : "";
  return {
    kind: "recorded",
    status: "recorded",
    tensorKey,
    source,
    binsNote,
    count: blk.count,
    mean: blk.mean,
    std: blk.std,
    min: blk.min,
    max: blk.max,
    l2Norm: blk.l2_norm,
    bins: blk.bins,
    counts: blk.counts,
    degenerate,
  };
}

function o2WeightHistogramSvg(ts, w, h, savedLabel) {
  const svg = document.createElementNS(SVGNS, "svg");
  svg.setAttribute("class", "o2-hist-svg");
  svg.setAttribute("viewBox", "0 0 " + w + " " + h);
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label",
    (ts.tensorKey || "tensor") + " histogram (" + ts.counts.length + " bins, " + savedLabel + ")");

  const padL = 8, padR = 8, padT = 13, padB = 18;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const loEdge = ts.bins[0];
  const hiEdge = ts.bins[ts.bins.length - 1];
  const span = hiEdge - loEdge;
  const maxCount = o2MinMax(ts.counts)[1];

  const peakTxt = document.createElementNS(SVGNS, "text");
  peakTxt.setAttribute("x", w - padR);
  peakTxt.setAttribute("y", 10);
  peakTxt.setAttribute("text-anchor", "end");
  peakTxt.setAttribute("font-size", "9");
  peakTxt.style.fill = "var(--muted)";
  peakTxt.textContent = "max bin: " + maxCount.toLocaleString("en-US");
  svg.appendChild(peakTxt);

  const baseLine = document.createElementNS(SVGNS, "line");
  baseLine.setAttribute("x1", padL);
  baseLine.setAttribute("y1", padT + plotH);
  baseLine.setAttribute("x2", padL + plotW);
  baseLine.setAttribute("y2", padT + plotH);
  baseLine.style.stroke = "var(--border)";
  baseLine.setAttribute("stroke-width", "1");
  svg.appendChild(baseLine);

  let zeroX = null;
  if (loEdge < 0 && hiEdge > 0 && span > 0) {
    zeroX = padL + ((0 - loEdge) / span) * plotW;
    const zLine = document.createElementNS(SVGNS, "line");
    zLine.setAttribute("x1", zeroX.toFixed(2));
    zLine.setAttribute("y1", padT);
    zLine.setAttribute("x2", zeroX.toFixed(2));
    zLine.setAttribute("y2", padT + plotH);
    zLine.style.stroke = "var(--o2-hist-zero)";
    zLine.setAttribute("stroke-width", "1");
    zLine.setAttribute("stroke-dasharray", "2,2");
    svg.appendChild(zLine);
  }

  for (let i = 0; i < ts.counts.length; i++) {
    const cnt = ts.counts[i];
    if (cnt <= 0) continue;
    const x0 = padL + ((ts.bins[i] - loEdge) / span) * plotW;
    const x1 = padL + ((ts.bins[i + 1] - loEdge) / span) * plotW;
    const bx = x0 + 0.4;
    const bw = Math.max(1.2, Math.min(padL + plotW - bx, (x1 - x0) - 0.8));
    const bh = Math.max(2, (cnt / maxCount) * plotH);
    const by = padT + plotH - bh;
    const rect = document.createElementNS(SVGNS, "rect");
    rect.setAttribute("x", bx.toFixed(2));
    rect.setAttribute("y", by.toFixed(2));
    rect.setAttribute("width", bw.toFixed(2));
    rect.setAttribute("height", bh.toFixed(2));
    rect.style.fill = "var(--o2-hist-bar)";
    const tip = document.createElementNS(SVGNS, "title");
    tip.textContent = "[" + o2FormatNum(ts.bins[i]) + ", " + o2FormatNum(ts.bins[i + 1]) +
      (i === ts.counts.length - 1 ? "]: " : "): ") + cnt;   // the last bin also counts its upper edge (numpy.histogram)
    rect.appendChild(tip);
    svg.appendChild(rect);
  }

  const loTxt = document.createElementNS(SVGNS, "text");
  loTxt.setAttribute("x", padL);
  loTxt.setAttribute("y", h - 4);
  loTxt.setAttribute("text-anchor", "start");
  loTxt.setAttribute("font-size", "9");
  loTxt.style.fill = "var(--muted)";
  loTxt.textContent = o2FormatNum(loEdge);
  svg.appendChild(loTxt);

  if (zeroX !== null && zeroX > padL + 30 && zeroX < padL + plotW - 30) {
    const zTxt = document.createElementNS(SVGNS, "text");
    zTxt.setAttribute("x", zeroX.toFixed(1));
    zTxt.setAttribute("y", h - 4);
    zTxt.setAttribute("text-anchor", "middle");
    zTxt.setAttribute("font-size", "9");
    zTxt.style.fill = "var(--muted)";
    zTxt.textContent = "0";
    svg.appendChild(zTxt);
  }

  const hiTxt = document.createElementNS(SVGNS, "text");
  hiTxt.setAttribute("x", padL + plotW);
  hiTxt.setAttribute("y", h - 4);
  hiTxt.setAttribute("text-anchor", "end");
  hiTxt.setAttribute("font-size", "9");
  hiTxt.style.fill = "var(--muted)";
  hiTxt.textContent = o2FormatNum(hiEdge);
  svg.appendChild(hiTxt);

  return svg;
}

function o2InvalidateTensorRow(row, msg, fieldLabel, problems) {
  if (problems && fieldLabel) problems.push(fieldLabel + ": " + msg);
  row.status = "invalid";
  row.value = "invalid (" + msg + ")";
  row.detail = msg;
  row.tensorStats = null;
}

function o2TensorStatsInspectorRow(label, key, layer, idx, problems, dupTensorKeys, savedLabel) {
  if (!(key in layer)) {
    // Contract v1.3: every layer with weights says something about them; the input layer has none.
    if (problems && idx > 0) problems.push("missing key: layer[" + idx + "]." + key);
    return {
      label,
      value: "absent from layer record" + (idx === 0 ? " (input layer has no trainable " + key + ")" : ""),
      status: "absent",
      detail: key + " tensor summary key not present in layer record (" + savedLabel + ")",
      tensorStats: null,
    };
  }
  const fieldLabel = "layer[" + idx + "]." + key;
  const res = o2ValidateTensorStatsBlock(layer[key], fieldLabel, problems);
  if (res.kind !== "recorded") {
    return {
      label,
      value: res.valueText,
      status: res.status,
      detail: res.detail,
      tensorStats: null,
    };
  }
  if (key === "weights" && /\.bias$/i.test(res.tensorKey)) {
    const msg = "weights block references bias tensor_key '" + res.tensorKey + "'";
    if (problems) problems.push(fieldLabel + ": " + msg);
    return {label, value: "invalid (" + msg + ")", status: "invalid", detail: msg, tensorStats: null};
  }
  if (key === "bias" && /\.weights?$/i.test(res.tensorKey)) {
    const msg = "bias block references weight tensor_key '" + res.tensorKey + "'";
    if (problems) problems.push(fieldLabel + ": " + msg);
    return {label, value: "invalid (" + msg + ")", status: "invalid", detail: msg, tensorStats: null};
  }
  if (typeof layer.state_dict_index === "number" && Number.isInteger(layer.state_dict_index)) {
    const idxPat = new RegExp("(?:^|\\.)" + layer.state_dict_index + "\\.");
    if (!idxPat.test(res.tensorKey)) {
      const msg = "tensor_key '" + res.tensorKey + "' does not match state_dict_index " + layer.state_dict_index;
      if (problems) problems.push(fieldLabel + ": " + msg);
      return {label, value: "invalid (" + msg + ")", status: "invalid", detail: msg, tensorStats: null};
    }
  }
  if (dupTensorKeys && dupTensorKeys.has(res.tensorKey)) {
    const msg = "duplicate tensor_key across layers: " + res.tensorKey;
    if (problems) problems.push(fieldLabel + ": " + msg);
    return {label, value: "invalid (" + msg + ")", status: "invalid", detail: msg, tensorStats: null};
  }
  return {
    label,
    status: "recorded",
    value: "mean=" + o2FormatNum(res.mean) + " | std=" + o2FormatNum(res.std) +
      " | min=" + o2FormatNum(res.min) + " | max=" + o2FormatNum(res.max) +
      " | l2_norm=" + o2FormatNum(res.l2Norm),
    detail: res.source ? ("source: " + res.source) : "",
    tensorStats: res,
  };
}

const O2_LAYER_WORDS = ["relu", "leaky_relu", "leaky_relu(0.01)", "elu", "selu", "gelu", "silu", "mish", "softplus", "tanh",
  "sigmoid", "identity", "batchnorm1d", "layernorm", "groupnorm"];
const o2LayerWord = (w) => O2_LAYER_WORDS.includes(w) ? w : O2_IN_TECH;

function o2InspectorRows(layer, idx, problems, dupTensorKeys, savedLabel) {
  const rows = [];
  if (!("width" in layer)) {
    if (problems) problems.push("layer[" + idx + "] missing width");
    rows.push({label: "Width", value: "malformed (absent key)", status: "malformed", detail: "width absent from layer record"});
  } else if (typeof layer.width === "number") {
    if (Number.isFinite(layer.width) && Number.isInteger(layer.width) && layer.width > 0) {
      rows.push({label: "Width", value: layer.width.toLocaleString("en-US") + " units", status: "recorded", detail: ""});
    } else {
      if (problems) problems.push("layer[" + idx + "] non-physical width: " + layer.width);
      rows.push({label: "Width", value: String(layer.width) + " units (non-physical)", status: "invalid", detail: "width must be a finite positive integer"});
    }
  } else {
    if (problems) problems.push("layer[" + idx + "] invalid width type");
    rows.push({label: "Width", value: o2FormatVal(layer.width), status: "malformed", detail: "width is not numeric"});
  }

  if (typeof layer.linear_params_incl_bias === "number") {
    if (Number.isFinite(layer.linear_params_incl_bias) && Number.isInteger(layer.linear_params_incl_bias) &&
        layer.linear_params_incl_bias >= 0) {
      rows.push({
        label: "Linear parameters",
        value: layer.linear_params_incl_bias.toLocaleString("en-US") + " incl. bias",
        status: "recorded",
        detail: "weights + biases from checkpoint tensor shapes (excludes normalization params)",
      });
    } else {
      if (problems) problems.push("layer[" + idx + "] non-physical linear_params_incl_bias: " + layer.linear_params_incl_bias);
      rows.push({
        label: "Linear parameters",
        value: String(layer.linear_params_incl_bias) + " incl. bias (non-physical)",
        status: "invalid",
        detail: "parameter count must be a finite non-negative integer",
      });
    }
  } else if ("linear_params_incl_bias" in layer) {
    const lp = o2ReadStatusBlock(layer.linear_params_incl_bias, "layer[" + idx + "].linear_params_incl_bias", problems);
    rows.push({label: "Linear parameters", value: lp.valueText, status: lp.status, detail: lp.detail});
  } else {
    rows.push({
      label: "Linear parameters",
      value: idx === 0 ? "absent from layer record (input has no linear map)" : "absent from layer record",
      status: "absent",
      detail: "linear_params_incl_bias key not present in layer object",
    });
  }

  const act = "activation" in layer
    ? o2ReadStatusBlock(layer.activation, "layer[" + idx + "].activation", problems)
    : {status: "absent", valueText: "absent from layer record", detail: ""};
  const norm = "normalization" in layer
    ? o2ReadStatusBlock(layer.normalization, "layer[" + idx + "].normalization", problems)
    : {status: "absent", valueText: "absent from layer record", detail: ""};
  rows.push({
    label: "Activation / norm",
    status: null,
    parts: [
      {plain: "Activation: " + (act.status === "recorded" ? o2LayerWord(act.valueText) : ""), status: act.status},
      {plain: "Scaling: " + (norm.status === "recorded" ? o2LayerWord(norm.valueText) : ""), status: norm.status},
    ],
    value: "",
    tech: "Activation: " + act.valueText + " | Norm: " + norm.valueText,
    detail: "Read effective config — " + ([act.detail, norm.detail].filter(Boolean).join("; ") || "per-layer settings"),
  });

  const wRow = o2TensorStatsInspectorRow("Weights", "weights", layer, idx, problems, dupTensorKeys, savedLabel);
  const bRow = o2TensorStatsInspectorRow("Bias", "bias", layer, idx, problems, dupTensorKeys, savedLabel);
  if (wRow.tensorStats && bRow.tensorStats) {
    const wPrefix = /^(.*)\.weights?$/i.exec(wRow.tensorStats.tensorKey);
    const bPrefix = /^(.*)\.bias$/i.exec(bRow.tensorStats.tensorKey);
    if (wPrefix && bPrefix && wPrefix[1] !== bPrefix[1]) {
      const msg = "weights tensor_key '" + wRow.tensorStats.tensorKey + "' and bias tensor_key '" +
        bRow.tensorStats.tensorKey + "' belong to different layers";
      o2InvalidateTensorRow(wRow, msg, "layer[" + idx + "].weights", problems);
      o2InvalidateTensorRow(bRow, msg, "layer[" + idx + "].bias", problems);
    }
  }
  if (typeof layer.linear_params_incl_bias === "number" && Number.isFinite(layer.linear_params_incl_bias) &&
      Number.isInteger(layer.linear_params_incl_bias) && layer.linear_params_incl_bias >= 0) {
    if (wRow.tensorStats && bRow.tensorStats &&
        wRow.tensorStats.count + bRow.tensorStats.count !== layer.linear_params_incl_bias) {
      const msg = "weights.count + bias.count (" + (wRow.tensorStats.count + bRow.tensorStats.count) +
        ") != linear_params_incl_bias (" + layer.linear_params_incl_bias + ")";
      o2InvalidateTensorRow(wRow, msg, "layer[" + idx + "].weights", problems);
      o2InvalidateTensorRow(bRow, msg, "layer[" + idx + "].bias", problems);
    } else if (wRow.tensorStats && bRow.status === "not_applicable" &&
        wRow.tensorStats.count !== layer.linear_params_incl_bias) {
      const msg = "weights.count (" + wRow.tensorStats.count + ") != linear_params_incl_bias (" +
        layer.linear_params_incl_bias + ")";
      o2InvalidateTensorRow(wRow, msg, "layer[" + idx + "].weights", problems);
    }
  }

  if ("weights" in layer) {
    rows.push({
      label: "Weight distribution",
      value: wRow.tensorStats
        ? ("Checkpoint-derived (" + savedLabel + ")")
        : ("Checkpoint-derived (" + wRow.value + ")"),
      plain: "See Weights and Bias below.",
      status: wRow.status,
      detail: wRow.detail || savedLabel,
    });
  } else {
    rows.push({
      label: "Weight distribution",
      value: "Checkpoint-derived (absent from layer record)",
      status: "absent",
      detail: "Checkpoint-derived summary key not present in layer record",
    });
  }

  rows.push(wRow);
  rows.push(bRow);

  // The contract has no place for these in a layer, so the page says so instead of reading one.
  [["Gradient history", "Recorded telemetry only"], ["Activation history", "Recorded telemetry only"],
    ["Weight evolution", "Snapshots required"]].forEach(([label, needs]) => {
    rows.push({label, value: needs + " (absent from layer record)", status: "absent", detail: "not part of the record contract"});
  });
  return rows;
}

function o2RenderArchitectureSnapshot(host, rec, problems) {
  if (rec.family !== "neural_net") {
    const sec = el("div", "o2-section");
    sec.id = "o2-topology-status";
    sec.appendChild(el("h3", null, "How this model is built"));
    sec.appendChild(o2PlainTech("div", "o2-plain-block",
      "This is not a neural network, so it has no layer diagram. Its structure and weight spread are shown only where the record holds them.",
      "Model topology and weight histograms (non-neural family: " + o2FormatVal(rec.family) + ")"));
    const topo = o2IsPlainObject(rec.topology) ? rec.topology : null;
    if (!topo) {
      if (problems) problems.push("missing or malformed topology object");
      sec.appendChild(o2PlainTech("div", "note", "The record does not say how this model is built.", "topology: malformed (absent)"));
      host.appendChild(sec);
      return;
    }
    const topoInfo = o2ReadStatusBlock(topo, "topology", problems);
    const topoRow = el("div", "o2-inspector-row");
    const topoLbl = el("div", "o2-inspector-label", "Layers ");
    if (topo.status === "recorded" || topoInfo.status === "recorded") {
      if (problems) problems.push("non-neural family '" + o2FormatVal(rec.family) + "' has topology.status='recorded'");
      topoLbl.appendChild(o2StatusBadge("invalid"));
      topoRow.appendChild(topoLbl);
      topoRow.appendChild(o2PlainTech("div", "o2-inspector-detail",
        "The record claims layers for a model that has none, so they are not shown.",
        "topology.status: invalid: non-neural family cannot record neural layer topology"));
    } else {
      topoLbl.appendChild(o2StatusBadge(topoInfo.status));
      topoRow.appendChild(topoLbl);
      topoRow.appendChild(o2PlainStatus(topoInfo.status, "topology: " + topoInfo.valueText + (topoInfo.detail ? " — " + topoInfo.detail : ""), "o2-inspector-detail"));
    }
    sec.appendChild(topoRow);

    const wRow = el("div", "o2-inspector-row");
    const wLbl = el("div", "o2-inspector-label", "Weight spread ");
    if ("weights" in topo) {
      const wRaw = topo.weights;
      const wInfo = o2ReadStatusBlock(wRaw, "topology.weights", problems);
      if ((o2IsPlainObject(wRaw) && wRaw.status === "recorded") || wInfo.status === "recorded") {
        if (problems) problems.push("non-neural family '" + o2FormatVal(rec.family) + "' has topology.weights.status='recorded'");
        wLbl.appendChild(o2StatusBadge("invalid"));
        wRow.appendChild(wLbl);
        wRow.appendChild(o2PlainTech("div", "o2-inspector-detail",
          "The record claims a weight spread for a model that has none, so it is not shown.",
          "Weight histograms (topology.weights): invalid: tree families have no neural weight histograms"));
      } else {
        wLbl.appendChild(o2StatusBadge(wInfo.status));
        wRow.appendChild(wLbl);
        wRow.appendChild(o2PlainStatus(wInfo.status, "Weight histograms (topology.weights): " + wInfo.valueText +
          (wInfo.detail ? " — " + wInfo.detail : ""), "o2-inspector-detail"));
      }
    } else {
      if (problems) problems.push("missing key: topology.weights");
      wLbl.appendChild(o2StatusBadge("absent"));
      wRow.appendChild(wLbl);
      wRow.appendChild(o2PlainStatus("absent", "Weight histograms (topology.weights): key absent from record (non-neural family)", "o2-inspector-detail"));
    }
    sec.appendChild(wRow);
    host.appendChild(sec);
    return;
  }
  const sec = el("div", "o2-section");
  sec.id = "o2-effective-architecture";
  const topo = o2IsPlainObject(rec.topology) ? rec.topology : {};

  const head = el("div", "o2-arch-head");
  head.appendChild(el("div", "o2-arch-title", "The network as actually built"));
  head.appendChild(o2PlainTech("div", "o2-plain-block",
    "The layers of the network and their sizes, read from the saved model file. The settings that were only planned are never drawn as if built.",
    "Effective Neural Architecture"));

  // s173c: a diagram that cannot be drawn is always a problem of the record, never only a note.
  // The one exception: a part the record itself states as not saved or bad, with its reason. That is a stated gap, not a
  // fault of the record, and the server trusts such a record.
  function refuseArch(msg, stated) {
    if (problems && stated !== true) problems.push(msg);
    sec.appendChild(head);
    sec.appendChild(o2PlainTech("div", "o2-callout",
      "The network diagram cannot be drawn from this record, so it is left out rather than guessed.",
      msg + " Optuna selected configuration is never drawn as built."));
    host.appendChild(sec);
  }

  if (topo.status !== "recorded" || !Array.isArray(topo.layers) || topo.layers.length < 2) {
    refuseArch("Effective Neural Architecture snapshot unavailable (" + o2FormatVal(topo.status) + "): " +
      (topo.reason ? String(topo.reason) : "checkpoint topology not recorded") + ".",
      topo.status !== "recorded" && O2_STATUSES.has(topo.status) && o2Is.text(topo.reason));
    return;
  }

  // Must carry verified checkpoint evidence — never invent or backfill "checkpoint_tensor_shapes",
  // and never draw Optuna-selected hyperparameters as built.
  if (typeof topo.evidence !== "string" || !O2_VALID_TOPO_EVIDENCE.has(topo.evidence)) {
    if (problems) problems.push("topology.evidence invalid or absent: " + o2FormatVal(topo.evidence));
    refuseArch("Effective Neural Architecture snapshot unavailable: topology.evidence is " +
      o2FormatVal(topo.evidence) + " (requires checkpoint_tensor_shapes).");
    return;
  }

  const effCfg = o2ReadStatusBlock(
    o2IsPlainObject(rec.configuration) ? rec.configuration.effective : undefined,
    "configuration.effective",
    problems
  );
  if (effCfg.status !== "recorded" || !o2IsPlainObject(effCfg.rawValue)) {
    refuseArch("Effective Neural Architecture snapshot unavailable: configuration.effective is " +
      effCfg.valueText + " (requires recorded effective metadata matching checkpoint).",
      effCfg.status !== "recorded" && !effCfg.malformed);
    return;
  }

  const savedLabel = o2SavedStateLabel(rec);
  const layers = topo.layers;
  const widths = new Array(layers.length);
  for (let i = 0; i < layers.length; i++) {
    const l = layers[i];
    if (!o2IsPlainObject(l)) {
      if (problems) problems.push("topology.layers[" + i + "] is null or not an object");
      refuseArch("Effective Neural Architecture snapshot unavailable: topology.layers[" + i + "] is malformed (null or not an object).");
      return;
    }
    if (typeof l.width !== "number" || !Number.isFinite(l.width) || !Number.isInteger(l.width) || l.width <= 0) {
      if (problems) problems.push("topology.layers[" + i + "] has non-physical/malformed width: " + o2FormatVal(l.width));
      refuseArch("Effective Neural Architecture snapshot unavailable: topology.layers[" + i + "] width is non-physical (" + o2FormatVal(l.width) + ").");
      return;
    }
    if (i > 0 && typeof l.in_width === "number" && l.in_width !== widths[i - 1]) {
      if (problems) problems.push("topology chain break at layer[" + i + "]: in_width=" + l.in_width + " != prev width=" + widths[i - 1]);
      refuseArch("Effective Neural Architecture snapshot unavailable: broken layer chain at layer " + i +
        " (in_width " + l.in_width + " != previous width " + widths[i - 1] + ").");
      return;
    }
    widths[i] = l.width;
  }

  // Cross-check topology widths against recorded configuration.effective when dimensions are stated.
  const eff = effCfg.rawValue;
  if (typeof eff.input_dim === "number" && eff.input_dim !== widths[0]) {
    refuseArch("Effective Neural Architecture refused: configuration.effective.input_dim (" +
      eff.input_dim + ") disagrees with checkpoint topology input width (" + widths[0] + ").");
    return;
  }
  if (Array.isArray(eff.hidden_layers) && JSON.stringify(eff.hidden_layers) !== JSON.stringify(widths.slice(1, -1))) {
    refuseArch("Effective Neural Architecture refused: configuration.effective.hidden_layers " +
      JSON.stringify(eff.hidden_layers) + " disagrees with checkpoint topology " + JSON.stringify(widths.slice(1, -1)) + ".");
    return;
  }
  if (typeof eff.output_dim === "number" && eff.output_dim !== widths[widths.length - 1]) {
    refuseArch("Effective Neural Architecture refused: configuration.effective.output_dim (" +
      eff.output_dim + ") disagrees with checkpoint topology output width (" + widths[widths.length - 1] + ").");
    return;
  }
  if (Array.isArray(eff.layers) && JSON.stringify(eff.layers) !== JSON.stringify(widths)) {
    refuseArch("Effective Neural Architecture refused: configuration.effective.layers disagrees with checkpoint topology.");
    return;
  }

  // Every layer is checked, whatever the number of layers drawn below.
  const seenTensorKeys = new Set();
  const dupTensorKeys = new Set();
  layers.forEach(l => {
    ["weights", "bias"].forEach(k => {
      const blk = l && l[k];
      if (o2IsPlainObject(blk) && blk.status === "recorded" && typeof blk.tensor_key === "string" && blk.tensor_key.trim()) {
        const tk = blk.tensor_key.trim();
        if (seenTensorKeys.has(tk)) dupTensorKeys.add(tk);
        else seenTensorKeys.add(tk);
      }
    });
  });
  if (problems) layers.forEach((l, i) => o2InspectorRows(l, i, problems, dupTensorKeys, savedLabel));

  // Bound browser DOM/SVG rendering for huge layer counts (O2-I).
  if (layers.length > O2_MAX_ARCH_LAYERS) {
    const previewWidths = widths.slice(0, 5).join(" -> ") + " -> ... (" + layers.length + " layers total) ... -> " + widths.slice(-5).join(" -> ");
    head.appendChild(o2PlainTech("div", "o2-arch-sub", "Layer sizes: " + previewWidths, "Evidence: " + topo.evidence + " — effective widths"));
    sec.appendChild(head);
    sec.appendChild(o2PlainTech("div", "o2-callout",
      "This network has too many layers to draw, so only the first and last few are listed below.",
      "Effective Neural Architecture schematic bounded at " + O2_MAX_ARCH_LAYERS + " layers (record reports " +
      layers.length + " layers; interactive SVG omitted to keep browser rendering bounded per O2-I)."));
    const sampleIndices = [];
    for (let i = 0; i < 5; i++) sampleIndices.push(i);
    for (let i = Math.max(5, layers.length - 5); i < layers.length; i++) sampleIndices.push(i);
    sec.appendChild(o2PlainTable(
      ["#", "layer", "size (units)", "weights incl. bias"],
      ["index", "layer", "width", "linear_params_incl_bias"],
      sampleIndices.map(i => [
        i,
        o2LayerLabel(layers[i].name, i, layers.length),
        layers[i].width,
        typeof layers[i].linear_params_incl_bias === "number" ? layers[i].linear_params_incl_bias : "not a number",
      ])
    ));
    host.appendChild(sec);
    return;
  }

  head.appendChild(o2PlainTech("div", "o2-arch-sub", "Layer sizes: " + widths.join(" \u2192 "),
    "Evidence: " + topo.evidence + " — effective widths: " + widths.join(" -> ")));
  sec.appendChild(head);

  const selCfg = o2ReadStatusBlock(o2IsPlainObject(rec.configuration) ? rec.configuration.selected : undefined);
  const selHidden = selCfg.rawValue && Array.isArray(selCfg.rawValue.hidden_layers) ? selCfg.rawValue.hidden_layers : null;
  const builtHidden = widths.slice(1, -1);
  if (selHidden && JSON.stringify(selHidden) !== JSON.stringify(builtHidden)) {
    sec.appendChild(o2PlainTech("div", "o2-callout",
      "The network that was built differs from the one the search planned. The diagram shows what was built.",
      "Optuna selected hidden_layers [" + selHidden.join(", ") + "] differs from checkpoint built [" +
      builtHidden.join(", ") + "]. Schematic draws the built topology only, never the Optuna choice."));
  }

  const grid = el("div", "o2-arch-grid");
  const left = el("div", "o2-arch-card");
  left.appendChild(el("h3", null, "Layer diagram"));
  left.appendChild(o2TechDetails("Snapshot / model topology"));
  left.appendChild(el("div", "o2-arch-sub", "Built: " + widths.join(" \u2192 ")));

  const svg = document.createElementNS(SVGNS, "svg");
  svg.setAttribute("class", "o2-arch-svg");
  svg.setAttribute("viewBox", "0 0 640 260");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", "Effective Neural Architecture schematic: " + widths.join(" to "));

  const btnBar = el("div", "o2-layer-buttons");
  const right = el("div", "o2-inspector-card");
  right.id = "o2-layer-inspector";

  let selectedIdx = layers.length > 2 ? 1 : 0;

  function drawArch() {
    svg.textContent = "";
    btnBar.textContent = "";
    right.textContent = "";

    const padX = 64, spanX = 640 - padX * 2;
    const xs = layers.map((_, i) => padX + (i / Math.max(1, layers.length - 1)) * spanX);
    const dotYs = layers.map(l => {
      const nDots = Math.max(1, Math.min(9, Number(l.width) || 1));
      const step = 18;
      const midY = 104;
      const topY = midY - ((nDots - 1) * step) / 2;
      return Array.from({length: nDots}, (_, k) => topY + k * step);
    });

    for (let i = 0; i < layers.length - 1; i++) {
      const active = i === selectedIdx || i + 1 === selectedIdx;
      dotYs[i].forEach(y1 => {
        dotYs[i + 1].forEach(y2 => {
          const ln = document.createElementNS(SVGNS, "line");
          ln.setAttribute("x1", xs[i]); ln.setAttribute("y1", y1);
          ln.setAttribute("x2", xs[i + 1]); ln.setAttribute("y2", y2);
          ln.style.stroke = active ? "var(--o2-arch-edge-active)" : "var(--o2-arch-edge)";
          ln.setAttribute("stroke-width", active ? "1.1" : "0.75");
          ln.setAttribute("stroke-opacity", active ? "0.7" : "0.45");
          svg.appendChild(ln);
        });
      });
    }

    layers.forEach((layer, i) => {
      const label = o2LayerLabel(layer.name, i, layers.length);
      const isSel = i === selectedIdx;
      const isOut = i === layers.length - 1;
      const grp = document.createElementNS(SVGNS, "g");
      grp.setAttribute("class", "o2-layer-group");
      grp.setAttribute("role", "button");
      grp.setAttribute("tabindex", "0");
      grp.setAttribute("aria-pressed", isSel ? "true" : "false");
      grp.setAttribute("aria-label", label + ": " + layer.width + " units");
      grp.dataset.layerIndex = String(i);
      grp.dataset.layerName = String(layer.name || label);

      const hit = document.createElementNS(SVGNS, "rect");
      hit.setAttribute("x", xs[i] - 28); hit.setAttribute("y", 10);
      hit.setAttribute("width", 56); hit.setAttribute("height", 240);
      hit.setAttribute("fill", "transparent");
      grp.appendChild(hit);

      dotYs[i].forEach(cy => {
        const c = document.createElementNS(SVGNS, "circle");
        c.setAttribute("cx", xs[i]); c.setAttribute("cy", cy);
        c.setAttribute("r", isSel ? "6" : "5.2");
        c.style.fill = isSel ? "var(--o2-arch-selected)" : (isOut ? "var(--o2-arch-output)" : "var(--o2-arch-node)");
        grp.appendChild(c);
      });

      const wTxt = document.createElementNS(SVGNS, "text");
      wTxt.setAttribute("x", xs[i]); wTxt.setAttribute("y", 220);
      wTxt.setAttribute("text-anchor", "middle");
      wTxt.setAttribute("font-size", "16");
      wTxt.setAttribute("font-weight", "bold");
      wTxt.style.fill = isSel ? "var(--o2-arch-selected)" : "var(--fg)";
      wTxt.textContent = String(layer.width);
      grp.appendChild(wTxt);

      const lTxt = document.createElementNS(SVGNS, "text");
      lTxt.setAttribute("x", xs[i]); lTxt.setAttribute("y", 240);
      lTxt.setAttribute("text-anchor", "middle");
      lTxt.setAttribute("font-size", "11");
      lTxt.style.fill = "var(--muted)";
      lTxt.textContent = label;
      grp.appendChild(lTxt);

      const choose = viaBtn => {
        selectedIdx = i;
        drawArch();
        const selEl = viaBtn
          ? btnBar.querySelector('[data-layer-index="' + i + '"]')
          : svg.querySelector('[data-layer-index="' + i + '"]');
        if (selEl && typeof selEl.focus === "function") selEl.focus();
      };
      grp.addEventListener("click", () => choose(false));
      grp.addEventListener("keydown", ev => {
        if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); choose(false); }
      });
      svg.appendChild(grp);

      const btn = el("button", "o2-layer-btn" + (isSel ? " is-selected" : ""), label + " (" + layer.width + ")");
      btn.type = "button";
      btn.dataset.layerIndex = String(i);
      btn.setAttribute("aria-pressed", isSel ? "true" : "false");
      btn.addEventListener("click", () => choose(true));
      btnBar.appendChild(btn);
    });

    const curLayer = layers[selectedIdx];
    const curLabel = o2LayerLabel(curLayer.name, selectedIdx, layers.length);
    const titleEl = el("h3", "o2-inspector-title", "Selected layer: " + curLabel);
    titleEl.id = "o2-inspector-title";
    right.appendChild(titleEl);
    right.appendChild(o2PlainTech("div", "note",
      "What the record holds about this layer. The weights are the ones in the finished model file; they do not show how the weights changed during training.",
      "Layer inspector; " + savedLabel));

    o2InspectorRows(curLayer, selectedIdx, null, dupTensorKeys, savedLabel).forEach(r => {
      const row = el("div", "o2-inspector-row");
      const lbl = el("div", "o2-inspector-label", r.label + " ");
      if (r.status) lbl.appendChild(o2StatusBadge(r.status));
      if (r.tensorStats) {
        lbl.appendChild(document.createTextNode(" "));
        lbl.appendChild(el("span", "o2-saved-state-tag", savedLabel));
        row.appendChild(lbl);
        const ts = r.tensorStats;
        row.appendChild(el("div", "o2-inspector-detail",
          "How " + ts.count.toLocaleString("en-US") + " numbers in this layer are spread out, from smallest to largest."));
        const metaParts = [];
        if (ts.tensorKey) metaParts.push("tensor: " + ts.tensorKey);
        metaParts.push("count: " + ts.count.toLocaleString("en-US"));
        metaParts.push(ts.counts.length + " equal bins; each counts from its lower edge up to, not including, its upper edge; the last one includes it");
        if (ts.degenerate) {
          row.appendChild(o2PlainTech("div", "note", "All numbers fall in one spot, so no chart is drawn.",
            "Zero-width bin range [" + o2FormatNum(ts.bins[0]) + "]; bar histogram omitted (never drawn empty)."));
        } else {
          const histWrap = el("div", "o2-hist-wrap");
          histWrap.appendChild(o2WeightHistogramSvg(ts, 280, 84, savedLabel));
          row.appendChild(histWrap);
        }
        if (ts.min === ts.max) {
          row.appendChild(o2PlainTech("div", "o2-inspector-detail o2-bins-note",
            "All " + ts.count.toLocaleString("en-US") + " numbers here equal " + o2FormatNum(ts.min) +
              ", so the chart is widened to show them.",
            "constant tensor (min = max); bin range [" + o2FormatNum(ts.bins[0]) + ", " +
            o2FormatNum(ts.bins[ts.bins.length - 1]) + "]"));
        }
        if (ts.binsNote) metaParts.push("bins_note: " + ts.binsNote);
        const statsGrid = el("div", "o2-weight-stats");
        [
          ["average", o2FormatNum(ts.mean), "mean"],
          ["spread", o2FormatNum(ts.std), "std"],
          ["smallest", o2FormatNum(ts.min), "min"],
          ["largest", o2FormatNum(ts.max), "max"],
          ["overall size", o2FormatNum(ts.l2Norm), "l2_norm"],
        ].forEach(([k, v, techName]) => {
          const chip = el("div", "o2-stat-chip");
          chip.setAttribute("title", "technical name: " + techName);
          chip.appendChild(el("span", "o2-stat-label", k));
          chip.appendChild(el("span", "o2-stat-val o2-mono", v));
          statsGrid.appendChild(chip);
        });
        row.appendChild(statsGrid);
        row.appendChild(o2TechDetails(metaParts.join(" | ") +
          " | average = mean, spread = std, smallest = min, largest = max, overall size = l2_norm" +
          (r.detail ? " | " + r.detail : "")));
      } else {
        row.appendChild(lbl);
        // Plain words first; the technical value and its detail stay in the row's one toggle.
        const tech = [r.tech === undefined ? r.value : r.tech, r.detail].filter(Boolean).join(" — ");
        if (Array.isArray(r.parts)) {
          const valEl = el("div", "o2-inspector-val");
          r.parts.forEach(pt => {
            valEl.appendChild(document.createTextNode(pt.plain + " "));
            valEl.appendChild(o2StatusBadge(pt.status));
            valEl.appendChild(document.createTextNode(" "));
          });
          row.appendChild(valEl);
          row.appendChild(o2TechDetails(tech));
        } else if (r.status === "recorded") {
          row.appendChild(el("div", "o2-inspector-val", r.plain || r.value));
          if (tech) row.appendChild(o2TechDetails(tech));
        } else {
          row.appendChild(o2PlainStatus(r.status, tech, "o2-inspector-val"));
        }
      }
      right.appendChild(row);
    });
  }

  drawArch();
  left.appendChild(svg);
  left.appendChild(btnBar);
  left.appendChild(o2PlainTech("div", "note", "The dots and lines are a drawing of the layers, not measured values.",
    "Nodes and edges are schematic, not individual measured weights."));
  left.appendChild(o2PlainTech("div", "note", "The highlighted layer is the one you picked; the colour says nothing about how well it works.",
    "Layer selection highlight indicates the selected UI element, not neuron health."));
  grid.appendChild(left);
  grid.appendChild(right);
  sec.appendChild(grid);
  host.appendChild(sec);
}

const O2_PLAIN_POINTS = {
  dup: "Some steps were saved more than once with different numbers; those steps are not drawn.",
  bad: "Some saved points are broken or were never saved; they are not drawn.",
};

function o2MeasurementSvg(m, w, h, mark) {      // mark: a step that gets a dashed line, where the chart reaches it
  const box = el("div");
  const pts = Array.isArray(m.points) ? m.points : [];
  const stepCounts = new Map();
  const invalidPts = [];
  const dupSteps = new Set();

  for (let i = 0; i < pts.length; i++) {
    const p = pts[i];
    if (!o2IsPlainObject(p)) {
      invalidPts.push({step: "item #" + i, status: "malformed", reason: "point is null or not an object"});
      continue;
    }
    if (typeof p.step === "number" && Number.isFinite(p.step)) {
      stepCounts.set(p.step, (stepCounts.get(p.step) || 0) + 1);
    }
  }
  stepCounts.forEach((cnt, st) => { if (cnt > 1) dupSteps.add(st); });

  const uniqueValid = [];
  const dupPts = [];
  let wasOutOfOrder = false;
  let lastRawStep = -Infinity;

  for (let i = 0; i < pts.length; i++) {
    const p = pts[i];
    if (!o2IsPlainObject(p)) continue;
    const validNums = p.valid === true &&
      typeof p.value === "number" && Number.isFinite(p.value) &&
      typeof p.step === "number" && Number.isFinite(p.step);
    if (!validNums) {
      invalidPts.push(p);
      continue;
    }
    if (dupSteps.has(p.step)) {
      dupPts.push(p);
      continue;
    }
    if (p.step <= lastRawStep) wasOutOfOrder = true;
    lastRawStep = p.step;
    uniqueValid.push(p);
  }

  if (!uniqueValid.length) {
    box.appendChild(o2PlainTech("div", "note", "There are no usable saved points to draw.",
      "No valid unique numeric points recorded for chart."));
    if (dupPts.length) {
      box.appendChild(o2PlainTech("div", "note", O2_PLAIN_POINTS.dup, "Duplicate steps excluded (not merged): " +
        Array.from(dupSteps).sort((a, b) => a - b).join(", ")));
    }
    if (invalidPts.length) {
      box.appendChild(o2PlainTech("div", "note", O2_PLAIN_POINTS.bad, "Excluded/invalid points: " +
        invalidPts.slice(0, 50).map(p => "step " + o2FormatVal(p.step) + " (" + o2FormatVal(p.status) + ": " + o2FormatVal(p.reason) + ")").join("; ")));
    }
    return box;
  }

  if (wasOutOfOrder) {
    uniqueValid.sort((a, b) => a.step - b.step);
  }

  const badStepSet = new Set();
  invalidPts.forEach(p => { if (typeof p.step === "number" && Number.isFinite(p.step)) badStepSet.add(p.step); });
  dupSteps.forEach(st => badStepSet.add(st));
  const sortedBadSteps = Array.from(badStepSet).sort((a, b) => a - b);

  const steps = uniqueValid.map(p => p.step);
  const vals = uniqueValid.map(p => p.value);
  const [loStep, hiStep] = o2MinMax(steps);
  const [loVal, hiVal] = o2MinMax(vals);
  const stepSpan = Math.max(1, hiStep - loStep);
  const valSpan = (hiVal - loVal) || 1;
  const baseStride = 1;                    // a missing step is a gap

  const xOf = st => 14 + ((st - loStep) / stepSpan) * (w - 28);
  const yOf = v => h - 14 - ((v - loVal) / valSpan) * (h - 28);

  const svg = document.createElementNS(SVGNS, "svg");
  svg.setAttribute("width", w);
  svg.setAttribute("height", h);

  if (typeof mark === "number" && mark >= loStep && mark <= hiStep) {
    const line = document.createElementNS(SVGNS, "line");
    [["x1", xOf(mark).toFixed(1)], ["x2", xOf(mark).toFixed(1)], ["y1", 2], ["y2", h - 2], ["stroke-dasharray", "4 3"]].forEach(([k, v]) => line.setAttribute(k, v));
    line.style.stroke = "var(--series-2)";
    svg.appendChild(line);
  }

  const segments = [];
  let cur = [];
  let prevStep = null;
  const gaps = [];
  let badIdx = 0;

  for (let i = 0; i < uniqueValid.length; i++) {
    const p = uniqueValid[i];
    if (prevStep !== null) {
      while (badIdx < sortedBadSteps.length && sortedBadSteps[badIdx] <= prevStep) badIdx++;
      const hasBadBetween = badIdx < sortedBadSteps.length && sortedBadSteps[badIdx] < p.step;
      const stepDelta = p.step - prevStep;
      if (stepDelta > baseStride || hasBadBetween) {
        gaps.push("steps " + prevStep + ".." + p.step + " unrecorded");
        if (cur.length) { segments.push(cur); cur = []; }
      }
    }
    cur.push([xOf(p.step), yOf(p.value)]);
    prevStep = p.step;
  }
  if (cur.length) segments.push(cur);

  segments.forEach(seg => {
    if (seg.length >= 2) {
      const pl = document.createElementNS(SVGNS, "polyline");
      pl.setAttribute("points", seg.map(q => q[0].toFixed(1) + "," + q[1].toFixed(1)).join(" "));
      pl.setAttribute("fill", "none");
      pl.style.stroke = "var(--series-1)";
      pl.setAttribute("stroke-width", "1.6");
      svg.appendChild(pl);
    }
  });

  if (uniqueValid.length <= O2_MAX_POINT_CIRCLES) {
    uniqueValid.forEach(p => {
      const c = document.createElementNS(SVGNS, "circle");
      c.setAttribute("cx", xOf(p.step).toFixed(1));
      c.setAttribute("cy", yOf(p.value).toFixed(1));
      c.setAttribute("r", "2.6");
      c.style.fill = "var(--series-1)";
      svg.appendChild(c);
    });
  } else {
    segments.forEach(seg => {
      if (seg.length === 1) {
        const c = document.createElementNS(SVGNS, "circle");
        c.setAttribute("cx", seg[0][0].toFixed(1));
        c.setAttribute("cy", seg[0][1].toFixed(1));
        c.setAttribute("r", "2.6");
        c.style.fill = "var(--series-1)";
        svg.appendChild(c);
      }
    });
  }

  box.appendChild(svg);
  box.appendChild(o2PlainTech("div", "note",
    "From step " + loStep + " to step " + hiStep + "; lowest " + loVal.toPrecision(5) + ", highest " + hiVal.toPrecision(5) + ".",
    "steps " + loStep + ".." + hiStep + " (" + o2FormatVal(uniqueValid[0].step_kind) + "); range " +
    loVal.toPrecision(5) + " - " + hiVal.toPrecision(5) + " (gaps left unplotted)"));
  if (uniqueValid.length > O2_MAX_POINT_CIRCLES) {
    box.appendChild(o2PlainTech("div", "note", mark !== undefined && segments.some(q => q.length === 1) ?
      "There are many points: neighbours are drawn as a line, a point without a neighbour as a dot." : "There are many points, so only the line is drawn.",
      "Point markers omitted above " + O2_MAX_POINT_CIRCLES + " points (" + uniqueValid.length + " plotted on polyline, bounded per O2-I)."));
  }
  if (wasOutOfOrder) {
    box.appendChild(o2PlainTech("div", "note", "The points were saved out of order; they are drawn in step order.", "Point order note: input points were out of step order and sorted by step before gap detection."));
  }
  if (dupSteps.size) {
    box.appendChild(o2PlainTech("div", "note", O2_PLAIN_POINTS.dup, "Duplicate steps excluded (not merged): " +
      Array.from(dupSteps).sort((a, b) => a - b).slice(0, 50).join(", ")));
  }
  if (gaps.length) {
    box.appendChild(o2PlainTech("div", "note", "Some steps have no saved number; the line is left open there.", "Gaps (not interpolated): " + gaps.slice(0, 50).join("; ")));
  }
  if (invalidPts.length) {
    box.appendChild(o2PlainTech("div", "note", O2_PLAIN_POINTS.bad, "Excluded invalid/unrecorded points: " +
      invalidPts.slice(0, 50).map(p => "step " + o2FormatVal(p.step) + " (" + o2FormatVal(p.status) + ": " + o2FormatVal(p.reason) + ")").join("; ")));
  }
  return box;
}

// Which fit the numbers come from, in fixed words: the record's own fit, or a search trial or data fold beside it.
function o2WhoseNumbers(rec, sid) {
  const val = b => o2IsPlainObject(b) && b.status === "recorded" ? b.value : null;
  const src = o2IsPlainObject(rec.source_identity) ? rec.source_identity : {};
  const trial = val(sid.trial);
  const fold = val(sid.fold);
  // Can the record be compared with these numbers at all? Not when it never says which fit, or which trial, it is.
  const stated = b => o2IsPlainObject(b) && (b.status === "recorded" || b.status === "not_applicable");
  const unknown = !stated(src.fit) || (val(src.fit) === sid.phase && !stated(src.trial));
  const own = !unknown && val(src.fit) === sid.phase && val(src.trial) === trial;
  if (own && sid.phase !== "cv_fold") return "These numbers belong to this record's own run.";
  const name = sid.phase === "final_fit" ? "the final training"
    : [trial !== null ? "search trial " + (o2Is.count(trial) ? trial : "?") : "",
      fold !== null ? "data fold " + (o2Is.count(fold) ? fold : "?") : ""].filter(Boolean).join(", ") || "a part of the search";
  if (unknown) return "These numbers come from " + name + " of this experiment. The record does not say which fit it describes.";
  return "These numbers come from " + name + " of the same experiment, " +
    (own ? "one part of this record's run." : "not from the fit this record describes.");
}

function o2RenderMeasurements(host, rec, problems) {
  const sec = el("div", "o2-section");
  sec.id = "o2-measurements";
  sec.appendChild(el("h3", null, "Numbers recorded during training"));
  sec.appendChild(o2PlainTech("div", "o2-plain-block",
    "Numbers recorded while the model trained, each with what it covers and which run it belongs to. Gaps are shown as gaps, never filled in.",
    "Measurements with scope and series identity"));
  const ms = Array.isArray(rec.measurements) ? rec.measurements : [];
  if (!ms.length) {
    sec.appendChild(o2PlainTech("div", "note", "This record holds no numbers from training.", "No measurements present in record."));
    host.appendChild(sec);
    return;
  }
  const grid = el("div", "o2-series-grid");
  const limit = Math.min(ms.length, O2_MAX_TABLE_ROWS);
  for (let idx = 0; idx < limit; idx++) {
    const m = ms[idx];
    const card = el("div", "o2-series-card");
    if (!o2IsPlainObject(m)) {
      if (problems) problems.push("measurements[" + idx + "] is null or not an object");
      card.appendChild(el("strong", null, "Measurement #" + idx + " "));
      card.appendChild(o2StatusBadge("malformed"));
      card.appendChild(o2PlainStatus("malformed", "malformed measurement entry (null or not an object); failed locally"));
      grid.appendChild(card);
      continue;
    }
    try {
      const hdr = el("div", "o2-stage-head");
      hdr.appendChild(el("strong", null, o2Own(O2_MEASUREMENT_LABELS, m.name) || O2_UNKNOWN_MEASUREMENT));
      hdr.appendChild(o2StatusBadge(m.status));
      card.appendChild(hdr);
      card.appendChild(o2TechDetails("name: " + o2FormatVal(m.name) +
        ("layer" in m ? " | layer: " + o2FormatVal(m.layer) : "") + " | unit: " + o2FormatVal(m.unit) + " | covers: " + o2FormatVal(m.scope)));

      const at = "measurements[" + idx + "]";
      const sid = o2IsPlainObject(m.series_identity) ? m.series_identity : null;
      if (!sid) {
        if (problems) problems.push(at + " missing series_identity");
        card.appendChild(o2PlainTech("div", "o2-series-meta",
          "The record does not say which run these numbers belong to.", "Series identity: malformed (absent)"));
      } else {
        const cpInfo = o2ReadStatusBlock(sid.checkpoint_state, at + ".series_identity.checkpoint_state", problems);
        const trialInfo = o2ReadStatusBlock(sid.trial, at + ".series_identity.trial", problems);
        const foldInfo = o2ReadStatusBlock(sid.fold, at + ".series_identity.fold", problems);
        const sidTech = "Series identity: phase=" + o2FormatVal(sid.phase) +
          " | fit_id=" + o2FormatVal(sid.fit_id) +
          " | checkpoint_state=" + cpInfo.valueText +
          " | trial=" + trialInfo.valueText +
          " | fold=" + foldInfo.valueText;
        const ownRun = o2Is.text(sid.fit_id) && sid.fit_id.startsWith(rec.experiment_id + "/" + rec.family + "/");
        const whole = ownRun && O2_PHASES.includes(sid.phase) && !cpInfo.malformed && !trialInfo.malformed && !foldInfo.malformed;
        if (!whole && problems) problems.push(at + (ownRun ? " series_identity is incomplete or malformed" : " fit_id mismatch: " + o2FormatVal(sid.fit_id)));
        card.appendChild(o2PlainTech("div", "o2-series-meta", whole
          ? o2WhoseNumbers(rec, sid)
          : "The record does not clearly say which run and stage these numbers belong to.", sidTech));
        if (!ownRun) {
          card.appendChild(o2PlainTech("div", "o2-callout",
            "These numbers are labelled as coming from a different run than this record, so do not rely on them.",
            "Series identity warning: fit_id '" + o2FormatVal(sid.fit_id) + "' does not match record '" +
            rec.experiment_id + "/" + rec.family + "/'."));
        }
      }

      if (m.status === "recorded") {
        const hasValue = m.value !== undefined && m.value !== null;
        if (!Array.isArray(m.points)) {
          if (problems) problems.push(at + " missing points array");
          card.appendChild(o2PlainStatus("malformed", "malformed: points array absent on recorded measurement"));
        } else if (m.points.length || !hasValue) {
          card.appendChild(o2MeasurementSvg(m, 340, 100));
        }
        if (hasValue) {
          const shown = o2FormatVal(m.value);
          const tech = shown.slice(0, 4000) + (shown.length > 4000 ? " ... (" + shown.length + " characters in total)" : "");
          if (o2ShowsAsValue(m.value) && !Array.isArray(m.value)) {
            card.appendChild(el("div", "o2-inspector-val", "Value: " + shown));
          } else {
            card.appendChild(o2PlainTech("div", "note", m.kind === "label"
              ? (o2SeverityWords(m.value) ||
                "The health check's answer is listed under technical details.")
              : "This is a table of values; it is listed under technical details.", tech));
          }
        }
        if (o2Is.text(m.source)) card.appendChild(o2TechDetails("source: " + m.source));
      } else if (O2_STATUSES.has(m.status)) {
        const hasReason = o2Is.text(m.reason);
        if (!hasReason && problems) problems.push(at + ": malformed: missing reason");
        card.appendChild(o2PlainStatus(hasReason ? m.status : "malformed",
          m.status + ": " + (hasReason ? m.reason : "malformed: missing reason")));
      } else {
        if (problems) problems.push(at + ": malformed measurement status: " + o2FormatVal(m.status));
        card.appendChild(o2PlainStatus("malformed", "malformed measurement status: " + o2FormatVal(m.status)));
      }
      if (m.caution !== undefined) {
        card.appendChild(o2PlainTech("div", "note", o2CautionWords(m),
          "caution: " + o2FormatVal(m.caution)));
      }
      const facts = ["definition", "by_class"].filter(k => m[k] !== undefined).map(k => k + ": " + o2FormatVal(m[k]));
      if (m.recorded_value !== undefined) facts.push("value in the file, not used (recorded_value): " + o2FormatVal(m.recorded_value));
      if (facts.length) card.appendChild(o2TechDetails(facts.join(" | ")));
    } catch (err) {
      if (problems) problems.push("measurement #" + idx + ": unreadable (" + String(err) + ")");
      card.appendChild(o2PlainStatus("malformed", "measurement #" + idx + ": unreadable (" + String(err) + ")"));
    }
    grid.appendChild(card);
  }
  sec.appendChild(grid);
  if (ms.length > O2_MAX_TABLE_ROWS) {
    sec.appendChild(el("div", "note", "Showing first " + O2_MAX_TABLE_ROWS + " of " + ms.length + " measurements."));
  }
  host.appendChild(sec);
}

function o2RenderMissing(host, rec, problems) {
  const sec = el("div", "o2-section");
  sec.id = "o2-missing";
  sec.appendChild(el("h3", null, "What this record does not hold"));
  sec.appendChild(o2PlainTech("div", "o2-plain-block",
    "Things this record does not hold, and why: never saved, does not apply to this model, or saved with a bad value.",
    "Missing, inapplicable, and invalid items (in words)"));
  const unread = Array.isArray(rec.available_not_ingested) ? rec.available_not_ingested.filter(o2IsPlainObject) : [];
  if (unread.length) {
    sec.appendChild(o2PlainTech("div", "note", "The experiment's folder holds " + (unread.length === 1 ? "one more thing"
      : unread.length + " more things") + " that was not read into this record. See technical details.",
    "available_not_ingested: " + unread.map(u => o2FormatVal(u.name) + " at " + o2FormatVal(u.path) + " (" +
      o2FormatVal(u.reason) + ")").join("; ")));
  }
  const items = Array.isArray(rec.missing) ? rec.missing : [];
  if (!items.length) {
    sec.appendChild(o2PlainTech("div", "note", "Nothing is listed as missing.", "No missing items listed."));
    host.appendChild(sec);
    return;
  }
  const tbl = el("table", "o2-missing-table");
  const hr = el("tr");
  const missPlain = ["what", "state", "why", "where to look"];
  const missTech = ["item", "status", "reason", "reference"];
  missPlain.forEach((h, i) => {
    const th = el("th", null, h);
    th.setAttribute("title", "column: " + missTech[i]);
    hr.appendChild(th);
  });
  tbl.appendChild(hr);
  const limit = Math.min(items.length, O2_MAX_TABLE_ROWS);
  for (let idx = 0; idx < limit; idx++) {
    const it = items[idx];
    const tr = el("tr");
    if (!o2IsPlainObject(it)) {
      if (problems) problems.push("missing[" + idx + "] is null or not an object");
      tr.appendChild(el("td", null, "entry #" + idx));
      const stTd = el("td");
      stTd.appendChild(o2StatusBadge("malformed"));
      tr.appendChild(stTd);
      const badTd = el("td");
      badTd.appendChild(o2PlainStatus("malformed", "malformed missing entry (null or not an object)"));
      tr.appendChild(badTd);
      tr.appendChild(el("td", null, "-"));
      tbl.appendChild(tr);
      continue;
    }
    const whole = o2Is.text(it.name) && o2Is.text(it.reason) && O2_STATUSES.has(it.status) && it.status !== "recorded";
    if (!whole && problems) problems.push("missing[" + idx + "] needs a name, a known status and a reason");
    tr.appendChild(el("td", null, o2Own(O2_PLAIN_MISSING, it.name) || "another item (#" + (idx + 1) + ")"));
    const stTd = el("td");
    stTd.appendChild(o2StatusBadge(it.status === "recorded" ? "malformed" : it.status));
    tr.appendChild(stTd);
    if (whole) {
      const whyTd = el("td");
      whyTd.appendChild(o2PlainStatus(it.status, "item: " + it.name + " | reason: " + it.reason));
      tr.appendChild(whyTd);
    } else {
      const badTd = el("td");
      badTd.appendChild(o2PlainStatus("malformed", "missing[" + idx + "]: name " + o2FormatVal(it.name) + ", status " +
        o2FormatVal(it.status) + ", reason " + o2FormatVal(it.reason)));
      tr.appendChild(badTd);
    }
    const refTd = el("td");
    if (o2Is.text(it.reference)) refTd.appendChild(o2PlainTech("div", "note", "See technical details.", it.reference));
    else refTd.textContent = "not stated";
    tr.appendChild(refTd);
    tbl.appendChild(tr);
  }
  sec.appendChild(tbl);
  sec.appendChild(o2TechDetails("column names: " + missPlain.map((p, i) => p + " = " + missTech[i]).join("; ")));
  if (items.length > O2_MAX_TABLE_ROWS) {
    sec.appendChild(el("div", "note", "Showing first " + O2_MAX_TABLE_ROWS + " of " + items.length + " missing items."));
  }
  host.appendChild(sec);
}

function o2SectionPart(host, secId, label, problems, fn) {
  try {
    fn();
  } catch (e) {
    if (problems) problems.push(label + ": unreadable (" + String(e && e.message ? e.message : e) + ")");
    const sec = el("div", "o2-section");
    sec.id = secId;
    sec.appendChild(el("h3", null, label));
    sec.appendChild(o2PlainTech("div", o2Tone(null),
      "This part of the record could not be read, so it is not shown.",
      label + ": unreadable (" + String(e && e.message ? e.message : e) + ")"));
    host.appendChild(sec);
  }
}

function o2RenderSections(host, rec, trust, problems) {
  const part = (id, label, fn) => o2SectionPart(host, id, label, problems, fn);
  part("o2-identity", "Identity and timing", () => o2RenderIdentity(host, rec, trust, problems));
  part("o2-provenance", "Provenance line", () => o2RenderProvenance(host, rec, trust, problems));
  part("o2-config-stages", "Configuration stages", () => o2RenderConfigStages(host, rec, problems));
  part("o2-effective-architecture", "Effective Neural Architecture", () => o2RenderArchitectureSnapshot(host, rec, problems));
  part("o2-measurements", "Measurements", () => o2RenderMeasurements(host, rec, problems));
  part("o2-missing", "Missing items", () => o2RenderMissing(host, rec, problems));
}

// Everything the page says about one record reply, read from its trust decision and nothing else.
// HTTP status is part of the reply form: only a 200 can carry a record.
function o2RecordView(trust, httpStatus) {
  const httpOk = httpStatus === 200;
  const tech = trust.reasons.join("; ");
  if (httpStatus === 403) {
    return {shown: false, left: "excluded", stateText: "excluded (HTTP 403)", clsText: "EXCLUDED", plainKey: "excluded_403", tech};
  }
  if (!httpOk) {
    return {shown: false, left: "not_loaded", stateText: "unavailable (HTTP " + httpStatus + ")", clsText: "O2 unavailable",
      plainKey: "unavailable", tech};
  }
  if (trust.show === true) {
    const notes = [];
    if (trust.problems.length) notes.push("schema warnings");
    const cls = trust.clsCheck.cls;
    const why = notes.length ? " (" + notes.join(", ") + ")" : "";
    return {shown: true, left: "", clsText: cls === "historical" ? "HISTORICAL" : "SYNTHETIC SAMPLE", clsKind: cls, tech,
      stateText: trust.trusted === true ? "verified" : (cls === "synthetic" ? "sample data, not trusted" : "not trusted") + why,
      plainKey: trust.trusted === true ? "verified" : (cls === "synthetic" && !why ? "sample" : "shown_with_warnings")};
  }
  if (trust.outcome === "not_loaded") {
    const unreadable = trust.states.some(x => /unreadable/i.test(x));
    return {shown: false, left: "not_loaded", stateText: trust.states.join(", "),
      clsText: unreadable ? "O2 unreadable" : "O2 unavailable", plainKey: unreadable ? "unreadable" : "unavailable",
      tech: "O2 record " + trust.states.join(", ") + (trust.error ? ": " + trust.error : "")};
  }
  if (trust.outcome === "refused") {
    return {shown: false, left: "excluded", stateText: "refused", clsText: "REFUSED", plainKey: "refused", tech};
  }
  return {shown: false, left: "excluded", stateText: "excluded", clsText: "EXCLUDED", plainKey: "excluded", tech};
}

function o2RenderRecordDetail(detailHost, trust, view) {
  detailHost.textContent = "";
  detailHost.className = trust.trusted === true ? "o2-detail-trusted" : "";
  if (!view.shown) {
    if (view.plainKey === "excluded") {
      detailHost.appendChild(o2PlainTech("div", "o2-banner o2-banner-excluded",
        "This record is left out and its contents are not shown. Why: " + o2PlainFailedChecks(trust.failedChecks) + ".",
        "EXCLUDED RECORD — refused, so it is not shown (" + trust.failedChecks.join(", ") + "): " + view.tech));
    } else if (view.plainKey === "refused") {
      detailHost.appendChild(o2PlainTech("div", "o2-banner o2-banner-excluded", O2_PLAIN_STATE.refused, view.tech));
    } else {
      detailHost.appendChild(o2PlainTech("div", "o2-callout " + o2Tone(trust), O2_PLAIN_STATE[view.plainKey], view.tech));
    }
    return;
  }
  const clsCheck = trust.clsCheck;
  detailHost.appendChild(o2PlainTech("div", "o2-banner " + clsCheck.bannerCls, clsCheck.plain, clsCheck.bannerText));
  if (trust.problems.length) {
    const n = trust.problems.length;
    const host = el("div");
    host.id = "o2-schema-warnings";
    host.appendChild(o2PlainTech("div", "o2-callout",
      "Parts of this record are missing or badly formed (" + n + " problem(s)). Do not rely on those parts.",
      "RECORD SCHEMA WARNINGS (fields that are absent, null, unknown or outside the contract; nothing is filled in for them): " +
      trust.problems.slice(0, 20).join("; ") + (n > 20 ? "; ... (" + n + " total)" : "")));
    detailHost.appendChild(host);
  }
  o2RenderSections(detailHost, trust.rec, trust, null);
}

// The section head, the page banner and their plain sentences. `trust` is an o2Trust result or null;
// without trust.trusted === true the state cannot be green and cannot use the "checks out" sentence.
function o2SyncHostChrome(trust, stateText, clsText, clsKind, plainKey) {
  const trusted = Boolean(trust && trust.trusted === true);
  const key = trusted ? "verified" : (plainKey === "verified" ? "unavailable" : plainKey);
  const secState = document.getElementById("o2-section-state");
  if (secState) {
    secState.textContent = stateText;
    secState.className = o2Tone(trust);
  }
  const secPlain = document.getElementById("o2-section-plain");
  if (secPlain) {
    secPlain.textContent = O2_PLAIN_STATE[key] || O2_PLAIN_STATE.unavailable;
    secPlain.setAttribute("data-o2-plain-key", key);
  }
  const secTech = document.getElementById("o2-section-tech");
  if (secTech) {
    secTech.textContent = "";
    secTech.appendChild(el("summary", null, O2_TECH_SUMMARY));
    secTech.appendChild(el("div", "o2-tech-body",
      "O2 section state: " + stateText + "; record class: " + clsText + "; endpoints /api/o2/index and /api/o2/record/<experiment>/<family>; contract " + O2_SCHEMA_VERSION));
  }
  const secCls = document.getElementById("o2-section-class");
  if (secCls) {
    secCls.textContent = clsText;
    secCls.className = "o2-host-class" + (clsKind ? " o2-host-" + clsKind : "");
  }
  // The page banner follows every state, on both pages, so it never describes a record that is not there.
  const banner = document.getElementById("page-banner");
  if (!banner) return;
  const shown = clsKind === "historical" || clsKind === "synthetic";
  const bannerKey = shown ? clsKind + (key === "shown_with_warnings" ? "_warn" : "")
    : (key.startsWith("index_") ? "index" : (Object.prototype.hasOwnProperty.call(O2_PLAIN_BANNER, key) ? key : "excluded"));
  const [plain, tech] = O2_PLAIN_BANNER[bannerKey];
  const onConsole = Boolean(document.getElementById("q1"));
  banner.textContent = "";
  banner.setAttribute("data-o2-banner-key", bannerKey);
  banner.appendChild(el("span", "o2-plain", (onConsole ? "The cards marked SYNTHETIC use made-up test data. " : "") + plain +
    " This page only displays; it changes nothing. "));
  banner.appendChild(o2TechDetails((onConsole
    ? "O1 cards marked SYNTHETIC show invented fixture data. The separate O2 Observation section below "
    : "CD-21 route: the O2 Observation section below ") + tech + ". Read-only; this page issues no instructions."));
}

async function initO2() {
  const root = document.getElementById("o2-q2-root");
  if (!root) return;
  o2SyncHostChrome(null, "loading", "O2", "", "loading");
  let resp, text;
  try {
    resp = await fetch("/api/o2/index", {cache: "no-store"});
    if (resp.status !== 200) {
      o2SyncHostChrome(null, "not active (HTTP " + resp.status + ")", "O2 inactive", "", "not_active");
      root.appendChild(o2PlainTech("div", "note", O2_PLAIN_STATE.not_active,
        "O2 historical / sample records: endpoint /api/o2/index not active on this server (status " + resp.status + ")."));
      return;
    }
    text = await resp.text();
  } catch (e) {
    o2SyncHostChrome(null, "unavailable", "O2 unavailable", "", "index_unreadable");
    root.appendChild(o2PlainTech("div", "note", O2_PLAIN_STATE.index_unreadable, "O2 historical / sample records: endpoint unavailable."));
    return;
  }

  let catalog;
  try { catalog = JSON.parse(text); } catch (e) { catalog = null; }
  if (!o2IsPlainObject(catalog)) {
    o2SyncHostChrome(null, "unreadable", "O2 unreadable", "excluded", "index_unreadable");
    root.appendChild(o2PlainTech("div", o2Tone(null), O2_PLAIN_STATE.index_unreadable, "O2 index: unreadable"));
    return;
  }

  // Every listed record is decided by o2Trust. Only an item whose own decision says it may be shown is
  // offered; everything else on the list goes to the left-out table.
  const indexTrust = o2Trust("index", catalog);
  const offered = [];
  const itemTrusts = [];
  const excluded = [];
  const o2Key = (it) => o2IsPlainObject(it) && typeof it.experiment_id === "string" && typeof it.family === "string"
    ? JSON.stringify([it.experiment_id, it.family]) : null;
  // s170c (s168c finding 3): exclusion dominates. A key named in catalog.excluded, or failing
  // anywhere in catalog.records, is never offered, and a key listed twice is offered once.
  const excludedKeys = new Set();
  const listOut = (item, failedChecks, reason) => {
    const k = o2Key(item);
    if (k && excluded.some(e => o2Key(e) === k)) return;  // already listed as left out
    excluded.push(o2IsPlainObject(item) ? Object.assign({}, item, {failed_checks: failedChecks, reason}) : item);
  };
  (Array.isArray(catalog.excluded) ? catalog.excluded : []).forEach((item) => {
    excluded.push(item);
    const k = o2Key(item);
    if (k) excludedKeys.add(k);
  });
  const listed = Array.isArray(catalog.records) ? catalog.records : [];
  const decisions = listed.map(item => o2Trust("item", item, {index: indexTrust}));
  // Failing entries first, so their own checks and reasons are the ones the left-out table shows.
  listed.forEach((item, idx) => {
    if (decisions[idx].show === true) return;
    const k = o2Key(item);
    listOut(item, decisions[idx].failedChecks, decisions[idx].reasons.join("; "));
    if (k) excludedKeys.add(k);
  });
  const admitted = new Set();
  listed.forEach((item, idx) => {
    if (decisions[idx].show !== true) return;
    const k = o2Key(item);
    if (excludedKeys.has(k)) {
      listOut(item, ["listed_as_excluded"], "the index lists this record both as a record and as left out");
    } else if (!admitted.has(k)) {
      admitted.add(k);
      offered.push(item);
      itemTrusts.push(decisions[idx]);
    }
  });

  root.appendChild(el("h3", null, "Training records"));
  root.appendChild(o2PlainTech("div", "o2-plain-block",
    "Each record describes one finished model-training run, or is a made-up sample and says so. A record is shown only after it is checked against the files it came from; records that fail are listed separately at the bottom.",
    "Quadrant 2 — O2 observation records (contract " + O2_SCHEMA_VERSION + ")"));
  root.appendChild(o2Glossary());

  const indexStates = Array.isArray(catalog.states) ? catalog.states.map(x => o2FormatVal(x)).join(", ") : o2FormatVal(catalog.states);
  const indexTech = "Index states: " + indexStates + (catalog.error ? " — " + o2FormatVal(catalog.error) : "") +
    "; " + indexTrust.reasons.join("; ");
  if (indexTrust.trusted !== true) {
    root.appendChild(o2PlainTech("div", "o2-callout", O2_PLAIN_STATE.index_problem, indexTech));
  }

  const toolbar = el("div", "o2-toolbar");
  // s170c (s168c finding 4): the label makes no trust claim; each option says its own state.
  const lbl = el("label", null, "Choose a record:");
  lbl.htmlFor = "o2-record-select";
  toolbar.appendChild(lbl);

  const sel = el("select");
  const opts = [];
  const nameOf = (it) => it.experiment_id + " / " + it.family;
  // The words in front of a record's name in the list. Only a decision that fails adds words; no
  // option ever claims that its record is in order.
  function setOption(idx, prefix, off) {
    const opt = opts[idx];
    const it = offered[idx];
    opt.textContent = (prefix ? prefix + " — " : "") + nameOf(it) +
      (off ? "" : " [" + it.classification + (it.sample === true ? ", sample" : "") + "]");
    if (off) {
      opt.setAttribute("data-o2-excluded", "true");
      opt.disabled = true;
      opt.setAttribute("disabled", "disabled");
    }
  }
  sel.id = "o2-record-select";
  sel.setAttribute("aria-label", "Select O2 observation record");
  if (!offered.length) {
    const opt = el("option", null, "no records to show");
    opt.value = "";
    sel.appendChild(opt);
    sel.disabled = true;
  } else {
    offered.forEach((r, idx) => {
      const opt = el("option");
      opt.value = String(idx);
      opts[idx] = opt;
      setOption(idx, "", false);
      sel.appendChild(opt);
    });
  }
  toolbar.appendChild(sel);
  root.appendChild(toolbar);

  const detailHost = el("div");
  detailHost.id = "o2-record-detail";
  root.appendChild(detailHost);

  const excludedHost = el("div");
  excludedHost.id = "o2-excluded-host";
  root.appendChild(excludedHost);
  o2RenderExcluded(excludedHost, excluded, indexTrust);

  // s170c (s168c findings 2 and 4): what happened to each record left out or not loaded at run
  // time, by (experiment_id, family). A record in here is never fetched again on this page;
  // re-selecting it shows the stored outcome.
  const runtimeOut = new Map();

  // Marks a record as left out everywhere: option, left-out table, section state, page banner.
  function leaveOut(idx, view, trust) {
    const item = offered[idx];
    const notLoaded = view.left === "not_loaded";
    const failedChecks = notLoaded ? ["not_loaded"] : trust.failedChecks.slice();
    if (view.plainKey === "excluded_403" && !failedChecks.includes("server_refused_403")) failedChecks.push("server_refused_403");
    setOption(idx, notLoaded ? "NOT LOADED, not checked" : "EXCLUDED, not trusted", true);
    if (!excluded.some(e => o2Key(e) === o2Key(item))) {
      const row = {experiment_id: item.experiment_id, family: item.family, failed_checks: failedChecks, reason: view.tech};
      if (!notLoaded && trust.origVerified !== null) row.original_verified = trust.origVerified;
      if (!notLoaded && trust.cacheVerified !== null) row.cache_verified = trust.cacheVerified;
      excluded.push(row);
      o2RenderExcluded(excludedHost, excluded, indexTrust);
    }
    runtimeOut.set(o2Key(item), {view, failedChecks});
    o2SyncHostChrome(null, view.stateText, view.clsText, "excluded", view.plainKey);
  }

  function showRememberedOut(entry) {
    detailHost.className = "";
    detailHost.textContent = "";
    detailHost.appendChild(o2PlainTech("div", "o2-banner o2-banner-excluded", O2_PLAIN_STATE[entry.view.plainKey],
      "LEFT OUT ON THIS PAGE — this record was left out or not loaded earlier and is not fetched again (" +
      entry.failedChecks.join(", ") + "): " + entry.view.tech));
    o2SyncHostChrome(null, entry.view.stateText, entry.view.clsText, "excluded", entry.view.plainKey);
  }

  let activeRequestSeq = 0;
  let activeAbort = null;

  async function loadRecord(idx) {
    const reqSeq = ++activeRequestSeq;
    if (activeAbort) {
      try { activeAbort.abort(); } catch (e) { /* ignore */ }
    }
    const ctrl = typeof AbortController !== "undefined" ? new AbortController() : null;
    activeAbort = ctrl;
    detailHost.className = "";
    detailHost.textContent = "";

    const item = offered[idx];
    if (!item) {
      const key = indexTrust.trusted !== true ? "index_problem" : (excluded.length ? "excluded_only" : "no_records");
      const st = {index_problem: "index not in order" + (o2Is.okStates(catalog.states) ? "" : " (" + indexStates + ")"), excluded_only: "excluded only", no_records: "no records"}[key];
      detailHost.appendChild(o2PlainTech("div", "note", O2_PLAIN_STATE[key],
        key === "index_problem" ? "No O2 record offered; " + indexTech : "No O2 record offered."));
      o2SyncHostChrome(null, st, "O2", key === "no_records" ? "" : "excluded", key);
      return;
    }
    const prior = runtimeOut.get(o2Key(item));
    if (prior) {
      showRememberedOut(prior);
      return;
    }
    detailHost.appendChild(o2PlainTech("div", "note", O2_PLAIN_STATE.loading, "Loading " + nameOf(item) + "..."));
    o2SyncHostChrome(null, "loading", "O2", "", "loading");

    let status = 0;
    let doc = null;
    let failText = "";
    try {
      const r = await fetch("/api/o2/record/" + encodeURIComponent(item.experiment_id) + "/" + encodeURIComponent(item.family),
        ctrl ? {cache: "no-store", signal: ctrl.signal} : {cache: "no-store"});
      if (reqSeq !== activeRequestSeq) return;
      status = r.status;
      const body = await r.text();
      try { doc = JSON.parse(body); } catch (parseErr) { doc = null; }
    } catch (e) {
      if (reqSeq !== activeRequestSeq || (e && e.name === "AbortError")) return;
      failText = String(e && e.message ? e.message : e);
    }
    if (reqSeq !== activeRequestSeq || Number(sel.value) !== idx) return;

    const trust = o2Trust("record", doc, {item: itemTrusts[idx], expectedItem: item});
    let view;
    if (failText || (status === 200 && !o2IsPlainObject(doc))) {
      view = {shown: false, left: "not_loaded", stateText: "unreadable", clsText: "O2 unreadable", plainKey: "unreadable",
        tech: "O2 record: unreadable" + (failText ? " (" + failText + ")" : "")};
    } else {
      view = o2RecordView(trust, status);
      if (status !== 200) {
        const why = o2IsPlainObject(doc) ? [o2JoinReasons(doc), o2Is.text(doc.error) ? doc.error : "",
          o2IsPlainObject(doc.excluded) ? o2JoinReasons(doc.excluded) : ""].filter(Boolean).join("; ") : "";
        view.tech = "O2 record unavailable (HTTP " + status + ")" + (why ? ": " + why : "");
      }
    }
    try {
      o2RenderRecordDetail(detailHost, trust, view);
    } catch (e) {
      // The page could not draw its own answer: nothing half-drawn stays on screen.
      view = {shown: false, left: "not_loaded", stateText: "unreadable", clsText: "O2 unreadable", plainKey: "unreadable",
        tech: "O2 record: unreadable (" + String(e && e.message ? e.message : e) + ")"};
      o2RenderRecordDetail(detailHost, o2Trust("record", null), view);
    }
    if (!view.shown) {
      leaveOut(idx, view, trust);
      return;
    }
    setOption(idx, trust.problems.length ? "HAS ERRORS, not trusted" : "", false);
    o2SyncHostChrome(trust, view.stateText, view.clsText, view.clsKind, view.plainKey);
  }

  if (offered.length) {
    sel.addEventListener("change", () => loadRecord(Number(sel.value)));
    await loadRecord(0);
  } else {
    await loadRecord(-1);
  }
}

const o2Shown = initO2();

// ------------------------------------------------------------ l191a: practice runs (/api/o2/practice)
// Finished records of synthetic practice runs, on their own list. The older records above or below are not touched.
const PRACTICE_NONE = "not recorded";
const practiceNum = (v, d) => typeof v === "number" && Number.isFinite(v) ? (Number.isInteger(v) ? String(v) : v.toPrecision(d || 4)) : null;
// A saved value as text, or "not recorded" with its reason; never 0 for something that is not there.
function practiceText(b, d) {
  if (!o2IsPlainObject(b)) return PRACTICE_NONE;
  if (b.status === "recorded") return practiceNum(b.value, d) || String(b.value);
  return PRACTICE_NONE + ": " + (b.reason || "no reason given");
}
function practiceCurveWords(c) {
  if (!c || !c.saved) return "no rounds saved";
  const step = c.stride > 1 ? ", one point for every " + c.stride + " rounds" : "";
  if (c.saved === c.of) return "all " + c.of + " rounds saved" + step;
  return "last " + c.saved + " rounds saved of " + (c.of === null ? "a number that is not recorded" : c.of) + step;
}
// The full recording of one family (training_history, row B128 c): drawn as it is held; what is not there is said in words.
const PRACTICE_FIGURES = Object.fromEntries([["output_grad", "Output gradient"], ["weight_grad", "Weight gradient"], ["bias_grad", "Bias gradient"]].flatMap(([k, w]) =>
  [[k + "_l2", w + ", overall size (L2 norm)"], [k + "_mean_abs", w + ", average size"], [k + "_batch_max_abs", w + ", largest size in a batch (average over the batches)"]]).concat([
  ["train_output_mean", "Activation (the layer's output), mean"], ["train_output_std", "Activation (the layer's output), spread"],
  ["train_output_zero_fraction", "Activation (the layer's output), share of zeros (0 to 1)"], ["dead_unit_pct", "Dead units (percent)"]],
  [["weight", "Weights"], ["bias", "Bias"]].flatMap(([k, w]) => [[k + "_l2", w + ", overall size (L2 norm)"], [k + "_mean", w + ", mean"],
    [k + "_std", w + ", spread"], [k + "_min", w + ", smallest value"], [k + "_max", w + ", largest value"]])));
const practiceFull = f => o2IsPlainObject(f.training_history) && f.training_history.status === "recorded" ? f.training_history : null;
// The step whose model was kept, counted from 0; null where the record does not say it.
function practiceKept(h, used) {
  if (h.states) return h.states.restored_best.status ? null : h.states.restored_best.round;
  return used === null ? null : used - 1;
}
function practiceHeld(h) {
  if (h.every_round) return h.rounds_run + " rounds ran, all are held";
  return h.rounds_run + " rounds ran, " + h.rounds_recorded + " are held (at most " + h.rounds_limit + "): " + (h.round_stride > 1 ? "one for every " + h.round_stride + " rounds" :
    h.rounds_recorded >= h.rounds_limit ? "the first " + h.rounds_recorded : "the others are missing");
}
// A series as [step, value]; a step that the record names as a gap has the value null.
function practiceSeries(s, steps) {
  if (Array.isArray(s)) return steps.map((r, i) => [r, s[i]]);
  const gone = new Set(s.gap_rounds);
  let i = 0;
  return steps.map(r => [r, gone.has(r) ? null : s.values[i++]]);
}
function practiceCurve(s, steps, kept, w, h) {
  const rows = practiceSeries(s, steps), gone = rows.filter(r => r[1] === null).map(r => r[0]);
  const box = o2MeasurementSvg({points: rows.map(([step, value]) => value === null ? {step, valid: false, status: "not_recorded", reason: "no finite value"} :
    {step, value, valid: true, step_kind: "round"})}, w, h, kept);
  const svg = box.querySelector("svg");
  if (svg) svg.setAttribute("viewBox", "0 0 " + w + " " + h);       // so that it can shrink in a narrow window
  if (gone.length) box.appendChild(el("p", "note", "No finite value at " + (gone.length > 1 ? gone.length + " steps: " : "step ") + gone.slice(0, 20).join(", ") +
    (gone.length > 20 ? " and later ones, the last " + gone[gone.length - 1] : "") + ". Nothing is drawn there."));
  const there = rows.filter(r => r[1] !== null).map(r => r[0]);
  if (kept !== null && there.length && kept <= steps[steps.length - 1] && (kept < there[0] || kept > there[there.length - 1]))
    box.appendChild(el("p", "note", "No dashed line here: this chart does not reach step " + kept + "."));
  return box;
}
function practicePick(box, id, words, options, start, draw) {
  const sel = el("select"), out = el("div"), label = el("label", null, words);
  sel.id = label.htmlFor = id;
  options.forEach(([value, text]) => { const o = el("option", null, text); o.value = value; sel.appendChild(o); });
  sel.value = start;
  const show = () => { out.textContent = ""; part(out, [], "this choice", () => out.appendChild(draw(sel.value))); };
  sel.addEventListener("change", show);
  [label, sel, out].forEach(n => box.appendChild(n));
  show();
}
function practiceLayers(box, h, kept, id) {
  const names = Object.keys(h.layers).sort((a, b) => a.localeCompare(b, "en", {numeric: true})), order = Object.keys(PRACTICE_FIGURES);
  const gone = h.layer_figures_left_out, hist = h.weight_histograms, last = h.states.terminal.round;
  const grid = fill => { const g = el("div", "practice-layers"); names.forEach((n, i) => {
    const card = el("div", "o2-series-card");
    card.appendChild(el("h4", null, "Layer " + (i + 1) + " of " + names.length + " (" + n + ")"));
    fill(card, n);
    g.appendChild(card);
  }); return g; };
  const held = (n, stride) => n === h.rounds_recorded ? "Held for every recorded step." : "Held for " + n + " of the " + h.rounds_recorded + " recorded steps: one for every " +
    stride + ", with the kept and the last one where they were recorded. The steps between are not held.";
  box.appendChild(el("h4", null, "Each layer, step by step"));
  box.appendChild(el("p", "note", held(h.layer_rounds.length, h.layer_stride) + (h.layer_stride > 1 ? " Points that are not neighbours are not joined." : "") + " Each chart has its own scale."));
  if (gone) box.appendChild(el("p", "note", "Not held for any layer: the weight and bias gradients. Reason: " + gone.reason + "."));
  practicePick(box, id + "-figure", "Figure ", Object.keys(h.layer_figures).sort((a, b) => order.indexOf(a) - order.indexOf(b)).map(k => [k, PRACTICE_FIGURES[k] || k]), "output_grad_l2", k => {
    const out = el("div"), missing = gone && gone.figures.includes(k);
    out.appendChild(missing ? el("p", "note", (PRACTICE_FIGURES[k] || k) + ": not held. Reason: " + gone.reason + ".") : grid((card, n) =>
      card.appendChild(h.layers[n][k] ? practiceCurve(h.layers[n][k], h.layer_rounds, kept, 300, 90) : el("p", "note", "This layer has no such figure" +
        (k === "dead_unit_pct" ? ": no activation follows it." : k.startsWith("bias_") ? ": it has no bias." : ".")))));
    out.appendChild(o2TechDetails(k + ": " + h.layer_figures[k]));
    return out;
  });
  box.appendChild(el("h4", null, "How the weights were spread, layer by layer"));
  box.appendChild(o2PlainTech("div", "note", held(hist.rounds.length, hist.stride) + " Each picture counts the values in " + hist.bins + " equal bins from the smallest to the largest value of " +
    "that step, so the range differs from step to step; where all values are equal, it is that value plus and minus one half.", "edges: " + hist.edges));
  practicePick(box, id + "-epoch", "Step ", hist.rounds.map(r => [r, r + (r === kept ? ", the step the model kept" : "") + (r === last ? ", the last step" : "")]),
    hist.rounds.includes(kept) ? kept : hist.rounds[hist.rounds.length - 1], value => grid((card, n) => ["weight", "bias"].forEach(p => {
      const word = p === "weight" ? "Weights" : "Bias", s = hist.counts[n][p], at = (x, steps) => (practiceSeries(x, steps).find(q => q[0] === Number(value)) || [0, null])[1];
      if (!s) return card.appendChild(el("p", "note", word + ": this layer has none."));
      card.appendChild(el("p", null, word + ", " + hist.elements[n][p] + " values"));
      const text = at(s, hist.rounds);
      if (text === null) return card.appendChild(el("p", "note", "No histogram was recorded at this step."));
      let [lo, hi] = ["_min", "_max"].map(e => at(h.layers[n][p + e], h.layer_rounds));
      if (lo === null || hi === null) return card.appendChild(o2PlainTech("div", "note", "Not drawn: the smallest and largest value of this step are not held.", "counts: " + text));
      if (lo === hi) [lo, hi] = [lo - 0.5, hi + 0.5];
      card.appendChild(o2WeightHistogramSvg({tensorKey: n + "." + p, counts: text.split(" ").map(Number), bins: Array.from({length: hist.bins + 1}, (_, i) => lo + (hi - lo) * i / hist.bins)},
        280, 84, "step " + value));
    })));
}
function practiceHistory(box, h, kept, id) {
  const last = h.round[h.round.length - 1], gaps = Object.entries(h.gaps || {});
  box.appendChild(el("p", "note", practiceHeld(h) + ". Steps are numbered from 0." + (h.round_stride > 1 ? " The steps between are not held, so the points are not joined." : "")));
  box.appendChild(el("p", "note", kept === null ? "Which step the model kept: " + PRACTICE_NONE + (h.states ? ": " + h.states.restored_best.reason : "") + "." :
    (kept > last ? "No dashed line, because this step is not held: step " : "Dashed line: step ") + kept + (h.states ? ", the step whose weights the model kept (lowest validation error)." : ", the last step in the model.") +
    (kept < last ? " The later steps are not in the model." : "")));
  ["train_loss", "val_loss", "learning_rate"].filter(k => h[k]).forEach(k => {
    box.appendChild(el("h4", null, O2_MEASUREMENT_LABELS[k]));
    box.appendChild(practiceCurve(h[k], h.round, kept, 420, 110));
  });
  Object.entries(h.faults || {}).forEach(([k, f]) => box.appendChild(el("p", "note", "The recording had a fault in " + k + ", " + f.count + " times. The first: " + f.first_error)));
  if (gaps.length) box.appendChild(o2PlainTech("div", "note", "Some steps have no finite value in " + gaps.length + " of the recorded series. They are named here and left open in the charts.",
    gaps.map(([k, g]) => k + ": " + g.count + " steps, the first is step " + g.first_round).join("\n")));
  if (h.layers) practiceLayers(box, h, kept, id);
}
// One chosen record from the server, which checks it first; without one, `error` says why.
async function practiceFetch(kind, experiment, name) {
  const res = await fetch("/api/o2/practice/" + kind + "/" + encodeURIComponent(experiment) + "/" + encodeURIComponent(name), {cache: "no-store"});
  const d = JSON.parse(await res.text());
  return d.record ? d : {error: d.error || "reply " + res.status};
}
function practiceTraining(t, id, x, name) {
  const box = el("div");
  if (!t.families.length) {
    box.appendChild(el("p", "note", "The four families: " + PRACTICE_NONE + ": " + t.reason));
    return box;
  }
  const one = (f, name) => f.measurements.find(m => m.name === name);
  const num = (f, name) => one(f, name) ? practiceText(one(f, name)) : f.report.status === "recorded" ? PRACTICE_NONE + ": not in its report" :
    practiceText(f.report);
  // The report's errors belong to the kept model where it says how many steps that has; otherwise to the last step.
  const val = (f, name) => { const m = one(f, name); return m && m.status === "recorded" ? m.value : null; };
  const err = (f, name) => num(f, name) + (val(f, name) !== null && val(f, "used_rounds") === null ? " (its last step)" : "");
  const keptAt = f => practiceFull(f) ? practiceKept(practiceFull(f), val(f, "used_rounds")) : null;
  const win = practiceRequest(x, name.slice(8)).winner || {};
  const all = f => val(f, "rounds_run") || f.curve.of || "a number that is not recorded";
  box.appendChild(el("h4", null, "The four families side by side"));
  box.appendChild(table(["what"].concat(t.families.map(f => f.family + (f.family === t.winner ? " (best score)" : ""))), [
    ["ended", ...t.families.map(f => f.returncode === 0 ? "yes" : "failed (exit code " + f.returncode + ")")],
    ["score (Step 5)", ...t.families.map(f => practiceText(f.score))],
    ["steps kept", ...t.families.map(f => val(f, "used_rounds") === null ? keptAt(f) !== null ? "the weights of step " + keptAt(f) + ", counted from 0; " +
      practiceFull(f).rounds_run + " steps ran" : num(f, "used_rounds") : val(f, "used_rounds") + " of " + all(f))],
    ["training error of the kept model", ...t.families.map(f => err(f, "final_train_loss"))],
    ["validation error of the kept model", ...t.families.map(f => err(f, "final_val_loss"))],
    ["overfit gap (validation minus training)", ...t.families.map(f => err(f, "overfit_gap"))],
    ["fit score (R squared)", ...t.families.map(f => val(f, "sidecar.r2") === null && win.family === f.family && practiceNum(win.r2) || num(f, "sidecar.r2"))],
    ["Chapter 14's verdict", ...t.families.map(f => {
      const d = one(f, "chapter14_diagnosis");
      if (!d || d.status !== "recorded") return num(f, "chapter14_diagnosis");
      return d.value.severity + (d.value.issues.length ? ": " + d.value.issues.join("; ") : "");
    })],
    ["Chapter 14's later verdict, not known during the training", ...t.families.map(f => {
      const v = x.story ? x.story.verdicts[f.report.value] : null;
      return !v ? PRACTICE_NONE + (x.story ? "" : " at this import") : v.missing.length ? practiceMissing(v) :
        v.verdict + (v.issues.length ? ": " + v.issues.join("; ") : "") + " (made " + practiceTime(v.at) + " UTC)";
    })],
    ["the family's own record", ...t.families.map(f => f.sidecar.status === "recorded" ? "recorded" : practiceText(f.sidecar))],
    ["model file", ...t.families.map(f => f.checkpoint.status === "recorded" ? "recorded" : practiceText(f.checkpoint))],
  ]));
  box.appendChild(el("p", "note", "The neural net's errors are on a standardized target, the trees' on the raw one: compare errors and gaps within a family, " +
    "scores across them. The first verdict is the one the training wrote itself; the later one was made by another check, at the time beside it."));
  const late = t.families.filter(f => val(f, "final_train_loss") !== null && val(f, "used_rounds") === null);
  if (late.length) box.appendChild(el("p", "note", late.some(f => keptAt(f) !== null) ?
    "\"its last step\": this is the error of the last step. The row \"steps kept\" names the step that the model kept, where the record says it." :
    "\"its last step\": the report gives the error of the last step and does not say which steps the model kept. " +
    "The neural net keeps the step with the lowest validation error, which can be an earlier one."));
  const some = t.families.some(f => f.training_history);
  if (!some && t.families.some(f => f.report.status === "recorded")) box.appendChild(el("p", "note", "This training ran without the full recording of every round."));
  t.families.forEach(f => {
    const d = el("details", "practice-family"), h = practiceFull(f);
    d.id = "practice-family-" + id + "-" + f.family;
    d.appendChild(el("summary", null, f.family + ": curves (" + (h ? practiceHeld(h) : practiceCurveWords(f.curve)) + ") and inputs"));
    if (f.report.status !== "recorded") d.appendChild(el("p", "note", practiceText(f.report)));
    if (h) {                                 // drawn when the fold is opened, not before
      const hold = el("div", "practice-history");
      d.appendChild(hold);
      d.addEventListener("toggle", async () => {
        if (!d.open || hold.children.length) return;                    // asked for once
        hold.appendChild(el("p", "note", "Loading."));
        let got;
        try { got = await practiceFetch(name.split("-")[0], x.id, name); } catch (e) { got = {error: "the record could not be loaded"}; }
        const whole = got.record && got.record.training.families.find(q => q.family === f.family);
        hold.textContent = "";
        if (!whole) hold.appendChild(el("p", "note", "The full recording is not shown. Reason: " + got.error));
        else part(hold, [], "full recording", () => practiceHistory(hold, practiceFull(whole), keptAt(f), d.id));
      });
    } else if (f.training_history) d.appendChild(el("p", "note", "The full recording is not shown (" + f.training_history.status + "). Reason: " + f.training_history.reason));
    else if (some && f.report.status === "recorded") d.appendChild(el("p", "note", "The record holds no full recording of this family."));
    if (!h) ["train_loss", "val_loss"].forEach(n => {
      const m = one(f, n);
      d.appendChild(el("h4", null, O2_MEASUREMENT_LABELS[n] + " (" + practiceCurveWords(f.curve) + ")"));
      d.appendChild(m && m.status === "recorded" ? o2MeasurementSvg(m, 420, 110) : el("p", "note", num(f, n)));
    });
    const own = !h && name === "first" && x.story && x.story.curves[f.family];
    if (own && own.missing.length) d.appendChild(el("p", "note", "All rounds from the family's own files: " + practiceMissing(own)));
    else if (own) [["learn", "Training error"], ["test", "Validation error"]].forEach(([k, w]) => {
      d.appendChild(el("h4", null, w + ", all " + own.rounds + " rounds (square root, RMSE, as the family wrote it)"));
      d.appendChild(practiceCurve(own[k], own[k].map((_, i) => i), val(f, "used_rounds") === null ? null : val(f, "used_rounds") - 1, 420, 110));
    });
    const kept = val(f, "used_rounds"), steps = ((one(f, "train_loss") || {}).points || []).map(p => p.step);
    const later = h || kept === null ? [] : steps.filter(s => s >= kept);
    if (later.length) d.appendChild(el("p", "note", (later.length === steps.length ? "These later steps (" + later[0] + " to " +
      later[later.length - 1] + ") are not in the model" : "The steps from " + later[0] + " on are not in the model") +
      ": it keeps the first " + kept + " of " + all(f) + ", and steps are numbered from 0."));
    const imp = one(f, "feature_importance_top_10") || one(f, "feature_attribution_top_10");
    d.appendChild(el("h4", null, "Feature importance, ten largest"));
    if (imp && imp.status === "recorded") {
      d.appendChild(table(["input", imp.unit], imp.value.map(r => {
        const v = r.importance === undefined ? r.magnitude : r.importance;
        return [r.feature || r.name, practiceNum(v)];
      })));
    } else d.appendChild(el("p", "note", imp ? practiceText(imp) : PRACTICE_NONE + ": the report holds no feature importance"));
    box.appendChild(d);
  });
  return box;
}
function practiceRetrains(x) {
  const box = el("div"), p = x.progress || {};
  box.appendChild(el("h3", null, "WATCHER's retrains"));
  const at = id => (p.retrains || []).find(r => r.id === id) || {};
  const pair = h => h.status ? practiceText(h) : "new " + h.new + ", live " + (h.live === null || h.live === undefined ? "none" : h.live) +
    " of " + h.draws;
  if (x.retrains.length) {
    box.appendChild(table(["retrain", "after draw", "request", "WATCHER's decision", "hits, pool of 20", "hits, pool of 100", "hits, pool of 300",
      "result", "reason"], x.retrains.map((r, i) => [i + 1, na(r.draw) + (at(r.id).after_draw ? " (draw " + at(r.id).after_draw + ")" : ""),
      r.request || PRACTICE_NONE, r.decision + ", by " + r.decided_by, pair(r.hits["20"]), pair(r.hits["100"]), pair(r.hits["300"]), r.answer, r.reason])));
    const drawn = d => Array.isArray(d) ? d.join(" ") : PRACTICE_NONE, none = x.story ? PRACTICE_NONE : PRACTICE_NONE + " at this import";
    box.appendChild(table(["retrain", "trigger", "approved (UTC)", "ended (UTC)", "draws judged", "draws the new model was made with", "draws the live model was made with",
      "winner", "R squared of the winner", "settings of the winner"], x.retrains.map((r, i) => {
      const q = practiceRequest(x, r.id), m = q.made_with || {}, w = q.winner;
      return [i + 1, r.trigger || PRACTICE_NONE, practiceTime(r.decided_at), practiceTime(r.ended_at), r.judged ? r.judged + ", " + drawn(r.judged_from) + " to " + drawn(r.judged_to) : PRACTICE_NONE,
        practiceNum(m.new) || none, practiceNum(m.live) || none, r.training.winner || PRACTICE_NONE, w ? practiceNum(w.r2) || none : none, w ? practiceSettings(w.settings) : none];
    })));
    x.retrains.forEach((r, i) => { const q = practiceRequest(x, r.id); if (q.missing && q.missing.length) box.appendChild(el("p", "note", "Retrain " + (i + 1) + ": " + practiceMissing(q))); });
    box.appendChild(el("p", "note", "Hits: the new model and the live one over the same judged draws. The pool sizes are never added together."));
  } else box.appendChild(el("p", "note", "No finished retrain has been imported."));
  (p.refused_requests || []).forEach(q => box.appendChild(el("p", "note", "Requests refused before any training: " + q.count + " (" +
    (q.reason === "COOLDOWN" ? "the pause between two retrains, COOLDOWN" : q.reason) +
    (q.draws.length ? "; draws " + q.draws[0] + " to " + q.draws[q.draws.length - 1] : "") + ").")));
  return box;
}
// The draws of one pool size that have no grade, in plain words: which draw, why, and whether a pool is missing there.
function practiceUngraded(q) {
  return (q.ungraded || []).map(u => {
    const what = u.state === "PENDING" ? "Not graded yet" : u.state === "ABSTAINED" ? "The run gave no pool" : "Without a grade";
    const early = "This lies before the run's first sealed pool" + (q.first_sealed ? " (" + q.first_sealed + ")" : "") + ", so nothing was lost.";
    return el("p", "note", what + ": " + u.draws.join(", ") + ". Reason: " + u.reason + "." +
      (u.state !== "ERROR_MISSING" ? "" : u.lost ? " A pool is missing here." : " " + early));
  });
}
// TFM, the really random pools and mathematical chance, over the same draws; the coverage stands by itself.
function practiceControl(q) {
  const box = el("div"), c = q.control || {}, left = (c.left_out || []).flatMap(l => l.draws),
    none = (c.without_control || []).filter(d => !left.includes(d));      // a draw named as left out is not named again
  if (!c.tfm) box.appendChild(el("p", "note", "Random control: " + practiceText(c.status ? c : null)));
  else if (c.tfm.graded) box.appendChild(table(["over the same draws", "draws", "hits", "hit rate"], [
    ["TFM", c.tfm.graded, c.tfm.hits, c.tfm.hit_rate_pct],
    ["random control (numbers picked at random)", c.random.graded, c.random.hits, c.random.hit_rate_pct],
    ["mathematical chance (calculated)", c.tfm.graded, c.tfm.expected_hits.toFixed(2), c.tfm.chance_pct]]));
  else box.appendChild(el("p", "note", "TFM and random control: no draw has a comparable grade of both."));
  if (typeof c.played === "number") box.appendChild(el("p", "note", "Coverage: draws played " + c.played + ", with a TFM prediction " + c.with_tfm +
    ", with a random control " + (c.tfm ? c.with_control : PRACTICE_NONE) + "."));
  if (!c.tfm) return box;
  (c.left_out || []).forEach(l => box.appendChild(el("p", "note", "Random control left out for " + l.draws.join(", ") + ": " + l.reason + ".")));
  if (none.length) box.appendChild(el("p", "note", "No counted random control for: " + none.join(", ") + "."));
  box.appendChild(el("p", "note", "A single random control fluctuates by itself."));
  return box;
}
// Every practice run trained by the programs of 2026-12-26 has it; the package that corrects the alignment says from which run on it no longer stands here.
// The package that corrects the alignment (Correction 2, utils/sequence_alignment.py, setting sequence_alignment)
// takes PRACTICE_LIMITATION away from its first run on: a run that carries the setting gets PRACTICE_HYPOTHESIS
// instead; older runs keep their sentence.
const PRACTICE_HYPOTHESIS = "Behind each survivor's search window, the outputs laid on the draws follow a rule that is an experimental hypothesis, not established ground truth.";
const practiceLimitation = x => ((x.progress || {}).sequence_alignment === "practice" ? PRACTICE_HYPOTHESIS : PRACTICE_LIMITATION);
const PRACTICE_LIMITATION = "These rankings are shown as the experiment produced them. The models were trained with a documented alignment discrepancy: 53 of the 89 input features (19 compare an output with a draw, 34 are made from the same outputs) and the training target. The records are unchanged.";
function practicePools(x) {
  const box = el("div"), p = x.progress || {};
  box.appendChild(el("h3", null, "Pools of 20, 100 and 300: class practice (synthetic practice draws)"));
  if (p.pools_reason || !(p.pools || []).length) {
    box.appendChild(el("p", "note", PRACTICE_NONE + ": " + (p.pools_reason || "no pool grades were imported")));
    return box;
  }
  box.appendChild(el("p", "note", "A pool can hold fewer different numbers than its name says; the reference rate is the count of different numbers out of 1000."));
  const pct = v => v || "not available";
  p.pools.forEach(q => {
    const card = el("div", "prob-tile");
    card.appendChild(el("div", "prob-title", "pool of " + q.k));
    card.appendChild(el("div", "prob-what", "Estimated chance"));
    card.appendChild(probFigure("prob-main", q.estimate));
    if (!q.graded) card.appendChild(el("p", "note", PRACTICE_NONE + ": " + q.reason));
    else {
      card.appendChild(table(["draws", "graded", "hits", "hit rate", "reference rate", "expected at the reference rate", "lift", "lift, 95% interval", "probability of at least this many hits at the reference rate"],
        q.parts.map(r => r.graded ? [r.label, r.graded, r.hits, pct(r.hit_rate_pct), pct(r.chance_pct), r.expected_hits.toFixed(2), r.lift.toFixed(2),
          r.lift_low.toFixed(2) + " to " + (r.lift_high === null ? "no upper limit" : r.lift_high.toFixed(2)), pct(r.odds_pct)] :
          [r.label, "none yet", ...Array(7).fill(PRACTICE_NONE)])));
      card.appendChild(historyChart(q.history, 520, 90));
    }
    card.appendChild(practiceControl(q));
    practiceUngraded(q).forEach(n => card.appendChild(n));
    box.appendChild(card);
  });
  box.appendChild(el("p", "note", "Exploratory results from one controlled experiment. Reproducibility remains to be established through further experiments."));
  return box;
}
// ---- l207a: what a cycle's model leaned on, from the cycle's own attribution record
const practiceShare = v => (v > 0 ? "+" : v < 0 ? "\u2212" : "") + (Math.abs(v) > 0 && Math.abs(v) < 0.0005 ? "under 0.1" :
  (Math.abs(v) * 100).toFixed(1)) + "%";
const practiceDraw = d => d ? String(d).replace(":", " ") : "a draw that the cycle does not name";
// Which training shown on this page made the model, by the checksum of the model file.
function practiceModelFrom(x, sha) {
  const has = t => (t.families || []).some(f => f.checkpoint.status === "recorded" && f.checkpoint.value === sha);
  if (x.first && has(x.first.training)) return "from the first training";
  const i = x.retrains.findIndex(r => has(r.training));
  return i < 0 ? "not found among the trainings shown on this page" : "from retrain " + (i + 1);
}
function practiceCompared(r) {
  const box = el("div");
  box.appendChild(el("h4", null, "Hits against misses"));
  if (!Array.isArray(r.hits_and_misses)) {
    box.appendChild(el("p", "note", practiceText(r.hits_and_misses)));
    return box;
  }
  box.appendChild(el("p", "note", "Over all " + r.graded_draws + " graded draws of this model's pools, not over the chosen draw alone. On draws with a hit: " +
    "the survivors of the pool that named the drawn number. On draws without one: all survivors that named it. The number is how far apart the " +
    "two groups lie in what the model took from an input (the signed amount behind the share), in standard deviations between survivors. The pool holds the top ranks, so a part of the distance is there for any draw: " +
    "the last column. An interval that includes 0 does not separate the two groups. Shown are the largest differences of many inputs; with this many inputs some intervals exclude 0 without a lasting difference."));
  r.hits_and_misses.forEach(c => {
    const what = c.session + (c.k ? ", pool of " + c.k + ": " + c.hits + " draws with a hit, " + c.misses + " without" : "");
    if (!c.rows) { box.appendChild(el("p", "note", what + ": " + PRACTICE_NONE + ": " + c.reason)); return; }
    const d = el("details");
    d.appendChild(el("summary", null, what + "; the " + c.rows.length + " largest of " + c.of + " inputs"));
    d.appendChild(table(["input", "hits minus misses", "95% interval", "of it from the ranking alone"], c.rows.map(q =>
      [r.features[q[0]][0], practiceNum(q[1]), practiceNum(q[2]) + " to " + practiceNum(q[3]), practiceNum(q[4])])));
    box.appendChild(d);
  });
  return box;
}
function practiceExplained(x, r, sha) {
  const box = el("div"), n = r.survivors.length;
  box.appendChild(el("p", null, "Pool for " + practiceDraw(r.draw) + ". Model: " + r.model.family + ", " + practiceModelFrom(x, r.model.checkpoint_sha256) +
    ". It ranked " + n + " survivors."));
  box.appendChild(el("p", null, "A share is the part of a survivor's score that the model took from one input: plus raised the score, minus lowered it, " +
    "and all of a survivor's shares together are 100% without their signs."));
  box.appendChild(el("p", "note", "This describes how the model ranked. It does not say why a number was drawn or why a pool hit."));
  box.appendChild(el("h4", null, "Survivors by rank, with their largest shares"));
  [[1, 20], [21, 100], [101, 300], [301, n]].filter(b => b[0] <= n).forEach(([from, to]) => {
    const d = el("details"), last = Math.min(to, n);
    if (from === 1) d.setAttribute("open", "");
    d.appendChild(el("summary", null, "ranks " + from + " to " + last));
    d.appendChild(table(["rank", "seed", "largest shares"], r.survivors.slice(from - 1, last).map(v => {
      const parts = [];
      for (let i = 2; i < v.length; i += 2) parts.push(r.features[v[i]][0] + " " + practiceShare(v[i + 1]));
      return [v[0], v[1], parts.join(", ") || "no input moved its score"];
    })));
    box.appendChild(d);
  });
  const f = el("details");
  f.appendChild(el("summary", null, "All " + r.features.length + " inputs of this cycle, largest mean share first"));
  f.appendChild(table(["place", "input", "mean size of its share", "mean share with its sign", "same for all survivors"], r.features.map((q, i) =>
    [i + 1, q[0], practiceShare(q[1]).replace("+", ""), practiceShare(q[2]), q[3] ? "yes: it cannot order them" : "no"])));
  box.appendChild(f);
  box.appendChild(practiceCompared(r));
  box.appendChild(o2TechDetails("cycle " + r.cycle + "\nmodel file sha256 " + r.model.checkpoint_sha256 + "\nthis record sha256 " + sha +
    "\n" + r.sources.map(q => q.path + " " + q.sha256).join("\n")));
  return box;
}
// ---- l209a: one finished draw on the 000-999 map, and one training's neural net in the layer inspector
// A list to choose from; the chosen record is fetched, checked by the server, and drawn by `draw`.
function practiceChoice(box, id, words, options, kind, x, draw) {
  const sel = el("select"), out = el("div"), label = el("label", null, words);
  sel.id = id + "-" + x.id;
  label.htmlFor = sel.id;
  options.forEach(([value, text]) => { const o = el("option", null, text); o.value = value; sel.appendChild(o); });
  let asked = 0;
  const show = async () => {
    const mine = ++asked;
    let node;
    out.textContent = "";
    out.appendChild(el("p", "note", "Loading."));
    try {
      const d = await practiceFetch(kind, x.id, sel.value);
      node = d.record ? draw(d) : el("p", "note", "Not shown: " + d.error);
    } catch (e) {
      node = el("p", "note", "This record could not be loaded or drawn.");
    }
    if (mine !== asked) return;               // another one was chosen meanwhile
    out.textContent = "";
    out.appendChild(node);
  };
  sel.addEventListener("change", show);
  [label, sel, out].forEach(n => box.appendChild(n));
  show();
}
const practiceNumber = v => String(v).padStart(3, "0");
function practiceMap(x, d) {
  const box = el("div"), r = d.record, L = d.landscape, full = r.ranking.status === "recorded";
  const sizes = Object.keys(r.pools).sort((a, b) => a - b), big = sizes[sizes.length - 1], pool = r.pools[big].pool;
  const order = full ? r.ranking.order : Array.from(new Set(pool)), drawn = r.drawn.status === "recorded" ? r.drawn.value : null;
  box.appendChild(el("p", null, "Pool for " + practiceDraw(r.draw) + ". Model: " + r.model.family + ", " + practiceModelFrom(x, r.model.checkpoint_sha256) +
    ". Drawn number: " + (drawn === null ? practiceText(r.drawn) : practiceNumber(drawn)) + ". " +
    sizes.map(k => "Pool of " + k + ": " + (r.pools[k].hit ? "hit" : "miss")).join(", ") + "."));
  box.appendChild(el("p", "note", full ? "Reconstructed: the ranking of all numbers was made again after the draw, with the model, survivors and settings of that draw. " +
    "Its first votes equal the sealed pools, vote for vote; the sealed pools stay the record. Places after the sealed pool of " + big +
    " have no sealed record to compare with." :
    "Only the sealed pool is shown. The ranking of all numbers: " + practiceText(r.ranking) + "."));
  box.appendChild(el("p", "note", "Candidate ranking — probability calibration pending. A rank or a raw score gives the model's order of the numbers; it is not a probability."));
  box.appendChild(el("p", "note", practiceLimitation(x)));
  const read = i => {
    const at = order.indexOf(i), first = pool.indexOf(i), inside = sizes.filter(k => r.pools[k].pool.includes(i));
    const score = r.raw_scores.status !== "recorded" ? practiceText(r.raw_scores) :
      first >= 0 && first < r.raw_scores.value.length ? practiceNum(r.raw_scores.value[first], 6) : PRACTICE_NONE + " (saved for the first " + r.raw_scores.value.length + " votes only)";
    return ["number " + practiceNumber(i),
      "rank " + (at >= 0 ? at + 1 : full ? order.length + 1 + ", shared by the " + (1000 - order.length) + " numbers that no survivor named" : PRACTICE_NONE) +
        (full ? " (reconstructed)" : ""),
      "votes " + (full ? (at >= 0 ? r.ranking.votes[at] : 0) + " of " + r.ranking.survivors + " survivors (reconstructed)" :
        pool.filter(v => v === i).length + " in the sealed pool of " + big),
      "raw score " + score, inside.length ? "in the sealed pool of " + inside.join(", ") : "in no sealed pool",
      drawn === null ? "whether it was drawn: " + PRACTICE_NONE : i === drawn ? "this number was drawn" : "not drawn"].join("; ");
  };
  const sel = el("select"), label = el("label", null, "Outline the sealed pool of "), out = el("div");
  sel.id = "practice-map-k-" + x.id;
  label.htmlFor = sel.id;
  sizes.forEach(k => { const o = el("option", null, k); o.value = k; sel.appendChild(o); });
  const show = () => {
    const map = heatMap(Object.assign({}, L, {practice_pool_members: L.members[sel.value],
      legend: Object.assign({}, L.legend, {pool_marker: L.markers[sel.value]})}));
    const say = map.querySelector(".heat-readout");
    map.querySelector(".heat-left").style.width = "min-content";    // as wide as the map: the long line wraps, the colour key stays beside it
    map.querySelectorAll(".heat-cell").forEach((c, i) => {
      c.title = practiceNumber(i) + (order.includes(i) ? ": rank " + (order.indexOf(i) + 1) : "");
      ["mouseover", "click", "focus"].forEach(e => c.addEventListener(e, () => { say.textContent = read(i); }));   // after heatMap's own words
    });
    out.textContent = "";
    out.appendChild(map);
  };
  sel.addEventListener("change", show);
  [label, sel, out].forEach(n => box.appendChild(n));
  show();
  box.appendChild(o2TechDetails("model file sha256 " + r.model.checkpoint_sha256 + "\nmodel's own record sha256 " + r.model.sidecar_sha256 +
    "\nsurvivors sha256 " + r.model.survivors_sha256 + "\n" + sizes.map(k => "sealed pool of " + k + ": line " + r.pools[k].line + ", record sha256 " +
    r.pools[k].record_sha256).join("\n") + "\nthis record sha256 " + d.sha256));
  return box;
}
function practiceDraws(x) {
  const box = el("div"), p = x.progress || {}, all = p.draws, there = (all || []).filter(r => r.name).reverse(), why = new Map();
  box.appendChild(el("h3", null, "The numbers 000 to 999 for one finished draw"));
  if (p.draws_reason || !all || !all.length) {
    box.appendChild(el("p", "note", PRACTICE_NONE + ": " + (p.draws_reason || (all ? "this run has no sealed draw yet" :
      "this run was imported before the page could show it; import it again"))));
    return box;
  }
  if (there.length) practiceChoice(box, "practice-map", "Finished draw ", there.map(r => [r.name, practiceDraw(r.draw) + (r.reconstructed ? "" : " (sealed pool only)")]),
    "draw", x, d => practiceMap(x, d));
  all.filter(r => !r.name).forEach(r => why.set(r.reason, (why.get(r.reason) || []).concat([practiceDraw(r.draw)])));
  why.forEach((draws, reason) => box.appendChild(el("p", "note", "Not shown: " + draws.join(", ") + ": " + reason + ".")));
  all.filter(r => r.missing_pools).forEach(r => box.appendChild(el("p", "note", practiceDraw(r.draw) + ": the ledger has no sealed pool of " +
    r.missing_pools.join(", ") + ", though a grade for it exists.")));
  return box;
}
function practiceNets(x) {
  const box = el("div"), nets = (x.progress || {}).nets, newest = (x.progress || {}).live_model;
  const order = [x.first && "first"].concat(x.retrains.map(r => "retrain-" + r.id)).filter(Boolean);
  const words = t => t === "first" ? "first training" : "retrain " + (x.retrains.findIndex(r => "retrain-" + r.id === t) + 1);
  box.appendChild(el("h3", null, "Inside the neural net of each training"));
  if (!nets || !nets.length) {
    box.appendChild(el("p", "note", PRACTICE_NONE + ": " + (nets ? "no finished training was imported" : "this run was imported before the page could show it; import it again")));
    return box;
  }
  if (newest) box.appendChild(el("p", null, "Live model, as of the pool for " + practiceDraw(newest.draw) + ": " + newest.family + ", " +
    practiceModelFrom(x, newest.checkpoint_sha256) + "."));
  const sorted = nets.slice().sort((a, b) => order.indexOf(a.training) - order.indexOf(b.training)), there = sorted.filter(n => n.name);
  if (there.length) practiceChoice(box, "practice-net", "Training ", there.map(n => [n.name, words(n.training)]), "net", x, d => {
    const out = el("div"), r = d.record, problems = [], live = newest && newest.checkpoint_sha256 === r.checkpoint_sha256;
    out.appendChild(el("p", null, "The neural net of " + (r.name === "net-first" ? "the " : "") + words(r.name.slice(4)) + ". " + (r.winner === "neural_net" ? "It had the best score of the four families." :
      r.winner ? "The best score had " + r.winner + ", not this net." : "Which family had the best score: " + PRACTICE_NONE + ".") +
      (newest ? live ? " This net is the live model." : " This net is not the live model." : "")));
    o2RenderArchitectureSnapshot(out, r, problems);
    ["o2-effective-architecture", "o2-layer-inspector"].forEach(id => out.querySelectorAll("." + (id === "o2-layer-inspector" ? "o2-inspector-card" : "o2-section"))
      .forEach(n => { if (n.id === id) n.id = "practice-" + id; }));      // the older records above use these ids
    if (problems.length) out.appendChild(el("p", "note", "This record has faults: " + problems.join("; ")));
    const own = r.name === "net-first" ? x.first : x.retrains.find(q => "net-retrain-" + q.id === r.name);
    const nn = own && own.training.families.find(f => f.family === "neural_net"), h = nn && nn.training_history;
    if (h) out.appendChild(el("p", "note", "The lines above speak of the finished model file, which holds no history. " + (practiceFull(nn) ?
      "What each layer did during the training was recorded: open neural_net under " + (own === x.first ? "\"First training\"" : "\"Training of " + words(r.name.slice(4)) + "\"") + " below." :
      "The full recording of the training is not shown (" + h.status + "). Reason: " + h.reason)));
    else out.appendChild(el("p", "note", "Activations: " + PRACTICE_NONE + ". Gradients for each epoch: " + PRACTICE_NONE + ". Weights during the training: " + PRACTICE_NONE +
      ". The run saved only the finished model file."));
    out.appendChild(o2TechDetails("model file sha256 " + r.checkpoint_sha256 + "\nthis record sha256 " + d.sha256));
    return out;
  });
  sorted.filter(n => !n.name).forEach(n => box.appendChild(el("p", "note", words(n.training) + ": " + PRACTICE_NONE + ": " + n.reason + ".")));
  return box;
}
function practiceAttribution(x) {
  const box = el("div"), all = (x.progress || {}).attribution;
  box.appendChild(el("h3", null, "What the model leaned on, draw by draw"));
  if (!all || !all.length) {
    box.appendChild(el("p", "note", PRACTICE_NONE + ": " + (all ? (x.progress.workspace ? "this run has no cycle yet" : "the run's description names no workspace, so its cycles were not looked for") : "this run was imported before the page could show it; import it again")));
    return box;
  }
  const there = all.filter(c => !c.reason).reverse(), why = new Map();
  all.filter(c => c.reason).forEach(c => why.set(c.reason, (why.get(c.reason) || []).concat([practiceDraw(c.draw)])));
  if (there.length) practiceChoice(box, "practice-draw", "Pool for the draw ", there.map(c => [c.cycle, practiceDraw(c.draw)]), "attribution", x,
    d => practiceExplained(x, d.record, d.sha256));
  why.forEach((draws, reason) => box.appendChild(el("p", "note", (reason.startsWith("no room left") ? "not taken into the console" : PRACTICE_NONE) + " for " + (draws.length === all.length ? "any of the " + all.length + " cycles" :
    draws.length + " of " + all.length + " cycles") + " (pool for " + (draws.length > 3 ? draws[0] + " as the first, " + draws[draws.length - 1] + " as the last" : draws.join(", ")) + "): " + reason + ".")));
  return box;
}
// ---- l234a: the run's story (story.json): the cycles in their order, the requests, the searches. Nothing here is calculated but counts.
const practiceTime = t => t ? String(t).replace(/^(\d{4}-\d\d-\d\d)T(\d\d:\d\d:\d\d)(\.\d+)?(Z|\+00:00)$/, "$1 $2") : PRACTICE_NONE;
const practiceMissing = e => PRACTICE_NONE + ": " + e.missing.join("; ");
const practiceSettings = s => Object.entries(s).map(([k, v]) => k + " " + (practiceNum(v) || String(v))).join(", ");
const practiceRequest = (x, id) => Object.values((x.story || {}).requests || {}).find(q => q.retrain === id) || {};
const practiceWord = w => String(w === null || w === undefined ? PRACTICE_NONE : w).replace(/_/g, " ").toLowerCase();
const practiceProgram = p => p === "grade" ? "Chapter 13's check" : p === "vote_harness" ? "the count of a model's hits" : "Step " + p;
const PRACTICE_SWITCH = {CLONE: "a working copy was made", CHECK: "the new model was compared with the live one", COPIES: "the new model's files were laid ready",
  PROMOTING: "the switch began", PROMOTED: "the new model is live", REFUSED: "the new model was refused", REMOVED: "the working copy was removed", STEP6: "Step 6 ended"};
function practiceCycles(x) {
  const s = x.story, asked = {};
  Object.values(s.requests).forEach(q => { const id = q.cycle || "no cycle named"; (asked[id] = asked[id] || []).push(q); });
  return Array.from(new Set(Object.keys(s.cycles).concat(Object.keys(asked)))).sort().map(id => {
    const c = s.cycles[id] || {missing: ["the folder of this cycle was not there at the import"]}, requests = asked[id] || [];
    const n = x.retrains.findIndex(r => r.id === id || requests.some(q => q.retrain === r.id));
    const plain = !c.missing.length && !requests.length && n < 0 && c.state === "COMPLETE" && c.reason === "sealed" && c.c13.answer === "no_action_needed" &&
      c.programs.every(p => p[1] && p[2] && p[3] === 0);
    return {id, c, requests, n, plain, draw: practiceDraw(c.draw || (requests[0] || {}).draw)};
  });
}
function practiceDay(k, x) {
  const c = k.c, rows = [], add = (t, what, shown) => { if (t) rows.push([t, shown || practiceTime(t), what]); };
  const ran = (list, who) => (list || []).forEach(p => add(p[1] || c.started || c.ended, (who || "") + practiceProgram(p[0]) + (p[3] === "not started" ? " could not be started" : " ran" + (p[2] ? " until " + practiceTime(p[2]) : "; its end is " + PRACTICE_NONE) + (p[3] ? ", exit code " + p[3] : ""))));
  add(c.started, "The cycle began. Draw " + k.draw + ", its sealed pool: " + practiceWord(c.grade));
  ran(c.programs);
  if (c.c13) add(c.c13.at, "Chapter 13: " + practiceWord(c.c13.answer) + (c.c13.trigger ? ", " + practiceWord(c.c13.trigger) : "") + (c.c13.why ? ". " + c.c13.why : ""));
  k.requests.forEach(q => {
    add(q.requested, "Request " + q.request + ": " + practiceWord(q.trigger) + (q.why ? ". " + q.why : ""));
    add(q.decided, "WATCHER: " + q.decision + " (" + q.reason + ")");
    ran(q.programs, "For the retrain: ");
    if ((q.switch || []).length) add(q.ended, "The switch, step by step: " + q.switch.map(e => PRACTICE_SWITCH[e] || e).join("; "), "its journal holds no times");
    add(q.ended, "The retrain ended: " + q.result);
  });
  add(c.ended, "The cycle ended: " + practiceWord(c.state) + ", " + c.reason + (c.pool_for ? ". Next draw: " + practiceDraw(c.pool_for) : ""));
  const box = el("details"), what = [k.n >= 0 ? "retrain " + (k.n + 1) + " (" + x.retrains[k.n].answer + ")" : null, c.c13 ? "Chapter 13: " + practiceWord(c.c13.answer) : null]
    .concat(k.requests.filter(q => q.decision !== "approved").map(q => "request " + q.decision + " (" + q.reason + ")"),
      c.state && c.state !== "COMPLETE" ? ["the cycle ended: " + practiceWord(c.state)] : [],
      (c.programs || []).concat(...k.requests.map(q => q.programs || [])).some(p => p[3] !== 0) ? ["a program did not end as usual"] : [], c.missing.length ? ["something is " + PRACTICE_NONE] : []);
  box.appendChild(el("summary", null, "Draw " + k.draw + ": " + what.filter(Boolean).join("; ")));
  rows.sort((a, b) => Date.parse(a[0]) - Date.parse(b[0]));
  if (rows.length) box.appendChild(table(["time (UTC)", "what happened"], rows.map(r => r.slice(1))));
  [c].concat(k.requests).filter(e => e.missing.length).forEach(e => box.appendChild(el("p", "note", practiceMissing(e))));
  return box;
}
function practiceAnswers(cycles) {
  const count = new Map();
  cycles.forEach(k => { const a = k.c.c13 ? practiceWord(k.c.c13.answer) : PRACTICE_NONE; count.set(a, (count.get(a) || 0) + 1); });
  return "Chapter 13's answers in " + cycles.length + " cycles: " + Array.from(count, ([a, n]) => a + " " + n).join(", ") + ".";
}
function practiceTimeline(x) {
  const box = el("div"), cycles = practiceCycles(x), odd = cycles.filter(k => !k.plain), rest = cycles.filter(k => k.plain);
  if (!cycles.length) { box.appendChild(el("p", "note", PRACTICE_NONE + ": this run has no cycle yet")); return box; }
  box.appendChild(el("p", null, practiceAnswers(cycles)));
  odd.forEach(k => { const d = practiceDay(k, x); if (k.n >= 0 || odd.length <= 20) d.setAttribute("open", ""); box.appendChild(d); });
  const d = el("details"), hold = el("div");
  d.appendChild(el("summary", null, "The other " + rest.length + " cycles: Chapter 13 saw no need to act, and the next pool was sealed"));
  d.appendChild(hold);
  d.addEventListener("toggle", () => { if (d.open && !hold.children.length) hold.appendChild(table(["draw", "sealed pool", "began (UTC)", "ended (UTC)", "Chapter 13's reason", "programs"],
    rest.map(k => [k.draw, practiceWord(k.c.grade), practiceTime(k.c.started), practiceTime(k.c.ended), k.c.c13.why || PRACTICE_NONE,
      k.c.programs.map(p => practiceProgram(p[0]) + " " + practiceTime(p[1]).slice(11) + " to " + practiceTime(p[2]).slice(11)).join(", ")]))); });
  if (rest.length) box.appendChild(d);
  return box;
}
function practiceChecks(x) {
  const box = el("div"), cycles = practiceCycles(x), named = cycles.filter(k => !k.c.c13 || k.c.c13.answer !== "no_action_needed");
  box.appendChild(el("p", null, practiceAnswers(cycles)));
  if (named.length) box.appendChild(table(["draw", "time (UTC)", "answer", "trigger", "reason"], named.map(k => { const a = k.c.c13 || {};
    return [k.draw, practiceTime(a.at), practiceWord(a.answer), practiceWord(a.trigger), a.why || (k.c.missing.length ? practiceMissing(k.c) : PRACTICE_NONE)]; })));
  return box;
}
function practiceSearches(x) {
  const box = el("div", "practice-layers");
  Object.entries(x.story.searches).map(([file, q]) => [q.step || file, q]).sort((a, b) => a[0].localeCompare(b[0], "en")).forEach(([step, q]) => {
    const card = el("div", "o2-series-card"), b = q.best;
    card.appendChild(el("h4", null, step));
    box.appendChild(card);
    if (q.missing.length) { card.appendChild(el("p", "note", practiceMissing(q))); return; }
    card.appendChild(el("p", null, "Trials: " + q.trials + (q.ended === q.trials ? "" : ", with a value " + q.ended) + ". " + (b ? "Best value (the " + q.goal + "): " + practiceNum(b.value, 6) + ", trial " + b.trial + "." : "No trial has a value.")));
    if (!b) return;
    card.appendChild(el("p", "note", "Its settings: " + practiceSettings(b.settings)));
    card.appendChild(practiceCurve(q.values.map(v => v[1]), q.values.map(v => v[0]), b.trial, 300, 90));
  });
  return box;
}
function practiceStory(x) {
  const box = el("div"), none = PRACTICE_NONE + " at this import; import the run again";
  box.appendChild(el("h3", null, "The run's story: what was decided, when and why"));
  box.appendChild(x.story ? practiceTimeline(x) : el("p", "note", none));
  box.appendChild(el("h3", null, "What the searches before the first training tried"));
  if (x.story) box.appendChild(el("p", "note", "One point is one trial, numbered from 0; the dashed line marks the best one. Each search has its own scale and its own measure."));
  box.appendChild(x.story ? practiceSearches(x) : el("p", "note", none));
  return box;
}
// The front page: the event timeline and Chapter 13 show the practice runs' records, once there are some; until then they stay as they are.
async function practiceFront(d) {
  const runs = (d.experiments || []).filter(x => x.story && Object.keys(x.story.cycles).length);
  for (const [card, panels, lists] of runs.length ? await Promise.all(cardLoads) : []) panels.forEach((node, i) => {
    const draw = {event_timeline: practiceTimeline, ch13_cycle_history: practiceChecks}[node.dataset.panel], extra = [];
    if (!draw) return;
    node.textContent = "";
    runs.forEach(x => {
      node.appendChild(el("h2", null, (draw === practiceChecks ? "Chapter 13: " : "Event timeline: ") + ((x.progress || {}).label || x.id) + ": synthetic practice draws"));
      part(node, extra, "practice run", () => node.appendChild(draw(x)));
    });
    lists[i] = extra.length ? extra : ["ok"];
    card.querySelector(".card-synthetic").textContent = "PRACTICE RUN";      // the page says: a card marked SYNTHETIC is invented
    cardState(card, lists);
  });
}
async function initPractice() {
  const host = document.getElementById("practice-root");
  let d;
  try {
    const r = await fetch("/api/o2/practice", {cache: "no-store"});
    if (!r.ok) throw new Error("reply " + r.status);
    d = JSON.parse(await r.text());
  } catch (e) {
    if (host) host.appendChild(el("p", "note", "The practice records could not be loaded."));
    return;
  }
  if (!host) return practiceFront(d);
  if (d.error) host.appendChild(el("p", "note", d.error));
  const extra = [];
  (d.experiments || []).forEach(x => {
    const p = x.progress || {}, sec = el("section", "panel practice-run");
    sec.appendChild(el("h2", null, (p.label || x.id) + ": synthetic practice draws"));
    const live = x.retrains.filter(r => r.live).length, refused = x.retrains.filter(r => r.answer === "refused").length;
    sec.appendChild(el("p", null, "So far: draws graded " + (typeof p.draws_graded === "number" ? p.draws_graded : PRACTICE_NONE) +
      (p.planned_draws ? " (planned " + p.planned_draws + ")" : "") + "; finished retrains " + x.retrains.length + ": new model live " + live +
      ", refused " + refused + ", other " + (x.retrains.length - live - refused) + ". Imported " + na(p.imported_at) + "."));
    sec.appendChild(el("p", "note", practiceLimitation(x)));
    (p.left_out || []).forEach(l => sec.appendChild(el("p", "note", "Not shown: " + l.what + ". " + l.reason)));
    part(sec, extra, "retrains", () => sec.appendChild(practiceRetrains(x)));
    part(sec, extra, "story", () => sec.appendChild(practiceStory(x)));
    part(sec, extra, "pools", () => sec.appendChild(practicePools(x)));
    part(sec, extra, "map", () => sec.appendChild(practiceDraws(x)));
    part(sec, extra, "neural nets", () => sec.appendChild(practiceNets(x)));
    part(sec, extra, "attribution", () => sec.appendChild(practiceAttribution(x)));
    sec.appendChild(el("h3", null, "First training"));
    if (x.first) part(sec, extra, "first training", () => sec.appendChild(practiceTraining(x.first.training, x.id + "-first", x, "first")));
    else sec.appendChild(el("p", "note", PRACTICE_NONE + ": see the reason above"));
    x.retrains.forEach((r, i) => {
      const t = el("details");
      t.appendChild(el("summary", null, "Training of retrain " + (i + 1) + " (" + r.answer + ")"));
      part(t, extra, "retrain " + (i + 1), () => t.appendChild(practiceTraining(r.training, x.id + "-retrain-" + r.id, x, "retrain-" + r.id)));
      sec.appendChild(t);
    });
    const names = [x.first && "first training"].concat(x.retrains.map((r, i) => "retrain " + (i + 1))).filter(Boolean);
    sec.appendChild(o2PlainTech("div", "note", (names.length ? names.join(", ") + ": each rests" : "The counts rest") + " on the practice list, " +
      "which was made at the import. It shows that nothing changed since then; it is not fixed in the code.",
      "practice/SHA256SUMS " + d.list.sha256 + "\nsource files: practice/SOURCES_SHA256SUMS.txt " + na(d.list.sources_sha256)));
    host.appendChild(sec);
  });
  (d.excluded || []).forEach(e => host.appendChild(el("p", "note", "Left out: " + e.path + ". " + e.reason)));
  ["historical", "live"].forEach(c => {
    host.appendChild(el("h3", null, "Pools of 20, 100 and 300: class " + c));
    host.appendChild(el("p", "note", "no records imported"));
  });
}

// /training#practice-root: the browser looked for the practice part before it was there, so it is opened once both parts stand.
Promise.allSettled([o2Shown, initPractice()]).then(() => {
  const host = document.getElementById("practice-root");
  if (host && typeof location !== "undefined" && location.hash === "#practice-root") host.scrollIntoView();
});
