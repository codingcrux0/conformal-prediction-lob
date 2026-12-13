"use strict";

// The page works from static files (GitHub Pages): simulations and recorded real-market
// windows. If "api/status" answers, the local server is running and the page also offers
// new seeds, live mode and analysis of the visitor's own data.

// Stamped with the commit id on every GitHub Pages deploy (scripts/stamp_web.py); "dev" when run locally.
const BUILD = "dev";

// GitHub Pages lets browsers keep files for a few minutes, so right after a deploy a visitor can hold
// the old page with this new script. The page names its build in a meta tag; when the two differ, load
// the page once more under a fresh address, which skips the cache. Once per build, so it can never loop.
const STALE = (() => {
  const meta = document.querySelector('meta[name="suretick-build"]');
  if (!meta || meta.content === BUILD) return false;
  try {
    if (sessionStorage.getItem("suretick-reloaded") === BUILD) return false;
    sessionStorage.setItem("suretick-reloaded", BUILD);
  } catch { return false; }
  location.replace(`${location.pathname}?build=${BUILD}${location.hash}`);
  return true;
})();

const NS = "http://www.w3.org/2000/svg";
const ORDER = ["regime_bank", "shift_aware", "ks_retrain", "static"];
const SLOT = { regime_bank: "--s1", shift_aware: "--s2", ks_retrain: "--s3", static: "--s4" };
const DASH = { regime_bank: "", shift_aware: "", ks_retrain: "7 4", static: "1 5" };
const WIDTH = { regime_bank: 2.8, shift_aware: 2, ks_retrain: 2, static: 2.4 };
const SHIFT_NAMES = {
  covariate: "Harmless shift", concept: "Harmful shift", return: "Market recovers", concept2: "Harmful shift returns",
};
const POLICY_SHORT = {
  regime_bank: "Shift-aware + regime memory", shift_aware: "Shift-aware, no memory",
  ks_retrain: "Retrain on every KS alarm", static: "Static",
};
const EVENT_NAMES = {
  alarm_perf: "Performance alarm", alarm_feature: "Input alarm", reweight: "Reweighted the calibration data",
  refit_new: "Retrained and adopted the new model", refit_old: "Retrained, kept the old model", switch: "Switched to a stored model",
};
const SYMBOL_NAMES = {
  btcusdt: "Bitcoin (BTC/USDT)", ethusdt: "Ether (ETH/USDT)", solusdt: "Solana (SOL/USDT)",
  bnbusdt: "BNB (BNB/USDT)", xrpusdt: "XRP (XRP/USDT)", dogeusdt: "Dogecoin (DOGE/USDT)",
};

const $ = (id) => document.getElementById(id);
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const state = {
  view: "sim", data: null, index: [], realIndex: [], scenario: null, real: null,
  focus: "regime_bank", mapMetric: "coverage", charts: [], server: null, uploaded: null,
  live: { timer: null, points: [], count: 0, charts: [], last: null, symbol: null },
};

function svg(tag, attrs = {}, parent) {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (parent) parent.appendChild(node);
  return node;
}
function html(tag, attrs = {}, text) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return node;
}
const pct = (v) => (v == null ? "n/a" : (v * 100).toFixed(1) + "%");
const signed = (v, d = 1) => (v == null ? "n/a" : Math.abs(v) < 0.5 * 10 ** -d ? "0" : (v > 0 ? "+" : "−") + Math.abs(v).toFixed(d));
const color = (p) => css(SLOT[p]);
const sleep = (ms) => new Promise((ok) => setTimeout(ok, ms));

// ---------------------------------------------------------------- charts

function niceStep(raw) {
  const pow = 10 ** Math.floor(Math.log10(raw));
  return [1, 2, 2.5, 5, 10].map((k) => k * pow).find((s) => s >= raw);
}
function niceTicks(lo, hi, n) {
  const step = niceStep((hi - lo) / n), out = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi + 1e-9; t += step) out.push(+t.toFixed(10));
  return out;
}
function minuteLabel(t) {
  return t >= 1 || t === 0 ? `${+t.toFixed(1)} min` : `${Math.round(t * 60)} s`;
}

// One chart: shared crosshair across `group`, a tooltip, optional markers.
function drawChart(host, spec, group) {
  host.querySelector("svg")?.remove();
  const { x, series, domain, fmt, ref, shifts = [], events, label } = spec;
  if (x.length < 2) return null;
  const W = Math.max(host.clientWidth, 320), H = spec.height || 230;
  const m = { l: spec.left || 48, r: 14, t: 22, b: 26 };
  const [y0, y1] = domain;
  const x0 = x[0], x1 = x[x.length - 1];
  const sx = (v) => m.l + ((v - x0) / (x1 - x0)) * (W - m.l - m.r);
  const sy = (v) => H - m.b - ((v - y0) / (y1 - y0)) * (H - m.t - m.b);
  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": label }, host);

  const axis = svg("g", { class: "axis" }, root);
  for (const t of niceTicks(y0, y1, 4)) {
    svg("line", { x1: m.l, x2: W - m.r, y1: sy(t), y2: sy(t), class: "gridline" }, axis);
    svg("text", { x: m.l - 8, y: sy(t) + 4, "text-anchor": "end" }, axis).textContent = fmt.axis(t);
  }
  const xs = niceStep((x1 - x0) / 6);
  for (let t = Math.ceil(x0 / xs) * xs; t <= x1 + 1e-9; t += xs) {
    svg("text", { x: sx(t), y: H - 8, "text-anchor": "middle" }, axis).textContent = minuteLabel(t);
  }
  if (ref != null) svg("line", { x1: m.l, x2: W - m.r, y1: sy(ref), y2: sy(ref), class: "refline" }, root);
  for (const s of shifts) {
    if (s.t < x0 || s.t > x1) continue;
    svg("line", { x1: sx(s.t), x2: sx(s.t), y1: m.t - 4, y2: H - m.b, class: "shiftline" }, root);
    const t = svg("text", { x: sx(s.t) + 4, y: m.t + 6, class: "shiftlabel" }, root);
    t.textContent = SHIFT_NAMES[s.label] || s.label;
  }
  for (const s of [...series].reverse()) {  // first series (ours) is drawn last, so it stays on top
    const d = s.values.map((v, i) => (v == null ? "" : `${i && s.values[i - 1] != null ? "L" : "M"}${sx(x[i]).toFixed(1)},${sy(v).toFixed(1)}`)).join("");
    svg("path", {
      d, fill: "none", stroke: s.color, "stroke-width": s.width || 2, "stroke-dasharray": s.dash || "",
      "stroke-linejoin": "round", "stroke-linecap": "round",
    }, root);
  }
  if (events) drawEvents(root, events, sx, H - m.b - 10, color(state.focus));

  const cross = svg("line", { y1: m.t - 4, y2: H - m.b, class: "cross", visibility: "hidden" }, root);
  const dots = series.map((s) => svg("circle", { r: 4, fill: s.color, stroke: css("--bg"), "stroke-width": 2, visibility: "hidden" }, root));
  const catcher = svg("rect", { x: m.l, y: m.t - 4, width: W - m.l - m.r, height: H - m.t - m.b + 4, fill: "transparent" }, root);
  const chart = {
    setCross(i) {
      if (i >= x.length) return;
      cross.setAttribute("x1", sx(x[i])); cross.setAttribute("x2", sx(x[i])); cross.setAttribute("visibility", "visible");
      dots.forEach((d, k) => {
        const v = series[k].values[i];
        if (v == null) return d.setAttribute("visibility", "hidden");
        d.setAttribute("cx", sx(x[i])); d.setAttribute("cy", sy(v)); d.setAttribute("visibility", "visible");
      });
    },
    hide() {
      cross.setAttribute("visibility", "hidden"); dots.forEach((d) => d.setAttribute("visibility", "hidden"));
    },
    tip(i) {
      const rows = series.map((s) => `<div class="r"><span class="k"><i style="background:${s.color}"></i>${s.name}</span><b>${fmt.tip(s.values[i])}</b></div>`);
      return `<div class="h">${minuteLabel(x[i]).replace(" min", " minutes")} in</div>${rows.join("")}`;
    },
  };
  catcher.addEventListener("mousemove", (e) => {
    const box = root.getBoundingClientRect();
    const px = ((e.clientX - box.left) / box.width) * W;
    const v = x0 + ((px - m.l) / (W - m.l - m.r)) * (x1 - x0);
    let i = 0;  // nearest point (x may be unevenly spaced in live mode)
    while (i < x.length - 1 && x[i + 1] <= v) i++;
    if (i < x.length - 1 && v - x[i] > x[i + 1] - v) i++;
    group.forEach((c) => c && c.setCross(i));
    showTip(chart.tip(i), e.clientX, e.clientY);
  });
  catcher.addEventListener("mouseleave", () => { group.forEach((c) => c && c.hide()); $("tip").hidden = true; });
  return chart;
}

function drawEvents(root, events, sx, yBase, fill) {
  const stroke = css("--muted");
  for (const e of events) {
    const cx = sx(e.t);
    let node;
    if (e.type.startsWith("alarm")) node = svg("line", { x1: cx, x2: cx, y1: yBase - 5, y2: yBase + 5, stroke, "stroke-width": 1.5, opacity: 0.55 }, root);
    else if (e.type === "reweight") node = svg("circle", { cx, cy: yBase, r: 4.5, fill }, root);
    else if (e.type === "switch") node = svg("path", { d: `M${cx},${yBase - 6}L${cx + 6},${yBase}L${cx},${yBase + 6}L${cx - 6},${yBase}Z`, fill }, root);
    else {
      const open = e.type === "refit_old";
      node = svg("path", {
        d: `M${cx},${yBase - 6}L${cx + 6},${yBase + 5}L${cx - 6},${yBase + 5}Z`,
        fill: open ? css("--bg") : fill, stroke: fill, "stroke-width": 2,
      }, root);
    }
    svg("title", {}, node).textContent = `${EVENT_NAMES[e.type]} at minute ${e.t.toFixed(1)}`;
  }
}

function showTip(content, cx, cy) {
  const tip = $("tip");
  tip.innerHTML = content; // built only from numbers and fixed names
  tip.hidden = false;
  const w = tip.offsetWidth, h = tip.offsetHeight;
  tip.style.left = Math.min(cx + 16, window.innerWidth - w - 8) + "px";
  tip.style.top = Math.min(cy + 12, window.innerHeight - h - 8) + "px";
}

// ---------------------------------------------------------------- results (sim, real, your data)

function seriesFor(key) {
  return ORDER.filter((p) => state.data.policies[p]).map((p) => ({
    name: state.data.policies[p].label, color: color(p), dash: DASH[p], width: WIDTH[p],
    values: state.data.policies[p][key],
  }));
}

function render() {
  const d = state.data;
  $("results").hidden = !d;
  if (!d) return;
  $("title").textContent = d.title + (d.scenario !== "real" && d.scenario !== "upload" && d.seed ? ` (seed ${d.seed})` : "");
  $("story").textContent = d.story;
  renderLegend();
  renderScore();
  renderCharts();
  renderTable();
}

function renderLegend() {
  const box = $("legend");
  box.replaceChildren();
  for (const p of ORDER.filter((k) => state.data.policies[k])) {
    const item = html("span");
    const s = svg("svg", { viewBox: "0 0 28 8" });
    svg("line", { x1: 1, x2: 27, y1: 4, y2: 4, stroke: color(p), "stroke-width": WIDTH[p], "stroke-dasharray": DASH[p], "stroke-linecap": "round" }, s);
    item.append(s, document.createTextNode(state.data.policies[p].label));
    box.append(item);
  }
}

function renderScore() {
  const d = state.data, pols = ORDER.filter((p) => d.policies[p]);
  const rows = [
    ["Coverage (the promise is 90%)", (s) => s["all.coverage"], pct, (v) => -Math.abs(v - d.target_coverage)],
    ["Accuracy of the top guess", (s) => s["all.accuracy"], pct, (v) => v],
    ["Accuracy when it commits to one answer", (s) => s["all.nonabstained_accuracy"], pct, (v) => v],
    ["Share of the time it says “not sure”", (s) => s["all.abstention"], pct, null],
    ["Market-maker value (ticks per step)", (s) => s["all.value"], (v) => signed(v, 3), (v) => v],
    ["Retrains / switches to a stored model", (s) => [s.refits, s.head_switches || 0], ([a, b]) => `${a} / ${b}`, null],
  ];
  const t = $("score");
  t.replaceChildren();
  const head = html("tr", {}), thead = html("thead");
  head.append(html("th"));
  for (const p of pols) {
    const th = html("th");
    const sw = html("span", { class: "sw" });
    sw.style.borderTopColor = color(p);
    sw.style.borderTopStyle = DASH[p] ? (p === "static" ? "dotted" : "dashed") : "solid";
    th.append(sw, document.createTextNode(d.policies[p].label));
    head.append(th);
  }
  thead.append(head);
  const body = html("tbody");
  for (const [name, get, fmt, score] of rows) {
    const tr = html("tr");
    tr.append(html("td", {}, name));
    const vals = pols.map((p) => get(d.policies[p].summary));
    const best = score ? Math.max(...vals.map((v) => (v == null ? -Infinity : score(v)))) : null;
    pols.forEach((p, i) => {
      const td = html("td", {}, fmt(vals[i]));
      if (p === "regime_bank" || p === "shift_aware") td.classList.add("ours");
      if (score && vals[i] != null && score(vals[i]) === best) td.classList.add("good");
      tr.append(td);
    });
    body.append(tr);
  }
  t.append(thead, body);
}

function renderCharts() {
  const d = state.data;
  if (!d || $("results").hidden) return;
  const focusEvents = d.policies[state.focus]?.events || [];
  const minCov = Math.min(...ORDER.flatMap((p) => (d.policies[p]?.coverage || [1]).filter((v) => v != null)));
  const specs = [
    ["c-acc", { series: seriesFor("accuracy"), domain: [0, 1], fmt: { axis: (v) => Math.round(v * 100) + "%", tip: pct }, events: focusEvents, label: "Rolling accuracy of each policy over time" }],
    ["c-cov", { series: seriesFor("coverage"), domain: [Math.max(0, Math.floor(minCov * 10) / 10 - 0.05), 1], fmt: { axis: (v) => Math.round(v * 100) + "%", tip: pct }, ref: d.target_coverage, label: "Rolling coverage of each policy against the 90 percent target" }],
  ];
  const val = seriesFor("value"), all = val.flatMap((s) => s.values);
  const lo = Math.min(0, ...all), hi = Math.max(0, ...all), pad = (hi - lo) * 0.06 || 1;
  const top = Math.max(Math.abs(lo), Math.abs(hi));
  const [div, unit] = top >= 1e6 ? [1e6, "M"] : top >= 1e4 ? [1e3, "k"] : [1, ""];
  const axisFmt = (v) => (v === 0 ? "0" : signed(v / div, Math.abs(v / div) < 10 && div > 1 ? 1 : 0) + unit);
  specs.push(["c-val", { series: val, domain: [lo - pad, hi + pad], left: 56, fmt: { axis: axisFmt, tip: (v) => signed(v, 1) + " ticks" }, ref: 0, label: "Cumulative market-maker value of each policy" }]);
  state.charts = [];
  for (const [id, spec] of specs) state.charts.push(drawChart($(id), { ...spec, x: d.x, shifts: d.shifts }, state.charts));
  renderTrustMap();
}

// A contour map of one policy's score. Across: time. Up: how long a stretch the score is averaged over
// (the bottom row is the score itself; higher rows smooth it). Lines join places with the same score, so
// lines that bunch together mark a fast change, and a line that dips under the promise marks a loss of trust.
function trustField(values, x, rows) {
  const n = x.length, dt = (x[n - 1] - x[0]) / (n - 1), maxSpan = (x[n - 1] - x[0]) * 0.25;
  const spans = Array.from({ length: rows }, (_, k) => (k / (rows - 1)) * maxSpan);
  const sum = [0], cnt = [0];
  for (const v of values) { sum.push(sum.at(-1) + (v ?? 0)); cnt.push(cnt.at(-1) + (v == null ? 0 : 1)); }
  const field = spans.map((span) => {
    const w = 1 + Math.round(span / dt);
    return x.map((_, i) => {
      if (i + 1 < w) return NaN;  // the stretch would reach back before the start
      const c = cnt[i + 1] - cnt[i + 1 - w];
      return c ? (sum[i + 1] - sum[i + 1 - w]) / c : NaN;
    });
  });
  return { spans, field };
}

function renderTrustMap() {
  const d = state.data, host = $("mapHost");
  if (!host || !d || !window.SureContour) return;
  const pol = d.policies[state.focus] || d.policies[ORDER.find((p) => d.policies[p])];
  const coverage = state.mapMetric === "coverage", values = pol[state.mapMetric];
  document.querySelectorAll("#mapMetric button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.m === state.mapMetric)));
  if (!values || d.x.length < 30) { host.textContent = "This run is too short to draw a map."; return; }
  const target = d.target_coverage ?? 0.9;
  const { spans, field } = trustField(values, d.x, 25);
  const span = (y) => (y < 0.05 ? "no extra averaging" : `the last ${minuteLabel(y).replace(" min", " minutes")}`);
  const name = coverage ? "Coverage" : "Accuracy";
  SureContour.draw(host, {
    x: d.x, y: spans, field, ref: coverage ? target : null, height: 300,
    tint: coverage ? (z) => (z < target ? [230, 92, 40, Math.min(0.34, 0.05 + (target - z) * 5)] : null) : null,
    fmt: { x: minuteLabel, y: (v) => (v === 0 ? "none" : minuteLabel(v)), z: pct },
    xLabel: "Minutes into the run", yLabel: "Averaged over", label: `Contour map of ${name.toLowerCase()} for ${pol.label}`,
    hint: "Move over the map. Each line joins moments with the same score; point at a line to see what it means.",
    tip: showTip, hideTip: () => { $("tip").hidden = true; },
    explain: ({ x, y, z, level, onLine }) => {
      const v = onLine ? level : z, lines = [];
      if (coverage) {
        lines.push(onLine
          ? `Along this line, the true outcome was inside the model's answer set ${pct(v)} of the time.`
          : `Here the true outcome was inside the answer set ${pct(v)} of the time.`);
        const gap = (v - target) * 100;
        lines.push(Math.abs(gap) < 0.05 ? `That is exactly the ${Math.round(target * 100)}% promise.`
          : gap < 0 ? `That is ${Math.abs(gap).toFixed(1)} points below the ${Math.round(target * 100)}% promise: the model was more sure of itself than it should have been.`
            : `That is ${gap.toFixed(1)} points above the ${Math.round(target * 100)}% promise: the answer sets were honest, even cautious.`);
      } else {
        lines.push(onLine ? `Along this line, the model's top guess was right ${pct(v)} of the time.` : `Here the model's top guess was right ${pct(v)} of the time.`);
      }
      lines.push(`Minute ${x.toFixed(1)}, averaged over ${span(y)}.`);
      const shift = [...(d.shifts || [])].reverse().find((s) => s.t <= x);
      if (shift) lines.push(`${SHIFT_NAMES[shift.label] || shift.label} began at minute ${shift.t.toFixed(1)}, ${(x - shift.t).toFixed(1)} minutes earlier.`);
      const ev = [...(pol.events || [])].reverse().find((e) => e.t <= x && x - e.t <= 5);
      if (ev) lines.push(`Latest reaction: ${EVENT_NAMES[ev.type].toLowerCase()} at minute ${ev.t.toFixed(1)}.`);
      return { title: `${name}${onLine ? " line" : " here"}: ${pct(v)}`, lines };
    },
  });
}

function renderTable() {
  const d = state.data, pols = ORDER.filter((p) => d.policies[p]);
  const t = $("data");
  t.replaceChildren();
  const thead = html("thead"), h1 = html("tr");
  h1.append(html("th", {}, "Minute"));
  for (const p of pols) for (const m of ["accuracy", "coverage", "value"]) h1.append(html("th", {}, `${d.policies[p].label}: ${m}`));
  thead.append(h1);
  const body = html("tbody");
  const every = Math.max(1, Math.round(d.x.length / 40));
  for (let i = every - 1; i < d.x.length; i += every) {
    const tr = html("tr");
    tr.append(html("td", {}, d.x[i].toFixed(1)));
    for (const p of pols) {
      const s = d.policies[p];
      tr.append(html("td", {}, pct(s.accuracy[i])), html("td", {}, pct(s.coverage[i])), html("td", {}, signed(s.value[i], 1)));
    }
    body.append(tr);
  }
  t.append(thead, body);
}

// ---------------------------------------------------------------- views and routing

function setHash(h) { history.replaceState(null, "", "#" + h); }

async function showView(view, arg) {
  state.view = view;
  document.querySelectorAll("#views button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.v === view)));
  for (const v of ["sim", "real", "live", "data"]) $("v-" + v).hidden = v !== view;
  if (view !== "live") stopPolling();
  if (view === "sim") {
    const name = state.index.some((s) => s.scenario === arg) ? arg : state.scenario || state.index[0].scenario;
    await loadScenario(name);
  } else if (view === "real") {
    await showReal(arg);
  } else if (view === "data") {
    state.data = state.uploaded;
    render();
    setHash("data");
  } else {
    state.data = null;
    render();
    showLive(arg);
  }
}

async function loadScenario(name) {
  state.scenario = name;
  setHash("sim/" + name);
  document.querySelectorAll("#tabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.s === name)));
  state.data = await (await fetch(`data/${name}_seed0.json`, { cache: "no-cache" })).json();
  if (state.view === "sim") render();
}

async function showReal(id) {
  $("realEmpty").hidden = state.realIndex.length > 0;
  if (!state.realIndex.length) { state.data = null; render(); setHash("real"); return; }
  const w = state.realIndex.find((r) => r.id === id) || state.realIndex.find((r) => r.id === state.real) || state.realIndex[state.realIndex.length - 1];
  state.real = w.id;
  setHash("real/" + w.id);
  document.querySelectorAll("#realTabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.r === w.id)));
  state.data = await (await fetch(`data/real_${w.id}.json`, { cache: "no-cache" })).json();
  if (state.view === "real") render();
}

function buildTabs() {
  for (const s of state.index) {
    const b = html("button", { role: "tab", "data-s": s.scenario, "aria-selected": "false" }, s.title);
    b.addEventListener("click", () => loadScenario(s.scenario));
    $("tabs").append(b);
  }
  for (const r of state.realIndex) {
    const b = html("button", { role: "tab", "data-r": r.id, "aria-selected": "false" }, r.title);
    b.addEventListener("click", () => showReal(r.id));
    $("realTabs").append(b);
  }
  const focus = $("focus");
  for (const p of ORDER) focus.append(html("option", { value: p }, POLICY_SHORT[p]));
  focus.addEventListener("change", () => { state.focus = focus.value; renderCharts(); });
  document.querySelectorAll("#mapMetric button").forEach((b) => b.addEventListener("click", () => { state.mapMetric = b.dataset.m; renderTrustMap(); }));
  document.querySelectorAll("#views button").forEach((b) => b.addEventListener("click", () => showView(b.dataset.v)));
}

// ---------------------------------------------------------------- server features

async function pollJob(msg, okText) {
  for (;;) {
    await sleep(1500);
    const job = await (await fetch("api/job")).json();
    if (job.state === "done") {
      msg.textContent = okText;
      return await (await fetch("api/result")).json();
    }
    if (job.state === "error") { msg.textContent = "It failed: " + job.error; return null; }
  }
}

function setupRun() {
  const form = $("run");
  form.hidden = false;
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const seed = Number($("seed").value), btn = $("runBtn"), msg = $("runMsg");
    if (!Number.isInteger(seed) || seed < 0 || seed > 10000) { msg.textContent = "Use a whole number from 0 to 10000."; return; }
    btn.disabled = true;
    msg.textContent = "Running. This takes about a minute.";
    const start = await fetch(`api/run?scenario=${encodeURIComponent(state.scenario)}&seed=${seed}`, { method: "POST" });
    if (start.status === 409) msg.textContent = "Another job is running; waiting for it first.";
    else if (!start.ok) { msg.textContent = "Could not start the run."; btn.disabled = false; return; }
    const result = await pollJob(msg, `Showing seed ${seed}.`);
    if (result && state.view === "sim") { state.data = result; render(); }
    btn.disabled = false;
  });
}

function setupUpload() {
  $("upload").hidden = false;
  $("sampleRow").hidden = false;
  $("upload").addEventListener("submit", async (e) => {
    e.preventDefault();
    const file = $("file").files[0], step = $("step").value, btn = $("uploadBtn"), msg = $("uploadMsg");
    if (!file) { msg.textContent = "Choose a CSV file first."; return; }
    btn.disabled = true;
    msg.textContent = "Uploading and checking the file.";
    const q = step ? `?step=${encodeURIComponent(step)}` : "";
    const res = await fetch("api/analyze" + q, { method: "POST", body: file, headers: { "Content-Type": "text/csv" } });
    if (!res.ok && res.status !== 409) {
      const err = await res.json().catch(() => ({}));
      msg.textContent = err.error ? "That file cannot be used: " + err.error + "." : "The upload failed.";
      btn.disabled = false;
      return;
    }
    msg.textContent = res.status === 409 ? "Another job is running; try again in a minute." : "Analysing. This takes about a minute for 30,000 rows.";
    if (res.status !== 409) {
      const result = await pollJob(msg, "Done. Scroll down for the results.");
      if (result) {
        result.title = file.name;
        state.uploaded = result;
        if (state.view === "data") { state.data = result; render(); }
      }
    }
    btn.disabled = false;
  });
}

// ---------------------------------------------------------------- live

function setupLive(status) {
  $("liveForm").hidden = false;
  const sel = $("symbol");
  for (const s of status.symbols) {
    const ready = status.shipped_models.includes(s);
    sel.append(html("option", { value: s }, `${SYMBOL_NAMES[s] || s.toUpperCase()}${ready ? "" : " (learns first, ~14 min)"}`));
  }
  $("liveForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    await startLive(sel.value);
  });
  $("liveStop").addEventListener("click", async () => {
    await fetch("api/live/stop", { method: "POST" });
    stopPolling();
    $("liveStop").disabled = true;
    $("liveMsg").textContent = "Stopped.";
  });
}

async function showLive(arg) {
  setHash("live" + (state.live.symbol ? "/" + state.live.symbol : ""));
  if (!state.server) { $("liveOffline").hidden = false; return; }
  if (arg && SYMBOL_NAMES[arg] && !state.live.timer) { $("symbol").value = arg; startLive(arg); return; }
  if (!state.live.symbol) {  // a market may already be streaming (page reloaded, second tab)
    const s = await (await fetch("api/live/state")).json().catch(() => ({}));
    if (s.symbol && s.status !== "stopped") {
      state.live.symbol = s.symbol;
      $("symbol").value = s.symbol;
      $("liveStop").disabled = false;
      $("livePanel").hidden = false;
      setHash("live/" + s.symbol);
    }
  }
  if (state.live.symbol && !state.live.timer) startPolling();
}

async function startLive(symbol) {
  const res = await fetch(`api/live/start?symbol=${encodeURIComponent(symbol)}`, { method: "POST" });
  if (!res.ok) { $("liveMsg").textContent = "Could not start live mode."; return; }
  if (state.live.symbol !== symbol) { state.live.points = []; state.live.count = 0; }
  state.live.symbol = symbol;
  setHash("live/" + symbol);
  $("liveStop").disabled = false;
  $("livePanel").hidden = false;
  startPolling();
}

function startPolling() {
  stopPolling();
  const tick = async () => {
    try {
      const r = await fetch(`api/live/state?since=${state.live.count}`);
      renderLive(await r.json());
    } catch { $("liveMsg").textContent = "Lost contact with the app. Is SureTick still running?"; }
  };
  tick();
  state.live.timer = setInterval(tick, 1000);
}
function stopPolling() { clearInterval(state.live.timer); state.live.timer = null; }

function renderLive(s) {
  const L = state.live;
  if (s.status === "stopped") { stopPolling(); return; }
  if (s.series_count != null && s.series_count < L.count) { L.points = []; L.count = 0; }  // restarted
  if (s.series?.length) {
    L.points.push(...s.series);
    if (L.points.length > 3600) L.points.splice(0, L.points.length - 3600);
    L.count = s.series_count;
  }
  L.last = s;
  $("liveMsg").textContent = s.message || "";
  const sp = s.spread_ticks;
  $("liveMarket").textContent = `${SYMBOL_NAMES[s.symbol] || s.symbol} · spread ${sp == null ? "n/a" : sp + (sp === 1 ? " tick" : " ticks")}`;
  $("livePrice").textContent = s.mid != null ? s.mid.toLocaleString(undefined, { maximumFractionDigits: 6 }) : "Waiting for data";

  const chips = $("liveChips");
  chips.replaceChildren();
  const f = s.forecast;
  ["down", "flat", "up"].forEach((name, k) => {
    const chip = html("span", { class: "chip" + (f && f.set.includes(name) ? " in" : "") });
    chip.append(html("b", {}, { down: "Down", flat: "Flat", up: "Up" }[name]), html("small", {}, f ? Math.round(f.probs[k] * 100) + "%" : "–"));
    chips.append(chip);
  });
  const prog = $("liveProgress");
  prog.hidden = !s.learning;
  if (s.learning) {
    prog.firstElementChild.style.width = Math.round((s.progress || 0) * 100) + "%";
    $("liveVerdict").textContent = `Learning this market before forecasting: ${Math.round((s.progress || 0) * 100)}%`;
  } else if (f) {
    const call = (g) => (g === "flat" ? "stay flat" : `go ${g}`);
    $("liveVerdict").textContent = f.abstain
      ? `Not sure: the top guess (${f.guess}) is not confident enough to act on. Answer set {${f.set.join(", ")}}.`
      : `Confident: the price will ${call(f.guess)}. Answer set {${f.set.join(", ")}}.`;
  } else {
    $("liveVerdict").textContent = "Reading the first seconds of the order book.";
  }

  const tiles = [
    ["Coverage since start", pct(s.coverage), "The promise is 90%"],
    ["Accuracy of the top guess", pct(s.accuracy), `${(s.matured || 0).toLocaleString()} forecasts checked`],
    ["Accuracy when it commits", pct(s.commit_accuracy), `Says “not sure” ${pct(s.abstention)} of the time`],
    ["Market-maker value", s.value_per_step == null ? "n/a" : signed(s.value_per_step, 3), "Ticks per step (a toy score)"],
    ["Model in use", s.model || "None yet", `${(s.models || []).length} stored${s.training ? " · training a new one" : ""}`],
  ];
  const box = $("liveTiles");
  box.replaceChildren();
  for (const [k, v, sub] of tiles) {
    const tile = html("div", { class: "tile" });
    tile.append(html("span", { class: "k" }, k), html("b", { class: v.length > 12 ? "text" : "" }, v), html("small", {}, sub));
    box.append(tile);
  }

  const log = $("liveLog");
  log.replaceChildren();
  const events = (s.events || []).filter((e) => e.type !== "refit_start" || s.training).slice(-12).reverse();
  if (!events.length) log.append(html("li", { class: "muted" }, "Nothing yet. Alarms, retraining and model switches appear here."));
  for (const e of events) log.append(html("li", {}, `${e.utc} UTC  ${e.text}`));
  renderLivePanels(s);
  renderLiveCharts();
}

const num = (v, d = 0) => (v == null ? "n/a" : Number(v).toLocaleString(undefined, { minimumFractionDigits: d, maximumFractionDigits: d }));
const clock = (sec) => `${Math.floor(sec / 60)} min ${String(Math.floor(sec % 60)).padStart(2, "0")} s`;

function renderLivePanels(s) {
  // order book ladder: far ask at the top, best bid just under the mid line
  const book = $("pBook"), b = s.book;
  book.replaceChildren();
  if (b) {
    const most = Math.max(...b.bids.map((r) => r[1]), ...b.asks.map((r) => r[1]), 1e-12);
    const digits = Math.max(0, Math.min(6, 2 - Math.floor(Math.log10(Math.abs(s.mid || 1) * 1e-4))));
    const side = (rows, hue) => rows.map(([px, sz]) => {
      const row = html("div", { class: "row" });
      const bar = html("i"); bar.style.width = (sz / most) * 100 + "%"; bar.style.background = css(hue);
      row.append(bar, html("span", {}, px.toFixed(digits)), html("span", {}, num(sz, sz >= 100 ? 0 : sz >= 10 ? 1 : sz >= 1 ? 2 : 4)));
      return row;
    });
    const ladder = html("div", { class: "ladder" });
    ladder.append(...side([...b.asks].reverse(), "--s2"), html("div", { class: "mid" }, `mid ${s.mid?.toFixed(digits)} · imbalance ${signed(b.imbalance, 2)}`), ...side(b.bids, "--s1"));
    book.append(ladder);
  } else book.textContent = "Waiting for data";

  // confusion matrix: rows are what happened, columns the model's top guess
  const conf = $("pConf"), C = s.confusion || [];
  conf.replaceChildren();
  const total = C.flat().reduce((a, v) => a + v, 0);
  if (total) {
    const names = ["Down", "Flat", "Up"];
    const t = html("table", { class: "conf" });
    const head = html("tr"); head.append(html("th", {}, ""), ...names.map((n) => html("th", {}, "Guess " + n.toLowerCase()))); t.append(head);
    C.forEach((row, i) => {
      const sum = row.reduce((a, v) => a + v, 0) || 1, tr = html("tr");
      tr.append(html("th", {}, "Was " + names[i].toLowerCase()));
      row.forEach((v, j) => {
        const td = html("td", { class: i === j ? "hit" : "" });
        td.style.setProperty("--p", v / sum);
        td.append(document.createTextNode(num(v)), html("small", {}, pct(v / sum)));
        tr.append(td);
      });
      t.append(tr);
    });
    conf.append(t, html("p", { class: "note" }, "Each row adds to 100% of what really happened. The diagonal is a correct top guess."));
  } else conf.textContent = "Fills in once forecasts have been checked.";

  // answer-set sizes
  const sizes = $("pSizes"), Z = s.set_sizes || [], tot = Z.reduce((a, v) => a + v, 0);
  sizes.replaceChildren();
  if (tot) {
    const bars = html("div", { class: "bars" });
    [[1, "1 answer: confident"], [2, "2 answers: not sure"], [3, "3 answers: no idea"], [0, "0 answers: nothing fits"]].forEach(([k, label]) => {
      const bar = html("div", { class: "bar" }), line = html("b"), fill = html("span", { class: k === 1 ? "" : "hollow" });
      line.append(html("em", { style: "font-style:normal" }, label), html("em", { style: "font-style:normal" }, `${num(Z[k])} · ${pct(Z[k] / tot)}`));
      fill.style.width = (Z[k] / tot) * 100 + "%";
      bar.append(line, fill); bars.append(bar);
    });
    sizes.append(bars);
  } else sizes.textContent = "Fills in once forecasts have been checked.";

  // numbers behind it all
  const m = s.monitors || {}, lat = s.latency_ms, k = s.counts || {};
  const share = C.length ? C.map((r) => r.reduce((a, v) => a + v, 0)) : [];
  const rows = [
    ["Stream time", clock(s.seconds || 0)],
    ["Snapshots processed", num(s.steps)],
    ["Forecasts checked", num(s.matured)],
    ["Coverage (promise 90%)", pct(s.coverage)],
    ["Coverage level now (alpha)", s.alpha_t == null ? "n/a" : s.alpha_t.toFixed(3)],
    ["Top-guess accuracy", pct(s.accuracy)],
    ["Accuracy when it commits", pct(s.commit_accuracy)],
    ["Commit promise", m.commit_target == null ? "n/a" : `Right ≥ ${pct(m.commit_target)}`],
    ["Confidence needed to commit", m.commit_threshold == null ? "Not committing yet" : pct(m.commit_threshold)],
    ["“Not sure” share", pct(s.abstention)],
    ["Price went down / flat / up", tot ? share.map((v) => pct(v / total)).join(" · ") : "n/a"],
    ["Flat band (ticks)", s.theta == null ? "n/a" : String(s.theta)],
    ["Whole-step time (mean)", lat ? lat.mean.toFixed(2) + " ms" : "n/a"],
    ["Whole-step time (99th pct)", lat ? lat.p99.toFixed(2) + " ms" : "n/a"],
    ["Input monitor (KS)", m.ks == null ? "n/a" : `${m.ks.toFixed(3)} of ${m.ks_limit.toFixed(3)}`],
    ["Error monitor (CUSUM)", m.cusum == null ? "n/a" : `${m.cusum.toFixed(1)} of ${m.cusum_limit.toFixed(1)}`],
    ["Calibration set", m.calibration_size == null ? "n/a" : `${num(m.calibration_size)} rows`],
    ["Effective calibration size", m.effective_size == null ? "n/a" : num(m.effective_size, 0)],
    ["Calibration reweighted", m.reweighted ? "Yes" : "No"],
    ["Input alarms", num(k.alarm_feature || 0)],
    ["Error alarms", num(k.alarm_perf || 0)],
    ["Reweights", num(k.reweight || 0)],
    ["Retrains adopted", num(k.refit_new || 0)],
    ["Retrains rejected", num(k.refit_old || 0)],
    ["Switches to stored models", num(k.switch || 0)],
    ["Models stored", num((s.models || []).length)],
  ];
  const dl = $("liveStats");
  dl.replaceChildren();
  for (const [name, val] of rows) {
    const d = html("div"); d.append(html("dt", {}, name), html("dd", {}, val)); dl.append(d);
  }
}

function renderLiveCharts() {
  const pts = state.live.points, s = state.live.last;
  if (!s || pts.length < 2) return;
  const x = pts.map((p) => p.s / 60);
  const group = [];
  const rate = [
    { name: "Coverage", color: css("--s1"), width: 2.4, values: pts.map((p) => p.cov) },
    { name: "Accuracy", color: css("--s2"), width: 2, dash: "7 4", values: pts.map((p) => p.acc) },
  ];
  group.push(drawChart($("l-rate"), { x, series: rate, domain: [0, 1], ref: s.target_coverage, fmt: { axis: (v) => Math.round(v * 100) + "%", tip: pct }, label: "Live coverage and accuracy over the last minute", height: 200 }, group));
  const mids = pts.map((p) => p.mid).filter((v) => v != null);
  if (mids.length > 1) {
    let lo = Math.min(...mids), hi = Math.max(...mids);
    const pad = (hi - lo) * 0.08 || Math.abs(hi) * 1e-4 || 1;
    lo -= pad; hi += pad;
    const digits = Math.max(0, 2 - Math.floor(Math.log10(Math.max(hi - lo, 1e-9))));
    group.push(drawChart($("l-price"), { x, series: [{ name: "Mid price", color: css("--s1"), values: pts.map((p) => p.mid) }], domain: [lo, hi], left: 72, fmt: { axis: (v) => v.toFixed(Math.min(digits, 6)), tip: (v) => (v == null ? "n/a" : v.toFixed(Math.min(digits + 1, 6))) }, label: "Live mid price", height: 180 }, group));
  }
  const at = (id, o) => group.push(drawChart($(id), { x, height: 170, ...o }, group));
  const vals = pts.map((p) => p.value);
  const vlo = Math.min(0, ...vals), vhi = Math.max(0, ...vals), vpad = (vhi - vlo) * 0.08 || 1;
  at("l-value", { series: [{ name: "Market-maker value", color: css("--s1"), values: vals }], domain: [vlo - vpad, vhi + vpad], ref: 0, left: 56, fmt: { axis: (v) => (v === 0 ? "0" : signed(v, Math.abs(vhi - vlo) < 20 ? 1 : 0)), tip: (v) => signed(v, 1) + " ticks" }, label: "Live cumulative market-maker value" });
  at("l-abst", { series: [{ name: "Not sure", color: css("--s2"), values: pts.map((p) => p.abst) }], domain: [0, 1], fmt: { axis: (v) => Math.round(v * 100) + "%", tip: pct }, label: "Live share of forecasts where the model abstains" });
  at("l-size", { series: [{ name: "Average answers", color: css("--s3"), values: pts.map((p) => p.size) }], domain: [0, 3], ref: 1, fmt: { axis: (v) => String(v), tip: (v) => (v == null ? "n/a" : v.toFixed(2)) }, label: "Live average answer set size" });
  const mon = [
    { name: "Input monitor", color: css("--s1"), values: pts.map((p) => p.ks) },
    { name: "Error monitor", color: css("--s2"), dash: "7 4", values: pts.map((p) => p.cusum) },
  ];
  const mtop = Math.max(1.2, ...mon.flatMap((m) => m.values.filter((v) => v != null)));
  at("l-mon", { series: mon, domain: [0, Math.ceil(mtop * 5) / 5], ref: 1, fmt: { axis: (v) => Math.round(v * 100) + "%", tip: (v) => (v == null ? "n/a" : Math.round(v * 100) + "% of alarm level") }, label: "Live monitor levels as a share of their alarm thresholds" });
  const sprd = pts.map((p) => p.spread);
  at("l-spread", { series: [{ name: "Spread", color: css("--s4"), values: sprd }], domain: [0, Math.max(2, Math.ceil(Math.max(...sprd.filter((v) => v != null)) * 1.2))], fmt: { axis: (v) => String(v), tip: (v) => (v == null ? "n/a" : v + (v === 1 ? " tick" : " ticks")) }, label: "Live bid-ask spread in ticks" });
  at("l-imb", { series: [{ name: "Imbalance", color: css("--s1"), values: pts.map((p) => p.imb) }], domain: [-1, 1], ref: 0, fmt: { axis: (v) => signed(v, 1), tip: (v) => signed(v, 2) }, label: "Live order book imbalance" });
  state.live.charts = group;
}

// ---------------------------------------------------------------- start

async function detectServer() {
  try {
    const r = await fetch("api/status");
    if (!r.ok) return null;
    const s = await r.json();
    return s.live === true ? s : null;
  } catch { return null; }
}

// The installed app says which version it is, and when PyPI has a newer one how to get it.
function showVersion(s) {
  if (s.version) { $("ver").textContent = `Version ${s.version}`; $("ver").hidden = false; }
  let dismissed = false;
  try { dismissed = sessionStorage.getItem("suretick-update-dismissed") === s.update; } catch { /* private mode */ }
  if (!s.update || dismissed) return;
  $("updateMsg").textContent = `Version ${s.update} is available, and you have ${s.version}. To update, run: pip install -U suretick`;
  $("updateBar").hidden = false;
  $("updateClose").addEventListener("click", () => {
    $("updateBar").hidden = true;
    try { sessionStorage.setItem("suretick-update-dismissed", s.update); } catch { /* private mode */ }
  });
}

async function main() {
  const [index, realIndex] = await Promise.all([
    fetch("data/index.json", { cache: "no-cache" }).then((r) => r.json()),
    fetch("data/real_index.json", { cache: "no-cache" }).then((r) => (r.ok ? r.json() : [])).catch(() => []),
  ]);
  state.index = index;
  state.realIndex = realIndex;
  buildTabs();
  state.server = await detectServer();
  if (state.server) {
    showVersion(state.server);
    $("install").hidden = true;  // the judges are looking at the installed app
    document.querySelector('.top nav a[href="#install"]').hidden = true;
    setupRun();
    setupUpload();
    setupLive(state.server);
  } else {
    $("dataOffline").hidden = false;
  }
  let started = false;
  const route = async () => {
    const [view, arg] = location.hash.slice(1).split("/");
    if (["sim", "real", "live", "data"].includes(view)) await showView(view, arg);
    else if (started) return;  // #about, #install: plain page anchors
    else await showView("sim", view);  // old links: #recurring
  };
  await route();
  started = true;
  addEventListener("hashchange", route);  // the start buttons, back and forward
  let timer;
  const redraw = () => { renderCharts(); renderLiveCharts(); };
  new ResizeObserver(() => { clearTimeout(timer); timer = setTimeout(redraw, 120); }).observe(document.querySelector("main"));
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { render(); renderLiveCharts(); });
}
if (!STALE) main();
