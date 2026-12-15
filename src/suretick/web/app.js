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
const TRUST_WAYS = [
  { key: "trust", name: "Trust layer", slot: "--s1", dash: "", width: 2.8 },
  { key: "commit", name: "Commit rule alone", slot: "--s3", dash: "7 4", width: 2 },
  { key: "every", name: "Act on every forecast", slot: "--s4", dash: "1 5", width: 2.4 },
];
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
  reqId: 0, view: "sim", data: null, index: [], realIndex: [], scenario: null, real: null,
  focus: "regime_bank", mapMetric: "coverage", priceKind: "candles", priceBucket: 5, pxKind: "candles", pxGroup: 3, pxCalls: true, priceCalls: true, charts: [], server: null, uploaded: null,
  live: { timer: null, points: [], count: 0, charts: [], last: null, symbol: null, since: 0, gen: 0, stopped: false, tab: "market", zoom: { y: 1, n: 60, volH: 56, end: null }, view: null },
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
const setText = (node, text) => { if (node.textContent !== text) node.textContent = text; };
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

// Live charts take a new point about once a second. Instead of jumping, the newest stretch grows from the
// previous point to the new one over the time since the last update, so the line keeps moving all the time.
const tweening = new Set();
let tweenFrame = 0;
function paintTails(host, now) {
  const a = host._tail, f = a.dur ? Math.min(1, (now - a.t0) / a.dur) : 1;
  for (const g of a.segs) {
    const xi = g.xa + (g.xb - g.xa) * f;
    if (g.kind === "line") {
      g.el.setAttribute("d", `M${g.xa.toFixed(1)},${g.ya.toFixed(1)}L${xi.toFixed(1)},${(g.ya + (g.yb - g.ya) * f).toFixed(1)}`);
    } else {
      const top = g.ta + (g.tb - g.ta) * f, low = g.la + (g.lb - g.la) * f;
      g.el.setAttribute("d", `M${g.xa.toFixed(1)},${g.ta.toFixed(1)}L${xi.toFixed(1)},${top.toFixed(1)}L${xi.toFixed(1)},${low.toFixed(1)}L${g.xa.toFixed(1)},${g.la.toFixed(1)}Z`);
    }
  }
  return f >= 1;
}
function tweenTails(now) {
  for (const host of tweening) if (paintTails(host, now) || !host.isConnected) tweening.delete(host);
  tweenFrame = tweening.size ? requestAnimationFrame(tweenTails) : 0;
}
function startTail(host, segs) {
  const now = performance.now(), gap = host._drawn ? now - host._drawn : 1000;
  host._drawn = now;
  const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
  host._tail = { t0: now, dur: calm ? 0 : Math.min(1500, Math.max(400, gap)), segs };
  paintTails(host, now);
  if (calm || !segs.length) { tweening.delete(host); return; }
  tweening.add(host);
  if (!tweenFrame) tweenFrame = requestAnimationFrame(tweenTails);
}

// One chart: shared crosshair across `group`, a tooltip, optional markers.
function drawChart(host, spec, group) {
  const { x, series, domain, fmt, ref, shifts = [], events, label, bands = [], extraTip } = spec;
  if (x.length < 2) { host.querySelector(":scope > svg")?.remove(); return null; }
  // A live chart keeps its <svg> element and only has its contents swapped, so nothing is removed from the page
  // (no layout shift, no new compositing layer) and the picture never flashes between two updates.
  let reuse = spec.still && host._svg && host._svg.parentNode === host ? host._svg : null;
  if (!reuse) host.querySelector(":scope > svg")?.remove();
  const W = Math.max(host.clientWidth, 320), H = spec.height || 230;
  const m = { l: spec.left || 48, r: 14, t: 22, b: 26 };
  const [y0, y1] = domain;
  const [x0, x1] = spec.xDomain || [x[0], x[x.length - 1]];  // live charts fix the window so old points stay put
  const sx = (v) => m.l + ((v - x0) / (x1 - x0)) * (W - m.l - m.r);
  const sy = (v) => H - m.b - ((v - y0) / (y1 - y0)) * (H - m.t - m.b);
  const root = reuse || svg("svg", { role: "img" }, host);
  if (reuse) root.replaceChildren();
  root.setAttribute("viewBox", `0 0 ${W} ${H}`); root.setAttribute("aria-label", label);
  if (spec.still) host._svg = root;
  const segs = [];  // the newest stretch of a live line or area, drawn growing frame by frame (see tweenTails)
  const tail = !!spec.still && x.length > 2, last = x.length - 1;
  if (spec.still || document.documentElement.dataset.redraw) { root.style.animation = "none"; root.dataset.still = "1"; }  // a live chart or a rebuild: no fade-in

  const axis = svg("g", { class: "axis" }, root);
  for (const t of niceTicks(y0, y1, 4)) {
    svg("line", { x1: m.l, x2: W - m.r, y1: sy(t), y2: sy(t), class: "gridline" }, axis);
    svg("text", { x: m.l - 8, y: sy(t) + 4, "text-anchor": "end" }, axis).textContent = fmt.axis(t);
  }
  const xs = niceStep((x1 - x0) / 6);
  for (let t = Math.ceil(x0 / xs) * xs; t <= x1 + 1e-9; t += xs) {
    svg("text", { x: sx(t), y: H - 8, "text-anchor": "middle" }, axis).textContent = minuteLabel(t);
  }
  for (const b of bands) {  // shaded stretches (the trust layer standing down, or running a remapped model)
    const bx = sx(b.from), bw = Math.max(sx(b.to) - bx, 1);
    svg("rect", { x: bx, y: m.t - 4, width: bw, height: H - m.b - m.t + 4, class: `band band-${b.kind}` }, root);
    if (bw > 64) svg("text", { x: bx + 5, y: H - m.b - 6, class: "bandlabel" }, root).textContent = b.kind === "stand" ? "Standing down" : "Remapped";
  }
  if (ref != null) svg("line", { x1: m.l, x2: W - m.r, y1: sy(ref), y2: sy(ref), class: "refline" }, root);
  for (const s of shifts) {
    if (s.t < x0 || s.t > x1) continue;
    svg("line", { x1: sx(s.t), x2: sx(s.t), y1: m.t - 4, y2: H - m.b, class: "shiftline" }, root);
    const t = svg("text", { x: sx(s.t) + 4, y: m.t + 6, class: "shiftlabel" }, root);
    t.textContent = SHIFT_NAMES[s.label] || s.label;
  }
  if (spec.stack) {  // filled areas piled on a zero baseline: the layers add up to the whole
    const rows = x.map((_, i) => i).filter((i) => series.every((s) => s.values[i] != null));
    const grow = tail && rows.includes(last) && rows.includes(last - 1);
    const drawn = grow ? rows.filter((i) => i !== last) : rows;
    let lower = x.map(() => 0);
    for (const s of series) {
      const upper = lower.map((l, i) => l + (s.values[i] ?? 0));
      const look = { fill: s.color, "fill-opacity": 0.85, stroke: css("--bg"), "stroke-width": 1, "stroke-linejoin": "round" };
      if (drawn.length > 1) {
        const top = drawn.map((i, n) => `${n ? "L" : "M"}${sx(x[i]).toFixed(1)},${sy(upper[i]).toFixed(1)}`).join("");
        const base = [...drawn].reverse().map((i) => `L${sx(x[i]).toFixed(1)},${sy(lower[i]).toFixed(1)}`).join("");
        svg("path", { d: `${top}${base}Z`, ...look }, root);
      }
      if (grow) {
        const el = svg("path", { d: "", ...look }, root);
        segs.push({ kind: "area", el, xa: sx(x[last - 1]), xb: sx(x[last]), ta: sy(upper[last - 1]), tb: sy(upper[last]), la: sy(lower[last - 1]), lb: sy(lower[last]) });
      }
      lower = upper;
    }
  } else for (const s of [...series].reverse()) {  // first series (ours) is drawn last, so it stays on top
    const upto = tail ? last : x.length;
    const d = s.values.slice(0, upto).map((v, i) => (v == null ? "" : `${i && s.values[i - 1] != null ? "L" : "M"}${sx(x[i]).toFixed(1)},${sy(v).toFixed(1)}`)).join("");
    const look = { fill: "none", stroke: s.color, "stroke-width": s.width || 2, "stroke-dasharray": s.dash || "", "stroke-linejoin": "round", "stroke-linecap": "round" };
    svg("path", { d, ...look }, root);
    if (tail && s.values[last - 1] != null && s.values[last] != null) {
      const el = svg("path", { d: "", ...look }, root);
      segs.push({ kind: "line", el, xa: sx(x[last - 1]), ya: sy(s.values[last - 1]), xb: sx(x[last]), yb: sy(s.values[last]) });
    }
  }
  if (tail) startTail(host, segs);
  if (events) drawEvents(root, events, sx, H - m.b - 10, color(state.focus));

  const cross = svg("line", { y1: m.t - 4, y2: H - m.b, class: "cross", visibility: "hidden" }, root);
  const dots = (spec.stack ? [] : series).map((s) => svg("circle", { r: 4, fill: s.color, stroke: css("--bg"), "stroke-width": 2, visibility: "hidden" }, root));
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
      if (extraTip) rows.push(extraTip(i));
      return `<div class="h">${minuteLabel(x[i]).replace(" min", " minutes")} in</div>${rows.join("")}`;
    },
  };
  const hover = (cx, cy) => {
    const box = root.getBoundingClientRect();
    const px = ((cx - box.left) / box.width) * W;
    const v = x0 + ((px - m.l) / (W - m.l - m.r)) * (x1 - x0);
    let i = 0;  // nearest point (x may be unevenly spaced in live mode)
    while (i < x.length - 1 && x[i + 1] <= v) i++;
    if (i < x.length - 1 && v - x[i] > x[i + 1] - v) i++;
    group.forEach((c) => c && c.setCross(i));
    showTip(chart.tip(i), cx, cy);
  };
  catcher.addEventListener("mousemove", (e) => { host._hv = [e.clientX, e.clientY]; hover(e.clientX, e.clientY); });
  catcher.addEventListener("mouseleave", () => { host._hv = null; group.forEach((c) => c && c.hide()); $("tip").hidden = true; });
  chart.replay = () => keepHover(host, catcher, hover);
  return chart;
}

// A live chart is rebuilt every second; if the pointer is still over it, show the crosshair and tip again.
function keepHover(host, area, hover) {
  const p = host._hv;
  if (!p) return;
  const r = area.getBoundingClientRect();
  if (p[0] < r.left || p[0] > r.right || p[1] < r.top || p[1] > r.bottom) { host._hv = null; $("tip").hidden = true; return; }
  hover(p[0], p[1]);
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
  const val = seriesFor("value"), vs = valueScale(val.flatMap((s) => s.values));
  specs.push(["c-val", { series: val, domain: vs.domain, left: 56, fmt: { axis: vs.axis, tip: (v) => signed(v, 1) + " ticks" }, ref: 0, label: "Cumulative market-maker value of each policy" }]);
  const tr = d.trust;
  $("c-trust").hidden = !tr;
  if (tr) {
    const ways = TRUST_WAYS.map((w) => ({ name: w.name, color: css(w.slot), dash: w.dash, width: w.width, values: tr.ways[w.key] }));
    const ts = valueScale(ways.flatMap((w) => w.values));
    const bands = [];
    for (let i = 0; i < tr.state.length; i++) {
      if (!tr.state[i]) continue;
      let j = i;
      while (j + 1 < tr.state.length && tr.state[j + 1] === tr.state[i]) j++;
      bands.push({ from: d.x[i], to: d.x[Math.min(j + 1, d.x.length - 1)], kind: tr.state[i] === 1 ? "stand" : "adapt" });
      i = j;
    }
    const stateName = ["Trusted", "Standing down", "Remapped to the new market"];
    specs.push(["c-trust", {
      series: ways, domain: ts.domain, left: 56, bands, ref: 0,
      fmt: { axis: ts.axis, tip: (v) => signed(v, 1) + " ticks" },
      extraTip: (i) => `<div class="r"><span class="k">Trust layer is</span><b>${stateName[tr.state[i]]}</b></div>`,
      label: "Cumulative value when acting on every forecast, on the commit rule, or on the trust layer",
    }]);
    renderTrustLegend(ways);
  }
  state.charts = [];
  for (const [id, spec] of specs) state.charts.push(drawChart($(id), { ...spec, x: d.x, shifts: d.shifts }, state.charts));
  renderPrice();
  renderTrustMap();
}

// The market as candles, with what the chosen policy's model forecast at the end of each candle drawn on top.
// The page ships the price as one open/high/low/close per chart point; candles group a few of them.
const CALL_NAMES = { "-1": "Going down", 0: "Staying flat", 1: "Going up" };
function renderPrice() {
  const d = state.data, box = $("c-price");
  box.hidden = !d?.price;
  if (!d?.price) return;
  const pol = d.policies[state.focus] || d.policies[ORDER.find((p) => d.policies[p])];
  const n = d.x.length, bm = d.x[1] - d.x[0];
  // A long recording, or a narrow screen, would give hair-thin candles with no room for the forecast
  // triangles: step up to a longer candle until each one has about 6 px.
  const room = Math.max(30, Math.floor(($("c-price").clientWidth - 90) / 6));
  let k = state.pxGroup;
  for (const g of [1, 3, 6, 12, 60]) if (g > k && Math.ceil(n / k) > room) k = g;
  const candles = [], marks = [];
  for (let i = 0; i < n; i += k) {
    const j = Math.min(i + k, n) - 1, hs = d.price.h.slice(i, j + 1), ls = d.price.l.slice(i, j + 1);
    const o = d.price.o[i], c = d.price.c[j];
    if (o == null || c == null) continue;
    // A slice with no highs or lows still has its open and close, so the candle is never infinite.
    candles.push({ t: d.x[i] - bm, o, c, h: Math.max(o, c, ...hs.filter((v) => v != null)), l: Math.min(o, c, ...ls.filter((v) => v != null)), n: j - i + 1 });
    marks.push({ call: pol.call[j], hit: pol.hit[j], sure: pol.sure[j] });
  }
  if (candles.length < 2) { box.hidden = true; return; }
  const lo = Math.min(...candles.map((c) => c.l)), hi = Math.max(...candles.map((c) => c.h));
  const digits = Math.min(6, Math.max(0, 2 - Math.floor(Math.log10(Math.max(hi - lo, 1e-9)))));
  document.querySelectorAll("#pxKind button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.k === state.pxKind)));
  document.querySelectorAll("#pxBucket button").forEach((b) => b.setAttribute("aria-pressed", String(+b.dataset.n === k)));
  $("pxBucket").hidden = state.pxKind !== "candles";
  $("pxCalls").checked = state.pxCalls;
  const fmt = (v) => (v == null ? "n/a" : v.toFixed(digits)), tipFmt = (v) => (v == null ? "n/a" : v.toFixed(Math.min(digits + 1, 6)));
  SureCandles.draw($("c-price"), {
    candles, kind: state.pxKind, fmt, xFmt: minuteLabel, step: k * bm, minSlots: 1,
    marks: state.pxCalls && state.pxKind === "candles" ? marks : [],
    shifts: (d.shifts || []).map((s) => ({ t: s.t, name: SHIFT_NAMES[s.label] || s.label })),
    up: css("--s3"), down: css("--s2"), label: "Mid price as candlesticks with the model's forecasts", height: 300,
    tip: showTip, hideTip: () => { $("tip").hidden = true; },
    extraTip: (i) => {
      const f = marks[i];
      return `<div class="r"><span class="k">Forecast then</span><b>${CALL_NAMES[f.call]}${f.sure ? "" : ", not sure"}</b></div>` +
        `<div class="r"><span class="k">It was</span><b>${f.hit ? "right" : "wrong"}</b></div>`;
    },
  });
  const calls = pol.call.map((c, i) => [c, pol.hit[i], pol.sure[i]]).filter(([c]) => c !== 0);
  const right = calls.filter(([, h]) => h).length, sure = calls.filter(([, , s]) => s), sureRight = sure.filter(([, h]) => h).length;
  const rate = (a, b) => (b ? Math.round((a / b) * 100) + "%" : "n/a");
  $("pxScore").replaceChildren(
    html("span", {}, `${pol.label}: ${right} of ${calls.length} up or down forecasts were right (${rate(right, calls.length)})`),
    html("span", {}, `${sureRight} of ${sure.length} when it was sure (${rate(sureRight, sure.length)})`),
  );
}

function valueScale(all) {
  const lo = Math.min(0, ...all), hi = Math.max(0, ...all), pad = (hi - lo) * 0.06 || 1;
  const top = Math.max(Math.abs(lo), Math.abs(hi));
  const [div, unit] = top >= 1e6 ? [1e6, "M"] : top >= 1e4 ? [1e3, "k"] : [1, ""];
  const axis = (v) => (v === 0 ? "0" : signed(v / div, Math.abs(v / div) < 10 && div > 1 ? 1 : 0) + unit);
  return { domain: [lo - pad, hi + pad], axis };
}

function renderTrustLegend(ways) {
  const box = $("trustLegend");
  box.replaceChildren();
  const total = state.data.trust.total;
  ways.forEach((w, k) => {
    const item = html("span");
    const sv = svg("svg", { viewBox: "0 0 28 8" });
    svg("line", { x1: 1, x2: 27, y1: 4, y2: 4, stroke: w.color, "stroke-width": w.width, "stroke-dasharray": w.dash, "stroke-linecap": "round" }, sv);
    item.append(sv, document.createTextNode(`${w.name}: ${signed(total[TRUST_WAYS[k].key], 0)} ticks`));
    box.append(item);
  });
  for (const [kind, text] of [["stand", "Standing down"], ["adapt", "Remapped model"]]) {
    const item = html("span");
    const sv = svg("svg", { viewBox: "0 0 28 12" });
    svg("rect", { x: 1, y: 0, width: 26, height: 12, rx: 2, class: `band band-${kind}` }, sv);
    item.append(sv, document.createTextNode(text));
    box.append(item);
  }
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
  if (d.trust) for (const w of TRUST_WAYS) h1.append(html("th", {}, `${w.name}: value`));
  if (d.trust) h1.append(html("th", {}, "Trust layer state"));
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
    if (d.trust) {
      for (const w of TRUST_WAYS) tr.append(html("td", {}, signed(d.trust.ways[w.key][i], 1)));
      tr.append(html("td", {}, ["Trusted", "Standing down", "Remapped"][d.trust.state[i]]));
    }
    body.append(tr);
  }
  t.append(thead, body);
}

// ---------------------------------------------------------------- views and routing

function setHash(h) { history.replaceState(null, "", "#" + h); }

const VIEWS = ["home", "live", "sim", "real", "data", "how"];
// What to look at in the shared results block, per page.
const LOOK_AT = {
  sim: "Dashed vertical lines mark a change we injected: sometimes only the shape of the book, sometimes the price rule itself (the story above says which). Watch how quickly each line reacts, and how far it falls first.",
  real: "Nobody injected these changes. What you see is what Bitcoin's order book did, replayed through every approach. A dashed line marks a burst of volatility, not a known change of rule. Read the scoreboard honestly: on these windows the model that never updates often kept its coverage above 90% (92–93% in three of four), and in the 14:47 burst it earned more under the toy score (24.7 vs 10.1 ticks per step); ours holds 90% everywhere by abstaining more.",
  data: "This is your file, replayed from the point where the model's training and calibration data end.",
};

const LOAD_FAIL = "Could not load this page's data. Check your connection and try again.";
const LOADING = "Loading the charts…";
function loadFailed(on) { const m = $("loadMsg"); m.textContent = on ? LOAD_FAIL : ""; m.hidden = !on; }

// Each recorded or simulated result is a small JSON file. It is fetched once and kept, and once the page is up
// the others are fetched in the background, so changing tabs does not wait for the network again.
const dataCache = new Map();
function getData(url) {
  if (!dataCache.has(url)) {
    const p = fetch(url, { cache: "no-cache" }).then((r) => { if (!r.ok) throw new Error(String(r.status)); return r.json(); });
    p.catch(() => dataCache.delete(url));  // a failure is not remembered: the next try asks again
    dataCache.set(url, p);
  }
  return dataCache.get(url);
}
// "Loading the charts" appears only if the answer takes more than a moment, and goes when it arrives.
async function loadData(url, req) {
  const m = $("loadMsg");
  const slow = setTimeout(() => { if (req === state.reqId) { m.textContent = LOADING; m.hidden = false; } }, 250);
  try { return await getData(url); }
  finally { clearTimeout(slow); if (m.textContent === LOADING) { m.textContent = ""; m.hidden = true; } }
}
function prefetchData() {
  for (const s of state.index) getData(`data/${s.scenario}_seed0.json`).catch(() => {});
  for (const r of state.realIndex) getData(`data/real_${r.id}.json`).catch(() => {});
}

async function showView(view, arg) {
  state.view = view;
  state.reqId++;  // a page still loading for the last tab is not wanted any more
  loadFailed(false);
  document.querySelectorAll("#views button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.v === view)));
  for (const v of VIEWS) $("v-" + v).hidden = v !== view;
  const tabs = $("views"), on = tabs.querySelector('button[aria-selected="true"]');
  if (on && tabs.scrollWidth > tabs.clientWidth) tabs.scrollTo({ left: on.offsetLeft - (tabs.clientWidth - on.offsetWidth) / 2, behavior: "smooth" });  // narrow screens: keep the active tab in sight
  if (view !== "live") stopPolling();
  if (["sim", "real", "data"].includes(view)) $("v-" + view).append($("results"));  // each page holds its own charts
  $("lookAt").textContent = LOOK_AT[view] || "";
  $("lookAt").hidden = !LOOK_AT[view];
  if (view === "home" || view === "how") {
    if (view === "home") window.SureFX?.countUp();
    state.data = null;
    render();
    setHash(view);
  } else if (view === "sim") {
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
  if (state.server) $("runMsg").textContent = runHint();
  setHash("sim/" + name);
  document.querySelectorAll("#tabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.s === name)));
  const req = ++state.reqId;  // if another tab is clicked before this answer arrives, the older answer is dropped
  loadFailed(false);
  try {
    const d = await loadData(`data/${name}_seed0.json`, req);
    if (req !== state.reqId) return;
    state.data = d;
  } catch {
    if (req !== state.reqId) return;
    state.data = null;
    if (state.view === "sim") { render(); loadFailed(true); }
    return;
  }
  if (state.view === "sim") render();
}

async function showReal(id) {
  $("realEmpty").hidden = state.realIndex.length > 0;
  if (!state.realIndex.length) { state.data = null; render(); setHash("real"); return; }
  const w = state.realIndex.find((r) => r.id === id) || state.realIndex.find((r) => r.id === state.real) || state.realIndex[state.realIndex.length - 1];
  state.real = w.id;
  setHash("real/" + w.id);
  document.querySelectorAll("#realTabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.r === w.id)));
  const req = ++state.reqId;
  loadFailed(false);
  try {
    const d = await loadData(`data/real_${w.id}.json`, req);
    if (req !== state.reqId) return;
    state.data = d;
  } catch {
    if (req !== state.reqId) return;
    state.data = null;
    if (state.view === "real") { render(); loadFailed(true); }
    return;
  }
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
  document.querySelectorAll("#pxKind button").forEach((b) => b.addEventListener("click", () => { state.pxKind = b.dataset.k; renderPrice(); }));
  document.querySelectorAll("#pxBucket button").forEach((b) => b.addEventListener("click", () => { state.pxGroup = +b.dataset.n; renderPrice(); }));
  $("pxCalls").addEventListener("change", (e) => { state.pxCalls = e.target.checked; renderPrice(); });
  $("priceCalls").addEventListener("change", (e) => { state.priceCalls = e.target.checked; renderLiveCharts(); });
  document.querySelectorAll("#priceKind button").forEach((b) => b.addEventListener("click", () => { state.priceKind = b.dataset.k; renderLiveCharts(); }));
  document.querySelectorAll("#priceBucket button").forEach((b) => b.addEventListener("click", () => { state.priceBucket = +b.dataset.s; renderLiveCharts(); }));
  $("priceLive").addEventListener("click", () => { state.live.zoom.end = null; redrawSoon(); $("l-price").focus(); });  // the button hides now: keep the keyboard on the chart
  document.querySelectorAll("#mapMetric button").forEach((b) => b.addEventListener("click", () => { state.mapMetric = b.dataset.m; renderTrustMap(); }));
  document.querySelectorAll("#views button").forEach((b) => b.addEventListener("click", () => {
    const v = b.dataset.v, arg = v === "sim" ? state.scenario : v === "real" ? state.real : v === "live" ? state.live.symbol : "";
    const want = v + (arg ? "/" + arg : "");
    if (location.hash.slice(1) === want) showView(v, arg);  // same address: no hashchange, so call it directly
    else location.hash = want;
  }));
}

// ---------------------------------------------------------------- server features

async function pollJob(msg, okText, working) {
  const t0 = Date.now();
  for (let i = 0; i < 900; i++) {  // 15 minutes at most
    await sleep(1000);
    const job = await (await fetch("api/job")).json();
    if (job.state === "done") {
      msg.textContent = okText;
      return await (await fetch("api/result")).json();
    }
    if (job.state === "error") { msg.textContent = "It failed: " + job.error; return null; }
    if (job.state !== "running") { msg.textContent = "The app stopped working on it. Try again."; return null; }
    if (working) msg.textContent = `${working} ${Math.round((Date.now() - t0) / 1000)} s so far.`;
  }
  msg.textContent = "This is taking too long. Check the app's window, then try again.";
  return null;
}

const LOST = "Lost contact with the app. Is SureTick still running?";

// The runs that ship with the app (seeds 0 to 9 for every market) are shown at once; any other seed is simulated on the spot.
function shippedSeeds() {
  return (state.index.find((s) => s.scenario === state.scenario) || {}).seeds || [0];
}
function runHint() {
  const k = shippedSeeds();
  return k.length > 1 ? `Seeds ${k[0]} to ${k[k.length - 1]} show at once. Any other seed is simulated here and takes 15 to 30 seconds.` : "";
}

function setupRun() {
  const form = $("run");
  form.hidden = false;
  $("runMsg").textContent = runHint();
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const seed = Number($("seed").value), btn = $("runBtn"), msg = $("runMsg");
    if (!Number.isInteger(seed) || seed < 0 || seed > 10000) { msg.textContent = "Use a whole number from 0 to 10000."; return; }
    if (shippedSeeds().includes(seed)) {  // already run and saved: no waiting
      try {
        const data = await getData(`data/${state.scenario}_seed${seed}.json`);
        if (state.view === "sim") { state.data = data; render(); }
        msg.textContent = `Showing seed ${seed}. ${runHint()}`;
      } catch { msg.textContent = LOAD_FAIL; }
      return;
    }
    btn.disabled = true;
    msg.textContent = "Running. It usually takes 15 to 30 seconds, longer on a slow computer.";
    try {
      const start = await fetch(`api/run?scenario=${encodeURIComponent(state.scenario)}&seed=${seed}`, { method: "POST" });
      if (start.status === 409) { msg.textContent = "Another run is in progress; try again in a moment."; return; }  // its result is not this seed's
      if (!start.ok) { msg.textContent = "Could not start the run."; return; }
      const result = await pollJob(msg, `Showing seed ${seed}.`, "Running. It usually takes 15 to 30 seconds:");
      if (result && state.view === "sim") { state.data = result; render(); }
    } catch { msg.textContent = LOST; }
    finally { btn.disabled = false; }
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
    try {
      const q = step ? `?step=${encodeURIComponent(step)}` : "";
      const res = await fetch("api/analyze" + q, { method: "POST", body: file, headers: { "Content-Type": "text/csv" } });
      if (res.status === 409) { msg.textContent = "Another job is running; try again in a minute."; return; }
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        msg.textContent = err.error ? "That file cannot be used: " + err.error + "." : "The upload failed.";
        return;
      }
      msg.textContent = "Analysing. This takes about a minute for 25,000 rows, and a few minutes at most.";
      const result = await pollJob(msg, "Done. Scroll down for the results.", "Analysing (a big file can take a few minutes):");
      if (result) {
        result.title = file.name;
        state.uploaded = result;
        if (state.view === "data") { state.data = result; render(); }
      }
    } catch { msg.textContent = LOST; }
    finally { btn.disabled = false; }
  });
}

// ---------------------------------------------------------------- live

function setupLive(status) {
  setupDash();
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
    state.live.stopped = true;  // so coming back to this page does not start it again
    stopPolling();  // first, so an answer still on its way cannot overwrite the message below
    $("liveStop").disabled = true;
    $("liveMsg").textContent = "Stopped.";
    try { await fetch("api/live/stop", { method: "POST" }); }
    catch { $("liveMsg").textContent = "Could not reach the app to stop it. Is SureTick still running?"; }
  });
}

async function showLive(arg) {
  setHash("live" + (state.live.symbol ? "/" + state.live.symbol : ""));
  if (!state.server) { $("liveOffline").hidden = false; return; }
  if (arg && SYMBOL_NAMES[arg] && !state.live.timer && !(state.live.stopped && arg === state.live.symbol)) { $("symbol").value = arg; startLive(arg); return; }
  if (!state.live.symbol) {  // a market may already be streaming (page reloaded, second tab)
    let s = {};
    try { s = await (await fetch("api/live/state")).json(); }
    catch { $("liveMsg").textContent = LOST; }
    if (s.symbol && s.status !== "stopped") {
      state.live.symbol = s.symbol;
      $("symbol").value = s.symbol;
      $("liveStop").disabled = false;
      $("livePanel").hidden = false;
      setHash("live/" + s.symbol);
    }
  }
  if (state.live.symbol && !state.live.timer && !state.live.stopped) startPolling();
}

async function startLive(symbol) {
  let res;
  try { res = await fetch(`api/live/start?symbol=${encodeURIComponent(symbol)}`, { method: "POST" }); }
  catch { $("liveMsg").textContent = LOST; return; }
  if (!res.ok) { $("liveMsg").textContent = "Could not start live mode."; return; }
  state.live.stopped = false;
  state.live.gen++;  // answers to the old requests are not wanted
  if (state.live.symbol !== symbol) { state.live.points = []; state.live.count = 0; state.live.zoom.end = null; }
  state.live.symbol = symbol;
  setHash("live/" + symbol);
  $("liveStop").disabled = false;
  $("livePanel").hidden = false;
  startPolling();
}

function startPolling() {
  stopPolling();
  state.live.since = Date.now();
  const gen = ++state.live.gen;  // an answer that arrives after a stop, a restart or another coin is dropped
  let busy = false;  // a slow answer must not be followed by a second request for the same points
  const tick = async () => {
    if (busy) return;
    busy = true;
    try {
      const s = await (await fetch(`api/live/state?since=${state.live.count}`)).json();
      if (gen === state.live.gen && !(s.symbol && s.symbol !== state.live.symbol)) renderLive(s);
    } catch { if (gen === state.live.gen) $("liveMsg").textContent = LOST; }
    busy = false;
  };
  tick();
  state.live.timer = setInterval(tick, 1000);
}
const BASE_TITLE = document.title;
function stopPolling() {
  clearInterval(state.live.timer); state.live.timer = null; state.live.gen++;
  $("liveWarn").hidden = true; document.title = BASE_TITLE;  // a notice about a run that is not showing would mislead
}

// A change in the market, in words: an input alarm is a heads-up, an error alarm a warning, and when SureTick
// has adapted the notice turns green. A tab that is not in view gets a mark in its title.
function renderWarning(w) {
  const box = $("liveWarn");
  box.hidden = !w;
  if (w) {
    box.dataset.level = w.level;
    setText($("liveWarnTitle"), w.title); setText($("liveWarnText"), w.text); setText($("liveWarnWhen"), `${w.utc} UTC`);
  }
  document.title = (w && w.level !== "ok" ? "⚠ " : "") + BASE_TITLE;
}
// A background tab's timer runs about once a minute: when the page comes back, fetch what was missed at once.
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible" && state.live.timer) startPolling();
});

// The headline under the forecast chips ("Not sure", "Confident: Up") with its explanation under it.
function setCall(kind, head, detail) {
  const c = $("liveCall");
  setText(c, head);
  if (c.dataset.kind !== kind) c.dataset.kind = kind;
  setText($("liveVerdict"), detail);
}

// The four numbers at the foot of the forecast card: built once, then only the text changes.
// What a forecaster that never thinks scores: always guess the most common outcome. On a coin whose price sits
// still most seconds that is "flat" and already scores high, so the top guess has to be read against it.
function baseline(s) {
  const rows = s.confusion || [], per = rows.map((r) => r.reduce((a, b) => a + b, 0)), total = per.reduce((a, b) => a + b, 0);
  if (total < 100) return null;
  const k = per.indexOf(Math.max(...per));
  return `always “${["down", "flat", "up"][k]}” scores ${Math.round((per[k] / total) * 100)}%`;
}

function renderStrip(s) {
  const items = $("liveStrip").querySelectorAll(".strip-item");
  const vals = [
    [pct(s.coverage), "Promise: 90%"],
    [pct(s.accuracy), baseline(s) ? baseline(s).replace("always", "Always") : "of the top guesses"],
    [pct(s.commit_accuracy), `“Not sure” ${pct(s.abstention)} of the time`],
    [(s.matured || 0).toLocaleString(), "forecasts"],
  ];
  vals.forEach(([v, sub], i) => { const [, b, small] = items[i].children; setText(b, v); setText(small, sub); });
}

// Three dashboard pages: the market (forecast on the left, chart on the right), the accuracy numbers, and every graph.
// Charts are only drawn for the page that is showing (a hidden chart has no width to be drawn at).
const DASH_TABS = ["market", "acc", "graphs"];
function setDashTab(name, focus) {
  state.live.tab = name;
  if (state.view === "live") setHash("live" + (state.live.symbol ? "/" + state.live.symbol : "") + (name === "market" ? "" : "/" + name));
  for (const t of DASH_TABS) {
    const on = t === name, b = $("dt-" + t);
    $("dp-" + t).hidden = !on;
    b.setAttribute("aria-selected", String(on));
    b.tabIndex = on ? 0 : -1;
    if (on && focus) b.focus();
  }
  renderLiveCharts();
}
function setupDash() {
  const tabs = $("dashTabs");
  tabs.addEventListener("click", (e) => { const b = e.target.closest("button[data-t]"); if (b) setDashTab(b.dataset.t); });
  tabs.addEventListener("keydown", (e) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (step) { e.preventDefault(); setDashTab(DASH_TABS[(DASH_TABS.indexOf(state.live.tab) + step + DASH_TABS.length) % DASH_TABS.length], true); }
  });
}

function renderLive(s) {
  const L = state.live;
  if (s.status === "stopped") { stopPolling(); return; }
  if (s.series_count != null && s.series_count < L.count) { L.points = []; L.count = 0; L.zoom.end = null; }  // restarted
  if (s.series?.length) {
    // The answer holds points number (series_count - length) up to series_count. Keep only the ones not shown
    // yet, so a repeated answer cannot draw a point twice; the server's own list is the record of the rest.
    const first = s.series_count - s.series.length;
    L.points.push(...(first < L.count ? s.series.slice(L.count - first) : s.series));
    if (L.points.length > HISTORY_POINTS) L.points.splice(0, L.points.length - HISTORY_POINTS);
    L.count = s.series_count;
  }
  L.last = s;
  setText($("liveMsg"), s.message || "");
  const sp = s.spread_ticks;
  setText($("liveMarket"), `${SYMBOL_NAMES[s.symbol] || s.symbol} · spread ${sp == null ? "n/a" : sp + (sp === 1 ? " tick" : " ticks")}`);
  setText($("livePrice"), s.mid != null ? s.mid.toLocaleString(undefined, { maximumFractionDigits: 6 }) : "Waiting for data");

  // The chips, tiles and numbers below are built once and then only have their text changed, so a new second
  // never replaces them (replacing glass cards every second is what made the page flicker).
  const chips = $("liveChips");
  const f = s.forecast;
  if (chips.children.length !== 3) {
    chips.replaceChildren();
    for (let k = 0; k < 3; k++) { const chip = html("span", { class: "chip" }); chip.append(html("b"), html("small")); chips.append(chip); }
  }
  ["down", "flat", "up"].forEach((name, k) => {
    const chip = chips.children[k];
    chip.classList.toggle("in", !!(f && f.set.includes(name)));
    setText(chip.firstElementChild, { down: "Down", flat: "Flat", up: "Up" }[name]);
    setText(chip.lastElementChild, f ? Math.round(f.probs[k] * 100) + "%" : "–");
  });
  const prog = $("liveProgress");
  prog.hidden = !s.learning;
  if (s.learning) {
    prog.firstElementChild.style.width = Math.round((s.progress || 0) * 100) + "%";
    setCall("wait", "Learning", `Learning this market before forecasting: ${Math.round((s.progress || 0) * 100)}%`);
  } else if (f) {
    const call = (g) => (g === "flat" ? "stay flat" : `go ${g}`);
    const word = { down: "Down", flat: "Flat", up: "Up" }[f.guess];
    setCall(f.abstain ? "unsure" : "sure", f.abstain ? "Not sure" : `Confident: ${word}`, f.abstain
      ? `The top guess (${f.guess}) is not confident enough to act on. Answer set {${f.set.join(", ")}}.`
      : `The price will ${call(f.guess)}. Answer set {${f.set.join(", ")}}.`);
  } else {
    setCall("wait", "Warming up", "Reading the first seconds of the order book.");
  }
  renderStrip(s);
  renderWarning(s.warning);

  const tiles = [
    ["Coverage since start", pct(s.coverage), "The promise is 90%"],
    ["Accuracy of the top guess", pct(s.accuracy), `${(s.matured || 0).toLocaleString()} forecasts checked${baseline(s) ? ` · ${baseline(s)}` : ""}`],
    ["Accuracy when it commits", pct(s.commit_accuracy), `Says “not sure” ${pct(s.abstention)} of the time`],
    ["Market-maker value", s.value_per_step == null ? "n/a" : signed(s.value_per_step, 3), "Ticks per step (a toy score)"],
    ["Model in use", s.model || "None yet", `${(s.models || []).length} stored${s.training ? " · training a new one" : ""}`],
  ];
  const box = $("liveTiles");
  while (box.children.length < tiles.length) {
    const tile = html("div", { class: "tile" });
    tile.append(html("span", { class: "k" }), html("b"), html("small"));
    box.append(tile);
  }
  tiles.forEach(([k, v, sub], i) => {
    const [kk, bb, ss] = box.children[i].children;
    setText(kk, k); setText(bb, v); setText(ss, sub);
    bb.className = v.length > 12 ? "text" : "";
  });

  const log = $("liveLog");
  const events = (s.events || []).filter((e) => e.type !== "refit_start" || s.training).slice(-12).reverse();
  const lines = events.length ? events.map((e) => `${e.utc} UTC  ${e.text}`) : ["Nothing yet. Alarms, retraining and model switches appear here."];
  if (log.dataset.key !== lines.join("\n")) {  // only when something happened
    log.dataset.key = lines.join("\n");
    log.replaceChildren(...lines.map((t) => html("li", events.length ? {} : { class: "muted" }, t)));
  }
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
  if (tot) {
    // A donut: four shares of one whole (every forecast checked so far), with the numbers beside it.
    // Built once, then only its arcs and numbers change, so it never flickers.
    const parts = [[1, "1 answer", css("--s3")], [2, "2 answers", css("--s2")], [3, "3 answers", css("--muted")], [0, "0 answers", css("--s1")]];
    const R = 52, r = 34, NS = "http://www.w3.org/2000/svg";
    let d = sizes._donut;
    if (!d || d.wrap.parentNode !== sizes) {
      sizes.replaceChildren();
      const svg = document.createElementNS(NS, "svg");
      svg.setAttribute("viewBox", "-60 -60 120 120"); svg.setAttribute("class", "donut"); svg.setAttribute("role", "img");
      d = sizes._donut = { svg, segs: [], lis: [], Z: Z, tot: tot };
      parts.forEach(([k, label]) => {
        const seg = document.createElementNS(NS, "path");
        seg.setAttribute("stroke", "var(--bg, #fff)"); seg.setAttribute("stroke-width", 2);
        seg.addEventListener("pointermove", (e) => {
          const z = d.Z[k] || 0;
          showTip(`<div class="h">${label}</div><div class="r"><span class="k">Forecasts</span><b>${num(z)}</b></div><div class="r"><span class="k">Share</span><b>${pct(z / d.tot)}</b></div>`, e.clientX, e.clientY);
        });
        seg.addEventListener("pointerleave", () => { $("tip").hidden = true; });
        d.segs.push(seg); svg.append(seg);
      });
      const mid = document.createElementNS(NS, "text");
      mid.setAttribute("text-anchor", "middle"); mid.setAttribute("class", "donut-mid");
      d.big = document.createElementNS(NS, "tspan"); d.small = document.createElementNS(NS, "tspan");
      d.big.setAttribute("x", 0); d.big.setAttribute("y", 4);
      d.small.setAttribute("x", 0); d.small.setAttribute("y", 18); d.small.textContent = "one answer";
      mid.append(d.big, d.small); svg.append(mid);
      const legend = html("ul", { class: "donut-key" });
      parts.forEach(([, label, color]) => {
        const li = html("li"), dot = html("i"), val = html("b");
        dot.style.background = color;
        li.append(dot, html("span", {}, label), val);
        d.lis.push(val); legend.append(li);
      });
      d.wrap = html("div", { class: "donut-wrap" });
      d.wrap.append(svg, legend);
      sizes.append(d.wrap);
    }
    d.Z = Z; d.tot = tot;
    d.svg.setAttribute("aria-label", `Answer set sizes: ${pct(Z[1] / tot)} with one answer`);
    const pos = (a, rad) => `${(rad * Math.sin(a)).toFixed(2)},${(-rad * Math.cos(a)).toFixed(2)}`;
    let a0 = 0;
    parts.forEach(([k, , color], i) => {
      const share = Z[k] / tot, seg = d.segs[i];
      d.lis[i].textContent = `${num(Z[k])} · ${pct(share)}`;
      seg.setAttribute("fill", color);
      if (!share) { seg.setAttribute("d", ""); return; }
      const a1 = a0 + Math.min(share, 0.9999) * 2 * Math.PI, big = a1 - a0 > Math.PI ? 1 : 0;
      seg.setAttribute("d", `M${pos(a0, R)}A${R},${R} 0 ${big} 1 ${pos(a1, R)}L${pos(a1, r)}A${r},${r} 0 ${big} 0 ${pos(a0, r)}Z`);
      a0 = a1;
    });
    d.big.textContent = pct(Z[1] / tot);
    if (sizes.dataset.shown) d.svg.style.animation = "none"; else sizes.dataset.shown = "1";  // the entrance plays once
  } else { sizes._donut = null; sizes.textContent = "Fills in once forecasts have been checked."; }

  // numbers behind it all
  const m = s.monitors || {}, lat = s.latency_ms, k = s.counts || {}, c = s.calls || {};
  const share = C.length ? C.map((r) => r.reduce((a, v) => a + v, 0)) : [];
  const rows = [
    ["Stream time", clock(s.seconds || 0)],
    ["Snapshots processed", num(s.steps)],
    ["Forecasts checked", num(s.matured)],
    ["Coverage (promise 90%)", pct(s.coverage)],
    ["Coverage level now (alpha)", s.alpha_t == null ? "n/a" : s.alpha_t.toFixed(3)],
    ["Top-guess accuracy", pct(s.accuracy)],
    ["Accuracy when it commits", pct(s.commit_accuracy)],
    ["Up or down right, when the price moved", pct(s.direction_accuracy)],
    ["Up or down calls made", c.made == null ? "n/a" : `${num(c.made)}${c.per_hour == null ? "" : ` (${num(c.per_hour)} per hour)`}`],
    ["Right when it calls", pct(c.accuracy)],
    ["Right when it calls and the price moved", pct(c.accuracy_when_moved)],
    ["Calls aim for", c.target == null ? "n/a" : `Right ≥ ${pct(c.target)}`],
    ["Coverage when it was really down · flat · up", (s.coverage_by_class || []).map((v) => pct(v)).join(" · ") || "n/a"],
    ["Commit promise", m.commit_target == null ? "n/a" : `Right ≥ ${pct(m.commit_target)}`],
    ["Confidence needed to commit", m.commit_threshold == null ? "Not committing yet" : pct(m.commit_threshold)],
    ["“Not sure” share", pct(s.abstention)],
    ["Price went down / flat / up", tot ? share.map((v) => pct(v / total)).join(" · ") : "n/a"],
    ["Flat band (ticks)", s.theta == null ? "n/a" : String(s.theta)],
    ["Forecast time: snapshot to forecast (median, 99%)", lat && lat.forecast_us_p50 != null ? `${lat.forecast_us_p50.toFixed(0)} µs, ${lat.forecast_us_p99.toFixed(0)} µs` : "n/a"],
    ["Whole step incl. drift checks (mean)", lat ? lat.mean.toFixed(2) + " ms" : "n/a"],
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
  if (dl.children.length !== rows.length) {
    dl.replaceChildren(...rows.map(() => { const d = html("div"); d.append(html("dt"), html("dd")); return d; }));
  }
  rows.forEach(([name, val], i) => { const [dt, dd] = dl.children[i].children; setText(dt, name); setText(dd, val); });
}

// One candle per `bucket` seconds from the once-a-second points (each with its own second's open, high, low): open = first, close = last,
// high and low = the extremes. The newest candle is still forming. The last 80 are drawn.
function priceCandles(pts, bucket) {
  const out = [];
  let cur = null;
  for (const p of pts) {
    if (p.mid == null) continue;
    const b = Math.floor(p.s / bucket), hi = p.h ?? p.mid, lo = p.l ?? p.mid;  // each point carries its own second's range
    if (cur && cur.b === b) { cur.h = Math.max(cur.h, hi); cur.l = Math.min(cur.l, lo); cur.c = p.mid; cur.n++; cur.v += p.act || 0; }
    else { cur = { b, t: (b * bucket) / 60, o: p.o ?? p.mid, h: hi, l: lo, c: p.mid, n: 1, v: p.act || 0 }; out.push(cur); }
  }
  // The forecast whose outcome just arrived belongs to the candle it was made in (kept: the latest one there).
  const byBucket = new Map(out.map((c) => [c.b, c]));
  for (const p of pts) {
    const c = p.fs != null && byBucket.get(Math.floor(p.fs / bucket));
    if (c) c.f = { call: p.fcall, hit: p.fhit, sure: p.fsure };
  }
  return out;  // every candle of the kept history: the chart shows a window of them, which can be moved and resized
}

// Use the chosen candle length, unless it would give too few candles to read (just after the page opens):
// then the next shorter length that does, down to one second (every point carries its own second's open, high
// and low, so even the first seconds are real candles).
function chooseBucket(pts, want) {
  for (const b of [want, 15, 5, 3, 2].filter((v) => v <= want)) {
    const c = priceCandles(pts, b);
    if (c.length >= 8) return { bucket: b, candles: c };
  }
  return { bucket: 1, candles: priceCandles(pts, 1) };
}

// A line on a chart's card that says why the chart is empty; null takes it away again.
function chartNote(host, text) {
  let n = host.querySelector(":scope > .chart-wait");
  if (!text) { n?.remove(); return; }
  if (!n) { n = html("div", { class: "chart-wait", role: "status" }); host.append(n); }
  if (n.textContent !== text) n.textContent = text;
}
const LIVE_HOSTS = ["l-rate", "l-price", "l-value", "l-abst", "l-size", "l-mon", "l-spread", "l-imb"];

// The wheel and drag gestures on the candle chart's axes (see candles.js) land here. The chart is redrawn at most
// once per frame, so a fast wheel does not queue up work.
const ZOOM_DEFAULT = { y: 1, n: 60, volH: 56, end: null };
const HISTORY_POINTS = 4 * 3600;  // the page keeps four hours of once-a-second points to scroll back through
const MAX_CANDLES = 600, MIN_CANDLES = 12;
let zoomFrame = 0;
function redrawSoon() {
  if (zoomFrame) return;
  zoomFrame = requestAnimationFrame(() => { zoomFrame = 0; renderLiveCharts(); });
}
// Move the window of candles `k` candles back in time (negative: forward). Where the window ends is kept as a
// time (`end`, minutes; null = follow the newest candle), so new candles forming on the right do not move a
// chart that was scrolled back.
function panLive(k) {
  const Z = state.live.zoom, V = state.live.view;
  if (!V || !k) return;
  const lowest = Math.min(V.count, V.candles.length) - 1;
  const next = Math.min(Math.max(V.endIdx - k, lowest), V.candles.length - 1);
  Z.end = next >= V.candles.length - 1 ? null : V.candles[next].t;
  V.endIdx = next;  // several steps in one frame add up
}
function onLiveZoom(z) {
  const Z = state.live.zoom;
  if (z.reset) Object.assign(Z, ZOOM_DEFAULT);
  else {
    const { pan, ...rest } = z;
    Object.assign(Z, rest);
    if (pan) panLive(Math.trunc(pan));  // at once, so several drag steps in one frame all count
  }
  redrawSoon();
}
const LIVE_WINDOW_MIN = 10;  // the live charts show the last ten minutes and scroll once that is full

// Why a chart has no data yet. A ready model still needs 10 s of order book for its averages, one second for its
// first forecast to come true, and 2 s of checked forecasts: 13 s in all, so say how long is left.
const WARM_STEPS = 130;
function waitText(s) {
  if (s.learning) return "Starts once the model has learned this market and begins forecasting.";
  const left = Math.ceil(Math.max(0, WARM_STEPS - (s.steps || 0)) / 10);
  return left > 0 ? `Warming up: the first forecasts are checked in about ${left} s.` : "Appears once forecasts have been checked.";
}

function renderLiveCharts() {
  const s = state.live.last, all = state.live.points;
  if (!s || all.length < 2) {  // nothing to draw yet: say so, rather than showing empty boxes
    if (!s) return;
    const late = Date.now() - state.live.since > 12000;
    const why = late ? "Still no data from Binance. Check the internet connection and turn off any VPN, then press Start again."
      : `${s.message || "Connecting to Binance"}. The charts fill in as data arrives.`;
    LIVE_HOSTS.forEach((id) => { $(id).querySelector(":scope > svg")?.remove(); chartNote($(id), why); });  // also clears a past session
    $("l-price")._cs = null;  // the candle handlers must not act on the svg just removed
    return;
  }
  LIVE_HOSTS.forEach((id) => chartNote($(id), null));
  const showing = (id) => !$(id).closest(".dash-pane").hidden;
  // Fixed window: points are only ever added on the right, so the line grows in place instead of being redrawn.
  const t0 = all[0].s / 60, tEnd = all[all.length - 1].s / 60;
  const xDomain = tEnd - t0 <= LIVE_WINDOW_MIN ? [t0, t0 + LIVE_WINDOW_MIN] : [tEnd - LIVE_WINDOW_MIN, tEnd];
  const pts = all.slice(Math.max(0, all.findIndex((p) => p.s / 60 >= xDomain[0]) - 1));
  if (pts.length < 2) return;
  const x = pts.map((p) => p.s / 60);
  const group = [];
  let candleChart = null;
  const rate = [
    { name: "Coverage", color: css("--s1"), width: 2.4, values: pts.map((p) => p.cov) },
    { name: "Accuracy", color: css("--s2"), width: 2, dash: "7 4", values: pts.map((p) => p.acc) },
  ];
  const noRate = rate.every((l) => l.values.every((v) => v == null));
  chartNote($("l-rate"), noRate ? waitText(s) : null);
  if (showing("l-rate")) group.push(drawChart($("l-rate"), { x, series: rate, domain: [0, 1], ref: s.target_coverage, fmt: { axis: (v) => Math.round(v * 100) + "%", tip: pct }, label: "Live coverage and accuracy over the last minute", height: 200, xDomain, still: true }, group));
  const mids = pts.map((p) => p.mid).filter((v) => v != null);
  if (mids.length > 1 && showing("l-price")) {
    let lo = Math.min(...mids), hi = Math.max(...mids);
    const pad = (hi - lo) * 0.08 || Math.abs(hi) * 1e-4 || 1;
    lo -= pad; hi += pad;
    const digits = Math.max(0, 2 - Math.floor(Math.log10(Math.max(hi - lo, 1e-9))));
    const axisFmt = (v) => v.toFixed(Math.min(digits, 6)), tipFmt = (v) => (v == null ? "n/a" : v.toFixed(Math.min(digits + 1, 6)));
    document.querySelectorAll("#priceKind button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.k === state.priceKind)));
    document.querySelectorAll("#priceBucket button").forEach((b) => b.setAttribute("aria-pressed", String(+b.dataset.s === state.priceBucket)));
    $("priceBucket").hidden = state.priceKind !== "candles";
    $("priceNav").hidden = state.priceKind !== "candles";
    $("priceCalls").closest("label").hidden = state.priceKind !== "candles";
    $("priceCalls").checked = state.priceCalls;
    if (state.priceKind === "candles" && window.SureCandles) {
      const pick = chooseBucket(all, state.priceBucket);
      $("priceNote").textContent = pick.bucket === state.priceBucket ? "" : `Showing ${pick.bucket} s candles for now: ${state.priceBucket === 60 ? "1 minute" : state.priceBucket + " s"} candles need a little more history.`;
      const Z = state.live.zoom, all2 = pick.candles, want = Math.round(Z.n);
      // Zoomed out past the history there is, show all of it across the whole width, not a thin strip on the left.
      const count = want > ZOOM_DEFAULT.n ? Math.max(ZOOM_DEFAULT.n, Math.min(want, all2.length)) : want;
      let endIdx = all2.length - 1;  // the newest candle, unless the chart was scrolled back to an earlier time
      if (Z.end != null) {
        endIdx = Math.min(Math.max(all2.findLastIndex((c) => c.t <= Z.end + 1e-9), Math.min(count, all2.length) - 1), all2.length - 1);
        if (endIdx >= all2.length - 1) Z.end = null;
      }
      state.live.view = { candles: all2, endIdx, count };
      const behind = endIdx < all2.length - 1;
      $("priceNav").hidden = !behind;  // the Live button is only needed while looking back
      if (!behind && want > Math.max(ZOOM_DEFAULT.n, all2.length)) $("priceNote").textContent = "Showing everything since this page opened. Pinch (two fingers, or a trackpad) or scroll on the time row to zoom in.";
      if (behind) $("priceNote").textContent = `Looking back ${minuteLabel(all2[all2.length - 1].t - all2[endIdx].t)} from the latest. Press Live to return.`;
      const shown = all2.slice(Math.max(0, endIdx + 1 - count), endIdx + 1);  // a fixed number of columns
      candleChart = SureCandles.draw($("l-price"), {
        minSlots: count, candles: shown, axis: "right", volume: true, volH: Z.volH, yScale: Z.y, glide: Z.end == null, onZoom: onLiveZoom, maxSlots: MAX_CANDLES, minSlotsLimit: MIN_CANDLES, kind: "candles", step: pick.bucket / 60, still: true,
        marks: state.priceCalls ? shown.map((c) => c.f || null) : [],
        extraTip: (i) => {
          const f = shown[i].f;
          return f ? `<div class="r"><span class="k">Forecast then</span><b>${CALL_NAMES[f.call]}${f.sure ? "" : ", not sure"}</b></div><div class="r"><span class="k">It was</span><b>${f.hit ? "right" : "wrong"}</b></div>` : "";
        }, fmt: tipFmt, xFmt: (t) => minuteLabel(t),
        up: css("--s3"), down: css("--s2"), label: "Live price as candlesticks", height: matchMedia("(max-width: 760px)").matches ? 360 : Math.max(320, $("l-price").clientHeight), tip: showTip, hideTip: () => { $("tip").hidden = true; },
      });
    } else {
      $("l-price")._cs = null;  // the line chart replaces the candles: their handlers have nothing to act on
      group.push(drawChart($("l-price"), { x, series: [{ name: "Mid price", color: css("--s1"), values: pts.map((p) => p.mid) }], domain: [lo, hi], left: 72, fmt: { axis: axisFmt, tip: tipFmt }, label: "Live mid price", height: 180, xDomain, still: true }, group));
    }
  }
  const at = (id, o) => {
    if (!showing(id)) return;
    group.push(drawChart($(id), { x, height: 170, xDomain, still: true, ...o }, group));
    const none = o.series.every((l) => l.values.every((v) => v == null));  // e.g. while the model is still learning
    chartNote($(id), none ? waitText(s) : null);
  };
  const vals = pts.map((p) => p.value);
  const vlo = Math.min(0, ...vals), vhi = Math.max(0, ...vals), vpad = (vhi - vlo) * 0.08 || 1;
  at("l-value", { series: [{ name: "Market-maker value", color: css("--s1"), values: vals }], domain: [vlo - vpad, vhi + vpad], ref: 0, left: 56, fmt: { axis: (v) => (v === 0 ? "0" : signed(v, Math.abs(vhi - vlo) < 20 ? 1 : 0)), tip: (v) => signed(v, 1) + " ticks" }, label: "Live cumulative market-maker value" });
  at("l-abst", { series: [{ name: "Not sure", color: css("--s2"), values: pts.map((p) => p.abst) }], domain: [0, 1], fmt: { axis: (v) => Math.round(v * 100) + "%", tip: pct }, label: "Live share of forecasts where the model abstains" });
  const mixAt = (k) => pts.map((p) => (p.mix ? p.mix[k] : null));
  at("l-size", {
    stack: true,
    series: [[1, "1 answer", css("--s3")], [2, "2 answers", css("--s2")], [3, "3 answers", css("--muted")], [0, "0 answers", css("--s1")]]
      .map(([k, name, color]) => ({ name, color, values: mixAt(k) })),
    domain: [0, 1], fmt: { axis: (v) => Math.round(v * 100) + "%", tip: pct }, label: "Live share of forecasts by answer set size",
  });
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
  group.forEach((c) => c && c.replay && c.replay());
  candleChart?.replay();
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
  $("updateMsg").textContent = `Version ${s.update} is available, and you have ${s.version}. To update, stop the app (Ctrl+C), run: ${s.update_command || "pip install -U suretick"} and start it again.`;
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
  // The same three lines as the install box on the How page, for the visitor's own system.
  const windows = /win/i.test(navigator.userAgentData?.platform || navigator.platform || "");
  const install = windows
    ? "cd $HOME\npy -3 -m venv suretick-env\nsuretick-env\\Scripts\\pip install -U suretick\nsuretick-env\\Scripts\\suretick serve"
    : "python3 -m venv suretick-env\nsuretick-env/bin/pip install -U suretick\nsuretick-env/bin/suretick serve";
  $("installCmd").textContent = install;
  $("installFor").textContent = `Live mode and your own data need the app running locally. ${windows ? "Commands for Windows (PowerShell)." : "Commands for macOS and Linux (Terminal)."} Other system: see the How it works page.`;
  $("copyInstall").addEventListener("click", async (e) => {
    const b = e.currentTarget;
    try { await navigator.clipboard.writeText(install); b.textContent = "Copied"; }
    catch { b.textContent = /mac/i.test(navigator.platform) ? "Press ⌘C" : "Press Ctrl+C"; getSelection().selectAllChildren($("installCmd")); }
    setTimeout(() => { b.textContent = "Copy"; }, 1800);
  });
  state.server = await detectServer();
  if (state.server) {
    showVersion(state.server);
    $("install").hidden = true;  // the judges are looking at the installed app
    $("homeInstall").hidden = true;
    setupRun();
    setupUpload();
    setupLive(state.server);
  } else {
    $("dataOffline").hidden = false;
    // On the hosted page there is no feed to watch: say what the Live card really leads to.
    const go = document.querySelector(".xcard.primary .go");
    if (go) go.textContent = "Install to watch it live";
  }
  const route = async () => {
    const [view, arg, sub] = location.hash.slice(1).split("/");
    window.scrollTo(0, 0);
    if (view === "live" && DASH_TABS.includes(sub) && sub !== state.live.tab) setDashTab(sub);  // #live/btcusdt/acc
    if (VIEWS.includes(view)) await showView(view, arg);
    else if (view === "about" || view === "install") {  // old links to the two page sections
      await showView("how");
      if (view === "install") requestAnimationFrame(() => $("install").scrollIntoView());
    } else if (view && state.index.some((x) => x.scenario === view)) await showView("sim", view);  // old links: #recurring
    else await showView("home");
  };
  addEventListener("hashchange", route);  // the start buttons, back and forward (before the first route, which may fail)
  // A rebuild that only follows a new width or a theme change is not a new chart: it must not play the entrance
  // again (that flash looks like blinking), so drawChart and effects.js are told to skip it.
  const redraw = () => {
    document.documentElement.dataset.redraw = "1";
    renderCharts(); renderLiveCharts();
    setTimeout(() => delete document.documentElement.dataset.redraw, 0);
  };
  let timer, width = document.querySelector("main").clientWidth;
  // Only a new width needs new charts. The page growing taller (live numbers, a longer log) does not.
  new ResizeObserver(() => {
    const w = document.querySelector("main").clientWidth;
    if (w === width) return;
    width = w;
    clearTimeout(timer);
    timer = setTimeout(redraw, 120);
  }).observe(document.querySelector("main"));
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", redraw);
  await route();
  setTimeout(prefetchData, 400);  // the other tabs' data, while the person reads this one
}
if (!STALE) main();
