"use strict";

// The page works from static files (GitHub Pages). If "api/status" answers, the local
// server is running and the page also lets visitors run any random seed.

const NS = "http://www.w3.org/2000/svg";
const ORDER = ["regime_bank", "shift_aware", "ks_retrain", "static"];
const SLOT = { regime_bank: "--s1", shift_aware: "--s2", ks_retrain: "--s3", static: "--s4" };
const DASH = { regime_bank: "", shift_aware: "", ks_retrain: "7 4", static: "1 5" };
const WIDTH = { regime_bank: 2.8, shift_aware: 2, ks_retrain: 2, static: 2.4 };
const SHIFT_NAMES = {
  covariate: "Harmless shift", concept: "Harmful shift", return: "Market recovers", concept2: "Harmful shift returns",
};

const $ = (id) => document.getElementById(id);
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const state = { data: null, index: [], scenario: null, focus: "regime_bank", charts: [], live: false };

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
const signed = (v, d = 1) => (Math.abs(v) < 0.5 * 10 ** -d ? "0" : (v > 0 ? "+" : "−") + Math.abs(v).toFixed(d));
const color = (p) => css(SLOT[p]);

// ---------------------------------------------------------------- charts

function drawChart(host, spec) {
  host.querySelector("svg")?.remove();
  const { x, series, domain, fmt, ref, shifts, events, label } = spec;
  const W = Math.max(host.clientWidth, 320), H = 230;
  const m = { l: 48, r: 14, t: 22, b: 26 };
  const [y0, y1] = domain;
  const sx = (v) => m.l + ((v - x[0]) / (x[x.length - 1] - x[0])) * (W - m.l - m.r);
  const sy = (v) => H - m.b - ((v - y0) / (y1 - y0)) * (H - m.t - m.b);
  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": label }, host);

  const axis = svg("g", { class: "axis" }, root);
  const yTicks = niceTicks(y0, y1, 4);
  for (const t of yTicks) {
    svg("line", { x1: m.l, x2: W - m.r, y1: sy(t), y2: sy(t), class: "gridline" }, axis);
    svg("text", { x: m.l - 8, y: sy(t) + 4, "text-anchor": "end" }, axis).textContent = fmt.axis(t);
  }
  for (let t = Math.ceil(x[0] / 5) * 5; t <= x[x.length - 1]; t += 5) {
    svg("text", { x: sx(t), y: H - 8, "text-anchor": "middle" }, axis).textContent = t + " min";
  }
  if (ref != null) svg("line", { x1: m.l, x2: W - m.r, y1: sy(ref), y2: sy(ref), class: "refline" }, root);
  for (const s of shifts) {
    if (s.t < x[0] || s.t > x[x.length - 1]) continue;
    svg("line", { x1: sx(s.t), x2: sx(s.t), y1: m.t - 4, y2: H - m.b, class: "shiftline" }, root);
    const t = svg("text", { x: sx(s.t) + 4, y: m.t + 6, class: "shiftlabel" }, root);
    t.textContent = SHIFT_NAMES[s.label] || s.label;
  }
  for (const s of [...series].reverse()) {  // first series (ours) is drawn last, so it stays on top
    const d = s.values.map((v, i) => (v == null ? "" : `${i && s.values[i - 1] != null ? "L" : "M"}${sx(x[i]).toFixed(1)},${sy(v).toFixed(1)}`)).join("");
    svg("path", {
      d, fill: "none", stroke: s.color, "stroke-width": s.width, "stroke-dasharray": s.dash,
      "stroke-linejoin": "round", "stroke-linecap": "round",
    }, root);
  }
  if (events) drawEvents(root, events, sx, H - m.b - 10, color(state.focus));

  const cross = svg("line", { y1: m.t - 4, y2: H - m.b, class: "cross", visibility: "hidden" }, root);
  const dots = series.map((s) => svg("circle", { r: 4, fill: s.color, stroke: css("--bg"), "stroke-width": 2, visibility: "hidden" }, root));
  const catcher = svg("rect", { x: m.l, y: m.t - 4, width: W - m.l - m.r, height: H - m.t - m.b + 4, fill: "transparent" }, root);
  const chart = {
    setCross(i) {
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
      return `<div class="h">Minute ${x[i].toFixed(1)}</div>${rows.join("")}`;
    },
  };
  catcher.addEventListener("mousemove", (e) => {
    const box = root.getBoundingClientRect();
    const px = ((e.clientX - box.left) / box.width) * W;
    const v = x[0] + ((px - m.l) / (W - m.l - m.r)) * (x[x.length - 1] - x[0]);
    let i = Math.round(((v - x[0]) / (x[x.length - 1] - x[0])) * (x.length - 1));
    i = Math.max(0, Math.min(x.length - 1, i));
    state.charts.forEach((c) => c.setCross(i));
    showTip(chart.tip(i), e.clientX, e.clientY);
  });
  catcher.addEventListener("mouseleave", () => { state.charts.forEach((c) => c.hide()); $("tip").hidden = true; });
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
    const label = { alarm_perf: "Performance alarm", alarm_feature: "Input alarm", reweight: "Reweighted the calibration data", refit_new: "Retrained and adopted the new model", refit_old: "Retrained, kept the old model", switch: "Switched to a stored model" }[e.type];
    svg("title", {}, node).textContent = `${label} at minute ${e.t.toFixed(1)}`;
  }
}

function niceTicks(lo, hi, n) {
  const span = hi - lo, raw = span / n, pow = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((k) => k * pow).find((s) => s >= raw);
  const out = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi + 1e-9; t += step) out.push(+t.toFixed(10));
  return out;
}

function showTip(content, cx, cy) {
  const tip = $("tip");
  tip.innerHTML = content; // built only from numbers and fixed policy names
  tip.hidden = false;
  const w = tip.offsetWidth, h = tip.offsetHeight;
  tip.style.left = Math.min(cx + 16, window.innerWidth - w - 8) + "px";
  tip.style.top = Math.min(cy + 12, window.innerHeight - h - 8) + "px";
}

// ---------------------------------------------------------------- page

function seriesFor(key) {
  return ORDER.filter((p) => state.data.policies[p]).map((p) => ({
    name: state.data.policies[p].label, color: color(p), dash: DASH[p], width: WIDTH[p],
    values: state.data.policies[p][key],
  }));
}

function render() {
  const d = state.data;
  if (!d) return;
  $("title").textContent = d.title + (d.seed ? ` (seed ${d.seed})` : "");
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
    ["Market-maker value (ticks per step)", (s) => s["all.value"], (v) => (v == null ? "n/a" : signed(v, 3)), (v) => v],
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
  const focusEvents = d.policies[state.focus]?.events || [];
  const specs = [
    ["c-acc", { series: seriesFor("accuracy"), domain: [0, 1], fmt: { axis: (v) => Math.round(v * 100) + "%", tip: pct }, events: focusEvents, label: "Rolling accuracy of each policy over time" }],
    ["c-cov", { series: seriesFor("coverage"), domain: [Math.max(0, Math.floor(Math.min(...ORDER.flatMap((p) => d.policies[p]?.coverage || [1])) * 10) / 10 - 0.05), 1], fmt: { axis: (v) => Math.round(v * 100) + "%", tip: pct }, ref: d.target_coverage, label: "Rolling coverage of each policy against the 90 percent target" }],
  ];
  const val = seriesFor("value"), all = val.flatMap((s) => s.values);
  const lo = Math.min(0, ...all), hi = Math.max(0, ...all), pad = (hi - lo) * 0.06 || 1;
  specs.push(["c-val", { series: val, domain: [lo - pad, hi + pad], fmt: { axis: (v) => signed(v, 0), tip: (v) => signed(v, 1) + " ticks" }, ref: 0, label: "Cumulative market-maker value of each policy" }]);
  state.charts = specs.map(([id, spec]) => drawChart($(id), { ...spec, x: d.x, shifts: d.shifts }));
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
  for (let i = 11; i < d.x.length; i += 12) {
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

async function loadScenario(name) {
  state.scenario = name;
  document.querySelectorAll("#tabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.s === name)));
  const res = await fetch(`data/${name}_seed0.json`);
  state.data = await res.json();
  render();
}

function buildTabs() {
  const tabs = $("tabs");
  for (const s of state.index) {
    const b = html("button", { role: "tab", "data-s": s.scenario, "aria-selected": "false" }, s.title);
    b.addEventListener("click", () => { history.replaceState(null, "", "#" + s.scenario); loadScenario(s.scenario); });
    tabs.append(b);
  }
  const focus = $("focus");
  for (const p of ORDER) focus.append(html("option", { value: p }, { regime_bank: "Shift-aware + regime memory", shift_aware: "Shift-aware, no memory", ks_retrain: "Retrain on every KS alarm", static: "Static" }[p]));
  focus.addEventListener("change", () => { state.focus = focus.value; renderCharts(); });
}

async function setupLive() {
  try {
    const r = await fetch("api/status");
    if (!r.ok) return;
    state.live = (await r.json()).live === true;
  } catch { return; }
  if (!state.live) return;
  const form = $("run");
  form.hidden = false;
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const seed = Number($("seed").value), btn = $("runBtn"), msg = $("runMsg");
    if (!Number.isInteger(seed) || seed < 0 || seed > 10000) { msg.textContent = "Use a whole number from 0 to 10000."; return; }
    btn.disabled = true;
    msg.textContent = "Running. This takes about a minute.";
    const start = await fetch(`api/run?scenario=${encodeURIComponent(state.scenario)}&seed=${seed}`, { method: "POST" });
    if (!start.ok && start.status !== 409) { msg.textContent = "Could not start the run."; btn.disabled = false; return; }
    for (;;) {
      await new Promise((ok) => setTimeout(ok, 1500));
      const job = await (await fetch("api/job")).json();
      if (job.state === "done") {
        state.data = await (await fetch("api/result")).json();
        msg.textContent = `Showing seed ${seed}.`;
        render();
        break;
      }
      if (job.state === "error") { msg.textContent = "The run failed: " + job.error; break; }
    }
    btn.disabled = false;
  });
}

async function main() {
  state.index = await (await fetch("data/index.json")).json();
  buildTabs();
  const wanted = location.hash.slice(1);
  await loadScenario(state.index.some((s) => s.scenario === wanted) ? wanted : state.index[0].scenario);
  setupLive();
  let timer;
  new ResizeObserver(() => { clearTimeout(timer); timer = setTimeout(renderCharts, 120); }).observe($("c-acc"));
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", render);
}
main();
