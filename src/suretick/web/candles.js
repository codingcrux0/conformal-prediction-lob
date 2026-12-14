"use strict";

/* Candlestick chart for the live price. A plain-JavaScript port of the idea in the "Candle Chart"
 * component from 21st.dev (candles with wicks, a last-price guide and a crosshair that reads the exact
 * bar). That component draws seeded demo data and has no data input of its own, so none of its data
 * code is used: every candle here is built by the page from the real price samples. Volume, a resize
 * handle and wheel zoom were left out because the feed gives no traded volume and the page already
 * fits the chart to its width.
 *
 *   SureCandles.draw(host, { candles, kind, fmt, xFmt, label, height, up, down, tip, hideTip })
 *   candles: [{ t, o, h, l, c, n }] oldest first; t in minutes; n = samples in the candle.
 *   kind: "candles" or "line" (the close of each candle).
 * Optional, for the forecast chart: step (minutes per candle), marks [{ call, hit, sure }] aligned to
 * candles (a triangle for each forecast: up under the candle, down over it, filled when it was right),
 * bands [{ from, to, kind }] and shifts [{ t, name }] in minutes, extraTip(i) for one more tooltip row.
 */
(function () {
  const NS = "http://www.w3.org/2000/svg";
  const el = (tag, attrs, parent) => {
    const n = document.createElementNS(NS, tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(n);
    return n;
  };

  function niceTicks(lo, hi, n) {
    const raw = (hi - lo) / n;
    const mag = 10 ** Math.floor(Math.log10(raw));
    const step = [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= raw) || raw;
    const out = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(v);
    return out;
  }

  function draw(host, spec) {
    const { candles, kind = "candles", fmt, xFmt, label, up, down } = spec;
    if (!candles || candles.length < 2) { host.querySelector(":scope > svg")?.remove(); return null; }
    // A live chart keeps its <svg> and only has its contents swapped: nothing leaves the page, so it never flashes.
    const reuse = spec.still && host._candleSvg && host._candleSvg.parentNode === host ? host._candleSvg : null;
    if (!reuse) host.querySelector(":scope > svg")?.remove();  // also the line chart this one replaces
    const W = Math.max(host.clientWidth, 320), H = spec.height || 260;
    const m = { l: 72, r: 14, t: 14, b: 26 };
    const lo0 = Math.min(...candles.map((k) => k.l)), hi0 = Math.max(...candles.map((k) => k.h));
    const pad = (hi0 - lo0) * 0.08 || Math.abs(hi0) * 1e-4 || 1;
    const lo = lo0 - pad, hi = hi0 + pad;
    // Always lay out at least minSlots columns, so a few candles stay thin instead of stretching into boxes.
    const slots = Math.max(candles.length, spec.minSlots || 40);
    const slot = (W - m.l - m.r) / slots, body = Math.min(Math.max(1, slot * 0.62), 14);
    const sx = (i) => m.l + slot * (i + 0.5);
    const sy = (v) => H - m.b - ((v - lo) / (hi - lo)) * (H - m.t - m.b);
    const ink = getComputedStyle(document.documentElement).getPropertyValue("--muted").trim() || "#667085";

    const root = reuse || el("svg", { class: "candles", role: "img" }, host);
    if (reuse) root.replaceChildren();
    root.setAttribute("viewBox", `0 0 ${W} ${H}`); root.setAttribute("aria-label", label);
    if (spec.still) host._candleSvg = root;
    if (spec.still || document.documentElement.dataset.redraw) { root.style.animation = "none"; root.dataset.still = "1"; }  // a live chart or a rebuild: no fade-in
    const axis = el("g", { class: "axis" }, root);
    for (const v of niceTicks(lo, hi, 4)) {
      el("line", { x1: m.l, x2: W - m.r, y1: sy(v), y2: sy(v), class: "gridline" }, axis);
      el("text", { x: m.l - 8, y: sy(v) + 4, "text-anchor": "end" }, axis).textContent = fmt(v);
    }
    const every = Math.max(1, Math.ceil(slots / Math.max(2, Math.floor((W - m.l - m.r) / 84))));  // labels about 84 px apart
    for (let i = 0; i < candles.length; i += every) {
      el("text", { x: sx(i), y: H - 8, "text-anchor": "middle" }, axis).textContent = xFmt(candles[i].t);
    }

    // A time in minutes to an x position, when the caller says how long one candle is.
    const step = spec.step || (candles[1].t - candles[0].t) || 1, t0 = candles[0].t;
    const sxT = (t) => m.l + slot * ((t - t0) / step);
    for (const b of spec.bands || []) {
      const bx = Math.max(sxT(b.from), m.l), bw = Math.max(Math.min(sxT(b.to), W - m.r) - bx, 1);
      el("rect", { x: bx, y: m.t - 4, width: bw, height: H - m.b - m.t + 4, class: `band band-${b.kind}` }, root);
      if (bw > 64) el("text", { x: bx + 5, y: H - m.b - 6, class: "bandlabel" }, root).textContent = b.kind === "stand" ? "Standing down" : "Remapped";
    }
    for (const sh of spec.shifts || []) {
      if (sh.t < t0 || sh.t > t0 + step * candles.length) continue;
      el("line", { x1: sxT(sh.t), x2: sxT(sh.t), y1: m.t - 4, y2: H - m.b, class: "shiftline" }, root);
      el("text", { x: sxT(sh.t) + 4, y: m.t + 6, class: "shiftlabel" }, root).textContent = sh.name;
    }

    const last = candles[candles.length - 1];
    const trend = last.c >= candles[0].o ? up : down;
    if (kind === "line") {
      const pts = candles.map((k, i) => `${sx(i).toFixed(1)},${sy(k.c).toFixed(1)}`);
      el("path", { d: `M${pts.join("L")}L${sx(candles.length - 1)},${H - m.b}L${sx(0)},${H - m.b}Z`, fill: trend, opacity: 0.08 }, root);
      el("path", { d: `M${pts.join("L")}`, fill: "none", stroke: trend, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }, root);
    } else {
      candles.forEach((k, i) => {
        const color = k.c >= k.o ? up : down;
        const g = el("g", { class: "candle" }, root);
        el("line", { x1: sx(i), x2: sx(i), y1: sy(k.h), y2: sy(k.l), stroke: color, "stroke-width": 1.4 }, g);
        const top = sy(Math.max(k.o, k.c)), bottom = sy(Math.min(k.o, k.c));
        el("rect", { x: sx(i) - body / 2, y: top, width: body, height: Math.max(1.5, bottom - top), fill: color, rx: 1 }, g);
      });
    }
    const marks = spec.marks || [];
    if (marks.length && slot >= 5) {  // one triangle per forecast: points the way the model expected the price to go
      const r = Math.min(slot * 0.36, 5);
      candles.forEach((k, i) => {
        const f = marks[i];
        if (!f || !f.call) return;
        const goUp = f.call > 0, color = goUp ? up : down, cx = sx(i);
        const cy = goUp ? sy(k.l) + r + 3 : sy(k.h) - r - 3, d = goUp ? -r : r;
        el("path", {
          d: `M${cx},${cy + d}L${cx - r},${cy - d}L${cx + r},${cy - d}Z`, class: "call",
          fill: f.hit ? color : "var(--bg, #fff)", stroke: color, "stroke-width": 1.3, opacity: f.sure ? 1 : 0.4,
        }, root);
      });
    }
    el("line", { x1: m.l, x2: W - m.r, y1: sy(last.c), y2: sy(last.c), stroke: trend, "stroke-opacity": 0.55, "stroke-dasharray": "2 4" }, root);

    const cross = el("line", { y1: m.t, y2: H - m.b, stroke: ink, "stroke-opacity": 0.5, visibility: "hidden" }, root);
    const catcher = el("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent" }, root);
    const dims = [...root.querySelectorAll(".candle")];
    const leave = () => { cross.setAttribute("visibility", "hidden"); dims.forEach((g) => g.removeAttribute("opacity")); spec.hideTip(); };
    const hover = (cx, cy) => {
      const box = root.getBoundingClientRect();
      const px = ((cx - box.left) / box.width) * W;
      const i = Math.max(0, Math.min(candles.length - 1, Math.floor((px - m.l) / slot)));
      const k = candles[i], chg = ((k.c - k.o) / k.o) * 100;
      cross.setAttribute("x1", sx(i)); cross.setAttribute("x2", sx(i)); cross.setAttribute("visibility", "visible");
      dims.forEach((g, j) => g.setAttribute("opacity", j === i ? 1 : 0.45));
      const row = (name, v) => `<div class="r"><span class="k">${name}</span><b>${fmt(v)}</b></div>`;
      spec.tip(
        `<div class="h">${xFmt(k.t)} in</div>${row("Open", k.o)}${row("High", k.h)}${row("Low", k.l)}${row("Close", k.c)}` +
          `<div class="r"><span class="k">${k.c >= k.o ? "Closed higher" : "Closed lower"}</span><b>${chg >= 0 ? "+" : "−"}${Math.abs(chg).toFixed(3)}%</b></div>` +
          (spec.extraTip ? spec.extraTip(i) : ""),
        cx, cy,
      );
    };
    catcher.addEventListener("pointermove", (e) => { host._hv = [e.clientX, e.clientY]; hover(e.clientX, e.clientY); });
    catcher.addEventListener("pointerleave", () => { host._hv = null; leave(); });
    // Called after a live redraw: if the pointer is still on the chart, show the crosshair and tip again.
    const replay = () => {
      const p = host._hv, r = catcher.getBoundingClientRect();
      if (!p) return;
      if (p[0] < r.left || p[0] > r.right || p[1] < r.top || p[1] > r.bottom) { host._hv = null; leave(); return; }
      hover(p[0], p[1]);
    };
    return { hide: leave, replay };
  }

  window.SureCandles = { draw };
})();
