"use strict";

/* Candlestick chart for the live price. A plain-JavaScript port of the look of the "Candle Chart"
 * component from 21st.dev: candles with wicks, a last-price badge on the price axis, a crosshair that
 * reads the exact bar, a strip under the candles, and wheel / drag zoom on the axes. That component
 * draws seeded demo data, so none of its data code is used: every candle here is built by the page from
 * the real price samples.
 *
 *   SureCandles.draw(host, { candles, kind, fmt, xFmt, label, height, up, down, tip, hideTip })
 *   candles: [{ t, o, h, l, c, n, v }] oldest first; t in minutes; n = samples in the candle;
 *            v (optional) = the strip value, here the order-book activity (size added or taken at the
 *            best five levels), which is NOT traded volume: the exchange feed used has none.
 *   kind: "candles" or "line" (the close of each candle).
 * Optional, for the forecast chart: step (minutes per candle), marks [{ call, hit, sure }] aligned to
 * candles (a triangle for each forecast: up under the candle, down over it, filled when it was right),
 * bands [{ from, to, kind }] and shifts [{ t, name }] in minutes, extraTip(i) for one more tooltip row.
 * Optional, for the live dashboard: axis "right" (price scale on the right), volume true (the strip),
 * volH (its height), yScale (price zoom, 1 = fit), glide (slide left when a new candle opens), and
 * onZoom({ y, n, volH, pan } | { reset }) which is called by the wheel and drag gestures: on the axes (price
 * zoom, number of candles, strip height) and on the plot itself (drag sideways, or swipe: pan = whole
 * candles to move back in time, negative = forward). maxSlots / minSlotsLimit bound the number of candles.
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

  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

  function draw(host, spec) {
    const { candles, kind = "candles", fmt, xFmt, label, up, down } = spec;
    if (!candles || candles.length < 2) { host.querySelector(":scope > svg")?.remove(); host._cs = null; return null; }
    // A live chart keeps its <svg> and only has its contents swapped: nothing leaves the page, so it never flashes.
    const reuse = spec.still && host._candleSvg && host._candleSvg.parentNode === host ? host._candleSvg : null;
    if (!reuse) host.querySelector(":scope > svg")?.remove();  // also the line chart this one replaces
    const W = Math.max(host.clientWidth, 320), H = spec.height || 260;
    const right = spec.axis === "right";
    const hasVol = !!spec.volume && candles.some((k) => k.v > 0);
    const volH = hasVol ? clamp(spec.volH || 56, 24, 140) : 0, gap = hasVol ? 12 : 0;
    const m = right ? { l: 14, r: 74, t: 14, b: 26 } : { l: 72, r: 14, t: 14, b: 26 };
    const plotB = H - m.b - volH - gap, volTop = plotB + gap;  // bottom of the price pane, top of the strip
    const lo0 = Math.min(...candles.map((k) => k.l)), hi0 = Math.max(...candles.map((k) => k.h));
    const pad = (hi0 - lo0) * 0.08 || Math.abs(hi0) * 1e-4 || 1;
    const mid0 = (lo0 + hi0) / 2, half = ((hi0 - lo0) / 2 + pad) * (spec.yScale || 1);  // yScale zooms around the middle
    const lo = mid0 - half, hi = mid0 + half;
    // Always lay out at least minSlots columns, so a few candles stay thin instead of stretching into boxes.
    const slots = Math.max(candles.length, spec.minSlots || 40);
    const slot = (W - m.l - m.r) / slots, body = Math.min(Math.max(1, slot * 0.62), 14);
    const sx = (i) => m.l + slot * (i + 0.5);
    const sy = (v) => plotB - ((v - lo) / (hi - lo)) * (plotB - m.t);
    const ink = getComputedStyle(document.documentElement).getPropertyValue("--muted").trim() || "#667085";
    const step = spec.step || (candles[1].t - candles[0].t) || 1, t0 = candles[0].t;

    // When a new candle has opened, the whole picture slides one slot to the left instead of jumping.
    const prev = host._cs;
    const shift = spec.glide && prev && prev.step === step && Math.abs(prev.slot - slot) < 1e-6 ? Math.round((t0 - prev.t0) / step) : 0;

    const root = reuse || el("svg", { class: "candles", role: "img" }, host);
    if (reuse) root.replaceChildren();
    root.setAttribute("viewBox", `0 0 ${W} ${H}`); root.setAttribute("aria-label", label);
    if (spec.still) host._candleSvg = root;
    if (spec.still || document.documentElement.dataset.redraw) { root.style.animation = "none"; root.dataset.still = "1"; }  // a live chart or a rebuild: no fade-in
    const cid = "cc-clip-" + (host.id || "chart");
    const defs = el("defs", {}, root);
    el("rect", { x: m.l, y: m.t - 4, width: W - m.l - m.r, height: H - m.b - m.t + 4 + 22 }, el("clipPath", { id: cid }, defs));

    const axis = el("g", { class: "axis" }, root);
    for (const v of niceTicks(lo, hi, 4)) {
      const y = sy(v);
      if (y < m.t - 2 || y > plotB + 2) continue;
      const crowded = right && Math.abs(y - sy(candles[candles.length - 1].c)) < 11;  // the last-price badge sits here
      el("line", { x1: m.l, x2: W - m.r, y1: y, y2: y, class: "gridline" }, axis);
      if (!crowded) el("text", right ? { x: W - m.r + 8, y: y + 4 } : { x: m.l - 8, y: y + 4, "text-anchor": "end" }, axis).textContent = fmt(v);
    }
    if (hasVol) {
      el("line", { x1: m.l, x2: W - m.r, y1: volTop - gap / 2, y2: volTop - gap / 2, class: "gridline" }, axis);
      el("text", { x: m.l + 4, y: volTop + 10, class: "strip-label" }, axis).textContent = spec.volLabel || "Book activity";
    }

    const scroll = el("g", { class: "scroll" }, el("g", { "clip-path": `url(#${cid})` }, root));
    const every = Math.max(1, Math.ceil(slots / Math.max(2, Math.floor((W - m.l - m.r) / 84))));  // labels about 84 px apart
    const labels = el("g", { class: "axis" }, scroll);
    for (let i = 0; i < candles.length; i += every) {
      if (sx(i) - m.l < 22 || W - m.r - sx(i) < 22) continue;  // would be cut off by an edge
      el("text", { x: sx(i), y: H - 8, "text-anchor": "middle" }, labels).textContent = xFmt(candles[i].t);
    }

    // A time in minutes to an x position, when the caller says how long one candle is.
    const sxT = (t) => m.l + slot * ((t - t0) / step);
    for (const b of spec.bands || []) {
      const bx = Math.max(sxT(b.from), m.l), bw = Math.max(Math.min(sxT(b.to), W - m.r) - bx, 1);
      el("rect", { x: bx, y: m.t - 4, width: bw, height: plotB - m.t + 4, class: `band band-${b.kind}` }, scroll);
      if (bw > 64) el("text", { x: bx + 5, y: plotB - 6, class: "bandlabel" }, scroll).textContent = b.kind === "stand" ? "Standing down" : "Remapped";
    }
    for (const sh of spec.shifts || []) {
      if (sh.t < t0 || sh.t > t0 + step * candles.length) continue;
      el("line", { x1: sxT(sh.t), x2: sxT(sh.t), y1: m.t - 4, y2: plotB, class: "shiftline" }, scroll);
      el("text", { x: sxT(sh.t) + 4, y: m.t + 6, class: "shiftlabel" }, scroll).textContent = sh.name;
    }

    const last = candles[candles.length - 1];
    const trend = last.c >= candles[0].o ? up : down;
    const vbars = [];
    if (hasVol) {
      const vmax = Math.max(...candles.map((k) => k.v || 0)) || 1;
      candles.forEach((k, i) => {
        const h = Math.max(((k.v || 0) / vmax) * volH, k.v > 0 ? 1.5 : 0);
        vbars.push(el("rect", { x: sx(i) - body / 2, y: H - m.b - h, width: body, height: h, fill: k.c >= k.o ? up : down, "fill-opacity": 0.6, rx: 1 }, scroll));
      });
    }
    const cgs = [];
    if (kind === "line") {
      const pts = candles.map((k, i) => `${sx(i).toFixed(1)},${sy(k.c).toFixed(1)}`);
      el("path", { d: `M${pts.join("L")}L${sx(candles.length - 1)},${plotB}L${sx(0)},${plotB}Z`, fill: trend, opacity: 0.08 }, scroll);
      el("path", { d: `M${pts.join("L")}`, fill: "none", stroke: trend, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }, scroll);
    } else {
      candles.forEach((k, i) => {
        const color = k.c >= k.o ? up : down;
        const g = el("g", { class: "candle" }, scroll);
        el("line", { x1: sx(i), x2: sx(i), y1: sy(k.h), y2: sy(k.l), stroke: color, "stroke-width": 1.4 }, g);
        const top = sy(Math.max(k.o, k.c)), bottom = sy(Math.min(k.o, k.c));
        el("rect", { x: sx(i) - body / 2, y: top, width: body, height: Math.max(1.5, bottom - top), fill: color, rx: 1 }, g);
        cgs.push(g);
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
        }, scroll);
      });
    }
    // The last price: a dotted guide, and on a right-hand scale a badge with the number on the axis.
    el("line", { x1: m.l, x2: W - m.r, y1: sy(last.c), y2: sy(last.c), stroke: trend, "stroke-opacity": 0.55, "stroke-dasharray": "2 4" }, root);
    const badge = (v, color, filled, parent) => {
      const g = el("g", {}, parent), y = clamp(sy(v), m.t + 8, plotB - 8) - 8;
      el("rect", { x: W - m.r + 2, y, width: m.r - 4, height: 16, rx: 4, fill: filled ? color : "var(--glass-fill-strong, #fff)", stroke: color, "stroke-opacity": filled ? 0 : 0.8 }, g);
      el("text", { x: W - m.r + 7, y: y + 11.5, class: "badge", fill: filled ? "#fff" : color }, g).textContent = fmt(v);
      return g;
    };
    if (right) badge(last.c, trend, true, root);

    const cross = el("g", { visibility: "hidden", "pointer-events": "none" }, root);
    const vline = el("line", { y1: m.t, y2: H - m.b, stroke: ink, "stroke-opacity": 0.5 }, cross);
    const hline = el("line", { x1: m.l, x2: W - m.r, stroke: ink, "stroke-opacity": 0.4, "stroke-dasharray": "3 3" }, cross);
    const dot = el("circle", { r: 3.5, stroke: "var(--glass-fill-strong, #fff)", "stroke-width": 1.5 }, cross);
    const tag = el("g", {}, cross);
    const catcher = el("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent" }, root);
    const leave = () => { cross.setAttribute("visibility", "hidden"); cgs.forEach((g) => g.removeAttribute("opacity")); vbars.forEach((b) => b.setAttribute("fill-opacity", 0.6)); spec.hideTip(); };
    const hover = (cx, cy) => {
      const box = root.getBoundingClientRect();
      const px = ((cx - box.left) / box.width) * W;
      const i = clamp(Math.floor((px - m.l) / slot), 0, candles.length - 1);
      const k = candles[i], chg = ((k.c - k.o) / k.o) * 100, color = k.c >= k.o ? up : down;
      vline.setAttribute("x1", sx(i)); vline.setAttribute("x2", sx(i));
      hline.setAttribute("y1", sy(k.c)); hline.setAttribute("y2", sy(k.c));
      dot.setAttribute("cx", sx(i)); dot.setAttribute("cy", sy(k.c)); dot.setAttribute("fill", color);
      dot.setAttribute("visibility", kind === "line" || sy(k.c) > plotB || sy(k.c) < m.t ? "hidden" : "visible");
      hline.setAttribute("visibility", sy(k.c) > plotB || sy(k.c) < m.t ? "hidden" : "visible");
      tag.replaceChildren();
      if (right && sy(k.c) <= plotB && sy(k.c) >= m.t) badge(k.c, color, false, tag);
      cross.setAttribute("visibility", "visible");
      cgs.forEach((g, j) => g.setAttribute("opacity", j === i ? 1 : 0.45));
      vbars.forEach((b, j) => b.setAttribute("fill-opacity", j === i ? 0.8 : 0.28));
      const row = (name, v) => `<div class="r"><span class="k">${name}</span><b>${fmt(v)}</b></div>`;
      spec.tip(
        `<div class="h">${xFmt(k.t)} in</div>${row("Open", k.o)}${row("High", k.h)}${row("Low", k.l)}${row("Close", k.c)}` +
          `<div class="r"><span class="k">${k.c >= k.o ? "Closed higher" : "Closed lower"}</span><b>${chg >= 0 ? "+" : "−"}${Math.abs(chg).toFixed(3)}%</b></div>` +
          (hasVol ? `<div class="r"><span class="k">${spec.volLabel || "Book activity"}</span><b>${(k.v || 0).toLocaleString(undefined, { maximumFractionDigits: k.v >= 100 ? 0 : 2 })}</b></div>` : "") +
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

    host._cs = { spec, root, W, H, m, plotB, volTop, volH, hasVol, right, slot, step, t0 };
    if (spec.onZoom) wire(host);
    if (shift >= 1 && shift <= 3 && !document.documentElement.dataset.redraw && !matchMedia("(prefers-reduced-motion: reduce)").matches) {
      scroll.animate([{ transform: `translateX(${shift * slot}px)` }, { transform: "translateX(0)" }], { duration: 320, easing: "cubic-bezier(0.22, 1, 0.36, 1)" });
    }
    return { hide: leave, replay };
  }

  // Gestures, wired once per host (the picture inside is rebuilt every second, so a handler on a piece of it
  // would be lost half way through a drag): the wheel or a vertical drag on the price scale zooms the price,
  // the wheel on the time row (or a pinch, or + and - on the keyboard) changes how many candles show, a drag on the divider resizes the
  // strip, a sideways drag or swipe on the plot scrolls back and forward in time, and a double click on an
  // axis puts everything back.
  function wire(host) {
    if (host._wired) return;
    host._wired = true;
    host.style.touchAction = "pan-y";  // a sideways finger drag scrolls the chart; a vertical one still scrolls the page
    host.tabIndex = 0;  // the keyboard has no buttons to press, so the chart itself takes the keys
    host.setAttribute("aria-label", "Candle chart. Arrow keys scroll in time, plus and minus zoom, Home resets");
    const touches = new Map();  // fingers down: two of them pinch
    const where = (e) => {
      const g = host._cs;
      if (!g) return null;
      const box = g.root.getBoundingClientRect();
      if (!box.width || !box.height) return null;
      const x = ((e.clientX - box.left) / box.width) * g.W, y = ((e.clientY - box.top) / box.height) * g.H;
      const inX = x >= g.m.l && x <= g.W - g.m.r;
      const zone = (g.right ? x > g.W - g.m.r : x < g.m.l) && y >= 0 && y <= g.H - g.m.b ? "price"
        : y > g.H - g.m.b && y <= g.H && inX ? "time"
        : g.hasVol && inX && Math.abs(y - (g.volTop - 6)) < 7 ? "divider" : "plot";
      return { g, x, y, zone, box };
    };
    host.addEventListener("wheel", (e) => {
      const w = where(e);
      if (!w || !w.g.spec.onZoom) return;
      if (w.zone === "price") { e.preventDefault(); w.g.spec.onZoom({ y: clamp((w.g.spec.yScale || 1) * Math.exp(e.deltaY * 0.0016), 0.25, 4) }); }
      else if (w.zone === "time" || e.ctrlKey || e.metaKey) {  // a pinch on a trackpad arrives as a ctrl + wheel
        e.preventDefault();
        const d = Math.abs(e.deltaX) > Math.abs(e.deltaY) ? e.deltaX : e.deltaY;
        w.g.spec.onZoom({ n: clamp(Math.round(w.g.spec.minSlots * Math.exp(d * (e.ctrlKey ? 0.01 : 0.002))), w.g.spec.minSlotsLimit || 12, w.g.spec.maxSlots || 200) });
      } else if (w.zone === "plot" && (Math.abs(e.deltaX) > Math.abs(e.deltaY) || e.shiftKey)) {  // a sideways swipe: scroll in time
        e.preventDefault();
        const dx = Math.abs(e.deltaX) > Math.abs(e.deltaY) ? e.deltaX : e.deltaY;
        host._wacc = (host._wacc || 0) + (dx * (w.g.W / w.box.width)) / w.g.slot;  // left (positive) = later: swipe right goes back
        const k = Math.trunc(host._wacc);
        if (k) { host._wacc -= k; w.g.spec.onZoom({ pan: -k }); }
      }
    }, { passive: false });
    host.addEventListener("keydown", (e) => {
      const s = host._cs?.spec;
      if (!s?.onZoom || e.ctrlKey || e.metaKey || e.altKey) return;
      const lim = (n) => clamp(Math.round(n), s.minSlotsLimit || 12, s.maxSlots || 200);
      const z = e.key === "ArrowLeft" ? { pan: 1 } : e.key === "ArrowRight" ? { pan: -1 }
        : e.key === "+" || e.key === "=" ? { n: lim(s.minSlots * 0.8) } : e.key === "-" ? { n: lim(s.minSlots * 1.25) }
        : e.key === "Home" || e.key === "Escape" ? { reset: true } : null;
      if (!z) return;
      e.preventDefault();
      s.onZoom(z);
    });
    host.addEventListener("pointerdown", (e) => {
      const w = where(e);
      if (!w || !w.g.spec.onZoom) return;
      if (e.pointerType === "touch") {
        touches.set(e.pointerId, [e.clientX, e.clientY]);
        if (touches.size === 2) {  // a second finger turns the drag into a pinch
          const [a, b] = [...touches.values()];
          host._drag = null; host._hv = null; host.style.cursor = "";
          host._pinch = { d0: Math.hypot(a[0] - b[0], a[1] - b[1]) || 1, n0: w.g.spec.minSlots, last: Math.round(w.g.spec.minSlots) };
          w.g.spec.hideTip();
          return;
        }
        if (touches.size > 2) return;
      }
      if ((e.button || 0) !== 0) return;
      if (w.zone === "plot") {  // grab the chart and move it in time
        host._drag = { zone: "plot", x: e.clientX, acc: 0 };
        w.g.spec.hideTip();
        host._hv = null;  // or the tip would come back on the next redraw, in the middle of the drag
        host.style.cursor = "grabbing";
        host.setPointerCapture?.(e.pointerId);
        e.preventDefault();
        return;
      }
      if (w.zone !== "price" && w.zone !== "divider") return;
      host._drag = { zone: w.zone, y0: e.clientY, s0: w.g.spec.yScale || 1, v0: w.g.volH };
      host.setPointerCapture?.(e.pointerId);
      e.preventDefault();
    });
    host.addEventListener("pointermove", (e) => {
      if (touches.has(e.pointerId)) touches.set(e.pointerId, [e.clientX, e.clientY]);
      const P = host._pinch, s = host._cs?.spec;
      if (P) {  // pinch: fingers apart = fewer candles, together = more
        if (s?.onZoom && touches.size >= 2) {
          const [a, b] = [...touches.values()];
          const n = clamp(Math.round((P.n0 * P.d0) / Math.max(1, Math.hypot(a[0] - b[0], a[1] - b[1]))), s.minSlotsLimit || 12, s.maxSlots || 200);
          if (n !== P.last) { P.last = n; s.onZoom({ n }); }
        }
        return;
      }
      const d = host._drag;
      if (d) {
        const g = host._cs;
        if (!g) { host._drag = null; return; }
        const box = g.root.getBoundingClientRect(), h = box.height;
        if (d.zone === "plot") {  // dragging right shows earlier candles
          d.acc += ((e.clientX - d.x) * (g.W / box.width)) / g.slot;
          d.x = e.clientX;
          const k = Math.trunc(d.acc);
          if (k) { d.acc -= k; g.spec.onZoom({ pan: k }); }
          return;
        }
        if (d.zone === "price") g.spec.onZoom({ y: clamp(d.s0 * Math.exp(((e.clientY - d.y0) / h) * 2.2), 0.25, 4) });  // down = zoom out, like the wheel
        else g.spec.onZoom({ volH: clamp(d.v0 - ((e.clientY - d.y0) / h) * g.H, 24, 140) });
        return;
      }
      const w = where(e);
      host.style.cursor = !w ? "" : w.zone === "price" || w.zone === "divider" ? "ns-resize" : w.zone === "time" ? "ew-resize" : "grab";
    });
    const end = (e) => {
      touches.delete(e.pointerId);
      if (touches.size < 2) host._pinch = null;
      if (host._drag?.zone === "plot") host.style.cursor = "grab";
      host._drag = null;
    };
    host.addEventListener("pointerup", end);
    host.addEventListener("pointercancel", end);
    host.addEventListener("dblclick", (e) => { const w = where(e); if (w && w.zone !== "plot" && w.g.spec.onZoom) w.g.spec.onZoom({ reset: true }); });
  }

  window.SureCandles = { draw };
})();
