"use strict";

/* Contour map: lines of equal value over a grid, drawn with marching squares on a canvas.
 * The line-drawing step (contour) follows the marching-squares code of "Topographic Lines"
 * from PrequelUI Animate (MIT, https://prequeluianimate.terravidhal.me), rewritten here in plain
 * JavaScript. Unlike that decorative background, this map never moves or bends the data: the lines
 * are exactly where the values are, and hovering a line explains it.
 */
(function () {
  // Adds the line segment(s) that cross one cell, for one level. a, b, c, d are the values at the
  // top-left, top-right, bottom-right and bottom-left corners; the cell is w wide and h tall (h may be negative).
  function contour(path, x, y, w, h, a, b, c, d, level) {
    const at = (from, to) => (from === to ? 0.5 : (level - from) / (to - from));
    const line = (p, q) => { path.moveTo(p[0], p[1]); path.lineTo(q[0], q[1]); };
    const top = () => [x + at(a, b) * w, y];
    const right = () => [x + w, y + at(b, c) * h];
    const bottom = () => [x + at(d, c) * w, y + h];
    const left = () => [x, y + at(a, d) * h];
    const code = (a > level ? 8 : 0) | (b > level ? 4 : 0) | (c > level ? 2 : 0) | (d > level ? 1 : 0);
    switch (code) {
      case 0: case 15: return;
      case 1: case 14: line(left(), bottom()); return;
      case 2: case 13: line(bottom(), right()); return;
      case 3: case 12: line(left(), right()); return;
      case 4: case 11: line(top(), right()); return;
      case 6: case 9: line(top(), bottom()); return;
      case 7: case 8: line(left(), top()); return;
      default: {  // 5 and 10: the two diagonal corners are above; the middle decides how the lines join
        const centre = (a + b + c + d) / 4;
        if ((code === 5) === centre > level) { line(left(), top()); line(bottom(), right()); }
        else { line(left(), bottom()); line(top(), right()); }
      }
    }
  }

  const niceStep = (raw) => {
    const pow = 10 ** Math.floor(Math.log10(raw));
    return [1, 2, 2.5, 5, 10].map((k) => k * pow).find((s) => s >= raw);
  };
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

  // Position of v among the sorted values xs, as a fractional index (clamped).
  function frac(xs, v) {
    if (v <= xs[0]) return 0;
    if (v >= xs[xs.length - 1]) return xs.length - 1;
    let lo = 0, hi = xs.length - 1;
    while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (xs[mid] <= v) lo = mid; else hi = mid; }
    return lo + (v - xs[lo]) / (xs[hi] - xs[lo]);
  }

  /* spec: {
   *   x, y: increasing, evenly spaced axis values. field[j][i] is the value at (x[i], y[j]); NaN means no value.
   *   ref: a level worth marking (the promise), drawn in colour. tint(z) -> [r, g, b, alpha] shades the cells.
   *   fmt: { x, y, z } turn numbers into text. xLabel, yLabel, label (accessible name), hint (default readout).
   *   explain(p) -> { title, lines } for the pointer position p = { x, y, z, level, onLine }. tip(html, cx, cy), hideTip().
   * } */
  function draw(host, spec) {
    host.replaceChildren();
    const { x, y, field, ref, fmt, tint } = spec;
    const cols = x.length, rows = y.length;
    if (cols < 3 || rows < 3) return null;
    const W = Math.max(host.clientWidth, 320), H = spec.height || 300;
    const m = { l: 56, r: 26, t: 10, b: 36 };
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
    canvas.style.cssText = `width:${W}px;height:${H}px;display:block;touch-action:pan-y`;
    canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", spec.label);
    const read = document.createElement("div");
    read.className = "contour-read";
    host.append(canvas, read);
    const ctx = canvas.getContext("2d");
    const pw = W - m.l - m.r, ph = H - m.t - m.b;
    const x0 = x[0], x1 = x[cols - 1], y0 = y[0], y1 = y[rows - 1];
    const sx = (v) => m.l + ((v - x0) / (x1 - x0)) * pw;
    const sy = (v) => H - m.b - ((v - y0) / (y1 - y0)) * ph;

    // Levels: about a dozen evenly spaced lines, every fifth one heavier.
    let lo = Infinity, hi = -Infinity;
    for (const row of field) for (const v of row) if (v === v) { if (v < lo) lo = v; if (v > hi) hi = v; }
    if (!(hi > lo)) { read.textContent = "There is no change in this measure, so there are no lines to draw."; return null; }
    const step = niceStep((hi - lo) / 12);
    const levels = [];
    for (let k = Math.ceil(lo / step); k * step <= hi; k++) levels.push({ v: +(k * step).toFixed(10), major: k % 5 === 0 });
    const hasRef = ref != null && ref > lo && ref < hi;
    if (hasRef) {
      const near = levels.findIndex((l) => Math.abs(l.v - ref) < step * 0.5);
      if (near >= 0) levels.splice(near, 1);
      levels.push({ v: ref, major: true, ref: true });
    }

    // Shade of the cells, drawn from a tiny image that the browser smooths out. Cells without a value (the
    // averaging window would reach back before the start) are grey.
    const shade = document.createElement("canvas");
    shade.width = cols; shade.height = rows;
    const sctx = shade.getContext("2d"), img = sctx.createImageData(cols, rows);
    for (let j = 0; j < rows; j++) for (let i = 0; i < cols; i++) {
      const v = field[rows - 1 - j][i], o = (j * cols + i) * 4;  // image row 0 is the top
      const c = v !== v ? [148, 163, 184, 0.2] : tint ? tint(v) : null;
      if (c) { img.data[o] = c[0]; img.data[o + 1] = c[1]; img.data[o + 2] = c[2]; img.data[o + 3] = c[3] * 255; }
    }
    sctx.putImageData(img, 0, 0);

    const pathFor = (level) => {
      const p = new Path2D();
      for (let j = 0; j < rows - 1; j++) for (let i = 0; i < cols - 1; i++) {
        const a = field[j][i], b = field[j][i + 1], c = field[j + 1][i + 1], d = field[j + 1][i];
        if (a !== a || b !== b || c !== c || d !== d) continue;
        if (level < Math.min(a, b, c, d) || level > Math.max(a, b, c, d)) continue;
        const xa = sx(x[i]), ya = sy(y[j]);
        contour(p, xa, ya, sx(x[i + 1]) - xa, sy(y[j + 1]) - ya, a, b, c, d, level);
      }
      return p;
    };
    const paths = levels.map((l) => pathFor(l.v));

    const sample = (xv, yv) => {  // value under the pointer, by bilinear interpolation
      const fi = frac(x, xv), fj = frac(y, yv);
      const i = Math.min(cols - 2, Math.floor(fi)), j = Math.min(rows - 2, Math.floor(fj));
      const tx = fi - i, ty = fj - j;
      const v = field[j][i] * (1 - tx) * (1 - ty) + field[j][i + 1] * tx * (1 - ty) + field[j + 1][i] * (1 - tx) * ty + field[j + 1][i + 1] * tx * ty;
      return v;
    };

    const paint = (hover) => {
      const ink = css("--ink"), muted = css("--muted"), accent = css("--accent"), refColor = css("--s2");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, W, H);
      ctx.font = '11px Inter, system-ui, sans-serif';
      ctx.save();
      ctx.beginPath(); ctx.rect(m.l, m.t, pw, ph); ctx.clip();
      const cw = pw / (cols - 1), ch = ph / (rows - 1);  // a data point sits at the middle of its image pixel
      ctx.drawImage(shade, m.l - cw / 2, m.t - ch / 2, pw + cw, ph + ch);
      ctx.restore();
      // axes
      ctx.fillStyle = muted; ctx.strokeStyle = css("--line"); ctx.lineWidth = 1;
      ctx.textAlign = "center";
      const xs = niceStep((x1 - x0) / 6);
      for (let t = Math.ceil(x0 / xs) * xs; t <= x1 + 1e-9; t += xs) {
        ctx.fillText(fmt.x(t), sx(t), H - m.b + 15);
        ctx.beginPath(); ctx.moveTo(sx(t), H - m.b); ctx.lineTo(sx(t), H - m.b + 4); ctx.stroke();
      }
      ctx.textAlign = "right";
      const ys = niceStep((y1 - y0) / 4);
      for (let t = Math.ceil(y0 / ys) * ys; t <= y1 + 1e-9; t += ys) ctx.fillText(fmt.y(t), m.l - 8, sy(t) + 4);
      ctx.textAlign = "center";
      ctx.fillText(spec.xLabel, m.l + pw / 2, H - 6);
      ctx.save(); ctx.translate(12, m.t + ph / 2); ctx.rotate(-Math.PI / 2); ctx.fillText(spec.yLabel, 0, 0); ctx.restore();
      // lines
      ctx.save();
      ctx.beginPath(); ctx.rect(m.l, m.t, pw, ph); ctx.clip();
      ctx.lineCap = "round"; ctx.lineJoin = "round";
      levels.forEach((l, k) => {
        const on = hover && hover.k === k;
        ctx.strokeStyle = on ? accent : l.ref ? refColor : ink;
        ctx.globalAlpha = on ? 1 : l.ref ? 0.95 : l.major ? 0.66 : 0.28;
        ctx.lineWidth = on ? 3 : l.ref ? 2.2 : l.major ? 1.4 : 1;
        ctx.stroke(paths[k]);
      });
      ctx.globalAlpha = 1;
      if (hover) {
        ctx.fillStyle = ink; ctx.strokeStyle = css("--bg"); ctx.lineWidth = 2;
        ctx.beginPath(); ctx.arc(sx(hover.x), sy(hover.y), 4, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      }
      ctx.restore();
    };
    paint(null);
    read.textContent = spec.hint;

    const where = (e) => {
      const box = canvas.getBoundingClientRect();
      const px = ((e.clientX - box.left) / box.width) * W, py = ((e.clientY - box.top) / box.height) * H;
      if (px < m.l || px > W - m.r || py < m.t || py > H - m.b) return null;
      return { x: x0 + ((px - m.l) / pw) * (x1 - x0), y: y0 + ((H - m.b - py) / ph) * (y1 - y0), px, py };
    };
    const leave = () => { paint(null); spec.hideTip(); read.textContent = spec.hint; };
    canvas.addEventListener("pointermove", (e) => {
      const p = where(e);
      if (!p) { leave(); return; }
      const z = sample(p.x, p.y);
      if (z !== z) { paint(null); spec.hideTip(); read.textContent = spec.hint; return; }
      // How far is the nearest line, in pixels? Distance in value divided by how steeply the value changes per pixel.
      const e1 = 3, gx = (sample(Math.min(x1, p.x + (e1 / pw) * (x1 - x0)), p.y) - sample(Math.max(x0, p.x - (e1 / pw) * (x1 - x0)), p.y)) / (2 * e1);
      const gy = (sample(p.x, Math.min(y1, p.y + (e1 / ph) * (y1 - y0))) - sample(p.x, Math.max(y0, p.y - (e1 / ph) * (y1 - y0)))) / (2 * e1);
      const grad = Math.hypot(gx, gy) || 1e-9;
      let k = 0, best = Infinity;
      levels.forEach((l, n) => { const d = Math.abs(z - l.v); if (d < best) { best = d; k = n; } });
      const onLine = best / grad < 7;
      paint({ k: onLine ? k : -1, x: p.x, y: p.y });
      const info = spec.explain({ x: p.x, y: p.y, z, level: levels[k].v, onLine, isRef: !!levels[k].ref });
      const body = `<div class="h">${info.title}</div>${info.lines.map((t) => `<div class="r"><span>${t}</span></div>`).join("")}`;
      spec.tip(body, e.clientX, e.clientY);
      read.innerHTML = `<b>${info.title}</b> ${info.lines.join(" ")}`;
    });
    canvas.addEventListener("pointerleave", leave);
    return { redraw: () => paint(null) };
  }

  window.SureContour = { draw, contour };
})();
